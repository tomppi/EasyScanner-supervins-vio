// palettegpu - SH1 palette assignment on the GPU against the CPU kernel (Phase 10).
//
//   palettegpu --self-test [--validation]
//       Synthetic cases built to break a near-miss kernel (duplicate entries, all-zero vectors,
//       points equal to entries, entries with equal scores, random data): the GPU labels must equal
//       the CPU's exactly. Exit 1 on any difference. Registered with ctest (needs a GPU).
//   palettegpu <vectors.sh1> --mode final --k K [--repeat R]
//       The final assignment of every vector against K entries sampled from the data: CPU and GPU
//       wall time, GPU time, and how many labels differ.
//   palettegpu <vectors.sh1> --mode train --k K [--epochs 3] [--seed 1] [--threads 0] [--gpu-only]
//       e-means training with the GPU assigner (batches and final assignment), then with the CPU
//       kernel (skipped with --gpu-only): wall times, the GPU's submits and time, and whether
//       centroids and labels are bit-identical.
//   palettegpu --import <scene.ply|.spz> <out.pspk> [--budget N] [--cpu]
//       The hosts' import (splatcore::import_scene, palette size by count) with the GPU assigner
//       service, or without it (--cpu): times, GPU/CPU calls; the packs must be byte-identical.
// Common: --kernel direct|tiled|vec4|lanes|fast (fast: no `precise`, not bit-identical) (default direct),
// --tile N (tiled: centroids per shared-memory tile, default 256), --workgroup N (default 64), --gpu NAME
// (substring), --validation. .sh1 files come from `palettebench <scene> --write-sh1` (layout in
// tools/palettebench/main.cpp). Timings on the dev laptop are indicative only; the deciding numbers come from
// the S24 Ultra.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "splatcore/palette.h"
#include "splatcore/scene_import.h"
#include "splatrender/palette_assigner.h"
#include "splatrender/vk_context.h"

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kD = splatcore::kSh1Dims;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool read_sh1(const std::string& path, std::vector<float>& out) {
    std::ifstream in(path, std::ios::binary);
    char magic[4] = {};
    std::uint32_t header[3] = {};
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || std::memcmp(magic, "PSH1", 4) != 0 || header[0] != 1 || header[2] != kD) return false;
    out.resize(static_cast<std::size_t>(header[1]) * kD);
    in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(float)));
    return static_cast<bool>(in);
}

std::size_t count_diff(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return d;
}

// GPU labels against the CPU kernel's for one case; prints and returns the number of differences.
std::size_t compare(splatrender::PaletteAssigner& gpu, const char* name, const std::vector<float>& points,
                    const std::vector<float>& centroids) {
    const std::size_t n = points.size() / kD;
    const auto k = static_cast<std::uint32_t>(centroids.size() / kD);
    std::vector<std::uint16_t> cpu(n), dev(n);
    splatcore::assign_nearest(points.data(), n, centroids.data(), k, cpu.data(), nullptr, 0);
    splatcore::CentroidSoa soa;
    splatcore::fill_centroid_soa(soa, centroids.data(), k);
    if (!gpu.assign(points.data(), n, soa, dev.data()).ok()) {
        std::printf("%-28s GPU assign failed\n", name);
        return n;
    }
    const std::size_t diff = count_diff(cpu, dev);
    std::printf("%-28s n %8zu k %5u: %zu labels differ\n", name, n, k, diff);
    return diff;
}

int self_test(splatrender::PaletteAssigner& gpu) {
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.0f, 0.05f);
    std::size_t bad = 0;
    // Random data, palette sampled from it (the import's situation).
    std::vector<float> pts(static_cast<std::size_t>(50000) * kD), cen(static_cast<std::size_t>(1000) * kD);
    for (float& v : pts) v = normal(rng);
    for (float& v : cen) v = normal(rng);
    bad += compare(gpu, "random", pts, cen);
    // Every entry twice: ties everywhere, the lower index must win.
    std::vector<float> dup(cen);
    dup.insert(dup.end(), cen.begin(), cen.end());
    bad += compare(gpu, "duplicate entries", pts, dup);
    // Points equal to entries (score = -half_norm exactly), and all-zero points and entries.
    std::vector<float> on(cen.begin(), cen.begin() + 300 * kD);
    on.resize(on.size() + static_cast<std::size_t>(200) * kD, 0.0f);
    std::vector<float> with_zero(cen);
    with_zero.resize(with_zero.size() + static_cast<std::size_t>(3) * kD, 0.0f);
    bad += compare(gpu, "points on entries, zeros", on, with_zero);
    // Quantized data (SPZ-like snorm8 steps): many exact score ties between distinct entries.
    std::vector<float> q(pts), qc(cen);
    for (float& v : q) v = std::round(v * 127.0f) / 127.0f;
    for (float& v : qc) v = std::round(v * 127.0f) / 127.0f;
    bad += compare(gpu, "snorm8-quantized", q, qc);
    // k not a multiple of 8 (padding entries must never win), and k = 1.
    std::vector<float> odd(cen.begin(), cen.begin() + 13 * kD), one(cen.begin(), cen.begin() + kD);
    bad += compare(gpu, "k = 13", pts, odd);
    bad += compare(gpu, "k = 1", pts, one);
    std::printf("self-test: %s (%zu labels differ)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string input, mode = "final", gpu_name, import_src, import_dst;
    std::size_t budget = 1000000;
    bool import_cpu = false;
    std::uint32_t k = 16384, epochs = 3, threads = 0, workgroup = 64, repeat = 1, tile = 256;
    splatrender::PaletteKernel kernel = splatrender::PaletteKernel::direct;
    std::uint64_t seed = 1;
    bool validation = false, selftest = false, gpu_only = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--self-test")
            selftest = true;
        else if (a == "--import") {
            import_src = next();
            import_dst = next();
        } else if (a == "--budget")
            budget = static_cast<std::size_t>(std::stoull(next()));
        else if (a == "--cpu")
            import_cpu = true;
        else if (a == "--gpu-only")
            gpu_only = true;
        else if (a == "--validation")
            validation = true;
        else if (a == "--mode")
            mode = next();
        else if (a == "--k")
            k = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--epochs")
            epochs = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--seed")
            seed = std::stoull(next());
        else if (a == "--threads")
            threads = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--kernel") {
            const std::string v = next();
            kernel = v == "tiled"   ? splatrender::PaletteKernel::tiled
                     : v == "vec4"  ? splatrender::PaletteKernel::vec4
                     : v == "lanes" ? splatrender::PaletteKernel::lanes
                     : v == "fast"  ? splatrender::PaletteKernel::fast
                                    : splatrender::PaletteKernel::direct;
        } else if (a == "--tile")
            tile = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--workgroup")
            workgroup = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--repeat")
            repeat = static_cast<std::uint32_t>(std::stoul(next()));
        else if (a == "--gpu")
            gpu_name = next();
        else if (!a.empty() && a[0] != '-')
            input = a;
        else {
            std::fprintf(stderr, "palettegpu: unknown option %s\n", a.c_str());
            return 2;
        }
    }

    splatrender::Context context;
    splatrender::ContextCreateInfo info;
    info.app_name = "palettegpu";
    info.enable_validation = validation;
    info.preferred_device = gpu_name.empty() ? nullptr : gpu_name.c_str();
    if (splatcore::Status s = context.init(info); !s.ok()) {
        std::fprintf(stderr, "palettegpu: %s\n", s.error().c_str());
        return 1;
    }
    std::printf("device: %s\n", context.device_name());

    if (!import_src.empty()) {
        // The hosts' path: import_scene with the palette size rule and PaletteAssignService's hook
        // (attach, verify, short submits); --cpu imports without it for comparison.
        splatrender::PaletteAssignService service;
        service.attach(&context);
        splatcore::ImportOptions options;
        options.max_splats = budget;
        options.sh1_palette = splatcore::kSh1PaletteByCount;
        if (!import_cpu) options.palette_assigner = service.hook();
        const auto t0 = Clock::now();
        splatcore::Result<splatcore::ImportReport> report =
            splatcore::import_scene(import_src, import_dst, options);
        const double ms = ms_since(t0);
        const std::string note = service.note();
        service.detach(&context);
        if (!report) {
            std::fprintf(stderr, "palettegpu: %s\n", report.error().c_str());
            return 1;
        }
        const splatcore::PaletteStats& ps = report.value().palette;
        std::printf(
            "import,%s,splats %u,palette %u,total_ms %.0f,palette_train_ms %.0f,palette_wall_ms %.0f,"
            "gpu_calls %llu,cpu_calls %llu,mse %.9g%s%s\n",
            import_cpu ? "cpu" : "gpu", report.value().count, report.value().palette_count, ms, ps.train_ms,
            ps.wall_ms, static_cast<unsigned long long>(service.gpu_calls()),
            static_cast<unsigned long long>(service.declined_calls()), ps.mse, note.empty() ? "" : ",note ",
            note.c_str());
        return 0;
    }

    if (selftest) {
        splatrender::PaletteAssigner gpu;
        if (splatcore::Status s = gpu.init(context, 100000, 4096, workgroup, kernel, tile); !s.ok()) {
            std::fprintf(stderr, "palettegpu: %s\n", s.error().c_str());
            return 1;
        }
        const int rc = self_test(gpu);
        gpu.destroy();
        context.wait_idle();
        if (validation && context.validation_message_count() != 0) {
            std::printf("validation messages: %llu\n",
                        static_cast<unsigned long long>(context.validation_message_count()));
            return 1;
        }
        return rc;
    }

    std::vector<float> points;
    if (input.empty() || !read_sh1(input, points)) {
        std::fprintf(stderr, "palettegpu: need a readable .sh1 file (or --self-test)\n");
        return 2;
    }
    const std::size_t n = points.size() / kD;
    splatrender::PaletteAssigner gpu;
    if (splatcore::Status s = gpu.init(context, n, k, workgroup, kernel, tile); !s.ok()) {
        std::fprintf(stderr, "palettegpu: %s\n", s.error().c_str());
        return 1;
    }
    std::printf("points %zu, k %u, kernel %s, tile %u, workgroup %u, slice %zu points\n", n, k,
                kernel == splatrender::PaletteKernel::tiled   ? "tiled"
                : kernel == splatrender::PaletteKernel::vec4  ? "vec4"
                : kernel == splatrender::PaletteKernel::lanes ? "lanes"
                : kernel == splatrender::PaletteKernel::fast  ? "fast"
                                                              : "direct",
                tile, workgroup, gpu.slice_points());

    if (mode == "final") {
        std::mt19937_64 rng(seed);
        std::vector<float> centroids(static_cast<std::size_t>(k) * kD);
        for (std::uint32_t j = 0; j < k; ++j) {
            const std::size_t src = static_cast<std::size_t>(rng() % n) * kD;
            std::copy_n(points.data() + src, kD, centroids.data() + static_cast<std::size_t>(j) * kD);
        }
        splatcore::CentroidSoa soa;
        splatcore::fill_centroid_soa(soa, centroids.data(), k);
        std::vector<std::uint16_t> cpu(n), dev(n);
        for (std::uint32_t r = 0; r < repeat; ++r) {
            auto t0 = Clock::now();
            splatcore::assign_nearest(points.data(), n, centroids.data(), k, cpu.data(), nullptr, threads);
            const double cpu_ms = ms_since(t0);
            const double gpu_before = gpu.gpu_ms();
            t0 = Clock::now();
            if (!gpu.assign(points.data(), n, soa, dev.data()).ok()) {
                std::fprintf(stderr, "palettegpu: GPU assign failed\n");
                return 1;
            }
            const double wall_ms = ms_since(t0);
            std::printf("final,run %u,cpu_ms %.1f,gpu_wall_ms %.1f,gpu_ms %.1f,labels_differ %zu\n", r + 1,
                        cpu_ms, wall_ms, gpu.gpu_ms() - gpu_before, count_diff(cpu, dev));
        }
        return 0;
    }
    if (mode == "train") {
        splatcore::PaletteParams params;
        params.k = k;
        params.trainer = splatcore::PaletteTrainer::kEMeans;
        params.epochs = epochs;
        params.seed = seed;
        params.threads = threads;
        // GPU first, so a phone runs it from a cool start; --gpu-only skips the CPU reference.
        params.assigner = gpu.as_assigner();
        auto t0 = Clock::now();
        splatcore::Result<splatcore::Sh1Palette> dev = splatcore::train_sh1_palette(points.data(), n, params);
        const double dev_ms = ms_since(t0);
        if (dev && gpu_only) {
            std::printf(
                "train,gpu_wall_ms %.1f,gpu_train_ms %.1f,assigner_calls %llu,submits %llu,"
                "assigner_wall_ms %.1f,assigner_gpu_ms %.1f,mse_gpu %.9g,dead %u\n",
                dev_ms, dev.value().stats.train_ms, static_cast<unsigned long long>(gpu.calls()),
                static_cast<unsigned long long>(gpu.submits()), gpu.wall_ms(), gpu.gpu_ms(),
                dev.value().stats.mse, dev.value().stats.dead);
            return 0;
        }
        params.assigner = nullptr;
        t0 = Clock::now();
        splatcore::Result<splatcore::Sh1Palette> cpu = splatcore::train_sh1_palette(points.data(), n, params);
        const double cpu_ms = ms_since(t0);
        if (!cpu || !dev) {
            std::fprintf(stderr, "palettegpu: training failed\n");
            return 1;
        }
        const bool same_centroids = cpu.value().centroids.size() == dev.value().centroids.size() &&
                                    std::memcmp(cpu.value().centroids.data(), dev.value().centroids.data(),
                                                cpu.value().centroids.size() * sizeof(float)) == 0;
        std::printf(
            "train,cpu_wall_ms %.1f,cpu_train_ms %.1f,gpu_wall_ms %.1f,gpu_train_ms %.1f,"
            "assigner_calls %llu,submits %llu,assigner_wall_ms %.1f,assigner_gpu_ms %.1f,"
            "mse_cpu %.9g,mse_gpu %.9g,centroids_identical %d,labels_differ %zu\n",
            cpu_ms, cpu.value().stats.train_ms, dev_ms, dev.value().stats.train_ms,
            static_cast<unsigned long long>(gpu.calls()), static_cast<unsigned long long>(gpu.submits()),
            gpu.wall_ms(), gpu.gpu_ms(), cpu.value().stats.mse, dev.value().stats.mse, same_centroids ? 1 : 0,
            count_diff(cpu.value().labels, dev.value().labels));
        return 0;
    }
    std::fprintf(stderr, "palettegpu: --mode final|train\n");
    return 2;
}
