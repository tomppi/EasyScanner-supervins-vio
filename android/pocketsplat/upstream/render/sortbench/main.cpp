// sortbench — standalone correctness test + benchmark for the radix sort (ADR-0004).
// Verifies key order AND stability against a CPU std::stable_sort reference on random keys
// (defaults cover the 1e5..4e6 range required before any sort change merges), then reports
// GPU timings for two input orders that bracket the renderer's case:
//   presorted — re-sorting already sorted data: every downsweep scatter is coherent (best case,
//               the only number older versions of this tool reported);
//   unsorted  — the original random order restored before every run: scattered writes (worst
//               case; the renderer's depth keys in Morton order fall in between).
// --stamp-probe additionally checks that the driver honors intermediate timestamps between
// dependent compute work (the renderer's per-pass split relies on it). --profile splits the
// unsorted time into the upsweep / spine / downsweep stages. Unsorted and profile runs use the
// renderer's mode (the last pass writes only the values); --keep-keys times them with the sorted
// keys written back too. --count-rows N overrides the downsweep's shared count rows (occupancy
// knob); --ranking mask selects the shared-bitmask downsweep, --scatter staged the block-staged
// one (whole block ranked, staged in shared memory, written in runs). --subgroup-probe reports the
// device's subgroup layout and checks the mapping the ballot ranking's stability relies on.
// --stamp-stage all|compute|top (default bottom-of-pipe) and --stamp-barrier change how --profile
// stamps.
// Headless, so it also runs as a plain arm64 executable on Android
// (`adb shell /data/local/tmp/sortbench`).
// Exit code: 0 = all sizes pass, 1 = any mismatch or setup failure.

#include <volk.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "splatrender/conformance.h"
#include "splatrender/radix_sort.h"
#include "splatrender/vk_buffer.h"
#include "splatrender/vk_context.h"

namespace {

using splatrender::Context;
using splatrender::OneShot;
using splatrender::SortInput;

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples.empty() ? 0.0 : samples[samples.size() / 2];
}

bool run_size(Context& context, splatrender::RadixSort& sort, OneShot& shot, std::uint32_t n, int key_bits,
              int bench_iters, bool keep_keys) {
    SortInput input;
    if (!splatrender::make_sort_input(context, n, key_bits, input)) {
        std::fprintf(stderr, "buffer setup failed at n=%u\n", n);
        return false;
    }

    // Correctness + stability against std::stable_sort, in the renderer's values-only mode and
    // with the sorted keys kept (the state the presorted runs below start from).
    const splatrender::SortCheck check = splatrender::check_sort(context, sort, shot, input);
    if (!check.passed) {
        std::fprintf(stderr, "%s\n", check.failure.c_str());
        if (check.wrong > 0 || check.missing > 0) {
            std::fprintf(stderr, "  %u of %u values wrong, %u zero, %u indices missing\n", check.wrong, n,
                         check.zeros, check.missing);
        }
        return false;
    }
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    // Presorted: the working pair holds sorted data now; every run re-sorts it.
    std::vector<double> presorted;
    for (int iteration = 0; iteration < bench_iters; ++iteration) {
        cmd = shot.begin();
        sort.record(cmd, input.keys_buffer, input.values_buffer, n, key_bits);
        presorted.push_back(shot.finish());
    }
    // Unsorted: restore the random order before each timed run.
    std::vector<double> unsorted;
    for (int iteration = 0; iteration < bench_iters; ++iteration) {
        input.restore(shot);
        cmd = shot.begin();
        sort.record(cmd, input.keys_buffer, input.values_buffer, n, key_bits, keep_keys);
        unsorted.push_back(shot.finish());
    }
    const double unsorted_ms = median(unsorted);
    std::printf(
        "n=%8u bits=%d  PASS  presorted best %.3f ms median %.3f ms | unsorted best %.3f ms median %.3f ms"
        "  (%.2f ns/key unsorted)\n",
        n, key_bits, *std::min_element(presorted.begin(), presorted.end()), median(presorted),
        *std::min_element(unsorted.begin(), unsorted.end()), unsorted_ms, unsorted_ms * 1e6 / n);
    return true;
}

// Two dependent sorts with one intermediate timestamp: sort A on the unsorted input, then sort B
// on A's (now sorted) output. A driver that honors the stamp reports A ≈ the unsorted median and
// B ≈ the presorted median; one that collapses boundaries reports A ≈ 0 and B ≈ the sum.
bool stamp_probe(Context& context, splatrender::RadixSort& sort, OneShot& shot, std::uint32_t n, int iters) {
    SortInput input;
    if (!splatrender::make_sort_input(context, n, 32, input)) return false;
    struct Variant {
        const char* name;
        VkPipelineStageFlags2 stage;
    };
    const Variant variants[] = {{"ALL_COMMANDS", VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT},
                                {"COMPUTE_SHADER", VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT},
                                {"BOTTOM_OF_PIPE", VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT},
                                {"TOP_OF_PIPE", VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT}};
    for (const Variant& variant : variants) {
        std::vector<double> first, second, total;
        for (int iteration = 0; iteration < iters; ++iteration) {
            input.restore(shot);
            VkCommandBuffer cmd = shot.begin();
            sort.record(cmd, input.keys_buffer, input.values_buffer, n, 32);  // ends with a barrier
            shot.stamp(variant.stage);
            sort.record(cmd, input.keys_buffer, input.values_buffer, n, 32);
            total.push_back(shot.finish());
            first.push_back(shot.segments()[0]);
            second.push_back(shot.segments()[1]);
        }
        std::printf("stamp-probe n=%u mid-stamp %-14s  A %.3f ms  B %.3f ms  total %.3f ms (medians)\n", n,
                    variant.name, median(first), median(second), median(total));
    }
    return true;
}

// Prints splatrender::run_subgroup_probe's verdict (docs/sorting.md section 8: the check to run
// first on a new GPU).
bool subgroup_probe(Context& context, OneShot& shot) {
    const splatrender::SubgroupProbeReport report = splatrender::run_subgroup_probe(context, shot);
    if (!report.error.empty()) {
        std::printf("subgroup-probe: %s\n", report.error.c_str());
        return false;
    }
    std::printf("subgroup-probe: ");
    for (const std::string& shape : report.shapes) std::printf("[%s] ", shape.c_str());
    std::printf("\n  linear mapping %u/%u, invocation id == ballot rank %u/%u, full subgroups %u/%u\n",
                report.linear_ok, report.total, report.rank_ok, report.total, report.full_ok, report.total);
    if (report.ok()) return true;
    std::printf("  rows (lid id inv size num active rank minlid):");
    for (const auto& r : report.sample_rows) {
        std::printf(" [%u %u %u %u %u %u %u %u]", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
    }
    std::printf("\n");
    return false;
}

// How --profile writes its intermediate timestamps. BOTTOM_OF_PIPE by default, like the renderer's
// GpuTimer: the Adreno 830 writes ALL_COMMANDS and TOP_OF_PIPE stamps before the preceding
// dispatch has finished (docs/sorting.md section 8); --stamp-stage reproduces that.
struct ProfileStamp {
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
    const char* stage_name = "BOTTOM_OF_PIPE";
    bool full_barrier = false;  // an ALL_COMMANDS -> ALL_COMMANDS barrier right before each stamp
};

void full_barrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// Per-stage split of the unsorted case: one timestamp after every dispatch's trailing barrier
// (RadixSort's stage hook), summed per stage over the digit passes. Medians of the per-run sums;
// the first segment also holds the args upload (negligible).
bool profile_size(Context& context, splatrender::RadixSort& sort, OneShot& shot, std::uint32_t n,
                  int key_bits, int iters, bool keep_keys, const ProfileStamp& stamp) {
    SortInput input;
    if (!splatrender::make_sort_input(context, n, key_bits, input)) return false;
    struct Hook {
        OneShot* shot;
        ProfileStamp stamp;
        std::vector<std::string> stages;
    };
    Hook hook{&shot, stamp, {}};
    sort.set_stage_hook(
        [](void* user, VkCommandBuffer cmd, const char* stage) {
            Hook* h = static_cast<Hook*>(user);
            if (h->stamp.full_barrier) full_barrier(cmd);
            h->shot->stamp(h->stamp.stage);
            h->stages.emplace_back(stage);
        },
        &hook);
    std::vector<double> upsweep, spine, downsweep, total;
    for (int iteration = 0; iteration < iters; ++iteration) {
        input.restore(shot);
        hook.stages.clear();
        VkCommandBuffer cmd = shot.begin();
        sort.record(cmd, input.keys_buffer, input.values_buffer, n, key_bits, keep_keys);
        total.push_back(shot.finish());
        double sums[3] = {};
        const std::vector<double>& segments = shot.segments();
        for (std::size_t i = 0; i < hook.stages.size() && i < segments.size(); ++i) {
            const std::string& stage = hook.stages[i];
            sums[stage == "upsweep" ? 0 : stage == "spine" ? 1 : 2] += segments[i];
        }
        upsweep.push_back(sums[0]);
        spine.push_back(sums[1]);
        downsweep.push_back(sums[2]);
    }
    sort.set_stage_hook(nullptr, nullptr);
    const double total_ms = median(total);
    std::printf(
        "profile n=%8u bits=%d  upsweep %.3f  spine %.3f  downsweep %.3f  total %.3f ms  (%.2f ns/key)  "
        "[stamp %s%s]\n",
        n, key_bits, median(upsweep), median(spine), median(downsweep), total_ms, total_ms * 1e6 / n,
        stamp.stage_name, stamp.full_barrier ? " + full barrier" : "");
    return true;
}

std::vector<std::uint32_t> parse_list(const char* text) {
    std::vector<std::uint32_t> out;
    for (const char* p = text; *p != '\0';) {
        char* end = nullptr;
        const unsigned long value = std::strtoul(p, &end, 10);
        if (end == p) break;
        out.push_back(static_cast<std::uint32_t>(value));
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    bool validation = false;
    bool probe = false;
    bool profile = false;
    bool keep_keys = false;
    bool sg_probe = false;
    std::string gpu;  // --gpu: substring of the GPU name (default: discrete first)
    ProfileStamp profile_stamp;
    std::uint32_t count_rows = 0;
    splatrender::RadixRanking ranking = splatrender::RadixRanking::ballot;
    splatrender::RadixScatter scatter = splatrender::RadixScatter::direct;
    int iters = 20;
    std::vector<std::uint32_t> sizes32 = {100'000u, 262'144u, 1'000'000u, 2'000'000u, 4'000'000u};
    std::vector<std::uint32_t> sizes16 = {100'000u, 1'000'000u};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--validation") validation = true;
        if (arg == "--gpu" && i + 1 < argc) gpu = argv[++i];
        if (arg == "--stamp-probe") probe = true;
        if (arg == "--profile") profile = true;
        if (arg == "--keep-keys") keep_keys = true;
        if (arg == "--subgroup-probe") sg_probe = true;
        if (arg == "--stamp-barrier") profile_stamp.full_barrier = true;
        if (arg == "--stamp-stage" && i + 1 < argc) {
            const std::string name = argv[++i];
            if (name == "all") {
                profile_stamp.stage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                profile_stamp.stage_name = "ALL_COMMANDS";
            } else if (name == "compute") {
                profile_stamp.stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                profile_stamp.stage_name = "COMPUTE_SHADER";
            } else if (name == "top") {
                profile_stamp.stage = VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                profile_stamp.stage_name = "TOP_OF_PIPE";
            }
        }
        if (arg == "--count-rows" && i + 1 < argc)
            count_rows = static_cast<std::uint32_t>(std::atoi(argv[++i]));
        if (arg == "--ranking" && i + 1 < argc && std::string(argv[++i]) == "mask")
            ranking = splatrender::RadixRanking::mask;
        if (arg == "--scatter" && i + 1 < argc) {
            const std::string name = argv[++i];
            if (name == "staged") scatter = splatrender::RadixScatter::staged;
        }
        if (arg == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        if (arg == "--sizes" && i + 1 < argc) sizes32 = sizes16 = parse_list(argv[++i]);
    }

    Context context;
    splatrender::ContextCreateInfo info;
    info.app_name = "sortbench";
    info.enable_validation = validation;
    info.preferred_device = gpu.c_str();
    if (splatcore::Status s = context.init(info); !s.ok()) {
        std::fprintf(stderr, "sortbench: %s\n", s.error().c_str());
        return 1;
    }
    std::printf("device: %s\n", context.device_name());

    std::uint32_t max_n = 1'000'000u;
    for (std::uint32_t n : sizes32) max_n = std::max(max_n, n);
    splatrender::RadixSort sort;
    if (splatcore::Status s = sort.init(context, max_n, count_rows, ranking, scatter); !s.ok()) {
        std::fprintf(stderr, "sortbench: %s\n", s.error().c_str());
        return 1;
    }

    OneShot shot(context);
    bool ok = true;
    if (sg_probe) ok = subgroup_probe(context, shot) && ok;
    for (std::uint32_t n : sizes32) ok = run_size(context, sort, shot, n, 32, iters, keep_keys) && ok;
    for (std::uint32_t n : sizes16) ok = run_size(context, sort, shot, n, 16, iters, keep_keys) && ok;
    if (profile) {
        for (std::uint32_t n : sizes32) {
            ok = profile_size(context, sort, shot, n, 32, iters, keep_keys, profile_stamp) && ok;
        }
        for (std::uint32_t n : sizes16) {
            ok = profile_size(context, sort, shot, n, 16, iters, keep_keys, profile_stamp) && ok;
        }
    }
    if (probe) ok = stamp_probe(context, sort, shot, 1'000'000u, iters) && ok;
    const std::uint64_t validation_messages = context.validation_message_count();
    if (validation_messages > 0) {
        std::fprintf(stderr, "validation messages: %llu\n",
                     static_cast<unsigned long long>(validation_messages));
    }
    std::printf("%s\n", ok && validation_messages == 0 ? "ALL PASS" : "FAILURES");
    return ok && validation_messages == 0 ? 0 : 1;
}
