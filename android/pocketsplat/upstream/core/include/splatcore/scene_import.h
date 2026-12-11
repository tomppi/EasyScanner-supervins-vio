#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include "splatcore/cleaning.h"
#include "splatcore/palette.h"
#include "splatcore/result.h"

namespace splatcore {

// What a scene file claims to contain, read from its header alone (no splat data is touched, so
// probing a multi-gigabyte capture is instant). Dispatches on the extension like load_scene_pack:
// ".pspk" reads the 64-byte pack header, ".spz" reads the container header (legacy gzip v1-3 via
// a partial inflate, NGSP v4 raw), anything else is parsed as a PLY text header.
struct SceneProbe {
    std::string kind;         // "pspk" | "spz" | "ply"
    std::uint64_t count = 0;  // splat count from the header
    int sh_degree = 0;        // 0-3 (sources may exceed our storable 0-1; import truncates)
    std::uint64_t file_bytes = 0;
};
Result<SceneProbe> probe_scene(const std::filesystem::path& path);

// Stages reported to ImportOptions::progress (kSor only with deep_clean, kPalette only with a
// palette). Pipeline order is read, clean, SOR, pack (Morton reorder), palette, write (pack build
// and file); kPalette is numbered last because hosts pass the ordinal across JNI.
enum class ImportStage { kRead, kClean, kSor, kPack, kWrite, kPalette };

// Peak memory of import_scene per INPUT splat (the whole source is read before the budget
// prune, so a budget does not lower it): PLY at SH target 1 with the 4,096-entry palette,
// budget "all", bicycle 6.13 M at SH 3: 166 B (969 MiB) on the desktop, the same with deep clean
// (970 MiB); 310 B (1,811 MiB) before SH was truncated while reading. S25U, 9.92 M at SH 3: 133 B
// (S34). 170 B covers both.
inline constexpr std::uint64_t kImportPeakBytesPerSplat = 170;

// The largest source (in splats) whose import fits `available_bytes`.
inline std::uint64_t import_limit_for_memory(std::uint64_t available_bytes) {
    return available_bytes / kImportPeakBytesPerSplat;
}

// SH1 palette size by the imported splat count (ADR-0017 as amended in Phase 10,
// docs/palette-size.md): 16,384 entries up to kSh1PaletteLargeAbove splats, 4,096 above. The larger
// palette gains 0.9-2.6 dB at the home view whatever the scene size, but its training time grows
// with the count (S24U: about 22 s per million splats against 5 s at 4,096; 96 s and thermal
// status 2 for 4.05 M), so large imports keep the smaller palette.
inline constexpr std::size_t kSh1PaletteLargeAbove = 1000000;
inline constexpr std::uint32_t kSh1PaletteSmallScene = 16384;
inline constexpr std::uint32_t kSh1PaletteLargeScene = 4096;
inline std::uint32_t sh1_palette_for_count(std::size_t count) {
    return count <= kSh1PaletteLargeAbove ? kSh1PaletteSmallScene : kSh1PaletteLargeScene;
}
// ImportOptions::sh1_palette value that asks for sh1_palette_for_count of the splats left after
// cleaning and the budget prune (what the app and the Windows viewer pass).
inline constexpr std::uint32_t kSh1PaletteByCount = 0xFFFFFFFFu;

struct ImportOptions {
    int sh_target = 1;                 // truncate SH above this degree (0 or 1)
    bool deep_clean = false;           // run SOR floater removal (seconds to minutes at 1M+)
    std::size_t max_splats = 1000000;  // prune_budget bound; 0 disables the budget prune
    // prune_budget ranking (select_budget): kBudgetWorldRule = importance alone; below 1 = the core rule
    // with this quantile as the core radius. Default: kBudgetDefaultRule.
    float budget_core_quantile = kBudgetDefaultRule;
    // Hard guard on the probed input count, checked before anything is allocated. Hosts with a
    // memory figure pass import_limit_for_memory() instead of the fixed default (the app does).
    std::uint64_t refuse_above = 8000000;
    // Called from the importing thread as each stage begins; return false to cancel the import at
    // the next stage boundary (the ops themselves are not interruptible). Null = never cancel.
    std::function<bool(ImportStage)> progress;
    // SH1 palette (Phase 8, docs/sh1-palette-research.md): when the imported scene is at SH 1,
    // train a palette of this many entries (1..65536) and write a palette pack (28 B per splat
    // instead of 40). 0 = direct SH1; kSh1PaletteByCount = sh1_palette_for_count. Trainer
    // defaults: gate B's choice (e-means, 3 epochs).
    std::uint32_t sh1_palette = 0;
    PaletteTrainer palette_trainer = PaletteTrainer::kEMeans;
    std::uint32_t palette_epochs = 3;
    std::uint32_t palette_threads = 0;  // 0 = all hardware threads
    // During palette training: the share done, 0..1 (PaletteParams::progress); return false to
    // cancel (the import then fails with "import cancelled"). Null = never cancel.
    std::function<bool(double)> palette_progress;
    // External assignment kernel for the palette training (PaletteParams::assigner): the hosts pass
    // the GPU pass (splatrender::PaletteAssignService). Null = the CPU kernel.
    PaletteAssigner palette_assigner;
};

struct ImportReport {
    std::uint32_t count = 0;  // splats in the written pack
    int sh_degree = 0;        // pack SH degree (0 or 1)
    std::uint64_t input_count = 0;
    std::vector<CleanOpStats> ops;    // the same records `splatconv clean` reports
    std::uint32_t palette_count = 0;  // SH1 palette entries in the pack; 0 = direct SH1 or SH 0
    PaletteStats palette;             // training statistics when palette_count != 0
};

// One-call import for renderer hosts: probe + guards, read (.ply assumed RDF -> RUB, matching
// load_scene_pack), the docs/cleaning.md pipeline (drop_invalid, prune_opacity, prune_scale,
// clamp_needle_scales, SOR only with deep_clean, truncate_sh, prune_budget), Morton reorder,
// SH1 palette training if asked for, pack, and an atomic write of dst (tmp file next to it +
// rename). Cancellation fails with exactly "import cancelled"; on any failure dst is left
// untouched.
Result<ImportReport> import_scene(const std::filesystem::path& src, const std::filesystem::path& dst,
                                  const ImportOptions& options);

}  // namespace splatcore
