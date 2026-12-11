// pocketsplat-probe - the cross-vendor conformance probe (Phase 12) as a headless executable:
// device report, subgroup probe, sort checks per variant, and renders of the synthetic scenes and
// an optional real scene (splatrender::run_probe). Writes <out>/report.json and one PNG per
// render. The Android app runs the same function (intent extra `probe`, or Firebase Test Lab's
// Game Loop); on a phone with adb this binary works too (`adb shell /data/local/tmp/...`).
//
//   pocketsplat-probe --out <dir> [--scene hornedlizard.spz] [--validation] [--gpu intel]
//       [--sizes 100000,1000000] [--scene-size 540x975]
//       [--pose ex,ey,ez,tx,ty,tz,ux,uy,uz]   (the real scene's pose, e.g. from a device's report)
//
// Exit code: 0 = every check passed, 1 = any failure (details in report.json).

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "splatrender/conformance.h"

namespace {

std::vector<float> parse_floats(const char* text) {
    std::vector<float> out;
    for (const char* p = text; *p != '\0';) {
        char* end = nullptr;
        const float value = std::strtof(p, &end);
        if (end == p) break;
        out.push_back(value);
        p = *end == ',' ? end + 1 : end;
    }
    return out;
}

bool write_file(const std::filesystem::path& path, const void* data, std::size_t size) {
    std::ofstream file(path, std::ios::binary);
    file.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(file);
}

}  // namespace

int main(int argc, char** argv) {
    splatrender::ProbeOptions options;
    options.host = "desktop";
    std::filesystem::path out_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--out" && has_value) {
            out_dir = argv[++i];
        } else if (arg == "--scene" && has_value) {
            options.scene_path = argv[++i];
        } else if (arg == "--validation") {
            options.validation = true;
        } else if (arg == "--gpu" && has_value) {
            options.preferred_device = argv[++i];
        } else if (arg == "--host" && has_value) {
            options.host = argv[++i];
        } else if (arg == "--sizes" && has_value) {
            options.sizes32.clear();
            for (const float v : parse_floats(argv[++i]))
                options.sizes32.push_back(static_cast<std::uint32_t>(v));
            options.sizes16 = options.sizes32;
        } else if (arg == "--scene-size" && has_value) {
            const std::string size = argv[++i];
            const std::size_t x = size.find('x');
            const unsigned long w = std::strtoul(size.c_str(), nullptr, 10);
            const unsigned long h =
                x == std::string::npos ? 0 : std::strtoul(size.c_str() + x + 1, nullptr, 10);
            if (w == 0 || h == 0 || w > 8192 || h > 8192) {
                std::fprintf(stderr, "--scene-size expects WxH\n");
                return 1;
            }
            options.scene_width = static_cast<std::uint32_t>(w);
            options.scene_height = static_cast<std::uint32_t>(h);
        } else if (arg == "--pose" && has_value) {
            const std::vector<float> v = parse_floats(argv[++i]);
            if (v.size() != 9) {
                std::fprintf(stderr, "--pose expects 9 numbers: eye, target, up\n");
                return 1;
            }
            for (int c = 0; c < 3; ++c) {
                options.scene_eye[c] = v[static_cast<std::size_t>(c)];
                options.scene_target[c] = v[static_cast<std::size_t>(3 + c)];
                options.scene_up[c] = v[static_cast<std::size_t>(6 + c)];
            }
            options.scene_pose_given = true;
        } else {
            std::fprintf(stderr, "unknown or incomplete argument: %s\n", arg.c_str());
            return 1;
        }
    }
    if (out_dir.empty()) {
        std::fprintf(stderr,
                     "usage: pocketsplat-probe --out <dir> [--scene file] [--validation] [--gpu name]\n"
                     "       [--sizes n,n,...] [--scene-size WxH] [--pose ex,ey,ez,tx,ty,tz,ux,uy,uz]\n");
        return 1;
    }
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    options.log = [](const std::string& line) {
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
    };
    options.image = [&out_dir](const std::string& name, const std::vector<std::uint8_t>& png) {
        if (!write_file(out_dir / (name + ".png"), png.data(), png.size())) {
            std::fprintf(stderr, "could not write %s.png\n", name.c_str());
        }
    };
    const splatrender::ProbeResult result = splatrender::run_probe(options);
    if (!write_file(out_dir / "report.json", result.json.data(), result.json.size())) {
        std::fprintf(stderr, "could not write report.json\n");
        return 1;
    }
    return result.all_passed ? 0 : 1;
}
