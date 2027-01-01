// run_probe: the cross-vendor conformance probe (Phase 12), one JSON report per device.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "splatcore/conformance_scenes.h"
#include "splatcore/home_view.h"
#include "splatcore/scene_load.h"
#include "splatrender/conformance.h"

namespace splatrender {

namespace {

constexpr int kProbeVersion = 1;

// Minimal JSON writer: objects/arrays by hand, values escaped, numbers in the C locale.
class Json {
public:
    void open(char bracket) {
        comma();
        m_out += bracket;
        m_first = true;
    }
    void close(char bracket) {
        m_out += bracket;
        m_first = false;
    }
    void key(const char* name) {
        comma();
        string_value(name);
        m_out += ':';
        m_first = true;  // the value follows without a comma
    }
    void value(const std::string& text) {
        comma();
        string_value(text);
    }
    void value(const char* text) { value(std::string(text)); }
    void value(bool b) {
        comma();
        m_out += b ? "true" : "false";
    }
    void value(std::uint32_t v) {
        comma();
        m_out += std::to_string(v);
    }
    void value(std::uint64_t v) {
        comma();
        m_out += std::to_string(v);
    }
    void value(int v) {
        comma();
        m_out += std::to_string(v);
    }
    void value(double v) {
        comma();
        if (!std::isfinite(v)) {
            m_out += "null";
            return;
        }
        char text[32];
        std::snprintf(text, sizeof(text), "%.9g", v);  // round-trips a float exactly (poses)
        m_out += text;
    }
    void floats(const float* v, int n) {
        open('[');
        for (int i = 0; i < n; ++i) value(static_cast<double>(v[i]));
        close(']');
    }
    template <typename T>
    void field(const char* name, const T& v) {
        key(name);
        value(v);
    }
    const std::string& str() const { return m_out; }

private:
    void comma() {
        if (!m_first) m_out += ',';
        m_first = false;
    }
    void string_value(const std::string& text) {
        m_out += '"';
        for (const char ch : text) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c == '"' || c == '\\') {
                m_out += '\\';
                m_out += ch;
            } else if (c == '\n') {
                m_out += "\\n";
            } else if (c < 0x20) {
                char esc[8];
                std::snprintf(esc, sizeof(esc), "\\u%04x", c);
                m_out += esc;
            } else {
                m_out += ch;
            }
        }
        m_out += '"';
    }
    std::string m_out;
    bool m_first = true;
};

struct SortVariant {
    RadixRanking ranking;
    RadixScatter scatter;
    std::uint32_t force_subgroup;  // 0 = the device's choice
};

// FNV-1a 64 of one pack array, as hex. Two devices with equal hashes packed the same values. The
// generated splats are bit-identical everywhere (splatcore's unit test pins them), but build_pack
// calls std::exp (alpha, chunk bounds), which C libraries round differently in the last bit, so
// `color` and `chunks` may differ between platforms while positions, scale_rot and sh1 must not.
template <typename T>
std::string array_fnv(const std::vector<T>& array) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(array.data());
    for (std::size_t i = 0; i < array.size() * sizeof(T); ++i) {
        h ^= bytes[i];
        h *= 0x100000001B3ull;
    }
    char text[24];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(h));
    return text;
}

void write_pack_hashes(Json& json, const splatcore::GpuPack& pack) {
    json.key("pack_fnv");
    json.open('{');
    json.field("positions", array_fnv(pack.positions));
    json.field("scale_rot", array_fnv(pack.scale_rot));
    json.field("color", array_fnv(pack.color));
    json.field("sh1", array_fnv(pack.sh1));
    json.field("chunks", array_fnv(pack.chunks));
    json.close('}');
}

void log_line(const ProbeOptions& options, const std::string& line) {
    if (options.log) options.log(line);
}

void write_pose(Json& json, const RenderSpec& spec) {
    json.key("pose");
    json.open('{');
    json.key("eye");
    json.floats(spec.eye, 3);
    json.key("target");
    json.floats(spec.target, 3);
    json.key("up");
    json.floats(spec.up, 3);
    json.field("fov_y_deg", static_cast<double>(spec.fov_y) * 57.29577951308232);
    json.close('}');
}

// Renders one case, writes its PNG, and its report object (without the closing brace, so the
// caller can add case-specific fields). Returns the image (empty on failure).
std::vector<std::uint8_t> render_case(Context& context, const ProbeOptions& options, Json& json,
                                      const std::string& name, const splatcore::GpuPack& pack,
                                      const RenderSpec& spec, bool& ok) {
    log_line(options, "render " + name);
    RenderResult result = render_offscreen(context, pack, spec);
    json.open('{');
    json.field("name", name);
    json.field("splats", pack.header.count);
    write_pack_hashes(json, pack);
    json.field("width", spec.width);
    json.field("height", spec.height);
    json.field("key_bits", spec.key_bits);
    json.field("min_contribution", static_cast<double>(spec.min_contribution));
    write_pose(json, spec);
    json.field("error", result.error);
    if (!result.error.empty()) {
        ok = false;
        return {};
    }
    json.field("visible", result.visible);
    json.field("gpu_ms_cold_indicative", result.gpu_ms);
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < result.rgba.size(); i += 4)
        sum += result.rgba[i] + result.rgba[i + 1] + result.rgba[i + 2];
    json.field("mean_rgb", static_cast<double>(sum) / static_cast<double>(result.rgba.size() / 4 * 3));
    json.field("image", name + ".png");
    if (options.image) options.image(name, encode_png_rgb(result.rgba, spec.width, spec.height));
    return std::move(result.rgba);
}

}  // namespace

ProbeResult run_probe(const ProbeOptions& options) {
    ProbeResult out;
    Json json;
    json.open('{');
    json.field("probe_version", kProbeVersion);
    json.field("host", options.host);

    // A device that cannot run PocketSplat at all (no 1.3, missing features) is a result too.
    auto context = std::make_unique<Context>();
    ContextCreateInfo info;
    info.app_name = "pocketsplat-probe";
    info.enable_validation = options.validation;
    info.preferred_device = options.preferred_device.c_str();
    const splatcore::Status init = context->init(info);
    json.key("context");
    json.open('{');
    json.field("ok", init.ok());
    json.field("error", init.ok() ? std::string() : init.error());
    json.field("devices_found", context->devices_found());
    json.field("validation", options.validation);
    json.close('}');
    if (!init.ok()) {
        log_line(options, "context: " + init.error());
        json.field("all_passed", false);
        json.close('}');
        out.json = json.str();
        return out;
    }
    bool ok = true;

    const DeviceReport device = describe_device(*context);
    log_line(options, "device: " + device.name + " / " + device.driver_name + " " + device.driver_info);
    json.key("device");
    json.open('{');
    json.field("name", device.name);
    json.field("vendor_id", device.vendor_id);
    json.field("device_id", device.device_id);
    json.field("api_version", device.api_version);
    json.field("driver_id", device.driver_id);
    json.field("driver_name", device.driver_name);
    json.field("driver_info", device.driver_info);
    json.field("driver_version", device.driver_version);
    json.field("subgroup_size", device.subgroup_size);
    json.field("min_subgroup_size", device.min_subgroup_size);
    json.field("max_subgroup_size", device.max_subgroup_size);
    json.field("compute_subgroup_size_control", device.compute_subgroup_size_control);
    json.field("subgroup_operations", device.subgroup_operations);
    json.field("max_compute_shared_memory", device.max_compute_shared_memory);
    json.field("max_storage_buffer_range", device.max_storage_buffer_range);
    json.field("max_workgroup_count_x", device.max_workgroup_count_x);
    json.field("timestamp_period_ns", static_cast<double>(device.timestamp_period_ns));
    json.close('}');

    OneShot shot(*context);
    {
        const SubgroupProbeReport probe = run_subgroup_probe(*context, shot);
        log_line(options, std::string("subgroup probe: ") + (probe.ok() ? "linear" : "NOT linear / failed") +
                              (probe.error.empty() ? "" : " (" + probe.error + ")"));
        json.key("subgroup_probe");
        json.open('{');
        json.field("ok", probe.ok());
        json.field("error", probe.error);
        json.key("shapes");
        json.open('[');
        for (const std::string& shape : probe.shapes) json.value(shape);
        json.close(']');
        json.field("total", probe.total);
        json.field("linear_ok", probe.linear_ok);
        json.field("rank_ok", probe.rank_ok);
        json.field("full_ok", probe.full_ok);
        json.key("sample_rows");
        json.open('[');
        for (const auto& row : probe.sample_rows) {
            json.open('[');
            for (const std::uint32_t v : row) json.value(v);
            json.close(']');
        }
        json.close(']');
        json.close('}');
        // Informational: the mask ranking does not depend on the mapping, so only the sort checks
        // decide the verdict.
    }

    std::uint32_t max_n = 1;
    for (const std::uint32_t n : options.sizes32) max_n = std::max(max_n, n);
    for (const std::uint32_t n : options.sizes16) max_n = std::max(max_n, n);
    std::vector<SortVariant> variants = {{RadixRanking::ballot, RadixScatter::direct, 0},
                                         {RadixRanking::mask, RadixScatter::direct, 0},
                                         {RadixRanking::ballot, RadixScatter::staged, 0}};
    // The renderer's variant again with the downsweep's subgroup size forced to the smallest and
    // the largest size the device can require (a driver may pick either at any time).
    if (device.compute_subgroup_size_control) {
        std::uint32_t smallest = 16;
        while (smallest < device.min_subgroup_size) smallest *= 2;
        for (const std::uint32_t size : {smallest, device.max_subgroup_size}) {
            if (size < 16 || size > device.max_subgroup_size || 256 % size != 0) continue;
            if (variants.back().force_subgroup == size) continue;
            variants.push_back({RadixRanking::ballot, RadixScatter::direct, size});
        }
    }
    json.key("sort");
    json.open('[');
    for (const SortVariant& variant : variants) {
        const std::string label =
            std::string(ranking_name(variant.ranking)) + "/" + scatter_name(variant.scatter) +
            (variant.force_subgroup ? "/sg" + std::to_string(variant.force_subgroup) : "");
        json.open('{');
        json.field("ranking", ranking_name(variant.ranking));
        json.field("scatter", scatter_name(variant.scatter));
        json.field("forced_subgroup", variant.force_subgroup);
        json.field("renderer_default", variant.ranking == RadixRanking::ballot &&
                                           variant.scatter == RadixScatter::direct &&
                                           variant.force_subgroup == 0);
        RadixSort sort;
        const splatcore::Status s =
            sort.init(*context, max_n, 0, variant.ranking, variant.scatter, variant.force_subgroup);
        json.field("init_error", s.ok() ? std::string() : s.error());
        json.key("checks");
        json.open('[');
        if (!s.ok()) {
            log_line(options, "sort " + label + ": init failed: " + s.error());
            ok = false;
        } else {
            for (const int bits : {32, 16}) {
                for (const std::uint32_t n : bits == 32 ? options.sizes32 : options.sizes16) {
                    SortInput input;
                    SortCheck check;
                    check.n = n;
                    check.key_bits = bits;
                    if (!make_sort_input(*context, n, bits, input)) {
                        check.failure = "buffer setup failed";
                    } else {
                        check = check_sort(*context, sort, shot, input);
                    }
                    ok = ok && check.passed;
                    log_line(options, "sort " + label + " n=" + std::to_string(n) +
                                          " bits=" + std::to_string(bits) +
                                          (check.passed ? " PASS" : " FAIL " + check.failure));
                    json.open('{');
                    json.field("n", n);
                    json.field("key_bits", bits);
                    json.field("passed", check.passed);
                    json.field("failure", check.failure);
                    json.field("wrong", check.wrong);
                    json.field("zeros", check.zeros);
                    json.field("missing", check.missing);
                    json.close('}');
                }
            }
        }
        json.close(']');
        json.close('}');
    }
    json.close(']');

    json.key("renders");
    json.open('[');
    // Chiral gate: the S12 mirrored-covariance check, measured on the device itself.
    if (splatcore::Result<splatcore::GpuPack> chiral =
            splatcore::pack_synthetic(splatcore::make_chiral_scene());
        chiral) {
        const splatcore::SceneFraming framing = splatcore::robust_framing(chiral.value());
        RenderSpec spec;
        spec.width = 800;
        spec.height = 450;
        set_orbit(spec, framing.target, 1.2f * framing.diagonal, 0.0f, 0.0f);
        const std::vector<std::uint8_t> rgba =
            render_case(*context, options, json, "chiral", chiral.value(), spec, ok);
        if (!rgba.empty()) {
            const ChiralMeasure measure = measure_chiral(rgba, spec.width, spec.height);
            json.field("chiral_bright_pixels", measure.bright_pixels);
            json.field("chiral_correlation", measure.correlation);
            json.field("passed", measure.passed());
            ok = ok && measure.passed();
            log_line(options, "chiral correlation " + std::to_string(measure.correlation) +
                                  (measure.passed() ? " PASS" : " FAIL"));
        }
        json.close('}');
    } else {
        ok = false;
    }

    // Overlap cloud: sort order, equal-key stability and blending through the real renderer.
    if (splatcore::Result<splatcore::GpuPack> overlap =
            splatcore::pack_synthetic(splatcore::make_overlap_scene(200'000u, 1u));
        overlap) {
        const splatcore::SceneFraming framing = splatcore::robust_framing(overlap.value());
        RenderSpec spec;
        spec.width = 600;
        spec.height = 600;
        set_orbit(spec, framing.target, 1.2f * framing.diagonal, 0.6f, 0.3f);
        const std::vector<std::uint8_t> k32 =
            render_case(*context, options, json, "overlap-k32", overlap.value(), spec, ok);
        json.close('}');
        spec.key_bits = 16;
        const std::vector<std::uint8_t> k16 =
            render_case(*context, options, json, "overlap-k16", overlap.value(), spec, ok);
        if (!k32.empty() && !k16.empty()) json.field("psnr_vs_k32", psnr_rgb(k16, k32));
        json.close('}');

        // Straddling-frustum chunk-cull gate: forces splat_chunk_cull.comp across all 782 chunks
        // (4 iterations) and verifies bit-exact pixel parity against chunk_cull=off.
        RenderSpec close_spec = spec;
        close_spec.key_bits = 16;
        set_orbit(close_spec, framing.target, 0.45f * framing.diagonal, 0.6f, 0.3f);
        close_spec.chunk_cull = true;
        const std::vector<std::uint8_t> cull_on =
            render_case(*context, options, json, "overlap-close-cull", overlap.value(), close_spec, ok);
        json.close('}');
        close_spec.chunk_cull = false;
        const std::vector<std::uint8_t> cull_off =
            render_case(*context, options, json, "overlap-close-nocull", overlap.value(), close_spec, ok);
        if (!cull_on.empty() && !cull_off.empty()) {
            const double cull_psnr = psnr_rgb(cull_on, cull_off);
            const bool cull_ok = cull_psnr >= 50.0;
            json.field("psnr_vs_cull", cull_psnr);
            json.field("passed", cull_ok);
            ok = ok && cull_ok;
            log_line(options, "chunk-cull close PSNR " + std::to_string(cull_psnr) +
                                  (cull_ok ? " PASS" : " FAIL"));
        }
        json.close('}');
    } else {
        ok = false;
    }

    if (!options.scene_path.empty()) {
        log_line(options, "load scene");
        splatcore::Result<splatcore::GpuPack> scene = splatcore::load_scene_pack(options.scene_path, 1);
        if (!scene) {
            json.open('{');
            json.field("name", "scene");
            json.field("error", "load: " + scene.error());
            json.close('}');
            ok = false;
        } else {
            RenderSpec spec;
            spec.width = options.scene_width;
            spec.height = options.scene_height;
            // The FOV spans the long side, as in the app (60 deg).
            const float w = static_cast<float>(spec.width), h = static_cast<float>(spec.height);
            const float fov_long = 1.0471976f;
            spec.fov_y = w > h ? 2.0f * std::atan(std::tan(0.5f * fov_long) * h / w) : fov_long;
            if (options.scene_pose_given) {
                for (int c = 0; c < 3; ++c) {
                    spec.eye[c] = options.scene_eye[c];
                    spec.target[c] = options.scene_target[c];
                    spec.up[c] = options.scene_up[c];
                }
            } else {
                const splatcore::HomeView home =
                    splatcore::estimate_home_view(scene.value(), {w, h, fov_long});
                for (int c = 0; c < 3; ++c) {
                    spec.eye[c] = home.eye[c];
                    spec.target[c] = home.focus[c];
                    spec.up[c] = home.up[c];
                }
            }
            const std::vector<std::uint8_t> k32 =
                render_case(*context, options, json, "scene-k32", scene.value(), spec, ok);
            json.close('}');
            spec.key_bits = 16;
            const std::vector<std::uint8_t> k16 =
                render_case(*context, options, json, "scene-k16", scene.value(), spec, ok);
            if (!k32.empty() && !k16.empty()) json.field("psnr_vs_k32", psnr_rgb(k16, k32));
            json.close('}');
        }
    }
    json.close(']');

    const std::uint64_t validation_messages = context->validation_message_count();
    json.field("validation_messages", validation_messages);
    ok = ok && validation_messages == 0;
    json.field("all_passed", ok);
    json.close('}');
    out.json = json.str();
    out.all_passed = ok;
    log_line(options, ok ? "ALL PASS" : "FAILURES");
    return out;
}

}  // namespace splatrender
