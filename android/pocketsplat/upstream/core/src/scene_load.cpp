#include "splatcore/scene_load.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "splatcore/cleaning.h"
#include "splatcore/coords.h"
#include "splatcore/ply_io.h"
#include "splatcore/spz_io.h"

namespace splatcore {
namespace {

static_assert(std::endian::native == std::endian::little,
              "splatcore assumes a little-endian host; binary PLY IO would need byte swaps");

constexpr std::uint32_t kDefaultClayRgba8 = 220u | (224u << 8) | (232u << 16) | (255u << 24);
constexpr std::size_t kIoChunkBytes = 4u * 1024u * 1024u;
constexpr std::size_t kPeekHeaderBytes = 64u * 1024u;
constexpr std::size_t kMaxPlyHeaderBytes = 256u * 1024u;

bool is_cancelled(const std::atomic<bool>* cancel) {
    return cancel != nullptr && cancel->load(std::memory_order_relaxed);
}

std::string lower_ext(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return ext;
}

bool is_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

// Splits `line` into up to `max_tokens` whitespace-delimited views without heap allocation.
std::size_t split_tokens(std::string_view line, std::string_view* out, std::size_t max_tokens) {
    std::size_t count = 0;
    std::size_t i = 0;
    const std::size_t len = line.size();
    while (i < len && count < max_tokens) {
        while (i < len && is_space(line[i])) ++i;
        if (i >= len) break;
        const std::size_t start = i;
        while (i < len && !is_space(line[i])) ++i;
        out[count++] = line.substr(start, i - start);
    }
    return count;
}

enum class ScalarType : std::uint8_t {
    kNone = 0,
    kI8,
    kU8,
    kI16,
    kU16,
    kI32,
    kU32,
    kF32,
    kF64,
};

ScalarType parse_scalar_type(std::string_view t) {
    if (t == "char" || t == "int8") return ScalarType::kI8;
    if (t == "uchar" || t == "uint8") return ScalarType::kU8;
    if (t == "short" || t == "int16") return ScalarType::kI16;
    if (t == "ushort" || t == "uint16") return ScalarType::kU16;
    if (t == "int" || t == "int32") return ScalarType::kI32;
    if (t == "uint" || t == "uint32") return ScalarType::kU32;
    if (t == "float" || t == "float32") return ScalarType::kF32;
    if (t == "double" || t == "float64") return ScalarType::kF64;
    return ScalarType::kNone;
}

std::size_t scalar_size(ScalarType t) {
    switch (t) {
        case ScalarType::kI8:
        case ScalarType::kU8:
            return 1;
        case ScalarType::kI16:
        case ScalarType::kU16:
            return 2;
        case ScalarType::kI32:
        case ScalarType::kU32:
        case ScalarType::kF32:
            return 4;
        case ScalarType::kF64:
            return 8;
        case ScalarType::kNone:
            return 0;
    }
    return 0;
}

float read_binary_float(const std::uint8_t* ptr, ScalarType type) {
    switch (type) {
        case ScalarType::kF32: {
            float v;
            std::memcpy(&v, ptr, 4);
            return v;
        }
        case ScalarType::kF64: {
            double v;
            std::memcpy(&v, ptr, 8);
            return static_cast<float>(v);
        }
        case ScalarType::kI8:
            return static_cast<float>(static_cast<std::int8_t>(*ptr));
        case ScalarType::kU8:
            return static_cast<float>(*ptr);
        case ScalarType::kI16: {
            std::int16_t v;
            std::memcpy(&v, ptr, 2);
            return static_cast<float>(v);
        }
        case ScalarType::kU16: {
            std::uint16_t v;
            std::memcpy(&v, ptr, 2);
            return static_cast<float>(v);
        }
        case ScalarType::kI32: {
            std::int32_t v;
            std::memcpy(&v, ptr, 4);
            return static_cast<float>(v);
        }
        case ScalarType::kU32: {
            std::uint32_t v;
            std::memcpy(&v, ptr, 4);
            return static_cast<float>(v);
        }
        case ScalarType::kNone:
            return 0.0f;
    }
    return 0.0f;
}

std::uint8_t read_binary_color_u8(const std::uint8_t* ptr, ScalarType type) {
    switch (type) {
        case ScalarType::kU8:
        case ScalarType::kI8:
            return *ptr;
        case ScalarType::kF32: {
            float v;
            std::memcpy(&v, ptr, 4);
            if (!std::isfinite(v)) return 0;
            return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
        }
        case ScalarType::kF64: {
            double v;
            std::memcpy(&v, ptr, 8);
            if (!std::isfinite(v)) return 0;
            return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0, 1.0) * 255.0));
        }
        case ScalarType::kU16: {
            std::uint16_t v;
            std::memcpy(&v, ptr, 2);
            return static_cast<std::uint8_t>(v >> 8);
        }
        case ScalarType::kI16: {
            std::int16_t v;
            std::memcpy(&v, ptr, 2);
            const int clamped = std::clamp<int>(v, 0, 32767);
            return static_cast<std::uint8_t>(clamped >> 7);
        }
        case ScalarType::kI32: {
            std::int32_t v;
            std::memcpy(&v, ptr, 4);
            return static_cast<std::uint8_t>(std::clamp<std::int32_t>(v, 0, 255));
        }
        case ScalarType::kU32: {
            std::uint32_t v;
            std::memcpy(&v, ptr, 4);
            return static_cast<std::uint8_t>(std::min<std::uint32_t>(v, 255u));
        }
        case ScalarType::kNone:
            return 220;
    }
    return 220;
}

// Locale-independent, zero-allocation decimal float parser (works identically across GCC, Clang,
// MSVC, and Android NDK libc++ which lacks floating-point std::from_chars).
bool parse_fast_float(const char* p, const char* end, float& out) {
    if (p >= end) return false;
    bool neg = false;
    if (*p == '-') {
        neg = true;
        ++p;
    } else if (*p == '+') {
        ++p;
    }
    if (p >= end) return false;

    std::uint64_t mant = 0;
    int exp10 = 0;
    int sig_digits = 0;
    bool any_digit = false;

    while (p < end && *p >= '0' && *p <= '9') {
        any_digit = true;
        const std::uint64_t d = static_cast<std::uint64_t>(*p - '0');
        if (sig_digits < 18) {
            if (mant != 0 || d != 0) {
                mant = mant * 10u + d;
                ++sig_digits;
            }
        } else {
            ++exp10;
        }
        ++p;
    }
    if (p < end && *p == '.') {
        ++p;
        while (p < end && *p >= '0' && *p <= '9') {
            any_digit = true;
            const std::uint64_t d = static_cast<std::uint64_t>(*p - '0');
            if (sig_digits < 18) {
                if (mant != 0 || d != 0) {
                    mant = mant * 10u + d;
                    ++sig_digits;
                }
                --exp10;
            }
            ++p;
        }
    }
    if (!any_digit) {
        // Accept non-finite tokens (nan/inf) as NaN so callers skip them cleanly instead of failing.
        const char c0 = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
        if (c0 == 'n' || c0 == 'i') {
            out = std::numeric_limits<float>::quiet_NaN();
            return true;
        }
        return false;
    }
    if (p < end && (*p == 'e' || *p == 'E')) {
        ++p;
        bool exp_neg = false;
        if (p < end && (*p == '-' || *p == '+')) {
            exp_neg = (*p == '-');
            ++p;
        }
        int parsed_exp = 0;
        bool exp_digits = false;
        while (p < end && *p >= '0' && *p <= '9') {
            exp_digits = true;
            if (parsed_exp < 10000) parsed_exp = parsed_exp * 10 + (*p - '0');
            ++p;
        }
        if (!exp_digits) return false;
        exp10 += exp_neg ? -parsed_exp : parsed_exp;
    }
    if (p != end) return false;

    if (mant == 0) {
        out = neg ? -0.0f : 0.0f;
        return true;
    }
    // 1e0..1e22 are exact in IEEE 754 binary64.
    static constexpr double kPow10[23] = {
        1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
        1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
    };
    double val = static_cast<double>(mant);
    if (exp10 >= 0) {
        if (exp10 <= 22) {
            val *= kPow10[exp10];
        } else if (exp10 > 309) {
            val = std::numeric_limits<double>::infinity();
        } else {
            val *= std::pow(10.0, static_cast<double>(exp10));
        }
    } else {
        const int neg_exp = -exp10;
        if (neg_exp <= 22) {
            val /= kPow10[neg_exp];
        } else if (neg_exp > 325) {
            val = 0.0;
        } else {
            val *= std::pow(10.0, static_cast<double>(exp10));
        }
    }
    out = static_cast<float>(neg ? -val : val);
    return true;
}

std::uint8_t parse_ascii_color_u8(const char* p, const char* end, ScalarType type) {
    if (type == ScalarType::kF32 || type == ScalarType::kF64) {
        float v = 0.0f;
        if (!parse_fast_float(p, end, v) || !std::isfinite(v)) return 0;
        return static_cast<std::uint8_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
    }
    std::int64_t iv = 0;
    auto [ptr, ec] = std::from_chars(p, end, iv);
    if (ec != std::errc{} || ptr != end) {
        float fv = 0.0f;
        if (!parse_fast_float(p, end, fv) || !std::isfinite(fv)) return 220;
        iv = static_cast<std::int64_t>(std::lround(fv));
    }
    switch (type) {
        case ScalarType::kU8:
        case ScalarType::kI8:
            return static_cast<std::uint8_t>(std::clamp<std::int64_t>(iv, 0, 255));
        case ScalarType::kU16:
            return static_cast<std::uint8_t>(std::clamp<std::int64_t>(iv, 0, 65535) >> 8);
        case ScalarType::kI16:
            return static_cast<std::uint8_t>(std::clamp<std::int64_t>(iv, 0, 32767) >> 7);
        case ScalarType::kI32:
        case ScalarType::kU32:
            return static_cast<std::uint8_t>(std::clamp<std::int64_t>(iv, 0, 255));
        case ScalarType::kF32:
        case ScalarType::kF64:
        case ScalarType::kNone:
            return 220;
    }
    return 220;
}

template <typename FetchCoord>
SceneFraming compute_robust_framing(std::size_t n, FetchCoord&& fetch) {
    SceneFraming framing{{0.0f, 0.0f, 0.0f}, 1e-3f, {-0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}};
    if (n == 0) return framing;
    constexpr std::size_t kMaxSamples = 65536;
    const std::size_t stride = n > kMaxSamples ? (n + kMaxSamples - 1) / kMaxSamples : 1;
    std::vector<float> axis;
    axis.reserve((n + stride - 1) / stride);

    float lo[3] = {}, hi[3] = {};
    for (int c = 0; c < 3; ++c) {
        axis.clear();
        for (std::size_t i = 0; i < n; i += stride) {
            const float v = fetch(i, c);
            if (std::isfinite(v)) axis.push_back(v);
        }
        if (axis.empty() && stride > 1) {
            for (std::size_t i = 0; i < n; ++i) {
                const float v = fetch(i, c);
                if (std::isfinite(v)) axis.push_back(v);
            }
        }
        if (axis.empty()) {
            lo[c] = -0.5f;
            hi[c] = 0.5f;
        } else {
            const std::size_t m = axis.size();
            const std::size_t p_lo = m / 20;
            const std::size_t p_hi = m - 1 - m / 20;
            std::nth_element(axis.begin(), axis.begin() + static_cast<std::ptrdiff_t>(p_lo), axis.end());
            lo[c] = axis[p_lo];
            std::nth_element(axis.begin(), axis.begin() + static_cast<std::ptrdiff_t>(p_hi), axis.end());
            hi[c] = axis[p_hi];
        }
        framing.aabb_min[c] = lo[c];
        framing.aabb_max[c] = hi[c];
        framing.target[c] = 0.5f * (lo[c] + hi[c]);
    }
    const float dx = hi[0] - lo[0], dy = hi[1] - lo[1], dz = hi[2] - lo[2];
    framing.diagonal = std::max(std::sqrt(dx * dx + dy * dy + dz * dz), 1e-3f);
    return framing;
}

HomeView home_view_from_framing(const SceneFraming& framing) {
    HomeView view;
    const float distance = 1.15f * framing.diagonal;
    float dir[3] = {0.35f, 0.30f, 0.89f};
    const float len = std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    for (float& d : dir) d /= len;
    for (int c = 0; c < 3; ++c) {
        view.focus[c] = framing.target[c];
        view.up[c] = (c == 1) ? 1.0f : 0.0f;
        view.eye[c] = framing.target[c] + distance * dir[c];
    }
    view.distance = distance;
    view.full_distance = distance;
    view.plane_found = false;
    return view;
}

// Reads antimatter15 32-byte binary `.splat` records (used for EasyScanner laser/fused clouds
// and converted point-cloud previews) in 4 MB chunks with fused optional RDF->RUB flip:
//   float pos[3], float scale[3] (linear), uint8 rgba[4], uint8 rot[4] ((q + 1) * 128, wxyz).
Result<SplatCloud> read_splat(const std::filesystem::path& path, bool convert_rdf_to_rub,
                              const std::atomic<bool>* cancel) {
    using R = Result<SplatCloud>;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return R::failure("cannot open '" + path.string() + "'");
    const std::streamoff total_bytes = file.tellg();
    if (total_bytes < 32) return R::failure("empty .splat file '" + path.string() + "'");
    const std::size_t n = static_cast<std::size_t>(total_bytes) / 32u;
    file.seekg(0);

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
    constexpr std::size_t kChunkRecs = kIoChunkBytes / 32u;
    std::vector<std::uint8_t> chunk(std::min(n, kChunkRecs) * 32u);

    std::size_t offset = 0;
    while (offset < n) {
        if (is_cancelled(cancel)) return R::failure("cancelled");
        const std::size_t take = std::min(kChunkRecs, n - offset);
        const std::streamsize want_bytes = static_cast<std::streamsize>(take * 32u);
        file.read(reinterpret_cast<char*>(chunk.data()), want_bytes);
        if (file.gcount() != want_bytes) return R::failure("read failed for '" + path.string() + "'");

        for (std::size_t r = 0; r < take; ++r) {
            const std::size_t i = offset + r;
            const std::uint8_t* p = chunk.data() + r * 32u;
            float pos[3], sc[3];
            std::memcpy(pos, p, 12);
            std::memcpy(sc, p + 12, 12);
            const float px = std::isfinite(pos[0]) ? pos[0] : 0.0f;
            const float py = std::isfinite(pos[1]) ? pos[1] : 0.0f;
            const float pz = std::isfinite(pos[2]) ? pos[2] : 0.0f;
            cloud.positions[3 * i + 0] = px;
            cloud.positions[3 * i + 1] = convert_rdf_to_rub ? -py : py;
            cloud.positions[3 * i + 2] = convert_rdf_to_rub ? -pz : pz;

            for (int k = 0; k < 3; ++k) {
                const float s = (std::isfinite(sc[k]) && sc[k] > 1e-6f) ? sc[k] : 1e-4f;
                cloud.log_scales[3 * i + static_cast<std::size_t>(k)] = std::log(s);
            }

            const float cr = static_cast<float>(p[24]) * kInv255;
            const float cg = static_cast<float>(p[25]) * kInv255;
            const float cb = static_cast<float>(p[26]) * kInv255;
            const float ca = std::clamp(static_cast<float>(p[27]) * kInv255, 1e-4f, 1.0f - 1e-4f);
            cloud.dc[3 * i + 0] = (cr - 0.5f) * kInvC0;
            cloud.dc[3 * i + 1] = (cg - 0.5f) * kInvC0;
            cloud.dc[3 * i + 2] = (cb - 0.5f) * kInvC0;
            cloud.opacities[i] = std::log(ca / (1.0f - ca));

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
            cloud.rotations[4 * i + 2] = convert_rdf_to_rub ? -qy : qy;
            cloud.rotations[4 * i + 3] = convert_rdf_to_rub ? -qz : qz;
        }
        offset += take;
    }
    return R::success(std::move(cloud));
}

struct PointCloudPlyHeader {
    bool is_binary_le = false;
    bool is_ascii = false;
    std::uint64_t vertex_count = 0;
    std::size_t vertex_stride = 0;
    std::size_t data_start = 0;
    std::uint64_t pre_vertex_binary_bytes = 0;
    std::uint64_t pre_vertex_ascii_lines = 0;

    // Property indices & byte offsets within a vertex record (-1 = absent).
    int col_x = -1, col_y = -1, col_z = -1;
    int col_r = -1, col_g = -1, col_b = -1;
    int col_intensity = -1;
    std::size_t off_x = 0, off_y = 0, off_z = 0;
    std::size_t off_r = 0, off_g = 0, off_b = 0;
    std::size_t off_intensity = 0;
    ScalarType type_x = ScalarType::kNone, type_y = ScalarType::kNone, type_z = ScalarType::kNone;
    ScalarType type_r = ScalarType::kNone, type_g = ScalarType::kNone, type_b = ScalarType::kNone;
    ScalarType type_intensity = ScalarType::kNone;
};

Result<PointCloudPlyHeader> parse_point_cloud_ply_header(const char* buf, std::size_t buf_len) {
    using R = Result<PointCloudPlyHeader>;
    const std::size_t scan_limit = std::min(buf_len, kMaxPlyHeaderBytes);
    PointCloudPlyHeader hdr;

    enum class ElemPhase { kBeforeVertex, kInVertex, kAfterVertex };
    ElemPhase phase = ElemPhase::kBeforeVertex;
    std::uint64_t cur_elem_count = 0;
    std::size_t cur_elem_stride = 0;
    bool cur_elem_has_list = false;
    int vertex_col = 0;
    bool magic_checked = false;
    bool found_end = false;
    bool seen_vertex = false;

    std::size_t pos = 0;
    while (pos < scan_limit) {
        const void* nl_ptr = std::memchr(buf + pos, '\n', scan_limit - pos);
        const std::size_t line_end =
            nl_ptr != nullptr ? static_cast<std::size_t>(static_cast<const char*>(nl_ptr) - buf)
                              : scan_limit;
        std::size_t trimmed_end = line_end;
        if (trimmed_end > pos && buf[trimmed_end - 1] == '\r') --trimmed_end;
        const std::string_view line(buf + pos, trimmed_end - pos);
        const std::size_t next_pos = nl_ptr != nullptr ? line_end + 1 : scan_limit;

        std::string_view tok[6];
        const std::size_t nt = split_tokens(line, tok, 6);
        if (nt == 0) {
            pos = next_pos;
            continue;
        }
        if (!magic_checked) {
            magic_checked = true;
            if (nt != 1 || tok[0] != "ply") {
                return R::failure("not a PLY file: missing 'ply' magic");
            }
            pos = next_pos;
            continue;
        }
        if (tok[0] == "comment" || tok[0] == "obj_info") {
            pos = next_pos;
            continue;
        }
        if (tok[0] == "end_header") {
            found_end = true;
            hdr.data_start = next_pos;
            break;
        }
        if (tok[0] == "format") {
            if (nt < 3) return R::failure("malformed PLY 'format' line");
            if (tok[1] == "binary_little_endian") {
                hdr.is_binary_le = true;
            } else if (tok[1] == "ascii") {
                hdr.is_ascii = true;
            } else if (tok[1] == "binary_big_endian") {
                return R::failure("big-endian PLY is not supported");
            } else {
                return R::failure("unsupported PLY format '" + std::string(tok[1]) + "'");
            }
        } else if (tok[0] == "element") {
            if (nt < 3) return R::failure("malformed PLY 'element' line");
            if (phase == ElemPhase::kBeforeVertex && cur_elem_count > 0) {
                if (cur_elem_has_list && hdr.is_binary_le) {
                    return R::failure("variable-length element before 'element vertex' is not supported");
                }
                if (cur_elem_stride > 0 &&
                    cur_elem_count > std::numeric_limits<std::uint64_t>::max() / cur_elem_stride) {
                    return R::failure("PLY element size overflow");
                }
                hdr.pre_vertex_binary_bytes += cur_elem_count * cur_elem_stride;
                hdr.pre_vertex_ascii_lines += cur_elem_count;
            }
            std::uint64_t elem_count = 0;
            auto [ptr, ec] = std::from_chars(tok[2].data(), tok[2].data() + tok[2].size(), elem_count);
            if (ec != std::errc{} || ptr != tok[2].data() + tok[2].size()) {
                return R::failure("invalid PLY element count '" + std::string(tok[2]) + "'");
            }
            if (tok[1] == "vertex") {
                if (seen_vertex) return R::failure("duplicate 'element vertex'");
                seen_vertex = true;
                phase = ElemPhase::kInVertex;
                hdr.vertex_count = elem_count;
            } else {
                phase = seen_vertex ? ElemPhase::kAfterVertex : ElemPhase::kBeforeVertex;
            }
            cur_elem_count = elem_count;
            cur_elem_stride = 0;
            cur_elem_has_list = false;
        } else if (tok[0] == "property") {
            if (phase == ElemPhase::kInVertex) {
                if (nt >= 2 && tok[1] == "list") {
                    return R::failure("list property inside 'element vertex' is not supported");
                }
                if (nt < 3) return R::failure("malformed PLY vertex 'property' line");
                const ScalarType st = parse_scalar_type(tok[1]);
                const std::size_t sz = scalar_size(st);
                if (sz == 0) {
                    return R::failure("unsupported PLY vertex property type '" + std::string(tok[1]) + "'");
                }
                const std::string_view name = tok[2];
                const std::size_t off = hdr.vertex_stride;
                if (name == "x" && hdr.col_x < 0) {
                    hdr.col_x = vertex_col;
                    hdr.off_x = off;
                    hdr.type_x = st;
                } else if (name == "y" && hdr.col_y < 0) {
                    hdr.col_y = vertex_col;
                    hdr.off_y = off;
                    hdr.type_y = st;
                } else if (name == "z" && hdr.col_z < 0) {
                    hdr.col_z = vertex_col;
                    hdr.off_z = off;
                    hdr.type_z = st;
                } else if ((name == "red" || name == "r" || name == "diffuse_red") && hdr.col_r < 0) {
                    hdr.col_r = vertex_col;
                    hdr.off_r = off;
                    hdr.type_r = st;
                } else if ((name == "green" || name == "g" || name == "diffuse_green") && hdr.col_g < 0) {
                    hdr.col_g = vertex_col;
                    hdr.off_g = off;
                    hdr.type_g = st;
                } else if ((name == "blue" || name == "b" || name == "diffuse_blue") && hdr.col_b < 0) {
                    hdr.col_b = vertex_col;
                    hdr.off_b = off;
                    hdr.type_b = st;
                } else if ((name == "intensity" || name == "scalar_intensity" ||
                            name == "scalar_Intensity") &&
                           hdr.col_intensity < 0) {
                    hdr.col_intensity = vertex_col;
                    hdr.off_intensity = off;
                    hdr.type_intensity = st;
                }
                hdr.vertex_stride += sz;
                ++vertex_col;
            } else if (phase == ElemPhase::kBeforeVertex) {
                if (nt >= 2 && tok[1] == "list") {
                    cur_elem_has_list = true;
                } else if (nt >= 3) {
                    const std::size_t sz = scalar_size(parse_scalar_type(tok[1]));
                    if (sz == 0) {
                        return R::failure("unsupported PLY property type '" + std::string(tok[1]) + "'");
                    }
                    cur_elem_stride += sz;
                }
            }
        }
        pos = next_pos;
    }

    if (!found_end) return R::failure("unexpected end of file inside PLY header");
    if (!hdr.is_binary_le && !hdr.is_ascii) return R::failure("missing PLY 'format' line");
    if (!seen_vertex) return R::failure("missing 'element vertex' in PLY header");
    if (hdr.col_x < 0 || hdr.col_y < 0 || hdr.col_z < 0) {
        return R::failure("PLY vertex element is missing x, y, or z property");
    }
    if (hdr.vertex_count == 0) return R::failure("PLY contains no vertices");
    if (hdr.vertex_count > std::numeric_limits<std::uint32_t>::max()) {
        return R::failure("PLY vertex count exceeds 32-bit limit");
    }
    return R::success(hdr);
}

}  // namespace

bool is_plain_point_cloud_ply(const std::filesystem::path& path) {
    if (lower_ext(path) != ".ply") return false;
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::vector<char> buf(kPeekHeaderBytes);
    file.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::size_t got = static_cast<std::size_t>(file.gcount());
    if (got < 4) return false;

    bool magic_checked = false;
    bool in_vertex = false;
    bool seen_vertex = false;
    bool found_end = false;
    bool has_x = false, has_y = false, has_z = false;
    bool has_f_dc_0 = false, has_opacity = false, has_scale_0 = false;

    std::size_t pos = 0;
    while (pos < got) {
        const void* nl_ptr = std::memchr(buf.data() + pos, '\n', got - pos);
        const std::size_t line_end =
            nl_ptr != nullptr ? static_cast<std::size_t>(static_cast<const char*>(nl_ptr) - buf.data())
                              : got;
        std::size_t trimmed_end = line_end;
        if (trimmed_end > pos && buf[trimmed_end - 1] == '\r') --trimmed_end;
        const std::string_view line(buf.data() + pos, trimmed_end - pos);
        const std::size_t next_pos = nl_ptr != nullptr ? line_end + 1 : got;

        std::string_view tok[5];
        const std::size_t nt = split_tokens(line, tok, 5);
        if (nt == 0) {
            pos = next_pos;
            continue;
        }
        if (!magic_checked) {
            magic_checked = true;
            if (nt != 1 || tok[0] != "ply") return false;
            pos = next_pos;
            continue;
        }
        if (tok[0] == "end_header") {
            found_end = true;
            break;
        }
        if (tok[0] == "element") {
            in_vertex = (nt >= 3 && tok[1] == "vertex");
            if (in_vertex) seen_vertex = true;
        } else if (in_vertex && tok[0] == "property" && nt >= 3 && tok[1] != "list") {
            const std::string_view name = tok[2];
            if (name == "x") {
                has_x = true;
            } else if (name == "y") {
                has_y = true;
            } else if (name == "z") {
                has_z = true;
            } else if (name == "f_dc_0") {
                has_f_dc_0 = true;
            } else if (name == "opacity") {
                has_opacity = true;
            } else if (name == "scale_0") {
                has_scale_0 = true;
            }
        }
        pos = next_pos;
    }

    return found_end && seen_vertex && has_x && has_y && has_z && !has_f_dc_0 &&
           !(has_opacity && has_scale_0);
}

Result<PointCloudPack> load_point_cloud_ply(const std::filesystem::path& path,
                                            const std::atomic<bool>* cancel) {
    using R = Result<PointCloudPack>;
    if (is_cancelled(cancel)) return R::failure("cancelled");

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return R::failure("cannot open '" + path.string() + "'");
    const std::streamoff raw_size = file.tellg();
    if (raw_size <= 0) return R::failure("empty PLY file '" + path.string() + "'");
    const std::uint64_t file_size = static_cast<std::uint64_t>(raw_size);
    file.seekg(0);

    const std::size_t buf_cap =
        static_cast<std::size_t>(std::clamp<std::uint64_t>(file_size, 4096u, kIoChunkBytes));
    std::vector<char> io_buf(buf_cap);
    file.read(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));
    const std::size_t first_got = static_cast<std::size_t>(file.gcount());

    Result<PointCloudPlyHeader> parsed_hdr = parse_point_cloud_ply_header(io_buf.data(), first_got);
    if (!parsed_hdr) return R::failure(parsed_hdr.error());
    const PointCloudPlyHeader& hdr = parsed_hdr.value();
    const bool has_rgb = hdr.col_r >= 0 && hdr.col_g >= 0 && hdr.col_b >= 0;
    const bool has_intensity = !has_rgb && hdr.col_intensity >= 0;
    const std::size_t vertex_count = static_cast<std::size_t>(hdr.vertex_count);

    std::vector<PointCloudVertex> raw_points;
    float raw_min[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max()};
    float raw_max[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                        std::numeric_limits<float>::lowest()};

    if (hdr.is_binary_le) {
        if (hdr.vertex_stride == 0) return R::failure("PLY vertex stride is zero");
        if (hdr.vertex_count >
            (std::numeric_limits<std::uint64_t>::max() - hdr.pre_vertex_binary_bytes) / hdr.vertex_stride) {
            return R::failure("PLY vertex payload size overflow");
        }
        const std::uint64_t needed =
            hdr.pre_vertex_binary_bytes + hdr.vertex_count * static_cast<std::uint64_t>(hdr.vertex_stride);
        if (file_size < hdr.data_start || file_size - hdr.data_start < needed) {
            return R::failure("truncated binary PLY data: expected " + std::to_string(vertex_count) +
                              " vertices");
        }

        std::size_t pos = hdr.data_start;
        std::size_t avail = first_got - pos;
        if (hdr.pre_vertex_binary_bytes > 0) {
            if (hdr.pre_vertex_binary_bytes <= avail) {
                pos += static_cast<std::size_t>(hdr.pre_vertex_binary_bytes);
                avail -= static_cast<std::size_t>(hdr.pre_vertex_binary_bytes);
            } else {
                const std::uint64_t seek_to = hdr.data_start + hdr.pre_vertex_binary_bytes;
                file.clear();
                file.seekg(static_cast<std::streamoff>(seek_to));
                if (!file) return R::failure("seek failed in binary PLY '" + path.string() + "'");
                pos = 0;
                avail = 0;
            }
        }

        raw_points.reserve(vertex_count);
        const std::size_t stride = hdr.vertex_stride;
        if (io_buf.size() < stride) io_buf.resize(std::max(stride, std::size_t{4096}));
        const bool fast_f32_xyz = hdr.type_x == ScalarType::kF32 && hdr.type_y == ScalarType::kF32 &&
                                  hdr.type_z == ScalarType::kF32;
        const bool fast_u8_rgb = has_rgb && hdr.type_r == ScalarType::kU8 && hdr.type_g == ScalarType::kU8 &&
                                 hdr.type_b == ScalarType::kU8;

        std::size_t read_verts = 0;
        while (read_verts < vertex_count) {
            if (is_cancelled(cancel)) return R::failure("cancelled");
            const std::size_t avail_verts = avail / stride;
            const std::size_t take = std::min(avail_verts, vertex_count - read_verts);
            if (take > 0) {
                const auto* ptr = reinterpret_cast<const std::uint8_t*>(io_buf.data() + pos);
                if (fast_f32_xyz && fast_u8_rgb) {
                    const std::size_t ox = hdr.off_x, oy = hdr.off_y, oz = hdr.off_z;
                    const std::size_t or_ = hdr.off_r, og = hdr.off_g, ob = hdr.off_b;
                    for (std::size_t i = 0; i < take; ++i, ptr += stride) {
                        float x, y, z;
                        std::memcpy(&x, ptr + ox, 4);
                        std::memcpy(&y, ptr + oy, 4);
                        std::memcpy(&z, ptr + oz, 4);
                        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                            const std::uint32_t rgba = static_cast<std::uint32_t>(ptr[or_]) |
                                                       (static_cast<std::uint32_t>(ptr[og]) << 8) |
                                                       (static_cast<std::uint32_t>(ptr[ob]) << 16) |
                                                       0xFF000000u;
                            raw_min[0] = std::min(raw_min[0], x);
                            raw_min[1] = std::min(raw_min[1], y);
                            raw_min[2] = std::min(raw_min[2], z);
                            raw_max[0] = std::max(raw_max[0], x);
                            raw_max[1] = std::max(raw_max[1], y);
                            raw_max[2] = std::max(raw_max[2], z);
                            raw_points.push_back({x, y, z, rgba});
                        }
                    }
                } else if (fast_f32_xyz && !has_rgb && !has_intensity) {
                    const std::size_t ox = hdr.off_x, oy = hdr.off_y, oz = hdr.off_z;
                    for (std::size_t i = 0; i < take; ++i, ptr += stride) {
                        float x, y, z;
                        std::memcpy(&x, ptr + ox, 4);
                        std::memcpy(&y, ptr + oy, 4);
                        std::memcpy(&z, ptr + oz, 4);
                        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                            raw_min[0] = std::min(raw_min[0], x);
                            raw_min[1] = std::min(raw_min[1], y);
                            raw_min[2] = std::min(raw_min[2], z);
                            raw_max[0] = std::max(raw_max[0], x);
                            raw_max[1] = std::max(raw_max[1], y);
                            raw_max[2] = std::max(raw_max[2], z);
                            raw_points.push_back({x, y, z, kDefaultClayRgba8});
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < take; ++i, ptr += stride) {
                        const float x = read_binary_float(ptr + hdr.off_x, hdr.type_x);
                        const float y = read_binary_float(ptr + hdr.off_y, hdr.type_y);
                        const float z = read_binary_float(ptr + hdr.off_z, hdr.type_z);
                        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                            std::uint32_t rgba = kDefaultClayRgba8;
                            if (has_rgb) {
                                const std::uint32_t r = read_binary_color_u8(ptr + hdr.off_r, hdr.type_r);
                                const std::uint32_t g = read_binary_color_u8(ptr + hdr.off_g, hdr.type_g);
                                const std::uint32_t b = read_binary_color_u8(ptr + hdr.off_b, hdr.type_b);
                                rgba = r | (g << 8) | (b << 16) | 0xFF000000u;
                            } else if (has_intensity) {
                                const std::uint32_t g =
                                    read_binary_color_u8(ptr + hdr.off_intensity, hdr.type_intensity);
                                rgba = g | (g << 8) | (g << 16) | 0xFF000000u;
                            }
                            raw_min[0] = std::min(raw_min[0], x);
                            raw_min[1] = std::min(raw_min[1], y);
                            raw_min[2] = std::min(raw_min[2], z);
                            raw_max[0] = std::max(raw_max[0], x);
                            raw_max[1] = std::max(raw_max[1], y);
                            raw_max[2] = std::max(raw_max[2], z);
                            raw_points.push_back({x, y, z, rgba});
                        }
                    }
                }
                pos += take * stride;
                avail -= take * stride;
                read_verts += take;
            }
            if (read_verts < vertex_count) {
                if (avail > 0 && pos > 0) std::memmove(io_buf.data(), io_buf.data() + pos, avail);
                pos = 0;
                file.read(io_buf.data() + avail, static_cast<std::streamsize>(io_buf.size() - avail));
                const std::size_t got = static_cast<std::size_t>(file.gcount());
                if (got == 0) {
                    return R::failure("truncated binary PLY data: expected " + std::to_string(vertex_count) +
                                      " vertices");
                }
                avail += got;
            }
        }
    } else {
        // ASCII PLY: buffered 4 MB line reader with zero per-vertex heap allocations.
        const std::uint64_t rem_bytes = file_size > hdr.data_start ? file_size - hdr.data_start : 0;
        const std::size_t reserve_n =
            static_cast<std::size_t>(std::min<std::uint64_t>(vertex_count, rem_bytes / 5u + 1u));
        raw_points.reserve(reserve_n);

        int max_col = std::max({hdr.col_x, hdr.col_y, hdr.col_z});
        if (has_rgb) max_col = std::max({max_col, hdr.col_r, hdr.col_g, hdr.col_b});
        if (has_intensity) max_col = std::max(max_col, hdr.col_intensity);

        std::size_t pos = hdr.data_start;
        std::size_t end = first_got;
        bool eof = file.eof() || (first_got < io_buf.size());
        std::uint64_t skip_lines = hdr.pre_vertex_ascii_lines;
        std::size_t read_verts = 0;

        while (read_verts < vertex_count) {
            if ((read_verts & 0x3FFFu) == 0 && is_cancelled(cancel)) return R::failure("cancelled");

            const void* nl_ptr =
                pos < end ? std::memchr(io_buf.data() + pos, '\n', end - pos) : nullptr;
            if (nl_ptr == nullptr && !eof) {
                const std::size_t rem = end - pos;
                if (rem == io_buf.size()) {
                    return R::failure("ASCII PLY line exceeds 4 MB buffer");
                }
                if (rem > 0 && pos > 0) std::memmove(io_buf.data(), io_buf.data() + pos, rem);
                pos = 0;
                end = rem;
                file.read(io_buf.data() + end, static_cast<std::streamsize>(io_buf.size() - end));
                const std::size_t got = static_cast<std::size_t>(file.gcount());
                if (got == 0) {
                    eof = true;
                } else {
                    end += got;
                }
                continue;
            }

            if (nl_ptr == nullptr && pos >= end) {
                return R::failure("truncated ASCII PLY data: expected " + std::to_string(vertex_count) +
                                  " vertices, got " + std::to_string(read_verts));
            }

            const std::size_t line_end =
                nl_ptr != nullptr ? static_cast<std::size_t>(static_cast<const char*>(nl_ptr) - io_buf.data())
                                  : end;
            std::size_t trimmed_end = line_end;
            if (trimmed_end > pos && io_buf[trimmed_end - 1] == '\r') --trimmed_end;
            const char* p = io_buf.data() + pos;
            const char* line_stop = io_buf.data() + trimmed_end;
            pos = nl_ptr != nullptr ? line_end + 1 : end;

            while (p < line_stop && (*p == ' ' || *p == '\t')) ++p;
            if (p >= line_stop) continue;  // skip blank lines

            if (skip_lines > 0) {
                --skip_lines;
                continue;
            }

            float x = 0.0f, y = 0.0f, z = 0.0f;
            bool got_x = false, got_y = false, got_z = false;
            std::uint8_t cr = 220, cg = 224, cb = 232;
            bool got_r = false, got_g = false, got_b = false;
            std::uint8_t ci = 220;
            bool got_i = false;

            int col = 0;
            while (p < line_stop && col <= max_col) {
                while (p < line_stop && (*p == ' ' || *p == '\t')) ++p;
                if (p >= line_stop) break;
                const char* tok_start = p;
                while (p < line_stop && *p != ' ' && *p != '\t') ++p;
                const char* tok_end = p;

                if (col == hdr.col_x) {
                    got_x = parse_fast_float(tok_start, tok_end, x);
                } else if (col == hdr.col_y) {
                    got_y = parse_fast_float(tok_start, tok_end, y);
                } else if (col == hdr.col_z) {
                    got_z = parse_fast_float(tok_start, tok_end, z);
                } else if (has_rgb && col == hdr.col_r) {
                    cr = parse_ascii_color_u8(tok_start, tok_end, hdr.type_r);
                    got_r = true;
                } else if (has_rgb && col == hdr.col_g) {
                    cg = parse_ascii_color_u8(tok_start, tok_end, hdr.type_g);
                    got_g = true;
                } else if (has_rgb && col == hdr.col_b) {
                    cb = parse_ascii_color_u8(tok_start, tok_end, hdr.type_b);
                    got_b = true;
                } else if (has_intensity && col == hdr.col_intensity) {
                    ci = parse_ascii_color_u8(tok_start, tok_end, hdr.type_intensity);
                    got_i = true;
                }
                ++col;
            }

            ++read_verts;
            if (got_x && got_y && got_z && std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
                std::uint32_t rgba = kDefaultClayRgba8;
                if (has_rgb && got_r && got_g && got_b) {
                    rgba = static_cast<std::uint32_t>(cr) | (static_cast<std::uint32_t>(cg) << 8) |
                           (static_cast<std::uint32_t>(cb) << 16) | 0xFF000000u;
                } else if (has_intensity && got_i) {
                    rgba = static_cast<std::uint32_t>(ci) | (static_cast<std::uint32_t>(ci) << 8) |
                           (static_cast<std::uint32_t>(ci) << 16) | 0xFF000000u;
                }
                raw_min[0] = std::min(raw_min[0], x);
                raw_min[1] = std::min(raw_min[1], y);
                raw_min[2] = std::min(raw_min[2], z);
                raw_max[0] = std::max(raw_max[0], x);
                raw_max[1] = std::max(raw_max[1], y);
                raw_max[2] = std::max(raw_max[2], z);
                raw_points.push_back({x, y, z, rgba});
            }
        }
    }
    std::vector<char>().swap(io_buf);

    if (is_cancelled(cancel)) return R::failure("cancelled");
    const std::size_t n = raw_points.size();
    if (n == 0) return R::failure("PLY contains no finite vertices");

    PointCloudPack pack;
    pack.count = static_cast<std::uint32_t>(n);
    pack.src_center[0] = 0.5f * (raw_min[0] + raw_max[0]);
    pack.src_center[1] = 0.5f * (raw_min[1] + raw_max[1]);
    pack.src_center[2] = 0.5f * (raw_min[2] + raw_max[2]);
    pack.swap_flip_yz = true;

    // Right-handed (det = +1) Z-up -> upright Y-up RUB, matching SplatViewerActivity.kt &
    // SplatPlyCropper.PreviewTransform(src_center, swapFlipYz=true, flipRub=true):
    //   (x, y, z) -> (x - cx, +(z - cz), -(y - cy)).
    const float cx = pack.src_center[0];
    const float cy = pack.src_center[1];
    const float cz = pack.src_center[2];
    float rub_min[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max()};
    float rub_max[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                        std::numeric_limits<float>::lowest()};
    for (std::size_t i = 0; i < n; ++i) {
        if ((i & 0xFFFFu) == 0 && is_cancelled(cancel)) return R::failure("cancelled");
        PointCloudVertex& pt = raw_points[i];
        const float rx = pt.x - cx;
        const float ry = pt.z - cz;
        const float rz = -(pt.y - cy);
        pt.x = rx;
        pt.y = ry;
        pt.z = rz;
        rub_min[0] = std::min(rub_min[0], rx);
        rub_min[1] = std::min(rub_min[1], ry);
        rub_min[2] = std::min(rub_min[2], rz);
        rub_max[0] = std::max(rub_max[0], rx);
        rub_max[1] = std::max(rub_max[1], ry);
        rub_max[2] = std::max(rub_max[2], rz);
    }
    for (int c = 0; c < 3; ++c) {
        pack.aabb_min[c] = rub_min[c];
        pack.aabb_max[c] = rub_max[c];
    }

    // 20k-point deterministic sample: estimates natural point radius and robust Morton box.
    const std::size_t sample_step = std::max<std::size_t>(1, n / 20000u);
    const std::size_t sample_cap = (n + sample_step - 1) / sample_step;
    std::vector<float> sx, sy, sz;
    sx.reserve(sample_cap);
    sy.reserve(sample_cap);
    sz.reserve(sample_cap);
    for (std::size_t i = 0; i < n; i += sample_step) {
        sx.push_back(raw_points[i].x);
        sy.push_back(raw_points[i].y);
        sz.push_back(raw_points[i].z);
    }
    std::sort(sx.begin(), sx.end());
    std::sort(sy.begin(), sy.end());
    std::sort(sz.begin(), sz.end());
    const std::size_t sn = sx.size();
    const std::size_t p05 = sn / 20u;
    const std::size_t p95 = sn - 1u - sn / 20u;
    float p95_span = std::max({sx[p95] - sx[p05], sy[p95] - sy[p05], sz[p95] - sz[p05]});
    if (!(p95_span > 1e-4f)) {
        p95_span = std::max({rub_max[0] - rub_min[0], rub_max[1] - rub_min[1], rub_max[2] - rub_min[2],
                             1e-3f});
    }
    const float raw_radius = p95_span / std::max(std::sqrt(static_cast<float>(n)), 25.0f) * 0.65f;
    const float min_radius = std::max(p95_span * 0.0001f, 1e-6f);
    const float max_radius = std::max(p95_span * 0.008f, min_radius);
    pack.point_radius_m = std::clamp(raw_radius, min_radius, max_radius);

    const std::size_t p01 = sn >= 100u ? sn / 100u : 0u;
    const std::size_t p99 = sn >= 100u ? sn - 1u - sn / 100u : sn - 1u;
    const Aabb morton_box{{sx[p01], sy[p01], sz[p01]}, {sx[p99], sy[p99], sz[p99]}};
    std::vector<float>().swap(sx);
    std::vector<float>().swap(sy);
    std::vector<float>().swap(sz);

    if (is_cancelled(cancel)) return R::failure("cancelled");

    // Morton-order via 3-pass 10-bit LSD radix sort and gather + build per-chunk AABBs in parallel.
    std::vector<std::uint32_t> order =
        compute_morton_order(raw_points.data(), n, sizeof(PointCloudVertex), morton_box, cancel);
    if (is_cancelled(cancel) || order.size() != n) return R::failure("cancelled");

    const std::size_t chunk_count = pack.chunk_count();
    pack.points.resize(n);
    pack.chunks.resize(static_cast<std::size_t>(kPointCloudChunkFloats) * chunk_count);

    const std::size_t hw = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 6);
    const std::size_t num_threads = chunk_count >= 64 ? std::min(hw, chunk_count) : 1;
    const auto gather_chunks = [&](std::size_t c_begin, std::size_t c_end) {
        for (std::size_t chunk = c_begin; chunk < c_end; ++chunk) {
            const std::size_t begin = chunk * kPackChunkSize;
            const std::size_t end = std::min(n, begin + kPackChunkSize);
            float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                           std::numeric_limits<float>::max()};
            float mx[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                           std::numeric_limits<float>::lowest()};
            for (std::size_t dst = begin; dst < end; ++dst) {
                const PointCloudVertex pt = raw_points[order[dst]];
                pack.points[dst] = pt;
                mn[0] = std::min(mn[0], pt.x);
                mn[1] = std::min(mn[1], pt.y);
                mn[2] = std::min(mn[2], pt.z);
                mx[0] = std::max(mx[0], pt.x);
                mx[1] = std::max(mx[1], pt.y);
                mx[2] = std::max(mx[2], pt.z);
            }
            float* out = pack.chunks.data() + static_cast<std::size_t>(kPointCloudChunkFloats) * chunk;
            out[0] = mn[0];
            out[1] = mn[1];
            out[2] = mn[2];
            out[3] = mx[0];
            out[4] = mx[1];
            out[5] = mx[2];
        }
    };

    if (num_threads <= 1) {
        gather_chunks(0, chunk_count);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        const std::size_t per = (chunk_count + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t c_begin = t * per;
            const std::size_t c_end = std::min(chunk_count, c_begin + per);
            if (c_begin >= c_end) break;
            threads.emplace_back(gather_chunks, c_begin, c_end);
        }
        for (auto& th : threads) th.join();
    }

    return R::success(std::move(pack));
}

Result<GpuPack> load_scene_pack(const std::filesystem::path& path, int sh_target,
                                const std::atomic<bool>* cancel) {
    using R = Result<GpuPack>;
    if (sh_target != 0 && sh_target != 1) {
        return R::failure("SH target must be 0 or 1, got " + std::to_string(sh_target));
    }
    if (is_cancelled(cancel)) return R::failure("cancelled");

    const std::string ext = lower_ext(path);
    if (ext == ".pspk") {
        return parse_pack_file(path);
    }

    PlyReadOptions ply_options;  // keep only the target's SH bands and fuse RDF->RUB while reading
    ply_options.max_sh_degree = sh_target;
    ply_options.convert_rdf_to_rub = true;
    ply_options.cancel = cancel;
    Result<SplatCloud> cloud = ext == ".spz"     ? read_spz(path)
                               : ext == ".splat" ? read_splat(path, true, cancel)
                                                 : read_ply(path, ply_options);
    if (!cloud) return R::failure(cloud.error());
    if (is_cancelled(cancel)) return R::failure("cancelled");

    if (cloud.value().sh_degree > sh_target) {
        truncate_sh(cloud.value(), sh_target);
    }
    if (is_cancelled(cancel)) return R::failure("cancelled");

    const Aabb scene = robust_aabb(cloud.value());
    return build_morton_pack(cloud.value(), scene.min.data(), scene.max.data(), /*compute_hash=*/false);
}

SceneFraming robust_framing(const GpuPack& pack) {
    return compute_robust_framing(pack.header.count, [&pack](std::size_t i, int c) {
        return pack.positions[3 * i + static_cast<std::size_t>(c)];
    });
}

SceneFraming robust_framing(const PointCloudPack& pack) {
    const std::size_t n = std::min<std::size_t>(pack.count, pack.points.size());
    return compute_robust_framing(n, [&pack](std::size_t i, int c) {
        const PointCloudVertex& pt = pack.points[i];
        return c == 0 ? pt.x : (c == 1 ? pt.y : pt.z);
    });
}

Result<LoadedScene> load_scene_any(const std::filesystem::path& path, int sh_target,
                                   const std::atomic<bool>* cancel) {
    using R = Result<LoadedScene>;
    if (is_cancelled(cancel)) return R::failure("cancelled");

    if (is_plain_point_cloud_ply(path)) {
        Result<PointCloudPack> pc = load_point_cloud_ply(path, cancel);
        if (!pc) return R::failure(pc.error());
        LoadedScene scene;
        scene.framing = robust_framing(pc.value());
        scene.home = estimate_home_view(pc.value());
        scene.point_cloud = std::move(pc.value());
        return R::success(std::move(scene));
    }

    Result<GpuPack> pack = load_scene_pack(path, sh_target, cancel);
    if (!pack) return R::failure(pack.error());
    LoadedScene scene;
    scene.framing = robust_framing(pack.value());
    scene.home = home_view_from_framing(scene.framing);
    scene.splats = std::move(pack.value());
    return R::success(std::move(scene));
}

}  // namespace splatcore
