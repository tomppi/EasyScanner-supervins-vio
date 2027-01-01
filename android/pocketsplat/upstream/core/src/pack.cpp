#include "splatcore/pack.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <glm/gtc/packing.hpp>
#include <limits>
#include <thread>

#include "splatcore/cleaning.h"

namespace splatcore {
namespace {

// FNV-1a 64 over raw bytes; chained across arrays to fingerprint the source cloud.
std::uint64_t fnv1a(const void* data, std::size_t bytes, std::uint64_t hash) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash ^= p[i];
        hash *= 1099511628211ull;
    }
    return hash;
}

std::uint64_t content_hash(const SplatCloud& cloud, const std::vector<std::uint32_t>* order = nullptr) {
    std::uint64_t hash = 14695981039346656037ull;
    const std::uint64_t meta[2] = {cloud.count, static_cast<std::uint64_t>(cloud.sh_degree)};
    hash = fnv1a(meta, sizeof(meta), hash);
    if (order == nullptr) {
        hash = fnv1a(cloud.positions.data(), cloud.positions.size() * sizeof(float), hash);
        hash = fnv1a(cloud.log_scales.data(), cloud.log_scales.size() * sizeof(float), hash);
        hash = fnv1a(cloud.rotations.data(), cloud.rotations.size() * sizeof(float), hash);
        hash = fnv1a(cloud.opacities.data(), cloud.opacities.size() * sizeof(float), hash);
        hash = fnv1a(cloud.dc.data(), cloud.dc.size() * sizeof(float), hash);
        hash = fnv1a(cloud.sh.data(), cloud.sh.size() * sizeof(float), hash);
        return hash;
    }
    const std::size_t n = cloud.count;
    for (std::size_t dst = 0; dst < n; ++dst)
        hash = fnv1a(cloud.positions.data() + 3 * static_cast<std::size_t>((*order)[dst]), 3 * sizeof(float),
                     hash);
    for (std::size_t dst = 0; dst < n; ++dst)
        hash = fnv1a(cloud.log_scales.data() + 3 * static_cast<std::size_t>((*order)[dst]),
                     3 * sizeof(float), hash);
    for (std::size_t dst = 0; dst < n; ++dst)
        hash = fnv1a(cloud.rotations.data() + 4 * static_cast<std::size_t>((*order)[dst]), 4 * sizeof(float),
                     hash);
    for (std::size_t dst = 0; dst < n; ++dst)
        hash = fnv1a(cloud.opacities.data() + static_cast<std::size_t>((*order)[dst]), sizeof(float), hash);
    for (std::size_t dst = 0; dst < n; ++dst)
        hash = fnv1a(cloud.dc.data() + 3 * static_cast<std::size_t>((*order)[dst]), 3 * sizeof(float), hash);
    const std::size_t rest3 = 3 * static_cast<std::size_t>(sh_rest_coeffs(cloud.sh_degree));
    if (rest3 > 0) {
        for (std::size_t dst = 0; dst < n; ++dst)
            hash = fnv1a(cloud.sh.data() + rest3 * static_cast<std::size_t>((*order)[dst]),
                         rest3 * sizeof(float), hash);
    }
    return hash;
}

Result<PackHeader> validate_pack_header(const PackHeader& header) {
    using R = Result<PackHeader>;
    if (header.magic != kPackMagic) return R::failure("not a PocketSplat pack (bad magic)");
    // v2 is v3 without a palette: its word 28 was reserved (written 0) and scale_rot word 2's high
    // 16 bits were zero, so it reads as a direct-SH1 v3 pack. v1 (center-only chunk AABBs, unsafe
    // to cull with) stays rejected.
    if (header.version != kPackVersion && header.version != kPackMinVersion) {
        return R::failure("unsupported pack version " + std::to_string(header.version));
    }
    if (header.version < 3 && header.palette_flags != 0) return R::failure("v2 pack sets its reserved word");
    if (header.sh_degree > 1) return R::failure("pack header carries invalid SH degree");
    if (header.flags() != 0) return R::failure("pack header sets unknown flags");
    if (header.palette_count() != 0 && (header.sh_degree != 1 || header.palette_count() > kMaxPaletteSize)) {
        return R::failure("pack header carries an invalid SH1 palette");
    }
    return R::success(header);
}

bool read_exact_stream(std::istream& in, void* dst, std::uint64_t bytes) {
    auto* p = static_cast<char*>(dst);
    constexpr std::uint64_t kMaxChunk = 64ull * 1024ull * 1024ull;
    while (bytes > 0) {
        const std::uint64_t step = std::min(bytes, kMaxChunk);
        in.read(p, static_cast<std::streamsize>(step));
        if (static_cast<std::uint64_t>(in.gcount()) != step) return false;
        p += step;
        bytes -= step;
    }
    return true;
}

Result<void*> validate_build_inputs(const SplatCloud& cloud, const Sh1Palette* palette) {
    using R = Result<void*>;
    if (cloud.sh_degree != 0 && cloud.sh_degree != 1) {
        return R::failure("GPU pack supports SH degree 0 or 1 only, got degree " +
                          std::to_string(cloud.sh_degree) + " (truncate first)");
    }
    if (!cloud.valid_sizes()) return R::failure("SplatCloud has inconsistent array sizes");
    if (cloud.count > std::numeric_limits<std::uint32_t>::max()) {
        return R::failure("splat count exceeds the pack's 32-bit limit");
    }
    const std::size_t n = cloud.count;
    if (palette != nullptr) {
        if (cloud.sh_degree != 1) return R::failure("an SH1 palette needs an SH degree 1 cloud");
        const std::uint32_t k = palette->size();
        if (k == 0 || k > kMaxPaletteSize ||
            palette->centroids.size() != static_cast<std::size_t>(kSh1Dims) * k) {
            return R::failure("SH1 palette must hold 1..65536 entries of 9 coefficients");
        }
        if (palette->labels.size() != n) {
            return R::failure("palette labels (" + std::to_string(palette->labels.size()) +
                              ") do not match the splat count (" + std::to_string(n) + ")");
        }
        for (std::uint16_t label : palette->labels) {
            if (label >= k) return R::failure("palette label out of range");
        }
    }
    return R::success(nullptr);
}

std::uint32_t snorm8(float v) {
    const long q = std::lround(std::clamp(v, -1.0f, 1.0f) * 127.0f);
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q)));
}

std::uint32_t unorm8(float v) {
    return static_cast<std::uint32_t>(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f));
}

float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// One SH1 entry (9 coefficients, coefficient-major) as 3 uint32 lanes: 9 snorm8 of sh / scale,
// bytes 9-11 zero.
void encode_sh1(const float* sh, float inv_scale, std::uint32_t* out) {
    std::uint32_t bytes[9] = {};
    for (int k = 0; k < 9; ++k) bytes[k] = snorm8(sh[k] * inv_scale);
    out[0] = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);
    out[1] = bytes[4] | (bytes[5] << 8) | (bytes[6] << 16) | (bytes[7] << 24);
    out[2] = bytes[8];
}

}  // namespace

std::vector<std::uint8_t> GpuPack::serialize() const {
    std::vector<std::uint8_t> out(sizeof(PackHeader) + positions.size() * sizeof(float) +
                                  scale_rot.size() * sizeof(std::uint32_t) +
                                  color.size() * sizeof(std::uint32_t) + sh1.size() * sizeof(std::uint32_t) +
                                  chunks.size() * sizeof(float));
    std::uint8_t* p = out.data();
    const auto append = [&p](const void* data, std::size_t bytes) {
        std::memcpy(p, data, bytes);
        p += bytes;
    };
    append(&header, sizeof(header));
    append(positions.data(), positions.size() * sizeof(float));
    append(scale_rot.data(), scale_rot.size() * sizeof(std::uint32_t));
    append(color.data(), color.size() * sizeof(std::uint32_t));
    append(sh1.data(), sh1.size() * sizeof(std::uint32_t));
    append(chunks.data(), chunks.size() * sizeof(float));
    return out;
}

Result<GpuPack> build_pack_impl(const SplatCloud& cloud, const std::vector<std::uint32_t>* order,
                                const Sh1Palette* palette, bool compute_hash) {
    using R = Result<GpuPack>;
    if (Result<void*> check = validate_build_inputs(cloud, palette); !check) {
        return R::failure(check.error());
    }
    const std::size_t n = cloud.count;

    GpuPack pack;
    pack.header.count = static_cast<std::uint32_t>(n);
    pack.header.sh_degree = static_cast<std::uint32_t>(cloud.sh_degree);
    pack.header.source_hash = compute_hash ? content_hash(cloud, order) : 0ull;

    // SH1 palette or direct scale setup.
    float inv_sh1_scale = 0.0f;
    const bool direct_sh1 = palette == nullptr && cloud.sh_degree == 1;
    if (palette != nullptr) {
        const std::uint32_t k = palette->size();
        std::vector<char> used(k, 0);
        for (std::uint16_t label : palette->labels) used[label] = 1;
        float max_abs = 0.0f;
        for (std::size_t e = 0; e < k; ++e) {
            if (used[e] == 0) continue;
            for (std::size_t c = 0; c < static_cast<std::size_t>(kSh1Dims); ++c)
                max_abs = std::max(max_abs, std::abs(palette->centroids[kSh1Dims * e + c]));
        }
        pack.header.sh1_scale = max_abs > 0.0f ? max_abs : 1.0f;
        pack.header.palette_flags = k;
        inv_sh1_scale = 1.0f / pack.header.sh1_scale;
        pack.sh1.resize(3 * static_cast<std::size_t>(k));
        for (std::size_t e = 0; e < k; ++e)
            encode_sh1(palette->centroids.data() + kSh1Dims * e, inv_sh1_scale, pack.sh1.data() + 3 * e);
    } else if (direct_sh1) {
        float max_abs = 0.0f;
        for (float v : cloud.sh) max_abs = std::max(max_abs, std::abs(v));
        pack.header.sh1_scale = max_abs > 0.0f ? max_abs : 1.0f;
        inv_sh1_scale = 1.0f / pack.header.sh1_scale;
        pack.sh1.resize(3 * n);
    }

    if (n == 0) {
        for (int c = 0; c < 3; ++c) pack.header.aabb_min[c] = pack.header.aabb_max[c] = 0.0f;
        return R::success(std::move(pack));
    }

    const std::size_t chunk_count = pack.chunk_count();
    pack.positions.resize(3 * n);
    pack.scale_rot.resize(3 * n);
    pack.color.resize(n);
    pack.chunks.resize(static_cast<std::size_t>(kChunkFloats) * chunk_count);

    // Single fused pass over chunks: copies/permutes positions, packs fp16 log-scales & snorm8
    // sign-canonicalized quaternions, RGBA8 display color & alpha, optional direct SH1, and builds
    // conservative 3-sigma chunk cull AABBs + importance_max while computing exp(log_scale) ONCE.
    const std::size_t hw = std::clamp<std::size_t>(std::thread::hardware_concurrency(), 1, 6);
    const std::size_t num_threads = chunk_count >= 64 ? std::min(hw, chunk_count) : 1;
    std::vector<std::array<float, 3>> thread_min(num_threads, {std::numeric_limits<float>::max(),
                                                               std::numeric_limits<float>::max(),
                                                               std::numeric_limits<float>::max()});
    std::vector<std::array<float, 3>> thread_max(num_threads, {std::numeric_limits<float>::lowest(),
                                                               std::numeric_limits<float>::lowest(),
                                                               std::numeric_limits<float>::lowest()});

    const auto worker = [&](std::size_t tid, std::size_t c_begin, std::size_t c_end) {
        float gmn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                        std::numeric_limits<float>::max()};
        float gmx[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                        std::numeric_limits<float>::lowest()};
        const std::uint32_t* order_ptr = order != nullptr ? order->data() : nullptr;
        const std::uint16_t* labels_ptr = palette != nullptr ? palette->labels.data() : nullptr;

        for (std::size_t chunk = c_begin; chunk < c_end; ++chunk) {
            const std::size_t begin = chunk * kPackChunkSize;
            const std::size_t end = std::min(n, begin + kPackChunkSize);
            float mn[3] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::max(),
                           std::numeric_limits<float>::max()};
            float mx[3] = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::lowest(),
                           std::numeric_limits<float>::lowest()};
            float importance_max = 0.0f;

            for (std::size_t dst = begin; dst < end; ++dst) {
                const std::size_t src = order_ptr != nullptr ? static_cast<std::size_t>(order_ptr[dst]) : dst;

                const float px = cloud.positions[3 * src + 0];
                const float py = cloud.positions[3 * src + 1];
                const float pz = cloud.positions[3 * src + 2];
                pack.positions[3 * dst + 0] = px;
                pack.positions[3 * dst + 1] = py;
                pack.positions[3 * dst + 2] = pz;
                gmn[0] = std::min(gmn[0], px);
                gmn[1] = std::min(gmn[1], py);
                gmn[2] = std::min(gmn[2], pz);
                gmx[0] = std::max(gmx[0], px);
                gmx[1] = std::max(gmx[1], py);
                gmx[2] = std::max(gmx[2], pz);

                const float lsx = cloud.log_scales[3 * src + 0];
                const float lsy = cloud.log_scales[3 * src + 1];
                const float lsz = cloud.log_scales[3 * src + 2];
                const std::uint32_t hx = glm::packHalf1x16(lsx);
                const std::uint32_t hy = glm::packHalf1x16(lsy);
                const std::uint32_t hz = glm::packHalf1x16(lsz);

                float q[4] = {cloud.rotations[4 * src + 0], cloud.rotations[4 * src + 1],
                              cloud.rotations[4 * src + 2], cloud.rotations[4 * src + 3]};
                if (q[0] < 0.0f) {
                    q[0] = -q[0];
                    q[1] = -q[1];
                    q[2] = -q[2];
                    q[3] = -q[3];
                }
                const std::uint32_t entry = labels_ptr != nullptr ? labels_ptr[src] : 0u;
                pack.scale_rot[3 * dst + 0] = hx | (hy << 16);
                pack.scale_rot[3 * dst + 1] = hz | (snorm8(q[0]) << 16) | (snorm8(q[1]) << 24);
                pack.scale_rot[3 * dst + 2] = snorm8(q[2]) | (snorm8(q[3]) << 8) | (entry << 16);

                const float alpha = sigmoid(cloud.opacities[src]);
                const std::uint32_t r = unorm8(0.5f + kShC0 * cloud.dc[3 * src + 0]);
                const std::uint32_t g = unorm8(0.5f + kShC0 * cloud.dc[3 * src + 1]);
                const std::uint32_t b = unorm8(0.5f + kShC0 * cloud.dc[3 * src + 2]);
                const std::uint32_t a = unorm8(alpha);
                pack.color[dst] = r | (g << 8) | (b << 16) | (a << 24);

                if (direct_sh1) {
                    encode_sh1(cloud.sh.data() + 9 * src, inv_sh1_scale, pack.sh1.data() + 3 * dst);
                }

                // Compute exp(log_scale) once per axis and reuse for both cull radius and importance.
                const float sx = std::exp(lsx);
                const float sy = std::exp(lsy);
                const float sz = std::exp(lsz);
                const float radius = 3.0f * std::max({sx, sy, sz});
                mn[0] = std::min(mn[0], px - radius);
                mn[1] = std::min(mn[1], py - radius);
                mn[2] = std::min(mn[2], pz - radius);
                mx[0] = std::max(mx[0], px + radius);
                mx[1] = std::max(mx[1], py + radius);
                mx[2] = std::max(mx[2], pz + radius);
                importance_max = std::max(importance_max, alpha * (sx * sy + sy * sz + sz * sx));
            }

            float* out = pack.chunks.data() + static_cast<std::size_t>(kChunkFloats) * chunk;
            out[0] = mn[0];
            out[1] = mn[1];
            out[2] = mn[2];
            out[3] = mx[0];
            out[4] = mx[1];
            out[5] = mx[2];
            out[6] = importance_max;
        }

        for (int c = 0; c < 3; ++c) {
            thread_min[tid][static_cast<std::size_t>(c)] = gmn[c];
            thread_max[tid][static_cast<std::size_t>(c)] = gmx[c];
        }
    };

    if (num_threads <= 1) {
        worker(0, 0, chunk_count);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(num_threads);
        const std::size_t per = (chunk_count + num_threads - 1) / num_threads;
        for (std::size_t t = 0; t < num_threads; ++t) {
            const std::size_t c_begin = t * per;
            const std::size_t c_end = std::min(chunk_count, c_begin + per);
            if (c_begin >= c_end) break;
            threads.emplace_back(worker, t, c_begin, c_end);
        }
        for (auto& th : threads) th.join();
    }

    for (int c = 0; c < 3; ++c) {
        float mn = std::numeric_limits<float>::max();
        float mx = std::numeric_limits<float>::lowest();
        for (std::size_t t = 0; t < num_threads; ++t) {
            mn = std::min(mn, thread_min[t][static_cast<std::size_t>(c)]);
            mx = std::max(mx, thread_max[t][static_cast<std::size_t>(c)]);
        }
        pack.header.aabb_min[c] = mn;
        pack.header.aabb_max[c] = mx;
    }

    return R::success(std::move(pack));
}

Result<GpuPack> build_pack(const SplatCloud& cloud, const Sh1Palette* palette, bool compute_hash) {
    return build_pack_impl(cloud, nullptr, palette, compute_hash);
}

Result<GpuPack> build_morton_pack(const SplatCloud& cloud, const float aabb_min[3],
                                  const float aabb_max[3], bool compute_hash, const Sh1Palette* palette) {
    if (Result<void*> check = validate_build_inputs(cloud, palette); !check) {
        return Result<GpuPack>::failure(check.error());
    }
    if (cloud.count < 2) {
        return build_pack_impl(cloud, nullptr, palette, compute_hash);
    }
    const Aabb scene{{aabb_min[0], aabb_min[1], aabb_min[2]}, {aabb_max[0], aabb_max[1], aabb_max[2]}};
    const std::vector<std::uint32_t> order =
        compute_morton_order(cloud.positions.data(), cloud.count, 3 * sizeof(float), scene);
    return build_pack_impl(cloud, &order, palette, compute_hash);
}

Result<GpuPack> parse_pack(const std::vector<std::uint8_t>& bytes) {
    using R = Result<GpuPack>;
    Result<PackHeader> header = parse_pack_header(bytes);
    if (!header) return R::failure(header.error());

    GpuPack pack;
    pack.header = header.value();
    const std::size_t n = pack.header.count;
    pack.positions.resize(3 * n);
    pack.scale_rot.resize(3 * n);
    pack.color.resize(n);
    const std::size_t sh1_entries =
        pack.header.sh_degree != 1 ? 0 : (pack.has_palette() ? pack.header.palette_count() : n);
    pack.sh1.resize(3 * sh1_entries);
    pack.chunks.resize(static_cast<std::size_t>(kChunkFloats) * pack.chunk_count());

    const std::size_t expected = sizeof(PackHeader) + pack.positions.size() * sizeof(float) +
                                 pack.scale_rot.size() * sizeof(std::uint32_t) +
                                 pack.color.size() * sizeof(std::uint32_t) +
                                 pack.sh1.size() * sizeof(std::uint32_t) + pack.chunks.size() * sizeof(float);
    if (bytes.size() != expected) {
        return R::failure("pack size mismatch: " + std::to_string(bytes.size()) + " bytes, header implies " +
                          std::to_string(expected));
    }
    const std::uint8_t* p = bytes.data() + sizeof(PackHeader);
    const auto take = [&p](void* dst, std::size_t count_bytes) {
        std::memcpy(dst, p, count_bytes);
        p += count_bytes;
    };
    take(pack.positions.data(), pack.positions.size() * sizeof(float));
    take(pack.scale_rot.data(), pack.scale_rot.size() * sizeof(std::uint32_t));
    take(pack.color.data(), pack.color.size() * sizeof(std::uint32_t));
    take(pack.sh1.data(), pack.sh1.size() * sizeof(std::uint32_t));
    take(pack.chunks.data(), pack.chunks.size() * sizeof(float));
    if (pack.has_palette()) {
        const std::uint32_t k = pack.header.palette_count();
        for (std::size_t i = 0; i < n; ++i) {
            if ((pack.scale_rot[3 * i + 2] >> 16) >= k) {
                return R::failure("palette index out of range at splat " + std::to_string(i));
            }
        }
    }
    return R::success(std::move(pack));
}

Result<PackHeader> parse_pack_header(const std::vector<std::uint8_t>& bytes) {
    using R = Result<PackHeader>;
    if (bytes.size() < sizeof(PackHeader)) return R::failure("pack data is smaller than the 64-byte header");
    PackHeader header;
    std::memcpy(&header, bytes.data(), sizeof(header));
    return validate_pack_header(header);
}

Result<GpuPack> parse_pack_file(const std::filesystem::path& path) {
    using R = Result<GpuPack>;
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return R::failure("cannot open '" + path.string() + "'");
    const std::streamoff raw_size = file.tellg();
    if (raw_size < static_cast<std::streamoff>(sizeof(PackHeader))) {
        return R::failure("pack data is smaller than the 64-byte header");
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(raw_size);
    file.seekg(0);

    PackHeader raw_header;
    if (!read_exact_stream(file, &raw_header, sizeof(raw_header))) {
        return R::failure("read failed for '" + path.string() + "'");
    }
    Result<PackHeader> header = validate_pack_header(raw_header);
    if (!header) return R::failure(header.error());

    const std::uint64_t n = header.value().count;
    const std::uint64_t sh1_entries = header.value().sh_degree != 1
                                          ? 0
                                          : (header.value().palette_count() != 0
                                                 ? static_cast<std::uint64_t>(header.value().palette_count())
                                                 : n);
    const std::uint64_t chunk_count = (n + kPackChunkSize - 1) / kPackChunkSize;
    const std::uint64_t pos_bytes = 3 * n * sizeof(float);
    const std::uint64_t scale_rot_bytes = 3 * n * sizeof(std::uint32_t);
    const std::uint64_t color_bytes = n * sizeof(std::uint32_t);
    const std::uint64_t sh1_bytes = 3 * sh1_entries * sizeof(std::uint32_t);
    const std::uint64_t chunks_bytes =
        static_cast<std::uint64_t>(kChunkFloats) * chunk_count * sizeof(float);
    const std::uint64_t expected =
        sizeof(PackHeader) + pos_bytes + scale_rot_bytes + color_bytes + sh1_bytes + chunks_bytes;
    if (file_size != expected) {
        return R::failure("pack size mismatch: " + std::to_string(file_size) + " bytes, header implies " +
                          std::to_string(expected));
    }

    GpuPack pack;
    pack.header = header.value();
    pack.positions.resize(static_cast<std::size_t>(3 * n));
    pack.scale_rot.resize(static_cast<std::size_t>(3 * n));
    pack.color.resize(static_cast<std::size_t>(n));
    pack.sh1.resize(static_cast<std::size_t>(3 * sh1_entries));
    pack.chunks.resize(static_cast<std::size_t>(static_cast<std::uint64_t>(kChunkFloats) * chunk_count));

    if (!read_exact_stream(file, pack.positions.data(), pos_bytes) ||
        !read_exact_stream(file, pack.scale_rot.data(), scale_rot_bytes) ||
        !read_exact_stream(file, pack.color.data(), color_bytes) ||
        !read_exact_stream(file, pack.sh1.data(), sh1_bytes) ||
        !read_exact_stream(file, pack.chunks.data(), chunks_bytes)) {
        return R::failure("read failed for '" + path.string() + "'");
    }

    if (pack.has_palette()) {
        const std::uint32_t k = pack.header.palette_count();
        for (std::size_t i = 0; i < static_cast<std::size_t>(n); ++i) {
            if ((pack.scale_rot[3 * i + 2] >> 16) >= k) {
                return R::failure("palette index out of range at splat " + std::to_string(i));
            }
        }
    }
    return R::success(std::move(pack));
}

GpuPack subset_pack(const GpuPack& pack, std::size_t max_count, std::vector<std::uint32_t>* kept,
                    float core_quantile) {
    const std::size_t n = pack.header.count;
    const auto log_scale = [&](std::size_t i, int axis) {
        const std::uint32_t w = pack.scale_rot[3 * i + (axis == 2 ? 1u : 0u)];
        const auto bits = static_cast<std::uint16_t>(axis == 1 ? (w >> 16) : (w & 0xFFFFu));
        return glm::unpackHalf1x16(bits);
    };
    std::vector<std::uint32_t> index;
    if (n <= max_count) {
        index.resize(n);
        for (std::size_t i = 0; i < n; ++i) index[i] = static_cast<std::uint32_t>(i);
        if (kept != nullptr) *kept = std::move(index);
        return pack;
    }
    std::vector<float> imp(n);
    for (std::size_t i = 0; i < n; ++i) {
        const float alpha = static_cast<float>(pack.color[i] >> 24) / 255.0f;
        const float sx = std::exp(log_scale(i, 0)), sy = std::exp(log_scale(i, 1)),
                    sz = std::exp(log_scale(i, 2));
        imp[i] = alpha * (sx * sy + sy * sz + sz * sx);
    }
    const std::vector<char> keep = select_budget(pack.positions.data(), imp, max_count, core_quantile);
    const std::size_t count = std::min(n, max_count);
    index.reserve(count);
    for (std::size_t i = 0; i < n; ++i) {
        if (keep[i] != 0) index.push_back(static_cast<std::uint32_t>(i));
    }

    GpuPack out;
    out.header = pack.header;
    out.header.count = static_cast<std::uint32_t>(index.size());
    // Direct SH1 is selected per splat; a palette is shared and kept whole, and the indices
    // travel in the copied scale_rot words.
    const bool sh1 = !pack.sh1.empty() && !pack.has_palette();
    out.positions.resize(3 * index.size());
    out.scale_rot.resize(3 * index.size());
    out.color.resize(index.size());
    if (sh1) out.sh1.resize(3 * index.size());
    if (pack.has_palette()) out.sh1 = pack.sh1;
    for (int c = 0; c < 3; ++c) {
        out.header.aabb_min[c] = std::numeric_limits<float>::max();
        out.header.aabb_max[c] = std::numeric_limits<float>::lowest();
    }
    for (std::size_t k = 0; k < index.size(); ++k) {
        const std::size_t i = index[k];
        for (std::size_t c = 0; c < 3; ++c) {
            out.positions[3 * k + c] = pack.positions[3 * i + c];
            out.scale_rot[3 * k + c] = pack.scale_rot[3 * i + c];
            if (sh1) out.sh1[3 * k + c] = pack.sh1[3 * i + c];
            out.header.aabb_min[c] = std::min(out.header.aabb_min[c], out.positions[3 * k + c]);
            out.header.aabb_max[c] = std::max(out.header.aabb_max[c], out.positions[3 * k + c]);
        }
        out.color[k] = pack.color[i];
    }
    if (index.empty()) {
        for (int c = 0; c < 3; ++c) out.header.aabb_min[c] = out.header.aabb_max[c] = 0.0f;
    }
    // Chunk cull bounds as build_pack: center +/- 3 x the largest scale, and the importance max.
    out.chunks.resize(static_cast<std::size_t>(kChunkFloats) * out.chunk_count());
    for (std::size_t chunk = 0; chunk < out.chunk_count(); ++chunk) {
        const std::size_t begin = chunk * kPackChunkSize;
        const std::size_t end = std::min(index.size(), begin + kPackChunkSize);
        float mn[3], mx[3];
        std::fill_n(mn, 3, std::numeric_limits<float>::max());
        std::fill_n(mx, 3, std::numeric_limits<float>::lowest());
        float importance_max = 0.0f;
        for (std::size_t k = begin; k < end; ++k) {
            const std::size_t i = index[k];
            const float r = 3.0f * std::exp(std::max({log_scale(i, 0), log_scale(i, 1), log_scale(i, 2)}));
            for (std::size_t c = 0; c < 3; ++c) {
                mn[c] = std::min(mn[c], out.positions[3 * k + c] - r);
                mx[c] = std::max(mx[c], out.positions[3 * k + c] + r);
            }
            importance_max = std::max(importance_max, imp[i]);
        }
        float* dst = out.chunks.data() + kChunkFloats * chunk;
        for (int c = 0; c < 3; ++c) {
            dst[c] = mn[c];
            dst[3 + c] = mx[c];
        }
        dst[6] = importance_max;
    }
    imp = {};
    if (kept != nullptr) *kept = std::move(index);
    return out;
}

Result<SegmentPlan> plan_segments(std::uint64_t count, std::uint64_t max_binding_bytes,
                                  std::uint64_t max_workgroups_x, std::uint32_t bytes_per_splat,
                                  std::uint64_t forced) {
    using R = Result<SegmentPlan>;
    if (count == 0) return R::failure("cannot plan segments for an empty scene");
    if (count > kMaxGpuSplats) {
        return R::failure("the scene has " + std::to_string(count) +
                          " splats, the renderer indexes at most " + std::to_string(kMaxGpuSplats));
    }
    if (bytes_per_splat == 0) return R::failure("bytes per splat must be positive");
    const std::uint64_t by_binding = max_binding_bytes / bytes_per_splat;
    const std::uint64_t by_dispatch = max_workgroups_x * kPackChunkSize;
    std::uint64_t size =
        std::min({by_binding, by_dispatch, kMaxGpuSplats}) / kSegmentGranule * kSegmentGranule;
    if (size == 0) {
        return R::failure("this GPU cannot hold one segment of " + std::to_string(kSegmentGranule) +
                          " splats (maxStorageBufferRange " + std::to_string(max_binding_bytes) +
                          ", maxComputeWorkGroupCount " + std::to_string(max_workgroups_x) + ")");
    }
    if (forced != 0) {
        if (forced % kSegmentGranule != 0 || forced > size) {
            return R::failure("a forced segment size must be a multiple of " +
                              std::to_string(kSegmentGranule) + " up to " + std::to_string(size) + ", got " +
                              std::to_string(forced));
        }
        size = forced;
    }
    SegmentPlan plan;
    plan.segment_splats = static_cast<std::uint32_t>(size);
    plan.segment_count = static_cast<std::uint32_t>((count + size - 1) / size);
    return R::success(plan);
}

std::uint64_t gpu_bytes_per_splat(const PackHeader& header, bool coverage) {
    std::uint64_t bytes = 12 + 12 + 4 + 1;  // pos, scale_rot, color, chunk bounds + list (rounded up)
    if (header.sh_degree >= 1 && header.palette_count() == 0) bytes += 12;
    if (coverage) bytes += 4;
    return bytes;
}

std::uint64_t max_splats_for_memory(std::uint64_t budget_bytes, std::uint64_t fixed_bytes,
                                    std::uint64_t bytes_per_splat) {
    if (bytes_per_splat == 0 || fixed_bytes >= budget_bytes) return 0;
    return std::min((budget_bytes - fixed_bytes) / bytes_per_splat, kMaxGpuSplats);
}

}  // namespace splatcore
