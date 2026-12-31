#pragma once

// Native Screened Poisson Surface Reconstruction + Kazhdan SurfaceTrimmer density trimming.
// Header-only C++17 implementation usable both from Android JNI (poisson_jni.cpp) and host tests.
// Uses vendored MIT-licensed mkazhdan/PoissonRecon (Adaptive Solvers v18.76).

#include "thirdparty/poisson/PreProcessor.h"
#include "thirdparty/poisson/Reconstructors.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace easyscan {

struct PoissonParams {
    int depth = 11;                 // Max octree depth (clamped to [5, 12])
    float samplesPerNode = 1.5f;    // Min samples per octree node (1.0 crisp .. 40.0 ultra smooth)
    float pointWeight = 4.0f;       // Screened interpolation weight (0.0 unscreened .. 16.0+ tight)
    float scale = 1.15f;            // Bounding cube scale padding (1.05 .. 2.00)
    // Density trimming control:
    //   <= 0.0f : disabled (watertight closed mesh, no trimming)
    //   (0, 1]  : adaptive relative-depth trimming (0.25=gentle, 0.50=balanced, 0.70=firm, 0.90=strict)
    //   > 1.0f  : explicit Kazhdan --trim absolute density value
    float trimLevel = 0.50f;
    float islandAreaRatio = 0.005f; // Remove disconnected components < fraction of total surface area (0..0.25)
    float holeFillRatio = 0.001f;   // Merge tiny trimmed holes < fraction of total surface area (0..0.25)
    int degree = 2;                 // B-spline FEM degree: 1 = Linear (fast), 2 = Quadratic (C1 smooth)
    int boundaryType = 0;           // 0 = Neumann (natural close), 1 = Dirichlet (tight closed shell)
    float normalRadiusScale = 1.0f; // PCA neighborhood radius multiplier for unoriented clouds (0.4..4.0)
    int normalSmoothPasses = 1;     // Edge-preserving bilateral normal smoothing passes (0..6)
    int numThreads = 4;             // Worker threads (BIG + PRIME cores on mobile)
    bool toMillimetres = true;      // Scale written STL/PLY coordinates by 1000
};

struct PoissonResult {
    int triangles = 0;
    int vertices = 0;
    int rawTriangles = 0;
    float densityMin = 0.0f;
    float densityP50 = 0.0f;
    float densityP75 = 0.0f;
    float densityMax = 0.0f;
    float trimThresholdUsed = 0.0f;
    double normalMs = 0.0;
    double solveMs = 0.0;
    double trimMs = 0.0;
    double writeMs = 0.0;
    double totalMs = 0.0;
    std::string errorMsg;
};

namespace detail {

// RGBColor auxiliary data type for joint color extrapolation inside PoissonRecon.
struct PoissonRGB {
    float r = 0.0f, g = 0.0f, b = 0.0f;
    PoissonRGB() = default;
    PoissonRGB(float rr, float gg, float bb) : r(rr), g(gg), b(bb) {}
    PoissonRGB& operator+=(const PoissonRGB& c) { r += c.r; g += c.g; b += c.b; return *this; }
    PoissonRGB& operator*=(float s) { r *= s; g *= s; b *= s; return *this; }
    PoissonRGB& operator/=(float s) { float inv = 1.0f / s; r *= inv; g *= inv; b *= inv; return *this; }
    PoissonRGB operator+(const PoissonRGB& c) const { return { r + c.r, g + c.g, b + c.b }; }
    PoissonRGB operator*(float s) const { return { r * s, g * s, b * s }; }
    PoissonRGB operator/(float s) const { float inv = 1.0f / s; return { r * inv, g * inv, b * inv }; }
};

} // namespace detail
} // namespace easyscan

namespace PoissonRecon {
template<>
struct Atomic<easyscan::detail::PoissonRGB> {
    static void Add(volatile easyscan::detail::PoissonRGB& a, const easyscan::detail::PoissonRGB& b) {
        Atomic<float>::Add(a.r, b.r);
        Atomic<float>::Add(a.g, b.g);
        Atomic<float>::Add(a.b, b.b);
    }
};
} // namespace PoissonRecon

namespace easyscan {
namespace detail {

struct MeshVertex {
    float x = 0, y = 0, z = 0;
    float nx = 0, ny = 0, nz = 1;
    float r = 0.8f, g = 0.8f, b = 0.8f;
    float density = 0.0f;
};

struct MeshData {
    std::vector<MeshVertex> verts;
    std::vector<std::array<uint32_t, 3>> tris;
    bool hasColor = false;
};

// ---------------- In-memory Oriented Sample Streams ----------------

class ArrayOrientedSampleStream
    : public PoissonRecon::Reconstructor::InputOrientedSampleStream<float, 3> {
public:
    ArrayOrientedSampleStream(const float* xyzNxyz, const float* weights, int count, float invMeanW)
        : xyzNxyz_(xyzNxyz), weights_(weights), count_(count), invMeanW_(invMeanW) {}

    void reset() override { cur_ = 0; }

    bool read(PoissonRecon::Point<float, 3>& p, PoissonRecon::Point<float, 3>& n) override {
        while (cur_ < count_) {
            const int i = cur_++;
            const float* src = xyzNxyz_ + static_cast<size_t>(i) * 6;
            const float px = src[0], py = src[1], pz = src[2];
            const float nx = src[3], ny = src[4], nz = src[5];
            const float nl2 = nx * nx + ny * ny + nz * nz;
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                !std::isfinite(nl2) || nl2 <= 1e-10f) {
                continue;
            }
            const float invNl = 1.0f / std::sqrt(nl2);
            float w = 1.0f;
            if (weights_) {
                float rawW = weights_[i];
                if (!std::isfinite(rawW) || rawW <= 0.0f) continue;
                w = std::clamp(rawW * invMeanW_, 0.05f, 20.0f);
            }
            p[0] = px; p[1] = py; p[2] = pz;
            n[0] = nx * invNl * w;
            n[1] = ny * invNl * w;
            n[2] = nz * invNl * w;
            return true;
        }
        return false;
    }

private:
    const float* xyzNxyz_;
    const float* weights_;
    int count_;
    float invMeanW_;
    int cur_ = 0;
};

class ArrayOrientedColorSampleStream
    : public PoissonRecon::Reconstructor::InputOrientedSampleStream<float, 3, PoissonRGB> {
public:
    ArrayOrientedColorSampleStream(
        const float* xyzNxyz, const uint8_t* rgb, const float* weights, int count, float invMeanW
    ) : xyzNxyz_(xyzNxyz), rgb_(rgb), weights_(weights), count_(count), invMeanW_(invMeanW) {}

    void reset() override { cur_ = 0; }

    bool read(PoissonRecon::Point<float, 3>& p, PoissonRecon::Point<float, 3>& n, PoissonRGB& c) override {
        while (cur_ < count_) {
            const int i = cur_++;
            const float* src = xyzNxyz_ + static_cast<size_t>(i) * 6;
            const float px = src[0], py = src[1], pz = src[2];
            const float nx = src[3], ny = src[4], nz = src[5];
            const float nl2 = nx * nx + ny * ny + nz * nz;
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
                !std::isfinite(nl2) || nl2 <= 1e-10f) {
                continue;
            }
            const float invNl = 1.0f / std::sqrt(nl2);
            float w = 1.0f;
            if (weights_) {
                float rawW = weights_[i];
                if (!std::isfinite(rawW) || rawW <= 0.0f) continue;
                w = std::clamp(rawW * invMeanW_, 0.05f, 20.0f);
            }
            p[0] = px; p[1] = py; p[2] = pz;
            n[0] = nx * invNl * w;
            n[1] = ny * invNl * w;
            n[2] = nz * invNl * w;
            const uint8_t* cp = rgb_ + static_cast<size_t>(i) * 3;
            c.r = static_cast<float>(cp[0]) * (1.0f / 255.0f);
            c.g = static_cast<float>(cp[1]) * (1.0f / 255.0f);
            c.b = static_cast<float>(cp[2]) * (1.0f / 255.0f);
            return true;
        }
        return false;
    }

private:
    const float* xyzNxyz_;
    const uint8_t* rgb_;
    const float* weights_;
    int count_;
    float invMeanW_;
    int cur_ = 0;
};

// ---------------- In-memory Output Vertex & Face Streams ----------------

class VectorVertexStream
    : public PoissonRecon::Reconstructor::OutputLevelSetVertexStream<float, 3> {
public:
    explicit VectorVertexStream(std::vector<MeshVertex>& out) : out_(out) {}
    size_t size() const override { return out_.size(); }
    size_t write(
        const PoissonRecon::Point<float, 3>& p,
        const PoissonRecon::Point<float, 3>& /*g*/,
        const float& density
    ) override {
        MeshVertex v;
        v.x = p[0]; v.y = p[1]; v.z = p[2];
        v.density = density;
        out_.push_back(v);
        return out_.size() - 1;
    }
private:
    std::vector<MeshVertex>& out_;
};

class VectorColorVertexStream
    : public PoissonRecon::Reconstructor::OutputLevelSetVertexStream<float, 3, PoissonRGB> {
public:
    explicit VectorColorVertexStream(std::vector<MeshVertex>& out) : out_(out) {}
    size_t size() const override { return out_.size(); }
    size_t write(
        const PoissonRecon::Point<float, 3>& p,
        const PoissonRecon::Point<float, 3>& /*g*/,
        const float& density,
        const PoissonRGB& c
    ) override {
        MeshVertex v;
        v.x = p[0]; v.y = p[1]; v.z = p[2];
        v.r = std::clamp(c.r, 0.0f, 1.0f);
        v.g = std::clamp(c.g, 0.0f, 1.0f);
        v.b = std::clamp(c.b, 0.0f, 1.0f);
        v.density = density;
        out_.push_back(v);
        return out_.size() - 1;
    }
private:
    std::vector<MeshVertex>& out_;
};

class VectorTriFaceStream : public PoissonRecon::Reconstructor::OutputFaceStream<2> {
public:
    explicit VectorTriFaceStream(std::vector<std::array<uint32_t, 3>>& tris) : tris_(tris) {}
    size_t size() const override { return tris_.size(); }
    size_t write(const std::vector<PoissonRecon::node_index_type>& poly) override {
        if (poly.size() < 3) return tris_.size();
        const uint32_t i0 = static_cast<uint32_t>(poly[0]);
        for (size_t k = 1; k + 1 < poly.size(); ++k) {
            tris_.push_back({ i0, static_cast<uint32_t>(poly[k]), static_cast<uint32_t>(poly[k + 1]) });
        }
        return tris_.size() - 1;
    }
private:
    std::vector<std::array<uint32_t, 3>>& tris_;
};

// ---------------- Kazhdan SurfaceTrimmer (In-Memory Exact Edge-Splitting + ComponentGraph) ----------------

inline uint64_t packUndirectedEdge(uint32_t a, uint32_t b) {
    if (a > b) std::swap(a, b);
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

inline uint64_t packHalfEdge(uint32_t a, uint32_t b) {
    return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
}

inline uint64_t oppositeHalfEdge(uint64_t he) {
    return (he << 32) | (he >> 32);
}

struct SmallPoly {
    uint32_t v[4] = {0, 0, 0, 0};
    uint8_t n = 0;
};

inline MeshVertex interpVertex(const MeshVertex& a, const MeshVertex& b, float trimVal) {
    const float denom = a.density - b.density;
    float t = (std::abs(denom) > 1e-12f) ? ((a.density - trimVal) / denom) : 0.5f;
    t = std::clamp(t, 0.0f, 1.0f);
    const float s = 1.0f - t;
    MeshVertex out;
    out.x = a.x * s + b.x * t;
    out.y = a.y * s + b.y * t;
    out.z = a.z * s + b.z * t;
    out.r = a.r * s + b.r * t;
    out.g = a.g * s + b.g * t;
    out.b = a.b * s + b.b * t;
    out.density = trimVal;
    return out;
}

inline double polyArea(const std::vector<MeshVertex>& verts, const SmallPoly& p) {
    auto triArea = [&](uint32_t i0, uint32_t i1, uint32_t i2) -> double {
        const auto& a = verts[i0];
        const auto& b = verts[i1];
        const auto& c = verts[i2];
        double e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
        double e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z;
        double cx = e1y * e2z - e1z * e2y;
        double cy = e1z * e2x - e1x * e2z;
        double cz = e1x * e2y - e1y * e2x;
        return 0.5 * std::sqrt(cx * cx + cy * cy + cz * cz);
    };
    if (p.n == 3) return triArea(p.v[0], p.v[1], p.v[2]);
    if (p.n == 4) return triArea(p.v[0], p.v[1], p.v[2]) + triArea(p.v[0], p.v[2], p.v[3]);
    return 0.0;
}

inline void splitTriangleByDensity(
    const std::array<uint32_t, 3>& tri,
    std::vector<MeshVertex>& verts,
    std::vector<SmallPoly>& ltPolys,
    std::vector<SmallPoly>& gtPolys,
    std::unordered_map<uint64_t, uint32_t>& edgeVerts,
    float trimVal
) {
    bool gt[3];
    int gtCount = 0;
    for (int j = 0; j < 3; ++j) {
        gt[j] = (verts[tri[j]].density > trimVal);
        if (gt[j]) ++gtCount;
    }
    if (gtCount == 3) {
        gtPolys.push_back({ { tri[0], tri[1], tri[2], 0 }, 3 });
        return;
    }
    if (gtCount == 0) {
        ltPolys.push_back({ { tri[0], tri[1], tri[2], 0 }, 3 });
        return;
    }

    // Rotate triangle so start is gt && (start-1) is lt (exact Kazhdan SplitPolygon order).
    int start = 0;
    for (; start < 3; ++start) {
        if (gt[start] && !gt[(start + 2) % 3]) break;
    }

    auto getSplitVert = [&](uint32_t u, uint32_t v) -> uint32_t {
        uint64_t key = packUndirectedEdge(u, v);
        auto it = edgeVerts.find(key);
        if (it != edgeVerts.end()) return it->second;
        uint32_t idx = static_cast<uint32_t>(verts.size());
        verts.push_back(interpVertex(verts[u], verts[v], trimVal));
        edgeVerts.emplace(key, idx);
        return idx;
    };

    const uint32_t v0 = tri[start];
    const uint32_t v1 = tri[(start + 1) % 3];
    const uint32_t v2 = tri[(start + 2) % 3];
    const uint32_t e20 = getSplitVert(v2, v0);

    if (gtCount == 1) {
        // v0 is gt; v1, v2 are lt -> split edges (v2,v0) and (v0,v1).
        const uint32_t e01 = getSplitVert(v0, v1);
        gtPolys.push_back({ { e20, v0, e01, 0 }, 3 });
        ltPolys.push_back({ { e01, v1, v2, e20 }, 4 });
    } else {
        // gtCount == 2: v0, v1 are gt; v2 is lt -> split edges (v2,v0) and (v1,v2).
        const uint32_t e12 = getSplitVert(v1, v2);
        gtPolys.push_back({ { e20, v0, v1, e12 }, 4 });
        ltPolys.push_back({ { e12, v2, e20, 0 }, 3 });
    }
}

inline void connectedComponentsOfPolys(
    const std::vector<SmallPoly>& polys,
    std::vector<std::vector<uint32_t>>& components
) {
    const size_t n = polys.size();
    components.clear();
    if (n == 0) return;

    std::vector<uint32_t> parent(n);
    for (size_t i = 0; i < n; ++i) parent[i] = static_cast<uint32_t>(i);
    auto findRoot = [&](uint32_t x) -> uint32_t {
        uint32_t r = x;
        while (parent[r] != r) r = parent[r];
        while (parent[x] != r) {
            uint32_t nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        return r;
    };

    std::unordered_map<uint64_t, uint32_t> edgeOwner;
    edgeOwner.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        const auto& p = polys[i];
        for (int j = 0; j < p.n; ++j) {
            uint64_t ek = packUndirectedEdge(p.v[j], p.v[(j + 1) % p.n]);
            auto [it, inserted] = edgeOwner.emplace(ek, static_cast<uint32_t>(i));
            if (!inserted) {
                uint32_t r1 = findRoot(it->second);
                uint32_t r2 = findRoot(static_cast<uint32_t>(i));
                if (r1 != r2) parent[r1] = r2;
            }
        }
    }

    std::unordered_map<uint32_t, uint32_t> rootToComp;
    for (size_t i = 0; i < n; ++i) {
        uint32_t r = findRoot(static_cast<uint32_t>(i));
        auto [it, inserted] = rootToComp.emplace(r, static_cast<uint32_t>(components.size()));
        if (inserted) components.emplace_back();
        components[it->second].push_back(static_cast<uint32_t>(i));
    }
}

struct CompNode {
    double area = 0.0;
    std::vector<CompNode*> neighbors;
    std::list<uint32_t> polyIndices;

    void mergeIntoFirstNeighbor() {
        auto popBack = [](std::vector<CompNode*>& vec, size_t idx) {
            vec[idx] = vec.back();
            vec.pop_back();
        };
        if (neighbors.empty()) return;
        for (CompNode* nb : neighbors) {
            for (int j = static_cast<int>(nb->neighbors.size()) - 1; j >= 0; --j) {
                if (nb->neighbors[j] == this) popBack(nb->neighbors, static_cast<size_t>(j));
            }
        }
        CompNode* first = neighbors[0];
        first->area += area;
        first->polyIndices.splice(first->polyIndices.end(), polyIndices);
        for (size_t i = 1; i < neighbors.size(); ++i) {
            CompNode* other = neighbors[i];
            first->area += other->area;
            first->polyIndices.splice(first->polyIndices.end(), other->polyIndices);
            for (CompNode* onb : other->neighbors) {
                for (int k = static_cast<int>(onb->neighbors.size()) - 1; k >= 0; --k) {
                    if (onb->neighbors[k] == other) popBack(onb->neighbors, static_cast<size_t>(k));
                }
                bool already = (onb == first);
                for (CompNode* fnb : first->neighbors) {
                    if (fnb == onb) { already = true; break; }
                }
                if (!already) {
                    first->neighbors.push_back(onb);
                    onb->neighbors.push_back(first);
                }
            }
            other->area = 0.0;
            other->neighbors.clear();
        }
        neighbors.clear();
        polyIndices.clear();
        area = 0.0;
    }
};

inline void trimMeshByDensity(
    MeshData& mesh,
    float trimVal,
    float holeFillRatio,
    float islandAreaRatio
) {
    if (mesh.tris.empty() || mesh.verts.empty()) return;

    std::vector<SmallPoly> ltPolys, gtPolys;
    ltPolys.reserve(mesh.tris.size() / 4);
    gtPolys.reserve(mesh.tris.size());
    std::unordered_map<uint64_t, uint32_t> edgeVerts;

    for (const auto& tri : mesh.tris) {
        splitTriangleByDensity(tri, mesh.verts, ltPolys, gtPolys, edgeVerts, trimVal);
    }

    // Kazhdan ComponentGraph: close tiny low-density holes (< holeFillRatio) & remove tiny islands (< islandAreaRatio).
    if (!gtPolys.empty() && (holeFillRatio > 0.0f || islandAreaRatio > 0.0f)) {
        std::vector<std::vector<uint32_t>> ltComps, gtComps;
        connectedComponentsOfPolys(ltPolys, ltComps);
        connectedComponentsOfPolys(gtPolys, gtComps);

        const size_t gtCompStart = ltComps.size();
        const uint32_t ltPolyOffset = static_cast<uint32_t>(ltPolys.size());

        std::vector<SmallPoly> allPolys;
        allPolys.reserve(ltPolys.size() + gtPolys.size());
        allPolys.insert(allPolys.end(), ltPolys.begin(), ltPolys.end());
        allPolys.insert(allPolys.end(), gtPolys.begin(), gtPolys.end());

        const size_t totalComps = ltComps.size() + gtComps.size();
        std::vector<CompNode> nodes(totalComps);

        double totalArea = 0.0;
        for (size_t c = 0; c < ltComps.size(); ++c) {
            for (uint32_t pi : ltComps[c]) {
                nodes[c].polyIndices.push_back(pi);
                nodes[c].area += polyArea(mesh.verts, allPolys[pi]);
            }
            totalArea += nodes[c].area;
        }
        for (size_t c = 0; c < gtComps.size(); ++c) {
            auto& nd = nodes[gtCompStart + c];
            for (uint32_t pi : gtComps[c]) {
                uint32_t gi = pi + ltPolyOffset;
                nd.polyIndices.push_back(gi);
                nd.area += polyArea(mesh.verts, allPolys[gi]);
            }
            totalArea += nd.area;
        }

        // Build boundary half-edges for each component to link adjacent lt <-> gt components.
        std::unordered_map<uint64_t, uint32_t> compBoundaryHalfEdges;
        for (size_t c = 0; c < totalComps; ++c) {
            std::unordered_set<uint64_t> compHalfEdges;
            compHalfEdges.reserve(nodes[c].polyIndices.size() * 3);
            for (uint32_t pi : nodes[c].polyIndices) {
                const auto& p = allPolys[pi];
                for (int k = 0; k < p.n; ++k) {
                    compHalfEdges.insert(packHalfEdge(p.v[k], p.v[(k + 1) % p.n]));
                }
            }
            for (uint64_t he : compHalfEdges) {
                if (compHalfEdges.find(oppositeHalfEdge(he)) == compHalfEdges.end()) {
                    compBoundaryHalfEdges.emplace(he, static_cast<uint32_t>(c));
                }
            }
        }

        std::unordered_set<uint64_t> compDualEdges;
        for (const auto& kv : compBoundaryHalfEdges) {
            auto it = compBoundaryHalfEdges.find(oppositeHalfEdge(kv.first));
            if (it != compBoundaryHalfEdges.end() && kv.second != it->second) {
                compDualEdges.insert(packUndirectedEdge(kv.second, it->second));
            }
        }
        for (uint64_t de : compDualEdges) {
            uint32_t c1 = static_cast<uint32_t>(de >> 32);
            uint32_t c2 = static_cast<uint32_t>(de & 0xFFFFFFFFu);
            nodes[c1].neighbors.push_back(&nodes[c2]);
            nodes[c2].neighbors.push_back(&nodes[c1]);
        }

        // Iteratively merge tiny bordered components (closes pinholes in gt, smooths speckles).
        if (holeFillRatio > 0.0f && totalArea > 0.0) {
            const double mergeThresh = totalArea * static_cast<double>(holeFillRatio);
            while (true) {
                int bestIdx = -1;
                double bestArea = mergeThresh;
                for (size_t c = 0; c < totalComps; ++c) {
                    if (!nodes[c].polyIndices.empty() && !nodes[c].neighbors.empty() && nodes[c].area < bestArea) {
                        bestArea = nodes[c].area;
                        bestIdx = static_cast<int>(c);
                    }
                }
                if (bestIdx < 0) break;
                nodes[bestIdx].mergeIntoFirstNeighbor();
            }
        }

        // Collect kept gt components, dropping disconnected tiny floating islands.
        double keptArea = 0.0;
        for (size_t c = gtCompStart; c < totalComps; ++c) keptArea += nodes[c].area;
        const double islandThresh = keptArea * static_cast<double>(std::max(0.0f, islandAreaRatio));

        gtPolys.clear();
        for (size_t c = gtCompStart; c < totalComps; ++c) {
            if (nodes[c].polyIndices.empty()) continue;
            if (islandAreaRatio > 0.0f && nodes[c].area < islandThresh) {
                // Only drop small components if there is a larger component remaining.
                continue;
            }
            for (uint32_t pi : nodes[c].polyIndices) {
                gtPolys.push_back(allPolys[pi]);
            }
        }
        // Safety guard: if island threshold accidentally dropped everything, keep largest gt component.
        if (gtPolys.empty()) {
            size_t bestC = gtCompStart;
            double bestA = -1.0;
            for (size_t c = gtCompStart; c < totalComps; ++c) {
                if (nodes[c].area > bestA && !nodes[c].polyIndices.empty()) {
                    bestA = nodes[c].area;
                    bestC = c;
                }
            }
            if (bestA >= 0.0) {
                for (uint32_t pi : nodes[bestC].polyIndices) gtPolys.push_back(allPolys[pi]);
            }
        }
    }

    // Triangulate kept polygons (triangles stay as-is; convex quads split on shorter diagonal).
    mesh.tris.clear();
    mesh.tris.reserve(gtPolys.size() + gtPolys.size() / 8);
    auto dist2 = [&](uint32_t i, uint32_t j) -> float {
        float dx = mesh.verts[i].x - mesh.verts[j].x;
        float dy = mesh.verts[i].y - mesh.verts[j].y;
        float dz = mesh.verts[i].z - mesh.verts[j].z;
        return dx * dx + dy * dy + dz * dz;
    };
    for (const auto& p : gtPolys) {
        if (p.n == 3) {
            mesh.tris.push_back({ p.v[0], p.v[1], p.v[2] });
        } else if (p.n == 4) {
            if (dist2(p.v[0], p.v[2]) <= dist2(p.v[1], p.v[3])) {
                mesh.tris.push_back({ p.v[0], p.v[1], p.v[2] });
                mesh.tris.push_back({ p.v[0], p.v[2], p.v[3] });
            } else {
                mesh.tris.push_back({ p.v[0], p.v[1], p.v[3] });
                mesh.tris.push_back({ p.v[1], p.v[2], p.v[3] });
            }
        }
    }

    // Strip jagged sawtooth ear/fin triangles along trimmed open borders (triangles with >= 2
    // boundary edges). Has zero effect on closed watertight meshes (which have 0 boundary edges).
    for (int earPass = 0; earPass < 3 && mesh.tris.size() > 64; ++earPass) {
        std::unordered_map<uint64_t, uint32_t> edgeCount;
        edgeCount.reserve(mesh.tris.size() * 2);
        auto eKey = [](uint32_t a, uint32_t b) -> uint64_t {
            if (a > b) std::swap(a, b);
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        };
        for (const auto& t : mesh.tris) {
            ++edgeCount[eKey(t[0], t[1])];
            ++edgeCount[eKey(t[1], t[2])];
            ++edgeCount[eKey(t[2], t[0])];
        }
        std::vector<std::array<uint32_t, 3>> keptTris;
        keptTris.reserve(mesh.tris.size());
        size_t stripped = 0;
        for (const auto& t : mesh.tris) {
            const int bEdges = (edgeCount[eKey(t[0], t[1])] == 1u ? 1 : 0)
                             + (edgeCount[eKey(t[1], t[2])] == 1u ? 1 : 0)
                             + (edgeCount[eKey(t[2], t[0])] == 1u ? 1 : 0);
            if (bEdges >= 2) {
                ++stripped;
            } else {
                keptTris.push_back(t);
            }
        }
        if (stripped == 0 || keptTris.size() < 32) break;
        mesh.tris.swap(keptTris);
    }

    // Compact vertices (remove hanging unreferenced vertices).
    std::vector<uint32_t> remap(mesh.verts.size(), UINT32_MAX);
    std::vector<MeshVertex> compact;
    compact.reserve(mesh.verts.size());
    for (auto& t : mesh.tris) {
        for (int k = 0; k < 3; ++k) {
            uint32_t oldIdx = t[k];
            if (remap[oldIdx] == UINT32_MAX) {
                remap[oldIdx] = static_cast<uint32_t>(compact.size());
                compact.push_back(mesh.verts[oldIdx]);
            }
            t[k] = remap[oldIdx];
        }
    }
    mesh.verts.swap(compact);
}

// ---------------- Smooth Vertex Normals & Outward Winding Check ----------------

inline void recomputeVertexNormals(MeshData& mesh) {
    for (auto& v : mesh.verts) { v.nx = 0.0f; v.ny = 0.0f; v.nz = 0.0f; }
    for (const auto& t : mesh.tris) {
        const auto& a = mesh.verts[t[0]];
        const auto& b = mesh.verts[t[1]];
        const auto& c = mesh.verts[t[2]];
        float e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
        float e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z;
        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;
        if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz)) continue;
        for (int k = 0; k < 3; ++k) {
            mesh.verts[t[k]].nx += nx;
            mesh.verts[t[k]].ny += ny;
            mesh.verts[t[k]].nz += nz;
        }
    }
    for (auto& v : mesh.verts) {
        float nl = std::sqrt(v.nx * v.nx + v.ny * v.ny + v.nz * v.nz);
        if (nl > 1e-12f && std::isfinite(nl)) {
            v.nx /= nl; v.ny /= nl; v.nz /= nl;
        } else {
            v.nx = 0.0f; v.ny = 0.0f; v.nz = 1.0f;
        }
    }
}

// Verify mesh winding agrees with input outward normals by checking a sample of nearest triangles,
// or signed volume on closed meshes. PoissonRecon extracts outward CCW for outward normals; this
// guarantees outward CCW even if a future upstream change flips sign.
inline void ensureOutwardWinding(MeshData& mesh, const float* xyzNxyz, int count) {
    if (mesh.tris.empty() || count <= 0) return;
    // Build a fast coarse voxel hash of input normals and compare against triangle face normals.
    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
    const int stepIn = std::max(1, count / 40000);
    for (int i = 0; i < count; i += stepIn) {
        const float* s = xyzNxyz + static_cast<size_t>(i) * 6;
        if (!std::isfinite(s[0]) || !std::isfinite(s[1]) || !std::isfinite(s[2])) continue;
        minX = std::min(minX, s[0]); maxX = std::max(maxX, s[0]);
        minY = std::min(minY, s[1]); maxY = std::max(maxY, s[1]);
        minZ = std::min(minZ, s[2]); maxZ = std::max(maxZ, s[2]);
    }
    const float span = std::max({ maxX - minX, maxY - minY, maxZ - minZ, 1e-3f });
    const float cell = span / 64.0f;
    const float invCell = 1.0f / cell;
    auto packCell = [](int32_t x, int32_t y, int32_t z) -> int64_t {
        return (static_cast<int64_t>(x + 0x100000) << 42) |
               (static_cast<int64_t>(y + 0x100000) << 21) |
                static_cast<int64_t>(z + 0x100000);
    };
    struct NormAcc { float nx = 0, ny = 0, nz = 0; };
    std::unordered_map<int64_t, NormAcc> cellNormals;
    cellNormals.reserve(16384);
    for (int i = 0; i < count; i += stepIn) {
        const float* s = xyzNxyz + static_cast<size_t>(i) * 6;
        if (!std::isfinite(s[0]) || !std::isfinite(s[3])) continue;
        int32_t cx = static_cast<int32_t>(std::floor(s[0] * invCell));
        int32_t cy = static_cast<int32_t>(std::floor(s[1] * invCell));
        int32_t cz = static_cast<int32_t>(std::floor(s[2] * invCell));
        auto& acc = cellNormals[packCell(cx, cy, cz)];
        acc.nx += s[3]; acc.ny += s[4]; acc.nz += s[5];
    }

    double dotSum = 0.0;
    int votes = 0;
    const size_t triStep = std::max<size_t>(1, mesh.tris.size() / 8000);
    for (size_t i = 0; i < mesh.tris.size(); i += triStep) {
        const auto& t = mesh.tris[i];
        const auto& a = mesh.verts[t[0]];
        const auto& b = mesh.verts[t[1]];
        const auto& c = mesh.verts[t[2]];
        float mx = (a.x + b.x + c.x) * (1.0f / 3.0f);
        float my = (a.y + b.y + c.y) * (1.0f / 3.0f);
        float mz = (a.z + b.z + c.z) * (1.0f / 3.0f);
        int32_t cx = static_cast<int32_t>(std::floor(mx * invCell));
        int32_t cy = static_cast<int32_t>(std::floor(my * invCell));
        int32_t cz = static_cast<int32_t>(std::floor(mz * invCell));
        auto it = cellNormals.find(packCell(cx, cy, cz));
        if (it == cellNormals.end()) continue;
        float e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
        float e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z;
        float fnx = e1y * e2z - e1z * e2y;
        float fny = e1z * e2x - e1x * e2z;
        float fnz = e1x * e2y - e1y * e2x;
        float fnl = std::sqrt(fnx * fnx + fny * fny + fnz * fnz);
        float inl = std::sqrt(it->second.nx * it->second.nx + it->second.ny * it->second.ny + it->second.nz * it->second.nz);
        if (fnl <= 1e-12f || inl <= 1e-12f) continue;
        double d = (fnx * it->second.nx + fny * it->second.ny + fnz * it->second.nz) / (fnl * inl);
        dotSum += d;
        ++votes;
    }
    if (votes >= 10 && dotSum < 0.0) {
        for (auto& t : mesh.tris) std::swap(t[1], t[2]);
    }
}

// ---------------- Binary STL and Colored Binary PLY Writers ----------------

inline int writeBinaryStl(const MeshData& mesh, const std::string& path, bool toMillimetres, int depth) {
    if (mesh.verts.empty() || mesh.tris.empty()) return 0;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return -1;
    char hdr[80] = {};
    std::snprintf(
        hdr, sizeof(hdr),
        "EasyScanner Screened Poisson d=%d (%s)",
        depth, toMillimetres ? "mm" : "m"
    );
    out.write(hdr, 80);
    uint32_t emitted = 0;
    out.write(reinterpret_cast<const char*>(&emitted), 4);

    const float s = toMillimetres ? 1000.0f : 1.0f;
    std::vector<uint8_t> chunk;
    chunk.reserve(65536);
    auto flushChunk = [&]() {
        if (!chunk.empty()) {
            out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
            chunk.clear();
        }
    };

    for (const auto& t : mesh.tris) {
        const auto& a = mesh.verts[t[0]];
        const auto& b = mesh.verts[t[1]];
        const auto& c = mesh.verts[t[2]];
        float e1x = b.x - a.x, e1y = b.y - a.y, e1z = b.z - a.z;
        float e2x = c.x - a.x, e2y = c.y - a.y, e2z = c.z - a.z;
        float nx = e1y * e2z - e1z * e2y;
        float ny = e1z * e2x - e1x * e2z;
        float nz = e1x * e2y - e1y * e2x;
        float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
        if (!std::isfinite(nl) || nl <= 1e-12f) continue;
        nx /= nl; ny /= nl; nz /= nl;
        float f12[12] = {
            nx, ny, nz,
            a.x * s, a.y * s, a.z * s,
            b.x * s, b.y * s, b.z * s,
            c.x * s, c.y * s, c.z * s,
        };
        const uint8_t* fp = reinterpret_cast<const uint8_t*>(f12);
        chunk.insert(chunk.end(), fp, fp + 48);
        chunk.push_back(0);
        chunk.push_back(0);
        ++emitted;
        if (chunk.size() >= 64000) flushChunk();
    }
    flushChunk();
    out.seekp(80);
    out.write(reinterpret_cast<const char*>(&emitted), 4);
    out.flush();
    return out.good() ? static_cast<int>(emitted) : -1;
}

inline int writeBinaryPly(const MeshData& mesh, const std::string& path, bool toMillimetres, int depth) {
    const size_t vc = mesh.verts.size();
    const size_t fc = mesh.tris.size();
    if (vc == 0 || fc == 0) return 0;
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return -1;
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "ply\nformat binary_little_endian 1.0\n"
        "comment EasyScanner Screened Poisson mesh (d=%d, %s)\n"
        "element vertex %zu\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "element face %zu\n"
        "property list uchar int vertex_indices\nend_header\n",
        depth, toMillimetres ? "mm" : "m", vc, fc
    );
    out.write(hdr, n);
    const float s = toMillimetres ? 1000.0f : 1.0f;
    std::vector<uint8_t> chunk;
    chunk.reserve(65536);
    auto flushChunk = [&]() {
        if (!chunk.empty()) {
            out.write(reinterpret_cast<const char*>(chunk.data()), static_cast<std::streamsize>(chunk.size()));
            chunk.clear();
        }
    };
    for (size_t i = 0; i < vc; ++i) {
        const auto& v = mesh.verts[i];
        float f6[6] = { v.x * s, v.y * s, v.z * s, v.nx, v.ny, v.nz };
        uint8_t c3[3] = {
            static_cast<uint8_t>(std::clamp(v.r * 255.0f + 0.5f, 0.0f, 255.0f)),
            static_cast<uint8_t>(std::clamp(v.g * 255.0f + 0.5f, 0.0f, 255.0f)),
            static_cast<uint8_t>(std::clamp(v.b * 255.0f + 0.5f, 0.0f, 255.0f)),
        };
        const uint8_t* fp = reinterpret_cast<const uint8_t*>(f6);
        chunk.insert(chunk.end(), fp, fp + 24);
        chunk.insert(chunk.end(), c3, c3 + 3);
        if (chunk.size() >= 64000) flushChunk();
    }
    flushChunk();
    for (size_t i = 0; i < fc; ++i) {
        uint8_t cnt = 3;
        int32_t tri[3] = {
            static_cast<int32_t>(mesh.tris[i][0]),
            static_cast<int32_t>(mesh.tris[i][1]),
            static_cast<int32_t>(mesh.tris[i][2]),
        };
        chunk.push_back(cnt);
        const uint8_t* tp = reinterpret_cast<const uint8_t*>(tri);
        chunk.insert(chunk.end(), tp, tp + 12);
        if (chunk.size() >= 64000) flushChunk();
    }
    flushChunk();
    return out.good() ? static_cast<int>(fc) : -1;
}

// ---------------- Fast Symmetric 3x3 Jacobi Eigensolver + Camera-Oriented PCA Normals ----------------

inline void symmetricEigen3x3(
    double a00, double a01, double a02, double a11, double a12, double a22,
    double evals[3], double evecs[3][3] // columns of evecs are eigenvectors
) {
    double A[3][3] = { { a00, a01, a02 }, { a01, a11, a12 }, { a02, a12, a22 } };
    double V[3][3] = { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } };
    for (int iter = 0; iter < 16; ++iter) {
        int p = 0, q = 1;
        double maxOff = std::abs(A[0][1]);
        if (std::abs(A[0][2]) > maxOff) { maxOff = std::abs(A[0][2]); p = 0; q = 2; }
        if (std::abs(A[1][2]) > maxOff) { maxOff = std::abs(A[1][2]); p = 1; q = 2; }
        if (maxOff < 1e-15) break;
        double app = A[p][p], aqq = A[q][q], apq = A[p][q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        A[p][p] = app - t * apq;
        A[q][q] = aqq + t * apq;
        A[p][q] = A[q][p] = 0.0;
        int r = 3 - p - q;
        double arp = A[r][p], arq = A[r][q];
        A[r][p] = A[p][r] = c * arp - s * arq;
        A[r][q] = A[q][r] = s * arp + c * arq;
        for (int k = 0; k < 3; ++k) {
            double vkp = V[k][p], vkq = V[k][q];
            V[k][p] = c * vkp - s * vkq;
            V[k][q] = s * vkp + c * vkq;
        }
    }
    int order[3] = { 0, 1, 2 };
    double d[3] = { A[0][0], A[1][1], A[2][2] };
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);
    if (d[order[1]] > d[order[2]]) std::swap(order[1], order[2]);
    if (d[order[0]] > d[order[1]]) std::swap(order[0], order[1]);
    for (int col = 0; col < 3; ++col) {
        evals[col] = d[order[col]];
        for (int row = 0; row < 3; ++row) evecs[row][col] = V[row][order[col]];
    }
}

struct KnnNeighbor {
    float d2;
    int idx;
};

template<size_t K>
struct BoundedKnnMaxHeap {
    std::array<KnnNeighbor, K> heap{};
    size_t size = 0;

    void clear() { size = 0; }
    bool full() const { return size == K; }
    float worstD2() const { return size > 0 ? heap[0].d2 : std::numeric_limits<float>::infinity(); }

    void push(float d2, int idx) {
        if (size < K) {
            size_t pos = size++;
            heap[pos] = { d2, idx };
            while (pos > 0) {
                size_t parent = (pos - 1) >> 1;
                if (heap[parent].d2 >= heap[pos].d2) break;
                std::swap(heap[parent], heap[pos]);
                pos = parent;
            }
        } else if (d2 < heap[0].d2) {
            heap[0] = { d2, idx };
            size_t pos = 0;
            while (true) {
                size_t left = (pos << 1) + 1;
                if (left >= K) break;
                size_t right = left + 1;
                size_t largest = (right < K && heap[right].d2 > heap[left].d2) ? right : left;
                if (heap[pos].d2 >= heap[largest].d2) break;
                std::swap(heap[pos], heap[largest]);
                pos = largest;
            }
        }
    }
};

inline std::vector<std::array<int8_t, 3>> makeSortedCellOffsets(int rad) {
    std::vector<std::array<int8_t, 3>> offsets;
    const int side = 2 * rad + 1;
    offsets.reserve(static_cast<size_t>(side * side * side));
    for (int dz = -rad; dz <= rad; ++dz) {
        for (int dy = -rad; dy <= rad; ++dy) {
            for (int dx = -rad; dx <= rad; ++dx) {
                offsets.push_back({ static_cast<int8_t>(dx), static_cast<int8_t>(dy), static_cast<int8_t>(dz) });
            }
        }
    }
    std::sort(offsets.begin(), offsets.end(), [](const std::array<int8_t, 3>& a, const std::array<int8_t, 3>& b) {
        const int da = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
        const int db = b[0] * b[0] + b[1] * b[1] + b[2] * b[2];
        return da < db;
    });
    return offsets;
}

// Computes outward-oriented unit normals for camera-posed points (e.g., LaserOnlyExporter sweeps).
// Packs output into outXyzNxyz (6 * count floats).
inline void estimateCameraOrientedNormals(
    const float* worldXyz,
    const float* camCenters,
    int count,
    int numThreads,
    std::vector<float>& outXyzNxyz,
    float radiusScale = 1.0f,
    int smoothPasses = 1
) {
    outXyzNxyz.assign(static_cast<size_t>(count) * 6, 0.0f);
    if (count <= 0) return;

    // Robust bounding span & origin via sampled percentiles (p05..p95).
    const int sampleStep = std::max(1, count / 10000);
    std::vector<float> sx, sy, sz;
    sx.reserve(10000); sy.reserve(10000); sz.reserve(10000);
    for (int i = 0; i < count; i += sampleStep) {
        float x = worldXyz[i * 3], y = worldXyz[i * 3 + 1], z = worldXyz[i * 3 + 2];
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
            sx.push_back(x); sy.push_back(y); sz.push_back(z);
        }
    }
    auto robustRangeAndMid = [](std::vector<float>& v) -> std::pair<float, float> {
        if (v.size() < 4) return { 0.1f, 0.0f };
        size_t lo = v.size() / 20;
        size_t hi = v.size() - 1 - lo;
        std::nth_element(v.begin(), v.begin() + lo, v.end());
        float a = v[lo];
        std::nth_element(v.begin(), v.begin() + hi, v.end());
        float b = v[hi];
        return { std::max(0.01f, b - a), 0.5f * (a + b) };
    };
    const std::pair<float, float> rx = robustRangeAndMid(sx);
    const std::pair<float, float> ry = robustRangeAndMid(sy);
    const std::pair<float, float> rz = robustRangeAndMid(sz);
    const float originX = rx.second;
    const float originY = ry.second;
    const float originZ = rz.second;
    const float spanM = std::max({ rx.first, ry.first, rz.first, 0.02f });
    const float rScale = std::clamp(radiusScale, 0.4f, 4.0f);
    // Fine adaptive voxel width (0.25 mm .. 8.0 mm) with exact closest-k=32 selection (zero per-cell striding).
    const float cellM = std::clamp((spanM / 250.0f) * rScale, 0.25e-3f, 8.0e-3f);
    const float invCell = 1.0f / cellM;
    const float rMax = 2.0f * cellM;
    const float maxR2 = rMax * rMax;
    const float rMaxWide = 4.0f * cellM;
    const float maxR2Wide = rMaxWide * rMaxWide;

    auto packCell = [](int32_t x, int32_t y, int32_t z) -> int64_t {
        return ((static_cast<int64_t>(x) & 0x1FFFFFLL) << 42) |
               ((static_cast<int64_t>(y) & 0x1FFFFFLL) << 21) |
                (static_cast<int64_t>(z) & 0x1FFFFFLL);
    };

    // Build flat CSR voxel grid (cell -> range of point indices).
    struct CellEntry { int64_t key; int idx; };
    std::vector<CellEntry> entries;
    entries.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        float x = worldXyz[i * 3], y = worldXyz[i * 3 + 1], z = worldXyz[i * 3 + 2];
        outXyzNxyz[static_cast<size_t>(i) * 6 + 0] = x;
        outXyzNxyz[static_cast<size_t>(i) * 6 + 1] = y;
        outXyzNxyz[static_cast<size_t>(i) * 6 + 2] = z;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
        int32_t cx = static_cast<int32_t>(std::floor((x - originX) * invCell));
        int32_t cy = static_cast<int32_t>(std::floor((y - originY) * invCell));
        int32_t cz = static_cast<int32_t>(std::floor((z - originZ) * invCell));
        entries.push_back({ packCell(cx, cy, cz), i });
    }
    std::sort(entries.begin(), entries.end(), [](const CellEntry& a, const CellEntry& b) {
        return a.key < b.key;
    });
    std::unordered_map<int64_t, std::pair<uint32_t, uint32_t>> grid;
    grid.reserve(entries.size() / 4 + 64);
    for (uint32_t s = 0; s < static_cast<uint32_t>(entries.size()); ) {
        uint32_t e = s + 1;
        while (e < entries.size() && entries[e].key == entries[s].key) ++e;
        grid.emplace(entries[s].key, std::make_pair(s, e));
        s = e;
    }

    static const std::vector<std::array<int8_t, 3>> kOffsetsR2 = makeSortedCellOffsets(2);
    static const std::vector<std::array<int8_t, 3>> kOffsetsR4 = makeSortedCellOffsets(4);

    // Exact bounded closest-k selection across cell shells with zero per-cell striding and AABB distance pruning.
    auto gatherKnn = [&](int selfIdx, float px, float py, float pz,
                         int32_t cx, int32_t cy, int32_t cz,
                         const std::vector<std::array<int8_t, 3>>& offsets,
                         float r2Lim,
                         BoundedKnnMaxHeap<32>& knn) {
        knn.clear();
        const float fx = std::clamp((px - originX) - static_cast<float>(cx) * cellM, 0.0f, cellM);
        const float fy = std::clamp((py - originY) - static_cast<float>(cy) * cellM, 0.0f, cellM);
        const float fz = std::clamp((pz - originZ) - static_cast<float>(cz) * cellM, 0.0f, cellM);
        constexpr uint32_t kSafeCellCap = 1024;
        for (const auto& off : offsets) {
            const int dx = off[0], dy = off[1], dz = off[2];
            const float cdx = (dx > 0) ? (static_cast<float>(dx) * cellM - fx)
                                       : ((dx < 0) ? (fx - static_cast<float>(dx + 1) * cellM) : 0.0f);
            const float cdy = (dy > 0) ? (static_cast<float>(dy) * cellM - fy)
                                       : ((dy < 0) ? (fy - static_cast<float>(dy + 1) * cellM) : 0.0f);
            const float cdz = (dz > 0) ? (static_cast<float>(dz) * cellM - fz)
                                       : ((dz < 0) ? (fz - static_cast<float>(dz + 1) * cellM) : 0.0f);
            const float cellMinD2 = cdx * cdx + cdy * cdy + cdz * cdz;
            const float activeLim = knn.full() ? std::min(r2Lim, knn.worstD2()) : r2Lim;
            if (cellMinD2 > activeLim * 1.001f) continue;

            auto it = grid.find(packCell(cx + dx, cy + dy, cz + dz));
            if (it == grid.end()) continue;
            const uint32_t s = it->second.first, e = it->second.second;
            const uint32_t cellN = e - s;
            const uint32_t step = (cellN > kSafeCellCap) ? (cellN / kSafeCellCap) : 1u;
            for (uint32_t k = s; k < e; k += step) {
                const int j = entries[k].idx;
                if (j == selfIdx) continue;
                const float ddx = worldXyz[j * 3] - px;
                const float ddy = worldXyz[j * 3 + 1] - py;
                const float ddz = worldXyz[j * 3 + 2] - pz;
                const float d2 = ddx * ddx + ddy * ddy + ddz * ddz;
                if (d2 >= 1e-12f && d2 <= r2Lim) {
                    knn.push(d2, j);
                }
            }
        }
    };

    const int threads = std::clamp(numThreads, 1, 8);
    auto runRange = [&](int begin, int end) {
        BoundedKnnMaxHeap<32> knn;
        std::array<double, 32> weights{};
        for (int i = begin; i < end; ++i) {
            const float px = worldXyz[i * 3], py = worldXyz[i * 3 + 1], pz = worldXyz[i * 3 + 2];
            if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) continue;
            float vx = camCenters[i * 3] - px;
            float vy = camCenters[i * 3 + 1] - py;
            float vz = camCenters[i * 3 + 2] - pz;
            float vl = std::sqrt(vx * vx + vy * vy + vz * vz);
            if (vl > 1e-6f && std::isfinite(vl)) { vx /= vl; vy /= vl; vz /= vl; }
            else { vx = 0.0f; vy = 0.0f; vz = 1.0f; }

            const int32_t cx = static_cast<int32_t>(std::floor((px - originX) * invCell));
            const int32_t cy = static_cast<int32_t>(std::floor((py - originY) * invCell));
            const int32_t cz = static_cast<int32_t>(std::floor((pz - originZ) * invCell));

            gatherKnn(i, px, py, pz, cx, cy, cz, kOffsetsR2, maxR2, knn);
            if (knn.size < 10) {
                gatherKnn(i, px, py, pz, cx, cy, cz, kOffsetsR4, maxR2Wide, knn);
            }

            float nx = vx, ny = vy, nz = vz;
            if (knn.size >= 5) {
                // Distance-weighted local covariance PCA over self + exact closest k<=32 neighbors.
                const double refD2 = std::max(static_cast<double>(knn.worstD2()), 1e-10);
                const double invTwoSigma2 = 1.0 / (2.0 * 0.45 * refD2);
                double sumW = 1.0;
                double mx = static_cast<double>(px);
                double my = static_cast<double>(py);
                double mz = static_cast<double>(pz);
                for (size_t m = 0; m < knn.size; ++m) {
                    const double w = std::exp(-static_cast<double>(knn.heap[m].d2) * invTwoSigma2);
                    weights[m] = w;
                    sumW += w;
                    const int j = knn.heap[m].idx;
                    mx += w * static_cast<double>(worldXyz[j * 3]);
                    my += w * static_cast<double>(worldXyz[j * 3 + 1]);
                    mz += w * static_cast<double>(worldXyz[j * 3 + 2]);
                }
                const double invSumW = 1.0 / sumW;
                mx *= invSumW; my *= invSumW; mz *= invSumW;

                double sx0 = static_cast<double>(px) - mx;
                double sy0 = static_cast<double>(py) - my;
                double sz0 = static_cast<double>(pz) - mz;
                double c00 = sx0 * sx0, c01 = sx0 * sy0, c02 = sx0 * sz0;
                double c11 = sy0 * sy0, c12 = sy0 * sz0, c22 = sz0 * sz0;
                for (size_t m = 0; m < knn.size; ++m) {
                    const double w = weights[m];
                    const int j = knn.heap[m].idx;
                    const double dx = static_cast<double>(worldXyz[j * 3]) - mx;
                    const double dy = static_cast<double>(worldXyz[j * 3 + 1]) - my;
                    const double dz = static_cast<double>(worldXyz[j * 3 + 2]) - mz;
                    c00 += w * dx * dx; c01 += w * dx * dy; c02 += w * dx * dz;
                    c11 += w * dy * dy; c12 += w * dy * dz; c22 += w * dz * dz;
                }
                double evals[3], evecs[3][3];
                symmetricEigen3x3(c00, c01, c02, c11, c12, c22, evals, evecs);

                if (evals[2] > 1e-12 && evals[1] > 0.015 * evals[2]) {
                    // Genuine 2D surface patch: smallest eigenvector is surface normal.
                    // Near sharp 45-90 deg corners where k=32 spans two faces, 2 fast Tukey-biweight
                    // IRLS iterations on the cached neighbors reject cross-crease points while
                    // preserving 3-sigma Gaussian inliers on noisy real laser scans.
                    double bestNx = evecs[0][0], bestNy = evecs[1][0], bestNz = evecs[2][0];
                    if (evals[0] > 1e-4 * evals[2]) {
                        const double minScale = 0.04 * std::sqrt(refD2);
                        std::array<double, 33> absRes{};
                        std::array<double, 33> resSorted{};
                        // Anchor iteration 0 at query point p so an off-plane crease centroid doesn't
                        // contaminate initial residuals; subsequent iterations refine around the inlier mean.
                        double anchorX = static_cast<double>(px);
                        double anchorY = static_cast<double>(py);
                        double anchorZ = static_cast<double>(pz);
                        for (int irls = 0; irls < 3; ++irls) {
                            const size_t totalPts = knn.size + 1;
                            absRes[0] = std::abs((static_cast<double>(px) - anchorX) * bestNx +
                                                 (static_cast<double>(py) - anchorY) * bestNy +
                                                 (static_cast<double>(pz) - anchorZ) * bestNz);
                            resSorted[0] = absRes[0];
                            for (size_t m = 0; m < knn.size; ++m) {
                                const int j = knn.heap[m].idx;
                                const double r = std::abs(
                                    (static_cast<double>(worldXyz[j * 3]) - anchorX) * bestNx +
                                    (static_cast<double>(worldXyz[j * 3 + 1]) - anchorY) * bestNy +
                                    (static_cast<double>(worldXyz[j * 3 + 2]) - anchorZ) * bestNz
                                );
                                absRes[m + 1] = r;
                                resSorted[m + 1] = r;
                            }
                            // 35th-percentile robust scale (2.204 * q35 == sigma for |N(0,sigma)|):
                            // stays uncontaminated even at 3-face box corners where ~45% of k=32 span adjacent walls.
                            const size_t qIdx = (totalPts * 35) / 100;
                            std::nth_element(resSorted.begin(), resSorted.begin() + qIdx, resSorted.begin() + totalPts);
                            const double scaleR = std::max(2.204 * resSorted[qIdx], minScale);
                            const double invCut = 1.0 / (2.75 * scaleR);

                            auto tukey = [invCut](double r) -> double {
                                const double u = r * invCut;
                                if (u >= 1.0) return 0.0;
                                const double t = 1.0 - u * u;
                                return t * t;
                            };

                            double rSumW = 0.0, rMx = 0.0, rMy = 0.0, rMz = 0.0;
                            int inliers = 0;
                            const double wSelf = tukey(absRes[0]);
                            if (wSelf > 1e-4) {
                                rSumW += wSelf;
                                rMx += wSelf * static_cast<double>(px);
                                rMy += wSelf * static_cast<double>(py);
                                rMz += wSelf * static_cast<double>(pz);
                                ++inliers;
                            }
                            std::array<double, 32> robW{};
                            for (size_t m = 0; m < knn.size; ++m) {
                                const double wr = weights[m] * tukey(absRes[m + 1]);
                                robW[m] = wr;
                                if (wr > 1e-4) {
                                    const int j = knn.heap[m].idx;
                                    rSumW += wr;
                                    rMx += wr * static_cast<double>(worldXyz[j * 3]);
                                    rMy += wr * static_cast<double>(worldXyz[j * 3 + 1]);
                                    rMz += wr * static_cast<double>(worldXyz[j * 3 + 2]);
                                    ++inliers;
                                }
                            }
                            if (inliers < 6 || rSumW <= 1e-9) break;
                            const double invRSumW = 1.0 / rSumW;
                            rMx *= invRSumW; rMy *= invRSumW; rMz *= invRSumW;

                            double rc00 = 0.0, rc01 = 0.0, rc02 = 0.0, rc11 = 0.0, rc12 = 0.0, rc22 = 0.0;
                            if (wSelf > 1e-4) {
                                const double dx = static_cast<double>(px) - rMx;
                                const double dy = static_cast<double>(py) - rMy;
                                const double dz = static_cast<double>(pz) - rMz;
                                rc00 += wSelf * dx * dx; rc01 += wSelf * dx * dy; rc02 += wSelf * dx * dz;
                                rc11 += wSelf * dy * dy; rc12 += wSelf * dy * dz; rc22 += wSelf * dz * dz;
                            }
                            for (size_t m = 0; m < knn.size; ++m) {
                                const double wr = robW[m];
                                if (wr <= 1e-4) continue;
                                const int j = knn.heap[m].idx;
                                const double dx = static_cast<double>(worldXyz[j * 3]) - rMx;
                                const double dy = static_cast<double>(worldXyz[j * 3 + 1]) - rMy;
                                const double dz = static_cast<double>(worldXyz[j * 3 + 2]) - rMz;
                                rc00 += wr * dx * dx; rc01 += wr * dx * dy; rc02 += wr * dx * dz;
                                rc11 += wr * dy * dy; rc12 += wr * dy * dz; rc22 += wr * dz * dz;
                            }
                            double rEvals[3], rEvecs[3][3];
                            symmetricEigen3x3(rc00, rc01, rc02, rc11, rc12, rc22, rEvals, rEvecs);
                            if (rEvals[2] <= 1e-12 || rEvals[1] <= 0.015 * rEvals[2]) break;
                            bestNx = rEvecs[0][0]; bestNy = rEvecs[1][0]; bestNz = rEvecs[2][0];
                            anchorX = rMx; anchorY = rMy; anchorZ = rMz;
                            if (rEvals[0] <= 1e-4 * rEvals[2]) break;
                        }
                    }
                    nx = static_cast<float>(bestNx);
                    ny = static_cast<float>(bestNy);
                    nz = static_cast<float>(bestNz);
                } else if (evals[2] > 1e-12) {
                    // Isolated 1D laser stripe: orthogonalize view ray against stripe tangent.
                    float tx = static_cast<float>(evecs[0][2]);
                    float ty = static_cast<float>(evecs[1][2]);
                    float tz = static_cast<float>(evecs[2][2]);
                    float vt = vx * tx + vy * ty + vz * tz;
                    nx = vx - vt * tx; ny = vy - vt * ty; nz = vz - vt * tz;
                    float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (nl > 1e-5f) { nx /= nl; ny /= nl; nz /= nl; }
                    else { nx = vx; ny = vy; nz = vz; }
                }
                if (nx * vx + ny * vy + nz * vz < 0.0f) {
                    nx = -nx; ny = -ny; nz = -nz;
                }
            }
            float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (nl > 1e-6f) { nx /= nl; ny /= nl; nz /= nl; }
            outXyzNxyz[static_cast<size_t>(i) * 6 + 3] = nx;
            outXyzNxyz[static_cast<size_t>(i) * 6 + 4] = ny;
            outXyzNxyz[static_cast<size_t>(i) * 6 + 5] = nz;
        }
    };

    auto parallelChunk = [&](auto fn) {
        if (threads <= 1 || count < 4096) {
            fn(0, count);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(threads - 1);
        const int chunk = (count + threads - 1) / threads;
        for (int t = 1; t < threads; ++t) {
            int b = t * chunk;
            int e = std::min(count, b + chunk);
            if (b < e) workers.emplace_back(fn, b, e);
        }
        fn(0, std::min(count, chunk));
        for (auto& w : workers) w.join();
    };

    parallelChunk(runRange);

    // Gentle crease-preserving bilateral normal smoothing (30 deg crease gate, zero per-cell striding).
    const int passes = std::clamp(smoothPasses, 0, 6);
    if (passes > 0) {
        std::vector<float> smoothN(static_cast<size_t>(count) * 3, 0.0f);
        const float smoothR = cellM * 1.25f;
        const float smoothR2 = smoothR * smoothR;
        const float invTwoSmoothSigma2 = 1.0f / (2.0f * (cellM * 0.75f) * (cellM * 0.75f));
        constexpr float kCreaseCos = 0.8660254f; // cos(30 deg): preserves 45-90 deg corners & chamfers
        auto smoothRange = [&](int begin, int end) {
            BoundedKnnMaxHeap<32> knn;
            for (int i = begin; i < end; ++i) {
                const float px = worldXyz[i * 3], py = worldXyz[i * 3 + 1], pz = worldXyz[i * 3 + 2];
                const float n0x = outXyzNxyz[static_cast<size_t>(i) * 6 + 3];
                const float n0y = outXyzNxyz[static_cast<size_t>(i) * 6 + 4];
                const float n0z = outXyzNxyz[static_cast<size_t>(i) * 6 + 5];
                if (!std::isfinite(px) || (n0x * n0x + n0y * n0y + n0z * n0z) < 0.25f) {
                    smoothN[i * 3] = n0x; smoothN[i * 3 + 1] = n0y; smoothN[i * 3 + 2] = n0z;
                    continue;
                }
                const int32_t cx = static_cast<int32_t>(std::floor((px - originX) * invCell));
                const int32_t cy = static_cast<int32_t>(std::floor((py - originY) * invCell));
                const int32_t cz = static_cast<int32_t>(std::floor((pz - originZ) * invCell));
                gatherKnn(i, px, py, pz, cx, cy, cz, kOffsetsR2, smoothR2, knn);

                float ax = n0x * 2.0f, ay = n0y * 2.0f, az = n0z * 2.0f;
                for (size_t m = 0; m < knn.size; ++m) {
                    const int j = knn.heap[m].idx;
                    const float jnx = outXyzNxyz[static_cast<size_t>(j) * 6 + 3];
                    const float jny = outXyzNxyz[static_cast<size_t>(j) * 6 + 4];
                    const float jnz = outXyzNxyz[static_cast<size_t>(j) * 6 + 5];
                    const float dp = n0x * jnx + n0y * jny + n0z * jnz;
                    if (dp > kCreaseCos) {
                        const float wAng = (dp - kCreaseCos) / (1.0f - kCreaseCos);
                        const float wPos = std::exp(-knn.heap[m].d2 * invTwoSmoothSigma2);
                        const float w = wPos * wAng * wAng;
                        ax += jnx * w; ay += jny * w; az += jnz * w;
                    }
                }
                float al = std::sqrt(ax * ax + ay * ay + az * az);
                if (al > 1e-6f) {
                    smoothN[i * 3] = ax / al; smoothN[i * 3 + 1] = ay / al; smoothN[i * 3 + 2] = az / al;
                } else {
                    smoothN[i * 3] = n0x; smoothN[i * 3 + 1] = n0y; smoothN[i * 3 + 2] = n0z;
                }
            }
        };
        for (int pass = 0; pass < passes; ++pass) {
            parallelChunk(smoothRange);
            for (int i = 0; i < count; ++i) {
                outXyzNxyz[static_cast<size_t>(i) * 6 + 3] = smoothN[i * 3];
                outXyzNxyz[static_cast<size_t>(i) * 6 + 4] = smoothN[i * 3 + 1];
                outXyzNxyz[static_cast<size_t>(i) * 6 + 5] = smoothN[i * 3 + 2];
            }
        }
    }
}

template<unsigned int Degree, PoissonRecon::BoundaryType BType>
inline bool solveAndExtractTyped(
    const float* xyzNxyz,
    const uint8_t* rgb,
    const float* weights,
    int count,
    float invMeanW,
    bool wantColor,
    const PoissonRecon::Reconstructor::Poisson::SolutionParameters<float>& solverParams,
    unsigned int runThreads,
    bool startLinear,
    MeshData& mesh,
    std::string& errorMsg
) {
    static constexpr unsigned int Dim = 3;
    static constexpr unsigned int FEMSig = PoissonRecon::FEMDegreeAndBType<Degree, BType>::Signature;
    using FEMSigs = PoissonRecon::IsotropicUIntPack<Dim, FEMSig>;

    PoissonRecon::ThreadPool::SetNumThreads(runThreads);
    PoissonRecon::ThreadPool::ParallelizationType =
        (runThreads > 1) ? PoissonRecon::ThreadPool::ParallelType::ASYNC
                         : PoissonRecon::ThreadPool::ParallelType::NONE;
    mesh.verts.clear();
    mesh.tris.clear();

    PoissonRecon::Reconstructor::LevelSetExtractionParameters extParams;
    extParams.outputGradients = false;
    extParams.polygonMesh = false;
    extParams.gridCoordinates = false;
    extParams.outputDensity = true;
    extParams.verbose = false;

    auto extractWithFallback = [&](auto& implicitPtr, auto& vStream, auto& fStream) -> bool {
        extParams.linearFit = startLinear;
        extParams.forceManifold = !startLinear;
        try {
            implicitPtr->extractLevelSet(vStream, fStream, extParams);
            return !mesh.verts.empty() && !mesh.tris.empty();
        } catch (const std::exception& e) {
            if (errorMsg.empty()) errorMsg = std::string("extract: ") + e.what();
        } catch (...) {
            if (errorMsg.empty()) errorMsg = "extract: unknown exception";
        }
        if (!startLinear) {
            mesh.verts.clear();
            mesh.tris.clear();
            extParams.linearFit = true;
            extParams.forceManifold = false;
            try {
                implicitPtr->extractLevelSet(vStream, fStream, extParams);
                return !mesh.verts.empty() && !mesh.tris.empty();
            } catch (const std::exception& e) {
                errorMsg = std::string("extract(linear): ") + e.what();
            } catch (...) {
                errorMsg = "extract(linear): unknown exception";
            }
        }
        return false;
    };

    try {
        if (wantColor) {
            using Solver = PoissonRecon::Reconstructor::Poisson::Solver<float, Dim, FEMSigs, PoissonRGB>;
            using Implicit = PoissonRecon::Reconstructor::Implicit<float, Dim, FEMSigs, PoissonRGB>;
            ArrayOrientedColorSampleStream stream(xyzNxyz, rgb, weights, count, invMeanW);
            std::unique_ptr<Implicit> implicit(Solver::Solve(stream, solverParams, PoissonRGB()));
            if (!implicit) {
                if (errorMsg.empty()) errorMsg = "solve returned null implicit";
                return false;
            }
            VectorColorVertexStream vStream(mesh.verts);
            VectorTriFaceStream fStream(mesh.tris);
            return extractWithFallback(implicit, vStream, fStream);
        } else {
            using Solver = PoissonRecon::Reconstructor::Poisson::Solver<float, Dim, FEMSigs>;
            using Implicit = PoissonRecon::Reconstructor::Implicit<float, Dim, FEMSigs>;
            ArrayOrientedSampleStream stream(xyzNxyz, weights, count, invMeanW);
            std::unique_ptr<Implicit> implicit(Solver::Solve(stream, solverParams));
            if (!implicit) {
                if (errorMsg.empty()) errorMsg = "solve returned null implicit";
                return false;
            }
            VectorVertexStream vStream(mesh.verts);
            VectorTriFaceStream fStream(mesh.tris);
            return extractWithFallback(implicit, vStream, fStream);
        }
    } catch (const std::exception& e) {
        if (errorMsg.empty()) errorMsg = std::string("solve: ") + e.what();
        return false;
    } catch (...) {
        if (errorMsg.empty()) errorMsg = "solve: unknown C++ exception";
        return false;
    }
}

} // namespace detail

// ---------------- Public Entry Points ----------------

inline PoissonResult reconstructPoissonMeshOriented(
    const float* xyzNxyz,
    const uint8_t* rgb,      // optional (nullptr if no color needed)
    const float* weights,    // optional (nullptr for uniform weight)
    int count,
    const PoissonParams& params,
    const std::string& outStlPath,
    const std::string& outPlyPath = ""
) {
    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();
    PoissonResult res;
    if (!xyzNxyz || count < 12 || (outStlPath.empty() && outPlyPath.empty())) return res;

    // Serialize global ThreadPool state inside PoissonRecon across concurrent JNI calls.
    static std::mutex sPoissonMtx;
    std::lock_guard<std::mutex> lock(sPoissonMtx);

    const unsigned int depth = static_cast<unsigned int>(std::clamp(params.depth, 5, 12));
    const unsigned int threads = static_cast<unsigned int>(std::clamp(params.numThreads, 1, 8));
    const int degree = (params.degree >= 2) ? 2 : 1;
    const int bType = (params.boundaryType == 1) ? 1 : 0; // 0 = Neumann, 1 = Dirichlet

    PoissonRecon::Reconstructor::ProfilerMS = 0;

    // Normalize per-point weights so average weight = 1.0 (keeps samplesPerNode & density scale invariant).
    bool useConfidence = false;
    float invMeanW = 1.0f;
    if (weights) {
        double sumW = 0.0;
        int validW = 0;
        for (int i = 0; i < count; ++i) {
            float w = weights[i];
            if (std::isfinite(w) && w > 0.0f) { sumW += w; ++validW; }
        }
        if (validW >= 12 && sumW > 0.0) {
            useConfidence = true;
            invMeanW = static_cast<float>(static_cast<double>(validW) / sumW);
        }
    }

    PoissonRecon::Reconstructor::Poisson::SolutionParameters<float> solverParams;
    solverParams.verbose = false;
    solverParams.depth = depth;
    solverParams.fullDepth = std::min<unsigned int>(5, depth);
    solverParams.samplesPerNode = std::clamp(params.samplesPerNode, 1.0f, 50.0f);
    solverParams.pointWeight = std::clamp(params.pointWeight, 0.0f, 25.0f);
    solverParams.scale = std::clamp(params.scale, 1.05f, 2.5f);
    solverParams.confidence = useConfidence;

    const bool wantColor = (rgb != nullptr) && !outPlyPath.empty();
    detail::MeshData mesh;
    mesh.hasColor = wantColor;

    auto dispatch = [&](unsigned int runThreads, bool startLinear) -> bool {
        const float* wPtr = useConfidence ? weights : nullptr;
        if (degree == 2) {
            if (bType == 1) {
                return detail::solveAndExtractTyped<2, PoissonRecon::BOUNDARY_DIRICHLET>(
                    xyzNxyz, rgb, wPtr, count, invMeanW, wantColor, solverParams, runThreads, startLinear, mesh, res.errorMsg
                );
            }
            return detail::solveAndExtractTyped<2, PoissonRecon::BOUNDARY_NEUMANN>(
                xyzNxyz, rgb, wPtr, count, invMeanW, wantColor, solverParams, runThreads, startLinear, mesh, res.errorMsg
            );
        }
        if (bType == 1) {
            return detail::solveAndExtractTyped<1, PoissonRecon::BOUNDARY_DIRICHLET>(
                xyzNxyz, rgb, wPtr, count, invMeanW, wantColor, solverParams, runThreads, startLinear, mesh, res.errorMsg
            );
        }
        return detail::solveAndExtractTyped<1, PoissonRecon::BOUNDARY_NEUMANN>(
            xyzNxyz, rgb, wPtr, count, invMeanW, wantColor, solverParams, runThreads, startLinear, mesh, res.errorMsg
        );
    };

    const auto tSolve0 = Clock::now();
    bool ok = dispatch(threads, false);
    if (!ok && threads > 1) {
        ok = dispatch(1, true);
    }
    const auto tSolve1 = Clock::now();
    res.solveMs = std::chrono::duration<double, std::milli>(tSolve1 - tSolve0).count();
    res.rawTriangles = static_cast<int>(mesh.tris.size());

    if (!ok || mesh.verts.empty() || mesh.tris.empty()) return res;

    // Guarantee outward CCW winding consistent with input normals.
    detail::ensureOutwardWinding(mesh, xyzNxyz, count);

    // Compute vertex density distribution statistics.
    std::vector<float> densities;
    densities.reserve(mesh.verts.size());
    for (const auto& v : mesh.verts) {
        if (std::isfinite(v.density)) densities.push_back(v.density);
    }
    if (!densities.empty()) {
        std::sort(densities.begin(), densities.end());
        res.densityMin = densities.front();
        res.densityMax = densities.back();
        res.densityP50 = densities[densities.size() / 2];
        res.densityP75 = densities[(densities.size() * 3) / 4];
    }

    // Apply Kazhdan SurfaceTrimmer density trimming (unless disabled with trimLevel <= 0).
    const auto tTrim0 = Clock::now();
    if (params.trimLevel > 0.0f && !densities.empty()) {
        float trimVal = 0.0f;
        if (params.trimLevel > 1.0f) {
            // Explicit Kazhdan absolute density threshold.
            trimVal = params.trimLevel;
        } else {
            // Adaptive relative-octree-depth trimming:
            // Kazhdan's density is log2-scaled octree depth. A drop of deltaDepth levels below
            // the scanned surface reference (p75) means 2^(2*deltaDepth) lower surface density:
            //   trimLevel=0.25 -> deltaDepth=2.5 (32x sparser -> gentle, trims major balloons only)
            //   trimLevel=0.50 -> deltaDepth=2.0 (16x sparser -> balanced default, preserves closed scans!)
            //   trimLevel=0.75 -> deltaDepth=1.5 (8x sparser  -> firm, tight boundary for open laser sweeps)
            //   trimLevel=1.00 -> deltaDepth=1.0 (4x sparser  -> strict)
            const float deltaDepth = 3.0f - 2.0f * std::clamp(params.trimLevel, 0.01f, 1.0f);
            trimVal = res.densityP75 - deltaDepth;
            // Safety clamp: never exceed p45 density so we keep at least 55% of mesh vertices.
            const float maxSafeTrim = densities[(densities.size() * 45) / 100];
            if (trimVal > maxSafeTrim) trimVal = maxSafeTrim;
        }
        res.trimThresholdUsed = trimVal;
        if (trimVal > res.densityMin) {
            detail::trimMeshByDensity(mesh, trimVal, params.holeFillRatio, params.islandAreaRatio);
        }
    }
    const auto tTrim1 = Clock::now();
    res.trimMs = std::chrono::duration<double, std::milli>(tTrim1 - tTrim0).count();

    if (mesh.verts.empty() || mesh.tris.empty()) return res;

    // Recompute clean smooth normals for PLY output.
    if (!outPlyPath.empty()) {
        detail::recomputeVertexNormals(mesh);
    }

    const auto tWrite0 = Clock::now();
    int stlTris = 0;
    if (!outStlPath.empty()) {
        stlTris = detail::writeBinaryStl(mesh, outStlPath, params.toMillimetres, static_cast<int>(depth));
    }
    int plyTris = 0;
    if (!outPlyPath.empty()) {
        plyTris = detail::writeBinaryPly(mesh, outPlyPath, params.toMillimetres, static_cast<int>(depth));
    }
    const auto tWrite1 = Clock::now();
    res.writeMs = std::chrono::duration<double, std::milli>(tWrite1 - tWrite0).count();
    res.totalMs = std::chrono::duration<double, std::milli>(tWrite1 - tStart).count();
    res.vertices = static_cast<int>(mesh.verts.size());
    res.triangles = !outStlPath.empty() ? std::max(0, stlTris) : std::max(0, plyTris);
    return res;
}

inline PoissonResult reconstructPoissonMeshFromCameraPoints(
    const float* worldXyz,
    const float* camCenters,
    const uint8_t* rgb,
    const float* weights,
    int count,
    const PoissonParams& params,
    const std::string& outStlPath,
    const std::string& outPlyPath = ""
) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    PoissonResult res;
    if (!worldXyz || !camCenters || count < 12) return res;

    std::vector<float> xyzNxyz;
    detail::estimateCameraOrientedNormals(
        worldXyz, camCenters, count, params.numThreads, xyzNxyz,
        params.normalRadiusScale, params.normalSmoothPasses
    );
    const auto t1 = Clock::now();
    const double normalMs = std::chrono::duration<double, std::milli>(t1 - t0).count();

    res = reconstructPoissonMeshOriented(
        xyzNxyz.data(), rgb, weights, count, params, outStlPath, outPlyPath
    );
    res.normalMs = normalMs;
    res.totalMs += normalMs;
    return res;
}

} // namespace easyscan
