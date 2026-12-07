#pragma once
/**
 * Coarse real-time Plane-Sweep Multi-View Stereo (MVS) driven by metric VIO/Board poses.
 *
 * Designed as a clean, scale-consistent rough-mesh generator that feeds directly into
 * [livetsdf::NativeTsdfVolume] so the metric laser can refine detail on top of it:
 *   - No monocular scale ambiguity or per-frame affine curvature warp.
 *   - Operates on 160x120 grayscale + RGB keyframes (exact same calibrated camera/focus/exposure).
 *   - 4-thread parallel 9-tap ZNCC across 48 inverse-depth planes around calibrated focus distance.
 *   - Strict correlation, peak-uniqueness, 3x3 speckle/median, and gentle pinhole-fill filtering.
 */

#include "live_tsdf.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <deque>
#include <thread>
#include <vector>

namespace livemvs {

using livetsdf::Camera;
using livetsdf::NativeTsdfVolume;
using livetsdf::Pose;

struct MvsStats {
    int keyframeCount = 0;
    int validPixels = 0;
    int elapsedMs = 0;
    int usedNeighbors = 0;
};

class LiveMvsEngine {
public:
    static constexpr int kW = 160;
    static constexpr int kH = 120;
    static constexpr int kMaxKeyframes = 14;
    static constexpr int kNumPlanes = 48;

    void reset() {
        std::lock_guard<std::mutex> op(opMtx_);
        std::lock_guard<std::mutex> g(kfMtx_);
        keyframes_.clear();
        hasLastKf_ = false;
    }

    int keyframeCount() const {
        std::lock_guard<std::mutex> g(kfMtx_);
        return static_cast<int>(keyframes_.size());
    }

    /**
     * Evaluates whether [pose] has moved far enough from the last stored keyframe
     * to merit adding a new MVS keyframe and running plane-sweep stereo.
     */
    bool shouldAcceptKeyframe(const Pose& pose, double minTransM = 0.032, double minRotDeg = 8.0) const {
        std::lock_guard<std::mutex> g(kfMtx_);
        if (!hasLastKf_ || keyframes_.empty()) return true;
        const Pose& last = keyframes_.back().pose;
        double c0[3], c1[3];
        last.cameraCentre(c0[0], c0[1], c0[2]);
        pose.cameraCentre(c1[0], c1[1], c1[2]);
        double dx = c1[0] - c0[0], dy = c1[1] - c0[1], dz = c1[2] - c0[2];
        double dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dist >= minTransM) return true;
        // Require a translation baseline before accepting pure rotation on the 2nd keyframe
        // (zero baseline cannot triangulate against the lone first keyframe).
        if (keyframes_.size() < 2) return false;
        double tr = 0.0;
        for (int i = 0; i < 9; ++i) tr += last.r[i] * pose.r[i];
        double cosA = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
        double deg = std::acos(cosA) * (180.0 / 3.14159265358979323846);
        if (deg < minRotDeg) return false;
        if (dist >= 0.015) return true;
        // Allow pure rotation only when another stored KF already provides >= 3.2 cm baseline.
        for (const Keyframe& k : keyframes_) {
            double bx = c1[0] - k.centre[0];
            double by = c1[1] - k.centre[1];
            double bz = c1[2] - k.centre[2];
            if (bx * bx + by * by + bz * bz >= 0.032 * 0.032) return true;
        }
        return false;
    }

    /**
     * Pushes a pre-downscaled 160x120 grayscale + RGB keyframe, runs multi-view plane-sweep
     * stereo against the best overlapping neighbor keyframes, and fuses the resulting metric
     * depth directly into [tsdf] (if non-null).
     */
    MvsStats pushKeyframeAndFuse(
        const uint8_t* gray160x120,
        const uint8_t* rgb160x120,
        const Pose& pose,
        const Camera& fullCam,
        double focusDepthM,
        NativeTsdfVolume* tsdf
    ) {
        std::lock_guard<std::mutex> op(opMtx_);
        MvsStats st;
        if (!gray160x120 || !rgb160x120 || fullCam.width <= 0 || fullCam.height <= 0 ||
            fullCam.fx <= 0.0 || fullCam.fy <= 0.0) {
            st.keyframeCount = static_cast<int>(keyframes_.size());
            return st;
        }

        const double sx = static_cast<double>(kW) / static_cast<double>(fullCam.width);
        const double sy = static_cast<double>(kH) / static_cast<double>(fullCam.height);
        Camera scaledCam = fullCam;
        scaledCam.fx = fullCam.fx * sx;
        scaledCam.fy = fullCam.fy * sy;
        // Pixel-center mapping: downscaled pixel dx samples full-res u = (dx + 0.5)/sx - 0.5.
        scaledCam.cx = (fullCam.cx + 0.5) * sx - 0.5;
        scaledCam.cy = (fullCam.cy + 0.5) * sy - 0.5;
        scaledCam.width = kW;
        scaledCam.height = kH;
        scaledCam.initLimits();

        Keyframe kf;
        kf.pose = pose;
        kf.cam = scaledCam;
        pose.cameraCentre(kf.centre[0], kf.centre[1], kf.centre[2]);
        // Viewing axis (+Z in camera frame) expressed in world coordinates = row 2 of R.
        kf.viewDir[0] = pose.r[6];
        kf.viewDir[1] = pose.r[7];
        kf.viewDir[2] = pose.r[8];
        kf.gray.assign(gray160x120, gray160x120 + kW * kH);
        kf.rgb.assign(rgb160x120, rgb160x120 + kW * kH * 3);
        precomputePatchStats(kf);

        // Select up to 4 best overlapping neighbors and push [kf] under kfMtx_.
        std::vector<int> neighbors;
        {
            std::lock_guard<std::mutex> g(kfMtx_);
            neighbors = selectNeighbors(kf);
            if (static_cast<int>(keyframes_.size()) >= kMaxKeyframes) {
                const int evictIdx = chooseEvictionIndex(kf, neighbors);
                keyframes_.erase(keyframes_.begin() + evictIdx);
                std::vector<int> shifted;
                shifted.reserve(neighbors.size());
                for (int idx : neighbors) {
                    if (idx == evictIdx) continue;
                    shifted.push_back(idx > evictIdx ? idx - 1 : idx);
                }
                neighbors.swap(shifted);
            }
            keyframes_.push_back(std::move(kf));
            hasLastKf_ = true;
            st.keyframeCount = static_cast<int>(keyframes_.size());
        }
        st.usedNeighbors = static_cast<int>(neighbors.size());
        if (neighbors.empty()) return st;

        const Keyframe& ref = keyframes_.back();
        const double fDepth = std::clamp(focusDepthM, 0.22, 1.10);
        const double minDepth = std::max(0.14, fDepth * 0.42);
        const double maxDepth = std::min(1.50, std::max(fDepth * 2.25, minDepth + 0.35));

        std::vector<float> rawDepth(kW * kH, 0.0f);
        std::vector<float> rawConf(kW * kH, 0.0f);
        runPlaneSweep(ref, neighbors, minDepth, maxDepth, rawDepth, rawConf);

        std::vector<float> cleanDepth(kW * kH, 0.0f);
        std::vector<float> cleanConf(kW * kH, 0.0f);
        int valid = filterAndFillDepth(rawDepth, rawConf, cleanDepth, cleanConf);
        st.validPixels = valid;

        if (tsdf && valid >= 60) {
            std::lock_guard<std::mutex> vlck(tsdf->mtx);
            tsdf->integrateMetricDepth(
                ref.pose, ref.cam, cleanDepth.data(), cleanConf.data(),
                ref.rgb.data(), kW, kH, 0.65f);
        }
        return st;
    }

    /** Downscales an arbitrary YUV_420_888 camera frame directly into 160x120 gray + RGB
     *  at exact pixel-center coordinates `(dx + 0.5) * srcW / kW - 0.5`. */
    static void downscaleYuvTo160x120(
        const uint8_t* yPlane, int yStride,
        const uint8_t* uPlane, const uint8_t* vPlane, int uvStride, int uvPixStride,
        int srcW, int srcH,
        uint8_t* outGray, uint8_t* outRgb
    ) {
        if (!yPlane || !uPlane || !vPlane || !outGray || !outRgb || srcW <= 0 || srcH <= 0) return;
        const int cw = std::max(1, srcW / 2);
        const int ch = std::max(1, srcH / 2);
        const float scaleX = static_cast<float>(srcW) / static_cast<float>(kW);
        const float scaleY = static_cast<float>(srcH) / static_cast<float>(kH);
        const float maxX = static_cast<float>(srcW - 1);
        const float maxY = static_cast<float>(srcH - 1);
        for (int dy = 0; dy < kH; ++dy) {
            const float fy = std::clamp((static_cast<float>(dy) + 0.5f) * scaleY - 0.5f, 0.0f, maxY);
            const int sy0 = static_cast<int>(fy);
            const int sy1 = std::min(srcH - 1, sy0 + 1);
            const float wy = fy - static_cast<float>(sy0);
            const int cy = std::clamp(static_cast<int>(fy * 0.5f), 0, ch - 1);
            const uint8_t* yRow0 = yPlane + sy0 * yStride;
            const uint8_t* yRow1 = yPlane + sy1 * yStride;
            const uint8_t* uRow = uPlane + cy * uvStride;
            const uint8_t* vRow = vPlane + cy * uvStride;
            const int outRow = dy * kW;
            for (int dx = 0; dx < kW; ++dx) {
                const float fx = std::clamp((static_cast<float>(dx) + 0.5f) * scaleX - 0.5f, 0.0f, maxX);
                const int sx0 = static_cast<int>(fx);
                const int sx1 = std::min(srcW - 1, sx0 + 1);
                const float wx = fx - static_cast<float>(sx0);
                // Bilinear sample centered strictly at (fx, fy) — zero half-pixel shift vs scaledCam.
                const float top = static_cast<float>(yRow0[sx0]) + wx * (static_cast<float>(yRow0[sx1]) - static_cast<float>(yRow0[sx0]));
                const float bot = static_cast<float>(yRow1[sx0]) + wx * (static_cast<float>(yRow1[sx1]) - static_cast<float>(yRow1[sx0]));
                const int yv = std::clamp(static_cast<int>(std::lround(top + wy * (bot - top))), 0, 255);
                outGray[outRow + dx] = static_cast<uint8_t>(yv);

                const int cx = std::clamp(static_cast<int>(fx * 0.5f), 0, cw - 1);
                const int cb = static_cast<int>(uRow[cx * uvPixStride]) - 128;
                const int cr = static_cast<int>(vRow[cx * uvPixStride]) - 128;
                const int r = std::clamp(yv + ((359 * cr + 128) >> 8), 0, 255);
                const int g = std::clamp(yv - ((88 * cb + 183 * cr + 128) >> 8), 0, 255);
                const int b = std::clamp(yv + ((454 * cb + 128) >> 8), 0, 255);
                const int o3 = (outRow + dx) * 3;
                outRgb[o3] = static_cast<uint8_t>(r);
                outRgb[o3 + 1] = static_cast<uint8_t>(g);
                outRgb[o3 + 2] = static_cast<uint8_t>(b);
            }
        }
    }

private:
    struct Keyframe {
        Pose pose;
        Camera cam;
        double centre[3]{};
        double viewDir[3]{};
        std::vector<uint8_t> gray;
        std::vector<uint8_t> rgb;
        // Precomputed 9-tap (5x5 stride-2) patch mean & 1/(sqrt(9)*std) for instant ZNCC.
        std::vector<float> patchMean;
        std::vector<float> patchInvNorm;
        std::vector<uint8_t> hasTexture;
    };

    struct RelPose {
        float r[9];
        float t[3];
        float fx, fy, cx, cy;
        float k1, k2, p1, p2, k3;
        float maxR2;
        bool hasDistortion;
        const uint8_t* gray;
    };

    static constexpr int kTapDx[9] = { -2, 0, 2, -2, 0, 2, -2, 0, 2 };
    static constexpr int kTapDy[9] = { -2, -2, -2, 0, 0, 0, 2, 2, 2 };

    static void precomputePatchStats(Keyframe& kf) {
        kf.patchMean.assign(kW * kH, 0.0f);
        kf.patchInvNorm.assign(kW * kH, 0.0f);
        kf.hasTexture.assign(kW * kH, 0);
        for (int y = 3; y < kH - 3; ++y) {
            for (int x = 3; x < kW - 3; ++x) {
                float sum = 0.0f;
                float sum2 = 0.0f;
                for (int k = 0; k < 9; ++k) {
                    float v = static_cast<float>(kf.gray[(y + kTapDy[k]) * kW + (x + kTapDx[k])]);
                    sum += v;
                    sum2 += v * v;
                }
                float mean = sum * (1.0f / 9.0f);
                float var = std::max(0.0f, sum2 - 9.0f * mean * mean);
                // Require minimum local contrast (std >= 5.0 gray levels) so flat walls don't match noise.
                if (var >= 9.0f * 25.0f) {
                    int idx = y * kW + x;
                    kf.patchMean[idx] = mean;
                    kf.patchInvNorm[idx] = 1.0f / std::sqrt(var);
                    kf.hasTexture[idx] = 1;
                }
            }
        }
    }

    /**
     * Picks an eviction slot when the keyframe ring is full without evicting spatially diverse
     * baseline neighbors for pure-rotation / near-colocated frames (P2-49).
     */
    int chooseEvictionIndex(const Keyframe& incoming, const std::vector<int>& neighbors) const {
        const int n = static_cast<int>(keyframes_.size());
        if (n <= 1) return 0;
        constexpr double kRedundantBaselineM = 0.025;
        constexpr double kRedundantBaselineSq = kRedundantBaselineM * kRedundantBaselineM;

        auto isNeighbor = [&](int idx) -> bool {
            for (int nb : neighbors) if (nb == idx) return true;
            return false;
        };

        // 1. If incoming KF lacks translation baseline vs an existing KF (pure rotation / jitter),
        // replace that colocated KF directly so spatially diverse baseline KFs are never evicted.
        int closestIdx = -1;
        double minDistSq = kRedundantBaselineSq;
        for (int i = 0; i < n; ++i) {
            const Keyframe& k = keyframes_[i];
            double dx = incoming.centre[0] - k.centre[0];
            double dy = incoming.centre[1] - k.centre[1];
            double dz = incoming.centre[2] - k.centre[2];
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < minDistSq) {
                minDistSq = d2;
                closestIdx = i;
            }
        }
        if (closestIdx >= 0) return closestIdx;

        // 2. Incoming KF adds genuine translation baseline: first evict any older redundant pair member
        // that is not an active neighbor, otherwise evict the oldest non-neighbor keyframe.
        for (int i = 0; i < n; ++i) {
            if (isNeighbor(i)) continue;
            for (int j = i + 1; j < n; ++j) {
                double dx = keyframes_[i].centre[0] - keyframes_[j].centre[0];
                double dy = keyframes_[i].centre[1] - keyframes_[j].centre[1];
                double dz = keyframes_[i].centre[2] - keyframes_[j].centre[2];
                if (dx * dx + dy * dy + dz * dz < kRedundantBaselineSq) return i;
            }
        }
        for (int i = 0; i < n; ++i) {
            if (!isNeighbor(i)) return i;
        }
        return 0;
    }

    std::vector<int> selectNeighbors(const Keyframe& ref) const {
        struct Cand { int idx; double score; };
        std::vector<Cand> cands;
        for (int i = 0; i < static_cast<int>(keyframes_.size()); ++i) {
            const Keyframe& k = keyframes_[i];
            double dx = ref.centre[0] - k.centre[0];
            double dy = ref.centre[1] - k.centre[1];
            double dz = ref.centre[2] - k.centre[2];
            double b = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (b < 0.032 || b > 0.45) continue;
            double vdot = ref.viewDir[0] * k.viewDir[0] +
                          ref.viewDir[1] * k.viewDir[1] +
                          ref.viewDir[2] * k.viewDir[2];
            if (vdot < 0.72) continue; // > ~44 deg apart
            // Prefer baselines around 0.09-0.14 m and strong view overlap.
            double bScore = std::exp(-std::pow((b - 0.11) / 0.09, 2.0));
            cands.push_back({ i, bScore * vdot });
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        std::vector<int> out;
        for (int i = 0; i < std::min<int>(4, static_cast<int>(cands.size())); ++i) {
            out.push_back(cands[i].idx);
        }
        return out;
    }

    static inline float sampleBilinear(const uint8_t* img, float u, float v) {
        int x0 = static_cast<int>(u);
        int y0 = static_cast<int>(v);
        float fx = u - x0;
        float fy = v - y0;
        const uint8_t* r0 = img + y0 * kW + x0;
        const uint8_t* r1 = r0 + kW;
        float top = r0[0] + fx * (r0[1] - r0[0]);
        float bot = r1[0] + fx * (r1[1] - r1[0]);
        return top + fy * (bot - top);
    }

    void runPlaneSweep(
        const Keyframe& ref,
        const std::vector<int>& neighborIds,
        double minDepth,
        double maxDepth,
        std::vector<float>& outDepth,
        std::vector<float>& outConf
    ) const {
        std::vector<RelPose> rels;
        rels.reserve(neighborIds.size());
        for (int id : neighborIds) {
            const Keyframe& src = keyframes_[id];
            // T_ref->src = T_src * inv(T_ref):
            //   R_rs = R_src * R_ref^T
            //   t_rs = t_src - R_rs * t_ref
            RelPose rp;
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    double s = 0.0;
                    for (int m = 0; m < 3; ++m) {
                        s += src.pose.r[row * 3 + m] * ref.pose.r[col * 3 + m];
                    }
                    rp.r[row * 3 + col] = static_cast<float>(s);
                }
            }
            for (int row = 0; row < 3; ++row) {
                double rt = rp.r[row * 3 + 0] * ref.pose.t[0] +
                            rp.r[row * 3 + 1] * ref.pose.t[1] +
                            rp.r[row * 3 + 2] * ref.pose.t[2];
                rp.t[row] = static_cast<float>(src.pose.t[row] - rt);
            }
            rp.fx = static_cast<float>(src.cam.fx);
            rp.fy = static_cast<float>(src.cam.fy);
            rp.cx = static_cast<float>(src.cam.cx);
            rp.cy = static_cast<float>(src.cam.cy);
            rp.k1 = static_cast<float>(src.cam.k1);
            rp.k2 = static_cast<float>(src.cam.k2);
            rp.p1 = static_cast<float>(src.cam.p1);
            rp.p2 = static_cast<float>(src.cam.p2);
            rp.k3 = static_cast<float>(src.cam.k3);
            rp.maxR2 = static_cast<float>(src.cam.maxMonotonicR * src.cam.maxMonotonicR);
            rp.hasDistortion = (src.cam.k1 != 0.0 || src.cam.k2 != 0.0 ||
                                src.cam.p1 != 0.0 || src.cam.p2 != 0.0 || src.cam.k3 != 0.0);
            rp.gray = src.gray.data();
            rels.push_back(rp);
        }

        const float invMin = static_cast<float>(1.0 / maxDepth);
        const float invMax = static_cast<float>(1.0 / minDepth);
        float invDepths[kNumPlanes];
        for (int d = 0; d < kNumPlanes; ++d) {
            float frac = static_cast<float>(d) / static_cast<float>(kNumPlanes - 1);
            invDepths[d] = invMin + frac * (invMax - invMin);
        }

        // Precompute undistorted reference camera rays for all 160x120 pixels (Brown-Conrady exact).
        std::vector<float> refRayX(kW * kH);
        std::vector<float> refRayY(kW * kH);
        for (int y = 0; y < kH; ++y) {
            const int row = y * kW;
            for (int x = 0; x < kW; ++x) {
                double rx, ry;
                ref.cam.undistort(static_cast<double>(x), static_cast<double>(y), rx, ry);
                refRayX[row + x] = static_cast<float>(rx);
                refRayY[row + x] = static_cast<float>(ry);
            }
        }
        const int nSrc = static_cast<int>(rels.size());

        auto processBand = [&](int yStart, int yEnd) {
            float scores[kNumPlanes];
            float refPatch[9];
            float srcPatch[9];
            for (int y = yStart; y < yEnd; ++y) {
                for (int x = 3; x < kW - 3; ++x) {
                    const int idx = y * kW + x;
                    if (!ref.hasTexture[idx]) continue;

                    const float meanR = ref.patchMean[idx];
                    const float invNormR = ref.patchInvNorm[idx];
                    for (int k = 0; k < 9; ++k) {
                        refPatch[k] = static_cast<float>(ref.gray[(y + kTapDy[k]) * kW + (x + kTapDx[k])]) - meanR;
                    }

                    const float rx0 = refRayX[idx];
                    const float ry0 = refRayY[idx];
                    const float drxDx = 0.5f * (refRayX[idx + 1] - refRayX[idx - 1]);
                    const float dryDx = 0.5f * (refRayY[idx + 1] - refRayY[idx - 1]);
                    const float drxDy = 0.5f * (refRayX[idx + kW] - refRayX[idx - kW]);
                    const float dryDy = 0.5f * (refRayY[idx + kW] - refRayY[idx - kW]);
                    // Precompute rotated ray + tap ray derivatives per source view.
                    float bestScore = -1.0f;
                    int bestD = -1;

                    for (int d = 0; d < kNumPlanes; ++d) {
                        const float invZ = invDepths[d];
                        float top1 = -1.0f, top2 = -1.0f;
                        int validViews = 0;
                        for (int s = 0; s < nSrc; ++s) {
                            const RelPose& rp = rels[s];
                            // Project center first for quick bounds rejection (with Brown-Conrady distortion).
                            float pxC = rp.r[0] * rx0 + rp.r[1] * ry0 + rp.r[2] + rp.t[0] * invZ;
                            float pyC = rp.r[3] * rx0 + rp.r[4] * ry0 + rp.r[5] + rp.t[1] * invZ;
                            float pzC = rp.r[6] * rx0 + rp.r[7] * ry0 + rp.r[8] + rp.t[2] * invZ;
                            if (pzC <= 0.05f) continue;
                            float invPzC = 1.0f / pzC;
                            float xn = pxC * invPzC;
                            float yn = pyC * invPzC;
                            float r2 = xn * xn + yn * yn;
                            if (!std::isfinite(r2) || r2 > rp.maxR2) continue;

                            float uc, vc;
                            float j00 = 1.0f, j01 = 0.0f, j11 = 1.0f;
                            if (rp.hasDistortion) {
                                float rad = 1.0f + r2 * (rp.k1 + r2 * (rp.k2 + r2 * rp.k3));
                                float dr = rp.k1 + r2 * (2.0f * rp.k2 + r2 * 3.0f * rp.k3);
                                float xd = xn * rad + 2.0f * rp.p1 * xn * yn + rp.p2 * (r2 + 2.0f * xn * xn);
                                float yd = yn * rad + rp.p1 * (r2 + 2.0f * yn * yn) + 2.0f * rp.p2 * xn * yn;
                                uc = rp.fx * xd + rp.cx;
                                vc = rp.fy * yd + rp.cy;
                                j00 = rad + 2.0f * xn * xn * dr + 2.0f * rp.p1 * yn + 6.0f * rp.p2 * xn;
                                j01 = 2.0f * xn * yn * dr + 2.0f * rp.p1 * xn + 2.0f * rp.p2 * yn;
                                j11 = rad + 2.0f * yn * yn * dr + 2.0f * rp.p2 * xn + 6.0f * rp.p1 * yn;
                            } else {
                                uc = rp.fx * xn + rp.cx;
                                vc = rp.fy * yn + rp.cy;
                            }
                            if (uc < 3.0f || uc >= kW - 4.0f || vc < 3.0f || vc >= kH - 4.0f) continue;

                            // Project 9-tap patch via local linearized homography + distortion Jacobian
                            // at depth 1/invZ (exact within 0.02 px across +-2 px patch).
                            float dpxDx = rp.r[0] * drxDx + rp.r[1] * dryDx;
                            float dpyDx = rp.r[3] * drxDx + rp.r[4] * dryDx;
                            float dpzDx = rp.r[6] * drxDx + rp.r[7] * dryDx;
                            float dpxDy = rp.r[0] * drxDy + rp.r[1] * dryDy;
                            float dpyDy = rp.r[3] * drxDy + rp.r[4] * dryDy;
                            float dpzDy = rp.r[6] * drxDy + rp.r[7] * dryDy;
                            float dxnDx = (dpxDx - xn * dpzDx) * invPzC;
                            float dynDx = (dpyDx - yn * dpzDx) * invPzC;
                            float dxnDy = (dpxDy - xn * dpzDy) * invPzC;
                            float dynDy = (dpyDy - yn * dpzDy) * invPzC;
                            float duDx = rp.fx * (j00 * dxnDx + j01 * dynDx);
                            float dvDx = rp.fy * (j01 * dxnDx + j11 * dynDx);
                            float duDy = rp.fx * (j00 * dxnDy + j01 * dynDy);
                            float dvDy = rp.fy * (j01 * dxnDy + j11 * dynDy);

                            bool inside = true;
                            float sumS = 0.0f;
                            for (int k = 0; k < 9; ++k) {
                                float su = uc + duDx * kTapDx[k] + duDy * kTapDy[k];
                                float sv = vc + dvDx * kTapDx[k] + dvDy * kTapDy[k];
                                if (su < 0.0f || su >= kW - 1.001f || sv < 0.0f || sv >= kH - 1.001f) {
                                    inside = false; break;
                                }
                                float val = sampleBilinear(rp.gray, su, sv);
                                srcPatch[k] = val;
                                sumS += val;
                            }
                            if (!inside) continue;
                            float meanS = sumS * (1.0f / 9.0f);
                            float num = 0.0f, varS = 0.0f;
                            for (int k = 0; k < 9; ++k) {
                                float ds = srcPatch[k] - meanS;
                                num += refPatch[k] * ds;
                                varS += ds * ds;
                            }
                            if (varS < 9.0f * 16.0f) continue;
                            float ncc = num * invNormR / std::sqrt(varS);
                            ++validViews;
                            if (ncc > top1) { top2 = top1; top1 = ncc; }
                            else if (ncc > top2) { top2 = ncc; }
                        }
                        // Reject single-view occlusion matches whenever >= 2 source views exist (P2-49).
                        float agg = -1.0f;
                        if (nSrc >= 2) {
                            if (validViews >= 2) agg = 0.5f * (top1 + top2);
                        } else if (validViews == 1) {
                            agg = top1;
                        }
                        scores[d] = agg;
                        if (agg > bestScore) {
                            bestScore = agg;
                            bestD = d;
                        }
                    }

                    if (bestD < 1 || bestD >= kNumPlanes - 1 || bestScore < 0.62f) continue;

                    // Uniqueness check: reject ambiguous periodic/flat regions.
                    float secondBest = -1.0f;
                    for (int d = 0; d < kNumPlanes; ++d) {
                        if (std::abs(d - bestD) <= 3) continue;
                        if (scores[d] > secondBest) secondBest = scores[d];
                    }
                    if (secondBest > -0.5f && (bestScore - secondBest) < 0.045f) continue;

                    // Sub-plane parabolic interpolation in inverse-depth space.
                    float sm = scores[bestD - 1];
                    float s0 = scores[bestD];
                    float sp = scores[bestD + 1];
                    float delta = 0.0f;
                    if (sm > -0.5f && sp > -0.5f) {
                        float denom = sm - 2.0f * s0 + sp;
                        if (std::abs(denom) > 1e-5f) {
                            delta = std::clamp(0.5f * (sm - sp) / denom, -0.5f, 0.5f);
                        }
                    }
                    float step = (invMax - invMin) / static_cast<float>(kNumPlanes - 1);
                    float invZ = invDepths[bestD] + delta * step;
                    if (invZ > 1e-4f) {
                        outDepth[idx] = 1.0f / invZ;
                        outConf[idx] = std::clamp((bestScore - 0.55f) / 0.45f, 0.15f, 1.0f);
                    }
                }
            }
        };

        // Run across 4 worker threads (band height ~28 rows each) for ~6-12 ms latency on mobile.
        constexpr int kThreads = 4;
        std::thread workers[kThreads - 1];
        const int totalRows = kH - 6;
        const int band = (totalRows + kThreads - 1) / kThreads;
        for (int t = 0; t < kThreads - 1; ++t) {
            int y0 = 3 + t * band;
            int y1 = std::min(kH - 3, y0 + band);
            workers[t] = std::thread(processBand, y0, y1);
        }
        processBand(3 + (kThreads - 1) * band, kH - 3);
        for (int t = 0; t < kThreads - 1; ++t) workers[t].join();
    }

    /**
     * 3x3 consistent-neighbor speckle/median filter followed by a gentle 5x5 pinhole fill
     * for tiny textureless holes surrounded by consistent depth.
     */
    static int filterAndFillDepth(
        const std::vector<float>& rawD,
        const std::vector<float>& rawC,
        std::vector<float>& outD,
        std::vector<float>& outC
    ) {
        std::vector<float> medD(kW * kH, 0.0f);
        std::vector<float> medC(kW * kH, 0.0f);
        float win[9];

        // Pass 1: 3x3 spatial consistency & median filter (eliminates flying outlier specks).
        for (int y = 4; y < kH - 4; ++y) {
            for (int x = 4; x < kW - 4; ++x) {
                int idx = y * kW + x;
                float d0 = rawD[idx];
                if (d0 <= 0.0f) continue;
                float tol = d0 * 0.08f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        float dn = rawD[(y + dy) * kW + (x + dx)];
                        if (dn > 0.0f && std::abs(dn - d0) <= tol) {
                            win[cnt++] = dn;
                        }
                    }
                }
                if (cnt >= 4) {
                    std::sort(win, win + cnt);
                    medD[idx] = win[cnt / 2];
                    medC[idx] = rawC[idx];
                }
            }
        }

        // Pass 2: gentle 5x5 pinhole fill only where >= 10 nearby pixels agree tightly (<= 5% spread).
        int valid = 0;
        float fillBuf[25];
        for (int y = 4; y < kH - 4; ++y) {
            for (int x = 4; x < kW - 4; ++x) {
                int idx = y * kW + x;
                if (medD[idx] > 0.0f) {
                    outD[idx] = medD[idx];
                    outC[idx] = medC[idx];
                    ++valid;
                    continue;
                }
                int cnt = 0;
                for (int dy = -2; dy <= 2; ++dy) {
                    for (int dx = -2; dx <= 2; ++dx) {
                        float dn = medD[(y + dy) * kW + (x + dx)];
                        if (dn > 0.0f) fillBuf[cnt++] = dn;
                    }
                }
                if (cnt >= 10) {
                    std::sort(fillBuf, fillBuf + cnt);
                    float med = fillBuf[cnt / 2];
                    if ((fillBuf[(cnt * 3) / 4] - fillBuf[cnt / 4]) <= med * 0.05f) {
                        outD[idx] = med;
                        outC[idx] = 0.35f; // lower weight for filled pinholes
                        ++valid;
                    }
                }
            }
        }
        return valid;
    }

    mutable std::mutex opMtx_;
    mutable std::mutex kfMtx_;
    std::deque<Keyframe> keyframes_;
    bool hasLastKf_ = false;
};

} // namespace livemvs
