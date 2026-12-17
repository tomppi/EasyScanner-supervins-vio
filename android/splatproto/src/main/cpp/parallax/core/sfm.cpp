// Parallax: incremental Structure-from-Motion driver.
//
// The pipeline follows the standard incremental design (Snavely et al. 2006; Schoenberger &
// Frahm, "Structure-from-Motion Revisited", CVPR 2016):
//   SIFT -> mutual ratio-test matching -> five-point RANSAC verification -> feature tracks
//   -> initial pair (many inliers, wide triangulation angle, not homography-dominated)
//   -> PnP-RANSAC registration -> DLT triangulation -> local / global bundle adjustment.
// Metric scale comes from the known baseline between rear cameras captured simultaneously,
// and the vertical axis from the gravity sensor.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <opencv2/calib3d.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <PoseLib/robust.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <sstream>
#include <unordered_map>

#include "internal.hpp"

namespace parallax {

namespace {

bool extractVioPose(const ImageInput& in, cv::Matx33d& R, cv::Vec3d& C, cv::Vec3d& viewDir) {
    if (!in.hasVio) return false;
    for (int k = 0; k < 9; ++k) if (!std::isfinite(in.vioR[k])) return false;
    for (int k = 0; k < 3; ++k) if (!std::isfinite(in.vioT[k])) return false;
    R = cv::Matx33d(in.vioR[0], in.vioR[1], in.vioR[2],
                    in.vioR[3], in.vioR[4], in.vioR[5],
                    in.vioR[6], in.vioR[7], in.vioR[8]);
    const cv::Vec3d t(in.vioT[0], in.vioT[1], in.vioT[2]);
    C = -(R.t() * t);
    // Row 2 of world->camera R is camera optical axis (+Z_cam) expressed in world coordinates.
    cv::Vec3d d(R(2, 0), R(2, 1), R(2, 2));
    const double dn = cv::norm(d);
    if (!std::isfinite(C[0]) || !std::isfinite(C[1]) || !std::isfinite(C[2]) || !std::isfinite(dn) || dn < 1e-6) {
        return false;
    }
    viewDir = d * (1.0 / dn);
    return true;
}

double rotationDiffDeg(const cv::Matx33d& A, const cv::Matx33d& B) {
    const cv::Matx33d dR = A * B.t();
    const double tr = dR(0, 0) + dR(1, 1) + dR(2, 2);
    const double c = std::clamp((tr - 1.0) * 0.5, -1.0, 1.0);
    return std::acos(c) * (180.0 / kPi);
}

bool solveUmeyamaSim3(const std::vector<cv::Vec3d>& src,
                      const std::vector<cv::Vec3d>& dst,
                      const std::vector<int>& subset,
                      double& outScale,
                      cv::Matx33d& outR,
                      cv::Vec3d& outT) {
    const int m = int(subset.size());
    if (m < 4) return false;
    cv::Vec3d muS(0, 0, 0), muD(0, 0, 0);
    for (int idx : subset) { muS += src[idx]; muD += dst[idx]; }
    muS *= (1.0 / double(m));
    muD *= (1.0 / double(m));

    cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F);
    double varS = 0.0;
    for (int idx : subset) {
        const cv::Vec3d ds = src[idx] - muS;
        const cv::Vec3d dd = dst[idx] - muD;
        varS += ds.dot(ds);
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                cov.at<double>(r, c) += dd[r] * ds[c];
    }
    if (!std::isfinite(varS) || varS < 1e-6) return false;

    cv::Mat w, u, vt;
    cv::SVD::compute(cov, w, u, vt);
    cv::Mat Rmat = u * vt;
    if (cv::determinant(Rmat) < 0.0) {
        for (int r = 0; r < 3; ++r) u.at<double>(r, 2) *= -1.0;
        Rmat = u * vt;
    }
    const cv::Matx33d R(Rmat);
    double num = 0.0;
    for (int idx : subset) {
        num += (dst[idx] - muD).dot(R * (src[idx] - muS));
    }
    const double sc = num / varS;
    if (!std::isfinite(sc) || sc <= 1e-4 || sc > 1e5) return false;
    outScale = sc;
    outR = R;
    outT = muD - sc * (R * muS);
    return std::isfinite(outT[0]) && std::isfinite(outT[1]) && std::isfinite(outT[2]);
}

}  // namespace

bool vioHasSpatialMotion(const State& s) {
    const int n = int(s.images.size());
    if (n < 3) return false;
    std::vector<cv::Vec3d> centres;
    std::vector<cv::Vec3d> dirs;
    centres.reserve(n);
    dirs.reserve(n);
    for (const auto& im : s.images) {
        cv::Matx33d R;
        cv::Vec3d C, d;
        if (extractVioPose(im.input, R, C, d)) {
            centres.push_back(C);
            dirs.push_back(d);
        }
    }
    // Require >= 80% valid VIO poses.
    if (int(centres.size()) * 5 < n * 4) return false;

    cv::Vec3d meanC(0, 0, 0), meanD(0, 0, 0);
    for (size_t i = 0; i < centres.size(); ++i) {
        meanC += centres[i];
        meanD += dirs[i];
    }
    meanC *= (1.0 / double(centres.size()));
    const double meanDn = cv::norm(meanD);
    const cv::Vec3d refD = meanDn > 1e-6 ? (meanD * (1.0 / meanDn)) : dirs[0];

    double maxDist = 0.0;
    double maxAngDeg = 0.0;
    for (size_t i = 0; i < centres.size(); ++i) {
        maxDist = std::max(maxDist, cv::norm(centres[i] - meanC));
        const double ca = std::clamp(dirs[i].dot(refD), -1.0, 1.0);
        maxAngDeg = std::max(maxAngDeg, std::acos(ca) * (180.0 / kPi));
    }
    // Guard against static-phone turntable captures where VIO was left running.
    return maxDist >= 0.05 || maxAngDeg >= 20.0;
}

std::vector<std::pair<int, int>> selectVioCovisiblePairs(const State& s, int* outDroppedOpposite) {
    const int n = int(s.images.size());
    const int w = std::max(2, s.opt.matchWindow);
    std::vector<char> hasPose(n, 0);
    std::vector<cv::Vec3d> C(n, cv::Vec3d(0, 0, 0));
    std::vector<cv::Vec3d> D(n, cv::Vec3d(0, 0, 1));
    cv::Vec3d meanC(0, 0, 0);
    int vioCnt = 0;
    for (int i = 0; i < n; ++i) {
        cv::Matx33d R;
        if (extractVioPose(s.images[i].input, R, C[i], D[i])) {
            hasPose[i] = 1;
            meanC += C[i];
            ++vioCnt;
        }
    }
    if (vioCnt > 0) meanC *= (1.0 / double(vioCnt));

    std::vector<double> radii;
    radii.reserve(vioCnt);
    for (int i = 0; i < n; ++i) if (hasPose[i]) radii.push_back(cv::norm(C[i] - meanC));
    double orbitRad = 0.30;
    if (!radii.empty()) {
        std::nth_element(radii.begin(), radii.begin() + radii.size() / 2, radii.end());
        orbitRad = std::max(0.12, radii[radii.size() / 2]);
    }

    constexpr double kMinViewCos = 0.25;      // ~75.5 deg hard opposite-side cull
    constexpr double kLoopViewCos = 0.70;     // ~45.6 deg same-facing loop/cross-ring candidate
    const int kSpatial = std::clamp(w + 2, 10, 16);
    const int kLoop = 3;

    std::set<std::pair<int, int>> pairs;
    // 1. Always preserve simultaneous multi-camera rig pairs.
    for (int i = 0; i < n; ++i) {
        if (s.images[i].input.rigGroup < 0) continue;
        for (int j = i + 1; j < n; ++j) {
            if (s.images[i].input.rigGroup == s.images[j].input.rigGroup) pairs.insert({i, j});
        }
    }

    int droppedOpp = 0;
    std::vector<std::pair<double, int>> spatialCands;
    std::vector<std::pair<double, int>> loopCands;
    spatialCands.reserve(n);
    loopCands.reserve(n);

    for (int i = 0; i < n; ++i) {
        if (!hasPose[i]) {
            // Non-VIO straggler: fall back to classic sequential window.
            for (int k = 1; k <= w; ++k) {
                if (n > 2 * w + 1) pairs.insert(std::minmax(i, (i + k) % n));
                else if (i + k < n) pairs.insert({i, i + k});
            }
            continue;
        }

        // 2. Short sequential backbone keeps temporal connectivity intact across rapid turns.
        const int seqSpan = std::min(4, w);
        for (int k = 1; k <= seqSpan; ++k) {
            const int j = (n > 2 * w + 1) ? ((i + k) % n) : (i + k);
            if (j >= n || j == i) continue;
            if (k <= 2 || !hasPose[j] || D[i].dot(D[j]) >= kMinViewCos) {
                pairs.insert(std::minmax(i, j));
            }
        }

        // 3. 3D spatial + angular covisible neighbors (catches Mid<->Low<->High<->Zenith rings
        //    and 360-degree revisits while skipping opposite sides of the subject).
        spatialCands.clear();
        loopCands.clear();
        for (int j = 0; j < n; ++j) {
            if (j == i || !hasPose[j]) continue;
            const double cosAng = std::clamp(D[i].dot(D[j]), -1.0, 1.0);
            if (cosAng < kMinViewCos) {
                if (j > i) ++droppedOpp;
                continue;
            }
            const double angRad = std::acos(cosAng);
            const cv::Vec3d rel = C[j] - C[i];
            const double distNorm = cv::norm(rel) / orbitRad;
            const double along = rel.dot(D[i]);
            const double perpNorm = cv::norm(rel - along * D[i]) / orbitRad;
            const double score = angRad + 0.60 * distNorm + 0.20 * perpNorm;
            spatialCands.emplace_back(score, j);

            const int gap = std::abs(i - j);
            const int circGap = std::min(gap, n - gap);
            if (circGap > w && cosAng >= kLoopViewCos) {
                loopCands.emplace_back(score, j);
            }
        }

        if (int(spatialCands.size()) > kSpatial) {
            std::nth_element(spatialCands.begin(), spatialCands.begin() + kSpatial, spatialCands.end());
            spatialCands.resize(kSpatial);
        }
        for (const auto& sc : spatialCands) pairs.insert(std::minmax(i, sc.second));

        if (int(loopCands.size()) > kLoop) {
            std::nth_element(loopCands.begin(), loopCands.begin() + kLoop, loopCands.end());
            loopCands.resize(kLoop);
        }
        for (const auto& lc : loopCands) pairs.insert(std::minmax(i, lc.second));
    }

    if (outDroppedOpposite) *outDroppedOpposite = droppedOpp;
    return {pairs.begin(), pairs.end()};
}

bool fitValidatedVioSim3(const State& s, VioSim3& out) {
    std::vector<cv::Vec3d> cVio, cBa;
    std::vector<cv::Matx33d> rVio, rBa;
    cVio.reserve(s.images.size());
    cBa.reserve(s.images.size());
    rVio.reserve(s.images.size());
    rBa.reserve(s.images.size());
    for (const auto& im : s.images) {
        if (!im.registered) continue;
        cv::Matx33d Rv;
        cv::Vec3d Cv, Dv;
        if (!extractVioPose(im.input, Rv, Cv, Dv)) continue;
        const cv::Vec3d Cb = im.centre();
        if (!std::isfinite(Cb[0]) || !std::isfinite(Cb[1]) || !std::isfinite(Cb[2])) continue;
        cVio.push_back(Cv);
        cBa.push_back(Cb);
        rVio.push_back(Rv);
        rBa.push_back(im.R);
    }
    const int m = int(cVio.size());
    if (m < 5) return false;

    auto medianRadius = [](const std::vector<cv::Vec3d>& pts) -> double {
        cv::Vec3d mean(0, 0, 0);
        for (const auto& p : pts) mean += p;
        mean *= (1.0 / double(pts.size()));
        std::vector<double> d;
        d.reserve(pts.size());
        for (const auto& p : pts) d.push_back(cv::norm(p - mean));
        std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
        return d[d.size() / 2];
    };
    const double vioSpread = medianRadius(cVio);
    const double baSpread = medianRadius(cBa);
    // Reject stationary/turntable VIO or degenerate BA camera clouds.
    if (vioSpread < 0.03 || baSpread < 1e-4) return false;

    std::vector<int> allIdx(m);
    std::iota(allIdx.begin(), allIdx.end(), 0);
    double sc = 1.0;
    cv::Matx33d R = cv::Matx33d::eye();
    cv::Vec3d t(0, 0, 0);
    if (!solveUmeyamaSim3(cVio, cBa, allIdx, sc, R, t)) return false;

    std::vector<double> errs(m);
    for (int k = 0; k < m; ++k) errs[k] = cv::norm((sc * (R * cVio[k]) + t) - cBa[k]);
    std::vector<double> sortedErrs = errs;
    std::nth_element(sortedErrs.begin(), sortedErrs.begin() + m / 2, sortedErrs.end());
    const double medErr1 = sortedErrs[m / 2];
    const double thr = std::max(2.5 * medErr1, 0.04 * baSpread);

    std::vector<int> inliers;
    inliers.reserve(m);
    for (int k = 0; k < m; ++k) if (errs[k] <= thr) inliers.push_back(k);
    if (int(inliers.size()) < 5 || int(inliers.size()) * 5 < m * 3) return false;

    if (!solveUmeyamaSim3(cVio, cBa, inliers, sc, R, t)) return false;

    std::vector<double> posErrs, rotErrs;
    posErrs.reserve(inliers.size());
    rotErrs.reserve(inliers.size());
    for (int k : inliers) {
        posErrs.push_back(cv::norm((sc * (R * cVio[k]) + t) - cBa[k]));
        const cv::Matx33d rPred = rVio[k] * R.t();
        rotErrs.push_back(rotationDiffDeg(rBa[k], rPred));
    }
    std::nth_element(posErrs.begin(), posErrs.begin() + posErrs.size() / 2, posErrs.end());
    std::nth_element(rotErrs.begin(), rotErrs.begin() + rotErrs.size() / 2, rotErrs.end());
    const double medPos = posErrs[posErrs.size() / 2];
    const double medRot = rotErrs[rotErrs.size() / 2];

    // Require genuine geometric agreement between VIO and visual SfM before enabling VIO priors/rescue.
    if (medPos > 0.12 * baSpread || medRot > 25.0) return false;

    out.scale = sc;
    out.R = R;
    out.t = t;
    out.inliers = int(inliers.size());
    out.medianErr = medPos;
    out.orbitRadius = baSpread;
    return true;
}

namespace {

struct Cancelled {};

class Pipeline {
public:
    Pipeline(State& s, const ProgressFn& progress) : s_(s), progress_(progress) {}

    bool usedVio_ = false;

    void report(const std::string& stage, float f) {
        if (progress_ && !progress_(stage, f)) throw Cancelled{};
    }

    bool neuralActive() const {
        return s_.opt.featureMode != FeatureMode::SiftOnly &&
               (bool(s_.neural.extractRaCo) || bool(s_.neural.extractXFeat)) &&
               bool(s_.neural.matchLighterGlue);
    }

    bool extract() {
        const int n = int(s_.images.size());
        std::vector<char> ok(n, 0);
        const bool useNeural = neuralActive();
        const bool runSift = !useNeural || s_.opt.featureMode != FeatureMode::NeuralOnly;
        const int chunk = std::max(1, std::min(8, cv::getNumThreads()));
        long long totalSift = 0;
        long long totalNeural = 0;

        for (int start = 0; start < n; start += chunk) {
            const int end = std::min(n, start + chunk);
            const int count = end - start;
            std::vector<cv::Mat> g640(useNeural ? count : 0);
            std::vector<cv::Mat> gFull(useNeural ? count : 0);
            std::vector<cv::Mat> bgrFull(useNeural ? count : 0);

            cv::parallel_for_(cv::Range(start, end), [&](const cv::Range& r) {
                for (int i = r.start; i < r.end; ++i) {
                    const int loc = i - start;
                    ok[i] = extractFeatures(
                        s_, i, runSift,
                        useNeural ? &g640[loc] : nullptr,
                        useNeural ? &gFull[loc] : nullptr,
                        useNeural ? &bgrFull[loc] : nullptr) ? 1 : 0;
                }
            });
            if (useNeural) {
                // Run XFeat on the calling JNI thread (serialized on Hexagon HTP NPU, ~3 ms/img)
                // then drop chunk full-res images immediately to keep peak RAM tight.
                for (int i = start; i < end; ++i) {
                    if (!ok[i]) continue;
                    const int loc = i - start;
                    totalNeural += appendNeuralFeatures(s_, i, g640[loc], gFull[loc], bgrFull[loc]);
                }
            }
            for (int i = start; i < end; ++i) {
                if (ok[i]) totalSift += s_.images[i].siftCount;
            }
            report("Detecting features", 0.20f * end / n);
        }
        for (int i = 0; i < n; ++i)
            if (!ok[i]) {
                log_ += "cannot read " + s_.images[i].input.path + "\n";
                return false;
            }
        int racoImgs = 0;
        for (int i = 0; i < n; ++i) if (s_.images[i].usedRaCo) ++racoImgs;
        std::ostringstream ss;
        const char* modeName = useNeural
            ? (racoImgs > 0
                ? (runSift ? "hybrid(RootSIFT+RaCo-C/NPU)" : "raco-c(NPU)")
                : (runSift ? "hybrid(RootSIFT+XFeat/NPU)" : "xfeat(NPU)"))
            : "sift";
        ss << "features [" << modeName << "]: avg_sift=" << (n > 0 ? totalSift / n : 0)
           << (racoImgs > 0 ? " avg_raco=" : " avg_xfeat=") << (n > 0 ? totalNeural / n : 0) << "\n";
        log_ += ss.str();
        return true;
    }

    std::vector<std::pair<int, int>> candidatePairs() {
        if (vioHasSpatialMotion(s_)) {
            int droppedOpp = 0;
            auto covis = selectVioCovisiblePairs(s_, &droppedOpp);
            std::ostringstream ss;
            ss << "VIO covisible pairs: " << covis.size() << " (pruned " << droppedOpp << " opposite-side pairs)\n";
            log_ += ss.str();
            return covis;
        }
        const int n = int(s_.images.size());
        const int w = s_.opt.matchWindow;
        std::set<std::pair<int, int>> pairs;
        for (int i = 0; i < n; ++i)
            for (int k = 1; k <= w; ++k) {
                if (n > 2 * w + 1) pairs.insert(std::minmax(i, (i + k) % n));  // closes an orbit
                else if (i + k < n) pairs.insert({i, i + k});
            }
        // Sparse long-range pairs catch revisits that are not sequential neighbours.
        for (int i = 0; i < n; i += 5)
            for (int j = i + 5; j < n; j += 5) pairs.insert({i, j});
        // Simultaneous captures of the camera rig.
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j)
                if (s_.images[i].input.rigGroup >= 0 && s_.images[i].input.rigGroup == s_.images[j].input.rigGroup)
                    pairs.insert({i, j});
        return {pairs.begin(), pairs.end()};
    }

    void matchAll() {
        const auto cand = candidatePairs();
        std::vector<PairGeometry> geo(cand.size());
        std::vector<char> ok(cand.size(), 0);
        const bool useNeural = neuralActive();
        const bool runSift = !useNeural || s_.opt.featureMode != FeatureMode::NeuralOnly;
        const int chunk = std::max(4, 2 * cv::getNumThreads());
        long long totalLgMatches = 0;
        int pairsWithLg = 0;

        for (int start = 0; start < int(cand.size()); start += chunk) {
            const int end = std::min(int(cand.size()), start + chunk);
            const int count = end - start;
            std::vector<std::vector<std::pair<int, int>>> lgChunk(useNeural ? count : 0);

            if (useNeural) {
                // Run LighterGlue synchronously on the calling JNI thread (Hexagon HTP NPU / GPU, ~3.5 ms/pair).
                for (int k = start; k < end; ++k) {
                    const Image& A = s_.images[cand[k].first];
                    const Image& B = s_.images[cand[k].second];
                    const int na = int(A.xfeatKp640.size()) / 2;
                    const int nb = int(B.xfeatKp640.size()) / 2;
                    if (na >= 8 && nb >= 8 &&
                        int(A.xfeatDesc64.size()) >= na * 64 && int(B.xfeatDesc64.size()) >= nb * 64) {
                        auto lg = s_.neural.matchLighterGlue(
                            A.xfeatKp640.data(), A.xfeatDesc64.data(), na,
                            B.xfeatKp640.data(), B.xfeatDesc64.data(), nb);
                        if (!lg.empty()) {
                            totalLgMatches += static_cast<long long>(lg.size());
                            ++pairsWithLg;
                            lgChunk[k - start] = std::move(lg);
                        }
                    }
                }
            }

            cv::parallel_for_(cv::Range(start, end), [&](const cv::Range& r) {
                for (int k = r.start; k < r.end; ++k) {
                    const int a = cand[k].first, b = cand[k].second;
                    const Image& A = s_.images[a];
                    const Image& B = s_.images[b];
                    std::vector<std::pair<int, int>> m;
                    if (runSift) {
                        m = matchDescriptors(A, B, s_.opt.ratioTest);
                    }
                    bool hasLg = false;
                    if (useNeural) {
                        const auto& lg = lgChunk[k - start];
                        if (!lg.empty()) {
                            hasLg = true;
                            const int offA = A.siftCount;
                            const int offB = B.siftCount;
                            const int maxA = int(A.pixels.size());
                            const int maxB = int(B.pixels.size());
                            const size_t siftEnd = m.size();
                            m.reserve(siftEnd + lg.size());
                            for (const auto& pr : lg) {
                                const int ia = offA + pr.first;
                                const int ib = offB + pr.second;
                                if (ia < offA || ia >= maxA || ib < offB || ib >= maxB) continue;
                                // Deduplicate any LighterGlue match that lands on top of an existing SIFT corner.
                                bool dup = false;
                                if (siftEnd > 0) {
                                    const cv::Point2f& pa = A.pixels[ia];
                                    const cv::Point2f& pb = B.pixels[ib];
                                    for (size_t sIdx = 0; sIdx < siftEnd; ++sIdx) {
                                        const cv::Point2f& sa = A.pixels[m[sIdx].first];
                                        const float dxa = pa.x - sa.x, dya = pa.y - sa.y;
                                        if (dxa * dxa + dya * dya <= 9.0f) {
                                            const cv::Point2f& sb = B.pixels[m[sIdx].second];
                                            const float dxb = pb.x - sb.x, dyb = pb.y - sb.y;
                                            if (dxb * dxb + dyb * dyb <= 9.0f) { dup = true; break; }
                                        }
                                    }
                                }
                                if (!dup) m.emplace_back(ia, ib);
                            }
                        }
                    }
                    ok[k] = verifyPair(s_, a, b, m, geo[k], hasLg) ? 1 : 0;
                }
            });
            report("Matching images", 0.20f + 0.25f * end / std::max<size_t>(1, cand.size()));
        }
        for (size_t k = 0; k < cand.size(); ++k)
            if (ok[k]) s_.pairs.push_back(std::move(geo[k]));
        std::ostringstream ss;
        ss << "verified pairs: " << s_.pairs.size() << " of " << cand.size();
        if (useNeural) {
            ss << " (LighterGlue matched " << pairsWithLg << " pairs, avg="
               << (pairsWithLg > 0 ? totalLgMatches / pairsWithLg : 0) << ")";
        }
        ss << "\n";
        log_ += ss.str();
    }

    void buildTracks() {
        std::vector<int> offset(s_.images.size() + 1, 0);
        for (size_t i = 0; i < s_.images.size(); ++i) offset[i + 1] = offset[i] + int(s_.images[i].pixels.size());
        std::vector<int> parent(offset.back());
        std::iota(parent.begin(), parent.end(), 0);
        auto find = [&](int x) {
            while (parent[x] != x) x = parent[x] = parent[parent[x]];
            return x;
        };
        for (const auto& p : s_.pairs)
            for (const auto& m : p.inliers) {
                const int x = find(offset[p.a] + m.first), y = find(offset[p.b] + m.second);
                if (x != y) parent[std::max(x, y)] = std::min(x, y);
            }
        std::unordered_map<int, int> rootToTrack;
        for (size_t i = 0; i < s_.images.size(); ++i)
            for (int k = 0; k < int(s_.images[i].pixels.size()); ++k) {
                const int node = offset[i] + k;
                const int root = find(node);
                auto it = rootToTrack.find(root);
                int id;
                if (it == rootToTrack.end()) {
                    id = int(s_.tracks.size());
                    rootToTrack[root] = id;
                    s_.tracks.emplace_back();
                } else {
                    id = it->second;
                }
                s_.tracks[id].elements.push_back({int(i), k});
            }
        // A track may not see the same image twice. When transitive matches put two keypoints
        // of one image in a component, which one is right is unknown: drop that image from it.
        for (size_t id = 0; id < s_.tracks.size(); ++id) {
            auto& el = s_.tracks[id].elements;
            std::map<int, int> perImage;
            for (const auto& e : el) perImage[e.image]++;
            std::vector<Observation> kept;
            for (const auto& e : el)
                if (perImage[e.image] == 1) kept.push_back(e);
            el.swap(kept);
            if (el.size() < 2) { el.clear(); continue; }
            for (const auto& e : el) s_.images[e.image].track[e.keypoint] = int(id);
        }
        injectMarkerTracks();
    }

    // Inject detected sub-pixel ArUco marker corners as deterministic, outlier-free tracks
    // across every view observing each marker ID (including 360-degree loop closures that SIFT
    // may not match). These participate directly in PnP registration and weighted/rigid BA.
    void injectMarkerTracks() {
        if (s_.opt.markerSizeMm <= 0) return;
        std::map<int, std::vector<int>> seenBy;
        for (size_t i = 0; i < s_.images.size(); ++i) {
            for (const auto& kv : s_.images[i].markers) {
                seenBy[kv.first].push_back(int(i));
            }
        }
        int markerCount = 0;
        int obsCount = 0;
        for (const auto& kv : seenBy) {
            if (kv.second.size() < 2) continue;
            const int mid = kv.first;
            std::array<int, 4> trackIds;
            for (int c = 0; c < 4; ++c) {
                trackIds[c] = int(s_.tracks.size());
                Track tr;
                tr.markerId = mid;
                tr.markerCorner = c;
                s_.tracks.push_back(std::move(tr));
            }
            for (int imgIdx : kv.second) {
                Image& im = s_.images[imgIdx];
                const auto& corners = im.markers.at(mid);
                std::vector<cv::Point2f> px(corners.begin(), corners.end());
                std::vector<cv::Point2d> norm;
                undistortKeypoints(imageCamera(s_, im), px, norm);
                for (int c = 0; c < 4; ++c) {
                    const int kpIdx = int(im.pixels.size());
                    im.pixels.push_back(corners[c]);
                    im.kpCov640.emplace_back(0.f, 0.f, 0.f);
                    im.normalized.push_back(norm[c]);
                    im.colors.push_back(cv::Vec3b(240, 240, 240));
                    im.track.push_back(trackIds[c]);
                    s_.tracks[trackIds[c]].elements.push_back({imgIdx, kpIdx});
                    ++obsCount;
                }
            }
            ++markerCount;
        }
        if (markerCount > 0) {
            std::ostringstream ss;
            ss << "marker BA tracks injected: " << markerCount << " markers (" << obsCount << " corner obs)\n";
            log_ += ss.str();
        }
    }

    bool usedVio() const { return usedVio_; }

    int refineWithRigidMarkers(std::string& outLog, int iterations = 10) {
        if (s_.opt.markerSizeMm <= 0 || !hasCompleteMarkerPoints()) return 0;
        int rigidMarkers = 0;
        const double r = globalBA(false, iterations, /*rigidMarkers=*/true, &rigidMarkers);
        if (rigidMarkers > 0) {
            if (std::isfinite(r) && r > 0.0) rms_ = r;
            std::ostringstream ss;
            ss << "metric rigid-marker BA: anchors=" << rigidMarkers << " rms=" << r << "px\n";
            outLog += ss.str();
        }
        return rigidMarkers;
    }

    bool reconstruct() {
        // When poses were already globally bundle-adjusted by EasyScanner's offline HTP FP16
        // RaCo + ALIKED + LightGlue+ + Full-Scan Laser Depth (+ Cross-Sweep Laser P2Pl) solver,
        // seed directly from those metric 6-DoF poses with tight 8 mm priors so Pass-1 photos
        // and Pass-2 laser sweeps remain locked in one unified sub-millimetre metric frame!
        if (vioGlobalBaReady()) {
            if (reconstructFromVio(/*priorSigmaM=*/0.008)) {
                usedVio_ = true;
                return true;
            }
            // Reset cleanly before falling back to from-scratch incremental SfM.
            for (auto& im : s_.images) {
                im.registered = false;
                im.rs = false;
                im.omega = {0, 0, 0};
                im.velocity = {0, 0, 0};
            }
            s_.points.clear();
            for (auto& tr : s_.tracks) tr.point = -1;
            s_.cameras = s_.priors;
            for (auto& im : s_.images) {
                undistortKeypoints(imageCamera(s_, im), im.pixels, im.normalized);
            }
        }
        // Otherwise try loop-closed incremental visual SfM first so multi-pass orbits snap together
        // via PnP + global BA instead of baking raw VIO drift into double surfaces.
        const bool imageOk = reconstructImageSfm();
        const int vioCount = [&]() {
            int c = 0;
            for (const auto& im : s_.images) if (im.input.hasVio) ++c;
            return c;
        }();
        const int minReg = std::max(3, (std::max(vioCount, int(s_.images.size())) * 7) / 10);
        if (imageOk && registered() >= minReg) {
            usedVio_ = false;
            return true;
        }
        if (vioReady()) {
            // Snapshot partial visual SfM state before resetting for VIO-seeded BA, so a failed
            // VIO fallback never destroys a valid partial visual reconstruction (P1-11).
            struct ImageSnap {
                bool registered;
                cv::Matx33d R;
                cv::Vec3d t;
                bool rs;
                cv::Vec3d omega;
                cv::Vec3d velocity;
                std::vector<cv::Point2d> normalized;
            };
            std::vector<ImageSnap> savedImages;
            std::vector<CameraModel> savedCameras;
            std::vector<Point3D> savedPoints;
            std::vector<int> savedTrackPoints;
            std::vector<int> savedOrder;
            const double savedRms = rms_;
            if (imageOk) {
                savedImages.reserve(s_.images.size());
                for (const auto& im : s_.images) {
                    savedImages.push_back({im.registered, im.R, im.t, im.rs, im.omega, im.velocity, im.normalized});
                }
                savedCameras = s_.cameras;
                savedPoints = s_.points;
                savedTrackPoints.resize(s_.tracks.size());
                for (size_t k = 0; k < s_.tracks.size(); ++k) savedTrackPoints[k] = s_.tracks[k].point;
                savedOrder = order_;
            }

            // Reset partial visual SfM state before falling back to VIO-seeded BA.
            for (auto& im : s_.images) {
                im.registered = false;
                im.rs = false;
                im.omega = {0, 0, 0};
                im.velocity = {0, 0, 0};
            }
            s_.points.clear();
            for (auto& tr : s_.tracks) tr.point = -1;
            s_.cameras = s_.priors;
            for (auto& im : s_.images) {
                undistortKeypoints(imageCamera(s_, im), im.pixels, im.normalized);
            }
            if (reconstructFromVio()) {
                usedVio_ = true;
                return true;
            }
            // VIO fallback failed — restore partial visual SfM reconstruction if one succeeded.
            if (imageOk) {
                for (size_t i = 0; i < s_.images.size(); ++i) {
                    Image& im = s_.images[i];
                    im.registered = savedImages[i].registered;
                    im.R = savedImages[i].R;
                    im.t = savedImages[i].t;
                    im.rs = savedImages[i].rs;
                    im.omega = savedImages[i].omega;
                    im.velocity = savedImages[i].velocity;
                    im.normalized = std::move(savedImages[i].normalized);
                }
                s_.cameras = std::move(savedCameras);
                s_.points = std::move(savedPoints);
                for (size_t k = 0; k < s_.tracks.size(); ++k) s_.tracks[k].point = savedTrackPoints[k];
                order_ = std::move(savedOrder);
                rms_ = savedRms;
                usedVio_ = false;
                return registered() >= 2;
            }
            return false;
        }
        return imageOk;
    }

    bool reconstructImageSfm() {
        order_.clear();
        auto init = rankInitialPairs();
        bool started = false;
        for (size_t c = 0; c < init.size() && c < 6 && !started; ++c) started = tryInitialise(s_.pairs[init[c]]);
        if (!started) {
            log_ += "no initial pair with enough parallax\n";
            return false;
        }
        const int n = int(s_.images.size());
        std::vector<int> failures(n, 0);
        int lastGlobal = registered();
        // Images that fail early often register once more of the scene is triangulated, so
        // retry them after each re-triangulation round (as COLMAP does).
        for (int round = 0; round < 3; ++round) {
            const int before = registered();
            std::fill(failures.begin(), failures.end(), 0);
            while (true) {
                const int next = nextBestImage(failures);
                if (next < 0) break;
                if (!registerImage(next)) {
                    failures[next]++;
                    continue;
                }
                order_.push_back(next);
                for (int k : s_.images[next].track) if (k >= 0) triangulateTrack(s_, k);
                BAOptions local;
                for (int i = std::max(0, int(order_.size()) - 10); i < int(order_.size()); ++i)
                    local.variableImages.push_back(order_[i]);
                local.fixedGaugeImage = order_[0];
                local.maxIterations = 8;
                bundleAdjust(s_, local);
                filterPoints(false);
                const int reg = registered();
                if (reg >= lastGlobal * 1.25 + 2) {
                    // Intrinsics are refined during the incremental phase too: an initial focal
                    // error of a few percent is tens of pixels at the image edges.
                    globalBA(reg >= 8, 10);
                    lastGlobal = reg;
                }
                report("Registering cameras", 0.45f + 0.25f * reg / n);
            }
            for (size_t k = 0; k < s_.tracks.size(); ++k) triangulateTrack(s_, int(k));
            globalBA(registered() >= 8, 10);
            if (registered() == before || registered() == n) break;
        }
        // Rescue glossy/weakly-textured frames that fell just below visual-only AP3P thresholds
        // using a validated Sim(3) alignment of the SuperVINS trajectory.
        rescueUnregisteredFromVio();

        // Final refinement: retriangulate, then refine intrinsics jointly with everything else,
        // regularising weakly-tracked views with soft Huber-weighted VIO pose priors when validated.
        for (size_t k = 0; k < s_.tracks.size(); ++k) triangulateTrack(s_, int(k));
        std::vector<VioPosePrior> vioPriors;
        double vioSigPos = 0.03;
        auto refreshSim3VioPriors = [&]() -> const std::vector<VioPosePrior>* {
            vioPriors.clear();
            if (!vioHasSpatialMotion(s_)) return nullptr;
            VioSim3 sim3;
            if (!fitValidatedVioSim3(s_, sim3)) return nullptr;
            vioPriors = buildSim3VioPriors(sim3);
            vioSigPos = 0.03 * sim3.scale;
            return &vioPriors;
        };
        int activeVioPriors = 0;
        const auto* vp0 = refreshSim3VioPriors();
        globalBA(false, 10, false, nullptr, vp0, vioSigPos, &activeVioPriors);
        // Rolling shutter: model each row's capture time once the poses are good enough to
        // give the camera velocity; re-estimate it after the first refinement.
        estimateMotion();
        const auto* vp1 = refreshSim3VioPriors();
        rms_ = globalBA(true, 25, false, nullptr, vp1, vioSigPos, &activeVioPriors);
        filterPoints(true);
        estimateMotion();
        const auto* vp2 = refreshSim3VioPriors();
        rms_ = globalBA(true, 10, false, nullptr, vp2, vioSigPos, &activeVioPriors);
        filterPoints(true);
        if (activeVioPriors > 0) {
            std::ostringstream ss;
            ss << "VIO soft BA priors active: " << activeVioPriors << " cameras\n";
            log_ += ss.str();
        }
        return registered() >= 2;
    }

    /// True when most images carry a VIO camera pose; the SfM can then use those poses instead
    /// of bootstrapping the trajectory from scratch.
    bool vioReady() const {
        if (s_.images.size() < 3) return false;
        int withPose = 0;
        for (const auto& im : s_.images) if (im.input.hasVio) ++withPose;
        return withPose * 5 >= int(s_.images.size()) * 4;
    }

    bool vioGlobalBaReady() const {
        if (s_.images.size() < 3) return false;
        int withVerified = 0;
        for (const auto& im : s_.images) if (im.input.hasVio && im.input.vioGlobalBaVerified) ++withVerified;
        return withVerified * 5 >= int(s_.images.size()) * 4;
    }

    /// VIO poses are already in one metric world frame, so no incremental bootstrap is needed:
    /// seed every camera with its SuperVINS pose, triangulate the matched tracks, and run
    /// metric-scale-preserving bundle adjustment to reach sub-pixel accuracy for 3DGS.
    bool reconstructFromVio(double priorSigmaM = 0.03) {
        order_.clear();
        for (size_t i = 0; i < s_.images.size(); ++i) {
            Image& im = s_.images[i];
            im.registered = false;
            if (!im.input.hasVio) continue;
            const double* r = im.input.vioR;
            im.R = cv::Matx33d(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8]);
            im.t = cv::Vec3d(im.input.vioT[0], im.input.vioT[1], im.input.vioT[2]);
            im.registered = true;
            order_.push_back(int(i));
        }
        std::sort(order_.begin(), order_.end(), [&](int a, int b) {
            return s_.images[a].input.time < s_.images[b].input.time;
        });
        completeTracks();
        for (size_t k = 0; k < s_.tracks.size(); ++k) triangulateTrack(s_, int(k));
        filterPoints(true);
        int valid = 0;
        for (const auto& p : s_.points) valid += p.valid;
        if (valid < 100) {
            log_ += "VIO poses seeded too few points (";
            log_ += std::to_string(valid);
            log_ += "); falling back to image SfM\n";
            return false;
        }
        auto medianBaseline = [&]() -> double {
            std::vector<double> dists;
            for (size_t a = 0; a < order_.size(); ++a) {
                for (size_t b = a + 1; b < order_.size(); ++b) {
                    const double d = cv::norm(s_.images[order_[a]].centre() - s_.images[order_[b]].centre());
                    if (std::isfinite(d) && d > 1e-4) dists.push_back(d);
                }
            }
            if (dists.empty()) return 0.0;
            std::nth_element(dists.begin(), dists.begin() + dists.size() / 2, dists.end());
            return dists[dists.size() / 2];
        };
        const double vioBaseline = medianBaseline();

        // Snapshot raw SuperVINS poses & structure so BA can roll back if it ever degrades.
        std::vector<cv::Matx33d> rawR(s_.images.size());
        std::vector<cv::Vec3d> rawT(s_.images.size());
        for (size_t i = 0; i < s_.images.size(); ++i) { rawR[i] = s_.images[i].R; rawT[i] = s_.images[i].t; }
        const auto rawCams = s_.cameras;
        const auto rawPoints = s_.points;

        int rigidMarkers = 0;
        int activeVioPriors = 0;
        const auto directVioPriors = vioHasSpatialMotion(s_) ? buildDirectMetricVioPriors() : std::vector<VioPosePrior>{};
        const auto* vpPtr = directVioPriors.empty() ? nullptr : &directVioPriors;
        globalBA(false, 12, /*rigidMarkers=*/true, &rigidMarkers, vpPtr, priorSigmaM, &activeVioPriors);
        filterPoints(true);
        for (size_t k = 0; k < s_.tracks.size(); ++k) triangulateTrack(s_, int(k));
        estimateMotion();
        const double baRms = globalBA(registered() >= 8, 15, /*rigidMarkers=*/true, &rigidMarkers, vpPtr, priorSigmaM, &activeVioPriors);
        filterPoints(true);
        int validAfter = 0;
        for (const auto& p : s_.points) validAfter += p.valid;

        if (validAfter >= 100 && std::isfinite(baRms) && baRms > 0.0 && baRms < 6.0) {
            const double baBaseline = medianBaseline();
            double restoreScale = 1.0;
            // When rigid metric markers anchored BA, their known physical edge length already
            // locked true metric scale — do not overwrite it with drifted VIO baseline scale.
            if (rigidMarkers == 0 && vioBaseline > 1e-4 && baBaseline > 1e-4) {
                const double ratio = vioBaseline / baBaseline;
                if (ratio > 0.2 && ratio < 5.0) {
                    restoreScale = ratio;
                    for (auto& im : s_.images) if (im.registered) im.t *= restoreScale;
                    for (auto& p : s_.points) if (p.valid) p.X *= restoreScale;
                }
            }
            rms_ = baRms;
            std::ostringstream ss;
            ss << "SuperVINS poses seeded + BA refined: valid=" << validAfter
               << " (from " << valid << ") rms=" << baRms << "px scale_restore=" << restoreScale
               << " rigid_markers=" << rigidMarkers << " vio_priors=" << activeVioPriors << "\n";
            log_ += ss.str();
        } else {
            for (size_t i = 0; i < s_.images.size(); ++i) { s_.images[i].R = rawR[i]; s_.images[i].t = rawT[i]; }
            s_.cameras = rawCams;
            s_.points = rawPoints;
            rms_ = 0.0;
            log_ += "SuperVINS poses kept directly (BA skipped/reverted)\n";
        }
        return registered() >= 2;
    }

    // Per-image readout motion: angular rate from the gyroscope (or, without one, from the
    // neighbouring keyframes' rotations) and centre velocity from the neighbouring keyframes of
    // the same camera, by central differences over capture time.
    void estimateMotion() {
        if (!s_.opt.rollingShutter) return;
        std::vector<int> idx;
        for (size_t i = 0; i < s_.images.size(); ++i) {
            const Image& im = s_.images[i];
            if (im.registered && im.input.rollingShutterSkew > 0 && im.input.time > 0) idx.push_back(int(i));
        }
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return s_.images[a].input.time < s_.images[b].input.time; });
        int modelled = 0;
        for (int i : idx) {
            Image& im = s_.images[i];
            int prev = -1, next = -1;
            for (int j : idx) {
                const Image& o = s_.images[j];
                if (o.camera != im.camera || j == i) continue;
                const double dt = o.input.time - im.input.time;
                if (dt < -1e-3 && dt > -4.0 && (prev < 0 || o.input.time > s_.images[prev].input.time)) prev = j;
                if (dt > 1e-3 && dt < 4.0 && (next < 0 || o.input.time < s_.images[next].input.time)) next = j;
            }
            const int a = prev >= 0 ? prev : i, b = next >= 0 ? next : i;
            if (a == b) { im.rs = false; continue; }
            const Image& A = s_.images[a];
            const Image& B = s_.images[b];
            const double span = B.input.time - A.input.time;
            im.velocity = (B.centre() - A.centre()) * (1.0 / span);
            if (im.input.hasGyro) {
                im.omega = {im.input.gyroX, im.input.gyroY, im.input.gyroZ};
            } else {
                // R_b R_a^T = exp(-[w span]x) in camera coordinates.
                cv::Vec3d rv;
                cv::Rodrigues(cv::Mat(B.R * A.R.t()), rv);
                im.omega = -rv * (1.0 / span);
            }
            im.rs = true;
            ++modelled;
        }
        if (modelled) {
            std::ostringstream ss;
            ss << "rolling shutter modelled for " << modelled << " images\n";
            if (log_.find("rolling shutter") == std::string::npos) log_ += ss.str();
        }
    }

    int registered() const {
        int c = 0;
        for (const auto& im : s_.images) c += im.registered;
        return c;
    }

    double rms() const { return rms_; }
    const std::string& log() const { return log_; }

private:
    std::vector<int> rankInitialPairs() {
        std::vector<double> sharps;
        for (const auto& im : s_.images) {
            if (im.input.sharpness > 0.0 && std::isfinite(im.input.sharpness)) sharps.push_back(im.input.sharpness);
        }
        double medSharp = 0.0;
        if (!sharps.empty()) {
            std::nth_element(sharps.begin(), sharps.begin() + sharps.size() / 2, sharps.end());
            medSharp = sharps[sharps.size() / 2];
        }
        std::vector<int> idx(s_.pairs.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int x, int y) { return s_.pairs[x].inliers.size() > s_.pairs[y].inliers.size(); });
        if (idx.size() > 60) idx.resize(60);
        std::vector<std::pair<double, int>> scored;
        for (int k : idx) {
            const PairGeometry& p = s_.pairs[k];
            const double hRatio = double(p.homographyInliers) / std::max<size_t>(1, p.inliers.size());
            const double angle = medianAngle(p);
            // Prefer wide baselines (Beder & Steffen 2006) that a homography does not explain,
            // nudging selection toward sharper, lower-smear views when capture telemetry is available.
            const double qA = imageQualityWeight(s_.images[p.a].input, medSharp);
            const double qB = imageQualityWeight(s_.images[p.b].input, medSharp);
            const double qual = std::clamp(0.5 * (qA + qB), 0.70, 1.20);
            double score = double(p.inliers.size()) * (std::min(angle, 8.0) / 8.0) * qual;
            if (angle < 2.0 || hRatio > 0.85) score *= 0.05;
            scored.emplace_back(score, k);
        }
        std::sort(scored.rbegin(), scored.rend());
        std::vector<int> out;
        for (const auto& sc : scored) out.push_back(sc.second);
        return out;
    }

    double medianAngle(const PairGeometry& p) const {
        std::vector<double> ang;
        for (const auto& m : p.inliers) {
            const cv::Point2d& x1 = s_.images[p.a].normalized[m.first];
            const cv::Point2d& x2 = s_.images[p.b].normalized[m.second];
            const cv::Vec3d r1(x1.x, x1.y, 1.0), r2 = p.R.t() * cv::Vec3d(x2.x, x2.y, 1.0);
            // Angle between viewing rays; equals the triangulation angle up to the ray offset.
            const double c = r1.dot(r2) / (cv::norm(r1) * cv::norm(r2));
            ang.push_back(std::acos(std::max(-1.0, std::min(1.0, c))) * 180.0 / kPi);
        }
        if (ang.empty()) return 0;
        std::nth_element(ang.begin(), ang.begin() + ang.size() / 2, ang.end());
        return ang[ang.size() / 2];
    }

    bool tryInitialise(const PairGeometry& p) {
        for (auto& im : s_.images) { im.registered = false; }
        for (auto& tr : s_.tracks) tr.point = -1;
        s_.points.clear();
        order_.clear();
        Image& A = s_.images[p.a];
        Image& B = s_.images[p.b];
        A.R = cv::Matx33d::eye();
        A.t = {0, 0, 0};
        B.R = p.R;
        B.t = p.t * (1.0 / std::max(1e-12, cv::norm(p.t)));
        A.registered = B.registered = true;
        for (const auto& m : p.inliers) {
            const int k = A.track[m.first];
            if (k >= 0 && B.track[m.second] == k) triangulateTrack(s_, k);
        }
        BAOptions o;
        o.variableImages = {p.a, p.b};
        o.fixedGaugeImage = p.a;
        o.maxIterations = 20;
        bundleAdjust(s_, o);
        filterPoints(false);
        int valid = 0;
        for (const auto& pt : s_.points) valid += pt.valid;
        std::ostringstream ss;
        ss << "initial pair " << p.a << "-" << p.b << ": " << valid << " points\n";
        log_ += ss.str();
        if (valid < 40) {
            A.registered = B.registered = false;
            return false;
        }
        order_ = {p.a, p.b};
        return true;
    }

    int nextBestImage(const std::vector<int>& failures) const {
        int best = -1, bestCount = 0;
        for (size_t i = 0; i < s_.images.size(); ++i) {
            const Image& im = s_.images[i];
            if (im.registered || failures[i] >= 2) continue;
            int count = 0;
            for (int k : im.track)
                if (k >= 0 && s_.tracks[k].point >= 0 && s_.points[s_.tracks[k].point].valid) ++count;
            if (count > bestCount) { bestCount = count; best = int(i); }
        }
        return bestCount >= 20 ? best : -1;
    }

    bool registerImage(int i) {
        Image& im = s_.images[i];
        std::vector<poselib::Point3D> obj;
        std::vector<poselib::Point2D> img;
        std::vector<int> kp;
        for (int k = 0; k < int(im.track.size()); ++k) {
            const int t = im.track[k];
            if (t < 0 || s_.tracks[t].point < 0) continue;
            const Point3D& p = s_.points[s_.tracks[t].point];
            if (!p.valid) continue;
            obj.emplace_back(p.X[0], p.X[1], p.X[2]);
            img.emplace_back(im.normalized[k].x, im.normalized[k].y);
            kp.push_back(k);
        }
        if (obj.size() < 20) return false;
        const double f = imageCamera(s_, im).fx;
        const double thr = 3.0 / f;

        // PoseLib LambdaTwist P3P + MSAC LO-RANSAC + Cauchy non-linear LM refinement.
        poselib::RansacOptions ransacOpt;
        ransacOpt.max_iterations = 2000;
        ransacOpt.min_iterations = 100;
        ransacOpt.success_prob = 0.9999;
        ransacOpt.max_reproj_error = thr;
        ransacOpt.seed = 42;

        poselib::CameraPose pose;
        std::vector<char> inliers;
        const poselib::RansacStats stats = poselib::ransac_pnp(img, obj, ransacOpt, &pose, &inliers);
        if (stats.num_inliers < 20 || double(stats.num_inliers) < 0.2 * double(obj.size())) return false;

        std::vector<poselib::Point3D> o2;
        std::vector<poselib::Point2D> i2;
        o2.reserve(stats.num_inliers);
        i2.reserve(stats.num_inliers);
        for (size_t r = 0; r < inliers.size(); ++r) {
            if (inliers[r]) {
                o2.push_back(obj[r]);
                i2.push_back(img[r]);
            }
        }
        poselib::BundleOptions bundleOpt;
        bundleOpt.loss_type = poselib::BundleOptions::CAUCHY;
        bundleOpt.loss_scale = thr;
        poselib::bundle_adjust(i2, o2, &pose, bundleOpt);

        const Eigen::Matrix3d Re = pose.R();
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c) im.R(r, c) = Re(r, c);
        im.t = cv::Vec3d(pose.t(0), pose.t(1), pose.t(2));

        std::vector<int> good;
        for (size_t q = 0; q < kp.size(); ++q)
            if (reprojectionError(s_, s_.points[s_.tracks[im.track[kp[q]]].point], {i, kp[q]}) < s_.opt.maxReprojError)
                good.push_back(kp[q]);
        if (good.size() < 15) return false;
        for (int k : good) s_.points[s_.tracks[im.track[k]].point].obs.push_back({i, k});
        im.registered = true;
        return true;
    }

    // Track completion (as in COLMAP): once poses improve, observations rejected at
    // registration time may now fit; attach every registered observation of each track that
    // reprojects within the threshold.
    void completeTracks() {
        for (auto& p : s_.points) {
            if (!p.valid || p.track < 0) continue;
            std::set<int> have;
            for (const auto& o : p.obs) have.insert(o.image);
            for (const auto& e : s_.tracks[p.track].elements)
                if (s_.images[e.image].registered && !have.count(e.image) && reprojectionError(s_, p, e) < s_.opt.maxReprojError) {
                    p.obs.push_back(e);
                    have.insert(e.image);
                }
        }
    }

    bool hasCompleteMarkerPoints() const {
        if (s_.opt.markerSizeMm <= 0) return false;
        std::map<int, int> mask;
        for (const auto& p : s_.points) {
            if (p.valid && p.obs.size() >= 2 && p.markerId >= 0 && p.markerCorner >= 0 && p.markerCorner < 4) {
                mask[p.markerId] |= (1 << p.markerCorner);
                if (mask[p.markerId] == 0xF) return true;
            }
        }
        return false;
    }

    std::vector<VioPosePrior> buildDirectMetricVioPriors() const {
        std::vector<VioPosePrior> out(s_.images.size());
        for (size_t i = 0; i < s_.images.size(); ++i) {
            cv::Matx33d Rv;
            cv::Vec3d Cv, Dv;
            if (extractVioPose(s_.images[i].input, Rv, Cv, Dv)) {
                out[i].valid = true;
                out[i].R = Rv;
                out[i].C = Cv;
            }
        }
        return out;
    }

    std::vector<VioPosePrior> buildSim3VioPriors(const VioSim3& sim3) const {
        std::vector<VioPosePrior> out(s_.images.size());
        for (size_t i = 0; i < s_.images.size(); ++i) {
            cv::Matx33d Rv;
            cv::Vec3d Cv, Dv;
            if (extractVioPose(s_.images[i].input, Rv, Cv, Dv)) {
                out[i].valid = true;
                out[i].R = Rv * sim3.R.t();
                out[i].C = sim3.scale * (sim3.R * Cv) + sim3.t;
            }
        }
        return out;
    }

    int rescueUnregisteredFromVio() {
        if (registered() >= int(s_.images.size()) || !vioHasSpatialMotion(s_)) return 0;
        VioSim3 sim3;
        if (!fitValidatedVioSim3(s_, sim3)) return 0;

        const double seedGatePx = std::max(25.0, 5.0 * s_.opt.maxReprojError);
        const double maxJumpPos = std::max(0.15 * sim3.scale, 0.25 * sim3.orbitRadius);
        int rescued = 0;

        for (size_t i = 0; i < s_.images.size(); ++i) {
            Image& im = s_.images[i];
            if (im.registered) continue;
            cv::Matx33d Rv;
            cv::Vec3d Cv, Dv;
            if (!extractVioPose(im.input, Rv, Cv, Dv)) continue;

            const cv::Matx33d rSeed = Rv * sim3.R.t();
            const cv::Vec3d cSeed = sim3.scale * (sim3.R * Cv) + sim3.t;
            const cv::Vec3d tSeed = -(rSeed * cSeed);
            im.R = rSeed;
            im.t = tSeed;

            std::vector<cv::Point3d> obj;
            std::vector<cv::Point2d> img;
            std::vector<int> kp;
            for (int k = 0; k < int(im.track.size()); ++k) {
                const int tr = im.track[k];
                if (tr < 0 || s_.tracks[tr].point < 0) continue;
                const Point3D& p = s_.points[s_.tracks[tr].point];
                if (!p.valid) continue;
                if (reprojectionError(s_, p, {int(i), k}) < seedGatePx) {
                    obj.emplace_back(p.X[0], p.X[1], p.X[2]);
                    img.push_back(im.normalized[k]);
                    kp.push_back(k);
                }
            }
            if (int(obj.size()) < 6) continue;

            // VIO-initialized PoseLib Cauchy LM PnP refinement (robust to outliers, anchored to VIO seed).
            std::vector<poselib::Point3D> pObj;
            std::vector<poselib::Point2D> pImg;
            pObj.reserve(obj.size());
            pImg.reserve(img.size());
            for (size_t q = 0; q < obj.size(); ++q) {
                pObj.emplace_back(obj[q].x, obj[q].y, obj[q].z);
                pImg.emplace_back(img[q].x, img[q].y);
            }
            Eigen::Matrix3d rSeedE;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) rSeedE(r, c) = rSeed(r, c);
            poselib::CameraPose pose(rSeedE, Eigen::Vector3d(tSeed[0], tSeed[1], tSeed[2]));
            poselib::BundleOptions bundleOpt;
            bundleOpt.loss_type = poselib::BundleOptions::CAUCHY;
            bundleOpt.loss_scale = std::max(3.0, s_.opt.maxReprojError) / imageCamera(s_, im).fx;
            poselib::bundle_adjust(pImg, pObj, &pose, bundleOpt);
            const Eigen::Matrix3d rRefE = pose.R();
            cv::Matx33d rRef;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c) rRef(r, c) = rRefE(r, c);
            const cv::Vec3d tRef(pose.t(0), pose.t(1), pose.t(2));
            const cv::Vec3d cRef = -(rRef.t() * tRef);
            if (std::isfinite(cRef[0]) && std::isfinite(cRef[1]) && std::isfinite(cRef[2]) &&
                cv::norm(cRef - cSeed) <= maxJumpPos && rotationDiffDeg(rRef, rSeed) <= 20.0) {
                im.R = rRef;
                im.t = tRef;
            }

            std::vector<int> good;
            for (size_t q = 0; q < kp.size(); ++q) {
                const Point3D& p = s_.points[s_.tracks[im.track[kp[q]]].point];
                if (reprojectionError(s_, p, {int(i), kp[q]}) < s_.opt.maxReprojError) {
                    good.push_back(kp[q]);
                }
            }
            if (int(good.size()) < 6) continue;

            for (int k : good) {
                auto& obs = s_.points[s_.tracks[im.track[k]].point].obs;
                bool exists = false;
                for (const auto& ob : obs) if (ob.image == int(i)) { exists = true; break; }
                if (!exists) obs.push_back({int(i), k});
            }
            im.registered = true;
            order_.push_back(int(i));
            for (int tr : im.track) if (tr >= 0) triangulateTrack(s_, tr);
            ++rescued;
        }
        if (rescued > 0) {
            std::ostringstream ss;
            ss << "VIO rescued " << rescued << " weak/glossy cameras (sim3 inliers=" << sim3.inliers
               << ", medErr=" << sim3.medianErr << ")\n";
            log_ += ss.str();
        }
        return rescued;
    }

    double globalBA(bool intrinsics, int iterations, bool rigidMarkers = false, int* outRigidMarkers = nullptr,
                    const std::vector<VioPosePrior>* vioPriors = nullptr, double vioSigmaPos = 0.03,
                    int* outVioPriorsActive = nullptr) {
        completeTracks();
        BAOptions o;
        for (size_t i = 0; i < s_.images.size(); ++i)
            if (s_.images[i].registered) o.variableImages.push_back(int(i));
        o.fixedGaugeImage = order_.empty() ? -1 : order_[0];
        const bool useRigidMarkers = rigidMarkers && hasCompleteMarkerPoints();
        o.rigidMarkerAnchors = useRigidMarkers;
        o.outRigidMarkers = outRigidMarkers;
        if (vioPriors && !vioPriors->empty() && vioSigmaPos > 1e-6 && std::isfinite(vioSigmaPos)) {
            o.vioPriors = *vioPriors;
            o.vioPriorSigmaPos = vioSigmaPos;
            o.vioPriorSigmaRotRad = 3.0 * kPi / 180.0;
            o.vioPriorHuberSigma = 2.0;
            o.outVioPriorsActive = outVioPriorsActive;
        } else if (outVioPriorsActive) {
            *outVioPriorsActive = 0;
        }
        // The seventh gauge freedom (scale): hold the largest translation component of the
        // second initial image when metric markers are not locking global scale inside BA.
        if (!useRigidMarkers && order_.size() > 1 && s_.images[order_[1]].registered) {
            const cv::Vec3d& t = s_.images[order_[1]].t;
            int axis = 0;
            for (int k = 1; k < 3; ++k) if (std::abs(t[k]) > std::abs(t[axis])) axis = k;
            o.scaleGaugeImage = order_[1];
            o.scaleGaugeAxis = axis;
        }
        o.refineIntrinsics = intrinsics;
        o.maxIterations = iterations;
        const double r = bundleAdjust(s_, o);
        if (intrinsics) {
            // PnP and triangulation work on undistorted coordinates: refresh them for the new
            // intrinsics, or later registrations would use the initial calibration.
            cv::parallel_for_(cv::Range(0, int(s_.images.size())), [&](const cv::Range& rg) {
                for (int i = rg.start; i < rg.end; ++i)
                    undistortKeypoints(imageCamera(s_, s_.images[i]), s_.images[i].pixels, s_.images[i].normalized);
            });
        }
        filterPoints(false);
        return r;
    }

    void filterPoints(bool checkAngle) {
        for (auto& p : s_.points) {
            if (!p.valid) continue;
            const double maxErr = p.markerId >= 0
                ? (checkAngle ? std::max(s_.opt.maxReprojError * 1.5, 6.0) : std::max(s_.opt.maxReprojError * 3.0, 15.0))
                : s_.opt.maxReprojError;
            std::vector<Observation> kept;
            for (const auto& ob : p.obs)
                if (s_.images[ob.image].registered && reprojectionError(s_, p, ob) < maxErr)
                    kept.push_back(ob);
            p.obs.swap(kept);
            bool ok = p.obs.size() >= 2;
            if (ok && checkAngle) {
                double maxAngle = 0;
                for (size_t a = 0; a < p.obs.size() && maxAngle < s_.opt.minTriAngleDeg; ++a)
                    for (size_t b = a + 1; b < p.obs.size(); ++b)
                        maxAngle = std::max(maxAngle, triangulationAngleDeg(p.X, s_.images[p.obs[a].image].centre(),
                                                                            s_.images[p.obs[b].image].centre()));
                ok = maxAngle >= s_.opt.minTriAngleDeg;
            }
            if (!ok) {
                p.valid = false;
                if (p.track >= 0) s_.tracks[p.track].point = -1;
            }
        }
    }

    State& s_;
    const ProgressFn& progress_;
    std::vector<int> order_;
    std::string log_;
    double rms_ = 0;
};

// Metric scale from the rig. The rear cameras are rigidly mounted, so the baseline between
// two of them, expressed in the first camera's frame, is the same vector in every simultaneous
// capture. Averaging that vector (component-wise median) before taking its length avoids the
// upward bias of averaging noisy lengths. Scale = known lens distance / reconstructed distance.
double estimateMetricScale(const State& s, std::string& log) {
    std::unordered_map<int, std::vector<int>> groups;
    for (size_t i = 0; i < s.images.size(); ++i)
        if (s.images[i].registered && s.images[i].input.rigGroup >= 0) groups[s.images[i].input.rigGroup].push_back(int(i));
    std::map<std::pair<int, int>, std::vector<cv::Vec3d>> perPair;  // camera pair -> baselines
    for (const auto& g : groups) {
        const auto& v = g.second;
        for (size_t a = 0; a < v.size(); ++a)
            for (size_t b = 0; b < v.size(); ++b) {
                const Image& A = s.images[v[a]];
                const Image& B = s.images[v[b]];
                if (A.camera >= B.camera) continue;
                perPair[{A.camera, B.camera}].push_back(A.R * (B.centre() - A.centre()));
            }
    }
    double best = 0;
    size_t bestCount = 0;
    for (auto& kv : perPair) {
        const CameraModel& ca = s.cameras[kv.first.first];
        const CameraModel& cb = s.cameras[kv.first.second];
        if (!ca.hasLensPosition || !cb.hasLensPosition || kv.second.size() < 3 || kv.second.size() <= bestCount) continue;
        const double known = cv::norm(cv::Vec3d(ca.lensX - cb.lensX, ca.lensY - cb.lensY, ca.lensZ - cb.lensZ));
        if (known < 0.003) continue;
        cv::Vec3d m;
        for (int c = 0; c < 3; ++c) {
            std::vector<double> comp;
            for (const auto& b : kv.second) comp.push_back(b[c]);
            std::nth_element(comp.begin(), comp.begin() + comp.size() / 2, comp.end());
            m[c] = comp[comp.size() / 2];
        }
        if (cv::norm(m) < 1e-12) continue;
        if (std::getenv("PARALLAX_DEBUG")) {
            std::vector<double> len;
            for (const auto& b : kv.second) len.push_back(cv::norm(b));
            std::sort(len.begin(), len.end());
            std::fprintf(stderr, "rig %d-%d n=%zu median vec (%.5f %.5f %.5f) |m|=%.5f len p10=%.5f p50=%.5f p90=%.5f\n",
                         kv.first.first, kv.first.second, kv.second.size(), m[0], m[1], m[2], cv::norm(m),
                         len[len.size() / 10], len[len.size() / 2], len[len.size() * 9 / 10]);
        }
        best = known / cv::norm(m);
        bestCount = kv.second.size();
    }
    std::ostringstream ss;
    ss << "rig captures used for scale: " << bestCount << "\n";
    log += ss.str();
    return best;
}

// Applies X' = scale * G * (X - c) to points and cameras.
void transformModel(State& s, const cv::Matx33d& G, const cv::Vec3d& c, double scale) {
    for (auto& p : s.points) p.X = scale * (G * (p.X - c));
    for (auto& im : s.images) {
        if (!im.registered) continue;
        const cv::Matx33d R = im.R;
        im.t = scale * (R * c + im.t);
        im.R = R * G.t();
        im.velocity = scale * (G * im.velocity);  // the angular rate is in camera axes: unchanged
    }
}

cv::Matx33d rotationBetween(cv::Vec3d a, cv::Vec3d b) {
    a = cv::normalize(a);
    b = cv::normalize(b);
    cv::Vec3d axis = a.cross(b);
    const double sn = cv::norm(axis), cs = a.dot(b);
    if (sn < 1e-9) {
        if (cs > 0) return cv::Matx33d::eye();
        return {1, 0, 0, 0, -1, 0, 0, 0, -1};  // 180 degrees about x
    }
    axis *= std::atan2(sn, cs) / sn;
    cv::Matx33d R;
    cv::Rodrigues(axis, R);
    return R;
}

void colourSparsePoints(State& s) {
    for (auto& p : s.points) {
        if (!p.valid || p.obs.empty()) continue;
        cv::Vec3d sum(0, 0, 0);
        for (const auto& o : p.obs) {
            const cv::Vec3b& c = s.images[o.image].colors[o.keypoint];
            sum += cv::Vec3d(c[0], c[1], c[2]);
        }
        sum *= 1.0 / double(p.obs.size());
        p.color = cv::Vec3b(cv::saturate_cast<uchar>(sum[0]), cv::saturate_cast<uchar>(sum[1]), cv::saturate_cast<uchar>(sum[2]));
    }
}

// Metric scale from printed ArUco markers of known edge length: triangulate each marker
// corner from every registered view that saw it (DLT on undistorted coordinates), then
// compare the median reconstructed edge with the true edge.
double estimateMarkerScale(const State& s, std::string& log) {
    if (s.opt.markerSizeMm <= 0) return 0;
    std::map<int, std::vector<int>> seenBy;  // marker id -> images
    for (size_t i = 0; i < s.images.size(); ++i)
        if (s.images[i].registered)
            for (const auto& m : s.images[i].markers) seenBy[m.first].push_back(int(i));
    std::vector<double> edges;
    int used = 0;
    for (const auto& kv : seenBy) {
        if (kv.second.size() < 3) continue;
        std::array<cv::Vec3d, 4> X;
        bool ok = true;
        for (int c = 0; c < 4 && ok; ++c) {
            cv::Mat A(int(kv.second.size()) * 2, 4, CV_64F);
            int row = 0;
            double maxAngle = 0;
            for (int i : kv.second) {
                const Image& im = s.images[i];
                std::vector<cv::Point2d> n;
                undistortKeypoints(imageCamera(s, im), {im.markers.at(kv.first)[c]}, n);
                for (int k = 0; k < 4; ++k) {
                    const double p0 = k < 3 ? im.R(0, k) : im.t[0], p1 = k < 3 ? im.R(1, k) : im.t[1],
                                 p2 = k < 3 ? im.R(2, k) : im.t[2];
                    A.at<double>(row, k) = n[0].x * p2 - p0;
                    A.at<double>(row + 1, k) = n[0].y * p2 - p1;
                }
                row += 2;
            }
            cv::Mat w, u, vt;
            cv::SVD::compute(A, w, u, vt, cv::SVD::MODIFY_A);
            const double h = vt.at<double>(3, 3);
            if (std::abs(h) < 1e-12) { ok = false; break; }
            X[c] = {vt.at<double>(3, 0) / h, vt.at<double>(3, 1) / h, vt.at<double>(3, 2) / h};
            for (size_t a = 0; a < kv.second.size(); ++a)
                for (size_t b = a + 1; b < kv.second.size(); ++b)
                    maxAngle = std::max(maxAngle, triangulationAngleDeg(X[c], s.images[kv.second[a]].centre(),
                                                                        s.images[kv.second[b]].centre()));
            if (maxAngle < 3.0) ok = false;
        }
        if (!ok) continue;
        for (int c = 0; c < 4; ++c) edges.push_back(cv::norm(X[c] - X[(c + 1) % 4]));
        ++used;
    }
    std::ostringstream ss;
    ss << "markers used for scale: " << used << "\n";
    log += ss.str();
    if (edges.empty()) return 0;
    std::nth_element(edges.begin(), edges.begin() + edges.size() / 2, edges.end());
    return s.opt.markerSizeMm * 1e-3 / edges[edges.size() / 2];
}

// Metric scale from local short-window SuperVINS camera displacements (1..4 keyframes apart),
// which carry accurate metric scale while avoiding long-term VIO drift.
double estimateVioScale(const State& s, std::string& log) {
    std::vector<int> idx;
    for (size_t i = 0; i < s.images.size(); ++i) {
        if (s.images[i].registered && s.images[i].input.hasVio) idx.push_back(int(i));
    }
    if (idx.size() < 3) return 0;
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
        return s.images[a].input.time < s.images[b].input.time;
    });
    auto vioCentre = [&](int i) -> cv::Vec3d {
        const auto& in = s.images[i].input;
        const cv::Matx33d R(in.vioR[0], in.vioR[1], in.vioR[2],
                            in.vioR[3], in.vioR[4], in.vioR[5],
                            in.vioR[6], in.vioR[7], in.vioR[8]);
        const cv::Vec3d t(in.vioT[0], in.vioT[1], in.vioT[2]);
        return -(R.t() * t);
    };
    std::vector<double> ratios;
    for (size_t a = 0; a < idx.size(); ++a) {
        const cv::Vec3d caSfm = s.images[idx[a]].centre();
        const cv::Vec3d caVio = vioCentre(idx[a]);
        const size_t bEnd = std::min(idx.size(), a + 5);
        for (size_t b = a + 1; b < bEnd; ++b) {
            const double dSfm = cv::norm(s.images[idx[b]].centre() - caSfm);
            const double dVio = cv::norm(vioCentre(idx[b]) - caVio);
            if (dVio >= 0.015 && dVio <= 2.0 && dSfm > 1e-6) {
                const double r = dVio / dSfm;
                if (std::isfinite(r) && r > 1e-4 && r < 1e4) ratios.push_back(r);
            }
        }
    }
    if (ratios.size() < 3) return 0;
    std::nth_element(ratios.begin(), ratios.begin() + ratios.size() / 2, ratios.end());
    const double med = ratios[ratios.size() / 2];
    std::ostringstream ss;
    ss << "SuperVINS local scale applied: " << med << " (" << ratios.size() << " local pairs)\n";
    log += ss.str();
    return med;
}

}  // namespace

Result Reconstructor::run(const std::string& outputDir, const std::string& imageRoot, const ProgressFn& progress) {
    Result res;
    State s;
    s.opt = opt_;
    s.neural = neural_;
    s.cameras = cameras_;
    s.priors = cameras_;
    std::unordered_map<int, int> camIndex;
    for (size_t c = 0; c < s.cameras.size(); ++c) camIndex[s.cameras[c].id] = int(c);
    for (const auto& in : images_) {
        auto it = camIndex.find(in.cameraId);
        if (it == camIndex.end()) { res.message = "image refers to an unknown camera"; return res; }
        Image im;
        im.input = in;
        im.camera = it->second;
        s.images.push_back(std::move(im));
    }
    res.imagesTotal = int(s.images.size());
    if (s.images.size() < 3) { res.message = "need at least three images"; return res; }

    Pipeline pipe(s, progress);
    std::string log;
    try {
        if (!pipe.extract()) { res.message = "could not read every image"; return res; }
        pipe.matchAll();
        pipe.buildTracks();
        pipe.report("Registering cameras", 0.45f);
        if (!pipe.reconstruct()) {
            res.message = "reconstruction failed: " + pipe.log();
            return res;
        }
        log = pipe.log();
        res.poseSource = pipe.usedVio() ? "vio" : "image-sfm";

        // Frame: metric scale, gravity-up (+Z), origin at the median of the sparse points.
        // A printed marker of known size is a direct measurement; the rig baseline comes from
        // factory metadata. Prefer the marker when both exist.
        const double rigScale = estimateMetricScale(s, log);
        const double markerScale = estimateMarkerScale(s, log);
        const double vioScale = (!pipe.usedVio() && markerScale <= 0 && rigScale <= 0)
            ? estimateVioScale(s, log)
            : 0.0;
        double scale = markerScale > 0 ? markerScale : (rigScale > 0 ? rigScale : vioScale);
        res.scaleSource = markerScale > 0 ? "marker"
            : (rigScale > 0 ? "rig" : (vioScale > 0 ? "vio" : "none"));
        if (markerScale > 0 && rigScale > 0) {
            std::ostringstream ss;
            ss << "rig scale differs from marker scale by " << 100.0 * (rigScale / markerScale - 1.0) << " %\n";
            log += ss.str();
        }
        const bool vioMetric = pipe.usedVio();
        res.metresPerUnit = scale;
        if (vioMetric && res.metresPerUnit <= 0) res.metresPerUnit = 1.0;
        if (scale <= 0) {
            // VIO poses are already metric; only an image-only reconstruction has
            // unknown scale and needs the median camera-to-centre normalisation.
            scale = 1.0;
        }
        // For pure image-SfM with printed markers, lift the model to metric metres first and run
        // a metric rigid-marker-anchored BA pass so every 4-corner marker locks pose & scale.
        if (!vioMetric && markerScale > 0) {
            transformModel(s, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), markerScale);
            pipe.refineWithRigidMarkers(log, 10);
            scale = 1.0;
        }
        cv::Vec3d up(0, 0, 0);
        int ups = 0;
        for (const auto& im : s.images) {
            if (!im.registered) continue;
            // Prefer SuperVINS IMU gravity-up (`vioR * (0,0,1)`) when present, since VIO world +Z
            // is true vertical whereas placeholder `up=[0,1,0]` ignores phone orientation.
            cv::Vec3d u = im.input.hasVio
                ? cv::Vec3d(im.input.vioR[2], im.input.vioR[5], im.input.vioR[8])
                : cv::Vec3d(im.input.upX, im.input.upY, im.input.upZ);
            if (cv::norm(u) < 1e-6) continue;
            up += im.R.t() * cv::normalize(u);
            ++ups;
        }
        cv::Matx33d G = cv::Matx33d::eye();
        if (ups >= 3 && cv::norm(up) > 1e-6) {
            G = rotationBetween(up, {0, 0, 1});
            res.gravityAligned = true;
        } else {
            // No gravity: make the mean camera "up" (-y) the world +Z.
            cv::Vec3d m(0, 0, 0);
            for (const auto& im : s.images) if (im.registered) m += im.R.t() * cv::Vec3d(0, -1, 0);
            G = rotationBetween(m, {0, 0, 1});
        }
        std::vector<double> xs, ys, zs;
        for (const auto& p : s.points)
            if (p.valid) { xs.push_back(p.X[0]); ys.push_back(p.X[1]); zs.push_back(p.X[2]); }
        auto median = [](std::vector<double>& v) {
            if (v.empty()) return 0.0;
            std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
            return v[v.size() / 2];
        };
        const cv::Vec3d centre(median(xs), median(ys), median(zs));
        if (!vioMetric && res.metresPerUnit <= 0) {
            std::vector<double> d;
            for (const auto& im : s.images) if (im.registered) d.push_back(cv::norm(im.centre() - centre));
            const double md = median(d);
            if (md > 1e-12) scale = 1.0 / md;
        }
        transformModel(s, G, centre, scale);

        colourSparsePoints(s);
        std::vector<DensePoint> sparse;
        for (const auto& p : s.points)
            if (p.valid) sparse.push_back({cv::Vec3f(p.X), cv::Vec3f(0, 0, 0), p.color});
        res.sparsePoints = int(sparse.size());
        writePly(outputDir + "/sparse.ply", sparse);
        writeColmap(s, outputDir + "/sparse/0", imageRoot);
        pipe.report("Dense matching", 0.72f);

        if (opt_.dense) {
            auto dense = denseReconstruct(s, progress, 0.72f, 0.98f, outputDir);
            res.densePoints = int(dense.size());
            writePly(outputDir + "/dense.ply", dense);
        }
    } catch (const Cancelled&) {
        res.message = "cancelled";
        return res;
    } catch (const cv::Exception& e) {
        res.message = std::string("OpenCV error: ") + e.what();
        return res;
    }

    res.imagesRegistered = pipe.registered();
    res.meanReprojError = pipe.rms();
    for (size_t i = 0; i < s.images.size(); ++i)
        if (s.images[i].registered) {
            const cv::Vec3d c = s.images[i].centre();
            res.cameraCentres.insert(res.cameraCentres.end(), {float(c[0]), float(c[1]), float(c[2])});
            res.cameraImages.push_back(int(i));
        }
    res.ok = true;
    res.message = log;
    writeText(outputDir + "/report.json", resultToJson(res));
    if (progress) progress("Done", 1.0f);
    return res;
}

static std::string jsonEscape(const std::string& in) {
    std::string out;
    for (char c : in) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (c == '\n') out += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) out += ' ';
        else out += c;
    }
    return out;
}

std::string resultToJson(const Result& r) {
    std::ostringstream ss;
    ss.precision(9);
    ss << "{\"ok\":" << (r.ok ? "true" : "false") << ",\"message\":\"" << jsonEscape(r.message) << "\""
       << ",\"imagesTotal\":" << r.imagesTotal << ",\"imagesRegistered\":" << r.imagesRegistered
       << ",\"sparsePoints\":" << r.sparsePoints << ",\"densePoints\":" << r.densePoints
       << ",\"meanReprojError\":" << r.meanReprojError << ",\"metresPerUnit\":" << r.metresPerUnit
       << ",\"scaleSource\":\"" << r.scaleSource << "\""
       << ",\"poseSource\":\"" << r.poseSource << "\""
       << ",\"gravityAligned\":" << (r.gravityAligned ? "true" : "false") << ",\"cameraCentres\":[";
    for (size_t i = 0; i < r.cameraCentres.size(); ++i) ss << (i ? "," : "") << r.cameraCentres[i];
    ss << "]}";
    return ss.str();
}

}  // namespace parallax
