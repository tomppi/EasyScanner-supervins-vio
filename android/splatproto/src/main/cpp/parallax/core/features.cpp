// Parallax: SIFT feature extraction (RootSIFT) and mutual ratio-test matching.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#if __has_include(<opencv2/objdetect/aruco_detector.hpp>)
#include <opencv2/objdetect/aruco_detector.hpp>
#define PARALLAX_HAVE_ARUCO 1
#endif

#include <algorithm>

#include "internal.hpp"

namespace parallax {

bool extractFeatures(State& s, int imageIndex, bool runSift,
                     cv::Mat* outGray640, cv::Mat* outGrayFull, cv::Mat* outBgrFull) {
    Image& im = s.images[imageIndex];
    im.pixels.clear();
    im.kpCov640.clear();
    im.colors.clear();
    im.track.clear();
    im.xfeatKp640.clear();
    im.xfeatDesc64.clear();
    im.siftCount = 0;
    im.usedRaCo = false;
    im.index.reset();
    im.descriptors.release();

    // One read: colour for the sparse points, grey for detection.
    const cv::Mat bgr = cv::imread(im.input.path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
    if (bgr.empty()) return false;
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    im.fullWidth = gray.cols;
    im.fullHeight = gray.rows;
#ifdef PARALLAX_HAVE_ARUCO
    if (s.opt.markerSizeMm > 0) {
        // Printed scale/anchor markers, sub-pixel corners (Garrido-Jurado et al. 2014).
        // Tuned minMarkerPerimeterRate so small 12 mm stickers still detect reliably in HD stills.
        cv::aruco::DetectorParameters params;
        params.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
        params.cornerRefinementWinSize = 5;
        params.cornerRefinementMaxIterations = 50;
        params.cornerRefinementMinAccuracy = 0.01;
        params.minMarkerPerimeterRate = 0.012;
        cv::aruco::ArucoDetector detector(cv::aruco::getPredefinedDictionary(cv::aruco::DICT_4X4_50), params);
        std::vector<int> ids;
        std::vector<std::vector<cv::Point2f>> corners;
        detector.detectMarkers(gray, corners, ids);
        std::map<int, int> idCounts;
        for (int id : ids) idCounts[id]++;
        for (size_t k = 0; k < ids.size(); ++k) {
            if (idCounts[ids[k]] == 1 && corners[k].size() == 4) {
                im.markers[ids[k]] = {corners[k][0], corners[k][1], corners[k][2], corners[k][3]};
            }
        }
    }
#endif

    if (runSift) {
        const double scale = std::min(1.0, s.opt.featureMaxSide / double(std::max(gray.cols, gray.rows)));
        cv::Mat work;
        if (scale < 1.0) cv::resize(gray, work, cv::Size(), scale, scale, cv::INTER_AREA);
        else work = gray;

        // Lowe's SIFT, the de-facto standard detector/descriptor for SfM (patent expired 2020).
        auto sift = cv::SIFT::create(s.opt.maxFeatures, 3, 0.02, 10.0, 1.6);
        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        sift->detectAndCompute(work, cv::noArray(), kps, desc);

        // RootSIFT (Arandjelovic & Zisserman 2012): L1-normalise, then square root.
        for (int r = 0; r < desc.rows; ++r) {
            float* d = desc.ptr<float>(r);
            double l1 = 0;
            for (int c = 0; c < desc.cols; ++c) l1 += d[c];
            const float inv = l1 > 0 ? float(1.0 / l1) : 0.f;
            for (int c = 0; c < desc.cols; ++c) d[c] = std::sqrt(d[c] * inv);
        }

        im.pixels.resize(kps.size());
        const float inv = float(1.0 / scale);
        for (size_t i = 0; i < kps.size(); ++i) {
            // Keypoint centres follow OpenCV's pixel-centre convention, so a plain rescale suffices
            // up to a sub-pixel shift: (x + 0.5) / s - 0.5.
            im.pixels[i] = {(kps[i].pt.x + 0.5f) * inv - 0.5f, (kps[i].pt.y + 0.5f) * inv - 0.5f};
        }
        im.colors.resize(im.pixels.size());
        for (size_t i = 0; i < im.pixels.size(); ++i) {
            const int x = std::clamp(int(im.pixels[i].x + 0.5f), 0, bgr.cols - 1);
            const int y = std::clamp(int(im.pixels[i].y + 0.5f), 0, bgr.rows - 1);
            const cv::Vec3b c = bgr.at<cv::Vec3b>(y, x);
            im.colors[i] = {c[2], c[1], c[0]};
        }
        im.descriptors = desc;
        im.siftCount = int(im.pixels.size());
        im.kpCov640.assign(im.pixels.size(), cv::Vec3f(0.f, 0.f, 0.f));
        // Randomised kd-trees (Muja & Lowe), built once per image and shared by all its pairs.
        if (desc.rows >= 8) im.index = std::make_shared<cv::flann::Index>(im.descriptors, cv::flann::KDTreeIndexParams(4));
        im.track.assign(kps.size(), -1);
    }

    if (outGray640) {
        cv::resize(gray, *outGray640, cv::Size(640, 480), 0.0, 0.0, cv::INTER_AREA);
        if (!outGray640->isContinuous()) *outGray640 = outGray640->clone();
    }
    if (outGrayFull) *outGrayFull = gray;
    if (outBgrFull) *outBgrFull = bgr;

    if (!outGray640) {
        undistortKeypoints(imageCamera(s, im), im.pixels, im.normalized);
    }
    return true;
}

int appendNeuralFeatures(State& s, int imageIndex, const cv::Mat& gray640, const cv::Mat& grayFull, const cv::Mat& bgrFull) {
    Image& im = s.images[imageIndex];
    int added = 0;
    if ((s.neural.extractRaCo || s.neural.extractXFeat) && gray640.cols == 640 && gray640.rows == 480 &&
        gray640.type() == CV_8UC1 && gray640.isContinuous() && !grayFull.empty() && !bgrFull.empty()) {
        std::vector<float> kp640;
        std::vector<float> desc64;
        std::vector<float> cov3;
        int n = 0;
        bool fromRaCo = false;
        if (s.neural.extractRaCo) {
            cv::Mat bgr640, rgb640;
            if (bgrFull.cols == 640 && bgrFull.rows == 480) {
                bgr640 = bgrFull;
            } else {
                cv::resize(bgrFull, bgr640, cv::Size(640, 480), 0.0, 0.0, cv::INTER_AREA);
            }
            cv::cvtColor(bgr640, rgb640, cv::COLOR_BGR2RGB);
            if (!rgb640.isContinuous()) rgb640 = rgb640.clone();
            n = s.neural.extractRaCo(rgb640.ptr<uint8_t>(0), gray640.ptr<uint8_t>(0), kp640, desc64, cov3);
            if (n > 0) fromRaCo = true;
        }
        if (n <= 0 && s.neural.extractXFeat) {
            kp640.clear();
            desc64.clear();
            cov3.clear();
            n = s.neural.extractXFeat(gray640.ptr<uint8_t>(0), kp640, desc64);
        }
        if (n > 0 && int(kp640.size()) >= n * 2 && int(desc64.size()) >= n * 64) {
            im.usedRaCo = fromRaCo;
            const bool hasCov = fromRaCo && int(cov3.size()) >= n * 3;
            const float sx = float(grayFull.cols) / 640.0f;
            const float sy = float(grayFull.rows) / 480.0f;
            const bool runSubPix = !fromRaCo || (sx > 1.25f || sy > 1.25f);
            const float maxMovePx = fromRaCo
                ? std::min(3.0f, std::max(1.5f, 1.15f * std::max(sx, sy)))
                : std::max(2.5f, 1.25f * std::max(sx, sy));
            std::vector<cv::Point2f> initial(n);
            std::vector<cv::Point2f> refined(n);
            for (int k = 0; k < n; ++k) {
                const float xFull = std::clamp((kp640[2 * k] + 0.5f) * sx - 0.5f, 0.0f, float(grayFull.cols - 1));
                const float yFull = std::clamp((kp640[2 * k + 1] + 0.5f) * sy - 0.5f, 0.0f, float(grayFull.rows - 1));
                initial[k] = {xFull, yFull};
                refined[k] = {
                    std::clamp(xFull, 6.0f, float(std::max(6, grayFull.cols - 7))),
                    std::clamp(yFull, 6.0f, float(std::max(6, grayFull.rows - 7))),
                };
            }
            if (runSubPix && grayFull.cols >= 16 && grayFull.rows >= 16) {
                cv::cornerSubPix(grayFull, refined, cv::Size(5, 5), cv::Size(-1, -1),
                                 cv::TermCriteria(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 20, 0.02));
            }

            im.pixels.reserve(im.pixels.size() + size_t(n));
            im.kpCov640.reserve(im.kpCov640.size() + size_t(n));
            im.colors.reserve(im.colors.size() + size_t(n));
            im.track.reserve(im.track.size() + size_t(n));
            im.xfeatKp640.assign(kp640.begin(), kp640.begin() + size_t(n) * 2);
            im.xfeatDesc64.assign(desc64.begin(), desc64.begin() + size_t(n) * 64);

            for (int k = 0; k < n; ++k) {
                cv::Point2f pt = initial[k];
                if (runSubPix && std::isfinite(refined[k].x) && std::isfinite(refined[k].y) &&
                    refined[k].x >= 0.0f && refined[k].x <= float(grayFull.cols - 1) &&
                    refined[k].y >= 0.0f && refined[k].y <= float(grayFull.rows - 1) &&
                    cv::norm(refined[k] - initial[k]) <= maxMovePx) {
                    pt = refined[k];
                }
                im.pixels.push_back(pt);
                if (hasCov) {
                    im.kpCov640.emplace_back(cov3[3 * k + 0], cov3[3 * k + 1], cov3[3 * k + 2]);
                } else {
                    im.kpCov640.emplace_back(0.f, 0.f, 0.f);
                }
                const int xi = std::clamp(int(pt.x + 0.5f), 0, bgrFull.cols - 1);
                const int yi = std::clamp(int(pt.y + 0.5f), 0, bgrFull.rows - 1);
                const cv::Vec3b c = bgrFull.at<cv::Vec3b>(yi, xi);
                im.colors.push_back({c[2], c[1], c[0]});
                im.track.push_back(-1);
            }
            added = n;
        }
    }
    undistortKeypoints(imageCamera(s, im), im.pixels, im.normalized);
    return added;
}

static std::vector<cv::DMatch> knnBest(cv::flann::Index& index, const cv::Mat& query, float ratio) {
    std::vector<cv::DMatch> out;
    if (query.empty()) return out;
    cv::Mat idx, dist;
    index.knnSearch(query, idx, dist, 2, cv::flann::SearchParams(64));
    for (int i = 0; i < query.rows; ++i) {
        const float d0 = dist.at<float>(i, 0), d1 = dist.at<float>(i, 1);
        // FLANN returns squared L2 distances.
        if (d0 < ratio * ratio * d1) out.emplace_back(i, idx.at<int>(i, 0), d0);
        else out.emplace_back(i, -1, d0);
    }
    return out;
}

std::vector<std::pair<int, int>> matchDescriptors(const Image& a, const Image& b, float ratio) {
    std::vector<std::pair<int, int>> matches;
    if (!a.index || !b.index) return matches;
    // Searching a built index is read-only, so pairs sharing an image can run in parallel.
    auto fwd = knnBest(*b.index, a.descriptors, ratio);
    auto bwd = knnBest(*a.index, b.descriptors, ratio);
    for (const auto& m : fwd) {
        if (m.trainIdx < 0) continue;
        // Mutual nearest neighbour check.
        if (bwd[m.trainIdx].trainIdx == m.queryIdx) matches.emplace_back(m.queryIdx, m.trainIdx);
    }
    return matches;
}

}  // namespace parallax
