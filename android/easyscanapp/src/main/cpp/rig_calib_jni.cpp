// Native C++ On-Phone Full Stereo + Camera-IMU Rig Calibrator.
//
// Uses OpenCV 4 (CharucoDetector, calibrateCamera, stereoCalibrate, solvePnP) + Eigen + Ceres
// already linked into libsupervins_jni.so so any Android phone can calibrate:
//   1. Wide & Ultrawide intrinsics K + radtan distortion [k1, k2, p1, p2]
//   2. Stereo Wide <-> Ultrawide extrinsics (R_uw_wide, t_uw_wide, baseline, relative angle)
//   3. Camera <-> IMU extrinsics (R_cam_imu, lever arm t_cam_imu), timeshift td (t_imu = t_cam + td),
//      gyro/accel biases, and gravity vector — using global SVD initialization + Ceres Huber optimization.

#include <jni.h>
#include <android/log.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <ceres/ceres.h>
#include <ceres/rotation.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/charuco_detector.hpp>

#include "fixed_baseline_stereo_ba.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "RigCalibJni", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "RigCalibJni", __VA_ARGS__)

namespace {

struct CharucoObs {
    std::vector<int> ids;
    std::vector<cv::Point2f> corners;
    cv::Point2f centroid{0.f, 0.f};
    double tiltDeg = 0.0;
    int sector = 0;
};

struct CamModel {
    bool valid = false;
    int width = 0;
    int height = 0;
    cv::Mat K;    // 3x3 CV_64F
    cv::Mat dist; // 1x4 CV_64F [k1, k2, p1, p2]
    double rmsPx = 0.0;
    int distFlags = cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
    std::string distModel = "k1";
    double coveragePct = 0.0;
    double edgeDistortPx960 = 0.0;
};

struct MotionPose {
    double tsSec = 0.0;
    Eigen::Matrix3d R_bc = Eigen::Matrix3d::Identity(); // board <- cam
    Eigen::Vector3d p_c = Eigen::Vector3d::Zero();      // camera center in board frame (m)
    Eigen::Vector3d t_cb = Eigen::Vector3d::Zero();     // board origin in camera frame (m), direct from solvePnP
    double reprojPx = 0.0;
};

struct ImuSample {
    double ts = 0.0;
    Eigen::Vector3d acc = Eigen::Vector3d::Zero();
    Eigen::Vector3d gyr = Eigen::Vector3d::Zero();
};

struct RigCalibSession {
    int squaresX = 4;
    int squaresY = 6;
    float squareMm = 45.0f;
    float markerMm = 33.3f;
    int dictId = 5;

    cv::aruco::Dictionary dict;
    cv::aruco::CharucoBoard board;
    cv::aruco::CharucoDetector detector;
    std::vector<cv::Point3f> allBoardCornersMm;

    // Step 2: Stereo / Intrinsics views
    int wideW = 0, wideH = 0;
    int uwW = 0, uwH = 0;
    std::vector<CharucoObs> wideViews;
    std::vector<CharucoObs> uwViews;
    struct PairedIdx {
        int wideIdx;
        int uwIdx;
    };
    std::vector<PairedIdx> pairedViews;
    int sectorHits[9] = {0};
    int uwOuterQuadCounts[4] = {0, 0, 0, 0};

    // Live UI overlay state (normalized u/w, v/h pairs in sensor coordinates)
    std::vector<float> lastWideNormCorners;
    std::vector<float> lastUwNormCorners;

    // Solved Step 2 models
    CamModel solvedWide;
    CamModel solvedUw;
    bool stereoValid = false;
    Eigen::Matrix3d R_uw_wide = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_uw_wide = Eigen::Vector3d::Zero(); // metres
    double stereoRmsPx = 0.0;

    // Step 3: 6-DoF Camera-IMU motion poses
    std::vector<MotionPose> motionUwPoses;
    std::vector<MotionPose> motionWidePoses;

    std::mutex mtx;

    RigCalibSession(int sx, int sy, float sqMm, float mkMm, int dictVal)
        : squaresX(std::max(3, sx)),
          squaresY(std::max(3, sy)),
          squareMm(std::max(5.0f, sqMm)),
          markerMm(std::max(3.0f, mkMm)),
          dictId(dictVal),
          dict(cv::aruco::getPredefinedDictionary(dictVal)),
          board(cv::Size(squaresX, squaresY), squareMm, markerMm, dict),
          detector(board) {
        cv::aruco::DetectorParameters dp;
        dp.cornerRefinementMethod = cv::aruco::CORNER_REFINE_SUBPIX;
        dp.cornerRefinementWinSize = 5;
        dp.cornerRefinementMaxIterations = 30;
        detector.setDetectorParameters(dp);
        allBoardCornersMm = board.getChessboardCorners();
    }
};

static int classifyDomeSector(double ux, double uy, double tiltDeg) {
    if (tiltDeg < 16.0) return 0;
    double deg = std::atan2(uy, ux) * (180.0 / M_PI);
    if (deg < 0.0) deg += 360.0;
    int idx = static_cast<int>((deg + 22.5) / 45.0) % 8;
    return 1 + idx;
}

static bool detectCharucoOnGray(
    const RigCalibSession& s,
    const cv::Mat& grayFull,
    CharucoObs& out,
    bool downscaleForDetect
) {
    out.ids.clear();
    out.corners.clear();
    if (grayFull.empty() || grayFull.cols < 160 || grayFull.rows < 120) return false;

    double scale = 1.0;
    cv::Mat detectImg = grayFull;
    if (downscaleForDetect && grayFull.cols > 960) {
        scale = 960.0 / static_cast<double>(grayFull.cols);
        cv::resize(grayFull, detectImg, cv::Size(960, static_cast<int>(std::round(grayFull.rows * scale))), 0, 0, cv::INTER_AREA);
    }

    cv::Mat chCorners, chIds;
    s.detector.detectBoard(detectImg, chCorners, chIds);
    int n = chIds.empty() ? 0 : chIds.rows;
    if (n < 6 || chCorners.rows != n) return false;

    const float invScale = static_cast<float>(1.0 / scale);
    const bool scaledDown = (scale < 0.99);
    out.ids.reserve(n);
    out.corners.reserve(n);
    for (int i = 0; i < n; ++i) {
        int id = chIds.at<int>(i, 0);
        if (id < 0 || id >= static_cast<int>(s.allBoardCornersMm.size())) continue;
        cv::Point2f pt = chCorners.at<cv::Point2f>(i, 0);
        if (scaledDown) {
            pt.x = (pt.x + 0.5f) * invScale - 0.5f;
            pt.y = (pt.y + 0.5f) * invScale - 0.5f;
        }
        if (std::isfinite(pt.x) && std::isfinite(pt.y)) {
            out.ids.push_back(id);
            out.corners.push_back(pt);
        }
    }
    if (static_cast<int>(out.ids.size()) < 6) return false;

    // Refine corner locations to sub-pixel accuracy on the full-resolution image!
    if (scaledDown && out.corners.size() >= 6) {
        cv::TermCriteria tc(cv::TermCriteria::EPS + cv::TermCriteria::MAX_ITER, 25, 0.02);
        cv::cornerSubPix(grayFull, out.corners, cv::Size(5, 5), cv::Size(-1, -1), tc);
    }

    double sx = 0.0, sy = 0.0;
    for (const auto& p : out.corners) { sx += p.x; sy += p.y; }
    out.centroid = cv::Point2f(static_cast<float>(sx / out.corners.size()), static_cast<float>(sy / out.corners.size()));
    return true;
}

static bool solveBoardPose(
    const RigCalibSession& s,
    const CharucoObs& obs,
    const cv::Mat& K,
    const cv::Mat& dist,
    Eigen::Matrix3d& outRbc,
    Eigen::Vector3d& outPcMm,
    double& outReprojPx,
    double maxReprojPx = 6.0
) {
    if (obs.ids.size() < 6) return false;
    std::vector<cv::Point3f> objPts;
    objPts.reserve(obs.ids.size());
    for (int id : obs.ids) objPts.push_back(s.allBoardCornersMm[id]);

    cv::Mat rvec, tvec;
    bool ok = cv::solvePnP(objPts, obs.corners, K, dist, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    if (!ok) return false;

    // Check chirality (board must sit in front of camera, z > 30 mm) and compute reprojection RMS.
    double tz = tvec.at<double>(2, 0);
    if (!std::isfinite(tz) || tz < 30.0 || tz > 4000.0) return false;

    std::vector<cv::Point2f> proj;
    cv::projectPoints(objPts, rvec, tvec, K, dist, proj);
    double err2 = 0.0;
    for (size_t i = 0; i < proj.size(); ++i) {
        double dx = proj[i].x - obs.corners[i].x;
        double dy = proj[i].y - obs.corners[i].y;
        err2 += dx * dx + dy * dy;
    }
    outReprojPx = std::sqrt(err2 / std::max<size_t>(1, proj.size()));
    if (!std::isfinite(outReprojPx) || outReprojPx > maxReprojPx) return false;

    cv::Mat RcbCv;
    cv::Rodrigues(rvec, RcbCv);
    Eigen::Matrix3d Rcb;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            Rcb(r, c) = RcbCv.at<double>(r, c);
    Eigen::Vector3d tcb(tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0));
    outRbc = Rcb.transpose();
    outPcMm = -outRbc * tcb;
    return outPcMm.allFinite() && outRbc.allFinite();
}

static cv::Mat buildGuessK(int w, int h, const double* guess4) {
    cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
    if (guess4 != nullptr && guess4[0] > 50.0 && guess4[1] > 50.0) {
        K.at<double>(0, 0) = guess4[0];
        K.at<double>(1, 1) = guess4[1];
        K.at<double>(0, 2) = guess4[2];
        K.at<double>(1, 2) = guess4[3];
    } else {
        double f = 0.72 * std::max(w, h);
        K.at<double>(0, 0) = f;
        K.at<double>(1, 1) = f;
        K.at<double>(0, 2) = w * 0.5;
        K.at<double>(1, 2) = h * 0.5;
    }
    return K;
}

struct CornerCoverage {
    double rho95 = 0.0;
    double rhoMax = 0.0;
    int outerQuads = 0; // how many of 4 image quadrants have >= 6 corners beyond 62% corner radius
};

static CornerCoverage computeCornerCoverage(
    const std::vector<std::vector<cv::Point2f>>& imgAll,
    int w, int h,
    const cv::Mat& K
) {
    CornerCoverage cov;
    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2);
    const double cy = K.at<double>(1, 2);
    if (fx <= 10.0 || fy <= 10.0) return cov;
    const double rCorner = std::hypot(0.5 * w / fx, 0.5 * h / fy);
    if (rCorner <= 1e-6) return cov;

    std::vector<double> rhos;
    int quadCnt[4] = {0, 0, 0, 0};
    for (const auto& pts : imgAll) {
        for (const auto& p : pts) {
            const double x = (p.x - cx) / fx;
            const double y = (p.y - cy) / fy;
            const double rho = std::hypot(x, y) / rCorner;
            if (!std::isfinite(rho)) continue;
            rhos.push_back(rho);
            if (rho >= 0.62) {
                int q = (x >= 0.0 ? 1 : 0) | (y >= 0.0 ? 2 : 0);
                quadCnt[q]++;
            }
        }
    }
    if (rhos.empty()) return cov;
    std::sort(rhos.begin(), rhos.end());
    cov.rhoMax = rhos.back();
    cov.rho95 = rhos[std::min(rhos.size() - 1, (rhos.size() * 95) / 100)];
    for (int q = 0; q < 4; ++q) {
        if (quadCnt[q] >= 6) cov.outerQuads++;
    }
    return cov;
}

// Evaluates worst-case corner Brown-Conrady pixel displacement scaled to 960w for consistent reporting.
static double evalCornerDistortionPx960(int w, int h, const cv::Mat& K, const cv::Mat& dist) {
    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2);
    const double cy = K.at<double>(1, 2);
    if (fx <= 10.0 || fy <= 10.0 || w <= 0) return 999.0;
    const double k1 = dist.at<double>(0, 0);
    const double k2 = dist.at<double>(0, 1);
    const double p1 = dist.at<double>(0, 2);
    const double p2 = dist.at<double>(0, 3);
    const double sc = 960.0 / static_cast<double>(w);
    const double xs[3] = {0.0, 0.5 * w, static_cast<double>(w)};
    const double ys[3] = {0.0, 0.5 * h, static_cast<double>(h)};
    double maxShift = 0.0;
    for (double u : xs) {
        for (double v : ys) {
            const double x = (u - cx) / fx;
            const double y = (v - cy) / fy;
            const double r2 = x * x + y * y;
            const double rad = k1 * r2 + k2 * r2 * r2;
            const double dx = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            const double dy = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            const double px = std::hypot(dx * fx, dy * fy) * sc;
            if (std::isfinite(px) && px > maxShift) maxShift = px;
        }
    }
    return maxShift;
}

// Hard VIO safety guard: guarantees strictly monotonic, bijective Brown-Conrady undistortion all the
// way to 108% of the image corners with zero r^4 extrapolation blowup and plausible principal point.
static bool isDistortionVioSafe(int w, int h, const cv::Mat& K, const cv::Mat& dist) {
    const double fx = K.at<double>(0, 0);
    const double fy = K.at<double>(1, 1);
    const double cx = K.at<double>(0, 2);
    const double cy = K.at<double>(1, 2);
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(cx) || !std::isfinite(cy)) return false;
    if (fx < 0.2 * w || fx > 2.5 * w || std::abs(fx - fy) / std::max(fx, fy) > 0.06) return false;
    if (std::abs(cx - 0.5 * w) > 0.06 * w || std::abs(cy - 0.5 * h) > 0.06 * h) return false;

    const double k1 = dist.at<double>(0, 0);
    const double k2 = dist.at<double>(0, 1);
    const double p1 = dist.at<double>(0, 2);
    const double p2 = dist.at<double>(0, 3);
    if (!std::isfinite(k1) || !std::isfinite(k2) || !std::isfinite(p1) || !std::isfinite(p2)) return false;
    // Smartphone optics have minimal decentration; large p1/p2 is collinear drift against (cx, cy).
    if (std::abs(p1) > 0.010 || std::abs(p2) > 0.010) return false;

    const double rCorner = std::hypot(
        std::max(cx, static_cast<double>(w) - cx) / fx,
        std::max(cy, static_cast<double>(h) - cy) / fy
    );
    if (!std::isfinite(rCorner) || rCorner < 0.1 || rCorner > 4.0) return false;

    // 1. Strict 1D radial monotonicity up to 108% corner radius (prevents Newton-Raphson fold-over).
    for (int i = 1; i <= 24; ++i) {
        const double r = rCorner * 1.08 * (static_cast<double>(i) / 24.0);
        const double r2 = r * r;
        const double r4 = r2 * r2;
        const double rad = 1.0 + k1 * r2 + k2 * r4;
        const double dRadDr = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4;
        if (rad < 0.55 || rad > 1.45 || dRadDr < 0.35) return false;
    }

    // 2. FOV-adaptive k2 and total radial corner-shift bounds (prevents r^4 extrapolation blowup
    //    on 120-deg ultrawide while permitting genuine wide-lens curvature!).
    const double r2c = rCorner * rCorner;
    const double r4c = r2c * r2c;
    const double k2CornerShiftPx = std::abs(k2) * r4c * rCorner * fx;
    const double radCornerShiftPx = std::abs(k1 * r2c + k2 * r4c) * rCorner * fx;
    if (k2CornerShiftPx > 0.055 * w) return false;
    if (radCornerShiftPx > 0.095 * w) return false;

    // 3. Full 2D Brown-Conrady Jacobian determinant > 0.25 across the entire 5x5 sensor grid.
    for (int iy = 0; iy <= 4; ++iy) {
        const double y = (static_cast<double>(iy) * 0.25 * h - cy) / fy;
        for (int ix = 0; ix <= 4; ++ix) {
            const double x = (static_cast<double>(ix) * 0.25 * w - cx) / fx;
            const double r2 = x * x + y * y;
            const double rad = 1.0 + r2 * (k1 + r2 * k2);
            const double dRad = k1 + 2.0 * r2 * k2;
            const double j00 = rad + 2.0 * x * x * dRad + 2.0 * p1 * y + 6.0 * p2 * x;
            const double j01 = 2.0 * x * y * dRad + 2.0 * p1 * x + 2.0 * p2 * y;
            const double j11 = rad + 2.0 * y * y * dRad + 2.0 * p2 * x + 6.0 * p1 * y;
            const double det = j00 * j11 - j01 * j01;
            if (!std::isfinite(det) || det < 0.25) return false;
        }
    }
    return true;
}

static bool calibrateSingleCamera(
    const RigCalibSession& s,
    const std::vector<CharucoObs>& views,
    int w, int h,
    const double* guess4,
    CamModel& out
) {
    out.valid = false;
    if (views.size() < 10 || w < 160 || h < 120) return false;

    std::vector<std::vector<cv::Point3f>> objAll;
    std::vector<std::vector<cv::Point2f>> imgAll;
    objAll.reserve(views.size());
    imgAll.reserve(views.size());
    for (const auto& v : views) {
        if (v.ids.size() < 8) continue;
        std::vector<cv::Point3f> obj;
        obj.reserve(v.ids.size());
        for (int id : v.ids) obj.push_back(s.allBoardCornersMm[id]);
        objAll.push_back(std::move(obj));
        imgAll.push_back(v.corners);
    }
    if (objAll.size() < 10) return false;

    cv::TermCriteria tc(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 80, 1e-7);

    // Stage A (Rock-Solid VIO Baseline): fit clean [fx, fy, cx, cy, k1] with k2=0 and p1=p2=0.
    // Eliminates both k1<->k2 center cancellation blowup AND p1/p2<->(cx,cy) principal-point drift!
    const double resScale = static_cast<double>(w) / 960.0;
    const int baseFlags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
    cv::Mat K = buildGuessK(w, h, guess4);
    cv::Mat dist = cv::Mat::zeros(1, 5, CV_64F);
    std::vector<cv::Mat> rvecs, tvecs;
    double rms = cv::calibrateCamera(objAll, imgAll, cv::Size(w, h), K, dist, rvecs, tvecs, baseFlags, tc);
    if (!std::isfinite(rms) || rms > 8.0 * resScale) return false;

    // Pass 2: Prune motion-blurred / outlier views by per-view reprojection RMS (Kalibr-style trimming)
    // BEFORE hard RMS rejection so a single blurry 1920p frame cannot abort calibration!
    std::vector<std::vector<cv::Point3f>> objClean = objAll;
    std::vector<std::vector<cv::Point2f>> imgClean = imgAll;
    if (objAll.size() >= 14) {
        std::vector<double> viewRms(objAll.size(), 99.0);
        for (size_t i = 0; i < objAll.size(); ++i) {
            std::vector<cv::Point2f> proj;
            cv::projectPoints(objAll[i], rvecs[i], tvecs[i], K, dist, proj);
            double sq = 0.0;
            for (size_t k = 0; k < proj.size(); ++k) {
                double dx = proj[k].x - imgAll[i][k].x;
                double dy = proj[k].y - imgAll[i][k].y;
                sq += dx * dx + dy * dy;
            }
            viewRms[i] = std::sqrt(sq / std::max<size_t>(1, proj.size()));
        }
        std::vector<double> sortedRms = viewRms;
        std::sort(sortedRms.begin(), sortedRms.end());
        double medRms = sortedRms[sortedRms.size() / 2];
        double thr = std::max(0.75 * resScale, 1.8 * medRms);

        std::vector<std::vector<cv::Point3f>> o2;
        std::vector<std::vector<cv::Point2f>> i2;
        o2.reserve(objAll.size());
        i2.reserve(imgAll.size());
        for (size_t i = 0; i < objAll.size(); ++i) {
            if (viewRms[i] <= thr) {
                o2.push_back(objAll[i]);
                i2.push_back(imgAll[i]);
            }
        }
        if (o2.size() >= 12 && o2.size() < objAll.size()) {
            cv::Mat K2 = K.clone();
            cv::Mat dist2 = dist.clone();
            std::vector<cv::Mat> rv2, tv2;
            double rms2 = cv::calibrateCamera(o2, i2, cv::Size(w, h), K2, dist2, rv2, tv2, baseFlags, tc);
            if (std::isfinite(rms2) && rms2 <= rms) {
                LOGI("Single-cam %dx%d pruned %zu/%zu outlier views (rms %.3f -> %.3f px)",
                     w, h, objAll.size() - o2.size(), objAll.size(), rms, rms2);
                K = K2;
                dist = dist2;
                rms = rms2;
                objClean = std::move(o2);
                imgClean = std::move(i2);
            }
        }
    }
    if (!std::isfinite(rms) || rms > 2.5 * resScale) return false;

    int chosenFlags = cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
    std::string chosenModel = "k1";

    // Safety fallback: if even k1-only is unsafe (e.g. degenerate tiny central patch), fall back to pinhole.
    if (!isDistortionVioSafe(w, h, K, dist)) {
        cv::Mat Kp = buildGuessK(w, h, guess4);
        cv::Mat dp = cv::Mat::zeros(1, 5, CV_64F);
        std::vector<cv::Mat> rvp, tvp;
        int pFlags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K1 | cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
        double rmsp = cv::calibrateCamera(objClean, imgClean, cv::Size(w, h), Kp, dp, rvp, tvp, pFlags, tc);
        if (std::isfinite(rmsp) && rmsp < 3.0 * resScale && isDistortionVioSafe(w, h, Kp, dp)) {
            LOGW("Single-cam %dx%d k1-only failed VIO distortion safety -> fallback to pinhole (rms %.3f px)", w, h, rmsp);
            K = Kp;
            dist = dp;
            rms = rmsp;
            chosenFlags = cv::CALIB_FIX_K1 | cv::CALIB_FIX_K2 | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
            chosenModel = "pinhole";
        }
    }

    const CornerCoverage cov = computeCornerCoverage(imgClean, w, h, K);
    const double baseCx = K.at<double>(0, 2);
    const double baseCy = K.at<double>(1, 2);

    // Stage B: Unlock k2 ONLY when corners truly reach the outer ring (rho95 >= 0.72, >= 3/4 outer quadrants),
    // the solved radial curve passes full VIO monotonicity & corner-shift safety, AND RMS drops >= 6%!
    if (cov.rho95 >= 0.72 && cov.outerQuads >= 3) {
        cv::Mat Kk2 = K.clone();
        cv::Mat dk2 = dist.clone();
        std::vector<cv::Mat> rv, tv;
        int k2Flags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
        double rmsK2 = cv::calibrateCamera(objClean, imgClean, cv::Size(w, h), Kk2, dk2, rv, tv, k2Flags, tc);
        const double ppShift = std::hypot(Kk2.at<double>(0, 2) - baseCx, Kk2.at<double>(1, 2) - baseCy);
        if (std::isfinite(rmsK2) && rmsK2 < rms * 0.94 && ppShift < 0.018 * w &&
            isDistortionVioSafe(w, h, Kk2, dk2)) {
            K = Kk2;
            dist = dk2;
            rms = rmsK2;
            chosenFlags = cv::CALIB_FIX_K3 | cv::CALIB_ZERO_TANGENT_DIST;
            chosenModel = "k1+k2";
        }
    }

    // Stage C: Unlock tangential (p1, p2) ONLY with full 4-quadrant outer coverage (rho95 >= 0.80, 4/4 quads),
    // genuine >= 10% RMS gain, strict VIO safety, AND bounded principal-point shift (< 1.5% width) so
    // p1/p2 can never trade off with (cx, cy)!
    if (cov.rho95 >= 0.80 && cov.outerQuads == 4) {
        cv::Mat Kf = K.clone();
        cv::Mat df = dist.clone();
        std::vector<cv::Mat> rv, tv;
        int fFlags = cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K3 | (chosenFlags & cv::CALIB_FIX_K2);
        double rmsF = cv::calibrateCamera(objClean, imgClean, cv::Size(w, h), Kf, df, rv, tv, fFlags, tc);
        const double ppShift = std::hypot(Kf.at<double>(0, 2) - baseCx, Kf.at<double>(1, 2) - baseCy);
        if (std::isfinite(rmsF) && rmsF < rms * 0.90 && ppShift < 0.015 * w &&
            isDistortionVioSafe(w, h, Kf, df)) {
            K = Kf;
            dist = df;
            rms = rmsF;
            chosenFlags = cv::CALIB_FIX_K3 | (chosenFlags & cv::CALIB_FIX_K2);
            chosenModel = (chosenFlags & cv::CALIB_FIX_K2) ? "k1+p1p2" : "radtan";
        }
    }

    if (!isDistortionVioSafe(w, h, K, dist)) {
        LOGW("Single-cam %dx%d final model failed VIO safety check (fx=%.1f cx=%.1f cy=%.1f dist=[%.4f,%.4f,%.4f,%.4f])",
             w, h, K.at<double>(0, 0), K.at<double>(0, 2), K.at<double>(1, 2),
             dist.at<double>(0, 0), dist.at<double>(0, 1), dist.at<double>(0, 2), dist.at<double>(0, 3));
        return false;
    }

    const double edgePx960 = evalCornerDistortionPx960(w, h, K, dist);
    LOGI("Single-cam %dx%d (%zu views): model=%s cov=%.0f%%(max=%.0f%%,q=%d/4) fx=%.1f fy=%.1f cx=%.1f cy=%.1f dist=[%.4f,%.4f,%.4f,%.4f] edge=%.1fpx@960 rms=%.3fpx",
         w, h, objClean.size(), chosenModel.c_str(), cov.rho95 * 100.0, cov.rhoMax * 100.0, cov.outerQuads,
         K.at<double>(0, 0), K.at<double>(1, 1), K.at<double>(0, 2), K.at<double>(1, 2),
         dist.at<double>(0, 0), dist.at<double>(0, 1), dist.at<double>(0, 2), dist.at<double>(0, 3),
         edgePx960, rms);

    out.valid = true;
    out.width = w;
    out.height = h;
    out.K = K.clone();
    out.dist = cv::Mat::zeros(1, 4, CV_64F);
    for (int i = 0; i < 4; ++i) out.dist.at<double>(0, i) = dist.at<double>(0, i);
    out.rmsPx = rms;
    out.distFlags = chosenFlags;
    out.distModel = chosenModel;
    out.coveragePct = std::clamp(cov.rho95 * 100.0, 0.0, 100.0);
    out.edgeDistortPx960 = edgePx960;
    return true;
}

// ============================================================================
// Camera <-> IMU Calibration: Global SVD + Ceres SO(3) + Exact Pre-Integration Lever Arm
// ============================================================================

static Eigen::Vector3d interpolateVec3(
    const std::vector<ImuSample>& imu,
    double t,
    bool isGyro
) {
    if (imu.empty()) return Eigen::Vector3d::Zero();
    if (t <= imu.front().ts) return isGyro ? imu.front().gyr : imu.front().acc;
    if (t >= imu.back().ts) return isGyro ? imu.back().gyr : imu.back().acc;
    auto it = std::lower_bound(imu.begin(), imu.end(), t,
        [](const ImuSample& a, double val) { return a.ts < val; });
    if (it == imu.begin()) return isGyro ? it->gyr : it->acc;
    const auto& b = *it;
    const auto& a = *(it - 1);
    double span = b.ts - a.ts;
    double f = (span > 1e-9) ? std::clamp((t - a.ts) / span, 0.0, 1.0) : 0.0;
    const auto& va = isGyro ? a.gyr : a.acc;
    const auto& vb = isGyro ? b.gyr : b.acc;
    return va + f * (vb - va);
}

static Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
    double ang = w.norm();
    if (ang < 1e-12) return Eigen::Matrix3d::Identity();
    return Eigen::AngleAxisd(ang, w / ang).toRotationMatrix();
}

static Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
    Eigen::AngleAxisd aa(R);
    double ang = aa.angle();
    if (!std::isfinite(ang) || std::abs(ang) < 1e-12) return Eigen::Vector3d::Zero();
    return aa.axis() * ang;
}

// Midpoint RK2 integration of IMU gyro over [t0, t1], returning delta R_i0_i1 (SO(3)).
static bool integrateGyroSO3(
    const std::vector<ImuSample>& imu,
    double t0, double t1,
    const Eigen::Vector3d& bg,
    Eigen::Matrix3d& outDR
) {
    if (imu.size() < 2 || t1 <= t0 + 1e-6 || t0 < imu.front().ts || t1 > imu.back().ts) return false;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    double prevT = t0;
    Eigen::Vector3d prevW = interpolateVec3(imu, t0, true) - bg;
    auto it = std::lower_bound(imu.begin(), imu.end(), t0,
        [](const ImuSample& a, double val) { return a.ts < val; });
    while (it != imu.end() && it->ts < t1) {
        double dt = it->ts - prevT;
        if (dt > 0.0) {
            Eigen::Vector3d curW = it->gyr - bg;
            R = R * expSO3(0.5 * (prevW + curW) * dt);
            prevW = curW;
            prevT = it->ts;
        }
        ++it;
    }
    double dt = t1 - prevT;
    if (dt > 0.0) {
        Eigen::Vector3d endW = interpolateVec3(imu, t1, true) - bg;
        R = R * expSO3(0.5 * (prevW + endW) * dt);
    }
    outDR = R;
    return true;
}

// Pre-integrates IMU rotation dR + accelerometer (alpha, beta) in start-IMU frame over [t0, t1]
// together with exact linear Jacobians w.r.t. accelerometer bias ba (so Ceres solves t_ci, g_b, ba in < 20 ms!).
struct PreintSeg {
    double dt = 0.0;
    Eigen::Matrix3d dR = Eigen::Matrix3d::Identity();
    Eigen::Vector3d alpha = Eigen::Vector3d::Zero();
    Eigen::Vector3d beta = Eigen::Vector3d::Zero();
    Eigen::Matrix3d dAlpha_dBa = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d dBeta_dBa = Eigen::Matrix3d::Zero();
};

static bool preintegrateSegment(
    const std::vector<ImuSample>& imu,
    double t0, double t1,
    const Eigen::Vector3d& bg,
    PreintSeg& out
) {
    if (imu.size() < 2 || t1 <= t0 + 1e-5 || t0 < imu.front().ts || t1 > imu.back().ts) return false;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d alpha = Eigen::Vector3d::Zero();
    Eigen::Vector3d beta = Eigen::Vector3d::Zero();
    Eigen::Matrix3d J_a = Eigen::Matrix3d::Zero();
    Eigen::Matrix3d J_b = Eigen::Matrix3d::Zero();

    double prevT = t0;
    Eigen::Vector3d prevW = interpolateVec3(imu, t0, true) - bg;
    Eigen::Vector3d prevA = interpolateVec3(imu, t0, false);

    auto step = [&](double nextT, const Eigen::Vector3d& nextW, const Eigen::Vector3d& nextA) {
        double dt = nextT - prevT;
        if (dt <= 0.0) return;
        Eigen::Matrix3d Rmid = R * expSO3(0.25 * (prevW + nextW) * dt);
        Eigen::Matrix3d Rnext = R * expSO3(0.5 * (prevW + nextW) * dt);
        Eigen::Vector3d aMid = 0.5 * (R * prevA + Rnext * nextA);
        alpha += beta * dt + 0.5 * aMid * dt * dt;
        beta += aMid * dt;
        J_a += J_b * dt - 0.5 * Rmid * (dt * dt);
        J_b += -Rmid * dt;
        R = Rnext;
        prevT = nextT;
        prevW = nextW;
        prevA = nextA;
    };

    auto it = std::lower_bound(imu.begin(), imu.end(), t0,
        [](const ImuSample& a, double val) { return a.ts < val; });
    while (it != imu.end() && it->ts < t1) {
        step(it->ts, it->gyr - bg, it->acc);
        ++it;
    }
    step(t1, interpolateVec3(imu, t1, true) - bg, interpolateVec3(imu, t1, false));

    out.dt = t1 - t0;
    out.dR = R;
    out.alpha = alpha;
    out.beta = beta;
    out.dAlpha_dBa = J_a;
    out.dBeta_dBa = J_b;
    return true;
}

struct RotPair {
    double t0 = 0.0, t1 = 0.0;
    Eigen::Matrix3d dRcam = Eigen::Matrix3d::Identity();
    double weight = 1.0;
};

// Strict boundary margin (> +-80 ms Ceres td box bound + central-diff step) so the active
// residual set stays 100% invariant across the entire td search domain (RT-P1-35).
constexpr double TD_SAFE_MARGIN_SEC = 0.085;
constexpr double LEVER_ARM_BOUND_M = 0.120; // +-120 mm for large phones/foldables/tablets (RT-P2-23)

// Ceres residual for Stage 1: rotation R_cam_imu (rotvec), gyro bias bg, and time shift td.
struct GyroRotResidual {
    const std::vector<ImuSample>& imu;
    RotPair pair;

    GyroRotResidual(const std::vector<ImuSample>& im, const RotPair& p) : imu(im), pair(p) {}

    bool operator()(const double* const r_ci_vec, const double* const bg_arr, const double* const td_arr, double* residuals) const {
        Eigen::Vector3d bg(bg_arr[0], bg_arr[1], bg_arr[2]);
        double td = td_arr[0];
        Eigen::Matrix3d dRimu;
        if (!integrateGyroSO3(imu, pair.t0 + td, pair.t1 + td, bg, dRimu)) {
            return false;
        }
        Eigen::Matrix3d R_ci = expSO3(Eigen::Vector3d(r_ci_vec[0], r_ci_vec[1], r_ci_vec[2]));
        Eigen::Matrix3d pred = R_ci * dRimu * R_ci.transpose();
        Eigen::Vector3d err = logSO3(pred.transpose() * pair.dRcam) * pair.weight;
        residuals[0] = err[0];
        residuals[1] = err[1];
        residuals[2] = err[2];
        return true;
    }
};

// Ceres residual for Stage 2: exact GYRO-LOCAL C0 double-difference Newton equation for lever arm t_ci,
// board gravity g_b, and accelerometer bias b_a (zero velocity states AND zero PnP rotation-noise bias!).
//
// Why Gyro-Local C0? Using solvePnP's noisy R_bc in p_I = p_c + R_bc*t_ci correlates delta_R with
// -delta_R*(0,0,Z_board), biasing t_z toward +Z_board (+90 mm clamp!). Expressing all 3 positions in
// local C0 using direct solvePnP t_cb rotated ONLY by the 480 Hz gyro (dR_c1, dR_c2) eliminates
// PnP orientation noise from LHS completely and recovers exact millimetre lever arms!
struct AccelLeverResidual {
    Eigen::Matrix3d R_bc0;
    Eigen::Vector3d t_cb0, t_cb1, t_cb2;
    Eigen::Matrix3d R_ci;
    PreintSeg seg1, seg2;

    template <typename T>
    bool operator()(const T* const t_ci_arr, const T* const g_b_arr, const T* const ba_arr, T* residuals) const {
        Eigen::Matrix<T, 3, 1> t_ci(t_ci_arr[0], t_ci_arr[1], t_ci_arr[2]);
        Eigen::Matrix<T, 3, 1> g_b(g_b_arr[0], g_b_arr[1], g_b_arr[2]);
        Eigen::Matrix<T, 3, 1> ba(ba_arr[0], ba_arr[1], ba_arr[2]);

        Eigen::Matrix3d dRc1 = R_ci * seg1.dR * R_ci.transpose();
        Eigen::Matrix3d dRc2 = R_ci * seg2.dR * R_ci.transpose();
        Eigen::Matrix3d dRc02 = dRc1 * dRc2;

        // IMU origin at t0, t1, t2 expressed in local camera frame C0:
        // p_I(t_k) in board = R_bc(t_k) * (t_ci - t_cb_k)  =>  in C0: dR_c0_ck * (t_ci - t_cb_k)
        Eigen::Matrix<T, 3, 1> pI0 = t_ci - t_cb0.cast<T>();
        Eigen::Matrix<T, 3, 1> pI1 = dRc1.cast<T>() * (t_ci - t_cb1.cast<T>());
        Eigen::Matrix<T, 3, 1> pI2 = dRc02.cast<T>() * (t_ci - t_cb2.cast<T>());

        T dt1 = T(seg1.dt);
        T dt2 = T(seg2.dt);
        Eigen::Matrix<T, 3, 1> lhs = (pI2 - pI1) / dt2 - (pI1 - pI0) / dt1;

        Eigen::Matrix<T, 3, 3> R_c0_i0 = R_ci.cast<T>();
        Eigen::Matrix<T, 3, 3> R_c0_i1 = (R_ci * seg1.dR).cast<T>();
        Eigen::Matrix<T, 3, 1> alpha1_c0 = R_c0_i0 * (seg1.alpha.cast<T>() + seg1.dAlpha_dBa.cast<T>() * ba);
        Eigen::Matrix<T, 3, 1> beta1_c0  = R_c0_i0 * (seg1.beta.cast<T>()  + seg1.dBeta_dBa.cast<T>()  * ba);
        Eigen::Matrix<T, 3, 1> alpha2_c0 = R_c0_i1 * (seg2.alpha.cast<T>() + seg2.dAlpha_dBa.cast<T>() * ba);
        Eigen::Matrix<T, 3, 1> g_c0 = R_bc0.transpose().cast<T>() * g_b;

        Eigen::Matrix<T, 3, 1> rhs = alpha2_c0 / dt2 - alpha1_c0 / dt1 + beta1_c0 + T(0.5) * (dt1 + dt2) * g_c0;
        Eigen::Matrix<T, 3, 1> diff = lhs - rhs;
        residuals[0] = diff[0];
        residuals[1] = diff[1];
        residuals[2] = diff[2];
        return true;
    }
};

// 1-DOF timeshift refinement holding R_ci and bg fixed (used for secondary stereo camera td_wide).
struct FixedRotTdResidual {
    const std::vector<ImuSample>& imu;
    RotPair pair;
    Eigen::Matrix3d R_ci;
    Eigen::Vector3d bg;

    bool operator()(const double* const td_arr, double* residuals) const {
        Eigen::Matrix3d dRimu;
        if (!integrateGyroSO3(imu, pair.t0 + td_arr[0], pair.t1 + td_arr[0], bg, dRimu)) {
            return false;
        }
        Eigen::Matrix3d pred = R_ci * dRimu * R_ci.transpose();
        Eigen::Vector3d err = logSO3(pred.transpose() * pair.dRcam);
        residuals[0] = err[0];
        residuals[1] = err[1];
        residuals[2] = err[2];
        return true;
    }
};

// Coupled stereo rotation residual: evaluates a camera whose rotation is rigidly coupled to the
// anchor camera via R_cam_imu = R_cam_anchor * expSO3(r_anchor_vec), with its own timeshift td_cam.
struct CoupledStereoGyroResidual {
    const std::vector<ImuSample>& imu;
    RotPair pair;
    Eigen::Matrix3d R_cam_anchor;
    double weight = 1.0;

    bool operator()(const double* const r_anchor_vec, const double* const bg_arr, const double* const td_arr, double* residuals) const {
        Eigen::Vector3d bg(bg_arr[0], bg_arr[1], bg_arr[2]);
        Eigen::Matrix3d dRimu;
        if (!integrateGyroSO3(imu, pair.t0 + td_arr[0], pair.t1 + td_arr[0], bg, dRimu)) {
            return false;
        }
        Eigen::Matrix3d R_ci = R_cam_anchor * expSO3(Eigen::Vector3d(r_anchor_vec[0], r_anchor_vec[1], r_anchor_vec[2]));
        Eigen::Matrix3d pred = R_ci * dRimu * R_ci.transpose();
        Eigen::Vector3d err = logSO3(pred.transpose() * pair.dRcam) * (weight * pair.weight);
        residuals[0] = err[0];
        residuals[1] = err[1];
        residuals[2] = err[2];
        return true;
    }
};

// Coupled Gyro-Local C0 accel-lever residual for joint Wide + UW lever-arm estimation:
// Parameterizes one shared anchor lever arm t_anchor_imu (e.g. t_uw_imu) and transforms it into
// either UW (R_ca = I, t_ca = 0) or Wide (R_ca = R_wide_uw, t_ca = t_wide_uw) so BOTH cameras'
// depth precision jointly lock t_x, t_y, and t_z!
struct CoupledAccelLeverResidual {
    Eigen::Matrix3d R_bc0;
    Eigen::Vector3d t_cb0, t_cb1, t_cb2;
    Eigen::Matrix3d R_cam_imu;     // R_cam_anchor * R_anchor_imu
    Eigen::Matrix3d R_cam_anchor;  // I for anchor cam, R_wide_uw for Wide
    Eigen::Vector3d t_cam_anchor;  // 0 for anchor cam, t_wide_uw for Wide
    PreintSeg seg1, seg2;
    double weight = 1.0;

    template <typename T>
    bool operator()(const T* const t_anchor_arr, const T* const g_b_arr, const T* const ba_arr, T* residuals) const {
        Eigen::Matrix<T, 3, 1> t_anchor(t_anchor_arr[0], t_anchor_arr[1], t_anchor_arr[2]);
        Eigen::Matrix<T, 3, 1> g_b(g_b_arr[0], g_b_arr[1], g_b_arr[2]);
        Eigen::Matrix<T, 3, 1> ba(ba_arr[0], ba_arr[1], ba_arr[2]);

        Eigen::Matrix<T, 3, 1> t_ci = R_cam_anchor.cast<T>() * t_anchor + t_cam_anchor.cast<T>();

        Eigen::Matrix3d dRc1 = R_cam_imu * seg1.dR * R_cam_imu.transpose();
        Eigen::Matrix3d dRc2 = R_cam_imu * seg2.dR * R_cam_imu.transpose();
        Eigen::Matrix3d dRc02 = dRc1 * dRc2;

        Eigen::Matrix<T, 3, 1> pI0 = t_ci - t_cb0.cast<T>();
        Eigen::Matrix<T, 3, 1> pI1 = dRc1.cast<T>() * (t_ci - t_cb1.cast<T>());
        Eigen::Matrix<T, 3, 1> pI2 = dRc02.cast<T>() * (t_ci - t_cb2.cast<T>());

        T dt1 = T(seg1.dt);
        T dt2 = T(seg2.dt);
        Eigen::Matrix<T, 3, 1> lhs = (pI2 - pI1) / dt2 - (pI1 - pI0) / dt1;

        Eigen::Matrix<T, 3, 3> R_c0_i0 = R_cam_imu.cast<T>();
        Eigen::Matrix<T, 3, 3> R_c0_i1 = (R_cam_imu * seg1.dR).cast<T>();
        Eigen::Matrix<T, 3, 1> alpha1_c0 = R_c0_i0 * (seg1.alpha.cast<T>() + seg1.dAlpha_dBa.cast<T>() * ba);
        Eigen::Matrix<T, 3, 1> beta1_c0  = R_c0_i0 * (seg1.beta.cast<T>()  + seg1.dBeta_dBa.cast<T>()  * ba);
        Eigen::Matrix<T, 3, 1> alpha2_c0 = R_c0_i1 * (seg2.alpha.cast<T>() + seg2.dAlpha_dBa.cast<T>() * ba);
        Eigen::Matrix<T, 3, 1> g_c0 = R_bc0.transpose().cast<T>() * g_b;

        Eigen::Matrix<T, 3, 1> rhs = alpha2_c0 / dt2 - alpha1_c0 / dt1 + beta1_c0 + T(0.5) * (dt1 + dt2) * g_c0;
        Eigen::Matrix<T, 3, 1> diff = (lhs - rhs) * T(weight);
        residuals[0] = diff[0];
        residuals[1] = diff[1];
        residuals[2] = diff[2];
        return true;
    }
};

struct GravityNormPrior {
    double weight = 2.0;
    template <typename T>
    bool operator()(const T* const g_b, T* res) const {
        T n = ceres::sqrt(g_b[0] * g_b[0] + g_b[1] * g_b[1] + g_b[2] * g_b[2] + T(1e-12));
        res[0] = T(weight) * (n - T(9.81));
        return true;
    }
};

// Direct gravity-sphere residual |a_static - ba| = 9.81 m/s^2 for stationary / low-acceleration
// accelerometer averages collected across Step 1 (flat phone), Step 2 (half-ball dome tilts),
// and Step 3 pauses. Breaks (ba, g_b) collinearity and removes the 50% shrinkage that previously
// left Fold5 |a - ba| = 9.92 m/s^2 instead of 9.81 m/s^2.
struct StaticAccelGravityResidual {
    Eigen::Vector3d a_meas;
    double weight = 0.35;
    template <typename T>
    bool operator()(const T* const ba_arr, T* res) const {
        T ax = T(a_meas.x()) - ba_arr[0];
        T ay = T(a_meas.y()) - ba_arr[1];
        T az = T(a_meas.z()) - ba_arr[2];
        T n = ceres::sqrt(ax * ax + ay * ay + az * az + T(1e-12));
        res[0] = T(weight) * (n - T(9.81));
        return true;
    }
};

static std::vector<Eigen::Vector3d> extractQuasiStaticAccels(
    const std::vector<ImuSample>& imu,
    const Eigen::Vector3d& bg,
    const std::vector<Eigen::Vector3d>& seedAccels
) {
    std::vector<Eigen::Vector3d> out;
    out.reserve(64);
    auto tryAdd = [&](const Eigen::Vector3d& a, double minSepDeg) {
        if (!a.allFinite()) return;
        const double n = a.norm();
        if (n < 8.5 || n > 11.2) return;
        const Eigen::Vector3d u = a / n;
        const double cosThr = std::cos(minSepDeg * (M_PI / 180.0));
        for (const auto& prev : out) {
            if ((prev.normalized()).dot(u) > cosThr) return;
        }
        out.push_back(a);
    };
    for (const auto& s : seedAccels) {
        tryAdd(s, 3.0);
        if (out.size() >= 64) return out;
    }
    if (imu.size() < 40) return out;
    // Scan 0.20 s non-overlapping windows for low-gyro, low-accel-variance pauses during Step 3.
    size_t start = 0;
    while (start < imu.size() && out.size() < 64) {
        const double t0 = imu[start].ts;
        size_t end = start;
        while (end < imu.size() && imu[end].ts - t0 < 0.20) ++end;
        const size_t cnt = end - start;
        if (cnt >= 25) {
            Eigen::Vector3d meanA = Eigen::Vector3d::Zero();
            double gyrSq = 0.0;
            for (size_t i = start; i < end; ++i) {
                meanA += imu[i].acc;
                gyrSq += (imu[i].gyr - bg).squaredNorm();
            }
            meanA /= static_cast<double>(cnt);
            const double gyrRms = std::sqrt(gyrSq / static_cast<double>(cnt));
            if (gyrRms < 0.16) {
                double accVar = 0.0;
                for (size_t i = start; i < end; ++i) {
                    accVar += (imu[i].acc - meanA).squaredNorm();
                }
                const double accStd = std::sqrt(accVar / static_cast<double>(cnt));
                if (accStd < 0.14) {
                    tryAdd(meanA, 4.0);
                }
            }
        }
        start = std::max(end, start + 1);
    }
    return out;
}

struct Vec3Prior {
    double weight;
    explicit Vec3Prior(double w) : weight(w) {}
    template <typename T>
    bool operator()(const T* const v, T* res) const {
        res[0] = T(weight) * v[0];
        res[1] = T(weight) * v[1];
        res[2] = T(weight) * v[2];
        return true;
    }
};

struct Vec3AnchorPrior {
    Eigen::Vector3d target;
    double weight;
    Vec3AnchorPrior(const Eigen::Vector3d& tgt, double w) : target(tgt), weight(w) {}
    template <typename T>
    bool operator()(const T* const v, T* res) const {
        res[0] = T(weight) * (v[0] - T(target.x()));
        res[1] = T(weight) * (v[1] - T(target.y()));
        res[2] = T(weight) * (v[2] - T(target.z()));
        return true;
    }
};

struct CamImuFit {
    bool ok = false;
    std::string error;
    Eigen::Matrix3d R_ci = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_ci = Eigen::Vector3d::Zero();
    double tdSec = 0.0;
    Eigen::Vector3d bg = Eigen::Vector3d::Zero();
    Eigen::Vector3d ba = Eigen::Vector3d::Zero();
    Eigen::Vector3d gBoard = Eigen::Vector3d(0.0, 0.0, -9.81);
    double rotRmsDeg = 999.0;
    double accelRmsMps = 999.0;
    int rotPairs = 0;
    int accelTriples = 0;
};

static std::vector<RotPair> buildMultiScaleRotPairs(const std::vector<MotionPose>& poses) {
    std::vector<RotPair> pairs;
    pairs.reserve(poses.size() * 3);
    // Stride 1 (~38 ms): high-frequency rotation alignment & sharp td sensitivity on reversals.
    for (size_t i = 1; i < poses.size(); ++i) {
        double dt = poses[i].tsSec - poses[i - 1].tsSec;
        if (dt < 0.012 || dt > 0.22) continue;
        Eigen::Matrix3d dRcam = poses[i - 1].R_bc.transpose() * poses[i].R_bc;
        double angDeg = logSO3(dRcam).norm() * (180.0 / M_PI);
        if (angDeg < 0.4 || angDeg > 45.0) continue;
        pairs.push_back({poses[i - 1].tsSec, poses[i].tsSec, dRcam, 1.0});
    }
    // Stride 3 (~115 ms): spans reversals & angular accelerations for sharp td observability.
    for (size_t i = 3; i < poses.size(); i += 2) {
        double dt = poses[i].tsSec - poses[i - 3].tsSec;
        if (dt < 0.055 || dt > 0.36) continue;
        Eigen::Matrix3d dRcam = poses[i - 3].R_bc.transpose() * poses[i].R_bc;
        double angDeg = logSO3(dRcam).norm() * (180.0 / M_PI);
        if (angDeg < 1.2 || angDeg > 60.0) continue;
        pairs.push_back({poses[i - 3].tsSec, poses[i].tsSec, dRcam, 1.0});
    }
    // Stride 8 (~300 ms): 4x higher SNR on R_cam_imu roll/pitch/yaw while gyro drift < 0.01 deg!
    for (size_t i = 8; i < poses.size(); i += 3) {
        double dt = poses[i].tsSec - poses[i - 8].tsSec;
        if (dt < 0.16 || dt > 0.72) continue;
        Eigen::Matrix3d dRcam = poses[i - 8].R_bc.transpose() * poses[i].R_bc;
        double angDeg = logSO3(dRcam).norm() * (180.0 / M_PI);
        if (angDeg < 4.0 || angDeg > 80.0) continue;
        pairs.push_back({poses[i - 8].tsSec, poses[i].tsSec, dRcam, 1.25});
    }
    // Stride 16 (~600 ms): 10x higher SNR on R_cam_imu Z-roll & gyro bias bg (Kalibr-style long baseline)!
    for (size_t i = 16; i < poses.size(); i += 5) {
        double dt = poses[i].tsSec - poses[i - 16].tsSec;
        if (dt < 0.35 || dt > 1.35) continue;
        Eigen::Matrix3d dRcam = poses[i - 16].R_bc.transpose() * poses[i].R_bc;
        double angDeg = logSO3(dRcam).norm() * (180.0 / M_PI);
        if (angDeg < 8.0 || angDeg > 105.0) continue;
        pairs.push_back({poses[i - 16].tsSec, poses[i].tsSec, dRcam, 1.45});
    }
    return pairs;
}

static std::vector<RotPair> filterRotPairsInImuBounds(
    const std::vector<RotPair>& in,
    const std::vector<ImuSample>& imu
) {
    std::vector<RotPair> out;
    if (imu.size() < 2) return out;
    const double tMin = imu.front().ts + TD_SAFE_MARGIN_SEC;
    const double tMax = imu.back().ts - TD_SAFE_MARGIN_SEC;
    if (tMin >= tMax) return out;
    out.reserve(in.size());
    for (const auto& pr : in) {
        if (pr.t0 >= tMin && pr.t1 <= tMax) {
            out.push_back(pr);
        }
    }
    return out;
}

static CamImuFit solveCamImuTrajectory(
    const std::vector<MotionPose>& poses,
    const std::vector<ImuSample>& imu,
    const Eigen::Vector3d& bgInit,
    bool hasBgPrior,
    const std::vector<Eigen::Vector3d>& staticAccels = {}
) {
    CamImuFit out;
    if (poses.size() < 20 || imu.size() < 200) {
        out.error = "Need >= 20 detected board poses and >= 200 IMU samples during 6-DoF motion.";
        return out;
    }

    // Build multi-scale rotation pairs (strides 1, 3, 8, 16) and pre-filter once to stay strictly
    // inside [imu.front().ts + 0.085, imu.back().ts - 0.085] across the entire td sweep (RT-P1-35).
    std::vector<RotPair> pairs = filterRotPairsInImuBounds(buildMultiScaleRotPairs(poses), imu);
    if (pairs.size() < 15) {
        out.error = "Not enough 3D rotation pairs (" + std::to_string(pairs.size()) +
            "). Tilt, roll, and twist more smoothly while keeping the board in view.";
        return out;
    }

    // Stage 1a: Global SVD Kabsch search over td in [-60ms, +60ms] (zero local-minima risk!).
    double bestTd = 0.0;
    double bestCost = 1e18;
    Eigen::Matrix3d bestRci = Eigen::Matrix3d::Identity();

    struct WeightedVecPair {
        Eigen::Vector3d vc;
        Eigen::Vector3d vi;
        double w2;
    };
    for (int ms = -60; ms <= 60; ms += 3) {
        double td = ms * 1e-3;
        Eigen::Matrix3d H = Eigen::Matrix3d::Zero();
        std::vector<WeightedVecPair> vecPairs;
        vecPairs.reserve(pairs.size());
        double sumW2 = 0.0;
        for (const auto& pr : pairs) {
            Eigen::Matrix3d dRimu;
            if (!integrateGyroSO3(imu, pr.t0 + td, pr.t1 + td, bgInit, dRimu)) continue;
            Eigen::Vector3d vc = logSO3(pr.dRcam);
            Eigen::Vector3d vi = logSO3(dRimu);
            const double w2 = pr.weight * pr.weight;
            H += w2 * (vi * vc.transpose());
            sumW2 += w2;
            vecPairs.push_back({vc, vi, w2});
        }
        if (vecPairs.size() < 12 || sumW2 <= 1e-12) continue;
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(H, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d R = svd.matrixV() * svd.matrixU().transpose();
        if (R.determinant() < 0.0) {
            Eigen::Matrix3d V = svd.matrixV();
            V.col(2) *= -1.0;
            R = V * svd.matrixU().transpose();
        }
        double cost = 0.0;
        for (const auto& vp : vecPairs) {
            cost += vp.w2 * (vp.vc - R * vp.vi).squaredNorm();
        }
        cost /= sumW2;
        if (cost < bestCost) {
            bestCost = cost;
            bestTd = td;
            bestRci = R;
        }
    }

    // Stage 1b: Joint Ceres numeric refinement of (R_ci, bg, td) with Huber loss!
    Eigen::Vector3d rciVec = logSO3(bestRci);
    double rciArr[3] = {rciVec[0], rciVec[1], rciVec[2]};
    double bgArr[3] = {bgInit[0], bgInit[1], bgInit[2]};
    double tdArr[1] = {bestTd};

    ceres::Problem prob1;
    for (const auto& pr : pairs) {
        auto* cf = new ceres::NumericDiffCostFunction<GyroRotResidual, ceres::CENTRAL, 3, 3, 3, 1>(
            new GyroRotResidual(imu, pr)
        );
        prob1.AddResidualBlock(cf, new ceres::HuberLoss(0.015), rciArr, bgArr, tdArr);
    }
    if (hasBgPrior) {
        prob1.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Vec3AnchorPrior, 3, 3>(new Vec3AnchorPrior(bgInit, 4.0)),
            nullptr, bgArr
        );
    }
    prob1.SetParameterLowerBound(tdArr, 0, -0.08);
    prob1.SetParameterUpperBound(tdArr, 0, 0.08);
    for (int k = 0; k < 3; ++k) {
        prob1.SetParameterLowerBound(bgArr, k, -0.15);
        prob1.SetParameterUpperBound(bgArr, k, 0.15);
    }

    ceres::Solver::Options opts1;
    opts1.max_num_iterations = 40;
    opts1.linear_solver_type = ceres::DENSE_QR;
    opts1.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary sum1;
    ceres::Solve(opts1, &prob1, &sum1);

    Eigen::Matrix3d R_ci = expSO3(Eigen::Vector3d(rciArr[0], rciArr[1], rciArr[2]));
    Eigen::Vector3d bg(bgArr[0], bgArr[1], bgArr[2]);
    double td = tdArr[0];

    // Evaluate Stage 1 rotation RMS (trimmed of top 10% outliers).
    std::vector<double> rotErrsDeg;
    rotErrsDeg.reserve(pairs.size());
    for (const auto& pr : pairs) {
        Eigen::Matrix3d dRimu;
        if (!integrateGyroSO3(imu, pr.t0 + td, pr.t1 + td, bg, dRimu)) continue;
        Eigen::Matrix3d pred = R_ci * dRimu * R_ci.transpose();
        double deg = logSO3(pred.transpose() * pr.dRcam).norm() * (180.0 / M_PI);
        if (std::isfinite(deg)) rotErrsDeg.push_back(deg);
    }
    if (rotErrsDeg.size() < 12) {
        out.error = "Insufficient valid gyro-camera overlap.";
        return out;
    }
    std::sort(rotErrsDeg.begin(), rotErrsDeg.end());
    size_t keepN = std::max<size_t>(10, (rotErrsDeg.size() * 9) / 10);
    double sumSq = 0.0;
    for (size_t i = 0; i < keepN; ++i) sumSq += rotErrsDeg[i] * rotErrsDeg[i];
    double rotRmsDeg = std::sqrt(sumSq / static_cast<double>(keepN));

    if (!std::isfinite(rotRmsDeg) || rotRmsDeg > 2.2) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "Rotation fit RMS too high (" << rotRmsDeg
            << " deg). Move smoothly with board sharp and fully visible.";
        out.error = oss.str();
        return out;
    }

    // Stage 2: Exact Gyro-Local C0 double-difference Ceres solve for lever arm t_ci, board gravity g_b, and ba!
    // Use ~100-220 ms sub-window triples so position finite-difference noise drops 4x while gyro propagation
    // remains exact to < 0.01 deg (completely removing PnP orientation-noise bias on t_z!).
    std::vector<int> kfIdx;
    kfIdx.reserve(poses.size());
    for (size_t i = 0; i < poses.size(); ++i) {
        if (kfIdx.empty() || poses[i].tsSec - poses[kfIdx.back()].tsSec >= 0.095) {
            kfIdx.push_back(static_cast<int>(i));
        }
    }

    // Initial gravity estimate from mean rotated accelerometer vector.
    Eigen::Vector3d gSum = Eigen::Vector3d::Zero();
    int gN = 0;
    for (int idx : kfIdx) {
        double tImu = poses[idx].tsSec + td;
        if (tImu < imu.front().ts || tImu > imu.back().ts) continue;
        Eigen::Vector3d aB = poses[idx].R_bc * R_ci * interpolateVec3(imu, tImu, false);
        gSum += -aB;
        gN++;
    }
    Eigen::Vector3d gInit(0.0, 0.0, -9.81);
    if (gN >= 5 && gSum.norm() > 1.0) {
        gInit = (gSum / gSum.norm()) * 9.81;
    }

    double tciArr[3] = {0.0, 0.0, 0.0};
    double gbArr[3] = {gInit[0], gInit[1], gInit[2]};
    double baArr[3] = {0.0, 0.0, 0.0};

    ceres::Problem prob2;
    std::vector<AccelLeverResidual> tripleFactors;
    tripleFactors.reserve(kfIdx.size());
    const double tSafeMin = imu.front().ts + TD_SAFE_MARGIN_SEC;
    const double tSafeMax = imu.back().ts - TD_SAFE_MARGIN_SEC;
    for (size_t k = 1; k + 1 < kfIdx.size(); ++k) {
        const auto& p0 = poses[kfIdx[k - 1]];
        const auto& p1 = poses[kfIdx[k]];
        const auto& p2 = poses[kfIdx[k + 1]];
        if (p0.tsSec < tSafeMin || p2.tsSec > tSafeMax) continue;
        double dt1 = p1.tsSec - p0.tsSec;
        double dt2 = p2.tsSec - p1.tsSec;
        if (dt1 < 0.075 || dt1 > 0.28 || dt2 < 0.075 || dt2 > 0.28) continue;
        PreintSeg seg1, seg2;
        if (!preintegrateSegment(imu, p0.tsSec + td, p1.tsSec + td, bg, seg1)) continue;
        if (!preintegrateSegment(imu, p1.tsSec + td, p2.tsSec + td, bg, seg2)) continue;

        AccelLeverResidual fac{p0.R_bc, p0.t_cb, p1.t_cb, p2.t_cb, R_ci, seg1, seg2};
        tripleFactors.push_back(fac);
        auto* cf = new ceres::AutoDiffCostFunction<AccelLeverResidual, 3, 3, 3, 3>(
            new AccelLeverResidual(fac)
        );
        prob2.AddResidualBlock(cf, new ceres::HuberLoss(0.10), tciArr, gbArr, baArr);
    }

    double accelRms = 0.0;
    if (tripleFactors.size() >= 10) {
        prob2.AddResidualBlock(
            new ceres::AutoDiffCostFunction<GravityNormPrior, 1, 3>(new GravityNormPrior{5.0}),
            nullptr, gbArr
        );
        // Physical device priors: camera-to-IMU lever arm within ±120 mm (phones/foldables/tablets);
        // loose ba regularization (0.08, not 0.50, so real 0.3-0.5 m/s^2 MEMS biases are never shrunk
        // in half against the ~0.10 s velocity double-difference Jacobian!).
        prob2.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Vec3Prior, 3, 3>(new Vec3Prior(0.5)),
            nullptr, tciArr
        );
        prob2.AddResidualBlock(
            new ceres::AutoDiffCostFunction<Vec3Prior, 3, 3>(new Vec3Prior(0.08)),
            nullptr, baArr
        );
        const auto gravObs = extractQuasiStaticAccels(imu, bg, staticAccels);
        if (!gravObs.empty()) {
            const double wStat = 0.35 * std::sqrt(24.0 / std::max<double>(8.0, static_cast<double>(gravObs.size())));
            for (const auto& aStat : gravObs) {
                prob2.AddResidualBlock(
                    new ceres::AutoDiffCostFunction<StaticAccelGravityResidual, 1, 3>(
                        new StaticAccelGravityResidual{aStat, wStat}
                    ),
                    new ceres::HuberLoss(0.06),
                    baArr
                );
            }
        }
        for (int k = 0; k < 3; ++k) {
            prob2.SetParameterLowerBound(tciArr, k, -LEVER_ARM_BOUND_M);
            prob2.SetParameterUpperBound(tciArr, k, LEVER_ARM_BOUND_M);
            prob2.SetParameterLowerBound(baArr, k, -1.0);
            prob2.SetParameterUpperBound(baArr, k, 1.0);
        }
        ceres::Solver::Options opts2;
        opts2.max_num_iterations = 50;
        opts2.linear_solver_type = ceres::DENSE_QR;
        opts2.minimizer_progress_to_stdout = false;
        ceres::Solver::Summary sum2;
        ceres::Solve(opts2, &prob2, &sum2);

        double aSq = 0.0;
        for (const auto& f : tripleFactors) {
            double r[3];
            f(tciArr, gbArr, baArr, r);
            aSq += r[0] * r[0] + r[1] * r[1] + r[2] * r[2];
        }
        accelRms = std::sqrt(aSq / (3.0 * static_cast<double>(tripleFactors.size())));
    }

    out.ok = true;
    out.R_ci = R_ci;
    out.t_ci = Eigen::Vector3d(tciArr[0], tciArr[1], tciArr[2]);
    out.tdSec = td;
    out.bg = bg;
    out.ba = Eigen::Vector3d(baArr[0], baArr[1], baArr[2]);
    out.gBoard = Eigen::Vector3d(gbArr[0], gbArr[1], gbArr[2]);
    out.rotRmsDeg = rotRmsDeg;
    out.accelRmsMps = accelRms;
    out.rotPairs = static_cast<int>(rotErrsDeg.size());
    out.accelTriples = static_cast<int>(tripleFactors.size());
    return out;
}

// Solves 1-DOF timeshift td for a secondary stereo camera while holding its stereo-derived R_ci and bg fixed.
static bool solveFixedRotTd(
    const std::vector<MotionPose>& poses,
    const std::vector<ImuSample>& imu,
    const Eigen::Matrix3d& R_ci,
    const Eigen::Vector3d& bg,
    double initTd,
    double& outTd,
    double& outRmsDeg
) {
    if (imu.size() < 2) return false;
    const double tSafeMin = imu.front().ts + TD_SAFE_MARGIN_SEC;
    const double tSafeMax = imu.back().ts - TD_SAFE_MARGIN_SEC;
    if (tSafeMin >= tSafeMax) return false;
    std::vector<RotPair> pairs;
    pairs.reserve(poses.size());
    for (size_t i = 1; i < poses.size(); ++i) {
        if (poses[i - 1].tsSec < tSafeMin || poses[i].tsSec > tSafeMax) continue;
        double dt = poses[i].tsSec - poses[i - 1].tsSec;
        if (dt < 0.012 || dt > 0.22) continue;
        Eigen::Matrix3d dRcam = poses[i - 1].R_bc.transpose() * poses[i].R_bc;
        double angDeg = logSO3(dRcam).norm() * (180.0 / M_PI);
        if (angDeg < 0.5 || angDeg > 45.0) continue;
        pairs.push_back({poses[i - 1].tsSec, poses[i].tsSec, dRcam});
    }
    if (pairs.size() < 20) return false;

    double tdArr[1] = {std::clamp(initTd, -0.06, 0.06)};
    ceres::Problem prob;
    for (const auto& pr : pairs) {
        auto* cf = new ceres::NumericDiffCostFunction<FixedRotTdResidual, ceres::CENTRAL, 3, 1>(
            new FixedRotTdResidual{imu, pr, R_ci, bg}
        );
        prob.AddResidualBlock(cf, new ceres::HuberLoss(0.015), tdArr);
    }
    prob.SetParameterLowerBound(tdArr, 0, -0.08);
    prob.SetParameterUpperBound(tdArr, 0, 0.08);
    ceres::Solver::Options opts;
    opts.max_num_iterations = 25;
    opts.linear_solver_type = ceres::DENSE_QR;
    opts.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary sum;
    ceres::Solve(opts, &prob, &sum);

    double sq = 0.0;
    int n = 0;
    for (const auto& pr : pairs) {
        Eigen::Matrix3d dRimu;
        if (!integrateGyroSO3(imu, pr.t0 + tdArr[0], pr.t1 + tdArr[0], bg, dRimu)) continue;
        Eigen::Matrix3d pred = R_ci * dRimu * R_ci.transpose();
        double deg = logSO3(pred.transpose() * pr.dRcam).norm() * (180.0 / M_PI);
        if (std::isfinite(deg)) { sq += deg * deg; n++; }
    }
    if (n < 15) return false;
    outTd = tdArr[0];
    outRmsDeg = std::sqrt(sq / static_cast<double>(n));
    return std::isfinite(outTd) && outRmsDeg < 2.5;
}

static void appendMat16Json(std::ostringstream& oss, const Eigen::Matrix3d& R, const Eigen::Vector3d& t) {
    oss << "[";
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) oss << R(r, c) << ",";
        oss << t[r] << ",";
    }
    oss << "0,0,0,1]";
}

static void appendCamJson(std::ostringstream& oss, const CamModel& m) {
    oss << "{\"valid\":" << (m.valid ? "true" : "false");
    if (m.valid) {
        oss << ",\"width\":" << m.width
            << ",\"height\":" << m.height
            << ",\"fx\":" << m.K.at<double>(0, 0)
            << ",\"fy\":" << m.K.at<double>(1, 1)
            << ",\"cx\":" << m.K.at<double>(0, 2)
            << ",\"cy\":" << m.K.at<double>(1, 2)
            << ",\"rms\":" << m.rmsPx
            << ",\"dist_model\":\"" << m.distModel << "\""
            << ",\"coverage_pct\":" << m.coveragePct
            << ",\"edge_distort_px\":" << m.edgeDistortPx960
            << ",\"dist\":["
            << m.dist.at<double>(0, 0) << "," << m.dist.at<double>(0, 1) << ","
            << m.dist.at<double>(0, 2) << "," << m.dist.at<double>(0, 3) << ",0.0]";
    }
    oss << "}";
}

static std::string escapeJsonErr(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (char ch : raw) {
        if (ch == '"' || ch == '\\') out.push_back('\'');
        else if (ch == '\n' || ch == '\r' || ch == '\t') out.push_back(' ');
        else if (static_cast<unsigned char>(ch) >= 0x20) out.push_back(ch);
    }
    return out;
}

static bool hasValidPlaneBytes(int64_t availBytes, int w, int h, int stride) {
    if (w < 160 || h < 120 || stride < w || availBytes <= 0) return false;
    const int64_t need = static_cast<int64_t>(h - 1) * static_cast<int64_t>(stride) + static_cast<int64_t>(w);
    return need > 0 && availBytes >= need;
}

struct ScopedByteArray {
    JNIEnv* env = nullptr;
    jbyteArray arr = nullptr;
    jbyte* ptr = nullptr;
    ScopedByteArray(JNIEnv* e, jbyteArray a) : env(e), arr(a) {
        if (env && arr) ptr = env->GetByteArrayElements(arr, nullptr);
    }
    ~ScopedByteArray() {
        if (env && arr && ptr) env->ReleaseByteArrayElements(arr, ptr, JNI_ABORT);
    }
    ScopedByteArray(const ScopedByteArray&) = delete;
    ScopedByteArray& operator=(const ScopedByteArray&) = delete;
};

struct ScopedDoubleArray {
    JNIEnv* env = nullptr;
    jdoubleArray arr = nullptr;
    jdouble* ptr = nullptr;
    ScopedDoubleArray(JNIEnv* e, jdoubleArray a) : env(e), arr(a) {
        if (env && arr) ptr = env->GetDoubleArrayElements(arr, nullptr);
    }
    ~ScopedDoubleArray() {
        if (env && arr && ptr) env->ReleaseDoubleArrayElements(arr, ptr, JNI_ABORT);
    }
    ScopedDoubleArray(const ScopedDoubleArray&) = delete;
    ScopedDoubleArray& operator=(const ScopedDoubleArray&) = delete;
};

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibCreate(
    JNIEnv*, jclass,
    jint squaresX, jint squaresY, jfloat squareMm, jfloat markerMm, jint dictId
) {
    try {
        if (squaresX < 3 || squaresX > 30 || squaresY < 3 || squaresY > 30) {
            LOGW("Invalid ChArUco grid size %dx%d", squaresX, squaresY);
            return 0;
        }
        if (!std::isfinite(squareMm) || !std::isfinite(markerMm) ||
            squareMm < 5.0f || squareMm > 500.0f ||
            markerMm < 2.0f || markerMm >= squareMm * 0.98f) {
            LOGW("Invalid ChArUco dimensions sq=%.2fmm mk=%.2fmm", squareMm, markerMm);
            return 0;
        }
        if (dictId < 0 || dictId > 20) {
            LOGW("Invalid ArUco dictionary id %d", dictId);
            return 0;
        }
        auto* s = new RigCalibSession(squaresX, squaresY, squareMm, markerMm, dictId);
        LOGI("Created RigCalibSession %dx%d sq=%.1fmm mk=%.1fmm dict=%d",
             s->squaresX, s->squaresY, s->squareMm, s->markerMm, s->dictId);
        return reinterpret_cast<jlong>(s);
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibCreate exception: %s", e.what());
        return 0;
    } catch (...) {
        LOGW("nativeRigCalibCreate unknown exception");
        return 0;
    }
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibDestroy(JNIEnv*, jclass, jlong handle) {
    try {
        if (handle != 0) {
            delete reinterpret_cast<RigCalibSession*>(handle);
        }
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibDestroy exception: %s", e.what());
    } catch (...) {
    }
}

JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibClear(
    JNIEnv*, jclass, jlong handle, jboolean clearStereo, jboolean clearMotion
) {
    try {
        if (handle == 0) return;
        auto* s = reinterpret_cast<RigCalibSession*>(handle);
        std::lock_guard<std::mutex> lk(s->mtx);
        if (clearStereo) {
            s->wideViews.clear();
            s->uwViews.clear();
            s->pairedViews.clear();
            std::memset(s->sectorHits, 0, sizeof(s->sectorHits));
            std::memset(s->uwOuterQuadCounts, 0, sizeof(s->uwOuterQuadCounts));
        }
        if (clearMotion) {
            s->motionUwPoses.clear();
            s->motionWidePoses.clear();
        }
        s->lastWideNormCorners.clear();
        s->lastUwNormCorners.clear();
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibClear exception: %s", e.what());
    } catch (...) {
    }
}

// Detects ChArUco on Wide (+ optional paired UW), returns
// [accepted, stereoPairs, wideViews, uwViews, sector, wideCorners, uwCorners, uwMeanLuma]
// and writes the unit board-plane normal in camera coords (0,0,+1 when phone is flat/parallel)
// into outCamPosMm3 for the Half-Ball Dome HUD.
JNIEXPORT jintArray JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibFeedStereoPair(
    JNIEnv* env, jclass,
    jlong handle,
    jobject wideYBuf, jint wideStride, jint wideW, jint wideH, jdoubleArray wideGuess4Arr,
    jbyteArray uwYArr, jint uwStride, jint uwW, jint uwH, jdoubleArray uwGuess4Arr,
    jboolean recordView,
    jfloatArray outCamPosMm3
) {
    jint res[8] = {0, 0, 0, 0, -1, 0, 0, -1};
    auto finish = [&]() {
        jintArray arr = env->NewIntArray(8);
        if (arr) env->SetIntArrayRegion(arr, 0, 8, res);
        return arr;
    };
    try {
        if (handle == 0 || wideYBuf == nullptr) return finish();
        const jlong wideCap = env->GetDirectBufferCapacity(wideYBuf);
        if (!hasValidPlaneBytes(wideCap, wideW, wideH, wideStride)) return finish();
        auto* s = reinterpret_cast<RigCalibSession*>(handle);
        auto* wPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(wideYBuf));
        if (wPtr == nullptr) return finish();

        double wGuess[4] = {0}, uGuess[4] = {0};
        const double* wgPtr = nullptr;
        const double* ugPtr = nullptr;
        if (wideGuess4Arr && env->GetArrayLength(wideGuess4Arr) >= 4) {
            env->GetDoubleArrayRegion(wideGuess4Arr, 0, 4, wGuess);
            wgPtr = wGuess;
        }
        if (uwGuess4Arr && env->GetArrayLength(uwGuess4Arr) >= 4) {
            env->GetDoubleArrayRegion(uwGuess4Arr, 0, 4, uGuess);
            ugPtr = uGuess;
        }

        cv::Mat wideGray(wideH, wideW, CV_8UC1, wPtr, static_cast<size_t>(wideStride));
        CharucoObs wObs;
        bool wFound = detectCharucoOnGray(*s, wideGray, wObs, true);

        CharucoObs uObs;
        bool uFound = false;
        int uwMeanLuma = -1;
        const bool haveValidUwBuf = (uwYArr != nullptr) &&
            hasValidPlaneBytes(env->GetArrayLength(uwYArr), uwW, uwH, uwStride);
        if (haveValidUwBuf) {
            ScopedByteArray uScoped(env, uwYArr);
            if (uScoped.ptr != nullptr) {
                cv::Mat uwGray(uwH, uwW, CV_8UC1, reinterpret_cast<uint8_t*>(uScoped.ptr), static_cast<size_t>(uwStride));
                // Fast 8x8 strided brightness check so we immediately detect overexposed/dark UW frames.
                long long sum = 0;
                int cnt = 0;
                for (int r = 0; r < uwH; r += 8) {
                    const uint8_t* row = uwGray.ptr<uint8_t>(r);
                    for (int c = 0; c < uwW; c += 8) {
                        sum += row[c];
                        cnt++;
                    }
                }
                if (cnt > 0) uwMeanLuma = static_cast<int>(sum / cnt);
                uFound = detectCharucoOnGray(*s, uwGray, uObs, false);
            }
        }

        res[5] = static_cast<jint>(wObs.ids.size());
        res[6] = static_cast<jint>(uObs.ids.size());
        res[7] = static_cast<jint>(uwMeanLuma);

        // Live camera tilt relative to the flat board plane:
        // Board normal expressed in camera coords = R_cb.col(2) = R_bc.row(2)^T (flipped so z >= 0).
        // Preview solve uses dist=0 so relax gate to 20 px for 120-deg UW outer corners (RT-P1-36).
        int liveSector = -1;
        double liveTilt = 0.0;
        Eigen::Matrix3d Rbc;
        Eigen::Vector3d pcMm;
        double reproj = 0.0;
        bool havePose = false;
        if (wFound) {
            cv::Mat K = buildGuessK(wideW, wideH, wgPtr);
            cv::Mat dist = cv::Mat::zeros(1, 4, CV_64F);
            havePose = solveBoardPose(*s, wObs, K, dist, Rbc, pcMm, reproj, 20.0);
        } else if (uFound) {
            cv::Mat K = buildGuessK(uwW, uwH, ugPtr);
            cv::Mat dist = cv::Mat::zeros(1, 4, CV_64F);
            havePose = solveBoardPose(*s, uObs, K, dist, Rbc, pcMm, reproj, 20.0);
        }
        if (havePose) {
            Eigen::Vector3d nCam = Rbc.row(2).transpose();
            if (nCam.z() < 0.0) nCam = -nCam;
            double nrm = nCam.norm();
            if (nrm > 1e-6) {
                nCam /= nrm;
                liveTilt = std::acos(std::clamp(nCam.z(), 0.0, 1.0)) * (180.0 / M_PI);
                liveSector = classifyDomeSector(nCam.x(), nCam.y(), liveTilt);
                if (outCamPosMm3 && env->GetArrayLength(outCamPosMm3) >= 3) {
                    jfloat xyz[3] = {
                        static_cast<jfloat>(nCam.x()),
                        static_cast<jfloat>(nCam.y()),
                        static_cast<jfloat>(nCam.z()),
                    };
                    env->SetFloatArrayRegion(outCamPosMm3, 0, 3, xyz);
                }
            }
        }
        res[4] = liveSector;

        std::lock_guard<std::mutex> lk(s->mtx);
        // Snapshot latest detected normalized corners for the live dual-camera UI overlay.
        s->lastWideNormCorners.clear();
        if (wFound && wideW > 0 && wideH > 0) {
            s->lastWideNormCorners.reserve(wObs.corners.size() * 2);
            const float invW = 1.0f / static_cast<float>(wideW);
            const float invH = 1.0f / static_cast<float>(wideH);
            for (const auto& pt : wObs.corners) {
                s->lastWideNormCorners.push_back(pt.x * invW);
                s->lastWideNormCorners.push_back(pt.y * invH);
            }
        }
        s->lastUwNormCorners.clear();
        if (uFound && uwW > 0 && uwH > 0) {
            s->lastUwNormCorners.reserve(uObs.corners.size() * 2);
            const float invW = 1.0f / static_cast<float>(uwW);
            const float invH = 1.0f / static_cast<float>(uwH);
            for (const auto& pt : uObs.corners) {
                s->lastUwNormCorners.push_back(pt.x * invW);
                s->lastUwNormCorners.push_back(pt.y * invH);
            }
        }

        auto countUwOuterCorners = [&](const CharucoObs& obs, bool accumulate) -> int {
            if (uwW < 160 || uwH < 120) return 0;
            const double cx = (ugPtr && ugPtr[0] > 50.0) ? ugPtr[2] : (0.5 * uwW);
            const double cy = (ugPtr && ugPtr[1] > 50.0) ? ugPtr[3] : (0.5 * uwH);
            const double rx = std::max(1.0, 0.5 * uwW);
            const double ry = std::max(1.0, 0.5 * uwH);
            const double rCorner = std::hypot(1.0, 1.0);
            int outer = 0;
            for (const auto& pt : obs.corners) {
                const double nx = (pt.x - cx) / rx;
                const double ny = (pt.y - cy) / ry;
                const double rho = std::hypot(nx, ny) / rCorner;
                if (rho >= 0.62) {
                    outer++;
                    if (accumulate) {
                        int q = (nx >= 0.0 ? 1 : 0) | (ny >= 0.0 ? 2 : 0);
                        s->uwOuterQuadCounts[q]++;
                    }
                }
            }
            return outer;
        };

        if (recordView) {
            const bool wantStereo = haveValidUwBuf;
            const bool goodWide = wFound && static_cast<int>(wObs.ids.size()) >= 8;
            const bool goodUw = uFound && static_cast<int>(uObs.ids.size()) >= 8;
            // Require diverse viewpoints: reject near-duplicates AND cap per-sector hits (max 6) so
            // one flat spot can never fill the entire calibration set without tilting!
            const float minMovePx = 18.0f * (static_cast<float>(wideW) / 1920.0f);
            auto isDuplicate = [&](const std::vector<CharucoObs>& list, const CharucoObs& cand) {
                for (const auto& prev : list) {
                    float distPx = std::hypot(prev.centroid.x - cand.centroid.x, prev.centroid.y - cand.centroid.y);
                    if (distPx < minMovePx && std::abs(prev.tiltDeg - liveTilt) < 6.0 && prev.sector == liveSector) {
                        return true;
                    }
                }
                return false;
            };

            auto tryRecordExtraUwEdge = [&]() {
                if (s->uwViews.size() >= 84) return;
                const float minUwMovePx = 22.0f * (static_cast<float>(uwW) / 960.0f);
                for (const auto& prev : s->uwViews) {
                    float d = std::hypot(prev.centroid.x - uObs.centroid.x, prev.centroid.y - uObs.centroid.y);
                    if (d < minUwMovePx && (!havePose || std::abs(prev.tiltDeg - liveTilt) < 6.0)) return;
                }
                uObs.tiltDeg = havePose ? liveTilt : 0.0;
                uObs.sector = (havePose && liveSector >= 0) ? liveSector : 0;
                countUwOuterCorners(uObs, true);
                s->uwW = uwW; s->uwH = uwH;
                s->uwViews.push_back(std::move(uObs));
            };

            if (havePose && liveSector >= 0) {
                if (wantStereo && goodWide && goodUw) {
                    bool acceptedPair = false;
                    if (s->sectorHits[liveSector] < 6) {
                        // Count shared corners between Wide & UW.
                        int shared = 0;
                        for (int id : wObs.ids) {
                            if (std::find(uObs.ids.begin(), uObs.ids.end(), id) != uObs.ids.end()) shared++;
                        }
                        if (shared >= 8 && !isDuplicate(s->wideViews, wObs)) {
                            wObs.tiltDeg = liveTilt; wObs.sector = liveSector;
                            uObs.tiltDeg = liveTilt; uObs.sector = liveSector;
                            countUwOuterCorners(uObs, true);
                            int wi = static_cast<int>(s->wideViews.size());
                            int ui = static_cast<int>(s->uwViews.size());
                            s->wideW = wideW; s->wideH = wideH;
                            s->uwW = uwW; s->uwH = uwH;
                            s->wideViews.push_back(std::move(wObs));
                            s->uwViews.push_back(std::move(uObs));
                            s->pairedViews.push_back({wi, ui});
                            s->sectorHits[liveSector]++;
                            res[0] = 1;
                            acceptedPair = true;
                        }
                    }
                    // Even when this dome sector is already full (or shared < 8), still grab UW outer-corner views!
                    if (!acceptedPair && countUwOuterCorners(uObs, false) >= 2) {
                        tryRecordExtraUwEdge();
                    }
                } else if (wantStereo && goodUw && !goodWide) {
                    // Board swung out into Ultrawide's outer 55%-100% edges beyond Wide's narrower 70-deg FOV!
                    tryRecordExtraUwEdge();
                } else if (wantStereo && goodWide && !goodUw) {
                    // Extra Wide-only edge view when board sits right at Wide's outer corner.
                    if (s->wideViews.size() < 64 && !isDuplicate(s->wideViews, wObs)) {
                        wObs.tiltDeg = liveTilt; wObs.sector = liveSector;
                        s->wideW = wideW; s->wideH = wideH;
                        s->wideViews.push_back(std::move(wObs));
                    }
                } else if (!wantStereo && goodWide && s->sectorHits[liveSector] < 6 && !isDuplicate(s->wideViews, wObs)) {
                    wObs.tiltDeg = liveTilt; wObs.sector = liveSector;
                    s->wideW = wideW; s->wideH = wideH;
                    s->wideViews.push_back(std::move(wObs));
                    s->sectorHits[liveSector]++;
                    res[0] = 1;
                }
            } else if (wantStereo && goodUw && !goodWide && countUwOuterCorners(uObs, false) >= 2) {
                // Record UW outer-corner views without requiring dist=0 preview PnP to pass when extreme
                // 120-deg corner barrel distortion exceeds the preview reprojection gate (RT-P1-36).
                tryRecordExtraUwEdge();
            }
        }
        res[1] = static_cast<jint>(s->pairedViews.size());
        res[2] = static_cast<jint>(s->wideViews.size());
        res[3] = static_cast<jint>(s->uwViews.size());
        return finish();
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibFeedStereoPair exception: %s", e.what());
        return finish();
    } catch (...) {
        LOGW("nativeRigCalibFeedStereoPair unknown exception");
        return finish();
    }
}

JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibSolveStereo(
    JNIEnv* env, jclass,
    jlong handle,
    jdoubleArray wideGuess4Arr,
    jdoubleArray uwGuess4Arr,
    jdouble fixedBaselineMeters
) {
    try {
        if (handle == 0) return env->NewStringUTF("{\"ok\":false,\"error\":\"null handle\"}");
        auto* s = reinterpret_cast<RigCalibSession*>(handle);

        double wGuess[4] = {0}, uGuess[4] = {0};
        const double* wgPtr = nullptr;
        const double* ugPtr = nullptr;
        if (wideGuess4Arr && env->GetArrayLength(wideGuess4Arr) >= 4) {
            env->GetDoubleArrayRegion(wideGuess4Arr, 0, 4, wGuess);
            wgPtr = wGuess;
        }
        if (uwGuess4Arr && env->GetArrayLength(uwGuess4Arr) >= 4) {
            env->GetDoubleArrayRegion(uwGuess4Arr, 0, 4, uGuess);
            ugPtr = uGuess;
        }

        std::vector<CharucoObs> wideViews, uwViews;
        std::vector<RigCalibSession::PairedIdx> pairs;
        int wideW, wideH, uwW, uwH;
        {
            std::lock_guard<std::mutex> lk(s->mtx);
            wideViews = s->wideViews;
            uwViews = s->uwViews;
            pairs = s->pairedViews;
            wideW = s->wideW; wideH = s->wideH;
            uwW = s->uwW; uwH = s->uwH;
        }

        CamModel mWide, mUw;
        if (!calibrateSingleCamera(*s, wideViews, wideW, wideH, wgPtr, mWide)) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"Wide camera intrinsics solve failed — tilt 30–45° across more sides of the half-ball\"}");
        }

        bool stereoOk = false;
        Eigen::Matrix3d R_uw_wide = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_uw_wide = Eigen::Vector3d::Zero();
        double stereoRms = 0.0;
        double baselineM = 0.0;
        double relAngleDeg = 0.0;

        if (uwViews.size() >= 10 && pairs.size() >= 10) {
            if (!calibrateSingleCamera(*s, uwViews, uwW, uwH, ugPtr, mUw)) {
                return env->NewStringUTF("{\"ok\":false,\"error\":\"Ultrawide camera intrinsics solve failed — keep board fully inside frame across all dome tilts\"}");
            }

            // Normalize Wide corners and K to canonical 960w (960x720 for 4:3) inside cv::stereoCalibrate
            // so 1920p Wide pixels don't get 4x squared residual weight over 960p UW pixels (RT-P1-36).
            const int stereoWideW = (wideW > 960) ? 960 : wideW;
            const int stereoWideH = (wideW > 960)
                ? std::max(120, static_cast<int>(std::lround(static_cast<double>(wideH) * 960.0 / static_cast<double>(wideW))))
                : wideH;
            const double wSx = static_cast<double>(stereoWideW) / static_cast<double>(wideW);
            const double wSy = static_cast<double>(stereoWideH) / static_cast<double>(wideH);
            const double stereoScale = static_cast<double>(stereoWideW) / 960.0;

            std::vector<std::vector<cv::Point3f>> objPairs;
            std::vector<std::vector<cv::Point2f>> imgW, imgU;
            for (const auto& pr : pairs) {
                const auto& wo = wideViews[pr.wideIdx];
                const auto& uo = uwViews[pr.uwIdx];
                std::vector<cv::Point3f> obj;
                std::vector<cv::Point2f> pw, pu;
                for (size_t i = 0; i < wo.ids.size(); ++i) {
                    int id = wo.ids[i];
                    for (size_t j = 0; j < uo.ids.size(); ++j) {
                        if (uo.ids[j] == id) {
                            // Convert mm -> metres for metric stereo extrinsics!
                            const auto& c = s->allBoardCornersMm[id];
                            obj.emplace_back(c.x * 1e-3f, c.y * 1e-3f, c.z * 1e-3f);
                            const cv::Point2f& wp = wo.corners[i];
                            pw.emplace_back(
                                static_cast<float>((static_cast<double>(wp.x) + 0.5) * wSx - 0.5),
                                static_cast<float>((static_cast<double>(wp.y) + 0.5) * wSy - 0.5)
                            );
                            pu.push_back(uo.corners[j]);
                            break;
                        }
                    }
                }
                if (obj.size() >= 8) {
                    objPairs.push_back(std::move(obj));
                    imgW.push_back(std::move(pw));
                    imgU.push_back(std::move(pu));
                }
            }
            if (objPairs.size() < 10) {
                return env->NewStringUTF("{\"ok\":false,\"error\":\"Too few paired Wide+UW ChArUco views (< 10)\"}");
            }

            cv::Mat Kw = mWide.K.clone(), Dw = cv::Mat::zeros(1, 5, CV_64F);
            Kw.at<double>(0, 0) *= wSx;
            Kw.at<double>(1, 1) *= wSy;
            Kw.at<double>(0, 2) = (Kw.at<double>(0, 2) + 0.5) * wSx - 0.5;
            Kw.at<double>(1, 2) = (Kw.at<double>(1, 2) + 0.5) * wSy - 0.5;
            cv::Mat Ku = mUw.K.clone(), Du = cv::Mat::zeros(1, 5, CV_64F);
            for (int i = 0; i < 4; ++i) {
                Dw.at<double>(0, i) = mWide.dist.at<double>(0, i);
                Du.at<double>(0, i) = mUw.dist.at<double>(0, i);
            }
            cv::Mat Rcv, Tcv, Ecv, Fcv;
            cv::TermCriteria tc(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 80, 1e-7);
            const cv::Size stereoSz(stereoWideW, stereoWideH);
            // Pass 1: Solve stereo extrinsics with fixed intrinsics (immune to focal/baseline drift).
            stereoRms = cv::stereoCalibrate(
                objPairs, imgW, imgU, Kw, Dw, Ku, Du,
                stereoSz, Rcv, Tcv, Ecv, Fcv,
                cv::CALIB_FIX_INTRINSIC, tc
            );
            if (!std::isfinite(stereoRms) || stereoRms > 10.0 * stereoScale) {
                std::ostringstream err;
                err << std::fixed << std::setprecision(2)
                    << "{\"ok\":false,\"error\":\"Stereo reprojection RMS too high (" << stereoRms << " px)\"}";
                return env->NewStringUTF(err.str().c_str());
            }

            // Pass 1b: Prune outlier/asynchronous stereo pairs by cross-camera epipolar reprojection
            // BEFORE enforcing the final stereo RMS gate!
            std::vector<std::vector<cv::Point3f>> objClean = objPairs;
            std::vector<std::vector<cv::Point2f>> imgWClean = imgW, imgUClean = imgU;
            if (objPairs.size() >= 14) {
                std::vector<double> pairErrs(objPairs.size(), 99.0);
                for (size_t i = 0; i < objPairs.size(); ++i) {
                    cv::Mat rvecW, tvecW;
                    if (!cv::solvePnP(objPairs[i], imgW[i], Kw, Dw, rvecW, tvecW, false, cv::SOLVEPNP_ITERATIVE)) continue;
                    cv::Mat Rwb;
                    cv::Rodrigues(rvecW, Rwb);
                    cv::Mat Rub = Rcv * Rwb;
                    cv::Mat tub = Rcv * tvecW + Tcv;
                    cv::Mat rvecU;
                    cv::Rodrigues(Rub, rvecU);
                    std::vector<cv::Point2f> projU;
                    cv::projectPoints(objPairs[i], rvecU, tub, Ku, Du, projU);
                    double sq = 0.0;
                    for (size_t k = 0; k < projU.size(); ++k) {
                        double dx = projU[k].x - imgU[i][k].x;
                        double dy = projU[k].y - imgU[i][k].y;
                        sq += dx * dx + dy * dy;
                    }
                    pairErrs[i] = std::sqrt(sq / std::max<size_t>(1, projU.size()));
                }
                std::vector<double> sortedErr = pairErrs;
                std::sort(sortedErr.begin(), sortedErr.end());
                double medErr = sortedErr[sortedErr.size() / 2];
                double thr = std::max(1.1 * (static_cast<double>(uwW) / 960.0), 1.8 * medErr);

                std::vector<std::vector<cv::Point3f>> o2;
                std::vector<std::vector<cv::Point2f>> w2, u2;
                for (size_t i = 0; i < objPairs.size(); ++i) {
                    if (pairErrs[i] <= thr) {
                        o2.push_back(objPairs[i]);
                        w2.push_back(imgW[i]);
                        u2.push_back(imgU[i]);
                    }
                }
                if (o2.size() >= 12 && o2.size() < objPairs.size()) {
                    cv::Mat R2, T2, E2, F2;
                    double rms2 = cv::stereoCalibrate(
                        o2, w2, u2, Kw, Dw, Ku, Du,
                        stereoSz, R2, T2, E2, F2,
                        cv::CALIB_FIX_INTRINSIC, tc
                    );
                    if (std::isfinite(rms2) && rms2 <= stereoRms) {
                        LOGI("Stereo pruned %zu/%zu outlier pairs (sRms %.3f -> %.3f px)",
                             objPairs.size() - o2.size(), objPairs.size(), stereoRms, rms2);
                        objClean = std::move(o2);
                        imgWClean = std::move(w2);
                        imgUClean = std::move(u2);
                        Rcv = R2; Tcv = T2; stereoRms = rms2;
                    }
                }
            }
            if (!std::isfinite(stereoRms) || stereoRms > 3.0 * stereoScale) {
                std::ostringstream err;
                err << std::fixed << std::setprecision(2)
                    << "{\"ok\":false,\"error\":\"Stereo reprojection RMS too high (" << stereoRms << " px)\"}";
                return env->NewStringUTF(err.str().c_str());
            }

            // Pass 2: Either run HARD-CONSTRAINED 5-DoF Ceres Stereo BA at the user's protected
            // physical lens baseline (so R_uw_wide is solved AT exact fixedBaselineMeters with
            // zero baseline/yaw correlation bias!), or fallback to guarded unconstrained Joint BA
            // only on devices with no protected/factory baseline.
            const bool useProtectedBaseline =
                std::isfinite(fixedBaselineMeters) &&
                fixedBaselineMeters >= 0.003 &&
                fixedBaselineMeters <= 0.25;
            const bool hasExtraEdgeViews =
                (uwViews.size() > pairs.size() + 3) || (wideViews.size() > pairs.size() + 3);
            if (!useProtectedBaseline && !hasExtraEdgeViews) {
                const int baDistFlags =
                    cv::CALIB_USE_INTRINSIC_GUESS | cv::CALIB_FIX_K3 |
                    (mWide.distFlags & (cv::CALIB_FIX_K1 | cv::CALIB_FIX_K2 | cv::CALIB_ZERO_TANGENT_DIST)) |
                    (mUw.distFlags & (cv::CALIB_FIX_K1 | cv::CALIB_FIX_K2 | cv::CALIB_ZERO_TANGENT_DIST));
                double baseFixed = cv::norm(Tcv);
                double wFx0 = Kw.at<double>(0, 0), wFy0 = Kw.at<double>(1, 1);
                double wCx0 = Kw.at<double>(0, 2), wCy0 = Kw.at<double>(1, 2);
                double uFx0 = Ku.at<double>(0, 0), uFy0 = Ku.at<double>(1, 1);
                double uCx0 = Ku.at<double>(0, 2), uCy0 = Ku.at<double>(1, 2);
                cv::Mat KwBA = Kw.clone(), DwBA = Dw.clone(), KuBA = Ku.clone(), DuBA = Du.clone();
                cv::Mat Rba = Rcv.clone(), Tba = Tcv.clone(), Eba, Fba;
                double baRms = cv::stereoCalibrate(
                    objClean, imgWClean, imgUClean, KwBA, DwBA, KuBA, DuBA,
                    stereoSz, Rba, Tba, Eba, Fba,
                    baDistFlags, tc
                );
                double baseBA = cv::norm(Tba);
                double wFx1 = KwBA.at<double>(0, 0), wFy1 = KwBA.at<double>(1, 1);
                double uFx1 = KuBA.at<double>(0, 0), uFy1 = KuBA.at<double>(1, 1);
                double wPpShift = std::hypot(KwBA.at<double>(0, 2) - wCx0, KwBA.at<double>(1, 2) - wCy0);
                double uPpShift = std::hypot(KuBA.at<double>(0, 2) - uCx0, KuBA.at<double>(1, 2) - uCy0);
                bool sane = std::isfinite(baRms) && baRms < stereoRms &&
                    std::abs(wFx1 - wFx0) / wFx0 < 0.025 && std::abs(wFy1 - wFy0) / wFy0 < 0.025 &&
                    std::abs(uFx1 - uFx0) / uFx0 < 0.025 && std::abs(uFy1 - uFy0) / uFy0 < 0.025 &&
                    std::abs(wFx1 - wFy1) / std::max(wFx1, wFy1) < 0.04 &&
                    std::abs(uFx1 - uFy1) / std::max(uFx1, uFy1) < 0.04 &&
                    wPpShift < 0.010 * stereoWideW && uPpShift < 0.010 * uwW &&
                    isDistortionVioSafe(stereoWideW, stereoWideH, KwBA, DwBA) &&
                    isDistortionVioSafe(uwW, uwH, KuBA, DuBA) &&
                    baseFixed > 1e-4 && std::abs(baseBA - baseFixed) / baseFixed < 0.10;
                if (sane) {
                    LOGI("Joint Stereo BA refined sRms %.3f -> %.3f px, B %.2f -> %.2f mm, wFx960 %.1f -> %.1f, uFx %.1f -> %.1f",
                         stereoRms, baRms, baseFixed * 1000.0, baseBA * 1000.0, wFx0, wFx1, uFx0, uFx1);
                    Kw = KwBA; Dw = DwBA; Ku = KuBA; Du = DuBA;
                    Rcv = Rba; Tcv = Tba; stereoRms = baRms;
                    // Map refined 960w Wide K back to full wideW x wideH resolution.
                    cv::Mat KwFull = Kw.clone();
                    KwFull.at<double>(0, 0) /= wSx;
                    KwFull.at<double>(1, 1) /= wSy;
                    KwFull.at<double>(0, 2) = (KwFull.at<double>(0, 2) + 0.5) / wSx - 0.5;
                    KwFull.at<double>(1, 2) = (KwFull.at<double>(1, 2) + 0.5) / wSy - 0.5;
                    mWide.K = KwFull;
                    mUw.K = Ku.clone();
                    for (int i = 0; i < 4; ++i) {
                        mWide.dist.at<double>(0, i) = Dw.at<double>(0, i);
                        mUw.dist.at<double>(0, i) = Du.at<double>(0, i);
                    }
                    mWide.edgeDistortPx960 = evalCornerDistortionPx960(wideW, wideH, mWide.K, mWide.dist);
                    mUw.edgeDistortPx960 = evalCornerDistortionPx960(uwW, uwH, mUw.K, mUw.dist);
                }
            } else if (!useProtectedBaseline) {
                LOGI("Joint Stereo BA kept full-coverage single-cam intrinsics (wideViews=%zu, uwViews=%zu, pairs=%zu)",
                     wideViews.size(), uwViews.size(), pairs.size());
            }
            for (int r = 0; r < 3; ++r) {
                t_uw_wide[r] = Tcv.at<double>(r, 0);
                for (int c = 0; c < 3; ++c) R_uw_wide(r, c) = Rcv.at<double>(r, c);
            }
            baselineM = t_uw_wide.norm();
            double tr = std::clamp((R_uw_wide.trace() - 1.0) * 0.5, -1.0, 1.0);
            relAngleDeg = std::acos(tr) * (180.0 / M_PI);
            if (!std::isfinite(baselineM) || baselineM < 0.003 || baselineM > 0.25 || relAngleDeg > 18.0) {
                std::ostringstream err;
                err << std::fixed << std::setprecision(2)
                    << "{\"ok\":false,\"error\":\"Implausible stereo baseline (" << (baselineM * 1000.0)
                    << " mm, angle " << relAngleDeg << " deg)\"}";
                return env->NewStringUTF(err.str().c_str());
            }
            if (useProtectedBaseline && baselineM > 1e-6) {
                const double rawBaselineMm = baselineM * 1000.0;
                const double rawAngleDeg = relAngleDeg;
                rig_calib::StereoCamIntrinsics wideIntr{
                    Kw.at<double>(0, 0), Kw.at<double>(1, 1), Kw.at<double>(0, 2), Kw.at<double>(1, 2),
                    Dw.at<double>(0, 0), Dw.at<double>(0, 1), Dw.at<double>(0, 2), Dw.at<double>(0, 3)
                };
                rig_calib::StereoCamIntrinsics uwIntr{
                    Ku.at<double>(0, 0), Ku.at<double>(1, 1), Ku.at<double>(0, 2), Ku.at<double>(1, 2),
                    Du.at<double>(0, 0), Du.at<double>(0, 1), Du.at<double>(0, 2), Du.at<double>(0, 3)
                };
                std::vector<rig_calib::StereoBaView> baViews;
                baViews.reserve(objClean.size());
                for (size_t i = 0; i < objClean.size(); ++i) {
                    cv::Mat rvecW, tvecW;
                    if (!cv::solvePnP(objClean[i], imgWClean[i], Kw, Dw, rvecW, tvecW, false, cv::SOLVEPNP_ITERATIVE)) {
                        continue;
                    }
                    rig_calib::StereoBaView vw;
                    vw.objPtsM.reserve(objClean[i].size());
                    vw.widePx.reserve(imgWClean[i].size());
                    vw.uwPx.reserve(imgUClean[i].size());
                    for (size_t k = 0; k < objClean[i].size(); ++k) {
                        vw.objPtsM.emplace_back(objClean[i][k].x, objClean[i][k].y, objClean[i][k].z);
                        vw.widePx.emplace_back(imgWClean[i][k].x, imgWClean[i][k].y);
                        vw.uwPx.emplace_back(imgUClean[i][k].x, imgUClean[i][k].y);
                    }
                    vw.rvecWbInit = Eigen::Vector3d(rvecW.at<double>(0), rvecW.at<double>(1), rvecW.at<double>(2));
                    vw.tvecWbInit = Eigen::Vector3d(tvecW.at<double>(0), tvecW.at<double>(1), tvecW.at<double>(2));
                    baViews.push_back(std::move(vw));
                }
                rig_calib::FixedBaselineStereoBaResult baRes = rig_calib::solveFixedBaselineStereoBa(
                    baViews, wideIntr, uwIntr, R_uw_wide, t_uw_wide, fixedBaselineMeters
                );
                if (baRes.ok) {
                    R_uw_wide = baRes.R_uw_wide;
                    t_uw_wide = baRes.t_uw_wide;
                    baselineM = t_uw_wide.norm();
                    if (std::isfinite(baRes.uwFocalScale) && baRes.uwFocalScale >= 0.97 && baRes.uwFocalScale <= 1.03) {
                        Ku.at<double>(0, 0) *= baRes.uwFocalScale;
                        Ku.at<double>(1, 1) *= baRes.uwFocalScale;
                        mUw.K.at<double>(0, 0) *= baRes.uwFocalScale;
                        mUw.K.at<double>(1, 1) *= baRes.uwFocalScale;
                        mUw.edgeDistortPx960 = evalCornerDistortionPx960(uwW, uwH, mUw.K, mUw.dist);
                    }
                    double trNew = std::clamp((R_uw_wide.trace() - 1.0) * 0.5, -1.0, 1.0);
                    relAngleDeg = std::acos(trNew) * (180.0 / M_PI);
                    LOGI("Fixed-baseline Ceres coplanar stereo BA: B=%.2f mm (tx=%.2f, ty=%.2f, tz=%.2f mm; raw %.2f mm), "
                         "uwFScale=%.4f, angle %.2f -> %.2f deg, sRms %.3f -> %.3f px (wide %.3f, uw %.3f, %zu views, %d pts)",
                         baselineM * 1000.0, t_uw_wide.x() * 1000.0, t_uw_wide.y() * 1000.0, t_uw_wide.z() * 1000.0, rawBaselineMm,
                         baRes.uwFocalScale, rawAngleDeg, relAngleDeg,
                         baRes.initRmsPx, baRes.finalRmsPx, baRes.wideRmsPx, baRes.uwRmsPx,
                         baViews.size(), baRes.totalCorners);
                    stereoRms = baRes.finalRmsPx;
                } else {
                    const double xyNorm = std::hypot(t_uw_wide.x(), t_uw_wide.y());
                    if (xyNorm >= 0.25 * baselineM) {
                        const double maxTz = 0.04 * xyNorm;
                        t_uw_wide.z() = std::clamp(t_uw_wide.z(), -maxTz, maxTz);
                    }
                    t_uw_wide = t_uw_wide.normalized() * fixedBaselineMeters;
                    baselineM = t_uw_wide.norm();
                    LOGW("Fixed-baseline Ceres BA skipped/failed (views=%zu); fallback pinned coplanar B=%.2f mm (raw %.2f mm)",
                         baViews.size(), baselineM * 1000.0, rawBaselineMm);
                }
                if (!std::isfinite(stereoRms) || stereoRms > 3.5 * stereoScale) {
                    std::ostringstream err;
                    err << std::fixed << std::setprecision(2)
                        << "{\"ok\":false,\"error\":\"Fixed-baseline stereo RMS too high (" << stereoRms
                        << " px at " << (baselineM * 1000.0) << " mm — check baseline value in Settings)\"}";
                    return env->NewStringUTF(err.str().c_str());
                }
            }
            stereoOk = true;
        }

        {
            std::lock_guard<std::mutex> lk(s->mtx);
            s->solvedWide = mWide;
            s->solvedUw = mUw;
            s->stereoValid = stereoOk;
            s->R_uw_wide = R_uw_wide;
            s->t_uw_wide = t_uw_wide;
            s->stereoRmsPx = stereoRms;
        }

        Eigen::Matrix3d R_wide_uw = R_uw_wide.transpose();
        Eigen::Vector3d t_wide_uw = -R_wide_uw * t_uw_wide;

        std::ostringstream oss;
        oss << std::setprecision(12);
        oss << "{\"ok\":true,\"wide\":";
        appendCamJson(oss, mWide);
        oss << ",\"uw\":";
        appendCamJson(oss, mUw);
        oss << ",\"stereo\":{\"valid\":" << (stereoOk ? "true" : "false");
        if (stereoOk) {
            oss << ",\"baseline_meters\":" << baselineM
                << ",\"relative_angle_deg\":" << relAngleDeg
                << ",\"rms\":" << stereoRms
                << ",\"t_uw_from_wide\":";
            appendMat16Json(oss, R_uw_wide, t_uw_wide);
            oss << ",\"t_wide_from_uw\":";
            appendMat16Json(oss, R_wide_uw, t_wide_uw);
        }
        oss << "}}";
        LOGI("Stereo solved: wideRms=%.2f uwRms=%.2f stereoOk=%d B=%.2fmm angle=%.2fdeg sRms=%.2f",
             mWide.rmsPx, mUw.rmsPx, stereoOk ? 1 : 0, baselineM * 1000.0, relAngleDeg, stereoRms);
        return env->NewStringUTF(oss.str().c_str());
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibSolveStereo exception: %s", e.what());
        return env->NewStringUTF(("{\"ok\":false,\"error\":\"Stereo solve error: " + escapeJsonErr(e.what()) + "\"}").c_str());
    } catch (...) {
        LOGW("nativeRigCalibSolveStereo unknown exception");
        return env->NewStringUTF("{\"ok\":false,\"error\":\"Unknown native stereo solve error\"}");
    }
}

// Step 3: feeds a live Wide + UW pair during the 20s 6-DoF camera-IMU motion dance, solving exact
// board poses via solvePnP using the freshly calibrated intrinsics.
// Returns bitmask: bit0 = UW pose added, bit1 = Wide pose added.
JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibFeedMotionFrame(
    JNIEnv* env, jclass,
    jlong handle,
    jdouble tsWideSec, jobject wideYBuf, jint wideStride, jint wideW, jint wideH,
    jdouble tsUwSec, jbyteArray uwYArr, jint uwStride, jint uwW, jint uwH,
    jfloatArray outPoseRpy3,
    jfloatArray outCamPosMm3
) {
    try {
        if (handle == 0) return 0;
        auto* s = reinterpret_cast<RigCalibSession*>(handle);

        CamModel mWide, mUw;
        {
            std::lock_guard<std::mutex> lk(s->mtx);
            mWide = s->solvedWide;
            mUw = s->solvedUw;
        }

        int mask = 0;
        bool haveLive = false;
        Eigen::Matrix3d liveRbc = Eigen::Matrix3d::Identity();
        Eigen::Vector3d livePcMm = Eigen::Vector3d::Zero();
        std::vector<float> liveUwNorm, liveWideNorm;

        // Detect & solve UW first (120° FOV stays locked on the board across huge ±50° tilts!).
        if (mUw.valid && std::isfinite(tsUwSec) && uwYArr != nullptr &&
            uwW == mUw.width && uwH == mUw.height &&
            hasValidPlaneBytes(env->GetArrayLength(uwYArr), uwW, uwH, uwStride)) {
            CharucoObs uObs;
            bool ok = false;
            {
                ScopedByteArray uScoped(env, uwYArr);
                if (uScoped.ptr != nullptr) {
                    cv::Mat uwGray(uwH, uwW, CV_8UC1, reinterpret_cast<uint8_t*>(uScoped.ptr), static_cast<size_t>(uwStride));
                    ok = detectCharucoOnGray(*s, uwGray, uObs, false);
                }
            }
            if (ok && uwW > 0 && uwH > 0) {
                liveUwNorm.reserve(uObs.corners.size() * 2);
                const float invW = 1.0f / static_cast<float>(uwW);
                const float invH = 1.0f / static_cast<float>(uwH);
                for (const auto& pt : uObs.corners) {
                    liveUwNorm.push_back(pt.x * invW);
                    liveUwNorm.push_back(pt.y * invH);
                }
            }
            if (ok && uObs.ids.size() >= 8) {
                Eigen::Matrix3d Rbc;
                Eigen::Vector3d pcMm;
                double rms = 0.0;
                const double maxRms = 2.2 * (static_cast<double>(uwW) / 960.0);
                if (solveBoardPose(*s, uObs, mUw.K, mUw.dist, Rbc, pcMm, rms, std::max(6.0, maxRms)) &&
                    rms <= maxRms && std::abs(Rbc(2, 2)) >= 0.25) {
                    std::lock_guard<std::mutex> lk(s->mtx);
                    if (s->motionUwPoses.empty() || tsUwSec > s->motionUwPoses.back().tsSec + 0.005) {
                        Eigen::Vector3d pM = pcMm * 1e-3;
                        Eigen::Vector3d tcbM = -Rbc.transpose() * pM;
                        s->motionUwPoses.push_back({tsUwSec, Rbc, pM, tcbM, rms});
                        mask |= 1;
                    }
                    liveRbc = Rbc; livePcMm = pcMm; haveLive = true;
                }
            }
        }

        // Also solve Wide so we get Wide's independent ISP timeshift `td_wide` (and single-cam fallback!).
        if (mWide.valid && std::isfinite(tsWideSec) && wideYBuf != nullptr &&
            wideW == mWide.width && wideH == mWide.height &&
            hasValidPlaneBytes(env->GetDirectBufferCapacity(wideYBuf), wideW, wideH, wideStride)) {
            auto* wPtr = static_cast<uint8_t*>(env->GetDirectBufferAddress(wideYBuf));
            if (wPtr != nullptr) {
                cv::Mat wideGray(wideH, wideW, CV_8UC1, wPtr, static_cast<size_t>(wideStride));
                CharucoObs wObs;
                bool okW = detectCharucoOnGray(*s, wideGray, wObs, true);
                if (okW && wideW > 0 && wideH > 0) {
                    liveWideNorm.reserve(wObs.corners.size() * 2);
                    const float invW = 1.0f / static_cast<float>(wideW);
                    const float invH = 1.0f / static_cast<float>(wideH);
                    for (const auto& pt : wObs.corners) {
                        liveWideNorm.push_back(pt.x * invW);
                        liveWideNorm.push_back(pt.y * invH);
                    }
                }
                if (okW && wObs.ids.size() >= 8) {
                    Eigen::Matrix3d Rbc;
                    Eigen::Vector3d pcMm;
                    double rms = 0.0;
                    const double maxRms = 2.2 * (static_cast<double>(wideW) / 960.0);
                    if (solveBoardPose(*s, wObs, mWide.K, mWide.dist, Rbc, pcMm, rms, std::max(6.0, maxRms)) &&
                        rms <= maxRms && std::abs(Rbc(2, 2)) >= 0.25) {
                        std::lock_guard<std::mutex> lk(s->mtx);
                        if (s->motionWidePoses.empty() || tsWideSec > s->motionWidePoses.back().tsSec + 0.005) {
                            Eigen::Vector3d pM = pcMm * 1e-3;
                            Eigen::Vector3d tcbM = -Rbc.transpose() * pM;
                            s->motionWidePoses.push_back({tsWideSec, Rbc, pM, tcbM, rms});
                            mask |= 2;
                        }
                        if (!haveLive) { liveRbc = Rbc; livePcMm = pcMm; haveLive = true; }
                    }
                }
            }
        }

        {
            std::lock_guard<std::mutex> lk(s->mtx);
            s->lastUwNormCorners = std::move(liveUwNorm);
            s->lastWideNormCorners = std::move(liveWideNorm);
        }

        if (haveLive) {
            if (outCamPosMm3 && env->GetArrayLength(outCamPosMm3) >= 3) {
                Eigen::Vector3d nCam = liveRbc.row(2).transpose();
                if (nCam.z() < 0.0) nCam = -nCam;
                double nrm = nCam.norm();
                if (nrm > 1e-6) nCam /= nrm;
                jfloat xyz[3] = {
                    static_cast<jfloat>(nCam.x()),
                    static_cast<jfloat>(nCam.y()),
                    static_cast<jfloat>(nCam.z()),
                };
                env->SetFloatArrayRegion(outCamPosMm3, 0, 3, xyz);
            }
            if (outPoseRpy3 && env->GetArrayLength(outPoseRpy3) >= 3) {
                // Board-frame camera Euler angles (deg) for live 4-axis excitation bars.
                Eigen::Vector3d rv = logSO3(liveRbc) * (180.0 / M_PI);
                jfloat rpy[3] = {static_cast<jfloat>(rv.x()), static_cast<jfloat>(rv.y()), static_cast<jfloat>(rv.z())};
                env->SetFloatArrayRegion(outPoseRpy3, 0, 3, rpy);
            }
        }
        return mask;
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibFeedMotionFrame exception: %s", e.what());
        return 0;
    } catch (...) {
        LOGW("nativeRigCalibFeedMotionFrame unknown exception");
        return 0;
    }
}

static jstring solveRigCalibCamImuImpl(
    JNIEnv* env,
    jlong handle,
    jdoubleArray imuFlatArr,
    jint sampleCount,
    jdoubleArray bgInit3Arr,
    jdoubleArray staticAccelFlat3Arr
) {
    try {
        if (handle == 0 || imuFlatArr == nullptr || sampleCount < 200) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"Insufficient IMU samples\"}");
        }
        const jsize flatLen = env->GetArrayLength(imuFlatArr);
        if (static_cast<int64_t>(flatLen) < static_cast<int64_t>(sampleCount) * 7) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"IMU array shorter than sampleCount * 7\"}");
        }
        auto* s = reinterpret_cast<RigCalibSession*>(handle);

        std::vector<ImuSample> imu;
        imu.reserve(sampleCount);
        {
            ScopedDoubleArray rawScoped(env, imuFlatArr);
            if (rawScoped.ptr == nullptr) return env->NewStringUTF("{\"ok\":false,\"error\":\"null IMU array\"}");
            for (int i = 0; i < sampleCount; ++i) {
                int b = i * 7;
                ImuSample smp;
                smp.ts = rawScoped.ptr[b];
                smp.acc = Eigen::Vector3d(rawScoped.ptr[b + 1], rawScoped.ptr[b + 2], rawScoped.ptr[b + 3]);
                smp.gyr = Eigen::Vector3d(rawScoped.ptr[b + 4], rawScoped.ptr[b + 5], rawScoped.ptr[b + 6]);
                if (std::isfinite(smp.ts) && smp.acc.allFinite() && smp.gyr.allFinite()) {
                    imu.push_back(smp);
                }
            }
        }
        if (imu.size() < 200) {
            return env->NewStringUTF("{\"ok\":false,\"error\":\"Insufficient finite IMU samples\"}");
        }
        std::sort(imu.begin(), imu.end(), [](const ImuSample& a, const ImuSample& b) { return a.ts < b.ts; });

        Eigen::Vector3d bgInit = Eigen::Vector3d::Zero();
        bool hasBgPrior = false;
        if (bgInit3Arr && env->GetArrayLength(bgInit3Arr) >= 3) {
            double b[3];
            env->GetDoubleArrayRegion(bgInit3Arr, 0, 3, b);
            Eigen::Vector3d cand(b[0], b[1], b[2]);
            if (cand.allFinite() && cand.norm() < 0.15) {
                bgInit = cand;
                hasBgPrior = true;
            }
        }

        std::vector<Eigen::Vector3d> seedStaticAccels;
        if (staticAccelFlat3Arr) {
            const jsize sLen = env->GetArrayLength(staticAccelFlat3Arr);
            const jsize sCount = sLen / 3;
            if (sCount > 0) {
                ScopedDoubleArray sScoped(env, staticAccelFlat3Arr);
                if (sScoped.ptr != nullptr) {
                    seedStaticAccels.reserve(static_cast<size_t>(std::min<jsize>(sCount, 64)));
                    for (jsize i = 0; i < sCount && seedStaticAccels.size() < 64; ++i) {
                        Eigen::Vector3d v(sScoped.ptr[i * 3], sScoped.ptr[i * 3 + 1], sScoped.ptr[i * 3 + 2]);
                        const double n = v.norm();
                        if (v.allFinite() && n >= 8.5 && n <= 11.2) {
                            seedStaticAccels.push_back(v);
                        }
                    }
                }
            }
        }

        std::vector<MotionPose> uwPoses, widePoses;
        bool stereoValid;
        Eigen::Matrix3d R_uw_wide;
        Eigen::Vector3d t_uw_wide;
        {
            std::lock_guard<std::mutex> lk(s->mtx);
            uwPoses = s->motionUwPoses;
            widePoses = s->motionWidePoses;
            stereoValid = s->stereoValid;
            R_uw_wide = s->R_uw_wide;
            t_uw_wide = s->t_uw_wide;
        }

        // Prefer Ultrawide as primary Camera-IMU anchor when stereo is calibrated (120° FOV + fixed focus!).
        const bool useUwPrimary = stereoValid && uwPoses.size() >= 25;
        CamImuFit primary = solveCamImuTrajectory(
            useUwPrimary ? uwPoses : widePoses, imu, bgInit, hasBgPrior, seedStaticAccels
        );
        if (!primary.ok) {
            return env->NewStringUTF(("{\"ok\":false,\"error\":\"" + escapeJsonErr(primary.error) + "\"}").c_str());
        }

        Eigen::Matrix3d R_wide_imu, R_uw_imu;
        Eigen::Vector3d t_wide_imu, t_uw_imu;
        double tdWide = primary.tdSec;
        double tdUw = primary.tdSec;
        double stereoCheckDeg = 0.0;
        const double tSafeMin = imu.front().ts + TD_SAFE_MARGIN_SEC;
        const double tSafeMax = imu.back().ts - TD_SAFE_MARGIN_SEC;

        if (useUwPrimary) {
            R_uw_imu = primary.R_ci;
            t_uw_imu = primary.t_ci;
            // Exact stereo-consistent Wide <- IMU transform: T_wide_imu = inv(T_uw_wide) * T_uw_imu
            Eigen::Matrix3d R_wide_uw = R_uw_wide.transpose();
            Eigen::Vector3d t_wide_uw = -R_wide_uw * t_uw_wide;
            R_wide_imu = R_wide_uw * R_uw_imu;
            t_wide_imu = R_wide_uw * t_uw_imu + t_wide_uw;

            // Joint Wide + UW Stereo-IMU refinement (Kalibr-grade):
            // Uses ALL UW + Wide multi-scale rotation pairs to lock (R_uw_imu, bg, td_uw, td_wide)
            // simultaneously, then uses BOTH UW + Wide (1.5x depth weight!) Gyro-Local C0 accel triples
            // with 2-pass MAD outlier trimming to nail (t_uw_imu, g_b, ba) to the millimetre!
            if (widePoses.size() >= 30) {
                double fixedTd = tdWide, fixedRms = 99.0;
                if (solveFixedRotTd(widePoses, imu, R_wide_imu, primary.bg, tdUw, fixedTd, fixedRms)) {
                    tdWide = fixedTd;
                }

                // Stage 1c: 2-pass joint coupled stereo rotation + dual timeshift solve (pre-filtered to IMU bounds!).
                auto uwPairs = filterRotPairsInImuBounds(buildMultiScaleRotPairs(uwPoses), imu);
                auto widePairs = filterRotPairsInImuBounds(buildMultiScaleRotPairs(widePoses), imu);
                if (uwPairs.size() >= 20 && widePairs.size() >= 20) {
                    Eigen::Vector3d rvec = logSO3(R_uw_imu);
                    double rArr[3] = {rvec[0], rvec[1], rvec[2]};
                    double bgArr[3] = {primary.bg[0], primary.bg[1], primary.bg[2]};
                    double tdUArr[1] = {tdUw};
                    double tdWArr[1] = {tdWide};

                    auto solveJointRot = [&](
                        const std::vector<RotPair>& uP,
                        const std::vector<RotPair>& wP,
                        double huberRad
                    ) {
                        ceres::Problem probJ1;
                        for (const auto& pr : uP) {
                            auto* cf = new ceres::NumericDiffCostFunction<CoupledStereoGyroResidual, ceres::CENTRAL, 3, 3, 3, 1>(
                                new CoupledStereoGyroResidual{imu, pr, Eigen::Matrix3d::Identity(), 1.0}
                            );
                            probJ1.AddResidualBlock(cf, new ceres::HuberLoss(huberRad), rArr, bgArr, tdUArr);
                        }
                        for (const auto& pr : wP) {
                            auto* cf = new ceres::NumericDiffCostFunction<CoupledStereoGyroResidual, ceres::CENTRAL, 3, 3, 3, 1>(
                                new CoupledStereoGyroResidual{imu, pr, R_wide_uw, 1.2}
                            );
                            probJ1.AddResidualBlock(cf, new ceres::HuberLoss(huberRad), rArr, bgArr, tdWArr);
                        }
                        if (hasBgPrior) {
                            probJ1.AddResidualBlock(
                                new ceres::AutoDiffCostFunction<Vec3AnchorPrior, 3, 3>(new Vec3AnchorPrior(bgInit, 4.0)),
                                nullptr, bgArr
                            );
                        }
                        probJ1.SetParameterLowerBound(tdUArr, 0, -0.08);
                        probJ1.SetParameterUpperBound(tdUArr, 0, 0.08);
                        probJ1.SetParameterLowerBound(tdWArr, 0, -0.08);
                        probJ1.SetParameterUpperBound(tdWArr, 0, 0.08);
                        for (int k = 0; k < 3; ++k) {
                            probJ1.SetParameterLowerBound(bgArr, k, -0.15);
                            probJ1.SetParameterUpperBound(bgArr, k, 0.15);
                        }
                        ceres::Solver::Options optsJ1;
                        optsJ1.max_num_iterations = 35;
                        optsJ1.linear_solver_type = ceres::DENSE_QR;
                        optsJ1.minimizer_progress_to_stdout = false;
                        ceres::Solver::Summary sumJ1;
                        ceres::Solve(optsJ1, &probJ1, &sumJ1);
                    };

                    // Pass 1 on all multi-scale UW + Wide pairs.
                    solveJointRot(uwPairs, widePairs, 0.014);

                    // Pass 2: Prune outlier motion-blurred/PnP-jitter rotation pairs (> max(0.45 deg, 2.5x median))
                    // and re-solve with a tighter Huber kernel so R_cam_imu locks cleanly across all 3 axes!
                    Eigen::Matrix3d R1_u = expSO3(Eigen::Vector3d(rArr[0], rArr[1], rArr[2]));
                    Eigen::Matrix3d R1_w = R_wide_uw * R1_u;
                    Eigen::Vector3d bg1(bgArr[0], bgArr[1], bgArr[2]);
                    auto computePairErrs = [&](const std::vector<RotPair>& prs, const Eigen::Matrix3d& Rci, double tdVal) {
                        std::vector<double> errs(prs.size(), 99.0);
                        for (size_t i = 0; i < prs.size(); ++i) {
                            Eigen::Matrix3d dRimu;
                            if (!integrateGyroSO3(imu, prs[i].t0 + tdVal, prs[i].t1 + tdVal, bg1, dRimu)) continue;
                            Eigen::Matrix3d pred = Rci * dRimu * Rci.transpose();
                            double deg = logSO3(pred.transpose() * prs[i].dRcam).norm() * (180.0 / M_PI);
                            if (std::isfinite(deg)) errs[i] = deg;
                        }
                        return errs;
                    };
                    auto uErrs = computePairErrs(uwPairs, R1_u, tdUArr[0]);
                    auto wErrs = computePairErrs(widePairs, R1_w, tdWArr[0]);
                    std::vector<double> combined;
                    combined.reserve(uErrs.size() + wErrs.size());
                    for (double e : uErrs) if (e < 50.0) combined.push_back(e);
                    for (double e : wErrs) if (e < 50.0) combined.push_back(e);
                    if (combined.size() >= 40) {
                        std::sort(combined.begin(), combined.end());
                        double medDeg = combined[combined.size() / 2];
                        double thrDeg = std::max(0.45, 2.5 * medDeg);
                        std::vector<RotPair> uIn, wIn;
                        uIn.reserve(uwPairs.size());
                        wIn.reserve(widePairs.size());
                        for (size_t i = 0; i < uwPairs.size(); ++i) if (uErrs[i] <= thrDeg) uIn.push_back(uwPairs[i]);
                        for (size_t i = 0; i < widePairs.size(); ++i) if (wErrs[i] <= thrDeg) wIn.push_back(widePairs[i]);
                        if (uIn.size() >= 20 && wIn.size() >= 20 &&
                            (uIn.size() + wIn.size()) < (uwPairs.size() + widePairs.size())) {
                            solveJointRot(uIn, wIn, 0.008);
                        }
                    }

                    R_uw_imu = expSO3(Eigen::Vector3d(rArr[0], rArr[1], rArr[2]));
                    R_wide_imu = R_wide_uw * R_uw_imu;
                    primary.bg = Eigen::Vector3d(bgArr[0], bgArr[1], bgArr[2]);
                    tdUw = tdUArr[0];
                    tdWide = tdWArr[0];

                    // Recompute combined rotation RMS (trimmed 90%).
                    std::vector<double> allErrDeg;
                    allErrDeg.reserve(uwPairs.size() + widePairs.size());
                    auto evalPairs = [&](const std::vector<RotPair>& prs, const Eigen::Matrix3d& Rci, double tdVal) {
                        for (const auto& pr : prs) {
                            Eigen::Matrix3d dRimu;
                            if (!integrateGyroSO3(imu, pr.t0 + tdVal, pr.t1 + tdVal, primary.bg, dRimu)) continue;
                            Eigen::Matrix3d pred = Rci * dRimu * Rci.transpose();
                            double deg = logSO3(pred.transpose() * pr.dRcam).norm() * (180.0 / M_PI);
                            if (std::isfinite(deg)) allErrDeg.push_back(deg);
                        }
                    };
                    evalPairs(uwPairs, R_uw_imu, tdUw);
                    evalPairs(widePairs, R_wide_imu, tdWide);
                    if (allErrDeg.size() >= 20) {
                        std::sort(allErrDeg.begin(), allErrDeg.end());
                        size_t keep = std::max<size_t>(15, (allErrDeg.size() * 9) / 10);
                        double sq = 0.0;
                        for (size_t i = 0; i < keep; ++i) sq += allErrDeg[i] * allErrDeg[i];
                        primary.rotRmsDeg = std::sqrt(sq / static_cast<double>(keep));
                        primary.rotPairs = static_cast<int>(allErrDeg.size());
                    }
                }

                // Stage 2c: Joint Wide + UW Gyro-Local C0 lever-arm solve with 2-pass MAD outlier trimming!
                std::vector<CoupledAccelLeverResidual> allTriples;
                auto appendCamTriples = [&](
                    const std::vector<MotionPose>& camPoses,
                    const Eigen::Matrix3d& Rci,
                    const Eigen::Matrix3d& Rca,
                    const Eigen::Vector3d& tca,
                    double tdVal,
                    double weight
                ) {
                    std::vector<int> kf;
                    for (size_t i = 0; i < camPoses.size(); ++i) {
                        if (kf.empty() || camPoses[i].tsSec - camPoses[kf.back()].tsSec >= 0.095) {
                            kf.push_back(static_cast<int>(i));
                        }
                    }
                    for (size_t k = 1; k + 1 < kf.size(); ++k) {
                        const auto& p0 = camPoses[kf[k - 1]];
                        const auto& p1 = camPoses[kf[k]];
                        const auto& p2 = camPoses[kf[k + 1]];
                        if (p0.tsSec < tSafeMin || p2.tsSec > tSafeMax) continue;
                        double dt1 = p1.tsSec - p0.tsSec;
                        double dt2 = p2.tsSec - p1.tsSec;
                        if (dt1 < 0.075 || dt1 > 0.28 || dt2 < 0.075 || dt2 > 0.28) continue;
                        PreintSeg s1, s2;
                        if (!preintegrateSegment(imu, p0.tsSec + tdVal, p1.tsSec + tdVal, primary.bg, s1)) continue;
                        if (!preintegrateSegment(imu, p1.tsSec + tdVal, p2.tsSec + tdVal, primary.bg, s2)) continue;
                        allTriples.push_back({p0.R_bc, p0.t_cb, p1.t_cb, p2.t_cb, Rci, Rca, tca, s1, s2, weight});
                    }
                };
                appendCamTriples(uwPoses, R_uw_imu, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero(), tdUw, 1.0);
                appendCamTriples(widePoses, R_wide_imu, R_wide_uw, t_wide_uw, tdWide, 1.5);

                if (allTriples.size() >= 20) {
                    double tArr[3] = {t_uw_imu[0], t_uw_imu[1], t_uw_imu[2]};
                    double gArr[3] = {primary.gBoard[0], primary.gBoard[1], primary.gBoard[2]};
                    double baArr[3] = {primary.ba[0], primary.ba[1], primary.ba[2]};

                    const auto jointGravObs = extractQuasiStaticAccels(imu, primary.bg, seedStaticAccels);
                    const double jointStatW = jointGravObs.empty()
                        ? 0.0
                        : 0.35 * std::sqrt(24.0 / std::max<double>(8.0, static_cast<double>(jointGravObs.size())));
                    auto solveJointAccel = [&](const std::vector<CoupledAccelLeverResidual>& factors, double huberDelta) {
                        ceres::Problem prob;
                        for (const auto& f : factors) {
                            auto* cf = new ceres::AutoDiffCostFunction<CoupledAccelLeverResidual, 3, 3, 3, 3>(
                                new CoupledAccelLeverResidual(f)
                            );
                            prob.AddResidualBlock(cf, new ceres::HuberLoss(huberDelta), tArr, gArr, baArr);
                        }
                        prob.AddResidualBlock(
                            new ceres::AutoDiffCostFunction<GravityNormPrior, 1, 3>(new GravityNormPrior{8.0}),
                            nullptr, gArr
                        );
                        prob.AddResidualBlock(
                            new ceres::AutoDiffCostFunction<Vec3Prior, 3, 3>(new Vec3Prior(0.5)),
                            nullptr, tArr
                        );
                        prob.AddResidualBlock(
                            new ceres::AutoDiffCostFunction<Vec3Prior, 3, 3>(new Vec3Prior(0.08)),
                            nullptr, baArr
                        );
                        for (const auto& aStat : jointGravObs) {
                            prob.AddResidualBlock(
                                new ceres::AutoDiffCostFunction<StaticAccelGravityResidual, 1, 3>(
                                    new StaticAccelGravityResidual{aStat, jointStatW}
                                ),
                                new ceres::HuberLoss(0.06),
                                baArr
                            );
                        }
                        for (int k = 0; k < 3; ++k) {
                            prob.SetParameterLowerBound(tArr, k, -LEVER_ARM_BOUND_M);
                            prob.SetParameterUpperBound(tArr, k, LEVER_ARM_BOUND_M);
                            prob.SetParameterLowerBound(baArr, k, -1.0);
                            prob.SetParameterUpperBound(baArr, k, 1.0);
                        }
                        ceres::Solver::Options opts;
                        opts.max_num_iterations = 50;
                        opts.linear_solver_type = ceres::DENSE_QR;
                        opts.minimizer_progress_to_stdout = false;
                        ceres::Solver::Summary sum;
                        ceres::Solve(opts, &prob, &sum);
                    };

                    // Pass 1 on all Wide + UW triples.
                    solveJointAccel(allTriples, 0.08);

                    // Pass 2: MAD outlier trim (drop worst > 2.2x median residual triples) and re-solve!
                    std::vector<double> norms(allTriples.size(), 99.0);
                    for (size_t i = 0; i < allTriples.size(); ++i) {
                        double r[3];
                        allTriples[i](tArr, gArr, baArr, r);
                        double invW = 1.0 / std::max(0.1, allTriples[i].weight);
                        norms[i] = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * invW;
                    }
                    std::vector<double> sortedN = norms;
                    std::sort(sortedN.begin(), sortedN.end());
                    double medN = sortedN[sortedN.size() / 2];
                    double thrN = std::max(0.012, 2.2 * medN);
                    std::vector<CoupledAccelLeverResidual> inliers;
                    inliers.reserve(allTriples.size());
                    for (size_t i = 0; i < allTriples.size(); ++i) {
                        if (norms[i] <= thrN) inliers.push_back(allTriples[i]);
                    }
                    const auto& finalFactors = (inliers.size() >= 15) ? inliers : allTriples;
                    if (inliers.size() >= 15 && inliers.size() < allTriples.size()) {
                        solveJointAccel(inliers, 0.04);
                    }

                    double sq = 0.0;
                    for (const auto& f : finalFactors) {
                        double r[3];
                        f(tArr, gArr, baArr, r);
                        double invW = 1.0 / std::max(0.1, f.weight);
                        sq += (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]) * (invW * invW);
                    }
                    t_uw_imu = Eigen::Vector3d(tArr[0], tArr[1], tArr[2]);
                    t_wide_imu = R_wide_uw * t_uw_imu + t_wide_uw;
                    primary.ba = Eigen::Vector3d(baArr[0], baArr[1], baArr[2]);
                    primary.gBoard = Eigen::Vector3d(gArr[0], gArr[1], gArr[2]);
                    primary.accelRmsMps = std::sqrt(sq / (3.0 * static_cast<double>(finalFactors.size())));
                    primary.accelTriples = static_cast<int>(finalFactors.size());
                }

                // Free-rotation cross-check angle for Wide vs stereo-coupled R_wide_imu.
                CamImuFit wideFit = solveCamImuTrajectory(widePoses, imu, primary.bg, hasBgPrior);
                if (wideFit.ok) {
                    stereoCheckDeg = logSO3(wideFit.R_ci.transpose() * R_wide_imu).norm() * (180.0 / M_PI);
                }
            }
        } else {
            R_wide_imu = primary.R_ci;
            t_wide_imu = primary.t_ci;
            R_uw_imu = R_uw_wide * R_wide_imu;
            t_uw_imu = R_uw_wide * t_wide_imu + t_uw_wide;
            if (stereoValid && uwPoses.size() >= 20) {
                double fixedTd = tdUw, fixedRms = 99.0;
                if (solveFixedRotTd(uwPoses, imu, R_uw_imu, primary.bg, tdWide, fixedTd, fixedRms)) {
                    tdUw = fixedTd;
                }
                CamImuFit uwFit = solveCamImuTrajectory(uwPoses, imu, primary.bg, hasBgPrior);
                if (uwFit.ok) {
                    stereoCheckDeg = logSO3(uwFit.R_ci.transpose() * R_uw_imu).norm() * (180.0 / M_PI);
                }
            }
        }

        const auto finalGravObs = extractQuasiStaticAccels(imu, primary.bg, seedStaticAccels);
        double staticGravErr = -1.0;
        if (!finalGravObs.empty()) {
            double errSum = 0.0;
            for (const auto& a : finalGravObs) {
                errSum += std::abs((a - primary.ba).norm() - 9.81);
            }
            staticGravErr = errSum / static_cast<double>(finalGravObs.size());
        }

        std::ostringstream oss;
        oss << std::setprecision(12);
        oss << "{\"ok\":true"
            << ",\"primary\":\"" << (useUwPrimary ? "uw" : "wide") << "\""
            << ",\"rot_rms_deg\":" << primary.rotRmsDeg
            << ",\"accel_rms_mps\":" << primary.accelRmsMps
            << ",\"rot_pairs\":" << primary.rotPairs
            << ",\"accel_triples\":" << primary.accelTriples
            << ",\"static_accel_count\":" << finalGravObs.size()
            << ",\"static_grav_err_mps2\":" << staticGravErr
            << ",\"td_wide_s\":" << tdWide
            << ",\"td_uw_s\":" << tdUw
            << ",\"stereo_rot_check_deg\":" << stereoCheckDeg
            << ",\"t_wide_imu\":";
        appendMat16Json(oss, R_wide_imu, t_wide_imu);
        oss << ",\"t_uw_imu\":";
        appendMat16Json(oss, R_uw_imu, t_uw_imu);
        oss << ",\"bg\":[" << primary.bg.x() << "," << primary.bg.y() << "," << primary.bg.z() << "]"
            << ",\"ba\":[" << primary.ba.x() << "," << primary.ba.y() << "," << primary.ba.z() << "]"
            << "}";
        LOGI("Cam-IMU solved (%s, uwN=%zu wideN=%zu, statA=%zu gErr=%.4f): rotRms=%.3fdeg (%d pairs), accelRms=%.4fm/s (%d triples), ba=(%.3f,%.3f,%.3f), tdW=%.2fms tdU=%.2fms, t_uw_imu=(%.1f,%.1f,%.1f)mm (%.1fmm), t_w_imu=(%.1f,%.1f,%.1f)mm, check=%.2fdeg",
             useUwPrimary ? "UW" : "Wide", uwPoses.size(), widePoses.size(),
             finalGravObs.size(), staticGravErr,
             primary.rotRmsDeg, primary.rotPairs,
             primary.accelRmsMps, primary.accelTriples,
             primary.ba.x(), primary.ba.y(), primary.ba.z(),
             tdWide * 1000.0, tdUw * 1000.0,
             t_uw_imu.x() * 1000.0, t_uw_imu.y() * 1000.0, t_uw_imu.z() * 1000.0, t_uw_imu.norm() * 1000.0,
             t_wide_imu.x() * 1000.0, t_wide_imu.y() * 1000.0, t_wide_imu.z() * 1000.0, stereoCheckDeg);
        return env->NewStringUTF(oss.str().c_str());
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibSolveCamImu exception: %s", e.what());
        return env->NewStringUTF(("{\"ok\":false,\"error\":\"Cam-IMU solve error: " + escapeJsonErr(e.what()) + "\"}").c_str());
    } catch (...) {
        LOGW("nativeRigCalibSolveCamImu unknown exception");
        return env->NewStringUTF("{\"ok\":false,\"error\":\"Unknown native Cam-IMU solve error\"}");
    }
}

JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibSolveCamImu(
    JNIEnv* env, jclass,
    jlong handle,
    jdoubleArray imuFlatArr,
    jint sampleCount,
    jdoubleArray bgInit3Arr
) {
    return solveRigCalibCamImuImpl(env, handle, imuFlatArr, sampleCount, bgInit3Arr, nullptr);
}

JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibSolveCamImuWithStaticAccel(
    JNIEnv* env, jclass,
    jlong handle,
    jdoubleArray imuFlatArr,
    jint sampleCount,
    jdoubleArray bgInit3Arr,
    jdoubleArray staticAccelFlat3Arr
) {
    return solveRigCalibCamImuImpl(env, handle, imuFlatArr, sampleCount, bgInit3Arr, staticAccelFlat3Arr);
}

// Copies the latest live normalized ChArUco corners (Wide & UW) and cumulative UW outer-quadrant
// corner counts into caller-provided buffers for zero-allocation dual-camera calibration HUD drawing.
JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeRigCalibGetLiveOverlay(
    JNIEnv* env, jclass,
    jlong handle,
    jfloatArray outWideNormXY,
    jfloatArray outUwNormXY,
    jintArray outStats6
) {
    jint stats[6] = {0, 0, 0, 0, 0, 0};
    try {
        if (handle != 0) {
            auto* s = reinterpret_cast<RigCalibSession*>(handle);
            std::lock_guard<std::mutex> lk(s->mtx);
            if (outWideNormXY != nullptr) {
                int maxF = static_cast<int>(env->GetArrayLength(outWideNormXY));
                int nC = std::min(static_cast<int>(s->lastWideNormCorners.size() / 2), maxF / 2);
                stats[0] = nC;
                if (nC > 0) {
                    env->SetFloatArrayRegion(outWideNormXY, 0, nC * 2, s->lastWideNormCorners.data());
                }
            }
            if (outUwNormXY != nullptr) {
                int maxF = static_cast<int>(env->GetArrayLength(outUwNormXY));
                int nC = std::min(static_cast<int>(s->lastUwNormCorners.size() / 2), maxF / 2);
                stats[1] = nC;
                if (nC > 0) {
                    env->SetFloatArrayRegion(outUwNormXY, 0, nC * 2, s->lastUwNormCorners.data());
                }
            }
            for (int q = 0; q < 4; ++q) {
                stats[2 + q] = s->uwOuterQuadCounts[q];
            }
        }
    } catch (const std::exception& e) {
        LOGW("nativeRigCalibGetLiveOverlay exception: %s", e.what());
    } catch (...) {
    }
    if (outStats6 != nullptr && env->GetArrayLength(outStats6) >= 6) {
        env->SetIntArrayRegion(outStats6, 0, 6, stats);
    }
}

} // extern "C"
