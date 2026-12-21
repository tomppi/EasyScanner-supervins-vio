#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <ceres/ceres.h>
#include <ceres/rotation.h>

namespace rig_calib {

struct StereoCamIntrinsics {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    double k1 = 0.0;
    double k2 = 0.0;
    double p1 = 0.0;
    double p2 = 0.0;
};

struct StereoBaView {
    std::vector<Eigen::Vector3d> objPtsM;
    std::vector<Eigen::Vector2d> widePx;
    std::vector<Eigen::Vector2d> uwPx;
    Eigen::Vector3d rvecWbInit = Eigen::Vector3d::Zero();
    Eigen::Vector3d tvecWbInit = Eigen::Vector3d::Zero();
};

struct FixedBaselineStereoBaResult {
    bool ok = false;
    Eigen::Matrix3d R_uw_wide = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_uw_wide = Eigen::Vector3d::Zero();
    double uwFocalScale = 1.0;
    double initRmsPx = 0.0;
    double finalRmsPx = 0.0;
    double wideRmsPx = 0.0;
    double uwRmsPx = 0.0;
    int totalCorners = 0;
};

template <typename T>
inline void projectRadtan(
    const T p[3],
    const StereoCamIntrinsics& cam,
    T& uOut,
    T& vOut
) {
    // Clamp Z away from zero to keep autodiff gradients finite even on transient LM steps.
    const T z = (p[2] > T(1e-3)) ? p[2] : T(1e-3);
    const T invZ = T(1.0) / z;
    const T x = p[0] * invZ;
    const T y = p[1] * invZ;
    const T r2 = x * x + y * y;
    const T r4 = r2 * r2;
    const T radial = T(1.0) + T(cam.k1) * r2 + T(cam.k2) * r4;
    const T xy2 = T(2.0) * x * y;
    const T xd = x * radial + T(cam.p1) * xy2 + T(cam.p2) * (r2 + T(2.0) * x * x);
    const T yd = y * radial + T(cam.p1) * (r2 + T(2.0) * y * y) + T(cam.p2) * xy2;
    uOut = T(cam.fx) * xd + T(cam.cx);
    vOut = T(cam.fy) * yd + T(cam.cy);
}

struct WideCornerResidual {
    Eigen::Vector3d objM;
    Eigen::Vector2d obsPx;
    StereoCamIntrinsics cam;

    template <typename T>
    bool operator()(const T* const viewPose, T* residuals) const {
        const T pObj[3] = {T(objM.x()), T(objM.y()), T(objM.z())};
        T pWide[3];
        ceres::AngleAxisRotatePoint(viewPose, pObj, pWide);
        pWide[0] += viewPose[3];
        pWide[1] += viewPose[4];
        pWide[2] += viewPose[5];

        T u, v;
        projectRadtan(pWide, cam, u, v);
        residuals[0] = u - T(obsPx.x());
        residuals[1] = v - T(obsPx.y());
        return true;
    }
};

struct UwFixedBaselineCornerResidual {
    Eigen::Vector3d objM;
    Eigen::Vector2d obsPx;
    StereoCamIntrinsics cam;
    double fixedBaselineM;
    Eigen::Vector3d u0;
    Eigen::Vector3d e1;
    Eigen::Vector3d e2;

    template <typename T>
    bool operator()(
        const T* const viewPose,
        const T* const rotUwWide,
        const T* const dirUv,
        const T* const uwFocalScale,
        T* residuals
    ) const {
        const T pObj[3] = {T(objM.x()), T(objM.y()), T(objM.z())};
        T pWide[3];
        ceres::AngleAxisRotatePoint(viewPose, pObj, pWide);
        pWide[0] += viewPose[3];
        pWide[1] += viewPose[4];
        pWide[2] += viewPose[5];

        T pUw[3];
        ceres::AngleAxisRotatePoint(rotUwWide, pWide, pUw);

        // Hard-constrained unit sphere direction scaled by exact fixedBaselineM:
        // ||t_uw_wide|| === fixedBaselineM identically on every iteration.
        const T dx = T(u0.x()) + dirUv[0] * T(e1.x()) + dirUv[1] * T(e2.x());
        const T dy = T(u0.y()) + dirUv[0] * T(e1.y()) + dirUv[1] * T(e2.y());
        const T dz = T(u0.z()) + dirUv[0] * T(e1.z()) + dirUv[1] * T(e2.z());
        const T invNorm = T(1.0) / ceres::sqrt(dx * dx + dy * dy + dz * dz);
        pUw[0] += T(fixedBaselineM) * dx * invNorm;
        pUw[1] += T(fixedBaselineM) * dy * invNorm;
        pUw[2] += T(fixedBaselineM) * dz * invNorm;

        const T z = (pUw[2] > T(1e-3)) ? pUw[2] : T(1e-3);
        const T invZ = T(1.0) / z;
        const T x = pUw[0] * invZ;
        const T y = pUw[1] * invZ;
        const T r2 = x * x + y * y;
        const T r4 = r2 * r2;
        const T radial = T(1.0) + T(cam.k1) * r2 + T(cam.k2) * r4;
        const T xy2 = T(2.0) * x * y;
        const T xd = x * radial + T(cam.p1) * xy2 + T(cam.p2) * (r2 + T(2.0) * x * x);
        const T yd = y * radial + T(cam.p1) * (r2 + T(2.0) * y * y) + T(cam.p2) * xy2;
        const T u = uwFocalScale[0] * T(cam.fx) * xd + T(cam.cx);
        const T v = uwFocalScale[0] * T(cam.fy) * yd + T(cam.cy);
        residuals[0] = u - T(obsPx.x());
        residuals[1] = v - T(obsPx.y());
        return true;
    }
};

struct CoplanarStereoPriorResidual {
    double weightZ;
    double weightFocal;

    template <typename T>
    bool operator()(const T* const dirUv, const T* const uwFocalScale, T* residuals) const {
        residuals[0] = T(weightZ) * dirUv[1];
        residuals[1] = T(weightFocal) * (uwFocalScale[0] - T(1.0));
        return true;
    }
};

/**
 * Constrained 5-DoF stereo extrinsics bundle adjustment: jointly optimizes `R_uw_wide` (3-DoF),
 * unit translation direction `t_hat` (2-DoF), and per-view board poses `{T_wide_board_i}` (6-DoF
 * each) while holding `||t_uw_wide|| === fixedBaselineM` strictly constant by parameterization.
 *
 * Eliminates the rotation/baseline correlation bias that occurs when unconstrained
 * `cv::stereoCalibrate` floats `||t||` (e.g. to 16.26 mm) and absorbs a compensating yaw error
 * into `R_uw_wide`, which later shrinks stereo depths when `||t||` is chopped back to 14.92 mm.
 */
inline FixedBaselineStereoBaResult solveFixedBaselineStereoBa(
    const std::vector<StereoBaView>& views,
    const StereoCamIntrinsics& wideCam,
    const StereoCamIntrinsics& uwCam,
    const Eigen::Matrix3d& R_uw_wide_init,
    const Eigen::Vector3d& t_uw_wide_init,
    double fixedBaselineM
) {
    FixedBaselineStereoBaResult out;
    if (views.size() < 4 || !std::isfinite(fixedBaselineM) ||
        fixedBaselineM < 0.003 || fixedBaselineM > 0.50 ||
        t_uw_wide_init.norm() < 1e-6) {
        return out;
    }

    // Project initial baseline onto the coplanar (X, Y) rear-camera bar plane when lateral components
    // dominate so unconstrained cv::stereoCalibrate's axial tz/focal correlation bias is stripped.
    const Eigen::Vector2d txy(t_uw_wide_init.x(), t_uw_wide_init.y());
    const bool coplanarBar = (txy.norm() >= 0.25 * t_uw_wide_init.norm());
    const Eigen::Vector3d u0 = coplanarBar
        ? Eigen::Vector3d(txy.x(), txy.y(), 0.0).normalized()
        : t_uw_wide_init.normalized();
    const Eigen::Vector3d e1 = coplanarBar
        ? Eigen::Vector3d(-u0.y(), u0.x(), 0.0)
        : u0.cross((std::abs(u0.z()) < 0.9) ? Eigen::Vector3d(0.0, 0.0, 1.0) : Eigen::Vector3d(1.0, 0.0, 0.0)).normalized();
    const Eigen::Vector3d e2 = coplanarBar
        ? Eigen::Vector3d(0.0, 0.0, 1.0)
        : u0.cross(e1).normalized();

    Eigen::AngleAxisd aaInit(R_uw_wide_init);
    Eigen::Vector3d rotInit = aaInit.axis() * aaInit.angle();
    if (!rotInit.allFinite()) rotInit.setZero();
    double rotUwWide[3] = {rotInit.x(), rotInit.y(), rotInit.z()};
    double dirUv[2] = {0.0, 0.0};
    double uwFocalScale[1] = {1.0};

    std::vector<double> viewPoses(views.size() * 6, 0.0);
    int totalCorners = 0;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& vw = views[i];
        if (vw.objPtsM.size() != vw.widePx.size() || vw.objPtsM.size() != vw.uwPx.size()) {
            return out;
        }
        totalCorners += static_cast<int>(vw.objPtsM.size());
        double* vp = &viewPoses[i * 6];
        vp[0] = vw.rvecWbInit.x();
        vp[1] = vw.rvecWbInit.y();
        vp[2] = vw.rvecWbInit.z();
        vp[3] = vw.tvecWbInit.x();
        vp[4] = vw.tvecWbInit.y();
        vp[5] = vw.tvecWbInit.z();
    }
    if (totalCorners < 24) return out;

    auto evalRms = [&](double& wideRms, double& uwRms) -> double {
        double sqW = 0.0, sqU = 0.0;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& vw = views[i];
            const double* vp = &viewPoses[i * 6];
            for (size_t k = 0; k < vw.objPtsM.size(); ++k) {
                WideCornerResidual wf{vw.objPtsM[k], vw.widePx[k], wideCam};
                double rw[2] = {0.0, 0.0};
                wf(vp, rw);
                sqW += rw[0] * rw[0] + rw[1] * rw[1];

                UwFixedBaselineCornerResidual uf{
                    vw.objPtsM[k], vw.uwPx[k], uwCam, fixedBaselineM, u0, e1, e2
                };
                double ru[2] = {0.0, 0.0};
                uf(vp, rotUwWide, dirUv, uwFocalScale, ru);
                sqU += ru[0] * ru[0] + ru[1] * ru[1];
            }
        }
        const double n = static_cast<double>(std::max(1, totalCorners));
        wideRms = std::sqrt(sqW / n);
        uwRms = std::sqrt(sqU / n);
        return std::sqrt((sqW + sqU) / (2.0 * n));
    };

    double initW = 0.0, initU = 0.0;
    out.initRmsPx = evalRms(initW, initU);

    auto runPass = [&](double huberDelta, int maxIters) {
        ceres::Problem prob;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& vw = views[i];
            double* vp = &viewPoses[i * 6];
            for (size_t k = 0; k < vw.objPtsM.size(); ++k) {
                auto* cw = new ceres::AutoDiffCostFunction<WideCornerResidual, 2, 6>(
                    new WideCornerResidual{vw.objPtsM[k], vw.widePx[k], wideCam}
                );
                prob.AddResidualBlock(
                    cw,
                    huberDelta > 0.0 ? new ceres::HuberLoss(huberDelta) : nullptr,
                    vp
                );

                auto* cu = new ceres::AutoDiffCostFunction<UwFixedBaselineCornerResidual, 2, 6, 3, 2, 1>(
                    new UwFixedBaselineCornerResidual{
                        vw.objPtsM[k], vw.uwPx[k], uwCam, fixedBaselineM, u0, e1, e2
                    }
                );
                prob.AddResidualBlock(
                    cu,
                    huberDelta > 0.0 ? new ceres::HuberLoss(huberDelta) : nullptr,
                    vp, rotUwWide, dirUv, uwFocalScale
                );
            }
        }
        const double priorScale = std::sqrt(static_cast<double>(std::max(24, totalCorners))) * 0.08;
        auto* cPrior = new ceres::AutoDiffCostFunction<CoplanarStereoPriorResidual, 2, 2, 1>(
            new CoplanarStereoPriorResidual{priorScale / 0.020, priorScale / 0.015}
        );
        prob.AddResidualBlock(cPrior, nullptr, dirUv, uwFocalScale);

        // In-plane XY baseline azimuth (+/-19 deg) vs tight coplanar entrance-pupil Z bound (+/-4% of B,
        // e.g. +/-0.60 mm on 14.92 mm, keeping >=99.92% of protected baseline in the stereo XY plane).
        const double maxOutOfPlaneFrac = coplanarBar ? 0.04 : 0.35;
        prob.SetParameterLowerBound(dirUv, 0, -0.35);
        prob.SetParameterUpperBound(dirUv, 0, 0.35);
        prob.SetParameterLowerBound(dirUv, 1, -maxOutOfPlaneFrac);
        prob.SetParameterUpperBound(dirUv, 1, maxOutOfPlaneFrac);
        prob.SetParameterLowerBound(uwFocalScale, 0, 0.975);
        prob.SetParameterUpperBound(uwFocalScale, 0, 1.025);

        ceres::Solver::Options opts;
        opts.max_num_iterations = maxIters;
        opts.linear_solver_type = ceres::DENSE_SCHUR;
        opts.function_tolerance = 1e-10;
        opts.gradient_tolerance = 1e-12;
        opts.parameter_tolerance = 1e-10;
        opts.minimizer_progress_to_stdout = false;
        ceres::Solver::Summary sum;
        ceres::Solve(opts, &prob, &sum);
    };

    // Pass 1: robust Huber optimization; Pass 2: tight polish for sub-0.01 deg R_uw_wide accuracy.
    runPass(1.5, 80);
    runPass(0.75, 50);

    const Eigen::Vector3d rotVec(rotUwWide[0], rotUwWide[1], rotUwWide[2]);
    const double ang = rotVec.norm();
    Eigen::Matrix3d R_sol = Eigen::Matrix3d::Identity();
    if (ang > 1e-12) {
        R_sol = Eigen::AngleAxisd(ang, rotVec / ang).toRotationMatrix();
    }
    const Eigen::Vector3d dirVec = (u0 + dirUv[0] * e1 + dirUv[1] * e2).normalized();
    const Eigen::Vector3d t_sol = fixedBaselineM * dirVec;

    if (!R_sol.allFinite() || !t_sol.allFinite()) return out;

    double finalW = 0.0, finalU = 0.0;
    out.finalRmsPx = evalRms(finalW, finalU);
    out.wideRmsPx = finalW;
    out.uwRmsPx = finalU;
    out.R_uw_wide = R_sol;
    out.t_uw_wide = t_sol;
    out.uwFocalScale = std::isfinite(uwFocalScale[0]) ? uwFocalScale[0] : 1.0;
    out.totalCorners = totalCorners;
    out.ok = std::isfinite(out.finalRmsPx);
    return out;
}

} // namespace rig_calib
