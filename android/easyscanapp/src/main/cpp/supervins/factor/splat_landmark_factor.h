#pragma once

#include <ceres/ceres.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "../utility/utility.h"

/**
 * Single PoseLib-verified 2D-3D observation from the 2-World Virtual-Eye KLT (or LightGlue)
 * tracker, expressed in SuperVINS's gravity-aligned world frame W_vio via the frozen rigid
 * world-to-world anchor T_sv_anchor^{-1}.
 */
struct SplatLandmarkObs {
    Eigen::Vector3d p_w_vio = Eigen::Vector3d::Zero();  // 3D splat surface point in W_vio (meters)
    Eigen::Vector2d uv_norm = Eigen::Vector2d::Zero();  // Undistorted live cam0 normalized coords (x/z, y/z)
    double cov_xx = 1.0;                                // Combined RaCo-C + splat pixel covariance (640x480 px^2)
    double cov_xy = 0.0;
    double cov_yy = 1.0;
};

/**
 * Per-frame batch of PoseLib-verified, spatially-bucketed Virtual-Eye 2D-3D splat observations
 * injected into SuperVINS's Ceres sliding window.
 */
struct SplatObsFrame {
    double ts = 0.0;
    uint32_t anchor_epoch = 0;  // Monotonic anchor epoch; mismatches drop stale observations on reloc/reboot
    bool is_klt = true;         // true = Virtual-Eye KLT, false = LightGlue / SfM
    uint8_t source_kind = 1;    // 0 = Splat LG, 1 = Splat 640x480 KLT, 2 = Real-Photo Sparse-SfM
    float reproj_px = 0.0f;
    std::vector<SplatLandmarkObs> obs;
};

/**
 * Tightly-coupled 2-World Gaussian Splat 2D-3D reprojection factor inside SuperVINS Ceres.
 *
 * Ties sliding-window body pose (P_w, Q_w) and camera extrinsic (t_ic, q_ic) directly to a
 * fixed, PoseLib-verified 3D Gaussian-splat surface landmark p_w_vio (in W_vio). Because the
 * landmark has no inverse-depth parameter block, it adds zero Schur-complement dimension while
 * injecting full projective Fisher information (weighted by RaCo-C 2x2 spatial covariance)
 * directly alongside IMUFactor and real-world stereo tracks.
 */
class SplatLandmarkReprojFactor : public ceres::SizedCostFunction<2, 7, 7> {
  public:
    static Eigen::Matrix2d computeAnisotropicSqrtInfo(
        double sxx, double sxy, double syy, double floor_px, double focal_px) {
        const double safe_focal = (std::isfinite(focal_px) && focal_px > 50.0) ? focal_px : 460.0;
        const double safe_floor = std::max(0.75, floor_px);
        const double fallback_sig = std::max(1.5, safe_floor * 1.15);
        const Eigen::Matrix2d fallback = Eigen::Matrix2d::Identity() * (safe_focal / fallback_sig);

        if (!std::isfinite(sxx) || !std::isfinite(sxy) || !std::isfinite(syy) ||
            sxx <= 0.0 || syy <= 0.0) {
            return fallback;
        }
        const double det = sxx * syy - sxy * sxy;
        if (!std::isfinite(det) || det <= 1e-8) {
            return fallback;
        }

        const double floor_var = safe_floor * safe_floor;
        const double min_sigma = std::min(1.25, std::max(0.85, safe_floor));
        constexpr double kMaxSigma = 6.0;
        const double a = sxx + floor_var;
        const double b = sxy;
        const double c = syy + floor_var;

        const double tr = a + c;
        const double diff = a - c;
        const double disc = std::sqrt(diff * diff + 4.0 * b * b);
        const double lam1 = std::max(0.5 * (tr + disc), 1e-6);
        const double lam2 = std::max(0.5 * (tr - disc), 1e-6);
        const double sig1 = std::min(kMaxSigma, std::max(min_sigma, std::sqrt(lam1)));
        const double sig2 = std::min(kMaxSigma, std::max(min_sigma, std::sqrt(lam2)));

        double vx = 1.0, vy = 0.0;
        if (std::fabs(b) > 1e-9 || std::fabs(diff) > 1e-9) {
            const double ang = 0.5 * std::atan2(2.0 * b, diff);
            vx = std::cos(ang);
            vy = std::sin(ang);
        }
        const double w1 = safe_focal / sig1;
        const double w2 = safe_focal / sig2;
        Eigen::Matrix2d W;
        W(0, 0) = w1 * vx * vx + w2 * vy * vy;
        W(0, 1) = (w1 - w2) * vx * vy;
        W(1, 0) = W(0, 1);
        W(1, 1) = w1 * vy * vy + w2 * vx * vx;
        return W.allFinite() ? W : fallback;
    }

    SplatLandmarkReprojFactor(
        const Eigen::Vector3d &p_w_vio,
        const Eigen::Vector2d &uv_norm,
        const Eigen::Matrix2d &sqrt_info)
        : p_w_(p_w_vio), uv_norm_(uv_norm), sqrt_info_(sqrt_info) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const Eigen::Vector3d P(parameters[0][0], parameters[0][1], parameters[0][2]);
        const Eigen::Quaterniond Q(parameters[0][6], parameters[0][3], parameters[0][4], parameters[0][5]);

        const Eigen::Vector3d tic(parameters[1][0], parameters[1][1], parameters[1][2]);
        const Eigen::Quaterniond qic(parameters[1][6], parameters[1][3], parameters[1][4], parameters[1][5]);

        const Eigen::Matrix3d R = Q.toRotationMatrix();
        const Eigen::Matrix3d ric = qic.toRotationMatrix();

        const Eigen::Vector3d pts_imu = R.transpose() * (p_w_ - P);
        const Eigen::Vector3d pts_cam = ric.transpose() * (pts_imu - tic);
        if (!pts_cam.allFinite() || pts_cam.z() <= 0.04) {
            return false;
        }

        const double dep = pts_cam.z();
        const double inv_dep = 1.0 / dep;
        const double inv_dep2 = inv_dep * inv_dep;

        Eigen::Map<Eigen::Vector2d> residual(residuals);
        residual = sqrt_info_ * (Eigen::Vector2d(pts_cam.x() * inv_dep, pts_cam.y() * inv_dep) - uv_norm_);
        if (!residual.allFinite()) {
            return false;
        }

        if (jacobians) {
            Eigen::Matrix<double, 2, 3> reduce;
            reduce << inv_dep, 0.0, -pts_cam.x() * inv_dep2,
                      0.0, inv_dep, -pts_cam.y() * inv_dep2;
            reduce = sqrt_info_ * reduce;

            if (jacobians[0]) {
                Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> j_pose(jacobians[0]);
                Eigen::Matrix<double, 3, 6> jaco_pose;
                jaco_pose.leftCols<3>() = -ric.transpose() * R.transpose();
                jaco_pose.rightCols<3>() = ric.transpose() * Utility::skewSymmetric(pts_imu);
                j_pose.leftCols<6>() = reduce * jaco_pose;
                j_pose.rightCols<1>().setZero();
            }

            if (jacobians[1]) {
                Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> j_ex(jacobians[1]);
                Eigen::Matrix<double, 3, 6> jaco_ex;
                jaco_ex.leftCols<3>() = -ric.transpose();
                jaco_ex.rightCols<3>() = Utility::skewSymmetric(pts_cam);
                j_ex.leftCols<6>() = reduce * jaco_ex;
                j_ex.rightCols<1>().setZero();
            }
        }
        return true;
    }

  private:
    Eigen::Vector3d p_w_;
    Eigen::Vector2d uv_norm_;
    Eigen::Matrix2d sqrt_info_;
};
