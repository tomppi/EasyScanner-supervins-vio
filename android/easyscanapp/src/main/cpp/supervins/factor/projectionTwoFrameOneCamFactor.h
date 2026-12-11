/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *
 * Author: Qin Tong (qintonguav@gmail.com)
 *******************************************************/

#pragma once

#include "../estimator/ros_stub.h"
#include <ceres/ceres.h>
#include <Eigen/Dense>
#include "../utility/utility.h"
#include "../utility/tic_toc.h"
#include "../estimator/parameters.h"

class ProjectionTwoFrameOneCamFactor : public ceres::SizedCostFunction<2, 7, 7, 7, 1, 1>
{
  public:
    ProjectionTwoFrameOneCamFactor(const Eigen::Vector3d &_pts_i, const Eigen::Vector3d &_pts_j,
    				   const Eigen::Vector2d &_velocity_i, const Eigen::Vector2d &_velocity_j,
    				   const double _td_i, const double _td_j,
    				   const Eigen::Matrix2d *_sqrt_info_override = nullptr);
    virtual bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const;
    void check(double **parameters);

    /**
     * Converts a 2x2 pixel-space keypoint covariance Sigma_px = [[sxx, sxy], [sxy, syy]] (640x480 px^2)
     * from RaCo-C into a bounded anisotropic square-root information matrix for normalized-plane residuals:
     *   Sigma_eff = Sigma_px + sigma_floor^2 * I,  sigma_k clamped to [0.85, 5.0] px
     *   sqrt_info = FOCAL_LENGTH * Sigma_eff^(-1/2)
     * Falls back to static isotropic `sqrt_info` (FOCAL_LENGTH / 1.5 * I) if invalid.
     */
    static Eigen::Matrix2d computeAnisotropicSqrtInfo(double sxx, double sxy, double syy);

    Eigen::Vector3d pts_i, pts_j;
    Eigen::Vector3d velocity_i, velocity_j;
    double td_i, td_j;
    Eigen::Matrix<double, 2, 3> tangent_base;
    Eigen::Matrix2d sqrt_info_local;
    static Eigen::Matrix2d sqrt_info;
    static double sum_t;
};
