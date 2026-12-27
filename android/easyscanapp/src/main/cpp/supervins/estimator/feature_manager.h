/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#ifndef FEATURE_MANAGER_H
#define FEATURE_MANAGER_H

#include <list>
#include <algorithm>
#include <vector>
#include <numeric>
using namespace std;

#include <Eigen/Dense>
using namespace Eigen;

#include "ros_stub.h"
#include "../estimator/ros_stub.h"

#include "parameters.h"
#include "../utility/tic_toc.h"

class FeaturePerFrame
{
  public:
    FeaturePerFrame(const Eigen::Matrix<double, 10, 1> &_point, double td, double cam0_readout_sec = 0.0)
    {
        point.x() = _point(0);
        point.y() = _point(1);
        point.z() = _point(2);
        uv.x() = _point(3);
        uv.y() = _point(4);
        velocity.x() = _point(5); 
        velocity.y() = _point(6); 
        cov_xx = _point(7);
        cov_xy = _point(8);
        cov_yy = _point(9);
        has_cov = std::isfinite(cov_xx) && std::isfinite(cov_xy) && std::isfinite(cov_yy) &&
                  cov_xx > 0.0 && cov_yy > 0.0 && (cov_xx * cov_yy - cov_xy * cov_xy) > 1e-8;
        // Per-row rolling shutter compensation anchored to center-row midpoint (v = ROW / 2):
        // Row v is exposed at dt_row = (v / ROW - 0.5) * cam0_readout_sec relative to the frame's
        // center-row timestamp (t_k + td). Subtracting dt_row from cur_td causes Ceres factors
        // `pts - (td - cur_td) * velocity` to warp every feature back to the center-row pose time
        // while keeping online `td` estimation unbiased at row ROW / 2.
        double dt_row = 0.0;
        if (ROLLING_SHUTTER && std::isfinite(cam0_readout_sec) &&
            cam0_readout_sec > 1e-5 && cam0_readout_sec <= 0.060 &&
            ROW > 0 && std::isfinite(uv.y()))
        {
            const double v_frac = std::max(0.0, std::min(1.0, uv.y() / static_cast<double>(ROW)));
            dt_row = (v_frac - 0.5) * cam0_readout_sec;
        }
        cur_td = td - dt_row;
        is_stereo = false;
    }
    void rightObservation(const Eigen::Matrix<double, 10, 1> &_point)
    {
        pointRight.x() = _point(0);
        pointRight.y() = _point(1);
        pointRight.z() = _point(2);
        uvRight.x() = _point(3);
        uvRight.y() = _point(4);
        velocityRight.x() = _point(5); 
        velocityRight.y() = _point(6); 
        covRight_xx = _point(7);
        covRight_xy = _point(8);
        covRight_yy = _point(9);
        has_cov_right = std::isfinite(covRight_xx) && std::isfinite(covRight_xy) && std::isfinite(covRight_yy) &&
                        covRight_xx > 0.0 && covRight_yy > 0.0 &&
                        (covRight_xx * covRight_yy - covRight_xy * covRight_xy) > 1e-8;
        is_stereo = true;
    }
    double cur_td;
    Vector3d point, pointRight;
    Vector2d uv, uvRight;
    Vector2d velocity, velocityRight;
    double cov_xx = 0.0, cov_xy = 0.0, cov_yy = 0.0;
    bool has_cov = false;
    double covRight_xx = 0.0, covRight_xy = 0.0, covRight_yy = 0.0;
    bool has_cov_right = false;
    bool is_stereo;
    // Cached pair anisotropic sqrt_info against the owning FeaturePerId's current host frame (epoch-guarded).
    mutable uint32_t cached_aniso_epoch = 0;
    mutable bool cached_aniso_used = false;
    mutable Eigen::Matrix2d cached_aniso_W = Eigen::Matrix2d::Identity();
    mutable uint32_t cached_st2_epoch = 0;
    mutable bool cached_st2_used = false;
    mutable Eigen::Matrix2d cached_st2_W = Eigen::Matrix2d::Identity();
    mutable uint32_t cached_st1_epoch = 0;
    mutable bool cached_st1_used = false;
    mutable Eigen::Matrix2d cached_st1_W = Eigen::Matrix2d::Identity();
};

class FeaturePerId
{
  public:
    const int feature_id;
    int start_frame;
    vector<FeaturePerFrame> feature_per_frame;
    int used_num;
    double estimated_depth;
    int solve_flag; // 0 haven't solve yet; 1 solve succ; 2 solve fail;
    uint32_t host_epoch = 1;

    FeaturePerId(int _feature_id, int _start_frame)
        : feature_id(_feature_id), start_frame(_start_frame),
          used_num(0), estimated_depth(-1.0), solve_flag(0)
    {
    }

    bool hasStereoObservation() const
    {
        for (const auto &f : feature_per_frame)
        {
            if (f.is_stereo) return true;
        }
        return false;
    }

    bool isUsableForOpt() const
    {
        const int n = static_cast<int>(feature_per_frame.size());
        if (n >= 4) return true;
        return STEREO && n >= 2 && hasStereoObservation();
    }

    int endFrame();
};

class FeatureManager
{
  public:
    FeatureManager(Matrix3d _Rs[]);

    void setRic(Matrix3d _ric[]);
    void clearState();
    int getFeatureCount();
    bool addFeatureCheckParallax(int frame_count, const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &image, double td, double cam0_readout_sec = 0.0);
    vector<pair<Vector3d, Vector3d>> getCorresponding(int frame_count_l, int frame_count_r);
    //void updateDepth(const VectorXd &x);
    void setDepth(const VectorXd &x);
    void removeFailures();
    void clearDepth();
    VectorXd getDepthVector();
    void triangulate(int frameCnt, Vector3d Ps[], Matrix3d Rs[], Vector3d tic[], Matrix3d ric[], double td = 0.0);
    void triangulatePoint(Eigen::Matrix<double, 3, 4> &Pose0, Eigen::Matrix<double, 3, 4> &Pose1,
                            Eigen::Vector2d &point0, Eigen::Vector2d &point1, Eigen::Vector3d &point_3d);
    void initFramePoseByPnP(int frameCnt, Vector3d Ps[], Matrix3d Rs[], Vector3d tic[], Matrix3d ric[]);
    bool solvePoseByPnP(Eigen::Matrix3d &R_initial, Eigen::Vector3d &P_initial, 
                            vector<cv::Point2f> &pts2D, vector<cv::Point3f> &pts3D,
                            const vector<Eigen::Vector3d> *ptsCov = nullptr);
    void removeBackShiftDepth(Eigen::Matrix3d marg_R, Eigen::Vector3d marg_P, Eigen::Matrix3d new_R, Eigen::Vector3d new_P, double td = 0.0);
    void removeBack();
    void removeFront(int frame_count);
    void removeOutlier(set<int> &outlierIndex);
    list<FeaturePerId> feature;
    int last_track_num;
    double last_average_parallax;
    int new_feature_num;
    int long_track_num;

  private:
    double compensatedParallax2(const FeaturePerId &it_per_id, int frame_count);
    const Matrix3d *Rs;
    Matrix3d ric[2];
    std::vector<std::pair<int, list<FeaturePerId>::iterator>> id_lookup_scratch_;
};

#endif