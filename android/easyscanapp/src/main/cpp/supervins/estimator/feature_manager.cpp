/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "feature_manager.h"
#include <PoseLib/robust.h>

int FeaturePerId::endFrame()
{
    return start_frame + feature_per_frame.size() - 1;
}

FeatureManager::FeatureManager(Matrix3d _Rs[])
    : Rs(_Rs)
{
    for (int i = 0; i < NUM_OF_CAM; i++)
        ric[i].setIdentity();
}

void FeatureManager::setRic(Matrix3d _ric[])
{
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        ric[i] = _ric[i];
    }
}

void FeatureManager::clearState()
{
    feature.clear();
}

int FeatureManager::getFeatureCount()
{
    int cnt = 0;
    for (auto &it : feature)
    {
        it.used_num = it.feature_per_frame.size();
        if (it.isUsableForOpt())
        {
            cnt++;
        }
    }
    return cnt;
}


bool FeatureManager::addFeatureCheckParallax(int frame_count, const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &image, double td, double cam0_readout_sec)
{
    ROS_DEBUG("input feature: %d", (int)image.size());
    ROS_DEBUG("num of feature: %d", getFeatureCount());
    double parallax_sum = 0;
    int parallax_num = 0;
    last_track_num = 0;
    last_average_parallax = 0;
    new_feature_num = 0;
    long_track_num = 0;
    // O(N) two-pointer merge over sorted `image` map (bit-exact equivalent of list::find_if, zero O(N^2) pointer chasing).
    id_lookup_scratch_.clear();
    if (id_lookup_scratch_.capacity() < feature.size())
    {
        id_lookup_scratch_.reserve(feature.size() + 64);
    }
    bool lookup_sorted = true;
    int prev_fid = 0;
    for (auto it = feature.begin(); it != feature.end(); ++it)
    {
        if (!id_lookup_scratch_.empty() && it->feature_id < prev_fid)
            lookup_sorted = false;
        prev_fid = it->feature_id;
        id_lookup_scratch_.emplace_back(it->feature_id, it);
    }
    if (!lookup_sorted)
    {
        std::stable_sort(id_lookup_scratch_.begin(), id_lookup_scratch_.end(),
                         [](const auto &a, const auto &b) { return a.first < b.first; });
    }
    size_t lookup_idx = 0;
    const size_t lookup_n = id_lookup_scratch_.size();

    for (auto &id_pts : image)//遍历左目相机每个特征
    {
        FeaturePerFrame f_per_fra(id_pts.second[0].second, td, cam0_readout_sec);//构建左目观测，即每帧的特征
        assert(id_pts.second[0].first == 0);
        if(id_pts.second.size() == 2)
        {
            f_per_fra.rightObservation(id_pts.second[1].second);//构建右目观测
            assert(id_pts.second[1].first == 1);
        }

        //在所有历史feature中找对应feature_id的特征
        const int feature_id = id_pts.first;
        while (lookup_idx < lookup_n && id_lookup_scratch_[lookup_idx].first < feature_id)
        {
            ++lookup_idx;
        }
        //要是没找到，就创建一个新的特征
        if (lookup_idx >= lookup_n || id_lookup_scratch_[lookup_idx].first != feature_id)
        {
            feature.push_back(FeaturePerId(feature_id, frame_count));
            feature.back().feature_per_frame.push_back(f_per_fra);
            new_feature_num++;//新特征数目加1
        }
        //要是找到了，就插入一个featureperframe，也即feature_id对应的特征点有了新的观测
        else
        {
            auto it = id_lookup_scratch_[lookup_idx].second;
            it->feature_per_frame.push_back(f_per_fra);
            last_track_num++;//历史特征追踪数目加1
            if( it-> feature_per_frame.size() >= 4)//如果该特征点超过4次被观测到，长期追踪数目就加1
                long_track_num++;
        }
    }

    //if (frame_count < 2 || last_track_num < 20)
    //if (frame_count < 2 || last_track_num < 20 || new_feature_num > 0.5 * last_track_num)
    // At 60 Hz with 200-kp XFeat + LighterGlue replenishment, ~65-85 fresh detections are added
    // alongside ~115-135 tracked features every frame (`new_feature_num > 0.5 * last_track_num`),
    // which previously forced MARGIN_OLD on 60/60 frames (~0.25 s window) even when stationary and
    // wiped out multi-view 3D triangulation parallax. Only trigger the replenishment-ratio keyframe
    // rule when tracked features drop below 60; otherwise let MIN_PARALLAX govern keyframing.
    if (frame_count < 2 || last_track_num < 16 || long_track_num < 18 ||
        (last_track_num < 50 && new_feature_num > 0.5 * last_track_num))
        return true;

    for (auto &it_per_id : feature)//遍历每个特征，找到最近两帧才刚刚首次观测到的、最后一次观测是在上一帧的特征点
    {
        if (it_per_id.start_frame <= frame_count - 2 &&
            it_per_id.start_frame + int(it_per_id.feature_per_frame.size()) - 1 >= frame_count - 1)
        {
            parallax_sum += compensatedParallax2(it_per_id, frame_count);//计算特征倒数第二帧和第三帧之间的归一化系下位移，并累积加和
            parallax_num++;
        }
    }

    if (parallax_num == 0)
    {
        return true;
    }
    else
    {
        ROS_DEBUG("parallax_sum: %lf, parallax_num: %d", parallax_sum, parallax_num);
        ROS_DEBUG("current parallax: %lf", parallax_sum / parallax_num * FOCAL_LENGTH);
        last_average_parallax = parallax_sum / parallax_num * FOCAL_LENGTH;//计算平均视差
        return parallax_sum / parallax_num >= MIN_PARALLAX;//平均视差大于等于最小视差的话，这帧就也是关键帧
    }
}

/// @brief 找两帧之间的特征关联
/// @param frame_count_l 前一帧
/// @param frame_count_r 后一帧
/// @return 
vector<pair<Vector3d, Vector3d>> FeatureManager::getCorresponding(int frame_count_l, int frame_count_r)
{
    vector<pair<Vector3d, Vector3d>> corres;
    //遍历每个特征
    for (auto &it : feature)
    {
        if (it.start_frame <= frame_count_l && it.endFrame() >= frame_count_r)//观测到该特征的起始帧要小于等于前一帧，观测到该特征的最后一帧要大于等于后一帧
        {
            Vector3d a = Vector3d::Zero(), b = Vector3d::Zero();
            int idx_l = frame_count_l - it.start_frame;
            int idx_r = frame_count_r - it.start_frame;

            a = it.feature_per_frame[idx_l].point;

            b = it.feature_per_frame[idx_r].point;
            
            corres.push_back(make_pair(a, b));
        }
    }
    return corres;
}

void FeatureManager::setDepth(const VectorXd &x)
{
    int feature_index = -1;
    for (auto &it_per_id : feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!it_per_id.isUsableForOpt())
            continue;

        it_per_id.estimated_depth = 1.0 / x(++feature_index);
        //ROS_INFO("feature id %d , start_frame %d, depth %f ", it_per_id->feature_id, it_per_id-> start_frame, it_per_id->estimated_depth);
        if (it_per_id.estimated_depth < 0)
        {
            it_per_id.solve_flag = 2;
        }
        else
            it_per_id.solve_flag = 1;
    }
}

void FeatureManager::removeFailures()
{
    for (auto it = feature.begin(), it_next = feature.begin();
         it != feature.end(); it = it_next)
    {
        it_next++;
        if (it->solve_flag == 2)
            feature.erase(it);
    }
}

void FeatureManager::clearDepth()
{
    for (auto &it_per_id : feature)
        it_per_id.estimated_depth = -1;
}

VectorXd FeatureManager::getDepthVector()
{
    VectorXd dep_vec(getFeatureCount());
    int feature_index = -1;
    for (auto &it_per_id : feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!it_per_id.isUsableForOpt())
            continue;
#if 1
        // Un-triangulated features keep estimated_depth == -1.0 so PnP and the stereo init guard
        // never mistake them for triangulated landmarks; seed Ceres positively with 1/INIT_DEPTH.
        const double d = (std::isfinite(it_per_id.estimated_depth) && it_per_id.estimated_depth > 0.0)
                             ? it_per_id.estimated_depth
                             : INIT_DEPTH;
        dep_vec(++feature_index) = 1.0 / d;
#else
        dep_vec(++feature_index) = it_per_id->estimated_depth;
#endif
    }
    return dep_vec;
}


void FeatureManager::triangulatePoint(Eigen::Matrix<double, 3, 4> &Pose0, Eigen::Matrix<double, 3, 4> &Pose1,
                        Eigen::Vector2d &point0, Eigen::Vector2d &point1, Eigen::Vector3d &point_3d)
{
    Eigen::Matrix4d design_matrix = Eigen::Matrix4d::Zero();
    design_matrix.row(0) = point0[0] * Pose0.row(2) - Pose0.row(0);
    design_matrix.row(1) = point0[1] * Pose0.row(2) - Pose0.row(1);
    design_matrix.row(2) = point1[0] * Pose1.row(2) - Pose1.row(0);
    design_matrix.row(3) = point1[1] * Pose1.row(2) - Pose1.row(1);
    Eigen::Vector4d triangulated_point;
    triangulated_point =
              design_matrix.jacobiSvd(Eigen::ComputeFullV).matrixV().rightCols<1>();
    point_3d(0) = triangulated_point(0) / triangulated_point(3);
    point_3d(1) = triangulated_point(1) / triangulated_point(3);
    point_3d(2) = triangulated_point(2) / triangulated_point(3);
}


bool FeatureManager::solvePoseByPnP(Eigen::Matrix3d &R, Eigen::Vector3d &P, 
                                      vector<cv::Point2f> &pts2D, vector<cv::Point3f> &pts3D)
{
    Eigen::Matrix3d R_initial;
    Eigen::Vector3d P_initial;

    // w_T_cam ---> cam_T_w 
    R_initial = R.inverse();
    P_initial = -(R_initial * P);

    if (int(pts2D.size()) < 6)
    {
        return false;
    }
    const double reprojThresh = 4.0 / std::max(150.0, FOCAL_LENGTH);
    std::vector<poselib::Point3D> pObj;
    std::vector<poselib::Point2D> pImg;
    pObj.reserve(pts3D.size());
    pImg.reserve(pts2D.size());
    for (size_t k = 0; k < pts3D.size(); ++k)
    {
        pObj.emplace_back(pts3D[k].x, pts3D[k].y, pts3D[k].z);
        pImg.emplace_back(pts2D[k].x, pts2D[k].y);
    }
    // PoseLib LambdaTwist P3P MSAC LO-RANSAC (seeded from VIO prior) + Cauchy LM refinement.
    poselib::RansacOptions ransacOpt;
    ransacOpt.max_iterations = 300;
    ransacOpt.min_iterations = 30;
    ransacOpt.success_prob = 0.99;
    ransacOpt.max_reproj_error = reprojThresh;
    ransacOpt.score_initial_model = true;
    ransacOpt.seed = 42;

    poselib::CameraPose pose(R_initial, P_initial);
    std::vector<char> inliers;
    const poselib::RansacStats stats = poselib::ransac_pnp(pImg, pObj, ransacOpt, &pose, &inliers);
    if (stats.num_inliers < 6 || inliers.size() != pts3D.size())
    {
        return false;
    }
    std::vector<poselib::Point3D> inlier3D;
    std::vector<poselib::Point2D> inlier2D;
    inlier3D.reserve(stats.num_inliers);
    inlier2D.reserve(stats.num_inliers);
    for (size_t k = 0; k < inliers.size(); ++k)
    {
        if (inliers[k])
        {
            inlier3D.push_back(pObj[k]);
            inlier2D.push_back(pImg[k]);
        }
    }
    if ((int)inlier3D.size() >= 6)
    {
        poselib::BundleOptions bundleOpt;
        bundleOpt.loss_type = poselib::BundleOptions::CAUCHY;
        bundleOpt.loss_scale = reprojThresh;
        poselib::bundle_adjust(inlier2D, inlier3D, &pose, bundleOpt);
    }

    const Eigen::Matrix3d R_pnp = pose.R();
    const Eigen::Vector3d T_pnp = pose.t;

    // cam_T_w ---> w_T_cam
    Eigen::Matrix3d R_out = R_pnp.transpose();
    Eigen::Vector3d P_out = R_out * (-T_pnp);
    if (!R_out.allFinite() || !P_out.allFinite() || (P_out - P).norm() > 1.5)
    {
        return false;
    }
    R = R_out;
    P = P_out;

    return true;
}

void FeatureManager::initFramePoseByPnP(int frameCnt, Vector3d Ps[], Matrix3d Rs[], Vector3d tic[], Matrix3d ric[])
{

    if(frameCnt > 0)
    {
        vector<cv::Point2f> pts2D;
        vector<cv::Point3f> pts3D;
        for (auto &it_per_id : feature)
        {
            if (it_per_id.estimated_depth > 0)
            {
                int index = frameCnt - it_per_id.start_frame;
                if((int)it_per_id.feature_per_frame.size() >= index + 1)
                {
                    Vector3d ptsInCam = ric[0] * (it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth) + tic[0];
                    Vector3d ptsInWorld = Rs[it_per_id.start_frame] * ptsInCam + Ps[it_per_id.start_frame];

                    cv::Point3f point3d(ptsInWorld.x(), ptsInWorld.y(), ptsInWorld.z());
                    cv::Point2f point2d(it_per_id.feature_per_frame[index].point.x(), it_per_id.feature_per_frame[index].point.y());
                    pts3D.push_back(point3d);
                    pts2D.push_back(point2d); 
                }
            }
        }
        Eigen::Matrix3d RCam;
        Eigen::Vector3d PCam;
        // trans to w_T_cam
        RCam = Rs[frameCnt - 1] * ric[0];
        PCam = Rs[frameCnt - 1] * tic[0] + Ps[frameCnt - 1];

        if(solvePoseByPnP(RCam, PCam, pts2D, pts3D))
        {
            // trans to w_T_imu
            Rs[frameCnt] = RCam * ric[0].transpose(); 
            Ps[frameCnt] = -RCam * ric[0].transpose() * tic[0] + PCam;

            Eigen::Quaterniond Q(Rs[frameCnt]);
            //cout << "frameCnt: " << frameCnt <<  " pnp Q " << Q.w() << " " << Q.vec().transpose() << endl;
            //cout << "frameCnt: " << frameCnt << " pnp P " << Ps[frameCnt].transpose() << endl;
        }
    }
}

void FeatureManager::triangulate(int frameCnt, Vector3d Ps[], Matrix3d Rs[], Vector3d tic[], Matrix3d ric[], double td)
{
    constexpr int kMaxWin = WINDOW_SIZE + 1;
    const int n_win = std::max(1, std::min(frameCnt + 1, kMaxWin));
    Eigen::Matrix3d R_wc0[kMaxWin], R_cw0[kMaxWin];
    Eigen::Vector3d t_wc0[kMaxWin], t_cw0[kMaxWin];
    Eigen::Matrix3d R_wc1[kMaxWin], R_cw1[kMaxWin];
    Eigen::Vector3d t_wc1[kMaxWin], t_cw1[kMaxWin];
    for (int k = 0; k < n_win; ++k)
    {
        R_wc0[k] = Rs[k] * ric[0];
        t_wc0[k] = Ps[k] + Rs[k] * tic[0];
        R_cw0[k] = R_wc0[k].transpose();
        t_cw0[k] = -R_cw0[k] * t_wc0[k];
        if (STEREO)
        {
            R_wc1[k] = Rs[k] * ric[1];
            t_wc1[k] = Ps[k] + Rs[k] * tic[1];
            R_cw1[k] = R_wc1[k].transpose();
            t_cw1[k] = -R_cw1[k] * t_wc1[k];
        }
    }

    for (auto &it_per_id : feature)
    {
        if (it_per_id.estimated_depth > 0)
            continue;

        if (STEREO && it_per_id.hasStereoObservation())
        {
            const int imu_host = it_per_id.start_frame;
            const int n_obs = static_cast<int>(it_per_id.feature_per_frame.size());
            if (imu_host >= 0 && imu_host < n_win && n_obs >= 1)
            {
                constexpr int kMaxViews = 2 * kMaxWin;
                using MultiSvdMat = Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::ColMajor, 2 * kMaxViews, 4>;

                Eigen::Matrix<double, 3, 4> view_P[kMaxViews];
                Eigen::Vector2d view_xy[kMaxViews];
                int stereo_ks[kMaxWin];
                int n_views = 0;
                int n_stereo = 0;
                const bool apply_rs = (n_obs > 1 && ROLLING_SHUTTER && std::isfinite(td));

                // Collect ALL valid left (cam0) and right (cam1) observations across the window
                // expressed in the host cam0 coordinate frame for well-conditioned multi-view DLT/SVD.
                for (int k = 0; k < n_obs; ++k)
                {
                    const int imu_j = imu_host + k;
                    if (imu_j < 0 || imu_j >= n_win)
                        break;
                    const FeaturePerFrame &fk = it_per_id.feature_per_frame[k];
                    const double dt_rs = (apply_rs && std::isfinite(fk.cur_td)) ? (td - fk.cur_td) : 0.0;

                    // Left camera observation (cam0 at imu_j)
                    Eigen::Vector3d pt_l = fk.point;
                    if (dt_rs != 0.0 && fk.velocity.allFinite())
                    {
                        pt_l.x() -= dt_rs * fk.velocity.x();
                        pt_l.y() -= dt_rs * fk.velocity.y();
                    }
                    if (pt_l.allFinite() && std::fabs(pt_l.z()) > 1e-6 && n_views < kMaxViews)
                    {
                        Eigen::Matrix<double, 3, 4> P0;
                        if (imu_j == imu_host)
                        {
                            P0.leftCols<3>().setIdentity();
                            P0.rightCols<1>().setZero();
                        }
                        else
                        {
                            P0.leftCols<3>() = R_cw0[imu_j] * R_wc0[imu_host];
                            P0.rightCols<1>() = R_cw0[imu_j] * (t_wc0[imu_host] - t_wc0[imu_j]);
                        }
                        view_P[n_views] = P0;
                        view_xy[n_views] = Eigen::Vector2d(pt_l.x() / pt_l.z(), pt_l.y() / pt_l.z());
                        ++n_views;
                    }

                    // Right camera observation (cam1 at imu_j, when stereo-matched)
                    if (fk.is_stereo)
                    {
                        if (n_stereo < kMaxWin)
                            stereo_ks[n_stereo++] = k;
                        Eigen::Vector3d pt_r = fk.pointRight;
                        if (dt_rs != 0.0 && fk.velocityRight.allFinite())
                        {
                            pt_r.x() -= dt_rs * fk.velocityRight.x();
                            pt_r.y() -= dt_rs * fk.velocityRight.y();
                        }
                        if (pt_r.allFinite() && std::fabs(pt_r.z()) > 1e-6 && n_views < kMaxViews)
                        {
                            Eigen::Matrix<double, 3, 4> P1;
                            P1.leftCols<3>() = R_cw1[imu_j] * R_wc0[imu_host];
                            P1.rightCols<1>() = R_cw1[imu_j] * (t_wc0[imu_host] - t_wc1[imu_j]);
                            view_P[n_views] = P1;
                            view_xy[n_views] = Eigen::Vector2d(pt_r.x() / pt_r.z(), pt_r.y() / pt_r.z());
                            ++n_views;
                        }
                    }
                }

                const double focal_px = std::max(150.0, FOCAL_LENGTH);
                constexpr double kMaxTriangReprojPx = 12.0;

                // 1) Multi-view stereo+mono DLT/SVD triangulation across all window cameras.
                if (n_views >= 2)
                {
                    MultiSvdMat svd_A(2 * n_views, 4);
                    for (int vi = 0; vi < n_views; ++vi)
                    {
                        const Eigen::Vector3d f = Eigen::Vector3d(view_xy[vi].x(), view_xy[vi].y(), 1.0).normalized();
                        svd_A.row(2 * vi + 0) = f[0] * view_P[vi].row(2) - f[2] * view_P[vi].row(0);
                        svd_A.row(2 * vi + 1) = f[1] * view_P[vi].row(2) - f[2] * view_P[vi].row(1);
                    }
                    const Eigen::Vector4d svd_v =
                        Eigen::JacobiSVD<MultiSvdMat>(svd_A, Eigen::ComputeFullV).matrixV().rightCols<1>();
                    if (std::fabs(svd_v[3]) > 1e-9)
                    {
                        const Eigen::Vector3d p_host = svd_v.head<3>() / svd_v[3];
                        const double depth = p_host.z();
                        if (p_host.allFinite() && depth > 0.08 && depth < 20.0)
                        {
                            bool views_ok = true;
                            double err_sq_sum = 0.0;
                            for (int vi = 0; vi < n_views; ++vi)
                            {
                                const Eigen::Vector3d pc = view_P[vi].leftCols<3>() * p_host + view_P[vi].rightCols<1>();
                                if (!pc.allFinite() || pc.z() <= 0.02)
                                {
                                    views_ok = false;
                                    break;
                                }
                                const double e_px = std::hypot(
                                    pc.x() / pc.z() - view_xy[vi].x(),
                                    pc.y() / pc.z() - view_xy[vi].y()) * focal_px;
                                if (!std::isfinite(e_px))
                                {
                                    views_ok = false;
                                    break;
                                }
                                err_sq_sum += e_px * e_px;
                            }
                            if (views_ok)
                            {
                                const double rms_px = std::sqrt(err_sq_sum / static_cast<double>(n_views));
                                if (std::isfinite(rms_px) && rms_px < kMaxTriangReprojPx)
                                {
                                    it_per_id.estimated_depth = depth;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 2) Fallback: best single-stereo pair across the window (guards against an
                //    unrefined intermediate pose or single outlier view during initialization).
                double best_depth = -1.0;
                double best_pair_rms = 1e9;
                for (int si = 0; si < n_stereo; ++si)
                {
                    const int k = stereo_ks[si];
                    const int imu_s = imu_host + k;
                    if (imu_s < 0 || imu_s >= n_win)
                        continue;

                    Eigen::Matrix<double, 3, 4> leftPose;
                    leftPose.leftCols<3>() = R_cw0[imu_s];
                    leftPose.rightCols<1>() = t_cw0[imu_s];

                    Eigen::Matrix<double, 3, 4> rightPose;
                    rightPose.leftCols<3>() = R_cw1[imu_s];
                    rightPose.rightCols<1>() = t_cw1[imu_s];

                    Eigen::Vector2d point0 = it_per_id.feature_per_frame[k].point.head(2);
                    Eigen::Vector2d point1 = it_per_id.feature_per_frame[k].pointRight.head(2);
                    Eigen::Vector3d point3d;
                    triangulatePoint(leftPose, rightPose, point0, point1, point3d);
                    if (!point3d.allFinite())
                        continue;

                    const Eigen::Vector3d p_l = R_cw0[imu_s] * point3d + t_cw0[imu_s];
                    const Eigen::Vector3d p_r = R_cw1[imu_s] * point3d + t_cw1[imu_s];
                    if (!p_l.allFinite() || !p_r.allFinite() || p_l.z() <= 0.02 || p_r.z() <= 0.02)
                        continue;

                    const Eigen::Vector3d hostPoint = R_cw0[imu_host] * (point3d - t_wc0[imu_host]);
                    const double depth = hostPoint.z();
                    if (!std::isfinite(depth) || depth <= 0.08 || depth >= 20.0)
                        continue;

                    const double e_l = std::hypot(p_l.x() / p_l.z() - point0.x(), p_l.y() / p_l.z() - point0.y()) * focal_px;
                    const double e_r = std::hypot(p_r.x() / p_r.z() - point1.x(), p_r.y() / p_r.z() - point1.y()) * focal_px;
                    const double pair_rms = std::sqrt(0.5 * (e_l * e_l + e_r * e_r));
                    if (std::isfinite(pair_rms) && pair_rms < kMaxTriangReprojPx && pair_rms < best_pair_rms)
                    {
                        best_pair_rms = pair_rms;
                        best_depth = depth;
                    }
                }
                if (best_depth > 0.0)
                {
                    it_per_id.estimated_depth = best_depth;
                    continue;
                }
            }
            // Leave estimated_depth = -1.0 on failed stereo so later stereo obs or mono SVD can retry
            // instead of poisoning initFramePoseByPnP / stereo init guard with INIT_DEPTH (5.0 m).
        }
        // Monocular multi-view SVD triangulation over all frames observing this feature
        // (including non-stereo peripheral UW features in STEREO mode once used_num >= 4).
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (it_per_id.used_num < 4)
            continue;

        const int imu_i = it_per_id.start_frame;
        if (imu_i < 0 || imu_i + it_per_id.used_num > n_win)
            continue;

        const Eigen::Vector3d &t0 = t_wc0[imu_i];
        const Eigen::Matrix3d &R0_T = R_cw0[imu_i];
        // Pre-check 3 mm baseline BEFORE building svd_A / running SVD (||R0^T(t1-t0)|| == ||t1-t0||).
        double max_baseline_sq = 0.0;
        for (int k = 1; k < it_per_id.used_num; ++k)
        {
            const double d2 = (t_wc0[imu_i + k] - t0).squaredNorm();
            if (d2 > max_baseline_sq) max_baseline_sq = d2;
        }
        if (max_baseline_sq < (0.003 * 0.003))
            continue;

        // Stack-allocated fixed-max-row matrix (zero heap malloc) + exact JacobiSVD (un-squared conditioning).
        using SvdMat = Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::ColMajor, 2 * kMaxWin, 4>;
        SvdMat svd_A(2 * it_per_id.used_num, 4);
        int svd_idx = 0;
        int imu_j = imu_i - 1;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            const Eigen::Vector3d t = R0_T * (t_wc0[imu_j] - t0);
            const Eigen::Matrix3d R_T = R_cw0[imu_j] * R_wc0[imu_i];
            Eigen::Matrix<double, 3, 4> P;
            P.leftCols<3>() = R_T;
            P.rightCols<1>() = -R_T * t;
            // Apply rolling-shutter center-row warp matching Ceres projection factors.
            Eigen::Vector3d pt_rs = it_per_frame.point;
            if (ROLLING_SHUTTER && std::isfinite(td) && std::isfinite(it_per_frame.cur_td))
            {
                const double dt_rs = td - it_per_frame.cur_td;
                pt_rs.x() -= dt_rs * it_per_frame.velocity.x();
                pt_rs.y() -= dt_rs * it_per_frame.velocity.y();
            }
            Eigen::Vector3d f = pt_rs.normalized();
            svd_A.row(svd_idx++) = f[0] * P.row(2) - f[2] * P.row(0);
            svd_A.row(svd_idx++) = f[1] * P.row(2) - f[2] * P.row(1);
        }
        ROS_ASSERT(svd_idx == svd_A.rows());
        Eigen::Vector4d svd_V = Eigen::JacobiSVD<SvdMat>(svd_A, Eigen::ComputeFullV).matrixV().rightCols<1>();
        double svd_method = (std::fabs(svd_V[3]) > 1e-9) ? (svd_V[2] / svd_V[3]) : -1.0;

        if (std::isfinite(svd_method) && svd_method > 0.1 && svd_method < 50.0)
        {
            it_per_id.estimated_depth = svd_method;
        }
        // Else leave estimated_depth = -1.0 so it retries once baseline >= 3 mm instead of
        // stamping fake 5.0 m depth onto stationary tracks (P0-05).
    }
}

void FeatureManager::removeOutlier(set<int> &outlierIndex)
{
    std::set<int>::iterator itSet;
    for (auto it = feature.begin(), it_next = feature.begin();
         it != feature.end(); it = it_next)
    {
        it_next++;
        int index = it->feature_id;
        itSet = outlierIndex.find(index);
        if(itSet != outlierIndex.end())
        {
            feature.erase(it);
            //printf("remove outlier %d \n", index);
        }
    }
}

void FeatureManager::removeBackShiftDepth(Eigen::Matrix3d marg_R, Eigen::Vector3d marg_P, Eigen::Matrix3d new_R, Eigen::Vector3d new_P, double td)
{
    for (auto it = feature.begin(), it_next = feature.begin();
         it != feature.end(); it = it_next)
    {
        it_next++;

        if (it->start_frame != 0)
            it->start_frame--;
        else
        {
            Eigen::Vector3d uv_i = it->feature_per_frame[0].point;
            if (ROLLING_SHUTTER && std::isfinite(td) && std::isfinite(it->feature_per_frame[0].cur_td))
            {
                const double dt_rs = td - it->feature_per_frame[0].cur_td;
                uv_i.x() -= dt_rs * it->feature_per_frame[0].velocity.x();
                uv_i.y() -= dt_rs * it->feature_per_frame[0].velocity.y();
            }
            it->feature_per_frame.erase(it->feature_per_frame.begin());
            ++it->host_epoch;
            if (it->feature_per_frame.size() < 2)
            {
                feature.erase(it);
                continue;
            }
            else if (it->estimated_depth > 0.0)
            {
                Eigen::Vector3d pts_i = uv_i * it->estimated_depth;
                Eigen::Vector3d w_pts_i = marg_R * pts_i + marg_P;
                Eigen::Vector3d pts_j = new_R.transpose() * (w_pts_i - new_P);
                double dep_j = pts_j(2);
                if (std::isfinite(dep_j) && dep_j > 0.05)
                    it->estimated_depth = dep_j;
                else
                    it->estimated_depth = -1.0;
            }
        }
    }
}

void FeatureManager::removeBack()
{
    for (auto it = feature.begin(), it_next = feature.begin();
         it != feature.end(); it = it_next)
    {
        it_next++;

        if (it->start_frame != 0)
            it->start_frame--;
        else
        {
            it->feature_per_frame.erase(it->feature_per_frame.begin());
            ++it->host_epoch;
            if (it->feature_per_frame.size() == 0)
                feature.erase(it);
        }
    }
}

void FeatureManager::removeFront(int frame_count)
{
    for (auto it = feature.begin(), it_next = feature.begin(); it != feature.end(); it = it_next)
    {
        it_next++;

        if (it->start_frame == frame_count)
        {
            it->start_frame--;
        }
        else
        {
            int j = WINDOW_SIZE - 1 - it->start_frame;
            if (it->endFrame() < frame_count - 1)
                continue;
            it->feature_per_frame.erase(it->feature_per_frame.begin() + j);
            if (it->feature_per_frame.size() == 0)
            {
                feature.erase(it);
            }
            else if (j == 0)
            {
                // Host observation was erased (start_frame == WINDOW_SIZE - 1); reset depth so it
                // is re-triangulated in its new host frame rather than keeping a stale frame's depth.
                ++it->host_epoch;
                it->estimated_depth = -1.0;
                it->solve_flag = 0;
            }
        }
    }
}

/// @brief 视差补偿
/// @param it_per_id 
/// @param frame_count 
/// @return 
double FeatureManager::compensatedParallax2(const FeaturePerId &it_per_id, int frame_count)
{
    //check the second last frame is keyframe or not
    //parallax betwwen seconde last frame and third last frame
    //计算倒数第二帧和倒数第三帧该特征的视差
    const FeaturePerFrame &frame_i = it_per_id.feature_per_frame[frame_count - 2 - it_per_id.start_frame];
    const FeaturePerFrame &frame_j = it_per_id.feature_per_frame[frame_count - 1 - it_per_id.start_frame];

    double ans = 0;
    Vector3d p_j = frame_j.point;

    double dep_j = p_j(2);
    double u_j = (std::fabs(dep_j) > 1e-6) ? (p_j(0) / dep_j) : p_j(0);
    double v_j = (std::fabs(dep_j) > 1e-6) ? (p_j(1) / dep_j) : p_j(1);

    Vector3d p_i = frame_i.point;
    Vector3d p_i_comp = p_i;

    const int r_i = frame_count - 2;
    const int r_j = frame_count - 1;
    if (Rs != nullptr && r_i >= 0 && r_j <= WINDOW_SIZE &&
        Rs[r_i].allFinite() && Rs[r_j].allFinite() && ric[0].allFinite())
    {
        const Vector3d rot_comp = ric[0].transpose() * Rs[r_j].transpose() * Rs[r_i] * ric[0] * p_i;
        if (rot_comp.allFinite() && rot_comp.z() > 0.1)
        {
            p_i_comp = rot_comp;
        }
    }
    double dep_i = p_i(2);

    double u_i = p_i(0) / dep_i;
    double v_i = p_i(1) / dep_i;
    double du = u_i - u_j, dv = v_i - v_j;

    double dep_i_comp = p_i_comp(2);

    double u_i_comp = p_i_comp(0) / dep_i_comp;
    double v_i_comp = p_i_comp(1) / dep_i_comp;
    double du_comp = u_i_comp - u_j, dv_comp = v_i_comp - v_j;

    ans = max(ans, sqrt(min(du * du + dv * dv, du_comp * du_comp + dv_comp * dv_comp)));

    return ans;
}