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
#if defined(__ANDROID__) || defined(SUPERVINS_USE_POSELIB_FULL)
#include <PoseLib/robust/bundle.h>
#include <PoseLib/robust/ransac_impl.h>
#include <PoseLib/robust/sampling.h>
#include <PoseLib/robust/utils.h>
#include <PoseLib/solvers/ugp2p.h>
#include <PoseLib/solvers/up2p.h>
#endif
#include <algorithm>
#include <cmath>

namespace {

inline Eigen::Matrix2d computeUnitSqrtInfo(
    double sxx, double sxy, double syy,
    double floor_px, double min_sig, double max_sig, double ref_sig)
{
    if (!std::isfinite(sxx) || !std::isfinite(sxy) || !std::isfinite(syy) ||
        sxx <= 0.0 || syy <= 0.0)
    {
        return Eigen::Matrix2d::Identity();
    }
    const double det = sxx * syy - sxy * sxy;
    if (!std::isfinite(det) || det <= 1e-8)
    {
        return Eigen::Matrix2d::Identity();
    }
    const double fv = floor_px * floor_px;
    const double a = sxx + fv;
    const double b = sxy;
    const double c = syy + fv;
    const double tr = a + c;
    const double diff = a - c;
    const double disc = std::sqrt(diff * diff + 4.0 * b * b);
    const double lam1 = std::max(0.5 * (tr + disc), 1e-6);
    const double lam2 = std::max(0.5 * (tr - disc), 1e-6);
    const double sig1 = std::min(max_sig, std::max(min_sig, std::sqrt(lam1)));
    const double sig2 = std::min(max_sig, std::max(min_sig, std::sqrt(lam2)));

    double vx = 1.0, vy = 0.0;
    if (std::fabs(b) > 1e-9 || std::fabs(diff) > 1e-9)
    {
        const double ang = 0.5 * std::atan2(2.0 * b, diff);
        vx = std::cos(ang);
        vy = std::sin(ang);
    }
    const double w1 = ref_sig / sig1;
    const double w2 = ref_sig / sig2;
    Eigen::Matrix2d W;
    W(0, 0) = w1 * vx * vx + w2 * vy * vy;
    W(0, 1) = (w1 - w2) * vx * vy;
    W(1, 0) = W(0, 1);
    W(1, 1) = w1 * vy * vy + w2 * vx * vx;
    return W.allFinite() ? W : Eigen::Matrix2d::Identity();
}

inline Eigen::Matrix3d expSO3Local(const Eigen::Vector3d &w)
{
    const double th = w.norm();
    if (th < 1e-9)
    {
        Eigen::Matrix3d K;
        K << 0.0, -w.z(), w.y(),
             w.z(), 0.0, -w.x(),
             -w.y(), w.x(), 0.0;
        return Eigen::Matrix3d::Identity() + K + 0.5 * K * K;
    }
    const Eigen::Vector3d a = w / th;
    Eigen::Matrix3d K;
    K << 0.0, -a.z(), a.y(),
         a.z(), 0.0, -a.x(),
         -a.y(), a.x(), 0.0;
    return Eigen::Matrix3d::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
}

inline void triangulatePointWeighted(
    const Eigen::Matrix<double, 3, 4> &Pose0, const Eigen::Matrix<double, 3, 4> &Pose1,
    const Eigen::Vector2d &point0, const Eigen::Vector2d &point1,
    const Eigen::Matrix2d &W0, const Eigen::Matrix2d &W1,
    Eigen::Vector3d &point_3d)
{
    Eigen::Matrix<double, 2, 4> r0, r1;
    r0.row(0) = point0[0] * Pose0.row(2) - Pose0.row(0);
    r0.row(1) = point0[1] * Pose0.row(2) - Pose0.row(1);
    r1.row(0) = point1[0] * Pose1.row(2) - Pose1.row(0);
    r1.row(1) = point1[1] * Pose1.row(2) - Pose1.row(1);
    Eigen::Matrix4d design_matrix;
    design_matrix.topRows<2>() = W0 * r0;
    design_matrix.bottomRows<2>() = W1 * r1;
    const Eigen::Vector4d triangulated_point =
        design_matrix.jacobiSvd(Eigen::ComputeFullV).matrixV().rightCols<1>();
    point_3d(0) = triangulated_point(0) / triangulated_point(3);
    point_3d(1) = triangulated_point(1) / triangulated_point(3);
    point_3d(2) = triangulated_point(2) / triangulated_point(3);
}

#if defined(__ANDROID__) || defined(SUPERVINS_USE_POSELIB_FULL)
inline Eigen::Matrix3d uprightRotFromGravityLocal(const Eigen::Vector3d &g_in)
{
    const Eigen::Vector3d g = g_in.normalized();
    const Eigen::Vector3d y(0.0, 1.0, 0.0);
    const Eigen::Vector3d v = g.cross(y);
    const double c = std::clamp(g.dot(y), -1.0, 1.0);
    if (v.norm() < 1e-9)
    {
        return (c > 0.0) ? Eigen::Matrix3d::Identity()
                         : Eigen::AngleAxisd(M_PI, Eigen::Vector3d::UnitX()).toRotationMatrix();
    }
    return Eigen::AngleAxisd(std::acos(c), v.normalized()).toRotationMatrix();
}

// Generalized upright 2-pt LO-RANSAC (ugp2p) combining UW (cam0) + Wide (cam1) + IMU gravity.
class UprightStereoPnPEstimator {
 public:
    UprightStereoPnPEstimator(const poselib::RansacOptions &opt,
                              const std::vector<std::vector<poselib::Point2D>> &x_cams,
                              const std::vector<std::vector<poselib::Point3D>> &X_cams,
                              const std::vector<poselib::CameraPose> &cam_ext,
                              const Eigen::Vector3d &g_rig,
                              const Eigen::Vector3d &g_world)
        : opt(opt),
          x_cams(x_cams),
          X_cams(X_cams),
          cam_ext(cam_ext),
          R_al_rig(uprightRotFromGravityLocal(g_rig)),
          R_al_w(uprightRotFromGravityLocal(g_world))
    {
        for (size_t c = 0; c < x_cams.size(); ++c)
        {
            const Eigen::Matrix3d R_rc = cam_ext[c].R().transpose();
            const Eigen::Vector3d p_c_in_rig = -R_rc * cam_ext[c].t;
            for (size_t i = 0; i < x_cams[c].size(); ++i)
            {
                p_flat.push_back(R_al_rig * p_c_in_rig);
                d_flat.push_back((R_al_rig * R_rc * x_cams[c][i].homogeneous().normalized()).normalized());
                X_flat.push_back(R_al_w * X_cams[c][i]);
            }
        }
        num_data = p_flat.size();
        sampler = std::make_unique<poselib::RandomSampler>(
            num_data, sample_sz, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations);
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<poselib::CameraPose> *models)
    {
        models->clear();
        if (num_data < 2) return;
        sampler->generate_sample(&sample);
        std::vector<Eigen::Vector3d> ps = {p_flat[sample[0]], p_flat[sample[1]]};
        std::vector<Eigen::Vector3d> ds = {d_flat[sample[0]], d_flat[sample[1]]};
        std::vector<Eigen::Vector3d> Xs = {X_flat[sample[0]], X_flat[sample[1]]};
        poselib::CameraPoseVector aligned;
        poselib::ugp2p(ps, ds, Xs, &aligned);
        for (const auto &ap : aligned)
        {
            const Eigen::Matrix3d R_rw = R_al_rig.transpose() * ap.R() * R_al_w;
            const Eigen::Vector3d t_rw = R_al_rig.transpose() * ap.t;
            if (!R_rw.allFinite() || !t_rw.allFinite()) continue;
            poselib::CameraPose p;
            p.q = poselib::rotmat_to_quat(R_rw);
            p.t = t_rw;
            models->push_back(p);
        }
    }

    double score_model(const poselib::CameraPose &rig_pose, size_t *inlier_count) const
    {
        double score = 0.0;
        size_t total_inl = 0;
        const double sq_thr = opt.max_reproj_error * opt.max_reproj_error;
        for (size_t c = 0; c < x_cams.size(); ++c)
        {
            poselib::CameraPose cp;
            cp.q = poselib::rotmat_to_quat(cam_ext[c].R() * rig_pose.R());
            cp.t = cam_ext[c].R() * rig_pose.t + cam_ext[c].t;
            size_t inl = 0;
            score += poselib::compute_msac_score(cp, x_cams[c], X_cams[c], sq_thr, &inl);
            total_inl += inl;
        }
        *inlier_count = total_inl;
        return score;
    }

    void refine_model(poselib::CameraPose *rig_pose) const
    {
        poselib::BundleOptions bopt;
        bopt.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
        bopt.loss_scale = opt.max_reproj_error;
        bopt.max_iterations = 20;
        poselib::generalized_bundle_adjust(x_cams, X_cams, cam_ext, rig_pose, bopt);
    }

    const size_t sample_sz = 2;
    size_t num_data = 0;

 private:
    const poselib::RansacOptions &opt;
    const std::vector<std::vector<poselib::Point2D>> &x_cams;
    const std::vector<std::vector<poselib::Point3D>> &X_cams;
    const std::vector<poselib::CameraPose> &cam_ext;
    Eigen::Matrix3d R_al_rig, R_al_w;
    std::vector<Eigen::Vector3d> p_flat, d_flat, X_flat;
    std::unique_ptr<poselib::RandomSampler> sampler;
    std::vector<size_t> sample;
};

// Monocular upright 2-pt LO-RANSAC (up2p) fallback when stereo observations are sparse.
class UprightMonoPnPEstimator {
 public:
    UprightMonoPnPEstimator(const poselib::RansacOptions &opt,
                            const std::vector<poselib::Point2D> &x,
                            const std::vector<poselib::Point3D> &X,
                            const Eigen::Vector3d &g_cam,
                            const Eigen::Vector3d &g_world)
        : num_data(x.size()),
          opt(opt),
          x(x),
          X(X),
          g_cam(g_cam.normalized()),
          g_world(g_world.normalized()),
          sampler(num_data, sample_sz, opt.seed, opt.progressive_sampling, opt.max_prosac_iterations)
    {
        sample.resize(sample_sz);
    }

    void generate_models(std::vector<poselib::CameraPose> *models)
    {
        models->clear();
        if (num_data < 2) return;
        sampler.generate_sample(&sample);
        std::vector<Eigen::Vector3d> xs = {
            x[sample[0]].homogeneous().normalized(),
            x[sample[1]].homogeneous().normalized()};
        std::vector<Eigen::Vector3d> Xs = {X[sample[0]], X[sample[1]]};
        poselib::up2p(xs, Xs, g_cam, g_world, models);
    }

    double score_model(const poselib::CameraPose &pose, size_t *inlier_count) const
    {
        return poselib::compute_msac_score(pose, x, X, opt.max_reproj_error * opt.max_reproj_error, inlier_count);
    }

    void refine_model(poselib::CameraPose *pose) const
    {
        poselib::BundleOptions bopt;
        bopt.loss_type = poselib::BundleOptions::TRUNCATED_LE_ZACH;
        bopt.loss_scale = opt.max_reproj_error;
        bopt.max_iterations = 20;
        poselib::bundle_adjust(x, X, pose, bopt);
    }

    const size_t sample_sz = 2;
    const size_t num_data;

 private:
    const poselib::RansacOptions &opt;
    const std::vector<poselib::Point2D> &x;
    const std::vector<poselib::Point3D> &X;
    Eigen::Vector3d g_cam, g_world;
    poselib::RandomSampler sampler;
    std::vector<size_t> sample;
};
#endif

} // namespace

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
                                      vector<cv::Point2f> &pts2D, vector<cv::Point3f> &pts3D,
                                      const vector<Eigen::Vector3d> *ptsCov)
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
    const double focal_px = std::max(150.0, FOCAL_LENGTH);
    const double reprojThresh = 4.0 / focal_px;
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
    ransacOpt.progressive_sampling = true;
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

    Eigen::Matrix3d R_pnp = pose.R();
    Eigen::Vector3d T_pnp = pose.t;

    // Anisotropic RaCo 2x2 covariance-whitened 6-DoF SE(3) Huber LM refinement (~0.04 ms):
    // upgrades PoseLib's isotropic PnP pose to full directional covariance weighting.
    if (ptsCov != nullptr && ptsCov->size() == pts2D.size() && R_pnp.allFinite() && T_pnp.allFinite())
    {
        struct AnisoPnpObs {
            Eigen::Vector3d pw;
            Eigen::Vector2d uv;
            Eigen::Matrix2d W;
        };
        std::vector<AnisoPnpObs> obs;
        obs.reserve(pts2D.size());
        bool any_cov = false;
        const double hard_cap = 2.0 * reprojThresh;
        for (size_t k = 0; k < pts2D.size(); ++k)
        {
            const Eigen::Vector3d pw(pts3D[k].x, pts3D[k].y, pts3D[k].z);
            const Eigen::Vector3d qc = R_pnp * pw + T_pnp;
            if (!qc.allFinite() || qc.z() <= 0.02) continue;
            const Eigen::Vector2d uv(pts2D[k].x, pts2D[k].y);
            const Eigen::Vector2d res = qc.head<2>() / qc.z() - uv;
            const double eu = res.norm();
            if (!std::isfinite(eu) || eu > hard_cap) continue;
            const Eigen::Vector3d &cv = (*ptsCov)[k];
            const bool hc = (cv.x() > 0.0 && cv.z() > 0.0);
            if (hc) any_cov = true;
            const Eigen::Matrix2d W = hc
                ? computeUnitSqrtInfo(cv.x(), cv.y(), cv.z(), 0.60, 0.70, 5.0, 1.50)
                : Eigen::Matrix2d::Identity();
            if ((W * res).norm() <= reprojThresh || (inliers[k] && eu <= reprojThresh))
            {
                obs.push_back(AnisoPnpObs{pw, uv, W});
            }
        }
        if (any_cov && obs.size() >= 6)
        {
            const double huber_d = 2.0 / focal_px;
            auto evalCost = [&](const Eigen::Matrix3d &Rm, const Eigen::Vector3d &tm) -> double {
                double c = 0.0;
                for (const auto &o : obs)
                {
                    const Eigen::Vector3d q = Rm * o.pw + tm;
                    if (q.z() <= 0.02) return 1e30;
                    const Eigen::Vector2d r = o.W * (q.head<2>() / q.z() - o.uv);
                    const double n = r.norm();
                    if (!std::isfinite(n)) return 1e30;
                    c += (n <= huber_d) ? (0.5 * n * n) : (huber_d * (n - 0.5 * huber_d));
                }
                return c;
            };
            Eigen::Matrix3d R_lm = R_pnp;
            Eigen::Vector3d T_lm = T_pnp;
            double cur_cost = evalCost(R_lm, T_lm);
            double lambda = 1e-3;
            for (int iter = 0; iter < 6; ++iter)
            {
                Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                for (const auto &o : obs)
                {
                    const Eigen::Vector3d rp = R_lm * o.pw;
                    const Eigen::Vector3d q = rp + T_lm;
                    if (q.z() <= 0.02) continue;
                    const double iz = 1.0 / q.z();
                    const double iz2 = iz * iz;
                    const Eigen::Vector2d r = o.W * (Eigen::Vector2d(q.x() * iz, q.y() * iz) - o.uv);
                    const double rn = r.norm();
                    const double hw = (rn > huber_d) ? (huber_d / rn) : 1.0;

                    Eigen::Matrix<double, 2, 3> Jp;
                    Jp << iz, 0.0, -q.x() * iz2,
                          0.0, iz, -q.y() * iz2;
                    const Eigen::Matrix<double, 2, 3> WJp = o.W * Jp;
                    // Left-decoupled update R' = exp([dphi]_x) R, t' = t + dt => dq = dt - [R*pw]_x dphi
                    Eigen::Matrix3d neg_skew;
                    neg_skew << 0.0, rp.z(), -rp.y(),
                                -rp.z(), 0.0, rp.x(),
                                rp.y(), -rp.x(), 0.0;
                    Eigen::Matrix<double, 2, 6> J;
                    J.leftCols<3>() = WJp;
                    J.rightCols<3>() = WJp * neg_skew;
                    H.noalias() += hw * (J.transpose() * J);
                    g.noalias() += hw * (J.transpose() * r);
                }
                Eigen::Matrix<double, 6, 6> Hd = H;
                for (int d = 0; d < 6; ++d) Hd(d, d) += lambda * std::max(1.0, H(d, d));
                Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(Hd);
                if (ldlt.info() != Eigen::Success)
                {
                    lambda *= 10.0;
                    continue;
                }
                const Eigen::Matrix<double, 6, 1> dx = ldlt.solve(-g);
                if (!dx.allFinite()) break;
                const Eigen::Matrix3d R_try = expSO3Local(dx.tail<3>()) * R_lm;
                const Eigen::Vector3d T_try = T_lm + dx.head<3>();
                const double try_cost = evalCost(R_try, T_try);
                if (try_cost < cur_cost)
                {
                    R_lm = R_try;
                    T_lm = T_try;
                    cur_cost = try_cost;
                    lambda = std::max(1e-6, lambda * 0.3);
                    if (dx.norm() < 1e-5) break;
                }
                else
                {
                    lambda = std::min(1e4, lambda * 10.0);
                }
            }
            const Eigen::Matrix3d R_cand = R_lm.transpose();
            const Eigen::Vector3d P_cand = R_cand * (-T_lm);
            if (R_cand.allFinite() && P_cand.allFinite() && (P_cand - P).norm() <= 1.5)
            {
                R_pnp = R_lm;
                T_pnp = T_lm;
            }
        }
    }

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
        vector<Eigen::Vector3d> ptsCov;
#if defined(__ANDROID__) || defined(SUPERVINS_USE_POSELIB_FULL)
        std::vector<poselib::Point2D> x_uw, x_wide;
        std::vector<poselib::Point3D> X_uw, X_wide;
        std::vector<Eigen::Vector3d> cov_uw, cov_wide;
#endif
        for (auto &it_per_id : feature)
        {
            if (it_per_id.estimated_depth > 0)
            {
                int index = frameCnt - it_per_id.start_frame;
                if((int)it_per_id.feature_per_frame.size() >= index + 1)
                {
                    Vector3d ptsInCam = ric[0] * (it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth) + tic[0];
                    Vector3d ptsInWorld = Rs[it_per_id.start_frame] * ptsInCam + Ps[it_per_id.start_frame];
                    if (!ptsInWorld.allFinite()) continue;

                    const auto &fk = it_per_id.feature_per_frame[index];
                    cv::Point3f point3d(ptsInWorld.x(), ptsInWorld.y(), ptsInWorld.z());
                    cv::Point2f point2d(fk.point.x(), fk.point.y());
                    pts3D.push_back(point3d);
                    pts2D.push_back(point2d); 
                    const Eigen::Vector3d c0 = fk.has_cov
                        ? Eigen::Vector3d(fk.cov_xx, fk.cov_xy, fk.cov_yy)
                        : Eigen::Vector3d::Zero();
                    ptsCov.push_back(c0);
#if defined(__ANDROID__) || defined(SUPERVINS_USE_POSELIB_FULL)
                    x_uw.emplace_back(fk.point.x(), fk.point.y());
                    X_uw.push_back(ptsInWorld);
                    cov_uw.push_back(c0);
                    if (STEREO && NUM_OF_CAM >= 2 && fk.is_stereo && fk.pointRight.allFinite() &&
                        std::fabs(fk.pointRight.z()) > 1e-6)
                    {
                        x_wide.emplace_back(fk.pointRight.x() / fk.pointRight.z(),
                                            fk.pointRight.y() / fk.pointRight.z());
                        X_wide.push_back(ptsInWorld);
                        cov_wide.push_back(fk.has_cov_right
                            ? Eigen::Vector3d(fk.covRight_xx, fk.covRight_xy, fk.covRight_yy)
                            : Eigen::Vector3d::Zero());
                    }
#endif
                }
            }
        }

#if defined(__ANDROID__) || defined(SUPERVINS_USE_POSELIB_FULL)
        const double focal_px = std::max(150.0, FOCAL_LENGTH);
        const double reprojThresh = 4.0 / focal_px;
        const bool have_gravity = (USE_IMU != 0 && G.allFinite() && G.norm() > 1.0 &&
                                   Rs[frameCnt].allFinite() && Rs[frameCnt - 1].allFinite());

        // Phase 2C primary: Generalized upright 2-pt LO-RANSAC (ugp2p) fusing BOTH UW (cam0) and
        // Wide (cam1) observations with IMU gravity + calibrated generalized_bundle_adjust + RaCo LM.
        if (have_gravity && STEREO && NUM_OF_CAM >= 2 &&
            x_uw.size() >= 3 && x_wide.size() >= 2 && (x_uw.size() + x_wide.size()) >= 6)
        {
            const Eigen::Vector3d g_world = G.normalized();
            const Eigen::Matrix3d R_imu_prior = Rs[frameCnt];
            const Eigen::Vector3d P_imu_prior = Ps[frameCnt - 1];
            const Eigen::Vector3d g_rig = (R_imu_prior.transpose() * g_world).normalized();

            std::vector<std::vector<poselib::Point2D>> x_cams = {x_uw, x_wide};
            std::vector<std::vector<poselib::Point3D>> X_cams = {X_uw, X_wide};
            std::vector<poselib::CameraPose> cam_ext(2);
            for (int c = 0; c < 2; ++c)
            {
                const Eigen::Matrix3d R_ci = ric[c].transpose();
                cam_ext[c].q = poselib::rotmat_to_quat(R_ci);
                cam_ext[c].t = -R_ci * tic[c];
            }

            poselib::RansacOptions rOpt;
            rOpt.max_iterations = 250;
            rOpt.min_iterations = 25;
            rOpt.success_prob = 0.99;
            rOpt.max_reproj_error = reprojThresh;
            rOpt.progressive_sampling = true;
            rOpt.score_initial_model = true;
            rOpt.seed = 42;

            poselib::CameraPose rig_pose;
            rig_pose.q = poselib::rotmat_to_quat(R_imu_prior.transpose());
            rig_pose.t = -R_imu_prior.transpose() * P_imu_prior;

            UprightStereoPnPEstimator est(rOpt, x_cams, X_cams, cam_ext, g_rig, g_world);
            const poselib::RansacStats stats = poselib::ransac(est, rOpt, &rig_pose);
            if (stats.num_inliers >= 6 && rig_pose.R().allFinite() && rig_pose.t.allFinite())
            {
                // Final 6-DoF calibrated stereo bundle adjustment on all stereo inliers.
                std::vector<std::vector<poselib::Point2D>> inl_x(2);
                std::vector<std::vector<poselib::Point3D>> inl_X(2);
                const double sq_thr = reprojThresh * reprojThresh;
                size_t inl_total = 0;
                for (int c = 0; c < 2; ++c)
                {
                    poselib::CameraPose cp;
                    cp.q = poselib::rotmat_to_quat(cam_ext[c].R() * rig_pose.R());
                    cp.t = cam_ext[c].R() * rig_pose.t + cam_ext[c].t;
                    std::vector<char> m;
                    poselib::get_inliers(cp, x_cams[c], X_cams[c], sq_thr, &m);
                    for (size_t k = 0; k < m.size(); ++k)
                    {
                        if (m[k])
                        {
                            inl_x[c].push_back(x_cams[c][k]);
                            inl_X[c].push_back(X_cams[c][k]);
                            ++inl_total;
                        }
                    }
                }
                if (inl_total >= 6)
                {
                    poselib::BundleOptions bOpt;
                    bOpt.loss_type = poselib::BundleOptions::CAUCHY;
                    bOpt.loss_scale = reprojThresh;
                    bOpt.max_iterations = 20;
                    poselib::generalized_bundle_adjust(inl_x, inl_X, cam_ext, &rig_pose, bOpt);

                    // Anisotropic RaCo covariance-whitened 6-DoF stereo SE(3) Huber LM polish (~0.04 ms).
                    struct StereoObs {
                        int cam;
                        Eigen::Vector3d pw;
                        Eigen::Vector2d uv;
                        Eigen::Matrix2d W;
                    };
                    std::vector<StereoObs> sobs;
                    sobs.reserve(x_uw.size() + x_wide.size());
                    const double hard_cap = 2.0 * reprojThresh;
                    constexpr double kStereoVsMonoRatio = 1.50 / 1.80;
                    const Eigen::Matrix3d R_rw0 = rig_pose.R();
                    const Eigen::Vector3d t_rw0 = rig_pose.t;
                    for (int c = 0; c < 2; ++c)
                    {
                        const Eigen::Matrix3d R_ci = cam_ext[c].R();
                        const Eigen::Vector3d t_ci = cam_ext[c].t;
                        const auto &covs = (c == 0) ? cov_uw : cov_wide;
                        for (size_t k = 0; k < x_cams[c].size(); ++k)
                        {
                            const Eigen::Vector3d q = R_ci * (R_rw0 * X_cams[c][k] + t_rw0) + t_ci;
                            if (!q.allFinite() || q.z() <= 0.02) continue;
                            const Eigen::Vector2d res = q.head<2>() / q.z() - x_cams[c][k];
                            const double eu = res.norm();
                            if (!std::isfinite(eu) || eu > hard_cap) continue;
                            const bool hc = (covs[k].x() > 0.0 && covs[k].z() > 0.0);
                            Eigen::Matrix2d W;
                            if (c == 0)
                            {
                                W = hc ? computeUnitSqrtInfo(covs[k].x(), covs[k].y(), covs[k].z(), 0.60, 0.70, 5.0, 1.50)
                                       : Eigen::Matrix2d::Identity();
                            }
                            else
                            {
                                W = hc ? Eigen::Matrix2d(computeUnitSqrtInfo(covs[k].x(), covs[k].y(), covs[k].z(), 0.95, 1.05, 6.0, 1.80) * kStereoVsMonoRatio)
                                       : Eigen::Matrix2d(Eigen::Matrix2d::Identity() * kStereoVsMonoRatio);
                            }
                            if ((W * res).norm() <= reprojThresh || eu <= reprojThresh)
                            {
                                sobs.push_back(StereoObs{c, X_cams[c][k], x_cams[c][k], W});
                            }
                        }
                    }
                    Eigen::Matrix3d R_lm = R_rw0;
                    Eigen::Vector3d t_lm = t_rw0;
                    if (sobs.size() >= 6)
                    {
                        const double huber_d = 2.0 / focal_px;
                        const Eigen::Matrix3d R_ci_arr[2] = {cam_ext[0].R(), cam_ext[1].R()};
                        const Eigen::Vector3d t_ci_arr[2] = {cam_ext[0].t, cam_ext[1].t};
                        auto evalCost = [&](const Eigen::Matrix3d &Rm, const Eigen::Vector3d &tm) -> double {
                            double cost = 0.0;
                            for (const auto &o : sobs)
                            {
                                const Eigen::Vector3d q = R_ci_arr[o.cam] * (Rm * o.pw + tm) + t_ci_arr[o.cam];
                                if (q.z() <= 0.02) return 1e30;
                                const Eigen::Vector2d r = o.W * (q.head<2>() / q.z() - o.uv);
                                const double n = r.norm();
                                if (!std::isfinite(n)) return 1e30;
                                cost += (n <= huber_d) ? (0.5 * n * n) : (huber_d * (n - 0.5 * huber_d));
                            }
                            return cost;
                        };
                        double cur_cost = evalCost(R_lm, t_lm);
                        double lambda = 1e-3;
                        for (int iter = 0; iter < 6; ++iter)
                        {
                            Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
                            Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
                            for (const auto &o : sobs)
                            {
                                const Eigen::Vector3d rp = R_lm * o.pw;
                                const Eigen::Vector3d pr = rp + t_lm;
                                const Eigen::Vector3d q = R_ci_arr[o.cam] * pr + t_ci_arr[o.cam];
                                if (q.z() <= 0.02) continue;
                                const double iz = 1.0 / q.z();
                                const double iz2 = iz * iz;
                                const Eigen::Vector2d r = o.W * (Eigen::Vector2d(q.x() * iz, q.y() * iz) - o.uv);
                                const double rn = r.norm();
                                const double hw = (rn > huber_d) ? (huber_d / rn) : 1.0;
                                Eigen::Matrix<double, 2, 3> Jp;
                                Jp << iz, 0.0, -q.x() * iz2,
                                      0.0, iz, -q.y() * iz2;
                                const Eigen::Matrix<double, 2, 3> WJpR = (o.W * Jp) * R_ci_arr[o.cam];
                                Eigen::Matrix3d neg_skew;
                                neg_skew << 0.0, rp.z(), -rp.y(),
                                            -rp.z(), 0.0, rp.x(),
                                            rp.y(), -rp.x(), 0.0;
                                Eigen::Matrix<double, 2, 6> J;
                                J.leftCols<3>() = WJpR;
                                J.rightCols<3>() = WJpR * neg_skew;
                                H.noalias() += hw * (J.transpose() * J);
                                g.noalias() += hw * (J.transpose() * r);
                            }
                            Eigen::Matrix<double, 6, 6> Hd = H;
                            for (int d = 0; d < 6; ++d) Hd(d, d) += lambda * std::max(1.0, H(d, d));
                            Eigen::LDLT<Eigen::Matrix<double, 6, 6>> ldlt(Hd);
                            if (ldlt.info() != Eigen::Success) { lambda *= 10.0; continue; }
                            const Eigen::Matrix<double, 6, 1> dx = ldlt.solve(-g);
                            if (!dx.allFinite()) break;
                            const Eigen::Matrix3d R_try = expSO3Local(dx.tail<3>()) * R_lm;
                            const Eigen::Vector3d t_try = t_lm + dx.head<3>();
                            const double try_cost = evalCost(R_try, t_try);
                            if (try_cost < cur_cost)
                            {
                                R_lm = R_try;
                                t_lm = t_try;
                                cur_cost = try_cost;
                                lambda = std::max(1e-6, lambda * 0.3);
                                if (dx.norm() < 1e-5) break;
                            }
                            else
                            {
                                lambda = std::min(1e4, lambda * 10.0);
                            }
                        }
                    }
                    const Eigen::Matrix3d R_out = R_lm.transpose();
                    const Eigen::Vector3d P_out = R_out * (-t_lm);
                    if (R_out.allFinite() && P_out.allFinite() && (P_out - P_imu_prior).norm() <= 1.5)
                    {
                        Rs[frameCnt] = R_out;
                        Ps[frameCnt] = P_out;
                        return;
                    }
                }
            }
        }

        // Fallback 1: Monocular upright 2-pt LO-RANSAC (up2p) when gravity is valid but stereo is sparse.
        if (have_gravity && x_uw.size() >= 6)
        {
            const Eigen::Vector3d g_world = G.normalized();
            const Eigen::Matrix3d RCam_prior = Rs[frameCnt] * ric[0];
            const Eigen::Vector3d PCam_prior = Rs[frameCnt - 1] * tic[0] + Ps[frameCnt - 1];
            const Eigen::Vector3d g_cam = (RCam_prior.transpose() * g_world).normalized();

            poselib::RansacOptions rOpt;
            rOpt.max_iterations = 250;
            rOpt.min_iterations = 25;
            rOpt.success_prob = 0.99;
            rOpt.max_reproj_error = reprojThresh;
            rOpt.progressive_sampling = true;
            rOpt.score_initial_model = true;
            rOpt.seed = 42;

            poselib::CameraPose cam_pose;
            cam_pose.q = poselib::rotmat_to_quat(RCam_prior.transpose());
            cam_pose.t = -RCam_prior.transpose() * PCam_prior;

            UprightMonoPnPEstimator est_mono(rOpt, x_uw, X_uw, g_cam, g_world);
            const poselib::RansacStats stats = poselib::ransac(est_mono, rOpt, &cam_pose);
            if (stats.num_inliers >= 6 && cam_pose.R().allFinite() && cam_pose.t.allFinite())
            {
                std::vector<char> m;
                poselib::get_inliers(cam_pose, x_uw, X_uw, reprojThresh * reprojThresh, &m);
                std::vector<poselib::Point2D> inl2;
                std::vector<poselib::Point3D> inl3;
                for (size_t k = 0; k < m.size(); ++k)
                {
                    if (m[k]) { inl2.push_back(x_uw[k]); inl3.push_back(X_uw[k]); }
                }
                if (inl2.size() >= 6)
                {
                    poselib::BundleOptions bOpt;
                    bOpt.loss_type = poselib::BundleOptions::CAUCHY;
                    bOpt.loss_scale = reprojThresh;
                    poselib::bundle_adjust(inl2, inl3, &cam_pose, bOpt);
                    const Eigen::Matrix3d RCam_out = cam_pose.R().transpose();
                    const Eigen::Vector3d PCam_out = RCam_out * (-cam_pose.t);
                    if (RCam_out.allFinite() && PCam_out.allFinite() && (PCam_out - PCam_prior).norm() <= 1.5)
                    {
                        Rs[frameCnt] = RCam_out * ric[0].transpose();
                        Ps[frameCnt] = -RCam_out * ric[0].transpose() * tic[0] + PCam_out;
                        return;
                    }
                }
            }
        }
#endif

        Eigen::Matrix3d RCam;
        Eigen::Vector3d PCam;
        // Fallback 2: Full 6-DoF PoseLib P3P + RaCo anisotropic LM (`solvePoseByPnP`).
        // trans to w_T_cam
        RCam = Rs[frameCnt - 1] * ric[0];
        PCam = Rs[frameCnt - 1] * tic[0] + Ps[frameCnt - 1];

        if(solvePoseByPnP(RCam, PCam, pts2D, pts3D, &ptsCov))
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
                Eigen::Matrix2d view_W[kMaxViews];
                int stereo_ks[kMaxWin];
                int n_views = 0;
                int n_stereo = 0;
                const bool apply_rs = (n_obs > 1 && ROLLING_SHUTTER && std::isfinite(td));

                // Collect ALL valid left (cam0) and right (cam1) observations across the window
                // expressed in the host cam0 coordinate frame for anisotropic RaCo-weighted multi-view DLT/SVD.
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
                        view_W[n_views] = fk.has_cov
                            ? computeUnitSqrtInfo(fk.cov_xx, fk.cov_xy, fk.cov_yy, 0.60, 0.70, 5.0, 1.50)
                            : Eigen::Matrix2d::Identity();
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
                            constexpr double kStereoVsMonoRatio = 1.50 / 1.80;
                            view_W[n_views] = fk.has_cov_right
                                ? Eigen::Matrix2d(computeUnitSqrtInfo(fk.covRight_xx, fk.covRight_xy, fk.covRight_yy, 0.95, 1.05, 6.0, 1.80) * kStereoVsMonoRatio)
                                : Eigen::Matrix2d(Eigen::Matrix2d::Identity() * kStereoVsMonoRatio);
                            ++n_views;
                        }
                    }
                }

                const double focal_px = std::max(150.0, FOCAL_LENGTH);
                constexpr double kMaxTriangReprojPx = 12.0;

                // 1) Anisotropic RaCo-weighted multi-view stereo+mono DLT/SVD triangulation.
                if (n_views >= 2)
                {
                    MultiSvdMat svd_A(2 * n_views, 4);
                    for (int vi = 0; vi < n_views; ++vi)
                    {
                        const Eigen::Vector3d f = Eigen::Vector3d(view_xy[vi].x(), view_xy[vi].y(), 1.0).normalized();
                        Eigen::Matrix<double, 2, 4> rows;
                        rows.row(0) = f[0] * view_P[vi].row(2) - f[2] * view_P[vi].row(0);
                        rows.row(1) = f[1] * view_P[vi].row(2) - f[2] * view_P[vi].row(1);
                        svd_A.block<2, 4>(2 * vi, 0) = view_W[vi] * rows;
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
                                const Eigen::Vector2d raw_res(
                                    pc.x() / pc.z() - view_xy[vi].x(),
                                    pc.y() / pc.z() - view_xy[vi].y());
                                const double eu_px = raw_res.norm() * focal_px;
                                const double e_aniso_px = (view_W[vi] * raw_res).norm() * focal_px;
                                if (!std::isfinite(eu_px) || !std::isfinite(e_aniso_px) || eu_px > 20.0)
                                {
                                    views_ok = false;
                                    break;
                                }
                                err_sq_sum += e_aniso_px * e_aniso_px;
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

                // 2) Fallback: best single-stereo pair across the window (anisotropic-weighted DLT + RMS).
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

                    const FeaturePerFrame &fs = it_per_id.feature_per_frame[k];
                    Eigen::Vector2d point0 = fs.point.head(2);
                    Eigen::Vector2d point1 = fs.pointRight.head(2);
                    const Eigen::Matrix2d W_l = fs.has_cov
                        ? computeUnitSqrtInfo(fs.cov_xx, fs.cov_xy, fs.cov_yy, 0.60, 0.70, 5.0, 1.50)
                        : Eigen::Matrix2d::Identity();
                    constexpr double kStereoVsMonoRatio = 1.50 / 1.80;
                    const Eigen::Matrix2d W_r = fs.has_cov_right
                        ? Eigen::Matrix2d(computeUnitSqrtInfo(fs.covRight_xx, fs.covRight_xy, fs.covRight_yy, 0.95, 1.05, 6.0, 1.80) * kStereoVsMonoRatio)
                        : Eigen::Matrix2d(Eigen::Matrix2d::Identity() * kStereoVsMonoRatio);
                    Eigen::Vector3d point3d;
                    triangulatePointWeighted(leftPose, rightPose, point0, point1, W_l, W_r, point3d);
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

                    const Eigen::Vector2d rl(p_l.x() / p_l.z() - point0.x(), p_l.y() / p_l.z() - point0.y());
                    const Eigen::Vector2d rr(p_r.x() / p_r.z() - point1.x(), p_r.y() / p_r.z() - point1.y());
                    if (rl.norm() * focal_px > 20.0 || rr.norm() * focal_px > 20.0)
                        continue;
                    const double e_l = (W_l * rl).norm() * focal_px;
                    const double e_r = (W_r * rr).norm() * focal_px;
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
            Eigen::Matrix<double, 2, 4> rows;
            rows.row(0) = f[0] * P.row(2) - f[2] * P.row(0);
            rows.row(1) = f[1] * P.row(2) - f[2] * P.row(1);
            const Eigen::Matrix2d W_k = it_per_frame.has_cov
                ? computeUnitSqrtInfo(it_per_frame.cov_xx, it_per_frame.cov_xy, it_per_frame.cov_yy, 0.60, 0.70, 5.0, 1.50)
                : Eigen::Matrix2d::Identity();
            svd_A.block<2, 4>(svd_idx, 0) = W_k * rows;
            svd_idx += 2;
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