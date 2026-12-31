/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 *
 * This file is part of VINS.
 *
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#include "estimator.h"
#include "../../raco_object_roi.h"
#include <PoseLib/robust.h>
#include <PoseLib/robust/bundle.h>
#include <unordered_map>

namespace {
std::mutex g_est_readout_mtx;
std::unordered_map<const Estimator *, double> g_est_cam0_readout;

void setEstimatorReadoutSec(const Estimator *est, double readout_sec)
{
    if (!std::isfinite(readout_sec) || readout_sec < 0.0 || readout_sec > 0.1) return;
    std::lock_guard<std::mutex> lk(g_est_readout_mtx);
    g_est_cam0_readout[est] = readout_sec;
}

double getEstimatorReadoutSec(const Estimator *est)
{
    std::lock_guard<std::mutex> lk(g_est_readout_mtx);
    auto it = g_est_cam0_readout.find(est);
    return (it != g_est_cam0_readout.end()) ? it->second : 0.0;
}

void eraseEstimatorReadoutSec(const Estimator *est)
{
    std::lock_guard<std::mutex> lk(g_est_readout_mtx);
    g_est_cam0_readout.erase(est);
}
inline Eigen::Matrix2d rotation2dFrom3d(const Eigen::Matrix3d &R)
{
    const double c = R(0, 0) + R(1, 1);
    const double s = R(1, 0) - R(0, 1);
    const double n = std::hypot(c, s);
    Eigen::Matrix2d R2 = Eigen::Matrix2d::Identity();
    if (n > 1e-6 && std::isfinite(n))
    {
        const double cn = c / n;
        const double sn = s / n;
        R2(0, 0) = cn;  R2(0, 1) = -sn;
        R2(1, 0) = sn;  R2(1, 1) = cn;
    }
    return R2;
}

inline Eigen::Matrix2d rotateCov2d(const Eigen::Matrix2d &R2, double sxx, double sxy, double syy)
{
    Eigen::Matrix2d S;
    S(0, 0) = sxx; S(0, 1) = sxy;
    S(1, 0) = sxy; S(1, 1) = syy;
    return R2 * S * R2.transpose();
}

inline const Eigen::Matrix2d &anisotropicStereoSqrtInfoForPair(
    const FeaturePerId &feat, const FeaturePerFrame &fj,
    const Eigen::Matrix2d &R_c1_c0_2d, bool isSameFrame, bool &usedAniso)
{
    // Calibrated for Unified RaCo + rectified stereo PyrLK: 0.95 px quadrature floor with
    // [1.05, 6.0] px bounds matches SuperVINS's 1.8 px stereo baseline on median tracks while
    // tightening crisp stereo corners (~1.24 px) and downweighting epipolar-aligned edges (up to 6 px).
    constexpr double kStereoFloorPx = 0.95;
    constexpr double kStereoMinSigma = 1.05;
    constexpr double kStereoMaxSigma = 6.0;

    if (isSameFrame)
    {
        if (fj.cached_st1_epoch == feat.host_epoch)
        {
            usedAniso = fj.cached_st1_used;
            return fj.cached_st1_W;
        }
        const FeaturePerFrame &fi = feat.feature_per_frame[0];
        if (fj.has_cov_right)
        {
            fj.cached_st1_used = true;
            fj.cached_st1_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfoCustom(
                fj.covRight_xx, fj.covRight_xy, fj.covRight_yy,
                kStereoFloorPx, kStereoMinSigma, kStereoMaxSigma,
                ProjectionOneFrameTwoCamFactor::sqrt_info);
        }
        else if (fi.has_cov)
        {
            const Eigen::Matrix2d Sr = rotateCov2d(R_c1_c0_2d, fi.cov_xx, fi.cov_xy, fi.cov_yy);
            fj.cached_st1_used = true;
            fj.cached_st1_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfoCustom(
                Sr(0, 0), Sr(0, 1), Sr(1, 1),
                kStereoFloorPx, kStereoMinSigma, kStereoMaxSigma,
                ProjectionOneFrameTwoCamFactor::sqrt_info);
        }
        else
        {
            fj.cached_st1_used = false;
            fj.cached_st1_W = ProjectionOneFrameTwoCamFactor::sqrt_info;
        }
        fj.cached_st1_epoch = feat.host_epoch;
        usedAniso = fj.cached_st1_used;
        return fj.cached_st1_W;
    }

    if (fj.cached_st2_epoch == feat.host_epoch)
    {
        usedAniso = fj.cached_st2_used;
        return fj.cached_st2_W;
    }
    const FeaturePerFrame &fi = feat.feature_per_frame[0];
    const bool have_i = fi.has_cov;
    const bool have_j = fj.has_cov_right || fj.has_cov;
    if (have_i && have_j)
    {
        const Eigen::Matrix2d Si = rotateCov2d(R_c1_c0_2d, fi.cov_xx, fi.cov_xy, fi.cov_yy);
        Eigen::Matrix2d Sj;
        if (fj.has_cov_right)
        {
            Sj(0, 0) = fj.covRight_xx; Sj(0, 1) = fj.covRight_xy;
            Sj(1, 0) = fj.covRight_xy; Sj(1, 1) = fj.covRight_yy;
        }
        else
        {
            Sj = rotateCov2d(R_c1_c0_2d, fj.cov_xx, fj.cov_xy, fj.cov_yy);
        }
        const Eigen::Matrix2d Sm = 0.5 * (Si + Sj);
        fj.cached_st2_used = true;
        fj.cached_st2_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfoCustom(
            Sm(0, 0), Sm(0, 1), Sm(1, 1),
            kStereoFloorPx, kStereoMinSigma, kStereoMaxSigma,
            ProjectionTwoFrameTwoCamFactor::sqrt_info);
    }
    else if (have_j)
    {
        Eigen::Matrix2d Sj;
        if (fj.has_cov_right)
        {
            Sj(0, 0) = fj.covRight_xx; Sj(0, 1) = fj.covRight_xy;
            Sj(1, 0) = fj.covRight_xy; Sj(1, 1) = fj.covRight_yy;
        }
        else
        {
            Sj = rotateCov2d(R_c1_c0_2d, fj.cov_xx, fj.cov_xy, fj.cov_yy);
        }
        fj.cached_st2_used = true;
        fj.cached_st2_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfoCustom(
            Sj(0, 0), Sj(0, 1), Sj(1, 1),
            kStereoFloorPx, kStereoMinSigma, kStereoMaxSigma,
            ProjectionTwoFrameTwoCamFactor::sqrt_info);
    }
    else if (have_i)
    {
        const Eigen::Matrix2d Si = rotateCov2d(R_c1_c0_2d, fi.cov_xx, fi.cov_xy, fi.cov_yy);
        fj.cached_st2_used = true;
        fj.cached_st2_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfoCustom(
            Si(0, 0), Si(0, 1), Si(1, 1),
            kStereoFloorPx, kStereoMinSigma, kStereoMaxSigma,
            ProjectionTwoFrameTwoCamFactor::sqrt_info);
    }
    else
    {
        fj.cached_st2_used = false;
        fj.cached_st2_W = ProjectionTwoFrameTwoCamFactor::sqrt_info;
    }
    fj.cached_st2_epoch = feat.host_epoch;
    usedAniso = fj.cached_st2_used;
    return fj.cached_st2_W;
}

inline const Eigen::Matrix2d &anisotropicSqrtInfoForPair(
    const FeaturePerId &feat, const FeaturePerFrame &fj, bool &usedAniso)
{
    if (fj.cached_aniso_epoch == feat.host_epoch)
    {
        usedAniso = fj.cached_aniso_used;
        return fj.cached_aniso_W;
    }
    const FeaturePerFrame &fi = feat.feature_per_frame[0];
    if (fi.has_cov && fj.has_cov)
    {
        fj.cached_aniso_used = true;
        fj.cached_aniso_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfo(
            0.5 * (fi.cov_xx + fj.cov_xx),
            0.5 * (fi.cov_xy + fj.cov_xy),
            0.5 * (fi.cov_yy + fj.cov_yy));
    }
    else if (fj.has_cov)
    {
        fj.cached_aniso_used = true;
        fj.cached_aniso_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfo(fj.cov_xx, fj.cov_xy, fj.cov_yy);
    }
    else if (fi.has_cov)
    {
        fj.cached_aniso_used = true;
        fj.cached_aniso_W = ProjectionTwoFrameOneCamFactor::computeAnisotropicSqrtInfo(fi.cov_xx, fi.cov_xy, fi.cov_yy);
    }
    else
    {
        fj.cached_aniso_used = false;
        fj.cached_aniso_W = ProjectionTwoFrameOneCamFactor::sqrt_info;
    }
    fj.cached_aniso_epoch = feat.host_epoch;
    usedAniso = fj.cached_aniso_used;
    return fj.cached_aniso_W;
}
} // namespace

Estimator::Estimator() : f_manager{Rs}
{
    ROS_INFO("init begins");
    initThreadFlag = false;
    for (int i = 0; i < WINDOW_SIZE + 1; i++) pre_integrations[i] = nullptr;
    tmp_pre_integration = nullptr;
    last_marginalization_info = nullptr;
    clearState();
}

Estimator::~Estimator()
{
    if (MULTIPLE_THREAD && initThreadFlag && processThread.joinable())
    {
        processThread.join();
    }
    clearState();
    eraseEstimatorReadoutSec(this);
}

void Estimator::clearState()
{
    std::lock_guard<std::recursive_mutex> processLock(mProcess);
    {
        std::lock_guard<std::mutex> bufLock(mBuf);
        while (!accBuf.empty())
            accBuf.pop();
        while (!gyrBuf.empty())
            gyrBuf.pop();
        while (!featureBuf.empty())
            featureBuf.pop();
    }

    prevTime = -1;
    curTime = 0;
    openExEstimation = 0;
    initP = Eigen::Vector3d(0, 0, 0);
    initR = Eigen::Matrix3d::Identity();
    last_P.setZero();
    last_P0.setZero();
    back_P0.setZero();
    last_R.setIdentity();
    last_R0.setIdentity();
    back_R0.setIdentity();
    inputImageCnt = 0;
    initFirstPoseFlag = false;

    for (int i = 0; i < WINDOW_SIZE + 1; i++)
    {
        Rs[i].setIdentity();
        Ps[i].setZero();
        Vs[i].setZero();
        Bas[i] = has_bias_prior_ ? prior_ba_ : Vector3d::Zero();
        Bgs[i] = has_bias_prior_ ? prior_bg_ : Vector3d::Zero();
        dt_buf[i].clear();
        linear_acceleration_buf[i].clear();
        angular_velocity_buf[i].clear();

        if (pre_integrations[i] != nullptr)
        {
            delete pre_integrations[i];
        }
        pre_integrations[i] = nullptr;
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = Vector3d::Zero();
        ric[i] = Matrix3d::Identity();
    }

    first_imu = false,
    sum_of_back = 0;
    sum_of_front = 0;
    frame_count = 0;
    solver_flag = INITIAL;
    initial_timestamp = 0;
    for (auto &kv : all_image_frame)
    {
        if (kv.second.pre_integration != nullptr && kv.second.pre_integration != tmp_pre_integration)
        {
            delete kv.second.pre_integration;
            kv.second.pre_integration = nullptr;
        }
    }
    all_image_frame.clear();
    latest_predicted_pts.clear();
    {
        std::lock_guard<std::mutex> llk(mLaserBuf);
        laser_scans_.clear();
    }
    last_laser_factors_ = 0;
    last_zupt_count_ = 0;
    last_zupt_newest_ = false;
    last_zupt_weight_ = 0.0;
    last_motion_sample_ = ZuptMotionSample{};
    recent_vis_frames_.clear();
    zupt_lock_anchor_ = ZuptLockAnchor{};
    zupt_auto_adapter_.reset();
    last_effective_zupt_cfg_ = zupt_cfg_;
    zupt_anchor_cooldown_until_ts_ = 0.0;

    if (tmp_pre_integration != nullptr)
        delete tmp_pre_integration;
    if (last_marginalization_info != nullptr)
        delete last_marginalization_info;

    tmp_pre_integration = nullptr;
    last_marginalization_info = nullptr;
    last_marginalization_parameter_blocks.clear();

    f_manager.clearState();
    fast_lm_solver_.clearWorldLandmarkAnchors();
    setEstimatorReadoutSec(this, 0.0);

    failure_occur = 0;
    stereo_init_fail_streak_ = 0;
    nonlinear_kf_opt_count_ = 0;
    consec_non_kf_opts_ = 0;
    reset_counter_.fetch_add(1, std::memory_order_acq_rel);
}

bool Estimator::shouldAcceptLaserTimestamp(double t)
{
    if (!std::isfinite(t)) return false;
    std::lock_guard<std::mutex> llk(mLaserBuf);
    return laser_scans_.empty() || (t - laser_scans_.back()->ts >= 0.014);
}

void Estimator::inputLaserPoints(double t, const std::vector<Eigen::Vector3d> &ray_depth_m)
{
    if (!std::isfinite(t) || ray_depth_m.empty()) return;
    {
        std::lock_guard<std::mutex> llk(mLaserBuf);
        // Retain up to 60 Hz camera laser scans (<= 8 ms from any keyframe) for 6 seconds (360 frames)
        // so 5 mm tight laser depth factors pair cleanly with window keyframes without 25 ms motion lag.
        if (!laser_scans_.empty() && t - laser_scans_.back()->ts < 0.014) return;
    }
    // Pre-sort along the primary stripe axis & compute AABB outside the lock so optimization()
    // grabs immutable shared_ptr handles in O(1) and queries them in O(log N) with zero copies.
    auto f = std::make_shared<LaserScanFrame>(LaserScanFrame::build(t, ray_depth_m));
    std::lock_guard<std::mutex> llk(mLaserBuf);
    if (!laser_scans_.empty() && t - laser_scans_.back()->ts < 0.014) return;
    laser_scans_.push_back(std::move(f));
    while (laser_scans_.size() > 360)
        laser_scans_.pop_front();
}

void Estimator::setInitialBiasPrior(const Eigen::Vector3d &ba, const Eigen::Vector3d &bg)
{
    std::lock_guard<std::recursive_mutex> processLock(mProcess);
    if (!ba.allFinite() || !bg.allFinite()) return;
    if (bg.norm() >= 0.25 || ba.norm() >= 1.5) return;
    prior_ba_ = ba;
    prior_bg_ = bg;
    has_bias_prior_ = true;
    if (solver_flag == INITIAL && frame_count == 0)
    {
        for (int i = 0; i < WINDOW_SIZE + 1; i++)
        {
            Bas[i] = prior_ba_;
            Bgs[i] = prior_bg_;
            if (pre_integrations[i] != nullptr)
            {
                pre_integrations[i]->repropagate(Bas[i], Bgs[i]);
            }
        }
    }
}

void Estimator::setParameter(bool init_static_factors)
{
    std::lock_guard<std::recursive_mutex> processLock(mProcess);
    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        tic[i] = TIC[i];
        ric[i] = RIC[i];
        if (init_static_factors)
        {
            cout << " exitrinsic cam " << i << endl
                 << ric[i] << endl
                 << tic[i].transpose() << endl;
        }
    }
    f_manager.setRic(ric);
    if (init_static_factors)
    {
        ProjectionTwoFrameOneCamFactor::sqrt_info = FOCAL_LENGTH / 1.5 * Matrix2d::Identity();
        // 960x720 stereo PyrLK + per-row rolling shutter sync cuts ~15 mm stereo disparity noise
        // by ~1.5x, allowing a tighter 1.8 px stereo weight without overpowering 480 Hz IMU.
        ProjectionTwoFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.8 * Matrix2d::Identity();
        ProjectionOneFrameTwoCamFactor::sqrt_info = FOCAL_LENGTH / 1.8 * Matrix2d::Identity();
    }
    td = TD;
    g = G;
    if (init_static_factors)
    {
        cout << "set g " << g.transpose() << endl;
        std::cout << "MULTIPLE_THREAD is " << MULTIPLE_THREAD << '\n';
    }
    if (MULTIPLE_THREAD && !initThreadFlag)
    {
        initThreadFlag = true;
        processThread = std::thread(&Estimator::processMeasurements, this);
    }
}

void Estimator::changeSensorType(int use_imu, int use_stereo)
{
    bool restart = false;
    {
        std::lock_guard<std::recursive_mutex> processLock(mProcess);
        if (!use_imu && !use_stereo)
            printf("at least use two sensors! \n");
        else
        {
            if (USE_IMU != use_imu)
            {
                USE_IMU = use_imu;
                if (USE_IMU)
                {
                    // reuse imu; restart system
                    restart = true;
                }
                else
                {
                    if (last_marginalization_info != nullptr)
                        delete last_marginalization_info;

                    tmp_pre_integration = nullptr;
                    last_marginalization_info = nullptr;
                    last_marginalization_parameter_blocks.clear();
                }
            }

            STEREO = use_stereo;
            printf("use imu %d use stereo %d\n", USE_IMU, STEREO);
        }
    }
    if (restart)
    {
        clearState();
        setParameter();
    }
}

// 输入
void Estimator::inputImage(double t, const cv::Mat &_img, const cv::Mat &_img1)
{
    (void)t; (void)_img; (void)_img1;
    printf("SuperVINS probe uses inputFeature()\n");
}

void Estimator::inputIMU(double t, const Vector3d &linearAcceleration, const Vector3d &angularVelocity)
{
    std::lock_guard<std::mutex> bufLock(mBuf);
    accBuf.push(make_pair(t, linearAcceleration));
    gyrBuf.push(make_pair(t, angularVelocity));
    // printf("input imu with time %f \n", t);
}

void Estimator::inputFeature(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &featureFrame,
                             double cam0_readout_sec)
{
    {
        std::lock_guard<std::mutex> bufLock(mBuf);
        featureBuf.push(FeatureBufEntry{t, featureFrame, cam0_readout_sec});
    }

    if (!MULTIPLE_THREAD)
        processMeasurements();
}

/// @brief 获取t0和t1之间的IMU数据
/// @param t0 //上一帧时间戳
/// @param t1 //当前帧时间戳
/// @param accVector
/// @param gyrVector
/// @return
bool Estimator::getIMUInterval(double t0, double t1, vector<pair<double, Eigen::Vector3d>> &accVector,
                               vector<pair<double, Eigen::Vector3d>> &gyrVector)
{
    if (accBuf.empty())
    {
        printf("not receive imu\n");
        return false;
    }
    if (t0 >= 0.0 && t1 <= t0)
    {
        return false;
    }
    if (t1 <= accBuf.back().first)
    {
        // Reject stale pre-reset frames older than the earliest available IMU sample instead of
        // returning a single future sample (which creates a rank-12 singular N=1 covariance).
        if (accBuf.front().first >= t1)
        {
            return false;
        }
        while (!accBuf.empty() && accBuf.front().first <= t0)
        {
            accBuf.pop();
            gyrBuf.pop();
        }
        if (accBuf.empty() || accBuf.front().first >= t1)
            return false;
        while (!accBuf.empty() && accBuf.front().first < t1)
        {
            accVector.push_back(accBuf.front());
            accBuf.pop();
            gyrVector.push_back(gyrBuf.front());
            gyrBuf.pop();
        }
        if (!accBuf.empty())
        {
            accVector.push_back(accBuf.front());
            gyrVector.push_back(gyrBuf.front());
        }
    }
    else
    {
        return false;
    }
    return !accVector.empty();
}

/// @brief 判断时间戳t之后是否有可用IMU数据
/// @param t
/// @return
bool Estimator::IMUAvailable(double t)
{
    std::lock_guard<std::mutex> bufLock(mBuf);
    if (!accBuf.empty() && t <= accBuf.back().first) // 加速度计buffer不为空，最新的imu数据时间戳大于t（队列是先进先出的，.front是最老的，.back是新的），则有可用imu数据
        return true;
    else
        return false;
}

void Estimator::processMeasurements()
{
    while (1)
    {
        FeatureBufEntry feature;
        vector<pair<double, Eigen::Vector3d>> accVector, gyrVector;
        bool has_feature = false;
        {
            std::lock_guard<std::mutex> bufLock(mBuf);
            if (!featureBuf.empty())
            {
                feature = featureBuf.front();
                has_feature = true;
            }
        }
        if (has_feature)
        {
            curTime = feature.ts + td;
            if (prevTime >= 0.0 && curTime <= prevTime + 1e-5)
            {
                // Online td step pushed curTime <= prevTime: clamp forward slightly or skip if
                // frame timestamp itself is non-monotonic so IMU interval stays strictly positive.
                if (feature.ts + td <= prevTime - 0.05)
                {
                    std::lock_guard<std::mutex> bufLock(mBuf);
                    if (!featureBuf.empty()) featureBuf.pop();
                    if (!MULTIPLE_THREAD) return;
                    continue;
                }
                curTime = prevTime + 1e-3;
            }
            while (1)
            {
                if ((!USE_IMU || IMUAvailable(curTime)))
                    break;
                else
                {
                    printf("wait for imu ... \n");
                    if (!MULTIPLE_THREAD)
                        return;
                    std::chrono::milliseconds dura(5);
                    std::this_thread::sleep_for(dura);
                }
            }
            bool imu_ok = !USE_IMU;
            {
                std::lock_guard<std::mutex> bufLock(mBuf);
                if (USE_IMU)
                    imu_ok = getIMUInterval(prevTime, curTime, accVector, gyrVector);

                if (!featureBuf.empty())
                    featureBuf.pop();
            }
            if (USE_IMU && (!imu_ok || accVector.empty()))
            {
                // Stale pre-reset frame (curTime <= accBuf.front()) or empty IMU gap: drop cleanly
                // without calling processImage() with a null or singular pre_integration.
                if (!MULTIPLE_THREAD)
                    return;
                continue;
            }

            double imu_proc_ms = 0.0;
            if (USE_IMU && !accVector.empty())
            {
                TicToc t_imu_proc;
                if (!initFirstPoseFlag)
                    initFirstIMUPose(accVector);
                for (size_t i = 0; i < accVector.size(); i++)
                {
                    double dt;
                    if (i == 0)
                        dt = (prevTime < 0.0) ? 0.0 : (accVector[i].first - prevTime);
                    else if (i == accVector.size() - 1)
                        dt = curTime - accVector[i - 1].first;
                    else
                        dt = accVector[i].first - accVector[i - 1].first;
                    if (dt < 0.0) dt = 0.0;
                    processIMU(accVector[i].first, dt, accVector[i].second, gyrVector[i].second);
                }
                imu_proc_ms = t_imu_proc.toc();
            }
            {
                std::lock_guard<std::recursive_mutex> processLock(mProcess);
                last_ceres_diag_.imu_ms = imu_proc_ms;
                const uint64_t resets_before = reset_counter_.load(std::memory_order_relaxed);
                processImage(feature.features, feature.ts, feature.cam0_readout_sec);
                const bool reset_occurred = (reset_counter_.load(std::memory_order_relaxed) != resets_before) ||
                                            (frame_count == 0 && prevTime < 0.0);
                if (!reset_occurred)
                    prevTime = curTime;
            }
        }

        if (!MULTIPLE_THREAD)
            break;

        std::chrono::milliseconds dura(2);
        std::this_thread::sleep_for(dura);
    }
}

/// @brief 初始化第一个IMU位姿
/// @param accVector
void Estimator::initFirstIMUPose(vector<pair<double, Eigen::Vector3d>> &accVector)
{
    printf("init first imu pose\n");
    initFirstPoseFlag = true;
    // return;
    Eigen::Vector3d averAcc(0, 0, 0);
    // 计算平均加速度
    int n = (int)accVector.size();
    for (size_t i = 0; i < accVector.size(); i++)
    {
        averAcc = averAcc + accVector[i].second;
    }
    averAcc = averAcc / n;
    if (has_bias_prior_)
    {
        const Eigen::Vector3d corrAcc = averAcc - prior_ba_;
        if (corrAcc.allFinite() && corrAcc.norm() > 1.0)
        {
            averAcc = corrAcc;
        }
    }
    printf("averge acc %f %f %f\n", averAcc.x(), averAcc.y(), averAcc.z());
    // 计算平均加速度方向和[0,0,1]垂直方向的旋转关系
    Matrix3d R0 = Utility::g2R(averAcc);
    // 从R0中解出偏航角
    double yaw = Utility::R2ypr(R0).x();
    // 仅修正偏航角方向的旋转，将初始姿态与重力方向对齐
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    Rs[0] = R0;
    cout << "init R0 " << endl
         << Rs[0] << endl;
    // Vs[0] = Vector3d(5, 0, 0);
}

void Estimator::initFirstPose(Eigen::Vector3d p, Eigen::Matrix3d r)
{
    Ps[0] = p;
    Rs[0] = r;
    initP = p;
    initR = r;
}

/// @brief 进行预积分，并用机械编排预测状态量
/// @param t imu数据的时间戳
/// @param dt imu数据时间戳和上一个历元时间戳之间的间隔
/// @param linear_acceleration t时刻imu数据的加计数据
/// @param angular_velocity t时刻imu数据的角速度数据
void Estimator::processIMU(double t, double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity)
{
    // 如果初始IMU数据还没赋值，则赋予上一个IMU数据变量当前这个IMU数据
    if (!first_imu)
    {
        first_imu = true;
        acc_0 = linear_acceleration;
        gyr_0 = angular_velocity;
    }

    // 如果第frame_count个预积分是空的，则要新建一个预积分量
    if (!pre_integrations[frame_count])
    {
        pre_integrations[frame_count] = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};
    }
    // 如果当前帧不是初始第一帧，则要进行预积分
    if (frame_count != 0)
    {
        // 第frame_count个预积分量计算
        pre_integrations[frame_count]->push_back(dt, linear_acceleration, angular_velocity);
        // Only run tmp_pre_integration during INITIAL (eliminates duplicate 480 Hz 15x15 propagation in NON_LINEAR).
        if (solver_flag != NON_LINEAR && tmp_pre_integration != nullptr)
            tmp_pre_integration->push_back(dt, linear_acceleration, angular_velocity);
        // 第frame_count帧和上一帧之间的IMU数据存储
        dt_buf[frame_count].push_back(dt);
        linear_acceleration_buf[frame_count].push_back(linear_acceleration);
        angular_velocity_buf[frame_count].push_back(angular_velocity);
        // 机械编排预测第frame_count帧的位姿和速度
        int j = frame_count;
        Vector3d un_acc_0 = Rs[j] * (acc_0 - Bas[j]) - g;
        Vector3d un_gyr = 0.5 * (gyr_0 + angular_velocity) - Bgs[j];
        Rs[j] *= Utility::deltaQ(un_gyr * dt).toRotationMatrix();
        Vector3d un_acc_1 = Rs[j] * (linear_acceleration - Bas[j]) - g;
        Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        Ps[j] += dt * Vs[j] + 0.5 * dt * dt * un_acc;
        Vs[j] += dt * un_acc;
    }
    // 将上一个IMU数据变量赋予当前IMU数据
    acc_0 = linear_acceleration;
    gyr_0 = angular_velocity;
}

/// @brief 处理图像帧，状态估计
/// @param image
/// @param header
void Estimator::processImage(const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &image, const double header,
                             double cam0_readout_sec)
{
    TicToc t_pre_opt;
    {
        const double saved_imu_ms = last_ceres_diag_.imu_ms;
        last_ceres_diag_ = CeresDiag{};
        last_ceres_diag_.imu_ms = saved_imu_ms;
    }
    ROS_DEBUG("new image coming ------------------------------------------");
    ROS_DEBUG("Adding feature points %lu", image.size());
    if (cam0_readout_sec > 0.0)
    {
        setEstimatorReadoutSec(this, cam0_readout_sec);
    }
    if (f_manager.addFeatureCheckParallax(frame_count, image, td, cam0_readout_sec)) // 检查特征的视差来判断边缘化情况（判断是否为加入滑窗的关键帧），同时这个函数也会将特征推入feature_manager
    {
        marginalization_flag = MARGIN_OLD; // 要是当前帧特征质量好，就把最老的关键帧边缘化掉
        // printf("keyframe\n");
    }
    else
    {
        marginalization_flag = MARGIN_SECOND_NEW; // 要是当前帧特征质量不怎么地，就边缘化新的帧
        // printf("non-keyframe\n");
    }

    ROS_DEBUG("%s", marginalization_flag ? "Non-keyframe" : "Keyframe");
    ROS_DEBUG("Solving %d", frame_count);
    ROS_DEBUG("number of feature: %d", f_manager.getFeatureCount());
    Headers[frame_count] = header;

    if (solver_flag != NON_LINEAR)
    {
        ImageFrame imageframe(image, header);
        imageframe.pre_integration = tmp_pre_integration;
        all_image_frame.insert(make_pair(header, imageframe));
        tmp_pre_integration = new IntegrationBase{acc_0, gyr_0, Bas[frame_count], Bgs[frame_count]};
    }

    if (ESTIMATE_EXTRINSIC == 2) // 如果要在线标定外参，就要找当前帧和上一帧之间的特征关联，结合预积分量进行外参优化
    {
        ROS_INFO("calibrating extrinsic param, rotation movement is needed");
        if (frame_count != 0 && pre_integrations[frame_count] != nullptr)
        {
            vector<pair<Vector3d, Vector3d>> corres = f_manager.getCorresponding(frame_count - 1, frame_count);
            Matrix3d calib_ric;
            if (initial_ex_rotation.CalibrationExRotation(corres, pre_integrations[frame_count]->delta_q, calib_ric))
            {
                ROS_WARN("initial extrinsic rotation calib success");
                ROS_WARN_STREAM("initial extrinsic rotation: " << endl
                                                               << calib_ric);
                ric[0] = calib_ric;
                RIC[0] = calib_ric;
                ESTIMATE_EXTRINSIC = 1;
            }
        }
    }

    // 要是系统没初始化，需要先将系统初始化
    if (solver_flag == INITIAL)
    {
        // monocular + IMU initilization
        // 单目视觉惯性初始化
        if (!STEREO && USE_IMU)
        {
            if (frame_count == WINDOW_SIZE) // 凑够一个滑窗的图像帧才能进行初始化
            {
                bool result = false;
                // 如果不需要在线标定外参，而且当前帧时间戳与初始时间戳大于0.1s，则可以进行sfm
                if (ESTIMATE_EXTRINSIC != 2 && (header - initial_timestamp) > 0.1)
                {

                    result = initialStructure();
                    initial_timestamp = header;
                }
                if (result)
                {
                    optimization();
                    last_R = Rs[WINDOW_SIZE];
                    last_P = Ps[WINDOW_SIZE];
                    last_R0 = Rs[0];
                    last_P0 = Ps[0];
                    solver_flag = NON_LINEAR;
                    for (auto &kv : all_image_frame)
                    {
                        if (kv.second.pre_integration != nullptr && kv.second.pre_integration != tmp_pre_integration)
                        {
                            delete kv.second.pre_integration;
                            kv.second.pre_integration = nullptr;
                        }
                    }
                    all_image_frame.clear();
                    if (tmp_pre_integration != nullptr)
                    {
                        delete tmp_pre_integration;
                        tmp_pre_integration = nullptr;
                    }
                    slideWindow();
                    ROS_INFO("Initialization finish!");
                }
                else
                    slideWindow();
            }
        }

        // stereo + IMU initilization
        // Strictly Stereo+IMU (no silent mono fallback): if stereo cannot initialize, roll back
        // cleanly without leaking a marginalization prior and report the exact failure reason.
        if (STEREO && USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric, td);
            if (frame_count == WINDOW_SIZE)
            {
                // Defensive invariant: an uninitialized estimator must never carry a stale prior.
                if (last_marginalization_info != nullptr)
                {
                    delete last_marginalization_info;
                    last_marginalization_info = nullptr;
                    last_marginalization_parameter_blocks.clear();
                }

                int triangulated = 0;
                for (const auto &it_per_id : f_manager.feature)
                {
                    if (it_per_id.estimated_depth > 0) triangulated++;
                }
                bool stereoInitOk = false;
                bool finiteOk = true;
                double maxBa = 0.0, maxBg = 0.0, maxV = 0.0;
                double maxBaDev = 0.0, maxBgDev = 0.0;
                if (triangulated >= 8)
                {
                    Vector3d pBackup[WINDOW_SIZE + 1];
                    Vector3d vBackup[WINDOW_SIZE + 1];
                    Matrix3d rBackup[WINDOW_SIZE + 1];
                    Vector3d bgBackup[WINDOW_SIZE + 1];
                    Vector3d baBackup[WINDOW_SIZE + 1];
                    for (int k = 0; k <= WINDOW_SIZE; k++)
                    {
                        pBackup[k] = Ps[k];
                        vBackup[k] = Vs[k];
                        rBackup[k] = Rs[k];
                        bgBackup[k] = Bgs[k];
                        baBackup[k] = Bas[k];
                    }
                    const double tdBackup = td;
                    const int openExBackup = openExEstimation;
                    Vector3d ticBackup[2] = {tic[0], tic[1]};
                    Matrix3d ricBackup[2] = {ric[0], ric[1]};
                    // Save raw per-feature depth & solve_flag so rollback never stamps INIT_DEPTH onto
                    // un-triangulated (-1.0) features (P0-05).
                    std::vector<std::pair<double, int>> featDepthBackup;
                    featDepthBackup.reserve(f_manager.feature.size());
                    for (const auto &f : f_manager.feature)
                    {
                        featDepthBackup.emplace_back(f.estimated_depth, f.solve_flag);
                    }

                    // Solve initial gyro bias directly from merged pre_integrations[1..WINDOW_SIZE]
                    // and Rs[0..WINDOW_SIZE] so MARGIN_SECOND_NEW slides during INITIAL never desync
                    // multi-frame Rs rotations from unmerged 1-frame all_image_frame preintegrations (P0-06).
                    {
                        Matrix3d A_bg = Matrix3d::Zero();
                        Vector3d b_bg = Vector3d::Zero();
                        int bg_segs = 0;
                        for (int k = 0; k < WINDOW_SIZE; k++)
                        {
                            if (pre_integrations[k + 1] == nullptr ||
                                pre_integrations[k + 1]->sum_dt < 1e-4 ||
                                pre_integrations[k + 1]->sum_dt >= 10.0)
                                continue;
                            const Eigen::Quaterniond q_ij(Rs[k].transpose() * Rs[k + 1]);
                            const Matrix3d J_bg = pre_integrations[k + 1]->jacobian.block<3, 3>(O_R, O_BG);
                            const Vector3d r_q = 2.0 * (pre_integrations[k + 1]->delta_q.inverse() * q_ij).vec();
                            A_bg += J_bg.transpose() * J_bg;
                            b_bg += J_bg.transpose() * r_q;
                            ++bg_segs;
                        }
                        if (bg_segs >= 4)
                        {
                            const Vector3d delta_bg = A_bg.ldlt().solve(b_bg);
                            ROS_INFO("solveGyroscopeBias: delta_bg=(%.4f,%.4f,%.4f) |dbg|=%.4f (hasPrior=%d)",
                                     delta_bg.x(), delta_bg.y(), delta_bg.z(), delta_bg.norm(),
                                     has_bias_prior_ ? 1 : 0);
                            const double max_dbg = has_bias_prior_ ? 0.025 : 0.08;
                            if (delta_bg.allFinite() && delta_bg.norm() < max_dbg)
                            {
                                Vector3d new_bg = Bgs[0] + delta_bg;
                                if (has_bias_prior_)
                                {
                                    // Keep calibrated IMU gyro bias prior anchored within +-0.015 rad/s (~0.86 deg/s)
                                    // during stereo init/reboot so noisy short tracks can never blow bg to -2 deg/s.
                                    const Vector3d from_prior = new_bg - prior_bg_;
                                    const double fp_norm = from_prior.norm();
                                    if (fp_norm > 0.015)
                                    {
                                        new_bg = prior_bg_ + from_prior * (0.015 / fp_norm);
                                    }
                                }
                                if (new_bg.allFinite() && new_bg.norm() < 0.25)
                                {
                                    for (int k = 0; k <= WINDOW_SIZE; k++)
                                        Bgs[k] = new_bg;
                                }
                            }
                        }
                    }
                    for (int k = 0; k <= WINDOW_SIZE; k++)
                    {
                        if (pre_integrations[k] != nullptr)
                            pre_integrations[k]->repropagate(Bas[k], Bgs[k]);
                    }
                    optimization();

                    for (int k = 0; k <= WINDOW_SIZE; k++)
                    {
                        if (!Ps[k].allFinite() || !Vs[k].allFinite() || !Rs[k].allFinite() ||
                            !Bas[k].allFinite() || !Bgs[k].allFinite())
                        {
                            finiteOk = false;
                            break;
                        }
                        maxBa = std::max(maxBa, Bas[k].norm());
                        maxBg = std::max(maxBg, Bgs[k].norm());
                        if (has_bias_prior_)
                        {
                            maxBaDev = std::max(maxBaDev, (Bas[k] - prior_ba_).norm());
                            maxBgDev = std::max(maxBgDev, (Bgs[k] - prior_bg_).norm());
                        }
                        maxV = std::max(maxV, Vs[k].norm());
                    }
                    // Reject unphysical initial bias jumps so short stereo windows never accept
                    // a 10-14 deg/s gyro bias or ~6 deg gravity/accel-bias tilt on startup/reboot.
                    const bool bgInitOk = has_bias_prior_ ? (maxBgDev < 0.030 && maxBg < 0.10) : (maxBg < 0.08);
                    const bool baInitOk = has_bias_prior_ ? (maxBaDev < 0.45 && maxBa < 1.2) : (maxBa < 1.2);
                    if (finiteOk && baInitOk && bgInitOk && maxV < 3.0)
                    {
                        last_R = Rs[WINDOW_SIZE];
                        last_P = Ps[WINDOW_SIZE];
                        last_R0 = Rs[0];
                        last_P0 = Ps[0];
                        solver_flag = NON_LINEAR;
                        stereo_init_fail_streak_ = 0;
                        // Release init-only history/tmp_pre_integration now that we are NON_LINEAR (P2-04).
                        for (auto &kv : all_image_frame)
                        {
                            if (kv.second.pre_integration != nullptr && kv.second.pre_integration != tmp_pre_integration)
                            {
                                delete kv.second.pre_integration;
                                kv.second.pre_integration = nullptr;
                            }
                        }
                        all_image_frame.clear();
                        if (tmp_pre_integration != nullptr)
                        {
                            delete tmp_pre_integration;
                            tmp_pre_integration = nullptr;
                        }
                        slideWindow();
                        stereoInitOk = true;
                        ROS_INFO("Stereo+IMU Initialization finish! (%d triangulated, max|ba|=%.3f(d=%.3f) max|bg|=%.4f(d=%.4f) max|v|=%.2f)",
                                 triangulated, maxBa, maxBaDev, maxBg, maxBgDev, maxV);
                    }
                    if (!stereoInitOk)
                    {
                        // Full rollback: delete the marginalization prior created by the trial
                        // optimization() and restore all poses, velocities, biases, extrinsics,
                        // td, depths, and pre-integrations so the next attempt starts clean.
                        if (last_marginalization_info != nullptr)
                        {
                            delete last_marginalization_info;
                            last_marginalization_info = nullptr;
                            last_marginalization_parameter_blocks.clear();
                        }
                        for (int k = 0; k <= WINDOW_SIZE; k++)
                        {
                            Ps[k] = pBackup[k];
                            Vs[k] = vBackup[k];
                            Rs[k] = rBackup[k];
                            Bgs[k] = bgBackup[k];
                            Bas[k] = baBackup[k];
                            if (pre_integrations[k] != nullptr)
                            {
                                pre_integrations[k]->repropagate(Bas[k], Bgs[k]);
                            }
                        }
                        td = tdBackup;
                        openExEstimation = openExBackup;
                        tic[0] = ticBackup[0];
                        tic[1] = ticBackup[1];
                        ric[0] = ricBackup[0];
                        ric[1] = ricBackup[1];
                        size_t fi = 0;
                        for (auto &f : f_manager.feature)
                        {
                            if (fi < featDepthBackup.size())
                            {
                                f.estimated_depth = featDepthBackup[fi].first;
                                f.solve_flag = featDepthBackup[fi].second;
                            }
                            ++fi;
                        }
                    }
                }
                if (!stereoInitOk)
                {
                    ++stereo_init_fail_streak_;
                    if (stereo_init_fail_streak_ == 1 || (stereo_init_fail_streak_ % 10) == 0)
                    {
                        if (triangulated < 8)
                        {
                            ROS_WARN("Stereo+IMU init waiting: too few stereo triangulated features (%d < 8, streak=%d)",
                                     triangulated, stereo_init_fail_streak_);
                        }
                        else
                        {
                            ROS_WARN("Stereo+IMU init deferred (streak=%d, tri=%d, finite=%d, max|ba|=%.2f(d=%.2f) max|bg|=%.3f(d=%.3f) max|v|=%.2f)",
                                     stereo_init_fail_streak_, triangulated, finiteOk ? 1 : 0, maxBa, maxBaDev, maxBg, maxBgDev, maxV);
                        }
                    }
                    // If stereo features exist but bias/velocity fail persistently (e.g. initFirstIMUPose
                    // captured a tilted gravity vector while moving), re-acquire a fresh gravity pose.
                    if (triangulated >= 8 && stereo_init_fail_streak_ >= 25)
                    {
                        ROS_WARN("Stereo+IMU init failed %d consecutive times — resetting initial IMU gravity pose",
                                 stereo_init_fail_streak_);
                        clearState();
                        setParameter(false);
                        return;
                    }
                    // After 3 consecutive failures while stationary, force MARGIN_OLD so a bad
                    // frame 0 slides out immediately instead of pinning for 25 frames (P0-06).
                    if (stereo_init_fail_streak_ >= 3)
                    {
                        marginalization_flag = MARGIN_OLD;
                    }
                    slideWindow();
                }
            }
        }

        // stereo only initilization
        if (STEREO && !USE_IMU)
        {
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
            f_manager.triangulate(frame_count, Ps, Rs, tic, ric, td);
            optimization();

            if (frame_count == WINDOW_SIZE)
            {
                optimization();
                last_R = Rs[WINDOW_SIZE];
                last_P = Ps[WINDOW_SIZE];
                last_R0 = Rs[0];
                last_P0 = Ps[0];
                solver_flag = NON_LINEAR;
                slideWindow();
                ROS_INFO("Initialization finish!");
            }
        }

        if (frame_count < WINDOW_SIZE)
        {
            frame_count++;
            int prev_frame = frame_count - 1;
            Ps[frame_count] = Ps[prev_frame];
            Vs[frame_count] = Vs[prev_frame];
            Rs[frame_count] = Rs[prev_frame];
            Bas[frame_count] = Bas[prev_frame];
            Bgs[frame_count] = Bgs[prev_frame];
        }
    }
    else
    {
        TicToc t_solve;
        if (!USE_IMU)
            f_manager.initFramePoseByPnP(frame_count, Ps, Rs, tic, ric);
        f_manager.triangulate(frame_count, Ps, Rs, tic, ric, td);
        last_ceres_diag_.pre_opt_ms = t_pre_opt.toc();
        optimization();
        TicToc t_post_opt;
        set<int> removeIndex;
        outliersRejection(removeIndex);
        f_manager.removeOutlier(removeIndex);
        if (!MULTIPLE_THREAD)
        {
            predictPtsInNextFrame();
        }

        ROS_DEBUG("solver costs: %fms", t_solve.toc());

        if (failureDetection())
        {
            ROS_WARN("failure detection!");
            failure_occur = 1;
            clearState();
            // Do not rewrite static factor sqrt_info on reboot (prevents parallel replay race, P1-10).
            setParameter(false);
            ROS_WARN("system reboot!");
            return;
        }

        slideWindow();
        f_manager.removeFailures();
        last_ceres_diag_.post_opt_ms = t_post_opt.toc();
        // prepare output of VINS
        key_poses.clear();
        for (int i = 0; i <= WINDOW_SIZE; i++)
            key_poses.push_back(Ps[i]);

        last_R = Rs[WINDOW_SIZE];
        last_P = Ps[WINDOW_SIZE];
        last_R0 = Rs[0];
        last_P0 = Ps[0];
    }
}

/// @brief 初始化结构，sfm出一些初始姿态、位置和点的位置
/// @return
bool Estimator::initialStructure()
{
    TicToc t_sfm;
    // check imu observibility
    // 先检查IMU可观性，实际上就是检查IMU是否有充分运动（激励）但这段代码算了半天最后也没起作用，要不咱直接看下面sfm的代码吧
    {
        map<double, ImageFrame>::iterator frame_it;
        Vector3d sum_g = Vector3d::Zero();
        int valid_g = 0;
        if (all_image_frame.size() < 2) return false;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            if (frame_it->second.pre_integration == nullptr) continue;
            double dt = frame_it->second.pre_integration->sum_dt;
            if (dt <= 1e-6) continue;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            sum_g += tmp_g;
            ++valid_g;
        }
        if (valid_g < 2) return false;
        Vector3d aver_g = sum_g / valid_g;
        double var = 0;
        for (frame_it = all_image_frame.begin(), frame_it++; frame_it != all_image_frame.end(); frame_it++)
        {
            if (frame_it->second.pre_integration == nullptr) continue;
            double dt = frame_it->second.pre_integration->sum_dt;
            if (dt <= 1e-6) continue;
            Vector3d tmp_g = frame_it->second.pre_integration->delta_v / dt;
            var += (tmp_g - aver_g).transpose() * (tmp_g - aver_g);
        }
        var = sqrt(var / valid_g);
        if (var < 0.15)
        {
            ROS_INFO("IMU excitation not enough! var=%.3f", var);
            return false;
        }
    }
    // global sfm

    Quaterniond Q[frame_count + 1];           // 准备frame_count+1个位置来存放旋转Q
    Vector3d T[frame_count + 1];              // 准备frame_count+1个位置来存放平移T
    map<int, Vector3d> sfm_tracked_points;    // 准备个map存放[feature_id，特征点]
    vector<SFMFeature> sfm_f;                 // 准备个vector存放sfm出来的特征
    for (auto &it_per_id : f_manager.feature) // 遍历滑窗内所有特征
    {
        int imu_j = it_per_id.start_frame - 1; // 开一个计数器
        SFMFeature tmp_feature;                // 建立一个临时sfmfeature
        tmp_feature.state = false;             // sfmfeature状态先置为否，这个状态代表是否三角化
        tmp_feature.id = it_per_id.feature_id; // sfmfeature的id置为特征id
        // 遍历该特征的历史观测（归一化平面的点坐标），将存到tmp_feature当中
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            Vector3d pts_j = it_per_frame.point;
            // SFMFeature的observation中，存储了一个空间点应的所有的观测帧id和归一化平面点
            tmp_feature.observation.push_back(make_pair(imu_j, Eigen::Vector2d{pts_j.x(), pts_j.y()}));
        }
        sfm_f.push_back(tmp_feature);
    }
    Matrix3d relative_R;
    Vector3d relative_T;
    int l;
    // 在滑窗内找一帧质量好的作为参考帧，计算其与滑窗内最后一帧的相对位姿
    if (!relativePose(relative_R, relative_T, l))
    {
        ROS_INFO("Not enough features or parallax; Move device around");
        return false;
    }
    // 创建一个sfm器，利用刚才找到的第l帧和滑窗最后一帧的相对位姿进行全局sfm
    GlobalSFM sfm;
    if (!sfm.construct(frame_count + 1, Q, T, l,
                       relative_R, relative_T,
                       sfm_f, sfm_tracked_points))
    {
        ROS_WARN("initialStructure: global SFM failed! (l=%d, fc=%d, sfm_f=%zu)", l, frame_count, sfm_f.size());
        // 全局sfm失败了，将最老的帧丢弃
        marginalization_flag = MARGIN_OLD;
        return false;
    }

    // solve pnp for all frame
    map<double, ImageFrame>::iterator frame_it;
    map<int, Vector3d>::iterator it;
    frame_it = all_image_frame.begin();
    // 遍历每个图像帧
    for (int i = 0; frame_it != all_image_frame.end(); frame_it++)
    {
        // provide initial guess
        cv::Mat r, rvec, t, D, tmp_r;
        if ((frame_it->first) == Headers[i]) // 窗口内的帧位姿态都已经sfm出来了，直接赋值，设为关键帧
        {
            frame_it->second.is_key_frame = true;
            frame_it->second.R = Q[i].toRotationMatrix() * RIC[0].transpose();
            frame_it->second.T = T[i];
            i++;
            continue;
        }
        if ((frame_it->first) > Headers[i])
        {
            i++;
        }
        Matrix3d R_inital = (Q[i].inverse()).toRotationMatrix(); // 如果不是窗口内的帧，而是时间戳大于窗口内第i帧时间戳，以窗口内第i帧位姿为初值
        Vector3d P_inital = -R_inital * T[i];
        cv::eigen2cv(R_inital, tmp_r);
        cv::Rodrigues(tmp_r, rvec);
        cv::eigen2cv(P_inital, t);

        frame_it->second.is_key_frame = false;
        vector<cv::Point3f> pts_3_vector;
        vector<cv::Point2f> pts_2_vector;
        for (auto &id_pts : frame_it->second.points) // 遍历一下图像帧的特征点，找到sfm出来的对应空间点，为PnP做准备
        {
            int feature_id = id_pts.first;
            for (auto &i_p : id_pts.second)
            {
                it = sfm_tracked_points.find(feature_id);
                if (it != sfm_tracked_points.end())
                {
                    Vector3d world_pts = it->second;
                    cv::Point3f pts_3(world_pts(0), world_pts(1), world_pts(2));
                    pts_3_vector.push_back(pts_3);
                    Vector2d img_pts = i_p.second.head<2>();
                    cv::Point2f pts_2(img_pts(0), img_pts(1));
                    pts_2_vector.push_back(pts_2);
                }
            }
        }
        cv::Mat K = (cv::Mat_<double>(3, 3) << 1, 0, 0, 0, 1, 0, 0, 0, 1);
        if (pts_3_vector.size() < 6)
        {
            ROS_WARN("initialStructure: all_image_frame PnP too few pts=%zu (i=%d, tracked=%zu)",
                     pts_3_vector.size(), i, sfm_tracked_points.size());
            return false;
        }
        // Robust PoseLib LO-RANSAC P3P + Cauchy bundle adjustment (replacing un-robust cv::solvePnP),
        // with clean fallback to cv::solvePnP only if PoseLib fails to find >= 6 inliers.
        bool pnp_solved = false;
        MatrixXd R_pnp, tmp_R_pnp;
        MatrixXd T_pnp;
        {
            const double focal_px = std::max(150.0, FOCAL_LENGTH);
            const double reproj_thr = 6.0 / focal_px;
            std::vector<poselib::Point2D> pImg;
            std::vector<poselib::Point3D> pObj;
            pImg.reserve(pts_2_vector.size());
            pObj.reserve(pts_3_vector.size());
            for (size_t k = 0; k < pts_3_vector.size(); ++k)
            {
                pImg.emplace_back(pts_2_vector[k].x, pts_2_vector[k].y);
                pObj.emplace_back(pts_3_vector[k].x, pts_3_vector[k].y, pts_3_vector[k].z);
            }
            poselib::RansacOptions rOpt;
            rOpt.max_iterations = 300;
            rOpt.min_iterations = 20;
            rOpt.success_prob = 0.99;
            rOpt.max_reproj_error = reproj_thr;
            rOpt.progressive_sampling = true;
            rOpt.score_initial_model = true;
            rOpt.seed = 42;

            poselib::CameraPose pose_pnp(R_inital, P_inital);
            std::vector<char> inliers;
            const poselib::RansacStats stats = poselib::ransac_pnp(pImg, pObj, rOpt, &pose_pnp, &inliers);
            if (stats.num_inliers >= 6 && inliers.size() == pObj.size() &&
                pose_pnp.R().allFinite() && pose_pnp.t.allFinite())
            {
                std::vector<poselib::Point2D> inl2;
                std::vector<poselib::Point3D> inl3;
                inl2.reserve(stats.num_inliers);
                inl3.reserve(stats.num_inliers);
                for (size_t k = 0; k < inliers.size(); ++k)
                {
                    if (inliers[k])
                    {
                        inl2.push_back(pImg[k]);
                        inl3.push_back(pObj[k]);
                    }
                }
                if (inl2.size() >= 6)
                {
                    poselib::BundleOptions bOpt;
                    bOpt.loss_type = poselib::BundleOptions::CAUCHY;
                    bOpt.loss_scale = reproj_thr;
                    poselib::bundle_adjust(inl2, inl3, &pose_pnp, bOpt);
                }
                if (pose_pnp.R().allFinite() && pose_pnp.t.allFinite())
                {
                    tmp_R_pnp = pose_pnp.R();
                    R_pnp = tmp_R_pnp.transpose();
                    T_pnp = R_pnp * (-pose_pnp.t);
                    pnp_solved = true;
                }
            }
        }
        if (!pnp_solved)
        {
            if (!cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, 1))
            {
                if (!cv::solvePnP(pts_3_vector, pts_2_vector, K, D, rvec, t, false, cv::SOLVEPNP_EPNP))
                {
                    ROS_WARN("initialStructure: all_image_frame solvePnP failed (pts=%zu, i=%d)", pts_3_vector.size(), i);
                    return false;
                }
            }
            cv::Rodrigues(rvec, r);
            cv::cv2eigen(r, tmp_R_pnp);
            R_pnp = tmp_R_pnp.transpose();
            cv::cv2eigen(t, T_pnp);
            T_pnp = R_pnp * (-T_pnp);
        }
        frame_it->second.R = R_pnp * RIC[0].transpose();
        frame_it->second.T = T_pnp;
    }

    // 在获取了sfm初始化结果以后，就要做惯性相关的初始化了
    if (visualInitialAlign())
        return true;
    else
    {
        ROS_INFO("misalign visual structure with IMU");
        return false;
    }
}

bool Estimator::visualInitialAlign()
{
    TicToc t_g;
    VectorXd x;
    // solve scale
    // 惯性初始化，求解bias和重力方向，完成视觉-惯性对齐
    // 送进这个函数是estimator滑窗中的陀螺零偏、重力引用，以及用于存放尺度因子的x
    // 这里面都是构造残差项，通过令error=0构造Hx=b线性方程，利用乔里斯基分解直接求解线性方程，不是通过非线性优化求解的
    bool result = VisualIMUAlignment(all_image_frame, Bgs, g, x);
    if (!result)
    {
        ROS_WARN("initialStructure: visualInitialAlign solve g failed!");
        return false;
    }

    // change state
    // 更新状态
    for (int i = 0; i <= frame_count; i++)
    {
        Matrix3d Ri = all_image_frame[Headers[i]].R;
        Vector3d Pi = all_image_frame[Headers[i]].T;
        Ps[i] = Pi;
        Rs[i] = Ri;
        all_image_frame[Headers[i]].is_key_frame = true;
    }
    double s = (x.tail<1>())(0);
    // 根据新的bias重新积分
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        if (pre_integrations[i] != nullptr)
            pre_integrations[i]->repropagate(Bas[i], Bgs[i]);
    }
    // 根据新的尺度因子重新放缩平移
    for (int i = frame_count; i >= 0; i--)
        Ps[i] = s * Ps[i] - Rs[i] * TIC[0] - (s * Ps[0] - Rs[0] * TIC[0]);
    int kv = -1;
    int fi = 0;
    map<double, ImageFrame>::iterator frame_i;
    // Index x by all_image_frame index `fi` (not keyframe counter `kv`) so non-keyframe slots never shift Vs (P0-06).
    for (frame_i = all_image_frame.begin(); frame_i != all_image_frame.end(); frame_i++, fi++)
    {
        if (frame_i->second.is_key_frame)
        {
            kv++;
            if (kv <= frame_count && (fi * 3 + 3) <= x.size())
                Vs[kv] = frame_i->second.R * x.segment<3>(fi * 3);
        }
    }

    Matrix3d R0 = Utility::g2R(g);
    double yaw = Utility::R2ypr(R0 * Rs[0]).x();
    R0 = Utility::ypr2R(Eigen::Vector3d{-yaw, 0, 0}) * R0;
    g = R0 * g;
    // Matrix3d rot_diff = R0 * Rs[0].transpose();
    Matrix3d rot_diff = R0;
    for (int i = 0; i <= frame_count; i++)
    {
        Ps[i] = rot_diff * Ps[i];
        Rs[i] = rot_diff * Rs[i];
        Vs[i] = rot_diff * Vs[i];
    }
    ROS_DEBUG_STREAM("g0     " << g.transpose());
    ROS_DEBUG_STREAM("my R0  " << Utility::R2ypr(Rs[0]).transpose());

    f_manager.clearDepth();
    f_manager.triangulate(frame_count, Ps, Rs, tic, ric, td);

    return true;
}

/// @brief 找滑窗内匹配足够多的一个历史帧，并计算其与最新一帧的相对位姿
/// @param relative_R
/// @param relative_T
/// @param l
/// @return
bool Estimator::relativePose(Matrix3d &relative_R, Vector3d &relative_T, int &l)
{
    int best_corres = 0;
    double best_parallax_px = 0.0;
    int rt_tried = 0;
    for (int i = 0; i < WINDOW_SIZE; i++)
    {
        vector<pair<Vector3d, Vector3d>> corres;
        corres = f_manager.getCorresponding(i, WINDOW_SIZE);
        if ((int)corres.size() > best_corres)
            best_corres = (int)corres.size();
        if (corres.size() >= 16)
        {
            double sum_parallax = 0;
            double average_parallax;
            for (int j = 0; j < int(corres.size()); j++)
            {
                Vector2d pts_0(corres[j].first(0), corres[j].first(1));
                Vector2d pts_1(corres[j].second(0), corres[j].second(1));
                double parallax = (pts_0 - pts_1).norm();
                sum_parallax = sum_parallax + parallax;
            }
            average_parallax = 1.0 * sum_parallax / int(corres.size());
            double parallax_px = average_parallax * FOCAL_LENGTH;
            if (parallax_px > best_parallax_px)
                best_parallax_px = parallax_px;
            if (parallax_px > 20.0)
            {
                rt_tried++;
                if (m_estimator.solveRelativeRT(corres, relative_R, relative_T))
                {
                    l = i;
                    ROS_INFO("relativePose ok: l=%d corres=%d parallax=%.1fpx", l, (int)corres.size(), parallax_px);
                    return true;
                }
            }
        }
    }
    static std::atomic<int> rp_log{0};
    if (rp_log.fetch_add(1, std::memory_order_relaxed) % 10 == 0)
    {
        ROS_INFO("relativePose wait: best_corres=%d best_parallax=%.1fpx rt_tried=%d", best_corres, best_parallax_px, rt_tried);
    }
    return false;
}

void Estimator::vector2double()
{
    for (int i = 0; i <= WINDOW_SIZE; i++)
    {
        para_Pose[i][0] = Ps[i].x();
        para_Pose[i][1] = Ps[i].y();
        para_Pose[i][2] = Ps[i].z();
        Quaterniond q{Rs[i]};
        para_Pose[i][3] = q.x();
        para_Pose[i][4] = q.y();
        para_Pose[i][5] = q.z();
        para_Pose[i][6] = q.w();

        if (USE_IMU)
        {
            para_SpeedBias[i][0] = Vs[i].x();
            para_SpeedBias[i][1] = Vs[i].y();
            para_SpeedBias[i][2] = Vs[i].z();

            para_SpeedBias[i][3] = Bas[i].x();
            para_SpeedBias[i][4] = Bas[i].y();
            para_SpeedBias[i][5] = Bas[i].z();

            para_SpeedBias[i][6] = Bgs[i].x();
            para_SpeedBias[i][7] = Bgs[i].y();
            para_SpeedBias[i][8] = Bgs[i].z();
        }
    }

    for (int i = 0; i < NUM_OF_CAM; i++)
    {
        para_Ex_Pose[i][0] = tic[i].x();
        para_Ex_Pose[i][1] = tic[i].y();
        para_Ex_Pose[i][2] = tic[i].z();
        Quaterniond q{ric[i]};
        para_Ex_Pose[i][3] = q.x();
        para_Ex_Pose[i][4] = q.y();
        para_Ex_Pose[i][5] = q.z();
        para_Ex_Pose[i][6] = q.w();
    }

    VectorXd dep = f_manager.getDepthVector();
    const int n_feat = std::min(f_manager.getFeatureCount(), NUM_OF_F);
    for (int i = 0; i < n_feat; i++)
        para_Feature[i][0] = dep(i);

    para_Td[0][0] = td;
}

void Estimator::double2vector()
{
    const bool had_failure = failure_occur;
    Matrix3d origin_R0_mat = had_failure ? last_R0 : Rs[0];
    Vector3d origin_P0 = had_failure ? last_P0 : Ps[0];
    if (failure_occur)
    {
        failure_occur = 0;
    }

    if (USE_IMU)
    {
        // Singularity-free optimal Z-axis (yaw-only) rotation aligning R0_ceres -> origin_R0_mat
        // without ever using Euler R2ypr (which hits gimbal lock at Android upright pitch ~ -89.1 deg
        // and previously tilted the entire world off fixed gravity G=(0,0,9.81), P0-02).
        const Matrix3d R0_ceres = Quaterniond(
            para_Pose[0][6], para_Pose[0][3], para_Pose[0][4], para_Pose[0][5])
            .normalized().toRotationMatrix();
        const Matrix3d M = origin_R0_mat * R0_ceres.transpose();
        const double psi = std::atan2(M(1, 0) - M(0, 1), M(0, 0) + M(1, 1));

        // Always enforce the exact 4-DoF (XYZ + Z-yaw) gauge lock on frame 0.
        // Stereo+IMU has an unobservable 4-DoF world nullspace whose FEJ/marginalization
        // residual can pull para_Pose[0] several degrees per solve; cancelling `psi` and
        // anchoring `origin_P0` eliminates that nullspace drift completely, while
        // `VioLoopCloser` (`PoseGraph6DoF`) owns locking live poses onto Pre-Scan BA anchors.
        const double c = std::cos(psi);
        const double s = std::sin(psi);
        Matrix3d rot_diff = Matrix3d::Identity();
        rot_diff(0, 0) = c;  rot_diff(0, 1) = -s;
        rot_diff(1, 0) = s;  rot_diff(1, 1) = c;

        for (int i = 0; i <= WINDOW_SIZE; i++)
        {

            Rs[i] = rot_diff * Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();

            Ps[i] = rot_diff * Vector3d(para_Pose[i][0] - para_Pose[0][0],
                                        para_Pose[i][1] - para_Pose[0][1],
                                        para_Pose[i][2] - para_Pose[0][2]) +
                    origin_P0;

            Vs[i] = rot_diff * Vector3d(para_SpeedBias[i][0],
                                        para_SpeedBias[i][1],
                                        para_SpeedBias[i][2]);

            Bas[i] = Vector3d(para_SpeedBias[i][3],
                              para_SpeedBias[i][4],
                              para_SpeedBias[i][5]);

            Bgs[i] = Vector3d(para_SpeedBias[i][6],
                              para_SpeedBias[i][7],
                              para_SpeedBias[i][8]);
        }
    }
    else
    {
        for (int i = 0; i <= WINDOW_SIZE; i++)
        {
            Rs[i] = Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]).normalized().toRotationMatrix();

            Ps[i] = Vector3d(para_Pose[i][0], para_Pose[i][1], para_Pose[i][2]);
        }
    }

    if (USE_IMU)
    {
        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            tic[i] = Vector3d(para_Ex_Pose[i][0],
                              para_Ex_Pose[i][1],
                              para_Ex_Pose[i][2]);
            ric[i] = Quaterniond(para_Ex_Pose[i][6],
                                 para_Ex_Pose[i][3],
                                 para_Ex_Pose[i][4],
                                 para_Ex_Pose[i][5])
                         .normalized()
                         .toRotationMatrix();
        }
    }

    VectorXd dep = f_manager.getDepthVector();
    const int n_feat = std::min(f_manager.getFeatureCount(), NUM_OF_F);
    for (int i = 0; i < n_feat; i++)
        dep(i) = para_Feature[i][0];
    f_manager.setDepth(dep);

    if (USE_IMU)
    {
        const double td_lo = std::max(-0.05, TD - 0.035);
        const double td_hi = std::min(0.05, TD + 0.035);
        td = std::max(td_lo, std::min(td_hi, para_Td[0][0]));
    }
}

bool Estimator::failureDetection()
{
    char reasonBuf[96];
    if (!Ps[WINDOW_SIZE].allFinite() || !Vs[WINDOW_SIZE].allFinite() || !Rs[WINDOW_SIZE].allFinite())
    {
        last_failure_reason = "non-finite VIO state";
        ROS_ERROR("non-finite VIO state detected, rebooting estimator");
        return true;
    }
    if (Bas[WINDOW_SIZE].norm() > 2.5)
    {
        std::snprintf(reasonBuf, sizeof(reasonBuf), "big IMU acc bias (%.3f > 2.5)", Bas[WINDOW_SIZE].norm());
        last_failure_reason = reasonBuf;
        ROS_WARN("big IMU acc bias estimation %.3f, rebooting", Bas[WINDOW_SIZE].norm());
        return true;
    }
    if (Bgs[WINDOW_SIZE].norm() > 0.5)
    {
        std::snprintf(reasonBuf, sizeof(reasonBuf), "big IMU gyr bias (%.3f > 0.5)", Bgs[WINDOW_SIZE].norm());
        last_failure_reason = reasonBuf;
        ROS_WARN("big IMU gyr bias estimation %.3f, rebooting", Bgs[WINDOW_SIZE].norm());
        return true;
    }
    if (Vs[WINDOW_SIZE].norm() > 8.0)
    {
        std::snprintf(reasonBuf, sizeof(reasonBuf), "runaway velocity |v|=%.2f m/s", Vs[WINDOW_SIZE].norm());
        last_failure_reason = reasonBuf;
        ROS_WARN("runaway velocity |v|=%.2f m/s, rebooting", Vs[WINDOW_SIZE].norm());
        return true;
    }
    Vector3d tmp_P = Ps[WINDOW_SIZE];
    if ((tmp_P - last_P).norm() > 2.0)
    {
        std::snprintf(reasonBuf, sizeof(reasonBuf), "big position jump %.3f m", (tmp_P - last_P).norm());
        last_failure_reason = reasonBuf;
        ROS_WARN("big position jump %.3f m, rebooting", (tmp_P - last_P).norm());
        return true;
    }
    return false;
}

ZuptConfig Estimator::setZuptConfig(const ZuptConfig &cfg)
{
    std::lock_guard<std::recursive_mutex> processLock(mProcess);
    const bool switched_to_auto = cfg.auto_adjust && !zupt_cfg_.auto_adjust;
    zupt_cfg_ = cfg;
    if (switched_to_auto)
    {
        zupt_auto_adapter_.reset();
    }
    last_effective_zupt_cfg_ = zupt_auto_adapter_.activeConfig(zupt_cfg_);
    if (!zupt_cfg_.enabled)
    {
        zupt_lock_anchor_ = ZuptLockAnchor{};
        zupt_anchor_cooldown_until_ts_ = 0.0;
        last_zupt_count_ = 0;
        last_zupt_newest_ = false;
        last_zupt_weight_ = 0.0;
    }
    return last_effective_zupt_cfg_;
}

void Estimator::recordRecentVisualFrame()
{
    if (!USE_IMU || frame_count < 1 || !pre_integrations[frame_count])
        return;
    const double ts = Headers[frame_count];
    if (!std::isfinite(ts))
        return;
    if (!recent_vis_frames_.empty())
    {
        const double prev_ts = recent_vis_frames_.back().ts;
        if (ts <= prev_ts + 1e-4)
            return;
        if (ts - prev_ts > 0.5)
        {
            recent_vis_frames_.clear();
            zupt_lock_anchor_ = ZuptLockAnchor{};
            zupt_anchor_cooldown_until_ts_ = 0.0;
        }
    }

    RecentVisualFrame vf;
    vf.ts = ts;
    if (recent_vis_frames_.empty())
    {
        vf.q_cum = Eigen::Quaterniond::Identity();
    }
    else
    {
        Eigen::Quaterniond dq = pre_integrations[frame_count]->delta_q;
        if (!dq.coeffs().allFinite())
            dq = Eigen::Quaterniond::Identity();
        vf.q_cum = recent_vis_frames_.back().q_cum * dq;
        vf.q_cum.normalize();
    }

    const bool poses_ok = (solver_flag == NON_LINEAR) &&
        Rs[frame_count].allFinite() && Ps[frame_count].allFinite() &&
        ric[0].allFinite() && tic[0].allFinite();
    std::vector<double> valid_depths;
    valid_depths.reserve(f_manager.feature.size());
    vf.feats.reserve(f_manager.feature.size());
    for (const auto &it_per_id : f_manager.feature)
    {
        const int sf = it_per_id.start_frame;
        const int ef = sf + static_cast<int>(it_per_id.feature_per_frame.size()) - 1;
        if (sf <= frame_count && ef >= frame_count)
        {
            double depth_m = -1.0;
            if (poses_ok && it_per_id.solve_flag == 1 &&
                std::isfinite(it_per_id.estimated_depth) &&
                it_per_id.estimated_depth >= 0.08 && it_per_id.estimated_depth <= 2.5 &&
                sf >= 0 && sf <= WINDOW_SIZE &&
                Rs[sf].allFinite() && Ps[sf].allFinite())
            {
                const Eigen::Vector3d p_c0 = it_per_id.estimated_depth * it_per_id.feature_per_frame[0].point;
                const Eigen::Vector3d p_w = Rs[sf] * (ric[0] * p_c0 + tic[0]) + Ps[sf];
                const Eigen::Vector3d p_cur = ric[0].transpose() * (Rs[frame_count].transpose() * (p_w - Ps[frame_count]) - tic[0]);
                if (p_cur.allFinite() && p_cur.z() >= 0.08 && p_cur.z() <= 2.5)
                {
                    depth_m = p_cur.z();
                    valid_depths.push_back(depth_m);
                }
            }
            vf.feats.push_back(VisualFeat{
                it_per_id.feature_id,
                it_per_id.feature_per_frame[frame_count - sf].point,
                depth_m,
            });
        }
    }
    if (valid_depths.size() >= 5)
    {
        const size_t mid = valid_depths.size() / 2;
        std::nth_element(valid_depths.begin(), valid_depths.begin() + mid, valid_depths.end());
        vf.scene_depth_m = zuptClamp(valid_depths[mid], 0.10, 1.50);
    }
    else if (!recent_vis_frames_.empty())
    {
        vf.scene_depth_m = recent_vis_frames_.back().scene_depth_m;
    }
    std::sort(vf.feats.begin(), vf.feats.end(),
              [](const VisualFeat &a, const VisualFeat &b) { return a.id < b.id; });

    recent_vis_frames_.push_back(std::move(vf));
    while (recent_vis_frames_.size() > 14)
        recent_vis_frames_.pop_front();
}

bool Estimator::computeIntervalMotionSample(int i, int j, ZuptMotionSample &out) const
{
    out = ZuptMotionSample{};
    if (!USE_IMU || i < 0 || j != i + 1 || j > frame_count)
        return false;
    if (!pre_integrations[j])
        return false;

    out.imu_valid = computeImuMotionMetrics(
        linear_acceleration_buf[j], angular_velocity_buf[j], Bgs[j], g.norm(), Bas[j],
        out.mean_gyro_radps, out.peak_gyro_radps, out.acc_std_mps2, out.grav_err_mps2);
    if (!out.imu_valid)
        return false;

    const double dt_ij = pre_integrations[j]->sum_dt;
    const Matrix3d R_Ii_Ij = (dt_ij <= 2.0)
        ? pre_integrations[j]->delta_q.toRotationMatrix()
        : (Rs[i].transpose() * Rs[j]);
    const Matrix3d R_cj_ci = ric[0].transpose() * R_Ii_Ij.transpose() * ric[0];

    const bool poses_ok = (solver_flag == NON_LINEAR) &&
        Rs[j].allFinite() && Ps[j].allFinite() &&
        ric[0].allFinite() && tic[0].allFinite();
    std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> ray_pairs;
    std::vector<double> inst_depths;
    std::vector<double> inst_valid_depths;
    ray_pairs.reserve(f_manager.feature.size());
    inst_depths.reserve(f_manager.feature.size());
    inst_valid_depths.reserve(f_manager.feature.size());
    for (const auto &it_per_id : f_manager.feature)
    {
        const int sf = it_per_id.start_frame;
        const int ef = sf + static_cast<int>(it_per_id.feature_per_frame.size()) - 1;
        if (sf > i || ef < j)
            continue;
        ray_pairs.emplace_back(
            it_per_id.feature_per_frame[i - sf].point,
            it_per_id.feature_per_frame[j - sf].point);
        double depth_m = -1.0;
        if (poses_ok && it_per_id.solve_flag == 1 &&
            std::isfinite(it_per_id.estimated_depth) &&
            it_per_id.estimated_depth >= 0.08 && it_per_id.estimated_depth <= 2.5 &&
            sf >= 0 && sf <= WINDOW_SIZE &&
            Rs[sf].allFinite() && Ps[sf].allFinite())
        {
            const Eigen::Vector3d p_c0 = it_per_id.estimated_depth * it_per_id.feature_per_frame[0].point;
            const Eigen::Vector3d p_w = Rs[sf] * (ric[0] * p_c0 + tic[0]) + Ps[sf];
            const Eigen::Vector3d p_j = ric[0].transpose() * (Rs[j].transpose() * (p_w - Ps[j]) - tic[0]);
            if (p_j.allFinite() && p_j.z() >= 0.08 && p_j.z() <= 2.5)
            {
                depth_m = p_j.z();
                inst_valid_depths.push_back(depth_m);
            }
        }
        inst_depths.push_back(depth_m);
    }
    double inst_fb_depth = recent_vis_frames_.empty() ? 0.30 : recent_vis_frames_.back().scene_depth_m;
    if (inst_valid_depths.size() >= 5)
    {
        const size_t mid = inst_valid_depths.size() / 2;
        std::nth_element(inst_valid_depths.begin(), inst_valid_depths.begin() + mid, inst_valid_depths.end());
        inst_fb_depth = zuptClamp(inst_valid_depths[mid], 0.10, 1.50);
    }

    VisualFlowRates inst_rates;
    const bool inst_ok = computeVisualFlowMetrics(
        ray_pairs, R_cj_ci, FOCAL_LENGTH, dt_ij, inst_rates, &inst_depths, inst_fb_depth);
    out.interval_dt_s = dt_ij;
    out.interval_coh_px = inst_ok ? inst_rates.coh_px : 0.0;
    out.is_newest_interval = (j == frame_count);

    // On the newest 1-frame interval (dt ~ 33 ms), per-feature SuperPoint/LightGlue jitter (~0.4 px)
    // rivals a 1 cm/s very-slow creep (~0.48 px/frame). Evaluating depth-normalized coherent flow rate
    // over our ~0.16 s rolling visual history boosts SNR ~10x, adapts automatically to distance,
    // and checks cumulative drift against the lock-entry anchor to catch arbitrarily slow creep.
    bool used_window = false;
    if (j == frame_count && recent_vis_frames_.size() >= 2 &&
        std::fabs(recent_vis_frames_.back().ts - Headers[frame_count]) < 1e-3)
    {
        const auto &cur = recent_vis_frames_.back();
        const RecentVisualFrame *ref = nullptr;
        for (int idx = static_cast<int>(recent_vis_frames_.size()) - 2; idx >= 0; --idx)
        {
            const double dt_w = cur.ts - recent_vis_frames_[idx].ts;
            if (dt_w >= 0.13 && dt_w <= 0.35)
            {
                ref = &recent_vis_frames_[idx];
                break;
            }
            if (dt_w >= 0.06 && dt_w <= 0.35)
            {
                ref = &recent_vis_frames_[idx];
            }
        }
        if (ref)
        {
            const double dt_w = cur.ts - ref->ts;
            const Eigen::Matrix3d R_old_cur = (ref->q_cum.conjugate() * cur.q_cum).toRotationMatrix();
            const Eigen::Matrix3d R_c_cur_old = ric[0].transpose() * R_old_cur.transpose() * ric[0];
            std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> win_pairs;
            std::vector<double> win_depths;
            const size_t cap = std::min(ref->feats.size(), cur.feats.size());
            win_pairs.reserve(cap);
            win_depths.reserve(cap);
            size_t a = 0, b = 0;
            while (a < ref->feats.size() && b < cur.feats.size())
            {
                if (ref->feats[a].id == cur.feats[b].id)
                {
                    win_pairs.emplace_back(ref->feats[a].ray, cur.feats[b].ray);
                    win_depths.push_back(cur.feats[b].depth_m > 0.0 ? cur.feats[b].depth_m : ref->feats[a].depth_m);
                    ++a;
                    ++b;
                }
                else if (ref->feats[a].id < cur.feats[b].id)
                {
                    ++a;
                }
                else
                {
                    ++b;
                }
            }
            VisualFlowRates win_rates;
            if (computeVisualFlowMetrics(win_pairs, R_c_cur_old, FOCAL_LENGTH, dt_w, win_rates, &win_depths, cur.scene_depth_m))
            {
                const bool fast_jump = inst_ok && (inst_rates.raw_coh_px > 1.5 || inst_rates.coh_px > 1.5);
                out.flow_coh_rate_pxps = fast_jump
                    ? std::max(win_rates.coh_rate_pxps, inst_rates.coh_rate_pxps)
                    : win_rates.coh_rate_pxps;
                out.flow_med_rate_pxps = win_rates.med_rate_pxps;
                out.flow_p75_rate_pxps = win_rates.p75_rate_pxps;
                out.scene_depth_m = win_rates.scene_depth_m;
                out.vis_speed_mps = out.flow_coh_rate_pxps * (0.30 / FOCAL_LENGTH);
                out.flow_count = win_rates.count;
                out.valid = true;
                used_window = true;
            }
        }

        // #3 Lock-anchor cumulative visual displacement check against lock-entry snapshot.
        if (zupt_lock_anchor_.active && cur.ts >= zupt_lock_anchor_.frame.ts)
        {
            const auto &anc = zupt_lock_anchor_.frame;
            const Eigen::Matrix3d R_anc_cur = (anc.q_cum.conjugate() * cur.q_cum).toRotationMatrix();
            const Eigen::Matrix3d R_c_cur_anc = ric[0].transpose() * R_anc_cur.transpose() * ric[0];
            std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> anc_pairs;
            std::vector<double> anc_depths;
            const size_t cap = std::min(anc.feats.size(), cur.feats.size());
            anc_pairs.reserve(cap);
            anc_depths.reserve(cap);
            size_t a = 0, b = 0;
            while (a < anc.feats.size() && b < cur.feats.size())
            {
                if (anc.feats[a].id == cur.feats[b].id)
                {
                    anc_pairs.emplace_back(anc.feats[a].ray, cur.feats[b].ray);
                    anc_depths.push_back(cur.feats[b].depth_m > 0.0 ? cur.feats[b].depth_m : anc.feats[a].depth_m);
                    ++a;
                    ++b;
                }
                else if (anc.feats[a].id < cur.feats[b].id)
                {
                    ++a;
                }
                else
                {
                    ++b;
                }
            }
            VisualFlowRates anc_rates;
            if (computeVisualFlowMetrics(anc_pairs, R_c_cur_anc, FOCAL_LENGTH, 1.0, anc_rates, &anc_depths, cur.scene_depth_m))
            {
                out.anchor_active = true;
                out.anchor_disp_px = anc_rates.coh_px;
            }
        }
    }

    if (!used_window)
    {
        if (!inst_ok)
        {
            out.flow_count = inst_rates.count;
            return false;
        }
        out.flow_coh_rate_pxps = inst_rates.coh_rate_pxps;
        out.flow_med_rate_pxps = inst_rates.med_rate_pxps;
        out.flow_p75_rate_pxps = inst_rates.p75_rate_pxps;
        out.scene_depth_m = inst_rates.scene_depth_m;
        out.vis_speed_mps = inst_rates.vis_speed_mps;
        out.flow_count = inst_rates.count;
        out.valid = true;
    }
    return true;
}

ZuptEvalResult Estimator::evaluateIntervalZupt(int i, int j) const
{
    const ZuptConfig eff_cfg = zupt_auto_adapter_.activeConfig(zupt_cfg_);
    if (!eff_cfg.enabled)
        return ZuptEvalResult{};
    ZuptMotionSample m;
    if (!computeIntervalMotionSample(i, j, m) || !m.valid)
        return ZuptEvalResult{};
    return evaluateZuptSoft(m, eff_cfg);
}

bool Estimator::isIntervalStationary(int i, int j) const
{
    return evaluateIntervalZupt(i, j).active;
}

/// @brief 优化状态量
void Estimator::optimization()
{
    TicToc t_whole, t_prepare;
    // Keep IMU pre-integration linearization accurate as ba/bg converge under ZUPT or motion.
    if (USE_IMU && solver_flag == NON_LINEAR)
    {
        for (int i = 0; i < frame_count; i++)
        {
            const int j = i + 1;
            if (!pre_integrations[j] || pre_integrations[j]->sum_dt >= 10.0 || dt_buf[j].size() > 1500)
                continue;
            if ((Bas[i] - pre_integrations[j]->linearized_ba).norm() > 0.04 ||
                (Bgs[i] - pre_integrations[j]->linearized_bg).norm() > 0.01)
            {
                pre_integrations[j]->repropagate(Bas[i], Bgs[i]);
            }
        }
        recordRecentVisualFrame();
    }
    vector2double();

    const bool use_fast_lm = use_fast_lm_solver_;
    const bool est_ex = ((ESTIMATE_EXTRINSIC && frame_count == WINDOW_SIZE && Vs[0].norm() > 0.2) || openExEstimation);
    if (est_ex)
    {
        openExEstimation = 1;
    }
    double td_speed_mps = Vs[0].allFinite() ? Vs[0].norm() : 0.0;
    if (frame_count > 0 && frame_count <= WINDOW_SIZE && Vs[frame_count].allFinite())
    {
        td_speed_mps = std::max(td_speed_mps, Vs[frame_count].norm());
    }
    double td_omega_radps = 0.0;
    if (USE_IMU && frame_count > 0 && frame_count <= WINDOW_SIZE)
    {
        const int k_beg = std::max(1, frame_count - 2);
        double w_sum = 0.0;
        int w_cnt = 0;
        for (int k = k_beg; k <= frame_count; ++k)
        {
            const Vector3d &bg_k = Bgs[k];
            for (const auto &gyr : angular_velocity_buf[k])
            {
                const Vector3d w = gyr - bg_k;
                if (w.allFinite())
                {
                    w_sum += w.norm();
                    ++w_cnt;
                }
            }
        }
        if (w_cnt > 0) td_omega_radps = w_sum / static_cast<double>(w_cnt);
    }
    // Relax ESTIMATE_TD threshold from 0.20 -> 0.08 m/s (or omega >= 0.15 rad/s) so slow handheld scans converge td.
    const bool est_td = (ESTIMATE_TD && (td_speed_mps >= 0.08 || td_omega_radps >= 0.15));

    // Fast incremental local BA on discarded MARGIN_SECOND_NEW non-keyframes (~85-90% of 60 Hz
    // frames): hold settled older keyframe poses/biases [0 .. WINDOW_SIZE-3], extrinsics, and td
    // constant while jointly solving the active tail [WINDOW_SIZE-2 .. WINDOW_SIZE] (anchor KF +
    // second-new + newest frame) and 100% of active tracked landmark inverse depths against all
    // 15 frames of fixed keyframe anchors. Every MARGIN_OLD keyframe (plus at least 1 in 9
    // stationary holds) still runs the full unconstrained 15-frame global sliding-window BA.
    const bool fast_non_kf =
        use_fast_lm &&
        solver_flag == NON_LINEAR &&
        frame_count == WINDOW_SIZE &&
        WINDOW_SIZE >= 5 &&
        marginalization_flag == MARGIN_SECOND_NEW &&
        nonlinear_kf_opt_count_ >= 4 &&
        consec_non_kf_opts_ < 8;
    if (solver_flag == NON_LINEAR && frame_count == WINDOW_SIZE)
    {
        if (marginalization_flag == MARGIN_OLD)
        {
            ++nonlinear_kf_opt_count_;
            consec_non_kf_opts_ = 0;
        }
        else if (fast_non_kf)
        {
            ++consec_non_kf_opts_;
        }
        else
        {
            consec_non_kf_opts_ = 0;
        }
    }
    const int freeze_before = fast_non_kf ? (WINDOW_SIZE - 2) : 0;
    const bool eff_est_ex = fast_non_kf ? false : est_ex;
    const bool eff_est_td = fast_non_kf ? false : est_td;

    struct ProblemDtorTimer {
        double *out_ms = nullptr;
        TicToc t;
        bool armed = false;
        void arm(double *dst) { out_ms = dst; t.tic(); armed = true; }
        ~ProblemDtorTimer() { if (armed && out_ms) *out_ms = t.toc(); }
    } prob_dtor_timer;
    std::unique_ptr<ceres::Problem> ceres_problem;
    ceres::LossFunction *loss_function = nullptr;
    auto getVisualLoss = [&]() -> ceres::LossFunction * {
        if (!loss_function) loss_function = new ceres::HuberLoss(1.0);
        return loss_function;
    };

    if (use_fast_lm)
    {
        fast_lm_solver_.reset(frame_count + 1, NUM_OF_CAM, USE_IMU != 0,
                              eff_est_ex, eff_est_td, freeze_before);
        fast_lm_solver_.setInitialState(para_Pose, para_SpeedBias, para_Ex_Pose, para_Td[0][0]);
        fast_lm_solver_.setVisualSqrtInfo(
            ProjectionTwoFrameTwoCamFactor::sqrt_info,
            ProjectionOneFrameTwoCamFactor::sqrt_info,
            1.0);
        if (last_marginalization_info && last_marginalization_info->valid)
        {
            fast_lm_solver_.setMarginalizationPrior(
                last_marginalization_info, last_marginalization_parameter_blocks,
                para_Pose, para_SpeedBias, para_Ex_Pose, para_Td);
        }
    }
    else
    {
        if (!ceres_context_)
        {
            ceres_context_.reset(ceres::Context::Create());
        }
        ceres::Problem::Options problem_options;
        problem_options.context = ceres_context_.get();
        ceres_problem.reset(new ceres::Problem(problem_options));
        for (int i = 0; i < frame_count + 1; i++)
        {
            ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
            ceres_problem->AddParameterBlock(para_Pose[i], SIZE_POSE, local_parameterization);
            if (USE_IMU)
                ceres_problem->AddParameterBlock(para_SpeedBias[i], SIZE_SPEEDBIAS);
        }
        if (!USE_IMU)
            ceres_problem->SetParameterBlockConstant(para_Pose[0]);

        for (int i = 0; i < NUM_OF_CAM; i++)
        {
            ceres::LocalParameterization *local_parameterization = new PoseLocalParameterization();
            ceres_problem->AddParameterBlock(para_Ex_Pose[i], SIZE_POSE, local_parameterization);
            if (!est_ex)
                ceres_problem->SetParameterBlockConstant(para_Ex_Pose[i]);
        }
        ceres_problem->AddParameterBlock(para_Td[0], 1);
        if (!est_td)
            ceres_problem->SetParameterBlockConstant(para_Td[0]);

        if (last_marginalization_info && last_marginalization_info->valid)
        {
            MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
            ceres_problem->AddResidualBlock(marginalization_factor, NULL,
                                            last_marginalization_parameter_blocks);
        }
    }
    int zupt_cnt = 0;
    ZuptMotionSample newest_sample;
    ZuptEvalResult newest_eval;
    ZuptConfig eff_zupt_cfg = zupt_auto_adapter_.activeConfig(zupt_cfg_);
    if (USE_IMU && frame_count >= 1)
    {
        computeIntervalMotionSample(frame_count - 1, frame_count, newest_sample);
        if (solver_flag == NON_LINEAR && zupt_cfg_.enabled && zupt_cfg_.auto_adjust && newest_sample.valid)
        {
            zupt_auto_adapter_.observe(newest_sample);
            eff_zupt_cfg = zupt_auto_adapter_.activeConfig(zupt_cfg_);
        }
        const double cur_ts = Headers[frame_count];
        if (solver_flag == NON_LINEAR && eff_zupt_cfg.enabled && newest_sample.valid)
        {
            if (cur_ts < zupt_anchor_cooldown_until_ts_)
            {
                newest_sample.anchor_broken = true;
            }
            else if (zupt_lock_anchor_.active && newest_sample.anchor_active &&
                     newest_sample.anchor_disp_px >= eff_zupt_cfg.maxAnchorDispPx())
            {
                // Cumulative drift from lock-entry anchor caught a glacial creep -> break cleanly.
                zupt_lock_anchor_.active = false;
                zupt_anchor_cooldown_until_ts_ = cur_ts + 0.60;
                newest_sample.anchor_broken = true;
            }
            newest_eval = evaluateZuptSoft(newest_sample, eff_zupt_cfg);

            // Update lock-anchor snapshot state machine for subsequent frames.
            if (newest_sample.anchor_broken || !newest_eval.active)
            {
                zupt_lock_anchor_.active = false;
            }
            else if (!zupt_lock_anchor_.active && newest_eval.weight >= 0.35 && !recent_vis_frames_.empty())
            {
                zupt_lock_anchor_.frame = recent_vis_frames_.back();
                zupt_lock_anchor_.active = true;
            }
            else if (zupt_lock_anchor_.active && !recent_vis_frames_.empty() &&
                     (cur_ts - zupt_lock_anchor_.frame.ts) >= 2.5)
            {
                if (newest_sample.anchor_active &&
                    newest_sample.anchor_disp_px < 0.60 * eff_zupt_cfg.maxAnchorDispPx() &&
                    newest_sample.flow_coh_rate_pxps < 0.40 * eff_zupt_cfg.max_flow_coh_rate_pxps)
                {
                    // Genuine multi-second stationary hold: re-anchor to keep track overlap high.
                    zupt_lock_anchor_.frame = recent_vis_frames_.back();
                }
                else if (!newest_sample.anchor_active)
                {
                    zupt_lock_anchor_.active = false;
                }
            }
        }
        else
        {
            zupt_lock_anchor_.active = false;
        }
    }
    last_effective_zupt_cfg_ = eff_zupt_cfg;
    ZuptEvalResult cached_ev01;
    bool has_cached_ev01 = false;
    auto isUsableImuPreint = [](const IntegrationBase *pi) -> bool {
        return pi != nullptr && pi->sum_dt < 10.0 && pi->sum_dt >= 1e-4 && pi->dt_buf.size() >= 2;
    };
    if (USE_IMU)
    {
        // Soft accel & gyro bias priors on oldest slot para_SpeedBias[0] (NEVER marginalized so
        // they never double-count): lifts the stationary (gravity-tilt, ba) nullspace and prevents
        // short-baseline stereo / init tremor from pulling bg to 0.15-0.25 rad/s while still
        // letting real MEMS thermal drift settle freely (P0-01).
        const Eigen::Vector3d ba_anchor = has_bias_prior_ ? prior_ba_ : Eigen::Vector3d::Zero();
        const Eigen::Vector3d bg_anchor = has_bias_prior_ ? prior_bg_ : Eigen::Vector3d::Zero();
        const double sigma_ba = has_bias_prior_
            ? ((solver_flag == INITIAL) ? 0.15 : 0.25)
            : 0.35;
        const double sigma_bg = has_bias_prior_
            ? ((solver_flag == INITIAL) ? 0.008 : 0.015)
            : 0.040;
        if (use_fast_lm)
        {
            if (freeze_before == 0)
            {
                fast_lm_solver_.setAccelBiasPrior(ba_anchor, sigma_ba);
                fast_lm_solver_.setGyroBiasPrior(bg_anchor, sigma_bg);
            }
        }
        else
        {
            ceres_problem->AddResidualBlock(new AccelBiasPriorFactor(ba_anchor, sigma_ba), NULL, para_SpeedBias[0]);
            ceres_problem->AddResidualBlock(new GyroBiasPriorFactor(bg_anchor, sigma_bg), NULL, para_SpeedBias[0]);
        }

        ceres::LossFunction *zupt_loss = nullptr;
        bool any_zupt = false;
        double zupt_vel_sigma[WINDOW_SIZE + 1];
        for (int k = 0; k <= WINDOW_SIZE; ++k) zupt_vel_sigma[k] = 0.0;
        for (int i = 0; i < frame_count; i++)
        {
            int j = i + 1;
            if (fast_non_kf && j < freeze_before)
                continue;
            if (!isUsableImuPreint(pre_integrations[j]))
            {
                // Long stationary hold (>=10 s under MARGIN_SECOND_NEW) or degenerate <2-sample
                // interval: tie (ba, bg) smoothly without invoking a singular IMUFactor (P0-03).
                if (use_fast_lm)
                    fast_lm_solver_.addBiasContinuityFactor(i, j, 0.05, 0.005);
                else
                {
                    BiasContinuityFactor *bc = new BiasContinuityFactor(0.05, 0.005);
                    ceres_problem->AddResidualBlock(bc, NULL, para_SpeedBias[i], para_SpeedBias[j]);
                }
            }
            else
            {
                if (use_fast_lm)
                    fast_lm_solver_.addImuFactor(i, j, pre_integrations[j]);
                else
                {
                    IMUFactor *imu_factor = new IMUFactor(pre_integrations[j]);
                    ceres_problem->AddResidualBlock(imu_factor, NULL, para_Pose[i], para_SpeedBias[i], para_Pose[j], para_SpeedBias[j]);
                }
            }

            // Tightly-coupled Continuous Soft-ZUPT: smoothly grades velocity & pose stiffness with
            // live stationarity confidence (distance-invariant metric flow + lock-anchor check).
            if (solver_flag == NON_LINEAR && eff_zupt_cfg.enabled)
            {
                const ZuptEvalResult ev = (j == frame_count) ? newest_eval : evaluateIntervalZupt(i, j);
                if (i == 0 && j == 1)
                {
                    cached_ev01 = ev;
                    has_cached_ev01 = true;
                }
                if (ev.active && ev.sigma_vel_eff > 0.0)
                {
                    any_zupt = true;
                    if (!use_fast_lm && !zupt_loss) zupt_loss = new ceres::HuberLoss(1.5);
                    if (zupt_vel_sigma[i] <= 0.0 || ev.sigma_vel_eff < zupt_vel_sigma[i])
                        zupt_vel_sigma[i] = ev.sigma_vel_eff;
                    if (zupt_vel_sigma[j] <= 0.0 || ev.sigma_vel_eff < zupt_vel_sigma[j])
                        zupt_vel_sigma[j] = ev.sigma_vel_eff;
                    if (ev.sigma_pos_eff > 0.0)
                    {
                        if (use_fast_lm)
                            fast_lm_solver_.addZuptPoseDispFactor(i, j, ev.sigma_pos_eff, 1.5);
                        else
                            ceres_problem->AddResidualBlock(new ZuptPoseDispFactor(ev.sigma_pos_eff), zupt_loss, para_Pose[i], para_Pose[j]);
                    }
                    ++zupt_cnt;
                }
            }
        }
        if (any_zupt)
        {
            for (int k = 0; k <= frame_count; ++k)
            {
                if (zupt_vel_sigma[k] > 0.0)
                {
                    if (use_fast_lm)
                        fast_lm_solver_.addZuptVelocityFactor(k, zupt_vel_sigma[k], 1.5);
                    else
                        ceres_problem->AddResidualBlock(new ZuptVelocityFactor(zupt_vel_sigma[k]), zupt_loss, para_SpeedBias[k]);
                }
            }
        }
    }
    last_motion_sample_ = newest_sample;
    last_zupt_count_ = zupt_cnt;
    last_zupt_weight_ = newest_eval.weight;
    last_zupt_newest_ = newest_eval.seg_freeze;

    const Eigen::Matrix2d R_c1_c0_2d = STEREO ? rotation2dFrom3d(ric[1].transpose() * ric[0]) : Eigen::Matrix2d::Identity();
    int f_m_cnt = 0;
    int vis_mono_cnt = 0;
    int vis_st2_cnt = 0;
    int vis_st1_cnt = 0;
    int feature_index = -1;
    std::vector<int> para_to_solver_feat(NUM_OF_F, -1);
    for (auto &it_per_id : f_manager.feature)
    {
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!it_per_id.isUsableForOpt())
            continue;

        ++feature_index;
        if (feature_index >= NUM_OF_F)
            break;

        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        const int end_frame = imu_i + static_cast<int>(it_per_id.feature_per_frame.size()) - 1;
        if (fast_non_kf && end_frame < freeze_before)
            continue;
        const FeaturePerFrame &f0 = it_per_id.feature_per_frame[0];
        const Vector3d &pts_i = f0.point;

        int solver_feat_idx = feature_index;
        if (use_fast_lm)
        {
            solver_feat_idx = fast_lm_solver_.beginFeature(
                imu_i, pts_i, f0.velocity, f0.cur_td,
                para_Feature[feature_index][0], feature_index);
            para_to_solver_feat[feature_index] = solver_feat_idx;
        }

        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            if (imu_i != imu_j)
            {
                const Vector3d &pts_j = it_per_frame.point;
                bool usedAniso = false;
                const Eigen::Matrix2d &sqrtInfoAniso = anisotropicSqrtInfoForPair(
                    it_per_id, it_per_frame, usedAniso);
                if (use_fast_lm)
                {
                    fast_lm_solver_.addMonoObs(
                        solver_feat_idx, imu_j, pts_j, it_per_frame.velocity,
                        it_per_frame.cur_td, sqrtInfoAniso);
                }
                else
                {
                    ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(
                        pts_i, pts_j, f0.velocity, it_per_frame.velocity,
                        f0.cur_td, it_per_frame.cur_td,
                        usedAniso ? &sqrtInfoAniso : nullptr);
                    ceres_problem->AddResidualBlock(f_td, getVisualLoss(), para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]);
                }
                ++vis_mono_cnt;
            }

            if (STEREO && it_per_frame.is_stereo)
            {
                const Vector3d &pts_j_right = it_per_frame.pointRight;
                if (imu_i != imu_j)
                {
                    bool usedStereoAniso = false;
                    const Eigen::Matrix2d &sqrtInfoSt2 = anisotropicStereoSqrtInfoForPair(
                        it_per_id, it_per_frame, R_c1_c0_2d, /*isSameFrame=*/false, usedStereoAniso);
                    if (use_fast_lm)
                    {
                        fast_lm_solver_.addStereo2Obs(
                            solver_feat_idx, imu_j, pts_j_right,
                            it_per_frame.velocityRight, it_per_frame.cur_td, sqrtInfoSt2);
                    }
                    else
                    {
                        ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(
                            pts_i, pts_j_right, f0.velocity, it_per_frame.velocityRight,
                            f0.cur_td, it_per_frame.cur_td,
                            usedStereoAniso ? &sqrtInfoSt2 : nullptr);
                        ceres_problem->AddResidualBlock(f, getVisualLoss(), para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                    }
                    ++vis_st2_cnt;
                }
                else
                {
                    bool usedStereoAniso = false;
                    const Eigen::Matrix2d &sqrtInfoSt1 = anisotropicStereoSqrtInfoForPair(
                        it_per_id, it_per_frame, R_c1_c0_2d, /*isSameFrame=*/true, usedStereoAniso);
                    if (use_fast_lm)
                    {
                        fast_lm_solver_.addStereo1Obs(solver_feat_idx, pts_j_right, sqrtInfoSt1);
                    }
                    else
                    {
                        ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(
                            pts_i, pts_j_right, f0.velocity, it_per_frame.velocityRight,
                            f0.cur_td, it_per_frame.cur_td,
                            usedStereoAniso ? &sqrtInfoSt1 : nullptr);
                        ceres_problem->AddResidualBlock(f, getVisualLoss(), para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]);
                    }
                    ++vis_st1_cnt;
                }
            }
            f_m_cnt++;
        }
    }

    // Tightly-coupled calibrated laser metric depth constraints inside Ceres.
    // Pins close-range monocular VIO scale directly to calibrated millimeter laser points
    // without touching marginalization or corrupting object silhouettes.
    int laser_factor_cnt = 0;
    {
        std::vector<std::shared_ptr<const LaserScanFrame>> window_laser(frame_count + 1);
        bool any_laser = false;
        {
            std::lock_guard<std::mutex> llk(mLaserBuf);
            if (!laser_scans_.empty())
            {
                for (int w = 0; w <= frame_count; ++w)
                {
                    const double hw = Headers[w];
                    double best_dt = 0.012;
                    std::shared_ptr<const LaserScanFrame> best_scan;
                    for (const auto &sc : laser_scans_)
                    {
                        const double dt = std::abs(sc->ts - hw);
                        if (dt < best_dt)
                        {
                            best_dt = dt;
                            best_scan = sc;
                        }
                    }
                    if (best_scan && best_scan->ray_depth.size() >= 3)
                    {
                        window_laser[w] = std::move(best_scan);
                        any_laser = true;
                    }
                }
            }
        }
        if (any_laser && laser_depth_enabled_.load(std::memory_order_acquire))
        {
            const double laser_sig_min = laser_sigma_min_m_.load(std::memory_order_acquire);
            const double laser_sig_rel = laser_sigma_rel_.load(std::memory_order_acquire);
            const double laser_host_rel = laser_host_rel_.load(std::memory_order_acquire);
            const double laser_cauchy = laser_cauchy_delta_.load(std::memory_order_acquire);
            const double ratio_min = (laser_sig_min <= 0.008) ? 0.72 : 0.68;
            const double ratio_max = (laser_sig_min <= 0.008) ? 1.38 : 1.48;

            // Single reusable scratch buffer across all feature x window checks (zero per-call allocs).
            std::vector<double> zs_scratch;
            zs_scratch.reserve(64);

            // Dedicated Cauchy loss (lazily allocated so Ceres frees it iff used) and cross-window
            // 3D landmark projection onto laser scans: because XFeat features within 14-22 px of
            // the live laser stripe are masked out on frame w, matching landmarks observed on OTHER
            // window frames into window_laser[w] locks metric scale with zero laser-pixel tracking!
            ceres::LossFunction *laser_loss = nullptr;
            constexpr int kMaxLaserFactors = 1024;

            // Prioritize features inside the active scan box ROI and observed in the newest window
            // frames first so object-surface scale anchors are never starved by older background tracks.
            const supervins::ObjectRoi2D roi_2d = supervins::getObjectRoi640();
            const float sx640 = (COL > 0) ? (640.0f / static_cast<float>(COL)) : 1.0f;
            const float sy480 = (ROW > 0) ? (480.0f / static_cast<float>(ROW)) : 1.0f;
            struct LaserFeatureCand {
                int f_idx;
                FeaturePerId *feat;
                int end_frame;
                int start_frame;
                bool in_roi_recent;
                bool in_roi_any;
            };
            std::vector<LaserFeatureCand> laser_cands;
            laser_cands.reserve(f_manager.feature.size());
            {
                int f_idx = -1;
                for (auto &it_per_id : f_manager.feature)
                {
                    it_per_id.used_num = it_per_id.feature_per_frame.size();
                    if (!it_per_id.isUsableForOpt())
                        continue;
                    ++f_idx;
                    if (f_idx >= NUM_OF_F)
                        break;
                    const int end_f = it_per_id.start_frame + static_cast<int>(it_per_id.feature_per_frame.size()) - 1;
                    bool in_roi = false;
                    if (roi_2d.active && !it_per_id.feature_per_frame.empty())
                    {
                        const Eigen::Vector2d &uv_last = it_per_id.feature_per_frame.back().uv;
                        if (uv_last.allFinite())
                        {
                            in_roi = roi_2d.contains(
                                static_cast<float>(uv_last.x()) * sx640,
                                static_cast<float>(uv_last.y()) * sy480);
                        }
                    }
                    const bool in_roi_recent = in_roi && (end_f >= frame_count - 2);
                    laser_cands.push_back(LaserFeatureCand{
                        f_idx, &it_per_id, end_f, it_per_id.start_frame, in_roi_recent, in_roi});
                }
            }
            std::sort(laser_cands.begin(), laser_cands.end(),
                      [](const LaserFeatureCand &a, const LaserFeatureCand &b) {
                          if (a.in_roi_recent != b.in_roi_recent) return a.in_roi_recent > b.in_roi_recent;
                          if (a.end_frame != b.end_frame) return a.end_frame > b.end_frame;
                          if (a.in_roi_any != b.in_roi_any) return a.in_roi_any > b.in_roi_any;
                          if (a.start_frame != b.start_frame) return a.start_frame > b.start_frame;
                          return a.f_idx < b.f_idx;
                      });

            for (const auto &cand : laser_cands)
            {
                if (laser_factor_cnt >= kMaxLaserFactors)
                    break;
                const int f_idx = cand.f_idx;
                const int solver_f_idx = use_fast_lm ? para_to_solver_feat[f_idx] : f_idx;
                if (solver_f_idx < 0)
                    continue;
                const FeaturePerId &it_per_id = *cand.feat;

                const double inv_dep = para_Feature[f_idx][0];
                if (!std::isfinite(inv_dep) || inv_dep <= 0.15 || inv_dep >= 25.0)
                    continue;
                const double z_est = 1.0 / inv_dep;
                const int imu_i = it_per_id.start_frame;
                if (imu_i < 0 || imu_i > frame_count)
                    continue;
                const Vector3d &pts_i = it_per_id.feature_per_frame[0].point;
                const Vector3d pts_w = Rs[imu_i] * (ric[0] * (pts_i * z_est) + tic[0]) + Ps[imu_i];

                // 1) Host-frame laser depth constraint (calibrated inverse-depth prior).
                if (window_laser[imu_i])
                {
                    double z_l = 0.0;
                    if (window_laser[imu_i]->matchDepth(pts_i, 0.020, 0.014, zs_scratch, z_l))
                    {
                        const double ratio = z_est / z_l;
                        if (ratio >= ratio_min && ratio <= ratio_max)
                        {
                            const double inv_l = 1.0 / z_l;
                            const double sigma_inv = std::max(laser_sig_min / z_l, laser_host_rel) * inv_l;
                            if (use_fast_lm)
                            {
                                fast_lm_solver_.addLaserHostFactor(solver_f_idx, inv_l, sigma_inv, laser_cauchy);
                            }
                            else
                            {
                                if (!laser_loss) laser_loss = new ceres::CauchyLoss(laser_cauchy);
                                auto *lf = new LaserHostInvDepthFactor(inv_l, sigma_inv);
                                ceres_problem->AddResidualBlock(lf, laser_loss, para_Feature[f_idx]);
                            }
                            ++laser_factor_cnt;
                        }
                    }
                }

                // 2) Cross-window laser depth constraint (newest frame first): project converged 3D
                //    landmark into ALL other window frames w (including frames where the laser swept
                //    directly across this landmark and masked its 2D XFeat observation).
                bool added_cross = false;
                for (int imu_j = frame_count; imu_j >= 0 && !added_cross && laser_factor_cnt < kMaxLaserFactors; --imu_j)
                {
                    if (imu_j == imu_i || !window_laser[imu_j])
                        continue;
                    const Vector3d pts_cj = ric[0].transpose() * (Rs[imu_j].transpose() * (pts_w - Ps[imu_j]) - tic[0]);
                    if (!pts_cj.allFinite() || pts_cj.z() <= 0.06 || pts_cj.z() > 2.5)
                        continue;
                    const Vector3d ray_j(pts_cj.x() / pts_cj.z(), pts_cj.y() / pts_cj.z(), 1.0);
                    double z_lj = 0.0;
                    if (!window_laser[imu_j]->matchDepth(ray_j, 0.020, 0.014, zs_scratch, z_lj))
                        continue;
                    const double ratio = pts_cj.z() / z_lj;
                    if (ratio < ratio_min || ratio > ratio_max)
                        continue;
                    const double sigma_z = std::max(laser_sig_min, laser_sig_rel * z_lj);
                    if (use_fast_lm)
                    {
                        const double rs_skew_s = (ROLLING_SHUTTER && USE_IMU) ? getEstimatorReadoutSec(this) : 0.0;
                        if (rs_skew_s > 1e-5 && rs_skew_s < 0.06)
                        {
                            // Rolling-shutter row-time warp dt = skew_s * (v_norm - 0.5) in target camera frame j.
                            double v_norm = std::clamp(0.5 + (FOCAL_LENGTH / std::max(1, ROW)) * ray_j.y(), 0.0, 1.0);
                            const int rel_j = imu_j - imu_i;
                            if (rel_j >= 0 && rel_j < static_cast<int>(it_per_id.feature_per_frame.size()) && ROW > 0)
                            {
                                const double uv_y = it_per_id.feature_per_frame[rel_j].uv.y();
                                if (std::isfinite(uv_y) && uv_y >= 0.0 && uv_y <= static_cast<double>(ROW))
                                {
                                    v_norm = uv_y / static_cast<double>(ROW);
                                }
                            }
                            const int buf_k = (imu_j > 0 && !angular_velocity_buf[imu_j].empty())
                                ? imu_j
                                : ((imu_j + 1 <= frame_count && !angular_velocity_buf[imu_j + 1].empty()) ? (imu_j + 1) : -1);
                            Vector3d omega_imu_j = Vector3d::Zero();
                            if (buf_k >= 0)
                            {
                                const Vector3d &bg_k = Bgs[imu_j];
                                int cnt_w = 0;
                                for (const auto &g_s : angular_velocity_buf[buf_k])
                                {
                                    const Vector3d w = g_s - bg_k;
                                    if (w.allFinite()) { omega_imu_j += w; ++cnt_w; }
                                }
                                if (cnt_w > 0) omega_imu_j /= static_cast<double>(cnt_w);
                            }
                            const Vector3d omega_cam_j = ric[0].transpose() * omega_imu_j;
                            const Vector3d vel_cam_j = ric[0].transpose() *
                                (Rs[imu_j].transpose() * Vs[imu_j] + omega_imu_j.cross(tic[0]));
                            fast_lm_solver_.addLaserCrossFactorRs(
                                solver_f_idx, imu_j, z_lj, sigma_z, laser_cauchy,
                                v_norm, rs_skew_s, omega_cam_j, vel_cam_j);
                        }
                        else
                        {
                            fast_lm_solver_.addLaserCrossFactor(solver_f_idx, imu_j, z_lj, sigma_z, laser_cauchy);
                        }
                    }
                    else
                    {
                        if (!laser_loss) laser_loss = new ceres::CauchyLoss(laser_cauchy);
                        auto *cf = new LaserCrossDepthFactor(pts_i, z_lj, sigma_z);
                        ceres_problem->AddResidualBlock(cf, laser_loss, para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[f_idx]);
                    }
                    added_cross = true;
                    ++laser_factor_cnt;
                }
            }
        }
    }
    last_laser_factors_ = laser_factor_cnt;

    // Phase 3B: Wire Pre-Scan BA locked world landmarks into FastSchurLmSolver::addSplatFactor
    // with conservative Huber scale (~3.0 px) and metric weight cap so the 60 Hz sliding window
    // stays tightly anchored against accumulated drift at negligible CPU cost (~0.01 ms).
    int splat_factor_cnt = 0;
    if (use_fast_lm && solver_flag == NON_LINEAR)
    {
        const auto world_anchors = fast_lm_solver_.worldLandmarkAnchors();
        if (!world_anchors.empty())
        {
            std::unordered_map<int, size_t> anchor_by_fid;
            anchor_by_fid.reserve(world_anchors.size() * 2 + 16);
            for (size_t ai = 0; ai < world_anchors.size(); ++ai)
            {
                if (world_anchors[ai].feature_id >= 0 && world_anchors[ai].p_w.allFinite())
                {
                    anchor_by_fid[world_anchors[ai].feature_id] = ai;
                }
            }
            const double focal_px = std::max(150.0, FOCAL_LENGTH);
            constexpr int kMaxSplatFactors = 256;
            for (const auto &it_per_id : f_manager.feature)
            {
                if (splat_factor_cnt >= kMaxSplatFactors) break;
                auto ait = anchor_by_fid.find(it_per_id.feature_id);
                if (ait == anchor_by_fid.end()) continue;
                const auto &anc = world_anchors[ait->second];
                const int host = it_per_id.start_frame;
                if (host < 0 || host > frame_count) continue;
                // Optional 3D consistency guard when local VIO already triangulated this track.
                if (it_per_id.estimated_depth > 0.08 && it_per_id.estimated_depth < 15.0)
                {
                    const Vector3d p_w_est = Rs[host] * (ric[0] * (it_per_id.feature_per_frame[0].point * it_per_id.estimated_depth) + tic[0]) + Ps[host];
                    if (p_w_est.allFinite() && (p_w_est - anc.p_w).norm() > 0.06)
                    {
                        continue;
                    }
                }
                const int n_obs = static_cast<int>(it_per_id.feature_per_frame.size());
                for (int k = 0; k < n_obs && splat_factor_cnt < kMaxSplatFactors; ++k)
                {
                    const int w = host + k;
                    if (w < freeze_before || w > frame_count) continue;
                    const auto &fk = it_per_id.feature_per_frame[k];
                    const Vector3d pc = ric[0].transpose() * (Rs[w].transpose() * (anc.p_w - Ps[w]) - tic[0]);
                    if (!pc.allFinite() || pc.z() <= 0.08 || pc.z() > 4.0) continue;
                    const Vector2d uv_norm = fk.point.head<2>();
                    const Vector2d err_norm(pc.x() / pc.z() - uv_norm.x(), pc.y() / pc.z() - uv_norm.y());
                    const double reproj_px = err_norm.norm() * focal_px;
                    if (!std::isfinite(reproj_px) || reproj_px > 36.0) continue;
                    const double sigma_m = std::clamp(anc.sigma_m, 0.0025, 0.015);
                    const double sig_px = std::clamp(
                        std::hypot(1.8, (sigma_m / std::max(0.20, pc.z())) * focal_px),
                        2.0, 6.0);
                    const Eigen::Matrix2d W_splat = (focal_px / sig_px) * Eigen::Matrix2d::Identity();
                    const double huber_px = std::clamp(anc.huber_px, 1.5, 4.0);
                    const double huber_delta = std::clamp(huber_px / sig_px, 1.0, 2.5);
                    fast_lm_solver_.addSplatFactor(w, anc.p_w, uv_norm, W_splat, huber_delta);
                    ++splat_factor_cnt;
                }
            }
        }
    }

    ROS_DEBUG("visual measurement count: %d laser depth factors: %d splat factors: %d",
              f_m_cnt, laser_factor_cnt, splat_factor_cnt);
    // printf("prepare for ceres: %f \n", t_prepare.toc());

    const double base_solver_time = (solver_time_override_sec_ > 0.0) ? solver_time_override_sec_ : SOLVER_TIME;
    int max_iters = NUM_ITERATIONS;
    double max_time_sec = base_solver_time;
    if (solver_flag == INITIAL)
    {
        max_iters = std::max(NUM_ITERATIONS, 15);
        max_time_sec = std::max(base_solver_time, 0.08);
    }

    last_ceres_diag_.build_ms = t_prepare.toc();
    if (use_fast_lm)
    {
        FastSchurLmSolver::Options lm_opt;
        // Adaptive thermal/load budget: initialization keeps full 15 iters / 80 ms, non-KFs cap at
        // 5 iters, and when the previous nonlinear solve exceeded 12 ms (e.g. heavy 140-feature window
        // or warm CPU clocks), cap live keyframe polish at 6 iters / 14 ms so 60 Hz stays locked.
        const bool thermal_trim = (solver_flag == NON_LINEAR && !fast_non_kf && last_ceres_ms_ > 12.0);
        lm_opt.max_iterations = fast_non_kf
            ? std::min(max_iters, 5)
            : (thermal_trim ? std::min(max_iters, 6) : max_iters);
        lm_opt.max_time_sec = fast_non_kf
            ? std::min(max_time_sec, 0.015)
            : (thermal_trim ? std::min(max_time_sec, 0.014) : max_time_sec);
        lm_opt.num_threads = ceres_num_threads_;
        TicToc t_solver;
        const FastSchurLmSolver::Summary sum = fast_lm_solver_.solve(lm_opt);
        fast_lm_solver_.writeBackState(para_Pose, para_SpeedBias, para_Ex_Pose, para_Td[0][0], para_Feature);
        last_ceres_ms_ = t_solver.toc();
        auto &d = last_ceres_diag_;
        d.ceres_ms = last_ceres_ms_;
        d.pre_ms = sum.pre_ms;
        d.res_ms = sum.res_ms;
        d.jac_ms = sum.jac_ms;
        d.lin_ms = sum.lin_ms;
        d.tr_other_ms = sum.tr_other_ms;
        d.post_ms = 0.0;
        d.feat_cnt = sum.e_blocks;
        d.mono_cnt = vis_mono_cnt;
        d.st2_cnt = vis_st2_cnt;
        d.st1_cnt = vis_st1_cnt;
        d.rblk = sum.num_residual_blocks;
        d.res_dim = sum.num_residuals;
        d.peff = sum.num_eff_params;
        d.e_blk = sum.e_blocks;
        d.f_blk = sum.f_blocks;
        d.marg_n = (last_marginalization_info && last_marginalization_info->valid) ? last_marginalization_info->n : 0;
        d.threads_used = sum.threads_used;
        d.ok_steps = sum.ok_steps;
        d.fail_steps = sum.fail_steps;
        d.lin_solves = sum.lin_solves;
        d.jac_evals = sum.jac_evals;
        d.res_evals = sum.res_evals;
        d.term_type = (sum.term == FastSchurLmSolver::TERM_CONVERGENCE)
            ? static_cast<int>(ceres::CONVERGENCE)
            : (sum.term == FastSchurLmSolver::TERM_NO_CONVERGENCE)
                ? static_cast<int>(ceres::NO_CONVERGENCE)
                : static_cast<int>(ceres::FAILURE);
        d.is_margin_old = (marginalization_flag == MARGIN_OLD);
        std::snprintf(d.schur_given, sizeof(d.schur_given), "1x1");
        std::snprintf(d.schur_used, sizeof(d.schur_used), "%s", fast_non_kf ? "fastLMl" : "fastLMm");
    }
    else
    {
        ceres::Solver::Options options;
        options.logging_type = ceres::SILENT;
        options.linear_solver_type = ceres::DENSE_SCHUR;
        options.num_threads = ceres_num_threads_;
        options.trust_region_strategy_type = ceres::DOGLEG;
        options.max_num_iterations = max_iters;
        options.max_solver_time_in_seconds = max_time_sec;
        TicToc t_solver;
        ceres::Solver::Summary summary;
        ceres::Solve(options, ceres_problem.get(), &summary);
        last_ceres_ms_ = t_solver.toc();
        {
            auto &d = last_ceres_diag_;
            d.ceres_ms = last_ceres_ms_;
            d.pre_ms = summary.preprocessor_time_in_seconds * 1e3;
            d.res_ms = summary.residual_evaluation_time_in_seconds * 1e3;
            d.jac_ms = summary.jacobian_evaluation_time_in_seconds * 1e3;
            d.lin_ms = summary.linear_solver_time_in_seconds * 1e3;
            const double tr_oth = summary.minimizer_time_in_seconds
                - summary.residual_evaluation_time_in_seconds
                - summary.jacobian_evaluation_time_in_seconds
                - summary.linear_solver_time_in_seconds;
            d.tr_other_ms = (tr_oth > 0.0) ? (tr_oth * 1e3) : 0.0;
            d.post_ms = summary.postprocessor_time_in_seconds * 1e3;
            d.feat_cnt = feature_index + 1;
            d.mono_cnt = vis_mono_cnt;
            d.st2_cnt = vis_st2_cnt;
            d.st1_cnt = vis_st1_cnt;
            d.rblk = summary.num_residual_blocks_reduced;
            d.res_dim = summary.num_residuals_reduced;
            d.peff = summary.num_effective_parameters_reduced;
            d.e_blk = summary.linear_solver_ordering_used.size() >= 1 ? summary.linear_solver_ordering_used[0] : -1;
            d.f_blk = summary.linear_solver_ordering_used.size() >= 2 ? summary.linear_solver_ordering_used[1] : -1;
            d.marg_n = (last_marginalization_info && last_marginalization_info->valid) ? last_marginalization_info->n : 0;
            d.threads_used = summary.num_threads_used;
            d.ok_steps = summary.num_successful_steps;
            d.fail_steps = summary.num_unsuccessful_steps;
            d.lin_solves = summary.num_linear_solves;
            d.jac_evals = summary.num_jacobian_evaluations;
            d.res_evals = summary.num_residual_evaluations;
            d.term_type = static_cast<int>(summary.termination_type);
            d.is_margin_old = (marginalization_flag == MARGIN_OLD);
            std::snprintf(d.schur_given, sizeof(d.schur_given), "%s", summary.schur_structure_given.c_str());
            std::snprintf(d.schur_used, sizeof(d.schur_used), "%s", summary.schur_structure_used.c_str());
        }
        ROS_DEBUG("Iterations : %d", static_cast<int>(summary.iterations.size()));
    }

    double2vector();
    // printf("frame_count: %d \n", frame_count);

    if (frame_count < WINDOW_SIZE)
    {
        last_marg_ms_ = 0.0;
        last_ceres_diag_.marg_ms = 0.0;
        prob_dtor_timer.arm(&last_ceres_diag_.dtor_ms);
        return;
    }

    TicToc t_whole_marginalization;
    if (marginalization_flag == MARGIN_OLD)
    {
        MarginalizationInfo *marginalization_info = new MarginalizationInfo();
        vector2double();

        vector<double *> parameter_blocks;
        if (use_fast_lm)
        {
            bool zupt_m_active = false;
            double zupt_m_sig_vel = 0.0;
            double zupt_m_sig_pos = 0.0;
            if (USE_IMU && solver_flag == NON_LINEAR && eff_zupt_cfg.enabled)
            {
                const ZuptEvalResult ev01 = has_cached_ev01 ? cached_ev01 : evaluateIntervalZupt(0, 1);
                if (ev01.active && ev01.sigma_vel_eff > 0.0)
                {
                    zupt_m_active = true;
                    zupt_m_sig_vel = ev01.sigma_vel_eff;
                    zupt_m_sig_pos = ev01.sigma_pos_eff;
                }
            }
            parameter_blocks = fast_lm_solver_.marginalizeOld(
                para_Pose, para_SpeedBias, para_Ex_Pose, para_Td, para_Feature,
                zupt_m_active, zupt_m_sig_vel, zupt_m_sig_pos, marginalization_info);
        }
        else
        {
            if (last_marginalization_info && last_marginalization_info->valid)
            {
                vector<int> drop_set;
                for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                {
                    if (last_marginalization_parameter_blocks[i] == para_Pose[0] ||
                        last_marginalization_parameter_blocks[i] == para_SpeedBias[0])
                        drop_set.push_back(i);
                }
                // construct new marginlization_factor
                MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                               last_marginalization_parameter_blocks,
                                                                               drop_set);
                marginalization_info->addResidualBlockInfo(residual_block_info);
            }

            ceres::HuberLoss zupt_marg_loss(1.5);
            ceres::HuberLoss visual_marg_loss(1.0);
            ceres::LossFunction *marg_vis_loss_ptr = loss_function ? loss_function : static_cast<ceres::LossFunction *>(&visual_marg_loss);
            if (USE_IMU)
            {
                if (isUsableImuPreint(pre_integrations[1]))
                {
                    IMUFactor *imu_factor = new IMUFactor(pre_integrations[1]);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(imu_factor, NULL,
                                                                                   vector<double *>{para_Pose[0], para_SpeedBias[0], para_Pose[1], para_SpeedBias[1]},
                                                                                   vector<int>{0, 1});
                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }
                else
                {
                    BiasContinuityFactor *bc_factor = new BiasContinuityFactor(0.05, 0.005);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(bc_factor, NULL,
                                                                                   vector<double *>{para_SpeedBias[0], para_SpeedBias[1]},
                                                                                   vector<int>{0});
                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }

                if (solver_flag == NON_LINEAR && eff_zupt_cfg.enabled)
                {
                    const ZuptEvalResult ev01 = has_cached_ev01 ? cached_ev01 : evaluateIntervalZupt(0, 1);
                    if (ev01.active && ev01.sigma_vel_eff > 0.0)
                    {
                        ZuptVelocityFactor *zv_factor = new ZuptVelocityFactor(ev01.sigma_vel_eff);
                        ResidualBlockInfo *zv_info = new ResidualBlockInfo(zv_factor, &zupt_marg_loss,
                                                                           vector<double *>{para_SpeedBias[0]},
                                                                           vector<int>{0});
                        marginalization_info->addResidualBlockInfo(zv_info);

                        if (ev01.sigma_pos_eff > 0.0)
                        {
                            ZuptPoseDispFactor *zp_factor = new ZuptPoseDispFactor(ev01.sigma_pos_eff);
                            ResidualBlockInfo *zp_info = new ResidualBlockInfo(zp_factor, &zupt_marg_loss,
                                                                               vector<double *>{para_Pose[0], para_Pose[1]},
                                                                               vector<int>{0});
                            marginalization_info->addResidualBlockInfo(zp_info);
                        }
                    }
                }
            }

            {
                int feature_index = -1;
                for (auto &it_per_id : f_manager.feature)
                {
                    it_per_id.used_num = it_per_id.feature_per_frame.size();
                    if (!it_per_id.isUsableForOpt())
                        continue;

                    ++feature_index;
                    if (feature_index >= NUM_OF_F)
                        break;

                    int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
                    if (imu_i != 0)
                        continue;

                    Vector3d pts_i = it_per_id.feature_per_frame[0].point;

                    for (auto &it_per_frame : it_per_id.feature_per_frame)
                    {
                        imu_j++;
                        if (imu_i != imu_j)
                        {
                            Vector3d pts_j = it_per_frame.point;
                            bool usedAniso = false;
                            const Eigen::Matrix2d &sqrtInfoAniso = anisotropicSqrtInfoForPair(
                                it_per_id, it_per_frame, usedAniso);
                            ProjectionTwoFrameOneCamFactor *f_td = new ProjectionTwoFrameOneCamFactor(
                                pts_i, pts_j, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocity,
                                it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td,
                                usedAniso ? &sqrtInfoAniso : nullptr);
                            ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f_td, marg_vis_loss_ptr,
                                                                                           vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Feature[feature_index], para_Td[0]},
                                                                                           vector<int>{0, 3});
                            marginalization_info->addResidualBlockInfo(residual_block_info);
                        }
                        if (STEREO && it_per_frame.is_stereo)
                        {
                            Vector3d pts_j_right = it_per_frame.pointRight;
                            if (imu_i != imu_j)
                            {
                                bool usedStereoAniso = false;
                                const Eigen::Matrix2d &sqrtInfoSt2 = anisotropicStereoSqrtInfoForPair(
                                    it_per_id, it_per_frame, R_c1_c0_2d, /*isSameFrame=*/false, usedStereoAniso);
                                ProjectionTwoFrameTwoCamFactor *f = new ProjectionTwoFrameTwoCamFactor(
                                    pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                    it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td,
                                    usedStereoAniso ? &sqrtInfoSt2 : nullptr);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, marg_vis_loss_ptr,
                                                                                               vector<double *>{para_Pose[imu_i], para_Pose[imu_j], para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{0, 4});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                            else
                            {
                                bool usedStereoAniso = false;
                                const Eigen::Matrix2d &sqrtInfoSt1 = anisotropicStereoSqrtInfoForPair(
                                    it_per_id, it_per_frame, R_c1_c0_2d, /*isSameFrame=*/true, usedStereoAniso);
                                ProjectionOneFrameTwoCamFactor *f = new ProjectionOneFrameTwoCamFactor(
                                    pts_i, pts_j_right, it_per_id.feature_per_frame[0].velocity, it_per_frame.velocityRight,
                                    it_per_id.feature_per_frame[0].cur_td, it_per_frame.cur_td,
                                    usedStereoAniso ? &sqrtInfoSt1 : nullptr);
                                ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(f, marg_vis_loss_ptr,
                                                                                               vector<double *>{para_Ex_Pose[0], para_Ex_Pose[1], para_Feature[feature_index], para_Td[0]},
                                                                                               vector<int>{2});
                                marginalization_info->addResidualBlockInfo(residual_block_info);
                            }
                        }
                    }
                }
            }

            TicToc t_pre_margin;
            marginalization_info->preMarginalize();
            ROS_DEBUG("pre marginalization %f ms", t_pre_margin.toc());

            TicToc t_margin;
            marginalization_info->marginalize(ceres_num_threads_);
            ROS_DEBUG("marginalization %f ms", t_margin.toc());

            std::unordered_map<long, double *> addr_shift;
            for (int i = 1; i <= WINDOW_SIZE; i++)
            {
                addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                if (USE_IMU)
                    addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
            }
            for (int i = 0; i < NUM_OF_CAM; i++)
                addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

            addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

            parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);
        }

        if (last_marginalization_info)
            delete last_marginalization_info;
        last_marginalization_info = marginalization_info;
        last_marginalization_parameter_blocks = parameter_blocks;
    }
    else
    {
        if (last_marginalization_info &&
            std::count(std::begin(last_marginalization_parameter_blocks), std::end(last_marginalization_parameter_blocks), para_Pose[WINDOW_SIZE - 1]))
        {

            MarginalizationInfo *marginalization_info = new MarginalizationInfo();
            vector2double();
            vector<double *> parameter_blocks;
            if (use_fast_lm)
            {
                parameter_blocks = fast_lm_solver_.marginalizeSecondNew(
                    para_Pose, para_SpeedBias, para_Ex_Pose, para_Td, para_Feature,
                    WINDOW_SIZE - 1, marginalization_info);
            }
            else
            {
                if (last_marginalization_info && last_marginalization_info->valid)
                {
                    vector<int> drop_set;
                    for (int i = 0; i < static_cast<int>(last_marginalization_parameter_blocks.size()); i++)
                    {
                        ROS_ASSERT(last_marginalization_parameter_blocks[i] != para_SpeedBias[WINDOW_SIZE - 1]);
                        if (last_marginalization_parameter_blocks[i] == para_Pose[WINDOW_SIZE - 1])
                            drop_set.push_back(i);
                    }
                    // construct new marginlization_factor
                    MarginalizationFactor *marginalization_factor = new MarginalizationFactor(last_marginalization_info);
                    ResidualBlockInfo *residual_block_info = new ResidualBlockInfo(marginalization_factor, NULL,
                                                                                   last_marginalization_parameter_blocks,
                                                                                   drop_set);

                    marginalization_info->addResidualBlockInfo(residual_block_info);
                }

                TicToc t_pre_margin;
                ROS_DEBUG("begin marginalization");
                marginalization_info->preMarginalize();
                ROS_DEBUG("end pre marginalization, %f ms", t_pre_margin.toc());

                TicToc t_margin;
                ROS_DEBUG("begin marginalization");
                marginalization_info->marginalize(ceres_num_threads_);
                ROS_DEBUG("end marginalization, %f ms", t_margin.toc());

                std::unordered_map<long, double *> addr_shift;
                for (int i = 0; i <= WINDOW_SIZE; i++)
                {
                    if (i == WINDOW_SIZE - 1)
                        continue;
                    else if (i == WINDOW_SIZE)
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i - 1];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i - 1];
                    }
                    else
                    {
                        addr_shift[reinterpret_cast<long>(para_Pose[i])] = para_Pose[i];
                        if (USE_IMU)
                            addr_shift[reinterpret_cast<long>(para_SpeedBias[i])] = para_SpeedBias[i];
                    }
                }
                for (int i = 0; i < NUM_OF_CAM; i++)
                    addr_shift[reinterpret_cast<long>(para_Ex_Pose[i])] = para_Ex_Pose[i];

                addr_shift[reinterpret_cast<long>(para_Td[0])] = para_Td[0];

                parameter_blocks = marginalization_info->getParameterBlocks(addr_shift);
            }
            if (last_marginalization_info)
                delete last_marginalization_info;
            last_marginalization_info = marginalization_info;
            last_marginalization_parameter_blocks = parameter_blocks;
        }
    }
    last_marg_ms_ = t_whole_marginalization.toc();
    last_ceres_diag_.marg_ms = last_marg_ms_;
    prob_dtor_timer.arm(&last_ceres_diag_.dtor_ms);
    // printf("whole marginalization costs: %f \n", last_marg_ms_);
    // printf("whole time for ceres: %f \n", t_whole.toc());
}

void Estimator::slideWindow()
{
    TicToc t_margin;
    if (marginalization_flag == MARGIN_OLD)
    {
        double t_0 = Headers[0];
        back_R0 = Rs[0];
        back_P0 = Ps[0];
        if (frame_count == WINDOW_SIZE)
        {
            for (int i = 0; i < WINDOW_SIZE; i++)
            {
                Headers[i] = Headers[i + 1];
                Rs[i].swap(Rs[i + 1]);
                Ps[i].swap(Ps[i + 1]);
                if (USE_IMU)
                {
                    std::swap(pre_integrations[i], pre_integrations[i + 1]);

                    dt_buf[i].swap(dt_buf[i + 1]);
                    linear_acceleration_buf[i].swap(linear_acceleration_buf[i + 1]);
                    angular_velocity_buf[i].swap(angular_velocity_buf[i + 1]);

                    Vs[i].swap(Vs[i + 1]);
                    Bas[i].swap(Bas[i + 1]);
                    Bgs[i].swap(Bgs[i + 1]);
                }
            }
            Headers[WINDOW_SIZE] = Headers[WINDOW_SIZE - 1];
            Ps[WINDOW_SIZE] = Ps[WINDOW_SIZE - 1];
            Rs[WINDOW_SIZE] = Rs[WINDOW_SIZE - 1];

            if (USE_IMU)
            {
                Vs[WINDOW_SIZE] = Vs[WINDOW_SIZE - 1];
                Bas[WINDOW_SIZE] = Bas[WINDOW_SIZE - 1];
                Bgs[WINDOW_SIZE] = Bgs[WINDOW_SIZE - 1];

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }

            if (true || solver_flag == INITIAL)
            {
                map<double, ImageFrame>::iterator it_0;
                it_0 = all_image_frame.find(t_0);
                if (it_0 != all_image_frame.end())
                {
                    for (auto it = all_image_frame.begin(); it != it_0; ++it)
                    {
                        delete it->second.pre_integration;
                        it->second.pre_integration = nullptr;
                    }
                    delete it_0->second.pre_integration;
                    it_0->second.pre_integration = nullptr;
                    all_image_frame.erase(all_image_frame.begin(), std::next(it_0));
                }
            }
            slideWindowOld();
        }
    }
    else
    {
        if (frame_count == WINDOW_SIZE)
        {
            Headers[frame_count - 1] = Headers[frame_count];
            Ps[frame_count - 1] = Ps[frame_count];
            Rs[frame_count - 1] = Rs[frame_count];

            if (USE_IMU)
            {
                if (pre_integrations[frame_count - 1]->sum_dt <= 10.5)
                {
                    for (unsigned int i = 0; i < dt_buf[frame_count].size(); i++)
                    {
                        double tmp_dt = dt_buf[frame_count][i];
                        Vector3d tmp_linear_acceleration = linear_acceleration_buf[frame_count][i];
                        Vector3d tmp_angular_velocity = angular_velocity_buf[frame_count][i];

                        pre_integrations[frame_count - 1]->push_back(tmp_dt, tmp_linear_acceleration, tmp_angular_velocity);

                        dt_buf[frame_count - 1].push_back(tmp_dt);
                        linear_acceleration_buf[frame_count - 1].push_back(tmp_linear_acceleration);
                        angular_velocity_buf[frame_count - 1].push_back(tmp_angular_velocity);
                    }
                }

                Vs[frame_count - 1] = Vs[frame_count];
                Bas[frame_count - 1] = Bas[frame_count];
                Bgs[frame_count - 1] = Bgs[frame_count];

                delete pre_integrations[WINDOW_SIZE];
                pre_integrations[WINDOW_SIZE] = new IntegrationBase{acc_0, gyr_0, Bas[WINDOW_SIZE], Bgs[WINDOW_SIZE]};

                dt_buf[WINDOW_SIZE].clear();
                linear_acceleration_buf[WINDOW_SIZE].clear();
                angular_velocity_buf[WINDOW_SIZE].clear();
            }
            slideWindowNew();
        }
    }
}

void Estimator::slideWindowNew()
{
    sum_of_front++;
    f_manager.removeFront(frame_count);
}

void Estimator::slideWindowOld()
{
    sum_of_back++;

    bool shift_depth = solver_flag == NON_LINEAR ? true : false;
    if (shift_depth)
    {
        Matrix3d R0, R1;
        Vector3d P0, P1;
        R0 = back_R0 * ric[0];
        R1 = Rs[0] * ric[0];
        P0 = back_P0 + back_R0 * tic[0];
        P1 = Ps[0] + Rs[0] * tic[0];
        f_manager.removeBackShiftDepth(R0, P0, R1, P1, td);
    }
    else
        f_manager.removeBack();
}

void Estimator::getPoseInWorldFrame(Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[frame_count];
    T.block<3, 1>(0, 3) = Ps[frame_count];
}

void Estimator::getPoseInWorldFrame(int index, Eigen::Matrix4d &T)
{
    T = Eigen::Matrix4d::Identity();
    T.block<3, 3>(0, 0) = Rs[index];
    T.block<3, 1>(0, 3) = Ps[index];
}
/// @brief 预测当前帧特征点在下一帧的位置
void Estimator::predictPtsInNextFrame()
{
    // printf("predict pts in next frame\n");
    if (frame_count < 2)
        return;
    // predict next pose. Assume constant velocity motion
    Eigen::Matrix4d curT, prevT, nextT;
    getPoseInWorldFrame(curT);                   // 将CurT赋予当前位姿，即第[frame_count]个位姿
    getPoseInWorldFrame(frame_count - 1, prevT); // 将prevT赋予上一帧位姿，即第frame_count-1个位姿
    nextT = curT * (prevT.inverse() * curT);     // 利用上两帧之间的相对位姿预测下一帧的位姿
    map<int, Eigen::Vector3d> predictPts;        // 存储预测的特征点

    for (auto &it_per_id : f_manager.feature) // 遍历特征管理中的每个特征点
    {
        if (it_per_id.estimated_depth > 0) // 特征点深度大于0才能用
        {
            int firstIndex = it_per_id.start_frame;                                         // 发现该特征点的第一帧的索引
            int lastIndex = it_per_id.start_frame + it_per_id.feature_per_frame.size() - 1; // 发现该特征点的最后一帧的索引
            // printf("cur frame index  %d last frame index %d\n", frame_count, lastIndex);
            if ((int)it_per_id.feature_per_frame.size() >= 2 && lastIndex == frame_count) // 只有当该特征被观测到超过两次，且最后一次就是在当前帧被观测到
            {
                double depth = it_per_id.estimated_depth;                                                     // 估计的深度是在看到的第一帧相机系下的
                Vector3d pts_j = ric[0] * (depth * it_per_id.feature_per_frame[0].point) + tic[0];            // 将相机系下的路标点转换到载体系下（第一帧时的）
                Vector3d pts_w = Rs[firstIndex] * pts_j + Ps[firstIndex];                                     // 利用看到这个点的第一帧时的载体系位姿，将该点从载体系转换至世界系下
                Vector3d pts_local = nextT.block<3, 3>(0, 0).transpose() * (pts_w - nextT.block<3, 1>(0, 3)); // 利用预测的下一帧位姿，将路标点转换至预测的下一帧载体系下
                Vector3d pts_cam = ric[0].transpose() * (pts_local - tic[0]);                                 // 将下一帧载体系下的路标点转换到相机系下
                int ptsIndex = it_per_id.feature_id;                                                          // 获取特征点的ID
                predictPts[ptsIndex] = pts_cam;                                                               // 将预测的路标点存入predicPts，ID-相机系下点坐标
            }
        }
    }
    latest_predicted_pts = std::move(predictPts);
}

double Estimator::reprojectionError(Matrix3d &Ri, Vector3d &Pi, Matrix3d &rici, Vector3d &tici,
                                    Matrix3d &Rj, Vector3d &Pj, Matrix3d &ricj, Vector3d &ticj,
                                    double depth, Vector3d &uvi, Vector3d &uvj)
{
    Vector3d pts_w = Ri * (rici * (depth * uvi) + tici) + Pi;
    Vector3d pts_cj = ricj.transpose() * (Rj.transpose() * (pts_w - Pj) - ticj);
    if (!pts_cj.allFinite() || pts_cj.z() <= 1e-4)
        return 1e6;
    Vector2d residual = (pts_cj / pts_cj.z()).head<2>() - uvj.head<2>();
    if (!residual.allFinite())
        return 1e6;
    return residual.norm();
}

void Estimator::outliersRejection(set<int> &removeIndex)
{
    // return;
    int feature_index = -1;
    for (auto &it_per_id : f_manager.feature)
    {
        double err = 0;
        int errCnt = 0;
        it_per_id.used_num = it_per_id.feature_per_frame.size();
        if (!it_per_id.isUsableForOpt())
            continue;
        feature_index++;
        int imu_i = it_per_id.start_frame, imu_j = imu_i - 1;
        const auto &f0 = it_per_id.feature_per_frame[0];
        // Apply per-row rolling-shutter center-row warp matching Ceres projection factors (P1-03).
        const double dt_i = (ROLLING_SHUTTER && std::isfinite(td) && std::isfinite(f0.cur_td)) ? (td - f0.cur_td) : 0.0;
        Vector3d pts_i = f0.point;
        pts_i.x() -= dt_i * f0.velocity.x();
        pts_i.y() -= dt_i * f0.velocity.y();
        Vector3d pts_i_raw = f0.point;
        double depth = it_per_id.estimated_depth;
        bool hardOutlier = false;
        for (auto &it_per_frame : it_per_id.feature_per_frame)
        {
            imu_j++;
            const double dt_j = (ROLLING_SHUTTER && std::isfinite(td) && std::isfinite(it_per_frame.cur_td)) ? (td - it_per_frame.cur_td) : 0.0;
            if (imu_i != imu_j)
            {
                Vector3d pts_j = it_per_frame.point;
                pts_j.x() -= dt_j * it_per_frame.velocity.x();
                pts_j.y() -= dt_j * it_per_frame.velocity.y();
                bool usedAniso = false;
                const Eigen::Matrix2d &W = anisotropicSqrtInfoForPair(
                    it_per_id, it_per_frame, usedAniso);
                if (usedAniso)
                {
                    Vector3d pts_w = Rs[imu_i] * (ric[0] * (depth * pts_i) + tic[0]) + Ps[imu_i];
                    Vector3d pts_cj = ric[0].transpose() * (Rs[imu_j].transpose() * (pts_w - Ps[imu_j]) - tic[0]);
                    if (!pts_cj.allFinite() || pts_cj.z() <= 1e-4)
                    {
                        hardOutlier = true;
                        err += 1.0;
                    }
                    else
                    {
                        Vector2d res = (pts_cj / pts_cj.z()).head<2>() - pts_j.head<2>();
                        // Hard Euclidean cap (7.5 px) prevents gross outliers from hiding inside wide ellipses.
                        if (res.norm() * FOCAL_LENGTH > 7.5) hardOutlier = true;
                        // Anisotropic Mahalanobis distance scaled to match isotropic FOCAL_LENGTH * err > 3.0 (2.0 sigma).
                        const double tmp_error = 1.5 * (W * res).norm() / FOCAL_LENGTH;
                        err += tmp_error;
                    }
                }
                else
                {
                    double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                         Rs[imu_j], Ps[imu_j], ric[0], tic[0],
                                                         depth, pts_i, pts_j);
                    err += tmp_error;
                }
                errCnt++;
                // printf("tmp_error %f\n", FOCAL_LENGTH / 1.5 * tmp_error);
            }
            if (STEREO && it_per_frame.is_stereo)
            {
                const Eigen::Matrix2d R_c1_c0_2d_rej = rotation2dFrom3d(ric[1].transpose() * ric[0]);
                if (imu_i != imu_j)
                {
                    Vector3d pts_j_right = it_per_frame.pointRight;
                    pts_j_right.x() -= dt_j * it_per_frame.velocityRight.x();
                    pts_j_right.y() -= dt_j * it_per_frame.velocityRight.y();
                    bool usedStAniso = false;
                    const Eigen::Matrix2d &W_st = anisotropicStereoSqrtInfoForPair(
                        it_per_id, it_per_frame, R_c1_c0_2d_rej, /*isSameFrame=*/false, usedStAniso);
                    if (usedStAniso)
                    {
                        Vector3d pts_w = Rs[imu_i] * (ric[0] * (depth * pts_i) + tic[0]) + Ps[imu_i];
                        Vector3d pts_cj = ric[1].transpose() * (Rs[imu_j].transpose() * (pts_w - Ps[imu_j]) - tic[1]);
                        if (!pts_cj.allFinite() || pts_cj.z() <= 1e-4)
                        {
                            hardOutlier = true;
                            err += 1.0;
                        }
                        else
                        {
                            Vector2d res = (pts_cj / pts_cj.z()).head<2>() - pts_j_right.head<2>();
                            if (res.norm() * FOCAL_LENGTH > 9.0) hardOutlier = true;
                            const double tmp_error = 1.8 * (W_st * res).norm() / FOCAL_LENGTH;
                            err += tmp_error;
                        }
                    }
                    else
                    {
                        double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                             Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                             depth, pts_i, pts_j_right);
                        err += tmp_error;
                    }
                    errCnt++;
                }
                else
                {
                    // Same-frame stereo obs are already synchronized to t_obs0 (matching ProjectionOneFrameTwoCamFactor).
                    Vector3d pts_j_right_raw = it_per_frame.pointRight;
                    bool usedStAniso = false;
                    const Eigen::Matrix2d &W_st = anisotropicStereoSqrtInfoForPair(
                        it_per_id, it_per_frame, R_c1_c0_2d_rej, /*isSameFrame=*/true, usedStAniso);
                    if (usedStAniso)
                    {
                        Vector3d pts_w = Rs[imu_i] * (ric[0] * (depth * pts_i_raw) + tic[0]) + Ps[imu_i];
                        Vector3d pts_cj = ric[1].transpose() * (Rs[imu_j].transpose() * (pts_w - Ps[imu_j]) - tic[1]);
                        if (!pts_cj.allFinite() || pts_cj.z() <= 1e-4)
                        {
                            hardOutlier = true;
                            err += 1.0;
                        }
                        else
                        {
                            Vector2d res = (pts_cj / pts_cj.z()).head<2>() - pts_j_right_raw.head<2>();
                            if (res.norm() * FOCAL_LENGTH > 9.0) hardOutlier = true;
                            const double tmp_error = 1.8 * (W_st * res).norm() / FOCAL_LENGTH;
                            err += tmp_error;
                        }
                    }
                    else
                    {
                        double tmp_error = reprojectionError(Rs[imu_i], Ps[imu_i], ric[0], tic[0],
                                                             Rs[imu_j], Ps[imu_j], ric[1], tic[1],
                                                             depth, pts_i_raw, pts_j_right_raw);
                        err += tmp_error;
                    }
                    errCnt++;
                }
            }
        }
        double ave_err = (errCnt > 0) ? (err / errCnt) : 0.0;
        if (hardOutlier || ave_err * FOCAL_LENGTH > 3)
            removeIndex.insert(it_per_id.feature_id);
    }
}

void Estimator::fastPredictIMU(double t, Eigen::Vector3d linear_acceleration, Eigen::Vector3d angular_velocity)
{
    double dt = t - latest_time;
    latest_time = t;
    Eigen::Vector3d un_acc_0 = latest_Q * (latest_acc_0 - latest_Ba) - g;
    Eigen::Vector3d un_gyr = 0.5 * (latest_gyr_0 + angular_velocity) - latest_Bg;
    latest_Q = latest_Q * Utility::deltaQ(un_gyr * dt);
    Eigen::Vector3d un_acc_1 = latest_Q * (linear_acceleration - latest_Ba) - g;
    Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
    latest_P = latest_P + dt * latest_V + 0.5 * dt * dt * un_acc;
    latest_V = latest_V + dt * un_acc;
    latest_acc_0 = linear_acceleration;
    latest_gyr_0 = angular_velocity;
}

void Estimator::updateLatestStates()
{
    std::lock_guard<std::mutex> propagateLock(mPropagate);
    latest_time = Headers[frame_count] + td;
    latest_P = Ps[frame_count];
    latest_Q = Rs[frame_count];
    latest_V = Vs[frame_count];
    latest_Ba = Bas[frame_count];
    latest_Bg = Bgs[frame_count];
    latest_acc_0 = acc_0;
    latest_gyr_0 = gyr_0;
    queue<pair<double, Eigen::Vector3d>> tmp_accBuf;
    queue<pair<double, Eigen::Vector3d>> tmp_gyrBuf;
    {
        std::lock_guard<std::mutex> bufLock(mBuf);
        tmp_accBuf = accBuf;
        tmp_gyrBuf = gyrBuf;
    }
    while (!tmp_accBuf.empty())
    {
        double t = tmp_accBuf.front().first;
        Eigen::Vector3d acc = tmp_accBuf.front().second;
        Eigen::Vector3d gyr = tmp_gyrBuf.front().second;
        fastPredictIMU(t, acc, gyr);
        tmp_accBuf.pop();
        tmp_gyrBuf.pop();
    }
}
