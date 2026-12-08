/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once
 
#include <atomic>
#include <memory>
#include <thread>
#include <mutex>
#include <ceres/ceres.h>
#include <unordered_map>
#include <queue>
#include <opencv2/core/eigen.hpp>
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include "parameters.h"
#include "feature_manager.h"
#include "../utility/utility.h"
#include "../utility/tic_toc.h"
#include "../initial/solve_5pts.h"
#include "../initial/initial_sfm.h"
#include "../initial/initial_alignment.h"
#include "../initial/initial_ex_rotation.h"
#include "../factor/imu_factor.h"
#include "../factor/pose_local_parameterization.h"
#include "../factor/marginalization_factor.h"
#include "../factor/projectionTwoFrameOneCamFactor.h"
#include "../factor/projectionTwoFrameTwoCamFactor.h"
#include "../factor/projectionOneFrameTwoCamFactor.h"
#include "../factor/laser_depth_factor.h"
#include "../factor/zupt_factor.h"
#include <deque>

class Estimator
{
  public:
    Estimator();
    ~Estimator();
    void setParameter(bool init_static_factors = true);
    /** Configure internal Ceres / marginalization thread count (1 for parallel replay workers, 2 for live). */
    void setCeresNumThreads(int n) { ceres_num_threads_ = (n < 1) ? 1 : n; }
    /** Soft cold-start IMU bias prior (m/s^2, rad/s); kept mutable in Ceres, never hard-locked. */
    void setInitialBiasPrior(const Eigen::Vector3d &ba, const Eigen::Vector3d &bg);

    // interface
    void initFirstPose(Eigen::Vector3d p, Eigen::Matrix3d r);
    void inputIMU(double t, const Vector3d &linearAcceleration, const Vector3d &angularVelocity);
    void inputFeature(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &featureFrame);
    /** Stores calibrated camera-frame laser points (x/z, y/z, z_m) for tight metric depth coupling in Ceres. */
    void inputLaserPoints(double t, const std::vector<Eigen::Vector3d> &ray_depth_m);
    void inputImage(double t, const cv::Mat &_img, const cv::Mat &_img1 = cv::Mat());
    void processIMU(double t, double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity);
    void processImage(const map<int, vector<pair<int, Eigen::Matrix<double, 7, 1>>>> &image, const double header);
    void processMeasurements();
    void changeSensorType(int use_imu, int use_stereo);

    // internal
    void clearState();
    bool initialStructure();
    bool visualInitialAlign();
    bool relativePose(Matrix3d &relative_R, Vector3d &relative_T, int &l);
    void slideWindow();
    void slideWindowNew();
    void slideWindowOld();
    void optimization();
    void vector2double();
    void double2vector();
    bool failureDetection();
    bool getIMUInterval(double t0, double t1, vector<pair<double, Eigen::Vector3d>> &accVector, 
                                              vector<pair<double, Eigen::Vector3d>> &gyrVector);
    void getPoseInWorldFrame(Eigen::Matrix4d &T);
    void getPoseInWorldFrame(int index, Eigen::Matrix4d &T);
    void predictPtsInNextFrame();
    void outliersRejection(set<int> &removeIndex);
    double reprojectionError(Matrix3d &Ri, Vector3d &Pi, Matrix3d &rici, Vector3d &tici,
                                     Matrix3d &Rj, Vector3d &Pj, Matrix3d &ricj, Vector3d &ticj, 
                                     double depth, Vector3d &uvi, Vector3d &uvj);
    void updateLatestStates();
    void fastPredictIMU(double t, Eigen::Vector3d linear_acceleration, Eigen::Vector3d angular_velocity);
    bool IMUAvailable(double t);
    void initFirstIMUPose(vector<pair<double, Eigen::Vector3d>> &accVector);
    /** Visual-inertial motion metrics and Soft-ZUPT evaluator on interval [i -> j]. */
    bool computeIntervalMotionSample(int i, int j, ZuptMotionSample &out) const;
    ZuptEvalResult evaluateIntervalZupt(int i, int j) const;
    bool isIntervalStationary(int i, int j) const;
    void setZuptConfig(const ZuptConfig &cfg);

    enum SolverFlag
    {
        INITIAL,
        NON_LINEAR
    };

    enum MarginalizationFlag
    {
        MARGIN_OLD = 0,
        MARGIN_SECOND_NEW = 1
    };

    // Recursive so failureDetection() inside processImage() can safely invoke
    // clearState() and setParameter() without self-deadlocking.
    std::recursive_mutex mProcess;
    std::mutex mBuf;
    std::mutex mPropagate;
    std::mutex mSuperPointDescriptors;
    queue<pair<double, Eigen::Vector3d>> accBuf;
    queue<pair<double, Eigen::Vector3d>> gyrBuf;
    queue<pair<double, map<int, vector<pair<int, Eigen::Matrix<double, 7, 1> > > > > > featureBuf;

    // new code
    queue<pair<double, cv::Mat>> SuperPointDescriptorsBuf;

    double prevTime, curTime;
    bool openExEstimation;

    std::thread trackThread;
    std::thread processThread;

    //VINS-Fusion中将特征追踪器放入了estimator中，不再单独使用一个节点发布特征提取和追踪结果

    std::atomic<SolverFlag> solver_flag{INITIAL};
    MarginalizationFlag  marginalization_flag;
    Vector3d g;

    Matrix3d ric[2];
    Vector3d tic[2];

    Vector3d        Ps[(WINDOW_SIZE + 1)];
    Vector3d        Vs[(WINDOW_SIZE + 1)];
    Matrix3d        Rs[(WINDOW_SIZE + 1)];
    Vector3d        Bas[(WINDOW_SIZE + 1)];
    Vector3d        Bgs[(WINDOW_SIZE + 1)];
    double td;

    Matrix3d back_R0, last_R, last_R0;
    Vector3d back_P0, last_P, last_P0;
    double Headers[(WINDOW_SIZE + 1)];

    IntegrationBase *pre_integrations[(WINDOW_SIZE + 1)];
    Vector3d acc_0, gyr_0;

    vector<double> dt_buf[(WINDOW_SIZE + 1)];
    vector<Vector3d> linear_acceleration_buf[(WINDOW_SIZE + 1)];
    vector<Vector3d> angular_velocity_buf[(WINDOW_SIZE + 1)];

    int frame_count;
    int sum_of_outlier, sum_of_back, sum_of_front, sum_of_invalid;
    int inputImageCnt;

    FeatureManager f_manager;
    MotionEstimator m_estimator;
    InitialEXRotation initial_ex_rotation;

    bool first_imu;
    bool is_valid, is_key;
    bool failure_occur;

    vector<Vector3d> point_cloud;
    vector<Vector3d> margin_cloud;
    vector<Vector3d> key_poses;
    double initial_timestamp;


    double para_Pose[WINDOW_SIZE + 1][SIZE_POSE];
    double para_SpeedBias[WINDOW_SIZE + 1][SIZE_SPEEDBIAS];
    double para_Feature[NUM_OF_F][SIZE_FEATURE];
    double para_Ex_Pose[2][SIZE_POSE];
    double para_Retrive_Pose[SIZE_POSE];
    double para_Td[1][1];
    double para_Tr[1][1];

    int loop_window_index;

    MarginalizationInfo *last_marginalization_info;
    vector<double *> last_marginalization_parameter_blocks;

    map<double, ImageFrame> all_image_frame;
    IntegrationBase *tmp_pre_integration;

    Eigen::Vector3d initP;
    Eigen::Matrix3d initR;

    double latest_time;
    Eigen::Vector3d latest_P, latest_V, latest_Ba, latest_Bg, latest_acc_0, latest_gyr_0;
    Eigen::Quaterniond latest_Q;

    bool initFirstPoseFlag;
    bool initThreadFlag;

    struct LaserScanFrame {
        double ts = 0.0;
        std::vector<Eigen::Vector3d> ray_depth; // (x_c/z_c, y_c/z_c, z_m)
    };
    struct VisualFeat {
        int id = 0;
        Eigen::Vector3d ray = Eigen::Vector3d(0.0, 0.0, 1.0);
        double depth_m = -1.0; // <= 0 if unconverged
    };
    struct RecentVisualFrame {
        double ts = 0.0;
        Eigen::Quaterniond q_cum = Eigen::Quaterniond::Identity();
        double scene_depth_m = 0.30;
        std::vector<VisualFeat> feats; // sorted by feature id
    };
    struct ZuptLockAnchor {
        bool active = false;
        RecentVisualFrame frame;
    };
    void recordRecentVisualFrame();
    std::mutex mLaserBuf;
    std::deque<LaserScanFrame> laser_scans_;
    std::deque<RecentVisualFrame> recent_vis_frames_;
    ZuptLockAnchor zupt_lock_anchor_;
    ZuptAutoAdapter zupt_auto_adapter_;
    double zupt_anchor_cooldown_until_ts_ = 0.0;
    int last_laser_factors_ = 0;
    int last_zupt_count_ = 0;
    bool last_zupt_newest_ = false;
    double last_zupt_weight_ = 0.0;
    ZuptConfig zupt_cfg_;
    ZuptConfig last_effective_zupt_cfg_;
    ZuptMotionSample last_motion_sample_;
    double last_ceres_ms_ = 0.0;
    double last_marg_ms_ = 0.0;

    // Predicted next-frame camera-frame 3D positions keyed by feature id (populated by predictPtsInNextFrame).
    std::map<int, Eigen::Vector3d> latest_predicted_pts;

    // Optional soft cold-start IMU bias prior (re-applied on clearState/reboot, never locked in Ceres).
    Eigen::Vector3d prior_ba_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d prior_bg_ = Eigen::Vector3d::Zero();
    bool has_bias_prior_ = false;
    int stereo_init_fail_streak_ = 0;
    int ceres_num_threads_ = 4;
    // Persistent Ceres thread-pool context created lazily on the pinned VIO backend thread so
    // worker threads stay warm on Big+Prime cores across frames instead of respawning per solve.
    std::unique_ptr<ceres::Context> ceres_context_;
};
