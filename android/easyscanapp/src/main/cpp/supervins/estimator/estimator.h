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
#include <cstdio>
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
#include "fast_schur_lm.h"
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
#include "../factor/splat_landmark_factor.h"
#include "../factor/zupt_factor.h"
#include <deque>

class Estimator
{
  public:
    Estimator();
    ~Estimator();
    void setParameter(bool init_static_factors = true);
    /** Configure internal solver / marginalization thread count (1 for parallel replay workers, up to 4 for live). */
    void setCeresNumThreads(int n) { ceres_num_threads_ = (n < 1) ? 1 : n; }
    /** Optional per-instance Ceres max_solver_time override (sec; <= 0 uses global SOLVER_TIME). */
    void setSolverTimeOverride(double sec) { solver_time_override_sec_ = sec; }
    /** Monotonic counter incremented on every clearState() (reboot or init reset). */
    uint64_t resetCount() const { return reset_counter_.load(std::memory_order_acquire); }
    /** Soft cold-start IMU bias prior (m/s^2, rad/s); kept mutable in Ceres, never hard-locked. */
    void setInitialBiasPrior(const Eigen::Vector3d &ba, const Eigen::Vector3d &bg);

    // interface
    void initFirstPose(Eigen::Vector3d p, Eigen::Matrix3d r);
    void inputIMU(double t, const Vector3d &linearAcceleration, const Vector3d &angularVelocity);
    void inputFeature(double t, const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &featureFrame,
                      double cam0_readout_sec = 0.0);
    /** Stores calibrated camera-frame laser points (x/z, y/z, z_m) for tight metric depth coupling in Ceres. */
    void inputLaserPoints(double t, const std::vector<Eigen::Vector3d> &ray_depth_m);
    /// Queries active window laser scans (on vio-opt thread) to assign calibrated camera-frame
    /// laser depth (meters; 0.0f if unavailable) to each converged 3D world point in `pts_w`.
    void queryWindowLaserDepthsForWorldPts(
        const Eigen::Matrix3d &target_R_WC,
        const Eigen::Vector3d &target_p_CinW,
        const std::vector<Eigen::Vector3d> &pts_w,
        std::vector<float> &out_z_cam_m) {
        out_z_cam_m.assign(pts_w.size(), 0.0f);
        if (pts_w.empty() || !laser_depth_enabled_.load(std::memory_order_acquire)) return;
        const int fc = std::max(0, std::min(WINDOW_SIZE, frame_count));
        std::vector<std::shared_ptr<const LaserScanFrame>> w_scans(fc + 1);
        bool any = false;
        {
            std::lock_guard<std::mutex> llk(mLaserBuf);
            if (!laser_scans_.empty()) {
                for (int w = 0; w <= fc; ++w) {
                    const double hw = Headers[w];
                    double best_dt = 0.012;
                    std::shared_ptr<const LaserScanFrame> best;
                    for (const auto &sc : laser_scans_) {
                        const double dt = std::abs(sc->ts - hw);
                        if (dt < best_dt) { best_dt = dt; best = sc; }
                    }
                    if (best && best->ray_depth.size() >= 3) {
                        w_scans[w] = std::move(best);
                        any = true;
                    }
                }
            }
        }
        if (!any) return;
        const Eigen::Matrix3d R_CW_tgt = target_R_WC.transpose();
        std::vector<double> zs_scratch;
        zs_scratch.reserve(64);
        std::vector<double> z_hits;
        z_hits.reserve(fc + 1);
        for (size_t i = 0; i < pts_w.size(); ++i) {
            const Eigen::Vector3d &pw = pts_w[i];
            if (!pw.allFinite()) continue;
            z_hits.clear();
            for (int w = 0; w <= fc; ++w) {
                if (!w_scans[w] || !Rs[w].allFinite() || !Ps[w].allFinite()) continue;
                const Eigen::Vector3d R_ic_p = ric[0].transpose() * (Rs[w].transpose() * (pw - Ps[w]) - tic[0]);
                if (!R_ic_p.allFinite() || R_ic_p.z() < 0.06 || R_ic_p.z() > 2.5) continue;
                const Eigen::Vector3d ray(R_ic_p.x() / R_ic_p.z(), R_ic_p.y() / R_ic_p.z(), 1.0);
                double z_lw = 0.0;
                if (!w_scans[w]->matchDepth(ray, 0.020, 0.014, zs_scratch, z_lw)) continue;
                const double ratio = R_ic_p.z() / z_lw;
                if (ratio < 0.78 || ratio > 1.28) continue;
                const Eigen::Vector3d p_laser_w =
                    Rs[w] * (ric[0] * (ray * z_lw) + tic[0]) + Ps[w];
                const Eigen::Vector3d p_tgt = R_CW_tgt * (p_laser_w - target_p_CinW);
                if (p_tgt.allFinite() && p_tgt.z() >= 0.06 && p_tgt.z() <= 2.5) {
                    z_hits.push_back(p_tgt.z());
                }
            }
            if (!z_hits.empty()) {
                std::sort(z_hits.begin(), z_hits.end());
                out_z_cam_m[i] = static_cast<float>(z_hits[z_hits.size() / 2]);
            }
        }
    }
    /** Stores PoseLib-verified persistent full-scan local-map 2D-3D re-observations for live VIO drift lock. */
    void inputLocalMapObservations(SplatObsFrame &&frame);
    /** Flushes buffered persistent local-map observations (called on VIO reboot/reset). */
    void clearLocalMapObservations();
    void inputImage(double t, const cv::Mat &_img, const cv::Mat &_img1 = cv::Mat());
    void processIMU(double t, double dt, const Vector3d &linear_acceleration, const Vector3d &angular_velocity);
    void processImage(const map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> &image, const double header,
                      double cam0_readout_sec = 0.0);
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
    ZuptConfig setZuptConfig(const ZuptConfig &cfg);
    void setLaserDepthTrust(bool enabled, double sigma_min_m, double sigma_rel,
                            double host_rel, double cauchy_delta) {
        laser_depth_enabled_.store(enabled, std::memory_order_release);
        laser_sigma_min_m_.store(std::max(0.0015, std::min(0.050, sigma_min_m)), std::memory_order_release);
        laser_sigma_rel_.store(std::max(0.005, std::min(0.15, sigma_rel)), std::memory_order_release);
        laser_host_rel_.store(std::max(0.008, std::min(0.20, host_rel)), std::memory_order_release);
        laser_cauchy_delta_.store(std::max(0.40, std::min(3.0, cauchy_delta)), std::memory_order_release);
    }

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
    struct FeatureBufEntry {
        double ts = 0.0;
        map<int, vector<pair<int, Eigen::Matrix<double, 10, 1>>>> features;
        double cam0_readout_sec = 0.0;
    };
    queue<FeatureBufEntry> featureBuf;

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
        std::vector<Eigen::Vector3d> ray_depth; // (x_c/z_c, y_c/z_c, z_m), sorted by primary axis
        double min_x = 0.0;
        double max_x = 0.0;
        double min_y = 0.0;
        double max_y = 0.0;
        bool sort_by_y = false;

        /**
         * Builds an AABB + primary-axis-sorted laser scan so radial queries return bit-for-bit
         * identical medians to a full linear scan in O(log N + K) time with zero allocations.
         */
        static LaserScanFrame build(double t, const std::vector<Eigen::Vector3d> &pts) {
            LaserScanFrame f;
            f.ts = t;
            f.ray_depth = pts;
            if (f.ray_depth.empty()) return f;
            double lo_x = f.ray_depth[0].x(), hi_x = lo_x;
            double lo_y = f.ray_depth[0].y(), hi_y = lo_y;
            for (const auto &p : f.ray_depth) {
                if (p.x() < lo_x) lo_x = p.x();
                if (p.x() > hi_x) hi_x = p.x();
                if (p.y() < lo_y) lo_y = p.y();
                if (p.y() > hi_y) hi_y = p.y();
            }
            f.min_x = lo_x;
            f.max_x = hi_x;
            f.min_y = lo_y;
            f.max_y = hi_y;
            f.sort_by_y = (hi_y - lo_y) > (hi_x - lo_x);
            if (f.sort_by_y) {
                std::sort(f.ray_depth.begin(), f.ray_depth.end(),
                          [](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
                              return a.y() < b.y();
                          });
            } else {
                std::sort(f.ray_depth.begin(), f.ray_depth.end(),
                          [](const Eigen::Vector3d &a, const Eigen::Vector3d &b) {
                              return a.x() < b.x();
                          });
            }
            return f;
        }

        /**
         * Exact radial depth lookup (`dx^2 + dy^2 <= radius_rad^2`). Uses the precomputed AABB
         * early-out and `std::lower_bound` along the primary stripe axis while reusing `zs`.
         * Guaranteed bit-for-bit identical output to a brute-force scan over `ray_depth`.
         */
        bool matchDepth(const Eigen::Vector3d &ray, double radius_rad, double max_spread_m,
                        std::vector<double> &zs, double &z_out) const {
            if (ray_depth.size() < 3) return false;
            const double rx = ray.x();
            const double ry = ray.y();
            if (rx < min_x - radius_rad || rx > max_x + radius_rad ||
                ry < min_y - radius_rad || ry > max_y + radius_rad) {
                return false;
            }
            const double r2 = radius_rad * radius_rad;
            zs.clear();
            if (sort_by_y) {
                const double lo = ry - radius_rad;
                const double hi = ry + radius_rad;
                auto it = std::lower_bound(
                    ray_depth.begin(), ray_depth.end(), lo,
                    [](const Eigen::Vector3d &p, double v) { return p.y() < v; });
                for (; it != ray_depth.end() && it->y() <= hi; ++it) {
                    const double dx = it->x() - rx;
                    const double dy = it->y() - ry;
                    if (dx * dx + dy * dy <= r2) {
                        zs.push_back(it->z());
                    }
                }
            } else {
                const double lo = rx - radius_rad;
                const double hi = rx + radius_rad;
                auto it = std::lower_bound(
                    ray_depth.begin(), ray_depth.end(), lo,
                    [](const Eigen::Vector3d &p, double v) { return p.x() < v; });
                for (; it != ray_depth.end() && it->x() <= hi; ++it) {
                    const double dx = it->x() - rx;
                    const double dy = it->y() - ry;
                    if (dx * dx + dy * dy <= r2) {
                        zs.push_back(it->z());
                    }
                }
            }
            if (zs.size() < 3) return false;
            std::sort(zs.begin(), zs.end());
            if (zs.back() - zs.front() > max_spread_m) return false;
            z_out = zs[zs.size() / 2];
            return std::isfinite(z_out) && z_out >= 0.06 && z_out <= 2.5;
        }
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
    std::deque<std::shared_ptr<const LaserScanFrame>> laser_scans_;
    std::mutex mLocalMapBuf;
    std::deque<SplatObsFrame> local_map_obs_frames_;
    uint32_t active_local_map_epoch_ = 0;
    std::deque<RecentVisualFrame> recent_vis_frames_;
    ZuptLockAnchor zupt_lock_anchor_;
    ZuptAutoAdapter zupt_auto_adapter_;
    double zupt_anchor_cooldown_until_ts_ = 0.0;
    int last_laser_factors_ = 0;
    std::atomic<bool> laser_depth_enabled_{true};
    std::atomic<double> laser_sigma_min_m_{0.005};
    std::atomic<double> laser_sigma_rel_{0.018};
    std::atomic<double> laser_host_rel_{0.022};
    std::atomic<double> laser_cauchy_delta_{1.25};
    int last_local_map_factors_ = 0;
    int last_local_map_frames_ = 0;
    int last_zupt_count_ = 0;
    bool last_zupt_newest_ = false;
    double last_zupt_weight_ = 0.0;
    ZuptConfig zupt_cfg_;
    ZuptConfig last_effective_zupt_cfg_;
    ZuptMotionSample last_motion_sample_;
    double last_ceres_ms_ = 0.0;
    double last_marg_ms_ = 0.0;
    struct CeresDiag {
        double imu_ms = 0.0;
        double pre_opt_ms = 0.0;
        double build_ms = 0.0;
        double ceres_ms = 0.0;
        double pre_ms = 0.0;
        double res_ms = 0.0;
        double jac_ms = 0.0;
        double lin_ms = 0.0;
        double tr_other_ms = 0.0;
        double post_ms = 0.0;
        double marg_ms = 0.0;
        double dtor_ms = 0.0;
        double post_opt_ms = 0.0;
        int feat_cnt = 0;
        int mono_cnt = 0;
        int st2_cnt = 0;
        int st1_cnt = 0;
        int rblk = 0;
        int res_dim = 0;
        int peff = 0;
        int e_blk = -1;
        int f_blk = -1;
        int marg_n = 0;
        int threads_used = 0;
        int ok_steps = 0;
        int fail_steps = 0;
        int lin_solves = 0;
        int jac_evals = 0;
        int res_evals = 0;
        int term_type = 0;
        bool is_margin_old = false;
        char schur_given[24] = {0};
        char schur_used[24] = {0};
    };
    CeresDiag last_ceres_diag_;

    // Predicted next-frame camera-frame 3D positions keyed by feature id (populated by predictPtsInNextFrame).
    std::map<int, Eigen::Vector3d> latest_predicted_pts;

    // Optional soft cold-start IMU bias prior (re-applied on clearState/reboot, never locked in Ceres).
    Eigen::Vector3d prior_ba_ = Eigen::Vector3d::Zero();
    Eigen::Vector3d prior_bg_ = Eigen::Vector3d::Zero();
    bool has_bias_prior_ = false;
    int stereo_init_fail_streak_ = 0;
    int ceres_num_threads_ = 4;
    double solver_time_override_sec_ = -1.0;
    std::atomic<uint64_t> reset_counter_{0};
    // Persistent Ceres thread-pool context created lazily on the pinned VIO backend thread so
    // worker threads stay warm on Big+Prime cores across frames instead of respawning per solve.
    std::unique_ptr<ceres::Context> ceres_context_;
    // Persistent zero-allocation Eigen LM + exact 1x1 Schur solver (replaces Ceres in optimization()).
    FastSchurLmSolver fast_lm_solver_;
    bool use_fast_lm_solver_ = true;
};
