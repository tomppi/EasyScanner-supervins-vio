/*******************************************************
 * Copyright (C) 2019, Aerial Robotics Group, Hong Kong University of Science and Technology
 * 
 * This file is part of VINS.
 * 
 * Licensed under the GNU General Public License v3.0;
 * you may not use this file except in compliance with the License.
 *******************************************************/

#pragma once

#include "ros_stub.h"
#include <vector>
#include <Eigen/Dense>
#include "../utility/utility.h"
#include <opencv2/opencv.hpp>
#include <opencv2/core/eigen.hpp>
#include <atomic>
#include <fstream>
#include <map>

using namespace std;

extern double FOCAL_LENGTH;
const int WINDOW_SIZE = 10;
const int NUM_OF_F = 4500;
//#define UNIT_SPHERE_ERROR

extern double INIT_DEPTH;
extern double MIN_PARALLAX;
extern int ESTIMATE_EXTRINSIC;

extern std::atomic<double> ACC_N, ACC_W;
extern std::atomic<double> GYR_N, GYR_W;

struct ImuNoiseThreadOverride {
    double acc_n = -1.0;
    double acc_w = -1.0;
    double gyr_n = -1.0;
    double gyr_w = -1.0;
};
extern thread_local ImuNoiseThreadOverride g_tl_imu_noise;

inline double effectiveAccN() { return (g_tl_imu_noise.acc_n > 0.0) ? g_tl_imu_noise.acc_n : ACC_N.load(std::memory_order_relaxed); }
inline double effectiveAccW() { return (g_tl_imu_noise.acc_w > 0.0) ? g_tl_imu_noise.acc_w : ACC_W.load(std::memory_order_relaxed); }
inline double effectiveGyrN() { return (g_tl_imu_noise.gyr_n > 0.0) ? g_tl_imu_noise.gyr_n : GYR_N.load(std::memory_order_relaxed); }
inline double effectiveGyrW() { return (g_tl_imu_noise.gyr_w > 0.0) ? g_tl_imu_noise.gyr_w : GYR_W.load(std::memory_order_relaxed); }

struct ScopedImuNoiseOverride {
    ImuNoiseThreadOverride prev;
    ScopedImuNoiseOverride(double an, double aw, double gn, double gw) : prev(g_tl_imu_noise) {
        g_tl_imu_noise.acc_n = an;
        g_tl_imu_noise.acc_w = aw;
        g_tl_imu_noise.gyr_n = gn;
        g_tl_imu_noise.gyr_w = gw;
    }
    ~ScopedImuNoiseOverride() { g_tl_imu_noise = prev; }
};

extern std::vector<Eigen::Matrix3d> RIC;
extern std::vector<Eigen::Vector3d> TIC;
extern Eigen::Vector3d G;

extern double BIAS_ACC_THRESHOLD;
extern double BIAS_GYR_THRESHOLD;
extern double SOLVER_TIME;
extern int NUM_ITERATIONS;
extern std::string EX_CALIB_RESULT_PATH;
extern std::string VINS_RESULT_PATH;
extern std::string OUTPUT_FOLDER;
extern std::string IMU_TOPIC;
extern double TD;
extern int ESTIMATE_TD;
extern int ROLLING_SHUTTER;
extern int ROW, COL;
extern int NUM_OF_CAM;
extern int STEREO;
extern int USE_IMU;
extern int MULTIPLE_THREAD;
// pts_gt for debug purpose;
extern map<int, Eigen::Vector3d> pts_gt;

extern std::string IMAGE0_TOPIC, IMAGE1_TOPIC;
extern std::string FISHEYE_MASK;
extern std::vector<std::string> CAM_NAMES;
extern int MAX_CNT;
extern int MIN_DIST;
extern double F_THRESHOLD;
extern int SHOW_TRACK;
extern int FLOW_BACK;

void clearParameters();
void readParameters(std::string config_file);

enum SIZE_PARAMETERIZATION
{
    SIZE_POSE = 7,
    SIZE_SPEEDBIAS = 9,
    SIZE_FEATURE = 1
};

enum StateOrder
{
    O_P = 0,
    O_R = 3,
    O_V = 6,
    O_BA = 9,
    O_BG = 12
};

enum NoiseOrder
{
    O_AN = 0,
    O_GN = 3,
    O_AW = 6,
    O_GW = 9
};


//new codes
extern string extractor_weight_global_path; //path to load deep-learning feature extractor weight
extern string matcher_weight_global_path; //path to load deep-learning feature matcher weight
extern string extractor_weight_relative_path; //path to load deep-learning feature matcher weight
extern string matcher_weight_relative_path; //path to load deep-learning feature matcher weight
extern  double ransacReprojThreshold;
extern float MATCHER_THRESHOLD;

enum ExtractorType //deep-learning based feautre extractor type
{
    SUPERPOINT= 0,
    DISK = 1
};

enum DescriptorSize //deep-learning based feautre matcher type
{
    SUPERPOINT_SIZE= 256,
    DISK_SIZE = 128
};


