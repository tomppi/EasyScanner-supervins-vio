#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include <Eigen/Dense>
#include <Eigen/Geometry>

// Host C++17 verification suite for Phase 3A:
//  (a) WINDOW_SIZE == 15 builds, solves, and marginalizes (MARGIN_OLD + MARGIN_SECOND_NEW) cleanly
//      including 16-frame tracks touching all kMaxFeatureBlocks = 19 / kMaxFeatureVals = 109 slots.
//  (b) Parallel FastSchurLmSolver (num_threads = 2, 3, 4 with persistent worker pool) matches
//      single-threaded FastSchurLmSolver (num_threads = 1) to < 1e-10 on state updates and cost
//      across repeated solves and thread-count transitions.
//  (c) FeatureManager::triangulate() multi-view stereo+mono SVD significantly improves depth
//      accuracy over single-stereo-pair on both moving and stationary noisy observations, and
//      falls back cleanly to best single-stereo pair when a non-host view is corrupted.

#include "../../main/cpp/supervins/estimator/ros_stub.h"
#include "../../main/cpp/supervins/estimator/parameters.h"
#include "../../main/cpp/supervins/estimator/fast_schur_lm.h"
#include "../../main/cpp/supervins/estimator/feature_manager.h"
#include <PoseLib/robust.h>

// Define SuperVINS global parameters required by headers & feature_manager.cpp.
double FOCAL_LENGTH = 500.0;
double INIT_DEPTH = 5.0;
double MIN_PARALLAX = 10.0 / 500.0;
int ESTIMATE_EXTRINSIC = 1;
std::atomic<double> ACC_N{0.08}, ACC_W{0.0004};
std::atomic<double> GYR_N{0.004}, GYR_W{0.0002};
thread_local ImuNoiseThreadOverride g_tl_imu_noise{};
std::vector<Eigen::Matrix3d> RIC;
std::vector<Eigen::Vector3d> TIC;
Eigen::Vector3d G{0.0, 0.0, 9.81};
double BIAS_ACC_THRESHOLD = 0.1;
double BIAS_GYR_THRESHOLD = 0.1;
double SOLVER_TIME = 0.04;
int NUM_ITERATIONS = 10;
std::string EX_CALIB_RESULT_PATH;
std::string VINS_RESULT_PATH;
std::string OUTPUT_FOLDER;
std::string IMU_TOPIC;
double TD = 0.0;
int ESTIMATE_TD = 1;
int ROLLING_SHUTTER = 0;
int ROW = 480;
int COL = 640;
int NUM_OF_CAM = 2;
int STEREO = 1;
int USE_IMU = 1;
int MULTIPLE_THREAD = 0;
map<int, Eigen::Vector3d> pts_gt;
std::string IMAGE0_TOPIC, IMAGE1_TOPIC, FISHEYE_MASK;
std::vector<std::string> CAM_NAMES;
int MAX_CNT = 300;
int MIN_DIST = 20;
double F_THRESHOLD = 1.0;
int SHOW_TRACK = 0;
int FLOW_BACK = 1;
std::string extractor_weight_global_path;
std::string matcher_weight_global_path;
std::string extractor_weight_relative_path;
std::string matcher_weight_relative_path;
double ransacReprojThreshold = 3.0;
float MATCHER_THRESHOLD = 0.15f;

// Minimal destructor for MarginalizationInfo (matches marginalization_factor.cpp ownership).
MarginalizationInfo::~MarginalizationInfo() {
    for (auto it = parameter_block_data.begin(); it != parameter_block_data.end(); ++it) {
        delete[] it->second;
    }
    for (size_t i = 0; i < factors.size(); ++i) {
        delete factors[i];
    }
}

// Stubs for PoseLib functions referenced only by FeatureManager::solvePoseByPnP (not triangulate).
namespace poselib {
RansacStats ransac_pnp(const std::vector<Point2D> &, const std::vector<Point3D> &,
                       const RansacOptions &, CameraPose *, std::vector<char> *) {
    return RansacStats{};
}
BundleStats bundle_adjust(const std::vector<Point2D> &, const std::vector<Point3D> &,
                          CameraPose *, const BundleOptions &, const std::vector<double> &) {
    return BundleStats{};
}
}  // namespace poselib

// Static assertions for WINDOW_SIZE == 15 & FastSchurLmSolver dimensions.
static_assert(WINDOW_SIZE == 15, "WINDOW_SIZE must be raised to 15");
static_assert(NUM_OF_F >= 4500, "NUM_OF_F must support full 15-frame window");
static_assert(FastSchurLmSolver::kMaxFrames == 16, "kMaxFrames must be WINDOW_SIZE + 1 = 16");
static_assert(FastSchurLmSolver::kMaxFDim == 16 * 15 + 2 * 6 + 1, "kMaxFDim must be 253");
static_assert(FastSchurLmSolver::kMaxFeatureBlocks == 19, "kMaxFeatureBlocks must be 16 + 2 + 1 = 19");
static_assert(FastSchurLmSolver::kMaxFeatureVals == 109, "kMaxFeatureVals must be 16*6 + 2*6 + 1 = 109");

namespace {

struct SyntheticWindowProblem {
    static constexpr int N = FastSchurLmSolver::kMaxFrames;  // 16
    static constexpr int C = 2;

    // Ground truth
    Eigen::Vector3d P_gt[N];
    Eigen::Quaterniond Q_gt[N];
    Eigen::Matrix<double, 9, 1> SB_gt[N];
    Eigen::Vector3d tic_gt[C];
    Eigen::Quaterniond qic_gt[C];
    double td_gt = 0.002;
    std::vector<double> inv_dep_gt;

    // Perturbed initial guess
    double para_Pose_init[N][SIZE_POSE];
    double para_SpeedBias_init[N][SIZE_SPEEDBIAS];
    double para_Ex_Pose_init[C][SIZE_POSE];
    double td_init = 0.0;
    std::vector<double> inv_dep_init;

    struct FeatData {
        int host = 0;
        Eigen::Vector3d pts_i;
        Eigen::Vector2d vel_i;
        double td_i = 0.0;
        struct Mono { int j; Eigen::Vector3d pts_j; Eigen::Vector2d vel_j; double td_j; Eigen::Matrix2d W; };
        struct St2  { int j; Eigen::Vector3d pts_j; Eigen::Vector2d vel_j; double td_j; Eigen::Matrix2d W; };
        std::vector<Mono> monos;
        std::vector<St2> st2s;
        bool has_st1 = false;
        Eigen::Vector3d st1_pts;
        Eigen::Matrix2d st1_W = Eigen::Matrix2d::Identity();
        bool has_laser_host = false;
        double lh_inv_dep = 0.0, lh_sig = 0.05;
        bool has_laser_cross = false;
        int lc_j = 0;
        double lc_z = 0.0, lc_sig = 0.01;
    };
    struct SplatData {
        int w = 0;
        Eigen::Vector3d p_w;
        Eigen::Vector2d uv_norm;
        Eigen::Matrix2d W;
        double huber = 1.5;
    };

    std::vector<FeatData> feats;
    std::vector<SplatData> splats;
    std::vector<std::unique_ptr<IntegrationBase>> preints;

    void build(int num_features, int num_splats, uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<double> n01(0.0, 1.0);
        std::uniform_real_distribution<double> u01(0.0, 1.0);

        // Extrinsics: 15 mm baseline stereo rig (cam0=Wide, cam1=UW).
        tic_gt[0] = Eigen::Vector3d(0.01, -0.02, 0.005);
        qic_gt[0] = Eigen::Quaterniond(Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitZ())).normalized();
        tic_gt[1] = Eigen::Vector3d(0.025, -0.02, 0.005);  // 15 mm X baseline
        qic_gt[1] = Eigen::Quaterniond(Eigen::AngleAxisd(-0.015, Eigen::Vector3d::UnitY()) *
                                       Eigen::AngleAxisd(0.02, Eigen::Vector3d::UnitZ())).normalized();

        // Smooth 16-frame arc trajectory (0.033 s per frame, ~18 cm total travel + gentle yaw/pitch).
        const double dt_frame = 0.033;
        const int imu_steps = 10;
        const double dt_imu = dt_frame / imu_steps;
        const Eigen::Vector3d ba_true(0.04, -0.03, 0.02);
        const Eigen::Vector3d bg_true(-0.002, 0.003, -0.001);

        auto posAt = [](double t) {
            return Eigen::Vector3d(0.18 * std::sin(1.4 * t), 0.06 * std::cos(2.0 * t) - 0.06, 0.03 * std::sin(2.5 * t));
        };
        auto velAt = [](double t) {
            return Eigen::Vector3d(0.18 * 1.4 * std::cos(1.4 * t), -0.06 * 2.0 * std::sin(2.0 * t), 0.03 * 2.5 * std::cos(2.5 * t));
        };
        auto accAt = [](double t) {
            return Eigen::Vector3d(-0.18 * 1.4 * 1.4 * std::sin(1.4 * t),
                                   -0.06 * 2.0 * 2.0 * std::cos(2.0 * t),
                                   -0.03 * 2.5 * 2.5 * std::sin(2.5 * t));
        };
        auto rotAt = [](double t) {
            // Excite all 3 rotational axes cleanly so online extrinsics (ric/tic) and td are observable.
            Eigen::Matrix3d R =
                (Eigen::AngleAxisd(0.65 * t, Eigen::Vector3d::UnitZ()) *
                 Eigen::AngleAxisd(0.38 * std::sin(3.2 * t), Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(0.32 * std::cos(2.7 * t), Eigen::Vector3d::UnitX())).toRotationMatrix();
            return R;
        };

        for (int k = 0; k < N; ++k) {
            const double t = k * dt_frame;
            P_gt[k] = posAt(t);
            Q_gt[k] = Eigen::Quaterniond(rotAt(t)).normalized();
            SB_gt[k].segment<3>(0) = velAt(t);
            SB_gt[k].segment<3>(3) = ba_true;
            SB_gt[k].segment<3>(6) = bg_true;
        }

        // Build IMU preintegrations between consecutive frames 0..15.
        preints.clear();
        for (int k = 0; k < N - 1; ++k) {
            const double t0 = k * dt_frame;
            Eigen::Matrix3d R_prev = rotAt(t0);
            Eigen::Vector3d a0 = R_prev.transpose() * (accAt(t0) + G) + ba_true;
            Eigen::Matrix3d R_next0 = rotAt(t0 + 1e-4);
            Eigen::AngleAxisd aa0(R_prev.transpose() * R_next0);
            Eigen::Vector3d w0 = aa0.axis() * (aa0.angle() / 1e-4) + bg_true;

            auto pi = std::make_unique<IntegrationBase>(a0, w0, ba_true, bg_true);
            for (int s = 1; s <= imu_steps; ++s) {
                const double ts = t0 + s * dt_imu;
                const Eigen::Matrix3d Rs = rotAt(ts);
                const Eigen::Matrix3d R_prev_s = rotAt(ts - dt_imu);
                const Eigen::AngleAxisd aa(R_prev_s.transpose() * Rs);
                const Eigen::Vector3d ws = aa.axis() * (aa.angle() / dt_imu) + bg_true;
                const Eigen::Vector3d as = Rs.transpose() * (accAt(ts) + G) + ba_true;
                pi->push_back(dt_imu, as, ws);
            }
            preints.push_back(std::move(pi));
        }

        // Perturbed initial state: realistic smooth VIO drift + small noise (keep frame 0 anchored).
        for (int k = 0; k < N; ++k) {
            const double alpha = static_cast<double>(k) / static_cast<double>(N - 1);
            const Eigen::Vector3d drift_p = alpha * Eigen::Vector3d(0.004, -0.003, 0.002);
            const Eigen::Vector3d drift_r = alpha * Eigen::Vector3d(0.004, -0.005, 0.006);
            const double s_p = (k == 0) ? 0.0 : 0.0004;
            const double s_r = (k == 0) ? 0.0 : 0.0010;
            Eigen::Vector3d p = P_gt[k] + drift_p + Eigen::Vector3d(s_p * n01(rng), s_p * n01(rng), s_p * n01(rng));
            Eigen::Vector3d dr = drift_r + Eigen::Vector3d(s_r * n01(rng), s_r * n01(rng), s_r * n01(rng));
            Eigen::Quaterniond q = (Q_gt[k] * Utility::deltaQ(dr)).normalized();
            para_Pose_init[k][0] = p.x();
            para_Pose_init[k][1] = p.y();
            para_Pose_init[k][2] = p.z();
            para_Pose_init[k][3] = q.x();
            para_Pose_init[k][4] = q.y();
            para_Pose_init[k][5] = q.z();
            para_Pose_init[k][6] = q.w();

            Eigen::Matrix<double, 9, 1> sb = SB_gt[k];
            sb.segment<3>(0) += Eigen::Vector3d(0.005 * n01(rng), 0.005 * n01(rng), 0.005 * n01(rng));
            sb.segment<3>(3) += Eigen::Vector3d(0.008 * n01(rng), 0.008 * n01(rng), 0.008 * n01(rng));
            sb.segment<3>(6) += Eigen::Vector3d(0.0005 * n01(rng), 0.0005 * n01(rng), 0.0005 * n01(rng));
            std::memcpy(para_SpeedBias_init[k], sb.data(), 9 * sizeof(double));
        }
        for (int c = 0; c < C; ++c) {
            Eigen::Vector3d t = tic_gt[c] + Eigen::Vector3d(0.0005 * n01(rng), 0.0005 * n01(rng), 0.0005 * n01(rng));
            Eigen::Quaterniond q = (qic_gt[c] * Utility::deltaQ(Eigen::Vector3d(0.002 * n01(rng), 0.002 * n01(rng), 0.002 * n01(rng)))).normalized();
            para_Ex_Pose_init[c][0] = t.x();
            para_Ex_Pose_init[c][1] = t.y();
            para_Ex_Pose_init[c][2] = t.z();
            para_Ex_Pose_init[c][3] = q.x();
            para_Ex_Pose_init[c][4] = q.y();
            para_Ex_Pose_init[c][5] = q.z();
            para_Ex_Pose_init[c][6] = q.w();
        }
        td_init = td_gt + 0.0015;

        // Generate 3D landmarks and project into window frames with pixel noise + 5% outliers.
        feats.clear();
        inv_dep_gt.clear();
        inv_dep_init.clear();
        const double pix_noise = 0.45 / FOCAL_LENGTH;
        const Eigen::Matrix2d W_mono = (FOCAL_LENGTH / 1.5) * Eigen::Matrix2d::Identity();

        for (int f = 0; f < num_features; ++f) {
            FeatData fd;
            // First 40 features span the FULL 16-frame window (0..15) so every FeatureSchur slot
            // exercises all 16 poses + 2 extrinsics + td = 19 blocks / 109 values!
            int host = (f < 40) ? 0 : (f % (N - 2));
            int len = (f < 40) ? N : std::min(N - host, 3 + (f % (N - host)));
            fd.host = host;

            // Sample point in host cam0 frame at depth 0.30..1.50 m
            const double z0 = 0.30 + 1.20 * u01(rng);
            const double x0 = (u01(rng) - 0.5) * 0.9 * z0;
            const double y0 = (u01(rng) - 0.5) * 0.7 * z0;
            const Eigen::Vector3d p_c0_host(x0, y0, z0);
            const Eigen::Vector3d p_w = Q_gt[host] * (qic_gt[0] * p_c0_host + tic_gt[0]) + P_gt[host];

            fd.pts_i = Eigen::Vector3d(x0 / z0, y0 / z0, 1.0);
            fd.vel_i = Eigen::Vector2d(0.05 * n01(rng), 0.05 * n01(rng));
            fd.td_i = td_gt;

            const double true_inv = 1.0 / z0;
            inv_dep_gt.push_back(true_inv);
            inv_dep_init.push_back(std::max(0.2, true_inv * (1.0 + 0.08 * n01(rng))));

            // Rotated anisotropic 2x2 stereo RaCo sqrt-info per feature (tests full off-diagonal W!)
            const double ang_st = 0.37 * f;
            const double cs = std::cos(ang_st), sn = std::sin(ang_st);
            const double w_st_a = FOCAL_LENGTH / 1.35;
            const double w_st_b = FOCAL_LENGTH / 3.20;
            Eigen::Matrix2d W_st_aniso;
            W_st_aniso(0, 0) = w_st_a * cs * cs + w_st_b * sn * sn;
            W_st_aniso(0, 1) = (w_st_a - w_st_b) * cs * sn;
            W_st_aniso(1, 0) = W_st_aniso(0, 1);
            W_st_aniso(1, 1) = w_st_a * sn * sn + w_st_b * cs * cs;

            // Same-frame stereo on host
            if (f % 3 != 2) {
                const Eigen::Vector3d p_c1 = qic_gt[1].inverse() * (qic_gt[0] * p_c0_host + tic_gt[0] - tic_gt[1]);
                if (p_c1.z() > 0.1) {
                    fd.has_st1 = true;
                    fd.st1_pts = Eigen::Vector3d(
                        p_c1.x() / p_c1.z() + pix_noise * n01(rng),
                        p_c1.y() / p_c1.z() + pix_noise * n01(rng),
                        1.0);
                    fd.st1_W = W_st_aniso;
                }
            }

            // Multi-frame mono + stereo2 observations
            for (int k = 1; k < len; ++k) {
                const int j = host + k;
                const Eigen::Vector3d p_imu_j = Q_gt[j].inverse() * (p_w - P_gt[j]);
                const Eigen::Vector3d p_c0_j = qic_gt[0].inverse() * (p_imu_j - tic_gt[0]);
                if (p_c0_j.z() <= 0.1) continue;
                const bool is_outlier = (u01(rng) < 0.05);
                const double noise_sc = is_outlier ? 8.0 : 1.0;

                FeatData::Mono m;
                m.j = j;
                m.pts_j = Eigen::Vector3d(
                    p_c0_j.x() / p_c0_j.z() + noise_sc * pix_noise * n01(rng),
                    p_c0_j.y() / p_c0_j.z() + noise_sc * pix_noise * n01(rng),
                    1.0);
                m.vel_j = Eigen::Vector2d(0.05 * n01(rng), 0.05 * n01(rng));
                m.td_j = td_gt;
                m.W = W_mono;
                fd.monos.push_back(m);

                if ((f + k) % 2 == 0) {
                    const Eigen::Vector3d p_c1_j = qic_gt[1].inverse() * (p_imu_j - tic_gt[1]);
                    if (p_c1_j.z() > 0.1) {
                        FeatData::St2 s2;
                        s2.j = j;
                        s2.pts_j = Eigen::Vector3d(
                            p_c1_j.x() / p_c1_j.z() + noise_sc * pix_noise * n01(rng),
                            p_c1_j.y() / p_c1_j.z() + noise_sc * pix_noise * n01(rng),
                            1.0);
                        s2.vel_j = Eigen::Vector2d(0.05 * n01(rng), 0.05 * n01(rng));
                        s2.td_j = td_gt;
                        s2.W = W_st_aniso;
                        fd.st2s.push_back(s2);
                    }
                }
            }

            // Laser host + cross factors on ~1/3 of features
            if (f % 3 == 0) {
                fd.has_laser_host = true;
                fd.lh_inv_dep = true_inv + 0.015 * n01(rng);
                fd.lh_sig = 0.025 * true_inv;
            }
            if (f % 4 == 0 && len >= 3) {
                const int j_lc = host + len - 1;
                const Eigen::Vector3d p_cj = qic_gt[0].inverse() * (Q_gt[j_lc].inverse() * (p_w - P_gt[j_lc]) - tic_gt[0]);
                if (p_cj.z() > 0.1) {
                    fd.has_laser_cross = true;
                    fd.lc_j = j_lc;
                    fd.lc_z = p_cj.z() + 0.004 * n01(rng);
                    fd.lc_sig = 0.008;
                }
            }

            feats.push_back(std::move(fd));
        }

        // Generate 2-world splat local-map factors across all 16 frames
        splats.clear();
        for (int s = 0; s < num_splats; ++s) {
            const int w = s % N;
            const double z = 0.35 + 1.0 * u01(rng);
            const Eigen::Vector3d pc((u01(rng) - 0.5) * 0.8 * z, (u01(rng) - 0.5) * 0.6 * z, z);
            const Eigen::Vector3d pw = Q_gt[w] * (qic_gt[0] * pc + tic_gt[0]) + P_gt[w];
            SplatData sp;
            sp.w = w;
            sp.p_w = pw;
            const bool is_out = (u01(rng) < 0.06);
            const double ns = is_out ? 6.0 : 1.0;
            sp.uv_norm = Eigen::Vector2d(pc.x() / pc.z() + ns * pix_noise * n01(rng),
                                         pc.y() / pc.z() + ns * pix_noise * n01(rng));
            sp.W = (FOCAL_LENGTH / 1.65) * Eigen::Matrix2d::Identity();
            sp.huber = 1.5;
            splats.push_back(sp);
        }
    }

    void populateSolver(
        FastSchurLmSolver &solver,
        double para_Pose[N][SIZE_POSE],
        double para_SpeedBias[N][SIZE_SPEEDBIAS],
        double para_Ex_Pose[C][SIZE_POSE],
        double &td_val,
        double para_Feature[][SIZE_FEATURE],
        bool est_ex,
        bool est_td,
        const MarginalizationInfo *marg_info = nullptr,
        const std::vector<double *> *marg_blocks = nullptr,
        double para_Td[1][1] = nullptr) const {
        std::memcpy(para_Pose, para_Pose_init, sizeof(para_Pose_init));
        std::memcpy(para_SpeedBias, para_SpeedBias_init, sizeof(para_SpeedBias_init));
        std::memcpy(para_Ex_Pose, para_Ex_Pose_init, sizeof(para_Ex_Pose_init));
        td_val = td_init;
        for (size_t f = 0; f < inv_dep_init.size(); ++f) {
            para_Feature[f][0] = inv_dep_init[f];
        }

        solver.reset(N, C, /*use_imu=*/true, est_ex, est_td);
        solver.setInitialState(para_Pose, para_SpeedBias, para_Ex_Pose, td_val);
        solver.setVisualSqrtInfo(
            (FOCAL_LENGTH / 1.8) * Eigen::Matrix2d::Identity(),
            (FOCAL_LENGTH / 1.8) * Eigen::Matrix2d::Identity(),
            1.0);
        if (marg_info && marg_blocks && para_Td) {
            solver.setMarginalizationPrior(marg_info, *marg_blocks, para_Pose, para_SpeedBias, para_Ex_Pose, para_Td);
        }
        solver.setAccelBiasPrior(Eigen::Vector3d(0.03, -0.02, 0.01), 0.35);
        solver.setGyroBiasPrior(Eigen::Vector3d(-0.004, 0.003, 0.010), 0.015);

        for (int k = 0; k < N - 1; ++k) {
            solver.addImuFactor(k, k + 1, preints[k].get());
        }
        solver.addZuptPoseDispFactor(0, 1, 0.05, 1.5);
        solver.addZuptVelocityFactor(0, 0.08, 1.5);

        for (size_t f = 0; f < feats.size(); ++f) {
            const auto &fd = feats[f];
            const int idx = solver.beginFeature(fd.host, fd.pts_i, fd.vel_i, fd.td_i, para_Feature[f][0]);
            for (const auto &m : fd.monos) {
                solver.addMonoObs(idx, m.j, m.pts_j, m.vel_j, m.td_j, m.W);
            }
            for (const auto &s2 : fd.st2s) {
                solver.addStereo2Obs(idx, s2.j, s2.pts_j, s2.vel_j, s2.td_j, s2.W);
            }
            if (fd.has_st1) {
                solver.addStereo1Obs(idx, fd.st1_pts, fd.st1_W);
            }
            if (fd.has_laser_host) {
                solver.addLaserHostFactor(idx, fd.lh_inv_dep, fd.lh_sig, 1.25);
            }
            if (fd.has_laser_cross) {
                solver.addLaserCrossFactor(idx, fd.lc_j, fd.lc_z, fd.lc_sig, 1.25);
            }
        }
        for (const auto &sp : splats) {
            solver.addSplatFactor(sp.w, sp.p_w, sp.uv_norm, sp.W, sp.huber);
        }
    }
};

struct SolveSnapshot {
    static constexpr int N = FastSchurLmSolver::kMaxFrames;
    static constexpr int C = 2;
    double pose[N][SIZE_POSE];
    double sb[N][SIZE_SPEEDBIAS];
    double ex[C][SIZE_POSE];
    double td = 0.0;
    std::vector<double> feat;
    FastSchurLmSolver::Summary summary;
};

double compareSnapshots(const SolveSnapshot &a, const SolveSnapshot &b, double &cost_diff_out) {
    double max_diff = 0.0;
    for (int i = 0; i < SolveSnapshot::N; ++i) {
        for (int k = 0; k < SIZE_POSE; ++k)
            max_diff = std::max(max_diff, std::fabs(a.pose[i][k] - b.pose[i][k]));
        for (int k = 0; k < SIZE_SPEEDBIAS; ++k)
            max_diff = std::max(max_diff, std::fabs(a.sb[i][k] - b.sb[i][k]));
    }
    for (int c = 0; c < SolveSnapshot::C; ++c) {
        for (int k = 0; k < SIZE_POSE; ++k)
            max_diff = std::max(max_diff, std::fabs(a.ex[c][k] - b.ex[c][k]));
    }
    max_diff = std::max(max_diff, std::fabs(a.td - b.td));
    assert(a.feat.size() == b.feat.size());
    for (size_t f = 0; f < a.feat.size(); ++f) {
        max_diff = std::max(max_diff, std::fabs(a.feat[f] - b.feat[f]));
    }
    cost_diff_out = std::fabs(a.summary.final_cost - b.summary.final_cost);
    return max_diff;
}

void testParallelParityAndWindow15() {
    std::printf("[Test 1 & 2] WINDOW_SIZE=15 + FastSchurLmSolver Parallel Parity (1/2/3/4 threads)...\n");
    constexpr int kNumFeats = 360;
    constexpr int kNumSplats = 240;
    SyntheticWindowProblem prob;
    prob.build(kNumFeats, kNumSplats, /*seed=*/20260416u);

    auto runOne = [&](FastSchurLmSolver &solver, int threads, bool est_ex, bool est_td,
                      const MarginalizationInfo *marg_in = nullptr,
                      const std::vector<double *> *marg_blks = nullptr) -> SolveSnapshot {
        SolveSnapshot snap;
        double para_Feat[kNumFeats][SIZE_FEATURE];
        double para_Td[1][1] = {{prob.td_init}};
        prob.populateSolver(solver, snap.pose, snap.sb, snap.ex, snap.td, para_Feat,
                            est_ex, est_td, marg_in, marg_blks, para_Td);
        FastSchurLmSolver::Options opt;
        opt.max_iterations = 10;
        opt.max_time_sec = 5.0;  // avoid wall-clock early exit variance
        opt.num_threads = threads;
        snap.summary = solver.solve(opt);
        solver.writeBackState(snap.pose, snap.sb, snap.ex, snap.td, para_Feat);
        snap.feat.resize(kNumFeats);
        for (int f = 0; f < kNumFeats; ++f) snap.feat[f] = para_Feat[f][0];
        return snap;
    };

    // 1) Serial reference solve (16 frames, est_ex=true, est_td=true -> full 253-dim F-block + 19-block features!)
    FastSchurLmSolver serial_solver;
    const SolveSnapshot ref = runOne(serial_solver, 1, true, true);
    assert(ref.summary.threads_used == 1);
    assert(ref.summary.e_blocks == kNumFeats);
    assert(ref.summary.num_eff_params == FastSchurLmSolver::kMaxFDim + kNumFeats);
    assert(ref.summary.final_cost < ref.summary.initial_cost * 0.25);
    std::printf("  Serial (1T): init_cost=%.4f -> final_cost=%.4f ok=%d fail=%d peff=%d (%.2f ms)\n",
                ref.summary.initial_cost, ref.summary.final_cost,
                ref.summary.ok_steps, ref.summary.fail_steps, ref.summary.num_eff_params, ref.summary.total_ms);

    // 2) Persistent parallel solver tested across 4 -> 2 -> 3 -> 1 -> 4 -> 4 transitions
    FastSchurLmSolver par_solver;
    const int seq[] = {4, 2, 3, 1, 4, 4};
    for (int t : seq) {
        const SolveSnapshot cur = runOne(par_solver, t, true, true);
        assert(cur.summary.threads_used == t);
        assert(cur.summary.ok_steps == ref.summary.ok_steps);
        double cost_diff = 0.0;
        const double max_state_diff = compareSnapshots(ref, cur, cost_diff);
        const double rel_cost_diff = cost_diff / std::max(1.0, ref.summary.final_cost);
        std::printf("  Parallel (%dT): final_cost=%.6f max_state_diff=%.3e cost_diff=%.3e (rel=%.3e) (%.2f ms)\n",
                    t, cur.summary.final_cost, max_state_diff, cost_diff, rel_cost_diff, cur.summary.total_ms);
        assert(max_state_diff < 1e-9);
        assert(cost_diff < 1e-10);
        assert(rel_cost_diff < 1e-11);
    }

    // 3) Test fixed extrinsics & fixed td mode (tail_len == 0 path in zeroVisHessian/reduceVisHessian!)
    const SolveSnapshot ref_fix = runOne(serial_solver, 1, false, false);
    const SolveSnapshot par_fix = runOne(par_solver, 4, false, false);
    double cost_diff_fix = 0.0;
    const double state_diff_fix = compareSnapshots(ref_fix, par_fix, cost_diff_fix);
    std::printf("  Fixed-Ex/Td (4T vs 1T): max_state_diff=%.3e cost_diff=%.3e\n", state_diff_fix, cost_diff_fix);
    assert(par_fix.summary.threads_used == 4);
    assert(state_diff_fix < 1e-10);
    assert(cost_diff_fix < 1e-10);

    // 4) Test MARGIN_OLD and MARGIN_SECOND_NEW on WINDOW_SIZE=15 (including 16-frame tracks on host=0!)
    {
        double pP[SyntheticWindowProblem::N][SIZE_POSE];
        double pSB[SyntheticWindowProblem::N][SIZE_SPEEDBIAS];
        double pEx[2][SIZE_POSE];
        double pTd[1][1] = {{prob.td_init}};
        double pF[kNumFeats][SIZE_FEATURE];
        prob.populateSolver(par_solver, pP, pSB, pEx, pTd[0][0], pF, true, true);
        FastSchurLmSolver::Options opt;
        opt.max_iterations = 8;
        opt.max_time_sec = 5.0;
        opt.num_threads = 4;
        auto sum = par_solver.solve(opt);
        assert(sum.term != FastSchurLmSolver::TERM_FAILURE);
        par_solver.writeBackState(pP, pSB, pEx, pTd[0][0], pF);

        auto marg_old = std::make_unique<MarginalizationInfo>();
        auto keep_old = par_solver.marginalizeOld(
            pP, pSB, pEx, pTd, pF, /*zupt_active=*/true, 0.08, 0.05, marg_old.get());
        assert(marg_old->valid);
        assert(marg_old->n > 0);
        assert(!keep_old.empty());
        assert(marg_old->linearized_jacobians.allFinite());
        assert(marg_old->linearized_residuals.allFinite());
        std::printf("  MARGIN_OLD (W=15): m=%d n=%d kept_blocks=%zu\n",
                    marg_old->m, marg_old->n, keep_old.size());

        // Build matching unshifted parameter block pointers for the solved state so x0 matches pP
        // (simulating the post-slideWindow state where the prior is linearized around the current window).
        std::vector<double *> keep_at_current;
        keep_at_current.reserve(keep_old.size());
        for (double *ptr : keep_old) {
            bool mapped = false;
            for (int i = 0; i < SyntheticWindowProblem::N - 1; ++i) {
                if (ptr == pP[i]) { keep_at_current.push_back(pP[i + 1]); mapped = true; break; }
                if (ptr == pSB[i]) { keep_at_current.push_back(pSB[i + 1]); mapped = true; break; }
            }
            if (!mapped) keep_at_current.push_back(ptr);
        }

        // Solve again WITH the marginalization prior actively bound to pP/pSB/pEx/pTd,
        // verifying 4T == 1T parity with an active marginalization prior!
        auto runWithPrior = [&](FastSchurLmSolver &s, int threads) -> SolveSnapshot {
            SolveSnapshot out;
            double pF_local[kNumFeats][SIZE_FEATURE];
            prob.populateSolver(s, pP, pSB, pEx, pTd[0][0], pF_local, true, true,
                                marg_old.get(), &keep_at_current, pTd);
            FastSchurLmSolver::Options o2;
            o2.max_iterations = 10;
            o2.max_time_sec = 5.0;
            o2.num_threads = threads;
            out.summary = s.solve(o2);
            s.writeBackState(pP, pSB, pEx, pTd[0][0], pF_local);
            std::memcpy(out.pose, pP, sizeof(out.pose));
            std::memcpy(out.sb, pSB, sizeof(out.sb));
            std::memcpy(out.ex, pEx, sizeof(out.ex));
            out.td = pTd[0][0];
            out.feat.resize(kNumFeats);
            for (int f = 0; f < kNumFeats; ++f) out.feat[f] = pF_local[f][0];
            return out;
        };
        const SolveSnapshot ref_m = runWithPrior(serial_solver, 1);
        const SolveSnapshot par_m = runWithPrior(par_solver, 4);
        double cost_diff_m = 0.0;
        const double state_diff_m = compareSnapshots(ref_m, par_m, cost_diff_m);
        std::printf("  With Active Marg Prior (4T vs 1T): final_cost=%.6f max_state_diff=%.3e cost_diff=%.3e\n",
                    par_m.summary.final_cost, state_diff_m, cost_diff_m);
        assert(par_m.summary.threads_used == 4);
        assert(state_diff_m < 1e-9);
        assert(cost_diff_m < 1e-9);

        // Also test MARGIN_SECOND_NEW dropping WINDOW_SIZE - 1 (slot 14)!
        // Note: re-populate prior with keep_at_current (which includes slot 14 = WINDOW_SIZE - 1).
        auto marg_sn = std::make_unique<MarginalizationInfo>();
        auto keep_sn = par_solver.marginalizeSecondNew(
            pP, pSB, pEx, pTd, pF, WINDOW_SIZE - 1, marg_sn.get());
        assert(marg_sn->valid);
        assert(marg_sn->n == marg_old->n - 6);
        assert(marg_sn->linearized_jacobians.allFinite());
        std::printf("  MARGIN_SECOND_NEW (W=15, drop=%d): m=%d n=%d kept_blocks=%zu\n",
                    WINDOW_SIZE - 1, marg_sn->m, marg_sn->n, keep_sn.size());
    }

    // 5) Below-threshold check (< 48 features, < 64 splats -> stays single-threaded)
    {
        SyntheticWindowProblem small_prob;
        small_prob.build(20, 12, /*seed=*/99u);
        double pP[SyntheticWindowProblem::N][SIZE_POSE];
        double pSB[SyntheticWindowProblem::N][SIZE_SPEEDBIAS];
        double pEx[2][SIZE_POSE];
        double td_v = 0.0;
        double pF[20][SIZE_FEATURE];
        small_prob.populateSolver(par_solver, pP, pSB, pEx, td_v, pF, false, false);
        FastSchurLmSolver::Options opt;
        opt.num_threads = 4;
        auto sum = par_solver.solve(opt);
        assert(sum.threads_used == 1);
    }

    std::printf("  PASS: WINDOW_SIZE=15 & Parallel FastSchurLmSolver Parity!\n");
}

void testMultiViewStereoSvdTriangulation() {
    std::printf("[Test 3] Multi-view Stereo+Mono SVD Triangulation vs Single-Stereo Pair...\n");
    STEREO = 1;
    NUM_OF_CAM = 2;
    ROLLING_SHUTTER = 0;
    FOCAL_LENGTH = 500.0;

    constexpr int N = WINDOW_SIZE + 1;  // 16
    Eigen::Vector3d tic[2] = {
        Eigen::Vector3d(0.0, 0.0, 0.0),
        Eigen::Vector3d(0.015, 0.0, 0.0)  // 15 mm stereo baseline
    };
    Eigen::Matrix3d ric[2] = {
        Eigen::Matrix3d::Identity(),
        Eigen::Matrix3d::Identity()
    };

    std::mt19937 rng(424242u);
    std::normal_distribution<double> n01(0.0, 1.0);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    const double pix_sigma = 0.6 / FOCAL_LENGTH;  // 0.6 px noise

    // --- Part A: Moving 16-frame trajectory (12 cm lateral arc) with stereo + mono observations ---
    {
        Eigen::Vector3d Ps[N];
        Eigen::Matrix3d Rs[N];
        for (int k = 0; k < N; ++k) {
            const double alpha = static_cast<double>(k) / static_cast<double>(N - 1);
            Ps[k] = Eigen::Vector3d(0.12 * alpha, 0.03 * std::sin(alpha * 3.14), -0.02 * alpha);
            Rs[k] = (Eigen::AngleAxisd(0.15 * alpha, Eigen::Vector3d::UnitY()) *
                     Eigen::AngleAxisd(-0.05 * alpha, Eigen::Vector3d::UnitX())).toRotationMatrix();
        }

        FeatureManager fm(Rs);
        fm.setRic(ric);

        constexpr int kTrials = 200;
        std::vector<double> true_depths;
        std::vector<double> single_stereo_errs;
        std::vector<double> multiview_errs;
        true_depths.reserve(kTrials);

        for (int i = 0; i < kTrials; ++i) {
            const double z0 = 0.28 + 0.55 * u01(rng);
            const double x0 = (u01(rng) - 0.5) * 0.6 * z0;
            const double y0 = (u01(rng) - 0.5) * 0.5 * z0;
            const Eigen::Vector3d p_host(x0, y0, z0);
            const Eigen::Vector3d p_w = Rs[0] * (ric[0] * p_host + tic[0]) + Ps[0];
            true_depths.push_back(z0);

            FeaturePerId fid(i, /*start_frame=*/0);
            for (int k = 0; k < N; ++k) {
                const Eigen::Vector3d pc0 = ric[0].transpose() * (Rs[k].transpose() * (p_w - Ps[k]) - tic[0]);
                Eigen::Matrix<double, 10, 1> obs0;
                obs0 << pc0.x() / pc0.z() + pix_sigma * n01(rng),
                        pc0.y() / pc0.z() + pix_sigma * n01(rng),
                        1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                FeaturePerFrame fpf(obs0, 0.0);

                // Every other frame has stereo observation (mixing stereo + mono across the window!)
                if (k % 2 == 0) {
                    const Eigen::Vector3d pc1 = ric[1].transpose() * (Rs[k].transpose() * (p_w - Ps[k]) - tic[1]);
                    Eigen::Matrix<double, 10, 1> obs1;
                    obs1 << pc1.x() / pc1.z() + pix_sigma * n01(rng),
                            pc1.y() / pc1.z() + pix_sigma * n01(rng),
                            1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                    fpf.rightObservation(obs1);
                }
                fid.feature_per_frame.push_back(fpf);
            }

            // Reference single-stereo-pair triangulation on frame 0 (old behavior).
            Eigen::Matrix<double, 3, 4> P0, P1;
            const Eigen::Matrix3d R_cw0 = (Rs[0] * ric[0]).transpose();
            const Eigen::Vector3d t_cw0 = -R_cw0 * (Ps[0] + Rs[0] * tic[0]);
            const Eigen::Matrix3d R_cw1 = (Rs[0] * ric[1]).transpose();
            const Eigen::Vector3d t_cw1 = -R_cw1 * (Ps[0] + Rs[0] * tic[1]);
            P0.leftCols<3>() = R_cw0; P0.rightCols<1>() = t_cw0;
            P1.leftCols<3>() = R_cw1; P1.rightCols<1>() = t_cw1;
            Eigen::Vector2d pt0 = fid.feature_per_frame[0].point.head<2>();
            Eigen::Vector2d pt1 = fid.feature_per_frame[0].pointRight.head<2>();
            Eigen::Vector3d p3d_single;
            fm.triangulatePoint(P0, P1, pt0, pt1, p3d_single);
            const double d_single = (R_cw0 * (p3d_single - (Ps[0] + Rs[0] * tic[0]))).z();
            single_stereo_errs.push_back(std::fabs(d_single - z0));

            fm.feature.push_back(std::move(fid));
        }

        fm.triangulate(WINDOW_SIZE, Ps, Rs, tic, ric, 0.0);

        double sq_single = 0.0, sq_multi = 0.0;
        int idx = 0;
        for (const auto &f : fm.feature) {
            assert(f.estimated_depth > 0.08 && f.estimated_depth < 20.0);
            const double em = std::fabs(f.estimated_depth - true_depths[idx]);
            multiview_errs.push_back(em);
            sq_multi += em * em;
            sq_single += single_stereo_errs[idx] * single_stereo_errs[idx];
            ++idx;
        }
        const double rms_single_mm = std::sqrt(sq_single / kTrials) * 1000.0;
        const double rms_multi_mm = std::sqrt(sq_multi / kTrials) * 1000.0;
        std::printf("  Moving 16-frame stereo+mono: single-pair RMS=%.2f mm vs multi-view SVD RMS=%.2f mm (%.1fx better)\n",
                    rms_single_mm, rms_multi_mm, rms_single_mm / std::max(1e-6, rms_multi_mm));
        assert(rms_multi_mm < rms_single_mm * 0.35);
    }

    // --- Part B: Stationary camera (0 mm motion baseline!) across 10 stereo frames ---
    {
        Eigen::Vector3d Ps[N];
        Eigen::Matrix3d Rs[N];
        for (int k = 0; k < N; ++k) {
            Ps[k].setZero();
            Rs[k].setIdentity();
        }
        FeatureManager fm(Rs);
        fm.setRic(ric);

        constexpr int kTrials = 150;
        double sq_single = 0.0, sq_multi = 0.0;
        std::vector<double> true_depths;
        for (int i = 0; i < kTrials; ++i) {
            const double z0 = 0.35 + 0.35 * u01(rng);
            const Eigen::Vector3d p_w((u01(rng) - 0.5) * 0.5 * z0, (u01(rng) - 0.5) * 0.4 * z0, z0);
            true_depths.push_back(z0);

            FeaturePerId fid(i, 0);
            for (int k = 0; k < 10; ++k) {
                Eigen::Matrix<double, 10, 1> obs0, obs1;
                obs0 << p_w.x() / p_w.z() + pix_sigma * n01(rng),
                        p_w.y() / p_w.z() + pix_sigma * n01(rng),
                        1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                const Eigen::Vector3d pc1 = p_w - tic[1];
                obs1 << pc1.x() / pc1.z() + pix_sigma * n01(rng),
                        pc1.y() / pc1.z() + pix_sigma * n01(rng),
                        1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                FeaturePerFrame fpf(obs0, 0.0);
                fpf.rightObservation(obs1);
                fid.feature_per_frame.push_back(fpf);
            }
            Eigen::Matrix<double, 3, 4> P0, P1;
            P0.leftCols<3>().setIdentity(); P0.rightCols<1>().setZero();
            P1.leftCols<3>().setIdentity(); P1.rightCols<1>() = -tic[1];
            Eigen::Vector2d pt0 = fid.feature_per_frame[0].point.head<2>();
            Eigen::Vector2d pt1 = fid.feature_per_frame[0].pointRight.head<2>();
            Eigen::Vector3d p3d_s;
            fm.triangulatePoint(P0, P1, pt0, pt1, p3d_s);
            const double es = p3d_s.z() - z0;
            sq_single += es * es;

            fm.feature.push_back(std::move(fid));
        }

        fm.triangulate(WINDOW_SIZE, Ps, Rs, tic, ric, 0.0);
        int idx = 0;
        for (const auto &f : fm.feature) {
            assert(f.estimated_depth > 0.08 && f.estimated_depth < 20.0);
            const double em = f.estimated_depth - true_depths[idx++];
            sq_multi += em * em;
        }
        const double rms_single_mm = std::sqrt(sq_single / kTrials) * 1000.0;
        const double rms_multi_mm = std::sqrt(sq_multi / kTrials) * 1000.0;
        std::printf("  Stationary 10-frame stereo: single-pair RMS=%.2f mm vs multi-view SVD RMS=%.2f mm (%.2fx better)\n",
                    rms_single_mm, rms_multi_mm, rms_single_mm / std::max(1e-6, rms_multi_mm));
        assert(rms_multi_mm < rms_single_mm * 0.55);
    }

    // --- Part C: Outlier view (> 12 px reproj error) triggers clean fallback to best single-stereo pair ---
    {
        Eigen::Vector3d Ps[N];
        Eigen::Matrix3d Rs[N];
        for (int k = 0; k < N; ++k) {
            Ps[k] = Eigen::Vector3d(0.01 * k, 0.0, 0.0);
            Rs[k].setIdentity();
        }
        FeatureManager fm(Rs);
        fm.setRic(ric);

        const Eigen::Vector3d p_w(0.05, -0.04, 0.45);
        FeaturePerId fid(999, 0);
        for (int k = 0; k < 4; ++k) {
            const Eigen::Vector3d pc0 = p_w - Ps[k];
            const Eigen::Vector3d pc1 = p_w - Ps[k] - tic[1];
            Eigen::Matrix<double, 10, 1> obs0, obs1;
            const double corrupt = (k == 2) ? (45.0 / FOCAL_LENGTH) : 0.0;  // 45 px outlier on frame 2!
            obs0 << pc0.x() / pc0.z() + corrupt, pc0.y() / pc0.z() - corrupt,
                    1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
            obs1 << pc1.x() / pc1.z(), pc1.y() / pc1.z(),
                    1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
            FeaturePerFrame fpf(obs0, 0.0);
            if (k == 0 || k == 3) fpf.rightObservation(obs1);
            fid.feature_per_frame.push_back(fpf);
        }
        fm.feature.push_back(std::move(fid));
        fm.triangulate(WINDOW_SIZE, Ps, Rs, tic, ric, 0.0);
        const double d_fb = fm.feature.front().estimated_depth;
        std::printf("  Outlier-view fallback: estimated_depth=%.4f m (true=0.4500 m)\n", d_fb);
        assert(std::fabs(d_fb - 0.45) < 0.005);
    }

    // --- Part D: Anisotropic RaCo covariance weighting protects triangulation from high-cov X-axis jitter ---
    {
        Eigen::Vector3d Ps[N];
        Eigen::Matrix3d Rs[N];
        for (int k = 0; k < N; ++k) {
            Ps[k] = Eigen::Vector3d(0.012 * k, 0.0, 0.0);
            Rs[k].setIdentity();
        }
        FeatureManager fm_aniso(Rs), fm_iso(Rs);
        fm_aniso.setRic(ric);
        fm_iso.setRic(ric);

        constexpr int kTrials = 100;
        double sq_aniso = 0.0, sq_iso = 0.0;
        std::vector<double> true_z;
        for (int i = 0; i < kTrials; ++i) {
            const double z0 = 0.40 + 0.30 * u01(rng);
            const Eigen::Vector3d p_w((u01(rng) - 0.5) * 0.3 * z0, (u01(rng) - 0.5) * 0.3 * z0, z0);
            true_z.push_back(z0);
            FeaturePerId fid_a(i, 0), fid_i(i, 0);
            for (int k = 0; k < 6; ++k) {
                const Eigen::Vector3d pc0 = p_w - Ps[k];
                const Eigen::Vector3d pc1 = p_w - Ps[k] - tic[1];
                // Frames 2..5 suffer strong horizontal-edge jitter (4.0 px along X, 0.4 px along Y);
                // frames 0..1 are crisp corners (0.4 px isotropic).
                const bool noisy_x = (k >= 2);
                const double ex = (noisy_x ? 4.0 : 0.4) / FOCAL_LENGTH * n01(rng);
                const double ey = 0.4 / FOCAL_LENGTH * n01(rng);
                const double ex1 = (noisy_x ? 4.0 : 0.4) / FOCAL_LENGTH * n01(rng);
                const double ey1 = 0.4 / FOCAL_LENGTH * n01(rng);
                const double sxx = noisy_x ? 16.0 : 0.36;
                const double syy = 0.36;

                Eigen::Matrix<double, 10, 1> o0_a, o1_a, o0_i, o1_i;
                o0_a << pc0.x() / pc0.z() + ex, pc0.y() / pc0.z() + ey, 1.0, 320.0, 240.0, 0.0, 0.0, sxx, 0.0, syy;
                o1_a << pc1.x() / pc1.z() + ex1, pc1.y() / pc1.z() + ey1, 1.0, 320.0, 240.0, 0.0, 0.0, sxx, 0.0, syy;
                o0_i << pc0.x() / pc0.z() + ex, pc0.y() / pc0.z() + ey, 1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                o1_i << pc1.x() / pc1.z() + ex1, pc1.y() / pc1.z() + ey1, 1.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0;
                FeaturePerFrame fa(o0_a, 0.0), fi(o0_i, 0.0);
                fa.rightObservation(o1_a);
                fi.rightObservation(o1_i);
                fid_a.feature_per_frame.push_back(fa);
                fid_i.feature_per_frame.push_back(fi);
            }
            fm_aniso.feature.push_back(std::move(fid_a));
            fm_iso.feature.push_back(std::move(fid_i));
        }
        fm_aniso.triangulate(WINDOW_SIZE, Ps, Rs, tic, ric, 0.0);
        fm_iso.triangulate(WINDOW_SIZE, Ps, Rs, tic, ric, 0.0);
        auto ita = fm_aniso.feature.begin();
        auto iti = fm_iso.feature.begin();
        for (int i = 0; i < kTrials; ++i, ++ita, ++iti) {
            assert(ita->estimated_depth > 0.08 && iti->estimated_depth > 0.08);
            const double ea = ita->estimated_depth - true_z[i];
            const double ei = iti->estimated_depth - true_z[i];
            sq_aniso += ea * ea;
            sq_iso += ei * ei;
        }
        const double rms_a_mm = std::sqrt(sq_aniso / kTrials) * 1000.0;
        const double rms_i_mm = std::sqrt(sq_iso / kTrials) * 1000.0;
        std::printf("  Anisotropic RaCo-weighted triang: RMS=%.2f mm vs unweighted RMS=%.2f mm (%.2fx better)\n",
                    rms_a_mm, rms_i_mm, rms_i_mm / std::max(1e-6, rms_a_mm));
        assert(rms_a_mm < rms_i_mm * 0.65);
    }

    std::printf("  PASS: Multi-view Stereo+Mono SVD Triangulation!\n");
}

}  // namespace

int main() {
    testParallelParityAndWindow15();
    testMultiViewStereoSvdTriangulation();
    std::printf("ALL PHASE 3A HOST TESTS PASSED!\n");
    return 0;
}
