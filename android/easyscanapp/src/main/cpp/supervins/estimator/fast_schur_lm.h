#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "parameters.h"
#include "../../cpu_topology.h"
#include "../utility/tic_toc.h"
#include "../utility/utility.h"
#include "../factor/imu_factor.h"
#include "../factor/integration_base.h"
#include "../factor/marginalization_factor.h"

#ifdef UNIT_SPHERE_ERROR
#error "FastSchurLmSolver assumes tangent-plane reprojection error (UNIT_SPHERE_ERROR undefined)"
#endif

/**
 * Dedicated zero-allocation, parallel Eigen Levenberg-Marquardt + exact 1x1 scalar Schur
 * complement solver for SuperVINS's sliding-window optimization.
 *
 * Solves the EXACT same nonlinear least-squares objective, robust Huber/Cauchy IRLS weighting
 * (matching Ceres 2.0.0's Corrector for concave losses rho[2] <= 0), SO(3) PoseLocalParameterization
 * updates, and marginalization prior as Estimator::optimization() with Ceres, while eliminating:
 *  - Ceres Problem heap build / preprocess / teardown overhead (~8.4 ms/frame)
 *  - Ceres SchurEliminator<-1,-1,-1> dynamic malloc+LLT per 1x1 feature, scalar Naive loops,
 *    and per-cell mutex locks (~9.5 ms/frame)
 *  - Redundant per-factor quaternion->matrix conversions across shared window poses
 *  - Per-call 15x15 LLT/inverse recomputation in IMUFactor and heap allocs in MarginalizationFactor
 */
class FastSchurLmSolver {
  public:
    static constexpr int kMaxFrames = WINDOW_SIZE + 1;   // 16
    static constexpr int kMaxCams = 2;
    static constexpr int kMaxFDim = kMaxFrames * (6 + 9) + kMaxCams * 6 + 1;  // 253
    static constexpr int kMaxFeatureBlocks = kMaxFrames + kMaxCams + 1;       // 19
    static constexpr int kMaxFeatureVals = kMaxFrames * 6 + kMaxCams * 6 + 1; // 109
    static constexpr int kMaxThreads = 4;                // calling thread + 3 persistent BIG workers
    static constexpr int kMaxWorkers = kMaxThreads - 1;  // 3
    static constexpr int kParallelFeatThreshold = 48;
    static constexpr int kParallelSplatThreshold = 64;

    struct Options {
        int max_iterations = 10;
        double max_time_sec = 0.045;
        int num_threads = kMaxThreads;
        double initial_lambda = 1e-6;
        double min_lambda = 1e-12;
        double max_lambda = 1e10;
        double function_tolerance = 1e-6;
        double parameter_tolerance = 1e-8;
        double gradient_tolerance = 1e-10;
        double min_relative_decrease = 1e-3;
        // Triggs 2nd-order robust Hessian correction for Huber/Cauchy tails.
        // Radial curvature floor gamma in (0, 1]: 1.0 = pure first-order IRLS,
        // gamma < 1.0 = Triggs 2nd-order projection W = w * (I - (1 - gamma) * r_hat * r_hat^T)
        // keeping H strictly PSD while preserving exact first-order gradient g = w * J^T * r.
        // Basin-gated: runs pure globally-convergent IRLS while cost is dropping sharply
        // (> 25% per step) and on iter 0, then activates Triggs in the local basin where
        // only true outliers remain in the Huber tail. If a Triggs step is ever rejected,
        // immediately reverts to IRLS for the rest of that frame (zero risk of stalling).
        bool use_triggs_loss = true;
        double triggs_radial_floor = 0.50;
        int triggs_start_iter = 2;
    };

    enum TermType {
        TERM_CONVERGENCE = 0,
        TERM_NO_CONVERGENCE = 1,
        TERM_FAILURE = 2
    };

    struct Summary {
        double total_ms = 0.0;
        double pre_ms = 0.0;
        double res_ms = 0.0;
        double jac_ms = 0.0;
        double lin_ms = 0.0;
        double tr_other_ms = 0.0;
        double initial_cost = 0.0;
        double final_cost = 0.0;
        int ok_steps = 0;
        int fail_steps = 0;
        int lin_solves = 0;
        int jac_evals = 0;
        int res_evals = 0;
        int num_residual_blocks = 0;
        int num_residuals = 0;
        int num_eff_params = 0;
        int e_blocks = 0;
        int f_blocks = 0;
        int threads_used = 1;
        TermType term = TERM_NO_CONVERGENCE;
    };

    FastSchurLmSolver() {
        features_.reserve(2048);
        mono_obs_.reserve(16384);
        st2_obs_.reserve(12288);
        st1_obs_.reserve(3072);
        laser_host_.reserve(1024);
        laser_cross_.reserve(1024);
        splat_obs_.reserve(1024);
        imu_factors_.reserve(kMaxFrames);
        bias_cont_factors_.reserve(kMaxFrames);
        zupt_pose_factors_.reserve(kMaxFrames);
        zupt_vel_factors_.reserve(kMaxFrames);
        schur_buf_.reserve(2048);
        inv_d_buf_.reserve(2048);
        const unsigned hw = std::thread::hardware_concurrency();
        pool_spin_enabled_ = (hw >= static_cast<unsigned>(kMaxThreads));
    }

    ~FastSchurLmSolver() {
        shutdownWorkers();
    }

    FastSchurLmSolver(const FastSchurLmSolver &) = delete;
    FastSchurLmSolver &operator=(const FastSchurLmSolver &) = delete;
    FastSchurLmSolver(FastSchurLmSolver &&) = delete;
    FastSchurLmSolver &operator=(FastSchurLmSolver &&) = delete;

    void reset(int n_frames, int n_cams, bool use_imu, bool est_ex, bool est_td,
               int freeze_frames_before = 0) {
        n_frames_ = std::max(1, std::min(kMaxFrames, n_frames));
        n_cams_ = std::max(1, std::min(kMaxCams, n_cams));
        use_imu_ = use_imu;
        est_ex_ = est_ex;
        est_td_ = est_td;
        freeze_before_ = std::clamp(freeze_frames_before, 0, std::max(0, n_frames_ - 1));
        used_host_mask_ = 0u;

        features_.clear();
        mono_obs_.clear();
        st2_obs_.clear();
        st1_obs_.clear();
        laser_host_.clear();
        laser_cross_.clear();
        splat_obs_.clear();
        imu_factors_.clear();
        bias_cont_factors_.clear();
        zupt_pose_factors_.clear();
        zupt_vel_factors_.clear();
        has_accel_prior_ = false;
        has_gyro_prior_ = false;
        marg_info_ = nullptr;
        marg_blocks_.clear();
        marg_active_.clear();

        // Assign contiguous F-block offsets in strictly increasing order:
        //   Pose[freeze_before..N-1] -> SpeedBias[freeze_before..N-1] -> Ex_Pose[0..C-1] -> Td[0]
        int off = 0;
        f_blocks_ = 0;
        for (int i = 0; i < kMaxFrames; ++i) {
            off_pose_[i] = -1;
            off_sb_[i] = -1;
        }
        for (int c = 0; c < kMaxCams; ++c) off_ex_[c] = -1;
        off_td_ = -1;

        for (int i = 0; i < n_frames_; ++i) {
            if ((!use_imu_ && i == 0) || i < freeze_before_) continue;
            off_pose_[i] = off;
            off += 6;
            ++f_blocks_;
        }
        pose_end_ = off;
        if (use_imu_) {
            for (int i = 0; i < n_frames_; ++i) {
                if (i < freeze_before_) continue;
                off_sb_[i] = off;
                off += 9;
                ++f_blocks_;
            }
        }
        tail_start_ = off;
        if (est_ex_) {
            for (int c = 0; c < n_cams_; ++c) {
                off_ex_[c] = off;
                off += 6;
                ++f_blocks_;
            }
        }
        if (est_td_) {
            off_td_ = off;
            off += 1;
            ++f_blocks_;
        }
        nf_ = off;
    }

    void setInitialState(
        const double para_Pose[kMaxFrames][SIZE_POSE],
        const double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        const double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double td_val) {
        for (int i = 0; i < n_frames_; ++i) {
            state_.P[i] = Eigen::Vector3d(para_Pose[i][0], para_Pose[i][1], para_Pose[i][2]);
            state_.Q[i] = Eigen::Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]);
            if (use_imu_) {
                state_.SB[i] = Eigen::Map<const Eigen::Matrix<double, 9, 1>>(para_SpeedBias[i]);
            }
        }
        for (int c = 0; c < n_cams_; ++c) {
            state_.tic[c] = Eigen::Vector3d(para_Ex_Pose[c][0], para_Ex_Pose[c][1], para_Ex_Pose[c][2]);
            state_.qic[c] = Eigen::Quaterniond(para_Ex_Pose[c][6], para_Ex_Pose[c][3], para_Ex_Pose[c][4], para_Ex_Pose[c][5]);
        }
        state_.td = td_val;
        state_.inv_dep.clear();
    }

    void writeBackState(
        double para_Pose[kMaxFrames][SIZE_POSE],
        double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double &td_val,
        double para_Feature[][SIZE_FEATURE]) const {
        for (int i = 0; i < n_frames_; ++i) {
            para_Pose[i][0] = state_.P[i].x();
            para_Pose[i][1] = state_.P[i].y();
            para_Pose[i][2] = state_.P[i].z();
            para_Pose[i][3] = state_.Q[i].x();
            para_Pose[i][4] = state_.Q[i].y();
            para_Pose[i][5] = state_.Q[i].z();
            para_Pose[i][6] = state_.Q[i].w();
            if (use_imu_) {
                std::memcpy(para_SpeedBias[i], state_.SB[i].data(), 9 * sizeof(double));
            }
        }
        for (int c = 0; c < n_cams_; ++c) {
            para_Ex_Pose[c][0] = state_.tic[c].x();
            para_Ex_Pose[c][1] = state_.tic[c].y();
            para_Ex_Pose[c][2] = state_.tic[c].z();
            para_Ex_Pose[c][3] = state_.qic[c].x();
            para_Ex_Pose[c][4] = state_.qic[c].y();
            para_Ex_Pose[c][5] = state_.qic[c].z();
            para_Ex_Pose[c][6] = state_.qic[c].w();
        }
        td_val = state_.td;
        const int ne = static_cast<int>(state_.inv_dep.size());
        for (int f = 0; f < ne; ++f) {
            para_Feature[features_[f].para_idx][0] = state_.inv_dep[f];
        }
    }

    void setMarginalizationPrior(
        const MarginalizationInfo *info,
        const std::vector<double *> &param_blocks,
        double para_Pose[kMaxFrames][SIZE_POSE],
        double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double para_Td[1][1]) {
        if (!info || !info->valid || info->n <= 0) return;
        marg_info_ = info;
        const int nb = static_cast<int>(info->keep_block_size.size());
        marg_blocks_.reserve(nb);
        marg_active_.reserve(nb);
        for (int k = 0; k < nb; ++k) {
            const double *ptr = param_blocks[k];
            const int sz = info->keep_block_size[k];
            const int lsz = (sz == 7) ? 6 : sz;
            const int col_idx = info->keep_block_idx[k] - info->m;
            MargBlock mb;
            mb.col_idx = col_idx;
            mb.size = sz;
            mb.lsz = lsz;
            mb.x0 = info->keep_block_data[k];
            mb.kind = MargBlock::UNKNOWN;
            mb.slot = -1;
            mb.f_off = -1;

            bool found = false;
            for (int i = 0; i < n_frames_ && !found; ++i) {
                if (ptr == para_Pose[i]) {
                    mb.kind = MargBlock::POSE;
                    mb.slot = i;
                    mb.f_off = off_pose_[i];
                    found = true;
                } else if (use_imu_ && ptr == para_SpeedBias[i]) {
                    mb.kind = MargBlock::SB;
                    mb.slot = i;
                    mb.f_off = off_sb_[i];
                    found = true;
                }
            }
            for (int c = 0; c < n_cams_ && !found; ++c) {
                if (ptr == para_Ex_Pose[c]) {
                    mb.kind = MargBlock::EX;
                    mb.slot = c;
                    mb.f_off = off_ex_[c];
                    found = true;
                }
            }
            if (!found && ptr == para_Td[0]) {
                mb.kind = MargBlock::TD;
                mb.slot = 0;
                mb.f_off = off_td_;
                found = true;
            }
            if (!found) continue;
            marg_blocks_.push_back(mb);
            if (mb.f_off >= 0) {
                marg_active_.push_back(mb);
            }
        }
        // Sort active marginalization blocks by ascending F-block offset so every pair (a <= b)
        // lands directly in the upper triangle of H_ff_.
        std::sort(marg_active_.begin(), marg_active_.end(),
                  [](const MargBlock &a, const MargBlock &b) { return a.f_off < b.f_off; });
    }

    void setAccelBiasPrior(const Eigen::Vector3d &prior_ba, double sigma_ba) {
        has_accel_prior_ = true;
        accel_prior_ba_ = prior_ba.allFinite() ? prior_ba : Eigen::Vector3d::Zero();
        accel_prior_inv_sig_ = 1.0 / std::max(0.05, sigma_ba);
    }

    void setGyroBiasPrior(const Eigen::Vector3d &prior_bg, double sigma_bg) {
        has_gyro_prior_ = true;
        gyro_prior_bg_ = prior_bg.allFinite() ? prior_bg : Eigen::Vector3d::Zero();
        gyro_prior_inv_sig_ = 1.0 / std::max(0.002, sigma_bg);
    }

    void addImuFactor(int i, int j, IntegrationBase *pi) {
        ImuEntry e;
        e.i = i;
        e.j = j;
        e.pi = pi;
        e.sqrt_info = IMUFactor::computeSqrtInfo(pi);
        imu_factors_.push_back(e);
    }

    void addBiasContinuityFactor(int i, int j, double sigma_ba, double sigma_bg) {
        BiasContEntry e;
        e.i = i;
        e.j = j;
        e.inv_sig_ba = 1.0 / std::max(1e-4, sigma_ba);
        e.inv_sig_bg = 1.0 / std::max(1e-5, sigma_bg);
        bias_cont_factors_.push_back(e);
    }

    void addZuptPoseDispFactor(int i, int j, double sigma_p, double huber_delta) {
        ZuptPoseEntry e;
        e.i = i;
        e.j = j;
        e.inv_sig = 1.0 / std::max(1e-4, sigma_p);
        e.huber_delta = huber_delta;
        zupt_pose_factors_.push_back(e);
    }

    void addZuptVelocityFactor(int k, double sigma_v, double huber_delta) {
        ZuptVelEntry e;
        e.k = k;
        e.inv_sig = 1.0 / std::max(1e-4, sigma_v);
        e.huber_delta = huber_delta;
        zupt_vel_factors_.push_back(e);
    }

    int beginFeature(int host_frame, const Eigen::Vector3d &pts_i, const Eigen::Vector2d &vel_i,
                     double td_i, double init_inv_dep, int para_idx = -1) {
        const int idx = static_cast<int>(features_.size());
        FeatureBlock fb;
        fb.host_frame = host_frame;
        fb.para_idx = (para_idx >= 0) ? para_idx : idx;
        if (host_frame >= 0 && host_frame < kMaxFrames) {
            used_host_mask_ |= (1u << host_frame);
        }
        fb.pts_i = pts_i;
        fb.vel_i = vel_i;
        fb.td_i = td_i;
        fb.mono_begin = static_cast<uint32_t>(mono_obs_.size());
        fb.mono_end = fb.mono_begin;
        fb.st2_begin = static_cast<uint32_t>(st2_obs_.size());
        fb.st2_end = fb.st2_begin;
        fb.st1_idx = -1;
        fb.laser_host_idx = -1;
        fb.laser_cross_idx = -1;
        features_.push_back(fb);
        state_.inv_dep.push_back(init_inv_dep);
        return idx;
    }

    void addMonoObs(int feat_idx, int target_frame, const Eigen::Vector3d &pts_j,
                    const Eigen::Vector2d &vel_j, double td_j, const Eigen::Matrix2d &sqrt_info) {
        MonoObs o;
        o.j = target_frame;
        o.pts_j = pts_j.head<2>();
        o.vel_j = vel_j;
        o.td_j = td_j;
        o.W = sqrt_info;
        mono_obs_.push_back(o);
        features_[feat_idx].mono_end = static_cast<uint32_t>(mono_obs_.size());
    }

    void addStereo2Obs(int feat_idx, int target_frame, const Eigen::Vector3d &pts_j_right,
                       const Eigen::Vector2d &vel_j_right, double td_j,
                       const Eigen::Matrix2d &sqrt_info) {
        Stereo2Obs o;
        o.j = target_frame;
        o.pts_j = pts_j_right.head<2>();
        o.vel_j = vel_j_right;
        o.td_j = td_j;
        o.W = sqrt_info.allFinite() ? sqrt_info : st2_W_;
        st2_obs_.push_back(o);
        features_[feat_idx].st2_end = static_cast<uint32_t>(st2_obs_.size());
    }

    void addStereo1Obs(int feat_idx, const Eigen::Vector3d &pts_right,
                       const Eigen::Matrix2d &sqrt_info) {
        Stereo1Obs o;
        o.pts_j = pts_right.head<2>();
        o.W = sqrt_info.allFinite() ? sqrt_info : st1_W_;
        features_[feat_idx].st1_idx = static_cast<int32_t>(st1_obs_.size());
        st1_obs_.push_back(o);
    }

    void addLaserHostFactor(int feat_idx, double inv_dep_meas, double sigma_inv_dep, double cauchy_delta) {
        LaserHostEntry e;
        e.inv_dep_meas = inv_dep_meas;
        e.inv_sig = 1.0 / std::max(1e-5, sigma_inv_dep);
        e.cauchy_sq = cauchy_delta * cauchy_delta;
        features_[feat_idx].laser_host_idx = static_cast<int32_t>(laser_host_.size());
        laser_host_.push_back(e);
    }

    struct WorldLandmarkAnchor {
        int feature_id = -1;
        Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
        double sigma_m = 0.005;
        double huber_px = 3.0;
    };

    void setWorldLandmarkAnchors(std::vector<WorldLandmarkAnchor> anchors) {
        std::lock_guard<std::mutex> lk(anchor_mtx_);
        world_landmark_anchors_ = std::move(anchors);
    }

    void clearWorldLandmarkAnchors() {
        std::lock_guard<std::mutex> lk(anchor_mtx_);
        world_landmark_anchors_.clear();
    }

    std::vector<WorldLandmarkAnchor> worldLandmarkAnchors() const {
        std::lock_guard<std::mutex> lk(anchor_mtx_);
        return world_landmark_anchors_;
    }

    int lastSplatFactorCount() const {
        return static_cast<int>(splat_obs_.size());
    }

    void addLaserCrossFactor(int feat_idx, int target_frame, double z_meas, double sigma_z, double cauchy_delta) {
        LaserCrossEntry e;
        e.j = target_frame;
        e.z_meas = z_meas;
        e.inv_sig = 1.0 / std::max(1e-4, sigma_z);
        e.cauchy_sq = cauchy_delta * cauchy_delta;
        e.has_rs = false;
        e.R_rs_T.setIdentity();
        e.t_rs_shift.setZero();
        features_[feat_idx].laser_cross_idx = static_cast<int32_t>(laser_cross_.size());
        laser_cross_.push_back(e);
    }

    void addLaserCrossFactorRs(int feat_idx, int target_frame, double z_meas, double sigma_z, double cauchy_delta,
                               double v_norm, double skew_s,
                               const Eigen::Vector3d &omega_cam_j, const Eigen::Vector3d &vel_cam_j) {
        LaserCrossEntry e;
        e.j = target_frame;
        e.z_meas = z_meas;
        e.inv_sig = 1.0 / std::max(1e-4, sigma_z);
        e.cauchy_sq = cauchy_delta * cauchy_delta;
        const double dt = skew_s * (std::clamp(v_norm, 0.0, 1.0) - 0.5);
        if (std::isfinite(dt) && std::fabs(dt) > 1e-7 && std::fabs(dt) < 0.05 &&
            omega_cam_j.allFinite() && vel_cam_j.allFinite()) {
            e.has_rs = true;
            e.R_rs_T = expSO3Small(-omega_cam_j * dt);
            e.t_rs_shift = -e.R_rs_T * (vel_cam_j * dt);
        } else {
            e.has_rs = false;
            e.R_rs_T.setIdentity();
            e.t_rs_shift.setZero();
        }
        features_[feat_idx].laser_cross_idx = static_cast<int32_t>(laser_cross_.size());
        laser_cross_.push_back(e);
    }

    void addSplatFactor(int w, const Eigen::Vector3d &p_w, const Eigen::Vector2d &uv_norm,
                        const Eigen::Matrix2d &W, double huber_delta) {
        SplatEntry e;
        e.w = w;
        e.p_w = p_w;
        e.uv_norm = uv_norm;
        e.W = W;
        e.huber_delta = huber_delta;
        splat_obs_.push_back(e);
    }

    void setVisualSqrtInfo(const Eigen::Matrix2d &st2_W, const Eigen::Matrix2d &st1_W, double visual_huber_delta = 1.0) {
        st2_W_ = st2_W;
        st1_W_ = st1_W;
        vis_huber_ = visual_huber_delta;
    }

    Summary solve(const Options &opt) {
        TicToc t_total;
        Summary sum;
        const int ne = static_cast<int>(features_.size());
        sum.e_blocks = ne;
        sum.f_blocks = f_blocks_;
        sum.num_eff_params = nf_ + ne;

        // Count residual blocks & total residuals (matches Ceres Summary telemetry).
        int rblk = 0, rdim = 0;
        if (marg_info_ && !marg_blocks_.empty()) { rblk += 1; rdim += marg_info_->n; }
        if (has_accel_prior_) { rblk += 1; rdim += 3; }
        if (has_gyro_prior_) { rblk += 1; rdim += 3; }
        rblk += static_cast<int>(imu_factors_.size()); rdim += 15 * static_cast<int>(imu_factors_.size());
        rblk += static_cast<int>(bias_cont_factors_.size()); rdim += 6 * static_cast<int>(bias_cont_factors_.size());
        rblk += static_cast<int>(zupt_pose_factors_.size()); rdim += 3 * static_cast<int>(zupt_pose_factors_.size());
        rblk += static_cast<int>(zupt_vel_factors_.size()); rdim += 3 * static_cast<int>(zupt_vel_factors_.size());
        rblk += static_cast<int>(mono_obs_.size()); rdim += 2 * static_cast<int>(mono_obs_.size());
        rblk += static_cast<int>(st2_obs_.size()); rdim += 2 * static_cast<int>(st2_obs_.size());
        rblk += static_cast<int>(st1_obs_.size()); rdim += 2 * static_cast<int>(st1_obs_.size());
        rblk += static_cast<int>(laser_host_.size()); rdim += static_cast<int>(laser_host_.size());
        rblk += static_cast<int>(laser_cross_.size()); rdim += static_cast<int>(laser_cross_.size());
        rblk += static_cast<int>(splat_obs_.size()); rdim += 2 * static_cast<int>(splat_obs_.size());
        sum.num_residual_blocks = rblk;
        sum.num_residuals = rdim;

        if (nf_ <= 0 && ne <= 0) {
            sum.term = TERM_CONVERGENCE;
            sum.total_ms = t_total.toc();
            return sum;
        }

        // Configure Triggs 2nd-order robust loss settings for this solve.
        // Start with pure IRLS on iter 0 if triggs_start_iter > 0 so perturbed inliers
        // snap safely into the quadratic core before Triggs activates on true outliers.
        const bool triggs_enabled = opt.use_triggs_loss && (opt.triggs_radial_floor < 1.0);
        triggs_gamma_ = std::clamp(opt.triggs_radial_floor, 1e-4, 1.0);
        triggs_sqrt_gamma_ = std::sqrt(triggs_gamma_);
        bool triggs_tripped = false;
        use_triggs_loss_ = triggs_enabled && (opt.triggs_start_iter <= 0);

        // 1) Precompute constant marginalization prior Hessian H_marg_act = J_act^T J_act ONCE,
        //    size solver scratch buffers, and configure the persistent parallel worker pool.
        TicToc t_pre;
        prepareMarginalization();
        H_ff_.resize(nf_, nf_);
        S_.resize(nf_, nf_);
        b_f_.resize(nf_);
        rhs_.resize(nf_);
        dx_f_.resize(nf_);
        d_f_.resize(nf_);
        dx_e_.resize(ne);
        schur_buf_.resize(ne);
        inv_d_buf_.resize(ne);
        trial_state_.inv_dep.resize(ne);

        const int req_threads = std::clamp(opt.num_threads, 1, kMaxThreads);
        const bool want_parallel = (req_threads > 1) &&
            (ne >= kParallelFeatThreshold || static_cast<int>(splat_obs_.size()) >= kParallelSplatThreshold);
        active_threads_ = want_parallel ? req_threads : 1;
        sum.threads_used = active_threads_;
        if (active_threads_ > 1) {
            ensureWorkers(active_threads_ - 1);
            prepareParallelPlan(active_threads_);
            for (int w = 0; w < active_threads_ - 1; ++w) {
                if (worker_scratch_[w].H_ff.rows() != nf_ || worker_scratch_[w].H_ff.cols() != nf_) {
                    worker_scratch_[w].H_ff.resize(nf_, nf_);
                }
                if (worker_scratch_[w].b_f.size() != nf_) {
                    worker_scratch_[w].b_f.resize(nf_);
                }
            }
        }
        struct BatchSpinGuard {
            std::atomic<bool> &flag;
            bool active;
            BatchSpinGuard(std::atomic<bool> &f, bool a) : flag(f), active(a) {
                if (active) flag.store(true, std::memory_order_release);
            }
            ~BatchSpinGuard() {
                if (active) flag.store(false, std::memory_order_release);
            }
        } batch_guard(pool_in_batch_, active_threads_ > 1);
        sum.pre_ms = t_pre.toc();

        // 2) Initial cost + normal equations at state_.
        double current_cost = 0.0;
        {
            TicToc t_jac;
            if (!evaluateFull(state_, current_cost)) {
                sum.term = TERM_FAILURE;
                sum.total_ms = t_total.toc();
                return sum;
            }
            sum.jac_ms += t_jac.toc();
            sum.jac_evals++;
        }
        sum.initial_cost = current_cost;
        sum.final_cost = current_cost;

        // Check initial gradient tolerance.
        double g_inf = maxGradientInfNorm();
        if (g_inf <= opt.gradient_tolerance) {
            sum.term = TERM_CONVERGENCE;
            sum.total_ms = t_total.toc();
            return sum;
        }

        double mu = opt.initial_lambda;
        double nu = 2.0;
        int total_steps = 0;
        int consec_reject = 0;

        while (total_steps < opt.max_iterations) {
            if (t_total.toc() * 1e-3 >= opt.max_time_sec) {
                sum.term = TERM_NO_CONVERGENCE;
                break;
            }

            // 3) Exact 1x1 Schur complement + Cholesky solve for (H + mu * D) dx = -b.
            bool lin_ok = false;
            {
                TicToc t_lin;
                for (int retry = 0; retry < 6; ++retry) {
                    sum.lin_solves++;
                    if (solveSchurSystem(mu)) {
                        lin_ok = true;
                        break;
                    }
                    mu = std::min(opt.max_lambda, std::max(mu * 10.0, 1e-6));
                }
                sum.lin_ms += t_lin.toc();
            }
            if (!lin_ok) {
                sum.term = TERM_FAILURE;
                break;
            }

            // 4) Model reduction & parameter tolerance check + trial step Plus(x, dx).
            double model_cost_change = 0.0;
            double dx_sq = 0.0;
            double x_sq = 0.0;
            {
                TicToc t_tr;
                for (int k = 0; k < nf_; ++k) {
                    const double d = dx_f_(k);
                    dx_sq += d * d;
                    model_cost_change += d * (mu * d_f_(k) * d - b_f_(k));
                }
                for (int f = 0; f < ne; ++f) {
                    const double d = dx_e_(f);
                    dx_sq += d * d;
                    const double de = std::clamp(schur_buf_[f].h_ee, 1e-6, 1e16);
                    model_cost_change += d * (mu * de * d - schur_buf_[f].b_e);
                }
                model_cost_change *= 0.5;

                x_sq = stateNormSquared(state_);
                applyStep(state_, dx_f_, dx_e_, trial_state_);
                sum.tr_other_ms += t_tr.toc();
            }

            const double dx_norm = std::sqrt(dx_sq);
            const double x_norm = std::sqrt(x_sq);
            if (dx_norm <= opt.parameter_tolerance * (x_norm + opt.parameter_tolerance)) {
                sum.term = TERM_CONVERGENCE;
                break;
            }

            // 5) Evaluate cost ONLY at trial_state_.
            double trial_cost = 0.0;
            bool trial_ok = false;
            {
                TicToc t_res;
                trial_ok = evaluateCostOnly(trial_state_, trial_cost);
                sum.res_ms += t_res.toc();
                sum.res_evals++;
            }

            ++total_steps;
            const double actual_reduction = current_cost - trial_cost;
            const double rho = (trial_ok && model_cost_change > 0.0)
                ? (actual_reduction / model_cost_change)
                : -1.0;

            if (trial_ok && actual_reduction > 0.0 && rho > opt.min_relative_decrease) {
                // Accept step!
                const double prev_cost = current_cost;
                state_ = trial_state_;
                current_cost = trial_cost;
                sum.final_cost = current_cost;
                sum.ok_steps++;
                consec_reject = 0;

                const double tmp = 2.0 * rho - 1.0;
                const double scale = std::max(1.0 / 3.0, 1.0 - tmp * tmp * tmp);
                mu = std::clamp(mu * scale, opt.min_lambda, opt.max_lambda);
                nu = 2.0;

                // Function tolerance check (exact Ceres condition).
                if (actual_reduction <= opt.function_tolerance * current_cost) {
                    sum.term = TERM_CONVERGENCE;
                    break;
                }
                if (total_steps >= opt.max_iterations ||
                    t_total.toc() * 1e-3 >= opt.max_time_sec) {
                    sum.term = TERM_NO_CONVERGENCE;
                    break;
                }

                // Re-linearize at the new accepted state.
                // Activate Triggs 2nd-order correction only once settled in the local quadratic
                // basin (relative cost drop < 5% and past triggs_start_iter), avoiding premature
                // radial curvature reduction under rapid camera motion.
                const bool in_basin = (actual_reduction < 0.05 * prev_cost);
                use_triggs_loss_ = triggs_enabled && !triggs_tripped &&
                                   (sum.ok_steps >= opt.triggs_start_iter) &&
                                   in_basin;
                double reeval_cost = 0.0;
                {
                    TicToc t_jac;
                    if (!evaluateFull(state_, reeval_cost)) {
                        sum.term = TERM_FAILURE;
                        break;
                    }
                    sum.jac_ms += t_jac.toc();
                    sum.jac_evals++;
                }
                current_cost = reeval_cost;
                sum.final_cost = current_cost;
                if (maxGradientInfNorm() <= opt.gradient_tolerance) {
                    sum.term = TERM_CONVERGENCE;
                    break;
                }
            } else {
                // Reject step!
                sum.fail_steps++;
                consec_reject++;
                if (use_triggs_loss_) {
                    // Instant IRLS fallback: Triggs reduced radial curvature on a residual
                    // that wasn't settled yet. Re-linearize once with globally-safe IRLS
                    // rather than retrying the rejected Triggs Hessian.
                    use_triggs_loss_ = false;
                    triggs_tripped = true;
                    mu = std::min(opt.max_lambda, std::max(mu * 2.0, 1e-5));
                    nu = 2.0;
                    double reeval_cost = 0.0;
                    {
                        TicToc t_jac;
                        if (!evaluateFull(state_, reeval_cost)) {
                            sum.term = TERM_FAILURE;
                            break;
                        }
                        sum.jac_ms += t_jac.toc();
                        sum.jac_evals++;
                    }
                    current_cost = reeval_cost;
                    continue;
                }
                // Pure IRLS reject: increase damping and retry using cached (H_ff, b_f, schur_buf_).
                // When starting from low near-Gauss-Newton damping (e.g. 1e-6 / 1e-7), jump
                // immediately to safe LM damping (>= 1e-5) on the first reject rather than
                // wasting iterations crawling up by 2x.
                mu = std::min(opt.max_lambda, std::max(mu * nu, 1e-5));
                nu = std::min(1e4, nu * 2.0);
                if (mu >= opt.max_lambda || consec_reject >= 5) {
                    sum.term = TERM_NO_CONVERGENCE;
                    break;
                }
            }
        }

        sum.total_ms = t_total.toc();
        return sum;
    }

    /**
     * Zero-allocation MARGIN_OLD marginalization producing an exact MarginalizationInfo
     * equivalent to Estimator::optimization()'s MarginalizationInfo path, while eliminating:
     *  - ~400 heap factor / ResidualBlockInfo / MatrixXd / unordered_map allocations per keyframe
     *  - The O((m_f + m_p + n)^2) dense matrix A (eliminating each dropped feature on the fly via 1x1 Schur)
     *  - Redundant window-pose kinematics & 15x15 IMU LLT/inv recomputation
     *  - 76x76 SelfAdjointEigenSolver (replaced by ~8x faster pivoted LDLT with exact fallback)
     *
     * Must be called right after vector2double() on the same frame that was just populated into
     * this solver (reuses imu_factors_, bias_cont_factors_, features_, mono_obs_, st2_obs_, st1_obs_,
     * and marg_info_/marg_blocks_).
     */
    std::vector<double *> marginalizeOld(
        double para_Pose[kMaxFrames][SIZE_POSE],
        double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double para_Td[1][1],
        double para_Feature[][SIZE_FEATURE],
        bool zupt_active,
        double zupt_sigma_vel,
        double zupt_sigma_pos,
        MarginalizationInfo *out_info) {
        constexpr double kMargEps = 1e-8;
        used_host_mask_ = ~0u;
        refreshStateFromArrays(para_Pose, para_SpeedBias, para_Ex_Pose, para_Td[0][0], para_Feature);
        buildKinematics(state_, true);

        // 1) Identify every non-feature parameter block touched by MARGIN_OLD factors.
        bool touch_pose[kMaxFrames] = {};
        bool touch_sb[kMaxFrames] = {};
        bool touch_ex[kMaxCams] = {};
        bool touch_td = false;

        if (marg_info_ && marg_info_->valid && !marg_blocks_.empty()) {
            for (const auto &mb : marg_blocks_) {
                if (mb.kind == MargBlock::POSE && mb.slot >= 0 && mb.slot < n_frames_) touch_pose[mb.slot] = true;
                else if (mb.kind == MargBlock::SB && mb.slot >= 0 && mb.slot < n_frames_) touch_sb[mb.slot] = true;
                else if (mb.kind == MargBlock::EX && mb.slot >= 0 && mb.slot < n_cams_) touch_ex[mb.slot] = true;
                else if (mb.kind == MargBlock::TD) touch_td = true;
            }
        }

        const ImuEntry *imu01 = nullptr;
        const BiasContEntry *bc01 = nullptr;
        if (use_imu_) {
            for (const auto &im : imu_factors_) {
                if (im.i == 0 && im.j == 1) { imu01 = &im; break; }
            }
            if (imu01) {
                touch_pose[0] = true; touch_pose[1] = true;
                touch_sb[0] = true; touch_sb[1] = true;
            } else {
                for (const auto &bc : bias_cont_factors_) {
                    if (bc.i == 0 && bc.j == 1) { bc01 = &bc; break; }
                }
                if (bc01) {
                    touch_sb[0] = true; touch_sb[1] = true;
                }
            }
            if (zupt_active && zupt_sigma_vel > 0.0) {
                touch_sb[0] = true;
                if (zupt_sigma_pos > 0.0) {
                    touch_pose[0] = true;
                    touch_pose[1] = true;
                }
            }
        }

        int m_f = 0;
        const int ne = static_cast<int>(features_.size());
        for (int f = 0; f < ne; ++f) {
            const auto &fb = features_[f];
            if (fb.host_frame != 0) continue;
            bool has_obs = false;
            for (uint32_t k = fb.mono_begin; k < fb.mono_end; ++k) {
                const int j = mono_obs_[k].j;
                touch_pose[0] = true;
                touch_pose[j] = true;
                touch_ex[0] = true;
                touch_td = true;
                has_obs = true;
            }
            for (uint32_t k = fb.st2_begin; k < fb.st2_end; ++k) {
                const int j = st2_obs_[k].j;
                touch_pose[0] = true;
                touch_pose[j] = true;
                touch_ex[0] = true;
                if (n_cams_ >= 2) touch_ex[1] = true;
                touch_td = true;
                has_obs = true;
            }
            if (fb.st1_idx >= 0) {
                touch_ex[0] = true;
                if (n_cams_ >= 2) touch_ex[1] = true;
                touch_td = true;
                has_obs = true;
            }
            if (has_obs) ++m_f;
        }

        // 2) Assign contiguous offsets in A_rem = [dropped_non_feat (0..m_p) | kept (m_p..m_p+n)]
        //    Order guarantees Pose[0] < SB[0] < Pose[1..W] < SB[1..W] < Ex[0..C-1] < Td!
        int off_p[kMaxFrames];
        int off_s[kMaxFrames];
        int off_e[kMaxCams];
        int off_t = -1;
        for (int i = 0; i < kMaxFrames; ++i) { off_p[i] = -1; off_s[i] = -1; }
        for (int c = 0; c < kMaxCams; ++c) off_e[c] = -1;

        int pos = 0;
        if (touch_pose[0]) { off_p[0] = pos; pos += 6; }
        if (touch_sb[0])   { off_s[0] = pos; pos += 9; }
        const int m_p = pos;
        const int m_total = m_f + m_p;

        struct KeptSpec {
            double *src_ptr;
            double *shifted_ptr;
            int gsize;
            int col_off;  // 0..n-1 inside kept block
        };
        KeptSpec kept[kMaxFrames * 2 + kMaxCams + 1];
        int n_kept = 0;

        for (int i = 1; i < n_frames_; ++i) {
            if (touch_pose[i]) {
                off_p[i] = pos;
                kept[n_kept++] = {para_Pose[i], para_Pose[i - 1], SIZE_POSE, pos - m_p};
                pos += 6;
            }
        }
        for (int i = 1; i < n_frames_; ++i) {
            if (touch_sb[i]) {
                off_s[i] = pos;
                kept[n_kept++] = {para_SpeedBias[i], para_SpeedBias[i - 1], SIZE_SPEEDBIAS, pos - m_p};
                pos += 9;
            }
        }
        for (int c = 0; c < n_cams_; ++c) {
            if (touch_ex[c]) {
                off_e[c] = pos;
                kept[n_kept++] = {para_Ex_Pose[c], para_Ex_Pose[c], SIZE_POSE, pos - m_p};
                pos += 6;
            }
        }
        if (touch_td) {
            off_t = pos;
            kept[n_kept++] = {para_Td[0], para_Td[0], 1, pos - m_p};
            pos += 1;
        }
        const int n_keep = pos - m_p;
        const int rem = pos;

        if (m_total == 0) {
            out_info->m = 0;
            out_info->n = n_keep;
            out_info->valid = false;
            return {};
        }

        marg_A_rem_.setZero(rem, rem);
        marg_b_rem_.setZero(rem);

        auto addRemUpper6x6Self = [&](int off, const Eigen::Matrix<double, 2, 6> &J, double w) {
            const Eigen::Matrix<double, 2, 6> wJ = w * J;
            for (int c = 0; c < 6; ++c) {
                for (int r = 0; r <= c; ++r) {
                    marg_A_rem_(off + r, off + c) += J(0, r) * wJ(0, c) + J(1, r) * wJ(1, c);
                }
            }
        };
        auto addRemUpper6x6Cross = [&](int oa, const Eigen::Matrix<double, 2, 6> &Ja,
                                       int ob, const Eigen::Matrix<double, 2, 6> &Jb, double w) {
            if (oa < ob) marg_A_rem_.block<6, 6>(oa, ob).noalias() += (w * Ja.transpose()) * Jb;
            else         marg_A_rem_.block<6, 6>(ob, oa).noalias() += (w * Jb.transpose()) * Ja;
        };
        auto addRemUpper6x1Cross = [&](int oa, const Eigen::Matrix<double, 2, 6> &Ja,
                                       int ob, const Eigen::Vector2d &jb, double w) {
            if (oa < ob) marg_A_rem_.block<6, 1>(oa, ob).noalias() += Ja.transpose() * (w * jb);
            else         marg_A_rem_.block<1, 6>(ob, oa).noalias() += (w * jb.transpose()) * Ja;
        };

        // 3a) Previous marginalization prior (direct from cached_A / cached_b, zero J^T J multiply!)
        if (marg_info_ && marg_info_->valid && !marg_blocks_.empty()) {
            const int np = marg_info_->n;
            marg_dx_.resize(np);
            marg_r_.resize(np);
            computeMargDxAndResidual(state_);
            Eigen::MatrixXd A_prev_fallback;
            const Eigen::MatrixXd *A_prev_ptr = nullptr;
            Eigen::VectorXd g_prev(np);
            if (marg_info_->has_cached_ab && marg_info_->cached_A.rows() == np) {
                A_prev_ptr = &marg_info_->cached_A;
                g_prev.noalias() = marg_info_->cached_b + marg_info_->cached_A * marg_dx_;
            } else {
                A_prev_fallback.noalias() = marg_info_->linearized_jacobians.transpose() * marg_info_->linearized_jacobians;
                A_prev_ptr = &A_prev_fallback;
                g_prev.noalias() = marg_info_->linearized_jacobians.transpose() * marg_r_;
            }
            const Eigen::MatrixXd &A_prev = *A_prev_ptr;
            const int nb = static_cast<int>(marg_blocks_.size());
            std::vector<int> mapped_off(nb, -1);
            for (int k = 0; k < nb; ++k) {
                const auto &mb = marg_blocks_[k];
                if (mb.kind == MargBlock::POSE) mapped_off[k] = off_p[mb.slot];
                else if (mb.kind == MargBlock::SB) mapped_off[k] = off_s[mb.slot];
                else if (mb.kind == MargBlock::EX) mapped_off[k] = off_e[mb.slot];
                else if (mb.kind == MargBlock::TD) mapped_off[k] = off_t;
            }
            for (int a = 0; a < nb; ++a) {
                const int oa = mapped_off[a];
                if (oa < 0) continue;
                const int ca = marg_blocks_[a].col_idx;
                const int la = marg_blocks_[a].lsz;
                marg_b_rem_.segment(oa, la) += g_prev.segment(ca, la);
                marg_A_rem_.block(oa, oa, la, la).triangularView<Eigen::Upper>() += A_prev.block(ca, ca, la, la);
                for (int b = a + 1; b < nb; ++b) {
                    const int ob = mapped_off[b];
                    if (ob < 0) continue;
                    const int cb = marg_blocks_[b].col_idx;
                    const int lb = marg_blocks_[b].lsz;
                    if (oa < ob) {
                        marg_A_rem_.block(oa, ob, la, lb) += A_prev.block(ca, cb, la, lb);
                    } else {
                        marg_A_rem_.block(ob, oa, lb, la) += A_prev.block(cb, ca, lb, la);
                    }
                }
            }
        }

        // 3b) IMU(0, 1) or BiasContinuity(0, 1)
        if (imu01) {
            const Eigen::Vector3d &Pi = state_.P[0];
            const Eigen::Quaterniond &Qi = state_.Q[0];
            const Eigen::Vector3d Vi = state_.SB[0].segment<3>(0);
            const Eigen::Vector3d Bai = state_.SB[0].segment<3>(3);
            const Eigen::Vector3d Bgi = state_.SB[0].segment<3>(6);
            const Eigen::Vector3d &Pj = state_.P[1];
            const Eigen::Quaterniond &Qj = state_.Q[1];
            const Eigen::Vector3d Vj = state_.SB[1].segment<3>(0);
            const Eigen::Vector3d Baj = state_.SB[1].segment<3>(3);
            const Eigen::Vector3d Bgj = state_.SB[1].segment<3>(6);

            const Eigen::Matrix<double, 15, 1> raw = imu01->pi->evaluate(Pi, Qi, Vi, Bai, Bgi, Pj, Qj, Vj, Baj, Bgj);
            const Eigen::Matrix<double, 15, 1> r = imu01->sqrt_info * raw;

            const double sum_dt = imu01->pi->sum_dt;
            const Eigen::Matrix3d dp_dba = imu01->pi->jacobian.block<3, 3>(O_P, O_BA);
            const Eigen::Matrix3d dp_dbg = imu01->pi->jacobian.block<3, 3>(O_P, O_BG);
            const Eigen::Matrix3d dq_dbg = imu01->pi->jacobian.block<3, 3>(O_R, O_BG);
            const Eigen::Matrix3d dv_dba = imu01->pi->jacobian.block<3, 3>(O_V, O_BA);
            const Eigen::Matrix3d dv_dbg = imu01->pi->jacobian.block<3, 3>(O_V, O_BG);

            const Eigen::Quaterniond Qi_inv = Qi.inverse();
            const Eigen::Matrix3d &Ri_t = kin_.Rt[0];
            const Eigen::Quaterniond corrected_dq = imu01->pi->delta_q * Utility::deltaQ(dq_dbg * (Bgi - imu01->pi->linearized_bg));
            const Eigen::Quaterniond Qj_inv_Qi = Qj.inverse() * Qi;

            Eigen::Matrix<double, 15, 30> J_raw;
            J_raw.setZero();
            J_raw.block<3, 3>(O_P, 0) = -Ri_t;
            J_raw.block<3, 3>(O_P, 3) = Utility::skewSymmetric(Qi_inv * (0.5 * G * sum_dt * sum_dt + Pj - Pi - Vi * sum_dt));
            J_raw.block<3, 3>(O_R, 3) = -(Utility::Qleft(Qj_inv_Qi) * Utility::Qright(corrected_dq)).bottomRightCorner<3, 3>();
            J_raw.block<3, 3>(O_V, 3) = Utility::skewSymmetric(Qi_inv * (G * sum_dt + Vj - Vi));
            J_raw.block<3, 3>(O_P, 6) = Ri_t;
            J_raw.block<3, 3>(O_R, 9) = Utility::Qleft(corrected_dq.inverse() * Qi_inv * Qj).bottomRightCorner<3, 3>();
            J_raw.block<3, 3>(O_P, 12) = -Ri_t * sum_dt;
            J_raw.block<3, 3>(O_P, 15) = -dp_dba;
            J_raw.block<3, 3>(O_P, 18) = -dp_dbg;
            J_raw.block<3, 3>(O_R, 18) = -Utility::Qleft(Qj_inv_Qi * imu01->pi->delta_q).bottomRightCorner<3, 3>() * dq_dbg;
            J_raw.block<3, 3>(O_V, 12) = -Ri_t;
            J_raw.block<3, 3>(O_V, 15) = -dv_dba;
            J_raw.block<3, 3>(O_V, 18) = -dv_dbg;
            J_raw.block<3, 3>(O_BA, 15) = -Eigen::Matrix3d::Identity();
            J_raw.block<3, 3>(O_BG, 18) = -Eigen::Matrix3d::Identity();
            J_raw.block<3, 3>(O_V, 21) = Ri_t;
            J_raw.block<3, 3>(O_BA, 24) = Eigen::Matrix3d::Identity();
            J_raw.block<3, 3>(O_BG, 27) = Eigen::Matrix3d::Identity();

            const Eigen::Matrix<double, 15, 30> J = imu01->sqrt_info * J_raw;
            const Eigen::Matrix<double, 30, 30> H_imu = J.transpose() * J;
            const Eigen::Matrix<double, 30, 1> g_imu = J.transpose() * r;

            const int dst[4] = { off_p[0], off_p[1], off_s[0], off_s[1] };
            const int src[4] = { 0, 6, 12, 21 };
            const int sz[4]  = { 6, 6, 9, 9 };
            for (int a = 0; a < 4; ++a) {
                marg_b_rem_.segment(dst[a], sz[a]) += g_imu.segment(src[a], sz[a]);
                marg_A_rem_.block(dst[a], dst[a], sz[a], sz[a]).triangularView<Eigen::Upper>() +=
                    H_imu.block(src[a], src[a], sz[a], sz[a]);
                for (int b = a + 1; b < 4; ++b) {
                    if (dst[a] < dst[b]) {
                        marg_A_rem_.block(dst[a], dst[b], sz[a], sz[b]) += H_imu.block(src[a], src[b], sz[a], sz[b]);
                    } else {
                        marg_A_rem_.block(dst[b], dst[a], sz[b], sz[a]) += H_imu.block(src[b], src[a], sz[b], sz[a]);
                    }
                }
            }
        } else if (bc01) {
            const int oi = off_s[0], oj = off_s[1];
            const Eigen::Vector3d r_ba = (state_.SB[1].segment<3>(3) - state_.SB[0].segment<3>(3)) * bc01->inv_sig_ba;
            const Eigen::Vector3d r_bg = (state_.SB[1].segment<3>(6) - state_.SB[0].segment<3>(6)) * bc01->inv_sig_bg;
            const double w_ba = bc01->inv_sig_ba * bc01->inv_sig_ba;
            const double w_bg = bc01->inv_sig_bg * bc01->inv_sig_bg;
            for (int k = 0; k < 3; ++k) {
                marg_A_rem_(oi + 3 + k, oi + 3 + k) += w_ba;
                marg_A_rem_(oj + 3 + k, oj + 3 + k) += w_ba;
                marg_A_rem_(oi + 3 + k, oj + 3 + k) -= w_ba;  // oi < oj always
                marg_A_rem_(oi + 6 + k, oi + 6 + k) += w_bg;
                marg_A_rem_(oj + 6 + k, oj + 6 + k) += w_bg;
                marg_A_rem_(oi + 6 + k, oj + 6 + k) -= w_bg;
            }
            marg_b_rem_.segment<3>(oi + 3) -= bc01->inv_sig_ba * r_ba;
            marg_b_rem_.segment<3>(oj + 3) += bc01->inv_sig_ba * r_ba;
            marg_b_rem_.segment<3>(oi + 6) -= bc01->inv_sig_bg * r_bg;
            marg_b_rem_.segment<3>(oj + 6) += bc01->inv_sig_bg * r_bg;
        }

        // 3c) ZUPT(0, 1) (exact IRLS Huber(1.5), matching ResidualBlockInfo::Evaluate)
        if (use_imu_ && zupt_active && zupt_sigma_vel > 0.0) {
            const double inv_sv = 1.0 / zupt_sigma_vel;
            const Eigen::Vector3d rv = state_.SB[0].segment<3>(0) * inv_sv;
            double rho0, wv;
            evalHuber(rv.squaredNorm(), 1.5, rho0, wv);
            const double wvv = wv * inv_sv * inv_sv;
            const int os0 = off_s[0];
            for (int k = 0; k < 3; ++k) marg_A_rem_(os0 + k, os0 + k) += wvv;
            marg_b_rem_.segment<3>(os0) += (wv * inv_sv) * rv;

            if (zupt_sigma_pos > 0.0) {
                const double inv_sp = 1.0 / zupt_sigma_pos;
                const Eigen::Vector3d rp = (state_.P[1] - state_.P[0]) * inv_sp;
                double wp;
                evalHuber(rp.squaredNorm(), 1.5, rho0, wp);
                const double wpp = wp * inv_sp * inv_sp;
                const Eigen::Vector3d wg = (wp * inv_sp) * rp;
                const int op0 = off_p[0], op1 = off_p[1];
                for (int k = 0; k < 3; ++k) {
                    marg_A_rem_(op0 + k, op0 + k) += wpp;
                    marg_A_rem_(op1 + k, op1 + k) += wpp;
                    marg_A_rem_(op0 + k, op1 + k) -= wpp;  // op0 < op1 always
                }
                marg_b_rem_.segment<3>(op0) -= wg;
                marg_b_rem_.segment<3>(op1) += wg;
            }
        }

        // 3d) Dropped host_frame == 0 visual features with ON-THE-FLY exact 1x1 scalar Schur elimination!
        const double td = state_.td;
        const int op0 = off_p[0];
        const int oe0 = off_e[0];
        const int oe1 = (n_cams_ >= 2) ? off_e[1] : -1;
        Eigen::Matrix<double, 6, 1> h_ep[kMaxFrames];
        Eigen::Matrix<double, 6, 1> h_e_ex0, h_e_ex1;

        for (int f = 0; f < ne; ++f) {
            const auto &fb = features_[f];
            if (fb.host_frame != 0) continue;
            const double inv_dep = state_.inv_dep[f];
            if (!std::isfinite(inv_dep) || std::fabs(inv_dep) < 1e-12) continue;
            const double dep = 1.0 / inv_dep;
            const double neg_dep2 = -(dep * dep);
            const double dt_i = td - fb.td_i;
            const Eigen::Vector3d pts_i_td(
                fb.pts_i.x() - dt_i * fb.vel_i.x(),
                fb.pts_i.y() - dt_i * fb.vel_i.y(),
                fb.pts_i.z());
            const Eigen::Vector3d pts_cam_i = pts_i_td * dep;
            const Eigen::Vector3d pts_imu_i = kin_.ric[0] * pts_cam_i + state_.tic[0];
            const Eigen::Vector3d vel_i_3d(fb.vel_i.x(), fb.vel_i.y(), 0.0);

            double h_ee = 0.0, b_e = 0.0;
            uint32_t pose_mask = 0;
            bool touched_ex0 = false, touched_ex1 = false, touched_td = false;
            double h_e_td = 0.0;
            auto touchPose = [&](int idx) -> Eigen::Matrix<double, 6, 1> & {
                const uint32_t bit = 1u << idx;
                if (!(pose_mask & bit)) { pose_mask |= bit; h_ep[idx].setZero(); }
                return h_ep[idx];
            };

            // Mono observations (cam0_0 -> cam0_j)
            for (uint32_t k = fb.mono_begin; k < fb.mono_end; ++k) {
                const auto &o = mono_obs_[k];
                const int j = o.j;
                const int opj = off_p[j];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_00[0][j] * pts_cam_i + kin_.t_cj_ci_00[0][j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) continue;
                const double inv_dep_j = 1.0 / dep_j;
                const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() * inv_dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() * inv_dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double sq = res.squaredNorm();
                if (!std::isfinite(sq)) continue;
                double rho0, w;
                evalHuber(sq, vis_huber_, rho0, w);

                Eigen::Matrix<double, 2, 3> reduce;
                reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                reduce = o.W * reduce;

                const Eigen::Matrix<double, 2, 3> red_R00 = reduce * kin_.R_cj_ci_00[0][j];
                const Eigen::Vector2d j_inv = red_R00 * (pts_i_td * neg_dep2);
                const Eigen::Vector2d w_j_inv = w * j_inv;
                const Eigen::Vector2d w_res = w * res;
                h_ee += j_inv.dot(w_j_inv);
                b_e += j_inv.dot(w_res);

                Eigen::Matrix<double, 2, 6> J_i, J_j;
                const Eigen::Matrix<double, 2, 3> J_pi = reduce * kin_.M0_Rj[j];
                J_i.leftCols<3>() = J_pi;
                J_i.rightCols<3>() = -mul2x3Skew(reduce * kin_.M0_RjRi[0][j], pts_imu_i);
                const Eigen::Vector3d pts_imu_j = kin_.ric[0] * pcj + state_.tic[0];
                J_j.leftCols<3>() = -J_pi;
                J_j.rightCols<3>() = mul2x3Skew(reduce * kin_.rict[0], pts_imu_j);

                addRemUpper6x6Self(op0, J_i, w);
                addRemUpper6x6Self(opj, J_j, w);
                addRemUpper6x6Cross(op0, J_i, opj, J_j, w);
                marg_b_rem_.segment<6>(op0).noalias() += J_i.transpose() * w_res;
                marg_b_rem_.segment<6>(opj).noalias() += J_j.transpose() * w_res;
                touchPose(0).noalias() += J_i.transpose() * w_j_inv;
                touchPose(j).noalias() += J_j.transpose() * w_j_inv;

                const Eigen::Vector2d j_td = red_R00 * (vel_i_3d * (-dep)) + o.W * o.vel_j;
                marg_A_rem_(off_t, off_t) += w * j_td.squaredNorm();
                marg_b_rem_(off_t) += j_td.dot(w_res);
                if (!touched_td) { touched_td = true; h_e_td = 0.0; }
                h_e_td += j_td.dot(w_j_inv);
                addRemUpper6x1Cross(op0, J_i, off_t, j_td, w);
                addRemUpper6x1Cross(opj, J_j, off_t, j_td, w);

                Eigen::Matrix<double, 3, 6> jaco_ex;
                jaco_ex.leftCols<3>() = kin_.M0_RjRi[0][j] - kin_.rict[0];
                const Eigen::Matrix3d &tmp_r = kin_.R_cj_ci_00[0][j];
                jaco_ex.rightCols<3>() = -tmp_r * Utility::skewSymmetric(pts_cam_i)
                    + Utility::skewSymmetric(tmp_r * pts_cam_i)
                    + Utility::skewSymmetric(kin_.t_cj_ci_00[0][j]);
                const Eigen::Matrix<double, 2, 6> J_ex0 = reduce * jaco_ex;
                addRemUpper6x6Self(oe0, J_ex0, w);
                marg_b_rem_.segment<6>(oe0).noalias() += J_ex0.transpose() * w_res;
                if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;
                addRemUpper6x6Cross(op0, J_i, oe0, J_ex0, w);
                addRemUpper6x6Cross(opj, J_j, oe0, J_ex0, w);
                addRemUpper6x1Cross(oe0, J_ex0, off_t, j_td, w);
            }

            // Stereo2 observations (cam0_0 -> cam1_j)
            for (uint32_t k = fb.st2_begin; k < fb.st2_end; ++k) {
                const auto &o = st2_obs_[k];
                const int j = o.j;
                const int opj = off_p[j];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_10[0][j] * pts_cam_i + kin_.t_cj_ci_10[0][j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) continue;
                const double inv_dep_j = 1.0 / dep_j;
                const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() * inv_dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() * inv_dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double sq = res.squaredNorm();
                if (!std::isfinite(sq)) continue;
                double rho0, w;
                evalHuber(sq, vis_huber_, rho0, w);

                Eigen::Matrix<double, 2, 3> reduce;
                reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                reduce = o.W * reduce;

                const Eigen::Matrix<double, 2, 3> red_R10 = reduce * kin_.R_cj_ci_10[0][j];
                const Eigen::Vector2d j_inv = red_R10 * (pts_i_td * neg_dep2);
                const Eigen::Vector2d w_j_inv = w * j_inv;
                const Eigen::Vector2d w_res = w * res;
                h_ee += j_inv.dot(w_j_inv);
                b_e += j_inv.dot(w_res);

                Eigen::Matrix<double, 2, 6> J_i, J_j;
                const Eigen::Matrix<double, 2, 3> J_pi = reduce * kin_.M1_Rj[j];
                J_i.leftCols<3>() = J_pi;
                J_i.rightCols<3>() = -mul2x3Skew(reduce * kin_.M1_RjRi[0][j], pts_imu_i);
                const Eigen::Vector3d pts_imu_j = kin_.ric[1] * pcj + state_.tic[1];
                J_j.leftCols<3>() = -J_pi;
                J_j.rightCols<3>() = mul2x3Skew(reduce * kin_.rict[1], pts_imu_j);

                addRemUpper6x6Self(op0, J_i, w);
                addRemUpper6x6Self(opj, J_j, w);
                addRemUpper6x6Cross(op0, J_i, opj, J_j, w);
                marg_b_rem_.segment<6>(op0).noalias() += J_i.transpose() * w_res;
                marg_b_rem_.segment<6>(opj).noalias() += J_j.transpose() * w_res;
                touchPose(0).noalias() += J_i.transpose() * w_j_inv;
                touchPose(j).noalias() += J_j.transpose() * w_j_inv;

                const Eigen::Vector2d j_td = red_R10 * (vel_i_3d * (-dep)) + o.W * o.vel_j;
                marg_A_rem_(off_t, off_t) += w * j_td.squaredNorm();
                marg_b_rem_(off_t) += j_td.dot(w_res);
                if (!touched_td) { touched_td = true; h_e_td = 0.0; }
                h_e_td += j_td.dot(w_j_inv);
                addRemUpper6x1Cross(op0, J_i, off_t, j_td, w);
                addRemUpper6x1Cross(opj, J_j, off_t, j_td, w);

                Eigen::Matrix<double, 2, 6> J_ex0, J_ex1;
                J_ex0.leftCols<3>() = reduce * kin_.M1_RjRi[0][j];
                J_ex0.rightCols<3>() = -mul2x3Skew(red_R10, pts_cam_i);
                addRemUpper6x6Self(oe0, J_ex0, w);
                marg_b_rem_.segment<6>(oe0).noalias() += J_ex0.transpose() * w_res;
                if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;
                addRemUpper6x6Cross(op0, J_i, oe0, J_ex0, w);
                addRemUpper6x6Cross(opj, J_j, oe0, J_ex0, w);
                addRemUpper6x1Cross(oe0, J_ex0, off_t, j_td, w);

                if (oe1 >= 0) {
                    J_ex1.leftCols<3>() = -reduce * kin_.rict[1];
                    J_ex1.rightCols<3>() = mul2x3Skew(reduce, pcj);
                    addRemUpper6x6Self(oe1, J_ex1, w);
                    marg_b_rem_.segment<6>(oe1).noalias() += J_ex1.transpose() * w_res;
                    if (!touched_ex1) { touched_ex1 = true; h_e_ex1.setZero(); }
                    h_e_ex1.noalias() += J_ex1.transpose() * w_j_inv;
                    addRemUpper6x6Cross(op0, J_i, oe1, J_ex1, w);
                    addRemUpper6x6Cross(opj, J_j, oe1, J_ex1, w);
                    addRemUpper6x6Cross(oe0, J_ex0, oe1, J_ex1, w);
                    addRemUpper6x1Cross(oe1, J_ex1, off_t, j_td, w);
                }
            }

            // Stereo1 observation (same-frame cam0_0 -> cam1_0)
            if (fb.st1_idx >= 0) {
                const auto &o = st1_obs_[fb.st1_idx];
                const Eigen::Vector3d pts_cam_i_raw = fb.pts_i * dep;
                const Eigen::Vector3d pcj = kin_.R_c1_c0 * pts_cam_i_raw + kin_.t_c1_c0;
                const double dep_j = pcj.z();
                if (std::isfinite(dep_j) && std::fabs(dep_j) >= 1e-12) {
                    const double inv_dep_j = 1.0 / dep_j;
                    const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                    const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                        pcj.x() * inv_dep_j - o.pts_j.x(),
                        pcj.y() * inv_dep_j - o.pts_j.y());
                    const double sq = res.squaredNorm();
                    if (std::isfinite(sq)) {
                        double rho0, w;
                        evalHuber(sq, vis_huber_, rho0, w);

                        Eigen::Matrix<double, 2, 3> reduce;
                        reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                        reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                        reduce = o.W * reduce;

                        const Eigen::Matrix<double, 2, 3> red_R10 = reduce * kin_.R_c1_c0;
                        const Eigen::Vector2d j_inv = red_R10 * (fb.pts_i * neg_dep2);
                        const Eigen::Vector2d w_j_inv = w * j_inv;
                        const Eigen::Vector2d w_res = w * res;
                        h_ee += j_inv.dot(w_j_inv);
                        b_e += j_inv.dot(w_res);

                        Eigen::Matrix<double, 2, 6> J_ex0, J_ex1;
                        J_ex0.leftCols<3>() = reduce * kin_.rict[1];
                        J_ex0.rightCols<3>() = -mul2x3Skew(red_R10, pts_cam_i_raw);
                        addRemUpper6x6Self(oe0, J_ex0, w);
                        marg_b_rem_.segment<6>(oe0).noalias() += J_ex0.transpose() * w_res;
                        if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                        h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;

                        if (oe1 >= 0) {
                            J_ex1.leftCols<3>() = -reduce * kin_.rict[1];
                            J_ex1.rightCols<3>() = mul2x3Skew(reduce, pcj);
                            addRemUpper6x6Self(oe1, J_ex1, w);
                            marg_b_rem_.segment<6>(oe1).noalias() += J_ex1.transpose() * w_res;
                            if (!touched_ex1) { touched_ex1 = true; h_e_ex1.setZero(); }
                            h_e_ex1.noalias() += J_ex1.transpose() * w_j_inv;
                            addRemUpper6x6Cross(oe0, J_ex0, oe1, J_ex1, w);
                        }
                    }
                }
            }

            // On-the-fly exact 1x1 scalar Schur elimination of feature f onto upper triangle of marg_A_rem_!
            if (h_ee <= kMargEps || !std::isfinite(h_ee)) continue;
            const double inv_d = 1.0 / h_ee;
            const double be_inv = b_e * inv_d;

            // Gather touched blocks in strictly ascending offset order: Pose[0..W], Ex[0], Ex[1], Td.
            int blk_off[kMaxFeatureBlocks];
            int blk_sz[kMaxFeatureBlocks];
            double vals[kMaxFeatureVals];
            int nb = 0, vpos = 0;
            for (int p = 0; p < n_frames_; ++p) {
                if (pose_mask & (1u << p)) {
                    blk_off[nb] = off_p[p];
                    blk_sz[nb] = 6;
                    std::memcpy(vals + vpos, h_ep[p].data(), 6 * sizeof(double));
                    vpos += 6;
                    ++nb;
                }
            }
            if (touched_ex0) {
                blk_off[nb] = oe0;
                blk_sz[nb] = 6;
                std::memcpy(vals + vpos, h_e_ex0.data(), 6 * sizeof(double));
                vpos += 6;
                ++nb;
            }
            if (touched_ex1) {
                blk_off[nb] = oe1;
                blk_sz[nb] = 6;
                std::memcpy(vals + vpos, h_e_ex1.data(), 6 * sizeof(double));
                vpos += 6;
                ++nb;
            }
            if (touched_td) {
                blk_off[nb] = off_t;
                blk_sz[nb] = 1;
                vals[vpos] = h_e_td;
                vpos += 1;
                ++nb;
            }

            int pa = 0;
            for (int a = 0; a < nb; ++a) {
                const int oa = blk_off[a];
                const int sza = blk_sz[a];
                const double *va = vals + pa;
                if (sza == 6) {
                    const Eigen::Matrix<double, 6, 1> va6 = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(va);
                    const Eigen::Matrix<double, 6, 1> va6_inv = va6 * inv_d;
                    marg_b_rem_.segment<6>(oa).noalias() -= va6 * be_inv;
                    for (int c = 0; c < 6; ++c) {
                        const double vc = va6_inv(c);
                        double *col_ptr = &marg_A_rem_(oa, oa + c);
                        for (int r = 0; r <= c; ++r) col_ptr[r] -= va6(r) * vc;
                    }
                    int pb = pa + 6;
                    for (int b = a + 1; b < nb; ++b) {
                        const int ob = blk_off[b];
                        const int szb = blk_sz[b];
                        const double *vb = vals + pb;
                        if (szb == 6) {
                            const Eigen::Matrix<double, 6, 1> vb6 = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(vb);
                            marg_A_rem_.block<6, 6>(oa, ob).noalias() -= va6_inv * vb6.transpose();
                        } else {
                            marg_A_rem_.block<6, 1>(oa, ob).noalias() -= va6_inv * vb[0];
                        }
                        pb += szb;
                    }
                } else {
                    marg_b_rem_(oa) -= va[0] * be_inv;
                    marg_A_rem_(oa, oa) -= (va[0] * inv_d) * va[0];
                }
                pa += sza;
            }
        }

        // 4) Mirror upper triangle to lower, Schur-eliminate tiny m_p x m_p (<= 15x15),
        //    and factor the resulting n_keep x n_keep prior via pivoted LDLT.
        for (int c = 0; c < rem; ++c) {
            for (int r = 0; r < c; ++r) {
                marg_A_rem_(c, r) = marg_A_rem_(r, c);
            }
        }

        Eigen::MatrixXd A_new;
        Eigen::VectorXd b_new;
        if (m_p > 0) {
            const Eigen::MatrixXd Amm_p = marg_A_rem_.topLeftCorner(m_p, m_p);
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm_p);
            const Eigen::MatrixXd Amm_p_inv = saes.eigenvectors() *
                Eigen::VectorXd((saes.eigenvalues().array() > kMargEps).select(saes.eigenvalues().array().inverse(), 0.0)).asDiagonal() *
                saes.eigenvectors().transpose();
            const auto bmm_p = marg_b_rem_.head(m_p);
            const auto Amr_p = marg_A_rem_.block(0, m_p, m_p, n_keep);
            const auto Arm_p = marg_A_rem_.block(m_p, 0, n_keep, m_p);
            const auto Arr_p = marg_A_rem_.bottomRightCorner(n_keep, n_keep);
            const auto brr_p = marg_b_rem_.tail(n_keep);
            A_new.noalias() = Arr_p - Arm_p * Amm_p_inv * Amr_p;
            b_new.noalias() = brr_p - Arm_p * (Amm_p_inv * bmm_p);
        } else {
            A_new = marg_A_rem_;
            b_new = marg_b_rem_;
        }

        return factorAndPopulateMargInfo(A_new, b_new, m_total, n_keep, kept, n_kept, out_info);
    }

    /**
     * Zero-allocation MARGIN_SECOND_NEW marginalization: drops para_Pose[WINDOW_SIZE - 1]
     * directly from last_marginalization_info's cached (A_prev, b_prev) via a 6x6 Schur
     * complement + pivoted LDLT.
     */
    std::vector<double *> marginalizeSecondNew(
        double para_Pose[kMaxFrames][SIZE_POSE],
        double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double para_Td[1][1],
        double para_Feature[][SIZE_FEATURE],
        int drop_pose_slot,
        MarginalizationInfo *out_info) {
        constexpr double kMargEps = 1e-8;
        if (!marg_info_ || !marg_info_->valid || marg_blocks_.empty()) {
            out_info->m = 0;
            out_info->n = 0;
            out_info->valid = false;
            return {};
        }

        refreshStateFromArrays(para_Pose, para_SpeedBias, para_Ex_Pose, para_Td[0][0], para_Feature);
        const int np = marg_info_->n;
        marg_dx_.resize(np);
        marg_r_.resize(np);
        computeMargDxAndResidual(state_);

        Eigen::MatrixXd A_prev_fallback;
        const Eigen::MatrixXd *A_prev_ptr = nullptr;
        Eigen::VectorXd g_prev(np);
        if (marg_info_->has_cached_ab && marg_info_->cached_A.rows() == np) {
            A_prev_ptr = &marg_info_->cached_A;
            g_prev.noalias() = marg_info_->cached_b + marg_info_->cached_A * marg_dx_;
        } else {
            A_prev_fallback.noalias() = marg_info_->linearized_jacobians.transpose() * marg_info_->linearized_jacobians;
            A_prev_ptr = &A_prev_fallback;
            g_prev.noalias() = marg_info_->linearized_jacobians.transpose() * marg_r_;
        }
        const Eigen::MatrixXd &A_prev = *A_prev_ptr;

        struct KeptSpec {
            double *src_ptr;
            double *shifted_ptr;
            int gsize;
            int col_off;
        };
        KeptSpec kept[kMaxFrames * 2 + kMaxCams + 1];
        int n_kept = 0;

        const int nb = static_cast<int>(marg_blocks_.size());
        std::vector<int> mapped_off(nb, -1);
        int drop_idx = -1;
        for (int k = 0; k < nb; ++k) {
            if (marg_blocks_[k].kind == MargBlock::POSE && marg_blocks_[k].slot == drop_pose_slot) {
                drop_idx = k;
                mapped_off[k] = 0;
                break;
            }
        }
        if (drop_idx < 0) {
            out_info->m = 0;
            out_info->n = 0;
            out_info->valid = false;
            return {};
        }

        const int m_p = 6;
        int pos = m_p;
        for (int k = 0; k < nb; ++k) {
            if (k == drop_idx) continue;
            const auto &mb = marg_blocks_[k];
            mapped_off[k] = pos;
            double *src_p = nullptr;
            double *shf_p = nullptr;
            if (mb.kind == MargBlock::POSE) {
                src_p = para_Pose[mb.slot];
                shf_p = (mb.slot == n_frames_ - 1) ? para_Pose[mb.slot - 1] : para_Pose[mb.slot];
            } else if (mb.kind == MargBlock::SB) {
                src_p = para_SpeedBias[mb.slot];
                shf_p = (mb.slot == n_frames_ - 1) ? para_SpeedBias[mb.slot - 1] : para_SpeedBias[mb.slot];
            } else if (mb.kind == MargBlock::EX) {
                src_p = para_Ex_Pose[mb.slot];
                shf_p = para_Ex_Pose[mb.slot];
            } else if (mb.kind == MargBlock::TD) {
                src_p = para_Td[0];
                shf_p = para_Td[0];
            }
            kept[n_kept++] = {src_p, shf_p, mb.size, pos - m_p};
            pos += mb.lsz;
        }
        const int n_keep = pos - m_p;
        const int rem = pos;

        marg_A_rem_.resize(rem, rem);
        marg_b_rem_.resize(rem);
        for (int a = 0; a < nb; ++a) {
            const int oa = mapped_off[a];
            const int ca = marg_blocks_[a].col_idx;
            const int la = marg_blocks_[a].lsz;
            marg_b_rem_.segment(oa, la) = g_prev.segment(ca, la);
            for (int b = 0; b < nb; ++b) {
                const int ob = mapped_off[b];
                const int cb = marg_blocks_[b].col_idx;
                const int lb = marg_blocks_[b].lsz;
                marg_A_rem_.block(oa, ob, la, lb) = A_prev.block(ca, cb, la, lb);
            }
        }

        const Eigen::MatrixXd Amm_p = 0.5 * (marg_A_rem_.topLeftCorner(m_p, m_p) +
                                             marg_A_rem_.topLeftCorner(m_p, m_p).transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> saes(Amm_p);
        const Eigen::MatrixXd Amm_p_inv = saes.eigenvectors() *
            Eigen::VectorXd((saes.eigenvalues().array() > kMargEps).select(saes.eigenvalues().array().inverse(), 0.0)).asDiagonal() *
            saes.eigenvectors().transpose();
        const auto bmm_p = marg_b_rem_.head(m_p);
        const auto Amr_p = marg_A_rem_.block(0, m_p, m_p, n_keep);
        const auto Arm_p = marg_A_rem_.block(m_p, 0, n_keep, m_p);
        const auto Arr_p = marg_A_rem_.bottomRightCorner(n_keep, n_keep);
        const auto brr_p = marg_b_rem_.tail(n_keep);

        Eigen::MatrixXd A_new = Arr_p - Arm_p * Amm_p_inv * Amr_p;
        Eigen::VectorXd b_new = brr_p - Arm_p * (Amm_p_inv * bmm_p);
        return factorAndPopulateMargInfo(A_new, b_new, m_p, n_keep, kept, n_kept, out_info);
    }

  private:
    void refreshStateFromArrays(
        const double para_Pose[kMaxFrames][SIZE_POSE],
        const double para_SpeedBias[kMaxFrames][SIZE_SPEEDBIAS],
        const double para_Ex_Pose[kMaxCams][SIZE_POSE],
        double td_val,
        const double para_Feature[][SIZE_FEATURE]) {
        for (int i = 0; i < n_frames_; ++i) {
            state_.P[i] = Eigen::Vector3d(para_Pose[i][0], para_Pose[i][1], para_Pose[i][2]);
            state_.Q[i] = Eigen::Quaterniond(para_Pose[i][6], para_Pose[i][3], para_Pose[i][4], para_Pose[i][5]);
            if (use_imu_) {
                state_.SB[i] = Eigen::Map<const Eigen::Matrix<double, 9, 1>>(para_SpeedBias[i]);
            }
        }
        for (int c = 0; c < n_cams_; ++c) {
            state_.tic[c] = Eigen::Vector3d(para_Ex_Pose[c][0], para_Ex_Pose[c][1], para_Ex_Pose[c][2]);
            state_.qic[c] = Eigen::Quaterniond(para_Ex_Pose[c][6], para_Ex_Pose[c][3], para_Ex_Pose[c][4], para_Ex_Pose[c][5]);
        }
        state_.td = td_val;
        const int ne = static_cast<int>(features_.size());
        state_.inv_dep.resize(ne);
        for (int f = 0; f < ne; ++f) {
            state_.inv_dep[f] = para_Feature[features_[f].para_idx][0];
        }
    }

    template <typename KeptSpecT>
    std::vector<double *> factorAndPopulateMargInfo(
        const Eigen::MatrixXd &A_in,
        const Eigen::VectorXd &b_in,
        int m_total,
        int n_keep,
        const KeptSpecT *kept,
        int n_kept,
        MarginalizationInfo *out) {
        out->m = m_total;
        out->n = n_keep;
        out->valid = true;

        Eigen::MatrixXd A_sym = 0.5 * (A_in + A_in.transpose());
        out->factorPrior(A_sym, b_in);

        std::vector<double *> keep_addrs;
        keep_addrs.reserve(n_kept);
        out->keep_block_size.clear();
        out->keep_block_idx.clear();
        out->keep_block_data.clear();
        out->keep_block_size.reserve(n_kept);
        out->keep_block_idx.reserve(n_kept);
        out->keep_block_data.reserve(n_kept);
        int sum_sz = 0;
        for (int k = 0; k < n_kept; ++k) {
            const int gsz = kept[k].gsize;
            double *copy = new double[gsz];
            std::memcpy(copy, kept[k].src_ptr, sizeof(double) * gsz);
            out->parameter_block_data[reinterpret_cast<long>(kept[k].src_ptr)] = copy;
            out->keep_block_size.push_back(gsz);
            out->keep_block_idx.push_back(m_total + kept[k].col_off);
            out->keep_block_data.push_back(copy);
            keep_addrs.push_back(kept[k].shifted_ptr);
            sum_sz += gsz;
        }
        out->sum_block_size = sum_sz;
        return keep_addrs;
    }
    struct State {
        Eigen::Vector3d P[kMaxFrames];
        Eigen::Quaterniond Q[kMaxFrames];
        Eigen::Matrix<double, 9, 1> SB[kMaxFrames];
        Eigen::Vector3d tic[kMaxCams];
        Eigen::Quaterniond qic[kMaxCams];
        double td = 0.0;
        std::vector<double> inv_dep;
    };

    struct KinematicsCache {
        Eigen::Matrix3d R[kMaxFrames];
        Eigen::Matrix3d Rt[kMaxFrames];
        Eigen::Matrix3d ric[kMaxCams];
        Eigen::Matrix3d rict[kMaxCams];
        Eigen::Matrix3d M0_Rj[kMaxFrames];
        Eigen::Matrix3d M1_Rj[kMaxFrames];
        Eigen::Matrix3d M0_RjRi[kMaxFrames][kMaxFrames];
        Eigen::Matrix3d M1_RjRi[kMaxFrames][kMaxFrames];
        Eigen::Matrix3d R_cj_ci_00[kMaxFrames][kMaxFrames];
        Eigen::Vector3d t_cj_ci_00[kMaxFrames][kMaxFrames];
        Eigen::Matrix3d R_cj_ci_10[kMaxFrames][kMaxFrames];
        Eigen::Vector3d t_cj_ci_10[kMaxFrames][kMaxFrames];
        Eigen::Matrix3d R_c1_c0;
        Eigen::Vector3d t_c1_c0;
    };

    struct MargBlock {
        enum Kind { UNKNOWN = 0, POSE, SB, EX, TD };
        Kind kind = UNKNOWN;
        int slot = -1;
        int col_idx = 0;
        int size = 0;
        int lsz = 0;
        int f_off = -1;
        int act_off = 0;
        const double *x0 = nullptr;
    };

    struct ImuEntry {
        int i = 0, j = 0;
        IntegrationBase *pi = nullptr;
        Eigen::Matrix<double, 15, 15> sqrt_info;
    };

    struct BiasContEntry {
        int i = 0, j = 0;
        double inv_sig_ba = 0.0;
        double inv_sig_bg = 0.0;
    };

    struct ZuptPoseEntry {
        int i = 0, j = 0;
        double inv_sig = 0.0;
        double huber_delta = 1.5;
    };

    struct ZuptVelEntry {
        int k = 0;
        double inv_sig = 0.0;
        double huber_delta = 1.5;
    };

    struct FeatureBlock {
        int host_frame = 0;
        int para_idx = 0;
        Eigen::Vector3d pts_i;
        Eigen::Vector2d vel_i;
        double td_i = 0.0;
        uint32_t mono_begin = 0, mono_end = 0;
        uint32_t st2_begin = 0, st2_end = 0;
        int32_t st1_idx = -1;
        int32_t laser_host_idx = -1;
        int32_t laser_cross_idx = -1;
    };

    struct MonoObs {
        int j = 0;
        Eigen::Vector2d pts_j;
        Eigen::Vector2d vel_j;
        double td_j = 0.0;
        Eigen::Matrix2d W;
    };

    struct Stereo2Obs {
        int j = 0;
        Eigen::Vector2d pts_j;
        Eigen::Vector2d vel_j;
        double td_j = 0.0;
        Eigen::Matrix2d W;
    };

    struct Stereo1Obs {
        Eigen::Vector2d pts_j;
        Eigen::Matrix2d W;
    };

    struct LaserHostEntry {
        double inv_dep_meas = 0.0;
        double inv_sig = 0.0;
        double cauchy_sq = 1.0;
    };

    struct LaserCrossEntry {
        int j = 0;
        double z_meas = 0.0;
        double inv_sig = 0.0;
        double cauchy_sq = 1.0;
        bool has_rs = false;
        Eigen::Matrix3d R_rs_T = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_rs_shift = Eigen::Vector3d::Zero();
    };

    static inline Eigen::Matrix3d expSO3Small(const Eigen::Vector3d &w) {
        const double th = w.norm();
        Eigen::Matrix3d K;
        K << 0.0, -w.z(), w.y(),
             w.z(), 0.0, -w.x(),
             -w.y(), w.x(), 0.0;
        if (th < 1e-7) {
            return Eigen::Matrix3d::Identity() + K + 0.5 * K * K;
        }
        const double s = std::sin(th) / th;
        const double c = (1.0 - std::cos(th)) / (th * th);
        return Eigen::Matrix3d::Identity() + s * K + c * (K * K);
    }

    struct SplatEntry {
        int w = 0;
        Eigen::Vector3d p_w;
        Eigen::Vector2d uv_norm;
        Eigen::Matrix2d W;
        double huber_delta = 1.5;
    };

    struct FeatureSchur {
        double h_ee = 0.0;
        double b_e = 0.0;
        uint8_t n_blocks = 0;
        int16_t blk_off[kMaxFeatureBlocks];
        uint8_t blk_sz[kMaxFeatureBlocks];
        double h_ef_vals[kMaxFeatureVals];
    };

    struct alignas(64) WorkerScratch {
        Eigen::MatrixXd H_ff;
        Eigen::VectorXd b_f;
        double cost2 = 0.0;
        bool ok = true;
    };

    enum class TaskKind : int {
        NONE = 0,
        EVAL_COST,
        EVAL_FULL,
        SCHUR_ELIM,
        BACK_SUB
    };

    // Exact HuberLoss(delta) rho_0 and IRLS weight w = rho_1 (cost-only path).
    static inline void evalHuber(double sq_norm, double delta, double &rho0, double &w) {
        const double d2 = delta * delta;
        if (sq_norm <= d2) {
            rho0 = sq_norm;
            w = 1.0;
        } else {
            const double u = std::sqrt(sq_norm);
            rho0 = 2.0 * delta * u - d2;
            w = delta / u;
        }
    }

    // 2D HuberLoss(delta) with Triggs 2nd-order Gauss-Newton Hessian correction:
    //   W_Triggs = w * (I_2 - (1 - gamma) * r_hat * r_hat^T) = w * P^T * P
    //   P        = I_2 - (1 - sqrt(gamma)) * r_hat * r_hat^T
    // Left-multiplying J by P gives exact Hessian w * (P*J)^T * (P*J) = J^T W_Triggs J,
    // and using w_res_grad = (w / sqrt(gamma)) * res gives exact gradient
    // (P*J)^T * w_res_grad = J^T * (w / sqrt(gamma)) * (P * res) = w * J^T * res!
    // For inliers (sq_norm <= delta^2): use_proj = false, zero extra FLOPs.
    static inline void evalHuber2DTriggs(
        const Eigen::Vector2d &res, double sq_norm, double delta,
        bool use_triggs, double sqrt_gamma,
        double &rho0, double &w, bool &use_proj, Eigen::Matrix2d &P, Eigen::Vector2d &w_res_grad) {
        const double d2 = delta * delta;
        if (sq_norm <= d2) {
            rho0 = sq_norm;
            w = 1.0;
            use_proj = false;
            w_res_grad = res;
        } else {
            const double u = std::sqrt(sq_norm);
            rho0 = 2.0 * delta * u - d2;
            w = delta / u;
            if (use_triggs && sqrt_gamma < 1.0) {
                const double beta_over_sq = (1.0 - sqrt_gamma) / sq_norm;
                const double rx = res.x(), ry = res.y();
                P(0, 0) = 1.0 - beta_over_sq * rx * rx;
                P(0, 1) = -beta_over_sq * rx * ry;
                P(1, 0) = P(0, 1);
                P(1, 1) = 1.0 - beta_over_sq * ry * ry;
                use_proj = true;
                w_res_grad = (w / sqrt_gamma) * res;
            } else {
                use_proj = false;
                w_res_grad = w * res;
            }
        }
    }

    // 3D HuberLoss(delta) with Triggs 2nd-order 3x3 Hessian weight matrix W = w * (I_3 - (1-gamma) r_hat r_hat^T).
    static inline void evalHuber3DTriggs(
        const Eigen::Vector3d &res, double sq_norm, double delta,
        bool use_triggs, double gamma,
        double &rho0, double &w, Eigen::Matrix3d &W_hess) {
        const double d2 = delta * delta;
        if (sq_norm <= d2) {
            rho0 = sq_norm;
            w = 1.0;
            W_hess = Eigen::Matrix3d::Identity();
        } else {
            const double u = std::sqrt(sq_norm);
            rho0 = 2.0 * delta * u - d2;
            w = delta / u;
            if (use_triggs && gamma < 1.0) {
                W_hess = w * (Eigen::Matrix3d::Identity() - ((1.0 - gamma) / sq_norm) * (res * res.transpose()));
            } else {
                W_hess = w * Eigen::Matrix3d::Identity();
            }
        }
    }

    // Exact CauchyLoss(delta) rho_0 and IRLS weight w = rho_1 (cost-only path).
    static inline void evalCauchy(double sq_norm, double c_sq, double &rho0, double &w) {
        const double inv_t = 1.0 / (1.0 + sq_norm / c_sq);
        rho0 = c_sq * std::log(1.0 + sq_norm / c_sq);
        w = inv_t;
    }

    // 1D CauchyLoss(delta) with Triggs 2nd-order scalar Hessian weight:
    //   rho'(s) + 2 s rho''(s) = w * (1 - s/c^2) / (1 + s/c^2), floored at gamma * w > 0.
    static inline void evalCauchy1DTriggs(
        double sq_norm, double c_sq, bool use_triggs, double gamma,
        double &rho0, double &w_grad, double &w_hess) {
        const double u = sq_norm / c_sq;
        const double inv_t = 1.0 / (1.0 + u);
        rho0 = c_sq * std::log(1.0 + u);
        w_grad = inv_t;
        if (use_triggs && gamma < 1.0) {
            const double triggs_scale = (1.0 - u) * inv_t;
            w_hess = w_grad * std::max(gamma, triggs_scale);
        } else {
            w_hess = w_grad;
        }
    }

    // Computes M * skew(p) where M is 2x3: row r of (M * skew(p)) is (M.row(r) x p).
    static inline Eigen::Matrix<double, 2, 3> mul2x3Skew(const Eigen::Matrix<double, 2, 3> &M,
                                                         const Eigen::Vector3d &p) {
        Eigen::Matrix<double, 2, 3> out;
        out(0, 0) = M(0, 1) * p.z() - M(0, 2) * p.y();
        out(0, 1) = M(0, 2) * p.x() - M(0, 0) * p.z();
        out(0, 2) = M(0, 0) * p.y() - M(0, 1) * p.x();
        out(1, 0) = M(1, 1) * p.z() - M(1, 2) * p.y();
        out(1, 1) = M(1, 2) * p.x() - M(1, 0) * p.z();
        out(1, 2) = M(1, 0) * p.y() - M(1, 1) * p.x();
        return out;
    }

    static inline Eigen::RowVector3d mul1x3Skew(const Eigen::RowVector3d &m, const Eigen::Vector3d &p) {
        return Eigen::RowVector3d(
            m(1) * p.z() - m(2) * p.y(),
            m(2) * p.x() - m(0) * p.z(),
            m(0) * p.y() - m(1) * p.x());
    }

    // Accumulate w * (Ja^T * Jb) into the upper triangle of target H matrix.
    static inline void addUpper6x6Self(Eigen::MatrixXd &H_dst, int off,
                                       const Eigen::Matrix<double, 2, 6> &J, double w) {
        const Eigen::Matrix<double, 2, 6> wJ = w * J;
        for (int c = 0; c < 6; ++c) {
            for (int r = 0; r <= c; ++r) {
                H_dst(off + r, off + c) += J(0, r) * wJ(0, c) + J(1, r) * wJ(1, c);
            }
        }
    }

    static inline void addUpper6x6Cross(Eigen::MatrixXd &H_dst, int off_a,
                                        const Eigen::Matrix<double, 2, 6> &Ja,
                                        int off_b, const Eigen::Matrix<double, 2, 6> &Jb, double w) {
        if (off_a < off_b) {
            H_dst.block<6, 6>(off_a, off_b).noalias() += (w * Ja.transpose()) * Jb;
        } else {
            H_dst.block<6, 6>(off_b, off_a).noalias() += (w * Jb.transpose()) * Ja;
        }
    }

    static inline void addUpper6x1Cross(Eigen::MatrixXd &H_dst, int off_a,
                                        const Eigen::Matrix<double, 2, 6> &Ja,
                                        int off_b, const Eigen::Vector2d &jb, double w) {
        // off_td_ is always > off_pose_ / off_ex_, but keep branch-safe anyway.
        if (off_a < off_b) {
            H_dst.block<6, 1>(off_a, off_b).noalias() += Ja.transpose() * (w * jb);
        } else {
            H_dst.block<1, 6>(off_b, off_a).noalias() += (w * jb.transpose()) * Ja;
        }
    }

    static inline void cpuRelax() {
#if defined(__aarch64__) || defined(__arm__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
        asm volatile("pause" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void ensureWorkers(int needed_workers) {
        const int target = std::clamp(needed_workers, 0, kMaxWorkers);
        const uint64_t init_ep = pool_epoch_;
        while (static_cast<int>(pool_workers_.size()) < target) {
            const int w_idx = static_cast<int>(pool_workers_.size());
            pool_workers_.emplace_back([this, w_idx, init_ep]() { workerLoop(w_idx, init_ep); });
        }
    }

    void shutdownWorkers() {
        if (pool_workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            pool_stop_ = true;
            pool_stop_atomic_.store(true, std::memory_order_release);
            pool_in_batch_.store(false, std::memory_order_release);
        }
        pool_cv_.notify_all();
        for (auto &t : pool_workers_) {
            if (t.joinable()) t.join();
        }
        pool_workers_.clear();
    }

    void prepareParallelPlan(int n_threads) {
        const int ne = static_cast<int>(features_.size());
        f_slice_[0] = 0;
        if (ne == 0 || n_threads <= 1) {
            for (int t = 1; t <= n_threads; ++t) f_slice_[t] = ne;
        } else {
            uint64_t total_w = 0;
            for (int f = 0; f < ne; ++f) {
                const auto &fb = features_[f];
                total_w += 1u + (fb.mono_end - fb.mono_begin) + (fb.st2_end - fb.st2_begin)
                         + (fb.st1_idx >= 0 ? 1u : 0u)
                         + (fb.laser_host_idx >= 0 ? 1u : 0u)
                         + (fb.laser_cross_idx >= 0 ? 1u : 0u);
            }
            uint64_t cum = 0;
            int f_cur = 0;
            for (int t = 1; t < n_threads; ++t) {
                const uint64_t target = (total_w * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_threads);
                while (f_cur < ne && cum < target) {
                    const auto &fb = features_[f_cur];
                    cum += 1u + (fb.mono_end - fb.mono_begin) + (fb.st2_end - fb.st2_begin)
                         + (fb.st1_idx >= 0 ? 1u : 0u)
                         + (fb.laser_host_idx >= 0 ? 1u : 0u)
                         + (fb.laser_cross_idx >= 0 ? 1u : 0u);
                    ++f_cur;
                }
                f_slice_[t] = f_cur;
            }
            f_slice_[n_threads] = ne;
        }
        for (int t = 0; t <= n_threads; ++t) schur_slice_[t] = f_slice_[t];

        const int ns = static_cast<int>(splat_obs_.size());
        for (int t = 0; t <= n_threads; ++t) {
            s_slice_[t] = (ns * t) / n_threads;
        }
    }

    void updateSchurPlan(int n_threads) {
        const int ne = static_cast<int>(features_.size());
        schur_slice_[0] = 0;
        if (ne == 0 || n_threads <= 1) {
            for (int t = 1; t <= n_threads; ++t) schur_slice_[t] = ne;
            return;
        }
        uint64_t total_w = 0;
        for (int f = 0; f < ne; ++f) {
            const uint64_t nb = schur_buf_[f].n_blocks;
            total_w += 1u + (nb * (nb + 1u)) / 2u;
        }
        uint64_t cum = 0;
        int f_cur = 0;
        for (int t = 1; t < n_threads; ++t) {
            const uint64_t target = (total_w * static_cast<uint64_t>(t)) / static_cast<uint64_t>(n_threads);
            while (f_cur < ne && cum < target) {
                const uint64_t nb = schur_buf_[f_cur].n_blocks;
                cum += 1u + (nb * (nb + 1u)) / 2u;
                ++f_cur;
            }
            schur_slice_[t] = f_cur;
        }
        schur_slice_[n_threads] = ne;
    }

    void zeroVisHessian(Eigen::MatrixXd &H, Eigen::VectorXd &b) const {
        if (pose_end_ > 0) {
            b.head(pose_end_).setZero();
            for (int c = 0; c < pose_end_; ++c) {
                std::memset(&H(0, c), 0, static_cast<size_t>(c + 1) * sizeof(double));
            }
        }
        const int tail_len = nf_ - tail_start_;
        if (tail_len > 0) {
            b.segment(tail_start_, tail_len).setZero();
            for (int c = tail_start_; c < nf_; ++c) {
                if (pose_end_ > 0) {
                    std::memset(&H(0, c), 0, static_cast<size_t>(pose_end_) * sizeof(double));
                }
                const int diag_rows = c - tail_start_ + 1;
                std::memset(&H(tail_start_, c), 0, static_cast<size_t>(diag_rows) * sizeof(double));
            }
        }
    }

    template <bool SubH>
    void reduceVisHessian(Eigen::MatrixXd &dstH, Eigen::VectorXd &dstB,
                          const Eigen::MatrixXd &srcH, const Eigen::VectorXd &srcB) const {
        if (pose_end_ > 0) {
            dstB.head(pose_end_) += srcB.head(pose_end_);
            for (int c = 0; c < pose_end_; ++c) {
                double *d = &dstH(0, c);
                const double *s = &srcH(0, c);
                if constexpr (SubH) {
                    for (int r = 0; r <= c; ++r) d[r] -= s[r];
                } else {
                    for (int r = 0; r <= c; ++r) d[r] += s[r];
                }
            }
        }
        const int tail_len = nf_ - tail_start_;
        if (tail_len > 0) {
            dstB.segment(tail_start_, tail_len) += srcB.segment(tail_start_, tail_len);
            for (int c = tail_start_; c < nf_; ++c) {
                if (pose_end_ > 0) {
                    double *d = &dstH(0, c);
                    const double *s = &srcH(0, c);
                    if constexpr (SubH) {
                        for (int r = 0; r < pose_end_; ++r) d[r] -= s[r];
                    } else {
                        for (int r = 0; r < pose_end_; ++r) d[r] += s[r];
                    }
                }
                double *d2 = &dstH(tail_start_, c);
                const double *s2 = &srcH(tail_start_, c);
                const int diag_rows = c - tail_start_ + 1;
                if constexpr (SubH) {
                    for (int r = 0; r < diag_rows; ++r) d2[r] -= s2[r];
                } else {
                    for (int r = 0; r < diag_rows; ++r) d2[r] += s2[r];
                }
            }
        }
    }

    void workerLoop(int w_idx, uint64_t init_epoch) {
#if defined(__linux__)
        char tag[24];
        std::snprintf(tag, sizeof(tag), "vio-schur-%d", w_idx);
        bool pinned_laser_suppressed = supervins::isLaserSearchSuppressed();
        supervins::pinCurrentThreadToCluster(
            supervins::vioBackendCluster(pinned_laser_suppressed),
            tag,
            supervins::vioBackendNice(pinned_laser_suppressed));
#endif
        const int tid = w_idx + 1;
        uint64_t seen_epoch = init_epoch;
        for (;;) {
            if (pool_stop_atomic_.load(std::memory_order_acquire)) break;

            uint64_t word = 0;
            bool got_work = false;
            if (pool_spin_enabled_ && pool_in_batch_.load(std::memory_order_acquire)) {
                for (int spin = 0; spin < 1024; ++spin) {
                    if (pool_stop_atomic_.load(std::memory_order_acquire)) return;
                    word = pool_dispatch_word_.load(std::memory_order_acquire);
                    const uint64_t ep = word >> 4;
                    if (ep != seen_epoch) {
                        seen_epoch = ep;
                        const int act = static_cast<int>(word & 0xFu);
                        if (w_idx < act) {
                            got_work = true;
                        }
                        break;
                    }
                    if (!pool_in_batch_.load(std::memory_order_relaxed)) break;
                    cpuRelax();
                }
            }
            if (!got_work) {
                std::unique_lock<std::mutex> lk(pool_mtx_);
                pool_cv_.wait(lk, [&]() {
                    if (pool_stop_) return true;
                    const uint64_t w = pool_dispatch_word_.load(std::memory_order_acquire);
                    if ((w >> 4) == seen_epoch) return false;
                    if (w_idx >= static_cast<int>(w & 0xFu)) {
                        seen_epoch = w >> 4;
                        return false;
                    }
                    return true;
                });
                if (pool_stop_) break;
                word = pool_dispatch_word_.load(std::memory_order_acquire);
                seen_epoch = word >> 4;
                const int act = static_cast<int>(word & 0xFu);
                if (w_idx >= act) continue;
            }
#if defined(__linux__)
            const bool cur_laser_suppressed = pool_laser_suppressed_;
            if (cur_laser_suppressed != pinned_laser_suppressed) {
                pinned_laser_suppressed = cur_laser_suppressed;
                supervins::pinCurrentThreadToCluster(
                    supervins::vioBackendCluster(pinned_laser_suppressed),
                    tag,
                    supervins::vioBackendNice(pinned_laser_suppressed));
            } else {
                supervins::ensureCurrentThreadPinnedPeriodic(
                    supervins::vioBackendCluster(pinned_laser_suppressed),
                    tag,
                    supervins::vioBackendNice(pinned_laser_suppressed));
            }
#endif
            executeWorkerTask(pool_task_, tid);

            if (pool_remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> dlk(pool_done_mtx_);
                pool_done_cv_.notify_one();
            }
        }
    }

    void runParallelTask(TaskKind kind, int n_threads) {
        const int n_workers = n_threads - 1;
        pool_task_ = kind;
        pool_laser_suppressed_ = supervins::isLaserSearchSuppressed();
        pool_remaining_.store(n_workers, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            ++pool_epoch_;
            const uint64_t word = (pool_epoch_ << 4) | static_cast<uint64_t>(n_workers & 0xF);
            pool_dispatch_word_.store(word, std::memory_order_release);
        }
        pool_cv_.notify_all();

        // Main thread executes slice 0 concurrently with workers 1..n_workers.
        executeMainTask(kind);

        if (pool_spin_enabled_) {
            for (int spin = 0; spin < 512; ++spin) {
                if (pool_remaining_.load(std::memory_order_acquire) == 0) return;
                cpuRelax();
            }
        }
        if (pool_remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> dlk(pool_done_mtx_);
            pool_done_cv_.wait(dlk, [&]() {
                return pool_remaining_.load(std::memory_order_acquire) == 0;
            });
        }
    }

    void executeMainTask(TaskKind kind) {
        switch (kind) {
            case TaskKind::EVAL_COST: {
                double c = 0.0;
                bool ok = evalCostFeatureRange(*pool_state_, f_slice_[0], f_slice_[1], c);
                if (ok) ok = evalCostSplatRange(*pool_state_, s_slice_[0], s_slice_[1], c);
                main_task_cost2_ = c;
                main_task_ok_ = ok;
                break;
            }
            case TaskKind::EVAL_FULL: {
                double c = 0.0;
                bool ok = evalFullFeatureRange(*pool_state_, f_slice_[0], f_slice_[1], H_ff_, b_f_, c);
                if (ok) ok = evalFullSplatRange(*pool_state_, s_slice_[0], s_slice_[1], H_ff_, b_f_, c);
                main_task_cost2_ = c;
                main_task_ok_ = ok;
                break;
            }
            case TaskKind::SCHUR_ELIM:
                schurElimRange(schur_slice_[0], schur_slice_[1], pool_mu_, S_, rhs_);
                break;
            case TaskKind::BACK_SUB:
                backSubRange(f_slice_[0], f_slice_[1]);
                break;
            case TaskKind::NONE:
                break;
        }
    }

    void executeWorkerTask(TaskKind kind, int tid) {
        WorkerScratch &ws = worker_scratch_[tid - 1];
        switch (kind) {
            case TaskKind::EVAL_COST: {
                double c = 0.0;
                bool ok = evalCostFeatureRange(*pool_state_, f_slice_[tid], f_slice_[tid + 1], c);
                if (ok) ok = evalCostSplatRange(*pool_state_, s_slice_[tid], s_slice_[tid + 1], c);
                ws.cost2 = c;
                ws.ok = ok;
                break;
            }
            case TaskKind::EVAL_FULL: {
                zeroVisHessian(ws.H_ff, ws.b_f);
                double c = 0.0;
                bool ok = evalFullFeatureRange(*pool_state_, f_slice_[tid], f_slice_[tid + 1], ws.H_ff, ws.b_f, c);
                if (ok) ok = evalFullSplatRange(*pool_state_, s_slice_[tid], s_slice_[tid + 1], ws.H_ff, ws.b_f, c);
                ws.cost2 = c;
                ws.ok = ok;
                break;
            }
            case TaskKind::SCHUR_ELIM:
                zeroVisHessian(ws.H_ff, ws.b_f);
                schurElimRange(schur_slice_[tid], schur_slice_[tid + 1], pool_mu_, ws.H_ff, ws.b_f);
                break;
            case TaskKind::BACK_SUB:
                backSubRange(f_slice_[tid], f_slice_[tid + 1]);
                break;
            case TaskKind::NONE:
                break;
        }
    }

    void buildKinematics(const State &st, bool need_jac) {
        for (int i = 0; i < n_frames_; ++i) {
            kin_.R[i] = st.Q[i].toRotationMatrix();
            kin_.Rt[i] = kin_.R[i].transpose();
        }
        for (int c = 0; c < n_cams_; ++c) {
            kin_.ric[c] = st.qic[c].toRotationMatrix();
            kin_.rict[c] = kin_.ric[c].transpose();
        }
        if (n_cams_ >= 2) {
            kin_.R_c1_c0.noalias() = kin_.rict[1] * kin_.ric[0];
            kin_.t_c1_c0.noalias() = kin_.rict[1] * (st.tic[0] - st.tic[1]);
        }
        for (int j = 0; j < n_frames_; ++j) {
            kin_.M0_Rj[j].noalias() = kin_.rict[0] * kin_.Rt[j];
            if (n_cams_ >= 2) {
                kin_.M1_Rj[j].noalias() = kin_.rict[1] * kin_.Rt[j];
            }
        }
        for (int i = 0; i < n_frames_; ++i) {
            if (used_host_mask_ != 0u && !(used_host_mask_ & (1u << i))) continue;
            const Eigen::Vector3d R_i_tic0_plus_Pi = kin_.R[i] * st.tic[0] + st.P[i];
            for (int j = 0; j < n_frames_; ++j) {
                if (i == j) continue;
                const Eigen::Vector3d d_imu_j = kin_.Rt[j] * (R_i_tic0_plus_Pi - st.P[j]);
                kin_.M0_RjRi[i][j].noalias() = kin_.M0_Rj[j] * kin_.R[i];
                kin_.R_cj_ci_00[i][j].noalias() = kin_.M0_RjRi[i][j] * kin_.ric[0];
                kin_.t_cj_ci_00[i][j].noalias() = kin_.rict[0] * (d_imu_j - st.tic[0]);
                if (n_cams_ >= 2) {
                    kin_.M1_RjRi[i][j].noalias() = kin_.M1_Rj[j] * kin_.R[i];
                    kin_.R_cj_ci_10[i][j].noalias() = kin_.M1_RjRi[i][j] * kin_.ric[0];
                    kin_.t_cj_ci_10[i][j].noalias() = kin_.rict[1] * (d_imu_j - st.tic[1]);
                }
            }
        }
        (void)need_jac;
    }

    void prepareMarginalization() {
        marg_act_cols_ = 0;
        if (!marg_info_ || marg_blocks_.empty()) return;
        const int n = marg_info_->n;
        marg_dx_.resize(n);
        marg_r_.resize(n);
        for (auto &mb : marg_active_) {
            mb.act_off = marg_act_cols_;
            marg_act_cols_ += mb.lsz;
        }
        if (marg_act_cols_ > 0) {
            marg_J_act_.resize(n, marg_act_cols_);
            for (const auto &mb : marg_active_) {
                marg_J_act_.middleCols(mb.act_off, mb.lsz) =
                    marg_info_->linearized_jacobians.middleCols(mb.col_idx, mb.lsz);
            }
            marg_H_act_.resize(marg_act_cols_, marg_act_cols_);
            if (marg_info_->has_cached_ab && marg_info_->cached_A.rows() == n) {
                const int na = static_cast<int>(marg_active_.size());
                for (int a = 0; a < na; ++a) {
                    const auto &ma = marg_active_[a];
                    marg_H_act_.block(ma.act_off, ma.act_off, ma.lsz, ma.lsz) =
                        marg_info_->cached_A.block(ma.col_idx, ma.col_idx, ma.lsz, ma.lsz);
                    for (int b = a + 1; b < na; ++b) {
                        const auto &mb = marg_active_[b];
                        marg_H_act_.block(ma.act_off, mb.act_off, ma.lsz, mb.lsz) =
                            marg_info_->cached_A.block(ma.col_idx, mb.col_idx, ma.lsz, mb.lsz);
                        marg_H_act_.block(mb.act_off, ma.act_off, mb.lsz, ma.lsz) =
                            marg_info_->cached_A.block(mb.col_idx, ma.col_idx, mb.lsz, ma.lsz);
                    }
                }
            } else {
                marg_H_act_.noalias() = marg_J_act_.transpose() * marg_J_act_;
            }
            marg_g_act_.resize(marg_act_cols_);
        }
    }

    void computeMargDxAndResidual(const State &st) {
        const int n = marg_info_->n;
        marg_dx_.setZero();
        for (const auto &mb : marg_blocks_) {
            const double *x0 = mb.x0;
            const int idx = mb.col_idx;
            if (mb.kind == MargBlock::POSE) {
                const Eigen::Vector3d &p = st.P[mb.slot];
                const Eigen::Quaterniond &q = st.Q[mb.slot];
                marg_dx_(idx + 0) = p.x() - x0[0];
                marg_dx_(idx + 1) = p.y() - x0[1];
                marg_dx_(idx + 2) = p.z() - x0[2];
                const Eigen::Quaterniond q0(x0[6], x0[3], x0[4], x0[5]);
                const Eigen::Quaterniond dq = q0.inverse() * q;
                const double sgn = (dq.w() >= 0.0) ? 2.0 : -2.0;
                marg_dx_(idx + 3) = sgn * dq.x();
                marg_dx_(idx + 4) = sgn * dq.y();
                marg_dx_(idx + 5) = sgn * dq.z();
            } else if (mb.kind == MargBlock::SB) {
                marg_dx_.segment<9>(idx) = st.SB[mb.slot] - Eigen::Map<const Eigen::Matrix<double, 9, 1>>(x0);
            } else if (mb.kind == MargBlock::EX) {
                const Eigen::Vector3d &p = st.tic[mb.slot];
                const Eigen::Quaterniond &q = st.qic[mb.slot];
                marg_dx_(idx + 0) = p.x() - x0[0];
                marg_dx_(idx + 1) = p.y() - x0[1];
                marg_dx_(idx + 2) = p.z() - x0[2];
                const Eigen::Quaterniond q0(x0[6], x0[3], x0[4], x0[5]);
                const Eigen::Quaterniond dq = q0.inverse() * q;
                const double sgn = (dq.w() >= 0.0) ? 2.0 : -2.0;
                marg_dx_(idx + 3) = sgn * dq.x();
                marg_dx_(idx + 4) = sgn * dq.y();
                marg_dx_(idx + 5) = sgn * dq.z();
            } else if (mb.kind == MargBlock::TD) {
                marg_dx_(idx) = st.td - x0[0];
            }
        }
        marg_r_.noalias() = marg_info_->linearized_residuals + marg_info_->linearized_jacobians * marg_dx_;
        (void)n;
    }

    bool evalCostFeatureRange(const State &st, int f_beg, int f_end, double &cost2) const {
        const double td = st.td;
        for (int f = f_beg; f < f_end; ++f) {
            const auto &fb = features_[f];
            const double inv_dep = st.inv_dep[f];
            if (!std::isfinite(inv_dep) || std::fabs(inv_dep) < 1e-12) return false;
            const double dep = 1.0 / inv_dep;
            const int i = fb.host_frame;
            const double dt_i = td - fb.td_i;
            const Eigen::Vector3d pts_i_td(
                fb.pts_i.x() - dt_i * fb.vel_i.x(),
                fb.pts_i.y() - dt_i * fb.vel_i.y(),
                fb.pts_i.z());
            const Eigen::Vector3d pts_cam_i = pts_i_td * dep;

            // Mono observations (cam0_i -> cam0_j)
            for (uint32_t k = fb.mono_begin; k < fb.mono_end; ++k) {
                const auto &o = mono_obs_[k];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_00[i][o.j] * pts_cam_i + kin_.t_cj_ci_00[i][o.j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() / dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() / dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double s = res.squaredNorm();
                if (!std::isfinite(s)) return false;
                double rho0, w;
                evalHuber(s, vis_huber_, rho0, w);
                cost2 += rho0;
            }

            // Stereo 2-frame observations (cam0_i -> cam1_j)
            for (uint32_t k = fb.st2_begin; k < fb.st2_end; ++k) {
                const auto &o = st2_obs_[k];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_10[i][o.j] * pts_cam_i + kin_.t_cj_ci_10[i][o.j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() / dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() / dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double s = res.squaredNorm();
                if (!std::isfinite(s)) return false;
                double rho0, w;
                evalHuber(s, vis_huber_, rho0, w);
                cost2 += rho0;
            }

            // Same-frame stereo observation (cam0_i -> cam1_i, raw pts_i without td warp)
            if (fb.st1_idx >= 0) {
                const auto &o = st1_obs_[fb.st1_idx];
                const Eigen::Vector3d pcj = kin_.R_c1_c0 * (fb.pts_i * dep) + kin_.t_c1_c0;
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() / dep_j - o.pts_j.x(),
                    pcj.y() / dep_j - o.pts_j.y());
                const double s = res.squaredNorm();
                if (!std::isfinite(s)) return false;
                double rho0, w;
                evalHuber(s, vis_huber_, rho0, w);
                cost2 += rho0;
            }

            // Laser host inverse-depth factor
            if (fb.laser_host_idx >= 0) {
                const auto &lh = laser_host_[fb.laser_host_idx];
                const double r = (inv_dep - lh.inv_dep_meas) * lh.inv_sig;
                double rho0, w;
                evalCauchy(r * r, lh.cauchy_sq, rho0, w);
                cost2 += rho0;
            }

            // Laser cross-frame depth factor (clamped inv_dep >= 1e-4 matching LaserCrossDepthFactor,
            // with optional exact rolling-shutter row-time warp dt = skew_s * (v_norm - 0.5)).
            if (fb.laser_cross_idx >= 0) {
                const auto &lc = laser_cross_[fb.laser_cross_idx];
                const double inv_clamped = std::max(1e-4, inv_dep);
                const Eigen::Vector3d pcj = kin_.R_cj_ci_00[i][lc.j] * (fb.pts_i / inv_clamped) + kin_.t_cj_ci_00[i][lc.j];
                const double z_pred = lc.has_rs
                    ? (lc.R_rs_T.row(2).dot(pcj) + lc.t_rs_shift.z())
                    : pcj.z();
                const double r = (z_pred - lc.z_meas) * lc.inv_sig;
                if (!std::isfinite(r)) return false;
                double rho0, w;
                evalCauchy(r * r, lc.cauchy_sq, rho0, w);
                cost2 += rho0;
            }
        }
        return true;
    }

    bool evalCostSplatRange(const State &st, int s_beg, int s_end, double &cost2) const {
        for (int idx = s_beg; idx < s_end; ++idx) {
            const auto &sp = splat_obs_[idx];
            const Eigen::Vector3d pts_imu = kin_.Rt[sp.w] * (sp.p_w - st.P[sp.w]);
            const Eigen::Vector3d pts_cam = kin_.rict[0] * (pts_imu - st.tic[0]);
            if (!pts_cam.allFinite() || pts_cam.z() <= 0.04) return false;
            const double inv_z = 1.0 / pts_cam.z();
            const Eigen::Vector2d res = sp.W * (Eigen::Vector2d(pts_cam.x() * inv_z, pts_cam.y() * inv_z) - sp.uv_norm);
            const double s = res.squaredNorm();
            if (!std::isfinite(s)) return false;
            double rho0, w;
            evalHuber(s, sp.huber_delta, rho0, w);
            cost2 += rho0;
        }
        return true;
    }

    bool evaluateCostOnly(const State &st, double &cost_out) {
        buildKinematics(st, false);

        // 6 & 7) Visual + Laser + Splat factors accumulated first from 0.0 to avoid
        //        floating-point swamping against large stiff IMU/prior cost terms.
        double vis_cost2 = 0.0;
        const int ne = static_cast<int>(features_.size());
        const int ns = static_cast<int>(splat_obs_.size());
        if (active_threads_ > 1) {
            pool_state_ = &st;
            runParallelTask(TaskKind::EVAL_COST, active_threads_);
            if (!main_task_ok_) return false;
            vis_cost2 = main_task_cost2_;
            for (int w = 0; w < active_threads_ - 1; ++w) {
                if (!worker_scratch_[w].ok) return false;
                vis_cost2 += worker_scratch_[w].cost2;
            }
        } else {
            if (!evalCostFeatureRange(st, 0, ne, vis_cost2)) return false;
            if (!evalCostSplatRange(st, 0, ns, vis_cost2)) return false;
        }

        double cost2 = vis_cost2;  // 2 * cost

        // 1) Marginalization prior (skip when all prior blocks are held constant)
        if (marg_info_ && !marg_blocks_.empty() && marg_act_cols_ > 0) {
            computeMargDxAndResidual(st);
            const double s = marg_r_.squaredNorm();
            if (!std::isfinite(s)) return false;
            cost2 += s;
        }

        // 2) Accel & gyro bias priors on SB[0]
        if (has_accel_prior_ && use_imu_ && off_sb_[0] >= 0) {
            const Eigen::Vector3d r = (st.SB[0].segment<3>(3) - accel_prior_ba_) * accel_prior_inv_sig_;
            cost2 += r.squaredNorm();
        }
        if (has_gyro_prior_ && use_imu_ && off_sb_[0] >= 0) {
            const Eigen::Vector3d r = (st.SB[0].segment<3>(6) - gyro_prior_bg_) * gyro_prior_inv_sig_;
            cost2 += r.squaredNorm();
        }

        // 3) IMU factors
        for (const auto &im : imu_factors_) {
            if (off_pose_[im.i] < 0 && off_pose_[im.j] < 0 &&
                off_sb_[im.i] < 0 && off_sb_[im.j] < 0) {
                continue;
            }
            const Eigen::Vector3d Vi = st.SB[im.i].segment<3>(0);
            const Eigen::Vector3d Bai = st.SB[im.i].segment<3>(3);
            const Eigen::Vector3d Bgi = st.SB[im.i].segment<3>(6);
            const Eigen::Vector3d Vj = st.SB[im.j].segment<3>(0);
            const Eigen::Vector3d Baj = st.SB[im.j].segment<3>(3);
            const Eigen::Vector3d Bgj = st.SB[im.j].segment<3>(6);
            const Eigen::Matrix<double, 15, 1> raw = im.pi->evaluate(
                st.P[im.i], st.Q[im.i], Vi, Bai, Bgi,
                st.P[im.j], st.Q[im.j], Vj, Baj, Bgj);
            const Eigen::Matrix<double, 15, 1> r = im.sqrt_info * raw;
            const double s = r.squaredNorm();
            if (!std::isfinite(s)) return false;
            cost2 += s;
        }

        // 4) Bias continuity factors
        for (const auto &bc : bias_cont_factors_) {
            if (off_sb_[bc.i] < 0 && off_sb_[bc.j] < 0) continue;
            const Eigen::Vector3d r_ba = (st.SB[bc.j].segment<3>(3) - st.SB[bc.i].segment<3>(3)) * bc.inv_sig_ba;
            const Eigen::Vector3d r_bg = (st.SB[bc.j].segment<3>(6) - st.SB[bc.i].segment<3>(6)) * bc.inv_sig_bg;
            cost2 += r_ba.squaredNorm() + r_bg.squaredNorm();
        }

        // 5) ZUPT factors
        for (const auto &zp : zupt_pose_factors_) {
            if (off_pose_[zp.i] < 0 && off_pose_[zp.j] < 0) continue;
            const Eigen::Vector3d r = (st.P[zp.j] - st.P[zp.i]) * zp.inv_sig;
            double rho0, w;
            evalHuber(r.squaredNorm(), zp.huber_delta, rho0, w);
            cost2 += rho0;
        }
        for (const auto &zv : zupt_vel_factors_) {
            if (off_sb_[zv.k] < 0) continue;
            const Eigen::Vector3d r = st.SB[zv.k].segment<3>(0) * zv.inv_sig;
            double rho0, w;
            evalHuber(r.squaredNorm(), zv.huber_delta, rho0, w);
            cost2 += rho0;
        }

        if (!std::isfinite(cost2)) return false;
        cost_out = 0.5 * cost2;
        return true;
    }

    bool evalFullFeatureRange(const State &st, int f_beg, int f_end,
                              Eigen::MatrixXd &H_dst, Eigen::VectorXd &b_dst, double &cost2) {
        const double td = st.td;
        const int o_ex0 = off_ex_[0];
        const int o_ex1 = (n_cams_ >= 2) ? off_ex_[1] : -1;
        const int o_td = off_td_;
        const bool any_ex = (o_ex0 >= 0 || o_ex1 >= 0);

        Eigen::Matrix<double, 6, 1> h_ep[kMaxFrames];
        Eigen::Matrix<double, 6, 1> h_e_ex0, h_e_ex1;

        for (int f = f_beg; f < f_end; ++f) {
            const auto &fb = features_[f];
            const double inv_dep = st.inv_dep[f];
            if (!std::isfinite(inv_dep) || std::fabs(inv_dep) < 1e-12) return false;
            const double dep = 1.0 / inv_dep;
            const double neg_dep2 = -(dep * dep);
            const int i = fb.host_frame;
            const int o_pi = off_pose_[i];
            const double dt_i = td - fb.td_i;
            const Eigen::Vector3d pts_i_td(
                fb.pts_i.x() - dt_i * fb.vel_i.x(),
                fb.pts_i.y() - dt_i * fb.vel_i.y(),
                fb.pts_i.z());
            const Eigen::Vector3d pts_cam_i = pts_i_td * dep;
            const Eigen::Vector3d pts_imu_i = kin_.ric[0] * pts_cam_i + st.tic[0];
            const Eigen::Vector3d vel_i_3d(fb.vel_i.x(), fb.vel_i.y(), 0.0);

            double h_ee = 0.0;
            double b_e = 0.0;
            uint32_t pose_mask = 0;
            bool touched_ex0 = false, touched_ex1 = false, touched_td = false;
            double h_e_td = 0.0;

            auto touchPose = [&](int frame_idx) -> Eigen::Matrix<double, 6, 1> & {
                const uint32_t bit = 1u << frame_idx;
                if (!(pose_mask & bit)) {
                    pose_mask |= bit;
                    h_ep[frame_idx].setZero();
                }
                return h_ep[frame_idx];
            };

            // 6a) Mono observations (ProjectionTwoFrameOneCamFactor)
            for (uint32_t k = fb.mono_begin; k < fb.mono_end; ++k) {
                const auto &o = mono_obs_[k];
                const int j = o.j;
                const int o_pj = off_pose_[j];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_00[i][j] * pts_cam_i + kin_.t_cj_ci_00[i][j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const double inv_dep_j = 1.0 / dep_j;
                const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() * inv_dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() * inv_dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double sq = res.squaredNorm();
                if (!std::isfinite(sq)) return false;
                double rho0, w;
                bool use_proj;
                Eigen::Matrix2d P_triggs;
                Eigen::Vector2d w_res_grad;
                evalHuber2DTriggs(res, sq, vis_huber_, use_triggs_loss_, triggs_sqrt_gamma_,
                                  rho0, w, use_proj, P_triggs, w_res_grad);
                cost2 += rho0;

                Eigen::Matrix<double, 2, 3> reduce;
                reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                reduce = o.W * reduce;
                if (use_proj) reduce = P_triggs * reduce;

                const Eigen::Matrix<double, 2, 3> red_R00 = reduce * kin_.R_cj_ci_00[i][j];
                const Eigen::Vector2d j_inv = red_R00 * (pts_i_td * neg_dep2);
                const Eigen::Vector2d w_j_inv = w * j_inv;
                h_ee += j_inv.dot(w_j_inv);
                b_e += j_inv.dot(w_res_grad);

                Eigen::Matrix<double, 2, 6> J_i, J_j;
                const Eigen::Matrix<double, 2, 3> J_pi = reduce * kin_.M0_Rj[j];
                if (o_pi >= 0) {
                    J_i.leftCols<3>() = J_pi;
                    J_i.rightCols<3>() = -mul2x3Skew(reduce * kin_.M0_RjRi[i][j], pts_imu_i);
                    addUpper6x6Self(H_dst, o_pi, J_i, w);
                    b_dst.segment<6>(o_pi).noalias() += J_i.transpose() * w_res_grad;
                    touchPose(i).noalias() += J_i.transpose() * w_j_inv;
                }
                if (o_pj >= 0) {
                    const Eigen::Vector3d pts_imu_j = kin_.ric[0] * pcj + st.tic[0];
                    J_j.leftCols<3>() = -J_pi;
                    J_j.rightCols<3>() = mul2x3Skew(reduce * kin_.rict[0], pts_imu_j);
                    addUpper6x6Self(H_dst, o_pj, J_j, w);
                    b_dst.segment<6>(o_pj).noalias() += J_j.transpose() * w_res_grad;
                    touchPose(j).noalias() += J_j.transpose() * w_j_inv;
                }
                if (o_pi >= 0 && o_pj >= 0) {
                    addUpper6x6Cross(H_dst, o_pi, J_i, o_pj, J_j, w);
                }

                Eigen::Vector2d j_td;
                if (o_td >= 0) {
                    Eigen::Vector2d w_vel_j = o.W * o.vel_j;
                    if (use_proj) w_vel_j = P_triggs * w_vel_j;
                    j_td = red_R00 * (vel_i_3d * (-dep)) + w_vel_j;
                    H_dst(o_td, o_td) += w * j_td.squaredNorm();
                    b_dst(o_td) += j_td.dot(w_res_grad);
                    if (!touched_td) { touched_td = true; h_e_td = 0.0; }
                    h_e_td += j_td.dot(w_j_inv);
                    if (o_pi >= 0) addUpper6x1Cross(H_dst, o_pi, J_i, o_td, j_td, w);
                    if (o_pj >= 0) addUpper6x1Cross(H_dst, o_pj, J_j, o_td, j_td, w);
                }

                if (o_ex0 >= 0) {
                    Eigen::Matrix<double, 3, 6> jaco_ex;
                    jaco_ex.leftCols<3>() = kin_.M0_RjRi[i][j] - kin_.rict[0];
                    const Eigen::Matrix3d &tmp_r = kin_.R_cj_ci_00[i][j];
                    jaco_ex.rightCols<3>() = -tmp_r * Utility::skewSymmetric(pts_cam_i)
                        + Utility::skewSymmetric(tmp_r * pts_cam_i)
                        + Utility::skewSymmetric(kin_.t_cj_ci_00[i][j]);
                    const Eigen::Matrix<double, 2, 6> J_ex0 = reduce * jaco_ex;
                    addUpper6x6Self(H_dst, o_ex0, J_ex0, w);
                    b_dst.segment<6>(o_ex0).noalias() += J_ex0.transpose() * w_res_grad;
                    if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                    h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;
                    if (o_pi >= 0) addUpper6x6Cross(H_dst, o_pi, J_i, o_ex0, J_ex0, w);
                    if (o_pj >= 0) addUpper6x6Cross(H_dst, o_pj, J_j, o_ex0, J_ex0, w);
                    if (o_td >= 0) addUpper6x1Cross(H_dst, o_ex0, J_ex0, o_td, j_td, w);
                }
            }

            // 6b) Stereo 2-frame observations (ProjectionTwoFrameTwoCamFactor)
            for (uint32_t k = fb.st2_begin; k < fb.st2_end; ++k) {
                const auto &o = st2_obs_[k];
                const int j = o.j;
                const int o_pj = off_pose_[j];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_10[i][j] * pts_cam_i + kin_.t_cj_ci_10[i][j];
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const double inv_dep_j = 1.0 / dep_j;
                const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                const double dt_j = td - o.td_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() * inv_dep_j - (o.pts_j.x() - dt_j * o.vel_j.x()),
                    pcj.y() * inv_dep_j - (o.pts_j.y() - dt_j * o.vel_j.y()));
                const double sq = res.squaredNorm();
                if (!std::isfinite(sq)) return false;
                double rho0, w;
                bool use_proj;
                Eigen::Matrix2d P_triggs;
                Eigen::Vector2d w_res_grad;
                evalHuber2DTriggs(res, sq, vis_huber_, use_triggs_loss_, triggs_sqrt_gamma_,
                                  rho0, w, use_proj, P_triggs, w_res_grad);
                cost2 += rho0;

                Eigen::Matrix<double, 2, 3> reduce;
                reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                reduce = o.W * reduce;
                if (use_proj) reduce = P_triggs * reduce;

                const Eigen::Matrix<double, 2, 3> red_R10 = reduce * kin_.R_cj_ci_10[i][j];
                const Eigen::Vector2d j_inv = red_R10 * (pts_i_td * neg_dep2);
                const Eigen::Vector2d w_j_inv = w * j_inv;
                h_ee += j_inv.dot(w_j_inv);
                b_e += j_inv.dot(w_res_grad);

                Eigen::Matrix<double, 2, 6> J_i, J_j;
                const Eigen::Matrix<double, 2, 3> J_pi = reduce * kin_.M1_Rj[j];
                if (o_pi >= 0) {
                    J_i.leftCols<3>() = J_pi;
                    J_i.rightCols<3>() = -mul2x3Skew(reduce * kin_.M1_RjRi[i][j], pts_imu_i);
                    addUpper6x6Self(H_dst, o_pi, J_i, w);
                    b_dst.segment<6>(o_pi).noalias() += J_i.transpose() * w_res_grad;
                    touchPose(i).noalias() += J_i.transpose() * w_j_inv;
                }
                if (o_pj >= 0) {
                    const Eigen::Vector3d pts_imu_j = kin_.ric[1] * pcj + st.tic[1];
                    J_j.leftCols<3>() = -J_pi;
                    J_j.rightCols<3>() = mul2x3Skew(reduce * kin_.rict[1], pts_imu_j);
                    addUpper6x6Self(H_dst, o_pj, J_j, w);
                    b_dst.segment<6>(o_pj).noalias() += J_j.transpose() * w_res_grad;
                    touchPose(j).noalias() += J_j.transpose() * w_j_inv;
                }
                if (o_pi >= 0 && o_pj >= 0) {
                    addUpper6x6Cross(H_dst, o_pi, J_i, o_pj, J_j, w);
                }

                Eigen::Vector2d j_td;
                if (o_td >= 0) {
                    Eigen::Vector2d w_vel_j = o.W * o.vel_j;
                    if (use_proj) w_vel_j = P_triggs * w_vel_j;
                    j_td = red_R10 * (vel_i_3d * (-dep)) + w_vel_j;
                    H_dst(o_td, o_td) += w * j_td.squaredNorm();
                    b_dst(o_td) += j_td.dot(w_res_grad);
                    if (!touched_td) { touched_td = true; h_e_td = 0.0; }
                    h_e_td += j_td.dot(w_j_inv);
                    if (o_pi >= 0) addUpper6x1Cross(H_dst, o_pi, J_i, o_td, j_td, w);
                    if (o_pj >= 0) addUpper6x1Cross(H_dst, o_pj, J_j, o_td, j_td, w);
                }

                if (any_ex) {
                    Eigen::Matrix<double, 2, 6> J_ex0, J_ex1;
                    if (o_ex0 >= 0) {
                        J_ex0.leftCols<3>() = reduce * kin_.M1_RjRi[i][j];
                        J_ex0.rightCols<3>() = -mul2x3Skew(red_R10, pts_cam_i);
                        addUpper6x6Self(H_dst, o_ex0, J_ex0, w);
                        b_dst.segment<6>(o_ex0).noalias() += J_ex0.transpose() * w_res_grad;
                        if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                        h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;
                        if (o_pi >= 0) addUpper6x6Cross(H_dst, o_pi, J_i, o_ex0, J_ex0, w);
                        if (o_pj >= 0) addUpper6x6Cross(H_dst, o_pj, J_j, o_ex0, J_ex0, w);
                        if (o_td >= 0) addUpper6x1Cross(H_dst, o_ex0, J_ex0, o_td, j_td, w);
                    }
                    if (o_ex1 >= 0) {
                        J_ex1.leftCols<3>() = -reduce * kin_.rict[1];
                        J_ex1.rightCols<3>() = mul2x3Skew(reduce, pcj);
                        addUpper6x6Self(H_dst, o_ex1, J_ex1, w);
                        b_dst.segment<6>(o_ex1).noalias() += J_ex1.transpose() * w_res_grad;
                        if (!touched_ex1) { touched_ex1 = true; h_e_ex1.setZero(); }
                        h_e_ex1.noalias() += J_ex1.transpose() * w_j_inv;
                        if (o_pi >= 0) addUpper6x6Cross(H_dst, o_pi, J_i, o_ex1, J_ex1, w);
                        if (o_pj >= 0) addUpper6x6Cross(H_dst, o_pj, J_j, o_ex1, J_ex1, w);
                        if (o_ex0 >= 0) addUpper6x6Cross(H_dst, o_ex0, J_ex0, o_ex1, J_ex1, w);
                        if (o_td >= 0) addUpper6x1Cross(H_dst, o_ex1, J_ex1, o_td, j_td, w);
                    }
                }
            }

            // 6c) Same-frame stereo observation (ProjectionOneFrameTwoCamFactor, raw pts_i without td warp)
            if (fb.st1_idx >= 0) {
                const auto &o = st1_obs_[fb.st1_idx];
                const Eigen::Vector3d pts_cam_i_raw = fb.pts_i * dep;
                const Eigen::Vector3d pcj = kin_.R_c1_c0 * pts_cam_i_raw + kin_.t_c1_c0;
                const double dep_j = pcj.z();
                if (!std::isfinite(dep_j) || std::fabs(dep_j) < 1e-12) return false;
                const double inv_dep_j = 1.0 / dep_j;
                const double inv_dep_j2 = inv_dep_j * inv_dep_j;
                const Eigen::Vector2d res = o.W * Eigen::Vector2d(
                    pcj.x() * inv_dep_j - o.pts_j.x(),
                    pcj.y() * inv_dep_j - o.pts_j.y());
                const double sq = res.squaredNorm();
                if (!std::isfinite(sq)) return false;
                double rho0, w;
                bool use_proj;
                Eigen::Matrix2d P_triggs;
                Eigen::Vector2d w_res_grad;
                evalHuber2DTriggs(res, sq, vis_huber_, use_triggs_loss_, triggs_sqrt_gamma_,
                                  rho0, w, use_proj, P_triggs, w_res_grad);
                cost2 += rho0;

                Eigen::Matrix<double, 2, 3> reduce;
                reduce(0, 0) = inv_dep_j; reduce(0, 1) = 0.0;       reduce(0, 2) = -pcj.x() * inv_dep_j2;
                reduce(1, 0) = 0.0;       reduce(1, 1) = inv_dep_j; reduce(1, 2) = -pcj.y() * inv_dep_j2;
                reduce = o.W * reduce;
                if (use_proj) reduce = P_triggs * reduce;

                const Eigen::Matrix<double, 2, 3> red_R10 = reduce * kin_.R_c1_c0;
                const Eigen::Vector2d j_inv = red_R10 * (fb.pts_i * neg_dep2);
                const Eigen::Vector2d w_j_inv = w * j_inv;
                h_ee += j_inv.dot(w_j_inv);
                b_e += j_inv.dot(w_res_grad);

                if (any_ex) {
                    Eigen::Matrix<double, 2, 6> J_ex0, J_ex1;
                    if (o_ex0 >= 0) {
                        J_ex0.leftCols<3>() = reduce * kin_.rict[1];
                        J_ex0.rightCols<3>() = -mul2x3Skew(red_R10, pts_cam_i_raw);
                        addUpper6x6Self(H_dst, o_ex0, J_ex0, w);
                        b_dst.segment<6>(o_ex0).noalias() += J_ex0.transpose() * w_res_grad;
                        if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                        h_e_ex0.noalias() += J_ex0.transpose() * w_j_inv;
                    }
                    if (o_ex1 >= 0) {
                        J_ex1.leftCols<3>() = -reduce * kin_.rict[1];
                        J_ex1.rightCols<3>() = mul2x3Skew(reduce, pcj);
                        addUpper6x6Self(H_dst, o_ex1, J_ex1, w);
                        b_dst.segment<6>(o_ex1).noalias() += J_ex1.transpose() * w_res_grad;
                        if (!touched_ex1) { touched_ex1 = true; h_e_ex1.setZero(); }
                        h_e_ex1.noalias() += J_ex1.transpose() * w_j_inv;
                        if (o_ex0 >= 0) addUpper6x6Cross(H_dst, o_ex0, J_ex0, o_ex1, J_ex1, w);
                    }
                }
            }

            // 6d) Laser host inverse-depth factor
            if (fb.laser_host_idx >= 0) {
                const auto &lh = laser_host_[fb.laser_host_idx];
                const double r = (inv_dep - lh.inv_dep_meas) * lh.inv_sig;
                double rho0, w_grad, w_hess;
                evalCauchy1DTriggs(r * r, lh.cauchy_sq, use_triggs_loss_, triggs_gamma_, rho0, w_grad, w_hess);
                cost2 += rho0;
                h_ee += w_hess * lh.inv_sig * lh.inv_sig;
                b_e += w_grad * lh.inv_sig * r;
            }

            // 6e) Laser cross-frame depth factor (with exact RS row-time Jacobian when enabled)
            if (fb.laser_cross_idx >= 0) {
                const auto &lc = laser_cross_[fb.laser_cross_idx];
                const int j = lc.j;
                const int o_pj = off_pose_[j];
                const double inv_clamped = std::max(1e-4, inv_dep);
                const double dep_c = 1.0 / inv_clamped;
                const Eigen::Vector3d pc_i_raw = fb.pts_i * dep_c;
                const Eigen::Vector3d p_imu_i_raw = kin_.ric[0] * pc_i_raw + st.tic[0];
                const Eigen::Vector3d pcj = kin_.R_cj_ci_00[i][j] * pc_i_raw + kin_.t_cj_ci_00[i][j];
                const double z_pred = lc.has_rs
                    ? (lc.R_rs_T.row(2).dot(pcj) + lc.t_rs_shift.z())
                    : pcj.z();
                const double r = (z_pred - lc.z_meas) * lc.inv_sig;
                if (!std::isfinite(r)) return false;
                double rho0, w_grad, w_hess;
                evalCauchy1DTriggs(r * r, lc.cauchy_sq, use_triggs_loss_, triggs_gamma_, rho0, w_grad, w_hess);
                cost2 += rho0;

                const Eigen::RowVector3d red = lc.has_rs
                    ? Eigen::RowVector3d(lc.inv_sig * lc.R_rs_T.row(2))
                    : Eigen::RowVector3d(0.0, 0.0, lc.inv_sig);
                const double j_inv = (inv_dep <= 1e-4)
                    ? 0.0
                    : (red * (kin_.R_cj_ci_00[i][j] * (fb.pts_i * (-(dep_c * dep_c)))))(0);
                const double wh_j_inv = w_hess * j_inv;
                h_ee += j_inv * wh_j_inv;
                b_e += (w_grad * j_inv) * r;

                Eigen::Matrix<double, 1, 6> J_i, J_j;
                const Eigen::RowVector3d j_pi = red * kin_.M0_Rj[j];
                if (o_pi >= 0) {
                    J_i.leftCols<3>() = j_pi;
                    J_i.rightCols<3>() = -mul1x3Skew(red * kin_.M0_RjRi[i][j], p_imu_i_raw);
                    for (int c = 0; c < 6; ++c) {
                        const double wjc = w_hess * J_i(c);
                        for (int rr = 0; rr <= c; ++rr) H_dst(o_pi + rr, o_pi + c) += J_i(rr) * wjc;
                    }
                    b_dst.segment<6>(o_pi) += (w_grad * r) * J_i.transpose();
                    if (j_inv != 0.0) touchPose(i) += wh_j_inv * J_i.transpose();
                }
                if (o_pj >= 0) {
                    const Eigen::Vector3d p_imu_j = kin_.ric[0] * pcj + st.tic[0];
                    J_j.leftCols<3>() = -j_pi;
                    J_j.rightCols<3>() = mul1x3Skew(red * kin_.rict[0], p_imu_j);
                    for (int c = 0; c < 6; ++c) {
                        const double wjc = w_hess * J_j(c);
                        for (int rr = 0; rr <= c; ++rr) H_dst(o_pj + rr, o_pj + c) += J_j(rr) * wjc;
                    }
                    b_dst.segment<6>(o_pj) += (w_grad * r) * J_j.transpose();
                    if (j_inv != 0.0) touchPose(j) += wh_j_inv * J_j.transpose();
                }
                if (o_pi >= 0 && o_pj >= 0) {
                    if (o_pi < o_pj) {
                        H_dst.block<6, 6>(o_pi, o_pj).noalias() += (w_hess * J_i.transpose()) * J_j;
                    } else {
                        H_dst.block<6, 6>(o_pj, o_pi).noalias() += (w_hess * J_j.transpose()) * J_i;
                    }
                }
                if (o_ex0 >= 0) {
                    Eigen::Matrix<double, 3, 6> jaco_ex;
                    jaco_ex.leftCols<3>() = kin_.M0_RjRi[i][j] - kin_.rict[0];
                    const Eigen::Matrix3d &tmp_r = kin_.R_cj_ci_00[i][j];
                    jaco_ex.rightCols<3>() = -tmp_r * Utility::skewSymmetric(pc_i_raw)
                        + Utility::skewSymmetric(tmp_r * pc_i_raw)
                        + Utility::skewSymmetric(kin_.t_cj_ci_00[i][j]);
                    const Eigen::Matrix<double, 1, 6> J_ex0 = red * jaco_ex;
                    for (int c = 0; c < 6; ++c) {
                        const double wjc = w_hess * J_ex0(c);
                        for (int rr = 0; rr <= c; ++rr) H_dst(o_ex0 + rr, o_ex0 + c) += J_ex0(rr) * wjc;
                    }
                    b_dst.segment<6>(o_ex0) += (w_grad * r) * J_ex0.transpose();
                    if (j_inv != 0.0) {
                        if (!touched_ex0) { touched_ex0 = true; h_e_ex0.setZero(); }
                        h_e_ex0 += wh_j_inv * J_ex0.transpose();
                    }
                    if (o_pi >= 0) H_dst.block<6, 6>(o_pi, o_ex0).noalias() += (w_hess * J_i.transpose()) * J_ex0;
                    if (o_pj >= 0) H_dst.block<6, 6>(o_pj, o_ex0).noalias() += (w_hess * J_j.transpose()) * J_ex0;
                }
            }

            // Pack compact sorted FeatureSchur slot for feature f.
            FeatureSchur &fs = schur_buf_[f];
            fs.h_ee = h_ee;
            fs.b_e = b_e;
            uint8_t nb = 0;
            int vpos = 0;
            for (int p = 0; p < n_frames_; ++p) {
                if (pose_mask & (1u << p)) {
                    fs.blk_off[nb] = static_cast<int16_t>(off_pose_[p]);
                    fs.blk_sz[nb] = 6;
                    std::memcpy(fs.h_ef_vals + vpos, h_ep[p].data(), 6 * sizeof(double));
                    vpos += 6;
                    ++nb;
                }
            }
            if (touched_ex0) {
                fs.blk_off[nb] = static_cast<int16_t>(o_ex0);
                fs.blk_sz[nb] = 6;
                std::memcpy(fs.h_ef_vals + vpos, h_e_ex0.data(), 6 * sizeof(double));
                vpos += 6;
                ++nb;
            }
            if (touched_ex1) {
                fs.blk_off[nb] = static_cast<int16_t>(o_ex1);
                fs.blk_sz[nb] = 6;
                std::memcpy(fs.h_ef_vals + vpos, h_e_ex1.data(), 6 * sizeof(double));
                vpos += 6;
                ++nb;
            }
            if (touched_td) {
                fs.blk_off[nb] = static_cast<int16_t>(o_td);
                fs.blk_sz[nb] = 1;
                fs.h_ef_vals[vpos] = h_e_td;
                vpos += 1;
                ++nb;
            }
            fs.n_blocks = nb;
        }
        return true;
    }

    bool evalFullSplatRange(const State &st, int s_beg, int s_end,
                            Eigen::MatrixXd &H_dst, Eigen::VectorXd &b_dst, double &cost2) const {
        const int o_ex0 = off_ex_[0];
        for (int idx = s_beg; idx < s_end; ++idx) {
            const auto &sp = splat_obs_[idx];
            const Eigen::Vector3d pts_imu = kin_.Rt[sp.w] * (sp.p_w - st.P[sp.w]);
            const Eigen::Vector3d pts_cam = kin_.rict[0] * (pts_imu - st.tic[0]);
            if (!pts_cam.allFinite() || pts_cam.z() <= 0.04) return false;
            const double inv_z = 1.0 / pts_cam.z();
            const double inv_z2 = inv_z * inv_z;
            const Eigen::Vector2d res = sp.W * (Eigen::Vector2d(pts_cam.x() * inv_z, pts_cam.y() * inv_z) - sp.uv_norm);
            const double sq = res.squaredNorm();
            if (!std::isfinite(sq)) return false;
            double rho0, w;
            bool use_proj;
            Eigen::Matrix2d P_triggs;
            Eigen::Vector2d w_res_grad;
            evalHuber2DTriggs(res, sq, sp.huber_delta, use_triggs_loss_, triggs_sqrt_gamma_,
                              rho0, w, use_proj, P_triggs, w_res_grad);
            cost2 += rho0;

            Eigen::Matrix<double, 2, 3> reduce;
            reduce(0, 0) = inv_z; reduce(0, 1) = 0.0;   reduce(0, 2) = -pts_cam.x() * inv_z2;
            reduce(1, 0) = 0.0;   reduce(1, 1) = inv_z; reduce(1, 2) = -pts_cam.y() * inv_z2;
            reduce = sp.W * reduce;
            if (use_proj) reduce = P_triggs * reduce;

            const int o_pw = off_pose_[sp.w];
            Eigen::Matrix<double, 2, 6> J_pose;
            if (o_pw >= 0) {
                J_pose.leftCols<3>() = -reduce * kin_.M0_Rj[sp.w];
                J_pose.rightCols<3>() = mul2x3Skew(reduce * kin_.rict[0], pts_imu);
                addUpper6x6Self(H_dst, o_pw, J_pose, w);
                b_dst.segment<6>(o_pw).noalias() += J_pose.transpose() * w_res_grad;
            }
            if (o_ex0 >= 0) {
                Eigen::Matrix<double, 2, 6> J_ex;
                J_ex.leftCols<3>() = -reduce * kin_.rict[0];
                J_ex.rightCols<3>() = mul2x3Skew(reduce, pts_cam);
                addUpper6x6Self(H_dst, o_ex0, J_ex, w);
                b_dst.segment<6>(o_ex0).noalias() += J_ex.transpose() * w_res_grad;
                if (o_pw >= 0) addUpper6x6Cross(H_dst, o_pw, J_pose, o_ex0, J_ex, w);
            }
        }
        return true;
    }

    void schurElimRange(int f_beg, int f_end, double mu,
                        Eigen::MatrixXd &S_dst, Eigen::VectorXd &rhs_dst) {
        for (int f = f_beg; f < f_end; ++f) {
            const FeatureSchur &fs = schur_buf_[f];
            const double d_e = std::clamp(fs.h_ee, 1e-6, 1e16);
            const double denom = fs.h_ee + mu * d_e;
            if (denom <= 1e-18 || !std::isfinite(denom)) {
                inv_d_buf_[f] = 0.0;
                continue;
            }
            const double inv_d = 1.0 / denom;
            inv_d_buf_[f] = inv_d;
            const double be_inv = fs.b_e * inv_d;

            int pos_a = 0;
            for (int a = 0; a < fs.n_blocks; ++a) {
                const int off_a = fs.blk_off[a];
                const int sz_a = fs.blk_sz[a];
                const double *va = fs.h_ef_vals + pos_a;
                if (sz_a == 6) {
                    const Eigen::Matrix<double, 6, 1> va6 = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(va);
                    const Eigen::Matrix<double, 6, 1> va6_inv = va6 * inv_d;
                    rhs_dst.segment<6>(off_a).noalias() += va6 * be_inv;
                    for (int c = 0; c < 6; ++c) {
                        const double vc = va6_inv(c);
                        double *col_ptr = &S_dst(off_a, off_a + c);
                        for (int r = 0; r <= c; ++r) col_ptr[r] += va6(r) * vc;
                    }
                    int pos_b = pos_a + 6;
                    for (int b = a + 1; b < fs.n_blocks; ++b) {
                        const int off_b = fs.blk_off[b];
                        const int sz_b = fs.blk_sz[b];
                        const double *vb = fs.h_ef_vals + pos_b;
                        if (sz_b == 6) {
                            const Eigen::Matrix<double, 6, 1> vb6 = Eigen::Map<const Eigen::Matrix<double, 6, 1>>(vb);
                            S_dst.block<6, 6>(off_a, off_b).noalias() += va6_inv * vb6.transpose();
                        } else {
                            for (int c = 0; c < sz_b; ++c) {
                                S_dst.block<6, 1>(off_a, off_b + c).noalias() += va6_inv * vb[c];
                            }
                        }
                        pos_b += sz_b;
                    }
                } else {
                    for (int r = 0; r < sz_a; ++r) {
                        rhs_dst(off_a + r) += va[r] * be_inv;
                    }
                    for (int c = 0; c < sz_a; ++c) {
                        const double vac_inv = va[c] * inv_d;
                        double *col_ptr = &S_dst(off_a, off_a + c);
                        for (int r = 0; r <= c; ++r) col_ptr[r] += va[r] * vac_inv;
                    }
                    int pos_b = pos_a + sz_a;
                    for (int b = a + 1; b < fs.n_blocks; ++b) {
                        const int off_b = fs.blk_off[b];
                        const int sz_b = fs.blk_sz[b];
                        const double *vb = fs.h_ef_vals + pos_b;
                        for (int c = 0; c < sz_b; ++c) {
                            const double vbc_inv = vb[c] * inv_d;
                            double *col_ptr = &S_dst(off_a, off_b + c);
                            for (int r = 0; r < sz_a; ++r) col_ptr[r] += va[r] * vbc_inv;
                        }
                        pos_b += sz_b;
                    }
                }
                pos_a += sz_a;
            }
        }
    }

    void backSubRange(int f_beg, int f_end) {
        for (int f = f_beg; f < f_end; ++f) {
            const double inv_d = inv_d_buf_[f];
            if (inv_d == 0.0) {
                dx_e_(f) = 0.0;
                continue;
            }
            const FeatureSchur &fs = schur_buf_[f];
            double dot = 0.0;
            int pos = 0;
            for (int a = 0; a < fs.n_blocks; ++a) {
                const int off_a = fs.blk_off[a];
                const int sz_a = fs.blk_sz[a];
                const double *va = fs.h_ef_vals + pos;
                const double *xf = dx_f_.data() + off_a;
                for (int r = 0; r < sz_a; ++r) {
                    dot += va[r] * xf[r];
                }
                pos += sz_a;
            }
            dx_e_(f) = -(fs.b_e + dot) * inv_d;
        }
    }

    bool evaluateFull(const State &st, double &cost_out) {
        buildKinematics(st, true);
        H_ff_.setZero();
        b_f_.setZero();

        // 6 & 7) Visual + Laser + Splat factors accumulated FIRST from 0.0 (before stiff
        //        IMU/prior terms) so visual sums keep full 53-bit precision with zero swamping!
        double vis_cost2 = 0.0;
        const int ne = static_cast<int>(features_.size());
        const int ns = static_cast<int>(splat_obs_.size());
        if (active_threads_ > 1) {
            pool_state_ = &st;
            runParallelTask(TaskKind::EVAL_FULL, active_threads_);
            if (!main_task_ok_) return false;
            vis_cost2 = main_task_cost2_;
            for (int w = 0; w < active_threads_ - 1; ++w) {
                if (!worker_scratch_[w].ok) return false;
                vis_cost2 += worker_scratch_[w].cost2;
                reduceVisHessian<false>(H_ff_, b_f_, worker_scratch_[w].H_ff, worker_scratch_[w].b_f);
            }
            if (ne >= kParallelFeatThreshold) {
                updateSchurPlan(active_threads_);
            }
        } else {
            if (!evalFullFeatureRange(st, 0, ne, H_ff_, b_f_, vis_cost2)) return false;
            if (!evalFullSplatRange(st, 0, ns, H_ff_, b_f_, vis_cost2)) return false;
        }

        double cost2 = vis_cost2;

        // 1) Marginalization prior (precomputed H_marg_act_!)
        if (marg_info_ && !marg_blocks_.empty() && marg_act_cols_ > 0) {
            computeMargDxAndResidual(st);
            const double s = marg_r_.squaredNorm();
            if (!std::isfinite(s)) return false;
            cost2 += s;
            marg_g_act_.noalias() = marg_J_act_.transpose() * marg_r_;
            const int na = static_cast<int>(marg_active_.size());
            for (int a = 0; a < na; ++a) {
                const auto &ma = marg_active_[a];
                b_f_.segment(ma.f_off, ma.lsz) += marg_g_act_.segment(ma.act_off, ma.lsz);
                H_ff_.block(ma.f_off, ma.f_off, ma.lsz, ma.lsz).triangularView<Eigen::Upper>() +=
                    marg_H_act_.block(ma.act_off, ma.act_off, ma.lsz, ma.lsz);
                for (int b = a + 1; b < na; ++b) {
                    const auto &mb = marg_active_[b];
                    // marg_active_ is sorted by f_off ascending -> ma.f_off < mb.f_off (pure upper triangle!)
                    H_ff_.block(ma.f_off, mb.f_off, ma.lsz, mb.lsz) +=
                        marg_H_act_.block(ma.act_off, mb.act_off, ma.lsz, mb.lsz);
                }
            }
        }

        // 2) Accel & gyro bias priors on SB[0]
        if (has_accel_prior_ && use_imu_ && off_sb_[0] >= 0) {
            const int off = off_sb_[0] + 3;
            const Eigen::Vector3d r = (st.SB[0].segment<3>(3) - accel_prior_ba_) * accel_prior_inv_sig_;
            cost2 += r.squaredNorm();
            const double w2 = accel_prior_inv_sig_ * accel_prior_inv_sig_;
            H_ff_(off + 0, off + 0) += w2;
            H_ff_(off + 1, off + 1) += w2;
            H_ff_(off + 2, off + 2) += w2;
            b_f_.segment<3>(off) += accel_prior_inv_sig_ * r;
        }
        if (has_gyro_prior_ && use_imu_ && off_sb_[0] >= 0) {
            const int off = off_sb_[0] + 6;
            const Eigen::Vector3d r = (st.SB[0].segment<3>(6) - gyro_prior_bg_) * gyro_prior_inv_sig_;
            cost2 += r.squaredNorm();
            const double w2 = gyro_prior_inv_sig_ * gyro_prior_inv_sig_;
            H_ff_(off + 0, off + 0) += w2;
            H_ff_(off + 1, off + 1) += w2;
            H_ff_(off + 2, off + 2) += w2;
            b_f_.segment<3>(off) += gyro_prior_inv_sig_ * r;
        }

        // 3) IMU factors (15x30 analytic Jacobian, precomputed sqrt_info)
        for (const auto &im : imu_factors_) {
            if (off_pose_[im.i] < 0 && off_pose_[im.j] < 0 &&
                off_sb_[im.i] < 0 && off_sb_[im.j] < 0) {
                continue;
            }
            const Eigen::Vector3d &Pi = st.P[im.i];
            const Eigen::Quaterniond &Qi = st.Q[im.i];
            const Eigen::Vector3d Vi = st.SB[im.i].segment<3>(0);
            const Eigen::Vector3d Bai = st.SB[im.i].segment<3>(3);
            const Eigen::Vector3d Bgi = st.SB[im.i].segment<3>(6);
            const Eigen::Vector3d &Pj = st.P[im.j];
            const Eigen::Quaterniond &Qj = st.Q[im.j];
            const Eigen::Vector3d Vj = st.SB[im.j].segment<3>(0);
            const Eigen::Vector3d Baj = st.SB[im.j].segment<3>(3);
            const Eigen::Vector3d Bgj = st.SB[im.j].segment<3>(6);

            const Eigen::Matrix<double, 15, 1> raw = im.pi->evaluate(Pi, Qi, Vi, Bai, Bgi, Pj, Qj, Vj, Baj, Bgj);
            const Eigen::Matrix<double, 15, 1> r = im.sqrt_info * raw;
            const double s = r.squaredNorm();
            if (!std::isfinite(s)) return false;
            cost2 += s;

            const double sum_dt = im.pi->sum_dt;
            const Eigen::Matrix3d dp_dba = im.pi->jacobian.block<3, 3>(O_P, O_BA);
            const Eigen::Matrix3d dp_dbg = im.pi->jacobian.block<3, 3>(O_P, O_BG);
            const Eigen::Matrix3d dq_dbg = im.pi->jacobian.block<3, 3>(O_R, O_BG);
            const Eigen::Matrix3d dv_dba = im.pi->jacobian.block<3, 3>(O_V, O_BA);
            const Eigen::Matrix3d dv_dbg = im.pi->jacobian.block<3, 3>(O_V, O_BG);

            const Eigen::Quaterniond Qi_inv = Qi.inverse();
            const Eigen::Matrix3d &Ri_t = kin_.Rt[im.i];
            const Eigen::Quaterniond corrected_dq = im.pi->delta_q * Utility::deltaQ(dq_dbg * (Bgi - im.pi->linearized_bg));
            const Eigen::Quaterniond Qj_inv_Qi = Qj.inverse() * Qi;

            // Assemble 15x30 Jacobian: [Pose_i(6), Pose_j(6), SB_i(9), SB_j(9)] in strictly increasing F-offset order!
            // Note: off_pose_[i] < off_pose_[j] < off_sb_[i] < off_sb_[j] whenever i < j.
            Eigen::Matrix<double, 15, 30> J_raw;
            J_raw.setZero();
            // Pose_i [0..5]
            J_raw.block<3, 3>(O_P, 0) = -Ri_t;
            J_raw.block<3, 3>(O_P, 3) = Utility::skewSymmetric(Qi_inv * (0.5 * G * sum_dt * sum_dt + Pj - Pi - Vi * sum_dt));
            J_raw.block<3, 3>(O_R, 3) = -(Utility::Qleft(Qj_inv_Qi) * Utility::Qright(corrected_dq)).bottomRightCorner<3, 3>();
            J_raw.block<3, 3>(O_V, 3) = Utility::skewSymmetric(Qi_inv * (G * sum_dt + Vj - Vi));
            // Pose_j [6..11]
            J_raw.block<3, 3>(O_P, 6) = Ri_t;
            J_raw.block<3, 3>(O_R, 9) = Utility::Qleft(corrected_dq.inverse() * Qi_inv * Qj).bottomRightCorner<3, 3>();
            // SB_i [12..20]
            J_raw.block<3, 3>(O_P, 12) = -Ri_t * sum_dt;
            J_raw.block<3, 3>(O_P, 15) = -dp_dba;
            J_raw.block<3, 3>(O_P, 18) = -dp_dbg;
            J_raw.block<3, 3>(O_R, 18) = -Utility::Qleft(Qj_inv_Qi * im.pi->delta_q).bottomRightCorner<3, 3>() * dq_dbg;
            J_raw.block<3, 3>(O_V, 12) = -Ri_t;
            J_raw.block<3, 3>(O_V, 15) = -dv_dba;
            J_raw.block<3, 3>(O_V, 18) = -dv_dbg;
            J_raw.block<3, 3>(O_BA, 15) = -Eigen::Matrix3d::Identity();
            J_raw.block<3, 3>(O_BG, 18) = -Eigen::Matrix3d::Identity();
            // SB_j [21..29]
            J_raw.block<3, 3>(O_V, 21) = Ri_t;
            J_raw.block<3, 3>(O_BA, 24) = Eigen::Matrix3d::Identity();
            J_raw.block<3, 3>(O_BG, 27) = Eigen::Matrix3d::Identity();

            const Eigen::Matrix<double, 15, 30> J_w = im.sqrt_info * J_raw;
            const Eigen::Matrix<double, 30, 30> H_imu = J_w.transpose() * J_w;
            const Eigen::Matrix<double, 30, 1> g_imu = J_w.transpose() * r;

            const int offs[4] = { off_pose_[im.i], off_pose_[im.j], off_sb_[im.i], off_sb_[im.j] };
            const int lpos[4] = { 0, 6, 12, 21 };
            const int lszs[4] = { 6, 6, 9, 9 };
            for (int a = 0; a < 4; ++a) {
                if (offs[a] < 0) continue;
                b_f_.segment(offs[a], lszs[a]) += g_imu.segment(lpos[a], lszs[a]);
                H_ff_.block(offs[a], offs[a], lszs[a], lszs[a]).triangularView<Eigen::Upper>() +=
                    H_imu.block(lpos[a], lpos[a], lszs[a], lszs[a]);
                for (int b = a + 1; b < 4; ++b) {
                    if (offs[b] < 0) continue;
                    if (offs[a] < offs[b]) {
                        H_ff_.block(offs[a], offs[b], lszs[a], lszs[b]) +=
                            H_imu.block(lpos[a], lpos[b], lszs[a], lszs[b]);
                    } else {
                        H_ff_.block(offs[b], offs[a], lszs[b], lszs[a]) +=
                            H_imu.block(lpos[b], lpos[a], lszs[b], lszs[a]);
                    }
                }
            }
        }

        // 4) Bias continuity factors
        for (const auto &bc : bias_cont_factors_) {
            const int oi = off_sb_[bc.i];
            const int oj = off_sb_[bc.j];
            if (oi < 0 && oj < 0) continue;
            const Eigen::Vector3d r_ba = (st.SB[bc.j].segment<3>(3) - st.SB[bc.i].segment<3>(3)) * bc.inv_sig_ba;
            const Eigen::Vector3d r_bg = (st.SB[bc.j].segment<3>(6) - st.SB[bc.i].segment<3>(6)) * bc.inv_sig_bg;
            cost2 += r_ba.squaredNorm() + r_bg.squaredNorm();
            const double wa = bc.inv_sig_ba * bc.inv_sig_ba;
            const double wg = bc.inv_sig_bg * bc.inv_sig_bg;
            if (oi >= 0) {
                for (int k = 0; k < 3; ++k) {
                    H_ff_(oi + 3 + k, oi + 3 + k) += wa;
                    H_ff_(oi + 6 + k, oi + 6 + k) += wg;
                }
                b_f_.segment<3>(oi + 3) -= bc.inv_sig_ba * r_ba;
                b_f_.segment<3>(oi + 6) -= bc.inv_sig_bg * r_bg;
            }
            if (oj >= 0) {
                for (int k = 0; k < 3; ++k) {
                    H_ff_(oj + 3 + k, oj + 3 + k) += wa;
                    H_ff_(oj + 6 + k, oj + 6 + k) += wg;
                }
                b_f_.segment<3>(oj + 3) += bc.inv_sig_ba * r_ba;
                b_f_.segment<3>(oj + 6) += bc.inv_sig_bg * r_bg;
            }
            if (oi >= 0 && oj >= 0) {
                const int lo = std::min(oi, oj);
                const int hi = std::max(oi, oj);
                for (int k = 0; k < 3; ++k) {
                    H_ff_(lo + 3 + k, hi + 3 + k) -= wa;
                    H_ff_(lo + 6 + k, hi + 6 + k) -= wg;
                }
            }
        }

        // 5) ZUPT factors
        for (const auto &zp : zupt_pose_factors_) {
            const int oi = off_pose_[zp.i];
            const int oj = off_pose_[zp.j];
            if (oi < 0 && oj < 0) continue;
            const Eigen::Vector3d r = (st.P[zp.j] - st.P[zp.i]) * zp.inv_sig;
            double rho0, w;
            Eigen::Matrix3d W_hess;
            evalHuber3DTriggs(r, r.squaredNorm(), zp.huber_delta, use_triggs_loss_, triggs_gamma_, rho0, w, W_hess);
            cost2 += rho0;
            const Eigen::Matrix3d WW = (zp.inv_sig * zp.inv_sig) * W_hess;
            const Eigen::Vector3d wg = (w * zp.inv_sig) * r;
            if (oi >= 0) {
                H_ff_.block<3, 3>(oi, oi).triangularView<Eigen::Upper>() += WW;
                b_f_.segment<3>(oi) -= wg;
            }
            if (oj >= 0) {
                H_ff_.block<3, 3>(oj, oj).triangularView<Eigen::Upper>() += WW;
                b_f_.segment<3>(oj) += wg;
            }
            if (oi >= 0 && oj >= 0) {
                const int lo = std::min(oi, oj);
                const int hi = std::max(oi, oj);
                H_ff_.block<3, 3>(lo, hi) -= WW;
            }
        }
        for (const auto &zv : zupt_vel_factors_) {
            const int ok = off_sb_[zv.k];
            if (ok < 0) continue;
            const Eigen::Vector3d r = st.SB[zv.k].segment<3>(0) * zv.inv_sig;
            double rho0, w;
            Eigen::Matrix3d W_hess;
            evalHuber3DTriggs(r, r.squaredNorm(), zv.huber_delta, use_triggs_loss_, triggs_gamma_, rho0, w, W_hess);
            cost2 += rho0;
            const Eigen::Matrix3d WW = (zv.inv_sig * zv.inv_sig) * W_hess;
            H_ff_.block<3, 3>(ok, ok).triangularView<Eigen::Upper>() += WW;
            b_f_.segment<3>(ok) += (w * zv.inv_sig) * r;
        }

        if (!std::isfinite(cost2)) return false;
        // Cache Jacobi diagonal scaling vector for F-block.
        for (int k = 0; k < nf_; ++k) {
            d_f_(k) = std::clamp(H_ff_(k, k), 1e-6, 1e16);
        }
        cost_out = 0.5 * cost2;
        return true;
    }

    bool solveSchurSystem(double mu) {
        // Exact 1x1 scalar Schur elimination accumulated from 0.0 on visual/ex/td blocks first
        // (avoiding floating-point swamping against stiff IMU diagonal terms):
        //   S_schur   = sum_f H_fe * (H_ee + mu * D_e)^{-1} * H_ef
        //   rhs_schur = sum_f H_fe * (H_ee + mu * D_e)^{-1} * b_e
        if (nf_ > 0) {
            zeroVisHessian(S_, rhs_);
        }
        const int ne = static_cast<int>(features_.size());
        const bool par_feat = (active_threads_ > 1 && ne >= kParallelFeatThreshold);
        if (par_feat) {
            pool_mu_ = mu;
            runParallelTask(TaskKind::SCHUR_ELIM, active_threads_);
            for (int w = 0; w < active_threads_ - 1; ++w) {
                reduceVisHessian<false>(S_, rhs_, worker_scratch_[w].H_ff, worker_scratch_[w].b_f);
            }
        } else {
            schurElimRange(0, ne, mu, S_, rhs_);
        }

        // Form S_ = (H_ff_ + mu * D_f) - S_schur and rhs_ = rhs_schur - b_f_ in upper triangle.
        if (nf_ > 0) {
            for (int c = 0; c < pose_end_; ++c) {
                const double *h = &H_ff_(0, c);
                double *s = &S_(0, c);
                for (int r = 0; r <= c; ++r) s[r] = h[r] - s[r];
            }
            for (int c = pose_end_; c < tail_start_; ++c) {
                std::memcpy(&S_(0, c), &H_ff_(0, c), static_cast<size_t>(c + 1) * sizeof(double));
            }
            const int sb_len = tail_start_ - pose_end_;
            for (int c = tail_start_; c < nf_; ++c) {
                const double *h = &H_ff_(0, c);
                double *s = &S_(0, c);
                for (int r = 0; r < pose_end_; ++r) s[r] = h[r] - s[r];
                if (sb_len > 0) {
                    std::memcpy(s + pose_end_, h + pose_end_, static_cast<size_t>(sb_len) * sizeof(double));
                }
                for (int r = tail_start_; r <= c; ++r) s[r] = h[r] - s[r];
            }
            for (int k = 0; k < nf_; ++k) {
                S_(k, k) += mu * d_f_(k);
            }
            if (pose_end_ > 0) rhs_.head(pose_end_) -= b_f_.head(pose_end_);
            if (sb_len > 0) rhs_.segment(pose_end_, sb_len).noalias() = -b_f_.segment(pose_end_, sb_len);
            if (nf_ > tail_start_) rhs_.tail(nf_ - tail_start_) -= b_f_.tail(nf_ - tail_start_);

            // Dense Cholesky on upper triangle of S_ (nf <= kMaxFDim).
            Eigen::LLT<Eigen::Ref<Eigen::MatrixXd>, Eigen::Upper> llt(S_);
            if (llt.info() != Eigen::Success) {
                return false;
            }
            dx_f_ = rhs_;
            llt.solveInPlace(dx_f_);
            if (!dx_f_.allFinite()) {
                return false;
            }
        }

        // Exact back-substitution for all ne scalar inverse depths.
        if (par_feat) {
            runParallelTask(TaskKind::BACK_SUB, active_threads_);
        } else {
            backSubRange(0, ne);
        }
        return dx_e_.allFinite();
    }

    double maxGradientInfNorm() const {
        double g = (nf_ > 0) ? b_f_.lpNorm<Eigen::Infinity>() : 0.0;
        const int ne = static_cast<int>(features_.size());
        for (int f = 0; f < ne; ++f) {
            g = std::max(g, std::fabs(schur_buf_[f].b_e));
        }
        return g;
    }

    double stateNormSquared(const State &st) const {
        double s = 0.0;
        for (int i = 0; i < n_frames_; ++i) {
            if (off_pose_[i] >= 0) s += st.P[i].squaredNorm() + 1.0;
            if (off_sb_[i] >= 0) s += st.SB[i].squaredNorm();
        }
        for (int c = 0; c < n_cams_; ++c) {
            if (off_ex_[c] >= 0) s += st.tic[c].squaredNorm() + 1.0;
        }
        if (off_td_ >= 0) s += st.td * st.td;
        for (double inv_d : st.inv_dep) s += inv_d * inv_d;
        return s;
    }

    void applyStep(const State &base, const Eigen::VectorXd &dxf, const Eigen::VectorXd &dxe, State &out) const {
        for (int i = 0; i < n_frames_; ++i) {
            const int op = off_pose_[i];
            if (op >= 0) {
                out.P[i] = base.P[i] + dxf.segment<3>(op);
                out.Q[i] = (base.Q[i] * Utility::deltaQ(dxf.segment<3>(op + 3))).normalized();
            } else {
                out.P[i] = base.P[i];
                out.Q[i] = base.Q[i];
            }
            const int os = off_sb_[i];
            if (os >= 0) {
                out.SB[i] = base.SB[i] + dxf.segment<9>(os);
            } else if (use_imu_) {
                out.SB[i] = base.SB[i];
            }
        }
        for (int c = 0; c < n_cams_; ++c) {
            const int oe = off_ex_[c];
            if (oe >= 0) {
                out.tic[c] = base.tic[c] + dxf.segment<3>(oe);
                out.qic[c] = (base.qic[c] * Utility::deltaQ(dxf.segment<3>(oe + 3))).normalized();
            } else {
                out.tic[c] = base.tic[c];
                out.qic[c] = base.qic[c];
            }
        }
        out.td = (off_td_ >= 0) ? (base.td + dxf(off_td_)) : base.td;
        const int ne = static_cast<int>(base.inv_dep.size());
        out.inv_dep.resize(ne);
        for (int f = 0; f < ne; ++f) {
            out.inv_dep[f] = base.inv_dep[f] + dxe(f);
        }
    }

    int n_frames_ = 0;
    int n_cams_ = 1;
    bool use_imu_ = true;
    bool est_ex_ = false;
    bool est_td_ = false;
    int freeze_before_ = 0;
    uint32_t used_host_mask_ = 0u;
    int nf_ = 0;
    int pose_end_ = 0;
    int tail_start_ = 0;
    int f_blocks_ = 0;
    int off_pose_[kMaxFrames] = {};
    int off_sb_[kMaxFrames] = {};
    int off_ex_[kMaxCams] = {};
    int off_td_ = -1;

    State state_;
    State trial_state_;
    KinematicsCache kin_;

    const MarginalizationInfo *marg_info_ = nullptr;
    std::vector<MargBlock> marg_blocks_;
    std::vector<MargBlock> marg_active_;
    int marg_act_cols_ = 0;
    Eigen::VectorXd marg_dx_;
    Eigen::VectorXd marg_r_;
    Eigen::MatrixXd marg_J_act_;
    Eigen::MatrixXd marg_H_act_;
    Eigen::VectorXd marg_g_act_;
    Eigen::MatrixXd marg_A_rem_;
    Eigen::VectorXd marg_b_rem_;

    bool has_accel_prior_ = false;
    Eigen::Vector3d accel_prior_ba_ = Eigen::Vector3d::Zero();
    double accel_prior_inv_sig_ = 1.0 / 0.35;
    bool has_gyro_prior_ = false;
    Eigen::Vector3d gyro_prior_bg_ = Eigen::Vector3d::Zero();
    double gyro_prior_inv_sig_ = 1.0 / 0.015;

    std::vector<ImuEntry> imu_factors_;
    std::vector<BiasContEntry> bias_cont_factors_;
    std::vector<ZuptPoseEntry> zupt_pose_factors_;
    std::vector<ZuptVelEntry> zupt_vel_factors_;

    Eigen::Matrix2d st2_W_ = Eigen::Matrix2d::Identity();
    Eigen::Matrix2d st1_W_ = Eigen::Matrix2d::Identity();
    double vis_huber_ = 1.0;
    bool use_triggs_loss_ = true;
    double triggs_gamma_ = 0.01;
    double triggs_sqrt_gamma_ = 0.1;

    std::vector<FeatureBlock> features_;
    std::vector<MonoObs> mono_obs_;
    std::vector<Stereo2Obs> st2_obs_;
    std::vector<Stereo1Obs> st1_obs_;
    std::vector<LaserHostEntry> laser_host_;
    std::vector<LaserCrossEntry> laser_cross_;
    std::vector<SplatEntry> splat_obs_;
    mutable std::mutex anchor_mtx_;
    std::vector<WorldLandmarkAnchor> world_landmark_anchors_;

    Eigen::MatrixXd H_ff_;
    Eigen::MatrixXd S_;
    Eigen::VectorXd b_f_;
    Eigen::VectorXd rhs_;
    Eigen::VectorXd dx_f_;
    Eigen::VectorXd d_f_;
    Eigen::VectorXd dx_e_;
    std::vector<FeatureSchur> schur_buf_;
    std::vector<double> inv_d_buf_;

    // Persistent lightweight 3-worker BIG-core pool (calling thread + 3 workers = 4 threads).
    int active_threads_ = 1;
    bool pool_spin_enabled_ = false;
    std::mutex pool_mtx_;
    std::condition_variable pool_cv_;
    std::mutex pool_done_mtx_;
    std::condition_variable pool_done_cv_;
    uint64_t pool_epoch_ = 0;
    std::atomic<uint64_t> pool_dispatch_word_{0};
    std::atomic<bool> pool_in_batch_{false};
    std::atomic<bool> pool_stop_atomic_{false};
    std::atomic<int> pool_remaining_{0};
    bool pool_stop_ = false;
    bool pool_laser_suppressed_ = false;
    TaskKind pool_task_ = TaskKind::NONE;
    const State *pool_state_ = nullptr;
    double pool_mu_ = 0.0;
    double main_task_cost2_ = 0.0;
    bool main_task_ok_ = true;
    int f_slice_[kMaxThreads + 1] = {};
    int schur_slice_[kMaxThreads + 1] = {};
    int s_slice_[kMaxThreads + 1] = {};
    WorkerScratch worker_scratch_[kMaxWorkers];
    std::vector<std::thread> pool_workers_;
};
