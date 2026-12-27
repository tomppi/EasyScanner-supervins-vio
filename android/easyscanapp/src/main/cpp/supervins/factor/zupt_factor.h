#pragma once

#include <ceres/ceres.h>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <vector>

/**
 * Zero-Velocity Update (ZUPT) unary factor on para_SpeedBias[k] = [v(3), ba(3), bg(3)].
 *
 * Pins linear velocity V_k toward zero during verified visual-inertial stationary intervals
 * (wrapped in HuberLoss inside Estimator::optimization so real motion onset overrides it cleanly).
 * Together with IMUFactor, holding V_i ≈ V_j ≈ 0 makes accelerometer bias ba directly observable
 * against gravity during stationary holds instead of letting residual accel bias double-integrate
 * into quadratic Z runaway.
 */
class ZuptVelocityFactor : public ceres::SizedCostFunction<3, 9> {
  public:
    explicit ZuptVelocityFactor(double sigma_v_mps = 0.015)
        : inv_sigma_(1.0 / std::max(1e-4, sigma_v_mps)) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const double *sb = parameters[0];
        residuals[0] = sb[0] * inv_sigma_;
        residuals[1] = sb[1] * inv_sigma_;
        residuals[2] = sb[2] * inv_sigma_;

        if (jacobians && jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 9, Eigen::RowMajor>> J(jacobians[0]);
            J.setZero();
            J(0, 0) = inv_sigma_;
            J(1, 1) = inv_sigma_;
            J(2, 2) = inv_sigma_;
        }
        return true;
    }

  private:
    double inv_sigma_;
};

/**
 * Zero-Displacement ZUPT binary factor between consecutive stationary poses para_Pose[i], para_Pose[j].
 *
 * Parameter layout matches PoseLocalParameterization: [px, py, pz, qx, qy, qz, qw] with
 * tangent update p' = p + dp, so d(Pj - Pi)/dp_i = -I_3 and d(Pj - Pi)/dp_j = +I_3.
 * Leaves orientation unconstrained so gyro + visual tracks freely track gentle hand tilt.
 */
class ZuptPoseDispFactor : public ceres::SizedCostFunction<3, 7, 7> {
  public:
    explicit ZuptPoseDispFactor(double sigma_p_m = 0.006)
        : inv_sigma_(1.0 / std::max(1e-4, sigma_p_m)) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const double *pi = parameters[0];
        const double *pj = parameters[1];
        residuals[0] = (pj[0] - pi[0]) * inv_sigma_;
        residuals[1] = (pj[1] - pi[1]) * inv_sigma_;
        residuals[2] = (pj[2] - pi[2]) * inv_sigma_;

        if (jacobians) {
            if (jacobians[0]) {
                Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> J0(jacobians[0]);
                J0.setZero();
                J0(0, 0) = -inv_sigma_;
                J0(1, 1) = -inv_sigma_;
                J0(2, 2) = -inv_sigma_;
            }
            if (jacobians[1]) {
                Eigen::Map<Eigen::Matrix<double, 3, 7, Eigen::RowMajor>> J1(jacobians[1]);
                J1.setZero();
                J1(0, 0) = inv_sigma_;
                J1(1, 1) = inv_sigma_;
                J1(2, 2) = inv_sigma_;
            }
        }
        return true;
    }

  private:
    double inv_sigma_;
};

/**
 * Soft IMU bias continuity factor between para_SpeedBias[i] and para_SpeedBias[j].
 *
 * Added only when IMUFactor is skipped because pre_integrations[j]->sum_dt > 10.0 s (long
 * stationary hold under MARGIN_SECOND_NEW), preventing (ba, bg) from detaching across the 10 s
 * boundary while keeping the bias free to adapt smoothly.
 */
class BiasContinuityFactor : public ceres::SizedCostFunction<6, 9, 9> {
  public:
    BiasContinuityFactor(double sigma_ba = 0.05, double sigma_bg = 0.005)
        : inv_sigma_ba_(1.0 / std::max(1e-4, sigma_ba)),
          inv_sigma_bg_(1.0 / std::max(1e-5, sigma_bg)) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const double *sbi = parameters[0];
        const double *sbj = parameters[1];
        for (int k = 0; k < 3; ++k) {
            residuals[k] = (sbj[3 + k] - sbi[3 + k]) * inv_sigma_ba_;
            residuals[3 + k] = (sbj[6 + k] - sbi[6 + k]) * inv_sigma_bg_;
        }
        if (jacobians) {
            if (jacobians[0]) {
                Eigen::Map<Eigen::Matrix<double, 6, 9, Eigen::RowMajor>> J0(jacobians[0]);
                J0.setZero();
                for (int k = 0; k < 3; ++k) {
                    J0(k, 3 + k) = -inv_sigma_ba_;
                    J0(3 + k, 6 + k) = -inv_sigma_bg_;
                }
            }
            if (jacobians[1]) {
                Eigen::Map<Eigen::Matrix<double, 6, 9, Eigen::RowMajor>> J1(jacobians[1]);
                J1.setZero();
                for (int k = 0; k < 3; ++k) {
                    J1(k, 3 + k) = inv_sigma_ba_;
                    J1(3 + k, 6 + k) = inv_sigma_bg_;
                }
            }
        }
        return true;
    }

  private:
    double inv_sigma_ba_;
    double inv_sigma_bg_;
};

/**
 * Gentle soft prior on para_SpeedBias[0].ba (indices 3..5) around prior_ba_ (or 0).
 *
 * Added ONLY to the live Ceres Problem (never to MarginalizationInfo so it never double-counts
 * or locks ba across slides). Eliminates the unobservable (gravity-tilt, ba) near-nullspace
 * during stationary / low-rotation windows (lifting min Hessian eigenvalues ~7000x) while staying
 * weak enough (sigma = 0.35 m/s^2) that real motion freely solves true ~0.1-0.2 m/s^2 MEMS bias.
 */
class AccelBiasPriorFactor : public ceres::SizedCostFunction<3, 9> {
  public:
    AccelBiasPriorFactor(const Eigen::Vector3d &prior_ba, double sigma_ba = 0.35)
        : prior_ba_(prior_ba.allFinite() ? prior_ba : Eigen::Vector3d::Zero()),
          inv_sigma_(1.0 / std::max(0.05, sigma_ba)) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const double *sb = parameters[0];
        residuals[0] = (sb[3] - prior_ba_.x()) * inv_sigma_;
        residuals[1] = (sb[4] - prior_ba_.y()) * inv_sigma_;
        residuals[2] = (sb[5] - prior_ba_.z()) * inv_sigma_;
        if (jacobians && jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 9, Eigen::RowMajor>> J(jacobians[0]);
            J.setZero();
            J(0, 3) = inv_sigma_;
            J(1, 4) = inv_sigma_;
            J(2, 5) = inv_sigma_;
        }
        return true;
    }

  private:
    Eigen::Vector3d prior_ba_;
    double inv_sigma_;
};

/**
 * Gentle soft prior on para_SpeedBias[0].bg (indices 6..8) around prior_bg_ (or 0).
 *
 * Added ONLY to the live Ceres/FastLM problem (never to MarginalizationInfo so it never
 * double-counts or freezes bg across window slides). Prevents short-baseline stereo noise or
 * initial hand tremor from pulling bg to 0.15-0.25 rad/s (8-14 deg/s) during Stereo+IMU init
 * or low-excitation windows, while remaining loose enough for real thermal drift to settle.
 */
class GyroBiasPriorFactor : public ceres::SizedCostFunction<3, 9> {
  public:
    GyroBiasPriorFactor(const Eigen::Vector3d &prior_bg, double sigma_bg = 0.015)
        : prior_bg_(prior_bg.allFinite() ? prior_bg : Eigen::Vector3d::Zero()),
          inv_sigma_(1.0 / std::max(0.002, sigma_bg)) {}

    bool Evaluate(double const *const *parameters, double *residuals, double **jacobians) const override {
        const double *sb = parameters[0];
        residuals[0] = (sb[6] - prior_bg_.x()) * inv_sigma_;
        residuals[1] = (sb[7] - prior_bg_.y()) * inv_sigma_;
        residuals[2] = (sb[8] - prior_bg_.z()) * inv_sigma_;
        if (jacobians && jacobians[0]) {
            Eigen::Map<Eigen::Matrix<double, 3, 9, Eigen::RowMajor>> J(jacobians[0]);
            J.setZero();
            J(0, 6) = inv_sigma_;
            J(1, 7) = inv_sigma_;
            J(2, 8) = inv_sigma_;
        }
        return true;
    }

  private:
    Eigen::Vector3d prior_bg_;
    double inv_sigma_;
};

/**
 * Runtime-configurable ZUPT thresholds & factor weights (loaded from files/zupt_calib.json
 * after the 5-cycle Hold-Still vs Very-Slow-Creep calibration, or handheld-safe defaults).
 *
 * Visual thresholds are rotation-compensated flow RATES in px/s (coherent 2D + radial scene
 * translation rate, plus per-feature median and p75 rates) computed over a ~0.16 s rolling
 * visual window on the newest frame (and over the exact interval dt for older window slots),
 * cancelling single-frame SuperPoint/LightGlue keypoint jitter by ~1/sqrt(N) and remaining
 * invariant to MARGIN_SECOND_NEW interval duration growth.
 */
inline double zuptClamp(double v, double lo, double hi) {
    return std::max(lo, std::min(hi, v));
}

struct ZuptConfig {
    bool enabled = true;
    bool auto_adjust = true;                // true = live self-adjusting jitter/tremor adapter (respects tuned flow_coh & sigmas)
    double max_mean_gyro_radps = 0.055;     // ~3.2 deg/s (manual mode ceiling)
    double max_peak_gyro_radps = 0.130;     // ~7.4 deg/s
    double max_acc_std_mps2 = 0.16;
    double max_grav_err_mps2 = 0.45;
    double max_flow_coh_rate_pxps = 4.5;    // depth-normalized (30 cm equiv) coherent rate (~3.1 mm/s)
    double max_flow_med_rate_pxps = 8.0;    // median per-feature flow rate (px/s)
    double max_flow_p75_rate_pxps = 12.0;   // 75th-percentile per-feature flow rate (px/s)
    double sigma_vel_mps = 0.012;
    double sigma_pos_m = 0.007;             // <= 0 disables ZuptPoseDispFactor (velocity-only ZUPT)

    /** Cumulative depth-normalized displacement limit (30 cm equiv px) from lock-entry anchor. */
    double maxAnchorDispPx() const {
        return zuptClamp(0.45 * max_flow_coh_rate_pxps, 1.5, 4.5);
    }
};

/**
 * Live visual-inertial motion metrics computed on the newest sliding-window interval [fc-1 -> fc]
 * (with ~0.16 s depth-normalized coherent flow rate + cumulative lock-anchor check) even while
 * ZUPT is temporarily disabled during calibration.
 */
struct ZuptMotionSample {
    double mean_gyro_radps = 0.0;
    double peak_gyro_radps = 0.0;
    double acc_std_mps2 = 0.0;
    double grav_err_mps2 = 0.0;
    double flow_coh_rate_pxps = 0.0;        // depth-normalized to 0.30 m reference distance
    double flow_med_rate_pxps = 0.0;
    double flow_p75_rate_pxps = 0.0;
    double scene_depth_m = 0.30;            // live median triangulated scene depth (m)
    double vis_speed_mps = 0.0;             // direct metric visual camera speed (m/s)
    double anchor_disp_px = 0.0;            // cumulative depth-normalized shift from lock anchor
    double interval_dt_s = 0.0;             // exact pre_integrations[j]->sum_dt for long-interval pose guard
    double interval_coh_px = 0.0;           // cumulative depth-normalized visual shift across [i -> j]
    bool is_newest_interval = true;         // true for newest window edge [fc-1 -> fc]
    bool anchor_active = false;
    bool anchor_broken = false;             // true when cumulative anchor drift broke lock
    int flow_count = 0;
    bool imu_valid = false;
    bool valid = false;
};

/**
 * Live self-adjusting noise-floor tracker for Auto-Adjust ZUPT (`ZuptConfig::auto_adjust == true`).
 * Observes ONLY ZUPT-independent raw signals (incoherent pixel jitter spread `med - coh`, `p75 - coh`
 * and handheld wrist tremor gated strictly by rotation-compensated visual stillness `coh < 2.5 px/s`),
 * overriding manual threshold sliders so stale manual calibrations can never choke live Auto ZUPT.
 */
struct ZuptAutoAdapter {
    double jitter_med_ema = 2.6;   // incoherent per-feature median spread (px/s)
    double jitter_p75_ema = 4.2;   // incoherent per-feature p75 spread (px/s)
    double gyro_mean_ema = 0.036;  // handheld gyro tremor when visually still (rad/s)
    double gyro_peak_ema = 0.075;  // handheld peak gyro when visually still (rad/s)
    double acc_std_ema = 0.065;    // handheld accel jitter when visually still (m/s^2)
    int updates = 0;

    void reset() { *this = ZuptAutoAdapter{}; }

    void observe(const ZuptMotionSample &m) {
        if (!m.valid || !m.imu_valid) return;
        if (m.flow_coh_rate_pxps < 8.0) {
            const double jm = zuptClamp(std::max(0.0, m.flow_med_rate_pxps - m.flow_coh_rate_pxps), 0.3, 12.0);
            const double jp = zuptClamp(std::max(0.0, m.flow_p75_rate_pxps - m.flow_coh_rate_pxps), 0.5, 18.0);
            const double am = (jm < jitter_med_ema) ? 0.08 : 0.035;
            const double ap = (jp < jitter_p75_ema) ? 0.08 : 0.035;
            jitter_med_ema += am * (jm - jitter_med_ema);
            jitter_p75_ema += ap * (jp - jitter_p75_ema);
        }
        // Only adapt handheld wrist tremor while raw rotation-compensated visual flow proves stillness (< ~1.7 mm/s).
        if (m.flow_coh_rate_pxps < 2.5) {
            const double gm = zuptClamp(m.mean_gyro_radps, 0.005, 0.085);
            const double gp = zuptClamp(m.peak_gyro_radps, 0.012, 0.180);
            const double ac = zuptClamp(m.acc_std_mps2, 0.015, 0.220);
            const double agm = (gm < gyro_mean_ema) ? 0.06 : 0.05;
            const double agp = (gp < gyro_peak_ema) ? 0.06 : 0.05;
            const double aac = (ac < acc_std_ema) ? 0.06 : 0.05;
            gyro_mean_ema += agm * (gm - gyro_mean_ema);
            gyro_peak_ema += agp * (gp - gyro_peak_ema);
            acc_std_ema += aac * (ac - acc_std_ema);
            ++updates;
        }
    }

    ZuptConfig activeConfig(const ZuptConfig &base) const {
        ZuptConfig c = base;
        if (!base.enabled || !base.auto_adjust) return c;
        c.max_mean_gyro_radps = zuptClamp(std::max(0.028, gyro_mean_ema * 1.85), 0.028, 0.110);
        c.max_peak_gyro_radps = zuptClamp(
            std::max(0.070, std::max(gyro_peak_ema * 2.0, c.max_mean_gyro_radps * 2.1)),
            0.070, 0.240);
        c.max_acc_std_mps2 = zuptClamp(std::max(0.110, acc_std_ema * 2.2), 0.110, 0.280);
        c.max_grav_err_mps2 = 0.45;
        // Respect instrumentally tuned (or default tightened 4.5 px/s) coherent flow cutoff and
        // Ceres factor sigmas while adapting per-scene incoherent feature jitter & wrist tremor live.
        c.max_flow_coh_rate_pxps = zuptClamp(
            (std::isfinite(base.max_flow_coh_rate_pxps) && base.max_flow_coh_rate_pxps > 0.5)
                ? base.max_flow_coh_rate_pxps : 4.5,
            2.0, 9.0);
        c.max_flow_med_rate_pxps = zuptClamp(c.max_flow_coh_rate_pxps + 1.7 * jitter_med_ema, 6.5, 20.0);
        c.max_flow_p75_rate_pxps = zuptClamp(
            std::max(c.max_flow_med_rate_pxps * 1.20, c.max_flow_coh_rate_pxps + 2.0 * jitter_p75_ema),
            9.5, 28.0);
        c.sigma_vel_mps = zuptClamp(
            (std::isfinite(base.sigma_vel_mps) && base.sigma_vel_mps > 0.001)
                ? base.sigma_vel_mps : 0.012,
            0.006, 0.040);
        c.sigma_pos_m = (std::isfinite(base.sigma_pos_m) && base.sigma_pos_m > 0.0005)
            ? zuptClamp(base.sigma_pos_m, 0.003, 0.020)
            : 0.0;
        return c;
    }
};

/**
 * Continuous Soft-ZUPT evaluation result: smoothly grades Ceres velocity/pose uncertainty with
 * stationarity confidence w in [0, 1] instead of an abrupt binary cliff.
 */
struct ZuptEvalResult {
    double weight = 0.0;        // 0.0 (free motion) .. 1.0 (high-confidence stationary lock)
    double max_ratio = 999.0;   // worst metric / threshold ratio across all active gates
    double sigma_vel_eff = 0.0; // > 0 when ZuptVelocityFactor should be added
    double sigma_pos_eff = 0.0; // > 0 when ZuptPoseDispFactor should be added
    bool active = false;        // weight >= 0.04
    bool seg_freeze = false;    // weight >= 0.50 (safe for 60 Hz inter-frame dP=0 freeze)
};

inline ZuptEvalResult evaluateZuptSoft(const ZuptMotionSample &m, const ZuptConfig &cfg) {
    ZuptEvalResult out;
    if (!cfg.enabled || !m.valid || m.anchor_broken)
        return out;
    if (!m.is_newest_interval && m.interval_coh_px > 2.5)
        return out;
    auto ratio = [](double v, double lim) -> double {
        if (!std::isfinite(v) || !std::isfinite(lim) || lim <= 1e-9) return 999.0;
        return std::max(0.0, v / lim);
    };
    double r = 0.0;
    r = std::max(r, ratio(m.mean_gyro_radps, cfg.max_mean_gyro_radps));
    r = std::max(r, ratio(m.peak_gyro_radps, cfg.max_peak_gyro_radps));
    r = std::max(r, ratio(m.acc_std_mps2, cfg.max_acc_std_mps2));
    r = std::max(r, ratio(m.grav_err_mps2, cfg.max_grav_err_mps2));
    r = std::max(r, ratio(m.flow_coh_rate_pxps, cfg.max_flow_coh_rate_pxps));
    r = std::max(r, ratio(m.flow_med_rate_pxps, cfg.max_flow_med_rate_pxps));
    r = std::max(r, ratio(m.flow_p75_rate_pxps, cfg.max_flow_p75_rate_pxps));
    if (m.anchor_active) {
        r = std::max(r, ratio(m.anchor_disp_px, cfg.maxAnchorDispPx()));
    }
    out.max_ratio = r;
    if (r >= 1.0) {
        return out;
    }
    if (r <= 0.45) {
        out.weight = 1.0;
    } else {
        const double u = (r - 0.45) / 0.55;
        const double one_m = std::max(0.0, 1.0 - u);
        out.weight = one_m * one_m;
    }
    if (out.weight >= 0.04) {
        out.active = true;
        out.sigma_vel_eff = cfg.sigma_vel_mps / std::sqrt(out.weight);
        // Structural anti-snap guard: never clamp P_j - P_i = 0 across multi-second sliding-window
        // intervals (dt > 0.35 s) or intervals with cumulative visual translation > 2.0 px, and
        // require high stationarity confidence (w >= 0.50) so slow 10-25 mm/s scans never rubber-band.
        const bool safe_pose_interval =
            (m.interval_dt_s <= 0.35) && (m.interval_coh_px <= 2.0);
        if (cfg.sigma_pos_m > 0.0 && out.weight >= 0.50 && safe_pose_interval) {
            out.sigma_pos_eff = cfg.sigma_pos_m / out.weight;
        }
        out.seg_freeze = (out.weight >= 0.50);
    }
    return out;
}

struct VisualFlowRates {
    double coh_px = 0.0;            // depth-normalized (0.30 m equiv) coherent shift in px
    double raw_coh_px = 0.0;        // raw unscaled coherent shift in px (for instant 1-frame break)
    double coh_rate_pxps = 0.0;     // depth-normalized coherent flow rate (px/s at 0.30 m ref)
    double med_rate_pxps = 0.0;     // pixel-space median per-feature flow rate (px/s)
    double p75_rate_pxps = 0.0;     // pixel-space 75th-percentile flow rate (px/s)
    double vis_speed_mps = 0.0;     // direct metric visual camera speed (m/s)
    double scene_depth_m = 0.30;    // effective scene depth used for normalization (m)
    int count = 0;
    bool valid = false;
};

/**
 * Compute rotation-compensated visual flow rates (px/s) from matched normalized camera rays
 * (p_a -> p_b) across dt_sec.
 *
 * When per-feature depths (`ray_depths_m`, metres, <=0 if unconverged) or `fallback_depth_m`
 * are available from SuperVINS landmarks, each feature's coherent shift is normalized by
 * `Z_k / 0.30 m` (clamped to `[0.33, 3.50]`) so `coh_rate_pxps` and `vis_speed_mps` are
 * automatically distance-invariant across 10 cm – 105 cm working distances while preserving exact
 * backwards-compatible `px/s` scale at 30 cm.
 */
inline bool computeVisualFlowMetrics(
    const std::vector<std::pair<Eigen::Vector3d, Eigen::Vector3d>> &ray_pairs,
    const Eigen::Matrix3d &R_cb_ca,
    double focal_length,
    double dt_sec,
    VisualFlowRates &out,
    const std::vector<double> *ray_depths_m = nullptr,
    double fallback_depth_m = 0.30) {
    out = VisualFlowRates{};
    if (!R_cb_ca.allFinite() || !std::isfinite(focal_length) || focal_length <= 1.0)
        return false;
    constexpr double kRefDepthM = 0.30;
    const double fb_depth = (std::isfinite(fallback_depth_m) && fallback_depth_m >= 0.08 && fallback_depth_m <= 2.5)
        ? fallback_depth_m : kRefDepthM;
    const bool have_depths = (ray_depths_m != nullptr && ray_depths_m->size() == ray_pairs.size());

    std::vector<double> dxs_norm, dys_norm, rads_norm;
    std::vector<double> dxs_raw, dys_raw, rads_raw, mags, used_depths;
    dxs_norm.reserve(ray_pairs.size());
    dys_norm.reserve(ray_pairs.size());
    rads_norm.reserve(ray_pairs.size());
    dxs_raw.reserve(ray_pairs.size());
    dys_raw.reserve(ray_pairs.size());
    rads_raw.reserve(ray_pairs.size());
    mags.reserve(ray_pairs.size());
    used_depths.reserve(ray_pairs.size());

    for (size_t k = 0; k < ray_pairs.size(); ++k) {
        const Eigen::Vector3d &p_a = ray_pairs[k].first;
        const Eigen::Vector3d &p_b = ray_pairs[k].second;
        const Eigen::Vector3d p_rot = R_cb_ca * p_a;
        if (!p_rot.allFinite() || p_rot.z() <= 0.1 || !p_b.allFinite())
            continue;
        const double dx = (p_b.x() - p_rot.x() / p_rot.z()) * focal_length;
        const double dy = (p_b.y() - p_rot.y() / p_rot.z()) * focal_length;
        if (!std::isfinite(dx) || !std::isfinite(dy))
            continue;

        double z_m = fb_depth;
        if (have_depths) {
            const double zk = (*ray_depths_m)[k];
            if (std::isfinite(zk) && zk >= 0.08 && zk <= 2.5) {
                z_m = zk;
                used_depths.push_back(zk);
            }
        }
        const double dscale = zuptClamp(z_m / kRefDepthM, 0.33, 3.50);

        dxs_raw.push_back(dx);
        dys_raw.push_back(dy);
        dxs_norm.push_back(dx * dscale);
        dys_norm.push_back(dy * dscale);
        mags.push_back(std::hypot(dx, dy));

        const double r = std::hypot(p_b.x(), p_b.y());
        if (r > 0.08) {
            const double rad = (dx * p_b.x() + dy * p_b.y()) / r;
            rads_raw.push_back(rad);
            rads_norm.push_back(rad * dscale);
        }
    }
    out.count = static_cast<int>(mags.size());
    if (mags.size() < 10)
        return false;

    auto medianOf = [](std::vector<double> &v) -> double {
        const size_t mid = v.size() / 2;
        std::nth_element(v.begin(), v.begin() + mid, v.end());
        return v[mid];
    };
    const double coh_trans_norm = std::hypot(medianOf(dxs_norm), medianOf(dys_norm));
    const double coh_rad_norm = (rads_norm.size() >= 8) ? std::fabs(medianOf(rads_norm)) : 0.0;
    out.coh_px = std::max(coh_trans_norm, coh_rad_norm);

    const double coh_trans_raw = std::hypot(medianOf(dxs_raw), medianOf(dys_raw));
    const double coh_rad_raw = (rads_raw.size() >= 8) ? std::fabs(medianOf(rads_raw)) : 0.0;
    out.raw_coh_px = std::max(coh_trans_raw, coh_rad_raw);

    std::sort(mags.begin(), mags.end());
    const double med_px = mags[mags.size() / 2];
    const double p75_px = mags[(mags.size() * 3) / 4];

    const double dt_coh = std::max(0.012, std::isfinite(dt_sec) ? dt_sec : 0.033);
    const double dt_per_feat = std::max(0.10, dt_coh);
    out.coh_rate_pxps = out.coh_px / dt_coh;
    out.med_rate_pxps = med_px / dt_per_feat;
    out.p75_rate_pxps = p75_px / dt_per_feat;
    out.vis_speed_mps = out.coh_rate_pxps * (kRefDepthM / focal_length);
    out.scene_depth_m = (used_depths.size() >= 5)
        ? zuptClamp(medianOf(used_depths), 0.10, 1.50)
        : zuptClamp(fb_depth, 0.10, 1.50);
    out.valid = true;
    return true;
}

/**
 * Compute bias-corrected gyro rate and accelerometer magnitude dispersion around g_norm.
 * Shared between Estimator::computeIntervalMotionSample, isImuSamplesStationary, and 60 Hz vio_jni.
 */
inline bool computeImuMotionMetrics(
    const std::vector<Eigen::Vector3d> &acc_samples,
    const std::vector<Eigen::Vector3d> &gyr_samples,
    const Eigen::Vector3d &bg,
    double g_norm,
    const Eigen::Vector3d &ba,
    double &mean_w_out,
    double &max_w_out,
    double &std_a_out,
    double &grav_err_out) {
    const size_t n = std::min(acc_samples.size(), gyr_samples.size());
    if (n < 3 || !bg.allFinite()) return false;
    const bool has_ba = ba.allFinite() && ba.squaredNorm() > 0.0;
    double sum_w = 0.0;
    double max_w = 0.0;
    double sum_a = 0.0;
    double sum_a2 = 0.0;
    double sum_ac = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const Eigen::Vector3d &a = acc_samples[k];
        const Eigen::Vector3d &g = gyr_samples[k];
        if (!a.allFinite() || !g.allFinite()) return false;
        const double w = (g - bg).norm();
        sum_w += w;
        if (w > max_w) max_w = w;
        const double am = a.norm();
        sum_a += am;
        sum_a2 += am * am;
        if (has_ba) {
            sum_ac += (a - ba).norm();
        }
    }
    const double inv_n = 1.0 / static_cast<double>(n);
    mean_w_out = sum_w * inv_n;
    max_w_out = max_w;
    const double mean_raw = sum_a * inv_n;
    const double var_a = std::max(0.0, sum_a2 * inv_n - mean_raw * mean_raw);
    std_a_out = std::sqrt(var_a);
    double grav_err = std::fabs(mean_raw - g_norm);
    if (has_ba) {
        const double mean_corr = sum_ac * inv_n;
        grav_err = std::min(grav_err, std::fabs(mean_corr - g_norm));
    }
    grav_err_out = grav_err;
    return true;
}

/**
 * Shared inertial stationarity check for both sliding-window ZUPT (Estimator) and 60 Hz
 * inter-frame IMU propagation (vio_jni). Evaluates bias-corrected gyro rate and accelerometer
 * magnitude dispersion around g_norm (checking both raw and ba-corrected magnitudes so uncalibrated
 * static accel offsets |ba| > 0.45 m/s^2 never disable ZUPT).
 */
inline bool isImuSamplesStationary(
    const std::vector<Eigen::Vector3d> &acc_samples,
    const std::vector<Eigen::Vector3d> &gyr_samples,
    const Eigen::Vector3d &bg,
    double g_norm = 9.81,
    const Eigen::Vector3d &ba = Eigen::Vector3d::Zero(),
    double max_mean_gyro_radps = 0.055,
    double max_peak_gyro_radps = 0.130,
    double max_acc_std_mps2 = 0.16,
    double max_grav_err_mps2 = 0.45) {
    double mean_w = 0.0, max_w = 0.0, std_a = 0.0, grav_err = 0.0;
    if (!computeImuMotionMetrics(acc_samples, gyr_samples, bg, g_norm, ba,
                                 mean_w, max_w, std_a, grav_err)) {
        return false;
    }
    return mean_w < max_mean_gyro_radps &&
           max_w < max_peak_gyro_radps &&
           std_a < max_acc_std_mps2 &&
           grav_err < max_grav_err_mps2;
}
