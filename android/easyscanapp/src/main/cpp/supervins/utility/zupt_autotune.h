#pragma once

#include "../factor/zupt_factor.h"
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <vector>

namespace supervins {

struct ZuptPoseSample {
    double ts = 0.0;
    Eigen::Vector3d p = Eigen::Vector3d::Zero();
};

struct ZuptTuneMetrics {
    bool valid = false;
    int matched = 0;
    int reboots = 0;
    double span_sec = 0.0;
    double ate_rmse_mm = 999.0;       // Fixed-scale (s=1) 3D ATE RMSE vs ChArUco board (mm)
    double still_drift_mm = 999.0;    // Drift during board-verified stationary holds (< 4 mm/s) (mm)
    double slow_step_rms_mm = 999.0;  // Step error during board-verified slow motion (4..35 mm/s) (mm)
    double max_snap_mm = 999.0;       // Worst single-step pose discontinuity vs board (mm)
    double p95_step_err_mm = 999.0;   // 95th-percentile single-step error vs board (mm)
    double score_mm = 1e9;            // Composite instrumental loss (lower is better)
};

/**
 * Align a replayed VIO trajectory (Wide camera center in VIO world, metres) to ChArUco optical
 * ground truth (Wide camera center in board frame, metres) via fixed-scale (s = 1.0) rigid SE(3)
 * Kabsch alignment, then compute exact instrumental ZUPT quality metrics.
 */
inline ZuptTuneMetrics evaluateZuptReplayAgainstGt(
    const std::vector<ZuptPoseSample> &vio_pts,
    const std::vector<ZuptPoseSample> &gt_pts,
    int reboots = 0) {
    ZuptTuneMetrics out;
    out.reboots = reboots;
    if (vio_pts.size() < 30 || gt_pts.size() < 30) {
        return out;
    }

    // 1. Pair each VIO pose with linearly interpolated ChArUco GT at the exact VIO timestamp.
    struct Pair {
        double ts;
        Eigen::Vector3d pv;
        Eigen::Vector3d pg;
    };
    std::vector<Pair> pairs;
    pairs.reserve(vio_pts.size());
    size_t gi = 0;
    for (size_t vi = 0; vi < vio_pts.size(); ++vi) {
        const double t = vio_pts[vi].ts;
        if (!std::isfinite(t) || !vio_pts[vi].p.allFinite()) continue;
        while (gi + 1 < gt_pts.size() && gt_pts[gi + 1].ts < t) {
            ++gi;
        }
        if (gi + 1 >= gt_pts.size()) break;
        const auto &g0 = gt_pts[gi];
        const auto &g1 = gt_pts[gi + 1];
        if (t < g0.ts || t > g1.ts) continue;
        const double dt_gt = g1.ts - g0.ts;
        if (dt_gt <= 1e-6 || dt_gt > 0.12) continue;
        if (!g0.p.allFinite() || !g1.p.allFinite()) continue;
        // Reject rare board PnP flip outliers (> 15 cm in <= 0.12 s).
        if ((g1.p - g0.p).norm() > 0.15) continue;
        const double u = (t - g0.ts) / dt_gt;
        const Eigen::Vector3d pg = g0.p + u * (g1.p - g0.p);
        pairs.push_back(Pair{t, vio_pts[vi].p, pg});
    }

    const int N = static_cast<int>(pairs.size());
    out.matched = N;
    if (N < 35) {
        return out;
    }
    out.span_sec = pairs.back().ts - pairs.front().ts;
    if (out.span_sec < 4.0) {
        return out;
    }

    // 2. Fixed-scale (s = 1.0) rigid SE(3) Kabsch alignment: pg_i ≈ R * pv_i + t.
    Eigen::Vector3d mu_v = Eigen::Vector3d::Zero();
    Eigen::Vector3d mu_g = Eigen::Vector3d::Zero();
    for (int i = 0; i < N; ++i) {
        mu_v += pairs[i].pv;
        mu_g += pairs[i].pg;
    }
    mu_v /= static_cast<double>(N);
    mu_g /= static_cast<double>(N);

    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (int i = 0; i < N; ++i) {
        cov.noalias() += (pairs[i].pg - mu_g) * (pairs[i].pv - mu_v).transpose();
    }
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(cov, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    Eigen::Matrix3d V = svd.matrixV();
    Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
    if ((U * V.transpose()).determinant() < 0.0) {
        S(2, 2) = -1.0;
    }
    const Eigen::Matrix3d R = U * S * V.transpose();
    const Eigen::Vector3d t = mu_g - R * mu_v;
    if (!R.allFinite() || !t.allFinite()) {
        return out;
    }

    // 3. Global 3D ATE RMSE (mm).
    double sum_ate2 = 0.0;
    for (int i = 0; i < N; ++i) {
        const Eigen::Vector3d e = (R * pairs[i].pv + t) - pairs[i].pg;
        sum_ate2 += e.squaredNorm();
    }
    out.ate_rmse_mm = std::sqrt(sum_ate2 / static_cast<double>(N)) * 1000.0;

    // 4. Per-step vector errors, slow-motion tracking error, max snap, and stationary hold drift.
    std::vector<double> all_step_mm;
    all_step_mm.reserve(static_cast<size_t>(N));
    double slow_sq_sum = 0.0;
    int slow_cnt = 0;
    double still_step_sq_sum = 0.0;
    int still_step_cnt = 0;

    // Stationary segment tracking: contiguous windows where board speed < 6 mm/s for >= 0.4 s.
    int seg_start = -1;
    std::vector<double> hold_drifts_mm;
    auto closeHoldSeg = [&](int seg_end) {
        if (seg_start < 0 || seg_end <= seg_start) {
            seg_start = -1;
            return;
        }
        const double dur = pairs[seg_end].ts - pairs[seg_start].ts;
        if (dur >= 0.40) {
            double max_wander_m = 0.0;
            const Eigen::Vector3d pv0 = R * pairs[seg_start].pv + t;
            const Eigen::Vector3d pg0 = pairs[seg_start].pg;
            for (int k = seg_start + 1; k <= seg_end; ++k) {
                const Eigen::Vector3d d_err = ((R * pairs[k].pv + t) - pv0) - (pairs[k].pg - pg0);
                const double en = d_err.norm();
                if (en > max_wander_m) max_wander_m = en;
            }
            hold_drifts_mm.push_back(max_wander_m * 1000.0);
        }
        seg_start = -1;
    };

    double max_snap = 0.0;
    for (int i = 1; i < N; ++i) {
        const double dt = pairs[i].ts - pairs[i - 1].ts;
        if (dt <= 1e-4 || dt > 0.16) {
            closeHoldSeg(i - 1);
            continue;
        }
        const Eigen::Vector3d dp_g = pairs[i].pg - pairs[i - 1].pg;
        const Eigen::Vector3d dp_v = R * (pairs[i].pv - pairs[i - 1].pv);
        const double step_err_mm = (dp_v - dp_g).norm() * 1000.0;
        const double gt_speed_mms = (dp_g.norm() / dt) * 1000.0;

        all_step_mm.push_back(step_err_mm);
        if (step_err_mm > max_snap) max_snap = step_err_mm;

        if (gt_speed_mms < 6.0) {
            if (seg_start < 0) seg_start = i - 1;
            still_step_sq_sum += step_err_mm * step_err_mm;
            ++still_step_cnt;
        } else {
            closeHoldSeg(i - 1);
            if (gt_speed_mms <= 35.0) {
                slow_sq_sum += step_err_mm * step_err_mm;
                ++slow_cnt;
            }
        }
    }
    closeHoldSeg(N - 1);

    if (all_step_mm.empty()) {
        return out;
    }
    std::sort(all_step_mm.begin(), all_step_mm.end());
    out.max_snap_mm = max_snap;
    out.p95_step_err_mm = all_step_mm[static_cast<size_t>((all_step_mm.size() - 1) * 0.95)];

    if (!hold_drifts_mm.empty()) {
        double sum_h = 0.0;
        for (size_t k = 0; k < hold_drifts_mm.size(); ++k) sum_h += hold_drifts_mm[k];
        out.still_drift_mm = sum_h / static_cast<double>(hold_drifts_mm.size());
    } else if (still_step_cnt > 0) {
        out.still_drift_mm = std::sqrt(still_step_sq_sum / static_cast<double>(still_step_cnt)) * 4.0;
    } else {
        out.still_drift_mm = out.ate_rmse_mm * 0.5;
    }

    if (slow_cnt >= 5) {
        out.slow_step_rms_mm = std::sqrt(slow_sq_sum / static_cast<double>(slow_cnt));
    } else {
        out.slow_step_rms_mm = out.p95_step_err_mm * 0.5;
    }

    // 5. Composite instrumental objective (mm): balances global 3D ATE, stationary hold lock,
    //    slow-motion tracking fidelity, and strict anti-snap smoothness.
    out.score_mm =
        1.00 * out.ate_rmse_mm +
        0.65 * out.still_drift_mm +
        2.50 * out.slow_step_rms_mm +
        0.45 * out.max_snap_mm +
        100.0 * static_cast<double>(std::max(0, reboots));
    out.valid = std::isfinite(out.score_mm);
    return out;
}

/** Build Stage-1 candidate ZUPT configs: [0]=ZUPT OFF, [1]=current, [2..11]=structured Auto grid. */
inline std::vector<ZuptConfig> buildZuptAutoTuneStage1(const ZuptConfig &current) {
    std::vector<ZuptConfig> out;
    out.reserve(12);

    // [0] Baseline: ZUPT OFF
    ZuptConfig off = current;
    off.enabled = false;
    off.auto_adjust = false;
    out.push_back(off);

    // [1] Baseline: Current user config
    out.push_back(current);

    auto makeAuto = [&](double flow_coh, double sig_v, double sig_p) -> ZuptConfig {
        ZuptConfig c = current;
        c.enabled = true;
        c.auto_adjust = true;
        c.max_flow_coh_rate_pxps = flow_coh;
        c.max_flow_med_rate_pxps = zuptClamp(flow_coh * 1.65, 6.0, 22.0);
        c.max_flow_p75_rate_pxps = zuptClamp(flow_coh * 2.40, 9.0, 32.0);
        c.sigma_vel_mps = sig_v;
        c.sigma_pos_m = sig_p;
        return c;
    };

    // Velocity-only ZUPT (zero pose clamp — maximum smoothness on slow sweeps)
    out.push_back(makeAuto(3.5, 0.010, 0.0));
    out.push_back(makeAuto(5.0, 0.012, 0.0));
    out.push_back(makeAuto(6.5, 0.015, 0.0));

    // Tight flow + soft/medium pose clamp
    out.push_back(makeAuto(3.0, 0.010, 0.008));
    out.push_back(makeAuto(4.0, 0.012, 0.007));
    out.push_back(makeAuto(4.5, 0.010, 0.005));

    // Medium flow + soft/medium pose clamp
    out.push_back(makeAuto(5.0, 0.012, 0.007));
    out.push_back(makeAuto(5.5, 0.015, 0.010));

    // Looser flow (for shakier hands / noisy scenes) with gentle sigmas
    out.push_back(makeAuto(6.5, 0.012, 0.008));
    out.push_back(makeAuto(7.5, 0.016, 0.010));
    return out;
}

/** Build Stage-2 local refinement candidates around the best Stage-1 ZUPT-ON config. */
inline std::vector<ZuptConfig> buildZuptAutoTuneStage2(const ZuptConfig &best) {
    std::vector<ZuptConfig> out;
    if (!best.enabled) return out;
    out.reserve(3);
    auto makePerturb = [&](double d_flow, double d_sig_p) -> ZuptConfig {
        ZuptConfig c = best;
        c.enabled = true;
        c.auto_adjust = true;
        c.max_flow_coh_rate_pxps = zuptClamp(best.max_flow_coh_rate_pxps + d_flow, 2.2, 8.5);
        c.max_flow_med_rate_pxps = zuptClamp(c.max_flow_coh_rate_pxps * 1.65, 6.0, 22.0);
        c.max_flow_p75_rate_pxps = zuptClamp(c.max_flow_coh_rate_pxps * 2.40, 9.0, 32.0);
        if (best.sigma_pos_m <= 0.0005 && d_sig_p > 0.0) {
            c.sigma_pos_m = 0.008;
        } else if (best.sigma_pos_m > 0.0005) {
            const double np = best.sigma_pos_m + d_sig_p;
            c.sigma_pos_m = (np < 0.003) ? 0.0 : zuptClamp(np, 0.003, 0.016);
        }
        return c;
    };
    out.push_back(makePerturb(-0.7, 0.0));
    out.push_back(makePerturb(+0.7, 0.0));
    out.push_back(makePerturb(0.0, best.sigma_pos_m > 0.0005 ? +0.0025 : +0.008));
    return out;
}

}  // namespace supervins
