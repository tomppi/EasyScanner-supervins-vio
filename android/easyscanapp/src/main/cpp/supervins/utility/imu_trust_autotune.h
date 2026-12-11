#pragma once

#include "zupt_autotune.h"
#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <vector>

namespace supervins {

struct ImuTrustMetrics {
    bool valid = false;
    int matched = 0;
    int reboots = 0;
    double span_sec = 0.0;
    double gt_span_cm = 0.0;          // Max 3D Euclidean travel span measured by ChArUco board (cm)
    double gt_path_cm = 0.0;          // Cumulative 3D path length measured by ChArUco board (cm)
    double vio_span_cm = 0.0;         // VIO's measured distance over the exact same peak-span pair (cm)
    double dist_err_mm = 999.0;       // |vio_span_cm - gt_span_cm| * 10 (mm) on the ~30 cm travel
    double scale_ratio = 1.0;         // Median ||pv_b - pv_a|| / ||pg_b - pg_a|| across long chords
    double scale_err_pct = 100.0;     // |scale_ratio - 1.0| * 100 (%)
    double ate_rmse_mm = 999.0;       // Fixed-scale (s=1) rigid SE(3) Kabsch 3D ATE RMSE (mm)
    double step_rms_mm = 999.0;       // Frame-to-frame step error RMS (penalizes jitter if ACC_N too loose)
    double max_snap_mm = 999.0;       // Worst single-step pose discontinuity vs board (mm)
    double score_mm = 1e9;            // Composite objective (lower is better)
};

/**
 * Evaluate a headless SuperVINS replay at a candidate ACC_N scale against metric optical ChArUco
 * ground truth over a ~30 cm known-distance travel.
 *
 * Uses STRICT fixed-scale (s = 1.0) rigid SE(3) Kabsch alignment so any metric scale error from
 * over-trusting accelerometer bias/vibration is fully exposed in ATE, 30 cm span error, and
 * long-chord scale ratio, while step RMS & reboot penalties guard against under-trusting ACC_N.
 */
inline ImuTrustMetrics evaluateImuTrustReplayAgainstGt(
    const std::vector<ZuptPoseSample> &vio_pts,
    const std::vector<ZuptPoseSample> &gt_pts,
    int reboots = 0) {
    ImuTrustMetrics out;
    out.reboots = reboots;
    if (vio_pts.size() < 25 || gt_pts.size() < 25) {
        return out;
    }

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
        if (dt_gt <= 1e-6 || dt_gt > 0.14) continue;
        if (!g0.p.allFinite() || !g1.p.allFinite()) continue;
        // Reject rare board PnP flip outliers (> 15 cm in <= 0.14 s).
        if ((g1.p - g0.p).norm() > 0.15) continue;
        const double u = (t - g0.ts) / dt_gt;
        const Eigen::Vector3d pg = g0.p + u * (g1.p - g0.p);
        pairs.push_back(Pair{t, vio_pts[vi].p, pg});
    }

    const int N = static_cast<int>(pairs.size());
    out.matched = N;
    if (N < 25) return out;
    out.span_sec = pairs.back().ts - pairs.front().ts;
    if (out.span_sec < 1.5) return out;

    // 1. Measure exact ChArUco path length and peak 3D travel span (ideally ~30 cm).
    double gt_path_m = 0.0;
    for (int i = 1; i < N; ++i) {
        const double dt = pairs[i].ts - pairs[i - 1].ts;
        if (dt > 1e-4 && dt <= 0.25) {
            const double d = (pairs[i].pg - pairs[i - 1].pg).norm();
            if (d < 0.15) gt_path_m += d;
        }
    }
    out.gt_path_cm = gt_path_m * 100.0;

    // Find the peak Euclidean span pair (i_best, j_best) across the matched trajectory.
    int best_i = 0, best_j = N - 1;
    double max_span_m = 0.0;
    const int stride_span = std::max(1, N / 120);
    for (int i = 0; i < N; i += stride_span) {
        for (int j = i + 1; j < N; j += stride_span) {
            const double d = (pairs[j].pg - pairs[i].pg).norm();
            if (d > max_span_m) {
                max_span_m = d;
                best_i = i;
                best_j = j;
            }
        }
    }
    if (max_span_m < 0.10) {
        // Need at least 10 cm of real optical board travel to calibrate metric scale/accel trust.
        return out;
    }
    out.gt_span_cm = max_span_m * 100.0;
    const double vio_span_m = (pairs[best_j].pv - pairs[best_i].pv).norm();
    out.vio_span_cm = vio_span_m * 100.0;
    out.dist_err_mm = std::fabs(vio_span_m - max_span_m) * 1000.0;

    // 2. Robust long-chord metric scale ratio across all pairs separated by >= max(12 cm, 55% of span).
    const double min_chord_m = std::max(0.10, std::min(0.18, 0.55 * max_span_m));
    std::vector<double> chord_ratios;
    chord_ratios.reserve(256);
    const int stride_ch = std::max(1, N / 64);
    for (int i = 0; i < N; i += stride_ch) {
        for (int j = i + 2; j < N; j += stride_ch) {
            const double dg = (pairs[j].pg - pairs[i].pg).norm();
            if (dg < min_chord_m) continue;
            const double dv = (pairs[j].pv - pairs[i].pv).norm();
            if (std::isfinite(dv) && dv > 0.01) {
                chord_ratios.push_back(dv / dg);
            }
        }
    }
    if (!chord_ratios.empty()) {
        std::nth_element(chord_ratios.begin(),
                         chord_ratios.begin() + chord_ratios.size() / 2,
                         chord_ratios.end());
        out.scale_ratio = chord_ratios[chord_ratios.size() / 2];
    } else {
        out.scale_ratio = vio_span_m / max_span_m;
    }
    out.scale_err_pct = std::fabs(out.scale_ratio - 1.0) * 100.0;

    // 3. Fixed-scale (s = 1.0) rigid SE(3) Kabsch alignment: pg_i ≈ R * pv_i + t.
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
    if (!R.allFinite() || !t.allFinite()) return out;

    double sum_ate2 = 0.0;
    for (int i = 0; i < N; ++i) {
        const Eigen::Vector3d e = (R * pairs[i].pv + t) - pairs[i].pg;
        sum_ate2 += e.squaredNorm();
    }
    out.ate_rmse_mm = std::sqrt(sum_ate2 / static_cast<double>(N)) * 1000.0;

    // 4. Frame-to-frame step error RMS and max snap (catches jitter if ACC_N is too loose).
    double step_sq_sum = 0.0;
    int step_cnt = 0;
    double max_snap = 0.0;
    for (int i = 1; i < N; ++i) {
        const double dt = pairs[i].ts - pairs[i - 1].ts;
        if (dt <= 1e-4 || dt > 0.16) continue;
        const Eigen::Vector3d dp_g = pairs[i].pg - pairs[i - 1].pg;
        const Eigen::Vector3d dp_v = R * (pairs[i].pv - pairs[i - 1].pv);
        const double err_mm = (dp_v - dp_g).norm() * 1000.0;
        if (!std::isfinite(err_mm)) continue;
        step_sq_sum += err_mm * err_mm;
        ++step_cnt;
        if (err_mm > max_snap) max_snap = err_mm;
    }
    out.step_rms_mm = (step_cnt > 0) ? std::sqrt(step_sq_sum / static_cast<double>(step_cnt)) : 999.0;
    out.max_snap_mm = max_snap;

    // 5. Composite score (mm, lower is better):
    //    Balances rigid 3D trajectory accuracy, exact 30 cm distance error, multi-chord metric
    //    scale fidelity, frame-to-frame smoothness, and zero-reboot stability.
    const double scale_mm_equiv = out.scale_err_pct * (out.gt_span_cm * 0.10);  // 1% on 30 cm = 3.0 mm
    out.score_mm = out.ate_rmse_mm +
                   0.85 * out.dist_err_mm +
                   0.60 * scale_mm_equiv +
                   1.50 * out.step_rms_mm +
                   0.30 * out.max_snap_mm +
                   50.0 * static_cast<double>(reboots);
    out.valid = std::isfinite(out.score_mm) && out.ate_rmse_mm < 500.0;
    return out;
}

inline std::vector<double> buildImuTrustStage1(double cur_acc_scale) {
    const double cur = std::clamp(cur_acc_scale, 0.8, 16.0);
    // Index [0] is ALWAYS 1.0x (true raw discrete Kalibr baseline, zero hidden multiplier),
    // [1] is ALWAYS current scale.
    std::vector<double> out = {1.0, cur};
    const double grid[] = {1.5, 2.2, 3.2, 4.5, 6.5, 9.5, 13.5};
    for (double g : grid) {
        bool dup = false;
        for (size_t i = 2; i < out.size(); ++i) {
            if (std::fabs(out[i] - g) < 0.08 * g) { dup = true; break; }
        }
        if (std::fabs(g - 1.0) < 0.08 || std::fabs(g - cur) < 0.08 * cur) dup = true;
        if (!dup) out.push_back(g);
    }
    return out;
}

inline std::vector<double> buildImuTrustStage2(double best_scale, const std::vector<double> &tested) {
    const double mults[] = {0.74, 0.87, 1.15, 1.32};
    std::vector<double> out;
    for (double m : mults) {
        const double cand = std::clamp(std::round(best_scale * m * 20.0) / 20.0, 0.8, 16.0);
        bool dup = false;
        for (double prev : tested) {
            if (std::fabs(prev - cand) < 0.05 * std::max(1.0, prev)) { dup = true; break; }
        }
        for (double prev : out) {
            if (std::fabs(prev - cand) < 0.05 * std::max(1.0, prev)) { dup = true; break; }
        }
        if (!dup) out.push_back(cand);
    }
    return out;
}

}  // namespace supervins
