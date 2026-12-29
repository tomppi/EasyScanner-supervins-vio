#include "vio_state.h"
#include "flight_log.h"

namespace supervins {
void setFrontendGravityHint(const Eigen::Vector3d &g_cam0, double ts);
}

namespace vio_internal {

void backendWorkerLoop(VioState *st) {
  // Isolate 2-thread Ceres (`vio-backend` + `vio-schur-0`) onto idle `BIG_LASER` (cpu3..4, nice -4)
  // when laser search is suppressed (`Laser OFF`), and switch to 1-thread barrier-free Ceres on
  // `BIG_VIO` (cpu5..6, nice -3) when Laser is ON so `BIG_LASER` stays 100% dedicated to laser
  // extraction and neither pool suffers cross-pool barrier stragglers.
  bool pinned_laser_suppressed = supervins::isLaserSearchSuppressed();
  const int big_cores = supervins::pinCurrentThreadToCluster(
      supervins::vioBackendCluster(pinned_laser_suppressed),
      "vio-backend",
      supervins::vioBackendNice(pinned_laser_suppressed));
  if (st->est) {
    const int max_live_ceres = supervins::vioBackendMaxThreads(pinned_laser_suppressed);
    st->est->setCeresNumThreads(std::max(1, std::min(max_live_ceres, big_cores > 0 ? big_cores : 2)));
  }
  uint64_t last_reset_count = st->est ? st->est->resetCount() : 0;
  for (;;) {
    BackendJob job;
    {
      std::unique_lock<std::mutex> lk(st->backend_mtx);
      st->backend_cv.wait(lk, [&] {
        return !st->backend_queue.empty() || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed)) break;
      job = std::move(st->backend_queue.front());
      st->backend_queue.pop_front();
    }
    st->backend_space_cv.notify_one();

    const bool cur_laser_suppressed = supervins::isLaserSearchSuppressed();
    if (cur_laser_suppressed != pinned_laser_suppressed) {
      pinned_laser_suppressed = cur_laser_suppressed;
      const int repinned_cores = supervins::pinCurrentThreadToCluster(
          supervins::vioBackendCluster(pinned_laser_suppressed),
          "vio-backend",
          supervins::vioBackendNice(pinned_laser_suppressed));
      if (st->est) {
        const int max_live_ceres = supervins::vioBackendMaxThreads(pinned_laser_suppressed);
        st->est->setCeresNumThreads(std::max(1, std::min(max_live_ceres, repinned_cores > 0 ? repinned_cores : 2)));
      }
    } else {
      supervins::ensureCurrentThreadPinnedPeriodic(
          supervins::vioBackendCluster(pinned_laser_suppressed),
          "vio-backend",
          supervins::vioBackendNice(pinned_laser_suppressed));
    }

    // Drop any pre-reboot frame that was in flight before a reboot/reset incremented reboot_epoch_.
    if (job.vio_epoch < st->reboot_epoch_.load(std::memory_order_acquire)) {
      continue;
    }

    try {
      // Serialize live Estimator access against ZUPT Auto-Tune start/reset handoff; while the
      // headless replay solver is running, drop queued live feature jobs cleanly.
      std::unique_lock<std::mutex> ebk(st->est_backend_mtx);
      if (st->tune_solving.load(std::memory_order_acquire)) {
        continue;
      }
      // Keep last_reset_count synchronized if SolveGuard reset st->est while we were idle.
      const uint64_t rc_before = st->est->resetCount();
      if (rc_before != last_reset_count) {
        last_reset_count = rc_before;
      }

      // Ensure 480 Hz IMU covers job.ts + current est->td (td may drift +1..2 ms between frames).
      const double need_imu_ts = job.ts + st->est->td;
      {
        std::unique_lock<std::mutex> ilk(st->imu_mtx);
        if (st->last_imu_ts < need_imu_ts) {
          st->imu_ready.wait_for(ilk, std::chrono::milliseconds(15), [&] {
            return st->shutting_down.load(std::memory_order_relaxed) || st->last_imu_ts >= need_imu_ts;
          });
        }
      }
      if (st->shutting_down.load(std::memory_order_relaxed)) break;

      if (st->tune_recording.load(std::memory_order_relaxed)) {
        std::lock_guard<std::mutex> tlk(st->tune_mtx);
        if (st->tune_recording.load(std::memory_order_relaxed) && st->tune_frames.size() < 2400) {
          st->tune_frames.push_back(VioState::RecordedFeatureFrame{job.ts, job.packet, job.cam0_readout_sec});
        }
      }

      // Per-frame focus-compensated cam0 intrinsics (identity when cam0 is fixed-focus UW).
      const supervins::CameraModel cam0_frame =
          makeCam0Model(st->cfg, job.cam0_fx_sc, job.cam0_fy_sc, job.cam0_dcx, job.cam0_dcy);

      // Keep raw sliding-window VIO strictly gauge-locked and decoupled from the Pre-Scan BA
      // locked world: `VioLoopCloser` (`PoseGraph6DoF`) is the single owner that pins post-lock
      // poses and the 3D Scan Box to Pre-Scan BA anchors without fighting `last_marginalization_info`
      // or IMU gravity.
      const auto t_opt0 = std::chrono::steady_clock::now();
      const double prev_before = st->est->prevTime;
      st->est->inputFeature(job.ts, job.packet, job.cam0_readout_sec);
      const double opt_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_opt0).count();
      supervins::adpfRecordBackendWorkNs(static_cast<int64_t>(opt_ms * 1e6));
      const uint64_t rc_after = st->est->resetCount();
      const bool est_reset = (rc_after != last_reset_count);
      last_reset_count = rc_after;
      const bool processed = (st->est->prevTime != prev_before);
      if (!processed && !est_reset) {
        std::lock_guard<std::mutex> blk(st->est->mBuf);
        while (!st->est->featureBuf.empty()) st->est->featureBuf.pop();
        continue;
      }

      st->processed_frames++;
      const double alpha = (st->processed_frames <= 1) ? 1.0 : 0.15;
      st->avg_track_ms += alpha * (job.track_ms - st->avg_track_ms);
      st->avg_stereo_ms += alpha * (job.stereo_ms - st->avg_stereo_ms);
      st->avg_opt_ms += alpha * (opt_ms - st->avg_opt_ms);
      st->avg_ceres_ms += alpha * (st->est->last_ceres_ms_ - st->avg_ceres_ms);
      st->avg_marg_ms += alpha * (st->est->last_marg_ms_ - st->avg_marg_ms);
      {
        const auto &cd = st->est->last_ceres_diag_;
        auto &w = st->ceres_win;
        w.n++;
        w.opt_ms += opt_ms;
        w.imu_ms += cd.imu_ms;
        w.pre_opt_ms += cd.pre_opt_ms;
        w.build_ms += cd.build_ms;
        w.ceres_ms += cd.ceres_ms;
        w.pre_ms += cd.pre_ms;
        w.res_ms += cd.res_ms;
        w.jac_ms += cd.jac_ms;
        w.lin_ms += cd.lin_ms;
        w.tr_other_ms += cd.tr_other_ms;
        w.post_ms += cd.post_ms;
        w.marg_ms += cd.marg_ms;
        w.dtor_ms += cd.dtor_ms;
        w.post_opt_ms += cd.post_opt_ms;
        w.feat_cnt += cd.feat_cnt;
        w.mono_cnt += cd.mono_cnt;
        w.st2_cnt += cd.st2_cnt;
        w.st1_cnt += cd.st1_cnt;
        w.rblk += cd.rblk;
        w.res_dim += cd.res_dim;
        w.peff += cd.peff;
        w.ok_steps += cd.ok_steps;
        w.fail_steps += cd.fail_steps;
        w.lin_solves += cd.lin_solves;
        w.jac_evals += cd.jac_evals;
        w.res_evals += cd.res_evals;
        if (cd.term_type == static_cast<int>(ceres::NO_CONVERGENCE)) w.no_conv_cnt++;
        if (cd.is_margin_old) w.marg_old_cnt++;
      }

      const bool is_init = (st->est->solver_flag.load(std::memory_order_relaxed) == Estimator::NON_LINEAR);
      const int idx = std::max(0, std::min(WINDOW_SIZE, st->est->frame_count));
      const Eigen::Matrix3d R_WI_cur = st->est->Rs[idx];
      const Eigen::Vector3d p_IinW_cur = st->est->Ps[idx];
      const Eigen::Matrix3d R_IC_cur = st->est->ric[0];
      const Eigen::Vector3d t_IC_cur = st->est->tic[0];
      const Eigen::Matrix3d R_WC_cur = R_WI_cur * R_IC_cur;

      // Unit world-up (+Z) vector expressed in cam0 frame: R_WC^T * e_z.
      Eigen::Vector3d grav_cam0_cur(0.0, 0.0, 1.0);
      if (is_init && R_WC_cur.allFinite()) {
        const Eigen::Vector3d g_c0 = R_WC_cur.transpose() * Eigen::Vector3d(0.0, 0.0, 1.0);
        const double gn = g_c0.norm();
        if (g_c0.allFinite() && gn > 1e-6) {
          grav_cam0_cur = g_c0 / gn;
          supervins::setFrontendGravityHint(grav_cam0_cur, job.ts);
        }
      }

      // Shared helper: propagate per-view anisotropic RaCo 2x2 covariance into raw VIO-world
      // 3x3 Sigma_3D = H_pp^{-1} (used for both display landmark ranking and live kf.p3d_cov_cam).
      const double cam0_focal_px =
          (cam0_frame.fx > 50.0 && cam0_frame.fy > 50.0) ? 0.5 * (cam0_frame.fx + cam0_frame.fy) : 450.0;
      const Eigen::Matrix3d R_IC1_cur_shared = st->est->ric[1];
      const Eigen::Vector3d t_IC1_cur_shared = st->est->tic[1];
      const double cam1_focal_px_shared = (st->cfg.has_cam1_intrinsics && st->cfg.cam1_fx > 50.0)
          ? 0.5 * (st->cfg.cam1_fx + st->cfg.cam1_fy)
          : cam0_focal_px;
      auto computeLiveLandmarkCov3dRaw = [&](
          const FeaturePerId &feat,
          const Eigen::Vector3d &p_w_raw,
          Eigen::Matrix3d &out_Sw_raw,
          double &out_sigma_max_m) -> bool {
        out_Sw_raw.setZero();
        out_sigma_max_m = 0.02;
        Eigen::Matrix3d H_pp = Eigen::Matrix3d::Zero();
        const int sf_l = feat.start_frame;
        for (size_t k = 0; k < feat.feature_per_frame.size(); ++k) {
          const int fi = sf_l + static_cast<int>(k);
          if (fi < 0 || fi > idx) break;
          if (!st->est->Rs[fi].allFinite() || !st->est->Ps[fi].allFinite()) continue;
          const auto &obs = feat.feature_per_frame[k];
          const Eigen::Matrix3d R_wc = st->est->Rs[fi] * R_IC_cur;
          const Eigen::Vector3d p_wc = st->est->Ps[fi] + st->est->Rs[fi] * t_IC_cur;
          const Eigen::Matrix3d R_cw = R_wc.transpose();
          const Eigen::Vector3d xc = R_cw * (p_w_raw - p_wc);
          if (xc.z() > 0.05) {
            Eigen::Matrix2d S2_inv = Eigen::Matrix2d::Identity() / 1.5;
            if (obs.has_cov) {
              const double a = obs.cov_xx + 0.25;
              const double b = obs.cov_xy;
              const double d = obs.cov_yy + 0.25;
              const double tr = a + d;
              const double diff = a - d;
              const double disc = std::hypot(diff, 2.0 * b);
              const double lmax = std::clamp(0.5 * (tr + disc), 0.45, 25.0);
              const double lmin = std::clamp(0.5 * (tr - disc), 0.45, 25.0);
              double cxx, cxy, cyy;
              if (disc > 1e-12) {
                const double th = 0.5 * std::atan2(2.0 * b, diff);
                const double cs = std::cos(th), sn = std::sin(th);
                cxx = lmax * cs * cs + lmin * sn * sn;
                cxy = (lmax - lmin) * cs * sn;
                cyy = lmax * sn * sn + lmin * cs * cs;
              } else {
                cxx = cyy = lmax;
                cxy = 0.0;
              }
              const double det = std::max(cxx * cyy - cxy * cxy, 1e-9);
              S2_inv << cyy / det, -cxy / det,
                       -cxy / det,  cxx / det;
            }
            const double iz = 1.0 / xc.z();
            Eigen::Matrix<double, 2, 3> Jc;
            Jc << cam0_focal_px * iz, 0.0, -cam0_focal_px * xc.x() * iz * iz,
                  0.0, cam0_focal_px * iz, -cam0_focal_px * xc.y() * iz * iz;
            const Eigen::Matrix<double, 2, 3> Jw = Jc * R_cw;
            H_pp.noalias() += Jw.transpose() * S2_inv * Jw;
          }
          if (obs.is_stereo && st->stereo_active) {
            const Eigen::Matrix3d R_wc1 = st->est->Rs[fi] * R_IC1_cur_shared;
            const Eigen::Vector3d p_wc1 = st->est->Ps[fi] + st->est->Rs[fi] * t_IC1_cur_shared;
            const Eigen::Matrix3d R_cw1 = R_wc1.transpose();
            const Eigen::Vector3d xc1 = R_cw1 * (p_w_raw - p_wc1);
            if (xc1.z() > 0.05) {
              Eigen::Matrix2d S2r_inv = Eigen::Matrix2d::Identity() / 2.5;
              if (obs.has_cov_right) {
                const double a = std::clamp(obs.covRight_xx + 0.35, 0.70, 36.0);
                const double b = obs.covRight_xy;
                const double d = std::clamp(obs.covRight_yy + 0.35, 0.70, 36.0);
                const double det = std::max(a * d - b * b, 0.25);
                S2r_inv << d / det, -b / det,
                          -b / det,  a / det;
              }
              const double iz1 = 1.0 / xc1.z();
              Eigen::Matrix<double, 2, 3> Jc1;
              Jc1 << cam1_focal_px_shared * iz1, 0.0, -cam1_focal_px_shared * xc1.x() * iz1 * iz1,
                     0.0, cam1_focal_px_shared * iz1, -cam1_focal_px_shared * xc1.y() * iz1 * iz1;
              const Eigen::Matrix<double, 2, 3> Jw1 = Jc1 * R_cw1;
              H_pp.noalias() += Jw1.transpose() * S2r_inv * Jw1;
            }
          }
        }
        const Eigen::Matrix3d Hs = 0.5 * (H_pp + H_pp.transpose());
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(Hs);
        if (es.info() != Eigen::Success) return false;
        const Eigen::Vector3d ev = es.eigenvalues();
        if (!ev.allFinite() || ev[0] <= 1.0) return false;
        const Eigen::Matrix3d V = es.eigenvectors();
        out_Sw_raw = V * Eigen::Vector3d(1.0 / ev[0], 1.0 / ev[1], 1.0 / ev[2]).asDiagonal() * V.transpose();
        if (!out_Sw_raw.allFinite()) return false;
        out_sigma_max_m = std::sqrt(1.0 / ev[0]);
        return std::isfinite(out_sigma_max_m);
      };

      // Snapshot up to 256 tightly triangulated multi-view 3D landmarks into drift-corrected world
      // metres (via peekSmoothDrift so the live loop-closure EMA is never mutated by diagnostics).
      // Rejects 1-frame/2-frame 15 mm stereo-only depths, low-parallax hovering features, and high
      // multi-frame reprojection outliers so VioSurfaceLaserCalibrator fits an unbiased surface.
      std::vector<float> landmarks_world_tmp;
      std::vector<float> landmarks_world_cov6_tmp;
      std::vector<float> live_landmarks_world_tmp;
      std::unordered_map<int, Eigen::Vector3d> solved_world_pts_tmp;
      std::vector<Eigen::Vector3d> obs_rays_scratch;
      obs_rays_scratch.reserve(WINDOW_SIZE + 1);
      // Narrow eigensolver/ranking gate: keep `solved_world_pts_snapshot`, `q_live`,
      // `updateBackendTrack3DGate`, and `st->stable_landmarks` running unconditionally at 60 Hz,
      // and run `q_strict` + `SelfAdjointEigenSolver` + top-N export at 60 Hz when actively queried
      // (Pre-Scan, Guided Plane Refit, Tap-to-Lock, VIO overlay) or at 5 Hz warm heartbeat otherwise.
      const int64_t now_lm_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch()).count();
      const int64_t last_lm_q_ns = st->last_landmarks_query_ns.load(std::memory_order_relaxed);
      const bool want_live_landmarks =
          (st->processed_frames < 90u) ||
          ((st->processed_frames % 12u) == 0u) ||
          (last_lm_q_ns > 0 && (now_lm_ns - last_lm_q_ns) < 2000000000LL);
      bool updated_live_landmarks = false;
      if (is_init && R_WI_cur.allFinite() && p_IinW_cur.allFinite() &&
          R_IC_cur.allFinite() && t_IC_cur.allFinite()) {
        Eigen::Matrix3d R_align = Eigen::Matrix3d::Identity();
        Eigen::Vector3d t_align = Eigen::Vector3d::Zero();
        const bool has_drift = computeDisplayAlign(st, R_align, t_align);

        // Keep the oriented 3D Scan Box snapshot ready for true 3D landmark gating & PersistentVioMap
        // classification. (The 2D silhouette ROI for RaCo/XFeat is updated on vio-vis at the exact
        // current frame timestamp via nativeVioUpdateScanBoxRoiAt, so vio-backend must not overwrite
        // it with frame N-1's stale pose.)
        supervins::ObjectBox3D box3d{};
        {
          VioState::ObjectScanBox3D box;
          {
            std::lock_guard<std::mutex> blk(st->obj_box_mtx);
            box = st->obj_box;
          }
          box3d = toObjectBox3D(box);
        }
        std::vector<std::pair<int, int8_t>> backend_gate_entries;
        if (box3d.active) {
          backend_gate_entries.reserve(st->est->f_manager.feature.size() + 64);
        }
        const auto lm_policy = supervins::VioLandmarkGatePolicy::forFocalPx(cam0_focal_px);
        const auto &lm_cfg = lm_policy.strict_calib;
        const auto &lm_live_mv_cfg = lm_policy.live_mv;
        const auto &lm_live_st_cfg = lm_policy.live_stereo;

        struct ScoredLandmark {
          double score;
          Eigen::Vector3f p_w;
          std::array<float, 6> cov6;
        };
        std::vector<ScoredLandmark> scored;
        std::vector<ScoredLandmark> live_scored;
        scored.reserve(st->est->f_manager.feature.size());
        live_scored.reserve(st->est->f_manager.feature.size());
        solved_world_pts_tmp.reserve(st->est->f_manager.feature.size());
        const uint64_t cur_bf = st->processed_frames;

        auto computeLiveLandmarkCov3d = [&](
            const FeaturePerId &feat,
            const Eigen::Vector3d &p_w_raw,
            std::array<float, 6> &out_cov6,
            double &out_sigma_max_m) -> bool {
          out_cov6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          Eigen::Matrix3d Sw;
          if (!computeLiveLandmarkCov3dRaw(feat, p_w_raw, Sw, out_sigma_max_m)) return false;
          if (has_drift) Sw = R_align * Sw * R_align.transpose();
          if (!Sw.allFinite()) return false;
          out_cov6 = {
              static_cast<float>(Sw(0, 0)),
              static_cast<float>(0.5 * (Sw(0, 1) + Sw(1, 0))),
              static_cast<float>(0.5 * (Sw(0, 2) + Sw(2, 0))),
              static_cast<float>(Sw(1, 1)),
              static_cast<float>(0.5 * (Sw(1, 2) + Sw(2, 1))),
              static_cast<float>(Sw(2, 2)),
          };
          return true;
        };

        for (const auto &f : st->est->f_manager.feature) {
          if (f.solve_flag != 1) continue;
          if (!std::isfinite(f.estimated_depth) || f.estimated_depth < 0.08 || f.estimated_depth > 8.0) continue;
          if (f.feature_per_frame.empty()) continue;
          const int sf = f.start_frame;
          const int n_obs = static_cast<int>(f.feature_per_frame.size());
          if (sf < 0 || sf > idx || n_obs < 2) continue;
          if (!st->est->Rs[sf].allFinite() || !st->est->Ps[sf].allFinite()) continue;

          int stereo_obs_cnt = 0;
          obs_rays_scratch.clear();
          for (const auto &obs : f.feature_per_frame) {
            if (obs.is_stereo) ++stereo_obs_cnt;
            obs_rays_scratch.push_back(obs.point);
          }

          if (n_obs >= 3 || (stereo_obs_cnt >= 2 && f.estimated_depth <= 0.90)) {
            const Eigen::Vector3d pts_j = R_IC_cur * (f.estimated_depth * f.feature_per_frame[0].point) + t_IC_cur;
            const Eigen::Vector3d pts_w = st->est->Rs[sf] * pts_j + st->est->Ps[sf];
            if (pts_w.allFinite()) {
              solved_world_pts_tmp.emplace(f.feature_id, pts_w);
            }
          }

          supervins::LandmarkQualityResult q_strict;
          if (want_live_landmarks && n_obs >= lm_cfg.min_obs_high_parallax) {
            q_strict = supervins::evaluateMultiViewLandmark(
                sf, idx, f.estimated_depth, obs_rays_scratch,
                st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, lm_cfg);
          }

          supervins::LandmarkQualityResult q_live;
          if (n_obs >= lm_live_mv_cfg.min_obs_high_parallax) {
            q_live = supervins::evaluateMultiViewLandmark(
                sf, idx, f.estimated_depth, obs_rays_scratch,
                st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, lm_live_mv_cfg);
          }
          if (!q_live.ok && st->stereo_active && stereo_obs_cnt >= 1 &&
              n_obs >= lm_live_st_cfg.min_obs &&
              f.estimated_depth <= lm_live_st_cfg.max_depth_m) {
            q_live = supervins::evaluateMultiViewLandmark(
                sf, idx, f.estimated_depth, obs_rays_scratch,
                st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, lm_live_st_cfg);
            if (q_live.ok) {
              q_live.quality_score = std::max(q_live.quality_score, 2.0 / (0.35 + q_live.rms_reproj_px));
            }
          }
          if (!q_live.ok && !q_strict.ok) continue;

          const Eigen::Vector3d p_w_cand = q_live.ok ? q_live.p_w : q_strict.p_w;
          if (!p_w_cand.allFinite()) continue;

          // Early 3D Scan Box background classification even while depth is still settling.
          if (box3d.active && q_live.ok) {
            const Eigen::Vector3d p_w_box = has_drift ? (R_align * p_w_cand + t_align) : p_w_cand;
            if (p_w_box.allFinite()) {
              const bool in_box_3d = box3d.containsWorld3D(p_w_box.x(), p_w_box.y(), p_w_box.z(), 0.015);
              backend_gate_entries.emplace_back(f.feature_id, in_box_3d ? int8_t(1) : int8_t(-1));
            }
          }

          auto &sl = st->stable_landmarks[f.feature_id];
          const Eigen::Vector3d cam_center_cur = p_IinW_cur + R_WI_cur * t_IC_cur;
          if (supervins::VioLandmarkGatePolicy::updateStability(sl, p_w_cand, cam_center_cur, cur_bf) < 2) {
            continue;
          }

          solved_world_pts_tmp[f.feature_id] = sl.p_w_locked;
          if (!want_live_landmarks) continue;

          const Eigen::Vector3d p_w_disp = has_drift ? (R_align * sl.p_w_locked + t_align) : sl.p_w_locked;
          if (!p_w_disp.allFinite()) continue;

          std::array<float, 6> lm_cov6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          double lm_sig_max_m = 0.015;
          const bool have_lm_cov = computeLiveLandmarkCov3d(f, sl.p_w_locked, lm_cov6, lm_sig_max_m);
          // Favor 3D-tight RaCo corners over aperture-degenerate 1D edges in top-N landmark ranking.
          const double aniso_bonus = have_lm_cov ? std::clamp(0.010 / (0.002 + lm_sig_max_m), 0.25, 3.0) : 1.0;

          if (q_strict.ok && sl.stable_solves >= 3) {
            scored.push_back(ScoredLandmark{q_strict.quality_score * aniso_bonus, p_w_disp.cast<float>(), lm_cov6});
          }
          if (q_live.ok) {
            live_scored.push_back(ScoredLandmark{q_live.quality_score * aniso_bonus, p_w_disp.cast<float>(), lm_cov6});
          }
        }

        if ((cur_bf % 60u) == 0u && !st->stable_landmarks.empty()) {
          for (auto it = st->stable_landmarks.begin(); it != st->stable_landmarks.end(); ) {
            if (cur_bf > it->second.last_seen_frame + 45u) {
              it = st->stable_landmarks.erase(it);
            } else {
              ++it;
            }
          }
        }

        supervins::updateBackendTrack3DGate(std::move(backend_gate_entries), box3d.active);
        if (want_live_landmarks) {
          updated_live_landmarks = true;
          constexpr size_t MAX_LANDMARKS = 256;
          constexpr size_t MAX_LIVE_LANDMARKS = 300;
          if (scored.size() > MAX_LANDMARKS) {
            std::partial_sort(
                scored.begin(), scored.begin() + MAX_LANDMARKS, scored.end(),
                [](const ScoredLandmark &a, const ScoredLandmark &b) { return a.score > b.score; });
            scored.resize(MAX_LANDMARKS);
          }
          landmarks_world_tmp.reserve(scored.size() * 3);
          landmarks_world_cov6_tmp.reserve(scored.size() * 6);
          for (const auto &s : scored) {
            landmarks_world_tmp.push_back(s.p_w.x());
            landmarks_world_tmp.push_back(s.p_w.y());
            landmarks_world_tmp.push_back(s.p_w.z());
            for (int c = 0; c < 6; ++c) landmarks_world_cov6_tmp.push_back(s.cov6[static_cast<size_t>(c)]);
          }

          if (live_scored.size() > MAX_LIVE_LANDMARKS) {
            std::partial_sort(
                live_scored.begin(), live_scored.begin() + MAX_LIVE_LANDMARKS, live_scored.end(),
                [](const ScoredLandmark &a, const ScoredLandmark &b) { return a.score > b.score; });
            live_scored.resize(MAX_LIVE_LANDMARKS);
          }
          live_landmarks_world_tmp.reserve(live_scored.size() * 3);
          for (const auto &s : live_scored) {
            live_landmarks_world_tmp.push_back(s.p_w.x());
            live_landmarks_world_tmp.push_back(s.p_w.y());
            live_landmarks_world_tmp.push_back(s.p_w.z());
          }
        }
      }

      bool rebooted = false;
      uint32_t new_epoch = st->reboot_epoch_.load(std::memory_order_relaxed);
      {
        std::lock_guard<std::mutex> slk(st->state_mtx);
        rebooted = (st->initialized && !is_init) || est_reset;
        if (rebooted) {
          new_epoch = st->reboot_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        }
        st->initialized = is_init;
        st->init_ready_to_move = (!is_init && st->est->frame_count >= WINDOW_SIZE);
        st->zupt_active = is_init && st->est->last_zupt_newest_;
        st->zupt_weight = is_init ? st->est->last_zupt_weight_ : 0.0;
        st->zupt_eff_cfg = st->est->last_effective_zupt_cfg_;
        st->last_motion = st->est->last_motion_sample_;
        st->pose_cam_ts = job.ts;
        st->current_td = st->est->td;
        st->R_WI = R_WI_cur;
        st->p_IinW = p_IinW_cur;
        st->v_IinW = st->est->Vs[idx];
        st->bg = st->est->Bgs[idx];
        st->ba = st->est->Bas[idx];
        st->R_IC = R_IC_cur;
        st->t_IC = t_IC_cur;
        st->grav_cam0 = grav_cam0_cur;
        st->stereo_obs_snapshot = job.stereo_obs;
        if (updated_live_landmarks || !is_init) {
          st->landmarks_world_xyz.swap(landmarks_world_tmp);
          st->landmarks_world_cov6.swap(landmarks_world_cov6_tmp);
          st->live_landmarks_world_xyz.swap(live_landmarks_world_tmp);
        }
        if (is_init) {
          if (!st->state_history.empty() && job.ts <= st->state_history.back().pose_cam_ts) {
            st->state_history.clear();
          }
          // Back-update in-window snapshots with latest Ceres + 2-World refined states so delayed
          // Wide queries never interpolate from pre-optimization / pre-pull snapshots.
          for (auto &snap : st->state_history) {
            for (int wi = 0; wi <= idx; ++wi) {
              if (std::fabs(st->est->Headers[wi] - snap.pose_cam_ts) < 1e-4) {
                if (st->est->Rs[wi].allFinite() && st->est->Ps[wi].allFinite() && st->est->Vs[wi].allFinite()) {
                  snap.td = st->est->td;
                  snap.R_WI = st->est->Rs[wi];
                  snap.p_IinW = st->est->Ps[wi];
                  snap.v_IinW = st->est->Vs[wi];
                  snap.bg = st->est->Bgs[wi];
                  snap.ba = st->est->Bas[wi];
                  snap.R_IC = R_IC_cur;
                  snap.t_IC = t_IC_cur;
                }
                break;
              }
            }
          }
          st->state_history.push_back(VioState::PoseSnapshot{
              job.ts, st->est->td, R_WI_cur, p_IinW_cur, st->est->Vs[idx],
              st->est->Bgs[idx], st->est->Bas[idx], R_IC_cur, t_IC_cur, st->zupt_active});
          while (st->state_history.size() > 24) st->state_history.pop_front();
        } else {
          st->state_history.clear();
        }
        st->predicted_pts_snapshot = st->est->latest_predicted_pts;
        st->solved_world_pts_snapshot.swap(solved_world_pts_tmp);
      }
      if (rebooted) {
        const std::string reboot_reason = !st->est->last_failure_reason.empty()
            ? st->est->last_failure_reason
            : (est_reset ? "estimator reset" : "init lost");
        st->est->last_failure_reason.clear();
        st->stable_landmarks.clear();
        st->est->fast_lm_solver_.clearWorldLandmarkAnchors();
        // Re-seed cleared Estimator IMU queues from recent_imu (valid lock order: est_backend_mtx -> imu_mtx)
        // so the first post-reboot frame never runs with 1 IMU sample or rank-12 covariance.
        if (est_reset) {
          std::lock_guard<std::mutex> ilk(st->imu_mtx);
          const double seed_from = std::max(0.0, st->last_imu_ts - 0.15);
          for (const auto &s : st->recent_imu) {
            if (s.ts >= seed_from) {
              st->est->inputIMU(s.ts, s.acc, s.gyr);
            }
          }
        }
        st->pending_frontend_reset.store(true, std::memory_order_release);
        st->pending_st_cam1_reset.store(true, std::memory_order_release);
        // Release est_backend_mtx BEFORE acquiring st_match_mtx / backend_mtx to preserve strict lock ordering.
        ebk.unlock();
        {
          std::lock_guard<std::mutex> mlk(st->st_match_mtx);
          st->st_match_queue.clear();
        }
        st->st_match_space_cv.notify_all();
        {
          std::lock_guard<std::mutex> blk(st->backend_mtx);
          st->backend_queue.clear();
        }
        st->backend_space_cv.notify_all();
        if (st->loop_closer) {
          __android_log_print(ANDROID_LOG_WARN, VTAG,
                              "SuperVINS reboot/reset detected (epoch=%u, est_reset=%d, reason=%s); resetting VioLoopCloser",
                              new_epoch, est_reset ? 1 : 0, reboot_reason.c_str());
          supervins::flightLog(supervins::FlightLevel::WARN, "VIO",
                               "SuperVINS reboot (epoch=%u): %s; loop map cleared",
                               new_epoch, reboot_reason.c_str());
          supervins::flightSetStatus("VIO", supervins::SubsysState::WARN,
                                     "Rebooted (epoch=%u: %s)", new_epoch, reboot_reason.c_str());
          st->loop_closer->reset();
          st->near_kf_snapshot_hint.store(false, std::memory_order_relaxed);
        }
        continue;
      }

      // Universal Virtual-Anchor Loop Closure: saves 5 cm RaCo-C + XFeat keyframes for
      // live 4-DoF loop closure, Pre-Scan 6-DoF BA Lock, and post-scan Global BA.
      // Never snapshot on an interleaved 60 Hz KLT frame (`job.raw_n == 0`): leaving
      // `submitted_kf = false` sets `near_kf_snapshot_hint = true` below so the immediate next
      // visual frame (~11 ms later) runs full 200-kp NPU RaCo-C + XFeatDesc + full Wide luma.
      if (is_init && st->loop_closer && R_WI_cur.allFinite() && p_IinW_cur.allFinite()) {
        const Eigen::Vector3d p_CinW_cur = p_IinW_cur + R_WI_cur * t_IC_cur;
        const double cur_omega_radps = job.have_omega_imu ? job.omega_imu.norm() : 0.0;
        bool submitted_kf = false;
        if (job.raw_n > 0 && st->loop_closer->shouldSnapshot(p_CinW_cur, R_WC_cur, job.ts, cur_omega_radps)) {
          const supervins::CameraModel &cam = cam0_frame;

          // Two-tier 3D anchor quality inside VioLoopCloser keyframes:
          //  - quality = 1: standard SuperVINS solved depth (`size >= 3 || hasStereoObservation()`)
          //    so RANSAC PnP retains full 60-100+ 3D keypoints/kf and never starves loop closures
          //    on `p3d` (solvePnPRansac + 2.4 px reproj + gravity check rejects outliers).
          //  - quality = 2: strict multi-view parallax + reprojection verified landmark, exported by
          //    `exportAnchorPointsWorld()` for VioSurfaceLaserCalibrator & cyan refit diamonds.
          //  - Phase 3B: populate `cov_cam6` directly from live RaCo Sigma_3D (`computeLiveLandmarkCov3dRaw`)
          //    rotated into `cam0_cur` so live loop closures receive full anisotropic 3D covariance!
          struct LoopAnchor3d {
            Eigen::Vector3f p_cam;
            uint8_t quality;
            std::array<float, 6> cov_cam6;
          };
          std::unordered_map<int, LoopAnchor3d> fid_to_p3d;
          fid_to_p3d.reserve(st->est->f_manager.feature.size());
          const auto kf_lm_policy = supervins::VioLandmarkGatePolicy::forFocalPx(cam0_focal_px);
          const auto &loop_hq_cfg = kf_lm_policy.loop_hq_mv;
          const auto &loop_hq_st_cfg = kf_lm_policy.loop_hq_stereo;

          for (const auto &f : st->est->f_manager.feature) {
            if (f.solve_flag != 1) continue;
            if (!std::isfinite(f.estimated_depth) || f.estimated_depth < 0.08 || f.estimated_depth > 8.0) continue;
            if (f.feature_per_frame.empty()) continue;
            const bool well_obs =
                (f.feature_per_frame.size() >= 3) ||
                (f.hasStereoObservation() && f.estimated_depth <= 0.85);
            if (!well_obs) continue;
            const int sf = f.start_frame;
            if (sf < 0 || sf > idx) continue;
            if (!st->est->Rs[sf].allFinite() || !st->est->Ps[sf].allFinite()) continue;
            const Eigen::Vector3d p_cam_s = f.estimated_depth * f.feature_per_frame[0].point;
            const Eigen::Vector3d p_w = st->est->Rs[sf] * (R_IC_cur * p_cam_s + t_IC_cur) + st->est->Ps[sf];
            const Eigen::Vector3d p_cam_cur = R_IC_cur.transpose() * (R_WI_cur.transpose() * (p_w - p_IinW_cur) - t_IC_cur);
            if (!p_cam_cur.allFinite() || p_cam_cur.z() < 0.08 || p_cam_cur.z() > 8.0) continue;

            uint8_t qtier = 1;
            Eigen::Vector3d p_cam_export = p_cam_cur;
            Eigen::Vector3d p_w_for_cov = p_w;
            const int n_f_obs = static_cast<int>(f.feature_per_frame.size());
            if (n_f_obs >= 2) {
              int st_obs_cnt = 0;
              obs_rays_scratch.clear();
              for (const auto &obs : f.feature_per_frame) {
                if (obs.is_stereo) ++st_obs_cnt;
                obs_rays_scratch.push_back(obs.point);
              }
              const int req_solves = supervins::VioLandmarkGatePolicy::requiredAnchorSolves(st_obs_cnt, n_f_obs);
              auto it_sl = st->stable_landmarks.find(f.feature_id);
              if (it_sl != st->stable_landmarks.end() && it_sl->second.stable_solves >= req_solves) {
                supervins::LandmarkQualityResult q;
                if (n_f_obs >= 3) {
                  q = supervins::evaluateMultiViewLandmark(
                      sf, idx, f.estimated_depth, obs_rays_scratch,
                      st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, loop_hq_cfg);
                }
                if (!q.ok && supervins::VioLandmarkGatePolicy::stereoQualifiesForAnchor(
                        st->stereo_active, st_obs_cnt, n_f_obs, f.estimated_depth, loop_hq_st_cfg)) {
                  q = supervins::evaluateMultiViewLandmark(
                      sf, idx, f.estimated_depth, obs_rays_scratch,
                      st->est->Rs, st->est->Ps, R_IC_cur, t_IC_cur, loop_hq_st_cfg);
                }
                if (q.ok) {
                  const Eigen::Vector3d p_cam_locked =
                      R_IC_cur.transpose() * (R_WI_cur.transpose() * (it_sl->second.p_w_locked - p_IinW_cur) - t_IC_cur);
                  if (p_cam_locked.allFinite() && p_cam_locked.z() >= 0.08 && p_cam_locked.z() <= 8.0) {
                    qtier = 2;
                    p_cam_export = p_cam_locked;
                    p_w_for_cov = it_sl->second.p_w_locked;
                  }
                }
              }
            }
            std::array<float, 6> cov_cam6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            Eigen::Matrix3d Sw_raw;
            double sig_max_tmp = 0.02;
            if (computeLiveLandmarkCov3dRaw(f, p_w_for_cov, Sw_raw, sig_max_tmp)) {
              const Eigen::Matrix3d Sc = R_WC_cur.transpose() * Sw_raw * R_WC_cur;
              if (Sc.allFinite() && Sc(0, 0) > 0.0 && Sc(1, 1) > 0.0 && Sc(2, 2) > 0.0) {
                cov_cam6 = {
                    static_cast<float>(Sc(0, 0)),
                    static_cast<float>(0.5 * (Sc(0, 1) + Sc(1, 0))),
                    static_cast<float>(0.5 * (Sc(0, 2) + Sc(2, 0))),
                    static_cast<float>(Sc(1, 1)),
                    static_cast<float>(0.5 * (Sc(1, 2) + Sc(2, 1))),
                    static_cast<float>(Sc(2, 2)),
                };
              }
            }
            fid_to_p3d[f.feature_id] = LoopAnchor3d{p_cam_export.cast<float>(), qtier, cov_cam6};
          }

          // Enrich freshly born stereo features (e.g., on kf 0..2 before 3-frame parallax)
          // using closed-form cam0-cam1 triangulation (quality = 1; multi-view calibration
          // export still strictly requires quality == 2) + exact 2-view stereo cam0 covariance.
          if (st->stereo_active && job.stereo_obs > 0) {
            const Eigen::Matrix3d R_IC1_cur = st->est->ric[1];
            const Eigen::Vector3d t_IC1_cur = st->est->tic[1];
            if (R_IC1_cur.allFinite() && t_IC1_cur.allFinite()) {
              const Eigen::Matrix3d R_c1_c0 = R_IC1_cur.transpose() * R_IC_cur;
              const Eigen::Vector3d t_c1_c0 = R_IC1_cur.transpose() * (t_IC_cur - t_IC1_cur);
              if (t_c1_c0.norm() > 0.004) {
                for (const auto &pkv : job.packet) {
                  if (pkv.second.size() < 2) continue;
                  if (fid_to_p3d.find(pkv.first) != fid_to_p3d.end()) continue;
                  const Eigen::Matrix<double, 10, 1> *o0 = nullptr;
                  const Eigen::Matrix<double, 10, 1> *o1 = nullptr;
                  for (const auto &co : pkv.second) {
                    if (co.first == 0) o0 = &co.second;
                    else if (co.first == 1) o1 = &co.second;
                  }
                  if (!o0 || !o1) continue;
                  const Eigen::Vector3d r0((*o0)(0), (*o0)(1), 1.0);
                  const Eigen::Vector3d r1((*o1)(0), (*o1)(1), 1.0);
                  const Eigen::Vector3d a = R_c1_c0 * r0;
                  const Eigen::Vector3d u = a.cross(r1);
                  const double uu = u.squaredNorm();
                  if (uu < 1e-10) continue;
                  const double z0 = -u.dot(t_c1_c0.cross(r1)) / uu;
                  if (!std::isfinite(z0) || z0 < 0.10 || z0 > 0.85) continue;
                  const Eigen::Vector3d p_c0 = z0 * r0;
                  const Eigen::Vector3d p_c1 = z0 * a + t_c1_c0;
                  if (!p_c1.allFinite() || p_c1.z() <= 0.08) continue;
                  const double e1_px = std::hypot(p_c1.x() / p_c1.z() - r1.x(),
                                                  p_c1.y() / p_c1.z() - r1.y()) * cam0_focal_px;
                  if (std::isfinite(e1_px) && e1_px <= 1.8) {
                    std::array<float, 6> st_cov6 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                    const double iz0 = 1.0 / p_c0.z();
                    const double iz1 = 1.0 / p_c1.z();
                    Eigen::Matrix<double, 2, 3> J0, J1;
                    J0 << cam0_focal_px * iz0, 0.0, -cam0_focal_px * p_c0.x() * iz0 * iz0,
                          0.0, cam0_focal_px * iz0, -cam0_focal_px * p_c0.y() * iz0 * iz0;
                    J1 << cam1_focal_px_shared * iz1, 0.0, -cam1_focal_px_shared * p_c1.x() * iz1 * iz1,
                          0.0, cam1_focal_px_shared * iz1, -cam1_focal_px_shared * p_c1.y() * iz1 * iz1;
                    const Eigen::Matrix<double, 2, 3> J1_c0 = J1 * R_c1_c0;
                    const Eigen::Matrix3d Hc =
                        (1.0 / 1.5) * (J0.transpose() * J0) + (1.0 / 2.5) * (J1_c0.transpose() * J1_c0);
                    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(0.5 * (Hc + Hc.transpose()));
                    if (es.info() == Eigen::Success && es.eigenvalues().allFinite() && es.eigenvalues()[0] > 1.0) {
                      const Eigen::Matrix3d Sc = es.eigenvectors() *
                          Eigen::Vector3d(1.0 / es.eigenvalues()[0], 1.0 / es.eigenvalues()[1], 1.0 / es.eigenvalues()[2]).asDiagonal() *
                          es.eigenvectors().transpose();
                      if (Sc.allFinite() && Sc(0, 0) > 0.0 && Sc(1, 1) > 0.0 && Sc(2, 2) > 0.0) {
                        st_cov6 = {
                            static_cast<float>(Sc(0, 0)),
                            static_cast<float>(0.5 * (Sc(0, 1) + Sc(1, 0))),
                            static_cast<float>(0.5 * (Sc(0, 2) + Sc(2, 0))),
                            static_cast<float>(Sc(1, 1)),
                            static_cast<float>(0.5 * (Sc(1, 2) + Sc(2, 1))),
                            static_cast<float>(Sc(2, 2)),
                        };
                      }
                    }
                    fid_to_p3d[pkv.first] = LoopAnchor3d{p_c0.cast<float>(), 1, st_cov6};
                  }
                }
              }
            }
          }

          const auto roi_kf = supervins::getObjectRoi640();
          const supervins::ObjectBox3D box3d_kf = supervins::getGlobalObjectBox3D();
          Eigen::Matrix3d R_align_kf = Eigen::Matrix3d::Identity();
          Eigen::Vector3d t_align_kf = Eigen::Vector3d::Zero();
          if (box3d_kf.active) {
            computeDisplayAlign(st, R_align_kf, t_align_kf);
          }
          const Eigen::Matrix3d R_WC_disp_kf = R_align_kf * R_WC_cur;
          const Eigen::Vector3d p_CinW_disp_kf = R_align_kf * p_CinW_cur + t_align_kf;
          supervins::VirtualAnchorKeyframe kf;
          kf.ts = job.ts;
          kf.p_IinW_vio = p_IinW_cur;
          kf.R_WI_vio = R_WI_cur;
          kf.p_CinW_vio = p_CinW_cur;
          kf.R_WC_vio = R_WC_cur;
          kf.R_IC = R_IC_cur;
          kf.t_IC = t_IC_cur;
          kf.roi_active = box3d_kf.active || roi_kf.active;
          kf.is_fixed_anchor = false;
          kf.kp.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.un.reserve((size_t)supervins::LOOP_MAX_KF_KP * 2);
          kf.cov.reserve((size_t)supervins::LOOP_MAX_KF_KP * 3);
          kf.desc.reserve((size_t)supervins::LOOP_MAX_KF_KP * supervins::LOOP_DESC_DIM);
          kf.in_roi.reserve((size_t)supervins::LOOP_MAX_KF_KP);
          kf.has_3d.reserve((size_t)supervins::LOOP_MAX_KF_KP);
          kf.p3d_cam.reserve((size_t)supervins::LOOP_MAX_KF_KP);
          kf.p3d_cov_cam.reserve((size_t)supervins::LOOP_MAX_KF_KP);

          const size_t n_td_avail = job.t_desc.size() / static_cast<size_t>(DESC_DIM);
          const size_t nt = std::min({job.t_ids.size(), job.t_kp.size(), n_td_avail});
          std::vector<int> kf_tracked_fids;
          kf_tracked_fids.reserve(nt);
          for (size_t i = 0; i < nt && kf.n_kp < supervins::LOOP_MAX_KF_KP; ++i) {
            auto it3 = fid_to_p3d.find(job.t_ids[i]);
            if (it3 == fid_to_p3d.end()) continue;
            if (i < job.t_desc_valid.size() && job.t_desc_valid[i] == 0u) continue;
            cv::Point2f proj;
            if (!cam.project(it3->second.p_cam.cast<double>(), proj)) continue;
            const float du = proj.x - job.t_kp[i].x;
            const float dv = proj.y - job.t_kp[i].y;
            if (du * du + dv * dv > 16.0f) continue;

            const Eigen::Vector2d un = cam.undistort(job.t_kp[i].x, job.t_kp[i].y);
            kf.kp.push_back(job.t_kp[i].x);
            kf.kp.push_back(job.t_kp[i].y);
            kf.un.push_back((float)un.x());
            kf.un.push_back((float)un.y());
            if (i < job.t_cov.size()) {
              kf.cov.push_back(job.t_cov[i].x());
              kf.cov.push_back(job.t_cov[i].y());
              kf.cov.push_back(job.t_cov[i].z());
            } else {
              kf.cov.push_back(0.0f); kf.cov.push_back(0.0f); kf.cov.push_back(0.0f);
            }
            const float *td_ptr = job.t_desc.data() + i * static_cast<size_t>(DESC_DIM);
            kf.desc.insert(kf.desc.end(), td_ptr, td_ptr + DESC_DIM);
            uint8_t in_r_flag = 0u;
            if (box3d_kf.active) {
              const Eigen::Vector3d pw_d = R_WC_disp_kf * it3->second.p_cam.cast<double>() + p_CinW_disp_kf;
              in_r_flag = (pw_d.allFinite() && box3d_kf.containsWorld3D(pw_d.x(), pw_d.y(), pw_d.z(), 0.015)) ? 1u : 0u;
            } else if (roi_kf.active && roi_kf.contains(job.t_kp[i].x, job.t_kp[i].y)) {
              in_r_flag = 1u;
            }
            kf.in_roi.push_back(in_r_flag);
            kf.has_3d.push_back(it3->second.quality);
            kf.p3d_cam.push_back(it3->second.p_cam);
            kf.p3d_cov_cam.push_back(it3->second.cov_cam6);
            kf_tracked_fids.push_back(job.t_ids[i]);
            kf.n_kp++;
            kf.n_3d++;
          }

          // Prioritize in-ROI raw keypoints first (keeping RaCo-C score order within each group)
          // so LOOP_MAX_KF_KP=280 never drops object features in favor of background clutter.
          std::vector<int> raw_order;
          raw_order.reserve(static_cast<size_t>(std::max(0, job.raw_n)));
          if (roi_kf.active && job.raw_n > 0) {
            for (int i = 0; i < job.raw_n; ++i) {
              if (roi_kf.contains(job.raw_kp[i * 2], job.raw_kp[i * 2 + 1])) raw_order.push_back(i);
            }
            for (int i = 0; i < job.raw_n; ++i) {
              if (!roi_kf.contains(job.raw_kp[i * 2], job.raw_kp[i * 2 + 1])) raw_order.push_back(i);
            }
          } else {
            for (int i = 0; i < job.raw_n; ++i) raw_order.push_back(i);
          }

          const int n_tracked_kp = kf.n_kp;
          const bool have_raw_cov = (job.raw_cov.size() == (size_t)job.raw_n * 3);
          for (int i : raw_order) {
            if (kf.n_kp >= supervins::LOOP_MAX_KF_KP) break;
            const float ux = job.raw_kp[i * 2];
            const float uy = job.raw_kp[i * 2 + 1];
            bool dup = false;
            for (int k = 0; k < n_tracked_kp; ++k) {
              const float dx = ux - kf.kp[k * 2];
              const float dy = uy - kf.kp[k * 2 + 1];
              if (dx * dx + dy * dy < 36.0f) { dup = true; break; }
            }
            if (dup) continue;
            const Eigen::Vector2d un = cam.undistort(ux, uy);
            kf.kp.push_back(ux);
            kf.kp.push_back(uy);
            kf.un.push_back((float)un.x());
            kf.un.push_back((float)un.y());
            if (have_raw_cov) {
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 0]);
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 1]);
              kf.cov.push_back(job.raw_cov[(size_t)i * 3 + 2]);
            } else {
              kf.cov.push_back(0.0f); kf.cov.push_back(0.0f); kf.cov.push_back(0.0f);
            }
            const float *dptr = job.raw_desc.data() + (size_t)i * DESC_DIM;
            kf.desc.insert(kf.desc.end(), dptr, dptr + DESC_DIM);

            const uint8_t raw_in_r = (roi_kf.active && roi_kf.contains(ux, uy)) ? 1u : 0u;
            kf.in_roi.push_back(raw_in_r);
            kf.has_3d.push_back(0u);
            kf.p3d_cam.push_back(Eigen::Vector3f(0.0f, 0.0f, 0.0f));
            kf.p3d_cov_cam.push_back({0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
            kf.n_kp++;
          }
          kf.cam0_fx_sc = static_cast<float>(job.cam0_fx_sc);
          kf.cam0_fy_sc = static_cast<float>(job.cam0_fy_sc);
          kf.cam0_dcx = static_cast<float>(job.cam0_dcx);
          kf.cam0_dcy = static_cast<float>(job.cam0_dcy);

          // Capture full-res 960x720 UW luma (zero-copy shared_ptr into Global BA for full-image
          // GPU coarse-to-fine ZNCC track completion) AND extract compact 15x15 patches as live
          // ZNCC / RAM-eviction fallback.
          if (kf.n_kp > 0 && !job.gray0_hi.empty() && job.gray0_hi.type() == CV_8UC1 &&
              st->cfg.width > 0 && st->cfg.height > 0 &&
              job.gray0_hi.cols * st->cfg.height == job.gray0_hi.rows * st->cfg.width) {
            const float pscale =
                static_cast<float>(job.gray0_hi.cols) / static_cast<float>(st->cfg.width);
            if (pscale >= 0.5f && std::isfinite(pscale)) {
              auto uw_vec = copyGrayMatToSharedVec(job.gray0_hi);
              if (uw_vec && !uw_vec->empty()) {
                kf.uw_luma = std::move(uw_vec);
                kf.uw_luma_w = job.gray0_hi.cols;
                kf.uw_luma_h = job.gray0_hi.rows;
                kf.uw_luma_scale = pscale;
              }
              constexpr size_t kPA = static_cast<size_t>(supervins::OfflineGlobalRacoBa::kPatchArea);
              kf.patch_scale = pscale;
              kf.patches.assign(static_cast<size_t>(kf.n_kp) * kPA, 0u);
              kf.patch_valid.assign(static_cast<size_t>(kf.n_kp), 0u);
              for (int k = 0; k < kf.n_kp; ++k) {
                uint8_t *dst = kf.patches.data() + static_cast<size_t>(k) * kPA;
                if (extractPatch15x15(job.gray0_hi,
                                      kf.kp[static_cast<size_t>(k) * 2],
                                      kf.kp[static_cast<size_t>(k) * 2 + 1],
                                      pscale, dst)) {
                  kf.patch_valid[static_cast<size_t>(k)] = 1u;
                }
              }
            }
          }

          // Capture full-res 1920x1440 Wide luma (whenever gray1_full is present & async_ok, NOT
          // restricted to KFs with live stereo depth!) + exact async stereo rig `(wide_R_10, wide_t_10)`,
          // alongside sparse 21x21 patches for live Dual-Camera loop refinement & RAM-eviction fallback.
          if (kf.n_kp > 0 && st->stereo_active && st->cfg.has_cam1_intrinsics &&
              !job.gray1_full.empty() && job.gray1_full.type() == CV_8UC1 &&
              st->cfg.width > 0 && st->cfg.height > 0 &&
              job.gray1_full.cols * st->cfg.height == job.gray1_full.rows * st->cfg.width) {
            const float wscale =
                static_cast<float>(job.gray1_full.cols) / static_cast<float>(st->cfg.width);
            const Eigen::Matrix3d R_IC1_cur = st->est->ric[1];
            const Eigen::Vector3d t_IC1_cur = st->est->tic[1];
            const Eigen::Vector3d v_IinW_cur = st->est->Vs[idx];
            const double dt10 = job.cam1_eff_dt_sec;
            const double omega_norm = job.have_omega_imu ? job.omega_imu.norm() : 0.0;
            const Eigen::Vector3d dp_I =
                (R_WI_cur.allFinite() && v_IinW_cur.allFinite() && std::isfinite(dt10))
                    ? Eigen::Vector3d(R_WI_cur.transpose() * (v_IinW_cur * dt10))
                    : Eigen::Vector3d::Zero();
            const bool async_ok =
                std::isfinite(wscale) && wscale >= 1.5f &&
                std::isfinite(dt10) && std::fabs(dt10) <= 0.025 &&
                std::isfinite(omega_norm) && omega_norm < 1.5 &&
                dp_I.allFinite() && dp_I.norm() <= 0.006 &&
                R_IC1_cur.allFinite() && t_IC1_cur.allFinite() &&
                R_IC_cur.allFinite() && t_IC_cur.allFinite();
            if (async_ok) {
              const Eigen::Matrix3d dR = (job.have_omega_imu && std::fabs(dt10) > 1e-6)
                                             ? expSO3(job.omega_imu * dt10)
                                             : Eigen::Matrix3d::Identity();
              const Eigen::Matrix3d wide_R_10 = R_IC1_cur.transpose() * dR.transpose() * R_IC_cur;
              const Eigen::Vector3d wide_t_10 =
                  R_IC1_cur.transpose() * (dR.transpose() * (t_IC_cur - dp_I) - t_IC1_cur);
              if (wide_R_10.allFinite() && wide_t_10.allFinite()) {
                auto wide_vec = copyGrayMatToSharedVec(job.gray1_full);
                if (wide_vec && !wide_vec->empty()) {
                  kf.wide_luma = std::move(wide_vec);
                  kf.wide_luma_w = job.gray1_full.cols;
                  kf.wide_luma_h = job.gray1_full.rows;
                  kf.wide_luma_scale = wscale;
                }
                int n_wide_saved = 0;
                if (!st->loop_closer->skipLiveWidePatches()) {
                  const supervins::CameraModel cam1_frame = makeCam1Model(
                      st->cfg, job.st_cam1_fx_sc, job.st_cam1_fy_sc, job.st_cam1_dcx, job.st_cam1_dcy);
                  constexpr size_t kWA = static_cast<size_t>(supervins::OfflineGlobalRacoBa::kWidePatchArea);
                  kf.wide_patch_idx.assign(static_cast<size_t>(kf.n_kp), static_cast<int16_t>(-1));
                  kf.wide_seed_uv.reserve(static_cast<size_t>(kf.n_3d) * 2);
                  kf.wide_patches.reserve(static_cast<size_t>(kf.n_3d) * kWA);
                  uint8_t wp_buf[supervins::OfflineGlobalRacoBa::kWidePatchArea];
                  for (int k = 0; k < kf.n_kp; ++k) {
                    bool have_seed = false;
                    cv::Point2f uv1_seed(0.0f, 0.0f);
                    if (k < static_cast<int>(kf_tracked_fids.size()) && !job.st_cam1_raw_uv.empty()) {
                      auto it_uv = job.st_cam1_raw_uv.find(kf_tracked_fids[static_cast<size_t>(k)]);
                      if (it_uv != job.st_cam1_raw_uv.end() &&
                          std::isfinite(it_uv->second.x) && std::isfinite(it_uv->second.y)) {
                        uv1_seed = it_uv->second;
                        have_seed = true;
                      }
                    }
                    if (!have_seed && k < static_cast<int>(kf.has_3d.size()) && kf.has_3d[k] != 0 &&
                        k < static_cast<int>(kf.p3d_cam.size()) && kf.p3d_cam[k].allFinite()) {
                      const Eigen::Vector3d p_c1 = wide_R_10 * kf.p3d_cam[k].cast<double>() + wide_t_10;
                      if (p_c1.allFinite() && p_c1.z() >= 0.08 && p_c1.z() <= 3.5 &&
                          cam1_frame.project(p_c1, uv1_seed)) {
                        have_seed = true;
                      }
                    }
                    if (!have_seed) continue;
                    if (extractPatch21x21(job.gray1_full, uv1_seed.x, uv1_seed.y, wscale, wp_buf)) {
                      kf.wide_patch_idx[static_cast<size_t>(k)] = static_cast<int16_t>(n_wide_saved++);
                      kf.wide_seed_uv.push_back(uv1_seed.x);
                      kf.wide_seed_uv.push_back(uv1_seed.y);
                      kf.wide_patches.insert(kf.wide_patches.end(), wp_buf, wp_buf + kWA);
                    }
                  }
                }
                const bool have_full_wide = (kf.wide_luma && !kf.wide_luma->empty());
                if (n_wide_saved > 0 || have_full_wide) {
                  kf.has_wide = true;
                  kf.wide_R_10 = wide_R_10;
                  kf.wide_t_10 = wide_t_10;
                  kf.wide_fx_sc = static_cast<float>(job.st_cam1_fx_sc);
                  kf.wide_fy_sc = static_cast<float>(job.st_cam1_fy_sc);
                  kf.wide_dcx = static_cast<float>(job.st_cam1_dcx);
                  kf.wide_dcy = static_cast<float>(job.st_cam1_dcy);
                  kf.wide_patch_scale = wscale;
                }
                if (n_wide_saved == 0) {
                  std::vector<int16_t>().swap(kf.wide_patch_idx);
                  std::vector<float>().swap(kf.wide_seed_uv);
                  std::vector<uint8_t>().swap(kf.wide_patches);
                }
              }
            }
          }

          // Couple calibrated millimeter laser depths onto every keyframe 3D point (< 0.05 ms via
          // Estimator's sorted LaserScanFrame index) so Global BA pins metric scale to the laser!
          if (kf.n_kp > 0 && st->est) {
            std::vector<Eigen::Vector3d> kf_pts_w(
                static_cast<size_t>(kf.n_kp),
                Eigen::Vector3d(std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
            for (int k = 0; k < kf.n_kp; ++k) {
              if (k < static_cast<int>(kf.has_3d.size()) && kf.has_3d[k] != 0 &&
                  k < static_cast<int>(kf.p3d_cam.size()) && kf.p3d_cam[k].allFinite() &&
                  kf.p3d_cam[k].z() >= 0.06f && kf.p3d_cam[k].z() <= 2.50f) {
                kf_pts_w[static_cast<size_t>(k)] =
                    R_WC_cur * kf.p3d_cam[k].cast<double>() + p_CinW_cur;
              }
            }
            st->est->queryWindowLaserDepthsForWorldPts(R_WC_cur, p_CinW_cur, kf_pts_w, kf.laser_z_m);
          }

          st->loop_closer->submitKeyframe(std::move(kf));
          submitted_kf = true;
        }
        const bool next_near = (!submitted_kf && st->stereo_active) &&
                               st->loop_closer->isNearSnapshot(p_CinW_cur, R_WC_cur, job.ts);
        st->near_kf_snapshot_hint.store(next_near, std::memory_order_relaxed);
      } else {
        const bool pre_init_near =
            st->stereo_active && st->loop_closer && st->loop_closer->isEnabled() &&
            st->est && st->est->frame_count >= WINDOW_SIZE - 2;
        st->near_kf_snapshot_hint.store(pre_init_near, std::memory_order_relaxed);
      }

      if (st->processed_frames % 60 == 0) {
        char st_detail[240];
        const bool log_c0_corr = (std::fabs(job.cam0_fx_sc - 1.0) > 1e-4 ||
                                  std::fabs(job.cam0_dcx) > 0.05 || std::fabs(job.cam0_dcy) > 0.05);
        if (job.st_omega_skip) {
          std::snprintf(st_detail, sizeof(st_detail), "(omegaSkip)");
        } else if (st->stereo_active) {
          if (job.st_has_epi_med) {
            std::snprintf(st_detail, sizeof(st_detail),
                          "(fov=%d vel=%d cov=%d fb=%d epi=%d/%.1f dep=%d epiMed=%+.1fpx fx=%.3f dc=%+.1f,%+.1f%s)",
                          job.st_fov, job.st_vel, job.st_cov, job.st_fb, job.st_epi, job.st_epi_gate, job.st_dep,
                          job.st_epi_med,
                          log_c0_corr ? job.cam0_fx_sc : job.st_cam1_fx_sc,
                          log_c0_corr ? job.cam0_dcx : job.st_cam1_dcx,
                          log_c0_corr ? job.cam0_dcy : job.st_cam1_dcy,
                          log_c0_corr ? " c0K(D)" : "");
          } else if (job.st_has_raw_d) {
            std::snprintf(st_detail, sizeof(st_detail),
                          "(fov=%d vel=%d cov=%d fb=%d epi=%d/%.1f dep=%d rawD=%+.1f,%+.1fpx fx=%.3f dc=%+.1f,%+.1f%s)",
                          job.st_fov, job.st_vel, job.st_cov, job.st_fb, job.st_epi, job.st_epi_gate, job.st_dep,
                          job.st_raw_dx_med, job.st_raw_dy_med,
                          log_c0_corr ? job.cam0_fx_sc : job.st_cam1_fx_sc,
                          log_c0_corr ? job.cam0_dcx : job.st_cam1_dcx,
                          log_c0_corr ? job.cam0_dcy : job.st_cam1_dcy,
                          log_c0_corr ? " c0K(D)" : "");
          } else {
            std::snprintf(st_detail, sizeof(st_detail),
                          "(fov=%d vel=%d cov=%d fb=%d epi=%d/%.1f dep=%d fx=%.3f dc=%+.1f,%+.1f%s)",
                          job.st_fov, job.st_vel, job.st_cov, job.st_fb, job.st_epi, job.st_epi_gate, job.st_dep,
                          log_c0_corr ? job.cam0_fx_sc : job.st_cam1_fx_sc,
                          log_c0_corr ? job.cam0_dcx : job.st_cam1_dcx,
                          log_c0_corr ? job.cam0_dcy : job.st_cam1_dcy,
                          log_c0_corr ? " c0K(D)" : "");
          }
        } else if (log_c0_corr) {
          std::snprintf(st_detail, sizeof(st_detail), "(c0K(D) fx=%.3f dc=%+.1f,%+.1f)",
                        job.cam0_fx_sc, job.cam0_dcx, job.cam0_dcy);
        } else {
          st_detail[0] = '\0';
        }
        int wide_kfs = 0, total_kfs = 0;
        float last_wsc = 0.0f;
        if (st->loop_closer) st->loop_closer->getWideStats(wide_kfs, total_kfs, last_wsc);
        __android_log_print(
            ANDROID_LOG_INFO, VTAG,
            "SuperVINS frame=%u init=%d fc=%d tracks=%d/%d stereoObs=%d%s laserF=%d wideKf=%d/%d(%.1fx) zupt=%d "
            "track=%.1fms st=%.1fms opt=%.1fms(ceres=%.1f+marg=%.1f) td=%.4fs p=(%.3f,%.3f,%.3f) |v|=%.3f",
            st->processed_frames, is_init ? 1 : 0, st->est->frame_count,
            job.tracked_cnt, job.total_cnt,
            job.stereo_obs, st_detail,
            st->est->last_laser_factors_,
            wide_kfs, total_kfs, last_wsc,
            st->est->last_zupt_count_,
            st->avg_track_ms, st->avg_stereo_ms, st->avg_opt_ms,
            st->avg_ceres_ms, st->avg_marg_ms,
            st->est->td, st->est->Ps[idx].x(), st->est->Ps[idx].y(), st->est->Ps[idx].z(),
            st->est->Vs[idx].norm());
        if (st->ceres_win.n > 0) {
          const auto &w = st->ceres_win;
          const auto &cd = st->est->last_ceres_diag_;
          const double inv_n = 1.0 / static_cast<double>(w.n);
          const char *term_str = (cd.term_type == static_cast<int>(ceres::CONVERGENCE)) ? "CONV"
              : (cd.term_type == static_cast<int>(ceres::NO_CONVERGENCE)) ? "NO_CONV"
              : (cd.term_type == static_cast<int>(ceres::USER_SUCCESS)) ? "USR_OK" : "FAIL";
          __android_log_print(
              ANDROID_LOG_INFO, VTAG,
              "CeresDiag frame=%u avg%d[opt=%.1f = imu=%.2f + preOpt=%.2f + build=%.2f + "
              "ceres=%.1f(pre=%.2f res=%.2f jac=%.2f lin=%.2f trOth=%.2f post=%.2f) + "
              "marg=%.2f + dtor=%.2f + postOpt=%.2f] "
              "cnt[feat=%.0f mono=%.0f st2=%.0f st1=%.0f rBlk=%.0f res=%.0f pEff=%.0f E/F=%d/%d margN=%d thr=%d] "
              "iter[ok=%.1f fail=%.1f linS=%.1f jacE=%.1f resE=%.1f noConv=%d/%d mOld=%d/%d schur=%s->%s term=%s]",
              st->processed_frames, w.n,
              w.opt_ms * inv_n, w.imu_ms * inv_n, w.pre_opt_ms * inv_n, w.build_ms * inv_n,
              w.ceres_ms * inv_n, w.pre_ms * inv_n, w.res_ms * inv_n, w.jac_ms * inv_n,
              w.lin_ms * inv_n, w.tr_other_ms * inv_n, w.post_ms * inv_n,
              w.marg_ms * inv_n, w.dtor_ms * inv_n, w.post_opt_ms * inv_n,
              w.feat_cnt * inv_n, w.mono_cnt * inv_n, w.st2_cnt * inv_n, w.st1_cnt * inv_n,
              w.rblk * inv_n, w.res_dim * inv_n, w.peff * inv_n,
              cd.e_blk, cd.f_blk, cd.marg_n, cd.threads_used,
              w.ok_steps * inv_n, w.fail_steps * inv_n, w.lin_solves * inv_n,
              w.jac_evals * inv_n, w.res_evals * inv_n,
              w.no_conv_cnt, w.n, w.marg_old_cnt, w.n,
              cd.schur_given[0] ? cd.schur_given : "-",
              cd.schur_used[0] ? cd.schur_used : "-",
              term_str);
          st->ceres_win = VioState::CeresDiagWin{};
        }
      }
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_ERROR, VTAG, "backendWorker exception: %s", e.what());
    }
  }
}

}  // namespace vio_internal
