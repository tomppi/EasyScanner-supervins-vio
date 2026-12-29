#include "vio_state.h"
#include "flight_log.h"

namespace vio_internal {

void stereoWorkerLoop(VioState *st) {
  // Pin vio-stereo to BIG_VIO (e.g. Fold5 cpu5..6) rather than PRIME {cpu7} so it NEVER fights
  // vio-vis (nice -8 on cpu7) during RaCo prep/post, XFeatDesc, or LighterGlue RoPE prep.
  // Fused single-submit Vulkan 1.1 mono+stereo pyramids + 3-thread row-striped zero-alloc NEON
  // Scharr finish all three 1920x1440 pyramids in ~4-6 ms inside RaCo's HTP window.
  bool pinned_gpu_laser = supervins::isGpuLaserOffloadActive();
  supervins::pinCurrentThreadToCluster(supervins::vioBigCluster(), "vio-stereo", -5);
  cv::Mat g0_bilat_buf, g1_bilat_buf;
  for (;;) {
    cv::Mat g0, g1;
    bool eager_cam0 = false;
    {
      std::unique_lock<std::mutex> lk(st->stereo_mtx);
      st->stereo_cv.wait(lk, [&] {
        return st->stereo_req_pending || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (!st->stereo_req_pending) {
        if (st->shutting_down.load(std::memory_order_relaxed)) break;
        continue;
      }
      g0 = st->stereo_in0;
      g1 = st->stereo_in1;
      eager_cam0 = st->stereo_eager_mono;
    }

    const bool cur_gpu_laser = supervins::isGpuLaserOffloadActive();
    if (cur_gpu_laser != pinned_gpu_laser) {
      pinned_gpu_laser = cur_gpu_laser;
    }
    supervins::ensureCurrentThreadPinnedPeriodic(supervins::vioBigCluster(), "vio-stereo", -5);

    const float cam0_bilat_sr = bilateralSigmaRForIso(st->cam0_iso.load(std::memory_order_relaxed));
    const float cam1_bilat_sr = bilateralSigmaRForIso(st->cam1_iso.load(std::memory_order_relaxed));

    const bool canceled = st->stereo_cancel.load(std::memory_order_acquire);
    const bool use_rect_cam0 = st->stereo_active && st->stereo_rect_ready;
    // When stereo rectification is active, temporal cam0 tracking runs directly on `stereo0` (`pyr0`),
    // completely eliminating the redundant 3rd `mono` 1920x1440 pyramid (only 2 pyramids built: stereo0 + stereo1).
    const bool want_mono = !canceled && !g0.empty() && !use_rect_cam0 && supervins::wantsCam0SeedPyr();
    const bool want_stereo = !canceled && !g0.empty() && use_rect_cam0;
    const bool have_cam1 = want_stereo && !g1.empty();
    const int c0Win = (g0.cols > CAM_W) ? 21 : 15;
    const int lk_levels = std::clamp(st->stereo_lk_levels.load(std::memory_order_relaxed), 1, 4);
    int built_lk_levels = lk_levels;

    supervins::VioPyr c0pyr;
    supervins::VioPyr pyr0, pyr1;
    bool mono_published = false;
    auto publishMono = [&](supervins::VioPyr &ready_mono) {
      if (mono_published) return;
      mono_published = true;
      {
        std::lock_guard<std::mutex> lk(st->stereo_mtx);
        st->cam0_pyr = std::move(ready_mono);
        st->cam0_pyr_done = true;
      }
      st->stereo_cv.notify_all();
    };

    float photo_gain = 1.0f;
    float photo_offset = 0.0f;
    bool apply_photo = false;
    if (have_cam1 && st->stereo_photo_samples.size() >= 64) {
      double sum0 = 0.0, sum1 = 0.0, sq0 = 0.0, sq1 = 0.0;
      int cnt = 0;
      const int w0 = g0.cols, h0 = g0.rows, w1 = g1.cols, h1 = g1.rows;
      for (const auto &sp : st->stereo_photo_samples) {
        const int x0 = std::clamp(static_cast<int>(sp.nx0 * static_cast<float>(w0)), 0, w0 - 1);
        const int y0 = std::clamp(static_cast<int>(sp.ny0 * static_cast<float>(h0)), 0, h0 - 1);
        const int x1 = std::clamp(static_cast<int>(sp.nx1 * static_cast<float>(w1)), 0, w1 - 1);
        const int y1 = std::clamp(static_cast<int>(sp.ny1 * static_cast<float>(h1)), 0, h1 - 1);
        const uint8_t v0 = g0.ptr<uint8_t>(y0)[x0];
        const uint8_t v1 = g1.ptr<uint8_t>(y1)[x1];
        if (v0 < 8 || v0 > 247 || v1 < 8 || v1 > 247) continue;
        sum0 += static_cast<double>(v0);
        sum1 += static_cast<double>(v1);
        sq0 += static_cast<double>(v0) * static_cast<double>(v0);
        sq1 += static_cast<double>(v1) * static_cast<double>(v1);
        ++cnt;
      }
      if (cnt >= 64) {
        const double m0 = sum0 / cnt;
        const double m1 = sum1 / cnt;
        const double s0 = std::sqrt(std::max(25.0, sq0 / cnt - m0 * m0));
        const double s1 = std::sqrt(std::max(25.0, sq1 / cnt - m1 * m1));
        const double gain = std::clamp(s0 / s1, 0.2, 5.0);
        photo_gain = static_cast<float>(gain);
        photo_offset = static_cast<float>(m0 - m1 * gain);
        apply_photo = true;
      }
    }

    bool gpu_ok = false;
    // Adreno 740 @ 730 MHz handles Vulkan stereo pyramids (~2.5 ms) + full-GPU laser (~1.0-1.8 ms)
    // easily inside a 16.6 ms 60 Hz frame, avoiding the ~110-157 ms CPU `cv::remap` + bilateral fallback.
    if ((want_mono || want_stereo) && !st->stereo_cancel.load(std::memory_order_acquire)) {
      supervins::VkComputeHub::StereoRectConfig vk_cfg;
      if (want_stereo) {
        vk_cfg.dst_w = st->pyr_w;
        vk_cfg.dst_h = st->pyr_h;
        vk_cfg.rect_fx = static_cast<float>(st->rect_fx);
        vk_cfg.rect_fy = static_cast<float>(st->rect_fy);
        vk_cfg.rect_cx = static_cast<float>(st->rect_cx);
        vk_cfg.rect_cy = static_cast<float>(st->rect_cy);
        vk_cfg.max_level = lk_levels;
        vk_cfg.lk_win_size = st->stereo_lk_win;

        const double sx0 = static_cast<double>(g0.cols) / static_cast<double>(CAM_W);
        const double sy0 = static_cast<double>(g0.rows) / static_cast<double>(CAM_H);
        vk_cfg.cam0.fx_src = static_cast<float>(st->cfg.fx * sx0);
        vk_cfg.cam0.fy_src = static_cast<float>(st->cfg.fy * sy0);
        vk_cfg.cam0.cx_src = static_cast<float>((st->cfg.cx + 0.5) * sx0 - 0.5);
        vk_cfg.cam0.cy_src = static_cast<float>((st->cfg.cy + 0.5) * sy0 - 0.5);
        vk_cfg.cam0.k1 = static_cast<float>(st->cfg.k1);
        vk_cfg.cam0.k2 = static_cast<float>(st->cfg.k2);
        vk_cfg.cam0.p1 = static_cast<float>(st->cfg.p1);
        vk_cfg.cam0.p2 = static_cast<float>(st->cfg.p2);
        const Eigen::Matrix3d R_c0_r0 = st->R_r0_c0.transpose();
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            vk_cfg.cam0.R_c_from_r[r * 3 + c] = static_cast<float>(R_c0_r0(r, c));
          }
        }
        vk_cfg.cam0.apply_photo = false;
        vk_cfg.cam0.bilat_sigma_r = cam0_bilat_sr;

        if (have_cam1) {
          const double sx1 = static_cast<double>(g1.cols) / static_cast<double>(CAM_W);
          const double sy1 = static_cast<double>(g1.rows) / static_cast<double>(CAM_H);
          vk_cfg.cam1.fx_src = static_cast<float>(st->cfg.cam1_fx * sx1);
          vk_cfg.cam1.fy_src = static_cast<float>(st->cfg.cam1_fy * sy1);
          vk_cfg.cam1.cx_src = static_cast<float>((st->cfg.cam1_cx + 0.5) * sx1 - 0.5);
          vk_cfg.cam1.cy_src = static_cast<float>((st->cfg.cam1_cy + 0.5) * sy1 - 0.5);
          vk_cfg.cam1.k1 = static_cast<float>(st->cfg.cam1_k1);
          vk_cfg.cam1.k2 = static_cast<float>(st->cfg.cam1_k2);
          vk_cfg.cam1.p1 = static_cast<float>(st->cfg.cam1_p1);
          vk_cfg.cam1.p2 = static_cast<float>(st->cfg.cam1_p2);
          const Eigen::Matrix3d R_c1_r1 = st->R_r1_c1.transpose();
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
              vk_cfg.cam1.R_c_from_r[r * 3 + c] = static_cast<float>(R_c1_r1(r, c));
            }
          }
          vk_cfg.cam1.photo_gain = photo_gain;
          vk_cfg.cam1.photo_offset = photo_offset;
          vk_cfg.cam1.apply_photo = apply_photo;
          vk_cfg.cam1.bilat_sigma_r = cam1_bilat_sr;
        }
      }

      auto &vk_hub = supervins::VkComputeHub::instance();
      if (vk_hub.isPyrLkAvailable()) {
        auto publishMonoGpu = [&](supervins::VkComputeHub::GpuPyrPtr ready_gpu) {
          supervins::VioPyr mp;
          mp.gpu = std::move(ready_gpu);
          publishMono(mp);
        };
        gpu_ok = vk_hub.buildVioPyramidsGpu(
            g0, g1,
            want_mono, /*mono_max_level=*/3, cam0_bilat_sr,
            want_stereo, vk_cfg,
            c0pyr.gpu, publishMonoGpu, pyr0.gpu, pyr1.gpu,
            eager_cam0, &st->stereo_cancel);
      } else {
        auto publishMonoCpu = [&](std::vector<cv::Mat> &ready_cpu) {
          supervins::VioPyr mp;
          mp.cpu = std::move(ready_cpu);
          publishMono(mp);
        };
        gpu_ok = vk_hub.buildVioPyramids(
            g0, g1,
            want_mono, /*mono_max_level=*/3, c0Win, cam0_bilat_sr,
            want_stereo, vk_cfg,
            c0pyr.cpu, publishMonoCpu, pyr0.cpu, pyr1.cpu,
            eager_cam0, &st->stereo_cancel);
      }
      if (gpu_ok && want_stereo) {
        st->stereo_gpu_frames.fetch_add(1, std::memory_order_relaxed);
      }
    }

    if (!gpu_ok && !st->stereo_cancel.load(std::memory_order_acquire)) {
      __android_log_print(
          ANDROID_LOG_ERROR, VTAG,
          "VkComputeHub::buildVioPyramids FAILED (mono=%d stereo=%d %dx%d) — CPU fallback disabled!",
          want_mono ? 1 : 0, want_stereo ? 1 : 0, g0.cols, g0.rows);
      supervins::flightLogRateLimited(
          "vio_pyr_build", supervins::FlightLevel::FAIL, "VIO_PYR", 5000,
          "buildVioPyramids FAILED (mono=%d stereo=%d %dx%d)",
          want_mono ? 1 : 0, want_stereo ? 1 : 0, g0.cols, g0.rows);
      pyr0.clear();
      pyr1.clear();
    } else if (gpu_ok) {
      supervins::flightLogRecovered("vio_pyr_build", "VIO_PYR", "GPU pyramid build healthy (%dx%d)", g0.cols, g0.rows);
    }
    publishMono(c0pyr);

    {
      std::lock_guard<std::mutex> lk(st->stereo_mtx);
      st->stereo_pyr0 = std::move(pyr0);
      st->stereo_pyr1 = std::move(pyr1);
      st->stereo_pyr_levels = built_lk_levels;
      st->stereo_in0.release();
      st->stereo_in1.release();
      st->stereo_req_pending = false;
      st->stereo_req_done = true;
    }
    st->stereo_cv.notify_all();
  }
}

void executeStereoMatchStage(VioState *st, StereoMatchJob &sjob) {
  BackendJob &job = sjob.base_job;
  auto &packet = job.packet;
  const double ts = job.ts;
  const bool haveGray1 = sjob.have_gray1;
  const bool run_stereo = sjob.run_stereo;
  const bool is_init_now = sjob.is_init_now;
  const bool near_kf_snapshot = sjob.near_kf_snapshot || !job.gray1_full.empty();
  const bool have_gyr = sjob.have_gyr;
  const bool have_vel_cam0 = sjob.have_vel_cam0;
  const bool has_cam0_focus_corr = sjob.has_cam0_focus_corr;
  const double cam0_ro = job.cam0_readout_sec;
  const double cam1_ro = sjob.cam1_ro;
  const double cam1DtSec = sjob.cam1_dt_sec;
  const double med_depth_m = sjob.med_depth_m;
  const Eigen::Matrix3d &R_WI_now = sjob.R_WI_now;
  const Eigen::Matrix3d &R_IC1_now = sjob.R_IC1_now;
  const Eigen::Vector3d &t_IC_now = sjob.t_IC_now;
  const Eigen::Vector3d &t_IC1_now = sjob.t_IC1_now;
  const Eigen::Vector3d &v_IinW_now = sjob.v_IinW_now;
  const Eigen::Vector3d &omega_imu = job.omega_imu;
  const Eigen::Vector3d &omega_cam0 = sjob.omega_cam0;
  const Eigen::Vector3d &vel_cam0 = sjob.vel_cam0;
  const auto &predicted_pts = sjob.predicted_pts;
  const auto &new_born_ids = sjob.new_born_ids;
  const double stCam1FxSc = job.st_cam1_fx_sc;
  const double stCam1FySc = job.st_cam1_fy_sc;
  const double stCam1Dcx = job.st_cam1_dcx;
  const double stCam1Dcy = job.st_cam1_dcy;

  if (st->pending_st_cam1_reset.exchange(false, std::memory_order_acq_rel)) {
    st->prev_cam1_un.clear();
    st->prev_cam1_ts = -1.0;
    st->last_stereo_obs = 0;
  }

  const auto t_st0 = std::chrono::steady_clock::now();
  int stereoObs = 0;
  int stFov = 0, stVel = 0, stCov = 0, stFb = 0, stEpi = 0, stDep = 0;
  const double pyr_vs_960 = st->pyr_scale / 1.5;
  const double max_epi_px =
      std::clamp(static_cast<double>(st->stereo_epi_px.load(std::memory_order_relaxed)), 1.0, 8.0) * pyr_vs_960;
  const double b0_margin = std::max(8.0, 12.0 * pyr_vs_960);
  const double b1_margin = std::max(4.0, 6.0 * pyr_vs_960);
  const double min_disp_px = 3.0 * pyr_vs_960;
  const float max_fb_px = static_cast<float>(std::clamp(0.85 * std::sqrt(pyr_vs_960), 0.65, 1.35));
  const cv::Size stereo_lk_win_sz(st->stereo_lk_win, st->stereo_lk_win);
  double stEpiMed = 0.0;
  bool stHasEpiMed = false;
  double stRawDxMed = 0.0;
  double stRawDyMed = 0.0;
  bool stHasRawD = false;
  std::unordered_map<int, Eigen::Vector2d> next_cam1_un;
  std::unordered_map<int, cv::Point2f> st_cam1_raw_uv;

  if (st->stereo_active && st->stereo_rect_ready && haveGray1) {
    if (run_stereo) {
      supervins::VioPyr &pyr0 = sjob.pyr0;
      supervins::VioPyr &pyr1 = sjob.pyr1;
      const int pyr_levels = sjob.pyr_levels;

      const Eigen::Vector3d omega_cam1 = R_IC1_now.transpose() * omega_imu;
      const Eigen::Vector3d omega_r1 = st->R_r1_c1 * omega_cam1;
      const double raw_cam1_dt = (std::isfinite(cam1DtSec) ? cam1DtSec : 0.0) + st->inter_cam_dt_sec;
      const double eff_inter_cam_dt = std::clamp(raw_cam1_dt, -0.05, 0.05);
      const Eigen::Matrix3d R_c1_r1 = st->R_r1_c1.transpose();
      const Eigen::Vector3d e_r0_disp = st->rect_horizontal
          ? Eigen::Vector3d(1.0, 0.0, 0.0)
          : Eigen::Vector3d(0.0, 1.0, 0.0);
      const Eigen::Vector3d d_c0_disp = st->R_r0_c0.transpose() * e_r0_disp;
      // Exact thread-safe 2D SO(2) in-plane rotation from cam0 -> cam1 using rectified stereo pair (R_r1_r0 = I).
      const Eigen::Matrix3d R_c1_c0_rect = R_c1_r1 * st->R_r0_c0;
      Eigen::Matrix2d R_c1_c0_2d = Eigen::Matrix2d::Identity();
      {
        const double rc = R_c1_c0_rect(0, 0) + R_c1_c0_rect(1, 1);
        const double rs = R_c1_c0_rect(1, 0) - R_c1_c0_rect(0, 1);
        const double rn = std::hypot(rc, rs);
        if (rn > 1e-6 && std::isfinite(rn)) {
          R_c1_c0_2d(0, 0) = rc / rn;  R_c1_c0_2d(0, 1) = -rs / rn;
          R_c1_c0_2d(1, 0) = rs / rn;  R_c1_c0_2d(1, 1) = rc / rn;
        }
      }

      Eigen::Vector3d v_c1_local = Eigen::Vector3d::Zero();
      Eigen::Vector3d v_r1_local = Eigen::Vector3d::Zero();
      bool have_vel_c1 = false;
      const double phys_B = (t_IC_now - t_IC1_now).norm();
      if (is_init_now && R_WI_now.allFinite() && v_IinW_now.allFinite()) {
        const Eigen::Vector3d v_c1_W = v_IinW_now + R_WI_now * omega_imu.cross(t_IC1_now);
        v_c1_local = R_IC1_now.transpose() * (R_WI_now.transpose() * v_c1_W);
        v_r1_local = st->R_r1_c1 * v_c1_local;
        if (v_c1_local.allFinite() && v_r1_local.allFinite()) {
          have_vel_c1 = true;
        } else {
          v_c1_local.setZero();
          v_r1_local.setZero();
        }
      }

      std::vector<int> cand_ids;
      std::vector<uint8_t> cand_seeded3d;
      std::vector<double> cand_dt_row0;
      std::vector<double> cand_x0_r_true;
      std::vector<double> cand_y0_r_true;
      std::vector<double> cand_u0_true;
      std::vector<double> cand_v0_true;
      std::vector<uint8_t> cand_has_cov;
      std::vector<Eigen::Vector3d> cand_cov0;
      std::vector<Eigen::Vector2d> cand_disp_dir;
      std::vector<cv::Point2f> pts_r0;
      std::vector<cv::Point2f> pts_r1;
      cand_ids.reserve(packet.size());
      cand_seeded3d.reserve(packet.size());
      cand_dt_row0.reserve(packet.size());
      cand_x0_r_true.reserve(packet.size());
      cand_y0_r_true.reserve(packet.size());
      cand_u0_true.reserve(packet.size());
      cand_v0_true.reserve(packet.size());
      cand_has_cov.reserve(packet.size());
      cand_cov0.reserve(packet.size());
      cand_disp_dir.reserve(packet.size());
      pts_r0.reserve(packet.size());
      pts_r1.reserve(packet.size());

      const supervins::CameraModel cam0_static = makeCam0Model(st->cfg);

      double med_rect_depth_m = med_depth_m;
      if (!predicted_pts.empty()) {
        std::vector<double> zs;
        zs.reserve(predicted_pts.size());
        for (const auto &pkv : predicted_pts) {
          const Eigen::Vector3d pr = st->R_r0_c0 * pkv.second;
          if (pr.allFinite() && pr.z() >= 0.12 && pr.z() <= 2.50) {
            zs.push_back(pr.z());
          }
        }
        if (zs.size() >= 5) {
          std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
          med_rect_depth_m = std::clamp(zs[zs.size() / 2], 0.15, 2.20);
        }
      }
      const double Tx_seed = st->rect_p1_tx / st->rect_fx;
      const double Ty_seed = st->rect_p1_ty / st->rect_fy;

      const double fx_sc = stCam1FxSc;
      const double fy_sc = stCam1FySc;
      const double dcx = stCam1Dcx;
      const double dcy = stCam1Dcy;
      const bool has_cam1_focus_corr =
          st->cam1_fx0 > 10.0 && st->cam1_fy0 > 10.0 &&
          (std::fabs(fx_sc - 1.0) > 1e-5 || std::fabs(fy_sc - 1.0) > 1e-5 ||
           std::fabs(dcx) > 1e-3 || std::fabs(dcy) > 1e-3);
      const double inv_fx_sc = 1.0 / fx_sc;
      const double inv_fy_sc = 1.0 / fy_sc;
      const double dcx_norm = has_cam1_focus_corr ? (dcx / st->cam1_fx0) : 0.0;
      const double dcy_norm = has_cam1_focus_corr ? (dcy / st->cam1_fy0) : 0.0;

      const bool have_mask = !st->rect_overlap_mask.empty();
      for (const auto &kv : packet) {
        if (kv.second.empty()) continue;
        const auto &obs0 = kv.second[0].second;
        const Eigen::Vector3d ray0(obs0[0], obs0[1], 1.0);
        const Eigen::Vector3d p_r0 = st->R_r0_c0 * ray0;
        if (p_r0.z() <= 0.1) continue;
        const double inv_zr0 = 1.0 / p_r0.z();
        const double xr0 = p_r0.x() * inv_zr0;
        const double yr0 = p_r0.y() * inv_zr0;
        const double u0_true = st->rect_fx * xr0 + st->rect_cx;
        const double v0_true = st->rect_fy * yr0 + st->rect_cy;

        double u0_img = u0_true;
        double v0_img = v0_true;
        if (has_cam0_focus_corr) {
          const Eigen::Vector2d un0_s = cam0_static.undistort(obs0[3], obs0[4]);
          const Eigen::Vector3d p_r0_s = st->R_r0_c0 * Eigen::Vector3d(un0_s.x(), un0_s.y(), 1.0);
          if (!p_r0_s.allFinite() || p_r0_s.z() <= 0.1) continue;
          u0_img = st->rect_fx * (p_r0_s.x() / p_r0_s.z()) + st->rect_cx;
          v0_img = st->rect_fy * (p_r0_s.y() / p_r0_s.z()) + st->rect_cy;
        }
        if (!std::isfinite(u0_img) || !std::isfinite(v0_img) ||
            !std::isfinite(u0_true) || !std::isfinite(v0_true) ||
            u0_img < b0_margin || u0_img > static_cast<double>(st->pyr_w) - (b0_margin + 1.0) ||
            v0_img < b0_margin || v0_img > static_cast<double>(st->pyr_h) - (b0_margin + 1.0)) {
          continue;
        }

        const double v0_frac = std::clamp(obs0[4] / static_cast<double>(CAM_H), 0.0, 1.0);
        const double dt_row0 = (v0_frac - 0.5) * cam0_ro;

        double z_seed = med_rect_depth_m;
        bool has_3d_depth_seed = false;
        auto it_p = predicted_pts.find(kv.first);
        if (it_p != predicted_pts.end()) {
          const Eigen::Vector3d pr_pred = st->R_r0_c0 * it_p->second;
          if (pr_pred.allFinite() && pr_pred.z() >= 0.12 && pr_pred.z() <= 2.50) {
            z_seed = pr_pred.z();
            has_3d_depth_seed = true;
          }
        }
        const Eigen::Vector3d p_r0_3d(xr0 * z_seed, yr0 * z_seed, z_seed);
        const Eigen::Vector3d p_r1_rough = p_r0_3d + Eigen::Vector3d(Tx_seed, Ty_seed, 0.0);
        double dt10_seed = eff_inter_cam_dt - dt_row0;
        if (cam1_ro > 0.0 && st->cam1_fy0 > 10.0) {
          const Eigen::Vector3d pc1_seed = R_c1_r1 * p_r1_rough;
          if (pc1_seed.allFinite() && pc1_seed.z() > 0.08) {
            const double v1_seed_frac = std::clamp(
                (st->cam1_fy0 * (pc1_seed.y() / pc1_seed.z()) + st->cam1_cy0) / static_cast<double>(CAM_H),
                0.0, 1.0);
            dt10_seed += (v1_seed_frac - 0.5) * cam1_ro;
          }
        }
        dt10_seed = std::clamp(dt10_seed, -0.06, 0.06);
        const Eigen::Vector3d dp_r1_seed = v_r1_local * dt10_seed;
        if (have_vel_c1 && phys_B > 1e-4 && dp_r1_seed.norm() > 0.28 * phys_B) {
          if (!have_mask || st->rect_overlap_mask.at<uchar>((int)v0_img, (int)u0_img)) {
            stFov++;
            stVel++;
          }
          continue;
        }
        const Eigen::Vector3d p_r1_sync = p_r1_rough - dp_r1_seed;
        const Eigen::Vector3d p_guess = expSO3(-omega_r1 * dt10_seed) * p_r1_sync;
        double ug = u0_true, vg = v0_true;
        bool seed_projected_ok = false;
        if (p_guess.allFinite() && p_guess.z() > 0.08) {
          Eigen::Vector3d p_guess_img = p_guess;
          if (has_cam1_focus_corr) {
            const Eigen::Vector3d pc1_true = R_c1_r1 * p_guess;
            if (pc1_true.allFinite() && pc1_true.z() > 0.08) {
              const double inv_zc1 = 1.0 / pc1_true.z();
              const double x_ref = fx_sc * (pc1_true.x() * inv_zc1) + dcx_norm;
              const double y_ref = fy_sc * (pc1_true.y() * inv_zc1) + dcy_norm;
              const Eigen::Vector3d pr1_ref = st->R_r1_c1 * Eigen::Vector3d(x_ref, y_ref, 1.0);
              if (pr1_ref.allFinite() && pr1_ref.z() > 0.08) {
                p_guess_img = pr1_ref;
              }
            }
          }
          const double tu = st->rect_fx * (p_guess_img.x() / p_guess_img.z()) + st->rect_cx;
          const double tv = st->rect_fy * (p_guess_img.y() / p_guess_img.z()) + st->rect_cy;
          if (std::isfinite(tu) && std::isfinite(tv) &&
              tu >= b1_margin && tu <= static_cast<double>(st->pyr_w) - (b1_margin + 1.0) &&
              tv >= b1_margin && tv <= static_cast<double>(st->pyr_h) - (b1_margin + 1.0)) {
            ug = tu;
            vg = tv;
            seed_projected_ok = true;
          }
        }
        if (have_mask && !st->rect_overlap_mask.at<uchar>((int)vg, (int)ug)) {
          continue;
        }
        stFov++;

        // Disparity-axis RaCo 2x2 covariance aperture gate: project cam0's learned uncertainty ellipse
        // onto the local stereo epipolar/disparity unit vector `e` (tangent to the rectified baseline).
        // Rejects 1D edges parallel to the stereo baseline (aperture problem -> sliding bogus depth)
        // and grossly unlocalized blobs BEFORE running PyrLK, while preserving edges perpendicular
        // to the baseline (which yield crisp disparity!).
        double ex = d_c0_disp.x() - d_c0_disp.z() * obs0[0];
        double ey = d_c0_disp.y() - d_c0_disp.z() * obs0[1];
        const double en = std::hypot(ex, ey);
        if (en > 1e-6 && std::isfinite(en)) {
          ex /= en;
          ey /= en;
        } else {
          ex = st->rect_horizontal ? 1.0 : 0.0;
          ey = st->rect_horizontal ? 0.0 : 1.0;
        }
        const double sxx0 = obs0[7];
        const double sxy0 = obs0[8];
        const double syy0 = obs0[9];
        const bool has_cov0 = std::isfinite(sxx0) && std::isfinite(sxy0) && std::isfinite(syy0) &&
                              sxx0 > 0.0 && syy0 > 0.0 && (sxx0 * syy0 - sxy0 * sxy0) > 1e-8;
        if (has_cov0) {
          const double var_disp = ex * ex * sxx0 + 2.0 * ex * ey * sxy0 + ey * ey * syy0;
          const double var_perp = ey * ey * sxx0 - 2.0 * ex * ey * sxy0 + ex * ex * syy0;
          const double sig_disp = std::sqrt(std::max(0.0, var_disp));
          const double sig_perp = std::sqrt(std::max(0.0, var_perp));
          const bool epipolar_aligned_edge =
              (sig_disp >= 1.45 && sig_disp >= 2.60 * std::max(0.35, sig_perp));
          const bool gross_disp_blob = (sig_disp >= 3.00);
          if (epipolar_aligned_edge || gross_disp_blob) {
            stCov++;
            continue;
          }
        }

        cand_ids.push_back(kv.first);
        cand_seeded3d.push_back((has_3d_depth_seed && seed_projected_ok) ? uint8_t(1) : uint8_t(0));
        cand_dt_row0.push_back(dt_row0);
        cand_x0_r_true.push_back(xr0);
        cand_y0_r_true.push_back(yr0);
        cand_u0_true.push_back(u0_true);
        cand_v0_true.push_back(v0_true);
        cand_has_cov.push_back(has_cov0 ? uint8_t(1) : uint8_t(0));
        cand_cov0.emplace_back(has_cov0 ? sxx0 : 0.0, has_cov0 ? sxy0 : 0.0, has_cov0 ? syy0 : 0.0);
        cand_disp_dir.emplace_back(ex, ey);
        pts_r0.emplace_back((float)u0_img, (float)v0_img);
        pts_r1.emplace_back((float)ug, (float)vg);
      }

      if (!pts_r0.empty() && !pyr0.empty() && !pyr1.empty()) {
        const int avail_lvl = pyr0.gpu && pyr1.gpu
            ? std::min(pyr0.maxLevel(), pyr1.maxLevel())
            : std::max(0, static_cast<int>(std::min(pyr0.cpu.size(), pyr1.cpu.size())) / 2 - 1);
        const int lk_lvl = std::clamp(std::min(pyr_levels, avail_lvl), 0, 4);
        // 3D-triangulated landmarks are already projected into Cam1 within ~1-3 px, so 2 levels
        // (level 1 -> level 0) skips redundant coarse LK while unseeded new features keep full `lk_lvl`.
        const int seeded_lk_lvl = std::min(lk_lvl, 1);
        std::vector<uchar> st_fwd, st_bwd;
        std::vector<float> err_fwd, err_bwd;
        const auto term_full = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 20, 0.02);
        const auto term_seeded = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 12, 0.02);

        bool ran_gpu_fwd = false;
        if (pyr0.gpu && pyr1.gpu) {
          static std::atomic<int> s_parity_counter{0};
          const int pcnt = s_parity_counter.fetch_add(1, std::memory_order_relaxed);
          const bool do_parity = (pcnt == 60 && pts_r0.size() >= 20u);
          std::vector<cv::Point2f> pts_r1_init_copy;
          if (do_parity) pts_r1_init_copy = pts_r1;

          const size_t n_all = pts_r0.size();
          std::vector<supervins::VkComputeHub::PyrLkPointSpec> specs(n_all);
          for (size_t k = 0; k < n_all; ++k) {
            const bool is_s = (cand_seeded3d[k] != 0u);
            specs[k] = supervins::VkComputeHub::PyrLkPointSpec{
                pts_r0[k].x,
                pts_r0[k].y,
                pts_r1[k].x,
                pts_r1[k].y,
                static_cast<uint32_t>(is_s ? seeded_lk_lvl : lk_lvl),
                static_cast<uint32_t>(is_s ? 12 : 20),
                true,
            };
          }
          const auto t_glk0 = std::chrono::steady_clock::now();
          ran_gpu_fwd = supervins::VkComputeHub::instance().calcOpticalFlowPyrLKBatch(
              pyr0.gpu, pyr1.gpu, specs, pts_r1, st_fwd, err_fwd,
              stereo_lk_win_sz.width, 0.02f);
          const double gpu_lk_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - t_glk0).count();

          // One-shot live A/B parity self-check against OpenCV CPU calcOpticalFlowPyrLK (runs ONCE).
          if (ran_gpu_fwd && do_parity) {
            std::vector<cv::Mat> cpu_p0, cpu_p1;
            if (supervins::VkComputeHub::instance().readbackGpuPyrForDebug(
                    pyr0.gpu, stereo_lk_win_sz.width, cpu_p0) &&
                supervins::VkComputeHub::instance().readbackGpuPyrForDebug(
                    pyr1.gpu, stereo_lk_win_sz.width, cpu_p1)) {
              const auto t_clk0 = std::chrono::steady_clock::now();
              std::vector<cv::Point2f> cpu_r1 = pts_r1_init_copy;
              std::vector<uchar> cpu_st(n_all, 0);
              std::vector<float> cpu_err(n_all, 0.0f);
              std::vector<size_t> is_idx, iu_idx;
              std::vector<cv::Point2f> s0, s1, u0, u1;
              for (size_t k = 0; k < n_all; ++k) {
                if (cand_seeded3d[k]) {
                  is_idx.push_back(k); s0.push_back(pts_r0[k]); s1.push_back(cpu_r1[k]);
                } else {
                  iu_idx.push_back(k); u0.push_back(pts_r0[k]); u1.push_back(cpu_r1[k]);
                }
              }
              if (!s0.empty()) {
                std::vector<uchar> ss; std::vector<float> se;
                supervins::parallelCalcOpticalFlowPyrLKStereo(
                    cpu_p0, cpu_p1, s0, s1, ss, se, stereo_lk_win_sz, seeded_lk_lvl,
                    term_seeded, cv::OPTFLOW_USE_INITIAL_FLOW);
                for (size_t i = 0; i < is_idx.size(); ++i) {
                  cpu_r1[is_idx[i]] = s1[i]; cpu_st[is_idx[i]] = ss[i]; cpu_err[is_idx[i]] = se[i];
                }
              }
              if (!u0.empty()) {
                std::vector<uchar> us; std::vector<float> ue;
                supervins::parallelCalcOpticalFlowPyrLKStereo(
                    cpu_p0, cpu_p1, u0, u1, us, ue, stereo_lk_win_sz, lk_lvl,
                    term_full, cv::OPTFLOW_USE_INITIAL_FLOW);
                for (size_t i = 0; i < iu_idx.size(); ++i) {
                  cpu_r1[iu_idx[i]] = u1[i]; cpu_st[iu_idx[i]] = us[i]; cpu_err[iu_idx[i]] = ue[i];
                }
              }
              const double cpu_lk_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t_clk0).count();
              size_t agree = 0, gpu_ok_n = 0, cpu_ok_n = 0;
              std::vector<float> diffs;
              diffs.reserve(n_all);
              for (size_t k = 0; k < n_all; ++k) {
                const bool go = (st_fwd[k] != 0);
                const bool co = (cpu_st[k] != 0);
                if (go) ++gpu_ok_n;
                if (co) ++cpu_ok_n;
                if (go == co) ++agree;
                if (go && co) {
                  diffs.push_back(static_cast<float>(
                      std::hypot(pts_r1[k].x - cpu_r1[k].x, pts_r1[k].y - cpu_r1[k].y)));
                }
              }
              float med_d = 0.0f, p95_d = 0.0f, max_d = 0.0f;
              if (!diffs.empty()) {
                std::sort(diffs.begin(), diffs.end());
                med_d = diffs[diffs.size() / 2];
                p95_d = diffs[std::min(diffs.size() - 1, (diffs.size() * 95) / 100)];
                max_d = diffs.back();
              }
              __android_log_print(
                  ANDROID_LOG_INFO, VTAG,
                  "PyrLkParity(n=%zu win=%d lvl=%d/%d): statusAgree=%zu/%zu (%.1f%% gpuOk=%zu cpuOk=%zu) diff(med=%.4fpx p95=%.4fpx max=%.4fpx) gpu=%.2fms cpu=%.2fms",
                  n_all, stereo_lk_win_sz.width, seeded_lk_lvl, lk_lvl,
                  agree, n_all, 100.0 * static_cast<double>(agree) / static_cast<double>(n_all),
                  gpu_ok_n, cpu_ok_n, med_d, p95_d, max_d, gpu_lk_ms, cpu_lk_ms);
            }
          }
        }

        if (!ran_gpu_fwd) {
          if (pyr0.cpu.empty() || pyr1.cpu.empty()) {
            st_fwd.assign(pts_r0.size(), 0);
            err_fwd.assign(pts_r0.size(), 0.0f);
          } else {
            size_t n_seeded_fwd = 0;
            for (uint8_t sflag : cand_seeded3d) n_seeded_fwd += sflag;
            if (seeded_lk_lvl >= lk_lvl || n_seeded_fwd == 0u) {
              supervins::parallelCalcOpticalFlowPyrLKStereo(
                  pyr0.cpu, pyr1.cpu, pts_r0, pts_r1, st_fwd, err_fwd,
                  stereo_lk_win_sz, lk_lvl, term_full,
                  cv::OPTFLOW_USE_INITIAL_FLOW);
            } else if (n_seeded_fwd == pts_r0.size()) {
              supervins::parallelCalcOpticalFlowPyrLKStereo(
                  pyr0.cpu, pyr1.cpu, pts_r0, pts_r1, st_fwd, err_fwd,
                  stereo_lk_win_sz, seeded_lk_lvl, term_seeded,
                  cv::OPTFLOW_USE_INITIAL_FLOW);
            } else {
              const size_t n_all = pts_r0.size();
              const size_t n_un = n_all - n_seeded_fwd;
              std::vector<size_t> idx_s, idx_u;
              std::vector<cv::Point2f> r0_s, r1_s, r0_u, r1_u;
              idx_s.reserve(n_seeded_fwd); r0_s.reserve(n_seeded_fwd); r1_s.reserve(n_seeded_fwd);
              idx_u.reserve(n_un); r0_u.reserve(n_un); r1_u.reserve(n_un);
              for (size_t k = 0; k < n_all; ++k) {
                if (cand_seeded3d[k]) {
                  idx_s.push_back(k); r0_s.push_back(pts_r0[k]); r1_s.push_back(pts_r1[k]);
                } else {
                  idx_u.push_back(k); r0_u.push_back(pts_r0[k]); r1_u.push_back(pts_r1[k]);
                }
              }
              std::vector<uchar> st_s, st_u;
              std::vector<float> err_s, err_u;
              supervins::parallelCalcOpticalFlowPyrLKStereo(
                  pyr0.cpu, pyr1.cpu, r0_s, r1_s, st_s, err_s,
                  stereo_lk_win_sz, seeded_lk_lvl, term_seeded,
                  cv::OPTFLOW_USE_INITIAL_FLOW);
              supervins::parallelCalcOpticalFlowPyrLKStereo(
                  pyr0.cpu, pyr1.cpu, r0_u, r1_u, st_u, err_u,
                  stereo_lk_win_sz, lk_lvl, term_full,
                  cv::OPTFLOW_USE_INITIAL_FLOW);
              st_fwd.assign(n_all, 0);
              err_fwd.assign(n_all, 0.0f);
              for (size_t i = 0; i < idx_s.size(); ++i) {
                const size_t k = idx_s[i];
                pts_r1[k] = r1_s[i]; st_fwd[k] = st_s[i]; err_fwd[k] = err_s[i];
              }
              for (size_t i = 0; i < idx_u.size(); ++i) {
                const size_t k = idx_u[i];
                pts_r1[k] = r1_u[i]; st_fwd[k] = st_u[i]; err_fwd[k] = err_u[i];
              }
            }
          }
        }

        const double dt_frame = (st->prev_cam1_ts > 0.0) ? (ts - st->prev_cam1_ts) : 0.0;
        const bool valid_dt = (dt_frame > 1e-4 && dt_frame < 0.5);
        const double p1_t = st->rect_horizontal ? st->rect_p1_tx : st->rect_p1_ty;
        const double Tx = st->rect_p1_tx / st->rect_fx;
        const double Ty = st->rect_p1_ty / st->rect_fy;

        struct StereoFwdSurvivor {
          size_t k;
          double depth_m;
          double epi_signed;
          double u1_sync;
          double v1_sync;
          double xn1;
          double yn1;
          cv::Point2f uv1_raw;
          bool has_uv1_raw;
        };
        const supervins::CameraModel cam1_static_st = makeCam1Model(st->cfg);
        std::vector<StereoFwdSurvivor> fwd_pass;
        std::vector<cv::Point2f> bwd_pts_r1;
        std::vector<cv::Point2f> bwd_pts_r0_back;
        fwd_pass.reserve(cand_ids.size());
        bwd_pts_r1.reserve(cand_ids.size());
        bwd_pts_r0_back.reserve(cand_ids.size());

        for (size_t k = 0; k < cand_ids.size(); ++k) {
          if (!st_fwd[k]) { stFb++; continue; }
          const cv::Point2f &p1 = pts_r1[k];
          if (!std::isfinite(p1.x) || !std::isfinite(p1.y) ||
              p1.x < static_cast<float>(b1_margin) ||
              p1.x > static_cast<float>(st->pyr_w) - static_cast<float>(b1_margin + 1.0) ||
              p1.y < static_cast<float>(b1_margin) ||
              p1.y > static_cast<float>(st->pyr_h) - static_cast<float>(b1_margin + 1.0)) {
            stFb++;
            continue;
          }
          if (have_mask && !st->rect_overlap_mask.at<uchar>((int)p1.y, (int)p1.x)) {
            stFb++;
            continue;
          }

          Eigen::Vector3d ray_r1(
              ((double)p1.x - st->rect_cx) / st->rect_fx,
              ((double)p1.y - st->rect_cy) / st->rect_fy,
              1.0);
          const Eigen::Vector3d pc1_ref = R_c1_r1 * ray_r1;
          if (!pc1_ref.allFinite() || pc1_ref.z() <= 0.1) { stDep++; continue; }
          const double inv_z_ref = 1.0 / pc1_ref.z();

          double dt_row1 = 0.0;
          if (cam1_ro > 0.0 && st->cam1_fy0 > 10.0) {
            const double v1_frac = std::clamp(
                (st->cam1_fy0 * (pc1_ref.y() * inv_z_ref) + st->cam1_cy0) / static_cast<double>(CAM_H),
                0.0, 1.0);
            dt_row1 = (v1_frac - 0.5) * cam1_ro;
          }
          const double dt10 = std::clamp(eff_inter_cam_dt + dt_row1 - cand_dt_row0[k], -0.06, 0.06);
          const Eigen::Vector3d dp_r1 = v_r1_local * dt10;
          if (have_vel_c1 && phys_B > 1e-4 && dp_r1.norm() > 0.25 * phys_B) {
            stVel++;
            continue;
          }

          if (has_cam1_focus_corr) {
            const double x_true = (pc1_ref.x() * inv_z_ref - dcx_norm) * inv_fx_sc;
            const double y_true = (pc1_ref.y() * inv_z_ref - dcy_norm) * inv_fy_sc;
            ray_r1 = st->R_r1_c1 * Eigen::Vector3d(x_true, y_true, 1.0);
            if (!ray_r1.allFinite() || ray_r1.z() <= 0.1) { stDep++; continue; }
          }
          const Eigen::Vector3d ray_r1_sync = expSO3(omega_r1 * dt10) * ray_r1;
          if (!ray_r1_sync.allFinite() || ray_r1_sync.z() <= 0.1) { stDep++; continue; }
          const double x0_r = cand_x0_r_true[k];
          const double y0_r = cand_y0_r_true[k];
          const double u0_t = cand_u0_true[k];
          const double v0_t = cand_v0_true[k];
          const double x1_obs = ray_r1_sync.x() / ray_r1_sync.z();
          const double y1_obs = ray_r1_sync.y() / ray_r1_sync.z();

          double depth_m = -1.0;
          if (st->rect_horizontal) {
            const double dx_obs = x1_obs - x0_r;
            const double bx_eff = (Tx - dp_r1.x()) + x1_obs * dp_r1.z();
            if (dx_obs * bx_eff <= 0.0 || std::fabs(dx_obs * st->rect_fx) < min_disp_px) { stDep++; continue; }
            depth_m = bx_eff / dx_obs;
          } else {
            const double dy_obs = y1_obs - y0_r;
            const double by_eff = (Ty - dp_r1.y()) + y1_obs * dp_r1.z();
            if (dy_obs * by_eff <= 0.0 || std::fabs(dy_obs * st->rect_fy) < min_disp_px) { stDep++; continue; }
            depth_m = by_eff / dy_obs;
          }
          if (!std::isfinite(depth_m) || depth_m < 0.10 || depth_m > 2.20 ||
              depth_m <= dp_r1.z() + 0.05) {
            stDep++;
            continue;
          }
          const double z1_t1 = depth_m - dp_r1.z();
          const Eigen::Vector3d ray_r1_sim(
              (x1_obs * z1_t1 + dp_r1.x()) / depth_m,
              (y1_obs * z1_t1 + dp_r1.y()) / depth_m,
              1.0);
          const double u1_sync = st->rect_fx * ray_r1_sim.x() + st->rect_cx;
          const double v1_sync = st->rect_fy * ray_r1_sim.y() + st->rect_cy;

          const double epi_signed = st->rect_horizontal ? (v1_sync - v0_t)
                                                        : (u1_sync - u0_t);
          if (std::fabs(epi_signed) > max_epi_px) { stEpi++; continue; }
          const double disp = st->rect_horizontal ? (u1_sync - u0_t)
                                                  : (v1_sync - v0_t);
          if (disp * p1_t <= 0.0 || std::fabs(disp) < min_disp_px) { stDep++; continue; }

          const Eigen::Vector3d p_c1 = R_c1_r1 * ray_r1_sim;
          if (!p_c1.allFinite() || p_c1.z() <= 0.1) continue;
          const double xn1 = p_c1.x() / p_c1.z();
          const double yn1 = p_c1.y() / p_c1.z();
          if (!std::isfinite(xn1) || !std::isfinite(yn1) || std::fabs(xn1) > 2.5 || std::fabs(yn1) > 2.5) {
            continue;
          }

          cv::Point2f uv1_raw(0.0f, 0.0f);
          bool has_uv1_raw = false;
          if (near_kf_snapshot) {
            has_uv1_raw = cam1_static_st.project(pc1_ref, uv1_raw);
          }
          fwd_pass.push_back(StereoFwdSurvivor{k, depth_m, epi_signed, u1_sync, v1_sync, xn1, yn1, uv1_raw, has_uv1_raw});
          bwd_pts_r1.push_back(p1);
          // Seed backward sanity check directly at the known Cam0 pixel `pts_r0[k]` that we test
          // `||pb - p0|| <= 1.0 px` against (rather than `p1 - (pts_r1_seed[k] - pts_r0[k])`).
          bwd_pts_r0_back.push_back(pts_r0[k]);
        }

        std::vector<double> epi_signed_vals;
        epi_signed_vals.reserve(fwd_pass.size());
        const supervins::ObjectBox3D box3d_st = supervins::getGlobalObjectBox3D();
        bool have_pose_st = false;
        Eigen::Matrix3d R_WC_disp_st = Eigen::Matrix3d::Identity();
        Eigen::Vector3d p_CinW_disp_st = Eigen::Vector3d::Zero();
        std::vector<std::pair<int, int8_t>> stereo_gate_entries;
        if (box3d_st.active) {
          Eigen::Vector3d p_st;
          Eigen::Vector4d q_st;
          if (computePoseAndTwistAtFrame(st, ts, p_st, q_st, nullptr, nullptr, /*read_only=*/true)) {
            R_WC_disp_st = Eigen::Quaterniond(q_st(0), q_st(1), q_st(2), q_st(3)).toRotationMatrix();
            p_CinW_disp_st = p_st;
            have_pose_st = R_WC_disp_st.allFinite() && p_CinW_disp_st.allFinite();
            if (have_pose_st) stereo_gate_entries.reserve(fwd_pass.size());
          }
        }
        if (!bwd_pts_r1.empty()) {
          // Single unified full-resolution (level 0 = 1920x1440, 21x21 patch = +-10.5 px basin)
          // backward left-right verification around `pts_r0[k]`: 1 pool dispatch, zero coarse-level
          // Scharr derivative tiles on `pyr1`, and identical `<= 1.0 px` FB consistency gate.
          const auto term_bwd = cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 8, 0.02);
          supervins::parallelCalcOpticalFlowPyrLKStereo(
              pyr1, pyr0, bwd_pts_r1, bwd_pts_r0_back, st_bwd, err_bwd,
              stereo_lk_win_sz, /*maxLevel=*/0, term_bwd,
              cv::OPTFLOW_USE_INITIAL_FLOW);

          for (size_t j = 0; j < fwd_pass.size(); ++j) {
            const auto &fp = fwd_pass[j];
            const size_t k = fp.k;
            if (!st_bwd[j]) { stFb++; continue; }
            const cv::Point2f &p0 = pts_r0[k];
            const cv::Point2f &pb = bwd_pts_r0_back[j];
            const float fbx = pb.x - p0.x;
            const float fby = pb.y - p0.y;
            if (fbx * fbx + fby * fby > max_fb_px * max_fb_px) { stFb++; continue; }

            epi_signed_vals.push_back(fp.epi_signed);
            const double depth_m = fp.depth_m;
            const double xn1 = fp.xn1;
            const double yn1 = fp.yn1;
            const double x0_r = cand_x0_r_true[k];
            const double y0_r = cand_y0_r_true[k];

            const int fid = cand_ids[k];
            if (have_pose_st) {
              const Eigen::Vector3d p_c0_st =
                  st->R_r0_c0.transpose() * Eigen::Vector3d(x0_r * depth_m, y0_r * depth_m, depth_m);
              if (p_c0_st.allFinite() && p_c0_st.z() >= 0.08 && p_c0_st.z() <= 3.5) {
                const Eigen::Vector3d p_w_st = R_WC_disp_st * p_c0_st + p_CinW_disp_st;
                if (p_w_st.allFinite()) {
                  const bool in3d = box3d_st.containsWorld3D(p_w_st.x(), p_w_st.y(), p_w_st.z(), 0.030);
                  stereo_gate_entries.emplace_back(fid, in3d ? int8_t(1) : int8_t(-1));
                }
              }
            }
            double vx1 = 0.0, vy1 = 0.0;
            bool got_vel1 = false;
            if (valid_dt) {
              auto pit = st->prev_cam1_un.find(fid);
              if (pit != st->prev_cam1_un.end()) {
                vx1 = std::clamp((xn1 - pit->second.x()) / dt_frame, -5.0, 5.0);
                vy1 = std::clamp((yn1 - pit->second.y()) / dt_frame, -5.0, 5.0);
                got_vel1 = true;
              }
            }
            if (!got_vel1 && have_gyr && omega_cam1.allFinite()) {
              const double wx = omega_cam1.x(), wy = omega_cam1.y(), wz = omega_cam1.z();
              double vx = xn1 * yn1 * wx - (1.0 + xn1 * xn1) * wy + yn1 * wz;
              double vy = (1.0 + yn1 * yn1) * wx - xn1 * yn1 * wy - xn1 * wz;
              if (have_vel_c1) {
                const double invZ = 1.0 / depth_m;
                vx += (-v_c1_local.x() + xn1 * v_c1_local.z()) * invZ;
                vy += (-v_c1_local.y() + yn1 * v_c1_local.z()) * invZ;
              }
              if (std::isfinite(vx) && std::isfinite(vy)) {
                vx1 = std::clamp(vx, -5.0, 5.0);
                vy1 = std::clamp(vy, -5.0, 5.0);
              }
            }
            if (new_born_ids.count(fid) > 0 && have_gyr && omega_cam0.allFinite()) {
              auto pit0 = packet.find(fid);
              if (pit0 != packet.end() && !pit0->second.empty() && pit0->second[0].first == 0) {
                auto &obs0 = pit0->second[0].second;
                const double xn0 = obs0(0), yn0 = obs0(1);
                const Eigen::Vector3d p_c0_est = st->R_r0_c0.transpose() * Eigen::Vector3d(x0_r * depth_m, y0_r * depth_m, depth_m);
                const double z0_m = (p_c0_est.allFinite() && p_c0_est.z() >= 0.08 && p_c0_est.z() <= 4.0) ? p_c0_est.z() : depth_m;
                const double wx0 = omega_cam0.x(), wy0 = omega_cam0.y(), wz0 = omega_cam0.z();
                double vx0 = xn0 * yn0 * wx0 - (1.0 + xn0 * xn0) * wy0 + yn0 * wz0;
                double vy0 = (1.0 + yn0 * yn0) * wx0 - xn0 * yn0 * wy0 - xn0 * wz0;
                if (have_vel_cam0) {
                  const double invZ0 = 1.0 / z0_m;
                  vx0 += (-vel_cam0.x() + xn0 * vel_cam0.z()) * invZ0;
                  vy0 += (-vel_cam0.y() + yn0 * vel_cam0.z()) * invZ0;
                }
                if (std::isfinite(vx0) && std::isfinite(vy0)) {
                  obs0(5) = std::clamp(vx0, -5.0, 5.0);
                  obs0(6) = std::clamp(vy0, -5.0, 5.0);
                }
              }
            }
            next_cam1_un[fid] = Eigen::Vector2d(xn1, yn1);
            if (fp.has_uv1_raw) {
              st_cam1_raw_uv[fid] = fp.uv1_raw;
            }

            const double u1_canon = (fp.u1_sync + 0.5) / st->pyr_scale - 0.5;
            const double v1_canon = (fp.v1_sync + 0.5) / st->pyr_scale_y - 0.5;
            // Propagate cam0 RaCo 2x2 covariance into cam1 + empirical stereo PyrLK lock uncertainty
            // (FB error along disparity axis, epipolar residual across epipolar line) for anisotropic
            // stereo BA, marginalization, outlier rejection, and weighted multi-view triangulation.
            double r_sxx = 0.0, r_sxy = 0.0, r_syy = 0.0;
            if (cand_has_cov[k]) {
              const Eigen::Vector3d &c0 = cand_cov0[k];
              Eigen::Matrix2d S0;
              S0(0, 0) = c0.x(); S0(0, 1) = c0.y();
              S0(1, 0) = c0.y(); S0(1, 1) = c0.z();
              Eigen::Matrix2d S1 = R_c1_c0_2d * S0 * R_c1_c0_2d.transpose();
              const double inv_pyr_sc = 1.0 / std::max(0.5, st->pyr_scale);
              const double fb_canon = std::hypot((double)fbx, (double)fby) * inv_pyr_sc;
              const double epi_canon = std::fabs(fp.epi_signed) * inv_pyr_sc;
              const Eigen::Vector2d e1 = R_c1_c0_2d * cand_disp_dir[k];
              const Eigen::Vector2d e1_p(-e1.y(), e1.x());
              const double add_disp = (1.5 * fb_canon) * (1.5 * fb_canon);
              const double add_epi = (0.5 * epi_canon) * (0.5 * epi_canon) + fb_canon * fb_canon;
              S1 += add_disp * (e1 * e1.transpose()) + add_epi * (e1_p * e1_p.transpose());
              if (S1.allFinite() && S1(0, 0) > 0.0 && S1(1, 1) > 0.0 &&
                  (S1(0, 0) * S1(1, 1) - S1(0, 1) * S1(0, 1)) > 1e-8) {
                r_sxx = S1(0, 0);
                r_sxy = S1(0, 1);
                r_syy = S1(1, 1);
              }
            }
            Eigen::Matrix<double, 10, 1> obs1;
            obs1 << xn1, yn1, 1.0, u1_canon, v1_canon, vx1, vy1, r_sxx, r_sxy, r_syy;
            packet[fid].emplace_back(1, obs1);
            stereoObs++;
          }
        }
        if (!epi_signed_vals.empty()) {
          const size_t mid = epi_signed_vals.size() / 2;
          std::nth_element(epi_signed_vals.begin(), epi_signed_vals.begin() + mid, epi_signed_vals.end());
          stEpiMed = epi_signed_vals[mid];
          stHasEpiMed = true;
        } else if (!cand_ids.empty()) {
          std::vector<double> rdx, rdy;
          rdx.reserve(cand_ids.size());
          rdy.reserve(cand_ids.size());
          for (size_t k = 0; k < cand_ids.size(); ++k) {
            if (!st_fwd[k]) continue;
            const cv::Point2f &p1 = pts_r1[k];
            if (!std::isfinite(p1.x) || !std::isfinite(p1.y)) continue;
            rdx.push_back(static_cast<double>(p1.x) - cand_u0_true[k]);
            rdy.push_back(static_cast<double>(p1.y) - cand_v0_true[k]);
          }
          if (!rdx.empty()) {
            const size_t mid = rdx.size() / 2;
            std::nth_element(rdx.begin(), rdx.begin() + mid, rdx.end());
            std::nth_element(rdy.begin(), rdy.begin() + mid, rdy.end());
            stRawDxMed = rdx[mid];
            stRawDyMed = rdy[mid];
            stHasRawD = true;
          }
        }
        if (have_pose_st) {
          supervins::updateStereoTrack3DGate(std::move(stereo_gate_entries), true);
        } else if (!box3d_st.active) {
          supervins::updateStereoTrack3DGate({}, false);
        }
      }
    }
    st->prev_cam1_un = std::move(next_cam1_un);
    st->prev_cam1_ts = ts;
    st->last_stereo_obs = stereoObs;
  } else if (st->stereo_active) {
    st->prev_cam1_un.clear();
    st->prev_cam1_ts = -1.0;
    st->last_stereo_obs = 0;
  }
  const double stereo_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t_st0).count();

  // Release pyramid slabs immediately after stereo PyrLK finishes so `PyramidSlabPool` reuses them.
  sjob.pyr0.clear();
  sjob.pyr1.clear();

  job.stereo_obs = stereoObs;
  job.st_fov = stFov;
  job.st_vel = stVel;
  job.st_fb = stFb;
  job.st_epi = stEpi;
  job.st_dep = stDep;
  job.st_cov = stCov;
  job.st_epi_gate = max_epi_px;
  job.st_epi_med = stEpiMed;
  job.st_has_epi_med = stHasEpiMed;
  job.st_raw_dx_med = stRawDxMed;
  job.st_raw_dy_med = stRawDyMed;
  job.st_has_raw_d = stHasRawD;
  job.stereo_ms = stereo_ms;
  if (!job.gray1_full.empty()) {
    job.st_cam1_raw_uv = std::move(st_cam1_raw_uv);
  }
}

void stereoMatchWorkerLoopFwd(VioState *st) {
  supervins::pinCurrentThreadToCluster(supervins::vioBigCluster(), "vio-st-match", -5);
  for (;;) {
    StereoMatchJob sjob;
    {
      std::unique_lock<std::mutex> lk(st->st_match_mtx);
      st->st_match_cv.wait(lk, [&] {
        return !st->st_match_queue.empty() || st->shutting_down.load(std::memory_order_relaxed);
      });
      if (st->shutting_down.load(std::memory_order_relaxed)) break;
      sjob = std::move(st->st_match_queue.front());
      st->st_match_queue.pop_front();
    }
    supervins::ensureCurrentThreadPinnedPeriodic(supervins::vioBigCluster(), "vio-st-match", -5);
    st->st_match_space_cv.notify_one();

    if (sjob.base_job.vio_epoch < st->reboot_epoch_.load(std::memory_order_acquire) ||
        st->tune_solving.load(std::memory_order_acquire)) {
      continue;
    }

    try {
      {
        std::lock_guard<std::mutex> melk(st->st_match_exec_mtx);
        if (sjob.base_job.vio_epoch < st->reboot_epoch_.load(std::memory_order_acquire) ||
            st->tune_solving.load(std::memory_order_acquire) ||
            st->shutting_down.load(std::memory_order_relaxed)) {
          continue;
        }
        executeStereoMatchStage(st, sjob);
      }

      {
        std::unique_lock<std::mutex> blk(st->backend_mtx);
        st->backend_space_cv.wait(blk, [&] {
          return st->backend_queue.size() < 3u || st->shutting_down.load(std::memory_order_relaxed);
        });
        if (st->shutting_down.load(std::memory_order_relaxed)) break;
        if (sjob.base_job.vio_epoch < st->reboot_epoch_.load(std::memory_order_acquire)) {
          continue;
        }
        st->backend_queue.push_back(std::move(sjob.base_job));
      }
      st->backend_cv.notify_one();
    } catch (const std::exception &e) {
      __android_log_print(ANDROID_LOG_ERROR, VTAG, "stereoMatchWorkerLoop exception: %s", e.what());
    }
  }
}


}  // namespace vio_internal
