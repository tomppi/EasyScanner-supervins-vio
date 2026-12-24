#include "vio_state.h"

namespace vio_internal {

bool propagateRawImuStateAtFrame(
    VioState *st, double ts,
    Eigen::Matrix3d &R_WI_out,
    Eigen::Vector3d &p_IinW_out,
    Eigen::Vector3d &v_IinW_out,
    Eigen::Matrix3d &R_IC_out,
    Eigen::Vector3d &t_IC_out) {
  if (!st || !std::isfinite(ts)) return false;

  bool is_init = false;
  bool zupt_now = false;
  double base_cam_ts = -1.0;
  double td_now = 0.0;
  Eigen::Matrix3d R_WI;
  Eigen::Vector3d p_IinW, v_IinW, bg, ba;
  Eigen::Matrix3d R_IC;
  Eigen::Vector3d t_IC;
  Eigen::Vector3d g_vec(0.0, 0.0, 9.81);
  ZuptConfig zupt_cfg_now;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    is_init = st->initialized;
    zupt_now = st->zupt_active;
    zupt_cfg_now = st->zupt_eff_cfg;
    base_cam_ts = st->pose_cam_ts;
    td_now = st->current_td;
    R_WI = st->R_WI;
    p_IinW = st->p_IinW;
    v_IinW = st->v_IinW;
    bg = st->bg;
    ba = st->ba;
    R_IC = st->R_IC;
    t_IC = st->t_IC;
    g_vec = Eigen::Vector3d(0.0, 0.0, st->cfg.g_norm);
    if (is_init && ts < base_cam_ts && !st->state_history.empty()) {
      bool matched_hist = false;
      for (auto it = st->state_history.rbegin(); it != st->state_history.rend(); ++it) {
        if (it->pose_cam_ts <= ts) {
          base_cam_ts = it->pose_cam_ts;
          td_now = it->td;
          R_WI = it->R_WI;
          p_IinW = it->p_IinW;
          v_IinW = it->v_IinW;
          bg = it->bg;
          ba = it->ba;
          R_IC = it->R_IC;
          t_IC = it->t_IC;
          zupt_now = it->zupt_active;
          matched_hist = true;
          break;
        }
      }
      if (!matched_hist && (st->state_history.front().pose_cam_ts - ts) <= 0.04) {
        const auto &oldest = st->state_history.front();
        base_cam_ts = oldest.pose_cam_ts;
        td_now = oldest.td;
        R_WI = oldest.R_WI;
        p_IinW = oldest.p_IinW;
        v_IinW = oldest.v_IinW;
        bg = oldest.bg;
        ba = oldest.ba;
        R_IC = oldest.R_IC;
        t_IC = oldest.t_IC;
        zupt_now = oldest.zupt_active;
      }
    }
  }
  if (!is_init || base_cam_ts <= 0.0 || (base_cam_ts - ts) > 0.04 || (ts - base_cam_ts) > 0.60) {
    return false;
  }
  if (!p_IinW.allFinite() || !R_WI.allFinite() || !v_IinW.allFinite()) return false;

  const double t_start = base_cam_ts + td_now;
  const double t_end = ts + td_now;
  std::vector<ImuSample> seg;
  double covered_ts = t_start;
  if (ts > base_cam_ts + 1e-6) {
    std::lock_guard<std::mutex> ilk(st->imu_mtx);
    if (st->last_imu_ts < t_end - 0.015) return false;
    covered_ts = std::min(t_end, st->last_imu_ts);
    for (const auto &s : st->recent_imu) {
      if (s.ts > t_start && s.ts <= covered_ts) seg.push_back(s);
      else if (s.ts > covered_ts) {
        seg.push_back(s);
        break;
      }
    }
  }

  if (!seg.empty()) {
    bool seg_zupt = false;
    if (zupt_cfg_now.enabled && zupt_now && v_IinW.norm() < 0.015) {
      if (seg.size() >= 3) {
        std::vector<Eigen::Vector3d> sa, sg;
        sa.reserve(seg.size());
        sg.reserve(seg.size());
        for (const auto &s : seg) {
          sa.push_back(s.acc);
          sg.push_back(s.gyr);
        }
        seg_zupt = isImuSamplesStationary(
            sa, sg, bg, g_vec.norm(), ba,
            zupt_cfg_now.max_mean_gyro_radps,
            zupt_cfg_now.max_peak_gyro_radps,
            zupt_cfg_now.max_acc_std_mps2,
            zupt_cfg_now.max_grav_err_mps2);
      } else {
        bool small_ok = (v_IinW.norm() < 0.008);
        const double g_norm = g_vec.norm();
        for (const auto &s : seg) {
          const double gn = (s.gyr - bg).norm();
          const double gerr = std::fabs((s.acc - ba).norm() - g_norm);
          if (gn > zupt_cfg_now.max_peak_gyro_radps || gerr > zupt_cfg_now.max_grav_err_mps2) {
            small_ok = false;
            break;
          }
        }
        seg_zupt = small_ok;
      }
    }
    double prev_t = t_start;
    Eigen::Vector3d prev_acc = seg.front().acc;
    Eigen::Vector3d prev_gyr = seg.front().gyr;
    Eigen::Quaterniond q(R_WI);
    for (size_t i = 0; i < seg.size(); ++i) {
      const double cur_t = std::min(seg[i].ts, covered_ts);
      const double dt = cur_t - prev_t;
      if (dt > 0.0 && dt < 0.05) {
        const Eigen::Vector3d un_gyr = 0.5 * (prev_gyr + seg[i].gyr) - bg;
        const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
        q = q * Utility::deltaQ(un_gyr * dt);
        q.normalize();
        if (!seg_zupt) {
          const Eigen::Vector3d un_acc_1 = q * (seg[i].acc - ba) - g_vec;
          const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
          p_IinW += dt * v_IinW + 0.5 * dt * dt * un_acc;
          v_IinW += dt * un_acc;
        }
      }
      prev_t = cur_t;
      prev_acc = seg[i].acc;
      prev_gyr = seg[i].gyr;
      if (cur_t >= covered_ts) break;
    }
    if (t_end > prev_t + 1e-6 && (t_end - prev_t) <= 0.015) {
      const double rem_dt = t_end - prev_t;
      const Eigen::Vector3d un_gyr = prev_gyr - bg;
      const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
      q = q * Utility::deltaQ(un_gyr * rem_dt);
      q.normalize();
      if (!seg_zupt) {
        const Eigen::Vector3d un_acc_1 = q * (prev_acc - ba) - g_vec;
        const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        p_IinW += rem_dt * v_IinW + 0.5 * rem_dt * rem_dt * un_acc;
        v_IinW += rem_dt * un_acc;
      }
    }
    if (seg_zupt) {
      v_IinW.setZero();
    }
    R_WI = q.toRotationMatrix();
  }

  if (!R_WI.allFinite() || !p_IinW.allFinite() || !v_IinW.allFinite()) return false;
  R_WI_out = R_WI;
  p_IinW_out = p_IinW;
  v_IinW_out = v_IinW;
  R_IC_out = R_IC;
  t_IC_out = t_IC;
  return true;
}

bool computePoseAndTwistAtFrame(
    VioState *st, double ts,
    Eigen::Vector3d &p_cam, Eigen::Vector4d &q_cam,
    Eigen::Vector3d *omega_cam_out, Eigen::Vector3d *vel_cam_out,
    bool read_only) {
  if (!st || !std::isfinite(ts)) return false;

  bool is_init = false;
  bool zupt_now = false;
  double base_cam_ts = -1.0;
  double td_now = 0.0;
  Eigen::Matrix3d R_WI;
  Eigen::Vector3d p_IinW, v_IinW, bg, ba;
  Eigen::Matrix3d R_IC;
  Eigen::Vector3d t_IC;
  Eigen::Vector3d g_vec(0.0, 0.0, 9.81);
  ZuptConfig zupt_cfg_now;
  {
    std::lock_guard<std::mutex> slk(st->state_mtx);
    is_init = st->initialized;
    zupt_now = st->zupt_active;
    zupt_cfg_now = st->zupt_eff_cfg;
    base_cam_ts = st->pose_cam_ts;
    td_now = st->current_td;
    R_WI = st->R_WI;
    p_IinW = st->p_IinW;
    v_IinW = st->v_IinW;
    bg = st->bg;
    ba = st->ba;
    R_IC = st->R_IC;
    t_IC = st->t_IC;
    g_vec = Eigen::Vector3d(0.0, 0.0, st->cfg.g_norm);
    // When async UW VIO solves slightly ahead of a delayed Wide query (ts < latest pose_cam_ts),
    // pick the newest cached snapshot at-or-before ts so Wide frames never drop their VIO pose!
    if (is_init && ts < base_cam_ts && !st->state_history.empty()) {
      bool matched_hist = false;
      for (auto it = st->state_history.rbegin(); it != st->state_history.rend(); ++it) {
        if (it->pose_cam_ts <= ts) {
          base_cam_ts = it->pose_cam_ts;
          td_now = it->td;
          R_WI = it->R_WI;
          p_IinW = it->p_IinW;
          v_IinW = it->v_IinW;
          bg = it->bg;
          ba = it->ba;
          R_IC = it->R_IC;
          t_IC = it->t_IC;
          zupt_now = it->zupt_active;
          matched_hist = true;
          break;
        }
      }
      // If ts is still marginally older than our oldest cached snapshot (<= 40 ms), clamp to it.
      if (!matched_hist && (st->state_history.front().pose_cam_ts - ts) <= 0.04) {
        const auto &oldest = st->state_history.front();
        base_cam_ts = oldest.pose_cam_ts;
        td_now = oldest.td;
        R_WI = oldest.R_WI;
        p_IinW = oldest.p_IinW;
        v_IinW = oldest.v_IinW;
        bg = oldest.bg;
        ba = oldest.ba;
        R_IC = oldest.R_IC;
        t_IC = oldest.t_IC;
        zupt_now = oldest.zupt_active;
      }
    }
  }
  if (!is_init || base_cam_ts <= 0.0 || (base_cam_ts - ts) > 0.04 || (ts - base_cam_ts) > 0.60) {
    return false;
  }
  if (!p_IinW.allFinite() || !R_WI.allFinite() || !v_IinW.allFinite()) return false;

  Eigen::Vector3d latest_gyr = bg;
  bool have_gyr = false;

  // On 30 Hz camera frames between ~12-15 Hz async visual solves, propagate the latest
  // optimized state forward to exact camera timestamp ts + td using buffered 480 Hz IMU.
  const double t_start = base_cam_ts + td_now;
  const double t_end = ts + td_now;
  std::vector<ImuSample> seg;
  double covered_ts = t_start;
  {
    std::unique_lock<std::mutex> ilk(st->imu_mtx);
    if (ts > base_cam_ts + 1e-6) {
      if (st->last_imu_ts < t_end && (t_end - st->last_imu_ts) <= 0.025) {
        st->imu_ready.wait_for(ilk, std::chrono::milliseconds(6), [&] {
          return st->shutting_down.load(std::memory_order_relaxed) || st->last_imu_ts >= t_end;
        });
      }
      if (st->shutting_down.load(std::memory_order_relaxed)) return false;
      if (st->last_imu_ts < t_end - 0.015) return false;
      covered_ts = std::min(t_end, st->last_imu_ts);
      for (const auto &s : st->recent_imu) {
        if (s.ts > t_start && s.ts <= covered_ts) seg.push_back(s);
        else if (s.ts > covered_ts) {
          seg.push_back(s);
          break;
        }
      }
    }
    if (seg.empty() && !st->recent_imu.empty()) {
      // Grab the nearest gyro sample around t_end for instantaneous camera twist.
      double best_dt = 1e9;
      for (auto it = st->recent_imu.rbegin(); it != st->recent_imu.rend(); ++it) {
        const double adt = std::abs(it->ts - t_end);
        if (adt < best_dt) {
          best_dt = adt;
          latest_gyr = it->gyr;
          have_gyr = true;
        } else if (it->ts < t_end - 0.02) {
          break;
        }
      }
    }
  }
  if (!seg.empty()) {
    bool seg_zupt = false;
    if (zupt_cfg_now.enabled && zupt_now && v_IinW.norm() < 0.015) {
      if (seg.size() >= 3) {
        std::vector<Eigen::Vector3d> sa, sg;
        sa.reserve(seg.size());
        sg.reserve(seg.size());
        for (const auto &s : seg) {
          sa.push_back(s.acc);
          sg.push_back(s.gyr);
        }
        seg_zupt = isImuSamplesStationary(
            sa, sg, bg, g_vec.norm(), ba,
            zupt_cfg_now.max_mean_gyro_radps,
            zupt_cfg_now.max_peak_gyro_radps,
            zupt_cfg_now.max_acc_std_mps2,
            zupt_cfg_now.max_grav_err_mps2);
      } else {
        // Still verify gyro and gravity consistency on 1-2 IMU samples before freezing p/v.
        bool small_ok = (v_IinW.norm() < 0.008);
        const double g_norm = g_vec.norm();
        for (const auto &s : seg) {
          const double gn = (s.gyr - bg).norm();
          const double gerr = std::fabs((s.acc - ba).norm() - g_norm);
          if (gn > zupt_cfg_now.max_peak_gyro_radps || gerr > zupt_cfg_now.max_grav_err_mps2) {
            small_ok = false;
            break;
          }
        }
        seg_zupt = small_ok;
      }
    }
    double prev_t = t_start;
    Eigen::Vector3d prev_acc = seg.front().acc;
    Eigen::Vector3d prev_gyr = seg.front().gyr;
    Eigen::Quaterniond q(R_WI);
    for (size_t i = 0; i < seg.size(); ++i) {
      const double cur_t = std::min(seg[i].ts, covered_ts);
      const double dt = cur_t - prev_t;
      if (dt > 0.0 && dt < 0.05) {
        const Eigen::Vector3d un_gyr = 0.5 * (prev_gyr + seg[i].gyr) - bg;
        const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
        q = q * Utility::deltaQ(un_gyr * dt);
        q.normalize();
        if (!seg_zupt) {
          const Eigen::Vector3d un_acc_1 = q * (seg[i].acc - ba) - g_vec;
          const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
          p_IinW += dt * v_IinW + 0.5 * dt * dt * un_acc;
          v_IinW += dt * un_acc;
        }
      }
      prev_t = cur_t;
      prev_acc = seg[i].acc;
      prev_gyr = seg[i].gyr;
      latest_gyr = seg[i].gyr;
      have_gyr = true;
      if (cur_t >= covered_ts) break;
    }
    // Extrapolate any remaining IMU delivery tail (up to 15 ms) using last measured twist/accel.
    if (t_end > prev_t + 1e-6 && (t_end - prev_t) <= 0.015) {
      const double rem_dt = t_end - prev_t;
      const Eigen::Vector3d un_gyr = prev_gyr - bg;
      const Eigen::Vector3d un_acc_0 = q * (prev_acc - ba) - g_vec;
      q = q * Utility::deltaQ(un_gyr * rem_dt);
      q.normalize();
      if (!seg_zupt) {
        const Eigen::Vector3d un_acc_1 = q * (prev_acc - ba) - g_vec;
        const Eigen::Vector3d un_acc = 0.5 * (un_acc_0 + un_acc_1);
        p_IinW += rem_dt * v_IinW + 0.5 * rem_dt * rem_dt * un_acc;
        v_IinW += rem_dt * un_acc;
      }
    }
    if (seg_zupt) {
      v_IinW.setZero();
    }
    R_WI = q.toRotationMatrix();
  }

  // Apply live 6-DoF loop-closure / Pre-Scan BA drift alignment when enabled.
  if (st->loop_closer && st->loop_closer->isEnabled()) {
    const supervins::Drift6DoF d = read_only
        ? st->loop_closer->peekSmoothDrift6DoF()
        : st->loop_closer->currentSmoothDrift6DoF(ts);
    const Eigen::Matrix3d R_corr = d.R();
    if (R_corr.allFinite() && d.t.allFinite() &&
        ((R_corr - Eigen::Matrix3d::Identity()).squaredNorm() > 1e-16 || d.t.squaredNorm() > 0.0)) {
      R_WI = R_corr * R_WI;
      p_IinW = R_corr * p_IinW + d.t;
      v_IinW = R_corr * v_IinW;
    }
  }

  supervins::superVinsBodyToEasyScanCamera(R_WI, p_IinW, R_IC, t_IC, p_cam, q_cam);
  if (!p_cam.allFinite() || !q_cam.allFinite()) {
    __android_log_print(ANDROID_LOG_WARN, VTAG, "SuperVINS pose non-finite, suppressing");
    return false;
  }
  if (omega_cam_out && vel_cam_out) {
    const Eigen::Vector3d omega_I = have_gyr ? Eigen::Vector3d(latest_gyr - bg) : Eigen::Vector3d::Zero();
    const Eigen::Matrix3d R_WC = R_WI * R_IC;
    const Eigen::Vector3d omega_C = R_IC.transpose() * omega_I;
    const Eigen::Vector3d v_cam_W = v_IinW + R_WI * omega_I.cross(t_IC);
    const Eigen::Vector3d vel_C = R_WC.transpose() * v_cam_W;
    *omega_cam_out = omega_C.allFinite() ? omega_C : Eigen::Vector3d::Zero();
    *vel_cam_out = vel_C.allFinite() ? vel_C : Eigen::Vector3d::Zero();
  }
  return true;
}

}  // namespace vio_internal
