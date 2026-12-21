#pragma once

// Production accuracy-first Post-Scan Laser Depth & Cross-Sweep Point-to-Plane Refiner:
//   1. Upgrade #1 (Full-Scan Laser Depth Coupling):
//      Projects EVERY laser stripe point (stride=1) from the entire scan into each BA keyframe's
//      full 1:1 640x480 Z-buffer using exact Pass-1 6-DoF poses, foreground-clusters depths,
//      rejects silhouette edges, and tags ALL 1,536 offline FP16 keypoints before Pass 2 BA.
//   2. Upgrade #2 (2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane Trajectory Refinement):
//      Extracts true 2D multi-stripe surfels inside short rigid chunks, balances normals across
//      26 directional bins so vertical object walls equal flat floors, solves joint symmetric
//      Cauchy-weighted P2Pl + Visual-BA + gravity + SE(3) odometry smoothness in IEEE FP64
//      sparse SimplicialLDLT (Stage A 4.5 mm -> fresh re-extract -> Stage B 3.0 mm), and emits
//      packed 6-DoF SE(3) residual knots compatible with VioLoopTrajectoryPolisher.

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "offline_global_raco_ba.h"

namespace supervins {

class LaserPostBaRefiner {
public:
  struct SessionLaserFrame {
    int frame_id = 0;
    double ts_vio = 0.0;                  // seconds on VIO clock (ts_wide + wideToVioTdShiftSec)
    Eigen::Matrix3d R_wc = Eigen::Matrix3d::Identity(); // camera -> world (metres)
    Eigen::Vector3d p_wc = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3f> pts_cam_m; // camera-frame laser points (metres)
  };

  struct LaserDepthTagStats {
    int total_kp = 0;
    int local_tagged = 0;
    int fullscan_tagged = 0;
    int edge_rejected = 0;
    double elapsed_ms = 0.0;
  };

  struct P2PlStageOptions {
    double knot_dt_s = 0.50;
    double chunk_dt_s = 0.70;
    double surfel_voxel_m = 0.0045;
    double min_time_gap_s = 4.0;
    double search_radius_m = 0.0055;
    double normal_min_dot = 0.88;
    double cauchy_delta_m = 0.0006;
    double sigma_p2pl_m = 0.00035;
    double sigma_vis_t_m = 0.0050;
    double sigma_vis_r_deg = 0.75;
    double sigma_grav_deg = 0.35;
    double sigma_odom_t_m = 0.00045;
    double sigma_odom_r_deg = 0.08;
    int outer_iters = 5;
    int inner_iters = 3;
    int num_threads = 0; // 0 = auto min(6, hw)
  };

  struct P2PlResult {
    bool accepted = false;
    std::string reject_reason;
    int frames_loaded = 0;
    size_t raw_points = 0;
    int knots = 0;
    int surfels_a = 0;
    int pairs_a = 0;
    int surfels_b = 0;
    int pairs_b = 0;
    double init_p2pl_med_mm = 0.0;
    double mid_p2pl_med_mm = 0.0;
    double final_p2pl_med_mm = 0.0;
    double mean_shift_mm = 0.0;
    double max_shift_mm = 0.0;
    double max_rot_deg = 0.0;
    double max_tilt_deg = 0.0;
    double elapsed_ms = 0.0;
    // Packed 8 doubles per knot: [ts_vio, qw, qx, qy, qz, dtx, dty, dtz]
    std::vector<double> deltas_6dof;
    std::string summary;
    std::string json_report;
  };

  static int resolveThreads(int req) {
    if (req > 0) return std::clamp(req, 1, 12);
    const unsigned hc = std::thread::hardware_concurrency();
    return std::clamp(hc > 0 ? static_cast<int>(hc) : 4, 2, 6);
  }

  /// Load posed laser frames from `<sessionDir>/frames.csv` + `laser_cnn/f%05d.f32` (or `laser/`).
  /// When `live_drift_log` is non-empty, maps recorded W_disp poses cleanly back into raw W_vio
  /// (`T_vio = T_live^{-1} * T_disp`) so they share the exact world frame of `OfflineGlobalRacoBa`.
  /// When `override_plane_4` is non-null (`[nx, ny, nz, dMm]` with `n·P + d = 0`), reprojects
  /// each recorded camera-frame point along its exact undistorted camera ray `(x/z, y/z, 1)` onto
  /// that session-only refined laser plane in memory without altering files on disk.
  static std::vector<SessionLaserFrame> loadSessionLaserFrames(
      const std::string& session_dir,
      double wide_to_vio_td_shift_sec,
      bool prefer_cnn_laser,
      const std::vector<OfflineGlobalRacoBa::LiveDriftKnot>* live_drift_log = nullptr,
      const double* override_plane_4 = nullptr) {
    bool use_override_plane = false;
    double pl_nx = 0.0, pl_ny = 0.0, pl_nz = 0.0, pl_neg_dm = 0.0;
    if (override_plane_4 &&
        std::isfinite(override_plane_4[0]) && std::isfinite(override_plane_4[1]) &&
        std::isfinite(override_plane_4[2]) && std::isfinite(override_plane_4[3])) {
      const double nlen = std::sqrt(override_plane_4[0] * override_plane_4[0] +
                                    override_plane_4[1] * override_plane_4[1] +
                                    override_plane_4[2] * override_plane_4[2]);
      if (nlen > 0.5 && std::fabs(override_plane_4[3]) > 1.0) {
        pl_nx = override_plane_4[0] / nlen;
        pl_ny = override_plane_4[1] / nlen;
        pl_nz = override_plane_4[2] / nlen;
        pl_neg_dm = -override_plane_4[3] * 0.001;
        use_override_plane = true;
      }
    }
    std::vector<SessionLaserFrame> out;
    if (session_dir.empty()) return out;
    std::ifstream csv(session_dir + "/frames.csv");
    if (!csv.is_open()) return out;

    std::string hdr;
    if (!std::getline(csv, hdr)) return out;
    if (!hdr.empty() && hdr.back() == '\r') hdr.pop_back();
    int i_frame = -1, i_ts = -1, i_vio = -1;
    int i_fy = -1, i_cy = -1;
    int i_omx = -1, i_omy = -1, i_omz = -1, i_vx = -1, i_vy = -1, i_vz = -1, i_skew = -1;
    {
      std::stringstream ss(hdr);
      std::string col;
      int idx = 0;
      while (std::getline(ss, col, ',')) {
        if (col == "frame") i_frame = idx;
        else if (col == "ts_ns") i_ts = idx;
        else if (col == "vio_pose16") i_vio = idx;
        else if (col == "fy") i_fy = idx;
        else if (col == "cy") i_cy = idx;
        else if (col == "omega_x") i_omx = idx;
        else if (col == "omega_y") i_omy = idx;
        else if (col == "omega_z") i_omz = idx;
        else if (col == "vel_x") i_vx = idx;
        else if (col == "vel_y") i_vy = idx;
        else if (col == "vel_z") i_vz = idx;
        else if (col == "skew_s") i_skew = idx;
        ++idx;
      }
    }
    if (i_frame < 0 || i_ts < 0 || i_vio < 0) return out;

    int info_src_h = 0;
    {
      std::ifstream inf(session_dir + "/laser_img/info.json");
      if (inf.is_open()) {
        std::string jstr((std::istreambuf_iterator<char>(inf)), std::istreambuf_iterator<char>());
        auto pos = jstr.find("\"src_h\"");
        if (pos != std::string::npos) {
          pos = jstr.find(':', pos);
          if (pos != std::string::npos) {
            info_src_h = static_cast<int>(std::strtol(jstr.c_str() + pos + 1, nullptr, 10));
          }
        }
      }
    }
    auto inferHeight = [&](double cy_val) -> int {
      if (info_src_h >= 16) return info_src_h;
      if (!std::isfinite(cy_val) || cy_val <= 16.0) return 0;
      if (cy_val >= 640.0 && cy_val <= 820.0) return 1440;
      if (cy_val >= 460.0 && cy_val <= 610.0) return 1080;
      if (cy_val >= 310.0 && cy_val <= 410.0) return 720;
      if (cy_val >= 200.0 && cy_val <= 280.0) return 480;
      return std::max(16, static_cast<int>(std::lround(cy_val * 2.0)));
    };
    auto rodriguesRot = [](const Eigen::Vector3d& om_dt, const Eigen::Vector3d& p) -> Eigen::Vector3d {
      const double th = om_dt.norm();
      if (th > 1e-9) {
        const Eigen::Vector3d k = om_dt / th;
        const double s = std::sin(th);
        const double c = std::cos(th);
        return p * c + k.cross(p) * s + k * (k.dot(p) * (1.0 - c));
      }
      return p + om_dt.cross(p);
    };

    const std::string cnn_dir = session_dir + "/laser_cnn";
    const std::string raw_dir = session_dir + "/laser";
    const int max_col = std::max({i_frame, i_ts, i_vio});

    std::string line;
    std::vector<std::string> cols;
    cols.reserve(28);
    std::vector<float> raw_mm;
    raw_mm.reserve(3000);

    while (std::getline(csv, line)) {
      if (line.empty()) continue;
      if (line.back() == '\r') line.pop_back();
      cols.clear();
      size_t start = 0;
      while (start <= line.size()) {
        size_t pos = line.find(',', start);
        if (pos == std::string::npos) {
          cols.emplace_back(line.substr(start));
          break;
        }
        cols.emplace_back(line.substr(start, pos - start));
        start = pos + 1;
      }
      if (static_cast<int>(cols.size()) <= max_col) continue;
      const std::string& pstr = cols[i_vio];
      if (pstr.size() < 20) continue;

      char* endp = nullptr;
      const long fid = std::strtol(cols[i_frame].c_str(), &endp, 10);
      if (endp == cols[i_frame].c_str()) continue;
      const long long ts_ns = std::strtoll(cols[i_ts].c_str(), &endp, 10);
      if (endp == cols[i_ts].c_str() || ts_ns <= 0) continue;

      double m[16];
      {
        const char* p = pstr.c_str();
        int k = 0;
        while (k < 16) {
          while (*p == ' ' || *p == '\t') ++p;
          if (!*p) break;
          char* nxt = nullptr;
          m[k] = std::strtod(p, &nxt);
          if (nxt == p || !std::isfinite(m[k])) break;
          p = nxt;
          ++k;
        }
        if (k < 16) continue;
      }

      char fname[64];
      std::snprintf(fname, sizeof(fname), "/f%05ld.f32", fid);
      std::ifstream ifs;
      if (prefer_cnn_laser) {
        ifs.open(cnn_dir + fname, std::ios::binary | std::ios::ate);
      }
      if (!ifs.is_open()) {
        ifs.open(raw_dir + fname, std::ios::binary | std::ios::ate);
      }
      if (!ifs.is_open()) continue;
      const std::streamoff sz = ifs.tellg();
      if (sz < 12) continue;
      const size_t n_floats = static_cast<size_t>(sz) / sizeof(float);
      const size_t n_pts = n_floats / 3;
      if (n_pts == 0) continue;
      raw_mm.resize(n_pts * 3);
      ifs.seekg(0);
      ifs.read(reinterpret_cast<char*>(raw_mm.data()), static_cast<std::streamsize>(n_pts * 3 * sizeof(float)));
      if (!ifs) continue;

      Eigen::Matrix3d R_cw;
      R_cw << m[0], m[1], m[2],
              m[4], m[5], m[6],
              m[8], m[9], m[10];
      Eigen::Vector3d t_cw(m[3], m[7], m[11]);
      if (!R_cw.allFinite() || !t_cw.allFinite()) continue;

      Eigen::Matrix3d R_wc = R_cw.transpose();
      Eigen::Vector3d p_wc = -R_wc * t_cw;
      const double ts_vio = static_cast<double>(ts_ns) * 1e-9 + wide_to_vio_td_shift_sec;

      if (live_drift_log && !live_drift_log->empty()) {
        const auto live = interpLiveDrift(*live_drift_log, ts_vio);
        const Eigen::Matrix3d R_live = live.rotation();
        R_wc = R_live.transpose() * R_wc;
        p_wc = R_live.transpose() * (p_wc - live.t);
      }

      bool has_rs = false;
      double rs_fy = 0.0, rs_cy = 0.0, rs_skew = 0.0, rs_inv_hm1 = 0.0, rs_hm1 = 0.0;
      Eigen::Vector3d rs_om = Eigen::Vector3d::Zero();
      Eigen::Vector3d rs_vel = Eigen::Vector3d::Zero();
      if (use_override_plane && i_fy >= 0 && i_cy >= 0 && i_skew >= 0 &&
          i_omx >= 0 && i_omy >= 0 && i_omz >= 0 && i_vx >= 0 && i_vy >= 0 && i_vz >= 0) {
        auto parseOptD = [&](int ci, double& dst) -> bool {
          if (ci < 0 || ci >= static_cast<int>(cols.size()) || cols[ci].empty()) return false;
          char* ep = nullptr;
          const double v = std::strtod(cols[ci].c_str(), &ep);
          if (ep == cols[ci].c_str() || !std::isfinite(v)) return false;
          dst = v;
          return true;
        };
        double ox = 0.0, oy = 0.0, oz = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
        if (parseOptD(i_fy, rs_fy) && parseOptD(i_cy, rs_cy) && parseOptD(i_skew, rs_skew) &&
            parseOptD(i_omx, ox) && parseOptD(i_omy, oy) && parseOptD(i_omz, oz) &&
            parseOptD(i_vx, vx) && parseOptD(i_vy, vy) && parseOptD(i_vz, vz) &&
            rs_fy > 10.0 && rs_skew >= 0.0005 && rs_skew <= 0.040) {
          const int fh = inferHeight(rs_cy);
          if (fh >= 16) {
            Eigen::Vector3d om(ox, oy, oz);
            Eigen::Vector3d vl(vx, vy, vz);
            const double wn = om.norm();
            const double vn = vl.norm();
            if (wn >= 1e-4 || vn >= 1e-4) {
              if (wn > 6.0) om *= (6.0 / wn);
              if (vn > 2.5) vl *= (2.5 / vn);
              rs_om = om;
              rs_vel = vl;
              rs_hm1 = static_cast<double>(fh - 1);
              rs_inv_hm1 = 1.0 / rs_hm1;
              has_rs = true;
            }
          }
        }
      }

      SessionLaserFrame sf;
      sf.frame_id = static_cast<int>(fid);
      sf.ts_vio = ts_vio;
      sf.R_wc = R_wc;
      sf.p_wc = p_wc;
      sf.pts_cam_m.reserve(n_pts);
      for (size_t j = 0; j < n_pts; ++j) {
        float x = raw_mm[j * 3 + 0] * 0.001f;
        float y = raw_mm[j * 3 + 1] * 0.001f;
        float z = raw_mm[j * 3 + 2] * 0.001f;
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) || z <= 0.03f) continue;
        if (use_override_plane) {
          if (has_rs) {
            const Eigen::Vector3d p_mid(static_cast<double>(x), static_cast<double>(y), static_cast<double>(z));
            auto rowDt = [&](const Eigen::Vector3d& p_tv) -> double {
              const double v_row = std::clamp(rs_fy * (p_tv.y() / p_tv.z()) + rs_cy, 0.0, rs_hm1);
              return rs_skew * (v_row * rs_inv_hm1 - 0.5);
            };
            double dt = rowDt(p_mid);
            Eigen::Vector3d p_tv = p_mid;
            bool inv_ok = true;
            for (int it = 0; it < 3; ++it) {
              p_tv = rodriguesRot(-rs_om * dt, p_mid - rs_vel * dt);
              if (!p_tv.allFinite() || p_tv.z() <= 0.02) { inv_ok = false; break; }
              dt = rowDt(p_tv);
            }
            if (!inv_ok) continue;
            const double rx = p_tv.x() / p_tv.z();
            const double ry = p_tv.y() / p_tv.z();
            const double denom = pl_nx * rx + pl_ny * ry + pl_nz;
            if (!std::isfinite(denom) || denom <= 0.025) continue;
            const double zn = pl_neg_dm / denom;
            if (!std::isfinite(zn) || zn < 0.04 || zn > 2.40) continue;
            const Eigen::Vector3d p_mid_new =
                rodriguesRot(rs_om * dt, Eigen::Vector3d(rx * zn, ry * zn, zn)) + rs_vel * dt;
            if (!p_mid_new.allFinite()) continue;
            x = static_cast<float>(p_mid_new.x());
            y = static_cast<float>(p_mid_new.y());
            z = static_cast<float>(p_mid_new.z());
          } else {
            const double rx = double(x) / double(z);
            const double ry = double(y) / double(z);
            const double denom = pl_nx * rx + pl_ny * ry + pl_nz;
            if (!std::isfinite(denom) || denom <= 0.025) continue;
            const double zn = pl_neg_dm / denom;
            if (!std::isfinite(zn) || zn < 0.04 || zn > 2.40) continue;
            x = static_cast<float>(rx * zn);
            y = static_cast<float>(ry * zn);
            z = static_cast<float>(zn);
          }
        }
        if (z >= 0.06f && z <= 2.40f) {
          sf.pts_cam_m.emplace_back(x, y, z);
        }
      }
      if (!sf.pts_cam_m.empty()) {
        out.push_back(std::move(sf));
      }
    }

    std::sort(out.begin(), out.end(),
              [](const SessionLaserFrame& a, const SessionLaserFrame& b) { return a.ts_vio < b.ts_vio; });
    return out;
  }

  // ==========================================================================
  // UPGRADE #1: Full-Scan 1:1 640x480 Foreground-Clustered Laser Depth Tagging
  //             for EVERY offline FP16 keypoint across all BA keyframes!
  // ==========================================================================
  static LaserDepthTagStats tagFullScanLaserDepthsForKfs(
      const std::vector<const OfflineGlobalRacoBa::Keyframe*>& kfs,
      const OfflineGlobalRacoBa::Camera& cam,
      const std::vector<Eigen::Matrix3d>& R_cw_cur,
      const std::vector<Eigen::Vector3d>& t_cw_cur,
      const std::vector<SessionLaserFrame>& las_frames_vio,
      double local_time_window_s,
      bool allow_fullscan_fallback,
      std::vector<std::vector<float>>& io_laser_z,
      int req_threads = 0,
      const std::vector<std::vector<float>>* work_un = nullptr) {
    const auto t_start = std::chrono::steady_clock::now();
    LaserDepthTagStats stats;
    const int M = static_cast<int>(kfs.size());
    if (M <= 0 || las_frames_vio.empty() || static_cast<int>(R_cw_cur.size()) < M) return stats;

    // Build sorted SE(3) residual knots mapping W_vio -> current Pass-1 BA frame.
    struct Se3Knot {
      double ts;
      Eigen::Quaterniond q;
      Eigen::Vector3d dt;
    };
    std::vector<Se3Knot> p1_knots;
    p1_knots.reserve((size_t)M);
    for (int i = 0; i < M; ++i) {
      const Eigen::Matrix3d R_wc_cur = R_cw_cur[i].transpose();
      const Eigen::Vector3d p_wc_cur = -R_wc_cur * t_cw_cur[i];
      const Eigen::Matrix3d R_res = R_wc_cur * kfs[i]->R_WC_vio.transpose();
      const Eigen::Vector3d dt_res = p_wc_cur - R_res * kfs[i]->p_CinW_vio;
      Eigen::Quaterniond q(R_res);
      q.normalize();
      if (q.w() < 0.0) q.coeffs() = -q.coeffs();
      p1_knots.push_back({kfs[i]->ts, q, dt_res});
    }
    std::sort(p1_knots.begin(), p1_knots.end(),
              [](const Se3Knot& a, const Se3Knot& b) { return a.ts < b.ts; });

    auto interpP1 = [&](double ts, Eigen::Matrix3d& R_out, Eigen::Vector3d& dt_out) {
      if (p1_knots.size() == 1 || ts <= p1_knots.front().ts) {
        R_out = p1_knots.front().q.toRotationMatrix();
        dt_out = p1_knots.front().dt;
        return;
      }
      if (ts >= p1_knots.back().ts) {
        R_out = p1_knots.back().q.toRotationMatrix();
        dt_out = p1_knots.back().dt;
        return;
      }
      size_t lo = 0, hi = p1_knots.size() - 1;
      while (lo + 1 < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (p1_knots[mid].ts <= ts) lo = mid;
        else hi = mid;
      }
      const auto& a = p1_knots[lo];
      const auto& b = p1_knots[hi];
      const double u = std::clamp((ts - a.ts) / std::max(b.ts - a.ts, 1e-9), 0.0, 1.0);
      Eigen::Quaterniond qb = b.q;
      if (a.q.dot(qb) < 0.0) qb.coeffs() = -qb.coeffs();
      Eigen::Quaterniond q = a.q.slerp(u, qb);
      q.normalize();
      R_out = q.toRotationMatrix();
      dt_out = a.dt + u * (b.dt - a.dt);
    };

    // Transform EVERY laser point (stride=1) into Pass-1 world coordinates once in parallel!
    struct WorldLaserFrame {
      double ts = 0.0;
      std::vector<Eigen::Vector3f> pts_w;
    };
    const int n_las = static_cast<int>(las_frames_vio.size());
    std::vector<WorldLaserFrame> wframes((size_t)n_las);
    const int nthreads = resolveThreads(req_threads);

    auto worker_wpts = [&](int tid) {
      for (int f = tid; f < n_las; f += nthreads) {
        const auto& lf = las_frames_vio[f];
        Eigen::Matrix3d R_r;
        Eigen::Vector3d dt_r;
        interpP1(lf.ts_vio, R_r, dt_r);
        const Eigen::Matrix3d R_w = R_r * lf.R_wc;
        const Eigen::Vector3d p_w = R_r * lf.p_wc + dt_r;
        auto& wf = wframes[f];
        wf.ts = lf.ts_vio;
        wf.pts_w.reserve(lf.pts_cam_m.size());
        for (const auto& pc : lf.pts_cam_m) {
          const Eigen::Vector3d pw = R_w * pc.cast<double>() + p_w;
          wf.pts_w.emplace_back(float(pw.x()), float(pw.y()), float(pw.z()));
        }
      }
    };
    {
      std::vector<std::thread> pool;
      for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_wpts, t);
      for (auto& th : pool) th.join();
    }

    // Full 1:1 640x480 Z-buffer per keyframe (zero stride skipping, zero watering down!).
    const int gridW = (cam.width >= 320 && cam.width <= 1280) ? cam.width : 640;
    const int gridH = (cam.height >= 240 && cam.height <= 960) ? cam.height : 480;
    const double gx_scale = double(gridW) / double(std::max(1, cam.width));
    const double gy_scale = double(gridH) / double(std::max(1, cam.height));

    io_laser_z.resize((size_t)M);
    for (int i = 0; i < M; ++i) {
      const size_t n_obs =
          (work_un && i < static_cast<int>(work_un->size()) && !(*work_un)[i].empty())
              ? ((*work_un)[i].size() / 2)
              : static_cast<size_t>(std::max(0, kfs[i]->n_kp));
      if (io_laser_z[i].size() != n_obs) {
        io_laser_z[i].assign(n_obs, 0.0f);
      }
    }

    struct TlStats { int tot = 0, loc = 0, full = 0, rej = 0; };
    std::vector<TlStats> tl_stats((size_t)nthreads);

    auto worker_kfs = [&](int tid) {
      // Flat compact per-cell buffers (pre-allocated once per thread, ~12 MB peak per thread).
      const size_t ncells = static_cast<size_t>(gridW * gridH);
      std::vector<std::vector<float>> loc_cells(ncells);
      std::vector<std::vector<float>> all_cells(allow_fullscan_fallback ? ncells : 0);
      std::vector<size_t> touched_loc;
      std::vector<size_t> touched_all;
      touched_loc.reserve(32768);
      touched_all.reserve(65536);
      std::vector<float> buf;
      buf.reserve(256);

      auto query_grid = [&](const std::vector<std::vector<float>>& grid,
                            float u, float v, int min_hits, float& z_out, bool& edge_rej) -> bool {
        const int gx0 = static_cast<int>(std::lround((double(u) + 0.5) * gx_scale - 0.5));
        const int gy0 = static_cast<int>(std::lround((double(v) + 0.5) * gy_scale - 0.5));
        buf.clear();
        for (int dy = -3; dy <= 3; ++dy) {
          const int gy = gy0 + dy;
          if (gy < 0 || gy >= gridH) continue;
          for (int dx = -3; dx <= 3; ++dx) {
            const int gx = gx0 + dx;
            if (gx < 0 || gx >= gridW) continue;
            const auto& cell = grid[static_cast<size_t>(gy * gridW + gx)];
            for (float zv : cell) buf.push_back(zv);
          }
        }
        if (static_cast<int>(buf.size()) < min_hits) return false;
        std::sort(buf.begin(), buf.end());
        const float z_p10 = buf[buf.size() / 10];
        const float z_p90 = buf[(buf.size() * 9) / 10];
        if (z_p90 - z_p10 > 0.010f) {
          edge_rej = true;
          return false;
        }
        const float z_q25 = buf[buf.size() / 4];
        const float z_q75 = buf[(buf.size() * 3) / 4];
        if (z_q75 - z_q25 > 0.0055f) {
          edge_rej = true;
          return false;
        }
        // Unbiased full-patch median once single-surface consistency (p90-p10 <= 10 mm) is verified:
        // avoids the -1.0..-1.5 mm near-Z bias caused by chopping sloped walls at z_p10 + 6 mm.
        z_out = buf[buf.size() / 2];
        return true;
      };

      for (int i = tid; i < M; i += nthreads) {
        const auto& kf = *kfs[i];
        const bool has_work_un =
            (work_un && i < static_cast<int>(work_un->size()) && !(*work_un)[i].empty());
        const int n_obs = has_work_un
                              ? static_cast<int>((*work_un)[i].size() / 2)
                              : kf.n_kp;
        tl_stats[tid].tot += n_obs;
        if (n_obs <= 0 || (!has_work_un && kf.kp.size() < static_cast<size_t>(n_obs) * 2)) continue;

        for (size_t idx : touched_loc) loc_cells[idx].clear();
        touched_loc.clear();
        if (allow_fullscan_fallback) {
          for (size_t idx : touched_all) all_cells[idx].clear();
          touched_all.clear();
        }

        const auto kf_cam = cam.withFocusCorrection(
            kf.cam0_fx_sc, kf.cam0_fy_sc, kf.cam0_dcx, kf.cam0_dcy);
        const Eigen::Matrix3d& R_cw = R_cw_cur[i];
        const Eigen::Vector3d& t_cw = t_cw_cur[i];
        const double t_kf = kf.ts;

        for (const auto& wf : wframes) {
          const bool is_local = (std::fabs(wf.ts - t_kf) <= local_time_window_s);
          if (!is_local && !allow_fullscan_fallback) continue;
          for (const auto& pwf : wf.pts_w) {
            const Eigen::Vector3d pc = R_cw * pwf.cast<double>() + t_cw;
            if (pc.z() < 0.08 || pc.z() > 2.20) continue;
            const double xn = pc.x() / pc.z();
            const double yn = pc.y() / pc.z();
            if (xn * xn + yn * yn > 4.0) continue;  // Guard against Brown-Conrady polynomial fold-back
            const Eigen::Vector2d uv = kf_cam.projectNormalized(xn, yn);
            const int gx = static_cast<int>(std::lround((uv.x() + 0.5) * gx_scale - 0.5));
            const int gy = static_cast<int>(std::lround((uv.y() + 0.5) * gy_scale - 0.5));
            if (gx < 0 || gx >= gridW || gy < 0 || gy >= gridH) continue;
            const size_t idx = static_cast<size_t>(gy * gridW + gx);
            if (is_local) {
              if (loc_cells[idx].empty()) touched_loc.push_back(idx);
              if (loc_cells[idx].size() < 48) loc_cells[idx].push_back(float(pc.z()));
            }
            if (allow_fullscan_fallback) {
              if (all_cells[idx].empty()) touched_all.push_back(idx);
              if (all_cells[idx].size() < 64) all_cells[idx].push_back(float(pc.z()));
            }
          }
        }

        auto& out_z = io_laser_z[i];
        if (static_cast<int>(out_z.size()) != n_obs) out_z.assign((size_t)n_obs, 0.0f);
        else std::fill(out_z.begin(), out_z.end(), 0.0f);
        for (int k = 0; k < n_obs; ++k) {
          float u = 0.0f, v = 0.0f;
          if (has_work_un) {
            const double ux = double((*work_un)[i][(size_t)k * 2 + 0]);
            const double uy = double((*work_un)[i][(size_t)k * 2 + 1]);
            if (!std::isfinite(ux) || !std::isfinite(uy) || ux * ux + uy * uy > 4.0) continue;
            const Eigen::Vector2d uv = kf_cam.projectNormalized(ux, uy);
            u = float(uv.x());
            v = float(uv.y());
          } else {
            u = kf.kp[(size_t)k * 2 + 0];
            v = kf.kp[(size_t)k * 2 + 1];
          }
          float z_est = 0.0f;
          bool edge_rej = false;
          if (query_grid(loc_cells, u, v, 3, z_est, edge_rej)) {
            out_z[k] = z_est;
            ++tl_stats[tid].loc;
          } else if (!edge_rej && allow_fullscan_fallback &&
                     query_grid(all_cells, u, v, 6, z_est, edge_rej)) {
            out_z[k] = z_est;
            ++tl_stats[tid].full;
          } else if (edge_rej) {
            ++tl_stats[tid].rej;
          }
        }
      }
    };
    {
      std::vector<std::thread> pool;
      for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_kfs, t);
      for (auto& th : pool) th.join();
    }

    for (const auto& s : tl_stats) {
      stats.total_kp += s.tot;
      stats.local_tagged += s.loc;
      stats.fullscan_tagged += s.full;
      stats.edge_rejected += s.rej;
    }
    stats.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    return stats;
  }

  // ==========================================================================
  // UPGRADE #2: 2-Stage Coarse -> Fine Cross-Sweep Laser Point-to-Plane
  //             6-DoF Trajectory Refinement (IEEE FP64 SimplicialLDLT)
  // ==========================================================================
  static P2PlResult runTwoStageCrossSweepP2Pl(
      const std::vector<SessionLaserFrame>& init_frames,
      int req_threads = 0) {
    const auto t_start = std::chrono::steady_clock::now();
    P2PlResult res;
    res.frames_loaded = static_cast<int>(init_frames.size());
    for (const auto& f : init_frames) res.raw_points += f.pts_cam_m.size();
    if (init_frames.size() < 25 || res.raw_points < 2000) {
      res.reject_reason = "insufficient_laser_frames";
      return res;
    }
    const double span = init_frames.back().ts_vio - init_frames.front().ts_vio;
    if (span < 5.0) {
      res.reject_reason = "scan_span_too_short";
      return res;
    }

    const int nthreads = resolveThreads(req_threads);

    // Neutral stage-independent cross-sweep evaluator: exact same voxel, radius, normal gate,
    // and pairing rule for init_frames, frames_a, and frames_b (zero metric shrinkage bias!).
    const NeutralGapEval ev_init = evalNeutralCrossSweep(init_frames, nthreads);
    res.init_p2pl_med_mm = ev_init.med_mm;
    if (ev_init.matched < 100 || !std::isfinite(ev_init.med_mm)) {
      res.reject_reason = "insufficient_cross_sweep_overlap";
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_start).count();
      return res;
    }

    // Stage A (Coarse pull-in: 4.5 mm surfels, 0.50 s knots, pulls in 2-5 mm sweep splits).
    P2PlStageOptions opt_a;
    opt_a.knot_dt_s = 0.50;
    opt_a.chunk_dt_s = 0.70;
    opt_a.surfel_voxel_m = 0.0045;
    opt_a.min_time_gap_s = 4.0;
    opt_a.search_radius_m = 0.0055;
    opt_a.normal_min_dot = 0.88;
    opt_a.cauchy_delta_m = 0.0006;
    opt_a.sigma_p2pl_m = 0.00035;
    opt_a.sigma_vis_t_m = 0.0050;
    opt_a.sigma_vis_r_deg = 0.75;
    opt_a.sigma_grav_deg = 0.35;
    opt_a.sigma_odom_t_m = 0.00045;
    opt_a.sigma_odom_r_deg = 0.08;
    opt_a.outer_iters = 5;
    opt_a.inner_iters = 3;
    opt_a.num_threads = nthreads;

    std::vector<SessionLaserFrame> frames_a = init_frames;
    StageOut st_a = runSingleStageP2Pl(frames_a, opt_a);
    res.surfels_a = st_a.surfels;
    res.pairs_a = st_a.pairs;
    const NeutralGapEval ev_a = evalNeutralCrossSweep(frames_a, nthreads);
    res.mid_p2pl_med_mm = ev_a.med_mm;
    if (st_a.pairs < 250 || !std::isfinite(ev_a.med_mm)) {
      res.reject_reason = "insufficient_cross_sweep_overlap";
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_start).count();
      return res;
    }

    // Stage B (Fine metrology lock: fresh 3.0 mm surfels, 0.35 s knots, 0.25 mm Cauchy).
    P2PlStageOptions opt_b;
    opt_b.knot_dt_s = 0.35;
    opt_b.chunk_dt_s = 0.50;
    opt_b.surfel_voxel_m = 0.0030;
    opt_b.min_time_gap_s = 4.0;
    opt_b.search_radius_m = 0.0032;
    opt_b.normal_min_dot = 0.90;
    opt_b.cauchy_delta_m = 0.00025;
    opt_b.sigma_p2pl_m = 0.00022;
    opt_b.sigma_vis_t_m = 0.0030;
    opt_b.sigma_vis_r_deg = 0.45;
    opt_b.sigma_grav_deg = 0.25;
    opt_b.sigma_odom_t_m = 0.00030;
    opt_b.sigma_odom_r_deg = 0.05;
    opt_b.outer_iters = 6;
    opt_b.inner_iters = 3;
    opt_b.num_threads = nthreads;

    const int min_matched = static_cast<int>(ev_init.matched * 0.85);
    const bool a_ok = (ev_a.matched >= min_matched && ev_a.med_mm <= ev_init.med_mm * 1.02);
    std::vector<SessionLaserFrame> frames_b = a_ok ? frames_a : init_frames;
    StageOut st_b = runSingleStageP2Pl(frames_b, opt_b);
    res.surfels_b = st_b.surfels;
    res.pairs_b = st_b.pairs;
    const NeutralGapEval ev_b = evalNeutralCrossSweep(frames_b, nthreads);

    const bool b_ok = (st_b.pairs >= 150 && std::isfinite(ev_b.med_mm) && ev_b.matched >= min_matched);
    const bool use_b = b_ok && (!a_ok || ev_b.med_mm <= ev_a.med_mm * 1.01);
    std::vector<SessionLaserFrame> final_frames = use_b ? frames_b : frames_a;
    const NeutralGapEval ev_final = use_b ? ev_b : ev_a;
    res.final_p2pl_med_mm = ev_final.med_mm;

    // Remove global rigid drift of final_frames relative to init_frames (exact Euclidean gauge
    // invariance: zero effect on internal laser cloud geometry, keeps Pre-Scan HD photos locked!).
    {
      Eigen::Vector3d c_init = Eigen::Vector3d::Zero();
      Eigen::Vector3d c_fin = Eigen::Vector3d::Zero();
      Eigen::Matrix3d R_sum = Eigen::Matrix3d::Zero();
      const size_t nf = init_frames.size();
      for (size_t i = 0; i < nf; ++i) {
        c_init += init_frames[i].p_wc;
        c_fin += final_frames[i].p_wc;
        R_sum += init_frames[i].R_wc * final_frames[i].R_wc.transpose();
      }
      c_init /= double(nf);
      c_fin /= double(nf);
      Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_sum, Eigen::ComputeFullU | Eigen::ComputeFullV);
      Eigen::Matrix3d R_g = svd.matrixU() * svd.matrixV().transpose();
      if (R_g.determinant() < 0.0) {
        Eigen::Matrix3d U = svd.matrixU();
        U.col(2) *= -1.0;
        R_g = U * svd.matrixV().transpose();
      }
      const Eigen::Vector3d t_g = c_init - R_g * c_fin;
      if (R_g.allFinite() && t_g.allFinite()) {
        for (auto& ff : final_frames) {
          ff.R_wc = R_g * ff.R_wc;
          ff.p_wc = R_g * ff.p_wc + t_g;
        }
      }
    }

    // Build exact composed world-frame SE(3) residual knots mapping init_frames -> final_frames
    // sampled evenly at Stage B's 0.35 s knot timestamps (deduplicated for scan pauses!).
    const double t0 = init_frames.front().ts_vio;
    const double t1 = init_frames.back().ts_vio;
    const int K_grid = std::max(8, static_cast<int>(std::ceil((t1 - t0) / 0.35)) + 1);
    res.deltas_6dof.reserve((size_t)(K_grid + 8) * 8);

    // Camera-center-pivoted leading and trailing 0.35 s feather knots back to Identity so both
    // Pre-Scan HD photos (ts < t0) AND post-laser HD photos (ts > t1) stay locked to Visual-BA
    // poses with zero world-origin lever-arm swing across the boundary transitions.
    auto pushKnot = [&](double ts_k, const Eigen::Matrix3d& R_res, const Eigen::Vector3d& dt_res) {
      Eigen::Quaterniond q(R_res);
      q.normalize();
      if (q.w() < 0.0) q.coeffs() = -q.coeffs();
      res.deltas_6dof.push_back(ts_k);
      res.deltas_6dof.push_back(q.w());
      res.deltas_6dof.push_back(q.x());
      res.deltas_6dof.push_back(q.y());
      res.deltas_6dof.push_back(q.z());
      res.deltas_6dof.push_back(dt_res.x());
      res.deltas_6dof.push_back(dt_res.y());
      res.deltas_6dof.push_back(dt_res.z());
    };
    auto pushCameraPivotedFeather = [&](double ts_k, double u,
                                        const Eigen::Vector3d& rot_vec,
                                        const Eigen::Vector3d& p_init,
                                        const Eigen::Vector3d& p_fin) {
      const Eigen::Matrix3d R_u = so3Exp(u * rot_vec);
      const Eigen::Vector3d dt_u = u * (p_fin - p_init) + (Eigen::Matrix3d::Identity() - R_u) * p_init;
      pushKnot(ts_k, R_u, dt_u);
    };
    const Eigen::Matrix3d R_res_0 = final_frames.front().R_wc * init_frames.front().R_wc.transpose();
    const Eigen::Vector3d rv_0 = so3Log(R_res_0);
    pushKnot(t0 - 0.35, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    pushCameraPivotedFeather(t0 - 0.23, 1.0 / 3.0, rv_0, init_frames.front().p_wc, final_frames.front().p_wc);
    pushCameraPivotedFeather(t0 - 0.11, 2.0 / 3.0, rv_0, init_frames.front().p_wc, final_frames.front().p_wc);

    double sum_sh = 0.0, max_sh = 0.0, max_rot = 0.0, max_tilt = 0.0;
    int prev_best = -1;
    int unique_k = 0;
    for (int k = 0; k < K_grid; ++k) {
      const double tk = t0 + ((t1 - t0) * double(k)) / double(K_grid - 1);
      int lo = 0, hi = static_cast<int>(init_frames.size()) - 1;
      while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (init_frames[mid].ts_vio <= tk) lo = mid;
        else hi = mid;
      }
      const int best = (std::fabs(init_frames[lo].ts_vio - tk) <= std::fabs(init_frames[hi].ts_vio - tk)) ? lo : hi;
      if (best == prev_best) continue;
      prev_best = best;
      ++unique_k;
      const Eigen::Matrix3d R_res = final_frames[best].R_wc * init_frames[best].R_wc.transpose();
      const Eigen::Vector3d dt_res = final_frames[best].p_wc - R_res * init_frames[best].p_wc;
      const Eigen::Vector3d rv = so3Log(R_res);
      const double sh_mm = (final_frames[best].p_wc - init_frames[best].p_wc).norm() * 1000.0;
      const double rd = rv.norm() * 180.0 / M_PI;
      const double td = std::hypot(rv.x(), rv.y()) * 180.0 / M_PI;
      sum_sh += sh_mm;
      max_sh = std::max(max_sh, sh_mm);
      max_rot = std::max(max_rot, rd);
      max_tilt = std::max(max_tilt, td);
      pushKnot(init_frames[best].ts_vio, R_res, dt_res);
    }
    const Eigen::Matrix3d R_res_1 = final_frames.back().R_wc * init_frames.back().R_wc.transpose();
    const Eigen::Vector3d rv_1 = so3Log(R_res_1);
    pushCameraPivotedFeather(t1 + 0.11, 2.0 / 3.0, rv_1, init_frames.back().p_wc, final_frames.back().p_wc);
    pushCameraPivotedFeather(t1 + 0.23, 1.0 / 3.0, rv_1, init_frames.back().p_wc, final_frames.back().p_wc);
    pushKnot(t1 + 0.35, Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero());
    res.knots = unique_k;
    res.mean_shift_mm = sum_sh / double(std::max(1, unique_k));
    res.max_shift_mm = max_sh;
    res.max_rot_deg = max_rot;
    res.max_tilt_deg = max_tilt;
    res.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();

    // Strict physical safety rails: reject if neutral residual did not genuinely improve
    // (both >= 2% relative AND >= 25 um physical reduction), lost >15% of cross-sweep overlap,
    // or exceeded drift bounds.
    if (!std::isfinite(res.final_p2pl_med_mm) || !std::isfinite(res.init_p2pl_med_mm) ||
        ev_final.matched < min_matched ||
        res.final_p2pl_med_mm >= res.init_p2pl_med_mm * 0.98 ||
        (res.init_p2pl_med_mm - res.final_p2pl_med_mm) < 0.025) {
      res.reject_reason = "residual_did_not_improve";
      res.deltas_6dof.clear();
    } else if (res.max_shift_mm > 22.0 || res.max_rot_deg > 4.0 || res.max_tilt_deg > 3.0) {
      res.reject_reason = "pose_shift_out_of_bounds";
      res.deltas_6dof.clear();
    } else {
      res.accepted = true;
      res.reject_reason = "ok";
    }

    char sbuf[256];
    if (res.accepted) {
      std::snprintf(
          sbuf, sizeof(sbuf),
          "Cross-Sweep Laser P2Pl: %.2f->%.2f mm (%d/%d pairs, %d knots, max %.1f mm/%.2f deg, %.1f s)",
          res.init_p2pl_med_mm, res.final_p2pl_med_mm,
          res.pairs_a, res.pairs_b, res.knots,
          res.max_shift_mm, res.max_rot_deg, res.elapsed_ms * 0.001);
    } else {
      std::snprintf(
          sbuf, sizeof(sbuf),
          "Cross-Sweep Laser P2Pl skipped (%s: %.2f->%.2f mm, %d pairs)",
          res.reject_reason.c_str(), res.init_p2pl_med_mm, res.final_p2pl_med_mm, res.pairs_a);
    }
    res.summary = sbuf;

    char jbuf[768];
    std::snprintf(
        jbuf, sizeof(jbuf),
        "{\"accepted\":%s,\"reason\":\"%s\",\"frames\":%d,\"raw_points\":%zu,"
        "\"knots\":%d,\"surfels_a\":%d,\"pairs_a\":%d,\"surfels_b\":%d,\"pairs_b\":%d,"
        "\"init_p2pl_med_mm\":%.4f,\"mid_p2pl_med_mm\":%.4f,\"final_p2pl_med_mm\":%.4f,"
        "\"mean_shift_mm\":%.3f,\"max_shift_mm\":%.3f,\"max_rot_deg\":%.3f,"
        "\"max_tilt_deg\":%.3f,\"elapsed_ms\":%.1f}",
        res.accepted ? "true" : "false", res.reject_reason.c_str(),
        res.frames_loaded, res.raw_points, res.knots,
        res.surfels_a, res.pairs_a, res.surfels_b, res.pairs_b,
        res.init_p2pl_med_mm, res.mid_p2pl_med_mm, res.final_p2pl_med_mm,
        res.mean_shift_mm, res.max_shift_mm, res.max_rot_deg, res.max_tilt_deg,
        res.elapsed_ms);
    res.json_report = jbuf;
    return res;
  }

private:
  struct StageOut {
    int surfels = 0;
    int pairs = 0;
    double init_med_mm = 0.0;
    double final_med_mm = 0.0;
  };

  struct NeutralGapEval {
    double med_mm = std::numeric_limits<double>::quiet_NaN();
    int matched = 0;
  };

  struct Surfel {
    int chunk_id = 0;
    double ts = 0.0;
    Eigen::Vector3d p_w0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_w0 = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_w = Eigen::Vector3d::UnitZ();
    int k_lo = 0, k_hi = 0;
    double alpha = 0.0;
    float weight = 1.0f;
  };

  struct KnotPose {
    double ts = 0.0;
    Eigen::Matrix3d R0 = Eigen::Matrix3d::Identity();
    Eigen::Vector3d c0 = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
  };

  static Eigen::Matrix3d rotZ(double yaw) {
    const double c = std::cos(yaw), s = std::sin(yaw);
    Eigen::Matrix3d R;
    R << c, -s, 0.0,
         s,  c, 0.0,
         0.0, 0.0, 1.0;
    return R;
  }

  static OfflineGlobalRacoBa::LiveDriftKnot interpLiveDrift(
      const std::vector<OfflineGlobalRacoBa::LiveDriftKnot>& log, double ts) {
    OfflineGlobalRacoBa::LiveDriftKnot out;
    out.ts = ts;
    if (log.empty() || ts <= log.front().ts) return out;
    if (ts >= log.back().ts) {
      out.yaw = log.back().yaw;
      out.t = log.back().t;
      out.q = log.back().q;
      out.has_rot6 = log.back().has_rot6;
      return out;
    }
    size_t lo = 0, hi = log.size() - 1;
    while (lo + 1 < hi) {
      const size_t mid = (lo + hi) >> 1;
      if (log[mid].ts <= ts) lo = mid;
      else hi = mid;
    }
    const auto& a = log[lo];
    const auto& b = log[hi];
    const double span = b.ts - a.ts;
    if (span <= 1e-9) {
      out.yaw = a.yaw;
      out.t = a.t;
      out.q = a.q;
      out.has_rot6 = a.has_rot6;
      return out;
    }
    const double u = std::clamp((ts - a.ts) / span, 0.0, 1.0);
    double dy = b.yaw - a.yaw;
    while (dy > M_PI) dy -= 2.0 * M_PI;
    while (dy < -M_PI) dy += 2.0 * M_PI;
    out.yaw = a.yaw + u * dy;
    out.t = a.t + u * (b.t - a.t);
    if (a.has_rot6 || b.has_rot6) {
      Eigen::Quaterniond qa = a.has_rot6 ? a.q.normalized() : Eigen::Quaterniond(rotZ(a.yaw));
      Eigen::Quaterniond qb = b.has_rot6 ? b.q.normalized() : Eigen::Quaterniond(rotZ(b.yaw));
      if (qa.dot(qb) < 0.0) qb.coeffs() = -qb.coeffs();
      out.q = qa.slerp(u, qb).normalized();
      if (out.q.w() < 0.0) out.q.coeffs() = -out.q.coeffs();
      out.has_rot6 = true;
    }
    return out;
  }

  static Eigen::Matrix3d skew3(const Eigen::Vector3d& v) {
    Eigen::Matrix3d S;
    S << 0.0, -v.z(), v.y(),
         v.z(), 0.0, -v.x(),
        -v.y(), v.x(), 0.0;
    return S;
  }

  static Eigen::Matrix3d so3Exp(const Eigen::Vector3d& w) {
    const double th = w.norm();
    if (th < 1e-10) return Eigen::Matrix3d::Identity() + skew3(w);
    const Eigen::Matrix3d K = skew3(w / th);
    return Eigen::Matrix3d::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
  }

  static Eigen::Vector3d so3Log(const Eigen::Matrix3d& R) {
    const double tr = std::clamp(0.5 * (R.trace() - 1.0), -1.0, 1.0);
    const double th = std::acos(tr);
    if (th < 1e-10) {
      return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
    }
    return (th / (2.0 * std::sin(th))) *
           Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }

  static int64_t hashVoxel3(int64_t ix, int64_t iy, int64_t iz) {
    const int64_t bias = (1LL << 20);
    const uint64_t ux = static_cast<uint64_t>(ix + bias) & 0x1FFFFFULL;
    const uint64_t uy = static_cast<uint64_t>(iy + bias) & 0x1FFFFFULL;
    const uint64_t uz = static_cast<uint64_t>(iz + bias) & 0x1FFFFFULL;
    return static_cast<int64_t>((ux << 42) | (uy << 21) | uz);
  }

  static int normalDirBin26(const Eigen::Vector3d& n) {
    auto q = [](double v) -> int { return (v < -0.35) ? 0 : ((v > 0.35) ? 2 : 1); };
    return q(n.x()) * 9 + q(n.y()) * 3 + q(n.z());
  }

  static void evalKnotResidual(const KnotPose& k, Eigen::Quaterniond& q_res, Eigen::Vector3d& dt_res) {
    const Eigen::Matrix3d R_res = k.R * k.R0.transpose();
    q_res = Eigen::Quaterniond(R_res);
    q_res.normalize();
    if (q_res.w() < 0.0) q_res.coeffs() = -q_res.coeffs();
    dt_res = k.c - R_res * k.c0;
  }

  static void interpKnotResidual(
      const std::vector<KnotPose>& knots,
      const std::vector<Eigen::Quaterniond>& q_res,
      const std::vector<Eigen::Vector3d>& dt_res,
      double ts,
      int& k_lo, int& k_hi, double& alpha,
      Eigen::Matrix3d& R_out, Eigen::Vector3d& dt_out) {
    const int K = static_cast<int>(knots.size());
    if (ts <= knots[0].ts || K == 1) {
      k_lo = 0; k_hi = 0; alpha = 0.0;
      R_out = q_res[0].toRotationMatrix();
      dt_out = dt_res[0];
      return;
    }
    if (ts >= knots[K - 1].ts) {
      k_lo = K - 1; k_hi = K - 1; alpha = 0.0;
      R_out = q_res[K - 1].toRotationMatrix();
      dt_out = dt_res[K - 1];
      return;
    }
    int lo = 0, hi = K - 1;
    while (lo + 1 < hi) {
      int mid = (lo + hi) >> 1;
      if (knots[mid].ts <= ts) lo = mid;
      else hi = mid;
    }
    k_lo = lo; k_hi = hi;
    alpha = std::clamp((ts - knots[lo].ts) / std::max(knots[hi].ts - knots[lo].ts, 1e-9), 0.0, 1.0);
    Eigen::Quaterniond q = q_res[lo].slerp(alpha, q_res[hi]);
    q.normalize();
    R_out = q.toRotationMatrix();
    dt_out = (1.0 - alpha) * dt_res[lo] + alpha * dt_res[hi];
  }

  static std::vector<Surfel> extractChunkSurfels(
      const std::vector<SessionLaserFrame>& frames,
      double chunk_dt_s,
      double surfel_voxel_m,
      int nthreads) {
    const int num_frames = static_cast<int>(frames.size());
    struct ChunkSpan { int cid; int f0; int f1; };
    std::vector<ChunkSpan> chunks;
    {
      int cid = 0, f0 = 0;
      while (f0 < num_frames) {
        const double tc0 = frames[f0].ts_vio;
        int f1 = f0;
        while (f1 < num_frames && (frames[f1].ts_vio - tc0) < chunk_dt_s) ++f1;
        if (f1 == f0) ++f1;
        chunks.push_back({cid++, f0, f1});
        f0 = f1;
      }
    }

    const double inv_vox = 1.0 / std::max(surfel_voxel_m, 0.002);
    const double min_l1 = std::pow(surfel_voxel_m * 0.14, 2);
    std::vector<std::vector<Surfel>> tl_surfels((size_t)nthreads);

    auto worker_chunks = [&](int tid) {
      struct VoxelAccum {
        std::vector<Eigen::Vector3d> pts;
        Eigen::Vector3d cam_sum = Eigen::Vector3d::Zero();
        double ts_sum = 0.0;
        int first_f = -1, last_f = -1;
      };
      auto& out_s = tl_surfels[tid];
      std::unordered_map<int64_t, VoxelAccum> vox_map;
      vox_map.reserve(1024);

      for (size_t ci = (size_t)tid; ci < chunks.size(); ci += (size_t)nthreads) {
        vox_map.clear();
        const auto& ch = chunks[ci];
        for (int f = ch.f0; f < ch.f1; ++f) {
          const auto& lf = frames[f];
          for (const auto& pc : lf.pts_cam_m) {
            if (pc.z() < 0.08f || pc.z() > 1.80f) continue;
            const Eigen::Vector3d pw = lf.R_wc * pc.cast<double>() + lf.p_wc;
            const int64_t ix = static_cast<int64_t>(std::floor(pw.x() * inv_vox));
            const int64_t iy = static_cast<int64_t>(std::floor(pw.y() * inv_vox));
            const int64_t iz = static_cast<int64_t>(std::floor(pw.z() * inv_vox));
            auto& acc = vox_map[hashVoxel3(ix, iy, iz)];
            if (acc.pts.size() < 200) {
              acc.pts.push_back(pw);
              acc.cam_sum += lf.p_wc;
              acc.ts_sum += lf.ts_vio;
              if (acc.first_f < 0) acc.first_f = f;
              acc.last_f = f;
            }
          }
        }
        for (const auto& kv : vox_map) {
          const auto& acc = kv.second;
          const int cnt = static_cast<int>(acc.pts.size());
          if (cnt < 8 || acc.last_f - acc.first_f < 2) continue;
          Eigen::Vector3d mu = Eigen::Vector3d::Zero();
          for (const auto& p : acc.pts) mu += p;
          mu /= double(cnt);
          Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
          for (const auto& p : acc.pts) {
            const Eigen::Vector3d d = p - mu;
            cov += d * d.transpose();
          }
          cov /= double(cnt);
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
          if (es.info() != Eigen::Success) continue;
          const Eigen::Vector3d ev = es.eigenvalues().cwiseMax(0.0);
          if (ev[1] < min_l1 || ev[0] > 0.08 * ev[1] || ev[0] > 2.5e-7) continue;
          Eigen::Vector3d n = es.eigenvectors().col(0);
          const Eigen::Vector3d cam_mean = acc.cam_sum / double(cnt);
          if (n.dot(cam_mean - mu) < 0.0) n = -n;
          n.normalize();

          Surfel s;
          s.chunk_id = ch.cid;
          s.ts = acc.ts_sum / double(cnt);
          s.p_w0 = mu; s.n_w0 = n;
          s.p_w = mu; s.n_w = n;
          s.weight = std::min(2.0f, std::sqrt(float(cnt) / 12.0f));
          out_s.push_back(s);
        }
      }
    };
    {
      std::vector<std::thread> pool;
      for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_chunks, t);
      for (auto& th : pool) th.join();
    }

    std::vector<Surfel> surfels;
    size_t tot_s = 0;
    for (const auto& v : tl_surfels) tot_s += v.size();
    surfels.reserve(tot_s);
    for (auto& v : tl_surfels) {
      surfels.insert(surfels.end(), v.begin(), v.end());
      v.clear();
    }
    return surfels;
  }

  static NeutralGapEval evalSurfelsCrossSweep(
      const std::vector<Surfel>& surfels,
      double min_time_gap_s,
      double normal_min_dot,
      double r_search,
      double n_gate,
      int nthreads) {
    NeutralGapEval out;
    if (surfels.size() < 20) return out;
    const double r_s2 = r_search * r_search;
    const double inv_c = 1.0 / std::max(r_search, 0.004);
    std::unordered_map<int64_t, std::vector<int>> grid;
    grid.reserve(surfels.size());
    for (int i = 0; i < (int)surfels.size(); ++i) {
      const auto& p = surfels[i].p_w;
      grid[hashVoxel3((int64_t)std::floor(p.x() * inv_c),
                      (int64_t)std::floor(p.y() * inv_c),
                      (int64_t)std::floor(p.z() * inv_c))].push_back(i);
    }
    std::vector<std::vector<double>> tl_r((size_t)nthreads);
    auto worker = [&](int tid) {
      auto& rv = tl_r[tid];
      rv.reserve(surfels.size() / std::max(1, nthreads) + 16);
      for (int i = tid; i < (int)surfels.size(); i += nthreads) {
        const auto& sa = surfels[i];
        const int64_t ix0 = (int64_t)std::floor(sa.p_w.x() * inv_c);
        const int64_t iy0 = (int64_t)std::floor(sa.p_w.y() * inv_c);
        const int64_t iz0 = (int64_t)std::floor(sa.p_w.z() * inv_c);
        double best_d2 = r_s2, best_r = -1.0;
        for (int dz = -1; dz <= 1; ++dz) {
          for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
              auto it = grid.find(hashVoxel3(ix0 + dx, iy0 + dy, iz0 + dz));
              if (it == grid.end()) continue;
              for (int j : it->second) {
                const auto& sb = surfels[j];
                if (sb.ts - sa.ts < min_time_gap_s) continue;
                if (sa.n_w.dot(sb.n_w) < normal_min_dot) continue;
                const Eigen::Vector3d diff = sa.p_w - sb.p_w;
                const double d2 = diff.squaredNorm();
                if (d2 >= best_d2) continue;
                const double rn = std::fabs((sa.n_w + sb.n_w).normalized().dot(diff));
                if (rn > n_gate) continue;
                best_d2 = d2;
                best_r = rn * 1000.0;
              }
            }
          }
        }
        if (best_r >= 0.0) rv.push_back(best_r);
      }
    };
    {
      std::vector<std::thread> pool;
      for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker, t);
      for (auto& th : pool) th.join();
    }
    std::vector<double> all_r;
    size_t tot = 0;
    for (const auto& v : tl_r) tot += v.size();
    all_r.reserve(tot);
    for (const auto& v : tl_r) all_r.insert(all_r.end(), v.begin(), v.end());
    out.matched = static_cast<int>(all_r.size());
    if (!all_r.empty()) {
      std::nth_element(all_r.begin(), all_r.begin() + all_r.size() / 2, all_r.end());
      out.med_mm = all_r[all_r.size() / 2];
    }
    return out;
  }

  static NeutralGapEval evalNeutralCrossSweep(
      const std::vector<SessionLaserFrame>& frames,
      int nthreads) {
    const auto surfels = extractChunkSurfels(frames, 0.60, 0.0035, nthreads);
    return evalSurfelsCrossSweep(surfels, 4.0, 0.88, 0.0060, 0.0050, nthreads);
  }

  static StageOut runSingleStageP2Pl(
      std::vector<SessionLaserFrame>& frames,
      const P2PlStageOptions& opt) {
    StageOut sout;
    const int num_frames = static_cast<int>(frames.size());
    const int nthreads = resolveThreads(opt.num_threads);
    const double t0 = frames.front().ts_vio;
    const double t1 = frames.back().ts_vio;
    const double span = std::max(t1 - t0, 1e-3);
    const int K_grid = std::clamp(static_cast<int>(std::ceil(span / std::max(opt.knot_dt_s, 0.1))) + 1, 8, 600);

    // Deduplicate knots snapped to identical laser frames across scan pauses,
    // anchoring endpoints strictly at frames[0] and frames[num_frames - 1].
    std::vector<KnotPose> knots;
    knots.reserve((size_t)K_grid);
    int prev_best = -1;
    for (int k = 0; k < K_grid; ++k) {
      const double tk = t0 + (span * double(k)) / double(K_grid - 1);
      int best = 0;
      if (k == 0) {
        best = 0;
      } else if (k == K_grid - 1) {
        best = num_frames - 1;
      } else {
        int lo = 0, hi = num_frames - 1;
        while (lo + 1 < hi) {
          int mid = (lo + hi) >> 1;
          if (frames[mid].ts_vio <= tk) lo = mid;
          else hi = mid;
        }
        best = (std::fabs(frames[lo].ts_vio - tk) <= std::fabs(frames[hi].ts_vio - tk)) ? lo : hi;
      }
      if (best == prev_best) continue;
      prev_best = best;
      KnotPose kp;
      kp.ts = frames[best].ts_vio;
      kp.R0 = frames[best].R_wc;
      kp.c0 = frames[best].p_wc;
      kp.R = kp.R0;
      kp.c = kp.c0;
      knots.push_back(kp);
    }
    const int K = static_cast<int>(knots.size());
    if (K < 2) return sout;

    std::vector<Surfel> surfels =
        extractChunkSurfels(frames, opt.chunk_dt_s, opt.surfel_voxel_m, nthreads);
    sout.surfels = static_cast<int>(surfels.size());
    if (surfels.size() < 40) return sout;

    std::vector<Eigen::Quaterniond> q_res((size_t)K);
    std::vector<Eigen::Vector3d> dt_res((size_t)K);
    auto refresh_surfels_from = [&](const std::vector<KnotPose>& ks) {
      for (int k = 0; k < K; ++k) evalKnotResidual(ks[k], q_res[k], dt_res[k]);
      for (auto& s : surfels) {
        Eigen::Matrix3d R_r;
        Eigen::Vector3d dt_r;
        interpKnotResidual(ks, q_res, dt_res, s.ts, s.k_lo, s.k_hi, s.alpha, R_r, dt_r);
        s.p_w = R_r * s.p_w0 + dt_r;
        s.n_w = (R_r * s.n_w0).normalized();
      }
    };

    // Identical apples-to-apples stage-initial evaluation before outer loop!
    refresh_surfels_from(knots);
    sout.init_med_mm = evalSurfelsCrossSweep(
        surfels, opt.min_time_gap_s, opt.normal_min_dot,
        opt.search_radius_m, opt.search_radius_m * 0.75, nthreads).med_mm;

    struct Pair { int a, b; Eigen::Vector3d n_avg; double w_dir; };

    const double inv_sig_p2pl2 = 1.0 / (opt.sigma_p2pl_m * opt.sigma_p2pl_m);
    const double inv_vis_t2 = 1.0 / (opt.sigma_vis_t_m * opt.sigma_vis_t_m);
    const double vis_r_rad = opt.sigma_vis_r_deg * M_PI / 180.0;
    const double grav_r_rad = opt.sigma_grav_deg * M_PI / 180.0;
    const double inv_vis_r2 = 1.0 / (vis_r_rad * vis_r_rad);
    const double inv_grav_r2 = 1.0 / (grav_r_rad * grav_r_rad);
    const double odom_r_rad = opt.sigma_odom_r_deg * M_PI / 180.0;

    // Adaptive per-edge odometry smoothness: keep tight VIO rigidity during normal continuous
    // sweeping (`dt_k <= 1.5 * knot_dt_s`), and relax cleanly across genuine scan pauses
    // (`dt_k > 1.5 * knot_dt_s`) in proportion to pause duration and camera repositioning!
    std::vector<double> inv_odom_t2_e((size_t)(K - 1), 0.0);
    std::vector<double> inv_odom_r2_e((size_t)(K - 1), 0.0);
    for (int k = 0; k + 1 < K; ++k) {
      const double dt_k = std::max(knots[k + 1].ts - knots[k].ts, opt.knot_dt_s);
      const double dt_ratio = dt_k / std::max(opt.knot_dt_s, 0.1);
      double sig_t = opt.sigma_odom_t_m;
      double sig_r = odom_r_rad;
      if (dt_ratio > 1.5) {
        const double time_sc = std::sqrt(dt_ratio);
        const double step_m = (knots[k + 1].c0 - knots[k].c0).norm();
        const double step_rad = so3Log(knots[k + 1].R0 * knots[k].R0.transpose()).norm();
        sig_t = std::clamp(opt.sigma_odom_t_m * time_sc + 0.008 * step_m,
                           opt.sigma_odom_t_m, 0.012);
        sig_r = std::clamp(odom_r_rad * time_sc + 0.008 * step_rad,
                           odom_r_rad, 1.2 * M_PI / 180.0);
      }
      inv_odom_t2_e[k] = 1.0 / (sig_t * sig_t);
      inv_odom_r2_e[k] = 1.0 / (sig_r * sig_r);
    }

    const double cauchy_d2 = opt.cauchy_delta_m * opt.cauchy_delta_m;
    const double cauchy_inv2 = 1.0 / cauchy_d2;

    auto eval_objective = [&](const std::vector<KnotPose>& ks, const std::vector<Pair>& pairs) -> double {
      double cost = 0.0;
      for (const auto& pr : pairs) {
        const auto& sa = surfels[pr.a];
        const auto& sb = surfels[pr.b];
        const Eigen::Vector3d n = (sa.n_w + sb.n_w).normalized();
        const double r = n.dot(sa.p_w - sb.p_w);
        cost += 0.5 * pr.w_dir * inv_sig_p2pl2 * cauchy_d2 * std::log(1.0 + r * r * cauchy_inv2);
      }
      for (int k = 0; k < K; ++k) {
        const Eigen::Vector3d r_rot = so3Log(ks[k].R * ks[k].R0.transpose());
        const Eigen::Vector3d r_tr = ks[k].c - ks[k].c0;
        cost += 0.5 * (inv_grav_r2 * (r_rot.x() * r_rot.x() + r_rot.y() * r_rot.y()) +
                       inv_vis_r2 * (r_rot.z() * r_rot.z()) +
                       inv_vis_t2 * r_tr.squaredNorm());
      }
      for (int k = 0; k + 1 < K; ++k) {
        const Eigen::Vector3d d0 = ks[k + 1].c0 - ks[k].c0;
        const Eigen::Matrix3d dRk = ks[k].R * ks[k].R0.transpose();
        const Eigen::Vector3d r_t = (ks[k + 1].c - ks[k].c) - dRk * d0;
        const Eigen::Matrix3d dRk1 = ks[k + 1].R * ks[k + 1].R0.transpose();
        const Eigen::Vector3d r_r = so3Log(dRk1 * dRk.transpose());
        cost += 0.5 * (inv_odom_t2_e[k] * r_t.squaredNorm() +
                       inv_odom_r2_e[k] * r_r.squaredNorm());
      }
      return cost;
    };

    for (int outer = 0; outer < opt.outer_iters; ++outer) {
      refresh_surfels_from(knots);

      const double frac = (opt.outer_iters > 1) ? double(outer) / double(opt.outer_iters - 1) : 1.0;
      const double r_search = opt.search_radius_m * (1.0 - 0.35 * frac);
      const double r_search2 = r_search * r_search;
      const double n_gate = opt.search_radius_m * (0.75 - 0.35 * frac);
      const double inv_cell = 1.0 / std::max(r_search, 0.004);

      std::unordered_map<int64_t, std::vector<int>> grid;
      grid.reserve(surfels.size());
      for (int i = 0; i < (int)surfels.size(); ++i) {
        const auto& p = surfels[i].p_w;
        grid[hashVoxel3((int64_t)std::floor(p.x() * inv_cell),
                        (int64_t)std::floor(p.y() * inv_cell),
                        (int64_t)std::floor(p.z() * inv_cell))].push_back(i);
      }

      // Parallel cross-sweep pair discovery!
      std::vector<std::vector<Pair>> tl_pairs((size_t)nthreads);
      auto worker_match = [&](int tid) {
        auto& out_p = tl_pairs[tid];
        out_p.reserve(surfels.size() / std::max(1, nthreads) + 64);
        std::unordered_map<int, std::pair<int, double>> best_per_chunk;
        best_per_chunk.reserve(16);
        for (int i = tid; i < (int)surfels.size(); i += nthreads) {
          const auto& sa = surfels[i];
          const int64_t ix0 = static_cast<int64_t>(std::floor(sa.p_w.x() * inv_cell));
          const int64_t iy0 = static_cast<int64_t>(std::floor(sa.p_w.y() * inv_cell));
          const int64_t iz0 = static_cast<int64_t>(std::floor(sa.p_w.z() * inv_cell));
          best_per_chunk.clear();
          for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                auto it = grid.find(hashVoxel3(ix0 + dx, iy0 + dy, iz0 + dz));
                if (it == grid.end()) continue;
                for (int j : it->second) {
                  const auto& sb = surfels[j];
                  if (sb.ts - sa.ts < opt.min_time_gap_s) continue;
                  if (sa.n_w.dot(sb.n_w) < opt.normal_min_dot) continue;
                  const Eigen::Vector3d diff = sa.p_w - sb.p_w;
                  const double d2 = diff.squaredNorm();
                  if (d2 > r_search2) continue;
                  const Eigen::Vector3d navg = (sa.n_w + sb.n_w).normalized();
                  if (std::fabs(navg.dot(diff)) > n_gate) continue;
                  auto bc = best_per_chunk.find(sb.chunk_id);
                  if (bc == best_per_chunk.end() || d2 < bc->second.second) {
                    best_per_chunk[sb.chunk_id] = {j, d2};
                  }
                }
              }
            }
          }
          for (const auto& bc : best_per_chunk) {
            const int j = bc.second.first;
            out_p.push_back({i, j, (sa.n_w + surfels[j].n_w).normalized(), 1.0});
          }
        }
      };
      {
        std::vector<std::thread> pool;
        for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_match, t);
        for (auto& th : pool) th.join();
      }

      std::vector<Pair> pairs;
      size_t tot_p = 0;
      for (const auto& vp : tl_pairs) tot_p += vp.size();
      pairs.reserve(tot_p);
      for (auto& vp : tl_pairs) {
        pairs.insert(pairs.end(), vp.begin(), vp.end());
        vp.clear();
      }
      if (pairs.empty()) break;

      // Directional normal balancing across 26 bins.
      std::array<int, 27> bin_cnt{};
      for (const auto& pr : pairs) bin_cnt[normalDirBin26(pr.n_avg)]++;
      int active_bins = 0;
      for (int c : bin_cnt) if (c > 0) ++active_bins;
      const double mean_bin = double(pairs.size()) / std::max(1, active_bins);
      for (auto& pr : pairs) {
        const int c = std::max(1, bin_cnt[normalDirBin26(pr.n_avg)]);
        const double bal = std::clamp(std::sqrt(mean_bin / double(c)), 0.40, 3.50);
        pr.w_dir = bal * std::min(surfels[pr.a].weight, surfels[pr.b].weight);
      }

      sout.pairs = static_cast<int>(pairs.size());

      const int Ndim = 6 * K;
      double lm_damp = 1e-3;
      double cur_cost = eval_objective(knots, pairs);

      for (int inner = 0; inner < opt.inner_iters; ++inner) {
        if (inner > 0) {
          refresh_surfels_from(knots);
          cur_cost = eval_objective(knots, pairs);
        }

        // Thread-local Hessian block + gradient accumulation for blazing parallel speed!
        std::vector<std::unordered_map<int64_t, Eigen::Matrix<double, 6, 6>>> tl_H((size_t)nthreads);
        std::vector<Eigen::VectorXd> tl_g((size_t)nthreads, Eigen::VectorXd::Zero(Ndim));

        auto worker_accum = [&](int tid) {
          auto& Hb = tl_H[tid];
          auto& g_loc = tl_g[tid];
          Hb.reserve(std::min<size_t>(pairs.size(), (size_t)K * 16));
          auto add_blk = [&](int ki, int kj, const Eigen::Matrix<double, 6, 6>& B) {
            const int64_t key = (static_cast<int64_t>(ki) << 20) | static_cast<int64_t>(kj);
            auto it = Hb.find(key);
            if (it == Hb.end()) Hb.emplace(key, B);
            else it->second += B;
          };
          for (size_t pi = (size_t)tid; pi < pairs.size(); pi += (size_t)nthreads) {
            const auto& pr = pairs[pi];
            const auto& sa = surfels[pr.a];
            const auto& sb = surfels[pr.b];
            const Eigen::Vector3d n = (sa.n_w + sb.n_w).normalized();
            const double res = n.dot(sa.p_w - sb.p_w);
            const double w = (1.0 / (1.0 + res * res * cauchy_inv2)) * pr.w_dir * inv_sig_p2pl2;

            struct KTerm { int k; Eigen::Matrix<double, 1, 6> J; };
            KTerm kt[4];
            int nt = 0;
            auto push_side = [&](int k_idx, double coeff, const Eigen::Vector3d& pw, double sgn) {
              if (coeff <= 1e-9) return;
              const Eigen::Vector3d arm = pw - knots[k_idx].c;
              const Eigen::Vector3d j_rot = (arm.cross(n)) * (sgn * coeff);
              const Eigen::Vector3d j_tr = n * (sgn * coeff);
              for (int m = 0; m < nt; ++m) {
                if (kt[m].k == k_idx) {
                  kt[m].J.head<3>() += j_rot.transpose();
                  kt[m].J.tail<3>() += j_tr.transpose();
                  return;
                }
              }
              kt[nt].k = k_idx;
              kt[nt].J.head<3>() = j_rot.transpose();
              kt[nt].J.tail<3>() = j_tr.transpose();
              ++nt;
            };
            push_side(sa.k_lo, 1.0 - sa.alpha, sa.p_w, +1.0);
            if (sa.k_hi != sa.k_lo) push_side(sa.k_hi, sa.alpha, sa.p_w, +1.0);
            push_side(sb.k_lo, 1.0 - sb.alpha, sb.p_w, -1.0);
            if (sb.k_hi != sb.k_lo) push_side(sb.k_hi, sb.alpha, sb.p_w, -1.0);

            for (int u = 0; u < nt; ++u) {
              g_loc.segment<6>(kt[u].k * 6) += (w * res) * kt[u].J.transpose();
              for (int v = u; v < nt; ++v) {
                const Eigen::Matrix<double, 6, 6> B = w * (kt[u].J.transpose() * kt[v].J);
                if (kt[u].k <= kt[v].k) add_blk(kt[u].k, kt[v].k, B);
                else add_blk(kt[v].k, kt[u].k, B.transpose());
              }
            }
          }
        };
        {
          std::vector<std::thread> pool;
          for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker_accum, t);
          for (auto& th : pool) th.join();
        }

        // Merge thread-local blocks into Hblocks[0] and g.
        auto& Hblocks = tl_H[0];
        Eigen::VectorXd g = tl_g[0];
        for (int t = 1; t < nthreads; ++t) {
          g += tl_g[t];
          for (const auto& kv : tl_H[t]) {
            auto it = Hblocks.find(kv.first);
            if (it == Hblocks.end()) Hblocks.emplace(kv.first, kv.second);
            else it->second += kv.second;
          }
          tl_H[t].clear();
        }
        auto add_block = [&](int ki, int kj, const Eigen::Matrix<double, 6, 6>& B) {
          const int64_t key = (static_cast<int64_t>(ki) << 20) | static_cast<int64_t>(kj);
          auto it = Hblocks.find(key);
          if (it == Hblocks.end()) Hblocks.emplace(key, B);
          else it->second += B;
        };

        // Visual-BA pose + gravity anchor prior.
        for (int k = 0; k < K; ++k) {
          const Eigen::Vector3d r_rot = so3Log(knots[k].R * knots[k].R0.transpose());
          const Eigen::Vector3d r_tr = knots[k].c - knots[k].c0;
          Eigen::Matrix<double, 6, 6> B = Eigen::Matrix<double, 6, 6>::Zero();
          B(0, 0) = inv_grav_r2; B(1, 1) = inv_grav_r2; B(2, 2) = inv_vis_r2;
          B(3, 3) = inv_vis_t2;  B(4, 4) = inv_vis_t2;  B(5, 5) = inv_vis_t2;
          add_block(k, k, B);
          g(k * 6 + 0) += inv_grav_r2 * r_rot.x();
          g(k * 6 + 1) += inv_grav_r2 * r_rot.y();
          g(k * 6 + 2) += inv_vis_r2 * r_rot.z();
          g.segment<3>(k * 6 + 3) += inv_vis_t2 * r_tr;
        }

        // Relative SE(3) odometry smoothness prior between consecutive knots (pause-adaptive).
        for (int k = 0; k + 1 < K; ++k) {
          const double w_ot = inv_odom_t2_e[k];
          const double w_or = inv_odom_r2_e[k];
          const Eigen::Vector3d d0 = knots[k + 1].c0 - knots[k].c0;
          const Eigen::Matrix3d dRk = knots[k].R * knots[k].R0.transpose();
          const Eigen::Vector3d v = dRk * d0;
          const Eigen::Vector3d r_t = (knots[k + 1].c - knots[k].c) - v;

          Eigen::Matrix<double, 3, 6> Jtk = Eigen::Matrix<double, 3, 6>::Zero();
          Jtk.block<3, 3>(0, 0) = skew3(v);
          Jtk.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();
          Eigen::Matrix<double, 3, 6> Jtk1 = Eigen::Matrix<double, 3, 6>::Zero();
          Jtk1.block<3, 3>(0, 3) = Eigen::Matrix3d::Identity();
          add_block(k, k, w_ot * (Jtk.transpose() * Jtk));
          add_block(k + 1, k + 1, w_ot * (Jtk1.transpose() * Jtk1));
          add_block(k, k + 1, w_ot * (Jtk.transpose() * Jtk1));
          g.segment<6>(k * 6) += w_ot * (Jtk.transpose() * r_t);
          g.segment<6>((k + 1) * 6) += w_ot * (Jtk1.transpose() * r_t);

          const Eigen::Matrix3d dRk1 = knots[k + 1].R * knots[k + 1].R0.transpose();
          const Eigen::Matrix3d Er = dRk1 * dRk.transpose();
          const Eigen::Vector3d r_r = so3Log(Er);
          Eigen::Matrix<double, 6, 6> Brr_kk = Eigen::Matrix<double, 6, 6>::Zero();
          Brr_kk.block<3, 3>(0, 0) = w_or * Eigen::Matrix3d::Identity();
          Eigen::Matrix<double, 6, 6> Brr_kk1 = Eigen::Matrix<double, 6, 6>::Zero();
          Brr_kk1.block<3, 3>(0, 0) = -w_or * Er.transpose();
          add_block(k, k, Brr_kk);
          add_block(k + 1, k + 1, Brr_kk);
          add_block(k, k + 1, Brr_kk1);
          g.segment<3>(k * 6) += w_or * (-Er.transpose() * r_r);
          g.segment<3>((k + 1) * 6) += w_or * r_r;
        }

        // True Levenberg-Marquardt damping trial: only accept steps that strictly reduce cost.
        bool step_accepted = false;
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(Hblocks.size() * 24);
        for (int trial = 0; trial < 3; ++trial) {
          trips.clear();
          for (const auto& kv : Hblocks) {
            const int ki = static_cast<int>(kv.first >> 20);
            const int kj = static_cast<int>(kv.first & 0xFFFFF);
            const auto& B = kv.second;
            for (int r = 0; r < 6; ++r) {
              for (int c = 0; c < 6; ++c) {
                const int gr = ki * 6 + r;
                const int gc = kj * 6 + c;
                if (gr > gc) continue;
                double val = B(r, c);
                if (gr == gc) val = val * (1.0 + lm_damp) + 1e-6;
                if (std::fabs(val) > 1e-18) trips.emplace_back(gr, gc, val);
              }
            }
          }

          Eigen::SparseMatrix<double> H(Ndim, Ndim);
          H.setFromTriplets(trips.begin(), trips.end());
          Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>, Eigen::Upper> solver;
          solver.compute(H);
          if (solver.info() != Eigen::Success) {
            lm_damp = std::min(1e3, lm_damp * 10.0);
            continue;
          }
          const Eigen::VectorXd dx = solver.solve(-g);
          if (!dx.allFinite()) {
            lm_damp = std::min(1e3, lm_damp * 10.0);
            continue;
          }

          std::vector<KnotPose> cand = knots;
          for (int k = 0; k < K; ++k) {
            Eigen::Vector3d dphi = dx.segment<3>(k * 6);
            Eigen::Vector3d dt = dx.segment<3>(k * 6 + 3);
            const double max_phi = 1.0 * M_PI / 180.0;
            const double max_t = 0.005;
            if (dphi.norm() > max_phi) dphi *= (max_phi / dphi.norm());
            if (dt.norm() > max_t) dt *= (max_t / dt.norm());
            cand[k].R = so3Exp(dphi) * cand[k].R;
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(cand[k].R, Eigen::ComputeFullU | Eigen::ComputeFullV);
            cand[k].R = svd.matrixU() * svd.matrixV().transpose();
            cand[k].c += dt;
          }
          refresh_surfels_from(cand);
          const double new_cost = eval_objective(cand, pairs);
          if (std::isfinite(new_cost) && new_cost < cur_cost) {
            knots = std::move(cand);
            cur_cost = new_cost;
            lm_damp = std::max(1e-5, lm_damp * 0.35);
            step_accepted = true;
            break;
          }
          lm_damp = std::min(1e3, lm_damp * 10.0);
        }
        if (!step_accepted) {
          refresh_surfels_from(knots);
          break;
        }
      }
    }

    // Recompute final median cross-sweep surfel distance with the EXACT same parameters as init_med_mm!
    refresh_surfels_from(knots);
    sout.final_med_mm = evalSurfelsCrossSweep(
        surfels, opt.min_time_gap_s, opt.normal_min_dot,
        opt.search_radius_m, opt.search_radius_m * 0.75, nthreads).med_mm;

    for (int k = 0; k < K; ++k) evalKnotResidual(knots[k], q_res[k], dt_res[k]);
    for (int f = 0; f < num_frames; ++f) {
      int kl, kh; double al;
      Eigen::Matrix3d R_r;
      Eigen::Vector3d dt_r;
      interpKnotResidual(knots, q_res, dt_res, frames[f].ts_vio, kl, kh, al, R_r, dt_r);
      frames[f].R_wc = R_r * frames[f].R_wc;
      frames[f].p_wc = R_r * frames[f].p_wc + dt_r;
    }
    return sout;
  }
};

}  // namespace supervins
