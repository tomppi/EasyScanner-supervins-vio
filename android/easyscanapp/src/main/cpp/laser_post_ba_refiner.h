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
    std::vector<float> pts_quality;         // optional per-point stripe quality in [0.10, 1.0] (from .q8 sidecar)
    // Rolling-shutter metadata from frames.csv (preserved for exact joint plane reprojection & export)
    bool has_rs = false;
    double rs_fy = 0.0;
    double rs_cy = 0.0;
    double rs_skew = 0.0;
    double rs_hm1 = 0.0;
    Eigen::Vector3d rs_om = Eigen::Vector3d::Zero();
    Eigen::Vector3d rs_vel = Eigen::Vector3d::Zero();
  };

  struct LaserDepthTagStats {
    int total_kp = 0;
    int local_tagged = 0;
    int fullscan_tagged = 0;
    int edge_rejected = 0;
    double elapsed_ms = 0.0;
  };

  struct BaAnchorPoint {
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Matrix3d cov_w = Eigen::Matrix3d::Identity() * 6.25e-6; // m^2
    bool has_cov = false;
  };

  struct RoiBox3D {
    bool valid = false;
    Eigen::Vector3d center_m = Eigen::Vector3d::Zero();
    Eigen::Vector3d half_extents_m = Eigen::Vector3d::Zero();
    double yaw_rad = 0.0;

    bool contains(const Eigen::Vector3d& p, double pad_m = 0.025) const {
      if (!valid) return false;
      const double dx = p.x() - center_m.x();
      const double dy = p.y() - center_m.y();
      const double dz = p.z() - center_m.z();
      if (std::fabs(dz) > half_extents_m.z() + pad_m) return false;
      if (std::fabs(yaw_rad) < 1e-9) {
        return std::fabs(dx) <= half_extents_m.x() + pad_m &&
               std::fabs(dy) <= half_extents_m.y() + pad_m;
      }
      const double c = std::cos(yaw_rad);
      const double s = std::sin(yaw_rad);
      const double lx = c * dx + s * dy;
      const double ly = -s * dx + c * dy;
      return std::fabs(lx) <= half_extents_m.x() + pad_m &&
             std::fabs(ly) <= half_extents_m.y() + pad_m;
    }
  };

  struct P2PlRunOptions {
    int num_threads = 0;                 // 0 = auto
    bool global_ba_accepted = true;      // false -> adaptive wide pull-in + relaxed visual priors
    bool enable_joint_plane = true;      // jointly refine 3-DoF rigid laser plane inside P2Pl
    bool init_plane_from_ba = false;     // true when init_plane_4 came from BA-3D plane refinement
    const double* init_plane_4 = nullptr; // optional [nx, ny, nz, dMm] (n·P + d = 0)
    // Optional BA Sigma_3D surfel anchoring + locked scan_box.json ROI priority boosting:
    std::string session_dir;             // auto-discovers ba_object_points.ply & scan_box.json when explicit paths empty
    std::string ba_points_ply_path;      // optional explicit path to ba_object_points.ply
    std::string scan_box_json_path;      // optional explicit path to scan_box.json
    double roi_surfel_boost = 2.0;       // surfel weight boost inside locked scan_box.json
    double ba_anchor_weight = 0.35;      // gentle Sigma_3D BA-landmark -> laser-surfel anchor scale
    // Optional calibration-derived Tier 1/2 overrides (<= 0.0 keeps built-in default):
    double sigma_plane_d_m = 0.0;        // Fisher baseline prior sigma (m)
    double sigma_plane_ang_deg = 0.0;    // Fisher yaw/roll prior sigma (deg)
    double sigma_p2pl_a_m = 0.0;         // Stage A p2pl sigma (m, floored at 0.35 mm)
    double sigma_p2pl_b_m = 0.0;         // Stage B p2pl sigma (m, floored at 0.22 mm)
    double cauchy_delta_a_m = 0.0;       // Stage A Cauchy delta (m)
    double cauchy_delta_b_m = 0.0;       // Stage B Cauchy delta (m)
  };

  struct P2PlStageOptions {
    double knot_dt_s = 0.50;
    double chunk_dt_s = 0.70;
    double surfel_voxel_m = 0.0045;
    double min_time_gap_s = 2.0;
    int min_chunk_gap = 3;
    int min_surfel_pts = 8;
    int min_surfel_frame_span = 2;
    double max_surfel_aniso_ratio = 0.14;
    double max_surfel_ev0 = 4.5e-7;
    double search_radius_m = 0.0065;
    double normal_min_dot = 0.88;
    double cauchy_delta_m = 0.0006;
    double sigma_p2pl_m = 0.00035;
    double sigma_vis_t_m = 0.0050;
    double sigma_vis_r_deg = 0.75;
    double sigma_grav_deg = 0.35;
    double sigma_odom_t_m = 0.00045;
    double sigma_odom_r_deg = 0.08;
    double max_step_rot_deg = 1.0;
    double max_step_trans_m = 0.005;
    bool enable_joint_plane = false;
    double sigma_plane_ang_deg = 2.0;
    double sigma_plane_d_m = 0.004;
    int outer_iters = 6;
    int inner_iters = 4;
    int num_threads = 0; // 0 = auto min(6, hw)
  };

  struct P2PlResult {
    bool accepted = false;
    std::string reject_reason;
    bool high_drift_mode = false;
    bool plane_refined = false;
    double init_plane_4[4] = {0.0, 0.0, 0.0, 0.0};    // [nx, ny, nz, dMm]
    double refined_plane_4[4] = {0.0, 0.0, 0.0, 0.0}; // [nx, ny, nz, dMm]
    double plane_tilt_deg = 0.0;
    double plane_baseline_delta_mm = 0.0;
    int frames_loaded = 0;
    size_t raw_points = 0;
    int knots = 0;
    int surfels_a = 0;
    int pairs_a = 0;
    int surfels_b = 0;
    int pairs_b = 0;
    bool roi_box_used = false;
    int ba_anchors_loaded = 0;
    int ba_anchor_pairs = 0;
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
      bool opened_cnn = false;
      if (prefer_cnn_laser) {
        ifs.open(cnn_dir + fname, std::ios::binary | std::ios::ate);
        opened_cnn = ifs.is_open();
      }
      if (!ifs.is_open()) {
        ifs.open(raw_dir + fname, std::ios::binary | std::ios::ate);
        opened_cnn = false;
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

      // Optional per-point stripe quality sidecar (`fNNNNN.q8`, exact 1 byte per point).
      std::vector<uint8_t> raw_q8;
      bool has_q8 = false;
      {
        char qname[64];
        std::snprintf(qname, sizeof(qname), "/f%05ld.q8", fid);
        const std::string& qdir = opened_cnn ? cnn_dir : raw_dir;
        std::ifstream qfs(qdir + qname, std::ios::binary | std::ios::ate);
        if (qfs.is_open() && qfs.tellg() == static_cast<std::streamoff>(n_pts)) {
          raw_q8.resize(n_pts);
          qfs.seekg(0);
          qfs.read(reinterpret_cast<char*>(raw_q8.data()), static_cast<std::streamsize>(n_pts));
          if (qfs) has_q8 = true;
        }
      }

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
      if (i_fy >= 0 && i_cy >= 0 && i_skew >= 0 &&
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
      sf.has_rs = has_rs;
      sf.rs_fy = rs_fy;
      sf.rs_cy = rs_cy;
      sf.rs_skew = rs_skew;
      sf.rs_hm1 = rs_hm1;
      sf.rs_om = rs_om;
      sf.rs_vel = rs_vel;
      sf.pts_cam_m.reserve(n_pts);
      if (has_q8) sf.pts_quality.reserve(n_pts);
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
          if (has_q8) {
            const uint8_t q8 = raw_q8[j];
            sf.pts_quality.push_back(
                (q8 == 0u) ? 1.0f : std::clamp(static_cast<float>(q8) / 255.0f, 0.10f, 1.0f));
          }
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
      std::vector<float> pts_q;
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
        const bool has_q = (lf.pts_quality.size() == lf.pts_cam_m.size());
        wf.pts_w.reserve(lf.pts_cam_m.size());
        if (has_q) wf.pts_q.reserve(lf.pts_cam_m.size());
        for (size_t pi = 0; pi < lf.pts_cam_m.size(); ++pi) {
          if (has_q && lf.pts_quality[pi] < 0.20f) continue;  // Skip grazing/saturated reflection tails
          const Eigen::Vector3d pw = R_w * lf.pts_cam_m[pi].cast<double>() + p_w;
          wf.pts_w.emplace_back(float(pw.x()), float(pw.y()), float(pw.z()));
          if (has_q) wf.pts_q.push_back(lf.pts_quality[pi]);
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
      struct ZHit { float z; float w; };
      const size_t ncells = static_cast<size_t>(gridW * gridH);
      std::vector<std::vector<ZHit>> loc_cells(ncells);
      std::vector<std::vector<ZHit>> all_cells(allow_fullscan_fallback ? ncells : 0);
      std::vector<size_t> touched_loc;
      std::vector<size_t> touched_all;
      touched_loc.reserve(32768);
      touched_all.reserve(65536);
      std::vector<ZHit> buf;
      buf.reserve(256);

      auto query_grid = [&](const std::vector<std::vector<ZHit>>& grid,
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
            for (const auto& zh : cell) buf.push_back(zh);
          }
        }
        if (static_cast<int>(buf.size()) < min_hits) return false;
        std::sort(buf.begin(), buf.end(), [](const ZHit& a, const ZHit& b) { return a.z < b.z; });
        const float z_p10 = buf[buf.size() / 10].z;
        const float z_p90 = buf[(buf.size() * 9) / 10].z;
        if (z_p90 - z_p10 > 0.010f) {
          edge_rej = true;
          return false;
        }
        const float z_q25 = buf[buf.size() / 4].z;
        const float z_q75 = buf[(buf.size() * 3) / 4].z;
        if (z_q75 - z_q25 > 0.0055f) {
          edge_rej = true;
          return false;
        }
        // Quality-weighted median (identical to exact median when all w == 1.0f).
        double w_tot = 0.0;
        for (const auto& zh : buf) w_tot += double(zh.w);
        const double half_w = 0.5 * w_tot;
        double acc = 0.0;
        z_out = buf[buf.size() / 2].z;
        for (const auto& zh : buf) {
          acc += double(zh.w);
          if (acc >= half_w) {
            z_out = zh.z;
            break;
          }
        }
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
          const bool has_q = (wf.pts_q.size() == wf.pts_w.size());
          for (size_t pi = 0; pi < wf.pts_w.size(); ++pi) {
            const Eigen::Vector3d pc = R_cw * wf.pts_w[pi].cast<double>() + t_cw;
            if (pc.z() < 0.08 || pc.z() > 2.20) continue;
            const double xn = pc.x() / pc.z();
            const double yn = pc.y() / pc.z();
            if (xn * xn + yn * yn > 4.0) continue;  // Guard against Brown-Conrady polynomial fold-back
            const Eigen::Vector2d uv = kf_cam.projectNormalized(xn, yn);
            const int gx = static_cast<int>(std::lround((uv.x() + 0.5) * gx_scale - 0.5));
            const int gy = static_cast<int>(std::lround((uv.y() + 0.5) * gy_scale - 0.5));
            if (gx < 0 || gx >= gridW || gy < 0 || gy >= gridH) continue;
            const size_t idx = static_cast<size_t>(gy * gridW + gx);
            const ZHit zh{float(pc.z()), has_q ? wf.pts_q[pi] : 1.0f};
            if (is_local) {
              if (loc_cells[idx].empty()) touched_loc.push_back(idx);
              if (loc_cells[idx].size() < 48) loc_cells[idx].push_back(zh);
            }
            if (allow_fullscan_fallback) {
              if (all_cells[idx].empty()) touched_all.push_back(idx);
              if (all_cells[idx].size() < 64) all_cells[idx].push_back(zh);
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
  // Public Rolling-Shutter & Laser Plane Utilities (shared by P2Pl & PC export)
  // ==========================================================================
  static Eigen::Vector3d rodriguesRotVec(const Eigen::Vector3d& om_dt, const Eigen::Vector3d& p) {
    const double th = om_dt.norm();
    if (th > 1e-9) {
      const Eigen::Vector3d k = om_dt / th;
      const double s = std::sin(th);
      const double c = std::cos(th);
      return p * c + k.cross(p) * s + k * (k.dot(p) * (1.0 - c));
    }
    return p + om_dt.cross(p);
  }

  static bool unwarpRollingShutterPoint(
      const SessionLaserFrame& lf,
      const Eigen::Vector3d& p_mid,
      Eigen::Vector3d& p_tv_out,
      double& dt_out) {
    if (!p_mid.allFinite() || p_mid.z() <= 0.02) return false;
    if (!lf.has_rs || lf.rs_hm1 <= 0.0) {
      p_tv_out = p_mid;
      dt_out = 0.0;
      return true;
    }
    const double inv_hm1 = 1.0 / lf.rs_hm1;
    auto rowDt = [&](const Eigen::Vector3d& pt) -> double {
      const double v_row = std::clamp(lf.rs_fy * (pt.y() / pt.z()) + lf.rs_cy, 0.0, lf.rs_hm1);
      return lf.rs_skew * (v_row * inv_hm1 - 0.5);
    };
    double dt = rowDt(p_mid);
    Eigen::Vector3d p_tv = p_mid;
    for (int it = 0; it < 3; ++it) {
      p_tv = rodriguesRotVec(-lf.rs_om * dt, p_mid - lf.rs_vel * dt);
      if (!p_tv.allFinite() || p_tv.z() <= 0.02) return false;
      dt = rowDt(p_tv);
    }
    p_tv_out = p_tv;
    dt_out = dt;
    return true;
  }

  static Eigen::Vector3d rewarpRollingShutterPoint(
      const SessionLaserFrame& lf,
      const Eigen::Vector3d& p_tv,
      double dt) {
    if (!lf.has_rs || std::fabs(dt) < 1e-12) return p_tv;
    return rodriguesRotVec(lf.rs_om * dt, p_tv) + lf.rs_vel * dt;
  }

  static bool fitInitialLaserPlaneFromFrames(
      const std::vector<SessionLaserFrame>& frames,
      Eigen::Vector3d& n_out,
      double& d_m_out,
      double& rms_m_out) {
    if (frames.size() < 8) return false;
    std::vector<Eigen::Vector3d> pts;
    std::vector<double> ws;
    pts.reserve(6000);
    ws.reserve(6000);
    const size_t f_step = std::max<size_t>(1, frames.size() / 160);
    for (size_t fi = 0; fi < frames.size() && pts.size() < 6000; fi += f_step) {
      const auto& lf = frames[fi];
      if (lf.pts_cam_m.size() < 8) continue;
      const bool has_q = (lf.pts_quality.size() == lf.pts_cam_m.size());
      const size_t p_step = std::max<size_t>(1, lf.pts_cam_m.size() / 48);
      for (size_t pi = 0; pi < lf.pts_cam_m.size() && pts.size() < 6000; pi += p_step) {
        const auto& pf = lf.pts_cam_m[pi];
        if (!pf.allFinite() || pf.z() < 0.06f || pf.z() > 1.80f) continue;
        const double q = has_q ? std::clamp(double(lf.pts_quality[pi]), 0.10, 1.0) : 1.0;
        Eigen::Vector3d p_tv;
        double dt = 0.0;
        if (unwarpRollingShutterPoint(lf, pf.cast<double>(), p_tv, dt)) {
          pts.push_back(p_tv);
          ws.push_back(q);
        }
      }
    }
    if (pts.size() < 120) return false;
    Eigen::Vector3d mu = Eigen::Vector3d::Zero();
    double w_sum = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) {
      mu += ws[i] * pts[i];
      w_sum += ws[i];
    }
    if (w_sum <= 1e-6) return false;
    mu /= w_sum;
    Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
    for (size_t i = 0; i < pts.size(); ++i) {
      const Eigen::Vector3d d = pts[i] - mu;
      cov += ws[i] * (d * d.transpose());
    }
    cov /= w_sum;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
    if (es.info() != Eigen::Success) return false;
    Eigen::Vector3d n = es.eigenvectors().col(0);
    const double nlen = n.norm();
    if (!std::isfinite(nlen) || nlen < 1e-9) return false;
    n /= nlen;
    double d_m = -n.dot(mu);
    if (d_m > 0.0) {
      n = -n;
      d_m = -d_m;
    }
    const double baseline_m = -d_m;
    if (!std::isfinite(baseline_m) || baseline_m < 0.015 || baseline_m > 0.450) return false;
    double sq = 0.0;
    for (size_t i = 0; i < pts.size(); ++i) {
      const double r = n.dot(pts[i]) + d_m;
      sq += ws[i] * r * r;
    }
    const double rms = std::sqrt(sq / w_sum);
    if (!std::isfinite(rms) || rms > 0.004) return false;
    n_out = n;
    d_m_out = d_m;
    rms_m_out = rms;
    return true;
  }

  /// Parses EasyScanner `scan_box.json` (`easyscanner.scan_box.v1` or legacy `sx/sy/sz` schema).
  static bool loadScanBoxJson(const std::string& path, RoiBox3D& out_box) {
    out_box = RoiBox3D{};
    if (path.empty()) return false;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    const std::string js((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (js.size() < 12) return false;

    auto readNum = [&](const char* key, double& dst) -> bool {
      const std::string needle = std::string("\"") + key + "\"";
      size_t pos = js.find(needle);
      if (pos == std::string::npos) return false;
      pos = js.find(':', pos + needle.size());
      if (pos == std::string::npos) return false;
      ++pos;
      while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t' || js[pos] == '\n' || js[pos] == '\r')) ++pos;
      char* ep = nullptr;
      const double v = std::strtod(js.c_str() + pos, &ep);
      if (ep == js.c_str() + pos || !std::isfinite(v)) return false;
      dst = v;
      return true;
    };
    auto readArr3 = [&](const char* key, Eigen::Vector3d& dst) -> bool {
      const std::string needle = std::string("\"") + key + "\"";
      size_t pos = js.find(needle);
      if (pos == std::string::npos) return false;
      pos = js.find('[', pos + needle.size());
      if (pos == std::string::npos) return false;
      ++pos;
      double v[3] = {0.0, 0.0, 0.0};
      const char* p = js.c_str() + pos;
      for (int i = 0; i < 3; ++i) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') ++p;
        char* ep = nullptr;
        v[i] = std::strtod(p, &ep);
        if (ep == p || !std::isfinite(v[i])) return false;
        p = ep;
      }
      dst = Eigen::Vector3d(v[0], v[1], v[2]);
      return true;
    };

    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    Eigen::Vector3d h = Eigen::Vector3d::Zero();
    bool have_c = readArr3("center_m", c);
    if (!have_c) {
      double wx = 0.0, wy = 0.0, wz = 0.0;
      if (readNum("wx", wx) && readNum("wy", wy) && readNum("wz", wz)) {
        c = Eigen::Vector3d(wx, wy, wz);
        have_c = true;
      }
    }
    bool have_h = readArr3("half_extents_m", h);
    if (!have_h) {
      double hx = 0.0, hy = 0.0, hz = 0.0;
      if (readNum("half_x", hx) && readNum("half_y", hy) && readNum("half_z", hz)) {
        h = Eigen::Vector3d(hx, hy, hz);
        have_h = true;
      } else if (readNum("sx", hx) && readNum("sy", hy) && readNum("sz", hz)) {
        h = 0.5 * Eigen::Vector3d(hx, hy, hz);
        have_h = true;
      }
    }
    if (!have_c || !have_h || !c.allFinite() || !h.allFinite() ||
        h.x() < 0.01 || h.y() < 0.01 || h.z() < 0.01 || h.maxCoeff() > 2.0) {
      return false;
    }
    double yaw = 0.0;
    readNum("yaw_rad", yaw);
    out_box.valid = true;
    out_box.center_m = c;
    out_box.half_extents_m = h;
    out_box.yaw_rad = std::isfinite(yaw) ? yaw : 0.0;
    return true;
  }

  /// Loads BA 3D anchor landmarks & symmetric Sigma_3D (m^2) from ASCII `ba_object_points.ply`.
  static std::vector<BaAnchorPoint> loadBaObjectPointsPly(
      const std::string& path,
      size_t max_pts = 20000) {
    std::vector<BaAnchorPoint> out;
    if (path.empty()) return out;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return out;

    std::string line;
    bool is_ascii = false;
    size_t n_verts = 0;
    bool in_vert = false;
    int col_x = -1, col_y = -1, col_z = -1;
    int col_cxx = -1, col_cxy = -1, col_cxz = -1, col_cyy = -1, col_cyz = -1, col_czz = -1;
    int col_idx = 0;
    while (std::getline(ifs, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line == "end_header") break;
      if (line.rfind("format ascii", 0) == 0) is_ascii = true;
      else if (line.rfind("element vertex ", 0) == 0) {
        n_verts = static_cast<size_t>(std::strtoull(line.c_str() + 15, nullptr, 10));
        in_vert = true;
        col_idx = 0;
      } else if (line.rfind("element ", 0) == 0) {
        in_vert = false;
      } else if (in_vert && line.rfind("property ", 0) == 0) {
        std::stringstream ss(line);
        std::string kw, ty, nm;
        if (ss >> kw >> ty >> nm) {
          if (nm == "x") col_x = col_idx;
          else if (nm == "y") col_y = col_idx;
          else if (nm == "z") col_z = col_idx;
          else if (nm == "cov_xx") col_cxx = col_idx;
          else if (nm == "cov_xy") col_cxy = col_idx;
          else if (nm == "cov_xz") col_cxz = col_idx;
          else if (nm == "cov_yy") col_cyy = col_idx;
          else if (nm == "cov_yz") col_cyz = col_idx;
          else if (nm == "cov_zz") col_czz = col_idx;
          ++col_idx;
        }
      }
    }
    if (!is_ascii || n_verts == 0 || col_x < 0 || col_y < 0 || col_z < 0) return out;
    const bool has_cov_cols =
        (col_cxx >= 0 && col_cxy >= 0 && col_cxz >= 0 && col_cyy >= 0 && col_cyz >= 0 && col_czz >= 0);
    const int need_cols = has_cov_cols
        ? std::max({col_x, col_y, col_z, col_cxx, col_cxy, col_cxz, col_cyy, col_cyz, col_czz}) + 1
        : std::max({col_x, col_y, col_z}) + 1;

    out.reserve(std::min(n_verts, max_pts));
    std::vector<double> vals;
    vals.reserve(static_cast<size_t>(need_cols + 4));
    for (size_t vi = 0; vi < n_verts && out.size() < max_pts && std::getline(ifs, line); ++vi) {
      vals.clear();
      const char* p = line.c_str();
      while (*p && static_cast<int>(vals.size()) < need_cols) {
        while (*p == ' ' || *p == '\t') ++p;
        if (!*p) break;
        char* ep = nullptr;
        vals.push_back(std::strtod(p, &ep));
        if (ep == p) break;
        p = ep;
      }
      if (static_cast<int>(vals.size()) < need_cols) continue;
      BaAnchorPoint ap;
      ap.p_w = Eigen::Vector3d(vals[(size_t)col_x], vals[(size_t)col_y], vals[(size_t)col_z]);
      if (!ap.p_w.allFinite() || ap.p_w.norm() > 50.0) continue;
      if (has_cov_cols) {
        Eigen::Matrix3d S;
        S << vals[(size_t)col_cxx], vals[(size_t)col_cxy], vals[(size_t)col_cxz],
             vals[(size_t)col_cxy], vals[(size_t)col_cyy], vals[(size_t)col_cyz],
             vals[(size_t)col_cxz], vals[(size_t)col_cyz], vals[(size_t)col_czz];
        if (S.allFinite()) {
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(S);
          if (es.info() == Eigen::Success) {
            const Eigen::Vector3d ev = es.eigenvalues();
            if (ev.allFinite() && ev[0] > 0.0 && ev[2] <= 0.025 * 0.025) {
              const Eigen::Vector3d ev_c = ev.cwiseMax(0.0008 * 0.0008);
              ap.cov_w = es.eigenvectors() * ev_c.asDiagonal() * es.eigenvectors().transpose();
              ap.has_cov = true;
            }
          }
        }
      }
      out.push_back(ap);
    }
    return out;
  }

  // ==========================================================================
  // UPGRADE #2: 2-Stage (+ Adaptive High-Drift Pull-In) Cross-Sweep Laser
  //             Point-to-Plane 6-DoF Trajectory + Joint 3-DoF Laser Plane
  //             Refinement (IEEE FP64 Sparse SimplicialLDLT)
  // ==========================================================================
  static P2PlResult runTwoStageCrossSweepP2Pl(
      const std::vector<SessionLaserFrame>& init_frames,
      int req_threads = 0) {
    P2PlRunOptions opts;
    opts.num_threads = req_threads;
    return runTwoStageCrossSweepP2Pl(init_frames, opts);
  }

  static P2PlResult runTwoStageCrossSweepP2Pl(
      const std::vector<SessionLaserFrame>& init_frames,
      const P2PlRunOptions& opts) {
    const auto t_start = std::chrono::steady_clock::now();
    P2PlResult res;
    res.frames_loaded = static_cast<int>(init_frames.size());
    for (const auto& f : init_frames) res.raw_points += f.pts_cam_m.size();
    if (init_frames.size() < 25 || res.raw_points < 2000) {
      res.reject_reason = "insufficient_laser_frames";
      return res;
    }
    const double span = init_frames.back().ts_vio - init_frames.front().ts_vio;
    if (span < 3.0) {
      res.reject_reason = "scan_span_too_short";
      return res;
    }

    const int nthreads = resolveThreads(opts.num_threads);

    // Determine initial rigid camera-frame laser plane (n·P + d = 0, d < 0) for optional joint 3-DoF refinement.
    bool has_init_plane = false;
    Eigen::Vector3d plane_n_init = Eigen::Vector3d::Zero();
    double plane_d_init = 0.0;
    if (opts.init_plane_4 &&
        std::isfinite(opts.init_plane_4[0]) && std::isfinite(opts.init_plane_4[1]) &&
        std::isfinite(opts.init_plane_4[2]) && std::isfinite(opts.init_plane_4[3])) {
      Eigen::Vector3d pn(opts.init_plane_4[0], opts.init_plane_4[1], opts.init_plane_4[2]);
      const double nlen = pn.norm();
      if (nlen > 0.5 && std::fabs(opts.init_plane_4[3]) >= 15.0 && std::fabs(opts.init_plane_4[3]) <= 450.0) {
        plane_n_init = pn / nlen;
        plane_d_init = opts.init_plane_4[3] * 0.001;
        if (plane_d_init > 0.0) {
          plane_n_init = -plane_n_init;
          plane_d_init = -plane_d_init;
        }
        has_init_plane = true;
      }
    }
    if (!has_init_plane) {
      double fit_rms = 0.0;
      has_init_plane = fitInitialLaserPlaneFromFrames(init_frames, plane_n_init, plane_d_init, fit_rms);
    }
    if (has_init_plane) {
      res.init_plane_4[0] = plane_n_init.x();
      res.init_plane_4[1] = plane_n_init.y();
      res.init_plane_4[2] = plane_n_init.z();
      res.init_plane_4[3] = plane_d_init * 1000.0;
      for (int i = 0; i < 4; ++i) res.refined_plane_4[i] = res.init_plane_4[i];
    }

    // Neutral stage-independent cross-sweep evaluator: exact same voxel, radius, normal gate,
    // and pairing rule for init_frames, Stage A, and Stage B (zero metric shrinkage bias!).
    // If drift is too large (> 6 mm) for standard neutral eval, switch consistently to wide neutral.
    bool neutral_wide = false;
    NeutralGapEval ev_init = evalNeutralCrossSweep(init_frames, nthreads, false);
    if (ev_init.matched < 100 || !std::isfinite(ev_init.med_mm)) {
      const NeutralGapEval ev_w = evalNeutralCrossSweep(init_frames, nthreads, true);
      if (ev_w.matched >= 100 && std::isfinite(ev_w.med_mm)) {
        ev_init = ev_w;
        neutral_wide = true;
      }
    }
    res.init_p2pl_med_mm = ev_init.med_mm;
    if (ev_init.matched < 100 || !std::isfinite(ev_init.med_mm)) {
      res.reject_reason = "insufficient_cross_sweep_overlap";
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_start).count();
      return res;
    }

    const bool high_drift_mode =
        (!opts.global_ba_accepted || neutral_wide || ev_init.med_mm > 1.8 || ev_init.matched < 300);
    res.high_drift_mode = high_drift_mode;

    // Precompute immutable rolling-shutter-unwarped rays ONCE when joint 3-DoF plane optimization is enabled.
    std::vector<std::vector<PointRay>> ray_cache;
    const bool try_joint_plane = (opts.enable_joint_plane && has_init_plane);
    if (try_joint_plane) {
      ray_cache = buildFrameRayCache(init_frames, nthreads);
    }

    // Optional scan_box.json ROI priority boost + ba_object_points.ply (Sigma_3D) surfel anchoring.
    RoiBox3D roi_box;
    {
      const std::string box_path = !opts.scan_box_json_path.empty()
          ? opts.scan_box_json_path
          : (!opts.session_dir.empty() ? (opts.session_dir + "/scan_box.json") : std::string());
      if (!box_path.empty()) loadScanBoxJson(box_path, roi_box);
    }
    std::vector<BaAnchorPoint> ba_anchors;
    if (opts.ba_anchor_weight > 0.0) {
      const std::string ply_path = !opts.ba_points_ply_path.empty()
          ? opts.ba_points_ply_path
          : (!opts.session_dir.empty() ? (opts.session_dir + "/ba_object_points.ply") : std::string());
      if (!ply_path.empty()) ba_anchors = loadBaObjectPointsPly(ply_path, 20000);
    }
    res.ba_anchors_loaded = static_cast<int>(ba_anchors.size());
    const RoiBox3D* roi_ptr = roi_box.valid ? &roi_box : nullptr;
    const std::vector<BaAnchorPoint>* ba_ptr = ba_anchors.size() >= 20 ? &ba_anchors : nullptr;

    struct PassOutcome {
      bool valid = false;
      std::vector<SessionLaserFrame> final_frames;
      Eigen::Vector3d plane_n = Eigen::Vector3d::Zero();
      double plane_d = 0.0;
      double plane_tilt_deg = 0.0;
      double plane_d_delta_mm = 0.0;
      int surfels_a = 0, pairs_a = 0;
      int surfels_b = 0, pairs_b = 0;
      bool roi_used = false;
      int ba_pairs = 0;
      double mid_med_mm = 0.0;
      NeutralGapEval ev_final;
    };

    const int min_matched = static_cast<int>(ev_init.matched * 0.85);
    const double vis_t_a = opts.global_ba_accepted ? 0.0050 : 0.0140;
    const double vis_r_a = opts.global_ba_accepted ? 0.75 : 1.80;
    const double grav_a  = opts.global_ba_accepted ? 0.35 : 0.50;
    const double vis_t_b = opts.global_ba_accepted ? 0.0035 : 0.0100;
    const double vis_r_b = opts.global_ba_accepted ? 0.55 : 1.25;
    const double grav_b  = opts.global_ba_accepted ? 0.25 : 0.40;
    const double pl_ang_sigma = (opts.sigma_plane_ang_deg > 1e-4)
        ? std::clamp(opts.sigma_plane_ang_deg, 0.04, 3.0)
        : (opts.init_plane_from_ba ? 1.5 : 2.5);
    const double pl_d_sigma   = (opts.sigma_plane_d_m > 1e-6)
        ? std::clamp(opts.sigma_plane_d_m, 0.00010, 0.0080)
        : (opts.init_plane_from_ba ? 0.0030 : 0.0060);
    const double sig_p2pl_a   = (opts.sigma_p2pl_a_m > 1e-6)
        ? std::clamp(opts.sigma_p2pl_a_m, 0.00035, 0.0010)
        : 0.00035;
    const double sig_p2pl_b   = (opts.sigma_p2pl_b_m > 1e-6)
        ? std::clamp(opts.sigma_p2pl_b_m, 0.00022, 0.0007)
        : 0.00022;
    const double cau_a        = (opts.cauchy_delta_a_m > 1e-6)
        ? std::clamp(opts.cauchy_delta_a_m, 0.00045, 0.0020)
        : 0.0006;
    const double cau_b        = (opts.cauchy_delta_b_m > 1e-6)
        ? std::clamp(opts.cauchy_delta_b_m, 0.00022, 0.0012)
        : 0.00025;

    auto runPipelinePass = [&](bool allow_joint_plane) -> PassOutcome {
      PassOutcome po;
      po.plane_n = plane_n_init;
      po.plane_d = plane_d_init;
      const auto* rcache_ptr = allow_joint_plane ? &ray_cache : nullptr;

      std::vector<SessionLaserFrame> work_frames = init_frames;
      NeutralGapEval ev_cur = ev_init;

      // Optional Pre-Stage A0 (Adaptive High-Drift Pull-In): closes 5-12 mm splits when Global BA
      // was skipped/rejected or raw VIO drifted before Stage A / joint plane runs.
      if (high_drift_mode) {
        P2PlStageOptions opt_a0;
        opt_a0.knot_dt_s = 0.60;
        opt_a0.chunk_dt_s = 0.80;
        opt_a0.surfel_voxel_m = 0.0055;
        opt_a0.min_time_gap_s = 2.0;
        opt_a0.min_chunk_gap = 3;
        opt_a0.min_surfel_pts = 8;
        opt_a0.min_surfel_frame_span = 2;
        opt_a0.max_surfel_aniso_ratio = 0.14;
        opt_a0.max_surfel_ev0 = 5.5e-7;
        opt_a0.search_radius_m = 0.0110;
        opt_a0.normal_min_dot = 0.85;
        opt_a0.cauchy_delta_m = 0.0012;
        opt_a0.sigma_p2pl_m = 0.00050;
        opt_a0.sigma_vis_t_m = opts.global_ba_accepted ? 0.0085 : 0.0150;
        opt_a0.sigma_vis_r_deg = opts.global_ba_accepted ? 1.15 : 2.00;
        opt_a0.sigma_grav_deg = 0.50;
        opt_a0.sigma_odom_t_m = 0.00060;
        opt_a0.sigma_odom_r_deg = 0.10;
        opt_a0.max_step_rot_deg = 1.5;
        opt_a0.max_step_trans_m = 0.008;
        opt_a0.enable_joint_plane = false; // Pull in gross pose drift first before adjusting laser plane!
        opt_a0.outer_iters = 5;
        opt_a0.inner_iters = 4;
        opt_a0.num_threads = nthreads;

        std::vector<SessionLaserFrame> frames_a0 = work_frames;
        Eigen::Vector3d dummy_n = po.plane_n;
        double dummy_d = po.plane_d;
        const StageOut st_a0 = runSingleStageP2Pl(
            frames_a0, init_frames, nullptr, plane_n_init, plane_d_init, dummy_n, dummy_d, opt_a0,
            roi_ptr, opts.roi_surfel_boost, ba_ptr, opts.ba_anchor_weight);
        const NeutralGapEval ev_a0 = evalNeutralCrossSweep(frames_a0, nthreads, neutral_wide);
        if (st_a0.pairs >= 150 && std::isfinite(ev_a0.med_mm) &&
            ev_a0.matched >= min_matched && ev_a0.med_mm < ev_cur.med_mm * 0.99) {
          work_frames = std::move(frames_a0);
          ev_cur = ev_a0;
        }
      }

      // Stage A (Coarse pull-in: 4.5 mm multi-stripe surfels, 0.90 s knots, 6.5 mm radius,
      // optional joint 3-DoF plane; sweep-coherent knots + multi-frame surfels prevent local wall bowing).
      P2PlStageOptions opt_a;
      opt_a.knot_dt_s = 0.90;
      opt_a.chunk_dt_s = 0.70;
      opt_a.surfel_voxel_m = 0.0045;
      opt_a.min_time_gap_s = 2.0;
      opt_a.min_chunk_gap = 3;
      opt_a.min_surfel_pts = 12;
      opt_a.min_surfel_frame_span = 3;
      opt_a.max_surfel_aniso_ratio = 0.10;
      opt_a.max_surfel_ev0 = 4.5e-7;
      opt_a.search_radius_m = 0.0065;
      opt_a.normal_min_dot = 0.88;
      opt_a.cauchy_delta_m = cau_a;
      opt_a.sigma_p2pl_m = sig_p2pl_a;
      opt_a.sigma_vis_t_m = vis_t_a;
      opt_a.sigma_vis_r_deg = vis_r_a;
      opt_a.sigma_grav_deg = grav_a;
      opt_a.sigma_odom_t_m = 0.00020;
      opt_a.sigma_odom_r_deg = 0.035;
      opt_a.max_step_rot_deg = 1.0;
      opt_a.max_step_trans_m = 0.005;
      opt_a.enable_joint_plane = allow_joint_plane;
      opt_a.sigma_plane_ang_deg = pl_ang_sigma;
      opt_a.sigma_plane_d_m = pl_d_sigma;
      opt_a.outer_iters = 6;
      opt_a.inner_iters = 4;
      opt_a.num_threads = nthreads;

      std::vector<SessionLaserFrame> frames_a = work_frames;
      Eigen::Vector3d plane_n_a = po.plane_n;
      double plane_d_a = po.plane_d;
      const StageOut st_a = runSingleStageP2Pl(
          frames_a, init_frames, rcache_ptr, plane_n_init, plane_d_init, plane_n_a, plane_d_a, opt_a,
          roi_ptr, opts.roi_surfel_boost, ba_ptr, opts.ba_anchor_weight);
      po.surfels_a = st_a.surfels;
      po.pairs_a = st_a.pairs;
      if (st_a.roi_used) po.roi_used = true;
      po.ba_pairs = std::max(po.ba_pairs, st_a.ba_pairs);
      const NeutralGapEval ev_a = evalNeutralCrossSweep(frames_a, nthreads, neutral_wide);
      po.mid_med_mm = ev_a.med_mm;
      if (st_a.pairs < 200 || !std::isfinite(ev_a.med_mm)) {
        return po;
      }

      const bool a_ok = (ev_a.matched >= min_matched && ev_a.med_mm <= ev_cur.med_mm * 1.02);
      std::vector<SessionLaserFrame> frames_b = a_ok ? frames_a : work_frames;
      Eigen::Vector3d plane_n_b = a_ok ? plane_n_a : po.plane_n;
      double plane_d_b = a_ok ? plane_d_a : po.plane_d;

      // Stage B (Fine metrology lock: true multi-stripe surfels requiring >= 12 pts & >= 3-frame
      // span so slow sweeps never collapse 2-frame Z jitter into tilted desk normals, plus sweep-coherent
      // 0.80 s knots with stiff odometry smoothness anchored directly to true init_frames).
      // On dense 12 MP scans (>1500 pts/frame average), tighten Stage B surfels from 4.0 mm -> 2.8 mm
      // so curved object facets & small walls contribute clean high-frequency pose constraints.
      const bool is_dense_12mp = (!frames_b.empty() && (double(res.raw_points) / double(frames_b.size())) > 1500.0);
      P2PlStageOptions opt_b;
      opt_b.knot_dt_s = 0.80;
      opt_b.chunk_dt_s = 0.65;
      opt_b.surfel_voxel_m = is_dense_12mp ? 0.0028 : 0.0040;
      opt_b.min_time_gap_s = 2.0;
      opt_b.min_chunk_gap = 3;
      opt_b.min_surfel_pts = 12;
      opt_b.min_surfel_frame_span = 3;
      opt_b.max_surfel_aniso_ratio = 0.10;
      opt_b.max_surfel_ev0 = is_dense_12mp ? 2.8e-7 : 4.5e-7;
      opt_b.search_radius_m = is_dense_12mp ? 0.0038 : 0.0045;
      opt_b.normal_min_dot = 0.90;
      opt_b.cauchy_delta_m = cau_b;
      opt_b.sigma_p2pl_m = sig_p2pl_b;
      opt_b.sigma_vis_t_m = vis_t_b;
      opt_b.sigma_vis_r_deg = vis_r_b;
      opt_b.sigma_grav_deg = grav_b;
      opt_b.sigma_odom_t_m = 0.00015;
      opt_b.sigma_odom_r_deg = 0.025;
      opt_b.max_step_rot_deg = 1.0;
      opt_b.max_step_trans_m = 0.005;
      opt_b.enable_joint_plane = allow_joint_plane;
      opt_b.sigma_plane_ang_deg = pl_ang_sigma;
      opt_b.sigma_plane_d_m = pl_d_sigma;
      opt_b.outer_iters = 6;
      opt_b.inner_iters = 4;
      opt_b.num_threads = nthreads;

      const StageOut st_b = runSingleStageP2Pl(
          frames_b, init_frames, rcache_ptr, plane_n_init, plane_d_init, plane_n_b, plane_d_b, opt_b,
          roi_ptr, opts.roi_surfel_boost, ba_ptr, opts.ba_anchor_weight);
      po.surfels_b = st_b.surfels;
      po.pairs_b = st_b.pairs;
      if (st_b.roi_used) po.roi_used = true;
      po.ba_pairs = std::max(po.ba_pairs, st_b.ba_pairs);
      const NeutralGapEval ev_b = evalNeutralCrossSweep(frames_b, nthreads, neutral_wide);

      const bool b_ok = (st_b.pairs >= 150 && std::isfinite(ev_b.med_mm) && ev_b.matched >= min_matched);
      const bool use_b = b_ok && (!a_ok || ev_b.med_mm <= ev_a.med_mm * 1.01);
      if (use_b) {
        po.final_frames = std::move(frames_b);
        po.plane_n = plane_n_b;
        po.plane_d = plane_d_b;
        po.ev_final = ev_b;
      } else if (a_ok) {
        po.final_frames = std::move(frames_a);
        po.plane_n = plane_n_a;
        po.plane_d = plane_d_a;
        po.ev_final = ev_a;
      } else {
        po.final_frames = std::move(work_frames);
        po.ev_final = ev_cur;
      }

      if (allow_joint_plane) {
        const double cdot = std::clamp(plane_n_init.dot(po.plane_n), -1.0, 1.0);
        po.plane_tilt_deg = std::acos(cdot) * 180.0 / M_PI;
        po.plane_d_delta_mm = ((-po.plane_d) - (-plane_d_init)) * 1000.0;
      }
      po.valid = (std::isfinite(po.ev_final.med_mm) && po.ev_final.matched >= min_matched);
      return po;
    };

    PassOutcome chosen = runPipelinePass(try_joint_plane);
    bool used_joint_plane = try_joint_plane;
    if (try_joint_plane) {
      const double final_base_mm = -chosen.plane_d * 1000.0;
      const bool plane_oob =
          (chosen.plane_tilt_deg > 4.0 || std::fabs(chosen.plane_d_delta_mm) > 10.0 ||
           final_base_mm < 15.0 || final_base_mm > 450.0);
      const bool plane_failed_improve =
          (!chosen.valid ||
           chosen.ev_final.med_mm >= ev_init.med_mm * 0.98 ||
           (ev_init.med_mm - chosen.ev_final.med_mm) < 0.025);
      if (plane_oob || plane_failed_improve) {
        PassOutcome pure = runPipelinePass(false);
        if (pure.valid && (!chosen.valid || plane_oob || pure.ev_final.med_mm < chosen.ev_final.med_mm)) {
          chosen = std::move(pure);
          used_joint_plane = false;
        }
      }
    }

    res.surfels_a = chosen.surfels_a;
    res.pairs_a = chosen.pairs_a;
    res.surfels_b = chosen.surfels_b;
    res.pairs_b = chosen.pairs_b;
    res.roi_box_used = chosen.roi_used;
    res.ba_anchor_pairs = chosen.ba_pairs;
    res.mid_p2pl_med_mm = chosen.mid_med_mm;
    res.final_p2pl_med_mm = chosen.ev_final.med_mm;

    if (!chosen.valid || chosen.final_frames.size() != init_frames.size()) {
      res.reject_reason = "insufficient_cross_sweep_overlap";
      res.elapsed_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t_start).count();
      return res;
    }

    std::vector<SessionLaserFrame>& final_frames = chosen.final_frames;
    const NeutralGapEval ev_final = chosen.ev_final;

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

    // Strict physical safety rails (relaxed gently only when Global BA was absent/rejected).
    // Note: Global BA permits up to 4.0 deg p95 / 7.5 deg max gravity tilt on long multi-minute
    // scans, so P2Pl's post-BA tilt/rot rails must cover at least BA's own tilt envelope (4.5/5.0 deg)
    // rather than rejecting valid 3.5+ deg bow corrections that collapse cross-sweep residuals 3-4x.
    const double max_shift_lim = opts.global_ba_accepted ? 22.0 : 32.0;
    const double max_rot_lim   = opts.global_ba_accepted ? 5.0 : 6.0;
    const double max_tilt_lim  = opts.global_ba_accepted ? 4.5 : 5.0;
    if (!std::isfinite(res.final_p2pl_med_mm) || !std::isfinite(res.init_p2pl_med_mm) ||
        ev_final.matched < min_matched ||
        res.final_p2pl_med_mm >= res.init_p2pl_med_mm * 0.98 ||
        (res.init_p2pl_med_mm - res.final_p2pl_med_mm) < 0.025) {
      res.reject_reason = "residual_did_not_improve";
      res.deltas_6dof.clear();
    } else if (res.max_shift_mm > max_shift_lim || res.max_rot_deg > max_rot_lim || res.max_tilt_deg > max_tilt_lim) {
      res.reject_reason = "pose_shift_out_of_bounds";
      res.deltas_6dof.clear();
    } else {
      res.accepted = true;
      res.reject_reason = "ok";
      if (used_joint_plane &&
          (chosen.plane_tilt_deg >= 1e-4 || std::fabs(chosen.plane_d_delta_mm) >= 1e-3)) {
        // Always propagate the exact plane that `chosen`'s poses were jointly solved against
        // (never silently discard a small plane shift while applying poses optimized for it!).
        res.plane_refined = true;
        res.refined_plane_4[0] = chosen.plane_n.x();
        res.refined_plane_4[1] = chosen.plane_n.y();
        res.refined_plane_4[2] = chosen.plane_n.z();
        res.refined_plane_4[3] = chosen.plane_d * 1000.0;
        res.plane_tilt_deg = chosen.plane_tilt_deg;
        res.plane_baseline_delta_mm = chosen.plane_d_delta_mm;
      }
    }

    char sbuf[320];
    if (res.accepted) {
      if (res.plane_refined) {
        std::snprintf(
            sbuf, sizeof(sbuf),
            "Cross-Sweep Laser P2Pl: %.2f->%.2f mm (%d/%d pairs, %d knots, plane dB=%+.2f mm/%.2f deg, max %.1f mm/%.2f deg, %.1f s)",
            res.init_p2pl_med_mm, res.final_p2pl_med_mm,
            res.pairs_a, res.pairs_b, res.knots,
            res.plane_baseline_delta_mm, res.plane_tilt_deg,
            res.max_shift_mm, res.max_rot_deg, res.elapsed_ms * 0.001);
      } else {
        std::snprintf(
            sbuf, sizeof(sbuf),
            "Cross-Sweep Laser P2Pl: %.2f->%.2f mm (%d/%d pairs, %d knots, max %.1f mm/%.2f deg, %.1f s)",
            res.init_p2pl_med_mm, res.final_p2pl_med_mm,
            res.pairs_a, res.pairs_b, res.knots,
            res.max_shift_mm, res.max_rot_deg, res.elapsed_ms * 0.001);
      }
    } else {
      std::snprintf(
          sbuf, sizeof(sbuf),
          "Cross-Sweep Laser P2Pl skipped (%s: %.2f->%.2f mm, %d pairs)",
          res.reject_reason.c_str(), res.init_p2pl_med_mm, res.final_p2pl_med_mm, res.pairs_a);
    }
    res.summary = sbuf;

    char jbuf[1536];
    std::snprintf(
        jbuf, sizeof(jbuf),
        "{\"accepted\":%s,\"reason\":\"%s\",\"high_drift_mode\":%s,"
        "\"plane_refined\":%s,\"plane_tilt_deg\":%.4f,\"plane_baseline_delta_mm\":%.4f,"
        "\"refined_plane_4\":[%.8f,%.8f,%.8f,%.4f],"
        "\"frames\":%d,\"raw_points\":%zu,"
        "\"knots\":%d,\"surfels_a\":%d,\"pairs_a\":%d,\"surfels_b\":%d,\"pairs_b\":%d,"
        "\"roi_box_used\":%s,\"ba_anchors_loaded\":%d,\"ba_anchor_pairs\":%d,"
        "\"init_p2pl_med_mm\":%.4f,\"mid_p2pl_med_mm\":%.4f,\"final_p2pl_med_mm\":%.4f,"
        "\"mean_shift_mm\":%.3f,\"max_shift_mm\":%.3f,\"max_rot_deg\":%.3f,"
        "\"max_tilt_deg\":%.3f,\"elapsed_ms\":%.1f}",
        res.accepted ? "true" : "false", res.reject_reason.c_str(),
        res.high_drift_mode ? "true" : "false",
        res.plane_refined ? "true" : "false",
        res.plane_tilt_deg, res.plane_baseline_delta_mm,
        res.refined_plane_4[0], res.refined_plane_4[1], res.refined_plane_4[2], res.refined_plane_4[3],
        res.frames_loaded, res.raw_points, res.knots,
        res.surfels_a, res.pairs_a, res.surfels_b, res.pairs_b,
        res.roi_box_used ? "true" : "false", res.ba_anchors_loaded, res.ba_anchor_pairs,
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
    bool roi_used = false;
    int ba_pairs = 0;
    double init_med_mm = 0.0;
    double final_med_mm = 0.0;
  };

  struct NeutralGapEval {
    double med_mm = std::numeric_limits<double>::quiet_NaN();
    int matched = 0;
  };

  struct PointRay {
    float rx = 0.0f;
    float ry = 0.0f;
    float dt = 0.0f;
    uint8_t valid = 0;
  };

  struct Surfel {
    int chunk_id = 0;
    double ts = 0.0;
    Eigen::Vector3d p_w0 = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_w0 = Eigen::Vector3d::UnitZ();
    Eigen::Matrix3d J_plane0 = Eigen::Matrix3d::Zero();
    Eigen::Vector3d p_w = Eigen::Vector3d::Zero();
    Eigen::Vector3d n_w = Eigen::Vector3d::UnitZ();
    Eigen::Matrix3d J_plane_cur = Eigen::Matrix3d::Zero();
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

  static void makePlaneTangentBasis(
      const Eigen::Vector3d& n,
      Eigen::Vector3d& e1,
      Eigen::Vector3d& e2) {
    const Eigen::Vector3d ref = (std::fabs(n.z()) < 0.9) ? Eigen::Vector3d::UnitZ() : Eigen::Vector3d::UnitX();
    e1 = n.cross(ref).normalized();
    e2 = n.cross(e1).normalized();
  }

  static std::vector<std::vector<PointRay>> buildFrameRayCache(
      const std::vector<SessionLaserFrame>& frames,
      int nthreads) {
    const size_t nf = frames.size();
    std::vector<std::vector<PointRay>> cache(nf);
    auto worker = [&](int tid) {
      for (size_t f = static_cast<size_t>(tid); f < nf; f += static_cast<size_t>(nthreads)) {
        const auto& lf = frames[f];
        auto& out = cache[f];
        out.resize(lf.pts_cam_m.size());
        for (size_t j = 0; j < lf.pts_cam_m.size(); ++j) {
          Eigen::Vector3d p_tv;
          double dt = 0.0;
          if (unwarpRollingShutterPoint(lf, lf.pts_cam_m[j].cast<double>(), p_tv, dt)) {
            out[j].rx = static_cast<float>(p_tv.x() / p_tv.z());
            out[j].ry = static_cast<float>(p_tv.y() / p_tv.z());
            out[j].dt = static_cast<float>(dt);
            out[j].valid = 1u;
          }
        }
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
    return cache;
  }

  static void reprojectFramesFromRays(
      const std::vector<std::vector<PointRay>>& ray_cache,
      const Eigen::Vector3d& plane_n,
      double plane_d_m,
      std::vector<SessionLaserFrame>& frames,
      int nthreads) {
    const size_t nf = std::min(frames.size(), ray_cache.size());
    const double neg_d = -plane_d_m;
    auto worker = [&](int tid) {
      for (size_t f = static_cast<size_t>(tid); f < nf; f += static_cast<size_t>(nthreads)) {
        auto& lf = frames[f];
        const auto& rc = ray_cache[f];
        const size_t np = std::min(lf.pts_cam_m.size(), rc.size());
        for (size_t j = 0; j < np; ++j) {
          if (!rc[j].valid) {
            lf.pts_cam_m[j] = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
            continue;
          }
          const double rx = static_cast<double>(rc[j].rx);
          const double ry = static_cast<double>(rc[j].ry);
          const double denom = plane_n.x() * rx + plane_n.y() * ry + plane_n.z();
          if (!std::isfinite(denom) || denom <= 0.025) {
            lf.pts_cam_m[j] = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
            continue;
          }
          const double zn = neg_d / denom;
          if (!std::isfinite(zn) || zn < 0.04 || zn > 2.40) {
            lf.pts_cam_m[j] = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
            continue;
          }
          const Eigen::Vector3d p_tv(rx * zn, ry * zn, zn);
          const Eigen::Vector3d p_mid = rewarpRollingShutterPoint(lf, p_tv, static_cast<double>(rc[j].dt));
          if (!p_mid.allFinite() || p_mid.z() < 0.04) {
            lf.pts_cam_m[j] = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
            continue;
          }
          lf.pts_cam_m[j] = p_mid.cast<float>();
        }
      }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < nthreads; ++t) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
  }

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
      const std::vector<std::vector<PointRay>>* ray_cache,
      double chunk_dt_s,
      double surfel_voxel_m,
      int min_pts,
      int min_frame_span,
      double max_aniso_ratio,
      double max_ev0,
      bool compute_plane_jac,
      const Eigen::Vector3d& plane_n,
      double plane_d_m,
      const Eigen::Vector3d& plane_e1,
      const Eigen::Vector3d& plane_e2,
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

    const double inv_vox = 1.0 / std::max(surfel_voxel_m, 0.0010);
    const double min_l1 = std::pow(surfel_voxel_m * 0.14, 2);
    const bool do_pj = (compute_plane_jac && ray_cache != nullptr && std::fabs(plane_d_m) > 0.01);
    const double neg_d = -plane_d_m;
    const double inv_d = do_pj ? (1.0 / plane_d_m) : 0.0;
    std::vector<std::vector<Surfel>> tl_surfels((size_t)nthreads);

    auto worker_chunks = [&](int tid) {
      struct VoxelAccum {
        std::vector<Eigen::Vector3d> pts;
        std::vector<float> ws;
        Eigen::Vector3d cam_sum = Eigen::Vector3d::Zero();
        Eigen::Matrix3d J_sum = Eigen::Matrix3d::Zero();
        int j_cnt = 0;
        double ts_sum = 0.0;
        double w_sum = 0.0;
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
          const bool has_q = (lf.pts_quality.size() == lf.pts_cam_m.size());
          const auto* rc = (do_pj && static_cast<size_t>(f) < ray_cache->size()) ? &(*ray_cache)[f] : nullptr;
          for (size_t pi = 0; pi < lf.pts_cam_m.size(); ++pi) {
            const auto& pc = lf.pts_cam_m[pi];
            if (pc.z() < 0.08f || pc.z() > 1.80f) continue;
            const float qw = has_q ? std::clamp(lf.pts_quality[pi], 0.10f, 1.0f) : 1.0f;
            const Eigen::Vector3d pw = lf.R_wc * pc.cast<double>() + lf.p_wc;
            const int64_t ix = static_cast<int64_t>(std::floor(pw.x() * inv_vox));
            const int64_t iy = static_cast<int64_t>(std::floor(pw.y() * inv_vox));
            const int64_t iz = static_cast<int64_t>(std::floor(pw.z() * inv_vox));
            auto& acc = vox_map[hashVoxel3(ix, iy, iz)];
            if (acc.pts.size() < 1000) {
              acc.pts.push_back(pw);
              acc.ws.push_back(qw);
              acc.w_sum += double(qw);
              acc.cam_sum += lf.p_wc;
              acc.ts_sum += lf.ts_vio;
              if (acc.first_f < 0) acc.first_f = f;
              acc.last_f = f;
              if (rc && pi < rc->size() && (*rc)[pi].valid) {
                const auto& pr = (*rc)[pi];
                const Eigen::Vector3d ray(static_cast<double>(pr.rx), static_cast<double>(pr.ry), 1.0);
                const double denom = plane_n.dot(ray);
                if (denom > 0.025) {
                  const double z = neg_d / denom;
                  const Eigen::Vector3d p_tv = z * ray;
                  const Eigen::Vector3d p_rot =
                      lf.has_rs ? rodriguesRotVec(lf.rs_om * static_cast<double>(pr.dt), p_tv) : p_tv;
                  const Eigen::Vector3d p_w_ray = lf.R_wc * p_rot;
                  const Eigen::RowVector3d coeffs(
                      -(plane_e1.dot(ray) / denom),
                      -(plane_e2.dot(ray) / denom),
                      inv_d);
                  acc.J_sum += p_w_ray * coeffs;
                  acc.j_cnt++;
                }
              }
            }
          }
        }
        for (const auto& kv : vox_map) {
          const auto& acc = kv.second;
          const int cnt = static_cast<int>(acc.pts.size());
          if (cnt < min_pts || (acc.last_f - acc.first_f) < min_frame_span || acc.w_sum <= 1e-6) continue;
          Eigen::Vector3d mu = Eigen::Vector3d::Zero();
          for (int k = 0; k < cnt; ++k) mu += double(acc.ws[k]) * acc.pts[k];
          mu /= acc.w_sum;
          Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
          for (int k = 0; k < cnt; ++k) {
            const Eigen::Vector3d d = acc.pts[k] - mu;
            cov += double(acc.ws[k]) * (d * d.transpose());
          }
          cov /= acc.w_sum;
          Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> es(cov);
          if (es.info() != Eigen::Success) continue;
          const Eigen::Vector3d ev = es.eigenvalues().cwiseMax(0.0);
          const double ratio = ev[0] / std::max(ev[1], 1e-12);
          if (ev[1] < min_l1 || ratio > max_aniso_ratio || ev[0] > max_ev0) continue;
          Eigen::Vector3d n = es.eigenvectors().col(0);
          const Eigen::Vector3d cam_mean = acc.cam_sum / double(cnt);
          if (n.dot(cam_mean - mu) < 0.0) n = -n;
          n.normalize();

          Surfel s;
          s.chunk_id = ch.cid;
          s.ts = acc.ts_sum / double(cnt);
          s.p_w0 = mu; s.n_w0 = n;
          s.p_w = mu; s.n_w = n;
          if (acc.j_cnt > 0) {
            s.J_plane0 = acc.J_sum / double(acc.j_cnt);
            s.J_plane_cur = s.J_plane0;
          }
          // Smooth curvature-aware + stripe-quality confidence (equals 1.0 factor when no .q8 sidecar).
          const double mean_q = std::clamp(acc.w_sum / double(cnt), 0.25, 1.0);
          const double plan_conf = 1.0 / (1.0 + (ev[0] / 8.0e-8) + std::pow(ratio / 0.05, 2));
          s.weight = static_cast<float>(
              std::min(2.0, std::sqrt(double(cnt) / 12.0)) * std::clamp(plan_conf, 0.20, 1.0) * mean_q);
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
      int min_chunk_gap,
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
                if (sb.chunk_id - sa.chunk_id < min_chunk_gap) continue;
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
      int nthreads,
      bool wide_mode = false) {
    const Eigen::Vector3d z3 = Eigen::Vector3d::Zero();
    if (wide_mode) {
      const auto surfels = extractChunkSurfels(
          frames, nullptr, 0.70, 0.0045, 8, 2, 0.14, 4.5e-7, false, z3, 0.0, z3, z3, nthreads);
      return evalSurfelsCrossSweep(surfels, 2.0, 3, 0.85, 0.0110, 0.0085, nthreads);
    }
    const auto surfels = extractChunkSurfels(
        frames, nullptr, 0.60, 0.0035, 8, 2, 0.14, 4.5e-7, false, z3, 0.0, z3, z3, nthreads);
    return evalSurfelsCrossSweep(surfels, 2.0, 3, 0.88, 0.0060, 0.0050, nthreads);
  }

  static StageOut runSingleStageP2Pl(
      std::vector<SessionLaserFrame>& work_frames,
      const std::vector<SessionLaserFrame>& ref_frames,
      const std::vector<std::vector<PointRay>>* ray_cache,
      const Eigen::Vector3d& plane_n_init,
      double plane_d_init,
      Eigen::Vector3d& io_plane_n,
      double& io_plane_d,
      const P2PlStageOptions& opt,
      const RoiBox3D* roi_box = nullptr,
      double roi_surfel_boost = 2.0,
      const std::vector<BaAnchorPoint>* ba_anchors = nullptr,
      double ba_anchor_weight = 0.35) {
    StageOut sout;
    const int num_frames = static_cast<int>(work_frames.size());
    if (num_frames < 2 || ref_frames.size() != work_frames.size()) return sout;
    const int nthreads = resolveThreads(opt.num_threads);
    const double t0 = ref_frames.front().ts_vio;
    const double t1 = ref_frames.back().ts_vio;
    const double span = std::max(t1 - t0, 1e-3);
    const int K_grid = std::clamp(static_cast<int>(std::ceil(span / std::max(opt.knot_dt_s, 0.1))) + 1, 8, 600);

    // Deduplicate knots snapped to identical laser frames across scan pauses.
    // Anchor R0/c0 strictly to true `ref_frames` (`init_frames`) while warm-starting R/c from `work_frames`.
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
          if (ref_frames[mid].ts_vio <= tk) lo = mid;
          else hi = mid;
        }
        best = (std::fabs(ref_frames[lo].ts_vio - tk) <= std::fabs(ref_frames[hi].ts_vio - tk)) ? lo : hi;
      }
      if (best == prev_best) continue;
      prev_best = best;
      KnotPose kp;
      kp.ts = ref_frames[best].ts_vio;
      kp.R0 = ref_frames[best].R_wc;
      kp.c0 = ref_frames[best].p_wc;
      kp.R = work_frames[best].R_wc;
      kp.c = work_frames[best].p_wc;
      knots.push_back(kp);
    }
    const int K = static_cast<int>(knots.size());
    if (K < 2) return sout;

    const bool joint_plane =
        (opt.enable_joint_plane && ray_cache != nullptr && ray_cache->size() == work_frames.size() &&
         std::fabs(io_plane_d) >= 0.015 && io_plane_n.norm() > 0.5);

    std::vector<Eigen::Quaterniond> q_res((size_t)K);
    std::vector<Eigen::Vector3d> dt_res((size_t)K);

    auto applyKnotsToWorkFrames = [&](const std::vector<KnotPose>& ks) {
      for (int k = 0; k < K; ++k) evalKnotResidual(ks[k], q_res[k], dt_res[k]);
      for (int f = 0; f < num_frames; ++f) {
        int kl, kh; double al;
        Eigen::Matrix3d R_r;
        Eigen::Vector3d dt_r;
        interpKnotResidual(ks, q_res, dt_res, ref_frames[f].ts_vio, kl, kh, al, R_r, dt_r);
        work_frames[f].R_wc = R_r * ref_frames[f].R_wc;
        work_frames[f].p_wc = R_r * ref_frames[f].p_wc + dt_r;
      }
    };

    Eigen::Vector3d plane_e1 = Eigen::Vector3d::Zero();
    Eigen::Vector3d plane_e2 = Eigen::Vector3d::Zero();
    if (joint_plane) {
      io_plane_n.normalize();
      makePlaneTangentBasis(io_plane_n, plane_e1, plane_e2);
      applyKnotsToWorkFrames(knots);
      reprojectFramesFromRays(*ray_cache, io_plane_n, io_plane_d, work_frames, nthreads);
    }

    auto applyRoiSurfelBoost = [&](std::vector<Surfel>& sfs) {
      if (!roi_box || !roi_box->valid || roi_surfel_boost <= 1.01) return;
      int in_cnt = 0;
      for (const auto& s : sfs) {
        if (roi_box->contains(s.p_w, 0.025)) ++in_cnt;
      }
      if (in_cnt >= 25 && in_cnt >= static_cast<int>(sfs.size() * 0.05)) {
        sout.roi_used = true;
        const float boost = static_cast<float>(std::clamp(roi_surfel_boost, 1.0, 4.0));
        const float outside_scale = (in_cnt >= 100) ? 0.70f : 1.0f;
        for (auto& s : sfs) {
          if (roi_box->contains(s.p_w, 0.025)) s.weight *= boost;
          else s.weight *= outside_scale;
        }
      }
    };

    auto extractAndPullSurfels = [&]() -> std::vector<Surfel> {
      std::vector<Surfel> sfs = extractChunkSurfels(
          work_frames, joint_plane ? ray_cache : nullptr,
          opt.chunk_dt_s, opt.surfel_voxel_m,
          opt.min_surfel_pts, opt.min_surfel_frame_span,
          opt.max_surfel_aniso_ratio, opt.max_surfel_ev0,
          joint_plane, io_plane_n, io_plane_d, plane_e1, plane_e2, nthreads);
      applyRoiSurfelBoost(sfs);
      for (int k = 0; k < K; ++k) evalKnotResidual(knots[k], q_res[k], dt_res[k]);
      for (auto& s : sfs) {
        Eigen::Matrix3d R_r;
        Eigen::Vector3d dt_r;
        interpKnotResidual(knots, q_res, dt_res, s.ts, s.k_lo, s.k_hi, s.alpha, R_r, dt_r);
        s.p_w0 = R_r.transpose() * (s.p_w - dt_r);
        s.n_w0 = (R_r.transpose() * s.n_w).normalized();
        if (joint_plane) {
          s.J_plane0 = R_r.transpose() * s.J_plane_cur;
        }
      }
      return sfs;
    };

    // Build spatial hash of optional BA Sigma_3D landmarks once per stage.
    constexpr double kBaCellM = 0.008;
    constexpr double kInvBaCell = 1.0 / kBaCellM;
    std::unordered_map<int64_t, std::vector<int>> ba_grid;
    if (ba_anchors && !ba_anchors->empty() && ba_anchor_weight > 0.0) {
      ba_grid.reserve(ba_anchors->size());
      for (int bi = 0; bi < (int)ba_anchors->size(); ++bi) {
        const auto& p = (*ba_anchors)[(size_t)bi].p_w;
        ba_grid[hashVoxel3((int64_t)std::floor(p.x() * kInvBaCell),
                           (int64_t)std::floor(p.y() * kInvBaCell),
                           (int64_t)std::floor(p.z() * kInvBaCell))].push_back(bi);
      }
    }

    std::vector<Surfel> surfels = extractAndPullSurfels();
    sout.surfels = static_cast<int>(surfels.size());
    if (surfels.size() < 40) return sout;

    auto refresh_surfels_from = [&](const std::vector<KnotPose>& ks, const Eigen::Vector3d& dp_in) {
      for (int k = 0; k < K; ++k) evalKnotResidual(ks[k], q_res[k], dt_res[k]);
      for (auto& s : surfels) {
        Eigen::Matrix3d R_r;
        Eigen::Vector3d dt_r;
        interpKnotResidual(ks, q_res, dt_res, s.ts, s.k_lo, s.k_hi, s.alpha, R_r, dt_r);
        if (joint_plane) {
          s.J_plane_cur = R_r * s.J_plane0;
          s.p_w = R_r * s.p_w0 + dt_r + s.J_plane_cur * dp_in;
        } else {
          s.p_w = R_r * s.p_w0 + dt_r;
        }
        s.n_w = (R_r * s.n_w0).normalized();
      }
    };

    refresh_surfels_from(knots, Eigen::Vector3d::Zero());
    sout.init_med_mm = evalSurfelsCrossSweep(
        surfels, opt.min_time_gap_s, opt.min_chunk_gap, opt.normal_min_dot,
        opt.search_radius_m, opt.search_radius_m * 0.75, nthreads).med_mm;

    struct Pair { int a, b; Eigen::Vector3d n_avg; double w_dir; };

    const double inv_sig_p2pl2 = 1.0 / (opt.sigma_p2pl_m * opt.sigma_p2pl_m);
    const double inv_vis_t2 = 1.0 / (opt.sigma_vis_t_m * opt.sigma_vis_t_m);
    const double vis_r_rad = opt.sigma_vis_r_deg * M_PI / 180.0;
    const double grav_r_rad = opt.sigma_grav_deg * M_PI / 180.0;
    const double inv_vis_r2 = 1.0 / (vis_r_rad * vis_r_rad);
    const double inv_grav_r2 = 1.0 / (grav_r_rad * grav_r_rad);
    const double odom_r_rad = opt.sigma_odom_r_deg * M_PI / 180.0;
    const double pl_ang_rad = opt.sigma_plane_ang_deg * M_PI / 180.0;
    const double inv_pl_ang2 = 1.0 / (pl_ang_rad * pl_ang_rad);
    const double inv_pl_d2 = 1.0 / (opt.sigma_plane_d_m * opt.sigma_plane_d_m);

    // Pause-adaptive per-edge odometry smoothness anchored to true `ref_frames`.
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
    const double max_phi_step = opt.max_step_rot_deg * M_PI / 180.0;
    const double max_t_step = opt.max_step_trans_m;
    const int Ndim = 6 * K + (joint_plane ? 3 : 0);

    bool plane_updated_prev = false;
    for (int outer = 0; outer < opt.outer_iters; ++outer) {
      if (outer > 0 && joint_plane && plane_updated_prev) {
        makePlaneTangentBasis(io_plane_n, plane_e1, plane_e2);
        applyKnotsToWorkFrames(knots);
        reprojectFramesFromRays(*ray_cache, io_plane_n, io_plane_d, work_frames, nthreads);
        surfels = extractAndPullSurfels();
        sout.surfels = static_cast<int>(surfels.size());
        if (surfels.size() < 40) break;
      }
      plane_updated_prev = false;

      Eigen::Vector3d dp_inner = Eigen::Vector3d::Zero();
      const double off_a = joint_plane ? plane_e1.dot(io_plane_n - plane_n_init) : 0.0;
      const double off_b = joint_plane ? plane_e2.dot(io_plane_n - plane_n_init) : 0.0;
      const double off_d = joint_plane ? (io_plane_d - plane_d_init) : 0.0;

      refresh_surfels_from(knots, dp_inner);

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
                  if (sb.chunk_id - sa.chunk_id < opt.min_chunk_gap) continue;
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

      // Directional normal balancing across 26 bins + gentle cross-sweep lag weight.
      std::array<int, 27> bin_cnt{};
      for (const auto& pr : pairs) bin_cnt[normalDirBin26(pr.n_avg)]++;
      int active_bins = 0;
      for (int c : bin_cnt) if (c > 0) ++active_bins;
      const double mean_bin = double(pairs.size()) / std::max(1, active_bins);
      for (auto& pr : pairs) {
        const int c = std::max(1, bin_cnt[normalDirBin26(pr.n_avg)]);
        const double bal = std::clamp(std::sqrt(mean_bin / double(c)), 0.40, 3.50);
        const double lag_s = std::max(0.5, surfels[pr.b].ts - surfels[pr.a].ts);
        const double lag_w = std::clamp(std::sqrt(lag_s / 4.0), 0.75, 1.35);
        pr.w_dir = bal * lag_w * std::min(surfels[pr.a].weight, surfels[pr.b].weight);
      }

      sout.pairs = static_cast<int>(pairs.size());

      // Optional BA Sigma_3D -> laser surfel point-to-plane anchoring (with frame-consistency gate).
      struct BaAnchorLink {
        int s_idx;
        Eigen::Vector3d a_w;
        double w_base; // ba_anchor_weight * s.weight / (n^T Sigma_3D n + sigma_laser^2)
      };
      std::vector<BaAnchorLink> ba_links;
      constexpr double kBaCauchyD = 0.0015;
      constexpr double kBaCauchyD2 = kBaCauchyD * kBaCauchyD;
      constexpr double kBaCauchyInv2 = 1.0 / kBaCauchyD2;
      if (!ba_grid.empty() && ba_anchors && ba_anchor_weight > 0.0) {
        const double r_ba = std::min(kBaCellM, r_search * 1.2);
        const double r_ba2 = r_ba * r_ba;
        ba_links.reserve(std::min<size_t>(surfels.size(), 4096));
        std::vector<double> abs_res;
        abs_res.reserve(std::min<size_t>(surfels.size(), 4096));
        for (int si = 0; si < (int)surfels.size(); ++si) {
          const auto& s = surfels[(size_t)si];
          const int64_t ix0 = (int64_t)std::floor(s.p_w.x() * kInvBaCell);
          const int64_t iy0 = (int64_t)std::floor(s.p_w.y() * kInvBaCell);
          const int64_t iz0 = (int64_t)std::floor(s.p_w.z() * kInvBaCell);
          int best_bi = -1;
          double best_d2 = r_ba2;
          for (int dz = -1; dz <= 1; ++dz) {
            for (int dy = -1; dy <= 1; ++dy) {
              for (int dx = -1; dx <= 1; ++dx) {
                auto it = ba_grid.find(hashVoxel3(ix0 + dx, iy0 + dy, iz0 + dz));
                if (it == ba_grid.end()) continue;
                for (int bi : it->second) {
                  const double d2 = (s.p_w - (*ba_anchors)[(size_t)bi].p_w).squaredNorm();
                  if (d2 < best_d2) {
                    best_d2 = d2;
                    best_bi = bi;
                  }
                }
              }
            }
          }
          if (best_bi < 0) continue;
          const auto& ap = (*ba_anchors)[(size_t)best_bi];
          const double rn = std::fabs(s.n_w.dot(s.p_w - ap.p_w));
          if (rn > 0.006) continue;
          const double var_ba = ap.has_cov
              ? std::clamp(double(s.n_w.transpose() * ap.cov_w * s.n_w), 1.44e-6, 6.25e-4)
              : 6.25e-6;
          const double w_base = ba_anchor_weight * double(s.weight) / (var_ba + 2.5e-7);
          ba_links.push_back({si, ap.p_w, w_base});
          abs_res.push_back(rn);
        }
        if (abs_res.size() >= 15) {
          std::nth_element(abs_res.begin(), abs_res.begin() + abs_res.size() / 2, abs_res.end());
          if (abs_res[abs_res.size() / 2] > 0.0045) {
            ba_links.clear();  // World-frame mismatch safety guard
          }
        } else {
          ba_links.clear();
        }
        sout.ba_pairs = std::max(sout.ba_pairs, static_cast<int>(ba_links.size()));
      }

      // Scale physical laser plane prior with effective pair redundancy (~pairs/150) so the weak
      // (yaw <-> baseline) collinear nullspace at constant standoff stays damped while
      // strong cross-sweep depth discrepancies still solve cleanly.
      const double pl_prior_mult = joint_plane ? std::max(1.0, double(pairs.size()) / 150.0) : 0.0;
      const double w_pl_ang = inv_pl_ang2 * pl_prior_mult;
      const double w_pl_d = inv_pl_d2 * pl_prior_mult;

      auto eval_objective = [&](const std::vector<KnotPose>& ks,
                                const Eigen::Vector3d& dp_in,
                                const std::vector<Pair>& p_list) -> double {
        double cost = 0.0;
        for (const auto& pr : p_list) {
          const auto& sa = surfels[pr.a];
          const auto& sb = surfels[pr.b];
          const Eigen::Vector3d n = (sa.n_w + sb.n_w).normalized();
          const double r = n.dot(sa.p_w - sb.p_w);
          cost += 0.5 * pr.w_dir * inv_sig_p2pl2 * cauchy_d2 * std::log(1.0 + r * r * cauchy_inv2);
        }
        for (const auto& bl : ba_links) {
          const auto& s = surfels[(size_t)bl.s_idx];
          const double r = s.n_w.dot(s.p_w - bl.a_w);
          cost += 0.5 * bl.w_base * kBaCauchyD2 * std::log(1.0 + r * r * kBaCauchyInv2);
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
        if (joint_plane) {
          const double ra = off_a + dp_in[0];
          const double rb = off_b + dp_in[1];
          const double rd = off_d + dp_in[2];
          cost += 0.5 * (w_pl_ang * (ra * ra + rb * rb) + w_pl_d * (rd * rd));
        }
        return cost;
      };

      double lm_damp = 1e-3;
      double cur_cost = eval_objective(knots, dp_inner, pairs);

      for (int inner = 0; inner < opt.inner_iters; ++inner) {
        if (inner > 0) {
          refresh_surfels_from(knots, dp_inner);
          cur_cost = eval_objective(knots, dp_inner, pairs);
        }

        std::vector<std::unordered_map<int64_t, Eigen::Matrix<double, 6, 6>>> tl_H((size_t)nthreads);
        std::vector<Eigen::VectorXd> tl_g((size_t)nthreads, Eigen::VectorXd::Zero(Ndim));
        std::vector<std::vector<Eigen::Matrix<double, 6, 3>>> tl_Hkp((size_t)nthreads);
        std::vector<Eigen::Matrix3d> tl_Hpp((size_t)nthreads, Eigen::Matrix3d::Zero());
        if (joint_plane) {
          for (int t = 0; t < nthreads; ++t) {
            tl_Hkp[t].assign((size_t)K, Eigen::Matrix<double, 6, 3>::Zero());
          }
        }

        auto worker_accum = [&](int tid) {
          auto& Hb = tl_H[tid];
          auto& g_loc = tl_g[tid];
          auto& Hkp_loc = tl_Hkp[tid];
          auto& Hpp_loc = tl_Hpp[tid];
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

            Eigen::RowVector3d Jp = Eigen::RowVector3d::Zero();
            if (joint_plane) {
              Jp = n.transpose() * (sa.J_plane_cur - sb.J_plane_cur);
              g_loc.segment<3>(6 * K) += (w * res) * Jp.transpose();
              Hpp_loc += w * (Jp.transpose() * Jp);
            }

            for (int u = 0; u < nt; ++u) {
              g_loc.segment<6>(kt[u].k * 6) += (w * res) * kt[u].J.transpose();
              if (joint_plane) {
                Hkp_loc[kt[u].k] += w * (kt[u].J.transpose() * Jp);
              }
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

        // Merge thread-local blocks into Hblocks[0], Hkp[0], Hpp[0], and g.
        auto& Hblocks = tl_H[0];
        Eigen::VectorXd g = tl_g[0];
        Eigen::Matrix3d Hpp = tl_Hpp[0];
        for (int t = 1; t < nthreads; ++t) {
          g += tl_g[t];
          if (joint_plane) {
            Hpp += tl_Hpp[t];
            for (int k = 0; k < K; ++k) tl_Hkp[0][k] += tl_Hkp[t][k];
          }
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

        // Optional BA Sigma_3D -> laser surfel anchor normal equations.
        for (const auto& bl : ba_links) {
          const auto& s = surfels[(size_t)bl.s_idx];
          const Eigen::Vector3d& n = s.n_w;
          const double res_ba = n.dot(s.p_w - bl.a_w);
          const double w = (1.0 / (1.0 + res_ba * res_ba * kBaCauchyInv2)) * bl.w_base;
          struct KTermBa { int k; Eigen::Matrix<double, 1, 6> J; };
          KTermBa kt[2];
          int nt = 0;
          auto push_ba = [&](int k_idx, double coeff) {
            if (coeff <= 1e-9) return;
            const Eigen::Vector3d arm = s.p_w - knots[k_idx].c;
            const Eigen::Vector3d j_rot = arm.cross(n) * coeff;
            const Eigen::Vector3d j_tr = n * coeff;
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
          push_ba(s.k_lo, 1.0 - s.alpha);
          if (s.k_hi != s.k_lo) push_ba(s.k_hi, s.alpha);

          Eigen::RowVector3d Jp = Eigen::RowVector3d::Zero();
          if (joint_plane) {
            Jp = n.transpose() * s.J_plane_cur;
            g.segment<3>(6 * K) += (w * res_ba) * Jp.transpose();
            Hpp += w * (Jp.transpose() * Jp);
          }
          for (int u = 0; u < nt; ++u) {
            g.segment<6>(kt[u].k * 6) += (w * res_ba) * kt[u].J.transpose();
            if (joint_plane) {
              tl_Hkp[0][kt[u].k] += w * (kt[u].J.transpose() * Jp);
            }
            for (int v = u; v < nt; ++v) {
              const Eigen::Matrix<double, 6, 6> B = w * (kt[u].J.transpose() * kt[v].J);
              if (kt[u].k <= kt[v].k) add_block(kt[u].k, kt[v].k, B);
              else add_block(kt[v].k, kt[u].k, B.transpose());
            }
          }
        }

        // Visual-BA pose + gravity anchor prior (anchored to true ref_frames!).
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

        // Physical laser plane anchor prior relative to (plane_n_init, plane_d_init),
        // scaled to match effective multi-surfel pair redundancy (~pairs/150) so the weak
        // (yaw <-> baseline) nullspace stays well-conditioned while strong residuals solve freely.
        if (joint_plane) {
          Hpp(0, 0) += w_pl_ang;
          Hpp(1, 1) += w_pl_ang;
          Hpp(2, 2) += w_pl_d;
          g(6 * K + 0) += w_pl_ang * (off_a + dp_inner[0]);
          g(6 * K + 1) += w_pl_ang * (off_b + dp_inner[1]);
          g(6 * K + 2) += w_pl_d * (off_d + dp_inner[2]);
        }

        // True Levenberg-Marquardt damping trial: strictly accept only cost-reducing steps.
        bool step_accepted = false;
        std::vector<Eigen::Triplet<double>> trips;
        trips.reserve(Hblocks.size() * 24 + (joint_plane ? static_cast<size_t>(K) * 18 + 9 : 0));
        for (int trial = 0; trial < 4; ++trial) {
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
          if (joint_plane) {
            for (int k = 0; k < K; ++k) {
              const auto& C = tl_Hkp[0][k];
              for (int r = 0; r < 6; ++r) {
                for (int c = 0; c < 3; ++c) {
                  const double val = C(r, c);
                  if (std::fabs(val) > 1e-18) trips.emplace_back(k * 6 + r, 6 * K + c, val);
                }
              }
            }
            for (int r = 0; r < 3; ++r) {
              for (int c = r; c < 3; ++c) {
                double val = Hpp(r, c);
                if (r == c) val = val * (1.0 + lm_damp) + 1e-6;
                if (std::fabs(val) > 1e-18) trips.emplace_back(6 * K + r, 6 * K + c, val);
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
            if (dphi.norm() > max_phi_step) dphi *= (max_phi_step / dphi.norm());
            if (dt.norm() > max_t_step) dt *= (max_t_step / dt.norm());
            cand[k].R = so3Exp(dphi) * cand[k].R;
            Eigen::JacobiSVD<Eigen::Matrix3d> svd(cand[k].R, Eigen::ComputeFullU | Eigen::ComputeFullV);
            cand[k].R = svd.matrixU() * svd.matrixV().transpose();
            cand[k].c += dt;
          }

          Eigen::Vector3d cand_dp = dp_inner;
          if (joint_plane) {
            Eigen::Vector3d d_pl = dx.segment<3>(6 * K);
            const double ang_n = std::hypot(d_pl[0], d_pl[1]);
            constexpr double kMaxPlAngStep = 0.4 * M_PI / 180.0;
            constexpr double kMaxPlDStep = 0.0015;
            if (ang_n > kMaxPlAngStep) {
              const double sc = kMaxPlAngStep / ang_n;
              d_pl[0] *= sc;
              d_pl[1] *= sc;
            }
            d_pl[2] = std::clamp(d_pl[2], -kMaxPlDStep, kMaxPlDStep);
            cand_dp += d_pl;
            // Keep cumulative plane deviation within physical bounds.
            constexpr double kMaxTotAng = 4.0 * M_PI / 180.0;
            constexpr double kMaxTotD = 0.010;
            const double tot_a = off_a + cand_dp[0];
            const double tot_b = off_b + cand_dp[1];
            const double tot_ang = std::hypot(tot_a, tot_b);
            if (tot_ang > kMaxTotAng) {
              const double sc = kMaxTotAng / tot_ang;
              cand_dp[0] = tot_a * sc - off_a;
              cand_dp[1] = tot_b * sc - off_b;
            }
            const double tot_d = std::clamp(off_d + cand_dp[2], -kMaxTotD, kMaxTotD);
            cand_dp[2] = tot_d - off_d;
            const double cand_base = -(io_plane_d + cand_dp[2]);
            if (cand_base < 0.015 || cand_base > 0.450) {
              cand_dp[2] = dp_inner[2];
            }
          }

          refresh_surfels_from(cand, cand_dp);
          const double new_cost = eval_objective(cand, cand_dp, pairs);
          if (std::isfinite(new_cost) && new_cost < cur_cost) {
            knots = std::move(cand);
            dp_inner = cand_dp;
            cur_cost = new_cost;
            lm_damp = std::max(1e-5, lm_damp * 0.35);
            step_accepted = true;
            break;
          }
          lm_damp = std::min(1e3, lm_damp * 10.0);
        }
        if (!step_accepted) {
          refresh_surfels_from(knots, dp_inner);
          break;
        }
      }

      if (joint_plane && dp_inner.norm() > 1e-9) {
        Eigen::Vector3d n_new = (io_plane_n + dp_inner[0] * plane_e1 + dp_inner[1] * plane_e2).normalized();
        if (n_new.dot(plane_n_init) < 0.0) n_new = -n_new;
        const double d_new = io_plane_d + dp_inner[2];
        if (n_new.allFinite() && std::isfinite(d_new) && -d_new >= 0.015 && -d_new <= 0.450) {
          io_plane_n = n_new;
          io_plane_d = d_new;
          plane_updated_prev = true;
        }
      }
    }

    // Apply final composed poses relative to `ref_frames` and exact final plane reprojection.
    applyKnotsToWorkFrames(knots);
    if (joint_plane) {
      reprojectFramesFromRays(*ray_cache, io_plane_n, io_plane_d, work_frames, nthreads);
    }

    // Recompute final median cross-sweep surfel distance on exact final frames.
    refresh_surfels_from(knots, Eigen::Vector3d::Zero());
    sout.final_med_mm = evalSurfelsCrossSweep(
        surfels, opt.min_time_gap_s, opt.min_chunk_gap, opt.normal_min_dot,
        opt.search_radius_m, opt.search_radius_m * 0.75, nthreads).med_mm;
    return sout;
  }
};

}  // namespace supervins
