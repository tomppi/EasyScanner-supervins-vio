// Host x86_64 shared library wrapping EasyScanner's exact C++ reconstruction core:
//   - ba_snapshot_io.h        (lossless ba_snapshot.bin I/O)
//   - offline_global_raco_ba.h (6-DoF Global BA + Full-Scan Laser Depth + ZNCC refinement)
//   - laser_post_ba_refiner.h  (2-Stage Coarse->Fine Cross-Sweep Laser P2Pl)
//
// Zero duplicated BA/P2Pl math — compiled directly against the Android C++ headers and PoseLib.
#define GLOBAL_RACO_BA_HOST_TEST

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ba_snapshot_io.h"
#include "laser_post_ba_refiner.h"
#include "laser_reflection_cleaner.h"
#include "offline_global_raco_ba.h"
#include "poisson_mesher.h"
#include "prescan_ba_lock_io.h"

namespace {

static bool writeDeltasBin(const char* path, const std::vector<double>& deltas) {
  if (!path || path[0] == '\0' || deltas.empty()) return false;
  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) return false;
  ofs.write(reinterpret_cast<const char*>(deltas.data()),
            static_cast<std::streamsize>(deltas.size() * sizeof(double)));
  return static_cast<bool>(ofs);
}

static bool writeBaPointsPly(
    const char* path,
    const std::vector<supervins::OfflineGlobalRacoBa::OptPoint>& pts,
    bool requireMultiViewVisual) {
  if (!path || path[0] == '\0' || pts.empty()) return false;
  std::vector<const supervins::OfflineGlobalRacoBa::OptPoint*> kept;
  kept.reserve(pts.size());
  for (const auto& op : pts) {
    if (!op.p_w.allFinite()) continue;
    if (requireMultiViewVisual) {
      if (!supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(op) ||
          op.obs_count < 3 || op.max_parallax_deg < 4.0f) {
        continue;
      }
    }
    kept.push_back(&op);
  }
  if (kept.size() < 40 && requireMultiViewVisual) {
    kept.clear();
    for (const auto& op : pts) {
      if (!op.p_w.allFinite()) continue;
      if (op.obs_count < 3 || op.max_parallax_deg < 4.0f || op.rms_reproj_px < 0.0f || op.rms_reproj_px > 2.5f) {
        continue;
      }
      kept.push_back(&op);
    }
  }
  if (kept.empty()) return false;

  FILE* fp = std::fopen(path, "w");
  if (!fp) return false;
  std::fprintf(
      fp,
      "ply\nformat ascii 1.0\n"
      "comment EasyScanner PC-CUDA Global BA 3D landmarks (meters + symmetric Sigma_3D m^2)\n"
      "element vertex %zu\n"
      "property float x\nproperty float y\nproperty float z\n"
      "property uchar red\nproperty uchar green\nproperty uchar blue\n"
      "property float cov_xx\nproperty float cov_xy\nproperty float cov_xz\n"
      "property float cov_yy\nproperty float cov_yz\nproperty float cov_zz\n"
      "end_header\n",
      kept.size());
  for (const auto* op : kept) {
    const bool hq = supervins::OfflineGlobalRacoBa::isHighAccuracyAnchor(*op);
    const int r = hq ? 0 : 110;
    const int g = hq ? 230 : 168;
    const int b = hq ? 255 : 254;
    const float cxx = op->has_cov3d ? op->cov3d_w[0] : 0.0f;
    const float cxy = op->has_cov3d ? op->cov3d_w[1] : 0.0f;
    const float cxz = op->has_cov3d ? op->cov3d_w[2] : 0.0f;
    const float cyy = op->has_cov3d ? op->cov3d_w[3] : 0.0f;
    const float cyz = op->has_cov3d ? op->cov3d_w[4] : 0.0f;
    const float czz = op->has_cov3d ? op->cov3d_w[5] : 0.0f;
    std::fprintf(fp, "%.6f %.6f %.6f %d %d %d %.7g %.7g %.7g %.7g %.7g %.7g\n",
                 op->p_w.x(), op->p_w.y(), op->p_w.z(), r, g, b,
                 cxx, cxy, cxz, cyy, cyz, czz);
  }
  std::fclose(fp);
  return true;
}

static std::string parentDirOf(const std::string& p) {
  const size_t pos = p.find_last_of("/\\");
  return (pos == std::string::npos) ? std::string() : p.substr(0, pos);
}

/// Parses raw 480 Hz `imu.csv` (`a,ts_ns,x,y,z` / `g,ts_ns,x,y,z`).
static bool loadImuCsv(
    const std::string& path,
    supervins::OfflineGlobalRacoBa::ImuStreamData& out) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) return false;
  out.acc.clear();
  out.gyr.clear();
  out.acc.reserve(65536);
  out.gyr.reserve(65536);

  std::string line;
  while (std::getline(ifs, line)) {
    if (line.size() < 9) continue;
    const char tp = line[0];
    if ((tp != 'a' && tp != 'g') || line[1] != ',') continue;
    const char* p = line.c_str() + 2;
    char* ep = nullptr;
    const long long ts_ns = std::strtoll(p, &ep, 10);
    if (ep == p || *ep != ',' || ts_ns <= 0) continue;
    p = ep + 1;
    const double x = std::strtod(p, &ep);
    if (ep == p || *ep != ',') continue;
    p = ep + 1;
    const double y = std::strtod(p, &ep);
    if (ep == p || *ep != ',') continue;
    p = ep + 1;
    const double z = std::strtod(p, &ep);
    if (ep == p) continue;
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    supervins::OfflineGlobalRacoBa::ImuSample s;
    s.ts = static_cast<double>(ts_ns) * 1e-9;
    s.val = Eigen::Vector3d(x, y, z);
    if (tp == 'a') out.acc.push_back(s);
    else out.gyr.push_back(s);
  }
  return out.acc.size() >= 200 && out.gyr.size() >= 200;
}

/// Parses exact VLTR v1 binary header + first KF `(R_IC, t_IC)` from `vio_loop_trace.bin`.
static bool loadVioLoopTraceExtrinsics(
    const std::string& path,
    Eigen::Matrix3d& out_R_IC,
    Eigen::Vector3d& out_t_IC) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;
  char magic[4] = {};
  uint32_t ver = 0;
  double fx640 = 0.0;
  int32_t nkf = 0, nm = 0;
  ifs.read(magic, 4);
  ifs.read(reinterpret_cast<char*>(&ver), 4);
  ifs.read(reinterpret_cast<char*>(&fx640), 8);
  ifs.read(reinterpret_cast<char*>(&nkf), 4);
  ifs.read(reinterpret_cast<char*>(&nm), 4);
  if (!ifs || std::memcmp(magic, "VLTR", 4) != 0 || ver != 1u || nkf < 1) return false;

  // First KF layout (vio_loop_closure.h:3291-3300):
  //   int32 kid (4B) + 3 doubles ts/dist/rot (24B) + p_IinW (24B) + R_WI (72B) +
  //   p_CinW (24B) + R_WC (72B) = 220 bytes before R_IC (72B) + t_IC (24B).
  ifs.seekg(220, std::ios::cur);
  double r_raw[9] = {};
  double t_raw[3] = {};
  ifs.read(reinterpret_cast<char*>(r_raw), sizeof(r_raw));
  ifs.read(reinterpret_cast<char*>(t_raw), sizeof(t_raw));
  if (!ifs) return false;

  Eigen::Matrix3d R_IC;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) R_IC(r, c) = r_raw[r * 3 + c];
  }
  Eigen::Vector3d t_IC(t_raw[0], t_raw[1], t_raw[2]);
  if (!R_IC.allFinite() || !t_IC.allFinite()) return false;
  if (std::fabs(R_IC.determinant() - 1.0) > 0.05 ||
      (R_IC.transpose() * R_IC - Eigen::Matrix3d::Identity()).norm() > 0.05) {
    return false;
  }
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(R_IC, Eigen::ComputeFullU | Eigen::ComputeFullV);
  out_R_IC = svd.matrixU() * svd.matrixV().transpose();
  if (out_R_IC.determinant() < 0.0) {
    Eigen::Matrix3d U = svd.matrixU();
    U.col(2) *= -1.0;
    out_R_IC = U * svd.matrixV().transpose();
  }
  out_t_IC = t_IC;
  return true;
}

/// Auto-discovers `imu.csv` + `vio_loop_trace.bin` from `session_dir` first, then `dirname(snap_path)`.
static std::shared_ptr<supervins::OfflineGlobalRacoBa::ImuStreamData> tryLoadSessionImuData(
    const char* session_dir,
    const char* snap_path) {
  std::vector<std::string> dirs;
  if (session_dir && session_dir[0] != '\0') dirs.emplace_back(session_dir);
  if (snap_path && snap_path[0] != '\0') {
    const std::string sp_dir = parentDirOf(std::string(snap_path));
    if (!sp_dir.empty() && (dirs.empty() || dirs[0] != sp_dir)) {
      dirs.push_back(sp_dir);
    }
  }
  if (dirs.empty()) return nullptr;

  auto imu = std::make_shared<supervins::OfflineGlobalRacoBa::ImuStreamData>();
  bool have_imu = false;
  for (const auto& d : dirs) {
    if (loadImuCsv(d + "/imu.csv", *imu)) {
      have_imu = true;
      break;
    }
  }
  if (!have_imu) return nullptr;

  for (const auto& d : dirs) {
    if (loadVioLoopTraceExtrinsics(d + "/vio_loop_trace.bin", imu->R_IC, imu->t_IC)) {
      imu->has_extrinsics = true;
      return imu;
    }
  }
  return nullptr;
}

}  // namespace

extern "C" {

// Extract callback: given raw grayscale Y8 image (w x h), populates up to max_kp features
// in canonical 640x480 pixel coordinates:
//   out_kp   : 2 * max_kp floats (x, y in canonical 640x480)
//   out_cov  : 3 * max_kp floats (sxx, sxy, syy in canonical 640x480 px^2)
//   out_desc : 128 * max_kp floats (L2-normalized ALIKED descriptors)
// Returns number of extracted keypoints (< 0 on error).
typedef int (*PcExtractCallback)(
    int kf_idx,
    int total_kfs,
    const uint8_t* luma,
    int w,
    int h,
    int max_kp,
    float* out_kp,
    float* out_cov,
    float* out_desc);

// Match callback: given keypoints (canonical cam_w x cam_h) + 128-D descriptors,
// populates out_pairs as [i0, j0, i1, j1, ...] up to max_pairs. Returns match count.
typedef int (*PcMatchCallback)(
    int pair_idx,
    const float* kp0,
    const float* desc0,
    int n0,
    const float* kp1,
    const float* desc1,
    int n1,
    int cam_w,
    int cam_h,
    int* out_pairs,
    int max_pairs);

typedef void (*PcProgressCallback)(const char* stage, int pct, const char* detail);

// V2 Extract callback: additionally outputs `out_rank` (max_kp floats: RaCo ranker_head scores).
typedef int (*PcExtractCallbackV2)(
    int kf_idx,
    int total_kfs,
    const uint8_t* luma,
    int w,
    int h,
    int max_kp,
    float* out_kp,
    float* out_cov,
    float* out_desc,
    float* out_rank);

// V2 Match callback: additionally outputs `out_scores` (max_pairs floats: LightGlue+ confidence scores).
typedef int (*PcMatchCallbackV2)(
    int pair_idx,
    const float* kp0,
    const float* desc0,
    int n0,
    const float* kp1,
    const float* desc1,
    int n1,
    int cam_w,
    int cam_h,
    int* out_pairs,
    float* out_scores,
    int max_pairs);

int pc_ba_snapshot_info(
    const char* snap_path,
    int* out_num_kfs,
    int* out_cam_w,
    int* out_cam_h,
    int* out_has_cam1) {
  if (!snap_path || snap_path[0] == '\0') return -1;
  supervins::OfflineGlobalRacoBa::Snapshot snap;
  if (!supervins::ba_snapshot_io::loadSnapshot(snap_path, snap)) return -2;
  if (out_num_kfs) *out_num_kfs = static_cast<int>(snap.kfs.size());
  if (out_cam_w) *out_cam_w = snap.cam.width;
  if (out_cam_h) *out_cam_h = snap.cam.height;
  if (out_has_cam1) *out_has_cam1 = snap.has_cam1 ? 1 : 0;
  return 0;
}

static int runGlobalBaCore(
    const char* snap_path,
    const char* session_dir,
    double wide_to_vio_td_shift_sec,
    int prefer_cnn_laser,
    int preserve_visual_scale_for_laser,
    int max_kp,
    int enable_zncc,
    const char* backend_label,
    PcExtractCallback extract_cb_v1,
    PcMatchCallback match_cb_v1,
    PcExtractCallbackV2 extract_cb_v2,
    PcMatchCallbackV2 match_cb_v2,
    PcProgressCallback progress_cb,
    const char* out_ply_path,
    const char* out_deltas_path,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap,
    const double* ba_tuning_4 = nullptr,
    bool is_prescan_lock = false,
    const char* out_prescan_lock_path = nullptr,
    int* out_prescan_counts2 = nullptr) {
  using BA = supervins::OfflineGlobalRacoBa;
  if (!snap_path || snap_path[0] == '\0') return -1;

  auto report = [&](const char* stage, int pct, const char* detail) {
    if (progress_cb) progress_cb(stage, pct, detail);
  };

  report("load_snapshot", 10, "Loading ba_snapshot.bin");
  BA::Snapshot snap;
  if (!supervins::ba_snapshot_io::loadSnapshot(snap_path, snap)) {
    if (out_summary && out_summary_cap > 0) {
      std::snprintf(out_summary, static_cast<size_t>(out_summary_cap),
                    "Failed to load ba_snapshot.bin");
    }
    return -2;
  }
  if (snap.kfs.size() < 6) {
    if (out_summary && out_summary_cap > 0) {
      std::snprintf(out_summary, static_cast<size_t>(out_summary_cap),
                    "Too few keyframes (%zu < 6)", snap.kfs.size());
    }
    return 0;
  }

  const int total_kfs = static_cast<int>(snap.kfs.size());
  const int kp_cap = std::clamp(max_kp > 0 ? max_kp : 1536, 256, 2048);
  const int cam_w = snap.cam.width > 0 ? snap.cam.width : 640;
  const int cam_h = snap.cam.height > 0 ? snap.cam.height : 480;

  BA::Options bopt;
  bopt.max_kfs = 0;  // Zero KF thinning — solve ALL keyframes!
  bopt.max_pairs = 0;
  bopt.pass1_iters = 24;
  bopt.pass2_iters = 32;
  bopt.max_points = 0;
  bopt.max_ba_points = 0;
  bopt.max_wide_ba_points = 0;
  // Pure ALL-pairs LightGlue+ on CUDA (winner of 4-way accuracy benchmark: 0.819 mm wall thickness).
  bopt.use_hybrid_cpu_gpu_matcher = false;
  bopt.max_lg_fallback_pairs = 1000000;
  bopt.max_lg_upgrade_pairs = 1000000;
  bopt.use_patch_refine = (enable_zncc != 0);
  bopt.enable_full_img_zncc_completion = (enable_zncc != 0);
  bopt.use_wide_patch_ba = snap.has_cam1 && (enable_zncc != 0);
  bopt.wide_obs_weight = 1.50;
  bopt.include_wide_points_in_output = true;
  bopt.unfreeze_prescan_anchors = true;
  bopt.preserve_visual_scale_for_laser = (preserve_visual_scale_for_laser != 0);
  bopt.offline_backend_label =
      (backend_label && backend_label[0] != '\0') ? std::string(backend_label) : std::string("PC-CUDA Pure-LG+");

  // Auto-load raw 480 Hz IMU + VLTR extrinsics for Phase 5A True VI-BA when available.
  bopt.imu_data = tryLoadSessionImuData(session_dir, snap_path);

  if (is_prescan_lock) {
    // Live Pre-Scan BA Lock mode: fast high-precision PC-CUDA solve over pre-scan keyframes,
    // tightly leveled to live Stereo+IMU gravity (0.29 deg prior) and automatically using
    // calibrated millimeter laser depths when the user swept the laser during pre-scan.
    bopt.max_pairs = 600;
    bopt.pass1_iters = 18;
    bopt.pass2_iters = 20;
    bopt.include_wide_points_in_output = false;
    bopt.grav_sigma_rad = 0.005;
    bopt.max_grav_delta_deg = 6.0;
    int laser_tagged_pts = 0;
    int laser_tagged_kfs = 0;
    for (const auto& kf : snap.kfs) {
      int kf_cnt = 0;
      for (float lz : kf.laser_z_m) {
        if (std::isfinite(lz) && lz >= 0.06f && lz <= 2.50f) ++kf_cnt;
      }
      if (kf_cnt > 0) {
        laser_tagged_pts += kf_cnt;
        ++laser_tagged_kfs;
      }
    }
    const bool use_laser_metric = (laser_tagged_pts >= 20 && laser_tagged_kfs >= 2);
    bopt.use_laser_depth = use_laser_metric;
    if (use_laser_metric) {
      bopt.laser_depth_sigma_min_m = 0.004;
      bopt.laser_depth_sigma_rel = 0.012;
      bopt.min_scale_ratio = 0.88;
      bopt.max_scale_ratio = 1.12;
    } else {
      bopt.min_scale_ratio = 0.92;
      bopt.max_scale_ratio = 1.08;
    }
  }

  // Optional Tier 1/2 calibration auto-tune overrides (`[laser_min_m, laser_rel, grav_sigma_rad, pass2_huber_px]`):
  if (ba_tuning_4) {
    if (std::isfinite(ba_tuning_4[2]) && ba_tuning_4[2] > 1e-5) {
      bopt.grav_sigma_rad = std::clamp(ba_tuning_4[2], 0.005, 0.030);
    }
    if (std::isfinite(ba_tuning_4[3]) && ba_tuning_4[3] > 0.2) {
      bopt.pass2_huber_px = std::clamp(ba_tuning_4[3], 0.70, 2.50);
    }
  }

  std::atomic<int> extracted_count{0};
  if (extract_cb_v2 || extract_cb_v1) {
    bopt.offline_extract_fn = [extract_cb_v1, extract_cb_v2, kp_cap, total_kfs, &extracted_count, progress_cb](
                                  const BA::Keyframe& src,
                                  const BA::Camera& cam,
                                  BA::Keyframe& dst) -> bool {
      if (!src.uw_luma || src.uw_luma->empty() || src.uw_luma_w < 64 || src.uw_luma_h < 64) {
        return false;
      }
      const int idx = extracted_count.fetch_add(1);
      std::vector<float> kp640(static_cast<size_t>(kp_cap) * 2);
      std::vector<float> cov3(static_cast<size_t>(kp_cap) * 3);
      std::vector<float> desc128(static_cast<size_t>(kp_cap) * 128);
      std::vector<float> rank1;
      int nKp = 0;
      if (extract_cb_v2) {
        rank1.assign(static_cast<size_t>(kp_cap), 1.0f);
        nKp = extract_cb_v2(
            idx, total_kfs, src.uw_luma->data(), src.uw_luma_w, src.uw_luma_h, kp_cap,
            kp640.data(), cov3.data(), desc128.data(), rank1.data());
      } else {
        nKp = extract_cb_v1(
            idx, total_kfs, src.uw_luma->data(), src.uw_luma_w, src.uw_luma_h, kp_cap,
            kp640.data(), cov3.data(), desc128.data());
      }
      if (nKp < 14 || nKp > kp_cap) return false;
      kp640.resize(static_cast<size_t>(nKp) * 2);
      cov3.resize(static_cast<size_t>(nKp) * 3);
      desc128.resize(static_cast<size_t>(nKp) * 128);
      if (extract_cb_v2) rank1.resize(static_cast<size_t>(nKp));

      dst = src;
      dst.n_kp = nKp;
      dst.desc_dim = 128;
      dst.kp = std::move(kp640);
      dst.cov = std::move(cov3);
      dst.desc = std::move(desc128);
      if (extract_cb_v2) dst.kp_rank = std::move(rank1);
      else dst.kp_rank.clear();
      dst.un.resize(static_cast<size_t>(nKp) * 2);
      dst.in_roi.assign(static_cast<size_t>(nKp), 0u);
      dst.has_3d.assign(static_cast<size_t>(nKp), 0u);
      dst.p3d_cam.assign(static_cast<size_t>(nKp), Eigen::Vector3f::Zero());
      dst.laser_z_m.assign(static_cast<size_t>(nKp), 0.0f);
      dst.patches.clear();
      dst.patch_valid.clear();
      dst.wide_patch_idx.clear();
      dst.wide_seed_uv.clear();
      dst.wide_patches.clear();

      // Match vio_offline_ba_jni.cpp canonical 640x480 -> cam scaling.
      const float sx = (cam.width > 0) ? (float(cam.width) / 640.0f) : 1.0f;
      const float sy = (cam.height > 0) ? (float(cam.height) / 480.0f) : 1.0f;
      if (std::fabs(sx - 1.0f) > 1e-4f || std::fabs(sy - 1.0f) > 1e-4f) {
        for (int i = 0; i < nKp; ++i) {
          dst.kp[i * 2 + 0] = (dst.kp[i * 2 + 0] + 0.5f) * sx - 0.5f;
          dst.kp[i * 2 + 1] = (dst.kp[i * 2 + 1] + 0.5f) * sy - 0.5f;
          dst.cov[i * 3 + 0] *= sx * sx;
          dst.cov[i * 3 + 1] *= sx * sy;
          dst.cov[i * 3 + 2] *= sy * sy;
        }
      }

      const auto kf_cam = cam.withFocusCorrection(
          src.cam0_fx_sc, src.cam0_fy_sc, src.cam0_dcx, src.cam0_dcy);
      for (int i = 0; i < nKp; ++i) {
        const Eigen::Vector2d un = kf_cam.undistort(dst.kp[i * 2 + 0], dst.kp[i * 2 + 1]);
        dst.un[i * 2 + 0] = float(un.x());
        dst.un[i * 2 + 1] = float(un.y());
      }

      // Preserve ROI flags & live laser depth priors from nearest live keypoint within 4.5 px.
      if (src.n_kp > 0 && src.kp.size() >= static_cast<size_t>(src.n_kp) * 2) {
        const bool haveRoi = (src.in_roi.size() >= static_cast<size_t>(src.n_kp));
        const bool haveLaser = (src.laser_z_m.size() >= static_cast<size_t>(src.n_kp));
        if (haveRoi || haveLaser) {
          constexpr float kMaxRoiDist2 = 4.5f * 4.5f;
          constexpr float kMaxLaserDist2 = 1.8f * 1.8f;
          for (int i = 0; i < nKp; ++i) {
            const float ux = dst.kp[i * 2 + 0];
            const float uy = dst.kp[i * 2 + 1];
            float bestD2 = kMaxRoiDist2;
            int bestK = -1;
            for (int k = 0; k < src.n_kp; ++k) {
              const float dx = ux - src.kp[k * 2 + 0];
              const float dy = uy - src.kp[k * 2 + 1];
              const float d2 = dx * dx + dy * dy;
              if (d2 < bestD2) {
                bestD2 = d2;
                bestK = k;
              }
            }
            if (bestK >= 0) {
              if (haveRoi) dst.in_roi[i] = src.in_roi[bestK];
              if (haveLaser && bestD2 <= kMaxLaserDist2) dst.laser_z_m[i] = src.laser_z_m[bestK];
            }
          }
        }
      }

      // 128-D ALIKED global descriptor (weighted by rank / sqrt(tr(cov)) when kp_rank is present).
      BA::buildWeightedGlobalDesc(dst, dst.global_desc_vec);

      if (progress_cb && ((idx + 1) % 5 == 0 || idx + 1 == total_kfs)) {
        const int pct = 12 + (18 * (idx + 1)) / std::max(1, total_kfs);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "CUDA RaCo+ALIKED: %d / %d keyframes", idx + 1, total_kfs);
        progress_cb("extract_features", pct, buf);
      }
      return true;
    };
  }

  // True Stereo Dual-Camera Wide (cam1) RaCo + ALIKED extraction with bright laser-stripe mask
  // (suppresses moving laser-stripe keypoints on `wide_luma` while keeping 92% of scene features).
  std::atomic<int> wide_extracted_count{0};
  if (snap.has_cam1 && (extract_cb_v2 || extract_cb_v1)) {
    bopt.offline_wide_extract_fn = [extract_cb_v1, extract_cb_v2, kp_cap, total_kfs, &wide_extracted_count, progress_cb](
                                       const BA::Keyframe& src,
                                       const BA::Camera& cam1,
                                       BA::Keyframe& dst) -> bool {
      if (!src.has_wide || !src.wide_luma || src.wide_luma->empty() ||
          src.wide_luma_w < 64 || src.wide_luma_h < 64) {
        return false;
      }
      const int idx = wide_extracted_count.fetch_add(1);
      std::vector<float> kp640(static_cast<size_t>(kp_cap) * 2);
      std::vector<float> cov3(static_cast<size_t>(kp_cap) * 3);
      std::vector<float> desc128(static_cast<size_t>(kp_cap) * 128);
      std::vector<float> rank1;
      int nKp = 0;
      if (extract_cb_v2) {
        rank1.assign(static_cast<size_t>(kp_cap), 1.0f);
        nKp = extract_cb_v2(
            idx + total_kfs, total_kfs * 2, src.wide_luma->data(), src.wide_luma_w, src.wide_luma_h, kp_cap,
            kp640.data(), cov3.data(), desc128.data(), rank1.data());
      } else {
        nKp = extract_cb_v1(
            idx + total_kfs, total_kfs * 2, src.wide_luma->data(), src.wide_luma_w, src.wide_luma_h, kp_cap,
            kp640.data(), cov3.data(), desc128.data());
      }
      if (nKp < 14 || nKp > kp_cap) return false;

      // Suppress keypoints landing directly on the bright moving laser stripe in `wide_luma`
      // (distinguishes sharp laser ridge from uniform bright white plastic via an 8-px surround ring).
      {
        const uint8_t* img = src.wide_luma->data();
        const int W = src.wide_luma_w;
        const int H = src.wide_luma_h;
        const float scx = float(W) / 640.0f;
        const float scy = float(H) / 480.0f;
        int kept = 0;
        for (int i = 0; i < nKp; ++i) {
          const int cx = std::clamp(int((kp640[i * 2 + 0] + 0.5f) * scx), 2, W - 3);
          const int cy = std::clamp(int((kp640[i * 2 + 1] + 0.5f) * scy), 2, H - 3);
          int vmax = 0;
          for (int dy = -2; dy <= 2; ++dy) {
            const uint8_t* row = img + static_cast<size_t>(cy + dy) * static_cast<size_t>(W);
            for (int dx = -2; dx <= 2; ++dx) {
              const int v = row[cx + dx];
              if (v > vmax) vmax = v;
            }
          }
          int ring_sum = 0;
          int ring_cnt = 0;
          for (int dy = -8; dy <= 8; dy += 8) {
            const int yy = std::clamp(cy + dy, 0, H - 1);
            for (int dx = -8; dx <= 8; dx += 8) {
              if (dx == 0 && dy == 0) continue;
              const int xx = std::clamp(cx + dx, 0, W - 1);
              ring_sum += img[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx)];
              ++ring_cnt;
            }
          }
          const float ring_mean = (ring_cnt > 0) ? (float(ring_sum) / float(ring_cnt)) : 0.0f;
          const bool is_laser = (vmax >= 240) || (vmax >= 195 && (float(vmax) - ring_mean) >= 55.0f);
          if (is_laser) continue;
          if (kept != i) {
            kp640[kept * 2 + 0] = kp640[i * 2 + 0];
            kp640[kept * 2 + 1] = kp640[i * 2 + 1];
            cov3[kept * 3 + 0] = cov3[i * 3 + 0];
            cov3[kept * 3 + 1] = cov3[i * 3 + 1];
            cov3[kept * 3 + 2] = cov3[i * 3 + 2];
            std::memcpy(desc128.data() + static_cast<size_t>(kept) * 128,
                        desc128.data() + static_cast<size_t>(i) * 128,
                        128 * sizeof(float));
            if (extract_cb_v2) rank1[kept] = rank1[i];
          }
          ++kept;
        }
        nKp = kept;
        if (nKp < 14) return false;
      }

      kp640.resize(static_cast<size_t>(nKp) * 2);
      cov3.resize(static_cast<size_t>(nKp) * 3);
      desc128.resize(static_cast<size_t>(nKp) * 128);
      if (extract_cb_v2) rank1.resize(static_cast<size_t>(nKp));

      dst.n_kp = nKp;
      dst.desc_dim = 128;
      dst.kp = std::move(kp640);
      dst.cov = std::move(cov3);
      dst.desc = std::move(desc128);
      if (extract_cb_v2) dst.kp_rank = std::move(rank1);
      else dst.kp_rank.clear();
      dst.un.resize(static_cast<size_t>(nKp) * 2);
      dst.in_roi.assign(static_cast<size_t>(nKp), 0u);
      dst.has_3d.assign(static_cast<size_t>(nKp), 0u);
      dst.p3d_cam.assign(static_cast<size_t>(nKp), Eigen::Vector3f::Zero());
      dst.laser_z_m.assign(static_cast<size_t>(nKp), 0.0f);

      const float sx = (cam1.width > 0) ? (float(cam1.width) / 640.0f) : 1.0f;
      const float sy = (cam1.height > 0) ? (float(cam1.height) / 480.0f) : 1.0f;
      if (std::fabs(sx - 1.0f) > 1e-4f || std::fabs(sy - 1.0f) > 1e-4f) {
        for (int i = 0; i < nKp; ++i) {
          dst.kp[i * 2 + 0] = (dst.kp[i * 2 + 0] + 0.5f) * sx - 0.5f;
          dst.kp[i * 2 + 1] = (dst.kp[i * 2 + 1] + 0.5f) * sy - 0.5f;
          dst.cov[i * 3 + 0] *= sx * sx;
          dst.cov[i * 3 + 1] *= sx * sy;
          dst.cov[i * 3 + 2] *= sy * sy;
        }
      }

      const auto kf_cam1 = cam1.withFocusCorrection(
          src.wide_fx_sc, src.wide_fy_sc, src.wide_dcx, src.wide_dcy);
      for (int i = 0; i < nKp; ++i) {
        const Eigen::Vector2d un = kf_cam1.undistort(dst.kp[i * 2 + 0], dst.kp[i * 2 + 1]);
        dst.un[i * 2 + 0] = float(un.x());
        dst.un[i * 2 + 1] = float(un.y());
      }
      BA::buildWeightedGlobalDesc(dst, dst.global_desc_vec);

      if (progress_cb && ((idx + 1) % 10 == 0 || idx + 1 == total_kfs)) {
        const int pct = 53 + (5 * std::min(idx + 1, total_kfs)) / std::max(1, total_kfs);
        char buf[96];
        std::snprintf(buf, sizeof(buf), "CUDA Stereo Wide RaCo+ALIKED: %d / %d KFs", idx + 1, total_kfs);
        progress_cb("extract_wide_features", pct, buf);
      }
      return true;
    };
  }

  // Upgrade #1: Full-Scan Laser Depth Coupling (identical to vio_offline_ba_jni.cpp).
  std::shared_ptr<std::vector<supervins::LaserPostBaRefiner::SessionLaserFrame>> full_scan_laser;
  if (session_dir && session_dir[0] != '\0') {
    auto loaded = supervins::LaserPostBaRefiner::loadSessionLaserFrames(
        std::string(session_dir),
        wide_to_vio_td_shift_sec,
        prefer_cnn_laser != 0,
        snap.live_drift_log.empty() ? nullptr : &snap.live_drift_log);
    bopt.laser_frames_loaded = static_cast<int>(loaded.size());
    if (loaded.size() >= 10) {
      full_scan_laser =
          std::make_shared<std::vector<supervins::LaserPostBaRefiner::SessionLaserFrame>>(std::move(loaded));
      bopt.use_laser_depth = true;
      bopt.laser_depth_sigma_min_m =
          (ba_tuning_4 && std::isfinite(ba_tuning_4[0]) && ba_tuning_4[0] > 1e-5)
              ? std::clamp(ba_tuning_4[0], 0.0006, 0.0050)
              : 0.0015;
      bopt.laser_depth_sigma_rel =
          (ba_tuning_4 && std::isfinite(ba_tuning_4[1]) && ba_tuning_4[1] > 1e-5)
              ? std::clamp(ba_tuning_4[1], 0.003, 0.030)
              : 0.006;
      bopt.post_pass1_laser_depth_fn = [full_scan_laser, progress_cb](
                                           const std::vector<const BA::Keyframe*>& kfs,
                                           const BA::Camera& cam,
                                           const std::vector<std::vector<float>>& work_un,
                                           const std::vector<Eigen::Matrix3d>& R_cw_p1,
                                           const std::vector<Eigen::Vector3d>& t_cw_p1,
                                           std::vector<std::vector<float>>& io_laser_z) {
        if (progress_cb) {
          progress_cb("laser_depth_ba", 58, "Projecting full-scan laser depth into BA keyframes");
        }
        supervins::LaserPostBaRefiner::tagFullScanLaserDepthsForKfs(
            kfs, cam, R_cw_p1, t_cw_p1, *full_scan_laser,
            /*local_time_window_s=*/5.0,
            /*allow_fullscan_fallback=*/true,
            io_laser_z, /*req_threads=*/0, &work_un);
      };
    }
  }

  std::atomic<int> match_counter{0};
  BA::MatchFn matchFn = nullptr;
  if (match_cb_v2) {
    bopt.match_with_scores_fn = [match_cb_v2, cam_w, cam_h, &match_counter, progress_cb](
                                    const float* kp0, const float* d0, int n0,
                                    const float* kp1, const float* d1, int n1,
                                    int* out_pairs, float* out_scores, int max_pairs) -> int {
      const int p_idx = match_counter.fetch_add(1);
      if (progress_cb && (p_idx % 25 == 0)) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "CUDA LightGlue+ matching (%d pairs verified)...", p_idx);
        const int pct = std::min(52, 30 + (p_idx / 25));
        progress_cb("match_pairs", pct, buf);
      }
      return match_cb_v2(p_idx, kp0, d0, n0, kp1, d1, n1, cam_w, cam_h, out_pairs, out_scores, max_pairs);
    };
  } else if (match_cb_v1) {
    matchFn = [match_cb_v1, cam_w, cam_h, &match_counter, progress_cb](
                  const float* kp0, const float* d0, int n0,
                  const float* kp1, const float* d1, int n1,
                  int* out_pairs, int max_pairs) -> int {
      const int p_idx = match_counter.fetch_add(1);
      if (progress_cb && (p_idx % 25 == 0)) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "CUDA LightGlue+ matching (%d pairs verified)...", p_idx);
        const int pct = std::min(52, 30 + (p_idx / 25));
        progress_cb("match_pairs", pct, buf);
      }
      return match_cb_v1(p_idx, kp0, d0, n0, kp1, d1, n1, cam_w, cam_h, out_pairs, max_pairs);
    };
  }

  report("extract_features", 11, "Starting CUDA feature extraction & 6-DoF Global BA");
  const auto res = BA::solve(snap, matchFn, bopt);

  if (out_json && out_json_cap > 0) {
    std::snprintf(out_json, static_cast<size_t>(out_json_cap), "%s", res.json_report.c_str());
  }
  const std::string sum_str = !res.summary.empty()
      ? res.summary
      : (!res.reject_reason.empty() ? res.reject_reason : std::string("unknown"));
  if (out_summary && out_summary_cap > 0) {
    std::snprintf(out_summary, static_cast<size_t>(out_summary_cap), "%s", sum_str.c_str());
  }

  if (is_prescan_lock) {
    if (out_prescan_counts2) {
      out_prescan_counts2[0] = 0;
      out_prescan_counts2[1] = 0;
    }
    if (!res.accepted || res.selected_indices.size() < 6 ||
        res.opt_R_WC.size() != res.selected_indices.size() ||
        res.opt_p_CinW.size() != res.selected_indices.size()) {
      return 0;
    }
    std::vector<BA::OptPoint> live_pts;
    supervins::prescan_ba_lock_io::projectPcPointsToLiveKeypoints(snap, res, live_pts);
    std::vector<uint8_t> blob;
    if (!supervins::prescan_ba_lock_io::serializeLockPayload(
            res.selected_indices, res.opt_R_WC, res.opt_p_CinW, live_pts, blob)) {
      return -3;
    }
    if (out_prescan_lock_path && out_prescan_lock_path[0] != '\0') {
      std::ofstream ofs(out_prescan_lock_path, std::ios::binary | std::ios::trunc);
      if (!ofs.is_open()) return -4;
      ofs.write(reinterpret_cast<const char*>(blob.data()),
                static_cast<std::streamsize>(blob.size()));
      if (!ofs) return -4;
    }
    if (out_prescan_counts2) {
      out_prescan_counts2[0] = static_cast<int>(res.selected_indices.size());
      out_prescan_counts2[1] = static_cast<int>(live_pts.size());
    }
    return static_cast<int>(res.selected_indices.size());
  }

  if (!res.accepted || res.deltas_6dof.size() < 16) {
    return 0;
  }

  if (out_ply_path && out_ply_path[0] != '\0' && !res.opt_points.empty()) {
    writeBaPointsPly(out_ply_path, res.opt_points, preserve_visual_scale_for_laser != 0);
  }
  if (out_deltas_path && out_deltas_path[0] != '\0') {
    if (!writeDeltasBin(out_deltas_path, res.deltas_6dof)) return -3;
  }
  report("global_ba", 65, sum_str.c_str());
  return 1;
}

int pc_run_global_ba(
    const char* snap_path,
    const char* session_dir,
    double wide_to_vio_td_shift_sec,
    int prefer_cnn_laser,
    int preserve_visual_scale_for_laser,
    int max_kp,
    int enable_zncc,
    const char* backend_label,
    PcExtractCallback extract_cb,
    PcMatchCallback match_cb,
    PcProgressCallback progress_cb,
    const char* out_ply_path,
    const char* out_deltas_path,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return runGlobalBaCore(
      snap_path, session_dir, wide_to_vio_td_shift_sec, prefer_cnn_laser,
      preserve_visual_scale_for_laser, max_kp, enable_zncc, backend_label,
      extract_cb, match_cb, nullptr, nullptr, progress_cb,
      out_ply_path, out_deltas_path, out_json, out_json_cap, out_summary, out_summary_cap);
}

int pc_run_global_ba_v2(
    const char* snap_path,
    const char* session_dir,
    double wide_to_vio_td_shift_sec,
    int prefer_cnn_laser,
    int preserve_visual_scale_for_laser,
    int max_kp,
    int enable_zncc,
    const char* backend_label,
    PcExtractCallbackV2 extract_cb,
    PcMatchCallbackV2 match_cb,
    PcProgressCallback progress_cb,
    const char* out_ply_path,
    const char* out_deltas_path,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return runGlobalBaCore(
      snap_path, session_dir, wide_to_vio_td_shift_sec, prefer_cnn_laser,
      preserve_visual_scale_for_laser, max_kp, enable_zncc, backend_label,
      nullptr, nullptr, extract_cb, match_cb, progress_cb,
      out_ply_path, out_deltas_path, out_json, out_json_cap, out_summary, out_summary_cap);
}

int pc_run_global_ba_v3(
    const char* snap_path,
    const char* session_dir,
    double wide_to_vio_td_shift_sec,
    int prefer_cnn_laser,
    int preserve_visual_scale_for_laser,
    int max_kp,
    int enable_zncc,
    const char* backend_label,
    const double* ba_tuning_4,
    PcExtractCallbackV2 extract_cb,
    PcMatchCallbackV2 match_cb,
    PcProgressCallback progress_cb,
    const char* out_ply_path,
    const char* out_deltas_path,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return runGlobalBaCore(
      snap_path, session_dir, wide_to_vio_td_shift_sec, prefer_cnn_laser,
      preserve_visual_scale_for_laser, max_kp, enable_zncc, backend_label,
      nullptr, nullptr, extract_cb, match_cb, progress_cb,
      out_ply_path, out_deltas_path, out_json, out_json_cap, out_summary, out_summary_cap,
      ba_tuning_4);
}

int pc_run_prescan_ba(
    const char* snap_path,
    int max_kp,
    int enable_zncc,
    const char* backend_label,
    PcExtractCallbackV2 extract_cb,
    PcMatchCallbackV2 match_cb,
    const char* out_lock_path,
    int* out_counts2,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return runGlobalBaCore(
      snap_path, /*session_dir=*/"", /*wide_to_vio_td_shift_sec=*/0.0,
      /*prefer_cnn_laser=*/1, /*preserve_visual_scale_for_laser=*/0,
      max_kp, enable_zncc, backend_label,
      nullptr, nullptr, extract_cb, match_cb, nullptr,
      nullptr, nullptr, out_json, out_json_cap, out_summary, out_summary_cap,
      /*ba_tuning_4=*/nullptr,
      /*is_prescan_lock=*/true,
      out_lock_path,
      out_counts2);
}

int pc_run_laser_p2pl_v3(
    const char* session_dir,
    int prefer_cnn_laser,
    double wide_to_vio_td_shift_sec,
    const double* override_plane_4,
    int global_ba_accepted,
    int enable_joint_plane,
    int init_plane_from_ba,
    const double* p2pl_tuning_7,
    int num_threads,
    const char* out_deltas_path,
    double* out_refined_plane_4,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  if (!session_dir || session_dir[0] == '\0') return -1;
  auto frames = supervins::LaserPostBaRefiner::loadSessionLaserFrames(
      std::string(session_dir),
      wide_to_vio_td_shift_sec,
      prefer_cnn_laser != 0,
      /*live_drift_log=*/nullptr,
      override_plane_4);

  if (frames.size() < 25) {
    if (out_summary && out_summary_cap > 0) {
      std::snprintf(out_summary, static_cast<size_t>(out_summary_cap),
                    "Cross-Sweep Laser P2Pl skipped (only %zu laser frames)", frames.size());
    }
    if (out_json && out_json_cap > 0) {
      std::snprintf(out_json, static_cast<size_t>(out_json_cap),
                    "{\"accepted\":false,\"reason\":\"insufficient_laser_frames\",\"frames\":%zu}",
                    frames.size());
    }
    return 0;
  }

  supervins::LaserPostBaRefiner::P2PlRunOptions opts;
  opts.num_threads = num_threads;
  opts.global_ba_accepted = (global_ba_accepted != 0);
  opts.enable_joint_plane = (enable_joint_plane != 0);
  opts.init_plane_from_ba = (init_plane_from_ba != 0);
  opts.init_plane_4 = override_plane_4;
  opts.session_dir = std::string(session_dir);
  if (p2pl_tuning_7) {
    if (std::isfinite(p2pl_tuning_7[0]) && p2pl_tuning_7[0] > 0.0) opts.sigma_plane_d_m = p2pl_tuning_7[0];
    if (std::isfinite(p2pl_tuning_7[1]) && p2pl_tuning_7[1] > 0.0) opts.sigma_plane_ang_deg = p2pl_tuning_7[1];
    if (std::isfinite(p2pl_tuning_7[2]) && p2pl_tuning_7[2] > 0.0) opts.sigma_p2pl_a_m = p2pl_tuning_7[2];
    if (std::isfinite(p2pl_tuning_7[3]) && p2pl_tuning_7[3] > 0.0) opts.sigma_p2pl_b_m = p2pl_tuning_7[3];
    if (std::isfinite(p2pl_tuning_7[4]) && p2pl_tuning_7[4] > 0.0) opts.cauchy_delta_a_m = p2pl_tuning_7[4];
    if (std::isfinite(p2pl_tuning_7[5]) && p2pl_tuning_7[5] > 0.0) opts.cauchy_delta_b_m = p2pl_tuning_7[5];
    if (std::isfinite(p2pl_tuning_7[6]) && p2pl_tuning_7[6] >= 0.0) {
      opts.ba_anchor_weight = std::clamp(p2pl_tuning_7[6], 0.0, 1.5);
    }
  }

  const auto res = supervins::LaserPostBaRefiner::runTwoStageCrossSweepP2Pl(frames, opts);
  if (out_json && out_json_cap > 0) {
    std::snprintf(out_json, static_cast<size_t>(out_json_cap), "%s", res.json_report.c_str());
  }
  if (out_summary && out_summary_cap > 0) {
    std::snprintf(out_summary, static_cast<size_t>(out_summary_cap), "%s", res.summary.c_str());
  }
  if (!res.accepted || res.deltas_6dof.size() < 16) {
    return 0;
  }
  if (res.plane_refined && out_refined_plane_4) {
    for (int i = 0; i < 4; ++i) out_refined_plane_4[i] = res.refined_plane_4[i];
  }
  if (out_deltas_path && out_deltas_path[0] != '\0') {
    if (!writeDeltasBin(out_deltas_path, res.deltas_6dof)) return -3;
  }
  return 1;
}

int pc_run_laser_p2pl_v2(
    const char* session_dir,
    int prefer_cnn_laser,
    double wide_to_vio_td_shift_sec,
    const double* override_plane_4,
    int global_ba_accepted,
    int enable_joint_plane,
    int init_plane_from_ba,
    int num_threads,
    const char* out_deltas_path,
    double* out_refined_plane_4,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return pc_run_laser_p2pl_v3(
      session_dir, prefer_cnn_laser, wide_to_vio_td_shift_sec, override_plane_4,
      global_ba_accepted, enable_joint_plane, init_plane_from_ba,
      /*p2pl_tuning_7=*/nullptr, num_threads, out_deltas_path, out_refined_plane_4,
      out_json, out_json_cap, out_summary, out_summary_cap);
}

int pc_run_laser_p2pl(
    const char* session_dir,
    int prefer_cnn_laser,
    double wide_to_vio_td_shift_sec,
    const double* override_plane_4,
    int num_threads,
    const char* out_deltas_path,
    char* out_json,
    int out_json_cap,
    char* out_summary,
    int out_summary_cap) {
  return pc_run_laser_p2pl_v2(
      session_dir, prefer_cnn_laser, wide_to_vio_td_shift_sec, override_plane_4,
      /*global_ba_accepted=*/1, /*enable_joint_plane=*/0, /*init_plane_from_ba=*/0,
      num_threads, out_deltas_path, nullptr, out_json, out_json_cap, out_summary, out_summary_cap);
}

// Loads posed laser frames with exact rolling-shutter plane reprojection (1:1 parity with P2Pl),
// runs EasyScanner's C++ multi-view dual-ray reflection & outlier cleaner (with optional locked
// 3D scan_box ROI voxel focus), writes packed float32 world-metres XYZ (`[N, 3]`) to
// `out_world_f32_path`, and optionally writes kept camera origins `[N, 3]` to `out_cam_f32_path`.
// Returns > 0 (number of kept points) on success, <= 0 on error.
int pc_export_clean_laser_cloud_v2(
    const char* session_dir,
    int prefer_cnn_laser,
    double wide_to_vio_td_shift_sec,
    const double* override_plane_4,
    const float* scan_box_aabb6,
    int enable_reflection_clean,
    float clean_voxel_mm,
    int sweep_bucket_frames,
    int num_threads,
    const char* out_world_f32_path,
    const char* out_cam_f32_path,
    char* out_json,
    int out_json_cap) {
  if (!session_dir || session_dir[0] == '\0' || !out_world_f32_path || out_world_f32_path[0] == '\0') {
    return -1;
  }
  const auto t0 = std::chrono::steady_clock::now();
  const auto frames = supervins::LaserPostBaRefiner::loadSessionLaserFrames(
      std::string(session_dir),
      wide_to_vio_td_shift_sec,
      prefer_cnn_laser != 0,
      /*live_drift_log=*/nullptr,
      override_plane_4);
  if (frames.empty()) {
    if (out_json && out_json_cap > 0) {
      std::snprintf(out_json, static_cast<size_t>(out_json_cap),
                    "{\"ok\":false,\"reason\":\"no_laser_frames\"}");
    }
    return 0;
  }

  // Determine exact camera-frame laser emitter point L_cam = (-d_m) * n (for dual-ray occlusion).
  bool has_emitter = false;
  Eigen::Vector3d emitter_cam_m = Eigen::Vector3d::Zero();
  bool used_override_plane = false;
  if (override_plane_4 &&
      std::isfinite(override_plane_4[0]) && std::isfinite(override_plane_4[1]) &&
      std::isfinite(override_plane_4[2]) && std::isfinite(override_plane_4[3])) {
    Eigen::Vector3d pn(override_plane_4[0], override_plane_4[1], override_plane_4[2]);
    const double nlen = pn.norm();
    if (nlen > 0.5 && std::fabs(override_plane_4[3]) >= 15.0 && std::fabs(override_plane_4[3]) <= 450.0) {
      pn /= nlen;
      double dm = override_plane_4[3] * 0.001;
      if (dm > 0.0) { pn = -pn; dm = -dm; }
      emitter_cam_m = (-dm) * pn;
      has_emitter = true;
      used_override_plane = true;
    }
  }
  if (!has_emitter) {
    Eigen::Vector3d pn;
    double dm = 0.0, rms = 0.0;
    if (supervins::LaserPostBaRefiner::fitInitialLaserPlaneFromFrames(frames, pn, dm, rms)) {
      emitter_cam_m = (-dm) * pn;
      has_emitter = true;
    }
  }

  size_t total_pts = 0;
  int rs_frames = 0;
  for (const auto& lf : frames) {
    total_pts += lf.pts_cam_m.size();
    if (lf.has_rs) ++rs_frames;
  }
  if (total_pts == 0) return 0;

  std::vector<float> world_xyz;
  std::vector<float> world_cam;
  std::vector<float> world_emit;
  std::vector<int> frame_ids;
  world_xyz.reserve(total_pts * 3);
  world_cam.reserve(total_pts * 3);
  if (has_emitter) world_emit.reserve(total_pts * 3);
  frame_ids.reserve(total_pts);

  for (size_t fi = 0; fi < frames.size(); ++fi) {
    const auto& lf = frames[fi];
    const Eigen::Vector3f cw = lf.p_wc.cast<float>();
    const Eigen::Vector3f ew = has_emitter
        ? Eigen::Vector3f((lf.R_wc * emitter_cam_m + lf.p_wc).cast<float>())
        : Eigen::Vector3f::Zero();
    const int fid_ord = static_cast<int>(fi);
    for (const auto& pc : lf.pts_cam_m) {
      if (!pc.allFinite() || pc.z() < 0.04f || pc.z() > 2.00f) continue;
      const Eigen::Vector3d pw = lf.R_wc * pc.cast<double>() + lf.p_wc;
      if (!pw.allFinite()) continue;
      world_xyz.push_back(static_cast<float>(pw.x()));
      world_xyz.push_back(static_cast<float>(pw.y()));
      world_xyz.push_back(static_cast<float>(pw.z()));
      world_cam.push_back(cw.x());
      world_cam.push_back(cw.y());
      world_cam.push_back(cw.z());
      if (has_emitter) {
        world_emit.push_back(ew.x());
        world_emit.push_back(ew.y());
        world_emit.push_back(ew.z());
      }
      frame_ids.push_back(fid_ord);
    }
  }

  const int n_total = static_cast<int>(frame_ids.size());
  if (n_total <= 0) return 0;

  supervins::laser_clean::CleanReflectionsStats cst;
  cst.totalCount = n_total;
  cst.keptCount = n_total;
  if (enable_reflection_clean != 0) {
    cst = supervins::laser_clean::cleanLaserReflections(
        world_xyz.data(),
        world_cam.data(),
        frame_ids.data(),
        n_total,
        has_emitter ? world_emit.data() : nullptr,
        clean_voxel_mm > 0.5f ? clean_voxel_mm : 2.5f,
        sweep_bucket_frames > 0 ? sweep_bucket_frames : 10,
        num_threads,
        scan_box_aabb6);
  } else {
    cst.bypassReason = "disabled";
  }

  const int n_kept = cst.applied ? cst.keptCount : n_total;
  {
    std::ofstream ofs(out_world_f32_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return -2;
    ofs.write(reinterpret_cast<const char*>(world_xyz.data()),
              static_cast<std::streamsize>(static_cast<size_t>(n_kept) * 3 * sizeof(float)));
    if (!ofs) return -3;
  }
  if (out_cam_f32_path && out_cam_f32_path[0] != '\0') {
    std::ofstream cfs(out_cam_f32_path, std::ios::binary | std::ios::trunc);
    if (!cfs.is_open()) return -4;
    cfs.write(reinterpret_cast<const char*>(world_cam.data()),
              static_cast<std::streamsize>(static_cast<size_t>(n_kept) * 3 * sizeof(float)));
    if (!cfs) return -5;
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_json && out_json_cap > 0) {
    std::snprintf(
        out_json, static_cast<size_t>(out_json_cap),
        "{\"ok\":true,\"frames\":%zu,\"rs_frames\":%d,\"used_override_plane\":%s,"
        "\"has_emitter\":%s,\"total_points\":%d,\"kept_points\":%d,\"dropped_points\":%d,"
        "\"clean_applied\":%s,\"roi_focus_applied\":%s,\"effective_voxel_mm\":%.3f,"
        "\"behind_opaque\":%d,\"ghost_voxel\":%d,"
        "\"carved_air\":%d,\"isolated_speck\":%d,\"bypass_reason\":\"%s\","
        "\"clean_ms\":%.1f,\"elapsed_ms\":%.1f}",
        frames.size(), rs_frames, used_override_plane ? "true" : "false",
        has_emitter ? "true" : "false",
        n_total, n_kept, n_total - n_kept,
        cst.applied ? "true" : "false",
        cst.roiFocusApplied ? "true" : "false",
        static_cast<double>(cst.effectiveVoxelMm),
        cst.behindOpaqueCount, cst.ghostVoxelCount,
        cst.carvedAirCount, cst.isolatedSpeckCount,
        cst.bypassReason.c_str(),
        cst.elapsedMs, elapsed_ms);
  }
  return n_kept;
}

int pc_export_clean_laser_cloud(
    const char* session_dir,
    int prefer_cnn_laser,
    double wide_to_vio_td_shift_sec,
    const double* override_plane_4,
    int enable_reflection_clean,
    float clean_voxel_mm,
    int sweep_bucket_frames,
    int num_threads,
    const char* out_world_f32_path,
    char* out_json,
    int out_json_cap) {
  return pc_export_clean_laser_cloud_v2(
      session_dir, prefer_cnn_laser, wide_to_vio_td_shift_sec, override_plane_4,
      /*scan_box_aabb6=*/nullptr,
      enable_reflection_clean, clean_voxel_mm, sweep_bucket_frames, num_threads,
      out_world_f32_path, /*out_cam_f32_path=*/nullptr, out_json, out_json_cap);
}

// Performs optional voxel fusion (`voxel_fuse_mm`, `cnt >= min_voxel_hits`) on packed float32
// `[N, 3]` world points + camera origins (metres), estimates camera-oriented bilateral-smoothed
// normals, runs Kazhdan Screened Poisson + density trimming (`toMillimetres = true`), and writes
// binary PLY to `out_ply_path`. Returns triangle count > 0 on success, <= 0 on error.
int pc_build_poisson_mesh(
    const char* world_xyz_f32_path,
    const char* world_cam_f32_path,
    int point_count,
    float voxel_fuse_mm,
    int min_voxel_hits,
    int poisson_depth,
    float samples_per_node,
    float point_weight,
    float trim_level,
    int normal_smooth_passes,
    int num_threads,
    const char* out_ply_path,
    char* out_json,
    int out_json_cap) {
  if (!world_xyz_f32_path || world_xyz_f32_path[0] == '\0' ||
      !world_cam_f32_path || world_cam_f32_path[0] == '\0' ||
      !out_ply_path || out_ply_path[0] == '\0') {
    return -1;
  }
  const auto t0 = std::chrono::steady_clock::now();

  std::ifstream f_xyz(world_xyz_f32_path, std::ios::binary | std::ios::ate);
  std::ifstream f_cam(world_cam_f32_path, std::ios::binary | std::ios::ate);
  if (!f_xyz.is_open() || !f_cam.is_open()) {
    if (out_json && out_json_cap > 0) {
      std::snprintf(out_json, static_cast<size_t>(out_json_cap),
                    "{\"ok\":false,\"error\":\"failed_to_open_input_f32\"}");
    }
    return -2;
  }
  const size_t n_xyz_file = static_cast<size_t>(std::max<std::streamoff>(0, f_xyz.tellg())) / (3 * sizeof(float));
  const size_t n_cam_file = static_cast<size_t>(std::max<std::streamoff>(0, f_cam.tellg())) / (3 * sizeof(float));
  size_t n_in = std::min(n_xyz_file, n_cam_file);
  if (point_count > 0) n_in = std::min(n_in, static_cast<size_t>(point_count));
  if (n_in < 12) {
    if (out_json && out_json_cap > 0) {
      std::snprintf(out_json, static_cast<size_t>(out_json_cap),
                    "{\"ok\":false,\"error\":\"too_few_points\",\"input_points\":%zu}", n_in);
    }
    return 0;
  }

  std::vector<float> in_xyz(n_in * 3);
  std::vector<float> in_cam(n_in * 3);
  f_xyz.seekg(0);
  f_cam.seekg(0);
  f_xyz.read(reinterpret_cast<char*>(in_xyz.data()), static_cast<std::streamsize>(n_in * 3 * sizeof(float)));
  f_cam.read(reinterpret_cast<char*>(in_cam.data()), static_cast<std::streamsize>(n_in * 3 * sizeof(float)));
  if (!f_xyz || !f_cam) return -3;

  std::vector<float> fused_xyz;
  std::vector<float> fused_cam;
  const int min_hits = std::max(1, min_voxel_hits);
  if (voxel_fuse_mm > 0.0f && std::isfinite(voxel_fuse_mm)) {
    struct VoxelAcc {
      double x = 0.0, y = 0.0, z = 0.0;
      double cx = 0.0, cy = 0.0, cz = 0.0;
      int cnt = 0;
    };
    const double vox_m = std::clamp(static_cast<double>(voxel_fuse_mm) * 0.001, 0.0001, 0.050);
    const double inv_vox = 1.0 / vox_m;
    std::unordered_map<uint64_t, VoxelAcc> vox;
    vox.reserve(std::min<size_t>(n_in, 600000));
    constexpr int64_t kBias = (1LL << 20);
    for (size_t i = 0; i < n_in; ++i) {
      const float px = in_xyz[i * 3 + 0], py = in_xyz[i * 3 + 1], pz = in_xyz[i * 3 + 2];
      const float cx = in_cam[i * 3 + 0], cy = in_cam[i * 3 + 1], cz = in_cam[i * 3 + 2];
      if (!std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz) ||
          !std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(cz)) continue;
      const int64_t ix = static_cast<int64_t>(std::floor(static_cast<double>(px) * inv_vox)) + kBias;
      const int64_t iy = static_cast<int64_t>(std::floor(static_cast<double>(py) * inv_vox)) + kBias;
      const int64_t iz = static_cast<int64_t>(std::floor(static_cast<double>(pz) * inv_vox)) + kBias;
      const uint64_t key =
          ((static_cast<uint64_t>(ix) & 0x1FFFFFULL) << 42) |
          ((static_cast<uint64_t>(iy) & 0x1FFFFFULL) << 21) |
          (static_cast<uint64_t>(iz) & 0x1FFFFFULL);
      auto& va = vox[key];
      va.x += px; va.y += py; va.z += pz;
      va.cx += cx; va.cy += cy; va.cz += cz;
      va.cnt += 1;
    }
    auto collectFused = [&](int req_hits) {
      fused_xyz.clear();
      fused_cam.clear();
      fused_xyz.reserve(vox.size() * 3);
      fused_cam.reserve(vox.size() * 3);
      for (const auto& kv : vox) {
        const auto& va = kv.second;
        if (va.cnt < req_hits) continue;
        const double inv = 1.0 / static_cast<double>(va.cnt);
        fused_xyz.push_back(static_cast<float>(va.x * inv));
        fused_xyz.push_back(static_cast<float>(va.y * inv));
        fused_xyz.push_back(static_cast<float>(va.z * inv));
        fused_cam.push_back(static_cast<float>(va.cx * inv));
        fused_cam.push_back(static_cast<float>(va.cy * inv));
        fused_cam.push_back(static_cast<float>(va.cz * inv));
      }
    };
    collectFused(min_hits);
    if (fused_xyz.size() / 3 < 100 && min_hits > 1) {
      collectFused(1);
    }
  } else {
    fused_xyz = std::move(in_xyz);
    fused_cam = std::move(in_cam);
  }

  const int n_fused = static_cast<int>(fused_xyz.size() / 3);
  if (n_fused < 12) {
    if (out_json && out_json_cap > 0) {
      std::snprintf(out_json, static_cast<size_t>(out_json_cap),
                    "{\"ok\":false,\"error\":\"too_few_fused_points\",\"input_points\":%zu,\"fused_points\":%d}",
                    n_in, n_fused);
    }
    return 0;
  }

  easyscan::PoissonParams pp;
  pp.depth = std::clamp(poisson_depth > 0 ? poisson_depth : 10, 5, 12);
  pp.samplesPerNode = (std::isfinite(samples_per_node) && samples_per_node > 0.1f) ? samples_per_node : 1.8f;
  pp.pointWeight = (std::isfinite(point_weight) && point_weight >= 0.0f) ? point_weight : 4.5f;
  pp.trimLevel = std::isfinite(trim_level) ? trim_level : 0.55f;
  pp.degree = 2;
  pp.normalSmoothPasses = std::clamp(normal_smooth_passes, 0, 6);
  pp.numThreads = (num_threads > 0) ? std::clamp(num_threads, 1, 16) : 8;
  pp.toMillimetres = true;

  const auto res = easyscan::reconstructPoissonMeshFromCameraPoints(
      fused_xyz.data(), fused_cam.data(), nullptr, nullptr, n_fused, pp, "", std::string(out_ply_path));

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (out_json && out_json_cap > 0) {
    std::snprintf(
        out_json, static_cast<size_t>(out_json_cap),
        "{\"ok\":%s,\"input_points\":%zu,\"fused_points\":%d,"
        "\"vertices\":%d,\"triangles\":%d,\"raw_triangles\":%d,"
        "\"depth\":%d,\"voxel_fuse_mm\":%.3f,\"min_voxel_hits\":%d,"
        "\"density_p50\":%.3f,\"density_p75\":%.3f,\"trim_threshold\":%.3f,"
        "\"normal_ms\":%.1f,\"solve_ms\":%.1f,\"trim_ms\":%.1f,\"write_ms\":%.1f,"
        "\"total_ms\":%.1f,\"elapsed_ms\":%.1f,\"error\":\"%s\"}",
        res.triangles > 0 ? "true" : "false",
        n_in, n_fused,
        res.vertices, res.triangles, res.rawTriangles,
        pp.depth, static_cast<double>(voxel_fuse_mm), min_hits,
        static_cast<double>(res.densityP50), static_cast<double>(res.densityP75),
        static_cast<double>(res.trimThresholdUsed),
        res.normalMs, res.solveMs, res.trimMs, res.writeMs,
        res.totalMs, elapsed_ms, res.errorMsg.c_str());
  }
  return res.triangles;
}

// Built-in bit-exact round-trip test for ba_snapshot_io.h (returns 0 on PASS).
int pc_test_snapshot_roundtrip(const char* tmp_path) {
  using BA = supervins::OfflineGlobalRacoBa;
  if (!tmp_path || tmp_path[0] == '\0') return -1;

  BA::Snapshot a;
  a.cam.fx = 412.5; a.cam.fy = 413.25; a.cam.cx = 319.5; a.cam.cy = 241.0;
  a.cam.width = 640; a.cam.height = 480;
  a.cam.k1 = -0.12; a.cam.k2 = 0.03; a.cam.p1 = 0.001; a.cam.p2 = -0.002;
  a.has_cam1 = true;
  a.cam1.fx = 520.0; a.cam1.fy = 520.0; a.cam1.cx = 320.0; a.cam1.cy = 240.0;
  a.cam1.width = 640; a.cam1.height = 480;

  BA::LiveDriftKnot dk;
  dk.ts = 1234.5; dk.yaw = 0.05; dk.t = Eigen::Vector3d(0.01, -0.02, 0.03);
  dk.q = Eigen::Quaterniond(0.999, 0.01, -0.02, 0.03).normalized();
  dk.has_rot6 = true;
  a.live_drift_log.push_back(dk);

  BA::Keyframe kf;
  kf.ts = 1234.5;
  kf.R_WC_vio = Eigen::AngleAxisd(0.25, Eigen::Vector3d(0.1, 0.2, 0.9).normalized()).toRotationMatrix();
  kf.p_CinW_vio = Eigen::Vector3d(0.12, -0.34, 0.56);
  kf.R_WC_init = kf.R_WC_vio;
  kf.p_CinW_init = Eigen::Vector3d(0.13, -0.33, 0.55);
  kf.is_fixed_anchor = true;
  kf.is_prescan_anchor = false;
  kf.roi_active = true;
  kf.n_kp = 2;
  kf.desc_dim = 64;
  kf.kp = {100.5f, 200.25f, 300.75f, 150.0f};
  kf.un = {-0.5f, -0.1f, 0.0f, -0.2f};
  kf.cov = {1.1f, 0.05f, 1.2f, 0.9f, -0.02f, 1.0f};
  kf.desc.assign(128, 0.125f);
  kf.in_roi = {1u, 0u};
  kf.has_3d = {1u, 0u};
  kf.p3d_cam = {Eigen::Vector3f(0.1f, 0.2f, 0.4f), Eigen::Vector3f::Zero()};
  kf.laser_z_m = {0.41f, 0.0f};
  kf.has_wide = true;
  kf.wide_R_10 = Eigen::Matrix3d::Identity();
  kf.wide_t_10 = Eigen::Vector3d(-0.01492, 0.0, 0.0);
  kf.uw_luma_w = 16; kf.uw_luma_h = 12; kf.uw_luma_scale = 1.5f;
  auto uw = std::make_shared<std::vector<uint8_t>>(16 * 12);
  for (size_t i = 0; i < uw->size(); ++i) (*uw)[i] = static_cast<uint8_t>((i * 37) & 0xFF);
  kf.uw_luma = uw;
  kf.wide_luma_w = 16; kf.wide_luma_h = 12; kf.wide_luma_scale = 3.0f;
  auto wd = std::make_shared<std::vector<uint8_t>>(16 * 12, 0x5Au);
  kf.wide_luma = wd;
  a.kfs.push_back(kf);

  if (!supervins::ba_snapshot_io::saveSnapshot(a, tmp_path)) return -2;

  BA::Snapshot b;
  if (!supervins::ba_snapshot_io::loadSnapshot(tmp_path, b)) return -3;
  std::remove(tmp_path);

  if (b.cam.fx != a.cam.fx || b.cam.k2 != a.cam.k2 || b.has_cam1 != a.has_cam1 ||
      b.live_drift_log.size() != 1 || b.kfs.size() != 1) return -4;
  const auto& kfb = b.kfs[0];
  if (kfb.ts != kf.ts || !kfb.R_WC_vio.isApprox(kf.R_WC_vio, 0.0) ||
      kfb.p_CinW_init != kf.p_CinW_init || kfb.is_fixed_anchor != kf.is_fixed_anchor ||
      kfb.roi_active != kf.roi_active || kfb.has_wide != kf.has_wide ||
      kfb.kp != kf.kp || kfb.cov != kf.cov || kfb.desc != kf.desc ||
      kfb.laser_z_m != kf.laser_z_m || !kfb.uw_luma || *kfb.uw_luma != *kf.uw_luma ||
      !kfb.wide_luma || *kfb.wide_luma != *kf.wide_luma ||
      kfb.wide_t_10 != kf.wide_t_10) {
    return -5;
  }
  return 0;
}

}  // extern "C"
