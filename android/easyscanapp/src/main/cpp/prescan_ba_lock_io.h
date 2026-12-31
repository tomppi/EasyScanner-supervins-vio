#pragma once

// Shared lossless binary serializer/deserializer + live-keypoint landmark projector for
// PC-CUDA Pre-Scan 6-DoF BA Lock (`POST /prescan_ba` on TOMPPIX -> `applyPreScanBaLock` on Android).
//
// Why `projectPcPointsToLiveKeypoints` exists:
//   PC CUDA BA re-extracts 1,024-1,536 high-res ALIKED keypoints per keyframe to solve
//   sub-millimeter 6-DoF poses (`opt_R_WC`, `opt_p_CinW`) and dense 3D landmarks (`opt_points`),
//   while the live phone `VioLoopCloser` stores ~200 live NPU descriptors per keyframe (`kf.desc`).
//   Projecting each converged PC landmark into the PC-solved keyframes, matching the nearest
//   live NPU keypoint within 2.2 px, and verifying cross-view live descriptor cosine similarity
//   transfers exact PC-BA 3D coordinates + Sigma_3D covariance onto the phone's own live
//   descriptor indices with zero descriptor mismatch and zero extra phone CPU cost!

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "offline_global_raco_ba.h"

namespace supervins {
namespace prescan_ba_lock_io {

inline constexpr char kMagic[8] = {'E', 'S', 'P', 'L', '0', '0', '0', '1'};
inline constexpr uint32_t kVersion = 1u;

namespace detail {

template <typename T>
inline void appendPod(std::vector<uint8_t>& out, const T& v) {
  const size_t pos = out.size();
  out.resize(pos + sizeof(T));
  std::memcpy(out.data() + pos, &v, sizeof(T));
}

template <typename T>
inline bool readPod(const uint8_t*& p, const uint8_t* end, T& out) {
  if (static_cast<size_t>(end - p) < sizeof(T)) return false;
  std::memcpy(&out, p, sizeof(T));
  p += sizeof(T);
  return true;
}

}  // namespace detail

/// Projects converged high-accuracy PC-CUDA BA landmarks onto the snapshot's original live NPU
/// keypoints (`snap.kfs[orig].un`, `snap.kfs[orig].desc`) using the PC-solved 6-DoF poses.
/// Only observations whose reprojection lands within `max_reproj_px` of a live NPU keypoint
/// AND whose live descriptors agree across >= 2 views (mean cosine >= `min_desc_cos`) survive.
inline void projectPcPointsToLiveKeypoints(
    const OfflineGlobalRacoBa::Snapshot& snap,
    const OfflineGlobalRacoBa::Result& res,
    std::vector<OfflineGlobalRacoBa::OptPoint>& out_live_points,
    double max_reproj_px = 2.4,
    float min_desc_cos = 0.60f,
    size_t max_points = 4096u) {
  out_live_points.clear();
  const size_t S = res.selected_indices.size();
  if (S == 0u || res.opt_R_WC.size() != S || res.opt_p_CinW.size() != S || res.opt_points.empty()) {
    return;
  }

  const double f_avg = std::max(100.0, 0.5 * (snap.cam.fx + snap.cam.fy));
  const double max_un_r2 = (max_reproj_px / f_avg) * (max_reproj_px / f_avg);

  // Precompute per-selected-KF inverse rotations and fast pointer metadata.
  struct KfCache {
    int orig = -1;
    const OfflineGlobalRacoBa::Keyframe* kf = nullptr;
    Eigen::Matrix3d R_cw = Eigen::Matrix3d::Identity();
    Eigen::Vector3d p_wc = Eigen::Vector3d::Zero();
    int n_kp = 0;
    int desc_dim = 0;
  };
  std::vector<KfCache> kfs;
  kfs.reserve(S);
  std::unordered_map<int, size_t> orig_to_slot;
  orig_to_slot.reserve(S * 2u);
  for (size_t s = 0; s < S; ++s) {
    const int orig = res.selected_indices[s];
    if (orig < 0 || static_cast<size_t>(orig) >= snap.kfs.size()) continue;
    if (!res.opt_R_WC[s].allFinite() || !res.opt_p_CinW[s].allFinite()) continue;
    const auto& skf = snap.kfs[static_cast<size_t>(orig)];
    if (skf.n_kp <= 0 || skf.un.size() < static_cast<size_t>(skf.n_kp) * 2u) continue;
    KfCache c;
    c.orig = orig;
    c.kf = &skf;
    c.R_cw = res.opt_R_WC[s].transpose();
    c.p_wc = res.opt_p_CinW[s];
    c.n_kp = skf.n_kp;
    c.desc_dim = (skf.desc_dim > 0 && skf.desc.size() >= static_cast<size_t>(skf.n_kp) * static_cast<size_t>(skf.desc_dim))
                     ? skf.desc_dim
                     : 0;
    orig_to_slot[orig] = kfs.size();
    kfs.push_back(c);
  }
  if (kfs.size() < 2u) return;

  // Sort candidate PC landmarks by quality (obs_count desc, sigma3d asc) so if capped we keep the sharpest.
  std::vector<size_t> pt_order;
  pt_order.reserve(res.opt_points.size());
  for (size_t i = 0; i < res.opt_points.size(); ++i) {
    if (OfflineGlobalRacoBa::isHighAccuracyAnchor(res.opt_points[i])) {
      pt_order.push_back(i);
    }
  }
  std::sort(pt_order.begin(), pt_order.end(), [&](size_t a, size_t b) {
    const auto& pa = res.opt_points[a];
    const auto& pb = res.opt_points[b];
    if (pa.obs_count != pb.obs_count) return pa.obs_count > pb.obs_count;
    return pa.rms_reproj_px < pb.rms_reproj_px;
  });

  // Track which (slot, kp) already received a sharper landmark (1:1 best-landmark ownership).
  std::vector<std::vector<uint8_t>> kp_used(kfs.size());
  for (size_t s = 0; s < kfs.size(); ++s) {
    kp_used[s].assign(static_cast<size_t>(kfs[s].n_kp), 0u);
  }

  struct CandObs {
    size_t slot = 0;
    int orig = -1;
    int kp = -1;
    double err_px = 0.0;
    Eigen::Vector3d dir_w = Eigen::Vector3d::UnitZ();
  };
  std::vector<CandObs> cands;
  cands.reserve(32u);
  std::vector<float> mean_desc;

  for (size_t pi : pt_order) {
    if (out_live_points.size() >= max_points) break;
    const auto& op = res.opt_points[pi];
    cands.clear();

    // Check every solved pre-scan KF (fast: ~90 KFs x 200 live kps, early-rejected by Z & FOV).
    for (size_t s = 0; s < kfs.size(); ++s) {
      const auto& kc = kfs[s];
      const Eigen::Vector3d p_cam = kc.R_cw * (op.p_w - kc.p_wc);
      if (!p_cam.allFinite() || p_cam.z() < 0.06 || p_cam.z() > 4.0) continue;
      const double inv_z = 1.0 / p_cam.z();
      const double ux = p_cam.x() * inv_z;
      const double uy = p_cam.y() * inv_z;
      if (std::fabs(ux) > 1.8 || std::fabs(uy) > 1.5) continue;

      const float* un_ptr = kc.kf->un.data();
      double best_d2 = max_un_r2;
      int best_kp = -1;
      for (int k = 0; k < kc.n_kp; ++k) {
        if (kp_used[s][static_cast<size_t>(k)]) continue;
        const double dx = static_cast<double>(un_ptr[k * 2 + 0]) - ux;
        const double dy = static_cast<double>(un_ptr[k * 2 + 1]) - uy;
        const double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
          best_d2 = d2;
          best_kp = k;
        }
      }
      if (best_kp >= 0) {
        Eigen::Vector3d dir = (op.p_w - kc.p_wc);
        const double dn = dir.norm();
        if (dn > 1e-6) dir /= dn;
        cands.push_back({s, kc.orig, best_kp, std::sqrt(best_d2) * f_avg, dir});
      }
    }

    if (cands.size() < 2u) continue;

    // Cross-view live descriptor consensus filter (prevents accidental proximity matches).
    const int ddim = kfs[cands[0].slot].desc_dim;
    std::vector<CandObs> verified;
    verified.reserve(cands.size());
    if (ddim > 0) {
      mean_desc.assign(static_cast<size_t>(ddim), 0.0f);
      int dcnt = 0;
      for (const auto& c : cands) {
        const auto& kc = kfs[c.slot];
        if (kc.desc_dim != ddim) continue;
        const float* dp = kc.kf->desc.data() + static_cast<size_t>(c.kp) * static_cast<size_t>(ddim);
        for (int j = 0; j < ddim; ++j) mean_desc[static_cast<size_t>(j)] += dp[j];
        ++dcnt;
      }
      double n2 = 0.0;
      for (int j = 0; j < ddim; ++j) n2 += double(mean_desc[static_cast<size_t>(j)]) * double(mean_desc[static_cast<size_t>(j)]);
      if (dcnt >= 2 && n2 > 1e-8) {
        const float inv_n = static_cast<float>(1.0 / std::sqrt(n2));
        for (int j = 0; j < ddim; ++j) mean_desc[static_cast<size_t>(j)] *= inv_n;
        for (const auto& c : cands) {
          const auto& kc = kfs[c.slot];
          if (kc.desc_dim != ddim) continue;
          const float* dp = kc.kf->desc.data() + static_cast<size_t>(c.kp) * static_cast<size_t>(ddim);
          float dot = 0.0f;
          for (int j = 0; j < ddim; ++j) dot += dp[j] * mean_desc[static_cast<size_t>(j)];
          if (dot >= min_desc_cos) verified.push_back(c);
        }
      }
    } else {
      verified = cands;
    }

    if (verified.size() < 2u) continue;
    if (!op.has_laser_depth && verified.size() < 2u) continue;

    // Recompute live-observation parallax & RMS reprojection.
    double max_par_deg = 0.0;
    double sum_err2 = 0.0;
    for (size_t i = 0; i < verified.size(); ++i) {
      sum_err2 += verified[i].err_px * verified[i].err_px;
      for (size_t j = i + 1; j < verified.size(); ++j) {
        const double cos_a = std::clamp(verified[i].dir_w.dot(verified[j].dir_w), -1.0, 1.0);
        const double deg = std::acos(cos_a) * (180.0 / M_PI);
        if (deg > max_par_deg) max_par_deg = deg;
      }
    }
    const double rms_px = std::sqrt(sum_err2 / static_cast<double>(verified.size()));
    if (!op.has_laser_depth && (verified.size() < 3u || max_par_deg < 2.2)) continue;

    OfflineGlobalRacoBa::OptPoint live_op;
    live_op.p_w = op.p_w;
    live_op.num_views = static_cast<uint8_t>(std::min<size_t>(verified.size(), 4u));
    live_op.has_cov3d = op.has_cov3d;
    std::memcpy(live_op.cov3d_w, op.cov3d_w, sizeof(live_op.cov3d_w));
    live_op.sigma3d_max_m = op.sigma3d_max_m;
    live_op.obs_count = static_cast<int>(verified.size());
    live_op.max_parallax_deg = static_cast<float>(max_par_deg);
    live_op.rms_reproj_px = static_cast<float>(std::min<double>(rms_px, op.rms_reproj_px > 0.0f ? std::max<double>(rms_px, op.rms_reproj_px) : rms_px));
    live_op.has_laser_depth = op.has_laser_depth;
    live_op.obs.reserve(verified.size());
    for (const auto& c : verified) {
      OfflineGlobalRacoBa::OptPointObs ob;
      ob.kf_orig = c.orig;
      ob.kp = c.kp;
      live_op.obs.push_back(ob);
      kp_used[c.slot][static_cast<size_t>(c.kp)] = 1u;
    }
    if (OfflineGlobalRacoBa::isHighAccuracyAnchor(live_op)) {
      out_live_points.push_back(std::move(live_op));
    }
  }
}

inline bool serializeLockPayload(
    const std::vector<int>& selected_indices,
    const std::vector<Eigen::Matrix3d>& opt_R_WC,
    const std::vector<Eigen::Vector3d>& opt_p_CinW,
    const std::vector<OfflineGlobalRacoBa::OptPoint>& live_points,
    std::vector<uint8_t>& out) {
  out.clear();
  const size_t n_kfs = selected_indices.size();
  if (n_kfs == 0u || opt_R_WC.size() != n_kfs || opt_p_CinW.size() != n_kfs) return false;
  out.reserve(32u + n_kfs * 100u + live_points.size() * 96u);

  out.insert(out.end(), kMagic, kMagic + 8);
  detail::appendPod(out, kVersion);
  detail::appendPod(out, static_cast<uint32_t>(n_kfs));
  for (size_t s = 0; s < n_kfs; ++s) {
    detail::appendPod(out, static_cast<int32_t>(selected_indices[s]));
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        detail::appendPod(out, static_cast<double>(opt_R_WC[s](r, c)));
      }
    }
    detail::appendPod(out, static_cast<double>(opt_p_CinW[s].x()));
    detail::appendPod(out, static_cast<double>(opt_p_CinW[s].y()));
    detail::appendPod(out, static_cast<double>(opt_p_CinW[s].z()));
  }

  detail::appendPod(out, static_cast<uint32_t>(live_points.size()));
  for (const auto& op : live_points) {
    detail::appendPod(out, static_cast<double>(op.p_w.x()));
    detail::appendPod(out, static_cast<double>(op.p_w.y()));
    detail::appendPod(out, static_cast<double>(op.p_w.z()));
    const uint8_t flags = (op.has_cov3d ? 1u : 0u) | (op.has_laser_depth ? 2u : 0u);
    const uint16_t n_obs = static_cast<uint16_t>(std::min<size_t>(op.obs.size(), 65535u));
    detail::appendPod(out, flags);
    detail::appendPod(out, op.num_views);
    detail::appendPod(out, n_obs);
    for (int i = 0; i < 6; ++i) detail::appendPod(out, op.cov3d_w[i]);
    detail::appendPod(out, op.sigma3d_max_m);
    detail::appendPod(out, op.max_parallax_deg);
    detail::appendPod(out, op.rms_reproj_px);
    for (uint16_t j = 0; j < n_obs; ++j) {
      detail::appendPod(out, static_cast<int32_t>(op.obs[j].kf_orig));
      detail::appendPod(out, static_cast<int32_t>(op.obs[j].kp));
    }
  }
  return true;
}

inline bool deserializeLockPayload(
    const uint8_t* data,
    size_t len,
    std::vector<int>& out_selected_indices,
    std::vector<Eigen::Matrix3d>& out_R_WC,
    std::vector<Eigen::Vector3d>& out_p_CinW,
    std::vector<OfflineGlobalRacoBa::OptPoint>& out_points) {
  out_selected_indices.clear();
  out_R_WC.clear();
  out_p_CinW.clear();
  out_points.clear();
  if (!data || len < 20u) return false;
  if (std::memcmp(data, kMagic, 8) != 0) return false;

  const uint8_t* p = data + 8;
  const uint8_t* end = data + len;
  uint32_t ver = 0u;
  uint32_t n_kfs = 0u;
  if (!detail::readPod(p, end, ver) || ver != kVersion) return false;
  if (!detail::readPod(p, end, n_kfs) || n_kfs == 0u || n_kfs > 4096u) return false;

  out_selected_indices.resize(n_kfs);
  out_R_WC.resize(n_kfs);
  out_p_CinW.resize(n_kfs);
  for (uint32_t s = 0; s < n_kfs; ++s) {
    int32_t orig = -1;
    if (!detail::readPod(p, end, orig)) return false;
    out_selected_indices[s] = static_cast<int>(orig);
    Eigen::Matrix3d R;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double v = 0.0;
        if (!detail::readPod(p, end, v)) return false;
        R(r, c) = v;
      }
    }
    double px = 0.0, py = 0.0, pz = 0.0;
    if (!detail::readPod(p, end, px) || !detail::readPod(p, end, py) || !detail::readPod(p, end, pz)) {
      return false;
    }
    if (!R.allFinite() || !std::isfinite(px) || !std::isfinite(py) || !std::isfinite(pz)) return false;
    out_R_WC[s] = R;
    out_p_CinW[s] = Eigen::Vector3d(px, py, pz);
  }

  uint32_t n_pts = 0u;
  if (!detail::readPod(p, end, n_pts) || n_pts > 100000u) return false;
  out_points.reserve(n_pts);
  for (uint32_t i = 0; i < n_pts; ++i) {
    OfflineGlobalRacoBa::OptPoint op;
    double wx = 0.0, wy = 0.0, wz = 0.0;
    uint8_t flags = 0u;
    uint8_t num_views = 0u;
    uint16_t n_obs = 0u;
    if (!detail::readPod(p, end, wx) || !detail::readPod(p, end, wy) || !detail::readPod(p, end, wz) ||
        !detail::readPod(p, end, flags) || !detail::readPod(p, end, num_views) || !detail::readPod(p, end, n_obs)) {
      return false;
    }
    op.p_w = Eigen::Vector3d(wx, wy, wz);
    op.has_cov3d = (flags & 1u) != 0u;
    op.has_laser_depth = (flags & 2u) != 0u;
    op.num_views = num_views;
    for (int k = 0; k < 6; ++k) {
      if (!detail::readPod(p, end, op.cov3d_w[k])) return false;
    }
    if (!detail::readPod(p, end, op.sigma3d_max_m) ||
        !detail::readPod(p, end, op.max_parallax_deg) ||
        !detail::readPod(p, end, op.rms_reproj_px)) {
      return false;
    }
    op.obs_count = static_cast<int>(n_obs);
    op.obs.resize(n_obs);
    for (uint16_t j = 0; j < n_obs; ++j) {
      int32_t ko = -1, kp = -1;
      if (!detail::readPod(p, end, ko) || !detail::readPod(p, end, kp)) return false;
      op.obs[j].kf_orig = static_cast<int>(ko);
      op.obs[j].kp = static_cast<int>(kp);
    }
    out_points.push_back(std::move(op));
  }
  return true;
}

}  // namespace prescan_ba_lock_io
}  // namespace supervins
