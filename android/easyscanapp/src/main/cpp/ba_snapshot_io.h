#pragma once

// Header-only lossless binary serializer/deserializer for OfflineGlobalRacoBa::Snapshot.
// Shared 1:1 between Android JNI (writes ba_snapshot.bin on scan finish) and pc-worker
// (loads ba_snapshot.bin on the CUDA GPU box to run exact C++ Global BA + Laser P2Pl).

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "offline_global_raco_ba.h"

namespace supervins {
namespace ba_snapshot_io {

inline constexpr char kMagic[8] = {'E', 'S', 'B', 'A', '0', '0', '0', '1'};
inline constexpr uint32_t kVersion = 1;

template <typename T>
inline bool writePod(std::ostream& os, const T& v) {
  os.write(reinterpret_cast<const char*>(&v), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(os);
}

template <typename T>
inline bool readPod(std::istream& is, T& v) {
  is.read(reinterpret_cast<char*>(&v), static_cast<std::streamsize>(sizeof(T)));
  return static_cast<bool>(is);
}

template <typename T>
inline bool writeVec(std::ostream& os, const std::vector<T>& vec) {
  const uint32_t n = static_cast<uint32_t>(vec.size());
  if (!writePod(os, n)) return false;
  if (n > 0) {
    os.write(reinterpret_cast<const char*>(vec.data()),
             static_cast<std::streamsize>(static_cast<size_t>(n) * sizeof(T)));
  }
  return static_cast<bool>(os);
}

template <typename T>
inline bool readVec(std::istream& is, std::vector<T>& vec, uint32_t max_elems = 64u * 1024u * 1024u) {
  uint32_t n = 0;
  if (!readPod(is, n) || n > max_elems) return false;
  vec.resize(n);
  if (n > 0) {
    is.read(reinterpret_cast<char*>(vec.data()),
            static_cast<std::streamsize>(static_cast<size_t>(n) * sizeof(T)));
  }
  return static_cast<bool>(is);
}

inline bool writeMat3d(std::ostream& os, const Eigen::Matrix3d& M) {
  double buf[9];
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      buf[r * 3 + c] = M(r, c);
    }
  }
  os.write(reinterpret_cast<const char*>(buf), sizeof(buf));
  return static_cast<bool>(os);
}

inline bool readMat3d(std::istream& is, Eigen::Matrix3d& M) {
  double buf[9];
  is.read(reinterpret_cast<char*>(buf), sizeof(buf));
  if (!is) return false;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      M(r, c) = buf[r * 3 + c];
    }
  }
  return true;
}

inline bool writeVec3d(std::ostream& os, const Eigen::Vector3d& v) {
  const double buf[3] = {v.x(), v.y(), v.z()};
  os.write(reinterpret_cast<const char*>(buf), sizeof(buf));
  return static_cast<bool>(os);
}

inline bool readVec3d(std::istream& is, Eigen::Vector3d& v) {
  double buf[3];
  is.read(reinterpret_cast<char*>(buf), sizeof(buf));
  if (!is) return false;
  v = Eigen::Vector3d(buf[0], buf[1], buf[2]);
  return true;
}

inline bool writeCamera(std::ostream& os, const OfflineGlobalRacoBa::Camera& cam) {
  return writePod(os, cam.fx) &&
         writePod(os, cam.fy) &&
         writePod(os, cam.cx) &&
         writePod(os, cam.cy) &&
         writePod(os, static_cast<int32_t>(cam.width)) &&
         writePod(os, static_cast<int32_t>(cam.height)) &&
         writePod(os, cam.k1) &&
         writePod(os, cam.k2) &&
         writePod(os, cam.p1) &&
         writePod(os, cam.p2);
}

inline bool readCamera(std::istream& is, OfflineGlobalRacoBa::Camera& cam) {
  int32_t w = 0, h = 0;
  if (!readPod(is, cam.fx) ||
      !readPod(is, cam.fy) ||
      !readPod(is, cam.cx) ||
      !readPod(is, cam.cy) ||
      !readPod(is, w) ||
      !readPod(is, h) ||
      !readPod(is, cam.k1) ||
      !readPod(is, cam.k2) ||
      !readPod(is, cam.p1) ||
      !readPod(is, cam.p2)) {
    return false;
  }
  cam.width = w;
  cam.height = h;
  return true;
}

inline bool writeKeyframe(std::ostream& os, const OfflineGlobalRacoBa::Keyframe& kf) {
  if (!writePod(os, kf.ts)) return false;
  if (!writeMat3d(os, kf.R_WC_vio) || !writeVec3d(os, kf.p_CinW_vio)) return false;
  if (!writeMat3d(os, kf.R_WC_init) || !writeVec3d(os, kf.p_CinW_init)) return false;

  const uint8_t flags =
      (kf.is_fixed_anchor ? 1u : 0u) |
      (kf.is_prescan_anchor ? 2u : 0u) |
      (kf.roi_active ? 4u : 0u) |
      (kf.has_wide ? 8u : 0u);
  if (!writePod(os, flags)) return false;
  if (!writePod(os, static_cast<int32_t>(kf.n_kp))) return false;
  if (!writePod(os, static_cast<int32_t>(kf.desc_dim))) return false;

  if (!writeVec(os, kf.kp)) return false;
  if (!writeVec(os, kf.un)) return false;
  if (!writeVec(os, kf.cov)) return false;
  if (!writeVec(os, kf.desc)) return false;
  if (!writeVec(os, kf.in_roi)) return false;
  if (!writeVec(os, kf.has_3d)) return false;

  const uint32_t n_p3d = static_cast<uint32_t>(kf.p3d_cam.size());
  if (!writePod(os, n_p3d)) return false;
  if (n_p3d > 0) {
    std::vector<float> flat(static_cast<size_t>(n_p3d) * 3);
    for (uint32_t i = 0; i < n_p3d; ++i) {
      flat[static_cast<size_t>(i) * 3 + 0] = kf.p3d_cam[i].x();
      flat[static_cast<size_t>(i) * 3 + 1] = kf.p3d_cam[i].y();
      flat[static_cast<size_t>(i) * 3 + 2] = kf.p3d_cam[i].z();
    }
    os.write(reinterpret_cast<const char*>(flat.data()),
             static_cast<std::streamsize>(flat.size() * sizeof(float)));
    if (!os) return false;
  }

  if (!writeVec(os, kf.laser_z_m)) return false;
  if (!writePod(os, kf.patch_scale)) return false;
  if (!writeVec(os, kf.patches)) return false;
  if (!writeVec(os, kf.patch_valid)) return false;

  if (!writePod(os, kf.cam0_fx_sc) || !writePod(os, kf.cam0_fy_sc) ||
      !writePod(os, kf.cam0_dcx) || !writePod(os, kf.cam0_dcy)) {
    return false;
  }

  if (!writeMat3d(os, kf.wide_R_10) || !writeVec3d(os, kf.wide_t_10)) return false;
  if (!writePod(os, kf.wide_fx_sc) || !writePod(os, kf.wide_fy_sc) ||
      !writePod(os, kf.wide_dcx) || !writePod(os, kf.wide_dcy) ||
      !writePod(os, kf.wide_patch_scale)) {
    return false;
  }
  if (!writeVec(os, kf.wide_patch_idx)) return false;
  if (!writeVec(os, kf.wide_seed_uv)) return false;
  if (!writeVec(os, kf.wide_patches)) return false;

  os.write(reinterpret_cast<const char*>(kf.global_desc),
           static_cast<std::streamsize>(sizeof(kf.global_desc)));
  if (!os) return false;
  if (!writeVec(os, kf.global_desc_vec)) return false;

  if (!writePod(os, static_cast<int32_t>(kf.uw_luma_w)) ||
      !writePod(os, static_cast<int32_t>(kf.uw_luma_h)) ||
      !writePod(os, kf.uw_luma_scale)) {
    return false;
  }
  const uint32_t uw_bytes = kf.uw_luma ? static_cast<uint32_t>(kf.uw_luma->size()) : 0u;
  if (!writePod(os, uw_bytes)) return false;
  if (uw_bytes > 0) {
    os.write(reinterpret_cast<const char*>(kf.uw_luma->data()),
             static_cast<std::streamsize>(uw_bytes));
    if (!os) return false;
  }

  if (!writePod(os, static_cast<int32_t>(kf.wide_luma_w)) ||
      !writePod(os, static_cast<int32_t>(kf.wide_luma_h)) ||
      !writePod(os, kf.wide_luma_scale)) {
    return false;
  }
  const uint32_t wide_bytes = kf.wide_luma ? static_cast<uint32_t>(kf.wide_luma->size()) : 0u;
  if (!writePod(os, wide_bytes)) return false;
  if (wide_bytes > 0) {
    os.write(reinterpret_cast<const char*>(kf.wide_luma->data()),
             static_cast<std::streamsize>(wide_bytes));
    if (!os) return false;
  }
  return true;
}

inline bool readKeyframe(std::istream& is, OfflineGlobalRacoBa::Keyframe& kf) {
  if (!readPod(is, kf.ts)) return false;
  if (!readMat3d(is, kf.R_WC_vio) || !readVec3d(is, kf.p_CinW_vio)) return false;
  if (!readMat3d(is, kf.R_WC_init) || !readVec3d(is, kf.p_CinW_init)) return false;

  uint8_t flags = 0;
  int32_t n_kp = 0, desc_dim = 0;
  if (!readPod(is, flags) || !readPod(is, n_kp) || !readPod(is, desc_dim)) return false;
  if (n_kp < 0 || n_kp > 200000 || desc_dim < 0 || desc_dim > 2048) return false;
  kf.is_fixed_anchor = (flags & 1u) != 0;
  kf.is_prescan_anchor = (flags & 2u) != 0;
  kf.roi_active = (flags & 4u) != 0;
  kf.has_wide = (flags & 8u) != 0;
  kf.n_kp = n_kp;
  kf.desc_dim = desc_dim;

  if (!readVec(is, kf.kp) || !readVec(is, kf.un) || !readVec(is, kf.cov) ||
      !readVec(is, kf.desc) || !readVec(is, kf.in_roi) || !readVec(is, kf.has_3d)) {
    return false;
  }

  uint32_t n_p3d = 0;
  if (!readPod(is, n_p3d) || n_p3d > 200000u) return false;
  kf.p3d_cam.resize(n_p3d);
  if (n_p3d > 0) {
    std::vector<float> flat(static_cast<size_t>(n_p3d) * 3);
    is.read(reinterpret_cast<char*>(flat.data()),
            static_cast<std::streamsize>(flat.size() * sizeof(float)));
    if (!is) return false;
    for (uint32_t i = 0; i < n_p3d; ++i) {
      kf.p3d_cam[i] = Eigen::Vector3f(
          flat[static_cast<size_t>(i) * 3 + 0],
          flat[static_cast<size_t>(i) * 3 + 1],
          flat[static_cast<size_t>(i) * 3 + 2]);
    }
  }

  if (!readVec(is, kf.laser_z_m) || !readPod(is, kf.patch_scale) ||
      !readVec(is, kf.patches) || !readVec(is, kf.patch_valid)) {
    return false;
  }

  if (!readPod(is, kf.cam0_fx_sc) || !readPod(is, kf.cam0_fy_sc) ||
      !readPod(is, kf.cam0_dcx) || !readPod(is, kf.cam0_dcy)) {
    return false;
  }

  if (!readMat3d(is, kf.wide_R_10) || !readVec3d(is, kf.wide_t_10)) return false;
  if (!readPod(is, kf.wide_fx_sc) || !readPod(is, kf.wide_fy_sc) ||
      !readPod(is, kf.wide_dcx) || !readPod(is, kf.wide_dcy) ||
      !readPod(is, kf.wide_patch_scale)) {
    return false;
  }
  if (!readVec(is, kf.wide_patch_idx) || !readVec(is, kf.wide_seed_uv) ||
      !readVec(is, kf.wide_patches)) {
    return false;
  }

  is.read(reinterpret_cast<char*>(kf.global_desc),
          static_cast<std::streamsize>(sizeof(kf.global_desc)));
  if (!is) return false;
  if (!readVec(is, kf.global_desc_vec)) return false;

  int32_t uw_w = 0, uw_h = 0;
  uint32_t uw_bytes = 0;
  if (!readPod(is, uw_w) || !readPod(is, uw_h) || !readPod(is, kf.uw_luma_scale) ||
      !readPod(is, uw_bytes) || uw_bytes > 32u * 1024u * 1024u) {
    return false;
  }
  kf.uw_luma_w = uw_w;
  kf.uw_luma_h = uw_h;
  if (uw_bytes > 0) {
    auto buf = std::make_shared<std::vector<uint8_t>>(uw_bytes);
    is.read(reinterpret_cast<char*>(buf->data()), static_cast<std::streamsize>(uw_bytes));
    if (!is) return false;
    kf.uw_luma = std::move(buf);
  } else {
    kf.uw_luma.reset();
  }

  int32_t wide_w = 0, wide_h = 0;
  uint32_t wide_bytes = 0;
  if (!readPod(is, wide_w) || !readPod(is, wide_h) || !readPod(is, kf.wide_luma_scale) ||
      !readPod(is, wide_bytes) || wide_bytes > 32u * 1024u * 1024u) {
    return false;
  }
  kf.wide_luma_w = wide_w;
  kf.wide_luma_h = wide_h;
  if (wide_bytes > 0) {
    auto buf = std::make_shared<std::vector<uint8_t>>(wide_bytes);
    is.read(reinterpret_cast<char*>(buf->data()), static_cast<std::streamsize>(wide_bytes));
    if (!is) return false;
    kf.wide_luma = std::move(buf);
  } else {
    kf.wide_luma.reset();
  }
  return true;
}

inline bool saveSnapshot(const OfflineGlobalRacoBa::Snapshot& snap, const std::string& path) {
  if (path.empty()) return false;
  const std::string tmp_path = path + ".tmp";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;

    ofs.write(kMagic, sizeof(kMagic));
    if (!writePod(ofs, kVersion)) return false;
    const uint8_t has_cam1 = snap.has_cam1 ? 1u : 0u;
    if (!writeCamera(ofs, snap.cam) || !writeCamera(ofs, snap.cam1) || !writePod(ofs, has_cam1)) {
      return false;
    }

    const uint32_t n_drift = static_cast<uint32_t>(snap.live_drift_log.size());
    if (!writePod(ofs, n_drift)) return false;
    for (const auto& dk : snap.live_drift_log) {
      const uint8_t h6 = dk.has_rot6 ? 1u : 0u;
      const double qbuf[4] = {dk.q.w(), dk.q.x(), dk.q.y(), dk.q.z()};
      if (!writePod(ofs, dk.ts) || !writePod(ofs, dk.yaw) || !writeVec3d(ofs, dk.t) ||
          !ofs.write(reinterpret_cast<const char*>(qbuf), sizeof(qbuf)) || !writePod(ofs, h6)) {
        return false;
      }
    }

    const uint32_t n_kfs = static_cast<uint32_t>(snap.kfs.size());
    if (!writePod(ofs, n_kfs)) return false;
    for (const auto& kf : snap.kfs) {
      if (!writeKeyframe(ofs, kf)) return false;
    }
    ofs.flush();
    if (!ofs.good()) {
      ofs.close();
      std::remove(tmp_path.c_str());
      return false;
    }
  }
  std::remove(path.c_str());
  if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return false;
  }
  return true;
}

inline bool loadSnapshot(const std::string& path, OfflineGlobalRacoBa::Snapshot& out) {
  out = OfflineGlobalRacoBa::Snapshot{};
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) return false;

  char magic[8] = {};
  ifs.read(magic, sizeof(magic));
  if (!ifs || std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) return false;

  uint32_t version = 0;
  if (!readPod(ifs, version) || version != kVersion) return false;

  uint8_t has_cam1 = 0;
  if (!readCamera(ifs, out.cam) || !readCamera(ifs, out.cam1) || !readPod(ifs, has_cam1)) {
    return false;
  }
  out.has_cam1 = (has_cam1 != 0);

  uint32_t n_drift = 0;
  if (!readPod(ifs, n_drift) || n_drift > 500000u) return false;
  out.live_drift_log.resize(n_drift);
  for (uint32_t i = 0; i < n_drift; ++i) {
    auto& dk = out.live_drift_log[i];
    double qbuf[4] = {1.0, 0.0, 0.0, 0.0};
    uint8_t h6 = 0;
    if (!readPod(ifs, dk.ts) || !readPod(ifs, dk.yaw) || !readVec3d(ifs, dk.t) ||
        !ifs.read(reinterpret_cast<char*>(qbuf), sizeof(qbuf)) || !readPod(ifs, h6)) {
      return false;
    }
    dk.q = Eigen::Quaterniond(qbuf[0], qbuf[1], qbuf[2], qbuf[3]);
    dk.has_rot6 = (h6 != 0);
  }

  uint32_t n_kfs = 0;
  if (!readPod(ifs, n_kfs) || n_kfs > 50000u) return false;
  out.kfs.resize(n_kfs);
  for (uint32_t i = 0; i < n_kfs; ++i) {
    if (!readKeyframe(ifs, out.kfs[i])) return false;
  }
  return true;
}

}  // namespace ba_snapshot_io
}  // namespace supervins
