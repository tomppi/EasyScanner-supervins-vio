#pragma once

// Header-only lossless binary serializer/deserializer for OfflineGlobalRacoBa::Snapshot.
// Shared 1:1 between Android JNI (writes ba_snapshot.bin on scan finish) and pc-worker
// (loads ba_snapshot.bin on the CUDA GPU box to run exact C++ Global BA + Laser P2Pl).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "offline_global_raco_ba.h"

namespace supervins {
namespace ba_snapshot_io {

inline constexpr char kMagic[8] = {'E', 'S', 'B', 'A', '0', '0', '0', '1'};
inline constexpr uint32_t kVersion = 2;
inline constexpr uint8_t kLumaCodecRaw = 0;
inline constexpr uint8_t kLumaCodecMedRice = 1;

namespace detail {

inline int medPredict(int a, int b, int c) {
  const int lo = (a < b) ? a : b;
  const int hi = (a < b) ? b : a;
  if (c >= hi) return lo;
  if (c <= lo) return hi;
  return a + b - c;
}

inline int gradContext(int a, int b, int c) {
  const int g = std::abs(a - c) + std::abs(b - c);
  if (g <= 2) return 0;
  if (g <= 8) return 1;
  if (g <= 24) return 2;
  return 3;
}

struct MedBitWriter {
  std::vector<uint8_t>& dst;
  uint64_t acc = 0;
  int bits = 0;

  inline void putBits(uint32_t val, int n) {
    acc = (acc << n) | static_cast<uint64_t>(val);
    bits += n;
    if (bits >= 32) {
      bits -= 32;
      const uint32_t w = static_cast<uint32_t>(acc >> bits);
      const size_t pos = dst.size();
      dst.resize(pos + 4u);
      dst[pos + 0u] = static_cast<uint8_t>((w >> 24) & 0xFFu);
      dst[pos + 1u] = static_cast<uint8_t>((w >> 16) & 0xFFu);
      dst[pos + 2u] = static_cast<uint8_t>((w >> 8) & 0xFFu);
      dst[pos + 3u] = static_cast<uint8_t>(w & 0xFFu);
      acc &= (bits > 0) ? ((uint64_t{1} << bits) - 1u) : 0u;
    }
  }

  inline void flush() {
    while (bits >= 8) {
      bits -= 8;
      dst.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
    }
    if (bits > 0) {
      dst.push_back(static_cast<uint8_t>((acc << (8 - bits)) & 0xFFu));
      bits = 0;
    }
    acc = 0;
  }
};

struct MedBitReader {
  const uint8_t* ptr = nullptr;
  const uint8_t* end = nullptr;
  uint64_t buf = 0;
  int avail = 0;
  bool underflow = false;

  MedBitReader(const uint8_t* p, size_t n) : ptr(p), end(p + n) { refill(); }

  inline void refill() {
    while (avail <= 56 && ptr < end) {
      buf |= static_cast<uint64_t>(*ptr++) << (56 - avail);
      avail += 8;
    }
  }

  inline uint32_t getBits(int n) {
    if (n == 0) return 0u;
    if (avail < n) {
      refill();
      if (avail < n) {
        underflow = true;
        return 0u;
      }
    }
    const uint32_t v = static_cast<uint32_t>(buf >> (64 - n));
    buf <<= n;
    avail -= n;
    return v;
  }

  inline int readUnaryCapped(int limit) {
    if (avail < limit + 1) refill();
    int lz = 0;
    if (buf != 0u) {
#if defined(__GNUC__) || defined(__clang__)
      lz = __builtin_clzll(buf);
#else
      uint64_t t = buf;
      while ((t & (uint64_t{1} << 63)) == 0u) {
        t <<= 1;
        ++lz;
      }
#endif
    } else {
      lz = avail;
    }
    if (lz >= limit) {
      if (avail < limit) {
        underflow = true;
        return limit;
      }
      buf <<= limit;
      avail -= limit;
      return limit;
    }
    const int consume = lz + 1;
    if (avail < consume) {
      underflow = true;
      return limit;
    }
    buf <<= consume;
    avail -= consume;
    return lz;
  }
};

}  // namespace detail

/// Zero-dependency bit-exact LOCO-I / MED + 4-context adaptive Golomb-Rice grayscale encoder.
/// Returns true iff compressed output is strictly smaller than raw `w * h` bytes.
inline bool encodeLumaMedRice(const uint8_t* src, int w, int h, std::vector<uint8_t>& out) {
  out.clear();
  if (!src || w <= 0 || h <= 0) return false;
  const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
  if (total < 64u || total > 32u * 1024u * 1024u) return false;

  out.reserve(total / 2u + 64u);
  detail::MedBitWriter bw{out};
  int A[4] = {4, 4, 4, 4};
  int N[4] = {1, 1, 1, 1};
  constexpr int kEscLimit = 16;

  for (int y = 0; y < h; ++y) {
    const uint8_t* row = src + static_cast<size_t>(y) * static_cast<size_t>(w);
    const uint8_t* prev = (y > 0) ? (row - w) : nullptr;
    for (int x = 0; x < w; ++x) {
      int pred = 128;
      int ctx = 1;
      if (y == 0) {
        if (x > 0) pred = static_cast<int>(row[x - 1]);
      } else if (x == 0) {
        pred = static_cast<int>(prev[0]);
      } else {
        const int a = static_cast<int>(row[x - 1]);
        const int b = static_cast<int>(prev[x]);
        const int c = static_cast<int>(prev[x - 1]);
        pred = detail::medPredict(a, b, c);
        ctx = detail::gradContext(a, b, c);
      }

      int err = static_cast<int>(row[x]) - pred;
      if (err < -128) err += 256;
      else if (err >= 128) err -= 256;
      const uint32_t u = (err >= 0) ? static_cast<uint32_t>(err << 1)
                                    : static_cast<uint32_t>((-err << 1) - 1);

      int k = 0;
      const int n_ctx = N[ctx];
      const int a_ctx = A[ctx];
      while (k < 7 && (n_ctx << k) < a_ctx) ++k;

      const uint32_t q = u >> k;
      if (q < static_cast<uint32_t>(kEscLimit)) {
        const uint32_t r = u & ((1u << k) - 1u);
        bw.putBits((1u << k) | r, static_cast<int>(q) + 1 + k);
      } else {
        bw.putBits(u, kEscLimit + 8);
      }

      A[ctx] += (err < 0) ? -err : err;
      if (++N[ctx] >= 64) {
        A[ctx] >>= 1;
        N[ctx] >>= 1;
      }
    }
    if (out.size() + 8u >= total) {
      out.clear();
      return false;
    }
  }
  bw.flush();
  if (out.size() >= total) {
    out.clear();
    return false;
  }
  return true;
}

/// Bit-exact decoder matching `encodeLumaMedRice`.
inline bool decodeLumaMedRice(
    const uint8_t* src, size_t src_len, int w, int h, std::vector<uint8_t>& out) {
  out.clear();
  if (!src || src_len == 0u || w <= 0 || h <= 0) return false;
  const uint64_t total64 = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
  if (total64 == 0u || total64 > 32u * 1024u * 1024u) return false;

  out.resize(static_cast<size_t>(total64));
  detail::MedBitReader br(src, src_len);
  int A[4] = {4, 4, 4, 4};
  int N[4] = {1, 1, 1, 1};
  constexpr int kEscLimit = 16;

  for (int y = 0; y < h; ++y) {
    uint8_t* row = out.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
    const uint8_t* prev = (y > 0) ? (row - w) : nullptr;
    for (int x = 0; x < w; ++x) {
      int pred = 128;
      int ctx = 1;
      if (y == 0) {
        if (x > 0) pred = static_cast<int>(row[x - 1]);
      } else if (x == 0) {
        pred = static_cast<int>(prev[0]);
      } else {
        const int a = static_cast<int>(row[x - 1]);
        const int b = static_cast<int>(prev[x]);
        const int c = static_cast<int>(prev[x - 1]);
        pred = detail::medPredict(a, b, c);
        ctx = detail::gradContext(a, b, c);
      }

      int k = 0;
      const int n_ctx = N[ctx];
      const int a_ctx = A[ctx];
      while (k < 7 && (n_ctx << k) < a_ctx) ++k;

      const int q = br.readUnaryCapped(kEscLimit);
      uint32_t u = 0u;
      if (q < kEscLimit) {
        const uint32_t r = br.getBits(k);
        u = (static_cast<uint32_t>(q) << k) | r;
      } else {
        u = br.getBits(8);
      }
      if (br.underflow) {
        out.clear();
        return false;
      }

      const int err = (u & 1u) ? -static_cast<int>((u + 1u) >> 1) : static_cast<int>(u >> 1);
      row[x] = static_cast<uint8_t>((pred + err) & 0xFF);

      A[ctx] += (err < 0) ? -err : err;
      if (++N[ctx] >= 64) {
        A[ctx] >>= 1;
        N[ctx] >>= 1;
      }
    }
  }
  return true;
}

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

struct EncodedLuma {
  uint8_t codec = kLumaCodecRaw;
  std::vector<uint8_t> encoded;
  bool use_encoded = false;
};

inline void prepareEncodedLuma(
    const std::shared_ptr<const std::vector<uint8_t>>& raw,
    int w,
    int h,
    EncodedLuma& out) {
  out.codec = kLumaCodecRaw;
  out.encoded.clear();
  out.use_encoded = false;
  if (!raw || raw->empty() || w <= 0 || h <= 0) return;
  const size_t expected = static_cast<size_t>(w) * static_cast<size_t>(h);
  if (raw->size() != expected || expected < 64u) return;
  if (encodeLumaMedRice(raw->data(), w, h, out.encoded)) {
    out.codec = kLumaCodecMedRice;
    out.use_encoded = true;
  }
}

inline bool writeLumaV2(
    std::ostream& os,
    int w,
    int h,
    float scale,
    const std::shared_ptr<const std::vector<uint8_t>>& raw,
    const EncodedLuma* pre_encoded = nullptr) {
  if (!writePod(os, static_cast<int32_t>(w)) ||
      !writePod(os, static_cast<int32_t>(h)) ||
      !writePod(os, scale)) {
    return false;
  }
  if (!raw || raw->empty()) {
    const uint8_t codec = kLumaCodecRaw;
    const uint32_t zero = 0u;
    return writePod(os, codec) && writePod(os, zero);
  }
  EncodedLuma local;
  const EncodedLuma* enc = pre_encoded;
  if (enc == nullptr) {
    prepareEncodedLuma(raw, w, h, local);
    enc = &local;
  }
  if (enc->use_encoded) {
    const uint32_t n = static_cast<uint32_t>(enc->encoded.size());
    if (!writePod(os, enc->codec) || !writePod(os, n)) return false;
    if (n > 0u) {
      os.write(reinterpret_cast<const char*>(enc->encoded.data()),
               static_cast<std::streamsize>(n));
    }
    return static_cast<bool>(os);
  }
  const uint8_t codec = kLumaCodecRaw;
  const uint32_t n = static_cast<uint32_t>(raw->size());
  if (!writePod(os, codec) || !writePod(os, n)) return false;
  os.write(reinterpret_cast<const char*>(raw->data()), static_cast<std::streamsize>(n));
  return static_cast<bool>(os);
}

inline bool readLuma(
    std::istream& is,
    uint32_t version,
    int& out_w,
    int& out_h,
    float& out_scale,
    std::shared_ptr<const std::vector<uint8_t>>& out_buf) {
  int32_t w = 0, h = 0;
  if (!readPod(is, w) || !readPod(is, h) || !readPod(is, out_scale)) return false;
  uint8_t codec = kLumaCodecRaw;
  if (version >= 2u) {
    if (!readPod(is, codec)) return false;
  }
  uint32_t payload_bytes = 0u;
  if (!readPod(is, payload_bytes) || payload_bytes > 32u * 1024u * 1024u) return false;
  out_w = w;
  out_h = h;
  if (payload_bytes == 0u) {
    out_buf.reset();
    return true;
  }
  if (codec == kLumaCodecRaw) {
    auto buf = std::make_shared<std::vector<uint8_t>>(payload_bytes);
    is.read(reinterpret_cast<char*>(buf->data()), static_cast<std::streamsize>(payload_bytes));
    if (!is) return false;
    out_buf = std::move(buf);
    return true;
  }
  if (codec == kLumaCodecMedRice) {
    std::vector<uint8_t> comp(payload_bytes);
    is.read(reinterpret_cast<char*>(comp.data()), static_cast<std::streamsize>(payload_bytes));
    if (!is) return false;
    auto decoded = std::make_shared<std::vector<uint8_t>>();
    if (!decodeLumaMedRice(comp.data(), comp.size(), w, h, *decoded)) return false;
    out_buf = std::move(decoded);
    return true;
  }
  return false;
}

inline bool writeKeyframe(
    std::ostream& os,
    const OfflineGlobalRacoBa::Keyframe& kf,
    bool strip_live_only = true,
    const EncodedLuma* uw_enc = nullptr,
    const EncodedLuma* wide_enc = nullptr) {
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

  const uint32_t zero_u32 = 0u;
  if (strip_live_only) {
    // Strip PC-unused live-only fields (has_3d, p3d_cam); PC CUDA BA overwrites these.
    if (!writePod(os, zero_u32) || !writePod(os, zero_u32)) return false;
  } else {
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
  }

  if (!writeVec(os, kf.laser_z_m)) return false;
  if (!writePod(os, kf.patch_scale)) return false;
  if (strip_live_only) {
    // Strip PC-unused 15x15 UW live patches (retained in RAM for Pre-Scan BA Lock).
    if (!writePod(os, zero_u32) || !writePod(os, zero_u32)) return false;
  } else {
    if (!writeVec(os, kf.patches)) return false;
    if (!writeVec(os, kf.patch_valid)) return false;
  }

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
  if (strip_live_only) {
    // Strip PC-unused 21x21 Wide live patches (PC CUDA BA uses full wide_luma).
    if (!writePod(os, zero_u32) || !writePod(os, zero_u32) || !writePod(os, zero_u32)) return false;
  } else {
    if (!writeVec(os, kf.wide_patch_idx)) return false;
    if (!writeVec(os, kf.wide_seed_uv)) return false;
    if (!writeVec(os, kf.wide_patches)) return false;
  }

  os.write(reinterpret_cast<const char*>(kf.global_desc),
           static_cast<std::streamsize>(sizeof(kf.global_desc)));
  if (!os) return false;
  if (!writeVec(os, kf.global_desc_vec)) return false;

  if (!writeLumaV2(os, kf.uw_luma_w, kf.uw_luma_h, kf.uw_luma_scale, kf.uw_luma, uw_enc)) {
    return false;
  }
  if (!writeLumaV2(os, kf.wide_luma_w, kf.wide_luma_h, kf.wide_luma_scale, kf.wide_luma, wide_enc)) {
    return false;
  }
  return true;
}

inline bool readKeyframe(
    std::istream& is, OfflineGlobalRacoBa::Keyframe& kf, uint32_t version = kVersion) {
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

  if (!readLuma(is, version, kf.uw_luma_w, kf.uw_luma_h, kf.uw_luma_scale, kf.uw_luma)) {
    return false;
  }
  if (!readLuma(is, version, kf.wide_luma_w, kf.wide_luma_h, kf.wide_luma_scale, kf.wide_luma)) {
    return false;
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

    const unsigned hw = std::thread::hardware_concurrency();
    const size_t n_threads = (n_kfs >= 4u && hw >= 2u) ? std::min<size_t>(4u, hw) : 1u;
    if (n_threads <= 1u) {
      for (const auto& kf : snap.kfs) {
        if (!writeKeyframe(ofs, kf, /*strip_live_only=*/true)) return false;
      }
    } else {
      constexpr size_t kChunk = 8u;
      std::vector<EncodedLuma> uw_batch(kChunk);
      std::vector<EncodedLuma> wide_batch(kChunk);
      for (size_t base = 0; base < snap.kfs.size(); base += kChunk) {
        const size_t cnt = std::min(kChunk, snap.kfs.size() - base);
        std::atomic<size_t> next_i{0};
        const size_t workers = std::min(n_threads, cnt);
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (size_t t = 0; t < workers; ++t) {
          pool.emplace_back([&]() {
            for (;;) {
              const size_t i = next_i.fetch_add(1u, std::memory_order_relaxed);
              if (i >= cnt) break;
              const auto& kf = snap.kfs[base + i];
              prepareEncodedLuma(kf.uw_luma, kf.uw_luma_w, kf.uw_luma_h, uw_batch[i]);
              prepareEncodedLuma(kf.wide_luma, kf.wide_luma_w, kf.wide_luma_h, wide_batch[i]);
            }
          });
        }
        for (auto& th : pool) th.join();
        for (size_t i = 0; i < cnt; ++i) {
          if (!writeKeyframe(ofs, snap.kfs[base + i], /*strip_live_only=*/true,
                             &uw_batch[i], &wide_batch[i])) {
            return false;
          }
          uw_batch[i].encoded.clear();
          wide_batch[i].encoded.clear();
        }
      }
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
  if (!readPod(ifs, version) || (version != 1u && version != kVersion)) return false;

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
    if (!readKeyframe(ifs, out.kfs[i], version)) return false;
  }
  return true;
}

}  // namespace ba_snapshot_io
}  // namespace supervins
