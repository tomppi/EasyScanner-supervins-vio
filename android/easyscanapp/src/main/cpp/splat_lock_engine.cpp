#include "splat_lock_engine.h"

#include "cpu_topology.h"
#include "splat_lock_vulkan.h"

#include <PoseLib/robust.h>
#include <android/log.h>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <thread>
#include <unordered_map>

#define SLLOG(...) __android_log_print(ANDROID_LOG_INFO, "SplatLock", __VA_ARGS__)
#define SLLOGW(...) __android_log_print(ANDROID_LOG_WARN, "SplatLock", __VA_ARGS__)

// External thread-safe native feature/matching entrypoints in libsupervins_jni / libsptflite / liblgtflite
extern "C" int raco_detect_rgb640(
    const uint8_t* rgb640x480, int maxKp, float* outKpsXY, float* outCovs3);
extern "C" int sp_extract_desc_gray640(
    int64_t handle, const uint8_t* gray640x480, const float* kpsXY, int nKp, float* outDesc64);
extern "C" int sp_lightglue_ready();
extern "C" int sp_lightglue_try_match_scored(
    const float* kp0, const float* desc0, int n0,
    const float* kp1, const float* desc1, int n1,
    float scoreThresh, int* pairs, float* outScores, int maxPairs);
extern "C" int sp_loop_lightglue_ready();
extern "C" int sp_loop_lightglue_match_scored(
    const float* kp0, const float* desc0, int n0,
    const float* kp1, const float* desc1, int n1,
    float scoreThresh, int* pairs, float* outScores, int maxPairs);
extern "C" int sp_loop_lightglue_try_match_scored(
    const float* kp0, const float* desc0, int n0,
    const float* kp1, const float* desc1, int n1,
    float scoreThresh, int* pairs, float* outScores, int maxPairs);

namespace splatlock {

namespace {

inline bool lgAnyReady() {
  return sp_lightglue_ready() != 0 || sp_loop_lightglue_ready() != 0;
}

// Prefer the already-loaded ~7-11 ms Hexagon HTP W8A16 v4 LighterGlue via non-blocking try_lock
// (zero 1.1 s CPU stalls and zero VIO blocking); fall back to CPU LoopMatcher only when QNN HTP
// LightGlue is unavailable (-2). Returns >= 0 matches, or -1 if momentarily busy with live VIO.
inline int lgMatchScored(const float* kp0, const float* desc0, int n0,
                         const float* kp1, const float* desc1, int n1,
                         float scoreThresh, int* pairs, float* outScores,
                         int maxPairs, bool nonblocking,
                         const std::atomic<bool>& stop_req) {
  if (sp_lightglue_ready() != 0) {
    if (nonblocking) {
      const int r = sp_lightglue_try_match_scored(
          kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs);
      if (r >= 0 || r == -1) return r;
    } else {
      for (int attempt = 0; attempt < 6; ++attempt) {
        if (stop_req.load(std::memory_order_acquire)) return -1;
        const int r = sp_lightglue_try_match_scored(
            kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs);
        if (r >= 0) return r;
        if (r == -2) break;
        if (attempt + 1 < 6) {
          std::this_thread::sleep_for(std::chrono::milliseconds(4));
        }
      }
      return -1;
    }
  }
  if (sp_loop_lightglue_ready() == 0) return -1;
  return nonblocking
      ? sp_loop_lightglue_try_match_scored(
            kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs)
      : sp_loop_lightglue_match_scored(
            kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs);
}

constexpr float kC0 = 0.28209479177387814f;
constexpr float kC1 = 0.4886025119029199f;
constexpr float kC2[5] = {
    1.0925484305920792f,
    -1.0925484305920792f,
    0.31539156525252005f,
    -1.0925484305920792f,
    0.5462742152960396f,
};
constexpr float kC3[7] = {
    -0.5900435899266435f,
    2.890611442640554f,
    -0.4570457994644658f,
    0.3731763325901154f,
    -0.4570457994644658f,
    1.445305721320277f,
    -0.5900435899266435f,
};

inline void evalSH(const float* sh, int sh_degree, float dx, float dy, float dz, float out_rgb[3]) {
  for (int c = 0; c < 3; ++c) {
    float r = kC0 * sh[0 * 3 + c];
    if (sh_degree >= 1) {
      r += kC1 * (-dy * sh[1 * 3 + c] + dz * sh[2 * 3 + c] - dx * sh[3 * 3 + c]);
    }
    if (sh_degree >= 2) {
      const float xx = dx * dx, yy = dy * dy, zz = dz * dz;
      const float xy = dx * dy, yz = dy * dz, xz = dx * dz;
      r += kC2[0] * xy * sh[4 * 3 + c] +
           kC2[1] * yz * sh[5 * 3 + c] +
           kC2[2] * (2.0f * zz - xx - yy) * sh[6 * 3 + c] +
           kC2[3] * xz * sh[7 * 3 + c] +
           kC2[4] * (xx - yy) * sh[8 * 3 + c];
    }
    if (sh_degree >= 3) {
      const float xx = dx * dx, yy = dy * dy, zz = dz * dz;
      r += kC3[0] * dy * (3.0f * xx - yy) * sh[9 * 3 + c] +
           kC3[1] * dx * dy * dz * sh[10 * 3 + c] +
           kC3[2] * dy * (4.0f * zz - xx - yy) * sh[11 * 3 + c] +
           kC3[3] * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12 * 3 + c] +
           kC3[4] * dx * (4.0f * zz - xx - yy) * sh[13 * 3 + c] +
           kC3[5] * dz * (xx - yy) * sh[14 * 3 + c] +
           kC3[6] * dx * (xx - 3.0f * yy) * sh[15 * 3 + c];
    }
    out_rgb[c] = std::max(0.0f, r + 0.5f);
  }
}

inline void invertRigidC2w(const float c2w[16], float w2c[16]) {
  // w2c = [R^T, -R^T t; 0, 1]
  const float R00 = c2w[0], R01 = c2w[1], R02 = c2w[2], tx = c2w[3];
  const float R10 = c2w[4], R11 = c2w[5], R12 = c2w[6], ty = c2w[7];
  const float R20 = c2w[8], R21 = c2w[9], R22 = c2w[10], tz = c2w[11];
  w2c[0] = R00; w2c[1] = R10; w2c[2] = R20;
  w2c[3] = -(R00 * tx + R10 * ty + R20 * tz);
  w2c[4] = R01; w2c[5] = R11; w2c[6] = R21;
  w2c[7] = -(R01 * tx + R11 * ty + R21 * tz);
  w2c[8] = R02; w2c[9] = R12; w2c[10] = R22;
  w2c[11] = -(R02 * tx + R12 * ty + R22 * tz);
  w2c[12] = 0.0f; w2c[13] = 0.0f; w2c[14] = 0.0f; w2c[15] = 1.0f;
}

inline Eigen::Matrix3d expSO3(const Eigen::Vector3d& w) {
  const double th = w.norm();
  if (th < 1e-10) {
    Eigen::Matrix3d W;
    W << 0.0, -w.z(), w.y(),
         w.z(), 0.0, -w.x(),
         -w.y(), w.x(), 0.0;
    return Eigen::Matrix3d::Identity() + W + 0.5 * W * W;
  }
  const Eigen::Vector3d a = w / th;
  Eigen::Matrix3d K;
  K << 0.0, -a.z(), a.y(),
       a.z(), 0.0, -a.x(),
       -a.y(), a.x(), 0.0;
  return Eigen::Matrix3d::Identity() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
}

inline Eigen::Vector3d logSO3(const Eigen::Matrix3d& R) {
  const double cos_th = std::clamp((R.trace() - 1.0) * 0.5, -1.0, 1.0);
  const double th = std::acos(cos_th);
  if (th < 1e-8) {
    return 0.5 * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  }
  const double s = 0.5 * th / std::sin(th);
  return s * Eigen::Vector3d(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
}

inline double rotAngleDeg(const Eigen::Matrix3d& R1, const Eigen::Matrix3d& R2) {
  const Eigen::Matrix3d dR = R1.transpose() * R2;
  const double c = std::clamp((dR.trace() - 1.0) * 0.5, -1.0, 1.0);
  return std::acos(c) * (180.0 / M_PI);
}

inline void rgbToGray(const uint8_t* rgb, uint8_t* gray, int n_pix) {
  for (int i = 0; i < n_pix; ++i) {
    const int r = rgb[i * 3 + 0];
    const int g = rgb[i * 3 + 1];
    const int b = rgb[i * 3 + 2];
    gray[i] = static_cast<uint8_t>((77 * r + 150 * g + 29 * b + 128) >> 8);
  }
}

inline void rgb640ToGray(const uint8_t* rgb, uint8_t* gray) {
  rgbToGray(rgb, gray, SplatLockEngine::kW * SplatLockEngine::kH);
}

// Fast bilinear Zero-Mean Normalized Cross-Correlation over a (2*R+1)x(2*R+1) patch
// (invariant to affine lighting/gain changes). R=3 -> 7x7 patch (49 samples, 40% faster than 9x9).
// Returns ZNCC in [-1, 1], or -2.0f if patch is flat (variance < min_var).
inline float patchZncc7x7(
    const cv::Mat& imgA, float ax, float ay,
    const cv::Mat& imgB, float bx, float by,
    float min_var = 14.0f) {
  constexpr int R = 3;
  constexpr int N = (2 * R + 1) * (2 * R + 1);  // 49
  const int W = imgA.cols;
  const int H = imgA.rows;
  if (ax < float(R + 1) || ax > float(W - R - 2) || ay < float(R + 1) || ay > float(H - R - 2) ||
      bx < float(R + 1) || bx > float(W - R - 2) || by < float(R + 1) || by > float(H - R - 2)) {
    return -2.0f;
  }
  auto sampleU8 = [&](const cv::Mat& im, float x, float y) -> float {
    const int x0 = int(std::floor(x));
    const int y0 = int(std::floor(y));
    const float fx = x - float(x0);
    const float fy = y - float(y0);
    const uint8_t* r0 = im.ptr<uint8_t>(y0);
    const uint8_t* r1 = im.ptr<uint8_t>(y0 + 1);
    const float v0 = (1.0f - fx) * r0[x0] + fx * r0[x0 + 1];
    const float v1 = (1.0f - fx) * r1[x0] + fx * r1[x0 + 1];
    return (1.0f - fy) * v0 + fy * v1;
  };
  float a[N], b[N];
  float sa = 0.0f, sb = 0.0f;
  int idx = 0;
  for (int dy = -R; dy <= R; ++dy) {
    for (int dx = -R; dx <= R; ++dx) {
      const float va = sampleU8(imgA, ax + float(dx), ay + float(dy));
      const float vb = sampleU8(imgB, bx + float(dx), by + float(dy));
      a[idx] = va;
      b[idx] = vb;
      sa += va;
      sb += vb;
      idx++;
    }
  }
  const float inv_n = 1.0f / float(N);
  const float ma = sa * inv_n;
  const float mb = sb * inv_n;
  float vaa = 0.0f, vbb = 0.0f, vab = 0.0f;
  for (int k = 0; k < N; ++k) {
    const float da = a[k] - ma;
    const float db = b[k] - mb;
    vaa += da * da;
    vbb += db * db;
    vab += da * db;
  }
  if (vaa < min_var * float(N) || vbb < min_var * float(N)) return -2.0f;
  return vab / std::sqrt(vaa * vbb);
}

inline std::string deriveSfmMapPath(const std::string& ply_path) {
  const size_t dot = ply_path.find_last_of('.');
  const size_t slash = ply_path.find_last_of('/');
  if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
    return ply_path.substr(0, dot) + ".sfmmap.bin";
  }
  return ply_path + ".sfmmap.bin";
}

inline float sampleBilinear(const std::vector<float>& img, int H, int W, float u, float v) {
  const float cx = std::clamp(u - 0.5f, 0.0f, float(W - 1));
  const float cy = std::clamp(v - 0.5f, 0.0f, float(H - 1));
  const int x0 = int(std::floor(cx));
  const int y0 = int(std::floor(cy));
  const int x1 = std::min(W - 1, x0 + 1);
  const int y1 = std::min(H - 1, y0 + 1);
  const float ax = cx - float(x0);
  const float ay = cy - float(y0);
  const float v00 = img[size_t(y0) * W + x0];
  const float v10 = img[size_t(y0) * W + x1];
  const float v01 = img[size_t(y1) * W + x0];
  const float v11 = img[size_t(y1) * W + x1];
  return (1.0f - ay) * ((1.0f - ax) * v00 + ax * v10) +
         ay * ((1.0f - ax) * v01 + ax * v11);
}

size_t plyTypeSize(const std::string& t) {
  if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" || t == "uint32") return 4;
  if (t == "double" || t == "float64") return 8;
  if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
  if (t == "uchar" || t == "uint8" || t == "char" || t == "int8") return 1;
  return 4;
}

float readPlyFloat(const uint8_t* base, size_t off, const std::string& type) {
  if (type == "float" || type == "float32") {
    float v = 0.0f;
    std::memcpy(&v, base + off, 4);
    return v;
  }
  if (type == "double" || type == "float64") {
    double v = 0.0;
    std::memcpy(&v, base + off, 8);
    return static_cast<float>(v);
  }
  if (type == "uchar" || type == "uint8") {
    return static_cast<float>(base[off]);
  }
  return 0.0f;
}

inline double wrapAnglePi(double a) {
  while (a > M_PI) a -= 2.0 * M_PI;
  while (a < -M_PI) a += 2.0 * M_PI;
  return a;
}

inline Eigen::Matrix3d rotZ4DoF(double yaw) {
  const double c = std::cos(yaw);
  const double s = std::sin(yaw);
  Eigen::Matrix3d R;
  R << c, -s, 0.0,
       s,  c, 0.0,
       0.0, 0.0, 1.0;
  return R;
}

}  // namespace

SplatLockEngine::SplatLockEngine(const CameraModel640& cam) : cam_(cam) {}

SplatLockEngine::~SplatLockEngine() {
  clear();
}

void SplatLockEngine::updateCameraModel(const CameraModel640& cam) {
  std::lock_guard<std::mutex> lk(cam_mtx_);
  cam_ = cam;
}

void SplatLockEngine::setTightCouplingCallbacks(
    TightObsCallback on_obs, ClearObsCallback on_clear) {
  std::lock_guard<std::mutex> lk(tight_cb_mtx_);
  tight_obs_cb_ = std::move(on_obs);
  tight_clear_cb_ = std::move(on_clear);
}

void SplatLockEngine::setCrossWorldLoopCallback(CrossWorldLoopCallback cb) {
  std::lock_guard<std::mutex> lk(cw_cb_mtx_);
  cw_loop_cb_ = std::move(cb);
}

void SplatLockEngine::setBaseReanchorCallback(BaseReanchorCallback cb) {
  std::lock_guard<std::mutex> lk(cw_cb_mtx_);
  base_reanchor_cb_ = std::move(cb);
}

void SplatLockEngine::onVioReboot(uint32_t new_epoch) {
  min_valid_epoch_.store(new_epoch, std::memory_order_release);
  bool had_align = false;
  {
    std::lock_guard<std::mutex> lk(align_mtx_);
    had_align = has_alignment_;
    has_alignment_ = false;
    R_sv_base_ = Eigen::Matrix3d::Identity();
    t_sv_base_ = Eigen::Vector3d::Zero();
    cw_yaw_ = 0.0;
    cw_t_ = Eigen::Vector3d::Zero();
    R_sv_ = Eigen::Matrix3d::Identity();
    t_sv_ = Eigen::Vector3d::Zero();
    locked_epoch_ = new_epoch;
    ++anchor_epoch_;
    int expected_locked = static_cast<int>(LockState::LOCKED);
    state_.compare_exchange_strong(
        expected_locked, static_cast<int>(LockState::RELOCALIZING),
        std::memory_order_acq_rel);
  }
  {
    std::lock_guard<std::mutex> lk(splat_frame_mtx_);
    locked_splat_frame_.valid = false;
  }
  {
    std::lock_guard<std::mutex> lk(frame_mtx_);
    if (pending_frame_.epoch < new_epoch) {
      pending_frame_.n_kp = 0;
      pending_frame_.kps.clear();
      pending_frame_.descs.clear();
      pending_frame_.covs.clear();
      pending_frame_.gray640.clear();
    }
  }
  ClearObsCallback clear_cb;
  {
    std::lock_guard<std::mutex> lk(tight_cb_mtx_);
    clear_cb = tight_clear_cb_;
  }
  if (clear_cb) clear_cb();
  if (had_align) {
    SLLOG("Synchronous VIO reboot invalidation (epoch=%u); alignment cleared & relocalizing", new_epoch);
  }
}

void SplatLockEngine::clear() {
  stop_req_.store(true, std::memory_order_release);
  frame_cv_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }
  ClearObsCallback clear_cb;
  {
    std::lock_guard<std::mutex> lk(tight_cb_mtx_);
    clear_cb = tight_clear_cb_;
  }
  if (clear_cb) clear_cb();
  if (vk_) {
    vk_->release();
    vk_.reset();
  }
  scene_ = SplatScene{};
  keyframes_.clear();
  sfm_keyframes_.clear();
  {
    std::lock_guard<std::mutex> lk(align_mtx_);
    has_alignment_ = false;
    R_sv_base_ = Eigen::Matrix3d::Identity();
    t_sv_base_ = Eigen::Vector3d::Zero();
    cw_yaw_ = 0.0;
    cw_t_ = Eigen::Vector3d::Zero();
    R_sv_ = Eigen::Matrix3d::Identity();
    t_sv_ = Eigen::Vector3d::Zero();
    locked_epoch_ = 0;
  }
  min_valid_epoch_.store(0, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(status_mtx_);
    status_ = LockStatus{};
    preview_ghost_rgba_.clear();
    preview_ardiff_rgba_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(live_rgb_mtx_);
    live_rgb320_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(laser_mask_mtx_);
    laser_mask_ = LaserMaskState{};
  }
  {
    std::lock_guard<std::mutex> lk(splat_frame_mtx_);
    locked_splat_frame_ = LockedSplatFrame{};
  }
  {
    std::lock_guard<std::mutex> lk(scene_pts_mtx_);
    subsampled_pts_.clear();
  }
  {
    std::lock_guard<std::mutex> lk(hotswap_mtx_);
    hotswap_pending_ = false;
    hotswap_ply_path_.clear();
    hotswap_new_kfs_.clear();
  }
  state_.store(static_cast<int>(LockState::IDLE), std::memory_order_release);
}

bool SplatLockEngine::hotSwapPlyAsync(
    const std::string& ply_path,
    const std::vector<KeyframePose>& new_keyframes) {
  if (!isActive() || ply_path.empty()) return false;
  {
    std::lock_guard<std::mutex> lk(hotswap_mtx_);
    hotswap_ply_path_ = ply_path;
    hotswap_new_kfs_ = new_keyframes;
    hotswap_pending_ = true;
  }
  frame_cv_.notify_one();
  return true;
}

bool SplatLockEngine::loadAsync(
    int64_t sp_handle,
    const std::string& ply_path,
    const std::vector<KeyframePose>& keyframes,
    const std::string& sfm_map_path) {
  clear();
  if (ply_path.empty()) return false;
  stop_req_.store(false, std::memory_order_release);
  state_.store(static_cast<int>(LockState::LOADING), std::memory_order_release);
  {
    std::lock_guard<std::mutex> lk(status_mtx_);
    status_ = LockStatus{};
    status_.state = static_cast<int>(LockState::LOADING);
  }
  worker_ = std::thread(
      &SplatLockEngine::workerMain, this, sp_handle, ply_path, sfm_map_path, keyframes);
  return true;
}

void SplatLockEngine::submitLiveFrame(
    double ts,
    uint32_t vio_epoch,
    const Eigen::Matrix3d& R_WC_raw,
    const Eigen::Vector3d& p_CinW_raw,
    const float* kps_xy,
    const float* descs_64,
    const float* covs_3,
    int n_kp,
    const uint8_t* gray640) {
  const int st = state_.load(std::memory_order_acquire);
  if (st != static_cast<int>(LockState::SEARCHING) &&
      st != static_cast<int>(LockState::LOCKED) &&
      st != static_cast<int>(LockState::RELOCALIZING)) {
    return;
  }
  if (!kps_xy || !descs_64 || n_kp < 20) return;
  const int n = std::min(n_kp, kMaxKp);

  std::unique_lock<std::mutex> lk(frame_mtx_, std::try_to_lock);
  if (!lk.owns_lock()) return;  // Never block the 20 Hz VIO thread
  pending_frame_.seq = ++frame_seq_;
  pending_frame_.ts = ts;
  pending_frame_.epoch = vio_epoch;
  pending_frame_.R_WC_raw = R_WC_raw;
  pending_frame_.p_CinW_raw = p_CinW_raw;
  pending_frame_.n_kp = n;
  pending_frame_.kps.assign(kps_xy, kps_xy + size_t(n) * 2);
  pending_frame_.descs.assign(descs_64, descs_64 + size_t(n) * kDescDim);
  if (covs_3) {
    pending_frame_.covs.assign(covs_3, covs_3 + size_t(n) * 3);
  } else {
    pending_frame_.covs.resize(size_t(n) * 3);
    for (int i = 0; i < n; ++i) {
      pending_frame_.covs[size_t(i) * 3 + 0] = 1.5f;
      pending_frame_.covs[size_t(i) * 3 + 1] = 0.0f;
      pending_frame_.covs[size_t(i) * 3 + 2] = 1.5f;
    }
  }
  if (gray640) {
    pending_frame_.gray640.assign(gray640, gray640 + size_t(kW) * kH);
  } else {
    pending_frame_.gray640.clear();
  }
  lk.unlock();
  frame_cv_.notify_one();
}

bool SplatLockEngine::getAlignmentTransform(Eigen::Matrix3d& R_sv, Eigen::Vector3d& t_sv) const {
  std::lock_guard<std::mutex> lk(align_mtx_);
  if (!has_alignment_) return false;
  R_sv = R_sv_;
  t_sv = t_sv_;
  return true;
}

bool SplatLockEngine::getBaseAlignmentTransform(Eigen::Matrix3d& R_sv_base, Eigen::Vector3d& t_sv_base) const {
  std::lock_guard<std::mutex> lk(align_mtx_);
  if (!has_alignment_) return false;
  R_sv_base = R_sv_base_;
  t_sv_base = t_sv_base_;
  return true;
}

SplatLockEngine::AlignmentState SplatLockEngine::getAlignmentState() const {
  AlignmentState out;
  std::lock_guard<std::mutex> lk(align_mtx_);
  out.has_alignment = has_alignment_;
  out.is_locked = has_alignment_ && (state_.load(std::memory_order_acquire) == static_cast<int>(LockState::LOCKED));
  out.R_sv_active = R_sv_;
  out.t_sv_active = t_sv_;
  out.R_sv_base = R_sv_base_;
  out.t_sv_base = t_sv_base_;
  out.cw_yaw = cw_yaw_;
  out.cw_t = cw_t_;
  return out;
}

LockStatus SplatLockEngine::getStatus() const {
  std::lock_guard<std::mutex> lk(status_mtx_);
  LockStatus s = status_;
  s.state = state_.load(std::memory_order_acquire);
  return s;
}

void SplatLockEngine::submitLiveRgb320(const uint8_t* rgb320x240) {
  if (!rgb320x240 || !isActive()) return;
  std::unique_lock<std::mutex> lk(live_rgb_mtx_, std::try_to_lock);
  if (!lk.owns_lock()) return;
  live_rgb320_.assign(rgb320x240, rgb320x240 + size_t(kLiveRgbW) * kLiveRgbH * 3);
}

void SplatLockEngine::setLaserMask(
    const float* pts640_xy,
    int n_pts,
    float band_cx,
    float band_cy,
    float band_nx,
    float band_ny,
    float band_hw,
    bool band_on) {
  if (!isActive()) return;
  std::unique_lock<std::mutex> lk(laser_mask_mtx_, std::try_to_lock);
  if (!lk.owns_lock()) return;
  laser_mask_.band_on = band_on;
  laser_mask_.band_cx = band_cx;
  laser_mask_.band_cy = band_cy;
  laser_mask_.band_nx = band_nx;
  laser_mask_.band_ny = band_ny;
  laser_mask_.band_hw = std::clamp(band_hw, 8.0f, 80.0f);
  laser_mask_.pts_xy.clear();
  if (pts640_xy && n_pts > 0) {
    constexpr int kMaxMaskPts = 128;
    const int step = std::max(1, (n_pts + kMaxMaskPts - 1) / kMaxMaskPts);
    laser_mask_.pts_xy.reserve(size_t(std::min(n_pts, kMaxMaskPts)) * 2);
    for (int i = 0; i < n_pts; i += step) {
      const float x = pts640_xy[size_t(i) * 2 + 0];
      const float y = pts640_xy[size_t(i) * 2 + 1];
      if (std::isfinite(x) && std::isfinite(y) && x >= -16.0f && x <= float(kW + 16) &&
          y >= -16.0f && y <= float(kH + 16)) {
        laser_mask_.pts_xy.push_back(x);
        laser_mask_.pts_xy.push_back(y);
      }
    }
  }
  laser_mask_.updated_tp = std::chrono::steady_clock::now();
  laser_mask_.has_update = (band_on || !laser_mask_.pts_xy.empty());
}

bool SplatLockEngine::copyPreviewRgba(uint8_t* out_rgba, int w, int h, int mode) const {
  if (!out_rgba || w != kPrevW || h != kPrevH) return false;
  std::lock_guard<std::mutex> lk(status_mtx_);
  const auto& src = (mode == 1 && preview_ardiff_rgba_.size() == size_t(kPrevW) * kPrevH * 4)
      ? preview_ardiff_rgba_
      : preview_ghost_rgba_;
  if (src.size() != size_t(kPrevW) * kPrevH * 4) return false;
  std::memcpy(out_rgba, src.data(), src.size());
  return true;
}

bool SplatLockEngine::filterLaserPoints(
    const double c2w_live_16[16],
    const float* pts_cam_mm,
    int count,
    float max_depth_err_mm,
    uint8_t* out_keep_mask,
    float out_stats4[4]) const {
  if (!c2w_live_16 || !pts_cam_mm || !out_keep_mask || count <= 0) return false;
  if (state_.load(std::memory_order_acquire) != static_cast<int>(LockState::LOCKED)) return false;

  LockedSplatFrame sf;
  {
    std::lock_guard<std::mutex> lk(splat_frame_mtx_);
    if (!locked_splat_frame_.valid) return false;
    sf = locked_splat_frame_;
  }

  Eigen::Matrix3d R_live;
  Eigen::Vector3d t_live;
  R_live << c2w_live_16[0], c2w_live_16[1], c2w_live_16[2],
            c2w_live_16[4], c2w_live_16[5], c2w_live_16[6],
            c2w_live_16[8], c2w_live_16[9], c2w_live_16[10];
  t_live << c2w_live_16[3], c2w_live_16[7], c2w_live_16[11];

  // Transform from live camera -> locked splat reference camera: T_ref_live = inv(T_ref) * T_live
  const Eigen::Matrix3d R_rl = sf.R_ref.transpose() * R_live;
  const Eigen::Vector3d t_rl = sf.R_ref.transpose() * (t_live - sf.t_ref);
  const float fx = sf.K_ref[0], fy = sf.K_ref[4], cx = sf.K_ref[2], cy = sf.K_ref[5];
  const float max_err = std::max(10.0f, max_depth_err_mm);

  int kept = 0, rejected = 0, hole_pts = 0;
  std::vector<float> surface_deltas;
  surface_deltas.reserve(size_t(count));

  for (int i = 0; i < count; ++i) {
    const double x_m = double(pts_cam_mm[i * 3 + 0]) * 1e-3;
    const double y_m = double(pts_cam_mm[i * 3 + 1]) * 1e-3;
    const double z_m = double(pts_cam_mm[i * 3 + 2]) * 1e-3;
    if (!std::isfinite(z_m) || z_m <= 0.05 || z_m > 8.0) {
      out_keep_mask[i] = 0;
      rejected++;
      continue;
    }
    const Eigen::Vector3d Xr = R_rl * Eigen::Vector3d(x_m, y_m, z_m) + t_rl;
    if (Xr.z() <= 0.05) {
      out_keep_mask[i] = 1;
      kept++;
      hole_pts++;
      continue;
    }
    const float u = fx * float(Xr.x() / Xr.z()) + cx;
    const float v = fy * float(Xr.y() / Xr.z()) + cy;
    if (u < 2.0f || u > float(sf.w - 3) || v < 2.0f || v > float(sf.h - 3)) {
      // Outside latest locked splat render FOV -> keep so scanning outside current render still works
      out_keep_mask[i] = 1;
      kept++;
      hole_pts++;
      continue;
    }
    const float alpha = sampleBilinear(sf.alpha, sf.h, sf.w, u, v);
    const float d_splat = sampleBilinear(sf.depth, sf.h, sf.w, u, v);
    if (alpha < 0.72f || d_splat < 0.06f) {
      // Uncovered splat hole -> ALWAYS keep so laser fills missing geometry!
      out_keep_mask[i] = 1;
      kept++;
      hole_pts++;
      continue;
    }
    const float err_mm = float(std::abs(Xr.z() - double(d_splat)) * 1000.0);
    if (err_mm <= max_err) {
      out_keep_mask[i] = 1;
      kept++;
      surface_deltas.push_back(err_mm);
    } else {
      out_keep_mask[i] = 0;
      rejected++;
    }
  }

  float med_delta = -1.0f;
  if (!surface_deltas.empty()) {
    std::nth_element(surface_deltas.begin(), surface_deltas.begin() + surface_deltas.size() / 2, surface_deltas.end());
    med_delta = surface_deltas[surface_deltas.size() / 2];
  }
  if (out_stats4) {
    out_stats4[0] = float(kept);
    out_stats4[1] = float(rejected);
    out_stats4[2] = float(hole_pts);
    out_stats4[3] = med_delta;
  }
  return true;
}

int SplatLockEngine::copySplatPoints(float* out_xyz, int max_pts) const {
  if (!out_xyz || max_pts <= 0) return 0;
  std::lock_guard<std::mutex> lk(scene_pts_mtx_);
  const int avail = static_cast<int>(subsampled_pts_.size() / 3);
  const int cnt = std::min(avail, max_pts);
  if (cnt > 0) {
    std::memcpy(out_xyz, subsampled_pts_.data(), size_t(cnt) * 3 * sizeof(float));
  }
  return cnt;
}

bool SplatLockEngine::loadPly(const std::string& path, SplatScene& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    SLLOGW("Cannot open PLY: %s", path.c_str());
    return false;
  }

  bool binary_le = false;
  bool in_vertex = false;
  int vertex_count = 0;
  size_t stride = 0;
  struct Prop { size_t off; std::string type; };
  std::unordered_map<std::string, Prop> props;

  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "end_header") break;
    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "format") {
      std::string fmt;
      iss >> fmt;
      binary_le = (fmt == "binary_little_endian");
    } else if (tok == "element") {
      std::string name;
      int cnt = 0;
      iss >> name >> cnt;
      in_vertex = (name == "vertex");
      if (in_vertex) vertex_count = cnt;
    } else if (tok == "property" && in_vertex) {
      std::string ptype, pname;
      iss >> ptype >> pname;
      if (ptype == "list") {
        SLLOGW("Unsupported list property in vertex element");
        return false;
      }
      props[pname] = {stride, ptype};
      stride += plyTypeSize(ptype);
    }
  }

  if (!binary_le || vertex_count <= 0 || stride == 0) {
    SLLOGW("Unsupported PLY header (bin=%d verts=%d stride=%zu)", binary_le ? 1 : 0, vertex_count, stride);
    return false;
  }
  const char* req[] = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
                       "opacity", "scale_0", "scale_1", "scale_2",
                       "rot_0", "rot_1", "rot_2", "rot_3"};
  for (const char* r : req) {
    if (props.find(r) == props.end()) {
      SLLOGW("PLY missing required 3DGS property '%s'", r);
      return false;
    }
  }

  int n_rest = 0;
  while (n_rest < 45 && props.find("f_rest_" + std::to_string(n_rest)) != props.end()) {
    n_rest++;
  }
  int sh_deg = 0;
  if (n_rest >= 45) sh_deg = 3;
  else if (n_rest >= 24) sh_deg = 2;
  else if (n_rest >= 9) sh_deg = 1;
  const int d_sh = (sh_deg + 1) * (sh_deg + 1);
  const int rest_per_ch = d_sh - 1;

  // Read binary vertex payload in chunks so peak RAM stays modest
  const int max_verts = std::min(vertex_count, 600000);
  std::vector<uint8_t> raw(size_t(max_verts) * stride);
  in.read(reinterpret_cast<char*>(raw.data()), std::streamsize(raw.size()));
  const int read_verts = static_cast<int>(in.gcount() / stride);
  if (read_verts <= 0) return false;

  const auto p_x = props["x"], p_y = props["y"], p_z = props["z"];
  const auto p_dc0 = props["f_dc_0"], p_dc1 = props["f_dc_1"], p_dc2 = props["f_dc_2"];
  const auto p_op = props["opacity"];
  const auto p_s0 = props["scale_0"], p_s1 = props["scale_1"], p_s2 = props["scale_2"];
  const auto p_r0 = props["rot_0"], p_r1 = props["rot_1"], p_r2 = props["rot_2"], p_r3 = props["rot_3"];
  std::vector<Prop> p_rest(size_t(rest_per_ch) * 3);
  for (int i = 0; i < rest_per_ch * 3; ++i) {
    p_rest[i] = props["f_rest_" + std::to_string(i)];
  }

  out = SplatScene{};
  out.sh_degree = sh_deg;
  out.d_sh = d_sh;
  out.means.reserve(size_t(read_verts) * 3);
  out.cov9.reserve(size_t(read_verts) * 9);
  out.opacities.reserve(read_verts);
  out.sh.reserve(size_t(read_verts) * d_sh * 3);

  std::vector<float> xs, ys, zs;
  xs.reserve(read_verts / 4);
  ys.reserve(read_verts / 4);
  zs.reserve(read_verts / 4);

  for (int i = 0; i < read_verts; ++i) {
    const uint8_t* b = raw.data() + size_t(i) * stride;
    const float op_raw = readPlyFloat(b, p_op.off, p_op.type);
    const float op = 1.0f / (1.0f + std::exp(-std::clamp(op_raw, -30.0f, 30.0f)));
    if (!(op > (1.0f / 255.0f))) continue;

    const float mx = readPlyFloat(b, p_x.off, p_x.type);
    const float my = readPlyFloat(b, p_y.off, p_y.type);
    const float mz = readPlyFloat(b, p_z.off, p_z.type);
    if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) continue;

    const float s0 = std::exp(std::clamp(readPlyFloat(b, p_s0.off, p_s0.type), -18.0f, 6.0f));
    const float s1 = std::exp(std::clamp(readPlyFloat(b, p_s1.off, p_s1.type), -18.0f, 6.0f));
    const float s2 = std::exp(std::clamp(readPlyFloat(b, p_s2.off, p_s2.type), -18.0f, 6.0f));
    float w = readPlyFloat(b, p_r0.off, p_r0.type);
    float qx = readPlyFloat(b, p_r1.off, p_r1.type);
    float qy = readPlyFloat(b, p_r2.off, p_r2.type);
    float qz = readPlyFloat(b, p_r3.off, p_r3.type);
    const float qn = std::sqrt(w * w + qx * qx + qy * qy + qz * qz);
    if (!(qn > 1e-8f) || !std::isfinite(qn)) continue;
    w /= qn; qx /= qn; qy /= qn; qz /= qn;

    // R (row-major) from (w, x, y, z) quaternion
    const float R[9] = {
        1.0f - 2.0f * (qy * qy + qz * qz), 2.0f * (qx * qy - w * qz),         2.0f * (qx * qz + w * qy),
        2.0f * (qx * qy + w * qz),         1.0f - 2.0f * (qx * qx + qz * qz), 2.0f * (qy * qz - w * qx),
        2.0f * (qx * qz - w * qy),         2.0f * (qy * qz + w * qx),         1.0f - 2.0f * (qx * qx + qy * qy),
    };
    const float RS[9] = {
        R[0] * s0, R[1] * s1, R[2] * s2,
        R[3] * s0, R[4] * s1, R[5] * s2,
        R[6] * s0, R[7] * s1, R[8] * s2,
    };
    float cov[9];
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        cov[r * 3 + c] = RS[r * 3 + 0] * RS[c * 3 + 0] +
                         RS[r * 3 + 1] * RS[c * 3 + 1] +
                         RS[r * 3 + 2] * RS[c * 3 + 2];
      }
    }

    out.means.push_back(mx);
    out.means.push_back(my);
    out.means.push_back(mz);
    out.cov9.insert(out.cov9.end(), cov, cov + 9);
    out.opacities.push_back(op);

    // SH layout: [d_sh, 3]
    const size_t sh_base = out.sh.size();
    out.sh.resize(sh_base + size_t(d_sh) * 3, 0.0f);
    out.sh[sh_base + 0] = readPlyFloat(b, p_dc0.off, p_dc0.type);
    out.sh[sh_base + 1] = readPlyFloat(b, p_dc1.off, p_dc1.type);
    out.sh[sh_base + 2] = readPlyFloat(b, p_dc2.off, p_dc2.type);
    for (int c = 0; c < 3; ++c) {
      for (int k = 0; k < rest_per_ch; ++k) {
        const auto& pr = p_rest[size_t(c) * rest_per_ch + k];
        out.sh[sh_base + size_t(k + 1) * 3 + c] = readPlyFloat(b, pr.off, pr.type);
      }
    }

    if (op > 0.25f && (i & 3) == 0) {
      xs.push_back(mx); ys.push_back(my); zs.push_back(mz);
    }
  }

  out.G = static_cast<int>(out.opacities.size());
  if (out.G < 64) {
    SLLOGW("Too few valid Gaussians in PLY (%d)", out.G);
    return false;
  }

  if (xs.size() >= 16) {
    auto pct = [](std::vector<float>& v, float f) -> float {
      size_t idx = std::min(v.size() - 1, size_t(f * float(v.size())));
      std::nth_element(v.begin(), v.begin() + idx, v.end());
      return v[idx];
    };
    const float x5 = pct(xs, 0.05f), x50 = pct(xs, 0.50f), x95 = pct(xs, 0.95f);
    const float y5 = pct(ys, 0.05f), y50 = pct(ys, 0.50f), y95 = pct(ys, 0.95f);
    const float z5 = pct(zs, 0.05f), z50 = pct(zs, 0.50f), z95 = pct(zs, 0.95f);
    out.center = Eigen::Vector3f(x50, y50, z50);
    const float dx = x95 - x5, dy = y95 - y5, dz = z95 - z5;
    out.robust_radius = std::max(0.15f, 0.5f * std::sqrt(dx * dx + dy * dy + dz * dz));
  }

  // Subsample up to 4096 opaque Gaussian positions for optional 3D MiniMap visualization
  {
    std::lock_guard<std::mutex> lk(scene_pts_mtx_);
    subsampled_pts_.clear();
    const int step = std::max(1, out.G / 4096);
    subsampled_pts_.reserve(4096 * 3);
    for (int i = 0; i < out.G && int(subsampled_pts_.size() / 3) < 4096; i += step) {
      if (out.opacities[i] < 0.25f) continue;
      subsampled_pts_.push_back(out.means[size_t(i) * 3 + 0]);
      subsampled_pts_.push_back(out.means[size_t(i) * 3 + 1]);
      subsampled_pts_.push_back(out.means[size_t(i) * 3 + 2]);
    }
  }

  SLLOG("Loaded PLY %s: G=%d (sh_deg=%d) center=(%.2f,%.2f,%.2f) R=%.2fm",
        path.c_str(), out.G, out.sh_degree, out.center.x(), out.center.y(), out.center.z(), out.robust_radius);
  return true;
}

bool SplatLockEngine::loadSfmMap(const std::string& path, std::vector<SfmAnchorKeyframe>& out) {
  out.clear();
  if (path.empty()) return false;
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;

  char magic[4] = {};
  uint32_t version = 0, num_kfs = 0, desc_dim = 0;
  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&version), 4);
  in.read(reinterpret_cast<char*>(&num_kfs), 4);
  in.read(reinterpret_cast<char*>(&desc_dim), 4);
  if (!in || std::memcmp(magic, "SFM1", 4) != 0 || version != 1u ||
      desc_dim != uint32_t(kDescDim) || num_kfs == 0u || num_kfs > 64u) {
    SLLOGW("Invalid SFM1 sidecar header in %s (v=%u kfs=%u dim=%u)", path.c_str(), version, num_kfs, desc_dim);
    return false;
  }

  out.reserve(num_kfs);
  int total_pts = 0;
  for (uint32_t ki = 0; ki < num_kfs; ++ki) {
    float c2w_arr[16];
    float k_norm[4];
    uint32_t n_pts = 0;
    in.read(reinterpret_cast<char*>(c2w_arr), sizeof(c2w_arr));
    in.read(reinterpret_cast<char*>(k_norm), sizeof(k_norm));
    in.read(reinterpret_cast<char*>(&n_pts), 4);
    if (!in || n_pts == 0u || n_pts > uint32_t(kMaxKp)) {
      SLLOGW("Corrupt SFM1 keyframe %u in %s (n_pts=%u)", ki, path.c_str(), n_pts);
      out.clear();
      return false;
    }

    SfmAnchorKeyframe kf;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) kf.c2w(r, c) = c2w_arr[r * 4 + c];
    }
    std::memcpy(kf.k_norm, k_norm, sizeof(k_norm));
    kf.n_pts = int(n_pts);
    kf.kps.resize(size_t(n_pts) * 2);
    kf.pts3d.resize(size_t(n_pts) * 3);
    kf.descs.resize(size_t(n_pts) * kDescDim);
    kf.err_px.resize(n_pts);
    in.read(reinterpret_cast<char*>(kf.kps.data()), std::streamsize(kf.kps.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(kf.pts3d.data()), std::streamsize(kf.pts3d.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(kf.descs.data()), std::streamsize(kf.descs.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(kf.err_px.data()), std::streamsize(kf.err_px.size() * sizeof(float)));
    if (!in) {
      SLLOGW("Truncated SFM1 payload at keyframe %u in %s", ki, path.c_str());
      out.clear();
      return false;
    }
    if (!kf.c2w.allFinite()) continue;

    // Mean L2-normalized global descriptor for instant O(1) cold-start candidate ranking
    std::memset(kf.global_desc, 0, sizeof(kf.global_desc));
    for (int i = 0; i < kf.n_pts; ++i) {
      const float* d = kf.descs.data() + size_t(i) * kDescDim;
      for (int c = 0; c < kDescDim; ++c) kf.global_desc[c] += d[c];
    }
    double norm2 = 0.0;
    for (int c = 0; c < kDescDim; ++c) norm2 += double(kf.global_desc[c]) * double(kf.global_desc[c]);
    if (norm2 > 1e-12) {
      const float inv = float(1.0 / std::sqrt(norm2));
      for (int c = 0; c < kDescDim; ++c) kf.global_desc[c] *= inv;
    }

    if (kf.n_pts >= 16) {
      total_pts += kf.n_pts;
      out.push_back(std::move(kf));
    }
  }
  if (out.empty()) return false;
  SLLOG("Loaded Real-Photo Sparse-SfM anchors: %zu KFs, %d metric 3D pts from %s",
        out.size(), total_pts, path.c_str());
  return true;
}

void SplatLockEngine::renderView(
    const SplatScene& scene,
    const float c2w[16],
    const float K[9],
    std::vector<uint8_t>& out_rgb_u8,
    std::vector<float>& out_depth,
    std::vector<float>& out_alpha) {
  renderViewRes(scene, c2w, K, kW, kH, out_rgb_u8, out_depth, out_alpha);
}

void SplatLockEngine::renderViewRes(
    const SplatScene& scene,
    const float c2w[16],
    const float K[9],
    int W,
    int H,
    std::vector<uint8_t>& out_rgb_u8,
    std::vector<float>& out_depth,
    std::vector<float>& out_alpha) {
  constexpr float kEps2d = 0.1f;
  const size_t n_pix = size_t(H) * size_t(W);
  const size_t n_rgb = n_pix * 3;
  rgb_f_scratch_.resize(n_rgb);
  out_depth.resize(n_pix);
  out_alpha.resize(n_pix);

  // Fast 5-pass 100% GPU Vulkan pipeline: zero CPU projection, zero CPU tile binning/sorting,
  // zero per-frame heap allocation or zero-fill (Pass 5 writes every pixel).
  if (vk_ && vk_->hasScene()) {
    if (vk_->renderSceneGpu(c2w, K, H, W, kEps2d, rgb_f_scratch_.data(), out_depth.data(), out_alpha.data())) {
      out_rgb_u8.resize(n_rgb);
      const float* src = rgb_f_scratch_.data();
      uint8_t* dst = out_rgb_u8.data();
      for (size_t i = 0; i < n_rgb; ++i) {
        const float v = src[i];
        dst[i] = static_cast<uint8_t>(v <= 0.0f ? 0 : (v >= 1.0f ? 255 : int(v * 255.0f + 0.5f)));
      }
      return;
    }
  }

  std::vector<float>& rgb_f = rgb_f_scratch_;
  std::fill(rgb_f.begin(), rgb_f.end(), 0.0f);
  std::fill(out_depth.begin(), out_depth.end(), 0.0f);
  std::fill(out_alpha.begin(), out_alpha.end(), 0.0f);

  // Fallback path (only if Vulkan is unavailable or failed)
  constexpr int TILE = 16;
  const int tiles_x = (W + TILE - 1) / TILE;
  const int tiles_y = (H + TILE - 1) / TILE;
  const int num_tiles = tiles_x * tiles_y;

  float M[16];
  invertRigidC2w(c2w, M);
  const float R00 = M[0], R01 = M[1], R02 = M[2], tx = M[3];
  const float R10 = M[4], R11 = M[5], R12 = M[6], ty = M[7];
  const float R20 = M[8], R21 = M[9], R22 = M[10], tz = M[11];
  const float cam_wx = c2w[3], cam_wy = c2w[7], cam_wz = c2w[11];

  const float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  const float tan_fovx = 0.5f * float(W) / std::max(1.0f, fx);
  const float tan_fovy = 0.5f * float(H) / std::max(1.0f, fy);
  const float lim_x_pos = (float(W) - cx) / std::max(1.0f, fx) + 0.3f * tan_fovx;
  const float lim_x_neg = cx / std::max(1.0f, fx) + 0.3f * tan_fovx;
  const float lim_y_pos = (float(H) - cy) / std::max(1.0f, fy) + 0.3f * tan_fovy;
  const float lim_y_neg = cy / std::max(1.0f, fy) + 0.3f * tan_fovy;

  constexpr float kNear = 0.02f;
  constexpr float kFar = 100.0f;

  struct TileBounds { int tx0, tx1, ty0, ty1; };
  std::vector<VkLockProjG> proj;
  std::vector<TileBounds> bounds;
  proj.reserve(scene.G / 2);
  bounds.reserve(scene.G / 2);

  for (int i = 0; i < scene.G; ++i) {
    const float op = scene.opacities[i];
    if (!(op > (1.0f / 255.0f))) continue;

    const float wx = scene.means[size_t(i) * 3 + 0];
    const float wy = scene.means[size_t(i) * 3 + 1];
    const float wz = scene.means[size_t(i) * 3 + 2];
    const float pz = R20 * wx + R21 * wy + R22 * wz + tz;
    if (pz <= kNear || pz >= kFar) continue;
    const float px = R00 * wx + R01 * wy + R02 * wz + tx;
    const float py = R10 * wx + R11 * wy + R12 * wz + ty;

    const float inv_z = 1.0f / pz;
    const float u = fx * px * inv_z + cx;
    const float v = fy * py * inv_z + cy;

    // Clamped EWA Jacobian (exact gsplat v1.5.3)
    const float rz_x = std::clamp(px * inv_z, -lim_x_neg, lim_x_pos);
    const float rz_y = std::clamp(py * inv_z, -lim_y_neg, lim_y_pos);
    const float j00 = fx * inv_z, j02 = -fx * rz_x * inv_z;
    const float j11 = fy * inv_z, j12 = -fy * rz_y * inv_z;

    const float* C = scene.cov9.data() + size_t(i) * 9;
    // Transform cov3 to camera space: R * C * R^T -> only need upper 2x2 of J * C_cam * J^T
    // Combine T = J * R (2x3)
    const float t00 = j00 * R00 + j02 * R20;
    const float t01 = j00 * R01 + j02 * R21;
    const float t02 = j00 * R02 + j02 * R22;
    const float t10 = j11 * R10 + j12 * R20;
    const float t11 = j11 * R11 + j12 * R21;
    const float t12 = j11 * R12 + j12 * R22;

    const float c00 = C[0], c01 = C[1], c02 = C[2];
    const float c11 = C[4], c12 = C[5], c22 = C[8];
    const float m00 = t00 * c00 + t01 * c01 + t02 * c02;
    const float m01 = t00 * c01 + t01 * c11 + t02 * c12;
    const float m02 = t00 * c02 + t01 * c12 + t02 * c22;
    const float m10 = t10 * c00 + t11 * c01 + t12 * c02;
    const float m11 = t10 * c01 + t11 * c11 + t12 * c12;
    const float m12 = t10 * c02 + t11 * c12 + t12 * c22;

    const float a_raw = m00 * t00 + m01 * t01 + m02 * t02;
    const float b = m00 * t10 + m01 * t11 + m02 * t12;
    const float c_raw = m10 * t10 + m11 * t11 + m12 * t12;
    const float det_orig = std::max(0.0f, a_raw * c_raw - b * b);
    const float ab = a_raw + kEps2d;
    const float cb = c_raw + kEps2d;
    const float det_blur = ab * cb - b * b;
    if (!(det_blur > 1e-10f)) continue;

    const float comp = std::sqrt(std::max(0.0f, det_orig / det_blur));
    const float alpha_eff = op * comp;
    if (alpha_eff < (1.0f / 255.0f)) continue;

    const float mid = 0.5f * (ab + cb);
    const float disc = std::sqrt(std::max(0.0f, mid * mid - det_blur));
    const float lam_max = mid + disc;
    const float rad_raw = std::ceil(3.0f * std::sqrt(std::max(0.0f, lam_max)));
    if (rad_raw <= 0.0f || rad_raw > float(std::max(W, H))) continue;
    const float rad = std::min(160.0f, rad_raw);

    const int x0 = std::max(0, int(std::floor(u - rad)));
    const int x1 = std::min(W - 1, int(std::ceil(u + rad)));
    const int y0 = std::max(0, int(std::floor(v - rad)));
    const int y1 = std::min(H - 1, int(std::ceil(v + rad)));
    if (x0 > x1 || y0 > y1) continue;

    float dx = wx - cam_wx, dy = wy - cam_wy, dz = wz - cam_wz;
    const float inv_n = 1.0f / std::max(1e-8f, std::sqrt(dx * dx + dy * dy + dz * dz));
    dx *= inv_n; dy *= inv_n; dz *= inv_n;
    float rgb[3];
    evalSH(scene.sh.data() + size_t(i) * scene.d_sh * 3, scene.sh_degree, dx, dy, dz, rgb);

    const float inv_det = 1.0f / det_blur;
    VkLockProjG pg{};
    pg.u = u; pg.v = v;
    pg.con_x = cb * inv_det;
    pg.con_y = -b * inv_det;
    pg.con_z = ab * inv_det;
    pg.alpha_eff = alpha_eff;
    pg.r = rgb[0]; pg.g = rgb[1]; pg.b = rgb[2];
    pg.z_cam = pz;
    proj.push_back(pg);
    bounds.push_back({x0 / TILE, x1 / TILE, y0 / TILE, y1 / TILE});
  }

  // Tile binning & front-to-back depth sort
  std::vector<std::vector<int32_t>> tile_bins(num_tiles);
  const int num_proj = static_cast<int>(proj.size());
  for (int idx = 0; idx < num_proj; ++idx) {
    const auto& tb = bounds[idx];
    for (int ty_i = tb.ty0; ty_i <= tb.ty1; ++ty_i) {
      const int row_off = ty_i * tiles_x;
      for (int tx_i = tb.tx0; tx_i <= tb.tx1; ++tx_i) {
        tile_bins[row_off + tx_i].push_back(idx);
      }
    }
  }

  std::vector<uint32_t> tile_ranges(size_t(num_tiles) * 2, 0u);
  size_t total_indices = 0;
  constexpr size_t kLockTileCap = 4096;
  for (int tid = 0; tid < num_tiles; ++tid) {
    auto& bin = tile_bins[tid];
    if (bin.size() > kLockTileCap) {
      std::nth_element(bin.begin(), bin.begin() + kLockTileCap, bin.end(), [&](int32_t a, int32_t b) {
        return proj[a].z_cam < proj[b].z_cam;
      });
      bin.resize(kLockTileCap);
    }
    if (bin.size() > 1) {
      std::sort(bin.begin(), bin.end(), [&](int32_t a, int32_t b) {
        return proj[a].z_cam < proj[b].z_cam;
      });
    }
    tile_ranges[size_t(tid) * 2 + 0] = uint32_t(total_indices);
    tile_ranges[size_t(tid) * 2 + 1] = uint32_t(bin.size());
    total_indices += bin.size();
  }
  std::vector<int32_t> tile_indices;
  tile_indices.reserve(total_indices);
  for (int tid = 0; tid < num_tiles; ++tid) {
    tile_indices.insert(tile_indices.end(), tile_bins[tid].begin(), tile_bins[tid].end());
  }

  bool used_vk = false;
  if (vk_ && vk_->isReady()) {
    used_vk = vk_->runRasterRgbDepthAlpha(
        proj.data(), num_proj,
        tile_indices.data(), static_cast<int>(tile_indices.size()),
        tile_ranges.data(), tiles_x, tiles_y,
        H, W,
        rgb_f.data(), out_depth.data(), out_alpha.data());
  }
  if (!used_vk) {
    // Exact CPU fallback matching shader bit-for-bit
    for (int tid = 0; tid < num_tiles; ++tid) {
      const uint32_t start = tile_ranges[size_t(tid) * 2 + 0];
      const uint32_t count = tile_ranges[size_t(tid) * 2 + 1];
      if (count == 0) continue;
      const int ty_i = tid / tiles_x;
      const int tx_i = tid % tiles_x;
      const int y0 = ty_i * TILE, y1 = std::min(H, y0 + TILE);
      const int x0 = tx_i * TILE, x1 = std::min(W, x0 + TILE);
      for (int y = y0; y < y1; ++y) {
        const float py = float(y) + 0.5f;
        for (int x = x0; x < x1; ++x) {
          const float px = float(x) + 0.5f;
          float T = 1.0f, ar = 0.0f, ag = 0.0f, ab = 0.0f;
          float d_med = 0.0f;
          bool got_med = false;
          float best_wt = 0.0f;
          float d_peak = 0.0f;
          for (uint32_t k = 0; k < count; ++k) {
            const auto& g = proj[tile_indices[start + k]];
            const float dx = px - g.u;
            const float dy = py - g.v;
            const float power = -0.5f * (g.con_x * dx * dx + 2.0f * g.con_y * dx * dy + g.con_z * dy * dy);
            if (power > 0.0f || power < -9.0f) continue;
            const float alpha = std::min(0.999f, g.alpha_eff * std::exp(power));
            if (alpha < (1.0f / 255.0f)) continue;
            const float wt = T * alpha;
            ar += wt * g.r;
            ag += wt * g.g;
            ab += wt * g.b;
            if (wt > best_wt) {
              best_wt = wt;
              d_peak = g.z_cam;
            }
            const float T_next = T * (1.0f - alpha);
            if (!got_med && T_next <= 0.5f) {
              d_med = g.z_cam;
              got_med = true;
            }
            T = T_next;
            if (T < 1e-4f) break;
          }
          const float acc = 1.0f - T;
          const size_t pidx = size_t(y) * W + x;
          rgb_f[pidx * 3 + 0] = ar;
          rgb_f[pidx * 3 + 1] = ag;
          rgb_f[pidx * 3 + 2] = ab;
          out_depth[pidx] = got_med ? d_med : ((acc > 1e-6f) ? d_peak : 0.0f);
          out_alpha[pidx] = acc;
        }
      }
    }
  }

  out_rgb_u8.resize(size_t(H) * W * 3);
  for (size_t i = 0; i < out_rgb_u8.size(); ++i) {
    const float v = std::clamp(rgb_f[i], 0.0f, 1.0f);
    out_rgb_u8[i] = static_cast<uint8_t>(v * 255.0f + 0.5f);
  }
}

void SplatLockEngine::backprojectSplatKps(
    const float* kps_xy,
    int n_kp,
    const std::vector<float>& depth,
    const std::vector<float>& alpha,
    const float c2w[16],
    const float K[9],
    std::vector<float>& out_pts3d,
    std::vector<uint8_t>& out_valid) const {
  out_pts3d.assign(size_t(n_kp) * 3, 0.0f);
  out_valid.assign(size_t(n_kp), 0);
  const float fx = K[0], fy = K[4], cx = K[2], cy = K[5];
  if (fx <= 1.0f || fy <= 1.0f) return;

  for (int i = 0; i < n_kp; ++i) {
    const float u = kps_xy[i * 2 + 0];
    const float v = kps_xy[i * 2 + 1];
    // Render depth/alpha used K_vk (cx+0.5, cy+0.5) so pixel (x,y) sits at OpenCV center (x,y);
    // sampleBilinear expects Vulkan corner coords (u+0.5, v+0.5) matching trackVirtualEyeKlt.
    const float a = sampleBilinear(alpha, kH, kW, u + 0.5f, v + 0.5f);
    const float d = sampleBilinear(depth, kH, kW, u + 0.5f, v + 0.5f);
    if (a < 0.78f || d < 0.06f || d > 12.0f || !std::isfinite(d)) continue;

    // 3x3 median-surface depth smoothness gate to reject silhouette depth discontinuities
    const int xi = std::clamp(int(std::lround(u)), 1, kW - 2);
    const int yi = std::clamp(int(std::lround(v)), 1, kH - 2);
    float dmin = 1e9f, dmax = -1e9f;
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const float dv = depth[size_t(yi + dy) * kW + (xi + dx)];
        if (dv < dmin) dmin = dv;
        if (dv > dmax) dmax = dv;
      }
    }
    if ((dmax - dmin) / std::max(d, 1e-3f) > 0.10f) continue;

    const float xc = (u - cx) / fx * d;
    const float yc = (v - cy) / fy * d;
    const float zc = d;
    out_pts3d[size_t(i) * 3 + 0] = c2w[0] * xc + c2w[1] * yc + c2w[2] * zc + c2w[3];
    out_pts3d[size_t(i) * 3 + 1] = c2w[4] * xc + c2w[5] * yc + c2w[6] * zc + c2w[7];
    out_pts3d[size_t(i) * 3 + 2] = c2w[8] * xc + c2w[9] * yc + c2w[10] * zc + c2w[11];
    out_valid[i] = 1;
  }
}

void SplatLockEngine::undistortLiveKps(
    const float* raw_xy, int n_kp, std::vector<Eigen::Vector2d>& out_pinhole) const {
  CameraModel640 cam;
  {
    std::lock_guard<std::mutex> lk(cam_mtx_);
    cam = cam_;
  }
  out_pinhole.resize(size_t(n_kp));
  const bool has_dist = (std::abs(cam.k1) > 1e-8 || std::abs(cam.k2) > 1e-8 ||
                         std::abs(cam.p1) > 1e-8 || std::abs(cam.p2) > 1e-8);
  for (int i = 0; i < n_kp; ++i) {
    const double u_raw = raw_xy[i * 2 + 0];
    const double v_raw = raw_xy[i * 2 + 1];
    if (!has_dist) {
      out_pinhole[i] = Eigen::Vector2d(u_raw, v_raw);
      continue;
    }
    const double xd = (u_raw - cam.cx) / cam.fx;
    const double yd = (v_raw - cam.cy) / cam.fy;
    double x = xd, y = yd;
    for (int it = 0; it < 8; ++it) {
      const double r2 = x * x + y * y;
      const double rad = 1.0 + cam.k1 * r2 + cam.k2 * r2 * r2;
      const double dx = 2.0 * cam.p1 * x * y + cam.p2 * (r2 + 2.0 * x * x);
      const double dy = cam.p1 * (r2 + 2.0 * y * y) + 2.0 * cam.p2 * x * y;
      x = (xd - dx) / std::max(0.2, rad);
      y = (yd - dy) / std::max(0.2, rad);
    }
    out_pinhole[i] = Eigen::Vector2d(cam.fx * x + cam.cx, cam.fy * y + cam.cy);
  }
}

SplatLockEngine::PnpResult SplatLockEngine::solvePoseWithRacoCov(
    const std::vector<Eigen::Vector3d>& pts3d,
    const std::vector<Eigen::Vector2d>& pts2d_pinhole,
    const std::vector<Eigen::Vector3f>& cov_live,
    const std::vector<Eigen::Vector3f>& cov_splat,
    const CameraModel640& cam,
    int max_ransac_iters,
    double max_reproj_err) const {
  PnpResult out;
  const size_t N = pts3d.size();
  if (N < 8) return out;

  poselib::Camera pl_cam("PINHOLE", {cam.fx, cam.fy, cam.cx, cam.cy}, kW, kH);
  poselib::RansacOptions rOpt;
  rOpt.max_iterations = max_ransac_iters;
  rOpt.min_iterations = std::min(40, max_ransac_iters);
  rOpt.success_prob = 0.999;
  rOpt.max_reproj_error = max_reproj_err;
  rOpt.seed = 42;

  poselib::BundleOptions bOpt;
  bOpt.max_iterations = 25;
  bOpt.loss_type = poselib::BundleOptions::CAUCHY;
  bOpt.loss_scale = 3.0;

  poselib::CameraPose pose;
  std::vector<char> inl_mask;
  const poselib::RansacStats stats = poselib::estimate_absolute_pose(
      pts2d_pinhole, pts3d, pl_cam, rOpt, bOpt, &pose, &inl_mask);
  if (inl_mask.size() != N || stats.num_inliers < 10) return out;

  std::vector<size_t> inl;
  inl.reserve(stats.num_inliers);
  for (size_t i = 0; i < N; ++i) {
    if (inl_mask[i]) inl.push_back(i);
  }

  // RACO 2x2 Covariance-Weighted Huber Gauss-Newton / LM SE(3) refinement
  Eigen::Matrix3d R_w2c = pose.R();
  Eigen::Vector3d t_w2c = pose.t;
  if (!R_w2c.allFinite() || !t_w2c.allFinite()) return out;

  struct WhitenedObs {
    Eigen::Vector3d P;
    Eigen::Vector2d uv;
    double W00, W01, W11;
    float sxx, sxy, syy;
  };
  std::vector<WhitenedObs> obs;
  obs.reserve(inl.size());
  for (size_t idx : inl) {
    const double sxx = double(cov_live[idx].x()) + double(cov_splat[idx].x()) + 0.25;
    const double sxy = double(cov_live[idx].y()) + double(cov_splat[idx].y());
    const double syy = double(cov_live[idx].z()) + double(cov_splat[idx].z()) + 0.25;
    const double det = std::max(sxx * syy - sxy * sxy, 1e-4);
    const double inv_xx = syy / det;
    const double inv_xy = -sxy / det;
    const double inv_yy = sxx / det;
    const double W00 = std::sqrt(std::max(inv_xx, 1e-6));
    const double W01 = inv_xy / W00;
    const double W11 = std::sqrt(std::max(inv_yy - W01 * W01, 1e-6));
    obs.push_back({pts3d[idx], pts2d_pinhole[idx], W00, W01, W11,
                   float(sxx), float(sxy), float(syy)});
  }

  constexpr double kHuberDelta = 2.0;
  auto evalCost = [&](const Eigen::Matrix3d& R, const Eigen::Vector3d& t) -> double {
    double cost = 0.0;
    for (const auto& o : obs) {
      const Eigen::Vector3d Xc = R * o.P + t;
      if (Xc.z() <= 1e-3) return 1e30;
      const double du = cam.fx * (Xc.x() / Xc.z()) + cam.cx - o.uv.x();
      const double dv = cam.fy * (Xc.y() / Xc.z()) + cam.cy - o.uv.y();
      const double r0 = o.W00 * du + o.W01 * dv;
      const double r1 = o.W11 * dv;
      const double rn = std::sqrt(r0 * r0 + r1 * r1);
      cost += (rn <= kHuberDelta) ? (0.5 * rn * rn) : (kHuberDelta * (rn - 0.5 * kHuberDelta));
    }
    return cost;
  };

  double cur_cost = evalCost(R_w2c, t_w2c);
  double lambda = 1e-3;
  for (int it = 0; it < 12; ++it) {
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    for (const auto& o : obs) {
      const Eigen::Vector3d Xc = R_w2c * o.P + t_w2c;
      const double z = std::max(Xc.z(), 1e-3);
      const double iz = 1.0 / z;
      const double iz2 = iz * iz;
      const double du = cam.fx * Xc.x() * iz + cam.cx - o.uv.x();
      const double dv = cam.fy * Xc.y() * iz + cam.cy - o.uv.y();
      const double r0 = o.W00 * du + o.W01 * dv;
      const double r1 = o.W11 * dv;
      const double rn = std::sqrt(r0 * r0 + r1 * r1);
      const double wh = (rn > kHuberDelta) ? (kHuberDelta / rn) : 1.0;

      // Left se(3) perturbation: Xc' = Xc + [dw]x Xc + dt = Xc - [Xc]x dw + dt
      // d(u,v)/dXc = [[fx/z, 0, -fx*x/z^2], [0, fy/z, -fy*y/z^2]]
      Eigen::Matrix<double, 2, 6> J_uv;
      const double x = Xc.x(), y = Xc.y();
      // Rotation part: d(u,v)/dw = - d(u,v)/dXc * [Xc]x
      J_uv(0, 0) = -cam.fx * x * y * iz2;
      J_uv(0, 1) =  cam.fx * (1.0 + x * x * iz2);
      J_uv(0, 2) = -cam.fx * y * iz;
      J_uv(1, 0) = -cam.fy * (1.0 + y * y * iz2);
      J_uv(1, 1) =  cam.fy * x * y * iz2;
      J_uv(1, 2) =  cam.fy * x * iz;
      // Translation part: d(u,v)/dt
      J_uv(0, 3) =  cam.fx * iz;
      J_uv(0, 4) =  0.0;
      J_uv(0, 5) = -cam.fx * x * iz2;
      J_uv(1, 3) =  0.0;
      J_uv(1, 4) =  cam.fy * iz;
      J_uv(1, 5) = -cam.fy * y * iz2;

      Eigen::Matrix2d W;
      W << o.W00, o.W01, 0.0, o.W11;
      const Eigen::Matrix<double, 2, 6> JW = W * J_uv;
      const Eigen::Vector2d rw(r0, r1);
      H.noalias() += wh * (JW.transpose() * JW);
      g.noalias() += wh * (JW.transpose() * rw);
    }

    Eigen::Matrix<double, 6, 6> Hd = H;
    for (int d = 0; d < 6; ++d) Hd(d, d) += lambda * std::max(1.0, H(d, d));
    const Eigen::Matrix<double, 6, 1> step = Hd.ldlt().solve(-g);
    if (!step.allFinite()) break;

    const Eigen::Matrix3d dR = expSO3(step.head<3>());
    const Eigen::Matrix3d R_try = dR * R_w2c;
    const Eigen::Vector3d t_try = dR * t_w2c + step.tail<3>();
    const double new_cost = evalCost(R_try, t_try);
    if (new_cost < cur_cost) {
      R_w2c = R_try;
      t_w2c = t_try;
      const double rel_impr = (cur_cost - new_cost) / std::max(cur_cost, 1e-9);
      cur_cost = new_cost;
      lambda = std::max(1e-6, lambda * 0.3);
      if (rel_impr < 1e-5 || step.norm() < 1e-6) break;
    } else {
      lambda = std::min(1e4, lambda * 5.0);
    }
  }

  // Median reprojection error on inliers + 4x3 spatial bucketing of up to 24 crisp PoseLib inliers
  // for tightly-coupled Ceres 2D-3D bundle adjustment inside SuperVINS.
  constexpr int kGridX = 4;
  constexpr int kGridY = 3;
  constexpr int kCells = kGridX * kGridY;
  constexpr int kMaxExportInliers = 24;
  std::vector<VerifiedInlier> cell_bins[kCells];
  std::vector<float> reprojs;
  reprojs.reserve(obs.size());
  for (const auto& o : obs) {
    const Eigen::Vector3d Xc = R_w2c * o.P + t_w2c;
    if (Xc.z() <= 1e-3) continue;
    const double du = cam.fx * (Xc.x() / Xc.z()) + cam.cx - o.uv.x();
    const double dv = cam.fy * (Xc.y() / Xc.z()) + cam.cy - o.uv.y();
    const float err = float(std::sqrt(du * du + dv * dv));
    reprojs.push_back(err);
    if (err < 2.8f && Xc.z() > 0.06 && Xc.z() < 12.0 && o.P.allFinite() && o.uv.allFinite()) {
      const int gx = std::clamp(int(o.uv.x() * float(kGridX) / float(kW)), 0, kGridX - 1);
      const int gy = std::clamp(int(o.uv.y() * float(kGridY) / float(kH)), 0, kGridY - 1);
      cell_bins[gy * kGridX + gx].push_back(
          VerifiedInlier{o.P, o.uv, o.sxx, o.sxy, o.syy, err});
    }
  }
  if (reprojs.size() < 10) return out;
  std::nth_element(reprojs.begin(), reprojs.begin() + reprojs.size() / 2, reprojs.end());

  for (int c = 0; c < kCells; ++c) {
    auto& bin = cell_bins[c];
    if (bin.size() > 1) {
      std::sort(bin.begin(), bin.end(), [](const VerifiedInlier& a, const VerifiedInlier& b) {
        return a.reproj_px < b.reproj_px;
      });
    }
  }
  out.inlier_corrs.reserve(kMaxExportInliers);
  // Round-robin across spatial cells (lowest reprojection error first) so even with 50% Cyan holes
  // the exported constraints remain well-spread and up to 24 strong points!
  for (size_t round = 0; round < 6 && int(out.inlier_corrs.size()) < kMaxExportInliers; ++round) {
    bool any = false;
    for (int c = 0; c < kCells && int(out.inlier_corrs.size()) < kMaxExportInliers; ++c) {
      if (round < cell_bins[c].size()) {
        out.inlier_corrs.push_back(cell_bins[c][round]);
        any = true;
      }
    }
    if (!any) break;
  }

  out.ok = true;
  out.R_WC = R_w2c.transpose();
  out.p_CinW = -(out.R_WC * t_w2c);
  out.inliers = static_cast<int>(inl.size());
  out.med_reproj_px = reprojs[reprojs.size() / 2];
  return out;
}

void SplatLockEngine::updateOverlaysFromLockedRender(
    const std::vector<uint8_t>& rgb_img,
    const std::vector<float>& depth_img,
    const std::vector<float>& alpha_img,
    int w,
    int h,
    const Eigen::Matrix3d& R_ref,
    const Eigen::Vector3d& t_ref,
    const float K_ref[9],
    bool build_rgba) {
  if (w <= 0 || h <= 0 || rgb_img.size() != size_t(w) * h * 3) return;

  // 1) Always publish latest locked depth & alpha frame for <0.15ms live laser point gating
  {
    std::lock_guard<std::mutex> lk(splat_frame_mtx_);
    locked_splat_frame_.valid = true;
    locked_splat_frame_.w = w;
    locked_splat_frame_.h = h;
    locked_splat_frame_.R_ref = R_ref;
    locked_splat_frame_.t_ref = t_ref;
    std::memcpy(locked_splat_frame_.K_ref, K_ref, 9 * sizeof(float));
    locked_splat_frame_.depth = depth_img;
    locked_splat_frame_.alpha = alpha_img;
  }

  if (!build_rgba) return;

  // 2) Snapshot latest live 320x240 RGB for real-time full-res 640x480 AR Diff + splat-subtracted laser isolation
  std::vector<uint8_t> live320;
  {
    std::lock_guard<std::mutex> lk(live_rgb_mtx_);
    live320 = live_rgb320_;
  }
  const bool have_live = (live320.size() == size_t(kLiveRgbW) * kLiveRgbH * 3);

  std::vector<uint8_t> ghost(size_t(kPrevW) * kPrevH * 4);
  std::vector<uint8_t> ardiff(size_t(kPrevW) * kPrevH * 4, 0);
  int hole_px = 0;
  int amber_px = 0;
  const bool exact_1to1 = (w == kPrevW && h == kPrevH);

  for (int y = 0; y < kPrevH; ++y) {
    const int sy = exact_1to1 ? y : std::min(h - 1, (y * h) / kPrevH);
    const size_t srow = size_t(sy) * w;
    const size_t drow = size_t(y) * kPrevW;
    const int ly = std::min(kLiveRgbH - 1, (y * kLiveRgbH) / kPrevH);
    const size_t lrow = size_t(ly) * kLiveRgbW;
    for (int x = 0; x < kPrevW; ++x) {
      const int sx = exact_1to1 ? x : std::min(w - 1, (x * w) / kPrevW);
      const size_t spix = srow + sx;
      const size_t sidx = spix * 3;
      const size_t didx = (drow + x) * 4;
      const int rS = rgb_img[sidx + 0];
      const int gS = rgb_img[sidx + 1];
      const int bS = rgb_img[sidx + 2];
      ghost[didx + 0] = static_cast<uint8_t>(rS);
      ghost[didx + 1] = static_cast<uint8_t>(gS);
      ghost[didx + 2] = static_cast<uint8_t>(bS);
      ghost[didx + 3] = 255;

      const float aS = (spix < alpha_img.size()) ? alpha_img[spix] : 1.0f;
      if (aS < 0.65f) {
        // Glowing cyan: uncovered splat hole needing more sweeps/photos
        hole_px++;
        ardiff[didx + 0] = 36;
        ardiff[didx + 1] = 220;
        ardiff[didx + 2] = 255;
        ardiff[didx + 3] = 165;
      } else if (have_live) {
        const int lx = (kPrevW == kLiveRgbW * 2) ? (x >> 1) : std::min(kLiveRgbW - 1, (x * kLiveRgbW) / kPrevW);
        const size_t lidx = (lrow + lx) * 3;
        const int rL = live320[lidx + 0];
        const int gL = live320[lidx + 1];
        const int bL = live320[lidx + 2];
        // Splat-subtracted red/pink laser isolation: cancels static red objects (rL - rS ~ 0)!
        const int red_excess_diff = (rL - rS) - (gL - gS);
        const int red_excess_live = rL - gL;
        const int l1_diff = (std::abs(rL - rS) + std::abs(gL - gS) + std::abs(bL - bS)) / 3;
        if (red_excess_diff > 32 && red_excess_live > 28 && rL > 95) {
          // Neon magenta: live laser stripe isolated by 3D splat background subtraction!
          ardiff[didx + 0] = 255;
          ardiff[didx + 1] = 40;
          ardiff[didx + 2] = 210;
          ardiff[didx + 3] = 235;
        } else if (l1_diff > 34) {
          // Warm amber: photometric/geometric discrepancy needing refinement
          amber_px++;
          ardiff[didx + 0] = 255;
          ardiff[didx + 1] = 165;
          ardiff[didx + 2] = 30;
          ardiff[didx + 3] = 155;
        }
      }
    }
  }

  const float inv_tot = 100.0f / float(kPrevW * kPrevH);
  std::lock_guard<std::mutex> lk(status_mtx_);
  preview_ghost_rgba_.swap(ghost);
  preview_ardiff_rgba_.swap(ardiff);
  status_.has_preview = 1;
  status_.ar_hole_pct = float(hole_px) * inv_tot;
  status_.ar_amber_pct = float(amber_px) * inv_tot;
}

void SplatLockEngine::workerMain(
    int64_t sp_handle,
    std::string ply_path,
    std::string sfm_map_path,
    std::vector<KeyframePose> init_kfs) {
  // Run on BIG_POOL (3x Cortex-A715 on Fold5, never sharing LITTLE cores with vio-stereo/XNNPACK
  // or BIG_DEDICATED with vio-vis) for fast 15-20 Hz full 640x480 Virtual-Eye KLT & overlay.
  supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_POOL, "splat-lock", 0);

  const auto t_load0 = std::chrono::steady_clock::now();
  if (!loadPly(ply_path, scene_) || stop_req_.load(std::memory_order_acquire)) {
    state_.store(static_cast<int>(LockState::ERROR), std::memory_order_release);
    return;
  }

  // Optional Real-Photo Sparse-SfM 3D Anchor sidecar (<stem>.sfmmap.bin) for sub-mm hybrid lock!
  const std::string resolved_sfm = sfm_map_path.empty() ? deriveSfmMapPath(ply_path) : sfm_map_path;
  loadSfmMap(resolved_sfm, sfm_keyframes_);

  vk_ = std::make_unique<SplatLockVulkan>();
  bool vk_ok = vk_->init();
  if (vk_ok) {
    vk_ok = vk_->uploadScene(
        scene_.G, scene_.sh_degree,
        scene_.means.data(), scene_.cov9.data(),
        scene_.opacities.data(), scene_.sh.data());
  }
  SLLOG("SplatLock rasterizer backend: %s (htp_lg=%d loop_lg=%d periodic_relock=%d)",
        vk_ok ? vk_->deviceName().c_str() : "CPU",
        sp_lightglue_ready(), sp_loop_lightglue_ready(),
        periodic_relock_enabled_.load(std::memory_order_acquire) ? 1 : 0);

  CameraModel640 cam;
  {
    std::lock_guard<std::mutex> lk(cam_mtx_);
    cam = cam_;
  }

  // Synthesize 16 orbital hemisphere keyframes if caller had no sidecar / sparse poses
  std::vector<KeyframePose> kfs_to_index = std::move(init_kfs);
  if (kfs_to_index.empty()) {
    const float rad = std::max(0.45f, 1.75f * scene_.robust_radius);
    const Eigen::Vector3f c = scene_.center;
    const float elevs[2] = {0.38f, 0.08f};
    for (int ring = 0; ring < 2; ++ring) {
      for (int k = 0; k < 8; ++k) {
        const float az = float(k) * (2.0f * float(M_PI) / 8.0f) + (ring ? float(M_PI) / 8.0f : 0.0f);
        const float ce = std::cos(elevs[ring]), se = std::sin(elevs[ring]);
        Eigen::Vector3f pos = c + rad * Eigen::Vector3f(ce * std::cos(az), -se, ce * std::sin(az));
        Eigen::Vector3f fwd = (c - pos).normalized();
        Eigen::Vector3f world_down(0.0f, 1.0f, 0.0f);
        Eigen::Vector3f right = world_down.cross(fwd);
        if (right.norm() < 1e-3f) right = Eigen::Vector3f(1.0f, 0.0f, 0.0f);
        else right.normalize();
        Eigen::Vector3f down = fwd.cross(right).normalized();

        KeyframePose kp{};
        kp.c2w[0] = right.x(); kp.c2w[1] = down.x(); kp.c2w[2] = fwd.x(); kp.c2w[3] = pos.x();
        kp.c2w[4] = right.y(); kp.c2w[5] = down.y(); kp.c2w[6] = fwd.y(); kp.c2w[7] = pos.y();
        kp.c2w[8] = right.z(); kp.c2w[9] = down.z(); kp.c2w[10] = fwd.z(); kp.c2w[11] = pos.z();
        kp.c2w[12] = 0.0f; kp.c2w[13] = 0.0f; kp.c2w[14] = 0.0f; kp.c2w[15] = 1.0f;
        kp.k_norm[0] = 0.0f; kp.k_norm[1] = 0.0f; kp.k_norm[2] = 0.0f; kp.k_norm[3] = 0.0f;
        kfs_to_index.push_back(kp);
      }
    }
    SLLOG("Synthesized %zu orbital hemisphere keyframes (rad=%.2fm)", kfs_to_index.size(), rad);
  }
  if (kfs_to_index.size() > 16) kfs_to_index.resize(16);

  // Pre-render keyframes & index RACO-C + XFeat 3D digital landmarks
  keyframes_.clear();
  keyframes_.reserve(kfs_to_index.size());
  std::vector<uint8_t> rgb640, gray640(size_t(kW) * kH);
  std::vector<float> depth640, alpha640;
  int total_valid_3d = 0;

  for (size_t ki = 0; ki < kfs_to_index.size(); ++ki) {
    if (stop_req_.load(std::memory_order_acquire)) return;
    const auto& kp_in = kfs_to_index[ki];
    float K[9] = {
        float(cam.fx), 0.0f, float(cam.cx),
        0.0f, float(cam.fy), float(cam.cy),
        0.0f, 0.0f, 1.0f,
    };
    if (kp_in.k_norm[0] > 0.1f && kp_in.k_norm[1] > 0.1f) {
      K[0] = kp_in.k_norm[0] * float(kW);
      K[4] = kp_in.k_norm[1] * float(kH);
      K[2] = kp_in.k_norm[2] * float(kW);
      K[5] = kp_in.k_norm[3] * float(kH);
    }
    const float K_vk[9] = {
        K[0], 0.0f, K[2] + 0.5f,
        0.0f, K[4], K[5] + 0.5f,
        0.0f, 0.0f, 1.0f,
    };

    renderView(scene_, kp_in.c2w, K_vk, rgb640, depth640, alpha640);
    IndexedKeyframe kf;
    for (int r = 0; r < 4; ++r) {
      for (int c = 0; c < 4; ++c) kf.c2w(r, c) = kp_in.c2w[r * 4 + c];
    }
    std::memcpy(kf.K, K, sizeof(K));
    kf.kps.resize(size_t(kMaxKp) * 2);
    kf.covs.resize(size_t(kMaxKp) * 3);
    kf.descs.resize(size_t(kMaxKp) * kDescDim);

    const int n_det = raco_detect_rgb640(rgb640.data(), kMaxKp, kf.kps.data(), kf.covs.data());
    if (n_det >= 20) {
      rgb640ToGray(rgb640.data(), gray640.data());
      const int n_desc = sp_extract_desc_gray640(sp_handle, gray640.data(), kf.kps.data(), n_det, kf.descs.data());
      if (n_desc == n_det) {
        kf.n_kp = n_det;
        kf.kps.resize(size_t(n_det) * 2);
        kf.covs.resize(size_t(n_det) * 3);
        kf.descs.resize(size_t(n_det) * kDescDim);
        backprojectSplatKps(kf.kps.data(), n_det, depth640, alpha640, kp_in.c2w, K, kf.pts3d, kf.valid);
        int vcnt = 0;
        for (uint8_t v : kf.valid) vcnt += v;
        if (vcnt >= 15) {
          total_valid_3d += vcnt;
          keyframes_.push_back(std::move(kf));
        }
      }
    }
    {
      std::lock_guard<std::mutex> lk(status_mtx_);
      status_.gaussians = scene_.G;
      status_.keyframes = static_cast<int>(keyframes_.size());
      status_.using_vulkan = vk_ok ? 1 : 0;
    }
  }

  const double load_ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t_load0).count();
  if (keyframes_.empty() && sfm_keyframes_.empty()) {
    SLLOGW("SplatLock failed to index any valid keyframes (load %.0f ms)", load_ms);
    state_.store(static_cast<int>(LockState::ERROR), std::memory_order_release);
    return;
  }

  SLLOG("SplatLock READY in %.0f ms: G=%d KFs=%zu sfmKFs=%zu valid3D=%d backend=%s",
        load_ms, scene_.G, keyframes_.size(), sfm_keyframes_.size(), total_valid_3d, vk_ok ? "Vulkan" : "CPU");
  state_.store(static_cast<int>(LockState::SEARCHING), std::memory_order_release);

  uint64_t last_seq = 0;
  uint32_t klt_tick_idx = 0;
  int consecutive_misses = 0;
  int klt_misses = 0;
  float lock_hz_ema = 0.0f;
  auto last_cold_tp = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  auto last_lg_fallback_tp = std::chrono::steady_clock::now() - std::chrono::seconds(1);
  auto last_sfm_anchor_tp = std::chrono::steady_clock::now() - std::chrono::seconds(2);
  auto last_klt_tick_tp = std::chrono::steady_clock::now();
  bool have_klt_tick = false;

  // 2-frame consensus recovery candidate: prevents permanent jump-rejection deadlock when
  // VIO drifts slightly beyond the single-frame gate (>22mm or >2.5deg) while KLT/SfM tracks
  // with 40-100 sub-pixel inliers! Single-frame outliers are still rejected; only 2 agreeing
  // consecutive high-inlier frames (within 6mm & 1.0deg) recover lock.
  bool has_jump_cand = false;
  Eigen::Matrix3d jump_cand_R_sv = Eigen::Matrix3d::Identity();
  Eigen::Vector3d jump_cand_t_sv = Eigen::Vector3d::Zero();
  auto jump_cand_tp = std::chrono::steady_clock::now();

  // Cached 640x480 distorted -> 640x480 ideal pinhole remap for crisp 15-20 Hz full-res Virtual-Eye KLT
  CameraModel640 map_cam{};
  bool undist_map_ready = false;
  cv::Mat undist_map1_640, undist_map2_640;
  cv::Mat live_gray640_undist(kH, kW, CV_8UC1);
  cv::Mat live_gray_half(kH / 2, kW / 2, CV_8UC1);
  cv::Mat gftt_mask_half(kH / 2, kW / 2, CV_8UC1);
  cv::Mat virt_gray640(kH, kW, CV_8UC1);
  cv::Mat virt_gray640_matched(kH, kW, CV_8UC1);
  cv::Mat laser_mask640(kH, kW, CV_8UC1);
  cv::Mat red_mask320(kLiveRgbH, kLiveRgbW, CV_8UC1);
  cv::Mat red_mask320_dil(kLiveRgbH, kLiveRgbW, CV_8UC1);
  cv::Mat red_mask640(kH, kW, CV_8UC1);
  const cv::Mat dil_kernel_320 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
  std::vector<cv::Mat> pyr_live, pyr_virt;

  std::vector<int> pairs(size_t(kMaxKp) * 2);
  std::vector<float> scores(kMaxKp);
  std::vector<float> ren_kps(size_t(kMaxKp) * 2);
  std::vector<float> ren_covs(size_t(kMaxKp) * 3);
  std::vector<float> ren_descs(size_t(kMaxKp) * kDescDim);
  std::vector<float> ren_pts3d;
  std::vector<uint8_t> ren_valid;

  while (!stop_req_.load(std::memory_order_acquire)) {
    // Check for zero-interruption live refined PLY hot-swap before next lock cycle!
    {
      bool do_hs = false;
      std::string hs_ply;
      std::vector<KeyframePose> hs_kfs;
      {
        std::lock_guard<std::mutex> lk(hotswap_mtx_);
        if (hotswap_pending_) {
          do_hs = true;
          hs_ply = std::move(hotswap_ply_path_);
          hs_kfs = std::move(hotswap_new_kfs_);
          hotswap_pending_ = false;
        }
      }
      if (do_hs && !hs_ply.empty()) {
        const auto ths0 = std::chrono::steady_clock::now();
        SplatScene new_scene;
        if (loadPly(hs_ply, new_scene)) {
          scene_ = std::move(new_scene);
          if (vk_ && vk_->isReady()) {
            vk_->uploadScene(
                scene_.G, scene_.sh_degree,
                scene_.means.data(), scene_.cov9.data(),
                scene_.opacities.data(), scene_.sh.data());
          }
          CameraModel640 cam_hs;
          {
            std::lock_guard<std::mutex> lk(cam_mtx_);
            cam_hs = cam_;
          }
          int added_kfs = 0;
          for (const auto& kp_in : hs_kfs) {
            if (stop_req_.load(std::memory_order_acquire)) break;
            float K[9] = {
                float(cam_hs.fx), 0.0f, float(cam_hs.cx),
                0.0f, float(cam_hs.fy), float(cam_hs.cy),
                0.0f, 0.0f, 1.0f,
            };
            if (kp_in.k_norm[0] > 0.1f && kp_in.k_norm[1] > 0.1f) {
              K[0] = kp_in.k_norm[0] * float(kW);
              K[4] = kp_in.k_norm[1] * float(kH);
              K[2] = kp_in.k_norm[2] * float(kW);
              K[5] = kp_in.k_norm[3] * float(kH);
            }
            const float K_vk[9] = {
                K[0], 0.0f, K[2] + 0.5f,
                0.0f, K[4], K[5] + 0.5f,
                0.0f, 0.0f, 1.0f,
            };
            renderView(scene_, kp_in.c2w, K_vk, rgb640, depth640, alpha640);
            IndexedKeyframe kf;
            for (int r = 0; r < 4; ++r) {
              for (int c = 0; c < 4; ++c) kf.c2w(r, c) = kp_in.c2w[r * 4 + c];
            }
            std::memcpy(kf.K, K, sizeof(K));
            kf.kps.resize(size_t(kMaxKp) * 2);
            kf.covs.resize(size_t(kMaxKp) * 3);
            kf.descs.resize(size_t(kMaxKp) * kDescDim);
            const int n_det = raco_detect_rgb640(rgb640.data(), kMaxKp, kf.kps.data(), kf.covs.data());
            if (n_det >= 20) {
              rgb640ToGray(rgb640.data(), gray640.data());
              const int n_desc = sp_extract_desc_gray640(sp_handle, gray640.data(), kf.kps.data(), n_det, kf.descs.data());
              if (n_desc == n_det) {
                kf.n_kp = n_det;
                kf.kps.resize(size_t(n_det) * 2);
                kf.covs.resize(size_t(n_det) * 3);
                kf.descs.resize(size_t(n_det) * kDescDim);
                backprojectSplatKps(kf.kps.data(), n_det, depth640, alpha640, kp_in.c2w, K, kf.pts3d, kf.valid);
                int vcnt = 0;
                for (uint8_t v : kf.valid) vcnt += v;
                if (vcnt >= 15) {
                  if (keyframes_.size() >= 32) keyframes_.erase(keyframes_.begin());
                  keyframes_.push_back(std::move(kf));
                  added_kfs++;
                }
              }
            }
          }
          {
            std::lock_guard<std::mutex> lk(status_mtx_);
            status_.gaussians = scene_.G;
            status_.keyframes = static_cast<int>(keyframes_.size());
            status_.lock_count++;
          }
          const double hs_ms = std::chrono::duration<double, std::milli>(
              std::chrono::steady_clock::now() - ths0).count();
          SLLOG("SplatLock HOT-SWAP complete in %.0f ms: G=%d KFs=%zu (+%d) — lock uninterrupted!",
                hs_ms, scene_.G, keyframes_.size(), added_kfs);
        } else {
          SLLOGW("SplatLock HOT-SWAP failed loading %s", hs_ply.c_str());
        }
      }
    }

    LiveFrame frame;
    {
      std::unique_lock<std::mutex> lk(frame_mtx_);
      frame_cv_.wait_for(lk, std::chrono::milliseconds(120), [&] {
        return stop_req_.load(std::memory_order_acquire) || pending_frame_.seq != last_seq;
      });
      if (stop_req_.load(std::memory_order_acquire)) break;
      if (pending_frame_.seq == last_seq) continue;
      frame = pending_frame_;
      last_seq = frame.seq;
    }
    if (frame.n_kp < 20 || frame.epoch < min_valid_epoch_.load(std::memory_order_acquire)) {
      has_jump_cand = false;
      continue;
    }

    const auto now_tp = std::chrono::steady_clock::now();

    {
      std::lock_guard<std::mutex> lk(cam_mtx_);
      cam = cam_;
    }
    const float K_live[9] = {
        float(cam.fx), 0.0f, float(cam.cx),
        0.0f, float(cam.fy), float(cam.cy),
        0.0f, 0.0f, 1.0f,
    };
    // Exact full-resolution 640x480 pinhole alignment between OpenCV remap (pixel center x)
    // and Vulkan 3DGS rasterizer (pixel center x + 0.5): 0.000 px systematic offset!
    const float K_640_vk[9] = {
        float(cam.fx), 0.0f, float(cam.cx) + 0.5f,
        0.0f, float(cam.fy), float(cam.cy) + 0.5f,
        0.0f, 0.0f, 1.0f,
    };

    if (!undist_map_ready ||
        std::abs(cam.fx - map_cam.fx) > 1e-4 || std::abs(cam.fy - map_cam.fy) > 1e-4 ||
        std::abs(cam.cx - map_cam.cx) > 1e-4 || std::abs(cam.cy - map_cam.cy) > 1e-4 ||
        std::abs(cam.k1 - map_cam.k1) > 1e-6 || std::abs(cam.k2 - map_cam.k2) > 1e-6) {
      cv::Mat K_src = (cv::Mat_<double>(3, 3) <<
          cam.fx, 0.0, cam.cx,
          0.0, cam.fy, cam.cy,
          0.0, 0.0, 1.0);
      cv::Mat D_src = (cv::Mat_<double>(1, 4) << cam.k1, cam.k2, cam.p1, cam.p2);
      cv::initUndistortRectifyMap(
          K_src, D_src, cv::Mat(), K_src, cv::Size(kW, kH),
          CV_16SC2, undist_map1_640, undist_map2_640);
      map_cam = cam;
      undist_map_ready = true;
    }

    auto clearTightObs = [&]() {
      ClearObsCallback cb;
      {
        std::lock_guard<std::mutex> lk(tight_cb_mtx_);
        cb = tight_clear_cb_;
      }
      if (cb) cb();
    };
    // source_kind: 0 = Splat LG, 1 = Splat 640x480 KLT, 2 = Real-Photo Sparse-SfM Anchor
    auto emitTightObs = [&](double ts, uint32_t a_epoch, uint8_t source_kind, const PnpResult& res,
                            const Eigen::Matrix3d& R_sv, const Eigen::Vector3d& t_sv) -> bool {
      TightObsCallback cb;
      {
        std::lock_guard<std::mutex> lk(tight_cb_mtx_);
        cb = tight_obs_cb_;
      }
      if (!cb || res.inlier_corrs.size() < 6 || cam.fx <= 50.0 || cam.fy <= 50.0) return false;
      TightObsBatch batch;
      batch.ts = ts;
      batch.anchor_epoch = a_epoch;
      batch.is_klt = (source_kind == 1);
      batch.source_kind = source_kind;
      batch.reproj_px = res.med_reproj_px;
      batch.obs.reserve(res.inlier_corrs.size());
      const Eigen::Matrix3d R_vs = R_sv.transpose();
      const double inv_fx = 1.0 / cam.fx;
      const double inv_fy = 1.0 / cam.fy;
      for (const auto& c : res.inlier_corrs) {
        const Eigen::Vector3d p_w_vio = R_vs * (c.p_splat - t_sv);
        const Eigen::Vector2d uv_norm(
            (c.uv_pinhole.x() - cam.cx) * inv_fx,
            (c.uv_pinhole.y() - cam.cy) * inv_fy);
        if (!p_w_vio.allFinite() || !uv_norm.allFinite()) continue;
        batch.obs.push_back(TightObs{p_w_vio, uv_norm, c.cov_xx, c.cov_xy, c.cov_yy});
      }
      if (batch.obs.size() < 6) return false;
      cb(std::move(batch));
      return true;
    };

    // Detect VIO reboot -> force clean relocalization into the exact same splat world
    bool cur_locked = false;
    bool had_prior_alignment = false;
    bool vio_rebooted = false;
    Eigen::Matrix3d R_sv_cur = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_sv_cur = Eigen::Vector3d::Zero();
    Eigen::Matrix3d R_sv_base_cur = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_sv_base_cur = Eigen::Vector3d::Zero();
    uint32_t cur_anchor_epoch = 0;
    {
      std::lock_guard<std::mutex> lk(align_mtx_);
      if (has_alignment_ && frame.epoch != locked_epoch_) {
        SLLOG("SuperVINS reboot epoch %u -> %u; relocalizing to splat", locked_epoch_, frame.epoch);
        has_alignment_ = false;
        vio_rebooted = true;
        state_.store(static_cast<int>(LockState::RELOCALIZING), std::memory_order_release);
      }
      had_prior_alignment = has_alignment_;
      cur_locked = (state_.load(std::memory_order_acquire) == static_cast<int>(LockState::LOCKED)) && has_alignment_;
      R_sv_cur = R_sv_;
      t_sv_cur = t_sv_;
      R_sv_base_cur = R_sv_base_;
      t_sv_base_cur = t_sv_base_;
      cur_anchor_epoch = anchor_epoch_;
    }
    if (vio_rebooted) {
      clearTightObs();
      has_jump_cand = false;
    }

    auto emitCrossWorldLoop = [&](const CrossWorldLoopEvent& ev) {
      CrossWorldLoopCallback cb;
      {
        std::lock_guard<std::mutex> lk(cw_cb_mtx_);
        cb = cw_loop_cb_;
      }
      if (cb) cb(ev);
    };
    auto emitBaseReanchor = [&]() {
      BaseReanchorCallback cb;
      {
        std::lock_guard<std::mutex> lk(cw_cb_mtx_);
        cb = base_reanchor_cb_;
      }
      if (cb) cb();
    };

    // Compute exact 4-DoF cross-world drift (cw_yaw, cw_t) in frozen base W_vio frame so
    // T_sv_active = T_sv_base * D_cw maps drifted raw VIO cleanly back onto the virtual splat
    // without moving T_sv_base (allowing PoseGraph4DoF to warp the entire drifted segment seamlessly).
    auto tryCrossWorld4DoF = [&](const PnpResult& m,
                                  double& out_cw_yaw,
                                  Eigen::Vector3d& out_cw_t,
                                  Eigen::Matrix3d& out_R_sv,
                                  Eigen::Vector3d& out_t_sv,
                                  double& out_grav_deg) -> bool {
      const Eigen::Matrix3d R_true_vio = R_sv_base_cur.transpose() * m.R_WC;
      const Eigen::Vector3d p_true_vio = R_sv_base_cur.transpose() * (m.p_CinW - t_sv_base_cur);
      const Eigen::Matrix3d R_err = R_true_vio * frame.R_WC_raw.transpose();
      out_grav_deg = std::acos(std::clamp(R_err(2, 2), -1.0, 1.0)) * (180.0 / M_PI);
      if (!std::isfinite(out_grav_deg) || out_grav_deg >= 2.5) return false;
      out_cw_yaw = wrapAnglePi(std::atan2(R_err(1, 0), R_err(0, 0)));
      const Eigen::Matrix3d Rz = rotZ4DoF(out_cw_yaw);
      out_cw_t = p_true_vio - Rz * frame.p_CinW_raw;
      if (!out_cw_t.allFinite() || !std::isfinite(out_cw_yaw)) return false;
      out_R_sv = R_sv_base_cur * Rz;
      out_t_sv = R_sv_base_cur * out_cw_t + t_sv_base_cur;
      return out_R_sv.allFinite() && out_t_sv.allFinite();
    };

    // Pace ONLY cold-start LightGlue search (~5 Hz); once LOCKED, run at full 20 Hz on every VIO frame!
    if (!cur_locked) {
      const double since_ms = std::chrono::duration<double, std::milli>(now_tp - last_cold_tp).count();
      if (since_ms < 180.0) continue;
      last_cold_tp = now_tp;
      if (!lgAnyReady()) continue;
    }

    std::vector<Eigen::Vector2d> live_pinhole;
    undistortLiveKps(frame.kps.data(), frame.n_kp, live_pinhole);

    // Helper 1: Full 640x480 Render-and-Match via RaCo-C + XFeat + LightGlue (cold-start & recovery fallback)
    auto renderAndMatch = [&](const Eigen::Matrix3d& R_guess, const Eigen::Vector3d& t_guess,
                              double& out_ren_ms, double& out_match_ms, bool save_preview,
                              bool nonblocking = false, bool* out_busy = nullptr) -> PnpResult {
      if (out_busy) *out_busy = false;
      float c2w_g[16] = {
          float(R_guess(0, 0)), float(R_guess(0, 1)), float(R_guess(0, 2)), float(t_guess.x()),
          float(R_guess(1, 0)), float(R_guess(1, 1)), float(R_guess(1, 2)), float(t_guess.y()),
          float(R_guess(2, 0)), float(R_guess(2, 1)), float(R_guess(2, 2)), float(t_guess.z()),
          0.0f, 0.0f, 0.0f, 1.0f,
      };
      const auto tr0 = std::chrono::steady_clock::now();
      renderView(scene_, c2w_g, K_640_vk, rgb640, depth640, alpha640);
      out_ren_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      if (save_preview) updateOverlaysFromLockedRender(rgb640, depth640, alpha640, kW, kH, R_guess, t_guess, K_640_vk);

      const auto tm0 = std::chrono::steady_clock::now();
      if (!lgAnyReady()) {
        out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        return PnpResult{};
      }
      const int n_s = raco_detect_rgb640(rgb640.data(), kMaxKp, ren_kps.data(), ren_covs.data());
      if (n_s < 20) {
        out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        return PnpResult{};
      }
      rgb640ToGray(rgb640.data(), gray640.data());
      const int n_d = sp_extract_desc_gray640(sp_handle, gray640.data(), ren_kps.data(), n_s, ren_descs.data());
      if (n_d != n_s) {
        out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        return PnpResult{};
      }
      const int nm = lgMatchScored(
          frame.kps.data(), frame.descs.data(), frame.n_kp,
          ren_kps.data(), ren_descs.data(), n_s,
          0.08f, pairs.data(), scores.data(), kMaxKp, nonblocking, stop_req_);
      if (nm < 0 && out_busy) *out_busy = true;
      if (nm < 12) {
        out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        return PnpResult{};
      }

      backprojectSplatKps(ren_kps.data(), n_s, depth640, alpha640, c2w_g, K_live, ren_pts3d, ren_valid);
      std::vector<Eigen::Vector3d> p3d;
      std::vector<Eigen::Vector2d> p2d;
      std::vector<Eigen::Vector3f> cl, cs;
      p3d.reserve(nm); p2d.reserve(nm); cl.reserve(nm); cs.reserve(nm);
      for (int m = 0; m < nm; ++m) {
        const int a = pairs[m * 2 + 0];
        const int b = pairs[m * 2 + 1];
        if (a < 0 || a >= frame.n_kp || b < 0 || b >= n_s || !ren_valid[b]) continue;
        p3d.emplace_back(ren_pts3d[size_t(b) * 3 + 0], ren_pts3d[size_t(b) * 3 + 1], ren_pts3d[size_t(b) * 3 + 2]);
        p2d.push_back(live_pinhole[a]);
        cl.emplace_back(frame.covs[size_t(a) * 3 + 0], frame.covs[size_t(a) * 3 + 1], frame.covs[size_t(a) * 3 + 2]);
        cs.emplace_back(ren_covs[size_t(b) * 3 + 0], ren_covs[size_t(b) * 3 + 1], ren_covs[size_t(b) * 3 + 2]);
      }
      PnpResult res = solvePoseWithRacoCov(p3d, p2d, cl, cs, cam);
      out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
      return res;
    };

    // Helper 2 (Upgrade #1): Build undistorted 640x480 live red laser-stripe exclusion mask
    // combining exact projected/detected stripe points + PCA band + gated red-excess safety net.
    auto buildLaserExcludeMask640 = [&](const std::vector<uint8_t>& virt_rgb640,
                                        bool check_red_safety,
                                        cv::Mat& out_mask) -> bool {
      out_mask.setTo(0);
      bool any = false;

      LaserMaskState lm;
      {
        std::lock_guard<std::mutex> lk(laser_mask_mtx_);
        lm = laser_mask_;
      }
      const bool lm_fresh = lm.has_update &&
          std::chrono::duration<double, std::milli>(now_tp - lm.updated_tp).count() < 500.0;

      if (lm_fresh) {
        if (lm.pts_xy.size() >= 2) {
          const int n_lp = int(lm.pts_xy.size() / 2);
          std::vector<Eigen::Vector2d> up;
          undistortLiveKps(lm.pts_xy.data(), n_lp, up);
          cv::Point prev_pt(-1000, -1000);
          bool has_prev = false;
          for (int i = 0; i < n_lp; ++i) {
            const int x = int(std::lround(up[i].x()));
            const int y = int(std::lround(up[i].y()));
            if (x < -32 || x >= kW + 32 || y < -32 || y >= kH + 32) {
              has_prev = false;
              continue;
            }
            const cv::Point cur(x, y);
            cv::circle(out_mask, cur, 20, cv::Scalar(255), cv::FILLED);
            if (has_prev) {
              const int dx = cur.x - prev_pt.x, dy = cur.y - prev_pt.y;
              if (dx * dx + dy * dy <= 42 * 42) {
                cv::line(out_mask, prev_pt, cur, cv::Scalar(255), 36);
              }
            }
            prev_pt = cur;
            has_prev = true;
            any = true;
          }
        } else if (lm.band_on) {
          // Sample 17 points along the raw PCA stripe line, undistort to ideal pinhole, draw thick polyline
          const float tx = -lm.band_ny;
          const float ty = lm.band_nx;
          float raw_line[17 * 2];
          for (int k = 0; k < 17; ++k) {
            const float s = (float(k) - 8.0f) * 55.0f;
            raw_line[k * 2 + 0] = std::clamp(lm.band_cx + s * tx, 0.0f, float(kW - 1));
            raw_line[k * 2 + 1] = std::clamp(lm.band_cy + s * ty, 0.0f, float(kH - 1));
          }
          std::vector<Eigen::Vector2d> up;
          undistortLiveKps(raw_line, 17, up);
          const int thick = std::clamp(int(std::lround(2.0f * lm.band_hw)), 28, 84);
          for (int k = 0; k + 1 < 17; ++k) {
            cv::line(out_mask,
                     cv::Point(int(std::lround(up[k].x())), int(std::lround(up[k].y()))),
                     cv::Point(int(std::lround(up[k + 1].x())), int(std::lround(up[k + 1].y()))),
                     cv::Scalar(255), thick);
          }
          any = true;
        }
      }

      // Layer B safety net: splat-subtracted live red-laser excess cancels static red objects
      // (rL - rS ~ 0) while catching un-triangulated laser fan/specular stripe pixels.
      // Only run when laser is active (lm_fresh) or every 4th frame when laser is idle.
      if ((lm_fresh || check_red_safety) && virt_rgb640.size() == size_t(kW) * kH * 3) {
        std::vector<uint8_t> live320;
        {
          std::lock_guard<std::mutex> lk(live_rgb_mtx_);
          live320 = live_rgb320_;
        }
        if (live320.size() == size_t(kLiveRgbW) * kLiveRgbH * 3) {
          red_mask320.setTo(0);
          int red_cnt = 0;
          for (int y = 0; y < kLiveRgbH; ++y) {
            uint8_t* mrow = red_mask320.ptr<uint8_t>(y);
            const size_t srow = size_t(std::min(kH - 1, y * 2)) * kW;
            const size_t lrow = size_t(y) * kLiveRgbW;
            for (int x = 0; x < kLiveRgbW; ++x) {
              const size_t lidx = (lrow + x) * 3;
              const int rL = live320[lidx + 0];
              if (rL <= 115) continue;
              const int gL = live320[lidx + 1];
              const int red_live = rL - gL;
              if (red_live <= 36) continue;
              const size_t sidx = (srow + std::min(kW - 1, x * 2)) * 3;
              const int rS = virt_rgb640[sidx + 0];
              const int gS = virt_rgb640[sidx + 1];
              const int red_diff = (rL - rS) - (gL - gS);
              if (red_diff > 42) {
                mrow[x] = 255;
                red_cnt++;
              }
            }
          }
          // Cap at 25% of frame so a sudden white-balance shift can never mask out the scene
          if (red_cnt >= 12 && red_cnt < (kLiveRgbW * kLiveRgbH) / 4) {
            cv::dilate(red_mask320, red_mask320_dil, dil_kernel_320);
            cv::resize(red_mask320_dil, red_mask640, cv::Size(kW, kH), 0.0, 0.0, cv::INTER_NEAREST);
            cv::bitwise_or(out_mask, red_mask640, out_mask);
            any = true;
          }
        }
      }
      return any;
    };

    // Helper 3 (Upgrade #2): Match live XFeat/RaCo-C descriptors directly against Real-Photo
    // Sparse-SfM 3D Anchor Keyframes (sub-mm bundle-adjusted 3D points, zero ReSplat blur!).
    auto matchRealSfmAnchor = [&](const Eigen::Matrix3d* R_guess_opt,
                                  const Eigen::Vector3d* t_guess_opt,
                                  int max_try_kfs,
                                  double max_reproj_err,
                                  bool nonblocking,
                                  double& out_match_ms,
                                  bool* out_busy = nullptr) -> PnpResult {
      if (out_busy) *out_busy = false;
      const auto tm0 = std::chrono::steady_clock::now();
      if (sfm_keyframes_.empty() || !lgAnyReady() || frame.n_kp < 20) {
        out_match_ms = 0.0;
        return PnpResult{};
      }

      struct Cand { size_t idx; double score; };
      std::vector<Cand> cands;
      cands.reserve(sfm_keyframes_.size());

      if (R_guess_opt && t_guess_opt) {
        // Pose-guided selection: pick nearest real-photo keyframe(s) within 35 deg & 0.45 m
        const Eigen::Vector3d cur_look = R_guess_opt->col(2);
        for (size_t i = 0; i < sfm_keyframes_.size(); ++i) {
          const auto& kf = sfm_keyframes_[i];
          const Eigen::Vector3d kf_pos(kf.c2w(0, 3), kf.c2w(1, 3), kf.c2w(2, 3));
          const Eigen::Vector3d kf_look(kf.c2w(0, 2), kf.c2w(1, 2), kf.c2w(2, 2));
          const double dot = cur_look.dot(kf_look);
          const double dist = (*t_guess_opt - kf_pos).norm();
          if (dot < 0.819 || dist > 0.45) continue;  // cos(35 deg) = 0.819
          const double score = dot - 0.65 * dist;
          cands.push_back({i, score});
        }
      } else {
        // Cold-start global descriptor ranking (O(1) cosine similarity per SfM keyframe)
        float live_g[kDescDim] = {};
        for (int i = 0; i < frame.n_kp; ++i) {
          const float* d = frame.descs.data() + size_t(i) * kDescDim;
          for (int c = 0; c < kDescDim; ++c) live_g[c] += d[c];
        }
        double n2 = 0.0;
        for (int c = 0; c < kDescDim; ++c) n2 += double(live_g[c]) * double(live_g[c]);
        if (n2 > 1e-12) {
          const float inv = float(1.0 / std::sqrt(n2));
          for (int c = 0; c < kDescDim; ++c) live_g[c] *= inv;
        }
        for (size_t i = 0; i < sfm_keyframes_.size(); ++i) {
          double sim = 0.0;
          for (int c = 0; c < kDescDim; ++c) sim += double(live_g[c]) * double(sfm_keyframes_[i].global_desc[c]);
          cands.push_back({i, sim});
        }
      }

      if (cands.empty()) {
        out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        return PnpResult{};
      }
      std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.score > b.score;
      });

      PnpResult best;
      const size_t try_n = std::min<size_t>(size_t(std::max(1, max_try_kfs)), cands.size());
      for (size_t ci = 0; ci < try_n; ++ci) {
        if (stop_req_.load(std::memory_order_acquire)) break;
        const auto& kf = sfm_keyframes_[cands[ci].idx];
        const int nm = lgMatchScored(
            frame.kps.data(), frame.descs.data(), frame.n_kp,
            kf.kps.data(), kf.descs.data(), kf.n_pts,
            0.10f, pairs.data(), scores.data(), kMaxKp, nonblocking, stop_req_);
        if (nm < 0) {
          if (out_busy) *out_busy = true;
          break;  // HTP / LoopMatcher busy -> skip without stalling 20 Hz KLT!
        }
        if (nm < 12) continue;

        std::vector<Eigen::Vector3d> p3d;
        std::vector<Eigen::Vector2d> p2d;
        std::vector<Eigen::Vector3f> cl, cs;
        p3d.reserve(size_t(nm));
        p2d.reserve(size_t(nm));
        cl.reserve(size_t(nm));
        cs.reserve(size_t(nm));
        for (int m = 0; m < nm; ++m) {
          const int a = pairs[m * 2 + 0];
          const int b = pairs[m * 2 + 1];
          if (a < 0 || a >= frame.n_kp || b < 0 || b >= kf.n_pts) continue;
          p3d.emplace_back(kf.pts3d[size_t(b) * 3 + 0],
                           kf.pts3d[size_t(b) * 3 + 1],
                           kf.pts3d[size_t(b) * 3 + 2]);
          p2d.push_back(live_pinhole[a]);
          cl.emplace_back(frame.covs[size_t(a) * 3 + 0],
                          frame.covs[size_t(a) * 3 + 1],
                          frame.covs[size_t(a) * 3 + 2]);
          const float ep = (b < int(kf.err_px.size())) ? kf.err_px[b] : 0.6f;
          const float svar = std::clamp(ep * ep, 0.15f, 1.50f);
          cs.emplace_back(svar, 0.0f, svar);
        }
        if (p3d.size() < 12) continue;
        PnpResult r = solvePoseWithRacoCov(p3d, p2d, cl, cs, cam,
                                           /*max_ransac_iters=*/400, max_reproj_err);
        if (r.ok && (r.inliers > best.inliers ||
                     (r.inliers == best.inliers && r.med_reproj_px < best.med_reproj_px))) {
          best = std::move(r);
          if (best.inliers >= 28 && best.med_reproj_px < 1.35f) break;
        }
      }
      out_match_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
      return best;
    };

    // Helper 4 (Upgrades #1 + #3 - Full 640x480 15-20 Hz Virtual Eye on BIG_POOL + Adreno 740):
    // 640x480 5-pass GPU Virtual Render (50% Median Surface Depth, cached readback) + Live Laser-Stripe Mask +
    // Photometric LUT + 3-level FB Pyramidal KLT + 7x7 ZNCC + Full 640x480 Ghost/ARDiff every frame (0 NPU!).
    auto trackVirtualEyeKlt = [&](const Eigen::Matrix3d& R_guess, const Eigen::Vector3d& t_guess,
                                  double& out_ren_ms, double& out_klt_ms) -> PnpResult {
      const uint32_t tick_n = klt_tick_idx++;
      float c2w_g[16] = {
          float(R_guess(0, 0)), float(R_guess(0, 1)), float(R_guess(0, 2)), float(t_guess.x()),
          float(R_guess(1, 0)), float(R_guess(1, 1)), float(R_guess(1, 2)), float(t_guess.y()),
          float(R_guess(2, 0)), float(R_guess(2, 1)), float(R_guess(2, 2)), float(t_guess.z()),
          0.0f, 0.0f, 0.0f, 1.0f,
      };
      const auto tr0 = std::chrono::steady_clock::now();
      renderViewRes(scene_, c2w_g, K_640_vk, kW, kH, rgb640, depth640, alpha640);
      out_ren_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
      // Full 640x480 crisp Ghost/ARDiff overlay + laser depth snapshot updated EVERY tick!
      updateOverlaysFromLockedRender(
          rgb640, depth640, alpha640, kW, kH, R_guess, t_guess, K_640_vk, /*build_rgba=*/true);

      const auto tk0 = std::chrono::steady_clock::now();
      if (frame.gray640.size() != size_t(kW) * kH) {
        out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
        return PnpResult{};
      }

      // 1) Remap live 640x480 UW gray -> 640x480 ideal pinhole matching K_640_vk to 0.000 px
      const cv::Mat live640_mat(kH, kW, CV_8UC1, const_cast<uint8_t*>(frame.gray640.data()));
      cv::remap(live640_mat, live_gray640_undist, undist_map1_640, undist_map2_640,
                cv::INTER_LINEAR, cv::BORDER_REPLICATE);
      rgb640ToGray(rgb640.data(), virt_gray640.data);

      // Build live red laser-stripe exclusion mask in undistorted 640x480 coordinates
      const bool has_laser_mask = buildLaserExcludeMask640(
          rgb640, /*check_red_safety=*/(tick_n & 3u) == 0u, laser_mask640);
      const uint8_t* lm_ptr = has_laser_mask ? laser_mask640.data : nullptr;

      // 2) Photometric gain+offset matching over valid opaque, non-laser splat pixels
      double sumL = 0.0, sumL2 = 0.0, sumV = 0.0, sumV2 = 0.0;
      int cnt_ov = 0;
      const uint8_t* lptr = live_gray640_undist.data;
      const uint8_t* vptr = virt_gray640.data;
      for (int y = 8; y < kH - 8; y += 4) {
        const size_t row = size_t(y) * kW;
        for (int x = 8; x < kW - 8; x += 4) {
          const size_t p = row + x;
          if (alpha640[p] < 0.80f) continue;
          if (lm_ptr && lm_ptr[p] != 0) continue;
          const double lv = double(lptr[p]);
          const double vv = double(vptr[p]);
          sumL += lv; sumL2 += lv * lv;
          sumV += vv; sumV2 += vv * vv;
          cnt_ov++;
        }
      }
      if (cnt_ov < 80) {
        out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
        return PnpResult{};
      }
      const double inv_n = 1.0 / double(cnt_ov);
      const double meanL = sumL * inv_n, meanV = sumV * inv_n;
      const double stdL = std::sqrt(std::max(16.0, sumL2 * inv_n - meanL * meanL));
      const double stdV = std::sqrt(std::max(16.0, sumV2 * inv_n - meanV * meanV));
      const double gain = std::clamp(stdL / stdV, 0.35, 3.0);
      const double bias = meanL - gain * meanV;
      uint8_t lut[256];
      for (int i = 0; i < 256; ++i) {
        lut[i] = static_cast<uint8_t>(std::clamp(int(std::lround(gain * i + bias)), 0, 255));
      }
      uint8_t* vmptr = virt_gray640_matched.data;
      const int n_pix = kW * kH;
      for (int i = 0; i < n_pix; ++i) vmptr[i] = lut[vptr[i]];

      // 3) Seed KLT tracks from live 640x480 RaCo-C keypoints on solid non-laser splat regions.
      // Only run half-res (320x240) GFTT fallback when RaCo-C yields < 55 usable seeds.
      std::vector<cv::Point2f> pts_live;
      std::vector<Eigen::Vector3f> seed_covs;
      pts_live.reserve(220);
      seed_covs.reserve(220);
      for (int i = 0; i < frame.n_kp; ++i) {
        const float u640 = float(live_pinhole[i].x());
        const float v640 = float(live_pinhole[i].y());
        if (u640 < 12.0f || u640 > float(kW - 13) || v640 < 12.0f || v640 > float(kH - 13)) continue;
        if (lm_ptr) {
          const int xi = std::clamp(int(std::lround(u640)), 0, kW - 1);
          const int yi = std::clamp(int(std::lround(v640)), 0, kH - 1);
          if (lm_ptr[size_t(yi) * kW + xi] != 0) continue;
        }
        const float a = sampleBilinear(alpha640, kH, kW, u640 + 0.5f, v640 + 0.5f);
        const float d = sampleBilinear(depth640, kH, kW, u640 + 0.5f, v640 + 0.5f);
        if (a < 0.72f || d < 0.05f || d > 15.0f) continue;
        pts_live.emplace_back(u640, v640);
        seed_covs.emplace_back(
            frame.covs[size_t(i) * 3 + 0],
            frame.covs[size_t(i) * 3 + 1],
            frame.covs[size_t(i) * 3 + 2]);
      }
      if (pts_live.size() < 55) {
        cv::resize(live_gray640_undist, live_gray_half, cv::Size(kW / 2, kH / 2), 0.0, 0.0, cv::INTER_AREA);
        gftt_mask_half.setTo(0);
        const int hw = kW / 2, hh = kH / 2;
        for (int y = 6; y < hh - 6; ++y) {
          uint8_t* mrow = gftt_mask_half.ptr<uint8_t>(y);
          const size_t row = size_t(y * 2) * kW;
          for (int x = 6; x < hw - 6; ++x) {
            const size_t p = row + size_t(x * 2);
            if (alpha640[p] >= 0.78f && (!lm_ptr || lm_ptr[p] == 0)) {
              mrow[x] = 255;
            }
          }
        }
        std::vector<cv::Point2f> extra;
        cv::goodFeaturesToTrack(live_gray_half, extra, 90, 0.015, 7.0, gftt_mask_half, 3, false, 0.04);
        for (const auto& pt_h : extra) {
          const cv::Point2f pt(2.0f * pt_h.x + 0.5f, 2.0f * pt_h.y + 0.5f);
          bool dup = false;
          for (const auto& ex : pts_live) {
            const float dx = pt.x - ex.x, dy = pt.y - ex.y;
            if (dx * dx + dy * dy < 100.0f) { dup = true; break; }
          }
          if (!dup) {
            pts_live.push_back(pt);
            seed_covs.emplace_back(0.55f, 0.0f, 0.55f);
          }
        }
      }
      if (pts_live.size() < 20) {
        out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
        return PnpResult{};
      }

      // 4) Forward-Backward 3-level Pyramidal KLT at full 640x480 (Real UW <-> Virtual Splat Render)
      const cv::Size klt_win(13, 13);
      cv::buildOpticalFlowPyramid(live_gray640_undist, pyr_live, klt_win, 2, true);
      cv::buildOpticalFlowPyramid(virt_gray640_matched, pyr_virt, klt_win, 2, true);

      std::vector<cv::Point2f> pts_virt = pts_live;
      std::vector<cv::Point2f> pts_back = pts_live;
      std::vector<uchar> st_fwd, st_bwd;
      std::vector<float> err_fwd, err_bwd;
      const cv::TermCriteria term(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 12, 0.03);
      cv::calcOpticalFlowPyrLK(pyr_live, pyr_virt, pts_live, pts_virt, st_fwd, err_fwd,
                               klt_win, 2, term, cv::OPTFLOW_USE_INITIAL_FLOW);
      cv::calcOpticalFlowPyrLK(pyr_virt, pyr_live, pts_virt, pts_back, st_bwd, err_bwd,
                               klt_win, 2, term, cv::OPTFLOW_USE_INITIAL_FLOW);

      // 5) 5-gate verification (FB <= 0.75px, shift <= 36px, non-laser, 7x7 ZNCC >= 0.65,
      //    median-surface alpha >= 0.80 & 3x3 depth continuity <= 8%)
      std::vector<Eigen::Vector3d> p3d;
      std::vector<Eigen::Vector2d> p2d;
      std::vector<Eigen::Vector3f> cl, cs;
      p3d.reserve(pts_live.size());
      p2d.reserve(pts_live.size());
      cl.reserve(pts_live.size());
      cs.reserve(pts_live.size());

      const float fx640 = float(cam.fx);
      const float fy640 = float(cam.fy);
      const float cx640 = float(cam.cx);
      const float cy640 = float(cam.cy);
      const float inv_fx640 = 1.0f / std::max(1.0f, fx640);
      const float inv_fy640 = 1.0f / std::max(1.0f, fy640);
      for (size_t i = 0; i < pts_live.size(); ++i) {
        if (!st_fwd[i] || !st_bwd[i]) continue;
        const float fbx = pts_back[i].x - pts_live[i].x;
        const float fby = pts_back[i].y - pts_live[i].y;
        if (fbx * fbx + fby * fby > 0.75f * 0.75f) continue;

        const float vx = pts_virt[i].x;
        const float vy = pts_virt[i].y;
        if (vx < 10.0f || vx > float(kW - 11) || vy < 10.0f || vy > float(kH - 11)) continue;
        const float fx_flow = vx - pts_live[i].x;
        const float fy_flow = vy - pts_live[i].y;
        if (fx_flow * fx_flow + fy_flow * fy_flow > 36.0f * 36.0f) continue;

        const int xi = std::clamp(int(std::lround(vx)), 1, kW - 2);
        const int yi = std::clamp(int(std::lround(vy)), 1, kH - 2);
        if (lm_ptr && lm_ptr[size_t(yi) * kW + xi] != 0) continue;

        const float zncc = patchZncc7x7(live_gray640_undist, pts_live[i].x, pts_live[i].y,
                                        virt_gray640_matched, vx, vy, 14.0f);
        if (zncc < 0.65f) continue;

        const float a = sampleBilinear(alpha640, kH, kW, vx + 0.5f, vy + 0.5f);
        const float d = sampleBilinear(depth640, kH, kW, vx + 0.5f, vy + 0.5f);
        if (a < 0.80f || d < 0.05f || d > 12.0f || !std::isfinite(d)) continue;

        // 3x3 median-surface depth continuity check to reject silhouette & grazing jumps
        float dmin = 1e9f, dmax = -1e9f;
        for (int dy = -1; dy <= 1; ++dy) {
          const size_t r = size_t(yi + dy) * kW;
          for (int dx = -1; dx <= 1; ++dx) {
            const float dv = depth640[r + (xi + dx)];
            if (dv < dmin) dmin = dv;
            if (dv > dmax) dmax = dv;
          }
        }
        if ((dmax - dmin) / std::max(d, 1e-3f) > 0.08f) continue;

        // Backproject pts_virt directly in 640x480 ideal pinhole -> exact 3D Splat World point
        const float xc = (vx - cx640) * inv_fx640 * d;
        const float yc = (vy - cy640) * inv_fy640 * d;
        const float zc = d;
        const double wx = c2w_g[0] * xc + c2w_g[1] * yc + c2w_g[2] * zc + c2w_g[3];
        const double wy = c2w_g[4] * xc + c2w_g[5] * yc + c2w_g[6] * zc + c2w_g[7];
        const double wz = c2w_g[8] * xc + c2w_g[9] * yc + c2w_g[10] * zc + c2w_g[11];

        p3d.emplace_back(wx, wy, wz);
        p2d.emplace_back(double(pts_live[i].x), double(pts_live[i].y));
        cl.push_back(seed_covs[i]);
        cs.emplace_back(0.25f, 0.0f, 0.25f);
      }

      PnpResult res;
      if (p3d.size() >= 16) {
        res = solvePoseWithRacoCov(p3d, p2d, cl, cs, cam, /*max_ransac_iters=*/200, /*max_reproj_err=*/2.4);
      }
      out_klt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
      return res;
    };

    if (!cur_locked) {
      // =====================================================================
      // TIER 1: Cold-Start Global Relocalization
      //   1) Real-Photo Sparse-SfM 3D Anchor Keyframes (sub-mm BA, zero ReSplat blur!)
      //   2) Fallback: Rendered Splat Keyframes + Stage-2 Render-and-Match fine snap
      // =====================================================================
      const auto tm0 = std::chrono::steady_clock::now();
      PnpResult cold_use;
      uint8_t cold_source = 0;  // 0 = Splat LG, 2 = Real-Photo Sparse-SfM
      double ren_ms = 0.0;

      // Try Real-Photo Sparse-SfM anchors first when available
      if (!sfm_keyframes_.empty()) {
        double sfm_ms = 0.0;
        PnpResult sfm_cold = matchRealSfmAnchor(
            nullptr, nullptr, /*max_try_kfs=*/3, /*max_reproj_err=*/2.4, /*nonblocking=*/false, sfm_ms);
        if (sfm_cold.ok && sfm_cold.inliers >= 16 && sfm_cold.med_reproj_px < 2.2f) {
          cold_use = std::move(sfm_cold);
          cold_source = 2;
          // Populate live 640x480 preview & depth/alpha snapshot at the exact SfM pose
          float c2w_s[16] = {
              float(cold_use.R_WC(0, 0)), float(cold_use.R_WC(0, 1)), float(cold_use.R_WC(0, 2)), float(cold_use.p_CinW.x()),
              float(cold_use.R_WC(1, 0)), float(cold_use.R_WC(1, 1)), float(cold_use.R_WC(1, 2)), float(cold_use.p_CinW.y()),
              float(cold_use.R_WC(2, 0)), float(cold_use.R_WC(2, 1)), float(cold_use.R_WC(2, 2)), float(cold_use.p_CinW.z()),
              0.0f, 0.0f, 0.0f, 1.0f,
          };
          const auto tr0 = std::chrono::steady_clock::now();
          renderViewRes(scene_, c2w_s, K_640_vk, kW, kH, rgb640, depth640, alpha640);
          ren_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
          updateOverlaysFromLockedRender(rgb640, depth640, alpha640, kW, kH,
                                         cold_use.R_WC, cold_use.p_CinW, K_640_vk, /*build_rgba=*/true);
        }
      }

      if (!cold_use.ok && !keyframes_.empty()) {
        struct KfCand { size_t ki; float score_sum; std::vector<int> pairs_sub; };
        std::vector<KfCand> cands;
        cands.reserve(keyframes_.size());
        for (size_t ki = 0; ki < keyframes_.size(); ++ki) {
          if (stop_req_.load(std::memory_order_acquire)) break;
          const auto& kf = keyframes_[ki];
          const int nm = lgMatchScored(
              frame.kps.data(), frame.descs.data(), frame.n_kp,
              kf.kps.data(), kf.descs.data(), kf.n_kp,
              0.08f, pairs.data(), scores.data(), kMaxKp, /*nonblocking=*/false, stop_req_);
          if (nm < 12) continue;
          float sum_s = 0.0f;
          std::vector<int> vp;
          vp.reserve(size_t(nm) * 2);
          for (int m = 0; m < nm; ++m) {
            const int a = pairs[m * 2 + 0];
            const int b = pairs[m * 2 + 1];
            if (a >= 0 && a < frame.n_kp && b >= 0 && b < kf.n_kp && kf.valid[b]) {
              sum_s += scores[m];
              vp.push_back(a);
              vp.push_back(b);
            }
          }
          if (vp.size() >= 24) {
            cands.push_back({ki, sum_s, std::move(vp)});
          }
        }
        std::sort(cands.begin(), cands.end(), [](const KfCand& a, const KfCand& b) {
          return a.score_sum > b.score_sum;
        });

        PnpResult best_coarse;
        const size_t try_n = std::min<size_t>(2, cands.size());
        for (size_t ci = 0; ci < try_n; ++ci) {
          const auto& c = cands[ci];
          const auto& kf = keyframes_[c.ki];
          const size_t nm = c.pairs_sub.size() / 2;
          std::vector<Eigen::Vector3d> p3d;
          std::vector<Eigen::Vector2d> p2d;
          std::vector<Eigen::Vector3f> cl, cs;
          p3d.reserve(nm); p2d.reserve(nm); cl.reserve(nm); cs.reserve(nm);
          for (size_t m = 0; m < nm; ++m) {
            const int a = c.pairs_sub[m * 2 + 0];
            const int b = c.pairs_sub[m * 2 + 1];
            p3d.emplace_back(kf.pts3d[size_t(b) * 3 + 0], kf.pts3d[size_t(b) * 3 + 1], kf.pts3d[size_t(b) * 3 + 2]);
            p2d.push_back(live_pinhole[a]);
            cl.emplace_back(frame.covs[size_t(a) * 3 + 0], frame.covs[size_t(a) * 3 + 1], frame.covs[size_t(a) * 3 + 2]);
            cs.emplace_back(kf.covs[size_t(b) * 3 + 0], kf.covs[size_t(b) * 3 + 1], kf.covs[size_t(b) * 3 + 2]);
          }
          PnpResult r = solvePoseWithRacoCov(p3d, p2d, cl, cs, cam);
          if (r.ok && r.inliers > best_coarse.inliers) best_coarse = r;
        }

        if (best_coarse.ok && best_coarse.inliers >= 16) {
          double fine_match_ms = 0.0;
          PnpResult fine = renderAndMatch(best_coarse.R_WC, best_coarse.p_CinW, ren_ms, fine_match_ms, /*save_preview=*/true);
          const PnpResult& chosen = (fine.ok && fine.inliers >= 20 && fine.med_reproj_px < 2.8f) ? fine : best_coarse;
          if (chosen.inliers >= 20 && chosen.med_reproj_px < 2.8f) {
            cold_use = chosen;
            cold_source = 0;
          }
        }
      }

      if (cold_use.ok) {
        // Returning from a backside dropout (WITHOUT a VIO reboot):
        //  - Tiny drift (< 10 mm & < 1.0 deg): keep existing anchor so Ceres smoothly pulls it.
        //  - Real-world VIO drift up to 500 mm / 35 deg (with gravity consistent < 6 deg):
        //    keep T_sv_base FROZEN, update 4-DoF cross-world drift (cw_yaw, cw_t) for zero-residual
        //    Ceres re-lock, and fire a Cross-World Loop Closure edge into PoseGraph4DoF so the
        //    entire drifted backside segment warps smoothly onto the virtual world with zero seam!
        //  - First lock / VIO reboot / gross tilt: set fresh base alignment T_sv_base.
        Eigen::Matrix3d R_sv_new = cold_use.R_WC * frame.R_WC_raw.transpose();
        Eigen::Vector3d t_sv_new = cold_use.p_CinW - R_sv_new * frame.p_CinW_raw;
        bool kept_anchor = false;
        bool cw_closed = false;
        double cw_yaw_new = 0.0;
        Eigen::Vector3d cw_t_new = Eigen::Vector3d::Zero();
        double cw_grav_deg = 0.0;
        double relock_d_mm = 0.0;
        double relock_d_deg = 0.0;
        uint32_t new_anchor_epoch = cur_anchor_epoch;
        if (had_prior_alignment && !vio_rebooted) {
          const Eigen::Matrix3d R_pred_old = R_sv_cur * frame.R_WC_raw;
          const Eigen::Vector3d t_pred_old = R_sv_cur * frame.p_CinW_raw + t_sv_cur;
          relock_d_mm = (cold_use.p_CinW - t_pred_old).norm() * 1000.0;
          relock_d_deg = rotAngleDeg(cold_use.R_WC, R_pred_old);
          if (relock_d_mm < 10.0 && relock_d_deg < 1.0) {
            R_sv_new = R_sv_cur;
            t_sv_new = t_sv_cur;
            kept_anchor = true;
          } else if (relock_d_mm < 500.0 && relock_d_deg < 35.0 &&
                     tryCrossWorld4DoF(cold_use, cw_yaw_new, cw_t_new, R_sv_new, t_sv_new, cw_grav_deg)) {
            cw_closed = true;
          }
        }
        {
          std::lock_guard<std::mutex> lk(align_mtx_);
          if (!kept_anchor && !cw_closed) {
            R_sv_base_ = R_sv_new;
            t_sv_base_ = t_sv_new;
            cw_yaw_ = 0.0;
            cw_t_ = Eigen::Vector3d::Zero();
          } else if (cw_closed) {
            cw_yaw_ = cw_yaw_new;
            cw_t_ = cw_t_new;
          }
          R_sv_ = R_sv_new;
          t_sv_ = t_sv_new;
          has_alignment_ = true;
          locked_epoch_ = frame.epoch;
          if (!kept_anchor) new_anchor_epoch = ++anchor_epoch_;
        }
        if (!kept_anchor) clearTightObs();
        if (had_prior_alignment && !vio_rebooted && !kept_anchor && !cw_closed) {
          emitBaseReanchor();
        }
        if (cw_closed) {
          CrossWorldLoopEvent ev;
          ev.ts = frame.ts;
          ev.R_WC_raw = frame.R_WC_raw;
          ev.p_CinW_raw = frame.p_CinW_raw;
          ev.cw_yaw = cw_yaw_new;
          ev.cw_t = cw_t_new;
          ev.shift_mm = relock_d_mm;
          ev.yaw_deg = relock_d_deg;
          ev.grav_err_deg = cw_grav_deg;
          ev.inliers = cold_use.inliers;
          ev.reproj_px = cold_use.med_reproj_px;
          ev.source_kind = cold_source;
          emitCrossWorldLoop(ev);
        }
        const bool tight_sent = emitTightObs(
            frame.ts, new_anchor_epoch, cold_source, cold_use, R_sv_new, t_sv_new);
        consecutive_misses = 0;
        klt_misses = 0;
        has_jump_cand = false;
        have_klt_tick = false;
        lock_hz_ema = 0.0f;
        last_sfm_anchor_tp = std::chrono::steady_clock::now();
        state_.store(static_cast<int>(LockState::LOCKED), std::memory_order_release);
        const double tot_match_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - tm0).count() - ren_ms;
        {
          std::lock_guard<std::mutex> lk(status_mtx_);
          status_.inliers = cold_use.inliers;
          status_.reproj_px = cold_use.med_reproj_px;
          status_.delta_mm = 0.0f;
          status_.delta_deg = 0.0f;
          status_.render_ms = float(ren_ms);
          status_.match_ms = float(std::max(0.0, tot_match_ms));
          status_.lock_hz = 0.0f;
          status_.klt_mode = tight_sent ? (cold_source == 2 ? 4 : 3) : 0;
          status_.lock_count++;
        }
        SLLOG("COLD LOCK ACQUIRED (%s%s): inliers=%d reproj=%.2fpx ren=%.1fms tight=%d(n=%zu,ep=%u)",
              cold_source == 2 ? "SFM" : "SPLAT",
              cw_closed ? ",cw-loop" : (kept_anchor ? ",same-anchor" : ""),
              cold_use.inliers, cold_use.med_reproj_px, ren_ms, tight_sent ? 1 : 0,
              cold_use.inlier_corrs.size(), new_anchor_epoch);
      }
    } else {
      // =====================================================================
      // TIER 2 (15-20 Hz Full 640x480 Virtual Eye on BIG_POOL + Non-blocking SfM):
      //   - Every frame: 640x480 5-pass GPU Virtual Render (50% Median Depth, cached readback)
      //     + Live Laser-Stripe Mask + 3-level FB KLT + 7x7 ZNCC + Full 640x480 Ghost/ARDiff!
      //   - Every ~1.5 s (~0.67 Hz) or on KLT miss: Non-blocking Real-Photo Sparse-SfM Anchor
      //     Snap (sub-mm bundle-adjusted 3D points, floor_px = 0.85 px, ZERO mutex stalls!).
      //   - Automatic 640x480 LightGlue Render-and-Match fallback after 4 KLT misses.
      // =====================================================================
      const Eigen::Matrix3d R_pred = R_sv_cur * frame.R_WC_raw;
      const Eigen::Vector3d t_pred = R_sv_cur * frame.p_CinW_raw + t_sv_cur;
      double ren_ms = 0.0, match_ms = 0.0;
      PnpResult meas;
      uint8_t source_kind = 0;  // 0 = Splat LG, 1 = 640x480 KLT, 2 = Real-Photo SfM

      if (!frame.gray640.empty()) {
        meas = trackVirtualEyeKlt(R_pred, t_pred, ren_ms, match_ms);
        source_kind = 1;
      }

      auto checkStrong = [&](const PnpResult& m, uint8_t kind) -> bool {
        if (!m.ok) return false;
        if (kind == 2) {
          // Real-photo Sparse-SfM anchor: sub-mm BA 3D points, tighter reproj gate!
          return (m.inliers >= 16 && m.med_reproj_px < 1.9f) ||
                 (m.inliers >= 12 && m.med_reproj_px < 1.35f);
        }
        if (kind == 1) {
          return (m.inliers >= 24 && m.med_reproj_px < 1.9f) ||
                 (m.inliers >= 16 && m.med_reproj_px < 1.30f);
        }
        return (m.inliers >= 32 && m.med_reproj_px < 2.2f) ||
               (m.inliers >= 22 && m.med_reproj_px < 1.6f);
      };

      bool strong_pnp = checkStrong(meas, source_kind);
      const bool periodic_relock_on = periodic_relock_enabled_.load(std::memory_order_acquire);

      // Periodic (~0.67 Hz, every 1.5 s) or KLT-miss Real-Photo Sparse-SfM Anchor Snap (zero ReSplat blur!)
      // Non-blocking try_lock on Hexagon HTP W8A16 LighterGlue (~10 ms!) so SplatLock NEVER stalls!
      if (periodic_relock_on && !sfm_keyframes_.empty() && lgAnyReady()) {
        const auto sfm_now = std::chrono::steady_clock::now();
        const double since_sfm = std::chrono::duration<double, std::milli>(sfm_now - last_sfm_anchor_tp).count();
        const bool want_periodic_sfm = (since_sfm >= 1500.0);
        const bool want_rescue_sfm = (!strong_pnp && klt_misses >= 2 && since_sfm >= 400.0);
        if (want_periodic_sfm || want_rescue_sfm) {
          double sfm_ms = 0.0;
          bool sfm_busy = false;
          PnpResult sfm_meas = matchRealSfmAnchor(
              &R_pred, &t_pred, want_rescue_sfm ? 2 : 1, /*max_reproj_err=*/2.2,
              /*nonblocking=*/true, sfm_ms, &sfm_busy);
          if (!sfm_busy) {
            last_sfm_anchor_tp = std::chrono::steady_clock::now();
          }
          if (checkStrong(sfm_meas, 2)) {
            const double sd_mm = (sfm_meas.p_CinW - t_pred).norm() * 1000.0;
            const double sd_deg = rotAngleDeg(sfm_meas.R_WC, R_pred);
            if (sd_mm < 85.0 && sd_deg < 12.0) {
              meas = std::move(sfm_meas);
              match_ms += sfm_ms;
              source_kind = 2;
              strong_pnp = true;
              klt_misses = 0;
            }
          }
        }
      }

      if (source_kind == 1 && !strong_pnp) {
        klt_misses++;
        if (klt_misses == 5 || (klt_misses > 5 && klt_misses % 20 == 0)) {
          SLLOG("LOCK-KLT640 miss #%d (coasting on VIO): inl=%d reproj=%.2fpx ren=%.1fms m=%.1fms hz=%.1f",
                klt_misses, meas.inliers, meas.med_reproj_px, ren_ms, match_ms, lock_hz_ema);
        }
        // After 4 consecutive KLT misses (~200 ms), run one 640x480 LightGlue Render-and-Match to recover!
        const double since_lg = std::chrono::duration<double, std::milli>(now_tp - last_lg_fallback_tp).count();
        if (periodic_relock_on && klt_misses >= 4 && since_lg >= 500.0 && lgAnyReady()) {
          double lg_ren = 0.0, lg_match = 0.0;
          bool lg_busy = false;
          PnpResult lg_meas = renderAndMatch(R_pred, t_pred, lg_ren, lg_match, /*save_preview=*/true, /*nonblocking=*/true, &lg_busy);
          if (!lg_busy) {
            last_lg_fallback_tp = std::chrono::steady_clock::now();
          }
          if (checkStrong(lg_meas, 0)) {
            meas = std::move(lg_meas);
            ren_ms = lg_ren;
            match_ms = lg_match;
            source_kind = 0;
            strong_pnp = true;
            klt_misses = 0;
          }
        }
      } else if (source_kind == 0 && !strong_pnp) {
        // Fallback when caller didn't supply gray640
        const double since_lg = std::chrono::duration<double, std::milli>(now_tp - last_lg_fallback_tp).count();
        if (since_lg >= 300.0 && lgAnyReady()) {
          bool lg_busy = false;
          meas = renderAndMatch(R_pred, t_pred, ren_ms, match_ms, /*save_preview=*/true, /*nonblocking=*/true, &lg_busy);
          if (!lg_busy) {
            last_lg_fallback_tp = std::chrono::steady_clock::now();
          }
          strong_pnp = checkStrong(meas, 0);
        }
      }

      // Update live tracking Hz EMA
      const auto tick_tp = std::chrono::steady_clock::now();
      if (have_klt_tick) {
        const double dt_ms = std::chrono::duration<double, std::milli>(tick_tp - last_klt_tick_tp).count();
        if (dt_ms > 5.0 && dt_ms < 2000.0) {
          const float inst_hz = float(1000.0 / dt_ms);
          lock_hz_ema = (lock_hz_ema <= 0.1f) ? inst_hz : (0.85f * lock_hz_ema + 0.15f * inst_hz);
        }
      }
      last_klt_tick_tp = tick_tp;
      have_klt_tick = true;

      bool accepted = false;
      bool consensus_recovered = false;
      bool consensus_reanchored = false;
      bool consensus_cw_loop = false;
      double delta_mm = 0.0, delta_deg = 0.0;
      const char* kind_tag = (source_kind == 2) ? "SFM" : ((source_kind == 1) ? "KLT640" : "LG");
      if (strong_pnp) {
        delta_mm = (meas.p_CinW - t_pred).norm() * 1000.0;
        delta_deg = rotAngleDeg(meas.R_WC, R_pred);
        const double max_mm = 22.0;
        const double max_deg = 2.5;
        Eigen::Matrix3d R_sv_emit = R_sv_cur;
        Eigen::Vector3d t_sv_emit = t_sv_cur;
        uint32_t emit_epoch = cur_anchor_epoch;

        const bool medium_consensus_cand =
            ((meas.inliers >= 32 && meas.med_reproj_px < 1.30f) ||
             (meas.inliers >= 18 && meas.med_reproj_px < 1.00f)) &&
            delta_mm < 85.0 && delta_deg < 12.0;
        // Large real-world VIO drift recovery (up to 350 mm / 25 deg) gated by high-inlier 2-frame consensus
        const bool large_consensus_cand =
            ((meas.inliers >= 28 && meas.med_reproj_px < 1.30f) ||
             (source_kind != 1 && meas.inliers >= 20 && meas.med_reproj_px < 1.20f)) &&
            delta_mm < 350.0 && delta_deg < 25.0;
        const bool strong_consensus_cand = medium_consensus_cand || large_consensus_cand;

        if (delta_mm < max_mm && delta_deg < max_deg) {
          accepted = true;
          has_jump_cand = false;
        } else if (strong_consensus_cand) {
          // Strong sub-pixel measurement outside the single-frame gate: check 2-frame consensus!
          const Eigen::Matrix3d R_sv_meas = meas.R_WC * frame.R_WC_raw.transpose();
          const Eigen::Vector3d t_sv_meas = meas.p_CinW - R_sv_meas * frame.p_CinW_raw;
          bool agreed = false;
          if (has_jump_cand) {
            const double dt_cand_ms = std::chrono::duration<double, std::milli>(tick_tp - jump_cand_tp).count();
            if (dt_cand_ms < 1500.0) {
              const Eigen::Matrix3d R_pred_cand = jump_cand_R_sv * frame.R_WC_raw;
              const Eigen::Vector3d t_pred_cand = jump_cand_R_sv * frame.p_CinW_raw + jump_cand_t_sv;
              const double agree_mm = (meas.p_CinW - t_pred_cand).norm() * 1000.0;
              const double agree_deg = rotAngleDeg(meas.R_WC, R_pred_cand);
              if (agree_mm < 12.0 && agree_deg < 1.5) {
                agreed = true;
              }
            }
          }
          if (agreed) {
            accepted = true;
            consensus_recovered = true;
            has_jump_cand = false;
            // Below 35 mm & 5.5 deg, residual is safely under Ceres's 50 px median gate -> keep frozen
            // anchor so Ceres smoothly pulls W_vio back onto the splat with zero discontinuity!
            // At >= 35 mm or >= 5.5 deg (large real-world drift), keep T_sv_base FROZEN and close a
            // 4-DoF Cross-World Loop Closure into PoseGraph4DoF so BOTH future frames snap immediately
            // AND the drifted real-world segment behind us is smoothly warped onto the splat with zero seam!
            if (delta_mm >= 35.0 || delta_deg >= 5.5) {
              consensus_reanchored = true;
              double cw_yaw_new = 0.0;
              Eigen::Vector3d cw_t_new = Eigen::Vector3d::Zero();
              double cw_grav_deg = 0.0;
              if (tryCrossWorld4DoF(meas, cw_yaw_new, cw_t_new, R_sv_emit, t_sv_emit, cw_grav_deg)) {
                consensus_cw_loop = true;
                {
                  std::lock_guard<std::mutex> lk(align_mtx_);
                  cw_yaw_ = cw_yaw_new;
                  cw_t_ = cw_t_new;
                  R_sv_ = R_sv_emit;
                  t_sv_ = t_sv_emit;
                  has_alignment_ = true;
                  locked_epoch_ = frame.epoch;
                  emit_epoch = ++anchor_epoch_;
                }
                clearTightObs();
                CrossWorldLoopEvent ev;
                ev.ts = frame.ts;
                ev.R_WC_raw = frame.R_WC_raw;
                ev.p_CinW_raw = frame.p_CinW_raw;
                ev.cw_yaw = cw_yaw_new;
                ev.cw_t = cw_t_new;
                ev.shift_mm = delta_mm;
                ev.yaw_deg = delta_deg;
                ev.grav_err_deg = cw_grav_deg;
                ev.inliers = meas.inliers;
                ev.reproj_px = meas.med_reproj_px;
                ev.source_kind = source_kind;
                emitCrossWorldLoop(ev);
              } else {
                R_sv_emit = R_sv_meas;
                t_sv_emit = t_sv_meas;
                {
                  std::lock_guard<std::mutex> lk(align_mtx_);
                  R_sv_base_ = R_sv_emit;
                  t_sv_base_ = t_sv_emit;
                  cw_yaw_ = 0.0;
                  cw_t_ = Eigen::Vector3d::Zero();
                  R_sv_ = R_sv_emit;
                  t_sv_ = t_sv_emit;
                  has_alignment_ = true;
                  locked_epoch_ = frame.epoch;
                  emit_epoch = ++anchor_epoch_;
                }
                clearTightObs();
                emitBaseReanchor();
              }
            }
          } else {
            has_jump_cand = true;
            jump_cand_R_sv = R_sv_meas;
            jump_cand_t_sv = t_sv_meas;
            jump_cand_tp = tick_tp;
            SLLOG("LOCK-%s jump pending (1/2): inl=%d reproj=%.2fpx d=%.1fmm/%.2fdeg ren=%.1fms m=%.1fms hz=%.1f",
                  kind_tag, meas.inliers, meas.med_reproj_px, delta_mm, delta_deg, ren_ms, match_ms, lock_hz_ema);
          }
        } else {
          has_jump_cand = false;
          SLLOG("LOCK-%s jump rejected (holding VIO): inl=%d reproj=%.2fpx d=%.1fmm/%.2fdeg ren=%.1fms m=%.1fms hz=%.1f",
                kind_tag, meas.inliers, meas.med_reproj_px, delta_mm, delta_deg, ren_ms, match_ms, lock_hz_ema);
        }

        if (accepted) {
          // Tightly-coupled Ceres mode: keep T_sv_anchor FROZEN (zero competing EMA lag or
          // double-counting!) and inject PoseLib-verified 2D-3D landmarks directly into SuperVINS's
          // Ceres sliding window so IMU + stereo fuse them with zero smoothing delay.
          const bool tight_sent = emitTightObs(
              frame.ts, emit_epoch, source_kind, meas, R_sv_emit, t_sv_emit);
          if (!tight_sent) {
            const double w = consensus_recovered
                ? 0.50
                : ((source_kind == 1)
                    ? std::clamp(0.10 + 0.0012 * double(meas.inliers), 0.10, 0.28)
                    : std::clamp(0.15 + 0.0020 * double(meas.inliers), 0.15, 0.42));
            double cw_yaw_m = 0.0, cw_grav_m = 0.0;
            Eigen::Vector3d cw_t_m = Eigen::Vector3d::Zero();
            Eigen::Matrix3d R_sv_m4 = Eigen::Matrix3d::Identity();
            Eigen::Vector3d t_sv_m4 = Eigen::Vector3d::Zero();
            if (tryCrossWorld4DoF(meas, cw_yaw_m, cw_t_m, R_sv_m4, t_sv_m4, cw_grav_m)) {
              // Maintain strict T_sv_active = T_sv_base * D_cw invariant via 4-DoF EMA on (cw_yaw_, cw_t_).
              std::lock_guard<std::mutex> lk(align_mtx_);
              const double dyaw = wrapAnglePi(cw_yaw_m - cw_yaw_);
              cw_yaw_ = wrapAnglePi(cw_yaw_ + w * dyaw);
              cw_t_ = (1.0 - w) * cw_t_ + w * cw_t_m;
              R_sv_ = R_sv_base_ * rotZ4DoF(cw_yaw_);
              t_sv_ = R_sv_base_ * cw_t_ + t_sv_base_;
              has_alignment_ = true;
              locked_epoch_ = frame.epoch;
            } else {
              const Eigen::Matrix3d R_sv_meas = meas.R_WC * frame.R_WC_raw.transpose();
              const Eigen::Vector3d t_sv_meas = meas.p_CinW - R_sv_meas * frame.p_CinW_raw;
              const Eigen::Vector3d rv = logSO3(R_sv_emit.transpose() * R_sv_meas);
              const Eigen::Matrix3d R_next = R_sv_emit * expSO3(w * rv);
              const Eigen::Vector3d t_next = (1.0 - w) * t_sv_emit + w * t_sv_meas;
              {
                std::lock_guard<std::mutex> lk(align_mtx_);
                R_sv_base_ = R_next;
                t_sv_base_ = t_next;
                cw_yaw_ = 0.0;
                cw_t_ = Eigen::Vector3d::Zero();
                R_sv_ = R_next;
                t_sv_ = t_next;
                has_alignment_ = true;
                locked_epoch_ = frame.epoch;
              }
              emitBaseReanchor();
            }
          }
          consecutive_misses = 0;
          if (source_kind >= 1) klt_misses = 0;
          int lc = 0;
          float hp = 0.0f, ap = 0.0f;
          {
            std::lock_guard<std::mutex> lk(status_mtx_);
            status_.inliers = meas.inliers;
            status_.reproj_px = meas.med_reproj_px;
            status_.delta_mm = float(delta_mm);
            status_.delta_deg = float(delta_deg);
            status_.render_ms = float(ren_ms);
            status_.match_ms = float(match_ms);
            status_.lock_hz = lock_hz_ema;
            status_.klt_mode = tight_sent
                ? ((source_kind == 2) ? 4 : ((source_kind == 1) ? 2 : 3))
                : ((source_kind == 1) ? 1 : 0);
            status_.lock_count++;
            lc = status_.lock_count;
            hp = status_.ar_hole_pct;
            ap = status_.ar_amber_pct;
          }
          if (consensus_recovered) {
            SLLOG("LOCK-%s 2-frame consensus RECOVERED (%s): inl=%d(%zu->C) reproj=%.2fpx d=%.1fmm/%.2fdeg ren=%.1fms m=%.1fms hz=%.1f ep=%u",
                  kind_tag,
                  consensus_cw_loop ? "cw-loop" : (consensus_reanchored ? "re-anchored-6dof" : "ceres-pull"),
                  meas.inliers, meas.inlier_corrs.size(), meas.med_reproj_px,
                  delta_mm, delta_deg, ren_ms, match_ms, lock_hz_ema, emit_epoch);
          } else if (source_kind == 0 || lc % 20 == 0 || (source_kind == 2 && lc % 10 == 0)) {
            const char* backend_tag = (vk_ && vk_->hasScene())
                ? (tight_sent ? "VK-CERES" : "VK-GPU")
                : (tight_sent ? "CPU-CERES" : "CPU");
            SLLOG("LOCK-%s #%d: inl=%d(%zu->C) reproj=%.2fpx d=%.1fmm/%.2fdeg ren=%.1fms m=%.1fms hz=%.1f H=%.1f%% A=%.1f%% [%s]",
                  kind_tag, lc, meas.inliers, meas.inlier_corrs.size(),
                  meas.med_reproj_px, delta_mm, delta_deg, ren_ms, match_ms,
                  lock_hz_ema, hp, ap, backend_tag);
          }
        }
      }
      if (!accepted) {
        consecutive_misses++;
        {
          std::lock_guard<std::mutex> lk(status_mtx_);
          status_.render_ms = float(ren_ms);
          status_.match_ms = float(match_ms);
          status_.lock_hz = lock_hz_ema;
          status_.lock_count++;
        }
        // At 15-20 Hz, 50 misses = ~2.5-3.3 s of coasting on IMU+stereo over unseen Cyan holes before relocalizing
        if (consecutive_misses >= 50) {
          SLLOG("SplatLock %d consecutive misses -> RELOCALIZING (holding last transform)", consecutive_misses);
          has_jump_cand = false;
          clearTightObs();
          state_.store(static_cast<int>(LockState::RELOCALIZING), std::memory_order_release);
        }
      }
    }
  }
}

}  // namespace splatlock
