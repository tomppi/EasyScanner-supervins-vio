#include "resplat_engine.h"
#include "resplat_vulkan.h"

#include <QnnTFLiteDelegate.h>
#include <tensorflow/lite/c/c_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <sys/stat.h>
#include <thread>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define RESPLAT_NEON 1
#else
#define RESPLAT_NEON 0
#endif

namespace resplat {
namespace {

using Clock = std::chrono::steady_clock;

inline double elapsedMs(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

long readVmHwmKb() {
  std::ifstream in("/proc/self/status");
  std::string line;
  while (std::getline(in, line)) {
    if (line.rfind("VmHWM:", 0) == 0) {
      long kb = 0;
      std::sscanf(line.c_str() + 6, "%ld", &kb);
      return kb;
    }
  }
  return 0;
}

template <typename Fn>
void parallelFor(int n, int num_threads, Fn&& fn) {
  if (n <= 0) return;
  const int t = std::max(1, std::min(num_threads, n));
  if (t == 1) {
    fn(0, n);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(t - 1);
  const int chunk = (n + t - 1) / t;
  for (int ti = 1; ti < t; ++ti) {
    const int s = ti * chunk;
    const int e = std::min(n, s + chunk);
    if (s >= e) break;
    workers.emplace_back([&, s, e]() { fn(s, e); });
  }
  fn(0, std::min(n, chunk));
  for (auto& w : workers) w.join();
}

void logMsg(const Config& cfg, const std::string& s) {
#if defined(__ANDROID__)
  __android_log_print(ANDROID_LOG_INFO, "ReSplat", "%s", s.c_str());
#endif
  if (cfg.log_cb) {
    cfg.log_cb(s);
  } else {
    std::fprintf(stderr, "%s\n", s.c_str());
    std::fflush(stderr);
  }
}

bool reportProgress(const Config& cfg, const std::string& stage, float frac) {
  if (!cfg.progress_cb) return true;
  return cfg.progress_cb(stage, frac);
}

void ensureDir(const std::string& dir) {
  if (dir.empty()) return;
  mkdir(dir.c_str(), 0755);
}

// ---------------------------------------------------------------------------
// QNN HTP V73 FP16 + CPU Fallback TFLite wrapper (matches diffmvs.cpp pattern)
// ---------------------------------------------------------------------------
struct TflSubModel {
  std::string name;
  std::vector<uint8_t> bytes;
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;
  std::string backend = "none";
  double load_ms = 0.0;
  double invoke_ms = 0.0;
  int invokes = 0;
  int sleep_ms = 0;

  ~TflSubModel() { release(); }

  void release() {
    if (interp) { TfLiteInterpreterDelete(interp); interp = nullptr; }
    if (qnn) { TfLiteQnnDelegateDelete(qnn); qnn = nullptr; }
    if (model) { TfLiteModelDelete(model); model = nullptr; }
    bytes.clear();
    bytes.shrink_to_fit();
  }

  bool loadFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    const std::streamsize sz = in.tellg();
    if (sz < 256 || sz > 128LL * 1024 * 1024) return false;
    in.seekg(0, std::ios::beg);
    bytes.resize(size_t(sz));
    if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) return false;
    model = TfLiteModelCreate(bytes.data(), bytes.size());
    return model != nullptr;
  }

  bool initCpu(int threads) {
    if (interp) { TfLiteInterpreterDelete(interp); interp = nullptr; }
    if (qnn) { TfLiteQnnDelegateDelete(qnn); qnn = nullptr; }
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, threads);
    interp = TfLiteInterpreterCreate(model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (!interp || TfLiteInterpreterAllocateTensors(interp) != kTfLiteOk) {
      if (interp) { TfLiteInterpreterDelete(interp); interp = nullptr; }
      return false;
    }
    backend = "CPU";
    return true;
  }

  bool tryQnnHtp(const std::string& skelDir, const std::string& cacheDir,
                 const std::string& token, bool signedPd, int cpuThreads) {
    if (skelDir.empty()) return false;
    const std::string libPath = skelDir + "/libQnnHtp.so";
    struct stat st {};
    if (stat(libPath.c_str(), &st) != 0) return false;

    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kHtpBackend;
    qopt.library_path = libPath.c_str();
    qopt.skel_library_dir = skelDir.c_str();
    if (!cacheDir.empty()) {
      qopt.cache_dir = cacheDir.c_str();
    }
    const std::string tok = signedPd ? (token + "_s") : token;
    qopt.model_token = tok.c_str();
    qopt.htp_options.performance_mode = kHtpBurst;
    qopt.htp_options.precision = kHtpFp16;
    qopt.htp_options.pd_session = signedPd ? kHtpSignedPd : kHtpUnsignedPd;
    qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
    qopt.htp_options.useConvHmx = true;
    qopt.htp_options.useFoldRelu = true;
    // NOTE: Never set enableDlbc on HTP V73 (causes Failed to set option 5 fallback).
    qopt.log_level = kLogLevelWarn;

    TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
    if (!del) return false;
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, cpuThreads);
    TfLiteInterpreterOptionsAddDelegate(opts, del);
    TfLiteInterpreter* it = TfLiteInterpreterCreate(model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (it && TfLiteInterpreterAllocateTensors(it) == kTfLiteOk) {
      qnn = del;
      interp = it;
      backend = signedPd ? "QNN-HTP-S" : "QNN-HTP";
      return true;
    }
    if (it) TfLiteInterpreterDelete(it);
    TfLiteQnnDelegateDelete(del);
    return false;
  }

  bool sanityCheckFinite() {
    const int ni = TfLiteInterpreterGetInputTensorCount(interp);
    for (int i = 0; i < ni; ++i) {
      auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(interp, i));
      const size_t n = TfLiteTensorByteSize(t) / sizeof(float);
      std::vector<float> z(n);
      for (size_t k = 0; k < n; ++k) z[k] = 0.15f + 0.05f * float(k & 7u);
      if (TfLiteTensorCopyFromBuffer(t, z.data(), n * sizeof(float)) != kTfLiteOk) return false;
    }
    if (TfLiteInterpreterInvoke(interp) != kTfLiteOk) return false;
    const int no = TfLiteInterpreterGetOutputTensorCount(interp);
    for (int i = 0; i < no; ++i) {
      const auto* t = TfLiteInterpreterGetOutputTensor(interp, i);
      const size_t n = TfLiteTensorByteSize(t) / sizeof(float);
      std::vector<float> out(n);
      if (TfLiteTensorCopyToBuffer(t, out.data(), n * sizeof(float)) != kTfLiteOk) return false;
      const size_t step = std::max<size_t>(1, n / 256);
      for (size_t k = 0; k < n; k += step) {
        if (!std::isfinite(out[k]) || std::abs(out[k]) > 1e5f) return false;
      }
    }
    return true;
  }

  bool open(const Config& cfg, const std::string& file_stem) {
    name = file_stem;
    sleep_ms = std::max(0, cfg.inter_invoke_sleep_ms);
    const auto t0 = Clock::now();
    const std::string path = cfg.model_dir + "/" + file_stem + ".tflite";
    if (!loadFile(path)) {
      logMsg(cfg, "[ERR] Failed to load TFLite file: " + path);
      return false;
    }
    bool ok = false;
    if (cfg.use_qnn_htp) {
      if (tryQnnHtp(cfg.qnn_skel_dir, cfg.qnn_cache_dir, file_stem + "_v2", false, cfg.num_threads) ||
          tryQnnHtp(cfg.qnn_skel_dir, cfg.qnn_cache_dir, file_stem + "_v2", true, cfg.num_threads)) {
        if (sanityCheckFinite()) {
          ok = true;
        } else {
          logMsg(cfg, "[WARN] " + file_stem + " HTP sanityCheckFinite failed -> CPU fallback");
        }
      }
    }
    if (!ok) {
      ok = initCpu(cfg.num_threads);
    }
    load_ms = elapsedMs(t0);
    if (ok) {
      char buf[160];
      std::snprintf(buf, sizeof(buf), "[Model] %-20s backend=%-9s load=%.0f ms",
                    file_stem.c_str(), backend.c_str(), load_ms);
      logMsg(cfg, buf);
    }
    return ok;
  }

  bool invoke(const std::vector<std::pair<const float*, size_t>>& ins,
              const std::vector<std::pair<float*, size_t>>& outs) {
    if (int(ins.size()) != TfLiteInterpreterGetInputTensorCount(interp) ||
        int(outs.size()) != TfLiteInterpreterGetOutputTensorCount(interp)) {
      std::fprintf(stderr, "[ERR] %s IO count mismatch (in=%zu/%d, out=%zu/%d)\n",
                   name.c_str(), ins.size(), TfLiteInterpreterGetInputTensorCount(interp),
                   outs.size(), TfLiteInterpreterGetOutputTensorCount(interp));
      return false;
    }
    for (size_t i = 0; i < ins.size(); ++i) {
      auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(interp, int(i)));
      const size_t want = ins[i].second * sizeof(float);
      if (TfLiteTensorByteSize(t) != want) {
        std::fprintf(stderr, "[ERR] %s in[%zu] byte mismatch: tensor=%zu want=%zu\n",
                     name.c_str(), i, TfLiteTensorByteSize(t), want);
        return false;
      }
      if (TfLiteTensorCopyFromBuffer(t, ins[i].first, want) != kTfLiteOk) return false;
    }
    const auto t0 = Clock::now();
    const TfLiteStatus st = TfLiteInterpreterInvoke(interp);
    if (st != kTfLiteOk) {
#if defined(__ANDROID__)
      __android_log_print(ANDROID_LOG_ERROR, "ReSplat", "[ERR] %s (%s) Invoke failed rc=%d",
                          name.c_str(), backend.c_str(), int(st));
#else
      std::fprintf(stderr, "[ERR] %s (%s) Invoke failed rc=%d\n", name.c_str(), backend.c_str(), int(st));
#endif
      return false;
    }
    invoke_ms += elapsedMs(t0);
    invokes += 1;
    if (sleep_ms > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(sleep_ms));
    }
    for (size_t i = 0; i < outs.size(); ++i) {
      const auto* t = TfLiteInterpreterGetOutputTensor(interp, int(i));
      const size_t want = outs[i].second * sizeof(float);
      if (TfLiteTensorByteSize(t) != want) {
        std::fprintf(stderr, "[ERR] %s out[%zu] byte mismatch: tensor=%zu want=%zu\n",
                     name.c_str(), i, TfLiteTensorByteSize(t), want);
        return false;
      }
      if (TfLiteTensorCopyToBuffer(t, outs[i].first, want) != kTfLiteOk) return false;
    }
    return true;
  }

  ModelTiming timing() const {
    return ModelTiming{name, backend, load_ms, invoke_ms, invokes};
  }
};

// ---------------------------------------------------------------------------
// Small matrix & geometry helpers
// ---------------------------------------------------------------------------
void invert3x3(const float m[9], float inv[9]) {
  const double a00 = m[0], a01 = m[1], a02 = m[2];
  const double a10 = m[3], a11 = m[4], a12 = m[5];
  const double a20 = m[6], a21 = m[7], a22 = m[8];
  const double c00 = a11 * a22 - a12 * a21;
  const double c01 = -(a10 * a22 - a12 * a20);
  const double c02 = a10 * a21 - a11 * a20;
  const double c10 = -(a01 * a22 - a02 * a21);
  const double c11 = a00 * a22 - a02 * a20;
  const double c12 = -(a00 * a21 - a01 * a20);
  const double c20 = a01 * a12 - a02 * a11;
  const double c21 = -(a00 * a12 - a02 * a10);
  const double c22 = a00 * a11 - a01 * a10;
  const double det = a00 * c00 + a01 * c01 + a02 * c02;
  const double inv_det = (std::abs(det) > 1e-18) ? (1.0 / det) : 0.0;
  inv[0] = float(c00 * inv_det); inv[1] = float(c10 * inv_det); inv[2] = float(c20 * inv_det);
  inv[3] = float(c01 * inv_det); inv[4] = float(c11 * inv_det); inv[5] = float(c21 * inv_det);
  inv[6] = float(c02 * inv_det); inv[7] = float(c12 * inv_det); inv[8] = float(c22 * inv_det);
}

// Rigid SE(3) inverse for c2w -> w2c (works for exact orthogonal R; uses full 3x3 inv for safety)
void invertSE3(const float m[16], float inv[16]) {
  float R[9] = {m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]};
  float Rinv[9];
  invert3x3(R, Rinv);
  const float tx = m[3], ty = m[7], tz = m[11];
  inv[0] = Rinv[0]; inv[1] = Rinv[1]; inv[2] = Rinv[2];
  inv[3] = -(Rinv[0] * tx + Rinv[1] * ty + Rinv[2] * tz);
  inv[4] = Rinv[3]; inv[5] = Rinv[4]; inv[6] = Rinv[5];
  inv[7] = -(Rinv[3] * tx + Rinv[4] * ty + Rinv[5] * tz);
  inv[8] = Rinv[6]; inv[9] = Rinv[7]; inv[10] = Rinv[8];
  inv[11] = -(Rinv[6] * tx + Rinv[7] * ty + Rinv[8] * tz);
  inv[12] = 0.0f; inv[13] = 0.0f; inv[14] = 0.0f; inv[15] = 1.0f;
}

void mul4x4(const float a[16], const float b[16], float out[16]) {
  for (int r = 0; r < 4; ++r) {
    for (int c = 0; c < 4; ++c) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) s += a[r * 4 + k] * b[k * 4 + c];
      out[r * 4 + c] = s;
    }
  }
}

void resizeBilinearAlignCorners(
    const float* src, int in_h, int in_w, int C,
    float* dst, int out_h, int out_w) {
  const float sy = (out_h > 1) ? float(in_h - 1) / float(out_h - 1) : 0.0f;
  const float sx = (out_w > 1) ? float(in_w - 1) / float(out_w - 1) : 0.0f;
  for (int y = 0; y < out_h; ++y) {
    const float fy = y * sy;
    const int y0 = std::min(in_h - 1, int(std::floor(fy)));
    const int y1 = std::min(in_h - 1, y0 + 1);
    const float wy = fy - float(y0);
    const float wy0 = 1.0f - wy;
    for (int x = 0; x < out_w; ++x) {
      const float fx = x * sx;
      const int x0 = std::min(in_w - 1, int(std::floor(fx)));
      const int x1 = std::min(in_w - 1, x0 + 1);
      const float wx = fx - float(x0);
      const float w00 = wy0 * (1.0f - wx);
      const float w01 = wy0 * wx;
      const float w10 = wy * (1.0f - wx);
      const float w11 = wy * wx;
      const float* p00 = src + (size_t(y0) * in_w + x0) * C;
      const float* p01 = src + (size_t(y0) * in_w + x1) * C;
      const float* p10 = src + (size_t(y1) * in_w + x0) * C;
      const float* p11 = src + (size_t(y1) * in_w + x1) * C;
      float* d = dst + (size_t(y) * out_w + x) * C;
      for (int c = 0; c < C; ++c) {
        d[c] = p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
      }
    }
  }
}

std::vector<float> makeWinIds() {
  constexpr int ns = 2;
  constexpr int wh = kH8 / ns;  // 32
  constexpr int ww = kW8 / ns;  // 24
  float grid[kH8][kW8];
  const int hs[3][2] = {{0, kH8 - wh}, {kH8 - wh, kH8 - wh / 2}, {kH8 - wh / 2, kH8}};
  const int ws[3][2] = {{0, kW8 - ww}, {kW8 - ww, kW8 - ww / 2}, {kW8 - ww / 2, kW8}};
  int cnt = 0;
  for (int hi = 0; hi < 3; ++hi) {
    for (int wi = 0; wi < 3; ++wi) {
      for (int y = hs[hi][0]; y < hs[hi][1]; ++y) {
        for (int x = ws[wi][0]; x < ws[wi][1]; ++x) {
          grid[y][x] = float(cnt);
        }
      }
      ++cnt;
    }
  }
  std::vector<float> out(4 * wh * ww);
  for (int by = 0; by < ns; ++by) {
    for (int bx = 0; bx < ns; ++bx) {
      const int win = by * ns + bx;
      for (int y = 0; y < wh; ++y) {
        for (int x = 0; x < ww; ++x) {
          out[win * (wh * ww) + y * ww + x] = grid[by * wh + y][bx * ww + x];
        }
      }
    }
  }
  return out;
}

std::vector<float> makePosEmb2x2() {
  constexpr int th = kH8 / 2;  // 32
  constexpr int tw = kW8 / 2;  // 24
  constexpr int nf = 64;
  constexpr float kTwoPi = 6.2831853071795864769f;
  float dim_t[nf];
  for (int i = 0; i < nf; ++i) {
    dim_t[i] = std::pow(10000.0f, 2.0f * float(i / 2) / float(nf));
  }
  std::vector<float> tile(th * tw * 128);
  for (int y = 0; y < th; ++y) {
    const float ye = float(y + 1) / (float(th) + 1e-6f) * kTwoPi;
    for (int x = 0; x < tw; ++x) {
      const float xe = float(x + 1) / (float(tw) + 1e-6f) * kTwoPi;
      float* dst = tile.data() + (y * tw + x) * 128;
      for (int k = 0; k < nf; k += 2) {
        dst[k] = std::sin(ye / dim_t[k]);
        dst[k + 1] = std::cos(ye / dim_t[k + 1]);
        dst[nf + k] = std::sin(xe / dim_t[k]);
        dst[nf + k + 1] = std::cos(xe / dim_t[k + 1]);
      }
    }
  }
  std::vector<float> full(kH8 * kW8 * 128);
  for (int y = 0; y < kH8; ++y) {
    for (int x = 0; x < kW8; ++x) {
      std::memcpy(full.data() + (y * kW8 + x) * 128,
                  tile.data() + ((y % th) * tw + (x % tw)) * 128,
                  128 * sizeof(float));
    }
  }
  return full;
}

// ---------------------------------------------------------------------------
// Kernel 1: NEON plane-sweep homography cost volume (128 log-depth planes, top-2 nbrs)
// ---------------------------------------------------------------------------
void buildCostVolume(
    const std::vector<float>& mv_feats,  // [V, 64, 48, 128]
    const std::vector<InputView>& views,
    const std::vector<std::array<int, 2>>& nn2,
    const float log_depths[128],
    int num_threads,
    std::vector<float>& out_cv) {        // [V, 64, 48, 128]
  const int V = int(views.size());
  constexpr int HW = kH8 * kW8;
  constexpr int C = 128;
  constexpr int D = 128;
  const float inv_sqrt_c = 1.0f / std::sqrt(float(C));

  float depths[D];
  for (int d = 0; d < D; ++d) depths[d] = std::exp(log_depths[d]);

  out_cv.assign(size_t(V) * HW * D, 0.0f);

  std::vector<std::array<float, 16>> w2cs(V);
  for (int vi = 0; vi < V; ++vi) invertSE3(views[vi].c2w, w2cs[vi].data());

  parallelFor(V * kH8, num_threads, [&](int s, int e) {
    for (int task = s; task < e; ++task) {
      const int vi = task / kH8;
      const int y = task % kH8;

      float K8[9];
      std::memcpy(K8, views[vi].K_norm, 9 * sizeof(float));
      K8[0] *= (kImgW / 8.0f); K8[1] *= (kImgW / 8.0f); K8[2] *= (kImgW / 8.0f);
      K8[3] *= (kImgH / 8.0f); K8[4] *= (kImgH / 8.0f); K8[5] *= (kImgH / 8.0f);
      float K8_inv[9];
      invert3x3(K8, K8_inv);

      const float* ref_row = mv_feats.data() + (size_t(vi) * HW + y * kW8) * C;
      float* cv_row = out_cv.data() + (size_t(vi) * HW + y * kW8) * D;

      for (int ni_k = 0; ni_k < 2; ++ni_k) {
        const int ni = nn2[vi][ni_k];
        const float* tgt_f = mv_feats.data() + size_t(ni) * HW * C;
        float rel[16];
        mul4x4(w2cs[ni].data(), views[vi].c2w, rel);
        // Combined homography parts: M = K8 * R * K8_inv, kt = K8 * t
        float KR[9];
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            KR[r * 3 + c] = K8[r * 3 + 0] * rel[0 * 4 + c] +
                            K8[r * 3 + 1] * rel[1 * 4 + c] +
                            K8[r * 3 + 2] * rel[2 * 4 + c];
          }
        }
        float H_mat[9];
        for (int r = 0; r < 3; ++r) {
          for (int c = 0; c < 3; ++c) {
            H_mat[r * 3 + c] = KR[r * 3 + 0] * K8_inv[0 * 3 + c] +
                               KR[r * 3 + 1] * K8_inv[1 * 3 + c] +
                               KR[r * 3 + 2] * K8_inv[2 * 3 + c];
          }
        }
        const float kt0 = K8[0] * rel[3] + K8[1] * rel[7] + K8[2] * rel[11];
        const float kt1 = K8[3] * rel[3] + K8[4] * rel[7] + K8[5] * rel[11];
        const float kt2 = K8[6] * rel[3] + K8[7] * rel[7] + K8[8] * rel[11];

        for (int x = 0; x < kW8; ++x) {
          const float rx = H_mat[0] * x + H_mat[1] * y + H_mat[2];
          const float ry = H_mat[3] * x + H_mat[4] * y + H_mat[5];
          const float rz = H_mat[6] * x + H_mat[7] * y + H_mat[8];
          const float* rf = ref_row + x * C;
          float* dst_d = cv_row + x * D;

          for (int di = 0; di < D; ++di) {
            const float dep = depths[di];
            const float pz = std::max(1e-3f, rz * dep + kt2);
            const float inv_z = 1.0f / pz;
            const float u = (rx * dep + kt0) * inv_z;
            const float v = (ry * dep + kt1) * inv_z;

            const int x0 = int(std::floor(u));
            const int y0 = int(std::floor(v));
            const int x1 = x0 + 1;
            const int y1 = y0 + 1;
            if (x1 < 0 || x0 >= kW8 || y1 < 0 || y0 >= kH8) continue;

            const float wx = u - float(x0);
            const float wy = v - float(y0);
            const float w00 = (1.0f - wy) * (1.0f - wx);
            const float w01 = (1.0f - wy) * wx;
            const float w10 = wy * (1.0f - wx);
            const float w11 = wy * wx;

            const bool v00 = (y0 >= 0 && y0 < kH8 && x0 >= 0 && x0 < kW8);
            const bool v01 = (y0 >= 0 && y0 < kH8 && x1 >= 0 && x1 < kW8);
            const bool v10 = (y1 >= 0 && y1 < kH8 && x0 >= 0 && x0 < kW8);
            const bool v11 = (y1 >= 0 && y1 < kH8 && x1 >= 0 && x1 < kW8);

            const float* p00 = v00 ? (tgt_f + (y0 * kW8 + x0) * C) : nullptr;
            const float* p01 = v01 ? (tgt_f + (y0 * kW8 + x1) * C) : nullptr;
            const float* p10 = v10 ? (tgt_f + (y1 * kW8 + x0) * C) : nullptr;
            const float* p11 = v11 ? (tgt_f + (y1 * kW8 + x1) * C) : nullptr;

            float dot = 0.0f;
#if RESPLAT_NEON
            if (v00 && v01 && v10 && v11) {
              float32x4_t a0 = vdupq_n_f32(0.0f);
              float32x4_t a1 = vdupq_n_f32(0.0f);
              const float32x4_t vw00 = vdupq_n_f32(w00);
              const float32x4_t vw01 = vdupq_n_f32(w01);
              const float32x4_t vw10 = vdupq_n_f32(w10);
              const float32x4_t vw11 = vdupq_n_f32(w11);
              for (int c = 0; c < C; c += 8) {
                float32x4_t t0 = vmulq_f32(vld1q_f32(p00 + c), vw00);
                t0 = vfmaq_f32(t0, vld1q_f32(p01 + c), vw01);
                t0 = vfmaq_f32(t0, vld1q_f32(p10 + c), vw10);
                t0 = vfmaq_f32(t0, vld1q_f32(p11 + c), vw11);
                a0 = vfmaq_f32(a0, vld1q_f32(rf + c), t0);

                float32x4_t t1 = vmulq_f32(vld1q_f32(p00 + c + 4), vw00);
                t1 = vfmaq_f32(t1, vld1q_f32(p01 + c + 4), vw01);
                t1 = vfmaq_f32(t1, vld1q_f32(p10 + c + 4), vw10);
                t1 = vfmaq_f32(t1, vld1q_f32(p11 + c + 4), vw11);
                a1 = vfmaq_f32(a1, vld1q_f32(rf + c + 4), t1);
              }
              dot = vaddvq_f32(vaddq_f32(a0, a1));
            } else
#endif
            {
              for (int c = 0; c < C; ++c) {
                float val = 0.0f;
                if (v00) val += p00[c] * w00;
                if (v01) val += p01[c] * w01;
                if (v10) val += p10[c] * w10;
                if (v11) val += p11[c] * w11;
                dot += rf[c] * val;
              }
            }
            dst_d[di] += dot * (inv_sqrt_c * 0.5f);
          }
        }
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Kernel 2: Tiled NEON FlashAttention SDPA (zero [L, L] matrix, 4x4 register blocked)
// ---------------------------------------------------------------------------
inline float dotVec(const float* a, const float* b, int D) {
#if RESPLAT_NEON
  float32x4_t s0 = vdupq_n_f32(0.0f);
  float32x4_t s1 = vdupq_n_f32(0.0f);
  float32x4_t s2 = vdupq_n_f32(0.0f);
  float32x4_t s3 = vdupq_n_f32(0.0f);
  for (int d = 0; d < D; d += 16) {
    s0 = vfmaq_f32(s0, vld1q_f32(a + d + 0), vld1q_f32(b + d + 0));
    s1 = vfmaq_f32(s1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    s2 = vfmaq_f32(s2, vld1q_f32(a + d + 8), vld1q_f32(b + d + 8));
    s3 = vfmaq_f32(s3, vld1q_f32(a + d + 12), vld1q_f32(b + d + 12));
  }
  return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
#else
  float s = 0.0f;
  for (int d = 0; d < D; ++d) s += a[d] * b[d];
  return s;
#endif
}

inline void fmaRow(float* o, const float* v, float w, int D) {
#if RESPLAT_NEON
  const float32x4_t vw = vdupq_n_f32(w);
  for (int d = 0; d < D; d += 16) {
    vst1q_f32(o + d + 0, vfmaq_f32(vld1q_f32(o + d + 0), vld1q_f32(v + d + 0), vw));
    vst1q_f32(o + d + 4, vfmaq_f32(vld1q_f32(o + d + 4), vld1q_f32(v + d + 4), vw));
    vst1q_f32(o + d + 8, vfmaq_f32(vld1q_f32(o + d + 8), vld1q_f32(v + d + 8), vw));
    vst1q_f32(o + d + 12, vfmaq_f32(vld1q_f32(o + d + 12), vld1q_f32(v + d + 12), vw));
  }
#else
  for (int d = 0; d < D; ++d) o[d] += w * v[d];
#endif
}

inline void scaleRow(float* o, float s, int D) {
#if RESPLAT_NEON
  const float32x4_t vs = vdupq_n_f32(s);
  for (int d = 0; d < D; d += 16) {
    vst1q_f32(o + d + 0, vmulq_f32(vld1q_f32(o + d + 0), vs));
    vst1q_f32(o + d + 4, vmulq_f32(vld1q_f32(o + d + 4), vs));
    vst1q_f32(o + d + 8, vmulq_f32(vld1q_f32(o + d + 8), vs));
    vst1q_f32(o + d + 12, vmulq_f32(vld1q_f32(o + d + 12), vs));
  }
#else
  for (int d = 0; d < D; ++d) o[d] *= s;
#endif
}

// qkv_per_view: V * [L_v, 3, H, D] -> out_per_view: V * [L_v, H * D]
void tiledFlashSdpa(
    const std::vector<float>& qkv_all, int V, int L_v, int H, int D,
    int num_threads,
    std::vector<float>& out_all,
    ResplatVulkan* vk = nullptr) {
  const int L = V * L_v;
  if (vk && vk->isReady() && D <= 64) {
    out_all.resize(size_t(L) * H * D);
    if (vk->runFlashSdpa(qkv_all.data(), L, H, D, out_all.data())) {
      return;
    }
  }
  const float scale = 1.0f / std::sqrt(float(D));
  std::vector<float> Q(size_t(H) * L * D);
  std::vector<float> K(size_t(H) * L * D);
  std::vector<float> VV(size_t(H) * L * D);

  // Deinterleave [V, L_v, 3, H, D] -> [H, L, D]
  for (int vi = 0; vi < V; ++vi) {
    for (int t = 0; t < L_v; ++t) {
      const int idx = vi * L_v + t;
      const float* src = qkv_all.data() + size_t(idx) * 3 * H * D;
      for (int h = 0; h < H; ++h) {
        float* qd = Q.data() + (size_t(h) * L + idx) * D;
        float* kd = K.data() + (size_t(h) * L + idx) * D;
        float* vd = VV.data() + (size_t(h) * L + idx) * D;
        const float* qs = src + (0 * H + h) * D;
        const float* ks = src + (1 * H + h) * D;
        const float* vs = src + (2 * H + h) * D;
        for (int d = 0; d < D; ++d) {
          qd[d] = qs[d] * scale;
          kd[d] = ks[d];
          vd[d] = vs[d];
        }
      }
    }
  }

  out_all.assign(size_t(L) * H * D, 0.0f);
  constexpr int B_Q = 4;
  constexpr int B_K = 64;
  const int n_qblk = (L + B_Q - 1) / B_Q;
  const int total_tasks = H * n_qblk;

  parallelFor(total_tasks, num_threads, [&](int s, int e) {
    alignas(16) float scores[B_Q][B_K];
    alignas(16) float acc[B_Q][64];  // D is 32 or 64
    for (int task = s; task < e; ++task) {
      const int h = task / n_qblk;
      const int q0 = (task % n_qblk) * B_Q;
      const int bq = std::min(B_Q, L - q0);

      const float* Qh = Q.data() + size_t(h) * L * D;
      const float* Kh = K.data() + size_t(h) * L * D;
      const float* Vh = VV.data() + size_t(h) * L * D;

      float m[B_Q];
      float l[B_Q];
      for (int r = 0; r < bq; ++r) {
        m[r] = -std::numeric_limits<float>::infinity();
        l[r] = 0.0f;
        std::memset(acc[r], 0, size_t(D) * sizeof(float));
      }

      const float* qptrs[B_Q];
      for (int r = 0; r < bq; ++r) qptrs[r] = Qh + size_t(q0 + r) * D;

      for (int k0 = 0; k0 < L; k0 += B_K) {
        const int bk = std::min(B_K, L - k0);
        // 4x4 register-blocked Q * K^T when bq == 4!
#if RESPLAT_NEON
        if (bq == 4) {
          int b = 0;
          for (; b + 3 < bk; b += 4) {
            const float* k0p = Kh + size_t(k0 + b + 0) * D;
            const float* k1p = Kh + size_t(k0 + b + 1) * D;
            const float* k2p = Kh + size_t(k0 + b + 2) * D;
            const float* k3p = Kh + size_t(k0 + b + 3) * D;
            float32x4_t c00 = vdupq_n_f32(0), c01 = vdupq_n_f32(0), c02 = vdupq_n_f32(0), c03 = vdupq_n_f32(0);
            float32x4_t c10 = vdupq_n_f32(0), c11 = vdupq_n_f32(0), c12 = vdupq_n_f32(0), c13 = vdupq_n_f32(0);
            float32x4_t c20 = vdupq_n_f32(0), c21 = vdupq_n_f32(0), c22 = vdupq_n_f32(0), c23 = vdupq_n_f32(0);
            float32x4_t c30 = vdupq_n_f32(0), c31 = vdupq_n_f32(0), c32 = vdupq_n_f32(0), c33 = vdupq_n_f32(0);
            for (int d = 0; d < D; d += 4) {
              const float32x4_t vk0 = vld1q_f32(k0p + d);
              const float32x4_t vk1 = vld1q_f32(k1p + d);
              const float32x4_t vk2 = vld1q_f32(k2p + d);
              const float32x4_t vk3 = vld1q_f32(k3p + d);

              const float32x4_t vq0 = vld1q_f32(qptrs[0] + d);
              c00 = vfmaq_f32(c00, vq0, vk0); c01 = vfmaq_f32(c01, vq0, vk1);
              c02 = vfmaq_f32(c02, vq0, vk2); c03 = vfmaq_f32(c03, vq0, vk3);

              const float32x4_t vq1 = vld1q_f32(qptrs[1] + d);
              c10 = vfmaq_f32(c10, vq1, vk0); c11 = vfmaq_f32(c11, vq1, vk1);
              c12 = vfmaq_f32(c12, vq1, vk2); c13 = vfmaq_f32(c13, vq1, vk3);

              const float32x4_t vq2 = vld1q_f32(qptrs[2] + d);
              c20 = vfmaq_f32(c20, vq2, vk0); c21 = vfmaq_f32(c21, vq2, vk1);
              c22 = vfmaq_f32(c22, vq2, vk2); c23 = vfmaq_f32(c23, vq2, vk3);

              const float32x4_t vq3 = vld1q_f32(qptrs[3] + d);
              c30 = vfmaq_f32(c30, vq3, vk0); c31 = vfmaq_f32(c31, vq3, vk1);
              c32 = vfmaq_f32(c32, vq3, vk2); c33 = vfmaq_f32(c33, vq3, vk3);
            }
            scores[0][b+0] = vaddvq_f32(c00); scores[0][b+1] = vaddvq_f32(c01);
            scores[0][b+2] = vaddvq_f32(c02); scores[0][b+3] = vaddvq_f32(c03);
            scores[1][b+0] = vaddvq_f32(c10); scores[1][b+1] = vaddvq_f32(c11);
            scores[1][b+2] = vaddvq_f32(c12); scores[1][b+3] = vaddvq_f32(c13);
            scores[2][b+0] = vaddvq_f32(c20); scores[2][b+1] = vaddvq_f32(c21);
            scores[2][b+2] = vaddvq_f32(c22); scores[2][b+3] = vaddvq_f32(c23);
            scores[3][b+0] = vaddvq_f32(c30); scores[3][b+1] = vaddvq_f32(c31);
            scores[3][b+2] = vaddvq_f32(c32); scores[3][b+3] = vaddvq_f32(c33);
          }
          for (; b < bk; ++b) {
            const float* kp = Kh + size_t(k0 + b) * D;
            for (int r = 0; r < 4; ++r) scores[r][b] = dotVec(qptrs[r], kp, D);
          }
        } else
#endif
        {
          for (int b = 0; b < bk; ++b) {
            const float* kp = Kh + size_t(k0 + b) * D;
            for (int r = 0; r < bq; ++r) scores[r][b] = dotVec(qptrs[r], kp, D);
          }
        }

        // Online softmax + P * V update
        for (int r = 0; r < bq; ++r) {
          float mb = scores[r][0];
          for (int b = 1; b < bk; ++b) mb = std::max(mb, scores[r][b]);
          const float m_new = std::max(m[r], mb);
          const float alpha = (m[r] > -1e30f) ? std::exp(m[r] - m_new) : 0.0f;
          if (alpha != 1.0f) {
            l[r] *= alpha;
            scaleRow(acc[r], alpha, D);
          }
          float lb = 0.0f;
          for (int b = 0; b < bk; ++b) {
            const float p = std::exp(scores[r][b] - m_new);
            lb += p;
            fmaRow(acc[r], Vh + size_t(k0 + b) * D, p, D);
          }
          l[r] += lb;
          m[r] = m_new;
        }
      }

      for (int r = 0; r < bq; ++r) {
        const float inv_l = 1.0f / std::max(l[r], 1e-12f);
        float* dst = out_all.data() + size_t(q0 + r) * (H * D) + h * D;
        for (int d = 0; d < D; ++d) dst[d] = acc[r][d] * inv_l;
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Kernel 3: Exact cache-friendly 3D KD-Tree + NEON KNN Attention (d=64)
// ---------------------------------------------------------------------------
struct KdTree3D {
  struct Node {
    float x, y, z;
    int orig_idx;
    int left;
    int right;
    uint8_t axis;
  };
  std::vector<Node> nodes;
  int root = -1;

  void build(const float* pts, int N) {
    nodes.clear();
    nodes.reserve(N);
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    root = buildRec(pts, idx, 0, N);
  }

  int buildRec(const float* pts, std::vector<int>& idx, int l, int r) {
    if (l >= r) return -1;
    // Split along axis of widest spread
    float mn[3] = {1e30f, 1e30f, 1e30f};
    float mx[3] = {-1e30f, -1e30f, -1e30f};
    const int step = std::max(1, (r - l) / 64);
    for (int i = l; i < r; i += step) {
      const float* p = pts + size_t(idx[i]) * 3;
      for (int a = 0; a < 3; ++a) {
        if (p[a] < mn[a]) mn[a] = p[a];
        if (p[a] > mx[a]) mx[a] = p[a];
      }
    }
    int axis = 0;
    float best_sp = mx[0] - mn[0];
    if (mx[1] - mn[1] > best_sp) { best_sp = mx[1] - mn[1]; axis = 1; }
    if (mx[2] - mn[2] > best_sp) { axis = 2; }

    const int mid = l + (r - l) / 2;
    std::nth_element(idx.begin() + l, idx.begin() + mid, idx.begin() + r,
                     [&](int a, int b) { return pts[size_t(a) * 3 + axis] < pts[size_t(b) * 3 + axis]; });

    const int id = int(nodes.size());
    const int orig = idx[mid];
    nodes.push_back(Node{pts[size_t(orig) * 3 + 0], pts[size_t(orig) * 3 + 1], pts[size_t(orig) * 3 + 2],
                         orig, -1, -1, uint8_t(axis)});
    const int lc = buildRec(pts, idx, l, mid);
    const int rc = buildRec(pts, idx, mid + 1, r);
    nodes[id].left = lc;
    nodes[id].right = rc;
    return id;
  }

  void queryKnn(float qx, float qy, float qz, int K, int* out_idx) const {
    float best_d[16];
    int best_i[16];
    for (int k = 0; k < K; ++k) {
      best_d[k] = std::numeric_limits<float>::infinity();
      best_i[k] = 0;
    }
    float worst_d = std::numeric_limits<float>::infinity();
    int worst_pos = 0;

    // Explicit stack (balanced tree depth <= 22 for 200k points)
    struct Frame { int nid; float min_d2; };
    Frame stack[64];
    int sp = 0;
    if (root >= 0) stack[sp++] = {root, 0.0f};

    while (sp > 0) {
      const Frame fr = stack[--sp];
      if (fr.min_d2 >= worst_d) continue;
      const Node& nd = nodes[fr.nid];
      const float dx = qx - nd.x;
      const float dy = qy - nd.y;
      const float dz = qz - nd.z;
      const float d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < worst_d) {
        best_d[worst_pos] = d2;
        best_i[worst_pos] = nd.orig_idx;
        worst_d = best_d[0];
        worst_pos = 0;
        for (int k = 1; k < K; ++k) {
          if (best_d[k] > worst_d) {
            worst_d = best_d[k];
            worst_pos = k;
          }
        }
      }
      const float diff = (nd.axis == 0) ? dx : ((nd.axis == 1) ? dy : dz);
      const int near_c = (diff <= 0.0f) ? nd.left : nd.right;
      const int far_c = (diff <= 0.0f) ? nd.right : nd.left;
      const float diff2 = diff * diff;
      if (far_c >= 0 && diff2 < worst_d) {
        stack[sp++] = {far_c, diff2};
      }
      if (near_c >= 0) {
        stack[sp++] = {near_c, 0.0f};
      }
    }
    for (int k = 0; k < K; ++k) out_idx[k] = best_i[k];
  }
};

void computeKnnGraph(const float* pts, int N, int K, int num_threads, std::vector<int>& out_knn) {
  KdTree3D tree;
  tree.build(pts, N);
  out_knn.resize(size_t(N) * K);
  parallelFor(N, num_threads, [&](int s, int e) {
    for (int i = s; i < e; ++i) {
      const float* p = pts + size_t(i) * 3;
      tree.queryKnn(p[0], p[1], p[2], K, out_knn.data() + size_t(i) * K);
    }
  });
}

// qkv_all: [N, 192] (q=0..64, k=64..128, v=128..192), knn: [N, K] -> out: [N, 64]
void knnAttention(
    const std::vector<float>& qkv_all,
    const std::vector<int>& knn,
    int N, int K, int num_threads,
    std::vector<float>& out) {
  out.resize(size_t(N) * 64);
  constexpr float kScale = 0.125f;  // 1 / sqrt(64)
  parallelFor(N, num_threads, [&](int s, int e) {
    float sc[16];
    float acc[64];
    for (int i = s; i < e; ++i) {
      const float* qi = qkv_all.data() + size_t(i) * 192;
      const int* nbrs = knn.data() + size_t(i) * K;
      float mx = -1e30f;
      for (int k = 0; k < K; ++k) {
        const float* kk = qkv_all.data() + size_t(nbrs[k]) * 192 + 64;
        const float d = dotVec(qi, kk, 64) * kScale;
        sc[k] = d;
        if (d > mx) mx = d;
      }
      float sum_w = 0.0f;
      for (int k = 0; k < K; ++k) {
        sc[k] = std::exp(sc[k] - mx);
        sum_w += sc[k];
      }
      const float inv_w = 1.0f / std::max(sum_w, 1e-12f);
      std::memset(acc, 0, sizeof(acc));
      for (int k = 0; k < K; ++k) {
        const float* vk = qkv_all.data() + size_t(nbrs[k]) * 192 + 128;
        fmaRow(acc, vk, sc[k] * inv_w, 64);
      }
      std::memcpy(out.data() + size_t(i) * 64, acc, sizeof(acc));
    }
  });
}

// ---------------------------------------------------------------------------
// Quaternion (xyzw) & world-space 3x3 covariance builder (exact gaussians.py)
// ---------------------------------------------------------------------------
inline void quatXyzwToMat3(const float q[4], float R[9]) {
  const float i = q[0], j = q[1], k = q[2], r = q[3];
  const float two_s = 2.0f / (i * i + j * j + k * k + r * r + 1e-8f);
  R[0] = 1.0f - two_s * (j * j + k * k);
  R[1] = two_s * (i * j - k * r);
  R[2] = two_s * (i * k + j * r);
  R[3] = two_s * (i * j + k * r);
  R[4] = 1.0f - two_s * (i * i + k * k);
  R[5] = two_s * (j * k - i * r);
  R[6] = two_s * (i * k - j * r);
  R[7] = two_s * (j * k + i * r);
  R[8] = 1.0f - two_s * (i * i + j * j);
}

void buildWorldCov9(
    int V, int HW,
    const std::vector<float>& scales,     // [V*HW, 3]
    const std::vector<float>& rots_xyzw,  // [V*HW, 4]
    const std::vector<float>& view_c2w,   // [V, 16]
    int num_threads,
    std::vector<float>& cov9) {           // [V*HW, 9]
  const int N = V * HW;
  cov9.resize(size_t(N) * 9);
  parallelFor(N, num_threads, [&](int s, int e) {
    for (int idx = s; idx < e; ++idx) {
      const int vi = idx / HW;
      const float* M = view_c2w.data() + vi * 16;
      float Rl[9];
      quatXyzwToMat3(rots_xyzw.data() + size_t(idx) * 4, Rl);
      // Rw = M_3x3 * Rl, then RS = Rw * diag(scale)
      const float sx = scales[size_t(idx) * 3 + 0];
      const float sy = scales[size_t(idx) * 3 + 1];
      const float sz = scales[size_t(idx) * 3 + 2];
      float RS[9];
      for (int r = 0; r < 3; ++r) {
        const float m0 = M[r * 4 + 0], m1 = M[r * 4 + 1], m2 = M[r * 4 + 2];
        RS[r * 3 + 0] = (m0 * Rl[0] + m1 * Rl[3] + m2 * Rl[6]) * sx;
        RS[r * 3 + 1] = (m0 * Rl[1] + m1 * Rl[4] + m2 * Rl[7]) * sy;
        RS[r * 3 + 2] = (m0 * Rl[2] + m1 * Rl[5] + m2 * Rl[8]) * sz;
      }
      float* dst = cov9.data() + size_t(idx) * 9;
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
          dst[r * 3 + c] = RS[r * 3 + 0] * RS[c * 3 + 0] +
                           RS[r * 3 + 1] * RS[c * 3 + 1] +
                           RS[r * 3 + 2] * RS[c * 3 + 2];
        }
      }
    }
  });
}

// ---------------------------------------------------------------------------
// Exact gsplat v1.5.3 forward antialiased SH-3 3DGS rasterizer (std::thread)
// ---------------------------------------------------------------------------
constexpr float kC0 = 0.28209479177387814f;
constexpr float kC1 = 0.4886025119029199f;
constexpr float kC2[5] = {
    1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
    -1.0925484305920792f, 0.5462742152960396f};
constexpr float kC3[7] = {
    -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
    0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f};

// sh_c16 layout: [3, 16] channel-major (R0..R15, G0..G15, B0..B15)!
inline void evalSH_C16(const float* sh_c16, float dx, float dy, float dz, float out_rgb[3]) {
  const float xx = dx * dx, yy = dy * dy, zz = dz * dz;
  const float xy = dx * dy, yz = dy * dz, xz = dx * dz;
  const float b0 = kC0;
  const float b1 = -kC1 * dy, b2 = kC1 * dz, b3 = -kC1 * dx;
  const float b4 = kC2[0] * xy, b5 = kC2[1] * yz, b6 = kC2[2] * (2.0f * zz - xx - yy);
  const float b7 = kC2[3] * xz, b8 = kC2[4] * (xx - yy);
  const float b9 = kC3[0] * dy * (3.0f * xx - yy);
  const float b10 = kC3[1] * dx * dy * dz;
  const float b11 = kC3[2] * dy * (4.0f * zz - xx - yy);
  const float b12 = kC3[3] * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy);
  const float b13 = kC3[4] * dx * (4.0f * zz - xx - yy);
  const float b14 = kC3[5] * dz * (xx - yy);
  const float b15 = kC3[6] * dx * (xx - 3.0f * yy);
  for (int c = 0; c < 3; ++c) {
    const float* s = sh_c16 + c * 16;
    float r = b0 * s[0] + b1 * s[1] + b2 * s[2] + b3 * s[3] +
              b4 * s[4] + b5 * s[5] + b6 * s[6] + b7 * s[7] + b8 * s[8] +
              b9 * s[9] + b10 * s[10] + b11 * s[11] + b12 * s[12] +
              b13 * s[13] + b14 * s[14] + b15 * s[15];
    out_rgb[c] = std::max(0.0f, r + 0.5f);
  }
}

struct ProjG {
  float u, v, z;
  float con_x, con_y, con_z;
  float alpha_eff;
  float r, g, b;
  int tx0, tx1, ty0, ty1;
};

}  // namespace

static void renderViewsImpl(
    const Gaussians& g,
    const std::vector<const float*>& c2ws,
    const std::vector<const float*>& K_norms,
    float near_plane,
    float far_plane,
    int num_threads,
    std::vector<float>& out_rgb,
    ResplatVulkan* vk) {
  const int V = int(c2ws.size());
  const int G = g.N;
  constexpr int H = kImgH;
  constexpr int W = kImgW;
  constexpr int TILE = 16;
  constexpr float eps2d = 0.3f;
  const int tiles_x = (W + TILE - 1) / TILE;
  const int tiles_y = (H + TILE - 1) / TILE;
  const int num_tiles = tiles_x * tiles_y;

  out_rgb.assign(size_t(V) * H * W * 3, 0.0f);
  std::vector<uint8_t> valid_flag(G);
  std::vector<ProjG> tmp(G);
  std::vector<ProjG> proj;
  proj.reserve(G);

  for (int vi = 0; vi < V; ++vi) {
    float M[16];
    invertSE3(c2ws[vi], M);
    const float fx = K_norms[vi][0] * W;
    const float fy = K_norms[vi][4] * H;
    const float cx = K_norms[vi][2] * W;
    const float cy = K_norms[vi][5] * H;

    const float R00 = M[0], R01 = M[1], R02 = M[2], tx = M[3];
    const float R10 = M[4], R11 = M[5], R12 = M[6], ty = M[7];
    const float R20 = M[8], R21 = M[9], R22 = M[10], tz = M[11];
    const float cam_wx = c2ws[vi][3];
    const float cam_wy = c2ws[vi][7];
    const float cam_wz = c2ws[vi][11];

    const float tan_fovx = 0.5f * float(W) / std::max(1.0f, fx);
    const float tan_fovy = 0.5f * float(H) / std::max(1.0f, fy);
    const float lim_x_pos = (W - cx) / std::max(1.0f, fx) + 0.3f * tan_fovx;
    const float lim_x_neg = cx / std::max(1.0f, fx) + 0.3f * tan_fovx;
    const float lim_y_pos = (H - cy) / std::max(1.0f, fy) + 0.3f * tan_fovy;
    const float lim_y_neg = cy / std::max(1.0f, fy) + 0.3f * tan_fovy;

    std::fill(valid_flag.begin(), valid_flag.end(), 0);
    parallelFor(G, num_threads, [&](int s, int e) {
      for (int i = s; i < e; ++i) {
        const float op = g.opacities[i];
        if (!(op > (1.0f / 255.0f))) continue;
        const float wx = g.means[size_t(i) * 3 + 0];
        const float wy = g.means[size_t(i) * 3 + 1];
        const float wz = g.means[size_t(i) * 3 + 2];
        const float px = R00 * wx + R01 * wy + R02 * wz + tx;
        const float py = R10 * wx + R11 * wy + R12 * wz + ty;
        const float pz = R20 * wx + R21 * wy + R22 * wz + tz;
        if (!(pz > near_plane && pz < far_plane)) continue;

        const float rz = 1.0f / pz;
        const float u = fx * px * rz + cx;
        const float v = fy * py * rz + cy;

        const float tx_c = pz * std::min(lim_x_pos, std::max(-lim_x_neg, px * rz));
        const float ty_c = pz * std::min(lim_y_pos, std::max(-lim_y_neg, py * rz));
        const float rz2 = rz * rz;
        const float J00 = fx * rz, J02 = -fx * tx_c * rz2;
        const float J11 = fy * rz, J12 = -fy * ty_c * rz2;

        // T = J * R (2x3)
        const float T00 = J00 * R00 + J02 * R20;
        const float T01 = J00 * R01 + J02 * R21;
        const float T02 = J00 * R02 + J02 * R22;
        const float T10 = J11 * R10 + J12 * R20;
        const float T11 = J11 * R11 + J12 * R21;
        const float T12 = J11 * R12 + J12 * R22;

        const float* S = g.cov9.data() + size_t(i) * 9;
        const float b00 = T00 * S[0] + T01 * S[3] + T02 * S[6];
        const float b01 = T00 * S[1] + T01 * S[4] + T02 * S[7];
        const float b02 = T00 * S[2] + T01 * S[5] + T02 * S[8];
        const float b10 = T10 * S[0] + T11 * S[3] + T12 * S[6];
        const float b11 = T10 * S[1] + T11 * S[4] + T12 * S[7];
        const float b12 = T10 * S[2] + T11 * S[5] + T12 * S[8];

        const float c00_o = b00 * T00 + b01 * T01 + b02 * T02;
        const float c01_o = b00 * T10 + b01 * T11 + b02 * T12;
        const float c11_o = b10 * T10 + b11 * T11 + b12 * T12;

        const float det_orig = std::max(0.0f, c00_o * c11_o - c01_o * c01_o);
        const float c00 = c00_o + eps2d;
        const float c11 = c11_o + eps2d;
        const float det = c00 * c11 - c01_o * c01_o;
        if (!(det > 1e-12f)) continue;

        const float comp = std::sqrt(std::max(0.0f, det_orig / det));
        const float alpha_eff = op * comp;
        if (!(alpha_eff > (1.0f / 255.0f))) continue;

        const float inv_det = 1.0f / det;
        const float con_x = c11 * inv_det;
        const float con_y = -c01_o * inv_det;
        const float con_z = c00 * inv_det;

        const float extend = 3.33f;
        const float rx_raw = std::ceil(extend * std::sqrt(std::max(0.0f, c00)));
        const float ry_raw = std::ceil(extend * std::sqrt(std::max(0.0f, c11)));
        if (rx_raw <= 0.0f || ry_raw <= 0.0f || rx_raw > float(W) || ry_raw > float(H)) continue;
        const float rx_px = std::min(128.0f, rx_raw);
        const float ry_px = std::min(128.0f, ry_raw);
        if (u + rx_px <= 0.0f || u - rx_px >= float(W) ||
            v + ry_px <= 0.0f || v - ry_px >= float(H)) continue;

        const int tx0 = std::max(0, int(std::floor((u - rx_px) / TILE)));
        const int tx1 = std::min(tiles_x - 1, int(std::floor((u + rx_px) / TILE)));
        const int ty0 = std::max(0, int(std::floor((v - ry_px) / TILE)));
        const int ty1 = std::min(tiles_y - 1, int(std::floor((v + ry_px) / TILE)));
        if (tx0 > tx1 || ty0 > ty1) continue;

        float dx = wx - cam_wx, dy = wy - cam_wy, dz = wz - cam_wz;
        const float dn = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (dn > 1e-8f) { dx /= dn; dy /= dn; dz /= dn; }
        float rgb[3];
        evalSH_C16(g.sh_c16.data() + size_t(i) * 48, dx, dy, dz, rgb);

        tmp[i] = ProjG{u, v, pz, con_x, con_y, con_z, alpha_eff, rgb[0], rgb[1], rgb[2], tx0, tx1, ty0, ty1};
        valid_flag[i] = 1;
      }
    });

    proj.clear();
    for (int i = 0; i < G; ++i) {
      if (valid_flag[i]) proj.push_back(tmp[i]);
    }

    std::vector<std::vector<int>> bins(num_tiles);
    for (int p = 0; p < int(proj.size()); ++p) {
      const auto& pr = proj[p];
      for (int ty_i = pr.ty0; ty_i <= pr.ty1; ++ty_i) {
        const int row_off = ty_i * tiles_x;
        for (int tx_i = pr.tx0; tx_i <= pr.tx1; ++tx_i) {
          bins[row_off + tx_i].push_back(p);
        }
      }
    }

    float* v_rgb = out_rgb.data() + size_t(vi) * H * W * 3;
    // Sort each tile front-to-back in parallel on CPU (~8 ms) and cap at 4096 nearest splats/tile
    constexpr size_t kMaxSplatsPerTile = 4096;
    parallelFor(num_tiles, num_threads, [&](int s, int e) {
      for (int tid = s; tid < e; ++tid) {
        auto& bin = bins[tid];
        if (bin.size() > kMaxSplatsPerTile) {
          std::nth_element(bin.begin(), bin.begin() + kMaxSplatsPerTile, bin.end(),
                           [&](int a, int b) { return proj[a].z < proj[b].z; });
          bin.resize(kMaxSplatsPerTile);
        }
        if (bin.size() > 1) {
          std::sort(bin.begin(), bin.end(), [&](int a, int b) { return proj[a].z < proj[b].z; });
        }
      }
    });

    bool gpu_done = false;
    if (vk && vk->isReady()) {
      std::vector<VkProjG> vk_proj(proj.size());
      for (size_t p = 0; p < proj.size(); ++p) {
        const auto& pr = proj[p];
        vk_proj[p] = VkProjG{pr.u, pr.v, pr.con_x, pr.con_y, pr.con_z, pr.alpha_eff, pr.r, pr.g, pr.b, 0.0f, 0.0f, 0.0f};
      }
      std::vector<uint32_t> tile_ranges(size_t(num_tiles) * 2);
      size_t total_idx = 0;
      for (int tid = 0; tid < num_tiles; ++tid) {
        tile_ranges[size_t(tid) * 2 + 0] = uint32_t(total_idx);
        tile_ranges[size_t(tid) * 2 + 1] = uint32_t(bins[tid].size());
        total_idx += bins[tid].size();
      }
      std::vector<int32_t> tile_indices(total_idx);
      for (int tid = 0; tid < num_tiles; ++tid) {
        if (!bins[tid].empty()) {
          std::memcpy(tile_indices.data() + tile_ranges[size_t(tid) * 2],
                      bins[tid].data(), bins[tid].size() * sizeof(int32_t));
        }
      }
      gpu_done = vk->runGsplatRaster(
          vk_proj.data(), int(vk_proj.size()),
          tile_indices.data(), int(tile_indices.size()),
          tile_ranges.data(), tiles_x, tiles_y,
          H, W, v_rgb);
    }

    if (!gpu_done) {
      parallelFor(num_tiles, num_threads, [&](int s, int e) {
        for (int tid = s; tid < e; ++tid) {
          const auto& bin = bins[tid];
          if (bin.empty()) continue;
          const int ty_i = tid / tiles_x;
          const int tx_i = tid % tiles_x;
          const int y_start = ty_i * TILE;
          const int y_end = std::min(H, y_start + TILE);
          const int x_start = tx_i * TILE;
          const int x_end = std::min(W, x_start + TILE);
          const int bn = int(bin.size());
          for (int y = y_start; y < y_end; ++y) {
            const float py = float(y) + 0.5f;
            for (int x = x_start; x < x_end; ++x) {
              const float px = float(x) + 0.5f;
              float T = 1.0f;
              float ar = 0.0f, ag = 0.0f, ab = 0.0f;
              for (int k = 0; k < bn; ++k) {
                const auto& pr = proj[bin[k]];
                const float dx = px - pr.u;
                const float dy = py - pr.v;
                const float power = -0.5f * (pr.con_x * dx * dx + 2.0f * pr.con_y * dx * dy + pr.con_z * dy * dy);
                if (power > 0.0f || power < -9.0f) continue;
                const float alpha = std::min(0.999f, pr.alpha_eff * std::exp(power));
                if (alpha < (1.0f / 255.0f)) continue;
                const float wt = T * alpha;
                ar += wt * pr.r;
                ag += wt * pr.g;
                ab += wt * pr.b;
                T *= (1.0f - alpha);
                if (T < 1e-4f) break;
              }
              const int pidx = (y * W + x) * 3;
              v_rgb[pidx + 0] = ar;
              v_rgb[pidx + 1] = ag;
              v_rgb[pidx + 2] = ab;
            }
          }
        }
      });
    }
  }
}

void renderViews(
    const Gaussians& g,
    const std::vector<const float*>& c2ws,
    const std::vector<const float*>& K_norms,
    float near_plane,
    float far_plane,
    int num_threads,
    std::vector<float>& out_rgb) {
  renderViewsImpl(g, c2ws, K_norms, near_plane, far_plane, num_threads, out_rgb, nullptr);
}

// ---------------------------------------------------------------------------
// Fixed-rotation metric 3DGS .ply writer (R_world = c2w_v[:3,:3] @ R_cam, wxyz)
// ---------------------------------------------------------------------------
static void rotMatToQuatWxyz(const float R[9], float q[4]) {
  const float tr = R[0] + R[4] + R[8];
  float w, x, y, z;
  if (tr > 0.0f) {
    float s = std::sqrt(tr + 1.0f) * 2.0f;
    w = 0.25f * s;
    x = (R[7] - R[5]) / s;
    y = (R[2] - R[6]) / s;
    z = (R[3] - R[1]) / s;
  } else if (R[0] > R[4] && R[0] > R[8]) {
    float s = std::sqrt(1.0f + R[0] - R[4] - R[8]) * 2.0f;
    w = (R[7] - R[5]) / s;
    x = 0.25f * s;
    y = (R[1] + R[3]) / s;
    z = (R[2] + R[6]) / s;
  } else if (R[4] > R[8]) {
    float s = std::sqrt(1.0f + R[4] - R[0] - R[8]) * 2.0f;
    w = (R[2] - R[6]) / s;
    x = (R[1] + R[3]) / s;
    y = 0.25f * s;
    z = (R[5] + R[7]) / s;
  } else {
    float s = std::sqrt(1.0f + R[8] - R[0] - R[4]) * 2.0f;
    w = (R[3] - R[1]) / s;
    x = (R[2] + R[6]) / s;
    y = (R[5] + R[7]) / s;
    z = 0.25f * s;
  }
  const float n = std::sqrt(w * w + x * x + y * y + z * z) + 1e-12f;
  q[0] = w / n; q[1] = x / n; q[2] = y / n; q[3] = z / n;
}

bool writeMetricPly(const std::string& path, const Gaussians& g) {
  const std::string tmp_path = path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary);
  if (!out) return false;
  std::ostringstream hdr;
  hdr << "ply\nformat binary_little_endian 1.0\n"
      << "element vertex " << g.N << "\n"
      << "property float x\nproperty float y\nproperty float z\n"
      << "property float nx\nproperty float ny\nproperty float nz\n"
      << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
  for (int i = 0; i < 45; ++i) hdr << "property float f_rest_" << i << "\n";
  hdr << "property float opacity\n"
      << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
      << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
      << "end_header\n";
  const std::string h = hdr.str();
  out.write(h.data(), h.size());

  const int HW = kLatH * kLatW;
  const float inv_s = 1.0f / std::max(1e-6f, g.pose_scale);
  float rec[62];
  for (int idx = 0; idx < g.N; ++idx) {
    const int vi = idx / HW;
    rec[0] = g.means[size_t(idx) * 3 + 0] * inv_s;
    rec[1] = g.means[size_t(idx) * 3 + 1] * inv_s;
    rec[2] = g.means[size_t(idx) * 3 + 2] * inv_s;
    rec[3] = rec[4] = rec[5] = 0.0f;

    const float* sh = g.sh_c16.data() + size_t(idx) * 48;
    rec[6] = sh[0]; rec[7] = sh[16]; rec[8] = sh[32];
    int p = 9;
    for (int c = 0; c < 3; ++c) {
      for (int k = 1; k < 16; ++k) rec[p++] = sh[c * 16 + k];
    }

    const float op = std::min(1.0f - 1e-6f, std::max(1e-6f, g.opacities[idx]));
    rec[54] = std::log(op / (1.0f - op));
    rec[55] = std::log(std::max(1e-8f, g.scales[size_t(idx) * 3 + 0] * inv_s));
    rec[56] = std::log(std::max(1e-8f, g.scales[size_t(idx) * 3 + 1] * inv_s));
    rec[57] = std::log(std::max(1e-8f, g.scales[size_t(idx) * 3 + 2] * inv_s));

    float Rl[9], Rw[9];
    quatXyzwToMat3(g.rots_xyzw.data() + size_t(idx) * 4, Rl);
    const float* M = g.view_c2w.data() + vi * 16;
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        Rw[r * 3 + c] = M[r * 4 + 0] * Rl[0 * 3 + c] +
                        M[r * 4 + 1] * Rl[1 * 3 + c] +
                        M[r * 4 + 2] * Rl[2 * 3 + c];
      }
    }
    rotMatToQuatWxyz(Rw, rec + 58);
    out.write(reinterpret_cast<const char*>(rec), sizeof(rec));
  }
  out.flush();
  const bool ok = out.good();
  out.close();
  if (!ok) {
    std::remove(tmp_path.c_str());
    return false;
  }
  if (std::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Compact RSS1 .resplat.state Checkpoint (O(1) per-view FP16 state streaming)
// ---------------------------------------------------------------------------
static inline uint16_t f32ToF16(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return uint16_t(sign | ((mant + 0x00001000u) >> 13));
  }
  if (exp >= 31) {
    // Clamp finite overflow to max finite FP16 (65504) instead of Inf
    return uint16_t(sign | 0x7BFFu);
  }
  const uint32_t rounded = mant + 0x00001000u;
  if (rounded & 0x00800000u) {
    exp += 1;
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10));
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | (rounded >> 13));
}

static inline float f16ToF32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;
  uint32_t u = 0;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      int e = -14;
      uint32_t m = mant;
      while ((m & 0x0400u) == 0) { m <<= 1; e -= 1; }
      m &= 0x03FFu;
      u = sign | (uint32_t(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct Rss1Header {
  char magic[4] = {'R', 'S', 'S', '1'};
  uint32_t version = 1;
  int32_t V = 0;
  int32_t lat_pix = kLatH * kLatW;
  int32_t img_h = kImgH;
  int32_t img_w = kImgW;
  int32_t rot_code = 90;
  int32_t reserved0 = 0;
  float pose_scale = 6.0f;
  float near_plane = 0.01f;
  float far_plane = 200.0f;
  float reserved1 = 0.0f;
};

static constexpr size_t kLatPix = size_t(kLatH) * kLatW;
static constexpr size_t kImgPix = size_t(kImgH) * kImgW;
static constexpr size_t kViewMetaBytes = (16 + 9) * sizeof(float);
static constexpr size_t kViewGeomBytes =
    kLatPix * (3 * sizeof(float) + 3 * sizeof(float) + 4 * sizeof(float) + sizeof(float) + 48 * sizeof(uint16_t));
static constexpr size_t kViewHeavyBytes = kImgPix * 3 + kLatPix * 512 * sizeof(uint16_t);

bool readStateHeader(const std::string& state_path, StateHeaderInfo& out_info) {
  out_info = StateHeaderInfo{};
  std::ifstream in(state_path, std::ios::binary);
  if (!in) return false;
  Rss1Header h{};
  if (!in.read(reinterpret_cast<char*>(&h), sizeof(h))) return false;
  if (std::memcmp(h.magic, "RSS1", 4) != 0 || h.version != 1) return false;
  if (h.V < 3 || h.V > 64 || h.lat_pix != int(kLatPix) || h.img_h != kImgH || h.img_w != kImgW) return false;
  out_info.valid = true;
  out_info.V = h.V;
  out_info.rot_code = h.rot_code;
  out_info.pose_scale = h.pose_scale;
  out_info.near_plane = h.near_plane;
  out_info.far_plane = h.far_plane;
  return true;
}

static bool writeViewGeomBlock(
    std::ofstream& out,
    const Gaussians& g,
    const std::vector<float>& rot_unnorm,
    const std::vector<float>& op_raw,
    int vi) {
  const size_t base_g = size_t(vi) * kLatPix;
  out.write(reinterpret_cast<const char*>(g.means.data() + base_g * 3), std::streamsize(kLatPix * 3 * sizeof(float)));
  out.write(reinterpret_cast<const char*>(g.scales.data() + base_g * 3), std::streamsize(kLatPix * 3 * sizeof(float)));
  out.write(reinterpret_cast<const char*>(rot_unnorm.data() + base_g * 4), std::streamsize(kLatPix * 4 * sizeof(float)));
  out.write(reinterpret_cast<const char*>(op_raw.data() + base_g), std::streamsize(kLatPix * sizeof(float)));
  std::vector<uint16_t> sh_f16(kLatPix * 48);
  const float* sh_src = g.sh_c16.data() + base_g * 48;
  for (size_t i = 0; i < sh_f16.size(); ++i) sh_f16[i] = f32ToF16(sh_src[i]);
  out.write(reinterpret_cast<const char*>(sh_f16.data()), std::streamsize(sh_f16.size() * sizeof(uint16_t)));
  return out.good();
}

static bool writeViewHeavyBlock(
    std::ofstream& out,
    const uint8_t* rgb_u8,
    const float* state_f32) {
  out.write(reinterpret_cast<const char*>(rgb_u8), std::streamsize(kImgPix * 3));
  std::vector<uint16_t> st_f16(kLatPix * 512);
  for (size_t i = 0; i < st_f16.size(); ++i) st_f16[i] = f32ToF16(state_f32[i]);
  out.write(reinterpret_cast<const char*>(st_f16.data()), std::streamsize(st_f16.size() * sizeof(uint16_t)));
  return out.good();
}

static bool saveFullStateRss1(
    const std::string& path,
    const Config& cfg,
    const std::vector<InputView>& views,
    const Gaussians& g,
    const std::vector<float>& rot_unnorm,
    const std::vector<float>& op_raw,
    const std::vector<float>& state) {
  const std::string tmp_path = path + ".tmp";
  std::ofstream out(tmp_path, std::ios::binary);
  if (!out) return false;
  Rss1Header h{};
  h.V = g.V;
  h.rot_code = cfg.rot_code;
  h.pose_scale = g.pose_scale;
  h.near_plane = cfg.near_plane;
  h.far_plane = cfg.far_plane;
  out.write(reinterpret_cast<const char*>(&h), sizeof(h));
  for (int vi = 0; vi < g.V; ++vi) {
    out.write(reinterpret_cast<const char*>(views[vi].c2w), 16 * sizeof(float));
    out.write(reinterpret_cast<const char*>(views[vi].K_norm), 9 * sizeof(float));
  }
  for (int vi = 0; vi < g.V; ++vi) {
    if (!writeViewGeomBlock(out, g, rot_unnorm, op_raw, vi)) { out.close(); std::remove(tmp_path.c_str()); return false; }
  }
  for (int vi = 0; vi < g.V; ++vi) {
    if (!writeViewHeavyBlock(out, views[vi].rgb_u8, state.data() + size_t(vi) * kLatPix * 512)) {
      out.close(); std::remove(tmp_path.c_str()); return false;
    }
  }
  out.flush();
  const bool ok = out.good();
  out.close();
  if (!ok || std::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    return false;
  }
  return true;
}

static Gaussians concatGaussians(const Gaussians& a, const Gaussians& b) {
  Gaussians out;
  out.V = a.V + b.V;
  out.N = a.N + b.N;
  out.pose_scale = a.pose_scale;
  auto cat = [](const std::vector<float>& x, const std::vector<float>& y, std::vector<float>& dst) {
    dst.resize(x.size() + y.size());
    if (!x.empty()) std::memcpy(dst.data(), x.data(), x.size() * sizeof(float));
    if (!y.empty()) std::memcpy(dst.data() + x.size(), y.data(), y.size() * sizeof(float));
  };
  cat(a.means, b.means, out.means);
  cat(a.scales, b.scales, out.scales);
  cat(a.rots_xyzw, b.rots_xyzw, out.rots_xyzw);
  cat(a.opacities, b.opacities, out.opacities);
  cat(a.sh_c16, b.sh_c16, out.sh_c16);
  cat(a.cov9, b.cov9, out.cov9);
  cat(a.view_c2w, b.view_c2w, out.view_c2w);
  return out;
}

static Gaussians sliceGaussiansByViews(
    const Gaussians& g,
    const std::vector<int>& view_indices,
    const std::vector<float>* src_rot_unnorm,
    const std::vector<float>* src_op_raw,
    std::vector<float>* out_rot_unnorm,
    std::vector<float>* out_op_raw) {
  const int V_out = int(view_indices.size());
  const int N_out = V_out * int(kLatPix);
  Gaussians out;
  out.V = V_out;
  out.N = N_out;
  out.pose_scale = g.pose_scale;
  out.means.resize(size_t(N_out) * 3);
  out.scales.resize(size_t(N_out) * 3);
  out.rots_xyzw.resize(size_t(N_out) * 4);
  out.opacities.resize(N_out);
  out.sh_c16.resize(size_t(N_out) * 48);
  out.cov9.resize(size_t(N_out) * 9);
  out.view_c2w.resize(size_t(V_out) * 16);
  if (out_rot_unnorm && src_rot_unnorm) out_rot_unnorm->resize(size_t(N_out) * 4);
  if (out_op_raw && src_op_raw) out_op_raw->resize(N_out);
  for (int k = 0; k < V_out; ++k) {
    const int vi = view_indices[k];
    const size_t sg = size_t(vi) * kLatPix;
    const size_t dg = size_t(k) * kLatPix;
    std::memcpy(out.means.data() + dg * 3, g.means.data() + sg * 3, kLatPix * 3 * sizeof(float));
    std::memcpy(out.scales.data() + dg * 3, g.scales.data() + sg * 3, kLatPix * 3 * sizeof(float));
    std::memcpy(out.rots_xyzw.data() + dg * 4, g.rots_xyzw.data() + sg * 4, kLatPix * 4 * sizeof(float));
    std::memcpy(out.opacities.data() + dg, g.opacities.data() + sg, kLatPix * sizeof(float));
    std::memcpy(out.sh_c16.data() + dg * 48, g.sh_c16.data() + sg * 48, kLatPix * 48 * sizeof(float));
    std::memcpy(out.cov9.data() + dg * 9, g.cov9.data() + sg * 9, kLatPix * 9 * sizeof(float));
    std::memcpy(out.view_c2w.data() + size_t(k) * 16, g.view_c2w.data() + size_t(vi) * 16, 16 * sizeof(float));
    if (out_rot_unnorm && src_rot_unnorm) {
      std::memcpy(out_rot_unnorm->data() + dg * 4, src_rot_unnorm->data() + sg * 4, kLatPix * 4 * sizeof(float));
    }
    if (out_op_raw && src_op_raw) {
      std::memcpy(out_op_raw->data() + dg, src_op_raw->data() + sg, kLatPix * sizeof(float));
    }
  }
  return out;
}

// Fast half-resolution (256x192) CPU depth + alpha rasterizer for FixB Free-Space Carving (< 30ms).
static void renderViewsDepthAlphaHalf(
    const Gaussians& g,
    const std::vector<const float*>& c2ws,
    const std::vector<const float*>& K_norms,
    float near_plane,
    float far_plane,
    int num_threads,
    int out_h,
    int out_w,
    std::vector<float>& out_depth,
    std::vector<float>& out_alpha) {
  const int V = int(c2ws.size());
  const int G = g.N;
  const int H = out_h, W = out_w;
  out_depth.assign(size_t(V) * H * W, 0.0f);
  out_alpha.assign(size_t(V) * H * W, 0.0f);

  constexpr int TILE = 16;
  const int tiles_x = (W + TILE - 1) / TILE;
  const int tiles_y = (H + TILE - 1) / TILE;
  const int num_tiles = tiles_x * tiles_y;
  constexpr float eps2d = 0.1f;

  struct ProjDA {
    float u, v, z;
    float con_x, con_y, con_z;
    float alpha_eff;
    int tx0, tx1, ty0, ty1;
  };

  std::vector<ProjDA> tmp(G);
  std::vector<uint8_t> valid(G);
  std::vector<ProjDA> proj;
  proj.reserve(G / 2);

  for (int vi = 0; vi < V; ++vi) {
    float M[16];
    invertSE3(c2ws[vi], M);
    const float fx = K_norms[vi][0] * W;
    const float fy = K_norms[vi][4] * H;
    const float cx = K_norms[vi][2] * W;
    const float cy = K_norms[vi][5] * H;
    const float R00 = M[0], R01 = M[1], R02 = M[2], tx = M[3];
    const float R10 = M[4], R11 = M[5], R12 = M[6], ty = M[7];
    const float R20 = M[8], R21 = M[9], R22 = M[10], tz = M[11];

    const float tan_fovx = 0.5f * float(W) / std::max(1.0f, fx);
    const float tan_fovy = 0.5f * float(H) / std::max(1.0f, fy);
    const float lim_x_pos = (W - cx) / std::max(1.0f, fx) + 0.3f * tan_fovx;
    const float lim_x_neg = cx / std::max(1.0f, fx) + 0.3f * tan_fovx;
    const float lim_y_pos = (H - cy) / std::max(1.0f, fy) + 0.3f * tan_fovy;
    const float lim_y_neg = cy / std::max(1.0f, fy) + 0.3f * tan_fovy;

    std::fill(valid.begin(), valid.end(), 0);
    parallelFor(G, num_threads, [&](int s, int e) {
      for (int i = s; i < e; ++i) {
        const float op = g.opacities[i];
        if (!(op > (1.0f / 255.0f))) continue;
        const float wx = g.means[size_t(i) * 3 + 0];
        const float wy = g.means[size_t(i) * 3 + 1];
        const float wz = g.means[size_t(i) * 3 + 2];
        const float z = R20 * wx + R21 * wy + R22 * wz + tz;
        if (z <= near_plane || z >= far_plane) continue;
        const float x = R00 * wx + R01 * wy + R02 * wz + tx;
        const float y = R10 * wx + R11 * wy + R12 * wz + ty;
        const float rz = 1.0f / z;
        const float u = fx * x * rz + cx;
        const float v = fy * y * rz + cy;

        const float* C = g.cov9.data() + size_t(i) * 9;
        const float c00 = C[0], c01 = C[1], c02 = C[2];
        const float c11 = C[4], c12 = C[5], c22 = C[8];
        const float t00 = R00 * c00 + R01 * c01 + R02 * c02;
        const float t01 = R00 * c01 + R01 * c11 + R02 * c12;
        const float t02 = R00 * c02 + R01 * c12 + R02 * c22;
        const float t10 = R10 * c00 + R11 * c01 + R12 * c02;
        const float t11 = R10 * c01 + R11 * c11 + R12 * c12;
        const float t12 = R10 * c02 + R11 * c12 + R12 * c22;
        const float t20 = R20 * c00 + R21 * c01 + R22 * c02;
        const float t21 = R20 * c01 + R21 * c11 + R22 * c12;
        const float t22 = R20 * c02 + R21 * c12 + R22 * c22;

        const float v00 = t00 * R00 + t01 * R01 + t02 * R02;
        const float v01 = t00 * R10 + t01 * R11 + t02 * R12;
        const float v02 = t00 * R20 + t01 * R21 + t02 * R22;
        const float v11 = t10 * R10 + t11 * R11 + t12 * R12;
        const float v12 = t10 * R20 + t11 * R21 + t12 * R22;
        const float v22 = t20 * R20 + t21 * R21 + t22 * R22;

        const float tx_c = z * std::min(lim_x_pos, std::max(-lim_x_neg, x * rz));
        const float ty_c = z * std::min(lim_y_pos, std::max(-lim_y_neg, y * rz));
        const float j00 = fx * rz, j02 = -fx * tx_c * rz * rz;
        const float j11 = fy * rz, j12 = -fy * ty_c * rz * rz;
        const float m00 = j00 * v00 + j02 * v02, m01 = j00 * v01 + j02 * v12, m02 = j00 * v02 + j02 * v22;
        const float m11 = j11 * v11 + j12 * v12, m12 = j11 * v12 + j12 * v22;

        const float s00_orig = m00 * j00 + m02 * j02;
        const float s01_orig = m01 * j11 + m02 * j12;
        const float s11_orig = m11 * j11 + m12 * j12;
        const float det_orig = std::max(0.0f, s00_orig * s11_orig - s01_orig * s01_orig);
        const float s00 = s00_orig + eps2d;
        const float s01 = s01_orig;
        const float s11 = s11_orig + eps2d;
        const float det = s00 * s11 - s01 * s01;
        if (det <= 1e-10f) continue;

        const float comp = std::sqrt(std::max(0.0f, det_orig / det));
        const float alpha_eff = op * comp;
        if (alpha_eff < (1.0f / 255.0f)) continue;

        const float mid = 0.5f * (s00 + s11);
        const float disc = std::sqrt(std::max(0.01f, mid * mid - det));
        const float lambda_max = mid + disc;
        const float ext_x = std::min(64.0f, std::ceil(3.33f * std::sqrt(std::max(1e-4f, s00))));
        const float ext_y = std::min(64.0f, std::ceil(3.33f * std::sqrt(std::max(1e-4f, s11))));
        const float rad = std::ceil(3.33f * std::sqrt(std::max(1e-4f, lambda_max)));
        if (rad > float(std::max(W, H))) continue;
        const float rx = std::min(rad, ext_x), ry = std::min(rad, ext_y);
        if (u + rx < 0.0f || u - rx >= float(W) || v + ry < 0.0f || v - ry >= float(H)) continue;

        const int tx0 = std::max(0, int(std::floor((u - rx) / TILE)));
        const int tx1 = std::min(tiles_x - 1, int(std::floor((u + rx) / TILE)));
        const int ty0 = std::max(0, int(std::floor((v - ry) / TILE)));
        const int ty1 = std::min(tiles_y - 1, int(std::floor((v + ry) / TILE)));
        if (tx0 > tx1 || ty0 > ty1) continue;

        const float inv_det = 1.0f / det;
        ProjDA p{};
        p.u = u; p.v = v; p.z = z;
        p.con_x = s11 * inv_det; p.con_y = -s01 * inv_det; p.con_z = s00 * inv_det;
        p.alpha_eff = alpha_eff;
        p.tx0 = tx0; p.tx1 = tx1; p.ty0 = ty0; p.ty1 = ty1;
        tmp[i] = p;
        valid[i] = 1;
      }
    });

    proj.clear();
    for (int i = 0; i < G; ++i) if (valid[i]) proj.push_back(tmp[i]);

    std::vector<std::vector<int>> bins(num_tiles);
    for (int pi = 0; pi < int(proj.size()); ++pi) {
      const auto& pr = proj[pi];
      for (int ty_i = pr.ty0; ty_i <= pr.ty1; ++ty_i) {
        for (int tx_i = pr.tx0; tx_i <= pr.tx1; ++tx_i) {
          bins[ty_i * tiles_x + tx_i].push_back(pi);
        }
      }
    }
    parallelFor(num_tiles, num_threads, [&](int s, int e) {
      constexpr size_t kCarveTileCap = 1536;
      for (int tid = s; tid < e; ++tid) {
        auto& bin = bins[tid];
        if (bin.size() > kCarveTileCap) {
          std::nth_element(bin.begin(), bin.begin() + kCarveTileCap, bin.end(),
                           [&](int a, int b) { return proj[a].z < proj[b].z; });
          bin.resize(kCarveTileCap);
        }
        if (bin.size() > 1) {
          std::sort(bin.begin(), bin.end(), [&](int a, int b) { return proj[a].z < proj[b].z; });
        }
      }
    });

    float* v_dep = out_depth.data() + size_t(vi) * H * W;
    float* v_alp = out_alpha.data() + size_t(vi) * H * W;
    parallelFor(num_tiles, num_threads, [&](int s, int e) {
      for (int tid = s; tid < e; ++tid) {
        const auto& bin = bins[tid];
        if (bin.empty()) continue;
        const int ty_i = tid / tiles_x;
        const int tx_i = tid % tiles_x;
        const int y_start = ty_i * TILE, y_end = std::min(H, y_start + TILE);
        const int x_start = tx_i * TILE, x_end = std::min(W, x_start + TILE);
        const int bn = int(bin.size());
        for (int y = y_start; y < y_end; ++y) {
          const float py = float(y) + 0.5f;
          for (int x = x_start; x < x_end; ++x) {
            const float px = float(x) + 0.5f;
            float T = 1.0f;
            float ad = 0.0f;
            for (int k = 0; k < bn; ++k) {
              const auto& pr = proj[bin[k]];
              const float dx = px - pr.u, dy = py - pr.v;
              const float power = -0.5f * (pr.con_x * dx * dx + 2.0f * pr.con_y * dx * dy + pr.con_z * dy * dy);
              if (power > 0.0f || power < -9.0f) continue;
              const float alpha = std::min(0.999f, pr.alpha_eff * std::exp(power));
              if (alpha < (1.0f / 255.0f)) continue;
              const float wt = T * alpha;
              ad += wt * pr.z;
              T *= (1.0f - alpha);
              if (T < 1e-4f) break;
            }
            const float acc = 1.0f - T;
            const int pidx = y * W + x;
            v_alp[pidx] = acc;
            v_dep[pidx] = (acc > 1e-4f) ? (ad / acc) : 0.0f;
          }
        }
      }
    });
  }
}

// ---------------------------------------------------------------------------
// Factored Group A + Group B (used by both runReSplat and FixAB live patches)
// ---------------------------------------------------------------------------
static bool runGroupAB(
    const Config& cfg,
    ResplatVulkan& vk,
    const std::vector<InputView>& views,
    std::vector<float>& ctx_rgb,
    Gaussians& out_g,
    std::vector<float>& rot_unnorm,
    std::vector<float>& op_raw,
    std::vector<float>& state,
    StageProfile& prof) {
  const int V = int(views.size());
  if (V < 3) {
    logMsg(cfg, "[ERR] ReSplat Group A+B requires at least 3 input views");
    return false;
  }

  constexpr int IMG_PIX = kImgH * kImgW;
  constexpr int VIT_PIX = kVitH * kVitW;
  constexpr int LAT_PIX = kLatH * kLatW;
  constexpr int H8_PIX = kH8 * kW8;
  constexpr int H32_PIX = kH32 * kW32;
  constexpr int MV_PIX = kHmv * kWmv;
  constexpr int M_PIX = (kVitH / 14) * (kVitW / 14);  // 36 * 27 = 972

  // Compute top-2 nearest neighbor view indices by Euclidean camera center distance
  std::vector<std::array<int, 2>> nn2(V);
  for (int i = 0; i < V; ++i) {
    std::vector<std::pair<float, int>> ds;
    ds.reserve(V);
    for (int j = 0; j < V; ++j) {
      if (i == j) continue;
      const float dx = views[i].c2w[3] - views[j].c2w[3];
      const float dy = views[i].c2w[7] - views[j].c2w[7];
      const float dz = views[i].c2w[11] - views[j].c2w[11];
      ds.push_back({dx * dx + dy * dy + dz * dz, j});
    }
    std::sort(ds.begin(), ds.end());
    nn2[i] = {ds[0].second, ds[1].second};
  }

  // Convert input RGB uint8 -> float [0, 1] and ImageNet-normalized float
  ctx_rgb.resize(size_t(V) * IMG_PIX * 3);
  std::vector<float> img_norm(size_t(V) * IMG_PIX * 3);
  constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
  constexpr float kInvStd[3] = {1.0f / 0.229f, 1.0f / 0.224f, 1.0f / 0.225f};
  for (int vi = 0; vi < V; ++vi) {
    const uint8_t* src = views[vi].rgb_u8;
    float* r_dst = ctx_rgb.data() + size_t(vi) * IMG_PIX * 3;
    float* n_dst = img_norm.data() + size_t(vi) * IMG_PIX * 3;
    for (int i = 0; i < IMG_PIX; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float v = float(src[i * 3 + c]) * (1.0f / 255.0f);
        r_dst[i * 3 + c] = v;
        n_dst[i * 3 + c] = (v - kMean[c]) * kInvStd[c];
      }
    }
  }

  // =========================================================================
  // GROUP A: depth_predictor
  // =========================================================================
  if (!reportProgress(cfg, "ReSplat: Depth backbone & DINOv2", 0.05f)) return false;
  const auto t_a = Clock::now();
  std::vector<float> f2s(size_t(V) * (kImgH / 2) * (kImgW / 2) * 64);
  std::vector<float> f4s(size_t(V) * LAT_PIX * 96);
  std::vector<float> f8s(size_t(V) * H8_PIX * 128);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_backbone")) return false;
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{img_norm.data() + size_t(vi) * IMG_PIX * 3, size_t(IMG_PIX) * 3}},
              {{f2s.data() + size_t(vi) * (kImgH / 2) * (kImgW / 2) * 64, size_t(kImgH / 2) * (kImgW / 2) * 64},
               {f4s.data() + size_t(vi) * LAT_PIX * 96, size_t(LAT_PIX) * 96},
               {f8s.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128}})) return false;
    }
    prof.models.push_back(m.timing());
  }

  std::vector<float> ms[4];
  for (int k = 0; k < 4; ++k) ms[k].resize(size_t(V) * M_PIX * 384);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_dinov2")) return false;
    std::vector<float> vit_in(size_t(VIT_PIX) * 3);
    for (int vi = 0; vi < V; ++vi) {
      resizeBilinearAlignCorners(img_norm.data() + size_t(vi) * IMG_PIX * 3,
                                 kImgH, kImgW, 3, vit_in.data(), kVitH, kVitW);
      if (!m.invoke(
              {{vit_in.data(), size_t(VIT_PIX) * 3}},
              {{ms[0].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[1].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[2].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[3].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  img_norm.clear();
  img_norm.shrink_to_fit();

  // Multi-view Swin transformer (6 layers, top-2 neighbors)
  if (!reportProgress(cfg, "ReSplat: Multi-view depth matching", 0.16f)) return false;
  const std::vector<float> pos_emb = makePosEmb2x2();
  const std::vector<float> win_ids = makeWinIds();
  std::vector<float> mv_feats(size_t(V) * H8_PIX * 128);
  for (int vi = 0; vi < V; ++vi) {
    const float* s = f8s.data() + size_t(vi) * H8_PIX * 128;
    float* d = mv_feats.data() + size_t(vi) * H8_PIX * 128;
    for (int i = 0; i < H8_PIX * 128; ++i) d[i] = s[i] + pos_emb[i];
  }
  {
    std::vector<float> mv_next(size_t(V) * H8_PIX * 128);
    std::vector<float> nbr_buf(size_t(2) * H8_PIX * 128);
    for (int li = 0; li < 6; ++li) {
      TflSubModel m;
      if (!m.open(cfg, "rs_mv_trans_" + std::to_string(li))) return false;
      for (int vi = 0; vi < V; ++vi) {
        std::memcpy(nbr_buf.data(), mv_feats.data() + size_t(nn2[vi][0]) * H8_PIX * 128, H8_PIX * 128 * sizeof(float));
        std::memcpy(nbr_buf.data() + H8_PIX * 128, mv_feats.data() + size_t(nn2[vi][1]) * H8_PIX * 128, H8_PIX * 128 * sizeof(float));
        std::vector<std::pair<const float*, size_t>> ins = {
            {mv_feats.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
            {nbr_buf.data(), size_t(2) * H8_PIX * 128},
        };
        if (li % 2 == 1) ins.push_back({win_ids.data(), win_ids.size()});
        if (!m.invoke(ins, {{mv_next.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128}})) return false;
      }
      prof.models.push_back(m.timing());
      mv_feats.swap(mv_next);
    }
  }

  // Cost volume (128 log-depth planes)
  float log_depths[128];
  const float log_near = std::log(cfg.near_plane);
  const float log_far = std::log(cfg.far_plane);
  for (int d = 0; d < 128; ++d) {
    log_depths[d] = log_near + (log_far - log_near) * (float(d) / 127.0f);
  }
  std::vector<float> cv;
  {
    const auto t_cv = Clock::now();
    buildCostVolume(mv_feats, views, nn2, log_depths, cfg.num_threads, cv);
    prof.cost_vol_ms += elapsedMs(t_cv);
  }

  // Split Cost UNet (enc -> SDPA -> mid -> SDPA -> dec0 -> SDPA -> dec1)
  std::vector<float> res_skip(size_t(V) * H8_PIX * 128);
  std::vector<float> h0(size_t(V) * H8_PIX * 128);
  std::vector<float> h1(size_t(V) * H8_PIX * 128);
  std::vector<float> h2(size_t(V) * (kH8 / 2) * (kW8 / 2) * 128);
  std::vector<float> h3(size_t(V) * (kH8 / 2) * (kW8 / 2) * 128);
  std::vector<float> h4(size_t(V) * H32_PIX * 128);
  std::vector<float> h5_pre(size_t(V) * H32_PIX * 128);
  std::vector<float> unet_qkv(size_t(V) * H32_PIX * 3 * 4 * 32);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_unet_enc")) return false;
    std::vector<float> mono18(size_t(H8_PIX) * 384);
    std::vector<float> unet_in(size_t(H8_PIX) * 768);
    for (int vi = 0; vi < V; ++vi) {
      resizeBilinearAlignCorners(ms[3].data() + size_t(vi) * M_PIX * 384,
                                 kVitH / 14, kVitW / 14, 384, mono18.data(), kH8, kW8);
      const float* cvp = cv.data() + size_t(vi) * H8_PIX * 128;
      const float* f8p = f8s.data() + size_t(vi) * H8_PIX * 128;
      const float* mvp = mv_feats.data() + size_t(vi) * H8_PIX * 128;
      for (int p = 0; p < H8_PIX; ++p) {
        float* d = unet_in.data() + size_t(p) * 768;
        std::memcpy(d + 0, cvp + p * 128, 128 * sizeof(float));
        std::memcpy(d + 128, f8p + p * 128, 128 * sizeof(float));
        std::memcpy(d + 256, mvp + p * 128, 128 * sizeof(float));
        std::memcpy(d + 384, mono18.data() + p * 384, 384 * sizeof(float));
      }
      if (!m.invoke(
              {{unet_in.data(), size_t(H8_PIX) * 768}},
              {{res_skip.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {h0.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {h1.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {h2.data() + size_t(vi) * (kH8 / 2) * (kW8 / 2) * 128, size_t(kH8 / 2) * (kW8 / 2) * 128},
               {h3.data() + size_t(vi) * (kH8 / 2) * (kW8 / 2) * 128, size_t(kH8 / 2) * (kW8 / 2) * 128},
               {h4.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {h5_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_qkv.data() + size_t(vi) * H32_PIX * 384, size_t(H32_PIX) * 384}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  cv.clear(); cv.shrink_to_fit();

  std::vector<float> unet_attn;
  {
    const auto ts = Clock::now();
    tiledFlashSdpa(unet_qkv, V, H32_PIX, 4, 32, cfg.num_threads, unet_attn, &vk);
    prof.sdpa_ms += elapsedMs(ts);
  }
  std::vector<float> o0_pre(size_t(V) * H32_PIX * 128);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_unet_mid")) return false;
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{h5_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_attn.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128}},
              {{o0_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_qkv.data() + size_t(vi) * H32_PIX * 384, size_t(H32_PIX) * 384}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  h5_pre.clear(); h5_pre.shrink_to_fit();
  {
    const auto ts = Clock::now();
    tiledFlashSdpa(unet_qkv, V, H32_PIX, 4, 32, cfg.num_threads, unet_attn, &vk);
    prof.sdpa_ms += elapsedMs(ts);
  }
  std::vector<float> o1_pre(size_t(V) * H32_PIX * 128);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_unet_dec0")) return false;
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{o0_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_attn.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {h4.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128}},
              {{o1_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_qkv.data() + size_t(vi) * H32_PIX * 384, size_t(H32_PIX) * 384}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  o0_pre.clear(); o0_pre.shrink_to_fit();
  h4.clear(); h4.shrink_to_fit();
  {
    const auto ts = Clock::now();
    tiledFlashSdpa(unet_qkv, V, H32_PIX, 4, 32, cfg.num_threads, unet_attn, &vk);
    prof.sdpa_ms += elapsedMs(ts);
  }
  unet_qkv.clear(); unet_qkv.shrink_to_fit();

  std::vector<float> coarse_log_d(size_t(V) * H8_PIX);
  std::vector<float> max_prob(size_t(V) * H8_PIX);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_unet_dec1")) return false;
    std::vector<float> prob_v(size_t(H8_PIX) * 128);
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{o1_pre.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {unet_attn.data() + size_t(vi) * H32_PIX * 128, size_t(H32_PIX) * 128},
               {h3.data() + size_t(vi) * (kH8 / 2) * (kW8 / 2) * 128, size_t(kH8 / 2) * (kW8 / 2) * 128},
               {h2.data() + size_t(vi) * (kH8 / 2) * (kW8 / 2) * 128, size_t(kH8 / 2) * (kW8 / 2) * 128},
               {h1.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {h0.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {res_skip.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128}},
              {{prob_v.data(), size_t(H8_PIX) * 128}})) return false;
      float* cd = coarse_log_d.data() + size_t(vi) * H8_PIX;
      float* mp = max_prob.data() + size_t(vi) * H8_PIX;
      for (int p = 0; p < H8_PIX; ++p) {
        const float* pr = prob_v.data() + p * 128;
        float e_d = 0.0f, m_p = pr[0];
        for (int d = 0; d < 128; ++d) {
          e_d += pr[d] * log_depths[d];
          if (pr[d] > m_p) m_p = pr[d];
        }
        cd[p] = e_d;
        mp[p] = m_p;
      }
    }
    prof.models.push_back(m.timing());
  }
  o1_pre.clear(); h3.clear(); h2.clear(); h1.clear(); h0.clear(); res_skip.clear(); unet_attn.clear();
  o1_pre.shrink_to_fit(); h3.shrink_to_fit(); h2.shrink_to_fit(); h1.shrink_to_fit(); h0.shrink_to_fit(); res_skip.shrink_to_fit();

  // DPT depth upsampler -> lat_ds [V, 128, 96]
  std::vector<float> lat_ds(size_t(V) * LAT_PIX);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_dpt_upsampler")) return false;
    std::vector<float> full_d_tmp(IMG_PIX);
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{ms[0].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[1].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[2].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[3].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {f2s.data() + size_t(vi) * (kImgH / 2) * (kImgW / 2) * 64, size_t(kImgH / 2) * (kImgW / 2) * 64},
               {f4s.data() + size_t(vi) * LAT_PIX * 96, size_t(LAT_PIX) * 96},
               {f8s.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {mv_feats.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {coarse_log_d.data() + size_t(vi) * H8_PIX, size_t(H8_PIX)}},
              {{full_d_tmp.data(), size_t(IMG_PIX)},
               {lat_ds.data() + size_t(vi) * LAT_PIX, size_t(LAT_PIX)}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  coarse_log_d.clear(); coarse_log_d.shrink_to_fit();
  prof.group_a_ms = elapsedMs(t_a);
  logMsg(cfg, "[Stage A] depth_predictor done in " + std::to_string(int(prof.group_a_ms)) + " ms (RSS=" + std::to_string(readVmHwmKb() / 1024) + " MB)");

  // =========================================================================
  // GROUP B: init Gaussians (rs_init_prep + 6x PT/MV + head)
  // =========================================================================
  if (!reportProgress(cfg, "ReSplat: Initializing 3D Gaussians", 0.30f)) return false;
  const auto t_b = Clock::now();
  const int N = V * LAT_PIX;
  std::vector<float> tmp_feats(size_t(N) * 256);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_init_prep")) return false;
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{ctx_rgb.data() + size_t(vi) * IMG_PIX * 3, size_t(IMG_PIX) * 3},
               {ms[0].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[1].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[2].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {ms[3].data() + size_t(vi) * M_PIX * 384, size_t(M_PIX) * 384},
               {f2s.data() + size_t(vi) * (kImgH / 2) * (kImgW / 2) * 64, size_t(kImgH / 2) * (kImgW / 2) * 64},
               {f4s.data() + size_t(vi) * LAT_PIX * 96, size_t(LAT_PIX) * 96},
               {f8s.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {mv_feats.data() + size_t(vi) * H8_PIX * 128, size_t(H8_PIX) * 128},
               {lat_ds.data() + size_t(vi) * LAT_PIX, size_t(LAT_PIX)},
               {max_prob.data() + size_t(vi) * H8_PIX, size_t(H8_PIX)}},
              {{tmp_feats.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256}})) return false;
    }
    prof.models.push_back(m.timing());
  }
  // Free ALL Group A feature buffers immediately to keep peak RSS low!
  for (int k = 0; k < 4; ++k) { ms[k].clear(); ms[k].shrink_to_fit(); }
  f2s.clear(); f2s.shrink_to_fit();
  f4s.clear(); f4s.shrink_to_fit();
  f8s.clear(); f8s.shrink_to_fit();
  mv_feats.clear(); mv_feats.shrink_to_fit();
  max_prob.clear(); max_prob.shrink_to_fit();

  // Unproject latent points & build exact KD-tree (k=16)
  std::vector<float> pts_init(size_t(N) * 3);
  for (int vi = 0; vi < V; ++vi) {
    float Kinv[9];
    invert3x3(views[vi].K_norm, Kinv);
    const float* M = views[vi].c2w;
    for (int y = 0; y < kLatH; ++y) {
      const float ny = (float(y) + 0.5f) / float(kLatH);
      for (int x = 0; x < kLatW; ++x) {
        const float nx = (float(x) + 0.5f) / float(kLatW);
        float dx = Kinv[0] * nx + Kinv[1] * ny + Kinv[2];
        float dy = Kinv[3] * nx + Kinv[4] * ny + Kinv[5];
        float dz = Kinv[6] * nx + Kinv[7] * ny + Kinv[8];
        dx /= dz; dy /= dz; dz = 1.0f;
        const float wx = M[0] * dx + M[1] * dy + M[2] * dz;
        const float wy = M[4] * dx + M[5] * dy + M[6] * dz;
        const float wz = M[8] * dx + M[9] * dy + M[10] * dz;
        const int idx = vi * LAT_PIX + y * kLatW + x;
        const float dep = lat_ds[idx];
        pts_init[size_t(idx) * 3 + 0] = M[3] + wx * dep;
        pts_init[size_t(idx) * 3 + 1] = M[7] + wy * dep;
        pts_init[size_t(idx) * 3 + 2] = M[11] + wz * dep;
      }
    }
  }
  std::vector<int> knn16;
  {
    const auto tk = Clock::now();
    computeKnnGraph(pts_init.data(), N, 16, cfg.num_threads, knn16);
    prof.kdtree_ms += elapsedMs(tk);
  }
  pts_init.clear(); pts_init.shrink_to_fit();

  std::vector<float> x = tmp_feats;
  std::vector<float> qkv_knn(size_t(N) * 192);
  {
    TflSubModel m;
    if (!m.open(cfg, "rs_pt_qkv0")) return false;
    for (int vi = 0; vi < V; ++vi) {
      if (!m.invoke(
              {{x.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256}},
              {{qkv_knn.data() + size_t(vi) * LAT_PIX * 192, size_t(LAT_PIX) * 192}})) return false;
    }
    prof.models.push_back(m.timing());
  }

  std::vector<float> knn_out;
  std::vector<float> x_res(size_t(N) * 256);
  std::vector<float> mv_x(size_t(V) * MV_PIX * 256);
  std::vector<float> mv_qkv(size_t(V) * MV_PIX * 3 * 4 * 64);
  std::vector<float> mv_attn;
  std::vector<float> raw_g(size_t(N) * 58);
  state.resize(size_t(N) * 512);

  for (int bi = 0; bi < 6; ++bi) {
    {
      const auto tka = Clock::now();
      knnAttention(qkv_knn, knn16, N, 16, cfg.num_threads, knn_out);
      prof.knn_attn_ms += elapsedMs(tka);
    }
    {
      TflSubModel m;
      if (!m.open(cfg, "rs_pt_pre_" + std::to_string(bi))) return false;
      for (int vi = 0; vi < V; ++vi) {
        if (!m.invoke(
                {{x.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                 {knn_out.data() + size_t(vi) * LAT_PIX * 64, size_t(LAT_PIX) * 64}},
                {{x_res.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                 {mv_x.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                 {mv_qkv.data() + size_t(vi) * MV_PIX * 768, size_t(MV_PIX) * 768}})) return false;
      }
      prof.models.push_back(m.timing());
    }
    {
      const auto ts = Clock::now();
      tiledFlashSdpa(mv_qkv, V, MV_PIX, 4, 64, cfg.num_threads, mv_attn, &vk);
      prof.sdpa_ms += elapsedMs(ts);
    }
    {
      TflSubModel m;
      if (!m.open(cfg, "rs_pt_post_" + std::to_string(bi))) return false;
      for (int vi = 0; vi < V; ++vi) {
        if (bi < 5) {
          if (!m.invoke(
                  {{x_res.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                   {mv_x.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                   {mv_attn.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256}},
                  {{x.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                   {qkv_knn.data() + size_t(vi) * LAT_PIX * 192, size_t(LAT_PIX) * 192}})) return false;
        } else {
          if (!m.invoke(
                  {{x_res.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                   {mv_x.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                   {mv_attn.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                   {tmp_feats.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256}},
                  {{raw_g.data() + size_t(vi) * LAT_PIX * 58, size_t(LAT_PIX) * 58},
                   {state.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512}})) return false;
        }
      }
      prof.models.push_back(m.timing());
    }
  }
  // Free Group B scratch
  tmp_feats.clear(); tmp_feats.shrink_to_fit();
  x.clear(); x.shrink_to_fit();
  x_res.clear(); x_res.shrink_to_fit();
  knn16.clear(); knn16.shrink_to_fit();

  // Decode initial Gaussians
  out_g.V = V;
  out_g.N = N;
  out_g.pose_scale = cfg.pose_scale;
  out_g.means.resize(size_t(N) * 3);
  out_g.scales.resize(size_t(N) * 3);
  out_g.rots_xyzw.resize(size_t(N) * 4);
  out_g.opacities.resize(N);
  out_g.sh_c16.resize(size_t(N) * 48);
  out_g.view_c2w.resize(size_t(V) * 16);
  for (int vi = 0; vi < V; ++vi) {
    std::memcpy(out_g.view_c2w.data() + vi * 16, views[vi].c2w, 16 * sizeof(float));
  }
  rot_unnorm.resize(size_t(N) * 4);
  op_raw.resize(N);

  for (int vi = 0; vi < V; ++vi) {
    float Kinv[9];
    invert3x3(views[vi].K_norm, Kinv);
    const float* M = views[vi].c2w;
    const float* img = ctx_rgb.data() + size_t(vi) * IMG_PIX * 3;
    for (int y = 0; y < kLatH; ++y) {
      for (int x_i = 0; x_i < kLatW; ++x_i) {
        const int idx = vi * LAT_PIX + y * kLatW + x_i;
        const float* rg = raw_g.data() + size_t(idx) * 58;

        // Rotation unnorm & normalized
        float r0 = rg[0], r1 = rg[1], r2 = rg[2], r3 = rg[3];
        rot_unnorm[size_t(idx) * 4 + 0] = r0;
        rot_unnorm[size_t(idx) * 4 + 1] = r1;
        rot_unnorm[size_t(idx) * 4 + 2] = r2;
        rot_unnorm[size_t(idx) * 4 + 3] = r3;
        const float rn = std::sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) + 1e-8f;
        out_g.rots_xyzw[size_t(idx) * 4 + 0] = r0 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 1] = r1 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 2] = r2 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 3] = r3 / rn;

        // Scales: clamp(softplus(s - 4.0), 1e-6, 1.0)
        for (int c = 0; c < 3; ++c) {
          const float s_in = rg[4 + c] - 4.0f;
          const float sp = (s_in > 20.0f) ? s_in : std::log1p(std::exp(std::max(-80.0f, s_in)));
          out_g.scales[size_t(idx) * 3 + c] = std::min(1.0f, std::max(1e-6f, sp));
        }

        // Opacity + logit(clamp(op, 1e-6, 1-1e-6))
        const float op = 1.0f / (1.0f + std::exp(-std::max(-40.0f, std::min(40.0f, rg[7]))));
        out_g.opacities[idx] = op;
        const float oc = std::min(1.0f - 1e-6f, std::max(1e-6f, op));
        op_raw[idx] = std::log(oc / (1.0f - oc));

        // Subpixel xy offset -> unprojected 3D mean
        const float ox = 1.0f / (1.0f + std::exp(-std::max(-40.0f, std::min(40.0f, rg[8]))));
        const float oy = 1.0f / (1.0f + std::exp(-std::max(-40.0f, std::min(40.0f, rg[9]))));
        const float nx = (float(x_i) + 0.5f + (ox - 0.5f)) / float(kLatW);
        const float ny = (float(y) + 0.5f + (oy - 0.5f)) / float(kLatH);
        float dx = Kinv[0] * nx + Kinv[1] * ny + Kinv[2];
        float dy = Kinv[3] * nx + Kinv[4] * ny + Kinv[5];
        float dz = Kinv[6] * nx + Kinv[7] * ny + Kinv[8];
        dx /= dz; dy /= dz; dz = 1.0f;
        const float wx = M[0] * dx + M[1] * dy + M[2] * dz;
        const float wy = M[4] * dx + M[5] * dy + M[6] * dz;
        const float wz = M[8] * dx + M[9] * dy + M[10] * dz;
        const float dep = lat_ds[idx];
        out_g.means[size_t(idx) * 3 + 0] = M[3] + wx * dep;
        out_g.means[size_t(idx) * 3 + 1] = M[7] + wy * dep;
        out_g.means[size_t(idx) * 3 + 2] = M[11] + wz * dep;

        // 4x4 area-averaged RGB for DC SH initialization
        float rgb_avg[3] = {0.0f, 0.0f, 0.0f};
        for (int dy4 = 0; dy4 < 4; ++dy4) {
          for (int dx4 = 0; dx4 < 4; ++dx4) {
            const float* p = img + ((y * 4 + dy4) * kImgW + (x_i * 4 + dx4)) * 3;
            rgb_avg[0] += p[0]; rgb_avg[1] += p[1]; rgb_avg[2] += p[2];
          }
        }
        float* sh_dst = out_g.sh_c16.data() + size_t(idx) * 48;
        std::memcpy(sh_dst, rg + 10, 48 * sizeof(float));
        sh_dst[0] += (rgb_avg[0] * (1.0f / 16.0f) - 0.5f) / kC0;
        sh_dst[16] += (rgb_avg[1] * (1.0f / 16.0f) - 0.5f) / kC0;
        sh_dst[32] += (rgb_avg[2] * (1.0f / 16.0f) - 0.5f) / kC0;
      }
    }
  }
  raw_g.clear(); raw_g.shrink_to_fit();
  lat_ds.clear(); lat_ds.shrink_to_fit();
  buildWorldCov9(V, LAT_PIX, out_g.scales, out_g.rots_xyzw, out_g.view_c2w, cfg.num_threads, out_g.cov9);
  prof.group_b_ms = elapsedMs(t_b);
  logMsg(cfg, "[Stage B] init Gaussians done in " + std::to_string(int(prof.group_b_ms)) + " ms (N=" + std::to_string(N) + ", RSS=" + std::to_string(readVmHwmKb() / 1024) + " MB)");
  return true;
}

// ---------------------------------------------------------------------------
// Factored Group C: Recurrent Refinement (supports optional frozen background
// Gaussians for O(1) Local-Window live patch fusion!)
// ---------------------------------------------------------------------------
static bool runGroupCLocal(
    const Config& cfg,
    ResplatVulkan& vk,
    const std::vector<InputView>& views,
    const std::vector<float>& ctx_rgb,
    const Gaussians* frozen_g,
    Gaussians& out_g,
    std::vector<float>& rot_unnorm,
    std::vector<float>& op_raw,
    std::vector<float>& state,
    StageProfile& prof,
    const std::function<void(int, const Gaussians&)>& step_cb) {
  if (cfg.num_refine <= 0) return true;
  const int V = int(views.size());
  constexpr int IMG_PIX = kImgH * kImgW;
  constexpr int LAT_PIX = kLatH * kLatW;
  constexpr int MV_PIX = kHmv * kWmv;
  const int N = V * LAT_PIX;

  const auto t_c = Clock::now();
  std::vector<const float*> ctx_c2w_ptrs(V), ctx_K_ptrs(V);
  for (int vi = 0; vi < V; ++vi) {
    ctx_c2w_ptrs[vi] = views[vi].c2w;
    ctx_K_ptrs[vi] = views[vi].K_norm;
  }

  auto renderScene = [&](std::vector<float>& out_ren) {
    const auto tr = Clock::now();
    if (frozen_g && frozen_g->N > 0) {
      Gaussians comb = concatGaussians(*frozen_g, out_g);
      renderViewsImpl(comb, ctx_c2w_ptrs, ctx_K_ptrs, cfg.near_plane, cfg.far_plane, cfg.num_threads, out_ren, &vk);
    } else {
      renderViewsImpl(out_g, ctx_c2w_ptrs, ctx_K_ptrs, cfg.near_plane, cfg.far_plane, cfg.num_threads, out_ren, &vk);
    }
    prof.render_ms += elapsedMs(tr);
  };

  std::vector<float> mv_x(size_t(V) * MV_PIX * 256);
  std::vector<float> mv_qkv(size_t(V) * MV_PIX * 3 * 4 * 64);
  std::vector<float> mv_attn;
  std::vector<float> qkv_knn(size_t(N) * 192);
  std::vector<float> knn_out;

  // Render initial input views for r=1 error computation
  std::vector<float> in_ren;
  renderScene(in_ren);

  // On first cold run, compile & cache each Group C model one at a time so QNN compiler arenas
    // never stack simultaneously in RAM (keeps cold peak RSS ~1.0 GB instead of ~3.5 GB!).
    if (cfg.use_qnn_htp && !cfg.qnn_cache_dir.empty()) {
      const std::string warm_stamp = cfg.qnn_cache_dir + "/.rs_v2_gc_warm";
      struct stat st {};
      if (stat(warm_stamp.c_str(), &st) != 0) {
        const char* gc_names[7] = {
            "rs_upd_resnet", "rs_upd_err_pre", "rs_upd_err_post_in",
            "rs_upd_blk_0", "rs_upd_blk_1", "rs_upd_blk_2", "rs_upd_final"};
        for (const char* nm : gc_names) {
          TflSubModel tmp_m;
          tmp_m.open(cfg, nm);
        }
        std::ofstream f(warm_stamp);
        f << "1\n";
      }
    }

    // Load all 7 compact Group C models from cache (28.7 MB total) once across all refine iterations!
    TflSubModel m_rn, m_ep, m_epi, m_ub[3], m_uf;
    if (!m_rn.open(cfg, "rs_upd_resnet")) return false;
    if (!m_ep.open(cfg, "rs_upd_err_pre")) return false;
    if (!m_epi.open(cfg, "rs_upd_err_post_in")) return false;
    for (int bi = 0; bi < 3; ++bi) {
      if (!m_ub[bi].open(cfg, "rs_upd_blk_" + std::to_string(bi))) return false;
    }
    if (!m_uf.open(cfg, "rs_upd_final")) return false;

    // Extract GT ResNet features once
    std::vector<float> gt_rn(size_t(N) * 256);
    for (int vi = 0; vi < V; ++vi) {
      if (!m_rn.invoke(
              {{ctx_rgb.data() + size_t(vi) * IMG_PIX * 3, size_t(IMG_PIX) * 3}},
              {{gt_rn.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256}})) return false;
    }

    std::vector<float> ren_rn(size_t(N) * 256);
    std::vector<float> feat_err(size_t(N) * 256);
    std::vector<float> rgb_err(size_t(V) * IMG_PIX * 3);
    std::vector<float> eb(size_t(N) * 256);
    std::vector<float> prev_g(size_t(N) * 59);
    std::vector<float> ux(size_t(N) * 512);
    std::vector<float> next_state(size_t(N) * 512);
    std::vector<float> dg(size_t(N) * 59);
    std::vector<int> knn8;

    for (int ri = 1; ri <= cfg.num_refine; ++ri) {
      const float r_frac = 0.55f + 0.40f * (float(ri - 1) / float(std::max(1, cfg.num_refine)));
      if (!reportProgress(cfg, "ReSplat: Refining pass " + std::to_string(ri) + "/" + std::to_string(cfg.num_refine), r_frac)) {
        return false;
      }
      const auto t_step = Clock::now();
      for (int vi = 0; vi < V; ++vi) {
        if (!m_rn.invoke(
                {{in_ren.data() + size_t(vi) * IMG_PIX * 3, size_t(IMG_PIX) * 3}},
                {{ren_rn.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256}})) return false;
      }
      for (size_t i = 0; i < feat_err.size(); ++i) feat_err[i] = ren_rn[i] - gt_rn[i];
      for (size_t i = 0; i < rgb_err.size(); ++i) rgb_err[i] = in_ren[i] - ctx_rgb[i];

      for (int vi = 0; vi < V; ++vi) {
        if (!m_ep.invoke(
                {{feat_err.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                 {rgb_err.data() + size_t(vi) * IMG_PIX * 3, size_t(IMG_PIX) * 3}},
                {{eb.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                 {mv_x.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                 {mv_qkv.data() + size_t(vi) * MV_PIX * 768, size_t(MV_PIX) * 768}})) return false;
      }
      {
        const auto ts = Clock::now();
        tiledFlashSdpa(mv_qkv, V, MV_PIX, 4, 64, cfg.num_threads, mv_attn, &vk);
        prof.sdpa_ms += elapsedMs(ts);
      }

      // Pack prev_g [N, 59]
      for (int idx = 0; idx < N; ++idx) {
        float* pg = prev_g.data() + size_t(idx) * 59;
        std::memcpy(pg + 0, out_g.means.data() + size_t(idx) * 3, 3 * sizeof(float));
        std::memcpy(pg + 3, out_g.scales.data() + size_t(idx) * 3, 3 * sizeof(float));
        std::memcpy(pg + 6, rot_unnorm.data() + size_t(idx) * 4, 4 * sizeof(float));
        pg[10] = op_raw[idx];
        std::memcpy(pg + 11, out_g.sh_c16.data() + size_t(idx) * 48, 48 * sizeof(float));
      }
      for (int vi = 0; vi < V; ++vi) {
        if (!m_epi.invoke(
                {{eb.data() + size_t(vi) * LAT_PIX * 256, size_t(LAT_PIX) * 256},
                 {mv_x.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                 {mv_attn.data() + size_t(vi) * MV_PIX * 256, size_t(MV_PIX) * 256},
                 {prev_g.data() + size_t(vi) * LAT_PIX * 59, size_t(LAT_PIX) * 59},
                 {state.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512}},
                {{ux.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512},
                 {qkv_knn.data() + size_t(vi) * LAT_PIX * 192, size_t(LAT_PIX) * 192}})) return false;
      }

      {
        const auto tk = Clock::now();
        computeKnnGraph(out_g.means.data(), N, 8, cfg.num_threads, knn8);
        prof.kdtree_ms += elapsedMs(tk);
      }
      for (int bi = 0; bi < 3; ++bi) {
        {
          const auto tka = Clock::now();
          knnAttention(qkv_knn, knn8, N, 8, cfg.num_threads, knn_out);
          prof.knn_attn_ms += elapsedMs(tka);
        }
        for (int vi = 0; vi < V; ++vi) {
          if (!m_ub[bi].invoke(
                  {{ux.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512},
                   {knn_out.data() + size_t(vi) * LAT_PIX * 64, size_t(LAT_PIX) * 64}},
                  {{ux.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512},
                   {qkv_knn.data() + size_t(vi) * LAT_PIX * 192, size_t(LAT_PIX) * 192}})) return false;
        }
      }
      {
        const auto tka = Clock::now();
        knnAttention(qkv_knn, knn8, N, 8, cfg.num_threads, knn_out);
        prof.knn_attn_ms += elapsedMs(tka);
      }
      for (int vi = 0; vi < V; ++vi) {
        if (!m_uf.invoke(
                {{ux.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512},
                 {knn_out.data() + size_t(vi) * LAT_PIX * 64, size_t(LAT_PIX) * 64},
                 {state.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512}},
                {{next_state.data() + size_t(vi) * LAT_PIX * 512, size_t(LAT_PIX) * 512},
                 {dg.data() + size_t(vi) * LAT_PIX * 59, size_t(LAT_PIX) * 59}})) return false;
      }
      state.swap(next_state);

      // Apply delta_g update
      for (int idx = 0; idx < N; ++idx) {
        const float* d = dg.data() + size_t(idx) * 59;
        out_g.means[size_t(idx) * 3 + 0] += d[0];
        out_g.means[size_t(idx) * 3 + 1] += d[1];
        out_g.means[size_t(idx) * 3 + 2] += d[2];
        out_g.scales[size_t(idx) * 3 + 0] = std::max(1e-6f, out_g.scales[size_t(idx) * 3 + 0] + d[3]);
        out_g.scales[size_t(idx) * 3 + 1] = std::max(1e-6f, out_g.scales[size_t(idx) * 3 + 1] + d[4]);
        out_g.scales[size_t(idx) * 3 + 2] = std::max(1e-6f, out_g.scales[size_t(idx) * 3 + 2] + d[5]);
        float r0 = rot_unnorm[size_t(idx) * 4 + 0] + d[6];
        float r1 = rot_unnorm[size_t(idx) * 4 + 1] + d[7];
        float r2 = rot_unnorm[size_t(idx) * 4 + 2] + d[8];
        float r3 = rot_unnorm[size_t(idx) * 4 + 3] + d[9];
        rot_unnorm[size_t(idx) * 4 + 0] = r0;
        rot_unnorm[size_t(idx) * 4 + 1] = r1;
        rot_unnorm[size_t(idx) * 4 + 2] = r2;
        rot_unnorm[size_t(idx) * 4 + 3] = r3;
        const float rn = std::sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) + 1e-8f;
        out_g.rots_xyzw[size_t(idx) * 4 + 0] = r0 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 1] = r1 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 2] = r2 / rn;
        out_g.rots_xyzw[size_t(idx) * 4 + 3] = r3 / rn;
        op_raw[idx] += d[10];
        out_g.opacities[idx] = 1.0f / (1.0f + std::exp(-std::max(-40.0f, std::min(40.0f, op_raw[idx]))));
        float* sh = out_g.sh_c16.data() + size_t(idx) * 48;
        for (int k = 0; k < 48; ++k) sh[k] += d[11 + k];
      }
      buildWorldCov9(V, LAT_PIX, out_g.scales, out_g.rots_xyzw, out_g.view_c2w, cfg.num_threads, out_g.cov9);

      if (ri < cfg.num_refine) {
        renderScene(in_ren);
      }
      logMsg(cfg, "[Stage C] refine r=" + std::to_string(ri) + " done in " +
             std::to_string(int(elapsedMs(t_step))) + " ms (RSS=" + std::to_string(readVmHwmKb() / 1024) + " MB)");
      if (step_cb) {
        if (frozen_g && frozen_g->N > 0) {
          step_cb(ri, concatGaussians(*frozen_g, out_g));
        } else {
          step_cb(ri, out_g);
        }
      }
    }

    prof.models.push_back(m_rn.timing());
    prof.models.push_back(m_ep.timing());
    prof.models.push_back(m_epi.timing());
    for (int bi = 0; bi < 3; ++bi) prof.models.push_back(m_ub[bi].timing());
    prof.models.push_back(m_uf.timing());
    prof.group_c_ms = elapsedMs(t_c);
  return true;
}

// ---------------------------------------------------------------------------
// Main ReSplat-Small End-to-End Inference Pipeline
// ---------------------------------------------------------------------------
bool runReSplat(
    const Config& cfg,
    const std::vector<InputView>& views,
    Gaussians& out_g,
    StageProfile& prof,
    const std::function<void(int, const Gaussians&)>& step_cb) {
  const auto t_total = Clock::now();
  const int V = int(views.size());
  if (V < 3) {
    logMsg(cfg, "[ERR] ReSplat requires at least 3 input views");
    return false;
  }
  ensureDir(cfg.qnn_cache_dir);
  prof = StageProfile{};

  ResplatVulkan vk;
  if (vk.init()) {
    logMsg(cfg, "[Vulkan] Wave64 SDPA + 3DGS Raster accelerated on " + vk.deviceName());
  } else {
    logMsg(cfg, "[Vulkan] Unavailable -> using NEON CPU fallback for SDPA & Raster");
  }

  std::vector<float> ctx_rgb, rot_unnorm, op_raw, state;
  if (!runGroupAB(cfg, vk, views, ctx_rgb, out_g, rot_unnorm, op_raw, state, prof)) {
    return false;
  }
  if (step_cb) step_cb(0, out_g);
  if (!runGroupCLocal(cfg, vk, views, ctx_rgb, nullptr, out_g, rot_unnorm, op_raw, state, prof, step_cb)) {
    return false;
  }

  if (!cfg.save_state_path.empty()) {
    const auto ts = Clock::now();
    const bool st_ok = saveFullStateRss1(cfg.save_state_path, cfg, views, out_g, rot_unnorm, op_raw, state);
    logMsg(cfg, std::string("[State] Saved RSS1 checkpoint (") + (st_ok ? "ok" : "FAILED") + ") in " +
           std::to_string(int(elapsedMs(ts))) + " ms -> " + cfg.save_state_path);
  }

  prof.total_ms = elapsedMs(t_total);
  prof.peak_rss_kb = readVmHwmKb();
  return true;
}

// ---------------------------------------------------------------------------
// Live Delayed O(1) Patch Refinement (FixAB: Anchor-Guided A+B + Free-Space
// Carving + O(1) Local-Window Group C with Frozen Far-Away Base Views)
// ---------------------------------------------------------------------------
bool runReSplatPatchFixAB(
    const Config& cfg_in,
    const std::string& state_path,
    const std::string& out_ply_path,
    const std::vector<InputView>& new_views,
    PatchResult& out_res,
    StageProfile& prof) {
  const auto t_total = Clock::now();
  out_res = PatchResult{};
  prof = StageProfile{};

  const int V_new = int(new_views.size());
  if (V_new < 1 || V_new > 8) {
    out_res.error = "Patch requires 1..8 new views";
    return false;
  }

  std::ifstream in(state_path, std::ios::binary);
  if (!in) {
    out_res.error = "Missing .resplat.state checkpoint — rebuild splat with ReSplat first";
    return false;
  }
  Rss1Header hdr{};
  if (!in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) ||
      std::memcmp(hdr.magic, "RSS1", 4) != 0 || hdr.version != 1 ||
      hdr.V < 3 || hdr.lat_pix != int(kLatPix) || hdr.img_h != kImgH || hdr.img_w != kImgW) {
    out_res.error = "Corrupt or incompatible .resplat.state header";
    return false;
  }
  const int V_base = hdr.V;
  if (V_base + V_new > 48) {
    out_res.error = "Splat reached max live view cap (48 views)";
    return false;
  }

  Config cfg = cfg_in;
  cfg.pose_scale = hdr.pose_scale;
  cfg.near_plane = hdr.near_plane;
  cfg.far_plane = hdr.far_plane;
  cfg.rot_code = hdr.rot_code;
  ensureDir(cfg.qnn_cache_dir);

  // 1. Read Base view metadata (V_base * 100 bytes)
  std::vector<float> base_c2ws(size_t(V_base) * 16);
  std::vector<float> base_Ks(size_t(V_base) * 9);
  for (int vi = 0; vi < V_base; ++vi) {
    in.read(reinterpret_cast<char*>(base_c2ws.data() + size_t(vi) * 16), 16 * sizeof(float));
    in.read(reinterpret_cast<char*>(base_Ks.data() + size_t(vi) * 9), 9 * sizeof(float));
  }

  // 2. Read Base Gaussian geometry for all V_base views (~1.65 MB/view)
  const int N_base = V_base * int(kLatPix);
  Gaussians base_g;
  base_g.V = V_base;
  base_g.N = N_base;
  base_g.pose_scale = hdr.pose_scale;
  base_g.means.resize(size_t(N_base) * 3);
  base_g.scales.resize(size_t(N_base) * 3);
  base_g.rots_xyzw.resize(size_t(N_base) * 4);
  base_g.opacities.resize(N_base);
  base_g.sh_c16.resize(size_t(N_base) * 48);
  base_g.view_c2w = base_c2ws;
  std::vector<float> base_rot_unnorm(size_t(N_base) * 4);
  std::vector<float> base_op_raw(N_base);
  std::vector<uint16_t> sh_f16_tmp(kLatPix * 48);

  for (int vi = 0; vi < V_base; ++vi) {
    const size_t bg = size_t(vi) * kLatPix;
    in.read(reinterpret_cast<char*>(base_g.means.data() + bg * 3), std::streamsize(kLatPix * 3 * sizeof(float)));
    in.read(reinterpret_cast<char*>(base_g.scales.data() + bg * 3), std::streamsize(kLatPix * 3 * sizeof(float)));
    in.read(reinterpret_cast<char*>(base_rot_unnorm.data() + bg * 4), std::streamsize(kLatPix * 4 * sizeof(float)));
    in.read(reinterpret_cast<char*>(base_op_raw.data() + bg), std::streamsize(kLatPix * sizeof(float)));
    in.read(reinterpret_cast<char*>(sh_f16_tmp.data()), std::streamsize(sh_f16_tmp.size() * sizeof(uint16_t)));
    float* sh_dst = base_g.sh_c16.data() + bg * 48;
    for (size_t i = 0; i < sh_f16_tmp.size(); ++i) sh_dst[i] = f16ToF32(sh_f16_tmp[i]);
    for (size_t i = 0; i < kLatPix; ++i) {
      const size_t idx = bg + i;
      const float r0 = base_rot_unnorm[idx * 4 + 0], r1 = base_rot_unnorm[idx * 4 + 1];
      const float r2 = base_rot_unnorm[idx * 4 + 2], r3 = base_rot_unnorm[idx * 4 + 3];
      const float rn = std::sqrt(r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3) + 1e-8f;
      base_g.rots_xyzw[idx * 4 + 0] = r0 / rn;
      base_g.rots_xyzw[idx * 4 + 1] = r1 / rn;
      base_g.rots_xyzw[idx * 4 + 2] = r2 / rn;
      base_g.rots_xyzw[idx * 4 + 3] = r3 / rn;
      base_g.opacities[idx] = 1.0f / (1.0f + std::exp(-std::max(-40.0f, std::min(40.0f, base_op_raw[idx]))));
    }
  }
  if (!in.good()) {
    out_res.error = "Truncated .resplat.state geometry table";
    return false;
  }
  buildWorldCov9(V_base, int(kLatPix), base_g.scales, base_g.rots_xyzw, base_g.view_c2w, cfg.num_threads, base_g.cov9);
  const std::streamoff heavy_base_off =
      std::streamoff(sizeof(Rss1Header)) + std::streamoff(V_base) * std::streamoff(kViewMetaBytes + kViewGeomBytes);

  // 3. Pick K_anc nearest overlapping Base views to the new patch centroid
  float pcx = 0.0f, pcy = 0.0f, pcz = 0.0f;
  for (int i = 0; i < V_new; ++i) {
    pcx += new_views[i].c2w[3];
    pcy += new_views[i].c2w[7];
    pcz += new_views[i].c2w[11];
  }
  pcx /= float(V_new); pcy /= float(V_new); pcz /= float(V_new);
  std::vector<std::pair<float, int>> dists(V_base);
  for (int vi = 0; vi < V_base; ++vi) {
    const float dx = base_c2ws[size_t(vi) * 16 + 3] - pcx;
    const float dy = base_c2ws[size_t(vi) * 16 + 7] - pcy;
    const float dz = base_c2ws[size_t(vi) * 16 + 11] - pcz;
    dists[vi] = {dx * dx + dy * dy + dz * dz, vi};
  }
  std::sort(dists.begin(), dists.end());
  const int K_anc = std::min(std::max(2, cfg.max_anchors), V_base);
  std::vector<int> active_base_idx, frozen_base_idx;
  for (int i = 0; i < V_base; ++i) {
    if (i < K_anc) active_base_idx.push_back(dists[i].second);
    else frozen_base_idx.push_back(dists[i].second);
  }
  std::sort(active_base_idx.begin(), active_base_idx.end());
  std::sort(frozen_base_idx.begin(), frozen_base_idx.end());
  out_res.anchors_used = K_anc;

  // 4. Stream ONLY the K_anc active Base views' rgb_u8 + state_f16 (true O(1) RAM!)
  std::vector<uint8_t> anc_rgb_u8(size_t(K_anc) * kImgPix * 3);
  std::vector<float> anc_state(size_t(K_anc) * kLatPix * 512);
  std::vector<uint16_t> st_f16_tmp(kLatPix * 512);
  for (int k = 0; k < K_anc; ++k) {
    const int vi = active_base_idx[k];
    in.seekg(heavy_base_off + std::streamoff(vi) * std::streamoff(kViewHeavyBytes), std::ios::beg);
    in.read(reinterpret_cast<char*>(anc_rgb_u8.data() + size_t(k) * kImgPix * 3), std::streamsize(kImgPix * 3));
    in.read(reinterpret_cast<char*>(st_f16_tmp.data()), std::streamsize(st_f16_tmp.size() * sizeof(uint16_t)));
    if (!in.good()) {
      out_res.error = "Failed streaming anchor state from .resplat.state";
      return false;
    }
    float* dst = anc_state.data() + size_t(k) * kLatPix * 512;
    for (size_t i = 0; i < st_f16_tmp.size(); ++i) dst[i] = f16ToF32(st_f16_tmp[i]);
  }
  st_f16_tmp.clear(); st_f16_tmp.shrink_to_fit();

  if (!reportProgress(cfg, "Live Refine: Anchor-guided depth (" + std::to_string(K_anc) + "+" + std::to_string(V_new) + "v)", 0.05f)) {
    out_res.error = "Cancelled";
    return false;
  }

  ResplatVulkan vk;
  if (vk.init()) {
    logMsg(cfg, "[LiveFixAB] Vulkan Wave64 SDPA + 3DGS Raster accelerated on " + vk.deviceName());
  }

  // 5. Build active window views = [K_anc anchor Base views ..., V_new Patch views ...]
  const int V_win = K_anc + V_new;
  std::vector<InputView> win_views(V_win);
  for (int k = 0; k < K_anc; ++k) {
    const int vi = active_base_idx[k];
    win_views[k].rgb_u8 = anc_rgb_u8.data() + size_t(k) * kImgPix * 3;
    std::memcpy(win_views[k].c2w, base_c2ws.data() + size_t(vi) * 16, 16 * sizeof(float));
    std::memcpy(win_views[k].K_norm, base_Ks.data() + size_t(vi) * 9, 9 * sizeof(float));
  }
  for (int k = 0; k < V_new; ++k) {
    win_views[K_anc + k] = new_views[k];
  }

  // 6. Anchor-Guided Group A+B on V_win views -> slice ONLY the V_new new Patch views!
  std::vector<float> win_ctx_rgb, ab_rot_un, ab_op_raw, ab_state;
  Gaussians ab_g;
  if (!runGroupAB(cfg, vk, win_views, win_ctx_rgb, ab_g, ab_rot_un, ab_op_raw, ab_state, prof)) {
    out_res.error = "Anchor-guided Group A+B failed";
    return false;
  }
  std::vector<int> new_local_idx(V_new);
  for (int k = 0; k < V_new; ++k) new_local_idx[k] = K_anc + k;
  std::vector<float> patch_rot_un, patch_op_raw;
  Gaussians patch_g = sliceGaussiansByViews(ab_g, new_local_idx, &ab_rot_un, &ab_op_raw, &patch_rot_un, &patch_op_raw);
  std::vector<float> patch_state(size_t(V_new) * kLatPix * 512);
  std::memcpy(patch_state.data(), ab_state.data() + size_t(K_anc) * kLatPix * 512, patch_state.size() * sizeof(float));
  ab_g = Gaussians{}; ab_rot_un.clear(); ab_op_raw.clear(); ab_state.clear();

  // 7. Free-Space Carving (FixB): suppress new Patch Gaussians floating IN FRONT of Base solid depth!
  const int K_carve = std::min(6, V_base);
  std::vector<const float*> carve_c2w_p(K_carve), carve_K_p(K_carve);
  for (int k = 0; k < K_carve; ++k) {
    const int vi = dists[k].second;
    carve_c2w_p[k] = base_c2ws.data() + size_t(vi) * 16;
    carve_K_p[k] = base_Ks.data() + size_t(vi) * 9;
  }
  constexpr int H_HALF = kImgH / 2;
  constexpr int W_HALF = kImgW / 2;
  std::vector<float> base_dep_h, base_alp_h;
  renderViewsDepthAlphaHalf(base_g, carve_c2w_p, carve_K_p, cfg.near_plane, cfg.far_plane, cfg.num_threads, H_HALF, W_HALF, base_dep_h, base_alp_h);

  const float margin_scaled = (cfg.carve_margin_mm * 1e-3f) * cfg.pose_scale;
  int n_carved = 0;
  std::vector<std::array<float, 16>> carve_w2c(K_carve);
  for (int k = 0; k < K_carve; ++k) invertSE3(carve_c2w_p[k], carve_w2c[k].data());

  for (int i = 0; i < patch_g.N; ++i) {
    const float wx = patch_g.means[size_t(i) * 3 + 0];
    const float wy = patch_g.means[size_t(i) * 3 + 1];
    const float wz = patch_g.means[size_t(i) * 3 + 2];
    bool carved = false;
    for (int k = 0; k < K_carve; ++k) {
      const float* M = carve_w2c[k].data();
      const float z = M[8] * wx + M[9] * wy + M[10] * wz + M[11];
      if (z <= cfg.near_plane) continue;
      const float x = M[0] * wx + M[1] * wy + M[2] * wz + M[3];
      const float y = M[4] * wx + M[5] * wy + M[6] * wz + M[7];
      const float u = carve_K_p[k][0] * W_HALF * (x / z) + carve_K_p[k][2] * W_HALF;
      const float v = carve_K_p[k][4] * H_HALF * (y / z) + carve_K_p[k][5] * H_HALF;
      const int ui = int(std::lround(u)), vi_p = int(std::lround(v));
      if (ui < 2 || ui >= W_HALF - 2 || vi_p < 2 || vi_p >= H_HALF - 2) continue;
      const size_t pidx = size_t(k) * H_HALF * W_HALF + size_t(vi_p) * W_HALF + size_t(ui);
      if (base_alp_h[pidx] > 0.85f && base_dep_h[pidx] > cfg.near_plane * 2.0f && z < base_dep_h[pidx] - margin_scaled) {
        carved = true;
        break;
      }
    }
    if (carved) {
      patch_op_raw[i] = -11.5129f;
      patch_g.opacities[i] = 1e-5f;
      n_carved++;
    }
  }
  out_res.carved_gaussians = n_carved;
  logMsg(cfg, "[LiveFixAB] Free-space carved " + std::to_string(n_carved) + "/" + std::to_string(patch_g.N) + " patch Gaussians");

  // 8. Assemble Frozen Base + Active Window ([active_base + carved patch]) -> O(1) Local-Window Group C!
  Gaussians frozen_g = frozen_base_idx.empty()
      ? Gaussians{}
      : sliceGaussiansByViews(base_g, frozen_base_idx, nullptr, nullptr, nullptr, nullptr);
  std::vector<float> act_base_rot_un, act_base_op_raw;
  Gaussians act_base_g = sliceGaussiansByViews(base_g, active_base_idx, &base_rot_unnorm, &base_op_raw, &act_base_rot_un, &act_base_op_raw);

  Gaussians win_g = concatGaussians(act_base_g, patch_g);
  std::vector<float> win_rot_un(act_base_rot_un.size() + patch_rot_un.size());
  std::memcpy(win_rot_un.data(), act_base_rot_un.data(), act_base_rot_un.size() * sizeof(float));
  std::memcpy(win_rot_un.data() + act_base_rot_un.size(), patch_rot_un.data(), patch_rot_un.size() * sizeof(float));
  std::vector<float> win_op_raw(act_base_op_raw.size() + patch_op_raw.size());
  std::memcpy(win_op_raw.data(), act_base_op_raw.data(), act_base_op_raw.size() * sizeof(float));
  std::memcpy(win_op_raw.data() + act_base_op_raw.size(), patch_op_raw.data(), patch_op_raw.size() * sizeof(float));
  std::vector<float> win_state(anc_state.size() + patch_state.size());
  std::memcpy(win_state.data(), anc_state.data(), anc_state.size() * sizeof(float));
  std::memcpy(win_state.data() + anc_state.size(), patch_state.data(), patch_state.size() * sizeof(float));
  anc_state.clear(); anc_state.shrink_to_fit();
  patch_state.clear(); patch_state.shrink_to_fit();

  if (!runGroupCLocal(cfg, vk, win_views, win_ctx_rgb, frozen_g.N > 0 ? &frozen_g : nullptr,
                      win_g, win_rot_un, win_op_raw, win_state, prof, nullptr)) {
    out_res.error = "Local-window Group C failed";
    return false;
  }

  // 9. Splice refined active_base back into base_g and append refined new patch views
  const int V_total = V_base + V_new;
  const int N_total = V_total * int(kLatPix);
  Gaussians merged_g;
  merged_g.V = V_total;
  merged_g.N = N_total;
  merged_g.pose_scale = hdr.pose_scale;
  merged_g.means.resize(size_t(N_total) * 3);
  merged_g.scales.resize(size_t(N_total) * 3);
  merged_g.rots_xyzw.resize(size_t(N_total) * 4);
  merged_g.opacities.resize(N_total);
  merged_g.sh_c16.resize(size_t(N_total) * 48);
  merged_g.view_c2w.resize(size_t(V_total) * 16);
  std::vector<float> merged_rot_un(size_t(N_total) * 4);
  std::vector<float> merged_op_raw(N_total);
  std::vector<float> merged_Ks(size_t(V_total) * 9);

  // Copy untouched base views first
  std::memcpy(merged_g.means.data(), base_g.means.data(), base_g.means.size() * sizeof(float));
  std::memcpy(merged_g.scales.data(), base_g.scales.data(), base_g.scales.size() * sizeof(float));
  std::memcpy(merged_g.rots_xyzw.data(), base_g.rots_xyzw.data(), base_g.rots_xyzw.size() * sizeof(float));
  std::memcpy(merged_g.opacities.data(), base_g.opacities.data(), base_g.opacities.size() * sizeof(float));
  std::memcpy(merged_g.sh_c16.data(), base_g.sh_c16.data(), base_g.sh_c16.size() * sizeof(float));
  std::memcpy(merged_g.view_c2w.data(), base_c2ws.data(), base_c2ws.size() * sizeof(float));
  std::memcpy(merged_rot_un.data(), base_rot_unnorm.data(), base_rot_unnorm.size() * sizeof(float));
  std::memcpy(merged_op_raw.data(), base_op_raw.data(), base_op_raw.size() * sizeof(float));
  std::memcpy(merged_Ks.data(), base_Ks.data(), base_Ks.size() * sizeof(float));

  auto copyOneView = [&](int src_vi_in_win, int dst_vi_in_merged) {
    const size_t sg = size_t(src_vi_in_win) * kLatPix;
    const size_t dg = size_t(dst_vi_in_merged) * kLatPix;
    std::memcpy(merged_g.means.data() + dg * 3, win_g.means.data() + sg * 3, kLatPix * 3 * sizeof(float));
    std::memcpy(merged_g.scales.data() + dg * 3, win_g.scales.data() + sg * 3, kLatPix * 3 * sizeof(float));
    std::memcpy(merged_g.rots_xyzw.data() + dg * 4, win_g.rots_xyzw.data() + sg * 4, kLatPix * 4 * sizeof(float));
    std::memcpy(merged_g.opacities.data() + dg, win_g.opacities.data() + sg, kLatPix * sizeof(float));
    std::memcpy(merged_g.sh_c16.data() + dg * 48, win_g.sh_c16.data() + sg * 48, kLatPix * 48 * sizeof(float));
    std::memcpy(merged_rot_un.data() + dg * 4, win_rot_un.data() + sg * 4, kLatPix * 4 * sizeof(float));
    std::memcpy(merged_op_raw.data() + dg, win_op_raw.data() + sg, kLatPix * sizeof(float));
  };

  std::vector<int> base_to_win(V_base, -1);
  for (int k = 0; k < K_anc; ++k) {
    base_to_win[active_base_idx[k]] = k;
    copyOneView(k, active_base_idx[k]);
  }
  for (int k = 0; k < V_new; ++k) {
    const int dst_vi = V_base + k;
    copyOneView(K_anc + k, dst_vi);
    std::memcpy(merged_g.view_c2w.data() + size_t(dst_vi) * 16, new_views[k].c2w, 16 * sizeof(float));
    std::memcpy(merged_Ks.data() + size_t(dst_vi) * 9, new_views[k].K_norm, 9 * sizeof(float));
  }

  // 10. Atomically write updated RSS1 state (streaming frozen heavy blocks directly in 1 MB chunks!)
  if (!reportProgress(cfg, "Live Refine: Committing splat & state", 0.94f)) {
    out_res.error = "Cancelled";
    return false;
  }
  {
    const std::string tmp_st = state_path + ".tmp";
    std::ofstream out(tmp_st, std::ios::binary);
    if (!out) {
      out_res.error = "Failed opening temp state file";
      return false;
    }
    Rss1Header new_h = hdr;
    new_h.V = V_total;
    out.write(reinterpret_cast<const char*>(&new_h), sizeof(new_h));
    for (int vi = 0; vi < V_total; ++vi) {
      out.write(reinterpret_cast<const char*>(merged_g.view_c2w.data() + size_t(vi) * 16), 16 * sizeof(float));
      out.write(reinterpret_cast<const char*>(merged_Ks.data() + size_t(vi) * 9), 9 * sizeof(float));
    }
    for (int vi = 0; vi < V_total; ++vi) {
      if (!writeViewGeomBlock(out, merged_g, merged_rot_un, merged_op_raw, vi)) {
        out.close(); std::remove(tmp_st.c_str()); out_res.error = "State geom write failed"; return false;
      }
    }
    std::vector<char> copy_buf(1024 * 1024);
    for (int vi = 0; vi < V_base; ++vi) {
      if (base_to_win[vi] >= 0) {
        const int wk = base_to_win[vi];
        if (!writeViewHeavyBlock(out, win_views[wk].rgb_u8, win_state.data() + size_t(wk) * kLatPix * 512)) {
          out.close(); std::remove(tmp_st.c_str()); out_res.error = "State active heavy write failed"; return false;
        }
      } else {
        // Stream frozen heavy block untouched from old state file (zero FP16 unpack!)
        in.clear();
        in.seekg(heavy_base_off + std::streamoff(vi) * std::streamoff(kViewHeavyBytes), std::ios::beg);
        size_t rem = kViewHeavyBytes;
        while (rem > 0) {
          const size_t chunk = std::min(rem, copy_buf.size());
          in.read(copy_buf.data(), std::streamsize(chunk));
          out.write(copy_buf.data(), std::streamsize(chunk));
          rem -= chunk;
        }
        if (!in.good() || !out.good()) {
          out.close(); std::remove(tmp_st.c_str()); out_res.error = "State frozen copy failed"; return false;
        }
      }
    }
    for (int k = 0; k < V_new; ++k) {
      const int wk = K_anc + k;
      if (!writeViewHeavyBlock(out, new_views[k].rgb_u8, win_state.data() + size_t(wk) * kLatPix * 512)) {
        out.close(); std::remove(tmp_st.c_str()); out_res.error = "State new heavy write failed"; return false;
      }
    }
    out.flush();
    const bool st_ok = out.good();
    out.close();
    in.close();
    if (!st_ok || std::rename(tmp_st.c_str(), state_path.c_str()) != 0) {
      std::remove(tmp_st.c_str());
      out_res.error = "Atomic state rename failed";
      return false;
    }
  }

  // 11. Atomically export updated metric 3DGS PLY
  if (!writeMetricPly(out_ply_path, merged_g)) {
    out_res.error = "Failed writing updated metric PLY";
    return false;
  }

  prof.total_ms = elapsedMs(t_total);
  prof.peak_rss_kb = readVmHwmKb();
  out_res.ok = true;
  out_res.total_views = V_total;
  out_res.total_gaussians = N_total;
  logMsg(cfg, "[LiveFixAB] DONE in " + std::to_string(int(prof.total_ms)) + " ms | V=" +
         std::to_string(V_total) + " G=" + std::to_string(N_total) + " carved=" + std::to_string(n_carved) +
         " RSS=" + std::to_string(prof.peak_rss_kb / 1024) + " MB");
  return true;
}

}  // namespace resplat
