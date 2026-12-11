// Parallax: On-Device CasDiffMVS_MVG (cvg/diffmvs, Apache-2.0) Dense Multi-View Stereo.
//
// Replaces noisy single-scale CPU PatchMatch with the lightweight (0.925M params) confidence-aware
// cascaded diffusion MVS network executed via EasyScanner's bundled TFLite 2.16.1 + Qualcomm QNN
// Hexagon HTP FP16 delegate (with automatic multi-threaded XNNPACK CPU fallback):
//   - FeatureNet runs ONCE per registered image (cached in ARM64 FP16).
//   - Geometric frustum covisibility + frustum-projected sparse depth bounds ensure full 360-degree
//     coverage even on dim/low-keypoint back views.
//   - Bit-exact NHWC homography feature warping, group-wise correlation (G=4), 1/8-res 3D cost
//     regularization, 1/4 + 1/2-res conditional diffusion refinement (3 iters each), convex 2x
//     upsampling, and strict photometric + multi-view geometric consistency fusion.
//   - Handles both landscape and portrait images via exact 90-deg rigid camera roll into 512x384.
// SPDX-License-Identifier: GPL-3.0-or-later

#include "diffmvs.hpp"

#include <android/log.h>
#include <sys/stat.h>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "QnnTFLiteDelegate.h"
#include "tensorflow/lite/core/c/c_api.h"

#define DLOGI(...) __android_log_print(ANDROID_LOG_INFO, "ParallaxDiffMVS", __VA_ARGS__)
#define DLOGW(...) __android_log_print(ANDROID_LOG_WARN, "ParallaxDiffMVS", __VA_ARGS__)

namespace parallax {
namespace {

constexpr int kW = 512;
constexpr int kH = 384;
constexpr int kW1 = kW / 8;   // 64
constexpr int kH1 = kH / 8;   // 48
constexpr int kW2 = kW / 4;   // 128
constexpr int kH2 = kH / 4;   // 96
constexpr int kW3 = kW / 2;   // 256
constexpr int kH3 = kH / 2;   // 192
constexpr int kD = 48;        // initial depth hypotheses
constexpr int kNumDepth = 384;
constexpr int kGroupDim = 4;
constexpr int kCostNum = 4;
constexpr int kMaxSrcInfer = 4;   // num_view = 5 (1 ref + 4 src)
constexpr int kMaxSrcFuse = 8;    // geometric consistency neighbors

std::mutex gPathMtx;
std::string gModelDir;
std::string gNativeLibDir;

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = std::min(v.size() - 1, size_t(q * double(v.size() - 1)));
    std::nth_element(v.begin(), v.begin() + k, v.end());
    return v[k];
}

struct XorShift32 {
    uint32_t s;
    explicit XorShift32(uint32_t seed) : s(seed ? seed : 2463534242u) {}
    inline uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return s = x;
    }
    inline float uniform() { return (next() >> 8) * (1.0f / 16777216.0f); }
    inline float normal() {
        const float u1 = std::max(1e-7f, uniform());
        const float u2 = uniform();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

// Lightweight TFLite wrapper with QNN Hexagon HTP FP16 cascade + automatic CPU XNNPACK fallback.
struct TflSubModel {
    std::vector<uint8_t> bytes;
    TfLiteModel* model = nullptr;
    TfLiteInterpreter* interp = nullptr;
    TfLiteDelegate* qnn = nullptr;
    std::string backend = "none";

    ~TflSubModel() { release(); }

    void release() {
        if (interp) { TfLiteInterpreterDelete(interp); interp = nullptr; }
        if (qnn) { TfLiteQnnDelegateDelete(qnn); qnn = nullptr; }
        if (model) { TfLiteModelDelete(model); model = nullptr; }
        bytes.clear();
        backend = "none";
    }

    bool loadFile(const std::string& path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in) return false;
        const std::streamsize sz = in.tellg();
        if (sz < 256 || sz > 64 * 1024 * 1024) return false;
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
        qopt.cache_dir = cacheDir.c_str();
        const std::string tok = signedPd ? (token + "_s") : token;
        qopt.model_token = tok.c_str();
        qopt.htp_options.performance_mode = kHtpBurst;
        qopt.htp_options.precision = kHtpFp16;
        qopt.htp_options.pd_session = signedPd ? kHtpSignedPd : kHtpUnsignedPd;
        qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
        qopt.htp_options.useConvHmx = true;
        qopt.htp_options.useFoldRelu = true;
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

    // Runs one dummy non-constant invocation on HTP to verify no NaN/Inf FP16 saturation occurs;
    // falls back transparently to CPU if HTP misbehaves on a device driver.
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
            std::vector<float> out(TfLiteTensorByteSize(t) / sizeof(float));
            if (TfLiteTensorCopyToBuffer(t, out.data(), out.size() * sizeof(float)) != kTfLiteOk) return false;
            for (size_t k = 0; k < out.size(); k += std::max<size_t>(1, out.size() / 256)) {
                if (!std::isfinite(out[k]) || std::abs(out[k]) > 1e5f) return false;
            }
        }
        return true;
    }

    bool open(const std::string& path, bool tryHtp, const std::string& skelDir,
              const std::string& cacheDir, const std::string& token, int cpuThreads) {
        if (!loadFile(path)) return false;
        if (tryHtp) {
            if (tryQnnHtp(skelDir, cacheDir, token, false, cpuThreads) ||
                tryQnnHtp(skelDir, cacheDir, token, true, cpuThreads)) {
                if (sanityCheckFinite()) return true;
                DLOGW("Model %s HTP sanity check failed; falling back to CPU", token.c_str());
            }
        }
        return initCpu(cpuThreads);
    }

    TfLiteTensor* findInputByShape(const std::vector<int>& shape) const {
        const int n = TfLiteInterpreterGetInputTensorCount(interp);
        for (int i = 0; i < n; ++i) {
            auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(interp, i));
            if (!t || TfLiteTensorNumDims(t) != int(shape.size())) continue;
            bool ok = true;
            for (size_t d = 0; d < shape.size(); ++d) {
                if (TfLiteTensorDim(t, int(d)) != shape[d]) { ok = false; break; }
            }
            if (ok) return t;
        }
        return nullptr;
    }

    const TfLiteTensor* findOutputByShape(const std::vector<int>& shape) const {
        const int n = TfLiteInterpreterGetOutputTensorCount(interp);
        for (int i = 0; i < n; ++i) {
            const auto* t = TfLiteInterpreterGetOutputTensor(interp, i);
            if (!t || TfLiteTensorNumDims(t) != int(shape.size())) continue;
            bool ok = true;
            for (size_t d = 0; d < shape.size(); ++d) {
                if (TfLiteTensorDim(t, int(d)) != shape[d]) { ok = false; break; }
            }
            if (ok) return t;
        }
        return nullptr;
    }
};

struct DiffMvsRuntime {
    TflSubModel feature;
    TflSubModel context;
    TflSubModel viewwt;
    TflSubModel costreg;
    TflSubModel update2;
    TflSubModel update3;

    // Bound tensor handles (verified at open time).
    TfLiteTensor* featIn = nullptr;
    const TfLiteTensor *featOut1 = nullptr, *featOut2 = nullptr, *featOut3 = nullptr;

    TfLiteTensor* ctxIn = nullptr;
    const TfLiteTensor *ctxMask1 = nullptr, *ctxC2 = nullptr, *ctxH2 = nullptr, *ctxMask2 = nullptr;
    const TfLiteTensor *ctxC3 = nullptr, *ctxH3 = nullptr, *ctxMask3 = nullptr;

    TfLiteTensor* vwIn = nullptr;
    const TfLiteTensor* vwOut = nullptr;

    TfLiteTensor* crIn = nullptr;
    const TfLiteTensor* crOut = nullptr;

    TfLiteTensor *up2Packed = nullptr, *up2Hid = nullptr;
    const TfLiteTensor *up2NewHid = nullptr, *up2DeltaConf = nullptr;

    TfLiteTensor *up3Packed = nullptr, *up3Hid = nullptr;
    const TfLiteTensor *up3NewHid = nullptr, *up3DeltaConf = nullptr;

    bool open(const std::string& modelDir, const std::string& libDir) {
        if (modelDir.empty()) return false;
        const std::string cacheDir = modelDir + "/qnn-cache";
        mkdir(cacheDir.c_str(), 0755);
        const int cpuThreads = std::clamp(cv::getNumberOfCPUs() / 2, 2, 4);

        // 2D models attempt QNN HTP FP16 first (with automatic finite check + CPU fallback).
        // Tiny 1/8-res 3D Conv3d models run directly on multi-threaded CPU for exact FP32 stability.
        if (!feature.open(modelDir + "/diffmvs_feature.tflite", true, libDir, cacheDir, "diffmvs_feat_512_v1", cpuThreads)) return false;
        if (!context.open(modelDir + "/diffmvs_context.tflite", true, libDir, cacheDir, "diffmvs_ctx_512_v1", cpuThreads)) return false;
        if (!viewwt.open(modelDir + "/diffmvs_viewwt.tflite", false, libDir, cacheDir, "diffmvs_vw_512_v1", cpuThreads)) return false;
        if (!costreg.open(modelDir + "/diffmvs_costreg.tflite", false, libDir, cacheDir, "diffmvs_cr_512_v1", cpuThreads)) return false;
        if (!update2.open(modelDir + "/diffmvs_update2.tflite", true, libDir, cacheDir, "diffmvs_up2_512_v1", cpuThreads)) return false;
        if (!update3.open(modelDir + "/diffmvs_update3.tflite", true, libDir, cacheDir, "diffmvs_up3_512_v1", cpuThreads)) return false;

        featIn = feature.findInputByShape({1, kH, kW, 3});
        featOut1 = feature.findOutputByShape({1, kH1, kW1, 48});
        featOut2 = feature.findOutputByShape({1, kH2, kW2, 32});
        featOut3 = feature.findOutputByShape({1, kH3, kW3, 16});

        ctxIn = context.findInputByShape({1, kH, kW, 3});
        ctxMask1 = context.findOutputByShape({1, kH1, kW1, 36});
        ctxC2 = context.findOutputByShape({1, kH2, kW2, 32});
        ctxH2 = context.findOutputByShape({1, kH1, kW1, 32});
        ctxMask2 = context.findOutputByShape({1, kH2, kW2, 36});
        ctxC3 = context.findOutputByShape({1, kH3, kW3, 16});
        ctxH3 = context.findOutputByShape({1, kH1, kW1, 20});
        ctxMask3 = context.findOutputByShape({1, kH3, kW3, 36});

        vwIn = viewwt.findInputByShape({1, kD, kH1, kW1, 4});
        vwOut = viewwt.findOutputByShape({1, kH1, kW1, 1});

        crIn = costreg.findInputByShape({1, kD, kH1, kW1, 4});
        crOut = costreg.findOutputByShape({1, kD, kH1, kW1, 1});

        up2Packed = update2.findInputByShape({1, kH2, kW2, 53});
        up2Hid = update2.findInputByShape({1, kH1, kW1, 32});
        up2NewHid = update2.findOutputByShape({1, kH1, kW1, 32});
        up2DeltaConf = update2.findOutputByShape({1, kH2, kW2, 2});

        up3Packed = update3.findInputByShape({1, kH3, kW3, 37});
        up3Hid = update3.findInputByShape({1, kH1, kW1, 20});
        up3NewHid = update3.findOutputByShape({1, kH1, kW1, 20});
        up3DeltaConf = update3.findOutputByShape({1, kH3, kW3, 2});

        const bool ok = featIn && featOut1 && featOut2 && featOut3 &&
                        ctxIn && ctxMask1 && ctxC2 && ctxH2 && ctxMask2 && ctxC3 && ctxH3 && ctxMask3 &&
                        vwIn && vwOut && crIn && crOut &&
                        up2Packed && up2Hid && up2NewHid && up2DeltaConf &&
                        up3Packed && up3Hid && up3NewHid && up3DeltaConf;
        if (ok) {
            DLOGI("CasDiffMVS ready (512x384): feat=%s ctx=%s up2=%s up3=%s 3d=%s/%s threads=%d",
                  feature.backend.c_str(), context.backend.c_str(),
                  update2.backend.c_str(), update3.backend.c_str(),
                  viewwt.backend.c_str(), costreg.backend.c_str(), cpuThreads);
        } else {
            DLOGW("CasDiffMVS tensor contract mismatch");
        }
        return ok;
    }
};

struct ViewGeom {
    int imageIdx = -1;
    cv::Matx33d R = cv::Matx33d::eye();  // world -> view camera (includes 90-deg roll if portrait)
    cv::Vec3d t = {0, 0, 0};
    cv::Matx33d K = cv::Matx33d::eye();  // 512x384 intrinsics
    cv::Matx33d Kinv = cv::Matx33d::eye();
    cv::Vec3d centre = {0, 0, 0};
    cv::Vec3d forward = {0, 0, 1};
    bool rotatedPortrait = false;
    float dMin = 0.1f;
    float dMax = 2.0f;
    std::vector<int> neighbors;          // ranked by frustum covisibility
    cv::Mat rgb8u;                       // 512x384 CV_8UC3 (RGB order)
};

// Cached FeatureNet outputs stored compactly in native ARM64 FP16 (2.65 MB per view).
struct CachedFeat {
    std::vector<__fp16> f1;  // kH1 * kW1 * 48
    std::vector<__fp16> f2;  // kH2 * kW2 * 32
    std::vector<__fp16> f3;  // kH3 * kW3 * 16
};

struct DepthResult {
    std::vector<float> depth;      // kH * kW metric depth
    std::vector<uint8_t> photoOk;  // kH * kW photometric confidence mask
};

inline float dispToDepth(float disp, float dMin, float dMax) {
    const float minDisp = 1.0f / dMax;
    const float maxDisp = 1.0f / dMin;
    const float sd = std::max(1e-6f, minDisp + (maxDisp - minDisp) * disp);
    return 1.0f / sd;
}

// Computes exact relative projection M = K_s * [R_rel | t_rel] * inv(K_s) mapping ref pixel+depth -> src pixel.
inline void computeRelHomog(
    const cv::Matx33d& Kref, const cv::Matx33d& Rref, const cv::Vec3d& tref,
    const cv::Matx33d& Ksrc, const cv::Matx33d& Rsrc, const cv::Vec3d& tsrc,
    double scale,
    float outRot[9], float outTrans[3]
) {
    cv::Matx33d Kr = Kref, Ks = Ksrc;
    Kr(0, 0) *= scale; Kr(0, 2) *= scale; Kr(1, 1) *= scale; Kr(1, 2) *= scale;
    Ks(0, 0) *= scale; Ks(0, 2) *= scale; Ks(1, 1) *= scale; Ks(1, 2) *= scale;
    const cv::Matx33d Rrel = Rsrc * Rref.t();
    const cv::Vec3d trel = tsrc - Rrel * tref;
    const cv::Matx33d M = Ks * Rrel * Kr.inv();
    const cv::Vec3d T = Ks * trel;
    for (int i = 0; i < 9; ++i) outRot[i] = float(M.val[i]);
    for (int i = 0; i < 3; ++i) outTrans[i] = float(T[i]);
}

// Bilinear group-wise correlation between refFeat[y,x] and srcFeat warped at (u, v),
// matching PyTorch F.grid_sample(..., mode='bilinear', padding_mode='zeros', align_corners=True).
template <int C>
inline void sampleGroupCorr(
    const __fp16* __restrict__ srcFeat, int H, int W,
    const __fp16* __restrict__ refPix,
    float u, float v,
    float outG[kGroupDim]
) {
    constexpr int CPG = C / kGroupDim;
    constexpr float invCpg = 1.0f / float(CPG);
    if (u <= -1.0f || u >= float(W) || v <= -1.0f || v >= float(H)) {
        outG[0] = outG[1] = outG[2] = outG[3] = 0.0f;
        return;
    }
    const int x0 = int(std::floor(u));
    const int y0 = int(std::floor(v));
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;
    const float wx1 = u - float(x0);
    const float wy1 = v - float(y0);
    const float wx0 = 1.0f - wx1;
    const float wy0 = 1.0f - wy1;

    const float w00 = wx0 * wy0;
    const float w10 = wx1 * wy0;
    const float w01 = wx0 * wy1;
    const float w11 = wx1 * wy1;

    const bool ok00 = (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H);
    const bool ok10 = (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H);
    const bool ok01 = (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H);
    const bool ok11 = (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H);

    const __fp16* p00 = ok00 ? (srcFeat + (size_t(y0) * W + x0) * C) : nullptr;
    const __fp16* p10 = ok10 ? (srcFeat + (size_t(y0) * W + x1) * C) : nullptr;
    const __fp16* p01 = ok01 ? (srcFeat + (size_t(y1) * W + x0) * C) : nullptr;
    const __fp16* p11 = ok11 ? (srcFeat + (size_t(y1) * W + x1) * C) : nullptr;

    if (ok00 && ok10 && ok01 && ok11) {
        for (int g = 0; g < kGroupDim; ++g) {
            float acc = 0.0f;
            const int base = g * CPG;
            for (int k = 0; k < CPG; ++k) {
                const int c = base + k;
                const float sv = w00 * float(p00[c]) + w10 * float(p10[c]) +
                                 w01 * float(p01[c]) + w11 * float(p11[c]);
                acc += sv * float(refPix[c]);
            }
            outG[g] = acc * invCpg;
        }
    } else {
        for (int g = 0; g < kGroupDim; ++g) {
            float acc = 0.0f;
            const int base = g * CPG;
            for (int k = 0; k < CPG; ++k) {
                const int c = base + k;
                float sv = 0.0f;
                if (p00) sv += w00 * float(p00[c]);
                if (p10) sv += w10 * float(p10[c]);
                if (p01) sv += w01 * float(p01[c]);
                if (p11) sv += w11 * float(p11[c]);
                acc += sv * float(refPix[c]);
            }
            outG[g] = acc * invCpg;
        }
    }
}

// Convex 2x upsampling matching PyTorch upsample_depth(depth, mask, ratio=2) bit-for-bit.
// `mask` layout: [H, W, 36] where channel = (k * 2 + ry) * 2 + rx, k in 0..8 (3x3 unfold, zero-pad).
void convexUpsample2x(const float* invD, const float* mask, int H, int W, float* out) {
    const int H2 = H * 2;
    const int W2 = W * 2;
    cv::parallel_for_(cv::Range(0, H), [&](const cv::Range& range) {
        for (int y = range.start; y < range.end; ++y) {
            for (int x = 0; x < W; ++x) {
                float nb[9];
                for (int ky = -1; ky <= 1; ++ky) {
                    const int yy = y + ky;
                    for (int kx = -1; kx <= 1; ++kx) {
                        const int xx = x + kx;
                        const int k = (ky + 1) * 3 + (kx + 1);
                        nb[k] = (yy >= 0 && yy < H && xx >= 0 && xx < W) ? invD[yy * W + xx] : 0.0f;
                    }
                }
                const float* m = mask + (size_t(y) * W + x) * 36;
                for (int ry = 0; ry < 2; ++ry) {
                    for (int rx = 0; rx < 2; ++rx) {
                        const int sub = ry * 2 + rx;
                        float mx = -1e30f;
                        float logits[9];
                        for (int k = 0; k < 9; ++k) {
                            const float lv = m[k * 4 + sub];
                            logits[k] = lv;
                            if (lv > mx) mx = lv;
                        }
                        float wSum = 0.0f;
                        float val = 0.0f;
                        for (int k = 0; k < 9; ++k) {
                            const float ew = std::exp(logits[k] - mx);
                            wSum += ew;
                            val += ew * nb[k];
                        }
                        out[(y * 2 + ry) * W2 + (x * 2 + rx)] = val / std::max(wSum, 1e-12f);
                    }
                }
            }
        }
    });
}

inline float sampleDepthBilinear(const float* img, int H, int W, float u, float v) {
    const int x0 = int(std::floor(u));
    const int y0 = int(std::floor(v));
    if (x0 < 0 || y0 < 0 || x0 + 1 >= W || y0 + 1 >= H) return 0.0f;
    const float fx = u - float(x0);
    const float fy = v - float(y0);
    const float d00 = img[y0 * W + x0];
    const float d10 = img[y0 * W + x0 + 1];
    const float d01 = img[(y0 + 1) * W + x0];
    const float d11 = img[(y0 + 1) * W + x0 + 1];
    return (d00 * (1.0f - fx) + d10 * fx) * (1.0f - fy) +
           (d01 * (1.0f - fx) + d11 * fx) * fy;
}

struct Voxel {
    float X[3] = {0, 0, 0};
    float n[3] = {0, 0, 0};
    float c[3] = {0, 0, 0};
    int count = 0;
};

}  // namespace

void setDiffMvsPaths(const std::string& modelDir, const std::string& nativeLibDir) {
    std::lock_guard<std::mutex> g(gPathMtx);
    gModelDir = modelDir;
    gNativeLibDir = nativeLibDir;
}

std::vector<DensePoint> diffMvsReconstruct(
    const State& s,
    const ProgressFn& progress,
    float p0,
    float p1,
    const std::string& /*outputDir*/,
    bool& outAvailable,
    bool& outCancelled) {
    outAvailable = false;
    outCancelled = false;

    std::string modelDir, libDir;
    {
        std::lock_guard<std::mutex> g(gPathMtx);
        modelDir = gModelDir;
        libDir = gNativeLibDir;
    }
    if (modelDir.empty()) return {};

    std::vector<int> reg;
    for (size_t i = 0; i < s.images.size(); ++i)
        if (s.images[i].registered) reg.push_back(int(i));
    if (reg.size() < 2) return {};

    const auto tTotal0 = std::chrono::steady_clock::now();
    DiffMvsRuntime rt;
    if (!rt.open(modelDir, libDir)) {
        return {};
    }
    outAvailable = true;

    // Select up to maxDenseImages registered views (sharpness-stratified if > cap).
    std::vector<double> sharps;
    for (int ri : reg) {
        const double sh = s.images[ri].input.sharpness;
        if (sh > 0.0 && std::isfinite(sh)) sharps.push_back(sh);
    }
    const double medSharp = sharps.empty() ? 0.0 : percentile(sharps, 0.5);

    std::vector<int> refs;
    const int maxRefs = std::max(2, s.opt.maxDenseImages);
    if (int(reg.size()) <= maxRefs) {
        refs = reg;
    } else {
        refs.reserve(maxRefs);
        for (int b = 0; b < maxRefs; ++b) {
            const int start = (b * int(reg.size())) / maxRefs;
            const int end = std::max(start + 1, std::min(int(reg.size()), ((b + 1) * int(reg.size())) / maxRefs));
            int bestImg = reg[start];
            double bestScore = -1.0;
            for (int k = start; k < end; ++k) {
                const int img = reg[k];
                const double sc = imageQualityWeight(s.images[img].input, medSharp);
                if (sc > bestScore) { bestScore = sc; bestImg = img; }
            }
            refs.push_back(bestImg);
        }
    }

    const int N = int(refs.size());
    std::vector<cv::Vec3d> allSparse;
    allSparse.reserve(s.points.size());
    std::vector<double> radii;
    radii.reserve(s.points.size());
    for (const auto& p : s.points) {
        if (!p.valid) continue;
        allSparse.push_back(p.X);
        radii.push_back(cv::norm(p.X));
    }
    if (allSparse.size() < 12) return {};
    const double maxRadius = 3.5 * std::max(0.15, percentile(radii, 0.95));

    // ── Step 1: Prepare 512x384 undistorted RGB images + frustum geometry + FeatureNet cache ──
    const float pFeatEnd = p0 + 0.22f * (p1 - p0);
    const float pInferEnd = p0 + 0.85f * (p1 - p0);

    std::vector<ViewGeom> views(N);
    std::vector<CachedFeat> feats(N);
    std::vector<std::vector<int>> visiblePts(N);
    std::vector<float> imgF32(size_t(kH) * kW * 3);
    std::vector<float> tmpF1(size_t(kH1) * kW1 * 48);
    std::vector<float> tmpF2(size_t(kH2) * kW2 * 32);
    std::vector<float> tmpF3(size_t(kH3) * kW3 * 16);

    const cv::Matx33d R90(0, -1, 0,
                          1,  0, 0,
                          0,  0, 1);

    for (int i = 0; i < N; ++i) {
        if (progress && !progress("DiffMVS features", p0 + (pFeatEnd - p0) * float(i) / float(N))) {
            outCancelled = true;
            return {};
        }
        const int ri = refs[i];
        const Image& A = s.images[ri];
        const CameraModel cm = imageCamera(s, A);
        ViewGeom& vg = views[i];
        vg.imageIdx = ri;

        cv::Mat bgrFull = cv::imread(A.input.path, cv::IMREAD_COLOR | cv::IMREAD_IGNORE_ORIENTATION);
        if (bgrFull.empty()) continue;

        const bool portrait = (cm.height > cm.width);
        vg.rotatedPortrait = portrait;
        const int uW = portrait ? kH : kW;
        const int uH = portrait ? kW : kH;
        const double sx = double(uW) / double(std::max(1, cm.width));
        const double sy = double(uH) / double(std::max(1, cm.height));
        const cv::Matx33d Kscaled(cm.fx * sx, 0, (cm.cx + 0.5) * sx - 0.5,
                                  0, cm.fy * sy, (cm.cy + 0.5) * sy - 0.5,
                                  0, 0, 1);
        cv::Mat resized, undist, rgb;
        cv::resize(bgrFull, resized, cv::Size(uW, uH), 0, 0, cv::INTER_AREA);
        cv::undistort(resized, undist, cv::Mat(Kscaled), distortionVector(cm), cv::Mat(Kscaled));
        if (portrait) {
            cv::Mat rot;
            cv::rotate(undist, rot, cv::ROTATE_90_CLOCKWISE);
            undist = std::move(rot);
            vg.R = R90 * A.R;
            vg.t = R90 * A.t;
            vg.K = cv::Matx33d(Kscaled(1, 1), 0, double(uH - 1) - Kscaled(1, 2),
                               0, Kscaled(0, 0), Kscaled(0, 2),
                               0, 0, 1);
        } else {
            vg.R = A.R;
            vg.t = A.t;
            vg.K = Kscaled;
        }
        vg.Kinv = vg.K.inv();
        vg.centre = -(vg.R.t() * vg.t);
        vg.forward = cv::Vec3d(vg.R(2, 0), vg.R(2, 1), vg.R(2, 2));
        cv::cvtColor(undist, rgb, cv::COLOR_BGR2RGB);
        vg.rgb8u = rgb;

        // Convert RGB8 -> float32 [0..1] NHWC and run FeatureNet ONCE for this view.
        const uint8_t* srcPtr = rgb.ptr<uint8_t>(0);
        constexpr float kInv255 = 1.0f / 255.0f;
        for (size_t k = 0; k < imgF32.size(); ++k) imgF32[k] = float(srcPtr[k]) * kInv255;

        if (TfLiteTensorCopyFromBuffer(rt.featIn, imgF32.data(), imgF32.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteInterpreterInvoke(rt.feature.interp) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.featOut1, tmpF1.data(), tmpF1.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.featOut2, tmpF2.data(), tmpF2.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.featOut3, tmpF3.data(), tmpF3.size() * sizeof(float)) != kTfLiteOk) {
            DLOGW("FeatureNet invoke failed on view %d", i);
            continue;
        }
        feats[i].f1.resize(tmpF1.size());
        feats[i].f2.resize(tmpF2.size());
        feats[i].f3.resize(tmpF3.size());
        for (size_t k = 0; k < tmpF1.size(); ++k) feats[i].f1[k] = static_cast<__fp16>(tmpF1[k]);
        for (size_t k = 0; k < tmpF2.size(); ++k) feats[i].f2[k] = static_cast<__fp16>(tmpF2[k]);
        for (size_t k = 0; k < tmpF3.size(); ++k) feats[i].f3[k] = static_cast<__fp16>(tmpF3[k]);

        // Project all valid sparse points into this frustum for robust depth bounds & covisibility.
        std::vector<double> zs;
        zs.reserve(allSparse.size());
        visiblePts[i].reserve(allSparse.size() / 2);
        const double fx = vg.K(0, 0), fy = vg.K(1, 1), cx = vg.K(0, 2), cy = vg.K(1, 2);
        for (size_t pid = 0; pid < allSparse.size(); ++pid) {
            const cv::Vec3d pc = vg.R * allSparse[pid] + vg.t;
            if (pc[2] <= 0.03) continue;
            const double u = fx * pc[0] / pc[2] + cx;
            const double v = fy * pc[1] / pc[2] + cy;
            if (u >= 0.0 && u < double(kW) && v >= 0.0 && v < double(kH)) {
                zs.push_back(pc[2]);
                visiblePts[i].push_back(int(pid));
            }
        }
        if (zs.size() < 12) {
            zs.clear();
            for (const auto& X : allSparse) {
                const cv::Vec3d pc = vg.R * X + vg.t;
                if (pc[2] > 0.03) zs.push_back(pc[2]);
            }
        }
        if (zs.size() >= 4) {
            vg.dMin = float(std::max(0.05, percentile(zs, 0.02) * 0.72));
            vg.dMax = float(std::max(double(vg.dMin) * 1.25, percentile(zs, 0.98) * 1.35));
        }
    }

    // ── Step 2: Geometric frustum covisibility pair selection ──
    std::vector<std::vector<double>> pairScore(N, std::vector<double>(N, 0.0));
    for (int i = 0; i < N; ++i) {
        if (feats[i].f1.empty()) continue;
        for (int j = i + 1; j < N; ++j) {
            if (feats[j].f1.empty()) continue;
            std::vector<int> inter;
            std::set_intersection(visiblePts[i].begin(), visiblePts[i].end(),
                                  visiblePts[j].begin(), visiblePts[j].end(),
                                  std::back_inserter(inter));
            if (inter.size() < 8) continue;
            const size_t step = std::max<size_t>(1, inter.size() / 200);
            double sc = 0.0;
            for (size_t k = 0; k < inter.size(); k += step) {
                const cv::Vec3d& X = allSparse[inter[k]];
                const cv::Vec3d v1 = views[i].centre - X;
                const cv::Vec3d v2 = views[j].centre - X;
                const double denom = cv::norm(v1) * cv::norm(v2);
                if (denom < 1e-12) continue;
                const double cosA = std::clamp(v1.dot(v2) / denom, -1.0, 1.0);
                const double th = std::acos(cosA) * (180.0 / kPi);
                const double sig = (th <= 10.0) ? 4.0 : 14.0;
                sc += std::exp(-((th - 10.0) * (th - 10.0)) / (2.0 * sig * sig));
            }
            if (views[i].forward.dot(views[j].forward) < 0.2) sc *= 0.1;
            pairScore[i][j] = pairScore[j][i] = sc;
        }
    }
    for (int i = 0; i < N; ++i) {
        std::vector<std::pair<double, int>> cands;
        for (int j = 0; j < N; ++j) {
            if (j != i && pairScore[i][j] > 0.01) cands.emplace_back(pairScore[i][j], j);
        }
        std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        for (size_t k = 0; k < cands.size() && int(views[i].neighbors.size()) < kMaxSrcFuse; ++k) {
            views[i].neighbors.push_back(cands[k].second);
        }
    }

    // ── Step 3: Per-view CasDiffMVS depth + confidence estimation ──
    std::vector<DepthResult> results(N);

    // Reusable scratch buffers across views (avoids per-view heap churn).
    std::vector<float> mask1(size_t(kH1) * kW1 * 36);
    std::vector<float> ctx2(size_t(kH2) * kW2 * 32);
    std::vector<float> hid2(size_t(kH1) * kW1 * 32);
    std::vector<float> mask2(size_t(kH2) * kW2 * 36);
    std::vector<float> ctx3(size_t(kH3) * kW3 * 16);
    std::vector<float> hid3(size_t(kH1) * kW1 * 20);
    std::vector<float> mask3(size_t(kH3) * kW3 * 36);

    std::vector<float> corSrc1(size_t(kD) * kH1 * kW1 * kGroupDim);
    std::vector<float> corAgg1(size_t(kD) * kH1 * kW1 * kGroupDim);
    std::vector<float> vwSum(size_t(kH1) * kW1);
    std::vector<float> probPre(size_t(kD) * kH1 * kW1);

    std::vector<float> invD1(size_t(kH1) * kW1);
    std::vector<float> conf1(size_t(kH1) * kW1);
    std::vector<float> invD2(size_t(kH2) * kW2);
    std::vector<float> invD2Cur(size_t(kH2) * kW2);
    std::vector<float> conf2(size_t(kH2) * kW2);
    std::vector<float> packed2(size_t(kH2) * kW2 * 53);
    std::vector<float> delConf2(size_t(kH2) * kW2 * 2);

    std::vector<float> invD3(size_t(kH3) * kW3);
    std::vector<float> invD3Cur(size_t(kH3) * kW3);
    std::vector<float> conf3(size_t(kH3) * kW3);
    std::vector<float> packed3(size_t(kH3) * kW3 * 37);
    std::vector<float> delConf3(size_t(kH3) * kW3 * 2);

    std::vector<float> invDFull(size_t(kH) * kW);
    std::vector<std::vector<float>> viewWeights(kMaxSrcInfer, std::vector<float>(size_t(kH1) * kW1));

    float depthPlanes1[kD];

    for (int i = 0; i < N; ++i) {
        if (progress && !progress("DiffMVS depth", pFeatEnd + (pInferEnd - pFeatEnd) * float(i) / float(N))) {
            outCancelled = true;
            return {};
        }
        const ViewGeom& ref = views[i];
        if (feats[i].f1.empty() || ref.neighbors.empty()) continue;
        const int nSrc = std::min(kMaxSrcInfer, int(ref.neighbors.size()));
        const float dMin = ref.dMin;
        const float dMax = ref.dMax;

        // 3a. ContextNet + hidden_init + convex upsample masks for ref view.
        const uint8_t* rgbPtr = ref.rgb8u.ptr<uint8_t>(0);
        constexpr float kInv255 = 1.0f / 255.0f;
        for (size_t k = 0; k < imgF32.size(); ++k) imgF32[k] = float(rgbPtr[k]) * kInv255;
        if (TfLiteTensorCopyFromBuffer(rt.ctxIn, imgF32.data(), imgF32.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteInterpreterInvoke(rt.context.interp) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxMask1, mask1.data(), mask1.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxC2, ctx2.data(), ctx2.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxH2, hid2.data(), hid2.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxMask2, mask2.data(), mask2.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxC3, ctx3.data(), ctx3.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxH3, hid3.data(), hid3.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.ctxMask3, mask3.data(), mask3.size() * sizeof(float)) != kTfLiteOk) {
            DLOGW("ContextNet invoke failed on view %d", i);
            continue;
        }

        // 3b. Stage 1 (1/8 res, 48 depth planes): homography warp + PixelViewWeight + CostRegNet_small.
        for (int d = 0; d < kD; ++d) {
            depthPlanes1[d] = dispToDepth(float(d) / float(kD - 1), dMin, dMax);
        }
        std::fill(corAgg1.begin(), corAgg1.end(), 0.0f);
        std::fill(vwSum.begin(), vwSum.end(), 1e-8f);

        for (int si = 0; si < nSrc; ++si) {
            const int j = ref.neighbors[si];
            float rot[9], tr[3];
            computeRelHomog(ref.K, ref.R, ref.t, views[j].K, views[j].R, views[j].t, 0.125, rot, tr);
            const __fp16* refF1 = feats[i].f1.data();
            const __fp16* srcF1 = feats[j].f1.data();

            cv::parallel_for_(cv::Range(0, kH1), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    for (int x = 0; x < kW1; ++x) {
                        const float rx = rot[0] * x + rot[1] * y + rot[2];
                        const float ry = rot[3] * x + rot[4] * y + rot[5];
                        const float rz = rot[6] * x + rot[7] * y + rot[8];
                        const __fp16* rPix = refF1 + (size_t(y) * kW1 + x) * 48;
                        for (int d = 0; d < kD; ++d) {
                            const float z = depthPlanes1[d];
                            float pz = rz * z + tr[2];
                            if (pz == 0.0f) pz = 1e-8f;
                            const float invPz = 1.0f / pz;
                            const float u = (rx * z + tr[0]) * invPz;
                            const float v = (ry * z + tr[1]) * invPz;
                            float* dst = corSrc1.data() + ((size_t(d) * kH1 + y) * kW1 + x) * kGroupDim;
                            sampleGroupCorr<48>(srcF1, kH1, kW1, rPix, u, v, dst);
                        }
                    }
                }
            });

            if (TfLiteTensorCopyFromBuffer(rt.vwIn, corSrc1.data(), corSrc1.size() * sizeof(float)) != kTfLiteOk ||
                TfLiteInterpreterInvoke(rt.viewwt.interp) != kTfLiteOk ||
                TfLiteTensorCopyToBuffer(rt.vwOut, viewWeights[si].data(), viewWeights[si].size() * sizeof(float)) != kTfLiteOk) {
                std::fill(viewWeights[si].begin(), viewWeights[si].end(), 1.0f);
            }
            const float* vw = viewWeights[si].data();
            for (int p = 0; p < kH1 * kW1; ++p) vwSum[p] += vw[p];
            for (int d = 0; d < kD; ++d) {
                const size_t base = size_t(d) * kH1 * kW1;
                for (int p = 0; p < kH1 * kW1; ++p) {
                    const float w = vw[p];
                    const float* s4 = corSrc1.data() + (base + p) * kGroupDim;
                    float* a4 = corAgg1.data() + (base + p) * kGroupDim;
                    a4[0] += w * s4[0];
                    a4[1] += w * s4[1];
                    a4[2] += w * s4[2];
                    a4[3] += w * s4[3];
                }
            }
        }
        for (int d = 0; d < kD; ++d) {
            const size_t base = size_t(d) * kH1 * kW1;
            for (int p = 0; p < kH1 * kW1; ++p) {
                const float invW = 1.0f / vwSum[p];
                float* a4 = corAgg1.data() + (base + p) * kGroupDim;
                a4[0] *= invW; a4[1] *= invW; a4[2] *= invW; a4[3] *= invW;
            }
        }

        if (TfLiteTensorCopyFromBuffer(rt.crIn, corAgg1.data(), corAgg1.size() * sizeof(float)) != kTfLiteOk ||
            TfLiteInterpreterInvoke(rt.costreg.interp) != kTfLiteOk ||
            TfLiteTensorCopyToBuffer(rt.crOut, probPre.data(), probPre.size() * sizeof(float)) != kTfLiteOk) {
            DLOGW("CostReg invoke failed on view %d", i);
            continue;
        }

        // Softmax over D + expected inverse depth + 4-tap photometric confidence.
        const size_t hw1 = size_t(kH1) * kW1;
        for (size_t p = 0; p < hw1; ++p) {
            float mx = -1e30f;
            float logits[kD];
            for (int d = 0; d < kD; ++d) {
                const float lv = probPre[size_t(d) * hw1 + p];
                logits[d] = lv;
                if (lv > mx) mx = lv;
            }
            float sumE = 0.0f;
            float probs[kD];
            for (int d = 0; d < kD; ++d) {
                const float e = std::exp(logits[d] - mx);
                probs[d] = e;
                sumE += e;
            }
            const float invS = 1.0f / std::max(sumE, 1e-12f);
            float idx = 0.0f;
            for (int d = 0; d < kD; ++d) {
                probs[d] *= invS;
                idx += float(d) * probs[d];
            }
            invD1[p] = idx / float(kD - 1);
            const int iIdx = std::clamp(int(idx), 0, kD - 1);
            float cSum = 0.0f;
            for (int dj = -1; dj <= 2; ++dj) {
                const int dd = iIdx + dj;
                if (dd >= 0 && dd < kD) cSum += probs[dd];
            }
            conf1[p] = cSum;
        }

        convexUpsample2x(invD1.data(), mask1.data(), kH1, kW1, invD2.data());

        // Helper lambda for Stage 2 (1/4 res) and Stage 3 (1/2 res) conditional diffusion refinement.
        auto runDiffusionStage = [&](int stageScaleShift, int sh, int sw, int cdim,
                                     float stageInterval, float noiseScale,
                                     const float* invDBase, const float* ctxBuf,
                                     std::vector<float>& hidBuf,
                                     TflSubModel& upMod, TfLiteTensor* tPacked, TfLiteTensor* tHid,
                                     const TfLiteTensor* tNewHid, const TfLiteTensor* tDelConf,
                                     std::vector<float>& packedBuf, std::vector<float>& delConfBuf,
                                     std::vector<float>& invDCur, std::vector<float>& confOut) -> bool {
            const double homogScale = (stageScaleShift == 1) ? 0.25 : 0.5;
            std::vector<std::array<float, 9>> srcRots(nSrc);
            std::vector<std::array<float, 3>> srcTrs(nSrc);
            for (int si = 0; si < nSrc; ++si) {
                const int j = ref.neighbors[si];
                computeRelHomog(ref.K, ref.R, ref.t, views[j].K, views[j].R, views[j].t,
                                homogScale, srcRots[si].data(), srcTrs[si].data());
            }

            // Initial noise perturbation (fixed seed per view/stage for deterministic results).
            XorShift32 rng(uint32_t((i + 1) * 73856093u ^ (stageScaleShift * 19349663u) ^ 123u));
            const size_t npix = size_t(sh) * sw;
            for (size_t p = 0; p < npix; ++p) {
                invDCur[p] = std::clamp(invDBase[p] + noiseScale * rng.normal(), 0.0f, 1.0f);
            }

            const int packC = 1 + kCostNum + kGroupDim * kCostNum + cdim;
            bool hasConf = false;

            for (int it = 0; it < 3; ++it) {
                cv::parallel_for_(cv::Range(0, sh), [&](const cv::Range& range) {
                    for (int y = range.start; y < range.end; ++y) {
                        const int y1 = y >> stageScaleShift;
                        for (int x = 0; x < sw; ++x) {
                            const int x1 = x >> stageScaleShift;
                            const size_t p = size_t(y) * sw + x;
                            const size_t p1 = size_t(y1) * kW1 + x1;
                            const float cur = invDCur[p];
                            float rad = float(kCostNum / 2) * stageInterval;
                            if (hasConf) {
                                const float rMin = 0.125f * rad;
                                const float rMax = 8.0f * rad;
                                rad = rMin + (1.0f - confOut[p]) * (rMax - rMin);
                            }
                            const float dLo = cur - rad;
                            const float dStep = (2.0f * rad) / float(kCostNum - 1);
                            float sDisp[kCostNum];
                            float sDepth[kCostNum];
                            for (int k = 0; k < kCostNum; ++k) {
                                sDisp[k] = std::clamp(dLo + float(k) * dStep, 0.0f, 1.0f);
                                sDepth[k] = dispToDepth(sDisp[k], dMin, dMax);
                            }

                            // Weighted group-wise correlation across source views.
                            // PyTorch layout: [G, CostNum] flattened as ch = g * CostNum + k.
                            float corFlat[kGroupDim * kCostNum] = {0.0f};
                            float wTot = 1e-8f;
                            for (int si = 0; si < nSrc; ++si) {
                                const float w = viewWeights[si][p1];
                                wTot += w;
                                const float* rot = srcRots[si].data();
                                const float* tr = srcTrs[si].data();
                                const float rx = rot[0] * x + rot[1] * y + rot[2];
                                const float ry = rot[3] * x + rot[4] * y + rot[5];
                                const float rz = rot[6] * x + rot[7] * y + rot[8];
                                const int j = ref.neighbors[si];
                                for (int k = 0; k < kCostNum; ++k) {
                                    const float z = sDepth[k];
                                    float pz = rz * z + tr[2];
                                    if (pz == 0.0f) pz = 1e-8f;
                                    const float invPz = 1.0f / pz;
                                    const float u = (rx * z + tr[0]) * invPz;
                                    const float v = (ry * z + tr[1]) * invPz;
                                    float g4[kGroupDim];
                                    if (stageScaleShift == 1) {
                                        sampleGroupCorr<32>(feats[j].f2.data(), sh, sw,
                                                            feats[i].f2.data() + p * 32, u, v, g4);
                                    } else {
                                        sampleGroupCorr<16>(feats[j].f3.data(), sh, sw,
                                                            feats[i].f3.data() + p * 16, u, v, g4);
                                    }
                                    corFlat[0 * kCostNum + k] += w * g4[0];
                                    corFlat[1 * kCostNum + k] += w * g4[1];
                                    corFlat[2 * kCostNum + k] += w * g4[2];
                                    corFlat[3 * kCostNum + k] += w * g4[3];
                                }
                            }
                            const float invW = 1.0f / wTot;
                            float* pk = packedBuf.data() + p * packC;
                            pk[0] = cur;
                            for (int k = 0; k < kCostNum; ++k) pk[1 + k] = sDisp[k];
                            for (int c = 0; c < kGroupDim * kCostNum; ++c) pk[5 + c] = corFlat[c] * invW;
                            std::memcpy(pk + 21, ctxBuf + p * cdim, size_t(cdim) * sizeof(float));
                        }
                    }
                });

                if (TfLiteTensorCopyFromBuffer(tPacked, packedBuf.data(), packedBuf.size() * sizeof(float)) != kTfLiteOk ||
                    TfLiteTensorCopyFromBuffer(tHid, hidBuf.data(), hidBuf.size() * sizeof(float)) != kTfLiteOk ||
                    TfLiteInterpreterInvoke(upMod.interp) != kTfLiteOk ||
                    TfLiteTensorCopyToBuffer(tNewHid, hidBuf.data(), hidBuf.size() * sizeof(float)) != kTfLiteOk ||
                    TfLiteTensorCopyToBuffer(tDelConf, delConfBuf.data(), delConfBuf.size() * sizeof(float)) != kTfLiteOk) {
                    return false;
                }
                for (size_t p = 0; p < npix; ++p) {
                    const float delta = delConfBuf[p * 2];
                    const float cf = delConfBuf[p * 2 + 1];
                    invDCur[p] = std::clamp(invDCur[p] + delta, 0.0f, 1.0f);
                    confOut[p] = cf;
                }
                hasConf = true;
            }
            return true;
        };

        // 3c. Stage 2 (1/4 res, 128x96, interval=2/384, scale=0.125)
        if (!runDiffusionStage(1, kH2, kW2, 32, 2.0f / float(kNumDepth), 0.125f,
                               invD2.data(), ctx2.data(), hid2,
                               rt.update2, rt.up2Packed, rt.up2Hid, rt.up2NewHid, rt.up2DeltaConf,
                               packed2, delConf2, invD2Cur, conf2)) {
            DLOGW("Stage 2 update failed on view %d", i);
            continue;
        }
        convexUpsample2x(invD2Cur.data(), mask2.data(), kH2, kW2, invD3.data());

        // 3d. Stage 3 (1/2 res, 256x192, interval=1/384, scale=0.025)
        if (!runDiffusionStage(2, kH3, kW3, 16, 1.0f / float(kNumDepth), 0.025f,
                               invD3.data(), ctx3.data(), hid3,
                               rt.update3, rt.up3Packed, rt.up3Hid, rt.up3NewHid, rt.up3DeltaConf,
                               packed3, delConf3, invD3Cur, conf3)) {
            DLOGW("Stage 3 update failed on view %d", i);
            continue;
        }
        convexUpsample2x(invD3Cur.data(), mask3.data(), kH3, kW3, invDFull.data());

        // 3e. Convert final inverse depth to metric depth + build 3-stage photometric mask.
        DepthResult& dr = results[i];
        dr.depth.resize(size_t(kH) * kW);
        dr.photoOk.resize(size_t(kH) * kW);
        for (int y = 0; y < kH; ++y) {
            const int y1 = y >> 3, y2 = y >> 2, y3 = y >> 1;
            for (int x = 0; x < kW; ++x) {
                const size_t p = size_t(y) * kW + x;
                dr.depth[p] = dispToDepth(invDFull[p], dMin, dMax);
                const bool ok = (conf1[size_t(y1) * kW1 + (x >> 3)] > 0.30f) &&
                                (conf2[size_t(y2) * kW2 + (x >> 2)] > 0.50f) &&
                                (conf3[size_t(y3) * kW3 + (x >> 1)] > 0.50f);
                dr.photoOk[p] = ok ? 1u : 0u;
            }
        }
    }

    // Release feature cache & TFLite/QNN interpreters before geometric fusion to free RAM early.
    feats.clear();
    feats.shrink_to_fit();
    rt.feature.release();
    rt.context.release();
    rt.viewwt.release();
    rt.costreg.release();
    rt.update2.release();
    rt.update3.release();

    // ── Step 4: Strict multi-view geometric consistency fusion + oriented normals + voxelization ──
    if (progress && !progress("DiffMVS fusion", pInferEnd)) {
        outCancelled = true;
        return {};
    }

    // Determine adaptive voxel size from median pixel footprint (~1.1 dense px, clamped 1.1..4.0mm).
    double voxel = 0.0014;
    {
        std::vector<double> foot;
        foot.reserve(2048);
        for (int i = 0; i < N && foot.size() < 2048; ++i) {
            if (results[i].depth.empty()) continue;
            const double fx = views[i].K(0, 0);
            for (int y = 4; y < kH - 4; y += 8) {
                for (int x = 4; x < kW - 4; x += 8) {
                    const size_t p = size_t(y) * kW + x;
                    if (results[i].photoOk[p] && results[i].depth[p] > 0.0f) {
                        foot.push_back(double(results[i].depth[p]) / fx);
                    }
                }
            }
        }
        if (foot.size() >= 32) {
            voxel = std::clamp(1.1 * percentile(foot, 0.5), 0.0010, 0.0040);
        }
    }

    const int minGeoAgree = (N >= 3) ? 2 : 1;
    std::unordered_map<uint64_t, int> voxelIdx;
    voxelIdx.reserve(262144);
    std::vector<Voxel> voxels;
    voxels.reserve(262144);

    std::vector<float> depthSum(size_t(kH) * kW);
    std::vector<int> geoCount(size_t(kH) * kW);
    std::vector<float> fusedDepth(size_t(kH) * kW);
    size_t rawFusedPts = 0;

    for (int i = 0; i < N; ++i) {
        if (progress && !progress("DiffMVS fusion", pInferEnd + (p1 - pInferEnd) * float(i) / float(N))) {
            outCancelled = true;
            return {};
        }
        const DepthResult& refRes = results[i];
        if (refRes.depth.empty()) continue;
        const ViewGeom& ref = views[i];
        const float dMin = ref.dMin, dMax = ref.dMax;
        const int nNb = int(ref.neighbors.size());

        std::memcpy(depthSum.data(), refRes.depth.data(), depthSum.size() * sizeof(float));
        std::fill(geoCount.begin(), geoCount.end(), 0);

        for (int ni = 0; ni < nNb; ++ni) {
            const int j = ref.neighbors[ni];
            if (results[j].depth.empty()) continue;
            const ViewGeom& src = views[j];
            const float* srcD = results[j].depth.data();

            // Precompute transforms ref -> src and src -> ref.
            const cv::Matx33d R_rs = src.R * ref.R.t();
            const cv::Vec3d t_rs = src.t - R_rs * ref.t;
            const cv::Matx33d R_sr = R_rs.t();
            const cv::Vec3d t_sr = -(R_sr * t_rs);

            const cv::Matx33d M_rs = src.K * R_rs * ref.Kinv;
            const cv::Vec3d T_rs = src.K * t_rs;
            const cv::Matx33d M_sr = ref.K * R_sr * src.Kinv;
            const cv::Vec3d T_sr = ref.K * t_sr;
            const cv::Matx33d R_sr_Ksinv = R_sr * src.Kinv;

            cv::parallel_for_(cv::Range(0, kH), [&](const cv::Range& range) {
                for (int y = range.start; y < range.end; ++y) {
                    for (int x = 0; x < kW; ++x) {
                        const size_t p = size_t(y) * kW + x;
                        if (!refRes.photoOk[p]) continue;
                        const float dr = refRes.depth[p];
                        if (!(dr > dMin && dr < dMax)) continue;

                        // Project ref (x, y, dr) -> src pixel (us, vs).
                        const double sx0 = (M_rs(0, 0) * x + M_rs(0, 1) * y + M_rs(0, 2)) * dr + T_rs[0];
                        const double sy0 = (M_rs(1, 0) * x + M_rs(1, 1) * y + M_rs(1, 2)) * dr + T_rs[1];
                        const double sz0 = (M_rs(2, 0) * x + M_rs(2, 1) * y + M_rs(2, 2)) * dr + T_rs[2];
                        if (sz0 <= 1e-4) continue;
                        const float us = float(sx0 / sz0);
                        const float vs = float(sy0 / sz0);
                        const float ds = sampleDepthBilinear(srcD, kH, kW, us, vs);
                        if (ds <= 1e-4f) continue;

                        // Reproject src (us, vs, ds) -> ref pixel (ur, vr, zr).
                        const double zr = (R_sr_Ksinv(2, 0) * us + R_sr_Ksinv(2, 1) * vs + R_sr_Ksinv(2, 2)) * ds + t_sr[2];
                        if (zr <= 1e-4) continue;
                        const double rx0 = (M_sr(0, 0) * us + M_sr(0, 1) * vs + M_sr(0, 2)) * ds + T_sr[0];
                        const double ry0 = (M_sr(1, 0) * us + M_sr(1, 1) * vs + M_sr(1, 2)) * ds + T_sr[1];
                        const double rz0 = (M_sr(2, 0) * us + M_sr(2, 1) * vs + M_sr(2, 2)) * ds + T_sr[2];
                        if (std::abs(rz0) < 1e-6) continue;
                        const float ur = float(rx0 / rz0);
                        const float vr = float(ry0 / rz0);
                        const float dx = ur - float(x);
                        const float dy = vr - float(y);
                        if (dx * dx + dy * dy >= 1.0f) continue;  // geo_pixel_thres = 1.0 px
                        if (std::abs(float(zr) - dr) >= 0.01f * dr) continue;  // geo_depth_thres = 0.01

                        geoCount[p] += 1;
                        depthSum[p] += float(zr);
                    }
                }
            });
        }

        // Compute fused depth map for this view (used for local oriented normal estimation).
        for (size_t p = 0; p < fusedDepth.size(); ++p) {
            if (refRes.photoOk[p] && geoCount[p] >= minGeoAgree) {
                fusedDepth[p] = depthSum[p] / float(geoCount[p] + 1);
            } else {
                fusedDepth[p] = 0.0f;
            }
        }

        const cv::Matx33d Rt = ref.R.t();
        const double invFx = 1.0 / ref.K(0, 0), invFy = 1.0 / ref.K(1, 1);
        const double cx = ref.K(0, 2), cy = ref.K(1, 2);
        const double invVoxel = 1.0 / voxel;

        auto camPt = [&](int x, int y, float z) -> cv::Vec3d {
            return cv::Vec3d((double(x) - cx) * invFx * z, (double(y) - cy) * invFy * z, double(z));
        };

        for (int y = 1; y < kH - 1; ++y) {
            const cv::Vec3b* rgbRow = ref.rgb8u.ptr<cv::Vec3b>(y);
            for (int x = 1; x < kW - 1; ++x) {
                const size_t p = size_t(y) * kW + x;
                const float z = fusedDepth[p];
                if (z <= 0.0f) continue;
                const cv::Vec3d P = camPt(x, y, z);
                const cv::Vec3d Xw = Rt * (P - ref.t);
                if (!std::isfinite(Xw[0]) || !std::isfinite(Xw[1]) || !std::isfinite(Xw[2])) continue;
                if (cv::norm(Xw) > maxRadius) continue;

                // Estimate local camera-frame normal from neighboring valid fused depths.
                const float zL = fusedDepth[p - 1], zR = fusedDepth[p + 1];
                const float zU = fusedDepth[p - kW], zD = fusedDepth[p + kW];
                cv::Vec3d nc = -P / std::max(cv::norm(P), 1e-6);
                if (zL > 0.0f && zR > 0.0f && zU > 0.0f && zD > 0.0f &&
                    std::abs(zR - zL) < 0.06f * z && std::abs(zD - zU) < 0.06f * z) {
                    const cv::Vec3d dX = camPt(x + 1, y, zR) - camPt(x - 1, y, zL);
                    const cv::Vec3d dY = camPt(x, y + 1, zD) - camPt(x, y - 1, zU);
                    cv::Vec3d nCross = dY.cross(dX);
                    const double nLen = cv::norm(nCross);
                    if (nLen > 1e-9) {
                        nCross /= nLen;
                        if (nCross.dot(P) > 0.0) nCross = -nCross;
                        nc = nCross;
                    }
                }
                const cv::Vec3d nw = Rt * nc;

                const int64_t ix = int64_t(std::floor(Xw[0] * invVoxel));
                const int64_t iy = int64_t(std::floor(Xw[1] * invVoxel));
                const int64_t iz = int64_t(std::floor(Xw[2] * invVoxel));
                const uint64_t key =
                    (uint64_t(ix & 0x1FFFFF) << 42) | (uint64_t(iy & 0x1FFFFF) << 21) | uint64_t(iz & 0x1FFFFF);
                auto it = voxelIdx.find(key);
                int vi;
                if (it == voxelIdx.end()) {
                    vi = int(voxels.size());
                    voxelIdx.emplace(key, vi);
                    voxels.emplace_back();
                } else {
                    vi = it->second;
                }
                Voxel& vx = voxels[vi];
                vx.X[0] += float(Xw[0]); vx.X[1] += float(Xw[1]); vx.X[2] += float(Xw[2]);
                vx.n[0] += float(nw[0]); vx.n[1] += float(nw[1]); vx.n[2] += float(nw[2]);
                const cv::Vec3b& c = rgbRow[x];
                vx.c[0] += float(c[0]); vx.c[1] += float(c[1]); vx.c[2] += float(c[2]);
                vx.count++;
                rawFusedPts++;
            }
        }
    }

    std::vector<DensePoint> out;
    out.reserve(voxels.size());
    for (const auto& v : voxels) {
        if (v.count <= 0) continue;
        const float inv = 1.0f / float(v.count);
        cv::Vec3f n(v.n[0], v.n[1], v.n[2]);
        const float nl = cv::norm(n);
        if (nl > 1e-6f) n /= nl; else n = cv::Vec3f(0, 0, 1);
        DensePoint pt;
        pt.X = cv::Vec3f(v.X[0] * inv, v.X[1] * inv, v.X[2] * inv);
        pt.n = n;
        pt.rgb = cv::Vec3b(cv::saturate_cast<uchar>(v.c[0] * inv),
                           cv::saturate_cast<uchar>(v.c[1] * inv),
                           cv::saturate_cast<uchar>(v.c[2] * inv));
        out.push_back(pt);
    }

    // Deterministic Fisher-Yates shuffle so downstream stride subsampling covers the scene uniformly.
    XorShift32 shufRng(42u);
    for (size_t i = out.size(); i > 1; --i) {
        const size_t j = size_t(shufRng.next()) % i;
        std::swap(out[i - 1], out[j]);
    }

    const double elapsedSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tTotal0).count();
    DLOGI("CasDiffMVS finished %d views in %.1fs: raw=%zu -> voxel=%.1fmm -> %zu oriented points",
          N, elapsedSec, rawFusedPts, voxel * 1000.0, out.size());
    return out;
}

}  // namespace parallax
