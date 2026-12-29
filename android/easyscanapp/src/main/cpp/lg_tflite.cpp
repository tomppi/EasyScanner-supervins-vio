#include "lg_tflite.h"

#include <jni.h>
#include <android/log.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <atomic>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include <sys/stat.h>

#include "tensorflow/lite/core/c/c_api.h"
#include "QnnTFLiteDelegate.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "LGTFLITE", __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, "LGTFLITE", __VA_ARGS__)

namespace {
constexpr int DEFAULT_MAX_KP = 200;
constexpr int HARD_MAX_KP = 1024;
constexpr int DESC_DIM = 64;
constexpr int POS_HALF_LEGACY = 48;
constexpr int POS_HALF_T2 = 32;
constexpr float V4_MASK_NEG = -32.0f;

// Learned 2D positional encoding projection W_pos [48, 2] extracted from legacy XFeat LighterGlue (D=96).
static constexpr float kLgWPos[POS_HALF_LEGACY][2] = {
  {0.000180963631f, 0.000322296401f}, {0.00132276968f, -0.000146895909f},
  {0.000279494678f, -0.00797594432f}, {0.00300775259f, 0.000201620744f},
  {0.00531384489f, 0.00322874635f}, {-0.00142061955f, 0.00432579545f},
  {-0.000224502204f, -0.0150775835f}, {0.0131059801f, 0.00519291498f},
  {0.00100195687f, -0.00321737304f}, {-0.00175230845f, 0.000204300086f},
  {0.00170401146f, 0.00318110618f}, {-0.00276479148f, 0.000404699327f},
  {-0.000543198956f, -0.000474801986f}, {-0.000174522618f, -0.00156666548f},
  {0.0143766496f, -0.00367915072f}, {-0.000529684999f, 2.04693497e-05f},
  {-0.000901414955f, 0.000207985504f}, {-0.00130221061f, 0.000427601626f},
  {-0.00756386016f, 0.00328904367f}, {-0.00101702893f, 0.000165493271f},
  {0.00238497276f, 0.00128842227f}, {0.00274694851f, 0.00250808406f},
  {-3.07355913e-05f, 9.57586963e-05f}, {-0.00166032277f, -0.00474981498f},
  {-0.000798909576f, 0.00082793273f}, {0.0020734088f, -0.00256189308f},
  {-0.00293640303f, 0.00521521596f}, {0.00299505028f, -0.00346138305f},
  {1.05669242e-05f, 0.00272108684f}, {0.000196953144f, 5.19269961e-05f},
  {-0.00583012728f, -0.00154123607f}, {-0.00261002639f, 0.000845410861f},
  {0.000321407919f, 0.00105486962f}, {-0.00113320479f, -0.00010518817f},
  {0.000606454443f, -0.00304761203f}, {-0.0038226624f, 0.00155084755f},
  {-0.00123772013f, 0.00163361547f}, {-0.00132910965f, 0.00299977208f},
  {0.000268007308f, -0.00133938319f}, {0.00366805191f, 0.000826530915f},
  {0.00274955505f, -0.000274518941f}, {-0.00442951312f, 0.000863196619f},
  {0.000179921626f, 0.00400822796f}, {0.000138739066f, 0.000957153214f},
  {0.00166669267f, 0.003427858f}, {0.00137139973f, -0.000228008095f},
  {0.00144370855f, 0.0028444354f}, {-0.00484415377f, 0.0036845163f},
};

// Learned 2D positional encoding projection W_pos [32, 2] for HTP-native Tier 2 LighterGlue (4L, D=64, H=1, FP16).
static constexpr float kLgWPosTier2[POS_HALF_T2][2] = {
  {0.0010596005f, 0.00731211109f}, {0.00508804619f, 0.000198624301f},
  {0.000121681631f, -0.00416812766f}, {-4.9576076e-05f, -0.0183916818f},
  {0.00102405075f, -0.0138134882f}, {-0.0045019486f, 0.00385375926f},
  {-0.000844045251f, -0.00468739448f}, {-0.00473916857f, -0.00371690257f},
  {0.000826304662f, 0.0372676216f}, {-0.00105315633f, -0.00678515853f},
  {0.00222999603f, -0.000421857403f}, {-0.00425407384f, 0.00176674954f},
  {0.0147526776f, -0.000183149547f}, {-0.00947622303f, -0.00396660995f},
  {-0.00430951966f, 0.00311748637f}, {-0.00545330578f, 0.00161364954f},
  {0.000521269336f, -0.00618827296f}, {-0.000718340219f, -0.00491055241f},
  {-0.00220551318f, 0.0021573524f}, {-0.000658956589f, -0.00535323936f},
  {0.000165604011f, -0.00525250752f}, {0.000747782353f, 0.00253941282f},
  {-0.0017519031f, 0.00528607517f}, {-0.00526844803f, 0.000547161675f},
  {-0.00393218733f, -0.000701960991f}, {-0.00139078964f, -0.00395350624f},
  {0.0287454184f, -0.00923814811f}, {-0.00113085785f, 0.00448647514f},
  {0.000372863811f, -0.000171752545f}, {0.00359538943f, 0.00106415909f},
  {-0.00403363397f, -0.00271686609f}, {0.00229234248f, -0.00444641849f},
};

std::atomic<float> g_vio_score_thresh{0.08f};
std::atomic<float> g_loop_score_thresh{0.12f};
std::atomic<float> g_last_vio_avg_score{0.0f};

struct LGEngine {
  TfLiteModel* model = nullptr;
  TfLiteInterpreter* interp = nullptr;
  TfLiteDelegate* qnn = nullptr;
  // Legacy 6-in / 2-out ABI (lighterglue.tflite)
  TfLiteTensor* kp0 = nullptr; TfLiteTensor* d0 = nullptr; TfLiteTensor* n0 = nullptr;
  TfLiteTensor* kp1 = nullptr; TfLiteTensor* d1 = nullptr; TfLiteTensor* n1 = nullptr;
  TfLiteTensor* matches0 = nullptr;
  TfLiteTensor* mscores0 = nullptr;
  // Batched v4 HMX/W8A8 or W8A16 5-in / 1-out ABI (lighterglue_tier2_w8a8.tflite / lighterglue_w8a16.tflite)
  bool isV4 = false;
  int maxKp = DEFAULT_MAX_KP;
  int posHalf = POS_HALF_LEGACY;
  TfLiteTensor* v4_desc = nullptr;   // [1, 2, maxKp, 64]
  TfLiteTensor* v4_cos = nullptr;    // [1, 2, maxKp, posHalf]
  TfLiteTensor* v4_sin = nullptr;    // [1, 2, maxKp, posHalf]
  TfLiteTensor* v4_mask = nullptr;   // [1, 2, 1, maxKp]
  TfLiteTensor* v4_valid = nullptr;  // [1, 2, maxKp, 1]
  const TfLiteTensor* v4_scores = nullptr;  // [1, maxKp, maxKp]
  // Pre-allocated heap staging buffers (MUST NOT live on Android's 1 MB HandlerThread stack).
  std::vector<float> kp0buf = std::vector<float>(DEFAULT_MAX_KP * 2, 0.f);
  std::vector<float> kp1buf = std::vector<float>(DEFAULT_MAX_KP * 2, 0.f);
  std::vector<float> d0buf = std::vector<float>(DEFAULT_MAX_KP * DESC_DIM, 0.f);
  std::vector<float> d1buf = std::vector<float>(DEFAULT_MAX_KP * DESC_DIM, 0.f);
  std::vector<int32_t> m0 = std::vector<int32_t>(DEFAULT_MAX_KP, -1);
  std::vector<float> ms0 = std::vector<float>(DEFAULT_MAX_KP, 0.f);
  std::vector<float> v4_scores_buf;
  std::vector<int> rowBestJ = std::vector<int>(DEFAULT_MAX_KP, -1);
  std::vector<float> rowBestV = std::vector<float>(DEFAULT_MAX_KP, -1.f);
  std::vector<int> rowBest2J = std::vector<int>(DEFAULT_MAX_KP, -1);
  std::vector<float> rowBest2V = std::vector<float>(DEFAULT_MAX_KP, -1.f);
  std::vector<float> rowSum = std::vector<float>(DEFAULT_MAX_KP, 0.f);
  std::vector<int> colBestI = std::vector<int>(DEFAULT_MAX_KP, -1);
  std::vector<float> colBestV = std::vector<float>(DEFAULT_MAX_KP, -1.f);
  std::vector<float> colBest2V = std::vector<float>(DEFAULT_MAX_KP, -1.f);
  struct MutualCand {
    int i;
    int j;
    float s;
    float margin;
  };
  std::vector<MutualCand> mutualCands;
  bool ready = false;
  bool usingQnn = false;
  std::string backendName = "CPU";
};

std::mutex g_lg_mtx;
std::atomic<bool> g_lg_ready{false};
std::atomic<bool> g_lg_qnn_ready{false};
std::atomic<int> g_lg_max_kp{DEFAULT_MAX_KP};
LGEngine* g_lg = nullptr;

// Atomic priority hint (`g_vio_vis_npu_busy`): set by live `vio-vis` around its
// RaCo -> XFeatDesc -> LighterGlue chain so background callers (`vio-loop`, Global BA,
// PatchMap) yield cleanly instead of jumping onto Hexagon HTP during microsecond gaps
// between stages. A condvar wakes waiting callers immediately when `vio-vis` clears the
// busy flag, capped at a single bounded 35 ms budget (no duplicate spin-sleeps).
constexpr int kMaxNpuBusyWaitMs = 35;
std::atomic<int> g_vio_vis_npu_busy{0};
std::mutex g_npu_busy_mtx;
std::condition_variable g_npu_busy_cv;

void waitForVioVisNpuIdle(int maxWaitMs) {
  if (maxWaitMs <= 0 || g_vio_vis_npu_busy.load(std::memory_order_acquire) == 0) {
    return;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(maxWaitMs);
  std::unique_lock<std::mutex> blk(g_npu_busy_mtx);
  g_npu_busy_cv.wait_until(blk, deadline, [] {
    return g_vio_vis_npu_busy.load(std::memory_order_acquire) == 0 ||
           !g_lg_ready.load(std::memory_order_acquire);
  });
}

std::string nameOf(const TfLiteTensor* t) {
  const char* n = TfLiteTensorName(t);
  return n ? std::string(n) : std::string();
}

void resizeStagingBuffers(LGEngine* e) {
  const size_t K = (size_t)std::max(16, std::min(HARD_MAX_KP, e->maxKp));
  e->kp0buf.assign(K * 2, 0.f);
  e->kp1buf.assign(K * 2, 0.f);
  e->d0buf.assign(K * DESC_DIM, 0.f);
  e->d1buf.assign(K * DESC_DIM, 0.f);
  e->m0.assign(K, -1);
  e->ms0.assign(K, 0.f);
  e->rowBestJ.assign(K, -1);
  e->rowBestV.assign(K, -1.f);
  e->rowBest2J.assign(K, -1);
  e->rowBest2V.assign(K, -1.f);
  e->rowSum.assign(K, 0.f);
  e->colBestI.assign(K, -1);
  e->colBestV.assign(K, -1.f);
  e->colBest2V.assign(K, -1.f);
  e->mutualCands.reserve(K);
  e->v4_scores_buf.clear();
}

void mapIO(LGEngine* e) {
  e->isV4 = false;
  e->maxKp = DEFAULT_MAX_KP;
  e->kp0 = e->d0 = e->n0 = e->kp1 = e->d1 = e->n1 = e->matches0 = e->mscores0 = nullptr;
  e->v4_desc = e->v4_cos = e->v4_sin = e->v4_mask = e->v4_valid = nullptr;
  e->v4_scores = nullptr;

  int ni = TfLiteInterpreterGetInputTensorCount(e->interp);
  int no = TfLiteInterpreterGetOutputTensorCount(e->interp);
  if (ni == 5 && no == 1) {
    e->isV4 = true;
    for (int i = 0; i < ni; i++) {
      auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, i));
      std::string n = nameOf(t);
      if (n.find("desc") != std::string::npos) e->v4_desc = t;
      else if (n.find("cos") != std::string::npos) e->v4_cos = t;
      else if (n.find("sin") != std::string::npos) e->v4_sin = t;
      else if (n.find("mask") != std::string::npos) e->v4_mask = t;
      else if (n.find("valid") != std::string::npos) e->v4_valid = t;
    }
    e->v4_scores = TfLiteInterpreterGetOutputTensor(e->interp, 0);
    if (e->v4_scores && TfLiteTensorNumDims(e->v4_scores) >= 2) {
      const int k = TfLiteTensorDim(e->v4_scores, 1);
      if (k >= 16 && k <= HARD_MAX_KP) e->maxKp = k;
    } else if (e->v4_desc && TfLiteTensorNumDims(e->v4_desc) >= 3) {
      const int k = TfLiteTensorDim(e->v4_desc, 2);
      if (k >= 16 && k <= HARD_MAX_KP) e->maxKp = k;
    }
    e->posHalf = POS_HALF_LEGACY;
    if (e->v4_cos && TfLiteTensorNumDims(e->v4_cos) >= 4) {
      const int ph = TfLiteTensorDim(e->v4_cos, 3);
      if (ph == POS_HALF_T2 || ph == POS_HALF_LEGACY) e->posHalf = ph;
    }
    resizeStagingBuffers(e);
    return;
  }

  for (int i = 0; i < ni; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetInputTensor(e->interp, i));
    std::string n = nameOf(t);
    if (n.find("num_keypoints0") != std::string::npos) e->n0 = t;
    else if (n.find("num_keypoints1") != std::string::npos) e->n1 = t;
    else if (n.find("keypoints0") != std::string::npos) e->kp0 = t;
    else if (n.find("keypoints1") != std::string::npos) e->kp1 = t;
    else if (n.find("descriptors0") != std::string::npos) e->d0 = t;
    else if (n.find("descriptors1") != std::string::npos) e->d1 = t;
  }
  if (e->kp0 && TfLiteTensorNumDims(e->kp0) >= 2) {
    const int k = TfLiteTensorDim(e->kp0, 1);
    if (k >= 16 && k <= HARD_MAX_KP) e->maxKp = k;
  }
  for (int i = 0; i < no; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, i));
    std::string n = nameOf(t);
    if (n.find("matches0") != std::string::npos) e->matches0 = t;
    else if (n.find("mscores0") != std::string::npos) e->mscores0 = t;
  }
  for (int i = 0; i < no; i++) {
    auto* t = const_cast<TfLiteTensor*>(TfLiteInterpreterGetOutputTensor(e->interp, i));
    if (!t) continue;
    TfLiteType ty = TfLiteTensorType(t);
    if (!e->matches0 && ty == kTfLiteInt32 && TfLiteTensorByteSize(t) == (size_t)e->maxKp * sizeof(int32_t)) {
      e->matches0 = t;
    } else if (!e->mscores0 && ty == kTfLiteFloat32 && TfLiteTensorByteSize(t) == (size_t)e->maxKp * sizeof(float)) {
      e->mscores0 = t;
    }
  }
  resizeStagingBuffers(e);
}

bool verifySizes(const LGEngine* e) {
  if (!e || e->maxKp < 16 || e->maxKp > HARD_MAX_KP) return false;
  const size_t K = (size_t)e->maxKp;
  if (e->isV4) {
    const size_t ph = (size_t)e->posHalf;
    return (e->posHalf == POS_HALF_T2 || e->posHalf == POS_HALF_LEGACY) &&
           e->v4_desc && e->v4_cos && e->v4_sin && e->v4_mask && e->v4_valid && e->v4_scores &&
           TfLiteTensorByteSize(e->v4_desc) == (size_t)2 * K * DESC_DIM * sizeof(float) &&
           TfLiteTensorByteSize(e->v4_cos) == (size_t)2 * K * ph * sizeof(float) &&
           TfLiteTensorByteSize(e->v4_sin) == (size_t)2 * K * ph * sizeof(float) &&
           TfLiteTensorByteSize(e->v4_mask) == (size_t)2 * K * sizeof(float) &&
           TfLiteTensorByteSize(e->v4_valid) == (size_t)2 * K * sizeof(float) &&
           TfLiteTensorByteSize(e->v4_scores) == K * K * sizeof(float);
  }
  return e->kp0 && e->d0 && e->n0 && e->kp1 && e->d1 && e->n1 && e->matches0 && e->mscores0 &&
         TfLiteTensorByteSize(e->kp0) == K * 2 * sizeof(float) &&
         TfLiteTensorByteSize(e->kp1) == K * 2 * sizeof(float) &&
         TfLiteTensorByteSize(e->d0) == K * DESC_DIM * sizeof(float) &&
         TfLiteTensorByteSize(e->d1) == K * DESC_DIM * sizeof(float) &&
         TfLiteTensorByteSize(e->n0) == sizeof(int32_t) &&
         TfLiteTensorByteSize(e->n1) == sizeof(int32_t) &&
         TfLiteTensorByteSize(e->matches0) == K * sizeof(int32_t) &&
         TfLiteTensorByteSize(e->mscores0) == K * sizeof(float);
}

// Fill v4 batched tensors directly into TfLite tensor memory (zero-copy) + compute O(K) RoPE cos/sin.
bool fillV4Inputs(LGEngine* e, const float* kp0, const float* desc0, int n0,
                  const float* kp1, const float* desc1, int n1) {
  auto* dPtr = static_cast<float*>(TfLiteTensorData(e->v4_desc));
  auto* cPtr = static_cast<float*>(TfLiteTensorData(e->v4_cos));
  auto* sPtr = static_cast<float*>(TfLiteTensorData(e->v4_sin));
  auto* mPtr = static_cast<float*>(TfLiteTensorData(e->v4_mask));
  auto* vPtr = static_cast<float*>(TfLiteTensorData(e->v4_valid));
  if (!dPtr || !cPtr || !sPtr || !mPtr || !vPtr) return false;
  const int K = e->maxKp;
  const int posHalf = e->posHalf;
  const float (*wPos)[2] = (posHalf == POS_HALF_T2) ? kLgWPosTier2 : kLgWPos;

  auto fillOne = [&](int slot, const float* kp, const float* desc, int n) {
    float* dOut = dPtr + (size_t)slot * K * DESC_DIM;
    float* cOut = cPtr + (size_t)slot * K * posHalf;
    float* sOut = sPtr + (size_t)slot * K * posHalf;
    float* mOut = mPtr + (size_t)slot * K;
    float* vOut = vPtr + (size_t)slot * K;

    std::memcpy(dOut, desc, (size_t)n * DESC_DIM * sizeof(float));
    if (n < K) {
      std::memset(dOut + (size_t)n * DESC_DIM, 0, (size_t)(K - n) * DESC_DIM * sizeof(float));
    }

    for (int i = 0; i < n; ++i) {
      const float x = kp[2 * i] - 320.0f;
      const float y = kp[2 * i + 1] - 240.0f;
      float* ci = cOut + (size_t)i * posHalf;
      float* si = sOut + (size_t)i * posHalf;
      for (int p = 0; p < posHalf; ++p) {
        const float ang = x * wPos[p][0] + y * wPos[p][1];
        sincosf(ang, &si[p], &ci[p]);
      }
      mOut[i] = 0.0f;
      vOut[i] = 1.0f;
    }
    if (n < K) {
      const int rem = K - n;
      float* cPad = cOut + (size_t)n * posHalf;
      float* sPad = sOut + (size_t)n * posHalf;
      const int remPos = rem * posHalf;
      for (int k = 0; k < remPos; ++k) {
        cPad[k] = 1.0f;
        sPad[k] = 0.0f;
      }
      for (int i = n; i < K; ++i) {
        mOut[i] = V4_MASK_NEG;
        vOut[i] = 0.0f;
      }
    }
  };

  fillOne(0, kp0, desc0, n0);
  fillOne(1, kp1, desc1, n1);
  return true;
}

bool sanityCheckV4(LGEngine* e) {
  // Full-scale N=128 noisy-descriptor sanity check: catches HTP quantization/compiler collapse
  // at realistic attention density (unlike a tiny N=16 identical-vector check).
  constexpr int N = 128;
  std::vector<float> kp0(N * 2), kp1(N * 2);
  std::vector<float> d0(N * DESC_DIM), d1(N * DESC_DIM);
  uint32_t seed = 0x12345678u;
  auto nextf = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    return ((float)(seed >> 8) / 16777216.0f) * 2.0f - 1.0f;
  };
  for (int i = 0; i < N; ++i) {
    kp0[2 * i] = 40.0f + (float)(i % 16) * 37.0f;
    kp0[2 * i + 1] = 40.0f + (float)(i / 16) * 52.0f;
    kp1[2 * i] = kp0[2 * i] + 2.0f * nextf();
    kp1[2 * i + 1] = kp0[2 * i + 1] + 2.0f * nextf();
    float s2 = 0.0f;
    for (int c = 0; c < DESC_DIM; ++c) {
      const float v = nextf();
      d0[i * DESC_DIM + c] = v;
      s2 += v * v;
    }
    const float inv0 = 1.0f / std::sqrt(s2 + 1e-6f);
    float s2_1 = 0.0f;
    for (int c = 0; c < DESC_DIM; ++c) {
      d0[i * DESC_DIM + c] *= inv0;
      const float v1 = d0[i * DESC_DIM + c] + 0.08f * nextf();
      d1[i * DESC_DIM + c] = v1;
      s2_1 += v1 * v1;
    }
    const float inv1 = 1.0f / std::sqrt(s2_1 + 1e-6f);
    for (int c = 0; c < DESC_DIM; ++c) {
      d1[i * DESC_DIM + c] *= inv1;
    }
  }
  if (!fillV4Inputs(e, kp0.data(), d0.data(), N, kp1.data(), d1.data(), N)) return false;
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) return false;
  const int K = e->maxKp;
  const auto* scores = static_cast<const float*>(TfLiteTensorData(e->v4_scores));
  if (!scores) {
    if (e->v4_scores_buf.size() != (size_t)K * K) e->v4_scores_buf.resize((size_t)K * K);
    if (TfLiteTensorCopyToBuffer(e->v4_scores, e->v4_scores_buf.data(), e->v4_scores_buf.size() * sizeof(float)) != kTfLiteOk) {
      return false;
    }
    scores = e->v4_scores_buf.data();
  }
  int diagHits = 0;
  float maxS = 0.0f;
  float diagSum = 0.0f;
  for (int i = 0; i < N; ++i) {
    const float* row = scores + (size_t)i * K;
    int bestJ = -1;
    float bestV = -1.0f;
    for (int j = 0; j < N; ++j) {
      const float v = row[j];
      if (!std::isfinite(v)) return false;
      if (v > bestV) { bestV = v; bestJ = j; }
    }
    if (bestV > maxS) maxS = bestV;
    diagSum += row[i];
    if (bestJ == i && bestV > 0.10f) diagHits++;
  }
  LOG("LighterGlue v4 sanity check [%s, maxKp=%d]: diagHits=%d/%d meanDiag=%.3f maxScore=%.3f",
      e->backendName.c_str(), K, diagHits, N, diagSum / (float)N, maxS);
  return diagHits >= 85 && maxS > 0.40f;
}
bool initQnnCascade(LGEngine* e, const char* libDir, const char* modelPath,
                    const std::string& tokenPrefix, std::chrono::steady_clock::time_point t0,
                    bool allowHtp = true, bool quantizedHtp = false) {
  std::string skelDir(libDir ? libDir : "");
  std::string modelStr(modelPath ? modelPath : "");
  auto slash = modelStr.find_last_of('/');
  std::string cacheDir = (slash != std::string::npos ? modelStr.substr(0, slash) : ".") + "/qnn-cache";
  mkdir(cacheDir.c_str(), 0755);
  std::string baseName = (slash != std::string::npos ? modelStr.substr(slash + 1) : modelStr);

  auto tryDelegate = [&](const char* label, TfLiteQnnDelegateOptions& qopt) -> bool {
    TfLiteDelegate* del = TfLiteQnnDelegateCreate(&qopt);
    if (!del) return false;
    auto* opts = TfLiteInterpreterOptionsCreate();
    TfLiteInterpreterOptionsSetNumThreads(opts, 4);
    TfLiteInterpreterOptionsAddDelegate(opts, del);
    TfLiteInterpreter* interp = TfLiteInterpreterCreate(e->model, opts);
    TfLiteInterpreterOptionsDelete(opts);
    if (interp && TfLiteInterpreterAllocateTensors(interp) == kTfLiteOk) {
      e->qnn = del;
      e->interp = interp;
      e->usingQnn = true;
      e->backendName = label;
      mapIO(e);
      if (verifySizes(e) && (!e->isV4 || sanityCheckV4(e))) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        LOG("LighterGlue %s delegate ready in %.0f ms (v4=%d, maxKp=%d)", label, ms, e->isV4 ? 1 : 0, e->maxKp);
        return true;
      }
      LOGW("LighterGlue %s failed contract/sanity check; trying next tier", label);
      TfLiteInterpreterDelete(interp);
      TfLiteQnnDelegateDelete(del);
      e->interp = nullptr;
      e->qnn = nullptr;
      e->usingQnn = false;
      e->backendName = "CPU";
      return false;
    }
    if (interp) TfLiteInterpreterDelete(interp);
    TfLiteQnnDelegateDelete(del);
    return false;
  };

  if (allowHtp) {
    const bool isT2Fp16 = (baseName.find("t2_fp16") != std::string::npos) ||
                          (baseName.find("tier2_fp16") != std::string::npos);
    const bool isW8A8 = (baseName.find("w8a8") != std::string::npos);
    const TfLiteQnnDelegateHtpPrecision prec = quantizedHtp ? kHtpQuantized : kHtpFp16;
    const char* htpLabel = isT2Fp16 ? "QNN-HTP-T2-FP16"
        : (isW8A8 ? "QNN-HTP-T2-W8A8" : (quantizedHtp ? "QNN-HTP-W8A16" : "QNN-HTP-FP16"));
    const char* htpSignedLabel = isT2Fp16 ? "QNN-HTP-T2-FP16-S"
        : (isW8A8 ? "QNN-HTP-T2-W8A8-S" : (quantizedHtp ? "QNN-HTP-W8A16-S" : "QNN-HTP-Signed"));
    const std::string ver = isT2Fp16 ? "_t2_fp16_200"
        : (isW8A8 ? "_t2_w8a8_200" : (quantizedHtp ? "_v4_q200" : "_200_v3"));
    // Tier 1a: QNN Hexagon HTP O3 + HMX + 8 MB VTCM + 4 HVX threads (Unsigned PD; DLBC unsupported on HTP V73).
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = tokenPrefix + baseName + ver + "_o3";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = prec;
      qopt.htp_options.pd_session = kHtpUnsignedPd;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInferenceO3;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryDelegate(htpLabel, qopt)) return true;
    }
    // Tier 1b: QNN Hexagon HTP O2 fallback (Unsigned PD).
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = tokenPrefix + baseName + ver + "_o2";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = prec;
      qopt.htp_options.pd_session = kHtpUnsignedPd;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryDelegate(htpLabel, qopt)) return true;
    }
    // Tier 2: QNN Hexagon HTP (Signed PD fallback).
    {
      auto qopt = TfLiteQnnDelegateOptionsDefault();
      qopt.backend_type = kHtpBackend;
      std::string backend = skelDir + "/libQnnHtp.so";
      std::string token = tokenPrefix + baseName + ver + "_signed";
      qopt.library_path = backend.c_str();
      qopt.skel_library_dir = skelDir.c_str();
      qopt.cache_dir = cacheDir.c_str();
      qopt.model_token = token.c_str();
      qopt.htp_options.performance_mode = kHtpBalanced;
      qopt.htp_options.precision = prec;
      qopt.htp_options.pd_session = kHtpSignedPd;
      qopt.htp_options.useConvHmx = true;
      qopt.htp_options.useFoldRelu = true;
      qopt.htp_options.vtcm_size = 8;
      qopt.htp_options.num_hvx_threads = 4;
      qopt.htp_options.optimization_strategy = kHtpOptimizeForInference;
      qopt.graph_priority = kQnnPriorityHigh;
      qopt.log_level = kLogLevelWarn;
      if (tryDelegate(htpSignedLabel, qopt)) return true;
    }
    if (quantizedHtp) return false;
  }
  // Tier 3 (or Tier 1 when allowHtp=false): QNN Adreno GPU FP16.
  {
    auto qopt = TfLiteQnnDelegateOptionsDefault();
    qopt.backend_type = kGpuBackend;
    std::string backend = skelDir + "/libQnnGpu.so";
    std::string gpuCache = cacheDir + (allowHtp ? "/gpu_200" : "/gpu_loop_200");
    mkdir(gpuCache.c_str(), 0755);
    qopt.library_path = backend.c_str();
    qopt.gpu_options.precision = kGpuFp16;
    qopt.gpu_options.performance_mode = kGpuHigh;
    qopt.gpu_options.kernel_repo_dir = gpuCache.c_str();
    qopt.log_level = kLogLevelWarn;
    if (tryDelegate("QNN-GPU", qopt)) return true;
  }
  return false;
}
}  // namespace

extern "C" int sp_lightglue_init(const char* libDir, const char* modelPath) {
  std::lock_guard<std::mutex> lck(g_lg_mtx);
  if (g_lg && g_lg->ready) {
    g_lg_ready.store(true, std::memory_order_release);
    g_lg_qnn_ready.store(g_lg->usingQnn, std::memory_order_release);
    return 0;
  }
  auto t0 = std::chrono::steady_clock::now();
  auto* e = new LGEngine();
  e->model = TfLiteModelCreateFromFile(modelPath);
  if (!e->model) { LOGW("model create failed: %s", modelPath ? modelPath : "null"); delete e; return -1; }

  const std::string pathStr(modelPath ? modelPath : "");
  const bool wantQuantHtp = (pathStr.find("w8a16") != std::string::npos) ||
                            (pathStr.find("w8a8") != std::string::npos);

  if (!initQnnCascade(e, libDir, modelPath, "xfeat_lg_", t0, /*allowHtp=*/true, /*quantizedHtp=*/wantQuantHtp)) {
    __android_log_print(
        ANDROID_LOG_ERROR, "LGTFLITE",
        "LighterGlue QNN HTP/GPU delegate FAILED (w8a16=%d) — CPU XNNPACK fallback disabled!",
        wantQuantHtp ? 1 : 0);
    TfLiteModelDelete(e->model);
    delete e;
    return wantQuantHtp ? -5 : -2;
  }

  e->ready = true;
  g_lg = e;
  g_lg_max_kp.store(e->maxKp, std::memory_order_release);
  g_lg_ready.store(true, std::memory_order_release);
  g_lg_qnn_ready.store(e->usingQnn, std::memory_order_release);
  LOG("LighterGlue ready (backend=%s, v4=%d, maxKp=%d)", e->backendName.c_str(), e->isV4 ? 1 : 0, e->maxKp);
  return 0;
}

extern "C" int sp_lightglue_ready() {
  // Lock-free atomic check covering both QNN and CPU fallback (sp_lightglue_try_match_scored still
  // checks g_lg_qnn_ready so 2-World only borrows HTP and never stalls live VIO on CPU).
  return g_lg_ready.load(std::memory_order_acquire) ? 1 : 0;
}

extern "C" int sp_lightglue_max_kp() {
  return g_lg_max_kp.load(std::memory_order_acquire);
}

namespace {
int matchPrimaryLocked(LGEngine* e,
                       const float* kp0, const float* desc0, int n0,
                       const float* kp1, const float* desc1, int n1,
                       float thresh, int* pairs, float* outScores,
                       int maxPairs, bool updateVioStats,
                       LgMatchMatrixExtras* extras = nullptr) {
  if (!e || !e->ready || !kp0 || !desc0 || !kp1 || !desc1 || !pairs || maxPairs <= 0) return 0;
  if (n0 <= 0 || n1 <= 0) return 0;
  const int K = e->maxKp;
  if (n0 > K) n0 = K;
  if (n1 > K) n1 = K;
  const int altLimit = (extras != nullptr)
      ? ((extras->alt_cap > 0) ? std::min(n0, extras->alt_cap) : n0)
      : 0;

  if (e->isV4) {
    auto tPrep0 = std::chrono::steady_clock::now();
    if (!fillV4Inputs(e, kp0, desc0, n0, kp1, desc1, n1)) {
      LOGW("fillV4Inputs failed");
      return 0;
    }
    auto t0 = std::chrono::steady_clock::now();
    if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) {
      LOGW("TfLiteInterpreterInvoke (v4) failed");
      return 0;
    }
    auto t1 = std::chrono::steady_clock::now();
    const auto* scores = static_cast<const float*>(TfLiteTensorData(e->v4_scores));
    if (!scores) {
      if (e->v4_scores_buf.size() != (size_t)K * K) {
        e->v4_scores_buf.resize((size_t)K * K);
      }
      if (TfLiteTensorCopyToBuffer(e->v4_scores, e->v4_scores_buf.data(), e->v4_scores_buf.size() * sizeof(float)) != kTfLiteOk) {
        return 0;
      }
      scores = e->v4_scores_buf.data();
    }

    // Single-pass row & column top-2 argmax + row marginal matchability over active [n0 x n1]
    // submatrix already in RAM (zero extra NPU MACs).
    int* rowBestJ = e->rowBestJ.data();
    float* rowBestV = e->rowBestV.data();
    int* rowBest2J = e->rowBest2J.data();
    float* rowBest2V = e->rowBest2V.data();
    float* rowSum = e->rowSum.data();
    int* colBestI = e->colBestI.data();
    float* colBestV = e->colBestV.data();
    float* colBest2V = e->colBest2V.data();
    for (int j = 0; j < n1; ++j) {
      colBestI[j] = -1;
      colBestV[j] = -1.0f;
      colBest2V[j] = -1.0f;
    }
    for (int i = 0; i < n0; ++i) {
      const float* row = scores + (size_t)i * K;
      int bj = -1, bj2 = -1;
      float bv = -1.0f, bv2 = -1.0f;
      float rsum = 0.0f;
      for (int j = 0; j < n1; ++j) {
        const float v = row[j];
        if (!std::isfinite(v)) continue;
        if (v > 0.0f) rsum += v;
        if (v > bv) {
          bv2 = bv;
          bj2 = bj;
          bv = v;
          bj = j;
        } else if (v > bv2) {
          bv2 = v;
          bj2 = j;
        }
        if (v > colBestV[j]) {
          colBest2V[j] = colBestV[j];
          colBestV[j] = v;
          colBestI[j] = i;
        } else if (v > colBest2V[j]) {
          colBest2V[j] = v;
        }
      }
      rowBestJ[i] = bj;
      rowBestV[i] = bv;
      rowBest2J[i] = bj2;
      rowBest2V[i] = bv2;
      rowSum[i] = rsum;
    }

    if (extras != nullptr) {
      constexpr float kMinAltScore = 0.04f;
      for (int i = 0; i < altLimit; ++i) {
        if (extras->matchability0) {
          extras->matchability0[i] = rowSum[i];
        }
        const bool haveAlt = (rowBest2J[i] >= 0 && rowBest2J[i] < n1 && rowBest2V[i] >= kMinAltScore);
        if (extras->alt_idx1) {
          extras->alt_idx1[i] = haveAlt ? rowBest2J[i] : -1;
        }
        if (extras->alt_score) {
          extras->alt_score[i] = haveAlt ? rowBest2V[i] : 0.0f;
        }
      }
    }

    e->mutualCands.clear();
    int raw_valid = 0;
    float max_s = 0.f;
    for (int i = 0; i < n0; ++i) {
      const int j = rowBestJ[i];
      if (j >= 0 && j < n1 && colBestI[j] == i) {
        const float s = rowBestV[i];
        raw_valid++;
        if (s > max_s) max_s = s;
        if (s >= thresh) {
          const float r2 = (rowBest2V[i] > 0.0f) ? rowBest2V[i] : 0.0f;
          const float c2 = (colBest2V[j] > 0.0f) ? colBest2V[j] : 0.0f;
          const float margin = std::max(0.0f, s - std::max(r2, c2));
          e->mutualCands.push_back({i, j, s, margin});
        }
      }
    }
    // Sort returned mutual matches by descending confidence score (<5 us) so PoseLib PROSAC
    // works automatically for every caller (live frontend, loop closure, Pre-Scan lock, Global BA).
    std::sort(e->mutualCands.begin(), e->mutualCands.end(),
              [](const LGEngine::MutualCand& a, const LGEngine::MutualCand& b) {
                if (a.s != b.s) return a.s > b.s;
                return a.i < b.i;
              });
    const int count = std::min((int)e->mutualCands.size(), maxPairs);
    float score_sum = 0.f;
    for (int k = 0; k < count; ++k) {
      const auto& c = e->mutualCands[k];
      pairs[k * 2] = c.i;
      pairs[k * 2 + 1] = c.j;
      if (outScores) outScores[k] = c.s;
      if (extras) {
        if (extras->scores) extras->scores[k] = c.s;
        if (extras->margins) extras->margins[k] = c.margin;
      }
      score_sum += c.s;
    }
    auto t2 = std::chrono::steady_clock::now();
    if (updateVioStats) {
      const float avg_s = (count > 0) ? (score_sum / (float)count) : 0.f;
      g_last_vio_avg_score.store(avg_s, std::memory_order_relaxed);
      static int lg_v4_stat_cnt = 0;
      if (++lg_v4_stat_cnt % 30 == 1) {
        LOG("LighterGlue [%s K=%d] prep=%.2fms infer=%.2fms post=%.2fms n0=%d n1=%d raw=%d kept=%d thresh=%.2f avg=%.2f max=%.2f",
            e->backendName.c_str(), K,
            std::chrono::duration<double, std::milli>(t0 - tPrep0).count(),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count(),
            n0, n1, raw_valid, count, thresh, avg_s, max_s);
      }
    }
    return count;
  }

  std::fill(e->kp0buf.begin(), e->kp0buf.end(), 0.f);
  std::fill(e->kp1buf.begin(), e->kp1buf.end(), 0.f);
  std::fill(e->d0buf.begin(), e->d0buf.end(), 0.f);
  std::fill(e->d1buf.begin(), e->d1buf.end(), 0.f);
  std::memcpy(e->kp0buf.data(), kp0, (size_t)n0 * 2 * sizeof(float));
  std::memcpy(e->kp1buf.data(), kp1, (size_t)n1 * 2 * sizeof(float));
  std::memcpy(e->d0buf.data(), desc0, (size_t)n0 * DESC_DIM * sizeof(float));
  std::memcpy(e->d1buf.data(), desc1, (size_t)n1 * DESC_DIM * sizeof(float));
  int32_t c0 = n0;
  int32_t c1 = n1;
  if (TfLiteTensorCopyFromBuffer(e->kp0, e->kp0buf.data(), e->kp0buf.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(e->d0, e->d0buf.data(), e->d0buf.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(e->n0, &c0, sizeof(c0)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(e->kp1, e->kp1buf.data(), e->kp1buf.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(e->d1, e->d1buf.data(), e->d1buf.size() * sizeof(float)) != kTfLiteOk ||
      TfLiteTensorCopyFromBuffer(e->n1, &c1, sizeof(c1)) != kTfLiteOk) {
    LOGW("TfLiteTensorCopyFromBuffer failed");
    return 0;
  }
  auto t0 = std::chrono::steady_clock::now();
  if (TfLiteInterpreterInvoke(e->interp) != kTfLiteOk) {
    LOGW("TfLiteInterpreterInvoke failed");
    return 0;
  }
  const double inferMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (TfLiteTensorCopyToBuffer(e->matches0, e->m0.data(), e->m0.size() * sizeof(int32_t)) != kTfLiteOk ||
      TfLiteTensorCopyToBuffer(e->mscores0, e->ms0.data(), e->ms0.size() * sizeof(float)) != kTfLiteOk) {
    LOGW("TfLiteTensorCopyToBuffer failed");
    return 0;
  }
  if (extras != nullptr) {
    for (int i = 0; i < altLimit; ++i) {
      const bool valid = (e->m0[i] >= 0 && e->m0[i] < n1);
      if (extras->matchability0) extras->matchability0[i] = valid ? std::max(0.0f, e->ms0[i]) : 0.0f;
      if (extras->alt_idx1) extras->alt_idx1[i] = -1;
      if (extras->alt_score) extras->alt_score[i] = 0.0f;
    }
  }
  e->mutualCands.clear();
  int raw_valid = 0;
  float max_s = 0.f;
  for (int i = 0; i < n0; i++) {
    int32_t j = e->m0[i];
    if (j >= 0 && j < n1) {
      raw_valid++;
      const float s = e->ms0[i];
      if (s > max_s) max_s = s;
      if (s >= thresh) {
        e->mutualCands.push_back({i, (int)j, s, s});
      }
    }
  }
  std::sort(e->mutualCands.begin(), e->mutualCands.end(),
            [](const LGEngine::MutualCand& a, const LGEngine::MutualCand& b) {
              if (a.s != b.s) return a.s > b.s;
              return a.i < b.i;
            });
  const int count = std::min((int)e->mutualCands.size(), maxPairs);
  float score_sum = 0.f;
  for (int k = 0; k < count; ++k) {
    const auto& c = e->mutualCands[k];
    pairs[k * 2] = c.i;
    pairs[k * 2 + 1] = c.j;
    if (outScores) outScores[k] = c.s;
    if (extras) {
      if (extras->scores) extras->scores[k] = c.s;
      if (extras->margins) extras->margins[k] = c.margin;
    }
    score_sum += c.s;
  }
  if (updateVioStats) {
    const float avg_s = (count > 0) ? (score_sum / (float)count) : 0.f;
    g_last_vio_avg_score.store(avg_s, std::memory_order_relaxed);
    static int lg_stat_cnt = 0;
    if (++lg_stat_cnt % 30 == 1) {
      LOG("LighterGlue [%s] infer=%.2fms n0=%d n1=%d raw=%d kept=%d thresh=%.2f avg=%.2f max=%.2f",
          e->backendName.c_str(), inferMs, n0, n1, raw_valid, count, thresh, avg_s, max_s);
    }
  }
  return count;
}

int waitMatchScoredInternal(const float* kp0, const float* desc0, int n0,
                            const float* kp1, const float* desc1, int n1,
                            float scoreThresh, int* pairs, float* outScores,
                            int maxPairs, int maxWaitMs,
                            LgMatchMatrixExtras* extras = nullptr) {
  if (!g_lg_ready.load(std::memory_order_acquire)) return -2;
  waitForVioVisNpuIdle(maxWaitMs);
  std::lock_guard<std::mutex> lck(g_lg_mtx);
  if (!g_lg || !g_lg->ready) return -2;
  return matchPrimaryLocked(g_lg, kp0, desc0, n0, kp1, desc1, n1,
                            scoreThresh, pairs, outScores, maxPairs,
                            /*updateVioStats=*/false, extras);
}
}  // namespace

extern "C" int sp_lightglue_match(const float* kp0, const float* desc0, int n0,
                                  const float* kp1, const float* desc1, int n1,
                                  int* pairs, int maxPairs) {
  std::lock_guard<std::mutex> lck(g_lg_mtx);
  return matchPrimaryLocked(g_lg, kp0, desc0, n0, kp1, desc1, n1,
                            g_vio_score_thresh.load(std::memory_order_relaxed),
                            pairs, nullptr, maxPairs, /*updateVioStats=*/true, nullptr);
}

extern "C" int sp_lightglue_match_rich(const float* kp0, const float* desc0, int n0,
                                       const float* kp1, const float* desc1, int n1,
                                       int* pairs, float* outScores, int maxPairs,
                                       LgMatchMatrixExtras* extras) {
  std::lock_guard<std::mutex> lck(g_lg_mtx);
  return matchPrimaryLocked(g_lg, kp0, desc0, n0, kp1, desc1, n1,
                            g_vio_score_thresh.load(std::memory_order_relaxed),
                            pairs, outScores, maxPairs, /*updateVioStats=*/true, extras);
}

// Non-blocking borrow of the already-loaded QNN-HTP-W8A16 v4 LighterGlue (~7-11 ms) for 2-World
// SplatLock SfM / Render-and-Match. Returns >= 0 match count, -1 if HTP is currently busy with
// live VIO (caller skips without stalling), or -2 if QNN HTP is not initialized/active.
extern "C" int sp_lightglue_try_match_scored(const float* kp0, const float* desc0, int n0,
                                             const float* kp1, const float* desc1, int n1,
                                             float scoreThresh, int* pairs, float* outScores,
                                             int maxPairs) {
  if (!g_lg_qnn_ready.load(std::memory_order_acquire)) return -2;
  if (sp_npu_vio_vis_is_busy() != 0) return -1;
  std::unique_lock<std::mutex> lck(g_lg_mtx, std::try_to_lock);
  if (!lck.owns_lock()) return -1;
  if (!g_lg || !g_lg->ready || !g_lg->usingQnn) return -2;
  return matchPrimaryLocked(g_lg, kp0, desc0, n0, kp1, desc1, n1,
                            scoreThresh, pairs, outScores, maxPairs,
                            /*updateVioStats=*/false, nullptr);
}

// Blocking single-instance LighterGlue call (QNN-HTP W8A16 ~6.7 ms/pair on Fold5):
// yields with a single bounded wait (<= 35 ms, waking immediately on condvar) while live
// `vio-vis` is running RaCo -> XFeatDesc -> LighterGlue on HTP so background callers
// (PersistentVioMap relock, SplatLock, Global BA, vio-loop) never cause HTP queue spikes.
extern "C" int sp_lightglue_wait_match_scored(const float* kp0, const float* desc0, int n0,
                                              const float* kp1, const float* desc1, int n1,
                                              float scoreThresh, int* pairs, float* outScores,
                                              int maxPairs) {
  return waitMatchScoredInternal(
      kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs,
      kMaxNpuBusyWaitMs, nullptr);
}

extern "C" int sp_lightglue_wait_match_rich(const float* kp0, const float* desc0, int n0,
                                            const float* kp1, const float* desc1, int n1,
                                            float scoreThresh, int* pairs, float* outScores,
                                            int maxPairs, LgMatchMatrixExtras* extras) {
  return waitMatchScoredInternal(
      kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs,
      kMaxNpuBusyWaitMs, extras);
}

extern "C" float sp_lightglue_last_avg_score() {
  return g_last_vio_avg_score.load(std::memory_order_relaxed);
}

extern "C" void sp_lightglue_set_vio_threshold(float v) {
  g_vio_score_thresh.store(std::max(0.01f, std::min(0.9f, v)));
}

extern "C" void sp_lightglue_set_loop_threshold(float v) {
  g_loop_score_thresh.store(std::max(0.01f, std::min(0.9f, v)));
}

extern "C" void sp_lightglue_close() {
  {
    std::lock_guard<std::mutex> lck(g_lg_mtx);
    g_lg_ready.store(false, std::memory_order_release);
    g_lg_qnn_ready.store(false, std::memory_order_release);
    g_lg_max_kp.store(DEFAULT_MAX_KP, std::memory_order_release);
    if (g_lg) {
      auto* e = g_lg; g_lg = nullptr;
      if (e->interp) TfLiteInterpreterDelete(e->interp);
      if (e->qnn) TfLiteQnnDelegateDelete(e->qnn);
      if (e->model) TfLiteModelDelete(e->model);
      delete e;
    }
  }
  {
    std::lock_guard<std::mutex> blk(g_npu_busy_mtx);
  }
  g_npu_busy_cv.notify_all();
}

// ---------------------------------------------------------------------------
// Unified single-instance LighterGlue API for loop closure, Global BA,
// PatchMap, and 2-World SplatLock: all callers share the ONE primary Hexagon
// QNN-HTP W8A16 `g_lg` interpreter. No second CPU interpreter is ever allocated.
// ---------------------------------------------------------------------------
extern "C" void sp_npu_vio_vis_set_busy(int busy) {
  if (busy) {
    g_vio_vis_npu_busy.store(1, std::memory_order_release);
    return;
  }
  if (g_vio_vis_npu_busy.load(std::memory_order_acquire) == 0) return;
  {
    std::lock_guard<std::mutex> blk(g_npu_busy_mtx);
    g_vio_vis_npu_busy.store(0, std::memory_order_release);
  }
  g_npu_busy_cv.notify_all();
}

extern "C" int sp_npu_vio_vis_is_busy() {
  return g_vio_vis_npu_busy.load(std::memory_order_acquire);
}

extern "C" int sp_loop_lightglue_init(const char* libDir, const char* modelPath) {
  if (g_lg_ready.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lck(g_lg_mtx);
    if (g_lg && g_lg->ready) {
      LOG("LoopMatcher sharing primary LighterGlue (%s, single instance)", g_lg->backendName.c_str());
      return 0;
    }
  }
  return sp_lightglue_init(libDir, modelPath);
}

extern "C" int sp_loop_lightglue_ready() {
  return sp_lightglue_ready();
}

extern "C" int sp_loop_lightglue_match_scored(const float* kp0, const float* desc0, int n0,
                                              const float* kp1, const float* desc1, int n1,
                                              float scoreThresh, int* pairs, float* outScores,
                                              int maxPairs) {
  // Single bounded wait (<= kMaxNpuBusyWaitMs) via waitMatchScoredInternal; never double-waits.
  const int r = waitMatchScoredInternal(
      kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs,
      kMaxNpuBusyWaitMs);
  return (r < 0) ? 0 : r;
}

extern "C" int sp_loop_lightglue_try_match_scored(const float* kp0, const float* desc0, int n0,
                                                  const float* kp1, const float* desc1, int n1,
                                                  float scoreThresh, int* pairs, float* outScores,
                                                  int maxPairs) {
  return sp_lightglue_try_match_scored(
      kp0, desc0, n0, kp1, desc1, n1, scoreThresh, pairs, outScores, maxPairs);
}

extern "C" int sp_loop_lightglue_match(const float* kp0, const float* desc0, int n0,
                                       const float* kp1, const float* desc1, int n1,
                                       int* pairs, int maxPairs) {
  return sp_loop_lightglue_match_scored(
      kp0, desc0, n0, kp1, desc1, n1,
      g_loop_score_thresh.load(std::memory_order_relaxed),
      pairs, nullptr, maxPairs);
}

extern "C" void sp_loop_lightglue_close() {
  // Primary `g_lg` singleton is owned by sp_lightglue_close(); there is no second interpreter.
}

