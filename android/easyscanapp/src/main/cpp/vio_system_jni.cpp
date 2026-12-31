#include "vio_state.h"
#include "flight_log.h"
#include "neon_gray_downsample.h"

#include <chrono>

using namespace vio_internal;

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFlightLogSetFile(
    JNIEnv *env, jclass, jstring pathJ) {
  if (!pathJ) {
    supervins::flightLogSetFile(nullptr);
    return;
  }
  const char *raw = env->GetStringUTFChars(pathJ, nullptr);
  supervins::flightLogSetFile(raw);
  if (raw) env->ReleaseStringUTFChars(pathJ, raw);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFlightLogDrainEvents(
    JNIEnv *env, jclass, jlong afterSeq) {
  const std::string out = supervins::flightLogDrainEvents(static_cast<int64_t>(afterSeq));
  return out.empty() ? nullptr : env->NewStringUTF(out.c_str());
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeFlightLogGetStatuses(
    JNIEnv *env, jclass) {
  const std::string out = supervins::flightLogGetStatuses();
  return out.empty() ? nullptr : env->NewStringUTF(out.c_str());
}

/**
 * Streaming ARM64 NEON pixel-centered INTER_AREA grayscale downsampler for VIO (`1920x1440 -> 960x720`
 * exact 2x2; `1920x1440 -> 640x480` exact 3x3; `4080x3060`/`4000x3000` -> `960x720`/`1920x1440`
 * streaming NEON). Replaces OpenCV/Kotlin paths that stalled on fractional ratios.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDownsampleGray(
    JNIEnv *env, jclass,
    jbyteArray srcJ, jint srcStride, jint srcW, jint srcH,
    jbyteArray dstJ, jint dstW, jint dstH) {
  if (!srcJ || !dstJ || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || srcStride < srcW) {
    return JNI_FALSE;
  }
  const jsize srcLen = env->GetArrayLength(srcJ);
  const jsize dstLen = env->GetArrayLength(dstJ);
  const int64_t needSrc = (int64_t)(srcH - 1) * srcStride + srcW;
  const int64_t needDst = (int64_t)dstW * dstH;
  if (srcLen < needSrc || dstLen < needDst) return JNI_FALSE;

  thread_local std::vector<uint8_t> dsSrcScratch, dsDstScratch;
  if (static_cast<int64_t>(dsSrcScratch.size()) < needSrc) dsSrcScratch.resize(static_cast<size_t>(needSrc));
  if (static_cast<int64_t>(dsDstScratch.size()) < needDst) dsDstScratch.resize(static_cast<size_t>(needDst));
  env->GetByteArrayRegion(srcJ, 0, static_cast<jsize>(needSrc), reinterpret_cast<jbyte *>(dsSrcScratch.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }

  if (!supervins::downsampleGrayStreamingNeon(
          dsSrcScratch.data(), srcStride, srcW, srcH,
          dsDstScratch.data(), dstW, dstH,
          /*srcIsUncached=*/false)) {
    const cv::Mat srcMat(srcH, srcW, CV_8UC1, dsSrcScratch.data(), (size_t)srcStride);
    cv::Mat dstMat(dstH, dstW, CV_8UC1, dsDstScratch.data(), (size_t)dstW);
    if (srcW == dstW && srcH == dstH) {
      srcMat.copyTo(dstMat);
    } else if (srcW >= dstW * 2 && srcH >= dstH * 2) {
      cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_AREA);
    } else {
      cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_LINEAR);
    }
  }

  env->SetByteArrayRegion(dstJ, 0, static_cast<jsize>(needDst), reinterpret_cast<const jbyte *>(dsDstScratch.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }
  return JNI_TRUE;
}

/**
 * Single-pass streaming direct-ByteBuffer ARM64 NEON downsampler: reads each Camera2 Gralloc Y row
 * strictly ONCE sequentially into L1 cache (eliminating the ~240 ms uncached Gralloc bus stall of
 * OpenCV fractional `INTER_AREA` on 12 MP `4000x3000`/`4080x3060` streams) and writes the
 * downsampled `960x720` or `1920x1440` grayscale plane straight into a Java ring slot.
 */
extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeDownsampleGrayBuffer(
    JNIEnv *env, jclass,
    jobject srcBufJ, jint srcStride, jint srcW, jint srcH,
    jbyteArray dstJ, jint dstW, jint dstH) {
  if (!srcBufJ || !dstJ || srcW <= 0 || srcH <= 0 || dstW <= 0 || dstH <= 0 || srcStride < srcW) {
    return JNI_FALSE;
  }
  void *rawSrc = env->GetDirectBufferAddress(srcBufJ);
  const jlong srcCap = env->GetDirectBufferCapacity(srcBufJ);
  const jsize dstLen = env->GetArrayLength(dstJ);
  const int64_t needSrc = (int64_t)(srcH - 1) * srcStride + srcW;
  const int64_t needDst = (int64_t)dstW * dstH;
  if (!rawSrc || srcCap < needSrc || dstLen < needDst) return JNI_FALSE;

  const auto t0 = std::chrono::steady_clock::now();

  thread_local std::vector<uint8_t> dsBufDstScratch;
  if (static_cast<int64_t>(dsBufDstScratch.size()) < needDst) dsBufDstScratch.resize(static_cast<size_t>(needDst));

  const bool usedNeon = supervins::downsampleGrayStreamingNeon(
      reinterpret_cast<const uint8_t *>(rawSrc), srcStride, srcW, srcH,
      dsBufDstScratch.data(), dstW, dstH,
      /*srcIsUncached=*/true);
  if (!usedNeon) {
    // Copy uncached Camera2 Gralloc sequentially into cached RAM BEFORE OpenCV touches it.
    thread_local std::vector<uint8_t> dsBufCachedSrc;
    const size_t packedBytes = static_cast<size_t>(srcW) * static_cast<size_t>(srcH);
    if (dsBufCachedSrc.size() < packedBytes) dsBufCachedSrc.resize(packedBytes);
    const auto *srcBase = reinterpret_cast<const uint8_t *>(rawSrc);
    for (int y = 0; y < srcH; ++y) {
      std::memcpy(dsBufCachedSrc.data() + static_cast<size_t>(y) * srcW,
                  srcBase + static_cast<size_t>(y) * srcStride,
                  static_cast<size_t>(srcW));
    }
    const cv::Mat srcMat(srcH, srcW, CV_8UC1, dsBufCachedSrc.data(), (size_t)srcW);
    cv::Mat dstMat(dstH, dstW, CV_8UC1, dsBufDstScratch.data(), (size_t)dstW);
    if (srcW == dstW && srcH == dstH) {
      srcMat.copyTo(dstMat);
    } else if (srcW >= dstW * 2 && srcH >= dstH * 2) {
      cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_AREA);
    } else {
      cv::resize(srcMat, dstMat, cv::Size(dstW, dstH), 0.0, 0.0, cv::INTER_LINEAR);
    }
  }

  env->SetByteArrayRegion(dstJ, 0, static_cast<jsize>(needDst), reinterpret_cast<const jbyte *>(dsBufDstScratch.data()));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }

  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  struct DsStatSlot {
    int srcW = 0, dstW = 0;
    uint64_t calls = 0;
    double msSum = 0.0;
  };
  thread_local DsStatSlot stats[2];
  DsStatSlot *slot = nullptr;
  for (auto &s : stats) {
    if (s.srcW == srcW && s.dstW == dstW) {
      slot = &s;
      break;
    }
  }
  if (!slot) {
    slot = (stats[0].calls == 0) ? &stats[0] : ((stats[1].calls == 0) ? &stats[1] : &stats[0]);
    slot->srcW = srcW;
    slot->dstW = dstW;
    slot->calls = 0;
    slot->msSum = 0.0;
  }
  slot->calls++;
  slot->msSum += ms;
  if (slot->calls == 1u || (slot->calls % 120u) == 0u) {
    const double avgMs = (slot->calls == 1u) ? ms : (slot->msSum / 120.0);
    __android_log_print(
        ANDROID_LOG_INFO, "SuperVinsJni",
        "DownsampleGrayBuffer %dx%d -> %dx%d avg=%.2fms (%s, n=%llu)",
        srcW, srcH, dstW, dstH, avgMs, usedNeon ? "neon_stream" : "cv_cached",
        static_cast<unsigned long long>(slot->calls));
    if (slot->calls > 1u) slot->msSum = 0.0;
  }
  return JNI_TRUE;
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToPrime(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "vio-vis";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Park PRIME (cpu7) idle during live tracking to preserve `cpuss` thermal headroom.
  return (jint)supervins::pinCurrentThreadToCluster(supervins::vioVisCluster(), tag.c_str(), -8);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToBig(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "es-proc";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Park PRIME (cpu7) idle for thermal headroom: route laser frame coordinator (`es-proc`) onto
  // BIG_LASER (e.g. Fold5 cpu3..4 @ 2.80 GHz) at nice -6 (below vio-vis -8).
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_LASER, tag.c_str(), -6);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToLaserPrime(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "laser-worker";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // Keep PRIME (cpu7) completely parked offline for thermal headroom (A/B verified: routing
  // `es-proc` onto cpu7 spiked cpu-1-7 to 88.8 C and clamped cpu7 to 595 MHz):
  //   - Latency-critical `es-proc` (nice < 0) runs on `BIG_LASER` ({3,4}, nice -6)
  //   - Background laser helpers (USB I/O, plane I/O, CNN/orbit calib, nice >= 0) run on `LITTLE` ({0,1,2}).
  const auto cluster = (niceVal < 0) ? supervins::CpuCluster::BIG_LASER : supervins::CpuCluster::LITTLE;
  return (jint)supervins::pinCurrentThreadToCluster(cluster, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetVioVisNpuBusy(
    JNIEnv *, jclass, jboolean busy) {
  sp_npu_vio_vis_set_busy(busy ? 1 : 0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetGpuLaserOffload(
    JNIEnv *, jclass, jboolean enabled) {
  const bool next = (enabled != JNI_FALSE);
  const bool prev = supervins::isGpuLaserOffloadActive();
  supervins::setGpuLaserOffloadActive(next);
  if (prev != next) {
    CPU_TOPO_LOGI("GPU laser offload mode changed: %d -> %d", prev ? 1 : 0, next ? 1 : 0);
  }
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeSetLaserSuppressed(
    JNIEnv *, jclass, jboolean suppressed) {
  const bool next = (suppressed != JNI_FALSE);
  const bool prev = supervins::isLaserSearchSuppressed();
  supervins::setLaserSearchSuppressed(next);
  if (prev != next) {
    CPU_TOPO_LOGI("Laser search suppressed changed: %d -> %d", prev ? 1 : 0, next ? 1 : 0);
  }
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToLittle(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "little";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::LITTLE, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToBigVio(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "big-vio";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG_VIO, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToBigVioPrime(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "vio-npu";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  // `vio-npu` blocks on Hexagon HTP FastRPC; pin to LITTLE (`cpu0..2`) so it uses idle A510
  // headroom without waking PRIME (`cpu7`) or preempting Stereo PyrLK on `BIG_VIO`.
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::LITTLE, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativePinCurrentThreadToDrainIo(
    JNIEnv *env, jclass, jstring tagJ, jint niceVal) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "drain-io";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::DRAIN_IO, tag.c_str(), (int)niceVal);
}

extern "C" JNIEXPORT jint JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeUnpinCurrentThread(
    JNIEnv *env, jclass, jstring tagJ) {
  const char *raw = tagJ ? env->GetStringUTFChars(tagJ, nullptr) : nullptr;
  const std::string tag = raw ? raw : "all";
  if (raw) env->ReleaseStringUTFChars(tagJ, raw);
  return (jint)supervins::pinCurrentThreadToCluster(supervins::CpuCluster::ALL_CORES, tag.c_str(), 0);
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeAdpfSetTargetHz(
    JNIEnv *, jclass, jint hz) {
  supervins::adpfSetTargetRateHz(static_cast<int>(hz));
}

extern "C" JNIEXPORT void JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeAdpfReportVisualFrameNs(
    JNIEnv *, jclass, jlong durationNs) {
  supervins::adpfReportVisualCycleWorkNs(static_cast<int64_t>(durationNs));
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_rawmechatronics_easyscanner_NativeLib_nativeVioPrecomputeStereo(
    JNIEnv *env, jclass, jlong h, jbyteArray gray0J, jbyteArray gray1J, jdouble ts, jboolean eagerMonoJ) {
  auto *st = reinterpret_cast<VioState *>(h);
  if (!st || st->shutting_down.load(std::memory_order_relaxed) || !st->stereo_thread.joinable() ||
      !std::isfinite(ts) || !gray0J) {
    return JNI_FALSE;
  }
  const jsize g0Len = env->GetArrayLength(gray0J);
  int g0W = 0, g0H = 0;
  if (!detectGrayDims(g0Len, st->pyr_w, st->pyr_h, g0W, g0H)) {
    return JNI_FALSE;
  }
  int g1W = 0, g1H = 0;
  if (gray1J != nullptr && st->stereo_active && st->stereo_rect_ready) {
    const jsize g1Len = env->GetArrayLength(gray1J);
    detectGrayDims(g1Len, st->pyr_w, st->pyr_h, g1W, g1H);
  }
  const bool wantGray1 = (g1W > 0 && g1H > 0);
  cv::Mat g0, g1;
  {
    std::lock_guard<std::mutex> slk(st->stereo_mtx);
    for (auto &m : st->pre_gray_pool) {
      if (g0.empty() && m.rows == g0H && m.cols == g0W && m.type() == CV_8UC1 && m.u &&
          __atomic_load_n(&m.u->refcount, __ATOMIC_ACQUIRE) == 1) {
        g0 = m;  // Shallow copy bumps refcount 1 -> 2 atomically under stereo_mtx
      } else if (wantGray1 && g1.empty() && m.rows == g1H && m.cols == g1W && m.type() == CV_8UC1 && m.u &&
                 __atomic_load_n(&m.u->refcount, __ATOMIC_ACQUIRE) == 1) {
        g1 = m;
      }
    }
    if (g0.empty()) {
      g0.create(g0H, g0W, CV_8UC1);
      if (st->pre_gray_pool.size() < 16u) st->pre_gray_pool.push_back(g0);
    }
    if (wantGray1 && g1.empty()) {
      g1.create(g1H, g1W, CV_8UC1);
      if (st->pre_gray_pool.size() < 16u) st->pre_gray_pool.push_back(g1);
    }
  }
  env->GetByteArrayRegion(gray0J, 0, (jsize)g0W * (jsize)g0H, reinterpret_cast<jbyte *>(g0.data));
  if (env->ExceptionCheck()) {
    env->ExceptionClear();
    return JNI_FALSE;
  }

  if (wantGray1) {
    env->GetByteArrayRegion(gray1J, 0, (jsize)g1W * (jsize)g1H, reinterpret_cast<jbyte *>(g1.data));
    if (env->ExceptionCheck()) {
      env->ExceptionClear();
      g1.release();
    }
  }

  std::unique_lock<std::mutex> slk(st->stereo_mtx);
  if (st->stereo_req_pending) {
    // Cancel any stale unclaimed precompute so we don't stall waiting for an abandoned frame.
    st->stereo_cancel.store(true, std::memory_order_release);
  }
  st->stereo_cv.wait(slk, [&] {
    return !st->stereo_req_pending || st->shutting_down.load(std::memory_order_relaxed);
  });
  if (st->shutting_down.load(std::memory_order_relaxed)) return JNI_FALSE;
  st->stereo_cancel.store(false, std::memory_order_release);
  st->stereo_pre_saved_g0 = g0;
  st->stereo_pre_saved_g1 = g1;
  st->stereo_in0 = std::move(g0);
  st->stereo_in1 = std::move(g1);
  st->stereo_pre_ts = ts;
  st->stereo_pre_has_cam1 = !st->stereo_in1.empty();
  st->stereo_eager_mono = (eagerMonoJ != JNI_FALSE);
  st->cam0_pyr.clear();
  st->cam0_pyr_done = false;
  st->stereo_req_pending = true;
  st->stereo_req_done = false;
  slk.unlock();
  st->stereo_cv.notify_one();
  return JNI_TRUE;
}
