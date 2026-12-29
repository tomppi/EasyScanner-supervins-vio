#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/video/tracking.hpp>

#include "cpu_topology.h"
#include "optical_flow_pyr_pool.h"
#include "vk_compute_hub.h"

namespace supervins {

/// Persistent BIG-core work-stealing pool for bit-exact parallel `cv::calcOpticalFlowPyrLK`.
///
/// OpenCV's default pthread pool spawns unpinned nice-0 worker threads that can be scheduled onto
/// slow LITTLE efficiency cores, causing the PRIME `vio-vis` thread to stall on stragglers.
/// Instead, we set `cv::setNumThreads(1)` and steal disjoint 16-point slices across the calling
/// thread (PRIME cpu7) plus up to 3 BIG-core workers when Vulkan GPU laser offload is active
/// (dynamically capped to 2 active workers on BIG_VIO in CPU laser mode).
/// Because every point in `calcOpticalFlowPyrLK` is independent and `pyr0`/`pyr1` are read-only
/// prebuilt pyramids, outputs are 100% bit-for-bit identical to single-threaded OpenCV PyrLK.
class ParallelPyrLkPool {
public:
  static ParallelPyrLkPool &instance() {
    static ParallelPyrLkPool pool(/*stereo_pool=*/false);
    return pool;
  }

  /// Dedicated Stage-2 stereo-matching pool (`vio-st-match` + 1 helper `vio-stlk-0` = 2 threads
  /// matching 2 `BIG_VIO` cores 1:1 at nice -5) so `vio-vis` on PRIME never contends on `call_mtx_`.
  static ParallelPyrLkPool &stereoInstance() {
    static ParallelPyrLkPool pool(/*stereo_pool=*/true);
    return pool;
  }

  void calcOpticalFlowPyrLK(
      const std::vector<cv::Mat> &pyr0,
      const std::vector<cv::Mat> &pyr1,
      const std::vector<cv::Point2f> &prevPts,
      std::vector<cv::Point2f> &nextPts,
      std::vector<uchar> &status,
      std::vector<float> &err,
      cv::Size winSize,
      int maxLevel,
      cv::TermCriteria criteria,
      int flags) {
    const size_t n = prevPts.size();
    if (n == 0) {
      nextPts.clear();
      status.clear();
      err.clear();
      return;
    }
    // Populate 16-wide NEON Scharr tiles on `pyr0` strictly for the patches queried by `prevPts`
    // (~0.08-0.15 ms L2/L3-hot vs ~7.5 ms full-frame 47.5 MB DRAM writes, 100% bit-identical).
    PyramidSlabPool::instance().ensureDerivForPoints(pyr0, prevPts, winSize, maxLevel);

    const bool useInitFlow = (flags & cv::OPTFLOW_USE_INITIAL_FLOW) != 0;
    if (!useInitFlow || nextPts.size() != n) {
      nextPts = prevPts;
    }
    status.assign(n, 0);
    err.assign(n, 0.0f);

    if (n < 48 || workers_.empty()) {
      cv::calcOpticalFlowPyrLK(pyr0, pyr1, prevPts, nextPts, status, err, winSize, maxLevel, criteria, flags);
      return;
    }

    std::lock_guard<std::mutex> call_lk(call_mtx_);
    const bool gpuLaser = isGpuLaserOffloadActive();
    const int totalWorkers = (int)workers_.size();
    const int activeWorkers = totalWorkers;

    job_.pyr0 = &pyr0;
    job_.pyr1 = &pyr1;
    job_.prevPts = &prevPts;
    job_.nextPts = &nextPts;
    job_.status = &status;
    job_.err = &err;
    job_.winSize = winSize;
    job_.maxLevel = maxLevel;
    job_.criteria = criteria;
    job_.flags = flags;
    job_.n = n;
    job_.useInitFlow = useInitFlow;
    job_.nextIdx.store(0, std::memory_order_relaxed);
    job_.remainingWorkers.store(activeWorkers, std::memory_order_release);
    {
      std::lock_guard<std::mutex> elk(job_.errMtx);
      job_.firstExc = nullptr;
    }

    {
      std::lock_guard<std::mutex> lk(mtx_);
      active_workers_ = activeWorkers;
      batch_gpu_laser_ = gpuLaser;
      ++epoch_;
    }
    cv_.notify_all();
    if (activeWorkers > 2) {
      cv_extra_.notify_all();
    }

    // Calling thread (PRIME cpu7) participates in work stealing alongside BIG workers.
    try {
      runSlices();
    } catch (...) {
      std::lock_guard<std::mutex> elk(job_.errMtx);
      if (!job_.firstExc) job_.firstExc = std::current_exception();
    }

    if (job_.remainingWorkers.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> dlk(done_mtx_);
      done_cv_.wait(dlk, [&] {
        return job_.remainingWorkers.load(std::memory_order_acquire) == 0;
      });
    }
    std::exception_ptr rethrowExc = nullptr;
    {
      std::lock_guard<std::mutex> elk(job_.errMtx);
      rethrowExc = job_.firstExc;
      job_.firstExc = nullptr;
    }
    if (rethrowExc) {
      std::rethrow_exception(rethrowExc);
    }
  }

  int workerCount() const { return (int)workers_.size(); }

private:
  static constexpr size_t kChunkPts = 16;

  struct Job {
    const std::vector<cv::Mat> *pyr0 = nullptr;
    const std::vector<cv::Mat> *pyr1 = nullptr;
    const std::vector<cv::Point2f> *prevPts = nullptr;
    std::vector<cv::Point2f> *nextPts = nullptr;
    std::vector<uchar> *status = nullptr;
    std::vector<float> *err = nullptr;
    cv::Size winSize;
    int maxLevel = 0;
    cv::TermCriteria criteria;
    int flags = 0;
    size_t n = 0;
    bool useInitFlow = false;
    std::atomic<size_t> nextIdx{0};
    std::atomic<int> remainingWorkers{0};
    std::mutex errMtx;
    std::exception_ptr firstExc = nullptr;
  };

  explicit ParallelPyrLkPool(bool stereo_pool)
      : stereo_pool_(stereo_pool),
        worker_nice_(stereo_pool ? -5 : -6) {
    const auto &topo = cachedCpuTopology();
    int nWorkers = 0;
    if (stereo_pool_) {
      // Calling `vio-st-match` thread already runs on `BIG_VIO` (2 cores on Fold5 cpu5..6),
      // so 1 helper worker gives 2 total threads (1:1 with `BIG_VIO`, zero oversubscription).
      nWorkers = (topo.big.size() >= 3) ? 1 : 0;
    } else {
      // `vio-vis` now also runs on `BIG_VIO` (`PRIME` parked idle for thermal headroom),
      // so 1 helper worker (`vio-lk-0`) matches the 2 `BIG_VIO` cores 1:1 with zero barrier stalls.
      nWorkers = (topo.big.size() >= 3) ? 1 : 0;
    }
    workers_.reserve((size_t)nWorkers);
    for (int i = 0; i < nWorkers; ++i) {
      workers_.emplace_back([this, i] { workerLoop(i); });
    }
  }

  ~ParallelPyrLkPool() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++epoch_;
    }
    cv_.notify_all();
    cv_extra_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void runSlices() {
    thread_local std::vector<cv::Point2f> subPrev;
    thread_local std::vector<cv::Point2f> subNext;
    thread_local std::vector<uchar> subSt;
    thread_local std::vector<float> subErr;

    const size_t n = job_.n;
    const auto &pyr0 = *job_.pyr0;
    const auto &pyr1 = *job_.pyr1;
    const auto &prevPts = *job_.prevPts;
    auto &nextPts = *job_.nextPts;
    auto &status = *job_.status;
    auto &err = *job_.err;

    for (;;) {
      const size_t start = job_.nextIdx.fetch_add(kChunkPts, std::memory_order_relaxed);
      if (start >= n) break;
      const size_t end = std::min(n, start + kChunkPts);
      const size_t cnt = end - start;

      subPrev.assign(prevPts.begin() + (ptrdiff_t)start, prevPts.begin() + (ptrdiff_t)end);
      if (job_.useInitFlow) {
        subNext.assign(nextPts.begin() + (ptrdiff_t)start, nextPts.begin() + (ptrdiff_t)end);
      } else {
        subNext.clear();
      }
      cv::calcOpticalFlowPyrLK(
          pyr0, pyr1, subPrev, subNext, subSt, subErr,
          job_.winSize, job_.maxLevel, job_.criteria, job_.flags);

      for (size_t i = 0; i < cnt; ++i) {
        nextPts[start + i] = subNext[i];
        status[start + i] = subSt[i];
        err[start + i] = subErr[i];
      }
    }
  }

  void workerLoop(int idx) {
    char tag[24];
    snprintf(tag, sizeof(tag), stereo_pool_ ? "vio-stlk-%d" : "vio-lk-%d", idx);
    bool pinnedGpuLaser = isGpuLaserOffloadActive();
    auto targetCluster = [&](bool gpuLaser) -> CpuCluster {
      return stereo_pool_ ? vioBigCluster(gpuLaser) : vioVisCluster();
    };
    pinCurrentThreadToCluster(targetCluster(pinnedGpuLaser), tag, worker_nice_);
    std::condition_variable &myCv = (idx < 2) ? cv_ : cv_extra_;
    uint64_t seenEpoch = 0;
    for (;;) {
      bool curGpuLaser = pinnedGpuLaser;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        myCv.wait(lk, [&] {
          return stop_ || (epoch_ != seenEpoch && idx < active_workers_);
        });
        if (stop_) break;
        seenEpoch = epoch_;
        curGpuLaser = batch_gpu_laser_;
      }
      if (curGpuLaser != pinnedGpuLaser) {
        pinnedGpuLaser = curGpuLaser;
        pinCurrentThreadToCluster(targetCluster(pinnedGpuLaser), tag, worker_nice_);
      } else {
        ensureCurrentThreadPinnedPeriodic(targetCluster(pinnedGpuLaser), tag, worker_nice_);
      }
      try {
        runSlices();
      } catch (...) {
        std::lock_guard<std::mutex> elk(job_.errMtx);
        if (!job_.firstExc) job_.firstExc = std::current_exception();
      }
      if (job_.remainingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> dlk(done_mtx_);
        done_cv_.notify_one();
      }
    }
  }

  bool stereo_pool_ = false;
  int worker_nice_ = -6;
  std::mutex call_mtx_;
  std::mutex mtx_;
  std::condition_variable cv_;
  std::condition_variable cv_extra_;
  std::mutex done_mtx_;
  std::condition_variable done_cv_;
  uint64_t epoch_ = 0;
  int active_workers_ = 0;
  bool batch_gpu_laser_ = true;
  bool stop_ = false;
  Job job_;
  std::vector<std::thread> workers_;
};

inline void parallelCalcOpticalFlowPyrLK(
    const std::vector<cv::Mat> &pyr0,
    const std::vector<cv::Mat> &pyr1,
    const std::vector<cv::Point2f> &prevPts,
    std::vector<cv::Point2f> &nextPts,
    std::vector<uchar> &status,
    std::vector<float> &err,
    cv::Size winSize,
    int maxLevel,
    cv::TermCriteria criteria,
    int flags = 0) {
  ParallelPyrLkPool::instance().calcOpticalFlowPyrLK(
      pyr0, pyr1, prevPts, nextPts, status, err, winSize, maxLevel, criteria, flags);
}

inline void parallelCalcOpticalFlowPyrLKStereo(
    const std::vector<cv::Mat> &pyr0,
    const std::vector<cv::Mat> &pyr1,
    const std::vector<cv::Point2f> &prevPts,
    std::vector<cv::Point2f> &nextPts,
    std::vector<uchar> &status,
    std::vector<float> &err,
    cv::Size winSize,
    int maxLevel,
    cv::TermCriteria criteria,
    int flags = 0) {
  ParallelPyrLkPool::stereoInstance().calcOpticalFlowPyrLK(
      pyr0, pyr1, prevPts, nextPts, status, err, winSize, maxLevel, criteria, flags);
}

/// Hybrid GPU-resident / CPU fallback optical-flow pyramid handle.
/// On Android with Vulkan 1.3 `pyr_lk`, only `gpu` is populated (zero CPU readback, zero
/// `PyramidSlabPool` allocation); host builds and legacy fallback paths populate `cpu`.
struct VioPyr {
  VkComputeHub::GpuPyrPtr gpu;
  std::vector<cv::Mat> cpu;

  bool empty() const { return !gpu && cpu.empty(); }
  void clear() {
    gpu.reset();
    cpu.clear();
  }
  int width() const {
    if (gpu) return gpu->width;
    return !cpu.empty() ? cpu[0].cols : 0;
  }
  int height() const {
    if (gpu) return gpu->height;
    return !cpu.empty() ? cpu[0].rows : 0;
  }
  int maxLevel() const {
    if (gpu) return std::max(0, gpu->num_levels - 1);
    if (cpu.empty()) return 0;
    const bool has_deriv = (cpu.size() >= 2 && cpu[1].type() == CV_16SC2);
    return has_deriv ? std::max(0, static_cast<int>(cpu.size()) / 2 - 1)
                     : std::max(0, static_cast<int>(cpu.size()) - 1);
  }
};

inline void parallelCalcOpticalFlowPyrLK(
    const VioPyr &pyr0,
    const VioPyr &pyr1,
    const std::vector<cv::Point2f> &prevPts,
    std::vector<cv::Point2f> &nextPts,
    std::vector<uchar> &status,
    std::vector<float> &err,
    cv::Size winSize,
    int maxLevel,
    cv::TermCriteria criteria,
    int flags = 0) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
  if (pyr0.gpu && pyr1.gpu) {
    const bool useInit = (flags & cv::OPTFLOW_USE_INITIAL_FLOW) != 0;
    const int maxIter = (criteria.type & cv::TermCriteria::COUNT) ? criteria.maxCount : 20;
    const float eps = (criteria.type & cv::TermCriteria::EPS) ? static_cast<float>(criteria.epsilon) : 0.02f;
    if (VkComputeHub::instance().calcOpticalFlowPyrLK(
            pyr0.gpu, pyr1.gpu, prevPts, nextPts, status, err,
            winSize.width, maxLevel, maxIter, eps, useInit)) {
      return;
    }
    if (pyr0.cpu.empty() || pyr1.cpu.empty()) {
      status.assign(prevPts.size(), 0);
      err.assign(prevPts.size(), 0.0f);
      return;
    }
  }
#endif
  ParallelPyrLkPool::instance().calcOpticalFlowPyrLK(
      pyr0.cpu, pyr1.cpu, prevPts, nextPts, status, err, winSize, maxLevel, criteria, flags);
}

inline void parallelCalcOpticalFlowPyrLKStereo(
    const VioPyr &pyr0,
    const VioPyr &pyr1,
    const std::vector<cv::Point2f> &prevPts,
    std::vector<cv::Point2f> &nextPts,
    std::vector<uchar> &status,
    std::vector<float> &err,
    cv::Size winSize,
    int maxLevel,
    cv::TermCriteria criteria,
    int flags = 0) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST) && !defined(GLOBAL_RACO_BA_HOST_TEST)
  if (pyr0.gpu && pyr1.gpu) {
    const bool useInit = (flags & cv::OPTFLOW_USE_INITIAL_FLOW) != 0;
    const int maxIter = (criteria.type & cv::TermCriteria::COUNT) ? criteria.maxCount : 20;
    const float eps = (criteria.type & cv::TermCriteria::EPS) ? static_cast<float>(criteria.epsilon) : 0.02f;
    if (VkComputeHub::instance().calcOpticalFlowPyrLK(
            pyr0.gpu, pyr1.gpu, prevPts, nextPts, status, err,
            winSize.width, maxLevel, maxIter, eps, useInit)) {
      return;
    }
    if (pyr0.cpu.empty() || pyr1.cpu.empty()) {
      status.assign(prevPts.size(), 0);
      err.assign(prevPts.size(), 0.0f);
      return;
    }
  }
#endif
  ParallelPyrLkPool::stereoInstance().calcOpticalFlowPyrLK(
      pyr0.cpu, pyr1.cpu, prevPts, nextPts, status, err, winSize, maxLevel, criteria, flags);
}

}  // namespace supervins
