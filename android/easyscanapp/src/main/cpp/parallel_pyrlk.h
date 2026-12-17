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
    static ParallelPyrLkPool pool;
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
    const int activeWorkers = gpuLaser ? totalWorkers : std::min(totalWorkers, 2);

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

  ParallelPyrLkPool() {
    const auto &topo = cachedCpuTopology();
    // On 4+ BIG-core SoCs (e.g. Fold5 cpu3..6 + PRIME cpu7): allow up to 3 pool workers (+ calling
    // PRIME thread = 4 fast threads) when GPU laser offload is active; in CPU laser mode dispatch
    // is dynamically capped to min(workers, 2) on BIG_VIO so BIG_LASER keeps exact isolation.
    const int nWorkers = (topo.big.size() >= 4)
        ? 3
        : ((topo.big.size() >= 2) ? std::min(2, std::max(1, (int)(topo.big.size() / 2))) : 0);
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
    snprintf(tag, sizeof(tag), "vio-lk-%d", idx);
    bool pinnedGpuLaser = isGpuLaserOffloadActive();
    pinCurrentThreadToCluster(vioBigCluster(pinnedGpuLaser), tag, -6);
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
        pinCurrentThreadToCluster(vioBigCluster(pinnedGpuLaser), tag, -6);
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

}  // namespace supervins
