#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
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
/// thread (PRIME cpu7) plus up to 3 dedicated BIG-core workers (leaving 1 BIG core free for Ceres).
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
    job_.remainingWorkers.store((int)workers_.size(), std::memory_order_release);
    {
      std::lock_guard<std::mutex> elk(job_.errMtx);
      job_.firstExc = nullptr;
    }

    {
      std::lock_guard<std::mutex> lk(mtx_);
      ++epoch_;
    }
    cv_.notify_all();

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
    // On Fold5 (2 dedicated BIG_VIO cores cpu5..6 + 1 PRIME): spawn 2 BIG_VIO workers (+ calling
    // PRIME thread = 3 fast threads), matching BIG_VIO 1:1 with zero contention against BIG_LASER.
    const int nWorkers = (topo.big.size() >= 2)
        ? std::min(2, std::max(1, (int)(topo.big.size() / 2)))
        : 0;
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
    pinCurrentThreadToCluster(CpuCluster::BIG_VIO, tag, -6);
    uint64_t seenEpoch = 0;
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_.wait(lk, [&] { return epoch_ != seenEpoch || stop_; });
        if (stop_) break;
        seenEpoch = epoch_;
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
  std::mutex done_mtx_;
  std::condition_variable done_cv_;
  uint64_t epoch_ = 0;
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
