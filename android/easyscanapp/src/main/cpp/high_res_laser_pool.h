#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>

#if defined(__ANDROID__) && !defined(STEREO_LASER_HOST_TEST)
#include <pthread.h>
#include "cpu_topology.h"
#endif

namespace high_res_laser_pool {

// Persistent 2-helper (+ caller = 3 threads total) worker pool strictly for high-resolution
// (> 2048, e.g. 4000x3000) embarrassingly-parallel laser passes (`classifyRidgePointBitExact`
// and `high_res_uw_gate::runPhase1CpuBitExact`).
//
// Helpers pin to `CpuCluster::BIG` (e.g. Fold 5 cpu3..6, nice -4) and NEVER touch `PRIME`
// (`cpu7`), preserving thermal headroom while keeping `es-proc` + 2 BIG helpers busy with
// 0-ULP bit-exact output (every index `i` writes strictly to its own output slot).
class NonPrimeLaserPool {
 public:
  static constexpr size_t kHelperThreads = 2;
  static constexpr size_t kTotalThreads = kHelperThreads + 1;

  static NonPrimeLaserPool& instance() {
    static NonPrimeLaserPool* sPool = new NonPrimeLaserPool();
    return *sPool;
  }

  template <typename Fn>
  void parallelFor(size_t count, size_t minParallelCount, Fn&& fn) {
    if (count == 0) return;
    if (count < minParallelCount) {
      fn(0, count);
      return;
    }

    // Serialize concurrent callers (normally only es-proc calls this, so uncontended).
    std::lock_guard<std::mutex> callLk(callMu_);

    const size_t chunk = (count + kTotalThreads - 1) / kTotalThreads;
    const size_t b0 = 0;
    const size_t e0 = std::min(count, chunk);
    const size_t b1 = e0;
    const size_t e1 = std::min(count, b1 + chunk);
    const size_t b2 = e1;
    const size_t e2 = count;

    auto thunk = [](void* ctx, size_t begin, size_t end) {
      (*static_cast<Fn*>(ctx))(begin, end);
    };

    size_t activeHelpers = 0;
    if (b1 < e1) {
      sliceBegin_[0] = b1;
      sliceEnd_[0] = e1;
      ++activeHelpers;
    } else {
      sliceBegin_[0] = 0;
      sliceEnd_[0] = 0;
    }
    if (b2 < e2) {
      sliceBegin_[1] = b2;
      sliceEnd_[1] = e2;
      ++activeHelpers;
    } else {
      sliceBegin_[1] = 0;
      sliceEnd_[1] = 0;
    }

    if (activeHelpers == 0) {
      fn(b0, e0);
      return;
    }

    fnPtr_ = thunk;
    fnCtx_ = static_cast<void*>(&fn);
    remaining_.store(static_cast<int>(kHelperThreads), std::memory_order_release);

    {
      std::lock_guard<std::mutex> lk(mu_);
      ++gen_;
    }
    cvStart_.notify_all();

    // Caller (`es-proc`) executes slice 0 immediately.
    if (b0 < e0) {
      fn(b0, e0);
    }

    // Spin briefly (~150 us) waiting for helpers before sleeping to avoid futex wakeup latency.
    int spins = 0;
    while (remaining_.load(std::memory_order_acquire) > 0) {
      if (++spins > 4000) {
        std::unique_lock<std::mutex> lk(doneMu_);
        cvDone_.wait(lk, [this] { return remaining_.load(std::memory_order_acquire) == 0; });
        break;
      }
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
      asm volatile("pause" ::: "memory");
#else
      std::this_thread::yield();
#endif
    }
    fnPtr_ = nullptr;
    fnCtx_ = nullptr;
  }

 private:
  NonPrimeLaserPool() {
    for (size_t i = 0; i < kHelperThreads; ++i) {
      workers_[i] = std::thread([this, i] { workerLoop(i); });
    }
  }

  void workerLoop(size_t idx) {
#if defined(__ANDROID__) && !defined(STEREO_LASER_HOST_TEST)
    const char* name = (idx == 0) ? "es-hires-w0" : "es-hires-w1";
    pthread_setname_np(pthread_self(), name);
    supervins::pinCurrentThreadToCluster(supervins::CpuCluster::BIG, name, -4);
#endif
    uint64_t seenGen = 0;
    for (;;) {
      uint64_t curGen = 0;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cvStart_.wait(lk, [this, seenGen] { return gen_ != seenGen; });
        curGen = gen_;
      }
      seenGen = curGen;

      const size_t b = sliceBegin_[idx];
      const size_t e = sliceEnd_[idx];
      auto fn = fnPtr_;
      void* ctx = fnCtx_;
      if (fn && b < e) {
        fn(ctx, b, e);
      }

      if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(doneMu_);
        cvDone_.notify_one();
      }
    }
  }

  std::mutex callMu_;
  std::mutex mu_;
  std::condition_variable cvStart_;
  std::mutex doneMu_;
  std::condition_variable cvDone_;
  uint64_t gen_ = 0;
  std::atomic<int> remaining_{0};
  void (*fnPtr_)(void*, size_t, size_t) = nullptr;
  void* fnCtx_ = nullptr;
  size_t sliceBegin_[kHelperThreads] = {0, 0};
  size_t sliceEnd_[kHelperThreads] = {0, 0};
  std::thread workers_[kHelperThreads];
};

template <typename Fn>
inline void parallelFor(size_t count, size_t minParallelCount, Fn&& fn) {
  NonPrimeLaserPool::instance().parallelFor(count, minParallelCount, std::forward<Fn>(fn));
}

}  // namespace high_res_laser_pool
