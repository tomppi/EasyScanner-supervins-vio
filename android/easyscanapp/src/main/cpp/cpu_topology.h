#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
#include <android/log.h>
#include <dlfcn.h>
#define CPU_TOPO_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "SuperVinsCpu", __VA_ARGS__)
#define CPU_TOPO_LOGW(...) __android_log_print(ANDROID_LOG_WARN, "SuperVinsCpu", __VA_ARGS__)
#else
#define CPU_TOPO_LOGI(...) do {} while (0)
#define CPU_TOPO_LOGW(...) do {} while (0)
#endif

namespace supervins {

enum class CpuCluster {
  LITTLE,        // Efficiency cores (e.g. cpu0..2 Cortex-A510 on Snapdragon 8 Gen 2)
  BIG,           // All performance cores (e.g. cpu3..6 Cortex-A715/A710 on Snapdragon 8 Gen 2)
  BIG_LASER,     // Lower half of BIG cluster (e.g. cpu3..4) dedicated 1:1 to es-proc + Rayon laser
  BIG_VIO,       // Upper half of BIG cluster (e.g. cpu5..6) dedicated to vio-stereo/pyr/lk
  BIG_VIO_PRIME, // Upper half of BIG + PRIME (e.g. cpu5..7): lets nice -3 vio-npu & 1-thread vio-backend utilize PRIME idle gaps
  BIG_DEDICATED, // Single dedicated high-IPC BIG core (e.g. cpu6) for vio-vis
  BIG_POOL,      // Remaining BIG cores (e.g. cpu3..5) for splat-lock / 3-thread work
  DRAIN_IO,      // LITTLE + BIG_VIO (e.g. cpu0..2,5..6): unchokes 60 Hz camera/metadata drains without touching BIG_LASER or PRIME
  PRIME,         // Highest-clock single/prime cluster (e.g. cpu7 Cortex-X3 on Snapdragon 8 Gen 2)
  FAST_ALL,      // All non-LITTLE cores (BIG + PRIME)
  ALL_CORES      // Unpinned: restore full OS CPU mask (0..total_cpus-1) for neutral init/pools
};

struct CpuTopology {
  int total_cpus = 0;
  std::vector<int> little;
  std::vector<int> big;
  std::vector<int> prime;
  std::vector<int> fast_all;
  const char *source = "none";
};

// Detect LITTLE / BIG / PRIME core clusters dynamically from Linux sysfs cpu_capacity (preferred)
// or cpufreq/cpuinfo_max_freq. Never hardcodes SoC-specific core IDs.
inline CpuTopology detectCpuTopology() {
  CpuTopology topo;
#if defined(__linux__)
  const int n_cpus = std::min((int)sysconf(_SC_NPROCESSORS_CONF), (int)CPU_SETSIZE);
  topo.total_cpus = n_cpus;
  if (n_cpus <= 2) return topo;

  auto readSysLong = [](const std::string &path, long &out) -> bool {
    std::ifstream f(path);
    return (f >> out) && out > 0;
  };

  std::vector<long> score(n_cpus, 0);
  int valid = 0;
  topo.source = "cpu_capacity";
  for (int i = 0; i < n_cpus; ++i) {
    if (readSysLong("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpu_capacity", score[i])) {
      valid++;
    }
  }
  if (valid < n_cpus) {
    score.assign(n_cpus, 0);
    valid = 0;
    topo.source = "cpuinfo_max_freq";
    for (int i = 0; i < n_cpus; ++i) {
      if (readSysLong("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/cpufreq/cpuinfo_max_freq", score[i])) {
        valid++;
      }
    }
  }
  if (valid < 2) return topo;

  // Group CPUs into sorted distinct performance tiers (merging scores within 5%).
  std::vector<std::pair<long, int>> pairs;
  pairs.reserve(n_cpus);
  for (int i = 0; i < n_cpus; ++i) {
    if (score[i] > 0) pairs.emplace_back(score[i], i);
  }
  if (pairs.size() < 2) return topo;
  std::sort(pairs.begin(), pairs.end());

  struct Tier {
    long rep;
    std::vector<int> cpus;
  };
  std::vector<Tier> tiers;
  for (const auto &p : pairs) {
    if (tiers.empty() || (p.first - tiers.back().rep) * 20 > tiers.back().rep) {
      tiers.push_back(Tier{p.first, {p.second}});
    } else {
      tiers.back().cpus.push_back(p.second);
    }
  }
  if (tiers.size() < 2) return topo;  // Homogeneous CPU.

  if (tiers.size() == 2) {
    topo.little = tiers[0].cpus;
    topo.big = tiers[1].cpus;
    topo.prime = tiers[1].cpus;
    topo.fast_all = tiers[1].cpus;
  } else {
    // 3+ tiers (e.g. Fold5 Snapdragon 8 Gen 2: {0,1,2} LITTLE, {3,4,5,6} BIG, {7} PRIME).
    topo.little = tiers.front().cpus;
    topo.prime = tiers.back().cpus;
    for (size_t t = 1; t + 1 < tiers.size(); ++t) {
      topo.big.insert(topo.big.end(), tiers[t].cpus.begin(), tiers[t].cpus.end());
    }
    topo.fast_all = topo.big;
    topo.fast_all.insert(topo.fast_all.end(), topo.prime.begin(), topo.prime.end());
  }
#endif
  return topo;
}

inline const CpuTopology &cachedCpuTopology() {
  static const CpuTopology kTopo = detectCpuTopology();
  return kTopo;
}

inline std::atomic<bool>& gpuLaserOffloadFlag() {
  static std::atomic<bool> flag{true};
  return flag;
}
inline bool isGpuLaserOffloadActive() {
  return gpuLaserOffloadFlag().load(std::memory_order_acquire);
}
inline void setGpuLaserOffloadActive(bool active) {
  gpuLaserOffloadFlag().store(active, std::memory_order_release);
}

inline std::atomic<bool>& laserSearchSuppressedFlag() {
  static std::atomic<bool> flag{false};
  return flag;
}
inline bool isLaserSearchSuppressed() {
  return laserSearchSuppressedFlag().load(std::memory_order_acquire);
}
inline void setLaserSearchSuppressed(bool suppressed) {
  laserSearchSuppressedFlag().store(suppressed, std::memory_order_release);
}

// Dedicated non-interfering performance-cluster partitioning with PRIME parked offline:
//  - `PRIME` (e.g. Fold5 cpu7 Cortex-X3 @ 3.36 GHz): PARKED 100% IDLE during live scanning so
//    its 76-95 C hotspot never triggers whole-SoC `cpuss` thermal throttling!
//  - `BIG_LASER` (lower half of BIG, e.g. cpu3..4 @ 2.80 GHz): `vio-vis` (`nice -8`), `vio-lk-0`
//    (`nice -6`), and lightweight GPU-offloaded `es-proc` (`nice -6`, ~15-20% of 1 core CPU).
//  - `BIG_VIO` (upper half of BIG, e.g. cpu5..6 @ 2.80 GHz): `vio-stereo` (`-5`), `vio-st-match`
//    (`-5`), `vio-stlk-*` (`-5`), `vio-pyr-*` (`-4`), `vio-cam1-ds` (`-4`).
//  - `vio-backend` + `vio-schur-0`: 2-thread Schur across all 4 BIG cores (`cpu3..6`) at `nice -4`
//    (laser OFF) / `nice -2` (laser ON) so Ceres fills idle gaps without preempting `vio-vis`/`es-proc`.
//  - `LITTLE` (e.g. cpu0..2): `es-camera`, `vio-imu`, `vio-npu`, camera drains (`DRAIN_IO`),
//    `vio-loop`, and background laser helpers (`usb-laser-io`, `es-plane-io`, `es-laser-cnn-*`).
inline std::vector<int> topoBigLaser(const CpuTopology &topo) {
  if (topo.big.size() < 2) return topo.big;
  const size_t half = topo.big.size() / 2;
  return std::vector<int>(topo.big.begin(), topo.big.begin() + static_cast<std::ptrdiff_t>(half));
}

inline std::vector<int> topoBigVio(const CpuTopology &topo) {
  if (topo.big.size() < 2) return topo.big;
  const size_t half = topo.big.size() / 2;
  return std::vector<int>(topo.big.begin() + static_cast<std::ptrdiff_t>(half), topo.big.end());
}

inline std::vector<int> topoBigVioPrime(const CpuTopology &topo) {
  std::vector<int> out = topoBigVio(topo);
  for (int c : topo.prime) {
    if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
  }
  return out;
}

inline CpuCluster vioVisCluster() {
  // Thermal-headroom live layout: keep PRIME (e.g. Fold5 cpu7 Cortex-X3 @ 3.36 GHz) completely
  // parked in deep C-state idle during sustained 60 Hz VIO / Laser scanning so its 95 C hotspot
  // never triggers `cpuss` thermal throttling. Whenever Laser runs on Vulkan GPU (or is OFF),
  // place `vio-vis` + `vio-lk-0` on `BIG_LASER` (cpu3..4, 2x higher-IPC Cortex-A715 @ 2.80 GHz)
  // completely isolated from `vio-stereo` / `vio-st-match` on `BIG_VIO` (cpu5..6).
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.big.size() >= 4) {
    return (isGpuLaserOffloadActive() || isLaserSearchSuppressed())
        ? CpuCluster::BIG_LASER
        : CpuCluster::BIG_VIO;
  }
  return CpuCluster::BIG;
}

inline CpuCluster vioBigCluster(bool gpu_laser_offload = isGpuLaserOffloadActive()) {
  (void)gpu_laser_offload;
  const CpuTopology &topo = cachedCpuTopology();
  return (topo.big.size() >= 4) ? CpuCluster::BIG_VIO : CpuCluster::BIG;
}

inline CpuCluster vioBackendCluster(bool laser_suppressed = isLaserSearchSuppressed()) {
  // When GPU laser is active or laser is OFF, let lower-priority `vio-backend` + `vio-schur-0`
  // (`nice -4`) span all 4 BIG cores (cpu3..6) so CFS automatically fills `vio-vis` HTP wait gaps
  // without starving `vio-vis` (`nice -8`) or `vio-st-match` (`nice -5`).
  if (isGpuLaserOffloadActive() || laser_suppressed) {
    return CpuCluster::BIG;
  }
  return CpuCluster::BIG_VIO;
}

inline int vioBackendNice(bool laser_suppressed = isLaserSearchSuppressed()) {
  // PRIME (cpu7) is parked offline and es-proc shares BIG_LASER at nice -6 (below vio-vis -8).
  // Keep vio-backend + vio-schur-0 at nice -2 during active laser so Ceres fills BIG idle gaps
  // without ever delaying vio-vis (-8), es-proc (-6), vio-stereo/st-match (-5), or vio-cam1-ds (-4).
  return laser_suppressed ? -4 : -2;
}

inline int vioBackendMaxThreads(bool laser_suppressed = isLaserSearchSuppressed()) {
  if (!laser_suppressed && !isGpuLaserOffloadActive()) {
    // Only drop to 1 thread if CPU Rayon laser fallback is actively running on `BIG_LASER`.
    return 1;
  }
  const CpuTopology &topo = cachedCpuTopology();
  return (topo.big.size() >= 4) ? 2 : 1;
}

// ---------------- Android ADPF (`APerformanceHint`) Automatic Deadline Controller ----------------
class AdpfRealtimeController {
public:
  static AdpfRealtimeController &instance() {
    static AdpfRealtimeController inst;
    return inst;
  }

  static int priorityRankForTag(const char *tag) {
    if (!tag || !tag[0]) return -1;
    if (std::strncmp(tag, "vio-vis", 7) == 0) return 0;
    if (std::strncmp(tag, "vio-backend", 11) == 0) return 1;
    if (std::strncmp(tag, "vio-st-match", 12) == 0) return 2;
    if (std::strncmp(tag, "vio-stereo", 10) == 0) return 3;
    if (std::strncmp(tag, "es-proc", 7) == 0) return 4;
    if (std::strncmp(tag, "vio-schur", 9) == 0 ||
        std::strncmp(tag, "vio-stlk", 8) == 0 ||
        std::strncmp(tag, "vio-pyr", 7) == 0 ||
        std::strncmp(tag, "vio-lk", 6) == 0 ||
        std::strncmp(tag, "vio-npu", 7) == 0 ||
        std::strncmp(tag, "vk-scharr", 9) == 0) {
      return 5;
    }
    // Exclude short-lived post-scan export threads (`laser-clean`, `poisson`, `vio-st-cpu1`).
    return -1;
  }

  void registerCurrentThread(const char *tag) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    const int rank = priorityRankForTag(tag);
    if (rank < 0) return;
    const int32_t tid = static_cast<int32_t>(syscall(SYS_gettid));
    if (tid <= 0) return;
    std::lock_guard<std::mutex> lk(mtx_);
    for (auto &e : entries_) {
      if (e.tid == tid) {
        if (rank < e.rank) {
          e.rank = rank;
          tids_dirty_.store(true, std::memory_order_release);
        }
        return;
      }
    }
    Entry e{};
    e.tid = tid;
    e.rank = rank;
    std::snprintf(e.tag, sizeof(e.tag), "%s", tag ? tag : "rt");
    entries_.push_back(e);
    tids_dirty_.store(true, std::memory_order_release);
#else
    (void)tag;
#endif
  }

  void setTargetRateHz(int hz) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    const int clamped_hz = std::clamp(hz, 15, 120);
    const int64_t period_ns = 1000000000LL / static_cast<int64_t>(clamped_hz);
    // Target 87% of frame period (14.5 ms @ 60 Hz, 29.0 ms @ 30 Hz) so PowerHAL (`libperfmgr`)
    // boosts `uclamp.min` proactively before a frame crosses the camera delivery deadline.
    const int64_t budget_ns = (period_ns * 87LL) / 100LL;
    const int prev_hz = target_hz_.exchange(clamped_hz, std::memory_order_relaxed);
    const int64_t prev_ns = target_duration_ns_.exchange(budget_ns, std::memory_order_acq_rel);
    if (prev_ns != budget_ns || prev_hz != clamped_hz) {
      target_dirty_.store(true, std::memory_order_release);
    }
#else
    (void)hz;
#endif
  }

  void recordBackendWorkNs(int64_t duration_ns) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    if (duration_ns <= 0) return;
    const int64_t now_ns = monotonicNowNs();
    latest_backend_ns_.store(std::clamp<int64_t>(duration_ns, 200000LL, 100000000LL), std::memory_order_relaxed);
    latest_backend_stamp_ns_.store(now_ns, std::memory_order_relaxed);
#else
    (void)duration_ns;
#endif
  }

  void pauseSession() {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    std::lock_guard<std::mutex> lk(mtx_);
    if (session_ && fn_close_session_) {
      fn_close_session_(session_);
      session_ = nullptr;
      CPU_TOPO_LOGI("ADPF session paused (VIO stopped)");
    }
    pruneDeadTidsLocked();
    tids_dirty_.store(true, std::memory_order_release);
#endif
  }

  void reportVisualCycleWorkNs(int64_t vis_duration_ns) {
#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
    if (vis_duration_ns <= 0) return;
    ensureSymbolsLoaded();
    if (!supported_ || !mgr_) return;

    const int64_t now_ns = monotonicNowNs();
    const int64_t back_stamp = latest_backend_stamp_ns_.load(std::memory_order_relaxed);
    const int64_t back_ns = (now_ns - back_stamp <= 250000000LL)
        ? latest_backend_ns_.load(std::memory_order_relaxed)
        : 0LL;
    const int64_t vis_clamped = std::clamp<int64_t>(vis_duration_ns, 200000LL, 100000000LL);
    const int64_t cycle_ns = std::max(vis_clamped, back_ns);

    std::unique_lock<std::mutex> lk(mtx_, std::try_to_lock);
    if (!lk.owns_lock()) return;

    const int64_t want_target_ns = target_duration_ns_.load(std::memory_order_acquire);
    const bool need_tids = !session_ || tids_dirty_.exchange(false, std::memory_order_acq_rel);
    if (need_tids) {
      rebuildOrUpdateSessionLocked(want_target_ns);
    } else if (target_dirty_.exchange(false, std::memory_order_acq_rel) && session_ && fn_update_target_) {
      fn_update_target_(session_, want_target_ns);
      applied_target_ns_ = want_target_ns;
    }

    if (!session_ || !fn_report_actual_) return;
    if (min_report_interval_ns_ > 0 && (now_ns - last_report_stamp_ns_) < min_report_interval_ns_) {
      return;
    }
    last_report_stamp_ns_ = now_ns;
    fn_report_actual_(session_, cycle_ns);

    sum_cycle_ns_ += cycle_ns;
    sum_vis_ns_ += vis_clamped;
    sum_back_ns_ += back_ns;
    if (++report_cnt_ >= 180) {
      const double inv = 1.0 / (1e6 * static_cast<double>(report_cnt_));
      CPU_TOPO_LOGI("ADPF [%dHz target=%.1fms tids=%zu]: avgCycle=%.1fms (vis=%.1fms backend=%.1fms)",
                    target_hz_.load(std::memory_order_relaxed),
                    static_cast<double>(applied_target_ns_) / 1e6,
                    active_tid_count_,
                    static_cast<double>(sum_cycle_ns_) * inv,
                    static_cast<double>(sum_vis_ns_) * inv,
                    static_cast<double>(sum_back_ns_) * inv);
      report_cnt_ = 0;
      sum_cycle_ns_ = 0;
      sum_vis_ns_ = 0;
      sum_back_ns_ = 0;
    }
#else
    (void)vis_duration_ns;
#endif
  }

private:
  AdpfRealtimeController() = default;

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
  using FnGetManager = void *(*)();
  using FnCreateSession = void *(*)(void *, const int32_t *, size_t, int64_t);
  using FnGetPrefRate = int64_t (*)(void *);
  using FnUpdateTarget = int (*)(void *, int64_t);
  using FnReportActual = int (*)(void *, int64_t);
  using FnCloseSession = void (*)(void *);
  using FnSetThreads = int (*)(void *, const int32_t *, size_t);

  struct Entry {
    int32_t tid = 0;
    int rank = 5;
    char tag[24]{};
  };

  static int64_t monotonicNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  static bool isTidAlive(int32_t tid) {
    char p[64];
    std::snprintf(p, sizeof(p), "/proc/self/task/%d", tid);
    return access(p, F_OK) == 0;
  }

  void ensureSymbolsLoaded() {
    std::call_once(init_once_, [&]() {
      void *lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
      if (!lib) {
        CPU_TOPO_LOGW("ADPF unavailable: dlopen(libandroid.so) failed");
        return;
      }
      fn_get_manager_ = reinterpret_cast<FnGetManager>(dlsym(lib, "APerformanceHint_getManager"));
      fn_create_session_ = reinterpret_cast<FnCreateSession>(dlsym(lib, "APerformanceHint_createSession"));
      fn_get_pref_rate_ = reinterpret_cast<FnGetPrefRate>(dlsym(lib, "APerformanceHint_getPreferredUpdateRateNanos"));
      fn_update_target_ = reinterpret_cast<FnUpdateTarget>(dlsym(lib, "APerformanceHint_updateTargetWorkDuration"));
      fn_report_actual_ = reinterpret_cast<FnReportActual>(dlsym(lib, "APerformanceHint_reportActualWorkDuration"));
      fn_close_session_ = reinterpret_cast<FnCloseSession>(dlsym(lib, "APerformanceHint_closeSession"));
      fn_set_threads_ = reinterpret_cast<FnSetThreads>(dlsym(lib, "APerformanceHint_setThreads"));
      if (!fn_get_manager_ || !fn_create_session_ || !fn_update_target_ ||
          !fn_report_actual_ || !fn_close_session_) {
        CPU_TOPO_LOGI("ADPF symbols not present on this Android API level; using EAS FAST_ALL pool only");
        return;
      }
      mgr_ = fn_get_manager_();
      if (!mgr_) {
        CPU_TOPO_LOGW("ADPF APerformanceHint_getManager() returned null");
        return;
      }
      if (fn_get_pref_rate_) {
        const int64_t pref = fn_get_pref_rate_(mgr_);
        if (pref > 0) {
          min_report_interval_ns_ = std::min<int64_t>(pref, 33000000LL);
        }
      }
      supported_ = true;
      CPU_TOPO_LOGI("ADPF PerformanceHintManager ready (setThreads=%d prefRate=%.2fms)",
                    fn_set_threads_ ? 1 : 0,
                    static_cast<double>(min_report_interval_ns_) / 1e6);
    });
  }

  void pruneDeadTidsLocked() {
    entries_.erase(
        std::remove_if(entries_.begin(), entries_.end(), [](const Entry &e) { return !isTidAlive(e.tid); }),
        entries_.end());
    std::stable_sort(entries_.begin(), entries_.end(), [](const Entry &a, const Entry &b) {
      return a.rank < b.rank;
    });
  }

  void rebuildOrUpdateSessionLocked(int64_t want_target_ns) {
    pruneDeadTidsLocked();
    if (entries_.empty()) return;
    std::vector<int32_t> tids;
    tids.reserve(entries_.size());
    std::string summary;
    for (const auto &e : entries_) {
      tids.push_back(e.tid);
      if (!summary.empty()) summary += ",";
      summary += e.tag;
    }

    auto tryApply = [&](size_t count) -> bool {
      if (count == 0 || count > tids.size()) return false;
      if (session_ && fn_set_threads_) {
        if (fn_set_threads_(session_, tids.data(), count) == 0) {
          if (applied_target_ns_ != want_target_ns && fn_update_target_) {
            fn_update_target_(session_, want_target_ns);
            applied_target_ns_ = want_target_ns;
          }
          active_tid_count_ = count;
          return true;
        }
      }
      if (session_ && fn_close_session_) {
        fn_close_session_(session_);
        session_ = nullptr;
      }
      session_ = fn_create_session_(mgr_, tids.data(), count, want_target_ns);
      if (session_) {
        applied_target_ns_ = want_target_ns;
        active_tid_count_ = count;
        return true;
      }
      return false;
    };

    // Cap at 16 threads first; if a vendor PowerHAL restricts session group size, fall back to top-5 drivers.
    const size_t n_primary = std::min<size_t>(tids.size(), 16u);
    bool ok = tryApply(n_primary);
    if (!ok && n_primary > 5u) {
      ok = tryApply(5u);
    }
    target_dirty_.store(false, std::memory_order_release);
    if (ok) {
      CPU_TOPO_LOGI("ADPF session updated: %zu/%zu threads [%s] target=%.2fms",
                    active_tid_count_, tids.size(), summary.c_str(),
                    static_cast<double>(applied_target_ns_) / 1e6);
    } else if (!session_) {
      // Custom ROM PowerHALs (e.g. LineageOS) register `IHintManager` but stub out
      // `PowerHintSessions`. Permanently disable ADPF after the first rejected session creation
      // so `vio-vis` never wastes cycles on repeated failed Binder RPCs or logd writes.
      supported_ = false;
      CPU_TOPO_LOGI("ADPF PowerHintSessions unsupported by ROM PowerHAL; disabling ADPF and using cluster affinity");
    } else {
      CPU_TOPO_LOGW("ADPF setThreads failed for %zu threads; keeping existing session", tids.size());
    }
  }

  std::once_flag init_once_;
  bool supported_ = false;
  void *mgr_ = nullptr;
  void *session_ = nullptr;
  FnGetManager fn_get_manager_ = nullptr;
  FnCreateSession fn_create_session_ = nullptr;
  FnGetPrefRate fn_get_pref_rate_ = nullptr;
  FnUpdateTarget fn_update_target_ = nullptr;
  FnReportActual fn_report_actual_ = nullptr;
  FnCloseSession fn_close_session_ = nullptr;
  FnSetThreads fn_set_threads_ = nullptr;

  std::mutex mtx_;
  std::vector<Entry> entries_;
  size_t active_tid_count_ = 0;
  std::atomic<bool> tids_dirty_{false};
  std::atomic<bool> target_dirty_{false};
  std::atomic<int> target_hz_{60};
  std::atomic<int64_t> target_duration_ns_{14500000LL};
  int64_t applied_target_ns_ = 14500000LL;
  int64_t min_report_interval_ns_ = 0;
  int64_t last_report_stamp_ns_ = 0;

  std::atomic<int64_t> latest_backend_ns_{0};
  std::atomic<int64_t> latest_backend_stamp_ns_{0};

  int report_cnt_ = 0;
  int64_t sum_cycle_ns_ = 0;
  int64_t sum_vis_ns_ = 0;
  int64_t sum_back_ns_ = 0;
#endif
};

inline void adpfSetTargetRateHz(int hz) {
  AdpfRealtimeController::instance().setTargetRateHz(hz);
}
inline void adpfRecordBackendWorkNs(int64_t duration_ns) {
  AdpfRealtimeController::instance().recordBackendWorkNs(duration_ns);
}
inline void adpfReportVisualCycleWorkNs(int64_t vis_duration_ns) {
  AdpfRealtimeController::instance().reportVisualCycleWorkNs(vis_duration_ns);
}
inline void adpfPauseSession() {
  AdpfRealtimeController::instance().pauseSession();
}

// Configure calling thread's dedicated CPU cluster affinity with automatic `cpuset`-aware online
// fast-core fallback (never failing with `EINVAL` onto `LITTLE` when `PRIME` is thermal-gated).
inline int pinCurrentThreadToCluster(CpuCluster cluster, const char *tag, int nice_val = 0) {
#if defined(__linux__)
  if (nice_val != 0) {
    setpriority(PRIO_PROCESS, 0, nice_val);
  }
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.little.empty() && topo.big.empty()) return 0;

  std::vector<int> target;
  const char *cname = "FAST_ALL";
  bool enroll_adpf = false;
  switch (cluster) {
    case CpuCluster::LITTLE:
      target = topo.little;
      cname = "LITTLE";
      break;
    case CpuCluster::ALL_CORES:
      target.reserve((size_t)topo.total_cpus);
      for (int c = 0; c < topo.total_cpus; ++c) target.push_back(c);
      cname = "ALL";
      break;
    case CpuCluster::DRAIN_IO: {
      // Route camera frame drains (`es-camera`, `es-wide-drain`, `es-uw-drain`) and `vio-imu`
      // onto the 3x 2.02 GHz `LITTLE` cores (`cpu0..2`, ~85% idle headroom) so I/O wakeups never
      // disturb `BIG` (`cpu3..6`) or wake `PRIME` (`cpu7`).
      if (!topo.little.empty()) {
        target = topo.little;
      } else {
        target = topoBigVio(topo);
      }
      if (target.empty()) {
        for (int c = 0; c < topo.total_cpus; ++c) target.push_back(c);
      }
      cname = "DRAIN_IO";
      break;
    }
    case CpuCluster::BIG_LASER:
      target = topoBigLaser(topo);
      cname = "BIG_LASER";
      enroll_adpf = true;
      break;
    case CpuCluster::BIG_VIO:
      target = topoBigVio(topo);
      cname = "BIG_VIO";
      enroll_adpf = true;
      break;
    case CpuCluster::BIG_VIO_PRIME:
      target = topoBigVioPrime(topo);
      cname = "BIG_VIO_PRIME";
      enroll_adpf = true;
      break;
    case CpuCluster::BIG_DEDICATED:
      if (!topo.big.empty()) target.push_back(topo.big.back());
      else target = topo.fast_all;
      cname = "BIG_DEDICATED";
      enroll_adpf = true;
      break;
    case CpuCluster::BIG_POOL:
      if (topo.big.size() >= 2) {
        target.assign(topo.big.begin(), topo.big.end() - 1);
      } else {
        target = topo.big;
      }
      cname = "BIG_POOL";
      enroll_adpf = true;
      break;
    case CpuCluster::PRIME:
      target = !topo.prime.empty() ? topo.prime : topoBigVio(topo);
      cname = "PRIME";
      enroll_adpf = true;
      break;
    case CpuCluster::BIG:
      target = !topo.big.empty() ? topo.big : topo.fast_all;
      cname = "BIG";
      enroll_adpf = true;
      break;
    case CpuCluster::FAST_ALL:
      target = !topo.fast_all.empty() ? topo.fast_all : topo.big;
      cname = "FAST_ALL";
      enroll_adpf = true;
      break;
  }
  if (target.empty()) return 0;
  if (enroll_adpf) {
    AdpfRealtimeController::instance().registerCurrentThread(tag);
  }

  auto tryPin = [&](const std::vector<int> &cpus, const char *label) -> int {
    if (cpus.empty()) return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::string list;
    size_t valid_n = 0;
    for (int cpu : cpus) {
      if (cpu < 0 || cpu >= CPU_SETSIZE) continue;
      CPU_SET(cpu, &mask);
      if (!list.empty()) list += ",";
      list += std::to_string(cpu);
      valid_n++;
    }
    if (valid_n == 0) return 0;
    if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
      CPU_TOPO_LOGI("CPU affinity [%s]: pool %s {%s} (%zu/%d cores, src=%s, nice=%d)",
                    tag, label, list.c_str(), valid_n, topo.total_cpus, topo.source, nice_val);
      return static_cast<int>(valid_n);
    }
    return 0;
  };

  if (int n = tryPin(target, cname); n > 0) {
    return n;
  }
  const int primary_err = errno;

  // Automatic `cpuset`/thermal fallback: when Android narrows `cpuset` from `0-7` to `0-6`
  // (gating `PRIME`), any mask containing `cpu7` fails with `EINVAL` (errno=22). Fall back cleanly
  // inside the matching non-PRIME performance sub-cluster first, then `BIG`, then per-core online
  // probing across `fast_all` so realtime threads NEVER fall back onto `LITTLE`!
  if (cluster != CpuCluster::LITTLE && cluster != CpuCluster::ALL_CORES) {
    if (cluster == CpuCluster::PRIME || cluster == CpuCluster::BIG_VIO_PRIME) {
      if (int n = tryPin(topoBigVio(topo), "BIG_VIO(no-prime)"); n > 0) return n;
    }
    if (!topo.prime.empty()) {
      std::vector<int> no_prime;
      for (int c : target) {
        if (std::find(topo.prime.begin(), topo.prime.end(), c) == topo.prime.end()) {
          no_prime.push_back(c);
        }
      }
      if (!no_prime.empty()) {
        if (int n = tryPin(no_prime, "CLUSTER(no-prime)"); n > 0) return n;
      }
    }
    if (int n = tryPin(topo.big, "BIG(fallback)"); n > 0) return n;

    // Individual fast-core probe: find exact subset of `fast_all` permitted by current `cpuset`.
    cpu_set_t prev_mask;
    CPU_ZERO(&prev_mask);
    const bool have_prev = (sched_getaffinity(0, sizeof(prev_mask), &prev_mask) == 0);
    std::vector<int> allowed_fast;
    for (int c : topo.fast_all) {
      if (c < 0 || c >= CPU_SETSIZE) continue;
      cpu_set_t one;
      CPU_ZERO(&one);
      CPU_SET(c, &one);
      if (sched_setaffinity(0, sizeof(one), &one) == 0) {
        allowed_fast.push_back(c);
      }
    }
    if (!allowed_fast.empty()) {
      if (int n = tryPin(allowed_fast, "FAST_ONLINE"); n > 0) return n;
    } else if (have_prev) {
      (void)sched_setaffinity(0, sizeof(prev_mask), &prev_mask);
    }
  }

  CPU_TOPO_LOGW("CPU affinity [%s]: sched_setaffinity(%s) failed (errno=%d)", tag, cname, primary_err);
  return 0;
#else
  (void)cluster;
  (void)tag;
  (void)nice_val;
  return 0;
#endif
}

// Zero-overhead periodic self-healing guard: verifies once every `period` iterations (~0.4 us every
// 0.5 s at 60 Hz) that a performance thread wasn't pushed onto LITTLE cores by a transient core pause,
// and silently promotes `PRIME` threads back to `PRIME` once `cpuset` re-admits `cpu7`.
inline void ensureCurrentThreadPinnedPeriodic(
    CpuCluster cluster, const char *tag, int nice_val = 0, uint32_t period = 30) {
#if defined(__linux__)
  thread_local uint32_t tl_check_ctr = 0;
  thread_local uint32_t tl_prime_probe_ctr = 0;
  if (++tl_check_ctr < period) return;
  tl_check_ctr = 0;
  if (cluster == CpuCluster::LITTLE || cluster == CpuCluster::ALL_CORES || cluster == CpuCluster::DRAIN_IO) {
    return;
  }
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.little.empty() || topo.fast_all.empty()) return;
  cpu_set_t cur;
  CPU_ZERO(&cur);
  if (sched_getaffinity(0, sizeof(cur), &cur) != 0) return;

  bool has_fast = false;
  for (int c : topo.fast_all) {
    if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &cur)) { has_fast = true; break; }
  }
  bool has_little = false;
  for (int c : topo.little) {
    if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &cur)) { has_little = true; break; }
  }
  if (!has_fast || has_little) {
    pinCurrentThreadToCluster(cluster, tag, nice_val);
    return;
  }

  // If `PRIME` temporarily fell back to `BIG_VIO` while `cpu7` was `cpuset`-gated, silently test
  // every 4 checks (~2 s) whether `PRIME` is available again without logging on `EINVAL`.
  if (cluster == CpuCluster::PRIME && !topo.prime.empty()) {
    bool has_prime = false;
    for (int c : topo.prime) {
      if (c >= 0 && c < CPU_SETSIZE && CPU_ISSET(c, &cur)) { has_prime = true; break; }
    }
    if (!has_prime && (++tl_prime_probe_ctr >= 4u)) {
      tl_prime_probe_ctr = 0;
      cpu_set_t pmask;
      CPU_ZERO(&pmask);
      for (int c : topo.prime) {
        if (c >= 0 && c < CPU_SETSIZE) CPU_SET(c, &pmask);
      }
      if (sched_setaffinity(0, sizeof(pmask), &pmask) == 0) {
        CPU_TOPO_LOGI("CPU affinity [%s]: promoted back to PRIME", tag);
      }
    }
  }
#else
  (void)cluster;
  (void)tag;
  (void)nice_val;
  (void)period;
#endif
}

}  // namespace supervins
