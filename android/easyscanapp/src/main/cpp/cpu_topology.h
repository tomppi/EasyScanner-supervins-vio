#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <fstream>
#include <string>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#if defined(__ANDROID__) && !defined(VIO_LOOP_HOST_TEST)
#include <android/log.h>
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

// Effective BIG-cluster target for VIO frontend worker threads (vio-stereo, vio-pyr-*, vio-lk-*):
// Always isolate VIO frontend onto BIG_VIO (upper half of BIG, e.g. Fold5 cpu5..6 = 2 cores) whenever
// the SoC has >= 3 BIG cores, keeping BIG_LASER (cpu3..4) uncontested by PyrLK spin-waiters.
inline CpuCluster vioBigCluster(bool /*gpu_laser_offload*/ = isGpuLaserOffloadActive()) {
  const CpuTopology &topo = cachedCpuTopology();
  return (topo.big.size() >= 3) ? CpuCluster::BIG_VIO : CpuCluster::BIG;
}

// Effective BIG-cluster target for VIO backend Ceres solver threads (vio-backend, vio-schur-*):
// - When laser stripe search is suppressed (`Laser OFF`, Pre-Scan VIO, Splat), `BIG_LASER` (cpu3..4)
//   is completely idle (`es-proc` < 0.1 ms), so pinning 2-thread Ceres onto `BIG_LASER` at nice -4
//   gives 100% physical core isolation between Ceres (`{3,4}`) and Frontend (`{5,6}` + PRIME `{7}`).
// - When laser search is active (`Laser ON`), keep `BIG_LASER` (`{3,4}`) 100% isolated for `es-proc`
//   + 2-thread Rayon `es-laser` (preventing cross-pool barrier stragglers on both Rayon and Schur),
//   and run `vio-backend` 1-threaded (`vioBackendMaxThreads == 1`, zero `vio-schur-0` barrier wait)
//   across `BIG_VIO_PRIME` (`{5,6,7}`) at nice -3 so Cortex-X3 PRIME (`{7}`) executes 1-thread
//   `fastLMl` during `vio-vis` (nice -8) idle gaps without saturating `BIG_VIO` (`{5,6}`).
inline CpuCluster vioBackendCluster(bool laser_suppressed = isLaserSearchSuppressed()) {
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.big.size() >= 4) {
    return laser_suppressed ? CpuCluster::BIG_LASER : CpuCluster::BIG_VIO_PRIME;
  }
  return (topo.big.size() >= 3) ? CpuCluster::BIG_VIO_PRIME : CpuCluster::BIG;
}

inline int vioBackendNice(bool laser_suppressed = isLaserSearchSuppressed()) {
  return laser_suppressed ? -4 : -3;
}

inline int vioBackendMaxThreads(bool laser_suppressed = isLaserSearchSuppressed()) {
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.big.size() >= 4) {
    return laser_suppressed ? 2 : 1;
  }
  return 4;
}

// Pin calling thread (and any child threads it later spawns) to the requested CPU cluster and set
// its Linux nice priority. Returns the number of cores in the applied affinity mask (0 if unpinned).
inline int pinCurrentThreadToCluster(CpuCluster cluster, const char *tag, int nice_val = 0) {
#if defined(__linux__)
  if (nice_val != 0) {
    setpriority(PRIO_PROCESS, 0, nice_val);
  }
  const CpuTopology &topo = cachedCpuTopology();
  if (topo.little.empty() && topo.big.empty()) return 0;

  std::vector<int> target;
  const char *cname = "FAST_ALL";
  switch (cluster) {
    case CpuCluster::LITTLE:
      target = topo.little;
      cname = "LITTLE";
      break;
    case CpuCluster::BIG:
      // Dedicated BIG cluster when it has >= 4 cores (e.g. Fold5 cpu3..6 for 4-thread Ceres);
      // otherwise combine BIG + PRIME so a 4-thread solver isn't squeezed onto fewer than 4 cores.
      target = (topo.big.size() >= 4) ? topo.big : topo.fast_all;
      cname = (topo.big.size() >= 4) ? "BIG" : "BIG+PRIME";
      break;
    case CpuCluster::BIG_LASER:
      // Lower half of BIG cluster (e.g. Fold5 cpu3..4) strictly isolated for es-proc + 2-thread
      // Rayon laser extraction so laser spikes never preempt VIO backend/stereo/PyrLK.
      if (topo.big.size() >= 4) {
        const size_t split = topo.big.size() / 2;
        target.assign(topo.big.begin(), topo.big.begin() + static_cast<ptrdiff_t>(split));
        cname = "BIG_LASER";
      } else if (topo.big.size() == 3) {
        target = {topo.big[0]};
        cname = "BIG_LASER";
      } else {
        target = !topo.big.empty() ? topo.big : topo.fast_all;
        cname = "BIG_LASER->BIG";
      }
      break;
    case CpuCluster::BIG_VIO:
      // Upper half of BIG cluster (e.g. Fold5 cpu5..6) strictly isolated for vio-backend (Ceres +
      // PersistentVioMap), vio-stereo, and 2-worker vio-lk so VIO never fights laser threads.
      if (topo.big.size() >= 4) {
        const size_t split = topo.big.size() / 2;
        target.assign(topo.big.begin() + static_cast<ptrdiff_t>(split), topo.big.end());
        cname = "BIG_VIO";
      } else if (topo.big.size() == 3) {
        target.assign(topo.big.begin() + 1, topo.big.end());
        cname = "BIG_VIO";
      } else {
        target = !topo.big.empty() ? topo.big : topo.fast_all;
        cname = "BIG_VIO->BIG";
      }
      break;
    case CpuCluster::BIG_VIO_PRIME:
      // Upper half of BIG + PRIME (e.g. Fold5 cpu5..7): keeps BIG_LASER (cpu3..4) 100% isolated for
      // laser while allowing nice -3 `vio-npu` and 1-thread `vio-backend` to utilize PRIME's idle
      // duty cycle (~45% free between nice -8 `vio-vis` bursts).
      if (topo.big.size() >= 4) {
        const size_t split = topo.big.size() / 2;
        target.assign(topo.big.begin() + static_cast<ptrdiff_t>(split), topo.big.end());
        target.insert(target.end(), topo.prime.begin(), topo.prime.end());
        cname = "BIG_VIO+PRIME";
      } else if (topo.big.size() == 3) {
        target.assign(topo.big.begin() + 1, topo.big.end());
        target.insert(target.end(), topo.prime.begin(), topo.prime.end());
        cname = "BIG_VIO+PRIME";
      } else {
        target = topo.fast_all;
        cname = "BIG_VIO+PRIME->BIG+PRIME";
      }
      break;
    case CpuCluster::BIG_DEDICATED:
      // Single isolated fastest BIG core (topo.big.back() picks highest-scored BIG tier on 4-tier
      // SoCs, and same BIG tier on 3-tier SoCs like Snapdragon 8 Gen 2) for zero-preemption vio-vis.
      if (!topo.big.empty()) {
        target = {topo.big.back()};
        cname = "BIG_DEDICATED";
      } else {
        target = !topo.prime.empty() ? topo.prime : topo.fast_all;
        cname = "BIG_DEDICATED->PRIME";
      }
      break;
    case CpuCluster::BIG_POOL:
      // Remaining BIG cores (disjoint from BIG_DEDICATED = topo.big.back()) paired 1:1 with
      // 3-thread Ceres BA and vio-stereo so they never share a core with vio-vis or PRIME.
      if (topo.big.size() >= 2) {
        target.assign(topo.big.begin(), topo.big.end() - 1);
        cname = "BIG_POOL";
      } else {
        target = topo.fast_all;
        cname = "BIG_POOL->BIG+PRIME";
      }
      break;
    case CpuCluster::DRAIN_IO:
      // Span LITTLE + BIG_VIO (e.g. Fold5 cpu0..2,5..6) so 60 Hz Camera2 drains, 120 Hz metadata
      // callbacks, and 480 Hz IMU spill cleanly onto BIG_VIO whenever `vio-loop` + `live-mesh`
      // saturate LITTLE (eliminating 1-frame Camera2 gaps), while `es-wide-drain` / `es-uw-drain`
      // run at nice -2 strictly below `vio-lk` (-6) and `vio-st-match` / `vio-stlk` (-5).
      target = topo.little;
      if (topo.big.size() >= 4) {
        const size_t split = topo.big.size() / 2;
        target.insert(target.end(), topo.big.begin() + static_cast<ptrdiff_t>(split), topo.big.end());
        cname = "LITTLE+BIG_VIO";
      } else if (topo.big.size() == 3) {
        target.insert(target.end(), topo.big.begin() + 1, topo.big.end());
        cname = "LITTLE+BIG_VIO";
      } else if (target.empty()) {
        target = !topo.big.empty() ? topo.big : topo.fast_all;
        cname = "LITTLE->BIG";
      } else {
        cname = "LITTLE";
      }
      break;
    case CpuCluster::PRIME:
      target = !topo.prime.empty() ? topo.prime : topo.fast_all;
      cname = "PRIME";
      break;
    case CpuCluster::FAST_ALL:
      target = topo.fast_all;
      cname = "BIG+PRIME";
      break;
    case CpuCluster::ALL_CORES:
      target.reserve((size_t)topo.total_cpus);
      for (int c = 0; c < topo.total_cpus; ++c) target.push_back(c);
      cname = "ALL";
      break;
  }
  if (target.empty()) return 0;

  auto tryPin = [&](const std::vector<int> &cpus, const char *label) -> int {
    if (cpus.empty()) return 0;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    std::string list;
    for (int cpu : cpus) {
      if (cpu < 0 || cpu >= CPU_SETSIZE) continue;
      CPU_SET(cpu, &mask);
      if (!list.empty()) list += ",";
      list += std::to_string(cpu);
    }
    if (list.empty()) return 0;
    if (sched_setaffinity(0, sizeof(mask), &mask) == 0) {
      CPU_TOPO_LOGI("CPU affinity [%s]: pinned to %s {%s} (%zu/%d cores, src=%s, nice=%d)",
                    tag, label, list.c_str(), cpus.size(), topo.total_cpus, topo.source, nice_val);
      return (int)cpus.size();
    }
    return 0;
  };

  if (int n = tryPin(target, cname); n > 0) {
    return n;
  }
  const int primary_err = errno;
  // On Android/Samsung, thermal or foreground cpuset changes can temporarily gate PRIME cpu7
  // (returning EINVAL). Fall back to BIG+PRIME so latency-sensitive VIO threads stay off LITTLE.
  if ((cluster == CpuCluster::PRIME || cluster == CpuCluster::BIG ||
       cluster == CpuCluster::BIG_LASER || cluster == CpuCluster::BIG_VIO ||
       cluster == CpuCluster::BIG_VIO_PRIME ||
       cluster == CpuCluster::BIG_DEDICATED || cluster == CpuCluster::BIG_POOL) &&
      !topo.fast_all.empty() && topo.fast_all != target) {
    const char *fb_label = (cluster == CpuCluster::PRIME) ? "PRIME->BIG+PRIME" : "BIG->BIG+PRIME";
    if (int n = tryPin(topo.fast_all, fb_label); n > 0) {
      return n;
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

}  // namespace supervins
