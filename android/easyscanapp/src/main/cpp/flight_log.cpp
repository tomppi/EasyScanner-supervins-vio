#include "flight_log.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <string>
#include <unistd.h>
#include <unordered_map>

#if defined(__ANDROID__)
#include <android/log.h>
#endif

namespace supervins {

namespace {

constexpr size_t kMaxRingEntries = 1024;
constexpr size_t kMaxMsgBytes = 512;

struct RingEntry {
  int64_t seq = 0;
  int64_t wallMs = 0;
  FlightLevel level = FlightLevel::INFO;
  std::string subsys;
  std::string msg;
};

struct RateBucket {
  int64_t lastEmitMonoMs = 0;
  int64_t suppressedSinceEmit = 0;
  int64_t totalCount = 0;
  bool active = false;
};

struct StatusEntry {
  SubsysState state = SubsysState::INIT;
  int64_t failCount = 0;
  int64_t wallMs = 0;
  std::string detail;
};

std::mutex g_mtx;
int g_fd = -1;
int64_t g_nextSeq = 1;
std::deque<RingEntry> g_ring;
std::unordered_map<std::string, RateBucket> g_rate;
std::unordered_map<std::string, StatusEntry> g_status;

int64_t nowWallMs() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

int64_t nowMonoMs() {
  using namespace std::chrono;
  return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

const char* levelName(FlightLevel lvl) {
  switch (lvl) {
    case FlightLevel::ACT: return "ACT";
    case FlightLevel::OK: return "OK";
    case FlightLevel::INFO: return "INFO";
    case FlightLevel::WARN: return "WARN";
    case FlightLevel::FAIL: return "FAIL";
  }
  return "INFO";
}

const char* stateName(SubsysState st) {
  switch (st) {
    case SubsysState::INIT: return "INIT";
    case SubsysState::OK: return "OK";
    case SubsysState::WARN: return "WARN";
    case SubsysState::FAIL: return "FAIL";
    case SubsysState::BYPASS: return "BYPASS";
    case SubsysState::OFF: return "OFF";
  }
  return "INIT";
}

std::string sanitizeField(const char* s) {
  if (!s) return {};
  std::string out;
  out.reserve(std::strlen(s));
  for (const char* p = s; *p; ++p) {
    const char c = *p;
    if (c == '\n' || c == '\r' || c == '\t') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return out;
}

void formatWallStamp(int64_t wallMs, char out[24]) {
  time_t secs = static_cast<time_t>(wallMs / 1000);
  int ms = static_cast<int>(wallMs % 1000);
  if (ms < 0) ms += 1000;
  struct tm tmv{};
  localtime_r(&secs, &tmv);
  std::snprintf(out, 24, "%02d:%02d:%02d.%03d", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms);
}

void emitLocked(FlightLevel level, const char* subsys, const std::string& msg) {
  const int64_t wallMs = nowWallMs();
  const int64_t seq = g_nextSeq++;
  const std::string sub = sanitizeField(subsys ? subsys : "NATIVE");
  const std::string clean = sanitizeField(msg.c_str());

  if (g_ring.size() >= kMaxRingEntries) {
    g_ring.pop_front();
  }
  g_ring.push_back(RingEntry{seq, wallMs, level, sub, clean});

  char ts[24];
  formatWallStamp(wallMs, ts);
  char line[768];
  const int n = std::snprintf(
      line, sizeof(line), "%s [%-4s] [%-12s] %s\n",
      ts, levelName(level), sub.c_str(), clean.c_str());

  if (g_fd >= 0 && n > 0) {
    const size_t len = static_cast<size_t>(n) < sizeof(line) ? static_cast<size_t>(n) : (sizeof(line) - 1);
    ssize_t ignored = ::write(g_fd, line, len);
    (void)ignored;
  }

#if defined(__ANDROID__)
  int prio = ANDROID_LOG_INFO;
  if (level == FlightLevel::WARN) prio = ANDROID_LOG_WARN;
  else if (level == FlightLevel::FAIL) prio = ANDROID_LOG_ERROR;
  __android_log_print(prio, "ScanLog", "[%-4s] [%s] %s", levelName(level), sub.c_str(), clean.c_str());
#endif
}

std::string vformatMsg(const char* fmt, va_list ap) {
  char buf[kMaxMsgBytes];
  std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", ap);
  return std::string(buf);
}

}  // namespace

void flightLogSetFile(const char* path) {
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_fd >= 0) {
    ::close(g_fd);
    g_fd = -1;
  }
  if (path && path[0] != '\0') {
    g_fd = ::open(path, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
  }
}

void flightLog(FlightLevel level, const char* subsys, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string msg = vformatMsg(fmt, ap);
  va_end(ap);
  std::lock_guard<std::mutex> lk(g_mtx);
  emitLocked(level, subsys, msg);
}

void flightLogRateLimited(
    const char* key,
    FlightLevel level,
    const char* subsys,
    int64_t intervalMs,
    const char* fmt,
    ...) {
  const int64_t mono = nowMonoMs();
  std::unique_lock<std::mutex> lk(g_mtx);
  RateBucket& b = g_rate[key ? key : ""];
  const bool first = !b.active;
  b.active = true;
  b.totalCount++;
  const int64_t elapsed = mono - b.lastEmitMonoMs;
  if (!first && elapsed < intervalMs) {
    b.suppressedSinceEmit++;
    return;
  }
  const int64_t suppressed = b.suppressedSinceEmit;
  b.suppressedSinceEmit = 0;
  b.lastEmitMonoMs = mono;
  lk.unlock();

  va_list ap;
  va_start(ap, fmt);
  std::string msg = vformatMsg(fmt, ap);
  va_end(ap);

  if (!first && suppressed > 0) {
    char suffix[96];
    std::snprintf(
        suffix, sizeof(suffix), " (repeated %lldx in %.1fs, total=%lld)",
        static_cast<long long>(suppressed + 1),
        static_cast<double>(elapsed) / 1000.0,
        static_cast<long long>(b.totalCount));
    msg += suffix;
  }

  lk.lock();
  emitLocked(level, subsys, msg);
}

void flightLogRecovered(const char* key, const char* subsys, const char* fmt, ...) {
  std::unique_lock<std::mutex> lk(g_mtx);
  auto it = g_rate.find(key ? key : "");
  if (it == g_rate.end() || !it->second.active) {
    return;
  }
  const int64_t total = it->second.totalCount;
  it->second.active = false;
  it->second.suppressedSinceEmit = 0;
  it->second.totalCount = 0;
  lk.unlock();

  va_list ap;
  va_start(ap, fmt);
  std::string detail = vformatMsg(fmt, ap);
  va_end(ap);

  char prefix[96];
  std::snprintf(prefix, sizeof(prefix), "RECOVERED after %lld failures: ", static_cast<long long>(total));
  std::string msg = std::string(prefix) + detail;

  lk.lock();
  emitLocked(FlightLevel::OK, subsys, msg);
}

void flightSetStatus(const char* subsys, SubsysState state, const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  std::string detail = vformatMsg(fmt, ap);
  va_end(ap);

  const std::string sub = sanitizeField(subsys ? subsys : "NATIVE");
  const std::string clean = sanitizeField(detail.c_str());
  std::lock_guard<std::mutex> lk(g_mtx);
  StatusEntry& e = g_status[sub];
  e.state = state;
  e.detail = clean;
  e.wallMs = nowWallMs();
  if (state == SubsysState::FAIL || state == SubsysState::BYPASS) {
    e.failCount++;
  }
}

std::string flightLogDrainEvents(int64_t afterSeq) {
  std::lock_guard<std::mutex> lk(g_mtx);
  std::string out;
  for (const auto& e : g_ring) {
    if (e.seq <= afterSeq) continue;
    char hdr[96];
    std::snprintf(
        hdr, sizeof(hdr), "%lld\t%lld\t%s\t%s\t",
        static_cast<long long>(e.seq),
        static_cast<long long>(e.wallMs),
        levelName(e.level),
        e.subsys.c_str());
    out += hdr;
    out += e.msg;
    out.push_back('\n');
  }
  return out;
}

std::string flightLogGetStatuses() {
  std::lock_guard<std::mutex> lk(g_mtx);
  std::string out;
  for (const auto& kv : g_status) {
    char hdr[128];
    std::snprintf(
        hdr, sizeof(hdr), "%s\t%s\t%lld\t%lld\t",
        kv.first.c_str(),
        stateName(kv.second.state),
        static_cast<long long>(kv.second.failCount),
        static_cast<long long>(kv.second.wallMs));
    out += hdr;
    out += kv.second.detail;
    out.push_back('\n');
  }
  return out;
}

}  // namespace supervins
