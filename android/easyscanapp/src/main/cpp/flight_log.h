#pragma once

#include <cstdint>
#include <string>

namespace supervins {

enum class FlightLevel : int {
  ACT = 0,   // Lifecycle / mode / state transition
  OK = 1,    // Verified init / pass / recovery
  INFO = 2,  // Sober periodic telemetry / notable info
  WARN = 3,  // Degradation / anomaly / non-fatal skip
  FAIL = 4,  // Hard failure / bypass / refusal
};

enum class SubsysState : int {
  INIT = 0,
  OK = 1,
  WARN = 2,
  FAIL = 3,
  BYPASS = 4,
  OFF = 5,
};

/// Opens (or re-opens) the shared session flight log file for direct atomic O_APPEND writes.
/// Pass nullptr or empty string to close file mirroring (ring + logcat remain active).
void flightLogSetFile(const char* path);

/// Unconditionally logs one sober event to ring buffer, file (if set), and `ScanLog` logcat.
void flightLog(FlightLevel level, const char* subsys, const char* fmt, ...)
    __attribute__((format(printf, 3, 4)));

/// Rate-limited event logger for high-frequency failures/warnings:
/// logs the 1st occurrence immediately, suppresses duplicates for `intervalMs`,
/// and emits a single summary `(repeated Nx in X.Xs)` every `intervalMs` while still active.
void flightLogRateLimited(
    const char* key,
    FlightLevel level,
    const char* subsys,
    int64_t intervalMs,
    const char* fmt,
    ...) __attribute__((format(printf, 5, 6)));

/// Marks a previously failing rate-limited `key` as recovered; if it had failed >=1 time,
/// emits a single `[OK]` recovery line with total suppressed failure count and resets the key.
void flightLogRecovered(const char* key, const char* subsys, const char* fmt, ...)
    __attribute__((format(printf, 3, 4)));

/// Updates the native subsystem live health status table (polled by Kotlin HUD/Log viewer).
/// If `state` is FAIL or BYPASS, increments `failCount`.
void flightSetStatus(const char* subsys, SubsysState state, const char* fmt, ...)
    __attribute__((format(printf, 3, 4)));

/// Drains native ring entries with `seq > afterSeq` as TSV lines:
/// `seq\twallMs\tLEVEL\tSUBSYS\tmessage\n` (tabs/newlines sanitized inside message).
std::string flightLogDrainEvents(int64_t afterSeq);

/// Returns all native subsystem health entries as TSV lines:
/// `SUBSYS\tSTATE\tfailCount\twallMs\tdetail\n`.
std::string flightLogGetStatuses();

}  // namespace supervins
