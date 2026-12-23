package com.rawmechatronics.easyscanner

import android.util.Log
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Best-effort root (`su`) Qualcomm Adreno KGSL GPU min-clock locker.
 *
 * On rooted Snapdragon devices (e.g., Galaxy Z Fold5 / Adreno 740 @ 730 MHz), Qualcomm's
 * `msm-adreno-tz` governor drops `gpuclk` to 220 MHz between short Vulkan laser/VIO dispatches,
 * adding DVFS ramp latency. Raising `min_clock_mhz = max_clock_mhz` (730 MHz) and
 * `default_pwrlevel = 0` while keeping `force_{clk,bus,rail}_on = 0` and stock `idle_timer` keeps
 * active GPU dispatches at 730 MHz while still allowing hardware clock/bus/rail gating between
 * frames. [release] cleanly restores the original floor on pause/exit.
 *
 * Silently no-ops on non-rooted or non-KGSL devices without blocking the UI thread.
 */
class RootGpuClockLocker internal constructor(
    private val onStateChanged: (Snapshot) -> Unit = {},
    private val suFinder: () -> String? = ::findSuBinary,
    private val suRunner: (suBin: String, script: String, timeoutMs: Long) -> Pair<Int, String> = ::runSuScriptProcess,
    private val pinWorkerThread: Boolean = true,
) {
    constructor(onStateChanged: (Snapshot) -> Unit = {}) : this(
        onStateChanged = onStateChanged,
        suFinder = ::findSuBinary,
        suRunner = ::runSuScriptProcess,
        pinWorkerThread = true,
    )
    enum class Status {
        OFF,
        LOCKING,
        LOCKED,
        UNAVAILABLE,
        DENIED,
    }

    data class Snapshot(
        val status: Status,
        val lockedMhz: Int = 0,
        val maxMhz: Int = 0,
        val detail: String = "",
    )

    internal data class SavedDefaults(
        val minMhz: Int,
        val defaultPwrlevel: Int,
        val idleTimerMs: Int,
    )

    internal data class ParsedLockResult(
        val curMhz: Int,
        val minMhz: Int,
        val maxMhz: Int,
        val origMinMhz: Int,
        val origDefPwr: Int,
        val origIdleMs: Int,
        val lowestAvailMhz: Int,
        val lowestPwrlevel: Int,
    )

    @Volatile var snapshot: Snapshot = Snapshot(Status.OFF)
        private set

    private val stateLock = Any()
    @Volatile private var wantLocked = false
    private var hwLockDirty = false
    private var restoreQueued = false
    @Volatile private var savedDefaults: SavedDefaults? = null
    @Volatile private var lastLockApplyNs = 0L
    private val reassertInFlight = AtomicBoolean(false)
    private val released = AtomicBoolean(false)

    private val executor = Executors.newSingleThreadExecutor { r ->
        Thread({
            if (pinWorkerThread) {
                runCatching {
                    if (NativeLib.hasSuperVins) {
                        NativeLib.nativePinCurrentThreadToLittle("es-gpu-clk", 10)
                    }
                }
            }
            r.run()
        }, "es-gpu-clk").apply {
            isDaemon = true
            priority = Thread.MIN_PRIORITY + 1
        }
    }

    /**
     * Asynchronously raises Adreno KGSL `min_clock_mhz` to its reported `max_clock_mhz` (730 MHz
     * on Fold5) while preserving hardware clock/bus/rail idle gating.
     *
     * Strictly idempotent when already `LOCKED` or `LOCKING` (returns immediately with zero
     * executor submission, zero sysfs read, and zero `su` fork — safe to call from 30 Hz UI sync).
     * Avoids retrying `UNAVAILABLE` / `DENIED` within the same session unless [forceRetry] is set.
     */
    fun acquire(forceRetry: Boolean = false) {
        val nextSnap: Snapshot?
        synchronized(stateLock) {
            if (released.get()) return
            val cur = snapshot
            if (!forceRetry) {
                if (cur.status == Status.UNAVAILABLE || cur.status == Status.DENIED) return
                if (wantLocked && (cur.status == Status.LOCKING || cur.status == Status.LOCKED)) return
            }
            wantLocked = true
            hwLockDirty = true
            nextSnap = Snapshot(Status.LOCKING, lockedMhz = cur.lockedMhz, maxMhz = cur.maxMhz)
            snapshot = nextSnap
        }
        onStateChanged(nextSnap!!)
        runCatching {
            executor.execute {
                if (!wantLocked || released.get()) return@execute
                applyLockInternal()
            }
        }
    }

    /**
     * Re-applies the min-clock floor on explicit lifecycle resume if the kernel/thermal daemon
     * dropped `min_clock_mhz` below `max_clock_mhz`. Rate-limited to at most once every
     * [MIN_REASSERT_INTERVAL_MS] and guarded against queue pile-up because SELinux blocks direct
     * non-root sysfs reads on Samsung/Android 15+.
     */
    fun reassertIfNeeded() {
        if (!wantLocked || released.get()) return
        val cur = snapshot
        if (cur.status == Status.DENIED || cur.status == Status.UNAVAILABLE || cur.status == Status.LOCKING) return
        val nowNs = System.nanoTime()
        if (lastLockApplyNs > 0L && nowNs - lastLockApplyNs < MIN_REASSERT_INTERVAL_NS) return
        if (!reassertInFlight.compareAndSet(false, true)) return
        runCatching {
            executor.execute {
                try {
                    if (!wantLocked || released.get()) return@execute
                    val curMin = readSysfsInt("$KGSL_DIR/min_clock_mhz")
                    val curMax = readSysfsInt("$KGSL_DIR/max_clock_mhz")
                    if (curMin != null && curMax != null && curMin >= curMax && curMax > 0) {
                        lastLockApplyNs = System.nanoTime()
                        val needPublish = synchronized(stateLock) {
                            wantLocked && !released.get() && snapshot.status != Status.LOCKED
                        }
                        if (needPublish) {
                            publishIfWanted(Snapshot(Status.LOCKED, lockedMhz = curMin, maxMhz = curMax, detail = "active"))
                        }
                        return@execute
                    }
                    applyLockInternal()
                } finally {
                    reassertInFlight.set(false)
                }
            }
        }.onFailure {
            reassertInFlight.set(false)
        }
    }

    /**
     * Asynchronously restores the GPU clock floor to stock defaults.
     *
     * Strictly idempotent even when called at 30 Hz while an async `su` restore is already in
     * flight: transitions [snapshot] to [Status.OFF] synchronously and deduplicates restore jobs
     * via [restoreQueued] / [hwLockDirty].
     */
    fun release(shutdown: Boolean = false) {
        val needRestore: Boolean
        val shouldPublishOff: Boolean
        synchronized(stateLock) {
            wantLocked = false
            if (shutdown) released.set(true)
            needRestore = hwLockDirty && !restoreQueued
            if (needRestore) restoreQueued = true
            shouldPublishOff = snapshot.status != Status.OFF
            if (shouldPublishOff) {
                snapshot = Snapshot(Status.OFF)
            }
        }
        if (shouldPublishOff) {
            onStateChanged(Snapshot(Status.OFF))
        }
        if (!needRestore) {
            if (shutdown) executor.shutdown()
            return
        }
        runCatching {
            executor.execute {
                try {
                    val stillWantRestore = synchronized(stateLock) { !wantLocked || released.get() }
                    if (stillWantRestore) {
                        restoreDefaultsInternal()
                        synchronized(stateLock) {
                            if (!wantLocked || released.get()) {
                                hwLockDirty = false
                            }
                        }
                    }
                } finally {
                    var publishOffNow = false
                    synchronized(stateLock) {
                        restoreQueued = false
                        if ((!wantLocked || released.get()) && snapshot.status != Status.OFF) {
                            snapshot = Snapshot(Status.OFF)
                            publishOffNow = true
                        }
                    }
                    if (publishOffNow) {
                        onStateChanged(Snapshot(Status.OFF))
                    }
                }
            }
        }.onFailure {
            synchronized(stateLock) { restoreQueued = false }
        }
        if (shutdown) executor.shutdown()
    }

    /** Synchronous best-effort restore for `onDestroy()` (bounded to 1.5 s). */
    fun releaseBlocking(timeoutMs: Long = 1500L) {
        release(shutdown = true)
        runCatching { executor.awaitTermination(timeoutMs, TimeUnit.MILLISECONDS) }
    }

    private fun applyLockInternal() {
        val suBin = suFinder()
        if (suBin == null) {
            logI("No su binary found; GPU stays under stock governor")
            synchronized(stateLock) { hwLockDirty = false }
            publishIfWanted(Snapshot(Status.UNAVAILABLE, detail = "No root (su)"))
            return
        }
        val (exitCode, out) = suRunner(suBin, buildLockScript(), 4000L)
        if (exitCode == 2) {
            logI("KGSL sysfs not present; GPU stays under stock governor")
            synchronized(stateLock) { hwLockDirty = false }
            publishIfWanted(Snapshot(Status.UNAVAILABLE, detail = "Non-KGSL GPU"))
            return
        }
        if (exitCode != 0) {
            logW("GPU lock su failed (exit=$exitCode out='${out.take(120)}')")
            synchronized(stateLock) { hwLockDirty = false }
            publishIfWanted(Snapshot(Status.DENIED, detail = "Root denied (exit $exitCode)"))
            return
        }
        val parsed = parseLockOutput(out)
        if (parsed == null || parsed.maxMhz <= 0) {
            logW("GPU lock unexpected output: '$out'")
            publishIfWanted(Snapshot(Status.UNAVAILABLE, detail = "Parse error"))
            return
        }
        if (savedDefaults == null) {
            val safeMin = when {
                parsed.origMinMhz in 1 until parsed.maxMhz -> parsed.origMinMhz
                parsed.lowestAvailMhz in 1 until parsed.maxMhz -> parsed.lowestAvailMhz
                else -> DEFAULT_FALLBACK_MIN_MHZ
            }
            val safeDefPwr = when {
                parsed.origDefPwr > 0 -> parsed.origDefPwr
                parsed.lowestPwrlevel > 0 -> parsed.lowestPwrlevel
                else -> DEFAULT_FALLBACK_PWRLEVEL
            }
            val safeIdle = if (parsed.origIdleMs in 10..500) parsed.origIdleMs else DEFAULT_FALLBACK_IDLE_MS
            savedDefaults = SavedDefaults(safeMin, safeDefPwr, safeIdle)
        }
        val effectiveMhz = if (parsed.minMhz > 0) parsed.minMhz else parsed.curMhz
        if (effectiveMhz >= parsed.maxMhz || parsed.curMhz >= parsed.maxMhz) {
            lastLockApplyNs = System.nanoTime()
            logI(
                "Locked Adreno GPU min_clock -> ${effectiveMhz} MHz (cur=${parsed.curMhz} max=${parsed.maxMhz}, " +
                    "hwGating=on, restore=${savedDefaults?.minMhz} MHz pwr=${savedDefaults?.defaultPwrlevel})",
            )
            publishIfWanted(Snapshot(Status.LOCKED, lockedMhz = effectiveMhz, maxMhz = parsed.maxMhz))
        } else {
            logW("GPU min_clock_mhz did not reach max (cur=${parsed.curMhz} min=${parsed.minMhz} max=${parsed.maxMhz})")
            publishIfWanted(Snapshot(Status.DENIED, lockedMhz = effectiveMhz, maxMhz = parsed.maxMhz, detail = "Kernel refused lock"))
        }
    }

    private fun restoreDefaultsInternal() {
        val suBin = suFinder() ?: return
        val def = savedDefaults ?: SavedDefaults(
            minMhz = DEFAULT_FALLBACK_MIN_MHZ,
            defaultPwrlevel = DEFAULT_FALLBACK_PWRLEVEL,
            idleTimerMs = DEFAULT_FALLBACK_IDLE_MS,
        )
        val (exitCode, out) = suRunner(suBin, buildRestoreScript(def), 2500L)
        if (exitCode == 0) {
            logI("Restored Adreno GPU defaults ($out)")
        } else {
            logW("Adreno GPU restore returned exit=$exitCode ($out)")
        }
    }

    private fun publishIfWanted(snap: Snapshot) {
        val emit = synchronized(stateLock) {
            if (!wantLocked || released.get()) {
                false
            } else {
                snapshot = snap
                true
            }
        }
        if (emit) onStateChanged(snap)
    }

    private fun logI(msg: String) {
        runCatching { Log.i(TAG, msg) }
    }

    private fun logW(msg: String) {
        runCatching { Log.w(TAG, msg) }
    }

    private fun readSysfsInt(path: String): Int? = runCatching {
        File(path).takeIf { it.canRead() }?.readText()?.trim()?.toIntOrNull()
    }.getOrNull()

    companion object {
        private const val TAG = "RootGpuClockLocker"
        const val KGSL_DIR = "/sys/class/kgsl/kgsl-3d0"
        const val DEFAULT_ENABLED = true
        private const val DEFAULT_FALLBACK_MIN_MHZ = 220
        private const val DEFAULT_FALLBACK_PWRLEVEL = 9
        private const val DEFAULT_FALLBACK_IDLE_MS = 80
        private const val MIN_REASSERT_INTERVAL_NS = 15_000_000_000L

        /**
         * Policy gating Adreno min-clock raise (`730 MHz` floor with hardware clock/bus/rail
         * gating left enabled) to active Vulkan GPU compute workloads:
         *  - Live 30/60 Hz VIO warmup or tracking (`vioTrackingActive`, which runs `VkComputeHub`
         *    `1920x1440` mono + stereo pyramids every frame even when `Laser OFF` is active), OR
         *  - Active GPU laser scanning / board-free plane refit (`laserActive && (recordingActive || planeRefitActive)`).
         * Preserves stock 220 MHz idle clocks when sitting in menus, idle preview before VIO
         * starts, paused activity, or frozen post-scan export.
         */
        fun shouldLockGpuClock(
            enabled: Boolean,
            resumed: Boolean,
            viewfinderFrozen: Boolean,
            recordingActive: Boolean,
            planeRefitActive: Boolean,
            laserActive: Boolean,
            vioTrackingActive: Boolean = false,
        ): Boolean {
            if (!enabled || !resumed || viewfinderFrozen) return false
            val gpuLaserWork = laserActive && (recordingActive || planeRefitActive)
            return gpuLaserWork || vioTrackingActive
        }

        private val SU_CANDIDATES = arrayOf(
            "/system/bin/su",
            "/system/xbin/su",
            "/sbin/su",
            "/debug_ramdisk/su",
            "/data/adb/ksu/bin/su",
            "/data/adb/ap/bin/su",
        )

        fun findSuBinary(): String? {
            for (p in SU_CANDIDATES) {
                val f = File(p)
                if (f.exists() && f.canExecute()) return p
            }
            return null
        }

        private fun runSuScriptProcess(suBin: String, script: String, timeoutMs: Long): Pair<Int, String> {
            return try {
                val proc = ProcessBuilder(suBin, "-c", script)
                    .redirectErrorStream(true)
                    .start()
                val finished = proc.waitFor(timeoutMs, TimeUnit.MILLISECONDS)
                if (!finished) {
                    proc.destroyForcibly()
                    return -1 to "timeout"
                }
                val out = runCatching { proc.inputStream.bufferedReader().readText().trim() }.getOrDefault("")
                proc.exitValue() to out
            } catch (t: Throwable) {
                -2 to (t.message ?: t.javaClass.simpleName)
            }
        }

        internal fun buildLockScript(): String = """
            KGSL=$KGSL_DIR
            [ -d "${'$'}KGSL" ] || exit 2
            MAX_MHZ=${'$'}(cat "${'$'}KGSL/max_clock_mhz" 2>/dev/null)
            [ -n "${'$'}MAX_MHZ" ] || exit 3
            ORIG_MIN=${'$'}(cat "${'$'}KGSL/min_clock_mhz" 2>/dev/null)
            ORIG_DEF=${'$'}(cat "${'$'}KGSL/default_pwrlevel" 2>/dev/null)
            ORIG_IDLE=${'$'}(cat "${'$'}KGSL/idle_timer" 2>/dev/null)
            LOW_MHZ=${'$'}(tr ' ' '\n' < "${'$'}KGSL/freq_table_mhz" 2>/dev/null | grep -E '^[0-9]+$' | sort -n | head -n 1)
            NUM_PWR=${'$'}(cat "${'$'}KGSL/num_pwrlevels" 2>/dev/null)
            LOW_PWR=${'$'}(( ${'$'}{NUM_PWR:-10} - 1 ))
            echo 0 > "${'$'}KGSL/force_clk_on" 2>/dev/null
            echo 0 > "${'$'}KGSL/force_bus_on" 2>/dev/null
            echo 0 > "${'$'}KGSL/force_rail_on" 2>/dev/null
            [ "${'$'}{ORIG_IDLE:-80}" -gt 500 ] 2>/dev/null && echo $DEFAULT_FALLBACK_IDLE_MS > "${'$'}KGSL/idle_timer" 2>/dev/null
            echo 0 > "${'$'}KGSL/default_pwrlevel" 2>/dev/null
            echo "${'$'}MAX_MHZ" > "${'$'}KGSL/min_clock_mhz" 2>/dev/null
            CUR_MHZ=${'$'}(cat "${'$'}KGSL/clock_mhz" 2>/dev/null)
            NEW_MIN=${'$'}(cat "${'$'}KGSL/min_clock_mhz" 2>/dev/null)
            echo "OK cur=${'$'}CUR_MHZ min=${'$'}NEW_MIN max=${'$'}MAX_MHZ orig_min=${'$'}ORIG_MIN orig_def=${'$'}ORIG_DEF orig_idle=${'$'}ORIG_IDLE low_mhz=${'$'}LOW_MHZ low_pwr=${'$'}LOW_PWR"
        """.trimIndent()

        internal fun buildRestoreScript(def: SavedDefaults): String = """
            KGSL=$KGSL_DIR
            [ -d "${'$'}KGSL" ] || exit 0
            echo 0 > "${'$'}KGSL/force_clk_on" 2>/dev/null
            echo 0 > "${'$'}KGSL/force_bus_on" 2>/dev/null
            echo 0 > "${'$'}KGSL/force_rail_on" 2>/dev/null
            echo ${def.idleTimerMs} > "${'$'}KGSL/idle_timer" 2>/dev/null
            echo ${def.minMhz} > "${'$'}KGSL/min_clock_mhz" 2>/dev/null
            echo ${def.defaultPwrlevel} > "${'$'}KGSL/default_pwrlevel" 2>/dev/null
            echo "min=${'$'}(cat "${'$'}KGSL/min_clock_mhz" 2>/dev/null) def=${'$'}(cat "${'$'}KGSL/default_pwrlevel" 2>/dev/null)"
        """.trimIndent()

        internal fun parseLockOutput(output: String): ParsedLockResult? {
            val okLine = output.lineSequence().lastOrNull { it.trim().startsWith("OK ") } ?: return null
            val kv = HashMap<String, Int>()
            for (tok in okLine.trim().split(Regex("\\s+")).drop(1)) {
                val eq = tok.indexOf('=')
                if (eq > 0 && eq < tok.length - 1) {
                    tok.substring(eq + 1).toIntOrNull()?.let { kv[tok.substring(0, eq)] = it }
                }
            }
            val maxMhz = kv["max"] ?: return null
            return ParsedLockResult(
                curMhz = kv["cur"] ?: 0,
                minMhz = kv["min"] ?: 0,
                maxMhz = maxMhz,
                origMinMhz = kv["orig_min"] ?: 0,
                origDefPwr = kv["orig_def"] ?: -1,
                origIdleMs = kv["orig_idle"] ?: 0,
                lowestAvailMhz = kv["low_mhz"] ?: 0,
                lowestPwrlevel = kv["low_pwr"] ?: -1,
            )
        }
    }
}
