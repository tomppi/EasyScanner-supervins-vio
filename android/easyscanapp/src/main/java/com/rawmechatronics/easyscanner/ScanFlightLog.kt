package com.rawmechatronics.easyscanner

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.SystemClock
import android.provider.MediaStore
import android.util.Log
import java.io.BufferedWriter
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStreamWriter
import java.io.PrintWriter
import java.io.StringWriter
import java.text.SimpleDateFormat
import java.util.ArrayDeque
import java.util.Date
import java.util.LinkedHashMap
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.LinkedBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong

/**
 * Sober, zero-hot-path-overhead flight recorder and live subsystem health registry.
 *
 * Captures every significant lifecycle action, hardware/model initialization result,
 * periodic health heartbeat, and every failure/bypass/degradation across both Kotlin
 * and native C++ (`flight_log.cpp` inside `libsupervins_jni.so`):
 *   - Persists continuously to `<extFilesDir>/logs/session_YYYYMMDD_HHMMSS.log` (rotating old files).
 *   - Mirrors every event to logcat under a single clean tag (`ScanLog`).
 *   - Deduplicates high-frequency repeating failures (logs 1st immediately, summarizes every N s,
 *     and logs immediately on recovery).
 *   - Tracks live subsystem health (`OK` / `WARN` / `FAIL` / `BYPASS` / `OFF`) for the HUD pill
 *     and in-app viewer dialog.
 *   - Copies the active log into each scan session directory (`flight.log`) on save/stop.
 */
object ScanFlightLog {
    const val LOGCAT_TAG = "ScanLog"
    private const val MAX_RING_ENTRIES = 2000
    private const val MAX_SESSION_FILES = 15
    private const val FLUSH_POLL_MS = 250L

    enum class Level(val tag: String) {
        ACT("ACT"),
        OK("OK"),
        INFO("INFO"),
        WARN("WARN"),
        FAIL("FAIL"),
        CRASH("CRSH"),
    }

    enum class State(val tag: String, val isFault: Boolean, val isWarn: Boolean) {
        INIT("INIT", false, false),
        OK("OK", false, false),
        WARN("WARN", false, true),
        FAIL("FAIL", true, false),
        BYPASS("BYPASS", true, false),
        OFF("OFF", false, false),
    }

    data class Event(
        val seq: Long,
        val wallMs: Long,
        val level: Level,
        val subsys: String,
        val message: String,
        val fromNative: Boolean = false,
    ) {
        fun formatLine(): String {
            return "${formatTime(wallMs)} [${level.tag.padEnd(4)}] [${subsys.take(12).padEnd(12)}] $message"
        }
    }

    data class SubsystemHealth(
        val subsys: String,
        val state: State,
        val detail: String,
        val failCount: Long,
        val updatedAtMs: Long,
    )

    private data class RateBucket(
        var lastEmitMonoMs: Long = 0L,
        var suppressedSinceEmit: Long = 0L,
        var totalCount: Long = 0L,
        var active: Boolean = false,
    )

    private sealed class WriteItem {
        data class Line(val text: String, val flushNow: Boolean) : WriteItem()
        data class FlushBarrier(val latch: CountDownLatch) : WriteItem()
    }

    private val lock = Any()
    private val ring = ArrayDeque<Event>(MAX_RING_ENTRIES)
    private val rateBuckets = HashMap<String, RateBucket>()
    private val kotlinHealth = LinkedHashMap<String, SubsystemHealth>()
    private val nativeHealth = LinkedHashMap<String, SubsystemHealth>()
    private val seqGen = AtomicLong(1L)
    @Volatile private var lastNativeSeq = 0L
    @Volatile private var sessionFile: File? = null
    @Volatile private var logsDir: File? = null
    @Volatile private var nativeBridgeEnabled = false
    @Volatile private var androidLogAvailable = true
    private val initialized = AtomicBoolean(false)
    private val crashHandlerInstalled = AtomicBoolean(false)
    private val writeQueue = LinkedBlockingQueue<WriteItem>(4096)
    @Volatile private var writerThread: Thread? = null

    /**
     * Initializes persistent session logging under `<baseDir>/logs/session_YYYYMMDD_HHMMSS.log`,
     * attaches the native C++ flight log to the same file, rotates old logs, and installs
     * the uncaught exception handler. Safe to call multiple times (no-op after first init).
     */
    fun init(context: Context, versionName: String = "", versionCode: Int = 0) {
        val baseDir = context.getExternalFilesDir(null) ?: context.filesDir
        initInDir(
            dir = File(baseDir, "logs"),
            enableNativeBridge = NativeLib.hasSuperVins,
            installCrashHook = true,
            headerMeta = buildHeaderMeta(versionName, versionCode),
        )
    }

    /** Testable entry point (works on host JVM without Android Context). */
    internal fun initInDir(
        dir: File,
        enableNativeBridge: Boolean = false,
        installCrashHook: Boolean = false,
        headerMeta: String = "",
    ) {
        if (!initialized.compareAndSet(false, true)) return
        dir.mkdirs()
        logsDir = dir
        pruneOldLogs(dir)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val file = File(dir, "session_$stamp.log")
        sessionFile = file
        nativeBridgeEnabled = enableNativeBridge

        startWriterThread(file)

        if (enableNativeBridge) {
            runCatching {
                NativeLib.nativeFlightLogSetFile(file.absolutePath)
            }.onFailure {
                nativeBridgeEnabled = false
            }
        }
        if (installCrashHook) {
            installCrashHandler()
        }

        act("APP", "Session started ($headerMeta) log=${file.name}")
    }

    /** Resets in-memory state (for JVM unit tests only). */
    internal fun resetForTest() {
        flushSync(500L)
        writerThread?.interrupt()
        writerThread = null
        synchronized(lock) {
            ring.clear()
            rateBuckets.clear()
            kotlinHealth.clear()
            nativeHealth.clear()
            lastNativeSeq = 0L
        }
        writeQueue.clear()
        sessionFile = null
        logsDir = null
        nativeBridgeEnabled = false
        initialized.set(false)
    }

    fun currentLogFile(): File? = sessionFile

    fun act(subsys: String, message: String) = record(Level.ACT, subsys, message)
    fun ok(subsys: String, message: String) = record(Level.OK, subsys, message)
    fun info(subsys: String, message: String) = record(Level.INFO, subsys, message)
    fun warn(subsys: String, message: String) = record(Level.WARN, subsys, message)
    fun fail(subsys: String, message: String, error: Throwable? = null) {
        val full = if (error != null) {
            "$message (${error.javaClass.simpleName}: ${error.message ?: "no message"})"
        } else {
            message
        }
        record(Level.FAIL, subsys, full)
    }

    /**
     * Updates the live health status of a subsystem and optionally logs a sober status line
     * when the state changes or becomes FAIL/BYPASS/WARN.
     */
    fun setStatus(
        subsys: String,
        state: State,
        detail: String,
        logTransition: Boolean = true,
    ) {
        val key = subsys.trim().uppercase(Locale.US)
        val clean = sanitize(detail)
        val now = System.currentTimeMillis()
        var prev: SubsystemHealth? = null
        synchronized(lock) {
            prev = kotlinHealth[key]
            val fails = (prev?.failCount ?: 0L) + if (state.isFault) 1L else 0L
            kotlinHealth[key] = SubsystemHealth(key, state, clean, fails, now)
        }
        if (logTransition && (prev == null || prev?.state != state || (state.isFault && prev?.detail != clean))) {
            val lvl = when (state) {
                State.OK -> Level.OK
                State.WARN -> Level.WARN
                State.FAIL, State.BYPASS -> Level.FAIL
                State.INIT, State.OFF -> Level.ACT
            }
            record(lvl, key, "${state.tag}: $clean")
        }
    }

    /**
     * Rate-limited failure/warning logger for hot loops (60 Hz camera/laser/VIO).
     * Logs the 1st occurrence immediately, suppresses duplicates for [intervalMs],
     * and logs a periodic count while the condition persists.
     */
    fun failRateLimited(
        key: String,
        subsys: String,
        message: String,
        level: Level = Level.FAIL,
        intervalMs: Long = 5000L,
        updateStatus: State? = if (level == Level.FAIL) State.FAIL else State.WARN,
    ) {
        val mono = monotonicMs()
        var shouldEmit = false
        var suppressed = 0L
        var total = 0L
        var elapsed = 0L
        var first = false
        synchronized(lock) {
            val b = rateBuckets.getOrPut(key) { RateBucket() }
            first = !b.active
            b.active = true
            b.totalCount++
            total = b.totalCount
            elapsed = mono - b.lastEmitMonoMs
            if (first || elapsed >= intervalMs) {
                shouldEmit = true
                suppressed = b.suppressedSinceEmit
                b.suppressedSinceEmit = 0L
                b.lastEmitMonoMs = mono
            } else {
                b.suppressedSinceEmit++
            }
        }
        if (updateStatus != null && (first || shouldEmit)) {
            setStatus(subsys, updateStatus, message, logTransition = false)
        }
        if (shouldEmit) {
            val line = if (!first && suppressed > 0L) {
                "$message (repeated ${suppressed + 1}x in ${"%.1f".format(Locale.US, elapsed / 1000.0)}s, total=$total)"
            } else {
                message
            }
            record(level, subsys, line)
        }
    }

    /** Clears a rate-limited failure key and logs a sober recovery line if it was active. */
    fun recover(
        key: String,
        subsys: String,
        detail: String,
        newStatus: State? = State.OK,
    ) {
        var totalFailed = 0L
        var wasActive = false
        synchronized(lock) {
            val b = rateBuckets[key]
            if (b != null && b.active) {
                wasActive = true
                totalFailed = b.totalCount
                b.active = false
                b.suppressedSinceEmit = 0L
                b.totalCount = 0L
            }
        }
        if (newStatus != null) {
            setStatus(subsys, newStatus, detail, logTransition = false)
        }
        if (wasActive) {
            record(Level.OK, subsys, "RECOVERED after ${totalFailed}x failures: $detail")
        }
    }

    /** Pulls any new native C++ events and subsystem statuses into memory. */
    fun syncFromNative() {
        if (!nativeBridgeEnabled) return
        val drained = runCatching { NativeLib.nativeFlightLogDrainEvents(lastNativeSeq) }.getOrNull()
        if (!drained.isNullOrEmpty()) {
            val lines = drained.split('\n')
            synchronized(lock) {
                for (raw in lines) {
                    if (raw.isEmpty()) continue
                    val parts = raw.split('\t', limit = 5)
                    if (parts.size < 5) continue
                    val nSeq = parts[0].toLongOrNull() ?: continue
                    if (nSeq > lastNativeSeq) lastNativeSeq = nSeq
                    val wallMs = parts[1].toLongOrNull() ?: System.currentTimeMillis()
                    val level = parseLevel(parts[2])
                    val subsys = parts[3]
                    val msg = parts[4]
                    appendRingLocked(Event(seqGen.getAndIncrement(), wallMs, level, subsys, msg, fromNative = true))
                }
            }
        }
        val statusTsv = runCatching { NativeLib.nativeFlightLogGetStatuses() }.getOrNull()
        if (!statusTsv.isNullOrEmpty()) {
            val lines = statusTsv.split('\n')
            synchronized(lock) {
                for (raw in lines) {
                    if (raw.isEmpty()) continue
                    val parts = raw.split('\t', limit = 5)
                    if (parts.size < 5) continue
                    val sub = parts[0]
                    val st = parseState(parts[1])
                    val fails = parts[2].toLongOrNull() ?: 0L
                    val ts = parts[3].toLongOrNull() ?: System.currentTimeMillis()
                    val detail = parts[4]
                    nativeHealth[sub] = SubsystemHealth(sub, st, detail, fails, ts)
                }
            }
        }
    }

    /** Returns merged live health for all subsystems (native + Kotlin), sorted with faults first. */
    fun snapshotHealth(): List<SubsystemHealth> {
        syncFromNative()
        val merged = LinkedHashMap<String, SubsystemHealth>()
        synchronized(lock) {
            for ((k, v) in nativeHealth) merged[k] = v
            for ((k, v) in kotlinHealth) {
                val existing = merged[k]
                // Prefer fault/newer entry when both Kotlin and native report on the same subsystem.
                merged[k] = when {
                    existing == null -> v
                    existing.state.isFault && !v.state.isFault && existing.updatedAtMs >= v.updatedAtMs - 2000L -> existing
                    v.updatedAtMs >= existing.updatedAtMs -> v.copy(failCount = maxOf(v.failCount, existing.failCount))
                    else -> existing.copy(failCount = maxOf(v.failCount, existing.failCount))
                }
            }
        }
        return merged.values.sortedWith(
            compareBy<SubsystemHealth>(
                { if (it.state.isFault) 0 else if (it.state.isWarn) 1 else if (it.state == State.OK) 2 else 3 },
                { it.subsys },
            ),
        )
    }

    /** Returns chronological event snapshot sorted by wall-clock timestamp (optionally filtered). */
    fun snapshotEvents(
        faultsOnly: Boolean = false,
        actionsOnly: Boolean = false,
        maxCount: Int = MAX_RING_ENTRIES,
    ): List<Event> {
        syncFromNative()
        synchronized(lock) {
            val list = ArrayList<Event>(ring.size)
            for (ev in ring) {
                if (faultsOnly && ev.level != Level.FAIL && ev.level != Level.WARN && ev.level != Level.CRASH) continue
                if (actionsOnly && ev.level != Level.ACT && ev.level != Level.OK && ev.level != Level.FAIL && ev.level != Level.CRASH) continue
                list.add(ev)
            }
            list.sortWith(compareBy<Event>({ it.wallMs }, { it.seq }))
            return if (list.size > maxCount) list.subList(list.size - maxCount, list.size) else list
        }
    }

    /** Short badge summary for the HUD pill: `(faultCount, warnCount, headlineFault)`. */
    data class HealthBadge(val faultCount: Int, val warnCount: Int, val topFault: String?)

    fun healthBadge(): HealthBadge {
        val list = snapshotHealth()
        var faults = 0
        var warns = 0
        var topFault: String? = null
        for (h in list) {
            if (h.state.isFault) {
                faults++
                if (topFault == null) topFault = "${h.subsys}: ${h.detail}"
            } else if (h.state.isWarn) {
                warns++
            }
        }
        return HealthBadge(faults, warns, topFault)
    }

    /** Builds a full plain-text sober diagnostic report (truth table + chronological events). */
    fun formatFullReport(faultsOnly: Boolean = false, actionsOnly: Boolean = false): String {
        val health = snapshotHealth()
        val events = snapshotEvents(faultsOnly = faultsOnly, actionsOnly = actionsOnly)
        val sb = StringBuilder(4096)
        sb.append("=== EasyScanner Flight Log ===\n")
        sessionFile?.let { sb.append("File: ").append(it.absolutePath).append('\n') }
        sb.append("\n--- Subsystem Health (${health.size}) ---\n")
        for (h in health) {
            val failSuffix = if (h.failCount > 0L) " [fails=${h.failCount}]" else ""
            sb.append(
                "${h.subsys.padEnd(13)} ${h.state.tag.padEnd(6)} ${h.detail}$failSuffix\n",
            )
        }
        sb.append("\n--- Events (${events.size}) ---\n")
        for (ev in events) {
            sb.append(ev.formatLine()).append('\n')
        }
        return sb.toString()
    }

    /** Flushes pending lines synchronously to disk (safe for onPause/onStop/crash/copy). */
    fun flushSync(timeoutMs: Long = 1000L) {
        val t = writerThread
        if (t == null || !t.isAlive) return
        val latch = CountDownLatch(1)
        if (writeQueue.offer(WriteItem.FlushBarrier(latch))) {
            runCatching { latch.await(timeoutMs, TimeUnit.MILLISECONDS) }
        }
    }

    /** Copies the current session log (with subsystem status summary footer) into a scan folder. */
    fun copyToSessionDir(sessionDir: File?): File? {
        if (sessionDir == null || !sessionDir.isDirectory) return null
        return runCatching {
            flushSync(800L)
            val dst = File(sessionDir, "flight.log")
            val src = sessionFile
            if (src != null && src.isFile) {
                src.copyTo(dst, overwrite = true)
                // Append the live truth table snapshot at the end so any scan folder is self-contained.
                val health = snapshotHealth()
                val footer = buildString {
                    append("\n=== Subsystem Health Snapshot @ ")
                    append(formatTime(System.currentTimeMillis()))
                    append(" ===\n")
                    for (h in health) {
                        append("${h.subsys.padEnd(13)} ${h.state.tag.padEnd(6)} fails=${h.failCount} ${h.detail}\n")
                    }
                }
                dst.appendText(footer)
            } else {
                dst.writeText(formatFullReport())
            }
            dst
        }.getOrNull()
    }

    /** Exports the complete sober flight log report to `Downloads/EasyScanner/logs/`. */
    fun exportToDownloads(context: Context): Pair<Uri, String> {
        flushSync(1000L)
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val name = "easyscanner_flight_$stamp.txt"
        val report = formatFullReport()
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, name)
            put(MediaStore.Downloads.MIME_TYPE, "text/plain")
            put(
                MediaStore.Downloads.RELATIVE_PATH,
                Environment.DIRECTORY_DOWNLOADS + "/" + SessionExport.DOWNLOADS_DIR + "/logs",
            )
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = context.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("MediaStore refused log export")
        try {
            context.contentResolver.openOutputStream(uri)?.use { out ->
                out.write(report.toByteArray(Charsets.UTF_8))
                out.flush()
            } ?: throw IOException("Unable to open MediaStore output stream")
            context.contentResolver.update(
                uri,
                ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) },
                null,
                null,
            )
            act("LOG", "Exported flight log to Downloads/${SessionExport.DOWNLOADS_DIR}/logs/$name")
            return uri to "${SessionExport.DOWNLOADS_DIR}/logs/$name"
        } catch (e: Exception) {
            runCatching { context.contentResolver.delete(uri, null, null) }
            throw e
        }
    }

    fun clearDisplayBuffer() {
        synchronized(lock) {
            ring.clear()
        }
        act("LOG", "In-app log buffer cleared (session file preserved)")
    }

    private fun record(level: Level, subsys: String, message: String) {
        val wallMs = System.currentTimeMillis()
        val sub = sanitize(subsys).uppercase(Locale.US)
        val clean = sanitize(message)
        val ev = Event(seqGen.getAndIncrement(), wallMs, level, sub, clean, fromNative = false)
        synchronized(lock) {
            appendRingLocked(ev)
        }
        val formatted = ev.formatLine()
        val urgent = level == Level.FAIL || level == Level.CRASH || level == Level.ACT
        if (!writeQueue.offer(WriteItem.Line(formatted, flushNow = urgent))) {
            // Queue full under extreme storm: drop oldest non-barrier item so we never block caller.
            writeQueue.poll()
            writeQueue.offer(WriteItem.Line(formatted, flushNow = urgent))
        }
        logToLogcat(level, sub, clean)
    }

    private fun appendRingLocked(ev: Event) {
        while (ring.size >= MAX_RING_ENTRIES) {
            ring.removeFirst()
        }
        ring.addLast(ev)
    }

    private fun startWriterThread(file: File) {
        val t = Thread({
            if (nativeBridgeEnabled) {
                runCatching { NativeLib.nativePinCurrentThreadToLittle("es-flight-log", 6) }
            }
            var writer: BufferedWriter? = null
            try {
                writer = BufferedWriter(OutputStreamWriter(FileOutputStream(file, true), Charsets.UTF_8), 8192)
                var dirty = false
                while (!Thread.currentThread().isInterrupted) {
                    val item = writeQueue.poll(FLUSH_POLL_MS, TimeUnit.MILLISECONDS)
                    if (item == null) {
                        if (dirty) {
                            writer.flush()
                            dirty = false
                        }
                        continue
                    }
                    when (item) {
                        is WriteItem.Line -> {
                            writer.write(item.text)
                            writer.newLine()
                            dirty = true
                            if (item.flushNow) {
                                writer.flush()
                                dirty = false
                            }
                        }
                        is WriteItem.FlushBarrier -> {
                            if (dirty) {
                                writer.flush()
                                dirty = false
                            }
                            item.latch.countDown()
                        }
                    }
                }
            } catch (_: InterruptedException) {
                // Normal shutdown (e.g. unit test reset)
            } catch (_: Throwable) {
                // Never crash the app from the logger thread
            } finally {
                runCatching { writer?.flush() }
                runCatching { writer?.close() }
            }
        }, "es-flight-log").apply {
            isDaemon = true
            start()
        }
        writerThread = t
    }

    private fun installCrashHandler() {
        if (!crashHandlerInstalled.compareAndSet(false, true)) return
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { thread, throwable ->
            try {
                val sw = StringWriter()
                throwable.printStackTrace(PrintWriter(sw))
                val stack = sw.toString().lineSequence().take(12).joinToString(" | ")
                record(Level.CRASH, "CRASH", "Uncaught on thread '${thread.name}': $stack")
                setStatus("APP", State.FAIL, "CRASH: ${throwable.javaClass.simpleName}: ${throwable.message}", logTransition = false)
                flushSync(1500L)
            } catch (_: Throwable) {
            }
            prev?.uncaughtException(thread, throwable)
        }
    }

    private fun pruneOldLogs(dir: File) {
        val files = dir.listFiles { f -> f.isFile && f.name.startsWith("session_") && f.name.endsWith(".log") }
            ?.sortedByDescending { it.lastModified() }
            ?: return
        if (files.size > MAX_SESSION_FILES) {
            for (f in files.drop(MAX_SESSION_FILES)) {
                runCatching { f.delete() }
            }
        }
    }

    private fun buildHeaderMeta(versionName: String, versionCode: Int): String {
        val ver = if (versionName.isNotBlank()) "v$versionName($versionCode)" else "dev"
        val dev = runCatching { "${Build.MANUFACTURER} ${Build.MODEL} API${Build.VERSION.SDK_INT}" }
            .getOrDefault("JVM")
        val maxMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L)
        return "$ver | $dev | maxHeap=${maxMb}MB"
    }

    private fun logToLogcat(level: Level, subsys: String, msg: String) {
        if (!androidLogAvailable) return
        try {
            val line = "[${level.tag.padEnd(4)}] [$subsys] $msg"
            when (level) {
                Level.WARN -> Log.w(LOGCAT_TAG, line)
                Level.FAIL, Level.CRASH -> Log.e(LOGCAT_TAG, line)
                else -> Log.i(LOGCAT_TAG, line)
            }
        } catch (_: RuntimeException) {
            androidLogAvailable = false
        }
    }

    private fun monotonicMs(): Long {
        return try {
            SystemClock.elapsedRealtime()
        } catch (_: Throwable) {
            System.nanoTime() / 1_000_000L
        }
    }

    private fun sanitize(s: String): String =
        s.replace('\n', ' ').replace('\r', ' ').replace('\t', ' ').trim()

    private fun formatTime(wallMs: Long): String {
        val sdf = SimpleDateFormat("HH:mm:ss.SSS", Locale.US)
        return sdf.format(Date(wallMs))
    }

    private fun parseLevel(s: String): Level = when (s.trim()) {
        "ACT" -> Level.ACT
        "OK" -> Level.OK
        "WARN" -> Level.WARN
        "FAIL" -> Level.FAIL
        "CRSH", "CRASH" -> Level.CRASH
        else -> Level.INFO
    }

    private fun parseState(s: String): State = when (s.trim()) {
        "OK" -> State.OK
        "WARN" -> State.WARN
        "FAIL" -> State.FAIL
        "BYPASS" -> State.BYPASS
        "OFF" -> State.OFF
        else -> State.INIT
    }
}
