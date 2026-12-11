package com.rawmechatronics.easyscanner

import android.content.Context
import android.os.Process
import android.util.Log
import java.io.File
import java.util.ArrayDeque
import java.util.Locale
import kotlin.math.sqrt

/**
 * Decoupled bridge from `:easyscanapp` to `:splatproto`'s native `FixAB` ReSplat patch refiner.
 * Instantiated lazily via reflection (`com.tomppi.splatproto.ResplatLiveRefiner`) so `:easyscanapp`
 * does not introduce a circular Gradle dependency on `:splatproto`.
 */
interface SplatLiveRefinerBridge {
    data class StateInfo(
        val numViews: Int,
        val rotCode: Int,
        val poseScale: Float,
        val nearPlane: Float,
        val farPlane: Float,
    )

    data class QueuedPhoto(
        val yBytes: ByteArray,
        val uBytes: ByteArray,
        val vBytes: ByteArray,
        val width: Int,
        val height: Int,
        val yStride: Int,
        val uvStride: Int,
        val uvPixStride: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val dist: DoubleArray,
        val c2wMetric16: FloatArray,
        val arHolePct: Float,
        val arAmberPct: Float,
        val captureTsMs: Long,
    )

    data class PatchOutcome(
        val ok: Boolean,
        val totalViews: Int,
        val totalGaussians: Int,
        val carvedGaussians: Int,
        val elapsedMs: Double,
        val newRawC2ws16: FloatArray,
        val newRawKnorms4: FloatArray,
        val newCount: Int,
        val message: String,
    )

    fun isModelAvailable(context: Context): Boolean
    fun readStateHeader(stateFile: File): StateInfo?
    fun runPatchFixAB(
        context: Context,
        plyFile: File,
        stateFile: File,
        photos: List<QueuedPhoto>,
        stateInfo: StateInfo,
        onProgress: (stage: String, frac: Float) -> Boolean,
    ): PatchOutcome
}

/**
 * Non-blocking FIFO Photo Refinement Queue for live delayed ReSplat updates under 2-World VIO Lock.
 *
 * Photos captured manually (`+Snap`) or automatically (`Auto` when walking over Cyan holes / Amber
 * discrepancies with >= 6.5 cm real 3D translation parallax and clean pose lock) are staged into
 * 4-view batches (or flushed early with 1..3 views) and queued in FIFO order. A single low-priority
 * background worker drains the queue sequentially using O(1) Local-Window `FixAB` (Anchor-Guided
 * A+B + Free-Space Carving + Local Group C) with HTP breathing, then hot-swaps the updated splat
 * straight into `SplatLockEngine` without dropping VIO lock.
 */
class SplatLiveRefineQueue(
    private val context: Context,
    private val onPatchCommitted: (
        plyFile: File,
        newRawC2ws16: FloatArray,
        newRawKnorms4: FloatArray,
        newCount: Int,
        outcome: SplatLiveRefinerBridge.PatchOutcome,
    ) -> Unit,
    private val onStateChanged: (QueueSnapshot) -> Unit,
) {
    companion object {
        private const val TAG = "SplatRefineQ"
        const val BATCH_SIZE = 4
        const val MAX_PENDING_JOBS = 6
        private const val AUTO_MIN_INTERVAL_MS = 500L
        // Require real 3D translation baseline (>= 6.5 cm) for crisp ReSplat triangulation (never pure rotation)
        private const val AUTO_MIN_TRANS_M = 0.065f
        private const val AUTO_HOLE_THRESH_PCT = 2.2f // >= 2.2% Cyan holes
        private const val AUTO_AMBER_THRESH_PCT = 6.0f // or >= 6.0% Amber photometric diff
    }

    data class QueueSnapshot(
        val attached: Boolean = false,
        val stateAvailable: Boolean = false,
        val modelsAvailable: Boolean = false,
        val autoEnabled: Boolean = false,
        val stagedCount: Int = 0,
        val pendingJobs: Int = 0,
        val isProcessing: Boolean = false,
        val activeStage: String = "",
        val completedPatches: Int = 0,
        val totalViews: Int = 0,
        val lastMessage: String = "",
    ) {
        val queuedPhotosTotal: Int
            get() = stagedCount + pendingJobs * BATCH_SIZE

        fun compactHudText(): String {
            if (!attached) return ""
            if (!modelsAvailable) return "Refine: ReSplat models missing"
            if (!stateAvailable) return "Refine: Rebuild splat once to enable live refine"
            return when {
                isProcessing -> {
                    val qTag = if (pendingJobs > 0 || stagedCount > 0) " (Q:${pendingJobs} +${stagedCount})" else ""
                    "$activeStage$qTag"
                }
                pendingJobs > 0 -> "Refine: ${pendingJobs} batch queued (+${stagedCount})"
                stagedCount > 0 -> "Refine: ${stagedCount}/${BATCH_SIZE} photos staged (hold +Snap to run now)"
                completedPatches > 0 -> lastMessage.ifBlank { "Refined ${completedPatches}× (${totalViews}v)" }
                autoEnabled -> "Auto-Queue ON — walk over Cyan holes / Amber gaps"
                else -> "Live Refine ready (${totalViews}v) — tap +Snap or Auto"
            }
        }
    }

    private data class PatchJob(
        val plyFile: File,
        val stateFile: File,
        val photos: List<SplatLiveRefinerBridge.QueuedPhoto>,
    )

    private val lock = Object()
    private val bridge: SplatLiveRefinerBridge? = runCatching {
        Class.forName("com.tomppi.splatproto.ResplatLiveRefiner")
            .getDeclaredConstructor()
            .newInstance() as SplatLiveRefinerBridge
    }.onFailure {
        Log.w(TAG, "ResplatLiveRefiner bridge unavailable: ${it.message}")
    }.getOrNull()

    private var activePly: File? = null
    private var activeStateFile: File? = null
    private var activeStateInfo: SplatLiveRefinerBridge.StateInfo? = null
    private var modelsOk: Boolean = false
    private var autoMode: Boolean = false
    private val staged = ArrayList<SplatLiveRefinerBridge.QueuedPhoto>(BATCH_SIZE)
    private val pending = ArrayDeque<PatchJob>()
    private var processing: Boolean = false
    private var activeStage: String = ""
    private var completedPatches: Int = 0
    private var lastMessage: String = ""
    private var lastCapturedC2w: FloatArray? = null
    private var lastCaptureMs: Long = 0L
    @Volatile private var cancelCurrent: Boolean = false
    @Volatile private var closed: Boolean = false

    private val worker = Thread({ workerLoop() }, "splat-refine-q").apply {
        isDaemon = true
        start()
    }

    fun attach(plyFile: File): QueueSnapshot {
        val appCtx = context.applicationContext ?: context
        val b = bridge
        val mOk = b?.isModelAvailable(appCtx) == true
        val stFile = SplatWorldLock.findStateFile(appCtx, plyFile)
        val stInfo = if (stFile != null && b != null) b.readStateHeader(stFile) else null
        val snap: QueueSnapshot
        synchronized(lock) {
            cancelCurrent = true
            staged.clear()
            pending.clear()
            activePly = plyFile
            activeStateFile = if (stInfo != null) stFile else null
            activeStateInfo = stInfo
            modelsOk = mOk
            autoMode = false
            completedPatches = 0
            lastCapturedC2w = null
            lastCaptureMs = 0L
            lastMessage = if (stInfo != null) "Ready (${stInfo.numViews}v)" else ""
            snap = snapshotLocked()
        }
        Log.i(TAG, "Attached ${plyFile.name}: modelsOk=$mOk state=${stFile?.name} V=${stInfo?.numViews ?: 0}")
        onStateChanged(snap)
        return snap
    }

    fun detach() {
        val snap: QueueSnapshot
        synchronized(lock) {
            cancelCurrent = true
            activePly = null
            activeStateFile = null
            activeStateInfo = null
            autoMode = false
            staged.clear()
            pending.clear()
            activeStage = ""
            lastMessage = ""
            lastCapturedC2w = null
            snap = snapshotLocked()
        }
        onStateChanged(snap)
    }

    fun shutdown() {
        synchronized(lock) {
            closed = true
            cancelCurrent = true
            staged.clear()
            pending.clear()
            lock.notifyAll()
        }
    }

    fun snapshot(): QueueSnapshot = synchronized(lock) { snapshotLocked() }

    fun setAutoEnabled(enabled: Boolean): QueueSnapshot {
        val snap: QueueSnapshot
        synchronized(lock) {
            autoMode = enabled && activeStateInfo != null && modelsOk
            if (autoMode) {
                lastCapturedC2w = null // allow immediate capture on first hole/gap seen
            }
            snap = snapshotLocked()
        }
        onStateChanged(snap)
        return snap
    }

    fun toggleAuto(): QueueSnapshot = setAutoEnabled(!snapshot().autoEnabled)

    fun canAcceptPhotos(): Boolean = synchronized(lock) {
        activePly != null && activeStateFile != null && activeStateInfo != null && modelsOk &&
            pending.size < MAX_PENDING_JOBS
    }

    /** Fast non-allocating check called on the camera/frame loop when Auto-Queue is enabled. */
    fun shouldAutoCapture(
        c2wMetric16: FloatArray,
        arHolePct: Float,
        arAmberPct: Float,
        nowMs: Long,
    ): Boolean {
        synchronized(lock) {
            if (!autoMode || activeStateInfo == null || !modelsOk) return false
            if (pending.size >= MAX_PENDING_JOBS) return false
            if ((nowMs - lastCaptureMs) < AUTO_MIN_INTERVAL_MS) return false
            if (arHolePct < AUTO_HOLE_THRESH_PCT && arAmberPct < AUTO_AMBER_THRESH_PCT) return false
            val prev = lastCapturedC2w ?: return true
            val dx = c2wMetric16[3] - prev[3]
            val dy = c2wMetric16[7] - prev[7]
            val dz = c2wMetric16[11] - prev[11]
            val transM = sqrt(dx * dx + dy * dy + dz * dz)
            return transM >= AUTO_MIN_TRANS_M
        }
    }

    /** Enqueues 1 locked photo into the staging buffer; auto-promotes every 4 photos into a FIFO PatchJob. */
    fun enqueuePhoto(photo: SplatLiveRefinerBridge.QueuedPhoto): Boolean {
        val snap: QueueSnapshot
        synchronized(lock) {
            val ply = activePly ?: return false
            val stFile = activeStateFile ?: return false
            if (activeStateInfo == null || !modelsOk) return false
            if (pending.size >= MAX_PENDING_JOBS) return false
            staged.add(photo)
            lastCapturedC2w = photo.c2wMetric16.copyOf()
            lastCaptureMs = photo.captureTsMs
            if (staged.size >= BATCH_SIZE) {
                val batch = ArrayList(staged)
                staged.clear()
                pending.addLast(PatchJob(ply, stFile, batch))
                cancelCurrent = false
                lock.notifyAll()
            }
            snap = snapshotLocked()
        }
        onStateChanged(snap)
        return true
    }

    /** Immediately promotes any 1..3 staged photos into a FIFO PatchJob without waiting for 4. */
    fun flushStagedNow(): Boolean {
        val snap: QueueSnapshot
        val promoted: Boolean
        synchronized(lock) {
            val ply = activePly
            val stFile = activeStateFile
            if (ply != null && stFile != null && activeStateInfo != null && modelsOk && staged.isNotEmpty()) {
                val batch = ArrayList(staged)
                staged.clear()
                pending.addLast(PatchJob(ply, stFile, batch))
                cancelCurrent = false
                lock.notifyAll()
                promoted = true
            } else {
                promoted = false
            }
            snap = snapshotLocked()
        }
        onStateChanged(snap)
        return promoted
    }

    private fun snapshotLocked(): QueueSnapshot = QueueSnapshot(
        attached = activePly != null,
        stateAvailable = activeStateInfo != null,
        modelsAvailable = modelsOk,
        autoEnabled = autoMode,
        stagedCount = staged.size,
        pendingJobs = pending.size,
        isProcessing = processing,
        activeStage = activeStage,
        completedPatches = completedPatches,
        totalViews = activeStateInfo?.numViews ?: 0,
        lastMessage = lastMessage,
    )

    private fun workerLoop() {
        runCatching { Process.setThreadPriority(Process.THREAD_PRIORITY_BACKGROUND) }
        val appCtx = context.applicationContext ?: context
        while (true) {
            val job: PatchJob
            val stInfo: SplatLiveRefinerBridge.StateInfo
            val b = bridge ?: return
            synchronized(lock) {
                while (!closed && pending.isEmpty()) {
                    try {
                        lock.wait()
                    } catch (_: InterruptedException) {
                        return
                    }
                }
                if (closed) return
                job = pending.removeFirst()
                if (job.plyFile != activePly || job.stateFile != activeStateFile) {
                    continue
                }
                stInfo = b.readStateHeader(job.stateFile) ?: activeStateInfo ?: continue
                activeStateInfo = stInfo
                processing = true
                cancelCurrent = false
                activeStage = "Refining +${job.photos.size}v…"
                onStateChanged(snapshotLocked())
            }

            val outcome = runCatching {
                b.runPatchFixAB(
                    context = appCtx,
                    plyFile = job.plyFile,
                    stateFile = job.stateFile,
                    photos = job.photos,
                    stateInfo = stInfo,
                    onProgress = { stage, frac ->
                        if (closed || cancelCurrent) return@runPatchFixAB false
                        val short = stage.removePrefix("Live Refine: ").removePrefix("ReSplat: ")
                        val pct = (frac * 100f).toInt().coerceIn(0, 99)
                        val snap = synchronized(lock) {
                            activeStage = "$short ($pct%)"
                            snapshotLocked()
                        }
                        onStateChanged(snap)
                        true
                    },
                )
            }.getOrElse { err ->
                Log.e(TAG, "FixAB patch worker failed", err)
                SplatLiveRefinerBridge.PatchOutcome(
                    ok = false, totalViews = stInfo.numViews, totalGaussians = 0, carvedGaussians = 0,
                    elapsedMs = 0.0, newRawC2ws16 = FloatArray(0), newRawKnorms4 = FloatArray(0),
                    newCount = 0, message = err.message ?: "Patch failed",
                )
            }

            var shouldCommit = false
            val finalSnap: QueueSnapshot
            synchronized(lock) {
                processing = false
                activeStage = ""
                if (outcome.ok && !closed && !cancelCurrent && job.plyFile == activePly) {
                    completedPatches++
                    activeStateInfo = stInfo.copy(numViews = outcome.totalViews)
                    lastMessage = String.format(
                        Locale.US,
                        "Refined +%dv -> %dK (%dv · %.1fs)",
                        outcome.newCount,
                        outcome.totalGaussians / 1000,
                        outcome.totalViews,
                        outcome.elapsedMs / 1000.0,
                    )
                    shouldCommit = true
                } else if (!cancelCurrent && !closed) {
                    lastMessage = "Refine err: ${outcome.message.take(36)}"
                }
                finalSnap = snapshotLocked()
            }

            if (shouldCommit) {
                SplatWorldLock.appendKeyframesSidecar(
                    plyFile = job.plyFile,
                    totalGaussians = outcome.totalGaussians,
                    newRawC2ws16 = outcome.newRawC2ws16,
                    newRawKnorms4 = outcome.newRawKnorms4,
                    count = outcome.newCount,
                )
                onPatchCommitted(
                    job.plyFile,
                    outcome.newRawC2ws16,
                    outcome.newRawKnorms4,
                    outcome.newCount,
                    outcome,
                )
            }
            onStateChanged(finalSnap)
        }
    }
}
