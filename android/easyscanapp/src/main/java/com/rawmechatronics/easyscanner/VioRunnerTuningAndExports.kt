package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs
import com.rawmechatronics.easyscanner.VioRunner.Companion.TAG
import com.rawmechatronics.easyscanner.VioRunner.Companion.freeGlobalVisualBaSnapshot
import com.rawmechatronics.easyscanner.VioRunner.Companion.solveGlobalVisualBaSnapshot

internal fun VioRunner.refreshDiagnostics(): Boolean {
    val rl = handleLock.readLock()
    rl.lock()
    val buf = DoubleArray(11)
    val ok = try {
        val h = vio
        h != 0L && NativeLib.hasSuperVins && NativeLib.nativeVioGetDiagnostics(h, buf)
    } catch (_: Throwable) {
        false
    } finally {
        rl.unlock()
    }
    if (ok) {
        zuptActiveCached = buf[0] > 0.5
        if (buf[1].isFinite()) liveTdSecCached = buf[1]
        if (buf[2].isFinite()) {
            val newEpoch = buf[2].toInt().coerceAtLeast(0)
            val prevEpoch = rebootEpochCached
            rebootEpochCached = newEpoch
            if (newEpoch > prevEpoch) {
                localMapBaLocked = false
                baLockedKfCount = 0
                baLockedPointCount = 0
                resetOdometer()
                Log.w(TAG, "VIO reboot epoch $prevEpoch -> $newEpoch; odometer reset")
            }
        }
        if (buf[3].isFinite() && buf[4].isFinite() && buf[5].isFinite()) {
            gravCam0Cached = doubleArrayOf(buf[3], buf[4], buf[5])
        }
        if (buf[6].isFinite()) stereoObsCached = buf[6].toInt().coerceAtLeast(0)
        if (buf[7].isFinite()) landmarkCountCached = buf[7].toInt().coerceAtLeast(0)
        if (buf[8].isFinite()) lastLgMatches = buf[8].toInt().coerceAtLeast(0)
        if (buf[9].isFinite()) lastLgMs = buf[9].coerceAtLeast(0.0)
    }
    return ok
}

/**
 * Returns a snapshot of converged SuperVINS 3D landmarks packed as `[x0, y0, z0, ...]`
 * in drift-corrected VIO world metres (up to [maxPts] points). Empty array if not initialized.
 */
fun VioRunner.getWorldLandmarks(maxPts: Int = 256): FloatArray {
    val cap = maxPts.coerceIn(0, 1024)
    if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
    val tmp = FloatArray(cap * 3)
    val rl = handleLock.readLock()
    rl.lock()
    val count = try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioGetLandmarksWorld(h, tmp, cap) else 0
    } catch (_: Throwable) {
        0
    } finally {
        rl.unlock()
    }
    if (count <= 0) return FloatArray(0)
    val floats = (count * 3).coerceAtMost(tmp.size)
    return if (floats == tmp.size) tmp else tmp.copyOf(floats)
}

/**
 * Returns converged SuperVINS 3D landmarks `[x0, y0, z0, ...]` AND their matching RaCo-propagated
 * symmetric 3x3 world covariances `[xx, xy, xz, yy, yz, zz, ...]` (m^2) for anisotropic desk fitting.
 */
fun VioRunner.getWorldLandmarksWithCov(maxPts: Int = 256): Pair<FloatArray, FloatArray> {
    val cap = maxPts.coerceIn(0, 1024)
    if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0) to FloatArray(0)
    val tmpXyz = FloatArray(cap * 3)
    val tmpCov = FloatArray(cap * 6)
    val rl = handleLock.readLock()
    rl.lock()
    val count = try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioGetLandmarksWorldWithCov(h, tmpXyz, tmpCov, cap) else 0
    } catch (_: Throwable) {
        0
    } finally {
        rl.unlock()
    }
    if (count <= 0) return FloatArray(0) to FloatArray(0)
    val nXyz = (count * 3).coerceAtMost(tmpXyz.size)
    val nCov = (count * 6).coerceAtMost(tmpCov.size)
    val xyzOut = if (nXyz == tmpXyz.size) tmpXyz else tmpXyz.copyOf(nXyz)
    val covOut = if (nCov == tmpCov.size) tmpCov else tmpCov.copyOf(nCov)
    return xyzOut to covOut
}

/**
 * Returns all active Ceres-solved + stereo-verified 3D landmarks `[x0, y0, z0, ...]` in
 * drift-corrected VIO world metres for live `VIO POINTS` preview visualization without
 * loosening [getWorldLandmarks]'s strict multi-view gate for `VioSurfaceLaserCalibrator`.
 */
fun VioRunner.getLiveLandmarks(maxPts: Int = 256): FloatArray {
    val cap = maxPts.coerceIn(0, 1024)
    if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
    val tmp = FloatArray(cap * 3)
    val rl = handleLock.readLock()
    rl.lock()
    val count = try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioGetLiveLandmarksWorld(h, tmp, cap) else 0
    } catch (_: Throwable) {
        0
    } finally {
        rl.unlock()
    }
    if (count <= 0) return FloatArray(0)
    val floats = (count * 3).coerceAtMost(tmp.size)
    return if (floats == tmp.size) tmp else tmp.copyOf(floats)
}

/**
 * Returns spatially deduplicated 3D world positions `[x0, y0, z0, ...]` (metres, drift-corrected)
 * of saved LighterGlue virtual-anchor points across captured keyframes (up to [maxPts]).
 */
fun VioRunner.getLoopAnchorPointsWorld(maxPts: Int = 384): FloatArray {
    val cap = maxPts.coerceIn(0, 8192)
    if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
    val tmp = FloatArray(cap * 3)
    val rl = handleLock.readLock()
    rl.lock()
    val count = try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioGetLoopAnchorPointsWorld(h, tmp, cap) else 0
    } catch (_: Throwable) {
        0
    } finally {
        rl.unlock()
    }
    if (count <= 0) return FloatArray(0)
    val floats = (count * 3).coerceAtMost(tmp.size)
    return if (floats == tmp.size) tmp else tmp.copyOf(floats)
}

/**
 * Export per-keyframe 4-DoF residual trajectory deltas `[ts, dyaw, dtx, dty, dtz, ...]` from
 * the solved universal pose graph so any scan mode (Laser-Only, Fusion, Splat) can upgrade
 * already-recorded `vio_pose16` rows retroactively.
 */
fun VioRunner.exportPoseGraphDeltas(): DoubleArray? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        if (NativeLib.nativeVioGetLoopStatus(h, loopStatusBuf)) {
            loopAnchorCount = loopStatusBuf[1].toInt()
            loopClosureCount = loopStatusBuf[2].toInt()
            loopLastInliers = loopStatusBuf[3].toInt()
            loopDriftMm = loopStatusBuf[4]
            loopDriftYawDeg = loopStatusBuf[5]
        }
        return NativeLib.nativeVioGetPoseGraphDeltas(h)
    } finally {
        rl.unlock()
    }
}

/**
 * Export per-keyframe full 6-DoF SE(3) residual deltas `[ts, qw, qx, qy, qz, dtx, dty, dtz, ...]`
 * from the live solved pose graph (instant < 0.2 ms) for retroactive live drift removal.
 */
fun VioRunner.exportPoseGraphDeltas6DoF(): DoubleArray? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        return runCatching { NativeLib.nativeVioGetPoseGraphDeltas6DoF(h) }.getOrNull()
    } finally {
        rl.unlock()
    }
}

/** Export JSON array of verified loop-closure events for permanent session diagnostics. */
fun VioRunner.exportLoopEventsJson(): String? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        return runCatching { NativeLib.nativeVioGetLoopEventsJson(h) }.getOrNull()
    } finally {
        rl.unlock()
    }
}

/** Export JSON object of candidate-rejection telemetry & per-KF near-3D anchor stats. */
fun VioRunner.exportLoopDiagJson(): String? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        return runCatching { NativeLib.nativeVioGetLoopDiagJson(h) }.getOrNull()
    } finally {
        rl.unlock()
    }
}

/** Export compact binary trace (`vio_loop_trace.bin`, ~500 KB) of keyframes + LightGlue pairs for offline replay. */
fun VioRunner.exportLoopTraceBytes(): ByteArray? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        return runCatching { NativeLib.nativeVioGetLoopTraceBytes(h) }.getOrNull()
    } finally {
        rl.unlock()
    }
}

/**
 * Atomically snapshots all captured RaCo-C + XFeat keyframes & PoseGraph4DoF starting poses
 * into a standalone native handle (< 2 ms) so VIO can tear down immediately while 6-DoF
 * Global RaCo-C + LighterGlue Bundle Adjustment runs asynchronously on the export thread.
 * Caller MUST pass the returned non-zero handle to [solveGlobalVisualBaSnapshot] (or
 * [freeGlobalVisualBaSnapshot]) to avoid leaking native memory.
 */
fun VioRunner.snapshotGlobalVisualBa(): Long {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return 0L
        return runCatching { NativeLib.nativeVioSnapshotGlobalBa(h) }.getOrDefault(0L)
    } finally {
        rl.unlock()
    }
}

/**
 * Runs fast on-phone 6-DoF Global Visual BA on the live pre-scan keyframes in C++ and pins
 * every solved keyframe (`is_fixed_anchor = true, is_prescan_anchor = true`) with refined
 * high-accuracy BA 3D anchor points so subsequent laser/fusion/splat sweeps re-localize
 * directly onto a globally drift-free scaffold.
 *
 * Strict zero-fallback: on failure/rejection, nothing is locked and the exact native reason
 * is returned in [VioRunner.PreScanBaLockResult.summary].
 */
fun VioRunner.lockPreScanMapWithGlobalBa(): VioRunner.PreScanBaLockResult {
    if (!NativeLib.hasSuperVins || released) {
        return VioRunner.PreScanBaLockResult(
            accepted = false,
            lockedKfs = 0,
            lockedPoints = 0,
            summary = "VIO not ready",
            jsonReport = null,
        )
    }
    val meta = arrayOfNulls<String>(2)
    val counts = IntArray(2)
    val rl = handleLock.readLock()
    rl.lock()
    val lockedKfs = try {
        val h = vio
        if (h == 0L) {
            return VioRunner.PreScanBaLockResult(
                accepted = false,
                lockedKfs = 0,
                lockedPoints = 0,
                summary = "VIO handle closed",
                jsonReport = null,
            )
        }
        NativeLib.nativeVioLockPreScanBa(h, meta, counts)
    } catch (t: Throwable) {
        Log.e(TAG, "lockPreScanMapWithGlobalBa native exception", t)
        return VioRunner.PreScanBaLockResult(
            accepted = false,
            lockedKfs = 0,
            lockedPoints = 0,
            summary = t.message ?: t.javaClass.simpleName,
            jsonReport = null,
        )
    } finally {
        rl.unlock()
    }
    val json = meta[0]?.takeIf { it.isNotBlank() }
    val summary = meta[1]?.takeIf { it.isNotBlank() }
    val pts = counts[1].coerceAtLeast(0)
    val ok = lockedKfs > 0
    if (ok) {
        baLockedKfCount = lockedKfs
        baLockedPointCount = pts
        localMapBaLocked = true
    }
    return VioRunner.PreScanBaLockResult(
        accepted = ok,
        lockedKfs = if (ok) lockedKfs else 0,
        lockedPoints = if (ok) pts else 0,
        summary = summary ?: if (ok) "Locked $lockedKfs KFs" else "Pre-Scan BA rejected",
        jsonReport = json,
    )
}

/** Snapshot metadata returned by [VioRunner.exportPreScanSnapshotForPc]. */
data class PreScanSnapshotExport(
    val kfCount: Int,
    val rebootEpoch: Long,
    val loopGen: Long,
)

/** Exports the current live pre-scan keyframes to `ba_snapshot.bin` for PC-CUDA Pre-Scan BA Lock. */
fun VioRunner.exportPreScanSnapshotForPc(outFile: File): PreScanSnapshotExport? {
    if (!NativeLib.hasSuperVins || released) return null
    val guard = LongArray(2)
    val rl = handleLock.readLock()
    rl.lock()
    val kfs = try {
        val h = vio
        if (h == 0L) return null
        outFile.parentFile?.mkdirs()
        NativeLib.nativeVioExportPreScanSnapshot(h, outFile.absolutePath, guard)
    } catch (t: Throwable) {
        Log.w(TAG, "exportPreScanSnapshotForPc failed", t)
        0
    } finally {
        rl.unlock()
    }
    if (kfs < 6 || !outFile.isFile) return null
    return PreScanSnapshotExport(kfCount = kfs, rebootEpoch = guard[0], loopGen = guard[1])
}

/** Applies a PC-CUDA-solved `ESPL0001` Pre-Scan BA Lock blob directly into live `VioLoopCloser`. */
fun VioRunner.applyExternalPreScanBaLock(
    lockBlob: ByteArray,
    export: PreScanSnapshotExport,
    pcSummary: String?,
    jsonReport: String?,
): VioRunner.PreScanBaLockResult {
    if (!NativeLib.hasSuperVins || released) {
        return VioRunner.PreScanBaLockResult(false, 0, 0, "VIO not ready", jsonReport)
    }
    val counts = IntArray(2)
    val rl = handleLock.readLock()
    rl.lock()
    val lockedKfs = try {
        val h = vio
        if (h == 0L) return VioRunner.PreScanBaLockResult(false, 0, 0, "VIO handle closed", jsonReport)
        NativeLib.nativeVioApplyExternalPreScanBaLock(
            h, lockBlob, export.rebootEpoch, export.loopGen, pcSummary, counts,
        )
    } catch (t: Throwable) {
        Log.e(TAG, "applyExternalPreScanBaLock native exception", t)
        return VioRunner.PreScanBaLockResult(false, 0, 0, t.message ?: t.javaClass.simpleName, jsonReport)
    } finally {
        rl.unlock()
    }
    val pts = counts[1].coerceAtLeast(0)
    val ok = lockedKfs > 0
    if (ok) {
        baLockedKfCount = lockedKfs
        baLockedPointCount = pts
        localMapBaLocked = true
    }
    val reason = when {
        ok -> pcSummary ?: "PC-CUDA Locked $lockedKfs KFs"
        lockedKfs == -3 -> "VIO restarted during PC solve"
        lockedKfs == -4 -> "loop map was cleared during PC solve"
        lockedKfs == -2 -> "corrupt PC lock payload"
        else -> "PC Pre-Scan BA apply rejected ($lockedKfs)"
    }
    return VioRunner.PreScanBaLockResult(
        accepted = ok,
        lockedKfs = if (ok) lockedKfs else 0,
        lockedPoints = if (ok) pts else 0,
        summary = reason,
        jsonReport = jsonReport,
    )
}

/** Push calibrated (or temporarily disabled) ZUPT thresholds live into SuperVINS & 60 Hz propagation. */
fun VioRunner.applyZuptConfig(cfg: ZuptCalibration.Config) {
    val eff = cfg.resolved(imuNoiseFloor)
    zuptEnabledCached = eff.enabled
    if (!eff.enabled) zuptActiveCached = false
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return
        NativeLib.nativeVioSetZuptConfig(
            h,
            eff.enabled,
            eff.autoAdjust,
            eff.maxMeanGyroRadps,
            eff.maxPeakGyroRadps,
            eff.maxAccStdMps2,
            eff.maxGravErrMps2,
            eff.maxFlowCohRatePxps,
            eff.maxFlowMedRatePxps,
            eff.maxFlowP75RatePxps,
            eff.sigmaVelMps,
            eff.sigmaPosM,
        )
    } finally {
        rl.unlock()
    }
}

private val motionMetricsBuf = DoubleArray(17)

/** Read live newest-interval IMU + depth-normalized coherent flow + soft-ZUPT & auto-adapter limits. */
fun VioRunner.getMotionMetrics(): ZuptCalibration.MotionSample? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        if (!NativeLib.nativeVioGetMotionMetrics(h, motionMetricsBuf)) return null
        val zuptW = motionMetricsBuf[7].coerceIn(0.0, 1.0)
        val ancDisp = motionMetricsBuf[10]
        return ZuptCalibration.MotionSample(
            meanGyroRadps = motionMetricsBuf[0],
            peakGyroRadps = motionMetricsBuf[1],
            accStdMps2 = motionMetricsBuf[2],
            flowCohRatePxps = motionMetricsBuf[3],
            flowMedRatePxps = motionMetricsBuf[4],
            flowP75RatePxps = motionMetricsBuf[5],
            flowCount = motionMetricsBuf[6].toInt(),
            zuptActive = zuptW >= 0.04,
            zuptWeight = zuptW,
            sceneDepthM = motionMetricsBuf[8],
            visSpeedMps = motionMetricsBuf[9],
            anchorDispPx = if (ancDisp >= 0.0) ancDisp else 0.0,
            anchorActive = ancDisp >= 0.0,
            anchorBroken = motionMetricsBuf[11] > 0.5,
            liveMaxMeanGyroRadps = motionMetricsBuf[12],
            liveMaxAccStdMps2 = motionMetricsBuf[13],
            liveMaxFlowCohRatePxps = motionMetricsBuf[14],
            liveMaxFlowMedRatePxps = motionMetricsBuf[15],
            liveMaxFlowP75RatePxps = motionMetricsBuf[16],
        )
    } finally {
        rl.unlock()
    }
}

/** Begin buffering live `(IMU + tracked featureFrame)` packets in C++ for ChArUco ZUPT auto-tuning. */
fun VioRunner.startZuptAutoTuneRecord() {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioZuptTuneStartRecord(h)
    } finally {
        rl.unlock()
    }
}

/** Stop buffering ZUPT auto-tune packets; returns `(imuCount, frameCount)`. */
fun VioRunner.stopZuptAutoTuneRecord(): Pair<Int, Int> {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return 0 to 0
        val c = NativeLib.nativeVioZuptTuneStopRecord(h)
        return if (c.size >= 2) c[0] to c[1] else 0 to 0
    } finally {
        rl.unlock()
    }
}

/** Cancel any active ZUPT auto-tune recording or headless Ceres replay solve. */
fun VioRunner.cancelZuptAutoTune() {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h != 0L) NativeLib.nativeVioZuptTuneCancel(h)
    } finally {
        rl.unlock()
    }
}

/** Poll `(trialsDone, trialsTotal)` while headless ZUPT auto-tune replay is running. */
fun VioRunner.zuptAutoTuneProgress(): Pair<Int, Int> {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return 0 to 0
        val p = NativeLib.nativeVioZuptTuneGetProgress(h)
        return if (p.size >= 2) p[0] to p[1] else 0 to 0
    } finally {
        rl.unlock()
    }
}

/**
 * Run headless SuperVINS replay sweep on the calling background thread against recorded
 * ChArUco Wide-camera ground-truth centers `[gtTs]` (sec) and `[gtXyz]` (metres, 3*N).
 */
fun VioRunner.runZuptAutoTune(
    gtTs: DoubleArray,
    gtXyz: DoubleArray,
    currentCfg: ZuptCalibration.Config,
): ZuptCalibration.AutoTuneResult? {
    val eff = currentCfg.resolved(imuNoiseFloor)
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        val out = DoubleArray(24)
        val ok = NativeLib.nativeVioZuptTuneRun(
            h,
            gtTs,
            gtXyz,
            eff.enabled,
            eff.autoAdjust,
            eff.maxFlowCohRatePxps,
            eff.maxFlowMedRatePxps,
            eff.maxFlowP75RatePxps,
            eff.maxMeanGyroRadps,
            eff.maxPeakGyroRadps,
            eff.maxAccStdMps2,
            eff.sigmaVelMps,
            eff.sigmaPosM,
            out,
        )
        return if (ok) ZuptCalibration.AutoTuneResult.fromNative(out) else null
    } finally {
        rl.unlock()
    }
}

/**
 * Run headless SuperVINS replay sweep on the calling background thread against a recorded
 * ~30 cm ChArUco ground-truth travel `[gtTs]` / `[gtXyz]` to find the optimal ACC_N scale.
 */
fun VioRunner.runImuTrustAutoTune(
    gtTs: DoubleArray,
    gtXyz: DoubleArray,
    curAccScale: Float,
    curGyrScale: Float,
): ImuTrustCalibration.TuneResult? {
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        if (h == 0L) return null
        val out = DoubleArray(22)
        val ok = NativeLib.nativeVioImuTrustTuneRun(
            h,
            gtTs,
            gtXyz,
            curAccScale.toDouble(),
            curGyrScale.toDouble(),
            out,
        )
        return if (ok) ImuTrustCalibration.TuneResult.fromNative(out) else null
    } finally {
        rl.unlock()
    }
}
