package com.rawmechatronics.easyscanner

import android.media.ImageReader

import java.io.File
import java.nio.ByteBuffer
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.util.Log

/**
 * The processing thread. Owns the native engine handle; camera frames,
 * configuration and commands all run here, in order, so the engine needs no
 * locks. Results go to the UI through a [TripleBuffer]: the camera never
 * waits for drawing and drawing never waits for the camera.
 */
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.TAG
import com.rawmechatronics.easyscanner.FrameProcessor.WideYFrame
import com.rawmechatronics.easyscanner.FrameProcessor.WideYSlice

/** Loads a previously stereo-locked rigid laser plane from disk if present. */
fun FrameProcessor.loadSavedAutoLaserPlane(): AutoLaserPlane.PlaneModel? {
    val loadedDiode = diodeOffsetEstimator.loadFromFile(diodeOffsetFile)
    if (loadedDiode.isFinite()) {
        Log.i(TAG, "Loaded saved DiodeOffset: L_long=%+.1fmm".format(java.util.Locale.US, loadedDiode))
    }
    val loaded = autoLaserPlane.loadFromFile(autoLaserPlaneFile)
    if (loaded != null) {
        hasUnsavedAutoPlane = false
        lastSavedAutoPlaneRef = loaded
        lastLoggedAutoPlaneBaselineMm = loaded.baselineMm
        if (loaded.source != AutoLaserPlane.SOURCE_STEREO) {
            priorGoodAutoPlane = loaded
        }
        Log.i(
            TAG,
            "Loaded saved AutoLaserPlane: baseline=%.1fmm mad=%.2fmm n=(%.3f,%.3f,%.3f)".format(
                java.util.Locale.US,
                loaded.baselineMm, loaded.residualMadMm, loaded.nx, loaded.ny, loaded.nz,
            ),
        )
    }
    return loaded
}

/** Clears the locked rigid laser plane in memory (and on disk when [preservePriorGood] is false) so VIO-orbit re-fits fresh. */
fun FrameProcessor.clearAutoLaserPlane(preservePriorGood: Boolean = true) {
    synchronized(autoPlaneStateLock) {
        onlinePlaneResetSeq.incrementAndGet()
        val curLocked = autoLaserPlane.lockedPlane
        if (preservePriorGood) {
            if (pendingBaselineJumpWarning == null && !hasUnsavedAutoPlane) {
                val curSaved = curLocked?.takeIf {
                    it.source != AutoLaserPlane.SOURCE_STEREO
                }
                if (curSaved != null) {
                    priorGoodAutoPlane = curSaved
                }
            }
        } else {
            priorGoodAutoPlane = null
        }
        refitAfStereoPlane.reset()
        if (preservePriorGood && curLocked != null) {
            // Keep a private AF-only depth plane across Refit Plane (even if the prior plane was
            // SOURCE_STEREO) so Live Laser AF never loses 3D LASER_CAM points when refit starts.
            refitAfStereoPlane.seedPlane(curLocked)
        }
        hasUnsavedAutoPlane = false
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        autoLaserPlane.reset()
        diodeOffsetEstimator.reset()
        guidedPlaneCalibrator.reset()
        cachedGuidedLoopAnc = FloatArray(0)
        lastGuidedAncFetchNs = 0L
        vioSurfaceCalibrator.reset()
        vioOrbitCalibrator.reset()
        vioSurfaceFeedCounter = 0
        lastVioSurfacePlaneRef = null
        lastVioOrbitPlaneRef = null
        stereoLaserCheckCounter = 0
        lastSavedAutoPlaneRef = null
        lastLoggedAutoPlaneBaselineMm = Double.NaN
    }
    handler.post {
        if (handle != 0L && autoLaserPlane.lockedPlane == null) {
            runCatching { NativeLib.nativeSetLaserPlane(handle, 0.0, 0.0, 0.0, 0.0, false) }
        }
    }
    if (!preservePriorGood) {
        runCatching { autoLaserPlaneFile.delete() }
        runCatching { diodeOffsetFile.delete() }
    }
}

/**
 * Explicitly saves and locks the currently calibrated board-free laser plane to
 * `auto_laser_plane.json`, clears any baseline-jump warning, and resets interactive refit
 * buffers so subsequent camera motion cannot overwrite it. Returns the saved plane or `null`.
 */
fun FrameProcessor.saveAndLockAutoLaserPlane(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
    onlinePlaneResetSeq.incrementAndGet()
    val candidate = guidedPlaneCalibrator.lastSolvedResult?.plane
        ?: autoLaserPlane.lockedPlane
        ?: vioOrbitCalibrator.lockedPlane
        ?: vioSurfaceCalibrator.lockedPlane
        ?: pendingBaselineJumpPlane
        ?: return null
    pendingBaselineJumpWarning = null
    pendingBaselineJumpPlane = null
    autoLaserPlane.seedPlane(candidate)
    val saved = autoLaserPlane.lockedPlane ?: candidate
    val ok = autoLaserPlane.saveToFile(autoLaserPlaneFile)
    if (!ok) {
        Log.e(TAG, "Failed to save auto_laser_plane.json (B=%.2fmm)".format(java.util.Locale.US, saved.baselineMm))
        return null
    }
    if (saved.source != AutoLaserPlane.SOURCE_STEREO) {
        priorGoodAutoPlane = saved
    }
    hasUnsavedAutoPlane = false
    refitAfStereoPlane.reset()
    guidedPlaneCalibrator.reset()
    vioSurfaceCalibrator.reset()
    vioOrbitCalibrator.reset()
    vioSurfaceFeedCounter = 0
    lastVioSurfacePlaneRef = saved
    lastVioOrbitPlaneRef = saved
    lastSavedAutoPlaneRef = saved
    lastLoggedAutoPlaneBaselineMm = saved.baselineMm
    lastAutoPlaneSaveNs = System.nanoTime()
    Log.i(
        TAG,
        "Saved & locked AutoLaserPlane [%s · %s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm".format(
            java.util.Locale.US,
            saved.qualityGrade().label, saved.source,
            saved.baselineMm, saved.yawDeg, saved.rollDeg, saved.residualMadMm,
        ),
    )
    saved
}

/** Cancels an active Refit Plane session, restoring [priorGoodAutoPlane] (or disk file) cleanly. */
fun FrameProcessor.cancelAutoLaserPlaneRefit(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
    onlinePlaneResetSeq.incrementAndGet()
    pendingBaselineJumpWarning = null
    pendingBaselineJumpPlane = null
    hasUnsavedAutoPlane = false
    refitAfStereoPlane.reset()
    guidedPlaneCalibrator.reset()
    vioSurfaceCalibrator.reset()
    vioOrbitCalibrator.reset()
    vioSurfaceFeedCounter = 0
    val restored = restorePriorGoodAutoPlane() ?: loadSavedAutoLaserPlane()
    if (restored == null) {
        autoLaserPlane.reset()
        lastVioSurfacePlaneRef = null
        lastVioOrbitPlaneRef = null
        lastSavedAutoPlaneRef = null
        handler.post {
            if (handle != 0L && autoLaserPlane.lockedPlane == null) {
                runCatching { NativeLib.nativeSetLaserPlane(handle, 0.0, 0.0, 0.0, 0.0, false) }
            }
        }
    }
    restored
}

/** Clears an unconfirmed baseline-jump dialog dismissal (Back / outside tap) without deadlocking future solves. */
fun FrameProcessor.dismissPendingBaselineJumpWarning() = synchronized(autoPlaneStateLock) {
    if (pendingBaselineJumpWarning != null) {
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        val prior = priorGoodAutoPlane
        if (prior != null && !showPlaneRefitMarks) {
            autoLaserPlane.seedPlane(prior)
            lastVioOrbitPlaneRef = prior
        }
    }
}

/** Confirms a >8% baseline-jumped board-free plane (e.g. after moving the laser on a new rig) and persists it. */
fun FrameProcessor.confirmBaselineJumpPlane() = synchronized(autoPlaneStateLock) {
    onlinePlaneResetSeq.incrementAndGet()
    val candidate = pendingBaselineJumpPlane ?: autoLaserPlane.lockedPlane
    pendingBaselineJumpWarning = null
    pendingBaselineJumpPlane = null
    if (candidate != null) {
        if (candidate.source != AutoLaserPlane.SOURCE_STEREO &&
            candidate.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD
        ) {
            priorGoodAutoPlane = candidate
        }
        autoLaserPlane.seedPlane(candidate)
        hasUnsavedAutoPlane = false
        lastSavedAutoPlaneRef = candidate
        lastLoggedAutoPlaneBaselineMm = candidate.baselineMm
        lastAutoPlaneSaveNs = System.nanoTime()
        runCatching {
            autoPlaneSaveExecutor.execute {
                autoLaserPlane.saveToFile(autoLaserPlaneFile)
            }
        }
    }
}

/** Restores the backed-up prior GOOD auto-plane after a scale-drifted Refit Plane attempt. */
fun FrameProcessor.restorePriorGoodAutoPlane(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
    val prior = priorGoodAutoPlane ?: return null
    onlinePlaneResetSeq.incrementAndGet()
    pendingBaselineJumpWarning = null
    pendingBaselineJumpPlane = null
    hasUnsavedAutoPlane = false
    guidedPlaneCalibrator.reset()
    vioSurfaceCalibrator.reset()
    vioOrbitCalibrator.reset()
    vioSurfaceFeedCounter = 0
    lastVioSurfacePlaneRef = prior
    lastVioOrbitPlaneRef = prior
    autoLaserPlane.seedPlane(prior)
    lastSavedAutoPlaneRef = prior
    lastLoggedAutoPlaneBaselineMm = prior.baselineMm
    lastAutoPlaneSaveNs = System.nanoTime()
    runCatching {
        autoPlaneSaveExecutor.execute {
            autoLaserPlane.saveToFile(autoLaserPlaneFile)
        }
    }
    prior
}

/** Manually triggers an immediate 6-DoF Global Visual BA + 3-DoF laser plane solve on buffered orbit frames. */
fun FrameProcessor.triggerVioOrbitGlobalBaSolve(): Boolean {
    val vr = vio ?: return false
    if (!vr.initialized || recordingActive || usingCalibratedPlane) return false
    val orbitSeed = autoLaserPlane.lockedPlane
        ?: priorGoodAutoPlane
        ?: vioSurfaceCalibrator.lockedPlane
    val dispatchResetSeq = onlinePlaneResetSeq.get()
    val dispatchRefitMarks = showPlaneRefitMarks
    return vioOrbitCalibrator.triggerGlobalBaSolveAsync(
        seedPlane = orbitSeed,
        poseGraphDeltas6DoFProvider = { vr.exportPoseGraphDeltas6DoF() },
        fastGlobalBaProvider = {
            val sh = vr.snapshotGlobalVisualBa()
            val res = if (sh != 0L) VioRunner.solveFastLiveGlobalBaSnapshot(sh) else null
            val d = res?.deltas6DoF
            if (d != null) VioOrbitLaserCalibrator.FastBaBundle(d, res.optPointsWorldM) else null
        },
        onSolved = { orbitPlane ->
            handler.post { applyVioOrbitPlaneLocked(orbitPlane, dispatchResetSeq, dispatchRefitMarks) }
        },
    )
}

/**
 * Runs the unified **On-Phone Fast 6-DoF Global Visual BA** + flat-desk 3-DoF laser-plane solve
 * on the frames buffered in [guidedPlaneCalibrator].
 *
 * Also saves the exact same `ba_snapshot.bin` + `calib_frames.json` bundle to [guidedPlaneCalibDir]
 * so the user can tap **Upgrade on PC (CUDA)** inside the Review Dialog without re-sweeping.
 * Strictly fails loudly on any error (zero silent fallback to drifted live VIO).
 */
fun FrameProcessor.solveGuidedLaserPlaneOnPhone(
    onComplete: (Result<GuidedLaserPlaneCalibrator.SolveResult>) -> Unit,
): Boolean {
    val vr = vio
    if (vr == null || !vr.initialized) {
        onComplete(Result.failure(IllegalStateException("VIO is not initialized yet — move gently across the desk first")))
        return false
    }
    if (guidedPlaneCalibrator.bufferedFrameCount() < GuidedLaserPlaneCalibrator.MIN_FRAMES_EARLY_SOLVE) {
        onComplete(
            Result.failure(
                IllegalStateException(
                    "Need at least ${GuidedLaserPlaneCalibrator.MIN_FRAMES_EARLY_SOLVE} clean frames across multiple distances first",
                ),
            ),
        )
        return false
    }
    if (!guidedPlaneSolveInFlight.compareAndSet(false, true)) return false
    val dispatchResetSeq = onlinePlaneResetSeq.get()
    guidedPlaneCalibrator.setSolving(onPc = false)
    // Pause live VIO feeding right after snapshotting so Vulkan VkComputeHub::mtx & CPU cores
    // belong 100% to the 6-DoF BA solve (zero pyramid lock timeouts, zero 500 ms loop contention).
    ScanFlightLog.act("GUIDED_CALIB", "Starting On-Phone 6-DoF Global BA plane solve (${guidedPlaneCalibrator.bufferedFrameCount()} frames)")

    guidedPlaneSolveExecutor.execute {
        val t0 = System.nanoTime()
        var pausedVio = false
        val outcome: Result<GuidedLaserPlaneCalibrator.SolveResult> = try {
            val baseTdShiftSec = if (vr.stereoVioCamera != null) -vr.stereoUwMinusWideTdSec else 0.0
            val expMidShiftSec = if (vr.stereoVioCamera != null) {
                CameraController.computeDualExposureMidShiftSec(activeWideExposureNs(), activeUwExposureNs())
            } else 0.0
            val framesJson = guidedPlaneCalibrator.exportCalibFramesJson(
                wideToVioTdShiftSec = baseTdShiftSec + expMidShiftSec,
            )
            val snapForPhone = vr.snapshotGlobalVisualBa()
            if (snapForPhone == 0L) {
                Result.failure(IllegalStateException("Not enough VIO keyframes yet — move smoothly across the desk"))
            } else {
                // Capture PC upgrade snapshot BEFORE pausing VIO, then immediately pause live VIO.
                val snapForPc = runCatching { vr.snapshotGlobalVisualBa() }.getOrDefault(0L)
                vr.pauseTracking()
                pausedVio = true
                // Save identical bundle on disk (including 480 Hz imu.csv + vio_loop_trace.bin for
                // Phase 5A True VI-BA) so Upgrade on PC (CUDA) reuses the exact same sweep.
                if (snapForPc != 0L) {
                    runCatching {
                        guidedPlaneCalibDir.mkdirs()
                        File(guidedPlaneCalibDir, "calib_frames.json").writeText(framesJson)
                        VioRunner.saveGlobalBaSnapshotAndFree(snapForPc, File(guidedPlaneCalibDir, "ba_snapshot.bin"))
                        val imuFile = File(guidedPlaneCalibDir, "imu.csv")
                        imuFile.delete()
                        vr.exportRecentImuCsv(imuFile)
                        val traceFile = File(guidedPlaneCalibDir, VioLoopTrajectoryPolisher.TRACE_FILE)
                        traceFile.delete()
                        vr.exportLoopTraceBytes()?.let { if (it.size >= 340) traceFile.writeBytes(it) }
                    }
                }
                val baRes = VioRunner.solveFastLiveGlobalBaSnapshot(snapForPhone)
                if (baRes == null || !baRes.accepted || baRes.deltas6DoF == null || baRes.optPointsWorldM == null) {
                    Result.failure(
                        IllegalStateException(
                            "On-Phone 6-DoF Global BA failed (${baRes?.summary ?: "no converged keyframes"})",
                        ),
                    )
                } else {
                    val rmsFinalPx = baRes.jsonReport?.let { j ->
                        Regex(""""rms_final_px"\s*:\s*(-?\d+(?:\.\d+)?)""").find(j)?.groupValues?.get(1)?.toDoubleOrNull()
                    } ?: Double.NaN
                    val elapsedSec = (System.nanoTime() - t0) * 1e-9
                    guidedPlaneCalibrator.solveWithGlobalBa(
                        deltas6DoF = baRes.deltas6DoF,
                        baPointsWorldM = baRes.optPointsWorldM,
                        baPointsCov6M2 = baRes.optPointsCov6M2,
                        solverLabel = "On-Phone 6-DoF BA",
                        solvedOnPc = false,
                        baRmsPx = rmsFinalPx,
                        elapsedSec = elapsedSec,
                    )
                }
            }
        } catch (t: Throwable) {
            Result.failure(t)
        } finally {
            guidedPlaneSolveInFlight.set(false)
        }

        handler.post {
            if (onlinePlaneResetSeq.get() != dispatchResetSeq) {
                guidedPlaneCalibrator.clearSolving()
                return@post
            }
            outcome.onSuccess { res ->
                synchronized(autoPlaneStateLock) {
                    guidedPlaneCalibrator.applySolvedResult(res)
                    autoLaserPlane.seedPlane(res.plane)
                    hasUnsavedAutoPlane = true
                    pendingBaselineJumpWarning = null
                    pendingBaselineJumpPlane = null
                }
                ScanFlightLog.ok("GUIDED_CALIB", "On-Phone BA solved in %.1fs: %s".format(java.util.Locale.US, res.elapsedSec, res.summary))
            }.onFailure { err ->
                if (pausedVio && showPlaneRefitMarks) {
                    runCatching { vr.startTrackingSilent() }
                }
                val msg = err.message ?: "On-Phone BA solve failed"
                guidedPlaneCalibrator.clearSolving(msg)
                ScanFlightLog.fail("GUIDED_CALIB", "On-Phone BA solve failed: $msg")
            }
            onComplete(outcome)
        }
    }
    return true
}

/**
 * Runs the unified **TOMPPIX PC CUDA 6-DoF Global BA** (`896×672 RaCo+ALIKED+LightGlue+`) +
 * flat-desk 3-DoF laser-plane solve via `POST /calibrate_plane`.
 *
 * When [reuseSavedBundle] is true and a previously exported `ba_snapshot.bin` + `calib_frames.json`
 * exists in [guidedPlaneCalibDir], upgrades that exact same sweep on PC without needing live VIO.
 * Strictly fails loudly on any network/PC error — ZERO silent fallback to the phone!
 */
fun FrameProcessor.solveGuidedLaserPlaneOnPc(
    rawPcBaseUrl: String,
    wolRelayUrl: String = "",
    wolMac: String = "",
    reuseSavedBundle: Boolean = false,
    onComplete: (Result<GuidedLaserPlaneCalibrator.SolveResult>) -> Unit,
): Boolean {
    val snapFile = File(guidedPlaneCalibDir, "ba_snapshot.bin")
    val framesFile = File(guidedPlaneCalibDir, "calib_frames.json")
    val canReuse = reuseSavedBundle && snapFile.isFile && snapFile.length() > 64L &&
        framesFile.isFile && framesFile.length() > 32L
    val vr = vio
    if (!canReuse) {
        if (vr == null || !vr.initialized) {
            onComplete(Result.failure(IllegalStateException("VIO is not initialized yet — move gently across the desk first")))
            return false
        }
        if (guidedPlaneCalibrator.bufferedFrameCount() < GuidedLaserPlaneCalibrator.MIN_FRAMES_EARLY_SOLVE) {
            onComplete(
                Result.failure(
                    IllegalStateException(
                        "Need at least ${GuidedLaserPlaneCalibrator.MIN_FRAMES_EARLY_SOLVE} clean frames across multiple distances first",
                    ),
                ),
            )
            return false
        }
    }
    if (!guidedPlaneSolveInFlight.compareAndSet(false, true)) return false
    val dispatchResetSeq = onlinePlaneResetSeq.get()
    guidedPlaneCalibrator.setSolving(onPc = true)
    ScanFlightLog.act("GUIDED_CALIB", "Starting PC CUDA 6-DoF Global BA plane solve (reuse=$canReuse, url=$rawPcBaseUrl)")

    guidedPlaneSolveExecutor.execute {
        var pausedVio = false
        val outcome: Result<GuidedLaserPlaneCalibrator.SolveResult> = try {
            if (!canReuse) {
                val snapH = vr!!.snapshotGlobalVisualBa()
                if (snapH == 0L) {
                    throw IllegalStateException("Not enough VIO keyframes yet — move smoothly across the desk")
                }
                vr.pauseTracking()
                pausedVio = true
                guidedPlaneCalibDir.mkdirs()
                val baseTdShiftSec = if (vr.stereoVioCamera != null) -vr.stereoUwMinusWideTdSec else 0.0
                val expMidShiftSec = if (vr.stereoVioCamera != null) {
                    CameraController.computeDualExposureMidShiftSec(activeWideExposureNs(), activeUwExposureNs())
                } else 0.0
                framesFile.writeText(
                    guidedPlaneCalibrator.exportCalibFramesJson(
                        wideToVioTdShiftSec = baseTdShiftSec + expMidShiftSec,
                    ),
                )
                val saved = VioRunner.saveGlobalBaSnapshotAndFree(snapH, snapFile)
                if (!saved || !snapFile.isFile) {
                    throw IllegalStateException("Failed to export BA snapshot for PC CUDA solve")
                }
                // Export 480 Hz IMU ring + VLTR extrinsics so PC CUDA Calib-BA runs Phase 5A True VI-BA.
                runCatching {
                    val imuFile = File(guidedPlaneCalibDir, "imu.csv")
                    imuFile.delete()
                    val nImu = vr.exportRecentImuCsv(imuFile)
                    val traceFile = File(guidedPlaneCalibDir, VioLoopTrajectoryPolisher.TRACE_FILE)
                    traceFile.delete()
                    val traceBytes = vr.exportLoopTraceBytes()
                    if (traceBytes != null && traceBytes.size >= 340) {
                        traceFile.writeBytes(traceBytes)
                    }
                    ScanFlightLog.act("GUIDED_CALIB", "Bundled calib VI-BA priors: imu=$nImu samples, trace=${traceBytes?.size ?: 0} B")
                }
            } else if (vr != null && vr.tracking) {
                vr.pauseTracking()
                pausedVio = true
            }
            val pcRes = PcOffloadClient.solveLaserPlaneOnPc(
                calibDir = guidedPlaneCalibDir,
                rawBaseUrl = rawPcBaseUrl,
                wolUrl = wolRelayUrl,
                wolMac = wolMac,
            )
            Result.success(pcRes)
        } catch (t: Throwable) {
            Result.failure(t)
        } finally {
            guidedPlaneSolveInFlight.set(false)
        }

        handler.post {
            if (onlinePlaneResetSeq.get() != dispatchResetSeq) {
                guidedPlaneCalibrator.clearSolving()
                return@post
            }
            outcome.onSuccess { res ->
                synchronized(autoPlaneStateLock) {
                    guidedPlaneCalibrator.applySolvedResult(res)
                    autoLaserPlane.seedPlane(res.plane)
                    hasUnsavedAutoPlane = true
                    pendingBaselineJumpWarning = null
                    pendingBaselineJumpPlane = null
                }
                ScanFlightLog.ok("GUIDED_CALIB", "PC CUDA BA solved in %.1fs: %s".format(java.util.Locale.US, res.elapsedSec, res.summary))
            }.onFailure { err ->
                if (pausedVio && showPlaneRefitMarks && guidedPlaneCalibrator.lastSolvedResult == null) {
                    runCatching { vr?.startTrackingSilent() }
                }
                val msg = err.message ?: "PC CUDA solve failed"
                guidedPlaneCalibrator.clearSolving(msg)
                ScanFlightLog.fail("GUIDED_CALIB", "PC CUDA BA solve failed: $msg")
            }
            onComplete(outcome)
        }
    }
    return true
}

/**
 * Auto-syncs a verified 1.000x-scale Post-BA [VioLaserPlaneRefiner] solution back onto the
 * live [autoLaserPlane] and `auto_laser_plane.json` so subsequent scans start from the exact
 * physical laser sheet.
 */
fun FrameProcessor.applyPostBaRefinedAutoPlane(refined: AutoLaserPlane.PlaneModel) {
    handler.post {
        if (recordingActive || usingCalibratedPlane || showPlaneRefitMarks) return@post
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        hasUnsavedAutoPlane = false
        autoLaserPlane.seedPlane(refined)
        lastVioOrbitPlaneRef = refined
        lastSavedAutoPlaneRef = refined
        lastLoggedAutoPlaneBaselineMm = refined.baselineMm
        lastAutoPlaneSaveNs = System.nanoTime()
        if (refined.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
            priorGoodAutoPlane = refined
        }
        onlinePlaneResetSeq.incrementAndGet()
        runCatching {
            autoPlaneSaveExecutor.execute {
                autoLaserPlane.saveToFile(autoLaserPlaneFile)
            }
        }
        Log.i(
            TAG,
            "Auto-synced Post-BA refined laser plane [%s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm".format(
                java.util.Locale.US,
                refined.qualityGrade().label,
                refined.baselineMm, refined.yawDeg, refined.rollDeg, refined.residualMadMm,
            ),
        )
    }
}

internal fun FrameProcessor.applyVioOrbitPlaneLocked(
    orbitPlane: AutoLaserPlane.PlaneModel,
    expectedResetSeq: Int,
    wasRefitSession: Boolean,
) {
    var warningToFire: Triple<AutoLaserPlane.BaselineJumpWarning, AutoLaserPlane.PlaneModel, AutoLaserPlane.PlaneModel>? = null
    synchronized(autoPlaneStateLock) {
        if (onlinePlaneResetSeq.get() != expectedResetSeq) return
        if (wasRefitSession && !showPlaneRefitMarks) return
        if (recordingActive || usingCalibratedPlane || (!showPlaneRefitMarks && pendingBaselineJumpWarning != null)) return
        if (orbitPlane === lastVioOrbitPlaneRef) return
        val curLocked = autoLaserPlane.lockedPlane
        if (curLocked != null && curLocked.source == AutoLaserPlane.SOURCE_VIO_ORBIT &&
            curLocked.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD &&
            orbitPlane.qualityGrade() != AutoLaserPlane.QualityGrade.GOOD
        ) {
            return
        }
        if (showPlaneRefitMarks) {
            // Interactive Refit Plane session: keep the solved candidate live in memory and wait
            // for the user's explicit "Save Plane" tap (never clobber disk or pop up a jump modal
            // against a previous mount seating when the user intentionally chose Refit Plane).
            lastVioOrbitPlaneRef = orbitPlane
            autoLaserPlane.seedPlane(orbitPlane)
            hasUnsavedAutoPlane = true
            pendingBaselineJumpWarning = null
            pendingBaselineJumpPlane = null
        } else {
            // Trust the newly solved baseline unconditionally (mounts without a Z lock naturally
            // change baseline whenever re-mounted; never hold back or gate on prior baseline).
            lastVioOrbitPlaneRef = orbitPlane
            autoLaserPlane.seedPlane(orbitPlane)
            pendingBaselineJumpWarning = null
            pendingBaselineJumpPlane = null
            if (orbitPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                priorGoodAutoPlane = orbitPlane
            }
            if (orbitPlane.residualMadMm <= 3.8) {
                hasUnsavedAutoPlane = false
                lastSavedAutoPlaneRef = orbitPlane
                lastAutoPlaneSaveNs = System.nanoTime()
                runCatching {
                    autoPlaneSaveExecutor.execute {
                        autoLaserPlane.saveToFile(autoLaserPlaneFile)
                    }
                }
            }
        }
    }
    warningToFire?.let { (jump, prior, cand) -> baselineJumpListener?.invoke(jump, prior, cand) }
    Log.i(
        TAG,
        "VioOrbitLaserCalibrator locked [%s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm az=%.0fdeg bins=%d f=%d n=(%.4f,%.4f,%.4f)".format(
            java.util.Locale.US,
            orbitPlane.qualityGrade().label,
            orbitPlane.baselineMm, orbitPlane.yawDeg, orbitPlane.rollDeg,
            orbitPlane.residualMadMm,
            if (orbitPlane.azimuthSpanDeg.isFinite()) orbitPlane.azimuthSpanDeg else -1.0,
            orbitPlane.activeBins, orbitPlane.framesAccepted,
            orbitPlane.nx, orbitPlane.ny, orbitPlane.nz,
        ),
    )
}
