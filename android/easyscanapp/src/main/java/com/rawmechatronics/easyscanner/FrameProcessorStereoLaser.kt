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
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ActivePlaneSource
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.PlaneSelectionDecision
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.clampAfDioptersToModel
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.selectRefitAfFallbackPlane
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.shouldRunRefitAfStereoSeed
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_INTERVAL_NS
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MAX_PTS_PER_KF
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MIN_KFS
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MIN_PTS_PER_KF
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MIN_ROT_DEG
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MIN_TRANS_M
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_MIN_YAW_SPAN_DEG
import com.rawmechatronics.easyscanner.FrameProcessor.Companion.ONLINE_PLANE_RING_CAP
import com.rawmechatronics.easyscanner.FrameProcessor.WideYFrame
import com.rawmechatronics.easyscanner.FrameProcessor.WideYSlice

internal fun FrameProcessor.persistDiodeOffsetIfDirty() {
    if (!diodeOffsetEstimator.consumeDirty()) return
    val off = diodeOffsetEstimator.lockedOffsetMm
    if (!off.isFinite()) return
    val colPct = if (diodeOffsetEstimator.bestCollisionRate.isFinite()) {
        diodeOffsetEstimator.bestCollisionRate * 100.0
    } else 0.0
    Log.i(
        TAG,
        "DiodeOffsetEstimator locked: L_long=%+.1fmm (frames=%d, col=%.2f%%)".format(
            java.util.Locale.US, off, diodeOffsetEstimator.framesObserved, colPct,
        ),
    )
    runCatching {
        autoPlaneSaveExecutor.execute {
            diodeOffsetEstimator.saveToFile(diodeOffsetFile)
        }
    }
}

/** Runs Exp 3 epipolar stereo laser triangulation and optionally injects LASER_CAM. */
internal fun FrameProcessor.runStereoLaserTriangulation(
    out: FrameResult,
    wideW: Int,
    wideH: Int,
    wideTsNs: Long,
    uw: StereoLaserTriangulator.UwYuvFrame?,
    rig: StereoCameraRig,
    haveVioTwist: Boolean,
    vioRigid: RigidPose?,
    vioOnlyRigid: RigidPose?,
    vr: VioRunner?,
    wideSkewSec: Double,
    uwSkewSec: Double,
    injectedAutoPlane: AutoLaserPlane.PlaneModel? = null,
    cnnRecoveredCount: Int = 0,
    useBoardPlane: Boolean = false,
    wideYuv: LaserStripeFilter.YuvPlanes? = null,
) {
    var rawOffset = -1
    var rawCount = 0
    var existingCamOffset = -1
    var existingCamCount = 0
    out.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
            rawOffset = offset
            rawCount = count
        } else if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
            existingCamOffset = offset
            existingCamCount = count
        }
    }
    if (rawOffset < 0 || rawCount < 4) {
        lastStereoLaser = null
        lastUwGate = null
        lastUwGateMs = 0.0
        return
    }
    refreshArDist()
    // `out` already carries exact per-frame focus-compensated intrinsics K(D) written right
    // after nativeProcess/nativeProcessAr (zero double-application).
    val wFx = out[FrameResult.H.FX].toDouble()
    val wFy = out[FrameResult.H.FY].toDouble()
    val wCx = out[FrameResult.H.CX].toDouble()
    val wCy = out[FrameResult.H.CY].toDouble()
    if (!wFx.isFinite() || wFx <= 10.0 || !wFy.isFinite() || wFy <= 10.0) return

    val wideCam = StereoLaserTriangulator.CameraModel(
        wideW, wideH, wFx, wFy, wCx, wCy, arDist,
    )

    val prevPlane = autoLaserPlane.lockedPlane
    // Once a rigid laser plane is locked (or calibrated), throttle the 4-15 ms epipolar UW
    // cross-check:
    //  - Hard lock (VIO-surface or calibrated board plane): 2 Hz (every 30th @ 60 fps)
    //  - Soft stereo fallback lock (stereo_laser_direct + stereo plane): 10 Hz (every 6th @ 60 fps)
    //    so `processed` FPS stays crisp (~45-55 fps) while VIO-surface refit runs.
    //  - Unlocked plane: every frame so initial lock is instant.
    val hardLocked = useBoardPlane ||
        prevPlane?.source == AutoLaserPlane.SOURCE_VIO_GUIDED_BA ||
        prevPlane?.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
        prevPlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT ||
        (!stereoLaserDirect && prevPlane != null) ||
        (recordingActive && prevPlane != null)
    val softStereoLocked = prevPlane != null && !hardLocked
    val needRefitAfStereoSeed = shouldRunRefitAfStereoSeed(
        showPlaneRefitMarks = showPlaneRefitMarks,
        activeAutoPlane = prevPlane,
        priorGoodPlane = priorGoodAutoPlane,
        refitAfPlane = refitAfStereoPlane.lockedPlane,
    )
    val skipStereoDuringVioRefit = showPlaneRefitMarks && vr != null && vr.initialized && !needRefitAfStereoSeed
    // During active recording with any locked calibrated laser plane (Board `laser_plane.json` or
    // Guided 6-DoF BA / VIO `auto_laser_plane.json`), skip periodic 4-15 ms epipolar stereo
    // triangulation spikes on es-proc (never skipped while uncalibrated, stereo-fallback, or
    // refitting; Signal A cross-pass 3D drift & 60 Hz <0.3 ms UwPlaneGate remain active).
    val hasLockedCalibratedPlane = useBoardPlane || (
        !stereoLaserDirect && prevPlane != null && (
            prevPlane.source == AutoLaserPlane.SOURCE_VIO_GUIDED_BA ||
                prevPlane.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
                prevPlane.source == AutoLaserPlane.SOURCE_VIO_ORBIT
            )
        )
    val skipEpipolarDuringCalibRec = recordingActive && !showPlaneRefitMarks && hasLockedCalibratedPlane
    val runEpipolarStereo = when {
        skipStereoDuringVioRefit || skipEpipolarDuringCalibRec -> false
        needRefitAfStereoSeed -> true
        hardLocked -> (stereoLaserCheckCounter++ % (if (targetFps >= 50) 30 else 15)) == 0
        softStereoLocked -> (stereoLaserCheckCounter++ % (if (targetFps >= 50) 6 else 3)) == 0
        else -> {
            stereoLaserCheckCounter = 0
            true
        }
    }

    val boxSpanM = targetTracker.cameraDepthSpanM(vioRigid)
    val zMinMm = if (boxSpanM != null) {
        (boxSpanM.first * 1000.0 - 100.0).coerceIn(100.0, 1400.0)
    } else {
        100.0
    }
    val zMaxMm = if (boxSpanM != null) {
        (boxSpanM.second * 1000.0 + 100.0).coerceIn(maxOf(zMinMm + 100.0, 200.0), 1500.0)
    } else {
        1500.0
    }

    val uwGuess = rig.uwInfo.guess
    val uwCam: StereoLaserTriangulator.CameraModel?
    val dtSec: Double
    if (uw != null && uwGuess != null && uwGuess.width > 1.0 && uwGuess.height > 1.0) {
        val uwScale = activeUwFocalScale()
        val uwScaled = VioRunner.scaleIntrinsicsWithCrop(
            uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
            uwGuess.width, uwGuess.height,
            uw.width.toDouble(), uw.height.toDouble(),
            crop = uwStreamCrop,
        )
        uwCam = StereoLaserTriangulator.CameraModel(
            uw.width, uw.height,
            uwScaled[0] * uwScale, uwScaled[1] * uwScale,
            uwScaled[2], uwScaled[3],
            uwGuess.dist,
        )
        val tdBiasSec = vr?.stereoUwMinusWideTdSec ?: 0.0
        dtSec = (uw.timestampNs - wideTsNs) * 1e-9 + tdBiasSec
    } else {
        uwCam = null
        dtSec = 0.0
    }

    fun applyUwPlaneReflectionGate(
        planeNx: Double,
        planeNy: Double,
        planeNz: Double,
        planeDMm: Double,
        calibratedPlaneHint: Boolean = true,
    ) {
        if (uw == null || uwCam == null) {
            val lOff = diodeOffsetEstimator.lockedOffsetMm
            if (lOff.isFinite()) {
                val tGate0 = System.nanoTime()
                val dr = DiodeRayReflectionFilter.filterInPlace(
                    result = out, wideCam = wideCam,
                    planeNx = planeNx, planeNy = planeNy, planeNz = planeNz, planeDMm = planeDMm,
                    diodeOffsetMm = lOff, laserColor = laserColor,
                    wideYuv = wideYuv, dist = arDist,
                )
                lastUwGateMs = (System.nanoTime() - tGate0) / 1e6
                lastUwGate = if (dr.applied) {
                    StereoLaserTriangulator.UwPlaneGateResult(
                        applied = true, keptCount = dr.keptCount,
                        droppedCount = dr.droppedCount, totalCount = rawCount,
                        confirmedCount = 0, inFovCount = 0, outOfFovCount = rawCount,
                        diodeDroppedCount = dr.droppedCount,
                    )
                } else null
            } else {
                lastUwGate = null
                lastUwGateMs = 0.0
            }
            return
        }
        val tGate0 = System.nanoTime()
        lastUwGate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = out,
            wideCam = wideCam,
            uw = uw,
            uwCam = uwCam,
            tUwFromWide = rig.tUwFromWide,
            planeNx = planeNx,
            planeNy = planeNy,
            planeNz = planeNz,
            planeDMm = planeDMm,
            laserColor = laserColor,
            dtSec = dtSec,
            omegaWide = if (haveVioTwist) frameOmegaCam else null,
            velWide = if (haveVioTwist) frameVelCam else null,
            wideSkewSec = wideSkewSec,
            uwSkewSec = uwSkewSec,
            dist = arDist,
            wideYuv = wideYuv,
            diodeEstimator = diodeOffsetEstimator,
            calibratedPlaneHint = calibratedPlaneHint,
        )
        if (lastUwGate?.bypassReason == "gpu_uwgate_failed") {
            lastUwGateGpuFailMs = android.os.SystemClock.elapsedRealtime()
            ScanFlightLog.failRateLimited(
                key = "kt_uw_gate_fail",
                subsys = "UW_GATE",
                message = "UW stereo reflection gate BYPASSED (gpu_uwgate_failed, raw=$rawCount)",
                level = ScanFlightLog.Level.FAIL,
                intervalMs = 5000L,
                updateStatus = ScanFlightLog.State.BYPASS,
            )
        } else if (lastUwGate?.applied == true) {
            lastUwGateGpuFailMs = 0L
            ScanFlightLog.recover(
                key = "kt_uw_gate_fail",
                subsys = "UW_GATE",
                detail = "Active (${lastUwGate!!.keptCount}/${lastUwGate!!.totalCount} kept)",
                newStatus = ScanFlightLog.State.OK,
            )
        } else if (lastUwGate?.bypassReason != null) {
            ScanFlightLog.setStatus(
                "UW_GATE",
                ScanFlightLog.State.WARN,
                "Bypassed: ${lastUwGate!!.bypassReason}",
                logTransition = false,
            )
        }
        lastUwGateMs = (System.nanoTime() - tGate0) / 1e6
        persistDiodeOffsetIfDirty()
    }

    val res: StereoLaserTriangulator.Result? = if (runEpipolarStereo && uw != null && uwCam != null) {
        var planePts: FloatArray? = null
        var planeCount = 0
        if (existingCamOffset >= 0 && existingCamCount > 0 &&
            (useBoardPlane || !stereoLaserDirect || injectedAutoPlane != null)
        ) {
            val need = existingCamCount * 3
            if (stereoPlanePtsScratch.size < need) {
                stereoPlanePtsScratch = FloatArray(maxOf(need, 4096 * 3))
            }
            System.arraycopy(out.data, existingCamOffset, stereoPlanePtsScratch, 0, need)
            planePts = stereoPlanePtsScratch
            planeCount = existingCamCount
        }
        StereoLaserTriangulator.triangulate(
            widePx = out.data,
            wideOffset = rawOffset,
            wideCount = rawCount,
            wideCam = wideCam,
            uw = uw,
            uwCam = uwCam,
            tUwFromWide = rig.tUwFromWide,
            laserColor = laserColor,
            dtSec = dtSec,
            omegaWide = if (haveVioTwist) frameOmegaCam else null,
            velWide = if (haveVioTwist) frameVelCam else null,
            planeLaserCamMm = planePts,
            planeLaserCount = planeCount,
            zMinMm = zMinMm,
            zMaxMm = zMaxMm,
            wideSkewSec = wideSkewSec,
            uwSkewSec = uwSkewSec,
        )
    } else null
    if (res != null) {
        lastStereoLaser = res
        // Signal B (read-only diagnostic): feed 2 Hz stereo plane-delta readout into the live
        // drift monitor during recording for BOTH Board and Auto planes — NEVER mutates or
        // unlocks the active plane mid-recording.
        if (recordingActive && res.planeDeltaMedianMm.isFinite()) {
            liveLaserDriftMonitor.feedStereoPlaneDelta(
                deltaMedianMm = res.planeDeltaMedianMm,
                deltaMadMm = res.planeDeltaMadMm,
                comparedCount = res.planeComparedCount,
                timestampNs = wideTsNs,
            )
        }
    }
    // Calibrated ChArUco `laser_plane.json` ALWAYS wins when active (`useBoardPlane == true`):
    // epipolar 16 mm Wide↔UW stereo is diagnostic telemetry ONLY and must NEVER override
    // `laser_plane.json`, replace `LASER_CAM`, or churn `auto_laser_plane.json`.
    // Still run the `< 0.3 ms` live UW laser-plane reflection gate against `laser_plane.json`
    // to strip off-plane glossy/mirror reflections from `LASER_RAW` & `LASER_CAM`.
    if (useBoardPlane) {
        if (res != null && res.planeDeltaMedianMm.isFinite() && kotlin.math.abs(res.planeDeltaMedianMm) > 25.0) {
            val nowNs = System.nanoTime()
            if (nowNs - lastBoardStereoDeltaLogNs >= 30_000_000_000L) {
                lastBoardStereoDeltaLogNs = nowNs
                Log.i(
                    TAG,
                    "Board laser_plane.json active (keeping calibrated plane; diagnostic stereo delta=%+.1f±%.1fmm ignored)".format(
                        java.util.Locale.US, res.planeDeltaMedianMm, res.planeDeltaMadMm,
                    ),
                )
            }
        }
        val boardPlane = loadCalibPlaneCached()
        if (boardPlane != null) {
            applyUwPlaneReflectionGate(
                boardPlane[0], boardPlane[1], boardPlane[2], boardPlane[3],
                calibratedPlaneHint = true,
            )
        } else {
            lastUwGate = null
            lastUwGateMs = 0.0
        }
        return
    }

    // Freeze the rigid laser plane while actively recording OR during a pre-scan VIO pass
    // (once a plane is already locked) so orbiting a 3D object never unlocks or refits it.
    val allowRefit = !recordingActive && !(preScanVioActive && prevPlane != null)
    val speed = if (haveVioTwist && frameVelCam.all(Double::isFinite)) {
        kotlin.math.sqrt(
            frameVelCam[0] * frameVelCam[0] +
                frameVelCam[1] * frameVelCam[1] +
                frameVelCam[2] * frameVelCam[2],
        )
    } else Double.NaN
    val omega = if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
        kotlin.math.sqrt(
            frameOmegaCam[0] * frameOmegaCam[0] +
                frameOmegaCam[1] * frameOmegaCam[1] +
                frameOmegaCam[2] * frameOmegaCam[2],
        )
    } else Double.NaN
    val lowMotion = vr?.isZuptActive == true ||
        (haveVioTwist && speed.isFinite() && omega.isFinite() && speed < 0.08 && omega < 0.35)
    val motionOkForVioSurface = !haveVioTwist ||
        ((!speed.isFinite() || speed < 0.25) && (!omega.isFinite() || omega < 0.45))

    // Board-free VIO laser-plane calibration:
    //  1) Primary: `VioOrbitLaserCalibrator` runs multi-view 3D VIO-orbit self-calibration
    //     (`VioLaserPlaneRefiner.refineLiveOrbit`) directly on pure Stereo-UW-VIO camera poses
    //     and undistorted Wide laser rays — zero dependence on sparse live VIO landmarks.
    //  2) Fallback: `VioSurfaceLaserCalibrator` uses converged VIO landmarks on a flat desk
    //     when the user sweeps a flat table without orbiting a 3D object, never overwriting a
    //     locked `SOURCE_VIO_ORBIT [GOOD]` plane.
    // Only run when explicitly refitting on the Calibrate tab (`showPlaneRefitMarks`), when no
    // plane exists yet, or when upgrading a stereo-only fallback — NEVER silently refit an
    // existing VIO plane while aiming at 3D objects on the Scan tab.
    // Interactive board-free calibration (`showPlaneRefitMarks == true`) is owned exclusively by
    // `GuidedLaserPlaneCalibrator` (fed directly in FrameProcessor.kt) so legacy background
    // calibrators never race or overwrite `autoLaserPlane` with drifted live-VIO fits.
    val curLockedBeforeVio = autoLaserPlane.lockedPlane
    val shouldRunVioSurfaceCalib = !showPlaneRefitMarks &&
        (curLockedBeforeVio == null || curLockedBeforeVio.source == AutoLaserPlane.SOURCE_STEREO)
    if (allowRefit && !usingCalibratedPlane && pendingBaselineJumpWarning == null &&
        shouldRunVioSurfaceCalib &&
        vr != null && vr.initialized && vioOnlyRigid != null && rawCount >= 10
    ) {
        val needUpgrade = showPlaneRefitMarks || curLockedBeforeVio == null || curLockedBeforeVio.source == AutoLaserPlane.SOURCE_STEREO
        val vioSurfStride = if (needUpgrade) (if (targetFps >= 50) 2 else 1) else (if (targetFps >= 50) 6 else 3)
        if ((vioSurfaceFeedCounter++ % vioSurfStride) == 0) {
            val wantOrbitMode = boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT
            if (wantOrbitMode && rawCount >= 18) {
                val orbitSeed = autoLaserPlane.lockedPlane
                    ?: priorGoodAutoPlane
                    ?: vioSurfaceCalibrator.lockedPlane
                val vioTsSec = if (vr.stereoVioCamera != null) {
                    (wideTsNs - (vr.stereoUwMinusWideTdSec * 1e9).toLong()) * 1e-9
                } else {
                    wideTsNs * 1e-9
                }
                val orbitRsTwist = if (haveVioTwist && wideSkewSec > 0.0) {
                    LaserRollingShutter.FrameTwist.create(
                        skewSec = wideSkewSec,
                        omegaX = frameOmegaCam[0],
                        omegaY = frameOmegaCam[1],
                        omegaZ = frameOmegaCam[2],
                        velX = frameVelCam[0],
                        velY = frameVelCam[1],
                        velZ = frameVelCam[2],
                        fy = wideCam.fy,
                        cy = wideCam.cy,
                        frameHeight = wideCam.height,
                        dist = wideCam.dist,
                    )
                } else null
                val dispatchResetSeq = onlinePlaneResetSeq.get()
                val dispatchRefitMarks = showPlaneRefitMarks
                vioOrbitCalibrator.feed(
                    poseWorldToCam = vioOnlyRigid,
                    widePx = out.data,
                    wideOffset = rawOffset,
                    wideCount = rawCount,
                    wideCam = wideCam,
                    vioTsSec = vioTsSec,
                    seedPlane = orbitSeed,
                    vioRebootEpoch = vr.rebootEpoch,
                    motionAcceptable = motionOkForVioSurface,
                    rsTwist = orbitRsTwist,
                    asyncSolve = true,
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
                if (showPlaneRefitMarks) {
                    val nowOrbNs = System.nanoTime()
                    if (nowOrbNs - lastVioOrbitDiagLogNs >= 1_000_000_000L) {
                        lastVioOrbitDiagLogNs = nowOrbNs
                        val ost = vioOrbitCalibrator.lastStatus
                        Log.i(
                            TAG,
                            "VioOrbitDiag: fr=%d sec=%d/%d az=%.0f/%.0fdeg err=%.2fmm ba=%s solving=%s reason=%s diag=%s".format(
                                java.util.Locale.US,
                                ost.framesAccepted, ost.sectorsPopulated, ost.requiredSectors,
                                ost.azimuthSpanDeg, ost.requiredSpanDeg,
                                if (ost.alignErrorMm.isFinite()) ost.alignErrorMm else -1.0,
                                if (ost.baSolving) "RUN" else if (ost.baPolished) "OK" else "no",
                                ost.solving, ost.rejectReason, ost.lastSolveDiag,
                            ),
                        )
                    }
                }
            }
            // Run 12–56 cm VIO-Surface distance-bin calibrator whenever DISTANCE_SWEEP mode is
            // selected (including during interactive Refit Plane so the on-screen 12–56 cm meter
            // fills live), or as a flat-desk background fallback when VIO-Orbit hasn't locked yet.
            val skipVioSurface = (wantOrbitMode && showPlaneRefitMarks) ||
                (wantOrbitMode && (vioOrbitCalibrator.lockedPlane != null ||
                    autoLaserPlane.lockedPlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT))
            val landmarks = if (!skipVioSurface) runCatching { vr.getWorldLandmarks(256) }.getOrNull() ?: FloatArray(0) else FloatArray(0)
            val loopAnchors = if (!skipVioSurface) runCatching { vr.getLoopAnchorPointsWorld(384) }.getOrNull() ?: FloatArray(0) else FloatArray(0)
            if (!skipVioSurface && landmarks.size + loopAnchors.size >= 18) {
                val vioSurfPlane = vioSurfaceCalibrator.feed(
                    worldLandmarksM = landmarks,
                    poseWorldToCam = vioOnlyRigid,
                    widePx = out.data,
                    wideOffset = rawOffset,
                    wideCount = rawCount,
                    wideCam = wideCam,
                    vioRebootEpoch = vr.rebootEpoch,
                    allowRefit = true,
                    motionAcceptable = motionOkForVioSurface,
                    loopAnchorPointsM = loopAnchors,
                    loopClosureEpoch = vr.loopClosureCount,
                )
                val allowAcceptSurf = if (showPlaneRefitMarks) {
                    !wantOrbitMode
                } else {
                    vioOrbitCalibrator.lockedPlane == null &&
                        autoLaserPlane.lockedPlane?.source != AutoLaserPlane.SOURCE_VIO_ORBIT
                }
                if (vioSurfPlane != null && vioSurfPlane !== lastVioSurfacePlaneRef && allowAcceptSurf) {
                    lastVioSurfacePlaneRef = vioSurfPlane
                    autoLaserPlane.seedPlane(vioSurfPlane)
                    if (showPlaneRefitMarks) {
                        // Interactive 12–56 cm Distance Sweep refit: keep candidate live in memory
                        // for explicit "Save Plane" confirmation without clobbering disk mid-sweep.
                        hasUnsavedAutoPlane = true
                        pendingBaselineJumpWarning = null
                        pendingBaselineJumpPlane = null
                    } else if (vioSurfPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                        // Trust newly solved baseline directly (mounts without Z lock change baseline).
                        pendingBaselineJumpWarning = null
                        pendingBaselineJumpPlane = null
                        priorGoodAutoPlane = vioSurfPlane
                    }
                    Log.i(
                        TAG,
                        "VioSurfaceLaserCalibrator locked [%s]: B=%.1fmm yaw=%+.2fdeg roll=%+.2fdeg mad=%.2fmm desk=%.2fmm az=%.0fdeg inl=%d/%d(%.0f%%) zSpan=%.0fmm(%.0f-%.0f) ySpan=%.0fmm bias=%.2fmm est30cm=±%.1fmm bins=%d f=%d n=(%.4f,%.4f,%.4f)".format(
                            java.util.Locale.US,
                            vioSurfPlane.qualityGrade().label,
                            vioSurfPlane.baselineMm, vioSurfPlane.yawDeg, vioSurfPlane.rollDeg,
                            vioSurfPlane.residualMadMm,
                            if (vioSurfPlane.deskMadMm.isFinite()) vioSurfPlane.deskMadMm else -1.0,
                            if (vioSurfPlane.azimuthSpanDeg.isFinite()) vioSurfPlane.azimuthSpanDeg else -1.0,
                            vioSurfPlane.inlierCount, vioSurfPlane.totalPoints, vioSurfPlane.inlierFrac * 100.0,
                            vioSurfPlane.zSpanMm,
                            if (vioSurfPlane.zMinMm.isFinite()) vioSurfPlane.zMinMm else 0.0,
                            if (vioSurfPlane.zMaxMm.isFinite()) vioSurfPlane.zMaxMm else 0.0,
                            if (vioSurfPlane.ySpanMm.isFinite()) vioSurfPlane.ySpanMm else 0.0,
                            if (vioSurfPlane.maxBinBiasMm.isFinite()) vioSurfPlane.maxBinBiasMm else -1.0,
                            if (vioSurfPlane.estErr30cmMm.isFinite()) vioSurfPlane.estErr30cmMm else -1.0,
                            vioSurfPlane.activeBins, vioSurfPlane.framesAccepted,
                            vioSurfPlane.nx, vioSurfPlane.ny, vioSurfPlane.nz,
                        ),
                    )
                }
                if (showPlaneRefitMarks) {
                    val nowDiagNs = System.nanoTime()
                    if (nowDiagNs - lastVioSurfaceDiagLogNs >= 1_000_000_000L) {
                        lastVioSurfaceDiagLogNs = nowDiagNs
                        val dg = vioSurfaceCalibrator.lastDiag
                        val st = vioSurfaceCalibrator.lastStatus
                        Log.i(
                            TAG,
                            "VioSurfaceDiag: lm=%d anc=%d front=%d inl=%d(%.0f%%) mad=%.1fmm px=%d add=%d bins=%d/%d span=%.0fmm az=%.0fdeg pts=%d/%d reason=%s solve=%s".format(
                                java.util.Locale.US,
                                dg.lmCount, dg.anchorCount, dg.frontCount,
                                dg.bestInliers, dg.inlierFrac * 100.0,
                                if (dg.surfaceMadMm.isFinite()) dg.surfaceMadMm else -1.0,
                                dg.laserCount, dg.addedPoints,
                                st.activeBins, st.requiredBins, st.zSpanMm, st.azimuthSpanDeg,
                                st.totalPoints, st.requiredPoints, dg.rejectReason, dg.solveReason,
                            ),
                        )
                    }
                }
            }
        }
    }

    // During explicit board-free VIO-surface Refit Plane (`showPlaneRefitMarks`), NEVER let
    // noisy 15 mm stereo race in and lock `source=stereo` ahead of `VioSurfaceLaserCalibrator`.
    val blockStereoDuringVioRefit = showPlaneRefitMarks && vr != null
    if (blockStereoDuringVioRefit && res != null && res.pointCount >= 16 && refitAfStereoPlane.lockedPlane == null) {
        // Cold first-time calibration with no prior plane: lock a private AF-only stereo plane
        // in ~5 frames so Live Laser AF stays active at 60 Hz without touching `autoLaserPlane`.
        refitAfStereoPlane.feedStereoPoints(
            res.pointsWideMm, res.pointCount,
            allowRefit = true,
            lowMotion = lowMotion,
        )
    }
    val activePlane = if (res != null && res.pointCount >= 16 && !blockStereoDuringVioRefit) {
        autoLaserPlane.feedStereoPoints(
            res.pointsWideMm, res.pointCount,
            allowRefit = allowRefit,
            lowMotion = lowMotion,
        )
    } else {
        autoLaserPlane.lockedPlane ?: prevPlane
    }
    val nowPlaneSaveNs = System.nanoTime()
    val planeSourceUpgraded = activePlane != null && activePlane.source != lastSavedAutoPlaneRef?.source
    val maxSaveMadMm = if (activePlane?.source == AutoLaserPlane.SOURCE_VIO_GUIDED_BA ||
        activePlane?.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
        activePlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT
    ) 3.8 else 2.4
    // Never persist a noisy 15 mm stereo-only fallback onto disk while actively refitting a
    // board-free VIO-surface plane — otherwise aborting early traps scans on source=stereo.
    val blockStereoPersistDuringRefit =
        showPlaneRefitMarks && activePlane?.source == AutoLaserPlane.SOURCE_STEREO
    if (activePlane != null && activePlane !== lastSavedAutoPlaneRef && allowRefit &&
        !showPlaneRefitMarks &&
        pendingBaselineJumpWarning == null &&
        !blockStereoPersistDuringRefit &&
        activePlane.residualMadMm <= maxSaveMadMm &&
        (planeSourceUpgraded || lastAutoPlaneSaveNs == 0L || (nowPlaneSaveNs - lastAutoPlaneSaveNs) >= 3_000_000_000L)
    ) {
        hasUnsavedAutoPlane = false
        lastSavedAutoPlaneRef = activePlane
        lastAutoPlaneSaveNs = nowPlaneSaveNs
        runCatching {
            autoPlaneSaveExecutor.execute {
                autoLaserPlane.saveToFile(autoLaserPlaneFile)
            }
        }
    }
    if (activePlane != null &&
        (!lastLoggedAutoPlaneBaselineMm.isFinite() ||
            kotlin.math.abs(activePlane.baselineMm - lastLoggedAutoPlaneBaselineMm) > 2.0)
    ) {
        lastLoggedAutoPlaneBaselineMm = activePlane.baselineMm
        Log.i(
            TAG,
            "AutoLaserPlane locked: baseline=%.1fmm mad=%.2fmm inliers=%d zSpan=%.0fmm n=(%.3f,%.3f,%.3f)".format(
                java.util.Locale.US,
                activePlane.baselineMm, activePlane.residualMadMm,
                activePlane.inlierCount, activePlane.zSpanMm,
                activePlane.nx, activePlane.ny, activePlane.nz,
            ),
        )
    }
    if (activePlane != null) {
        val rustAlreadyTriangulated =
            injectedAutoPlane === activePlane && cnnRecoveredCount == 0 && existingCamCount >= 4
        if (rustAlreadyTriangulated) {
            clipLaserCamByDepth(out, 80f, 1100f)
        } else {
            val need = rawCount * 3
            if (planeTriangulateScratch.size < need) {
                planeTriangulateScratch = FloatArray(maxOf(need, 4096 * 3))
            }
            val triCount = AutoLaserPlane.triangulateWidePixelsInto(
                activePlane, out.data, rawOffset, rawCount, wideCam, planeTriangulateScratch,
            )
            if (triCount >= 4) {
                StereoLaserTriangulator.injectLaserCamIntoResult(out, planeTriangulateScratch, triCount)
            } else {
                // Never fall back to noisy un-constrained per-frame stereo points (or stale
                // mismatched calibrated points) once the rigid laser plane is locked.
                StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
            }
        }
        if (!showPlaneRefitMarks) {
            val activePlaneCalibrated = activePlane.source != AutoLaserPlane.SOURCE_STEREO
            applyUwPlaneReflectionGate(
                activePlane.nx, activePlane.ny, activePlane.nz, -activePlane.dMm,
                calibratedPlaneHint = activePlaneCalibrated,
            )
        } else {
            lastUwGate = null
            lastUwGateMs = 0.0
        }
    } else {
        // Board-Free Laser Calibration (`showPlaneRefitMarks`) clears `autoLaserPlane.lockedPlane`
        // so VIO-orbit can solve fresh; still triangulate `LASER_CAM` from the private AF fallback
        // plane (`< 0.03 ms`, never fed to VIO or `VioOrbitLaserCalibrator`) so Live Laser AF
        // stays continuously active while orbiting!
        val afFallback = selectRefitAfFallbackPlane(
            showPlaneRefitMarks = showPlaneRefitMarks,
            activeAutoPlane = null,
            priorGoodPlane = priorGoodAutoPlane,
            refitAfPlane = refitAfStereoPlane.lockedPlane,
        )
        val afTriCount = if (afFallback != null && rawCount >= 4) {
            val need = rawCount * 3
            if (planeTriangulateScratch.size < need) {
                planeTriangulateScratch = FloatArray(maxOf(need, 4096 * 3))
            }
            AutoLaserPlane.triangulateWidePixelsInto(
                afFallback, out.data, rawOffset, rawCount, wideCam, planeTriangulateScratch,
            )
        } else 0
        if (afTriCount >= 4) {
            StereoLaserTriangulator.injectLaserCamIntoResult(out, planeTriangulateScratch, afTriCount)
            lastUwGate = null
            lastUwGateMs = 0.0
        } else if (res != null && res.pointCount >= 4) {
            StereoLaserTriangulator.injectLaserCamIntoResult(out, res.pointsWideMm, res.pointCount)
            lastUwGate = null
            lastUwGateMs = 0.0
        } else {
            if (injectedAutoPlane != null) {
                StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
            }
            lastUwGate = null
            lastUwGateMs = 0.0
        }
    }
}

internal fun FrameProcessor.clearOnlinePlaneRing() {
    onlinePlaneKfs.clear()
    onlinePlaneYawsDeg.clear()
    onlinePlaneLastPose = null
    onlinePlaneRef = null
}

/**
 * Retains a compact 140-keyframe ring buffer of pre-RS camera-frame laser rays + VIO poses
 * while idle (`!recordingActive && autoLaserPlane.lockedPlane != null`) spaced `>= 3°` or `>= 3 cm`.
 * Once yaw span reaches `>= 45°` (`>= 24 KFs`, throttled to at most once per 15 s), dispatches
 * [VioLaserPlaneRefiner.refineRollOnly] asynchronously on [autoPlaneSaveExecutor] and seeds/persists
 * `auto_laser_plane.json` back onto [autoLaserPlane] on the processing thread when improved.
 */
internal fun FrameProcessor.maybeRecordOnlinePlaneKeyframe(
    out: FrameResult,
    vioRigid: RigidPose,
    lockedPlane: AutoLaserPlane.PlaneModel,
) {
    if (showPlaneRefitMarks || pendingBaselineJumpWarning != null ||
        lockedPlane.source == AutoLaserPlane.SOURCE_VIO_GUIDED_BA ||
        lockedPlane.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
        (lockedPlane.source == AutoLaserPlane.SOURCE_VIO_ORBIT &&
            lockedPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD)
    ) return
    val resetSeq = onlinePlaneResetSeq.get()
    if (resetSeq != seenOnlinePlaneResetSeq || onlinePlaneRef !== lockedPlane) {
        seenOnlinePlaneResetSeq = resetSeq
        clearOnlinePlaneRing()
        onlinePlaneRef = lockedPlane
    }
    val prev = onlinePlaneLastPose
    if (prev != null && !exceedsOnlineKfSpacing(prev, vioRigid)) {
        return
    }
    var camOff = -1
    var camCount = 0
    out.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
            camOff = offset
            camCount = count
        }
    }
    if (camOff < 0 || camCount < ONLINE_PLANE_MIN_PTS_PER_KF) return

    val step = maxOf(1, (camCount + ONLINE_PLANE_MAX_PTS_PER_KF - 1) / ONLINE_PLANE_MAX_PTS_PER_KF)
    val cap = (camCount + step - 1) / step
    val ptsM = FloatArray(cap * 3)
    var w = 0
    var i = 0
    while (i < camCount && w < cap) {
        val b = camOff + i * 3
        val x = out.data[b]
        val y = out.data[b + 1]
        val z = out.data[b + 2]
        if (x.isFinite() && y.isFinite() && z.isFinite() && z in 80f..1100f) {
            ptsM[w * 3] = x * 0.001f
            ptsM[w * 3 + 1] = y * 0.001f
            ptsM[w * 3 + 2] = z * 0.001f
            w++
        }
        i += step
    }
    if (w < ONLINE_PLANE_MIN_PTS_PER_KF) return
    val packed = if (w == cap) ptsM else ptsM.copyOf(w * 3)
    val r = vioRigid.r
    val yawDeg = Math.toDegrees(kotlin.math.atan2(r[7], r[6]))
    if (!yawDeg.isFinite()) return

    if (onlinePlaneKfs.size >= ONLINE_PLANE_RING_CAP) {
        onlinePlaneKfs.removeFirst()
        onlinePlaneYawsDeg.removeFirst()
    }
    onlinePlaneKfs.addLast(VioLaserPlaneRefiner.InputFrame(vioRigid, packed))
    onlinePlaneYawsDeg.addLast(yawDeg)
    onlinePlaneLastPose = vioRigid

    if (onlinePlaneKfs.size < ONLINE_PLANE_MIN_KFS) return
    val nowNs = System.nanoTime()
    if (lastOnlinePlaneRefineNs != 0L && (nowNs - lastOnlinePlaneRefineNs) < ONLINE_PLANE_INTERVAL_NS) {
        return
    }
    if (onlinePlaneInFlight.get()) return
    val yawSpanDeg = maxPairwiseYawSpanDeg(onlinePlaneYawsDeg)
    if (yawSpanDeg < ONLINE_PLANE_MIN_YAW_SPAN_DEG) return

    val snapshot = ArrayList(onlinePlaneKfs)
    val planeAtDispatch = lockedPlane
    lastOnlinePlaneRefineNs = nowNs
    if (!onlinePlaneInFlight.compareAndSet(false, true)) return
    runCatching {
        autoPlaneSaveExecutor.execute {
            try {
                val res = VioLaserPlaneRefiner.refineRollOnly(snapshot)
                if (res != null && !recordingActive) {
                    handler.post {
                        if (!recordingActive && autoLaserPlane.lockedPlane === planeAtDispatch) {
                            autoLaserPlane.seedPlane(res.refinedPlane)
                            val seeded = autoLaserPlane.lockedPlane
                            if (seeded != null) {
                                clearOnlinePlaneRing()
                                onlinePlaneRef = seeded
                                lastSavedAutoPlaneRef = seeded
                                lastAutoPlaneSaveNs = System.nanoTime()
                                runCatching {
                                    autoPlaneSaveExecutor.execute {
                                        autoLaserPlane.saveToFile(autoLaserPlaneFile)
                                    }
                                }
                                Log.i(
                                    TAG,
                                    "Online VIO roll refine: ny %.4f->%.4f mad %.2f->%.2fmm span=%.0fdeg kfs=%d".format(
                                        java.util.Locale.US,
                                        res.initialPlane.ny, res.refinedPlane.ny,
                                        res.initialErrorMm, res.refinedErrorMm,
                                        res.viewAngleSpanDeg, snapshot.size,
                                    ),
                                )
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "Online VIO roll refine failed", t)
            } finally {
                onlinePlaneInFlight.set(false)
            }
        }
    }.onFailure {
        onlinePlaneInFlight.set(false)
    }
}

internal fun FrameProcessor.exceedsOnlineKfSpacing(a: RigidPose, b: RigidPose): Boolean {
    val ar = a.r; val br = b.r
    val tr = ar[0] * br[0] + ar[1] * br[1] + ar[2] * br[2] +
        ar[3] * br[3] + ar[4] * br[4] + ar[5] * br[5] +
        ar[6] * br[6] + ar[7] * br[7] + ar[8] * br[8]
    val rotDeg = Math.toDegrees(kotlin.math.acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
    if (rotDeg >= ONLINE_PLANE_MIN_ROT_DEG) return true
    val at = a.t; val bt = b.t
    val acx = -(ar[0] * at[0] + ar[3] * at[1] + ar[6] * at[2])
    val acy = -(ar[1] * at[0] + ar[4] * at[1] + ar[7] * at[2])
    val acz = -(ar[2] * at[0] + ar[5] * at[1] + ar[8] * at[2])
    val bcx = -(br[0] * bt[0] + br[3] * bt[1] + br[6] * bt[2])
    val bcy = -(br[1] * bt[0] + br[4] * bt[1] + br[7] * bt[2])
    val bcz = -(br[2] * bt[0] + br[5] * bt[1] + br[8] * bt[2])
    val dx = bcx - acx; val dy = bcy - acy; val dz = bcz - acz
    return (dx * dx + dy * dy + dz * dz) >= ONLINE_PLANE_MIN_TRANS_M * ONLINE_PLANE_MIN_TRANS_M
}

internal fun FrameProcessor.maxPairwiseYawSpanDeg(yaws: ArrayDeque<Double>): Double {
    val n = yaws.size
    var maxSpan = 0.0
    for (i in 0 until n) {
        val yi = yaws[i]
        for (j in i + 1 until n) {
            var d = kotlin.math.abs(yaws[j] - yi)
            if (d > 180.0) d = 360.0 - d
            if (d > maxSpan) maxSpan = d
        }
    }
    return maxSpan
}

/**
 * Loads and caches the calibrated ChArUco laser plane (`n · X = d`, camera frame mm) from
 * `laser_plane.json` and triangulates all `LASER_RAW` pixels onto it when live CNN recovery
 * added dark-surface pixels not yet present in `LASER_CAM`.
 */
internal fun FrameProcessor.triangulateCalibPlaneIfNeeded(out: FrameResult, wideW: Int, wideH: Int) {
    val plane = loadCalibPlaneCached() ?: return
    var rawOffset = -1
    var rawCount = 0
    out.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
            rawOffset = offset
            rawCount = count
        }
    }
    if (rawOffset < 0 || rawCount <= 0) return
    refreshArDist()
    // `out` already holds exact per-frame K(D).
    val wFx = out[FrameResult.H.FX].toDouble()
    val wFy = out[FrameResult.H.FY].toDouble()
    val wCx = out[FrameResult.H.CX].toDouble()
    val wCy = out[FrameResult.H.CY].toDouble()
    if (!wFx.isFinite() || wFx <= 10.0 || !wFy.isFinite() || wFy <= 10.0) return
    val wideCam = StereoLaserTriangulator.CameraModel(
        wideW, wideH, wFx, wFy, wCx, wCy, arDist,
    )
    val nx = plane[0]; val ny = plane[1]; val nz = plane[2]; val d = plane[3]
    val pts = FloatArray(rawCount * 3)
    val norm = DoubleArray(2)
    var outN = 0
    for (i in 0 until rawCount) {
        val u = out.data[rawOffset + i * 2].toDouble()
        val v = out.data[rawOffset + i * 2 + 1].toDouble()
        if (!u.isFinite() || !v.isFinite()) continue
        StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
        val denom = nx * norm[0] + ny * norm[1] + nz
        if (!denom.isFinite() || kotlin.math.abs(denom) <= 0.025) continue
        val z = d / denom
        if (!z.isFinite() || z < 80.0 || z > 1100.0) continue
        pts[outN * 3] = (norm[0] * z).toFloat()
        pts[outN * 3 + 1] = (norm[1] * z).toFloat()
        pts[outN * 3 + 2] = z.toFloat()
        outN++
    }
    if (outN >= 4) {
        StereoLaserTriangulator.injectLaserCamIntoResult(out, pts, outN)
    } else {
        StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
    }
}

internal fun FrameProcessor.loadCalibPlaneCached(force: Boolean = false): DoubleArray? {
    val nowNs = System.nanoTime()
    if (!force && lastCalibPlaneStatNs != 0L && (nowNs - lastCalibPlaneStatNs) < 2_000_000_000L) {
        return calibPlaneND
    }
    lastCalibPlaneStatNs = nowNs
    if (!calibLaserPlaneFile.isFile) {
        calibPlaneMtime = -1L
        calibPlaneND = null
        calibPlaneEngineOk = false
        return null
    }
    val mt = calibLaserPlaneFile.lastModified()
    if (mt == calibPlaneMtime) return calibPlaneND
    calibPlaneMtime = mt
    calibPlaneEngineOk = true
    lastLoggedPlaneKey = ""
    calibPlaneND = runCatching {
        val j = org.json.JSONObject(calibLaserPlaneFile.readText())
        val arr = j.optJSONArray("n") ?: j.optJSONArray("normal") ?: return@runCatching null
        if (arr.length() < 3) return@runCatching null
        val nx = arr.getDouble(0); val ny = arr.getDouble(1); val nz = arr.getDouble(2)
        val d = j.getDouble("d")
        val len = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
        if (!len.isFinite() || len < 1e-6 || !d.isFinite()) return@runCatching null
        doubleArrayOf(nx / len, ny / len, nz / len, d / len)
    }.getOrNull()
    return calibPlaneND
}

internal fun FrameProcessor.logActiveLaserPlaneIfChanged(
    decision: PlaneSelectionDecision,
    calibPlane: DoubleArray?,
    autoPlane: AutoLaserPlane.PlaneModel?,
    enginePlaneOk: Boolean,
    enginePlaneStale: Boolean,
) {
    val key = when (decision.source) {
        ActivePlaneSource.BOARD_CALIB -> {
            if (calibPlane != null) {
                "BOARD:%.3f,%.3f,%.3f,%.2f".format(
                    java.util.Locale.US, calibPlane[0], calibPlane[1], calibPlane[2], calibPlane[3],
                )
            } else {
                "BOARD:engine"
            }
        }
        ActivePlaneSource.AUTO_PLANE -> {
            val ap = autoPlane
            "AUTO:%s:%.1f:%.3f,%.3f,%.3f:direct=%b:stale=%b".format(
                java.util.Locale.US,
                ap?.source ?: "?",
                ap?.baselineMm ?: -1.0,
                ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                stereoLaserDirect,
                decision.boardStaleFallback,
            )
        }
        ActivePlaneSource.NONE -> {
            "NONE:ok=%b:stale=%b:direct=%b:stereo=%b".format(
                java.util.Locale.US, enginePlaneOk, enginePlaneStale, stereoLaserDirect, stereoLaserEnabled,
            )
        }
    }
    if (key == lastLoggedPlaneKey) return
    lastLoggedPlaneKey = key
    when (decision.source) {
        ActivePlaneSource.BOARD_CALIB -> {
            if (calibPlane != null) {
                Log.i(
                    TAG,
                    "Active laser plane: BOARD laser_plane.json baseline=%.1fmm n=(%.4f,%.4f,%.4f) d=%.2fmm".format(
                        java.util.Locale.US,
                        kotlin.math.abs(calibPlane[3]), calibPlane[0], calibPlane[1], calibPlane[2], calibPlane[3],
                    ),
                )
            } else {
                Log.i(TAG, "Active laser plane: BOARD laser_plane.json (engine PLANE_OK=true)")
            }
        }
        ActivePlaneSource.AUTO_PLANE -> {
            val ap = autoPlane
            if (decision.boardStaleFallback) {
                Log.w(
                    TAG,
                    "Board laser_plane.json STALE/unusable (PLANE_OK=%b, PLANE_STALE=%b) — falling back to AutoLaserPlane (%s, baseline=%.1fmm n=(%.3f,%.3f,%.3f))".format(
                        java.util.Locale.US,
                        enginePlaneOk, enginePlaneStale,
                        ap?.source ?: "?", ap?.baselineMm ?: -1.0,
                        ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                    ),
                )
            } else {
                Log.i(
                    TAG,
                    "Active laser plane: AutoLaserPlane (source=%s, direct=%b) baseline=%.1fmm mad=%.2fmm n=(%.4f,%.4f,%.4f)".format(
                        java.util.Locale.US,
                        ap?.source ?: "?", stereoLaserDirect,
                        ap?.baselineMm ?: -1.0, ap?.residualMadMm ?: -1.0,
                        ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                    ),
                )
            }
        }
        ActivePlaneSource.NONE -> {
            if (decision.boardStaleFallback) {
                Log.w(
                    TAG,
                    "Active laser plane: NONE — Board laser_plane.json STALE/unusable (PLANE_OK=%b, PLANE_STALE=%b) and no AutoLaserPlane locked".format(
                        java.util.Locale.US, enginePlaneOk, enginePlaneStale,
                    ),
                )
            } else {
                Log.i(
                    TAG,
                    "Active laser plane: NONE (uncalibrated; stereo=%b, direct=%b)".format(
                        java.util.Locale.US, stereoLaserEnabled, stereoLaserDirect,
                    ),
                )
            }
        }
    }
}

/** Compacts `LASER_CAM` points in [out] to keep only `z in [minMm, maxMm]`. */
internal fun FrameProcessor.clipLaserCamByDepth(out: FrameResult, minMm: Float, maxMm: Float) {
    if (runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
        val newLen = runCatching {
            NativeLib.nativeClipLaserCamByDepth(out.data, out.length, minMm, maxMm)
        }.getOrDefault(-1)
        if (newLen > 0) {
            out.length = newLen
            return
        }
    }
    var camOff = -1
    var camCount = 0
    out.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
            camOff = offset
            camCount = count
        }
    }
    if (camOff < 0 || camCount <= 0) return
    val needed = camCount * 3
    if (laserClipScratch.size < needed) {
        laserClipScratch = FloatArray(needed)
    }
    val dst = laserClipScratch
    var kept = 0
    for (i in 0 until camCount) {
        val b = camOff + i * 3
        val x = out.data[b]
        val y = out.data[b + 1]
        val z = out.data[b + 2]
        if (x.isFinite() && y.isFinite() && z.isFinite() && z in minMm..maxMm) {
            val w = kept * 3
            dst[w] = x
            dst[w + 1] = y
            dst[w + 2] = z
            kept++
        }
    }
    if (kept < camCount) {
        StereoLaserTriangulator.replaceLaserCamInResult(out, dst, kept)
    }
}

/**
 * Clamps a live AF target diopter (Box AF or Live Laser AF) to the calibrated `K(D)` curve
 * range (with `±0.35 D` padding), or falls back to the VIO-safe band around `refFocusDiopters`
 * when no empirical multi-focus curve is installed.
 */
internal fun FrameProcessor.clampAfDiopters(rawD: Double): Double = clampAfDioptersToModel(
    rawD = rawD,
    maxFocusDiopters = maxFocusDiopters.toDouble(),
    refFocusDiopters = refFocusDiopters.toDouble(),
    maxDriftD = maxLaserFocusDriftD,
    calibratedRangeDiopters = focusIntrinsicsModel.calibratedRangeDiopters,
)

/**
 * Rough-Mesh × Laser-Plane (or 3D Scan Box center fallback) autofocus:
 * drives Wide VCM focus directly to the front surface where the calibrated laser plane slices
 * the rough mesh (trimmed by live on-object laser points when present), clamped to the
 * calibrated `K(D)` curve range. Actual physical `LENS_FOCUS_DISTANCE` drives `K(D)`.
 */
internal fun FrameProcessor.updateBoxAf(
    upd: TargetTracker3D.FrameUpdate?,
    meshSlice: RoughMesh3D.FocusSliceResult? = null,
) {
    if (meshSlice != null && meshSlice.valid && meshSlice.focusDiopters.isFinite() && meshSlice.focusDiopters > 0.2f) {
        val cmdRaw = focusIntrinsicsModel.commandDioptersForTrueD(
            meshSlice.focusDiopters.toDouble(),
            maxFocusDiopters.toDouble(),
        )
        val clamped = clampAfDiopters(cmdRaw)
        smoothedBoxFocusD = if (smoothedBoxFocusD.isFinite()) {
            smoothedBoxFocusD * 0.65 + clamped * 0.35
        } else clamped
        lastBoxFocusDiopters = smoothedBoxFocusD.toFloat()
        boxAfListener?.invoke(
            meshSlice.normCx, meshSlice.normCy,
            meshSlice.normHalfW, meshSlice.normHalfH,
            lastBoxFocusDiopters,
        )
        return
    }
    if (upd == null) {
        smoothedBoxFocusD = Double.NaN
        lastBoxFocusDiopters = Float.NaN
        return
    }
    if (!upd.visible) return
    val boxD = upd.boxFocusDiopters
    val targetD = if (boxD.isFinite() && boxD > 0.2f) {
        val cmdRaw = focusIntrinsicsModel.commandDioptersForTrueD(
            boxD.toDouble(),
            maxFocusDiopters.toDouble(),
        )
        val clamped = clampAfDiopters(cmdRaw)
        smoothedBoxFocusD = if (smoothedBoxFocusD.isFinite()) {
            smoothedBoxFocusD * 0.70 + clamped * 0.30
        } else clamped
        lastBoxFocusDiopters = smoothedBoxFocusD.toFloat()
        lastBoxFocusDiopters
    } else {
        lastBoxFocusDiopters = Float.NaN
        Float.NaN
    }
    boxAfListener?.invoke(upd.boxNormCx, upd.boxNormCy, upd.boxNormHalfW, upd.boxNormHalfH, targetD)
}

/**
 * Straight-line break Live Laser AF: detects where a scanned object protrudes off the flat
 * background laser line (works anywhere on screen regardless of phone tilt), focuses directly
 * onto that object break, and applies a brief hold delay on sudden large depth jumps.
 */
internal fun FrameProcessor.updateLiveLaserAf(
    spotReading: LaserAfSpotTracker.SpotReading?,
    worldPose: RigidPose? = null,
) {
    val nowMs = android.os.SystemClock.elapsedRealtime()
    val targetD = laserAfTracker.update(
        reading = spotReading,
        nowMs = nowMs,
        scanning = recordingActive,
        worldPose = worldPose,
    ) { rawD ->
        clampAfDiopters(rawD)
    }
    if (!targetD.isFinite() || targetD <= 0.2f) return
    lastLaserFocusDiopters = targetD
    smoothedLiveLaserD = targetD.toDouble()
    if (liveLaserAfEnabled) {
        liveLaserAfListener?.invoke(targetD)
    }
}

/** Detects all distinct depths on the live laser line, drives focus sweep only when multi-depth, and applies dynamic DOF sharpness gate. */
internal fun FrameProcessor.runFocusSweepPass(
    out: FrameResult,
    timestampNs: Long,
    haveVioTwist: Boolean,
    worldPose: RigidPose? = null,
) {
    var camOff = -1
    var camCount = 0
    out.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
            camOff = offset
            camCount = count
        }
    }
    var sliceCount = camCount
    val slice = if (focusSweep.enabled && camOff >= 0 && camCount > 0) {
        val need = camCount * 3
        if (focusSweepPtsScratch.size < need) {
            focusSweepPtsScratch = FloatArray(maxOf(need, 4096 * 3))
        }
        val activeBox = if (laserBoxMarker.active) null else targetTracker.anchor
        val activeTbl = if (laserBoxMarker.active) null else preScanTableSurface
        if (worldPose != null && activeBox != null && activeTbl != null) {
            // Filter Focus Sweep depth-binning to foreground object points (re-anchored above table
            // inside 3D Box) so Focus Sweep never wastes cycles sweeping across the bare table,
            // while leaving raw recorded scan points 100% untouched!
            val r = worldPose.r
            val t = worldPose.t
            val hRaw = DoubleArray(camCount)
            val tblScratch = DoubleArray(camCount)
            var tblN = 0
            for (i in 0 until camCount) {
                val base = camOff + i * 3
                val dx = out.data[base] * 0.001 - t[0]
                val dy = out.data[base + 1] * 0.001 - t[1]
                val dz = out.data[base + 2] * 0.001 - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                val h = activeTbl.planeHeightMeters(wx, wy, wz)
                hRaw[i] = h
                if (kotlin.math.abs(h) <= 0.012) tblScratch[tblN++] = h
            }
            val hFloor = if (tblN >= 25) {
                tblScratch.sort(0, tblN)
                tblScratch[((tblN - 1) * 35) / 100]
            } else 0.0
            val cYaw = if (activeBox.yawRad != 0.0) kotlin.math.cos(activeBox.yawRad) else 1.0
            val sYaw = if (activeBox.yawRad != 0.0) kotlin.math.sin(activeBox.yawRad) else 0.0
            val hxLim = activeBox.halfX + 0.005
            val hyLim = activeBox.halfY + 0.005
            val hzLim = activeBox.halfZ + 0.010
            var fgW = 0
            for (i in 0 until camCount) {
                if (hRaw[i] - hFloor < LaserAfSpotTracker.FOREGROUND_HEIGHT_MIN_M) continue
                val base = camOff + i * 3
                val dx = out.data[base] * 0.001 - t[0]
                val dy = out.data[base + 1] * 0.001 - t[1]
                val dz = out.data[base + 2] * 0.001 - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                if (kotlin.math.abs(wz - activeBox.wz) > hzLim) continue
                val bx = wx - activeBox.wx
                val by = wy - activeBox.wy
                val lx = cYaw * bx + sYaw * by
                val ly = -sYaw * bx + cYaw * by
                if (kotlin.math.abs(lx) <= hxLim && kotlin.math.abs(ly) <= hyLim) {
                    focusSweepPtsScratch[fgW * 3] = out.data[base]
                    focusSweepPtsScratch[fgW * 3 + 1] = out.data[base + 1]
                    focusSweepPtsScratch[fgW * 3 + 2] = out.data[base + 2]
                    fgW++
                }
            }
            if (fgW >= 6) {
                sliceCount = fgW
                focusSweepPtsScratch
            } else {
                // Off-object on bare table: pass 0 pts so Focus Sweep stays calmly idle on last bins
                sliceCount = 0
                null
            }
        } else {
            System.arraycopy(out.data, camOff, focusSweepPtsScratch, 0, need)
            focusSweepPtsScratch
        }
    } else null
    val actualD = actualFocusDioptersProvider?.invoke(timestampNs) ?: Float.NaN
    val handSpeed = if (haveVioTwist && frameVelCam.all(Double::isFinite)) {
        kotlin.math.sqrt(
            frameVelCam[0] * frameVelCam[0] +
                frameVelCam[1] * frameVelCam[1] +
                frameVelCam[2] * frameVelCam[2],
        )
    } else Double.NaN
    val handOmega = if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
        kotlin.math.sqrt(
            frameOmegaCam[0] * frameOmegaCam[0] +
                frameOmegaCam[1] * frameOmegaCam[1] +
                frameOmegaCam[2] * frameOmegaCam[2],
        )
    } else Double.NaN
    val st = focusSweep.update(
        nowNs = timestampNs,
        laserCamMm = slice,
        laserCount = sliceCount,
        maxDiopters = maxFocusDiopters,
        actualLensDiopters = actualD,
        handSpeedMps = handSpeed,
        handOmegaRadps = handOmega,
    )
    focusSweepListener?.invoke(st)
    if (st.sweeping && camOff >= 0 && camCount > 0) {
        val needed = camCount * 3
        if (laserClipScratch.size < needed) {
            laserClipScratch = FloatArray(needed)
        }
        val kept = focusSweep.filterSharpLaserPointsMm(out.data, camOff, camCount, laserClipScratch)
        if (kept in 0 until camCount) {
            StereoLaserTriangulator.replaceLaserCamInResult(out, laserClipScratch, kept)
        }
    }
}

// Kalibr live_intrinsics_uw.json supplies calibrated Ultrawide intrinsics directly (CREStereo disabled).
internal fun FrameProcessor.activeUwFocalScale(): Double = 1.0

/** Projects Wide camera-frame 3D laser points (mm) into Ultrawide pixel coordinates to mask UW VIO features. */
/**
 * Synthesize 24 camera-frame 3D points (mm) along the active laser plane `nx*x + ny*y + nz*z = dPos`
 * at the scene's working depth `zRefMm` (and `zRefMm + 110 mm` background desk depth) so VIO keeps
 * background desk/wall laser stripes masked even when 3D-Box ROI skips pixels outside the box.
 */
internal fun FrameProcessor.synthesizeLaserPlaneCamPoints(
    nx: Double,
    ny: Double,
    nz: Double,
    dPos: Double,
    zRefMm: Double,
): FloatArray? {
    val vertical = kotlin.math.abs(nx) >= kotlin.math.abs(ny)
    val denomAxis = if (vertical) nx else ny
    if (!denomAxis.isFinite() || kotlin.math.abs(denomAxis) < 0.15) return null
    val depths = doubleArrayOf(zRefMm, (zRefMm + 110.0).coerceAtMost(1200.0))
    val steps = 12
    val out = FloatArray(depths.size * steps * 3)
    var w = 0
    for (z in depths) {
        for (i in 0 until steps) {
            val frac = -0.75 + 1.50 * (i.toDouble() / (steps - 1))
            val xn: Double
            val yn: Double
            if (vertical) {
                yn = frac * 0.85
                xn = (dPos / z - nz - ny * yn) / nx
            } else {
                xn = frac
                yn = (dPos / z - nz - nx * xn) / ny
            }
            if (xn.isFinite() && yn.isFinite() && kotlin.math.abs(xn) < 1.6 && kotlin.math.abs(yn) < 1.4) {
                out[w++] = (xn * z).toFloat()
                out[w++] = (yn * z).toFloat()
                out[w++] = z.toFloat()
            }
        }
    }
    return if (w >= 9) (if (w == out.size) out else out.copyOf(w)) else null
}

internal fun FrameProcessor.projectLaserCamToUwPixels(
    camMm: FloatArray,
    count: Int,
    rig: StereoCameraRig,
    uwW: Int,
    uwH: Int,
    useHighResNative: Boolean = false,
): FloatArray {
    val g = rig.uwInfo.guess ?: return FloatArray(0)
    if (g.width <= 1.0 || g.height <= 1.0) return FloatArray(0)
    val uwScale = activeUwFocalScale()
    val uwScaled = VioRunner.scaleIntrinsicsWithCrop(
        g.fx, g.fy, g.cx, g.cy,
        g.width, g.height,
        uwW.toDouble(), uwH.toDouble(),
        crop = uwStreamCrop,
    )
    val fx = uwScaled[0] * uwScale
    val fy = uwScaled[1] * uwScale
    val cx = uwScaled[2]
    val cy = uwScaled[3]
    val t = rig.tUwFromWide
    val tx = t[3] * 1000.0; val ty = t[7] * 1000.0; val tz = t[11] * 1000.0
    val k1 = g.dist.getOrElse(0) { 0.0 }
    val k2 = g.dist.getOrElse(1) { 0.0 }
    val p1 = g.dist.getOrElse(2) { 0.0 }
    val p2 = g.dist.getOrElse(3) { 0.0 }
    val k3 = g.dist.getOrElse(4) { 0.0 }
    val hasDist = k1 != 0.0 || k2 != 0.0 || p1 != 0.0 || p2 != 0.0 || k3 != 0.0
    val step = if (count > 360) 2 else 1
    val out = FloatArray(((count + step - 1) / step) * 2)
    // High-resolution (> 2048, e.g. 4000x3000) native C++ fast path; <= 2048 stays on
    // the confirmed Kotlin implementation unchanged.
    if (useHighResNative && count > 0 && runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
        try {
            val wNative = NativeLib.nativeProjectLaserCamToUwPixels(
                camMm, count, t,
                fx, fy, cx, cy,
                k1, k2, p1, p2, k3,
                uwW, uwH, step,
                out,
            )
            return if (wNative == out.size) out else out.copyOf(wNative)
        } catch (_: UnsatisfiedLinkError) {
            // Fall through to Kotlin path if JNI symbol is unavailable (e.g. JVM unit tests).
        }
    }
    var w = 0
    var i = 0
    while (i < count) {
        val x = camMm[i * 3].toDouble()
        val y = camMm[i * 3 + 1].toDouble()
        val z = camMm[i * 3 + 2].toDouble()
        val uz = t[8] * x + t[9] * y + t[10] * z + tz
        if (uz.isFinite() && uz > 20.0) {
            val ux = t[0] * x + t[1] * y + t[2] * z + tx
            val uy = t[4] * x + t[5] * y + t[6] * z + ty
            val xn = ux / uz
            val yn = uy / uz
            val xd: Double
            val yd: Double
            var distOk = true
            if (hasDist) {
                val r2 = xn * xn + yn * yn
                if (r2 > 9.0) {
                    distOk = false
                    xd = 0.0; yd = 0.0
                } else {
                    val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                    if (!radial.isFinite() || radial <= 0.1) {
                        distOk = false
                        xd = 0.0; yd = 0.0
                    } else {
                        xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                        yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                    }
                }
            } else {
                xd = xn
                yd = yn
            }
            if (distOk) {
                val u = fx * xd + cx
                val v = fy * yd + cy
                if (u.isFinite() && v.isFinite() && u >= 0.0 && u < uwW && v >= 0.0 && v < uwH) {
                    out[w++] = u.toFloat()
                    out[w++] = v.toFloat()
                }
            }
        }
        i += step
    }
    return if (w == out.size) out else out.copyOf(w)
}

internal fun FrameProcessor.extractWorldLaserMeters(r: FrameResult, pose: RigidPose): FloatArray? {
    if (runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
        var camCount = 0
        r.forEachLayer { kind, stride, count, _ ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camCount == 0) {
                camCount = count
            }
        }
        if (camCount <= 0) return null
        val nativePts = runCatching {
            val buf = FloatArray(camCount * 3)
            val kept = NativeLib.nativeProjectLaserWorldAndFeedDrift(
                handle = 0L,
                frameData = r.data,
                frameLength = r.length,
                camOffset = -1,
                camCount = 0,
                clipMinMm = 0f,
                clipMaxMm = 0f,
                poseR9 = pose.r,
                poseT3 = pose.t,
                timestampNs = 0L,
                scanBox7 = null,
                feedDrift = false,
                outWorldMeters = buf,
                outMetrics9 = null,
            )
            if (kept > 0) (if (kept * 3 == buf.size) buf else buf.copyOf(kept * 3)) else FloatArray(0)
        }.getOrNull()
        if (nativePts != null) return nativePts.takeIf { it.size >= 3 }
    }
    var out: FloatArray? = null
    r.forEachLayer { kind, stride, count, offset ->
        if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
            val pts = FloatArray(count * 3)
            var w = 0
            for (i in 0 until count) {
                val lx = r.data[offset + i * 3] / 1000.0
                val ly = r.data[offset + i * 3 + 1] / 1000.0
                val lz = r.data[offset + i * 3 + 2] / 1000.0
                if (!lx.isFinite() || !ly.isFinite() || !lz.isFinite() || lz <= 0.04 || lz > 4.0) continue
                val wp = pose.cameraToWorld(lx, ly, lz)
                pts[w++] = wp[0].toFloat()
                pts[w++] = wp[1].toFloat()
                pts[w++] = wp[2].toFloat()
            }
            if (w >= 3) out = if (w == pts.size) pts else pts.copyOf(w)
        }
    }
    return out
}
