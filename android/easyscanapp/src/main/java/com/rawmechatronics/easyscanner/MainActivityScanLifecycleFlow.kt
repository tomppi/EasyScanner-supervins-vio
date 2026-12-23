package com.rawmechatronics.easyscanner

import android.Manifest
import android.content.ContentValues
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraManager
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import android.view.Gravity
import android.view.TextureView
import android.graphics.Bitmap
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.constraintlayout.widget.ConstraintLayout
import androidx.core.content.ContextCompat
import androidx.preference.PreferenceManager
import com.rawmechatronics.easyscanner.FrameResult.Calib
import com.rawmechatronics.easyscanner.FrameResult.Ev
import com.rawmechatronics.easyscanner.FrameResult.H
import com.rawmechatronics.easyscanner.FrameResult.Photo
import com.rawmechatronics.easyscanner.databinding.ActivityMainBinding
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.roundToInt

import android.content.Context.MODE_PRIVATE
import com.rawmechatronics.easyscanner.MainActivity.Mode
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG
import com.rawmechatronics.easyscanner.MainActivity.Companion.VIO_WARMUP_SETTLE_MS

/** A still is back (still thread): route to active Splat / Fusion HD still session or Rust core photo session. */
internal fun MainActivity.onStill(s: Still) {
    val activeStill = splatSession ?: fusionStillSession
    if (activeStill != null) {
        val isManual = if (s.cameraIndex == 0) splatPendingManualStill.getAndSet(false) else false
        recordSplatOrFusionStill(activeStill, s, overridePose16 = null, overrideOmega = null, isManual = isManual)
        return
    }
    if (s.cameraIndex != 0) return
    val file = photoDir?.let { File(it, "photos/.pending_${s.timestampNs}.jpg") } ?: return
    try {
        file.writeBytes(s.jpeg)
    } catch (e: IOException) {
        main.post { onStillFailed("photo not written: ${e.message}", false) }
        return
    }
    val arg = JSONObject().put("file", file.absolutePath).put("ts", s.timestampNs)
        .put("w", s.width).put("h", s.height)
    processor.command(Cmd.PHOTO_ADD, arg.toString())
}

/**
 * Records a primary/secondary Splat or Fusion Pass 1 still (either Camera2 HD JPEG or 60 Hz
 * Lucky-Frame encoded JPEG) with blur rejection, exact timestamp pose/focus lookup, and
 * 3D dome/preview updates.
 */
internal fun MainActivity.recordSplatOrFusionStill(
    activeStill: SplatCaptureSession,
    rawStill: Still,
    overridePose16: DoubleArray?,
    overrideOmega: FloatArray?,
    isManual: Boolean,
) {
    synchronized(stillWriteLock) {
        if (activeStill !== splatSession && activeStill !== fusionStillSession && activeStill !== preScanPhotoSession) return
        if (activeStill.sessionDir.absolutePath in discardedSessionDirs) return
        try {
            val sharp = if (rawStill.cameraIndex == 0) {
                if (rawStill.sharpness.isFinite() && rawStill.sharpness > 0f) {
                    rawStill.sharpness
                } else {
                    SplatLuckyFrameSelector.computeJpegSharpness(rawStill.jpeg)
                }
            } else {
                Float.NaN
            }
            if (rawStill.cameraIndex == 0 && activeStill.shouldRejectForBlur(sharp, isManual = isManual)) {
                Log.i(
                    TAG,
                    "Splat Capture v2: skipped blurry frame (sharp=%.1f, src=%s, skipped=%d)".format(
                        Locale.US, sharp, rawStill.captureSource, activeStill.rejectedBlurryCount,
                    ),
                )
                main.post {
                    if (!isFinishing && !isDestroyed) renderWizard()
                }
                return
            }

            val queried = if (overridePose16 == null) processor.queryRecordedPoseAndOmegaAt(rawStill.timestampNs) else null
            val basePose16 = overridePose16?.takeIf { it.size == 16 }
                ?: queried?.first?.takeIf { it.size == 16 }
                ?: processor.lastVioPose16
            val baseOmega = overrideOmega?.takeIf { it.size == 3 && it.all(Float::isFinite) }
                ?: if (queried != null) queried.second.takeIf { it.size == 3 && it.all(Float::isFinite) } else processor.lastVioOmegaCam
            val focusD = when {
                rawStill.cameraIndex != 0 -> Float.NaN
                rawStill.focusDiopters.isFinite() && rawStill.focusDiopters >= 0f -> rawStill.focusDiopters
                else -> camera.focusDioptersAt(rawStill.timestampNs)
            }
            val smearPx = if (rawStill.pixelSmearPx.isFinite()) {
                rawStill.pixelSmearPx
            } else if (rawStill.cameraIndex == 0 && rawStill.exposureNs > 0L) {
                val poseObj = basePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
                val estSmear = SplatLuckyFrameSelector.computePixelSmearPx(
                    speedMS = processor.lastVioSpeedMS,
                    omegaDegS = processor.lastVioOmegaDegS,
                    exposureNs = rawStill.exposureNs,
                    focalPx = wideFocalPxForWidth(rawStill.width),
                    sceneDepthM = estimateSplatTargetDepthM(activeStill, poseObj, focusD),
                )
                if (estSmear.isFinite()) estSmear.toFloat() else Float.NaN
            } else {
                Float.NaN
            }
            val enrichedStill = if (sharp == rawStill.sharpness && smearPx == rawStill.pixelSmearPx && focusD == rawStill.focusDiopters) {
                rawStill
            } else {
                Still(
                    jpeg = rawStill.jpeg,
                    timestampNs = rawStill.timestampNs,
                    width = rawStill.width,
                    height = rawStill.height,
                    rollingShutterSkewNs = rawStill.rollingShutterSkewNs,
                    cameraIndex = rawStill.cameraIndex,
                    physicalId = rawStill.physicalId,
                    rigGroup = rawStill.rigGroup,
                    exposureNs = rawStill.exposureNs,
                    iso = rawStill.iso,
                    focusDiopters = focusD,
                    sharpness = sharp,
                    pixelSmearPx = smearPx,
                    aeLocked = rawStill.aeLocked,
                    captureSource = rawStill.captureSource,
                )
            }

            val rig = stereoRig
            val poseForStill = if (enrichedStill.cameraIndex == 1 && rig != null && basePose16 != null) {
                StereoCameraRig.transformPoseWideToUw(basePose16, rig.tUwFromWide)
            } else {
                basePose16
            }
            val omegaForStill = if (enrichedStill.cameraIndex == 1 && rig != null && baseOmega != null && baseOmega.size >= 3) {
                val t = rig.tUwFromWide
                floatArrayOf(
                    (t[0] * baseOmega[0] + t[1] * baseOmega[1] + t[2] * baseOmega[2]).toFloat(),
                    (t[4] * baseOmega[0] + t[5] * baseOmega[1] + t[6] * baseOmega[2]).toFloat(),
                    (t[8] * baseOmega[0] + t[9] * baseOmega[1] + t[10] * baseOmega[2]).toFloat(),
                )
            } else {
                baseOmega
            }
            val entry = activeStill.recordStill(
                enrichedStill,
                poseForStill,
                omegaForStill,
                stereoDepthEngine = null,
                focusDiopters = focusD,
            )
            if (enrichedStill.cameraIndex == 0) {
                val pose = basePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
                if (entry != null && pose != null) {
                    b.fusionPreviewView.pushFrame(null, null, pose, isKeyframe = true)
                }
                if (activeStill === splatSession) {
                    b.overlay.splatDomeGuide = activeStill.dome.snapshot()
                }
            }
            main.post {
                if (!isFinishing && !isDestroyed) {
                    updateFusionPreviewBadge()
                    renderWizard()
                }
            }
        } catch (e: IOException) {
            activeStill.onStillFailed()
            main.post { status("High-res still not written: ${e.message}") }
        }
    }
}

/**
 * A still did not happen: the core backs off (and stops the photos after a
 * few); when none is possible at all the session carries on without photos.
 */
internal fun MainActivity.onStillFailed(msg: String, fatal: Boolean) {
    val activeStill = splatSession ?: fusionStillSession
    if (activeStill != null) {
        activeStill.onStillFailed()
        status(msg)
        if (fatal) {
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            activeStill.paused = true
            renderWizard()
        }
        return
    }
    if (photoDir == null) return
    status(msg)
    if (fatal) {
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        processor.command(Cmd.PHOTOS_OFF, msg) { renderStatus() }
        camera.setStills(emptyList())
    } else {
        processor.command(Cmd.PHOTO_FAILED, msg) { renderStatus() }
    }
}

/** Start (a new session for the first start), pause or resume a Fusion or Laser-Only scan. */
internal fun MainActivity.toggleScan(laserOnly: Boolean = false) {
    val curVioDbg = vio
    Log.i(
        TAG,
        "toggleScan(laserOnly=$laserOnly): photoDir=${photoDir?.name} scanOpening=$scanOpening " +
            "scanOn=$scanOn recActive=${processor.recordingActive} userPaused=$userPausedScan " +
            "rangePaused=$rangePausedByApp tagMode=${tagTracker.mode} " +
            "vioInit=${curVioDbg?.initialized} vioWarm=${curVioDbg?.warmupDone} warmupAct=$warmupActive",
    )
    if (scanOpening) {
        Log.i(TAG, "toggleScan: ignored while scanOpening=true")
        return
    }
    if (photoDir != null && !userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive)) {
        userPausedScan = true
        rangePausedByApp = false
        processor.recordingActive = false
        syncGpuClockLock()
        fusionStillSession?.let {
            it.paused = true
            it.onStillFailed()
        }
        if (splatSession == null) clearActiveSplatCapturePipeline()
        processor.command(Cmd.SCAN_STOP) { msg -> Log.i(TAG, "SCAN_STOP (pause) -> $msg") }
        renderWizard()
        return
    }
    // Clear any stale flags when starting a brand-new session (`photoDir == null`).
    if (photoDir == null) {
        userPausedScan = false
        rangePausedByApp = false
        processor.recordingActive = false
    }
    // Pure Tags-Only (Turntable) mode tracks 12 mm ArUco stickers without IMU / VIO warmup.
    // Hybrid VIO + Tags runs SuperVINS warmup AND fuses 12 mm tags alongside it.
    // Preserve any active 12 mm tag constellation if a Rough Mesh / 3D Box is already locked in it!
    val keepTagMap = processor.targetTracker.isLocked
    if (tagTracker.mode == TagTracker.Mode.TAGS_ONLY) {
        if (photoDir == null && !keepTagMap) tagTracker.reset()
        performScanStart(laserOnly = laserOnly)
        return
    }
    if (tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS && photoDir == null && !keepTagMap) {
        tagTracker.reset()
    }
    // every start needs the warm-up before the scan runs (re-create VIO if stopped after prior scan)
    val curVio = vio
    if (curVio == null || curVio.released) {
        pendingCaptureStep = if (laserOnly) Step.LASER_ONLY else Step.FUSION
        pendingScanStart = true
        status("Starting SuperVINS VIO…")
        ensureVio {
            if (!isFinishing && !isDestroyed && pendingScanStart) {
                if (vio?.tracking != true) toggleVioTracking() else startWarmup()
            }
        }
        return
    }
    val nowEl = android.os.SystemClock.elapsedRealtime()
    if (!curVio.warmupDone && curVio.initialized && curVio.initializedAtMs > 0L && (nowEl - curVio.initializedAtMs) >= VIO_WARMUP_SETTLE_MS) {
        curVio.warmupDone = true
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
    }
    if (!curVio.warmupDone) {
        pendingCaptureStep = if (laserOnly) Step.LASER_ONLY else Step.FUSION
        pendingScanStart = true
        if (!curVio.tracking) toggleVioTracking() else startWarmup()
        status("Warm up first: hold still, then move gently")
        return
    }
    performScanStart(laserOnly = laserOnly)
}

/** Seamlessly switches an active Fusion session between Pass 1 (clean Splat photos) and Pass 2 (60 Hz laser fill) with zero VIO/Tag reset. */
internal fun MainActivity.switchFusionPass(next: FusionPass) {
    if (photoDir == null || fusionPass == next) return
    cancelPendingAutoBox(updateUi = false)
    val inf = info ?: return
    fusionPass = next
    userPausedScan = false
    rangePausedByApp = false
    if (next == FusionPass.LASER_FILL) {
        fusionStillSession?.let {
            it.paused = true
            it.onStillFailed()
        }
        if (splatSession == null) clearActiveSplatCapturePipeline()
        camera.clearLiveLaserFocus()
        camera.setStills(emptyList())
        processor.resetRangeGate()
        processor.liveLaserDriftMonitor.reset()
        scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
        syncSplatCameraMode()
        processor.recordingActive = true
        syncGpuClockLock()
        processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
        status(
            if (laserEnabled()) "Pass 2/2: Turn laser ON and sweep gaps & edges (60 Hz capped AF)"
            else "Pass 2/2: Laser detection is OFF — tap Laser OFF pill to capture laser",
        )
    } else {
        if (scanOn) processor.command(Cmd.SCAN_STOP)
        usbLaserSwitch?.ensureOff()
        syncSplatCameraMode()
        val lucky = useLuckyFrameForSplat(inf)
        if (!lucky) {
            val sizes = selectedSplatStillSizes(inf)
            if (sizes.isNotEmpty()) camera.setStills(sizes)
        }
        if (splatLockPhotometryPref()) {
            camera.lockSplatPhotometry(
                maxShutterNs = splatMaxShutterUsPref() * 1000L,
                lockFocus = splatLockFocusPref(),
            ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
        }
        fusionStillSession?.let { fs ->
            fs.paused = false
            attachSplatCaptureHooks(fs, isFusionPass1 = true)
        }
        processor.recordingActive = true
        syncGpuClockLock()
        status("Pass 1/2: Turn laser OFF for clean HD Splat photos")
    }
    renderWizard()
}

internal fun MainActivity.performScanStart(laserOnly: Boolean = false) {
    if (scanOpening) {
        Log.i(TAG, "performScanStart(laserOnly=$laserOnly): ignored while scanOpening=true")
        return
    }
    Log.i(TAG, "performScanStart(laserOnly=$laserOnly): photoDir=${photoDir?.name} infoReady=${info != null} stereoRig=${stereoRig != null}")
    if (liveMesh.active) stopLiveMesh()
    if (!laserOnly && photoDir == null) {
        // Fresh Fusion session always starts in Pass 1 (clean laser-free Splat photos).
        fusionPass = FusionPass.PHOTOS
        usbLaserSwitch?.ensureOff()
    }
    if (!expert && !captureBoard && engineSkipBoard != true) {
        engineSkipBoard = true
        processor.setSkipBoard(true)
    }
    lastCaptureKind = if (laserOnly) Step.LASER_ONLY else Step.FUSION
    scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
    cancelPendingAutoBox(updateUi = false)
    val inf = info ?: run {
        Log.w(TAG, "performScanStart: camera info is null, aborting")
        return
    }
    if (photoDir != null) {
        userPausedScan = false
        rangePausedByApp = false
        processor.recordingActive = true
        syncGpuClockLock()
        if (!laserOnly) {
            syncSplatCameraMode()
            if (fusionPass == FusionPass.PHOTOS) {
                val lucky = useLuckyFrameForSplat(inf)
                if (!lucky) {
                    val sizes = selectedSplatStillSizes(inf)
                    if (sizes.isNotEmpty()) camera.setStills(sizes)
                }
                if (splatLockPhotometryPref()) {
                    camera.lockSplatPhotometry(
                        maxShutterNs = splatMaxShutterUsPref() * 1000L,
                        lockFocus = splatLockFocusPref(),
                    ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
                }
                fusionStillSession?.let { fs ->
                    fs.paused = false
                    attachSplatCaptureHooks(fs, isFusionPass1 = true)
                }
            } else {
                camera.setStills(emptyList())
                fusionStillSession?.paused = true
                if (splatSession == null) clearActiveSplatCapturePipeline()
            }
        }
        if (laserOnly || fusionPass == FusionPass.LASER_FILL) {
            val scanArg = if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null
            processor.command(Cmd.SCAN_START, scanArg) { msg ->
                Log.i(TAG, "SCAN_START(resume, arg=$scanArg) -> $msg")
            }
        } else if (scanOn) {
            processor.command(Cmd.SCAN_STOP)
        }
        renderWizard()
        return
    }
    val carriedPhotos = preScanPhotoSession?.takeIf { it.savedCount > 0 }
    val metaKind = if (carriedPhotos != null || !laserOnly) "fusion_hd_scan" else "laser_only_scan"
    // Reset the virtual-anchor & persistent point map on cold starts — EXCEPT when a
    // Rough Mesh / 3D Scan Box is locked OR the user ran a Pre-Scan VIO pass so every
    // memorized 3D landmark & keyframe carries seamlessly into the laser scan from Frame 1!
    val keepPreScan = VioRunner.shouldPreservePreScanMemory(
        targetBoxLocked = processor.targetTracker.isLocked,
        loopAnchorCount = vio?.loopAnchorCount ?: 0,
        preScanVioActive = preScanVioActive,
        hasPreScanPhotos = carriedPhotos != null,
    )
    if (!keepPreScan) {
        vio?.resetLoopMap()
        clearPreScanPhotos(deleteFiles = true)
        activeFusionPhotos = null
    } else {
        val v = vio
        Log.i(
            TAG,
            "Preserving pre-scan VIO context on $metaKind start: " +
                "boxLocked=${processor.targetTracker.isLocked} " +
                "kfs=${v?.loopAnchorCount ?: 0} loops=${v?.loopClosureCount ?: 0} " +
                "preScanPhotos=${carriedPhotos?.savedCount ?: 0}",
        )
        // Keep staged Pre-Scan JPEGs intact on disk and detach the photo-capture hook before laser starts.
        if (carriedPhotos != null) {
            clearPreScanPhotos(deleteFiles = false)
            activeFusionPhotos = carriedPhotos
        } else {
            clearPreScanPhotos(deleteFiles = true)
            activeFusionPhotos = null
        }
        val phTag = if (carriedPhotos != null) " · ${carriedPhotos.savedCount} HD photos" else ""
        status("Starting scan (${v?.loopAnchorCount ?: 0} KFs$phTag)")
    }
    preScanVioActive = false
    processor.preScanVioActive = false
    syncSplatCameraMode()
    syncVioPointsAndPreScanUi()
    startPhotos(photos = false, fresh = true, imageEveryN = 0, metaKind = metaKind) {
        processor.resetRangeGate()
        processor.liveLaserDriftMonitor.reset()
        userPausedScan = false
        rangePausedByApp = false
        processor.recordingActive = true
        syncGpuClockLock()
        scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
        if (stereoRig != null && stereoDepth.enabled) {
            if (!laserOnly) {
                stereoDepth.resetSeedCloud()
                processor.stereoAccumulateSeedCloud = true
            }
        }
        if (!laserOnly) {
            fusionPass = FusionPass.PHOTOS
            syncSplatCameraMode()
            val dir = photoDir
            val lucky = useLuckyFrameForSplat(inf)
            val stillSizes = if (lucky) emptyList() else selectedSplatStillSizes(inf)
            if (dir != null && (lucky || stillSizes.isNotEmpty())) {
                val fs = SplatCaptureSession(dir, maxPhotos = splatMaxPhotosPref())
                processor.targetTracker.anchor?.let { a -> fs.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
                fusionStillSession = fs
                if (!lucky && stillSizes.isNotEmpty()) camera.setStills(stillSizes)
                if (splatLockPhotometryPref()) {
                    camera.lockSplatPhotometry(
                        maxShutterNs = splatMaxShutterUsPref() * 1000L,
                        lockFocus = splatLockFocusPref(),
                    ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
                }
                attachSplatCaptureHooks(fs, isFusionPass1 = true)
                status("Pass 1/2: Turn laser OFF — capture clean 360° Splat photos")
            } else {
                Log.w(TAG, "Fusion start: no supported JPEG still sizes for camera ${inf.id}")
                Toast.makeText(this, "No high-res photo resolution available for Fusion Pass 1", Toast.LENGTH_LONG).show()
                processor.recordingActive = false
                endPhotos()
                processor.command(Cmd.PHOTOS_STOP)
                renderWizard()
                return@startPhotos
            }
        }
        setFusionPreviewVisible(true, reset = true)
        if (laserOnly) {
            val scanArg = if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null
            processor.command(Cmd.SCAN_START, scanArg) { msg ->
                Log.i(TAG, "SCAN_START(fresh, arg=$scanArg) -> $msg")
            }
        }
        renderWizard()
    }
}

internal fun MainActivity.attachFusionStillAutoCaptureHook() {
    fusionStillSession?.let { attachSplatCaptureHooks(it, isFusionPass1 = true) }
}

/** Close a Fusion session (the core stops the scan and writes its clouds) and copy it to Download. */
internal fun MainActivity.finishScan() {
    val dir = photoDir ?: return
    lastCaptureKind = Step.FUSION
    laserOnlyExportResult = null
    fusionReadyDir = null
    userPausedScan = false
    rangePausedByApp = false
    processor.recordingActive = false
    syncGpuClockLock()
    processor.stereoAccumulateSeedCloud = false
    val hasSeedCloud = stereoDepth.seedCloudSize() > 0
    val fs = fusionStillSession
    val camId = info?.id ?: "0"
    val savedFilesDir = filesDir
    val focusModelSnap = processor.focusIntrinsicsModel
    val stNow = settings ?: AppSettings.load(this)
    val useCnnPost = stNow.laserCnnPostProcess
    val usedBoardPlane = processor.usingCalibratedPlane
    val preserveScaleForBoardFree = !usedBoardPlane && (stereoRig?.hasProtectedBaseline == true)
    val activeMarkerMm = if (isTagTrackerReady && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
    val activeTrackMode = if (isTagTrackerReady) tagTracker.mode.prefValue else "off"
    val allowVioLoopPolish = (!isTagTrackerReady || tagTracker.mode == TagTracker.Mode.OFF) &&
        stNow.vioLoopClosure
    val wideToVioTdShiftSec = if (vio?.stereoVioCamera != null) -(vio?.stereoUwMinusWideTdSec ?: 0.0) else 0.0
    val vioDeltas = if (allowVioLoopPolish) vio?.exportPoseGraphDeltas() else null
    val vioEvents = if (allowVioLoopPolish) vio?.exportLoopEventsJson() else null
    val vioDiag = if (allowVioLoopPolish) vio?.exportLoopDiagJson() else null
    val vioTrace = if (allowVioLoopPolish) vio?.exportLoopTraceBytes() else null
    val vioLoops = if (allowVioLoopPolish) (vio?.loopClosureCount ?: 0) else 0
    val vioAnchors = if (allowVioLoopPolish) (vio?.loopAnchorCount ?: 0) else 0
    val globalBaSnap = if (allowVioLoopPolish) (vio?.snapshotGlobalVisualBa() ?: 0L) else 0L
    // Fusion capture is finished — tear down VIO immediately so Done screen uses zero NPU/CPU/IMU.
    stopVioAfterFinishedScan()
    val recFlushed = endPhotos()
    processor.command(Cmd.PHOTOS_STOP) {
        Thread({
            try {
                recFlushed?.let { runCatching { it.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
                if (hasSeedCloud) {
                    runCatching { stereoDepth.exportSeedCloudPly(File(dir, "stereo_init.ply")) }
                }
                runCatching {
                    val fcFile = File(savedFilesDir, FocusIntrinsicsModel.FILE_NAME)
                    if (fcFile.isFile) fcFile.copyTo(File(dir, FocusIntrinsicsModel.FILE_NAME), overwrite = true)
                }
                if (fs != null && fs.savedCount > 0) {
                    val liveIntr = runCatching {
                        val f = File(savedFilesDir, "live_intrinsics.json")
                        if (f.isFile) f.readText() else null
                    }.getOrNull()
                    val camSpecs = buildSplatCameraSpecs(fs, liveIntr)
                    runCatching {
                        fs.writeManifest(
                            camId,
                            liveIntr,
                            mode = "fused",
                            markerSizeMm = activeMarkerMm,
                            trackingMode = activeTrackMode,
                            cameras = camSpecs,
                            focusModel = focusModelSnap,
                        )
                    }
                }
                // 1. Run full-res HTP NPU Laser CNN FIRST when enabled so both Upgrade #1 (Full-Scan
                //    Laser Depth BA) and Upgrade #2 (Cross-Sweep Laser P2Pl) use specular-free stripes.
                val cnnReport = if (useCnnPost && File(dir, LaserCnnPostProcessor.INPUT_IMG_DIR_NAME).isDirectory) {
                    runCatching {
                        LaserCnnPostProcessor.refineSession(applicationContext, dir) { done, total, backend ->
                            runOnUiThread {
                                if (!isFinishing && !isDestroyed && exporting == dir) {
                                    copyNote = "Full-res CNN ($backend): $done / $total frames…"
                                    renderWizard()
                                }
                            }
                        }
                    }.getOrNull()
                } else null
                // 2. Post-Scan HTP FP16 Global BA + Upgrade #1 (Full-Scan 640x480 Laser Depth Coupling).
                val globalBaRes = if (globalBaSnap != 0L) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = "Running GPU FP32 896×672 6-DoF Global BA + Full-Scan Laser Depth…"
                            renderWizard()
                        }
                    }
                    VioRunner.solveGlobalVisualBaSnapshot(
                        globalBaSnap,
                        outBaPointsPlyPath = File(dir, "ba_object_points.ply").absolutePath,
                        sessionDirPath = dir.absolutePath,
                        wideToVioTdShiftSec = wideToVioTdShiftSec,
                        preferCnnLaser = useCnnPost,
                        preserveVisualScaleForLaser = preserveScaleForBoardFree,
                    )
                } else null
                val vioPolish = if (allowVioLoopPolish) {
                    runCatching {
                        VioLoopTrajectoryPolisher.polishSession(
                            dir, vioDeltas, vioLoops, vioAnchors, vioEvents, vioDiag, vioTrace,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            packedDeltas6DoF = globalBaRes?.deltas6DoF,
                            globalBaSummary = globalBaRes?.summary,
                            globalBaJson = globalBaRes?.jsonReport,
                        )
                    }.getOrNull()
                } else null
                // 3. Upgrade #2: 2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane 6-DoF Polish.
                val p2plRes = if (allowVioLoopPolish && File(dir, "laser").isDirectory) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = "Running 2-stage cross-sweep laser P2Pl alignment…"
                            renderWizard()
                        }
                    }
                    VioRunner.refineLaserCrossSweepP2Pl(
                        sessionDirPath = dir.absolutePath,
                        preferCnnLaser = useCnnPost,
                        wideToVioTdShiftSec = wideToVioTdShiftSec,
                    )
                } else null
                val p2plApplied = if (p2plRes != null) {
                    runCatching {
                        VioLoopTrajectoryPolisher.applyLaserP2PlDeltas(
                            dir,
                            packedDeltas6DoF = p2plRes.deltas6DoF,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            laserP2PlJson = p2plRes.jsonReport,
                            laserP2PlSummary = p2plRes.summary,
                        )
                    }.getOrDefault(false)
                } else false
                val extraNote = buildString {
                    if (vioPolish != null) append("\n").append(vioPolish.summary())
                    if (p2plApplied && !p2plRes?.summary.isNullOrBlank()) {
                        append("\n").append(p2plRes.summary)
                    }
                    if (cnnReport != null && cnnReport.processedFrames > 0) {
                        append("\nLaser CNN (${cnnReport.backend}): kept ${cnnReport.keptPoints}/${cnnReport.inputPoints} pts")
                    }
                }
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == dir) {
                        fusionReadyDir = dir
                        renderWizard()
                    }
                    exportSession(dir, extraNote)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "finishScan background failure", t)
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == dir) {
                        copyNote = getString(R.string.done_failed, t.message ?: t.javaClass.simpleName, dir.absolutePath)
                        renderWizard()
                    }
                    resumeViewfinderAfterBackgroundWork(dir)
                }
            }
        }, "es-fusion-finish").start()
    }
    copied = null
    exporting = dir
    freezeViewfinderForBackgroundWork(dir)
    syncSplatCameraMode()
    copyNote = if (allowVioLoopPolish && vioLoops > 0) {
        "Applying $vioLoops VIO LightGlue loop closure(s) & saving session…"
    } else {
        getString(R.string.done_saving)
    }
    wizard.finished()
}

internal fun MainActivity.vioLoopLabel(v: VioRunner, base: String): String {
    if (!v.loopClosureEnabled) return base
    val anchors = v.loopAnchorCount
    val loops = v.loopClosureCount
    return when {
        loops > 0 -> "$base · ${anchors}VA · ${loops} loop${if (loops == 1) "" else "s"}"
        anchors > 0 -> "$base · ${anchors}VA"
        else -> base
    }
}

/**
 * Close the unified Fusion session: migrates any clean 1920x1440 Pre-Scan photos into the
 * session directory, runs HTP NPU CNN + FP16 Global BA + Laser Depth + 2-Stage Cross-Sweep
 * Laser P2Pl across BOTH photos and laser sweeps, exports instant metric PLY + CloudView +
 * 0.5 mm STL, and enables 1-tap `Fuse & Mesh` when >= 3 Pre-Scan photos were captured.
 */
internal fun MainActivity.finishLaserOnlyScan() {
    val dir = photoDir ?: return
    lastCaptureKind = Step.FUSION
    laserOnlyExportResult = null
    fusionReadyDir = null
    userPausedScan = false
    rangePausedByApp = false
    processor.recordingActive = false
    syncGpuClockLock()
    val carriedPhotos = activeFusionPhotos
    activeFusionPhotos = null
    val camId = info?.id ?: "0"
    val savedFilesDir = filesDir
    val focusModelSnap = processor.focusIntrinsicsModel
    val activeMarkerMm = if (isTagTrackerReady && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
    val activeTrackMode = if (isTagTrackerReady) tagTracker.mode.prefValue else "off"
    val stNow = settings ?: AppSettings.load(this)
    val usedBoardPlane = processor.usingCalibratedPlane
    val preserveScaleForBoardFree = !usedBoardPlane && (stereoRig?.hasProtectedBaseline == true)
    val allowVioLoopPolish = (!isTagTrackerReady || tagTracker.mode == TagTracker.Mode.OFF) &&
        stNow.vioLoopClosure
    val useLoopClosure = stNow.laserLoopClosure && allowVioLoopPolish
    val wideToVioTdShiftSec = if (vio?.stereoVioCamera != null) -(vio?.stereoUwMinusWideTdSec ?: 0.0) else 0.0
    val wideLongSideAtExport = analysisSize?.let { maxOf(it.width, it.height) } ?: stNow.maxLongSide
    val targetStlVoxelMm = stNow.resolvedLaserStlVoxelMm(wideLongSideAtExport)
    val useCnnPost = stNow.laserCnnPostProcess
    val usePostBaPlaneRefine = stNow.postBaPlaneRefine
    val vioDeltas = if (allowVioLoopPolish) vio?.exportPoseGraphDeltas() else null
    val vioEvents = if (allowVioLoopPolish) vio?.exportLoopEventsJson() else null
    val vioDiag = if (allowVioLoopPolish) vio?.exportLoopDiagJson() else null
    val vioTrace = if (allowVioLoopPolish) vio?.exportLoopTraceBytes() else null
    val vioLoops = if (allowVioLoopPolish) (vio?.loopClosureCount ?: 0) else 0
    val vioAnchors = if (allowVioLoopPolish) (vio?.loopAnchorCount ?: 0) else 0
    val globalBaSnap = if (allowVioLoopPolish) (vio?.snapshotGlobalVisualBa() ?: 0L) else 0L
    // Scan is finished — tear down VIO immediately to free NPU/CPU/IMU resources.
    stopVioAfterFinishedScan()
    val recFlushed = endPhotos()
    processor.command(Cmd.PHOTOS_STOP) {
        Thread({
            try {
                recFlushed?.let { runCatching { it.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
                // Flush any last queued Pre-Scan Lucky-Frame JPEG encode before migrating files.
                if (carriedPhotos != null) {
                    val luckyLatch = java.util.concurrent.CountDownLatch(1)
                    runCatching { splatLuckyExecutor.execute { luckyLatch.countDown() } }
                        .onFailure { luckyLatch.countDown() }
                    runCatching { luckyLatch.await(4, java.util.concurrent.TimeUnit.SECONDS) }
                }
                runCatching {
                    val fcFile = File(savedFilesDir, FocusIntrinsicsModel.FILE_NAME)
                    if (fcFile.isFile) fcFile.copyTo(File(dir, FocusIntrinsicsModel.FILE_NAME), overwrite = true)
                }
                val migratedPhotoCount = if (carriedPhotos != null && carriedPhotos.savedCount > 0) {
                    val liveIntr = runCatching {
                        val f = File(savedFilesDir, "live_intrinsics.json")
                        if (f.isFile) f.readText() else null
                    }.getOrNull()
                    val camSpecs = buildSplatCameraSpecs(carriedPhotos, liveIntr)
                    runCatching {
                        carriedPhotos.migratePhotosAndWriteManifest(
                            targetDir = dir,
                            cameraId = camId,
                            calibratedIntrinsicsJson = liveIntr,
                            mode = "fused",
                            markerSizeMm = activeMarkerMm,
                            trackingMode = activeTrackMode,
                            cameras = camSpecs,
                            focusModel = focusModelSnap,
                        )
                        carriedPhotos.savedCount
                    }.getOrDefault(0)
                } else {
                    carriedPhotos?.let { runCatching { it.sessionDir.deleteRecursively() } }
                    0
                }
                // 1. Run full-res HTP NPU Laser CNN FIRST when enabled so both Upgrade #1 (Full-Scan
                //    Laser Depth BA) and Upgrade #2 (Cross-Sweep Laser P2Pl) use specular-free stripes.
                val preCnnReport = if (useCnnPost && File(dir, LaserCnnPostProcessor.INPUT_IMG_DIR_NAME).isDirectory) {
                    runCatching {
                        LaserCnnPostProcessor.refineSession(applicationContext, dir) { done, total, backend ->
                            runOnUiThread {
                                if (!isFinishing && !isDestroyed && exporting == dir) {
                                    copyNote = "Full-res CNN ($backend): $done / $total frames…"
                                    renderWizard()
                                }
                            }
                        }
                    }.getOrNull()
                } else null
                // 2. Post-Scan GPU FP32 896x672 Global BA + Upgrade #1 (Full-Scan 640x480 Laser Depth Coupling).
                val globalBaRes = if (globalBaSnap != 0L) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = "Running GPU FP32 896×672 6-DoF Global BA + Full-Scan Laser Depth…"
                            renderWizard()
                        }
                    }
                    VioRunner.solveGlobalVisualBaSnapshot(
                        globalBaSnap,
                        outBaPointsPlyPath = File(dir, "ba_object_points.ply").absolutePath,
                        sessionDirPath = dir.absolutePath,
                        wideToVioTdShiftSec = wideToVioTdShiftSec,
                        preferCnnLaser = useCnnPost,
                        preserveVisualScaleForLaser = preserveScaleForBoardFree,
                    )
                } else null
                val vioPolish = if (allowVioLoopPolish) {
                    runCatching {
                        VioLoopTrajectoryPolisher.polishSession(
                            dir, vioDeltas, vioLoops, vioAnchors, vioEvents, vioDiag, vioTrace,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            packedDeltas6DoF = globalBaRes?.deltas6DoF,
                            globalBaSummary = globalBaRes?.summary,
                            globalBaJson = globalBaRes?.jsonReport,
                        )
                    }.getOrNull()
                } else null
                val globalBaOk = (globalBaRes?.accepted == true) || (vioPolish?.usedGlobal6DoFBa == true)
                // 2b. Session-only Post-BA 3-DoF rigid laser plane refinement BEFORE Cross-Sweep P2Pl
                //     so any small rig/diode shift is removed cleanly before P2Pl optimizes camera poses!
                val postBaPlaneRef = if (usePostBaPlaneRefine && globalBaOk && File(dir, "laser").isDirectory) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = "Refining 3-DoF laser plane (session-only)…"
                            renderWizard()
                        }
                    }
                    runCatching {
                        LaserOnlyExporter.refineSessionLaserPlanePostBa(dir, preferCnnLaser = useCnnPost)
                    }.getOrNull()
                } else null
                // Post-BA 3-DoF laser plane refinement is strictly session-only: the unlocked-Z
                // phone mount shifts slightly on each seating, and the completion toast explicitly
                // promises "(saved calibration unchanged)". Only the user's explicit "Save Plane"
                // / "Fit & Save" action in Calibrate may write auto_laser_plane.json to disk.
                val overridePlane4 = postBaPlaneRef?.refinedPlane?.let {
                    doubleArrayOf(it.nx, it.ny, it.nz, it.dMm)
                }
                // 3. Upgrade #2: 2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane 6-DoF Polish.
                val p2plRes = if (allowVioLoopPolish && File(dir, "laser").isDirectory) {
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = "Running 2-stage cross-sweep laser P2Pl alignment…"
                            renderWizard()
                        }
                    }
                    VioRunner.refineLaserCrossSweepP2Pl(
                        sessionDirPath = dir.absolutePath,
                        preferCnnLaser = useCnnPost,
                        wideToVioTdShiftSec = wideToVioTdShiftSec,
                        overridePlane4 = overridePlane4,
                    )
                } else null
                val p2plApplied = if (p2plRes != null) {
                    runCatching {
                        VioLoopTrajectoryPolisher.applyLaserP2PlDeltas(
                            dir,
                            packedDeltas6DoF = p2plRes.deltas6DoF,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            laserP2PlJson = p2plRes.jsonReport,
                            laserP2PlSummary = p2plRes.summary,
                        )
                    }.getOrDefault(false)
                } else false
                // Never stack legacy 1D-stripe Kotlin ICP on top of 6-DoF Global BA or 2-Stage Cross-Sweep P2Pl.
                val runLaserIcpLoop = useLoopClosure &&
                    !globalBaOk &&
                    !p2plApplied &&
                    (vioPolish?.loopCount ?: 0) == 0 &&
                    vioLoops == 0
                val res = runCatching {
                    LaserOnlyExporter.export(
                        dir,
                        filesDir,
                        preferredVoxelMm = targetStlVoxelMm,
                        loopClosureEnabled = runLaserIcpLoop,
                        context = applicationContext,
                        cnnPostProcessEnabled = useCnnPost && preCnnReport == null,
                        planeRefinementEnabled = usePostBaPlaneRefine && globalBaOk && (postBaPlaneRef != null || !p2plApplied),
                        usingBoardCalibratedPlane = usedBoardPlane,
                        globalBaAccepted = globalBaOk,
                        generateStl = false,
                        preRefinedPlane = postBaPlaneRef,
                        onStatus = { msg ->
                            runOnUiThread {
                                if (!isFinishing && !isDestroyed && exporting == dir) {
                                    copyNote = msg
                                    renderWizard()
                                }
                            }
                        },
                    )
                }
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == dir) {
                        res.onSuccess { out ->
                            doneProcessingActive = false
                            doneProcessingFailed = false
                            laserOnlyExportResult = out
                            if (migratedPhotoCount >= 3) {
                                fusionReadyDir = dir
                            }
                            if (kotlin.math.abs(out.planeBaselineDeltaMm) > 1.5) {
                                Toast.makeText(
                                    this,
                                    "Laser plane adjusted %+.1f mm for export (saved calibration unchanged)".format(
                                        Locale.US,
                                        out.planeBaselineDeltaMm,
                                    ),
                                    Toast.LENGTH_LONG,
                                ).show()
                            }
                            val photoPart = if (migratedPhotoCount > 0) " + $migratedPhotoCount HD photos" else ""
                            val vioLoopNote = vioPolish?.let { "\n${it.summary()}" } ?: ""
                            val p2plNote = if (p2plApplied && !p2plRes?.summary.isNullOrBlank()) "\n${p2plRes.summary}" else ""
                            val cnnNote = (preCnnReport?.summary() ?: out.cnnSummary)?.let { "\n$it" } ?: ""
                            val planeNote = out.planeRefinedSummary?.let { "\n$it" } ?: ""
                            val loopNote = out.loopClosureSummary?.let { "\n$it" } ?: ""
                            val cleanNote = out.reflectionCleanSummary?.let { "\n$it" } ?: ""
                            copyNote = "Fusion scan ready: ${out.points} pts from ${out.frames} sweeps$photoPart (${out.poseSource}).$vioLoopNote$p2plNote$cnnNote$planeNote$loopNote$cleanNote"
                            renderWizard()
                        }.onFailure { err ->
                            doneProcessingActive = false
                            doneProcessingFailed = true
                            if (migratedPhotoCount >= 3) {
                                fusionReadyDir = dir
                            }
                            copyNote = "Fusion export failed: ${err.message ?: err.javaClass.simpleName}"
                            renderWizard()
                        }
                    }
                    resumeViewfinderAfterBackgroundWork(dir)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "finishLaserOnlyScan background failure", t)
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == dir) {
                        doneProcessingActive = false
                        doneProcessingFailed = true
                        copyNote = "Laser-only export failed: ${t.message ?: t.javaClass.simpleName}"
                        renderWizard()
                    }
                    resumeViewfinderAfterBackgroundWork(dir)
                }
            }
        }, "es-laser-finish").start()
    }
    copied = null
    exporting = dir
    doneProcessingActive = true
    doneProcessingFailed = false
    doneHapticFiredForDir = null
    freezeViewfinderForBackgroundWork(dir)
    syncSplatCameraMode()
    copyNote = when {
        useCnnPost && useLoopClosure -> "Running NPU CNN stripe segmentation, loop closure & building cloud…"
        useCnnPost -> "Running NPU CNN stripe segmentation & building cloud…"
        useLoopClosure -> "Closing laser loops and building metric cloud…"
        else -> "Building metric point cloud…"
    }
    wizard.finished()
}
