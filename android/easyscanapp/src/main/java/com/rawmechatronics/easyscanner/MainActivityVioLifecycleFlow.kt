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
import com.rawmechatronics.easyscanner.MainActivity.QuadColor
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG

internal fun MainActivity.onKfTightPillTapped() {
    val st = settings ?: AppSettings.load(this)
    val currentlySuper = superTightKfOverride || st.vioKfDensity == AppSettings.VioKfDensity.SUPER_TIGHT
    if (currentlySuper) {
        superTightKfOverride = false
        if (st.vioKfDensity == AppSettings.VioKfDensity.SUPER_TIGHT) {
            AppSettings.saveVioKfDensity(this, AppSettings.VioKfDensity.AUTO_LASER)
            settings = AppSettings.load(this)
        }
        val updated = settings ?: AppSettings.load(this)
        syncVioKeyframeSpacing(st = updated)
        val spec = updated.resolveActiveKfSpacing(!shouldSuppressLaser(), superTightKfOverride)
        val msg = "Keyframe capture: ${spec.activeLabel}"
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    } else {
        superTightKfOverride = true
        syncVioKeyframeSpacing(st = st)
        val msg = "🎯 Super-Tight KFs ON (4 mm / 1.0° · unlimited KFs)"
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }
}

/**
 * Pushes resolved VIO keyframe spacing (`distMm`, `angleDeg`, `heartbeatSec`) into live C++
 * `VioLoopCloser` (and `g_default_kf_*` for upcoming VIO sessions) and updates `cleanKfTightPill`.
 */
internal fun MainActivity.syncVioKeyframeSpacing(
    v: VioRunner? = vio,
    st: AppSettings = settings ?: AppSettings.load(this),
) {
    val laserActive = !shouldSuppressLaser()
    val spec = st.resolveActiveKfSpacing(
        laserActive = laserActive,
        superTightOverride = superTightKfOverride,
    )
    if (v != null) {
        v.setKeyframeSpacing(spec.distMm, spec.angleDeg, spec.heartbeatSec)
    } else if (NativeLib.hasSuperVins) {
        runCatching {
            NativeLib.nativeVioSetKeyframeSpacing(0L, spec.distMm, spec.angleDeg, spec.heartbeatSec)
        }
    }
    if (!isBindingReady) return
    val showKfPill = !proHud && useCleanCameraDock() &&
        !(isLiveMeshReady && liveMesh.active) && !fusionPreviewExpanded &&
        wizard.step != Step.DONE
    val uiKey = "$showKfPill|${spec.pillText}|${spec.isSuperTight}|${spec.isLaserTightened}|${st.vioKfDensity.ordinal}"
    if (uiKey == lastKfPillUiKey) return
    lastKfPillUiKey = uiKey
    b.cleanKfTightPill.visibility = if (showKfPill) View.VISIBLE else View.GONE
    if (!showKfPill) return
    b.cleanKfTightPill.setIfChanged(spec.pillText)
    val dp = resources.displayMetrics.density
    val (fillColor, strokeColor, strokeDp, txtColor) = when {
        spec.isSuperTight ->
            QuadColor(0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 1.3f, 0xFFFDE68A.toInt())
        spec.isLaserTightened ->
            QuadColor(0xCC064E3B.toInt(), 0xFF34D399.toInt(), 1.2f, 0xFFA7F3D0.toInt())
        st.vioKfDensity == AppSettings.VioKfDensity.TIGHT ->
            QuadColor(0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 1.1f, 0xFFBAE6FD.toInt())
        st.vioKfDensity == AppSettings.VioKfDensity.CUSTOM ->
            QuadColor(0xCC1E1B4B.toInt(), 0xFF818CF8.toInt(), 1.1f, 0xFFC7D2FE.toInt())
        else ->
            QuadColor(0xA6111622.toInt(), 0x2EFFFFFF, 1.0f, 0xFFCBD5E1.toInt())
    }
    b.cleanKfTightPill.setTextColor(txtColor)
    b.cleanKfTightPill.background = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = 999f * dp
        setColor(fillColor)
        setStroke((strokeDp * dp).toInt().coerceAtLeast(1), strokeColor)
    }
}

/**
 * Keeps VIO LightGlue Virtual-Anchor Loop Closure disabled whenever 12 mm TagTracker is
 * active (`VIO_PLUS_TAGS` or `TAGS_ONLY`).
 */
internal fun MainActivity.syncVioLoopClosureForTagMode(
    v: VioRunner? = vio,
    st: AppSettings = settings ?: AppSettings.load(this),
) {
    val wantLoop = st.vioLoopClosure &&
        (!isTagTrackerReady || tagTracker.mode == TagTracker.Mode.OFF)
    v?.setTargetVioHz(st.vioTargetHz)
    v?.setLoopClosureEnabled(wantLoop)
    v?.applyImuAndLaserTrust(st)
    v?.setGpuLaserOffload(st.laserGpuAccel)
    syncVioKeyframeSpacing(v, st)
}

internal fun MainActivity.computeCalibFilesStamp(): Long {
    val vioDir = File(filesDir, "openvins-config")
    var h = 1125899906842597L
    val files = arrayOf(
        File(filesDir, "live_intrinsics.json"),
        File(filesDir, "live_intrinsics_uw.json"),
        File(filesDir, "stereo_extrinsics.json"),
        File(filesDir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE),
        File(vioDir, "kalibr_imucam_chain_stereo.yaml"),
        File(vioDir, "kalibr_imucam_chain.yaml"),
        File(vioDir, "kalibr_imucam_chain_uw.yaml"),
        File(vioDir, "kalibr_imu_chain.yaml"),
    )
    for (f in files) {
        val mt = if (f.isFile) f.lastModified() else 0L
        val len = if (f.isFile) f.length() else 0L
        h = (h * 31L) xor mt
        h = (h * 31L) xor len
    }
    return h
}

/** Start the marker-free pose source on the processing thread (also registers IMU there). */
internal fun MainActivity.ensureVio(onReady: (() -> Unit)? = null) {
    val st = settings ?: AppSettings.load(this)
    val rig = if (st.stereoRigEnabled) stereoRig else null
    val wantUwCam = if (rig != null && st.stereoUwVio) {
        rig.uwInfo.guess?.let {
            StereoVioCamera(
                it,
                rig.tUwFromWide,
                rig.tWideFromUw,
                uwCameraId = rig.uwPhysicalId,
                pairKey = rig.pairKey,
                factoryBaselineMeters = rig.factoryBaselineMeters,
                userBaselineOverrideMm = rig.userBaselineOverrideMm,
            )
        }
    } else null
    val wantStereoVio = if (rig != null && st.stereoSuperVins) rig else null
    val wantPyrW = VioRunner.resolveStereoPyrDims(wantStereoVio?.uwAnalysisSize?.width ?: 0).first
    val wantWideCrop = camera.wideStreamCrop
    val wantUwCrop = camera.uwStreamCrop
    val wantLogicalSync = camera.logicalHardwareSyncActive
    val wantCalibStamp = computeCalibFilesStamp()
    val existing = vio
    if (existing != null && !existing.released &&
        vioCalibStamp == wantCalibStamp &&
        ((existing.stereoVioCamera != null) == (wantUwCam != null)) &&
        (existing.stereoVioCamera?.uwCameraId == wantUwCam?.uwCameraId) &&
        (existing.stereoVioCamera?.pairKey == wantUwCam?.pairKey) &&
        (kotlin.math.abs((existing.stereoVioCamera?.factoryBaselineMeters ?: 0.0) - (wantUwCam?.factoryBaselineMeters ?: 0.0)) < 1e-6) &&
        (existing.stereoSuperVinsRig?.pairKey == wantStereoVio?.pairKey) &&
        (kotlin.math.abs((existing.stereoSuperVinsRig?.protectedBaselineMeters ?: 0.0) - (wantStereoVio?.protectedBaselineMeters ?: 0.0)) < 1e-6) &&
        (existing.stereoPyrW == wantPyrW) &&
        VioRunner.cropsEquivalent(existing.wideStreamCrop, wantWideCrop) &&
        VioRunner.cropsEquivalent(existing.uwStreamCrop, wantUwCrop) &&
        (existing.logicalHardwareSync == wantLogicalSync)
    ) {
        syncVioLoopClosureForTagMode(existing, st)
        onReady?.invoke()
        return
    }
    if (existing != null && !existing.released) {
        stopVio()
    }
    val gen = ++vioStartGen
    vioStarting = true
    vioStartingPyrW = wantPyrW
    vioStartingWideCrop = wantWideCrop
    vioStartingUwCrop = wantUwCrop
    vioStartingLogicalSync = wantLogicalSync
    if (stepViews.isNotEmpty() && settings != null) {
        main.post {
            if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
        }
    }
    processor.handler.post {
        if (gen != vioStartGen || isFinishing || isDestroyed) {
            return@post
        }
        val cur = vio
        if (cur != null && !cur.released &&
            vioCalibStamp == wantCalibStamp &&
            ((cur.stereoVioCamera != null) == (wantUwCam != null)) &&
            (cur.stereoVioCamera?.uwCameraId == wantUwCam?.uwCameraId) &&
            (cur.stereoVioCamera?.pairKey == wantUwCam?.pairKey) &&
            (cur.stereoSuperVinsRig?.pairKey == wantStereoVio?.pairKey) &&
            (cur.stereoPyrW == wantPyrW) &&
            VioRunner.cropsEquivalent(cur.wideStreamCrop, wantWideCrop) &&
            VioRunner.cropsEquivalent(cur.uwStreamCrop, wantUwCrop) &&
            (cur.logicalHardwareSync == wantLogicalSync)
        ) {
            cur.setCalibrationRaCoActive(processor.showPlaneRefitMarks)
            syncVioLoopClosureForTagMode(cur, st)
            main.post {
                if (gen == vioStartGen) {
                    vioStarting = false
                    vioStartingPyrW = 0
                }
                if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
                onReady?.invoke()
            }
            return@post
        }
        try {
            val v = VioRunner(
                this,
                stereoVioCamera = wantUwCam,
                stereoSuperVinsRig = wantStereoVio,
                wideStreamCrop = wantWideCrop,
                uwStreamCrop = wantUwCrop,
                logicalHardwareSync = wantLogicalSync,
            )
            v.setTargetVioHz(st.vioTargetHz)
            v.setGpuLaserOffload(st.laserGpuAccel)
            v.setCalibrationRaCoActive(processor.showPlaneRefitMarks)
            // Temporarily unpin es-proc from PRIME {cpu7} during VIO startup so TFLite/QNN/
            // XNNPACK worker pools spawned during model init do not inherit the laser core mask.
            if (NativeLib.hasSuperVins) runCatching { NativeLib.nativeUnpinCurrentThread("es-proc-vio-init") }
            try {
                v.start(processor.handler)
            } finally {
                if (NativeLib.hasSuperVins) runCatching { NativeLib.nativePinCurrentThreadToLaserPrime("es-proc", -6) }
            }
            // Re-check generation after blocking native startup so an interleaved stopVio()/onPause()
            // or newer ensureVio() never leaves an orphaned VioRunner published or leaking sensors.
            if (gen != vioStartGen || isFinishing || isDestroyed) {
                v.release()
                return@post
            }
            v.applyZuptConfig(ZuptCalibration.load(filesDir))
            syncVioLoopClosureForTagMode(v, st)
            vioCalibStamp = wantCalibStamp
            vio = v
            processor.vio = v
            b.overlay.vio = v
            v.setUserTrackRoiWideNorm(0f, 0f, 0f, 0f, null, active = false)
            v.setObjectScanBox(
                processor.targetTracker.anchor,
                quotaFrac = currentTrackRoiQuotaFrac(),
                gateEnabled = trackRoiEnabled,
            )
            Log.i(
                TAG,
                "VIO ready (camera=${if (wantUwCam != null) "Ultrawide 120deg" else "Wide"}, " +
                    "stereoSuperVins=${wantStereoVio != null})",
            )
            main.post {
                if (gen == vioStartGen) {
                    vioStarting = false
                    vioStartingPyrW = 0
                }
                if (!isFinishing && !isDestroyed) {
                    VioRunner.clearNativeUserTrackRoi()
                    syncTrackRoiUi()
                    if (stepViews.isNotEmpty() && settings != null) renderWizard()
                }
                onReady?.invoke()
            }
        } catch (e: Throwable) {
            Log.e(TAG, "VIO start failed", e)
            main.post {
                if (gen == vioStartGen) {
                    vioStarting = false
                    vioStartingPyrW = 0
                }
                if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
                onReady?.invoke()
            }
        }
    }
}

internal fun MainActivity.onUwAnalysisSizeFallback(newSz: android.util.Size) {
    val curRig = stereoRig ?: return
    if (curRig.uwAnalysisSize.width == newSz.width && curRig.uwAnalysisSize.height == newSz.height) return
    val updated = curRig.copy(uwAnalysisSize = newSz)
    stereoRig = updated
    processor.stereoRig = updated
    val st = settings ?: AppSettings.load(this)
    val needPyrW = VioRunner.resolveStereoPyrDims(newSz.width).first
    val runningMismatch = vio?.stereoSuperVinsRig != null && vio?.stereoPyrW != needPyrW
    val startingMismatch = vioStarting && st.stereoSuperVins && vioStartingPyrW != needPyrW
    if (runningMismatch || startingMismatch) {
        val wasTracking = vio?.tracking == true
        val resumePendingScan = pendingScanStart
        stopVio()
        ensureVio {
            if (isFinishing || isDestroyed) return@ensureVio
            if (resumePendingScan && pendingScanStart) {
                if (vio?.tracking != true) toggleVioTracking() else startWarmup()
            } else if (wasTracking) {
                vio?.tracking = true
            }
        }
    }
}

internal fun MainActivity.onStereoRigStatus(active: Boolean, detail: String) {
    stereoStatusText = if (active) "Stereo: $detail" else detail
    if (!active && stereoRig != null) {
        stereoRig = null
        processor.stereoRig = null
        processor.stereoVioOnUltrawide = false
        processor.stereoLaserEnabled = false
        processor.stereoLaserDirect = false
        processor.stereoDepthEnabled = false
        processor.stereoLaserMaskEnabled = false
        processor.stereoTurntableMaskEnabled = false
        stereoDepth.enabled = false
        if (vio?.stereoVioCamera != null) {
            val wasTracking = vio?.tracking == true
            stopVio()
            ensureVio { if (wasTracking) vio?.tracking = true }
        }
        status(detail)
    }
    renderWizard()
}

internal fun MainActivity.loadCalibratedWideGuess(): IntrinsicsGuess? {
    val f = File(filesDir, "live_intrinsics.json")
    if (!f.isFile) return null
    return runCatching {
        val j = JSONObject(f.readText())
        val w = j.optDouble("width", 0.0)
        val h = j.optDouble("height", 0.0)
        val fx = j.optDouble("fx", 0.0)
        val fy = j.optDouble("fy", 0.0)
        val cx = j.optDouble("cx", 0.0)
        val cy = j.optDouble("cy", 0.0)
        if (w < 64.0 || h < 64.0 || fx < 50.0 || fy < 50.0) return null
        val dArr = j.optJSONArray("dist")
        val dist = DoubleArray(5) { k -> dArr?.optDouble(k, 0.0) ?: 0.0 }
        IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
    }.getOrNull()
}

internal fun MainActivity.initStereoDepthForSession(rig: StereoCameraRig, wideSz: android.util.Size) {
    val uwSz = rig.uwAnalysisSize
    stereoDepth.initAsync(
        ctx = this,
        rig = rig,
        wideW = wideSz.width,
        wideH = wideSz.height,
        uwW = uwSz.width,
        uwH = uwSz.height,
        calibratedWide = loadCalibratedWideGuess(),
        wideCrop = camera.wideStreamCrop,
        uwCrop = camera.uwStreamCrop,
        onStateChanged = { msg ->
            main.post {
                if (!isFinishing && !isDestroyed) {
                    Log.i(TAG, "StereoDepthEngine: $msg")
                    renderWizard()
                }
            }
        },
    )
}

internal fun MainActivity.reconfigureStereoDepthCrops(
    wideCrop: CreStereoRunner.StreamCrop?,
    uwCrop: CreStereoRunner.StreamCrop?,
) {
    processor.wideStreamCrop = wideCrop
    processor.uwStreamCrop = uwCrop
    val rig = stereoRig
    val wideSz = analysisSize
    if (rig != null && wideSz != null && stereoDepth.ready) {
        stereoDepth.reconfigureRectify(
            rig = rig,
            wideW = wideSz.width,
            wideH = wideSz.height,
            uwW = rig.uwAnalysisSize.width,
            uwH = rig.uwAnalysisSize.height,
            calibratedWide = loadCalibratedWideGuess(),
            wideCrop = wideCrop,
            uwCrop = uwCrop,
        )
    }
    // When Camera2 Logical Multi-Camera reports a hardware UW/Wide crop (e.g. Fold5 Logical 0
    // 2732x2052 UW crop) after frame 1 arrives, re-initialize VioRunner once with exact cropped
    // intrinsics and hardware-synced interCamDt=0 so stereo rectification matches pixel-for-pixel.
    val wantSync = camera.logicalHardwareSyncActive
    main.post {
        if (isFinishing || isDestroyed) return@post
        val curVio = vio
        val runningMismatch = curVio != null && !curVio.released &&
            (!VioRunner.cropsEquivalent(curVio.wideStreamCrop, wideCrop) ||
                !VioRunner.cropsEquivalent(curVio.uwStreamCrop, uwCrop) ||
                curVio.logicalHardwareSync != wantSync)
        val startingMismatch = vioStarting &&
            (!VioRunner.cropsEquivalent(vioStartingWideCrop, wideCrop) ||
                !VioRunner.cropsEquivalent(vioStartingUwCrop, uwCrop) ||
                vioStartingLogicalSync != wantSync)
        if (runningMismatch || startingMismatch) {
            Log.i(
                TAG,
                "Reconfiguring VIO for HAL stream crops (wide=%.3f uw=%.3f sync=%b)"
                    .format(
                        java.util.Locale.US,
                        VioRunner.effectiveCropFractionW(wideCrop),
                        VioRunner.effectiveCropFractionW(uwCrop),
                        wantSync,
                    ),
            )
            val wasTracking = curVio?.tracking == true
            val resumePendingScan = pendingScanStart
            stopVio()
            ensureVio {
                if (isFinishing || isDestroyed) return@ensureVio
                if (resumePendingScan && pendingScanStart) {
                    if (vio?.tracking != true) toggleVioTracking() else startWarmup()
                } else if (wasTracking) {
                    vio?.tracking = true
                }
            }
        }
    }
}

/**
 * Computes front-to-back harmonic-mean focus diopters `D_opt = 0.5*(1/Znear + 1/Zfar)` from
 * live CREStereo foreground depth (or nearest-cluster triangulated laser in dark exposure),
 * locks manual focus there, and locks the 3D world-space `ObjectVolume3D` when VIO is live.
 */
internal fun MainActivity.applyStereoAutofocusAndLock(): Boolean {
    val laserD = processor.lastLaserFocusDiopters
    if (!laserD.isFinite() || laserD <= 0.2f) {
        status("Laser AF: aim the laser stripe at the object first")
        return false
    }
    val targetCm = (100f / laserD).roundToInt().coerceIn(8, 200)
    val clipCm = (targetCm + 22).coerceIn(30, 95)
    AppSettings.saveLaserMaxDepthCm(this, clipCm)
    processor.refFocusDiopters = laserD
    camera.clearLiveLaserFocus()
    lockFocus(laserD)
    status("Laser AF locked at ${focusText(laserD)} · wall clip ≤${clipCm} cm")
    renderWizard()
    return true
}

/** Record a fixed-length calibration session (still IMU or board motion). */
internal fun MainActivity.startCalibRecording(board: Boolean, seconds: Int = 30) {
    if (captureActive) return
    calibStop?.let { main.removeCallbacks(it) }
    stopTrackerRecorder()
    val meta = org.json.JSONObject()
        .put("calib_mode", if (board) "board" else "still")
        .put("duration_s", seconds)
        .toString(2)
    val rec = TrackerRecorder(this, meta, gateOnScan = false, recordFrames = board)
    trackerRecorder = rec
    processor.trackerRecorder = rec
    rec.start()
    captureActive = true
    captureBoard = board
    captureTargetS = seconds.toDouble()
    captureStartNs = System.nanoTime()
    captureLastNs = captureStartNs
    captureQuietS = 0.0
    captureSeen = 0
    captureFrames = 0
    gyroMag = 0f
    if (!board) registerStillSensor(true)
    val tick = object : Runnable {
        override fun run() {
            if (!captureActive) return
            val now = System.nanoTime()
            val dt = (now - captureLastNs) / 1e9
            captureLastNs = now
            val elapsed = (now - captureStartNs) / 1e9
            if (!captureBoard) {
                if (gyroMag < 0.06f) captureQuietS += dt
            } else {
                processor.results.latest()?.let { r ->
                    captureFrames++
                    if (r.flag(FrameResult.H.DETECTED)) captureSeen++
                }
            }
            val progress = if (captureBoard) elapsed else captureQuietS
            val pct = (100 * progress / captureTargetS).toInt().coerceIn(0, 100)
            val seenPct = if (captureFrames > 0) 100 * captureSeen / captureFrames else 0
            val head = if (captureBoard) "BOARD CALIBRATION" else "STILL CALIBRATION"
            val hint = when {
                !captureBoard && gyroMag >= 0.06f -> "move detected - hold the phone still"
                !captureBoard -> "keep the phone down"
                seenPct < 30 -> "point at the board so it is fully visible"
                else -> "hold still 1 s, then move slowly in 3D"
            }
            val line2 = if (captureBoard)
                "%.1f / %.0f s   board seen %d%%".format(elapsed, captureTargetS, seenPct)
            else "%.1f / %.0f s quiet".format(captureQuietS, captureTargetS)
            banner(head + "\n" + line2 + "\n" + hint + "\n" + pct + "%")
            val done = progress >= captureTargetS
            val hardCap = elapsed >= captureTargetS * 2.5
            if (done || hardCap) finishCapture() else main.postDelayed(this, 100)
        }
    }
    captureTicker = tick
    banner((if (board) "BOARD CALIBRATION" else "STILL CALIBRATION") + "\nstarting...")
    main.postDelayed(tick, 100)
}

/**
 * Manual camera-IMU timing step: path/net distance live from the VIO, and a
 * single time-offset slider. OpenVINS reads the offset from its YAML at
 * startup, so applying restarts the filter without closing the camera.
 */
internal fun MainActivity.showVioTunePanel() {
    if (vioTuneDialog?.isShowing == true) return
    val dp = resources.displayMetrics.density
    fun px(v: Int) = (v * dp).toInt()
    val col = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(px(20), px(12), px(20), px(4))
    }
    val help = TextView(this).apply {
        textSize = 13f
        text = "Move the phone and compare path/net distance with a measured distance. " +
            "Time offset mainly affects fast rotation; adjust it there, then move again."
    }
    col.addView(help)
    val distance = TextView(this).apply {
        textSize = 16f
        setPadding(0, px(12), 0, px(8))
    }
    col.addView(distance)
    val offsetText = TextView(this).apply { textSize = 14f; setPadding(0, px(8), 0, 0) }
    col.addView(offsetText)
    val current = VioTuning.readMs(this).coerceIn(-50.0, 50.0)
    val bar = SeekBar(this).apply {
        max = 100
        progress = (current + 50.0).roundToInt()
    }
    fun offsetMs() = bar.progress - 50.0
    fun label() { offsetText.text = "Camera-IMU time offset: %+.1f ms".format(offsetMs()) }
    bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) = label()
        override fun onStartTrackingTouch(seekBar: SeekBar?) {}
        override fun onStopTrackingTouch(seekBar: SeekBar?) {}
    })
    label()
    col.addView(bar)
    val apply = Button(this).apply {
        text = "Apply and restart VIO"
        setOnClickListener {
            if (!VioTuning.writeMs(this@showVioTunePanel, offsetMs())) {
                status("No VIO config yet: start tracking once, then retry")
                return@setOnClickListener
            }
            status("Time offset %+.1f ms applied; VIO restarting — hold still".format(offsetMs()))
            vioTuneDialog?.dismiss()
            restartVioForTuning()
        }
    }
    col.addView(apply)
    val zero = Button(this).apply {
        text = "Set to 0 ms"
        setOnClickListener {
            bar.progress = 50
            status("Slider set to 0 ms; press Apply to use it")
        }
    }
    col.addView(zero)
    val dlg = AlertDialog.Builder(this)
        .setTitle("Manual VIO calibration")
        .setView(col)
        .setNegativeButton("Close") { _, _ -> }
        .create()
    val tick = object : Runnable {
        override fun run() {
            val v = vio
            distance.text = if (v == null || !v.initialized) {
                "VIO not tracking yet"
            } else {
                "Path %.2f m   ·   net %.2f m\nSpeed %.2f m/s".format(
                    v.traveledMeters(), v.netMeters(), v.velocityNorm())
            }
            if (dlg.isShowing) main.postDelayed(this, 200L)
        }
    }
    dlg.setOnDismissListener {
        vioTuneTicker?.let { main.removeCallbacks(it) }
        vioTuneTicker = null
        vioTuneDialog = null
    }
    vioTuneDialog = dlg
    vioTuneTicker = tick
    dlg.show()
    main.post(tick)
}
