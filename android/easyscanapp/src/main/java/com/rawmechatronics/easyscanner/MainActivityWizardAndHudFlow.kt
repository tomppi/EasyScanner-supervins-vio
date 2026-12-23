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
import com.rawmechatronics.easyscanner.MainActivity.Act
import com.rawmechatronics.easyscanner.MainActivity.AutoBoxStage
import com.rawmechatronics.easyscanner.MainActivity.Companion.VIEWFINDER_FROZEN_HUD
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG
import com.rawmechatronics.easyscanner.MainActivity.Companion.STEPS
import com.rawmechatronics.easyscanner.MainActivity.Companion.DONE_COLOR
import com.rawmechatronics.easyscanner.MainActivity.Companion.TODO_COLOR

internal fun MainActivity.renderHud() {
    if (viewfinderFreeze.isFrozen) {
        b.hud.text = VIEWFINDER_FROZEN_HUD
        return
    }
    val r = processor.results.latest() ?: return
    fun f(slot: Int) = r[slot]
    fun has(slot: Int) = !f(slot).isNaN()
    val sb = StringBuilder()
    sb.append("%.0fx%.0f  %.1f fps  proc %.1f ms (board %.1f, laser %.1f)\n".format(
        f(H.FRAME_W), f(H.FRAME_H), fps.fps, r.procMs, f(H.T_BOARD_MS), f(H.T_LASER_MS)))
    sb.append(governor?.let { "auto: ${it.status}" } ?: "fixed resolution").append('\n')
    if (r.flag(H.DETECTED)) {
        sb.append("board %d pts  rms %.2f px  margin %s  focus %s\n".format(
            f(H.N_CORNERS).toInt(), f(H.REPROJ_RMS),
            if (has(H.POSE_MARGIN)) "%.1fx".format(f(H.POSE_MARGIN)) else "-",
            if (has(H.FOCUS_PCT)) "%.0f%%".format(f(H.FOCUS_PCT)) else "-"))
        sb.append("cam X %.1f  Y %.1f  Z %.1f mm  d %.0f\n".format(
            f(H.CAM_X), f(H.CAM_Y), f(H.CAM_Z), f(H.DISTANCE)))
        sb.append("    roll %.1f  pitch %.1f  yaw %.1f deg\n".format(f(H.ROLL), f(H.PITCH), f(H.YAW)))
    } else {
        sb.append("board: not found (%d corners, %d markers)\n".format(f(H.N_CORNERS).toInt(), f(H.N_MARKERS).toInt()))
    }
    sb.append("K: %s  fx %.0f cx %.0f cy %.0f\n".format(
        messages.optString("intrinsics", "?"), f(H.FX), f(H.CX), f(H.CY)))
    when (f(H.LASER_STATE).toInt()) {
        0 -> sb.append("laser: off")
        1 -> sb.append("laser: none (peak %.0f)".format(f(H.LASER_PEAK)))
        else -> {
            sb.append("laser: %d pts  peak %.0f".format(f(H.LASER_POINTS).toInt(), f(H.LASER_PEAK)))
            if (has(H.LASER_LENGTH)) sb.append("  on board %.0f mm @ %.0f deg".format(f(H.LASER_LENGTH), f(H.LASER_ANGLE)))
            if (f(H.IN_VOLUME) > 0f) sb.append("  in volume %d".format(f(H.IN_VOLUME).toInt()))
        }
    }
    if (processor.lastLaserCnnActive) {
        sb.append("  NPU:%s %.1fms (-%d/+%d)".format(
            Locale.US, processor.lastLaserCnnBackend, processor.lastLaserCnnMs,
            processor.lastLaserCnnDropped, processor.lastLaserCnnRecovered,
        ))
    }
    sb.append('\n')
    val plane = when {
        r.flag(H.PLANE_OK) && processor.usingCalibratedPlane -> "ok (BOARD active)"
        r.flag(H.PLANE_OK) -> "ok (stereo override)"
        r.flag(H.PLANE_STALE) -> "STALE (camera re-calibrated)"
        else -> "none"
    }
    sb.append("plane: %s  cloud %d pts %.1f MB".format(plane, f(H.CLOUD_POINTS).toInt(), f(H.CLOUD_MB)))
    val rig = stereoRig
    val zuptTag = if (cachedZuptEnabled) "ON" else "OFF"
    if (rig != null) {
        val vioSrc = if (vio?.stereoVioCamera != null) "UW-120°" else "Wide"
        sb.append("\nstereo: %.1fmm  UW=%d  VIO=%s  ZUPT=%s".format(Locale.US, rig.baselineMm, processor.uwDeliveredFrames, vioSrc, zuptTag))
        processor.lastStereoLaser?.let { sl ->
            sb.append("  slaser=%d/%d (%.1fms)".format(Locale.US, sl.pointCount, sl.attemptedCount, sl.syncGapMs))
            if (sl.planeDeltaMedianMm.isFinite()) {
                sb.append(" Δplane=%+.1f±%.1fmm".format(Locale.US, sl.planeDeltaMedianMm, sl.planeDeltaMadMm))
            }
        }
    } else {
        sb.append("  ZUPT=%s".format(Locale.US, zuptTag))
    }
    val photoState = f(H.PHOTO_STATE).toInt()
    if (photoState != Photo.OFF) {
        sb.append("\nphotos %d  %s".format(f(H.PHOTO_COUNT).toInt(), photoStateLabel(photoState)))
        if (has(H.CAM_SPEED)) sb.append("  moving %.0f mm/s %.1f deg/s".format(f(H.CAM_SPEED), f(H.CAM_TURN)))
    }
    // the core closed our session (board, camera or calibration changed, the laser plane re-fitted)
    val closedByCore = photoState == Photo.OFF && photoDir != null && f(H.PHOTO_SERIAL).toInt() == photoSerial
    if (expert) when (mode) {
        Mode.CAMERA -> sb.append("\ncalib %d/%d views  last rms %s".format(
            f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(),
            if (has(H.CALIB_RMS)) "%.2f px".format(f(H.CALIB_RMS)) else "-"))
        Mode.LASER -> sb.append("\nlines %d/%d  spread %.2f  last fit %s".format(
            f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_SPREAD),
            if (has(H.PLANE_RMS)) "%.2f mm".format(f(H.PLANE_RMS)) else "-"))
        else -> {}
    }
    val th = if (isThermalMonitorReady) thermalMonitor.sample() else null
    val targetFpsNow = settings?.targetFps ?: 30
    val thCompact = th?.compactTag(fps.fps, targetFpsNow).orEmpty()
    val vNow = vio
    val vioCompact = when {
        isTagTrackerReady && tagTracker.enabled -> tagStatusSummary()
        vioStarting -> "VIO…"
        vNow == null || vNow.released -> "VIO off"
        !vNow.tracking -> "VIO paused"
        !vNow.initialized -> "VIO init"
        else -> {
            val anchors = vNow.loopAnchorCount
            val loops = vNow.loopClosureCount
            val lc = when {
                !vNow.loopClosureEnabled -> ""
                loops > 0 -> " LC:$loops(${anchors}VA)"
                anchors > 0 -> " LC:0(${anchors}VA)"
                else -> " LC:0"
            }
            val hzStr = if (vNow.measuredVisualHz >= 1.0) {
                " %.0fHz".format(Locale.US, vNow.measuredVisualHz)
            } else if (vNow.targetVioHz > 30) {
                " ${vNow.targetVioHz}Hz"
            } else {
                ""
            }
            val lgStr = vNow.lastLgMatches.takeIf { it > 0 }?.let { " LG:$it" } ?: ""
            "VIO$hzStr OK$lgStr$lc"
        }
    }
    if (hudCompact) {
        val laserCompact = when (f(H.LASER_STATE).toInt()) {
            0 -> "laser off"
            1 -> "laser 0"
            else -> "${f(H.LASER_POINTS).toInt()}pts"
        }
        val thSuffix = if (thCompact.isNotEmpty()) " · $thCompact" else ""
        if (proHud) {
            val stereoCompact = if (stereoRig != null) {
                val uwY = lastUwPreviewStats?.let { " Y=${it.meanLuma}" } ?: ""
                val vioSrc = if (vio?.stereoVioCamera != null) "UW" else "Wide"
                "UW=${processor.uwDeliveredFrames}$uwY VIO=$vioSrc"
            } else {
                "mono"
            }
            b.hud.text = "%.0fx%.0f %.1ffps · %s · %s · %s%s".format(
                Locale.US, f(H.FRAME_W), f(H.FRAME_H), fps.fps, laserCompact, vioCompact, stereoCompact, thSuffix,
            )
        } else {
            b.hud.text = "%.1ffps · %s · %s%s".format(
                Locale.US, fps.fps, laserCompact, vioCompact, thSuffix,
            )
        }
    } else {
        if (th != null && (th.tempC.isFinite() || th.thermalStatus > 0)) {
            val thLbl = when (th.level) {
                DeviceThermalMonitor.Level.HOT -> "HOT (info only)"
                DeviceThermalMonitor.Level.WARM -> "Warm"
                DeviceThermalMonitor.Level.NORMAL -> "OK"
            }
            val tStr = if (th.tempC.isFinite()) "%.1f°C".format(Locale.US, th.tempC) else "-"
            sb.append("\nthermal: %s (%s · st=%d) · %s".format(Locale.US, tStr, thLbl, th.thermalStatus, vioCompact))
        }
        b.hud.text = sb
    }
    val hudColor = when (th?.level) {
        DeviceThermalMonitor.Level.HOT -> 0xFFF87171.toInt()
        DeviceThermalMonitor.Level.WARM -> 0xFFFBBF24.toInt()
        else -> 0xFFCBD5E1.toInt()
    }
    b.hud.setTextColor(hudColor)
    updateRangeHud(r)

    // every read of r is above: what follows can render, which takes a newer frame
    val newCalib = r.flag(H.CALIB_ACTIVE)
    val newPlane = r.flag(H.PLANE_ACTIVE)
    val newScan = r.flag(H.SCAN_ON)
    if (closedByCore) {
        val dir = photoDir
        val recFlushed = endPhotos()
        // its files are kept: hand them to Download right away rather than at the next start
        dir?.let { exportClosed(it, recFlushed) }
    }
    if (newCalib != calibActive || newPlane != planeActive || newScan != scanOn) {
        val calibJustEnded = calibActive && !newCalib
        calibActive = newCalib
        planeActive = newPlane
        scanOn = newScan
        // If a new camera calibration was saved, either advance the 3-stop focus-curve wizard
        // or reload VIO so SuperVINS syncs the updated K & dist.
        if (calibJustEnded) {
            if (focusCurveActive) {
                onFocusCurveStopFinished()
            } else {
                val mt = File(filesDir, "live_intrinsics.json").lastModified()
                if (mt > 0L && mt != lastIntrinsicsMtime) {
                    lastIntrinsicsMtime = mt
                    cachedCalibGradesKey = -1L
                    processor.reloadFocusIntrinsicsModel()
                    val wideAssess = runCatching {
                        val j = JSONObject(File(filesDir, "live_intrinsics.json").readText())
                        val prior = info?.guess?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) }
                        if (j.optBoolean("calibrated")) CalibrationQuality.assessIntrinsicsJson(j, isUltrawide = false, priorFx960 = prior) else null
                    }.getOrNull()
                    if (wideAssess != null) {
                        val reason = if (wideAssess.reasons.isNotEmpty()) " (${wideAssess.shortReason})" else ""
                        val note = "Camera K [${wideAssess.grade.label}] · ${wideAssess.summary}$reason"
                        status(note)
                        showToast(note, Toast.LENGTH_LONG)
                    }
                    val wasTracking = vio?.tracking == true
                    stopVio()
                    ensureVio {
                        if (wasTracking) vio?.tracking = true
                    }
                    Log.i(TAG, "Reloaded VIO with updated live_intrinsics.json")
                }
            }
        }
        renderButtons()
    }
    if (!expert) renderWizard()
}

internal fun MainActivity.photoStateLabel(state: Int) = when (state) {
    Photo.WAITING -> "waiting"
    Photo.IN_FLIGHT -> "taking..."
    Photo.HOLD_NO_BOARD -> "due: no board"
    Photo.HOLD_POSE_RMS -> "due: pose rms high"
    Photo.HOLD_FEW_CORNERS -> "due: too few board corners"
    Photo.HOLD_SETTLING -> "due: measuring motion"
    Photo.HOLD_MOVING -> "due: hold steady"
    Photo.NO_PHOTOS -> "scan only"
    else -> "?"
}

/**
 * [keepSession]: leaving Scan only pauses the scan and saves its cloud (the
 * guided flow comes back to the same session); otherwise the session ends.
 */
internal fun MainActivity.setMode(m: Mode, keepSession: Boolean = false) {
    // leaving a mode stops what it was doing
    when (mode) {
        Mode.CAMERA -> if (m != Mode.CAMERA && calibCollecting()) processor.command(Cmd.CALIB_STOP)
        Mode.LASER -> if (m != Mode.LASER && planeActive) processor.command(Cmd.PLANE_STOP)
        Mode.SCAN -> if (m != Mode.SCAN) {
            if (keepSession) {
                if (scanOn) processor.command(Cmd.SCAN_STOP)
            } else {
                if (scanOn) processor.command(Cmd.SCAN_STOP)
                if (photoDir != null) stopPhotos()
            }
        }
        Mode.VIEW -> {}
    }
    mode = m
    renderButtons()
    renderStatus()
    applyCleanChromeVisibility()
}

internal fun MainActivity.calibCollecting() = calibActive

internal fun MainActivity.laserEnabled() = PreferenceManager.getDefaultSharedPreferences(this).getBoolean("laser_enabled", true)

/** Guided steps or the expert mode toggle, as the settings say. */
internal fun MainActivity.applyInterface() {
    val e = expert
    b.steps.visibility = if (e) View.GONE else View.VISIBLE
    b.stepTitle.visibility = if (e) View.GONE else View.VISIBLE
    b.modes.visibility = if (e) View.VISIBLE else View.GONE
    if (e) {
        if (engineSkipBoard != false) {
            engineSkipBoard = false
            processor.setSkipBoard(false)
        }
        b.calibPanel.visibility = View.GONE
        b.modes.check(
            when (mode) {
                Mode.VIEW -> R.id.modeView
                Mode.CAMERA -> R.id.modeCamera
                Mode.LASER -> R.id.modeLaser
                Mode.SCAN -> R.id.modeScan
            }
        )
    }
    renderButtons()
    renderStatus()
    applyCleanChromeVisibility()
}

internal fun MainActivity.renderButtons() {
    if (!expert) {
        renderWizard()
        return
    }
    val labels: List<String?> = when (mode) {
        Mode.VIEW -> listOf(
            getString(if (laserEnabled()) R.string.act_laser_on else R.string.act_laser_off),
            if (vio?.tracking == true) "Stop VIO" else "Track VIO",
            if (liveMesh.active) "Close Mesh" else "Live Mesh",
            "Pose: " + livePoseMode.label,
        )
        Mode.CAMERA -> listOf(
            getString(if (calibCollecting()) R.string.act_pause else R.string.act_start),
            getString(R.string.act_capture), getString(R.string.act_reset), getString(R.string.act_forget_k),
        )
        Mode.LASER -> listOf(
            getString(if (planeActive) R.string.act_pause else R.string.act_start),
            getString(R.string.act_force), getString(R.string.act_forget_plane), null,
        )
        Mode.SCAN -> listOf(
            getString(if (scanOn) R.string.act_stop else R.string.act_start),
            getString(R.string.act_export), getString(R.string.act_clear),
            getString(if (photoDir != null) R.string.act_photos_on else R.string.act_photos_off),
        )
    }
    listOf<Button>(b.action1, b.action2, b.action3, b.action4).zip(labels).forEach { (btn, label) ->
        btn.visibility = if (label == null) View.INVISIBLE else View.VISIBLE
        btn.isEnabled = true
        btn.text = label ?: ""
    }
}

internal fun MainActivity.renderStatus() {
    if (!expert) {
        renderWizard()
        return
    }
    val (hint, key) = when (mode) {
        Mode.VIEW -> R.string.hint_view to "intrinsics"
        Mode.CAMERA -> R.string.hint_camera to "calib"
        Mode.LASER -> R.string.hint_laser to "plane"
        Mode.SCAN -> R.string.hint_scan to "scan"
    }
    val keys = if (mode == Mode.SCAN) listOf(key, "photos") else listOf(key)
    val msg = keys.map { messages.optString(it, "") }.filter { it.isNotEmpty() }.joinToString("\n")
    status(if (msg.isEmpty()) getString(hint) else "$msg\n\n${getString(hint)}")
    syncVioPointsAndPreScanUi()
    if (isBindingReady && settings != null) {
        syncLaserStraightnessOverlay()
    }
}

internal fun MainActivity.syncLaserStraightnessOverlay() {
    val st = settings ?: return
    if (!isBindingReady) return
    val suppressLaser = shouldSuppressLaser()
    val inCalib = !expert && readiness.isCalibStep(wizard.step)
    val liveMeshActive = isLiveMeshReady && liveMesh.active
    b.overlay.showLaserStraightness = !suppressLaser &&
        !fullRigCalibActive &&
        !focusCurveActive &&
        !calibActive &&
        !liveMeshActive &&
        (inCalib || (expert && mode == Mode.LASER))
    b.overlay.hasStereoRigForStraightness = stereoRig != null && st.stereoLaserEnabled
}

internal fun MainActivity.banner(text: String?) {
    val b = findViewById<android.widget.TextView>(R.id.captureBanner) ?: return
    if (text == null) {
        b.visibility = android.view.View.GONE
    } else {
        b.text = text
        b.visibility = android.view.View.VISIBLE
    }
}

internal fun MainActivity.registerStillSensor(on: Boolean) {
    stillGyroListener?.let { l -> stillSensors?.unregisterListener(l) }
    stillGyroListener = null
    if (!on) return
    val sm = getSystemService(android.hardware.SensorManager::class.java) ?: return
    stillSensors = sm
    val l = object : android.hardware.SensorEventListener {
        override fun onSensorChanged(e: android.hardware.SensorEvent) {
            val m = kotlin.math.sqrt(e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2])
            gyroMag = 0.8f * gyroMag + 0.2f * m
        }
        override fun onAccuracyChanged(s: android.hardware.Sensor?, a: Int) {}
    }
    stillGyroListener = l
    sm.registerListener(l, sm.getDefaultSensor(android.hardware.Sensor.TYPE_GYROSCOPE),
        android.hardware.SensorManager.SENSOR_DELAY_GAME)
}

internal fun MainActivity.cancelCapture() {
    captureActive = false
    captureTicker?.let { main.removeCallbacks(it) }
    captureTicker = null
    registerStillSensor(false)
    banner(null)
}

internal fun MainActivity.finishCapture() {
    if (!captureActive) return
    val elapsed = (System.nanoTime() - captureStartNs) / 1e9
    val boardMode = captureBoard
    val quiet = captureQuietS
    val seenPct = if (captureFrames > 0) 100 * captureSeen / captureFrames else 0
    cancelCapture()
    stopTrackerRecorder()
    val msg = if (boardMode)
        "BOARD CAPTURE DONE\n%.1f s recorded · board seen %d%%\nNow: Settings > Calibration > Solve & save".format(elapsed, seenPct)
    else
        "STILL CAPTURE DONE\n%.1f s of quiet recorded\nNow do the board capture".format(quiet)
    banner(msg)
    main.postDelayed({ if (!captureActive) banner(null) }, 6000)
    if (captureReturnToCalib) {
        banner(msg + "\n\npress back to return to Calibration")
    }
    status(if (boardMode) "Board calibration saved (%.1f s, board %d%%)".format(elapsed, seenPct)
           else "Still calibration saved (%.1f s quiet)".format(quiet))
}

internal fun MainActivity.status(text: String) {
    b.status.text = text
}

internal fun MainActivity.onAction(i: Int) {
    if (!expert) {
        acts.getOrNull(i)?.takeIf { it.enabled }?.run?.invoke()
        renderWizard()
        return
    }
    val show: (String) -> Unit = { renderStatus() }
    when (mode) {
        Mode.VIEW -> when (i) {
            0 -> {
                val p = PreferenceManager.getDefaultSharedPreferences(this)
                p.edit().putBoolean("laser_enabled", !laserEnabled()).apply()
                applySettingsLive()
                renderButtons()
            }
            1 -> { toggleVioTracking(); renderButtons() }
            2 -> { if (liveMesh.active) stopLiveMesh() else startLiveMesh(); renderButtons() }
            3 -> { toggleLivePoseMode(); renderButtons() }
        }
        Mode.CAMERA -> when (i) {
            0 -> processor.command(if (calibCollecting()) Cmd.CALIB_STOP else Cmd.CALIB_START, done = show)
            1 -> processor.command(Cmd.CALIB_CAPTURE, done = show)
            2 -> processor.command(Cmd.CALIB_RESET, done = show)
            3 -> processor.command(Cmd.FORGET_INTRINSICS, done = show)
        }
        Mode.LASER -> when (i) {
            0 -> processor.command(if (planeActive) Cmd.PLANE_STOP else Cmd.PLANE_START, done = show)
            1 -> processor.command(Cmd.PLANE_FORCE, done = show)
            2 -> processor.command(Cmd.FORGET_PLANE, done = show)
        }
        Mode.SCAN -> when (i) {
            0 -> {
                if (scanOn) {
                    userPausedScan = true
                    rangePausedByApp = false
                    processor.command(Cmd.SCAN_STOP, done = show)
                } else {
                    userPausedScan = false
                    processor.command(Cmd.SCAN_START, done = show)
                }
            }
            1 -> {
                val dir = File(getExternalFilesDir(null), "scans").apply { mkdirs() }
                val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".ply"
                val file = File(dir, name)
                processor.command(Cmd.EXPORT_PLY, file.absolutePath) { msg ->
                    renderStatus()
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                    if (msg.startsWith("exported")) shareScan(file)   // engine.rs export_ply
                }
            }
            2 -> processor.command(Cmd.CLOUD_CLEAR, done = show)
            3 -> if (photoDir == null) startPhotos() else stopPhotos()
        }
    }
}

internal fun MainActivity.readinessOf(r: FrameResult): Readiness {
    val st = settings
    val stereoLaserReady = stereoRig != null && st?.stereoLaserEnabled == true
    return Readiness(
        // Board & camera calibration steps are removed from the guided strip; saved
        // live_intrinsics.json + vendor intrinsics handle camera geometry automatically.
        // With stereo rig active, epipolar stereo laser removes focus-lock and laser-plane prerequisites.
        boardConfirmed = true,
        focusLocked = stereoLaserReady || info?.manualFocus != true || st?.manualFocus == true ||
            st?.focusMode != AppSettings.FocusMode.LOCKED,
        calibrated = true,
        planeReady = stereoLaserReady || r.flag(H.PLANE_OK),
    )
}

internal fun MainActivity.currentReadiness(): Readiness {
    processor.results.latest()?.let { readiness = readinessOf(it) }
    return readiness
}

internal fun MainActivity.modeFor(s: Step) = when (s) {
    Step.CALIBRATE -> when {
        calibActive -> Mode.CAMERA
        planeActive -> Mode.LASER
        else -> Mode.VIEW
    }
    Step.CAMERA -> Mode.CAMERA
    Step.LASER -> Mode.LASER
    Step.FUSION, Step.LASER_ONLY -> Mode.SCAN
    Step.BOARD, Step.FOCUS, Step.SPLAT, Step.DONE -> Mode.VIEW
}

internal fun MainActivity.openStep(s: Step) {
    if (expert) return
    if ((photoDir != null || splatSession != null) && s != wizard.step) {
        Toast.makeText(this, "Finish or Discard the active capture first", Toast.LENGTH_SHORT).show()
        return
    }
    if (s != wizard.step && readiness.isCalibStep(wizard.step) && !readiness.isCalibStep(s)) {
        confirmLeaveWithUnsavedPlane { openStepConfirmed(s) }
        return
    }
    openStepConfirmed(s)
}

internal fun MainActivity.openStepConfirmed(s: Step) {
    val prevStep = wizard.step
    val rd = currentReadiness()
    if (!wizard.open(s, rd)) {
        Toast.makeText(this, getString(R.string.step_locked, getString(stepLabel(rd.firstOpen))), Toast.LENGTH_SHORT).show()
    }
    if (wizard.step != prevStep) {
        if (planeRefitMarksRequested || processor.showPlaneRefitMarks) {
            processor.cancelAutoLaserPlaneRefit()
        }
        planeRefitMarksRequested = false
        // Always tear down VIO + any old-frame 3D box / pre-scan photos on every tab switch
        // so accumulated drift from a previous tab can never corrupt the next capture.
        cancelPendingAutoBox(updateUi = false)
        if (isProcessorReady && processor.targetTracker.isLocked) {
            clearTrackedTarget()
        }
        if (preScanVioActive || preScanPhotoSession != null) {
            preScanVioActive = false
            processor.preScanVioActive = false
            clearPreScanPhotos(deleteFiles = true)
        }
        if (wizard.step != Step.DONE) {
            resumeViewfinderAfterBackgroundWork()
        }
        stopVioAfterFinishedScan()
        b.fusionPreviewView.clearPreview()
        syncMinimapPreview()
        updateScanBoxBar()
    }
    syncSplatCameraMode()
    renderWizard()
}

/** Keep lens focus locked in Splat-Only when ArUco tags are active, or let metric K(D)-clamped Box AF own focus when locked on a 3D box. */
internal fun MainActivity.shouldForceSplatAutofocus(inSplat: Boolean): Boolean =
    CaptureModePolicy.evaluate(captureModeState(inSplat = inSplat)).forceSplatAutofocus

internal fun MainActivity.syncSplatCameraMode() {
    val st = settings ?: return
    val decision = CaptureModePolicy.evaluate(captureModeState(st))
    val suppressLaser = decision.suppressLaser
    val wantAf = decision.forceSplatAutofocus
    val camChanged = camera.forceAutofocus != wantAf
    camera.forceAutofocus = wantAf
    if (camChanged) {
        camera.applySettings(effectiveCameraSettings(st, suppressLaser))
    }
    processor.laserSuppressed = suppressLaser
    processor.liveLaserCnnEnabled = false
    processor.stereoLaserEnabled = decision.enableStereoLaser
    if (suppressLaser) processor.lastStereoLaser = null
    if (isBindingReady) {
        b.overlay.showLaserAfCrosshair = decision.showLaserAfCrosshair
    }
    syncRangeSettings()
    if (suppressLaser != splatLaserSuppressed) {
        splatLaserSuppressed = suppressLaser
        processor.configure(nativeConfigForCurrentStep(st, suppressLaser))
    }
    val inCalib = !expert && readiness.isCalibStep(wizard.step)
    val inBoardGuided = inCalib && st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED
    val inBoardFree = inCalib && st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_FREE
    val wasPlaneCalibrating = processor.stereoPlaneCalibrating
    processor.stereoPlaneCalibrating = inBoardFree && stereoRig != null && st.stereoLaserEnabled
    if (wasPlaneCalibrating && !processor.stereoPlaneCalibrating &&
        photoDir == null && splatSession == null && !processor.targetTracker.isLocked
    ) {
        // Leaving board-free laser calibration -> clear calibration-desk KFs
        // so desk keyframes never bleed into the next object Global BA.
        preScanVioActive = false
        processor.preScanVioActive = false
        vio?.resetLoopMap()
        processor.vioMemoryOverlay.clear()
        syncVioPointsAndPreScanUi()
        Log.i(TAG, "Cleared VIO calibration-desk loop & point memory on leaving board-free calibration")
    }
    if (!inBoardFree) planeRefitMarksRequested = false
    val apNow = processor.autoLaserPlane.lockedPlane
    val hasSavedVioPlane = apNow != null && !processor.hasUnsavedAutoPlane &&
        (apNow.source == AutoLaserPlane.SOURCE_VIO_SURFACE || apNow.source == AutoLaserPlane.SOURCE_VIO_ORBIT)
    val showRefitMarks = inBoardFree && stereoRig != null && st.stereoLaserEnabled &&
        (planeRefitMarksRequested || !hasSavedVioPlane)
    processor.showPlaneRefitMarks = showRefitMarks
    b.overlay.showPlaneRefitMarks = showRefitMarks
    vio?.setCalibrationRaCoActive(showRefitMarks)
    syncGpuClockLock()
    b.overlay.showLaserAfCrosshair = !suppressLaser &&
        !(isLiveMeshReady && liveMesh.active) &&
        st.focusMode == AppSettings.FocusMode.LIVE_LASER_AF
    syncLaserStraightnessOverlay()
    if (showRefitMarks && !fullRigCalibActive && !focusCurveActive && !vioStarting && vio?.tracking != true && !warmupActive) {
        ensureVioTrackingForPlaneRefit()
    }
    val liveMeshNeedsBoard = isLiveMeshReady && liveMesh.active &&
        livePoseMode == LiveMeshController.PoseMode.BOARD
    val zuptNeedsBoard = zuptCalibDialog?.isShowing == true || imuTrustCalibDialog?.isShowing == true
    val freehand = !expert && !captureBoard && !liveMeshNeedsBoard && !zuptNeedsBoard && !inBoardGuided && (
        wizard.step == Step.FUSION ||
            wizard.step == Step.LASER_ONLY ||
            wizard.step == Step.SPLAT ||
            inBoardFree ||
            wizard.step == Step.DONE
    )
    if (freehand != engineSkipBoard) {
        engineSkipBoard = freehand
        processor.setSkipBoard(freehand)
    }
}

internal fun MainActivity.stepLabel(s: Step): Int = when (s) {
    Step.CALIBRATE -> R.string.step_calibrate
    Step.BOARD -> R.string.step_board
    Step.FOCUS -> R.string.step_focus
    Step.CAMERA -> R.string.step_camera
    Step.LASER -> R.string.step_laser
    Step.FUSION -> R.string.step_fusion
    Step.LASER_ONLY -> R.string.step_laser_only
    Step.SPLAT -> R.string.step_splat
    Step.DONE -> if (lastCaptureKind == Step.DONE) R.string.step_fusion else stepLabel(lastCaptureKind)
}

/** The guided panel: step strip, title, what to do and how it goes, the buttons. */
internal fun MainActivity.renderWizard() {
    if (expert) return
    val r = processor.results.latest()
    val rd = r?.let { readinessOf(it) } ?: readiness
    readiness = rd
    val step = wizard.update(rd)
    syncSplatCameraMode()
    if (modeFor(step) != mode) {
        // setMode renders the panel itself, from a newer frame than r
        setMode(modeFor(step), keepSession = true)
        return
    }
    val st = settings ?: return

    val isCalibStep = rd.isCalibStep(step)
    STEPS.forEachIndexed { i, s ->
        val current = (s == Step.CALIBRATE && isCalibStep) ||
            step == s ||
            (step == Step.DONE && s == lastCaptureKind)
        val mark = when {
            current -> "● "
            rd.done(s) -> "✓ "
            else -> ""
        }
        stepViews[i].setIfChanged(mark + getString(stepLabel(s)))
        stepViews[i].setTextColor(if (current) Color.WHITE else if (rd.done(s)) DONE_COLOR else TODO_COLOR)
    }
    b.calibPanel.visibility = if (isCalibStep) View.VISIBLE else View.GONE
    if (isCalibStep) {
        syncingCalibControls = true
        val wfId = if (st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
            R.id.calibModeBoard
        } else {
            R.id.calibModeBoardFree
        }
        if (b.calibWorkflowToggle.checkedButtonId != wfId) {
            b.calibWorkflowToggle.check(wfId)
        }
        val fmId = when (st.focusMode) {
            AppSettings.FocusMode.LOCKED -> R.id.calibFocusLocked
            AppSettings.FocusMode.LIVE_LASER_AF -> R.id.calibFocusLaser
            AppSettings.FocusMode.BOX_AF -> R.id.calibFocusBox
            AppSettings.FocusMode.FOCUS_SWEEP -> R.id.calibFocusSweep
        }
        if (b.calibFocusToggle.checkedButtonId != fmId) {
            b.calibFocusToggle.check(fmId)
        }
        val allowModeSwitch = !focusCurveActive && !fullRigCalibActive
        b.calibWorkflowToggle.isEnabled = allowModeSwitch
        b.calibFocusToggle.isEnabled = allowModeSwitch
        for (idx in 0 until b.calibWorkflowToggle.childCount) {
            b.calibWorkflowToggle.getChildAt(idx).isEnabled = allowModeSwitch
        }
        for (idx in 0 until b.calibFocusToggle.childCount) {
            b.calibFocusToggle.getChildAt(idx).isEnabled = allowModeSwitch
        }
        syncingCalibControls = false
    }

    fun f(slot: Int) = r?.get(slot) ?: Float.NaN
    fun msg(key: String) = messages.optString(key, "").let { if (it.isEmpty()) "" else "\n$it" }
    val title: Int
    val body: String
    when (if (isCalibStep) Step.CALIBRATE else step) {
        Step.CALIBRATE -> {
            val d = camera.focusDiopters
            val kFocus = messages.optDouble("k_focus").toFloat()
            val boardPlane = readBoardPlaneSummaryCached()
            val laserD = processor.lastLaserFocusDiopters
            val hasLaserD = laserD.isFinite() && laserD > 0.2f

            if (fullRigCalibActive) {
                title = R.string.title_calibrate_board
                val ui = fullRigCalib.uiState()
                val snap = fullRigCalib.domeSnapshot()
                body = formatFullRigBody(ui, snap)
                acts = fullRigActions(ui)
            } else if (st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
                title = R.string.title_calibrate_board
                val board = st.board
                val boardName = AppSettings.BOARD_PRESETS.firstOrNull { it.board == board }?.label
                    ?: "${board.squaresX}×${board.squaresY} · ${board.squareMm} mm"
                val corners = f(H.N_CORNERS).let { if (it.isNaN()) 0 else it.toInt() }
                val markers = f(H.N_MARKERS).let { if (it.isNaN()) 0 else it.toInt() }
                val boardLine = when {
                    r?.flag(H.DETECTED) == true ->
                        "✓ Board ($boardName): $corners corners (%.2f px)".format(Locale.US, f(H.REPROJ_RMS))
                    markers >= 2 ->
                        "⚠ Board ($boardName): $markers markers, 0 corners — tap Board"
                    else ->
                        "○ Board ($boardName): point camera at printed ChArUco board"
                }
                val focusLine = when {
                    st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus -> {
                        val kNote = if (!kFocus.isNaN() && kotlin.math.abs(kFocus - st.focusDiopters) > 0.25f) {
                            " · K saved @ ${focusText(kFocus)}"
                        } else ""
                        "✓ Focus: Locked ${focusText(st.focusDiopters)}$kNote"
                    }
                    !st.manualFocus && st.focusMode == AppSettings.FocusMode.LOCKED ->
                        "○ Focus: AF %s @ %s — tap Lock Focus".format(
                            getString(if (camera.focusSettled) R.string.focus_settled else R.string.focus_moving),
                            d?.let { focusText(it) } ?: "?",
                        )
                    else -> {
                        val fmModel = processor.focusIntrinsicsModel
                        val calRng = fmModel.calibratedRangeDiopters
                        val refD = kFocus.takeIf { it.isFinite() && it > 0.1f } ?: st.focusDiopters
                        if (calRng != null) {
                            "● Focus: %s · K(D) live %.0f–%.0f cm (ref %s)".format(
                                Locale.US, st.focusMode.label,
                                100.0 / calRng.second, 100.0 / calRng.first, focusText(refD),
                            )
                        } else {
                            "● Focus: ${st.focusMode.label} (ref ${focusText(refD)})"
                        }
                    }
                }
                val focusMoved = r?.flag(H.K_CALIBRATED) == true && r?.flag(H.K_OK) == false
                val kLine = when {
                    focusCurveActive -> {
                        val stopD = focusCurveStops.getOrElse(focusCurveIdx) { 3.0f }
                        val stopCm = (100f / stopD).toInt()
                        val boardDistMm = if (r?.flag(H.DETECTED) == true) f(H.DISTANCE) else Float.NaN
                        val distHint = if (boardDistMm.isFinite() && boardDistMm > 30f) {
                            val cm = (boardDistMm / 10f).toInt()
                            val diff = cm - stopCm
                            val cue = when {
                                kotlin.math.abs(diff) <= (stopCm * 0.28f).coerceAtLeast(6f) -> "✓ good distance"
                                diff < 0 -> "move farther"
                                else -> "move closer"
                            }
                            " · Board ${cm} cm ($cue)"
                        } else {
                            " · point at ChArUco board"
                        }
                        if (focusCurveWaitingToStart && !calibActive) {
                            "● Focus Curve %d/%d · Target ~%d cm (%.1f D)%s — lay board flat, tap Start Stop %d".format(
                                Locale.US, focusCurveIdx + 1, focusCurveStops.size, stopCm, stopD,
                                distHint, focusCurveIdx + 1,
                            )
                        } else {
                            val rms = f(H.CALIB_RMS)
                            val sides = focusCurveDome.tiltedSidesCovered()
                            "● Focus Curve %d/%d (~%d cm): %d/%d views · half-ball %d/8 sides · rms %s%s".format(
                                Locale.US, focusCurveIdx + 1, focusCurveStops.size, stopCm,
                                f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(), sides,
                                if (rms.isNaN()) "-" else "%.2f px".format(Locale.US, rms),
                                distHint,
                            ) + msg("calib")
                        }
                    }
                    calibActive -> {
                        val rms = f(H.CALIB_RMS)
                        val sides = focusCurveDome.tiltedSidesCovered()
                        "● Camera K: %d/%d views · half-ball %d/8 sides · rms %s".format(
                            Locale.US, f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(), sides,
                            if (rms.isNaN()) "-" else "%.2f px".format(Locale.US, rms),
                        ) + msg("calib")
                    }
                    focusMoved && processor.focusIntrinsicsModel.hasEmpiricalCurve &&
                        st.focusMode != AppSettings.FocusMode.LOCKED -> {
                        val calRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
                        if (calRng != null) {
                            "✓ Camera K: live K(D) active (%.0f–%.0f cm · %d stops)".format(
                                Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                processor.focusIntrinsicsModel.curveKnots.size,
                            )
                        } else {
                            "✓ Camera K: live K(D) active"
                        }
                    }
                    focusMoved ->
                        "⚠ Camera K: focus moved since calibration — relock K focus or tap Camera K"
                    else ->
                        "✓ Camera K: %s".format(messages.optString("intrinsics", "ready"))
                }
                val planeLine = when {
                    planeActive -> {
                        val rms = f(H.PLANE_RMS)
                        "● Laser Plane: %d/%d lines · spread %.2f · rms %s".format(
                            Locale.US, f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_SPREAD),
                            if (rms.isNaN()) "-" else "%.2f mm".format(Locale.US, rms),
                        ) + msg("plane")
                    }
                    r?.flag(H.PLANE_STALE) == true ->
                        "⚠ Laser Plane: stale (camera K changed) — tap Laser Plane"
                    boardPlane != null -> {
                        val rmsStr = if (boardPlane.second.isFinite()) " (%.2f mm RMS)".format(Locale.US, boardPlane.second) else ""
                        "✓ Laser Plane: Board Calib %.0f mm%s".format(Locale.US, boardPlane.first, rmsStr)
                    }
                    else ->
                        "○ Laser Plane: not calibrated — shine laser on board & tap Laser Plane"
                }
                body = "$boardLine\n$focusLine\n$kLine\n$planeLine"
                acts = when {
                    focusCurveActive && !calibActive -> listOf(
                        Act("Start Stop ${focusCurveIdx + 1}") { beginCurrentFocusCurveStopCapture() },
                        if (focusCurveIdx + 1 < focusCurveStops.size) {
                            Act("Skip Stop") { prepareFocusCurveStop(focusCurveIdx + 1) }
                        } else {
                            Act("Finish", enabled = focusCurveModel?.hasEmpiricalCurve == true) {
                                finishFocusCurveCalibration(completed = true)
                            }
                        },
                        Act("Cancel") { finishFocusCurveCalibration(completed = false) },
                        null,
                    )
                    focusCurveActive && calibActive -> listOf(
                        Act(getString(R.string.act_pause)) { processor.command(Cmd.CALIB_STOP) },
                        Act(getString(R.string.act_reset)) { processor.command(Cmd.CALIB_RESET) },
                        Act("Cancel") {
                            focusCurveCancelling = true
                            processor.command(Cmd.CALIB_STOP)
                        },
                        null,
                    )
                    planeActive -> listOf(
                        Act(getString(R.string.act_pause)) { processor.command(Cmd.PLANE_STOP) },
                        Act("Fit & Save", enabled = f(H.PLANE_LINES) >= 3f) {
                            processor.command(Cmd.PLANE_FORCE)
                        },
                        Act("Board") { chooseBoardOrImport(kFocus) },
                        null,
                    )
                    calibActive -> listOf(
                        Act(getString(R.string.act_pause)) { processor.command(Cmd.CALIB_STOP) },
                        Act(getString(R.string.act_reset)) { processor.command(Cmd.CALIB_RESET) },
                        Act("Board") { chooseBoardOrImport(kFocus) },
                        null,
                    )
                    else -> listOf(
                        Act("Laser Plane") {
                            ensureLaserOn()
                            processor.command(Cmd.PLANE_START) { msg ->
                                if (msg.isNotBlank()) status(msg)
                                renderWizard()
                            }
                        },
                        Act("Camera K") {
                            focusCurveDome.reset("HALF-BALL · CAMERA K", requiredSides = 6)
                            focusCurveLastCalibCount = 0
                            processor.command(Cmd.CALIB_START)
                        },
                        Act("Board / K") { chooseBoardOrImport(kFocus) },
                        if (st.focusMode == AppSettings.FocusMode.LOCKED) {
                            Act("Use Laser AF") { unlockFocus() }
                        } else {
                            Act("Lock Focus", enabled = d != null) { d?.let { lockFocus(it) } }
                        },
                    )
                }
            } else {
                title = R.string.title_calibrate_board_free
                val focusLine = buildString {
                    when (st.focusMode) {
                        AppSettings.FocusMode.LOCKED -> {
                            if (st.manualFocus) append("✓ Focus: Locked ${focusText(st.focusDiopters)}")
                            else append("○ Focus: AF @ ${d?.let { focusText(it) } ?: "?"} — aim laser & tap Laser AF Lock")
                        }
                        AppSettings.FocusMode.LIVE_LASER_AF -> {
                            val fmModel = processor.focusIntrinsicsModel
                            val calRng = fmModel.calibratedRangeDiopters
                            if (calRng != null) {
                                append("✓ Focus: Live Laser AF (%.0f–%.0f cm K(D) curve)".format(
                                    Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                ))
                            } else {
                                val refD = fmModel.refDiopters.takeIf { it.isFinite() && it > 0.1 }?.toFloat()
                                    ?: st.focusDiopters
                                append("✓ Focus: Live Laser AF (thin-lens @ ${focusText(refD)} — tap AF Curve)")
                            }
                        }
                        AppSettings.FocusMode.BOX_AF -> {
                            val fmModel = processor.focusIntrinsicsModel
                            val calRng = fmModel.calibratedRangeDiopters
                            if (calRng != null) {
                                append("✓ Focus: 3D Box AF (%.0f–%.0f cm K(D) curve · place box on capture tab)".format(
                                    Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                ))
                            } else {
                                val refD = fmModel.refDiopters.takeIf { it.isFinite() && it > 0.1 }?.toFloat()
                                    ?: st.focusDiopters
                                append("✓ Focus: 3D Box AF (thin-lens @ ${focusText(refD)} · place box on capture tab)")
                            }
                        }
                        AppSettings.FocusMode.FOCUS_SWEEP -> {
                            val fmModel = processor.focusIntrinsicsModel
                            val calRng = fmModel.calibratedRangeDiopters
                            append("✓ Focus: Sweep ${st.focusSweepNearCm}↔${st.focusSweepFarCm} cm @ %.1f D/s".format(Locale.US, st.focusSweepSpeedDps))
                            if (calRng != null) {
                                append(" · K(D) live (%.0f–%.0f cm)".format(
                                    Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                ))
                            }
                        }
                    }
                    if (hasLaserD) append(" · Laser @ ${focusText(laserD)}")
                }
                val stereoOn = stereoRig != null && st.stereoLaserEnabled
                val ap = processor.autoLaserPlane.lockedPlane
                val prog = processor.autoLaserPlane.lastProgress
                val vioSurf = processor.vioSurfaceCalibrator.lastStatus
                val vioOrb = processor.vioOrbitCalibrator.lastStatus
                val vioOv = processor.vioSurfaceCalibrator.lastOverlay
                val laserPausedNow = processor.laserSuppressed
                val vioNow = vio
                val vioCalibTag = when {
                    vioNow == null || !vioNow.tracking -> "VIO starting…"
                    !vioNow.initialized -> "VIO init — move gently"
                    else -> vioLoopLabel(vioNow, "VIO OK")
                }
                val stereoLine = when {
                    !stereoOn ->
                        "○ Stereo rig OFF — enable Wide + Ultrawide in Settings, or switch to Board-Guided"
                    ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_ORBIT -> {
                        val grade = ap.qualityGrade()
                        val icon = when (grade) {
                            AutoLaserPlane.QualityGrade.GOOD -> "✓"
                            AutoLaserPlane.QualityGrade.FAIR -> "◐"
                            AutoLaserPlane.QualityGrade.BAD -> "⚠"
                        }
                        val modeTag = when {
                            vioOrb.baSolving -> "VIO-orbit · solving 6-DoF BA…"
                            vioOrb.baPolished -> "VIO-orbit · 6-DoF BA"
                            else -> "VIO-orbit"
                        }
                        val extras = buildString {
                            append("Err ±%.2fmm".format(Locale.US, ap.residualMadMm))
                            if (ap.azimuthSpanDeg.isFinite()) append(" · Az %.0f°".format(Locale.US, ap.azimuthSpanDeg))
                            if (ap.activeBins > 0) append(" · ${ap.activeBins} angles")
                            if (ap.framesAccepted > 0) append(" · ${ap.framesAccepted} fr")
                            if (ap.deskMadMm.isFinite()) append(" · Desk ±%.2fmm".format(Locale.US, ap.deskMadMm))
                            val weak = ap.weakReasons()
                            if (weak.isNotEmpty() && grade != AutoLaserPlane.QualityGrade.GOOD) {
                                append(" · Fix: ${weak.take(2).joinToString(", ")}")
                            }
                        }
                        val jumpWarnLine = processor.pendingBaselineJumpWarning?.let { "\n${it.message()}" } ?: ""
                        "%s Laser Plane [%s · %s]: %.1f mm · Yaw %+.2f° · Roll %+.2f° · %s\n%s%s".format(
                            Locale.US, icon, grade.label, modeTag, ap.baselineMm, ap.yawDeg, ap.rollDeg, vioCalibTag, extras, jumpWarnLine,
                        )
                    }
                    ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_SURFACE -> {
                        val grade = ap.qualityGrade()
                        val icon = when (grade) {
                            AutoLaserPlane.QualityGrade.GOOD -> "✓"
                            AutoLaserPlane.QualityGrade.FAIR -> "◐"
                            AutoLaserPlane.QualityGrade.BAD -> "⚠"
                        }
                        val zStr = if (ap.zMinMm.isFinite() && ap.zMaxMm.isFinite() && ap.zMaxMm > ap.zMinMm) {
                            "%.0f–%.0fcm (%.0fmm)".format(Locale.US, ap.zMinMm / 10.0, ap.zMaxMm / 10.0, ap.zSpanMm)
                        } else {
                            "%.0fmm span".format(Locale.US, ap.zSpanMm)
                        }
                        val extras = buildString {
                            append("MAD %.2fmm".format(Locale.US, ap.residualMadMm))
                            if (ap.totalPoints > 0) append(" · Inl %.0f%%".format(Locale.US, ap.inlierFrac * 100.0))
                            append(" · Z $zStr")
                            if (ap.activeBins > 0) append(" · ${ap.activeBins} bins")
                            if (ap.azimuthSpanDeg.isFinite()) append(" · Az %.0f°".format(Locale.US, ap.azimuthSpanDeg))
                            if (ap.deskMadMm.isFinite()) append(" · Desk ±%.2fmm".format(Locale.US, ap.deskMadMm))
                            if (ap.maxBinBiasMm.isFinite()) append(" · Bias %.1fmm".format(Locale.US, ap.maxBinBiasMm))
                            if (ap.estErr30cmMm.isFinite()) append(" · @30cm ±%.1fmm".format(Locale.US, ap.estErr30cmMm))
                            if (ap.sigmaYawDeg.isFinite()) append(" · σYaw %.2f°".format(Locale.US, ap.sigmaYawDeg))
                            val weak = ap.weakReasons()
                            if (weak.isNotEmpty() && grade != AutoLaserPlane.QualityGrade.GOOD) {
                                append(" · Fix: ${weak.take(2).joinToString(", ")}")
                            }
                        }
                        val jumpWarnLine = processor.pendingBaselineJumpWarning?.let { "\n${it.message()}" } ?: ""
                        "%s Laser Plane [%s]: %.1f mm · Yaw %+.2f° · Roll %+.2f° · %s\n%s%s".format(
                            Locale.US, icon, grade.label, ap.baselineMm, ap.yawDeg, ap.rollDeg, vioCalibTag, extras, jumpWarnLine,
                        )
                    }
                    ap != null && vioOrb.framesAccepted > 0 ->
                        "◐ Stereo %.1f mm (Yaw %+.1f°) · VIO-Orbit %d/%d angles · %.0f°/%.0f° · %d fr%s · %s".format(
                            Locale.US, ap.baselineMm, ap.yawDeg,
                            vioOrb.sectorsPopulated, vioOrb.requiredSectors,
                            vioOrb.azimuthSpanDeg, vioOrb.requiredSpanDeg,
                            vioOrb.framesAccepted,
                            if (vioOrb.solving) " · solving…" else "",
                            vioCalibTag,
                        )
                    ap != null && (vioSurf.totalPoints > 0 || vioSurf.surfaceDetected) ->
                        "◐ Stereo %.1f mm (Yaw %+.1f° · ±%.1f) · VIO-Surf %d/%d bins · %.0f/%.0f mm · Az %.0f° · %d/%d pts · %s".format(
                            Locale.US, ap.baselineMm, ap.yawDeg, ap.residualMadMm,
                            vioSurf.activeBins, vioSurf.requiredBins, vioSurf.zSpanMm, vioSurf.requiredSpanMm,
                            vioSurf.azimuthSpanDeg, vioSurf.totalPoints, vioSurf.requiredPoints, vioCalibTag,
                        )
                    ap != null ->
                        "◐ Laser Plane [STEREO]: %.1f mm · Yaw %+.2f° · Roll %+.2f° (±%.1f mm) · %s — orbit any 3D object ≥60° to lock VIO-orbit".format(
                            Locale.US, ap.baselineMm, ap.yawDeg, ap.rollDeg, ap.residualMadMm, vioCalibTag,
                        )
                    vioNow == null || !vioNow.initialized ->
                        if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                            "○ 12–56cm Distance Sweep: %s (move gently, then sweep flat surface 12–56 cm & rotate ≥75°)".format(vioCalibTag)
                        } else {
                            "○ VIO-Orbit Plane: %s (move gently, then orbit any 3D object ≥60° across 3 angles)".format(vioCalibTag)
                        }
                    st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT && vioOrb.baSolving ->
                        "⏳ VIO-Orbit Plane: running 6-DoF Global BA on %d frames (%.0f°)… · %s".format(
                            Locale.US, vioOrb.framesAccepted, vioOrb.azimuthSpanDeg, vioCalibTag,
                        )
                    st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT && vioOrb.framesAccepted > 0 ->
                        "○ VIO-Orbit Plane: %d/%d angles · %.0f°/%.0f° · %d fr%s%s · %s".format(
                            Locale.US,
                            vioOrb.sectorsPopulated, vioOrb.requiredSectors,
                            vioOrb.azimuthSpanDeg, vioOrb.requiredSpanDeg,
                            vioOrb.framesAccepted,
                            if (vioOrb.solving) " · solving…" else "",
                            if (laserPausedNow) " · Laser OFF" else "",
                            vioCalibTag,
                        )
                    vioSurf.totalPoints > 0 || vioSurf.surfaceDetected || st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP ->
                        "○ 12–56cm Sweep Plane: %d/%d bins · %.0f/%.0f mm · Az %.0f° · %d/%d pts · %s%s".format(
                            Locale.US, vioSurf.activeBins, vioSurf.requiredBins, vioSurf.zSpanMm, vioSurf.requiredSpanMm,
                            vioSurf.azimuthSpanDeg, vioSurf.totalPoints, vioSurf.requiredPoints, vioCalibTag,
                            if (laserPausedNow) " · Laser OFF" else "",
                        )
                    vioOv?.surfaceDetected == true && laserPausedNow ->
                        "○ VIO-Orbit Plane: turn laser ON and orbit any 3D object ≥60° · %s".format(vioCalibTag)
                    else ->
                        "○ VIO-Orbit Plane: point laser at a 3D object (cube/box) & orbit ≥60°%s · %s".format(
                            if (laserPausedNow) " (laser OFF)" else "",
                            vioCalibTag,
                        )
                }
                val boardStale = r?.flag(H.PLANE_STALE) == true || (boardPlane != null && r != null && !r.flag(H.PLANE_OK))
                val saveStateTag = when {
                    ap == null || ap.source == AutoLaserPlane.SOURCE_STEREO -> ""
                    processor.hasUnsavedAutoPlane -> " · UNSAVED — tap Save Plane"
                    else -> " · Saved ✓"
                }
                val activePlaneLine = when {
                    st.stereoLaserDirect && ap != null -> {
                        val srcTag = when (ap.source) {
                            AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                            AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                            else -> "Stereo"
                        }
                        "Active plane: $srcTag Auto-Plane (%.1f mm%s)".format(Locale.US, ap.baselineMm, saveStateTag)
                    }
                    st.stereoLaserDirect ->
                        if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                            "Active plane: 12–56cm Sweep Auto-Plane (waiting for lock…)"
                        } else {
                            "Active plane: 3D Orbit Auto-Plane (waiting for lock…)"
                        }
                    boardPlane != null && boardStale && ap != null -> {
                        val srcTag = when (ap.source) {
                            AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                            AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                            else -> "Stereo"
                        }
                        "Active plane: $srcTag Auto-Plane (%.1f mm%s · Board Calib STALE)".format(Locale.US, ap.baselineMm, saveStateTag)
                    }
                    boardPlane != null && boardStale ->
                        "Active plane: Board Calib STALE (camera K changed) — recalibrate on Board tab"
                    boardPlane != null -> {
                        val rmsStr = if (boardPlane.second.isFinite()) ", %.2f mm RMS".format(Locale.US, boardPlane.second) else ""
                        "Active plane: Board Calib (%.0f mm%s)".format(Locale.US, boardPlane.first, rmsStr)
                    }
                    ap != null -> {
                        val srcTag = when (ap.source) {
                            AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                            AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                            else -> "Stereo"
                        }
                        "Active plane: $srcTag Auto-Plane (%.1f mm%s)".format(Locale.US, ap.baselineMm, saveStateTag)
                    }
                    else ->
                        if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                            "Active plane: Tap Refit Plane & sweep across 12–56 cm (Mode: ${st.boardFreePlaneMode.label})"
                        } else {
                            "Active plane: Tap Refit Plane & orbit any 3D object ≥60° (Mode: ${st.boardFreePlaneMode.label})"
                        }
                }
                body = "$focusLine\n$stereoLine\n$activePlaneLine"
                val isSweepMode = st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP
                val modeToggleLabel = if (isSweepMode) "Mode: 12–56cm" else "Mode: 3D Orbit"
                val hasSolvedVioPlane = ap != null && ap.source != AutoLaserPlane.SOURCE_STEREO
                val canSavePlane = hasSolvedVioPlane && (isSweepMode || (!vioOrb.baSolving && !vioOrb.solving))
                acts = if (planeRefitMarksRequested || processor.showPlaneRefitMarks) {
                    if (isSweepMode) {
                        listOf(
                            Act("Save Plane", enabled = canSavePlane) {
                                saveCurrentBoardFreeLaserPlane()
                            },
                            Act(modeToggleLabel, enabled = stereoOn) {
                                switchBoardFreePlaneMode()
                            },
                            Act("Reset", enabled = stereoOn) {
                                startCleanBoardFreePlaneRefit()
                            },
                            Act("Cancel") {
                                cancelBoardFreePlaneRefit()
                            },
                        )
                    } else {
                        listOf(
                            Act("Save Plane", enabled = canSavePlane) {
                                saveCurrentBoardFreeLaserPlane()
                            },
                            Act(
                                if (vioOrb.baSolving) "Solving BA…" else "Solve BA",
                                enabled = stereoOn && vioOrb.framesAccepted >= 20 && !vioOrb.baSolving && !vioOrb.solving,
                            ) {
                                if (!processor.triggerVioOrbitGlobalBaSolve()) {
                                    Toast.makeText(this, "Need ≥20 orbit frames across ≥3 angles first", Toast.LENGTH_SHORT).show()
                                }
                            },
                            Act(modeToggleLabel, enabled = stereoOn && !vioOrb.baSolving) {
                                switchBoardFreePlaneMode()
                            },
                            Act("Cancel") {
                                cancelBoardFreePlaneRefit()
                            },
                        )
                    }
                } else if (hasSolvedVioPlane && processor.hasUnsavedAutoPlane) {
                    listOf(
                        Act("Save Plane", enabled = canSavePlane) {
                            saveCurrentBoardFreeLaserPlane()
                        },
                        Act("Refit Plane", enabled = stereoOn) {
                            startCleanBoardFreePlaneRefit()
                        },
                        Act(modeToggleLabel, enabled = stereoOn) {
                            switchBoardFreePlaneMode()
                        },
                        Act("Cancel") {
                            cancelBoardFreePlaneRefit()
                        },
                    )
                } else {
                    listOf(
                        Act("Refit Plane", enabled = stereoOn) {
                            startCleanBoardFreePlaneRefit()
                        },
                        Act(modeToggleLabel, enabled = stereoOn) {
                            switchBoardFreePlaneMode()
                        },
                        if (st.focusMode == AppSettings.FocusMode.LOCKED) {
                            Act("Use Laser AF") { applyFocusMode(AppSettings.FocusMode.LIVE_LASER_AF) }
                        } else {
                            Act("AF Curve") { promptStartFocusCurveCalibration() }
                        },
                        when {
                            stereoOn && boardPlane != null ->
                                Act(if (st.stereoLaserDirect) "Use Board" else "Use Stereo") {
                                    AppSettings.saveStereoLaserDirect(this, forceAutoPlane = !st.stereoLaserDirect)
                                    applySettingsLive()
                                }
                            st.focusMode == AppSettings.FocusMode.LOCKED ->
                                Act("AF Curve") { promptStartFocusCurveCalibration() }
                            else ->
                                Act("Range / Sweep") { showRangeDialog() }
                        },
                    )
                }
            }
        }
        Step.BOARD, Step.FOCUS, Step.CAMERA, Step.LASER -> {
            title = R.string.title_calibrate_board
            body = ""
            acts = listOf(null, null, null, null)
        }
        Step.FUSION, Step.LASER_ONLY -> {
            title = R.string.title_fusion
            val open = photoDir != null
            val recFrames = hybridRecorder?.savedFrames ?: 0
            val skipped = processor.rangeSkippedFrames
            val laserPts = f(H.LASER_POINTS).let { if (it.isNaN()) 0 else it.toInt() }
            val vioText = when {
                tagTracker.enabled -> tagStatusSummary()
                vioStarting -> "VIO starting…"
                vio == null -> "VIO off"
                vio?.tracking != true -> "VIO paused"
                vio?.initialized == true -> vioLoopLabel(vio!!, "SuperVINS OK")
                else -> "SuperVINS init"
            }
            val targetCm = ((focusTargetMm() ?: 380.0) / 10.0).roundToInt()
            val tolCm = st.captureToleranceCm
            val loCm = (targetCm - tolCm).coerceAtLeast(8)
            val hiCm = targetCm + tolCm
            val rangeLabel = if (st.captureRangeEnabled && st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus) "±$tolCm cm" else "Off"
            val capturingNow = scanOpening || scanOn || (processor.recordingActive && !rangePausedByApp)
            val photoSession = if (open) activeFusionPhotos else preScanPhotoSession
            val hdCount = photoSession?.savedCount ?: 0
            val hdTag = if (hdCount > 0) " · $hdCount HD photos" else ""
            val line1 = when {
                open && scanOpening -> "Starting Fusion scan…"
                open && rangePausedByApp ->
                    "Paused (out of range · move to $loCm–$hiCm cm to resume) · $recFrames sweeps$hdTag ($skipped skipped)"
                open && capturingNow ->
                    "Fusion capturing · $recFrames sweeps$hdTag · $laserPts pts/frame"
                open -> "Paused · $recFrames sweeps$hdTag recorded"
                autoBoxStage == AutoBoxStage.PICK_LONG ->
                    "3D Box 1/2 (Long) — tap directly on the object in the viewfinder to mask it with FastSAM-S"
                autoBoxStage == AutoBoxStage.PREVIEW_LONG ->
                    "3D Box 1/2 (Long) masked — verify the green silhouette, then tap ✓ Next: 2/2 Wide (or tap the object to re-pick)"
                autoBoxStage == AutoBoxStage.PICK_WIDE || autoBoxView1 != null ->
                    "3D Box 2/2 (Wide) — turn ~90° to the widest side and tap directly on the object to mask & lock the 3D box"
                preScanVioActive && vio?.initialized == true -> {
                    val v = vio!!
                    "Pre-scan (laser OFF) · $hdCount HD photos · ${v.loopAnchorCount} KFs — orbit object, then tap Start Fusion."
                }
                preScanVioActive ->
                    "Pre-scan VIO warming up (laser OFF) — move gently around object to start mapping & photo capture"
                else -> getString(R.string.body_laser_only)
            }
            val stereoSuffix = stereoRig?.let { rig ->
                val sl = processor.lastStereoLaser
                val ap = processor.autoLaserPlane.lockedPlane
                val slStr = when {
                    preScanVioActive -> ""
                    processor.usingCalibratedPlane -> {
                        val bp = readBoardPlaneSummaryCached()
                        if (bp != null) " · Plane: Board %.0fmm".format(Locale.US, bp.first) else " · Plane: Board Calib"
                    }
                    ap != null && processor.recordingActive ->
                        " · Plane %.1fmm (LOCKED %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                    ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_SURFACE ->
                        " · Plane %.1fmm (VIO-surf %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                    ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_ORBIT ->
                        " · Plane %.1fmm (VIO-fit %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                    ap != null ->
                        " · Plane %.1fmm (±%.1fmm %s)".format(Locale.US, ap.baselineMm, ap.residualMadMm, ap.qualityGrade().label)
                    sl != null && sl.planeDeltaMedianMm.isFinite() ->
                        " · Stereo ${sl.pointCount} pts (Δ%+.1f mm)".format(Locale.US, sl.planeDeltaMedianMm)
                    sl != null && sl.pointCount > 0 ->
                        " · Stereo ${sl.pointCount} pts (fitting plane…)"
                    else -> ""
                }
                val clipStr = if (st.laserMaxDepthCm < 110) " · Clip ≤${st.laserMaxDepthCm}cm" else ""
                val depthStr = if (stereoDepth.enabled) {
                    val fg = stereoDepth.freshSnapshot(maxAgeMs = 1000L)?.foreground
                    val vol = stereoDepth.lockedVolume
                    buildString {
                        if (fg != null) append(" · Obj %.0fcm".format(Locale.US, fg.zMeanM * 100f))
                        if (vol != null) append(" · Box ${vol.sizeSummary}")
                    }
                } else ""
                val vioTag = when {
                    vio?.stereoSuperVinsRig != null && vio?.stereoVioCamera != null && processor.wideVioPausedByBoxLaser ->
                        "UW-VIO (in box)"
                    vio?.stereoSuperVinsRig != null && vio?.stereoVioCamera != null -> "Stereo-UW-VIO"
                    vio?.stereoSuperVinsRig != null -> "Stereo-VIO"
                    vio?.stereoVioCamera != null -> "UW-VIO"
                    else -> "Wide-VIO"
                }
                " · Stereo %.1fmm (%s)%s%s%s".format(Locale.US, rig.baselineMm, vioTag, slStr, clipStr, depthStr)
            } ?: ""
            val sw = processor.focusSweep.latest
            val liveLaserD = processor.lastLaserFocusDiopters
            val boxFocusD = processor.lastBoxFocusDiopters
            val kdLiveTag = if (processor.focusIntrinsicsModel.hasEmpiricalCurve) " · K(D)" else ""
            val meshSlice = processor.targetTracker.latestMeshSlice
            val hasRoughMesh = processor.targetTracker.roughMesh != null
            val afHealth = liveLaserAfHealth(st)
            val focusNote = when {
                processor.boxAutofocusEnabled && hasRoughMesh && meshSlice != null && meshSlice.valid && boxFocusD.isFinite() && boxFocusD > 0.2f -> {
                    val tag = when {
                        meshSlice.liveLaserTrimmed -> "Mesh×Laser AF"
                        meshSlice.onLaserPlane -> "Mesh×Plane AF"
                        else -> "Mesh Front AF"
                    }
                    "$tag ${(100f / boxFocusD).roundToInt()} cm$kdLiveTag"
                }
                processor.boxAutofocusEnabled && processor.targetTracker.isLocked && boxFocusD.isFinite() && boxFocusD > 0.2f ->
                    "Box AF ${(100f / boxFocusD).roundToInt()} cm$kdLiveTag"
                processor.boxAutofocusEnabled && processor.targetTracker.isLocked ->
                    "${if (hasRoughMesh) "Mesh" else "Box"} AF (region)$kdLiveTag"
                processor.boxAutofocusEnabled ->
                    "Mesh/Box AF (aim & tap Rough Mesh 1/${RoughMeshBuilder.TARGET_VIEWS})$kdLiveTag"
                sw.enabled && sw.sweeping -> "Laser Sweep ${sw.nearCm}↔${sw.farCm} cm (@ ${sw.activeCm} cm · ±%.2fD · ${sw.detectedDepthBins} depths)".format(Locale.US, sw.activeDofHalfBandD)
                sw.enabled && sw.detectedDepthBins > 0 -> "Laser AF ${sw.activeCm} cm (1 depth · no sweep)"
                sw.enabled -> "Laser Sweep (waiting for laser)"
                processor.liveLaserAfEnabled && afHealth != null ->
                    "⚠ ${afHealth.cueText}"
                processor.liveLaserAfEnabled && liveLaserD.isFinite() && liveLaserD > 0.2f ->
                    "Live Laser AF ${(100f / liveLaserD).roundToInt()} cm"
                processor.liveLaserAfEnabled -> "Live Laser AF (aim laser)"
                st.manualFocus -> "Focus $targetCm cm ($loCm–$hiCm cm)"
                else -> "Autofocus"
            }
            val npuBadge = if (!preScanVioActive && processor.lastLaserCnnActive) {
                " · NPU %.1fms".format(Locale.US, processor.lastLaserCnnMs)
            } else ""
            val line2 = "$vioText · $focusNote$stereoSuffix$npuBadge"
            if (proHud) {
                body = "$line1\n$line2"
                val poseBtnLabel = "Pose: " + tagTracker.mode.label
                acts = if (!open) {
                    listOf(
                        Act(getString(R.string.act_start_fusion)) { toggleScan(laserOnly = true) },
                        Act("Band $rangeLabel") { showRangeDialog() },
                        Act(if (liveMesh.active) "Close Mesh" else "Live Mesh") {
                            if (liveMesh.active) stopLiveMesh() else startLiveMesh()
                        },
                        Act(poseBtnLabel) { showTagModeDialog() },
                    )
                } else {
                    listOf(
                        Act(
                            getString(if (scanOpening || (!userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive))) R.string.act_pause else R.string.act_resume),
                            enabled = !scanOpening,
                        ) {
                            toggleScan(laserOnly = true)
                        },
                        Act(getString(R.string.act_finish), enabled = open) { finishLaserOnlyScan() },
                        Act(
                            when {
                                fusionPreviewExpanded -> "Camera"
                                arScanOverlayEnabled -> "AR: ON"
                                else -> "AR: OFF"
                            },
                        ) {
                            if (fusionPreviewExpanded) toggleFusionPreviewExpanded() else toggleArScanOverlay()
                        },
                        Act(getString(R.string.act_discard), enabled = open) { discardScan() },
                    )
                }
            } else {
                val (cue, cueColor) = when {
                    open && scanOpening -> "Starting scan…" to 0xFFCBD5E1.toInt()
                    open && rangePausedByApp -> "Out of range · move to $loCm–$hiCm cm" to 0xFFFDA4AF.toInt()
                    open && capturingNow && afHealth != null && afHealth.isError ->
                        "⚠ ${afHealth.cueText}" to afHealth.color
                    open && capturingNow -> "Capturing · $recFrames sweeps$hdTag · $laserPts pts" to 0xFFCBD5E1.toInt()
                    open -> "Paused · $recFrames sweeps$hdTag" to 0xFFCBD5E1.toInt()
                    autoBoxStage == AutoBoxStage.PICK_LONG -> "Box 1/2 · Tap object to mask" to 0xFFCBD5E1.toInt()
                    autoBoxStage == AutoBoxStage.PREVIEW_LONG -> "Box 1/2 masked · Tap ✓ Next" to 0xFFCBD5E1.toInt()
                    autoBoxStage == AutoBoxStage.PICK_WIDE || autoBoxView1 != null -> "Box 2/2 · Turn ~90° & tap object" to 0xFFCBD5E1.toInt()
                    preScanVioActive ->
                        "Pre-scan$hdTag (laser OFF) · Tap Start Scan when ready" to 0xFFCBD5E1.toInt()
                    afHealth != null ->
                        (if (afHealth.isError) "⚠ ${afHealth.cueText}" else afHealth.cueText) to afHealth.color
                    else ->
                        "Ready · Sweep slowly across object" to 0xFFCBD5E1.toInt()
                }
                body = cue
                b.cleanSmartCue.setIfChanged(cue)
                b.cleanSmartCue.setTextColor(cueColor)
                val toolsCnt = activeCleanToolsCount()
                b.cleanToolsBadge.visibility = if (toolsCnt > 0) View.VISIBLE else View.GONE
                if (toolsCnt > 0) b.cleanToolsBadge.setIfChanged(toolsCnt.toString())
                b.cleanIdleActionRow.visibility = if (!open) View.VISIBLE else View.GONE
                b.cleanRecActionRow.visibility = if (open) View.VISIBLE else View.GONE
                b.cleanSnapBtn.visibility = View.GONE
                if (!open) {
                    b.cleanShutterLabel.setIfChanged("Start Scan")
                    b.cleanShutterBtn.isEnabled = true
                    b.cleanShutterBtn.alpha = 1f
                } else {
                    val isRunningNow = scanOpening || (!userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive))
                    b.cleanPauseBtn.setIfChanged(if (isRunningNow) "⏸ Pause" else "▶ Resume")
                    b.cleanPauseBtn.isEnabled = !scanOpening
                    b.cleanPauseBtn.alpha = if (scanOpening) 0.5f else 1f
                    b.cleanFinishBtn.setIfChanged("■ Finish Scan")
                    b.cleanFinishBtn.isEnabled = true
                    b.cleanFinishBtn.alpha = 1f
                    b.cleanDiscardBtn.isEnabled = true
                }
                acts = emptyList()
            }
        }
        Step.SPLAT -> {
            title = R.string.title_splat
            val splat = splatSession
            val open = splat != null
            val running = splat != null && !splat.paused
            val count = splat?.savedCount ?: 0
            val maxPhotos = splat?.maxPhotos ?: splatMaxPhotosPref()
            val luckyMode = useLuckyFrameForSplat(info)
            val targetSize = splat?.takeIf { it.lastWidth > 0 }?.let { "${it.lastWidth}×${it.lastHeight}" }
                ?: if (luckyMode) {
                    val sz = analysisSize ?: info?.analysisSizes?.firstOrNull()
                    if (sz != null) "${sz.width}×${sz.height}" else "1920×1440"
                } else {
                    info?.let { selectedSplatStillSizes(it).firstOrNull() }?.let { "${it.width}×${it.height}" }
                        ?: "high-res"
                }
            val modeTag = if (luckyMode) "Lucky 60Hz" else "HD Still"
            val vioText = when {
                tagTracker.enabled -> tagStatusSummary()
                vioStarting -> "VIO starting…"
                vio == null -> "VIO off"
                vio?.tracking != true -> "VIO off (timer)"
                vio?.initialized == true -> vioLoopLabel(vio!!, "SuperVINS motion")
                else -> "SuperVINS init"
            }
            val stereoSplatNote = buildString {
                if (stereoRig != null && stereoDualStillsActive && !luckyMode) {
                    append(" · Stereo Rig %.1fmm (Wide+UW)".format(Locale.US, stereoRig!!.baselineMm))
                }
                if (stereoRig != null && stereoDepth.enabled) {
                    val seedCnt = stereoDepth.seedCloudSize()
                    if (seedCnt > 0) {
                        append(" · Seed ${seedCnt / 1000}k")
                    }
                }
            }
            val pairStr = if (splat != null && splat.secondarySavedCount > 0) {
                "${splat.primarySavedCount} pairs (${splat.savedCount} HD)"
            } else {
                "$count / $maxPhotos photos"
            }
            val blurNote = if ((splat?.rejectedBlurryCount ?: 0) > 0) " · -${splat!!.rejectedBlurryCount} blurry" else ""
            val domeNote = if (splat != null && splat.dome.coveredCount() > 0) {
                " · Dome ${splat.dome.coveredCount()}/${SplatDomeTracker.TOTAL_CELLS}"
            } else ""
            val line1 = when {
                running -> "Capturing $modeTag · $pairStr ($targetSize)$domeNote$blurNote"
                open -> "Paused · $pairStr ($targetSize)$domeNote"
                preScanVioActive && vio?.initialized == true -> {
                    val v = vio!!
                    "Pre-scan VIO active · ${v.loopAnchorCount} KFs — orbit object, then tap Start Splat"
                }
                preScanVioActive -> "Pre-scan VIO warming up — move gently around object to build 3D memory"
                else -> getString(R.string.body_splat)
            }
            val photoNote = when {
                camera.splatPhotometryLabel.isNotEmpty() -> camera.splatPhotometryLabel
                splatLockPhotometryPref() -> {
                    val shUs = splatMaxShutterUsPref()
                    val shStr = if (shUs > 0L) "≤1/${(1_000_000L / shUs)}s" else "Auto"
                    val afStr = if (splatLockFocusPref()) "+AF" else ""
                    "AE+AWB$afStr lock ($shStr)"
                }
                else -> "Free AE/AWB"
            }
            val splatFocusLabel = if (splatLockFocusPref()) {
                if (camera.splatFocusLockDiopters.isFinite()) "AF locked ${focusText(camera.splatFocusLockDiopters)}" else "AF lock on start"
            } else if (shouldForceSplatAutofocus(inSplat = true) || !st.manualFocus) {
                "AF settled"
            } else {
                "Focus ${focusText(st.focusDiopters)}"
            }
            val line2 = "$vioText · $modeTag $targetSize · $photoNote · $splatFocusLabel$stereoSplatNote"
            if (proHud) {
                body = "$line1\n$line2"
                val trackLabel = when {
                    vioStarting -> "Starting VIO…"
                    vio?.tracking == true -> "Stop VIO"
                    else -> "Track VIO"
                }
                val poseBtnLabel = "Pose: " + tagTracker.mode.label
                val setupBtnLabel = if (luckyMode) "Setup · 60Hz" else "Setup · $targetSize"
                acts = listOf(
                    Act(getString(if (running) R.string.act_pause else if (open) R.string.act_resume else R.string.act_start_splat)) {
                        toggleSplatCapture()
                    },
                    if (!open) Act(setupBtnLabel, enabled = info != null) {
                        showSplatCaptureSetupDialog()
                    }
                    else Act(getString(R.string.act_finish), enabled = count >= 3) { finishSplatScan() },
                    if (!open) Act(trackLabel, enabled = !vioStarting) { toggleVioTracking() }
                    else Act("Snap", enabled = count < maxPhotos) { snapSplatPhoto() },
                    if (!open) Act(poseBtnLabel) { showTagModeDialog() }
                    else if (running && splatLockPhotometryPref()) Act("Re-meter") { remeterActiveSplatPhotometry() }
                    else Act(getString(R.string.act_discard)) { discardSplatScan() },
                )
            } else {
                val cue = when {
                    running -> "Capturing · $pairStr$domeNote"
                    open -> "Paused · $pairStr$domeNote"
                    preScanVioActive -> "Pre-scan VIO active · Orbit, then Start Splat"
                    else -> "Orbit 360° around object ($targetSize)"
                }
                body = cue
                b.cleanSmartCue.setIfChanged(cue)
                b.cleanSmartCue.setTextColor(0xFFCBD5E1.toInt())
                b.cleanSplatInfoText.setIfChanged("$modeTag · $maxPhotos HD Photos")
                val toolsCnt = activeCleanToolsCount()
                b.cleanToolsBadge.visibility = if (toolsCnt > 0) View.VISIBLE else View.GONE
                if (toolsCnt > 0) b.cleanToolsBadge.setIfChanged(toolsCnt.toString())
                b.cleanIdleActionRow.visibility = if (!open) View.VISIBLE else View.GONE
                b.cleanRecActionRow.visibility = if (open) View.VISIBLE else View.GONE
                b.cleanSnapBtn.visibility = if (open) View.VISIBLE else View.GONE
                if (!open) {
                    b.cleanShutterLabel.setIfChanged("Start Splat")
                    b.cleanShutterBtn.isEnabled = true
                    b.cleanShutterBtn.alpha = 1f
                } else {
                    b.cleanPauseBtn.setIfChanged(if (running) "⏸ Pause" else "▶ Resume")
                    b.cleanPauseBtn.isEnabled = true
                    b.cleanPauseBtn.alpha = 1f
                    b.cleanFinishBtn.setIfChanged("■ Finish ($count)")
                    b.cleanFinishBtn.isEnabled = count >= 3
                    b.cleanFinishBtn.alpha = if (count >= 3) 1f else 0.45f
                    b.cleanSnapBtn.isEnabled = count < maxPhotos
                    b.cleanSnapBtn.alpha = if (count < maxPhotos) 1f else 0.45f
                    b.cleanDiscardBtn.isEnabled = true
                }
                acts = emptyList()
            }
        }
        Step.DONE -> {
            title = when {
                doneProcessingActive -> R.string.title_done_processing
                doneProcessingFailed -> R.string.title_done_failed
                else -> R.string.title_done_finished
            }
            body = copyNote
            val openCloudLabel = getString(R.string.act_open_cloud)
            when (lastCaptureKind) {
                Step.SPLAT -> {
                    val dir = splatFinishedDir
                    acts = listOf(
                        dir?.let { Act("Train Splat") { postProcessSession(it, splatOnly = true) } },
                        dir?.let { Act("Export to PC") { exportSplatSessionToPc(it) } },
                        Act(getString(R.string.act_new_scan)) { newScan() },
                        null,
                    )
                }
                Step.FUSION, Step.LASER_ONLY -> {
                    val res = laserOnlyExportResult
                    val fusionDir = fusionReadyDir?.takeIf {
                        it == exporting && File(it, SplatCaptureSession.MANIFEST_NAME).isFile
                    }
                    acts = if (fusionDir != null) {
                        listOf(
                            res?.splatName?.let { name -> Act(openCloudLabel) { openCloudView(name) } },
                            Act("Fuse & Mesh") { postProcessSession(fusionDir, splatOnly = false) },
                            res?.plyFile?.let { ply -> Act(getString(R.string.act_share_ply)) { shareScan(ply) } },
                            Act(getString(R.string.act_new_scan)) { newScan() },
                        )
                    } else {
                        listOf(
                            res?.splatName?.let { name -> Act(openCloudLabel) { openCloudView(name) } },
                            res?.plyFile?.let { ply -> Act(getString(R.string.act_share_ply)) { shareScan(ply) } },
                            Act(getString(R.string.act_new_scan)) { newScan() },
                            res?.stlFile?.let { stl -> Act("Save & Share STL") { saveAndShareStl(stl.absolutePath) } },
                        )
                    }
                }
                else -> {
                    val uri = copied?.scanUri
                    val sessionDir = fusionReadyDir?.takeIf {
                        it == exporting && (File(it, "frames.csv").isFile || File(it, "session.json").isFile)
                    }
                    acts = listOf(
                        sessionDir?.let { Act("Fuse & Mesh") { postProcessSession(it, splatOnly = false) } },
                        Act(getString(R.string.act_new_scan)) { newScan() },
                        uri?.let { Act(getString(R.string.act_share_ply)) { sharePly(it) } },
                        null,
                    )
                }
            }
            renderDoneStatusCard(title, body)
        }
    }
    b.stepTitle.setIfChanged(getString(title))
    b.status.setIfChanged(body)
    listOf<Button>(b.action1, b.action2, b.action3, b.action4).forEachIndexed { i, btn ->
        val a = acts.getOrNull(i)
        // the buttons a step has share the row
        btn.visibility = if (a == null) View.GONE else View.VISIBLE
        btn.setIfChanged(a?.label ?: "")
        btn.isEnabled = a?.enabled == true
    }
    if (!proHud && !expert) {
        if (isCalibStep) {
            b.cleanIdleActionRow.visibility = View.GONE
            b.cleanRecActionRow.visibility = View.GONE
            b.cleanCalibActionRow.visibility = View.VISIBLE
            val dp = resources.displayMetrics.density
            // Segmented Board-Free | Board-Guided pill styling
            val isBoardFree = st.calibWorkflow != AppSettings.CalibWorkflow.BOARD_GUIDED
            val wfKey = if (isBoardFree) "free" else "board"
            if (lastCalibWorkflowUiKey != wfKey) {
                lastCalibWorkflowUiKey = wfKey
                val activePill = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(0xFFF8FAFC.toInt())
                }
                b.cleanCalibBoardFree.background = if (isBoardFree) activePill else null
                b.cleanCalibBoardFree.setTextColor(if (isBoardFree) 0xFF0B0D12.toInt() else 0xFF94A3B8.toInt())
                b.cleanCalibBoardFree.setTypeface(null, if (isBoardFree) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
                b.cleanCalibBoardGuided.background = if (!isBoardFree) activePill else null
                b.cleanCalibBoardGuided.setTextColor(if (!isBoardFree) 0xFF0B0D12.toInt() else 0xFF94A3B8.toInt())
                b.cleanCalibBoardGuided.setTypeface(null, if (!isBoardFree) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
            }
            // Populate Rig Health floating card (with real GOOD / FAIR / POOR grades)
            val boardPl = readBoardPlaneSummaryCached()
            val autoPl = processor.autoLaserPlane.lockedPlane
            val diodeMm = readDiodeOffsetCached()
            val (wideGradeA, stereoGradeA, curveGradeA) = readCalibGradesCached()
            val jumpWarn = processor.pendingBaselineJumpWarning
            val rigNow = stereoRig
            val autoGrade = autoPl?.qualityGrade()
            val autoIsStereoOnly = autoPl?.source == AutoLaserPlane.SOURCE_STEREO
            val autoPlaneReady = autoPl != null && !autoIsStereoOnly &&
                autoGrade == AutoLaserPlane.QualityGrade.GOOD
            val planeOk = (autoPlaneReady || (boardPl != null && !st.stereoLaserDirect)) && jumpWarn == null
            val planePoor = autoGrade?.name == "BAD" || jumpWarn != null
            val stereoLegacyMismatch = rigNow?.hasLegacyBaselineMismatch == true
            val anyPoor = planePoor ||
                stereoLegacyMismatch ||
                stereoGradeA?.grade == CalibrationQuality.Grade.POOR ||
                wideGradeA?.grade == CalibrationQuality.Grade.POOR ||
                curveGradeA?.grade == CalibrationQuality.Grade.POOR
            b.cleanCalibHealthBadge.setIfChanged(
                when {
                    jumpWarn != null -> "Check Plane"
                    anyPoor -> "Check Calib"
                    planeOk -> "Ready to Scan"
                    autoPl != null -> "Finish Plane"
                    else -> "Needs Plane"
                },
            )
            b.cleanCalibHealthBadge.setTextColor(
                when {
                    anyPoor -> 0xFFFDA4AF.toInt()
                    planeOk -> 0xFF6EE7B7.toInt()
                    else -> 0xFFFDE68A.toInt()
                },
            )
            b.cleanCalibHealthBadge.background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = 999f * dp
                setColor(
                    when {
                        anyPoor -> 0x33F43F5E
                        planeOk -> 0x2610B981
                        else -> 0x28F59E0B
                    },
                )
            }
            b.cleanCalibPlaneTitle.setIfChanged(
                when {
                    jumpWarn != null -> "⚠ Plane · Jump"
                    autoIsStereoOnly -> "◐ Plane · Stereo"
                    autoGrade != null -> "${if (autoGrade.name == "GOOD") "✓" else if (autoGrade.name == "FAIR") "◐" else "⚠"} Plane · ${autoGrade.label}"
                    boardPl != null -> "✓ Plane"
                    else -> "○ Plane"
                },
            )
            b.cleanCalibPlaneTitle.setTextColor(
                when {
                    jumpWarn != null || autoGrade?.name == "BAD" -> 0xFFFB7185.toInt()
                    autoIsStereoOnly || autoGrade?.name == "FAIR" -> 0xFFFBBF24.toInt()
                    planeOk -> 0xFF34D399.toInt()
                    else -> 0xFFFBBF24.toInt()
                },
            )
            b.cleanCalibPlaneVal.setIfChanged(
                when {
                    jumpWarn != null && autoPl != null -> "%.1f mm (%s)".format(Locale.US, autoPl.baselineMm, jumpWarn.shortTag())
                    autoIsStereoOnly && autoPl != null -> "%.1f mm · Refit".format(Locale.US, autoPl.baselineMm)
                    autoPl != null && processor.hasUnsavedAutoPlane -> "%.1f mm · Unsaved".format(Locale.US, autoPl.baselineMm)
                    autoPl != null && autoGrade == AutoLaserPlane.QualityGrade.FAIR -> "%.1f mm · Saved".format(Locale.US, autoPl.baselineMm)
                    autoPl != null -> "%.1f mm · Saved".format(Locale.US, autoPl.baselineMm)
                    boardPl != null -> "%.1f mm · Board".format(Locale.US, boardPl.first)
                    else -> "Tap Refit"
                },
            )
            b.cleanCalibStereoTitle.setIfChanged(
                when {
                    stereoLegacyMismatch -> "⚠ Stereo · Recalib"
                    stereoGradeA != null -> {
                        val icon = when (stereoGradeA.grade) {
                            CalibrationQuality.Grade.GOOD -> "✓"
                            CalibrationQuality.Grade.FAIR -> "◐"
                            CalibrationQuality.Grade.POOR -> "⚠"
                        }
                        "$icon Stereo · ${stereoGradeA.grade.label}"
                    }
                    rigNow != null -> "✓ Stereo"
                    else -> "○ Stereo"
                },
            )
            b.cleanCalibStereoTitle.setTextColor(
                when {
                    stereoLegacyMismatch || stereoGradeA?.grade == CalibrationQuality.Grade.POOR -> 0xFFFB7185.toInt()
                    stereoGradeA?.grade == CalibrationQuality.Grade.FAIR -> 0xFFFBBF24.toInt()
                    rigNow != null || stereoGradeA != null -> 0xFF34D399.toInt()
                    else -> 0xFF94A3B8.toInt()
                },
            )
            b.cleanCalibStereoVal.setIfChanged(
                when {
                    rigNow != null && stereoLegacyMismatch ->
                        "%.2f mm (old %.1f)".format(Locale.US, rigNow.protectedBaselineMm, rigNow.legacyFileBaselineMm)
                    rigNow != null ->
                        "%.2f mm".format(Locale.US, rigNow.baselineMm)
                    else -> "Mono"
                },
            )
            b.cleanCalibDiodeTitle.setIfChanged(if (diodeMm.isFinite()) "✓ Diode" else "◐ Diode")
            b.cleanCalibDiodeTitle.setTextColor(if (diodeMm.isFinite()) 0xFF34D399.toInt() else 0xFFFBBF24.toInt())
            b.cleanCalibDiodeVal.setIfChanged(
                if (diodeMm.isFinite()) "%+.0f mm".format(Locale.US, diodeMm) else "Learning",
            )
            val fmRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
            val kTag = when {
                curveGradeA != null -> "K(D) ${curveGradeA.grade.label}"
                wideGradeA != null -> "K ${wideGradeA.grade.label}"
                else -> null
            }
            val calibAfHealth = liveLaserAfHealth(st)
            val focusShort = when {
                calibAfHealth != null ->
                    (if (calibAfHealth.isError) "⚠ " else "") + calibAfHealth.cueText
                fmRng != null && kTag != null ->
                    "Focus: %s · %s (%.0f–%.0f cm)".format(Locale.US, st.focusMode.label, kTag, 100.0 / fmRng.second, 100.0 / fmRng.first)
                fmRng != null ->
                    "Focus: %s · K(D) %.0f–%.0f cm".format(Locale.US, st.focusMode.label, 100.0 / fmRng.second, 100.0 / fmRng.first)
                kTag != null ->
                    "Focus: %s · %s".format(Locale.US, st.focusMode.label, kTag)
                else ->
                    "Focus: ${st.focusMode.label}"
            }
            b.cleanCalibFocusText.setIfChanged(focusShort)
            b.cleanCalibFocusText.setTextColor(calibAfHealth?.color ?: 0xFF94A3B8.toInt())
            // Active calibration 1-line progress cue
            if (fullRigCalibActive || focusCurveActive || calibActive || planeActive) {
                val cueLine = body.lineSequence().firstOrNull { it.isNotBlank() } ?: "Calibrating…"
                b.cleanSmartCue.setIfChanged(cueLine)
                b.cleanSmartCue.setTextColor(0xFFCBD5E1.toInt())
            } else if (planeRefitMarksRequested) {
                val vioOrbSt = processor.vioOrbitCalibrator.lastStatus
                val vioCur = vio
                val solvedVio = autoPl != null && autoPl.source != AutoLaserPlane.SOURCE_STEREO
                val (cueLine, cueColor) = when {
                    vioOrbSt.baSolving ->
                        "⏳ Solving 6-DoF BA (%d fr · %.0f°)".format(
                            Locale.US, vioOrbSt.framesAccepted, vioOrbSt.azimuthSpanDeg,
                        ) to 0xFFFDE68A.toInt()
                    solvedVio && autoPl != null ->
                        "✓ %.1f mm (±%.2f mm · %s) — tap Save Plane".format(
                            Locale.US, autoPl.baselineMm, autoPl.residualMadMm, autoPl.qualityGrade().label,
                        ) to 0xFF6EE7B7.toInt()
                    vioCur == null || !vioCur.initialized ->
                        "Move gently to init VIO, then orbit object ≥60°" to 0xFFCBD5E1.toInt()
                    else ->
                        "Orbit: %d/%d angles · %.0f°/%.0f° · %d fr".format(
                            Locale.US, vioOrbSt.sectorsPopulated, vioOrbSt.requiredSectors,
                            vioOrbSt.azimuthSpanDeg, vioOrbSt.requiredSpanDeg, vioOrbSt.framesAccepted,
                        ) to 0xFFCBD5E1.toInt()
                }
                b.cleanSmartCue.setIfChanged(cueLine)
                b.cleanSmartCue.setTextColor(cueColor)
            }
            // Bind Clean Calibrate action pills directly to `acts`
            val calibBtns = listOf(b.cleanCalibAct1, b.cleanCalibAct2, b.cleanCalibAct3, b.cleanCalibAct4)
            calibBtns.forEachIndexed { i, tv ->
                val a = acts.getOrNull(i)
                tv.visibility = if (a == null) View.GONE else View.VISIBLE
                if (a != null) {
                    tv.setIfChanged(a.label)
                    tv.isEnabled = a.enabled
                    tv.alpha = if (a.enabled) 1f else 0.42f
                }
            }
        } else {
            b.cleanCalibActionRow.visibility = View.GONE
        }
    }
    updateScanBoxBar()
    syncVioPointsAndPreScanUi()
    applyCleanChromeVisibility()
}

internal fun MainActivity.renderDoneStatusCard(titleResId: Int, body: String) {
    if (!isBindingReady) return
    b.doneStatusTitle.setIfChanged(getString(titleResId))
    b.doneStatusSummary.setIfChanged(body)
    if (doneProcessingActive) {
        b.doneProgressSpinner.visibility = View.VISIBLE
        b.doneStatusBadge.visibility = View.GONE
        b.doneStatusTitle.setTextColor(0xFFF8FAFC.toInt())
        b.donePrimaryBtn.visibility = View.GONE
        b.doneSecondaryRow.visibility = View.GONE
        donePrimaryAction = null
        doneSecActions.fill(null)
        return
    }

    b.doneProgressSpinner.visibility = View.GONE
    b.doneStatusBadge.visibility = View.VISIBLE
    if (doneProcessingFailed) {
        b.doneStatusBadge.setIfChanged("!")
        b.doneStatusBadge.setBackgroundResource(R.drawable.bg_shutter_discard)
        b.doneStatusBadge.setTextColor(0xFFFDA4AF.toInt())
        b.doneStatusTitle.setTextColor(0xFFFDA4AF.toInt())
    } else {
        b.doneStatusBadge.setIfChanged("✓")
        b.doneStatusBadge.setBackgroundResource(R.drawable.bg_shutter_finish)
        b.doneStatusBadge.setTextColor(0xFF052E16.toInt())
        b.doneStatusTitle.setTextColor(0xFFF8FAFC.toInt())
        val doneDir = exporting
        if (doneDir != null && doneHapticFiredForDir != doneDir) {
            doneHapticFiredForDir = doneDir
            val hapticFlag = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R) {
                android.view.HapticFeedbackConstants.CONFIRM
            } else {
                android.view.HapticFeedbackConstants.LONG_PRESS
            }
            b.doneStatusCard.performHapticFeedback(hapticFlag)
        }
    }

    var primaryLabel: String? = null
    var primaryIsCloud = true
    var primaryAct: (() -> Unit)? = null
    val secList = ArrayList<Pair<String, () -> Unit>>(3)

    when (lastCaptureKind) {
        Step.SPLAT -> {
            val dir = splatFinishedDir
            if (!doneProcessingFailed && dir != null) {
                primaryLabel = "Train Splat"
                primaryIsCloud = false
                primaryAct = { postProcessSession(dir, splatOnly = true) }
                secList += "Export to PC" to { exportSplatSessionToPc(dir) }
            }
            secList += getString(R.string.act_new_scan) to { newScan() }
        }
        Step.FUSION, Step.LASER_ONLY -> {
            val res = laserOnlyExportResult
            val fusionDir = fusionReadyDir?.takeIf {
                it == exporting && File(it, SplatCaptureSession.MANIFEST_NAME).isFile
            }
            val splatName = res?.splatName
            if (splatName != null) {
                primaryLabel = getString(R.string.act_open_cloud)
                primaryIsCloud = true
                primaryAct = { openCloudView(splatName) }
            }
            if (fusionDir != null) {
                secList += "Fuse & Mesh" to { postProcessSession(fusionDir, splatOnly = false) }
            }
            res?.plyFile?.let { ply ->
                secList += getString(R.string.act_share_ply) to { shareScan(ply) }
            }
            if (fusionDir == null) {
                res?.stlFile?.let { stl ->
                    secList += "Save STL" to { saveAndShareStl(stl.absolutePath) }
                }
            }
            secList += getString(R.string.act_new_scan) to { newScan() }
        }
        else -> {
            val uri = copied?.scanUri
            val sessionDir = fusionReadyDir?.takeIf {
                it == exporting && (File(it, "frames.csv").isFile || File(it, "session.json").isFile)
            }
            if (sessionDir != null) {
                secList += "Fuse & Mesh" to { postProcessSession(sessionDir, splatOnly = false) }
            }
            if (uri != null) {
                secList += getString(R.string.act_share_ply) to { sharePly(uri) }
            }
            secList += getString(R.string.act_new_scan) to { newScan() }
        }
    }

    donePrimaryAction = primaryAct
    if (primaryLabel != null && primaryAct != null) {
        b.donePrimaryBtn.visibility = View.VISIBLE
        b.donePrimaryBtn.setIfChanged(primaryLabel)
        b.donePrimaryBtn.setBackgroundResource(
            if (primaryIsCloud) R.drawable.bg_shutter_finish else R.drawable.bg_shutter_primary,
        )
        b.donePrimaryBtn.setTextColor(
            if (primaryIsCloud) 0xFF052E16.toInt() else 0xFFFFFFFF.toInt(),
        )
    } else {
        b.donePrimaryBtn.visibility = View.GONE
    }

    val secBtns = listOf(b.doneSecBtn1, b.doneSecBtn2, b.doneSecBtn3)
    doneSecActions.fill(null)
    if (secList.isEmpty()) {
        b.doneSecondaryRow.visibility = View.GONE
    } else {
        b.doneSecondaryRow.visibility = View.VISIBLE
        secBtns.forEachIndexed { idx, tv ->
            val item = secList.getOrNull(idx)
            if (item != null) {
                tv.visibility = View.VISIBLE
                tv.setIfChanged(item.first)
                doneSecActions[idx] = item.second
            } else {
                tv.visibility = View.GONE
            }
        }
    }
}

internal fun MainActivity.focusText(d: Float) = if (d > 0.01f) "%.1f D (%.0f cm)".format(d, 100f / d) else "infinity"

internal fun MainActivity.pointsText(n: Float) = when {
    n.isNaN() -> "0"
    n >= 1e6f -> "%.1f M".format(n / 1e6f)
    n >= 1e3f -> "%.0f k".format(n / 1e3f)
    else -> n.toInt().toString()
}
