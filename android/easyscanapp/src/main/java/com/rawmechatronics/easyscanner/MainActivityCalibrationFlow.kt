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

import com.rawmechatronics.easyscanner.MainActivity.Act
import com.rawmechatronics.easyscanner.MainActivity.AutoBoxStage
import com.rawmechatronics.easyscanner.MainActivity.Companion.EXTRA_FOCUS_CURVE_CALIB
import com.rawmechatronics.easyscanner.MainActivity.Companion.EXTRA_PDAF_FOCUS_CALIB
import com.rawmechatronics.easyscanner.MainActivity.Companion.EXTRA_FULL_RIG_CALIB
import com.rawmechatronics.easyscanner.MainActivity.Companion.FOCUS_CURVE_KALIBR_BAK
import com.rawmechatronics.easyscanner.MainActivity.Companion.CALIB_SESSION_RESTORE_FILE
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Mode

internal fun MainActivity.confirmBoard() {
    val st = settings ?: return
    prefs().edit().putString("board_confirmed", st.board.key).apply()
    settings = AppSettings.load(this)
    syncTrackRoiQuotaToPipeline()
    wizard.completed(currentReadiness())
}

internal fun MainActivity.chooseBoard() {
    val presets = AppSettings.BOARD_PRESETS
    val labels = presets.map { it.label } + getString(R.string.board_other)
    AlertDialog.Builder(this)
        .setTitle(R.string.board_pick)
        .setItems(labels.toTypedArray()) { _, i ->
            if (i < presets.size) {
                AppSettings.saveBoard(this, presets[i].board)
                applySettingsLive()
                renderWizard()
            } else {
                startActivity(Intent(this, SettingsActivity::class.java))
            }
        }
        .show()
}

internal fun MainActivity.chooseBoardOrImport(kFocusDiopters: Float) {
    val presets = AppSettings.BOARD_PRESETS
    val labels = ArrayList<String>(presets.size + 6)
    presets.forEach { labels += it.label }
    val hasKFocus = !kFocusDiopters.isNaN() && kFocusDiopters > 0.1f
    if (hasKFocus) labels += "Use calibrated K focus (${focusText(kFocusDiopters)})"
    labels += "Full Rig Calib (On-Phone: Cam + Stereo + IMU)"
    labels += "Calibrate 20–60 cm Focus Curve (3 stops)"
    labels += "Calibrate PDAF Focus Distance (15 s)"
    labels += "Import Kalibr / Calibration values…"
    labels += getString(R.string.board_other)
    val extraStart = presets.size + (if (hasKFocus) 1 else 0)
    AlertDialog.Builder(this)
        .setTitle("Board & Calibration profiles")
        .setItems(labels.toTypedArray()) { _, i ->
            when {
                i < presets.size -> {
                    AppSettings.saveBoard(this, presets[i].board)
                    applySettingsLive()
                    renderWizard()
                }
                hasKFocus && i == presets.size -> lockFocus(kFocusDiopters)
                i == extraStart -> promptStartFullRigCalibration()
                i == extraStart + 1 -> promptStartFocusCurveCalibration()
                i == extraStart + 2 -> promptStartPdafFocusCalibration()
                i == extraStart + 3 -> {
                    stopVioAfterFinishedScan()
                    syncMinimapPreview()
                    startActivity(Intent(this, CalibrationActivity::class.java))
                }
                else -> startActivity(Intent(this, SettingsActivity::class.java))
            }
        }
        .show()
}

internal fun MainActivity.handleFocusCurveCalibIntent(intent: android.content.Intent?) {
    if (intent?.getBooleanExtra(EXTRA_FOCUS_CURVE_CALIB, false) != true) return
    intent.removeExtra(EXTRA_FOCUS_CURVE_CALIB)
    main.postDelayed({ promptStartFocusCurveCalibration() }, 450L)
}

internal fun MainActivity.handlePdafFocusCalibIntent(intent: android.content.Intent?) {
    if (intent?.getBooleanExtra(EXTRA_PDAF_FOCUS_CALIB, false) != true) return
    intent.removeExtra(EXTRA_PDAF_FOCUS_CALIB)
    main.postDelayed({ promptStartPdafFocusCalibration() }, 450L)
}

internal fun MainActivity.promptStartPdafFocusCalibration() {
    if (pdafCalibActive) {
        AlertDialog.Builder(this)
            .setTitle("PDAF Focus Calibration Running")
            .setMessage("Stop the active Dual-Pixel PDAF focus-distance calibration? Your existing saved focus curve will stay untouched.")
            .setPositiveButton("Stop Calibration") { _, _ -> finishPdafFocusCalibration(completed = false) }
            .setNegativeButton("Continue", null)
            .show()
        return
    }
    if (focusCurveActive || fullRigCalibActive) {
        showToast("Finish or cancel the active calibration first", Toast.LENGTH_SHORT)
        return
    }
    val curMap = processor.focusIntrinsicsModel.focusDistanceMap
    val curNote = if (curMap != null) {
        String.format(
            Locale.US,
            "\n\nCurrent PDAF focus map:\n  D_cmd = %.3f × (1/Z) %+.2f D\n  bias @30 cm: %+.2f D · MAD %.2f D (%d settled frames)",
            curMap.gain, curMap.offsetD, curMap.biasAtDistanceM(0.30), curMap.madD, curMap.sampleCount,
        )
    } else {
        "\n\nNot calibrated yet (Laser AF currently assumes raw 1/Z)."
    }
    AlertDialog.Builder(this)
        .setTitle("Dual-Pixel PDAF Focus Calibration (15 s)")
        .setMessage(
            "Measures your phone's exact VCM lens focus scale vs true metric distance so Live Laser AF, " +
                "3D Box AF, and Focus Sweep nail razor-sharp focus on every sweep.\n\n" +
                "How to do it (takes ~15 seconds):\n" +
                "• Point squarely at your flat ChArUco board with the board centered in the frame.\n" +
                "• Slowly move to each mark (~20, 25, 31, 39, 49 cm) and pause ~1 s at each mark until it turns ✓.\n" +
                "• Auto-saves after 5 marks (or tap Save after 3+). Your existing K(D) stops and Kalibr files stay intact." +
                curNote,
        )
        .setPositiveButton("Start (15 s)") { _, _ -> startPdafFocusCalibration() }
        .setNegativeButton("Cancel", null)
        .show()
}

internal fun MainActivity.startPdafFocusCalibration() {
    val st = settings ?: AppSettings.load(this)
    pdafOrigFocusMode = st.focusMode
    pdafOrigFocusDiopters = st.focusDiopters
    pdafOrigManualFocus = st.manualFocus
    pdafOrigWorkflow = st.calibWorkflow
    persistCalibSessionRestoreSnapshot(st)
    AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
    engineSkipBoard = false
    processor.setSkipBoard(false)
    pdafCalibrator.start()
    camera.setPdafCalibrationActive(true, normCx = 0.5f, normCy = 0.5f)
    wizard.open(Step.CALIBRATE, currentReadiness())
    applySettingsLive()
    renderWizard()
    status("PDAF Focus Calibration: point squarely at ChArUco board and move slowly 20–55 cm")
}

internal fun MainActivity.finishPdafFocusCalibration(completed: Boolean, showDialog: Boolean = true) {
    val wasActive = pdafCalibActive
    if (!wasActive) return
    val (solvedMap, failReason) = if (completed) pdafCalibrator.solve() else (null to "cancelled")
    val zoneDiag = pdafCalibrator.formatZoneDiagnostics()
    pdafCalibrator.stop()
    camera.setPdafCalibrationActive(false)
    AppSettings.saveCalibWorkflow(this, pdafOrigWorkflow)

    var saved = false
    if (completed && solvedMap != null) {
        val updated = processor.focusIntrinsicsModel.withFocusDistanceMap(solvedMap)
        saved = updated.saveToFile(File(filesDir, FocusIntrinsicsModel.FILE_NAME))
        if (saved) {
            Log.i(
                TAG,
                "Saved Dual-Pixel PDAF focus map: gain=%.4f offset=%+.3fD @30cm=%+.3fD mad=%.3fD n=%d bins=%d | %s".format(
                    Locale.US, solvedMap.gain, solvedMap.offsetD, solvedMap.biasAtDistanceM(0.30),
                    solvedMap.madD, solvedMap.sampleCount, solvedMap.binCount, zoneDiag,
                ),
            )
        }
    }
    val activeModel = processor.reloadFocusIntrinsicsModel()
    val restoreD = when {
        pdafOrigManualFocus -> pdafOrigFocusDiopters
        kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
        else -> null
    }
    applyFocusMode(pdafOrigFocusMode, lockDiopters = restoreD, notify = false)
    clearCalibSessionRestoreSnapshot()
    applySettingsLive()
    renderWizard()
    cachedCalibGradesKey = -1L

    if (!showDialog || isFinishing || isDestroyed) return
    val title = when {
        saved -> "PDAF Focus Distance Saved!"
        completed -> "PDAF Calibration Incomplete"
        else -> "PDAF Calibration Cancelled"
    }
    val body = if (saved && solvedMap != null) {
        val bias30 = solvedMap.biasAtDistanceM(0.30)
        val cmd30 = solvedMap.commandDioptersForDistanceM(0.30)
        val nominal30Cm = 100.0 / cmd30
        val nearCm = 100.0 / solvedMap.dTrueMax
        val farCm = 100.0 / solvedMap.dTrueMin
        String.format(
            Locale.US,
            "Dual-Pixel PDAF measured your VCM lens focus curve:\n\n" +
                "  D_cmd = %.3f × (1 / Z_true) %+.2f D\n" +
                "  At 30.0 cm true: commands %.2f D (%+.2f D vs nominal %.1f cm)\n" +
                "  Coverage: %.0f–%.0f cm (%d zones · %d settled frames)\n" +
                "  Residual MAD: %.3f D (max zone err %.3f D)\n\n" +
                "Now active across Live Laser AF, 3D Box AF, and Focus Sweep.\n\n%s",
            solvedMap.gain, solvedMap.offsetD,
            cmd30, bias30, nominal30Cm,
            nearCm, farCm, solvedMap.binCount, solvedMap.sampleCount,
            solvedMap.madD, solvedMap.maxErrD,
            activeModel.summaryText(),
        )
    } else if (completed) {
        "Could not fit PDAF focus map: ${failReason.ifBlank { "insufficient settled samples" }}\n\n" +
            "Your previous calibration was kept untouched."
    } else {
        "Dual-Pixel PDAF calibration cancelled. Your previous calibration was kept untouched."
    }
    AlertDialog.Builder(this)
        .setTitle(title)
        .setMessage(body)
        .setPositiveButton("OK", null)
        .show()
}

internal fun MainActivity.formatPdafCalibBody(ui: PdafFocusDistanceCalibrator.UiState): String {
    val liveLine = if (ui.liveBoardCm.isFinite() && ui.livePdafD.isFinite()) {
        val lockStr = if (ui.pdafSettled) "PDAF locked ✓" else "PDAF focusing…"
        String.format(
            Locale.US,
            "Board %.1f cm (%.2f D) · Lens %.2f D (%+.2f D) · %s",
            ui.liveBoardCm, 100.0 / ui.liveBoardCm, ui.livePdafD, ui.liveBiasD, lockStr,
        )
    } else if (ui.liveBoardCm.isFinite()) {
        String.format(Locale.US, "Board %.1f cm · waiting for lens focus telemetry…", ui.liveBoardCm)
    } else {
        "Point squarely at the ChArUco board (center it in frame)"
    }
    val fitLine = ui.previewMap?.let { m ->
        String.format(
            Locale.US,
            "\nFit preview: gain %.3f · offset %+.2f D (@30cm %+.2f D · MAD %.2f D)",
            m.gain, m.offsetD, m.biasAtDistanceM(0.30), m.madD,
        )
    } ?: ""
    return String.format(
        Locale.US,
        "● Dual-Pixel PDAF Focus Map (%d/%d zones · %d pts)\n%s\n%s\n%s%s",
        ui.filledZones, ui.targetZones, ui.totalSamples,
        ui.zoneBarText(),
        liveLine,
        ui.cue,
        fitLine,
    )
}

internal fun MainActivity.promptStartFocusCurveCalibration() {
    if (focusCurveActive) {
        AlertDialog.Builder(this)
            .setTitle("Focus Curve Calibration Running")
            .setMessage("Stop ${focusCurveIdx + 1}/${focusCurveStops.size} is in progress. Cancel calibration? Your existing saved focus curve will be kept untouched.")
            .setPositiveButton("Cancel Calibration") { _, _ ->
                if (calibActive) {
                    focusCurveCancelling = true
                    processor.command(Cmd.CALIB_STOP)
                } else {
                    finishFocusCurveCalibration(completed = false)
                }
            }
            .setNegativeButton("Continue", null)
            .show()
        return
    }
    val existing = processor.focusIntrinsicsModel
    val savedStops = existing.anchors.filter { it.source == "focus_curve" }.sortedByDescending { it.focusDiopters }
    if (savedStops.size >= 2 && existing.hasEmpiricalCurve) {
        val gapStops = existing.suggestedGapStops()
        val msg = StringBuilder()
        msg.append("Your saved focus curve already has ${savedStops.size} calibrated stops:\n")
        msg.append(existing.summaryText()).append("\n\n")
        msg.append("Suggested gap-fill stops (keeps all ${savedStops.size} existing stops and refines piecewise-linear K(D)):\n")
        gapStops.forEachIndexed { idx, dVal ->
            val cm = (100f / dVal).roundToInt()
            msg.append(String.format(Locale.US, "  %d. ~%d cm (%.2f D)\n", idx + 1, cm, dVal))
        }
        msg.append("\nHow to move (important!):\n")
        msg.append("• Lay the ChArUco board flat on a table.\n")
        msg.append("• Move the phone in a HALF-BALL (dome) shape over the board — tilting 30°–45° toward all sides while keeping the board in sight.\n")
        msg.append("• Follow the Half-Ball compass in the bottom-right corner until its tilted wedges turn green. Avoid sliding flat/parallel to the board.")
        AlertDialog.Builder(this)
            .setTitle("Fill Focus Curve Gaps (${savedStops.size} saved)")
            .setMessage(msg.toString())
            .setPositiveButton("Fill Gaps (+${gapStops.size})") { _, _ ->
                startFocusCurveCalibration(stops = gapStops, preserveExisting = true)
            }
            .setNeutralButton("Add 1 Stop / Redo…") { _, _ ->
                showFocusCurveCustomOptions()
            }
            .setNegativeButton("Cancel", null)
            .show()
        return
    }
    val msg = StringBuilder()
    msg.append("Calibrates Wide lens focus breathing & VCM center shift across 20–60 cm at 3 locked focus stops:\n\n")
    msg.append("  1. Near:  ~22 cm (4.5 D)\n")
    msg.append("  2. Mid:   ~33 cm (3.0 D)\n")
    msg.append("  3. Far:   ~55 cm (1.8 D)\n\n")
    msg.append("How to move for sharp accuracy:\n")
    msg.append("• Lay the ChArUco board FLAT on a table.\n")
    msg.append("• Move your phone in a HALF-BALL (dome) shape over it — tilting 30°–45° to the left, right, top, bottom & diagonals while keeping the board in sight.\n")
    msg.append("• Follow the live Half-Ball compass on screen until the tilted wedges turn green. Your Kalibr calibration is backed up and preserved.")
    if (existing.hasEmpiricalCurve || existing.factoryKalibrSlopePerD != null) {
        msg.append("\n\nCurrent model:\n").append(existing.summaryText())
    }
        AlertDialog.Builder(this)
            .setTitle("20–60 cm Autofocus Calibration")
            .setMessage(msg.toString())
            .setPositiveButton("Begin (3 stops)") { _, _ ->
                startFocusCurveCalibration(
                    stops = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS,
                    preserveExisting = false,
                )
            }
            .setNeutralButton("PDAF Distance (15 s)") { _, _ ->
                promptStartPdafFocusCalibration()
            }
            .setNegativeButton("Cancel", null)
            .show()
}

internal fun MainActivity.showFocusCurveCustomOptions() {
    val curD = camera.focusDiopters?.takeIf { it.isFinite() && it in 0.8f..8.0f }
    val options = ArrayList<Pair<String, () -> Unit>>()
    options.add("Calibrate Dual-Pixel PDAF Focus Distance (15 s · keeps K stops)" to {
        promptStartPdafFocusCalibration()
    })
    options.add("Add ~18 cm (5.5 D) close-up stop (keep saved)" to {
        startFocusCurveCalibration(floatArrayOf(5.5f), preserveExisting = true)
    })
    options.add("Add ~26 cm (3.8 D) mid-near stop (keep saved)" to {
        startFocusCurveCalibration(floatArrayOf(3.8f), preserveExisting = true)
    })
    options.add("Add ~42 cm (2.4 D) mid-far stop (keep saved)" to {
        startFocusCurveCalibration(floatArrayOf(2.4f), preserveExisting = true)
    })
    options.add("Add ~71 cm (1.4 D) far stop (keep saved)" to {
        startFocusCurveCalibration(floatArrayOf(1.4f), preserveExisting = true)
    })
    if (curD != null) {
        val rounded = (kotlin.math.round(curD * 10f) / 10f).coerceIn(1.0f, 7.5f)
        val cm = (100f / rounded).roundToInt()
        options.add(String.format(Locale.US, "Add current focus (~%d cm · %.1f D, keep saved)", cm, rounded) to {
            startFocusCurveCalibration(floatArrayOf(rounded), preserveExisting = true)
        })
    }
    options.add("Recalibrate all 3 stops from scratch (4.5 / 3.0 / 1.8 D)" to {
        startFocusCurveCalibration(FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS, preserveExisting = false)
    })
    AlertDialog.Builder(this)
        .setTitle("Focus Curve Stops")
        .setItems(options.map { it.first }.toTypedArray()) { _, which ->
            options[which].second.invoke()
        }
        .setNegativeButton("Cancel", null)
        .show()
}

internal fun MainActivity.startFocusCurveCalibration(
    stops: FloatArray = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS,
    preserveExisting: Boolean = false,
) {
    val st = settings ?: AppSettings.load(this)
    // Back up Kalibr live_intrinsics.json on disk so even an abrupt kill never loses it.
    val liveFile = File(filesDir, "live_intrinsics.json")
    val bakFile = File(filesDir, FOCUS_CURVE_KALIBR_BAK)
    if (liveFile.isFile && liveFile.length() > 20L) {
        runCatching { liveFile.copyTo(bakFile, overwrite = true) }
    }
    val kalibrAnchor = FocusIntrinsicsModel.readIntrinsicsAnchor(liveFile, defaultSource = "kalibr")
    focusCurveRefAnchor = kalibrAnchor
    val refD = kalibrAnchor?.focusDiopters ?: kFocusDiopters.takeIf { it.isFinite() && it > 0.1 } ?: 3.8
    val seedAnchors = if (preserveExisting) {
        val base = processor.focusIntrinsicsModel.anchors.toMutableList()
        if (kalibrAnchor != null && base.none { it.source != "focus_curve" && kotlin.math.abs(it.focusDiopters - kalibrAnchor.focusDiopters) < 0.2 }) {
            base.add(kalibrAnchor)
        }
        base.sortedBy { it.focusDiopters }
    } else {
        if (kalibrAnchor != null) listOf(kalibrAnchor) else emptyList()
    }
    focusCurveModel = FocusIntrinsicsModel(
        refDiopters = refD,
        focalLengthMm = processor.wideFocalLengthMm.toDouble(),
        anchors = seedAnchors,
        factoryInfinityFx960 = processor.focusIntrinsicsModel.factoryInfinityFx960,
        factoryInfinityFy960 = processor.focusIntrinsicsModel.factoryInfinityFy960,
        focusDistanceMap = processor.focusIntrinsicsModel.focusDistanceMap,
    )
    focusCurveOrigCalibViews = st.calibViews
    focusCurveOrigFocusMode = st.focusMode
    focusCurveOrigFocusDiopters = st.focusDiopters
    focusCurveOrigManualFocus = st.manualFocus
    focusCurveOrigWorkflow = st.calibWorkflow
    persistCalibSessionRestoreSnapshot(st)
    focusCurveStops = stops.copyOf()
    focusCurveIdx = 0
    focusCurveActive = true
    focusCurveWaitingToStart = true
    focusCurveCancelling = false

    // Enable ChArUco detection & use 40 views per stop for rock-solid fx/fy/cx/cy estimation.
    AppSettings.saveCalibViews(this, 40)
    AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
    engineSkipBoard = false
    processor.setSkipBoard(false)
    wizard.open(Step.CALIBRATE, currentReadiness())
    prepareFocusCurveStop(0)
}

/** Locks focus to stop [idx] and waits for the user to position the board and tap Start Stop N. */
internal fun MainActivity.prepareFocusCurveStop(idx: Int) {
    if (!focusCurveActive || idx !in focusCurveStops.indices) return
    focusCurveIdx = idx
    focusCurveWaitingToStart = true
    focusCurveCancelling = false
    val stopD = focusCurveStops[idx]
    val stopCm = (processor.focusIntrinsicsModel.trueDistanceMForCommandD(stopD.toDouble()) * 100.0).roundToInt()
    focusCurveDome.reset("STOP ${idx + 1}/${focusCurveStops.size} · ~${stopCm} cm", requiredSides = 6)
    focusCurveLastCalibCount = 0
    applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = stopD, notify = false)
    applySettingsLive()
    renderWizard()
    val guide = "Stop ${idx + 1}/${focusCurveStops.size}: Focus locked ~$stopCm cm (${focusText(stopD)}). Lay board flat, hold ~$stopCm cm above it & tap Start Stop ${idx + 1}"
    status(guide)
}

/** User tapped Start Stop N once the board is positioned at the target distance. */
internal fun MainActivity.beginCurrentFocusCurveStopCapture() {
    if (!focusCurveActive || calibActive) return
    focusCurveWaitingToStart = false
    focusCurveCancelling = false
    val stopD = focusCurveStops[focusCurveIdx]
    val stopCm = (processor.focusIntrinsicsModel.trueDistanceMForCommandD(stopD.toDouble()) * 100.0).roundToInt()
    focusCurveDome.reset("STOP ${focusCurveIdx + 1}/${focusCurveStops.size} · ~${stopCm} cm", requiredSides = 6)
    focusCurveLastCalibCount = 0
    lastIntrinsicsMtime = File(filesDir, "live_intrinsics.json").lastModified()
    processor.command(Cmd.CALIB_START)
    val guide = "Stop ${focusCurveIdx + 1}/${focusCurveStops.size} (~$stopCm cm): Move in a half-ball over the flat board (tilt 30–45° to all sides, keep board in sight)"
    status(guide)
    renderWizard()
}

internal fun MainActivity.onFocusCurveStopFinished() {
    val stopD = focusCurveStops.getOrNull(focusCurveIdx) ?: return
    val liveFile = File(filesDir, "live_intrinsics.json")
    val mt = liveFile.lastModified()
    if (mt > 0L && mt != lastIntrinsicsMtime) {
        lastIntrinsicsMtime = mt
        val solved = FocusIntrinsicsModel.readIntrinsicsAnchor(liveFile, defaultSource = "focus_curve")
        if (solved != null) {
            val reportedD = camera.focusDiopters?.takeIf {
                it.isFinite() && it > 0.2f && kotlin.math.abs(it - stopD) <= 0.35f
            }?.toDouble()
            val actualStopD = reportedD ?: stopD.toDouble()
            val anchor = solved.copy(focusDiopters = actualStopD, source = "focus_curve")
            // Immediate Stop-1 focal sanity check against Kalibr reference (±14%): catches
            // parallel/flat-only captures (e.g. fx inflated to 2029 vs real 1341) right away!
            val singleRefErr = FocusIntrinsicsModel.validateSingleStopAgainstRef(anchor, focusCurveRefAnchor)
            if (singleRefErr != null) {
                focusCurveWaitingToStart = true
                focusCurveDome.reset("RETRY STOP ${focusCurveIdx + 1} · HALF-BALL", requiredSides = 6)
                focusCurveLastCalibCount = 0
                renderWizard()
                Log.w(
                    TAG,
                    "Focus curve stop %d/%d failed focal sanity @ %.2f D (fx=%.1f fy=%.1f rms=%.2f): %s".format(
                        Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                        anchor.focusDiopters, anchor.fx, anchor.fy, anchor.rmsPx, singleRefErr,
                    ),
                )
                val warn = "Stop ${focusCurveIdx + 1}/${focusCurveStops.size} rejected: $singleRefErr"
                status(warn)
                showToast("Tilt more in a half-ball — stop rejected", Toast.LENGTH_LONG)
                if (!isFinishing && !isDestroyed) {
                    AlertDialog.Builder(this)
                        .setTitle("Stop ${focusCurveIdx + 1} Needs More Tilt")
                        .setMessage(
                            "$singleRefErr\n\n" +
                                "Tip: Lay the board flat on a table and arc the phone in a HALF-BALL (dome) " +
                                "over it — tilting 30°–45° toward left, right, top, and bottom while keeping the " +
                                "board in sight. Watch the Half-Ball compass turn green, then retry Stop ${focusCurveIdx + 1}.",
                        )
                        .setPositiveButton("Retry Stop ${focusCurveIdx + 1}", null)
                        .show()
                }
                return
            }
            val prevModel = focusCurveModel ?: FocusIntrinsicsModel(stopD.toDouble())
            val candidate = prevModel.withAnchor(anchor)
            // When filling gaps on an already-valid curve, reject only a genuinely broken stop
            // and log + show the exact diagnostic reason so the user sees what happened.
            if (prevModel.hasEmpiricalCurve && !candidate.hasEmpiricalCurve) {
                focusCurveWaitingToStart = true
                renderWizard()
                val reason = candidate.rejectionReason.ifBlank { "outlier stop" }
                Log.w(
                    TAG,
                    "Focus curve gap stop %d/%d rejected @ %.2f D (fx=%.1f fy=%.1f cx=%.1f cy=%.1f rms=%.2f): %s".format(
                        Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                        anchor.focusDiopters, anchor.fx, anchor.fy, anchor.cx, anchor.cy, anchor.rmsPx, reason,
                    ),
                )
                val warn = String.format(
                    Locale.US,
                    "Stop %d/%d (~%d cm) rejected (%s) — saved stops kept intact. Tap Start Stop %d to retry or Skip Stop",
                    focusCurveIdx + 1, focusCurveStops.size, (100f / stopD).roundToInt(), reason, focusCurveIdx + 1,
                )
                status(warn)
                showToast("Stop rejected: $reason", Toast.LENGTH_LONG)
                return
            }
            focusCurveModel = candidate
            Log.i(
                TAG,
                "Focus curve stop %d/%d solved @ %.2f D: fx=%.1f fy=%.1f cx=%.1f cy=%.1f rms=%.2f".format(
                    Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                    anchor.focusDiopters, anchor.fx, anchor.fy, anchor.cx, anchor.cy, anchor.rmsPx,
                ),
            )
            showToast(
                "Stop %d/%d saved (rms %.2f px)".format(Locale.US, focusCurveIdx + 1, focusCurveStops.size, anchor.rmsPx),
                Toast.LENGTH_SHORT,
            )
        }
        if (focusCurveIdx + 1 < focusCurveStops.size) {
            prepareFocusCurveStop(focusCurveIdx + 1)
        } else {
            finishFocusCurveCalibration(completed = true)
        }
    } else if (focusCurveCancelling) {
        finishFocusCurveCalibration(completed = false)
    } else {
        // User tapped Pause mid-stop: stay on this stop and let them reposition & tap Start Stop N again.
        focusCurveWaitingToStart = true
        renderWizard()
        status("Stop ${focusCurveIdx + 1}/${focusCurveStops.size} paused — tap Start Stop ${focusCurveIdx + 1} to resume or Cancel")
    }
}

internal fun MainActivity.restoreFocusCurveBackupIfNeeded() {
    val bakFile = File(filesDir, FOCUS_CURVE_KALIBR_BAK)
    if (bakFile.isFile && bakFile.length() > 20L) {
        runCatching {
            bakFile.copyTo(File(filesDir, "live_intrinsics.json"), overwrite = true)
            bakFile.delete()
        }
    }
}

/**
 * Persists the user's pre-calibration focus & workflow settings to disk before Full Rig or
 * Focus Curve calibration overrides `SharedPreferences` to `FocusMode.LOCKED` / `BOARD_GUIDED`.
 * If the app crashes or is killed mid-calibration, [restoreInterruptedCalibSettingsIfNeeded]
 * restores the exact prior settings on next launch so the lens never stays silently locked.
 */
internal fun MainActivity.persistCalibSessionRestoreSnapshot(st: AppSettings) {
    val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
    if (snapFile.isFile && snapFile.length() > 10L) return
    runCatching {
        val j = JSONObject().apply {
            put("focus_mode", st.focusMode.prefValue)
            put("manual_focus", st.manualFocus)
            put("focus_tenths", (st.focusDiopters * 10f).roundToInt().coerceIn(0, 100))
            put("calib_workflow", st.calibWorkflow.prefValue)
            put("calib_views", st.calibViews)
        }
        snapFile.writeText(j.toString())
    }
}

internal fun MainActivity.clearCalibSessionRestoreSnapshot() {
    runCatching {
        val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
        if (snapFile.exists()) snapFile.delete()
    }
}

internal fun MainActivity.restoreInterruptedCalibSettingsIfNeeded() {
    val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
    if (!snapFile.isFile) return
    runCatching {
        val j = JSONObject(snapFile.readText())
        val fm = AppSettings.FocusMode.fromPref(
            j.optString("focus_mode", null),
            manualFocus = j.optBoolean("manual_focus", false),
            boxAf = false,
            focusSweep = false,
        )
        val manual = j.optBoolean("manual_focus", false)
        val tenths = j.optInt("focus_tenths", 30).coerceIn(0, 100)
        val wf = AppSettings.CalibWorkflow.fromPref(
            j.optString("calib_workflow", null),
            stereoRigEnabled = prefs().getBoolean("stereo_rig_enabled", false),
        )
        val views = j.optInt("calib_views", -1)
        AppSettings.saveFocusMode(this, fm, lockDioptersTenths = if (manual || fm == AppSettings.FocusMode.LOCKED) tenths else null)
        if (fm != AppSettings.FocusMode.LOCKED && !manual) {
            prefs().edit().putBoolean("manual_focus", false).apply()
        }
        AppSettings.saveCalibWorkflow(this, wf)
        if (views >= 12) {
            AppSettings.saveCalibViews(this, views)
        }
        Log.i(TAG, "Restored pre-calibration settings after interrupted calibration: focus=${fm.prefValue}, workflow=${wf.prefValue}")
    }
    clearCalibSessionRestoreSnapshot()
}

internal fun MainActivity.finishFocusCurveCalibration(completed: Boolean) {
    focusCurveActive = false
    b.overlay.domeGuide = null
    restoreFocusCurveBackupIfNeeded()
    if (focusCurveOrigCalibViews >= 12) {
        AppSettings.saveCalibViews(this, focusCurveOrigCalibViews)
    }
    AppSettings.saveCalibWorkflow(this, focusCurveOrigWorkflow)
    val model = focusCurveModel
    var saved = false
    if (completed && model != null && model.hasEmpiricalCurve) {
        saved = model.saveToFile(File(filesDir, FocusIntrinsicsModel.FILE_NAME))
    }
    // Reload Kalibr refFocus + newly fitted multi-focus curve into FrameProcessor & VioRunner.
    runCatching {
        val f = File(filesDir, "live_intrinsics.json")
        if (f.isFile) {
            val d = JSONObject(f.readText()).optDouble("focus_diopters", Double.NaN)
            if (d.isFinite() && d > 0.01) kFocusDiopters = d
        }
    }
    val activeModel = processor.reloadFocusIntrinsicsModel()
    // Keep Focus Sweep or Box AF active if the user started from them; otherwise switch to Live Laser AF on save.
    val nextMode = when {
        !saved -> focusCurveOrigFocusMode
        focusCurveOrigFocusMode == AppSettings.FocusMode.FOCUS_SWEEP -> AppSettings.FocusMode.FOCUS_SWEEP
        focusCurveOrigFocusMode == AppSettings.FocusMode.BOX_AF -> AppSettings.FocusMode.BOX_AF
        else -> AppSettings.FocusMode.LIVE_LASER_AF
    }
    val restoreD = when {
        focusCurveOrigManualFocus -> focusCurveOrigFocusDiopters
        kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
        else -> null
    }
    applyFocusMode(
        nextMode,
        lockDiopters = restoreD,
        notify = false,
    )
    clearCalibSessionRestoreSnapshot()
    applySettingsLive()
    renderWizard()

    cachedCalibGradesKey = -1L
    val curveAssess = if (saved) CalibrationQuality.assessFocusCurve(activeModel) else null
    val title = when {
        saved && curveAssess != null -> "Focus Curve Saved · [${curveAssess.grade.label}]"
        saved -> "20–60 cm Autofocus Curve Saved!"
        completed -> "Focus Curve Rejected"
        else -> "Focus Curve Cancelled"
    }
    val bodyText = if (saved) {
        val gradeHeader = curveAssess?.let { a ->
            val why = if (a.reasons.isNotEmpty()) "\nNote: ${a.reasonsJoined}" else ""
            "Quality: ${a.grade.label} (${a.summary})$why\n\n"
        }.orEmpty()
        val modeMsg = when (nextMode) {
            AppSettings.FocusMode.FOCUS_SWEEP ->
                "Focus Sweep stays active with live K(D) across your calibrated range!"
            AppSettings.FocusMode.BOX_AF ->
                "3D Scan Box AF stays active with live K(D) across your calibrated range!"
            else ->
                "Active in Live Laser AF, 3D Box AF, and Focus Sweep — ready to scan across 20–60 cm!"
        }
        gradeHeader +
            "Saved to wide_focus_curve.json and active across Laser, Focus Sweep, Stereo Plane, Stereo SuperVINS, & Recording:\n\n" +
            activeModel.summaryText() +
            "\n\n$modeMsg"
    } else {
        val why = model?.rejectionReason?.takeIf { it.isNotBlank() }
            ?: "Need at least 2 solved stops spanning ≥ 0.8 D with plausible lens slopes."
        "Could not fit curve: $why\n\n" +
            "Your previous saved calibration was kept unchanged."
    }
    if (!isFinishing && !isDestroyed) {
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(bodyText)
            .setPositiveButton("OK", null)
            .show()
    }
}
internal fun MainActivity.ensureFullRigController(): FullRigCalibController {
    if (!isFullRigCalibReady) {
        fullRigCalib = FullRigCalibController(
            context = this,
            onStateChanged = {
                if (!isFinishing && !isDestroyed) {
                    b.overlay.domeGuide = if (fullRigCalib.active) fullRigCalib.domeSnapshot() else null
                    b.overlay.rigDualPreview = if (fullRigCalib.active) fullRigCalib.dualPreviewSnapshot() else null
                    b.overlay.postInvalidateOnAnimation()
                    renderWizard()
                }
            },
            onReviewReady = { result ->
                if (!isFinishing && !isDestroyed) {
                    showFullRigReviewDialog(result)
                }
            },
            onMessage = { msg ->
                if (!isFinishing && !isDestroyed) {
                    status(msg)
                    showToast(msg, Toast.LENGTH_LONG)
                }
            },
        )
    }
    return fullRigCalib
}

internal fun MainActivity.handleFullRigCalibIntent(intent: android.content.Intent?) {
    if (intent?.getBooleanExtra(EXTRA_FULL_RIG_CALIB, false) != true) return
    intent.removeExtra(EXTRA_FULL_RIG_CALIB)
    main.postDelayed({ promptStartFullRigCalibration() }, 450L)
}

internal fun MainActivity.promptStartFullRigCalibration() {
    if (fullRigCalibActive) {
        AlertDialog.Builder(this)
            .setTitle("Full Rig Calibration Running")
            .setMessage("Cancel the current on-phone rig calibration? No files have been overwritten yet.")
            .setPositiveButton("Stop Calibration") { _, _ -> finishFullRigCalibration(saved = false) }
            .setNegativeButton("Continue", null)
            .show()
        return
    }
    if (focusCurveActive) {
        showToast("Finish or cancel Focus Curve calibration first", Toast.LENGTH_SHORT)
        return
    }
    val rig = stereoRig
    val modeLabel = if (rig != null) {
        "Wide + Ultrawide Stereo Rig (${rig.widePhysicalId} + ${rig.uwPhysicalId})"
    } else {
        "Single Wide Camera + IMU"
    }
    val refD = kFocusDiopters.takeIf { it.isFinite() && it > 0.2 }
        ?: settings?.focusDiopters?.toDouble()?.takeIf { it.isFinite() && it > 0.2 }
        ?: 3.8
    val refCm = (100.0 / refD).roundToInt()
    val msg = buildString {
        append("Calibrates the entire $modeLabel directly on your phone — no PC or Kalibr needed:\n\n")
        append("1. IMU Noise (10 s, skippable)\n")
        append("   Lay the phone completely still on a table to measure sensor noise & gyro bias.\n\n")
        append("2. Half-Ball Camera + Stereo (at locked ~$refCm cm / %.1f D)\n".format(Locale.US, refD))
        append("   Lay the ChArUco board FLAT on a table and move the phone in a HALF-BALL (dome) shape over it — tilting 30°–45° across all sides while keeping the board in sight.\n\n")
        append("3. 6-DoF Camera ↔ IMU Dance (up to 35 s)\n")
        append("   With the board still flat and in sight, smoothly sweep a full half-ball + figure-8: tilt forward/back, roll left/right, twist/yaw, and translate. Tap Solve Now anytime after 15 s once you've covered the dome.\n\n")
        append("Your existing calibration files are backed up automatically before anything is saved (1-tap restore in Calibration screen). Manual exposure/shutter stays untouched.")
    }
    AlertDialog.Builder(this)
        .setTitle("Full On-Phone Rig Calibration")
        .setMessage(msg)
        .setPositiveButton("Begin Calibration") { _, _ -> startFullRigCalibration(refD) }
        .setNegativeButton("Cancel", null)
        .show()
}

internal fun MainActivity.startFullRigCalibration(refFocusD: Double) {
    val st = settings ?: AppSettings.load(this)
    fullRigOrigFocusMode = st.focusMode
    fullRigOrigFocusDiopters = st.focusDiopters
    fullRigOrigManualFocus = st.manualFocus
    fullRigOrigWorkflow = st.calibWorkflow
    fullRigOrigVioTracking = vio?.tracking == true
    persistCalibSessionRestoreSnapshot(st)

    if (calibActive) processor.command(Cmd.CALIB_STOP)
    if (planeActive) processor.command(Cmd.PLANE_STOP)
    stopVio()

    val ctrl = ensureFullRigController()
    val rig = stereoRig
    // Lock Wide focus at the chosen reference diopter (never touch manual exposure/shutter!).
    AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
    applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = refFocusD.toFloat(), notify = false)
    applySettingsLive()
    wizard.open(Step.CALIBRATE, currentReadiness())

    ctrl.start(
        board = st.board,
        hasStereo = rig != null,
        refFocusD = refFocusD,
        wideGuess = info?.guess ?: rig?.wideInfo?.guess,
        uwGuess = rig?.uwInfo?.guess,
        sensorOrientation = processor.sensorOrientation,
        wideCameraId = rig?.logicalCameraId,
        uwCameraId = rig?.uwPhysicalId,
        pairKey = rig?.pairKey,
        fixedBaselineMeters = rig?.protectedBaselineMeters ?: 0.0,
    )
    processor.rigCalibFrameHook = { tsNs, yBuf, yStride, w, h, uw ->
        ctrl.onStereoFrame(tsNs, yBuf, yStride, w, h, uw)
    }
    syncSplatCameraMode()
    renderWizard()
}

internal fun MainActivity.uwLiveDiag(ui: FullRigCalibController.UiState): String {
    if (!ui.stereoExpected) return "Live corners: Wide ${ui.liveWideCorners}"
    val luma = ui.uwMeanLuma
    val warn = when {
        ui.liveUwCorners >= 6 -> ""
        luma < 0 -> " · ⚠ no UW frame"
        luma >= 210 -> " · ⚠ UW overexposed (luma $luma/255 — lower UW ISO in Settings)"
        luma <= 25 -> " · ⚠ UW too dark (luma $luma/255 — raise UW exposure in Settings)"
        else -> " (UW luma $luma)"
    }
    return "Live corners: Wide ${ui.liveWideCorners} · UW ${ui.liveUwCorners}$warn"
}

internal fun MainActivity.formatFullRigBody(
    ui: FullRigCalibController.UiState,
    snap: DomeCoverageTracker.Snapshot?,
): String = buildString {
    val refCm = (100.0 / ui.refFocusDiopters).roundToInt()
    when (ui.phase) {
        FullRigCalibController.Phase.IMU_WAIT -> {
            append("● Step 1/3 · IMU Stationary Noise Floor (10 s)\n")
            append("Lay the phone completely flat & untouched on a solid table.\n")
            append("Tap Start 10s Still (or Skip IMU to keep existing noise profile).")
        }
        FullRigCalibController.Phase.IMU_RECORDING -> {
            val rem = (ui.imuTargetSec - ui.imuElapsedSec).coerceAtLeast(0.0)
            val stillText = if (ui.imuStillOk) "✓ phone still" else "⚠ movement detected — hold still!"
            append(String.format(Locale.US, "● Step 1/3 · Recording IMU: %.1f s left · %d samples\n", rem, ui.imuSamples))
            append("$stillText\nKeep phone untouched on the table.")
        }
        FullRigCalibController.Phase.STEREO_WAIT -> {
            val label = if (ui.stereoExpected) "Wide + UW Stereo" else "Wide Camera"
            append(String.format(Locale.US, "● Step 2/3 · Half-Ball %s (~%d cm · %.1f D)\n", label, refCm, ui.refFocusDiopters))
            append("Lay board FLAT on table. Move phone in a HALF-BALL over it (tilt 30–45° all sides, keep board in sight).\n")
            append(uwLiveDiag(ui))
        }
        FullRigCalibController.Phase.STEREO_COLLECTING -> {
            val views = if (ui.stereoExpected) ui.stereoPairs else ui.wideViews
            val sides = snap?.tiltedSidesCovered ?: 0
            val tilt = snap?.liveTiltDeg?.takeIf { it.isFinite() }?.let { String.format(Locale.US, "%.0f°", it) } ?: "--"
            val kind = if (ui.stereoExpected) "stereo pairs" else "views"
            append(String.format(Locale.US, "● Step 2/3 · Half-Ball: %d/%d %s · %d/8 sides · tilt %s\n", views, ui.stereoTarget, kind, sides, tilt))
            append("Move in a half-ball over the flat board — turn at least 6/8 compass wedges green!\n")
            append(uwLiveDiag(ui))
        }
        FullRigCalibController.Phase.STEREO_SOLVING -> {
            append("● Step 2/3 · Solving Wide/UW Intrinsics & Stereo Extrinsics…\n")
            append("Running OpenCV 4 bundle adjustment on your half-ball views.")
        }
        FullRigCalibController.Phase.MOTION_WAIT -> {
            append("● Step 3/3 · 6-DoF Camera ↔ IMU Dance (35 s)\n")
            append("Keep the board flat & in view. Smoothly sweep a full half-ball + figure-8: tilt, roll, twist (yaw), and translate!\n")
            append(uwLiveDiag(ui))
        }
        FullRigCalibController.Phase.MOTION_RECORDING -> {
            val rem = (ui.motionTargetSec - ui.motionElapsedSec).coerceAtLeast(0.0)
            append(String.format(Locale.US, "● Step 3/3 · 6-DoF Motion: %.1f s left · IMU %d\n", rem, ui.motionImuSamples))
            append("Board poses: UW ${ui.motionUwPoses} · Wide ${ui.motionWidePoses}\n")
            append("Fill all 4 bars (P/R/Y/M): tilt, roll, twist & translate smoothly!")
        }
        FullRigCalibController.Phase.MOTION_SOLVING -> {
            append("● Step 3/3 · Solving Camera ↔ IMU Extrinsics & Timeshift…\n")
            append("Running global SVD + Ceres SO(3) + pre-integrated lever-arm solver.")
        }
        FullRigCalibController.Phase.REVIEW -> {
            append("✓ Full Rig Calibration Solved — tap Review & Save to apply!")
        }
        FullRigCalibController.Phase.IDLE -> {}
    }
    if (ui.statusNote.isNotBlank()) {
        append("\n").append(ui.statusNote)
    }
}

internal fun MainActivity.fullRigActions(ui: FullRigCalibController.UiState): List<Act?> = when (ui.phase) {
    FullRigCalibController.Phase.IMU_WAIT -> listOf(
        Act("Start 10s Still") { fullRigCalib.startImuStillRecording() },
        Act("Skip IMU") { fullRigCalib.skipImuStep() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null,
    )
    FullRigCalibController.Phase.IMU_RECORDING -> listOf(
        Act("Skip IMU") { fullRigCalib.skipImuStep() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null, null,
    )
    FullRigCalibController.Phase.STEREO_WAIT -> listOf(
        Act("Start Half-Ball") { fullRigCalib.startStereoCollecting() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null, null,
    )
    FullRigCalibController.Phase.STEREO_COLLECTING -> listOf(
        Act("Solve Now", enabled = fullRigCalib.canSolveStereoNow()) { fullRigCalib.triggerStereoSolve() },
        Act("Reset Views") { fullRigCalib.startStereoCollecting() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null,
    )
    FullRigCalibController.Phase.STEREO_SOLVING,
    FullRigCalibController.Phase.MOTION_SOLVING -> listOf(
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null, null, null,
    )
    FullRigCalibController.Phase.MOTION_WAIT -> listOf(
        Act("Start 35s 6-DoF") { fullRigCalib.startMotionRecording() },
        Act("Redo Step 2") { fullRigCalib.redoStereoStep() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null,
    )
    FullRigCalibController.Phase.MOTION_RECORDING -> listOf(
        Act("Solve Now", enabled = fullRigCalib.canSolveMotionNow()) { fullRigCalib.triggerMotionSolve() },
        Act("Cancel") { finishFullRigCalibration(saved = false) },
        null, null,
    )
    FullRigCalibController.Phase.REVIEW -> listOf(
        Act("Review & Save") { ui.finalResult?.let { showFullRigReviewDialog(it) } },
        Act("Redo Step 2") { fullRigCalib.redoStereoStep() },
        Act("Redo Step 3") { fullRigCalib.redoMotionStep() },
        Act("Discard") { finishFullRigCalibration(saved = false) },
    )
    FullRigCalibController.Phase.IDLE -> listOf(null, null, null, null)
}

internal fun MainActivity.showFullRigReviewDialog(result: RigCalibrationWriter.RigCalibResult) {
    if (isFinishing || isDestroyed) return
    val report = CalibrationQuality.assessFullRig(
        result = result,
        widePriorFx960 = result.widePriorFx960.takeIf { it.isFinite() && it > 50.0 },
        uwPriorFx960 = result.uwPriorFx960.takeIf { it.isFinite() && it > 50.0 },
        factoryBaselineMeters = result.factoryBaselineMeters.takeIf { it.isFinite() && it >= 0.003 },
    )
    val dp = resources.displayMetrics.density
    fun d(v: Float) = (v * dp).toInt()
    fun pillBg(fill: Int, stroke: Int, radiusDp: Float = 14f) = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = radiusDp * dp
        setColor(fill)
        setStroke((1f * dp).toInt().coerceAtLeast(1), stroke)
    }
    fun gradeStyle(g: CalibrationQuality.Grade): Triple<Int, Int, Int> = when (g) {
        CalibrationQuality.Grade.GOOD -> Triple(0xFF34D399.toInt(), 0x2610B981, 0x6634D399)
        CalibrationQuality.Grade.FAIR -> Triple(0xFFFBBF24.toInt(), 0x28F59E0B, 0x66FBBF24)
        CalibrationQuality.Grade.POOR -> Triple(0xFFFB7185.toInt(), 0x33F43F5E, 0x80FB7185.toInt())
    }

    val sheet = com.google.android.material.bottomsheet.BottomSheetDialog(this)
    val root = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.VERTICAL
        background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
            setColor(0xFF10131C.toInt())
            setStroke((1f * dp).toInt().coerceAtLeast(1), 0x24FFFFFF)
        }
        setPadding(d(16f), d(10f), d(16f), d(24f))
    }
    root.addView(
        android.view.View(this).apply {
            background = pillBg(0x40FFFFFF, 0x00000000, 999f)
            layoutParams = android.widget.LinearLayout.LayoutParams(d(40f), d(4f)).apply {
                gravity = android.view.Gravity.CENTER_HORIZONTAL
                bottomMargin = d(12f)
            }
        },
    )
    // Header with Overall Grade pill
    val (ovFg, ovBg, ovStroke) = gradeStyle(report.overall)
    val header = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.HORIZONTAL
        gravity = android.view.Gravity.CENTER_VERTICAL
        layoutParams = android.widget.LinearLayout.LayoutParams(
            android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
            android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = d(12f) }
    }
    val titleCol = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.VERTICAL
        layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    titleCol.addView(
        android.widget.TextView(this).apply {
            text = "Rig Calibration Review"
            textSize = 18f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFFF8FAFC.toInt())
        },
    )
    titleCol.addView(
        android.widget.TextView(this).apply {
            text = "Previous files backed up automatically before save"
            textSize = 11.5f
            setTextColor(0xFF94A3B8.toInt())
        },
    )
    header.addView(titleCol)
    header.addView(
        android.widget.TextView(this).apply {
            text = "OVERALL ${report.overall.label}"
            textSize = 11f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(ovFg)
            background = pillBg(ovBg, ovStroke, 999f)
            setPadding(d(12f), d(6f), d(12f), d(6f))
        },
    )
    root.addView(header)

    val scroll = android.widget.ScrollView(this).apply {
        layoutParams = android.widget.LinearLayout.LayoutParams(
            android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
            0,
            1f,
        )
        isVerticalScrollBarEnabled = false
    }
    val bodyCol = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.VERTICAL
    }

    fun addMetricCard(
        title: String,
        assess: CalibrationQuality.Assessment,
        metricsLine: String,
        extraLine: String? = null,
    ) {
        val (fg, bg, stroke) = gradeStyle(assess.grade)
        val card = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            background = pillBg(0xFF161B28.toInt(), if (assess.grade == CalibrationQuality.Grade.POOR) 0x66FB7185 else 0x1EFFFFFF, 14f)
            setPadding(d(14f), d(11f), d(14f), d(11f))
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = d(8f) }
        }
        val top = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
        }
        top.addView(
            android.widget.TextView(this).apply {
                text = title
                textSize = 14f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFFF8FAFC.toInt())
                layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            },
        )
        top.addView(
            android.widget.TextView(this).apply {
                text = assess.grade.label
                textSize = 10.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(fg)
                background = pillBg(bg, stroke, 999f)
                setPadding(d(9f), d(3f), d(9f), d(3f))
            },
        )
        card.addView(top)
        card.addView(
            android.widget.TextView(this).apply {
                text = metricsLine
                textSize = 12f
                setTextColor(0xFFCBD5E1.toInt())
                setPadding(0, d(5f), 0, 0)
            },
        )
        if (!extraLine.isNullOrBlank()) {
            card.addView(
                android.widget.TextView(this).apply {
                    text = extraLine
                    textSize = 11f
                    setTextColor(0xFF94A3B8.toInt())
                    setPadding(0, d(2f), 0, 0)
                },
            )
        }
        if (assess.reasons.isNotEmpty()) {
            card.addView(
                android.widget.TextView(this).apply {
                    text = "⚠ ${assess.reasonsJoined}"
                    textSize = 11.5f
                    setTextColor(fg)
                    setPadding(0, d(5f), 0, 0)
                },
            )
        }
        bodyCol.addView(card)
    }

    // Wide Camera K card
    val w960 = result.wide.toCanonical960()
    val wEdge = if (result.wide.edgeDistortPx960.isFinite()) result.wide.edgeDistortPx960 else RigCalibrationWriter.cornerDistortionPx960(w960)
    val wCov = if (result.wide.coveragePct > 1.0) String.format(Locale.US, " · cov %.0f%%", result.wide.coveragePct) else ""
    addMetricCard(
        title = String.format(Locale.US, "Wide Camera K (%.1f D)", result.refFocusDiopters),
        assess = report.wide,
        metricsLine = String.format(Locale.US, "RMS %.2f px · fx %.1f · fy %.1f · corner %.1f px%s", result.wide.rmsPx, w960.fx, w960.fy, wEdge, wCov),
        extraLine = String.format(Locale.US, "cx %.1f · cy %.1f · k1=%.3f k2=%.3f (%dx%d)", w960.cx, w960.cy, w960.dist.getOrElse(0) { 0.0 }, w960.dist.getOrElse(1) { 0.0 }, w960.width, w960.height),
    )

    // Ultrawide Camera K & Stereo Rig cards
    if (result.uw != null && report.uw != null && result.stereo != null && report.stereo != null) {
        val u960 = result.uw.toCanonical960()
        val uEdge = if (result.uw.edgeDistortPx960.isFinite()) result.uw.edgeDistortPx960 else RigCalibrationWriter.cornerDistortionPx960(u960)
        val uCov = if (result.uw.coveragePct > 1.0) String.format(Locale.US, " · cov %.0f%%", result.uw.coveragePct) else ""
        addMetricCard(
            title = "Ultrawide Camera K",
            assess = report.uw,
            metricsLine = String.format(Locale.US, "RMS %.2f px · fx %.1f · fy %.1f · corner %.1f px%s", result.uw.rmsPx, u960.fx, u960.fy, uEdge, uCov),
            extraLine = String.format(Locale.US, "cx %.1f · cy %.1f · k1=%.3f k2=%.3f (%dx%d)", u960.cx, u960.cy, u960.dist.getOrElse(0) { 0.0 }, u960.dist.getOrElse(1) { 0.0 }, u960.width, u960.height),
        )
        val st = result.stereo
        val crossStr = if (result.camImu.stereoRotCheckDeg > 0.001) {
            String.format(Locale.US, " · stereo-IMU %.2f°", result.camImu.stereoRotCheckDeg)
        } else ""
        addMetricCard(
            title = "Stereo Rig (Wide ↔ UW)",
            assess = report.stereo,
            metricsLine = String.format(Locale.US, "Baseline %.2f mm · tilt %.2f° · stereo RMS %.2f px%s", st.baselineMeters * 1000.0, st.relativeAngleDeg, st.rmsPx, crossStr),
        )
    }

    // Camera ↔ IMU card
    val ci = result.camImu
    val primMat = if (ci.primaryCam == "uw") ci.tUwImu else ci.tWideImu
    val primLever = ci.leverArmMm(primMat)
    val tdStr = if (result.hasStereo) {
        String.format(Locale.US, "Wide td %+.2f ms · UW td %+.2f ms", ci.tdWideSec * 1000.0, ci.tdUwSec * 1000.0)
    } else {
        String.format(Locale.US, "Wide td %+.2f ms", ci.tdWideSec * 1000.0)
    }
    addMetricCard(
        title = "Camera ↔ IMU (${ci.primaryCam.uppercase(Locale.US)} anchor)",
        assess = report.camImu,
        metricsLine = String.format(Locale.US, "Rot RMS %.2f° (%d pairs) · Accel %.3f m/s (%d triples)", ci.rotRmsDeg, ci.rotPairs, ci.accelRmsMps, ci.accelTriples),
        extraLine = String.format(Locale.US, "Lever arm %.1f mm · %s", primLever, tdStr),
    )

    if (report.overall == CalibrationQuality.Grade.POOR) {
        bodyCol.addView(
            android.widget.TextView(this).apply {
                text = "One or more sections scored POOR. Redoing Step 2 (half-ball + all 4 corners) or Step 3 (smooth 6-DoF motion) is recommended before saving."
                textSize = 11.5f
                setTextColor(0xFFFDA4AF.toInt())
                background = pillBg(0x28F43F5E, 0x66FB7185, 12f)
                setPadding(d(12f), d(10f), d(12f), d(10f))
                layoutParams = android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = d(8f) }
            },
        )
    }

    scroll.addView(bodyCol)
    root.addView(scroll)

    // Primary Save & Apply CTA
    root.addView(
        android.widget.TextView(this).apply {
            text = if (report.overall == CalibrationQuality.Grade.POOR) "Save Anyway" else "Save & Apply Calibration"
            textSize = 14.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFFFFFFFF.toInt())
            gravity = android.view.Gravity.CENTER
            background = pillBg(
                if (report.overall == CalibrationQuality.Grade.POOR) 0xFF9F1239.toInt() else 0xFF6366F1.toInt(),
                if (report.overall == CalibrationQuality.Grade.POOR) 0x80FB7185.toInt() else 0x40FFFFFF,
                14f,
            )
            setPadding(d(16f), d(13f), d(16f), d(13f))
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = d(10f); bottomMargin = d(8f) }
            setOnClickListener {
                sheet.dismiss()
                cachedCalibGradesKey = -1L
                applyFullRigCalibration(result)
            }
        },
    )
    // Secondary actions row: Redo Step 2 | Redo Step 3 | Discard
    val btnRow = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.HORIZONTAL
        layoutParams = android.widget.LinearLayout.LayoutParams(
            android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
            android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
        )
    }
    fun addSecBtn(label: String, textColor: Int, marginEndDp: Float, onClick: () -> Unit) {
        btnRow.addView(
            android.widget.TextView(this).apply {
                text = label
                textSize = 12.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(textColor)
                gravity = android.view.Gravity.CENTER
                background = pillBg(0xFF181D2B.toInt(), 0x24FFFFFF, 12f)
                setPadding(d(8f), d(10f), d(8f), d(10f))
                layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (marginEndDp > 0f) marginEnd = d(marginEndDp)
                }
                setOnClickListener {
                    sheet.dismiss()
                    onClick()
                }
            },
        )
    }
    addSecBtn("Redo Step 2", 0xFF93C5FD.toInt(), 6f) { fullRigCalib.redoStereoStep() }
    addSecBtn("Redo Step 3", 0xFFE2E8F0.toInt(), 6f) { fullRigCalib.redoMotionStep() }
    addSecBtn("Discard", 0xFFFDA4AF.toInt(), 0f) { finishFullRigCalibration(saved = false) }
    root.addView(btnRow)

    sheet.setContentView(root)
    sheet.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
    sheet.behavior.skipCollapsed = true
    sheet.window?.findViewById<android.view.View>(com.google.android.material.R.id.design_bottom_sheet)
        ?.setBackgroundColor(android.graphics.Color.TRANSPARENT)
    sheet.show()
}

internal fun MainActivity.applyFullRigCalibration(result: RigCalibrationWriter.RigCalibResult) {
    val summary = try {
        RigCalibrationWriter.saveAll(filesDir, result)
    } catch (e: Throwable) {
        Log.e(TAG, "RigCalibrationWriter.saveAll failed", e)
        showToast("Save failed: ${e.message}", Toast.LENGTH_LONG)
        return
    }
    Log.i(TAG, "On-phone Full Rig Calibration saved (${summary.filesWritten.size} files, backup=${summary.backupDir?.name})")
    kFocusDiopters = result.refFocusDiopters
    lastIntrinsicsMtime = File(filesDir, "live_intrinsics.json").lastModified()
    cachedCalibGradesKey = -1L
    stereoRig = stereoRig?.withCalibratedUwIntrinsics(filesDir)
    processor.stereoRig = stereoRig
    processor.reloadFocusIntrinsicsModel()
    // Force a fresh VIO restart so newly calibrated UW intrinsics (live_intrinsics_uw.json),
    // Wide intrinsics, Stereo extrinsics, and IMU chain YAMLs take effect immediately live.
    stopVio()

    finishFullRigCalibration(saved = true)

    val backupNote = summary.backupDir?.let { "\nPrevious calibration backed up in ${it.name} (1-tap restore in Calibration)." } ?: ""
    if (!isFinishing && !isDestroyed) {
        AlertDialog.Builder(this)
            .setTitle("Rig Calibration Applied!")
            .setMessage(
                "Saved ${summary.filesWritten.size} files and reloaded VIO, Stereo Rig, & Intrinsics live.$backupNote\n\n" +
                    "Want to also calibrate the 20–60 cm multi-focus K(D) curve now for autofocus/sweep scanning?",
            )
            .setPositiveButton("Calibrate Focus Curve") { _, _ -> promptStartFocusCurveCalibration() }
            .setNegativeButton("Done", null)
            .show()
    }
}

internal fun MainActivity.finishFullRigCalibration(saved: Boolean) {
    processor.rigCalibFrameHook = null
    if (isFullRigCalibReady) {
        fullRigCalib.cancel(silent = true)
    }
    b.overlay.domeGuide = null
    b.overlay.rigDualPreview = null
    b.overlay.postInvalidateOnAnimation()

    AppSettings.saveCalibWorkflow(this, fullRigOrigWorkflow)
    val restoreD = when {
        saved && kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
        fullRigOrigManualFocus -> fullRigOrigFocusDiopters
        else -> null
    }
    applyFocusMode(fullRigOrigFocusMode, lockDiopters = restoreD, notify = false)
    clearCalibSessionRestoreSnapshot()
    applySettingsLive()
    syncSplatCameraMode()
    ensureVio {
        if (fullRigOrigVioTracking) vio?.tracking = true
    }
    renderWizard()
}

/** Lock the lens at [diopters] (where autofocus settled, calibrated K, or one-shot Laser AF). */
internal fun MainActivity.lockFocus(diopters: Float) {
    applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = diopters, notify = false)
    if (!readiness.isCalibStep(wizard.step)) {
        wizard.completed(currentReadiness())
    }
}

internal fun MainActivity.unlockFocus() {
    prefs().edit().putBoolean("manual_focus", false).apply()
    applyFocusMode(AppSettings.FocusMode.LIVE_LASER_AF, notify = true)
}

internal fun MainActivity.ensureLaserOn() {
    if (laserEnabled()) return
    prefs().edit().putBoolean("laser_enabled", true).apply()
    applySettingsLive()
    updateLiveMeshButtons()
    renderButtons()
    syncLaserSwitchUi()
}
