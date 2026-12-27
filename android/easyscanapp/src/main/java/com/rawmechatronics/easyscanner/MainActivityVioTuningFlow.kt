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
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Mode

/**
 * 5-cycle **Hold Still vs. Very Slow Creep** ZUPT calibration with a live sensitivity slider
 * and mode selector (`Full` / `Vel-only` / `Off`) that update SuperVINS in real time while
 * the dialog is open.
 */
internal fun MainActivity.showZuptCalibrationDialog() {
    if (zuptCalibDialog?.isShowing == true || imuTrustCalibDialog?.isShowing == true) return
    if (captureActive || focusCurveActive || fullRigCalibActive) {
        Toast.makeText(this, "Finish the current capture or calibration first.", Toast.LENGTH_SHORT).show()
        return
    }
    val dp = resources.displayMetrics.density
    fun px(v: Int) = (v * dp).toInt()

    val imuFloor = ZuptCalibration.readImuNoiseFloor(filesDir)
    var activeCfg = ZuptCalibration.load(filesDir)

    val scroll = android.widget.ScrollView(this)
    val col = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(px(18), px(12), px(18), px(6))
    }
    scroll.addView(col)

    val phaseBanner = TextView(this).apply {
        textSize = 18f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(px(12), px(9), px(12), px(9))
        setBackgroundColor(0xFF263238.toInt())
        setTextColor(0xFFFFFFFF.toInt())
        text = "Starting SuperVINS VIO…"
    }
    col.addView(phaseBanner)

    // Live optical/VIO speed coach banner shown during calibration staging, countdown & recording.
    val speedBanner = TextView(this).apply {
        textSize = 15f
        typeface = android.graphics.Typeface.MONOSPACE
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(px(10), px(7), px(10), px(7))
        setBackgroundColor(0xFF1E293B.toInt())
        setTextColor(0xFFFFFFFF.toInt())
        text = "SPEED: 0.0 cm/s"
        visibility = View.GONE
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = px(5) }
    }
    col.addView(speedBanner)

    val liveStatusBadge = TextView(this).apply {
        textSize = 14f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(px(10), px(7), px(10), px(7))
        setBackgroundColor(0xFF37474F.toInt())
        setTextColor(0xFFFFFFFF.toInt())
        text = "○ Waiting for VIO…"
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = px(6) }
    }
    col.addView(liveStatusBadge)

    val progress = android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
        max = 1000
        progress = 0
        setPadding(0, px(8), 0, px(2))
    }
    col.addView(progress)

    val liveMetrics = TextView(this).apply {
        textSize = 11.5f
        typeface = android.graphics.Typeface.MONOSPACE
        setPadding(0, px(4), 0, px(4))
        text = "Waiting for VIO initialization…"
    }
    col.addView(liveMetrics)

    val controlsGroup = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
    }
    col.addView(controlsGroup)

    var baseSnapshotCfg = activeCfg
    var updatingSliders = false

    fun makeHelpText(msg: String): TextView = TextView(this).apply {
        text = msg
        textSize = 11f
        setTextColor(0xFFB0BEC5.toInt())
        setPadding(0, 0, 0, px(6))
    }

    // Master ZUPT On/Off switch: cleanly toggles ZUPT without erasing saved Auto/Manual or sigma_p settings.
    val masterSwitchRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(px(10), px(8), px(10), px(8))
        setBackgroundColor(0xFF14532D.toInt())
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = px(6) }
    }
    val masterSwitchLabel = TextView(this).apply {
        text = "Zero-Velocity Update (ZUPT)"
        textSize = 14f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setTextColor(0xFFFFFFFF.toInt())
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    val masterSwitch = androidx.appcompat.widget.SwitchCompat(this).apply {
        isChecked = activeCfg.enabled
        text = if (activeCfg.enabled) "ON  " else "OFF "
        setTextColor(0xFFFFFFFF.toInt())
    }
    masterSwitchRow.addView(masterSwitchLabel)
    masterSwitchRow.addView(masterSwitch)
    controlsGroup.addView(masterSwitchRow)

    // Top source selector: Auto-Adjust (Live) vs Manual / Calibrated.
    val sourceRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        setPadding(0, px(6), 0, px(2))
    }
    fun makeModeBtn(label: String): Button = Button(this).apply {
        text = label
        textSize = 12f
        isAllCaps = false
        layoutParams = LinearLayout.LayoutParams(0, px(36), 1f).apply {
            setMargins(px(2), 0, px(2), 0)
        }
    }
    val btnAuto = makeModeBtn("Auto-Adjust (Live)")
    val btnManual = makeModeBtn("Manual Sliders")
    sourceRow.addView(btnAuto)
    sourceRow.addView(btnManual)
    controlsGroup.addView(sourceRow)

    // Live ZUPT mode switcher: Full / Vel-only (when ZUPT is ON).
    val modeRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        setPadding(0, px(2), 0, px(4))
    }
    val btnFull = makeModeBtn("Full ZUPT")
    val btnVelOnly = makeModeBtn("Vel-only")
    modeRow.addView(btnFull)
    modeRow.addView(btnVelOnly)
    controlsGroup.addView(modeRow)

    val autoLockNotice = TextView(this).apply {
        textSize = 11.5f
        setTextColor(0xFF81D4FA.toInt())
        setPadding(px(6), px(4), px(6), px(4))
        setBackgroundColor(0x220277BD)
        text = "Auto-Adjust ON — manual sliders are disabled. Live metric flow, noise-floor adapter & lock-anchor override manual thresholds automatically."
    }
    controlsGroup.addView(autoLockNotice)

    val manualControlsContainer = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
    }
    controlsGroup.addView(manualControlsContainer)

    // 1. Master Sensitivity Slider (0.30x .. 2.50x in 0.05x steps -> progress 0..44).
    val sensLabel = TextView(this).apply {
        textSize = 13.5f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(0, px(8), 0, px(2))
    }
    manualControlsContainer.addView(sensLabel)

    fun scaleToProgress(scale: Double): Int =
        (((scale.coerceIn(ZuptCalibration.MIN_SENSITIVITY_SCALE, ZuptCalibration.MAX_SENSITIVITY_SCALE) -
            ZuptCalibration.MIN_SENSITIVITY_SCALE) / 0.05).roundToInt()).coerceIn(0, 44)

    fun progressToScale(prog: Int): Double =
        (ZuptCalibration.MIN_SENSITIVITY_SCALE + prog.coerceIn(0, 44) * 0.05)
            .coerceIn(ZuptCalibration.MIN_SENSITIVITY_SCALE, ZuptCalibration.MAX_SENSITIVITY_SCALE)

    val sensSeek = SeekBar(this).apply {
        this.max = 44
        this.progress = scaleToProgress(activeCfg.clampedSensitivity())
    }
    manualControlsContainer.addView(sensSeek)

    val sensHints = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        val lp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        addView(TextView(this@showZuptCalibrationDialog).apply {
            text = "◀ Strict (breaks faster)"
            textSize = 11f
            layoutParams = lp
        })
        addView(TextView(this@showZuptCalibrationDialog).apply {
            text = "Locks easier ▶"
            textSize = 11f
            gravity = Gravity.END
            layoutParams = lp
        })
    }
    manualControlsContainer.addView(sensHints)
    manualControlsContainer.addView(makeHelpText("Scales all manual motion cutoffs together. Left = breaks ZUPT faster on tiny creep; right = locks easier under hand tremor."))

    // 2. Fine Adjustments header + collapsible container (collapsed when Auto-Adjust is ON so viewfinder stays open).
    var fineExpanded = !activeCfg.autoAdjust
    val fineHeaderRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(0, px(6), 0, px(2))
    }
    val fineToggleText = TextView(this).apply {
        text = if (fineExpanded) "▾ Fine Adjustments" else "▸ Fine Adjustments"
        textSize = 13f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    val btnResetFine = Button(this).apply {
        text = "Reset 1.00×"
        textSize = 11f
        isAllCaps = false
        setPadding(px(10), 0, px(10), 0)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(32))
    }
    fineHeaderRow.addView(fineToggleText)
    fineHeaderRow.addView(btnResetFine)
    manualControlsContainer.addView(fineHeaderRow)

    val fineContainer = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(px(8), px(4), px(4), px(2))
        setBackgroundColor(0x18FFFFFF)
        visibility = if (fineExpanded) View.VISIBLE else View.GONE
    }
    manualControlsContainer.addView(fineContainer)

    fineToggleText.setOnClickListener {
        fineExpanded = !fineExpanded
        fineContainer.visibility = if (fineExpanded) View.VISIBLE else View.GONE
        fineToggleText.text = if (fineExpanded) "▾ Fine Adjustments" else "▸ Fine Adjustments"
    }

    fun makeFineSlider(maxSteps: Int, help: String): Pair<TextView, SeekBar> {
        val lbl = TextView(this).apply {
            textSize = 12f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(0, px(3), 0, 0)
        }
        val sb = SeekBar(this).apply { this.max = maxSteps }
        fineContainer.addView(lbl)
        fineContainer.addView(sb)
        fineContainer.addView(makeHelpText(help))
        return lbl to sb
    }

    // Fine 1: Visual Flow Cutoff (1.0 .. 25.0 px/s, step 0.5 -> 0..48)
    val (flowLabel, flowSeek) = makeFineSlider(
        48,
        "Camera translation limit (coherent px/s). Lower breaks ZUPT on slower straight or closer/back creep; higher tolerates more handheld sway.",
    )
    // Fine 2: Gyro Rotation Cutoff (0.8 .. 10.0 deg/s, step 0.2 -> 0..46)
    val (gyroLabel, gyroSeek) = makeFineSlider(
        46,
        "Allowed wrist rotation while locked (°/s, floored by IMU calibration). Raise if hand wobble breaks ZUPT; lower to release faster on slow arcs.",
    )
    // Fine 3: Accel Vibration Cutoff (0.05 .. 0.40 m/s², step 0.01 -> 0..35)
    val (accLabel, accSeek) = makeFineSlider(
        35,
        "Allowed accelerometer shake while still (m/s², floored by IMU calibration). Raise if hand tremor breaks ZUPT; lower to catch sudden starts sooner.",
    )
    // Fine 4: Velocity Lock Strength sigma_v (5 .. 40 mm/s, step 1 -> 0..35)
    val (velSigmaLabel, velSigmaSeek) = makeFineSlider(
        35,
        "How firmly ZUPT pulls VIO velocity to 0 when locked. Lower = firmer stop against stationary drift; higher = gentler pull.",
    )
    // Fine 5: Position Hold Strength sigma_p (0 = Off, 1..14 = 2..15 mm)
    val (posSigmaLabel, posSigmaSeek) = makeFineSlider(
        14,
        "How firmly ZUPT pins consecutive still frames together. Lower = tighter position lock; 0 (Off) = velocity-only ZUPT with no position clamp.",
    )

    val instructions = TextView(this).apply {
        textSize = 11.5f
        setPadding(0, px(6), 0, px(4))
        text = "Tap ChArUco Auto-Tune to open the live board viewfinder, line up your board until corners lock, then tap Start (40 s) to replay SuperVINS across 15 ZUPT configs against 0.2 mm optical ground truth."
    }
    controlsGroup.addView(instructions)

    val resultView = TextView(this).apply {
        textSize = 11.5f
        setPadding(0, px(2), 0, px(4))
        visibility = View.VISIBLE
    }
    controlsGroup.addView(resultView)

    var running = false
    var boardTuneStaging = false
    var boardTuneCountdown = false
    var boardTuneRecording = false
    var boardTuneSolving = false
    var finished = false
    var startWallMs = 0L
    var countdownStartMs = 0L
    var lastPhaseIdx = -1
    var failureNote: String? = null
    var lastAutoTuneScorecard: String? = null
    var lastRecordedSample: ZuptCalibration.MotionSample? = null
    val stillSamples = ArrayList<ZuptCalibration.MotionSample>(256)
    val slowMoveSamples = ArrayList<ZuptCalibration.MotionSample>(320)
    val gtLock = Any()
    val gtTsList = ArrayList<Double>(1400)
    val gtXyzList = ArrayList<Double>(4200)
    var cfgBeforeBoardTune = activeCfg
    // Rolling 0.25 s optical board-speed ring (mm -> cm/s) for live pacing feedback.
    val speedRingCap = 14
    val speedRingTs = DoubleArray(speedRingCap)
    val speedRingX = DoubleArray(speedRingCap)
    val speedRingY = DoubleArray(speedRingCap)
    val speedRingZ = DoubleArray(speedRingCap)
    var speedRingCount = 0
    var speedRingHead = 0
    var smoothSpeedCmS = Double.NaN
    var smoothSpeedFromBoard = false

    fun flowToProg(pxps: Double): Int = (((pxps.coerceIn(1.0, 25.0) - 1.0) / 0.5).roundToInt()).coerceIn(0, 48)
    fun progToFlow(p: Int): Double = 1.0 + p.coerceIn(0, 48) * 0.5

    fun gyroDegToProg(deg: Double): Int = (((deg.coerceIn(0.8, 10.0) - 0.8) / 0.2).roundToInt()).coerceIn(0, 46)
    fun progToGyroDeg(p: Int): Double = 0.8 + p.coerceIn(0, 46) * 0.2

    fun accToProg(acc: Double): Int = (((acc.coerceIn(0.05, 0.40) - 0.05) / 0.01).roundToInt()).coerceIn(0, 35)
    fun progToAcc(p: Int): Double = 0.05 + p.coerceIn(0, 35) * 0.01

    fun velSigmaToProg(mps: Double): Int = ((mps * 1000.0).roundToInt() - 5).coerceIn(0, 35)
    fun progToVelSigma(p: Int): Double = (5 + p.coerceIn(0, 35)) / 1000.0

    fun posSigmaToProg(m: Double): Int =
        if (m <= 0.0005) 0 else ((m * 1000.0).roundToInt() - 1).coerceIn(1, 14)
    fun progToPosSigma(p: Int): Double =
        if (p <= 0) 0.0 else (p.coerceIn(1, 14) + 1) / 1000.0

    fun refreshControls() {
        updatingSliders = true
        try {
            val s = activeCfg.clampedSensitivity()
            val effGyroDeg = activeCfg.effectiveMeanGyroRadps(imuFloor) * (180.0 / kotlin.math.PI)
            val effPeakDeg = activeCfg.effectivePeakGyroRadps(imuFloor) * (180.0 / kotlin.math.PI)
            val effAcc = activeCfg.effectiveAccStdMps2(imuFloor)
            val effCoh = activeCfg.effectiveFlowCohRatePxps()
            val effMed = activeCfg.effectiveFlowMedRatePxps()
            val effP75 = activeCfg.effectiveFlowP75RatePxps()

            sensLabel.text = String.format(
                Locale.US,
                "Master Sensitivity: %.2f×  (gyro ≤%.2f°/s · coh ≤%.1f px/s)",
                s, effGyroDeg, effCoh,
            )
            flowLabel.text = String.format(
                Locale.US,
                "Visual Flow Cutoff: %.1f px/s  (med ≤%.1f · p75 ≤%.1f)",
                effCoh, effMed, effP75,
            )
            gyroLabel.text = String.format(
                Locale.US,
                "Gyro Rotation Cutoff: %.2f°/s  (peak ≤%.2f°/s)",
                effGyroDeg, effPeakDeg,
            )
            accLabel.text = String.format(Locale.US, "Accel Vibration Cutoff: %.2f m/s²", effAcc)
            velSigmaLabel.text = String.format(Locale.US, "Velocity Lock Strength (σ_v): %.0f mm/s", activeCfg.sigmaVelMps * 1000.0)
            posSigmaLabel.text = if (activeCfg.sigmaPosM <= 0.0005) {
                "Position Hold Strength (σ_p): Off (velocity-only)"
            } else {
                String.format(Locale.US, "Position Hold Strength (σ_p): %.0f mm", activeCfg.sigmaPosM * 1000.0)
            }

            sensSeek.progress = scaleToProgress(s)
            flowSeek.progress = flowToProg(effCoh)
            gyroSeek.progress = gyroDegToProg(effGyroDeg)
            accSeek.progress = accToProg(effAcc)
            velSigmaSeek.progress = velSigmaToProg(activeCfg.sigmaVelMps)
            posSigmaSeek.progress = posSigmaToProg(activeCfg.sigmaPosM)

            masterSwitch.isChecked = activeCfg.enabled
            masterSwitch.isEnabled = !running
            masterSwitch.text = if (activeCfg.enabled) "ON  " else "OFF "
            masterSwitchRow.setBackgroundColor(if (activeCfg.enabled) 0xFF14532D.toInt() else 0xFF451A1A.toInt())
            masterSwitchRow.alpha = if (running) 0.45f else 1.0f

            val isFull = activeCfg.sigmaPosM > 0.0
            val isVel = activeCfg.sigmaPosM <= 0.0
            val controlsActive = !running && activeCfg.enabled
            fun styleBtn(b: Button, selected: Boolean, activeColor: Int) {
                b.setBackgroundColor(if (selected) activeColor else 0xFF37474F.toInt())
                b.setTextColor(0xFFFFFFFF.toInt())
                b.isEnabled = controlsActive
                b.alpha = if (controlsActive) 1.0f else 0.35f
            }
            styleBtn(btnAuto, activeCfg.autoAdjust, 0xFF0277BD.toInt())
            styleBtn(btnManual, !activeCfg.autoAdjust, 0xFF2E7D32.toInt())
            styleBtn(btnFull, isFull, 0xFF1B5E20.toInt())
            styleBtn(btnVelOnly, isVel, 0xFF00695C.toInt())

            val manualEditable = !running && activeCfg.enabled && !activeCfg.autoAdjust
            if (!activeCfg.enabled) {
                autoLockNotice.visibility = View.VISIBLE
                autoLockNotice.setTextColor(0xFFFFCDD2.toInt())
                autoLockNotice.setBackgroundColor(0x28EF5350)
                autoLockNotice.text = "ZUPT is OFF — SuperVINS runs completely unconstrained. Your Auto/Manual & slider settings are preserved and restored when switched back ON."
            } else if (activeCfg.autoAdjust) {
                autoLockNotice.visibility = View.VISIBLE
                autoLockNotice.setTextColor(0xFF81D4FA.toInt())
                autoLockNotice.setBackgroundColor(0x220277BD)
                autoLockNotice.text = "Auto-Adjust ON — manual sliders are disabled. Live metric flow, noise-floor adapter & lock-anchor override manual thresholds automatically."
            } else {
                autoLockNotice.visibility = View.GONE
            }
            manualControlsContainer.alpha = if (manualEditable) 1.0f else 0.35f
            btnResetFine.isEnabled = manualEditable
            for (sb in listOf(sensSeek, flowSeek, gyroSeek, accSeek, velSigmaSeek, posSigmaSeek)) {
                sb.isEnabled = manualEditable
            }

            val lines = StringBuilder()
            failureNote?.let { lines.append(it).append("\n\n") }
            lastAutoTuneScorecard?.let { lines.append(it).append("\n\n") }
            lines.append(activeCfg.summary(imuFloor))
            if (activeCfg.note.isNotBlank()) lines.append('\n').append(activeCfg.note)
            if (activeCfg.diagnostics.isNotBlank()) lines.append('\n').append(activeCfg.diagnostics)
            resultView.text = lines.toString()
        } finally {
            updatingSliders = false
        }
    }

    fun applyLiveConfig(saveToDisk: Boolean) {
        failureNote = null
        if (!activeCfg.autoAdjust && stillSamples.isNotEmpty() && slowMoveSamples.isNotEmpty()) {
            activeCfg = activeCfg.reEvaluate(stillSamples, slowMoveSamples, imuFloor)
        }
        if (!running) {
            vio?.applyZuptConfig(activeCfg)
        }
        if (saveToDisk) {
            ZuptCalibration.save(filesDir, activeCfg)
            android.util.Log.i("ZuptCalibration", "Live config saved: ${activeCfg.summary(imuFloor)}")
        }
        syncZuptToggleUi(activeCfg)
        refreshControls()
    }

    fun bindLiveSeek(sb: SeekBar, onChange: (Int) -> Unit) {
        sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, prog: Int, fromUser: Boolean) {
                if (!fromUser || running || updatingSliders || !activeCfg.enabled || activeCfg.autoAdjust) return
                onChange(prog)
                applyLiveConfig(saveToDisk = false)
            }

            override fun onStartTrackingTouch(seekBar: SeekBar?) {}

            override fun onStopTrackingTouch(seekBar: SeekBar?) {
                if (running || updatingSliders || !activeCfg.enabled || activeCfg.autoAdjust) return
                applyLiveConfig(saveToDisk = true)
            }
        })
    }

    masterSwitch.setOnCheckedChangeListener { _, isChecked ->
        if (updatingSliders || running) return@setOnCheckedChangeListener
        activeCfg = activeCfg.copy(enabled = isChecked)
        applyLiveConfig(saveToDisk = true)
    }

    btnAuto.setOnClickListener {
        if (running || !activeCfg.enabled) return@setOnClickListener
        activeCfg = activeCfg.copy(autoAdjust = true)
        applyLiveConfig(saveToDisk = true)
    }
    btnManual.setOnClickListener {
        if (running || !activeCfg.enabled) return@setOnClickListener
        activeCfg = activeCfg.copy(autoAdjust = false)
        applyLiveConfig(saveToDisk = true)
    }

    bindLiveSeek(sensSeek) { prog ->
        activeCfg = activeCfg.copy(sensitivityScale = progressToScale(prog))
    }
    bindLiveSeek(flowSeek) { prog ->
        activeCfg = activeCfg.withEffectiveFlowCohRate(progToFlow(prog), imuFloor)
    }
    bindLiveSeek(gyroSeek) { prog ->
        activeCfg = activeCfg.withEffectiveMeanGyroDeg(progToGyroDeg(prog), imuFloor)
    }
    bindLiveSeek(accSeek) { prog ->
        activeCfg = activeCfg.withEffectiveAccStd(progToAcc(prog), imuFloor)
    }
    bindLiveSeek(velSigmaSeek) { prog ->
        activeCfg = activeCfg.copy(sigmaVelMps = progToVelSigma(prog))
    }
    bindLiveSeek(posSigmaSeek) { prog ->
        activeCfg = activeCfg.copy(sigmaPosM = progToPosSigma(prog))
    }

    btnResetFine.setOnClickListener {
        if (running || !activeCfg.enabled || activeCfg.autoAdjust) return@setOnClickListener
        activeCfg = baseSnapshotCfg.copy(autoAdjust = false, sensitivityScale = 1.0)
        applyLiveConfig(saveToDisk = true)
    }

    btnFull.setOnClickListener {
        if (running || !activeCfg.enabled) return@setOnClickListener
        val keepPos = if (activeCfg.sigmaPosM > 0.0005) activeCfg.sigmaPosM else 0.006
        activeCfg = activeCfg.copy(sigmaPosM = keepPos)
        applyLiveConfig(saveToDisk = true)
    }
    btnVelOnly.setOnClickListener {
        if (running || !activeCfg.enabled) return@setOnClickListener
        activeCfg = activeCfg.copy(sigmaPosM = 0.0)
        applyLiveConfig(saveToDisk = true)
    }

    refreshControls()

    // Ensure VIO is running and apply the live ZUPT config immediately so the slider works live.
    ensureVio {
        val v = vio ?: return@ensureVio
        if (!v.tracking) {
            v.warmupDone = false
            v.startTrackingSilent()
        }
        v.applyZuptConfig(if (running) ZuptCalibration.disabledForCalibration() else activeCfg)
    }

    // 10 phases = 5 cycles of [STILL (8.0 s), VERY SLOW CREEP (8.0 s)] after a 3.0 s prep countdown.
    val prepCountdownMs = 3000L
    val totalCycleMs = ZuptCalibration.STILL_MS + ZuptCalibration.SLOW_MOVE_MS
    val totalDurationMs = totalCycleMs * ZuptCalibration.CYCLES

    // 5-phase 40.0 s ChArUco Instrumental Auto-Tune sweep (8.0 s per move, starts after 3.0 s prep countdown):
    // [0..8s] init circle, [8..16s] hold still, [16..24s] very slow creep,
    // [24..32s] slow arc + up/down, [32..40s] return & hold still.
    val boardPhaseEndsMs = longArrayOf(8000L, 16000L, 24000L, 32000L, 40000L)
    val boardPhasePrompts = arrayOf(
        "1/5 · GENTLE CIRCLE over board",
        "2/5 · HOLD STILL over board",
        "3/5 · VERY SLOW CREEP (1-2.5 cm/s)",
        "4/5 · SLOW ARC + UP/DOWN",
        "5/5 · RETURN & HOLD STILL",
    )
    val boardPhaseShortNext = arrayOf(
        "Gentle circle",
        "Hold still",
        "Slow creep 1-2.5 cm/s",
        "Slow arc + up/down",
        "Hold still",
    )
    val boardPhaseColors = intArrayOf(
        0xFF0277BD.toInt(),
        0xFF00695C.toInt(),
        0xFFE65100.toInt(),
        0xFFEF6C00.toInt(),
        0xFF00695C.toInt(),
    )
    val boardTotalMs = boardPhaseEndsMs.last()

    val dlg = AlertDialog.Builder(this)
        .setTitle("ZUPT Auto-Tune & Live Sensitivity")
        .setView(scroll)
        .setPositiveButton("ChArUco Auto-Tune", null)
        .setNeutralButton("5-Cycle (No Board)", null)
        .setNegativeButton("Close", null)
        .create()
    dlg.setCanceledOnTouchOutside(false)

    fun setCompactHudMode(compact: Boolean) {
        controlsGroup.visibility = if (compact) View.GONE else View.VISIBLE
        dlg.window?.let { w ->
            w.setGravity(Gravity.BOTTOM)
            w.setDimAmount(if (compact) 0.0f else 0.12f)
        }
    }

    fun enterBoardAutoTuneStaging() {
        val v = vio
        if (v == null || !v.initialized) {
            Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
            return
        }
        boardTuneStaging = true
        boardTuneCountdown = false
        boardTuneRecording = false
        boardTuneSolving = false
        running = false
        finished = false
        progress.progress = 0
        speedBanner.visibility = View.VISIBLE
        setCompactHudMode(true)
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Start (40 s)"
            isEnabled = processor.results.latest()?.flag(FrameResult.H.DETECTED) == true
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Back"
            isEnabled = true
        }
    }

    fun exitBoardAutoTuneStaging() {
        boardTuneStaging = false
        boardTuneCountdown = false
        speedBanner.visibility = View.GONE
        setCompactHudMode(false)
        progress.progress = 0
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = if (lastAutoTuneScorecard != null) "Redo Auto-Tune" else "ChArUco Auto-Tune"
            isEnabled = vio?.initialized == true
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "5-Cycle (No Board)"
            isEnabled = vio?.initialized == true
        }
    }

    fun cancelBoardAutoTuneRecording() {
        boardTuneCountdown = false
        boardTuneRecording = false
        running = false
        zuptGtSampleHook = null
        vio?.cancelZuptAutoTune()
        vio?.applyZuptConfig(cfgBeforeBoardTune)
        boardTuneStaging = true
        progress.progress = 0
        speedBanner.visibility = View.VISIBLE
        setCompactHudMode(true)
        refreshControls()
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Start (40 s)"
            isEnabled = processor.results.latest()?.flag(FrameResult.H.DETECTED) == true
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Back"
            isEnabled = true
        }
    }

    fun cancelFiveCycleRun() {
        running = false
        finished = false
        vio?.applyZuptConfig(activeCfg)
        speedBanner.visibility = View.GONE
        progress.progress = 0
        refreshControls()
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = if (lastAutoTuneScorecard != null) "Redo Auto-Tune" else "ChArUco Auto-Tune"
            isEnabled = vio?.initialized == true
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "5-Cycle (No Board)"
            isEnabled = vio?.initialized == true
        }
    }

    fun beginBoardCaptureNow() {
        val v = vio ?: return
        cfgBeforeBoardTune = activeCfg
        synchronized(gtLock) {
            gtTsList.clear()
            gtXyzList.clear()
        }
        failureNote = null
        lastAutoTuneScorecard = null
        v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
        v.startZuptAutoTuneRecord()
        zuptGtSampleHook = { r ->
            if (r.flag(FrameResult.H.DETECTED)) {
                val rms = r[FrameResult.H.REPROJ_RMS].toDouble()
                val cx = r[FrameResult.H.CAM_X].toDouble()
                val cy = r[FrameResult.H.CAM_Y].toDouble()
                val cz = r[FrameResult.H.CAM_Z].toDouble()
                val tdShift = if (v.stereoVioCamera != null) v.stereoUwMinusWideTdSec else 0.0
                val ts = r.timestampNs * 1e-9 - tdShift
                if (ts > 0.0 && cx.isFinite() && cy.isFinite() && cz.isFinite() &&
                    (!rms.isFinite() || rms <= 1.5) && kotlin.math.abs(cz) > 50.0
                ) {
                    synchronized(gtLock) {
                        if (gtTsList.isEmpty() || ts > gtTsList.last()) {
                            gtTsList.add(ts)
                            gtXyzList.add(cx * 0.001)
                            gtXyzList.add(cy * 0.001)
                            gtXyzList.add(cz * 0.001)
                        }
                    }
                }
            }
        }
        boardTuneCountdown = false
        boardTuneRecording = true
        boardTuneSolving = false
        lastPhaseIdx = -1
        startWallMs = android.os.SystemClock.elapsedRealtime()
        progress.progress = 0
        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Recording 40 s…"
            isEnabled = false
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
    }

    fun startBoardAutoTune() {
        val v = vio
        if (v == null || !v.initialized) {
            Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
            return
        }
        val latestR = processor.results.latest()
        if (latestR?.flag(FrameResult.H.DETECTED) != true) {
            Toast.makeText(this, "Point camera at your ChArUco board until corners lock first.", Toast.LENGTH_SHORT).show()
            return
        }
        cfgBeforeBoardTune = activeCfg
        running = true
        boardTuneStaging = false
        boardTuneCountdown = true
        boardTuneRecording = false
        boardTuneSolving = false
        finished = false
        lastPhaseIdx = -1
        countdownStartMs = android.os.SystemClock.elapsedRealtime()
        progress.progress = 0
        speedBanner.visibility = View.VISIBLE
        setCompactHudMode(true)
        refreshControls()
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Starting…"
            isEnabled = false
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
    }

    fun startRun() {
        val v = vio
        if (v == null || !v.initialized) {
            Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
            return
        }
        v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
        stillSamples.clear()
        slowMoveSamples.clear()
        lastRecordedSample = null
        failureNote = null
        lastAutoTuneScorecard = null
        running = true
        boardTuneStaging = false
        boardTuneCountdown = false
        boardTuneRecording = false
        boardTuneSolving = false
        finished = false
        lastPhaseIdx = -1
        startWallMs = android.os.SystemClock.elapsedRealtime()
        progress.progress = 0
        speedBanner.visibility = View.VISIBLE
        refreshControls()
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = false
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
    }

    val tick = object : Runnable {
        override fun run() {
            if (!dlg.isShowing) return
            val v = vio
            val m = v?.getMotionMetrics()
            val latestR = processor.results.latest()
            val boardSeen = latestR?.flag(FrameResult.H.DETECTED) == true
            val boardCorners = latestR?.get(FrameResult.H.N_CORNERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
            val boardMarkers = latestR?.get(FrameResult.H.N_MARKERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
            val boardRms = latestR?.get(FrameResult.H.REPROJ_RMS)?.takeIf { it.isFinite() } ?: Float.NaN
            val gtCollected = synchronized(gtLock) { gtTsList.size }

            // Update live 0.25 s optical board speed (cm/s) from ChArUco CAM_X/Y/Z; fall back to VIO speed.
            var instantBoardCmS = Double.NaN
            if (latestR != null && boardSeen) {
                val ts = latestR.timestampNs * 1e-9
                val bx = latestR[FrameResult.H.CAM_X].toDouble()
                val by = latestR[FrameResult.H.CAM_Y].toDouble()
                val bz = latestR[FrameResult.H.CAM_Z].toDouble()
                if (ts > 0.0 && bx.isFinite() && by.isFinite() && bz.isFinite()) {
                    val lastIdx = (speedRingHead - 1 + speedRingCap) % speedRingCap
                    if (speedRingCount == 0 || ts > speedRingTs[lastIdx] + 1e-4) {
                        speedRingTs[speedRingHead] = ts
                        speedRingX[speedRingHead] = bx
                        speedRingY[speedRingHead] = by
                        speedRingZ[speedRingHead] = bz
                        speedRingHead = (speedRingHead + 1) % speedRingCap
                        if (speedRingCount < speedRingCap) speedRingCount++
                    }
                    var refIdx = -1
                    var bestDiff = Double.MAX_VALUE
                    for (k in 0 until speedRingCount) {
                        val idx = (speedRingHead - 1 - k + speedRingCap) % speedRingCap
                        val dt = ts - speedRingTs[idx]
                        if (dt in 0.16..0.45) {
                            val diff = kotlin.math.abs(dt - 0.25)
                            if (diff < bestDiff) {
                                bestDiff = diff
                                refIdx = idx
                            }
                        }
                    }
                    if (refIdx >= 0) {
                        val dt = ts - speedRingTs[refIdx]
                        val dx = bx - speedRingX[refIdx]
                        val dy = by - speedRingY[refIdx]
                        val dz = bz - speedRingZ[refIdx]
                        val spd = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz) / (dt * 10.0)
                        if (spd.isFinite() && spd < 250.0) {
                            instantBoardCmS = spd
                        }
                    }
                }
            }
            val vioSpeedCmS = (v?.velocityNorm() ?: 0.0) * 100.0
            if (instantBoardCmS.isFinite()) {
                smoothSpeedCmS = if (smoothSpeedCmS.isFinite()) 0.65 * smoothSpeedCmS + 0.35 * instantBoardCmS else instantBoardCmS
                smoothSpeedFromBoard = true
            } else {
                smoothSpeedCmS = if (smoothSpeedCmS.isFinite()) 0.65 * smoothSpeedCmS + 0.35 * vioSpeedCmS else vioSpeedCmS
                smoothSpeedFromBoard = false
            }
            val liveSpdCmS = if (smoothSpeedCmS.isFinite()) smoothSpeedCmS else vioSpeedCmS
            val spdSrc = if (smoothSpeedFromBoard) "board" else "VIO"

            fun renderSpeedCoach(minCmS: Double, maxCmS: Double, label: String, stillOnly: Boolean = false) {
                speedBanner.visibility = View.VISIBLE
                if (stillOnly) {
                    val ok = liveSpdCmS <= maxCmS
                    speedBanner.setBackgroundColor(if (ok) 0xFF1B5E20.toInt() else 0xFFE65100.toInt())
                    speedBanner.text = String.format(
                        Locale.US,
                        "SPEED: %4.1f cm/s (%s) · Target <%s · %s",
                        liveSpdCmS, spdSrc, label,
                        if (ok) "✓ STILL" else "● Hold steadier",
                    )
                } else {
                    val (bg, cue) = when {
                        liveSpdCmS < minCmS -> 0xFF0277BD.toInt() to "▲ Move slightly faster"
                        liveSpdCmS > maxCmS -> 0xFFB71C1C.toInt() to "▼ Slow down!"
                        else -> 0xFF1B5E20.toInt() to "✓ Perfect pace"
                    }
                    speedBanner.setBackgroundColor(bg)
                    speedBanner.text = String.format(
                        Locale.US,
                        "SPEED: %4.1f cm/s (%s) · Target %s · %s",
                        liveSpdCmS, spdSrc, label, cue,
                    )
                }
            }

            if (m != null) {
                val useAutoLive = activeCfg.autoAdjust && m.liveMaxFlowCohRatePxps > 0.0
                val gyroDeg = m.meanGyroRadps * (180.0 / kotlin.math.PI)
                val effGyroDeg = (if (useAutoLive && m.liveMaxMeanGyroRadps > 0.0) m.liveMaxMeanGyroRadps else activeCfg.effectiveMeanGyroRadps(imuFloor)) * (180.0 / kotlin.math.PI)
                val effAcc = if (useAutoLive && m.liveMaxAccStdMps2 > 0.0) m.liveMaxAccStdMps2 else activeCfg.effectiveAccStdMps2(imuFloor)
                val effCoh = if (useAutoLive) m.liveMaxFlowCohRatePxps else activeCfg.effectiveFlowCohRatePxps()
                val effMed = if (useAutoLive && m.liveMaxFlowMedRatePxps > 0.0) m.liveMaxFlowMedRatePxps else activeCfg.effectiveFlowMedRatePxps()
                val effP75 = if (useAutoLive && m.liveMaxFlowP75RatePxps > 0.0) m.liveMaxFlowP75RatePxps else activeCfg.effectiveFlowP75RatePxps()
                val effAnchor = (0.45 * effCoh).coerceIn(1.5, 4.5)
                val speedMmS = v.velocityNorm() * 1000.0
                val visMmS = m.visSpeedMps * 1000.0
                val depthCm = m.sceneDepthM * 100.0
                val pathMm = v.traveledMeters() * 1000.0
                val wPct = (m.zuptWeight * 100.0).roundToInt()
                val srcTag = if (activeCfg.autoAdjust) "AUTO" else "MAN"

                fun setSubtleStatusLine(text: String) {
                    liveStatusBadge.setBackgroundColor(0x00000000)
                    liveStatusBadge.textSize = 11.5f
                    liveStatusBadge.setTypeface(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.NORMAL)
                    liveStatusBadge.setTextColor(0xFFB0BEC5.toInt())
                    liveStatusBadge.setPadding(px(2), px(2), px(2), px(2))
                    liveStatusBadge.text = text
                }

                fun setColoredStatusBadge(bg: Int, text: String) {
                    liveStatusBadge.setBackgroundColor(bg)
                    liveStatusBadge.textSize = 14f
                    liveStatusBadge.setTypeface(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD)
                    liveStatusBadge.setTextColor(0xFFFFFFFF.toInt())
                    liveStatusBadge.setPadding(px(10), px(7), px(10), px(7))
                    liveStatusBadge.text = text
                }

                if (boardTuneSolving) {
                    val (doneT, totT) = v.zuptAutoTuneProgress()
                    setColoredStatusBadge(
                        0xFF1565C0.toInt(),
                        String.format(
                            Locale.US,
                            "⚙ Replaying SuperVINS Ceres (%d / %d) · %d GT frames",
                            doneT, totT.coerceAtLeast(1), gtCollected,
                        ),
                    )
                } else if (boardTuneCountdown) {
                    setSubtleStatusLine(
                        if (boardSeen) "Board: $boardCorners corners locked · getting ready"
                        else "Board: not seen (keep board in frame)",
                    )
                } else if (boardTuneRecording) {
                    setSubtleStatusLine(
                        if (boardSeen) String.format(Locale.US, "Board: %d corners · %d GT frames", boardCorners, gtCollected)
                        else String.format(Locale.US, "Board: out of view · %d GT frames", gtCollected),
                    )
                } else if (boardTuneStaging) {
                    setSubtleStatusLine(
                        when {
                            boardSeen -> String.format(
                                Locale.US,
                                "Board: %d corners (%.2f px) · 5 moves × 8 s: Circle → Still → Creep → Arc → Still",
                                boardCorners, if (boardRms.isFinite()) boardRms else 0f,
                            )
                            boardMarkers > 0 -> "Board: $boardMarkers markers seen (hold flat & steady)"
                            else -> "Board: not seen yet · 3 s countdown before 40 s capture"
                        },
                    )
                } else if (running) {
                    setSubtleStatusLine(
                        String.format(Locale.US, "Sampling (ZUPT paused) · %.0f mm traveled", pathMm),
                    )
                } else if (!activeCfg.enabled) {
                    setColoredStatusBadge(
                        0xFF616161.toInt(),
                        String.format(Locale.US, "○ ZUPT OFF · %.1f mm/s · %.0f mm", speedMmS, pathMm),
                    )
                } else if (m.zuptWeight >= 0.50 && activeCfg.sigmaPosM > 0.0) {
                    setColoredStatusBadge(
                        0xFF1B5E20.toInt(),
                        String.format(
                            Locale.US,
                            "● %s LOCKED (%d%%) · %.1f mm/s · %.0f cm · %.0f mm",
                            srcTag, wPct, speedMmS, depthCm, pathMm,
                        ),
                    )
                } else if (m.zuptActive) {
                    setColoredStatusBadge(
                        0xFF00695C.toInt(),
                        String.format(
                            Locale.US,
                            "◐ %s SOFT (%d%% vel) · %.1f mm/s · %.0f cm · %.0f mm",
                            srcTag, wPct, speedMmS, depthCm, pathMm,
                        ),
                    )
                } else {
                    val why = activeCfg.blockingReasons(m, imuFloor).ifEmpty { "settling" }
                    setColoredStatusBadge(
                        0xFFE65100.toInt(),
                        String.format(
                            Locale.US,
                            "○ %s MOVING (%s) · %.1f mm/s · %.0f cm · %.0f mm",
                            srcTag, why, speedMmS, depthCm, pathMm,
                        ),
                    )
                }

                val anchorStr = when {
                    m.anchorBroken -> "BROKEN"
                    m.anchorActive -> String.format(Locale.US, "%.1f/%.1f px", m.anchorDispPx, effAnchor)
                    else -> "—"
                }
                val boardStr = when {
                    boardSeen -> String.format(Locale.US, "✓ %d crn (%.2f px)", boardCorners, if (boardRms.isFinite()) boardRms else 0f)
                    boardMarkers > 0 -> "$boardMarkers markers (move closer)"
                    else -> "not seen"
                }
                liveMetrics.text = String.format(
                    Locale.US,
                    "[%s] gyro: %.2f°/s (≤%.2f) · accStd: %.3f (≤%.3f)\n" +
                        "flow@30cm: %.1f / %.1f / %.1f px/s (≤%.1f / %.1f / %.1f) · %d trk\n" +
                        "depth: %.0f cm · vis: %.1f mm/s · anchor: %s · board: %s",
                    srcTag, gyroDeg, effGyroDeg, m.accStdMps2, effAcc,
                    m.flowCohRatePxps, m.flowMedRatePxps, m.flowP75RatePxps,
                    effCoh, effMed, effP75, m.flowCount,
                    depthCm, visMmS, anchorStr, boardStr,
                )
            } else if (v == null || !v.initialized) {
                liveStatusBadge.setBackgroundColor(0xFF37474F.toInt())
                liveStatusBadge.text = "○ Initializing SuperVINS VIO…"
                liveMetrics.text = "Move phone gently in a small circle to initialize SuperVINS VIO…"
            }

            if (boardTuneStaging && !running) {
                val ready = v != null && v.initialized && m != null
                speedBanner.visibility = View.VISIBLE
                speedBanner.setBackgroundColor(0xFF1E293B.toInt())
                speedBanner.text = String.format(
                    Locale.US,
                    "LIVE SPEED: %4.1f cm/s (%s) · Slow creep = 1.0–2.5 cm/s",
                    liveSpdCmS, spdSrc,
                )
                dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                    text = "Start (40 s)"
                    isEnabled = ready && boardSeen
                }
                dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                    text = "Back"
                    isEnabled = true
                }
                if (ready && boardSeen) {
                    phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                    phaseBanner.text = "✓ Ready — Tap Start (3s prep + 5 × 8s moves)"
                } else if (ready && boardMarkers > 0) {
                    phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                    phaseBanner.text = "Hold board flat & steady to lock corners"
                } else if (ready) {
                    phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                    phaseBanner.text = "Aim camera at ChArUco board to begin"
                } else {
                    phaseBanner.setBackgroundColor(0xFF263238.toInt())
                    phaseBanner.text = "Initializing VIO (move phone gently)…"
                }
            } else if (!running && !finished) {
                speedBanner.visibility = View.GONE
                val ready = v != null && v.initialized && m != null
                dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = ready
                dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.isEnabled = ready
                if (ready && boardSeen) {
                    phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                    phaseBanner.text = "VIO + ChArUco Locked — ready for Auto-Tune"
                } else if (ready) {
                    phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                    phaseBanner.text = "VIO Ready — adjust live or tap ChArUco Auto-Tune"
                } else {
                    phaseBanner.setBackgroundColor(0xFF263238.toInt())
                    phaseBanner.text = if (v?.initialized == true) "Waiting for visual tracks…" else "Initializing VIO (move phone gently)…"
                }
            } else if (boardTuneSolving) {
                speedBanner.visibility = View.GONE
                val (doneT, totT) = v?.zuptAutoTuneProgress() ?: (0 to 15)
                progress.progress = if (totT > 0) ((doneT * 1000) / totT).coerceIn(0, 1000) else 0
                phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                phaseBanner.text = String.format(
                    Locale.US,
                    "Auto-Tuning ZUPT · Replay %d / %d…",
                    doneT, totT.coerceAtLeast(1),
                )
            } else if (boardTuneCountdown) {
                val prepElapsed = android.os.SystemClock.elapsedRealtime() - countdownStartMs
                if (prepElapsed >= prepCountdownMs) {
                    beginBoardCaptureNow()
                } else {
                    val remSec = ((prepCountdownMs - prepElapsed).coerceAtLeast(0L)) / 1000.0
                    progress.progress = ((prepElapsed * 1000L) / prepCountdownMs).toInt().coerceIn(0, 1000)
                    phaseBanner.setBackgroundColor(0xFF283593.toInt())
                    phaseBanner.text = String.format(
                        Locale.US,
                        "GET READY (%.1fs) · First: 1/5 Gentle circle over board",
                        remSec,
                    )
                    speedBanner.visibility = View.VISIBLE
                    speedBanner.setBackgroundColor(0xFF1E293B.toInt())
                    speedBanner.text = String.format(
                        Locale.US,
                        "LIVE SPEED: %4.1f cm/s (%s) · Phase 1 target: 3–10 cm/s",
                        liveSpdCmS, spdSrc,
                    )
                }
            } else if (boardTuneRecording) {
                val elapsed = android.os.SystemClock.elapsedRealtime() - startWallMs
                if (elapsed >= boardTotalMs) {
                    boardTuneRecording = false
                    zuptGtSampleHook = null
                    speedBanner.visibility = View.GONE
                    setCompactHudMode(false)
                    val (imuCnt, frameCnt) = v?.stopZuptAutoTuneRecord() ?: (0 to 0)
                    val gtTsArr: DoubleArray
                    val gtXyzArr: DoubleArray
                    synchronized(gtLock) {
                        gtTsArr = gtTsList.toDoubleArray()
                        gtXyzArr = gtXyzList.toDoubleArray()
                    }
                    col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                    if (v == null || gtTsArr.size < 40 || frameCnt < 60 || imuCnt < 200) {
                        running = false
                        finished = true
                        failureNote = String.format(
                            Locale.US,
                            "Not enough ChArUco frames (%d GT, %d VIO frames). Keep the board clearly visible during all 5 phases and retry.",
                            gtTsArr.size, frameCnt,
                        )
                        v?.applyZuptConfig(cfgBeforeBoardTune)
                        phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                        phaseBanner.text = "ChArUco Auto-Tune needs retry"
                        refreshControls()
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                            text = "Retry Auto-Tune"
                            isEnabled = true
                        }
                        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                            text = "5-Cycle (No Board)"
                            isEnabled = true
                        }
                    } else {
                        boardTuneSolving = true
                        progress.progress = 0
                        phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                        phaseBanner.text = "Auto-Tuning ZUPT · Replaying SuperVINS…"
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.text = "Solving…"
                        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                            text = "5-Cycle (No Board)"
                            isEnabled = false
                        }
                        Thread({
                            val tuneRes = v.runZuptAutoTune(gtTsArr, gtXyzArr, cfgBeforeBoardTune)
                            main.post {
                                if (!dlg.isShowing) return@post
                                running = false
                                boardTuneSolving = false
                                finished = true
                                progress.progress = 1000
                                if (tuneRes != null) {
                                    failureNote = null
                                    lastAutoTuneScorecard = tuneRes.scorecard()
                                    activeCfg = tuneRes.toConfig(cfgBeforeBoardTune)
                                    baseSnapshotCfg = activeCfg
                                    android.util.Log.i("ZuptCalibration", "ChArUco Auto-Tune OK: ${activeCfg.summary(imuFloor)} | ${tuneRes.scorecard().replace('\n', ' ')}")
                                    ZuptCalibration.save(filesDir, activeCfg)
                                    v.applyZuptConfig(activeCfg)
                                    syncZuptToggleUi(activeCfg)
                                    phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                                    phaseBanner.text = String.format(
                                        Locale.US,
                                        "✓ AUTO-TUNED (ATE %.1fmm · snap %.1fmm)",
                                        tuneRes.bestAteMm, tuneRes.bestMaxSnapMm,
                                    )
                                    status("ZUPT ChArUco Auto-Tuned: ${activeCfg.summary(imuFloor)}")
                                } else {
                                    failureNote = "Replay auto-tune did not converge (keep board visible with gentle motion in Phase 1). Restored previous config."
                                    activeCfg = cfgBeforeBoardTune
                                    v.applyZuptConfig(activeCfg)
                                    syncZuptToggleUi(activeCfg)
                                    phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                                    phaseBanner.text = "Auto-Tune failed — retry"
                                }
                                refreshControls()
                                dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                                    text = "Redo Auto-Tune"
                                    isEnabled = true
                                }
                                dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                                    text = "5-Cycle (No Board)"
                                    isEnabled = true
                                }
                            }
                        }, "zupt-autotune-solve").start()
                    }
                } else {
                    progress.progress = ((elapsed * 1000L) / boardTotalMs).toInt().coerceIn(0, 1000)
                    var pIdx = boardPhaseEndsMs.lastIndex
                    for (k in boardPhaseEndsMs.indices) {
                        if (elapsed < boardPhaseEndsMs[k]) {
                            pIdx = k
                            break
                        }
                    }
                    if (pIdx != lastPhaseIdx) {
                        lastPhaseIdx = pIdx
                        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                    }
                    val remSec = ((boardPhaseEndsMs[pIdx] - elapsed).coerceAtLeast(0L)) / 1000.0
                    val nextHint = if (remSec <= 1.5 && pIdx + 1 < boardPhaseShortNext.size) {
                        "  → Next: ${boardPhaseShortNext[pIdx + 1]}"
                    } else ""
                    phaseBanner.setBackgroundColor(boardPhaseColors[pIdx])
                    phaseBanner.text = String.format(Locale.US, "%s (%.1fs)%s", boardPhasePrompts[pIdx], remSec, nextHint)
                    when (pIdx) {
                        0 -> renderSpeedCoach(2.5, 11.0, "3–10 cm/s")
                        1, 4 -> renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                        2 -> renderSpeedCoach(0.8, 2.6, "1–2.5 cm/s")
                        else -> renderSpeedCoach(1.4, 4.8, "1.5–4.5 cm/s")
                    }
                }
            } else if (running) {
                val rawElapsed = android.os.SystemClock.elapsedRealtime() - startWallMs
                if (rawElapsed < prepCountdownMs) {
                    val remSec = ((prepCountdownMs - rawElapsed).coerceAtLeast(0L)) / 1000.0
                    progress.progress = ((rawElapsed * 1000L) / prepCountdownMs).toInt().coerceIn(0, 1000)
                    phaseBanner.setBackgroundColor(0xFF283593.toInt())
                    phaseBanner.text = String.format(
                        Locale.US,
                        "GET READY (%.1fs) · First: Cycle 1/%d HOLD STILL",
                        remSec, ZuptCalibration.CYCLES,
                    )
                    renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                } else {
                    val elapsed = rawElapsed - prepCountdownMs
                    if (elapsed >= totalDurationMs) {
                        running = false
                        finished = true
                        speedBanner.visibility = View.GONE
                        progress.progress = 1000
                        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                        when (val outcome = ZuptCalibration.solve(stillSamples, slowMoveSamples, imuFloor = imuFloor)) {
                            is ZuptCalibration.SolveOutcome.Ok -> {
                                failureNote = null
                                activeCfg = outcome.config
                                baseSnapshotCfg = outcome.config
                                android.util.Log.i("ZuptCalibration", "${activeCfg.summary(imuFloor)} | ${activeCfg.diagnostics} | ${activeCfg.note}")
                                ZuptCalibration.save(filesDir, activeCfg)
                                vio?.applyZuptConfig(activeCfg)
                                syncZuptToggleUi(activeCfg)
                                phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                                phaseBanner.text = "CALIBRATED & SAVED — fine-tune live below"
                                status("ZUPT calibrated: ${activeCfg.summary(imuFloor)}")
                            }
                            is ZuptCalibration.SolveOutcome.Failed -> {
                                failureNote = outcome.reason
                                android.util.Log.w("ZuptCalibration", "Solve failed: ${outcome.reason}")
                                vio?.applyZuptConfig(activeCfg)
                                phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                                phaseBanner.text = "Calibration needs retry"
                            }
                        }
                        refreshControls()
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = true
                        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                            text = "Redo (5 cycles)"
                            isEnabled = true
                        }
                    } else {
                        progress.progress = ((elapsed * 1000L) / totalDurationMs).toInt().coerceIn(0, 1000)
                        val cycleIdx = (elapsed / totalCycleMs).toInt().coerceIn(0, ZuptCalibration.CYCLES - 1)
                        val inCycleMs = elapsed % totalCycleMs
                        val isStill = inCycleMs < ZuptCalibration.STILL_MS
                        val phaseIdx = cycleIdx * 2 + if (isStill) 0 else 1
                        val phaseLenMs = if (isStill) ZuptCalibration.STILL_MS else ZuptCalibration.SLOW_MOVE_MS
                        val inPhaseMs = if (isStill) inCycleMs else (inCycleMs - ZuptCalibration.STILL_MS)
                        val remSec = ((phaseLenMs - inPhaseMs).coerceAtLeast(0L)) / 1000.0

                        if (phaseIdx != lastPhaseIdx) {
                            lastPhaseIdx = phaseIdx
                            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                        }
                        if (isStill) {
                            val nextCue = if (remSec <= 1.1) {
                                " → Next: ${ZuptCalibration.SLOW_CREEP_PROMPTS[cycleIdx % ZuptCalibration.SLOW_CREEP_PROMPTS.size]}"
                            } else ""
                            phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                            phaseBanner.text = String.format(
                                Locale.US, "Cycle %d/%d · HOLD STILL (%.1fs)%s",
                                cycleIdx + 1, ZuptCalibration.CYCLES, remSec, nextCue,
                            )
                            renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                        } else {
                            val nextCue = if (remSec <= 1.1 && cycleIdx + 1 < ZuptCalibration.CYCLES) " → Next: HOLD STILL" else ""
                            phaseBanner.setBackgroundColor(0xFFE65100.toInt())
                            val cue = ZuptCalibration.SLOW_CREEP_PROMPTS[cycleIdx % ZuptCalibration.SLOW_CREEP_PROMPTS.size]
                            phaseBanner.text = String.format(
                                Locale.US, "Cycle %d/%d · %s (%.1fs)%s",
                                cycleIdx + 1, ZuptCalibration.CYCLES, cue, remSec, nextCue,
                            )
                            renderSpeedCoach(0.8, 2.6, "1–2.5 cm/s")
                        }

                        // Record only unique VIO intervals inside trimmed interior of each phase.
                        val inCore = inPhaseMs >= ZuptCalibration.EDGE_TRIM_START_MS &&
                            inPhaseMs <= (phaseLenMs - ZuptCalibration.EDGE_TRIM_END_MS)
                        if (inCore && m != null && m.flowCount >= 10 && m != lastRecordedSample) {
                            lastRecordedSample = m
                            if (isStill) stillSamples.add(m) else slowMoveSamples.add(m)
                        }
                    }
                }
            }
            if (dlg.isShowing) main.postDelayed(this, 50L)
        }
    }

    dlg.setOnShowListener {
        dlg.window?.let { w ->
            w.setGravity(Gravity.BOTTOM)
            w.setDimAmount(0.12f)
        }
        val pos = dlg.getButton(AlertDialog.BUTTON_POSITIVE)
        pos.isEnabled = false
        pos.setOnClickListener {
            when {
                boardTuneStaging -> startBoardAutoTune()
                !running -> enterBoardAutoTuneStaging()
            }
        }
        val neu = dlg.getButton(AlertDialog.BUTTON_NEUTRAL)
        neu.isEnabled = false
        neu.setOnClickListener {
            when {
                boardTuneCountdown || boardTuneRecording -> cancelBoardAutoTuneRecording()
                boardTuneStaging -> exitBoardAutoTuneStaging()
                running && !boardTuneSolving -> cancelFiveCycleRun()
                !running -> startRun()
            }
        }
    }
    dlg.setOnDismissListener {
        zuptCalibTicker?.let { main.removeCallbacks(it) }
        zuptCalibTicker = null
        zuptGtSampleHook = null
        zuptCalibDialog = null
        vio?.cancelZuptAutoTune()
        // Restore freehand skip-board state once the ZUPT dialog closes.
        syncSplatCameraMode()
        // Persist any live slider/mode adjustment and ensure SuperVINS runs the active config.
        if (!running) {
            ZuptCalibration.save(filesDir, activeCfg)
        }
        val finalCfg = ZuptCalibration.load(filesDir)
        vio?.applyZuptConfig(finalCfg)
        syncZuptToggleUi(finalCfg)
    }
    zuptCalibDialog = dlg
    zuptCalibTicker = tick
    dlg.show()
    // Force ChArUco board detection ON while the ZUPT dialog is open (even in Board-Free / Laser-Only / Fusion).
    engineSkipBoard = false
    processor.setSkipBoard(false)
    syncSplatCameraMode()
    main.post(tick)
}

/**
 * ChArUco 30 cm Known-Distance Accelerometer Trust Calibration:
 * Records synchronized 480 Hz IMU + SuperVINS stereo/mono feature packets + Wide ChArUco
 * metric camera poses while the user slides ~30 cm across the board, then runs a 4-core
 * headless SuperVINS replay sweep across ACC_N scales to hit exact 1.000 metric travel scale.
 */
internal fun MainActivity.showImuTrustCalibDialog() {
    if (imuTrustCalibDialog?.isShowing == true || zuptCalibDialog?.isShowing == true) return
    if (captureActive || focusCurveActive || fullRigCalibActive) {
        Toast.makeText(this, "Finish the current capture or calibration first.", Toast.LENGTH_SHORT).show()
        return
    }
    val dp = resources.displayMetrics.density
    fun px(v: Int) = (v * dp).toInt()

    val scroll = android.widget.ScrollView(this)
    val col = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setPadding(px(18), px(12), px(18), px(6))
    }
    scroll.addView(col)

    val phaseBanner = TextView(this).apply {
        textSize = 16.5f
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(px(12), px(9), px(12), px(9))
        setBackgroundColor(0xFF263238.toInt())
        setTextColor(0xFFFFFFFF.toInt())
        text = "Starting SuperVINS VIO…"
    }
    col.addView(phaseBanner)

    val travelBanner = TextView(this).apply {
        textSize = 14.5f
        typeface = android.graphics.Typeface.MONOSPACE
        setTypeface(typeface, android.graphics.Typeface.BOLD)
        setPadding(px(10), px(7), px(10), px(7))
        setBackgroundColor(0xFF1E293B.toInt())
        setTextColor(0xFFFFFFFF.toInt())
        text = "TRAVEL:  0.0 / 30.0 cm"
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = px(6) }
    }
    col.addView(travelBanner)

    val progress = android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
        max = 1000
        progress = 0
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = px(6) }
    }
    col.addView(progress)

    val detailText = TextView(this).apply {
        textSize = 12f
        typeface = android.graphics.Typeface.MONOSPACE
        setPadding(px(2), px(8), px(2), px(4))
        setTextColor(0xFFDDE5ED.toInt())
    }
    col.addView(detailText)

    // States: 0 = staging, 1 = warmup sway (2.5 s), 2 = 30 cm slide, 3 = endpoint settle (1.2 s),
    // 4 = solving (4-core SuperVINS replay), 5 = done.
    val STATE_STAGING = 0
    val STATE_WARMUP = 1
    val STATE_SLIDE = 2
    val STATE_SETTLE = 3
    val STATE_SOLVING = 4
    val STATE_DONE = 5

    val warmupDurationMs = 2500L
    val settleDurationMs = 1200L
    val maxSlideDurationMs = 40_000L
    val targetSpanCm = 30.0
    val minManualFinishCm = 18.0

    var state = STATE_STAGING
    var phaseStartMs = 0L
    var cfgBeforeTune = ZuptCalibration.load(filesDir)
    var lastScorecard: String? = null
    var failureNote: String? = null

    val gtLock = Any()
    val gtTsList = ArrayList<Double>(512)
    val gtXyzList = ArrayList<Double>(1536)
    var hasLastGt = false
    var lastGtTs = 0.0
    var lastGtX = 0.0
    var lastGtY = 0.0
    var lastGtZ = 0.0
    var hasAnchor = false
    var anchorX = 0.0
    var anchorY = 0.0
    var anchorZ = 0.0
    var liveDistCm = 0.0
    var maxSpanCm = 0.0
    var livePathCm = 0.0
    var slideActive = false

    val dlg = AlertDialog.Builder(this)
        .setTitle("Accelerometer Trust Calibration (30 cm)")
        .setView(scroll)
        .setPositiveButton("Start 30 cm Calibration", null)
        .setNeutralButton("Reset to 3.5×", null)
        .setNegativeButton("Close", null)
        .create()
    dlg.setCanceledOnTouchOutside(false)

    fun setHudDim(activeCapture: Boolean) {
        dlg.window?.let { w ->
            w.setGravity(Gravity.BOTTOM)
            w.setDimAmount(if (activeCapture) 0.0f else 0.12f)
        }
    }

    fun refreshIdleDetail(boardStr: String) {
        val saved = ImuTrustCalibration.load(filesDir)
        val curSt = AppSettings.load(this)
        val sb = StringBuilder()
        if (failureNote != null) {
            sb.append("Retry needed: ").append(failureNote).append("\n\n")
        } else if (lastScorecard != null) {
            sb.append(lastScorecard).append("\n\n")
        }
        if (saved != null) {
            sb.append("Saved: ").append(saved.shortSummary()).append('\n')
        } else {
            sb.append(
                String.format(
                    Locale.US,
                    "Active preset: ACC_N %.2f× · GYR_N %.2f× (uncalibrated)\n",
                    curSt.vioAccNoiseScale, curSt.vioGyrNoiseScale,
                ),
            )
        }
        if (lastScorecard == null) {
            sb.append("How it works:\n")
            sb.append("1. Aim at one side of the ChArUco board (keep board visible).\n")
            sb.append("2. Gentle 2.5 s sway to initialize replay VIO.\n")
            sb.append("3. Smoothly slide ~30 cm across the board, then hold 1.2 s.\n")
            sb.append("   (Or tap Finish & Solve anytime past 18 cm on smaller boards.)\n")
        }
        sb.append("Board: ").append(boardStr)
        detailText.text = sb.toString()
    }

    fun cancelRun() {
        zuptGtSampleHook = null
        vio?.cancelZuptAutoTune()
        vio?.applyZuptConfig(cfgBeforeTune)
        synchronized(gtLock) { slideActive = false }
        state = STATE_STAGING
        progress.progress = 0
        setHudDim(false)
    }

    fun beginSettlePhase() {
        synchronized(gtLock) { slideActive = false }
        state = STATE_SETTLE
        phaseStartMs = android.os.SystemClock.elapsedRealtime()
        progress.progress = 1000
        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Settling…"
            isEnabled = false
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
    }

    fun beginSolve() {
        zuptGtSampleHook = null
        synchronized(gtLock) { slideActive = false }
        setHudDim(false)
        val v = vio
        val (imuCnt, frameCnt) = v?.stopZuptAutoTuneRecord() ?: (0 to 0)
        val gtTsArr: DoubleArray
        val gtXyzArr: DoubleArray
        val capturedSpanCm: Double
        synchronized(gtLock) {
            gtTsArr = gtTsList.toDoubleArray()
            gtXyzArr = gtXyzList.toDoubleArray()
            capturedSpanCm = maxSpanCm
        }
        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
        if (v == null || gtTsArr.size < 25 || frameCnt < 40 || imuCnt < 200 || capturedSpanCm < 12.0) {
            state = STATE_DONE
            progress.progress = 0
            v?.applyZuptConfig(cfgBeforeTune)
            failureNote = String.format(
                Locale.US,
                "Not enough ChArUco travel (%d GT, %d VIO frames, %.1f cm span). Keep the ChArUco board in view and slide smoothly.",
                gtTsArr.size, frameCnt, capturedSpanCm,
            )
            phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
            phaseBanner.text = "Calibration needs retry"
            travelBanner.setBackgroundColor(0xFF451A1A.toInt())
            travelBanner.text = String.format(Locale.US, "CAPTURED: %.1f cm · %d GT frames", capturedSpanCm, gtTsArr.size)
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Retry 30 cm Calibration"
                isEnabled = true
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Reset to 3.5×"
                isEnabled = ImuTrustCalibration.load(filesDir) != null
            }
            return
        }

        state = STATE_SOLVING
        progress.progress = 0
        phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
        phaseBanner.text = "Calibrating ACC_N · Replaying SuperVINS…"
        travelBanner.setBackgroundColor(0xFF1E293B.toInt())
        travelBanner.text = String.format(
            Locale.US,
            "SOLVING 4-CORE REPLAY · %.1f cm (%d GT / %d VIO frames)",
            capturedSpanCm, gtTsArr.size, frameCnt,
        )
        detailText.text = "Sweeping ACC_N multipliers against metric ChArUco travel (ZUPT OFF, fixed-scale SE(3))…"
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Solving…"
            isEnabled = false
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
        val curSt = AppSettings.load(this)
        Thread({
            val res = v.runImuTrustAutoTune(gtTsArr, gtXyzArr, curSt.vioAccNoiseScale, curSt.vioGyrNoiseScale)
            main.post {
                if (!dlg.isShowing) return@post
                if (state != STATE_SOLVING) return@post
                state = STATE_DONE
                progress.progress = 1000
                v.applyZuptConfig(cfgBeforeTune)
                if (res != null) {
                    failureNote = null
                    lastScorecard = res.scorecard()
                    val saved = res.toSaved()
                    ImuTrustCalibration.save(this@showImuTrustCalibDialog, saved)
                    val refreshed = AppSettings.load(this@showImuTrustCalibDialog)
                    settings = refreshed
                    v.applyImuAndLaserTrust(refreshed)
                    android.util.Log.i(
                        "ImuTrustCalibration",
                        "ChArUco 30cm ACC_N Calibrated: ${saved.shortSummary()} | ${res.scorecard().replace('\n', ' ')}",
                    )
                    phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                    phaseBanner.text = String.format(
                        Locale.US,
                        "✓ CALIBRATED %.2f× (err %.1f mm · %.2f%%)",
                        res.bestAccScale, res.bestDistErrMm, res.bestScaleErrPct,
                    )
                    travelBanner.setBackgroundColor(0xFF14532D.toInt())
                    travelBanner.text = String.format(
                        Locale.US,
                        "BOARD %.1f cm vs VIO %.1f cm · ATE %.1f mm",
                        res.gtSpanCm, res.bestVioSpanCm, res.bestAteMm,
                    )
                    status(String.format(Locale.US, "Accelerometer trust calibrated: %.2f× (%.1f mm err)", res.bestAccScale, res.bestDistErrMm))
                } else {
                    failureNote = "Replay did not converge (keep the board well-lit & visible during the 2.5 s warmup sway and 30 cm slide)."
                    phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                    phaseBanner.text = "Calibration failed — retry"
                    travelBanner.setBackgroundColor(0xFF451A1A.toInt())
                    travelBanner.text = "No valid replay — previous setting kept"
                }
                dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                    text = "Recalibrate (30 cm)"
                    isEnabled = true
                }
                dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                    text = "Reset to 3.5×"
                    isEnabled = ImuTrustCalibration.load(filesDir) != null
                }
            }
        }, "imu-trust-autotune-solve").start()
    }

    fun startCapture() {
        val v = vio
        if (v == null || !v.initialized) {
            Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
            return
        }
        val latestR = processor.results.latest()
        if (latestR?.flag(FrameResult.H.DETECTED) != true) {
            Toast.makeText(this, "Point camera at the ChArUco board until corners lock first.", Toast.LENGTH_SHORT).show()
            return
        }
        cfgBeforeTune = ZuptCalibration.load(filesDir)
        failureNote = null
        lastScorecard = null
        synchronized(gtLock) {
            gtTsList.clear()
            gtXyzList.clear()
            hasLastGt = false
            lastGtTs = 0.0
            hasAnchor = false
            liveDistCm = 0.0
            maxSpanCm = 0.0
            livePathCm = 0.0
            slideActive = false
        }
        v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
        v.startZuptAutoTuneRecord()
        zuptGtSampleHook = { r ->
            if (r.flag(FrameResult.H.DETECTED)) {
                val rms = r[FrameResult.H.REPROJ_RMS].toDouble()
                val cx = r[FrameResult.H.CAM_X].toDouble()
                val cy = r[FrameResult.H.CAM_Y].toDouble()
                val cz = r[FrameResult.H.CAM_Z].toDouble()
                val tdShift = if (v.stereoVioCamera != null) v.stereoUwMinusWideTdSec else 0.0
                val ts = r.timestampNs * 1e-9 - tdShift
                if (ts > 0.0 && cx.isFinite() && cy.isFinite() && cz.isFinite() &&
                    (!rms.isFinite() || rms <= 1.5) && kotlin.math.abs(cz) > 50.0
                ) {
                    val xm = cx * 0.001
                    val ym = cy * 0.001
                    val zm = cz * 0.001
                    synchronized(gtLock) {
                        if (gtTsList.isEmpty() || ts > gtTsList.last()) {
                            gtTsList.add(ts)
                            gtXyzList.add(xm)
                            gtXyzList.add(ym)
                            gtXyzList.add(zm)
                            val jumpOk = if (!hasLastGt) {
                                true
                            } else {
                                val dt = ts - lastGtTs
                                val dx = xm - lastGtX
                                val dy = ym - lastGtY
                                val dz = zm - lastGtZ
                                val dM = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
                                dt > 0.18 || dM <= 0.14
                            }
                            if (jumpOk) {
                                if (slideActive) {
                                    if (!hasAnchor) {
                                        anchorX = xm; anchorY = ym; anchorZ = zm
                                        hasAnchor = true
                                    } else {
                                        val ax = xm - anchorX
                                        val ay = ym - anchorY
                                        val az = zm - anchorZ
                                        val dCm = kotlin.math.sqrt(ax * ax + ay * ay + az * az) * 100.0
                                        liveDistCm = dCm
                                        if (dCm > maxSpanCm) maxSpanCm = dCm
                                        if (hasLastGt) {
                                            val sx = xm - lastGtX
                                            val sy = ym - lastGtY
                                            val sz = zm - lastGtZ
                                            val stepCm = kotlin.math.sqrt(sx * sx + sy * sy + sz * sz) * 100.0
                                            if (stepCm in 0.18..12.0) livePathCm += stepCm
                                        }
                                    }
                                }
                                lastGtTs = ts
                                lastGtX = xm; lastGtY = ym; lastGtZ = zm
                                hasLastGt = true
                            }
                        }
                    }
                }
            }
        }
        state = STATE_WARMUP
        phaseStartMs = android.os.SystemClock.elapsedRealtime()
        progress.progress = 0
        setHudDim(true)
        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
            text = "Warming up…"
            isEnabled = false
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
            text = "Cancel"
            isEnabled = true
        }
    }

    // Ensure VIO is running and tracking silently while dialog is open.
    ensureVio {
        val v = vio ?: return@ensureVio
        if (!v.tracking) {
            v.warmupDone = false
            v.startTrackingSilent()
        }
    }

    val tick = object : Runnable {
        override fun run() {
            if (!dlg.isShowing) return
            val v = vio
            val latestR = processor.results.latest()
            val boardSeen = latestR?.flag(FrameResult.H.DETECTED) == true
            val boardCorners = latestR?.get(FrameResult.H.N_CORNERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
            val boardMarkers = latestR?.get(FrameResult.H.N_MARKERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
            val boardRms = latestR?.get(FrameResult.H.REPROJ_RMS)?.takeIf { it.isFinite() } ?: Float.NaN
            val boardStr = when {
                boardSeen -> String.format(Locale.US, "✓ %d crn (%.2f px)", boardCorners, if (boardRms.isFinite()) boardRms else 0f)
                boardMarkers > 0 -> "$boardMarkers markers (move closer)"
                else -> "not seen"
            }

            when (state) {
                STATE_STAGING -> {
                    val ready = v != null && v.initialized
                    val curSt = AppSettings.load(this@showImuTrustCalibDialog)
                    if (ready && boardSeen) {
                        phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                        phaseBanner.text = "✓ VIO + ChArUco Locked — Ready for 30 cm Slide"
                    } else if (ready) {
                        phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                        phaseBanner.text = "Aim camera at ChArUco board to begin"
                    } else {
                        phaseBanner.setBackgroundColor(0xFF263238.toInt())
                        phaseBanner.text = "Initializing VIO (move phone gently)…"
                    }
                    travelBanner.setBackgroundColor(0xFF1E293B.toInt())
                    travelBanner.text = String.format(
                        Locale.US,
                        "ACTIVE ACC_N: %.2f× · Board: %s",
                        curSt.vioAccNoiseScale, if (boardSeen) "LOCKED" else "waiting",
                    )
                    refreshIdleDetail(boardStr)
                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                        text = if (ImuTrustCalibration.load(filesDir) != null) "Recalibrate (30 cm)" else "Start 30 cm Calibration"
                        isEnabled = ready && boardSeen
                    }
                    dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                        text = "Reset to 3.5×"
                        isEnabled = ImuTrustCalibration.load(filesDir) != null
                    }
                }

                STATE_WARMUP -> {
                    val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                    val gtCnt = synchronized(gtLock) { gtTsList.size }
                    if (elapsed >= warmupDurationMs) {
                        synchronized(gtLock) {
                            slideActive = true
                            if (hasLastGt) {
                                anchorX = lastGtX; anchorY = lastGtY; anchorZ = lastGtZ
                                hasAnchor = true
                            } else {
                                hasAnchor = false
                            }
                            liveDistCm = 0.0
                            maxSpanCm = 0.0
                            livePathCm = 0.0
                        }
                        state = STATE_SLIDE
                        phaseStartMs = android.os.SystemClock.elapsedRealtime()
                        progress.progress = 0
                        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                    } else {
                        val rem = ((warmupDurationMs - elapsed).coerceAtLeast(0L)) / 1000.0
                        progress.progress = ((elapsed * 1000L) / warmupDurationMs).toInt().coerceIn(0, 1000)
                        phaseBanner.setBackgroundColor(0xFF0277BD.toInt())
                        phaseBanner.text = String.format(Locale.US, "1/3 · SMALL SWAY over start edge (%.1fs)", rem)
                        travelBanner.setBackgroundColor(0xFF1E293B.toInt())
                        travelBanner.text = String.format(
                            Locale.US,
                            "WARMUP (3–5 cm sway) · %d GT · %s",
                            gtCnt, if (boardSeen) "board ✓" else "KEEP BOARD IN VIEW",
                        )
                        detailText.text = "Initializing replay estimator… Next: smooth 30 cm slide across board ($boardStr)"
                    }
                }

                STATE_SLIDE -> {
                    val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                    val curSpan: Double
                    val curPath: Double
                    val curDist: Double
                    val gtCnt: Int
                    synchronized(gtLock) {
                        curSpan = maxSpanCm
                        curPath = livePathCm
                        curDist = liveDistCm
                        gtCnt = gtTsList.size
                    }
                    if (curSpan >= targetSpanCm || (curPath >= 45.0 && curSpan >= 20.0) || elapsed >= maxSlideDurationMs) {
                        beginSettlePhase()
                    } else {
                        progress.progress = ((curSpan / targetSpanCm) * 1000.0).toInt().coerceIn(0, 1000)
                        phaseBanner.setBackgroundColor(if (curSpan >= 24.0) 0xFF00695C.toInt() else 0xFFE65100.toInt())
                        phaseBanner.text = "2/3 · SLIDE 30 cm smoothly across board"
                        travelBanner.setBackgroundColor(
                            when {
                                !boardSeen -> 0xFFB71C1C.toInt()
                                curSpan >= minManualFinishCm -> 0xFF0277BD.toInt()
                                else -> 0xFF1E293B.toInt()
                            },
                        )
                        travelBanner.text = String.format(
                            Locale.US,
                            "TRAVEL: %4.1f / 30.0 cm (path %4.1f cm) · %s",
                            curSpan, curPath, if (boardSeen) "board ✓" else "BOARD LOST!",
                        )
                        detailText.text = String.format(
                            Locale.US,
                            "Live dist from start: %.1f cm · %d GT frames · %s\nKeep board corners visible while sliding smoothly across.",
                            curDist, gtCnt, boardStr,
                        )
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                            if (curSpan >= minManualFinishCm) {
                                text = String.format(Locale.US, "Finish & Solve (%.0f cm)", curSpan)
                                isEnabled = true
                            } else {
                                text = "Slide to 30 cm…"
                                isEnabled = false
                            }
                        }
                    }
                }

                STATE_SETTLE -> {
                    val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                    val curSpan: Double
                    val curPath: Double
                    synchronized(gtLock) {
                        curSpan = maxSpanCm
                        curPath = livePathCm
                    }
                    if (elapsed >= settleDurationMs) {
                        beginSolve()
                    } else {
                        val rem = ((settleDurationMs - elapsed).coerceAtLeast(0L)) / 1000.0
                        phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                        phaseBanner.text = String.format(Locale.US, "3/3 · HOLD STILL (%.1fs) to lock endpoint", rem)
                        travelBanner.setBackgroundColor(0xFF14532D.toInt())
                        travelBanner.text = String.format(
                            Locale.US,
                            "✓ %.1f cm span (%.1f cm path) · settling…",
                            curSpan, curPath,
                        )
                        detailText.text = "Capturing end-of-travel deceleration ($boardStr)"
                    }
                }

                STATE_SOLVING -> {
                    val (doneT, totT) = v?.zuptAutoTuneProgress() ?: (0 to 14)
                    val tot = totT.coerceAtLeast(1)
                    progress.progress = ((doneT * 1000) / tot).coerceIn(0, 1000)
                    phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                    phaseBanner.text = String.format(Locale.US, "Calibrating ACC_N · Replay %d / %d…", doneT, tot)
                }

                STATE_DONE -> {
                    refreshIdleDetail(boardStr)
                    val ready = v != null && v.initialized
                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = ready && boardSeen
                }
            }
            if (dlg.isShowing) main.postDelayed(this, 60L)
        }
    }

    dlg.setOnShowListener {
        setHudDim(false)
        val pos = dlg.getButton(AlertDialog.BUTTON_POSITIVE)
        pos.isEnabled = false
        pos.setOnClickListener {
            when (state) {
                STATE_STAGING, STATE_DONE -> startCapture()
                STATE_SLIDE -> {
                    val sp = synchronized(gtLock) { maxSpanCm }
                    if (sp >= minManualFinishCm) beginSettlePhase()
                }
            }
        }
        val neu = dlg.getButton(AlertDialog.BUTTON_NEUTRAL)
        neu.setOnClickListener {
            when (state) {
                STATE_WARMUP, STATE_SLIDE, STATE_SETTLE, STATE_SOLVING -> cancelRun()
                STATE_STAGING, STATE_DONE -> {
                    val existed = ImuTrustCalibration.clear(this@showImuTrustCalibDialog)
                    val refreshed = AppSettings.load(this@showImuTrustCalibDialog)
                    settings = refreshed
                    vio?.applyImuAndLaserTrust(refreshed)
                    lastScorecard = null
                    failureNote = null
                    state = STATE_STAGING
                    Toast.makeText(
                        this@showImuTrustCalibDialog,
                        if (existed) "Reset accelerometer trust to 3.5× default." else "Already on default preset.",
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            }
        }
    }

    dlg.setOnDismissListener {
        imuTrustCalibTicker?.let { main.removeCallbacks(it) }
        imuTrustCalibTicker = null
        zuptGtSampleHook = null
        imuTrustCalibDialog = null
        vio?.cancelZuptAutoTune()
        syncSplatCameraMode()
        val finalZupt = ZuptCalibration.load(filesDir)
        vio?.applyZuptConfig(finalZupt)
        syncZuptToggleUi(finalZupt)
    }

    imuTrustCalibDialog = dlg
    imuTrustCalibTicker = tick
    dlg.show()
    // Force ChArUco board detection ON while the dialog is open (even in Board-Free / Laser-Only / Fusion).
    engineSkipBoard = false
    processor.setSkipBoard(false)
    syncSplatCameraMode()
    main.post(tick)
}

internal fun MainActivity.restartVioForTuning() {
    warmupActive = false
    warmupTicker?.let { main.removeCallbacks(it) }
    stopVio()
    main.postDelayed({
        ensureVio {
            val v = vio ?: return@ensureVio
            v.warmupDone = false
            v.startTrackingSilent()
            startWarmup()
        }
    }, 300L)
}

internal fun MainActivity.toggleVioTracking() {
    val v = vio
    if (v == null || v.released) {
        banner("VIO STARTING\nLoading SuperVINS neural tracker…")
        status("Starting SuperVINS VIO…")
        ensureVio {
            if (isFinishing || isDestroyed) return@ensureVio
            val readyVio = vio
            if (readyVio == null || readyVio.released) {
                banner(null)
                Toast.makeText(this, "SuperVINS VIO failed to start — check logs", Toast.LENGTH_LONG).show()
                renderWizard()
                return@ensureVio
            }
            if (!readyVio.tracking) {
                readyVio.tracking = true
                startWarmup()
                status("VIO tracking started")
            }
            renderWizard()
        }
        return
    }
    v.tracking = !v.tracking
    if (!v.tracking) {
        v.spOverlay = false
        preScanVioActive = false
        processor.preScanVioActive = false
        processor.vioMemoryOverlay.clear()
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
        registerStillSensor(false)
        banner(null)
        status("VIO tracking stopped")
    } else {
        startWarmup()
        status("VIO tracking started")
    }
    syncVioPointsAndPreScanUi()
    renderWizard()
}

/**
 * Automatically starts & warms up SuperVINS VIO so board-free VIO-surface plane refitting has
 * live 3D landmarks. Pass [forceRestart] = true when starting an explicit Refit Plane so any
 * prior laser-pinned or drifted VIO session is completely torn down first.
 */
internal fun MainActivity.ensureVioTrackingForPlaneRefit(forceRestart: Boolean = false) {
    if (fullRigCalibActive || focusCurveActive || shouldKeepVioStopped()) return
    if (!forceRestart && vioStarting) return
    if (forceRestart && (vio != null || vioStarting)) {
        stopVioAfterFinishedScan()
    }
    val cur = vio
    if (cur == null || cur.released) {
        ensureVio {
            if (!isFinishing && !isDestroyed && processor.showPlaneRefitMarks) {
                val v = vio ?: return@ensureVio
                if (!v.tracking) {
                    v.startTrackingSilent()
                    startWarmup()
                }
                renderWizard()
            }
        }
    } else if (!cur.tracking) {
        cur.startTrackingSilent()
        startWarmup()
        main.post {
            if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
        }
    }
}

/** Clears the auto-plane (backing up any prior GOOD plane) and forces a clean VIO restart for guided board-free calibration. */
internal fun MainActivity.startCleanBoardFreePlaneRefit() {
    val st = settings ?: AppSettings.load(this)
    val boardPlane = readBoardPlaneSummaryCached()
    baselineJumpDialog?.dismiss()
    baselineJumpDialog = null
    guidedPlaneReviewDialog?.dismiss()
    guidedPlaneReviewDialog = null
    planeRefitMarksRequested = true
    processor.clearAutoLaserPlane(preservePriorGood = true)
    processor.showPlaneRefitMarks = true
    b.overlay.showPlaneRefitMarks = true
    vio?.setCalibrationRaCoActive(true)
    ensureVioTrackingForPlaneRefit(forceRestart = true)
    if (boardPlane != null && !st.stereoLaserDirect) {
        AppSettings.saveStereoLaserDirect(this, forceAutoPlane = true)
        applySettingsLive()
    } else {
        renderWizard()
    }
    Toast.makeText(
        this,
        "VIO restarted — follow the on-screen coach: sweep 14–54 cm & arc 3 sides, then tap Solve Plane",
        Toast.LENGTH_SHORT,
    ).show()
}

/**
 * Runs the unified guided 6-DoF Global BA laser-plane solver strictly on the chosen backend:
 * - `onPc = false`: Fast On-Phone 6-DoF Global BA (~2–3 s, offline, default)
 * - `onPc = true`: TOMPPIX CUDA GPU 6-DoF Global BA (`896×672 RaCo+ALIKED+LightGlue+`, ~5–8 s)
 * ZERO silent fallbacks between PC and phone; surfaces any failure explicitly in a dialog.
 */
internal fun MainActivity.triggerGuidedLaserPlaneSolve(
    onPc: Boolean,
    reuseSavedBundle: Boolean = false,
) {
    val st = settings ?: AppSettings.load(this)
    guidedPlaneReviewDialog?.dismiss()
    guidedPlaneReviewDialog = null

    val onDone: (Result<GuidedLaserPlaneCalibrator.SolveResult>) -> Unit = { outcome ->
        main.post {
            if (isFinishing || isDestroyed) return@post
            renderWizard()
            outcome.onSuccess { res ->
                showGuidedPlaneReviewDialog(res)
            }.onFailure { err ->
                val msg = err.message ?: if (onPc) "PC CUDA solve failed" else "On-Phone 6-DoF BA solve failed"
                AlertDialog.Builder(this)
                    .setTitle(if (onPc) "PC CUDA Calibration Failed" else "Calibration Solve Failed")
                    .setMessage(msg)
                    .setPositiveButton("OK", null)
                    .show()
            }
        }
    }

    val started = if (onPc) {
        processor.solveGuidedLaserPlaneOnPc(
            rawPcBaseUrl = st.pcWorkerUrl,
            wolRelayUrl = st.pcWorkerWolUrl,
            wolMac = st.pcWorkerWolMac,
            reuseSavedBundle = reuseSavedBundle,
            onComplete = onDone,
        )
    } else {
        processor.solveGuidedLaserPlaneOnPhone(onComplete = onDone)
    }
    if (started) {
        renderWizard()
    }
}

/** Displays honest 6-DoF BA calibration metrics with Save & Lock, Upgrade on PC (CUDA), and Redo actions. */
internal fun MainActivity.showGuidedPlaneReviewDialog(result: GuidedLaserPlaneCalibrator.SolveResult) {
    if (isFinishing || isDestroyed) return
    guidedPlaneReviewDialog?.dismiss()
    val p = result.plane
    val grade = p.qualityGrade()
    val icon = when (grade) {
        AutoLaserPlane.QualityGrade.GOOD -> "✓"
        AutoLaserPlane.QualityGrade.FAIR -> "◐"
        AutoLaserPlane.QualityGrade.BAD -> "⚠"
    }
    val weak = p.weakReasons()
    val msg = buildString {
        appendLine("Solver: ${result.solverLabel} (${String.format(Locale.US, "%.1f", result.elapsedSec)} s)")
        appendLine()
        appendLine(String.format(Locale.US, "• Baseline:  %.2f mm", p.baselineMm))
        appendLine(String.format(Locale.US, "• Yaw / Roll:  %+.2f°  /  %+.2f°", p.yawDeg, p.rollDeg))
        if (p.deskMadMm.isFinite()) {
            appendLine(String.format(Locale.US, "• Desk Flatness (3D):  ±%.2f mm", p.deskMadMm))
        }
        appendLine(String.format(Locale.US, "• Laser Plane MAD:  ±%.2f mm", p.residualMadMm))
        if (p.maxBinBiasMm.isFinite()) {
            appendLine(String.format(Locale.US, "• Near↔Far Bias:  %.2f mm", p.maxBinBiasMm))
        }
        if (p.zMinMm.isFinite() && p.zMaxMm.isFinite()) {
            appendLine(String.format(Locale.US, "• Depth Range:  %.0f–%.0f cm (%.0f mm span)", p.zMinMm * 0.1, p.zMaxMm * 0.1, p.zSpanMm))
        }
        if (p.azimuthSpanDeg.isFinite()) {
            appendLine(String.format(Locale.US, "• Arc Span:  %.0f°  (%d frames)", p.azimuthSpanDeg, result.framesUsed))
        }
        if (result.baRmsPx.isFinite()) {
            appendLine(String.format(Locale.US, "• 6-DoF BA Reproj:  %.2f px  (%d desk pts)", result.baRmsPx, result.baLandmarksUsed))
        }
        if (weak.isNotEmpty()) {
            appendLine()
            append("Notes: ${weak.joinToString(" · ")}")
        }
    }
    val builder = AlertDialog.Builder(this)
        .setTitle("$icon Laser Plane [${grade.label}]")
        .setMessage(msg)
        .setCancelable(true)
        .setPositiveButton("Save & Lock Plane") { _, _ ->
            saveCurrentBoardFreeLaserPlane(showToast = true)
        }
        .setNegativeButton("Redo") { _, _ ->
            startCleanBoardFreePlaneRefit()
        }
    if (!result.solvedOnPc) {
        builder.setNeutralButton("Upgrade on PC (CUDA)") { _, _ ->
            triggerGuidedLaserPlaneSolve(onPc = true, reuseSavedBundle = true)
        }
    }
    guidedPlaneReviewDialog = builder.setOnDismissListener {
        guidedPlaneReviewDialog = null
        renderWizard()
    }.show()
}

/** Explicitly writes the calibrated board-free laser plane to disk, freezes it, and stops calibration VIO. */
internal fun MainActivity.saveCurrentBoardFreeLaserPlane(showToast: Boolean = true): Boolean {
    baselineJumpDialog?.dismiss()
    baselineJumpDialog = null
    guidedPlaneReviewDialog?.dismiss()
    guidedPlaneReviewDialog = null
    val saved = processor.saveAndLockAutoLaserPlane()
    if (saved == null) {
        if (showToast) {
            Toast.makeText(
                this,
                "No solved laser plane yet — sweep the desk and tap Solve Plane first",
                Toast.LENGTH_SHORT,
            ).show()
        }
        return false
    }
    planeRefitMarksRequested = false
    processor.showPlaneRefitMarks = false
    b.overlay.showPlaneRefitMarks = false
    vio?.setCalibrationRaCoActive(false)
    vio?.resetLoopMap()
    stopVioAfterFinishedScan()
    syncSplatCameraMode()
    renderWizard()
    if (showToast) {
        Toast.makeText(
            this,
            String.format(
                Locale.US,
                "✓ Laser plane saved (%.1f mm · ±%.2f mm · %s)",
                saved.baselineMm,
                saved.residualMadMm,
                saved.qualityGrade().label,
            ),
            Toast.LENGTH_LONG,
        ).show()
    }
    return true
}

/** Aborts board-free laser plane refit, restores the previously saved plane if any, and stops calibration VIO. */
internal fun MainActivity.cancelBoardFreePlaneRefit(showToast: Boolean = true) {
    baselineJumpDialog?.dismiss()
    baselineJumpDialog = null
    guidedPlaneReviewDialog?.dismiss()
    guidedPlaneReviewDialog = null
    val restored = processor.cancelAutoLaserPlaneRefit()
    planeRefitMarksRequested = false
    processor.showPlaneRefitMarks = false
    b.overlay.showPlaneRefitMarks = false
    vio?.setCalibrationRaCoActive(false)
    vio?.resetLoopMap()
    stopVioAfterFinishedScan()
    syncSplatCameraMode()
    renderWizard()
    if (showToast) {
        val msg = if (restored != null) {
            String.format(Locale.US, "Refit cancelled — restored saved %.1f mm plane", restored.baselineMm)
        } else {
            "Laser plane refit cancelled"
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }
}

/** Prompts before leaving board-free calibration if a newly solved laser plane has not been saved yet. */
internal fun MainActivity.confirmLeaveWithUnsavedPlane(onProceed: () -> Unit) {
    val cand = processor.autoLaserPlane.lockedPlane
    if (!processor.hasUnsavedAutoPlane || cand == null || cand.source == AutoLaserPlane.SOURCE_STEREO) {
        onProceed()
        return
    }
    if (isFinishing || isDestroyed) {
        onProceed()
        return
    }
    AlertDialog.Builder(this)
        .setTitle("Save Calibrated Laser Plane?")
        .setMessage(
            String.format(
                Locale.US,
                "You calibrated a new laser plane (%.1f mm · ±%.2f mm · %s) that hasn't been saved yet.",
                cand.baselineMm,
                cand.residualMadMm,
                cand.qualityGrade().label,
            ),
        )
        .setPositiveButton("Save & Continue") { _, _ ->
            saveCurrentBoardFreeLaserPlane(showToast = true)
            onProceed()
        }
        .setNegativeButton("Discard") { _, _ ->
            cancelBoardFreePlaneRefit(showToast = false)
            onProceed()
        }
        .setNeutralButton("Stay", null)
        .show()
}

/** Warns the user whenever a refitted board-free plane shifts >8% from the previous GOOD baseline. */
internal fun MainActivity.showBaselineJumpWarningDialog(
    jump: AutoLaserPlane.BaselineJumpWarning,
    prior: AutoLaserPlane.PlaneModel,
    candidate: AutoLaserPlane.PlaneModel,
) {
    if (isFinishing || isDestroyed) return
    if (baselineJumpDialog?.isShowing == true) return
    val msg = String.format(
        Locale.US,
        "New plane baseline %.1f mm shifted %+.1f%% from your previous GOOD plane (%.1f mm).\n\n" +
            "Unless you physically moved the laser on the mount, this usually means VIO scale " +
            "drifted during sweeping — which will shrink or stretch your scans.\n\n" +
            "Fit diagnostics: MAD %.2f mm · Desk ±%.2f mm · Surf %.2f mm",
        jump.newBaselineMm,
        jump.relDeltaPct,
        jump.previousBaselineMm,
        candidate.residualMadMm,
        if (candidate.deskMadMm.isFinite()) candidate.deskMadMm else 0.0,
        if (candidate.surfaceMadMm.isFinite()) candidate.surfaceMadMm else 0.0,
    )
    baselineJumpDialog = AlertDialog.Builder(this)
        .setTitle("⚠ Laser Baseline Shifted (${jump.shortTag()})")
        .setMessage(msg)
        .setCancelable(true)
        .setPositiveButton("Refit Again") { _, _ ->
            startCleanBoardFreePlaneRefit()
        }
        .setNeutralButton(String.format(Locale.US, "Restore %.1f mm", prior.baselineMm)) { _, _ ->
            baselineJumpDialog = null
            val restored = processor.restorePriorGoodAutoPlane()
            planeRefitMarksRequested = false
            processor.showPlaneRefitMarks = false
            b.overlay.showPlaneRefitMarks = false
            stopVioAfterFinishedScan()
            renderWizard()
            if (restored != null) {
                Toast.makeText(
                    this,
                    String.format(Locale.US, "Restored previous %.1f mm laser plane", restored.baselineMm),
                    Toast.LENGTH_SHORT,
                ).show()
            }
        }
        .setNegativeButton(String.format(Locale.US, "Save %.1f mm (Rig Moved)", jump.newBaselineMm)) { _, _ ->
            processor.confirmBaselineJumpPlane()
            saveCurrentBoardFreeLaserPlane(showToast = true)
        }
        .setOnCancelListener {
            processor.dismissPendingBaselineJumpWarning()
        }
        .setOnDismissListener {
            baselineJumpDialog = null
            renderWizard()
        }
        .show()
    renderWizard()
}

/** The warm-up IS the OpenVINS static initialisation: still -> move -> initialized = tracking. */
internal fun MainActivity.launchPendingCaptureStep() {
    when (pendingCaptureStep) {
        Step.SPLAT -> startSplatCapture()
        else -> performScanStart(laserOnly = true)
    }
}
