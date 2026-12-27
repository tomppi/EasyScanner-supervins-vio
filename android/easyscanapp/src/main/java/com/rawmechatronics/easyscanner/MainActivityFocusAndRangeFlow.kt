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
import com.rawmechatronics.easyscanner.MainActivity.Quintuple
import com.rawmechatronics.easyscanner.MainActivity.AutoBoxStage

/**
 * Live working-distance HUD & capture range gate.
 *
 * Measures distance directly from freehand LASER_CAM 3D points (falling back to board
 * distance when no laser is present). When the capture gate is enabled during a scan,
 * out-of-range frames are dropped in FrameProcessor and board cloud accumulation pauses
 * until the camera returns inside [captureMinCm..captureMaxCm].
 */
internal fun MainActivity.updateRangeHud(r: FrameResult) {
    val st = settings ?: return
    val ev = processor.lastRangeEval
    val targetMm = focusTargetMm() ?: 380.0
    val targetCm = (targetMm / 10.0).roundToInt()
    val tolCm = st.captureToleranceCm
    val minCm = (targetCm - tolCm).coerceAtLeast(8)
    val maxCm = targetCm + tolCm
    val suppressLaser = shouldSuppressLaser()
    val gateOn = !suppressLaser && st.captureRangeEnabled && (st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus) && (laserEnabled() || ev.source == "board")
    val distCm = if (ev.distanceMm.isFinite()) (ev.distanceMm / 10.0).roundToInt() else -1
    val activeCapture = !userPausedScan && (processor.recordingActive || scanOn || rangePausedByApp)
    val nowMs = android.os.SystemClock.elapsedRealtime()
    val inStartGrace = nowMs < scanStartGraceUntilMs && !ev.distanceMm.isFinite()

    // Auto-pause when out of focus range and automatically resume as soon as back in range.
    if (gateOn && activeCapture && !inStartGrace) {
        if (!ev.allowCapture) {
            if (!rangePausedByApp || (scanOn && nowMs - lastRangeCmdMs >= 300L)) {
                rangePausedByApp = true
                lastRangeCmdMs = nowMs
                if (scanOn) processor.command(Cmd.SCAN_STOP)
            }
        } else {
            if (rangePausedByApp || (processor.recordingActive && !scanOn && nowMs - lastRangeCmdMs >= 300L)) {
                rangePausedByApp = false
                lastRangeCmdMs = nowMs
                if (!scanOn) processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
            }
        }
    } else if (rangePausedByApp && (!gateOn || inStartGrace)) {
        rangePausedByApp = false
        lastRangeCmdMs = nowMs
        if (!userPausedScan && !suppressLaser && !scanOn) {
            processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
        }
    }

    val card = b.rangeCard
    val banner = b.rangeBanner
    val sub = b.rangeSub
    val gauge = b.rangeGauge

    // Hide the Scan range card during calibration or Live Mesh; Live Mesh shows its compact red/green dot pill.
    if (liveMesh.active) {
        card.visibility = View.GONE
        b.topDistPill.visibility = View.GONE
        b.cleanDistPill.visibility = View.GONE
        updateLiveMeshDistanceDot(targetMm, tolCm, ev)
        return
    }
    b.liveMeshDistPill.visibility = View.GONE
    updateFusionPreviewBadge()
    if (!proHud) {
        // In Clean Mode, keep the top-left frosted status/distance pill ALWAYS visible on Scan/Splat/Calibrate
        // so the floating top bar stays balanced (shows "Ready" / "Splat" when no laser distance yet).
        val dp = resources.displayMetrics.density
        val onSplat = wizard.step == Step.SPLAT
        val (pillKey, pillText, dotCol, pillFill, pillStroke) = when {
            onSplat -> Quintuple(
                if (splatSession != null && splatSession?.paused == false) "splat_rec" else "splat_idle",
                if (splatSession != null) "Splat · ${splatSession?.savedCount ?: 0}" else "Splat",
                if (splatSession != null && splatSession?.paused == false) 0xFFEF4444.toInt() else 0xFF38BDF8.toInt(),
                0xA6111622.toInt(),
                0x2EFFFFFF,
            )
            preScanVioActive -> Quintuple(
                "prescan",
                "Pre-Scan",
                0xFF38BDF8.toInt(),
                0xA6111622.toInt(),
                0x4438BDF8,
            )
            ev.status == CaptureRangeGate.Status.IN_RANGE && distCm > 0 -> Quintuple(
                if (activeCapture) "rec_ok" else "ok",
                if (activeCapture) "REC · $distCm cm" else "$distCm cm",
                if (activeCapture) 0xFFEF4444.toInt() else 0xFF34D399.toInt(),
                if (activeCapture) 0xCC064E3B.toInt() else 0xA6111622.toInt(),
                if (activeCapture) 0xFF34D399.toInt() else 0x2EFFFFFF,
            )
            ev.status == CaptureRangeGate.Status.TOO_CLOSE && distCm > 0 -> Quintuple(
                if (gateOn) "close_red" else "close_amb",
                "◀ $distCm cm",
                if (gateOn) 0xFFEF4444.toInt() else 0xFFF59E0B.toInt(),
                if (gateOn) 0xCC451A1A.toInt() else 0xA6111622.toInt(),
                if (gateOn) 0xFFEF4444.toInt() else 0x80F59E0B.toInt(),
            )
            ev.status == CaptureRangeGate.Status.TOO_FAR && distCm > 0 -> Quintuple(
                if (gateOn) "far_red" else "far_amb",
                "▶ $distCm cm",
                if (gateOn) 0xFFEF4444.toInt() else 0xFFF59E0B.toInt(),
                if (gateOn) 0xCC451A1A.toInt() else 0xA6111622.toInt(),
                if (gateOn) 0xFFEF4444.toInt() else 0x80F59E0B.toInt(),
            )
            else -> Quintuple(
                if (activeCapture) "rec_unk" else "ready",
                if (activeCapture) "REC · aiming" else "Ready",
                if (activeCapture) 0xFFEF4444.toInt() else 0xFF34D399.toInt(),
                0xA6111622.toInt(),
                0x2EFFFFFF,
            )
        }
        if (lastTopDistStyleKey != pillKey) {
            lastTopDistStyleKey = pillKey
            b.cleanDistPill.background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = 999f * dp
                setColor(pillFill)
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), pillStroke)
            }
            b.cleanDistDot.background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.OVAL
                setColor(dotCol)
            }
        }
        b.cleanDistText.setIfChanged(pillText)
        b.cleanDistPill.visibility = View.VISIBLE
        b.topDistPill.visibility = View.GONE

        val needPauseCard = !suppressLaser && gateOn && activeCapture && !ev.allowCapture
        if (!needPauseCard) {
            card.visibility = View.GONE
            return
        }
    } else {
        b.cleanDistPill.visibility = View.GONE
        b.topDistPill.visibility = View.GONE
    }

    if (suppressLaser || (!expert && wizard.step != Step.FUSION && wizard.step != Step.LASER_ONLY && !readiness.isCalibStep(wizard.step))) {
        card.visibility = View.GONE
        return
    }
    // Hide the floating scan range banner during Board-Guided calibration so the ChArUco board stays unobstructed.
    if (!expert && readiness.isCalibStep(wizard.step) && settings?.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
        card.visibility = View.GONE
        return
    }
    val showCard = activeCapture || distCm > 0 || gateOn
    if (!showCard) {
        card.visibility = View.GONE
        return
    }

    val green = Color.parseColor("#22C55E")
    val red = Color.parseColor("#EF4444")
    val amber = Color.parseColor("#F59E0B")
    val slate = Color.parseColor("#94A3B8")

    val accent: Int
    val titleText: String
    when (ev.status) {
        CaptureRangeGate.Status.IN_RANGE -> {
            accent = green
            titleText = if (activeCapture) "● CAPTURING · $distCm cm" else "● IN RANGE · $distCm cm"
        }
        CaptureRangeGate.Status.TOO_CLOSE -> {
            accent = red
            titleText = if (activeCapture && gateOn) {
                "◀ TOO CLOSE · $distCm cm · PAUSED"
            } else {
                "◀ TOO CLOSE · $distCm cm (min $minCm)"
            }
        }
        CaptureRangeGate.Status.TOO_FAR -> {
            accent = red
            titleText = if (activeCapture && gateOn) {
                "▶ TOO FAR · $distCm cm · PAUSED"
            } else {
                "▶ TOO FAR · $distCm cm (max $maxCm)"
            }
        }
        CaptureRangeGate.Status.UNKNOWN -> {
            accent = if (activeCapture && gateOn && !ev.allowCapture) amber else slate
            titleText = when {
                activeCapture && gateOn && !ev.allowCapture -> "○ NO TARGET · PAUSED"
                activeCapture -> "● CAPTURING · aiming…"
                else -> "Focus $targetCm cm ±$tolCm cm"
            }
        }
    }

    val skipped = processor.rangeSkippedFrames
    val subText = buildString {
        append(
            when {
                gateOn -> "Focus $targetCm ±$tolCm cm ($minCm–$maxCm)"
                !st.manualFocus -> "Autofocus (range gate off)"
                else -> "Gate off · Focus $targetCm ±$tolCm cm"
            }
        )
        if (activeCapture && skipped > 0) append(" · $skipped skipped")
        append(" · tap")
    }

    card.visibility = View.VISIBLE
    banner.text = titleText
    banner.setTextColor(accent)
    sub.text = subText

    if (distCm > 0) {
        gauge.visibility = View.VISIBLE
        // Center the gauge on calibrated focus (50% = targetCm; 0% = target - 2*tol; 100% = target + 2*tol).
        val halfSpan = (tolCm * 2.0).coerceAtLeast(10.0)
        val norm = 0.5 + (distCm - targetCm) / (2.0 * halfSpan)
        gauge.progress = (norm * 100.0).roundToInt().coerceIn(2, 100)
        gauge.progressTintList = android.content.res.ColorStateList.valueOf(accent)
    } else {
        gauge.visibility = View.GONE
    }
}

/**
 * Compact red-green-red focus distance dot shown during Live Mesh (works with laser ON or OFF
 * by falling back from laser depth to live TSDF center-raycast depth).
 */
internal fun MainActivity.updateLiveMeshDistanceDot(targetMm: Double, tolCm: Int, laserEval: CaptureRangeGate.Eval) {
    val tolMm = tolCm * 10.0
    val minMm = (targetMm - tolMm).coerceAtLeast(80.0)
    val maxMm = targetMm + tolMm
    val rawMm = when {
        laserEval.distanceMm.isFinite() -> laserEval.distanceMm
        liveMesh.liveCenterDepthMm.isFinite() -> liveMesh.liveCenterDepthMm
        else -> Double.NaN
    }
    val src = if (laserEval.distanceMm.isFinite()) laserEval.source else "mesh"
    val ev = liveMeshRangeGate.evaluateDistance(rawMm, src, gateEnabled = true, minMm = minMm, maxMm = maxMm)
    val distCm = if (ev.distanceMm.isFinite()) (ev.distanceMm / 10.0).roundToInt() else -1
    val targetCm = (targetMm / 10.0).roundToInt()

    val dotColor: Int
    val label: String
    when (ev.status) {
        CaptureRangeGate.Status.IN_RANGE -> {
            dotColor = Color.parseColor("#22C55E") // bright green: optimal focus distance
            label = "$distCm cm"
        }
        CaptureRangeGate.Status.TOO_CLOSE -> {
            dotColor = Color.parseColor("#EF4444") // bright red: too close
            label = "Too close · $distCm cm"
        }
        CaptureRangeGate.Status.TOO_FAR -> {
            dotColor = Color.parseColor("#EF4444") // bright red: too far
            label = "Too far · $distCm cm"
        }
        CaptureRangeGate.Status.UNKNOWN -> {
            dotColor = Color.parseColor("#64748B") // neutral grey until surface measured
            label = "Focus $targetCm ±$tolCm cm"
        }
    }
    val dotBg = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.OVAL
        setColor(dotColor)
        setStroke((1.5f * resources.displayMetrics.density).toInt().coerceAtLeast(1), Color.argb(120, 255, 255, 255))
    }
    b.liveMeshDistPill.visibility = View.VISIBLE
    b.liveMeshDistDot.background = dotBg
    b.liveMeshDistText.text = label
}

/** Sleek obsidian bottom sheet to configure Focus Mode, Background Wall Clip, Range Gate, and Focus Sweep. */
internal fun MainActivity.showRangeDialog() {
    val st = settings ?: return
    var enabled = st.captureRangeEnabled
    var tolCm = st.captureToleranceCm
    var maxDepthCm = st.laserMaxDepthCm
    var selectedFocusMode = st.focusMode
    var sweepNearCm = processor.focusSweep.nearCm.coerceIn(10, 80)
    var sweepFarCm = processor.focusSweep.farCm.coerceIn(sweepNearCm + 4, 150)
    var sweepSpeedTenths = (processor.focusSweep.sweepRateDps * 10.0).roundToInt().coerceIn(5, 120)
    var pauseWideVio = processor.pauseWideVioInBoxEnabled
    var pauseWideVioChanged = false

    val targetMm = focusTargetMm() ?: 380.0
    val targetCm = (targetMm / 10.0).roundToInt()
    val targetDiopters = 1000.0 / targetMm
    val calRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
    val kdBadge = if (calRng != null) {
        "K(D) %.0f–%.0f cm".format(Locale.US, 100.0 / calRng.second, 100.0 / calRng.first)
    } else "±1.6 D safe cap"

    val dp = resources.displayMetrics.density
    fun px(v: Float) = (v * dp).toInt()
    fun rounded(fill: Int, stroke: Int = 0, r: Float = 14f, sw: Float = 1f) =
        android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = r * dp
            setColor(fill)
            if (stroke != 0) setStroke((sw * dp).toInt().coerceAtLeast(1), stroke)
        }
    fun styleSeek(sb: android.widget.SeekBar) {
        sb.progressTintList = android.content.res.ColorStateList.valueOf(0xFF6366F1.toInt())
        sb.thumbTintList = android.content.res.ColorStateList.valueOf(0xFFA5B4FC.toInt())
        sb.progressBackgroundTintList = android.content.res.ColorStateList.valueOf(0x33FFFFFF)
    }
    fun sectionLabel(text: String) = TextView(this).apply {
        this.text = text.uppercase(Locale.US)
        textSize = 10.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        letterSpacing = 0.08f
        setTextColor(0xFF64748B.toInt())
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(12f)
            bottomMargin = px(6f)
            marginStart = px(2f)
        }
    }

    val dlg = com.google.android.material.bottomsheet.BottomSheetDialog(this)
    val sheet = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
            setColor(0xFF11151F.toInt())
            setStroke(px(1f).coerceAtLeast(1), 0x26FFFFFF)
        }
        setPadding(px(16f), px(10f), px(16f), px(18f))
    }
    sheet.addView(View(this).apply {
        background = rounded(0x40FFFFFF, r = 99f)
        layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            bottomMargin = px(10f)
        }
    })

    // Header: Focus & Range + calibrated pill + Cancel
    val hdr = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = px(8f)
        }
    }
    val titleCol = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    titleCol.addView(TextView(this).apply {
        text = "Focus & Depth Range"
        textSize = 16.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
    })
    titleCol.addView(TextView(this).apply {
        text = "Calibrated focus: $targetCm cm (%.1f D)".format(Locale.US, targetDiopters)
        textSize = 11.5f
        setTextColor(0xFF94A3B8.toInt())
    })
    liveLaserAfHealth(st)?.let { afAlert ->
        titleCol.addView(TextView(this).apply {
            text = (if (afAlert.isError) "⚠ " else "") + afAlert.cueText
            textSize = 11.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(afAlert.color)
            setPadding(0, px(3f), 0, 0)
        })
    }
    hdr.addView(titleCol)
    hdr.addView(TextView(this).apply {
        text = "Cancel"
        textSize = 12f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(0xFF94A3B8.toInt())
        background = rounded(0x18FFFFFF, r = 999f)
        setPadding(px(12f), px(5f), px(12f), px(5f))
        setOnClickListener { dlg.dismiss() }
    })
    sheet.addView(hdr)

    val scroll = android.widget.ScrollView(this).apply {
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
    }
    val content = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
    scroll.addView(content)
    sheet.addView(scroll)

    // 1. Focus Mode selector cards
    content.addView(sectionLabel("Focus Mode"))
    val modeOptions = listOf(
        Triple(AppSettings.FocusMode.LIVE_LASER_AF, "Live Laser AF", "Follows live laser line · $kdBadge"),
        Triple(AppSettings.FocusMode.BOX_AF, "3D Scan Box AF", "Tracks locked 3D box · $kdBadge"),
        Triple(AppSettings.FocusMode.LOCKED, "Locked Focus", "Fixed lens distance + range gate"),
        Triple(AppSettings.FocusMode.FOCUS_SWEEP, "Focus Sweep", "Multi-depth sweep · $kdBadge"),
    )
    val modeCards = ArrayList<Triple<AppSettings.FocusMode, LinearLayout, TextView>>()
    lateinit var syncVisibilityForMode: () -> Unit

    modeOptions.forEachIndexed { i, (fm, label, sub) ->
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(13f), px(10f), px(13f), px(10f))
            isClickable = true
            isFocusable = true
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                if (i > 0) topMargin = px(6f)
            }
        }
        val tCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        tCol.addView(TextView(this).apply {
            text = label
            textSize = 13.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
        })
        tCol.addView(TextView(this).apply {
            text = sub
            textSize = 11.5f
            setTextColor(0xFF94A3B8.toInt())
        })
        val checkTv = TextView(this).apply {
            text = "✓"
            textSize = 15f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFF818CF8.toInt())
        }
        card.addView(tCol)
        card.addView(checkTv)
        card.setOnClickListener {
            selectedFocusMode = fm
            syncVisibilityForMode()
        }
        modeCards += Triple(fm, card, checkTv)
        content.addView(card)
    }

    // 2. Background Wall Clip card (always visible)
    content.addView(sectionLabel("Background Wall Clip"))
    val clipCard = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
        setPadding(px(14f), px(12f), px(14f), px(10f))
    }
    val clipHdr = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
    }
    val clipTitleTv = TextView(this).apply {
        text = "Drop laser points farther than"
        textSize = 13f
        setTextColor(0xFFE2E8F0.toInt())
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    val clipBadgeTv = TextView(this).apply {
        textSize = 12f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(0xFF93C5FD.toInt())
        background = rounded(0x2238BDF8, r = 8f)
        setPadding(px(9f), px(3f), px(9f), px(3f))
    }
    clipHdr.addView(clipTitleTv)
    clipHdr.addView(clipBadgeTv)
    val clipSeek = android.widget.SeekBar(this).apply {
        max = 85 // 25..110 cm
        progress = (maxDepthCm - 25).coerceIn(0, 85)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(6f)
        }
    }
    styleSeek(clipSeek)
    clipCard.addView(clipHdr)
    clipCard.addView(clipSeek)
    content.addView(clipCard)

    // 3. Locked Focus Range Gate card (shown when Locked Focus selected)
    val gateCard = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
        setPadding(px(14f), px(10f), px(14f), px(10f))
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(10f)
        }
    }
    val gateRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
    }
    gateRow.addView(TextView(this).apply {
        text = "Pause capture outside focus band"
        textSize = 13f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    })
    val toggle = com.google.android.material.materialswitch.MaterialSwitch(this).apply {
        isChecked = enabled
    }
    gateRow.addView(toggle)
    val tolLabel = TextView(this).apply {
        textSize = 12f
        setTextColor(0xFF94A3B8.toInt())
        setPadding(0, px(6f), 0, px(2f))
    }
    val tolSeek = android.widget.SeekBar(this).apply {
        max = 36 // 4..40 cm
        progress = (tolCm - 4).coerceIn(0, 36)
    }
    styleSeek(tolSeek)
    gateCard.addView(gateRow)
    gateCard.addView(tolLabel)
    gateCard.addView(tolSeek)
    content.addView(gateCard)

    // 4. Focus Sweep settings card (shown ONLY when Focus Sweep selected!)
    val sweepCard = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
        setPadding(px(14f), px(12f), px(14f), px(12f))
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(10f)
        }
    }
    val sweepNearLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()) }
    val sweepNearSeek = android.widget.SeekBar(this).apply { max = 70; progress = (sweepNearCm - 10).coerceIn(0, 70) }
    styleSeek(sweepNearSeek)
    val sweepFarLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()); setPadding(0, px(6f), 0, 0) }
    val sweepFarSeek = android.widget.SeekBar(this).apply { max = 135; progress = (sweepFarCm - 15).coerceIn(0, 135) }
    styleSeek(sweepFarSeek)
    val sweepSpeedLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()); setPadding(0, px(6f), 0, 0) }
    val sweepSpeedSeek = android.widget.SeekBar(this).apply { max = 115; progress = (sweepSpeedTenths - 5).coerceIn(0, 115) }
    styleSeek(sweepSpeedSeek)
    sweepCard.addView(sweepNearLabel)
    sweepCard.addView(sweepNearSeek)
    sweepCard.addView(sweepFarLabel)
    sweepCard.addView(sweepFarSeek)
    sweepCard.addView(sweepSpeedLabel)
    sweepCard.addView(sweepSpeedSeek)

    fun syncLabels() {
        val lo = (targetCm - tolCm).coerceAtLeast(8)
        val hi = targetCm + tolCm
        tolLabel.text = "Allowed tolerance: ±$tolCm cm  ($lo–$hi cm)"
        clipBadgeTv.text = if (maxDepthCm >= 110) "Off" else "≤ $maxDepthCm cm"
        sweepNearLabel.text = "Sweep near: $sweepNearCm cm"
        sweepFarLabel.text = "Sweep far: $sweepFarCm cm"
        sweepSpeedLabel.text = String.format(Locale.US, "Sweep speed: %.1f D/s", sweepSpeedTenths / 10f)
    }
    if (calRng != null) {
        val calNearCm = (100.0 / calRng.second).roundToInt().coerceIn(10, 80)
        val calFarCm = (100.0 / calRng.first).roundToInt().coerceIn(calNearCm + 4, 150)
        sweepCard.addView(TextView(this).apply {
            text = "Match K(D) Curve ($calNearCm–$calFarCm cm)"
            textSize = 12.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFF93C5FD.toInt())
            gravity = Gravity.CENTER
            background = rounded(0x1E38BDF8, 0x4038BDF8, r = 10f)
            setPadding(px(12f), px(9f), px(12f), px(9f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(10f)
            }
            setOnClickListener {
                sweepNearCm = calNearCm
                sweepFarCm = calFarCm
                sweepNearSeek.progress = (sweepNearCm - 10).coerceIn(0, 70)
                sweepFarSeek.progress = (sweepFarCm - 15).coerceIn(0, 135)
                syncLabels()
            }
        })
    }
    content.addView(sweepCard)

    // Optional Stereo VIO in-box toggle (only when Box AF or box locked)
    var pauseWideCard: LinearLayout? = null
    if (stereoRig != null && st.stereoSuperVins) {
        val pCard = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
            setPadding(px(14f), px(8f), px(14f), px(8f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(10f)
            }
        }
        pCard.addView(TextView(this).apply {
            text = "Pause Wide stereo VIO inside 3D box"
            textSize = 12.5f
            setTextColor(0xFFCBD5E1.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        })
        val pSw = com.google.android.material.materialswitch.MaterialSwitch(this).apply {
            isChecked = pauseWideVio
            setOnCheckedChangeListener { _, checked ->
                pauseWideVio = checked
                pauseWideVioChanged = true
            }
        }
        pCard.addView(pSw)
        pauseWideCard = pCard
        content.addView(pCard)
    }

    // Secondary links row
    if (processor.targetTracker.isLocked || (!expert && !readiness.isCalibStep(wizard.step) && photoDir == null && splatSession == null)) {
        val linkRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(10f)
            }
        }
        if (processor.targetTracker.isLocked) {
            linkRow.addView(TextView(this).apply {
                text = "Clear 3D Box"
                textSize = 12f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFFFDA4AF.toInt())
                gravity = Gravity.CENTER
                background = rounded(0x22F43F5E, 0x45F43F5E, r = 10f)
                setPadding(px(10f), px(9f), px(10f), px(9f))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(6f) }
                setOnClickListener {
                    dlg.dismiss()
                    clearTrackedTarget()
                }
            })
        }
        if (!expert && !readiness.isCalibStep(wizard.step) && photoDir == null && splatSession == null) {
            linkRow.addView(TextView(this).apply {
                text = "Open Calibrate ▸"
                textSize = 12f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFF93C5FD.toInt())
                gravity = Gravity.CENTER
                background = rounded(0x16FFFFFF, 0x22FFFFFF, r = 10f)
                setPadding(px(10f), px(9f), px(10f), px(9f))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                setOnClickListener {
                    dlg.dismiss()
                    openStep(Step.CALIBRATE)
                }
            })
        }
        content.addView(linkRow)
    }

    syncVisibilityForMode = {
        modeCards.forEach { (fm, card, checkTv) ->
            val sel = fm == selectedFocusMode
            card.background = rounded(
                if (sel) 0xFF1A2238.toInt() else 0xFF161B27.toInt(),
                if (sel) 0xFF6366F1.toInt() else 0x1AFFFFFF,
                r = 12f,
                sw = if (sel) 1.3f else 1f,
            )
            checkTv.visibility = if (sel) View.VISIBLE else View.INVISIBLE
        }
        gateCard.visibility = if (selectedFocusMode == AppSettings.FocusMode.LOCKED) View.VISIBLE else View.GONE
        sweepCard.visibility = if (selectedFocusMode == AppSettings.FocusMode.FOCUS_SWEEP) View.VISIBLE else View.GONE
        pauseWideCard?.visibility = if (selectedFocusMode == AppSettings.FocusMode.BOX_AF || processor.targetTracker.isLocked) View.VISIBLE else View.GONE
    }

    toggle.setOnCheckedChangeListener { _, checked ->
        enabled = checked
        syncLabels()
    }
    tolSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) { tolCm = 4 + p; syncLabels() }
        override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
        override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
    })
    clipSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) { maxDepthCm = 25 + p; syncLabels() }
        override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
        override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
    })
    sweepNearSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
            sweepNearCm = (10 + progress).coerceIn(10, 80)
            if (sweepFarCm < sweepNearCm + 4) {
                sweepFarCm = (sweepNearCm + 4).coerceAtMost(150)
                sweepFarSeek.progress = (sweepFarCm - 15).coerceIn(0, 135)
            }
            syncLabels()
        }
        override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
        override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
    })
    sweepFarSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
            sweepFarCm = (15 + progress).coerceIn(15, 150)
            if (sweepNearCm > sweepFarCm - 4) {
                sweepNearCm = (sweepFarCm - 4).coerceAtLeast(10)
                sweepNearSeek.progress = (sweepNearCm - 10).coerceIn(0, 70)
            }
            syncLabels()
        }
        override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
        override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
    })
    sweepSpeedSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
        override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) { sweepSpeedTenths = (5 + progress).coerceIn(5, 120); syncLabels() }
        override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
        override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
    })
    syncLabels()
    syncVisibilityForMode()

    // Vivid Indigo Apply CTA pinned cleanly at bottom
    sheet.addView(TextView(this).apply {
        text = "Apply"
        textSize = 14.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
        gravity = Gravity.CENTER
        background = rounded(0xFF6366F1.toInt(), 0xFF818CF8.toInt(), r = 13f)
        setPadding(px(16f), px(13f), px(16f), px(13f))
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(14f)
        }
        setOnClickListener {
            AppSettings.saveCaptureRange(this@showRangeDialog, enabled, tolCm, maxDepthCm)
            AppSettings.saveFocusSweep(
                this@showRangeDialog,
                selectedFocusMode == AppSettings.FocusMode.FOCUS_SWEEP,
                sweepNearCm,
                sweepFarCm,
                sweepSpeedTenths / 10f,
            )
            processor.focusSweep.nearCm = sweepNearCm
            processor.focusSweep.farCm = sweepFarCm
            processor.focusSweep.sweepRateDps = sweepSpeedTenths / 10.0
            if (pauseWideVioChanged) {
                AppSettings.savePauseWideVioInBox(this@showRangeDialog, pauseWideVio)
                processor.pauseWideVioInBoxEnabled = pauseWideVio
                notifyAutoBox(
                    if (pauseWideVio) "Stereo VIO: pauses Wide inside 3D box (mono UW + IMU)"
                    else "Stereo VIO: stays full UW + Wide ON inside 3D box",
                )
            }
            val lockD = if (selectedFocusMode == AppSettings.FocusMode.LOCKED && !st.manualFocus) {
                camera.focusDiopters ?: processor.lastLaserFocusDiopters.takeIf { it.isFinite() && it > 0.2f }
            } else null
            applyFocusMode(selectedFocusMode, lockDiopters = lockD, notify = false)
            applySettingsLive()
            updateScanBoxBar()
            renderWizard()
            dlg.dismiss()
        }
    })

    dlg.setContentView(sheet)
    dlg.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
    dlg.show()
    (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
}

internal fun MainActivity.toggleQuickBoxTags() {
    if (autoBoxStage != AutoBoxStage.IDLE) {
        cancelPendingAutoBox(updateUi = false)
    }
    val next = if (tagTracker.enabled) TagTracker.Mode.OFF else TagTracker.Mode.VIO_PLUS_TAGS
    tagTracker.mode = next
    processor.preferTagPose = false
    AppSettings.saveTagMode(this, next)
    syncVioLoopClosureForTagMode()
    livePoseMode = if (next == TagTracker.Mode.VIO_PLUS_TAGS) {
        LiveMeshController.PoseMode.VIO_TAGS
    } else {
        LiveMeshController.PoseMode.VIO
    }
    liveMesh.setPoseMode(livePoseMode)
    updateLiveMeshButtons()
    if (next == TagTracker.Mode.VIO_PLUS_TAGS && vio?.tracking != true) {
        toggleVioTracking()
    }
    updateScanBoxBar()
    renderWizard()
    val sizeStr = String.format(Locale.US, "%.0f", tagTracker.tagSizeMm)
    notifyAutoBox(
        if (next == TagTracker.Mode.VIO_PLUS_TAGS) {
            "$sizeStr mm Tag Stabilization ON — keep 2–4 markers visible around object"
        } else {
            "12 mm Tag Stabilization OFF (SuperVINS VIO only)"
        },
    )
}

internal fun MainActivity.setBoxAutofocusEnabled(enabled: Boolean) {
    val next = if (enabled) AppSettings.FocusMode.BOX_AF else AppSettings.FocusMode.LIVE_LASER_AF
    applyFocusMode(next)
}

internal fun MainActivity.setFocusSweepEnabled(enabled: Boolean) {
    val next = if (enabled) AppSettings.FocusMode.FOCUS_SWEEP else AppSettings.FocusMode.LIVE_LASER_AF
    applyFocusMode(next)
}

/** Single authoritative focus-mode switcher shared across Calibrate, ScanBox bar, and Range dialog. */
internal fun MainActivity.applyFocusMode(
    focusMode: AppSettings.FocusMode,
    lockDiopters: Float? = null,
    notify: Boolean = true,
) {
    val closest = ((info?.maxDiopters ?: 10f) * 10).toInt().coerceIn(0, 100)
    val tenths = lockDiopters?.let { (it * 10f).roundToInt().coerceIn(0, closest) }
    AppSettings.saveFocusMode(this, focusMode, lockDioptersTenths = tenths)
    if (focusMode == AppSettings.FocusMode.LOCKED && lockDiopters != null) {
        processor.refFocusDiopters = lockDiopters
    }
    val st = AppSettings.load(this)
    settings = st
    syncFocusModeToPipeline(st)
    syncRangeSettings()
    camera.applySettings(effectiveCameraSettings(st))
    updateScanBoxBar()
    renderWizard()
    if (notify) {
        val fmModel = processor.focusIntrinsicsModel
        val calRng = fmModel.calibratedRangeDiopters
        val pdafTag = if (fmModel.hasFocusDistanceMap) " + PDAF" else ""
        val kdNote = if (calRng != null) {
            "K(D) live %.0f–%.0f cm%s".format(
                Locale.US,
                fmModel.trueDistanceMForCommandD(calRng.second) * 100.0,
                fmModel.trueDistanceMForCommandD(calRng.first) * 100.0,
                pdafTag,
            )
        } else "±1.6 D VIO-safe cap$pdafTag"
        val msg = when (focusMode) {
            AppSettings.FocusMode.LOCKED ->
                if (st.manualFocus) "Focus: Locked at ${focusText(st.focusDiopters)}"
                else "Focus: Locked (aim & tap Lock Focus)"
            AppSettings.FocusMode.LIVE_LASER_AF -> "Focus: Live Laser AF ($kdNote)"
            AppSettings.FocusMode.BOX_AF -> "Focus: 3D Scan Box AF ($kdNote · laser ignored)"
            AppSettings.FocusMode.FOCUS_SWEEP ->
                "Focus: Sweep ${st.focusSweepNearCm}↔${st.focusSweepFarCm} cm ($kdNote)"
        }
        notifyAutoBox(msg)
    }
}

internal fun MainActivity.syncFocusModeToPipeline(st: AppSettings) {
    val fm = st.focusMode
    processor.liveLaserAfEnabled = fm == AppSettings.FocusMode.LIVE_LASER_AF
    processor.boxAutofocusEnabled = fm == AppSettings.FocusMode.BOX_AF
    processor.focusSweep.enabled = fm == AppSettings.FocusMode.FOCUS_SWEEP
    processor.focusSweep.nearCm = st.focusSweepNearCm
    processor.focusSweep.farCm = st.focusSweepFarCm
    processor.focusSweep.sweepRateDps = st.focusSweepSpeedDps.toDouble()
    // Anchor focus-breathing compensation strictly to Kalibr's calibrated focus_diopters
    // (never overwrite with a drifted manual focus lock!).
    val calRefD = when {
        kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
        st.manualFocus && st.focusDiopters > 0.1f -> st.focusDiopters
        else -> Float.NaN
    }
    if (calRefD.isFinite()) {
        processor.refFocusDiopters = calRefD
    }
    if (fm != AppSettings.FocusMode.LIVE_LASER_AF) {
        processor.resetLiveLaserAf()
        camera.clearLiveLaserFocus()
    }
    if (isBindingReady) {
        b.overlay.showLaserAfCrosshair = !shouldSuppressLaser() &&
            !(isLiveMeshReady && liveMesh.active) &&
            fm == AppSettings.FocusMode.LIVE_LASER_AF
    }
    if (fm != AppSettings.FocusMode.FOCUS_SWEEP) camera.clearSweepFocus()
    if (fm != AppSettings.FocusMode.BOX_AF) {
        processor.resetBoxFocusSmoothing()
        camera.clearTrackingFocus()
    }
}

/** Reads `files/laser_plane.json` `(baselineMm, rmsMm)` cached by mtime for zero-I/O UI display. */
internal fun MainActivity.readBoardPlaneSummaryCached(): Pair<Double, Double>? {
    val f = File(filesDir, "laser_plane.json")
    if (!f.isFile) {
        cachedBoardPlaneMtime = -1L
        cachedBoardPlaneSummary = null
        return null
    }
    val mt = f.lastModified()
    if (mt == cachedBoardPlaneMtime) return cachedBoardPlaneSummary
    cachedBoardPlaneMtime = mt
    cachedBoardPlaneSummary = runCatching {
        val j = JSONObject(f.readText())
        val d = kotlin.math.abs(j.optDouble("d", Double.NaN))
        val rms = j.optDouble("rms_mm", j.optDouble("rms", Double.NaN))
        if (!d.isFinite() || d < 10.0) null else (d to rms)
    }.getOrNull()
    return cachedBoardPlaneSummary
}

/** Distance the lens was focused at, mm: the saved calibration focus first, then the lock. */
internal fun MainActivity.focusTargetMm(): Double? {
    val mapToMm: (Double) -> Double = { d ->
        if (isProcessorReady) processor.focusIntrinsicsModel.trueDistanceMForCommandD(d) * 1000.0
        else 1000.0 / d
    }
    val fromCalib = kFocusDiopters
    if (fromCalib.isFinite() && fromCalib > 0.01) return mapToMm(fromCalib)
    val st = settings ?: return null
    if (st.manualFocus && st.focusDiopters > 0.01f) return mapToMm(st.focusDiopters.toDouble())
    return null
}
