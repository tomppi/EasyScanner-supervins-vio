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
import com.rawmechatronics.easyscanner.MainActivity.PreScanStripStyle
import com.rawmechatronics.easyscanner.MainActivity.Quintuple

internal fun MainActivity.trackRoiPrefs() = getSharedPreferences("easyscanner_track_roi", MODE_PRIVATE)

internal fun MainActivity.currentTrackRoiRefDepthM(): Double {
    val liveD = runCatching { camera.focusDiopters?.toDouble() }.getOrNull()
    if (liveD != null && liveD.isFinite() && liveD > 0.5) {
        return (1.0 / liveD).coerceIn(0.12, 1.5)
    }
    val st = settings
    if (st != null && st.manualFocus && st.focusDiopters > 0.5f) {
        return (1.0 / st.focusDiopters.toDouble()).coerceIn(0.12, 1.5)
    }
    return 0.35
}

internal fun MainActivity.initTrackRoiUi() {
    val p = trackRoiPrefs()
    val savedMode = p.getString("mode", null)
    trackRoiEnabled = when (savedMode) {
        "OFF" -> false
        "3D", "BOX", "AUTO" -> true
        else -> p.getBoolean("enabled", true)
    }
    trackRoiCx = p.getFloat("cx", 0.5f).coerceIn(0.05f, 0.95f)
    trackRoiCy = p.getFloat("cy", 0.5f).coerceIn(0.05f, 0.95f)
    trackRoiSizeFrac = p.getFloat("size", 0.55f).coerceIn(0.18f, 0.92f)
    vioPointsOverlayEnabled = p.getBoolean("vio_points_overlay", false)
    b.overlay.onTrackRoiLiveChanged = null
    b.overlay.onTrackRoiCommit = null
    b.trackRoiButton.setOnClickListener { toggleTrackRoiEnabled() }
    b.trackRoiButton.setOnLongClickListener {
        showTrackRoiQuotaDialog()
        true
    }
    b.vioPointsButton.setOnClickListener { toggleVioPointsOverlay() }
    b.vioPointsButton.setOnLongClickListener {
        clearVioMemoryForPreScan()
        true
    }
    b.preScanVioButton.setOnClickListener { onPreScanVioButtonClick() }
    b.preScanVioButton.setOnLongClickListener {
        showPreScanVioDialog()
        true
    }
    initUsbLaserSwitchUi()
    syncTrackRoiUi()
    syncVioPointsAndPreScanUi()
}

internal fun MainActivity.initUsbLaserSwitchUi() {
    b.usbLaserButton.setOnClickListener {
        onLaserSwitchTapped()
    }
    b.usbLaserButton.setOnLongClickListener {
        val cur = settings?.usbLaserAutoPauseSearch
            ?: prefs().getBoolean("usb_laser_auto_pause_search", true)
        val next = !cur
        prefs().edit().putBoolean("usb_laser_auto_pause_search", next).apply()
        applySettingsLive()
        showToast(
            if (next) "Auto-stop laser search when USB switch OFF: ON"
            else "Auto-stop laser search when USB switch OFF: OFF",
            Toast.LENGTH_SHORT,
        )
        true
    }
    val sw = UsbLaserSwitch(applicationContext) { st, detail ->
        runOnUiThread {
            if (!isFinishing && !isDestroyed && isBindingReady) {
                if (st == UsbLaserSwitch.State.ON && !laserEnabled()) {
                    prefs().edit().putBoolean("laser_enabled", true).apply()
                    applySettingsLive()
                    updateLiveMeshButtons()
                    renderButtons()
                }
                updateUsbLaserButton(st, detail)
                if (isProcessorReady && isCameraReady && settings != null && cameraStarted) {
                    syncSplatCameraMode()
                } else if (isProcessorReady) {
                    processor.laserSuppressed = shouldSuppressLaser()
                }
                syncVioKeyframeSpacing()
            }
        }
    }
    usbLaserSwitch = sw
    updateUsbLaserButton(sw.currentState, "")
    sw.register()
}

/**
 * Toggles physical USB Arduino laser power when attached, or toggles software `laser_enabled`
 * ON/OFF directly when running without a USB switch so GPU/CPU laser search can always be shut off.
 */
internal fun MainActivity.onLaserSwitchTapped() {
    val sw = usbLaserSwitch
    if (sw != null && (sw.currentState != UsbLaserSwitch.State.DISCONNECTED || sw.hasSupportedUsbDevice())) {
        sw.toggle()
        return
    }
    val next = !laserEnabled()
    prefs().edit().putBoolean("laser_enabled", next).apply()
    applySettingsLive()
    updateLiveMeshButtons()
    renderButtons()
    syncLaserSwitchUi()
    val msg = if (next) "Laser detection: ON" else "Laser detection: OFF"
    status(msg)
    showToast(msg, Toast.LENGTH_SHORT)
}

internal fun MainActivity.syncLaserSwitchUi() {
    if (!isBindingReady) return
    updateUsbLaserButton(usbLaserSwitch?.currentState ?: UsbLaserSwitch.State.DISCONNECTED, "")
}

internal fun MainActivity.updateUsbLaserButton(st: UsbLaserSwitch.State, detail: String) {
    val btn = b.usbLaserButton
    val softOn = laserEnabled()
    val uiKey = "${st.ordinal}|$softOn"
    if (uiKey == lastUsbLaserUiKey) {
        if (detail.isNotEmpty() && st == UsbLaserSwitch.State.NEEDS_PERMISSION && detail.contains("denied", ignoreCase = true)) {
            showToast(detail, Toast.LENGTH_SHORT)
        }
        syncVioKeyframeSpacing()
        return
    }
    lastUsbLaserUiKey = uiKey
    btn.visibility = View.VISIBLE
    b.cleanUsbLaserPill.visibility = View.VISIBLE
    val dp = resources.displayMetrics.density
    val bg = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = 6f * dp
        when (st) {
            UsbLaserSwitch.State.ON -> {
                setColor(0xCC7F1D1D.toInt())
                setStroke((1.5f * dp).toInt().coerceAtLeast(1), 0xFFFF5252.toInt())
            }
            UsbLaserSwitch.State.OFF -> {
                setColor(0xCC1E293B.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
            }
            UsbLaserSwitch.State.CONNECTING -> {
                setColor(0xCC0E4F5C.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
            }
            UsbLaserSwitch.State.NEEDS_PERMISSION -> {
                setColor(0xCC78350F.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFFFACC15.toInt())
            }
            UsbLaserSwitch.State.DISCONNECTED -> {
                if (softOn) {
                    setColor(0xCC064E3B.toInt())
                    setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                } else {
                    setColor(0xCC1E293B.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
                }
            }
        }
    }
    btn.background = bg
    btn.text = when (st) {
        UsbLaserSwitch.State.ON -> "LASER: ON"
        UsbLaserSwitch.State.OFF -> "LASER: OFF"
        UsbLaserSwitch.State.CONNECTING -> "LASER: …"
        UsbLaserSwitch.State.NEEDS_PERMISSION -> "LASER: USB"
        UsbLaserSwitch.State.DISCONNECTED -> if (softOn) "LASER: ON" else "LASER: OFF"
    }
    b.cleanUsbLaserPill.text = when (st) {
        UsbLaserSwitch.State.ON -> "⚡ Laser ON"
        UsbLaserSwitch.State.OFF -> "⚡ Laser OFF"
        UsbLaserSwitch.State.CONNECTING -> "⚡ Laser…"
        UsbLaserSwitch.State.NEEDS_PERMISSION -> "⚡ USB"
        UsbLaserSwitch.State.DISCONNECTED -> if (softOn) "Laser ON" else "Laser OFF"
    }
    b.cleanUsbLaserPill.background = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = 999f * dp
        when (st) {
            UsbLaserSwitch.State.ON -> {
                setColor(0xCC064E3B.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
            }
            UsbLaserSwitch.State.OFF -> {
                setColor(0xA6111622.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0x2EFFFFFF)
            }
            UsbLaserSwitch.State.CONNECTING -> {
                setColor(0xCC0C4A6E.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
            }
            UsbLaserSwitch.State.NEEDS_PERMISSION -> {
                setColor(0xCC78350F.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFFFACC15.toInt())
            }
            UsbLaserSwitch.State.DISCONNECTED -> {
                if (softOn) {
                    setColor(0xCC064E3B.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                } else {
                    setColor(0xA6111622.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0x2EFFFFFF)
                }
            }
        }
    }
    b.cleanUsbLaserPill.setTextColor(
        when (st) {
            UsbLaserSwitch.State.ON -> 0xFFA7F3D0.toInt()
            UsbLaserSwitch.State.OFF -> 0xFF94A3B8.toInt()
            UsbLaserSwitch.State.CONNECTING -> 0xFFE0F2FE.toInt()
            UsbLaserSwitch.State.NEEDS_PERMISSION -> 0xFFFEF08A.toInt()
            UsbLaserSwitch.State.DISCONNECTED -> if (softOn) 0xFFA7F3D0.toInt() else 0xFF94A3B8.toInt()
        },
    )
    btn.setTextColor(
        when (st) {
            UsbLaserSwitch.State.ON -> 0xFFFEE2E2.toInt()
            UsbLaserSwitch.State.OFF -> 0xFFCBD5E1.toInt()
            UsbLaserSwitch.State.CONNECTING -> 0xFFE0F2FE.toInt()
            UsbLaserSwitch.State.NEEDS_PERMISSION -> 0xFFFEF08A.toInt()
            UsbLaserSwitch.State.DISCONNECTED -> if (softOn) 0xFFA7F3D0.toInt() else 0xFFCBD5E1.toInt()
        },
    )
    if (detail.isNotEmpty() && st == UsbLaserSwitch.State.NEEDS_PERMISSION && detail.contains("denied", ignoreCase = true)) {
        showToast(detail, Toast.LENGTH_SHORT)
    }
    syncVioKeyframeSpacing()
}

internal fun MainActivity.currentTrackRoiQuotaPct(): Int =
    (settings?.trackRoiQuotaPct ?: AppSettings.DEFAULT_TRACK_ROI_QUOTA_PCT).coerceIn(30, 95)

internal fun MainActivity.currentTrackRoiQuotaFrac(): Float = currentTrackRoiQuotaPct() / 100f

internal fun MainActivity.syncTrackRoiQuotaToPipeline() {
    val pct = currentTrackRoiQuotaPct()
    val qFrac = pct / 100f
    val procReady = isProcessorReady
    if (procReady) {
        processor.object3DGateEnabled = trackRoiEnabled
        processor.object3DGateQuotaFrac = qFrac
    }
    if (isBindingReady) {
        b.overlay.trackRoiQuotaPct = pct
        b.overlay.postInvalidateOnAnimation()
    }
    if (procReady) {
        vio?.setObjectScanBox(
            processor.targetTracker.anchor,
            quotaFrac = qFrac,
            gateEnabled = trackRoiEnabled,
        )
    }
    updateScanBoxBar()
}

internal fun MainActivity.applyTrackRoiQuotaPct(pct: Int, notify: Boolean = true) {
    val clamped = pct.coerceIn(30, 95)
    AppSettings.saveTrackRoiQuotaPct(this, clamped)
    settings = AppSettings.load(this)
    syncTrackRoiQuotaToPipeline()
    if (notify) {
        notifyAutoBox("3D Scan Box point share: $clamped% (long-press for slider)")
    }
}

internal fun MainActivity.cycleTrackRoiQuotaPct() {
    val cur = currentTrackRoiQuotaPct()
    val presets = intArrayOf(50, 60, 70, 80, 90, 95)
    val next = presets.firstOrNull { it > cur } ?: presets[0]
    applyTrackRoiQuotaPct(next, notify = true)
}

internal fun MainActivity.showTrackRoiQuotaDialog() {
    val d = resources.displayMetrics.density
    var chosen = currentTrackRoiQuotaPct()
    val root = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.VERTICAL
        setPadding((20 * d).toInt(), (14 * d).toInt(), (20 * d).toInt(), (8 * d).toInt())
    }
    val titleTxt = TextView(this).apply {
        text = "Reserve $chosen% of VIO points inside 3D Scan Box"
        textSize = 14f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setPadding(0, 0, 0, (10 * d).toInt())
    }
    val seek = android.widget.SeekBar(this).apply {
        max = 13 // 30%..95% in 5% steps
        progress = ((chosen - 30) / 5).coerceIn(0, 13)
        setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) {
                chosen = (30 + p * 5).coerceIn(30, 95)
                titleTxt.text = "Reserve $chosen% of VIO points inside 3D Scan Box"
                if (fromUser) applyTrackRoiQuotaPct(chosen, notify = false)
            }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
    }
    val row = android.widget.LinearLayout(this).apply {
        orientation = android.widget.LinearLayout.HORIZONTAL
        setPadding(0, (10 * d).toInt(), 0, 0)
    }
    for (p in intArrayOf(50, 70, 80, 90, 95)) {
        val btn = android.widget.Button(this).apply {
            text = "$p%"
            textSize = 12f
            layoutParams = android.widget.LinearLayout.LayoutParams(
                0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f,
            )
            setOnClickListener {
                chosen = p
                seek.progress = ((p - 30) / 5).coerceIn(0, 13)
                applyTrackRoiQuotaPct(p, notify = false)
            }
        }
        row.addView(btn)
    }
    root.addView(titleTxt)
    root.addView(seek)
    root.addView(row)
    androidx.appcompat.app.AlertDialog.Builder(this)
        .setTitle("3D Scan Box Point Share")
        .setView(root)
        .setPositiveButton("Done") { _, _ -> applyTrackRoiQuotaPct(chosen, notify = true) }
        .show()
}

internal fun MainActivity.updateTrackRoiButtonStyle() {
    if (!isBindingReady) return
    val on = trackRoiEnabled
    val hasBox = isProcessorReady && processor.targetTracker.isLocked
    val activeNow = on && hasBox
    val state = when {
        activeNow -> 2
        on -> 1
        else -> 0
    }
    if (state == lastTrackRoiBtnState) return
    lastTrackRoiBtnState = state
    val dp = resources.displayMetrics.density
    val bg = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = 6f * dp
        when {
            activeNow -> {
                setColor(0xCC064E3B.toInt())
                setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
            }
            on -> {
                setColor(0xCC0C4A6E.toInt())
                setStroke((1.1f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
            }
            else -> {
                setColor(0xCC1E293B.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
            }
        }
    }
    b.trackRoiButton.background = bg
    b.trackRoiButton.text = when {
        activeNow -> "3D GATE"
        on -> "3D GATE…"
        else -> "GATE: OFF"
    }
    b.trackRoiButton.setTextColor(
        when {
            activeNow -> 0xFFD1FAE5.toInt()
            on -> 0xFFE0F2FE.toInt()
            else -> 0xFFCBD5E1.toInt()
        },
    )
}

internal fun MainActivity.syncTrackRoiUi() {
    val qPct = currentTrackRoiQuotaPct()
    val qFrac = qPct / 100f
    val procReady = isProcessorReady
    if (procReady) {
        processor.object3DGateEnabled = trackRoiEnabled
        processor.object3DGateQuotaFrac = qFrac
    }
    updateTrackRoiButtonStyle()
    if (isBindingReady) {
        b.overlay.trackRoiQuotaPct = qPct
        // Always suppress the legacy 2D viewfinder square; the 3D Scan Box is the point gate.
        b.overlay.setTrackRoiConfig(
            enabled = false,
            cx = trackRoiCx,
            cy = trackRoiCy,
            sizeFrac = trackRoiSizeFrac,
        )
    }
    vio?.setUserTrackRoiWideNorm(0f, 0f, 0f, 0f, null, active = false)
    VioRunner.clearNativeUserTrackRoi()
    if (procReady) {
        vio?.setObjectScanBox(
            processor.targetTracker.anchor,
            quotaFrac = qFrac,
            gateEnabled = trackRoiEnabled,
        )
    }
    updateScanBoxBar()
}

internal fun MainActivity.toggleTrackRoiEnabled() {
    trackRoiEnabled = !trackRoiEnabled
    trackRoiPrefs().edit()
        .putString("mode", if (trackRoiEnabled) "3D" else "OFF")
        .putBoolean("enabled", trackRoiEnabled)
        .apply()
    syncTrackRoiUi()
    val qPct = currentTrackRoiQuotaPct()
    val hasBox = isProcessorReady && processor.targetTracker.isLocked
    val msg = when {
        trackRoiEnabled && hasBox ->
            "3D Box Point Gate ON — ≥$qPct% VIO points gated in 3D (long-press to adjust share)"
        trackRoiEnabled ->
            "3D Box Point Gate armed (≥$qPct%) — place a 3D Scan Box to activate"
        else ->
            "3D Box Point Gate OFF — full-frame VIO tracking"
    }
    Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}

internal fun MainActivity.syncVioPointsAndPreScanUi() {
    val recNow = processor.recordingActive
    val preScanEffective = preScanVioActive && !recNow && photoDir == null && splatSession == null
    processor.showVioMemoryPoints = vioPointsOverlayEnabled
    b.overlay.showVioMemoryPoints = vioPointsOverlayEnabled
    processor.preScanVioActive = preScanEffective

    val dp = resources.displayMetrics.density
    if (lastVioPtsUiEnabled != vioPointsOverlayEnabled) {
        lastVioPtsUiEnabled = vioPointsOverlayEnabled
        val ptsBg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            if (vioPointsOverlayEnabled) {
                setColor(0xCC0E4F5C.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF00E5FF.toInt())
            } else {
                setColor(0xCC1E293B.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
            }
        }
        b.vioPointsButton.background = ptsBg
        b.vioPointsButton.text = if (vioPointsOverlayEnabled) "PTS: ON" else "PTS: OFF"
        b.vioPointsButton.setTextColor(if (vioPointsOverlayEnabled) 0xFFE0F7FA.toInt() else 0xFFCBD5E1.toInt())
    }

    val liveMeshOn = isLiveMeshReady && liveMesh.active
    val canPreScan = !expert &&
        photoDir == null &&
        splatSession == null &&
        !liveMeshOn &&
        !fullRigCalibActive &&
        !focusCurveActive &&
        !readiness.isCalibStep(wizard.step) &&
        wizard.step != Step.DONE &&
        tagTracker.mode != TagTracker.Mode.TAGS_ONLY
    val pro = proHud
    b.preScanVioButton.visibility = if (canPreScan && pro) View.VISIBLE else View.GONE
    b.fusionPreScanStrip.visibility = View.GONE
    val onCleanScanIdle = canPreScan && !pro &&
        (wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY)
    val onCleanSplatIdle = !pro && !expert && wizard.step == Step.SPLAT &&
        splatSession == null && !liveMeshOn
    val onCleanCalibIdle = !pro && !expert && readiness.isCalibStep(wizard.step) &&
        !fullRigCalibActive && !focusCurveActive && !calibActive && !planeActive && !planeRefitMarksRequested && !liveMeshOn
    if (!pro) {
        b.cleanContextRow.visibility = if (onCleanScanIdle || onCleanSplatIdle || onCleanCalibIdle) View.VISIBLE else View.GONE
        b.cleanSplatInfoPill.visibility = if (onCleanSplatIdle) View.VISIBLE else View.GONE
        b.cleanCalibWorkflowToggle.visibility = if (onCleanCalibIdle) View.VISIBLE else View.GONE
        if (!onCleanScanIdle) {
            b.cleanSubModeToggle.visibility = View.GONE
            b.cleanMappingStatusPill.visibility = View.GONE
        }
    }
    if (!canPreScan) return

    val v = vio
    val prePhotos = preScanPhotoSession?.savedCount ?: 0
    val photoBadge = if (prePhotos > 0) " · ${prePhotos}p" else ""
    if (pro) {
        val (styleKey, label, fillCol, strokeCol, txtCol) = when {
            preScanBaLocking -> Quintuple("locking", "LOCKING…", 0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt())
            vioStarting -> Quintuple("starting", "VIO…", 0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt())
            v != null && !v.released && v.tracking && !v.initialized ->
                Quintuple("init", "VIO INIT", 0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt())
            v != null && !v.released && v.tracking && v.initialized && v.localMapBaLocked ->
                Quintuple("locked", "LOCKED ${v.baLockedKfCount}KF$photoBadge", 0xCC064E3B.toInt(), 0xFF34D399.toInt(), 0xFFD1FAE5.toInt())
            v != null && !v.released && v.tracking && v.initialized && v.loopAnchorCount >= 6 ->
                Quintuple("ready_lock", "LOCK ${v.loopAnchorCount}KF$photoBadge", 0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt())
            v != null && !v.released && v.tracking && v.initialized ->
                Quintuple("orbit", "ORBIT ${v.loopAnchorCount}/6$photoBadge", 0xCC0E4F5C.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt())
            else ->
                Quintuple("idle", "PRE-VIO", 0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFCBD5E1.toInt())
        }
        if (lastPreScanUiStyleKey != styleKey) {
            lastPreScanUiStyleKey = styleKey
            b.preScanVioButton.background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = 6f * dp
                setColor(fillCol)
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), strokeCol)
            }
            b.preScanVioButton.setTextColor(txtCol)
        }
        b.preScanVioButton.setIfChanged(label)
    } else if (onCleanScanIdle) {
        val mappingActive = vioStarting || preScanBaLocking ||
            (v != null && !v.released && v.tracking)
        if (!mappingActive) {
            b.cleanSubModeToggle.visibility = View.VISIBLE
            b.cleanMappingStatusPill.visibility = View.GONE
            if (lastPreScanStripStyleKey != "seg_idle") {
                lastPreScanStripStyleKey = "seg_idle"
                b.cleanSubLaserOnly.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(0xFFF8FAFC.toInt())
                }
                b.cleanSubLaserOnly.setTextColor(0xFF0B0D12.toInt())
                b.cleanSubMapPhotos.background = null
                b.cleanSubMapPhotos.setTextColor(0xFF94A3B8.toInt())
            }
        } else {
            b.cleanSubModeToggle.visibility = View.GONE
            b.cleanMappingStatusPill.visibility = View.VISIBLE
            val hdPart = if (prePhotos > 0) " · $prePhotos HD" else ""
            val style = when {
                preScanBaLocking -> PreScanStripStyle(
                    "balock_busy", "Locking 3D map (BA)…", "Wait…",
                    0xCC452A0A.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt(),
                    0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt(),
                )
                vioStarting -> PreScanStripStyle(
                    "starting", "Starting VIO…", "Wait…",
                    0xCC452A0A.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt(),
                    0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt(),
                )
                v != null && !v.released && v.tracking && !v.initialized -> PreScanStripStyle(
                    "init",
                    if (preScanVioActive && preScanPhotoSession?.paused == false) "Pre-Scan (laser OFF): move gently" else "VIO init: move gently",
                    "Manage",
                    0xCC452A0A.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt(),
                    0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFE2E8F0.toInt(),
                )
                v != null && !v.released && v.tracking && v.initialized && v.localMapBaLocked -> PreScanStripStyle(
                    "ba_locked", "✓ 3D Map BA-Locked · ${v.baLockedKfCount} KFs$hdPart", "Manage",
                    0xCC064E3B.toInt(), 0xFF34D399.toInt(), 0xFFD1FAE5.toInt(),
                    0xCC1E293B.toInt(), 0xFF34D399.toInt(), 0xFFD1FAE5.toInt(),
                )
                v != null && !v.released && v.tracking && v.initialized && v.loopAnchorCount >= 6 -> PreScanStripStyle(
                    "ready_lock", "Mapping · ${v.loopAnchorCount} KFs$hdPart", "Lock Map",
                    0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt(),
                    0xFFF59E0B.toInt(), 0xFFFBBF24.toInt(), 0xFF0B0D12.toInt(),
                )
                else -> PreScanStripStyle(
                    "orbit", "Mapping · ${v?.loopAnchorCount ?: 0}/6 KFs$hdPart", "Manage",
                    0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt(),
                    0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFE2E8F0.toInt(),
                )
            }
            if (lastPreScanStripStyleKey != style.key) {
                lastPreScanStripStyleKey = style.key
                b.cleanMappingStatusPill.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(style.statusFill)
                    setStroke((1.1f * dp).toInt().coerceAtLeast(1), style.statusStroke)
                }
                b.cleanMappingStatusText.setTextColor(style.statusTextCol)
                b.cleanMappingActionChip.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(style.actionFill)
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), style.actionStroke)
                }
                b.cleanMappingActionChip.setTextColor(style.actionTextCol)
            }
            b.cleanMappingStatusText.setIfChanged(style.statusText)
            b.cleanMappingActionChip.setIfChanged(style.actionText)
        }
    }
}

internal fun MainActivity.toggleVioPointsOverlay() {
    vioPointsOverlayEnabled = !vioPointsOverlayEnabled
    trackRoiPrefs().edit().putBoolean("vio_points_overlay", vioPointsOverlayEnabled).apply()
    syncVioPointsAndPreScanUi()
    val msg = if (vioPointsOverlayEnabled) {
        "3D VIO points ON — green=live, cyan=memory, gold=re-lock (long-press to clear memory)"
    } else {
        "3D VIO points OFF"
    }
    Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}

internal fun MainActivity.clearPreScanPhotos(deleteFiles: Boolean) {
    val old = preScanPhotoSession
    preScanPhotoSession = null
    if (old != null) {
        old.paused = true
        old.onStillFailed()
        if (deleteFiles) {
            discardedSessionDirs.add(old.sessionDir.absolutePath)
            Thread({
                synchronized(stillWriteLock) {
                    runCatching { old.sessionDir.deleteRecursively() }
                }
                discardedSessionDirs.remove(old.sessionDir.absolutePath)
            }, "es-prescan-del").start()
        }
    }
    if (splatSession == null && fusionStillSession == null) {
        clearActiveSplatCapturePipeline()
        if (isBindingReady) b.overlay.splatDomeGuide = null
    }
}

/**
 * Ensures clean `1920x1440` Lucky-Frame RGB photo capture is running during Pre-Scan VIO
 * (whether entered via the `PRE-VIO` button, locking the 3D Scan Box, or resuming via dialog).
 * Turns the USB laser OFF automatically so every pre-scan photo is glare-free.
 */
internal fun MainActivity.ensurePreScanPhotoCaptureActive(resetDomeToAnchor: Boolean = false) {
    if (expert || photoDir != null || splatSession != null) return
    if (wizard.step != Step.FUSION) return
    if (isTagTrackerReady && tagTracker.mode == TagTracker.Mode.TAGS_ONLY) return
    usbLaserSwitch?.ensureOff()
    val existing = preScanPhotoSession
    if (existing == null) {
        startPreScanPhotoCapture()
    } else {
        if (resetDomeToAnchor) {
            processor.targetTracker.anchor?.let { a -> existing.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
        }
        if (existing.paused && vio?.localMapBaLocked != true) {
            existing.paused = false
            preScanPhotoStartMs = android.os.SystemClock.elapsedRealtime()
        }
        if (processor.splatLiveImageHook == null) {
            attachPreScanPhotoHook(existing)
        }
    }
}

/**
 * Starts zero-lag `1920x1440` Lucky-Frame RGB photo capture directly off the live Wide stream
 * during Pre-Scan VIO (laser OFF, zero Camera2 session reopen, zero VIO interruption).
 */
internal fun MainActivity.startPreScanPhotoCapture() {
    clearPreScanPhotos(deleteFiles = true)
    if (photoDir != null || splatSession != null) return
    val stageDir = File(cacheDir, "prescan-photos-${System.currentTimeMillis()}").apply { mkdirs() }
    val ps = SplatCaptureSession(stageDir, maxPhotos = splatMaxPhotosPref())
    processor.targetTracker.anchor?.let { a -> ps.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
    preScanPhotoStartMs = android.os.SystemClock.elapsedRealtime()
    preScanPhotoSession = ps
    attachPreScanPhotoHook(ps)
}

internal fun MainActivity.attachPreScanPhotoHook(session: SplatCaptureSession) {
    splatLuckyBurst.cancel()
    processor.splatAutoCaptureHook = null
    val spacingDeg = splatSpacingDegPref()
    processor.splatLiveImageHook = { img, pose, pose16, omegaCam, skewNs, focusD ->
        val nowMs = android.os.SystemClock.elapsedRealtime()
        val laserOffReady = (nowMs - preScanPhotoStartMs) >= 350L &&
            usbLaserSwitch?.currentState != UsbLaserSwitch.State.ON
        val active = if (preScanPhotoSession === session &&
            preScanVioActive &&
            !session.paused &&
            laserOffReady &&
            photoDir == null &&
            vio?.initialized == true &&
            pose != null
        ) session else null
        if (active != null) {
            val expNs = camera.wideExposureNs
            val isoNow = camera.wideIso
            val targetDistM = estimateSplatTargetDepthM(active, pose, focusD)
            val smearPx = SplatLuckyFrameSelector.computePixelSmearPx(
                speedMS = processor.lastVioSpeedMS,
                omegaDegS = processor.lastVioOmegaDegS,
                exposureNs = expNs,
                focalPx = wideFocalPxForWidth(img.width),
                sceneDepthM = targetDistM,
            )
            val settled = camera.focusSettled
            active.dome.updateFromPose(pose, recordShot = false, focusDiopters = focusD)
            val telem = buildString {
                append("${active.savedCount} HD")
                if (smearPx.isFinite()) append(String.format(Locale.US, " · %.1fpx", smearPx))
                if (active.rejectedBlurryCount > 0) append(" · -${active.rejectedBlurryCount}blur")
            }
            active.dome.setTelemetry(telem)
            // Splat orbit dome is only shown in Splat mode — keep Fusion Pre-Scan viewfinder clean.
            if (splatSession == null && b.overlay.splatDomeGuide != null) {
                b.overlay.splatDomeGuide = null
            }

            if (!splatLuckyBurst.armed) {
                val shouldFire = active.shouldAutoCapture(
                    nowMs = nowMs,
                    pose = pose,
                    minRotDeg = spacingDeg,
                    speedMS = processor.lastVioSpeedMS,
                    omegaDegS = processor.lastVioOmegaDegS,
                    focusSettled = settled,
                    pixelSmearPx = smearPx,
                    targetDistM = targetDistM,
                    dedupAllPoses = true,
                )
                if (shouldFire) {
                    splatLuckyBurst.arm(nowMs, manual = false)
                }
            }
            if (splatLuckyBurst.armed) {
                val wasArmed = true
                val winner = splatLuckyBurst.offerImage(
                    nowMs = nowMs,
                    img = img,
                    pose16 = pose16,
                    omegaCam = omegaCam,
                    focusDiopters = focusD,
                    exposureNs = expNs,
                    iso = isoNow,
                    rollingShutterSkewNs = skewNs,
                    aeLocked = false,
                    pixelSmearPx = smearPx,
                    focusSettled = settled,
                )
                if (winner != null) {
                    encodeAndRecordLuckyFrame(active, winner)
                } else if (wasArmed && !splatLuckyBurst.armed) {
                    active.onStillFailed()
                }
            }
        }
    }
}

internal fun MainActivity.clearVioMemoryForPreScan() {
    preScanBaLockAttemptedForPass = false
    vio?.resetLoopMap()
    processor.vioMemoryOverlay.clear()
    clearPreScanPhotos(deleteFiles = true)
    if (preScanVioActive && (wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY)) {
        startPreScanPhotoCapture()
    }
    syncVioPointsAndPreScanUi()
    Toast.makeText(this, "VIO keyframes & pre-scan photos cleared — ready for fresh orbit", Toast.LENGTH_SHORT).show()
}

/**
 * Runs on-phone 6-DoF Global BA over the live pre-scan keyframes off the UI thread and pins
 * every solved keyframe (`is_fixed_anchor = true`) with refined BA 3D anchor points.
 * Strict zero-fallback: on failure/rejection, nothing is locked and the exact native reason is reported.
 */
internal fun MainActivity.runPreScanBaLockAsync(
    onDone: ((VioRunner.PreScanBaLockResult?) -> Unit)? = null,
) {
    if (preScanBaLocking) return
    val cur = vio
    if (cur == null || cur.released || !cur.tracking || !cur.initialized) {
        Toast.makeText(this, "VIO is not initialized yet", Toast.LENGTH_SHORT).show()
        onDone?.invoke(null)
        return
    }
    val kfsBefore = cur.loopAnchorCount
    if (kfsBefore < 6) {
        Toast.makeText(this, "Orbit a bit more first ($kfsBefore/6 keyframes)", Toast.LENGTH_SHORT).show()
        onDone?.invoke(null)
        return
    }
    val pcUrl = settings?.pcWorkerUrl?.trim().orEmpty()
    val tryPcPreScan = pcUrl.isNotBlank()
    preScanBaLocking = true
    ScanFlightLog.act(
        "PRESCAN_BA",
        "Starting Pre-Scan 6-DoF BA Lock ($kfsBefore KFs${if (tryPcPreScan) ", PC CUDA preferred" else ""})",
    )
    banner(
        if (tryPcPreScan) {
            "LOCKING 3D MAP (PC CUDA BA)\nOptimizing $kfsBefore pre-scan keyframes on PC GPU…"
        } else {
            "LOCKING 3D MAP (6-DoF BA)\nOptimizing $kfsBefore pre-scan keyframes…"
        },
    )
    status(
        if (tryPcPreScan) "Locking 3D map with PC CUDA BA ($kfsBefore KFs)…"
        else "Locking 3D map with 6-DoF BA ($kfsBefore KFs)…",
    )
    syncVioPointsAndPreScanUi()
    renderWizard()

    Thread({
        var solvedOnPc = false
        var pcElapsed = 0.0
        var res: VioRunner.PreScanBaLockResult? = null
        if (tryPcPreScan) {
            val snapDir = File(cacheDir, "prescan_ba_tmp")
            val snapFile = File(snapDir, "ba_snapshot.bin")
            try {
                val exported = cur.exportPreScanSnapshotForPc(snapFile)
                if (exported != null) {
                    val pcResp = PcOffloadClient.solvePreScanBaOnPc(snapFile, pcUrl)
                    val applied = cur.applyExternalPreScanBaLock(
                        lockBlob = pcResp.lockBlob,
                        export = exported,
                        pcSummary = pcResp.summary,
                        jsonReport = pcResp.jsonReport,
                    )
                    if (applied.accepted) {
                        res = applied
                        solvedOnPc = true
                        pcElapsed = pcResp.elapsedSec
                    } else if (applied.summary?.contains("restarted") == true ||
                        applied.summary?.contains("cleared") == true
                    ) {
                        // VIO rebooted or user cleared map during PC solve — do not lock stale state.
                        res = applied
                    } else {
                        ScanFlightLog.warn(
                            "PRESCAN_BA",
                            "PC Pre-Scan BA apply skipped (${applied.summary}); falling back to on-phone BA",
                        )
                    }
                }
            } catch (t: Throwable) {
                ScanFlightLog.warn(
                    "PRESCAN_BA",
                    "PC Pre-Scan BA unavailable (${t.message ?: t.javaClass.simpleName}); falling back to on-phone BA",
                )
            } finally {
                runCatching { snapFile.delete() }
            }
        }
        if (res == null) {
            if (tryPcPreScan) {
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && preScanBaLocking) {
                        banner("LOCKING 3D MAP (ON-PHONE BA)\nOptimizing $kfsBefore pre-scan keyframes…")
                        status("PC unavailable — locking 3D map on phone ($kfsBefore KFs)…")
                    }
                }
            }
            res = cur.lockPreScanMapWithGlobalBa()
        }
        val finalRes = res
        runOnUiThread {
            preScanBaLocking = false
            if (isFinishing || isDestroyed) return@runOnUiThread
            banner(null)
            if (finalRes.accepted) {
                preScanPhotoSession?.paused = true
                val msg = if (solvedOnPc) {
                    String.format(
                        java.util.Locale.US,
                        "✓ 3D Map PC-CUDA Locked (%d KFs · %d pts · %.1fs)",
                        finalRes.lockedKfs, finalRes.lockedPoints, pcElapsed,
                    )
                } else {
                    "✓ 3D Map BA-Locked (${finalRes.lockedKfs} KFs · ${finalRes.lockedPoints} pts)"
                }
                status("$msg — tap Start Scan to sweep with laser")
                Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
            } else {
                val reason = finalRes.summary?.takeIf { it.isNotBlank() } ?: "rejected"
                val msg = "Pre-Scan BA Lock failed: $reason"
                status(msg)
                Toast.makeText(this, "$msg — orbit more smoothly or Clear & retry", Toast.LENGTH_LONG).show()
            }
            syncVioPointsAndPreScanUi()
            renderWizard()
            onDone?.invoke(finalRes)
        }
    }, "prescan-ba-lock").start()
}

internal fun MainActivity.onPreScanVioButtonClick() {
    if (vioStarting || preScanBaLocking) return
    val cur = vio
    if (cur != null && !cur.released && cur.tracking) {
        if (cur.initialized && !cur.localMapBaLocked && cur.loopAnchorCount >= 6) {
            preScanVioActive = true
            if (!vioPointsOverlayEnabled) {
                vioPointsOverlayEnabled = true
                trackRoiPrefs().edit().putBoolean("vio_points_overlay", true).apply()
            }
            syncSplatCameraMode()
            runPreScanBaLockAsync(onDone = null)
            return
        }
        if (!preScanVioActive) {
            preScanVioActive = true
            if (!vioPointsOverlayEnabled) {
                vioPointsOverlayEnabled = true
                trackRoiPrefs().edit().putBoolean("vio_points_overlay", true).apply()
            }
            ensurePreScanPhotoCaptureActive(resetDomeToAnchor = true)
            syncSplatCameraMode()
            syncVioPointsAndPreScanUi()
            renderWizard()
            Toast.makeText(
                this,
                "Pre-Scan active — laser OFF, orbit ≥6 KFs then tap Lock Map or Start Scan",
                Toast.LENGTH_SHORT,
            ).show()
            return
        }
        showPreScanVioDialog()
        return
    }
    preScanVioActive = true
    pendingScanStart = false
    if (!vioPointsOverlayEnabled) {
        vioPointsOverlayEnabled = true
        trackRoiPrefs().edit().putBoolean("vio_points_overlay", true).apply()
    }
    ensurePreScanPhotoCaptureActive(resetDomeToAnchor = true)
    syncSplatCameraMode()
    syncVioPointsAndPreScanUi()
    if (cur == null || cur.released) {
        banner("PRE-SCAN VIO\nLoading SuperVINS neural tracker…")
        status("Starting Pre-scan VIO…")
        ensureVio {
            if (isFinishing || isDestroyed) return@ensureVio
            val v = vio
            if (v == null || v.released) {
                preScanVioActive = false
                processor.preScanVioActive = false
                banner(null)
                Toast.makeText(this, "SuperVINS VIO failed to start — check logs", Toast.LENGTH_LONG).show()
                syncVioPointsAndPreScanUi()
                renderWizard()
                return@ensureVio
            }
            pendingScanStart = false
            if (!v.tracking) {
                v.startTrackingSilent()
                startWarmup()
            }
            syncVioPointsAndPreScanUi()
            renderWizard()
        }
    } else if (!cur.tracking) {
        cur.startTrackingSilent()
        startWarmup()
        syncVioPointsAndPreScanUi()
        renderWizard()
    }
    Toast.makeText(
        this,
        "Pre-scan started (laser OFF) — orbit object for clean HD photos, then tap Start Scan",
        Toast.LENGTH_SHORT,
    ).show()
}

internal fun MainActivity.showPreScanVioDialog() {
    if (vioStarting || preScanBaLocking) return
    val cur = vio ?: return
    if (cur.released || !cur.tracking) return
    val kfs = cur.loopAnchorCount
    val loops = cur.loopClosureCount
    val prePhotos = preScanPhotoSession?.savedCount ?: 0
    val isLocked = cur.localMapBaLocked
    val lockedKfs = cur.baLockedKfCount
    val lockedPts = cur.baLockedPointCount

    val dp = resources.displayMetrics.density
    fun px(v: Float) = (v * dp).toInt()
    fun rounded(fill: Int, stroke: Int = 0, r: Float = 14f) =
        android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = r * dp
            setColor(fill)
            if (stroke != 0) setStroke(px(1f).coerceAtLeast(1), stroke)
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
        setPadding(px(18f), px(10f), px(18f), px(22f))
    }
    sheet.addView(View(this).apply {
        background = rounded(0x40FFFFFF, r = 99f)
        layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
            gravity = Gravity.CENTER_HORIZONTAL
            bottomMargin = px(12f)
        }
    })
    val hdr = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = px(12f)
        }
    }
    hdr.addView(TextView(this).apply {
        text = if (isLocked) "3D Map BA-Locked" else "Pre-Scan 3D Mapping"
        textSize = 16.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(if (isLocked) 0xFF34D399.toInt() else Color.WHITE)
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    })
    hdr.addView(TextView(this).apply {
        text = "Close"
        textSize = 12f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(0xFF94A3B8.toInt())
        background = rounded(0x18FFFFFF, r = 999f)
        setPadding(px(12f), px(5f), px(12f), px(5f))
        setOnClickListener { dlg.dismiss() }
    })
    sheet.addView(hdr)

    // Stats card
    val card = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(
            if (isLocked) 0xFF0A2A22.toInt() else 0xFF161B27.toInt(),
            if (isLocked) 0x5534D399 else 0x1EFFFFFF,
            r = 14f,
        )
        setPadding(px(14f), px(12f), px(14f), px(12f))
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = px(14f)
        }
    }
    val phTag = if (prePhotos > 0) " · $prePhotos HD photos" else ""
    card.addView(TextView(this).apply {
        text = if (isLocked) {
            "✓ $lockedKfs KFs · $lockedPts BA pts · $loops loops$phTag"
        } else {
            "$kfs KFs · $loops loops$phTag"
        }
        textSize = 13.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(if (isLocked) 0xFFD1FAE5.toInt() else Color.WHITE)
    })
    card.addView(TextView(this).apply {
        text = if (isLocked) {
            "6-DoF anchors are pinned globally. Tap Start Scan to sweep with the laser onto this drift-free scaffold."
        } else {
            "Orbit around the object to collect ≥6 keyframes, then Lock 3D Map (6-DoF BA) before sweeping with the laser."
        }
        textSize = 12f
        setTextColor(0xFF94A3B8.toInt())
        setPadding(0, px(5f), 0, 0)
    })
    sheet.addView(card)

    fun sheetBtn(label: String, fill: Int, stroke: Int, textCol: Int, onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        textSize = 13.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(textCol)
        gravity = Gravity.CENTER
        background = rounded(fill, stroke, r = 12f)
        setPadding(px(14f), px(12f), px(14f), px(12f))
        isClickable = true
        isFocusable = true
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(8f)
        }
        setOnClickListener {
            dlg.dismiss()
            onClick()
        }
    }

    if (!isLocked && cur.initialized && kfs >= 6) {
        sheet.addView(sheetBtn("Lock 3D Map (6-DoF BA)", 0xFFF59E0B.toInt(), 0xFFFBBF24.toInt(), 0xFF0B0D12.toInt()) {
            preScanVioActive = true
            runPreScanBaLockAsync(onDone = null)
        })
    }

    sheet.addView(
        sheetBtn(
            if (isLocked) "Keep Mapping / Orbit More" else "Keep Mapping & Photos",
            if (!isLocked && cur.initialized && kfs >= 6) 0x16FFFFFF else 0xFF6366F1.toInt(),
            if (!isLocked && cur.initialized && kfs >= 6) 0x22FFFFFF else 0xFF818CF8.toInt(),
            if (!isLocked && cur.initialized && kfs >= 6) 0xFFE2E8F0.toInt() else Color.WHITE,
        ) {
            preScanVioActive = true
            ensurePreScanPhotoCaptureActive()
            syncSplatCameraMode()
            syncVioPointsAndPreScanUi()
            renderWizard()
        },
    )

    val secondaryRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(8f)
        }
    }
    val clearBtn = sheetBtn(if (isLocked) "Unlock & Clear" else "Clear Photos & KFs", 0x16FFFFFF, 0x22FFFFFF, 0xFFE2E8F0.toInt()) {
        preScanVioActive = true
        clearVioMemoryForPreScan()
        renderWizard()
    }.apply {
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(6f) }
    }
    val stopBtn = sheetBtn("Stop VIO", 0x28F43F5E, 0x66F43F5E, 0xFFFDA4AF.toInt()) {
        preScanVioActive = false
        preScanBaLockAttemptedForPass = false
        processor.preScanVioActive = false
        clearPreScanPhotos(deleteFiles = true)
        if (vio?.tracking == true) toggleVioTracking()
        syncSplatCameraMode()
        syncVioPointsAndPreScanUi()
        renderWizard()
    }.apply {
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = px(6f) }
    }
    secondaryRow.addView(clearBtn)
    secondaryRow.addView(stopBtn)
    sheet.addView(secondaryRow)

    dlg.setContentView(sheet)
    dlg.show()
    (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
}

internal fun MainActivity.syncZuptToggleUi(cfg: ZuptCalibration.Config = ZuptCalibration.load(filesDir)) {
    cachedZuptEnabled = cfg.enabled
    val dp = resources.displayMetrics.density
    val bg = android.graphics.drawable.GradientDrawable().apply {
        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
        cornerRadius = 6f * dp
        if (cfg.enabled) {
            setColor(0xCC14532D.toInt())
            setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
        } else {
            setColor(0xCC451A1A.toInt())
            setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFFF87171.toInt())
        }
    }
    b.zuptToggleButton.background = bg
    b.zuptToggleButton.text = if (cfg.enabled) "ZUPT: ON" else "ZUPT: OFF"
    b.zuptToggleButton.setTextColor(if (cfg.enabled) 0xFFD1FAE5.toInt() else 0xFFFECACA.toInt())
}

internal fun MainActivity.toggleZuptEnabled() {
    val next = ZuptCalibration.setEnabled(filesDir, !ZuptCalibration.isEnabled(filesDir))
    vio?.applyZuptConfig(next)
    syncZuptToggleUi(next)
    android.util.Log.i("ZuptCalibration", "Quick toggle -> ${next.summary()}")
    val msg = if (next.enabled) {
        val src = if (next.autoAdjust) "Auto" else "Manual"
        val kind = if (next.sigmaPosM > 0.0) "Full" else "Vel-only"
        "ZUPT ON ($src · $kind)"
    } else {
        "ZUPT OFF — unconstrained VIO"
    }
    Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
}
