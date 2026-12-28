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
import com.rawmechatronics.easyscanner.MainActivity.AutoBoxStage
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG

internal fun MainActivity.setupScanBoxFloatingBar() {
    val d = resources.displayMetrics.density
    val bg = android.graphics.drawable.GradientDrawable().apply {
        setColor(android.graphics.Color.argb(210, 10, 16, 26))
        cornerRadius = 20f * d
        setStroke((1.2f * d).toInt(), android.graphics.Color.argb(180, 34, 229, 139))
    }
    val scroll = android.widget.HorizontalScrollView(this).apply {
        isHorizontalScrollBarEnabled = false
        overScrollMode = View.OVER_SCROLL_NEVER
        background = bg
        visibility = View.GONE
    }
    val bar = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = android.view.Gravity.CENTER_VERTICAL
        setPadding((8 * d).toInt(), (4 * d).toInt(), (8 * d).toInt(), (4 * d).toInt())
    }
    scroll.addView(bar)
    fun pillBtn(label: String, color: Int = android.graphics.Color.WHITE, onClick: () -> Unit): TextView =
        TextView(this).apply {
            text = label
            textSize = 12f
            setTextColor(color)
            setTypeface(null, android.graphics.Typeface.BOLD)
            setPadding((8 * d).toInt(), (5 * d).toInt(), (8 * d).toInt(), (5 * d).toInt())
            isClickable = true
            isFocusable = true
            setOnClickListener { onClick() }
        }
    val autoBtn = pillBtn("Laser Box", android.graphics.Color.rgb(167, 243, 208)) {
        onAutoBoxPressed()
    }
    val minusBtn = pillBtn("−") {
        processor.targetTracker.adjustBoxSizeM(-0.04)
        updateScanBoxBar()
    }
    val sizeTxt = TextView(this).apply {
        text = "Box 24cm"
        textSize = 12f
        setTextColor(android.graphics.Color.rgb(167, 243, 208))
        setTypeface(null, android.graphics.Typeface.BOLD)
        setPadding((4 * d).toInt(), (4 * d).toInt(), (4 * d).toInt(), (4 * d).toInt())
    }
    val plusBtn = pillBtn("+") {
        processor.targetTracker.adjustBoxSizeM(+0.04)
        updateScanBoxBar()
    }
    val nearBtn = pillBtn("Near", android.graphics.Color.rgb(125, 211, 252)) {
        processor.pendingBoxDepthNudgeM -= 0.03
    }
    val farBtn = pillBtn("Far", android.graphics.Color.rgb(125, 211, 252)) {
        processor.pendingBoxDepthNudgeM += 0.03
    }
    val lockBtn = pillBtn("Lock", android.graphics.Color.rgb(253, 224, 71)) {
        toggleScanBoxLock()
    }
    val tapBoxBtn = pillBtn("Tap Box: OFF", android.graphics.Color.rgb(148, 163, 184)) {
        toggleTapToPlaceBox()
    }
    val quotaBtn = pillBtn("Mask 70%", android.graphics.Color.rgb(56, 189, 248)) {
        cycleTrackRoiQuotaPct()
    }.apply {
        setOnLongClickListener {
            showTrackRoiQuotaDialog()
            true
        }
    }
    val afBtn = pillBtn("AF: Laser", android.graphics.Color.rgb(148, 163, 184)) {
        setBoxAutofocusEnabled(!processor.boxAutofocusEnabled)
    }
    val tagsBtn = pillBtn("Tags: OFF", android.graphics.Color.rgb(148, 163, 184)) {
        toggleQuickBoxTags()
    }.apply {
        setOnLongClickListener {
            showTagModeDialog()
            true
        }
    }
    val sweepBtn = pillBtn("Sweep", android.graphics.Color.rgb(148, 163, 184)) {
        setFocusSweepEnabled(!processor.focusSweep.enabled)
    }.apply {
        setOnLongClickListener {
            showRangeDialog()
            true
        }
    }
    val clearBtn = pillBtn("×", android.graphics.Color.rgb(252, 165, 165)) {
        if (autoBoxStage != AutoBoxStage.IDLE) {
            cancelPendingAutoBox(updateUi = true)
            notifyAutoBox("Laser Box marking cancelled")
        } else {
            clearTrackedTarget()
        }
    }
    bar.addView(autoBtn)
    bar.addView(minusBtn)
    bar.addView(sizeTxt)
    bar.addView(plusBtn)
    bar.addView(nearBtn)
    bar.addView(farBtn)
    bar.addView(lockBtn)
    bar.addView(quotaBtn)
    bar.addView(tapBoxBtn)
    bar.addView(afBtn)
    bar.addView(tagsBtn)
    bar.addView(sweepBtn)
    bar.addView(clearBtn)
    val lp = android.widget.FrameLayout.LayoutParams(
        android.widget.FrameLayout.LayoutParams.WRAP_CONTENT,
        android.widget.FrameLayout.LayoutParams.WRAP_CONTENT,
        android.view.Gravity.CENTER,
    )
    b.scanBoxSlot.addView(scroll, lp)
    scanBoxBar = scroll
    scanBoxBarBg = bg
    scanBoxAutoBtn = autoBtn
    scanBoxMinusBtn = minusBtn
    scanBoxSizeLabel = sizeTxt
    scanBoxPlusBtn = plusBtn
    scanBoxNearBtn = nearBtn
    scanBoxFarBtn = farBtn
    scanBoxLockBtn = lockBtn
    scanBoxQuotaBtn = quotaBtn
    scanBoxTapBtn = tapBoxBtn
    scanBoxAfBtn = afBtn
    scanBoxTagsBtn = tagsBtn
    scanBoxSweepBtn = sweepBtn
    scanBoxClearBtn = clearBtn
    updateScanBoxBar()
    syncVioPointsAndPreScanUi()
    applyCleanChromeVisibility()
}

internal fun MainActivity.toggleTapToPlaceBox() {
    val next = !(settings?.tapToPlaceBox ?: false)
    AppSettings.saveTapToPlaceBox(this, next)
    settings = AppSettings.load(this)
    syncTrackRoiQuotaToPipeline()
    updateScanBoxBar()
    notifyAutoBox(
        if (next) "Tap-to-place 3D Box ON"
        else "Tap-to-place 3D Box OFF — viewfinder taps won't place a 3D box",
    )
}

internal fun MainActivity.toggleScanBoxLock() {
    if (!processor.targetTracker.isLocked) return
    scanBoxLocked = !scanBoxLocked
    syncTrackRoiQuotaToPipeline()
    updateScanBoxBar()
    renderWizard()
    val dims = processor.targetTracker.anchor?.dimsLabelCm() ?: ""
    val dimsPart = if (dims.isNotEmpty()) " ($dims)" else ""
    notifyAutoBox(
        if (scanBoxLocked) "3D Box locked$dimsPart — 3D point gate active"
        else "3D Box unlocked — drag ↕Z for height, X/Y to adjust",
    )
}

internal fun MainActivity.updateScanBoxBar() {
    val bar = scanBoxBar ?: return
    val inScanStep = wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION || wizard.step == Step.SPLAT
    val recordingOpen = photoDir != null || splatSession != null
    val liveMeshActive = isLiveMeshReady && liveMesh.active
    if (autoBoxStage != AutoBoxStage.IDLE && (!inScanStep || recordingOpen || liveMeshActive)) {
        cancelPendingAutoBox(updateUi = false)
    }
    val locked = processor.targetTracker.isLocked
    if (!locked) scanBoxLocked = false
    updateTrackRoiButtonStyle()
    val stage = autoBoxStage
    val marking = stage == AutoBoxStage.LASER_MARKING
    val markSnap = if (marking) processor.laserBoxMarker.latest else null
    val markPts = markSnap?.pointCount ?: 0
    val markDims = markSnap?.anchor?.dimsLabelCm()
    b.overlay.scanBoxLocked = scanBoxLocked && locked
    b.overlay.gizmoEditable = !recordingOpen && !liveMeshActive && !scanBoxLocked && !marking
    b.overlay.aimBoxBusy = false
    b.overlay.aimViewCount = 0
    b.overlay.showAimCrosshair = false
    b.overlay.autoBoxTapModeActive = false
    b.overlay.autoBoxPromptText = if (!marking || liveMeshActive || !inScanStep || recordingOpen) {
        null
    } else if (markDims != null) {
        "Laser Box $markDims · $markPts pts · Tap ✓ Done"
    } else {
        "Sweep laser across scan area ($markPts/${LaserBoxMarker.MIN_POINTS} pts)"
    }
    val show = !liveMeshActive && inScanStep && !recordingOpen && (proHud || marking || locked)
    bar.visibility = if (show) View.VISIBLE else View.GONE
    b.scanBoxSlot.visibility = if (show) View.VISIBLE else View.GONE
    syncCleanAutoBoxButton()
    if (!show) return

    val d = resources.displayMetrics.density
    val bg = scanBoxBarBg
    val swState = processor.focusSweep.latest
    val showSweepToggle = proHud && (wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION)
    fun syncAfPill(visible: Boolean) {
        val showPro = visible && proHud
        scanBoxQuotaBtn?.apply {
            val quotaVisible = showPro && trackRoiEnabled && !marking
            visibility = if (quotaVisible) View.VISIBLE else View.GONE
            val qPct = currentTrackRoiQuotaPct()
            text = "Box $qPct%"
            setTextColor(
                if (qPct >= 85) android.graphics.Color.rgb(52, 211, 153)
                else android.graphics.Color.rgb(56, 189, 248),
            )
        }
        scanBoxTapBtn?.apply {
            val tapVisible = showPro && !marking && !(locked && scanBoxLocked)
            visibility = if (tapVisible) View.VISIBLE else View.GONE
            val on = settings?.tapToPlaceBox == true
            text = if (on) "Tap Box: ON" else "Tap Box: OFF"
            setTextColor(
                if (on) android.graphics.Color.rgb(52, 211, 153)
                else android.graphics.Color.rgb(148, 163, 184),
            )
        }
        scanBoxAfBtn?.apply {
            visibility = if (showPro) View.VISIBLE else View.GONE
            when (settings?.focusMode) {
                AppSettings.FocusMode.BOX_AF -> {
                    text = "AF: Box"
                    setTextColor(android.graphics.Color.rgb(52, 211, 153))
                }
                AppSettings.FocusMode.LOCKED -> {
                    text = "AF: Locked"
                    setTextColor(android.graphics.Color.rgb(253, 224, 71))
                }
                else -> {
                    text = "AF: Laser"
                    setTextColor(android.graphics.Color.rgb(148, 163, 184))
                }
            }
        }
    }
    fun syncTagsPill(visible: Boolean) {
        scanBoxTagsBtn?.apply {
            visibility = if (visible && proHud) View.VISIBLE else View.GONE
            if (!isTagTrackerReady || !tagTracker.enabled) {
                text = "12mm Tags"
                setTextColor(android.graphics.Color.rgb(148, 163, 184))
            } else {
                val ts = tagTracker.latest
                when {
                    ts != null && (ts.isHybridLocked || ts.poseSource == TagTracker.POSE_SRC_TAGS_ONLY) -> {
                        val vis = ts.visibleMappedTags.coerceAtLeast(ts.visibleTags)
                        val uwNote = if (ts.isUltrawide) " UW" else ""
                        text = "Tags ${vis}✓$uwNote"
                        setTextColor(android.graphics.Color.rgb(52, 211, 153))
                    }
                    ts != null && ts.totalMappedTags > 0 -> {
                        text = "Tags ${ts.totalMappedTags}~"
                        setTextColor(android.graphics.Color.rgb(56, 189, 248))
                    }
                    ts != null && ts.visibleTags > 0 -> {
                        text = "Tags ${ts.visibleTags}…"
                        setTextColor(android.graphics.Color.rgb(253, 224, 71))
                    }
                    else -> {
                        text = "Tags: 0"
                        setTextColor(android.graphics.Color.rgb(253, 224, 71))
                    }
                }
            }
        }
    }
    fun syncSweepPill(visible: Boolean) {
        scanBoxSweepBtn?.apply {
            visibility = if (visible && showSweepToggle) View.VISIBLE else View.GONE
            if (swState.enabled) {
                text = if (swState.sweeping) "Sweep ${swState.nearCm}↔${swState.farCm}" else "Sweep ON"
                setTextColor(android.graphics.Color.rgb(56, 189, 248))
            } else {
                text = "Sweep"
                setTextColor(android.graphics.Color.rgb(148, 163, 184))
            }
        }
    }
    when {
        marking -> {
            val ready = markDims != null
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = if (ready) "✓ Done" else "Sweep laser…"
                setTextColor(
                    if (ready) android.graphics.Color.rgb(52, 211, 153)
                    else android.graphics.Color.rgb(253, 224, 71),
                )
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = if (markDims != null) "$markDims · $markPts pts" else "$markPts/${LaserBoxMarker.MIN_POINTS} pts"
            }
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(false)
            syncTagsPill(true)
            syncSweepPill(false)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke(
                (1.8f * d).toInt(),
                if (ready) android.graphics.Color.argb(235, 34, 229, 139)
                else android.graphics.Color.argb(220, 250, 204, 21),
            )
        }
        locked && scanBoxLocked -> {
            val dims = processor.targetTracker.anchor?.dimsLabelCm()
                ?: "${(processor.targetTracker.preferredBoxSizeM * 100.0).roundToInt()}cm"
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = "New Box"
                setTextColor(android.graphics.Color.rgb(125, 211, 252))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = "🔒 $dims"
            }
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.apply {
                visibility = View.VISIBLE
                text = "Unlock"
                setTextColor(android.graphics.Color.rgb(253, 224, 71))
            }
            syncAfPill(true)
            syncTagsPill(true)
            syncSweepPill(true)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.5f * d).toInt(), android.graphics.Color.argb(220, 56, 189, 248))
        }
        locked -> {
            val dims = processor.targetTracker.anchor?.dimsLabelCm()
                ?: "${(processor.targetTracker.preferredBoxSizeM * 100.0).roundToInt()}cm"
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = "New Box"
                setTextColor(android.graphics.Color.rgb(125, 211, 252))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.VISIBLE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = dims
            }
            scanBoxPlusBtn?.visibility = View.VISIBLE
            scanBoxNearBtn?.visibility = View.VISIBLE
            scanBoxFarBtn?.visibility = View.VISIBLE
            scanBoxLockBtn?.apply {
                visibility = View.VISIBLE
                text = "Lock"
                setTextColor(android.graphics.Color.rgb(253, 224, 71))
            }
            syncAfPill(true)
            syncTagsPill(true)
            syncSweepPill(true)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.2f * d).toInt(), android.graphics.Color.argb(190, 34, 229, 139))
        }
        else -> {
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = "Laser Box"
                setTextColor(android.graphics.Color.rgb(167, 243, 208))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.visibility = View.GONE
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(true)
            syncTagsPill(true)
            syncSweepPill(true)
            scanBoxClearBtn?.visibility = View.GONE
            bg?.setStroke((1.2f * d).toInt(), android.graphics.Color.argb(170, 56, 189, 248))
        }
    }
}

internal fun MainActivity.notifyAutoBox(msg: String) {
    status(msg)
    showToast(msg, Toast.LENGTH_SHORT)
}

internal fun MainActivity.cancelPendingAutoBox(updateUi: Boolean = true) {
    val wasMarking = autoBoxStage == AutoBoxStage.LASER_MARKING
    autoBoxStage = AutoBoxStage.IDLE
    if (isBindingReady) {
        b.overlay.autoBoxMaskOverlay = null
        b.overlay.autoBoxTapModeActive = false
        b.overlay.autoBoxPromptText = null
        b.overlay.postInvalidateOnAnimation()
        if (wasMarking) {
            b.fusionPreviewView.clearPreview()
            lastIdleTrailPos = null
        }
    }
    if (isProcessorReady) {
        processor.laserBoxMarker.clear()
        if (wasMarking) {
            processor.targetTracker.clear()
            processor.preScanTableSurface = null
            processor.resetBoxFocusSmoothing()
        }
        processor.pendingAutoBoxCapture = null
        processor.pendingAutoBoxResetLoopMap = false
    }
    if (wasMarking && isProcessorReady && isCameraReady && settings != null && cameraStarted) {
        syncSplatCameraMode()
    }
    if (updateUi) {
        updateScanBoxBar()
        renderWizard()
    }
}

/**
 * Laser-Sweep 3D Scan Box workflow (replaces 2-angle FastSAM auto-masking):
 * - Tap `3D Box` / `Laser Box` -> turns laser ON and starts accumulating gated 3D laser hits.
 * - Sweep the laser across the ground/table (or object) to define the exact `(X, Y)` footprint
 *   with the box bottom anchored flat to the laser ground plane.
 * - Tap `✓ Done` -> stops sweeping and shows the draggable `↕Z` blue top handle immediately so
 *   the user can drag the box height up/down, then tap `Lock`.
 */
internal fun MainActivity.onAutoBoxPressed() {
    processor.pendingTargetTap = null
    if (autoBoxStage == AutoBoxStage.LASER_MARKING) {
        val snap = processor.laserBoxMarker.latest
        val anc = snap.anchor
        if (anc == null || snap.pointCount < LaserBoxMarker.MIN_POINTS) {
            notifyAutoBox("Sweep the laser across the scan area first (${snap.pointCount}/${LaserBoxMarker.MIN_POINTS} pts)")
            return
        }
        val finalSnap = processor.laserBoxMarker.stop()
        val finalAnc = finalSnap.anchor ?: anc
        processor.targetTracker.setScanBox(finalAnc, clearMesh = false)
        processor.preScanTableSurface = finalSnap.tableSurface
        autoBoxStage = AutoBoxStage.IDLE
        scanBoxLocked = false
        syncSplatCameraMode()
        syncTrackRoiQuotaToPipeline()
        updateScanBoxBar()
        renderWizard()
        val tblNote = finalSnap.tableSurface?.let { " + table ${it.qualityLabel()}" } ?: ""
        notifyAutoBox("Box ${finalAnc.dimsLabelCm()} marked$tblNote — drag ↕Z dot for height, then tap Lock")
        return
    }

    val vr = vio
    val tagsOnlyMode = tagTracker.mode == TagTracker.Mode.TAGS_ONLY
    if (tagsOnlyMode) {
        if (tagTracker.latest?.poseValid != true) {
            notifyAutoBox("Aim at ≥1 12 mm marker first so Tags pose locks, then tap Laser Box")
            updateScanBoxBar()
            return
        }
    } else if (vr == null || !vr.tracking) {
        if (vr != null) {
            toggleVioTracking()
        } else {
            ensureVio {
                if (!isFinishing && !isDestroyed && vio?.tracking != true) {
                    toggleVioTracking()
                }
            }
        }
        notifyAutoBox("Starting VIO — move phone gently to initialize, then tap 3D Box")
        updateScanBoxBar()
        return
    }

    // Clear any prior 3D box (without launching Fusion photo capture).
    if (processor.targetTracker.isLocked) {
        scanBoxLocked = false
        processor.targetTracker.clear()
        processor.preScanTableSurface = null
        processor.resetBoxFocusSmoothing()
        camera.clearTrackingFocus()
    }
    preScanVioActive = false
    preScanBaLockAttemptedForPass = false
    processor.preScanVioActive = false
    clearPreScanPhotos(deleteFiles = true)

    // Ensure software & USB laser are ON so the user can sweep immediately.
    if (!laserEnabled()) {
        prefs().edit().putBoolean("laser_enabled", true).apply()
    }
    if (usbLaserSwitch?.currentState == UsbLaserSwitch.State.OFF) {
        usbLaserSwitch?.toggle()
    }

    // Anchor loop map at the scan table when starting fresh (unless BA-locked or tags anchor world).
    val hasMappedTags = tagTracker.enabled && (tagTracker.latest?.totalMappedTags ?: 0) > 0
    if (!processor.recordingActive && !hasMappedTags && vr != null && vr.initialized && !vr.localMapBaLocked) {
        vr.resetLoopMap()
        processor.vioMemoryOverlay.clear()
    }

    autoBoxStage = AutoBoxStage.LASER_MARKING
    lastLaserBoxUiMs = 0L
    b.overlay.autoBoxMaskOverlay = null
    processor.laserBoxMarker.start()
    if (!liveMesh.active) {
        setFusionPreviewVisible(true, reset = true)
    }
    applySettingsLive()
    syncVioPointsAndPreScanUi()
    updateScanBoxBar()
    renderWizard()
    notifyAutoBox(
        if (!tagsOnlyMode && vr != null && !vr.initialized) {
            "VIO initializing — move gently, then sweep laser across scan area"
        } else {
            "Sweep laser across scan area to mark X·Y footprint, then tap ✓ Done"
        },
    )
}

internal fun MainActivity.clearTrackedTarget() {
    cancelPendingAutoBox(updateUi = false)
    scanBoxLocked = false
    preScanVioActive = false
    preScanBaLockAttemptedForPass = false
    processor.preScanVioActive = false
    clearPreScanPhotos(deleteFiles = true)
    processor.pendingTargetTap = null
    processor.pendingBoxDepthNudgeM = 0.0
    processor.targetTracker.clear()
    processor.preScanTableSurface = null
    processor.resetBoxFocusSmoothing()
    camera.clearTrackingFocus()
    if (isBindingReady) {
        b.fusionPreviewView.clearPreview()
        lastIdleTrailPos = null
    }
    syncSplatCameraMode()
    syncTrackRoiQuotaToPipeline()
    syncVioPointsAndPreScanUi()
    status("3D Box cleared")
    renderWizard()
}
