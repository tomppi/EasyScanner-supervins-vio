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
    val autoBtn = pillBtn("Box 1/2: Long", android.graphics.Color.rgb(167, 243, 208)) {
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
            notifyAutoBox("3D Box capture cancelled")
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
    updateScanBoxBar()
    renderWizard()
    notifyAutoBox(
        if (scanBoxLocked) "3D Box locked — 3D point gate active"
        else "3D Box unlocked — drag X/Y/Z dots or pinch to adjust",
    )
}

internal fun MainActivity.updateScanBoxBar() {
    val bar = scanBoxBar ?: return
    val inScanStep = wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION || wizard.step == Step.SPLAT
    val recordingOpen = photoDir != null || splatSession != null
    val liveMeshActive = isLiveMeshReady && liveMesh.active
    if ((autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy) &&
        (!inScanStep || recordingOpen || liveMeshActive)
    ) {
        cancelPendingAutoBox(updateUi = false)
    }
    val locked = processor.targetTracker.isLocked
    if (!locked) scanBoxLocked = false
    updateTrackRoiButtonStyle()
    val stage = autoBoxStage
    val inMaskFlow = stage != AutoBoxStage.IDLE
    val hasView1 = autoBoxView1 != null || stage == AutoBoxStage.PICK_WIDE
    b.overlay.scanBoxLocked = scanBoxLocked && locked
    b.overlay.gizmoEditable = !recordingOpen && !liveMeshActive && !scanBoxLocked && !autoBoxBusy && !inMaskFlow
    b.overlay.aimBoxBusy = autoBoxBusy
    b.overlay.aimViewCount = if (hasView1) 1 else 0
    b.overlay.showAimCrosshair = false
    b.overlay.autoBoxTapModeActive = !liveMeshActive && inScanStep && !recordingOpen && inMaskFlow
    b.overlay.autoBoxPromptText = if (!b.overlay.autoBoxTapModeActive) {
        null
    } else when {
        autoBoxBusy -> if (hasView1) "FastSAM masking 2/2 Wide…" else "FastSAM masking 1/2 Long…"
        autoBoxFastSamWarming -> "Warming FastSAM NPU… (tap object)"
        stage == AutoBoxStage.PICK_LONG -> "1/2 LONG · Tap the object to mask"
        stage == AutoBoxStage.PREVIEW_LONG -> "1/2 LONG masked · Tap ✓ Next or tap object to re-pick"
        stage == AutoBoxStage.PICK_WIDE -> "2/2 WIDE · Turn ~90° & tap the object"
        else -> null
    }
    val show = !liveMeshActive && inScanStep && !recordingOpen && (proHud || inMaskFlow || locked)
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
            val quotaVisible = showPro && trackRoiEnabled && !autoBoxBusy
            visibility = if (quotaVisible) View.VISIBLE else View.GONE
            val qPct = currentTrackRoiQuotaPct()
            text = "Box $qPct%"
            setTextColor(
                if (qPct >= 85) android.graphics.Color.rgb(52, 211, 153)
                else android.graphics.Color.rgb(56, 189, 248),
            )
        }
        scanBoxTapBtn?.apply {
            val tapVisible = showPro && !autoBoxBusy && !(locked && scanBoxLocked)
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
        autoBoxBusy -> {
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = if (hasView1) "Mask 2/2…" else "Mask 1/2…"
                setTextColor(android.graphics.Color.rgb(253, 224, 71))
                isEnabled = false
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.visibility = View.GONE
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(false)
            syncTagsPill(false)
            syncSweepPill(false)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.5f * d).toInt(), android.graphics.Color.argb(210, 250, 204, 21))
        }
        stage == AutoBoxStage.PICK_LONG -> {
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = if (autoBoxFastSamWarming) "Loading FastSAM…" else "Tap object (1/2)"
                setTextColor(android.graphics.Color.rgb(167, 243, 208))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = "Long side"
            }
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(false)
            syncTagsPill(true)
            syncSweepPill(false)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.8f * d).toInt(), android.graphics.Color.argb(230, 34, 229, 139))
        }
        stage == AutoBoxStage.PREVIEW_LONG -> {
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = "✓ Next: 2/2 Wide"
                setTextColor(android.graphics.Color.rgb(52, 211, 153))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = "Tap object to redo"
            }
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(false)
            syncTagsPill(false)
            syncSweepPill(false)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.8f * d).toInt(), android.graphics.Color.argb(235, 34, 229, 139))
        }
        stage == AutoBoxStage.PICK_WIDE -> {
            scanBoxAutoBtn?.apply {
                visibility = View.VISIBLE
                text = "↺ Redo 1/2"
                setTextColor(android.graphics.Color.rgb(253, 224, 71))
                isEnabled = true
            }
            scanBoxMinusBtn?.visibility = View.GONE
            scanBoxSizeLabel?.apply {
                visibility = View.VISIBLE
                text = "Long ✓ · turn ~90° & tap object"
            }
            scanBoxPlusBtn?.visibility = View.GONE
            scanBoxNearBtn?.visibility = View.GONE
            scanBoxFarBtn?.visibility = View.GONE
            scanBoxLockBtn?.visibility = View.GONE
            syncAfPill(false)
            syncTagsPill(true)
            syncSweepPill(false)
            scanBoxClearBtn?.visibility = View.VISIBLE
            bg?.setStroke((1.8f * d).toInt(), android.graphics.Color.argb(230, 56, 189, 248))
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
                text = "Box 1/2: Long"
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
    autoBoxCaptureGen++
    autoBoxStage = AutoBoxStage.IDLE
    autoBoxFastSamWarming = false
    autoBoxView1 = null
    autoBoxPendingView1 = null
    autoBoxDidResetLoopForSession = false
    autoBoxBusy = false
    if (isBindingReady) {
        b.overlay.autoBoxMaskOverlay = null
        b.overlay.autoBoxTapModeActive = false
        b.overlay.autoBoxPromptText = null
        b.overlay.postInvalidateOnAnimation()
    }
    if (isProcessorReady) {
        processor.pendingAutoBoxCapture = null
        processor.pendingAutoBoxResetLoopMap = false
    }
    if (updateUi) {
        updateScanBoxBar()
        renderWizard()
    }
}

/**
 * 2-Angle FastSAM-S Tap-to-Mask 3D Box capture:
 * - Press `Box 1/2: Long` (or `New Box`) to arm tap-to-mask mode and pre-warm FastSAM-S W8A16.
 * - Tap directly on the object on screen for Angle 1/2 (Long) → shows exact FastSAM mask silhouette
 *   (re-tap object anytime to adjust, or press `✓ Next: 2/2 Wide`).
 * - Move ~90° to the widest side and tap directly on the object for Angle 2/2 (Wide) → immediately
 *   places & locks the 3D Box while briefly flashing the View 2 FastSAM mask (auto-clears after
 *   700 ms or the instant the camera moves).
 */
internal fun MainActivity.onAutoBoxPressed() {
    if (autoBoxBusy) return
    processor.pendingTargetTap = null
    when (autoBoxStage) {
        AutoBoxStage.PREVIEW_LONG -> {
            val pending = autoBoxPendingView1
            if (pending == null) {
                autoBoxCaptureGen++
                autoBoxStage = AutoBoxStage.PICK_LONG
                updateScanBoxBar()
                renderWizard()
                return
            }
            autoBoxCaptureGen++
            autoBoxView1 = pending.viewMask
            autoBoxPendingView1 = null
            autoBoxStage = AutoBoxStage.PICK_WIDE
            b.overlay.autoBoxMaskOverlay = null
            b.overlay.postInvalidateOnAnimation()
            updateScanBoxBar()
            renderWizard()
            notifyAutoBox("Long side saved — move ~90° to widest side & tap the object (2/2 Wide)")
            return
        }
        AutoBoxStage.PICK_WIDE -> {
            // "↺ Redo 1/2" button: restart from Angle 1/2 cleanly.
            autoBoxCaptureGen++
            autoBoxView1 = null
            autoBoxPendingView1 = null
            autoBoxDidResetLoopForSession = false
            autoBoxStage = AutoBoxStage.PICK_LONG
            b.overlay.autoBoxMaskOverlay = null
            b.overlay.postInvalidateOnAnimation()
            updateScanBoxBar()
            renderWizard()
            notifyAutoBox("Redo 1/2 — tap directly on the object (Long side)")
            return
        }
        AutoBoxStage.PICK_LONG -> {
            notifyAutoBox("Tap directly on the object you want masked on screen (1/2 Long)")
            return
        }
        AutoBoxStage.IDLE -> {
            // Fall through to validate VIO/Tags and enter PICK_LONG mode.
        }
    }

    val vr = vio
    val tagsOnlyMode = tagTracker.mode == TagTracker.Mode.TAGS_ONLY
    if (tagsOnlyMode) {
        if (tagTracker.latest?.poseValid != true) {
            notifyAutoBox("Aim at ≥1 12 mm marker first so Tags pose locks, then tap Box 1/2: Long")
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

    // Clear any existing 3D box & stale pre-scan state when starting a fresh 2-angle capture.
    if (processor.targetTracker.isLocked) {
        scanBoxLocked = false
        processor.targetTracker.clear()
        processor.resetBoxFocusSmoothing()
        camera.clearTrackingFocus()
    }
    preScanVioActive = false
    processor.preScanVioActive = false
    clearPreScanPhotos(deleteFiles = true)
    syncSplatCameraMode()
    AutoBoxMasker.resetInitCooldown()

    autoBoxCaptureGen++
    autoBoxView1 = null
    autoBoxPendingView1 = null
    autoBoxDidResetLoopForSession = false
    autoBoxStage = AutoBoxStage.PICK_LONG
    b.overlay.autoBoxMaskOverlay = null

    // Pre-warm Qualcomm AI Hub FastSAM-S W8A16 on Hexagon HTP while the user aims and reaches to tap.
    if (!AutoBoxMasker.isFastSamReady()) {
        autoBoxFastSamWarming = true
        autoBoxExecutor.execute {
            AutoBoxMasker.ensureFastSamReady(applicationContext)
            runOnUiThread {
                if (isFinishing || isDestroyed) return@runOnUiThread
                autoBoxFastSamWarming = false
                updateScanBoxBar()
                b.overlay.postInvalidateOnAnimation()
            }
        }
    } else {
        autoBoxFastSamWarming = false
    }

    updateScanBoxBar()
    renderWizard()
    notifyAutoBox("Tap directly on the object you want masked (1/2 Long)")
}

/** Handles direct viewfinder tap `(tapNormU, tapNormV)` in Wide sensor coords while creating a 2-angle 3D box. */
internal fun MainActivity.onAutoBoxViewfinderTap(tapNormU: Float, tapNormV: Float) {
    if (autoBoxBusy) return
    val stage = autoBoxStage
    if (stage == AutoBoxStage.IDLE) return
    val isSecondView = stage == AutoBoxStage.PICK_WIDE
    val capturedView1 = autoBoxView1
    if (isSecondView && capturedView1 == null) {
        autoBoxStage = AutoBoxStage.PICK_LONG
        updateScanBoxBar()
        return
    }

    val vr = vio
    // On first Angle 1/2 (Long) capture of this session, anchor VioLoopCloser's immovable root
    // keyframe (kf=0) at the object BEFORE reading View 1's pose so View 1 and View 2 share
    // the exact same post-reset frame.
    val hasMappedTags = tagTracker.enabled && (tagTracker.latest?.totalMappedTags ?: 0) > 0
    processor.pendingAutoBoxResetLoopMap = !isSecondView && !autoBoxDidResetLoopForSession &&
        !processor.recordingActive && !preScanVioActive && !hasMappedTags && vr != null && vr.initialized

    val gen = ++autoBoxCaptureGen
    autoBoxBusy = true
    updateScanBoxBar()
    renderWizard()

    main.postDelayed({
        if (!isFinishing && !isDestroyed && autoBoxBusy && autoBoxCaptureGen == gen &&
            processor.pendingAutoBoxCapture != null
        ) {
            autoBoxCaptureGen++
            processor.pendingAutoBoxCapture = null
            processor.pendingAutoBoxResetLoopMap = false
            autoBoxBusy = false
            updateScanBoxBar()
            renderWizard()
            notifyAutoBox("No camera frame arrived — tap the object again")
        }
    }, 2500L)

    processor.pendingAutoBoxCapture = { snap ->
        autoBoxExecutor.execute {
            try {
                if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@execute
                if (snap.pose == null) {
                    runOnUiThread {
                        if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                        autoBoxBusy = false
                        updateScanBoxBar()
                        renderWizard()
                        notifyAutoBox("VIO still warming up — move phone gently & tap the object again")
                    }
                    return@execute
                }
                val out = AutoBoxMasker.segmentSnapshot(
                    context = applicationContext,
                    snap = snap,
                    includeStereo = false,
                    tapNormU = tapNormU,
                    tapNormV = tapNormV,
                    strictTapOnly = true,
                )
                if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@execute
                if (out == null) {
                    runOnUiThread {
                        if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                        autoBoxBusy = false
                        updateScanBoxBar()
                        renderWizard()
                        notifyAutoBox("No object found at tap — tap directly on the object")
                    }
                    return@execute
                }

                val areaPct = String.format(Locale.US, "%.1f%%", out.stats.areaFrac * 100.0)
                if (!isSecondView) {
                    runOnUiThread {
                        if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                        // Immediately accept Angle 1/2 (Long) and advance straight into PICK_WIDE so
                        // the user's very next tap is Angle 2/2 (Wide) and builds the 3D Box directly
                        // (zero extra "Next" button press; "↺ Redo 1/2" remains on the bar if needed).
                        autoBoxDidResetLoopForSession = true
                        autoBoxView1 = out.viewMask
                        autoBoxPendingView1 = null
                        autoBoxBusy = false
                        autoBoxStage = AutoBoxStage.PICK_WIDE
                        val flashSeq = autoBoxOverlaySeq.incrementAndGet()
                        b.overlay.autoBoxMaskOverlay = OverlayView.AutoBoxMaskOverlay(
                            seq = flashSeq,
                            viewMask = out.viewMask,
                            stats = out.stats,
                            tapNormU = out.tapNormU,
                            tapNormV = out.tapNormV,
                            label = "LONG 1/2 ✓ · $areaPct · ${out.elapsedMs}ms",
                            isSecondView = false,
                            previewAnchor = null,
                            expiresAtUptimeMs = android.os.SystemClock.uptimeMillis() + 900L,
                            clearOnMove = true,
                        )
                        b.overlay.postInvalidateOnAnimation()
                        main.postDelayed({
                            if (!isFinishing && !isDestroyed && isBindingReady &&
                                b.overlay.autoBoxMaskOverlay?.seq == flashSeq
                            ) {
                                b.overlay.autoBoxMaskOverlay = null
                                b.overlay.postInvalidateOnAnimation()
                            }
                        }, 950L)
                        updateScanBoxBar()
                        renderWizard()
                        notifyAutoBox("Long 1/2 ✓ ($areaPct) — turn ~90° & tap object for Wide 2/2")
                    }
                } else {
                    when (val solved = TwoViewAutoBox.solve(capturedView1!!, out.viewMask, TwoViewAutoBox.DEFAULT_MARGIN_M)) {
                        is TwoViewAutoBox.Result.Success -> {
                            runOnUiThread {
                                if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                                // Immediately place & lock the solved 3D Scan Box on View 2/2 success,
                                // and flash the blue FastSAM silhouette briefly (auto-clears after 700 ms
                                // OR immediately once the camera moves > 3° / 1.5 cm) so the 2D mask
                                // never stays stuck on screen over the placed 3D box.
                                autoBoxCaptureGen++
                                processor.targetTracker.setScanBox(solved.anchor, clearMesh = true)
                                autoBoxBusy = false
                                autoBoxStage = AutoBoxStage.IDLE
                                autoBoxView1 = null
                                autoBoxPendingView1 = null
                                autoBoxDidResetLoopForSession = false
                                val flashSeq = autoBoxOverlaySeq.incrementAndGet()
                                b.overlay.autoBoxTapModeActive = false
                                b.overlay.autoBoxPromptText = null
                                b.overlay.autoBoxMaskOverlay = OverlayView.AutoBoxMaskOverlay(
                                    seq = flashSeq,
                                    viewMask = out.viewMask,
                                    stats = out.stats,
                                    tapNormU = out.tapNormU,
                                    tapNormV = out.tapNormV,
                                    label = "WIDE 2/2 · ${solved.anchor.dimsLabelCm()} · ${solved.separationDeg.toInt()}° · ${out.elapsedMs}ms",
                                    isSecondView = true,
                                    previewAnchor = null,
                                    expiresAtUptimeMs = android.os.SystemClock.uptimeMillis() + 700L,
                                    clearOnMove = true,
                                )
                                b.overlay.postInvalidateOnAnimation()
                                main.postDelayed({
                                    if (!isFinishing && !isDestroyed && isBindingReady &&
                                        b.overlay.autoBoxMaskOverlay?.seq == flashSeq
                                    ) {
                                        b.overlay.autoBoxMaskOverlay = null
                                        b.overlay.postInvalidateOnAnimation()
                                    }
                                }, 750L)
                                scanBoxLocked = true
                                if (!processor.recordingActive && tagTracker.mode != TagTracker.Mode.TAGS_ONLY) {
                                    preScanVioActive = true
                                    ensurePreScanPhotoCaptureActive(resetDomeToAnchor = true)
                                    syncSplatCameraMode()
                                }
                                syncTrackRoiQuotaToPipeline()
                                syncVioPointsAndPreScanUi()
                                updateScanBoxBar()
                                renderWizard()
                                val gateNote = if (trackRoiEnabled) " · 3D Gate ${currentTrackRoiQuotaPct()}%" else ""
                                notifyAutoBox(
                                    if (tagTracker.mode == TagTracker.Mode.TAGS_ONLY) {
                                        "3D Box locked (${solved.anchor.dimsLabelCm()} · ${solved.separationDeg.toInt()}°$gateNote) — ready to Start laser"
                                    } else {
                                        "3D Box locked (${solved.anchor.dimsLabelCm()} · ${solved.separationDeg.toInt()}°$gateNote) — laser OFF, orbit for HD photos & VIO points, then tap LOCK or Start fusion"
                                    },
                                )
                            }
                        }
                        is TwoViewAutoBox.Result.Failure -> {
                            runOnUiThread {
                                if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                                if (!solved.keepFirstView) {
                                    autoBoxView1 = null
                                    autoBoxDidResetLoopForSession = false
                                }
                                autoBoxBusy = false
                                autoBoxStage = if (solved.keepFirstView) AutoBoxStage.PICK_WIDE else AutoBoxStage.PICK_LONG
                                // Briefly show what FastSAM masked so the user sees why the view failed.
                                val failSeq = autoBoxOverlaySeq.incrementAndGet()
                                b.overlay.autoBoxMaskOverlay = OverlayView.AutoBoxMaskOverlay(
                                    seq = failSeq,
                                    viewMask = out.viewMask,
                                    stats = out.stats,
                                    tapNormU = out.tapNormU,
                                    tapNormV = out.tapNormV,
                                    label = "2/2 · $areaPct · ${out.elapsedMs}ms",
                                    isSecondView = true,
                                    previewAnchor = null,
                                    expiresAtUptimeMs = android.os.SystemClock.uptimeMillis() + 1800L,
                                    clearOnMove = true,
                                )
                                b.overlay.postInvalidateOnAnimation()
                                main.postDelayed({
                                    if (!isFinishing && !isDestroyed && isBindingReady &&
                                        b.overlay.autoBoxMaskOverlay?.seq == failSeq
                                    ) {
                                        b.overlay.autoBoxMaskOverlay = null
                                        b.overlay.postInvalidateOnAnimation()
                                    }
                                }, 1850L)
                                updateScanBoxBar()
                                renderWizard()
                                notifyAutoBox(solved.reason)
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.w(TAG, "2-angle FastSAM AutoBox capture failed", t)
                runOnUiThread {
                    if (isFinishing || isDestroyed || autoBoxCaptureGen != gen) return@runOnUiThread
                    autoBoxBusy = false
                    updateScanBoxBar()
                    renderWizard()
                    notifyAutoBox("Mask capture failed — tap the object again")
                }
            }
        }
    }
}

internal fun MainActivity.clearTrackedTarget() {
    cancelPendingAutoBox(updateUi = false)
    scanBoxLocked = false
    preScanVioActive = false
    processor.preScanVioActive = false
    clearPreScanPhotos(deleteFiles = true)
    processor.pendingTargetTap = null
    processor.pendingBoxDepthNudgeM = 0.0
    processor.targetTracker.clear()
    processor.resetBoxFocusSmoothing()
    camera.clearTrackingFocus()
    syncSplatCameraMode()
    syncTrackRoiQuotaToPipeline()
    syncVioPointsAndPreScanUi()
    status("3D Box cleared")
    renderWizard()
}
