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
import com.rawmechatronics.easyscanner.MainActivity.Companion.PREF_AR_SCAN_OVERLAY
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG
import com.rawmechatronics.easyscanner.MainActivity.Companion.VIO_WARMUP_SETTLE_MS
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Mode

internal fun MainActivity.startWarmup() {
    val v = vio ?: return
    val nowEl = android.os.SystemClock.elapsedRealtime()
    val settleMs = VIO_WARMUP_SETTLE_MS
    val alreadySettled = v.initialized && (
        v.warmupDone ||
            (v.initializedAtMs > 0L && (nowEl - v.initializedAtMs) >= settleMs)
        )
    if (alreadySettled) {
        v.warmupDone = true
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
        if (pendingScanStart) {
            pendingScanStart = false
            Log.i(TAG, "startWarmup: VIO already settled — launching $pendingCaptureStep immediately")
            launchPendingCaptureStep()
        }
        return
    }
    // Never restart/reset an active countdown ticker when the user taps Start again mid-warmup.
    if (warmupActive && warmupTicker != null && v.tracking) {
        Log.i(TAG, "startWarmup: countdown already active (init=${v.initialized}, pendingScan=$pendingScanStart)")
        return
    }
    warmupActive = true
    v.warmupDone = false
    if (!v.tracking) v.startTrackingSilent()
    val warmupStartMs = nowEl
    var initLockedAtMs = if (v.initialized) {
        v.initializedAtMs.takeIf { it > 0L } ?: nowEl
    } else 0L
    Log.i(TAG, "startWarmup: started (init=${v.initialized}, pendingScan=$pendingScanStart)")
    val tick = object : Runnable {
        override fun run() {
            if (!warmupActive || vio?.tracking != true) return
            val now = android.os.SystemClock.elapsedRealtime()
            val init = v.initialized
            if (init) {
                if (initLockedAtMs == 0L) {
                    initLockedAtMs = v.initializedAtMs.takeIf { it > 0L } ?: now
                }
                val settledMs = now - initLockedAtMs
                val remainMs = settleMs - settledMs
                if (remainMs > 0L) {
                    val maxSecs = (settleMs / 1000L).toInt().coerceAtLeast(1)
                    val secsLeft = ((remainMs + 999L) / 1000L).toInt().coerceIn(1, maxSecs)
                    banner("VIO WARM-UP (${secsLeft}s)\nMove the camera around gently to settle tracking")
                    main.postDelayed(this, 100)
                    return
                }
                v.warmupDone = true
                warmupActive = false
                if (pendingScanStart) {
                    pendingScanStart = false
                    banner("VIO READY\nStarting capture…")
                    Log.i(TAG, "startWarmup: settled — launching pending $pendingCaptureStep")
                    launchPendingCaptureStep()
                } else if (preScanVioActive) {
                    banner("PRE-SCAN VIO READY\nOrbit object to build 3D point memory, then tap Start scan")
                    syncVioPointsAndPreScanUi()
                } else {
                    banner("VIO TRACKING\nminimap movement is the tracking indicator")
                }
                main.postDelayed({ if (vio?.tracking == true && !captureActive) banner(null) }, 2500)
                return
            }
            initLockedAtMs = 0L
            val elapsedMs = now - warmupStartMs
            if (v.stereoSuperVinsRig != null) {
                val sObs = v.stereoObsCount
                when {
                    elapsedMs >= 3500L && sObs < 8 ->
                        banner("STEREO VIO FAILED\nLow stereo matches ($sObs) — check Stereo Rig calibration or lens")
                    elapsedMs >= 5000L ->
                        banner("STEREO VIO INIT FAILED\nHold steady on textured scene (stereo=$sObs)")
                    elapsedMs >= 1500L ->
                        banner("STEREO VIO INIT\nHold steady briefly, then move gently (stereo=$sObs)")
                    else ->
                        banner("STEREO VIO INIT\nInitializing Wide + Ultrawide stereo…")
                }
            } else {
                val ready = v.initReadyToMove()
                val line = when {
                    ready -> "Move & tilt the camera around smoothly (>10°)"
                    elapsedMs >= 1500L -> "Move & tilt the camera around gently"
                    else -> "Hold still 1 s, then move the camera around gently"
                }
                banner("VIO INIT\n" + line)
            }
            main.postDelayed(this, 100)
        }
    }
    warmupTicker?.let { main.removeCallbacks(it) }
    warmupTicker = tick
    main.postDelayed(tick, 100)
}

internal fun MainActivity.toggleVioPoints() {
    val v = vio ?: return
    v.spOverlay = !v.spOverlay
    status(if (v.spOverlay) "SuperPoint overlay on" else "SuperPoint overlay off")
}

/**
 * True while a laser capture session is open (Laser-Only or Fusion Pass 2 laser fill).
 * During active laser capture, the 3D orbit minimap is stopped completely to save GPU/CPU,
 * leaving only the lightweight 3.5 mm coarse persistent AR laser overlay when enabled.
 */
internal fun MainActivity.isLaserCaptureSessionOpen(): Boolean =
    photoDir != null && (lastCaptureKind == Step.LASER_ONLY || fusionPass == FusionPass.LASER_FILL)

internal fun MainActivity.setFusionPreviewVisible(visible: Boolean, reset: Boolean = false) {
    if (reset) {
        b.fusionPreviewView.clearPreview()
        lastIdleTrailPos = null
    }
    val laserCaptureOpen = isLaserCaptureSessionOpen()
    b.fusionPreviewView.minimapSuspended = laserCaptureOpen
    if (laserCaptureOpen) {
        fusionPreviewExpanded = false
    }
    if (visible) {
        lastFusionLayoutKey = ""
        b.overlay.hideMinimap = true
        b.fusionPreviewCard.visibility = View.VISIBLE
        b.fusionPreviewView.visibility = View.VISIBLE
        b.fusionPreviewView.requestRender()
        processor.fusionPreviewListener = { cap, live, pose, kf ->
            val capturing = photoDir != null || splatSession != null
            val laserPassLocking = autoBoxStage == AutoBoxStage.LASER_MARKING || preScanVioActive
            if (capturing) {
                b.fusionPreviewView.pushFrame(cap, live, pose, kf)
            } else if (pose != null) {
                // Idle 3D VIO/Tags minimap: show live camera frustum + pointing ray + 2.5 cm breadcrumb trail.
                // During Laser Box marking / Pre-Scan locking, also accumulate painted world laser sweeps
                // identically to active scanning so coverage is immediately visible in the 3D preview.
                val c = pose.cameraCentre()
                val prev = lastIdleTrailPos
                val movedEnough = prev == null || run {
                    val dx = c[0] - prev[0]; val dy = c[1] - prev[1]; val dz = c[2] - prev[2]
                    dx * dx + dy * dy + dz * dz >= 0.025 * 0.025
                }
                if (movedEnough) lastIdleTrailPos = c
                b.fusionPreviewView.pushFrame(if (laserPassLocking) cap else null, live, pose, movedEnough)
            }
        }
        applyFusionPreviewLayout()
    } else {
        lastFusionLayoutKey = ""
        processor.fusionPreviewListener = null
        fusionPreviewExpanded = false
        b.fusionPreviewView.visibility = View.GONE
        b.fusionPreviewCard.visibility = View.GONE
        b.overlay.avoidBottomRightPx = 0
        // Keep the legacy blue 2D Canvas minimap permanently hidden so it never flashes or pokes out.
        b.overlay.hideMinimap = true
    }
}

/**
 * Replaces the legacy 2D VIO minimap with the 3D FusionPreviewView whenever VIO or Tags are tracking.
 * During active laser capture, the 3D minimap is completely stopped: FusionPreviewView runs strictly
 * in lightweight coarse AR_OVERLAY mode when [arScanOverlayEnabled] is ON, or is fully detached when OFF.
 */
internal fun MainActivity.syncMinimapPreview() {
    val liveMeshOn = isLiveMeshReady && liveMesh.active
    val laserCaptureOpen = isLaserCaptureSessionOpen()
    b.fusionPreviewView.minimapSuspended = laserCaptureOpen
    if (laserCaptureOpen) {
        if (fusionPreviewExpanded) {
            fusionPreviewExpanded = false
            applyCleanChromeVisibility()
        }
        val wantArOnly = !liveMeshOn && arScanOverlayEnabled
        if (wantArOnly) {
            if (b.fusionPreviewCard.visibility != View.VISIBLE) {
                setFusionPreviewVisible(true, reset = false)
            } else {
                applyFusionPreviewLayout()
            }
        } else if (b.fusionPreviewCard.visibility == View.VISIBLE || processor.fusionPreviewListener != null) {
            setFusionPreviewVisible(false, reset = false)
        }
        return
    }
    val captureOpen = photoDir != null || splatSession != null
    val trackingLive = vio?.initialized == true || tagTracker.latest?.poseValid == true
    val wantVisible = !liveMeshOn && (captureOpen || trackingLive)
    if (wantVisible) {
        if (b.fusionPreviewCard.visibility != View.VISIBLE) {
            setFusionPreviewVisible(true, reset = !captureOpen)
        } else {
            applyFusionPreviewLayout()
        }
    } else if (b.fusionPreviewCard.visibility == View.VISIBLE) {
        setFusionPreviewVisible(false)
    }
}

internal fun MainActivity.resolvedFusionPreviewMode(): FusionPreviewView.ViewMode {
    if (isLaserCaptureSessionOpen()) return FusionPreviewView.ViewMode.AR_OVERLAY
    if (fusionPreviewExpanded) return FusionPreviewView.ViewMode.FULL_ORBIT
    val onCalib = readiness.isCalibStep(wizard.step)
    val onSplat = splatSession != null || wizard.step == Step.SPLAT
    if (arScanOverlayEnabled && !onCalib && !onSplat) {
        return FusionPreviewView.ViewMode.AR_OVERLAY
    }
    return FusionPreviewView.ViewMode.MINI_ORBIT
}

internal fun MainActivity.toggleArScanOverlay() {
    arScanOverlayEnabled = !arScanOverlayEnabled
    prefs().edit().putBoolean(PREF_AR_SCAN_OVERLAY, arScanOverlayEnabled).apply()
    if (arScanOverlayEnabled && fusionPreviewExpanded) {
        fusionPreviewExpanded = false
    }
    val laserCaptureOpen = isLaserCaptureSessionOpen()
    syncMinimapPreview()
    applyCleanChromeVisibility()
    if (b.fusionPreviewCard.visibility == View.VISIBLE) {
        applyFusionPreviewLayout()
        updateFusionPreviewBadge()
    }
    renderWizard()
    status(
        if (laserCaptureOpen) {
            if (arScanOverlayEnabled) "Coarse AR laser overlay ON" else "Coarse AR laser overlay OFF"
        } else {
            if (arScanOverlayEnabled) "Full-screen AR scan overlay ON" else "AR scan overlay OFF (3D minimap)"
        },
    )
}

internal fun MainActivity.toggleFusionPreviewExpanded() {
    if (isLaserCaptureSessionOpen()) return
    if (b.fusionPreviewCard.visibility != View.VISIBLE) return
    fusionPreviewExpanded = !fusionPreviewExpanded
    applyCleanChromeVisibility()
    applyFusionPreviewLayout()
    updateFusionPreviewBadge()
    renderWizard()
}

internal fun MainActivity.applyFusionPreviewLayout() {
    val dp = resources.displayMetrics.density
    val topHeaderH = b.topStatsAndStatusStack.height.takeIf { it > 0 }
        ?: if (!proHud) (70 * dp).roundToInt() else (28 * dp).roundToInt()
    val mode = resolvedFusionPreviewMode()
    val pfW = b.previewFrame.width
    val pfH = b.previewFrame.height
    val pfLeftNow = if (pfW > 0 && pfH > 0) b.cameraSplitContainer.left + b.previewFrame.left else 0
    val pfTopNow = if (pfW > 0 && pfH > 0) b.cameraSplitContainer.top + b.previewFrame.top else 0
    val stageW = b.previewStage.width
    val hasPhoto = photoDir != null
    val laserCaptureOpen = isLaserCaptureSessionOpen()
    val layoutKey = "${mode.ordinal}|$pfW|$pfH|$pfLeftNow|$pfTopNow|$topHeaderH|$stageW|$hasPhoto|$laserCaptureOpen"
    if (layoutKey == lastFusionLayoutKey) return
    lastFusionLayoutKey = layoutKey

    val lp = b.fusionPreviewCard.layoutParams as android.widget.FrameLayout.LayoutParams
    val badgeLp = b.fusionPreviewBadge.layoutParams as android.widget.FrameLayout.LayoutParams
    val expandLp = b.fusionPreviewExpandBtn.layoutParams as android.widget.FrameLayout.LayoutParams
    when (mode) {
        FusionPreviewView.ViewMode.AR_OVERLAY -> {
            val pfLeft: Int
            val pfTop: Int
            if (pfW > 0 && pfH > 0) {
                pfLeft = pfLeftNow
                pfTop = pfTopNow
                lp.width = pfW
                lp.height = pfH
                lp.gravity = android.view.Gravity.TOP or android.view.Gravity.START
                lp.setMargins(pfLeft, pfTop, 0, 0)
            } else {
                pfLeft = 0
                pfTop = 0
                lp.width = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
                lp.height = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
                lp.gravity = android.view.Gravity.FILL
                lp.setMargins(0, 0, 0, 0)
                lastFusionLayoutKey = ""
                b.previewFrame.post {
                    if (b.fusionPreviewCard.visibility == View.VISIBLE &&
                        resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY
                    ) {
                        applyFusionPreviewLayout()
                    }
                }
            }
            b.fusionPreviewCard.background = null
            b.fusionPreviewCard.setPadding(0, 0, 0, 0)
            val safeTop = (topHeaderH - pfTop).coerceAtLeast(0) + (6 * dp).roundToInt()
            val sidePad = (8 * dp).roundToInt()
            badgeLp.setMargins(sidePad, safeTop, sidePad, sidePad)
            expandLp.setMargins(sidePad, safeTop, sidePad, sidePad)
            b.fusionPreviewBadge.layoutParams = badgeLp
            b.fusionPreviewExpandBtn.layoutParams = expandLp
            b.fusionPreviewBadge.visibility = if (hasPhoto) View.VISIBLE else View.GONE
            // Hide 3D orbit minimap button during active laser capture so minimap cannot be opened.
            b.fusionPreviewExpandBtn.visibility = if (laserCaptureOpen) View.GONE else View.VISIBLE
            b.fusionPreviewExpandBtn.text = "3D ⤢"
            b.overlay.avoidBottomRightPx = 0
        }
        FusionPreviewView.ViewMode.FULL_ORBIT -> {
            lp.width = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
            lp.height = android.widget.FrameLayout.LayoutParams.MATCH_PARENT
            lp.gravity = android.view.Gravity.FILL
            lp.setMargins(0, topHeaderH, 0, 0)
            b.fusionPreviewCard.setBackgroundResource(R.drawable.bg_fusion_preview_card)
            val pad = (1 * dp).roundToInt().coerceAtLeast(1)
            b.fusionPreviewCard.setPadding(pad, pad, pad, pad)
            val bm = (5 * dp).roundToInt()
            val em = (4 * dp).roundToInt()
            badgeLp.setMargins(bm, bm, bm, bm)
            expandLp.setMargins(em, em, em, em)
            b.fusionPreviewBadge.layoutParams = badgeLp
            b.fusionPreviewExpandBtn.layoutParams = expandLp
            b.fusionPreviewBadge.visibility = View.VISIBLE
            b.fusionPreviewExpandBtn.visibility = View.VISIBLE
            b.fusionPreviewExpandBtn.text = "⤡"
            b.overlay.avoidBottomRightPx = 0
        }
        FusionPreviewView.ViewMode.MINI_ORBIT -> {
            val maxCard = (156 * dp).roundToInt()
            val minCard = (112 * dp).roundToInt()
            val sz = if (stageW > 0) {
                minOf(maxCard, (stageW * 0.34f).roundToInt().coerceAtLeast(minCard))
            } else {
                (142 * dp).roundToInt()
            }
            val m = (8 * dp).roundToInt()
            lp.width = sz
            lp.height = sz
            lp.gravity = android.view.Gravity.TOP or android.view.Gravity.END
            lp.setMargins(m, topHeaderH + (6 * dp).roundToInt(), m, m)
            b.fusionPreviewCard.setBackgroundResource(R.drawable.bg_fusion_preview_card)
            val pad = (1 * dp).roundToInt().coerceAtLeast(1)
            b.fusionPreviewCard.setPadding(pad, pad, pad, pad)
            val bm = (5 * dp).roundToInt()
            val em = (4 * dp).roundToInt()
            badgeLp.setMargins(bm, bm, bm, bm)
            expandLp.setMargins(em, em, em, em)
            b.fusionPreviewBadge.layoutParams = badgeLp
            b.fusionPreviewExpandBtn.layoutParams = expandLp
            b.fusionPreviewBadge.visibility = View.VISIBLE
            b.fusionPreviewExpandBtn.visibility = View.VISIBLE
            b.fusionPreviewExpandBtn.text = "⤢"
            b.overlay.avoidBottomRightPx = 0
        }
    }
    b.fusionPreviewCard.layoutParams = lp
    b.fusionPreviewView.setViewMode(mode)
}

internal fun MainActivity.updateFusionPreviewBadge() {
    syncMinimapPreview()
    if (b.fusionPreviewCard.visibility != View.VISIBLE) return
    val splat = splatSession
    if (splat != null) {
        val res = if (splat.lastWidth > 0) " · ${splat.lastWidth}×${splat.lastHeight}" else ""
        val countLabel = if (splat.secondarySavedCount > 0) {
            "${splat.primarySavedCount} pairs (${splat.savedCount} HD)"
        } else {
            "${splat.savedCount} photos"
        }
        b.fusionPreviewBadge.setIfChanged("$countLabel$res")
        return
    }
    if (photoDir == null) {
        val v = vio
        val label = when {
            tagTracker.mode == TagTracker.Mode.TAGS_ONLY -> "Tags 3D"
            tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS && v?.initialized == true ->
                "VIO+Tags · %.0f mm".format(Locale.US, v.traveledMeters() * 1000.0)
            v?.initialized == true ->
                "VIO 3D · %.0f mm".format(Locale.US, v.traveledMeters() * 1000.0)
            else -> "3D Pose"
        }
        b.fusionPreviewBadge.setIfChanged(label)
        return
    }
    val vox = b.fusionPreviewView.coarseVoxelCount
    val voxLabel = if (vox >= 1000) "%.1fk".format(Locale.US, vox / 1000f) else vox.toString()
    val fs = activeFusionPhotos ?: fusionStillSession
    val text = when {
        fs != null && fs.savedCount > 0 -> "$voxLabel vox · ${fs.savedCount} HD"
        else -> "$voxLabel vox"
    }
    val modeTag = if (resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY) " · AR" else ""
    if (resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY) {
        b.fusionPreviewBadge.visibility = View.VISIBLE
    }
    b.fusionPreviewBadge.setIfChanged("$text$modeTag")
}

internal fun MainActivity.startLiveMesh() {
    cancelPendingAutoBox(updateUi = false)
    setFusionPreviewVisible(false)
    if ((livePoseMode == LiveMeshController.PoseMode.VIO || livePoseMode == LiveMeshController.PoseMode.VIO_TAGS) &&
        vio?.initialized != true
    ) {
        val curVio = vio
        if (curVio == null || curVio.released) {
            ensureVio {
                if (!isFinishing && !isDestroyed && liveMesh.active) {
                    vio?.let { v ->
                        v.tracking = true
                        startWarmup()
                    }
                }
            }
        } else {
            curVio.tracking = true
            startWarmup()
        }
    }
    // Keep the GL surface hidden until the first mesh is ready so the live camera,
    // laser overlay, 3D minimap, and VIO INIT banner stay completely visible.
    b.liveMeshView.visibility = View.GONE
    b.liveMeshBar.visibility = View.VISIBLE
    b.liveMeshDistPill.visibility = View.VISIBLE
    liveMeshRangeGate.reset()
    updateLiveMeshButtons()
    liveMesh.nominalDepthM = (focusTargetMm()?.div(1000.0) ?: 0.50).coerceIn(0.25, 1.50)
    liveMesh.start(livePoseMode)
    syncSplatCameraMode()
    renderButtons()
}

internal fun MainActivity.stopLiveMesh() {
    liveMesh.stop()
    liveMeshRangeGate.reset()
    b.liveMeshView.visibility = View.GONE
    b.liveMeshBar.visibility = View.GONE
    b.liveMeshDistPill.visibility = View.GONE
    syncSplatCameraMode()
    renderButtons()
}

internal fun MainActivity.toggleLivePoseMode() {
    livePoseMode = when (livePoseMode) {
        LiveMeshController.PoseMode.VIO -> LiveMeshController.PoseMode.VIO_TAGS
        LiveMeshController.PoseMode.VIO_TAGS -> LiveMeshController.PoseMode.TAGS
        LiveMeshController.PoseMode.TAGS -> LiveMeshController.PoseMode.BOARD
        LiveMeshController.PoseMode.BOARD -> LiveMeshController.PoseMode.VIO
    }
    when (livePoseMode) {
        LiveMeshController.PoseMode.VIO_TAGS -> {
            tagTracker.mode = TagTracker.Mode.VIO_PLUS_TAGS
            processor.preferTagPose = false
            AppSettings.saveTagMode(this, TagTracker.Mode.VIO_PLUS_TAGS)
            if (liveMesh.active && vio?.initialized != true) {
                vio?.let { v ->
                    v.tracking = true
                    startWarmup()
                }
            }
        }
        LiveMeshController.PoseMode.TAGS -> {
            tagTracker.mode = TagTracker.Mode.TAGS_ONLY
            processor.preferTagPose = true
            AppSettings.saveTagMode(this, TagTracker.Mode.TAGS_ONLY)
        }
        LiveMeshController.PoseMode.VIO -> {
            tagTracker.mode = TagTracker.Mode.OFF
            processor.preferTagPose = false
            AppSettings.saveTagMode(this, TagTracker.Mode.OFF)
            if (liveMesh.active && vio?.initialized != true) {
                vio?.let { v ->
                    v.tracking = true
                    startWarmup()
                }
            }
        }
        LiveMeshController.PoseMode.BOARD -> {
            tagTracker.mode = TagTracker.Mode.OFF
            processor.preferTagPose = false
        }
    }
    syncVioLoopClosureForTagMode()
    liveMesh.setPoseMode(livePoseMode)
    syncSplatCameraMode()
    updateLiveMeshButtons()
    renderButtons()
    status("Live pose source: " + livePoseMode.label)
}

internal fun MainActivity.cycleLiveMeshShade() {
    val modes = LiveMeshView.ShadeMode.values()
    b.liveMeshView.shadeMode = modes[(b.liveMeshView.shadeMode.ordinal + 1) % modes.size]
    updateLiveMeshButtons()
}

internal fun MainActivity.toggleLiveMeshViewMode() {
    b.liveMeshView.viewMode = if (b.liveMeshView.viewMode == LiveMeshView.ViewMode.ORBIT) {
        LiveMeshView.ViewMode.AR_OVERLAY
    } else {
        LiveMeshView.ViewMode.ORBIT
    }
    updateLiveMeshButtons()
}

internal fun MainActivity.resetLiveMeshAndVioIfDiverged() {
    if (livePoseMode == LiveMeshController.PoseMode.TAGS || livePoseMode == LiveMeshController.PoseMode.VIO_TAGS) {
        tagTracker.reset()
    }
    if ((livePoseMode == LiveMeshController.PoseMode.VIO || livePoseMode == LiveMeshController.PoseMode.VIO_TAGS) &&
        (vio?.lastSpeedMps ?: 0.0) > 1.0
    ) {
        stopVio()
        ensureVio {
            vio?.let { v ->
                v.tracking = true
                startWarmup()
            }
        }
    }
    liveMesh.resetMap()
}

internal fun MainActivity.toggleLiveMeshAuto() {
    liveMesh.autoPatch = !liveMesh.autoPatch
    updateLiveMeshButtons()
}

internal fun MainActivity.toggleLiveMeshTsdf() {
    liveMesh.setMeshMode(!liveMesh.useTsdf)
    updateLiveMeshButtons()
}

internal fun MainActivity.toggleLiveMeshLaser() {
    val next = !laserEnabled()
    prefs().edit().putBoolean("laser_enabled", next).apply()
    applySettingsLive()
    updateLiveMeshButtons()
    renderButtons()
    status(if (next) "Laser detection ON" else "Laser detection OFF")
}

internal fun MainActivity.toggleLiveMeshSource() {
    val next = if (liveMesh.depthSource == LiveMeshController.DepthSource.MVS) {
        LiveMeshController.DepthSource.DA3
    } else {
        LiveMeshController.DepthSource.MVS
    }
    liveMesh.setDepthSource(next)
    updateLiveMeshButtons()
    status("Rough mesh source: " + next.label)
}

internal fun MainActivity.updateLiveMeshButtons() {
    val isDa3 = liveMesh.depthSource == LiveMeshController.DepthSource.DA3
    b.liveMeshLaserBtn.text = if (laserEnabled()) "Laser: ON" else "Laser: OFF"
    b.liveMeshSourceBtn.text = liveMesh.depthSource.label
    b.liveMeshPoseBtn.text = "Pose: " + livePoseMode.label
    b.liveMeshShadeBtn.text = b.liveMeshView.shadeMode.label
    b.liveMeshTsdfBtn.text = if (liveMesh.useTsdf) "TSDF" else "Patch"
    b.liveMeshTsdfBtn.visibility = if (isDa3) View.VISIBLE else View.GONE
    b.liveMeshViewBtn.text = b.liveMeshView.viewMode.label
    b.liveMeshAutoBtn.text = if (liveMesh.autoPatch) "Auto: ON" else "Auto: OFF"
    b.liveMeshAutoBtn.visibility = if (isDa3) View.VISIBLE else View.GONE
    b.liveMeshAddPatchBtn.visibility = if (isDa3) View.VISIBLE else View.GONE
}

internal fun MainActivity.saveLiveMesh() {
    b.liveMeshStatus.text = "Saving refined mesh PLY…"
    liveMesh.saveMeshPly { file, msg ->
        b.liveMeshStatus.text = msg
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        if (file != null) shareScan(file)
    }
}

/**
 * True when VIO must stay stopped across lifecycle resumes: during Full Rig Calibration
 * (which owns IMU + Stereo cameras exclusively, e.g. when returning from Settings) or on the
 * Done screen after a finished standalone Laser-Only or Splat-Only scan.
 */
internal fun MainActivity.shouldKeepVioStopped(): Boolean =
    fullRigCalibActive ||
        (!expert && readiness.isCalibStep(wizard.step) && !planeRefitMarksRequested) ||
        (!expert && wizard.step == Step.DONE && (lastCaptureKind == Step.LASER_ONLY || lastCaptureKind == Step.SPLAT || lastCaptureKind == Step.FUSION))

/**
 * Fully tears down VIO (SuperPoint/LightGlue NPU, Ceres, 480 Hz IMU, loop closer) once a
 * standalone Laser-Only or Splat-Only scan finishes so the Done screen uses zero VIO resources.
 * Starting any new scan automatically recreates & warms up a clean VIO instance via [ensureVio].
 */
internal fun MainActivity.stopVioAfterFinishedScan() {
    warmupActive = false
    pendingScanStart = false
    preScanVioActive = false
    processor.preScanVioActive = false
    processor.vioMemoryOverlay.clear()
    warmupTicker?.let { main.removeCallbacks(it) }
    warmupTicker = null
    registerStillSensor(false)
    banner(null)
    stopVio()
    syncVioPointsAndPreScanUi()
}

internal fun MainActivity.stopVio() {
    vioStartGen++
    vioStarting = false
    vioStartingPyrW = 0
    vioStartingWideCrop = null
    vioStartingUwCrop = null
    vioStartingLogicalSync = false
    vioCalibStamp = -1L
    preScanVioActive = false
    processor.preScanVioActive = false
    processor.vioMemoryOverlay.clear()
    val v = vio ?: return
    vio = null
    processor.vio = null
    b.overlay.vio = null
    processor.handler.post { v.release() }
}
