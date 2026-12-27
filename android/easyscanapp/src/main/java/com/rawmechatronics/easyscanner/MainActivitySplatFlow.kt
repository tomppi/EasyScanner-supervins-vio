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
import com.rawmechatronics.easyscanner.MainActivity.Companion.TAG
import com.rawmechatronics.easyscanner.MainActivity.Companion.VIO_WARMUP_SETTLE_MS
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Mode

// ── High-resolution Splat-Only capture ───────────────────────────────────

internal fun MainActivity.toggleSplatCapture() {
    if (preScanBaLocking) return
    cancelPendingAutoBox(updateUi = false)
    val cur = splatSession
    if (cur != null) {
        cur.paused = !cur.paused
        if (cur.paused) {
            cur.onStillFailed()
            splatLuckyBurst.cancel()
        } else {
            // Re-attach still stream / Lucky 60Hz hook & photometry lock in case Activity paused/resumed mid-session.
            val inf = info
            val lucky = useLuckyFrameForSplat(inf)
            if (!lucky && inf != null) {
                val sizes = selectedSplatStillSizes(inf)
                if (sizes.isNotEmpty()) camera.setStills(sizes)
            }
            if (splatLockPhotometryPref() && !camera.splatPhotometryLocked) {
                camera.lockSplatPhotometry(
                    maxShutterNs = splatMaxShutterUsPref() * 1000L,
                    lockFocus = splatLockFocusPref(),
                ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
            }
            attachSplatCaptureHooks(cur, isFusionPass1 = false)
            triggerManualSplatSnap(cur)
        }
        renderWizard()
        return
    }
    // Pure Tags-Only (Turntable) mode skips VIO warmup; Hybrid VIO + Tags warms up SuperVINS AND fuses tags.
    // Preserve any active 12 mm tag constellation if a Rough Mesh / 3D Box is already locked in it!
    val keepTagMap = processor.targetTracker.isLocked
    if (tagTracker.mode == TagTracker.Mode.TAGS_ONLY) {
        if (!keepTagMap) tagTracker.reset()
        startSplatCapture()
        return
    }
    if (tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS && !keepTagMap) {
        tagTracker.reset()
    }
    // Auto-start SuperVINS VIO so Splat photos get metric motion-triggered capture & VIO-seeded SfM
    // (re-create VIO if stopped after a prior finished scan).
    val curVio = vio
    if (curVio == null || curVio.released) {
        pendingCaptureStep = Step.SPLAT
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
        pendingCaptureStep = Step.SPLAT
        pendingScanStart = true
        if (!curVio.tracking) toggleVioTracking() else startWarmup()
        status("Warm up SuperVINS first: hold still, then move gently")
        return
    }
    startSplatCapture()
}

internal fun MainActivity.splatStillResolutionPref(): String =
    prefs().getString("splat_still_resolution", "lucky") ?: "lucky"

internal fun MainActivity.splatMaxPhotosPref(): Int =
    prefs().getInt("splat_max_photos", SplatCaptureSession.DEFAULT_MAX_PHOTOS).coerceIn(40, 300)

internal fun MainActivity.splatLockPhotometryPref(): Boolean =
    prefs().getBoolean("splat_lock_photometry", true)

internal fun MainActivity.splatMaxShutterUsPref(): Long =
    prefs().getLong("splat_max_shutter_us", CameraController.DEFAULT_SPLAT_MAX_SHUTTER_NS / 1000L)

internal fun MainActivity.splatLockFocusPref(): Boolean =
    prefs().getBoolean("splat_lock_focus", false)

internal fun MainActivity.splatSpacingDegPref(): Double =
    prefs().getFloat("splat_spacing_deg", SplatCaptureSession.DEFAULT_MIN_ROT_DEG.toFloat())
        .toDouble()
        .coerceIn(6.0, 20.0)

/**
 * True when Splat Capture v2 should extract sharp "Lucky Frames" directly from the 60 Hz Wide
 * YUV stream (zero session rebuild, zero HDR shifts, zero shutter lag). Automatically falls
 * back to HD JPEG stills if the user picked a resolution above the active analysis stream.
 */
internal fun MainActivity.useLuckyFrameForSplat(inf: CameraInfo?): Boolean {
    val pref = splatStillResolutionPref()
    if (pref != "lucky") return false
    val sz = analysisSize ?: inf?.analysisSizes?.firstOrNull() ?: return false
    return maxOf(sz.width, sz.height) >= 1280
}

internal fun MainActivity.selectedSplatStillSizes(inf: CameraInfo): List<android.util.Size> {
    val pref = splatStillResolutionPref()
    val key = if (pref == "lucky") "auto" else pref
    return CameraController.pickSplatStillSizes(inf, maxLongSide = 2048, preferredKey = key)
}

internal fun MainActivity.wideFocalPxForWidth(widthPx: Int): Double {
    val g = info?.guess
    if (g != null && g.width > 10.0 && g.fx > 10.0 && widthPx > 0) {
        return g.fx * (widthPx.toDouble() / g.width)
    }
    return widthPx.coerceAtLeast(640) * 0.72
}

internal fun MainActivity.estimateSplatTargetDepthM(
    session: SplatCaptureSession,
    pose: RigidPose?,
    focusDiopters: Float,
): Double {
    val boxAnchor = processor.targetTracker.anchor
    if (boxAnchor != null) {
        session.dome.setTargetCenter(doubleArrayOf(boxAnchor.wx, boxAnchor.wy, boxAnchor.wz))
    }
    val dDome = session.dome.distanceToTargetM(pose)
    if (dDome.isFinite() && dDome > 0.08) return dDome
    if (focusDiopters.isFinite() && focusDiopters > 0.25f) {
        return (1.0 / focusDiopters.toDouble()).coerceIn(0.15, 3.0)
    }
    return 0.50
}

internal fun MainActivity.clearActiveSplatCapturePipeline() {
    splatLuckyBurst.cancel()
    splatPendingManualStill.set(false)
    processor.splatAutoCaptureHook = null
    processor.splatLiveImageHook = null
    b.overlay.splatDomeGuide = null
    camera.clearSplatPhotometryLock()
}

internal fun MainActivity.remeterActiveSplatPhotometry() {
    camera.remeterSplatPhotometry(
        maxShutterNs = splatMaxShutterUsPref() * 1000L,
        lockFocus = splatLockFocusPref(),
    ) { label ->
        main.post {
            if (!isFinishing && !isDestroyed) {
                Toast.makeText(this, label, Toast.LENGTH_SHORT).show()
                renderWizard()
            }
        }
    }
    renderWizard()
}

/** Sleek obsidian bottom sheet for Splat Capture v2 Setup. */
internal fun MainActivity.showSplatCaptureSetupDialog() {
    cancelPendingAutoBox(updateUi = false)
    val inf = info ?: return
    val dp = resources.displayMetrics.density
    fun px(v: Float) = (v * dp).toInt()
    fun rounded(fill: Int, stroke: Int = 0, r: Float = 12f, sw: Float = 1f) =
        android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = r * dp
            setColor(fill)
            if (stroke != 0) setStroke((sw * dp).toInt().coerceAtLeast(1), stroke)
        }

    val yuvSz = analysisSize ?: inf.analysisSizes.firstOrNull()
    val luckyLabel = if (yuvSz != null) "Lucky 60Hz (${yuvSz.width}×${yuvSz.height})" else "Lucky 60Hz (zero-lag)"
    val autoSize = CameraController.pickSplatStillSizes(inf, maxLongSide = 2048).firstOrNull()
    val autoLabel = if (autoSize != null) "HD Still Auto (${autoSize.width}×${autoSize.height})" else "HD Still Auto (≤2048)"
    val sizes = inf.stillSizes.distinctBy { it.width to it.height }
    val resKeys = ArrayList<String>(sizes.size + 2).apply {
        add("lucky"); add("auto"); sizes.forEach { add("${it.width}x${it.height}") }
    }
    val resLabels = ArrayList<String>(sizes.size + 2).apply {
        add(luckyLabel); add(autoLabel)
        sizes.forEach { sz -> add(String.format(Locale.US, "HD %d×%d (%.1f MP)", sz.width, sz.height, sz.width * sz.height / 1e6)) }
    }
    var selResIdx = resKeys.indexOf(splatStillResolutionPref()).takeIf { it >= 0 } ?: 0

    val budgetValues = listOf(80, 120, 160, 240)
    var selBudgetIdx = budgetValues.indexOfFirst { it == splatMaxPhotosPref() }.takeIf { it >= 0 } ?: 1

    val spacingValues = listOf(8f, 10f, 14f)
    val spacingLabels = listOf("8° Tight", "10° Bal", "14° Wide")
    var selSpacingIdx = spacingValues.indices.minByOrNull { kotlin.math.abs(spacingValues[it] - splatSpacingDegPref().toFloat()) } ?: 1

    val shutterValuesUs = listOf(4_000L, 8_000L, 10_000L, 0L)
    val shutterLabels = listOf("1/250s", "1/125s", "1/100s", "Auto")
    var selShutterIdx = shutterValuesUs.indexOfFirst { it == splatMaxShutterUsPref() }.takeIf { it >= 0 } ?: 1

    var lockPhoto = splatLockPhotometryPref()
    var lockFocus = splatLockFocusPref()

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
    val hdr = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            bottomMargin = px(10f)
        }
    }
    hdr.addView(TextView(this).apply {
        text = "Splat Capture Setup"
        textSize = 16.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    })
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

    fun addHeading(t: String) {
        content.addView(TextView(this).apply {
            text = t.uppercase(Locale.US)
            textSize = 10.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            letterSpacing = 0.08f
            setTextColor(0xFF64748B.toInt())
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(12f)
                bottomMargin = px(6f)
            }
        })
    }

    fun addChipRow(labels: List<String>, getIdx: () -> Int, setIdx: (Int) -> Unit) {
        val row = LinearLayout(this).apply { orientation = LinearLayout.HORIZONTAL }
        val views = ArrayList<TextView>()
        fun paint() {
            val cur = getIdx()
            views.forEachIndexed { idx, tv ->
                val on = idx == cur
                tv.background = rounded(if (on) 0xFF6366F1.toInt() else 0xFF161B27.toInt(), if (on) 0xFF818CF8.toInt() else 0x1AFFFFFF, r = 10f)
                tv.setTextColor(if (on) Color.WHITE else 0xFF94A3B8.toInt())
                tv.setTypeface(null, if (on) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
            }
        }
        labels.forEachIndexed { idx, lbl ->
            val tv = TextView(this).apply {
                text = lbl
                textSize = 12f
                gravity = Gravity.CENTER
                setPadding(px(6f), px(10f), px(6f), px(10f))
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                    if (idx > 0) marginStart = px(6f)
                }
                setOnClickListener { setIdx(idx); paint() }
            }
            views += tv
            row.addView(tv)
        }
        paint()
        content.addView(row)
    }

    // Capture Resolution row (cycles / opens crisp obsidian list)
    addHeading("Capture Mode & Resolution")
    val resValTv = TextView(this).apply {
        text = resLabels[selResIdx]
        textSize = 13.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    }
    val resCard = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        background = rounded(0xFF161B27.toInt(), 0x24FFFFFF, r = 12f)
        setPadding(px(14f), px(12f), px(14f), px(12f))
        setOnClickListener {
            AlertDialog.Builder(this@showSplatCaptureSetupDialog)
                .setTitle("Capture Mode & Resolution")
                .setSingleChoiceItems(resLabels.toTypedArray(), selResIdx) { d, w ->
                    selResIdx = w
                    resValTv.text = resLabels[w]
                    d.dismiss()
                }
                .show()
        }
    }
    resCard.addView(resValTv)
    resCard.addView(TextView(this).apply { text = "Change ▾"; textSize = 12f; setTypeface(null, android.graphics.Typeface.BOLD); setTextColor(0xFF93C5FD.toInt()) })
    content.addView(resCard)

    addHeading("Photo Budget")
    addChipRow(budgetValues.map { "$it" }, { selBudgetIdx }, { selBudgetIdx = it })

    addHeading("Orbit Angular Spacing")
    addChipRow(spacingLabels, { selSpacingIdx }, { selSpacingIdx = it })

    addHeading("Shutter Speed Cap")
    addChipRow(shutterLabels, { selShutterIdx }, { selShutterIdx = it })

    addHeading("Photometric & Focus Lock")
    val swCard = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
        setPadding(px(14f), px(6f), px(14f), px(6f))
    }
    fun addSw(label: String, checked: Boolean, onChange: (Boolean) -> Unit) {
        val r = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, px(6f), 0, px(6f))
        }
        r.addView(TextView(this).apply {
            text = label
            textSize = 13f
            setTextColor(0xFFE2E8F0.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(8f) }
        })
        r.addView(com.google.android.material.materialswitch.MaterialSwitch(this).apply {
            isChecked = checked
            setOnCheckedChangeListener { _, c -> onChange(c) }
        })
        swCard.addView(r)
    }
    addSw("Lock AE + AWB on start (constant brightness)", lockPhoto) { lockPhoto = it }
    swCard.addView(View(this).apply {
        setBackgroundColor(0x14FFFFFF)
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(1f).coerceAtLeast(1))
    })
    addSw("Lock focus distance on start (zero breathing)", lockFocus) { lockFocus = it }
    content.addView(swCard)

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
            prefs().edit()
                .putString("splat_still_resolution", resKeys[selResIdx.coerceIn(0, resKeys.lastIndex)])
                .putInt("splat_max_photos", budgetValues[selBudgetIdx.coerceIn(0, budgetValues.lastIndex)])
                .putFloat("splat_spacing_deg", spacingValues[selSpacingIdx.coerceIn(0, spacingValues.lastIndex)])
                .putBoolean("splat_lock_photometry", lockPhoto)
                .putLong("splat_max_shutter_us", shutterValuesUs[selShutterIdx.coerceIn(0, shutterValuesUs.lastIndex)])
                .putBoolean("splat_lock_focus", lockFocus)
                .apply()
            renderWizard()
            dlg.dismiss()
        }
    })

    dlg.setContentView(sheet)
    dlg.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
    dlg.show()
    (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
}

internal fun MainActivity.startSplatCapture() {
    if (preScanBaLocking) return
    if (liveMesh.active) stopLiveMesh()
    cancelPendingAutoBox(updateUi = false)
    val inf = info ?: return
    val lucky = useLuckyFrameForSplat(inf)
    val stillSizes = if (lucky) emptyList() else selectedSplatStillSizes(inf)
    if (!lucky && stillSizes.isEmpty()) {
        Toast.makeText(this, getString(R.string.photos_unavailable), Toast.LENGTH_LONG).show()
        return
    }
    // Preserve memorized VIO landmarks & loop keyframes if a Rough Mesh / 3D Scan Box is locked
    // OR the user performed a Pre-Scan VIO pass before tapping Start Splat.
    // Run Pre-Scan BA Lock BEFORE creating the session directory so no empty dir is left behind.
    val keepPreScan = VioRunner.shouldPreservePreScanMemory(
        targetBoxLocked = processor.targetTracker.isLocked,
        loopAnchorCount = vio?.loopAnchorCount ?: 0,
        preScanVioActive = preScanVioActive,
        hasPreScanPhotos = false,
        baLocked = vio?.localMapBaLocked == true,
    )
    val vSplat = vio
    if (keepPreScan &&
        vSplat != null && !vSplat.released && vSplat.tracking && vSplat.initialized &&
        !vSplat.localMapBaLocked && !preScanBaLockAttemptedForPass && vSplat.loopAnchorCount >= 6
    ) {
        preScanBaLockAttemptedForPass = true
        runPreScanBaLockAsync { res ->
            if (isFinishing || isDestroyed || splatSession != null) return@runPreScanBaLockAsync
            if (res != null && res.accepted) {
                startSplatCapture()
            } else {
                // Strict zero-fallback: never silently start an unlocked Splat scan when Pre-Scan BA Lock failed.
                preScanBaLockAttemptedForPass = false
            }
        }
        return
    }
    val id = "splat-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date())
    val root = File(getExternalFilesDir(null), "sessions")
    val dir = generateSequence(1) { it + 1 }.map { File(root, if (it == 1) id else "$id-$it") }.first { !it.exists() }
    dir.mkdirs()
    persistScanRoiAsync(dir)

    val session = SplatCaptureSession(dir, maxPhotos = splatMaxPhotosPref())
    processor.targetTracker.anchor?.let { a -> session.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
    splatSession = session
    if (!keepPreScan) {
        vio?.resetLoopMap()
    } else {
        val v = vio
        Log.i(
            TAG,
            "Preserving pre-scan VIO context on Splat start: " +
                "boxLocked=${processor.targetTracker.isLocked} " +
                "baLocked=${v?.localMapBaLocked == true} baKfs=${v?.baLockedKfCount ?: 0} " +
                "kfs=${v?.loopAnchorCount ?: 0} loops=${v?.loopClosureCount ?: 0}",
        )
    }
    preScanVioActive = false
    preScanBaLockAttemptedForPass = false
    processor.preScanVioActive = false
    syncVioPointsAndPreScanUi()
    lastCaptureKind = Step.SPLAT
    splatFinishedDir = null
    if (stereoRig != null && stereoDepth.enabled) {
        stereoDepth.resetSeedCloud()
        processor.stereoAccumulateSeedCloud = true
    }
    camera.forceAutofocus = shouldForceSplatAutofocus(inSplat = true) && !splatLockFocusPref()
    settings?.let { camera.applySettings(effectiveCameraSettings(it)) }
    if (!lucky && stillSizes.isNotEmpty()) {
        camera.setStills(stillSizes)
    }
    if (splatLockPhotometryPref()) {
        camera.lockSplatPhotometry(
            maxShutterNs = splatMaxShutterUsPref() * 1000L,
            lockFocus = splatLockFocusPref(),
        ) { label ->
            main.post {
                if (!isFinishing && !isDestroyed) {
                    status(label)
                    renderWizard()
                }
            }
        }
    }
    setFusionPreviewVisible(true, reset = true)
    b.overlay.splatDomeGuide = session.dome.snapshot()

    attachSplatCaptureHooks(session, isFusionPass1 = false)
    renderWizard()
}

internal fun MainActivity.attachSplatCaptureHooks(session: SplatCaptureSession, isFusionPass1: Boolean) {
    splatLuckyBurst.cancel()
    processor.splatAutoCaptureHook = null
    val lucky = useLuckyFrameForSplat(info)
    val spacingDeg = splatSpacingDegPref()

    processor.splatLiveImageHook = { img, pose, pose16, omegaCam, skewNs, focusD ->
        val active = if (isFusionPass1) {
            if (fusionStillSession === session && fusionPass == FusionPass.PHOTOS && processor.recordingActive && !rangePausedByApp) {
                session
            } else null
        } else {
            if (splatSession === session) session else null
        }
        if (active != null) {
            val nowMs = android.os.SystemClock.elapsedRealtime()
            val expNs = camera.splatLockedExposureNs.takeIf { camera.splatPhotometryLocked && it > 0L }
                ?: camera.wideExposureNs
            val isoNow = camera.splatLockedIso.takeIf { camera.splatPhotometryLocked && it > 0 }
                ?: camera.wideIso
            val targetDistM = estimateSplatTargetDepthM(active, pose, focusD)
            val smearPx = SplatLuckyFrameSelector.computePixelSmearPx(
                speedMS = processor.lastVioSpeedMS,
                omegaDegS = processor.lastVioOmegaDegS,
                exposureNs = expNs,
                focalPx = wideFocalPxForWidth(img.width),
                sceneDepthM = targetDistM,
            )
            val settled = camera.focusSettled
            // Keep 3-ring Dome HUD & telemetry live on every frame.
            active.dome.updateFromPose(pose, recordShot = false, focusDiopters = focusD)
            val telem = buildString {
                if (camera.splatPhotometryLocked && expNs > 0L) {
                    val denom = (1_000_000_000.0 / expNs).toInt().coerceAtLeast(1)
                    append("1/${denom}s ISO$isoNow")
                } else if (!settled) {
                    append("AF settling…")
                } else {
                    append(if (lucky) "60Hz" else "HD")
                }
                if (smearPx.isFinite()) {
                    append(String.format(Locale.US, " · %.1fpx", smearPx))
                }
                if (active.rejectedBlurryCount > 0) {
                    append(" · -${active.rejectedBlurryCount}blur")
                }
            }
            active.dome.setTelemetry(telem)
            if (!isFusionPass1 && active === splatSession) {
                b.overlay.splatDomeGuide = active.dome.snapshot()
            } else if (b.overlay.splatDomeGuide != null && splatSession == null) {
                b.overlay.splatDomeGuide = null
            }

            if (lucky) {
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
                        aeLocked = camera.splatPhotometryLocked,
                        pixelSmearPx = smearPx,
                        focusSettled = settled,
                    )
                    if (winner != null) {
                        encodeAndRecordLuckyFrame(active, winner)
                    } else if (wasArmed && !splatLuckyBurst.armed) {
                        // Burst expired without a settled/low-smear frame — release in-flight lock so next clean frame retries.
                        active.onStillFailed()
                    }
                }
            } else {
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
                    camera.captureStill()
                }
            }
        }
    }
}

internal fun MainActivity.encodeAndRecordLuckyFrame(session: SplatCaptureSession, frame: SplatLuckyBurst.SelectedFrame) {
    runCatching {
        splatLuckyExecutor.execute {
            if (session !== splatSession && session !== fusionStillSession && session !== preScanPhotoSession) return@execute
            if (session.sessionDir.absolutePath in discardedSessionDirs) return@execute
            try {
                val jpeg = SplatLuckyFrameSelector.encodeNv21ToJpeg(frame.nv21, frame.width, frame.height, quality = 95)
                val physId = stereoRig?.widePhysicalId ?: info?.id
                val still = Still(
                    jpeg = jpeg,
                    timestampNs = frame.timestampNs,
                    width = frame.width,
                    height = frame.height,
                    rollingShutterSkewNs = frame.rollingShutterSkewNs,
                    cameraIndex = 0,
                    physicalId = physId,
                    rigGroup = -1,
                    exposureNs = frame.exposureNs,
                    iso = frame.iso,
                    focusDiopters = frame.focusDiopters,
                    sharpness = frame.sharpness,
                    pixelSmearPx = frame.pixelSmearPx,
                    aeLocked = frame.aeLocked,
                    captureSource = "lucky_yuv",
                )
                recordSplatOrFusionStill(
                    activeStill = session,
                    rawStill = still,
                    overridePose16 = frame.pose16,
                    overrideOmega = frame.omegaCam,
                    isManual = frame.isManual,
                )
            } catch (t: Throwable) {
                Log.w(TAG, "Lucky-frame JPEG encode failed", t)
                session.onStillFailed()
            }
        }
    }.onFailure {
        session.onStillFailed()
    }
}

internal fun MainActivity.triggerManualSplatSnap(session: SplatCaptureSession) {
    val nowMs = android.os.SystemClock.elapsedRealtime()
    if (!session.markManualTrigger(nowMs)) return
    if (useLuckyFrameForSplat(info)) {
        if (!splatLuckyBurst.arm(nowMs, manual = true)) {
            session.onStillFailed()
        }
    } else {
        splatPendingManualStill.set(true)
        camera.captureStill()
    }
}

internal fun MainActivity.snapSplatPhoto() {
    val s = splatSession ?: return
    triggerManualSplatSnap(s)
}

internal fun MainActivity.finishSplatScan() {
    val s = splatSession ?: return
    splatSession = null
    clearActiveSplatCapturePipeline()
    processor.stereoAccumulateSeedCloud = false
    setFusionPreviewVisible(false)
    syncMinimapPreview()
    camera.setStills(emptyList())

    val camId = info?.id ?: "0"
    val stNow = settings ?: AppSettings.load(this)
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
    val hasSeedCloud = stereoDepth.seedCloudSize() > 0
    val rigBaselineMm = stereoRig?.baselineMm
    val savedFilesDir = filesDir
    val focusModelSnap = processor.focusIntrinsicsModel

    // Standalone Splat-Only scan is finished — tear down VIO immediately to free NPU/CPU/IMU resources.
    stopVioAfterFinishedScan()

    lastCaptureKind = Step.SPLAT
    exporting = s.sessionDir
    doneProcessingActive = true
    doneProcessingFailed = false
    doneProgressPct = 1
    pcOffloadResult = null
    pcOffloadSessionDir = s.sessionDir
    pcOffloadMode = "splat"
    doneHapticFiredForDir = null
    splatFinishedDir = null
    splatFinishedCount = s.savedCount
    splatFinishedResolution = if (s.lastWidth > 0) "${s.lastWidth}×${s.lastHeight}" else "high-res"
    freezeViewfinderForBackgroundWork(s.sessionDir)
    copyNote = "Saving Splat bundle (${s.savedCount} photos) for PC CUDA training…"
    wizard.finished()
    renderWizard()

    // Move heavy disk/PLY/manifest I/O and VIO loop-closure polishing off the Main UI thread (P1-03).
    Thread(
        {
            try {
                val seedPts = if (hasSeedCloud) {
                    runCatching { stereoDepth.exportSeedCloudPly(File(s.sessionDir, "stereo_init.ply")) }.getOrDefault(0)
                } else 0
                val liveIntr = runCatching {
                    val f = File(savedFilesDir, "live_intrinsics.json")
                    if (f.isFile) f.readText() else null
                }.getOrNull()
                runCatching {
                    val fcFile = File(savedFilesDir, FocusIntrinsicsModel.FILE_NAME)
                    if (fcFile.isFile) fcFile.copyTo(File(s.sessionDir, FocusIntrinsicsModel.FILE_NAME), overwrite = true)
                }
                val camSpecs = buildSplatCameraSpecs(s, liveIntr)
                runCatching {
                    s.writeManifest(
                        camId,
                        liveIntr,
                        markerSizeMm = activeMarkerMm,
                        trackingMode = activeTrackMode,
                        cameras = camSpecs,
                        focusModel = focusModelSnap,
                    )
                }.onFailure { Log.w(TAG, "splat manifest write failed", it) }

                // Save lossless BA snapshot for PC CUDA Global BA + gsplat 3DGS training (zero on-phone BA!).
                val baSnapSaved = if (globalBaSnap != 0L) {
                    VioRunner.saveGlobalBaSnapshotAndFree(globalBaSnap, File(s.sessionDir, "ba_snapshot.bin"))
                } else false
                if (vioTrace != null && vioTrace.isNotEmpty()) {
                    runCatching { File(s.sessionDir, VioLoopTrajectoryPolisher.TRACE_FILE).writeBytes(vioTrace) }
                }
                runCatching {
                    val jobJson = JSONObject()
                        .put("session_id", s.sessionDir.name)
                        .put("mode", "splat")
                        .put("wide_to_vio_td_shift_sec", wideToVioTdShiftSec)
                        .put("has_ba_snapshot", baSnapSaved)
                        .put("photo_count", s.savedCount)
                    File(s.sessionDir, PcOffloadClient.JOB_META_FILE).writeText(jobJson.toString(2))
                }
                ScanFlightLog.copyToSessionDir(s.sessionDir)

                val finalCount = s.savedCount
                val finalResolution = if (s.lastWidth > 0) "${s.lastWidth}×${s.lastHeight}" else "high-res"
                val stereoSummary = buildString {
                    if (s.secondarySavedCount > 0 && rigBaselineMm != null) {
                        append(" (${s.primarySavedCount} Wide + ${s.secondarySavedCount} Ultrawide · %.1f mm baseline)".format(
                            Locale.US, rigBaselineMm,
                        ))
                    }
                    val domeCov = s.dome.coveredCount()
                    if (domeCov > 0) append(" · Dome $domeCov/${SplatDomeTracker.TOTAL_CELLS}")
                    if (seedPts > 0) append(" · ${seedPts} metric seed pts")
                }

                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == s.sessionDir) {
                        splatFinishedDir = s.sessionDir
                        splatFinishedCount = finalCount
                        splatFinishedResolution = finalResolution
                        pcOffloadSessionDir = s.sessionDir
                        pcOffloadMode = "splat"
                        if (stNow.pcWorkerAutoSend) {
                            startPcOffload(s.sessionDir, "splat")
                        } else {
                            doneProcessingActive = false
                            doneProcessingFailed = false
                            doneProgressPct = -1
                            copyNote = "Saved $finalCount high-res photos ($finalResolution)$stereoSummary in ${s.sessionDir.name}.\n" +
                                "Tap Send to PC to run CUDA Global BA + 3DGS Splat training and download .ply / .splat."
                            renderWizard()
                        }
                    }
                    resumeViewfinderAfterBackgroundWork(s.sessionDir)
                }
            } catch (t: Throwable) {
                Log.e(TAG, "finishSplatScan background failure", t)
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == s.sessionDir) {
                        doneProcessingActive = false
                        doneProcessingFailed = true
                        splatFinishedDir = s.sessionDir
                        copyNote = "Splat save failed: ${t.message ?: t.javaClass.simpleName}"
                        renderWizard()
                    }
                    resumeViewfinderAfterBackgroundWork(s.sessionDir)
                }
            }
        },
        "es-splat-finish",
    ).start()
}

/** Builds multi-camera manifest metadata (Wide + Ultrawide with factory baseline) for Parallax rig import. */
internal fun MainActivity.buildSplatCameraSpecs(
    session: SplatCaptureSession,
    liveIntrJson: String?,
): List<SplatCaptureSession.CameraSpec> {
    val rig = stereoRig
    val wideSpec = run {
        val liveObj = liveIntrJson?.let { runCatching { JSONObject(it) }.getOrNull() }
        val lw = liveObj?.optInt("width", 0) ?: 0
        val lh = liveObj?.optInt("height", 0) ?: 0
        val lfx = liveObj?.optDouble("fx", 0.0) ?: 0.0
        val lfy = liveObj?.optDouble("fy", 0.0) ?: 0.0
        if (lw > 0 && lh > 0 && lfx > 0.0 && lfy > 0.0) {
            val da = liveObj?.optJSONArray("dist")
            val dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 }
            SplatCaptureSession.CameraSpec(
                index = 0,
                label = rig?.let { "Wide (${it.widePhysicalId})" } ?: "Wide",
                cameraId = rig?.logicalCameraId ?: (info?.id ?: "0"),
                physicalId = rig?.widePhysicalId,
                width = lw, height = lh,
                fx = lfx, fy = lfy,
                cx = liveObj!!.optDouble("cx", lw * 0.5),
                cy = liveObj.optDouble("cy", lh * 0.5),
                dist = dist,
                calibrated = liveObj.optBoolean("calibrated", true),
                lensPosition = rig?.wideLensPosRef,
            )
        } else {
            val g = rig?.wideInfo?.guess ?: return emptyList()
            SplatCaptureSession.CameraSpec(
                index = 0,
                label = "Wide (${rig.widePhysicalId})",
                cameraId = rig.logicalCameraId,
                physicalId = rig.widePhysicalId,
                width = g.width.roundToInt(), height = g.height.roundToInt(),
                fx = g.fx, fy = g.fy, cx = g.cx, cy = g.cy,
                dist = g.dist,
                calibrated = true,
                lensPosition = rig.wideLensPosRef,
            )
        }
    }
    // Always include cam0 even in single-camera / Lucky 60 Hz mode so per-image focus-breathing
    // fx/fy/cx/cy from wide_focus_curve.json are written into splat_session.json.
    if (rig == null || session.secondarySavedCount <= 0) return listOf(wideSpec)
    val uwG = rig.uwInfo.guess ?: return listOf(wideSpec)
    val uwSpec = SplatCaptureSession.CameraSpec(
        index = 1,
        label = "Ultrawide (${rig.uwPhysicalId})",
        cameraId = rig.logicalCameraId,
        physicalId = rig.uwPhysicalId,
        width = uwG.width.roundToInt(), height = uwG.height.roundToInt(),
        fx = uwG.fx, fy = uwG.fy, cx = uwG.cx, cy = uwG.cy,
        dist = uwG.dist,
        calibrated = true,
        lensPosition = rig.uwLensPosRef,
    )
    return listOf(wideSpec, uwSpec)
}

internal fun MainActivity.discardSplatScan() {
    val s = splatSession ?: return
    AlertDialog.Builder(this)
        .setTitle(R.string.discard_title)
        .setMessage("Delete ${s.savedCount} captured high-res Splat photos?")
        .setPositiveButton(R.string.act_discard) { _, _ ->
            val dirToDelete = s.sessionDir
            discardedSessionDirs.add(dirToDelete.absolutePath)
            s.paused = true
            s.onStillFailed()
            splatSession = null
            clearActiveSplatCapturePipeline()
            setFusionPreviewVisible(false)
            camera.setStills(emptyList())
            Thread({
                synchronized(stillWriteLock) {
                    dirToDelete.deleteRecursively()
                }
                discardedSessionDirs.remove(dirToDelete.absolutePath)
            }, "es-splat-discard").start()
            renderWizard()
        }
        .setNegativeButton(android.R.string.cancel, null)
        .show()
}

internal fun MainActivity.exportSplatSessionToPc(dir: File) {
    copyNote = "Copying high-res photos to Download/EasyScanner/${dir.name}…"
    renderWizard()
    Thread {
        val res = runCatching { SessionExport.copyToDownloads(this, dir) }
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            res.onSuccess { c ->
                copyNote = "Exported ${c.files} files to Download/${c.relativeDir}/.\n" +
                    "Connect over USB to import splat_photos/ into Postshot, COLMAP, Brush, Nerfstudio, or RealityCapture."
                Toast.makeText(this, "Saved to Download/${c.relativeDir}", Toast.LENGTH_LONG).show()
            }.onFailure { err ->
                copyNote = "Export to Download failed (${err.message}). Photos stay in ${dir.absolutePath}."
                Toast.makeText(this, copyNote, Toast.LENGTH_LONG).show()
            }
            renderWizard()
        }
    }.start()
}
