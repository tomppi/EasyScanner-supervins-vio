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
import com.rawmechatronics.easyscanner.MainActivity.Companion.PLY_MIME
import com.rawmechatronics.easyscanner.MainActivity.FusionPass
import com.rawmechatronics.easyscanner.MainActivity.Mode

internal fun MainActivity.saveAndShareStl(stlPath: String) = Thread {
    val file = File(stlPath)
    if (!file.isFile || file.length() <= 0L) {
        runOnUiThread {
            Toast.makeText(this, "STL file not found", Toast.LENGTH_LONG).show()
        }
        return@Thread
    }
    val values = ContentValues().apply {
        put(MediaStore.Downloads.DISPLAY_NAME, file.name)
        put(MediaStore.Downloads.MIME_TYPE, "model/stl")
        put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/" + SessionExport.DOWNLOADS_DIR)
        put(MediaStore.Downloads.IS_PENDING, 1)
    }
    var uri: Uri? = null
    try {
        uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("MediaStore refused the entry")
        contentResolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
        contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
    } catch (e: Exception) {
        Log.w(TAG, "copy STL to Downloads failed", e)
        uri?.let { contentResolver.delete(it, null, null) }
        uri = null
    }
    runOnUiThread {
        if (isFinishing || isDestroyed) return@runOnUiThread
        if (uri == null) {
            Toast.makeText(this, getString(R.string.scan_copy_failed), Toast.LENGTH_LONG).show()
            return@runOnUiThread
        }
        Toast.makeText(this, getString(R.string.scan_saved, "${SessionExport.DOWNLOADS_DIR}/${file.name}"), Toast.LENGTH_LONG).show()
        val send = Intent(Intent.ACTION_SEND)
            .setType("model/stl")
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, "Share STL Mesh"))
    }
}.start()

internal fun MainActivity.openCloudView(splatName: String) {
    val intent = Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.LaserCloudViewerActivity")
        .putExtra("file", splatName)
    runCatching { startActivity(intent) }.onFailure { e ->
        Toast.makeText(this, "Could not open CloudView: ${e.message}", Toast.LENGTH_LONG).show()
    }
}

internal fun MainActivity.openResultFile(file: File, isGaussianSplat: Boolean) {
    val intent = if (isGaussianSplat && file.extension.equals("ply", ignoreCase = true)) {
        Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.SplatViewerActivity")
            .putExtra("splat_path", file.absolutePath)
            .putExtra("splat_title", file.nameWithoutExtension)
    } else {
        Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.LaserCloudViewerActivity")
            .putExtra("path", file.absolutePath)
            .putExtra("title", file.nameWithoutExtension)
    }
    runCatching { startActivity(intent) }.onFailure { e ->
        Toast.makeText(this, "Could not open ${file.name}: ${e.message}", Toast.LENGTH_LONG).show()
    }
}

internal fun MainActivity.openPcMeshStudio(jobId: String, sessionDir: File?) {
    val stNow = settings ?: AppSettings.load(this)
    val intent = Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.PcMeshStudioActivity")
        .putExtra("pc_job_id", jobId)
        .putExtra("session_id", sessionDir?.name.orEmpty())
        .putExtra("pc_base_url", stNow.pcWorkerUrl)
        .apply { sessionDir?.let { putExtra("session_dir", it.absolutePath) } }
    runCatching { startActivity(intent) }.onFailure { e ->
        Toast.makeText(this, "Could not open Live Mesh Studio: ${e.message}", Toast.LENGTH_LONG).show()
    }
}

/**
 * Streams a saved scan session directory to the configured PC CUDA worker, tracks live
 * progress (`0..100%`) on the Done status card, and downloads the processed `.ply` / `.splat`
 * directly back to the phone (session folder + Scans & Splats library + Downloads).
 */
internal fun MainActivity.startPcOffload(dir: File, mode: String) {
    val stNow = settings ?: AppSettings.load(this)
    val cancel = AtomicBoolean(false)
    pcOffloadCancelFlag?.set(true)
    pcOffloadCancelFlag = cancel
    pcOffloadSessionDir = dir
    pcOffloadMode = mode
    pcOffloadResult = null
    exporting = dir
    doneProcessingActive = true
    doneProcessingFailed = false
    doneProgressPct = 1
    copyNote = "Connecting to PC GPU worker (${stNow.pcWorkerUrl})…"
    renderWizard()

    Thread({
        try {
            val res = PcOffloadClient.uploadAndProcessSession(
                ctx = applicationContext,
                sessionDir = dir,
                mode = mode,
                rawBaseUrl = stNow.pcWorkerUrl,
                wolUrl = stNow.pcWorkerWolUrl,
                wolMac = stNow.pcWorkerWolMac,
                cancelFlag = cancel,
            ) { pct, stageText ->
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && exporting == dir) {
                        doneProgressPct = pct
                        copyNote = stageText
                        renderWizard()
                    }
                }
            }
            ScanFlightLog.copyToSessionDir(dir)
            runOnUiThread {
                if (!isFinishing && !isDestroyed && exporting == dir) {
                    doneProcessingActive = false
                    doneProcessingFailed = false
                    doneProgressPct = 100
                    pcOffloadResult = res
                    val extras = listOfNotNull(res.meshFile?.name, res.objectFile?.name, res.objectMeshFile?.name)
                    val extraNote = if (extras.isNotEmpty()) " + ${extras.joinToString(" + ")}" else ""
                    val dlNote = res.downloadsRelativeDir?.let { "\nSaved to $it/${res.primaryFile.name}$extraNote" } ?: ""
                    copyNote = "PC GPU complete: ${res.primaryFile.name}$extraNote\n${res.summary}$dlNote"
                    renderWizard()
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "PC offload failed for ${dir.name}", t)
            ScanFlightLog.fail("PC_OFFLOAD", "PC offload failed (${dir.name}): ${t.message}")
            runOnUiThread {
                if (!isFinishing && !isDestroyed && exporting == dir) {
                    doneProcessingActive = false
                    doneProcessingFailed = true
                    doneProgressPct = -1
                    copyNote = "PC processing failed: ${t.message ?: t.javaClass.simpleName}\n" +
                        "Raw scan bundle is safely saved in ${dir.name}. Tap Send to PC to retry."
                    renderWizard()
                }
            }
        }
    }, "es-pc-offload").apply { isDaemon = true }.start()
}

internal fun MainActivity.discardScan() {
    AlertDialog.Builder(this)
        .setTitle(R.string.discard_title)
        .setMessage(R.string.discard_body)
        .setPositiveButton(R.string.act_discard) { _, _ ->
            val dir = photoDir
            Log.i(TAG, "discardScan: discarding ${dir?.name}")
            ScanFlightLog.act("SCAN", "User discarded scan ${dir?.name ?: "none"}")
            val fs = fusionStillSession
            if (fs != null) {
                discardedSessionDirs.add(fs.sessionDir.absolutePath)
                fs.paused = true
                fs.onStillFailed()
            }
            val af = activeFusionPhotos
            activeFusionPhotos = null
            if (af != null) {
                discardedSessionDirs.add(af.sessionDir.absolutePath)
                af.paused = true
                af.onStillFailed()
            }
            clearPreScanPhotos(deleteFiles = true)
            // cleared first, so closing the session writes no cloud just to delete it
            processor.command(Cmd.CLOUD_CLEAR)
            val recFlushed = endPhotos()
            if (!processor.targetTracker.isLocked) {
                // Discarding a scan clears its keyframes so the next scan starts clean.
                preScanVioActive = false
                preScanBaLockAttemptedForPass = false
                processor.preScanVioActive = false
                vio?.resetLoopMap()
                processor.vioMemoryOverlay.clear()
                syncVioPointsAndPreScanUi()
                Log.i(TAG, "discardScan: cleared VIO loop & point memory for fresh pre-scan")
            }
            processor.command(Cmd.PHOTOS_STOP) {
                dir?.let {
                    Thread({
                        recFlushed?.let { l -> runCatching { l.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
                        synchronized(stillWriteLock) {
                            it.deleteRecursively()
                            af?.sessionDir?.deleteRecursively()
                        }
                        if (fs != null) discardedSessionDirs.remove(fs.sessionDir.absolutePath)
                        if (af != null) discardedSessionDirs.remove(af.sessionDir.absolutePath)
                    }, "es-scan-discard").start()
                }
            }
            renderWizard()
        }
        .setNegativeButton(android.R.string.cancel, null)
        .show()
}

internal fun MainActivity.newScan() {
    processor.command(Cmd.CLOUD_CLEAR)
    copied = null
    exporting = null
    doneProcessingActive = false
    doneProcessingFailed = false
    doneProgressPct = -1
    pcOffloadResult = null
    pcOffloadSessionDir = null
    doneHapticFiredForDir = null
    donePrimaryAction = null
    doneSecActions.fill(null)
    laserOnlyExportResult = null
    fusionReadyDir = null
    splatFinishedDir = null
    wizard.newScan(currentReadiness(), returnTo = lastCaptureKind)
    resumeViewfinderAfterBackgroundWork()
    syncSplatCameraMode()
    renderWizard()
}

internal fun MainActivity.exportSession(dir: File, extraNote: String = "") = Thread {
    ScanFlightLog.act("EXPORT", "Copying session ${dir.name} to Downloads")
    ScanFlightLog.copyToSessionDir(dir)
    val res = runCatching { SessionExport.copyToDownloads(this, dir) }
    res.onSuccess {
        ScanFlightLog.ok("EXPORT", "Copied session ${dir.name} to Downloads (${it.files} files)")
    }.onFailure {
        ScanFlightLog.fail("EXPORT", "Copy session ${dir.name} to Downloads failed", it)
    }
    runOnUiThread {
        // a later Finish owns the Saved step now
        if (!isFinishing && !isDestroyed && exporting == dir) {
            doneProcessingActive = false
            doneProcessingFailed = res.isFailure
            copied = res.getOrNull()
            copyNote = res.fold(
                { savedText(it) + extraNote },
                // the core leaves no session behind when nothing was captured
                { if (dir.exists()) getString(R.string.done_failed, it.message, dir.absolutePath) + extraNote else getString(R.string.done_empty) },
            )
            renderWizard()
        }
        resumeViewfinderAfterBackgroundWork(dir)
    }
}.start()

internal fun MainActivity.savedText(c: SessionExport.Copied): String {
    val parts = listOfNotNull(
        SessionExport.SCAN_PLY.takeIf { it in c.names },
        "laser.ply".takeIf { it in c.names },
        if (c.photos > 0) resources.getQuantityString(R.plurals.photos, c.photos, c.photos) else null,
        "session.json".takeIf { it in c.names },
    )
    return getString(R.string.done_body, c.relativeDir, parts.joinToString(", "), c.files)
}

/** The core closed the session mid-scan; its files go to Download now, with a note. */
internal fun MainActivity.exportClosed(dir: File, waitLatch: java.util.concurrent.CountDownLatch? = null) = Thread {
    waitLatch?.let { runCatching { it.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
    if (!dir.exists()) return@Thread
    val res = runCatching { SessionExport.copyToDownloads(this, dir) }
    runOnUiThread {
        if (isFinishing || isDestroyed) return@runOnUiThread
        val why = messages.optString("photos", "")
        val note = res.fold({ getString(R.string.closed_saved, it.relativeDir) }, { getString(R.string.closed_kept, dir.name) })
        Toast.makeText(this, if (why.isEmpty()) note else "$note\n$why", Toast.LENGTH_LONG).show()
    }
}.start()

/** Sessions that never reached Download (the app was killed, or a scan from before): copy them on a yes. */
internal fun MainActivity.offerPending() {
    if (pendingOffered) return
    pendingOffered = true
    val root = File(getExternalFilesDir(null), "sessions")
    val open = photoDir
    Thread {
        val pending = SessionExport.pending(root, open)
        if (pending.isEmpty()) return@Thread
        val latest = pending.last()
        runOnUiThread {
            if (isFinishing || isDestroyed) return@runOnUiThread
            AlertDialog.Builder(this)
                .setTitle(R.string.pending_title)
                .setMessage(getString(R.string.pending_body, pending.size, latest.name, SessionExport.photoCount(latest)))
                .setPositiveButton(R.string.act_save_now) { _, _ -> copyPending(pending) }
                .setNegativeButton(R.string.act_later, null)
                .show()
        }
    }.start()
}

internal fun MainActivity.copyPending(dirs: List<File>) = Thread {
    val ok = dirs.count { runCatching { SessionExport.copyToDownloads(this, it) }.onFailure { e -> Log.w(TAG, "copy ${it.name}", e) }.isSuccess }
    runOnUiThread { Toast.makeText(this, getString(R.string.pending_saved, ok), Toast.LENGTH_LONG).show() }
}.start()

internal fun MainActivity.sharePly(uri: Uri) {
    val send = Intent(Intent.ACTION_SEND)
        .setType(PLY_MIME)
        .putExtra(Intent.EXTRA_STREAM, uri)
        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
    startActivity(Intent.createChooser(send, getString(R.string.share_scan)))
}

/** Hands the finished laser/fusion or high-res splat session to SplatProto for BA, MVS fusion, STL & 3DGS. */
internal fun MainActivity.postProcessSession(dir: File, splatOnly: Boolean = false) {
    val intent = Intent().setClassName(packageName, "com.tomppi.splatproto.PipelineActivity")
        .putExtra("com.tomppi.splatproto.EASYSCAN_SESSION", dir.absolutePath)
        .putExtra("com.tomppi.splatproto.SPLAT_ONLY", splatOnly)
    val savedMarkerMm = readSessionMarkerMm(dir)
    val markerMm = when {
        savedMarkerMm > 0.0 -> savedMarkerMm.roundToInt()
        isTagTrackerReady && tagTracker.enabled -> tagTracker.tagSizeMm.roundToInt()
        else -> 0
    }
    if (markerMm > 0) {
        intent.putExtra("com.tomppi.splatproto.MARKER_SIZE_MM", markerMm)
    }
    runCatching { startActivity(intent) }.onFailure { e ->
        Toast.makeText(this, "Post-process unavailable: ${e.message}", Toast.LENGTH_LONG).show()
    }
}

internal fun MainActivity.readSessionMarkerMm(dir: File): Double {
    for (name in listOf("splat_session.json", "meta.json")) {
        val f = File(dir, name)
        if (!f.isFile) continue
        val v = runCatching { JSONObject(f.readText()).optDouble("marker_size_mm", 0.0) }.getOrDefault(0.0)
        if (v.isFinite() && v > 0.0) return v
    }
    return 0.0
}

internal fun MainActivity.tagStatusSummary(): String {
    val snap = tagTracker.latest
    val sizeStr = String.format(Locale.US, "%.0f", tagTracker.tagSizeMm)
    if (tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS) {
        val vioReady = vio?.initialized == true
        if (!vioReady) {
            val seen = snap?.visibleTags ?: 0
            val vioState = if (vio?.tracking == true) "VIO init" else "VIO paused"
            return if (seen > 0) "VIO+Tags · $vioState · $seen tags seen" else "VIO+Tags · $vioState"
        }
        return when {
            snap == null -> "VIO+Tags · SuperVINS active"
            snap.isHybridLocked -> {
                val lens = if (snap.isUltrawide) " UW" else ""
                String.format(
                    Locale.US,
                    "VIO+Tags locked%s · %d vis / %d map · %.2f px",
                    lens, snap.visibleTags, snap.totalMappedTags, snap.reprojRmsPx,
                )
            }
            snap.totalMappedTags > 0 ->
                "VIO+Tags bridging · ${snap.visibleTags} vis / ${snap.totalMappedTags} map"
            snap.visibleTags > 0 ->
                "VIO+Tags · ${snap.visibleTags} tags seeding"
            else -> "VIO+Tags · SuperVINS active (0 tags)"
        }
    }
    return when {
        snap == null || snap.visibleTags == 0 ->
            "Tags ($sizeStr mm): aim at stickers"
        snap.poseValid -> {
            val lens = if (snap.isUltrawide) " UW" else ""
            String.format(
                Locale.US,
                "Tags locked%s · %d vis / %d map · %.2f px",
                lens, snap.visibleTags, snap.totalMappedTags, snap.reprojRmsPx,
            )
        }
        else -> "Tags: ${snap.visibleTags} seen · locking…"
    }
}

/** Sleek obsidian bottom sheet for SuperVINS VIO, Handheld VIO + 12 mm Tags, Turntable Tags Only, & A4 PDF printing. */
internal fun MainActivity.showTagModeDialog() {
    val sizeStr = String.format(Locale.US, "%.0f", tagTracker.tagSizeMm)
    val cur = tagTracker.mode
    val loopClosureOn = settings?.laserLoopClosure ?: AppSettings.load(this).laserLoopClosure

    val dp = resources.displayMetrics.density
    fun px(v: Float) = (v * dp).toInt()
    fun rounded(fill: Int, stroke: Int = 0, r: Float = 13f, sw: Float = 1f) =
        android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = r * dp
            setColor(fill)
            if (stroke != 0) setStroke((sw * dp).toInt().coerceAtLeast(1), stroke)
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
        setPadding(px(16f), px(10f), px(16f), px(20f))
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
            bottomMargin = px(12f)
        }
    }
    hdr.addView(TextView(this).apply {
        text = "Tracking & $sizeStr mm Tags"
        textSize = 16.5f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(Color.WHITE)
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

    fun addModeCard(title: String, sub: String, selected: Boolean, onClick: () -> Unit) {
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            background = rounded(
                if (selected) 0xFF1A2238.toInt() else 0xFF161B27.toInt(),
                if (selected) 0xFF6366F1.toInt() else 0x1AFFFFFF,
                r = 13f,
                sw = if (selected) 1.3f else 1f,
            )
            setPadding(px(14f), px(12f), px(14f), px(12f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = px(8f)
            }
            setOnClickListener {
                dlg.dismiss()
                onClick()
            }
        }
        val tc = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        tc.addView(TextView(this).apply {
            text = title
            textSize = 14f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
        })
        tc.addView(TextView(this).apply {
            text = sub
            textSize = 11.5f
            setTextColor(0xFF94A3B8.toInt())
        })
        card.addView(tc)
        if (selected) {
            card.addView(TextView(this).apply {
                text = "✓"
                textSize = 15f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFF818CF8.toInt())
            })
        }
        sheet.addView(card)
    }

    addModeCard("SuperVINS VIO", "Marker-free visual-inertial tracking (recommended)", cur == TagTracker.Mode.OFF) {
        if (cur != TagTracker.Mode.OFF && autoBoxStage != AutoBoxStage.IDLE) {
            cancelPendingAutoBox(updateUi = false)
        }
        tagTracker.mode = TagTracker.Mode.OFF
        processor.preferTagPose = false
        AppSettings.saveTagMode(this, TagTracker.Mode.OFF)
        syncVioLoopClosureForTagMode()
        if (livePoseMode == LiveMeshController.PoseMode.TAGS || livePoseMode == LiveMeshController.PoseMode.VIO_TAGS) {
            livePoseMode = LiveMeshController.PoseMode.VIO
            liveMesh.setPoseMode(livePoseMode)
            updateLiveMeshButtons()
        }
        updateScanBoxBar()
        renderWizard()
        status("Pose source: SuperVINS VIO")
    }

    addModeCard("VIO + $sizeStr mm Tags", "Handheld — fuse printed stickers with VIO for shiny parts", cur == TagTracker.Mode.VIO_PLUS_TAGS) {
        if (cur != TagTracker.Mode.VIO_PLUS_TAGS && autoBoxStage != AutoBoxStage.IDLE) {
            cancelPendingAutoBox(updateUi = false)
        }
        tagTracker.mode = TagTracker.Mode.VIO_PLUS_TAGS
        processor.preferTagPose = false
        AppSettings.saveTagMode(this, TagTracker.Mode.VIO_PLUS_TAGS)
        syncVioLoopClosureForTagMode()
        livePoseMode = LiveMeshController.PoseMode.VIO_TAGS
        liveMesh.setPoseMode(livePoseMode)
        updateLiveMeshButtons()
        if (vio?.tracking != true) toggleVioTracking()
        updateScanBoxBar()
        renderWizard()
        status("Pose source: Handheld VIO + $sizeStr mm Tags")
    }

    addModeCard("$sizeStr mm Tags Only (Turntable)", "Disable IMU — track solely from 3D sticker constellation", cur == TagTracker.Mode.TAGS_ONLY) {
        if (cur != TagTracker.Mode.TAGS_ONLY && autoBoxStage != AutoBoxStage.IDLE) {
            cancelPendingAutoBox(updateUi = false)
        }
        preScanVioActive = false
        preScanBaLockAttemptedForPass = false
        processor.preScanVioActive = false
        tagTracker.mode = TagTracker.Mode.TAGS_ONLY
        processor.preferTagPose = true
        AppSettings.saveTagMode(this, TagTracker.Mode.TAGS_ONLY)
        syncVioLoopClosureForTagMode()
        livePoseMode = LiveMeshController.PoseMode.TAGS
        liveMesh.setPoseMode(livePoseMode)
        updateLiveMeshButtons()
        syncVioPointsAndPreScanUi()
        updateScanBoxBar()
        renderWizard()
        status("Pose source: $sizeStr mm Tags Only (Turntable)")
    }

    val actionRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
            topMargin = px(6f)
        }
    }
    fun miniBtn(label: String, textCol: Int = 0xFF93C5FD.toInt(), onClick: () -> Unit): TextView = TextView(this).apply {
        text = label
        textSize = 12f
        setTypeface(null, android.graphics.Typeface.BOLD)
        setTextColor(textCol)
        gravity = Gravity.CENTER
        background = rounded(0x16FFFFFF, 0x22FFFFFF, r = 10f)
        setPadding(px(10f), px(10f), px(10f), px(10f))
        setOnClickListener {
            dlg.dismiss()
            onClick()
        }
    }
    actionRow.addView(miniBtn("Print $sizeStr mm PDF") {
        TagSheetExporter.saveAndShareA4Pdf(this, tagTracker.tagSizeMm)
    }.apply {
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(6f) }
    })
    if (cur != TagTracker.Mode.TAGS_ONLY) {
        actionRow.addView(miniBtn(if (vio?.tracking == true) "Stop VIO" else "Start VIO", 0xFFE2E8F0.toInt()) {
            toggleVioTracking()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        })
    } else {
        actionRow.addView(miniBtn("Reset Tag Map", 0xFFFDA4AF.toInt()) {
            tagTracker.reset()
            status("3D tag constellation map reset")
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        })
    }
    sheet.addView(actionRow)

    if (cur != TagTracker.Mode.OFF && cur != TagTracker.Mode.TAGS_ONLY) {
        sheet.addView(miniBtn("Reset 3D Tag Map", 0xFFFDA4AF.toInt()) {
            tagTracker.reset()
            status("3D tag constellation map reset")
        }.apply {
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(8f)
            }
        })
    }

    // Subtle footer toggle for experimental laser-strip ICP
    val icpRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        setPadding(px(4f), px(10f), px(2f), px(2f))
    }
    icpRow.addView(TextView(this).apply {
        text = "Offline laser-strip ICP (experimental)"
        textSize = 12f
        setTextColor(0xFF94A3B8.toInt())
        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
    })
    icpRow.addView(com.google.android.material.materialswitch.MaterialSwitch(this).apply {
        isChecked = loopClosureOn
        setOnCheckedChangeListener { _, next ->
            AppSettings.saveLaserLoopClosure(this@showTagModeDialog, next)
            settings = AppSettings.load(this@showTagModeDialog)
            syncTrackRoiQuotaToPipeline()
            status("Offline laser-strip ICP: ${if (next) "ON" else "OFF"}")
        }
    })
    sheet.addView(icpRow)

    dlg.setContentView(sheet)
    dlg.show()
    (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
}

// ── export and photo sessions ────────────────────────────────────────────

/**
 * Copy an exported scan to Download/EasyScanner (our own MediaStore entry needs no
 * storage permission) and offer it to other apps; the original stays in the app's files.
 */
internal fun MainActivity.shareScan(file: File) = Thread {
    val values = ContentValues().apply {
        put(MediaStore.Downloads.DISPLAY_NAME, file.name)
        put(MediaStore.Downloads.MIME_TYPE, PLY_MIME)
        put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS + "/" + SessionExport.DOWNLOADS_DIR)
        put(MediaStore.Downloads.IS_PENDING, 1)
    }
    var uri: Uri? = null
    try {
        uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
            ?: throw IOException("MediaStore refused the entry")
        contentResolver.openOutputStream(uri)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
        contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
    } catch (e: Exception) {
        Log.w(TAG, "copy to Downloads failed", e)
        uri?.let { contentResolver.delete(it, null, null) }
        uri = null
    }
    runOnUiThread {
        if (isFinishing || isDestroyed) return@runOnUiThread
        if (uri == null) {
            Toast.makeText(this, getString(R.string.scan_copy_failed), Toast.LENGTH_LONG).show()
            return@runOnUiThread
        }
        Toast.makeText(this, getString(R.string.scan_saved, "${SessionExport.DOWNLOADS_DIR}/${file.name}"), Toast.LENGTH_LONG).show()
        sharePly(uri)
    }
}.start()

/**
 * Open a photo session (orbiter-native's layout) under the app's files and,
 * with [photos], add the still stream to the camera; without, the session
 * only keeps the scan. [fresh]: a new scan (see `engine.rs` PhotosStartArg);
 * [onOpen] runs once the core has opened it.
 */
internal fun MainActivity.startPhotos(
    photos: Boolean = true,
    fresh: Boolean = false,
    imageEveryN: Int = 3,
    metaKind: String? = null,
    onOpen: () -> Unit = {},
) {
    cancelPendingAutoBox(updateUi = false)
    val inf = info ?: return
    if (photos && inf.stillSizes.isEmpty()) {
        onError(getString(R.string.photos_unavailable))
        return
    }
    val now = Date()
    val id = SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(now)
    val utc = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
        .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(now)
    val root = File(getExternalFilesDir(null), "sessions")
    // the core refuses an existing directory: a second start within the same second gets a suffix
    val dir = generateSequence(1) { it + 1 }.map { File(root, if (it == 1) id else "$id-$it") }.first { !it.exists() }
    photoDir = dir
    scanOpening = true
    val serial = ++photoSerial
    if (photos) camera.setStills(inf.stillSizes)
    val arg = JSONObject().put("dir", dir.absolutePath).put("session_id", dir.name)
        .put("started_utc", utc).put("serial", serial).put("photos", photos).put("fresh", fresh)
    Log.i(TAG, "startPhotos: opening ${dir.name} (serial=$serial photos=$photos fresh=$fresh metaKind=$metaKind)")
    processor.command(Cmd.PHOTOS_START, arg.toString()) { msg ->
        Log.i(TAG, "PHOTOS_START(serial=$serial, curSerial=$photoSerial, dir=${photoDir?.name}) -> $msg")
        if (photoSerial == serial) scanOpening = false
        renderStatus()
        // engine.rs open_photos: anything else is a refusal
        if (msg.startsWith("photos on")) {
            if (photoSerial == serial && photoDir != null) {
                startHybridRecorder(dir, imageEveryN = imageEveryN, metaKind = metaKind)
                onOpen()
            }
        } else if (photoSerial == serial && photoDir != null) {
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            endPhotos()
        }
    }
    renderButtons()
}

internal fun MainActivity.stopPhotos() {
    processor.command(Cmd.PHOTOS_STOP) { msg ->
        renderStatus()
        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
    }
    endPhotos()
}

/** Forget the session on this side and give the camera its still stream back. */
internal fun MainActivity.endPhotos(): java.util.concurrent.CountDownLatch? {
    Log.i(TAG, "endPhotos(dir=${photoDir?.name}, recActive=${processor.recordingActive}, scanOn=$scanOn)")
    userPausedScan = false
    rangePausedByApp = false
    scanOpening = false
    processor.recordingActive = false
    processor.stereoAccumulateSeedCloud = false
    val recFlushed = stopHybridRecorder()
    fusionStillSession = null
    fusionPass = FusionPass.PHOTOS
    if (splatSession == null) clearActiveSplatCapturePipeline()
    setFusionPreviewVisible(false)
    photoDir = null
    camera.setStills(emptyList())
    syncSplatCameraMode()
    syncScanPreviewStreaming()
    renderButtons()
    return recFlushed
}

/** Record the scanner's IMU, VIO and laser streams into the same session as its photographs. */
internal fun MainActivity.startHybridRecorder(dir: File, imageEveryN: Int = 3, metaKind: String? = null) {
    stopHybridRecorder()
    val stNow = settings ?: AppSettings.load(this)
    val kind = metaKind ?: if (imageEveryN == 0) "laser_only_scan" else "hybrid_scan"
    val activeMarkerMm = if (isTagTrackerReady && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
    val activeTrackMode = if (isTagTrackerReady) tagTracker.mode.prefValue else "off"
    // Skip encoding/writing heavy laser_img/fNNNNN.jpg on PC-offload scans (default workflow) since
    // PC CUDA reconstruction uses live .q8 quality sidecars + 960x720 geometry (prefer_cnn_laser=false);
    // TrackerRecorder still writes tiny laser_img/info.json unconditionally for rolling-shutter src_h.
    val recordLaserImgJpegs = stNow.laserCnnPostProcess && !stNow.pcWorkerAutoSend
    val metaObj = JSONObject()
        .put("kind", kind)
        .put("recorded_by", "easyscanner")
        .put("session", dir.name)
        .put("tracking_mode", activeTrackMode)
        .put("laser_color", stNow.laserColor)
        .put("live_cnn", false)
        .put("cnn_post_process", stNow.laserCnnPostProcess)
        .put("laser_img_jpegs", recordLaserImgJpegs)
    if (activeMarkerMm > 0.0) metaObj.put("marker_size_mm", activeMarkerMm)
    if (processor.refFocusDiopters.isFinite() && processor.refFocusDiopters > 0.05f) {
        metaObj.put("ref_focus_d", processor.refFocusDiopters.toDouble())
    }
    if (processor.wideFocalLengthMm.isFinite() && processor.wideFocalLengthMm > 1.0f) {
        metaObj.put("focal_length_mm", processor.wideFocalLengthMm.toDouble())
    }
    val meta = metaObj.toString(2)
    val laserImgEveryN = if (recordLaserImgJpegs) 1 else 0
    val rec = TrackerRecorder(
        this, meta, gateOnScan = false, recordFrames = true,
        imageEveryN = imageEveryN, targetDir = dir, laserImgEveryN = laserImgEveryN,
    )
    runCatching {
        rec.start()
        hybridRecorder = rec
        processor.trackerRecorder = rec
        writeHybridManifest(dir, kind)
        persistScanRoiAsync(dir)
    }.onFailure { Log.w(TAG, "hybrid recorder start failed", it) }
}

/**
 * Asynchronously saves the locked 3D scan box (`scan_box.json`), pre-scan table heightmap
 * (`pre_scan_table.json`), and visual-hull rough mesh (`rough_mesh.ply`) into a newly started
 * Fusion, Laser-Only, or Splat session directory without blocking the UI thread.
 */
internal fun MainActivity.persistScanRoiAsync(dir: File) {
    val rm = if (processor.targetTracker.isLocked) processor.targetTracker.roughMesh else null
    val anchor = if (processor.targetTracker.isLocked) (processor.targetTracker.anchor ?: rm?.anchor) else null
    val tableSurface = processor.preScanTableSurface
    if (anchor == null && rm == null && tableSurface == null) return
    Thread(
        {
            if (!dir.isDirectory) return@Thread
            if (anchor != null) {
                runCatching {
                    val json = anchor.toJson().toString(2)
                    val tmp = File(dir, ".scan_box.json.tmp")
                    tmp.writeText(json)
                    val dst = File(dir, "scan_box.json")
                    if (dir.isDirectory && !tmp.renameTo(dst)) {
                        dst.writeText(json)
                        tmp.delete()
                    }
                }.onFailure { Log.w(TAG, "Failed to write scan_box.json", it) }
            }
            if (tableSurface != null) {
                runCatching {
                    tableSurface.saveToFile(File(dir, PreScanTableSurface.FILE_NAME))
                }.onFailure { Log.w(TAG, "Failed to write ${PreScanTableSurface.FILE_NAME}", it) }
            }
            if (rm != null) {
                runCatching {
                    val tmp = File(dir, ".rough_mesh.ply.tmp")
                    val ok = RoughMeshBuilder.writeRoughMeshPly(rm, tmp)
                    val dst = File(dir, "rough_mesh.ply")
                    if (ok && dir.isDirectory) {
                        if (!tmp.renameTo(dst)) {
                            tmp.copyTo(dst, overwrite = true)
                            tmp.delete()
                        }
                    } else {
                        tmp.delete()
                    }
                }.onFailure { Log.w(TAG, "Failed to write rough_mesh.ply", it) }
            }
        },
        "es-roi-persist",
    ).start()
}

/**
 * Bind the already-existing streams of a hybrid session in one manifest
 * (docs/UNIFIED_CAPTURE_SESSION.md). The photo session and the tracker
 * recorder write the data; this file only names the frames, conventions,
 * calibration provenance and the join rules, so a consumer never has to
 * guess which pose frame or timestamp it is holding.
 */
internal fun MainActivity.writeHybridManifest(dir: File, kind: String = "hybrid_scan") {
    try {
        val now = Date()
        val utc = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }.format(now)
        val version = runCatching {
            packageManager.getPackageInfo(packageName, 0).versionName
        }.getOrNull() ?: "?"
        val stNow = settings ?: AppSettings.load(this)
        val chainName = when {
            vio?.stereoSuperVinsRig != null || (stereoRig != null && stNow.stereoSuperVins) ->
                "kalibr_imucam_chain_stereo.yaml"
            vio?.stereoVioCamera != null || (stereoRig != null && stNow.stereoUwVio) ->
                "kalibr_imucam_chain_uw.yaml"
            else -> "kalibr_imucam_chain.yaml"
        }
        val chain = File(filesDir, "openvins-config/$chainName").takeIf { it.exists() }
            ?: File(filesDir, "openvins-config/kalibr_imucam_chain.yaml")
        val chainRel = "files/openvins-config/${chain.name}"
        val profile = if (chain.exists()) {
            "${chain.name}/${chain.length()}/${chain.lastModified()}"
        } else ""

        val isBoardSession = expert || captureBoard
        val poseFrame = when {
            isBoardSession -> "board"
            isTagTrackerReady && tagTracker.mode == TagTracker.Mode.TAGS_ONLY -> "tags_only"
            isTagTrackerReady && tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS -> "vio_tags"
            else -> "vio"
        }
        val isHdFusion = kind == "fusion_hd_scan"
        val isLaserOnly = kind == "laser_only_scan"
        val frameObj = when (poseFrame) {
            "board" -> JSONObject()
                .put("name", "board")
                .put("origin", "board centre")
                .put("axes", "+x width, +y up printed face, +z out of printed face")
                .put("units", "mm")
            "tags_only" -> JSONObject()
                .put("name", "tags_only")
                .put("origin", "anchor 12mm ArUco tag")
                .put("axes", "right-handed metres")
                .put("units", "m")
            else -> JSONObject()
                .put("name", poseFrame)
                .put("origin", "SuperVINS VIO world origin")
                .put("axes", "gravity-aligned +Z up")
                .put("units", "m")
        }
        val keyframesDir = when {
            isHdFusion -> "splat_photos"
            isLaserOnly -> ""
            else -> "photos"
        }
        val keyframesJsonl = when {
            isHdFusion -> SplatCaptureSession.MANIFEST_NAME
            isLaserOnly -> ""
            else -> "photos.jsonl"
        }
        val keyframePoseConv = if (poseFrame == "board") "board->camera" else "world->camera"

        val aw = analysisSize?.width ?: 640
        val ah = analysisSize?.height ?: 480
        val o = JSONObject()
            .put("schema", "easyscanner.hybrid_session.v1")
            .put("session_id", dir.name)
            .put("kind", kind)
            .put("created_utc", utc)
            .put("app", JSONObject().put("easyscan", version).put("core", "native"))
            .put("frame", frameObj)
            .put("analysis", JSONObject()
                .put("frames", "frames.csv")
                .put("imu", "imu.csv")
                .put("corners", "corners.csv")
                .put("width", aw)
                .put("height", ah)
                .put("timebase", "sensor_boottime_ns")
                .put("board_pose_column", "pose16")
                .put("vio_pose_column", "vio_pose16")
                .put("board_pose_convention", "board->camera (camera_point = R * board_point + t)")
                .put("vio_pose_convention", "world->camera (row-major, metres)"))
            .put("keyframes", JSONObject()
                .put("jsonl", keyframesJsonl)
                .put("dir", keyframesDir)
                .put("pose_frame", poseFrame)
                .put("pose_convention", keyframePoseConv)
                .put("timestamp_field", "sensor_timestamp_ns")
                .put("laser_field", "laser_on"))
            .put("laser", JSONObject()
                .put("dir", "laser")
                .put("filename", "f%05d.f32")
                .put("index", "frames.csv frame column")
                .put("layout", "float32 x,y,z per point")
                .put("frame", "analysis camera")
                .put("units", "mm"))
            .put("calibration", JSONObject()
                .put("camera_model", "files/live_intrinsics.json")
                .put("imucam_chain", chainRel)
                .put("laser_plane", if (processor.usingCalibratedPlane) "files/laser_plane.json" else "files/auto_laser_plane.json")
                .put("profile_id", profile))
            .put("mapping", JSONObject()
                .put("still_to_analysis", "nearest frames.csv row by |sensor_timestamp_ns - ts_ns| <= 50 ms")
                .put("analysis_to_laser", "laser/f{frame:05d}.f32; zero points means no laser in that frame")
                .put("laser_to_board", "apply that row's pose16: p_board = R^T (p_cam - t); do not use vio_pose16")
                .put("laser_to_vio", "apply inverted vio_pose16 only when the session is marker-free"))
        File(dir, "hybrid.json").writeText(o.toString(2))
    } catch (e: Throwable) {
        Log.w(TAG, "hybrid manifest write failed", e)
    }
}

internal fun MainActivity.stopHybridRecorder(): java.util.concurrent.CountDownLatch? {
    processor.recordingActive = false
    rangePausedByApp = false
    val rec = hybridRecorder ?: return null
    hybridRecorder = null
    if (processor.trackerRecorder === rec) processor.trackerRecorder = null
    val done = java.util.concurrent.CountDownLatch(1)
    Thread({
        try {
            runCatching { rec.stop() }
        } finally {
            done.countDown()
        }
    }, "es-hybrid-stop").start()
    return done
}
