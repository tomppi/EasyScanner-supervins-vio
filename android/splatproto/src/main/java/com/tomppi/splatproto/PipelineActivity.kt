package com.tomppi.splatproto

import android.content.ContentValues
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Shadow
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.io.IOException
import java.util.Locale

/**
 * Focused post-processing screen for EasyScanner captures:
 * U2Net NPU masking -> Parallax SfM + BA + Dense MVS -> unified All-in-One Fusion
 * (Combined masked Laser + Dense MVS Cross3DGS training + Triple-Authority TSDF STL meshing).
 *
 * Launched for a specific raw capture (`EXTRA_EASYSCAN_SESSION`) or an already-imported scan
 * (`EXTRA_SCAN_DIR` + `EXTRA_ACTION` = `redo` | `fuse_train` | `fuse` | `train` | `export_pc`).
 */
class PipelineActivity : ComponentActivity() {

    private data class State(
        val phase: String = "working", // maskPrompt | masking | reconstructing | ready | training | done | error
        val scanKind: ScanKind = ScanKind.FUSED,
        val status: String = "Preparing scan…",
        val progress: Float = 0f,
        val detail: String = "",
        val ply: String? = null,
        val hasMasks: Boolean = false,
        val fusedStl: String? = null,
        val fusedCloudPly: String? = null,
        val fusedCloudSplat: String? = null,
        val laserOnlyPly: String? = null,
    )

    private val state = MutableStateFlow(State())
    private val debugLock = Any()
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main)

    @Volatile private var hasRoot: Boolean? = null
    private var settings = PipelineSettings()
    private val showSettings = mutableStateOf(false)
    private val maskPoints = mutableStateOf<List<Pair<Float, Float>>>(emptyList())
    private val maskNegatives = mutableStateOf<List<Pair<Float, Float>>>(emptyList())
    private val seedMask = mutableStateOf<File?>(null)
    private val maskPreview = mutableStateOf<Bitmap?>(null)
    private var maskFirstFrame by mutableStateOf<ImageBitmap?>(null)
    private var lastScan: Scan? = null
    private var scanDir: File? = null
    @Volatile private var autoRunResplatAfterRecon = false
    @Volatile private var autoFuseCloudAfterRecon = false

    private fun scanHasMasks(dir: File?): Boolean =
        dir != null && File(dir, "masks").listFiles { f -> f.isFile && f.name.endsWith(".png", true) }?.isNotEmpty() == true

    /**
     * Resolves the newest editable fused cloud `.ply` for [scan], preferring any cropped copy
     * (`fused-<scan>-cropped*.ply`) saved from SplatViewerActivity over the raw `fused-<scan>.ply`.
     */
    private fun latestEditableFusedPly(scan: Scan): File? {
        val splatsDir = File(filesDir, "splats")
        val prefix = "fused-${scan.name}"
        val altPrefix = "${scan.name}-fused-cloud"
        val cropped = splatsDir.listFiles { f ->
            f.isFile && f.length() > 32L && f.name.endsWith(".ply", true) &&
                (f.name.startsWith("$prefix-cropped") || f.name.startsWith("$altPrefix-cropped"))
        }?.maxByOrNull { it.lastModified() }
        if (cropped != null) return cropped
        val libraryCopy = File(splatsDir, "$prefix.ply").takeIf { it.isFile && it.length() > 32L }
        if (libraryCopy != null) return libraryCopy
        return File(scan.dir, "exports/fused-cloud.ply").takeIf { it.isFile && it.length() > 32L }
    }

    override fun onResume() {
        super.onResume()
        val scan = lastScan ?: return
        if (state.value.scanKind != ScanKind.FUSED) return
        val phase = state.value.phase
        if (phase != "done" && phase != "ready") return
        val latest = latestEditableFusedPly(scan) ?: return
        if (latest.absolutePath != state.value.fusedCloudPly) {
            val isCropped = latest.name.contains("-cropped")
            state.value = state.value.copy(
                fusedCloudPly = latest.absolutePath,
                status = if (isCropped) "Cropped cloud ready (${latest.name})" else state.value.status,
                detail = if (isCropped) {
                    "Press Build STL to mesh your edited cloud (${latest.name})"
                } else state.value.detail,
            )
        }
    }

    private fun hasTrioSlicerPlate(): Boolean =
        packageManager.resolveActivity(Intent().setClassName(packageName, "com.tomppi.enderslicer.MainActivity"), 0) != null

    private fun dbg(message: String) {
        try {
            synchronized(debugLock) {
                File(filesDir, "debug.log").appendText(
                    "[${System.currentTimeMillis()}] $message\n",
                )
            }
        } catch (_: Throwable) {
        }
    }

    private fun checkRoot(onResult: (Boolean) -> Unit) {
        hasRoot?.let { onResult(it); return }
        scope.launch(Dispatchers.IO) {
            val ok = runCatching {
                val p = ProcessBuilder("su", "-c", "id").redirectErrorStream(true).start()
                val out = p.inputStream.bufferedReader().readText()
                p.waitFor() == 0 && out.contains("uid=0")
            }.getOrDefault(false)
            if (ok) hasRoot = true
            withContext(Dispatchers.Main) { onResult(ok) }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        settings = PipelineSettings.load(this)
        val incomingMarkerMm = intent?.getIntExtra(EXTRA_MARKER_SIZE_MM, 0) ?: 0
        if (incomingMarkerMm > 0) {
            Settings.setMarkerSizeMm(this, incomingMarkerMm)
            settings = settings.copy(sfmMarkerMm = incomingMarkerMm.toFloat())
            settings.save(this)
        }
        BuildConfigCompat.versionName = runCatching {
            packageManager.getPackageInfo(packageName, 0).versionName
        }.getOrNull() ?: "?"
        verifyNativeLibraries()

        val incomingSession = intent?.getStringExtra(EXTRA_EASYSCAN_SESSION)
            ?.let { File(it) }
            ?.takeIf {
                it.isDirectory && (
                    File(it, "splat_session.json").isFile ||
                        File(it, "frames.csv").isFile ||
                        File(it, "session.json").isFile
                    )
            }
                val incomingScanDir = intent?.getStringExtra(EXTRA_SCAN_DIR)
            ?.let { File(it) }
            ?.takeIf { it.isDirectory }
        val action = intent?.getStringExtra(EXTRA_ACTION) ?: ACTION_REDO
        val benchFileRel = intent?.getStringExtra(EXTRA_BENCH_FILE)

        when {
            action == ACTION_BENCH && !benchFileRel.isNullOrBlank() -> {
                if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O_MR1) {
                    setShowWhenLocked(true)
                    setTurnScreenOn(true)
                }
                val cfgFile = File(filesDir, benchFileRel).takeIf { it.isFile }
                    ?: getExternalFilesDir(null)?.let { File(it, benchFileRel) }?.takeIf { it.isFile }
                    ?: File(filesDir, benchFileRel)
                state.value = state.value.copy(
                    phase = "training",
                    progress = 0f,
                    status = "Running Splat Tuning Bench…",
                    detail = benchFileRel,
                )
                scope.launch(Dispatchers.Default) {
                    runCatching {
                        val raw = cfgFile.readText().trim()
                        val scansRoot = File(filesDir, "scans")
                        if (raw.startsWith("[")) {
                            val arr = org.json.JSONArray(raw)
                            for (i in 0 until arr.length()) {
                                SplatBenchRunner.runFromJson(scansRoot, arr.getJSONObject(i).toString(), { msg ->
                                    state.value = state.value.copy(
                                        progress = (i + 0.5f) / arr.length().coerceAtLeast(1),
                                        detail = "[${i + 1}/${arr.length()}] $msg",
                                    )
                                }, context = this@PipelineActivity)
                            }
                        } else {
                            SplatBenchRunner.runFromJson(scansRoot, raw, { msg ->
                                state.value = state.value.copy(detail = msg)
                            }, context = this@PipelineActivity)
                        }
                        Log.i("SplatBench", "SPLAT_BENCH_ALL_DONE")
                        state.value = state.value.copy(phase = "done", progress = 1f, status = "Bench complete")
                    }.onFailure { e ->
                        Log.e("SplatBench", "SPLAT_BENCH_ERROR", e)
                        state.value = state.value.copy(phase = "error", status = "Bench error: ${e.message}")
                    }
                }
            }
            incomingSession != null -> {
                val incomingSplatOnly = intent?.getBooleanExtra(EXTRA_SPLAT_ONLY, false) == true ||
                    (File(incomingSession, "splat_session.json").isFile && !File(incomingSession, "frames.csv").isFile)
                state.value = state.value.copy(
                    phase = "reconstructing",
                    scanKind = if (incomingSplatOnly) ScanKind.SPLAT_ONLY else ScanKind.FUSED,
                    progress = 0f,
                    status = if (incomingSplatOnly) "Importing high-res Splat session…" else "Importing EasyScanner fusion session…",
                    detail = incomingSession.name,
                )
                importEasyScannerSessionDir(incomingSession)
            }
            incomingScanDir != null -> {
                val scan = Scan(incomingScanDir)
                lastScan = scan
                scanDir = scan.dir
                when (action) {
                    ACTION_FUSE_TRAIN -> {
                        openScanReady(scan)
                        runUnifiedFusion(scan)
                    }
                    ACTION_FUSE -> {
                        openScanReady(scan)
                        fuseCloudOnly(scan)
                    }
                    ACTION_TRAIN -> {
                        openScanReady(scan)
                        train()
                    }
                    ACTION_EXPORT_PC -> {
                        openScanReady(scan)
                        exportScanForPc(scan)
                    }
                    else -> resumeScan(scan)
                }
            }
            else -> {
                state.value = state.value.copy(
                    phase = "error",
                    status = "No scan selected",
                    detail = "Open a capture from EasyScanner or the Sessions tab in Scans & Splats.",
                )
            }
        }

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                PipelineScreen()
            }
        }
    }

    @Composable
    private fun PipelineScreen() {
        val s by state.collectAsState()
        val reconstructionJob by ReconstructionService.state.collectAsState()
        LaunchedEffect(reconstructionJob) {
            when (val job = reconstructionJob) {
                is com.tomppi.splatproto.Job.Done -> {
                    val report = job.scan.reportJson()
                    val poseSource = report?.optString("poseSource", "?") ?: "?"
                    val sparse = report?.optInt("sparsePoints", -1) ?: -1
                    val registered = report?.optInt("imagesRegistered", -1) ?: -1
                    val total = report?.optInt("imagesTotal", -1) ?: -1
                    val rms = report?.optDouble("meanReprojError", Double.NaN) ?: Double.NaN
                    val dense = report?.optInt("densePoints", 0) ?: 0
                    val kind = job.scan.kind()
                    val summary = buildString {
                        append("$registered/$total cams · $sparse sparse")
                        if (dense > 0) append(" · $dense dense")
                        if (rms.isFinite()) append(String.format(Locale.US, " · %.2f px", rms))
                        append(" · pose $poseSource")
                    }
                    Log.i("Pipeline", "reconstruction done: $summary")
                    lastScan = job.scan
                    scanDir = job.scan.dir
                    val existingStl = File(job.scan.dir, "exports/fused-mesh.stl")
                        .takeIf { it.isFile && it.length() > 84L }?.absolutePath
                    val existingCloudPly = latestEditableFusedPly(job.scan)?.absolutePath
                    val existingCloud = File(filesDir, "splats/fused-${job.scan.name}.splat")
                        .takeIf { it.isFile && it.length() > 0L }?.name
                    val existingLaser = File(job.scan.dir, "exports/laser-ba-refined.ply")
                        .takeIf { it.isFile && it.length() > 0L }?.absolutePath
                    val existingSplat = File(job.scan.dir, "exports/splat.ply")
                        .takeIf { it.isFile && it.length() > 0L }?.absolutePath
                        ?: File(filesDir, "splats/${job.scan.name}-splat.ply")
                            .takeIf { it.isFile && it.length() > 0L }?.absolutePath
                    state.value = state.value.copy(
                        phase = "ready",
                        scanKind = kind,
                        progress = 1f,
                        status = if (kind == ScanKind.FUSED) "Reconstructed — ready to fuse editable cloud (.ply)" else "Reconstructed — ready to train",
                        detail = summary,
                        ply = existingSplat,
                        fusedStl = existingStl,
                        fusedCloudPly = existingCloudPly,
                        fusedCloudSplat = existingCloud,
                        laserOnlyPly = existingLaser,
                        hasMasks = scanHasMasks(job.scan.dir),
                    )
                    ReconstructionService.acknowledge()
                    if (autoFuseCloudAfterRecon) {
                        autoFuseCloudAfterRecon = false
                        fuseCloudOnly(job.scan)
                    } else if (autoRunResplatAfterRecon) {
                        autoRunResplatAfterRecon = false
                        train(useMasksOverride = false)
                    }
                }
                is com.tomppi.splatproto.Job.Failed -> {
                    autoRunResplatAfterRecon = false
                    autoFuseCloudAfterRecon = false
                    Log.e("Pipeline", "reconstruction failed: ${job.message}")
                    state.value = state.value.copy(
                        phase = "error",
                        status = "Reconstruction failed",
                        detail = job.message,
                    )
                    ReconstructionService.acknowledge()
                }
                is com.tomppi.splatproto.Job.Running -> {
                    state.value = state.value.copy(
                        phase = "reconstructing",
                        progress = job.fraction,
                        status = when {
                            job.cancelling -> "Cancelling…"
                            autoFuseCloudAfterRecon -> "Full Fusion (1/2): BA + Dense MVS"
                            autoRunResplatAfterRecon -> "ReSplat (1/2): Sparse SfM"
                            else -> "Reconstructing"
                        },
                        detail = job.stage,
                    )
                }
                com.tomppi.splatproto.Job.Idle -> Unit
            }
        }

        val stlActionLabel = if (hasTrioSlicerPlate()) "Send to Plate" else "Save & Share STL"
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xFF101318))
                .statusBarsPadding()
                .navigationBarsPadding(),
        ) {
            Box(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
            ) {
                if (s.phase == "maskPrompt") {
                    MaskPromptScreen(
                        image = maskFirstFrame,
                        points = maskPoints.value,
                        negatives = maskNegatives.value,
                        previewBitmap = maskPreview.value,
                        onTap = { tap ->
                            val seed = seedMask.value
                            if (seed != null) {
                                scope.launch(Dispatchers.IO) {
                                    val stored = storedPoint(tap.first, tap.second)
                                    val changed = MaskParts.togglePartAt(stored.first, stored.second)
                                    val keyframe = lastScan?.let { firstKeyframe(it) }
                                    val bitmap = if (changed && keyframe != null) {
                                        MaskParts.previewBitmap(seed, keyframe)
                                    } else null
                                    withContext(Dispatchers.Main) {
                                        if (bitmap != null) maskPreview.value = bitmap
                                        state.value = state.value.copy(
                                            status = "Auto mask parts: " +
                                                String.format(Locale.US, "%.1f", MaskParts.keptArea() * 100) +
                                                "% kept — tap more parts",
                                        )
                                    }
                                }
                            } else {
                                autoMask()
                            }
                        },
                        onLongPress = { },
                    )
                } else {
                    Column(
                        verticalArrangement = Arrangement.Center,
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .fillMaxSize()
                            .padding(24.dp),
                    ) {
                        Text(
                            text = s.status,
                            style = MaterialTheme.typography.titleMedium,
                            color = Color.White,
                        )
                        if (s.detail.isNotBlank()) {
                            Text(
                                text = s.detail,
                                style = MaterialTheme.typography.bodyMedium,
                                color = Color(0xFFB4C0CE),
                                modifier = Modifier.padding(top = 8.dp),
                            )
                        }
                        if (s.phase == "reconstructing" || s.phase == "training" || s.phase == "masking") {
                            LinearProgressIndicator(
                                progress = { s.progress },
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(top = 18.dp),
                            )
                        }
                    }
                }
                if (s.phase == "maskPrompt") {
                    Column(
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .fillMaxWidth()
                            .padding(16.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        OutlinedText(s.detail.ifEmpty { s.status })
                    }
                }
            }

            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                when (s.phase) {
                    "maskPrompt" -> {
                        Button(
                            onClick = ::startMasking,
                            enabled = maskPoints.value.isNotEmpty() || seedMask.value != null,
                        ) { Text("Mask & continue") }
                        Button(onClick = ::autoMask) { Text("Auto mask") }
                        Button(onClick = {
                            maskPoints.value = emptyList()
                            maskNegatives.value = emptyList()
                            seedMask.value = null
                            maskPreview.value = null
                        }) { Text("Clear mask") }
                        Button(onClick = ::skipMasking) { Text("Skip masks") }
                        if (ResplatRunner.isAvailable(this@PipelineActivity)) {
                            Button(onClick = ::startResplatDirect) { Text("ReSplat") }
                        }
                        Button(onClick = { finish() }) { Text("Back") }
                    }
                    "ready" -> {
                        when (s.scanKind) {
                            ScanKind.SPLAT_ONLY -> {
                                Button(onClick = { train() }) { Text("Train Splat") }
                                s.ply?.let { plyPath ->
                                    Button(onClick = { openSplat3DView(File(plyPath)) }) { Text("3D View") }
                                }
                            }
                            ScanKind.FUSED -> {
                                Button(onClick = { lastScan?.let { paintLaserCloudOnly(it) } }) {
                                    Text("Painted Laser (no MVS)")
                                }
                                Button(onClick = { lastScan?.let { startFullFusionNoMasks(it) } }) {
                                    Text("Full Fusion (Laser + MVS)")
                                }
                                s.fusedCloudPly?.let { cloudPlyPath ->
                                    Button(onClick = { openSplat3DView(File(cloudPlyPath), startCrop = true) }) { Text("Edit / Crop Cloud") }
                                    Button(onClick = { lastScan?.let { buildStlFromCloud(it) } }) {
                                        Text(if (s.fusedStl != null) "Rebuild STL" else "Build STL")
                                    }
                                }
                                s.fusedStl?.let { stlPath ->
                                    Button(onClick = { sendOrShareStl(stlPath) }) { Text(stlActionLabel) }
                                }
                                val hasRecon = lastScan?.let {
                                    File(it.dir, "sparse/0/images.txt").isFile && (it.dense.isFile || it.sparse.isFile)
                                } == true
                                if (hasRecon) {
                                    Button(onClick = { lastScan?.let { runUnifiedFusion(it, useMasksOverride = false) } }) {
                                        Text("Fuse & Train Splat")
                                    }
                                }
                                s.ply?.let { plyPath ->
                                    Button(onClick = { openSplat3DView(File(plyPath)) }) { Text("View Splat") }
                                }
                                s.laserOnlyPly?.let { laserPlyPath ->
                                    Button(onClick = { openLaserOnlyCloud(File(laserPlyPath)) }) { Text("Laser only") }
                                }
                            }
                            ScanKind.LASER_ONLY -> {
                                s.fusedStl?.let { stlPath ->
                                    Button(onClick = { sendOrShareStl(stlPath) }) { Text(stlActionLabel) }
                                }
                                s.laserOnlyPly?.let { laserPlyPath ->
                                    Button(onClick = { openLaserOnlyCloud(File(laserPlyPath)) }) { Text("View Cloud") }
                                }
                            }
                        }
                        lastScan?.let { scan ->
                            Button(onClick = { exportScanForPc(scan) }) { Text("Export PC (COLMAP)") }
                        }
                        Button(onClick = { finish() }) { Text("Done") }
                    }
                    "done" -> {
                        if (s.scanKind == ScanKind.FUSED) {
                            s.fusedCloudPly?.let { cloudPlyPath ->
                                Button(onClick = { openSplat3DView(File(cloudPlyPath), startCrop = true) }) { Text("Edit / Crop Cloud") }
                                Button(onClick = { lastScan?.let { buildStlFromCloud(it) } }) {
                                    Text(if (s.fusedStl != null) "Rebuild STL" else "Build STL")
                                }
                            }
                            s.fusedStl?.let { stlPath ->
                                Button(onClick = { sendOrShareStl(stlPath) }) { Text(stlActionLabel) }
                            }
                            Button(onClick = { lastScan?.let { paintLaserCloudOnly(it) } }) {
                                Text("Painted Laser (no MVS)")
                            }
                            Button(onClick = { lastScan?.let { startFullFusionNoMasks(it) } }) {
                                Text("Full Fusion (Laser + MVS)")
                            }
                            s.ply?.let { plyPath ->
                                Button(onClick = { openSplat3DView(File(plyPath)) }) { Text("Open 3D Splat") }
                            }
                            val hasRecon = lastScan?.let {
                                File(it.dir, "sparse/0/images.txt").isFile && (it.dense.isFile || it.sparse.isFile)
                            } == true
                            if (hasRecon) {
                                if (s.ply == null) {
                                    Button(onClick = { lastScan?.let { runUnifiedFusion(it, useMasksOverride = false) } }) { Text("Train Splat") }
                                } else {
                                    Button(onClick = { lastScan?.let { runUnifiedFusion(it, useMasksOverride = false, warmStart = true) } }) {
                                        Text("Refine & Re-fuse")
                                    }
                                }
                            }
                        } else {
                            s.fusedStl?.let { stlPath ->
                                Button(onClick = { sendOrShareStl(stlPath) }) { Text(stlActionLabel) }
                            }
                            s.ply?.let { plyPath ->
                                Button(onClick = { openSplat3DView(File(plyPath)) }) { Text("Open 3D Splat") }
                            }
                            s.fusedCloudSplat?.let { splatName ->
                                Button(onClick = { openCloudView(splatName) }) { Text("View Cloud") }
                            }
                            Button(onClick = { train(null, warmStart = true) }) { Text("Refine splat") }
                            if (s.hasMasks) {
                                Button(onClick = { train(useMasksOverride = false) }) { Text("Retrain unmasked") }
                            }
                        }
                        lastScan?.let { scan ->
                            Button(onClick = { exportScanForPc(scan) }) { Text("Export PC (COLMAP)") }
                        }
                        Button(onClick = { finish() }) { Text("Done") }
                    }
                    "masking", "reconstructing", "training" -> {
                        Button(onClick = {}, enabled = false) { Text("Working…") }
                    }
                    "error" -> {
                        val retryScan = lastScan?.takeIf { it.kind() != ScanKind.LASER_ONLY }
                        if (retryScan != null) {
                            Button(onClick = { resumeScan(retryScan) }) { Text("Retry") }
                        }
                        Button(onClick = { finish() }) { Text("Back") }
                    }
                }
                Button(onClick = { showSettings.value = true }) { Text("Settings") }
            }
        }

        if (showSettings.value) {
            SettingsDialog(
                current = settings,
                activeKind = s.scanKind,
                onSave = { updated ->
                    settings = updated
                    updated.save(this@PipelineActivity)
                    lastScan?.let { writeScanMarkerSizeMm(it, updated.sfmMarkerMm.toDouble()) }
                    showSettings.value = false
                },
                onDismiss = { showSettings.value = false },
            )
        }
    }

    private fun verifyNativeLibraries() {
        dbg("onCreate")
        try {
            NativeCore.buildInfo()
            val caps = org.unclearness.cross3dgs.NativeBridge.queryDeviceCaps()
            Log.i("Pipeline", "parallaxcore + cross3dgs_android loaded caps=${caps.take(180)}")
        } catch (error: Throwable) {
            Log.e("Pipeline", "native library load failed", error)
        }
    }

    private fun storedPoint(u: Float, v: Float): Pair<Float, Float> {
        val orientation = lastScan?.let { firstKeyframe(it) }?.let { exifOrientation(it) }
            ?: ExifInterface.ORIENTATION_NORMAL
        val stored = when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> v to 1f - u
            ExifInterface.ORIENTATION_ROTATE_270 -> 1f - v to u
            ExifInterface.ORIENTATION_ROTATE_180 -> 1f - u to 1f - v
            else -> u to v
        }
        return stored.first.coerceIn(0f, 1f) to stored.second.coerceIn(0f, 1f)
    }

    private fun u2netConfig() = NpuMasker.Config(
        tta = settings.maskTta,
        twoPass = settings.maskTwoPass,
        cropMargin = settings.maskCropMargin,
        threshold = settings.maskThreshold,
        guidedRadius = settings.maskGuidedRadius,
        closePx = settings.maskClosePx,
    )

    private fun autoMask() {
        val scan = lastScan ?: return
        checkRoot { rootOk ->
            val keyframe = firstKeyframe(scan) ?: return@checkRoot
            state.value = state.value.copy(
                status = if (rootOk) "Segmenting first keyframe (NPU)…" else "Segmenting first keyframe (GrabCut)…",
                detail = if (rootOk) "U2Net on the NPU" else "Root-free GrabCut + 3D box/rough-mesh prior",
            )
            scope.launch(Dispatchers.IO) {
                val logger: (String) -> Unit = { message -> dbg("u2net: $message") }
                MaskParts.rememberContext(this@PipelineActivity)
                val segmented = NpuMasker.u2netSegmentFirstFrame(this@PipelineActivity, scan, logger, u2netConfig())
                segmented?.let { MaskParts.prepareParts(it.first, keyframe) }
                val bitmap = segmented?.let { MaskParts.previewBitmap(it.first, keyframe) }
                withContext(Dispatchers.Main) {
                    if (segmented == null || bitmap == null) {
                        state.value = state.value.copy(
                            status = "Auto mask failed — check debug.log",
                            detail = "Auto mask failed — check debug.log",
                        )
                    } else {
                        seedMask.value = segmented.first
                        maskPreview.value = bitmap
                        val tag = if (rootOk) "U2Net" else "GrabCut"
                        state.value = state.value.copy(
                            status = "Auto mask: $tag ${String.format(Locale.US, "%.1f", segmented.second * 100)}%",
                            detail = "Auto mask ready — tap parts to add/remove, press Mask & continue",
                        )
                    }
                }
            }
        }
    }

    private fun startMasking() {
        val scan = lastScan ?: return
        val seed = seedMask.value
        val images = (scan.imagesDir.listFiles { f -> f.isFile && f.name.endsWith(".jpg", true) } ?: emptyArray())
            .sortedBy { it.name }
        if (images.isEmpty()) {
            state.value = state.value.copy(status = "No keyframes to mask")
            return
        }
        val usingRootNpu = hasRoot != false
        dbg("mask: scan frames=${images.size} seed=${seed != null} rootNpu=$usingRootNpu")
        state.value = state.value.copy(
            phase = "masking",
            progress = 0f,
            status = "Masking frames",
            detail = if (usingRootNpu) "U2Net on the NPU" else "Root-free GrabCut + 3D prior",
        )
        scope.launch(Dispatchers.IO) {
            val logger: (String) -> Unit = { message -> dbg("mask: $message") }
            MaskParts.releaseParts()
            val result = NpuMasker.maskScanU2Net(
                this@PipelineActivity,
                scan,
                { fraction, message ->
                    runOnUiThread {
                        state.value = state.value.copy(progress = fraction, status = message, detail = message)
                    }
                },
                logger,
                seedMask = seedMask.value,
                config = u2netConfig(),
            )
            dbg("mask: u2net ok=${result.ok} msg=${result.message} rss=${MaskParts.rssMb()} MB")
            withContext(Dispatchers.Main) {
                if (!result.ok) {
                    state.value = state.value.copy(
                        status = "Masks failed: ${result.message}",
                        detail = "Continuing without masks",
                    )
                }
                autoRunResplatAfterRecon = false
                ReconstructionService.start(this@PipelineActivity, scan)
                state.value = state.value.copy(
                    phase = "reconstructing",
                    progress = 0f,
                    status = "Reconstructing",
                    detail = "",
                )
            }
        }
    }

    private fun skipMasking() {
        val scan = lastScan ?: return
        autoRunResplatAfterRecon = false
        val existingMasks = File(scan.dir, "masks")
            .listFiles { f -> f.isFile && f.name.endsWith(".png", true) }?.size ?: 0
        ReconstructionService.start(this, scan)
        state.value = state.value.copy(
            phase = "reconstructing",
            progress = 0f,
            status = "Reconstructing",
            detail = if (existingMasks > 0) "Using $existingMasks stereo foreground masks" else "No masks",
        )
    }

    /** Fast one-tap ReSplat path: skips masking & Dense MVS, runs only Sparse SfM + BA then ReSplat. */
    private fun startResplatDirect() {
        val scan = lastScan ?: return
        autoRunResplatAfterRecon = true
        ReconstructionService.start(this, scan, skipDense = true)
        state.value = state.value.copy(
            phase = "reconstructing",
            progress = 0f,
            status = "ReSplat (1/2): Sparse SfM + BA",
            detail = "Skipping masks & dense MVS — refining poses for ReSplat",
        )
    }

    private fun firstKeyframe(scan: Scan): File? {
        val name = runCatching {
            JSONObject(scan.meta.readText()).optJSONArray("images")
                ?.optJSONObject(0)?.optString("file").orEmpty()
        }.getOrNull()
        if (!name.isNullOrEmpty()) {
            val f = File(scan.imagesDir, name)
            if (f.isFile) return f
        }
        return scan.imagesDir.listFiles { f -> f.isFile && f.name.endsWith(".jpg", true) }
            ?.minByOrNull { it.name }
    }

    private fun loadPreviewBitmap(file: File): ImageBitmap? = runCatching {
        val options = BitmapFactory.Options().apply { inSampleSize = 2 }
        val decoded = BitmapFactory.decodeFile(file.absolutePath, options) ?: return null
        rotateForExif(decoded, exifOrientation(file)).asImageBitmap()
    }.getOrNull()

    private fun exifOrientation(file: File): Int = runCatching {
        ExifInterface(file.absolutePath).getAttributeInt(
            ExifInterface.TAG_ORIENTATION,
            ExifInterface.ORIENTATION_NORMAL,
        )
    }.getOrDefault(ExifInterface.ORIENTATION_NORMAL)

    private fun rotateForExif(bitmap: Bitmap, orientation: Int): Bitmap {
        val matrix = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> matrix.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> matrix.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> matrix.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> matrix.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> matrix.postScale(1f, -1f)
            else -> return bitmap
        }
        return Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
    }

    private fun syncScanMarkerSize(scan: Scan) {
        val mm = runCatching {
            if (scan.meta.isFile) org.json.JSONObject(scan.meta.readText()).optDouble("markerSizeMm", 0.0) else 0.0
        }.getOrDefault(0.0)
        if (mm.isFinite() && mm > 0.0) {
            Settings.setMarkerSizeMm(this, kotlin.math.round(mm).toInt())
            if (kotlin.math.abs(settings.sfmMarkerMm - mm.toFloat()) > 0.05f) {
                settings = settings.copy(sfmMarkerMm = mm.toFloat())
                settings.save(this)
            }
        }
    }

    private fun writeScanMarkerSizeMm(scan: Scan, mm: Double) {
        if (!scan.meta.isFile) return
        runCatching {
            val obj = org.json.JSONObject(scan.meta.readText())
            if (mm.isFinite() && mm > 0.0) obj.put("markerSizeMm", mm) else obj.remove("markerSizeMm")
            scan.meta.writeText(obj.toString(1))
        }
    }

    private fun resumeScan(scan: Scan) {
        syncScanMarkerSize(scan)
        val kind = scan.kind()
        if (kind == ScanKind.LASER_ONLY || kind == ScanKind.FUSED) {
            openScanReady(scan)
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        autoFuseCloudAfterRecon = false
        maskFirstFrame = null
        maskPoints.value = emptyList()
        maskNegatives.value = emptyList()
        seedMask.value = null
        maskPreview.value = null
        state.value = state.value.copy(
            phase = "maskPrompt",
            scanKind = kind,
            progress = 0f,
            status = "Auto mask the object, then tap parts to adjust",
            detail = "Resuming ${kind.badge.lowercase()} scan ${scan.name} — press Auto mask or Skip masks",
            ply = null,
            fusedStl = null,
            fusedCloudPly = null,
            fusedCloudSplat = null,
            laserOnlyPly = null,
        )
        scope.launch(Dispatchers.IO) {
            val file = firstKeyframe(scan)
            val bitmap = file?.let { loadPreviewBitmap(it) }
            withContext(Dispatchers.Main) { maskFirstFrame = bitmap }
        }
    }

    private fun openScanReady(scan: Scan) {
        syncScanMarkerSize(scan)
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        val kind = scan.kind()
        val pose = scan.reportJson()?.optString("poseSource", "")?.takeIf { it.isNotBlank() }
        val exportsDir = File(scan.dir, "exports")
        val existingSplat = if (kind != ScanKind.LASER_ONLY) {
            File(exportsDir, "splat.ply").takeIf { it.isFile && it.length() > 0L }?.absolutePath
                ?: File(filesDir, "splats/${scan.name}-splat.ply").takeIf { it.isFile && it.length() > 0L }?.absolutePath
        } else null
        val existingStl = if (kind != ScanKind.SPLAT_ONLY) {
            File(exportsDir, "fused-mesh.stl").takeIf { it.isFile && it.length() > 84L }?.absolutePath
                ?: File(exportsDir, "laser-only.stl").takeIf { it.isFile && it.length() > 84L }?.absolutePath
        } else null
        val existingCloudPly = if (kind == ScanKind.FUSED) {
            latestEditableFusedPly(scan)?.absolutePath
        } else null
        val existingCloud = if (kind == ScanKind.FUSED) {
            File(filesDir, "splats/fused-${scan.name}.splat").takeIf { it.isFile && it.length() > 0L }?.name
        } else null
        val existingLaser = if (kind != ScanKind.SPLAT_ONLY) {
            File(exportsDir, "laser-ba-refined.ply").takeIf { it.isFile && it.length() > 0L }?.absolutePath
                ?: File(exportsDir, "laser-only.ply").takeIf { it.isFile && it.length() > 0L }?.absolutePath
        } else null
        val readyStatus = when (kind) {
            ScanKind.LASER_ONLY -> "Laser-only scan"
            ScanKind.FUSED -> if (pose != null) "Fusion ready · pose $pose" else "Fusion ready"
            else -> if (pose != null) "Reconstructed · pose $pose" else "Reconstructed"
        }
        val readyDetail = when (kind) {
            ScanKind.SPLAT_ONLY -> "Ready to train Cross3DGS on ${scan.name}"
            ScanKind.FUSED -> "Choose Painted Laser (100% laser + HD RGB, skips MVS) or Full Fusion (Laser + Gap-Fill MVS)"
            ScanKind.LASER_ONLY -> "Laser cloud / STL exports for ${scan.name}"
        }
        state.value = state.value.copy(
            phase = "ready",
            scanKind = kind,
            progress = 1f,
            status = readyStatus,
            detail = readyDetail,
            ply = existingSplat,
            fusedStl = existingStl,
            fusedCloudPly = existingCloudPly,
            fusedCloudSplat = existingCloud,
            laserOnlyPly = existingLaser,
            hasMasks = scanHasMasks(scan.dir),
        )
    }

    private fun importEasyScannerSessionDir(src: File) {
        Thread {
            val r = runCatching {
                EasyScanImport.import(this, src) { msg ->
                    runOnUiThread {
                        state.value = state.value.copy(
                            status = "Importing Fusion session…",
                            detail = msg,
                        )
                    }
                }
            }
            runOnUiThread {
                r.onSuccess {
                    val intentMarkerMm = intent?.getIntExtra(EXTRA_MARKER_SIZE_MM, 0) ?: 0
                    val effectiveMarkerMm = if (it.markerSizeMm > 0.0) it.markerSizeMm else intentMarkerMm.toDouble()
                    if (effectiveMarkerMm > 0.0) {
                        writeScanMarkerSizeMm(it.scan, effectiveMarkerMm)
                    }
                    when (it.kind) {
                        ScanKind.SPLAT_ONLY -> {
                            resumeScan(it.scan)
                            val resTag = if (it.imageWidth > 0 && it.imageHeight > 0) " · ${it.imageWidth}×${it.imageHeight}" else ""
                            state.value = state.value.copy(
                                scanKind = ScanKind.SPLAT_ONLY,
                                status = "High-res Splat ready (${it.images} photos$resTag)",
                                detail = if (ResplatRunner.isAvailable(this@PipelineActivity)) {
                                    "Press ReSplat (fast sparse-only), or Auto mask / Skip masks for full pipeline"
                                } else {
                                    "Auto mask object or press Skip masks to reconstruct & train Cross3DGS"
                                },
                            )
                        }
                        ScanKind.FUSED -> {
                            openScanReady(it.scan)
                            val resTag = if (it.imageWidth > 0 && it.imageHeight > 0) " · ${it.imageWidth}×${it.imageHeight}" else ""
                            val cnnNote = it.cnnSummary?.let { s -> "$s · " } ?: ""
                            state.value = state.value.copy(
                                scanKind = ScanKind.FUSED,
                                status = "Fusion ready (${it.images} photos$resTag, ${it.laserFrames} laser)",
                                detail = "${cnnNote}Choose Painted Laser (no MVS) or Full Fusion (Laser + Gap-Fill MVS)",
                            )
                        }
                        ScanKind.LASER_ONLY -> {
                            openScanReady(it.scan)
                            state.value = state.value.copy(
                                scanKind = ScanKind.LASER_ONLY,
                                status = "Laser-only scan ready (${it.laserFrames} sweeps)",
                                detail = "View laser cloud or export STL mesh",
                            )
                        }
                    }
                }.onFailure { err ->
                    state.value = state.value.copy(
                        phase = "error",
                        status = "Import failed: ${err.message ?: err.javaClass.simpleName}",
                    )
                }
            }
        }.start()
    }

    private fun train(useMasksOverride: Boolean? = null, warmStart: Boolean = false) {
        val dir = scanDir ?: return
        val exports = File(dir, "exports").apply { mkdirs() }
        val useMasks = useMasksOverride ?: false
        if (ResplatRunner.isAvailable(this)) {
            state.value = state.value.copy(
                phase = "training",
                progress = 0f,
                status = "Reconstructing 3DGS (ReSplat QNN HTP)",
                detail = "Preparing valid-ROI upright views…",
            )
            scope.launch(Dispatchers.Default) {
                val res = ResplatRunner.run(
                    context = this@PipelineActivity,
                    scan = Scan(dir),
                    outputDir = exports,
                    maxViews = 16,
                    numRefine = 4,
                ) { stage, frac ->
                    state.value = state.value.copy(
                        progress = frac.coerceIn(0f, 1f),
                        detail = stage,
                    )
                    true
                }
                val ply = res.plyFile
                if (!res.ok || ply == null) {
                    state.value = state.value.copy(
                        phase = "error",
                        status = "ReSplat failed",
                        detail = res.message,
                    )
                    return@launch
                }
                val splatsDir = File(filesDir, "splats").apply { mkdirs() }
                val target = File(splatsDir, "${dir.name}-splat.ply")
                ply.copyTo(target, overwrite = true)
                val kfSrc = File(ply.parentFile, ply.nameWithoutExtension + ".keyframes.json")
                if (kfSrc.isFile) {
                    kfSrc.copyTo(File(splatsDir, "${dir.name}-splat.keyframes.json"), overwrite = true)
                }
                val stSrc = File(ply.parentFile, ply.nameWithoutExtension + ".resplat.state")
                if (stSrc.isFile) {
                    stSrc.copyTo(File(splatsDir, "${dir.name}-splat.resplat.state"), overwrite = true)
                }
                val sfmSrc = File(ply.parentFile, ply.nameWithoutExtension + ".sfmmap.bin")
                if (sfmSrc.isFile) {
                    sfmSrc.copyTo(File(splatsDir, "${dir.name}-splat.sfmmap.bin"), overwrite = true)
                }
                state.value = state.value.copy(
                    phase = "done",
                    progress = 1f,
                    status = "Done (ReSplat-Small)",
                    detail = "${res.message} — open 3D View to inspect",
                    ply = target.absolutePath,
                    hasMasks = useMasks && scanHasMasks(dir),
                )
            }
            return
        }
        val steps = settings.trainSteps
        state.value = state.value.copy(
            phase = "training",
            progress = 0f,
            status = "Training (Cross3DGS)",
            detail = "Preparing Cross3DGS initialization…",
        )
        scope.launch(Dispatchers.Default) {
            val initTarget = File(dir, "init.ply")
            var cross3dgsInit = ""
            if (warmStart) {
                val nativeChk = File(exports, "checkpoint.d3gs").takeIf { it.isFile && Cross3dgsCheckpoint.readCount(it) > 0 }
                if (nativeChk != null) {
                    cross3dgsInit = nativeChk.absolutePath
                } else {
                    val source = state.value.ply?.let { File(it) }?.takeIf {
                        it.isFile && !it.name.startsWith("laser-") && !it.name.startsWith("fused-")
                    } ?: exports.listFiles { f ->
                        f.isFile && f.extension == "ply" &&
                            !f.name.startsWith("laser-") && !f.name.startsWith("fused-")
                    }?.maxByOrNull { it.lastModified() }
                    val warmChk = File(dir, "warm_init.d3gs")
                    if (source != null && Cross3dgsCheckpoint.fromPly(source, warmChk)) {
                        cross3dgsInit = warmChk.absolutePath
                    }
                }
            } else {
                val scanForInit = Scan(dir)
                val initCap = minOf(40_000, (settings.maxSplats / 3).coerceAtLeast(20_000))
                val laserPly = LaserInit.build(scanForInit, initTarget, maxGaussians = initCap, useMasks = useMasks)
                val checkpoint = File(dir, "laser_init.chk")
                val laserUsed = laserPly && Cross3dgsCheckpoint.fromPly(initTarget, checkpoint)
                if (laserUsed) cross3dgsInit = checkpoint.absolutePath
            }
            dbg("train steps=$steps res=${settings.maxResolution} useMasks=$useMasks sh=${settings.shDegree} strategy=${settings.densityStrategy}")
            val result = Cross3dgsTrainer.train(
                dir,
                exports,
                cross3dgsInit,
                settings,
                useMasks,
            ) { iter, total, loss, elapsedSec ->
                if (iter % 100 == 0 || iter == total) {
                    Log.i("Pipeline", String.format(Locale.US, "cross3dgs iter=%d/%d l1=%.4f t=%.1fs", iter, total, loss, elapsedSec))
                }
                val fraction = (iter.toFloat() / total.coerceAtLeast(1)).coerceIn(0f, 1f)
                state.value = state.value.copy(
                    progress = fraction,
                    detail = String.format(Locale.US, "Cross3DGS: %d / %d · L1 %.4f (%.0fs)", iter, total, loss, elapsedSec),
                )
                true
            }
            if (result.exitCode != 0) {
                state.value = state.value.copy(
                    phase = "error",
                    status = "Training failed (code ${result.exitCode})",
                    detail = result.message,
                )
                return@launch
            }
            val ply = File(exports, "splat.ply").takeIf { it.isFile }
                ?: exports.listFiles { f ->
                    f.isFile && f.extension == "ply" &&
                        !f.name.startsWith("laser-") && !f.name.startsWith("fused-")
                }?.maxByOrNull { it.lastModified() }
            if (ply == null) {
                state.value = state.value.copy(
                    phase = "error",
                    status = "Training finished without a PLY",
                )
                return@launch
            }
            val splatsDir = File(filesDir, "splats").apply { mkdirs() }
            val target = File(splatsDir, "${dir.name}-splat.ply")
            ply.copyTo(target, overwrite = true)
            val egNote = result.egsplatSummary?.let { "\n$it" } ?: ""
            state.value = state.value.copy(
                phase = "done",
                progress = 1f,
                status = "Trained (Cross3DGS)",
                detail = "Saved ${target.name} — open 3D View to inspect or crop$egNote",
                ply = target.absolutePath,
                hasMasks = useMasks && scanHasMasks(dir),
            )
        }
    }

    /**
     * Unified All-in-One Fusion pipeline for `ScanKind.FUSED`:
     *   1. Combined masked Laser + Dense MVS Cross3DGS initialization (or warm-start checkpoint)
     *   2. Cross3DGS Vulkan GPU training -> photorealistic `<scan>-splat.ply`
     *   3. Triple-Authority Native TSDF Dual Contouring (Laser weight 12 + MVS weight 2 +
     *      trained Cross3DGS surfels weight 1) -> metric `fused-mesh.stl`, `fused-mesh.ply`,
     *      and `fused-<scan>.splat`.
     */
    private fun runUnifiedFusion(
        scan: Scan,
        useMasksOverride: Boolean? = null,
        warmStart: Boolean = false,
    ) {
        if (scan.kind() != ScanKind.FUSED) {
            train(useMasksOverride, warmStart)
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        val dir = scan.dir
        val exports = File(dir, "exports").apply { mkdirs() }
        val splatsDir = File(filesDir, "splats").apply { mkdirs() }
        val useMasks = useMasksOverride ?: false
        val steps = settings.trainSteps

        state.value = state.value.copy(
            phase = "training",
            scanKind = ScanKind.FUSED,
            progress = 0f,
            status = "All-in-One Fusion (1/3): Seeding Laser + MVS…",
            detail = "Preparing masked Laser + Dense MVS initialization for ${scan.name}",
            fusedStl = null,
            fusedCloudSplat = null,
        )

        scope.launch(Dispatchers.Default) {
            val useResplat = ResplatRunner.isAvailable(this@PipelineActivity)
            val trainedPly: File?
            var splatSummaryNote: String? = null
            if (useResplat) {
                state.value = state.value.copy(
                    progress = 0.05f,
                    status = "All-in-One Fusion (1/2): ReSplat-Small (QNN HTP)…",
                    detail = "Feed-forward 3DGS + recurrent refinement for ${scan.name}",
                )
                val rsRes = ResplatRunner.run(
                    context = this@PipelineActivity,
                    scan = scan,
                    outputDir = exports,
                    maxViews = 16,
                    numRefine = 4,
                ) { stage, frac ->
                    state.value = state.value.copy(
                        progress = 0.05f + frac.coerceIn(0f, 1f) * 0.65f,
                        detail = stage,
                    )
                    true
                }
                if (!rsRes.ok || rsRes.plyFile == null) {
                    state.value = state.value.copy(
                        phase = "error",
                        status = "ReSplat failed",
                        detail = rsRes.message,
                    )
                    return@launch
                }
                trainedPly = rsRes.plyFile
                splatSummaryNote = rsRes.message
            } else {
            // Stage 1: Combined masked Laser + MVS checkpoint (or warm start).
            val initTarget = File(dir, "init.ply")
            var cross3dgsInit = ""
            if (warmStart) {
                val nativeChk = File(exports, "checkpoint.d3gs")
                    .takeIf { it.isFile && Cross3dgsCheckpoint.readCount(it) > 0 }
                if (nativeChk != null) {
                    cross3dgsInit = nativeChk.absolutePath
                } else {
                    val source = state.value.ply?.let { File(it) }?.takeIf {
                        it.isFile && !it.name.startsWith("laser-") && !it.name.startsWith("fused-")
                    } ?: File(exports, "splat.ply").takeIf { it.isFile }
                    val warmChk = File(dir, "warm_init.d3gs")
                    if (source != null && Cross3dgsCheckpoint.fromPly(source, warmChk)) {
                        cross3dgsInit = warmChk.absolutePath
                    }
                }
            } else {
                val initCap = minOf(40_000, (settings.maxSplats / 3).coerceAtLeast(20_000))
                val built = LaserInit.build(scan, initTarget, maxGaussians = initCap, useMasks = useMasks)
                val checkpoint = File(dir, "laser_init.chk")
                if (built && Cross3dgsCheckpoint.fromPly(initTarget, checkpoint)) {
                    cross3dgsInit = checkpoint.absolutePath
                }
            }

            // Stage 2: Train Cross3DGS on Vulkan GPU.
            state.value = state.value.copy(
                progress = 0.10f,
                status = "All-in-One Fusion (2/3): Training Cross3DGS…",
                detail = "Starting Vulkan GPU training ($steps steps)…",
            )
            dbg("unifiedFusion train steps=$steps res=${settings.maxResolution} useMasks=$useMasks sh=${settings.shDegree} strategy=${settings.densityStrategy}")
            val trainResult = Cross3dgsTrainer.train(
                dir,
                exports,
                cross3dgsInit,
                settings,
                useMasks,
            ) { iter, total, loss, elapsedSec ->
                if (iter % 100 == 0 || iter == total) {
                    Log.i("Pipeline", String.format(Locale.US, "unified cross3dgs iter=%d/%d l1=%.4f t=%.1fs", iter, total, loss, elapsedSec))
                }
                val trainFrac = (iter.toFloat() / total.coerceAtLeast(1)).coerceIn(0f, 1f)
                state.value = state.value.copy(
                    progress = 0.10f + trainFrac * 0.62f,
                    detail = String.format(Locale.US, "Cross3DGS: %d / %d · L1 %.4f (%.0fs)", iter, total, loss, elapsedSec),
                )
                true
            }
            if (trainResult.exitCode != 0) {
                state.value = state.value.copy(
                    phase = "error",
                    status = "Cross3DGS training failed (code ${trainResult.exitCode})",
                    detail = trainResult.message,
                )
                return@launch
            }
            trainedPly = File(exports, "splat.ply").takeIf { it.isFile }
                ?: exports.listFiles { f ->
                    f.isFile && f.extension == "ply" &&
                        !f.name.startsWith("laser-") && !f.name.startsWith("fused-")
                }?.maxByOrNull { it.lastModified() }
            splatSummaryNote = trainResult.egsplatSummary
            }
            if (trainedPly == null) {
                state.value = state.value.copy(
                    phase = "error",
                    status = "Training finished without a PLY",
                )
                return@launch
            }
            val savedSplat = File(splatsDir, "${dir.name}-splat.ply")
            trainedPly.copyTo(savedSplat, overwrite = true)
            val kfSrc = File(trainedPly.parentFile, trainedPly.nameWithoutExtension + ".keyframes.json")
            if (kfSrc.isFile) {
                kfSrc.copyTo(File(splatsDir, "${dir.name}-splat.keyframes.json"), overwrite = true)
            }
            val stSrc = File(trainedPly.parentFile, trainedPly.nameWithoutExtension + ".resplat.state")
            if (stSrc.isFile) {
                stSrc.copyTo(File(splatsDir, "${dir.name}-splat.resplat.state"), overwrite = true)
            }
            val sfmSrc = File(trainedPly.parentFile, trainedPly.nameWithoutExtension + ".sfmmap.bin")
            if (sfmSrc.isFile) {
                sfmSrc.copyTo(File(splatsDir, "${dir.name}-splat.sfmmap.bin"), overwrite = true)
            }

            // Stage 3: Align Pass-2 laser gap-fill + Pass-1 MVS + Cross3DGS surfels into editable .ply FIRST.
            state.value = state.value.copy(
                progress = 0.72f,
                status = "Fusion (3/3): Building editable fused cloud (.ply)…",
                detail = "Aligning laser gap-fill sweeps with Pass-1 MVS + Cross3DGS surfels…",
                ply = savedSplat.absolutePath,
            )
            val fuseRes = runCatching {
                LaserMvsFusion.fuse(
                    scan = scan,
                    splatsDir = splatsDir,
                    preferredVoxelMm = settings.fusionVoxelMm,
                    splatPly = trainedPly,
                    generateStl = false,
                    useMasks = false,
                ) { fraction, msg ->
                    state.value = state.value.copy(
                        progress = 0.72f + fraction * 0.28f,
                        detail = msg,
                    )
                }
            }
            withContext(Dispatchers.Main) {
                fuseRes.onSuccess { out ->
                    val cloudPath = out.editableCloudPlyFile?.absolutePath ?: out.cloudPlyFile.absolutePath
                    val splatName = out.previewSplatFile?.takeIf { it.isFile }?.name
                    val laserPlyPath = out.laserRefinedPlyFile?.takeIf { it.isFile && it.length() > 0L }?.absolutePath
                    val fusionDetail = buildString {
                        append(formatFusionSummary(out))
                        if (!splatSummaryNote.isNullOrBlank()) {
                            append(" · ")
                            append(splatSummaryNote)
                        }
                    }
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 1f,
                        status = "Fused Cloud (.ply) + Splat ready — Edit / Crop, then Build STL",
                        detail = fusionDetail,
                        ply = savedSplat.absolutePath,
                        fusedCloudPly = cloudPath,
                        fusedCloudSplat = splatName,
                        laserOnlyPly = laserPlyPath,
                        hasMasks = useMasks && scanHasMasks(dir),
                    )
                }.onFailure { err ->
                    Log.e("Pipeline", "Unified fusion cloud stage failed", err)
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 1f,
                        status = "Splat trained — cloud fusion failed",
                        detail = err.message ?: err.javaClass.simpleName,
                        ply = savedSplat.absolutePath,
                        hasMasks = useMasks && scanHasMasks(dir),
                    )
                }
            }
        }
    }

    private fun formatFusionSummary(out: LaserMvsFusion.Result): String {
        val parts = ArrayList<String>(10)
        if (out.laserPoints > 0) {
            val gapTag = if (out.gapFillPoints > 0) " (+${out.gapFillPoints} gap fill)" else ""
            parts += "${out.laserPoints} laser$gapTag"
        }
        if (out.planeCalApplied) {
            parts += String.format(Locale.US, "plane %.1f→%.1f mm", out.planeCalBeforeMm, out.planeCalAfterMm)
        }
        if (out.postIcpMedianMm > 0f) {
            parts += String.format(Locale.US, "ICP %.2f→%.2f mm", out.preIcpMedianMm, out.postIcpMedianMm)
        }
        if (out.mvsPoints > 0) parts += "${out.mvsPoints} MVS"
        if (out.splatPoints > 0) parts += "${out.splatPoints} splat"
        if (out.scaleSource.isNotBlank()) {
            parts += String.format(Locale.US, "scale %.3fx (%s)", out.laserScale, out.scaleSource)
        } else if (out.laserPoints > 0) {
            parts += String.format(Locale.US, "scale %.3fx", out.laserScale)
        }
        if (out.maskFiltered) parts += "masked"
        return parts.joinToString(" · ")
    }

    /**
     * Mode 1 — Painted Laser (Skip MVS): keeps 100% of calibrated BA+P2Pl laser points and paints
     * every point with glare-free HD RGB from Pre-Scan photos (~3–6 s, zero U2Net / SfM / MVS).
     */
    private fun paintLaserCloudOnly(scan: Scan) {
        if (scan.kind() != ScanKind.FUSED) {
            state.value = state.value.copy(
                phase = "ready",
                scanKind = scan.kind(),
                status = "Painted Laser unavailable for ${scan.kind().badge} scan",
                detail = "No laser sweep data was captured in ${scan.name}",
            )
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        autoFuseCloudAfterRecon = false
        state.value = state.value.copy(
            phase = "training",
            scanKind = ScanKind.FUSED,
            progress = 0f,
            status = "Painted Laser (no MVS)…",
            detail = "Painting 100% of calibrated laser points from Pre-Scan HD photos for ${scan.name}",
        )
        scope.launch(Dispatchers.Default) {
            val res = runCatching {
                LaserMvsFusion.paintLaserOnly(
                    scan = scan,
                    splatsDir = File(filesDir, "splats"),
                    preferredVoxelMm = settings.fusionVoxelMm,
                    generateStl = false,
                ) { fraction, msg ->
                    state.value = state.value.copy(progress = fraction, detail = msg)
                }
            }
            withContext(Dispatchers.Main) {
                res.onSuccess { out ->
                    val cloudPath = out.editableCloudPlyFile?.absolutePath ?: out.cloudPlyFile.absolutePath
                    val splatName = out.previewSplatFile?.takeIf { it.isFile }?.name
                    val laserPlyPath = out.laserRefinedPlyFile?.takeIf { it.isFile && it.length() > 0L }?.absolutePath
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 1f,
                        status = "Painted Laser cloud ready (100% laser, no MVS) — Edit / Crop, then Build STL",
                        detail = formatFusionSummary(out),
                        fusedCloudPly = cloudPath,
                        fusedCloudSplat = splatName,
                        laserOnlyPly = laserPlyPath,
                        hasMasks = false,
                    )
                }.onFailure { err ->
                    Log.e("Pipeline", "Painted laser cloud failed", err)
                    state.value = state.value.copy(
                        phase = "ready",
                        progress = 0f,
                        status = "Painted Laser failed",
                        detail = err.message ?: err.javaClass.simpleName,
                    )
                }
            }
        }
    }

    /**
     * Mode 2 — Full Fusion (Laser + Gap-Fill MVS, zero U2Net masks): runs BA + CasDiffMVS when
     * `dense.ply` has not been built yet, then fuses 100% of laser points + C1-anchored gap-fill MVS.
     */
    private fun startFullFusionNoMasks(scan: Scan) {
        if (scan.kind() != ScanKind.FUSED) {
            fuseCloudOnly(scan)
            return
        }
        val hasRecon = File(scan.dir, "sparse/0/images.txt").isFile &&
            (scan.dense.isFile || scan.sparse.isFile)
        if (hasRecon) {
            fuseCloudOnly(scan)
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        autoFuseCloudAfterRecon = true
        // Remove any leftover mask PNGs so Full Fusion runs completely unmasked.
        File(scan.dir, "masks").takeIf { it.isDirectory }?.deleteRecursively()
        ReconstructionService.start(this, scan)
        state.value = state.value.copy(
            phase = "reconstructing",
            scanKind = ScanKind.FUSED,
            progress = 0f,
            status = "Full Fusion (1/2): BA + Dense MVS",
            detail = "Running unmasked CasDiffMVS on Pre-Scan photos for ${scan.name}",
            hasMasks = false,
        )
    }

    /**
     * Fast Cloud-First fusion (~5-10 s): aligns Pass-2 laser sweeps (preserving 100% of calibrated
     * laser points + glare-free Pre-Scan HD RGB) with gap-fill-only C1-anchored MVS and exports an
     * editable Z-up oriented binary `.ply` BEFORE meshing to `.stl`.
     */
    private fun fuseCloudOnly(scan: Scan) {
        if (scan.kind() != ScanKind.FUSED) {
            state.value = state.value.copy(
                phase = "ready",
                scanKind = scan.kind(),
                status = "Fusion unavailable for ${scan.kind().badge} scan",
                detail = "No laser sweep data was captured in ${scan.name}",
            )
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        autoFuseCloudAfterRecon = false
        state.value = state.value.copy(
            phase = "training",
            scanKind = ScanKind.FUSED,
            progress = 0f,
            status = "Full Fusion (2/2): Fusing 100% laser + gap-fill MVS…",
            detail = "Preserving all laser sweeps + C1-anchored gap-fill MVS for ${scan.name}",
        )
        scope.launch(Dispatchers.Default) {
            val res = runCatching {
                LaserMvsFusion.fuse(
                    scan = scan,
                    splatsDir = File(filesDir, "splats"),
                    preferredVoxelMm = settings.fusionVoxelMm,
                    splatPly = null,
                    allowExistingSplatFallback = false,
                    generateStl = false,
                    useMasks = false,
                ) { fraction, msg ->
                    state.value = state.value.copy(progress = fraction, detail = msg)
                }
            }
            withContext(Dispatchers.Main) {
                res.onSuccess { out ->
                    val cloudPath = out.editableCloudPlyFile?.absolutePath ?: out.cloudPlyFile.absolutePath
                    val splatName = out.previewSplatFile?.takeIf { it.isFile }?.name
                    val laserPlyPath = out.laserRefinedPlyFile?.takeIf { it.isFile && it.length() > 0L }?.absolutePath
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 1f,
                        status = "Editable fused cloud ready — Edit / Crop, then Build STL",
                        detail = formatFusionSummary(out),
                        fusedCloudPly = cloudPath,
                        fusedCloudSplat = splatName,
                        laserOnlyPly = laserPlyPath,
                    )
                }.onFailure { err ->
                    Log.e("Pipeline", "Laser+MVS cloud fusion failed", err)
                    state.value = state.value.copy(
                        phase = "ready",
                        progress = 0f,
                        status = "Cloud fusion failed",
                        detail = err.message ?: err.javaClass.simpleName,
                    )
                }
            }
        }
    }

    /**
     * Meshes the latest editable fused `.ply` (preferring any user-cropped `fused-<scan>-cropped*.ply`
     * from SplatViewerActivity) into an exact-mm upright binary `.stl` via NativePoissonMesher
     * (Screened Poisson + Kazhdan SurfaceTrimmer density trimming).
     */
    private fun buildStlFromCloud(scan: Scan) {
        val cloudFile = latestEditableFusedPly(scan)
        if (cloudFile == null || !cloudFile.isFile) {
            fuseCloudOnly(scan)
            return
        }
        lastScan = scan
        scanDir = scan.dir
        autoRunResplatAfterRecon = false
        val exports = File(scan.dir, "exports").apply { mkdirs() }
        val stlOut = File(exports, "fused-mesh.stl")
        val meshPlyOut = File(exports, "fused-mesh.ply")
        state.value = state.value.copy(
            phase = "training",
            scanKind = ScanKind.FUSED,
            progress = 0f,
            status = "Building STL from ${cloudFile.name}…",
            detail = "Screened Poisson + density trimming (~${String.format(Locale.US, "%.2g", settings.fusionVoxelMm)} mm target)",
            fusedCloudPly = cloudFile.absolutePath,
        )
        scope.launch(Dispatchers.Default) {
            val res = runCatching {
                LaserMvsFusion.meshFromCloudPly(
                    cloudPly = cloudFile,
                    stlOut = stlOut,
                    meshPlyOut = meshPlyOut,
                    preferredVoxelMm = settings.fusionVoxelMm,
                    poissonMaxDepth = settings.poissonMaxDepth,
                    poissonTrimLevel = settings.poissonTrimLevel,
                    poissonSamplesPerNode = settings.poissonSamplesPerNode,
                    poissonPointWeight = settings.poissonPointWeight,
                    poissonDegree = settings.poissonDegree,
                    poissonBoundary = settings.poissonBoundary,
                    poissonScale = settings.poissonScale,
                    poissonHoleFillRatio = settings.poissonHoleFillRatio,
                    poissonIslandRatio = settings.poissonIslandRatio,
                ) { fraction, msg ->
                    state.value = state.value.copy(progress = fraction, detail = msg)
                }
            }
            withContext(Dispatchers.Main) {
                res.onSuccess { out ->
                    val stlPath = out.stlFile.takeIf { it.isFile && it.length() > 84L && out.triangles > 0 }?.absolutePath
                    val authorityTag = if (out.laserPoints > 0 || out.mvsPoints > 0 || out.splatPoints > 0) {
                        val buckets = ArrayList<String>(3)
                        if (out.laserPoints > 0) buckets += "${out.laserPoints} laser"
                        if (out.mvsPoints > 0) buckets += "${out.mvsPoints} MVS"
                        if (out.splatPoints > 0) buckets += "${out.splatPoints} splat"
                        " (${buckets.joinToString(" / ")})"
                    } else ""
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 1f,
                        status = if (stlPath != null) "STL mesh ready (${out.triangles} tris)" else "STL mesh was empty",
                        detail = String.format(
                            Locale.US,
                            "From %s · %,d pts%s · %.2g mm voxels",
                            cloudFile.name, out.inputPoints, authorityTag, out.voxelMm,
                        ),
                        fusedStl = stlPath,
                        fusedCloudPly = cloudFile.absolutePath,
                    )
                }.onFailure { err ->
                    Log.e("Pipeline", "Build STL from cloud PLY failed", err)
                    state.value = state.value.copy(
                        phase = "done",
                        progress = 0f,
                        status = "Build STL failed",
                        detail = err.message ?: err.javaClass.simpleName,
                    )
                }
            }
        }
    }

    private fun sendOrShareStl(stlPath: String) {
        if (hasTrioSlicerPlate()) {
            val intent = Intent().setClassName(packageName, "com.tomppi.enderslicer.MainActivity")
                .addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                .putExtra(EXTRA_IMPORT_STL_PATH, stlPath)
            runCatching {
                startActivity(intent)
                finish()
            }.onFailure { e ->
                state.value = state.value.copy(
                    status = "Could not open plate",
                    detail = e.message ?: e.javaClass.simpleName,
                )
            }
            return
        }
        val file = File(stlPath)
        if (!file.isFile || file.length() <= 0L) {
            state.value = state.value.copy(status = "STL export failed", detail = "File not found: ${file.name}")
            return
        }
        scope.launch(Dispatchers.IO) {
            val relDir = Environment.DIRECTORY_DOWNLOADS + "/" + com.rawmechatronics.easyscanner.SessionExport.DOWNLOADS_DIR
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, file.name)
                put(MediaStore.Downloads.MIME_TYPE, "model/stl")
                put(MediaStore.Downloads.RELATIVE_PATH, relDir)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            var uri: Uri? = null
            val error = runCatching {
                val inserted = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values)
                    ?: throw IOException("MediaStore refused the entry")
                uri = inserted
                contentResolver.openOutputStream(inserted)!!.use { out -> file.inputStream().use { it.copyTo(out) } }
                contentResolver.update(inserted, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
            }.exceptionOrNull()
            if (error != null) uri?.let { contentResolver.delete(it, null, null) }
            withContext(Dispatchers.Main) {
                val savedUri = uri
                if (error != null || savedUri == null) {
                    state.value = state.value.copy(status = "Could not save STL", detail = error?.message ?: "MediaStore save failed")
                } else {
                    state.value = state.value.copy(
                        status = "Saved STL",
                        detail = "Download/${com.rawmechatronics.easyscanner.SessionExport.DOWNLOADS_DIR}/${file.name}",
                    )
                    val send = Intent(Intent.ACTION_SEND)
                        .setType("model/stl")
                        .putExtra(Intent.EXTRA_STREAM, savedUri)
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    runCatching { startActivity(Intent.createChooser(send, "Share STL Mesh")) }
                }
            }
        }
    }

    private fun exportScanForPc(scan: Scan) {
        val prevPhase = state.value.phase
        state.value = state.value.copy(
            status = "Exporting PC dataset…",
            detail = "Packing ${scan.name} for COLMAP / Postshot / CloudCompare",
            progress = 0.05f,
        )
        scope.launch(Dispatchers.IO) {
            val res = runCatching {
                PcDatasetExporter.exportZipToDownloads(this@PipelineActivity, scan) { frac, msg ->
                    runOnUiThread {
                        state.value = state.value.copy(progress = frac, detail = msg)
                    }
                }
            }
            withContext(Dispatchers.Main) {
                res.onSuccess { out ->
                    val s = out.stats
                    val parts = ArrayList<String>(4)
                    if (s.images > 0) parts += "${s.images} images"
                    if (s.hasColmap) parts += "COLMAP sparse/0"
                    if (s.masks > 0) parts += "${s.masks} masks"
                    if (s.hasDensePly) parts += "dense.ply"
                    state.value = state.value.copy(
                        phase = prevPhase,
                        progress = 1f,
                        status = "Saved Download/${out.relativePath}",
                        detail = "${mb(out.bytes)} (${parts.joinToString(" · ")})",
                    )
                    val send = Intent(Intent.ACTION_SEND)
                        .setType("application/zip")
                        .putExtra(Intent.EXTRA_STREAM, out.uri)
                        .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                    runCatching { startActivity(Intent.createChooser(send, "Share PC COLMAP Dataset")) }
                }.onFailure { err ->
                    Log.e("Pipeline", "PC dataset export failed", err)
                    state.value = state.value.copy(
                        phase = prevPhase,
                        status = "PC export failed",
                        detail = err.message ?: err.javaClass.simpleName,
                    )
                }
            }
        }
    }

    private fun openSplat3DView(ply: File, startCrop: Boolean = false) {
        val candidates = listOf(
            "com.tomppi.enderslicer.splat.SplatViewerActivity",
            "com.rawmechatronics.easyscanner.splat.SplatViewerActivity",
        )
        for (cls in candidates) {
            val ok = runCatching {
                startActivity(
                    Intent().setClassName(packageName, cls)
                        .putExtra("splat_path", ply.absolutePath)
                        .putExtra("splat_title", ply.name)
                        .putExtra("splat_start_crop", startCrop),
                )
                true
            }.getOrDefault(false)
            if (ok) return
        }
        state.value = state.value.copy(status = "3D viewer unavailable", detail = ply.name)
    }

    private fun openCloudView(splatName: String) {
        val file = File(File(filesDir, "splats"), splatName)
        val candidates = listOf(
            "com.tomppi.enderslicer.easyscan.LaserCloudViewerActivity",
            "com.rawmechatronics.easyscanner.splat.LaserCloudViewerActivity",
        )
        for (cls in candidates) {
            val ok = runCatching {
                startActivity(
                    Intent().setClassName(packageName, cls)
                        .putExtra("file", splatName)
                        .putExtra("path", file.absolutePath)
                        .putExtra("title", splatName),
                )
                true
            }.getOrDefault(false)
            if (ok) return
        }
        state.value = state.value.copy(status = "Could not open CloudView", detail = splatName)
    }

    private fun openLaserOnlyCloud(laserPly: File) {
        if (!laserPly.isFile || laserPly.length() <= 0L) return
        val base = laserPly.parentFile?.parentFile?.name ?: laserPly.nameWithoutExtension
        val splatName = "laser-ba-$base.splat"
        val target = File(File(filesDir, "splats").apply { mkdirs() }, splatName)
        if (target.isFile && target.length() > 0L) {
            openCloudView(splatName)
            return
        }
        state.value = state.value.copy(status = "Preparing laser cloud…", detail = laserPly.name)
        scope.launch(Dispatchers.Default) {
            val n = runCatching {
                com.rawmechatronics.easyscanner.SplatExporter.convert(laserPly, target, voxelMm = 0f)
            }.getOrDefault(0)
            withContext(Dispatchers.Main) {
                if (n > 0 && target.isFile) {
                    openCloudView(splatName)
                } else {
                    state.value = state.value.copy(
                        status = "Laser preview failed",
                        detail = "Could not convert ${laserPly.name} to CloudView",
                    )
                }
            }
        }
    }

    private fun mb(bytes: Long): String = String.format(Locale.US, "%.0f MB", bytes / 1048576.0)

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
    }

    @Composable
    private fun SettingsDialog(
        current: PipelineSettings,
        activeKind: ScanKind?,
        onSave: (PipelineSettings) -> Unit,
        onDismiss: () -> Unit,
    ) {
        var s by remember { mutableStateOf(current) }
        var showAdvanced by remember { mutableStateOf(false) }
        val showFusion = activeKind == null || activeKind == ScanKind.FUSED
        val showSplat = activeKind == null || activeKind == ScanKind.SPLAT_ONLY || activeKind == ScanKind.FUSED
        AlertDialog(
            onDismissRequest = onDismiss,
            title = { Text("Pipeline Settings") },
            text = {
                Column(
                    modifier = Modifier
                        .heightIn(max = 520.dp)
                        .verticalScroll(rememberScrollState()),
                ) {
                    if (showFusion) {
                        Text("Mesh Resolution (STL)", style = MaterialTheme.typography.titleSmall)
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            for (preset in listOf(0.5f, 1.0f, 1.5f)) {
                                val selected = kotlin.math.abs(s.fusionVoxelMm - preset) < 0.05f
                                if (selected) {
                                    Button(onClick = { s = s.copy(fusionVoxelMm = preset) }, modifier = Modifier.weight(1f)) {
                                        Text("${preset}mm")
                                    }
                                } else {
                                    TextButton(onClick = { s = s.copy(fusionVoxelMm = preset) }, modifier = Modifier.weight(1f)) {
                                        Text("${preset}mm")
                                    }
                                }
                            }
                        }
                        Text("Surface Closing & Trimming", style = MaterialTheme.typography.labelMedium)
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 2.dp),
                            horizontalArrangement = Arrangement.spacedBy(4.dp),
                        ) {
                            for ((label, trimVal) in listOf("Solid" to 0.0f, "Gentle" to 0.25f, "Bal" to 0.50f, "Firm" to 0.65f)) {
                                val selected = kotlin.math.abs(s.poissonTrimLevel - trimVal) < 0.04f
                                if (selected) {
                                    Button(onClick = { s = s.copy(poissonTrimLevel = trimVal) }, modifier = Modifier.weight(1f)) {
                                        Text(label)
                                    }
                                } else {
                                    TextButton(onClick = { s = s.copy(poissonTrimLevel = trimVal) }, modifier = Modifier.weight(1f)) {
                                        Text(label)
                                    }
                                }
                            }
                        }
                    }
                    if (activeKind != ScanKind.LASER_ONLY) {
                        Spacer(Modifier.height(6.dp))
                        Text("Feature Matcher (SfM)", style = MaterialTheme.typography.labelMedium)
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            val modes = listOf(
                                PipelineSettings.FEATURE_MODE_HYBRID to "Hybrid NPU",
                                PipelineSettings.FEATURE_MODE_NEURAL_ONLY to "XFeat Fast",
                                PipelineSettings.FEATURE_MODE_SIFT_ONLY to "SIFT",
                            )
                            for ((modeVal, label) in modes) {
                                if (s.sfmFeatureMode == modeVal) {
                                    Button(onClick = { s = s.copy(sfmFeatureMode = modeVal) }, modifier = Modifier.weight(1f)) {
                                        Text(label, maxLines = 1)
                                    }
                                } else {
                                    TextButton(onClick = { s = s.copy(sfmFeatureMode = modeVal) }, modifier = Modifier.weight(1f)) {
                                        Text(label, maxLines = 1)
                                    }
                                }
                            }
                        }
                    }
                    if (showSplat) {
                        Spacer(Modifier.height(6.dp))
                        Text("Splat Training Quality", style = MaterialTheme.typography.labelMedium)
                        Row(
                            modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(6.dp),
                        ) {
                            for ((label, steps) in listOf("3k Fast" to 3000, "7k Bal" to 7000, "15k HQ" to 15000)) {
                                if (s.trainSteps == steps) {
                                    Button(onClick = { s = s.copy(trainSteps = steps) }, modifier = Modifier.weight(1f)) {
                                        Text(label, maxLines = 1)
                                    }
                                } else {
                                    TextButton(onClick = { s = s.copy(trainSteps = steps) }, modifier = Modifier.weight(1f)) {
                                        Text(label, maxLines = 1)
                                    }
                                }
                            }
                        }
                    }

                    Spacer(Modifier.height(8.dp))
                    OutlinedButton(
                        onClick = { showAdvanced = !showAdvanced },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(if (showAdvanced) "▾ Hide Advanced Parameters" else "▸ Advanced Pipeline Parameters")
                    }

                    if (showAdvanced) {
                        if (showFusion) {
                            Spacer(Modifier.height(8.dp))
                            Text("Screened Poisson Solver", style = MaterialTheme.typography.titleSmall)
                            SettingsNumber("Fusion voxel (mm)", s.fusionVoxelMm) { v ->
                                s = s.copy(fusionVoxelMm = v.coerceIn(0.4f, 6.0f))
                            }
                            SettingsNumber("Poisson max depth (5-12)", s.poissonMaxDepth.toFloat()) { v ->
                                s = s.copy(poissonMaxDepth = v.toInt().coerceIn(5, 12))
                            }
                            SettingsNumber("Density trim (0=solid .. 1.0)", s.poissonTrimLevel) { v ->
                                s = s.copy(poissonTrimLevel = v.coerceIn(0f, 1f))
                            }
                            SettingsNumber("Smoothness (samples/node 1-40)", s.poissonSamplesPerNode) { v ->
                                s = s.copy(poissonSamplesPerNode = v.coerceIn(1f, 40f))
                            }
                            SettingsNumber("Point fidelity (weight 0-16)", s.poissonPointWeight) { v ->
                                s = s.copy(poissonPointWeight = v.coerceIn(0f, 16f))
                            }
                            SettingsToggle("Quadratic B-spline (smoother, slower)", s.poissonDegree >= 2) { q ->
                                s = s.copy(poissonDegree = if (q) 2 else 1)
                            }
                            SettingsToggle("Dirichlet boundary (tight closed shell)", s.poissonBoundary == 1) { d ->
                                s = s.copy(poissonBoundary = if (d) 1 else 0)
                            }
                            SettingsNumber("Bounding padding scale (1.05-2.0)", s.poissonScale) { v ->
                                s = s.copy(poissonScale = v.coerceIn(1.05f, 2.0f))
                            }
                            SettingsNumber("Hole fill ratio % (0-5)", s.poissonHoleFillRatio * 100f) { v ->
                                s = s.copy(poissonHoleFillRatio = (v / 100f).coerceIn(0f, 0.05f))
                            }
                            SettingsNumber("Island prune ratio % (0-10)", s.poissonIslandRatio * 100f) { v ->
                                s = s.copy(poissonIslandRatio = (v / 100f).coerceIn(0f, 0.10f))
                            }
                        }
                        if (activeKind != ScanKind.LASER_ONLY) {
                            Spacer(Modifier.height(8.dp))
                            Text("SfM & Dense MVS (Parallax)", style = MaterialTheme.typography.titleSmall)
                            SettingsNumber("Feature side", s.sfmFeatureSide.toFloat()) { v -> s = s.copy(sfmFeatureSide = v.toInt().coerceAtLeast(256)) }
                            SettingsNumber("Max features", s.sfmMaxFeatures.toFloat()) { v -> s = s.copy(sfmMaxFeatures = v.toInt().coerceAtLeast(100)) }
                            SettingsNumber("Match window", s.sfmMatchWindow.toFloat()) { v -> s = s.copy(sfmMatchWindow = v.toInt().coerceIn(1, 50)) }
                            SettingsNumber("Ratio test", s.sfmRatio) { v -> s = s.copy(sfmRatio = v) }
                            SettingsNumber("Max reproj (px)", s.sfmMaxReproj) { v -> s = s.copy(sfmMaxReproj = v) }
                            SettingsNumber("Min tri angle", s.sfmMinTriAngle) { v -> s = s.copy(sfmMinTriAngle = v) }
                            SettingsToggle("Dense stereo", s.sfmDense) { v -> s = s.copy(sfmDense = v) }
                            SettingsNumber("Dense side", s.sfmDenseMaxSide.toFloat()) { v -> s = s.copy(sfmDenseMaxSide = v.toInt().coerceAtLeast(256)) }
                            SettingsNumber("Dense images", s.sfmDenseMaxImages.toFloat()) { v -> s = s.copy(sfmDenseMaxImages = v.toInt().coerceIn(1, 200)) }
                            SettingsToggle("Rolling shutter", s.sfmRollingShutter) { v -> s = s.copy(sfmRollingShutter = v) }
                            SettingsNumber("Marker (mm)", s.sfmMarkerMm) { v -> s = s.copy(sfmMarkerMm = v) }
                        }
                        if (showSplat) {
                            Spacer(Modifier.height(8.dp))
                            Text("Cross3DGS Training (Vulkan)", style = MaterialTheme.typography.titleSmall)
                            SettingsNumber("Steps", s.trainSteps.toFloat()) { v -> s = s.copy(trainSteps = v.toInt().coerceIn(100, 100000)) }
                            SettingsNumber("Max splats", s.maxSplats.toFloat()) { v -> s = s.copy(maxSplats = v.toInt().coerceIn(1000, 2_000_000)) }
                            SettingsNumber("Max resolution", s.maxResolution.toFloat()) { v -> s = s.copy(maxResolution = v.toInt().coerceIn(128, 2048)) }
                            SettingsNumber("SH degree (0-3)", s.shDegree.toFloat()) { v -> s = s.copy(shDegree = v.toInt().coerceIn(0, 3)) }
                            SettingsToggle("MCMC densification", s.densityStrategy != "fixed") { v ->
                                s = s.copy(densityStrategy = if (v) "mcmc" else "fixed")
                            }
                            SettingsToggle("EGSplat evidence pruning + fixed polish", s.egsplatEvidenceGuided) { v ->
                                s = s.copy(egsplatEvidenceGuided = v)
                            }
                            SettingsNumber("SSIM weight", s.ssimWeight) { v -> s = s.copy(ssimWeight = v.coerceIn(0f, 1f)) }
                            SettingsNumber("MCMC clone offset", s.mcmcCloneOffset) { v -> s = s.copy(mcmcCloneOffset = v.coerceIn(0.05f, 2f)) }
                            SettingsNumber("MCMC grad sampling", s.mcmcGradientSampling) { v -> s = s.copy(mcmcGradientSampling = v.coerceIn(0.1f, 5f)) }
                        }
                        if (activeKind != ScanKind.LASER_ONLY) {
                            Spacer(Modifier.height(8.dp))
                            Text("Legacy Masking (U2Net NPU / GrabCut)", style = MaterialTheme.typography.titleSmall)
                            SettingsToggle("Use U2Net masks (manual sessions)", s.useMasks) { v -> s = s.copy(useMasks = v) }
                            SettingsToggle("Flip TTA", s.maskTta) { v -> s = s.copy(maskTta = v) }
                            SettingsToggle("Two-pass crop", s.maskTwoPass) { v -> s = s.copy(maskTwoPass = v) }
                            SettingsNumber("Crop margin", s.maskCropMargin) { v -> s = s.copy(maskCropMargin = v.coerceIn(1f, 3f)) }
                            SettingsNumber("Mask threshold", s.maskThreshold) { v -> s = s.copy(maskThreshold = v.coerceIn(0.2f, 0.9f)) }
                            SettingsNumber("Guided radius", s.maskGuidedRadius.toFloat()) { v -> s = s.copy(maskGuidedRadius = v.toInt().coerceIn(1, 20)) }
                            SettingsNumber("Close px", s.maskClosePx.toFloat()) { v -> s = s.copy(maskClosePx = v.toInt().coerceIn(0, 9)) }
                        }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { onSave(s) }) { Text("Save") } },
            dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
        )
    }

    @Composable
    private fun OutlinedText(
        text: String,
        style: TextStyle = MaterialTheme.typography.bodyMedium,
        color: Color = Color.White,
    ) {
        Text(
            text = text,
            style = style.copy(shadow = Shadow(color = Color.Black, offset = Offset(0f, 0f), blurRadius = 6f)),
            color = color,
        )
    }

    @Composable
    private fun SettingsNumber(label: String, value: Float, onChange: (Float) -> Unit) {
        val initial = if (value == value.toInt().toFloat()) value.toInt().toString() else value.toString()
        var textValue by remember(value) { mutableStateOf(initial) }
        OutlinedTextField(
            value = textValue,
            onValueChange = { input ->
                textValue = input
                input.toFloatOrNull()?.let(onChange)
            },
            label = { Text(label) },
            singleLine = true,
            modifier = Modifier.fillMaxWidth(),
        )
    }

    @Composable
    private fun SettingsToggle(label: String, value: Boolean, onChange: (Boolean) -> Unit) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(label, modifier = Modifier.weight(1f))
            Switch(checked = value, onCheckedChange = onChange)
        }
    }

    @Composable
    private fun MaskPromptScreen(
        image: ImageBitmap?,
        points: List<Pair<Float, Float>>,
        negatives: List<Pair<Float, Float>>,
        previewBitmap: Bitmap?,
        onTap: (Pair<Float, Float>) -> Unit,
        onLongPress: (Pair<Float, Float>) -> Unit,
    ) {
        BoxWithConstraints(
            modifier = Modifier
                .fillMaxSize()
                .background(Color.Black),
        ) {
            val boxWidth = constraints.maxWidth.toFloat()
            val boxHeight = constraints.maxHeight.toFloat()
            if (image == null) {
                Text("Loading keyframe…", color = Color.White, modifier = Modifier.align(Alignment.Center))
            } else {
                val scale = minOf(boxWidth / image.width, boxHeight / image.height)
                val displayWidth = image.width * scale
                val displayHeight = image.height * scale
                val offsetX = (boxWidth - displayWidth) / 2f
                val offsetY = (boxHeight - displayHeight) / 2f
                Image(
                    bitmap = image,
                    contentDescription = null,
                    modifier = Modifier.fillMaxSize(),
                    contentScale = ContentScale.Fit,
                )
                if (previewBitmap != null) {
                    Image(
                        bitmap = previewBitmap.asImageBitmap(),
                        contentDescription = "Mask preview",
                        modifier = Modifier.fillMaxSize(),
                        contentScale = ContentScale.Fit,
                    )
                }
                Box(
                    modifier = Modifier
                        .fillMaxSize()
                        .pointerInput(Unit) {
                            detectTapGestures(
                                onTap = { tap ->
                                    onTap(
                                        ((tap.x - offsetX) / displayWidth).coerceIn(0f, 1f) to
                                            ((tap.y - offsetY) / displayHeight).coerceIn(0f, 1f),
                                    )
                                },
                                onLongPress = { tap ->
                                    onLongPress(
                                        ((tap.x - offsetX) / displayWidth).coerceIn(0f, 1f) to
                                            ((tap.y - offsetY) / displayHeight).coerceIn(0f, 1f),
                                    )
                                },
                            )
                        },
                )
                Canvas(modifier = Modifier.fillMaxSize()) {
                    for (pt in points) {
                        val c = Offset(offsetX + pt.first * displayWidth, offsetY + pt.second * displayHeight)
                        drawCircle(Color(0xFF00E676), radius = 14f, center = c)
                        drawCircle(Color.White, radius = 6f, center = c)
                    }
                    for (pt in negatives) {
                        val c = Offset(offsetX + pt.first * displayWidth, offsetY + pt.second * displayHeight)
                        drawCircle(Color(0xFFFF5252), radius = 14f, center = c)
                        drawContext.canvas.nativeCanvas.drawText(
                            "-",
                            c.x - 8f,
                            c.y + 12f,
                            android.graphics.Paint().apply {
                                color = android.graphics.Color.WHITE
                                textSize = 42f
                                isAntiAlias = true
                            },
                        )
                    }
                }
                Text(
                    "Press Auto mask first, then tap parts to adjust",
                    color = Color.White,
                    modifier = Modifier
                        .align(Alignment.TopCenter)
                        .padding(top = 18.dp),
                )
            }
        }
    }

    companion object {
        const val EXTRA_EASYSCAN_SESSION = "com.tomppi.splatproto.EASYSCAN_SESSION"
        const val EXTRA_SCAN_DIR = "com.tomppi.splatproto.SCAN_DIR"
        const val EXTRA_ACTION = "com.tomppi.splatproto.ACTION"
        const val EXTRA_SPLAT_ONLY = "com.tomppi.splatproto.SPLAT_ONLY"
        const val EXTRA_MARKER_SIZE_MM = "com.tomppi.splatproto.MARKER_SIZE_MM"
        const val EXTRA_IMPORT_STL_PATH = "com.tomppi.enderslicer.IMPORT_STL_PATH"
        const val EXTRA_BENCH_FILE = "com.tomppi.splatproto.BENCH_FILE"

        const val ACTION_REDO = "redo"
        const val ACTION_FUSE_TRAIN = "fuse_train"
        const val ACTION_FUSE = "fuse"
        const val ACTION_TRAIN = "train"
        const val ACTION_EXPORT_PC = "export_pc"
        const val ACTION_BENCH = "bench"
    }
}
