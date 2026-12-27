package com.rawmechatronics.easyscanner.splat

import android.content.ContentValues
import android.content.Intent
import android.os.Bundle
import android.os.Environment
import android.provider.MediaStore
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.FileProvider
import com.rawmechatronics.easyscanner.AppSettings
import com.rawmechatronics.easyscanner.LiveMeshView
import com.rawmechatronics.easyscanner.PcOffloadClient
import com.rawmechatronics.easyscanner.PlyMeshLoader
import com.rawmechatronics.easyscanner.SessionExport
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Interactive Live PC Mesh Studio: streams Screened Poisson + volume-preserving Taubin
 * remeshes straight from the PC CUDA worker (`POST /jobs/{id}/remesh`) into EasyScanner's
 * OpenGL ES 3.0 [LiveMeshView] as you adjust smoothing, detail, surface lock, and trimming
 * sliders — keeping your orbit camera locked across live updates, with 1-tap PLY + STL export.
 */
class PcMeshStudioActivity : ComponentActivity() {

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var liveMeshView: LiveMeshView? = null
    private val hasFramedOnce = AtomicBoolean(false)
    private val requestGen = AtomicLong(0L)
    private var remeshJob: Job? = null

    private var jobIdArg: String = ""
    private var sessionIdArg: String = ""
    private var baseUrlArg: String = ""
    private var sessionDirArg: File? = null

    private var activeBaseUrl by mutableStateOf("")
    private var activeJobId by mutableStateOf("")
    private var meshInfo by mutableStateOf<PcOffloadClient.JobMeshInfo?>(null)
    private var connecting by mutableStateOf(true)
    private var errorText by mutableStateOf<String?>(null)

    // Live tunable parameters
    private var source by mutableStateOf("object")
    private var poissonDepth by mutableIntStateOf(9)
    private var samplesPerNode by mutableFloatStateOf(1.8f)
    private var pointWeight by mutableFloatStateOf(4.5f)
    private var trimLevel by mutableFloatStateOf(0.55f)
    private var normalSmoothPasses by mutableIntStateOf(2)
    private var voxelFuseMm by mutableFloatStateOf(0.35f)
    private var taubinIters by mutableIntStateOf(0)
    private var colorizePhotos by mutableStateOf(false)
    private var fastPreview by mutableStateOf(true)
    private var shadeMode by mutableStateOf(LiveMeshView.ShadeMode.DETAIL)

    // Live telemetry & latest mesh payload
    private var solvingLabel by mutableStateOf<String?>(null)
    private var statsBadge by mutableStateOf("Connecting to PC worker…")
    private var lastPoissonSig: String = ""
    private var lastMeshBytes: ByteArray? = null
    private var lastMeshWasFullQuality: Boolean = false
    private var saving by mutableStateOf(false)
    private var savedStlFile by mutableStateOf<File?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        jobIdArg = intent.getStringExtra(EXTRA_JOB_ID).orEmpty().trim()
        sessionIdArg = intent.getStringExtra(EXTRA_SESSION_ID).orEmpty().trim()
        baseUrlArg = intent.getStringExtra(EXTRA_BASE_URL).orEmpty().trim()
        val sDirPath = intent.getStringExtra(EXTRA_SESSION_DIR).orEmpty().trim()
        sessionDirArg = sDirPath.takeIf { it.isNotEmpty() }?.let { File(it) }?.takeIf { it.isDirectory }
        if (sessionIdArg.isEmpty()) sessionIdArg = sessionDirArg?.name.orEmpty()

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                StudioScreen()
            }
        }
        connectAndWarmCache()
    }

    override fun onResume() {
        super.onResume()
        liveMeshView?.onResume()
    }

    override fun onPause() {
        liveMeshView?.onPause()
        super.onPause()
    }

    override fun onDestroy() {
        remeshJob?.cancel()
        scope.cancel()
        super.onDestroy()
    }

    private fun connectAndWarmCache() {
        connecting = true
        errorText = null
        statsBadge = "Connecting to PC worker…"
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val settingsUrl = AppSettings.load(applicationContext).pcWorkerUrl
                    val candidateUrls = listOf(baseUrlArg, settingsUrl)
                        .filter { it.isNotBlank() }
                        .joinToString(",")
                    var jid = jobIdArg
                    var urlToTry = candidateUrls
                    if (jid.isEmpty() && sessionDirArg != null) {
                        PcOffloadClient.readSavedJobRef(sessionDirArg)?.let { (savedId, savedUrl) ->
                            jid = savedId
                            if (savedUrl.isNotBlank()) urlToTry = "$savedUrl,$candidateUrls"
                        }
                    }
                    if (jid.isEmpty() && sessionIdArg.isNotEmpty()) {
                        val resolved = PcOffloadClient.resolveJobBySessionId(urlToTry, sessionIdArg)
                        if (resolved != null) {
                            jid = resolved.first
                            urlToTry = resolved.second
                        }
                    }
                    if (jid.isEmpty()) {
                        throw IllegalStateException(
                            "No PC reconstruction job found for ${sessionIdArg.ifEmpty { "this scan" }}. Process it on the PC GPU worker first.",
                        )
                    }
                    PcOffloadClient.fetchJobMeshInfo(urlToTry, jid)
                }
            }
            connecting = false
            res.onSuccess { info ->
                meshInfo = info
                activeJobId = info.jobId
                activeBaseUrl = info.baseUrl
                if (sessionIdArg.isEmpty()) sessionIdArg = info.sessionId
                source = info.defaultSource
                colorizePhotos = info.isFusion
                hasFramedOnce.set(false)
                triggerLiveRemesh(forceImmediate = true)
            }.onFailure { err ->
                errorText = err.message ?: "Could not connect to PC worker"
                statsBadge = "Offline"
            }
        }
    }

    private fun currentParams(
        depthOverride: Int = poissonDepth,
        voxelOverride: Float = voxelFuseMm,
        saveAs: String = "",
    ): PcOffloadClient.RemeshParams = PcOffloadClient.RemeshParams(
        source = source,
        poissonDepth = depthOverride,
        samplesPerNode = samplesPerNode,
        pointWeight = pointWeight,
        trimLevel = trimLevel,
        normalSmoothPasses = normalSmoothPasses,
        voxelFuseMm = voxelOverride,
        minVoxelHits = 1,
        taubinIters = taubinIters,
        colorize = colorizePhotos,
        saveAs = saveAs,
    )

    private fun poissonSignature(depth: Int, voxel: Float): String =
        "$source|$depth|${(samplesPerNode * 10).roundToInt()}|${(pointWeight * 10).roundToInt()}|" +
            "${(trimLevel * 100).roundToInt()}|$normalSmoothPasses|${(voxel * 100).roundToInt()}|$colorizePhotos"

    private fun triggerLiveRemesh(forceImmediate: Boolean = false) {
        val jid = activeJobId
        val base = activeBaseUrl
        if (jid.isEmpty() || base.isEmpty()) return

        val myGen = requestGen.incrementAndGet()
        remeshJob?.cancel()
        savedStlFile = null

        val targetDepth = poissonDepth
        val targetVoxel = voxelFuseMm
        val targetSig = poissonSignature(targetDepth, targetVoxel)
        val taubinOnly = (targetSig == lastPoissonSig) && lastMeshBytes != null
        val wantTwoStage = !taubinOnly && fastPreview && targetDepth > 7

        remeshJob = scope.launch {
            if (!forceImmediate) {
                delay(if (taubinOnly) 160L else 240L)
            }
            if (requestGen.get() != myGen) return@launch

            if (wantTwoStage) {
                val prevDepth = min(targetDepth, 7)
                val prevVoxel = max(targetVoxel, 0.55f)
                solvingLabel = "Fast Preview (d=$prevDepth)…"
                val prevOk = runSingleRemeshPass(
                    myGen = myGen,
                    baseUrl = base,
                    jobId = jid,
                    params = currentParams(depthOverride = prevDepth, voxelOverride = prevVoxel),
                    isFullQuality = false,
                )
                if (!prevOk || requestGen.get() != myGen) return@launch
                // Wait briefly before launching full-detail refinement so continued dragging stays snappy.
                delay(650L)
                if (requestGen.get() != myGen) return@launch
            }

            solvingLabel = if (taubinOnly) {
                "Smoothing ($taubinIters passes)…"
            } else {
                "Solving Depth $targetDepth…"
            }
            runSingleRemeshPass(
                myGen = myGen,
                baseUrl = base,
                jobId = jid,
                params = currentParams(depthOverride = targetDepth, voxelOverride = targetVoxel),
                isFullQuality = true,
            )
            if (requestGen.get() == myGen) {
                solvingLabel = null
            }
        }
    }

    private suspend fun runSingleRemeshPass(
        myGen: Long,
        baseUrl: String,
        jobId: String,
        params: PcOffloadClient.RemeshParams,
        isFullQuality: Boolean,
    ): Boolean {
        val outcome = withContext(Dispatchers.IO) {
            runCatching {
                val res = PcOffloadClient.requestLiveRemesh(baseUrl, jobId, params)
                if (res.superseded || res.plyBytes.isEmpty()) return@runCatching res to null
                val meshData = PlyMeshLoader.parseBinaryPlyToMeshData(res.plyBytes)
                    ?: throw IllegalStateException("Could not parse streamed mesh PLY (${res.plyBytes.size} B)")
                res to meshData
            }
        }
        if (requestGen.get() != myGen) return false
        var ok = false
        outcome.onSuccess { (res, mesh) ->
            if (res.superseded || mesh == null) return@onSuccess
            val needReframe = !hasFramedOnce.getAndSet(true)
            liveMeshView?.updateMesh(mesh, PlyMeshLoader.Z_UP_REF_POSE, reframe = needReframe)
            lastMeshBytes = res.plyBytes
            lastMeshWasFullQuality = isFullQuality
            if (isFullQuality) {
                lastPoissonSig = poissonSignature(params.poissonDepth, params.voxelFuseMm)
            }
            errorText = null
            val triK = if (res.triangles >= 1000) String.format(Locale.US, "%.1fK", res.triangles / 1000.0) else "${res.triangles}"
            val timeStr = if (res.solveMs >= 1000L) String.format(Locale.US, "%.1fs", res.solveMs / 1000.0) else "${res.solveMs}ms"
            val tag = when {
                !isFullQuality -> "Preview d${res.depth}"
                res.cacheHit -> "Smooth cache"
                else -> "Full d${res.depth}"
            }
            statsBadge = "$tag · $triK tris · $timeStr"
            ok = true
        }.onFailure { err ->
            errorText = err.message ?: "Remesh failed"
            solvingLabel = null
        }
        return ok
    }

    private fun saveTunedMesh() {
        val jid = activeJobId
        val base = activeBaseUrl
        if (jid.isEmpty() || base.isEmpty() || saving) return
        saving = true
        solvingLabel = "Exporting PLY + STL…"
        scope.launch {
            val out = withContext(Dispatchers.IO) {
                runCatching {
                    val stem = if (source == "object") "object-tuned" else "laser-tuned"
                    val plyName = "$stem.ply"
                    val stlName = "$stem.stl"
                    // Ensure we save the exact full-quality mesh with current sliders (also persists on PC worker).
                    val res = PcOffloadClient.requestLiveRemesh(
                        baseUrl = base,
                        jobId = jid,
                        params = currentParams(saveAs = plyName),
                    )
                    val bytes = res.plyBytes
                    if (bytes.size < 64) throw IllegalStateException("Empty mesh returned on save")

                    val sid = sessionIdArg.ifBlank { jid }
                    val splatsDir = File(filesDir, "splats").apply { mkdirs() }
                    val libPly = File(splatsDir, "$sid-$plyName")
                    libPly.writeBytes(bytes)

                    sessionDirArg?.takeIf { it.isDirectory }?.let { sdir ->
                        runCatching { File(sdir, plyName).writeBytes(bytes) }
                    }
                    copyBytesToDownloads(bytes, sid, plyName, "application/octet-stream")

                    // Convert streamed binary PLY straight into metric binary STL for TrioSlicer!
                    val scansDir = File(filesDir, "scans").apply { mkdirs() }
                    val stlFile = File(scansDir, "$sid-$stlName")
                    val conv = PointCloudToMeshConverter.tryConvertTriangleMeshPlyToStl(libPly, stlFile)
                    if (conv != null && stlFile.isFile && stlFile.length() > 84L) {
                        sessionDirArg?.takeIf { it.isDirectory }?.let { sdir ->
                            runCatching { stlFile.copyTo(File(sdir, stlName), overwrite = true) }
                        }
                        copyBytesToDownloads(stlFile.readBytes(), sid, stlName, "model/stl")
                    }
                    Triple(libPly, stlFile.takeIf { it.isFile && it.length() > 84L }, res.triangles)
                }
            }
            saving = false
            solvingLabel = null
            out.onSuccess { (plyFile, stlFile, tris) ->
                savedStlFile = stlFile
                val msg = if (stlFile != null) {
                    "Saved ${plyFile.name} + ${stlFile.name} (${tris} tris) to Downloads"
                } else {
                    "Saved ${plyFile.name} (${tris} tris) to Downloads"
                }
                statsBadge = msg
                Toast.makeText(this@PcMeshStudioActivity, msg, Toast.LENGTH_LONG).show()
            }.onFailure { err ->
                Toast.makeText(this@PcMeshStudioActivity, "Export failed: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun copyBytesToDownloads(bytes: ByteArray, sessionSubdir: String, fileName: String, mime: String) {
        runCatching {
            val relPath = "${Environment.DIRECTORY_DOWNLOADS}/${SessionExport.DOWNLOADS_DIR}/$sessionSubdir"
            val values = ContentValues().apply {
                put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                put(MediaStore.Downloads.MIME_TYPE, mime)
                put(MediaStore.Downloads.RELATIVE_PATH, relPath)
                put(MediaStore.Downloads.IS_PENDING, 1)
            }
            val uri = contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return
            contentResolver.openOutputStream(uri)?.use { it.write(bytes) }
            contentResolver.update(uri, ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) }, null, null)
        }
    }

    private fun shareFile(file: File, mime: String) {
        runCatching {
            val uri = FileProvider.getUriForFile(this, "$packageName.fileprovider", file)
            val send = Intent(Intent.ACTION_SEND)
                .setType(mime)
                .putExtra(Intent.EXTRA_STREAM, uri)
                .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            startActivity(Intent.createChooser(send, "Share ${file.name}"))
        }.onFailure {
            Toast.makeText(this, "Could not share ${file.name}: ${it.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun applyPreset(
        depth: Int,
        spn: Float,
        pw: Float,
        trim: Float,
        nsmooth: Int,
        vfuse: Float,
        taubin: Int,
    ) {
        poissonDepth = depth
        samplesPerNode = spn
        pointWeight = pw
        trimLevel = trim
        normalSmoothPasses = nsmooth
        voxelFuseMm = vfuse
        taubinIters = taubin
        triggerLiveRemesh(forceImmediate = true)
    }

    @Composable
    private fun StudioScreen() {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xFF0A0D14))
                .statusBarsPadding(),
        ) {
            // ── Top Viewport (~56% height) ──
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1.25f)
                    .background(Color(0xFF0B0E16)),
            ) {
                AndroidView(
                    factory = { ctx ->
                        LiveMeshView(ctx).apply {
                            viewMode = LiveMeshView.ViewMode.ORBIT
                            shadeMode = this@PcMeshStudioActivity.shadeMode
                            liveMeshView = this
                        }
                    },
                    update = { v ->
                        v.shadeMode = shadeMode
                    },
                    modifier = Modifier.fillMaxSize(),
                )

                // Top floating bar: Back, Title, Save PLY+STL
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .align(Alignment.TopCenter)
                        .background(Color(0xB3090C12))
                        .padding(horizontal = 10.dp, vertical = 8.dp),
                ) {
                    ChipBtn("← Back", Color(0xFFCBD5E1)) { finish() }
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Live Mesh Studio (PC)",
                            color = Color.White,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = sessionIdArg.ifEmpty { activeJobId },
                            color = Color(0xFF94A3B8),
                            fontSize = 11.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    savedStlFile?.let { stl ->
                        ChipBtn("Share STL", Color(0xFF7DD3FC)) { shareFile(stl, "model/stl") }
                    }
                    Button(
                        onClick = { saveTunedMesh() },
                        enabled = !connecting && !saving && activeJobId.isNotEmpty(),
                        shape = RoundedCornerShape(10.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = Color(0xFF10B981),
                            contentColor = Color(0xFF042F2E),
                        ),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                        modifier = Modifier.height(34.dp),
                    ) {
                        Text(if (saving) "Saving…" else "Save PLY+STL", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }

                // Live status pill (bottom-left of viewport)
                Surface(
                    color = Color(0xCC0D121D),
                    shape = RoundedCornerShape(10.dp),
                    border = BorderStroke(1.dp, if (errorText != null) Color(0x88F43F5E) else Color(0x3338BDF8)),
                    modifier = Modifier
                        .align(Alignment.BottomStart)
                        .padding(10.dp),
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    ) {
                        if (connecting || solvingLabel != null) {
                            CircularProgressIndicator(
                                strokeWidth = 2.dp,
                                color = Color(0xFF38BDF8),
                                modifier = Modifier.size(14.dp),
                            )
                        }
                        Text(
                            text = errorText ?: solvingLabel ?: statsBadge,
                            color = if (errorText != null) Color(0xFFFDA4AF) else Color(0xFFE2E8F0),
                            fontSize = 11.5.sp,
                            fontWeight = FontWeight.Medium,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }

                // Shading mode + Reframe pills (bottom-right of viewport)
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(10.dp),
                ) {
                    LiveMeshView.ShadeMode.entries.forEach { mode ->
                        val sel = shadeMode == mode
                        ChipBtn(
                            label = mode.label,
                            textColor = if (sel) Color(0xFF042F2E) else Color(0xFFCBD5E1),
                            bgColor = if (sel) Color(0xFF34D399) else Color(0xCC111827),
                        ) { shadeMode = mode }
                    }
                    ChipBtn("⌖", Color(0xFF7DD3FC), Color(0xCC111827)) {
                        hasFramedOnce.set(false)
                        val bytes = lastMeshBytes
                        if (bytes != null) {
                            PlyMeshLoader.parseBinaryPlyToMeshData(bytes)?.let { m ->
                                hasFramedOnce.set(true)
                                liveMeshView?.updateMesh(m, PlyMeshLoader.Z_UP_REF_POSE, reframe = true)
                            }
                        }
                    }
                }
            }

            // ── Bottom Live Control Deck (~44% height) ──
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1.0f)
                    .background(Color(0xFF101520))
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 14.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                val info = meshInfo
                if (errorText != null && info == null && !connecting) {
                    Button(
                        onClick = { connectAndWarmCache() },
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF38BDF8), contentColor = Color(0xFF082F49)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text("Retry PC Connection", fontWeight = FontWeight.Bold)
                    }
                }

                // Row 1: Source selector + Fast Preview toggle
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    if (info?.hasObject == true) {
                        val selObj = source == "object"
                        ChipBtn(
                            label = "Object (${info.objectPoints / 1000}K)",
                            textColor = if (selObj) Color(0xFF052E16) else Color(0xFFCBD5E1),
                            bgColor = if (selObj) Color(0xFF34D399) else Color(0xFF1E293B),
                        ) {
                            if (source != "object") {
                                source = "object"
                                hasFramedOnce.set(false)
                                triggerLiveRemesh(forceImmediate = true)
                            }
                        }
                    }
                    if (info?.hasFull == true) {
                        val selFull = source == "full"
                        ChipBtn(
                            label = "Full (${info.fullPoints / 1000}K)",
                            textColor = if (selFull) Color(0xFF082F49) else Color(0xFFCBD5E1),
                            bgColor = if (selFull) Color(0xFF38BDF8) else Color(0xFF1E293B),
                        ) {
                            if (source != "full") {
                                source = "full"
                                hasFramedOnce.set(false)
                                triggerLiveRemesh(forceImmediate = true)
                            }
                        }
                    }
                    Spacer(Modifier.weight(1f))
                    ChipBtn(
                        label = if (fastPreview) "⚡ Fast Preview ON" else "Exact Depth",
                        textColor = if (fastPreview) Color(0xFFFDE68A) else Color(0xFF94A3B8),
                        bgColor = if (fastPreview) Color(0x33F59E0B) else Color(0xFF1E293B),
                    ) { fastPreview = !fastPreview }
                }

                // Row 2: One-tap Presets
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .horizontalScroll(rememberScrollState()),
                ) {
                    ChipBtn("Crisp", Color(0xFF7DD3FC)) {
                        applyPreset(depth = 10, spn = 1.4f, pw = 6.0f, trim = 0.55f, nsmooth = 1, vfuse = 0.30f, taubin = 0)
                    }
                    ChipBtn("Balanced", Color(0xFF6EE7B7)) {
                        applyPreset(depth = 10, spn = 1.8f, pw = 4.5f, trim = 0.55f, nsmooth = 2, vfuse = 0.35f, taubin = 2)
                    }
                    ChipBtn("Smooth", Color(0xFFC4B5FD)) {
                        applyPreset(depth = 9, spn = 3.5f, pw = 2.5f, trim = 0.45f, nsmooth = 4, vfuse = 0.45f, taubin = 5)
                    }
                    ChipBtn("Watertight", Color(0xFFFDE68A)) {
                        applyPreset(depth = 9, spn = 2.2f, pw = 4.0f, trim = 0.0f, nsmooth = 2, vfuse = 0.35f, taubin = 2)
                    }
                }

                // Live Sliders
                LiveSliderRow(
                    label = "Mesh Smooth (Taubin · instant)",
                    valueLabel = if (taubinIters == 0) "OFF" else "$taubinIters passes",
                    value = taubinIters.toFloat(),
                    range = 0f..12f,
                    steps = 11,
                    accent = Color(0xFF34D399),
                    onChange = {
                        val next = it.roundToInt()
                        if (next != taubinIters) {
                            taubinIters = next
                            triggerLiveRemesh(forceImmediate = false)
                        }
                    },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Detail (Octree Depth)",
                    valueLabel = "Depth $poissonDepth",
                    value = poissonDepth.toFloat(),
                    range = 7f..11f,
                    steps = 3,
                    accent = Color(0xFF38BDF8),
                    onChange = { poissonDepth = it.roundToInt() },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Poisson Smoothing (samples/node)",
                    valueLabel = String.format(Locale.US, "%.1f", samplesPerNode),
                    value = samplesPerNode,
                    range = 1.0f..12.0f,
                    steps = 21,
                    accent = Color(0xFFA78BFA),
                    onChange = { samplesPerNode = (it * 2f).roundToInt() / 2f },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Normal Smoothing",
                    valueLabel = "$normalSmoothPasses passes",
                    value = normalSmoothPasses.toFloat(),
                    range = 0f..6f,
                    steps = 5,
                    accent = Color(0xFF60A5FA),
                    onChange = { normalSmoothPasses = it.roundToInt() },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Surface Lock (point weight)",
                    valueLabel = String.format(Locale.US, "%.1f", pointWeight),
                    value = pointWeight,
                    range = 0.5f..10.0f,
                    steps = 18,
                    accent = Color(0xFF38BDF8),
                    onChange = { pointWeight = (it * 2f).roundToInt() / 2f },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Trim / Close Holes",
                    valueLabel = if (trimLevel <= 0.01f) "Watertight" else String.format(Locale.US, "%.2f", trimLevel),
                    value = trimLevel,
                    range = 0.0f..0.90f,
                    steps = 17,
                    accent = Color(0xFFFBBF24),
                    onChange = { trimLevel = (it * 20f).roundToInt() / 20f },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )
                LiveSliderRow(
                    label = "Voxel Fuse",
                    valueLabel = if (voxelFuseMm <= 0.02f) "Raw (0 mm)" else String.format(Locale.US, "%.2f mm", voxelFuseMm),
                    value = voxelFuseMm,
                    range = 0.0f..1.0f,
                    steps = 19,
                    accent = Color(0xFF94A3B8),
                    onChange = { voxelFuseMm = (it * 20f).roundToInt() / 20f },
                    onFinished = { triggerLiveRemesh(forceImmediate = false) },
                )

                if (info?.isFusion == true) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(
                            text = "Photo Vertex Colors (Fusion)",
                            color = Color(0xFFE2E8F0),
                            fontSize = 12.5.sp,
                            modifier = Modifier.weight(1f),
                        )
                        Switch(
                            checked = colorizePhotos,
                            onCheckedChange = {
                                colorizePhotos = it
                                triggerLiveRemesh(forceImmediate = true)
                            },
                        )
                    }
                }
                Spacer(Modifier.height(12.dp))
            }
        }
    }

    @Composable
    private fun LiveSliderRow(
        label: String,
        valueLabel: String,
        value: Float,
        range: ClosedFloatingPointRange<Float>,
        steps: Int,
        accent: Color,
        onChange: (Float) -> Unit,
        onFinished: () -> Unit,
    ) {
        Column(modifier = Modifier.fillMaxWidth()) {
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier.fillMaxWidth(),
            ) {
                Text(label, color = Color(0xFFCBD5E1), fontSize = 12.sp, modifier = Modifier.weight(1f))
                Text(valueLabel, color = accent, fontSize = 12.sp, fontWeight = FontWeight.Bold)
            }
            Slider(
                value = value.coerceIn(range.start, range.endInclusive),
                onValueChange = onChange,
                onValueChangeFinished = onFinished,
                valueRange = range,
                steps = steps,
                colors = SliderDefaults.colors(
                    thumbColor = accent,
                    activeTrackColor = accent,
                    inactiveTrackColor = Color(0xFF1E293B),
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(28.dp),
            )
        }
    }

    @Composable
    private fun ChipBtn(
        label: String,
        textColor: Color,
        bgColor: Color = Color(0xFF1E293B),
        onClick: () -> Unit,
    ) {
        Surface(
            color = bgColor,
            shape = RoundedCornerShape(9.dp),
            border = BorderStroke(1.dp, Color(0x26FFFFFF)),
            modifier = Modifier
                .clip(RoundedCornerShape(9.dp))
                .clickable(onClick = onClick),
        ) {
            Text(
                text = label,
                color = textColor,
                fontSize = 11.5.sp,
                fontWeight = FontWeight.SemiBold,
                maxLines = 1,
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            )
        }
    }

    companion object {
        const val EXTRA_JOB_ID = "pc_job_id"
        const val EXTRA_SESSION_ID = "session_id"
        const val EXTRA_BASE_URL = "pc_base_url"
        const val EXTRA_SESSION_DIR = "session_dir"
    }
}
