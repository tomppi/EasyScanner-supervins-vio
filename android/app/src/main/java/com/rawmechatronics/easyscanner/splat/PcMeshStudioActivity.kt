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

    enum class StudioMode(val label: String) {
        CLOUD("Point Cloud"),
        MESH("Poisson Mesh"),
    }

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var liveMeshView: LiveMeshView? = null
    private val hasFramedOnce = AtomicBoolean(false)
    private val requestGen = AtomicLong(0L)
    private var remeshJob: Job? = null

    private var jobIdArg: String = ""
    private var sessionIdArg: String = ""
    private var baseUrlArg: String = ""
    private var sessionDirArg: File? = null
    private var localPlyFileArg: File? = null
    private var localTitleArg: String = ""

    private var localViewMode by mutableStateOf(false)
    private var studioMode by mutableStateOf(StudioMode.CLOUD)
    private var activeBaseUrl by mutableStateOf("")
    private var activeJobId by mutableStateOf("")
    private var meshInfo by mutableStateOf<PcOffloadClient.JobMeshInfo?>(null)
    private var connecting by mutableStateOf(true)
    private var errorText by mutableStateOf<String?>(null)

    // Live tunable parameters (Keep-All-Points Quality-Weighted SNR-Gated QuadMLS ON by default)
    private var source by mutableStateOf("object")
    private var antiKnot by mutableStateOf(true)
    private var mlsPasses by mutableIntStateOf(2)
    private var mlsRadiusMm by mutableFloatStateOf(2.2f)
    private var quadFlatSnr by mutableFloatStateOf(1.6f)
    private var floaterCullMm by mutableFloatStateOf(0.60f)
    private var cloudPointSizePx by mutableFloatStateOf(4.0f)
    private var minVoxelHits by mutableIntStateOf(1)
    private var lastAntiKnotMls: Int = 2
    private var lastAntiKnotHits: Int = 1
    private var poissonDepth by mutableIntStateOf(9)
    private var samplesPerNode by mutableFloatStateOf(2.0f)
    private var pointWeight by mutableFloatStateOf(5.5f)
    private var trimLevel by mutableFloatStateOf(0.55f)
    private var normalSmoothPasses by mutableIntStateOf(2)
    private var voxelFuseMm by mutableFloatStateOf(0.0f)
    private var albedoStepFilter by mutableStateOf(false)
    private var sssCompMm by mutableFloatStateOf(0.0f)
    private var sssWallOnly by mutableStateOf(false)
    private var taubinIters by mutableIntStateOf(1)
    private var colorizePhotos by mutableStateOf(false)
    private var fastPreview by mutableStateOf(true)
    private var shadeMode by mutableStateOf(LiveMeshView.ShadeMode.CLAY)

    // Live telemetry & latest mesh / cloud payload
    private var solvingLabel by mutableStateOf<String?>(null)
    private var statsBadge by mutableStateOf("Connecting to PC worker…")
    private var lastPoissonSig: String = ""
    private var lastCloudBaseSig: String = ""
    private var lastMeshBytes: ByteArray? = null
    private var lastCloudBytes: ByteArray? = null
    private var lastMeshWasFullQuality: Boolean = false
    private var saving by mutableStateOf(false)
    private var savedStlFile by mutableStateOf<File?>(null)
    private var savedCloudFile by mutableStateOf<File?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        jobIdArg = intent.getStringExtra(EXTRA_JOB_ID).orEmpty().trim()
        sessionIdArg = intent.getStringExtra(EXTRA_SESSION_ID).orEmpty().trim()
        baseUrlArg = intent.getStringExtra(EXTRA_BASE_URL).orEmpty().trim()
        val sDirPath = intent.getStringExtra(EXTRA_SESSION_DIR).orEmpty().trim()
        sessionDirArg = sDirPath.takeIf { it.isNotEmpty() }?.let { File(it) }?.takeIf { it.isDirectory }
        if (sessionIdArg.isEmpty()) sessionIdArg = sessionDirArg?.name.orEmpty()
        val localPath = intent.getStringExtra(EXTRA_LOCAL_PLY_PATH).orEmpty().trim()
        localPlyFileArg = localPath.takeIf { it.isNotEmpty() }?.let { File(it) }?.takeIf { it.isFile }
        localTitleArg = intent.getStringExtra(EXTRA_LOCAL_TITLE).orEmpty().trim()
            .ifEmpty { localPlyFileArg?.name.orEmpty() }
        localViewMode = localPlyFileArg != null
        val startModeArg = intent.getStringExtra(EXTRA_START_MODE).orEmpty().trim().lowercase()
        studioMode = if (startModeArg == "mesh") StudioMode.MESH else StudioMode.CLOUD

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                StudioScreen()
            }
        }
        if (localViewMode) {
            loadLocalMeshFile(localPlyFileArg!!)
        } else {
            connectAndWarmCache()
        }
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

    private fun loadLocalMeshFile(plyFile: File) {
        connecting = true
        errorText = null
        solvingLabel = "Loading ${plyFile.name}…"
        statsBadge = "Loading mesh…"
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val bytes = plyFile.readBytes()
                    val mesh = PlyMeshLoader.parseBinaryPlyToMeshData(bytes)
                        ?: throw IllegalStateException("Could not parse mesh PLY (${plyFile.name})")
                    bytes to mesh
                }
            }
            connecting = false
            solvingLabel = null
            res.onSuccess { (bytes, mesh) ->
                lastMeshBytes = bytes
                hasFramedOnce.set(true)
                liveMeshView?.updateMesh(mesh, PlyMeshLoader.Z_UP_REF_POSE, reframe = true)
                val dxMm = (mesh.boundsMax[0] - mesh.boundsMin[0]) * 1000f
                val dyMm = (mesh.boundsMax[1] - mesh.boundsMin[1]) * 1000f
                val dzMm = (mesh.boundsMax[2] - mesh.boundsMin[2]) * 1000f
                val triK = if (mesh.triangleCount >= 1000) String.format(Locale.US, "%.1fK", mesh.triangleCount / 1000.0) else "${mesh.triangleCount}"
                statsBadge = String.format(Locale.US, "%s tris · %.0f×%.0f×%.0f mm", triK, dxMm, dyMm, dzMm)
            }.onFailure { err ->
                errorText = err.message ?: "Failed to load local mesh"
                statsBadge = "Load failed"
            }
        }
    }

    private fun exportLocalPlyToStl() {
        val srcFile = localPlyFileArg ?: return
        if (saving) return
        saving = true
        solvingLabel = "Converting to STL…"
        scope.launch {
            val out = withContext(Dispatchers.IO) {
                runCatching {
                    val stem = srcFile.nameWithoutExtension
                    val stlName = "$stem.stl"
                    val scansDir = File(filesDir, "scans").apply { mkdirs() }
                    val stlFile = File(scansDir, stlName)
                    val conv = PointCloudToMeshConverter.tryConvertTriangleMeshPlyToStl(srcFile, stlFile)
                        ?: throw IllegalStateException("Could not convert ${srcFile.name} to STL")
                    val sid = sessionIdArg.ifBlank { stem }
                    copyBytesToDownloads(stlFile.readBytes(), sid, stlName, "model/stl")
                    stlFile to conv.triangles
                }
            }
            saving = false
            solvingLabel = null
            out.onSuccess { (stlFile, tris) ->
                savedStlFile = stlFile
                val msg = "Saved ${stlFile.name} ($tris tris) to Downloads"
                statsBadge = msg
                Toast.makeText(this@PcMeshStudioActivity, msg, Toast.LENGTH_LONG).show()
            }.onFailure { err ->
                Toast.makeText(this@PcMeshStudioActivity, "STL export failed: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun switchToLivePcStudio() {
        localViewMode = false
        connectAndWarmCache()
    }

    private fun defaultDepthForSource(src: String): Int = if (src == "object") 9 else 10

    private fun activeSpanMm(): Float {
        val info = meshInfo ?: return 0f
        return if (source == "object") info.objectSpanMm else info.fullSpanMm
    }

    private fun estimatedCellMm(depth: Int): Float {
        val span = activeSpanMm()
        if (span <= 0f) return 0f
        return (span * 1.15f) / (1 shl depth).toFloat()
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
                poissonDepth = defaultDepthForSource(info.defaultSource)
                val activePts = if (info.defaultSource == "object") info.objectPoints else info.fullPoints
                if (activePts in 1..450_000) {
                    voxelFuseMm = 0.0f
                    minVoxelHits = 1
                } else {
                    voxelFuseMm = info.autoAkVoxelMm.coerceIn(0.45f, 0.85f)
                    minVoxelHits = 2
                }
                mlsRadiusMm = 2.2f
                quadFlatSnr = 1.6f
                floaterCullMm = 0.60f
                albedoStepFilter = false
                sssCompMm = info.autoSssCompMm.coerceIn(0.0f, 0.45f)
                sssWallOnly = false
                colorizePhotos = info.isFusion
                hasFramedOnce.set(false)
                triggerLiveUpdate(forceImmediate = true)
            }.onFailure { err ->
                errorText = err.message ?: "Could not connect to PC worker"
                statsBadge = "Offline"
            }
        }
    }

    private fun toggleAntiKnot(enable: Boolean) {
        if (enable) {
            antiKnot = true
            mlsPasses = lastAntiKnotMls.coerceIn(1, 3)
            minVoxelHits = if (voxelFuseMm <= 0.02f) 1 else lastAntiKnotHits.coerceIn(2, 4)
            if (normalSmoothPasses < 2) normalSmoothPasses = 2
            if (samplesPerNode < 1.8f) samplesPerNode = 2.0f
        } else {
            if (mlsPasses > 0) lastAntiKnotMls = mlsPasses
            if (minVoxelHits >= 2) lastAntiKnotHits = minVoxelHits
            antiKnot = false
            mlsPasses = 0
            minVoxelHits = 1
        }
        triggerLiveUpdate(forceImmediate = true)
    }

    private fun toggleKeepAllPoints(keepAll: Boolean) {
        if (keepAll) {
            voxelFuseMm = 0.0f
            minVoxelHits = 1
            if (mlsRadiusMm > 2.8f) mlsRadiusMm = 2.5f
        } else {
            voxelFuseMm = (meshInfo?.autoAkVoxelMm ?: 0.55f).coerceIn(0.45f, 0.85f)
            minVoxelHits = 2
        }
        triggerLiveUpdate(forceImmediate = true)
    }

    private fun currentParams(
        depthOverride: Int = poissonDepth,
        voxelOverride: Float = voxelFuseMm,
        previewStrideOverride: Int = 1,
        saveAs: String = "",
    ): PcOffloadClient.RemeshParams = PcOffloadClient.RemeshParams(
        source = source,
        poissonDepth = depthOverride,
        samplesPerNode = samplesPerNode,
        pointWeight = pointWeight,
        trimLevel = trimLevel,
        normalSmoothPasses = normalSmoothPasses,
        voxelFuseMm = voxelOverride,
        minVoxelHits = if (voxelOverride <= 0.02f) 1 else minVoxelHits,
        antiKnot = antiKnot,
        mlsPasses = if (antiKnot) mlsPasses else 0,
        mlsRadiusMm = mlsRadiusMm,
        sorSigma = if (antiKnot && voxelOverride > 0.02f) 1.5f else 0.0f,
        albedoStepFilter = antiKnot && albedoStepFilter,
        taubinIters = taubinIters,
        sssCompMm = sssCompMm,
        sssWallOnly = sssWallOnly,
        quadFlatSnr = quadFlatSnr,
        floaterCullMm = floaterCullMm,
        previewStride = previewStrideOverride,
        colorize = colorizePhotos,
        saveAs = saveAs,
    )

    private fun poissonSignature(depth: Int, voxel: Float): String =
        "$source|$depth|${(samplesPerNode * 10).roundToInt()}|${(pointWeight * 10).roundToInt()}|" +
            "${(trimLevel * 100).roundToInt()}|$normalSmoothPasses|${(voxel * 100).roundToInt()}|" +
            "$minVoxelHits|$antiKnot|${if (antiKnot) mlsPasses else 0}|${(mlsRadiusMm * 10).roundToInt()}|" +
            "${(quadFlatSnr * 10).roundToInt()}|${(floaterCullMm * 100).roundToInt()}|" +
            "$albedoStepFilter|${(sssCompMm * 100).roundToInt()}|$sssWallOnly|$colorizePhotos"

    private fun cloudBaseSignature(voxel: Float): String =
        "$source|${(voxel * 100).roundToInt()}|$minVoxelHits|$antiKnot|" +
            "${if (antiKnot) mlsPasses else 0}|${(mlsRadiusMm * 10).roundToInt()}|" +
            "${(quadFlatSnr * 10).roundToInt()}|$albedoStepFilter"

    private fun triggerLiveUpdate(forceImmediate: Boolean = false) {
        if (studioMode == StudioMode.CLOUD) {
            triggerLiveCloud(forceImmediate)
        } else {
            triggerLiveRemesh(forceImmediate)
        }
    }

    private fun switchStudioMode(target: StudioMode) {
        if (studioMode == target) return
        studioMode = target
        // Keep orbit camera locked across Cloud <-> Mesh transitions!
        triggerLiveUpdate(forceImmediate = true)
    }

    private fun triggerLiveCloud(forceImmediate: Boolean = false) {
        val jid = activeJobId
        val base = activeBaseUrl
        if (jid.isEmpty() || base.isEmpty()) return

        val myGen = requestGen.incrementAndGet()
        remeshJob?.cancel()
        savedCloudFile = null

        val targetVoxel = voxelFuseMm
        val targetBaseSig = cloudBaseSignature(targetVoxel)
        val postOnly = (targetBaseSig == lastCloudBaseSig) && lastCloudBytes != null
        val activePts = meshInfo?.let { if (source == "object") it.objectPoints else it.fullPoints } ?: 0
        val wantTwoStage = !postOnly && fastPreview && antiKnot && mlsPasses > 0 && activePts > 120_000

        remeshJob = scope.launch {
            if (!forceImmediate) {
                delay(if (postOnly) 120L else 220L)
            }
            if (requestGen.get() != myGen) return@launch

            if (wantTwoStage) {
                solvingLabel = "Fast Cloud Preview (50%)…"
                val prevOk = runSingleCloudPass(
                    myGen = myGen,
                    baseUrl = base,
                    jobId = jid,
                    params = currentParams(voxelOverride = targetVoxel, previewStrideOverride = 2),
                    isFullQuality = false,
                )
                if (!prevOk || requestGen.get() != myGen) return@launch
                delay(650L)
                if (requestGen.get() != myGen) return@launch
            }

            solvingLabel = when {
                postOnly -> "Updating SSS / Floater Cull…"
                !antiKnot || mlsPasses == 0 -> "Loading Raw Cloud…"
                else -> "Denoising Cloud (100% pts)…"
            }
            runSingleCloudPass(
                myGen = myGen,
                baseUrl = base,
                jobId = jid,
                params = currentParams(voxelOverride = targetVoxel, previewStrideOverride = 1),
                isFullQuality = true,
            )
            if (requestGen.get() == myGen) {
                solvingLabel = null
            }
        }
    }

    private suspend fun runSingleCloudPass(
        myGen: Long,
        baseUrl: String,
        jobId: String,
        params: PcOffloadClient.RemeshParams,
        isFullQuality: Boolean,
    ): Boolean {
        val outcome = withContext(Dispatchers.IO) {
            runCatching {
                val res = PcOffloadClient.requestLiveCloudClean(baseUrl, jobId, params)
                if (res.superseded || res.plyBytes.isEmpty()) return@runCatching res to null
                val cloudData = PlyMeshLoader.parseBinaryPlyToPointCloud(res.plyBytes)
                    ?: throw IllegalStateException("Could not parse streamed cloud PLY (${res.plyBytes.size} B)")
                res to cloudData
            }
        }
        if (requestGen.get() != myGen) return false
        var ok = false
        outcome.onSuccess { (res, cloud) ->
            if (res.superseded || cloud == null) return@onSuccess
            val needReframe = !hasFramedOnce.getAndSet(true)
            liveMeshView?.updatePointCloud(cloud, PlyMeshLoader.Z_UP_REF_POSE, reframe = needReframe)
            lastCloudBytes = res.plyBytes
            if (isFullQuality) {
                lastCloudBaseSig = cloudBaseSignature(params.voxelFuseMm)
            }
            errorText = null
            val ptsK = if (res.points >= 1000) String.format(Locale.US, "%.1fK", res.points / 1000.0) else "${res.points}"
            val timeStr = if (res.solveMs >= 1000L) String.format(Locale.US, "%.1fs", res.solveMs / 1000.0) else "${res.solveMs}ms"
            val tag = when {
                !isFullQuality -> "Preview 50%"
                res.cacheHit -> "Cached"
                res.baseCacheHit -> "Instant post"
                else -> "Full 100%"
            }
            val cullTag = if (res.floatersDropped > 0) " · -${res.floatersDropped} dust" else ""
            statsBadge = "$tag · $ptsK pts$cullTag · $timeStr"
            ok = true
        }.onFailure { err ->
            errorText = err.message ?: "Live cloud clean failed"
            solvingLabel = null
        }
        return ok
    }

    private fun saveTunedCloud() {
        val jid = activeJobId
        val base = activeBaseUrl
        if (jid.isEmpty() || base.isEmpty() || saving) return
        saving = true
        solvingLabel = "Exporting Tuned Cloud PLY…"
        scope.launch {
            val out = withContext(Dispatchers.IO) {
                runCatching {
                    val stem = if (source == "object") "object-cloud-tuned" else "laser-cloud-tuned"
                    val plyName = "$stem.ply"
                    val res = PcOffloadClient.requestLiveCloudClean(
                        baseUrl = base,
                        jobId = jid,
                        params = currentParams(previewStrideOverride = 1, saveAs = plyName),
                    )
                    val bytes = res.plyBytes
                    if (bytes.size < 64) throw IllegalStateException("Empty point cloud returned on save")

                    val sid = sessionIdArg.ifBlank { jid }
                    val splatsDir = File(filesDir, "splats").apply { mkdirs() }
                    val libPly = File(splatsDir, "$sid-$plyName")
                    libPly.writeBytes(bytes)

                    sessionDirArg?.takeIf { it.isDirectory }?.let { sdir ->
                        runCatching { File(sdir, plyName).writeBytes(bytes) }
                    }
                    copyBytesToDownloads(bytes, sid, plyName, "application/octet-stream")
                    libPly to res.points
                }
            }
            saving = false
            solvingLabel = null
            out.onSuccess { (plyFile, pts) ->
                savedCloudFile = plyFile
                val ptsK = String.format(Locale.US, "%.1fK", pts / 1000.0)
                val msg = "Saved ${plyFile.name} ($ptsK pts) to Downloads"
                statsBadge = msg
                Toast.makeText(this@PcMeshStudioActivity, msg, Toast.LENGTH_LONG).show()
            }.onFailure { err ->
                Toast.makeText(this@PcMeshStudioActivity, "Cloud export failed: ${err.message}", Toast.LENGTH_LONG).show()
            }
        }
    }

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
            val akTag = if (res.antiKnot) "Anti-Knot" else "Raw"
            statsBadge = "$tag · $akTag · $triK tris · $timeStr"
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
        useAntiKnot: Boolean,
        mls: Int,
        mlsRad: Float,
        minHits: Int,
        depth: Int,
        spn: Float,
        pw: Float,
        trim: Float,
        nsmooth: Int,
        vfuse: Float,
        taubin: Int,
        albedo: Boolean = false,
        flatSnr: Float = quadFlatSnr,
        floaterMm: Float = floaterCullMm,
    ) {
        antiKnot = useAntiKnot
        mlsPasses = if (useAntiKnot) mls else 0
        mlsRadiusMm = mlsRad
        quadFlatSnr = flatSnr
        floaterCullMm = floaterMm
        minVoxelHits = minHits
        albedoStepFilter = albedo
        if (useAntiKnot) {
            if (mls > 0) lastAntiKnotMls = mls
            if (minHits >= 2) lastAntiKnotHits = minHits
        }
        poissonDepth = depth
        samplesPerNode = spn
        pointWeight = pw
        trimLevel = trim
        normalSmoothPasses = nsmooth
        voxelFuseMm = vfuse
        taubinIters = taubin
        triggerLiveUpdate(forceImmediate = true)
    }

    @Composable
    private fun StudioScreen() {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(Color(0xFF0A0D14))
                .statusBarsPadding(),
        ) {
            // ── Top Viewport (full-screen in Local Mesh mode, ~55% in Live Studio mode) ──
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(if (localViewMode) 1.0f else 1.25f)
                    .background(Color(0xFF0B0E16)),
            ) {
                AndroidView(
                    factory = { ctx ->
                        LiveMeshView(ctx).apply {
                            viewMode = LiveMeshView.ViewMode.ORBIT
                            shadeMode = this@PcMeshStudioActivity.shadeMode
                            cloudPointSizePx = this@PcMeshStudioActivity.cloudPointSizePx
                            liveMeshView = this
                        }
                    },
                    update = { v ->
                        v.shadeMode = shadeMode
                        v.cloudPointSizePx = cloudPointSizePx
                    },
                    modifier = Modifier.fillMaxSize(),
                )

                // Top floating bar: Back, Title, Export / Live Studio actions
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
                            text = when {
                                localViewMode -> localTitleArg.ifEmpty { "3D Mesh Viewer" }
                                studioMode == StudioMode.CLOUD -> "Live Cloud Studio (PC)"
                                else -> "Live Mesh Studio (PC)"
                            },
                            color = Color.White,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = if (localViewMode) "Shaded Triangle Mesh" else sessionIdArg.ifEmpty { activeJobId },
                            color = Color(0xFF94A3B8),
                            fontSize = 11.sp,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                    if (studioMode == StudioMode.CLOUD && !localViewMode) {
                        savedCloudFile?.let { ply ->
                            ChipBtn("Share PLY", Color(0xFF7DD3FC)) { shareFile(ply, "application/octet-stream") }
                        }
                    } else {
                        savedStlFile?.let { stl ->
                            ChipBtn("Share STL", Color(0xFF7DD3FC)) { shareFile(stl, "model/stl") }
                        }
                    }
                    if (localViewMode) {
                        if (jobIdArg.isNotEmpty() || sessionIdArg.isNotEmpty() || sessionDirArg != null) {
                            ChipBtn("🎛 Live PC", Color(0xFF042F2E), Color(0xFF34D399)) {
                                switchToLivePcStudio()
                            }
                        }
                        Button(
                            onClick = { exportLocalPlyToStl() },
                            enabled = !connecting && !saving && localPlyFileArg != null,
                            shape = RoundedCornerShape(10.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color(0xFF38BDF8),
                                contentColor = Color(0xFF082F49),
                            ),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            modifier = Modifier.height(34.dp),
                        ) {
                            Text(if (saving) "Saving…" else "Save STL", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        }
                    } else if (studioMode == StudioMode.CLOUD) {
                        Button(
                            onClick = { saveTunedCloud() },
                            enabled = !connecting && !saving && activeJobId.isNotEmpty(),
                            shape = RoundedCornerShape(10.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = Color(0xFF38BDF8),
                                contentColor = Color(0xFF082F49),
                            ),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            modifier = Modifier.height(34.dp),
                        ) {
                            Text(if (saving) "Saving…" else "Save Cloud PLY", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                        }
                    } else {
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

                // Shading / Point-size + Reframe pills (bottom-right of viewport)
                Row(
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(10.dp),
                ) {
                    if (!localViewMode && studioMode == StudioMode.CLOUD) {
                        ChipBtn("●−", Color(0xFFCBD5E1), Color(0xCC111827)) {
                            cloudPointSizePx = (cloudPointSizePx - 1.0f).coerceIn(1.5f, 10.0f)
                        }
                        ChipBtn(
                            label = String.format(Locale.US, "%.0fpx", cloudPointSizePx),
                            textColor = Color(0xFF7DD3FC),
                            bgColor = Color(0xCC111827),
                        ) { cloudPointSizePx = 4.0f }
                        ChipBtn("●+", Color(0xFFCBD5E1), Color(0xCC111827)) {
                            cloudPointSizePx = (cloudPointSizePx + 1.0f).coerceIn(1.5f, 10.0f)
                        }
                    } else {
                        LiveMeshView.ShadeMode.entries.forEach { mode ->
                            val sel = shadeMode == mode
                            ChipBtn(
                                label = mode.label,
                                textColor = if (sel) Color(0xFF042F2E) else Color(0xFFCBD5E1),
                                bgColor = if (sel) Color(0xFF34D399) else Color(0xCC111827),
                            ) { shadeMode = mode }
                        }
                    }
                    ChipBtn("⌖", Color(0xFF7DD3FC), Color(0xCC111827)) {
                        hasFramedOnce.set(false)
                        if (!localViewMode && studioMode == StudioMode.CLOUD) {
                            lastCloudBytes?.let { bytes ->
                                PlyMeshLoader.parseBinaryPlyToPointCloud(bytes)?.let { c ->
                                    hasFramedOnce.set(true)
                                    liveMeshView?.updatePointCloud(c, PlyMeshLoader.Z_UP_REF_POSE, reframe = true)
                                }
                            }
                        } else {
                            lastMeshBytes?.let { bytes ->
                                PlyMeshLoader.parseBinaryPlyToMeshData(bytes)?.let { m ->
                                    hasFramedOnce.set(true)
                                    liveMeshView?.updateMesh(m, PlyMeshLoader.Z_UP_REF_POSE, reframe = true)
                                }
                            }
                        }
                    }
                }
            }

            // ── Bottom Live Control Deck (~45% height, hidden in Local Mesh Viewer mode) ──
            if (!localViewMode) {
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

                    // Row 0: Live Mode Switch (Point Cloud vs Poisson Mesh — camera stays locked!)
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        StudioMode.entries.forEach { m ->
                            val sel = studioMode == m
                            Surface(
                                color = if (sel) (if (m == StudioMode.CLOUD) Color(0xFF38BDF8) else Color(0xFF10B981)) else Color(0xFF1E293B),
                                shape = RoundedCornerShape(10.dp),
                                border = BorderStroke(1.dp, if (sel) Color(0x55FFFFFF) else Color(0x22FFFFFF)),
                                modifier = Modifier
                                    .weight(1f)
                                    .clip(RoundedCornerShape(10.dp))
                                    .clickable { switchStudioMode(m) },
                            ) {
                                Text(
                                    text = if (m == StudioMode.CLOUD) "✦ Point Cloud (Live)" else "⬡ Poisson Mesh (Live)",
                                    color = if (sel) Color(0xFF041F2E) else Color(0xFFCBD5E1),
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Bold,
                                    maxLines = 1,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 7.dp),
                                )
                            }
                        }
                    }

                    // Row 1: Source selector + Live Anti-Knot switch + Fast Preview toggle
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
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
                                    poissonDepth = defaultDepthForSource("object")
                                    if (info.objectPoints in 1..450_000) {
                                        voxelFuseMm = 0.0f
                                        minVoxelHits = 1
                                    } else {
                                        voxelFuseMm = info.autoAkVoxelMm.coerceIn(0.45f, 0.85f)
                                        minVoxelHits = 2
                                    }
                                    hasFramedOnce.set(false)
                                    triggerLiveUpdate(forceImmediate = true)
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
                                    poissonDepth = defaultDepthForSource("full")
                                    if (info.fullPoints in 1..450_000) {
                                        voxelFuseMm = 0.0f
                                        minVoxelHits = 1
                                    } else {
                                        voxelFuseMm = info.autoAkVoxelMm.coerceIn(0.45f, 0.85f)
                                        minVoxelHits = 2
                                    }
                                    hasFramedOnce.set(false)
                                    triggerLiveUpdate(forceImmediate = true)
                                }
                            }
                        }
                        val keepAll = voxelFuseMm <= 0.02f
                        ChipBtn(
                            label = if (antiKnot) "🛡 Denoise ON" else "Denoise OFF",
                            textColor = if (antiKnot) Color(0xFF042F2E) else Color(0xFFFCA5A5),
                            bgColor = if (antiKnot) Color(0xFF34D399) else Color(0x33F43F5E),
                        ) { toggleAntiKnot(!antiKnot) }
                        ChipBtn(
                            label = if (keepAll) "✦ All Pts" else "Voxel Fuse",
                            textColor = if (keepAll) Color(0xFF082F49) else Color(0xFFCBD5E1),
                            bgColor = if (keepAll) Color(0xFF38BDF8) else Color(0xFF1E293B),
                        ) { toggleKeepAllPoints(!keepAll) }
                        ChipBtn(
                            label = if (fastPreview) "⚡ Fast" else "Exact",
                            textColor = if (fastPreview) Color(0xFFFDE68A) else Color(0xFF94A3B8),
                            bgColor = if (fastPreview) Color(0x33F59E0B) else Color(0xFF1E293B),
                        ) { fastPreview = !fastPreview }
                    }

                    // Row 2: One-tap Presets
                    val baseD = defaultDepthForSource(source)
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                    ) {
                        if (studioMode == StudioMode.CLOUD) {
                            ChipBtn("Crisp Flat", Color(0xFF6EE7B7)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 2.2f, minHits = 1, depth = baseD, spn = 2.0f, pw = 5.5f, trim = 0.55f, nsmooth = 2, vfuse = 0.0f, taubin = 1, albedo = false, flatSnr = 1.8f, floaterMm = 0.60f)
                            }
                            ChipBtn("Max Detail", Color(0xFF7DD3FC)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 2.0f, minHits = 1, depth = 10, spn = 1.6f, pw = 6.0f, trim = 0.55f, nsmooth = 1, vfuse = 0.0f, taubin = 1, albedo = false, flatSnr = 0.8f, floaterMm = 0.0f)
                            }
                            ChipBtn("Ultra-Flat", Color(0xFFFDE68A)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 3.2f, minHits = 1, depth = baseD, spn = 2.2f, pw = 5.0f, trim = 0.55f, nsmooth = 2, vfuse = 0.0f, taubin = 1, albedo = false, flatSnr = 3.5f, floaterMm = 0.50f)
                            }
                            ChipBtn("Uniform Voxel", Color(0xFFC4B5FD)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 2.5f, minHits = 2, depth = baseD, spn = 2.2f, pw = 5.0f, trim = 0.55f, nsmooth = 2, vfuse = 0.35f, taubin = 1, albedo = false, flatSnr = 1.8f, floaterMm = 0.60f)
                            }
                            ChipBtn("Raw (Off)", Color(0xFFFCA5A5)) {
                                applyPreset(useAntiKnot = false, mls = 0, mlsRad = 2.2f, minHits = 1, depth = 10, spn = 1.8f, pw = 5.5f, trim = 0.55f, nsmooth = 2, vfuse = 0.0f, taubin = 0, albedo = false, flatSnr = 0.0f, floaterMm = 0.0f)
                            }
                        } else {
                            ChipBtn("All-Pts Clean", Color(0xFF6EE7B7)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 2.2f, minHits = 1, depth = baseD, spn = 2.0f, pw = 5.5f, trim = 0.55f, nsmooth = 2, vfuse = 0.0f, taubin = 1, albedo = false, flatSnr = 1.8f, floaterMm = 0.60f)
                            }
                            ChipBtn("Ultra-Fine (0.5mm)", Color(0xFF7DD3FC)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 1.8f, minHits = 1, depth = 10, spn = 1.6f, pw = 6.0f, trim = 0.55f, nsmooth = 1, vfuse = 0.0f, taubin = 1, albedo = false, flatSnr = 0.8f, floaterMm = 0.0f)
                            }
                            ChipBtn("Fast Voxel", Color(0xFFC4B5FD)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 3.0f, minHits = 2, depth = baseD, spn = 2.5f, pw = 4.5f, trim = 0.55f, nsmooth = 3, vfuse = 0.55f, taubin = 2, albedo = false, flatSnr = 2.0f, floaterMm = 0.60f)
                            }
                            ChipBtn("Watertight", Color(0xFFFDE68A)) {
                                applyPreset(useAntiKnot = true, mls = 2, mlsRad = 2.5f, minHits = 1, depth = baseD, spn = 2.2f, pw = 4.5f, trim = 0.0f, nsmooth = 2, vfuse = 0.0f, taubin = 2, albedo = false, flatSnr = 2.0f, floaterMm = 0.60f)
                            }
                            ChipBtn("Raw (Off)", Color(0xFFFCA5A5)) {
                                applyPreset(useAntiKnot = false, mls = 0, mlsRad = 2.2f, minHits = 1, depth = 10, spn = 1.8f, pw = 5.5f, trim = 0.55f, nsmooth = 2, vfuse = 0.0f, taubin = 0, albedo = false, flatSnr = 0.0f, floaterMm = 0.0f)
                            }
                        }
                    }

                    // Live Shared Point-Cloud Sliders
                    LiveSliderRow(
                        label = "Wall Denoise (QuadMLS)",
                        valueLabel = if (!antiKnot || mlsPasses == 0) "OFF" else "$mlsPasses passes",
                        value = (if (antiKnot) mlsPasses else 0).toFloat(),
                        range = 0f..3f,
                        steps = 2,
                        accent = Color(0xFF10B981),
                        onChange = {
                            val next = it.roundToInt()
                            mlsPasses = next
                            antiKnot = next > 0
                            if (next > 0) lastAntiKnotMls = next
                        },
                        onFinished = { triggerLiveUpdate(forceImmediate = false) },
                    )
                    if (antiKnot && mlsPasses > 0) {
                        LiveSliderRow(
                            label = "Pull Radius (Detail ↔ Flat)",
                            valueLabel = String.format(Locale.US, "%.1f mm", mlsRadiusMm),
                            value = mlsRadiusMm,
                            range = 1.2f..3.5f,
                            steps = 22,
                            accent = Color(0xFF34D399),
                            onChange = { mlsRadiusMm = (it * 10f).roundToInt() / 10f },
                            onFinished = { triggerLiveUpdate(forceImmediate = false) },
                        )
                        LiveSliderRow(
                            label = "Orange-Peel Damping (Curved ↔ Flat)",
                            valueLabel = when {
                                quadFlatSnr <= 0.05f -> "OFF (Curved)"
                                quadFlatSnr >= 3.2f -> String.format(Locale.US, "%.1f (Flat)", quadFlatSnr)
                                else -> String.format(Locale.US, "%.1f (Auto)", quadFlatSnr)
                            },
                            value = quadFlatSnr,
                            range = 0.0f..4.0f,
                            steps = 39,
                            accent = Color(0xFFFBBF24),
                            onChange = { quadFlatSnr = (it * 10f).roundToInt() / 10f },
                            onFinished = { triggerLiveUpdate(forceImmediate = false) },
                        )
                    }
                    LiveSliderRow(
                        label = if (studioMode == StudioMode.CLOUD) "Floater Dust Cull (instant)" else "Floater Dust Cull",
                        valueLabel = if (floaterCullMm <= 0.05f) "OFF" else String.format(Locale.US, "%.2f mm", floaterCullMm),
                        value = floaterCullMm,
                        range = 0.0f..1.50f,
                        steps = 29,
                        accent = Color(0xFF38BDF8),
                        onChange = {
                            val v = (it * 20f).roundToInt() / 20f
                            floaterCullMm = if (v < 0.20f) 0.0f else v
                        },
                        onFinished = { triggerLiveUpdate(forceImmediate = false) },
                    )
                    LiveSliderRow(
                        label = if (studioMode == StudioMode.CLOUD) "SSS Offset (Translucent · instant)" else "SSS Offset (Translucent Plastic)",
                        valueLabel = if (sssCompMm <= 0.005f) "OFF" else String.format(Locale.US, "+%.2f mm", sssCompMm),
                        value = sssCompMm,
                        range = 0.0f..0.45f,
                        steps = 44,
                        accent = Color(0xFFFB7185),
                        onChange = { sssCompMm = (it * 100f).roundToInt() / 100f },
                        onFinished = { triggerLiveUpdate(forceImmediate = false) },
                    )
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier
                            .fillMaxWidth()
                            .horizontalScroll(rememberScrollState()),
                    ) {
                        ChipBtn(
                            label = if (albedoStepFilter) "Albedo Edge: ON" else "Albedo Edge: OFF",
                            textColor = if (albedoStepFilter) Color(0xFF042F2E) else Color(0xFF94A3B8),
                            bgColor = if (albedoStepFilter) Color(0xFF34D399) else Color(0xFF1E293B),
                        ) {
                            albedoStepFilter = !albedoStepFilter
                            triggerLiveUpdate(forceImmediate = true)
                        }
                        ChipBtn(
                            label = if (sssWallOnly) "SSS: Walls Only" else "SSS: All Faces",
                            textColor = if (sssWallOnly) Color(0xFF4C0519) else Color(0xFFCBD5E1),
                            bgColor = if (sssWallOnly) Color(0xFFFB7185) else Color(0xFF1E293B),
                        ) {
                            sssWallOnly = !sssWallOnly
                            if (sssCompMm > 0.005f) triggerLiveUpdate(forceImmediate = true)
                        }
                    }

                    if (studioMode == StudioMode.CLOUD) {
                        LiveSliderRow(
                            label = "Point Size (local · instant)",
                            valueLabel = String.format(Locale.US, "%.1f px", cloudPointSizePx),
                            value = cloudPointSizePx,
                            range = 1.5f..8.0f,
                            steps = 12,
                            accent = Color(0xFF7DD3FC),
                            onChange = { cloudPointSizePx = (it * 2f).roundToInt() / 2f },
                            onFinished = {},
                        )
                        LiveSliderRow(
                            label = "Voxel Fuse",
                            valueLabel = if (voxelFuseMm <= 0.02f) "Raw (0 mm)" else String.format(Locale.US, "%.2f mm", voxelFuseMm),
                            value = voxelFuseMm,
                            range = 0.0f..1.0f,
                            steps = 19,
                            accent = Color(0xFF94A3B8),
                            onChange = { voxelFuseMm = (it * 20f).roundToInt() / 20f },
                            onFinished = { triggerLiveUpdate(forceImmediate = false) },
                        )
                        if (voxelFuseMm > 0.02f) {
                            LiveSliderRow(
                                label = "Noise Filter (Min Voxel Hits)",
                                valueLabel = if (minVoxelHits == 1) "1 hit (raw)" else "$minVoxelHits hits",
                                value = minVoxelHits.toFloat(),
                                range = 1f..4f,
                                steps = 2,
                                accent = Color(0xFF2DD4BF),
                                onChange = {
                                    val next = it.roundToInt()
                                    minVoxelHits = next
                                    if (next >= 2) lastAntiKnotHits = next
                                },
                                onFinished = { triggerLiveUpdate(forceImmediate = false) },
                            )
                        }
                    } else {
                    LiveSliderRow(
                        label = "Noise Filter (Min Voxel Hits)",
                        valueLabel = if (minVoxelHits == 1) "1 hit (raw)" else "$minVoxelHits hits",
                        value = minVoxelHits.toFloat(),
                        range = 1f..4f,
                        steps = 2,
                        accent = Color(0xFF2DD4BF),
                        onChange = {
                            val next = it.roundToInt()
                            minVoxelHits = next
                            if (next >= 2) lastAntiKnotHits = next
                        },
                        onFinished = { triggerLiveRemesh(forceImmediate = false) },
                    )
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
                    val cellMm = estimatedCellMm(poissonDepth)
                    val depthLabel = if (cellMm > 0f) {
                        String.format(Locale.US, "Depth %d (%.2f mm)", poissonDepth, cellMm)
                    } else {
                        "Depth $poissonDepth"
                    }
                    LiveSliderRow(
                        label = "Detail (Octree Depth)",
                        valueLabel = depthLabel,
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
                    }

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
                                    triggerLiveUpdate(forceImmediate = true)
                                },
                            )
                        }
                    }
                    Spacer(Modifier.height(12.dp))
                }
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
        const val EXTRA_LOCAL_PLY_PATH = "local_ply_path"
        const val EXTRA_LOCAL_TITLE = "local_title"
        const val EXTRA_START_MODE = "start_mode"
    }
}
