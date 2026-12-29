package com.rawmechatronics.easyscanner.splat

import android.content.Intent
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color as ComposeColor
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.rawmechatronics.easyscanner.LaserOnlyExporter
import com.rawmechatronics.easyscanner.MainActivity
import com.rawmechatronics.easyscanner.ScanLibrary
import com.rawmechatronics.easyscanner.ScanViewActivity
import com.tomppi.splatproto.PipelineActivity
import com.tomppi.splatproto.PipelineSettings
import com.tomppi.splatproto.Scan
import com.tomppi.splatproto.ScanKind
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Unified EasyScanner library for Gaussian Splats, laser point clouds, live meshes,
 * STL conversion, and in-place scan sessions (Redo / Mask, Fuse & Mesh, Train Splat, Pipeline Settings).
 */
class SplatLibraryActivity : ComponentActivity() {

    private enum class Tab { FILES, SESSIONS, PC }
    private enum class FileFilter(val label: String) { ALL("All Scans"), LASER("Laser"), SPLATS("Splats") }
    private var fileFilter by mutableStateOf(FileFilter.ALL)

    private data class SessionCardItem(
        val id: String,
        val dir: File,
        val isRawCapture: Boolean,
        val hasLaserSweeps: Boolean,
        val badge: String,
        val kind: ScanKind?,
        val frames: Int,
        val masks: Int,
        val reconstructed: Boolean,
        val stlFile: File?,
        val cloudFile: File?,
        val bytes: Long,
        val modifiedMs: Long,
    )

    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)

    private var activeTab by mutableStateOf(Tab.FILES)
    private var entries by mutableStateOf<List<SplatLibrary.Entry>>(emptyList())
    private var sessions by mutableStateOf<List<SessionCardItem>>(emptyList())
    private var statusBanner by mutableStateOf<String?>(null)
    private var deleteTarget by mutableStateOf<SplatLibrary.Entry?>(null)
    private var deleteSessionTarget by mutableStateOf<SessionCardItem?>(null)
    private var pcStorage by mutableStateOf<com.rawmechatronics.easyscanner.PcOffloadClient.PcStorageSummary?>(null)
    private var pcStorageLoading by mutableStateOf(false)
    private var pcStorageError by mutableStateOf<String?>(null)
    private var pcBusyId by mutableStateOf<String?>(null)
    private var pcConfirmDialog by mutableStateOf<Triple<String, String, () -> Unit>?>(null)
    private var showPipelineSettings by mutableStateOf(false)
    private var pipelineSettings by mutableStateOf(PipelineSettings())
    private var meshTarget by mutableStateOf<SplatLibrary.Entry?>(null)
    private var meshDetail by mutableStateOf(PointCloudToMeshConverter.DetailPreset.HIGH)
    private var meshOctreeDepth by mutableIntStateOf(PointCloudToMeshConverter.DetailPreset.HIGH.poissonMaxDepth)
    private var meshTrimLevel by mutableFloatStateOf(0.50f)
    private var meshSamplesPerNode by mutableFloatStateOf(1.5f)
    private var meshPointWeight by mutableFloatStateOf(4.0f)
    private var meshScale by mutableFloatStateOf(1.15f)
    private var meshHoleFillRatio by mutableFloatStateOf(0.001f)
    private var meshIslandAreaRatio by mutableFloatStateOf(0.005f)
    private var meshDegree by mutableIntStateOf(2)
    private var meshBoundaryType by mutableIntStateOf(0) // 0=Neumann, 1=Dirichlet
    private var meshNormalRadiusScale by mutableFloatStateOf(1.0f)
    private var meshNormalSmoothPasses by mutableIntStateOf(1)
    private var meshCleanFloaters by mutableStateOf(true)
    private var cleaningSessionId by mutableStateOf<String?>(null)
    private var pcOffloadSessionId by mutableStateOf<String?>(null)
    private var pcOffloadCancelFlag: java.util.concurrent.atomic.AtomicBoolean? = null
    private var meshing by mutableStateOf(false)
    private var meshProgress by mutableFloatStateOf(0f)
    private var meshStep by mutableStateOf("")
    private var meshResult by mutableStateOf<PointCloudToMeshConverter.Result?>(null)
    private var meshError by mutableStateOf<String?>(null)

    private val importLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        if (uri == null) return@registerForActivityResult
        val name = queryDisplayName(uri)
        scope.launch {
            val result = withContext(Dispatchers.IO) {
                runCatching { SplatLibrary.import(this@SplatLibraryActivity, uri, name) }
            }
            result.onSuccess { file ->
                statusBanner = "Imported ${file.name}"
                reload()
            }.onFailure { err ->
                Toast.makeText(this@SplatLibraryActivity, err.message ?: "Import failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )
        pipelineSettings = PipelineSettings.load(this)
        val obsidianScheme = darkColorScheme(
            primary = ComposeColor(0xFF6366F1),
            onPrimary = ComposeColor.White,
            secondary = ComposeColor(0xFF38BDF8),
            onSecondary = ComposeColor(0xFF0B0D12),
            background = ComposeColor(0xFF0B0D12),
            surface = ComposeColor(0xFF131722),
            surfaceVariant = ComposeColor(0xFF1A2030),
            onBackground = ComposeColor(0xFFF8FAFC),
            onSurface = ComposeColor(0xFFF8FAFC),
            outline = ComposeColor(0xFF283144),
        )
        setContent {
            MaterialTheme(colorScheme = obsidianScheme) {
                LibraryScreen()
            }
        }
    }

    override fun onResume() {
        super.onResume()
        pipelineSettings = PipelineSettings.load(this)
        reload()
    }

    override fun onDestroy() {
        super.onDestroy()
        scope.cancel()
    }

    private fun reload() {
        scope.launch {
            val (loadedFiles, loadedSessions) = withContext(Dispatchers.IO) {
                SplatLibrary.listEntries(this@SplatLibraryActivity) to loadSessionCards()
            }
            entries = loadedFiles
            sessions = loadedSessions
        }
    }

    private fun loadSessionCards(): List<SessionCardItem> {
        val out = ArrayList<SessionCardItem>()

        // 1. Imported / processed scan sessions in files/scans/<id>/
        val scansDir = File(filesDir, "scans")
        if (scansDir.isDirectory) {
            scansDir.listFiles { f -> f.isDirectory }?.forEach { d ->
                val scan = Scan(d)
                val frames = File(d, "images").listFiles { f -> f.isFile && f.name.endsWith(".jpg", true) }?.size ?: 0
                val hasLaser = scan.hasLaserData()
                if (frames == 0 && !hasLaser) return@forEach
                val kind = scan.kind()
                val masks = File(d, "masks").listFiles { f -> f.isFile && f.name.endsWith(".png", true) }?.size ?: 0
                val reconstructed = File(d, "sparse/0/images.txt").isFile
                val exportsDir = File(d, "exports")
                val stl = File(exportsDir, "fused-mesh.stl").takeIf { it.isFile && it.length() > 84L }
                    ?: File(exportsDir, "laser-only.stl").takeIf { it.isFile && it.length() > 84L }
                val allFiles = d.walkTopDown().filter { it.isFile }.toList()
                val latestMod = maxOf(d.lastModified(), allFiles.maxOfOrNull { it.lastModified() } ?: 0L)
                out += SessionCardItem(
                    id = d.name,
                    dir = d,
                    isRawCapture = false,
                    hasLaserSweeps = false,
                    badge = kind.badge,
                    kind = kind,
                    frames = frames,
                    masks = masks,
                    reconstructed = reconstructed,
                    stlFile = stl,
                    cloudFile = null,
                    bytes = allFiles.sumOf { it.length() },
                    modifiedMs = latestMod,
                )
            }
        }

        // 2. Raw EasyScanner capture sessions in externalFilesDir/sessions/<id>/
        val sessionsRoot = getExternalFilesDir(null)?.let { File(it, "sessions") }
        if (sessionsRoot != null && sessionsRoot.isDirectory) {
            sessionsRoot.listFiles { f -> f.isDirectory }?.forEach { d ->
                val hasSplat = File(d, "splat_session.json").isFile
                val hasLaser = File(d, "frames.csv").isFile
                val hasLegacy = File(d, "session.json").isFile
                if (!hasSplat && !hasLaser && !hasLegacy) return@forEach
                val photos = ScanLibrary.photos(d)
                val cloud = ScanLibrary.cloudOf(d)
                val allFiles = d.walkTopDown().filter { it.isFile }.toList()
                val latestMod = maxOf(d.lastModified(), allFiles.maxOfOrNull { it.lastModified() } ?: 0L)
                val badge = when {
                    hasSplat && hasLaser -> "Raw HD Fusion"
                    hasSplat -> "Raw Splat"
                    hasLaser -> "Raw Laser/Fusion"
                    else -> "Raw Capture"
                }
                val hasLaserSweeps = hasLaser && File(d, "laser").let { it.isDirectory && (it.list()?.isNotEmpty() == true) }
                out += SessionCardItem(
                    id = d.name,
                    dir = d,
                    isRawCapture = true,
                    hasLaserSweeps = hasLaserSweeps,
                    badge = badge,
                    kind = null,
                    frames = photos.size,
                    masks = 0,
                    reconstructed = false,
                    stlFile = null,
                    cloudFile = cloud,
                    bytes = allFiles.sumOf { it.length() },
                    modifiedMs = latestMod,
                )
            }
        }

        out.sortWith(compareByDescending<SessionCardItem> { it.modifiedMs }.thenByDescending { it.id })
        return out
    }

    private fun queryDisplayName(uri: Uri): String? =
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { c ->
            if (c.moveToFirst()) c.getString(0) else null
        } ?: uri.lastPathSegment

    private fun openLocalMeshPly(entry: SplatLibrary.Entry) {
        val pcSess = resolvePcSessionForEntry(entry)
        val saved = pcSess?.second?.let { com.rawmechatronics.easyscanner.PcOffloadClient.readSavedJobRef(it) }
        val baseUrl = saved?.second?.takeIf { it.isNotBlank() } ?: com.rawmechatronics.easyscanner.AppSettings.load(this).pcWorkerUrl
        val intent = Intent(this, PcMeshStudioActivity::class.java).apply {
            putExtra(PcMeshStudioActivity.EXTRA_LOCAL_PLY_PATH, entry.file.absolutePath)
            putExtra(PcMeshStudioActivity.EXTRA_LOCAL_TITLE, entry.displayName)
            saved?.first?.let { putExtra(PcMeshStudioActivity.EXTRA_JOB_ID, it) }
            pcSess?.first?.let { putExtra(PcMeshStudioActivity.EXTRA_SESSION_ID, it) }
            pcSess?.second?.let { putExtra(PcMeshStudioActivity.EXTRA_SESSION_DIR, it.absolutePath) }
            putExtra(PcMeshStudioActivity.EXTRA_BASE_URL, baseUrl)
        }
        startActivity(intent)
    }

    private fun openAholo(entry: SplatLibrary.Entry, startCrop: Boolean = false) {
        startActivity(
            Intent(this, SplatViewerActivity::class.java)
                .putExtra(SplatViewerActivity.EXTRA_PATH, entry.file.absolutePath)
                .putExtra(SplatViewerActivity.EXTRA_TITLE, entry.displayName)
                .putExtra(SplatViewerActivity.EXTRA_START_CROP, startCrop),
        )
    }

    private fun openCloudView(entry: SplatLibrary.Entry) {
        startActivity(
            Intent(this, LaserCloudViewerActivity::class.java)
                .putExtra(LaserCloudViewerActivity.EXTRA_PATH, entry.file.absolutePath)
                .putExtra(LaserCloudViewerActivity.EXTRA_TITLE, entry.displayName),
        )
    }

    private fun launchSessionAction(session: SessionCardItem, action: String) {
        val intent = if (session.isRawCapture) {
            Intent(this, PipelineActivity::class.java)
                .putExtra(PipelineActivity.EXTRA_EASYSCAN_SESSION, session.dir.absolutePath)
        } else {
            Intent(this, PipelineActivity::class.java)
                .putExtra(PipelineActivity.EXTRA_SCAN_DIR, session.dir.absolutePath)
                .putExtra(PipelineActivity.EXTRA_ACTION, action)
        }
        startActivity(intent)
    }

    private fun openRawSessionViewer(session: SessionCardItem) {
        startActivity(
            Intent(this, ScanViewActivity::class.java).apply {
                putExtra(ScanViewActivity.EXTRA_NAME, session.id)
                putExtra(ScanViewActivity.EXTRA_DIR, session.dir.absolutePath)
                session.cloudFile?.let { putExtra(ScanViewActivity.EXTRA_CLOUD, it.absolutePath) }
            },
        )
    }

    /** Resolves the raw session directory containing `frames.csv` + `laser/` for a laser cloud entry. */
    private fun backingLaserSessionFor(entry: SplatLibrary.Entry): File? {
        val f = entry.file
        // Direct session PLY: .../sessions/<id>/laser-only.ply
        val parent = f.parentFile
        if (parent != null && f.name.equals("laser-only.ply", ignoreCase = true) &&
            File(parent, "frames.csv").isFile &&
            File(parent, "laser").isDirectory
        ) {
            return parent
        }
        // CloudView splat in files/splats/laser-only-<id>.splat
        val name = f.name
        if (name.startsWith("laser-only-") && name.endsWith(".splat", ignoreCase = true)) {
            val sid = name.removePrefix("laser-only-").removeSuffix(".splat")
            val sessionsRoot = getExternalFilesDir(null)?.let { File(it, "sessions") } ?: return null
            val candidate = File(sessionsRoot, sid)
            if (File(candidate, "frames.csv").isFile && File(candidate, "laser").isDirectory) {
                return candidate
            }
        }
        return null
    }

    private fun reloadPcStorage() {
        if (pcStorageLoading) return
        pcStorageLoading = true
        pcStorageError = null
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    val url = com.rawmechatronics.easyscanner.AppSettings.load(this@SplatLibraryActivity).pcWorkerUrl
                    com.rawmechatronics.easyscanner.PcOffloadClient.fetchPcStorage(url)
                }
            }
            pcStorageLoading = false
            res.onSuccess {
                pcStorage = it
                pcStorageError = null
            }.onFailure { err ->
                pcStorageError = err.message ?: "PC worker unreachable"
            }
        }
    }

    private fun runPcStorageAction(busyKey: String, label: String, action: (String) -> String) {
        val baseUrl = pcStorage?.baseUrl ?: return
        if (pcBusyId != null) return
        pcBusyId = busyKey
        statusBanner = "$label…"
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching { action(baseUrl) }
            }
            pcBusyId = null
            res.onSuccess { msg ->
                statusBanner = msg
                reloadPcStorage()
            }.onFailure { err ->
                statusBanner = "PC action failed: ${err.message}"
                Toast.makeText(this@SplatLibraryActivity, err.message ?: "Action failed", Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun reprocessSessionOnPc(sessionId: String, sessionDir: File) {
        if (pcOffloadSessionId != null) {
            Toast.makeText(this, "PC offload already running for $pcOffloadSessionId", Toast.LENGTH_SHORT).show()
            return
        }
        val st = com.rawmechatronics.easyscanner.AppSettings.load(this)
        val detectedMode = runCatching {
            val jf = File(sessionDir, com.rawmechatronics.easyscanner.PcOffloadClient.JOB_META_FILE)
            if (jf.isFile) org.json.JSONObject(jf.readText()).optString("mode", "").ifBlank { "laser_only" }
            else if (File(sessionDir, "splat_session.json").isFile) "fusion"
            else "laser_only"
        }.getOrDefault("laser_only")
        val cancel = java.util.concurrent.atomic.AtomicBoolean(false)
        pcOffloadCancelFlag = cancel
        pcOffloadSessionId = sessionId
        statusBanner = "$sessionId: Starting PC reprocess ($detectedMode)…"
        scope.launch {
            val res = withContext(Dispatchers.IO) {
                runCatching {
                    com.rawmechatronics.easyscanner.PcOffloadClient.uploadAndProcessSession(
                        ctx = applicationContext,
                        sessionDir = sessionDir,
                        mode = detectedMode,
                        rawBaseUrl = st.pcWorkerUrl,
                        wolUrl = st.pcWorkerWolUrl,
                        wolMac = st.pcWorkerWolMac,
                        cancelFlag = cancel,
                        onProgress = { pct, stageText ->
                            runOnUiThread {
                                if (pcOffloadSessionId == sessionId) {
                                    statusBanner = "$sessionId ($pct%): $stageText"
                                }
                            }
                        },
                    )
                }
            }
            pcOffloadSessionId = null
            pcOffloadCancelFlag = null
            res.onSuccess { out ->
                val msg = "$sessionId reprocessed on ${out.gpuDevice} (${String.format(Locale.US, "%.0f", out.elapsedSec)}s)"
                statusBanner = msg
                Toast.makeText(this@SplatLibraryActivity, msg, Toast.LENGTH_LONG).show()
                reload()
                reloadPcStorage()
            }.onFailure { err ->
                val msg = "PC reprocess failed: ${err.message}"
                statusBanner = msg
                Toast.makeText(this@SplatLibraryActivity, msg, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun formatSize(bytes: Long): String = when {
        bytes >= 1024L * 1024L * 1024L -> String.format(Locale.US, "%.2f GB", bytes / (1024.0 * 1024.0 * 1024.0))
        bytes >= 1024L * 1024L -> String.format(Locale.US, "%.1f MB", bytes / (1024.0 * 1024.0))
        bytes >= 1024L -> String.format(Locale.US, "%.0f KB", bytes / 1024.0)
        else -> "$bytes B"
    }

    private fun openPcMeshStudio(sessionId: String, sessionDir: File?, explicitJobId: String? = null, explicitBaseUrl: String? = null) {
        val jobRef = com.rawmechatronics.easyscanner.PcOffloadClient.readSavedJobRef(sessionDir)
        val stUrl = com.rawmechatronics.easyscanner.AppSettings.load(this).pcWorkerUrl
        val baseUrl = explicitBaseUrl?.takeIf { it.isNotBlank() }
            ?: jobRef?.second?.takeIf { it.isNotBlank() }
            ?: stUrl
        val jid = explicitJobId?.takeIf { it.isNotBlank() } ?: jobRef?.first
        val intent = Intent(this, PcMeshStudioActivity::class.java).apply {
            jid?.let { putExtra(PcMeshStudioActivity.EXTRA_JOB_ID, it) }
            putExtra(PcMeshStudioActivity.EXTRA_SESSION_ID, sessionId)
            putExtra(PcMeshStudioActivity.EXTRA_BASE_URL, baseUrl)
            sessionDir?.let { putExtra(PcMeshStudioActivity.EXTRA_SESSION_DIR, it.absolutePath) }
        }
        startActivity(intent)
    }

    /** Extracts a timestamped EasyScanner session ID (e.g. `20261227-140411`) & backing dir from any entry. */
    private fun resolvePcSessionForEntry(entry: SplatLibrary.Entry): Pair<String, File?>? {
        val direct = backingLaserSessionFor(entry)
        if (direct != null) return direct.name to direct
        val m = Regex("""(\d{8}-\d{6})""").find(entry.file.name) ?: Regex("""(\d{8}-\d{6})""").find(entry.file.parentFile?.name.orEmpty())
        val sid = m?.groupValues?.getOrNull(1) ?: return null
        val sessionsRoot = getExternalFilesDir(null)?.let { File(it, "sessions") }
        val candidate = sessionsRoot?.let { File(it, sid) }?.takeIf { it.isDirectory }
        return sid to candidate
    }

    private fun runReflectionClean(sessionDir: File) {
        if (cleaningSessionId != null) return
        val sid = sessionDir.name
        cleaningSessionId = sid
        statusBanner = "Cleaning reflections for $sid…"
        scope.launch {
            val res = withContext(Dispatchers.Default) {
                runCatching {
                    LaserOnlyExporter.exportCleanedReflections(
                        sessionDir = sessionDir,
                        filesDir = filesDir,
                        onStatus = { msg ->
                            runOnUiThread {
                                if (cleaningSessionId == sid) statusBanner = "$sid: $msg"
                            }
                        },
                    )
                }
            }
            cleaningSessionId = null
            res.onSuccess { out ->
                val summary = out.reflectionCleanSummary ?: "Saved ${out.plyFile.name} (${out.points} pts)"
                statusBanner = "$sid → ${out.plyFile.name}: $summary"
                Toast.makeText(
                    this@SplatLibraryActivity,
                    "Saved cleaned copy: ${out.plyFile.name} (${out.points} pts)",
                    Toast.LENGTH_LONG,
                ).show()
                reload()
            }.onFailure { err ->
                val msg = "Reflection clean failed: ${err.message ?: err.javaClass.simpleName}"
                statusBanner = msg
                Toast.makeText(this@SplatLibraryActivity, msg, Toast.LENGTH_LONG).show()
            }
        }
    }

    private fun saveAndShareFile(file: File, mimeType: String, chooserTitle: String) {
        scope.launch {
            val saved = withContext(Dispatchers.IO) {
                runCatching { StlExport.copyToDownloads(this@SplatLibraryActivity, file, mimeType) }
            }
            saved.onSuccess { out ->
                statusBanner = "Saved to Download/${out.relativePath}"
                Toast.makeText(this@SplatLibraryActivity, "Saved to Download/${out.relativePath}", Toast.LENGTH_SHORT).show()
                runCatching { StlExport.launchShare(this@SplatLibraryActivity, out.uri, mimeType, chooserTitle) }
            }.onFailure { err ->
                Toast.makeText(
                    this@SplatLibraryActivity,
                    "Save failed: ${err.message ?: err.javaClass.simpleName}",
                    Toast.LENGTH_LONG,
                ).show()
            }
        }
    }

    private fun runMeshConversion(entry: SplatLibrary.Entry) {
        meshing = true
        meshProgress = 0.04f
        meshStep = "Starting mesh conversion…"
        meshResult = null
        meshError = null
        val opts = PointCloudToMeshConverter.Options(
            detail = meshDetail,
            octreeDepth = meshOctreeDepth,
            trimLevel = meshTrimLevel,
            samplesPerNode = meshSamplesPerNode,
            pointWeight = meshPointWeight,
            scale = meshScale,
            holeFillRatio = meshHoleFillRatio,
            islandAreaRatio = meshIslandAreaRatio,
            degree = meshDegree,
            boundaryType = meshBoundaryType,
            normalRadiusScale = meshNormalRadiusScale,
            normalSmoothPasses = meshNormalSmoothPasses,
            cleanFloaters = meshCleanFloaters,
            removeIslands = meshIslandAreaRatio > 0.0001f,
        )
        scope.launch {
            val res = withContext(Dispatchers.Default) {
                runCatching {
                    PointCloudToMeshConverter.convert(
                        context = this@SplatLibraryActivity,
                        source = entry.file,
                        displayName = entry.displayName,
                        options = opts,
                        onProgress = { frac, msg ->
                            runOnUiThread {
                                meshProgress = frac
                                meshStep = msg
                            }
                        },
                    )
                }
            }
            meshing = false
            res.onSuccess { out ->
                meshResult = out
                meshProgress = 1f
                meshStep = "Mesh ready"
            }.onFailure { err ->
                meshError = err.message ?: err.javaClass.simpleName
            }
        }
    }

    @OptIn(ExperimentalLayoutApi::class)
    @Composable
    private fun LibraryScreen() {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(ComposeColor(0xFF0B0D12))
                .statusBarsPadding()
                .navigationBarsPadding(),
        ) {
            // Mockup Obsidian Header Bar: Scans · [+ Import] · [Pipeline] · [✕]
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(ComposeColor(0xFF0E1119))
                    .padding(horizontal = 16.dp, vertical = 12.dp),
            ) {
                Text(
                    text = "Scans",
                    fontSize = 20.sp,
                    color = ComposeColor.White,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier.weight(1f),
                )
                Surface(
                    color = ComposeColor(0x18FFFFFF),
                    shape = RoundedCornerShape(999.dp),
                    border = BorderStroke(1.dp, ComposeColor(0x22FFFFFF)),
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .clickable { importLauncher.launch(arrayOf("*/*")) },
                ) {
                    Text(
                        text = "+ Import",
                        color = ComposeColor.White,
                        fontSize = 12.sp,
                        fontWeight = FontWeight.SemiBold,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp),
                    )
                }
                Spacer(Modifier.width(8.dp))
                Surface(
                    color = ComposeColor(0x14FFFFFF),
                    shape = RoundedCornerShape(999.dp),
                    border = BorderStroke(1.dp, ComposeColor(0x22FFFFFF)),
                    modifier = Modifier
                        .clip(RoundedCornerShape(999.dp))
                        .clickable { showPipelineSettings = true },
                ) {
                    Text(
                        text = "Pipeline",
                        color = ComposeColor(0xFFCBD5E1),
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium,
                        modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp),
                    )
                }
                Spacer(Modifier.width(8.dp))
                Surface(
                    color = ComposeColor(0x14FFFFFF),
                    shape = RoundedCornerShape(999.dp),
                    border = BorderStroke(1.dp, ComposeColor(0x1FFFFFFF)),
                    modifier = Modifier
                        .size(32.dp)
                        .clip(RoundedCornerShape(999.dp))
                        .clickable { finish() },
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Text("✕", color = ComposeColor(0xFF94A3B8), fontSize = 13.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(1.dp)
                    .background(ComposeColor(0x1AFFFFFF)),
            )

            // Clean Single-Row Filter Strip (All · Laser · Splats · Sessions)
            Row(
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier
                    .fillMaxWidth()
                    .horizontalScroll(rememberScrollState())
                    .padding(horizontal = 14.dp, vertical = 12.dp),
            ) {
                @Composable
                fun FilterPill(label: String, selected: Boolean, onClick: () -> Unit) {
                    Surface(
                        color = if (selected) ComposeColor(0xFF6366F1) else ComposeColor(0xFF131722),
                        shape = RoundedCornerShape(999.dp),
                        border = if (selected) null else BorderStroke(1.dp, ComposeColor(0x1FFFFFFF)),
                        modifier = Modifier
                            .clip(RoundedCornerShape(999.dp))
                            .clickable(onClick = onClick),
                    ) {
                        Text(
                            text = label,
                            color = if (selected) ComposeColor.White else ComposeColor(0xFF94A3B8),
                            fontSize = 12.5.sp,
                            fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                        )
                    }
                }
                FilterPill("All (${entries.size})", activeTab == Tab.FILES && fileFilter == FileFilter.ALL) {
                    activeTab = Tab.FILES
                    fileFilter = FileFilter.ALL
                }
                FilterPill("Laser", activeTab == Tab.FILES && fileFilter == FileFilter.LASER) {
                    activeTab = Tab.FILES
                    fileFilter = FileFilter.LASER
                }
                FilterPill("Splats", activeTab == Tab.FILES && fileFilter == FileFilter.SPLATS) {
                    activeTab = Tab.FILES
                    fileFilter = FileFilter.SPLATS
                }
                FilterPill("Sessions (${sessions.size})", activeTab == Tab.SESSIONS) {
                    activeTab = Tab.SESSIONS
                }
                val pcLabel = pcStorage?.let { "PC (${it.jobs.size})" } ?: "PC"
                FilterPill(pcLabel, activeTab == Tab.PC) {
                    activeTab = Tab.PC
                    reloadPcStorage()
                }
            }

            statusBanner?.let { msg ->
                Surface(
                    color = ComposeColor(0xFF132234),
                    shape = RoundedCornerShape(10.dp),
                    border = BorderStroke(1.dp, ComposeColor(0x4038BDF8)),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 4.dp),
                ) {
                    Text(
                        text = msg,
                        color = ComposeColor(0xFFBAE6FD),
                        fontSize = 12.sp,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                    )
                }
            }

            val filteredEntries = remember(entries, fileFilter) {
                when (fileFilter) {
                    FileFilter.ALL -> entries
                    FileFilter.LASER -> entries.filter {
                        it.badge.contains("Laser", ignoreCase = true) ||
                            it.badge.contains("EasyScan", ignoreCase = true) ||
                            it.file.name.contains("laser", ignoreCase = true)
                    }
                    FileFilter.SPLATS -> entries.filter {
                        val e = it.file.extension.lowercase()
                        e in setOf("splat", "spz", "pspk") || it.badge.contains("Splat", ignoreCase = true)
                    }
                }
            }

            when (activeTab) {
                Tab.FILES -> {
                    if (filteredEntries.isEmpty()) {
                        EmptyState(
                            title = if (entries.isEmpty()) "No scans or splats yet." else "No matching files.",
                            body = "Capture a Laser, Fusion, or Splat scan, or tap + Import to add a .ply / .splat file.",
                        )
                    } else {
                        LazyColumn(
                            contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 2.dp, bottom = 18.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(1f),
                        ) {
                            items(filteredEntries, key = { it.file.absolutePath }) { entry ->
                                EntryCard(entry)
                            }
                        }
                    }
                }
                Tab.SESSIONS -> {
                    if (sessions.isEmpty()) {
                        EmptyState(
                            title = "No captured sessions yet.",
                            body = "Record a Fusion, Splat, or Laser scan in EasyScanner and it will appear here to fuse or retrain.",
                        )
                    } else {
                        LazyColumn(
                            contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 2.dp, bottom = 18.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp),
                            modifier = Modifier
                                .fillMaxWidth()
                                .weight(1f),
                        ) {
                            items(sessions, key = { it.dir.absolutePath }) { session ->
                                SessionCard(session)
                            }
                        }
                    }
                }
                Tab.PC -> {
                    PcStorageTabContent(
                        modifier = Modifier
                            .fillMaxWidth()
                            .weight(1f),
                    )
                }
            }
        }

        pcConfirmDialog?.let { (title, message, onConfirm) ->
            AlertDialog(
                onDismissRequest = { pcConfirmDialog = null },
                title = { Text(title) },
                text = { Text(message) },
                confirmButton = {
                    TextButton(onClick = {
                        pcConfirmDialog = null
                        onConfirm()
                    }) { Text("Delete", color = ComposeColor(0xFFFDA4AF)) }
                },
                dismissButton = {
                    TextButton(onClick = { pcConfirmDialog = null }) { Text("Cancel") }
                },
            )
        }

        deleteTarget?.let { target ->
            AlertDialog(
                onDismissRequest = { deleteTarget = null },
                title = { Text("Delete file?") },
                text = { Text("Delete ${target.displayName} from app storage?") },
                confirmButton = {
                    TextButton(onClick = {
                        val toDelete = target
                        deleteTarget = null
                        scope.launch {
                            withContext(Dispatchers.IO) {
                                SplatLibrary.delete(this@SplatLibraryActivity, toDelete.file)
                            }
                            reload()
                        }
                    }) { Text("Delete") }
                },
                dismissButton = { TextButton(onClick = { deleteTarget = null }) { Text("Cancel") } },
            )
        }

        deleteSessionTarget?.let { target ->
            val mb = String.format(Locale.US, "%.0f MB", target.bytes / 1048576.0)
            AlertDialog(
                onDismissRequest = { deleteSessionTarget = null },
                title = { Text("Delete session?") },
                text = { Text("Delete ${target.id} ($mb) including its captured images, masks, and exports?") },
                confirmButton = {
                    TextButton(onClick = {
                        val toDelete = target
                        deleteSessionTarget = null
                        statusBanner = "Deleting ${toDelete.id}…"
                        scope.launch {
                            val ok = withContext(Dispatchers.IO) {
                                toDelete.dir.deleteRecursively()
                            }
                            statusBanner = if (ok) "Deleted ${toDelete.id}" else "Could not fully delete ${toDelete.id}"
                            reload()
                        }
                    }) { Text("Delete") }
                },
                dismissButton = { TextButton(onClick = { deleteSessionTarget = null }) { Text("Cancel") } },
            )
        }

        if (showPipelineSettings) {
            PipelineSettingsDialog(
                current = pipelineSettings,
                onSave = { updated ->
                    pipelineSettings = updated
                    updated.save(this@SplatLibraryActivity)
                    showPipelineSettings = false
                    statusBanner = "Pipeline settings saved (${updated.fusionVoxelMm} mm voxel · ${updated.sfmDenseMaxSide}px dense)"
                },
                onDismiss = { showPipelineSettings = false },
            )
        }

        meshTarget?.let { target -> MeshDialog(target) }
    }

    @Composable
    private fun ColumnScopeEmptyHelper(title: String, body: String, modifier: Modifier) {
        Column(
            verticalArrangement = Arrangement.Center,
            horizontalAlignment = Alignment.CenterHorizontally,
            modifier = modifier.padding(24.dp),
        ) {
            Text(text = title, style = MaterialTheme.typography.titleMedium, color = ComposeColor.White)
            Spacer(Modifier.height(6.dp))
            Text(text = body, style = MaterialTheme.typography.bodyMedium, color = ComposeColor(0xFFAAB4C2))
        }
    }

    @Composable
    private fun androidx.compose.foundation.layout.ColumnScope.EmptyState(title: String, body: String) {
        ColumnScopeEmptyHelper(title, body, Modifier.fillMaxWidth().weight(1f))
    }

    @Composable
    private fun CardThumbTile(tag: String, topColor: ComposeColor, borderColor: ComposeColor, accentColor: ComposeColor) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .size(54.dp)
                .clip(RoundedCornerShape(12.dp))
                .background(
                    Brush.linearGradient(
                        colors = listOf(topColor, ComposeColor(0xFF0B0D12)),
                    ),
                )
                .border(1.dp, borderColor, RoundedCornerShape(12.dp)),
        ) {
            Text(
                text = tag,
                color = accentColor,
                fontSize = 11.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 0.5.sp,
            )
        }
    }

    @Composable
    private fun InlineActionTile(
        label: String,
        modifier: Modifier = Modifier,
        danger: Boolean = false,
        enabled: Boolean = true,
        onClick: () -> Unit,
    ) {
        Surface(
            color = if (danger) ComposeColor(0x26F43F5E) else ComposeColor(0x12FFFFFF),
            shape = RoundedCornerShape(9.dp),
            border = BorderStroke(1.dp, if (danger) ComposeColor(0x45F43F5E) else ComposeColor(0x14FFFFFF)),
            modifier = modifier
                .clip(RoundedCornerShape(9.dp))
                .clickable(enabled = enabled, onClick = onClick),
        ) {
            Text(
                text = label,
                color = when {
                    !enabled -> ComposeColor(0xFF64748B)
                    danger -> ComposeColor(0xFFFDA4AF)
                    else -> ComposeColor(0xFFE2E8F0)
                },
                fontSize = 12.sp,
                fontWeight = FontWeight.Medium,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
            )
        }
    }

    @Composable
    private fun PcStorageTabContent(modifier: Modifier = Modifier) {
        val st = pcStorage
        val hasActivePcJobs = st?.jobs?.any { it.state in setOf("queued", "running") } == true
        LaunchedEffect(activeTab, hasActivePcJobs) {
            while (activeTab == Tab.PC && hasActivePcJobs) {
                kotlinx.coroutines.delay(3000L)
                reloadPcStorage()
            }
        }
        if (pcStorageLoading && st == null) {
            Box(modifier = modifier, contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    androidx.compose.material3.CircularProgressIndicator(color = ComposeColor(0xFF38BDF8))
                    Text("Connecting to PC worker…", color = ComposeColor(0xFF94A3B8), fontSize = 13.sp)
                }
            }
            return
        }
        if (pcStorageError != null && st == null) {
            Box(modifier = modifier.padding(24.dp), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    Text("PC Worker Offline", color = ComposeColor.White, fontSize = 16.sp, fontWeight = FontWeight.Bold)
                    Text(pcStorageError.orEmpty(), color = ComposeColor(0xFFFDA4AF), fontSize = 12.5.sp)
                    Button(
                        onClick = { reloadPcStorage() },
                        colors = ButtonDefaults.buttonColors(containerColor = ComposeColor(0xFF38BDF8), contentColor = ComposeColor(0xFF082F49)),
                    ) {
                        Text("Retry", fontWeight = FontWeight.Bold)
                    }
                }
            }
            return
        }
        if (st == null) return

        LazyColumn(
            contentPadding = PaddingValues(start = 14.dp, end = 14.dp, top = 2.dp, bottom = 20.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
            modifier = modifier,
        ) {
            item(key = "pc_storage_header") {
                Surface(
                    color = ComposeColor(0xFF131A29),
                    shape = RoundedCornerShape(16.dp),
                    border = BorderStroke(1.dp, ComposeColor(0x3838BDF8)),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${st.hostname} · PC Storage",
                                    color = ComposeColor.White,
                                    fontSize = 15.sp,
                                    fontWeight = FontWeight.Bold,
                                )
                                Text(
                                    text = "${formatSize(st.diskFreeBytes)} free of ${formatSize(st.diskTotalBytes)}",
                                    color = ComposeColor(0xFF6EE7B7),
                                    fontSize = 12.sp,
                                    fontWeight = FontWeight.Medium,
                                )
                            }
                            InlineActionTile(
                                label = if (pcStorageLoading) "…" else "↻ Refresh",
                                enabled = !pcStorageLoading && pcBusyId == null,
                                onClick = { reloadPcStorage() },
                            )
                        }
                        Text(
                            text = "Scans: ${formatSize(st.jobsBytes)} (${st.jobs.size}) · Calibrations: ${formatSize(st.calibrationsBytes)} (${st.calibrationsCount})",
                            color = ComposeColor(0xFFCBD5E1),
                            fontSize = 12.sp,
                        )
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            if (st.calibrationsCount > 0) {
                                InlineActionTile(
                                    label = "Purge Calibs (${formatSize(st.calibrationsBytes)})",
                                    danger = true,
                                    enabled = pcBusyId == null,
                                    modifier = Modifier.weight(1f),
                                    onClick = {
                                        pcConfirmDialog = Triple(
                                            "Purge PC Calibrations?",
                                            "Delete ${st.calibrationsCount} calibration bundles (${formatSize(st.calibrationsBytes)}) from ${st.hostname}? Your phone keeps its saved calibration.",
                                        ) {
                                            runPcStorageAction("purge_cal", "Purging PC calibrations") { base ->
                                                val (cnt, freed) = com.rawmechatronics.easyscanner.PcOffloadClient.purgePcCalibrations(base)
                                                "Deleted $cnt PC calibration bundles (${formatSize(freed)} freed)"
                                            }
                                        }
                                    },
                                )
                            }
                            if (st.jobs.any { it.state !in setOf("queued", "running") }) {
                                InlineActionTile(
                                    label = "Delete All Scans",
                                    danger = true,
                                    enabled = pcBusyId == null,
                                    modifier = Modifier.weight(1f),
                                    onClick = {
                                        pcConfirmDialog = Triple(
                                            "Delete ALL PC Scans?",
                                            "Permanently delete all completed scan jobs (${formatSize(st.jobsBytes)}) on ${st.hostname}? Files already downloaded to your phone stay intact.",
                                        ) {
                                            runPcStorageAction("purge_jobs", "Deleting completed PC jobs") { base ->
                                                val (cnt, freed) = com.rawmechatronics.easyscanner.PcOffloadClient.purgePcCompletedJobs(base)
                                                "Deleted $cnt PC scan jobs (${formatSize(freed)} freed)"
                                            }
                                        }
                                    },
                                )
                            }
                        }
                    }
                }
            }

            if (st.jobs.isEmpty()) {
                item(key = "pc_empty") {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(vertical = 32.dp),
                    ) {
                        Text(
                            text = "No scan sessions on ${st.hostname}.",
                            color = ComposeColor.White,
                            fontSize = 15.sp,
                            fontWeight = FontWeight.SemiBold,
                        )
                        Text(
                            text = "PC storage is clean.",
                            color = ComposeColor(0xFF94A3B8),
                            fontSize = 12.5.sp,
                            modifier = Modifier.padding(top = 4.dp),
                        )
                    }
                }
            } else {
                items(st.jobs, key = { it.jobId }) { job ->
                    PcJobCard(job, st.baseUrl)
                }
            }
        }
    }

    @Composable
    private fun PcJobCard(
        job: com.rawmechatronics.easyscanner.PcOffloadClient.PcJobStorageItem,
        baseUrl: String,
    ) {
        val active = job.state in setOf("queued", "running")
        val timeText = if (job.createdAtSec > 0.0) {
            SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()).format(Date((job.createdAtSec * 1000.0).toLong()))
        } else ""
        val isBusy = pcBusyId == job.jobId
        val localSessionDir = remember(job.sessionId) {
            getExternalFilesDir(null)?.let { File(File(it, "sessions"), job.sessionId) }?.takeIf { it.isDirectory }
        }
        Surface(
            color = ComposeColor(0xFF131722),
            shape = RoundedCornerShape(16.dp),
            border = BorderStroke(1.dp, ComposeColor(0x1CFFFFFF)),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = job.sessionId.ifBlank { job.jobId },
                            color = ComposeColor.White,
                            fontSize = 14.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                        Text(
                            text = "${formatSize(job.totalBytes)} · raw ${formatSize(job.inputBytes)} · cache ${formatSize(job.cacheBytes)} · out ${formatSize(job.outputBytes)}",
                            color = ComposeColor(0xFFCBD5E1),
                            fontSize = 11.5.sp,
                        )
                        Text(
                            text = if (active) {
                                "${job.state.uppercase(Locale.US)} ${job.progressPct}% · ${job.detail.ifBlank { "Working on PC GPU…" }}"
                            } else {
                                listOf(job.mode, job.state, timeText).filter { it.isNotBlank() }.joinToString(" · ")
                            },
                            color = if (active) ComposeColor(0xFF38BDF8) else ComposeColor(0xFF64748B),
                            fontSize = 11.sp,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    if (job.canLiveMesh && !active) {
                        Button(
                            onClick = { openPcMeshStudio(job.sessionId, localSessionDir, job.jobId, baseUrl) },
                            shape = RoundedCornerShape(10.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = ComposeColor(0xFF0EA5E9),
                                contentColor = ComposeColor(0xFF082F49),
                            ),
                            contentPadding = PaddingValues(horizontal = 10.dp, vertical = 0.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(36.dp),
                        ) {
                            Text("🎛 Live Studio", fontSize = 12.sp, fontWeight = FontWeight.Bold, maxLines = 1)
                        }
                    }
                    if (!active && (job.canReprocess || localSessionDir != null)) {
                        InlineActionTile(
                            label = if (isBusy || pcOffloadSessionId == job.sessionId) "…" else "↻ Reprocess",
                            enabled = pcBusyId == null && pcOffloadSessionId == null,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                if (job.canReprocess) {
                                    pcConfirmDialog = Triple(
                                        "Reprocess on PC GPU?",
                                        "Re-run full reconstruction on ${job.sessionId} using the latest PC pipeline (in-place, no re-upload needed)?",
                                    ) {
                                        runPcStorageAction(job.jobId, "Queuing reprocess for ${job.sessionId}") { base ->
                                            val q = com.rawmechatronics.easyscanner.PcOffloadClient.reprocessPcJob(base, job.jobId)
                                            "Reprocessing ${q.sessionId} on PC GPU…"
                                        }
                                    }
                                } else if (localSessionDir != null) {
                                    pcConfirmDialog = Triple(
                                        "Re-upload & Reprocess?",
                                        "This older PC job predates raw pose backup. Re-upload untouched raw capture for ${job.sessionId} from your phone and run the latest PC pipeline?",
                                    ) {
                                        reprocessSessionOnPc(job.sessionId, localSessionDir)
                                    }
                                }
                            },
                        )
                    }
                    if (!active && job.inputBytes > 1024L * 1024L) {
                        InlineActionTile(
                            label = if (isBusy) "…" else "Trim Raw",
                            enabled = pcBusyId == null,
                            modifier = Modifier.weight(1f),
                            onClick = {
                                pcConfirmDialog = Triple(
                                    "Trim Raw Input?",
                                    "Remove ${formatSize(job.inputBytes)} of raw frames for ${job.sessionId} on PC? Finished downloads and cached Live Mesh stay intact.",
                                ) {
                                    runPcStorageAction(job.jobId, "Trimming ${job.sessionId}") { base ->
                                        val freed = com.rawmechatronics.easyscanner.PcOffloadClient.trimPcJobRaw(base, job.jobId)
                                        "Trimmed ${job.sessionId} (${formatSize(freed)} freed)"
                                    }
                                }
                            },
                        )
                    }
                    if (!active) {
                        InlineActionTile(
                            label = if (isBusy) "…" else "✕ Delete",
                            danger = true,
                            enabled = pcBusyId == null,
                            modifier = Modifier.weight(0.9f),
                            onClick = {
                                pcConfirmDialog = Triple(
                                    "Delete PC Session?",
                                    "Permanently delete ${job.sessionId} (${formatSize(job.totalBytes)}) from PC? Downloads on your phone are not affected.",
                                ) {
                                    runPcStorageAction(job.jobId, "Deleting ${job.sessionId}") { base ->
                                        val freed = com.rawmechatronics.easyscanner.PcOffloadClient.deletePcJob(base, job.jobId)
                                        "Deleted ${job.sessionId} from PC (${formatSize(freed)} freed)"
                                    }
                                }
                            },
                        )
                    }
                }
            }
        }
    }

    @Composable
    private fun EntryCard(entry: SplatLibrary.Entry) {
        val ext = entry.file.extension.lowercase()
        val sizeMb = String.format(Locale.US, "%.1f MB", entry.file.length() / (1024.0 * 1024.0))
        val timeText = SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()).format(Date(entry.modifiedMs))
        val backingSession = remember(entry.file.absolutePath) { backingLaserSessionFor(entry) }
        val isTriangleMesh = remember(entry.file.absolutePath, entry.modifiedMs) {
            com.rawmechatronics.easyscanner.PlyMeshLoader.isTriangleMeshPly(entry.file)
        }
        val canMakeStl = remember(entry.file.absolutePath) { PointCloudToMeshConverter.canConvert(entry.file) }
        val isCleaningThis = backingSession != null && cleaningSessionId == backingSession.name
        var drawerOpen by remember(entry.file.absolutePath) { mutableStateOf(false) }

        val isLaser = entry.badge.contains("Laser", ignoreCase = true) || entry.file.name.contains("laser", ignoreCase = true)
        val isSplat = ext in setOf("splat", "spz", "pspk") || entry.badge.contains("Splat", ignoreCase = true)
        val thumbTag: String
        val thumbTop: ComposeColor
        val thumbBorder: ComposeColor
        val badgeBg: ComposeColor
        val badgeFg: ComposeColor
        when {
            isTriangleMesh -> {
                thumbTag = "MESH"; thumbTop = ComposeColor(0xFF065F46); thumbBorder = ComposeColor(0x6634D399)
                badgeBg = ComposeColor(0x2A10B981); badgeFg = ComposeColor(0xFF6EE7B7)
            }
            isLaser -> {
                thumbTag = "LASER"; thumbTop = ComposeColor(0xFF064E3B); thumbBorder = ComposeColor(0x5534D399)
                badgeBg = ComposeColor(0x2610B981); badgeFg = ComposeColor(0xFF6EE7B7)
            }
            isSplat -> {
                thumbTag = "SPLAT"; thumbTop = ComposeColor(0xFF312E81); thumbBorder = ComposeColor(0x55818CF8)
                badgeBg = ComposeColor(0x2E6366F1); badgeFg = ComposeColor(0xFFA5B4FC)
            }
            else -> {
                thumbTag = "3D"; thumbTop = ComposeColor(0xFF0C4A6E); thumbBorder = ComposeColor(0x5538BDF8)
                badgeBg = ComposeColor(0x2638BDF8); badgeFg = ComposeColor(0xFF7DD3FC)
            }
        }

        Surface(
            color = ComposeColor(0xFF131722),
            shape = RoundedCornerShape(16.dp),
            border = BorderStroke(1.dp, ComposeColor(0x1CFFFFFF)),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    CardThumbTile(
                        tag = thumbTag,
                        topColor = thumbTop,
                        borderColor = thumbBorder,
                        accentColor = badgeFg,
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                text = entry.displayName,
                                color = ComposeColor.White,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Surface(
                                color = if (isCleaningThis) ComposeColor(0x33F59E0B) else badgeBg,
                                shape = RoundedCornerShape(6.dp),
                                modifier = Modifier.padding(start = 8.dp),
                            ) {
                                Text(
                                    text = if (isCleaningThis) "Cleaning…" else entry.badge,
                                    color = if (isCleaningThis) ComposeColor(0xFFFDE68A) else badgeFg,
                                    fontSize = 10.5.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                                )
                            }
                        }
                        Text(
                            text = "$sizeMb · ${ext.uppercase(Locale.US)}",
                            color = ComposeColor(0xFFCBD5E1),
                            fontSize = 12.sp,
                            modifier = Modifier.padding(top = 2.dp),
                        )
                        Text(
                            text = timeText,
                            color = ComposeColor(0xFF64748B),
                            fontSize = 11.sp,
                            modifier = Modifier.padding(top = 1.dp),
                        )
                    }
                }

                Spacer(Modifier.height(10.dp))
                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Button(
                        onClick = {
                            if (isTriangleMesh) openLocalMeshPly(entry) else openAholo(entry, startCrop = false)
                        },
                        shape = RoundedCornerShape(11.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (isTriangleMesh) ComposeColor(0xFF10B981) else ComposeColor(0xFF6366F1),
                            contentColor = if (isTriangleMesh) ComposeColor(0xFF042F2E) else ComposeColor.White,
                        ),
                        contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                        modifier = Modifier
                            .weight(1f)
                            .height(38.dp),
                    ) {
                        Text(
                            text = if (isTriangleMesh) "View Mesh" else "View 3D",
                            fontSize = 12.5.sp,
                            fontWeight = FontWeight.SemiBold,
                            maxLines = 1,
                        )
                    }
                    Surface(
                        color = ComposeColor(0x16FFFFFF),
                        shape = RoundedCornerShape(11.dp),
                        border = BorderStroke(1.dp, ComposeColor(0x1AFFFFFF)),
                        modifier = Modifier
                            .weight(1f)
                            .height(38.dp)
                            .clip(RoundedCornerShape(11.dp))
                            .clickable {
                                if (canMakeStl) {
                                    meshTarget = entry
                                    meshResult = null
                                    meshError = null
                                    meshProgress = 0f
                                    meshStep = ""
                                } else {
                                    saveAndShareFile(entry.file, StlExport.PLY_MIME, "Share ${entry.displayName}")
                                }
                            },
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Text(
                                text = if (canMakeStl) "Create STL" else "Share",
                                color = ComposeColor.White,
                                fontSize = 12.5.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                            )
                        }
                    }
                    Surface(
                        color = if (drawerOpen) ComposeColor(0x28FFFFFF) else ComposeColor(0x0EFFFFFF),
                        shape = RoundedCornerShape(11.dp),
                        border = BorderStroke(1.dp, ComposeColor(0x1FFFFFFF)),
                        modifier = Modifier
                            .width(42.dp)
                            .height(38.dp)
                            .clip(RoundedCornerShape(11.dp))
                            .clickable { drawerOpen = !drawerOpen },
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Text("⋯", color = ComposeColor(0xFFCBD5E1), fontSize = 15.sp, fontWeight = FontWeight.Bold)
                        }
                    }
                }

                // Inline 2-column action drawer (matches mockup!)
                if (drawerOpen) {
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        color = ComposeColor(0xB3080A10),
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, ComposeColor(0x18FFFFFF)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        val actions = ArrayList<Triple<String, Boolean, () -> Unit>>()
                        val pcSess = resolvePcSessionForEntry(entry)
                        if (pcSess != null && !isSplat) {
                            actions += Triple("🎛 Live Studio (PC)", false) {
                                drawerOpen = false
                                openPcMeshStudio(pcSess.first, pcSess.second)
                            }
                        }
                        if (backingSession != null) {
                            actions += Triple(
                                if (isCleaningThis) "Cleaning…" else "✨ Clean Reflections",
                                false,
                            ) {
                                drawerOpen = false
                                if (cleaningSessionId == null) runReflectionClean(backingSession)
                            }
                        }
                        if (isTriangleMesh) {
                            actions += Triple("👁 Points (PocketSplat)", false) {
                                drawerOpen = false
                                openAholo(entry, startCrop = false)
                            }
                        }
                        if (ext in setOf("ply", "splat")) {
                            actions += Triple("✂ Crop 3D Box", false) {
                                drawerOpen = false
                                openAholo(entry, startCrop = true)
                            }
                            actions += Triple("👁 CloudView", false) {
                                drawerOpen = false
                                openCloudView(entry)
                            }
                        }
                        if (canMakeStl) {
                            actions += Triple("↗ Share ${ext.uppercase(Locale.US)}", false) {
                                drawerOpen = false
                                saveAndShareFile(entry.file, StlExport.PLY_MIME, "Share ${entry.displayName}")
                            }
                        }
                        if (entry.canDelete) {
                            actions += Triple("✕ Delete", true) {
                                drawerOpen = false
                                deleteTarget = entry
                            }
                        }
                        Column(
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.padding(8.dp),
                        ) {
                            actions.chunked(2).forEach { pair ->
                                Row(
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    pair.forEach { (lbl, isDanger, act) ->
                                        InlineActionTile(
                                            label = lbl,
                                            danger = isDanger,
                                            enabled = !(lbl == "Cleaning…" && cleaningSessionId != null),
                                            onClick = act,
                                            modifier = Modifier.weight(1f),
                                        )
                                    }
                                    if (pair.size == 1) Spacer(Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun SessionCard(session: SessionCardItem) {
        val timeText = SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()).format(Date(session.modifiedMs))
        val sizeMb = String.format(Locale.US, "%.0f MB", session.bytes / 1048576.0)
        val summaryParts = ArrayList<String>(5).apply {
            if (session.frames > 0) add("${session.frames} photos")
            if (session.masks > 0) add("${session.masks} masks")
            if (!session.isRawCapture && session.kind != ScanKind.LASER_ONLY) {
                add(if (session.reconstructed) "reconstructed" else "not reconstructed")
            }
            add(sizeMb)
        }
        val isCleaningThis = cleaningSessionId == session.id
        var drawerOpen by remember(session.dir.absolutePath) { mutableStateOf(false) }

        val thumbTag: String
        val thumbTop: ComposeColor
        val thumbBorder: ComposeColor
        val badgeBg: ComposeColor
        val badgeFg: ComposeColor
        when {
            session.isRawCapture -> {
                thumbTag = "RAW"; thumbTop = ComposeColor(0xFF452A0A); thumbBorder = ComposeColor(0x55F59E0B)
                badgeBg = ComposeColor(0x28F59E0B); badgeFg = ComposeColor(0xFFFCD34D)
            }
            session.kind == ScanKind.FUSED -> {
                thumbTag = "FUSE"; thumbTop = ComposeColor(0xFF312E81); thumbBorder = ComposeColor(0x55818CF8)
                badgeBg = ComposeColor(0x2E6366F1); badgeFg = ComposeColor(0xFFA5B4FC)
            }
            else -> {
                thumbTag = "SPLAT"; thumbTop = ComposeColor(0xFF0C4A6E); thumbBorder = ComposeColor(0x5538BDF8)
                badgeBg = ComposeColor(0x2638BDF8); badgeFg = ComposeColor(0xFF7DD3FC)
            }
        }

        Surface(
            color = ComposeColor(0xFF131722),
            shape = RoundedCornerShape(16.dp),
            border = BorderStroke(1.dp, ComposeColor(0x1CFFFFFF)),
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    CardThumbTile(
                        tag = thumbTag,
                        topColor = thumbTop,
                        borderColor = thumbBorder,
                        accentColor = badgeFg,
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.fillMaxWidth(),
                        ) {
                            Text(
                                text = session.id,
                                color = ComposeColor.White,
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis,
                                modifier = Modifier.weight(1f),
                            )
                            Surface(
                                color = badgeBg,
                                shape = RoundedCornerShape(6.dp),
                                modifier = Modifier.padding(start = 8.dp),
                            ) {
                                Text(
                                    text = if (isCleaningThis) "Cleaning…" else session.badge,
                                    color = badgeFg,
                                    fontSize = 10.5.sp,
                                    fontWeight = FontWeight.SemiBold,
                                    modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
                                )
                            }
                        }
                        Text(
                            text = summaryParts.joinToString(" · "),
                            color = ComposeColor(0xFFCBD5E1),
                            fontSize = 12.sp,
                            modifier = Modifier.padding(top = 2.dp),
                        )
                        Text(
                            text = timeText,
                            color = ComposeColor(0xFF64748B),
                            fontSize = 11.sp,
                            modifier = Modifier.padding(top = 1.dp),
                        )
                    }
                }

                Spacer(Modifier.height(10.dp))
                val stlUsedAsSecondary = !session.isRawCapture &&
                    !(session.kind == ScanKind.FUSED && session.reconstructed) &&
                    session.stlFile != null

                Row(
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    val primarySpec: Pair<String, () -> Unit>? = when {
                        session.isRawCapture -> "Import & Process" to { launchSessionAction(session, PipelineActivity.ACTION_REDO) }
                        session.kind == ScanKind.FUSED && session.reconstructed -> "Fuse & Train" to { launchSessionAction(session, PipelineActivity.ACTION_FUSE_TRAIN) }
                        session.kind == ScanKind.SPLAT_ONLY && session.reconstructed -> "Train Splat" to { launchSessionAction(session, PipelineActivity.ACTION_TRAIN) }
                        session.kind != ScanKind.LASER_ONLY -> "Redo / Mask" to { launchSessionAction(session, PipelineActivity.ACTION_REDO) }
                        else -> null
                    }
                    val secondarySpec: Pair<String, () -> Unit>? = when {
                        session.isRawCapture && (session.cloudFile != null || session.frames > 0) -> "View Raw" to { openRawSessionViewer(session) }
                        !session.isRawCapture && session.kind == ScanKind.FUSED && session.reconstructed -> "Fuse Cloud" to { launchSessionAction(session, PipelineActivity.ACTION_FUSE) }
                        stlUsedAsSecondary -> "Share STL" to { saveAndShareFile(session.stlFile!!, StlExport.STL_MIME, "Share STL Mesh") }
                        else -> null
                    }
                    if (primarySpec != null) {
                        Button(
                            onClick = primarySpec.second,
                            shape = RoundedCornerShape(11.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = ComposeColor(0xFF6366F1),
                                contentColor = ComposeColor.White,
                            ),
                            contentPadding = PaddingValues(horizontal = 12.dp, vertical = 0.dp),
                            modifier = Modifier
                                .weight(1f)
                                .height(38.dp),
                        ) {
                            Text(primarySpec.first, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                        }
                    }
                    if (secondarySpec != null) {
                        Surface(
                            color = ComposeColor(0x16FFFFFF),
                            shape = RoundedCornerShape(11.dp),
                            border = BorderStroke(1.dp, ComposeColor(0x1AFFFFFF)),
                            modifier = Modifier
                                .weight(1f)
                                .height(38.dp)
                                .clip(RoundedCornerShape(11.dp))
                                .clickable(onClick = secondarySpec.second),
                        ) {
                            Box(contentAlignment = Alignment.Center) {
                                Text(secondarySpec.first, color = ComposeColor.White, fontSize = 12.5.sp, fontWeight = FontWeight.SemiBold, maxLines = 1)
                            }
                        }
                    }
                    Surface(
                        color = if (drawerOpen) ComposeColor(0x28FFFFFF) else ComposeColor(0x0EFFFFFF),
                        shape = RoundedCornerShape(11.dp),
                        border = BorderStroke(1.dp, ComposeColor(0x1FFFFFFF)),
                        modifier = Modifier
                            .width(42.dp)
                            .height(38.dp)
                            .clip(RoundedCornerShape(11.dp))
                            .clickable { drawerOpen = !drawerOpen },
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Text("⋯", color = ComposeColor(0xFFCBD5E1), fontSize = 15.sp, fontWeight = FontWeight.Bold)
                        }
                    }
                }

                if (drawerOpen) {
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        color = ComposeColor(0xB3080A10),
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, ComposeColor(0x18FFFFFF)),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        val actions = ArrayList<Triple<String, Boolean, () -> Unit>>()
                        val hasJobRef = File(session.dir, com.rawmechatronics.easyscanner.PcOffloadClient.JOB_STATE_FILE).isFile
                        if (session.hasLaserSweeps || hasJobRef) {
                            actions += Triple("🎛 Live Studio (PC)", false) {
                                drawerOpen = false
                                openPcMeshStudio(session.id, session.dir)
                            }
                        }
                        if (session.hasLaserSweeps) {
                            val isReprocThis = pcOffloadSessionId == session.id
                            actions += Triple(
                                when {
                                    isReprocThis -> "Reprocessing…"
                                    hasJobRef -> "↻ Reprocess on PC"
                                    else -> "⚡ Process on PC"
                                },
                                false,
                            ) {
                                drawerOpen = false
                                if (pcOffloadSessionId == null) reprocessSessionOnPc(session.id, session.dir)
                            }
                        }
                        if (session.isRawCapture && session.hasLaserSweeps) {
                            actions += Triple(
                                if (isCleaningThis) "Cleaning…" else "✨ Clean Reflections",
                                false,
                            ) {
                                drawerOpen = false
                                if (cleaningSessionId == null) runReflectionClean(session.dir)
                            }
                        }
                        if (!session.isRawCapture) {
                            if ((session.kind == ScanKind.FUSED || session.kind == ScanKind.SPLAT_ONLY) && session.reconstructed) {
                                actions += Triple("↺ Redo / Mask", false) {
                                    drawerOpen = false
                                    launchSessionAction(session, PipelineActivity.ACTION_REDO)
                                }
                            }
                            if (!stlUsedAsSecondary && session.stlFile != null) {
                                val stl = session.stlFile
                                actions += Triple("↗ Share STL", false) {
                                    drawerOpen = false
                                    saveAndShareFile(stl, StlExport.STL_MIME, "Share STL Mesh")
                                }
                            }
                            actions += Triple("↗ Export PC Zip", false) {
                                drawerOpen = false
                                launchSessionAction(session, PipelineActivity.ACTION_EXPORT_PC)
                            }
                        }
                        actions += Triple("✕ Delete", true) {
                            drawerOpen = false
                            deleteSessionTarget = session
                        }
                        Column(
                            verticalArrangement = Arrangement.spacedBy(6.dp),
                            modifier = Modifier.padding(8.dp),
                        ) {
                            actions.chunked(2).forEach { pair ->
                                Row(
                                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                                    modifier = Modifier.fillMaxWidth(),
                                ) {
                                    pair.forEach { (lbl, isDanger, act) ->
                                        InlineActionTile(
                                            label = lbl,
                                            danger = isDanger,
                                            enabled = !(lbl == "Cleaning…" && cleaningSessionId != null),
                                            onClick = act,
                                            modifier = Modifier.weight(1f),
                                        )
                                    }
                                    if (pair.size == 1) Spacer(Modifier.weight(1f))
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun PipelineSettingsDialog(
        current: PipelineSettings,
        onSave: (PipelineSettings) -> Unit,
        onDismiss: () -> Unit,
    ) {
        var s by remember { mutableStateOf(current) }
        var voxelPresetRev by remember { mutableIntStateOf(0) }
        var showAdvanced by remember { mutableStateOf(false) }
        AlertDialog(
            onDismissRequest = onDismiss,
            title = { Text("Pipeline Settings") },
            text = {
                Column(
                    modifier = Modifier
                        .heightIn(max = 520.dp)
                        .verticalScroll(rememberScrollState()),
                ) {
                    Text("Mesh Resolution (STL)", style = MaterialTheme.typography.titleSmall)
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        for (preset in listOf(0.5f, 1.0f, 1.5f)) {
                            val selected = kotlin.math.abs(s.fusionVoxelMm - preset) < 0.05f
                            if (selected) {
                                Button(
                                    onClick = {
                                        s = s.copy(fusionVoxelMm = preset)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text("${preset}mm") }
                            } else {
                                TextButton(
                                    onClick = {
                                        s = s.copy(fusionVoxelMm = preset)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text("${preset}mm") }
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
                                Button(
                                    onClick = {
                                        s = s.copy(poissonTrimLevel = trimVal)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label) }
                            } else {
                                TextButton(
                                    onClick = {
                                        s = s.copy(poissonTrimLevel = trimVal)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label) }
                            }
                        }
                    }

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
                                Button(
                                    onClick = { s = s.copy(sfmFeatureMode = modeVal) },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label, maxLines = 1) }
                            } else {
                                TextButton(
                                    onClick = { s = s.copy(sfmFeatureMode = modeVal) },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label, maxLines = 1) }
                            }
                        }
                    }

                    Spacer(Modifier.height(6.dp))
                    Text("Splat Training Quality", style = MaterialTheme.typography.labelMedium)
                    Row(
                        modifier = Modifier.fillMaxWidth().padding(vertical = 4.dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        for ((label, steps) in listOf("3k Fast" to 3000, "7k Bal" to 7000, "15k HQ" to 15000)) {
                            if (s.trainSteps == steps) {
                                Button(
                                    onClick = {
                                        s = s.copy(trainSteps = steps)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label, maxLines = 1) }
                            } else {
                                TextButton(
                                    onClick = {
                                        s = s.copy(trainSteps = steps)
                                        voxelPresetRev++
                                    },
                                    modifier = Modifier.weight(1f),
                                ) { Text(label, maxLines = 1) }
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
                        Spacer(Modifier.height(8.dp))
                        Text("Screened Poisson Solver", style = MaterialTheme.typography.titleSmall)
                        SettingsNumberField("Fusion voxel (mm)", s.fusionVoxelMm, resetKey = voxelPresetRev) {
                            s = s.copy(fusionVoxelMm = it.coerceIn(0.4f, 6.0f))
                        }
                        SettingsNumberField("Poisson max depth (5-12)", s.poissonMaxDepth.toFloat(), resetKey = voxelPresetRev) {
                            s = s.copy(poissonMaxDepth = it.toInt().coerceIn(5, 12))
                        }
                        SettingsNumberField("Density trim (0=solid .. 1.0)", s.poissonTrimLevel, resetKey = voxelPresetRev) {
                            s = s.copy(poissonTrimLevel = it.coerceIn(0f, 1f))
                        }
                        SettingsNumberField("Smoothness (samples/node 1-40)", s.poissonSamplesPerNode, resetKey = voxelPresetRev) {
                            s = s.copy(poissonSamplesPerNode = it.coerceIn(1f, 40f))
                        }
                        SettingsNumberField("Point fidelity (weight 0-16)", s.poissonPointWeight, resetKey = voxelPresetRev) {
                            s = s.copy(poissonPointWeight = it.coerceIn(0f, 16f))
                        }
                        SettingsToggleRow("Quadratic B-spline (smoother, slower)", s.poissonDegree >= 2) { q ->
                            s = s.copy(poissonDegree = if (q) 2 else 1)
                        }
                        SettingsToggleRow("Dirichlet boundary (tight closed shell)", s.poissonBoundary == 1) { d ->
                            s = s.copy(poissonBoundary = if (d) 1 else 0)
                        }
                        SettingsNumberField("Bounding padding scale (1.05-2.0)", s.poissonScale, resetKey = voxelPresetRev) {
                            s = s.copy(poissonScale = it.coerceIn(1.05f, 2.0f))
                        }
                        SettingsNumberField("Hole fill ratio % (0-5)", s.poissonHoleFillRatio * 100f, resetKey = voxelPresetRev) {
                            s = s.copy(poissonHoleFillRatio = (it / 100f).coerceIn(0f, 0.05f))
                        }
                        SettingsNumberField("Island prune ratio % (0-10)", s.poissonIslandRatio * 100f, resetKey = voxelPresetRev) {
                            s = s.copy(poissonIslandRatio = (it / 100f).coerceIn(0f, 0.10f))
                        }

                        Spacer(Modifier.height(8.dp))
                        Text("SfM & Dense MVS (Parallax)", style = MaterialTheme.typography.titleSmall)
                        SettingsNumberField("Feature side", s.sfmFeatureSide.toFloat()) { s = s.copy(sfmFeatureSide = it.toInt().coerceAtLeast(256)) }
                        SettingsNumberField("Max features", s.sfmMaxFeatures.toFloat()) { s = s.copy(sfmMaxFeatures = it.toInt().coerceAtLeast(100)) }
                        SettingsNumberField("Match window", s.sfmMatchWindow.toFloat()) { s = s.copy(sfmMatchWindow = it.toInt().coerceIn(1, 50)) }
                        SettingsNumberField("Ratio test", s.sfmRatio) { s = s.copy(sfmRatio = it) }
                        SettingsNumberField("Max reproj (px)", s.sfmMaxReproj) { s = s.copy(sfmMaxReproj = it) }
                        SettingsNumberField("Min tri angle", s.sfmMinTriAngle) { s = s.copy(sfmMinTriAngle = it) }
                        SettingsToggleRow("Dense stereo", s.sfmDense) { s = s.copy(sfmDense = it) }
                        SettingsNumberField("Dense side", s.sfmDenseMaxSide.toFloat()) { s = s.copy(sfmDenseMaxSide = it.toInt().coerceAtLeast(256)) }
                        SettingsNumberField("Dense images", s.sfmDenseMaxImages.toFloat()) { s = s.copy(sfmDenseMaxImages = it.toInt().coerceIn(1, 200)) }
                        SettingsToggleRow("Rolling shutter", s.sfmRollingShutter) { s = s.copy(sfmRollingShutter = it) }
                        SettingsNumberField("Marker (mm)", s.sfmMarkerMm) { s = s.copy(sfmMarkerMm = it) }

                        Spacer(Modifier.height(8.dp))
                        Text("Cross3DGS Training (Vulkan)", style = MaterialTheme.typography.titleSmall)
                        SettingsNumberField("Steps", s.trainSteps.toFloat(), resetKey = voxelPresetRev) { s = s.copy(trainSteps = it.toInt().coerceIn(100, 100000)) }
                        SettingsNumberField("Max splats", s.maxSplats.toFloat()) { s = s.copy(maxSplats = it.toInt().coerceIn(1000, 2_000_000)) }
                        SettingsNumberField("Max resolution", s.maxResolution.toFloat()) { s = s.copy(maxResolution = it.toInt().coerceIn(128, 2048)) }
                        SettingsNumberField("SH degree (0-3)", s.shDegree.toFloat()) { s = s.copy(shDegree = it.toInt().coerceIn(0, 3)) }
                        SettingsToggleRow("MCMC densification", s.densityStrategy != "fixed") {
                            s = s.copy(densityStrategy = if (it) "mcmc" else "fixed")
                        }
                        SettingsToggleRow("In-loop GPU EG-Splat pruning", s.egsplatEvidenceGuided) {
                            s = s.copy(egsplatEvidenceGuided = it)
                        }
                        SettingsNumberField("SSIM weight", s.ssimWeight) { s = s.copy(ssimWeight = it.coerceIn(0f, 1f)) }
                        SettingsNumberField("MCMC clone offset", s.mcmcCloneOffset) { s = s.copy(mcmcCloneOffset = it.coerceIn(0.05f, 2f)) }
                        SettingsNumberField("MCMC grad sampling", s.mcmcGradientSampling) { s = s.copy(mcmcGradientSampling = it.coerceIn(0.1f, 5f)) }

                        Spacer(Modifier.height(8.dp))
                        Text("Legacy Masking (U2Net NPU / GrabCut)", style = MaterialTheme.typography.titleSmall)
                        SettingsToggleRow("Use U2Net masks (manual sessions)", s.useMasks) { s = s.copy(useMasks = it) }
                        SettingsToggleRow("Flip TTA", s.maskTta) { s = s.copy(maskTta = it) }
                        SettingsToggleRow("Two-pass crop", s.maskTwoPass) { s = s.copy(maskTwoPass = it) }
                        SettingsNumberField("Crop margin", s.maskCropMargin) { s = s.copy(maskCropMargin = it.coerceIn(1f, 3f)) }
                        SettingsNumberField("Mask threshold", s.maskThreshold) { s = s.copy(maskThreshold = it.coerceIn(0.2f, 0.9f)) }
                        SettingsNumberField("Guided radius", s.maskGuidedRadius.toFloat()) { s = s.copy(maskGuidedRadius = it.toInt().coerceIn(1, 20)) }
                        SettingsNumberField("Close px", s.maskClosePx.toFloat()) { s = s.copy(maskClosePx = it.toInt().coerceIn(0, 9)) }
                    }
                }
            },
            confirmButton = { TextButton(onClick = { onSave(s) }) { Text("Save") } },
            dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } },
        )
    }

    @Composable
    private fun SettingsNumberField(
        label: String,
        value: Float,
        resetKey: Any = Unit,
        onChange: (Float) -> Unit,
    ) {
        fun formatNum(v: Float): String = if (v == v.toInt().toFloat()) v.toInt().toString() else v.toString()
        var textValue by remember(resetKey) { mutableStateOf(formatNum(value)) }
        var hadFocus by remember { mutableStateOf(false) }
        OutlinedTextField(
            value = textValue,
            onValueChange = { input ->
                textValue = input
                input.trim().toFloatOrNull()?.takeIf { it.isFinite() }?.let(onChange)
            },
            label = { Text(label) },
            singleLine = true,
            modifier = Modifier
                .fillMaxWidth()
                .onFocusChanged { state ->
                    if (state.isFocused) {
                        hadFocus = true
                    } else if (hadFocus) {
                        hadFocus = false
                        textValue = formatNum(value)
                    }
                },
        )
    }

    @Composable
    private fun SettingsToggleRow(label: String, value: Boolean, onChange: (Boolean) -> Unit) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(label, modifier = Modifier.weight(1f))
            Switch(checked = value, onCheckedChange = onChange)
        }
    }

    @OptIn(ExperimentalLayoutApi::class)
    @Composable
    private fun MeshDialog(entry: SplatLibrary.Entry) {
        fun clearOutput() {
            meshResult = null
            meshError = null
        }
        val trimHint = when {
            meshTrimLevel <= 0.001f -> "Off — closes open bottom & holes (watertight solid)"
            meshTrimLevel <= 0.35f -> "Gentle — trims distant balloons, bridges thin walls"
            meshTrimLevel <= 0.60f -> "Balanced — trims unscanned back/bottom cleanly"
            meshTrimLevel <= 0.80f -> "Firm — tight trim around scanned boundaries"
            else -> "Strict — keeps highest-density surface only"
        }
        val smoothHint = when {
            meshSamplesPerNode <= 1.6f -> "Crisp"
            meshSamplesPerNode <= 4.0f -> "Balanced"
            meshSamplesPerNode <= 10.0f -> "Smooth"
            meshSamplesPerNode <= 20.0f -> "Heavy denoise"
            else -> "Ultra smooth / wide bridges"
        }
        val fidelityHint = when {
            meshPointWeight <= 0.05f -> "Unscreened (max hole closing & smoothing)"
            meshPointWeight <= 2.2f -> "Loose / bridges gaps"
            meshPointWeight <= 5.5f -> "Balanced"
            meshPointWeight <= 10.0f -> "Tight lock"
            else -> "Ultra-tight lock"
        }
        val depthHint = if (meshOctreeDepth >= 11) " (high RAM / slower)" else ""
        var showAdvancedPoisson by remember(entry.file.absolutePath) { mutableStateOf(false) }
        AlertDialog(
            onDismissRequest = { if (!meshing) meshTarget = null },
            title = { Text("Create STL Mesh") },
            text = {
                Column(
                    modifier = Modifier
                        .heightIn(max = 560.dp)
                        .verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    Text(
                        text = entry.displayName,
                        style = MaterialTheme.typography.bodyMedium,
                        color = ComposeColor(0xFFB7C2D0),
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )

                    Text("Detail Preset", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        PointCloudToMeshConverter.DetailPreset.entries.forEach { preset ->
                            FilterChip(
                                selected = meshOctreeDepth == preset.poissonMaxDepth,
                                onClick = {
                                    if (!meshing) {
                                        meshDetail = preset
                                        meshOctreeDepth = preset.poissonMaxDepth
                                        clearOutput()
                                    }
                                },
                                label = { Text("${preset.label} (d${preset.poissonMaxDepth})") },
                            )
                        }
                    }

                    Text("Surface Closing & Trimming", style = MaterialTheme.typography.labelLarge)
                    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        PointCloudToMeshConverter.TrimPreset.entries.forEach { preset ->
                            FilterChip(
                                selected = kotlin.math.abs(meshTrimLevel - preset.trimLevel) < 0.03f,
                                onClick = {
                                    if (!meshing) {
                                        meshTrimLevel = preset.trimLevel
                                        clearOutput()
                                    }
                                },
                                label = { Text(preset.label) },
                            )
                        }
                    }
                    Text(
                        text = trimHint,
                        style = MaterialTheme.typography.bodySmall,
                        color = ComposeColor(0xFF9AA5B4),
                    )

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween,
                    ) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(
                                checked = meshCleanFloaters,
                                onCheckedChange = { checked ->
                                    if (!meshing && meshCleanFloaters != checked) {
                                        meshCleanFloaters = checked
                                        clearOutput()
                                    }
                                },
                            )
                            Text("Remove floaters")
                        }
                        TextButton(
                            enabled = !meshing,
                            onClick = {
                                meshDetail = PointCloudToMeshConverter.DetailPreset.HIGH
                                meshOctreeDepth = PointCloudToMeshConverter.DetailPreset.HIGH.poissonMaxDepth
                                meshTrimLevel = 0.50f
                                meshSamplesPerNode = 1.5f
                                meshPointWeight = 4.0f
                                meshScale = 1.15f
                                meshHoleFillRatio = 0.001f
                                meshIslandAreaRatio = 0.005f
                                meshDegree = 2
                                meshBoundaryType = 0
                                meshNormalRadiusScale = 1.0f
                                meshNormalSmoothPasses = 1
                                meshCleanFloaters = true
                                clearOutput()
                            },
                        ) { Text("Reset") }
                    }

                    OutlinedButton(
                        onClick = { showAdvancedPoisson = !showAdvancedPoisson },
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        Text(if (showAdvancedPoisson) "▾ Hide Advanced Poisson Settings" else "▸ Advanced Poisson Settings")
                    }

                    if (showAdvancedPoisson) {
                        Text(
                            text = "Octree depth: $meshOctreeDepth (${1 shl meshOctreeDepth}³ grid)$depthHint",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshOctreeDepth.toFloat(),
                            onValueChange = { v ->
                                if (!meshing) {
                                    val d = kotlin.math.round(v).toInt().coerceIn(5, 12)
                                    if (d != meshOctreeDepth) {
                                        meshOctreeDepth = d
                                        PointCloudToMeshConverter.DetailPreset.entries
                                            .firstOrNull { it.poissonMaxDepth == d }
                                            ?.let { meshDetail = it }
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 5f..12f,
                            steps = 6,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Density trim: ${if (meshTrimLevel <= 0.001f) "Off" else String.format(Locale.US, "%.2f", meshTrimLevel)}",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshTrimLevel,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snapped = (kotlin.math.round(v * 50f) / 50f).coerceIn(0f, 1.0f)
                                    if (snapped != meshTrimLevel) {
                                        meshTrimLevel = snapped
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0f..1.0f,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Smoothness (samples/node): ${String.format(Locale.US, "%.1f", meshSamplesPerNode)} ($smoothHint)",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshSamplesPerNode,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snapped = (kotlin.math.round(v * 2f) / 2f).coerceIn(1f, 40f)
                                    if (snapped != meshSamplesPerNode) {
                                        meshSamplesPerNode = snapped
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 1f..40f,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Surface Fidelity (point weight): ${String.format(Locale.US, "%.1f", meshPointWeight)} · $fidelityHint",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshPointWeight,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snapped = (kotlin.math.round(v * 2f) / 2f).coerceIn(0f, 16f)
                                    if (snapped != meshPointWeight) {
                                        meshPointWeight = snapped
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0f..16f,
                            enabled = !meshing,
                        )
                        Text("Solver & Boundary Mode", style = MaterialTheme.typography.labelLarge)
                        FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            FilterChip(
                                selected = meshBoundaryType == 0,
                                onClick = { if (!meshing && meshBoundaryType != 0) { meshBoundaryType = 0; clearOutput() } },
                                label = { Text("Neumann") },
                            )
                            FilterChip(
                                selected = meshBoundaryType == 1,
                                onClick = { if (!meshing && meshBoundaryType != 1) { meshBoundaryType = 1; clearOutput() } },
                                label = { Text("Dirichlet (tight close)") },
                            )
                            FilterChip(
                                selected = meshDegree == 1,
                                onClick = { if (!meshing && meshDegree != 1) { meshDegree = 1; clearOutput() } },
                                label = { Text("Linear (d1 fast)") },
                            )
                            FilterChip(
                                selected = meshDegree == 2,
                                onClick = { if (!meshing && meshDegree != 2) { meshDegree = 2; clearOutput() } },
                                label = { Text("Quadratic (d2 smooth)") },
                            )
                        }
                        Text(
                            text = "Bounding Padding (scale): ${String.format(Locale.US, "%.2f", meshScale)}×",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshScale,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snapped = (kotlin.math.round(v * 20f) / 20f).coerceIn(1.05f, 2.0f)
                                    if (snapped != meshScale) {
                                        meshScale = snapped
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 1.05f..2.0f,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Hole Fill Ratio (trim merge): ${String.format(Locale.US, "%.1f", meshHoleFillRatio * 100f)}%",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshHoleFillRatio * 100f,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snappedPct = (kotlin.math.round(v * 10f) / 10f).coerceIn(0f, 5.0f)
                                    val r = snappedPct / 100f
                                    if (kotlin.math.abs(r - meshHoleFillRatio) > 1e-5f) {
                                        meshHoleFillRatio = r
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0f..5.0f,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Island Pruning: ${if (meshIslandAreaRatio <= 0.0001f) "Off" else "${String.format(Locale.US, "%.1f", meshIslandAreaRatio * 100f)}% area"}",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshIslandAreaRatio * 100f,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snappedPct = (kotlin.math.round(v * 2f) / 2f).coerceIn(0f, 10.0f)
                                    val r = snappedPct / 100f
                                    if (kotlin.math.abs(r - meshIslandAreaRatio) > 1e-5f) {
                                        meshIslandAreaRatio = r
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0f..10.0f,
                            enabled = !meshing,
                        )
                        Text("Normal Estimation (unoriented clouds)", style = MaterialTheme.typography.labelLarge)
                        Text(
                            text = "PCA Neighborhood Radius: ${String.format(Locale.US, "%.2f", meshNormalRadiusScale)}×",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshNormalRadiusScale,
                            onValueChange = { v ->
                                if (!meshing) {
                                    val snapped = (kotlin.math.round(v * 4f) / 4f).coerceIn(0.5f, 3.0f)
                                    if (snapped != meshNormalRadiusScale) {
                                        meshNormalRadiusScale = snapped
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0.5f..3.0f,
                            enabled = !meshing,
                        )
                        Text(
                            text = "Normal Smooth Passes: $meshNormalSmoothPasses",
                            style = MaterialTheme.typography.bodySmall,
                            color = ComposeColor(0xFFCFD8E3),
                        )
                        Slider(
                            value = meshNormalSmoothPasses.toFloat(),
                            onValueChange = { v ->
                                if (!meshing) {
                                    val p = kotlin.math.round(v).toInt().coerceIn(0, 5)
                                    if (p != meshNormalSmoothPasses) {
                                        meshNormalSmoothPasses = p
                                        clearOutput()
                                    }
                                }
                            },
                            valueRange = 0f..5f,
                            steps = 4,
                            enabled = !meshing,
                        )
                    }

                    if (meshing) {
                        LinearProgressIndicator(
                            progress = { meshProgress.coerceIn(0f, 1f) },
                            modifier = Modifier.fillMaxWidth(),
                        )
                        Text(meshStep, style = MaterialTheme.typography.bodySmall)
                    }
                    meshError?.let { err ->
                        Text(err, color = ComposeColor(0xFFFF8A80), style = MaterialTheme.typography.bodySmall)
                    }
                    meshResult?.let { res ->
                        val dim = String.format(
                            Locale.US,
                            "%.1f × %.1f × %.1f mm",
                            res.sizeMm[0],
                            res.sizeMm[1],
                            res.sizeMm[2],
                        )
                        val trimTag = if (res.trimLevel <= 0.001f) "watertight" else "trim ${String.format(Locale.US, "%.2f", res.trimLevel)}"
                        val depthTag = if (res.octreeDepth > 0) "d=${res.octreeDepth} (${String.format(Locale.US, "%.2f", res.voxelMm)} mm)" else "${String.format(Locale.US, "%.2f", res.voxelMm)} mm"
                        Text(
                            text = "${res.triangles} triangles · $depthTag · $trimTag\n$dim · ${res.sourceNote}",
                            color = ComposeColor(0xFFA5F0B5),
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            },
            confirmButton = {
                val done = meshResult
                if (done != null) {
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        OutlinedButton(onClick = { runMeshConversion(entry) }) {
                            Text("Re-run")
                        }
                        Button(onClick = {
                            saveAndShareFile(done.stlFile, StlExport.STL_MIME, "Share STL Mesh")
                            meshTarget = null
                        }) {
                            Text("Save & Share")
                        }
                    }
                } else {
                    Button(
                        enabled = !meshing,
                        onClick = { runMeshConversion(entry) },
                    ) {
                        Text(if (meshing) "Meshing…" else "Convert")
                    }
                }
            },
            dismissButton = {
                if (!meshing) {
                    TextButton(onClick = { meshTarget = null }) { Text("Close") }
                }
            },
        )
    }
}
