package com.rawmechatronics.easyscanner.splat

import android.graphics.Color
import android.graphics.Paint
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.util.Log
import android.view.MotionEvent
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Slider
import androidx.compose.material3.SliderDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color as ComposeColor
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.pocketsplat.app.Quat
import com.pocketsplat.app.RenderEngine
import com.pocketsplat.app.SplatSurfaceView
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.tan

/**
 * Native Vulkan 1.3 Gaussian-splat and point-cloud viewer powered by PocketSplat,
 * with an interactive 3D Oriented Bounding-Box Crop Editor for `.splat` and `.ply` files.
 */
class SplatViewerActivity : ComponentActivity() {

    private enum class BgPreset(val label: String, val r: Float, val g: Float, val b: Float, val uiColor: ComposeColor) {
        DARK("Dark", 0.04f, 0.05f, 0.07f, ComposeColor(0xFF0A0D12)),
        NEUTRAL("Neutral", 0.36f, 0.39f, 0.44f, ComposeColor(0xFF5C6370)),
        LIGHT("Light", 0.78f, 0.80f, 0.83f, ComposeColor(0xFFC7CCD4)),
    }

    private data class CropBoxState(
        val cx: Double,
        val cy: Double,
        val cz: Double,
        val hx: Double,
        val hy: Double,
        val hz: Double,
        val rxDeg: Double = 0.0,
        val ryDeg: Double = 0.0,
        val rzDeg: Double = 0.0,
        val invert: Boolean = false,
    ) {
        fun toCropperBox() = SplatPlyCropper.CropBox(
            cx = cx, cy = cy, cz = cz,
            hx = hx, hy = hy, hz = hz,
            rxDeg = rxDeg, ryDeg = ryDeg, rzDeg = rzDeg,
            invert = invert,
        )

        /** 3 column vectors of R = Rz(rzDeg) * Ry(ryDeg) * Rx(rxDeg), matching SplatPlyCropper.CropBox. */
        fun axes(): Array<DoubleArray> {
            val rx = Math.toRadians(rxDeg)
            val ry = Math.toRadians(ryDeg)
            val rz = Math.toRadians(rzDeg)
            val cxr = cos(rx); val sxr = sin(rx)
            val cyr = cos(ry); val syr = sin(ry)
            val czr = cos(rz); val szr = sin(rz)
            return arrayOf(
                doubleArrayOf(czr * cyr, szr * cyr, -syr),
                doubleArrayOf(czr * syr * sxr - szr * cxr, szr * syr * sxr + czr * cxr, cyr * sxr),
                doubleArrayOf(czr * syr * cxr + szr * sxr, szr * syr * cxr - czr * sxr, cyr * cxr),
            )
        }

        fun worldPoint(lx: Double, ly: Double, lz: Double, ax: Array<DoubleArray> = axes()): FloatArray = floatArrayOf(
            (cx + lx * ax[0][0] + ly * ax[1][0] + lz * ax[2][0]).toFloat(),
            (cy + lx * ax[0][1] + ly * ax[1][1] + lz * ax[2][1]).toFloat(),
            (cz + lx * ax[0][2] + ly * ax[1][2] + lz * ax[2][2]).toFloat(),
        )
    }

    private data class HandleDef(
        val axisIndex: Int, // 0=X, 1=Y, 2=Z
        val sign: Int,      // +1 or -1
        val label: String,
        val color: ComposeColor,
    )

    private val handles = listOf(
        HandleDef(0, +1, "+X", ComposeColor(0xFFF87171)),
        HandleDef(0, -1, "-X", ComposeColor(0xFFDC2626)),
        HandleDef(1, +1, "+Y", ComposeColor(0xFF4ADE80)),
        HandleDef(1, -1, "-Y", ComposeColor(0xFF16A34A)),
        HandleDef(2, +1, "+Z", ComposeColor(0xFF60A5FA)),
        HandleDef(2, -1, "-Z", ComposeColor(0xFF2563EB)),
    )

    private val mainHandler = Handler(Looper.getMainLooper())
    private var engine: RenderEngine? = null
    private var activeSurfaceView: SplatSurfaceView? = null
    @Volatile private var engineDestroyed = false

    @Volatile private var currentSourceFile: File? = null
    @Volatile private var currentTransform: SplatPlyCropper.PreviewTransform = SplatPlyCropper.PreviewTransform.POCKET_SPLAT_RUB
    private val cropInFlight = AtomicBoolean(false)

    // Header & status state
    private var headerTitle by mutableStateOf("")
    private var pointSubtitle by mutableStateOf<String?>(null)
    private var loadingScene by mutableStateOf(true)
    private var loadError by mutableStateOf<String?>(null)
    private var canCrop by mutableStateOf(false)

    // Loaded scene metadata
    private var isPointCloud by mutableStateOf(false)
    private var loadedSplatCount by mutableIntStateOf(0)
    private var loadedFileSplatCount by mutableIntStateOf(0)
    private var loadedShDegree by mutableIntStateOf(0)
    private var hasCoverage by mutableStateOf(false)
    private var sceneDiag by mutableFloatStateOf(1f)
    private var sceneAabbMin = floatArrayOf(-0.5f, -0.5f, -0.5f)
    private var sceneAabbMax = floatArrayOf(0.5f, 0.5f, 0.5f)

    // Settings & HUD state (100%-visibility zero-drop defaults: 16-bit log-depth sort + lossless adaptive res)
    private var settingsOpen by mutableStateOf(false)
    private var sort32Bit by mutableStateOf(false)
    private var adaptiveResolution by mutableStateOf(true)
    private var pointSizeScale by mutableFloatStateOf(1.0f)
    private var levelOrbit by mutableStateOf(false)
    private var bgPreset by mutableStateOf(BgPreset.DARK)
    private var coverageStrength by mutableFloatStateOf(0f)
    private var showStats by mutableStateOf(true)
    private var statsText by mutableStateOf<String?>(null)
    private var lastStatsFrameCount = -1L

    // Interactive 3D crop overlay state
    private var cropMode by mutableStateOf(false)
    private var showRotateControls by mutableStateOf(false)
    private var croppingNow by mutableStateOf(false)
    private var cropBox by mutableStateOf<CropBoxState?>(null)
    private var cameraState by mutableStateOf<RenderEngine.CameraState?>(null)
    private var draggingHandleIdx by mutableIntStateOf(-1)
    private var lastDragX = 0f
    private var lastDragY = 0f

    private val statsTicker = object : Runnable {
        override fun run() {
            if (engineDestroyed || isFinishing || isDestroyed || !showStats) return
            val eng = engine
            if (eng != null && !loadingScene && loadError == null && loadedSplatCount > 0) {
                val s = eng.getStatsSnapshot()
                if (s != null && s.size >= 10) {
                    val frames = s[7].toLong()
                    if (s.size >= 13) {
                        activeSurfaceView?.setRenderScale(s[12])
                    }
                    if (frames != lastStatsFrameCount) {
                        lastStatsFrameCount = frames
                        val gpuMs = s[0]
                        val vis = s[5].toInt()
                        val modeTag = if (isPointCloud) {
                            "Depth"
                        } else if (loadedShDegree > 0) {
                            "SH$loadedShDegree"
                        } else {
                            "SH0"
                        }
                        val scaleTag = if (s.size >= 13 && s[12] < 0.84f) {
                            " · ${(s[12] * 100f).roundToInt()}%"
                        } else {
                            ""
                        }
                        val cutTag = if (loadedFileSplatCount > loadedSplatCount) {
                            " · ${formatCount(loadedSplatCount)}/${formatCount(loadedFileSplatCount)}"
                        } else {
                            ""
                        }
                        statsText = String.format(
                            Locale.US,
                            "%.1f ms · %s vis · %s%s%s",
                            gpuMs,
                            formatCount(vis),
                            modeTag,
                            scaleTag,
                            cutTag,
                        )
                    }
                }
            }
            mainHandler.postDelayed(this, STATS_POLL_MS)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
        )

        val rawPath = intent.getStringExtra(EXTRA_PATH)
        val fileName = intent.getStringExtra(EXTRA_FILE)
        val file = when {
            !rawPath.isNullOrBlank() -> File(rawPath).takeIf { SplatLibrary.isInsideAppStorage(this, it) }
            !fileName.isNullOrBlank() -> File(SplatLibrary.directory(this), fileName)
                .takeIf { SplatLibrary.isInsideAppStorage(this, it) }
            else -> null
        }
        if (file == null || !file.isFile || !SplatLibrary.isSupported(file.name)) {
            Toast.makeText(this, "That splat is no longer here.", Toast.LENGTH_SHORT).show()
            finish()
            return
        }

        val initialTitle = intent.getStringExtra(EXTRA_TITLE) ?: SplatLibrary.titleOf(file)
        val startCrop = intent.getBooleanExtra(EXTRA_START_CROP, false)
        headerTitle = initialTitle
        currentSourceFile = file
        canCrop = isCroppable(file)
        loadingScene = true

        val eng = RenderEngine()
        engine = eng
        eng.onCameraChanged = { snap ->
            cameraState = snap
        }
        eng.onRenderScaleChanged = { scale ->
            activeSurfaceView?.setRenderScale(scale)
        }
        eng.setCameraCallbackEnabled(false)
        eng.create(cacheDir.absolutePath) { ok ->
            if (isFinishing || isDestroyed) return@create
            if (!ok) {
                loadError = "Vulkan 1.3 renderer could not initialize on this device."
                loadingScene = false
            }
        }
        eng.setBackgroundColor(bgPreset.r, bgPreset.g, bgPreset.b)
        eng.setQualityParams(if (sort32Bit) 32 else 16, 0.0f)
        eng.setAdaptiveQuality(adaptiveResolution)
        eng.setStatsEnabled(showStats)

        setContent {
            MaterialTheme(colorScheme = darkColorScheme()) {
                SplatViewerScreen()
            }
        }

        // Reclaim legacy Kotlin PLY->.splat preview caches in the background.
        Thread({
            runCatching { File(cacheDir, "aholo-ply").deleteRecursively() }
            runCatching { File(cacheDir, "pocketsplat-ply").deleteRecursively() }
        }, "splat-cache-cleanup").start()

        openFileInEngine(file, openCrop = startCrop)
    }

    override fun onResume() {
        super.onResume()
        engine?.resume()
        mainHandler.removeCallbacks(statsTicker)
        if (showStats) {
            mainHandler.postDelayed(statsTicker, STATS_POLL_MS)
        }
    }

    override fun onPause() {
        mainHandler.removeCallbacks(statsTicker)
        engine?.pause()
        super.onPause()
    }

    override fun onDestroy() {
        engineDestroyed = true
        mainHandler.removeCallbacks(statsTicker)
        activeSurfaceView?.touchInterceptor = null
        activeSurfaceView = null
        engine?.onCameraChanged = null
        engine?.onRenderScaleChanged = null
        engine?.destroy()
        engine = null
        super.onDestroy()
    }

    private fun isCroppable(file: File): Boolean =
        file.extension.lowercase() in setOf("ply", "splat")

    private fun setCropModeEnabled(enabled: Boolean) {
        if (enabled) {
            if (cropBox == null) cropBox = defaultCropBox()
            cropMode = true
            settingsOpen = false
            engine?.setCameraCallbackEnabled(true)
        } else {
            cropMode = false
            draggingHandleIdx = -1
            cameraState = null
            engine?.setCameraCallbackEnabled(false)
        }
    }

    private fun setShowStatsEnabled(enabled: Boolean) {
        showStats = enabled
        engine?.setStatsEnabled(enabled)
        mainHandler.removeCallbacks(statsTicker)
        if (enabled) {
            lastStatsFrameCount = -1L
            mainHandler.post(statsTicker)
        }
    }

    private fun openFileInEngine(file: File, openCrop: Boolean) {
        val eng = engine ?: return
        currentSourceFile = file
        canCrop = isCroppable(file)
        loadingScene = true
        loadError = null
        lastStatsFrameCount = -1L
        // RenderEngine ignores zUp automatically when C++ loads a plain point cloud (already Y-up RUB).
        val zUpHint = file.extension.lowercase() == "ply"
        eng.openScene(file.absolutePath, zUp = zUpHint) { info ->
            if (isFinishing || isDestroyed || engineDestroyed) return@openScene
            loadingScene = false
            if (info == null || info.size < 19) {
                loadError = eng.lastOpenError?.takeIf { it.isNotBlank() }
                    ?: "Could not load ${file.name}"
                return@openScene
            }
            val pcInfo = eng.getPointCloudInfo()
            val plainCloud = pcInfo?.isPointCloud == true
            isPointCloud = plainCloud
            loadedSplatCount = info[0].toInt()
            loadedShDegree = info[1].toInt()
            sceneDiag = info[5].coerceAtLeast(1e-3f)
            hasCoverage = info[16] > 0.5f
            loadedFileSplatCount = info[18].toInt()
            if (info.size >= 25) {
                sceneAabbMin = floatArrayOf(info[19], info[20], info[21])
                sceneAabbMax = floatArrayOf(info[22], info[23], info[24])
            } else {
                val half = sceneDiag * 0.35f
                sceneAabbMin = floatArrayOf(info[2] - half, info[3] - half, info[4] - half)
                sceneAabbMax = floatArrayOf(info[2] + half, info[3] + half, info[4] + half)
            }

            currentTransform = if (pcInfo != null && pcInfo.isPointCloud) {
                SplatPlyCropper.PreviewTransform(
                    offX = pcInfo.srcCx.toDouble(),
                    offY = pcInfo.srcCy.toDouble(),
                    offZ = pcInfo.srcCz.toDouble(),
                    swapFlipYz = pcInfo.swapFlipYz,
                    flipRub = true,
                )
            } else {
                val ext = file.extension.lowercase()
                if (ext == "ply" || ext == "splat") {
                    SplatPlyCropper.PreviewTransform.POCKET_SPLAT_RUB
                } else {
                    SplatPlyCropper.PreviewTransform.IDENTITY
                }
            }

            pointSubtitle = if (plainCloud) {
                String.format(Locale.US, "%,d pts", loadedSplatCount)
            } else {
                String.format(Locale.US, "%,d splats · SH%d", loadedSplatCount, loadedShDegree)
            }
            if (plainCloud) {
                eng.setPointSizeScale(pointSizeScale)
            }

            if (loadedFileSplatCount > loadedSplatCount && loadedSplatCount > 0) {
                Toast.makeText(
                    this,
                    String.format(
                        Locale.US,
                        "GPU memory budget kept top %,d of %,d splats",
                        loadedSplatCount,
                        loadedFileSplatCount,
                    ),
                    Toast.LENGTH_LONG,
                ).show()
            }
            cropBox = defaultCropBox()
            if (openCrop && canCrop) {
                setCropModeEnabled(true)
            } else {
                setCropModeEnabled(false)
            }
        }
    }

    private fun defaultCropBox(): CropBoxState {
        val cx = 0.5 * (sceneAabbMin[0] + sceneAabbMax[0])
        val cy = 0.5 * (sceneAabbMin[1] + sceneAabbMax[1])
        val cz = 0.5 * (sceneAabbMin[2] + sceneAabbMax[2])
        val minHalf = max(1e-3, sceneDiag.toDouble() * 0.05)
        val hx = max(0.5 * (sceneAabbMax[0] - sceneAabbMin[0]) * 1.06, minHalf)
        val hy = max(0.5 * (sceneAabbMax[1] - sceneAabbMin[1]) * 1.06, minHalf)
        val hz = max(0.5 * (sceneAabbMax[2] - sceneAabbMin[2]) * 1.06, minHalf)
        return CropBoxState(cx, cy, cz, hx, hy, hz)
    }

    private fun applySortPrecision(use32Bit: Boolean) {
        sort32Bit = use32Bit
        // Always keep minContribution = 0.0f (100%-visibility mode — zero splat dropping).
        engine?.setQualityParams(if (use32Bit) 32 else 16, 0.0f)
    }

    private fun applyAdaptiveResolution(on: Boolean) {
        adaptiveResolution = on
        engine?.setAdaptiveQuality(on)
        if (!on) {
            activeSurfaceView?.setRenderScale(0.85f)
        }
    }

    private fun applyBgPreset(preset: BgPreset) {
        bgPreset = preset
        engine?.setBackgroundColor(preset.r, preset.g, preset.b)
    }

    private fun applyCurrentCrop() {
        val src = currentSourceFile ?: return
        val boxState = cropBox ?: return
        if (!cropInFlight.compareAndSet(false, true)) return
        croppingNow = true
        val xform = currentTransform
        val cropperBox = boxState.toCropperBox()
        Thread({
            val outcome = runCatching {
                val target = SplatPlyCropper.nextCroppedFile(
                    source = src,
                    outDir = SplatLibrary.directory(this),
                    stemHint = headerTitle.substringBeforeLast('.'),
                )
                val res = SplatPlyCropper.crop(src, target, cropperBox, xform)
                res to target
            }
            runOnUiThread {
                try {
                    croppingNow = false
                    if (isFinishing || isDestroyed || engineDestroyed) return@runOnUiThread
                    outcome.onSuccess { (res, target) ->
                        headerTitle = SplatLibrary.titleOf(target)
                        setCropModeEnabled(false)
                        setResult(RESULT_OK)
                        val faceNote = if (res.originalFaces > 0) " · ${res.keptFaces} faces" else ""
                        val msg = String.format(
                            Locale.US,
                            "Saved %s: %,d / %,d pts kept%s",
                            target.name, res.keptCount, res.originalCount, faceNote,
                        )
                        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                        openFileInEngine(target, openCrop = false)
                    }.onFailure { err ->
                        Log.w(TAG, "crop failed", err)
                        val msg = err.message ?: err.javaClass.simpleName
                        Toast.makeText(this, "Crop failed: $msg", Toast.LENGTH_LONG).show()
                    }
                } finally {
                    cropInFlight.set(false)
                }
            }
        }, "splat-crop").start()
    }

    // ── Projection & 3D Crop Handle Touch Arbitration ────────────────────────

    private data class ProjectedPoint(val sx: Float, val sy: Float, val depth: Float)

    private fun worldToCamera(cam: RenderEngine.CameraState, p: FloatArray): FloatArray {
        val invQ = Quat.conjugate(cam.orientation)
        return Quat.rotate(
            invQ,
            p[0] - cam.eye[0],
            p[1] - cam.eye[1],
            p[2] - cam.eye[2],
        )
    }

    private fun projectWorld(
        cam: RenderEngine.CameraState,
        p: FloatArray,
        viewW: Float,
        viewH: Float,
    ): ProjectedPoint? {
        if (viewW <= 0f || viewH <= 0f) return null
        val pCam = worldToCamera(cam, p)
        val depth = -pCam[2]
        if (depth <= NEAR_OVERLAY_CLIP) return null
        val focal = 0.5f * max(viewW, viewH) / tan(0.5f * cam.fovRad)
        val sx = 0.5f * viewW + focal * (pCam[0] / depth)
        val sy = 0.5f * viewH - focal * (pCam[1] / depth)
        return ProjectedPoint(sx, sy, depth)
    }

    private fun projectClippedEdge(
        cam: RenderEngine.CameraState,
        aWorld: FloatArray,
        bWorld: FloatArray,
        viewW: Float,
        viewH: Float,
    ): Pair<Offset, Offset>? {
        if (viewW <= 0f || viewH <= 0f) return null
        var a = worldToCamera(cam, aWorld)
        var b = worldToCamera(cam, bWorld)
        val da = -a[2]
        val db = -b[2]
        if (da <= NEAR_OVERLAY_CLIP && db <= NEAR_OVERLAY_CLIP) return null
        if (da <= NEAR_OVERLAY_CLIP) {
            val t = (NEAR_OVERLAY_CLIP - da) / (db - da)
            a = floatArrayOf(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), -NEAR_OVERLAY_CLIP)
        } else if (db <= NEAR_OVERLAY_CLIP) {
            val t = (NEAR_OVERLAY_CLIP - db) / (da - db)
            b = floatArrayOf(b[0] + t * (a[0] - b[0]), b[1] + t * (a[1] - b[1]), -NEAR_OVERLAY_CLIP)
        }
        val focal = 0.5f * max(viewW, viewH) / tan(0.5f * cam.fovRad)
        val ax = 0.5f * viewW + focal * (a[0] / (-a[2]))
        val ay = 0.5f * viewH - focal * (a[1] / (-a[2]))
        val bx = 0.5f * viewW + focal * (b[0] / (-b[2]))
        val by = 0.5f * viewH - focal * (b[1] / (-b[2]))
        return Offset(ax, ay) to Offset(bx, by)
    }

    private fun handleWorldPosition(box: CropBoxState, h: HandleDef, ax: Array<DoubleArray>): FloatArray {
        val half = when (h.axisIndex) {
            0 -> box.hx
            1 -> box.hy
            else -> box.hz
        }
        val d = h.sign * half
        return floatArrayOf(
            (box.cx + d * ax[h.axisIndex][0]).toFloat(),
            (box.cy + d * ax[h.axisIndex][1]).toFloat(),
            (box.cz + d * ax[h.axisIndex][2]).toFloat(),
        )
    }

    private fun handleCropTouch(event: MotionEvent, view: SplatSurfaceView): Boolean {
        if (!cropMode || croppingNow) {
            draggingHandleIdx = -1
            return false
        }
        val box = cropBox ?: return false
        val cam = cameraState ?: engine?.currentCameraState ?: return false
        val viewW = view.width.toFloat()
        val viewH = view.height.toFloat()
        if (viewW <= 0f || viewH <= 0f) return false

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                val density = resources.displayMetrics.density
                val hitRadius = 42f * density
                val ax = box.axes()
                var bestIdx = -1
                var bestDist = hitRadius
                var bestDepth = Float.MAX_VALUE
                for (i in handles.indices) {
                    val wp = handleWorldPosition(box, handles[i], ax)
                    val proj = projectWorld(cam, wp, viewW, viewH) ?: continue
                    val dist = hypot(event.x - proj.sx, event.y - proj.sy)
                    if (dist <= hitRadius) {
                        val closeTie = kotlin.math.abs(dist - bestDist) < 12f * density
                        if (bestIdx < 0 || (!closeTie && dist < bestDist) || (closeTie && proj.depth < bestDepth)) {
                            bestIdx = i
                            bestDist = dist
                            bestDepth = proj.depth
                        }
                    }
                }
                if (bestIdx >= 0) {
                    draggingHandleIdx = bestIdx
                    lastDragX = event.x
                    lastDragY = event.y
                    return true
                }
                return false
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                // Multi-touch always hands back to pinch/pan/twist.
                if (draggingHandleIdx >= 0) {
                    draggingHandleIdx = -1
                }
                return false
            }

            MotionEvent.ACTION_MOVE -> {
                val idx = draggingHandleIdx
                if (idx < 0) return false
                if (event.pointerCount > 1) {
                    draggingHandleIdx = -1
                    return false
                }
                val dx = event.x - lastDragX
                val dy = event.y - lastDragY
                lastDragX = event.x
                lastDragY = event.y

                val h = handles[idx]
                val ax = box.axes()
                val axis = ax[h.axisIndex]
                val curHalf = when (h.axisIndex) {
                    0 -> box.hx
                    1 -> box.hy
                    else -> box.hz
                }
                val fPos = handleWorldPosition(box, h, ax)
                val probeDelta = max(curHalf * 0.5, max(sceneDiag * 0.02, 1e-3))
                val fPos2 = floatArrayOf(
                    (fPos[0] + probeDelta * axis[0]).toFloat(),
                    (fPos[1] + probeDelta * axis[1]).toFloat(),
                    (fPos[2] + probeDelta * axis[2]).toFloat(),
                )
                val p0 = projectWorld(cam, fPos, viewW, viewH)
                val p1 = projectWorld(cam, fPos2, viewW, viewH)
                if (p0 != null && p1 != null) {
                    val sdx = p1.sx - p0.sx
                    val sdy = p1.sy - p0.sy
                    val len2 = sdx * sdx + sdy * sdy
                    if (len2 > 9f) {
                        val worldStep = ((dx * sdx + dy * sdy) / len2) * probeDelta
                        val minExtent = max(1e-3, sceneDiag.toDouble() * 0.01)
                        val a = -curHalf
                        val b = +curHalf
                        val newHalf: Double
                        val centerShift: Double
                        if (h.sign > 0) {
                            val bNew = max(b + worldStep, a + minExtent)
                            newHalf = 0.5 * (bNew - a)
                            centerShift = 0.5 * (bNew + a)
                        } else {
                            val aNew = min(a + worldStep, b - minExtent)
                            newHalf = 0.5 * (b - aNew)
                            centerShift = 0.5 * (b + aNew)
                        }
                        val ncx = box.cx + centerShift * axis[0]
                        val ncy = box.cy + centerShift * axis[1]
                        val ncz = box.cz + centerShift * axis[2]
                        cropBox = when (h.axisIndex) {
                            0 -> box.copy(cx = ncx, cy = ncy, cz = ncz, hx = newHalf)
                            1 -> box.copy(cx = ncx, cy = ncy, cz = ncz, hy = newHalf)
                            else -> box.copy(cx = ncx, cy = ncy, cz = ncz, hz = newHalf)
                        }
                    }
                }
                return true
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                if (draggingHandleIdx >= 0) {
                    draggingHandleIdx = -1
                    return true
                }
                return false
            }

            else -> return draggingHandleIdx >= 0
        }
    }

    // ── Compose UI ───────────────────────────────────────────────────────────

    @Composable
    private fun SplatViewerScreen() {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(ComposeColor(0xFF070A0F))
                .statusBarsPadding()
                .navigationBarsPadding(),
        ) {
            // Top bar
            Row(
                verticalAlignment = Alignment.CenterVertically,
                modifier = Modifier
                    .fillMaxWidth()
                    .background(ComposeColor(0xFF0A0D14))
                    .padding(horizontal = 10.dp, vertical = 4.dp),
            ) {
                Column(
                    modifier = Modifier
                        .weight(1f)
                        .padding(vertical = 4.dp),
                ) {
                    Text(
                        text = headerTitle,
                        style = MaterialTheme.typography.titleSmall,
                        color = ComposeColor.White,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                    )
                    val sub = pointSubtitle
                    if (sub != null) {
                        Text(
                            text = sub,
                            style = MaterialTheme.typography.labelSmall,
                            color = if (isPointCloud) ComposeColor(0xFF5EEAD4) else ComposeColor(0xFF94A3B8),
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                        )
                    }
                }
                TextButton(
                    onClick = { finish() },
                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                ) {
                    Text("Close", color = ComposeColor(0xFFC4B5FD))
                }
            }

            // Main Vulkan 3D viewport + overlays
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1f)
                    .background(bgPreset.uiColor),
            ) {
                val eng = engine
                if (eng != null) {
                    AndroidView(
                        factory = { ctx ->
                            SplatSurfaceView(ctx, eng).also { view ->
                                activeSurfaceView = view
                                view.touchInterceptor = { ev -> handleCropTouch(ev, view) }
                            }
                        },
                        modifier = Modifier.fillMaxSize(),
                    )
                }

                // 3D Crop Box wireframe & draggable face handles — cameraState is read ONLY inside
                // CropBoxOverlayHost when cropMode is active so dragging triggers ZERO recompositions
                // of SplatViewerScreen when Crop Mode is OFF.
                if (cropMode && !loadingScene && loadError == null) {
                    CropBoxOverlayHost()
                }

                // Top-left live Vulkan stats chip (isolated Composable so 500 ms stats updates never
                // recompose the rest of SplatViewerScreen or AndroidView).
                if (showStats && !loadingScene && loadError == null) {
                    StatsChipOverlay(
                        modifier = Modifier
                            .align(Alignment.TopStart)
                            .padding(start = 12.dp, top = 10.dp),
                    )
                }

                // Top-right floating action pills: Crop · Settings · Reset
                if (!loadingScene && loadError == null) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(end = 12.dp, top = 10.dp),
                    ) {
                        if (canCrop) {
                            HudPillButton(
                                label = if (cropMode) "Cropping" else "Crop",
                                active = cropMode,
                                onClick = { setCropModeEnabled(!cropMode) },
                            )
                        }
                        HudPillButton(
                            label = "Settings",
                            active = settingsOpen,
                            onClick = { settingsOpen = !settingsOpen },
                        )
                        HudPillButton(
                            label = "Reset",
                            active = false,
                            onClick = { engine?.resetHome() },
                        )
                    }
                }

                // Floating Settings popover
                if (settingsOpen && !loadingScene && loadError == null) {
                    SettingsCard(
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(top = 52.dp, end = 12.dp),
                    )
                }

                // Bottom Crop dock (when Crop mode is active) OR gesture hint footer
                if (cropMode && !loadingScene && loadError == null) {
                    val activeBox = cropBox
                    if (activeBox != null) {
                        CropBottomDock(
                            box = activeBox,
                            modifier = Modifier
                                .align(Alignment.BottomCenter)
                                .fillMaxWidth()
                                .padding(horizontal = 12.dp, vertical = 10.dp),
                        )
                    }
                } else if (!loadingScene && loadError == null) {
                    Text(
                        text = "drag to orbit 360° · pinch to zoom & pan · two-finger twist · double-tap to focus",
                        color = ComposeColor(0xB394A3B8),
                        fontSize = 11.sp,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier
                            .align(Alignment.BottomCenter)
                            .padding(horizontal = 12.dp, vertical = 8.dp),
                    )
                }

                // Loading spinner overlay
                if (loadingScene) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .fillMaxSize()
                            .background(ComposeColor(0xCC070A0F)),
                    ) {
                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            verticalArrangement = Arrangement.Center,
                        ) {
                            CircularProgressIndicator(color = ComposeColor(0xFF5EEAD4))
                            Spacer(Modifier.height(12.dp))
                            Text(
                                text = "Loading Vulkan 3D scene…",
                                style = MaterialTheme.typography.bodyMedium,
                                color = ComposeColor(0xFF94A3B8),
                            )
                        }
                    }
                }

                // Error overlay
                val err = loadError
                if (err != null) {
                    Box(
                        contentAlignment = Alignment.Center,
                        modifier = Modifier
                            .fillMaxSize()
                            .background(ComposeColor(0xE6070A0F))
                            .padding(24.dp),
                    ) {
                        Column(horizontalAlignment = Alignment.CenterHorizontally) {
                            Text(
                                text = "Could not open scene",
                                style = MaterialTheme.typography.titleMedium,
                                color = ComposeColor(0xFFFCA5A5),
                            )
                            Spacer(Modifier.height(8.dp))
                            Text(
                                text = err,
                                style = MaterialTheme.typography.bodySmall,
                                color = ComposeColor(0xFFCBD5E1),
                            )
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun HudPillButton(
        label: String,
        active: Boolean,
        onClick: () -> Unit,
    ) {
        val bg = if (active) ComposeColor(0xCC0D9488) else ComposeColor(0xBA111827)
        val borderCol = if (active) ComposeColor(0xFF5EEAD4) else ComposeColor(0x5594A3B8)
        Box(
            contentAlignment = Alignment.Center,
            modifier = Modifier
                .clip(RoundedCornerShape(999.dp))
                .background(bg)
                .border(1.dp, borderCol, RoundedCornerShape(999.dp))
                .clickable(onClick = onClick)
                .padding(horizontal = 13.dp, vertical = 7.dp),
        ) {
            Text(
                text = label,
                color = ComposeColor.White,
                fontSize = 12.sp,
                fontWeight = if (active) FontWeight.SemiBold else FontWeight.Medium,
            )
        }
    }

    @Composable
    private fun SettingsCard(modifier: Modifier = Modifier) {
        Surface(
            color = ComposeColor(0xEB0F172A),
            shape = RoundedCornerShape(14.dp),
            modifier = modifier
                .widthIn(min = 240.dp, max = 300.dp)
                .border(1.dp, ComposeColor(0x4494A3B8), RoundedCornerShape(14.dp)),
        ) {
            Column(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.padding(14.dp),
            ) {
                Text(
                    text = "PocketSplat Vulkan Settings",
                    color = ComposeColor.White,
                    fontSize = 13.sp,
                    fontWeight = FontWeight.SemiBold,
                )

                if (isPointCloud) {
                    // Point-cloud point size multiplier (0.5x - 3.0x)
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = String.format(Locale.US, "Point size: %.1f×", pointSizeScale),
                            color = ComposeColor(0xFF94A3B8),
                            fontSize = 11.sp,
                        )
                        Slider(
                            value = pointSizeScale,
                            onValueChange = { v ->
                                pointSizeScale = v
                                engine?.setPointSizeScale(v)
                            },
                            valueRange = 0.5f..3.0f,
                            colors = SliderDefaults.colors(
                                thumbColor = ComposeColor(0xFF2DD4BF),
                                activeTrackColor = ComposeColor(0xFF2DD4BF),
                            ),
                        )
                    }
                } else {
                    // 3DGS Depth Sort precision (100% visibility in both modes — zero splat dropping)
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text("Depth Sort", color = ComposeColor(0xFF94A3B8), fontSize = 11.sp)
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            ChoiceChip(
                                label = "16-bit Fast",
                                selected = !sort32Bit,
                                onClick = { applySortPrecision(false) },
                                modifier = Modifier.weight(1f),
                            )
                            ChoiceChip(
                                label = "32-bit Exact",
                                selected = sort32Bit,
                                onClick = { applySortPrecision(true) },
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }

                // Lossless adaptive resolution (never drops points/splats)
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Adaptive Resolution", color = ComposeColor(0xFF94A3B8), fontSize = 12.sp)
                    ChoiceChip(
                        label = if (adaptiveResolution) "Lossless" else "Fixed",
                        selected = adaptiveResolution,
                        onClick = { applyAdaptiveResolution(!adaptiveResolution) },
                    )
                }

                // Orbit mode
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Orbit", color = ComposeColor(0xFF94A3B8), fontSize = 11.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        ChoiceChip(
                            label = "Free 360°",
                            selected = !levelOrbit,
                            onClick = {
                                levelOrbit = false
                                engine?.setLevelOrbit(false)
                            },
                            modifier = Modifier.weight(1f),
                        )
                        ChoiceChip(
                            label = "Level",
                            selected = levelOrbit,
                            onClick = {
                                levelOrbit = true
                                engine?.setLevelOrbit(true)
                            },
                            modifier = Modifier.weight(1f),
                        )
                    }
                }

                // Background color
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Text("Background", color = ComposeColor(0xFF94A3B8), fontSize = 11.sp)
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        for (preset in BgPreset.entries) {
                            ChoiceChip(
                                label = preset.label,
                                selected = bgPreset == preset,
                                onClick = { applyBgPreset(preset) },
                                modifier = Modifier.weight(1f),
                            )
                        }
                    }
                }

                // Optional backside fade if coverage sidecar is present
                if (hasCoverage) {
                    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                        Text(
                            text = String.format(Locale.US, "Backside fade: %d%%", (coverageStrength * 100f).toInt()),
                            color = ComposeColor(0xFF94A3B8),
                            fontSize = 11.sp,
                        )
                        Slider(
                            value = coverageStrength,
                            onValueChange = { v ->
                                coverageStrength = v
                                engine?.setCoverageStrength(v)
                            },
                            colors = SliderDefaults.colors(
                                thumbColor = ComposeColor(0xFF2DD4BF),
                                activeTrackColor = ComposeColor(0xFF2DD4BF),
                            ),
                        )
                    }
                }

                // Stats HUD
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween,
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    Text("Performance HUD", color = ComposeColor(0xFF94A3B8), fontSize = 12.sp)
                    ChoiceChip(
                        label = if (showStats) "Shown" else "Hidden",
                        selected = showStats,
                        onClick = { setShowStatsEnabled(!showStats) },
                    )
                }
            }
        }
    }

    @Composable
    private fun ChoiceChip(
        label: String,
        selected: Boolean,
        onClick: () -> Unit,
        modifier: Modifier = Modifier,
    ) {
        Box(
            contentAlignment = Alignment.Center,
            modifier = modifier
                .clip(RoundedCornerShape(8.dp))
                .background(if (selected) ComposeColor(0xFF0F766E) else ComposeColor(0xFF1E293B))
                .border(
                    1.dp,
                    if (selected) ComposeColor(0xFF5EEAD4) else ComposeColor(0x3394A3B8),
                    RoundedCornerShape(8.dp),
                )
                .clickable(onClick = onClick)
                .padding(horizontal = 8.dp, vertical = 6.dp),
        ) {
            Text(
                text = label,
                color = if (selected) ComposeColor.White else ComposeColor(0xFFCBD5E1),
                fontSize = 11.sp,
                maxLines = 1,
            )
        }
    }

    /** Scopes `statsText` reads to the HUD pill alone. */
    @Composable
    private fun StatsChipOverlay(modifier: Modifier = Modifier) {
        val stats = statsText ?: return
        Surface(
            color = ComposeColor(0xA60B0F17),
            shape = RoundedCornerShape(999.dp),
            modifier = modifier,
        ) {
            Text(
                text = "PocketSplat · $stats",
                color = ComposeColor(0xFFCBD5E1),
                fontSize = 11.sp,
                modifier = Modifier.padding(horizontal = 10.dp, vertical = 5.dp),
            )
        }
    }

    /** Scopes `cameraState` reads strictly to the Crop Canvas so orbit/pan never recomposes the screen. */
    @Composable
    private fun CropBoxOverlayHost() {
        val activeCam = cameraState ?: return
        val activeBox = cropBox ?: return
        CropBoxOverlayCanvas(
            cam = activeCam,
            box = activeBox,
            draggingIdx = draggingHandleIdx,
        )
    }

    @Composable
    private fun CropBoxOverlayCanvas(
        cam: RenderEngine.CameraState,
        box: CropBoxState,
        draggingIdx: Int,
    ) {
        val labelPaint = remember {
            Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.WHITE
                textAlign = Paint.Align.CENTER
                isFakeBoldText = true
            }
        }
        Canvas(modifier = Modifier.fillMaxSize()) {
            val w = size.width
            val h = size.height
            if (w <= 0f || h <= 0f) return@Canvas
            val ax = box.axes()
            val corners = Array(8) { c ->
                val sx = if ((c and 1) != 0) box.hx else -box.hx
                val sy = if ((c and 2) != 0) box.hy else -box.hy
                val sz = if ((c and 4) != 0) box.hz else -box.hz
                box.worldPoint(sx, sy, sz, ax)
            }
            val wireColor = if (box.invert) ComposeColor(0xFFFB7185) else ComposeColor(0xFF2DD4BF)

            // Highlight currently dragged face with a soft translucent fill
            if (draggingIdx in handles.indices) {
                val hd = handles[draggingIdx]
                val faceCornerIndices = when (hd.axisIndex) {
                    0 -> if (hd.sign > 0) intArrayOf(1, 3, 7, 5) else intArrayOf(0, 2, 6, 4)
                    1 -> if (hd.sign > 0) intArrayOf(2, 3, 7, 6) else intArrayOf(0, 1, 5, 4)
                    else -> if (hd.sign > 0) intArrayOf(4, 5, 7, 6) else intArrayOf(0, 1, 3, 2)
                }
                val pts = ArrayList<ProjectedPoint>(4)
                for (idx in faceCornerIndices) {
                    val pr = projectWorld(cam, corners[idx], w, h) ?: break
                    pts.add(pr)
                }
                if (pts.size == 4) {
                    val path = Path().apply {
                        moveTo(pts[0].sx, pts[0].sy)
                        lineTo(pts[1].sx, pts[1].sy)
                        lineTo(pts[2].sx, pts[2].sy)
                        lineTo(pts[3].sx, pts[3].sy)
                        close()
                    }
                    drawPath(path, hd.color.copy(alpha = 0.22f))
                }
            }

            // 12 edges of the oriented bounding box
            for ((i0, i1) in BOX_EDGES) {
                val seg = projectClippedEdge(cam, corners[i0], corners[i1], w, h) ?: continue
                drawLine(
                    color = ComposeColor(0x99000000),
                    start = seg.first,
                    end = seg.second,
                    strokeWidth = 5.dp.toPx(),
                    cap = StrokeCap.Round,
                )
                drawLine(
                    color = wireColor,
                    start = seg.first,
                    end = seg.second,
                    strokeWidth = 2.2.dp.toPx(),
                    cap = StrokeCap.Round,
                )
            }

            // 6 face handles sorted back-to-front so closer handles draw on top
            val projectedHandles = handles.mapIndexedNotNull { idx, hd ->
                val wp = handleWorldPosition(box, hd, ax)
                val pr = projectWorld(cam, wp, w, h) ?: return@mapIndexedNotNull null
                Triple(idx, hd, pr)
            }.sortedByDescending { it.third.depth }

            labelPaint.textSize = 10.5.sp.toPx()
            val textOffsetY = (labelPaint.descent() + labelPaint.ascent()) * 0.5f

            for ((idx, hd, pr) in projectedHandles) {
                val active = idx == draggingIdx
                val radius = (if (active) 18.dp else 14.dp).toPx()
                val center = Offset(pr.sx, pr.sy)
                drawCircle(
                    color = ComposeColor(0xAA000000),
                    radius = radius + 2.5.dp.toPx(),
                    center = center,
                )
                drawCircle(
                    color = hd.color.copy(alpha = if (active) 1f else 0.88f),
                    radius = radius,
                    center = center,
                )
                drawCircle(
                    color = ComposeColor.White,
                    radius = radius,
                    center = center,
                    style = Stroke(width = (if (active) 2.5.dp else 1.5.dp).toPx()),
                )
                drawContext.canvas.nativeCanvas.drawText(
                    hd.label,
                    pr.sx,
                    pr.sy - textOffsetY,
                    labelPaint,
                )
            }
        }
    }

    @Composable
    private fun CropBottomDock(
        box: CropBoxState,
        modifier: Modifier = Modifier,
    ) {
        Surface(
            color = ComposeColor(0xEB0F172A),
            shape = RoundedCornerShape(16.dp),
            modifier = modifier.border(1.dp, ComposeColor(0x445EEAD4), RoundedCornerShape(16.dp)),
        ) {
            Column(
                verticalArrangement = Arrangement.spacedBy(8.dp),
                modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            ) {
                // Row 1: Mode toggle + Rotate toggle
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    ChoiceChip(
                        label = "Keep Inside",
                        selected = !box.invert,
                        onClick = { cropBox = box.copy(invert = false) },
                        modifier = Modifier.weight(1f),
                    )
                    ChoiceChip(
                        label = "Cut Inside",
                        selected = box.invert,
                        onClick = { cropBox = box.copy(invert = true) },
                        modifier = Modifier.weight(1f),
                    )
                    ChoiceChip(
                        label = if (showRotateControls) "Hide Rot" else "Rotate",
                        selected = showRotateControls,
                        onClick = { showRotateControls = !showRotateControls },
                    )
                }

                // Optional Euler rotation sliders
                if (showRotateControls) {
                    Row(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.fillMaxWidth(),
                    ) {
                        AxisAngleSlider(
                            label = "RX ${box.rxDeg.toInt()}°",
                            value = box.rxDeg.toFloat(),
                            color = ComposeColor(0xFFF87171),
                            onChange = { cropBox = box.copy(rxDeg = it.toDouble()) },
                            modifier = Modifier.weight(1f),
                        )
                        AxisAngleSlider(
                            label = "RY ${box.ryDeg.toInt()}°",
                            value = box.ryDeg.toFloat(),
                            color = ComposeColor(0xFF4ADE80),
                            onChange = { cropBox = box.copy(ryDeg = it.toDouble()) },
                            modifier = Modifier.weight(1f),
                        )
                        AxisAngleSlider(
                            label = "RZ ${box.rzDeg.toInt()}°",
                            value = box.rzDeg.toFloat(),
                            color = ComposeColor(0xFF60A5FA),
                            onChange = { cropBox = box.copy(rzDeg = it.toDouble()) },
                            modifier = Modifier.weight(1f),
                        )
                    }
                }

                // Row 2: Actions
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    modifier = Modifier.fillMaxWidth(),
                ) {
                    TextButton(
                        onClick = { setCropModeEnabled(false) },
                        enabled = !croppingNow,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    ) {
                        Text("Cancel", color = ComposeColor(0xFF94A3B8))
                    }
                    TextButton(
                        onClick = { cropBox = defaultCropBox() },
                        enabled = !croppingNow,
                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 4.dp),
                    ) {
                        Text("Reset Box", color = ComposeColor(0xFFCFE3F7))
                    }
                    Spacer(Modifier.weight(1f))
                    Button(
                        onClick = { applyCurrentCrop() },
                        enabled = !croppingNow,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (box.invert) ComposeColor(0xFFE11D48) else ComposeColor(0xFF0D9488),
                            contentColor = ComposeColor.White,
                        ),
                        contentPadding = PaddingValues(horizontal = 16.dp, vertical = 8.dp),
                    ) {
                        if (croppingNow) {
                            CircularProgressIndicator(
                                color = ComposeColor.White,
                                strokeWidth = 2.dp,
                                modifier = Modifier.size(16.dp),
                            )
                            Spacer(Modifier.width(8.dp))
                            Text("Saving…", fontSize = 13.sp)
                        } else {
                            Text(
                                text = if (box.invert) "Cut & Save Copy" else "Crop & Save Copy",
                                fontSize = 13.sp,
                                fontWeight = FontWeight.SemiBold,
                            )
                        }
                    }
                }
            }
        }
    }

    @Composable
    private fun AxisAngleSlider(
        label: String,
        value: Float,
        color: ComposeColor,
        onChange: (Float) -> Unit,
        modifier: Modifier = Modifier,
    ) {
        Column(modifier = modifier) {
            Text(label, color = color, fontSize = 10.sp, maxLines = 1)
            Slider(
                value = value,
                onValueChange = onChange,
                valueRange = -180f..180f,
                colors = SliderDefaults.colors(
                    thumbColor = color,
                    activeTrackColor = color,
                ),
                modifier = Modifier.height(28.dp),
            )
        }
    }

    private fun formatCount(n: Int): String = when {
        n >= 1_000_000 -> String.format(Locale.US, "%.2fM", n / 1_000_000.0)
        n >= 1_000 -> String.format(Locale.US, "%.0fk", n / 1_000.0)
        else -> n.toString()
    }

    companion object {
        private const val TAG = "SplatViewer"
        private const val STATS_POLL_MS = 500L
        private const val NEAR_OVERLAY_CLIP = 0.01f
        const val EXTRA_FILE = "splat_file"
        const val EXTRA_PATH = "splat_path"
        const val EXTRA_TITLE = "splat_title"
        const val EXTRA_START_CROP = "splat_start_crop"

        private val BOX_EDGES = arrayOf(
            0 to 1, 2 to 3, 4 to 5, 6 to 7, // X edges
            0 to 2, 1 to 3, 4 to 6, 5 to 7, // Y edges
            0 to 4, 1 to 5, 2 to 6, 3 to 7, // Z edges
        )
    }
}
