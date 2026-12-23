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

/**
 * The scanner screen: live preview + pose overlay + HUD under one of two
 * panels — the guided steps (board → focus → camera → laser plane → scan →
 * saved), or in expert mode the desktop prototype's four modes: viewfinder,
 * camera (intrinsics) calibration, laser-plane calibration and scanning.
 */
class MainActivity : AppCompatActivity(), FrameProcessor.Listener {

    private enum class Mode { VIEW, CAMERA, LASER, SCAN }

    /** One button of the guided panel. */
    private class Act(val label: String, val enabled: Boolean = true, val run: () -> Unit)

    private lateinit var b: ActivityMainBinding
    private lateinit var mgr: CameraManager
    private lateinit var processor: FrameProcessor
    private lateinit var camera: CameraController
    private val main = Handler(Looper.getMainLooper())

    @Volatile private var info: CameraInfo? = null
    /** Active Wide + Ultrawide logical multi-camera rig when enabled in Settings. */
    @Volatile private var stereoRig: StereoCameraRig? = null
    private val stereoDepth = StereoDepthEngine()
    private var stereoStatusText: String = ""
    /** Lightweight live color UW preview renderer (active only when Dual Cam toggle is ON). */
    private val uwPreviewRenderer = UwLivePreviewRenderer()
    private var dualCamEnabled = false
    private var torchEnabled = false
    private var stereoUwYuvActive = false
    private var hudCompact = false
    private var autoCompactedHudForDual = false
    private var lastUwPreviewStats: UwLivePreviewRenderer.FrameStats? = null
    private var lastUwBorderColor = 0
    /** Best-effort root KGSL GPU max-MHz clock locker (auto-acquired on resume, restored on pause/destroy). */
    private val gpuClockLocker = RootGpuClockLocker { snap ->
        main.post {
            if (!isFinishing && !isDestroyed && ::b.isInitialized) {
                syncGpuClockButtonUi(snap)
            }
        }
    }
    private var gpuMaxLockEnabled = true
    /** Analysis stream size chosen for this camera session (manifest metadata). */
    private var analysisSize: android.util.Size? = null
    @Volatile private var governor: ResolutionGovernor? = null
    private var settings: AppSettings? = null
    private var mode = Mode.VIEW
    private var messages = JSONObject()
    /** Focus the saved camera calibration was taken at, diopters (NaN = unknown). */
    private var kFocusDiopters = Double.NaN
    /** The working-distance guard paused the scan; resume automatically when back in range. */
    private var rangePausedByApp = false
    /** Explicit manual/lifecycle pause flag so updateRangeHud never auto-resumes a paused scan. */
    private var userPausedScan = false
    private var lastRangeCmdMs = 0L
    private val fps = FpsMeter()
    private val hudPending = AtomicBoolean(false)

    // last header values the buttons depend on (UI thread)
    private var calibActive = false
    private var planeActive = false
    private var scanOn = false

    /** The open photo session's directory (set on the UI thread, read on the still thread). */
    @Volatile private var photoDir: File? = null
    /** True while an async `Cmd.PHOTOS_START` open is in flight (prevents double-tap start races). */
    private var scanOpening = false
    /**
     * The serial this side gave its photo session. The core echoes the serial
     * of the last session it opened, so "off" with OUR serial means the core
     * closed it, and results from before the session started are told apart.
     */
    private var photoSerial = 0

    private val wizard = Wizard()
    private var readiness = Readiness(boardConfirmed = true, focusLocked = true, calibrated = true, planeReady = true)
    private val stepViews = ArrayList<TextView>()
    private var acts: List<Act?> = emptyList()
    /** The last copy to Download, for the Saved step, and the session it is of. */
    private var copied: SessionExport.Copied? = null
    private var exporting: File? = null
    private var copyNote = ""
    /** Which capture tab produced the current Step.DONE result. */
    private var lastCaptureKind: Step = Step.FUSION
    /** Active high-res Splat-only capture session (null when idle). */
    @Volatile private var splatSession: SplatCaptureSession? = null
    /** Active simultaneous high-res still session running alongside 30 Hz laser in Fusion mode. */
    private enum class FusionPass { PHOTOS, LASER_FILL }

    @Volatile private var fusionStillSession: SplatCaptureSession? = null
    @Volatile private var fusionPass: FusionPass = FusionPass.PHOTOS
    /** Clean 1920x1440 Lucky-Frame photos captured automatically during Pre-Scan VIO (laser OFF). */
    @Volatile private var preScanPhotoSession: SplatCaptureSession? = null
    /** Elapsed-realtime timestamp when Pre-Scan photo capture started (350 ms settle for USB laser OFF). */
    @Volatile private var preScanPhotoStartMs: Long = 0L
    /** Staged Pre-Scan photos carried into the active Fusion laser sweep until finish/discard. */
    @Volatile private var activeFusionPhotos: SplatCaptureSession? = null
    private var splatFinishedDir: File? = null
    private var splatFinishedCount = 0
    private var splatFinishedResolution = ""
    /** Result of direct Laser-Only PLY + STL export for Step.DONE actions. */
    private var laserOnlyExportResult: LaserOnlyExporter.Result? = null
    /** Set once Fusion Post-Scan BA + Laser P2Pl + CNN finish so Step.DONE never races ahead. */
    private var fusionReadyDir: File? = null
    private var doneProcessingActive: Boolean = false
    private var doneProcessingFailed: Boolean = false
    private var doneHapticFiredForDir: File? = null
    private var donePrimaryAction: (() -> Unit)? = null
    private val doneSecActions = arrayOfNulls<(() -> Unit)?>(3)
    private var pendingCaptureStep: Step = Step.FUSION
    private var splatLaserSuppressed = false
    private var engineSkipBoard: Boolean? = null
    /** Unsaved sessions are offered once per process. */
    private var pendingOffered = false

    private val expert get() = settings?.expertMode == true
    private val proHud get() = settings?.proHudEnabled == true || expert
    private lateinit var thermalMonitor: DeviceThermalMonitor
    private var lastPreScanStripStyleKey: String? = null
    private var lastTopDistStyleKey: String? = null
    private var cachedDiodeMtime: Long = -1L
    private var cachedDiodeMm: Double = Double.NaN
    private var lastCalibWorkflowUiKey: String? = null

    // on a grant the activity resumes next, and onResume opens the camera
    private val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (!granted) status(getString(R.string.need_camera))
    }

    /** The camera was (re)opened for the current resume; reset by onPause. */
    private var cameraStarted = false
    /** Freezes Camera2/FrameProcessor during post-capture background export and resumes once done. */
    private val viewfinderFreeze = ViewfinderFreezeGate()
    /** True only when CameraController actually opened dual Wide+UW still streams for this session. */
    private var stereoDualStillsActive = false
    /** Serializes high-res still writes on es-still against discardSplatScan directory deletion. */
    private val stillWriteLock = Any()
    private val discardedSessionDirs = java.util.Collections.synchronizedSet(HashSet<String>())
    /** 60 Hz Lucky-Frame burst selector for Splat Capture v2 (zero alloc on es-proc). */
    private val splatLuckyBurst = SplatLuckyBurst()
    /** Background JPEG encoder for winning 60 Hz Lucky-Frame NV21 buffers. */
    private val splatLuckyExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-splat-lucky", 2)
                }
            }
            r.run()
        }, "es-splat-lucky").apply { isDaemon = true }
    }
    /** Marks an in-flight HD JPEG still as user-initiated (manual Snap bypasses blur rejection). */
    private val splatPendingManualStill = java.util.concurrent.atomic.AtomicBoolean(false)
    /** Offline tracker development recorder (Settings -> Development). */
    private var trackerRecorder: TrackerRecorder? = null
    private var hybridRecorder: TrackerRecorder? = null
    /** Marker-free pose source (OpenVINS + SuperPoint on the NPU). */
    @Volatile private var vio: VioRunner? = null
    /** True while [ensureVio] is asynchronously creating/loading SuperVINS on `es-proc`. */
    @Volatile private var vioStarting = false
    @Volatile private var vioStartingPyrW = 0
    @Volatile private var vioStartingWideCrop: CreStereoRunner.StreamCrop? = null
    @Volatile private var vioStartingUwCrop: CreStereoRunner.StreamCrop? = null
    @Volatile private var vioStartingLogicalSync = false
    @Volatile private var vioStartGen = 0
    @Volatile private var vioCalibStamp: Long = -1L
    /** Live DA3/MVS coarse mesh + real-time metric laser detail refinement. */
    private lateinit var liveMesh: LiveMeshController
    /** Real-time sub-pixel ArUco (DICT_4X4_50) 12 mm tag constellation tracker. */
    private lateinit var tagTracker: TagTracker
    private val liveMeshRangeGate = CaptureRangeGate()
    private var livePoseMode: LiveMeshController.PoseMode = LiveMeshController.PoseMode.VIO
    private var fusionPreviewExpanded = false
    private var arScanOverlayEnabled = true
    @Volatile private var lastIdleTrailPos: DoubleArray? = null
    private var lastIntrinsicsMtime = 0L
    private var syncingCalibControls = false
    private var cachedBoardPlaneMtime = -1L
    private var cachedBoardPlaneSummary: Pair<Double, Double>? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val benchRel = intent?.getStringExtra(EXTRA_SPLAT_BENCH_FILE)?.takeIf { it.isNotBlank() }
        if (benchRel != null) {
            if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.O_MR1) {
                setShowWhenLocked(true)
                setTurnScreenOn(true)
            }
            intent?.removeExtra(EXTRA_SPLAT_BENCH_FILE)
            val launch = Intent().setClassName(packageName, "com.tomppi.splatproto.PipelineActivity")
                .putExtra("com.tomppi.splatproto.ACTION", "bench")
                .putExtra("com.tomppi.splatproto.BENCH_FILE", benchRel)
            startActivity(launch)
            finish()
            return
        }
        b = ActivityMainBinding.inflate(layoutInflater)
        setContentView(b.root)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        mgr = getSystemService(CameraManager::class.java)
        restoreInterruptedCalibSettingsIfNeeded()
        settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
        // Recover Kalibr live_intrinsics.json if a previous multi-focus calibration was interrupted.
        runCatching {
            val bak = File(filesDir, FOCUS_CURVE_KALIBR_BAK)
            if (bak.isFile && bak.length() > 20L) {
                bak.copyTo(File(filesDir, "live_intrinsics.json"), overwrite = true)
                bak.delete()
            }
        }
        // Seed calibrated focus immediately from live_intrinsics.json so focus-breathing K(D) and
        // the focus-linked range gate are anchored to Kalibr right from frame #1.
        runCatching {
            val f = File(filesDir, "live_intrinsics.json")
            if (f.isFile) {
                val d = JSONObject(f.readText()).optDouble("focus_diopters", Double.NaN)
                if (d.isFinite() && d > 0.01) kFocusDiopters = d
            }
        }
        // camera's factory calibration as the starting model (no board camera step needed)
        VendorIntrinsics.ensure(this, settings!!)
        runCatching {
            val migrated = RigCalibrationWriter.canonicalizeExistingFiles(filesDir)
            if (migrated.isNotEmpty()) {
                Log.i(TAG, "Normalized calibration intrinsics to 960x720: $migrated")
            }
        }
        thermalMonitor = DeviceThermalMonitor(applicationContext)
        processor = FrameProcessor(filesDir.absolutePath, this)
        syncTrackRoiQuotaToPipeline()
        if (kFocusDiopters.isFinite() && kFocusDiopters > 0.01) {
            processor.refFocusDiopters = kFocusDiopters.toFloat()
        }
        processor.reloadFocusIntrinsicsModel()
        syncRangeSettings()
        // Clean up any abandoned Pre-Scan photo staging directories left in cacheDir from a prior kill.
        Thread({
            runCatching {
                cacheDir.listFiles { f -> f.isDirectory && f.name.startsWith("prescan-photos-") }
                    ?.forEach { it.deleteRecursively() }
            }
        }, "es-prescan-cleanup").start()
        camera = CameraController(
            mgr, processor.handler, processor,
            onError = { msg -> main.post { onError(msg) } },
            onSizeFailed = { size -> main.post { fallBackFrom(size) } },
            onStill = ::onStill,
            onStillFailed = { msg, fatal -> main.post { onStillFailed(msg, fatal) } },
            uwImageListener = processor.uwImageListener,
            wideDrainHandler = processor.wideDrainHandler,
            uwImageHandler = processor.uwDrainHandler,
            onStereoStatus = { active, detail -> main.post { onStereoRigStatus(active, detail) } },
            onStreamCropsChanged = { wc, uc -> reconfigureStereoDepthCrops(wc, uc) },
            onUwAnalysisSizeFallback = { newSz -> main.post { onUwAnalysisSizeFallback(newSz) } },
        )
        processor.stereoDepthEngine = stereoDepth
        processor.rollingShutterSkewNsProvider = { camera.rollingShutterSkewNs }
        processor.uwRollingShutterSkewNsProvider = { camera.uwRollingShutterSkewNs }
        processor.wideIsoProvider = { camera.wideIso }
        processor.uwIsoProvider = { camera.uwIso }
        // Stereo rig discovery + wideFactoryGuess + VIO startup run once in startCamera() on resume.
        b.overlay.source = processor.results
        b.overlay.targetTracker = processor.targetTracker
        b.overlay.liveBoxPoseProvider = { k4, d5, wh2 ->
            processor.queryLiveWidePoseForBox(k4, d5, wh2, b.texture.surfaceTexture?.timestamp ?: 0L)
        }
        b.fusionPreviewView.arPoseProvider = { k4, d5, wh2 ->
            processor.queryLiveWidePoseForBox(k4, d5, wh2, b.texture.surfaceTexture?.timestamp ?: 0L)
        }
        b.fusionPreviewView.arCalibrationProvider = { k4, d5, wh2 ->
            processor.copyLiveWideCalibration(k4, d5, wh2)
        }
        b.overlay.vioSurfaceCalibrator = processor.vioSurfaceCalibrator
        b.overlay.vioOrbitCalibrator = processor.vioOrbitCalibrator
        b.overlay.vioMemoryOverlay = processor.vioMemoryOverlay
        b.overlay.laserAfTracker = processor.laserAfTracker
        b.overlay.liveLaserDriftMonitor = processor.liveLaserDriftMonitor
        b.overlay.onPreviewTap = { u, v ->
            // Ignore preview taps when tap-to-place 3D Scan Box is OFF or the box is locked.
            if (!scanBoxLocked && (settings?.tapToPlaceBox == true)) {
                processor.pendingTargetTap = u to v
            }
        }
        b.overlay.onAutoBoxMaskTap = { nu, nv ->
            onAutoBoxViewfinderTap(nu, nv)
        }
        b.overlay.onPreviewDoubleTap = {
            if (!scanBoxLocked) {
                clearTrackedTarget()
            }
        }
        b.overlay.onPreviewPinchScale = { ratio ->
            if (!scanBoxLocked) {
                processor.targetTracker.scaleBox(ratio.toDouble())
                updateScanBoxBar()
            }
        }
        b.overlay.onGizmoAxisDrag = { axis, deltaM ->
            if (!scanBoxLocked) {
                processor.targetTracker.translateAlongLocalAxis(axis, deltaM)
            }
        }
        b.overlay.onGizmoAxisResize = { axis, deltaM ->
            if (!scanBoxLocked && processor.targetTracker.resizeAlongLocalAxis(axis, deltaM)) {
                updateScanBoxBar()
            }
        }
        setupScanBoxFloatingBar()
        AutoBoxMasker.registerOwner()
        processor.targetLockListener = { _, msg ->
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    cancelPendingAutoBox(updateUi = false)
                    status(msg)
                    syncSplatCameraMode()
                    updateScanBoxBar()
                    renderWizard()
                }
            }
        }
        processor.vioRebootListener = { _ ->
            runOnUiThread {
                if (!isFinishing && !isDestroyed &&
                    (autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy)
                ) {
                    cancelPendingAutoBox(updateUi = true)
                    notifyAutoBox("3D box capture cancelled (VIO reboot) — start again")
                }
            }
        }
        processor.baselineJumpListener = { jump, prior, candidate ->
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    showBaselineJumpWarningDialog(jump, prior, candidate)
                }
            }
        }
        // Autofocus dispatch:
        // - Mesh/Box AF ON: Rough Mesh × Laser-Plane front surface (with on-object live-laser
        //   trim, or 3D Scan Box center fallback) drives focus.
        // - Focus Sweep ON: laser-coupled multi-depth sweep.
        // - Default: live laser points continuously drive camera focus.
        processor.targetUpdateListener = null
        processor.liveLaserAfListener = { laserD ->
            if (!processor.boxAutofocusEnabled && !processor.focusSweep.enabled) {
                camera.updateLiveLaserFocus(laserD)
            }
        }
        processor.boxAfListener = { cx, cy, hw, hh, boxD ->
            if (processor.boxAutofocusEnabled) {
                camera.updateTrackingFocus(cx, cy, hw, hh, boxD)
            }
        }
        processor.actualFocusDioptersProvider = { tsNs -> camera.focusDioptersAt(tsNs) }
        processor.focusSweepListener = { sw ->
            if (!processor.boxAutofocusEnabled && sw.enabled && sw.targetDiopters.isFinite()) {
                camera.clearLiveLaserFocus()
                camera.updateSweepFocus(sw.targetDiopters)
            } else {
                camera.clearSweepFocus()
            }
        }
        val initSt = settings ?: AppSettings.load(this)
        processor.pauseWideVioInBoxEnabled = initSt.pauseWideVioInBox
        syncFocusModeToPipeline(initSt)
        tagTracker = TagTracker(initSt.tagSizeMm).apply {
            mode = initSt.tagMode
            maskLaser = initSt.tagMaskLaser
        }
        processor.tagTracker = tagTracker
        processor.preferTagPose = initSt.tagMode == TagTracker.Mode.TAGS_ONLY
        b.overlay.tagTracker = tagTracker
        livePoseMode = when (initSt.tagMode) {
            TagTracker.Mode.VIO_PLUS_TAGS -> LiveMeshController.PoseMode.VIO_TAGS
            TagTracker.Mode.TAGS_ONLY -> LiveMeshController.PoseMode.TAGS
            TagTracker.Mode.OFF -> LiveMeshController.PoseMode.VIO
        }
        liveMesh = LiveMeshController(
            this,
            b.liveMeshView,
            onStatus = { text -> b.liveMeshStatus.text = text },
            onMeshVisible = { visible ->
                b.liveMeshView.visibility = if (visible && liveMesh.active) View.VISIBLE else View.GONE
            },
        )
        processor.liveMeshListener = { img, r, vp -> liveMesh.onFrame(img, r, vp) }
        stereoDepth.onSnapshotReady = { snap ->
            liveMesh.onStereoDepthFrame(snap)
        }
        liveMesh.tagPoseProvider = { tagTracker.latest?.widePose16 ?: tagTracker.latest?.pose16 }
        b.liveMeshLaserBtn.setOnClickListener { toggleLiveMeshLaser() }
        b.liveMeshSourceBtn.setOnClickListener { toggleLiveMeshSource() }
        b.liveMeshPoseBtn.setOnClickListener { toggleLivePoseMode() }
        b.liveMeshShadeBtn.setOnClickListener { cycleLiveMeshShade() }
        b.liveMeshTsdfBtn.setOnClickListener { toggleLiveMeshTsdf() }
        b.liveMeshViewBtn.setOnClickListener { toggleLiveMeshViewMode() }
        b.liveMeshAutoBtn.setOnClickListener { toggleLiveMeshAuto() }
        b.liveMeshAddPatchBtn.setOnClickListener { liveMesh.requestAddPatch() }
        liveMesh.vioSpeedProvider = { vio?.lastSpeedMps ?: 0.0 }
        liveMesh.featureProvider = { vio?.lastFeaturePacked }
        b.liveMeshReseedBtn.setOnClickListener { resetLiveMeshAndVioIfDiverged() }
        b.liveMeshSaveBtn.setOnClickListener { saveLiveMesh() }
        b.liveMeshCloseBtn.setOnClickListener { stopLiveMesh() }
        b.liveMeshDistPill.setOnClickListener { showRangeDialog() }
        b.fusionPreviewExpandBtn.setOnClickListener { toggleFusionPreviewExpanded() }
        b.fusionPreviewBadge.setOnClickListener {
            if (!readiness.isCalibStep(wizard.step) && splatSession == null && wizard.step != Step.SPLAT) {
                toggleArScanOverlay()
            }
        }
        lastIntrinsicsMtime = File(filesDir, "live_intrinsics.json").lastModified()
        // VIO starts once in startCamera() after stereoRig & settings are finalized (avoids 3x cold-start churn).

        b.settingsButton.setOnClickListener { startActivity(Intent(this, SettingsActivity::class.java)) }
        b.libraryButton.setOnClickListener { openScansLibrary() }
        b.zuptToggleButton.setOnClickListener { toggleZuptEnabled() }
        b.zuptToggleButton.setOnLongClickListener {
            showZuptCalibrationDialog()
            true
        }
        syncZuptToggleUi()
        initTrackRoiUi()
        initDualCamAndHudUi()
        b.rangeCard.setOnClickListener { showRangeDialog() }
        b.modes.check(R.id.modeView)
        b.modes.addOnButtonCheckedListener { _, id, checked ->
            if (checked && expert) setMode(
                when (id) {
                    R.id.modeCamera -> Mode.CAMERA
                    R.id.modeLaser -> Mode.LASER
                    R.id.modeScan -> Mode.SCAN
                    else -> Mode.VIEW
                }
            )
        }
        b.calibWorkflowToggle.addOnButtonCheckedListener { _, id, checked ->
            if (!checked || syncingCalibControls || expert || focusCurveActive || fullRigCalibActive) return@addOnButtonCheckedListener
            val wf = if (id == R.id.calibModeBoard) {
                AppSettings.CalibWorkflow.BOARD_GUIDED
            } else {
                AppSettings.CalibWorkflow.BOARD_FREE
            }
            AppSettings.saveCalibWorkflow(this, wf)
            settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
            if (wf == AppSettings.CalibWorkflow.BOARD_FREE) {
                if (calibActive) processor.command(Cmd.CALIB_STOP)
                if (planeActive) processor.command(Cmd.PLANE_STOP)
            }
            syncSplatCameraMode()
            renderWizard()
        }
        b.calibFocusToggle.addOnButtonCheckedListener { _, id, checked ->
            if (!checked || syncingCalibControls || expert || focusCurveActive || fullRigCalibActive) return@addOnButtonCheckedListener
            val fm = when (id) {
                R.id.calibFocusLocked -> AppSettings.FocusMode.LOCKED
                R.id.calibFocusBox -> AppSettings.FocusMode.BOX_AF
                R.id.calibFocusSweep -> AppSettings.FocusMode.FOCUS_SWEEP
                else -> AppSettings.FocusMode.LIVE_LASER_AF
            }
            val lockD = if (fm == AppSettings.FocusMode.LOCKED && settings?.manualFocus != true) {
                camera.focusDiopters ?: processor.lastLaserFocusDiopters.takeIf { it.isFinite() && it > 0.2f }
            } else null
            applyFocusMode(fm, lockDiopters = lockD)
        }
        for (s in STEPS) {
            val v = TextView(this).apply {
                gravity = Gravity.CENTER
                setPadding(2, 6, 2, 6)
                textSize = 11.5f
                maxLines = 1
                ellipsize = android.text.TextUtils.TruncateAt.END
                setOnClickListener { openStep(s) }
            }
            b.steps.addView(v, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            stepViews.add(v)
        }
        listOf(b.action1, b.action2, b.action3, b.action4).forEachIndexed { i, btn ->
            btn.setOnClickListener { onAction(i) }
        }
        b.action4.setOnLongClickListener {
            if (!expert || mode != Mode.SCAN || photoDir == null) return@setOnLongClickListener false
            processor.command(Cmd.PHOTO_SNAP) { renderStatus() }
            true
        }
        b.texture.surfaceTextureListener = object : TextureView.SurfaceTextureListener {
            override fun onSurfaceTextureAvailable(st: SurfaceTexture, w: Int, h: Int) = startCamera()
            override fun onSurfaceTextureSizeChanged(st: SurfaceTexture, w: Int, h: Int) {}
            override fun onSurfaceTextureDestroyed(st: SurfaceTexture) = true
            override fun onSurfaceTextureUpdated(st: SurfaceTexture) {
                // Re-project the world-locked 3D Scan Box (or View 2/2 preview box) in the exact
                // same VSYNC pass as every 60 Hz camera preview frame using `st.timestamp`.
                if (::processor.isInitialized &&
                    (processor.targetTracker.anchor != null || b.overlay.autoBoxMaskOverlay != null)
                ) {
                    b.overlay.invalidate()
                }
            }
        }
        applyInterface()
        setMode(Mode.VIEW)
        b.stepTitle.setOnLongClickListener { toggleVioPoints(); true }
        handleCalibCaptureIntent(intent)
        handleSplatBenchIntent(intent)
        handleFocusCurveCalibIntent(intent)
        handleFullRigCalibIntent(intent)
        if (intent?.getBooleanExtra(EXTRA_VIO_TUNE, false) == true) {
            intent.removeExtra(EXTRA_VIO_TUNE)
            main.postDelayed({ showVioTunePanel() }, 800L)
        }
        if (intent?.getBooleanExtra(EXTRA_ZUPT_CALIB, false) == true) {
            intent.removeExtra(EXTRA_ZUPT_CALIB)
            main.postDelayed({ showZuptCalibrationDialog() }, 600L)
        }
        if (intent?.getBooleanExtra(EXTRA_IMU_TRUST_CALIB, false) == true) {
            intent.removeExtra(EXTRA_IMU_TRUST_CALIB)
            main.postDelayed({ showImuTrustCalibDialog() }, 600L)
        }
        b.previewStage.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            // Defer layout-param updates out of onLayout to prevent recursive layout passes and
            // button jumping when status text wraps by one line during calibration.
            b.previewStage.post { fitPreviewToScreen() }
        }
        b.previewStage.post { fitPreviewToScreen(force = true) }
    }

    private var lastFitStageW = 0
    private var lastFitStageH = 0
    private var lastFitRatioW = 0f
    private var lastFitRatioH = 0f
    private var lastFitDual = false
    private var lastFitHoriz = true

    /**
     * Size the Wide (and optional Ultrawide) camera viewports inside [b.previewStage] using the
     * active sensor's aspect ratio. Automatically picks side-by-side on wide/unfolded screens and
     * top-bottom stacked on tall/folded screens whenever Dual Cam is ON.
     */
    private fun fitPreviewToScreen(force: Boolean = false) {
        if (!::b.isInitialized) return
        val stage = b.previewStage
        val wAvail = stage.width - stage.paddingLeft - stage.paddingRight
        val hAvail = stage.height - stage.paddingTop - stage.paddingBottom
        if (wAvail <= 0 || hAvail <= 0) return
        val inf = info
        val pv = inf?.previewSize
        val portrait = (inf?.sensorOrientation ?: 90) % 180 != 0
        val ratioW: Float
        val ratioH: Float
        if (pv != null && pv.width > 0 && pv.height > 0) {
            ratioW = if (portrait) pv.height.toFloat() else pv.width.toFloat()
            ratioH = if (portrait) pv.width.toFloat() else pv.height.toFloat()
        } else {
            ratioW = 3f
            ratioH = 4f
        }
        val dp = resources.displayMetrics.density
        val gapPx = if (dualCamEnabled) (4f * dp).roundToInt().coerceAtLeast(2) else 0
        val fit = DualPreviewLayout.compute(
            availW = wAvail,
            availH = hAvail,
            ratioW = ratioW,
            ratioH = ratioH,
            dualEnabled = dualCamEnabled,
            gapPx = gapPx,
        )
        val w = fit.streamWidth
        val h = fit.streamHeight
        val wideLp = b.previewFrame.layoutParams as LinearLayout.LayoutParams
        val uwLp = b.uwPreviewFrame.layoutParams as LinearLayout.LayoutParams
        val stageWChanged = wAvail != lastFitStageW
        val ratioChanged = ratioW != lastFitRatioW || ratioH != lastFitRatioH
        val dualChanged = dualCamEnabled != lastFitDual || fit.horizontal != lastFitHoriz
        // Ignore tiny 1-line text wraps (< 40 px) so preview & calibration buttons never jump.
        val significantChange = force || stageWChanged || ratioChanged || dualChanged ||
            wideLp.width <= 1 || wideLp.height <= 1 ||
            kotlin.math.abs(wideLp.height - h) >= 40 ||
            kotlin.math.abs(wAvail - lastFitStageW) >= 40 ||
            kotlin.math.abs(hAvail - lastFitStageH) >= 40
        if (significantChange && (
                wideLp.width != w || wideLp.height != h ||
                    dualChanged ||
                    (dualCamEnabled && (uwLp.width != w || uwLp.height != h))
                )
        ) {
            lastFitStageW = wAvail
            lastFitStageH = hAvail
            lastFitRatioW = ratioW
            lastFitRatioH = ratioH
            lastFitDual = dualCamEnabled
            lastFitHoriz = fit.horizontal

            b.cameraSplitContainer.orientation =
                if (fit.horizontal) LinearLayout.HORIZONTAL else LinearLayout.VERTICAL
            wideLp.width = w
            wideLp.height = h
            wideLp.marginEnd = if (dualCamEnabled && fit.horizontal) gapPx else 0
            wideLp.bottomMargin = if (dualCamEnabled && !fit.horizontal) gapPx else 0
            b.previewFrame.layoutParams = wideLp

            uwLp.width = w
            uwLp.height = h
            uwLp.marginEnd = 0
            uwLp.bottomMargin = 0
            b.uwPreviewFrame.layoutParams = uwLp

            if (b.fusionPreviewCard.visibility == View.VISIBLE) {
                applyFusionPreviewLayout()
            }
            android.util.Log.i(
                "EasyScanner",
                "fitPreview sizes stage=${wAvail}x${hAvail} preview=${w}x${h} dual=$dualCamEnabled " +
                    "layout=${if (fit.horizontal) "H" else "V"} ratio=${ratioW.toInt()}:${ratioH.toInt()}",
            )
        }
    }

    private fun openScansLibrary() {
        val intent = Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.SplatLibraryActivity")
        runCatching { startActivity(intent) }.onFailure {
            startActivity(Intent(this, LibraryActivity::class.java))
        }
    }

    private fun activeCleanToolsCount(): Int {
        var n = 0
        if (::processor.isInitialized && (processor.targetTracker.isLocked || autoBoxStage != AutoBoxStage.IDLE)) n++
        if (::tagTracker.isInitialized && tagTracker.enabled) n++
        if (::liveMesh.isInitialized && liveMesh.active) n++
        if (dualCamEnabled) n++
        if (settings?.focusMode != AppSettings.FocusMode.LIVE_LASER_AF) n++
        return n
    }

    private var cachedCalibGradesKey: Long = -1L
    private var cachedWideAssess: CalibrationQuality.Assessment? = null
    private var cachedStereoAssess: CalibrationQuality.Assessment? = null
    private var cachedCurveAssess: CalibrationQuality.Assessment? = null

    private fun readCalibGradesCached(): Triple<CalibrationQuality.Assessment?, CalibrationQuality.Assessment?, CalibrationQuality.Assessment?> {
        val fWide = File(filesDir, "live_intrinsics.json")
        val fUw = File(filesDir, "live_intrinsics_uw.json")
        val fStereo = File(filesDir, "stereo_extrinsics.json")
        val fCurve = File(filesDir, FocusIntrinsicsModel.FILE_NAME)
        val key = (fWide.lastModified() * 31L) xor (fUw.lastModified() * 17L) xor (fStereo.lastModified() * 13L) xor fCurve.lastModified()
        if (key == cachedCalibGradesKey) {
            return Triple(cachedWideAssess, cachedStereoAssess, cachedCurveAssess)
        }
        cachedCalibGradesKey = key
        val wideJson = if (fWide.isFile) runCatching { JSONObject(fWide.readText()) }.getOrNull() else null
        val uwJson = if (fUw.isFile) runCatching { JSONObject(fUw.readText()) }.getOrNull() else null
        val stereoJson = if (fStereo.isFile) runCatching { JSONObject(fStereo.readText()) }.getOrNull() else null
        val widePrior = info?.guess?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) }
        val factoryB = stereoRig?.takeIf { it.hasProtectedBaseline }?.protectedBaselineMeters
        cachedWideAssess = if (wideJson != null && wideJson.optBoolean("calibrated")) {
            CalibrationQuality.assessIntrinsicsJson(wideJson, isUltrawide = false, priorFx960 = widePrior)
        } else null
        cachedStereoAssess = stereoJson?.let {
            CalibrationQuality.assessStereoJson(it, factoryBaselineMeters = factoryB, uwJson = uwJson)
        }
        cachedCurveAssess = if (::processor.isInitialized) {
            CalibrationQuality.assessFocusCurve(processor.focusIntrinsicsModel, baseWideAssessment = cachedWideAssess)
        } else null
        return Triple(cachedWideAssess, cachedStereoAssess, cachedCurveAssess)
    }

    private fun readDiodeOffsetCached(): Double {
        val f = File(filesDir, "laser_diode_offset.json")
        if (!f.isFile) {
            cachedDiodeMtime = -1L
            cachedDiodeMm = Double.NaN
            return Double.NaN
        }
        val mt = f.lastModified()
        if (mt == cachedDiodeMtime) return cachedDiodeMm
        cachedDiodeMtime = mt
        cachedDiodeMm = DiodeOffsetEstimator().loadFromFile(f)
        return cachedDiodeMm
    }

    private fun useCleanCameraDock(): Boolean =
        !proHud && !expert &&
            (readiness.isCalibStep(wizard.step) || wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY || wizard.step == Step.SPLAT)

    private fun applyCleanChromeVisibility() {
        if (!::b.isInitialized) return
        val pro = proHud
        b.overlay.compactAfBadge = !pro
        b.overlay.cleanHudMode = !pro
        b.topBar.visibility = if (pro) View.VISIBLE else View.GONE
        b.cleanTopBar.visibility = if (pro) View.GONE else View.VISIBLE
        val isDoneStep = wizard.step == Step.DONE
        b.doneStatusCard.visibility = if (isDoneStep) View.VISIBLE else View.GONE
        if (pro) {
            val proVis = View.VISIBLE
            b.dualCamButton.visibility = proVis
            b.gpuClockButton.visibility = proVis
            b.zuptToggleButton.visibility = proVis
            b.trackRoiButton.visibility = proVis
            b.vioPointsButton.visibility = proVis
            b.hudToggleButton.visibility = proVis
            b.libraryButton.visibility = View.VISIBLE
            b.stepTitle.visibility = View.VISIBLE
            b.cleanDock.visibility = View.GONE
            b.panel.visibility = if (isDoneStep) View.GONE else View.VISIBLE
            b.cleanBottomOverlayStack.visibility = View.GONE
            b.cleanViewfinderBottomRow.visibility = View.GONE
            b.cleanSmartCue.visibility = View.GONE
            b.cleanAutoBoxPill.visibility = View.GONE
            b.cleanArOverlayPill.visibility = View.GONE
            b.cleanCalibHealthCard.visibility = View.GONE
            b.hud.gravity = Gravity.START
        } else {
            val useDock = useCleanCameraDock()
            val isCalib = readiness.isCalibStep(wizard.step)
            val liveMeshOn = ::liveMesh.isInitialized && liveMesh.active
            val calibRunning = fullRigCalibActive || focusCurveActive || calibActive || planeActive || planeRefitMarksRequested
            b.cleanDock.visibility = if (useDock && !isDoneStep) View.VISIBLE else View.GONE
            b.panel.visibility = if (useDock || isDoneStep) View.GONE else View.VISIBLE
            val showBottomStack = useDock && !liveMeshOn && !fusionPreviewExpanded
            b.cleanBottomOverlayStack.visibility = if (showBottomStack) View.VISIBLE else View.GONE
            b.cleanCalibHealthCard.visibility = if (showBottomStack && isCalib && !calibRunning) View.VISIBLE else View.GONE
            b.cleanViewfinderBottomRow.visibility = if (showBottomStack) View.VISIBLE else View.GONE
            val showCue = useDock && !liveMeshOn && !fusionPreviewExpanded && (!isCalib || calibRunning)
            b.cleanSmartCue.visibility = if (showCue) View.VISIBLE else View.GONE
            syncCleanAutoBoxButton()
            val onIdleScanOrSplat = useDock && !isCalib && photoDir == null && splatSession == null && !calibRunning
            b.cleanLibraryBtn.visibility = if (onIdleScanOrSplat) View.GONE else View.VISIBLE
            b.stepTitle.visibility = View.VISIBLE
            b.hud.gravity = Gravity.CENTER_HORIZONTAL
            syncCleanModeTabs()
        }
        if (b.fusionPreviewCard.visibility == View.VISIBLE) {
            applyFusionPreviewLayout()
        }
        syncTorchUi()
        syncLaserSwitchUi()
    }

    private var liveLaserAfMismatchSinceMs: Long = 0L

    private data class LaserAfHealth(
        val pillLabel: String,
        val cueText: String,
        val color: Int,
        val isError: Boolean,
    )

    /**
     * Evaluates whether active Live Laser AF is failing or unable to drive focus, returning an
     * explicit user-facing alert rather than silently falling back to a locked focus state.
     * Returns `null` when Live Laser AF is healthy or when the laser is intentionally suppressed
     * (Splat photo pass, Pre-Scan VIO, Live Mesh, or active rig/curve calibration).
     */
    private fun liveLaserAfHealth(st: AppSettings = settings ?: AppSettings.load(this)): LaserAfHealth? {
        if (st.focusMode != AppSettings.FocusMode.LIVE_LASER_AF) {
            liveLaserAfMismatchSinceMs = 0L
            return null
        }
        if (fullRigCalibActive || focusCurveActive || calibActive) {
            liveLaserAfMismatchSinceMs = 0L
            return null
        }
        if (isSplatPhotoPass() || preScanVioActive || (::liveMesh.isInitialized && liveMesh.active)) {
            liveLaserAfMismatchSinceMs = 0L
            return null
        }
        val inf = info
        if (inf != null && !inf.manualFocus) {
            liveLaserAfMismatchSinceMs = 0L
            return LaserAfHealth(
                pillLabel = "AF: No VCM",
                cueText = "Laser AF failed — camera lacks manual focus control",
                color = 0xFFFDA4AF.toInt(),
                isError = true,
            )
        }
        if (!laserEnabled()) {
            liveLaserAfMismatchSinceMs = 0L
            return LaserAfHealth(
                pillLabel = "AF: Laser Off",
                cueText = "Laser AF inactive — turn Laser ON",
                color = 0xFFFBBF24.toInt(),
                isError = true,
            )
        }
        val hasStereoDepth = stereoRig != null && st.stereoLaserEnabled
        val hasBoardPlane = readBoardPlaneSummaryCached() != null
        val hasAutoPlane = ::processor.isInitialized && processor.autoLaserPlane.lockedPlane != null
        if (!hasStereoDepth && !hasBoardPlane && !hasAutoPlane) {
            liveLaserAfMismatchSinceMs = 0L
            return LaserAfHealth(
                pillLabel = "AF: No Plane",
                cueText = "Laser AF failed — calibrate laser plane or enable stereo",
                color = 0xFFFDA4AF.toInt(),
                isError = true,
            )
        }
        val cmdD = camera.liveLaserAfCommandedDiopters
        val actD = camera.focusDiopters
        if (cmdD.isFinite() && actD != null && actD.isFinite() && kotlin.math.abs(actD - cmdD) > 0.65f) {
            val nowMs = android.os.SystemClock.elapsedRealtime()
            if (liveLaserAfMismatchSinceMs == 0L) liveLaserAfMismatchSinceMs = nowMs
            if (nowMs - liveLaserAfMismatchSinceMs >= 1500L) {
                return LaserAfHealth(
                    pillLabel = "AF: Stuck",
                    cueText = "Laser AF failed — lens stuck at %.1f D (target %.1f D)".format(Locale.US, actD, cmdD),
                    color = 0xFFFDA4AF.toInt(),
                    isError = true,
                )
            }
        } else {
            liveLaserAfMismatchSinceMs = 0L
        }
        val hud = if (::processor.isInitialized) processor.laserAfTracker.hudState else null
        if (hud != null) {
            if (!hud.hasLaser) {
                if (!hud.hasFocus) {
                    return LaserAfHealth(
                        pillLabel = "AF: No Laser",
                        cueText = "Laser AF waiting — no 3D laser line detected",
                        color = 0xFFFBBF24.toInt(),
                        isError = false,
                    )
                }
                if (hud.laserLostMs >= LaserAfSpotTracker.LASER_LOST_WARN_MS) {
                    return LaserAfHealth(
                        pillLabel = "AF: Lost",
                        cueText = "Laser AF lost laser (last ${hud.focusCm} cm) — aim laser at object",
                        color = 0xFFFDA4AF.toInt(),
                        isError = true,
                    )
                }
            } else if (hud.clampedRange && hud.rawCm > 0 && hud.focusCm > 0) {
                val hasCurve = processor.focusIntrinsicsModel.calibratedRangeDiopters != null
                val hint = if (hasCurve) "outside K(D) range" else "calibrate AF Curve"
                return LaserAfHealth(
                    pillLabel = "AF ${hud.focusCm}cm!",
                    cueText = "Laser AF clamped (${hud.rawCm}→${hud.focusCm} cm · $hint)",
                    color = 0xFFFBBF24.toInt(),
                    isError = false,
                )
            }
        }
        return null
    }

    /** Keeps the 1-tap bottom thumb-bar `3D Box` & `Focus` pills synced with active scan state. */
    private fun syncCleanAutoBoxButton() {
        if (!::b.isInitialized) return
        val inScanOrSplat = wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION || wizard.step == Step.SPLAT
        val liveMeshOn = ::liveMesh.isInitialized && liveMesh.active
        val recordingOpen = photoDir != null || splatSession != null
        val inMaskFlow = autoBoxStage != AutoBoxStage.IDLE || autoBoxBusy
        val boxLocked = ::processor.isInitialized && processor.targetTracker.isLocked
        val showAutoBox = !proHud && useCleanCameraDock() && inScanOrSplat && !liveMeshOn &&
            !recordingOpen && !inMaskFlow && !boxLocked && !fusionPreviewExpanded
        b.cleanAutoBoxPill.visibility = if (showAutoBox) View.VISIBLE else View.GONE
        val st = settings
        val fm = st?.focusMode ?: AppSettings.FocusMode.LIVE_LASER_AF
        val afIssue = st?.let { liveLaserAfHealth(it) }
        val hud = if (::processor.isInitialized) processor.laserAfTracker.hudState else null
        val (fLabel, fColor) = when {
            fm == AppSettings.FocusMode.LIVE_LASER_AF && afIssue != null ->
                afIssue.pillLabel to afIssue.color
            fm == AppSettings.FocusMode.LIVE_LASER_AF && hud != null && hud.hasLaser && hud.focusCm > 0 ->
                "AF ${hud.focusCm}cm" to 0xFF6EE7B7.toInt()
            fm == AppSettings.FocusMode.LIVE_LASER_AF ->
                "Laser AF" to 0xFF6EE7B7.toInt()
            fm == AppSettings.FocusMode.BOX_AF -> "Box AF" to 0xFF34D399.toInt()
            fm == AppSettings.FocusMode.FOCUS_SWEEP -> "Sweep" to 0xFF38BDF8.toInt()
            else -> "Lock AF" to 0xFFFDE047.toInt()
        }
        b.cleanFocusPill.setIfChanged(fLabel)
        b.cleanFocusPill.setTextColor(fColor)
        val inScanStep = wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION
        val showArPill = !proHud && useCleanCameraDock() && inScanStep && !liveMeshOn && !fusionPreviewExpanded
        b.cleanArOverlayPill.visibility = if (showArPill) View.VISIBLE else View.GONE
        if (showArPill) {
            b.cleanArOverlayPill.setIfChanged(if (arScanOverlayEnabled) "AR: ON" else "AR: OFF")
            b.cleanArOverlayPill.setTextColor(if (arScanOverlayEnabled) 0xFF38BDF8.toInt() else 0xFF94A3B8.toInt())
        }
        syncVioKeyframeSpacing(st = st ?: AppSettings.load(this))
    }

    private fun syncCleanModeTabs() {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        val rd = currentReadiness()
        val isCalib = rd.isCalibStep(wizard.step)
        val isScan = wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY
        val isSplat = wizard.step == Step.SPLAT
        val activeBg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 999f * dp
            setColor(0x22FFFFFF)
        }
        b.cleanModeCalib.setIfChanged(if (rd.done(Step.CALIBRATE)) "✓ Calibrate" else "Calibrate")
        b.cleanModeCalib.setTextColor(
            when {
                isCalib -> Color.WHITE
                rd.done(Step.CALIBRATE) -> 0xFF4ADE80.toInt()
                else -> 0xFF94A3B8.toInt()
            },
        )
        b.cleanModeCalib.setTypeface(null, if (isCalib) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        b.cleanModeCalib.background = if (isCalib) activeBg else null

        b.cleanModeScan.setIfChanged("Scan")
        b.cleanModeScan.setTextColor(if (isScan) Color.WHITE else 0xFF94A3B8.toInt())
        b.cleanModeScan.setTypeface(null, if (isScan) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        b.cleanModeScan.background = if (isScan) activeBg else null

        b.cleanModeSplat.setIfChanged("Splat")
        b.cleanModeSplat.setTextColor(if (isSplat) Color.WHITE else 0xFF94A3B8.toInt())
        b.cleanModeSplat.setTypeface(null, if (isSplat) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
        b.cleanModeSplat.background = if (isSplat) activeBg else null
    }

    private fun showQuickToolsDialog() {
        val dp = resources.displayMetrics.density
        fun px(v: Float) = (v * dp).toInt()
        fun rounded(fill: Int, stroke: Int = 0, r: Float = 14f, sw: Float = 1f) =
            android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = r * dp
                setColor(fill)
                if (stroke != 0) setStroke((sw * dp).toInt().coerceAtLeast(1), stroke)
            }

        val dialog = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
                setColor(0xFF11151F.toInt())
                setStroke(px(1f).coerceAtLeast(1), 0x26FFFFFF)
            }
            setPadding(px(16f), px(10f), px(16f), px(20f))
        }

        // Top drag handle pill
        val handle = View(this).apply {
            background = rounded(0x40FFFFFF, r = 99f)
            layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = px(12f)
            }
        }
        root.addView(handle)

        // Header: Quick Tools + Done pill
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = px(14f) }
        }
        val titleTv = TextView(this).apply {
            text = "Quick Tools"
            textSize = 16f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val doneBtn = TextView(this).apply {
            text = "Done"
            textSize = 12.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFFE2E8F0.toInt())
            background = rounded(0x1EFFFFFF, r = 999f)
            setPadding(px(14f), px(6f), px(14f), px(6f))
            setOnClickListener { dialog.dismiss() }
        }
        header.addView(titleTv)
        header.addView(doneBtn)
        root.addView(header)

        val gridContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        root.addView(gridContainer)

        val footerContainer = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(2f), px(12f), px(2f), px(2f))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(10f) }
        }
        root.addView(footerContainer)

        data class ToolTile(
            val title: String,
            val subtitle: String,
            val badge: String,
            val active: Boolean,
            val accent: Int = 0xFF38BDF8.toInt(),
            val dismissAfter: Boolean = false,
            val onClick: () -> Unit,
        )

        lateinit var populate: () -> Unit
        populate = {
            gridContainer.removeAllViews()
            footerContainer.removeAllViews()
            val st = settings ?: AppSettings.load(this)
            val boxActive = ::processor.isInitialized && (processor.targetTracker.isLocked || autoBoxStage != AutoBoxStage.IDLE)
            val liveMeshOn = ::liveMesh.isInitialized && liveMesh.active
            val tiles = ArrayList<ToolTile>()

            tiles += ToolTile(
                title = "3D Object Box",
                subtitle = if (boxActive) "Tap to clear box" else "2-angle crop",
                badge = if (boxActive) "ON" else "OFF",
                active = boxActive,
                accent = 0xFF34D399.toInt(),
                dismissAfter = !boxActive,
            ) {
                if (boxActive) {
                    if (autoBoxStage != AutoBoxStage.IDLE) cancelPendingAutoBox(updateUi = true)
                    else clearTrackedTarget()
                } else {
                    onAutoBoxPressed()
                }
            }

            tiles += ToolTile(
                title = "12mm Tags",
                subtitle = if (tagTracker.enabled) tagTracker.mode.label else "VIO + stickers",
                badge = if (tagTracker.enabled) "ON" else "OFF",
                active = tagTracker.enabled,
                accent = 0xFF34D399.toInt(),
                dismissAfter = true,
            ) { showTagModeDialog() }

            tiles += ToolTile(
                title = "Focus & Range",
                subtitle = st.focusMode.label,
                badge = "Edit",
                active = st.focusMode != AppSettings.FocusMode.LIVE_LASER_AF,
                accent = 0xFF38BDF8.toInt(),
                dismissAfter = true,
            ) { showRangeDialog() }

            val kfSpec = st.resolveActiveKfSpacing(
                laserActive = !shouldSuppressLaser(),
                superTightOverride = superTightKfOverride,
            )
            tiles += ToolTile(
                title = "Keyframe Capture",
                subtitle = "${kfSpec.distMm.toInt()}mm / ${String.format(java.util.Locale.US, "%.1f°", kfSpec.angleDeg)} · ∞ KFs",
                badge = st.vioKfDensity.shortPill.takeIf { !superTightKfOverride } ?: "Super",
                active = kfSpec.isSuperTight || kfSpec.isLaserTightened || st.vioKfDensity != AppSettings.VioKfDensity.NORMAL,
                accent = if (kfSpec.isSuperTight) 0xFFF59E0B.toInt() else 0xFF34D399.toInt(),
                dismissAfter = true,
            ) {
                SettingsActivity.showKfCaptureSheet(this, superTightKfOverride) { clearOverride ->
                    if (clearOverride) superTightKfOverride = false
                    applySettingsLive()
                    syncCleanAutoBoxButton()
                }
            }

            tiles += ToolTile(
                title = "Live Mesh",
                subtitle = "Experimental",
                badge = if (liveMeshOn) "ON" else "OFF",
                active = liveMeshOn,
                accent = 0xFF818CF8.toInt(),
                dismissAfter = true,
            ) {
                if (liveMeshOn) stopLiveMesh() else startLiveMesh()
            }

            tiles += ToolTile(
                title = "Dual Preview",
                subtitle = "Wide + UW feed",
                badge = if (dualCamEnabled) "ON" else "OFF",
                active = dualCamEnabled,
                accent = 0xFF38BDF8.toInt(),
            ) { toggleDualCamPreview() }

            tiles += ToolTile(
                title = "Pro HUD",
                subtitle = "Extra pills & logs",
                badge = if (proHud) "ON" else "OFF",
                active = proHud,
                accent = 0xFFF59E0B.toInt(),
                dismissAfter = true,
            ) {
                val next = !proHud
                prefs().edit().putBoolean("pro_hud_enabled", next).apply()
                applySettingsLive()
                renderWizard()
            }

            tiles += ToolTile(
                title = "VIO Points",
                subtitle = "3D memory overlay",
                badge = if (vioPointsOverlayEnabled) "ON" else "OFF",
                active = vioPointsOverlayEnabled,
                accent = 0xFF2DD4BF.toInt(),
            ) { toggleVioPointsOverlay() }

            tiles += ToolTile(
                title = "ZUPT Drift",
                subtitle = "Hold-still lock",
                badge = if (cachedZuptEnabled) "ON" else "OFF",
                active = cachedZuptEnabled,
                accent = 0xFF34D399.toInt(),
            ) { toggleZuptEnabled() }

            if (!readiness.isCalibStep(wizard.step) && splatSession == null && wizard.step != Step.SPLAT) {
                tiles += ToolTile(
                    title = "AR Scan Overlay",
                    subtitle = "Live scan on camera",
                    badge = if (arScanOverlayEnabled) "ON" else "OFF",
                    active = arScanOverlayEnabled,
                    accent = 0xFF38BDF8.toInt(),
                    dismissAfter = true,
                ) { toggleArScanOverlay() }
            }
            if (photoDir != null || b.fusionPreviewCard.visibility == View.VISIBLE) {
                tiles += ToolTile(
                    title = "3D Preview",
                    subtitle = "Orbit point cloud",
                    badge = if (fusionPreviewExpanded) "FULL" else "3D",
                    active = fusionPreviewExpanded,
                    accent = 0xFF38BDF8.toInt(),
                    dismissAfter = true,
                ) { toggleFusionPreviewExpanded() }
            }
            if (splatSession != null && splatSession?.paused == false && splatLockPhotometryPref()) {
                tiles += ToolTile(
                    title = "Re-meter AE",
                    subtitle = "Lock exposure",
                    badge = "Tap",
                    active = false,
                    accent = 0xFFF59E0B.toInt(),
                    dismissAfter = true,
                ) { remeterActiveSplatPhotometry() }
            }

            val gap = px(8f)
            var idx = 0
            while (idx < tiles.size) {
                val row = LinearLayout(this).apply {
                    orientation = LinearLayout.HORIZONTAL
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply { if (idx > 0) topMargin = gap }
                }
                for (colIdx in 0..1) {
                    val t = tiles.getOrNull(idx + colIdx)
                    if (t == null) {
                        row.addView(View(this).apply {
                            layoutParams = LinearLayout.LayoutParams(0, 1, 1f).apply { marginStart = gap / 2 }
                        })
                        continue
                    }
                    val fillCol = if (t.active) 0xFF172438.toInt() else 0xFF181D29.toInt()
                    val strokeCol = if (t.active) t.accent else 0x1FFFFFFF
                    val card = LinearLayout(this).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        background = rounded(fillCol, strokeCol, r = 14f, sw = if (t.active) 1.3f else 1f)
                        setPadding(px(12f), px(11f), px(11f), px(11f))
                        isClickable = true
                        isFocusable = true
                        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply {
                            if (colIdx == 0) marginEnd = gap / 2 else marginStart = gap / 2
                        }
                        setOnClickListener {
                            t.onClick()
                            if (t.dismissAfter) {
                                dialog.dismiss()
                            } else {
                                populate()
                                renderWizard()
                            }
                        }
                    }
                    val textCol = LinearLayout(this).apply {
                        orientation = LinearLayout.VERTICAL
                        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                    }
                    textCol.addView(TextView(this).apply {
                        text = t.title
                        textSize = 13f
                        setTypeface(null, android.graphics.Typeface.BOLD)
                        setTextColor(Color.WHITE)
                        maxLines = 1
                    })
                    textCol.addView(TextView(this).apply {
                        text = t.subtitle
                        textSize = 11f
                        setTextColor(0xFF94A3B8.toInt())
                        maxLines = 1
                    })
                    val badgeTv = TextView(this).apply {
                        text = t.badge
                        textSize = 11f
                        setTypeface(null, android.graphics.Typeface.BOLD)
                        setTextColor(if (t.active) t.accent else 0xFF94A3B8.toInt())
                        setPadding(px(6f), px(2f), 0, px(2f))
                    }
                    card.addView(textCol)
                    card.addView(badgeTv)
                    row.addView(card)
                }
                gridContainer.addView(row)
                idx += 2
            }

            val clipTxt = if (st.laserMaxDepthCm < 110) "Wall Clip: ≤ ${st.laserMaxDepthCm} cm" else "Wall Clip: Full range"
            footerContainer.addView(TextView(this).apply {
                text = clipTxt
                textSize = 12f
                setTextColor(0xFF94A3B8.toInt())
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                setOnClickListener {
                    dialog.dismiss()
                    showRangeDialog()
                }
            })
            footerContainer.addView(TextView(this).apply {
                text = "Calibration Hub ▸"
                textSize = 12.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFF38BDF8.toInt())
                setOnClickListener {
                    dialog.dismiss()
                    startActivity(Intent(this@MainActivity, CalibrationActivity::class.java))
                }
            })
        }

        populate()
        dialog.setContentView(root)
        dialog.show()
        // Transparent outer bottom-sheet container so our 24dp top rounded corners render cleanly.
        (root.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
    }

    private fun initDualCamAndHudUi() {
        dualCamEnabled = prefs().getBoolean(PREF_DUAL_CAM_PREVIEW, false)
        hudCompact = prefs().getBoolean(PREF_HUD_COMPACT, true)
        arScanOverlayEnabled = prefs().getBoolean(PREF_AR_SCAN_OVERLAY, true)
        uwPreviewRenderer.onFrameRendered = { bmp, stats ->
            onUwPreviewFrame(bmp, stats)
        }
        b.dualCamButton.setOnClickListener { toggleDualCamPreview() }
        b.torchButton.setOnClickListener { toggleTorch() }
        b.cleanDistPill.setOnClickListener { showRangeDialog() }
        b.cleanTorchBtn.setOnClickListener { toggleTorch() }
        b.cleanLibraryBtn.setOnClickListener { openScansLibrary() }
        b.cleanSettingsBtn.setOnClickListener { startActivity(Intent(this, SettingsActivity::class.java)) }
        b.cleanUsbLaserPill.setOnClickListener { onLaserSwitchTapped() }
        b.cleanUsbLaserPill.setOnLongClickListener {
            b.usbLaserButton.performLongClick()
            true
        }
        b.cleanSubLaserOnly.setOnClickListener {
            if (preScanVioActive || vio?.tracking == true) showPreScanVioDialog()
        }
        b.cleanSubMapPhotos.setOnClickListener { onPreScanVioButtonClick() }
        b.cleanMappingStatusPill.setOnClickListener { onPreScanVioButtonClick() }
        b.cleanMappingActionChip.setOnClickListener { onPreScanVioButtonClick() }
        b.cleanMappingStatusPill.setOnLongClickListener { showPreScanVioDialog(); true }
        b.cleanMappingActionChip.setOnLongClickListener { showPreScanVioDialog(); true }
        b.cleanSplatInfoPill.setOnClickListener { showSplatCaptureSetupDialog() }
        b.cleanScansBtn.setOnClickListener { openScansLibrary() }
        b.cleanToolsBtn.setOnClickListener { showQuickToolsDialog() }
        b.cleanAutoBoxPill.setOnClickListener { onAutoBoxPressed() }
        b.cleanFocusPill.setOnClickListener { showRangeDialog() }
        b.cleanArOverlayPill.setOnClickListener { toggleArScanOverlay() }
        b.cleanKfTightPill.setOnClickListener { onKfTightPillTapped() }
        b.cleanKfTightPill.setOnLongClickListener {
            SettingsActivity.showKfCaptureSheet(this, superTightKfOverride) { clearOverride ->
                if (clearOverride) superTightKfOverride = false
                applySettingsLive()
                syncCleanAutoBoxButton()
            }
            true
        }
        b.topStatsAndStatusStack.addOnLayoutChangeListener { _, _, top, _, bottom, _, oldTop, _, oldBottom ->
            if ((bottom - top) != (oldBottom - oldTop) && b.fusionPreviewCard.visibility == View.VISIBLE) {
                applyFusionPreviewLayout()
            }
        }
        val syncArBoundsListener = View.OnLayoutChangeListener { _, l, t, r, bot, ol, ot, or_, ob ->
            if ((l != ol || t != ot || r != or_ || bot != ob) &&
                b.fusionPreviewCard.visibility == View.VISIBLE &&
                resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY
            ) {
                applyFusionPreviewLayout()
            }
        }
        b.previewFrame.addOnLayoutChangeListener(syncArBoundsListener)
        b.cameraSplitContainer.addOnLayoutChangeListener(syncArBoundsListener)
        b.cleanShutterBtn.setOnClickListener {
            if (wizard.step == Step.SPLAT) toggleSplatCapture() else toggleScan(laserOnly = true)
        }
        b.cleanDiscardBtn.setOnClickListener {
            if (wizard.step == Step.SPLAT) discardSplatScan() else discardScan()
        }
        b.cleanFinishBtn.setOnClickListener {
            if (wizard.step == Step.SPLAT) finishSplatScan() else finishLaserOnlyScan()
        }
        b.cleanSnapBtn.setOnClickListener { snapSplatPhoto() }
        b.cleanPauseBtn.setOnClickListener {
            if (wizard.step == Step.SPLAT) toggleSplatCapture() else toggleScan(laserOnly = true)
        }
        b.cleanModeCalib.setOnClickListener { openStep(Step.CALIBRATE) }
        b.cleanModeScan.setOnClickListener { openStep(Step.FUSION) }
        b.cleanModeSplat.setOnClickListener { openStep(Step.SPLAT) }
        b.cleanCalibHubLink.setOnClickListener { startActivity(Intent(this, CalibrationActivity::class.java)) }
        b.cleanCalibFocusRow.setOnClickListener { showRangeDialog() }
        val reopenBaselineJumpIfPending = View.OnClickListener {
            val w = processor.pendingBaselineJumpWarning
            val prior = processor.priorGoodAutoPlane
            val cand = processor.pendingBaselineJumpPlane
            if (w != null && prior != null && cand != null) {
                showBaselineJumpWarningDialog(w, prior, cand)
            }
        }
        b.cleanCalibPlaneTitle.setOnClickListener(reopenBaselineJumpIfPending)
        b.cleanCalibPlaneVal.setOnClickListener(reopenBaselineJumpIfPending)
        b.cleanCalibBoardFree.setOnClickListener {
            if (!focusCurveActive && !fullRigCalibActive) {
                AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_FREE)
                settings = AppSettings.load(this)
                syncTrackRoiQuotaToPipeline()
                if (calibActive) processor.command(Cmd.CALIB_STOP)
                if (planeActive) processor.command(Cmd.PLANE_STOP)
                syncSplatCameraMode()
                renderWizard()
            }
        }
        b.cleanCalibBoardGuided.setOnClickListener {
            if (!focusCurveActive && !fullRigCalibActive) {
                confirmLeaveWithUnsavedPlane {
                    if (planeRefitMarksRequested) {
                        cancelBoardFreePlaneRefit(showToast = false)
                    } else {
                        planeRefitMarksRequested = false
                        stopVioAfterFinishedScan()
                    }
                    AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
                    settings = AppSettings.load(this)
                    syncTrackRoiQuotaToPipeline()
                    syncSplatCameraMode()
                    renderWizard()
                }
            }
        }
        listOf(b.cleanCalibAct1, b.cleanCalibAct2, b.cleanCalibAct3, b.cleanCalibAct4).forEachIndexed { i, tv ->
            tv.setOnClickListener { onAction(i) }
        }
        b.donePrimaryBtn.setOnClickListener { donePrimaryAction?.invoke() }
        listOf(b.doneSecBtn1, b.doneSecBtn2, b.doneSecBtn3).forEachIndexed { i, tv ->
            tv.setOnClickListener { doneSecActions[i]?.invoke() }
        }
        b.topDistPill.setOnClickListener { showRangeDialog() }
        b.fusionPreScanStatusPill.setOnClickListener { onPreScanVioButtonClick() }
        b.fusionPreScanActionPill.setOnClickListener { onPreScanVioButtonClick() }
        b.fusionPreScanStatusPill.setOnLongClickListener {
            showPreScanVioDialog()
            true
        }
        b.fusionPreScanActionPill.setOnLongClickListener {
            showPreScanVioDialog()
            true
        }
        syncTorchUi()
        b.uwPreviewFrame.setOnClickListener {
            val st = lastUwPreviewStats
            val expMs = camera.uwExposureNs / 1e6
            val iso = camera.uwIso
            val expPart = buildString {
                if (expMs > 0.01) append("%.1fms ".format(Locale.US, expMs))
                if (iso > 0) append("ISO $iso")
            }.trim()
            val msg = if (st != null) {
                val grade = when {
                    st.isDark -> "DARK"
                    st.isDim -> "DIM"
                    st.isOverexposed -> "BRIGHT"
                    else -> "OK"
                }
                "UW $grade · mean Y=${st.meanLuma}/255 · ${st.darkPct}% dark" +
                    if (expPart.isNotEmpty()) " · $expPart" else ""
            } else {
                "Waiting for Ultrawide camera frames…"
            }
            showToast(msg, Toast.LENGTH_SHORT)
        }
        b.hudToggleButton.setOnClickListener { toggleHudCompact(userInitiated = true) }
        b.hud.setOnClickListener { toggleHudCompact(userInitiated = true) }
        gpuMaxLockEnabled = prefs().getBoolean(PREF_GPU_MAX_LOCK, RootGpuClockLocker.DEFAULT_ENABLED)
        b.gpuClockButton.setOnClickListener { toggleGpuClockLock() }
        syncGpuClockButtonUi(gpuClockLocker.snapshot)
        syncHudCompactUi()
        syncDualCamUi(forceRefit = false)
        applyCleanChromeVisibility()
    }

    private data class GpuPillStyle(val label: String, val fill: Int, val stroke: Int, val text: Int)

    private fun syncGpuClockLock(forceRetry: Boolean = false) {
        if (!::processor.isInitialized) return
        val shouldLock = RootGpuClockLocker.shouldLockGpuClock(
            enabled = gpuMaxLockEnabled,
            resumed = viewfinderFreeze.activityResumed,
            viewfinderFrozen = viewfinderFreeze.isFrozen,
            recordingActive = processor.recordingActive,
            planeRefitActive = processor.showPlaneRefitMarks,
            laserActive = laserEnabled() && !shouldSuppressLaser(),
            vioTrackingActive = vio?.tracking == true,
        )
        if (shouldLock) {
            gpuClockLocker.acquire(forceRetry = forceRetry)
        } else {
            gpuClockLocker.release(shutdown = false)
        }
        syncGpuClockButtonUi(gpuClockLocker.snapshot)
    }

    private fun toggleGpuClockLock() {
        val next = !gpuMaxLockEnabled
        gpuMaxLockEnabled = next
        prefs().edit().putBoolean(PREF_GPU_MAX_LOCK, next).apply()
        syncGpuClockLock(forceRetry = next)
        showToast(
            if (next) "Root GPU max-MHz lock ON during scanning"
            else "Root GPU max-MHz lock OFF (stock governor)",
            Toast.LENGTH_SHORT,
        )
    }

    private fun syncGpuClockButtonUi(snap: RootGpuClockLocker.Snapshot = gpuClockLocker.snapshot) {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        val style = when {
            !gpuMaxLockEnabled ->
                GpuPillStyle("GPU: AUTO", 0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFCBD5E1.toInt())
            snap.status == RootGpuClockLocker.Status.LOCKED ->
                GpuPillStyle("GPU: ${snap.lockedMhz}M", 0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt())
            snap.status == RootGpuClockLocker.Status.LOCKING ->
                GpuPillStyle("GPU: …", 0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt())
            snap.status == RootGpuClockLocker.Status.DENIED ->
                GpuPillStyle("GPU: NO-SU", 0xCC451A1A.toInt(), 0xFFF87171.toInt(), 0xFFFECACA.toInt())
            snap.status == RootGpuClockLocker.Status.OFF ->
                GpuPillStyle("GPU: SCAN", 0xCC1E293B.toInt(), 0xFF38BDF8.toInt(), 0xFFBAE6FD.toInt())
            else ->
                GpuPillStyle("GPU: AUTO", 0xCC1E293B.toInt(), 0xFF475569.toInt(), 0xFF94A3B8.toInt())
        }
        b.gpuClockButton.text = style.label
        b.gpuClockButton.setTextColor(style.text)
        b.gpuClockButton.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            setColor(style.fill)
            setStroke((1.2f * dp).toInt().coerceAtLeast(1), style.stroke)
        }
    }

    private fun toggleTorch() {
        val next = !torchEnabled
        if (next && cameraStarted && !camera.activeDeviceHasFlash && info?.hasFlash == false) {
            showToast("No rear flash available on this camera", Toast.LENGTH_SHORT)
            return
        }
        torchEnabled = next
        camera.setTorchEnabled(next)
        syncTorchUi()
    }

    private fun syncTorchUi() {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        val on = torchEnabled
        b.torchButton.text = if (on) "TORCH: ON" else "TORCH: OFF"
        b.torchButton.setTextColor(if (on) 0xFFFEF3C7.toInt() else 0xFFCBD5E1.toInt())
        b.torchButton.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            if (on) {
                setColor(0xCC78350F.toInt())
                setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFFFBBF24.toInt())
            } else {
                setColor(0xCC1E293B.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF475569.toInt())
            }
        }
        b.cleanTorchBtn.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.OVAL
            if (on) {
                setColor(0xD978350F.toInt())
                setStroke((1.5f * dp).toInt().coerceAtLeast(1), 0xFFFBBF24.toInt())
            } else {
                setColor(0xA6111622.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0x2EFFFFFF)
            }
        }
        b.cleanTorchBtn.setColorFilter(if (on) 0xFFFEF3C7.toInt() else 0xFFE2E8F0.toInt())
    }

    private fun toggleDualCamPreview() {
        if (!dualCamEnabled && cameraStarted && stereoRig == null) {
            showToast("Dual camera view requires a Wide + Ultrawide stereo rig", Toast.LENGTH_SHORT)
            return
        }
        val next = !dualCamEnabled
        dualCamEnabled = next
        prefs().edit().putBoolean(PREF_DUAL_CAM_PREVIEW, next).apply()
        if (next) {
            // On narrow tall screens (e.g. Fold5 cover screen), compact the HUD bar automatically
            // so stacked Wide + UW streams get maximum height; user can expand HUD anytime.
            val stageW = b.previewStage.width
            val stageH = b.previewStage.height
            if (stageW > 0 && stageH > stageW * 1.15f && !hudCompact) {
                autoCompactedHudForDual = true
                hudCompact = true
                syncHudCompactUi()
            }
        } else if (autoCompactedHudForDual) {
            autoCompactedHudForDual = false
            hudCompact = false
            syncHudCompactUi()
        }
        syncDualCamUi(forceRefit = true)
        if (next && cameraStarted && stereoRig != null && !stereoUwYuvActive) {
            camera.close()
            cameraStarted = false
            startCamera()
        }
    }

    private fun toggleHudCompact(userInitiated: Boolean) {
        if (userInitiated) autoCompactedHudForDual = false
        hudCompact = !hudCompact
        prefs().edit().putBoolean(PREF_HUD_COMPACT, hudCompact).apply()
        syncHudCompactUi()
        renderHud()
        b.previewStage.post { fitPreviewToScreen(force = true) }
    }

    private fun syncHudCompactUi() {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        b.hud.maxLines = if (hudCompact) 1 else 10
        b.hudToggleButton.text = if (hudCompact) "HUD+" else "HUD−"
        b.hudToggleButton.setTextColor(if (hudCompact) 0xFF94A3B8.toInt() else 0xFFE0F2FE.toInt())
        b.hudToggleButton.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            if (hudCompact) {
                setColor(0xCC1E293B.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF475569.toInt())
            } else {
                setColor(0xCC0C4A6E.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
            }
        }
    }

    private fun syncDualCamUi(forceRefit: Boolean = false) {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        val on = dualCamEnabled
        b.dualCamButton.text = if (on) "DUAL: ON" else "DUAL: OFF"
        b.dualCamButton.setTextColor(if (on) 0xFFE0F7FA.toInt() else 0xFFCBD5E1.toInt())
        b.dualCamButton.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            if (on) {
                setColor(0xCC0E4F5C.toInt())
                setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFF22D3EE.toInt())
            } else {
                setColor(0xCC1E293B.toInt())
                setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
            }
        }
        b.uwPreviewFrame.visibility = if (on) View.VISIBLE else View.GONE
        b.wideStreamBadge.visibility = if (on) View.VISIBLE else View.GONE
        if (on) {
            val uwRot = stereoRig?.uwInfo?.sensorOrientation ?: info?.sensorOrientation ?: 90
            uwPreviewRenderer.sensorOrientationDeg = uwRot
            uwPreviewRenderer.enabled = true
            if (::processor.isInitialized) {
                processor.uwPreviewHook = { uw -> uwPreviewRenderer.submitFrame(uw) }
                processor.latestUwFrame?.let { uwPreviewRenderer.submitFrame(it) }
            }
            if (lastUwPreviewStats == null) {
                b.uwPreviewWaitText.visibility = View.VISIBLE
                b.uwPreviewWaitText.text = if (cameraStarted && stereoRig == null) {
                    "No Ultrawide stereo rig"
                } else {
                    "Waiting for UW stream…"
                }
                applyUwFrameBorder(0xFF38BDF8.toInt())
            }
        } else {
            uwPreviewRenderer.enabled = false
            if (::processor.isInitialized) processor.uwPreviewHook = null
            lastUwPreviewStats = null
            b.uwPreviewImage.setImageDrawable(null)
            b.uwPreviewWaitText.visibility = View.VISIBLE
            b.uwPreviewWaitText.text = "Waiting for UW stream…"
        }
        if (forceRefit) {
            b.previewStage.post { fitPreviewToScreen(force = true) }
        }
    }

    private fun applyUwFrameBorder(strokeColor: Int) {
        if (lastUwBorderColor == strokeColor) return
        lastUwBorderColor = strokeColor
        val dp = resources.displayMetrics.density
        b.uwPreviewFrame.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            setColor(0xFF05070B.toInt())
            setStroke((1.5f * dp).toInt().coerceAtLeast(1), strokeColor)
        }
    }

    private fun formatExposureIso(expNs: Long, iso: Int): String {
        val parts = ArrayList<String>(2)
        if (expNs > 0L) parts.add("%.1fms".format(Locale.US, expNs / 1e6))
        if (iso > 0) parts.add("ISO$iso")
        return parts.joinToString(" ")
    }

    private fun onUwPreviewFrame(bmp: Bitmap, stats: UwLivePreviewRenderer.FrameStats) {
        if (!dualCamEnabled || isFinishing || isDestroyed || !::b.isInitialized) return
        lastUwPreviewStats = stats
        b.uwPreviewImage.setImageBitmap(bmp)
        if (b.uwPreviewWaitText.visibility != View.GONE) {
            b.uwPreviewWaitText.visibility = View.GONE
        }
        val uwExp = formatExposureIso(camera.uwExposureNs, camera.uwIso)
        val wideExp = formatExposureIso(camera.wideExposureNs, camera.wideIso)
        b.wideStreamBadge.setIfChanged(if (wideExp.isNotEmpty()) "WIDE · $wideExp" else "WIDE")

        val (prefix, textColor, borderColor) = when {
            stats.isDark -> Triple("UW DARK · Y=${stats.meanLuma} (${stats.darkPct}%)", 0xFFFCA5A5.toInt(), 0xFFEF4444.toInt())
            stats.isDim -> Triple("UW DIM · Y=${stats.meanLuma}", 0xFFFDE68A.toInt(), 0xFFF59E0B.toInt())
            stats.isOverexposed -> Triple("UW BRIGHT · Y=${stats.meanLuma}", 0xFFFEF08A.toInt(), 0xFFFACC15.toInt())
            else -> Triple("UW · Y=${stats.meanLuma}", 0xFFA7F3D0.toInt(), 0xFF38BDF8.toInt())
        }
        val uwLabel = if (uwExp.isNotEmpty()) "$prefix · $uwExp" else prefix
        b.uwStreamBadge.setIfChanged(uwLabel)
        b.uwStreamBadge.setTextColor(textColor)
        applyUwFrameBorder(borderColor)
    }

    override fun onResume() {
        super.onResume()
        viewfinderFreeze.onResume()
        if (!::processor.isInitialized) return
        settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
        if (!focusCurveActive && !fullRigCalibActive) {
            runCatching {
                val f = File(filesDir, "live_intrinsics.json")
                if (f.isFile) {
                    val d = JSONObject(f.readText()).optDouble("focus_diopters", Double.NaN)
                    if (d.isFinite() && d > 0.01) {
                        kFocusDiopters = d
                        processor.refFocusDiopters = d.toFloat()
                    }
                }
            }
            processor.reloadFocusIntrinsicsModel()
            stereoRig = stereoRig?.withCalibratedUwIntrinsics(filesDir)
            processor.stereoRig = stereoRig
        }
        b.liveMeshView.onResume()
        b.fusionPreviewView.onResume()
        usbLaserSwitch?.refreshDevices(autoPromptPermission = false)
        val zuptCfg = ZuptCalibration.load(filesDir)
        syncZuptToggleUi(zuptCfg)
        vio?.applyZuptConfig(zuptCfg)
        syncHudCompactUi()
        syncDualCamUi(forceRefit = false)
        val prefGpuLock = prefs().getBoolean(PREF_GPU_MAX_LOCK, RootGpuClockLocker.DEFAULT_ENABLED)
        gpuMaxLockEnabled = prefGpuLock
        syncGpuClockLock()
        applyCleanChromeVisibility()
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            askCamera.launch(Manifest.permission.CAMERA)
        } else if (viewfinderFreeze.canStartCamera()) {
            startCamera()
        } else {
            b.hud.text = VIEWFINDER_FROZEN_HUD
        }
    }

    override fun onPause() {
        viewfinderFreeze.onPause()
        if (!::processor.isInitialized) {
            super.onPause()
            return
        }
        if (scanOn || rangePausedByApp || processor.recordingActive) {
            userPausedScan = true
            rangePausedByApp = false
            processor.recordingActive = false
            processor.command(Cmd.SCAN_STOP)
            scanOn = false
        }
        // the scan session stays open and carries on after the resume (unless the
        // settings change the board or the camera); its cloud goes to disk now,
        // in case the process does not come back
        if (photoDir != null) processor.command(Cmd.CHECKPOINT)
        cancelPendingAutoBox(updateUi = false)
        if (captureActive) cancelCapture()
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
        registerStillSensor(false)
        stopTrackerRecorder()
        uwPreviewRenderer.enabled = false
        processor.uwPreviewHook = null
        camera.close()
        cameraStarted = false
        stereoUwYuvActive = false
        // Do not carry a stale VIO across a pause: the IMU would integrate the whole background gap
        // into the next frame. Tear it down; onResume creates a fresh one.
        if (liveMesh.active) stopLiveMesh()
        splatSession?.let {
            it.paused = true
            it.onStillFailed()
        }
        fusionStillSession?.let {
            it.paused = true
            it.onStillFailed()
        }
        preScanVioActive = false
        processor.preScanVioActive = false
        clearPreScanPhotos(deleteFiles = true)
        clearActiveSplatCapturePipeline()
        b.liveMeshView.onPause()
        b.fusionPreviewView.onPause()
        usbLaserSwitch?.ensureOff()
        gpuClockLocker.release(shutdown = false)
        stopVio()
        pendingScanStart = false
        super.onPause()
    }

    override fun onDestroy() {
        vioTuneTicker?.let { main.removeCallbacks(it) }
        vioTuneTicker = null
        runCatching { vioTuneDialog?.dismiss() }
        vioTuneDialog = null
        zuptCalibTicker?.let { main.removeCallbacks(it) }
        zuptCalibTicker = null
        imuTrustCalibTicker?.let { main.removeCallbacks(it) }
        imuTrustCalibTicker = null
        zuptGtSampleHook = null
        vio?.cancelZuptAutoTune()
        runCatching { zuptCalibDialog?.dismiss() }
        zuptCalibDialog = null
        runCatching { imuTrustCalibDialog?.dismiss() }
        imuTrustCalibDialog = null
        usbLaserSwitch?.release()
        usbLaserSwitch = null
        gpuClockLocker.releaseBlocking()
        main.removeCallbacksAndMessages(null)
        if (focusCurveActive) {
            restoreFocusCurveBackupIfNeeded()
            focusCurveActive = false
        }
        if (::fullRigCalib.isInitialized) {
            fullRigCalib.release()
        }
        if (!::processor.isInitialized) {
            super.onDestroy()
            return
        }
        cancelPendingAutoBox(updateUi = false)
        processor.rigCalibFrameHook = null
        b.overlay.domeGuide = null
        b.overlay.splatDomeGuide = null
        b.overlay.rigDualPreview = null
        processor.liveMeshListener = null
        processor.fusionPreviewListener = null
        processor.uwPreviewHook = null
        uwPreviewRenderer.release()
        processor.splatAutoCaptureHook = null
        processor.splatLiveImageHook = null
        splatLuckyBurst.cancel()
        splatLuckyExecutor.shutdownNow()
        processor.tagTracker = null
        processor.stereoDepthEngine = null
        b.overlay.tagTracker = null
        b.overlay.targetTracker = null
        b.overlay.vioSurfaceCalibrator = null
        b.overlay.showPlaneRefitMarks = false
        b.overlay.vioMemoryOverlay = null
        b.overlay.showVioMemoryPoints = false
        processor.showVioMemoryPoints = false
        processor.preScanVioActive = false
        preScanVioActive = false
        clearPreScanPhotos(deleteFiles = true)
        activeFusionPhotos?.let { af ->
            discardedSessionDirs.add(af.sessionDir.absolutePath)
            runCatching { af.sessionDir.deleteRecursively() }
            activeFusionPhotos = null
        }
        b.overlay.laserAfTracker = null
        b.overlay.liveLaserDriftMonitor = null
        processor.liveLaserDriftMonitor.reset()
        b.overlay.showLaserAfCrosshair = false
        b.overlay.showLaserStraightness = false
        b.overlay.onPreviewTap = null
        b.overlay.onAutoBoxMaskTap = null
        b.overlay.autoBoxMaskOverlay = null
        b.overlay.autoBoxTapModeActive = false
        b.overlay.autoBoxPromptText = null
        b.overlay.onPreviewDoubleTap = null
        b.overlay.onPreviewPinchScale = null
        b.overlay.onGizmoAxisDrag = null
        b.overlay.onGizmoAxisResize = null
        b.overlay.onTrackRoiLiveChanged = null
        b.overlay.onTrackRoiCommit = null
        VioRunner.clearNativeUserTrackRoi()
        baselineJumpDialog?.dismiss()
        baselineJumpDialog = null
        processor.targetUpdateListener = null
        processor.targetLockListener = null
        processor.vioRebootListener = null
        processor.baselineJumpListener = null
        processor.liveLaserAfListener = null
        processor.boxAfListener = null
        processor.focusSweepListener = null
        processor.actualFocusDioptersProvider = null
        processor.pendingAutoBoxCapture = null
        autoBoxExecutor.shutdownNow()
        AutoBoxMasker.unregisterOwnerAsync()
        stereoDepth.release()
        liveMesh.release()
        tagTracker.release()
        stopVio()
        camera.quit()
        processor.release()
        main.removeCallbacksAndMessages(null)
        super.onDestroy()
    }

    /** Session toggle for the on-screen Super-Tight (4 mm / 1.0° / 100 ms) keyframe capture pill. */
    private var superTightKfOverride: Boolean = false

    private fun onKfTightPillTapped() {
        val st = settings ?: AppSettings.load(this)
        val currentlySuper = superTightKfOverride || st.vioKfDensity == AppSettings.VioKfDensity.SUPER_TIGHT
        if (currentlySuper) {
            superTightKfOverride = false
            if (st.vioKfDensity == AppSettings.VioKfDensity.SUPER_TIGHT) {
                AppSettings.saveVioKfDensity(this, AppSettings.VioKfDensity.AUTO_LASER)
                settings = AppSettings.load(this)
            }
            val updated = settings ?: AppSettings.load(this)
            syncVioKeyframeSpacing(st = updated)
            val spec = updated.resolveActiveKfSpacing(!shouldSuppressLaser(), superTightKfOverride)
            val msg = "Keyframe capture: ${spec.activeLabel}"
            status(msg)
            showToast(msg, Toast.LENGTH_SHORT)
        } else {
            superTightKfOverride = true
            syncVioKeyframeSpacing(st = st)
            val msg = "🎯 Super-Tight KFs ON (4 mm / 1.0° · unlimited KFs)"
            status(msg)
            showToast(msg, Toast.LENGTH_SHORT)
        }
    }

    /**
     * Pushes resolved VIO keyframe spacing (`distMm`, `angleDeg`, `heartbeatSec`) into live C++
     * `VioLoopCloser` (and `g_default_kf_*` for upcoming VIO sessions) and updates `cleanKfTightPill`.
     */
    private fun syncVioKeyframeSpacing(
        v: VioRunner? = vio,
        st: AppSettings = settings ?: AppSettings.load(this),
    ) {
        val laserActive = !shouldSuppressLaser()
        val spec = st.resolveActiveKfSpacing(
            laserActive = laserActive,
            superTightOverride = superTightKfOverride,
        )
        if (v != null) {
            v.setKeyframeSpacing(spec.distMm, spec.angleDeg, spec.heartbeatSec)
        } else if (NativeLib.hasSuperVins) {
            runCatching {
                NativeLib.nativeVioSetKeyframeSpacing(0L, spec.distMm, spec.angleDeg, spec.heartbeatSec)
            }
        }
        if (!::b.isInitialized) return
        val showKfPill = !proHud && useCleanCameraDock() &&
            !(::liveMesh.isInitialized && liveMesh.active) && !fusionPreviewExpanded &&
            wizard.step != Step.DONE
        b.cleanKfTightPill.visibility = if (showKfPill) View.VISIBLE else View.GONE
        if (!showKfPill) return
        b.cleanKfTightPill.setIfChanged(spec.pillText)
        val dp = resources.displayMetrics.density
        val (fillColor, strokeColor, strokeDp, txtColor) = when {
            spec.isSuperTight ->
                QuadColor(0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 1.3f, 0xFFFDE68A.toInt())
            spec.isLaserTightened ->
                QuadColor(0xCC064E3B.toInt(), 0xFF34D399.toInt(), 1.2f, 0xFFA7F3D0.toInt())
            st.vioKfDensity == AppSettings.VioKfDensity.TIGHT ->
                QuadColor(0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 1.1f, 0xFFBAE6FD.toInt())
            st.vioKfDensity == AppSettings.VioKfDensity.CUSTOM ->
                QuadColor(0xCC1E1B4B.toInt(), 0xFF818CF8.toInt(), 1.1f, 0xFFC7D2FE.toInt())
            else ->
                QuadColor(0xA6111622.toInt(), 0x2EFFFFFF, 1.0f, 0xFFCBD5E1.toInt())
        }
        b.cleanKfTightPill.setTextColor(txtColor)
        b.cleanKfTightPill.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 999f * dp
            setColor(fillColor)
            setStroke((strokeDp * dp).toInt().coerceAtLeast(1), strokeColor)
        }
    }

    private data class QuadColor(val fill: Int, val stroke: Int, val strokeDp: Float, val text: Int)

    /**
     * Keeps VIO LightGlue Virtual-Anchor Loop Closure disabled whenever 12 mm TagTracker is
     * active (`VIO_PLUS_TAGS` or `TAGS_ONLY`).
     */
    private fun syncVioLoopClosureForTagMode(
        v: VioRunner? = vio,
        st: AppSettings = settings ?: AppSettings.load(this),
    ) {
        val wantLoop = st.vioLoopClosure &&
            (!::tagTracker.isInitialized || tagTracker.mode == TagTracker.Mode.OFF)
        v?.setTargetVioHz(st.vioTargetHz)
        v?.setLoopClosureEnabled(wantLoop)
        v?.applyImuAndLaserTrust(st)
        v?.setGpuLaserOffload(st.laserGpuAccel)
        syncVioKeyframeSpacing(v, st)
    }

    private fun computeCalibFilesStamp(): Long {
        val vioDir = File(filesDir, "openvins-config")
        var h = 1125899906842597L
        val files = arrayOf(
            File(filesDir, "live_intrinsics.json"),
            File(filesDir, "live_intrinsics_uw.json"),
            File(filesDir, "stereo_extrinsics.json"),
            File(filesDir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE),
            File(vioDir, "kalibr_imucam_chain_stereo.yaml"),
            File(vioDir, "kalibr_imucam_chain.yaml"),
            File(vioDir, "kalibr_imucam_chain_uw.yaml"),
            File(vioDir, "kalibr_imu_chain.yaml"),
        )
        for (f in files) {
            val mt = if (f.isFile) f.lastModified() else 0L
            val len = if (f.isFile) f.length() else 0L
            h = (h * 31L) xor mt
            h = (h * 31L) xor len
        }
        return h
    }

    /** Start the marker-free pose source on the processing thread (also registers IMU there). */
    private fun ensureVio(onReady: (() -> Unit)? = null) {
        val st = settings ?: AppSettings.load(this)
        val rig = if (st.stereoRigEnabled) stereoRig else null
        val wantUwCam = if (rig != null && st.stereoUwVio) {
            rig.uwInfo.guess?.let {
                StereoVioCamera(
                    it,
                    rig.tUwFromWide,
                    rig.tWideFromUw,
                    uwCameraId = rig.uwPhysicalId,
                    pairKey = rig.pairKey,
                    factoryBaselineMeters = rig.factoryBaselineMeters,
                    userBaselineOverrideMm = rig.userBaselineOverrideMm,
                )
            }
        } else null
        val wantStereoVio = if (rig != null && st.stereoSuperVins) rig else null
        val wantPyrW = VioRunner.resolveStereoPyrDims(wantStereoVio?.uwAnalysisSize?.width ?: 0).first
        val wantWideCrop = camera.wideStreamCrop
        val wantUwCrop = camera.uwStreamCrop
        val wantLogicalSync = camera.logicalHardwareSyncActive
        val wantCalibStamp = computeCalibFilesStamp()
        val existing = vio
        if (existing != null && !existing.released &&
            vioCalibStamp == wantCalibStamp &&
            ((existing.stereoVioCamera != null) == (wantUwCam != null)) &&
            (existing.stereoVioCamera?.uwCameraId == wantUwCam?.uwCameraId) &&
            (existing.stereoVioCamera?.pairKey == wantUwCam?.pairKey) &&
            (kotlin.math.abs((existing.stereoVioCamera?.factoryBaselineMeters ?: 0.0) - (wantUwCam?.factoryBaselineMeters ?: 0.0)) < 1e-6) &&
            (existing.stereoSuperVinsRig?.pairKey == wantStereoVio?.pairKey) &&
            (kotlin.math.abs((existing.stereoSuperVinsRig?.protectedBaselineMeters ?: 0.0) - (wantStereoVio?.protectedBaselineMeters ?: 0.0)) < 1e-6) &&
            (existing.stereoPyrW == wantPyrW) &&
            VioRunner.cropsEquivalent(existing.wideStreamCrop, wantWideCrop) &&
            VioRunner.cropsEquivalent(existing.uwStreamCrop, wantUwCrop) &&
            (existing.logicalHardwareSync == wantLogicalSync)
        ) {
            syncVioLoopClosureForTagMode(existing, st)
            onReady?.invoke()
            return
        }
        if (existing != null && !existing.released) {
            stopVio()
        }
        val gen = ++vioStartGen
        vioStarting = true
        vioStartingPyrW = wantPyrW
        vioStartingWideCrop = wantWideCrop
        vioStartingUwCrop = wantUwCrop
        vioStartingLogicalSync = wantLogicalSync
        if (stepViews.isNotEmpty() && settings != null) {
            main.post {
                if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
            }
        }
        processor.handler.post {
            if (gen != vioStartGen || isFinishing || isDestroyed) {
                return@post
            }
            val cur = vio
            if (cur != null && !cur.released &&
                vioCalibStamp == wantCalibStamp &&
                ((cur.stereoVioCamera != null) == (wantUwCam != null)) &&
                (cur.stereoVioCamera?.uwCameraId == wantUwCam?.uwCameraId) &&
                (cur.stereoVioCamera?.pairKey == wantUwCam?.pairKey) &&
                (cur.stereoSuperVinsRig?.pairKey == wantStereoVio?.pairKey) &&
                (cur.stereoPyrW == wantPyrW) &&
                VioRunner.cropsEquivalent(cur.wideStreamCrop, wantWideCrop) &&
                VioRunner.cropsEquivalent(cur.uwStreamCrop, wantUwCrop) &&
                (cur.logicalHardwareSync == wantLogicalSync)
            ) {
                cur.setCalibrationRaCoActive(processor.showPlaneRefitMarks)
                syncVioLoopClosureForTagMode(cur, st)
                main.post {
                    if (gen == vioStartGen) {
                        vioStarting = false
                        vioStartingPyrW = 0
                    }
                    if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
                    onReady?.invoke()
                }
                return@post
            }
            try {
                val v = VioRunner(
                    this,
                    stereoVioCamera = wantUwCam,
                    stereoSuperVinsRig = wantStereoVio,
                    wideStreamCrop = wantWideCrop,
                    uwStreamCrop = wantUwCrop,
                    logicalHardwareSync = wantLogicalSync,
                )
                v.setTargetVioHz(st.vioTargetHz)
                v.setGpuLaserOffload(st.laserGpuAccel)
                v.setCalibrationRaCoActive(processor.showPlaneRefitMarks)
                // Temporarily unpin es-proc from BIG_LASER {cpu3,4} during VIO startup so TFLite/QNN/
                // XNNPACK worker pools spawned during model init do not inherit the laser core mask.
                if (NativeLib.hasSuperVins) runCatching { NativeLib.nativeUnpinCurrentThread("es-proc-vio-init") }
                try {
                    v.start(processor.handler)
                } finally {
                    if (NativeLib.hasSuperVins) runCatching { NativeLib.nativePinCurrentThreadToBig("es-proc") }
                }
                // Re-check generation after blocking native startup so an interleaved stopVio()/onPause()
                // or newer ensureVio() never leaves an orphaned VioRunner published or leaking sensors.
                if (gen != vioStartGen || isFinishing || isDestroyed) {
                    v.release()
                    return@post
                }
                v.applyZuptConfig(ZuptCalibration.load(filesDir))
                syncVioLoopClosureForTagMode(v, st)
                vioCalibStamp = wantCalibStamp
                vio = v
                processor.vio = v
                b.overlay.vio = v
                v.setUserTrackRoiWideNorm(0f, 0f, 0f, 0f, null, active = false)
                v.setObjectScanBox(
                    processor.targetTracker.anchor,
                    quotaFrac = currentTrackRoiQuotaFrac(),
                    gateEnabled = trackRoiEnabled,
                )
                Log.i(
                    TAG,
                    "VIO ready (camera=${if (wantUwCam != null) "Ultrawide 120deg" else "Wide"}, " +
                        "stereoSuperVins=${wantStereoVio != null})",
                )
                main.post {
                    if (gen == vioStartGen) {
                        vioStarting = false
                        vioStartingPyrW = 0
                    }
                    if (!isFinishing && !isDestroyed) {
                        VioRunner.clearNativeUserTrackRoi()
                        syncTrackRoiUi()
                        if (stepViews.isNotEmpty() && settings != null) renderWizard()
                    }
                    onReady?.invoke()
                }
            } catch (e: Throwable) {
                Log.e(TAG, "VIO start failed", e)
                main.post {
                    if (gen == vioStartGen) {
                        vioStarting = false
                        vioStartingPyrW = 0
                    }
                    if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
                    onReady?.invoke()
                }
            }
        }
    }

    private fun onUwAnalysisSizeFallback(newSz: android.util.Size) {
        val curRig = stereoRig ?: return
        if (curRig.uwAnalysisSize.width == newSz.width && curRig.uwAnalysisSize.height == newSz.height) return
        val updated = curRig.copy(uwAnalysisSize = newSz)
        stereoRig = updated
        processor.stereoRig = updated
        val st = settings ?: AppSettings.load(this)
        val needPyrW = VioRunner.resolveStereoPyrDims(newSz.width).first
        val runningMismatch = vio?.stereoSuperVinsRig != null && vio?.stereoPyrW != needPyrW
        val startingMismatch = vioStarting && st.stereoSuperVins && vioStartingPyrW != needPyrW
        if (runningMismatch || startingMismatch) {
            val wasTracking = vio?.tracking == true
            val resumePendingScan = pendingScanStart
            stopVio()
            ensureVio {
                if (isFinishing || isDestroyed) return@ensureVio
                if (resumePendingScan && pendingScanStart) {
                    if (vio?.tracking != true) toggleVioTracking() else startWarmup()
                } else if (wasTracking) {
                    vio?.tracking = true
                }
            }
        }
    }

    private fun onStereoRigStatus(active: Boolean, detail: String) {
        stereoStatusText = if (active) "Stereo: $detail" else detail
        if (!active && stereoRig != null) {
            stereoRig = null
            processor.stereoRig = null
            processor.stereoVioOnUltrawide = false
            processor.stereoLaserEnabled = false
            processor.stereoLaserDirect = false
            processor.stereoDepthEnabled = false
            processor.stereoLaserMaskEnabled = false
            processor.stereoTurntableMaskEnabled = false
            stereoDepth.enabled = false
            if (vio?.stereoVioCamera != null) {
                val wasTracking = vio?.tracking == true
                stopVio()
                ensureVio { if (wasTracking) vio?.tracking = true }
            }
            status(detail)
        }
        renderWizard()
    }

    private fun loadCalibratedWideGuess(): IntrinsicsGuess? {
        val f = File(filesDir, "live_intrinsics.json")
        if (!f.isFile) return null
        return runCatching {
            val j = JSONObject(f.readText())
            val w = j.optDouble("width", 0.0)
            val h = j.optDouble("height", 0.0)
            val fx = j.optDouble("fx", 0.0)
            val fy = j.optDouble("fy", 0.0)
            val cx = j.optDouble("cx", 0.0)
            val cy = j.optDouble("cy", 0.0)
            if (w < 64.0 || h < 64.0 || fx < 50.0 || fy < 50.0) return null
            val dArr = j.optJSONArray("dist")
            val dist = DoubleArray(5) { k -> dArr?.optDouble(k, 0.0) ?: 0.0 }
            IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
        }.getOrNull()
    }

    private fun initStereoDepthForSession(rig: StereoCameraRig, wideSz: android.util.Size) {
        val uwSz = rig.uwAnalysisSize
        stereoDepth.initAsync(
            ctx = this,
            rig = rig,
            wideW = wideSz.width,
            wideH = wideSz.height,
            uwW = uwSz.width,
            uwH = uwSz.height,
            calibratedWide = loadCalibratedWideGuess(),
            wideCrop = camera.wideStreamCrop,
            uwCrop = camera.uwStreamCrop,
            onStateChanged = { msg ->
                main.post {
                    if (!isFinishing && !isDestroyed) {
                        Log.i(TAG, "StereoDepthEngine: $msg")
                        renderWizard()
                    }
                }
            },
        )
    }

    private fun reconfigureStereoDepthCrops(
        wideCrop: CreStereoRunner.StreamCrop?,
        uwCrop: CreStereoRunner.StreamCrop?,
    ) {
        processor.wideStreamCrop = wideCrop
        processor.uwStreamCrop = uwCrop
        val rig = stereoRig
        val wideSz = analysisSize
        if (rig != null && wideSz != null && stereoDepth.ready) {
            stereoDepth.reconfigureRectify(
                rig = rig,
                wideW = wideSz.width,
                wideH = wideSz.height,
                uwW = rig.uwAnalysisSize.width,
                uwH = rig.uwAnalysisSize.height,
                calibratedWide = loadCalibratedWideGuess(),
                wideCrop = wideCrop,
                uwCrop = uwCrop,
            )
        }
        // When Camera2 Logical Multi-Camera reports a hardware UW/Wide crop (e.g. Fold5 Logical 0
        // 2732x2052 UW crop) after frame 1 arrives, re-initialize VioRunner once with exact cropped
        // intrinsics and hardware-synced interCamDt=0 so stereo rectification matches pixel-for-pixel.
        val wantSync = camera.logicalHardwareSyncActive
        main.post {
            if (isFinishing || isDestroyed) return@post
            val curVio = vio
            val runningMismatch = curVio != null && !curVio.released &&
                (!VioRunner.cropsEquivalent(curVio.wideStreamCrop, wideCrop) ||
                    !VioRunner.cropsEquivalent(curVio.uwStreamCrop, uwCrop) ||
                    curVio.logicalHardwareSync != wantSync)
            val startingMismatch = vioStarting &&
                (!VioRunner.cropsEquivalent(vioStartingWideCrop, wideCrop) ||
                    !VioRunner.cropsEquivalent(vioStartingUwCrop, uwCrop) ||
                    vioStartingLogicalSync != wantSync)
            if (runningMismatch || startingMismatch) {
                Log.i(
                    TAG,
                    "Reconfiguring VIO for HAL stream crops (wide=%.3f uw=%.3f sync=%b)"
                        .format(
                            java.util.Locale.US,
                            VioRunner.effectiveCropFractionW(wideCrop),
                            VioRunner.effectiveCropFractionW(uwCrop),
                            wantSync,
                        ),
                )
                val wasTracking = curVio?.tracking == true
                val resumePendingScan = pendingScanStart
                stopVio()
                ensureVio {
                    if (isFinishing || isDestroyed) return@ensureVio
                    if (resumePendingScan && pendingScanStart) {
                        if (vio?.tracking != true) toggleVioTracking() else startWarmup()
                    } else if (wasTracking) {
                        vio?.tracking = true
                    }
                }
            }
        }
    }

    /**
     * Computes front-to-back harmonic-mean focus diopters `D_opt = 0.5*(1/Znear + 1/Zfar)` from
     * live CREStereo foreground depth (or nearest-cluster triangulated laser in dark exposure),
     * locks manual focus there, and locks the 3D world-space `ObjectVolume3D` when VIO is live.
     */
    private fun applyStereoAutofocusAndLock(): Boolean {
        val laserD = processor.lastLaserFocusDiopters
        if (!laserD.isFinite() || laserD <= 0.2f) {
            status("Laser AF: aim the laser stripe at the object first")
            return false
        }
        val targetCm = (100f / laserD).roundToInt().coerceIn(8, 200)
        val clipCm = (targetCm + 22).coerceIn(30, 95)
        AppSettings.saveLaserMaxDepthCm(this, clipCm)
        processor.refFocusDiopters = laserD
        camera.clearLiveLaserFocus()
        lockFocus(laserD)
        status("Laser AF locked at ${focusText(laserD)} · wall clip ≤${clipCm} cm")
        renderWizard()
        return true
    }

    private var calibStop: Runnable? = null
    private var captureReturnToCalib = false

    private fun handleCalibCaptureIntent(intent: android.content.Intent?) {
        val kind = intent?.getStringExtra(EXTRA_CALIB_CAPTURE) ?: return
        intent.removeExtra(EXTRA_CALIB_CAPTURE)
        captureReturnToCalib = true
        if (kind == "board") {
            engineSkipBoard = false
            processor.setSkipBoard(false)
        }
        // Wait until the camera is open AND frames are actually being processed: a capture that
        // starts before the pipeline runs records an empty session.
        var tries = 0
        var baseline = -1
        val wait = object : Runnable {
            override fun run() {
                if (captureActive) return
                if (info == null || !cameraStarted) {
                    if (++tries < 100) main.postDelayed(this, 100L) else status("Calibration capture: camera did not start")
                    return
                }
                val n = processor.framesProcessed
                if (baseline < 0) baseline = n
                if (n - baseline < 5) {
                    if (++tries < 100) main.postDelayed(this, 100L)
                    else status("Calibration capture: engine is not processing frames")
                    return
                }
                // warm-up first: nothing starts before the warm-up has completed
                if (vio != null && vio?.warmupDone != true) {
                    if (vio?.tracking != true) vio?.startTrackingSilent()
                    if (!warmupActive) startWarmup()
                    status("Calibration: warm-up first — hold still, then move gently")
                    if (++tries < 900) main.postDelayed(this, 100L)
                    else status("Calibration capture: warm-up did not complete — capture aborted")
                    return
                }
                if (kind == "board") {
                    val r = processor.results.latest()
                    val boardPose = r?.flag(FrameResult.H.DETECTED) == true &&
                            !r!!.get(FrameResult.H.CAM_X).isNaN() && !r!!.get(FrameResult.H.CAM_Z).isNaN()
                    val vioPose = vio?.initialized == true
                    if (!boardPose || !vioPose) {
                        android.util.Log.i("EasyScanner", "calib board: waiting boardPose=" + boardPose + " vioPose=" + vioPose)
                        status(if (!boardPose) "Calibration: point the camera at the board — waiting for board pose"
                               else "Calibration: waiting for VIO pose (hold still, then move gently)")
                        if (++tries < 600) main.postDelayed(this, 100L)
                        else status("Calibration capture: pose tracking did not start — capture aborted")
                        return
                    }
                }
                android.util.Log.i("EasyScanner", "calib capture starting: kind=" + kind + " frames=" + (n - baseline))
                startCalibRecording(board = kind == "board")
            }
        }
        main.postDelayed(wait, 200L)
    }

    override fun onBackPressed() {
        if (captureReturnToCalib) {
            captureReturnToCalib = false
            stopVioAfterFinishedScan()
            syncMinimapPreview()
            startActivity(android.content.Intent(this, CalibrationActivity::class.java))
            return
        }
        super.onBackPressed()
    }

    private fun handleSplatBenchIntent(intent: android.content.Intent?) {
        val benchRel = intent?.getStringExtra(EXTRA_SPLAT_BENCH_FILE)?.takeIf { it.isNotBlank() } ?: return
        intent.removeExtra(EXTRA_SPLAT_BENCH_FILE)
        val launch = Intent().setClassName(packageName, "com.tomppi.splatproto.PipelineActivity")
            .putExtra("com.tomppi.splatproto.ACTION", "bench")
            .putExtra("com.tomppi.splatproto.BENCH_FILE", benchRel)
        main.postDelayed({ runCatching { startActivity(launch) } }, 400L)
    }

    override fun onNewIntent(intent: android.content.Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleCalibCaptureIntent(intent)
        handleSplatBenchIntent(intent)
        handleFocusCurveCalibIntent(intent)
        handleFullRigCalibIntent(intent)
        if (intent.getBooleanExtra(EXTRA_VIO_TUNE, false)) {
            intent.removeExtra(EXTRA_VIO_TUNE)
            main.postDelayed({ showVioTunePanel() }, 400L)
        }
        if (intent.getBooleanExtra(EXTRA_ZUPT_CALIB, false)) {
            intent.removeExtra(EXTRA_ZUPT_CALIB)
            main.postDelayed({ showZuptCalibrationDialog() }, 400L)
        }
        if (intent.getBooleanExtra(EXTRA_IMU_TRUST_CALIB, false)) {
            intent.removeExtra(EXTRA_IMU_TRUST_CALIB)
            main.postDelayed({ showImuTrustCalibDialog() }, 400L)
        }
    }

    /** Record a fixed-length calibration session (still IMU or board motion). */
    private fun startCalibRecording(board: Boolean, seconds: Int = 30) {
        if (captureActive) return
        calibStop?.let { main.removeCallbacks(it) }
        stopTrackerRecorder()
        val meta = org.json.JSONObject()
            .put("calib_mode", if (board) "board" else "still")
            .put("duration_s", seconds)
            .toString(2)
        val rec = TrackerRecorder(this, meta, gateOnScan = false, recordFrames = board)
        trackerRecorder = rec
        processor.trackerRecorder = rec
        rec.start()
        captureActive = true
        captureBoard = board
        captureTargetS = seconds.toDouble()
        captureStartNs = System.nanoTime()
        captureLastNs = captureStartNs
        captureQuietS = 0.0
        captureSeen = 0
        captureFrames = 0
        gyroMag = 0f
        if (!board) registerStillSensor(true)
        val tick = object : Runnable {
            override fun run() {
                if (!captureActive) return
                val now = System.nanoTime()
                val dt = (now - captureLastNs) / 1e9
                captureLastNs = now
                val elapsed = (now - captureStartNs) / 1e9
                if (!captureBoard) {
                    if (gyroMag < 0.06f) captureQuietS += dt
                } else {
                    processor.results.latest()?.let { r ->
                        captureFrames++
                        if (r.flag(FrameResult.H.DETECTED)) captureSeen++
                    }
                }
                val progress = if (captureBoard) elapsed else captureQuietS
                val pct = (100 * progress / captureTargetS).toInt().coerceIn(0, 100)
                val seenPct = if (captureFrames > 0) 100 * captureSeen / captureFrames else 0
                val head = if (captureBoard) "BOARD CALIBRATION" else "STILL CALIBRATION"
                val hint = when {
                    !captureBoard && gyroMag >= 0.06f -> "move detected - hold the phone still"
                    !captureBoard -> "keep the phone down"
                    seenPct < 30 -> "point at the board so it is fully visible"
                    else -> "hold still 1 s, then move slowly in 3D"
                }
                val line2 = if (captureBoard)
                    "%.1f / %.0f s   board seen %d%%".format(elapsed, captureTargetS, seenPct)
                else "%.1f / %.0f s quiet".format(captureQuietS, captureTargetS)
                banner(head + "\n" + line2 + "\n" + hint + "\n" + pct + "%")
                val done = progress >= captureTargetS
                val hardCap = elapsed >= captureTargetS * 2.5
                if (done || hardCap) finishCapture() else main.postDelayed(this, 100)
            }
        }
        captureTicker = tick
        banner((if (board) "BOARD CALIBRATION" else "STILL CALIBRATION") + "\nstarting...")
        main.postDelayed(tick, 100)
    }

    private var vioTuneDialog: AlertDialog? = null
    private var vioTuneTicker: Runnable? = null

    /**
     * Manual camera-IMU timing step: path/net distance live from the VIO, and a
     * single time-offset slider. OpenVINS reads the offset from its YAML at
     * startup, so applying restarts the filter without closing the camera.
     */
    private fun showVioTunePanel() {
        if (vioTuneDialog?.isShowing == true) return
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(20), px(12), px(20), px(4))
        }
        val help = TextView(this).apply {
            textSize = 13f
            text = "Move the phone and compare path/net distance with a measured distance. " +
                "Time offset mainly affects fast rotation; adjust it there, then move again."
        }
        col.addView(help)
        val distance = TextView(this).apply {
            textSize = 16f
            setPadding(0, px(12), 0, px(8))
        }
        col.addView(distance)
        val offsetText = TextView(this).apply { textSize = 14f; setPadding(0, px(8), 0, 0) }
        col.addView(offsetText)
        val current = VioTuning.readMs(this).coerceIn(-50.0, 50.0)
        val bar = SeekBar(this).apply {
            max = 100
            progress = (current + 50.0).roundToInt()
        }
        fun offsetMs() = bar.progress - 50.0
        fun label() { offsetText.text = "Camera-IMU time offset: %+.1f ms".format(offsetMs()) }
        bar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(seekBar: SeekBar?, progress: Int, fromUser: Boolean) = label()
            override fun onStartTrackingTouch(seekBar: SeekBar?) {}
            override fun onStopTrackingTouch(seekBar: SeekBar?) {}
        })
        label()
        col.addView(bar)
        val apply = Button(this).apply {
            text = "Apply and restart VIO"
            setOnClickListener {
                if (!VioTuning.writeMs(this@MainActivity, offsetMs())) {
                    status("No VIO config yet: start tracking once, then retry")
                    return@setOnClickListener
                }
                status("Time offset %+.1f ms applied; VIO restarting — hold still".format(offsetMs()))
                vioTuneDialog?.dismiss()
                restartVioForTuning()
            }
        }
        col.addView(apply)
        val zero = Button(this).apply {
            text = "Set to 0 ms"
            setOnClickListener {
                bar.progress = 50
                status("Slider set to 0 ms; press Apply to use it")
            }
        }
        col.addView(zero)
        val dlg = AlertDialog.Builder(this)
            .setTitle("Manual VIO calibration")
            .setView(col)
            .setNegativeButton("Close") { _, _ -> }
            .create()
        val tick = object : Runnable {
            override fun run() {
                val v = vio
                distance.text = if (v == null || !v.initialized) {
                    "VIO not tracking yet"
                } else {
                    "Path %.2f m   ·   net %.2f m\nSpeed %.2f m/s".format(
                        v.traveledMeters(), v.netMeters(), v.velocityNorm())
                }
                if (dlg.isShowing) main.postDelayed(this, 200L)
            }
        }
        dlg.setOnDismissListener {
            vioTuneTicker?.let { main.removeCallbacks(it) }
            vioTuneTicker = null
            vioTuneDialog = null
        }
        vioTuneDialog = dlg
        vioTuneTicker = tick
        dlg.show()
        main.post(tick)
    }

    private var zuptCalibDialog: AlertDialog? = null
    private var zuptCalibTicker: Runnable? = null
    private var imuTrustCalibDialog: AlertDialog? = null
    private var imuTrustCalibTicker: Runnable? = null
    @Volatile private var zuptGtSampleHook: ((FrameResult) -> Unit)? = null
    private var cachedZuptEnabled: Boolean = true
    @Volatile private var trackRoiEnabled: Boolean = true
    private var trackRoiCx: Float = 0.5f
    private var trackRoiCy: Float = 0.5f
    private var trackRoiSizeFrac: Float = 0.55f
    @Volatile private var lastTrackRoiWideNorm: FloatArray? = null
    @Volatile private var vioPointsOverlayEnabled: Boolean = false
    @Volatile private var preScanVioActive: Boolean = false
    private var lastVioPtsUiEnabled: Boolean? = null
    private var lastPreScanUiStyleKey: String = ""

    private fun trackRoiPrefs() = getSharedPreferences("easyscanner_track_roi", MODE_PRIVATE)

    private fun currentTrackRoiRefDepthM(): Double {
        val liveD = runCatching { camera.focusDiopters?.toDouble() }.getOrNull()
        if (liveD != null && liveD.isFinite() && liveD > 0.5) {
            return (1.0 / liveD).coerceIn(0.12, 1.5)
        }
        val st = settings
        if (st != null && st.manualFocus && st.focusDiopters > 0.5f) {
            return (1.0 / st.focusDiopters.toDouble()).coerceIn(0.12, 1.5)
        }
        return 0.35
    }

    private fun initTrackRoiUi() {
        val p = trackRoiPrefs()
        val savedMode = p.getString("mode", null)
        trackRoiEnabled = when (savedMode) {
            "OFF" -> false
            "3D", "BOX", "AUTO" -> true
            else -> p.getBoolean("enabled", true)
        }
        trackRoiCx = p.getFloat("cx", 0.5f).coerceIn(0.05f, 0.95f)
        trackRoiCy = p.getFloat("cy", 0.5f).coerceIn(0.05f, 0.95f)
        trackRoiSizeFrac = p.getFloat("size", 0.55f).coerceIn(0.18f, 0.92f)
        vioPointsOverlayEnabled = p.getBoolean("vio_points_overlay", false)
        b.overlay.onTrackRoiLiveChanged = null
        b.overlay.onTrackRoiCommit = null
        b.trackRoiButton.setOnClickListener { toggleTrackRoiEnabled() }
        b.trackRoiButton.setOnLongClickListener {
            showTrackRoiQuotaDialog()
            true
        }
        b.vioPointsButton.setOnClickListener { toggleVioPointsOverlay() }
        b.vioPointsButton.setOnLongClickListener {
            clearVioMemoryForPreScan()
            true
        }
        b.preScanVioButton.setOnClickListener { onPreScanVioButtonClick() }
        b.preScanVioButton.setOnLongClickListener {
            showPreScanVioDialog()
            true
        }
        initUsbLaserSwitchUi()
        syncTrackRoiUi()
        syncVioPointsAndPreScanUi()
    }

    private var usbLaserSwitch: UsbLaserSwitch? = null

    private fun initUsbLaserSwitchUi() {
        b.usbLaserButton.setOnClickListener {
            onLaserSwitchTapped()
        }
        b.usbLaserButton.setOnLongClickListener {
            val cur = settings?.usbLaserAutoPauseSearch
                ?: prefs().getBoolean("usb_laser_auto_pause_search", true)
            val next = !cur
            prefs().edit().putBoolean("usb_laser_auto_pause_search", next).apply()
            applySettingsLive()
            showToast(
                if (next) "Auto-stop laser search when USB switch OFF: ON"
                else "Auto-stop laser search when USB switch OFF: OFF",
                Toast.LENGTH_SHORT,
            )
            true
        }
        val sw = UsbLaserSwitch(applicationContext) { st, detail ->
            runOnUiThread {
                if (!isFinishing && !isDestroyed && ::b.isInitialized) {
                    if (st == UsbLaserSwitch.State.ON && !laserEnabled()) {
                        prefs().edit().putBoolean("laser_enabled", true).apply()
                        applySettingsLive()
                        updateLiveMeshButtons()
                        renderButtons()
                    }
                    updateUsbLaserButton(st, detail)
                    if (::processor.isInitialized && ::camera.isInitialized && settings != null && cameraStarted) {
                        syncSplatCameraMode()
                    } else if (::processor.isInitialized) {
                        processor.laserSuppressed = shouldSuppressLaser()
                    }
                    syncVioKeyframeSpacing()
                }
            }
        }
        usbLaserSwitch = sw
        updateUsbLaserButton(sw.currentState, "")
        sw.register()
    }

    /**
     * Toggles physical USB Arduino laser power when attached, or toggles software `laser_enabled`
     * ON/OFF directly when running without a USB switch so GPU/CPU laser search can always be shut off.
     */
    private fun onLaserSwitchTapped() {
        val sw = usbLaserSwitch
        if (sw != null && (sw.currentState != UsbLaserSwitch.State.DISCONNECTED || sw.hasSupportedUsbDevice())) {
            sw.toggle()
            return
        }
        val next = !laserEnabled()
        prefs().edit().putBoolean("laser_enabled", next).apply()
        applySettingsLive()
        updateLiveMeshButtons()
        renderButtons()
        syncLaserSwitchUi()
        val msg = if (next) "Laser detection: ON" else "Laser detection: OFF"
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }

    private fun syncLaserSwitchUi() {
        if (!::b.isInitialized) return
        updateUsbLaserButton(usbLaserSwitch?.currentState ?: UsbLaserSwitch.State.DISCONNECTED, "")
    }

    private fun updateUsbLaserButton(st: UsbLaserSwitch.State, detail: String) {
        val btn = b.usbLaserButton
        val softOn = laserEnabled()
        btn.visibility = View.VISIBLE
        b.cleanUsbLaserPill.visibility = View.VISIBLE
        val dp = resources.displayMetrics.density
        val bg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            when (st) {
                UsbLaserSwitch.State.ON -> {
                    setColor(0xCC7F1D1D.toInt())
                    setStroke((1.5f * dp).toInt().coerceAtLeast(1), 0xFFFF5252.toInt())
                }
                UsbLaserSwitch.State.OFF -> {
                    setColor(0xCC1E293B.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
                }
                UsbLaserSwitch.State.CONNECTING -> {
                    setColor(0xCC0E4F5C.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
                }
                UsbLaserSwitch.State.NEEDS_PERMISSION -> {
                    setColor(0xCC78350F.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFFFACC15.toInt())
                }
                UsbLaserSwitch.State.DISCONNECTED -> {
                    if (softOn) {
                        setColor(0xCC064E3B.toInt())
                        setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                    } else {
                        setColor(0xCC1E293B.toInt())
                        setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
                    }
                }
            }
        }
        btn.background = bg
        btn.text = when (st) {
            UsbLaserSwitch.State.ON -> "LASER: ON"
            UsbLaserSwitch.State.OFF -> "LASER: OFF"
            UsbLaserSwitch.State.CONNECTING -> "LASER: …"
            UsbLaserSwitch.State.NEEDS_PERMISSION -> "LASER: USB"
            UsbLaserSwitch.State.DISCONNECTED -> if (softOn) "LASER: ON" else "LASER: OFF"
        }
        b.cleanUsbLaserPill.text = when (st) {
            UsbLaserSwitch.State.ON -> "⚡ Laser ON"
            UsbLaserSwitch.State.OFF -> "⚡ Laser OFF"
            UsbLaserSwitch.State.CONNECTING -> "⚡ Laser…"
            UsbLaserSwitch.State.NEEDS_PERMISSION -> "⚡ USB"
            UsbLaserSwitch.State.DISCONNECTED -> if (softOn) "Laser ON" else "Laser OFF"
        }
        b.cleanUsbLaserPill.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 999f * dp
            when (st) {
                UsbLaserSwitch.State.ON -> {
                    setColor(0xCC064E3B.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                }
                UsbLaserSwitch.State.OFF -> {
                    setColor(0xA6111622.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0x2EFFFFFF)
                }
                UsbLaserSwitch.State.CONNECTING -> {
                    setColor(0xCC0C4A6E.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
                }
                UsbLaserSwitch.State.NEEDS_PERMISSION -> {
                    setColor(0xCC78350F.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFFFACC15.toInt())
                }
                UsbLaserSwitch.State.DISCONNECTED -> {
                    if (softOn) {
                        setColor(0xCC064E3B.toInt())
                        setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                    } else {
                        setColor(0xA6111622.toInt())
                        setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0x2EFFFFFF)
                    }
                }
            }
        }
        b.cleanUsbLaserPill.setTextColor(
            when (st) {
                UsbLaserSwitch.State.ON -> 0xFFA7F3D0.toInt()
                UsbLaserSwitch.State.OFF -> 0xFF94A3B8.toInt()
                UsbLaserSwitch.State.CONNECTING -> 0xFFE0F2FE.toInt()
                UsbLaserSwitch.State.NEEDS_PERMISSION -> 0xFFFEF08A.toInt()
                UsbLaserSwitch.State.DISCONNECTED -> if (softOn) 0xFFA7F3D0.toInt() else 0xFF94A3B8.toInt()
            },
        )
        btn.setTextColor(
            when (st) {
                UsbLaserSwitch.State.ON -> 0xFFFEE2E2.toInt()
                UsbLaserSwitch.State.OFF -> 0xFFCBD5E1.toInt()
                UsbLaserSwitch.State.CONNECTING -> 0xFFE0F2FE.toInt()
                UsbLaserSwitch.State.NEEDS_PERMISSION -> 0xFFFEF08A.toInt()
                UsbLaserSwitch.State.DISCONNECTED -> if (softOn) 0xFFA7F3D0.toInt() else 0xFFCBD5E1.toInt()
            },
        )
        if (detail.isNotEmpty() && st == UsbLaserSwitch.State.NEEDS_PERMISSION && detail.contains("denied", ignoreCase = true)) {
            showToast(detail, Toast.LENGTH_SHORT)
        }
        syncVioKeyframeSpacing()
    }

    private fun currentTrackRoiQuotaPct(): Int =
        (settings?.trackRoiQuotaPct ?: AppSettings.DEFAULT_TRACK_ROI_QUOTA_PCT).coerceIn(30, 95)

    private fun currentTrackRoiQuotaFrac(): Float = currentTrackRoiQuotaPct() / 100f

    private fun syncTrackRoiQuotaToPipeline() {
        val pct = currentTrackRoiQuotaPct()
        val qFrac = pct / 100f
        val procReady = ::processor.isInitialized
        if (procReady) {
            processor.object3DGateEnabled = trackRoiEnabled
            processor.object3DGateQuotaFrac = qFrac
        }
        if (::b.isInitialized) {
            b.overlay.trackRoiQuotaPct = pct
            b.overlay.postInvalidateOnAnimation()
        }
        if (procReady) {
            vio?.setObjectScanBox(
                processor.targetTracker.anchor,
                quotaFrac = qFrac,
                gateEnabled = trackRoiEnabled,
            )
        }
        updateScanBoxBar()
    }

    private fun applyTrackRoiQuotaPct(pct: Int, notify: Boolean = true) {
        val clamped = pct.coerceIn(30, 95)
        AppSettings.saveTrackRoiQuotaPct(this, clamped)
        settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
        if (notify) {
            notifyAutoBox("3D Scan Box point share: $clamped% (long-press for slider)")
        }
    }

    private fun cycleTrackRoiQuotaPct() {
        val cur = currentTrackRoiQuotaPct()
        val presets = intArrayOf(50, 60, 70, 80, 90, 95)
        val next = presets.firstOrNull { it > cur } ?: presets[0]
        applyTrackRoiQuotaPct(next, notify = true)
    }

    private fun showTrackRoiQuotaDialog() {
        val d = resources.displayMetrics.density
        var chosen = currentTrackRoiQuotaPct()
        val root = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding((20 * d).toInt(), (14 * d).toInt(), (20 * d).toInt(), (8 * d).toInt())
        }
        val titleTxt = TextView(this).apply {
            text = "Reserve $chosen% of VIO points inside 3D Scan Box"
            textSize = 14f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setPadding(0, 0, 0, (10 * d).toInt())
        }
        val seek = android.widget.SeekBar(this).apply {
            max = 13 // 30%..95% in 5% steps
            progress = ((chosen - 30) / 5).coerceIn(0, 13)
            setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) {
                    chosen = (30 + p * 5).coerceIn(30, 95)
                    titleTxt.text = "Reserve $chosen% of VIO points inside 3D Scan Box"
                    if (fromUser) applyTrackRoiQuotaPct(chosen, notify = false)
                }
                override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
                override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
            })
        }
        val row = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.HORIZONTAL
            setPadding(0, (10 * d).toInt(), 0, 0)
        }
        for (p in intArrayOf(50, 70, 80, 90, 95)) {
            val btn = android.widget.Button(this).apply {
                text = "$p%"
                textSize = 12f
                layoutParams = android.widget.LinearLayout.LayoutParams(
                    0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f,
                )
                setOnClickListener {
                    chosen = p
                    seek.progress = ((p - 30) / 5).coerceIn(0, 13)
                    applyTrackRoiQuotaPct(p, notify = false)
                }
            }
            row.addView(btn)
        }
        root.addView(titleTxt)
        root.addView(seek)
        root.addView(row)
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle("3D Scan Box Point Share")
            .setView(root)
            .setPositiveButton("Done") { _, _ -> applyTrackRoiQuotaPct(chosen, notify = true) }
            .show()
    }

    private fun updateTrackRoiButtonStyle() {
        if (!::b.isInitialized) return
        val dp = resources.displayMetrics.density
        val on = trackRoiEnabled
        val hasBox = ::processor.isInitialized && processor.targetTracker.isLocked
        val activeNow = on && hasBox
        val bg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            when {
                activeNow -> {
                    setColor(0xCC064E3B.toInt())
                    setStroke((1.3f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
                }
                on -> {
                    setColor(0xCC0C4A6E.toInt())
                    setStroke((1.1f * dp).toInt().coerceAtLeast(1), 0xFF38BDF8.toInt())
                }
                else -> {
                    setColor(0xCC1E293B.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
                }
            }
        }
        b.trackRoiButton.background = bg
        b.trackRoiButton.text = when {
            activeNow -> "3D GATE"
            on -> "3D GATE…"
            else -> "GATE: OFF"
        }
        b.trackRoiButton.setTextColor(
            when {
                activeNow -> 0xFFD1FAE5.toInt()
                on -> 0xFFE0F2FE.toInt()
                else -> 0xFFCBD5E1.toInt()
            },
        )
    }

    private fun syncTrackRoiUi() {
        val qPct = currentTrackRoiQuotaPct()
        val qFrac = qPct / 100f
        val procReady = ::processor.isInitialized
        if (procReady) {
            processor.object3DGateEnabled = trackRoiEnabled
            processor.object3DGateQuotaFrac = qFrac
        }
        updateTrackRoiButtonStyle()
        if (::b.isInitialized) {
            b.overlay.trackRoiQuotaPct = qPct
            // Always suppress the legacy 2D viewfinder square; the 3D Scan Box is the point gate.
            b.overlay.setTrackRoiConfig(
                enabled = false,
                cx = trackRoiCx,
                cy = trackRoiCy,
                sizeFrac = trackRoiSizeFrac,
            )
        }
        vio?.setUserTrackRoiWideNorm(0f, 0f, 0f, 0f, null, active = false)
        VioRunner.clearNativeUserTrackRoi()
        if (procReady) {
            vio?.setObjectScanBox(
                processor.targetTracker.anchor,
                quotaFrac = qFrac,
                gateEnabled = trackRoiEnabled,
            )
        }
        updateScanBoxBar()
    }

    private fun toggleTrackRoiEnabled() {
        trackRoiEnabled = !trackRoiEnabled
        trackRoiPrefs().edit()
            .putString("mode", if (trackRoiEnabled) "3D" else "OFF")
            .putBoolean("enabled", trackRoiEnabled)
            .apply()
        syncTrackRoiUi()
        val qPct = currentTrackRoiQuotaPct()
        val hasBox = ::processor.isInitialized && processor.targetTracker.isLocked
        val msg = when {
            trackRoiEnabled && hasBox ->
                "3D Box Point Gate ON — ≥$qPct% VIO points gated in 3D (long-press to adjust share)"
            trackRoiEnabled ->
                "3D Box Point Gate armed (≥$qPct%) — place a 3D Scan Box to activate"
            else ->
                "3D Box Point Gate OFF — full-frame VIO tracking"
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    private fun syncVioPointsAndPreScanUi() {
        val recNow = processor.recordingActive
        val preScanEffective = preScanVioActive && !recNow && photoDir == null && splatSession == null
        processor.showVioMemoryPoints = vioPointsOverlayEnabled
        b.overlay.showVioMemoryPoints = vioPointsOverlayEnabled
        processor.preScanVioActive = preScanEffective
        syncGpuClockLock()

        val dp = resources.displayMetrics.density
        if (lastVioPtsUiEnabled != vioPointsOverlayEnabled) {
            lastVioPtsUiEnabled = vioPointsOverlayEnabled
            val ptsBg = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = 6f * dp
                if (vioPointsOverlayEnabled) {
                    setColor(0xCC0E4F5C.toInt())
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF00E5FF.toInt())
                } else {
                    setColor(0xCC1E293B.toInt())
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), 0xFF64748B.toInt())
                }
            }
            b.vioPointsButton.background = ptsBg
            b.vioPointsButton.text = if (vioPointsOverlayEnabled) "PTS: ON" else "PTS: OFF"
            b.vioPointsButton.setTextColor(if (vioPointsOverlayEnabled) 0xFFE0F7FA.toInt() else 0xFFCBD5E1.toInt())
        }

        val liveMeshOn = ::liveMesh.isInitialized && liveMesh.active
        val canPreScan = !expert &&
            photoDir == null &&
            splatSession == null &&
            !liveMeshOn &&
            !fullRigCalibActive &&
            !focusCurveActive &&
            !readiness.isCalibStep(wizard.step) &&
            wizard.step != Step.DONE &&
            tagTracker.mode != TagTracker.Mode.TAGS_ONLY
        val pro = proHud
        b.preScanVioButton.visibility = if (canPreScan && pro) View.VISIBLE else View.GONE
        b.fusionPreScanStrip.visibility = View.GONE
        val onCleanScanIdle = canPreScan && !pro &&
            (wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY)
        val onCleanSplatIdle = !pro && !expert && wizard.step == Step.SPLAT &&
            splatSession == null && !liveMeshOn
        val onCleanCalibIdle = !pro && !expert && readiness.isCalibStep(wizard.step) &&
            !fullRigCalibActive && !focusCurveActive && !calibActive && !planeActive && !planeRefitMarksRequested && !liveMeshOn
        if (!pro) {
            b.cleanContextRow.visibility = if (onCleanScanIdle || onCleanSplatIdle || onCleanCalibIdle) View.VISIBLE else View.GONE
            b.cleanSplatInfoPill.visibility = if (onCleanSplatIdle) View.VISIBLE else View.GONE
            b.cleanCalibWorkflowToggle.visibility = if (onCleanCalibIdle) View.VISIBLE else View.GONE
            if (!onCleanScanIdle) {
                b.cleanSubModeToggle.visibility = View.GONE
                b.cleanMappingStatusPill.visibility = View.GONE
            }
        }
        if (!canPreScan) return

        val v = vio
        val prePhotos = preScanPhotoSession?.savedCount ?: 0
        val photoBadge = if (prePhotos > 0) " · ${prePhotos}p" else ""
        if (pro) {
            val (styleKey, label, fillCol, strokeCol, txtCol) = when {
                vioStarting -> Quintuple("starting", "VIO…", 0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt())
                v != null && !v.released && v.tracking && !v.initialized ->
                    Quintuple("init", "VIO INIT", 0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt())
                v != null && !v.released && v.tracking && v.initialized ->
                    Quintuple("orbit", "PRE ${v.loopAnchorCount}KF$photoBadge", 0xCC0E4F5C.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt())
                else ->
                    Quintuple("idle", "PRE-VIO", 0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFCBD5E1.toInt())
            }
            if (lastPreScanUiStyleKey != styleKey) {
                lastPreScanUiStyleKey = styleKey
                b.preScanVioButton.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 6f * dp
                    setColor(fillCol)
                    setStroke((1.2f * dp).toInt().coerceAtLeast(1), strokeCol)
                }
                b.preScanVioButton.setTextColor(txtCol)
            }
            b.preScanVioButton.setIfChanged(label)
        } else if (onCleanScanIdle) {
            val mappingActive = vioStarting ||
                (v != null && !v.released && v.tracking)
            if (!mappingActive) {
                b.cleanSubModeToggle.visibility = View.VISIBLE
                b.cleanMappingStatusPill.visibility = View.GONE
                if (lastPreScanStripStyleKey != "seg_idle") {
                    lastPreScanStripStyleKey = "seg_idle"
                    b.cleanSubLaserOnly.background = android.graphics.drawable.GradientDrawable().apply {
                        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                        cornerRadius = 999f * dp
                        setColor(0xFFF8FAFC.toInt())
                    }
                    b.cleanSubLaserOnly.setTextColor(0xFF0B0D12.toInt())
                    b.cleanSubMapPhotos.background = null
                    b.cleanSubMapPhotos.setTextColor(0xFF94A3B8.toInt())
                }
            } else {
                b.cleanSubModeToggle.visibility = View.GONE
                b.cleanMappingStatusPill.visibility = View.VISIBLE
                val hdPart = if (prePhotos > 0) " · $prePhotos HD" else ""
                val style = when {
                    vioStarting -> PreScanStripStyle(
                        "starting", "Starting VIO…", "Wait…",
                        0xCC452A0A.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt(),
                        0xCC78350F.toInt(), 0xFFFBBF24.toInt(), 0xFFFEF3C7.toInt(),
                    )
                    v != null && !v.released && v.tracking && !v.initialized -> PreScanStripStyle(
                        "init", "Pre-Scan (laser OFF): move gently", "Manage",
                        0xCC452A0A.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt(),
                        0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFE2E8F0.toInt(),
                    )
                    else -> PreScanStripStyle(
                        "orbit", "Pre-Scan · ${v?.loopAnchorCount ?: 0} KFs$hdPart", "Manage",
                        0xCC0C4A6E.toInt(), 0xFF38BDF8.toInt(), 0xFFE0F2FE.toInt(),
                        0xCC1E293B.toInt(), 0xFF64748B.toInt(), 0xFFE2E8F0.toInt(),
                    )
                }
                if (lastPreScanStripStyleKey != style.key) {
                    lastPreScanStripStyleKey = style.key
                    b.cleanMappingStatusPill.background = android.graphics.drawable.GradientDrawable().apply {
                        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                        cornerRadius = 999f * dp
                        setColor(style.statusFill)
                        setStroke((1.1f * dp).toInt().coerceAtLeast(1), style.statusStroke)
                    }
                    b.cleanMappingStatusText.setTextColor(style.statusTextCol)
                    b.cleanMappingActionChip.background = android.graphics.drawable.GradientDrawable().apply {
                        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                        cornerRadius = 999f * dp
                        setColor(style.actionFill)
                        setStroke((1.0f * dp).toInt().coerceAtLeast(1), style.actionStroke)
                    }
                    b.cleanMappingActionChip.setTextColor(style.actionTextCol)
                }
                b.cleanMappingStatusText.setIfChanged(style.statusText)
                b.cleanMappingActionChip.setIfChanged(style.actionText)
            }
        }
    }

    private data class PreScanStripStyle(
        val key: String,
        val statusText: String,
        val actionText: String,
        val statusFill: Int,
        val statusStroke: Int,
        val statusTextCol: Int,
        val actionFill: Int,
        val actionStroke: Int,
        val actionTextCol: Int,
    )

    private data class Quintuple<A, B, C, D, E>(val a: A, val b: B, val c: C, val d: D, val e: E)

    private fun toggleVioPointsOverlay() {
        vioPointsOverlayEnabled = !vioPointsOverlayEnabled
        trackRoiPrefs().edit().putBoolean("vio_points_overlay", vioPointsOverlayEnabled).apply()
        syncVioPointsAndPreScanUi()
        val msg = if (vioPointsOverlayEnabled) {
            "3D VIO points ON — green=live, cyan=memory, gold=re-lock (long-press to clear memory)"
        } else {
            "3D VIO points OFF"
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    private fun clearPreScanPhotos(deleteFiles: Boolean) {
        val old = preScanPhotoSession
        preScanPhotoSession = null
        if (old != null) {
            old.paused = true
            old.onStillFailed()
            if (deleteFiles) {
                discardedSessionDirs.add(old.sessionDir.absolutePath)
                Thread({
                    synchronized(stillWriteLock) {
                        runCatching { old.sessionDir.deleteRecursively() }
                    }
                    discardedSessionDirs.remove(old.sessionDir.absolutePath)
                }, "es-prescan-del").start()
            }
        }
        if (splatSession == null && fusionStillSession == null) {
            clearActiveSplatCapturePipeline()
            if (::b.isInitialized) b.overlay.splatDomeGuide = null
        }
    }

    /**
     * Ensures clean `1920x1440` Lucky-Frame RGB photo capture is running during Pre-Scan VIO
     * (whether entered via the `PRE-VIO` button, locking the 3D Scan Box, or resuming via dialog).
     * Turns the USB laser OFF automatically so every pre-scan photo is glare-free.
     */
    private fun ensurePreScanPhotoCaptureActive(resetDomeToAnchor: Boolean = false) {
        if (expert || photoDir != null || splatSession != null) return
        if (wizard.step != Step.FUSION && wizard.step != Step.LASER_ONLY) return
        if (::tagTracker.isInitialized && tagTracker.mode == TagTracker.Mode.TAGS_ONLY) return
        usbLaserSwitch?.ensureOff()
        val existing = preScanPhotoSession
        if (existing == null) {
            startPreScanPhotoCapture()
        } else {
            if (resetDomeToAnchor) {
                processor.targetTracker.anchor?.let { a -> existing.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
            }
            if (existing.paused) {
                existing.paused = false
                preScanPhotoStartMs = android.os.SystemClock.elapsedRealtime()
            }
            if (processor.splatLiveImageHook == null) {
                attachPreScanPhotoHook(existing)
            }
        }
    }

    /**
     * Starts zero-lag `1920x1440` Lucky-Frame RGB photo capture directly off the live Wide stream
     * during Pre-Scan VIO (laser OFF, zero Camera2 session reopen, zero VIO interruption).
     */
    private fun startPreScanPhotoCapture() {
        clearPreScanPhotos(deleteFiles = true)
        if (photoDir != null || splatSession != null) return
        val stageDir = File(cacheDir, "prescan-photos-${System.currentTimeMillis()}").apply { mkdirs() }
        val ps = SplatCaptureSession(stageDir, maxPhotos = splatMaxPhotosPref())
        processor.targetTracker.anchor?.let { a -> ps.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
        preScanPhotoStartMs = android.os.SystemClock.elapsedRealtime()
        preScanPhotoSession = ps
        attachPreScanPhotoHook(ps)
    }

    private fun attachPreScanPhotoHook(session: SplatCaptureSession) {
        splatLuckyBurst.cancel()
        processor.splatAutoCaptureHook = null
        val spacingDeg = splatSpacingDegPref()
        processor.splatLiveImageHook = { img, pose, pose16, omegaCam, skewNs, focusD ->
            val nowMs = android.os.SystemClock.elapsedRealtime()
            val laserOffReady = (nowMs - preScanPhotoStartMs) >= 350L &&
                usbLaserSwitch?.currentState != UsbLaserSwitch.State.ON
            val active = if (preScanPhotoSession === session &&
                preScanVioActive &&
                !session.paused &&
                laserOffReady &&
                photoDir == null &&
                vio?.initialized == true &&
                pose != null
            ) session else null
            if (active != null) {
                val expNs = camera.wideExposureNs
                val isoNow = camera.wideIso
                val targetDistM = estimateSplatTargetDepthM(active, pose, focusD)
                val smearPx = SplatLuckyFrameSelector.computePixelSmearPx(
                    speedMS = processor.lastVioSpeedMS,
                    omegaDegS = processor.lastVioOmegaDegS,
                    exposureNs = expNs,
                    focalPx = wideFocalPxForWidth(img.width),
                    sceneDepthM = targetDistM,
                )
                val settled = camera.focusSettled
                active.dome.updateFromPose(pose, recordShot = false, focusDiopters = focusD)
                val telem = buildString {
                    append("${active.savedCount} HD")
                    if (smearPx.isFinite()) append(String.format(Locale.US, " · %.1fpx", smearPx))
                    if (active.rejectedBlurryCount > 0) append(" · -${active.rejectedBlurryCount}blur")
                }
                active.dome.setTelemetry(telem)
                // Splat orbit dome is only shown in Splat mode — keep Fusion Pre-Scan viewfinder clean.
                if (splatSession == null && b.overlay.splatDomeGuide != null) {
                    b.overlay.splatDomeGuide = null
                }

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
                        aeLocked = false,
                        pixelSmearPx = smearPx,
                        focusSettled = settled,
                    )
                    if (winner != null) {
                        encodeAndRecordLuckyFrame(active, winner)
                    } else if (wasArmed && !splatLuckyBurst.armed) {
                        active.onStillFailed()
                    }
                }
            }
        }
    }

    private fun clearVioMemoryForPreScan() {
        vio?.resetLoopMap()
        processor.vioMemoryOverlay.clear()
        clearPreScanPhotos(deleteFiles = true)
        if (preScanVioActive && (wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY)) {
            startPreScanPhotoCapture()
        }
        syncVioPointsAndPreScanUi()
        Toast.makeText(this, "VIO keyframes & pre-scan photos cleared — ready for fresh orbit", Toast.LENGTH_SHORT).show()
    }

    private fun onPreScanVioButtonClick() {
        if (vioStarting) return
        val cur = vio
        if (cur != null && !cur.released && cur.tracking) {
            if (!preScanVioActive) {
                preScanVioActive = true
                if (!vioPointsOverlayEnabled) {
                    vioPointsOverlayEnabled = true
                    trackRoiPrefs().edit().putBoolean("vio_points_overlay", true).apply()
                }
                ensurePreScanPhotoCaptureActive(resetDomeToAnchor = true)
                syncSplatCameraMode()
                syncVioPointsAndPreScanUi()
                renderWizard()
                Toast.makeText(
                    this,
                    "Pre-Scan active — laser OFF, orbit for HD photos, then tap Start Scan",
                    Toast.LENGTH_SHORT,
                ).show()
                return
            }
            showPreScanVioDialog()
            return
        }
        preScanVioActive = true
        pendingScanStart = false
        if (!vioPointsOverlayEnabled) {
            vioPointsOverlayEnabled = true
            trackRoiPrefs().edit().putBoolean("vio_points_overlay", true).apply()
        }
        ensurePreScanPhotoCaptureActive(resetDomeToAnchor = true)
        syncSplatCameraMode()
        syncVioPointsAndPreScanUi()
        if (cur == null || cur.released) {
            banner("PRE-SCAN VIO\nLoading SuperVINS neural tracker…")
            status("Starting Pre-scan VIO…")
            ensureVio {
                if (isFinishing || isDestroyed) return@ensureVio
                val v = vio
                if (v == null || v.released) {
                    preScanVioActive = false
                    processor.preScanVioActive = false
                    banner(null)
                    Toast.makeText(this, "SuperVINS VIO failed to start — check logs", Toast.LENGTH_LONG).show()
                    syncVioPointsAndPreScanUi()
                    renderWizard()
                    return@ensureVio
                }
                pendingScanStart = false
                if (!v.tracking) {
                    v.startTrackingSilent()
                    startWarmup()
                }
                syncVioPointsAndPreScanUi()
                renderWizard()
            }
        } else if (!cur.tracking) {
            cur.startTrackingSilent()
            startWarmup()
            syncVioPointsAndPreScanUi()
            renderWizard()
        }
        Toast.makeText(
            this,
            "Pre-scan started (laser OFF) — orbit object for clean HD photos, then tap Start Scan",
            Toast.LENGTH_SHORT,
        ).show()
    }

    private fun showPreScanVioDialog() {
        if (vioStarting) return
        val cur = vio ?: return
        if (cur.released || !cur.tracking) return
        val kfs = cur.loopAnchorCount
        val loops = cur.loopClosureCount
        val prePhotos = preScanPhotoSession?.savedCount ?: 0

        val dp = resources.displayMetrics.density
        fun px(v: Float) = (v * dp).toInt()
        fun rounded(fill: Int, stroke: Int = 0, r: Float = 14f) =
            android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = r * dp
                setColor(fill)
                if (stroke != 0) setStroke(px(1f).coerceAtLeast(1), stroke)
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
            setPadding(px(18f), px(10f), px(18f), px(22f))
        }
        sheet.addView(View(this).apply {
            background = rounded(0x40FFFFFF, r = 99f)
            layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = px(12f)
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
            text = "Pre-Scan HD Photos"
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

        // Stats card
        val card = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(0xFF161B27.toInt(), 0x1EFFFFFF, r = 14f)
            setPadding(px(14f), px(12f), px(14f), px(12f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = px(14f)
            }
        }
        val phTag = if (prePhotos > 0) " · $prePhotos HD photos" else ""
        card.addView(TextView(this).apply {
            text = "$kfs KFs · $loops loops$phTag"
            textSize = 13.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
        })
        card.addView(TextView(this).apply {
            text = "Laser stays OFF for clean HD photos. Tap Start Scan when ready to sweep with the laser."
            textSize = 12f
            setTextColor(0xFF94A3B8.toInt())
            setPadding(0, px(5f), 0, 0)
        })
        sheet.addView(card)

        fun sheetBtn(label: String, fill: Int, stroke: Int, textCol: Int, onClick: () -> Unit): TextView = TextView(this).apply {
            text = label
            textSize = 13.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(textCol)
            gravity = Gravity.CENTER
            background = rounded(fill, stroke, r = 12f)
            setPadding(px(14f), px(12f), px(14f), px(12f))
            isClickable = true
            isFocusable = true
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(8f)
            }
            setOnClickListener {
                dlg.dismiss()
                onClick()
            }
        }

        sheet.addView(sheetBtn("Keep Capturing Photos", 0xFF6366F1.toInt(), 0xFF818CF8.toInt(), Color.WHITE) {
            preScanVioActive = true
            ensurePreScanPhotoCaptureActive()
            syncSplatCameraMode()
            syncVioPointsAndPreScanUi()
            renderWizard()
        })

        val secondaryRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(8f)
            }
        }
        val clearBtn = sheetBtn("Clear Photos & KFs", 0x16FFFFFF, 0x22FFFFFF, 0xFFE2E8F0.toInt()) {
            preScanVioActive = true
            clearVioMemoryForPreScan()
            renderWizard()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(6f) }
        }
        val stopBtn = sheetBtn("Stop VIO", 0x28F43F5E, 0x66F43F5E, 0xFFFDA4AF.toInt()) {
            preScanVioActive = false
            processor.preScanVioActive = false
            clearPreScanPhotos(deleteFiles = true)
            if (vio?.tracking == true) toggleVioTracking()
            syncSplatCameraMode()
            syncVioPointsAndPreScanUi()
            renderWizard()
        }.apply {
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginStart = px(6f) }
        }
        secondaryRow.addView(clearBtn)
        secondaryRow.addView(stopBtn)
        sheet.addView(secondaryRow)

        dlg.setContentView(sheet)
        dlg.show()
        (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
    }

    private fun syncZuptToggleUi(cfg: ZuptCalibration.Config = ZuptCalibration.load(filesDir)) {
        cachedZuptEnabled = cfg.enabled
        val dp = resources.displayMetrics.density
        val bg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 6f * dp
            if (cfg.enabled) {
                setColor(0xCC14532D.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFF34D399.toInt())
            } else {
                setColor(0xCC451A1A.toInt())
                setStroke((1.2f * dp).toInt().coerceAtLeast(1), 0xFFF87171.toInt())
            }
        }
        b.zuptToggleButton.background = bg
        b.zuptToggleButton.text = if (cfg.enabled) "ZUPT: ON" else "ZUPT: OFF"
        b.zuptToggleButton.setTextColor(if (cfg.enabled) 0xFFD1FAE5.toInt() else 0xFFFECACA.toInt())
    }

    private fun toggleZuptEnabled() {
        val next = ZuptCalibration.setEnabled(filesDir, !ZuptCalibration.isEnabled(filesDir))
        vio?.applyZuptConfig(next)
        syncZuptToggleUi(next)
        android.util.Log.i("ZuptCalibration", "Quick toggle -> ${next.summary()}")
        val msg = if (next.enabled) {
            val src = if (next.autoAdjust) "Auto" else "Manual"
            val kind = if (next.sigmaPosM > 0.0) "Full" else "Vel-only"
            "ZUPT ON ($src · $kind)"
        } else {
            "ZUPT OFF — unconstrained VIO"
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    /**
     * 5-cycle **Hold Still vs. Very Slow Creep** ZUPT calibration with a live sensitivity slider
     * and mode selector (`Full` / `Vel-only` / `Off`) that update SuperVINS in real time while
     * the dialog is open.
     */
    private fun showZuptCalibrationDialog() {
        if (zuptCalibDialog?.isShowing == true || imuTrustCalibDialog?.isShowing == true) return
        if (captureActive || focusCurveActive || fullRigCalibActive) {
            Toast.makeText(this, "Finish the current capture or calibration first.", Toast.LENGTH_SHORT).show()
            return
        }
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()

        val imuFloor = ZuptCalibration.readImuNoiseFloor(filesDir)
        var activeCfg = ZuptCalibration.load(filesDir)

        val scroll = android.widget.ScrollView(this)
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(18), px(12), px(18), px(6))
        }
        scroll.addView(col)

        val phaseBanner = TextView(this).apply {
            textSize = 18f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(px(12), px(9), px(12), px(9))
            setBackgroundColor(0xFF263238.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            text = "Starting SuperVINS VIO…"
        }
        col.addView(phaseBanner)

        // Live optical/VIO speed coach banner shown during calibration staging, countdown & recording.
        val speedBanner = TextView(this).apply {
            textSize = 15f
            typeface = android.graphics.Typeface.MONOSPACE
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(px(10), px(7), px(10), px(7))
            setBackgroundColor(0xFF1E293B.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            text = "SPEED: 0.0 cm/s"
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(5) }
        }
        col.addView(speedBanner)

        val liveStatusBadge = TextView(this).apply {
            textSize = 14f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(px(10), px(7), px(10), px(7))
            setBackgroundColor(0xFF37474F.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            text = "○ Waiting for VIO…"
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(6) }
        }
        col.addView(liveStatusBadge)

        val progress = android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            progress = 0
            setPadding(0, px(8), 0, px(2))
        }
        col.addView(progress)

        val liveMetrics = TextView(this).apply {
            textSize = 11.5f
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding(0, px(4), 0, px(4))
            text = "Waiting for VIO initialization…"
        }
        col.addView(liveMetrics)

        val controlsGroup = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        col.addView(controlsGroup)

        var baseSnapshotCfg = activeCfg
        var updatingSliders = false

        fun makeHelpText(msg: String): TextView = TextView(this).apply {
            text = msg
            textSize = 11f
            setTextColor(0xFFB0BEC5.toInt())
            setPadding(0, 0, 0, px(6))
        }

        // Master ZUPT On/Off switch: cleanly toggles ZUPT without erasing saved Auto/Manual or sigma_p settings.
        val masterSwitchRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(px(10), px(8), px(10), px(8))
            setBackgroundColor(0xFF14532D.toInt())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(6) }
        }
        val masterSwitchLabel = TextView(this).apply {
            text = "Zero-Velocity Update (ZUPT)"
            textSize = 14f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setTextColor(0xFFFFFFFF.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val masterSwitch = androidx.appcompat.widget.SwitchCompat(this).apply {
            isChecked = activeCfg.enabled
            text = if (activeCfg.enabled) "ON  " else "OFF "
            setTextColor(0xFFFFFFFF.toInt())
        }
        masterSwitchRow.addView(masterSwitchLabel)
        masterSwitchRow.addView(masterSwitch)
        controlsGroup.addView(masterSwitchRow)

        // Top source selector: Auto-Adjust (Live) vs Manual / Calibrated.
        val sourceRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, px(6), 0, px(2))
        }
        fun makeModeBtn(label: String): Button = Button(this).apply {
            text = label
            textSize = 12f
            isAllCaps = false
            layoutParams = LinearLayout.LayoutParams(0, px(36), 1f).apply {
                setMargins(px(2), 0, px(2), 0)
            }
        }
        val btnAuto = makeModeBtn("Auto-Adjust (Live)")
        val btnManual = makeModeBtn("Manual Sliders")
        sourceRow.addView(btnAuto)
        sourceRow.addView(btnManual)
        controlsGroup.addView(sourceRow)

        // Live ZUPT mode switcher: Full / Vel-only (when ZUPT is ON).
        val modeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            setPadding(0, px(2), 0, px(4))
        }
        val btnFull = makeModeBtn("Full ZUPT")
        val btnVelOnly = makeModeBtn("Vel-only")
        modeRow.addView(btnFull)
        modeRow.addView(btnVelOnly)
        controlsGroup.addView(modeRow)

        val autoLockNotice = TextView(this).apply {
            textSize = 11.5f
            setTextColor(0xFF81D4FA.toInt())
            setPadding(px(6), px(4), px(6), px(4))
            setBackgroundColor(0x220277BD)
            text = "Auto-Adjust ON — manual sliders are disabled. Live metric flow, noise-floor adapter & lock-anchor override manual thresholds automatically."
        }
        controlsGroup.addView(autoLockNotice)

        val manualControlsContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        controlsGroup.addView(manualControlsContainer)

        // 1. Master Sensitivity Slider (0.30x .. 2.50x in 0.05x steps -> progress 0..44).
        val sensLabel = TextView(this).apply {
            textSize = 13.5f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(0, px(8), 0, px(2))
        }
        manualControlsContainer.addView(sensLabel)

        fun scaleToProgress(scale: Double): Int =
            (((scale.coerceIn(ZuptCalibration.MIN_SENSITIVITY_SCALE, ZuptCalibration.MAX_SENSITIVITY_SCALE) -
                ZuptCalibration.MIN_SENSITIVITY_SCALE) / 0.05).roundToInt()).coerceIn(0, 44)

        fun progressToScale(prog: Int): Double =
            (ZuptCalibration.MIN_SENSITIVITY_SCALE + prog.coerceIn(0, 44) * 0.05)
                .coerceIn(ZuptCalibration.MIN_SENSITIVITY_SCALE, ZuptCalibration.MAX_SENSITIVITY_SCALE)

        val sensSeek = SeekBar(this).apply {
            this.max = 44
            this.progress = scaleToProgress(activeCfg.clampedSensitivity())
        }
        manualControlsContainer.addView(sensSeek)

        val sensHints = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            val lp = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            addView(TextView(this@MainActivity).apply {
                text = "◀ Strict (breaks faster)"
                textSize = 11f
                layoutParams = lp
            })
            addView(TextView(this@MainActivity).apply {
                text = "Locks easier ▶"
                textSize = 11f
                gravity = Gravity.END
                layoutParams = lp
            })
        }
        manualControlsContainer.addView(sensHints)
        manualControlsContainer.addView(makeHelpText("Scales all manual motion cutoffs together. Left = breaks ZUPT faster on tiny creep; right = locks easier under hand tremor."))

        // 2. Fine Adjustments header + collapsible container (collapsed when Auto-Adjust is ON so viewfinder stays open).
        var fineExpanded = !activeCfg.autoAdjust
        val fineHeaderRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(0, px(6), 0, px(2))
        }
        val fineToggleText = TextView(this).apply {
            text = if (fineExpanded) "▾ Fine Adjustments" else "▸ Fine Adjustments"
            textSize = 13f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val btnResetFine = Button(this).apply {
            text = "Reset 1.00×"
            textSize = 11f
            isAllCaps = false
            setPadding(px(10), 0, px(10), 0)
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, px(32))
        }
        fineHeaderRow.addView(fineToggleText)
        fineHeaderRow.addView(btnResetFine)
        manualControlsContainer.addView(fineHeaderRow)

        val fineContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(8), px(4), px(4), px(2))
            setBackgroundColor(0x18FFFFFF)
            visibility = if (fineExpanded) View.VISIBLE else View.GONE
        }
        manualControlsContainer.addView(fineContainer)

        fineToggleText.setOnClickListener {
            fineExpanded = !fineExpanded
            fineContainer.visibility = if (fineExpanded) View.VISIBLE else View.GONE
            fineToggleText.text = if (fineExpanded) "▾ Fine Adjustments" else "▸ Fine Adjustments"
        }

        fun makeFineSlider(maxSteps: Int, help: String): Pair<TextView, SeekBar> {
            val lbl = TextView(this).apply {
                textSize = 12f
                setTypeface(typeface, android.graphics.Typeface.BOLD)
                setPadding(0, px(3), 0, 0)
            }
            val sb = SeekBar(this).apply { this.max = maxSteps }
            fineContainer.addView(lbl)
            fineContainer.addView(sb)
            fineContainer.addView(makeHelpText(help))
            return lbl to sb
        }

        // Fine 1: Visual Flow Cutoff (1.0 .. 25.0 px/s, step 0.5 -> 0..48)
        val (flowLabel, flowSeek) = makeFineSlider(
            48,
            "Camera translation limit (coherent px/s). Lower breaks ZUPT on slower straight or closer/back creep; higher tolerates more handheld sway.",
        )
        // Fine 2: Gyro Rotation Cutoff (0.8 .. 10.0 deg/s, step 0.2 -> 0..46)
        val (gyroLabel, gyroSeek) = makeFineSlider(
            46,
            "Allowed wrist rotation while locked (°/s, floored by IMU calibration). Raise if hand wobble breaks ZUPT; lower to release faster on slow arcs.",
        )
        // Fine 3: Accel Vibration Cutoff (0.05 .. 0.40 m/s², step 0.01 -> 0..35)
        val (accLabel, accSeek) = makeFineSlider(
            35,
            "Allowed accelerometer shake while still (m/s², floored by IMU calibration). Raise if hand tremor breaks ZUPT; lower to catch sudden starts sooner.",
        )
        // Fine 4: Velocity Lock Strength sigma_v (5 .. 40 mm/s, step 1 -> 0..35)
        val (velSigmaLabel, velSigmaSeek) = makeFineSlider(
            35,
            "How firmly ZUPT pulls VIO velocity to 0 when locked. Lower = firmer stop against stationary drift; higher = gentler pull.",
        )
        // Fine 5: Position Hold Strength sigma_p (0 = Off, 1..14 = 2..15 mm)
        val (posSigmaLabel, posSigmaSeek) = makeFineSlider(
            14,
            "How firmly ZUPT pins consecutive still frames together. Lower = tighter position lock; 0 (Off) = velocity-only ZUPT with no position clamp.",
        )

        val instructions = TextView(this).apply {
            textSize = 11.5f
            setPadding(0, px(6), 0, px(4))
            text = "Tap ChArUco Auto-Tune to open the live board viewfinder, line up your board until corners lock, then tap Start (40 s) to replay SuperVINS across 15 ZUPT configs against 0.2 mm optical ground truth."
        }
        controlsGroup.addView(instructions)

        val resultView = TextView(this).apply {
            textSize = 11.5f
            setPadding(0, px(2), 0, px(4))
            visibility = View.VISIBLE
        }
        controlsGroup.addView(resultView)

        var running = false
        var boardTuneStaging = false
        var boardTuneCountdown = false
        var boardTuneRecording = false
        var boardTuneSolving = false
        var finished = false
        var startWallMs = 0L
        var countdownStartMs = 0L
        var lastPhaseIdx = -1
        var failureNote: String? = null
        var lastAutoTuneScorecard: String? = null
        var lastRecordedSample: ZuptCalibration.MotionSample? = null
        val stillSamples = ArrayList<ZuptCalibration.MotionSample>(256)
        val slowMoveSamples = ArrayList<ZuptCalibration.MotionSample>(320)
        val gtLock = Any()
        val gtTsList = ArrayList<Double>(1400)
        val gtXyzList = ArrayList<Double>(4200)
        var cfgBeforeBoardTune = activeCfg
        // Rolling 0.25 s optical board-speed ring (mm -> cm/s) for live pacing feedback.
        val speedRingCap = 14
        val speedRingTs = DoubleArray(speedRingCap)
        val speedRingX = DoubleArray(speedRingCap)
        val speedRingY = DoubleArray(speedRingCap)
        val speedRingZ = DoubleArray(speedRingCap)
        var speedRingCount = 0
        var speedRingHead = 0
        var smoothSpeedCmS = Double.NaN
        var smoothSpeedFromBoard = false

        fun flowToProg(pxps: Double): Int = (((pxps.coerceIn(1.0, 25.0) - 1.0) / 0.5).roundToInt()).coerceIn(0, 48)
        fun progToFlow(p: Int): Double = 1.0 + p.coerceIn(0, 48) * 0.5

        fun gyroDegToProg(deg: Double): Int = (((deg.coerceIn(0.8, 10.0) - 0.8) / 0.2).roundToInt()).coerceIn(0, 46)
        fun progToGyroDeg(p: Int): Double = 0.8 + p.coerceIn(0, 46) * 0.2

        fun accToProg(acc: Double): Int = (((acc.coerceIn(0.05, 0.40) - 0.05) / 0.01).roundToInt()).coerceIn(0, 35)
        fun progToAcc(p: Int): Double = 0.05 + p.coerceIn(0, 35) * 0.01

        fun velSigmaToProg(mps: Double): Int = ((mps * 1000.0).roundToInt() - 5).coerceIn(0, 35)
        fun progToVelSigma(p: Int): Double = (5 + p.coerceIn(0, 35)) / 1000.0

        fun posSigmaToProg(m: Double): Int =
            if (m <= 0.0005) 0 else ((m * 1000.0).roundToInt() - 1).coerceIn(1, 14)
        fun progToPosSigma(p: Int): Double =
            if (p <= 0) 0.0 else (p.coerceIn(1, 14) + 1) / 1000.0

        fun refreshControls() {
            updatingSliders = true
            try {
                val s = activeCfg.clampedSensitivity()
                val effGyroDeg = activeCfg.effectiveMeanGyroRadps(imuFloor) * (180.0 / kotlin.math.PI)
                val effPeakDeg = activeCfg.effectivePeakGyroRadps(imuFloor) * (180.0 / kotlin.math.PI)
                val effAcc = activeCfg.effectiveAccStdMps2(imuFloor)
                val effCoh = activeCfg.effectiveFlowCohRatePxps()
                val effMed = activeCfg.effectiveFlowMedRatePxps()
                val effP75 = activeCfg.effectiveFlowP75RatePxps()

                sensLabel.text = String.format(
                    Locale.US,
                    "Master Sensitivity: %.2f×  (gyro ≤%.2f°/s · coh ≤%.1f px/s)",
                    s, effGyroDeg, effCoh,
                )
                flowLabel.text = String.format(
                    Locale.US,
                    "Visual Flow Cutoff: %.1f px/s  (med ≤%.1f · p75 ≤%.1f)",
                    effCoh, effMed, effP75,
                )
                gyroLabel.text = String.format(
                    Locale.US,
                    "Gyro Rotation Cutoff: %.2f°/s  (peak ≤%.2f°/s)",
                    effGyroDeg, effPeakDeg,
                )
                accLabel.text = String.format(Locale.US, "Accel Vibration Cutoff: %.2f m/s²", effAcc)
                velSigmaLabel.text = String.format(Locale.US, "Velocity Lock Strength (σ_v): %.0f mm/s", activeCfg.sigmaVelMps * 1000.0)
                posSigmaLabel.text = if (activeCfg.sigmaPosM <= 0.0005) {
                    "Position Hold Strength (σ_p): Off (velocity-only)"
                } else {
                    String.format(Locale.US, "Position Hold Strength (σ_p): %.0f mm", activeCfg.sigmaPosM * 1000.0)
                }

                sensSeek.progress = scaleToProgress(s)
                flowSeek.progress = flowToProg(effCoh)
                gyroSeek.progress = gyroDegToProg(effGyroDeg)
                accSeek.progress = accToProg(effAcc)
                velSigmaSeek.progress = velSigmaToProg(activeCfg.sigmaVelMps)
                posSigmaSeek.progress = posSigmaToProg(activeCfg.sigmaPosM)

                masterSwitch.isChecked = activeCfg.enabled
                masterSwitch.isEnabled = !running
                masterSwitch.text = if (activeCfg.enabled) "ON  " else "OFF "
                masterSwitchRow.setBackgroundColor(if (activeCfg.enabled) 0xFF14532D.toInt() else 0xFF451A1A.toInt())
                masterSwitchRow.alpha = if (running) 0.45f else 1.0f

                val isFull = activeCfg.sigmaPosM > 0.0
                val isVel = activeCfg.sigmaPosM <= 0.0
                val controlsActive = !running && activeCfg.enabled
                fun styleBtn(b: Button, selected: Boolean, activeColor: Int) {
                    b.setBackgroundColor(if (selected) activeColor else 0xFF37474F.toInt())
                    b.setTextColor(0xFFFFFFFF.toInt())
                    b.isEnabled = controlsActive
                    b.alpha = if (controlsActive) 1.0f else 0.35f
                }
                styleBtn(btnAuto, activeCfg.autoAdjust, 0xFF0277BD.toInt())
                styleBtn(btnManual, !activeCfg.autoAdjust, 0xFF2E7D32.toInt())
                styleBtn(btnFull, isFull, 0xFF1B5E20.toInt())
                styleBtn(btnVelOnly, isVel, 0xFF00695C.toInt())

                val manualEditable = !running && activeCfg.enabled && !activeCfg.autoAdjust
                if (!activeCfg.enabled) {
                    autoLockNotice.visibility = View.VISIBLE
                    autoLockNotice.setTextColor(0xFFFFCDD2.toInt())
                    autoLockNotice.setBackgroundColor(0x28EF5350)
                    autoLockNotice.text = "ZUPT is OFF — SuperVINS runs completely unconstrained. Your Auto/Manual & slider settings are preserved and restored when switched back ON."
                } else if (activeCfg.autoAdjust) {
                    autoLockNotice.visibility = View.VISIBLE
                    autoLockNotice.setTextColor(0xFF81D4FA.toInt())
                    autoLockNotice.setBackgroundColor(0x220277BD)
                    autoLockNotice.text = "Auto-Adjust ON — manual sliders are disabled. Live metric flow, noise-floor adapter & lock-anchor override manual thresholds automatically."
                } else {
                    autoLockNotice.visibility = View.GONE
                }
                manualControlsContainer.alpha = if (manualEditable) 1.0f else 0.35f
                btnResetFine.isEnabled = manualEditable
                for (sb in listOf(sensSeek, flowSeek, gyroSeek, accSeek, velSigmaSeek, posSigmaSeek)) {
                    sb.isEnabled = manualEditable
                }

                val lines = StringBuilder()
                failureNote?.let { lines.append(it).append("\n\n") }
                lastAutoTuneScorecard?.let { lines.append(it).append("\n\n") }
                lines.append(activeCfg.summary(imuFloor))
                if (activeCfg.note.isNotBlank()) lines.append('\n').append(activeCfg.note)
                if (activeCfg.diagnostics.isNotBlank()) lines.append('\n').append(activeCfg.diagnostics)
                resultView.text = lines.toString()
            } finally {
                updatingSliders = false
            }
        }

        fun applyLiveConfig(saveToDisk: Boolean) {
            failureNote = null
            if (!activeCfg.autoAdjust && stillSamples.isNotEmpty() && slowMoveSamples.isNotEmpty()) {
                activeCfg = activeCfg.reEvaluate(stillSamples, slowMoveSamples, imuFloor)
            }
            if (!running) {
                vio?.applyZuptConfig(activeCfg)
            }
            if (saveToDisk) {
                ZuptCalibration.save(filesDir, activeCfg)
                android.util.Log.i("ZuptCalibration", "Live config saved: ${activeCfg.summary(imuFloor)}")
            }
            syncZuptToggleUi(activeCfg)
            refreshControls()
        }

        fun bindLiveSeek(sb: SeekBar, onChange: (Int) -> Unit) {
            sb.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, prog: Int, fromUser: Boolean) {
                    if (!fromUser || running || updatingSliders || !activeCfg.enabled || activeCfg.autoAdjust) return
                    onChange(prog)
                    applyLiveConfig(saveToDisk = false)
                }

                override fun onStartTrackingTouch(seekBar: SeekBar?) {}

                override fun onStopTrackingTouch(seekBar: SeekBar?) {
                    if (running || updatingSliders || !activeCfg.enabled || activeCfg.autoAdjust) return
                    applyLiveConfig(saveToDisk = true)
                }
            })
        }

        masterSwitch.setOnCheckedChangeListener { _, isChecked ->
            if (updatingSliders || running) return@setOnCheckedChangeListener
            activeCfg = activeCfg.copy(enabled = isChecked)
            applyLiveConfig(saveToDisk = true)
        }

        btnAuto.setOnClickListener {
            if (running || !activeCfg.enabled) return@setOnClickListener
            activeCfg = activeCfg.copy(autoAdjust = true)
            applyLiveConfig(saveToDisk = true)
        }
        btnManual.setOnClickListener {
            if (running || !activeCfg.enabled) return@setOnClickListener
            activeCfg = activeCfg.copy(autoAdjust = false)
            applyLiveConfig(saveToDisk = true)
        }

        bindLiveSeek(sensSeek) { prog ->
            activeCfg = activeCfg.copy(sensitivityScale = progressToScale(prog))
        }
        bindLiveSeek(flowSeek) { prog ->
            activeCfg = activeCfg.withEffectiveFlowCohRate(progToFlow(prog), imuFloor)
        }
        bindLiveSeek(gyroSeek) { prog ->
            activeCfg = activeCfg.withEffectiveMeanGyroDeg(progToGyroDeg(prog), imuFloor)
        }
        bindLiveSeek(accSeek) { prog ->
            activeCfg = activeCfg.withEffectiveAccStd(progToAcc(prog), imuFloor)
        }
        bindLiveSeek(velSigmaSeek) { prog ->
            activeCfg = activeCfg.copy(sigmaVelMps = progToVelSigma(prog))
        }
        bindLiveSeek(posSigmaSeek) { prog ->
            activeCfg = activeCfg.copy(sigmaPosM = progToPosSigma(prog))
        }

        btnResetFine.setOnClickListener {
            if (running || !activeCfg.enabled || activeCfg.autoAdjust) return@setOnClickListener
            activeCfg = baseSnapshotCfg.copy(autoAdjust = false, sensitivityScale = 1.0)
            applyLiveConfig(saveToDisk = true)
        }

        btnFull.setOnClickListener {
            if (running || !activeCfg.enabled) return@setOnClickListener
            val keepPos = if (activeCfg.sigmaPosM > 0.0005) activeCfg.sigmaPosM else 0.006
            activeCfg = activeCfg.copy(sigmaPosM = keepPos)
            applyLiveConfig(saveToDisk = true)
        }
        btnVelOnly.setOnClickListener {
            if (running || !activeCfg.enabled) return@setOnClickListener
            activeCfg = activeCfg.copy(sigmaPosM = 0.0)
            applyLiveConfig(saveToDisk = true)
        }

        refreshControls()

        // Ensure VIO is running and apply the live ZUPT config immediately so the slider works live.
        ensureVio {
            val v = vio ?: return@ensureVio
            if (!v.tracking) {
                v.warmupDone = false
                v.startTrackingSilent()
            }
            v.applyZuptConfig(if (running) ZuptCalibration.disabledForCalibration() else activeCfg)
        }

        // 10 phases = 5 cycles of [STILL (8.0 s), VERY SLOW CREEP (8.0 s)] after a 3.0 s prep countdown.
        val prepCountdownMs = 3000L
        val totalCycleMs = ZuptCalibration.STILL_MS + ZuptCalibration.SLOW_MOVE_MS
        val totalDurationMs = totalCycleMs * ZuptCalibration.CYCLES

        // 5-phase 40.0 s ChArUco Instrumental Auto-Tune sweep (8.0 s per move, starts after 3.0 s prep countdown):
        // [0..8s] init circle, [8..16s] hold still, [16..24s] very slow creep,
        // [24..32s] slow arc + up/down, [32..40s] return & hold still.
        val boardPhaseEndsMs = longArrayOf(8000L, 16000L, 24000L, 32000L, 40000L)
        val boardPhasePrompts = arrayOf(
            "1/5 · GENTLE CIRCLE over board",
            "2/5 · HOLD STILL over board",
            "3/5 · VERY SLOW CREEP (1-2.5 cm/s)",
            "4/5 · SLOW ARC + UP/DOWN",
            "5/5 · RETURN & HOLD STILL",
        )
        val boardPhaseShortNext = arrayOf(
            "Gentle circle",
            "Hold still",
            "Slow creep 1-2.5 cm/s",
            "Slow arc + up/down",
            "Hold still",
        )
        val boardPhaseColors = intArrayOf(
            0xFF0277BD.toInt(),
            0xFF00695C.toInt(),
            0xFFE65100.toInt(),
            0xFFEF6C00.toInt(),
            0xFF00695C.toInt(),
        )
        val boardTotalMs = boardPhaseEndsMs.last()

        val dlg = AlertDialog.Builder(this)
            .setTitle("ZUPT Auto-Tune & Live Sensitivity")
            .setView(scroll)
            .setPositiveButton("ChArUco Auto-Tune", null)
            .setNeutralButton("5-Cycle (No Board)", null)
            .setNegativeButton("Close", null)
            .create()
        dlg.setCanceledOnTouchOutside(false)

        fun setCompactHudMode(compact: Boolean) {
            controlsGroup.visibility = if (compact) View.GONE else View.VISIBLE
            dlg.window?.let { w ->
                w.setGravity(Gravity.BOTTOM)
                w.setDimAmount(if (compact) 0.0f else 0.12f)
            }
        }

        fun enterBoardAutoTuneStaging() {
            val v = vio
            if (v == null || !v.initialized) {
                Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
                return
            }
            boardTuneStaging = true
            boardTuneCountdown = false
            boardTuneRecording = false
            boardTuneSolving = false
            running = false
            finished = false
            progress.progress = 0
            speedBanner.visibility = View.VISIBLE
            setCompactHudMode(true)
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Start (40 s)"
                isEnabled = processor.results.latest()?.flag(FrameResult.H.DETECTED) == true
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Back"
                isEnabled = true
            }
        }

        fun exitBoardAutoTuneStaging() {
            boardTuneStaging = false
            boardTuneCountdown = false
            speedBanner.visibility = View.GONE
            setCompactHudMode(false)
            progress.progress = 0
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = if (lastAutoTuneScorecard != null) "Redo Auto-Tune" else "ChArUco Auto-Tune"
                isEnabled = vio?.initialized == true
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "5-Cycle (No Board)"
                isEnabled = vio?.initialized == true
            }
        }

        fun cancelBoardAutoTuneRecording() {
            boardTuneCountdown = false
            boardTuneRecording = false
            running = false
            zuptGtSampleHook = null
            vio?.cancelZuptAutoTune()
            vio?.applyZuptConfig(cfgBeforeBoardTune)
            boardTuneStaging = true
            progress.progress = 0
            speedBanner.visibility = View.VISIBLE
            setCompactHudMode(true)
            refreshControls()
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Start (40 s)"
                isEnabled = processor.results.latest()?.flag(FrameResult.H.DETECTED) == true
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Back"
                isEnabled = true
            }
        }

        fun cancelFiveCycleRun() {
            running = false
            finished = false
            vio?.applyZuptConfig(activeCfg)
            speedBanner.visibility = View.GONE
            progress.progress = 0
            refreshControls()
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = if (lastAutoTuneScorecard != null) "Redo Auto-Tune" else "ChArUco Auto-Tune"
                isEnabled = vio?.initialized == true
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "5-Cycle (No Board)"
                isEnabled = vio?.initialized == true
            }
        }

        fun beginBoardCaptureNow() {
            val v = vio ?: return
            cfgBeforeBoardTune = activeCfg
            synchronized(gtLock) {
                gtTsList.clear()
                gtXyzList.clear()
            }
            failureNote = null
            lastAutoTuneScorecard = null
            v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
            v.startZuptAutoTuneRecord()
            zuptGtSampleHook = { r ->
                if (r.flag(FrameResult.H.DETECTED)) {
                    val rms = r[FrameResult.H.REPROJ_RMS].toDouble()
                    val cx = r[FrameResult.H.CAM_X].toDouble()
                    val cy = r[FrameResult.H.CAM_Y].toDouble()
                    val cz = r[FrameResult.H.CAM_Z].toDouble()
                    val tdShift = if (v.stereoVioCamera != null) v.stereoUwMinusWideTdSec else 0.0
                    val ts = r.timestampNs * 1e-9 - tdShift
                    if (ts > 0.0 && cx.isFinite() && cy.isFinite() && cz.isFinite() &&
                        (!rms.isFinite() || rms <= 1.5) && kotlin.math.abs(cz) > 50.0
                    ) {
                        synchronized(gtLock) {
                            if (gtTsList.isEmpty() || ts > gtTsList.last()) {
                                gtTsList.add(ts)
                                gtXyzList.add(cx * 0.001)
                                gtXyzList.add(cy * 0.001)
                                gtXyzList.add(cz * 0.001)
                            }
                        }
                    }
                }
            }
            boardTuneCountdown = false
            boardTuneRecording = true
            boardTuneSolving = false
            lastPhaseIdx = -1
            startWallMs = android.os.SystemClock.elapsedRealtime()
            progress.progress = 0
            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Recording 40 s…"
                isEnabled = false
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
        }

        fun startBoardAutoTune() {
            val v = vio
            if (v == null || !v.initialized) {
                Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
                return
            }
            val latestR = processor.results.latest()
            if (latestR?.flag(FrameResult.H.DETECTED) != true) {
                Toast.makeText(this, "Point camera at your ChArUco board until corners lock first.", Toast.LENGTH_SHORT).show()
                return
            }
            cfgBeforeBoardTune = activeCfg
            running = true
            boardTuneStaging = false
            boardTuneCountdown = true
            boardTuneRecording = false
            boardTuneSolving = false
            finished = false
            lastPhaseIdx = -1
            countdownStartMs = android.os.SystemClock.elapsedRealtime()
            progress.progress = 0
            speedBanner.visibility = View.VISIBLE
            setCompactHudMode(true)
            refreshControls()
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Starting…"
                isEnabled = false
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
        }

        fun startRun() {
            val v = vio
            if (v == null || !v.initialized) {
                Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
                return
            }
            v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
            stillSamples.clear()
            slowMoveSamples.clear()
            lastRecordedSample = null
            failureNote = null
            lastAutoTuneScorecard = null
            running = true
            boardTuneStaging = false
            boardTuneCountdown = false
            boardTuneRecording = false
            boardTuneSolving = false
            finished = false
            lastPhaseIdx = -1
            startWallMs = android.os.SystemClock.elapsedRealtime()
            progress.progress = 0
            speedBanner.visibility = View.VISIBLE
            refreshControls()
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = false
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
        }

        val tick = object : Runnable {
            override fun run() {
                if (!dlg.isShowing) return
                val v = vio
                val m = v?.getMotionMetrics()
                val latestR = processor.results.latest()
                val boardSeen = latestR?.flag(FrameResult.H.DETECTED) == true
                val boardCorners = latestR?.get(FrameResult.H.N_CORNERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
                val boardMarkers = latestR?.get(FrameResult.H.N_MARKERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
                val boardRms = latestR?.get(FrameResult.H.REPROJ_RMS)?.takeIf { it.isFinite() } ?: Float.NaN
                val gtCollected = synchronized(gtLock) { gtTsList.size }

                // Update live 0.25 s optical board speed (cm/s) from ChArUco CAM_X/Y/Z; fall back to VIO speed.
                var instantBoardCmS = Double.NaN
                if (latestR != null && boardSeen) {
                    val ts = latestR.timestampNs * 1e-9
                    val bx = latestR[FrameResult.H.CAM_X].toDouble()
                    val by = latestR[FrameResult.H.CAM_Y].toDouble()
                    val bz = latestR[FrameResult.H.CAM_Z].toDouble()
                    if (ts > 0.0 && bx.isFinite() && by.isFinite() && bz.isFinite()) {
                        val lastIdx = (speedRingHead - 1 + speedRingCap) % speedRingCap
                        if (speedRingCount == 0 || ts > speedRingTs[lastIdx] + 1e-4) {
                            speedRingTs[speedRingHead] = ts
                            speedRingX[speedRingHead] = bx
                            speedRingY[speedRingHead] = by
                            speedRingZ[speedRingHead] = bz
                            speedRingHead = (speedRingHead + 1) % speedRingCap
                            if (speedRingCount < speedRingCap) speedRingCount++
                        }
                        var refIdx = -1
                        var bestDiff = Double.MAX_VALUE
                        for (k in 0 until speedRingCount) {
                            val idx = (speedRingHead - 1 - k + speedRingCap) % speedRingCap
                            val dt = ts - speedRingTs[idx]
                            if (dt in 0.16..0.45) {
                                val diff = kotlin.math.abs(dt - 0.25)
                                if (diff < bestDiff) {
                                    bestDiff = diff
                                    refIdx = idx
                                }
                            }
                        }
                        if (refIdx >= 0) {
                            val dt = ts - speedRingTs[refIdx]
                            val dx = bx - speedRingX[refIdx]
                            val dy = by - speedRingY[refIdx]
                            val dz = bz - speedRingZ[refIdx]
                            val spd = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz) / (dt * 10.0)
                            if (spd.isFinite() && spd < 250.0) {
                                instantBoardCmS = spd
                            }
                        }
                    }
                }
                val vioSpeedCmS = (v?.velocityNorm() ?: 0.0) * 100.0
                if (instantBoardCmS.isFinite()) {
                    smoothSpeedCmS = if (smoothSpeedCmS.isFinite()) 0.65 * smoothSpeedCmS + 0.35 * instantBoardCmS else instantBoardCmS
                    smoothSpeedFromBoard = true
                } else {
                    smoothSpeedCmS = if (smoothSpeedCmS.isFinite()) 0.65 * smoothSpeedCmS + 0.35 * vioSpeedCmS else vioSpeedCmS
                    smoothSpeedFromBoard = false
                }
                val liveSpdCmS = if (smoothSpeedCmS.isFinite()) smoothSpeedCmS else vioSpeedCmS
                val spdSrc = if (smoothSpeedFromBoard) "board" else "VIO"

                fun renderSpeedCoach(minCmS: Double, maxCmS: Double, label: String, stillOnly: Boolean = false) {
                    speedBanner.visibility = View.VISIBLE
                    if (stillOnly) {
                        val ok = liveSpdCmS <= maxCmS
                        speedBanner.setBackgroundColor(if (ok) 0xFF1B5E20.toInt() else 0xFFE65100.toInt())
                        speedBanner.text = String.format(
                            Locale.US,
                            "SPEED: %4.1f cm/s (%s) · Target <%s · %s",
                            liveSpdCmS, spdSrc, label,
                            if (ok) "✓ STILL" else "● Hold steadier",
                        )
                    } else {
                        val (bg, cue) = when {
                            liveSpdCmS < minCmS -> 0xFF0277BD.toInt() to "▲ Move slightly faster"
                            liveSpdCmS > maxCmS -> 0xFFB71C1C.toInt() to "▼ Slow down!"
                            else -> 0xFF1B5E20.toInt() to "✓ Perfect pace"
                        }
                        speedBanner.setBackgroundColor(bg)
                        speedBanner.text = String.format(
                            Locale.US,
                            "SPEED: %4.1f cm/s (%s) · Target %s · %s",
                            liveSpdCmS, spdSrc, label, cue,
                        )
                    }
                }

                if (m != null) {
                    val useAutoLive = activeCfg.autoAdjust && m.liveMaxFlowCohRatePxps > 0.0
                    val gyroDeg = m.meanGyroRadps * (180.0 / kotlin.math.PI)
                    val effGyroDeg = (if (useAutoLive && m.liveMaxMeanGyroRadps > 0.0) m.liveMaxMeanGyroRadps else activeCfg.effectiveMeanGyroRadps(imuFloor)) * (180.0 / kotlin.math.PI)
                    val effAcc = if (useAutoLive && m.liveMaxAccStdMps2 > 0.0) m.liveMaxAccStdMps2 else activeCfg.effectiveAccStdMps2(imuFloor)
                    val effCoh = if (useAutoLive) m.liveMaxFlowCohRatePxps else activeCfg.effectiveFlowCohRatePxps()
                    val effMed = if (useAutoLive && m.liveMaxFlowMedRatePxps > 0.0) m.liveMaxFlowMedRatePxps else activeCfg.effectiveFlowMedRatePxps()
                    val effP75 = if (useAutoLive && m.liveMaxFlowP75RatePxps > 0.0) m.liveMaxFlowP75RatePxps else activeCfg.effectiveFlowP75RatePxps()
                    val effAnchor = (0.45 * effCoh).coerceIn(1.5, 4.5)
                    val speedMmS = v.velocityNorm() * 1000.0
                    val visMmS = m.visSpeedMps * 1000.0
                    val depthCm = m.sceneDepthM * 100.0
                    val pathMm = v.traveledMeters() * 1000.0
                    val wPct = (m.zuptWeight * 100.0).roundToInt()
                    val srcTag = if (activeCfg.autoAdjust) "AUTO" else "MAN"

                    fun setSubtleStatusLine(text: String) {
                        liveStatusBadge.setBackgroundColor(0x00000000)
                        liveStatusBadge.textSize = 11.5f
                        liveStatusBadge.setTypeface(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.NORMAL)
                        liveStatusBadge.setTextColor(0xFFB0BEC5.toInt())
                        liveStatusBadge.setPadding(px(2), px(2), px(2), px(2))
                        liveStatusBadge.text = text
                    }

                    fun setColoredStatusBadge(bg: Int, text: String) {
                        liveStatusBadge.setBackgroundColor(bg)
                        liveStatusBadge.textSize = 14f
                        liveStatusBadge.setTypeface(android.graphics.Typeface.DEFAULT, android.graphics.Typeface.BOLD)
                        liveStatusBadge.setTextColor(0xFFFFFFFF.toInt())
                        liveStatusBadge.setPadding(px(10), px(7), px(10), px(7))
                        liveStatusBadge.text = text
                    }

                    if (boardTuneSolving) {
                        val (doneT, totT) = v.zuptAutoTuneProgress()
                        setColoredStatusBadge(
                            0xFF1565C0.toInt(),
                            String.format(
                                Locale.US,
                                "⚙ Replaying SuperVINS Ceres (%d / %d) · %d GT frames",
                                doneT, totT.coerceAtLeast(1), gtCollected,
                            ),
                        )
                    } else if (boardTuneCountdown) {
                        setSubtleStatusLine(
                            if (boardSeen) "Board: $boardCorners corners locked · getting ready"
                            else "Board: not seen (keep board in frame)",
                        )
                    } else if (boardTuneRecording) {
                        setSubtleStatusLine(
                            if (boardSeen) String.format(Locale.US, "Board: %d corners · %d GT frames", boardCorners, gtCollected)
                            else String.format(Locale.US, "Board: out of view · %d GT frames", gtCollected),
                        )
                    } else if (boardTuneStaging) {
                        setSubtleStatusLine(
                            when {
                                boardSeen -> String.format(
                                    Locale.US,
                                    "Board: %d corners (%.2f px) · 5 moves × 8 s: Circle → Still → Creep → Arc → Still",
                                    boardCorners, if (boardRms.isFinite()) boardRms else 0f,
                                )
                                boardMarkers > 0 -> "Board: $boardMarkers markers seen (hold flat & steady)"
                                else -> "Board: not seen yet · 3 s countdown before 40 s capture"
                            },
                        )
                    } else if (running) {
                        setSubtleStatusLine(
                            String.format(Locale.US, "Sampling (ZUPT paused) · %.0f mm traveled", pathMm),
                        )
                    } else if (!activeCfg.enabled) {
                        setColoredStatusBadge(
                            0xFF616161.toInt(),
                            String.format(Locale.US, "○ ZUPT OFF · %.1f mm/s · %.0f mm", speedMmS, pathMm),
                        )
                    } else if (m.zuptWeight >= 0.50 && activeCfg.sigmaPosM > 0.0) {
                        setColoredStatusBadge(
                            0xFF1B5E20.toInt(),
                            String.format(
                                Locale.US,
                                "● %s LOCKED (%d%%) · %.1f mm/s · %.0f cm · %.0f mm",
                                srcTag, wPct, speedMmS, depthCm, pathMm,
                            ),
                        )
                    } else if (m.zuptActive) {
                        setColoredStatusBadge(
                            0xFF00695C.toInt(),
                            String.format(
                                Locale.US,
                                "◐ %s SOFT (%d%% vel) · %.1f mm/s · %.0f cm · %.0f mm",
                                srcTag, wPct, speedMmS, depthCm, pathMm,
                            ),
                        )
                    } else {
                        val why = activeCfg.blockingReasons(m, imuFloor).ifEmpty { "settling" }
                        setColoredStatusBadge(
                            0xFFE65100.toInt(),
                            String.format(
                                Locale.US,
                                "○ %s MOVING (%s) · %.1f mm/s · %.0f cm · %.0f mm",
                                srcTag, why, speedMmS, depthCm, pathMm,
                            ),
                        )
                    }

                    val anchorStr = when {
                        m.anchorBroken -> "BROKEN"
                        m.anchorActive -> String.format(Locale.US, "%.1f/%.1f px", m.anchorDispPx, effAnchor)
                        else -> "—"
                    }
                    val boardStr = when {
                        boardSeen -> String.format(Locale.US, "✓ %d crn (%.2f px)", boardCorners, if (boardRms.isFinite()) boardRms else 0f)
                        boardMarkers > 0 -> "$boardMarkers markers (move closer)"
                        else -> "not seen"
                    }
                    liveMetrics.text = String.format(
                        Locale.US,
                        "[%s] gyro: %.2f°/s (≤%.2f) · accStd: %.3f (≤%.3f)\n" +
                            "flow@30cm: %.1f / %.1f / %.1f px/s (≤%.1f / %.1f / %.1f) · %d trk\n" +
                            "depth: %.0f cm · vis: %.1f mm/s · anchor: %s · board: %s",
                        srcTag, gyroDeg, effGyroDeg, m.accStdMps2, effAcc,
                        m.flowCohRatePxps, m.flowMedRatePxps, m.flowP75RatePxps,
                        effCoh, effMed, effP75, m.flowCount,
                        depthCm, visMmS, anchorStr, boardStr,
                    )
                } else if (v == null || !v.initialized) {
                    liveStatusBadge.setBackgroundColor(0xFF37474F.toInt())
                    liveStatusBadge.text = "○ Initializing SuperVINS VIO…"
                    liveMetrics.text = "Move phone gently in a small circle to initialize SuperVINS VIO…"
                }

                if (boardTuneStaging && !running) {
                    val ready = v != null && v.initialized && m != null
                    speedBanner.visibility = View.VISIBLE
                    speedBanner.setBackgroundColor(0xFF1E293B.toInt())
                    speedBanner.text = String.format(
                        Locale.US,
                        "LIVE SPEED: %4.1f cm/s (%s) · Slow creep = 1.0–2.5 cm/s",
                        liveSpdCmS, spdSrc,
                    )
                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                        text = "Start (40 s)"
                        isEnabled = ready && boardSeen
                    }
                    dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                        text = "Back"
                        isEnabled = true
                    }
                    if (ready && boardSeen) {
                        phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                        phaseBanner.text = "✓ Ready — Tap Start (3s prep + 5 × 8s moves)"
                    } else if (ready && boardMarkers > 0) {
                        phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                        phaseBanner.text = "Hold board flat & steady to lock corners"
                    } else if (ready) {
                        phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                        phaseBanner.text = "Aim camera at ChArUco board to begin"
                    } else {
                        phaseBanner.setBackgroundColor(0xFF263238.toInt())
                        phaseBanner.text = "Initializing VIO (move phone gently)…"
                    }
                } else if (!running && !finished) {
                    speedBanner.visibility = View.GONE
                    val ready = v != null && v.initialized && m != null
                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = ready
                    dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.isEnabled = ready
                    if (ready && boardSeen) {
                        phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                        phaseBanner.text = "VIO + ChArUco Locked — ready for Auto-Tune"
                    } else if (ready) {
                        phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                        phaseBanner.text = "VIO Ready — adjust live or tap ChArUco Auto-Tune"
                    } else {
                        phaseBanner.setBackgroundColor(0xFF263238.toInt())
                        phaseBanner.text = if (v?.initialized == true) "Waiting for visual tracks…" else "Initializing VIO (move phone gently)…"
                    }
                } else if (boardTuneSolving) {
                    speedBanner.visibility = View.GONE
                    val (doneT, totT) = v?.zuptAutoTuneProgress() ?: (0 to 15)
                    progress.progress = if (totT > 0) ((doneT * 1000) / totT).coerceIn(0, 1000) else 0
                    phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                    phaseBanner.text = String.format(
                        Locale.US,
                        "Auto-Tuning ZUPT · Replay %d / %d…",
                        doneT, totT.coerceAtLeast(1),
                    )
                } else if (boardTuneCountdown) {
                    val prepElapsed = android.os.SystemClock.elapsedRealtime() - countdownStartMs
                    if (prepElapsed >= prepCountdownMs) {
                        beginBoardCaptureNow()
                    } else {
                        val remSec = ((prepCountdownMs - prepElapsed).coerceAtLeast(0L)) / 1000.0
                        progress.progress = ((prepElapsed * 1000L) / prepCountdownMs).toInt().coerceIn(0, 1000)
                        phaseBanner.setBackgroundColor(0xFF283593.toInt())
                        phaseBanner.text = String.format(
                            Locale.US,
                            "GET READY (%.1fs) · First: 1/5 Gentle circle over board",
                            remSec,
                        )
                        speedBanner.visibility = View.VISIBLE
                        speedBanner.setBackgroundColor(0xFF1E293B.toInt())
                        speedBanner.text = String.format(
                            Locale.US,
                            "LIVE SPEED: %4.1f cm/s (%s) · Phase 1 target: 3–10 cm/s",
                            liveSpdCmS, spdSrc,
                        )
                    }
                } else if (boardTuneRecording) {
                    val elapsed = android.os.SystemClock.elapsedRealtime() - startWallMs
                    if (elapsed >= boardTotalMs) {
                        boardTuneRecording = false
                        zuptGtSampleHook = null
                        speedBanner.visibility = View.GONE
                        setCompactHudMode(false)
                        val (imuCnt, frameCnt) = v?.stopZuptAutoTuneRecord() ?: (0 to 0)
                        val gtTsArr: DoubleArray
                        val gtXyzArr: DoubleArray
                        synchronized(gtLock) {
                            gtTsArr = gtTsList.toDoubleArray()
                            gtXyzArr = gtXyzList.toDoubleArray()
                        }
                        col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                        if (v == null || gtTsArr.size < 40 || frameCnt < 60 || imuCnt < 200) {
                            running = false
                            finished = true
                            failureNote = String.format(
                                Locale.US,
                                "Not enough ChArUco frames (%d GT, %d VIO frames). Keep the board clearly visible during all 5 phases and retry.",
                                gtTsArr.size, frameCnt,
                            )
                            v?.applyZuptConfig(cfgBeforeBoardTune)
                            phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                            phaseBanner.text = "ChArUco Auto-Tune needs retry"
                            refreshControls()
                            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                                text = "Retry Auto-Tune"
                                isEnabled = true
                            }
                            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                                text = "5-Cycle (No Board)"
                                isEnabled = true
                            }
                        } else {
                            boardTuneSolving = true
                            progress.progress = 0
                            phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                            phaseBanner.text = "Auto-Tuning ZUPT · Replaying SuperVINS…"
                            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.text = "Solving…"
                            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                                text = "5-Cycle (No Board)"
                                isEnabled = false
                            }
                            Thread({
                                val tuneRes = v.runZuptAutoTune(gtTsArr, gtXyzArr, cfgBeforeBoardTune)
                                main.post {
                                    if (!dlg.isShowing) return@post
                                    running = false
                                    boardTuneSolving = false
                                    finished = true
                                    progress.progress = 1000
                                    if (tuneRes != null) {
                                        failureNote = null
                                        lastAutoTuneScorecard = tuneRes.scorecard()
                                        activeCfg = tuneRes.toConfig(cfgBeforeBoardTune)
                                        baseSnapshotCfg = activeCfg
                                        android.util.Log.i("ZuptCalibration", "ChArUco Auto-Tune OK: ${activeCfg.summary(imuFloor)} | ${tuneRes.scorecard().replace('\n', ' ')}")
                                        ZuptCalibration.save(filesDir, activeCfg)
                                        v.applyZuptConfig(activeCfg)
                                        syncZuptToggleUi(activeCfg)
                                        phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                                        phaseBanner.text = String.format(
                                            Locale.US,
                                            "✓ AUTO-TUNED (ATE %.1fmm · snap %.1fmm)",
                                            tuneRes.bestAteMm, tuneRes.bestMaxSnapMm,
                                        )
                                        status("ZUPT ChArUco Auto-Tuned: ${activeCfg.summary(imuFloor)}")
                                    } else {
                                        failureNote = "Replay auto-tune did not converge (keep board visible with gentle motion in Phase 1). Restored previous config."
                                        activeCfg = cfgBeforeBoardTune
                                        v.applyZuptConfig(activeCfg)
                                        syncZuptToggleUi(activeCfg)
                                        phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                                        phaseBanner.text = "Auto-Tune failed — retry"
                                    }
                                    refreshControls()
                                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                                        text = "Redo Auto-Tune"
                                        isEnabled = true
                                    }
                                    dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                                        text = "5-Cycle (No Board)"
                                        isEnabled = true
                                    }
                                }
                            }, "zupt-autotune-solve").start()
                        }
                    } else {
                        progress.progress = ((elapsed * 1000L) / boardTotalMs).toInt().coerceIn(0, 1000)
                        var pIdx = boardPhaseEndsMs.lastIndex
                        for (k in boardPhaseEndsMs.indices) {
                            if (elapsed < boardPhaseEndsMs[k]) {
                                pIdx = k
                                break
                            }
                        }
                        if (pIdx != lastPhaseIdx) {
                            lastPhaseIdx = pIdx
                            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                        }
                        val remSec = ((boardPhaseEndsMs[pIdx] - elapsed).coerceAtLeast(0L)) / 1000.0
                        val nextHint = if (remSec <= 1.5 && pIdx + 1 < boardPhaseShortNext.size) {
                            "  → Next: ${boardPhaseShortNext[pIdx + 1]}"
                        } else ""
                        phaseBanner.setBackgroundColor(boardPhaseColors[pIdx])
                        phaseBanner.text = String.format(Locale.US, "%s (%.1fs)%s", boardPhasePrompts[pIdx], remSec, nextHint)
                        when (pIdx) {
                            0 -> renderSpeedCoach(2.5, 11.0, "3–10 cm/s")
                            1, 4 -> renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                            2 -> renderSpeedCoach(0.8, 2.6, "1–2.5 cm/s")
                            else -> renderSpeedCoach(1.4, 4.8, "1.5–4.5 cm/s")
                        }
                    }
                } else if (running) {
                    val rawElapsed = android.os.SystemClock.elapsedRealtime() - startWallMs
                    if (rawElapsed < prepCountdownMs) {
                        val remSec = ((prepCountdownMs - rawElapsed).coerceAtLeast(0L)) / 1000.0
                        progress.progress = ((rawElapsed * 1000L) / prepCountdownMs).toInt().coerceIn(0, 1000)
                        phaseBanner.setBackgroundColor(0xFF283593.toInt())
                        phaseBanner.text = String.format(
                            Locale.US,
                            "GET READY (%.1fs) · First: Cycle 1/%d HOLD STILL",
                            remSec, ZuptCalibration.CYCLES,
                        )
                        renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                    } else {
                        val elapsed = rawElapsed - prepCountdownMs
                        if (elapsed >= totalDurationMs) {
                            running = false
                            finished = true
                            speedBanner.visibility = View.GONE
                            progress.progress = 1000
                            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                            when (val outcome = ZuptCalibration.solve(stillSamples, slowMoveSamples, imuFloor = imuFloor)) {
                                is ZuptCalibration.SolveOutcome.Ok -> {
                                    failureNote = null
                                    activeCfg = outcome.config
                                    baseSnapshotCfg = outcome.config
                                    android.util.Log.i("ZuptCalibration", "${activeCfg.summary(imuFloor)} | ${activeCfg.diagnostics} | ${activeCfg.note}")
                                    ZuptCalibration.save(filesDir, activeCfg)
                                    vio?.applyZuptConfig(activeCfg)
                                    syncZuptToggleUi(activeCfg)
                                    phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                                    phaseBanner.text = "CALIBRATED & SAVED — fine-tune live below"
                                    status("ZUPT calibrated: ${activeCfg.summary(imuFloor)}")
                                }
                                is ZuptCalibration.SolveOutcome.Failed -> {
                                    failureNote = outcome.reason
                                    android.util.Log.w("ZuptCalibration", "Solve failed: ${outcome.reason}")
                                    vio?.applyZuptConfig(activeCfg)
                                    phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                                    phaseBanner.text = "Calibration needs retry"
                                }
                            }
                            refreshControls()
                            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = true
                            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                                text = "Redo (5 cycles)"
                                isEnabled = true
                            }
                        } else {
                            progress.progress = ((elapsed * 1000L) / totalDurationMs).toInt().coerceIn(0, 1000)
                            val cycleIdx = (elapsed / totalCycleMs).toInt().coerceIn(0, ZuptCalibration.CYCLES - 1)
                            val inCycleMs = elapsed % totalCycleMs
                            val isStill = inCycleMs < ZuptCalibration.STILL_MS
                            val phaseIdx = cycleIdx * 2 + if (isStill) 0 else 1
                            val phaseLenMs = if (isStill) ZuptCalibration.STILL_MS else ZuptCalibration.SLOW_MOVE_MS
                            val inPhaseMs = if (isStill) inCycleMs else (inCycleMs - ZuptCalibration.STILL_MS)
                            val remSec = ((phaseLenMs - inPhaseMs).coerceAtLeast(0L)) / 1000.0

                            if (phaseIdx != lastPhaseIdx) {
                                lastPhaseIdx = phaseIdx
                                col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                            }
                            if (isStill) {
                                val nextCue = if (remSec <= 1.1) {
                                    " → Next: ${ZuptCalibration.SLOW_CREEP_PROMPTS[cycleIdx % ZuptCalibration.SLOW_CREEP_PROMPTS.size]}"
                                } else ""
                                phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                                phaseBanner.text = String.format(
                                    Locale.US, "Cycle %d/%d · HOLD STILL (%.1fs)%s",
                                    cycleIdx + 1, ZuptCalibration.CYCLES, remSec, nextCue,
                                )
                                renderSpeedCoach(0.0, 0.6, "0.6 cm/s", stillOnly = true)
                            } else {
                                val nextCue = if (remSec <= 1.1 && cycleIdx + 1 < ZuptCalibration.CYCLES) " → Next: HOLD STILL" else ""
                                phaseBanner.setBackgroundColor(0xFFE65100.toInt())
                                val cue = ZuptCalibration.SLOW_CREEP_PROMPTS[cycleIdx % ZuptCalibration.SLOW_CREEP_PROMPTS.size]
                                phaseBanner.text = String.format(
                                    Locale.US, "Cycle %d/%d · %s (%.1fs)%s",
                                    cycleIdx + 1, ZuptCalibration.CYCLES, cue, remSec, nextCue,
                                )
                                renderSpeedCoach(0.8, 2.6, "1–2.5 cm/s")
                            }

                            // Record only unique VIO intervals inside trimmed interior of each phase.
                            val inCore = inPhaseMs >= ZuptCalibration.EDGE_TRIM_START_MS &&
                                inPhaseMs <= (phaseLenMs - ZuptCalibration.EDGE_TRIM_END_MS)
                            if (inCore && m != null && m.flowCount >= 10 && m != lastRecordedSample) {
                                lastRecordedSample = m
                                if (isStill) stillSamples.add(m) else slowMoveSamples.add(m)
                            }
                        }
                    }
                }
                if (dlg.isShowing) main.postDelayed(this, 50L)
            }
        }

        dlg.setOnShowListener {
            dlg.window?.let { w ->
                w.setGravity(Gravity.BOTTOM)
                w.setDimAmount(0.12f)
            }
            val pos = dlg.getButton(AlertDialog.BUTTON_POSITIVE)
            pos.isEnabled = false
            pos.setOnClickListener {
                when {
                    boardTuneStaging -> startBoardAutoTune()
                    !running -> enterBoardAutoTuneStaging()
                }
            }
            val neu = dlg.getButton(AlertDialog.BUTTON_NEUTRAL)
            neu.isEnabled = false
            neu.setOnClickListener {
                when {
                    boardTuneCountdown || boardTuneRecording -> cancelBoardAutoTuneRecording()
                    boardTuneStaging -> exitBoardAutoTuneStaging()
                    running && !boardTuneSolving -> cancelFiveCycleRun()
                    !running -> startRun()
                }
            }
        }
        dlg.setOnDismissListener {
            zuptCalibTicker?.let { main.removeCallbacks(it) }
            zuptCalibTicker = null
            zuptGtSampleHook = null
            zuptCalibDialog = null
            vio?.cancelZuptAutoTune()
            // Restore freehand skip-board state once the ZUPT dialog closes.
            syncSplatCameraMode()
            // Persist any live slider/mode adjustment and ensure SuperVINS runs the active config.
            if (!running) {
                ZuptCalibration.save(filesDir, activeCfg)
            }
            val finalCfg = ZuptCalibration.load(filesDir)
            vio?.applyZuptConfig(finalCfg)
            syncZuptToggleUi(finalCfg)
        }
        zuptCalibDialog = dlg
        zuptCalibTicker = tick
        dlg.show()
        // Force ChArUco board detection ON while the ZUPT dialog is open (even in Board-Free / Laser-Only / Fusion).
        engineSkipBoard = false
        processor.setSkipBoard(false)
        syncSplatCameraMode()
        main.post(tick)
    }

    /**
     * ChArUco 30 cm Known-Distance Accelerometer Trust Calibration:
     * Records synchronized 480 Hz IMU + SuperVINS stereo/mono feature packets + Wide ChArUco
     * metric camera poses while the user slides ~30 cm across the board, then runs a 4-core
     * headless SuperVINS replay sweep across ACC_N scales to hit exact 1.000 metric travel scale.
     */
    private fun showImuTrustCalibDialog() {
        if (imuTrustCalibDialog?.isShowing == true || zuptCalibDialog?.isShowing == true) return
        if (captureActive || focusCurveActive || fullRigCalibActive) {
            Toast.makeText(this, "Finish the current capture or calibration first.", Toast.LENGTH_SHORT).show()
            return
        }
        val dp = resources.displayMetrics.density
        fun px(v: Int) = (v * dp).toInt()

        val scroll = android.widget.ScrollView(this)
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(px(18), px(12), px(18), px(6))
        }
        scroll.addView(col)

        val phaseBanner = TextView(this).apply {
            textSize = 16.5f
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(px(12), px(9), px(12), px(9))
            setBackgroundColor(0xFF263238.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            text = "Starting SuperVINS VIO…"
        }
        col.addView(phaseBanner)

        val travelBanner = TextView(this).apply {
            textSize = 14.5f
            typeface = android.graphics.Typeface.MONOSPACE
            setTypeface(typeface, android.graphics.Typeface.BOLD)
            setPadding(px(10), px(7), px(10), px(7))
            setBackgroundColor(0xFF1E293B.toInt())
            setTextColor(0xFFFFFFFF.toInt())
            text = "TRAVEL:  0.0 / 30.0 cm"
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(6) }
        }
        col.addView(travelBanner)

        val progress = android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal).apply {
            max = 1000
            progress = 0
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = px(6) }
        }
        col.addView(progress)

        val detailText = TextView(this).apply {
            textSize = 12f
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding(px(2), px(8), px(2), px(4))
            setTextColor(0xFFDDE5ED.toInt())
        }
        col.addView(detailText)

        // States: 0 = staging, 1 = warmup sway (2.5 s), 2 = 30 cm slide, 3 = endpoint settle (1.2 s),
        // 4 = solving (4-core SuperVINS replay), 5 = done.
        val STATE_STAGING = 0
        val STATE_WARMUP = 1
        val STATE_SLIDE = 2
        val STATE_SETTLE = 3
        val STATE_SOLVING = 4
        val STATE_DONE = 5

        val warmupDurationMs = 2500L
        val settleDurationMs = 1200L
        val maxSlideDurationMs = 40_000L
        val targetSpanCm = 30.0
        val minManualFinishCm = 18.0

        var state = STATE_STAGING
        var phaseStartMs = 0L
        var cfgBeforeTune = ZuptCalibration.load(filesDir)
        var lastScorecard: String? = null
        var failureNote: String? = null

        val gtLock = Any()
        val gtTsList = ArrayList<Double>(512)
        val gtXyzList = ArrayList<Double>(1536)
        var hasLastGt = false
        var lastGtTs = 0.0
        var lastGtX = 0.0
        var lastGtY = 0.0
        var lastGtZ = 0.0
        var hasAnchor = false
        var anchorX = 0.0
        var anchorY = 0.0
        var anchorZ = 0.0
        var liveDistCm = 0.0
        var maxSpanCm = 0.0
        var livePathCm = 0.0
        var slideActive = false

        val dlg = AlertDialog.Builder(this)
            .setTitle("Accelerometer Trust Calibration (30 cm)")
            .setView(scroll)
            .setPositiveButton("Start 30 cm Calibration", null)
            .setNeutralButton("Reset to 3.5×", null)
            .setNegativeButton("Close", null)
            .create()
        dlg.setCanceledOnTouchOutside(false)

        fun setHudDim(activeCapture: Boolean) {
            dlg.window?.let { w ->
                w.setGravity(Gravity.BOTTOM)
                w.setDimAmount(if (activeCapture) 0.0f else 0.12f)
            }
        }

        fun refreshIdleDetail(boardStr: String) {
            val saved = ImuTrustCalibration.load(filesDir)
            val curSt = AppSettings.load(this)
            val sb = StringBuilder()
            if (failureNote != null) {
                sb.append("Retry needed: ").append(failureNote).append("\n\n")
            } else if (lastScorecard != null) {
                sb.append(lastScorecard).append("\n\n")
            }
            if (saved != null) {
                sb.append("Saved: ").append(saved.shortSummary()).append('\n')
            } else {
                sb.append(
                    String.format(
                        Locale.US,
                        "Active preset: ACC_N %.2f× · GYR_N %.2f× (uncalibrated)\n",
                        curSt.vioAccNoiseScale, curSt.vioGyrNoiseScale,
                    ),
                )
            }
            if (lastScorecard == null) {
                sb.append("How it works:\n")
                sb.append("1. Aim at one side of the ChArUco board (keep board visible).\n")
                sb.append("2. Gentle 2.5 s sway to initialize replay VIO.\n")
                sb.append("3. Smoothly slide ~30 cm across the board, then hold 1.2 s.\n")
                sb.append("   (Or tap Finish & Solve anytime past 18 cm on smaller boards.)\n")
            }
            sb.append("Board: ").append(boardStr)
            detailText.text = sb.toString()
        }

        fun cancelRun() {
            zuptGtSampleHook = null
            vio?.cancelZuptAutoTune()
            vio?.applyZuptConfig(cfgBeforeTune)
            synchronized(gtLock) { slideActive = false }
            state = STATE_STAGING
            progress.progress = 0
            setHudDim(false)
        }

        fun beginSettlePhase() {
            synchronized(gtLock) { slideActive = false }
            state = STATE_SETTLE
            phaseStartMs = android.os.SystemClock.elapsedRealtime()
            progress.progress = 1000
            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Settling…"
                isEnabled = false
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
        }

        fun beginSolve() {
            zuptGtSampleHook = null
            synchronized(gtLock) { slideActive = false }
            setHudDim(false)
            val v = vio
            val (imuCnt, frameCnt) = v?.stopZuptAutoTuneRecord() ?: (0 to 0)
            val gtTsArr: DoubleArray
            val gtXyzArr: DoubleArray
            val capturedSpanCm: Double
            synchronized(gtLock) {
                gtTsArr = gtTsList.toDoubleArray()
                gtXyzArr = gtXyzList.toDoubleArray()
                capturedSpanCm = maxSpanCm
            }
            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            if (v == null || gtTsArr.size < 25 || frameCnt < 40 || imuCnt < 200 || capturedSpanCm < 12.0) {
                state = STATE_DONE
                progress.progress = 0
                v?.applyZuptConfig(cfgBeforeTune)
                failureNote = String.format(
                    Locale.US,
                    "Not enough ChArUco travel (%d GT, %d VIO frames, %.1f cm span). Keep the ChArUco board in view and slide smoothly.",
                    gtTsArr.size, frameCnt, capturedSpanCm,
                )
                phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                phaseBanner.text = "Calibration needs retry"
                travelBanner.setBackgroundColor(0xFF451A1A.toInt())
                travelBanner.text = String.format(Locale.US, "CAPTURED: %.1f cm · %d GT frames", capturedSpanCm, gtTsArr.size)
                dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                    text = "Retry 30 cm Calibration"
                    isEnabled = true
                }
                dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                    text = "Reset to 3.5×"
                    isEnabled = ImuTrustCalibration.load(filesDir) != null
                }
                return
            }

            state = STATE_SOLVING
            progress.progress = 0
            phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
            phaseBanner.text = "Calibrating ACC_N · Replaying SuperVINS…"
            travelBanner.setBackgroundColor(0xFF1E293B.toInt())
            travelBanner.text = String.format(
                Locale.US,
                "SOLVING 4-CORE REPLAY · %.1f cm (%d GT / %d VIO frames)",
                capturedSpanCm, gtTsArr.size, frameCnt,
            )
            detailText.text = "Sweeping ACC_N multipliers against metric ChArUco travel (ZUPT OFF, fixed-scale SE(3))…"
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Solving…"
                isEnabled = false
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
            val curSt = AppSettings.load(this)
            Thread({
                val res = v.runImuTrustAutoTune(gtTsArr, gtXyzArr, curSt.vioAccNoiseScale, curSt.vioGyrNoiseScale)
                main.post {
                    if (!dlg.isShowing) return@post
                    if (state != STATE_SOLVING) return@post
                    state = STATE_DONE
                    progress.progress = 1000
                    v.applyZuptConfig(cfgBeforeTune)
                    if (res != null) {
                        failureNote = null
                        lastScorecard = res.scorecard()
                        val saved = res.toSaved()
                        ImuTrustCalibration.save(this@MainActivity, saved)
                        val refreshed = AppSettings.load(this@MainActivity)
                        settings = refreshed
                        v.applyImuAndLaserTrust(refreshed)
                        android.util.Log.i(
                            "ImuTrustCalibration",
                            "ChArUco 30cm ACC_N Calibrated: ${saved.shortSummary()} | ${res.scorecard().replace('\n', ' ')}",
                        )
                        phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                        phaseBanner.text = String.format(
                            Locale.US,
                            "✓ CALIBRATED %.2f× (err %.1f mm · %.2f%%)",
                            res.bestAccScale, res.bestDistErrMm, res.bestScaleErrPct,
                        )
                        travelBanner.setBackgroundColor(0xFF14532D.toInt())
                        travelBanner.text = String.format(
                            Locale.US,
                            "BOARD %.1f cm vs VIO %.1f cm · ATE %.1f mm",
                            res.gtSpanCm, res.bestVioSpanCm, res.bestAteMm,
                        )
                        status(String.format(Locale.US, "Accelerometer trust calibrated: %.2f× (%.1f mm err)", res.bestAccScale, res.bestDistErrMm))
                    } else {
                        failureNote = "Replay did not converge (keep the board well-lit & visible during the 2.5 s warmup sway and 30 cm slide)."
                        phaseBanner.setBackgroundColor(0xFFB71C1C.toInt())
                        phaseBanner.text = "Calibration failed — retry"
                        travelBanner.setBackgroundColor(0xFF451A1A.toInt())
                        travelBanner.text = "No valid replay — previous setting kept"
                    }
                    dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                        text = "Recalibrate (30 cm)"
                        isEnabled = true
                    }
                    dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                        text = "Reset to 3.5×"
                        isEnabled = ImuTrustCalibration.load(filesDir) != null
                    }
                }
            }, "imu-trust-autotune-solve").start()
        }

        fun startCapture() {
            val v = vio
            if (v == null || !v.initialized) {
                Toast.makeText(this, "Move phone gently until VIO is initialized first.", Toast.LENGTH_SHORT).show()
                return
            }
            val latestR = processor.results.latest()
            if (latestR?.flag(FrameResult.H.DETECTED) != true) {
                Toast.makeText(this, "Point camera at the ChArUco board until corners lock first.", Toast.LENGTH_SHORT).show()
                return
            }
            cfgBeforeTune = ZuptCalibration.load(filesDir)
            failureNote = null
            lastScorecard = null
            synchronized(gtLock) {
                gtTsList.clear()
                gtXyzList.clear()
                hasLastGt = false
                lastGtTs = 0.0
                hasAnchor = false
                liveDistCm = 0.0
                maxSpanCm = 0.0
                livePathCm = 0.0
                slideActive = false
            }
            v.applyZuptConfig(ZuptCalibration.disabledForCalibration())
            v.startZuptAutoTuneRecord()
            zuptGtSampleHook = { r ->
                if (r.flag(FrameResult.H.DETECTED)) {
                    val rms = r[FrameResult.H.REPROJ_RMS].toDouble()
                    val cx = r[FrameResult.H.CAM_X].toDouble()
                    val cy = r[FrameResult.H.CAM_Y].toDouble()
                    val cz = r[FrameResult.H.CAM_Z].toDouble()
                    val tdShift = if (v.stereoVioCamera != null) v.stereoUwMinusWideTdSec else 0.0
                    val ts = r.timestampNs * 1e-9 - tdShift
                    if (ts > 0.0 && cx.isFinite() && cy.isFinite() && cz.isFinite() &&
                        (!rms.isFinite() || rms <= 1.5) && kotlin.math.abs(cz) > 50.0
                    ) {
                        val xm = cx * 0.001
                        val ym = cy * 0.001
                        val zm = cz * 0.001
                        synchronized(gtLock) {
                            if (gtTsList.isEmpty() || ts > gtTsList.last()) {
                                gtTsList.add(ts)
                                gtXyzList.add(xm)
                                gtXyzList.add(ym)
                                gtXyzList.add(zm)
                                val jumpOk = if (!hasLastGt) {
                                    true
                                } else {
                                    val dt = ts - lastGtTs
                                    val dx = xm - lastGtX
                                    val dy = ym - lastGtY
                                    val dz = zm - lastGtZ
                                    val dM = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
                                    dt > 0.18 || dM <= 0.14
                                }
                                if (jumpOk) {
                                    if (slideActive) {
                                        if (!hasAnchor) {
                                            anchorX = xm; anchorY = ym; anchorZ = zm
                                            hasAnchor = true
                                        } else {
                                            val ax = xm - anchorX
                                            val ay = ym - anchorY
                                            val az = zm - anchorZ
                                            val dCm = kotlin.math.sqrt(ax * ax + ay * ay + az * az) * 100.0
                                            liveDistCm = dCm
                                            if (dCm > maxSpanCm) maxSpanCm = dCm
                                            if (hasLastGt) {
                                                val sx = xm - lastGtX
                                                val sy = ym - lastGtY
                                                val sz = zm - lastGtZ
                                                val stepCm = kotlin.math.sqrt(sx * sx + sy * sy + sz * sz) * 100.0
                                                if (stepCm in 0.18..12.0) livePathCm += stepCm
                                            }
                                        }
                                    }
                                    lastGtTs = ts
                                    lastGtX = xm; lastGtY = ym; lastGtZ = zm
                                    hasLastGt = true
                                }
                            }
                        }
                    }
                }
            }
            state = STATE_WARMUP
            phaseStartMs = android.os.SystemClock.elapsedRealtime()
            progress.progress = 0
            setHudDim(true)
            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                text = "Warming up…"
                isEnabled = false
            }
            dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                text = "Cancel"
                isEnabled = true
            }
        }

        // Ensure VIO is running and tracking silently while dialog is open.
        ensureVio {
            val v = vio ?: return@ensureVio
            if (!v.tracking) {
                v.warmupDone = false
                v.startTrackingSilent()
            }
        }

        val tick = object : Runnable {
            override fun run() {
                if (!dlg.isShowing) return
                val v = vio
                val latestR = processor.results.latest()
                val boardSeen = latestR?.flag(FrameResult.H.DETECTED) == true
                val boardCorners = latestR?.get(FrameResult.H.N_CORNERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
                val boardMarkers = latestR?.get(FrameResult.H.N_MARKERS)?.takeIf { it.isFinite() }?.toInt() ?: 0
                val boardRms = latestR?.get(FrameResult.H.REPROJ_RMS)?.takeIf { it.isFinite() } ?: Float.NaN
                val boardStr = when {
                    boardSeen -> String.format(Locale.US, "✓ %d crn (%.2f px)", boardCorners, if (boardRms.isFinite()) boardRms else 0f)
                    boardMarkers > 0 -> "$boardMarkers markers (move closer)"
                    else -> "not seen"
                }

                when (state) {
                    STATE_STAGING -> {
                        val ready = v != null && v.initialized
                        val curSt = AppSettings.load(this@MainActivity)
                        if (ready && boardSeen) {
                            phaseBanner.setBackgroundColor(0xFF1B5E20.toInt())
                            phaseBanner.text = "✓ VIO + ChArUco Locked — Ready for 30 cm Slide"
                        } else if (ready) {
                            phaseBanner.setBackgroundColor(0xFF37474F.toInt())
                            phaseBanner.text = "Aim camera at ChArUco board to begin"
                        } else {
                            phaseBanner.setBackgroundColor(0xFF263238.toInt())
                            phaseBanner.text = "Initializing VIO (move phone gently)…"
                        }
                        travelBanner.setBackgroundColor(0xFF1E293B.toInt())
                        travelBanner.text = String.format(
                            Locale.US,
                            "ACTIVE ACC_N: %.2f× · Board: %s",
                            curSt.vioAccNoiseScale, if (boardSeen) "LOCKED" else "waiting",
                        )
                        refreshIdleDetail(boardStr)
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                            text = if (ImuTrustCalibration.load(filesDir) != null) "Recalibrate (30 cm)" else "Start 30 cm Calibration"
                            isEnabled = ready && boardSeen
                        }
                        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.apply {
                            text = "Reset to 3.5×"
                            isEnabled = ImuTrustCalibration.load(filesDir) != null
                        }
                    }

                    STATE_WARMUP -> {
                        val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                        val gtCnt = synchronized(gtLock) { gtTsList.size }
                        if (elapsed >= warmupDurationMs) {
                            synchronized(gtLock) {
                                slideActive = true
                                if (hasLastGt) {
                                    anchorX = lastGtX; anchorY = lastGtY; anchorZ = lastGtZ
                                    hasAnchor = true
                                } else {
                                    hasAnchor = false
                                }
                                liveDistCm = 0.0
                                maxSpanCm = 0.0
                                livePathCm = 0.0
                            }
                            state = STATE_SLIDE
                            phaseStartMs = android.os.SystemClock.elapsedRealtime()
                            progress.progress = 0
                            col.performHapticFeedback(android.view.HapticFeedbackConstants.LONG_PRESS)
                        } else {
                            val rem = ((warmupDurationMs - elapsed).coerceAtLeast(0L)) / 1000.0
                            progress.progress = ((elapsed * 1000L) / warmupDurationMs).toInt().coerceIn(0, 1000)
                            phaseBanner.setBackgroundColor(0xFF0277BD.toInt())
                            phaseBanner.text = String.format(Locale.US, "1/3 · SMALL SWAY over start edge (%.1fs)", rem)
                            travelBanner.setBackgroundColor(0xFF1E293B.toInt())
                            travelBanner.text = String.format(
                                Locale.US,
                                "WARMUP (3–5 cm sway) · %d GT · %s",
                                gtCnt, if (boardSeen) "board ✓" else "KEEP BOARD IN VIEW",
                            )
                            detailText.text = "Initializing replay estimator… Next: smooth 30 cm slide across board ($boardStr)"
                        }
                    }

                    STATE_SLIDE -> {
                        val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                        val curSpan: Double
                        val curPath: Double
                        val curDist: Double
                        val gtCnt: Int
                        synchronized(gtLock) {
                            curSpan = maxSpanCm
                            curPath = livePathCm
                            curDist = liveDistCm
                            gtCnt = gtTsList.size
                        }
                        if (curSpan >= targetSpanCm || (curPath >= 45.0 && curSpan >= 20.0) || elapsed >= maxSlideDurationMs) {
                            beginSettlePhase()
                        } else {
                            progress.progress = ((curSpan / targetSpanCm) * 1000.0).toInt().coerceIn(0, 1000)
                            phaseBanner.setBackgroundColor(if (curSpan >= 24.0) 0xFF00695C.toInt() else 0xFFE65100.toInt())
                            phaseBanner.text = "2/3 · SLIDE 30 cm smoothly across board"
                            travelBanner.setBackgroundColor(
                                when {
                                    !boardSeen -> 0xFFB71C1C.toInt()
                                    curSpan >= minManualFinishCm -> 0xFF0277BD.toInt()
                                    else -> 0xFF1E293B.toInt()
                                },
                            )
                            travelBanner.text = String.format(
                                Locale.US,
                                "TRAVEL: %4.1f / 30.0 cm (path %4.1f cm) · %s",
                                curSpan, curPath, if (boardSeen) "board ✓" else "BOARD LOST!",
                            )
                            detailText.text = String.format(
                                Locale.US,
                                "Live dist from start: %.1f cm · %d GT frames · %s\nKeep board corners visible while sliding smoothly across.",
                                curDist, gtCnt, boardStr,
                            )
                            dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.apply {
                                if (curSpan >= minManualFinishCm) {
                                    text = String.format(Locale.US, "Finish & Solve (%.0f cm)", curSpan)
                                    isEnabled = true
                                } else {
                                    text = "Slide to 30 cm…"
                                    isEnabled = false
                                }
                            }
                        }
                    }

                    STATE_SETTLE -> {
                        val elapsed = android.os.SystemClock.elapsedRealtime() - phaseStartMs
                        val curSpan: Double
                        val curPath: Double
                        synchronized(gtLock) {
                            curSpan = maxSpanCm
                            curPath = livePathCm
                        }
                        if (elapsed >= settleDurationMs) {
                            beginSolve()
                        } else {
                            val rem = ((settleDurationMs - elapsed).coerceAtLeast(0L)) / 1000.0
                            phaseBanner.setBackgroundColor(0xFF00695C.toInt())
                            phaseBanner.text = String.format(Locale.US, "3/3 · HOLD STILL (%.1fs) to lock endpoint", rem)
                            travelBanner.setBackgroundColor(0xFF14532D.toInt())
                            travelBanner.text = String.format(
                                Locale.US,
                                "✓ %.1f cm span (%.1f cm path) · settling…",
                                curSpan, curPath,
                            )
                            detailText.text = "Capturing end-of-travel deceleration ($boardStr)"
                        }
                    }

                    STATE_SOLVING -> {
                        val (doneT, totT) = v?.zuptAutoTuneProgress() ?: (0 to 14)
                        val tot = totT.coerceAtLeast(1)
                        progress.progress = ((doneT * 1000) / tot).coerceIn(0, 1000)
                        phaseBanner.setBackgroundColor(0xFF1565C0.toInt())
                        phaseBanner.text = String.format(Locale.US, "Calibrating ACC_N · Replay %d / %d…", doneT, tot)
                    }

                    STATE_DONE -> {
                        refreshIdleDetail(boardStr)
                        val ready = v != null && v.initialized
                        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.isEnabled = ready && boardSeen
                    }
                }
                if (dlg.isShowing) main.postDelayed(this, 60L)
            }
        }

        dlg.setOnShowListener {
            setHudDim(false)
            val pos = dlg.getButton(AlertDialog.BUTTON_POSITIVE)
            pos.isEnabled = false
            pos.setOnClickListener {
                when (state) {
                    STATE_STAGING, STATE_DONE -> startCapture()
                    STATE_SLIDE -> {
                        val sp = synchronized(gtLock) { maxSpanCm }
                        if (sp >= minManualFinishCm) beginSettlePhase()
                    }
                }
            }
            val neu = dlg.getButton(AlertDialog.BUTTON_NEUTRAL)
            neu.setOnClickListener {
                when (state) {
                    STATE_WARMUP, STATE_SLIDE, STATE_SETTLE, STATE_SOLVING -> cancelRun()
                    STATE_STAGING, STATE_DONE -> {
                        val existed = ImuTrustCalibration.clear(this@MainActivity)
                        val refreshed = AppSettings.load(this@MainActivity)
                        settings = refreshed
                        vio?.applyImuAndLaserTrust(refreshed)
                        lastScorecard = null
                        failureNote = null
                        state = STATE_STAGING
                        Toast.makeText(
                            this@MainActivity,
                            if (existed) "Reset accelerometer trust to 3.5× default." else "Already on default preset.",
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                }
            }
        }

        dlg.setOnDismissListener {
            imuTrustCalibTicker?.let { main.removeCallbacks(it) }
            imuTrustCalibTicker = null
            zuptGtSampleHook = null
            imuTrustCalibDialog = null
            vio?.cancelZuptAutoTune()
            syncSplatCameraMode()
            val finalZupt = ZuptCalibration.load(filesDir)
            vio?.applyZuptConfig(finalZupt)
            syncZuptToggleUi(finalZupt)
        }

        imuTrustCalibDialog = dlg
        imuTrustCalibTicker = tick
        dlg.show()
        // Force ChArUco board detection ON while the dialog is open (even in Board-Free / Laser-Only / Fusion).
        engineSkipBoard = false
        processor.setSkipBoard(false)
        syncSplatCameraMode()
        main.post(tick)
    }

    private fun restartVioForTuning() {
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
        stopVio()
        main.postDelayed({
            ensureVio {
                val v = vio ?: return@ensureVio
                v.warmupDone = false
                v.startTrackingSilent()
                startWarmup()
            }
        }, 300L)
    }

    private fun toggleVioTracking() {
        val v = vio
        if (v == null || v.released) {
            banner("VIO STARTING\nLoading SuperVINS neural tracker…")
            status("Starting SuperVINS VIO…")
            ensureVio {
                if (isFinishing || isDestroyed) return@ensureVio
                val readyVio = vio
                if (readyVio == null || readyVio.released) {
                    banner(null)
                    Toast.makeText(this, "SuperVINS VIO failed to start — check logs", Toast.LENGTH_LONG).show()
                    renderWizard()
                    return@ensureVio
                }
                if (!readyVio.tracking) {
                    readyVio.tracking = true
                    startWarmup()
                    status("VIO tracking started")
                }
                renderWizard()
            }
            return
        }
        v.tracking = !v.tracking
        if (!v.tracking) {
            v.spOverlay = false
            preScanVioActive = false
            processor.preScanVioActive = false
            processor.vioMemoryOverlay.clear()
            warmupActive = false
            warmupTicker?.let { main.removeCallbacks(it) }
            registerStillSensor(false)
            banner(null)
            status("VIO tracking stopped")
        } else {
            startWarmup()
            status("VIO tracking started")
        }
        syncVioPointsAndPreScanUi()
        renderWizard()
    }

    /**
     * Automatically starts & warms up SuperVINS VIO so board-free VIO-surface plane refitting has
     * live 3D landmarks. Pass [forceRestart] = true when starting an explicit Refit Plane so any
     * prior laser-pinned or drifted VIO session is completely torn down first.
     */
    private fun ensureVioTrackingForPlaneRefit(forceRestart: Boolean = false) {
        if (fullRigCalibActive || focusCurveActive || shouldKeepVioStopped()) return
        if (!forceRestart && vioStarting) return
        if (forceRestart && (vio != null || vioStarting)) {
            stopVioAfterFinishedScan()
        }
        val cur = vio
        if (cur == null || cur.released) {
            ensureVio {
                if (!isFinishing && !isDestroyed && processor.showPlaneRefitMarks) {
                    val v = vio ?: return@ensureVio
                    if (!v.tracking) {
                        v.startTrackingSilent()
                        startWarmup()
                    }
                    renderWizard()
                }
            }
        } else if (!cur.tracking) {
            cur.startTrackingSilent()
            startWarmup()
            main.post {
                if (!isFinishing && !isDestroyed && stepViews.isNotEmpty() && settings != null) renderWizard()
            }
        }
    }

    /** Clears the auto-plane (backing up any prior GOOD plane) and forces a clean VIO restart for board-free refit. */
    private fun startCleanBoardFreePlaneRefit() {
        val st = settings ?: AppSettings.load(this)
        val boardPlane = readBoardPlaneSummaryCached()
        baselineJumpDialog?.dismiss()
        baselineJumpDialog = null
        planeRefitMarksRequested = true
        processor.clearAutoLaserPlane(preservePriorGood = true)
        processor.showPlaneRefitMarks = true
        b.overlay.showPlaneRefitMarks = true
        vio?.setCalibrationRaCoActive(true)
        syncGpuClockLock()
        ensureVioTrackingForPlaneRefit(forceRestart = true)
        if (boardPlane != null && !st.stereoLaserDirect) {
            AppSettings.saveStereoLaserDirect(this, forceAutoPlane = true)
            applySettingsLive()
        } else {
            renderWizard()
        }
        Toast.makeText(
            this,
            if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                "VIO restarted fresh — sweep laser across 12–56 cm to fill the distance meter, then tap Save Plane"
            } else {
                "VIO restarted fresh — orbit any 3D object ≥60° across 3 angles, then tap Save Plane"
            },
            Toast.LENGTH_SHORT,
        ).show()
    }

    /** Toggles between 12–56 cm Distance Sweep (with live bin meter) and 3D Object Orbit board-free calibration. */
    private fun switchBoardFreePlaneMode() {
        val cur = (settings ?: AppSettings.load(this)).boardFreePlaneMode
        val next = if (cur == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
            AppSettings.BoardFreePlaneMode.VIO_ORBIT
        } else {
            AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP
        }
        AppSettings.saveBoardFreePlaneMode(this, next)
        applySettingsLive()
        if (planeRefitMarksRequested || processor.showPlaneRefitMarks) {
            processor.clearAutoLaserPlane(preservePriorGood = true)
            processor.showPlaneRefitMarks = true
            b.overlay.showPlaneRefitMarks = true
        }
        renderWizard()
        val msg = if (next == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
            "Switched to 12–56 cm Distance Sweep (fill distance meter across flat surface)"
        } else {
            "Switched to 3D Object Orbit (orbit ≥60° across ≥3 angles)"
        }
        Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
    }

    /** Explicitly writes the calibrated board-free laser plane to disk, freezes it, and stops calibration VIO. */
    private fun saveCurrentBoardFreeLaserPlane(showToast: Boolean = true): Boolean {
        baselineJumpDialog?.dismiss()
        baselineJumpDialog = null
        val saved = processor.saveAndLockAutoLaserPlane()
        if (saved == null) {
            if (showToast) {
                val modeNow = (settings ?: AppSettings.load(this)).boardFreePlaneMode
                Toast.makeText(
                    this,
                    if (modeNow == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                        "No solved laser plane yet — sweep across 12–56 cm to fill ≥4 distance bins first"
                    } else {
                        "No solved laser plane to save yet — orbit a 3D object across ≥3 angles first"
                    },
                    Toast.LENGTH_SHORT,
                ).show()
            }
            return false
        }
        planeRefitMarksRequested = false
        processor.showPlaneRefitMarks = false
        b.overlay.showPlaneRefitMarks = false
        vio?.setCalibrationRaCoActive(false)
        vio?.resetLoopMap()
        stopVioAfterFinishedScan()
        syncSplatCameraMode()
        renderWizard()
        if (showToast) {
            Toast.makeText(
                this,
                String.format(
                    Locale.US,
                    "✓ Laser plane saved (%.1f mm · ±%.2f mm · %s)",
                    saved.baselineMm,
                    saved.residualMadMm,
                    saved.qualityGrade().label,
                ),
                Toast.LENGTH_LONG,
            ).show()
        }
        return true
    }

    /** Aborts board-free laser plane refit, restores the previously saved plane if any, and stops calibration VIO. */
    private fun cancelBoardFreePlaneRefit(showToast: Boolean = true) {
        baselineJumpDialog?.dismiss()
        baselineJumpDialog = null
        val restored = processor.cancelAutoLaserPlaneRefit()
        planeRefitMarksRequested = false
        processor.showPlaneRefitMarks = false
        b.overlay.showPlaneRefitMarks = false
        vio?.setCalibrationRaCoActive(false)
        vio?.resetLoopMap()
        stopVioAfterFinishedScan()
        syncSplatCameraMode()
        renderWizard()
        if (showToast) {
            val msg = if (restored != null) {
                String.format(Locale.US, "Refit cancelled — restored saved %.1f mm plane", restored.baselineMm)
            } else {
                "Laser plane refit cancelled"
            }
            Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()
        }
    }

    /** Prompts before leaving board-free calibration if a newly solved laser plane has not been saved yet. */
    private fun confirmLeaveWithUnsavedPlane(onProceed: () -> Unit) {
        val cand = processor.autoLaserPlane.lockedPlane
        if (!processor.hasUnsavedAutoPlane || cand == null || cand.source == AutoLaserPlane.SOURCE_STEREO) {
            onProceed()
            return
        }
        if (isFinishing || isDestroyed) {
            onProceed()
            return
        }
        AlertDialog.Builder(this)
            .setTitle("Save Calibrated Laser Plane?")
            .setMessage(
                String.format(
                    Locale.US,
                    "You calibrated a new laser plane (%.1f mm · ±%.2f mm · %s) that hasn't been saved yet.",
                    cand.baselineMm,
                    cand.residualMadMm,
                    cand.qualityGrade().label,
                ),
            )
            .setPositiveButton("Save & Continue") { _, _ ->
                saveCurrentBoardFreeLaserPlane(showToast = true)
                onProceed()
            }
            .setNegativeButton("Discard") { _, _ ->
                cancelBoardFreePlaneRefit(showToast = false)
                onProceed()
            }
            .setNeutralButton("Stay", null)
            .show()
    }

    /** Warns the user whenever a refitted board-free plane shifts >8% from the previous GOOD baseline. */
    private fun showBaselineJumpWarningDialog(
        jump: AutoLaserPlane.BaselineJumpWarning,
        prior: AutoLaserPlane.PlaneModel,
        candidate: AutoLaserPlane.PlaneModel,
    ) {
        if (isFinishing || isDestroyed) return
        if (baselineJumpDialog?.isShowing == true) return
        val msg = String.format(
            Locale.US,
            "New plane baseline %.1f mm shifted %+.1f%% from your previous GOOD plane (%.1f mm).\n\n" +
                "Unless you physically moved the laser on the mount, this usually means VIO scale " +
                "drifted during sweeping — which will shrink or stretch your scans.\n\n" +
                "Fit diagnostics: MAD %.2f mm · Desk ±%.2f mm · Surf %.2f mm",
            jump.newBaselineMm,
            jump.relDeltaPct,
            jump.previousBaselineMm,
            candidate.residualMadMm,
            if (candidate.deskMadMm.isFinite()) candidate.deskMadMm else 0.0,
            if (candidate.surfaceMadMm.isFinite()) candidate.surfaceMadMm else 0.0,
        )
        baselineJumpDialog = AlertDialog.Builder(this)
            .setTitle("⚠ Laser Baseline Shifted (${jump.shortTag()})")
            .setMessage(msg)
            .setCancelable(true)
            .setPositiveButton("Refit Again") { _, _ ->
                startCleanBoardFreePlaneRefit()
            }
            .setNeutralButton(String.format(Locale.US, "Restore %.1f mm", prior.baselineMm)) { _, _ ->
                baselineJumpDialog = null
                val restored = processor.restorePriorGoodAutoPlane()
                planeRefitMarksRequested = false
                processor.showPlaneRefitMarks = false
                b.overlay.showPlaneRefitMarks = false
                stopVioAfterFinishedScan()
                renderWizard()
                if (restored != null) {
                    Toast.makeText(
                        this,
                        String.format(Locale.US, "Restored previous %.1f mm laser plane", restored.baselineMm),
                        Toast.LENGTH_SHORT,
                    ).show()
                }
            }
            .setNegativeButton(String.format(Locale.US, "Save %.1f mm (Rig Moved)", jump.newBaselineMm)) { _, _ ->
                processor.confirmBaselineJumpPlane()
                saveCurrentBoardFreeLaserPlane(showToast = true)
            }
            .setOnCancelListener {
                processor.dismissPendingBaselineJumpWarning()
            }
            .setOnDismissListener {
                baselineJumpDialog = null
                renderWizard()
            }
            .show()
        renderWizard()
    }

    /** The warm-up IS the OpenVINS static initialisation: still -> move -> initialized = tracking. */
    private fun launchPendingCaptureStep() {
        when (pendingCaptureStep) {
            Step.SPLAT -> startSplatCapture()
            else -> performScanStart(laserOnly = true)
        }
    }

    private fun startWarmup() {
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
        syncGpuClockLock()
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

    private fun toggleVioPoints() {
        val v = vio ?: return
        v.spOverlay = !v.spOverlay
        status(if (v.spOverlay) "SuperPoint overlay on" else "SuperPoint overlay off")
    }

    private fun setFusionPreviewVisible(visible: Boolean, reset: Boolean = false) {
        if (reset) {
            b.fusionPreviewView.clearPreview()
            lastIdleTrailPos = null
        }
        if (visible) {
            b.overlay.hideMinimap = true
            b.fusionPreviewCard.visibility = View.VISIBLE
            b.fusionPreviewView.visibility = View.VISIBLE
            b.fusionPreviewView.requestRender()
            processor.fusionPreviewListener = { cap, live, pose, kf ->
                val capturing = photoDir != null || splatSession != null
                if (capturing) {
                    b.fusionPreviewView.pushFrame(cap, live, pose, kf)
                } else if (pose != null) {
                    // Idle 3D VIO/Tags minimap: show live camera frustum + pointing ray + 2.5 cm breadcrumb trail.
                    val c = pose.cameraCentre()
                    val prev = lastIdleTrailPos
                    val movedEnough = prev == null || run {
                        val dx = c[0] - prev[0]; val dy = c[1] - prev[1]; val dz = c[2] - prev[2]
                        dx * dx + dy * dy + dz * dz >= 0.025 * 0.025
                    }
                    if (movedEnough) lastIdleTrailPos = c
                    b.fusionPreviewView.pushFrame(null, live, pose, movedEnough)
                }
            }
            applyFusionPreviewLayout()
        } else {
            processor.fusionPreviewListener = null
            fusionPreviewExpanded = false
            b.fusionPreviewView.visibility = View.GONE
            b.fusionPreviewCard.visibility = View.GONE
            b.overlay.avoidBottomRightPx = 0
            // Keep the legacy blue 2D Canvas minimap permanently hidden so it never flashes or pokes out.
            b.overlay.hideMinimap = true
        }
    }

    /** Replaces the legacy 2D VIO minimap with the 3D FusionPreviewView whenever VIO or Tags are tracking. */
    private fun syncMinimapPreview() {
        val captureOpen = photoDir != null || splatSession != null
        val trackingLive = vio?.initialized == true || tagTracker.latest?.poseValid == true
        val wantVisible = !liveMesh.active && (captureOpen || trackingLive)
        if (wantVisible) {
            if (b.fusionPreviewCard.visibility != View.VISIBLE) {
                setFusionPreviewVisible(true, reset = !captureOpen)
            }
        } else if (b.fusionPreviewCard.visibility == View.VISIBLE) {
            setFusionPreviewVisible(false)
        }
    }

    private fun resolvedFusionPreviewMode(): FusionPreviewView.ViewMode {
        if (fusionPreviewExpanded) return FusionPreviewView.ViewMode.FULL_ORBIT
        val onCalib = readiness.isCalibStep(wizard.step)
        val onSplat = splatSession != null || wizard.step == Step.SPLAT
        if (arScanOverlayEnabled && !onCalib && !onSplat) {
            return FusionPreviewView.ViewMode.AR_OVERLAY
        }
        return FusionPreviewView.ViewMode.MINI_ORBIT
    }

    private fun toggleArScanOverlay() {
        arScanOverlayEnabled = !arScanOverlayEnabled
        prefs().edit().putBoolean(PREF_AR_SCAN_OVERLAY, arScanOverlayEnabled).apply()
        if (arScanOverlayEnabled && fusionPreviewExpanded) {
            fusionPreviewExpanded = false
        }
        applyCleanChromeVisibility()
        if (b.fusionPreviewCard.visibility == View.VISIBLE) {
            applyFusionPreviewLayout()
            updateFusionPreviewBadge()
        }
        renderWizard()
        status(if (arScanOverlayEnabled) "Full-screen AR scan overlay ON" else "AR scan overlay OFF (3D minimap)")
    }

    private fun toggleFusionPreviewExpanded() {
        if (b.fusionPreviewCard.visibility != View.VISIBLE) return
        fusionPreviewExpanded = !fusionPreviewExpanded
        applyCleanChromeVisibility()
        applyFusionPreviewLayout()
        updateFusionPreviewBadge()
        renderWizard()
    }

    private fun applyFusionPreviewLayout() {
        val lp = b.fusionPreviewCard.layoutParams as android.widget.FrameLayout.LayoutParams
        val badgeLp = b.fusionPreviewBadge.layoutParams as android.widget.FrameLayout.LayoutParams
        val expandLp = b.fusionPreviewExpandBtn.layoutParams as android.widget.FrameLayout.LayoutParams
        val dp = resources.displayMetrics.density
        val topHeaderH = b.topStatsAndStatusStack.height.takeIf { it > 0 }
            ?: if (!proHud) (70 * dp).roundToInt() else (28 * dp).roundToInt()
        val mode = resolvedFusionPreviewMode()
        when (mode) {
            FusionPreviewView.ViewMode.AR_OVERLAY -> {
                val pfW = b.previewFrame.width
                val pfH = b.previewFrame.height
                val pfLeft: Int
                val pfTop: Int
                if (pfW > 0 && pfH > 0) {
                    pfLeft = b.cameraSplitContainer.left + b.previewFrame.left
                    pfTop = b.cameraSplitContainer.top + b.previewFrame.top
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
                b.fusionPreviewBadge.visibility = if (photoDir != null) View.VISIBLE else View.GONE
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
                b.fusionPreviewExpandBtn.text = "⤡"
                b.overlay.avoidBottomRightPx = 0
            }
            FusionPreviewView.ViewMode.MINI_ORBIT -> {
                val stageW = b.previewStage.width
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
                b.fusionPreviewExpandBtn.text = "⤢"
                b.overlay.avoidBottomRightPx = 0
            }
        }
        b.fusionPreviewCard.layoutParams = lp
        b.fusionPreviewView.setViewMode(mode)
    }

    private fun updateFusionPreviewBadge() {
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
        val pts = b.fusionPreviewView.totalCapturedPoints
        val kfs = b.fusionPreviewView.totalKeyframes
        val ptsLabel = if (pts >= 1000) "%.1fk".format(Locale.US, pts / 1000f) else pts.toString()
        val fs = activeFusionPhotos ?: fusionStillSession
        val text = when {
            fs != null && fs.savedCount > 0 -> "$ptsLabel pts · ${fs.savedCount} HD"
            else -> "$ptsLabel pts"
        }
        val modeTag = if (resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY) " · AR" else ""
        if (resolvedFusionPreviewMode() == FusionPreviewView.ViewMode.AR_OVERLAY) {
            b.fusionPreviewBadge.visibility = View.VISIBLE
        }
        b.fusionPreviewBadge.setIfChanged("$text$modeTag")
    }

    private fun startLiveMesh() {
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

    private fun stopLiveMesh() {
        liveMesh.stop()
        liveMeshRangeGate.reset()
        b.liveMeshView.visibility = View.GONE
        b.liveMeshBar.visibility = View.GONE
        b.liveMeshDistPill.visibility = View.GONE
        syncSplatCameraMode()
        renderButtons()
    }

    private fun toggleLivePoseMode() {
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

    private fun cycleLiveMeshShade() {
        val modes = LiveMeshView.ShadeMode.values()
        b.liveMeshView.shadeMode = modes[(b.liveMeshView.shadeMode.ordinal + 1) % modes.size]
        updateLiveMeshButtons()
    }

    private fun toggleLiveMeshViewMode() {
        b.liveMeshView.viewMode = if (b.liveMeshView.viewMode == LiveMeshView.ViewMode.ORBIT) {
            LiveMeshView.ViewMode.AR_OVERLAY
        } else {
            LiveMeshView.ViewMode.ORBIT
        }
        updateLiveMeshButtons()
    }

    private fun resetLiveMeshAndVioIfDiverged() {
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

    private fun toggleLiveMeshAuto() {
        liveMesh.autoPatch = !liveMesh.autoPatch
        updateLiveMeshButtons()
    }

    private fun toggleLiveMeshTsdf() {
        liveMesh.setMeshMode(!liveMesh.useTsdf)
        updateLiveMeshButtons()
    }

    private fun toggleLiveMeshLaser() {
        val next = !laserEnabled()
        prefs().edit().putBoolean("laser_enabled", next).apply()
        applySettingsLive()
        updateLiveMeshButtons()
        renderButtons()
        status(if (next) "Laser detection ON" else "Laser detection OFF")
    }

    private fun toggleLiveMeshSource() {
        val next = if (liveMesh.depthSource == LiveMeshController.DepthSource.MVS) {
            LiveMeshController.DepthSource.DA3
        } else {
            LiveMeshController.DepthSource.MVS
        }
        liveMesh.setDepthSource(next)
        updateLiveMeshButtons()
        status("Rough mesh source: " + next.label)
    }

    private fun updateLiveMeshButtons() {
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

    private fun saveLiveMesh() {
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
    private fun shouldKeepVioStopped(): Boolean =
        fullRigCalibActive ||
            (!expert && readiness.isCalibStep(wizard.step) && !planeRefitMarksRequested) ||
            (!expert && wizard.step == Step.DONE && (lastCaptureKind == Step.LASER_ONLY || lastCaptureKind == Step.SPLAT || lastCaptureKind == Step.FUSION))

    /**
     * Fully tears down VIO (SuperPoint/LightGlue NPU, Ceres, 480 Hz IMU, loop closer) once a
     * standalone Laser-Only or Splat-Only scan finishes so the Done screen uses zero VIO resources.
     * Starting any new scan automatically recreates & warms up a clean VIO instance via [ensureVio].
     */
    private fun stopVioAfterFinishedScan() {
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

    private fun stopVio() {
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
        syncGpuClockLock()
        processor.handler.post { v.release() }
    }

    /**
     * Closes Camera2 and freezes the last frame on the TextureView while post-capture background
     * export runs (freeing ISP, FrameProcessor CPU, and Gralloc YUV buffers for export/meshing).
     */
    private fun freezeViewfinderForBackgroundWork(dir: File) {
        viewfinderFreeze.freezeFor(dir)
        syncGpuClockLock()
        if (cameraStarted) {
            camera.close()
            cameraStarted = false
            Log.i(TAG, "Viewfinder frozen during background processing (${dir.name})")
        }
        b.hud.text = VIEWFINDER_FROZEN_HUD
        b.overlay.showLaserAfCrosshair = false
        b.overlay.invalidate()
    }

    /** Resumes live camera preview once background processing for [dir] finishes (or on New Scan). */
    private fun resumeViewfinderAfterBackgroundWork(dir: File? = null) {
        if (!viewfinderFreeze.resumeAfter(dir)) return
        if (isFinishing || isDestroyed) return
        Log.i(TAG, "Resuming viewfinder after background processing (${dir?.name ?: "manual"})")
        startCamera()
        syncSplatCameraMode()
    }

    /** (Re)read the settings and (re)open the camera with them. */
    private fun startCamera() {
        if (cameraStarted || !viewfinderFreeze.canStartCamera() || !b.texture.isAvailable || !hasCameraPermission()) return
        cameraStarted = true
        val st = AppSettings.load(this)
        settings = st
        syncRangeSettings()
        applyInterface()
        val ids = CameraInfo.backCameraIds(mgr)
        if (ids.isEmpty()) {
            status(getString(R.string.no_camera))
            return
        }
        val rig = if (st.stereoRigEnabled) {
            StereoCameraRig.discover(
                mgr, st.targetFps, st.maxLongSide,
                preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                preferredPairKey = st.stereoRigPair.takeIf { it.isNotBlank() },
                filesDir = filesDir,
                userBaselineOverrideMm = st.stereoBaselineOverrideMm,
            )?.withCalibratedUwIntrinsics(filesDir)
        } else null
        stereoRig = rig
        stereoStatusText = if (rig != null) "Stereo: ${rig.summary}" else ""
        processor.stereoRig = rig
        processor.updateTargetFps(st.targetFps)
        b.fusionPreviewView.targetArFps = st.targetFps
        val suppressLaser = shouldSuppressLaser()
        processor.laserSuppressed = suppressLaser
        processor.laserGpuAccel = st.laserGpuAccel
        processor.liveLaserCnnEnabled = false
        processor.stereoVioOnUltrawide = rig != null && st.stereoUwVio
        processor.stereoLaserEnabled = !suppressLaser && rig != null && st.stereoLaserEnabled
        processor.stereoLaserDirect = rig != null && st.stereoLaserDirect
        syncFocusModeToPipeline(st)
        processor.stereoDepthEnabled = false
        processor.stereoLaserMaskEnabled = false
        processor.stereoTurntableMaskEnabled = false
        liveMesh.stereoHybridFusionEnabled = false
        stereoDepth.enabled = false
        processor.lastStereoLaser = null
        if (rig != null) {
            processor.loadSavedAutoLaserPlane()
        } else {
            processor.autoLaserPlane.reset()
        }
        // Keep the logical camera ID ("0") on `info` so existing `live_intrinsics.json` and
        // `laser_plane.json` calibrated for camera "0" remain matched when stereo rig is active.
        val inf = rig?.wideInfo?.copy(id = rig.logicalCameraId)
            ?: CameraInfo.query(mgr, st.cameraId.takeIf { it in ids } ?: ids.first(), st.targetFps, st.maxLongSide)
        info = inf
        // Populate factory Wide intrinsics for BOTH single-camera and stereo rigs before reloading
        // the focus-breathing model so infinity-focus scaling never silently disables in mono mode.
        inf.guess?.let { g ->
            val changed = processor.wideFactoryGuess != g
            processor.wideFactoryGuess = g
            if (changed) processor.reloadFocusIntrinsicsModel()
        }
        // Sync VIO camera model (Wide vs 120° Ultrawide) once rig + settings are finalized,
        // unless we are resting on the Done screen after a standalone Laser-Only or Splat-Only scan.
        if (!shouldKeepVioStopped()) ensureVio()

        analysisSize = inf.analysisSizes.firstOrNull()
        b.previewStage.post { fitPreviewToScreen(force = true) }
        b.overlay.sensorOrientation = inf.sensorOrientation
        b.fusionPreviewView.sensorOrientation = inf.sensorOrientation
        liveMesh.sensorOrientation = inf.sensorOrientation
        processor.sensorOrientation = inf.sensorOrientation
        processor.maxFocusDiopters = inf.maxDiopters.takeIf { it > 1f } ?: 10f
        processor.wideFocalLengthMm = inf.focalLengthMm
        processor.focusSweep.configureOptics(
            focalLengthMm = inf.focalLengthMm.toDouble(),
            apertureFNumber = inf.apertureFNumber.toDouble(),
            sensorWidthMm = inf.sensorWidthMm.toDouble(),
            analysisWidthPx = analysisSize?.let { maxOf(it.width, it.height) } ?: 960,
        )

        processor.configure(nativeConfigForCurrentStep(st, suppressLaser))
        splatLaserSuppressed = suppressLaser
        val sizes = inf.analysisSizes
        // Resolution is the user's choice: no automatic switching at all.
        governor = null
        stereoDualStillsActive = false
        if (rig == null && dualCamEnabled) {
            dualCamEnabled = false
        }
        val wantUwYuv = rig != null && (dualCamEnabled || st.stereoUwVio || st.stereoSuperVins || st.stereoLaserEnabled)
        stereoUwYuvActive = wantUwYuv
        camera.open(
            inf, b.texture.surfaceTexture!!, sizes.first(), st,
            stereoRig = rig,
            stereoDualStills = stereoDualStillsActive,
            stereoUwYuv = wantUwYuv,
        )
        syncDualCamUi(forceRefit = true)
        startTrackerRecorder(st, inf, sizes.first())
        renderButtons()
        offerPending()
    }

    /** Start the offline tracker recorder when the Development switch is on. */
    private fun startTrackerRecorder(st: AppSettings, inf: CameraInfo, size: android.util.Size) {
        if (!st.trackerDebug) return
        stopTrackerRecorder()
        val meta = org.json.JSONObject()
            .put("camera", inf.label)
            .put("camera_id", inf.id)
            .put("sensor_orientation", inf.sensorOrientation)
            .put("analysis", size.width.toString() + "x" + size.height)
            .put("max_long_side", st.maxLongSide)
            .put("target_fps", st.targetFps)
            .put("manual_focus", st.manualFocus)
            .put("focus_diopters", st.focusDiopters.toDouble())
            .put("manual_exposure", st.manualExposure)
            .put("exposure_us", st.exposureUs)
            .put("iso", st.iso)
            .put("uw_manual_exposure", st.uwManualExposure)
            .put("uw_exposure_us", st.uwExposureUs)
            .put("uw_iso", st.uwIso)
            .put("native_config", org.json.JSONObject(st.nativeConfig(inf)))
            .toString(2)
        val rec = TrackerRecorder(this, meta)
        trackerRecorder = rec
        processor.trackerRecorder = rec
        rec.start()
        Toast.makeText(this, "Tracker debug recording: " + (rec.sessionDir?.absolutePath ?: "?"), Toast.LENGTH_LONG).show()
    }

    private fun stopTrackerRecorder() {
        val rec = trackerRecorder ?: return
        if (processor.trackerRecorder === rec) processor.trackerRecorder = null
        trackerRecorder = null
        val dirPath = rec.sessionDir?.absolutePath ?: ""
        Thread({
            runCatching { rec.stop() }
            val msg = "Tracker debug: " + rec.savedFrames + " frames, " + rec.droppedFrames + " dropped, " + dirPath
            main.post {
                if (!isFinishing && !isDestroyed) {
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                }
            }
        }, "es-tracker-stop").start()
    }

    /** The camera refused [size]: continue one size smaller and never retry it. */
    private fun fallBackFrom(size: android.util.Size) {
        val sizes = info?.analysisSizes ?: return
        val next = sizes.indexOf(size) + 1
        if (next <= 0 || next > sizes.lastIndex) {
            onError("camera session failed at ${size.width}x${size.height}")
            return
        }
        status("camera refused ${size.width}x${size.height}, using ${sizes[next].width}x${sizes[next].height}")
        processor.handler.post { governor?.limitTo(next, System.nanoTime()) }
        analysisSize = sizes[next]
        camera.setAnalysisSize(sizes[next])
    }

    private fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    /** True during Splat-Only (photo-only step where autofocus may be forced). */
    private fun isSplatPhotoPass(): Boolean =
        !expert && wizard.step == Step.SPLAT

    /**
     * Suppresses laser detection + GPU/CPU laser pass when software `laser_enabled` is OFF, during
     * Splat-Only, Pre-Scan photo/map orbit, ChArUco camera intrinsics calibration, frozen viewfinder,
     * or while a connected USB laser switch is OFF with auto-pause enabled.
     */
    private fun shouldSuppressLaser(): Boolean =
        UsbLaserSwitch.shouldSuppressLaserDetection(
            laserEnabled = laserEnabled(),
            autoPauseUsbSearch = settings?.usbLaserAutoPauseSearch
                ?: prefs().getBoolean("usb_laser_auto_pause_search", true),
            usbState = usbLaserSwitch?.currentState,
        ) || isSplatPhotoPass() || preScanVioActive || focusCurveActive ||
            calibActive || fullRigCalibActive || viewfinderFreeze.isFrozen

    /**
     * When laser detection is suppressed (`Laser OFF`, `Pre-Scan VIO`, `Splat-Only`, or ChArUco
     * calibration), release the dark 2 ms manual laser shutter so both cameras run clean Auto-Exposure
     * (and immediately restore manual laser shutter when `Laser ON` resumes).
     */
    private fun effectiveCameraSettings(st: AppSettings, suppressLaser: Boolean = shouldSuppressLaser()): AppSettings =
        if (suppressLaser && (st.manualExposure || st.uwManualExposure)) {
            st.copy(manualExposure = false, uwManualExposure = false)
        } else {
            st
        }

    /** Settings changed here (focus lock, board, laser): reload them and hand them on. */
    private fun applySettingsLive() {
        val st = AppSettings.load(this)
        settings = st
        stereoRig?.let { curRig ->
            if (kotlin.math.abs(curRig.userBaselineOverrideMm - st.stereoBaselineOverrideMm) > 1e-4) {
                val refreshed = curRig.copy(
                    userBaselineOverrideMm = st.stereoBaselineOverrideMm,
                ).let { r ->
                    val pB = r.protectedBaselineMeters
                    val base = if (pB >= 0.003) {
                        val pinned = StereoCameraRig.pinTransformBaseline(r.tWideFromUw, pB)
                        r.copy(
                            tWideFromUw = pinned,
                            tUwFromWide = StereoCameraRig.invertSe3(pinned),
                            baselineMeters = pB,
                        )
                    } else r
                    base.withCalibratedUwIntrinsics(filesDir)
                }
                stereoRig = refreshed
                stereoStatusText = "Stereo: ${refreshed.summary}"
                processor.stereoRig = refreshed
                if (vio != null) {
                    stopVioAfterFinishedScan()
                }
            }
        }
        val suppressLaser = shouldSuppressLaser()
        if (::tagTracker.isInitialized) {
            tagTracker.setTagSizeMm(st.tagSizeMm)
            tagTracker.maskLaser = st.tagMaskLaser
            tagTracker.mode = st.tagMode
            processor.preferTagPose = st.tagMode == TagTracker.Mode.TAGS_ONLY
        }
        syncVioLoopClosureForTagMode(st = st)
        camera.forceAutofocus = shouldForceSplatAutofocus(isSplatPhotoPass())
        processor.laserSuppressed = suppressLaser
        processor.laserGpuAccel = st.laserGpuAccel
        processor.liveLaserCnnEnabled = false
        processor.stereoLaserEnabled = !suppressLaser && stereoRig != null && st.stereoLaserEnabled
        processor.stereoLaserDirect = stereoRig != null && st.stereoLaserDirect
        if (suppressLaser) processor.lastStereoLaser = null
        processor.pauseWideVioInBoxEnabled = st.pauseWideVioInBox
        processor.boardFreePlaneMode = st.boardFreePlaneMode
        b.overlay.boardFreePlaneMode = st.boardFreePlaneMode
        syncFocusModeToPipeline(st)
        processor.updateTargetFps(st.targetFps)
        b.fusionPreviewView.targetArFps = st.targetFps
        syncRangeSettings()
        camera.applySettings(effectiveCameraSettings(st, suppressLaser))
        processor.configure(nativeConfigForCurrentStep(st, suppressLaser))
        splatLaserSuppressed = suppressLaser
        syncLaserStraightnessOverlay()
        val prefGpuLock = prefs().getBoolean(PREF_GPU_MAX_LOCK, RootGpuClockLocker.DEFAULT_ENABLED)
        gpuMaxLockEnabled = prefGpuLock
        syncGpuClockLock()
        applyCleanChromeVisibility()
        syncLaserSwitchUi()
    }

    private fun nativeConfigForCurrentStep(st: AppSettings, suppressLaser: Boolean): String {
        val raw = st.nativeConfig(info)
        if (!suppressLaser) return raw
        return runCatching {
            val j = JSONObject(raw)
            j.optJSONObject("laser")?.put("enabled", false)
            j.toString()
        }.getOrDefault(raw)
    }

    /** Push locked-focus distance ± tolerance into FrameProcessor's live capture gate (inactive in AF). */
    private fun syncRangeSettings() {
        val st = settings ?: return
        val suppressLaser = shouldSuppressLaser()
        processor.applyRangeSettings(
            st,
            focusTargetMm() ?: 380.0,
            laserEnabled = st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus && !suppressLaser && laserEnabled(),
        )
    }

    // ── processing-thread callbacks ──────────────────────────────────────────

    override fun onResult(r: FrameResult) {
        fps.tick(r.timestampNs)
        zuptGtSampleHook?.invoke(r)
        governor?.let { g ->
            val photos = r[H.PHOTO_STATE].toInt()
            // one size per calibration solve, and per photo session (its stills share one K)
            g.frozen = r.flag(H.CALIB_ACTIVE) || r[H.CALIB_STATE].toInt() == Calib.SOLVING ||
                (photos != Photo.OFF && photos != Photo.NO_PHOTOS)
            val from = g.size
            // frames still in flight from before a switch say nothing about the new size
            if (r[H.FRAME_W].toInt() != from.width || r[H.FRAME_H].toInt() != from.height) return@let
            g.onFrame(r.procMs, System.nanoTime())?.let { idx ->
                info?.analysisSizes?.getOrNull(idx)?.let { size ->
                    Log.i(TAG, "resolution $from -> ${size.width}x${size.height}")
                    camera.setAnalysisSize(size)
                }
            }
        }
        val ev = r.events()
        if (ev and (Ev.INTRINSICS_SAVED or Ev.PLANE_SAVED) != 0) {
            main.post {
                if (ev and Ev.PLANE_SAVED != 0) {
                    cachedBoardPlaneMtime = -1L
                    AppSettings.saveStereoLaserDirect(this, forceAutoPlane = false)
                    applySettingsLive()
                    Toast.makeText(this, "✓ Board laser plane saved and selected", Toast.LENGTH_SHORT).show()
                }
                if (ev and Ev.INTRINSICS_SAVED != 0) {
                    Toast.makeText(this, "✓ Camera calibration (K) saved", Toast.LENGTH_SHORT).show()
                }
                if (!readiness.isCalibStep(wizard.step)) {
                    wizard.completed(currentReadiness())
                } else {
                    renderWizard()
                }
            }
        }
        // Drive live Half-Ball Dome HUD during Focus Curve or single Camera K calibration.
        if (!fullRigCalibActive) {
            if (focusCurveActive || r.flag(H.CALIB_ACTIVE)) {
                val calCount = r[H.CALIB_COUNT].let { if (it.isNaN()) 0 else it.toInt() }
                val calTarget = r[H.CALIB_TARGET].let { if (it.isNaN() || it <= 0f) 40 else it.toInt() }
                if (calCount < focusCurveLastCalibCount) {
                    focusCurveLastCalibCount = calCount
                }
                val justCaptured = r.flag(H.CALIB_ACTIVE) && calCount > focusCurveLastCalibCount
                if (justCaptured) focusCurveLastCalibCount = calCount
                if (r.flag(H.DETECTED) && r[H.ROLL].isFinite() && r[H.PITCH].isFinite()) {
                    focusCurveDome.updateFromBoardEulerDeg(
                        r[H.ROLL].toDouble(),
                        r[H.PITCH].toDouble(),
                        sensorOrientationDeg = processor.sensorOrientation,
                        recordSample = justCaptured,
                    )
                } else {
                    focusCurveDome.markBoardLost()
                }
                focusCurveDome.progressFrac = (calCount.toFloat() / calTarget.toFloat()).coerceIn(0f, 1f)
                b.overlay.domeGuide = focusCurveDome.snapshot()
            } else if (b.overlay.domeGuide != null) {
                b.overlay.domeGuide = null
            }
        }
        b.overlay.postInvalidateOnAnimation()
        if (hudPending.compareAndSet(false, true)) {
            main.postDelayed({
                hudPending.set(false)
                renderHud()
            }, HUD_PERIOD_MS)
        }
    }

    override fun onPhotoDue() {
        camera.captureStill()
    }

    /** A still is back (still thread): route to active Splat / Fusion HD still session or Rust core photo session. */
    private fun onStill(s: Still) {
        val activeStill = splatSession ?: fusionStillSession
        if (activeStill != null) {
            val isManual = if (s.cameraIndex == 0) splatPendingManualStill.getAndSet(false) else false
            recordSplatOrFusionStill(activeStill, s, overridePose16 = null, overrideOmega = null, isManual = isManual)
            return
        }
        if (s.cameraIndex != 0) return
        val file = photoDir?.let { File(it, "photos/.pending_${s.timestampNs}.jpg") } ?: return
        try {
            file.writeBytes(s.jpeg)
        } catch (e: IOException) {
            main.post { onStillFailed("photo not written: ${e.message}", false) }
            return
        }
        val arg = JSONObject().put("file", file.absolutePath).put("ts", s.timestampNs)
            .put("w", s.width).put("h", s.height)
        processor.command(Cmd.PHOTO_ADD, arg.toString())
    }

    /**
     * Records a primary/secondary Splat or Fusion Pass 1 still (either Camera2 HD JPEG or 60 Hz
     * Lucky-Frame encoded JPEG) with blur rejection, exact timestamp pose/focus lookup, and
     * 3D dome/preview updates.
     */
    private fun recordSplatOrFusionStill(
        activeStill: SplatCaptureSession,
        rawStill: Still,
        overridePose16: DoubleArray?,
        overrideOmega: FloatArray?,
        isManual: Boolean,
    ) {
        synchronized(stillWriteLock) {
            if (activeStill !== splatSession && activeStill !== fusionStillSession && activeStill !== preScanPhotoSession) return
            if (activeStill.sessionDir.absolutePath in discardedSessionDirs) return
            try {
                val sharp = if (rawStill.cameraIndex == 0) {
                    if (rawStill.sharpness.isFinite() && rawStill.sharpness > 0f) {
                        rawStill.sharpness
                    } else {
                        SplatLuckyFrameSelector.computeJpegSharpness(rawStill.jpeg)
                    }
                } else {
                    Float.NaN
                }
                if (rawStill.cameraIndex == 0 && activeStill.shouldRejectForBlur(sharp, isManual = isManual)) {
                    Log.i(
                        TAG,
                        "Splat Capture v2: skipped blurry frame (sharp=%.1f, src=%s, skipped=%d)".format(
                            Locale.US, sharp, rawStill.captureSource, activeStill.rejectedBlurryCount,
                        ),
                    )
                    main.post {
                        if (!isFinishing && !isDestroyed) renderWizard()
                    }
                    return
                }

                val queried = if (overridePose16 == null) processor.queryRecordedPoseAndOmegaAt(rawStill.timestampNs) else null
                val basePose16 = overridePose16?.takeIf { it.size == 16 }
                    ?: queried?.first?.takeIf { it.size == 16 }
                    ?: processor.lastVioPose16
                val baseOmega = overrideOmega?.takeIf { it.size == 3 && it.all(Float::isFinite) }
                    ?: if (queried != null) queried.second.takeIf { it.size == 3 && it.all(Float::isFinite) } else processor.lastVioOmegaCam
                val focusD = when {
                    rawStill.cameraIndex != 0 -> Float.NaN
                    rawStill.focusDiopters.isFinite() && rawStill.focusDiopters >= 0f -> rawStill.focusDiopters
                    else -> camera.focusDioptersAt(rawStill.timestampNs)
                }
                val smearPx = if (rawStill.pixelSmearPx.isFinite()) {
                    rawStill.pixelSmearPx
                } else if (rawStill.cameraIndex == 0 && rawStill.exposureNs > 0L) {
                    val poseObj = basePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
                    val estSmear = SplatLuckyFrameSelector.computePixelSmearPx(
                        speedMS = processor.lastVioSpeedMS,
                        omegaDegS = processor.lastVioOmegaDegS,
                        exposureNs = rawStill.exposureNs,
                        focalPx = wideFocalPxForWidth(rawStill.width),
                        sceneDepthM = estimateSplatTargetDepthM(activeStill, poseObj, focusD),
                    )
                    if (estSmear.isFinite()) estSmear.toFloat() else Float.NaN
                } else {
                    Float.NaN
                }
                val enrichedStill = if (sharp == rawStill.sharpness && smearPx == rawStill.pixelSmearPx && focusD == rawStill.focusDiopters) {
                    rawStill
                } else {
                    Still(
                        jpeg = rawStill.jpeg,
                        timestampNs = rawStill.timestampNs,
                        width = rawStill.width,
                        height = rawStill.height,
                        rollingShutterSkewNs = rawStill.rollingShutterSkewNs,
                        cameraIndex = rawStill.cameraIndex,
                        physicalId = rawStill.physicalId,
                        rigGroup = rawStill.rigGroup,
                        exposureNs = rawStill.exposureNs,
                        iso = rawStill.iso,
                        focusDiopters = focusD,
                        sharpness = sharp,
                        pixelSmearPx = smearPx,
                        aeLocked = rawStill.aeLocked,
                        captureSource = rawStill.captureSource,
                    )
                }

                val rig = stereoRig
                val poseForStill = if (enrichedStill.cameraIndex == 1 && rig != null && basePose16 != null) {
                    StereoCameraRig.transformPoseWideToUw(basePose16, rig.tUwFromWide)
                } else {
                    basePose16
                }
                val omegaForStill = if (enrichedStill.cameraIndex == 1 && rig != null && baseOmega != null && baseOmega.size >= 3) {
                    val t = rig.tUwFromWide
                    floatArrayOf(
                        (t[0] * baseOmega[0] + t[1] * baseOmega[1] + t[2] * baseOmega[2]).toFloat(),
                        (t[4] * baseOmega[0] + t[5] * baseOmega[1] + t[6] * baseOmega[2]).toFloat(),
                        (t[8] * baseOmega[0] + t[9] * baseOmega[1] + t[10] * baseOmega[2]).toFloat(),
                    )
                } else {
                    baseOmega
                }
                val entry = activeStill.recordStill(
                    enrichedStill,
                    poseForStill,
                    omegaForStill,
                    stereoDepthEngine = null,
                    focusDiopters = focusD,
                )
                if (enrichedStill.cameraIndex == 0) {
                    val pose = basePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
                    if (entry != null && pose != null) {
                        b.fusionPreviewView.pushFrame(null, null, pose, isKeyframe = true)
                    }
                    if (activeStill === splatSession) {
                        b.overlay.splatDomeGuide = activeStill.dome.snapshot()
                    }
                }
                main.post {
                    if (!isFinishing && !isDestroyed) {
                        updateFusionPreviewBadge()
                        renderWizard()
                    }
                }
            } catch (e: IOException) {
                activeStill.onStillFailed()
                main.post { status("High-res still not written: ${e.message}") }
            }
        }
    }

    /**
     * A still did not happen: the core backs off (and stops the photos after a
     * few); when none is possible at all the session carries on without photos.
     */
    private fun onStillFailed(msg: String, fatal: Boolean) {
        val activeStill = splatSession ?: fusionStillSession
        if (activeStill != null) {
            activeStill.onStillFailed()
            status(msg)
            if (fatal) {
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                activeStill.paused = true
                renderWizard()
            }
            return
        }
        if (photoDir == null) return
        status(msg)
        if (fatal) {
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            processor.command(Cmd.PHOTOS_OFF, msg) { renderStatus() }
            camera.setStills(emptyList())
        } else {
            processor.command(Cmd.PHOTO_FAILED, msg) { renderStatus() }
        }
    }

    override fun onMessages(json: String) {
        messages = runCatching { JSONObject(json) }.getOrDefault(messages)
        val kf = messages.optDouble("k_focus", Double.NaN)
        if (kf.isFinite() && kf > 0.01) kFocusDiopters = kf
        syncRangeSettings()
        renderStatus()
    }

    override fun onError(msg: String) {
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }

    // ── HUD / buttons ────────────────────────────────────────────────────────

    private fun renderHud() {
        if (viewfinderFreeze.isFrozen) {
            b.hud.text = VIEWFINDER_FROZEN_HUD
            return
        }
        val r = processor.results.latest() ?: return
        fun f(slot: Int) = r[slot]
        fun has(slot: Int) = !f(slot).isNaN()
        val sb = StringBuilder()
        sb.append("%.0fx%.0f  %.1f fps  proc %.1f ms (board %.1f, laser %.1f)\n".format(
            f(H.FRAME_W), f(H.FRAME_H), fps.fps, r.procMs, f(H.T_BOARD_MS), f(H.T_LASER_MS)))
        sb.append(governor?.let { "auto: ${it.status}" } ?: "fixed resolution").append('\n')
        if (r.flag(H.DETECTED)) {
            sb.append("board %d pts  rms %.2f px  margin %s  focus %s\n".format(
                f(H.N_CORNERS).toInt(), f(H.REPROJ_RMS),
                if (has(H.POSE_MARGIN)) "%.1fx".format(f(H.POSE_MARGIN)) else "-",
                if (has(H.FOCUS_PCT)) "%.0f%%".format(f(H.FOCUS_PCT)) else "-"))
            sb.append("cam X %.1f  Y %.1f  Z %.1f mm  d %.0f\n".format(
                f(H.CAM_X), f(H.CAM_Y), f(H.CAM_Z), f(H.DISTANCE)))
            sb.append("    roll %.1f  pitch %.1f  yaw %.1f deg\n".format(f(H.ROLL), f(H.PITCH), f(H.YAW)))
        } else {
            sb.append("board: not found (%d corners, %d markers)\n".format(f(H.N_CORNERS).toInt(), f(H.N_MARKERS).toInt()))
        }
        sb.append("K: %s  fx %.0f cx %.0f cy %.0f\n".format(
            messages.optString("intrinsics", "?"), f(H.FX), f(H.CX), f(H.CY)))
        when (f(H.LASER_STATE).toInt()) {
            0 -> sb.append("laser: off")
            1 -> sb.append("laser: none (peak %.0f)".format(f(H.LASER_PEAK)))
            else -> {
                sb.append("laser: %d pts  peak %.0f".format(f(H.LASER_POINTS).toInt(), f(H.LASER_PEAK)))
                if (has(H.LASER_LENGTH)) sb.append("  on board %.0f mm @ %.0f deg".format(f(H.LASER_LENGTH), f(H.LASER_ANGLE)))
                if (f(H.IN_VOLUME) > 0f) sb.append("  in volume %d".format(f(H.IN_VOLUME).toInt()))
            }
        }
        if (processor.lastLaserCnnActive) {
            sb.append("  NPU:%s %.1fms (-%d/+%d)".format(
                Locale.US, processor.lastLaserCnnBackend, processor.lastLaserCnnMs,
                processor.lastLaserCnnDropped, processor.lastLaserCnnRecovered,
            ))
        }
        sb.append('\n')
        val plane = when {
            r.flag(H.PLANE_OK) && processor.usingCalibratedPlane -> "ok (BOARD active)"
            r.flag(H.PLANE_OK) -> "ok (stereo override)"
            r.flag(H.PLANE_STALE) -> "STALE (camera re-calibrated)"
            else -> "none"
        }
        sb.append("plane: %s  cloud %d pts %.1f MB".format(plane, f(H.CLOUD_POINTS).toInt(), f(H.CLOUD_MB)))
        val rig = stereoRig
        val zuptTag = if (cachedZuptEnabled) "ON" else "OFF"
        if (rig != null) {
            val vioSrc = if (vio?.stereoVioCamera != null) "UW-120°" else "Wide"
            sb.append("\nstereo: %.1fmm  UW=%d  VIO=%s  ZUPT=%s".format(Locale.US, rig.baselineMm, processor.uwDeliveredFrames, vioSrc, zuptTag))
            processor.lastStereoLaser?.let { sl ->
                sb.append("  slaser=%d/%d (%.1fms)".format(Locale.US, sl.pointCount, sl.attemptedCount, sl.syncGapMs))
                if (sl.planeDeltaMedianMm.isFinite()) {
                    sb.append(" Δplane=%+.1f±%.1fmm".format(Locale.US, sl.planeDeltaMedianMm, sl.planeDeltaMadMm))
                }
            }
        } else {
            sb.append("  ZUPT=%s".format(Locale.US, zuptTag))
        }
        val photoState = f(H.PHOTO_STATE).toInt()
        if (photoState != Photo.OFF) {
            sb.append("\nphotos %d  %s".format(f(H.PHOTO_COUNT).toInt(), photoStateLabel(photoState)))
            if (has(H.CAM_SPEED)) sb.append("  moving %.0f mm/s %.1f deg/s".format(f(H.CAM_SPEED), f(H.CAM_TURN)))
        }
        // the core closed our session (board, camera or calibration changed, the laser plane re-fitted)
        val closedByCore = photoState == Photo.OFF && photoDir != null && f(H.PHOTO_SERIAL).toInt() == photoSerial
        if (expert) when (mode) {
            Mode.CAMERA -> sb.append("\ncalib %d/%d views  last rms %s".format(
                f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(),
                if (has(H.CALIB_RMS)) "%.2f px".format(f(H.CALIB_RMS)) else "-"))
            Mode.LASER -> sb.append("\nlines %d/%d  spread %.2f  last fit %s".format(
                f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_SPREAD),
                if (has(H.PLANE_RMS)) "%.2f mm".format(f(H.PLANE_RMS)) else "-"))
            else -> {}
        }
        val th = if (::thermalMonitor.isInitialized) thermalMonitor.sample() else null
        val targetFpsNow = settings?.targetFps ?: 30
        val thCompact = th?.compactTag(fps.fps, targetFpsNow).orEmpty()
        val vNow = vio
        val vioCompact = when {
            ::tagTracker.isInitialized && tagTracker.enabled -> tagStatusSummary()
            vioStarting -> "VIO…"
            vNow == null || vNow.released -> "VIO off"
            !vNow.tracking -> "VIO paused"
            !vNow.initialized -> "VIO init"
            else -> {
                val anchors = vNow.loopAnchorCount
                val loops = vNow.loopClosureCount
                val lc = when {
                    !vNow.loopClosureEnabled -> ""
                    loops > 0 -> " LC:$loops(${anchors}VA)"
                    anchors > 0 -> " LC:0(${anchors}VA)"
                    else -> " LC:0"
                }
                val hzStr = if (vNow.measuredVisualHz >= 1.0) {
                    " %.0fHz".format(Locale.US, vNow.measuredVisualHz)
                } else if (vNow.targetVioHz > 30) {
                    " ${vNow.targetVioHz}Hz"
                } else {
                    ""
                }
                val lgStr = vNow.lastLgMatches.takeIf { it > 0 }?.let { " LG:$it" } ?: ""
                "VIO$hzStr OK$lgStr$lc"
            }
        }
        if (hudCompact) {
            val laserCompact = when (f(H.LASER_STATE).toInt()) {
                0 -> "laser off"
                1 -> "laser 0"
                else -> "${f(H.LASER_POINTS).toInt()}pts"
            }
            val thSuffix = if (thCompact.isNotEmpty()) " · $thCompact" else ""
            if (proHud) {
                val stereoCompact = if (stereoRig != null) {
                    val uwY = lastUwPreviewStats?.let { " Y=${it.meanLuma}" } ?: ""
                    val vioSrc = if (vio?.stereoVioCamera != null) "UW" else "Wide"
                    "UW=${processor.uwDeliveredFrames}$uwY VIO=$vioSrc"
                } else {
                    "mono"
                }
                b.hud.text = "%.0fx%.0f %.1ffps · %s · %s · %s%s".format(
                    Locale.US, f(H.FRAME_W), f(H.FRAME_H), fps.fps, laserCompact, vioCompact, stereoCompact, thSuffix,
                )
            } else {
                b.hud.text = "%.1ffps · %s · %s%s".format(
                    Locale.US, fps.fps, laserCompact, vioCompact, thSuffix,
                )
            }
        } else {
            if (th != null && (th.tempC.isFinite() || th.thermalStatus > 0)) {
                val thLbl = when (th.level) {
                    DeviceThermalMonitor.Level.HOT -> "HOT (info only)"
                    DeviceThermalMonitor.Level.WARM -> "Warm"
                    DeviceThermalMonitor.Level.NORMAL -> "OK"
                }
                val tStr = if (th.tempC.isFinite()) "%.1f°C".format(Locale.US, th.tempC) else "-"
                sb.append("\nthermal: %s (%s · st=%d) · %s".format(Locale.US, tStr, thLbl, th.thermalStatus, vioCompact))
            }
            b.hud.text = sb
        }
        val hudColor = when (th?.level) {
            DeviceThermalMonitor.Level.HOT -> 0xFFF87171.toInt()
            DeviceThermalMonitor.Level.WARM -> 0xFFFBBF24.toInt()
            else -> 0xFFCBD5E1.toInt()
        }
        b.hud.setTextColor(hudColor)
        updateRangeHud(r)

        // every read of r is above: what follows can render, which takes a newer frame
        val newCalib = r.flag(H.CALIB_ACTIVE)
        val newPlane = r.flag(H.PLANE_ACTIVE)
        val newScan = r.flag(H.SCAN_ON)
        if (closedByCore) {
            val dir = photoDir
            val recFlushed = endPhotos()
            // its files are kept: hand them to Download right away rather than at the next start
            dir?.let { exportClosed(it, recFlushed) }
        }
        if (newCalib != calibActive || newPlane != planeActive || newScan != scanOn) {
            val calibJustEnded = calibActive && !newCalib
            calibActive = newCalib
            planeActive = newPlane
            scanOn = newScan
            // If a new camera calibration was saved, either advance the 3-stop focus-curve wizard
            // or reload VIO so SuperVINS syncs the updated K & dist.
            if (calibJustEnded) {
                if (focusCurveActive) {
                    onFocusCurveStopFinished()
                } else {
                    val mt = File(filesDir, "live_intrinsics.json").lastModified()
                    if (mt > 0L && mt != lastIntrinsicsMtime) {
                        lastIntrinsicsMtime = mt
                        cachedCalibGradesKey = -1L
                        processor.reloadFocusIntrinsicsModel()
                        val wideAssess = runCatching {
                            val j = JSONObject(File(filesDir, "live_intrinsics.json").readText())
                            val prior = info?.guess?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) }
                            if (j.optBoolean("calibrated")) CalibrationQuality.assessIntrinsicsJson(j, isUltrawide = false, priorFx960 = prior) else null
                        }.getOrNull()
                        if (wideAssess != null) {
                            val reason = if (wideAssess.reasons.isNotEmpty()) " (${wideAssess.shortReason})" else ""
                            val note = "Camera K [${wideAssess.grade.label}] · ${wideAssess.summary}$reason"
                            status(note)
                            showToast(note, Toast.LENGTH_LONG)
                        }
                        val wasTracking = vio?.tracking == true
                        stopVio()
                        ensureVio {
                            if (wasTracking) vio?.tracking = true
                        }
                        Log.i(TAG, "Reloaded VIO with updated live_intrinsics.json")
                    }
                }
            }
            renderButtons()
        }
        if (!expert) renderWizard()
    }

    /**
     * Live working-distance HUD & capture range gate.
     *
     * Measures distance directly from freehand LASER_CAM 3D points (falling back to board
     * distance when no laser is present). When the capture gate is enabled during a scan,
     * out-of-range frames are dropped in FrameProcessor and board cloud accumulation pauses
     * until the camera returns inside [captureMinCm..captureMaxCm].
     */
    private fun updateRangeHud(r: FrameResult) {
        val st = settings ?: return
        val ev = processor.lastRangeEval
        val targetMm = focusTargetMm() ?: 380.0
        val targetCm = (targetMm / 10.0).roundToInt()
        val tolCm = st.captureToleranceCm
        val minCm = (targetCm - tolCm).coerceAtLeast(8)
        val maxCm = targetCm + tolCm
        val suppressLaser = shouldSuppressLaser()
        val gateOn = !suppressLaser && st.captureRangeEnabled && (st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus) && (laserEnabled() || ev.source == "board")
        val distCm = if (ev.distanceMm.isFinite()) (ev.distanceMm / 10.0).roundToInt() else -1
        val activeCapture = !userPausedScan && (processor.recordingActive || scanOn || rangePausedByApp)
        val nowMs = android.os.SystemClock.elapsedRealtime()
        val inStartGrace = nowMs < scanStartGraceUntilMs && !ev.distanceMm.isFinite()

        // Auto-pause when out of focus range and automatically resume as soon as back in range.
        if (gateOn && activeCapture && !inStartGrace) {
            if (!ev.allowCapture) {
                if (!rangePausedByApp || (scanOn && nowMs - lastRangeCmdMs >= 300L)) {
                    rangePausedByApp = true
                    lastRangeCmdMs = nowMs
                    if (scanOn) processor.command(Cmd.SCAN_STOP)
                }
            } else {
                if (rangePausedByApp || (processor.recordingActive && !scanOn && nowMs - lastRangeCmdMs >= 300L)) {
                    rangePausedByApp = false
                    lastRangeCmdMs = nowMs
                    if (!scanOn) processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
                }
            }
        } else if (rangePausedByApp && (!gateOn || inStartGrace)) {
            rangePausedByApp = false
            lastRangeCmdMs = nowMs
            if (!userPausedScan && !suppressLaser && !scanOn) {
                processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
            }
        }

        val card = b.rangeCard
        val banner = b.rangeBanner
        val sub = b.rangeSub
        val gauge = b.rangeGauge

        // Hide the Scan range card during calibration or Live Mesh; Live Mesh shows its compact red/green dot pill.
        if (liveMesh.active) {
            card.visibility = View.GONE
            b.topDistPill.visibility = View.GONE
            b.cleanDistPill.visibility = View.GONE
            updateLiveMeshDistanceDot(targetMm, tolCm, ev)
            return
        }
        b.liveMeshDistPill.visibility = View.GONE
        updateFusionPreviewBadge()
        if (!proHud) {
            // In Clean Mode, keep the top-left frosted status/distance pill ALWAYS visible on Scan/Splat/Calibrate
            // so the floating top bar stays balanced (shows "Ready" / "Splat" when no laser distance yet).
            val dp = resources.displayMetrics.density
            val onSplat = wizard.step == Step.SPLAT
            val (pillKey, pillText, dotCol, pillFill, pillStroke) = when {
                onSplat -> Quintuple(
                    if (splatSession != null && splatSession?.paused == false) "splat_rec" else "splat_idle",
                    if (splatSession != null) "Splat · ${splatSession?.savedCount ?: 0}" else "Splat",
                    if (splatSession != null && splatSession?.paused == false) 0xFFEF4444.toInt() else 0xFF38BDF8.toInt(),
                    0xA6111622.toInt(),
                    0x2EFFFFFF,
                )
                preScanVioActive -> Quintuple(
                    "prescan",
                    "Pre-Scan",
                    0xFF38BDF8.toInt(),
                    0xA6111622.toInt(),
                    0x4438BDF8,
                )
                ev.status == CaptureRangeGate.Status.IN_RANGE && distCm > 0 -> Quintuple(
                    if (activeCapture) "rec_ok" else "ok",
                    if (activeCapture) "REC · $distCm cm" else "$distCm cm",
                    if (activeCapture) 0xFFEF4444.toInt() else 0xFF34D399.toInt(),
                    if (activeCapture) 0xCC064E3B.toInt() else 0xA6111622.toInt(),
                    if (activeCapture) 0xFF34D399.toInt() else 0x2EFFFFFF,
                )
                ev.status == CaptureRangeGate.Status.TOO_CLOSE && distCm > 0 -> Quintuple(
                    if (gateOn) "close_red" else "close_amb",
                    "◀ $distCm cm",
                    if (gateOn) 0xFFEF4444.toInt() else 0xFFF59E0B.toInt(),
                    if (gateOn) 0xCC451A1A.toInt() else 0xA6111622.toInt(),
                    if (gateOn) 0xFFEF4444.toInt() else 0x80F59E0B.toInt(),
                )
                ev.status == CaptureRangeGate.Status.TOO_FAR && distCm > 0 -> Quintuple(
                    if (gateOn) "far_red" else "far_amb",
                    "▶ $distCm cm",
                    if (gateOn) 0xFFEF4444.toInt() else 0xFFF59E0B.toInt(),
                    if (gateOn) 0xCC451A1A.toInt() else 0xA6111622.toInt(),
                    if (gateOn) 0xFFEF4444.toInt() else 0x80F59E0B.toInt(),
                )
                else -> Quintuple(
                    if (activeCapture) "rec_unk" else "ready",
                    if (activeCapture) "REC · aiming" else "Ready",
                    if (activeCapture) 0xFFEF4444.toInt() else 0xFF34D399.toInt(),
                    0xA6111622.toInt(),
                    0x2EFFFFFF,
                )
            }
            if (lastTopDistStyleKey != pillKey) {
                lastTopDistStyleKey = pillKey
                b.cleanDistPill.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(pillFill)
                    setStroke((1.0f * dp).toInt().coerceAtLeast(1), pillStroke)
                }
                b.cleanDistDot.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.OVAL
                    setColor(dotCol)
                }
            }
            b.cleanDistText.setIfChanged(pillText)
            b.cleanDistPill.visibility = View.VISIBLE
            b.topDistPill.visibility = View.GONE

            val needPauseCard = !suppressLaser && gateOn && activeCapture && !ev.allowCapture
            if (!needPauseCard) {
                card.visibility = View.GONE
                return
            }
        } else {
            b.cleanDistPill.visibility = View.GONE
            b.topDistPill.visibility = View.GONE
        }

        if (suppressLaser || (!expert && wizard.step != Step.FUSION && wizard.step != Step.LASER_ONLY && !readiness.isCalibStep(wizard.step))) {
            card.visibility = View.GONE
            return
        }
        // Hide the floating scan range banner during Board-Guided calibration so the ChArUco board stays unobstructed.
        if (!expert && readiness.isCalibStep(wizard.step) && settings?.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
            card.visibility = View.GONE
            return
        }
        val showCard = activeCapture || distCm > 0 || gateOn
        if (!showCard) {
            card.visibility = View.GONE
            return
        }

        val green = Color.parseColor("#22C55E")
        val red = Color.parseColor("#EF4444")
        val amber = Color.parseColor("#F59E0B")
        val slate = Color.parseColor("#94A3B8")

        val accent: Int
        val titleText: String
        when (ev.status) {
            CaptureRangeGate.Status.IN_RANGE -> {
                accent = green
                titleText = if (activeCapture) "● CAPTURING · $distCm cm" else "● IN RANGE · $distCm cm"
            }
            CaptureRangeGate.Status.TOO_CLOSE -> {
                accent = red
                titleText = if (activeCapture && gateOn) {
                    "◀ TOO CLOSE · $distCm cm · PAUSED"
                } else {
                    "◀ TOO CLOSE · $distCm cm (min $minCm)"
                }
            }
            CaptureRangeGate.Status.TOO_FAR -> {
                accent = red
                titleText = if (activeCapture && gateOn) {
                    "▶ TOO FAR · $distCm cm · PAUSED"
                } else {
                    "▶ TOO FAR · $distCm cm (max $maxCm)"
                }
            }
            CaptureRangeGate.Status.UNKNOWN -> {
                accent = if (activeCapture && gateOn && !ev.allowCapture) amber else slate
                titleText = when {
                    activeCapture && gateOn && !ev.allowCapture -> "○ NO TARGET · PAUSED"
                    activeCapture -> "● CAPTURING · aiming…"
                    else -> "Focus $targetCm cm ±$tolCm cm"
                }
            }
        }

        val skipped = processor.rangeSkippedFrames
        val subText = buildString {
            append(
                when {
                    gateOn -> "Focus $targetCm ±$tolCm cm ($minCm–$maxCm)"
                    !st.manualFocus -> "Autofocus (range gate off)"
                    else -> "Gate off · Focus $targetCm ±$tolCm cm"
                }
            )
            if (activeCapture && skipped > 0) append(" · $skipped skipped")
            append(" · tap")
        }

        card.visibility = View.VISIBLE
        banner.text = titleText
        banner.setTextColor(accent)
        sub.text = subText

        if (distCm > 0) {
            gauge.visibility = View.VISIBLE
            // Center the gauge on calibrated focus (50% = targetCm; 0% = target - 2*tol; 100% = target + 2*tol).
            val halfSpan = (tolCm * 2.0).coerceAtLeast(10.0)
            val norm = 0.5 + (distCm - targetCm) / (2.0 * halfSpan)
            gauge.progress = (norm * 100.0).roundToInt().coerceIn(2, 100)
            gauge.progressTintList = android.content.res.ColorStateList.valueOf(accent)
        } else {
            gauge.visibility = View.GONE
        }
    }

    /**
     * Compact red-green-red focus distance dot shown during Live Mesh (works with laser ON or OFF
     * by falling back from laser depth to live TSDF center-raycast depth).
     */
    private fun updateLiveMeshDistanceDot(targetMm: Double, tolCm: Int, laserEval: CaptureRangeGate.Eval) {
        val tolMm = tolCm * 10.0
        val minMm = (targetMm - tolMm).coerceAtLeast(80.0)
        val maxMm = targetMm + tolMm
        val rawMm = when {
            laserEval.distanceMm.isFinite() -> laserEval.distanceMm
            liveMesh.liveCenterDepthMm.isFinite() -> liveMesh.liveCenterDepthMm
            else -> Double.NaN
        }
        val src = if (laserEval.distanceMm.isFinite()) laserEval.source else "mesh"
        val ev = liveMeshRangeGate.evaluateDistance(rawMm, src, gateEnabled = true, minMm = minMm, maxMm = maxMm)
        val distCm = if (ev.distanceMm.isFinite()) (ev.distanceMm / 10.0).roundToInt() else -1
        val targetCm = (targetMm / 10.0).roundToInt()

        val dotColor: Int
        val label: String
        when (ev.status) {
            CaptureRangeGate.Status.IN_RANGE -> {
                dotColor = Color.parseColor("#22C55E") // bright green: optimal focus distance
                label = "$distCm cm"
            }
            CaptureRangeGate.Status.TOO_CLOSE -> {
                dotColor = Color.parseColor("#EF4444") // bright red: too close
                label = "Too close · $distCm cm"
            }
            CaptureRangeGate.Status.TOO_FAR -> {
                dotColor = Color.parseColor("#EF4444") // bright red: too far
                label = "Too far · $distCm cm"
            }
            CaptureRangeGate.Status.UNKNOWN -> {
                dotColor = Color.parseColor("#64748B") // neutral grey until surface measured
                label = "Focus $targetCm ±$tolCm cm"
            }
        }
        val dotBg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.OVAL
            setColor(dotColor)
            setStroke((1.5f * resources.displayMetrics.density).toInt().coerceAtLeast(1), Color.argb(120, 255, 255, 255))
        }
        b.liveMeshDistPill.visibility = View.VISIBLE
        b.liveMeshDistDot.background = dotBg
        b.liveMeshDistText.text = label
    }

    /** Sleek obsidian bottom sheet to configure Focus Mode, Background Wall Clip, Range Gate, and Focus Sweep. */
    private fun showRangeDialog() {
        val st = settings ?: return
        var enabled = st.captureRangeEnabled
        var tolCm = st.captureToleranceCm
        var maxDepthCm = st.laserMaxDepthCm
        var selectedFocusMode = st.focusMode
        var sweepNearCm = processor.focusSweep.nearCm.coerceIn(10, 80)
        var sweepFarCm = processor.focusSweep.farCm.coerceIn(sweepNearCm + 4, 150)
        var sweepSpeedTenths = (processor.focusSweep.sweepRateDps * 10.0).roundToInt().coerceIn(5, 120)
        var pauseWideVio = processor.pauseWideVioInBoxEnabled
        var pauseWideVioChanged = false

        val targetMm = focusTargetMm() ?: 380.0
        val targetCm = (targetMm / 10.0).roundToInt()
        val targetDiopters = 1000.0 / targetMm
        val calRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
        val kdBadge = if (calRng != null) {
            "K(D) %.0f–%.0f cm".format(Locale.US, 100.0 / calRng.second, 100.0 / calRng.first)
        } else "±1.6 D safe cap"

        val dp = resources.displayMetrics.density
        fun px(v: Float) = (v * dp).toInt()
        fun rounded(fill: Int, stroke: Int = 0, r: Float = 14f, sw: Float = 1f) =
            android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadius = r * dp
                setColor(fill)
                if (stroke != 0) setStroke((sw * dp).toInt().coerceAtLeast(1), stroke)
            }
        fun styleSeek(sb: android.widget.SeekBar) {
            sb.progressTintList = android.content.res.ColorStateList.valueOf(0xFF6366F1.toInt())
            sb.thumbTintList = android.content.res.ColorStateList.valueOf(0xFFA5B4FC.toInt())
            sb.progressBackgroundTintList = android.content.res.ColorStateList.valueOf(0x33FFFFFF)
        }
        fun sectionLabel(text: String) = TextView(this).apply {
            this.text = text.uppercase(Locale.US)
            textSize = 10.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            letterSpacing = 0.08f
            setTextColor(0xFF64748B.toInt())
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(12f)
                bottomMargin = px(6f)
                marginStart = px(2f)
            }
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
            setPadding(px(16f), px(10f), px(16f), px(18f))
        }
        sheet.addView(View(this).apply {
            background = rounded(0x40FFFFFF, r = 99f)
            layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                gravity = Gravity.CENTER_HORIZONTAL
                bottomMargin = px(10f)
            }
        })

        // Header: Focus & Range + calibrated pill + Cancel
        val hdr = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                bottomMargin = px(8f)
            }
        }
        val titleCol = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        titleCol.addView(TextView(this).apply {
            text = "Focus & Depth Range"
            textSize = 16.5f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
        })
        titleCol.addView(TextView(this).apply {
            text = "Calibrated focus: $targetCm cm (%.1f D)".format(Locale.US, targetDiopters)
            textSize = 11.5f
            setTextColor(0xFF94A3B8.toInt())
        })
        liveLaserAfHealth(st)?.let { afAlert ->
            titleCol.addView(TextView(this).apply {
                text = (if (afAlert.isError) "⚠ " else "") + afAlert.cueText
                textSize = 11.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(afAlert.color)
                setPadding(0, px(3f), 0, 0)
            })
        }
        hdr.addView(titleCol)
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

        // 1. Focus Mode selector cards
        content.addView(sectionLabel("Focus Mode"))
        val modeOptions = listOf(
            Triple(AppSettings.FocusMode.LIVE_LASER_AF, "Live Laser AF", "Follows live laser line · $kdBadge"),
            Triple(AppSettings.FocusMode.BOX_AF, "3D Scan Box AF", "Tracks locked 3D box · $kdBadge"),
            Triple(AppSettings.FocusMode.LOCKED, "Locked Focus", "Fixed lens distance + range gate"),
            Triple(AppSettings.FocusMode.FOCUS_SWEEP, "Focus Sweep", "Multi-depth sweep · $kdBadge"),
        )
        val modeCards = ArrayList<Triple<AppSettings.FocusMode, LinearLayout, TextView>>()
        lateinit var syncVisibilityForMode: () -> Unit

        modeOptions.forEachIndexed { i, (fm, label, sub) ->
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                setPadding(px(13f), px(10f), px(13f), px(10f))
                isClickable = true
                isFocusable = true
                layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                    if (i > 0) topMargin = px(6f)
                }
            }
            val tCol = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            tCol.addView(TextView(this).apply {
                text = label
                textSize = 13.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(Color.WHITE)
            })
            tCol.addView(TextView(this).apply {
                text = sub
                textSize = 11.5f
                setTextColor(0xFF94A3B8.toInt())
            })
            val checkTv = TextView(this).apply {
                text = "✓"
                textSize = 15f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFF818CF8.toInt())
            }
            card.addView(tCol)
            card.addView(checkTv)
            card.setOnClickListener {
                selectedFocusMode = fm
                syncVisibilityForMode()
            }
            modeCards += Triple(fm, card, checkTv)
            content.addView(card)
        }

        // 2. Background Wall Clip card (always visible)
        content.addView(sectionLabel("Background Wall Clip"))
        val clipCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
            setPadding(px(14f), px(12f), px(14f), px(10f))
        }
        val clipHdr = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val clipTitleTv = TextView(this).apply {
            text = "Drop laser points farther than"
            textSize = 13f
            setTextColor(0xFFE2E8F0.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val clipBadgeTv = TextView(this).apply {
            textSize = 12f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(0xFF93C5FD.toInt())
            background = rounded(0x2238BDF8, r = 8f)
            setPadding(px(9f), px(3f), px(9f), px(3f))
        }
        clipHdr.addView(clipTitleTv)
        clipHdr.addView(clipBadgeTv)
        val clipSeek = android.widget.SeekBar(this).apply {
            max = 85 // 25..110 cm
            progress = (maxDepthCm - 25).coerceIn(0, 85)
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(6f)
            }
        }
        styleSeek(clipSeek)
        clipCard.addView(clipHdr)
        clipCard.addView(clipSeek)
        content.addView(clipCard)

        // 3. Locked Focus Range Gate card (shown when Locked Focus selected)
        val gateCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
            setPadding(px(14f), px(10f), px(14f), px(10f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(10f)
            }
        }
        val gateRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        gateRow.addView(TextView(this).apply {
            text = "Pause capture outside focus band"
            textSize = 13f
            setTypeface(null, android.graphics.Typeface.BOLD)
            setTextColor(Color.WHITE)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        })
        val toggle = com.google.android.material.materialswitch.MaterialSwitch(this).apply {
            isChecked = enabled
        }
        gateRow.addView(toggle)
        val tolLabel = TextView(this).apply {
            textSize = 12f
            setTextColor(0xFF94A3B8.toInt())
            setPadding(0, px(6f), 0, px(2f))
        }
        val tolSeek = android.widget.SeekBar(this).apply {
            max = 36 // 4..40 cm
            progress = (tolCm - 4).coerceIn(0, 36)
        }
        styleSeek(tolSeek)
        gateCard.addView(gateRow)
        gateCard.addView(tolLabel)
        gateCard.addView(tolSeek)
        content.addView(gateCard)

        // 4. Focus Sweep settings card (shown ONLY when Focus Sweep selected!)
        val sweepCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
            setPadding(px(14f), px(12f), px(14f), px(12f))
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                topMargin = px(10f)
            }
        }
        val sweepNearLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()) }
        val sweepNearSeek = android.widget.SeekBar(this).apply { max = 70; progress = (sweepNearCm - 10).coerceIn(0, 70) }
        styleSeek(sweepNearSeek)
        val sweepFarLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()); setPadding(0, px(6f), 0, 0) }
        val sweepFarSeek = android.widget.SeekBar(this).apply { max = 135; progress = (sweepFarCm - 15).coerceIn(0, 135) }
        styleSeek(sweepFarSeek)
        val sweepSpeedLabel = TextView(this).apply { textSize = 12.5f; setTextColor(0xFFE2E8F0.toInt()); setPadding(0, px(6f), 0, 0) }
        val sweepSpeedSeek = android.widget.SeekBar(this).apply { max = 115; progress = (sweepSpeedTenths - 5).coerceIn(0, 115) }
        styleSeek(sweepSpeedSeek)
        sweepCard.addView(sweepNearLabel)
        sweepCard.addView(sweepNearSeek)
        sweepCard.addView(sweepFarLabel)
        sweepCard.addView(sweepFarSeek)
        sweepCard.addView(sweepSpeedLabel)
        sweepCard.addView(sweepSpeedSeek)

        fun syncLabels() {
            val lo = (targetCm - tolCm).coerceAtLeast(8)
            val hi = targetCm + tolCm
            tolLabel.text = "Allowed tolerance: ±$tolCm cm  ($lo–$hi cm)"
            clipBadgeTv.text = if (maxDepthCm >= 110) "Off" else "≤ $maxDepthCm cm"
            sweepNearLabel.text = "Sweep near: $sweepNearCm cm"
            sweepFarLabel.text = "Sweep far: $sweepFarCm cm"
            sweepSpeedLabel.text = String.format(Locale.US, "Sweep speed: %.1f D/s", sweepSpeedTenths / 10f)
        }
        if (calRng != null) {
            val calNearCm = (100.0 / calRng.second).roundToInt().coerceIn(10, 80)
            val calFarCm = (100.0 / calRng.first).roundToInt().coerceIn(calNearCm + 4, 150)
            sweepCard.addView(TextView(this).apply {
                text = "Match K(D) Curve ($calNearCm–$calFarCm cm)"
                textSize = 12.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFF93C5FD.toInt())
                gravity = Gravity.CENTER
                background = rounded(0x1E38BDF8, 0x4038BDF8, r = 10f)
                setPadding(px(12f), px(9f), px(12f), px(9f))
                layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = px(10f)
                }
                setOnClickListener {
                    sweepNearCm = calNearCm
                    sweepFarCm = calFarCm
                    sweepNearSeek.progress = (sweepNearCm - 10).coerceIn(0, 70)
                    sweepFarSeek.progress = (sweepFarCm - 15).coerceIn(0, 135)
                    syncLabels()
                }
            })
        }
        content.addView(sweepCard)

        // Optional Stereo VIO in-box toggle (only when Box AF or box locked)
        var pauseWideCard: LinearLayout? = null
        if (stereoRig != null && st.stereoSuperVins) {
            val pCard = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                background = rounded(0xFF161B27.toInt(), 0x1AFFFFFF, r = 14f)
                setPadding(px(14f), px(8f), px(14f), px(8f))
                layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = px(10f)
                }
            }
            pCard.addView(TextView(this).apply {
                text = "Pause Wide stereo VIO inside 3D box"
                textSize = 12.5f
                setTextColor(0xFFCBD5E1.toInt())
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            val pSw = com.google.android.material.materialswitch.MaterialSwitch(this).apply {
                isChecked = pauseWideVio
                setOnCheckedChangeListener { _, checked ->
                    pauseWideVio = checked
                    pauseWideVioChanged = true
                }
            }
            pCard.addView(pSw)
            pauseWideCard = pCard
            content.addView(pCard)
        }

        // Secondary links row
        if (processor.targetTracker.isLocked || (!expert && !readiness.isCalibStep(wizard.step) && photoDir == null && splatSession == null)) {
            val linkRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                    topMargin = px(10f)
                }
            }
            if (processor.targetTracker.isLocked) {
                linkRow.addView(TextView(this).apply {
                    text = "Clear 3D Box"
                    textSize = 12f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(0xFFFDA4AF.toInt())
                    gravity = Gravity.CENTER
                    background = rounded(0x22F43F5E, 0x45F43F5E, r = 10f)
                    setPadding(px(10f), px(9f), px(10f), px(9f))
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply { marginEnd = px(6f) }
                    setOnClickListener {
                        dlg.dismiss()
                        clearTrackedTarget()
                    }
                })
            }
            if (!expert && !readiness.isCalibStep(wizard.step) && photoDir == null && splatSession == null) {
                linkRow.addView(TextView(this).apply {
                    text = "Open Calibrate ▸"
                    textSize = 12f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(0xFF93C5FD.toInt())
                    gravity = Gravity.CENTER
                    background = rounded(0x16FFFFFF, 0x22FFFFFF, r = 10f)
                    setPadding(px(10f), px(9f), px(10f), px(9f))
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                    setOnClickListener {
                        dlg.dismiss()
                        openStep(Step.CALIBRATE)
                    }
                })
            }
            content.addView(linkRow)
        }

        syncVisibilityForMode = {
            modeCards.forEach { (fm, card, checkTv) ->
                val sel = fm == selectedFocusMode
                card.background = rounded(
                    if (sel) 0xFF1A2238.toInt() else 0xFF161B27.toInt(),
                    if (sel) 0xFF6366F1.toInt() else 0x1AFFFFFF,
                    r = 12f,
                    sw = if (sel) 1.3f else 1f,
                )
                checkTv.visibility = if (sel) View.VISIBLE else View.INVISIBLE
            }
            gateCard.visibility = if (selectedFocusMode == AppSettings.FocusMode.LOCKED) View.VISIBLE else View.GONE
            sweepCard.visibility = if (selectedFocusMode == AppSettings.FocusMode.FOCUS_SWEEP) View.VISIBLE else View.GONE
            pauseWideCard?.visibility = if (selectedFocusMode == AppSettings.FocusMode.BOX_AF || processor.targetTracker.isLocked) View.VISIBLE else View.GONE
        }

        toggle.setOnCheckedChangeListener { _, checked ->
            enabled = checked
            syncLabels()
        }
        tolSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) { tolCm = 4 + p; syncLabels() }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
        clipSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, p: Int, fromUser: Boolean) { maxDepthCm = 25 + p; syncLabels() }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
        sweepNearSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
                sweepNearCm = (10 + progress).coerceIn(10, 80)
                if (sweepFarCm < sweepNearCm + 4) {
                    sweepFarCm = (sweepNearCm + 4).coerceAtMost(150)
                    sweepFarSeek.progress = (sweepFarCm - 15).coerceIn(0, 135)
                }
                syncLabels()
            }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
        sweepFarSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) {
                sweepFarCm = (15 + progress).coerceIn(15, 150)
                if (sweepNearCm > sweepFarCm - 4) {
                    sweepNearCm = (sweepFarCm - 4).coerceAtLeast(10)
                    sweepNearSeek.progress = (sweepNearCm - 10).coerceIn(0, 70)
                }
                syncLabels()
            }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
        sweepSpeedSeek.setOnSeekBarChangeListener(object : android.widget.SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: android.widget.SeekBar?, progress: Int, fromUser: Boolean) { sweepSpeedTenths = (5 + progress).coerceIn(5, 120); syncLabels() }
            override fun onStartTrackingTouch(sb: android.widget.SeekBar?) {}
            override fun onStopTrackingTouch(sb: android.widget.SeekBar?) {}
        })
        syncLabels()
        syncVisibilityForMode()

        // Vivid Indigo Apply CTA pinned cleanly at bottom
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
                AppSettings.saveCaptureRange(this@MainActivity, enabled, tolCm, maxDepthCm)
                AppSettings.saveFocusSweep(
                    this@MainActivity,
                    selectedFocusMode == AppSettings.FocusMode.FOCUS_SWEEP,
                    sweepNearCm,
                    sweepFarCm,
                    sweepSpeedTenths / 10f,
                )
                processor.focusSweep.nearCm = sweepNearCm
                processor.focusSweep.farCm = sweepFarCm
                processor.focusSweep.sweepRateDps = sweepSpeedTenths / 10.0
                if (pauseWideVioChanged) {
                    AppSettings.savePauseWideVioInBox(this@MainActivity, pauseWideVio)
                    processor.pauseWideVioInBoxEnabled = pauseWideVio
                    notifyAutoBox(
                        if (pauseWideVio) "Stereo VIO: pauses Wide inside 3D box (mono UW + IMU)"
                        else "Stereo VIO: stays full UW + Wide ON inside 3D box",
                    )
                }
                val lockD = if (selectedFocusMode == AppSettings.FocusMode.LOCKED && !st.manualFocus) {
                    camera.focusDiopters ?: processor.lastLaserFocusDiopters.takeIf { it.isFinite() && it > 0.2f }
                } else null
                applyFocusMode(selectedFocusMode, lockDiopters = lockD, notify = false)
                applySettingsLive()
                updateScanBoxBar()
                renderWizard()
                dlg.dismiss()
            }
        })

        dlg.setContentView(sheet)
        dlg.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
        dlg.show()
        (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
    }

    private enum class AutoBoxStage { IDLE, PICK_LONG, PREVIEW_LONG, PICK_WIDE }

    private val autoBoxExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-autobox", 2)
                }
            }
            r.run()
        }, "es-autobox").apply { isDaemon = true }
    }
    @Volatile private var autoBoxStage: AutoBoxStage = AutoBoxStage.IDLE
    @Volatile private var autoBoxFastSamWarming: Boolean = false
    @Volatile private var autoBoxView1: TwoViewAutoBox.ViewMask? = null
    @Volatile private var autoBoxPendingView1: AutoBoxMasker.Output? = null
    @Volatile private var autoBoxDidResetLoopForSession: Boolean = false
    @Volatile private var autoBoxBusy: Boolean = false
    private val autoBoxOverlaySeq = java.util.concurrent.atomic.AtomicLong(0L)
    @Volatile private var autoBoxCaptureGen: Int = 0
    /** When true, the 3D Scan Box is frozen (XYZ dots hidden; taps cannot move the box). */
    private var scanBoxLocked: Boolean = false
    /** When true, displays VIO 3D landmarks & LighterGlue saved marks on preview while refitting the laser plane. */
    private var planeRefitMarksRequested: Boolean = false
    private var baselineJumpDialog: AlertDialog? = null
    private var scanBoxBar: android.widget.HorizontalScrollView? = null
    private var scanBoxBarBg: android.graphics.drawable.GradientDrawable? = null
    private var scanBoxAutoBtn: TextView? = null
    private var scanBoxMinusBtn: TextView? = null
    private var scanBoxSizeLabel: TextView? = null
    private var scanBoxPlusBtn: TextView? = null
    private var scanBoxNearBtn: TextView? = null
    private var scanBoxFarBtn: TextView? = null
    private var scanBoxLockBtn: TextView? = null
    private var scanBoxTapBtn: TextView? = null
    private var scanBoxQuotaBtn: TextView? = null
    private var scanBoxAfBtn: TextView? = null
    private var scanBoxTagsBtn: TextView? = null
    private var scanBoxSweepBtn: TextView? = null
    private var scanBoxClearBtn: TextView? = null

    private fun toggleQuickBoxTags() {
        if (autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy) {
            cancelPendingAutoBox(updateUi = false)
        }
        val next = if (tagTracker.enabled) TagTracker.Mode.OFF else TagTracker.Mode.VIO_PLUS_TAGS
        tagTracker.mode = next
        processor.preferTagPose = false
        AppSettings.saveTagMode(this, next)
        syncVioLoopClosureForTagMode()
        livePoseMode = if (next == TagTracker.Mode.VIO_PLUS_TAGS) {
            LiveMeshController.PoseMode.VIO_TAGS
        } else {
            LiveMeshController.PoseMode.VIO
        }
        liveMesh.setPoseMode(livePoseMode)
        updateLiveMeshButtons()
        if (next == TagTracker.Mode.VIO_PLUS_TAGS && vio?.tracking != true) {
            toggleVioTracking()
        }
        updateScanBoxBar()
        renderWizard()
        val sizeStr = String.format(Locale.US, "%.0f", tagTracker.tagSizeMm)
        notifyAutoBox(
            if (next == TagTracker.Mode.VIO_PLUS_TAGS) {
                "$sizeStr mm Tag Stabilization ON — keep 2–4 markers visible around object"
            } else {
                "12 mm Tag Stabilization OFF (SuperVINS VIO only)"
            },
        )
    }

    private fun setBoxAutofocusEnabled(enabled: Boolean) {
        val next = if (enabled) AppSettings.FocusMode.BOX_AF else AppSettings.FocusMode.LIVE_LASER_AF
        applyFocusMode(next)
    }

    private fun setFocusSweepEnabled(enabled: Boolean) {
        val next = if (enabled) AppSettings.FocusMode.FOCUS_SWEEP else AppSettings.FocusMode.LIVE_LASER_AF
        applyFocusMode(next)
    }

    /** Single authoritative focus-mode switcher shared across Calibrate, ScanBox bar, and Range dialog. */
    private fun applyFocusMode(
        focusMode: AppSettings.FocusMode,
        lockDiopters: Float? = null,
        notify: Boolean = true,
    ) {
        val closest = ((info?.maxDiopters ?: 10f) * 10).toInt().coerceIn(0, 100)
        val tenths = lockDiopters?.let { (it * 10f).roundToInt().coerceIn(0, closest) }
        AppSettings.saveFocusMode(this, focusMode, lockDioptersTenths = tenths)
        if (focusMode == AppSettings.FocusMode.LOCKED && lockDiopters != null) {
            processor.refFocusDiopters = lockDiopters
        }
        val st = AppSettings.load(this)
        settings = st
        syncFocusModeToPipeline(st)
        syncRangeSettings()
        camera.applySettings(effectiveCameraSettings(st))
        updateScanBoxBar()
        renderWizard()
        if (notify) {
            val calRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
            val kdNote = if (calRng != null) {
                "K(D) live %.0f–%.0f cm".format(Locale.US, 100.0 / calRng.second, 100.0 / calRng.first)
            } else "±1.6 D VIO-safe cap"
            val msg = when (focusMode) {
                AppSettings.FocusMode.LOCKED ->
                    if (st.manualFocus) "Focus: Locked at ${focusText(st.focusDiopters)}"
                    else "Focus: Locked (aim & tap Lock Focus)"
                AppSettings.FocusMode.LIVE_LASER_AF -> "Focus: Live Laser AF ($kdNote)"
                AppSettings.FocusMode.BOX_AF -> "Focus: 3D Scan Box AF ($kdNote · laser ignored)"
                AppSettings.FocusMode.FOCUS_SWEEP ->
                    "Focus: Sweep ${st.focusSweepNearCm}↔${st.focusSweepFarCm} cm ($kdNote)"
            }
            notifyAutoBox(msg)
        }
    }

    private fun syncFocusModeToPipeline(st: AppSettings) {
        val fm = st.focusMode
        processor.liveLaserAfEnabled = fm == AppSettings.FocusMode.LIVE_LASER_AF
        processor.boxAutofocusEnabled = fm == AppSettings.FocusMode.BOX_AF
        processor.focusSweep.enabled = fm == AppSettings.FocusMode.FOCUS_SWEEP
        processor.focusSweep.nearCm = st.focusSweepNearCm
        processor.focusSweep.farCm = st.focusSweepFarCm
        processor.focusSweep.sweepRateDps = st.focusSweepSpeedDps.toDouble()
        // Anchor focus-breathing compensation strictly to Kalibr's calibrated focus_diopters
        // (never overwrite with a drifted manual focus lock!).
        val calRefD = when {
            kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
            st.manualFocus && st.focusDiopters > 0.1f -> st.focusDiopters
            else -> Float.NaN
        }
        if (calRefD.isFinite()) {
            processor.refFocusDiopters = calRefD
        }
        if (fm != AppSettings.FocusMode.LIVE_LASER_AF) {
            processor.resetLiveLaserAf()
            camera.clearLiveLaserFocus()
        }
        if (::b.isInitialized) {
            b.overlay.showLaserAfCrosshair = !shouldSuppressLaser() &&
                !(::liveMesh.isInitialized && liveMesh.active) &&
                fm == AppSettings.FocusMode.LIVE_LASER_AF
        }
        if (fm != AppSettings.FocusMode.FOCUS_SWEEP) camera.clearSweepFocus()
        if (fm != AppSettings.FocusMode.BOX_AF) {
            processor.resetBoxFocusSmoothing()
            camera.clearTrackingFocus()
        }
    }

    /** Reads `files/laser_plane.json` `(baselineMm, rmsMm)` cached by mtime for zero-I/O UI display. */
    private fun readBoardPlaneSummaryCached(): Pair<Double, Double>? {
        val f = File(filesDir, "laser_plane.json")
        if (!f.isFile) {
            cachedBoardPlaneMtime = -1L
            cachedBoardPlaneSummary = null
            return null
        }
        val mt = f.lastModified()
        if (mt == cachedBoardPlaneMtime) return cachedBoardPlaneSummary
        cachedBoardPlaneMtime = mt
        cachedBoardPlaneSummary = runCatching {
            val j = JSONObject(f.readText())
            val d = kotlin.math.abs(j.optDouble("d", Double.NaN))
            val rms = j.optDouble("rms_mm", j.optDouble("rms", Double.NaN))
            if (!d.isFinite() || d < 10.0) null else (d to rms)
        }.getOrNull()
        return cachedBoardPlaneSummary
    }

    private fun setupScanBoxFloatingBar() {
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

    private fun toggleTapToPlaceBox() {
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

    private fun toggleScanBoxLock() {
        if (!processor.targetTracker.isLocked) return
        scanBoxLocked = !scanBoxLocked
        updateScanBoxBar()
        renderWizard()
        notifyAutoBox(
            if (scanBoxLocked) "3D Box locked — 3D point gate active"
            else "3D Box unlocked — drag X/Y/Z dots or pinch to adjust",
        )
    }

    private fun updateScanBoxBar() {
        val bar = scanBoxBar ?: return
        val inScanStep = wizard.step == Step.LASER_ONLY || wizard.step == Step.FUSION || wizard.step == Step.SPLAT
        val recordingOpen = photoDir != null || splatSession != null
        val liveMeshActive = ::liveMesh.isInitialized && liveMesh.active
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
                if (!::tagTracker.isInitialized || !tagTracker.enabled) {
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

    private var activeToast: Toast? = null

    private fun showToast(msg: String, duration: Int = Toast.LENGTH_SHORT) {
        activeToast?.cancel()
        val t = Toast.makeText(this, msg, duration)
        activeToast = t
        t.show()
    }

    private fun notifyAutoBox(msg: String) {
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }

    private fun cancelPendingAutoBox(updateUi: Boolean = true) {
        autoBoxCaptureGen++
        autoBoxStage = AutoBoxStage.IDLE
        autoBoxFastSamWarming = false
        autoBoxView1 = null
        autoBoxPendingView1 = null
        autoBoxDidResetLoopForSession = false
        autoBoxBusy = false
        if (::b.isInitialized) {
            b.overlay.autoBoxMaskOverlay = null
            b.overlay.autoBoxTapModeActive = false
            b.overlay.autoBoxPromptText = null
            b.overlay.postInvalidateOnAnimation()
        }
        if (::processor.isInitialized) {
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
    private fun onAutoBoxPressed() {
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
    private fun onAutoBoxViewfinderTap(tapNormU: Float, tapNormV: Float) {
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
                                if (!isFinishing && !isDestroyed && ::b.isInitialized &&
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
                                        if (!isFinishing && !isDestroyed && ::b.isInitialized &&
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
                                        if (!isFinishing && !isDestroyed && ::b.isInitialized &&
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

    private fun clearTrackedTarget() {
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

    /** Distance the lens was focused at, mm: the saved calibration focus first, then the lock. */
    private fun focusTargetMm(): Double? {
        val fromCalib = kFocusDiopters
        if (fromCalib.isFinite() && fromCalib > 0.01) return 1000.0 / fromCalib
        val st = settings ?: return null
        if (st.manualFocus && st.focusDiopters > 0.01f) return 1000.0 / st.focusDiopters.toDouble()
        return null
    }

    private fun photoStateLabel(state: Int) = when (state) {
        Photo.WAITING -> "waiting"
        Photo.IN_FLIGHT -> "taking..."
        Photo.HOLD_NO_BOARD -> "due: no board"
        Photo.HOLD_POSE_RMS -> "due: pose rms high"
        Photo.HOLD_FEW_CORNERS -> "due: too few board corners"
        Photo.HOLD_SETTLING -> "due: measuring motion"
        Photo.HOLD_MOVING -> "due: hold steady"
        Photo.NO_PHOTOS -> "scan only"
        else -> "?"
    }

    /**
     * [keepSession]: leaving Scan only pauses the scan and saves its cloud (the
     * guided flow comes back to the same session); otherwise the session ends.
     */
    private fun setMode(m: Mode, keepSession: Boolean = false) {
        // leaving a mode stops what it was doing
        when (mode) {
            Mode.CAMERA -> if (m != Mode.CAMERA && calibCollecting()) processor.command(Cmd.CALIB_STOP)
            Mode.LASER -> if (m != Mode.LASER && planeActive) processor.command(Cmd.PLANE_STOP)
            Mode.SCAN -> if (m != Mode.SCAN) {
                if (keepSession) {
                    if (scanOn) processor.command(Cmd.SCAN_STOP)
                } else {
                    if (scanOn) processor.command(Cmd.SCAN_STOP)
                    if (photoDir != null) stopPhotos()
                }
            }
            Mode.VIEW -> {}
        }
        mode = m
        renderButtons()
        renderStatus()
        applyCleanChromeVisibility()
    }

    private fun calibCollecting() = calibActive

    private fun laserEnabled() = PreferenceManager.getDefaultSharedPreferences(this).getBoolean("laser_enabled", true)

    /** Guided steps or the expert mode toggle, as the settings say. */
    private fun applyInterface() {
        val e = expert
        b.steps.visibility = if (e) View.GONE else View.VISIBLE
        b.stepTitle.visibility = if (e) View.GONE else View.VISIBLE
        b.modes.visibility = if (e) View.VISIBLE else View.GONE
        if (e) {
            if (engineSkipBoard != false) {
                engineSkipBoard = false
                processor.setSkipBoard(false)
            }
            b.calibPanel.visibility = View.GONE
            b.modes.check(
                when (mode) {
                    Mode.VIEW -> R.id.modeView
                    Mode.CAMERA -> R.id.modeCamera
                    Mode.LASER -> R.id.modeLaser
                    Mode.SCAN -> R.id.modeScan
                }
            )
        }
        renderButtons()
        renderStatus()
        applyCleanChromeVisibility()
    }

    private fun renderButtons() {
        if (!expert) {
            renderWizard()
            return
        }
        val labels: List<String?> = when (mode) {
            Mode.VIEW -> listOf(
                getString(if (laserEnabled()) R.string.act_laser_on else R.string.act_laser_off),
                if (vio?.tracking == true) "Stop VIO" else "Track VIO",
                if (liveMesh.active) "Close Mesh" else "Live Mesh",
                "Pose: " + livePoseMode.label,
            )
            Mode.CAMERA -> listOf(
                getString(if (calibCollecting()) R.string.act_pause else R.string.act_start),
                getString(R.string.act_capture), getString(R.string.act_reset), getString(R.string.act_forget_k),
            )
            Mode.LASER -> listOf(
                getString(if (planeActive) R.string.act_pause else R.string.act_start),
                getString(R.string.act_force), getString(R.string.act_forget_plane), null,
            )
            Mode.SCAN -> listOf(
                getString(if (scanOn) R.string.act_stop else R.string.act_start),
                getString(R.string.act_export), getString(R.string.act_clear),
                getString(if (photoDir != null) R.string.act_photos_on else R.string.act_photos_off),
            )
        }
        listOf<Button>(b.action1, b.action2, b.action3, b.action4).zip(labels).forEach { (btn, label) ->
            btn.visibility = if (label == null) View.INVISIBLE else View.VISIBLE
            btn.isEnabled = true
            btn.text = label ?: ""
        }
    }

    private fun renderStatus() {
        if (!expert) {
            renderWizard()
            return
        }
        val (hint, key) = when (mode) {
            Mode.VIEW -> R.string.hint_view to "intrinsics"
            Mode.CAMERA -> R.string.hint_camera to "calib"
            Mode.LASER -> R.string.hint_laser to "plane"
            Mode.SCAN -> R.string.hint_scan to "scan"
        }
        val keys = if (mode == Mode.SCAN) listOf(key, "photos") else listOf(key)
        val msg = keys.map { messages.optString(it, "") }.filter { it.isNotEmpty() }.joinToString("\n")
        status(if (msg.isEmpty()) getString(hint) else "$msg\n\n${getString(hint)}")
        syncVioPointsAndPreScanUi()
        if (::b.isInitialized && settings != null) {
            syncLaserStraightnessOverlay()
        }
    }

    private fun syncLaserStraightnessOverlay() {
        val st = settings ?: return
        if (!::b.isInitialized) return
        val suppressLaser = shouldSuppressLaser()
        val inCalib = !expert && readiness.isCalibStep(wizard.step)
        val liveMeshActive = ::liveMesh.isInitialized && liveMesh.active
        b.overlay.showLaserStraightness = !suppressLaser &&
            !fullRigCalibActive &&
            !focusCurveActive &&
            !calibActive &&
            !liveMeshActive &&
            (inCalib || (expert && mode == Mode.LASER))
        b.overlay.hasStereoRigForStraightness = stereoRig != null && st.stereoLaserEnabled
    }

    // ---- guided capture / warm-up feedback ----
    private var captureActive = false
    private var captureBoard = false
    private var captureStartNs = 0L
    private var captureLastNs = 0L
    private var captureTargetS = 30.0
    private var captureQuietS = 0.0
    private var captureSeen = 0
    private var captureFrames = 0
    private var captureTicker: Runnable? = null
    private var warmupActive = false
    private var warmupGatherS = 0.0
    private var pendingScanStart = false
    private var warmupTicker: Runnable? = null
    private var gyroMag = 0f
    private var stillSensors: android.hardware.SensorManager? = null
    private var stillGyroListener: android.hardware.SensorEventListener? = null

    private fun banner(text: String?) {
        val b = findViewById<android.widget.TextView>(R.id.captureBanner) ?: return
        if (text == null) {
            b.visibility = android.view.View.GONE
        } else {
            b.text = text
            b.visibility = android.view.View.VISIBLE
        }
    }

    private fun registerStillSensor(on: Boolean) {
        stillGyroListener?.let { l -> stillSensors?.unregisterListener(l) }
        stillGyroListener = null
        if (!on) return
        val sm = getSystemService(android.hardware.SensorManager::class.java) ?: return
        stillSensors = sm
        val l = object : android.hardware.SensorEventListener {
            override fun onSensorChanged(e: android.hardware.SensorEvent) {
                val m = kotlin.math.sqrt(e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2])
                gyroMag = 0.8f * gyroMag + 0.2f * m
            }
            override fun onAccuracyChanged(s: android.hardware.Sensor?, a: Int) {}
        }
        stillGyroListener = l
        sm.registerListener(l, sm.getDefaultSensor(android.hardware.Sensor.TYPE_GYROSCOPE),
            android.hardware.SensorManager.SENSOR_DELAY_GAME)
    }

    private fun cancelCapture() {
        captureActive = false
        captureTicker?.let { main.removeCallbacks(it) }
        captureTicker = null
        registerStillSensor(false)
        banner(null)
    }

    private fun finishCapture() {
        if (!captureActive) return
        val elapsed = (System.nanoTime() - captureStartNs) / 1e9
        val boardMode = captureBoard
        val quiet = captureQuietS
        val seenPct = if (captureFrames > 0) 100 * captureSeen / captureFrames else 0
        cancelCapture()
        stopTrackerRecorder()
        val msg = if (boardMode)
            "BOARD CAPTURE DONE\n%.1f s recorded · board seen %d%%\nNow: Settings > Calibration > Solve & save".format(elapsed, seenPct)
        else
            "STILL CAPTURE DONE\n%.1f s of quiet recorded\nNow do the board capture".format(quiet)
        banner(msg)
        main.postDelayed({ if (!captureActive) banner(null) }, 6000)
        if (captureReturnToCalib) {
            banner(msg + "\n\npress back to return to Calibration")
        }
        status(if (boardMode) "Board calibration saved (%.1f s, board %d%%)".format(elapsed, seenPct)
               else "Still calibration saved (%.1f s quiet)".format(quiet))
    }

    private fun status(text: String) {
        b.status.text = text
    }

    private fun onAction(i: Int) {
        if (!expert) {
            acts.getOrNull(i)?.takeIf { it.enabled }?.run?.invoke()
            renderWizard()
            return
        }
        val show: (String) -> Unit = { renderStatus() }
        when (mode) {
            Mode.VIEW -> when (i) {
                0 -> {
                    val p = PreferenceManager.getDefaultSharedPreferences(this)
                    p.edit().putBoolean("laser_enabled", !laserEnabled()).apply()
                    applySettingsLive()
                    renderButtons()
                }
                1 -> { toggleVioTracking(); renderButtons() }
                2 -> { if (liveMesh.active) stopLiveMesh() else startLiveMesh(); renderButtons() }
                3 -> { toggleLivePoseMode(); renderButtons() }
            }
            Mode.CAMERA -> when (i) {
                0 -> processor.command(if (calibCollecting()) Cmd.CALIB_STOP else Cmd.CALIB_START, done = show)
                1 -> processor.command(Cmd.CALIB_CAPTURE, done = show)
                2 -> processor.command(Cmd.CALIB_RESET, done = show)
                3 -> processor.command(Cmd.FORGET_INTRINSICS, done = show)
            }
            Mode.LASER -> when (i) {
                0 -> processor.command(if (planeActive) Cmd.PLANE_STOP else Cmd.PLANE_START, done = show)
                1 -> processor.command(Cmd.PLANE_FORCE, done = show)
                2 -> processor.command(Cmd.FORGET_PLANE, done = show)
            }
            Mode.SCAN -> when (i) {
                0 -> {
                    if (scanOn) {
                        userPausedScan = true
                        rangePausedByApp = false
                        processor.command(Cmd.SCAN_STOP, done = show)
                    } else {
                        userPausedScan = false
                        processor.command(Cmd.SCAN_START, done = show)
                    }
                }
                1 -> {
                    val dir = File(getExternalFilesDir(null), "scans").apply { mkdirs() }
                    val name = "scan_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()) + ".ply"
                    val file = File(dir, name)
                    processor.command(Cmd.EXPORT_PLY, file.absolutePath) { msg ->
                        renderStatus()
                        Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                        if (msg.startsWith("exported")) shareScan(file)   // engine.rs export_ply
                    }
                }
                2 -> processor.command(Cmd.CLOUD_CLEAR, done = show)
                3 -> if (photoDir == null) startPhotos() else stopPhotos()
            }
        }
    }

    // ── guided steps ─────────────────────────────────────────────────────────

    private fun readinessOf(r: FrameResult): Readiness {
        val st = settings
        val stereoLaserReady = stereoRig != null && st?.stereoLaserEnabled == true
        return Readiness(
            // Board & camera calibration steps are removed from the guided strip; saved
            // live_intrinsics.json + vendor intrinsics handle camera geometry automatically.
            // With stereo rig active, epipolar stereo laser removes focus-lock and laser-plane prerequisites.
            boardConfirmed = true,
            focusLocked = stereoLaserReady || info?.manualFocus != true || st?.manualFocus == true ||
                st?.focusMode != AppSettings.FocusMode.LOCKED,
            calibrated = true,
            planeReady = stereoLaserReady || r.flag(H.PLANE_OK),
        )
    }

    private fun currentReadiness(): Readiness {
        processor.results.latest()?.let { readiness = readinessOf(it) }
        return readiness
    }

    private fun modeFor(s: Step) = when (s) {
        Step.CALIBRATE -> when {
            calibActive -> Mode.CAMERA
            planeActive -> Mode.LASER
            else -> Mode.VIEW
        }
        Step.CAMERA -> Mode.CAMERA
        Step.LASER -> Mode.LASER
        Step.FUSION, Step.LASER_ONLY -> Mode.SCAN
        Step.BOARD, Step.FOCUS, Step.SPLAT, Step.DONE -> Mode.VIEW
    }

    private fun openStep(s: Step) {
        if (expert) return
        if ((photoDir != null || splatSession != null) && s != wizard.step) {
            Toast.makeText(this, "Finish or Discard the active capture first", Toast.LENGTH_SHORT).show()
            return
        }
        if (s != wizard.step && readiness.isCalibStep(wizard.step) && !readiness.isCalibStep(s)) {
            confirmLeaveWithUnsavedPlane { openStepConfirmed(s) }
            return
        }
        openStepConfirmed(s)
    }

    private fun openStepConfirmed(s: Step) {
        val prevStep = wizard.step
        val rd = currentReadiness()
        if (!wizard.open(s, rd)) {
            Toast.makeText(this, getString(R.string.step_locked, getString(stepLabel(rd.firstOpen))), Toast.LENGTH_SHORT).show()
        }
        if (wizard.step != prevStep) {
            if (planeRefitMarksRequested || processor.showPlaneRefitMarks) {
                processor.cancelAutoLaserPlaneRefit()
            }
            planeRefitMarksRequested = false
            // Always tear down VIO + any old-frame 3D box / pre-scan photos on every tab switch
            // so accumulated drift from a previous tab can never corrupt the next capture.
            cancelPendingAutoBox(updateUi = false)
            if (::processor.isInitialized && processor.targetTracker.isLocked) {
                clearTrackedTarget()
            }
            if (preScanVioActive || preScanPhotoSession != null) {
                preScanVioActive = false
                processor.preScanVioActive = false
                clearPreScanPhotos(deleteFiles = true)
            }
            if (wizard.step != Step.DONE) {
                resumeViewfinderAfterBackgroundWork()
            }
            stopVioAfterFinishedScan()
            b.fusionPreviewView.clearPreview()
            syncMinimapPreview()
            updateScanBoxBar()
        }
        syncSplatCameraMode()
        renderWizard()
    }

    /** Keep lens focus locked in Splat-Only when ArUco tags are active, or let metric K(D)-clamped Box AF own focus when locked on a 3D box. */
    private fun shouldForceSplatAutofocus(inSplat: Boolean): Boolean {
        if (!inSplat || focusCurveActive || calibActive || fullRigCalibActive) return false
        if (settings?.focusMode == AppSettings.FocusMode.BOX_AF && processor.targetTracker.isLocked) return false
        val tagsOn = if (::tagTracker.isInitialized) tagTracker.enabled else (settings?.tagMode != TagTracker.Mode.OFF)
        return !tagsOn
    }

    private fun syncSplatCameraMode() {
        val st = settings ?: return
        val suppressLaser = shouldSuppressLaser()
        val wantAf = shouldForceSplatAutofocus(isSplatPhotoPass())
        val camChanged = (camera.forceAutofocus != wantAf) || (suppressLaser != splatLaserSuppressed)
        camera.forceAutofocus = wantAf
        if (camChanged) {
            camera.applySettings(effectiveCameraSettings(st, suppressLaser))
        }
        processor.laserSuppressed = suppressLaser
        processor.liveLaserCnnEnabled = false
        processor.stereoLaserEnabled = !suppressLaser && stereoRig != null && st.stereoLaserEnabled
        if (suppressLaser) processor.lastStereoLaser = null
        if (::b.isInitialized) {
            b.overlay.showLaserAfCrosshair = !suppressLaser &&
                !(::liveMesh.isInitialized && liveMesh.active) &&
                st.focusMode == AppSettings.FocusMode.LIVE_LASER_AF
        }
        syncRangeSettings()
        if (suppressLaser != splatLaserSuppressed) {
            splatLaserSuppressed = suppressLaser
            processor.configure(nativeConfigForCurrentStep(st, suppressLaser))
        }
        val inCalib = !expert && readiness.isCalibStep(wizard.step)
        val inBoardGuided = inCalib && st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED
        val inBoardFree = inCalib && st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_FREE
        val wasPlaneCalibrating = processor.stereoPlaneCalibrating
        processor.stereoPlaneCalibrating = inBoardFree && stereoRig != null && st.stereoLaserEnabled
        if (wasPlaneCalibrating && !processor.stereoPlaneCalibrating &&
            photoDir == null && splatSession == null && !processor.targetTracker.isLocked
        ) {
            // Leaving board-free laser calibration -> clear calibration-desk KFs
            // so desk keyframes never bleed into the next object Global BA.
            preScanVioActive = false
            processor.preScanVioActive = false
            vio?.resetLoopMap()
            processor.vioMemoryOverlay.clear()
            syncVioPointsAndPreScanUi()
            Log.i(TAG, "Cleared VIO calibration-desk loop & point memory on leaving board-free calibration")
        }
        if (!inBoardFree) planeRefitMarksRequested = false
        val apNow = processor.autoLaserPlane.lockedPlane
        val hasSavedVioPlane = apNow != null && !processor.hasUnsavedAutoPlane &&
            (apNow.source == AutoLaserPlane.SOURCE_VIO_SURFACE || apNow.source == AutoLaserPlane.SOURCE_VIO_ORBIT)
        val showRefitMarks = inBoardFree && stereoRig != null && st.stereoLaserEnabled &&
            (planeRefitMarksRequested || !hasSavedVioPlane)
        processor.showPlaneRefitMarks = showRefitMarks
        b.overlay.showPlaneRefitMarks = showRefitMarks
        vio?.setCalibrationRaCoActive(showRefitMarks)
        syncGpuClockLock()
        b.overlay.showLaserAfCrosshair = !suppressLaser &&
            !(::liveMesh.isInitialized && liveMesh.active) &&
            st.focusMode == AppSettings.FocusMode.LIVE_LASER_AF
        syncLaserStraightnessOverlay()
        if (showRefitMarks && !fullRigCalibActive && !focusCurveActive && !vioStarting && vio?.tracking != true && !warmupActive) {
            ensureVioTrackingForPlaneRefit()
        }
        val liveMeshNeedsBoard = ::liveMesh.isInitialized && liveMesh.active &&
            livePoseMode == LiveMeshController.PoseMode.BOARD
        val zuptNeedsBoard = zuptCalibDialog?.isShowing == true || imuTrustCalibDialog?.isShowing == true
        val freehand = !expert && !captureBoard && !liveMeshNeedsBoard && !zuptNeedsBoard && !inBoardGuided && (
            wizard.step == Step.FUSION ||
                wizard.step == Step.LASER_ONLY ||
                wizard.step == Step.SPLAT ||
                inBoardFree ||
                wizard.step == Step.DONE
        )
        if (freehand != engineSkipBoard) {
            engineSkipBoard = freehand
            processor.setSkipBoard(freehand)
        }
    }

    private fun stepLabel(s: Step): Int = when (s) {
        Step.CALIBRATE -> R.string.step_calibrate
        Step.BOARD -> R.string.step_board
        Step.FOCUS -> R.string.step_focus
        Step.CAMERA -> R.string.step_camera
        Step.LASER -> R.string.step_laser
        Step.FUSION -> R.string.step_fusion
        Step.LASER_ONLY -> R.string.step_laser_only
        Step.SPLAT -> R.string.step_splat
        Step.DONE -> if (lastCaptureKind == Step.DONE) R.string.step_fusion else stepLabel(lastCaptureKind)
    }

    /** The guided panel: step strip, title, what to do and how it goes, the buttons. */
    private fun renderWizard() {
        if (expert) return
        val r = processor.results.latest()
        val rd = r?.let { readinessOf(it) } ?: readiness
        readiness = rd
        val step = wizard.update(rd)
        syncSplatCameraMode()
        if (modeFor(step) != mode) {
            // setMode renders the panel itself, from a newer frame than r
            setMode(modeFor(step), keepSession = true)
            return
        }
        val st = settings ?: return

        val isCalibStep = rd.isCalibStep(step)
        STEPS.forEachIndexed { i, s ->
            val current = (s == Step.CALIBRATE && isCalibStep) ||
                step == s ||
                (step == Step.DONE && s == lastCaptureKind)
            val mark = when {
                current -> "● "
                rd.done(s) -> "✓ "
                else -> ""
            }
            stepViews[i].setIfChanged(mark + getString(stepLabel(s)))
            stepViews[i].setTextColor(if (current) Color.WHITE else if (rd.done(s)) DONE_COLOR else TODO_COLOR)
        }
        b.calibPanel.visibility = if (isCalibStep) View.VISIBLE else View.GONE
        if (isCalibStep) {
            syncingCalibControls = true
            val wfId = if (st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
                R.id.calibModeBoard
            } else {
                R.id.calibModeBoardFree
            }
            if (b.calibWorkflowToggle.checkedButtonId != wfId) {
                b.calibWorkflowToggle.check(wfId)
            }
            val fmId = when (st.focusMode) {
                AppSettings.FocusMode.LOCKED -> R.id.calibFocusLocked
                AppSettings.FocusMode.LIVE_LASER_AF -> R.id.calibFocusLaser
                AppSettings.FocusMode.BOX_AF -> R.id.calibFocusBox
                AppSettings.FocusMode.FOCUS_SWEEP -> R.id.calibFocusSweep
            }
            if (b.calibFocusToggle.checkedButtonId != fmId) {
                b.calibFocusToggle.check(fmId)
            }
            val allowModeSwitch = !focusCurveActive && !fullRigCalibActive
            b.calibWorkflowToggle.isEnabled = allowModeSwitch
            b.calibFocusToggle.isEnabled = allowModeSwitch
            for (idx in 0 until b.calibWorkflowToggle.childCount) {
                b.calibWorkflowToggle.getChildAt(idx).isEnabled = allowModeSwitch
            }
            for (idx in 0 until b.calibFocusToggle.childCount) {
                b.calibFocusToggle.getChildAt(idx).isEnabled = allowModeSwitch
            }
            syncingCalibControls = false
        }

        fun f(slot: Int) = r?.get(slot) ?: Float.NaN
        fun msg(key: String) = messages.optString(key, "").let { if (it.isEmpty()) "" else "\n$it" }
        val title: Int
        val body: String
        when (if (isCalibStep) Step.CALIBRATE else step) {
            Step.CALIBRATE -> {
                val d = camera.focusDiopters
                val kFocus = messages.optDouble("k_focus").toFloat()
                val boardPlane = readBoardPlaneSummaryCached()
                val laserD = processor.lastLaserFocusDiopters
                val hasLaserD = laserD.isFinite() && laserD > 0.2f

                if (fullRigCalibActive) {
                    title = R.string.title_calibrate_board
                    val ui = fullRigCalib.uiState()
                    val snap = fullRigCalib.domeSnapshot()
                    body = formatFullRigBody(ui, snap)
                    acts = fullRigActions(ui)
                } else if (st.calibWorkflow == AppSettings.CalibWorkflow.BOARD_GUIDED) {
                    title = R.string.title_calibrate_board
                    val board = st.board
                    val boardName = AppSettings.BOARD_PRESETS.firstOrNull { it.board == board }?.label
                        ?: "${board.squaresX}×${board.squaresY} · ${board.squareMm} mm"
                    val corners = f(H.N_CORNERS).let { if (it.isNaN()) 0 else it.toInt() }
                    val markers = f(H.N_MARKERS).let { if (it.isNaN()) 0 else it.toInt() }
                    val boardLine = when {
                        r?.flag(H.DETECTED) == true ->
                            "✓ Board ($boardName): $corners corners (%.2f px)".format(Locale.US, f(H.REPROJ_RMS))
                        markers >= 2 ->
                            "⚠ Board ($boardName): $markers markers, 0 corners — tap Board"
                        else ->
                            "○ Board ($boardName): point camera at printed ChArUco board"
                    }
                    val focusLine = when {
                        st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus -> {
                            val kNote = if (!kFocus.isNaN() && kotlin.math.abs(kFocus - st.focusDiopters) > 0.25f) {
                                " · K saved @ ${focusText(kFocus)}"
                            } else ""
                            "✓ Focus: Locked ${focusText(st.focusDiopters)}$kNote"
                        }
                        !st.manualFocus && st.focusMode == AppSettings.FocusMode.LOCKED ->
                            "○ Focus: AF %s @ %s — tap Lock Focus".format(
                                getString(if (camera.focusSettled) R.string.focus_settled else R.string.focus_moving),
                                d?.let { focusText(it) } ?: "?",
                            )
                        else -> {
                            val fmModel = processor.focusIntrinsicsModel
                            val calRng = fmModel.calibratedRangeDiopters
                            val refD = kFocus.takeIf { it.isFinite() && it > 0.1f } ?: st.focusDiopters
                            if (calRng != null) {
                                "● Focus: %s · K(D) live %.0f–%.0f cm (ref %s)".format(
                                    Locale.US, st.focusMode.label,
                                    100.0 / calRng.second, 100.0 / calRng.first, focusText(refD),
                                )
                            } else {
                                "● Focus: ${st.focusMode.label} (ref ${focusText(refD)})"
                            }
                        }
                    }
                    val focusMoved = r?.flag(H.K_CALIBRATED) == true && r?.flag(H.K_OK) == false
                    val kLine = when {
                        focusCurveActive -> {
                            val stopD = focusCurveStops.getOrElse(focusCurveIdx) { 3.0f }
                            val stopCm = (100f / stopD).toInt()
                            val boardDistMm = if (r?.flag(H.DETECTED) == true) f(H.DISTANCE) else Float.NaN
                            val distHint = if (boardDistMm.isFinite() && boardDistMm > 30f) {
                                val cm = (boardDistMm / 10f).toInt()
                                val diff = cm - stopCm
                                val cue = when {
                                    kotlin.math.abs(diff) <= (stopCm * 0.28f).coerceAtLeast(6f) -> "✓ good distance"
                                    diff < 0 -> "move farther"
                                    else -> "move closer"
                                }
                                " · Board ${cm} cm ($cue)"
                            } else {
                                " · point at ChArUco board"
                            }
                            if (focusCurveWaitingToStart && !calibActive) {
                                "● Focus Curve %d/%d · Target ~%d cm (%.1f D)%s — lay board flat, tap Start Stop %d".format(
                                    Locale.US, focusCurveIdx + 1, focusCurveStops.size, stopCm, stopD,
                                    distHint, focusCurveIdx + 1,
                                )
                            } else {
                                val rms = f(H.CALIB_RMS)
                                val sides = focusCurveDome.tiltedSidesCovered()
                                "● Focus Curve %d/%d (~%d cm): %d/%d views · half-ball %d/8 sides · rms %s%s".format(
                                    Locale.US, focusCurveIdx + 1, focusCurveStops.size, stopCm,
                                    f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(), sides,
                                    if (rms.isNaN()) "-" else "%.2f px".format(Locale.US, rms),
                                    distHint,
                                ) + msg("calib")
                            }
                        }
                        calibActive -> {
                            val rms = f(H.CALIB_RMS)
                            val sides = focusCurveDome.tiltedSidesCovered()
                            "● Camera K: %d/%d views · half-ball %d/8 sides · rms %s".format(
                                Locale.US, f(H.CALIB_COUNT).toInt(), f(H.CALIB_TARGET).toInt(), sides,
                                if (rms.isNaN()) "-" else "%.2f px".format(Locale.US, rms),
                            ) + msg("calib")
                        }
                        focusMoved && processor.focusIntrinsicsModel.hasEmpiricalCurve &&
                            st.focusMode != AppSettings.FocusMode.LOCKED -> {
                            val calRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
                            if (calRng != null) {
                                "✓ Camera K: live K(D) active (%.0f–%.0f cm · %d stops)".format(
                                    Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                    processor.focusIntrinsicsModel.curveKnots.size,
                                )
                            } else {
                                "✓ Camera K: live K(D) active"
                            }
                        }
                        focusMoved ->
                            "⚠ Camera K: focus moved since calibration — relock K focus or tap Camera K"
                        else ->
                            "✓ Camera K: %s".format(messages.optString("intrinsics", "ready"))
                    }
                    val planeLine = when {
                        planeActive -> {
                            val rms = f(H.PLANE_RMS)
                            "● Laser Plane: %d/%d lines · spread %.2f · rms %s".format(
                                Locale.US, f(H.PLANE_LINES).toInt(), f(H.PLANE_TARGET).toInt(), f(H.PLANE_SPREAD),
                                if (rms.isNaN()) "-" else "%.2f mm".format(Locale.US, rms),
                            ) + msg("plane")
                        }
                        r?.flag(H.PLANE_STALE) == true ->
                            "⚠ Laser Plane: stale (camera K changed) — tap Laser Plane"
                        boardPlane != null -> {
                            val rmsStr = if (boardPlane.second.isFinite()) " (%.2f mm RMS)".format(Locale.US, boardPlane.second) else ""
                            "✓ Laser Plane: Board Calib %.0f mm%s".format(Locale.US, boardPlane.first, rmsStr)
                        }
                        else ->
                            "○ Laser Plane: not calibrated — shine laser on board & tap Laser Plane"
                    }
                    body = "$boardLine\n$focusLine\n$kLine\n$planeLine"
                    acts = when {
                        focusCurveActive && !calibActive -> listOf(
                            Act("Start Stop ${focusCurveIdx + 1}") { beginCurrentFocusCurveStopCapture() },
                            if (focusCurveIdx + 1 < focusCurveStops.size) {
                                Act("Skip Stop") { prepareFocusCurveStop(focusCurveIdx + 1) }
                            } else {
                                Act("Finish", enabled = focusCurveModel?.hasEmpiricalCurve == true) {
                                    finishFocusCurveCalibration(completed = true)
                                }
                            },
                            Act("Cancel") { finishFocusCurveCalibration(completed = false) },
                            null,
                        )
                        focusCurveActive && calibActive -> listOf(
                            Act(getString(R.string.act_pause)) { processor.command(Cmd.CALIB_STOP) },
                            Act(getString(R.string.act_reset)) { processor.command(Cmd.CALIB_RESET) },
                            Act("Cancel") {
                                focusCurveCancelling = true
                                processor.command(Cmd.CALIB_STOP)
                            },
                            null,
                        )
                        planeActive -> listOf(
                            Act(getString(R.string.act_pause)) { processor.command(Cmd.PLANE_STOP) },
                            Act("Fit & Save", enabled = f(H.PLANE_LINES) >= 3f) {
                                processor.command(Cmd.PLANE_FORCE)
                            },
                            Act("Board") { chooseBoardOrImport(kFocus) },
                            null,
                        )
                        calibActive -> listOf(
                            Act(getString(R.string.act_pause)) { processor.command(Cmd.CALIB_STOP) },
                            Act(getString(R.string.act_reset)) { processor.command(Cmd.CALIB_RESET) },
                            Act("Board") { chooseBoardOrImport(kFocus) },
                            null,
                        )
                        else -> listOf(
                            Act("Laser Plane") {
                                ensureLaserOn()
                                processor.command(Cmd.PLANE_START) { msg ->
                                    if (msg.isNotBlank()) status(msg)
                                    renderWizard()
                                }
                            },
                            Act("Camera K") {
                                focusCurveDome.reset("HALF-BALL · CAMERA K", requiredSides = 6)
                                focusCurveLastCalibCount = 0
                                processor.command(Cmd.CALIB_START)
                            },
                            Act("Board / K") { chooseBoardOrImport(kFocus) },
                            if (st.focusMode == AppSettings.FocusMode.LOCKED) {
                                Act("Use Laser AF") { unlockFocus() }
                            } else {
                                Act("Lock Focus", enabled = d != null) { d?.let { lockFocus(it) } }
                            },
                        )
                    }
                } else {
                    title = R.string.title_calibrate_board_free
                    val focusLine = buildString {
                        when (st.focusMode) {
                            AppSettings.FocusMode.LOCKED -> {
                                if (st.manualFocus) append("✓ Focus: Locked ${focusText(st.focusDiopters)}")
                                else append("○ Focus: AF @ ${d?.let { focusText(it) } ?: "?"} — aim laser & tap Laser AF Lock")
                            }
                            AppSettings.FocusMode.LIVE_LASER_AF -> {
                                val fmModel = processor.focusIntrinsicsModel
                                val calRng = fmModel.calibratedRangeDiopters
                                if (calRng != null) {
                                    append("✓ Focus: Live Laser AF (%.0f–%.0f cm K(D) curve)".format(
                                        Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                    ))
                                } else {
                                    val refD = fmModel.refDiopters.takeIf { it.isFinite() && it > 0.1 }?.toFloat()
                                        ?: st.focusDiopters
                                    append("✓ Focus: Live Laser AF (thin-lens @ ${focusText(refD)} — tap AF Curve)")
                                }
                            }
                            AppSettings.FocusMode.BOX_AF -> {
                                val fmModel = processor.focusIntrinsicsModel
                                val calRng = fmModel.calibratedRangeDiopters
                                if (calRng != null) {
                                    append("✓ Focus: 3D Box AF (%.0f–%.0f cm K(D) curve · place box on capture tab)".format(
                                        Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                    ))
                                } else {
                                    val refD = fmModel.refDiopters.takeIf { it.isFinite() && it > 0.1 }?.toFloat()
                                        ?: st.focusDiopters
                                    append("✓ Focus: 3D Box AF (thin-lens @ ${focusText(refD)} · place box on capture tab)")
                                }
                            }
                            AppSettings.FocusMode.FOCUS_SWEEP -> {
                                val fmModel = processor.focusIntrinsicsModel
                                val calRng = fmModel.calibratedRangeDiopters
                                append("✓ Focus: Sweep ${st.focusSweepNearCm}↔${st.focusSweepFarCm} cm @ %.1f D/s".format(Locale.US, st.focusSweepSpeedDps))
                                if (calRng != null) {
                                    append(" · K(D) live (%.0f–%.0f cm)".format(
                                        Locale.US, 100.0 / calRng.second, 100.0 / calRng.first,
                                    ))
                                }
                            }
                        }
                        if (hasLaserD) append(" · Laser @ ${focusText(laserD)}")
                    }
                    val stereoOn = stereoRig != null && st.stereoLaserEnabled
                    val ap = processor.autoLaserPlane.lockedPlane
                    val prog = processor.autoLaserPlane.lastProgress
                    val vioSurf = processor.vioSurfaceCalibrator.lastStatus
                    val vioOrb = processor.vioOrbitCalibrator.lastStatus
                    val vioOv = processor.vioSurfaceCalibrator.lastOverlay
                    val laserPausedNow = processor.laserSuppressed
                    val vioNow = vio
                    val vioCalibTag = when {
                        vioNow == null || !vioNow.tracking -> "VIO starting…"
                        !vioNow.initialized -> "VIO init — move gently"
                        else -> vioLoopLabel(vioNow, "VIO OK")
                    }
                    val stereoLine = when {
                        !stereoOn ->
                            "○ Stereo rig OFF — enable Wide + Ultrawide in Settings, or switch to Board-Guided"
                        ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_ORBIT -> {
                            val grade = ap.qualityGrade()
                            val icon = when (grade) {
                                AutoLaserPlane.QualityGrade.GOOD -> "✓"
                                AutoLaserPlane.QualityGrade.FAIR -> "◐"
                                AutoLaserPlane.QualityGrade.BAD -> "⚠"
                            }
                            val modeTag = when {
                                vioOrb.baSolving -> "VIO-orbit · solving 6-DoF BA…"
                                vioOrb.baPolished -> "VIO-orbit · 6-DoF BA"
                                else -> "VIO-orbit"
                            }
                            val extras = buildString {
                                append("Err ±%.2fmm".format(Locale.US, ap.residualMadMm))
                                if (ap.azimuthSpanDeg.isFinite()) append(" · Az %.0f°".format(Locale.US, ap.azimuthSpanDeg))
                                if (ap.activeBins > 0) append(" · ${ap.activeBins} angles")
                                if (ap.framesAccepted > 0) append(" · ${ap.framesAccepted} fr")
                                if (ap.deskMadMm.isFinite()) append(" · Desk ±%.2fmm".format(Locale.US, ap.deskMadMm))
                                val weak = ap.weakReasons()
                                if (weak.isNotEmpty() && grade != AutoLaserPlane.QualityGrade.GOOD) {
                                    append(" · Fix: ${weak.take(2).joinToString(", ")}")
                                }
                            }
                            val jumpWarnLine = processor.pendingBaselineJumpWarning?.let { "\n${it.message()}" } ?: ""
                            "%s Laser Plane [%s · %s]: %.1f mm · Yaw %+.2f° · Roll %+.2f° · %s\n%s%s".format(
                                Locale.US, icon, grade.label, modeTag, ap.baselineMm, ap.yawDeg, ap.rollDeg, vioCalibTag, extras, jumpWarnLine,
                            )
                        }
                        ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_SURFACE -> {
                            val grade = ap.qualityGrade()
                            val icon = when (grade) {
                                AutoLaserPlane.QualityGrade.GOOD -> "✓"
                                AutoLaserPlane.QualityGrade.FAIR -> "◐"
                                AutoLaserPlane.QualityGrade.BAD -> "⚠"
                            }
                            val zStr = if (ap.zMinMm.isFinite() && ap.zMaxMm.isFinite() && ap.zMaxMm > ap.zMinMm) {
                                "%.0f–%.0fcm (%.0fmm)".format(Locale.US, ap.zMinMm / 10.0, ap.zMaxMm / 10.0, ap.zSpanMm)
                            } else {
                                "%.0fmm span".format(Locale.US, ap.zSpanMm)
                            }
                            val extras = buildString {
                                append("MAD %.2fmm".format(Locale.US, ap.residualMadMm))
                                if (ap.totalPoints > 0) append(" · Inl %.0f%%".format(Locale.US, ap.inlierFrac * 100.0))
                                append(" · Z $zStr")
                                if (ap.activeBins > 0) append(" · ${ap.activeBins} bins")
                                if (ap.azimuthSpanDeg.isFinite()) append(" · Az %.0f°".format(Locale.US, ap.azimuthSpanDeg))
                                if (ap.deskMadMm.isFinite()) append(" · Desk ±%.2fmm".format(Locale.US, ap.deskMadMm))
                                if (ap.maxBinBiasMm.isFinite()) append(" · Bias %.1fmm".format(Locale.US, ap.maxBinBiasMm))
                                if (ap.estErr30cmMm.isFinite()) append(" · @30cm ±%.1fmm".format(Locale.US, ap.estErr30cmMm))
                                if (ap.sigmaYawDeg.isFinite()) append(" · σYaw %.2f°".format(Locale.US, ap.sigmaYawDeg))
                                val weak = ap.weakReasons()
                                if (weak.isNotEmpty() && grade != AutoLaserPlane.QualityGrade.GOOD) {
                                    append(" · Fix: ${weak.take(2).joinToString(", ")}")
                                }
                            }
                            val jumpWarnLine = processor.pendingBaselineJumpWarning?.let { "\n${it.message()}" } ?: ""
                            "%s Laser Plane [%s]: %.1f mm · Yaw %+.2f° · Roll %+.2f° · %s\n%s%s".format(
                                Locale.US, icon, grade.label, ap.baselineMm, ap.yawDeg, ap.rollDeg, vioCalibTag, extras, jumpWarnLine,
                            )
                        }
                        ap != null && vioOrb.framesAccepted > 0 ->
                            "◐ Stereo %.1f mm (Yaw %+.1f°) · VIO-Orbit %d/%d angles · %.0f°/%.0f° · %d fr%s · %s".format(
                                Locale.US, ap.baselineMm, ap.yawDeg,
                                vioOrb.sectorsPopulated, vioOrb.requiredSectors,
                                vioOrb.azimuthSpanDeg, vioOrb.requiredSpanDeg,
                                vioOrb.framesAccepted,
                                if (vioOrb.solving) " · solving…" else "",
                                vioCalibTag,
                            )
                        ap != null && (vioSurf.totalPoints > 0 || vioSurf.surfaceDetected) ->
                            "◐ Stereo %.1f mm (Yaw %+.1f° · ±%.1f) · VIO-Surf %d/%d bins · %.0f/%.0f mm · Az %.0f° · %d/%d pts · %s".format(
                                Locale.US, ap.baselineMm, ap.yawDeg, ap.residualMadMm,
                                vioSurf.activeBins, vioSurf.requiredBins, vioSurf.zSpanMm, vioSurf.requiredSpanMm,
                                vioSurf.azimuthSpanDeg, vioSurf.totalPoints, vioSurf.requiredPoints, vioCalibTag,
                            )
                        ap != null ->
                            "◐ Laser Plane [STEREO]: %.1f mm · Yaw %+.2f° · Roll %+.2f° (±%.1f mm) · %s — orbit any 3D object ≥60° to lock VIO-orbit".format(
                                Locale.US, ap.baselineMm, ap.yawDeg, ap.rollDeg, ap.residualMadMm, vioCalibTag,
                            )
                        vioNow == null || !vioNow.initialized ->
                            if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                                "○ 12–56cm Distance Sweep: %s (move gently, then sweep flat surface 12–56 cm & rotate ≥75°)".format(vioCalibTag)
                            } else {
                                "○ VIO-Orbit Plane: %s (move gently, then orbit any 3D object ≥60° across 3 angles)".format(vioCalibTag)
                            }
                        st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT && vioOrb.baSolving ->
                            "⏳ VIO-Orbit Plane: running 6-DoF Global BA on %d frames (%.0f°)… · %s".format(
                                Locale.US, vioOrb.framesAccepted, vioOrb.azimuthSpanDeg, vioCalibTag,
                            )
                        st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT && vioOrb.framesAccepted > 0 ->
                            "○ VIO-Orbit Plane: %d/%d angles · %.0f°/%.0f° · %d fr%s%s · %s".format(
                                Locale.US,
                                vioOrb.sectorsPopulated, vioOrb.requiredSectors,
                                vioOrb.azimuthSpanDeg, vioOrb.requiredSpanDeg,
                                vioOrb.framesAccepted,
                                if (vioOrb.solving) " · solving…" else "",
                                if (laserPausedNow) " · Laser OFF" else "",
                                vioCalibTag,
                            )
                        vioSurf.totalPoints > 0 || vioSurf.surfaceDetected || st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP ->
                            "○ 12–56cm Sweep Plane: %d/%d bins · %.0f/%.0f mm · Az %.0f° · %d/%d pts · %s%s".format(
                                Locale.US, vioSurf.activeBins, vioSurf.requiredBins, vioSurf.zSpanMm, vioSurf.requiredSpanMm,
                                vioSurf.azimuthSpanDeg, vioSurf.totalPoints, vioSurf.requiredPoints, vioCalibTag,
                                if (laserPausedNow) " · Laser OFF" else "",
                            )
                        vioOv?.surfaceDetected == true && laserPausedNow ->
                            "○ VIO-Orbit Plane: turn laser ON and orbit any 3D object ≥60° · %s".format(vioCalibTag)
                        else ->
                            "○ VIO-Orbit Plane: point laser at a 3D object (cube/box) & orbit ≥60°%s · %s".format(
                                if (laserPausedNow) " (laser OFF)" else "",
                                vioCalibTag,
                            )
                    }
                    val boardStale = r?.flag(H.PLANE_STALE) == true || (boardPlane != null && r != null && !r.flag(H.PLANE_OK))
                    val saveStateTag = when {
                        ap == null || ap.source == AutoLaserPlane.SOURCE_STEREO -> ""
                        processor.hasUnsavedAutoPlane -> " · UNSAVED — tap Save Plane"
                        else -> " · Saved ✓"
                    }
                    val activePlaneLine = when {
                        st.stereoLaserDirect && ap != null -> {
                            val srcTag = when (ap.source) {
                                AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                                AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                                else -> "Stereo"
                            }
                            "Active plane: $srcTag Auto-Plane (%.1f mm%s)".format(Locale.US, ap.baselineMm, saveStateTag)
                        }
                        st.stereoLaserDirect ->
                            if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                                "Active plane: 12–56cm Sweep Auto-Plane (waiting for lock…)"
                            } else {
                                "Active plane: 3D Orbit Auto-Plane (waiting for lock…)"
                            }
                        boardPlane != null && boardStale && ap != null -> {
                            val srcTag = when (ap.source) {
                                AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                                AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                                else -> "Stereo"
                            }
                            "Active plane: $srcTag Auto-Plane (%.1f mm%s · Board Calib STALE)".format(Locale.US, ap.baselineMm, saveStateTag)
                        }
                        boardPlane != null && boardStale ->
                            "Active plane: Board Calib STALE (camera K changed) — recalibrate on Board tab"
                        boardPlane != null -> {
                            val rmsStr = if (boardPlane.second.isFinite()) ", %.2f mm RMS".format(Locale.US, boardPlane.second) else ""
                            "Active plane: Board Calib (%.0f mm%s)".format(Locale.US, boardPlane.first, rmsStr)
                        }
                        ap != null -> {
                            val srcTag = when (ap.source) {
                                AutoLaserPlane.SOURCE_VIO_SURFACE -> "VIO-surface"
                                AutoLaserPlane.SOURCE_VIO_ORBIT -> "VIO-fit"
                                else -> "Stereo"
                            }
                            "Active plane: $srcTag Auto-Plane (%.1f mm%s)".format(Locale.US, ap.baselineMm, saveStateTag)
                        }
                        else ->
                            if (st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP) {
                                "Active plane: Tap Refit Plane & sweep across 12–56 cm (Mode: ${st.boardFreePlaneMode.label})"
                            } else {
                                "Active plane: Tap Refit Plane & orbit any 3D object ≥60° (Mode: ${st.boardFreePlaneMode.label})"
                            }
                    }
                    body = "$focusLine\n$stereoLine\n$activePlaneLine"
                    val isSweepMode = st.boardFreePlaneMode == AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP
                    val modeToggleLabel = if (isSweepMode) "Mode: 12–56cm" else "Mode: 3D Orbit"
                    val hasSolvedVioPlane = ap != null && ap.source != AutoLaserPlane.SOURCE_STEREO
                    val canSavePlane = hasSolvedVioPlane && (isSweepMode || (!vioOrb.baSolving && !vioOrb.solving))
                    acts = if (planeRefitMarksRequested || processor.showPlaneRefitMarks) {
                        if (isSweepMode) {
                            listOf(
                                Act("Save Plane", enabled = canSavePlane) {
                                    saveCurrentBoardFreeLaserPlane()
                                },
                                Act(modeToggleLabel, enabled = stereoOn) {
                                    switchBoardFreePlaneMode()
                                },
                                Act("Reset", enabled = stereoOn) {
                                    startCleanBoardFreePlaneRefit()
                                },
                                Act("Cancel") {
                                    cancelBoardFreePlaneRefit()
                                },
                            )
                        } else {
                            listOf(
                                Act("Save Plane", enabled = canSavePlane) {
                                    saveCurrentBoardFreeLaserPlane()
                                },
                                Act(
                                    if (vioOrb.baSolving) "Solving BA…" else "Solve BA",
                                    enabled = stereoOn && vioOrb.framesAccepted >= 20 && !vioOrb.baSolving && !vioOrb.solving,
                                ) {
                                    if (!processor.triggerVioOrbitGlobalBaSolve()) {
                                        Toast.makeText(this, "Need ≥20 orbit frames across ≥3 angles first", Toast.LENGTH_SHORT).show()
                                    }
                                },
                                Act(modeToggleLabel, enabled = stereoOn && !vioOrb.baSolving) {
                                    switchBoardFreePlaneMode()
                                },
                                Act("Cancel") {
                                    cancelBoardFreePlaneRefit()
                                },
                            )
                        }
                    } else if (hasSolvedVioPlane && processor.hasUnsavedAutoPlane) {
                        listOf(
                            Act("Save Plane", enabled = canSavePlane) {
                                saveCurrentBoardFreeLaserPlane()
                            },
                            Act("Refit Plane", enabled = stereoOn) {
                                startCleanBoardFreePlaneRefit()
                            },
                            Act(modeToggleLabel, enabled = stereoOn) {
                                switchBoardFreePlaneMode()
                            },
                            Act("Cancel") {
                                cancelBoardFreePlaneRefit()
                            },
                        )
                    } else {
                        listOf(
                            Act("Refit Plane", enabled = stereoOn) {
                                startCleanBoardFreePlaneRefit()
                            },
                            Act(modeToggleLabel, enabled = stereoOn) {
                                switchBoardFreePlaneMode()
                            },
                            if (st.focusMode == AppSettings.FocusMode.LOCKED) {
                                Act("Use Laser AF") { applyFocusMode(AppSettings.FocusMode.LIVE_LASER_AF) }
                            } else {
                                Act("AF Curve") { promptStartFocusCurveCalibration() }
                            },
                            when {
                                stereoOn && boardPlane != null ->
                                    Act(if (st.stereoLaserDirect) "Use Board" else "Use Stereo") {
                                        AppSettings.saveStereoLaserDirect(this, forceAutoPlane = !st.stereoLaserDirect)
                                        applySettingsLive()
                                    }
                                st.focusMode == AppSettings.FocusMode.LOCKED ->
                                    Act("AF Curve") { promptStartFocusCurveCalibration() }
                                else ->
                                    Act("Range / Sweep") { showRangeDialog() }
                            },
                        )
                    }
                }
            }
            Step.BOARD, Step.FOCUS, Step.CAMERA, Step.LASER -> {
                title = R.string.title_calibrate_board
                body = ""
                acts = listOf(null, null, null, null)
            }
            Step.FUSION, Step.LASER_ONLY -> {
                title = R.string.title_fusion
                val open = photoDir != null
                val recFrames = hybridRecorder?.savedFrames ?: 0
                val skipped = processor.rangeSkippedFrames
                val laserPts = f(H.LASER_POINTS).let { if (it.isNaN()) 0 else it.toInt() }
                val vioText = when {
                    tagTracker.enabled -> tagStatusSummary()
                    vioStarting -> "VIO starting…"
                    vio == null -> "VIO off"
                    vio?.tracking != true -> "VIO paused"
                    vio?.initialized == true -> vioLoopLabel(vio!!, "SuperVINS OK")
                    else -> "SuperVINS init"
                }
                val targetCm = ((focusTargetMm() ?: 380.0) / 10.0).roundToInt()
                val tolCm = st.captureToleranceCm
                val loCm = (targetCm - tolCm).coerceAtLeast(8)
                val hiCm = targetCm + tolCm
                val rangeLabel = if (st.captureRangeEnabled && st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus) "±$tolCm cm" else "Off"
                val capturingNow = scanOpening || scanOn || (processor.recordingActive && !rangePausedByApp)
                val photoSession = if (open) activeFusionPhotos else preScanPhotoSession
                val hdCount = photoSession?.savedCount ?: 0
                val hdTag = if (hdCount > 0) " · $hdCount HD photos" else ""
                val line1 = when {
                    open && scanOpening -> "Starting Fusion scan…"
                    open && rangePausedByApp ->
                        "Paused (out of range · move to $loCm–$hiCm cm to resume) · $recFrames sweeps$hdTag ($skipped skipped)"
                    open && capturingNow ->
                        "Fusion capturing · $recFrames sweeps$hdTag · $laserPts pts/frame"
                    open -> "Paused · $recFrames sweeps$hdTag recorded"
                    autoBoxStage == AutoBoxStage.PICK_LONG ->
                        "3D Box 1/2 (Long) — tap directly on the object in the viewfinder to mask it with FastSAM-S"
                    autoBoxStage == AutoBoxStage.PREVIEW_LONG ->
                        "3D Box 1/2 (Long) masked — verify the green silhouette, then tap ✓ Next: 2/2 Wide (or tap the object to re-pick)"
                    autoBoxStage == AutoBoxStage.PICK_WIDE || autoBoxView1 != null ->
                        "3D Box 2/2 (Wide) — turn ~90° to the widest side and tap directly on the object to mask & lock the 3D box"
                    preScanVioActive && vio?.initialized == true -> {
                        val v = vio!!
                        "Pre-scan (laser OFF) · $hdCount HD photos · ${v.loopAnchorCount} KFs — orbit object, then tap Start Fusion."
                    }
                    preScanVioActive ->
                        "Pre-scan VIO warming up (laser OFF) — move gently around object to start mapping & photo capture"
                    else -> getString(R.string.body_laser_only)
                }
                val stereoSuffix = stereoRig?.let { rig ->
                    val sl = processor.lastStereoLaser
                    val ap = processor.autoLaserPlane.lockedPlane
                    val slStr = when {
                        preScanVioActive -> ""
                        processor.usingCalibratedPlane -> {
                            val bp = readBoardPlaneSummaryCached()
                            if (bp != null) " · Plane: Board %.0fmm".format(Locale.US, bp.first) else " · Plane: Board Calib"
                        }
                        ap != null && processor.recordingActive ->
                            " · Plane %.1fmm (LOCKED %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                        ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_SURFACE ->
                            " · Plane %.1fmm (VIO-surf %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                        ap != null && ap.source == AutoLaserPlane.SOURCE_VIO_ORBIT ->
                            " · Plane %.1fmm (VIO-fit %s)".format(Locale.US, ap.baselineMm, ap.qualityGrade().label)
                        ap != null ->
                            " · Plane %.1fmm (±%.1fmm %s)".format(Locale.US, ap.baselineMm, ap.residualMadMm, ap.qualityGrade().label)
                        sl != null && sl.planeDeltaMedianMm.isFinite() ->
                            " · Stereo ${sl.pointCount} pts (Δ%+.1f mm)".format(Locale.US, sl.planeDeltaMedianMm)
                        sl != null && sl.pointCount > 0 ->
                            " · Stereo ${sl.pointCount} pts (fitting plane…)"
                        else -> ""
                    }
                    val clipStr = if (st.laserMaxDepthCm < 110) " · Clip ≤${st.laserMaxDepthCm}cm" else ""
                    val depthStr = if (stereoDepth.enabled) {
                        val fg = stereoDepth.freshSnapshot(maxAgeMs = 1000L)?.foreground
                        val vol = stereoDepth.lockedVolume
                        buildString {
                            if (fg != null) append(" · Obj %.0fcm".format(Locale.US, fg.zMeanM * 100f))
                            if (vol != null) append(" · Box ${vol.sizeSummary}")
                        }
                    } else ""
                    val vioTag = when {
                        vio?.stereoSuperVinsRig != null && vio?.stereoVioCamera != null && processor.wideVioPausedByBoxLaser ->
                            "UW-VIO (in box)"
                        vio?.stereoSuperVinsRig != null && vio?.stereoVioCamera != null -> "Stereo-UW-VIO"
                        vio?.stereoSuperVinsRig != null -> "Stereo-VIO"
                        vio?.stereoVioCamera != null -> "UW-VIO"
                        else -> "Wide-VIO"
                    }
                    " · Stereo %.1fmm (%s)%s%s%s".format(Locale.US, rig.baselineMm, vioTag, slStr, clipStr, depthStr)
                } ?: ""
                val sw = processor.focusSweep.latest
                val liveLaserD = processor.lastLaserFocusDiopters
                val boxFocusD = processor.lastBoxFocusDiopters
                val kdLiveTag = if (processor.focusIntrinsicsModel.hasEmpiricalCurve) " · K(D)" else ""
                val meshSlice = processor.targetTracker.latestMeshSlice
                val hasRoughMesh = processor.targetTracker.roughMesh != null
                val afHealth = liveLaserAfHealth(st)
                val focusNote = when {
                    processor.boxAutofocusEnabled && hasRoughMesh && meshSlice != null && meshSlice.valid && boxFocusD.isFinite() && boxFocusD > 0.2f -> {
                        val tag = when {
                            meshSlice.liveLaserTrimmed -> "Mesh×Laser AF"
                            meshSlice.onLaserPlane -> "Mesh×Plane AF"
                            else -> "Mesh Front AF"
                        }
                        "$tag ${(100f / boxFocusD).roundToInt()} cm$kdLiveTag"
                    }
                    processor.boxAutofocusEnabled && processor.targetTracker.isLocked && boxFocusD.isFinite() && boxFocusD > 0.2f ->
                        "Box AF ${(100f / boxFocusD).roundToInt()} cm$kdLiveTag"
                    processor.boxAutofocusEnabled && processor.targetTracker.isLocked ->
                        "${if (hasRoughMesh) "Mesh" else "Box"} AF (region)$kdLiveTag"
                    processor.boxAutofocusEnabled ->
                        "Mesh/Box AF (aim & tap Rough Mesh 1/${RoughMeshBuilder.TARGET_VIEWS})$kdLiveTag"
                    sw.enabled && sw.sweeping -> "Laser Sweep ${sw.nearCm}↔${sw.farCm} cm (@ ${sw.activeCm} cm · ±%.2fD · ${sw.detectedDepthBins} depths)".format(Locale.US, sw.activeDofHalfBandD)
                    sw.enabled && sw.detectedDepthBins > 0 -> "Laser AF ${sw.activeCm} cm (1 depth · no sweep)"
                    sw.enabled -> "Laser Sweep (waiting for laser)"
                    processor.liveLaserAfEnabled && afHealth != null ->
                        "⚠ ${afHealth.cueText}"
                    processor.liveLaserAfEnabled && liveLaserD.isFinite() && liveLaserD > 0.2f ->
                        "Live Laser AF ${(100f / liveLaserD).roundToInt()} cm"
                    processor.liveLaserAfEnabled -> "Live Laser AF (aim laser)"
                    st.manualFocus -> "Focus $targetCm cm ($loCm–$hiCm cm)"
                    else -> "Autofocus"
                }
                val npuBadge = if (!preScanVioActive && processor.lastLaserCnnActive) {
                    " · NPU %.1fms".format(Locale.US, processor.lastLaserCnnMs)
                } else ""
                val line2 = "$vioText · $focusNote$stereoSuffix$npuBadge"
                if (proHud) {
                    body = "$line1\n$line2"
                    val poseBtnLabel = "Pose: " + tagTracker.mode.label
                    acts = if (!open) {
                        listOf(
                            Act(getString(R.string.act_start_fusion)) { toggleScan(laserOnly = true) },
                            Act("Band $rangeLabel") { showRangeDialog() },
                            Act(if (liveMesh.active) "Close Mesh" else "Live Mesh") {
                                if (liveMesh.active) stopLiveMesh() else startLiveMesh()
                            },
                            Act(poseBtnLabel) { showTagModeDialog() },
                        )
                    } else {
                        listOf(
                            Act(
                                getString(if (scanOpening || (!userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive))) R.string.act_pause else R.string.act_resume),
                                enabled = !scanOpening,
                            ) {
                                toggleScan(laserOnly = true)
                            },
                            Act(getString(R.string.act_finish), enabled = open) { finishLaserOnlyScan() },
                            Act(
                                when {
                                    fusionPreviewExpanded -> "Camera"
                                    arScanOverlayEnabled -> "AR: ON"
                                    else -> "AR: OFF"
                                },
                            ) {
                                if (fusionPreviewExpanded) toggleFusionPreviewExpanded() else toggleArScanOverlay()
                            },
                            Act(getString(R.string.act_discard), enabled = open) { discardScan() },
                        )
                    }
                } else {
                    val (cue, cueColor) = when {
                        open && scanOpening -> "Starting scan…" to 0xFFCBD5E1.toInt()
                        open && rangePausedByApp -> "Out of range · move to $loCm–$hiCm cm" to 0xFFFDA4AF.toInt()
                        open && capturingNow && afHealth != null && afHealth.isError ->
                            "⚠ ${afHealth.cueText}" to afHealth.color
                        open && capturingNow -> "Capturing · $recFrames sweeps$hdTag · $laserPts pts" to 0xFFCBD5E1.toInt()
                        open -> "Paused · $recFrames sweeps$hdTag" to 0xFFCBD5E1.toInt()
                        autoBoxStage == AutoBoxStage.PICK_LONG -> "Box 1/2 · Tap object to mask" to 0xFFCBD5E1.toInt()
                        autoBoxStage == AutoBoxStage.PREVIEW_LONG -> "Box 1/2 masked · Tap ✓ Next" to 0xFFCBD5E1.toInt()
                        autoBoxStage == AutoBoxStage.PICK_WIDE || autoBoxView1 != null -> "Box 2/2 · Turn ~90° & tap object" to 0xFFCBD5E1.toInt()
                        preScanVioActive ->
                            "Pre-scan$hdTag (laser OFF) · Tap Start Scan when ready" to 0xFFCBD5E1.toInt()
                        afHealth != null ->
                            (if (afHealth.isError) "⚠ ${afHealth.cueText}" else afHealth.cueText) to afHealth.color
                        else ->
                            "Ready · Sweep slowly across object" to 0xFFCBD5E1.toInt()
                    }
                    body = cue
                    b.cleanSmartCue.setIfChanged(cue)
                    b.cleanSmartCue.setTextColor(cueColor)
                    val toolsCnt = activeCleanToolsCount()
                    b.cleanToolsBadge.visibility = if (toolsCnt > 0) View.VISIBLE else View.GONE
                    if (toolsCnt > 0) b.cleanToolsBadge.setIfChanged(toolsCnt.toString())
                    b.cleanIdleActionRow.visibility = if (!open) View.VISIBLE else View.GONE
                    b.cleanRecActionRow.visibility = if (open) View.VISIBLE else View.GONE
                    b.cleanSnapBtn.visibility = View.GONE
                    if (!open) {
                        b.cleanShutterLabel.setIfChanged("Start Scan")
                        b.cleanShutterBtn.isEnabled = true
                        b.cleanShutterBtn.alpha = 1f
                    } else {
                        val isRunningNow = scanOpening || (!userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive))
                        b.cleanPauseBtn.setIfChanged(if (isRunningNow) "⏸ Pause" else "▶ Resume")
                        b.cleanPauseBtn.isEnabled = !scanOpening
                        b.cleanPauseBtn.alpha = if (scanOpening) 0.5f else 1f
                        b.cleanFinishBtn.setIfChanged("■ Finish Scan")
                        b.cleanFinishBtn.isEnabled = true
                        b.cleanFinishBtn.alpha = 1f
                        b.cleanDiscardBtn.isEnabled = true
                    }
                    acts = emptyList()
                }
            }
            Step.SPLAT -> {
                title = R.string.title_splat
                val splat = splatSession
                val open = splat != null
                val running = splat != null && !splat.paused
                val count = splat?.savedCount ?: 0
                val maxPhotos = splat?.maxPhotos ?: splatMaxPhotosPref()
                val luckyMode = useLuckyFrameForSplat(info)
                val targetSize = splat?.takeIf { it.lastWidth > 0 }?.let { "${it.lastWidth}×${it.lastHeight}" }
                    ?: if (luckyMode) {
                        val sz = analysisSize ?: info?.analysisSizes?.firstOrNull()
                        if (sz != null) "${sz.width}×${sz.height}" else "1920×1440"
                    } else {
                        info?.let { selectedSplatStillSizes(it).firstOrNull() }?.let { "${it.width}×${it.height}" }
                            ?: "high-res"
                    }
                val modeTag = if (luckyMode) "Lucky 60Hz" else "HD Still"
                val vioText = when {
                    tagTracker.enabled -> tagStatusSummary()
                    vioStarting -> "VIO starting…"
                    vio == null -> "VIO off"
                    vio?.tracking != true -> "VIO off (timer)"
                    vio?.initialized == true -> vioLoopLabel(vio!!, "SuperVINS motion")
                    else -> "SuperVINS init"
                }
                val stereoSplatNote = buildString {
                    if (stereoRig != null && stereoDualStillsActive && !luckyMode) {
                        append(" · Stereo Rig %.1fmm (Wide+UW)".format(Locale.US, stereoRig!!.baselineMm))
                    }
                    if (stereoRig != null && stereoDepth.enabled) {
                        val seedCnt = stereoDepth.seedCloudSize()
                        if (seedCnt > 0) {
                            append(" · Seed ${seedCnt / 1000}k")
                        }
                    }
                }
                val pairStr = if (splat != null && splat.secondarySavedCount > 0) {
                    "${splat.primarySavedCount} pairs (${splat.savedCount} HD)"
                } else {
                    "$count / $maxPhotos photos"
                }
                val blurNote = if ((splat?.rejectedBlurryCount ?: 0) > 0) " · -${splat!!.rejectedBlurryCount} blurry" else ""
                val domeNote = if (splat != null && splat.dome.coveredCount() > 0) {
                    " · Dome ${splat.dome.coveredCount()}/${SplatDomeTracker.TOTAL_CELLS}"
                } else ""
                val line1 = when {
                    running -> "Capturing $modeTag · $pairStr ($targetSize)$domeNote$blurNote"
                    open -> "Paused · $pairStr ($targetSize)$domeNote"
                    preScanVioActive && vio?.initialized == true -> {
                        val v = vio!!
                        "Pre-scan VIO active · ${v.loopAnchorCount} KFs — orbit object, then tap Start Splat"
                    }
                    preScanVioActive -> "Pre-scan VIO warming up — move gently around object to build 3D memory"
                    else -> getString(R.string.body_splat)
                }
                val photoNote = when {
                    camera.splatPhotometryLabel.isNotEmpty() -> camera.splatPhotometryLabel
                    splatLockPhotometryPref() -> {
                        val shUs = splatMaxShutterUsPref()
                        val shStr = if (shUs > 0L) "≤1/${(1_000_000L / shUs)}s" else "Auto"
                        val afStr = if (splatLockFocusPref()) "+AF" else ""
                        "AE+AWB$afStr lock ($shStr)"
                    }
                    else -> "Free AE/AWB"
                }
                val splatFocusLabel = if (splatLockFocusPref()) {
                    if (camera.splatFocusLockDiopters.isFinite()) "AF locked ${focusText(camera.splatFocusLockDiopters)}" else "AF lock on start"
                } else if (shouldForceSplatAutofocus(inSplat = true) || !st.manualFocus) {
                    "AF settled"
                } else {
                    "Focus ${focusText(st.focusDiopters)}"
                }
                val line2 = "$vioText · $modeTag $targetSize · $photoNote · $splatFocusLabel$stereoSplatNote"
                if (proHud) {
                    body = "$line1\n$line2"
                    val trackLabel = when {
                        vioStarting -> "Starting VIO…"
                        vio?.tracking == true -> "Stop VIO"
                        else -> "Track VIO"
                    }
                    val poseBtnLabel = "Pose: " + tagTracker.mode.label
                    val setupBtnLabel = if (luckyMode) "Setup · 60Hz" else "Setup · $targetSize"
                    acts = listOf(
                        Act(getString(if (running) R.string.act_pause else if (open) R.string.act_resume else R.string.act_start_splat)) {
                            toggleSplatCapture()
                        },
                        if (!open) Act(setupBtnLabel, enabled = info != null) {
                            showSplatCaptureSetupDialog()
                        }
                        else Act(getString(R.string.act_finish), enabled = count >= 3) { finishSplatScan() },
                        if (!open) Act(trackLabel, enabled = !vioStarting) { toggleVioTracking() }
                        else Act("Snap", enabled = count < maxPhotos) { snapSplatPhoto() },
                        if (!open) Act(poseBtnLabel) { showTagModeDialog() }
                        else if (running && splatLockPhotometryPref()) Act("Re-meter") { remeterActiveSplatPhotometry() }
                        else Act(getString(R.string.act_discard)) { discardSplatScan() },
                    )
                } else {
                    val cue = when {
                        running -> "Capturing · $pairStr$domeNote"
                        open -> "Paused · $pairStr$domeNote"
                        preScanVioActive -> "Pre-scan VIO active · Orbit, then Start Splat"
                        else -> "Orbit 360° around object ($targetSize)"
                    }
                    body = cue
                    b.cleanSmartCue.setIfChanged(cue)
                    b.cleanSmartCue.setTextColor(0xFFCBD5E1.toInt())
                    b.cleanSplatInfoText.setIfChanged("$modeTag · $maxPhotos HD Photos")
                    val toolsCnt = activeCleanToolsCount()
                    b.cleanToolsBadge.visibility = if (toolsCnt > 0) View.VISIBLE else View.GONE
                    if (toolsCnt > 0) b.cleanToolsBadge.setIfChanged(toolsCnt.toString())
                    b.cleanIdleActionRow.visibility = if (!open) View.VISIBLE else View.GONE
                    b.cleanRecActionRow.visibility = if (open) View.VISIBLE else View.GONE
                    b.cleanSnapBtn.visibility = if (open) View.VISIBLE else View.GONE
                    if (!open) {
                        b.cleanShutterLabel.setIfChanged("Start Splat")
                        b.cleanShutterBtn.isEnabled = true
                        b.cleanShutterBtn.alpha = 1f
                    } else {
                        b.cleanPauseBtn.setIfChanged(if (running) "⏸ Pause" else "▶ Resume")
                        b.cleanPauseBtn.isEnabled = true
                        b.cleanPauseBtn.alpha = 1f
                        b.cleanFinishBtn.setIfChanged("■ Finish ($count)")
                        b.cleanFinishBtn.isEnabled = count >= 3
                        b.cleanFinishBtn.alpha = if (count >= 3) 1f else 0.45f
                        b.cleanSnapBtn.isEnabled = count < maxPhotos
                        b.cleanSnapBtn.alpha = if (count < maxPhotos) 1f else 0.45f
                        b.cleanDiscardBtn.isEnabled = true
                    }
                    acts = emptyList()
                }
            }
            Step.DONE -> {
                title = when {
                    doneProcessingActive -> R.string.title_done_processing
                    doneProcessingFailed -> R.string.title_done_failed
                    else -> R.string.title_done_finished
                }
                body = copyNote
                val openCloudLabel = getString(R.string.act_open_cloud)
                when (lastCaptureKind) {
                    Step.SPLAT -> {
                        val dir = splatFinishedDir
                        acts = listOf(
                            dir?.let { Act("Train Splat") { postProcessSession(it, splatOnly = true) } },
                            dir?.let { Act("Export to PC") { exportSplatSessionToPc(it) } },
                            Act(getString(R.string.act_new_scan)) { newScan() },
                            null,
                        )
                    }
                    Step.FUSION, Step.LASER_ONLY -> {
                        val res = laserOnlyExportResult
                        val fusionDir = fusionReadyDir?.takeIf {
                            it == exporting && File(it, SplatCaptureSession.MANIFEST_NAME).isFile
                        }
                        acts = if (fusionDir != null) {
                            listOf(
                                res?.splatName?.let { name -> Act(openCloudLabel) { openCloudView(name) } },
                                Act("Fuse & Mesh") { postProcessSession(fusionDir, splatOnly = false) },
                                res?.plyFile?.let { ply -> Act(getString(R.string.act_share_ply)) { shareScan(ply) } },
                                Act(getString(R.string.act_new_scan)) { newScan() },
                            )
                        } else {
                            listOf(
                                res?.splatName?.let { name -> Act(openCloudLabel) { openCloudView(name) } },
                                res?.plyFile?.let { ply -> Act(getString(R.string.act_share_ply)) { shareScan(ply) } },
                                Act(getString(R.string.act_new_scan)) { newScan() },
                                res?.stlFile?.let { stl -> Act("Save & Share STL") { saveAndShareStl(stl.absolutePath) } },
                            )
                        }
                    }
                    else -> {
                        val uri = copied?.scanUri
                        val sessionDir = fusionReadyDir?.takeIf {
                            it == exporting && (File(it, "frames.csv").isFile || File(it, "session.json").isFile)
                        }
                        acts = listOf(
                            sessionDir?.let { Act("Fuse & Mesh") { postProcessSession(it, splatOnly = false) } },
                            Act(getString(R.string.act_new_scan)) { newScan() },
                            uri?.let { Act(getString(R.string.act_share_ply)) { sharePly(it) } },
                            null,
                        )
                    }
                }
                renderDoneStatusCard(title, body)
            }
        }
        b.stepTitle.setIfChanged(getString(title))
        b.status.setIfChanged(body)
        listOf<Button>(b.action1, b.action2, b.action3, b.action4).forEachIndexed { i, btn ->
            val a = acts.getOrNull(i)
            // the buttons a step has share the row
            btn.visibility = if (a == null) View.GONE else View.VISIBLE
            btn.setIfChanged(a?.label ?: "")
            btn.isEnabled = a?.enabled == true
        }
        if (!proHud && !expert) {
            if (isCalibStep) {
                b.cleanIdleActionRow.visibility = View.GONE
                b.cleanRecActionRow.visibility = View.GONE
                b.cleanCalibActionRow.visibility = View.VISIBLE
                val dp = resources.displayMetrics.density
                // Segmented Board-Free | Board-Guided pill styling
                val isBoardFree = st.calibWorkflow != AppSettings.CalibWorkflow.BOARD_GUIDED
                val wfKey = if (isBoardFree) "free" else "board"
                if (lastCalibWorkflowUiKey != wfKey) {
                    lastCalibWorkflowUiKey = wfKey
                    val activePill = android.graphics.drawable.GradientDrawable().apply {
                        shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                        cornerRadius = 999f * dp
                        setColor(0xFFF8FAFC.toInt())
                    }
                    b.cleanCalibBoardFree.background = if (isBoardFree) activePill else null
                    b.cleanCalibBoardFree.setTextColor(if (isBoardFree) 0xFF0B0D12.toInt() else 0xFF94A3B8.toInt())
                    b.cleanCalibBoardFree.setTypeface(null, if (isBoardFree) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
                    b.cleanCalibBoardGuided.background = if (!isBoardFree) activePill else null
                    b.cleanCalibBoardGuided.setTextColor(if (!isBoardFree) 0xFF0B0D12.toInt() else 0xFF94A3B8.toInt())
                    b.cleanCalibBoardGuided.setTypeface(null, if (!isBoardFree) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)
                }
                // Populate Rig Health floating card (with real GOOD / FAIR / POOR grades)
                val boardPl = readBoardPlaneSummaryCached()
                val autoPl = processor.autoLaserPlane.lockedPlane
                val diodeMm = readDiodeOffsetCached()
                val (wideGradeA, stereoGradeA, curveGradeA) = readCalibGradesCached()
                val jumpWarn = processor.pendingBaselineJumpWarning
                val rigNow = stereoRig
                val autoGrade = autoPl?.qualityGrade()
                val autoIsStereoOnly = autoPl?.source == AutoLaserPlane.SOURCE_STEREO
                val autoPlaneReady = autoPl != null && !autoIsStereoOnly &&
                    autoGrade == AutoLaserPlane.QualityGrade.GOOD
                val planeOk = (autoPlaneReady || (boardPl != null && !st.stereoLaserDirect)) && jumpWarn == null
                val planePoor = autoGrade?.name == "BAD" || jumpWarn != null
                val stereoLegacyMismatch = rigNow?.hasLegacyBaselineMismatch == true
                val anyPoor = planePoor ||
                    stereoLegacyMismatch ||
                    stereoGradeA?.grade == CalibrationQuality.Grade.POOR ||
                    wideGradeA?.grade == CalibrationQuality.Grade.POOR ||
                    curveGradeA?.grade == CalibrationQuality.Grade.POOR
                b.cleanCalibHealthBadge.setIfChanged(
                    when {
                        jumpWarn != null -> "Check Plane"
                        anyPoor -> "Check Calib"
                        planeOk -> "Ready to Scan"
                        autoPl != null -> "Finish Plane"
                        else -> "Needs Plane"
                    },
                )
                b.cleanCalibHealthBadge.setTextColor(
                    when {
                        anyPoor -> 0xFFFDA4AF.toInt()
                        planeOk -> 0xFF6EE7B7.toInt()
                        else -> 0xFFFDE68A.toInt()
                    },
                )
                b.cleanCalibHealthBadge.background = android.graphics.drawable.GradientDrawable().apply {
                    shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                    cornerRadius = 999f * dp
                    setColor(
                        when {
                            anyPoor -> 0x33F43F5E
                            planeOk -> 0x2610B981
                            else -> 0x28F59E0B
                        },
                    )
                }
                b.cleanCalibPlaneTitle.setIfChanged(
                    when {
                        jumpWarn != null -> "⚠ Plane · Jump"
                        autoIsStereoOnly -> "◐ Plane · Stereo"
                        autoGrade != null -> "${if (autoGrade.name == "GOOD") "✓" else if (autoGrade.name == "FAIR") "◐" else "⚠"} Plane · ${autoGrade.label}"
                        boardPl != null -> "✓ Plane"
                        else -> "○ Plane"
                    },
                )
                b.cleanCalibPlaneTitle.setTextColor(
                    when {
                        jumpWarn != null || autoGrade?.name == "BAD" -> 0xFFFB7185.toInt()
                        autoIsStereoOnly || autoGrade?.name == "FAIR" -> 0xFFFBBF24.toInt()
                        planeOk -> 0xFF34D399.toInt()
                        else -> 0xFFFBBF24.toInt()
                    },
                )
                b.cleanCalibPlaneVal.setIfChanged(
                    when {
                        jumpWarn != null && autoPl != null -> "%.1f mm (%s)".format(Locale.US, autoPl.baselineMm, jumpWarn.shortTag())
                        autoIsStereoOnly && autoPl != null -> "%.1f mm · Refit".format(Locale.US, autoPl.baselineMm)
                        autoPl != null && processor.hasUnsavedAutoPlane -> "%.1f mm · Unsaved".format(Locale.US, autoPl.baselineMm)
                        autoPl != null && autoGrade == AutoLaserPlane.QualityGrade.FAIR -> "%.1f mm · Saved".format(Locale.US, autoPl.baselineMm)
                        autoPl != null -> "%.1f mm · Saved".format(Locale.US, autoPl.baselineMm)
                        boardPl != null -> "%.1f mm · Board".format(Locale.US, boardPl.first)
                        else -> "Tap Refit"
                    },
                )
                b.cleanCalibStereoTitle.setIfChanged(
                    when {
                        stereoLegacyMismatch -> "⚠ Stereo · Recalib"
                        stereoGradeA != null -> {
                            val icon = when (stereoGradeA.grade) {
                                CalibrationQuality.Grade.GOOD -> "✓"
                                CalibrationQuality.Grade.FAIR -> "◐"
                                CalibrationQuality.Grade.POOR -> "⚠"
                            }
                            "$icon Stereo · ${stereoGradeA.grade.label}"
                        }
                        rigNow != null -> "✓ Stereo"
                        else -> "○ Stereo"
                    },
                )
                b.cleanCalibStereoTitle.setTextColor(
                    when {
                        stereoLegacyMismatch || stereoGradeA?.grade == CalibrationQuality.Grade.POOR -> 0xFFFB7185.toInt()
                        stereoGradeA?.grade == CalibrationQuality.Grade.FAIR -> 0xFFFBBF24.toInt()
                        rigNow != null || stereoGradeA != null -> 0xFF34D399.toInt()
                        else -> 0xFF94A3B8.toInt()
                    },
                )
                b.cleanCalibStereoVal.setIfChanged(
                    when {
                        rigNow != null && stereoLegacyMismatch ->
                            "%.2f mm (old %.1f)".format(Locale.US, rigNow.protectedBaselineMm, rigNow.legacyFileBaselineMm)
                        rigNow != null ->
                            "%.2f mm".format(Locale.US, rigNow.baselineMm)
                        else -> "Mono"
                    },
                )
                b.cleanCalibDiodeTitle.setIfChanged(if (diodeMm.isFinite()) "✓ Diode" else "◐ Diode")
                b.cleanCalibDiodeTitle.setTextColor(if (diodeMm.isFinite()) 0xFF34D399.toInt() else 0xFFFBBF24.toInt())
                b.cleanCalibDiodeVal.setIfChanged(
                    if (diodeMm.isFinite()) "%+.0f mm".format(Locale.US, diodeMm) else "Learning",
                )
                val fmRng = processor.focusIntrinsicsModel.calibratedRangeDiopters
                val kTag = when {
                    curveGradeA != null -> "K(D) ${curveGradeA.grade.label}"
                    wideGradeA != null -> "K ${wideGradeA.grade.label}"
                    else -> null
                }
                val calibAfHealth = liveLaserAfHealth(st)
                val focusShort = when {
                    calibAfHealth != null ->
                        (if (calibAfHealth.isError) "⚠ " else "") + calibAfHealth.cueText
                    fmRng != null && kTag != null ->
                        "Focus: %s · %s (%.0f–%.0f cm)".format(Locale.US, st.focusMode.label, kTag, 100.0 / fmRng.second, 100.0 / fmRng.first)
                    fmRng != null ->
                        "Focus: %s · K(D) %.0f–%.0f cm".format(Locale.US, st.focusMode.label, 100.0 / fmRng.second, 100.0 / fmRng.first)
                    kTag != null ->
                        "Focus: %s · %s".format(Locale.US, st.focusMode.label, kTag)
                    else ->
                        "Focus: ${st.focusMode.label}"
                }
                b.cleanCalibFocusText.setIfChanged(focusShort)
                b.cleanCalibFocusText.setTextColor(calibAfHealth?.color ?: 0xFF94A3B8.toInt())
                // Active calibration 1-line progress cue
                if (fullRigCalibActive || focusCurveActive || calibActive || planeActive) {
                    val cueLine = body.lineSequence().firstOrNull { it.isNotBlank() } ?: "Calibrating…"
                    b.cleanSmartCue.setIfChanged(cueLine)
                    b.cleanSmartCue.setTextColor(0xFFCBD5E1.toInt())
                } else if (planeRefitMarksRequested) {
                    val vioOrbSt = processor.vioOrbitCalibrator.lastStatus
                    val vioCur = vio
                    val solvedVio = autoPl != null && autoPl.source != AutoLaserPlane.SOURCE_STEREO
                    val (cueLine, cueColor) = when {
                        vioOrbSt.baSolving ->
                            "⏳ Solving 6-DoF BA (%d fr · %.0f°)".format(
                                Locale.US, vioOrbSt.framesAccepted, vioOrbSt.azimuthSpanDeg,
                            ) to 0xFFFDE68A.toInt()
                        solvedVio && autoPl != null ->
                            "✓ %.1f mm (±%.2f mm · %s) — tap Save Plane".format(
                                Locale.US, autoPl.baselineMm, autoPl.residualMadMm, autoPl.qualityGrade().label,
                            ) to 0xFF6EE7B7.toInt()
                        vioCur == null || !vioCur.initialized ->
                            "Move gently to init VIO, then orbit object ≥60°" to 0xFFCBD5E1.toInt()
                        else ->
                            "Orbit: %d/%d angles · %.0f°/%.0f° · %d fr".format(
                                Locale.US, vioOrbSt.sectorsPopulated, vioOrbSt.requiredSectors,
                                vioOrbSt.azimuthSpanDeg, vioOrbSt.requiredSpanDeg, vioOrbSt.framesAccepted,
                            ) to 0xFFCBD5E1.toInt()
                    }
                    b.cleanSmartCue.setIfChanged(cueLine)
                    b.cleanSmartCue.setTextColor(cueColor)
                }
                // Bind Clean Calibrate action pills directly to `acts`
                val calibBtns = listOf(b.cleanCalibAct1, b.cleanCalibAct2, b.cleanCalibAct3, b.cleanCalibAct4)
                calibBtns.forEachIndexed { i, tv ->
                    val a = acts.getOrNull(i)
                    tv.visibility = if (a == null) View.GONE else View.VISIBLE
                    if (a != null) {
                        tv.setIfChanged(a.label)
                        tv.isEnabled = a.enabled
                        tv.alpha = if (a.enabled) 1f else 0.42f
                    }
                }
            } else {
                b.cleanCalibActionRow.visibility = View.GONE
            }
        }
        updateScanBoxBar()
        syncVioPointsAndPreScanUi()
        applyCleanChromeVisibility()
    }

    private fun renderDoneStatusCard(titleResId: Int, body: String) {
        if (!::b.isInitialized) return
        b.doneStatusTitle.setIfChanged(getString(titleResId))
        b.doneStatusSummary.setIfChanged(body)
        if (doneProcessingActive) {
            b.doneProgressSpinner.visibility = View.VISIBLE
            b.doneStatusBadge.visibility = View.GONE
            b.doneStatusTitle.setTextColor(0xFFF8FAFC.toInt())
            b.donePrimaryBtn.visibility = View.GONE
            b.doneSecondaryRow.visibility = View.GONE
            donePrimaryAction = null
            doneSecActions.fill(null)
            return
        }

        b.doneProgressSpinner.visibility = View.GONE
        b.doneStatusBadge.visibility = View.VISIBLE
        if (doneProcessingFailed) {
            b.doneStatusBadge.setIfChanged("!")
            b.doneStatusBadge.setBackgroundResource(R.drawable.bg_shutter_discard)
            b.doneStatusBadge.setTextColor(0xFFFDA4AF.toInt())
            b.doneStatusTitle.setTextColor(0xFFFDA4AF.toInt())
        } else {
            b.doneStatusBadge.setIfChanged("✓")
            b.doneStatusBadge.setBackgroundResource(R.drawable.bg_shutter_finish)
            b.doneStatusBadge.setTextColor(0xFF052E16.toInt())
            b.doneStatusTitle.setTextColor(0xFFF8FAFC.toInt())
            val doneDir = exporting
            if (doneDir != null && doneHapticFiredForDir != doneDir) {
                doneHapticFiredForDir = doneDir
                val hapticFlag = if (android.os.Build.VERSION.SDK_INT >= android.os.Build.VERSION_CODES.R) {
                    android.view.HapticFeedbackConstants.CONFIRM
                } else {
                    android.view.HapticFeedbackConstants.LONG_PRESS
                }
                b.doneStatusCard.performHapticFeedback(hapticFlag)
            }
        }

        var primaryLabel: String? = null
        var primaryIsCloud = true
        var primaryAct: (() -> Unit)? = null
        val secList = ArrayList<Pair<String, () -> Unit>>(3)

        when (lastCaptureKind) {
            Step.SPLAT -> {
                val dir = splatFinishedDir
                if (!doneProcessingFailed && dir != null) {
                    primaryLabel = "Train Splat"
                    primaryIsCloud = false
                    primaryAct = { postProcessSession(dir, splatOnly = true) }
                    secList += "Export to PC" to { exportSplatSessionToPc(dir) }
                }
                secList += getString(R.string.act_new_scan) to { newScan() }
            }
            Step.FUSION, Step.LASER_ONLY -> {
                val res = laserOnlyExportResult
                val fusionDir = fusionReadyDir?.takeIf {
                    it == exporting && File(it, SplatCaptureSession.MANIFEST_NAME).isFile
                }
                val splatName = res?.splatName
                if (splatName != null) {
                    primaryLabel = getString(R.string.act_open_cloud)
                    primaryIsCloud = true
                    primaryAct = { openCloudView(splatName) }
                }
                if (fusionDir != null) {
                    secList += "Fuse & Mesh" to { postProcessSession(fusionDir, splatOnly = false) }
                }
                res?.plyFile?.let { ply ->
                    secList += getString(R.string.act_share_ply) to { shareScan(ply) }
                }
                if (fusionDir == null) {
                    res?.stlFile?.let { stl ->
                        secList += "Save STL" to { saveAndShareStl(stl.absolutePath) }
                    }
                }
                secList += getString(R.string.act_new_scan) to { newScan() }
            }
            else -> {
                val uri = copied?.scanUri
                val sessionDir = fusionReadyDir?.takeIf {
                    it == exporting && (File(it, "frames.csv").isFile || File(it, "session.json").isFile)
                }
                if (sessionDir != null) {
                    secList += "Fuse & Mesh" to { postProcessSession(sessionDir, splatOnly = false) }
                }
                if (uri != null) {
                    secList += getString(R.string.act_share_ply) to { sharePly(uri) }
                }
                secList += getString(R.string.act_new_scan) to { newScan() }
            }
        }

        donePrimaryAction = primaryAct
        if (primaryLabel != null && primaryAct != null) {
            b.donePrimaryBtn.visibility = View.VISIBLE
            b.donePrimaryBtn.setIfChanged(primaryLabel)
            b.donePrimaryBtn.setBackgroundResource(
                if (primaryIsCloud) R.drawable.bg_shutter_finish else R.drawable.bg_shutter_primary,
            )
            b.donePrimaryBtn.setTextColor(
                if (primaryIsCloud) 0xFF052E16.toInt() else 0xFFFFFFFF.toInt(),
            )
        } else {
            b.donePrimaryBtn.visibility = View.GONE
        }

        val secBtns = listOf(b.doneSecBtn1, b.doneSecBtn2, b.doneSecBtn3)
        doneSecActions.fill(null)
        if (secList.isEmpty()) {
            b.doneSecondaryRow.visibility = View.GONE
        } else {
            b.doneSecondaryRow.visibility = View.VISIBLE
            secBtns.forEachIndexed { idx, tv ->
                val item = secList.getOrNull(idx)
                if (item != null) {
                    tv.visibility = View.VISIBLE
                    tv.setIfChanged(item.first)
                    doneSecActions[idx] = item.second
                } else {
                    tv.visibility = View.GONE
                }
            }
        }
    }

    private fun TextView.setIfChanged(s: String) {
        if (text.toString() != s) text = s
    }

    private fun focusText(d: Float) = if (d > 0.01f) "%.1f D (%.0f cm)".format(d, 100f / d) else "infinity"

    private fun pointsText(n: Float) = when {
        n.isNaN() -> "0"
        n >= 1e6f -> "%.1f M".format(n / 1e6f)
        n >= 1e3f -> "%.0f k".format(n / 1e3f)
        else -> n.toInt().toString()
    }

    private fun prefs() = PreferenceManager.getDefaultSharedPreferences(this)

    private fun confirmBoard() {
        val st = settings ?: return
        prefs().edit().putString("board_confirmed", st.board.key).apply()
        settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
        wizard.completed(currentReadiness())
    }

    private fun chooseBoard() {
        val presets = AppSettings.BOARD_PRESETS
        val labels = presets.map { it.label } + getString(R.string.board_other)
        AlertDialog.Builder(this)
            .setTitle(R.string.board_pick)
            .setItems(labels.toTypedArray()) { _, i ->
                if (i < presets.size) {
                    AppSettings.saveBoard(this, presets[i].board)
                    applySettingsLive()
                    renderWizard()
                } else {
                    startActivity(Intent(this, SettingsActivity::class.java))
                }
            }
            .show()
    }

    private fun chooseBoardOrImport(kFocusDiopters: Float) {
        val presets = AppSettings.BOARD_PRESETS
        val labels = ArrayList<String>(presets.size + 6)
        presets.forEach { labels += it.label }
        val hasKFocus = !kFocusDiopters.isNaN() && kFocusDiopters > 0.1f
        if (hasKFocus) labels += "Use calibrated K focus (${focusText(kFocusDiopters)})"
        labels += "Full Rig Calib (On-Phone: Cam + Stereo + IMU)"
        labels += "Calibrate 20–60 cm Focus Curve (3 stops)"
        labels += "Import Kalibr / Calibration values…"
        labels += getString(R.string.board_other)
        val extraStart = presets.size + (if (hasKFocus) 1 else 0)
        AlertDialog.Builder(this)
            .setTitle("Board & Calibration profiles")
            .setItems(labels.toTypedArray()) { _, i ->
                when {
                    i < presets.size -> {
                        AppSettings.saveBoard(this, presets[i].board)
                        applySettingsLive()
                        renderWizard()
                    }
                    hasKFocus && i == presets.size -> lockFocus(kFocusDiopters)
                    i == extraStart -> promptStartFullRigCalibration()
                    i == extraStart + 1 -> promptStartFocusCurveCalibration()
                    i == extraStart + 2 -> {
                        stopVioAfterFinishedScan()
                        syncMinimapPreview()
                        startActivity(Intent(this, CalibrationActivity::class.java))
                    }
                    else -> startActivity(Intent(this, SettingsActivity::class.java))
                }
            }
            .show()
    }

    // ------------------------------------------------- 20–60 cm multi-focus K(D) calibration wizard

    private var focusCurveActive = false
    private var focusCurveWaitingToStart = false
    private var focusCurveCancelling = false
    private var focusCurveStops = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS
    private var focusCurveIdx = 0
    private var focusCurveModel: FocusIntrinsicsModel? = null
    private var focusCurveRefAnchor: FocusIntrinsicsModel.Anchor? = null
    private val focusCurveDome = DomeCoverageTracker()
    private var focusCurveLastCalibCount = 0
    private var focusCurveOrigCalibViews = -1
    private var focusCurveOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    private var focusCurveOrigFocusDiopters = 3.8f
    private var focusCurveOrigManualFocus = true
    private var focusCurveOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE

    private fun handleFocusCurveCalibIntent(intent: android.content.Intent?) {
        if (intent?.getBooleanExtra(EXTRA_FOCUS_CURVE_CALIB, false) != true) return
        intent.removeExtra(EXTRA_FOCUS_CURVE_CALIB)
        main.postDelayed({ promptStartFocusCurveCalibration() }, 450L)
    }

    private fun promptStartFocusCurveCalibration() {
        if (focusCurveActive) {
            AlertDialog.Builder(this)
                .setTitle("Focus Curve Calibration Running")
                .setMessage("Stop ${focusCurveIdx + 1}/${focusCurveStops.size} is in progress. Cancel calibration? Your existing saved focus curve will be kept untouched.")
                .setPositiveButton("Cancel Calibration") { _, _ ->
                    if (calibActive) {
                        focusCurveCancelling = true
                        processor.command(Cmd.CALIB_STOP)
                    } else {
                        finishFocusCurveCalibration(completed = false)
                    }
                }
                .setNegativeButton("Continue", null)
                .show()
            return
        }
        val existing = processor.focusIntrinsicsModel
        val savedStops = existing.anchors.filter { it.source == "focus_curve" }.sortedByDescending { it.focusDiopters }
        if (savedStops.size >= 2 && existing.hasEmpiricalCurve) {
            val gapStops = existing.suggestedGapStops()
            val msg = StringBuilder()
            msg.append("Your saved focus curve already has ${savedStops.size} calibrated stops:\n")
            msg.append(existing.summaryText()).append("\n\n")
            msg.append("Suggested gap-fill stops (keeps all ${savedStops.size} existing stops and refines piecewise-linear K(D)):\n")
            gapStops.forEachIndexed { idx, dVal ->
                val cm = (100f / dVal).roundToInt()
                msg.append(String.format(Locale.US, "  %d. ~%d cm (%.2f D)\n", idx + 1, cm, dVal))
            }
            msg.append("\nHow to move (important!):\n")
            msg.append("• Lay the ChArUco board flat on a table.\n")
            msg.append("• Move the phone in a HALF-BALL (dome) shape over the board — tilting 30°–45° toward all sides while keeping the board in sight.\n")
            msg.append("• Follow the Half-Ball compass in the bottom-right corner until its tilted wedges turn green. Avoid sliding flat/parallel to the board.")
            AlertDialog.Builder(this)
                .setTitle("Fill Focus Curve Gaps (${savedStops.size} saved)")
                .setMessage(msg.toString())
                .setPositiveButton("Fill Gaps (+${gapStops.size})") { _, _ ->
                    startFocusCurveCalibration(stops = gapStops, preserveExisting = true)
                }
                .setNeutralButton("Add 1 Stop / Redo…") { _, _ ->
                    showFocusCurveCustomOptions()
                }
                .setNegativeButton("Cancel", null)
                .show()
            return
        }
        val msg = StringBuilder()
        msg.append("Calibrates Wide lens focus breathing & VCM center shift across 20–60 cm at 3 locked focus stops:\n\n")
        msg.append("  1. Near:  ~22 cm (4.5 D)\n")
        msg.append("  2. Mid:   ~33 cm (3.0 D)\n")
        msg.append("  3. Far:   ~55 cm (1.8 D)\n\n")
        msg.append("How to move for sharp accuracy:\n")
        msg.append("• Lay the ChArUco board FLAT on a table.\n")
        msg.append("• Move your phone in a HALF-BALL (dome) shape over it — tilting 30°–45° to the left, right, top, bottom & diagonals while keeping the board in sight.\n")
        msg.append("• Follow the live Half-Ball compass on screen until the tilted wedges turn green. Your Kalibr calibration is backed up and preserved.")
        if (existing.hasEmpiricalCurve || existing.factoryKalibrSlopePerD != null) {
            msg.append("\n\nCurrent model:\n").append(existing.summaryText())
        }
        AlertDialog.Builder(this)
            .setTitle("20–60 cm Autofocus Calibration")
            .setMessage(msg.toString())
            .setPositiveButton("Begin (3 stops)") { _, _ ->
                startFocusCurveCalibration(
                    stops = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS,
                    preserveExisting = false,
                )
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showFocusCurveCustomOptions() {
        val curD = camera.focusDiopters?.takeIf { it.isFinite() && it in 0.8f..8.0f }
        val options = ArrayList<Pair<String, () -> Unit>>()
        options.add("Add ~18 cm (5.5 D) close-up stop (keep saved)" to {
            startFocusCurveCalibration(floatArrayOf(5.5f), preserveExisting = true)
        })
        options.add("Add ~26 cm (3.8 D) mid-near stop (keep saved)" to {
            startFocusCurveCalibration(floatArrayOf(3.8f), preserveExisting = true)
        })
        options.add("Add ~42 cm (2.4 D) mid-far stop (keep saved)" to {
            startFocusCurveCalibration(floatArrayOf(2.4f), preserveExisting = true)
        })
        options.add("Add ~71 cm (1.4 D) far stop (keep saved)" to {
            startFocusCurveCalibration(floatArrayOf(1.4f), preserveExisting = true)
        })
        if (curD != null) {
            val rounded = (kotlin.math.round(curD * 10f) / 10f).coerceIn(1.0f, 7.5f)
            val cm = (100f / rounded).roundToInt()
            options.add(String.format(Locale.US, "Add current focus (~%d cm · %.1f D, keep saved)", cm, rounded) to {
                startFocusCurveCalibration(floatArrayOf(rounded), preserveExisting = true)
            })
        }
        options.add("Recalibrate all 3 stops from scratch (4.5 / 3.0 / 1.8 D)" to {
            startFocusCurveCalibration(FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS, preserveExisting = false)
        })
        AlertDialog.Builder(this)
            .setTitle("Focus Curve Stops")
            .setItems(options.map { it.first }.toTypedArray()) { _, which ->
                options[which].second.invoke()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startFocusCurveCalibration(
        stops: FloatArray = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS,
        preserveExisting: Boolean = false,
    ) {
        val st = settings ?: AppSettings.load(this)
        // Back up Kalibr live_intrinsics.json on disk so even an abrupt kill never loses it.
        val liveFile = File(filesDir, "live_intrinsics.json")
        val bakFile = File(filesDir, FOCUS_CURVE_KALIBR_BAK)
        if (liveFile.isFile && liveFile.length() > 20L) {
            runCatching { liveFile.copyTo(bakFile, overwrite = true) }
        }
        val kalibrAnchor = FocusIntrinsicsModel.readIntrinsicsAnchor(liveFile, defaultSource = "kalibr")
        focusCurveRefAnchor = kalibrAnchor
        val refD = kalibrAnchor?.focusDiopters ?: kFocusDiopters.takeIf { it.isFinite() && it > 0.1 } ?: 3.8
        val seedAnchors = if (preserveExisting) {
            val base = processor.focusIntrinsicsModel.anchors.toMutableList()
            if (kalibrAnchor != null && base.none { it.source != "focus_curve" && kotlin.math.abs(it.focusDiopters - kalibrAnchor.focusDiopters) < 0.2 }) {
                base.add(kalibrAnchor)
            }
            base.sortedBy { it.focusDiopters }
        } else {
            if (kalibrAnchor != null) listOf(kalibrAnchor) else emptyList()
        }
        focusCurveModel = FocusIntrinsicsModel(
            refDiopters = refD,
            focalLengthMm = processor.wideFocalLengthMm.toDouble(),
            anchors = seedAnchors,
            factoryInfinityFx960 = processor.focusIntrinsicsModel.factoryInfinityFx960,
            factoryInfinityFy960 = processor.focusIntrinsicsModel.factoryInfinityFy960,
        )
        focusCurveOrigCalibViews = st.calibViews
        focusCurveOrigFocusMode = st.focusMode
        focusCurveOrigFocusDiopters = st.focusDiopters
        focusCurveOrigManualFocus = st.manualFocus
        focusCurveOrigWorkflow = st.calibWorkflow
        persistCalibSessionRestoreSnapshot(st)
        focusCurveStops = stops.copyOf()
        focusCurveIdx = 0
        focusCurveActive = true
        focusCurveWaitingToStart = true
        focusCurveCancelling = false

        // Enable ChArUco detection & use 40 views per stop for rock-solid fx/fy/cx/cy estimation.
        AppSettings.saveCalibViews(this, 40)
        AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
        engineSkipBoard = false
        processor.setSkipBoard(false)
        wizard.open(Step.CALIBRATE, currentReadiness())
        prepareFocusCurveStop(0)
    }

    /** Locks focus to stop [idx] and waits for the user to position the board and tap Start Stop N. */
    private fun prepareFocusCurveStop(idx: Int) {
        if (!focusCurveActive || idx !in focusCurveStops.indices) return
        focusCurveIdx = idx
        focusCurveWaitingToStart = true
        focusCurveCancelling = false
        val stopD = focusCurveStops[idx]
        val stopCm = (100f / stopD).toInt()
        focusCurveDome.reset("STOP ${idx + 1}/${focusCurveStops.size} · ~${stopCm} cm", requiredSides = 6)
        focusCurveLastCalibCount = 0
        applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = stopD, notify = false)
        applySettingsLive()
        renderWizard()
        val guide = "Stop ${idx + 1}/${focusCurveStops.size}: Focus locked ~$stopCm cm (${focusText(stopD)}). Lay board flat, hold ~$stopCm cm above it & tap Start Stop ${idx + 1}"
        status(guide)
    }

    /** User tapped Start Stop N once the board is positioned at the target distance. */
    private fun beginCurrentFocusCurveStopCapture() {
        if (!focusCurveActive || calibActive) return
        focusCurveWaitingToStart = false
        focusCurveCancelling = false
        val stopD = focusCurveStops[focusCurveIdx]
        val stopCm = (100f / stopD).toInt()
        focusCurveDome.reset("STOP ${focusCurveIdx + 1}/${focusCurveStops.size} · ~${stopCm} cm", requiredSides = 6)
        focusCurveLastCalibCount = 0
        lastIntrinsicsMtime = File(filesDir, "live_intrinsics.json").lastModified()
        processor.command(Cmd.CALIB_START)
        val guide = "Stop ${focusCurveIdx + 1}/${focusCurveStops.size} (~$stopCm cm): Move in a half-ball over the flat board (tilt 30–45° to all sides, keep board in sight)"
        status(guide)
        renderWizard()
    }

    private fun onFocusCurveStopFinished() {
        val stopD = focusCurveStops.getOrNull(focusCurveIdx) ?: return
        val liveFile = File(filesDir, "live_intrinsics.json")
        val mt = liveFile.lastModified()
        if (mt > 0L && mt != lastIntrinsicsMtime) {
            lastIntrinsicsMtime = mt
            val solved = FocusIntrinsicsModel.readIntrinsicsAnchor(liveFile, defaultSource = "focus_curve")
            if (solved != null) {
                val anchor = solved.copy(focusDiopters = stopD.toDouble(), source = "focus_curve")
                // Immediate Stop-1 focal sanity check against Kalibr reference (±14%): catches
                // parallel/flat-only captures (e.g. fx inflated to 2029 vs real 1341) right away!
                val singleRefErr = FocusIntrinsicsModel.validateSingleStopAgainstRef(anchor, focusCurveRefAnchor)
                if (singleRefErr != null) {
                    focusCurveWaitingToStart = true
                    focusCurveDome.reset("RETRY STOP ${focusCurveIdx + 1} · HALF-BALL", requiredSides = 6)
                    focusCurveLastCalibCount = 0
                    renderWizard()
                    Log.w(
                        TAG,
                        "Focus curve stop %d/%d failed focal sanity @ %.2f D (fx=%.1f fy=%.1f rms=%.2f): %s".format(
                            Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                            anchor.focusDiopters, anchor.fx, anchor.fy, anchor.rmsPx, singleRefErr,
                        ),
                    )
                    val warn = "Stop ${focusCurveIdx + 1}/${focusCurveStops.size} rejected: $singleRefErr"
                    status(warn)
                    showToast("Tilt more in a half-ball — stop rejected", Toast.LENGTH_LONG)
                    if (!isFinishing && !isDestroyed) {
                        AlertDialog.Builder(this)
                            .setTitle("Stop ${focusCurveIdx + 1} Needs More Tilt")
                            .setMessage(
                                "$singleRefErr\n\n" +
                                    "Tip: Lay the board flat on a table and arc the phone in a HALF-BALL (dome) " +
                                    "over it — tilting 30°–45° toward left, right, top, and bottom while keeping the " +
                                    "board in sight. Watch the Half-Ball compass turn green, then retry Stop ${focusCurveIdx + 1}.",
                            )
                            .setPositiveButton("Retry Stop ${focusCurveIdx + 1}", null)
                            .show()
                    }
                    return
                }
                val prevModel = focusCurveModel ?: FocusIntrinsicsModel(stopD.toDouble())
                val candidate = prevModel.withAnchor(anchor)
                // When filling gaps on an already-valid curve, reject only a genuinely broken stop
                // and log + show the exact diagnostic reason so the user sees what happened.
                if (prevModel.hasEmpiricalCurve && !candidate.hasEmpiricalCurve) {
                    focusCurveWaitingToStart = true
                    renderWizard()
                    val reason = candidate.rejectionReason.ifBlank { "outlier stop" }
                    Log.w(
                        TAG,
                        "Focus curve gap stop %d/%d rejected @ %.2f D (fx=%.1f fy=%.1f cx=%.1f cy=%.1f rms=%.2f): %s".format(
                            Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                            anchor.focusDiopters, anchor.fx, anchor.fy, anchor.cx, anchor.cy, anchor.rmsPx, reason,
                        ),
                    )
                    val warn = String.format(
                        Locale.US,
                        "Stop %d/%d (~%d cm) rejected (%s) — saved stops kept intact. Tap Start Stop %d to retry or Skip Stop",
                        focusCurveIdx + 1, focusCurveStops.size, (100f / stopD).roundToInt(), reason, focusCurveIdx + 1,
                    )
                    status(warn)
                    showToast("Stop rejected: $reason", Toast.LENGTH_LONG)
                    return
                }
                focusCurveModel = candidate
                Log.i(
                    TAG,
                    "Focus curve stop %d/%d solved @ %.2f D: fx=%.1f fy=%.1f cx=%.1f cy=%.1f rms=%.2f".format(
                        Locale.US, focusCurveIdx + 1, focusCurveStops.size,
                        anchor.focusDiopters, anchor.fx, anchor.fy, anchor.cx, anchor.cy, anchor.rmsPx,
                    ),
                )
                showToast(
                    "Stop %d/%d saved (rms %.2f px)".format(Locale.US, focusCurveIdx + 1, focusCurveStops.size, anchor.rmsPx),
                    Toast.LENGTH_SHORT,
                )
            }
            if (focusCurveIdx + 1 < focusCurveStops.size) {
                prepareFocusCurveStop(focusCurveIdx + 1)
            } else {
                finishFocusCurveCalibration(completed = true)
            }
        } else if (focusCurveCancelling) {
            finishFocusCurveCalibration(completed = false)
        } else {
            // User tapped Pause mid-stop: stay on this stop and let them reposition & tap Start Stop N again.
            focusCurveWaitingToStart = true
            renderWizard()
            status("Stop ${focusCurveIdx + 1}/${focusCurveStops.size} paused — tap Start Stop ${focusCurveIdx + 1} to resume or Cancel")
        }
    }

    private fun restoreFocusCurveBackupIfNeeded() {
        val bakFile = File(filesDir, FOCUS_CURVE_KALIBR_BAK)
        if (bakFile.isFile && bakFile.length() > 20L) {
            runCatching {
                bakFile.copyTo(File(filesDir, "live_intrinsics.json"), overwrite = true)
                bakFile.delete()
            }
        }
    }

    /**
     * Persists the user's pre-calibration focus & workflow settings to disk before Full Rig or
     * Focus Curve calibration overrides `SharedPreferences` to `FocusMode.LOCKED` / `BOARD_GUIDED`.
     * If the app crashes or is killed mid-calibration, [restoreInterruptedCalibSettingsIfNeeded]
     * restores the exact prior settings on next launch so the lens never stays silently locked.
     */
    private fun persistCalibSessionRestoreSnapshot(st: AppSettings) {
        val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
        if (snapFile.isFile && snapFile.length() > 10L) return
        runCatching {
            val j = JSONObject().apply {
                put("focus_mode", st.focusMode.prefValue)
                put("manual_focus", st.manualFocus)
                put("focus_tenths", (st.focusDiopters * 10f).roundToInt().coerceIn(0, 100))
                put("calib_workflow", st.calibWorkflow.prefValue)
                put("calib_views", st.calibViews)
            }
            snapFile.writeText(j.toString())
        }
    }

    private fun clearCalibSessionRestoreSnapshot() {
        runCatching {
            val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
            if (snapFile.exists()) snapFile.delete()
        }
    }

    private fun restoreInterruptedCalibSettingsIfNeeded() {
        val snapFile = File(filesDir, CALIB_SESSION_RESTORE_FILE)
        if (!snapFile.isFile) return
        runCatching {
            val j = JSONObject(snapFile.readText())
            val fm = AppSettings.FocusMode.fromPref(
                j.optString("focus_mode", null),
                manualFocus = j.optBoolean("manual_focus", false),
                boxAf = false,
                focusSweep = false,
            )
            val manual = j.optBoolean("manual_focus", false)
            val tenths = j.optInt("focus_tenths", 30).coerceIn(0, 100)
            val wf = AppSettings.CalibWorkflow.fromPref(
                j.optString("calib_workflow", null),
                stereoRigEnabled = prefs().getBoolean("stereo_rig_enabled", false),
            )
            val views = j.optInt("calib_views", -1)
            AppSettings.saveFocusMode(this, fm, lockDioptersTenths = if (manual || fm == AppSettings.FocusMode.LOCKED) tenths else null)
            if (fm != AppSettings.FocusMode.LOCKED && !manual) {
                prefs().edit().putBoolean("manual_focus", false).apply()
            }
            AppSettings.saveCalibWorkflow(this, wf)
            if (views >= 12) {
                AppSettings.saveCalibViews(this, views)
            }
            Log.i(TAG, "Restored pre-calibration settings after interrupted calibration: focus=${fm.prefValue}, workflow=${wf.prefValue}")
        }
        clearCalibSessionRestoreSnapshot()
    }

    private fun finishFocusCurveCalibration(completed: Boolean) {
        focusCurveActive = false
        b.overlay.domeGuide = null
        restoreFocusCurveBackupIfNeeded()
        if (focusCurveOrigCalibViews >= 12) {
            AppSettings.saveCalibViews(this, focusCurveOrigCalibViews)
        }
        AppSettings.saveCalibWorkflow(this, focusCurveOrigWorkflow)
        val model = focusCurveModel
        var saved = false
        if (completed && model != null && model.hasEmpiricalCurve) {
            saved = model.saveToFile(File(filesDir, FocusIntrinsicsModel.FILE_NAME))
        }
        // Reload Kalibr refFocus + newly fitted multi-focus curve into FrameProcessor & VioRunner.
        runCatching {
            val f = File(filesDir, "live_intrinsics.json")
            if (f.isFile) {
                val d = JSONObject(f.readText()).optDouble("focus_diopters", Double.NaN)
                if (d.isFinite() && d > 0.01) kFocusDiopters = d
            }
        }
        val activeModel = processor.reloadFocusIntrinsicsModel()
        // Keep Focus Sweep or Box AF active if the user started from them; otherwise switch to Live Laser AF on save.
        val nextMode = when {
            !saved -> focusCurveOrigFocusMode
            focusCurveOrigFocusMode == AppSettings.FocusMode.FOCUS_SWEEP -> AppSettings.FocusMode.FOCUS_SWEEP
            focusCurveOrigFocusMode == AppSettings.FocusMode.BOX_AF -> AppSettings.FocusMode.BOX_AF
            else -> AppSettings.FocusMode.LIVE_LASER_AF
        }
        val restoreD = when {
            focusCurveOrigManualFocus -> focusCurveOrigFocusDiopters
            kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
            else -> null
        }
        applyFocusMode(
            nextMode,
            lockDiopters = restoreD,
            notify = false,
        )
        clearCalibSessionRestoreSnapshot()
        applySettingsLive()
        renderWizard()

        cachedCalibGradesKey = -1L
        val curveAssess = if (saved) CalibrationQuality.assessFocusCurve(activeModel) else null
        val title = when {
            saved && curveAssess != null -> "Focus Curve Saved · [${curveAssess.grade.label}]"
            saved -> "20–60 cm Autofocus Curve Saved!"
            completed -> "Focus Curve Rejected"
            else -> "Focus Curve Cancelled"
        }
        val bodyText = if (saved) {
            val gradeHeader = curveAssess?.let { a ->
                val why = if (a.reasons.isNotEmpty()) "\nNote: ${a.reasonsJoined}" else ""
                "Quality: ${a.grade.label} (${a.summary})$why\n\n"
            }.orEmpty()
            val modeMsg = when (nextMode) {
                AppSettings.FocusMode.FOCUS_SWEEP ->
                    "Focus Sweep stays active with live K(D) across your calibrated range!"
                AppSettings.FocusMode.BOX_AF ->
                    "3D Scan Box AF stays active with live K(D) across your calibrated range!"
                else ->
                    "Active in Live Laser AF, 3D Box AF, and Focus Sweep — ready to scan across 20–60 cm!"
            }
            gradeHeader +
                "Saved to wide_focus_curve.json and active across Laser, Focus Sweep, Stereo Plane, Stereo SuperVINS, & Recording:\n\n" +
                activeModel.summaryText() +
                "\n\n$modeMsg"
        } else {
            val why = model?.rejectionReason?.takeIf { it.isNotBlank() }
                ?: "Need at least 2 solved stops spanning ≥ 0.8 D with plausible lens slopes."
            "Could not fit curve: $why\n\n" +
                "Your previous saved calibration was kept unchanged."
        }
        if (!isFinishing && !isDestroyed) {
            AlertDialog.Builder(this)
                .setTitle(title)
                .setMessage(bodyText)
                .setPositiveButton("OK", null)
                .show()
        }
    }

    // ------------------------------------------------- Standalone On-Phone Full Rig Calibration (Cam + Stereo + IMU)

    private lateinit var fullRigCalib: FullRigCalibController
    private val fullRigCalibActive: Boolean
        get() = ::fullRigCalib.isInitialized && fullRigCalib.active
    private var fullRigOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    private var fullRigOrigFocusDiopters = 3.8f
    private var fullRigOrigManualFocus = true
    private var fullRigOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE
    private var fullRigOrigVioTracking = false

    private fun ensureFullRigController(): FullRigCalibController {
        if (!::fullRigCalib.isInitialized) {
            fullRigCalib = FullRigCalibController(
                context = this,
                onStateChanged = {
                    if (!isFinishing && !isDestroyed) {
                        b.overlay.domeGuide = if (fullRigCalib.active) fullRigCalib.domeSnapshot() else null
                        b.overlay.rigDualPreview = if (fullRigCalib.active) fullRigCalib.dualPreviewSnapshot() else null
                        b.overlay.postInvalidateOnAnimation()
                        renderWizard()
                    }
                },
                onReviewReady = { result ->
                    if (!isFinishing && !isDestroyed) {
                        showFullRigReviewDialog(result)
                    }
                },
                onMessage = { msg ->
                    if (!isFinishing && !isDestroyed) {
                        status(msg)
                        showToast(msg, Toast.LENGTH_LONG)
                    }
                },
            )
        }
        return fullRigCalib
    }

    private fun handleFullRigCalibIntent(intent: android.content.Intent?) {
        if (intent?.getBooleanExtra(EXTRA_FULL_RIG_CALIB, false) != true) return
        intent.removeExtra(EXTRA_FULL_RIG_CALIB)
        main.postDelayed({ promptStartFullRigCalibration() }, 450L)
    }

    private fun promptStartFullRigCalibration() {
        if (fullRigCalibActive) {
            AlertDialog.Builder(this)
                .setTitle("Full Rig Calibration Running")
                .setMessage("Cancel the current on-phone rig calibration? No files have been overwritten yet.")
                .setPositiveButton("Stop Calibration") { _, _ -> finishFullRigCalibration(saved = false) }
                .setNegativeButton("Continue", null)
                .show()
            return
        }
        if (focusCurveActive) {
            showToast("Finish or cancel Focus Curve calibration first", Toast.LENGTH_SHORT)
            return
        }
        val rig = stereoRig
        val modeLabel = if (rig != null) {
            "Wide + Ultrawide Stereo Rig (${rig.widePhysicalId} + ${rig.uwPhysicalId})"
        } else {
            "Single Wide Camera + IMU"
        }
        val refD = kFocusDiopters.takeIf { it.isFinite() && it > 0.2 }
            ?: settings?.focusDiopters?.toDouble()?.takeIf { it.isFinite() && it > 0.2 }
            ?: 3.8
        val refCm = (100.0 / refD).roundToInt()
        val msg = buildString {
            append("Calibrates the entire $modeLabel directly on your phone — no PC or Kalibr needed:\n\n")
            append("1. IMU Noise (10 s, skippable)\n")
            append("   Lay the phone completely still on a table to measure sensor noise & gyro bias.\n\n")
            append("2. Half-Ball Camera + Stereo (at locked ~$refCm cm / %.1f D)\n".format(Locale.US, refD))
            append("   Lay the ChArUco board FLAT on a table and move the phone in a HALF-BALL (dome) shape over it — tilting 30°–45° across all sides while keeping the board in sight.\n\n")
            append("3. 6-DoF Camera ↔ IMU Dance (up to 35 s)\n")
            append("   With the board still flat and in sight, smoothly sweep a full half-ball + figure-8: tilt forward/back, roll left/right, twist/yaw, and translate. Tap Solve Now anytime after 15 s once you've covered the dome.\n\n")
            append("Your existing calibration files are backed up automatically before anything is saved (1-tap restore in Calibration screen). Manual exposure/shutter stays untouched.")
        }
        AlertDialog.Builder(this)
            .setTitle("Full On-Phone Rig Calibration")
            .setMessage(msg)
            .setPositiveButton("Begin Calibration") { _, _ -> startFullRigCalibration(refD) }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun startFullRigCalibration(refFocusD: Double) {
        val st = settings ?: AppSettings.load(this)
        fullRigOrigFocusMode = st.focusMode
        fullRigOrigFocusDiopters = st.focusDiopters
        fullRigOrigManualFocus = st.manualFocus
        fullRigOrigWorkflow = st.calibWorkflow
        fullRigOrigVioTracking = vio?.tracking == true
        persistCalibSessionRestoreSnapshot(st)

        if (calibActive) processor.command(Cmd.CALIB_STOP)
        if (planeActive) processor.command(Cmd.PLANE_STOP)
        stopVio()

        val ctrl = ensureFullRigController()
        val rig = stereoRig
        // Lock Wide focus at the chosen reference diopter (never touch manual exposure/shutter!).
        AppSettings.saveCalibWorkflow(this, AppSettings.CalibWorkflow.BOARD_GUIDED)
        applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = refFocusD.toFloat(), notify = false)
        applySettingsLive()
        wizard.open(Step.CALIBRATE, currentReadiness())

        ctrl.start(
            board = st.board,
            hasStereo = rig != null,
            refFocusD = refFocusD,
            wideGuess = info?.guess ?: rig?.wideInfo?.guess,
            uwGuess = rig?.uwInfo?.guess,
            sensorOrientation = processor.sensorOrientation,
            wideCameraId = rig?.logicalCameraId,
            uwCameraId = rig?.uwPhysicalId,
            pairKey = rig?.pairKey,
            fixedBaselineMeters = rig?.protectedBaselineMeters ?: 0.0,
        )
        processor.rigCalibFrameHook = { tsNs, yBuf, yStride, w, h, uw ->
            ctrl.onStereoFrame(tsNs, yBuf, yStride, w, h, uw)
        }
        syncSplatCameraMode()
        renderWizard()
    }

    private fun uwLiveDiag(ui: FullRigCalibController.UiState): String {
        if (!ui.stereoExpected) return "Live corners: Wide ${ui.liveWideCorners}"
        val luma = ui.uwMeanLuma
        val warn = when {
            ui.liveUwCorners >= 6 -> ""
            luma < 0 -> " · ⚠ no UW frame"
            luma >= 210 -> " · ⚠ UW overexposed (luma $luma/255 — lower UW ISO in Settings)"
            luma <= 25 -> " · ⚠ UW too dark (luma $luma/255 — raise UW exposure in Settings)"
            else -> " (UW luma $luma)"
        }
        return "Live corners: Wide ${ui.liveWideCorners} · UW ${ui.liveUwCorners}$warn"
    }

    private fun formatFullRigBody(
        ui: FullRigCalibController.UiState,
        snap: DomeCoverageTracker.Snapshot?,
    ): String = buildString {
        val refCm = (100.0 / ui.refFocusDiopters).roundToInt()
        when (ui.phase) {
            FullRigCalibController.Phase.IMU_WAIT -> {
                append("● Step 1/3 · IMU Stationary Noise Floor (10 s)\n")
                append("Lay the phone completely flat & untouched on a solid table.\n")
                append("Tap Start 10s Still (or Skip IMU to keep existing noise profile).")
            }
            FullRigCalibController.Phase.IMU_RECORDING -> {
                val rem = (ui.imuTargetSec - ui.imuElapsedSec).coerceAtLeast(0.0)
                val stillText = if (ui.imuStillOk) "✓ phone still" else "⚠ movement detected — hold still!"
                append(String.format(Locale.US, "● Step 1/3 · Recording IMU: %.1f s left · %d samples\n", rem, ui.imuSamples))
                append("$stillText\nKeep phone untouched on the table.")
            }
            FullRigCalibController.Phase.STEREO_WAIT -> {
                val label = if (ui.stereoExpected) "Wide + UW Stereo" else "Wide Camera"
                append(String.format(Locale.US, "● Step 2/3 · Half-Ball %s (~%d cm · %.1f D)\n", label, refCm, ui.refFocusDiopters))
                append("Lay board FLAT on table. Move phone in a HALF-BALL over it (tilt 30–45° all sides, keep board in sight).\n")
                append(uwLiveDiag(ui))
            }
            FullRigCalibController.Phase.STEREO_COLLECTING -> {
                val views = if (ui.stereoExpected) ui.stereoPairs else ui.wideViews
                val sides = snap?.tiltedSidesCovered ?: 0
                val tilt = snap?.liveTiltDeg?.takeIf { it.isFinite() }?.let { String.format(Locale.US, "%.0f°", it) } ?: "--"
                val kind = if (ui.stereoExpected) "stereo pairs" else "views"
                append(String.format(Locale.US, "● Step 2/3 · Half-Ball: %d/%d %s · %d/8 sides · tilt %s\n", views, ui.stereoTarget, kind, sides, tilt))
                append("Move in a half-ball over the flat board — turn at least 6/8 compass wedges green!\n")
                append(uwLiveDiag(ui))
            }
            FullRigCalibController.Phase.STEREO_SOLVING -> {
                append("● Step 2/3 · Solving Wide/UW Intrinsics & Stereo Extrinsics…\n")
                append("Running OpenCV 4 bundle adjustment on your half-ball views.")
            }
            FullRigCalibController.Phase.MOTION_WAIT -> {
                append("● Step 3/3 · 6-DoF Camera ↔ IMU Dance (35 s)\n")
                append("Keep the board flat & in view. Smoothly sweep a full half-ball + figure-8: tilt, roll, twist (yaw), and translate!\n")
                append(uwLiveDiag(ui))
            }
            FullRigCalibController.Phase.MOTION_RECORDING -> {
                val rem = (ui.motionTargetSec - ui.motionElapsedSec).coerceAtLeast(0.0)
                append(String.format(Locale.US, "● Step 3/3 · 6-DoF Motion: %.1f s left · IMU %d\n", rem, ui.motionImuSamples))
                append("Board poses: UW ${ui.motionUwPoses} · Wide ${ui.motionWidePoses}\n")
                append("Fill all 4 bars (P/R/Y/M): tilt, roll, twist & translate smoothly!")
            }
            FullRigCalibController.Phase.MOTION_SOLVING -> {
                append("● Step 3/3 · Solving Camera ↔ IMU Extrinsics & Timeshift…\n")
                append("Running global SVD + Ceres SO(3) + pre-integrated lever-arm solver.")
            }
            FullRigCalibController.Phase.REVIEW -> {
                append("✓ Full Rig Calibration Solved — tap Review & Save to apply!")
            }
            FullRigCalibController.Phase.IDLE -> {}
        }
        if (ui.statusNote.isNotBlank()) {
            append("\n").append(ui.statusNote)
        }
    }

    private fun fullRigActions(ui: FullRigCalibController.UiState): List<Act?> = when (ui.phase) {
        FullRigCalibController.Phase.IMU_WAIT -> listOf(
            Act("Start 10s Still") { fullRigCalib.startImuStillRecording() },
            Act("Skip IMU") { fullRigCalib.skipImuStep() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null,
        )
        FullRigCalibController.Phase.IMU_RECORDING -> listOf(
            Act("Skip IMU") { fullRigCalib.skipImuStep() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null, null,
        )
        FullRigCalibController.Phase.STEREO_WAIT -> listOf(
            Act("Start Half-Ball") { fullRigCalib.startStereoCollecting() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null, null,
        )
        FullRigCalibController.Phase.STEREO_COLLECTING -> listOf(
            Act("Solve Now", enabled = fullRigCalib.canSolveStereoNow()) { fullRigCalib.triggerStereoSolve() },
            Act("Reset Views") { fullRigCalib.startStereoCollecting() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null,
        )
        FullRigCalibController.Phase.STEREO_SOLVING,
        FullRigCalibController.Phase.MOTION_SOLVING -> listOf(
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null, null, null,
        )
        FullRigCalibController.Phase.MOTION_WAIT -> listOf(
            Act("Start 35s 6-DoF") { fullRigCalib.startMotionRecording() },
            Act("Redo Step 2") { fullRigCalib.redoStereoStep() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null,
        )
        FullRigCalibController.Phase.MOTION_RECORDING -> listOf(
            Act("Solve Now", enabled = fullRigCalib.canSolveMotionNow()) { fullRigCalib.triggerMotionSolve() },
            Act("Cancel") { finishFullRigCalibration(saved = false) },
            null, null,
        )
        FullRigCalibController.Phase.REVIEW -> listOf(
            Act("Review & Save") { ui.finalResult?.let { showFullRigReviewDialog(it) } },
            Act("Redo Step 2") { fullRigCalib.redoStereoStep() },
            Act("Redo Step 3") { fullRigCalib.redoMotionStep() },
            Act("Discard") { finishFullRigCalibration(saved = false) },
        )
        FullRigCalibController.Phase.IDLE -> listOf(null, null, null, null)
    }

    private fun showFullRigReviewDialog(result: RigCalibrationWriter.RigCalibResult) {
        if (isFinishing || isDestroyed) return
        val report = CalibrationQuality.assessFullRig(
            result = result,
            widePriorFx960 = result.widePriorFx960.takeIf { it.isFinite() && it > 50.0 },
            uwPriorFx960 = result.uwPriorFx960.takeIf { it.isFinite() && it > 50.0 },
            factoryBaselineMeters = result.factoryBaselineMeters.takeIf { it.isFinite() && it >= 0.003 },
        )
        val dp = resources.displayMetrics.density
        fun d(v: Float) = (v * dp).toInt()
        fun pillBg(fill: Int, stroke: Int, radiusDp: Float = 14f) = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = radiusDp * dp
            setColor(fill)
            setStroke((1f * dp).toInt().coerceAtLeast(1), stroke)
        }
        fun gradeStyle(g: CalibrationQuality.Grade): Triple<Int, Int, Int> = when (g) {
            CalibrationQuality.Grade.GOOD -> Triple(0xFF34D399.toInt(), 0x2610B981, 0x6634D399)
            CalibrationQuality.Grade.FAIR -> Triple(0xFFFBBF24.toInt(), 0x28F59E0B, 0x66FBBF24)
            CalibrationQuality.Grade.POOR -> Triple(0xFFFB7185.toInt(), 0x33F43F5E, 0x80FB7185.toInt())
        }

        val sheet = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        val root = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            background = android.graphics.drawable.GradientDrawable().apply {
                shape = android.graphics.drawable.GradientDrawable.RECTANGLE
                cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
                setColor(0xFF10131C.toInt())
                setStroke((1f * dp).toInt().coerceAtLeast(1), 0x24FFFFFF)
            }
            setPadding(d(16f), d(10f), d(16f), d(24f))
        }
        root.addView(
            android.view.View(this).apply {
                background = pillBg(0x40FFFFFF, 0x00000000, 999f)
                layoutParams = android.widget.LinearLayout.LayoutParams(d(40f), d(4f)).apply {
                    gravity = android.view.Gravity.CENTER_HORIZONTAL
                    bottomMargin = d(12f)
                }
            },
        )
        // Header with Overall Grade pill
        val (ovFg, ovBg, ovStroke) = gradeStyle(report.overall)
        val header = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.HORIZONTAL
            gravity = android.view.Gravity.CENTER_VERTICAL
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { bottomMargin = d(12f) }
        }
        val titleCol = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        titleCol.addView(
            android.widget.TextView(this).apply {
                text = "Rig Calibration Review"
                textSize = 18f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFFF8FAFC.toInt())
            },
        )
        titleCol.addView(
            android.widget.TextView(this).apply {
                text = "Previous files backed up automatically before save"
                textSize = 11.5f
                setTextColor(0xFF94A3B8.toInt())
            },
        )
        header.addView(titleCol)
        header.addView(
            android.widget.TextView(this).apply {
                text = "OVERALL ${report.overall.label}"
                textSize = 11f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(ovFg)
                background = pillBg(ovBg, ovStroke, 999f)
                setPadding(d(12f), d(6f), d(12f), d(6f))
            },
        )
        root.addView(header)

        val scroll = android.widget.ScrollView(this).apply {
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            )
            isVerticalScrollBarEnabled = false
        }
        val bodyCol = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
        }

        fun addMetricCard(
            title: String,
            assess: CalibrationQuality.Assessment,
            metricsLine: String,
            extraLine: String? = null,
        ) {
            val (fg, bg, stroke) = gradeStyle(assess.grade)
            val card = android.widget.LinearLayout(this).apply {
                orientation = android.widget.LinearLayout.VERTICAL
                background = pillBg(0xFF161B28.toInt(), if (assess.grade == CalibrationQuality.Grade.POOR) 0x66FB7185 else 0x1EFFFFFF, 14f)
                setPadding(d(14f), d(11f), d(14f), d(11f))
                layoutParams = android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = d(8f) }
            }
            val top = android.widget.LinearLayout(this).apply {
                orientation = android.widget.LinearLayout.HORIZONTAL
                gravity = android.view.Gravity.CENTER_VERTICAL
            }
            top.addView(
                android.widget.TextView(this).apply {
                    text = title
                    textSize = 14f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(0xFFF8FAFC.toInt())
                    layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                },
            )
            top.addView(
                android.widget.TextView(this).apply {
                    text = assess.grade.label
                    textSize = 10.5f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(fg)
                    background = pillBg(bg, stroke, 999f)
                    setPadding(d(9f), d(3f), d(9f), d(3f))
                },
            )
            card.addView(top)
            card.addView(
                android.widget.TextView(this).apply {
                    text = metricsLine
                    textSize = 12f
                    setTextColor(0xFFCBD5E1.toInt())
                    setPadding(0, d(5f), 0, 0)
                },
            )
            if (!extraLine.isNullOrBlank()) {
                card.addView(
                    android.widget.TextView(this).apply {
                        text = extraLine
                        textSize = 11f
                        setTextColor(0xFF94A3B8.toInt())
                        setPadding(0, d(2f), 0, 0)
                    },
                )
            }
            if (assess.reasons.isNotEmpty()) {
                card.addView(
                    android.widget.TextView(this).apply {
                        text = "⚠ ${assess.reasonsJoined}"
                        textSize = 11.5f
                        setTextColor(fg)
                        setPadding(0, d(5f), 0, 0)
                    },
                )
            }
            bodyCol.addView(card)
        }

        // Wide Camera K card
        val w960 = result.wide.toCanonical960()
        val wEdge = if (result.wide.edgeDistortPx960.isFinite()) result.wide.edgeDistortPx960 else RigCalibrationWriter.cornerDistortionPx960(w960)
        val wCov = if (result.wide.coveragePct > 1.0) String.format(Locale.US, " · cov %.0f%%", result.wide.coveragePct) else ""
        addMetricCard(
            title = String.format(Locale.US, "Wide Camera K (%.1f D)", result.refFocusDiopters),
            assess = report.wide,
            metricsLine = String.format(Locale.US, "RMS %.2f px · fx %.1f · fy %.1f · corner %.1f px%s", result.wide.rmsPx, w960.fx, w960.fy, wEdge, wCov),
            extraLine = String.format(Locale.US, "cx %.1f · cy %.1f · k1=%.3f k2=%.3f (%dx%d)", w960.cx, w960.cy, w960.dist.getOrElse(0) { 0.0 }, w960.dist.getOrElse(1) { 0.0 }, w960.width, w960.height),
        )

        // Ultrawide Camera K & Stereo Rig cards
        if (result.uw != null && report.uw != null && result.stereo != null && report.stereo != null) {
            val u960 = result.uw.toCanonical960()
            val uEdge = if (result.uw.edgeDistortPx960.isFinite()) result.uw.edgeDistortPx960 else RigCalibrationWriter.cornerDistortionPx960(u960)
            val uCov = if (result.uw.coveragePct > 1.0) String.format(Locale.US, " · cov %.0f%%", result.uw.coveragePct) else ""
            addMetricCard(
                title = "Ultrawide Camera K",
                assess = report.uw,
                metricsLine = String.format(Locale.US, "RMS %.2f px · fx %.1f · fy %.1f · corner %.1f px%s", result.uw.rmsPx, u960.fx, u960.fy, uEdge, uCov),
                extraLine = String.format(Locale.US, "cx %.1f · cy %.1f · k1=%.3f k2=%.3f (%dx%d)", u960.cx, u960.cy, u960.dist.getOrElse(0) { 0.0 }, u960.dist.getOrElse(1) { 0.0 }, u960.width, u960.height),
            )
            val st = result.stereo
            val crossStr = if (result.camImu.stereoRotCheckDeg > 0.001) {
                String.format(Locale.US, " · stereo-IMU %.2f°", result.camImu.stereoRotCheckDeg)
            } else ""
            addMetricCard(
                title = "Stereo Rig (Wide ↔ UW)",
                assess = report.stereo,
                metricsLine = String.format(Locale.US, "Baseline %.2f mm · tilt %.2f° · stereo RMS %.2f px%s", st.baselineMeters * 1000.0, st.relativeAngleDeg, st.rmsPx, crossStr),
            )
        }

        // Camera ↔ IMU card
        val ci = result.camImu
        val primMat = if (ci.primaryCam == "uw") ci.tUwImu else ci.tWideImu
        val primLever = ci.leverArmMm(primMat)
        val tdStr = if (result.hasStereo) {
            String.format(Locale.US, "Wide td %+.2f ms · UW td %+.2f ms", ci.tdWideSec * 1000.0, ci.tdUwSec * 1000.0)
        } else {
            String.format(Locale.US, "Wide td %+.2f ms", ci.tdWideSec * 1000.0)
        }
        addMetricCard(
            title = "Camera ↔ IMU (${ci.primaryCam.uppercase(Locale.US)} anchor)",
            assess = report.camImu,
            metricsLine = String.format(Locale.US, "Rot RMS %.2f° (%d pairs) · Accel %.3f m/s (%d triples)", ci.rotRmsDeg, ci.rotPairs, ci.accelRmsMps, ci.accelTriples),
            extraLine = String.format(Locale.US, "Lever arm %.1f mm · %s", primLever, tdStr),
        )

        if (report.overall == CalibrationQuality.Grade.POOR) {
            bodyCol.addView(
                android.widget.TextView(this).apply {
                    text = "One or more sections scored POOR. Redoing Step 2 (half-ball + all 4 corners) or Step 3 (smooth 6-DoF motion) is recommended before saving."
                    textSize = 11.5f
                    setTextColor(0xFFFDA4AF.toInt())
                    background = pillBg(0x28F43F5E, 0x66FB7185, 12f)
                    setPadding(d(12f), d(10f), d(12f), d(10f))
                    layoutParams = android.widget.LinearLayout.LayoutParams(
                        android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                        android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply { bottomMargin = d(8f) }
                },
            )
        }

        scroll.addView(bodyCol)
        root.addView(scroll)

        // Primary Save & Apply CTA
        root.addView(
            android.widget.TextView(this).apply {
                text = if (report.overall == CalibrationQuality.Grade.POOR) "Save Anyway" else "Save & Apply Calibration"
                textSize = 14.5f
                setTypeface(null, android.graphics.Typeface.BOLD)
                setTextColor(0xFFFFFFFF.toInt())
                gravity = android.view.Gravity.CENTER
                background = pillBg(
                    if (report.overall == CalibrationQuality.Grade.POOR) 0xFF9F1239.toInt() else 0xFF6366F1.toInt(),
                    if (report.overall == CalibrationQuality.Grade.POOR) 0x80FB7185.toInt() else 0x40FFFFFF,
                    14f,
                )
                setPadding(d(16f), d(13f), d(16f), d(13f))
                layoutParams = android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = d(10f); bottomMargin = d(8f) }
                setOnClickListener {
                    sheet.dismiss()
                    cachedCalibGradesKey = -1L
                    applyFullRigCalibration(result)
                }
            },
        )
        // Secondary actions row: Redo Step 2 | Redo Step 3 | Discard
        val btnRow = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.HORIZONTAL
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                android.widget.LinearLayout.LayoutParams.WRAP_CONTENT,
            )
        }
        fun addSecBtn(label: String, textColor: Int, marginEndDp: Float, onClick: () -> Unit) {
            btnRow.addView(
                android.widget.TextView(this).apply {
                    text = label
                    textSize = 12.5f
                    setTypeface(null, android.graphics.Typeface.BOLD)
                    setTextColor(textColor)
                    gravity = android.view.Gravity.CENTER
                    background = pillBg(0xFF181D2B.toInt(), 0x24FFFFFF, 12f)
                    setPadding(d(8f), d(10f), d(8f), d(10f))
                    layoutParams = android.widget.LinearLayout.LayoutParams(0, android.widget.LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        if (marginEndDp > 0f) marginEnd = d(marginEndDp)
                    }
                    setOnClickListener {
                        sheet.dismiss()
                        onClick()
                    }
                },
            )
        }
        addSecBtn("Redo Step 2", 0xFF93C5FD.toInt(), 6f) { fullRigCalib.redoStereoStep() }
        addSecBtn("Redo Step 3", 0xFFE2E8F0.toInt(), 6f) { fullRigCalib.redoMotionStep() }
        addSecBtn("Discard", 0xFFFDA4AF.toInt(), 0f) { finishFullRigCalibration(saved = false) }
        root.addView(btnRow)

        sheet.setContentView(root)
        sheet.behavior.state = com.google.android.material.bottomsheet.BottomSheetBehavior.STATE_EXPANDED
        sheet.behavior.skipCollapsed = true
        sheet.window?.findViewById<android.view.View>(com.google.android.material.R.id.design_bottom_sheet)
            ?.setBackgroundColor(android.graphics.Color.TRANSPARENT)
        sheet.show()
    }

    private fun applyFullRigCalibration(result: RigCalibrationWriter.RigCalibResult) {
        val summary = try {
            RigCalibrationWriter.saveAll(filesDir, result)
        } catch (e: Throwable) {
            Log.e(TAG, "RigCalibrationWriter.saveAll failed", e)
            showToast("Save failed: ${e.message}", Toast.LENGTH_LONG)
            return
        }
        Log.i(TAG, "On-phone Full Rig Calibration saved (${summary.filesWritten.size} files, backup=${summary.backupDir?.name})")
        kFocusDiopters = result.refFocusDiopters
        lastIntrinsicsMtime = File(filesDir, "live_intrinsics.json").lastModified()
        cachedCalibGradesKey = -1L
        stereoRig = stereoRig?.withCalibratedUwIntrinsics(filesDir)
        processor.stereoRig = stereoRig
        processor.reloadFocusIntrinsicsModel()
        // Force a fresh VIO restart so newly calibrated UW intrinsics (live_intrinsics_uw.json),
        // Wide intrinsics, Stereo extrinsics, and IMU chain YAMLs take effect immediately live.
        stopVio()

        finishFullRigCalibration(saved = true)

        val backupNote = summary.backupDir?.let { "\nPrevious calibration backed up in ${it.name} (1-tap restore in Calibration)." } ?: ""
        if (!isFinishing && !isDestroyed) {
            AlertDialog.Builder(this)
                .setTitle("Rig Calibration Applied!")
                .setMessage(
                    "Saved ${summary.filesWritten.size} files and reloaded VIO, Stereo Rig, & Intrinsics live.$backupNote\n\n" +
                        "Want to also calibrate the 20–60 cm multi-focus K(D) curve now for autofocus/sweep scanning?",
                )
                .setPositiveButton("Calibrate Focus Curve") { _, _ -> promptStartFocusCurveCalibration() }
                .setNegativeButton("Done", null)
                .show()
        }
    }

    private fun finishFullRigCalibration(saved: Boolean) {
        processor.rigCalibFrameHook = null
        if (::fullRigCalib.isInitialized) {
            fullRigCalib.cancel(silent = true)
        }
        b.overlay.domeGuide = null
        b.overlay.rigDualPreview = null
        b.overlay.postInvalidateOnAnimation()

        AppSettings.saveCalibWorkflow(this, fullRigOrigWorkflow)
        val restoreD = when {
            saved && kFocusDiopters.isFinite() && kFocusDiopters > 0.1 -> kFocusDiopters.toFloat()
            fullRigOrigManualFocus -> fullRigOrigFocusDiopters
            else -> null
        }
        applyFocusMode(fullRigOrigFocusMode, lockDiopters = restoreD, notify = false)
        clearCalibSessionRestoreSnapshot()
        applySettingsLive()
        syncSplatCameraMode()
        ensureVio {
            if (fullRigOrigVioTracking) vio?.tracking = true
        }
        renderWizard()
    }

    /** Lock the lens at [diopters] (where autofocus settled, calibrated K, or one-shot Laser AF). */
    private fun lockFocus(diopters: Float) {
        applyFocusMode(AppSettings.FocusMode.LOCKED, lockDiopters = diopters, notify = false)
        if (!readiness.isCalibStep(wizard.step)) {
            wizard.completed(currentReadiness())
        }
    }

    private fun unlockFocus() {
        prefs().edit().putBoolean("manual_focus", false).apply()
        applyFocusMode(AppSettings.FocusMode.LIVE_LASER_AF, notify = true)
    }

    private fun ensureLaserOn() {
        if (laserEnabled()) return
        prefs().edit().putBoolean("laser_enabled", true).apply()
        applySettingsLive()
        updateLiveMeshButtons()
        renderButtons()
        syncLaserSwitchUi()
    }

    /** Start (a new session for the first start), pause or resume a Fusion or Laser-Only scan. */
    private fun toggleScan(laserOnly: Boolean = false) {
        val curVioDbg = vio
        Log.i(
            TAG,
            "toggleScan(laserOnly=$laserOnly): photoDir=${photoDir?.name} scanOpening=$scanOpening " +
                "scanOn=$scanOn recActive=${processor.recordingActive} userPaused=$userPausedScan " +
                "rangePaused=$rangePausedByApp tagMode=${tagTracker.mode} " +
                "vioInit=${curVioDbg?.initialized} vioWarm=${curVioDbg?.warmupDone} warmupAct=$warmupActive",
        )
        if (scanOpening) {
            Log.i(TAG, "toggleScan: ignored while scanOpening=true")
            return
        }
        if (photoDir != null && !userPausedScan && (scanOn || rangePausedByApp || processor.recordingActive)) {
            userPausedScan = true
            rangePausedByApp = false
            processor.recordingActive = false
            syncGpuClockLock()
            fusionStillSession?.let {
                it.paused = true
                it.onStillFailed()
            }
            if (splatSession == null) clearActiveSplatCapturePipeline()
            processor.command(Cmd.SCAN_STOP) { msg -> Log.i(TAG, "SCAN_STOP (pause) -> $msg") }
            renderWizard()
            return
        }
        // Clear any stale flags when starting a brand-new session (`photoDir == null`).
        if (photoDir == null) {
            userPausedScan = false
            rangePausedByApp = false
            processor.recordingActive = false
        }
        // Pure Tags-Only (Turntable) mode tracks 12 mm ArUco stickers without IMU / VIO warmup.
        // Hybrid VIO + Tags runs SuperVINS warmup AND fuses 12 mm tags alongside it.
        // Preserve any active 12 mm tag constellation if a Rough Mesh / 3D Box is already locked in it!
        val keepTagMap = processor.targetTracker.isLocked
        if (tagTracker.mode == TagTracker.Mode.TAGS_ONLY) {
            if (photoDir == null && !keepTagMap) tagTracker.reset()
            performScanStart(laserOnly = laserOnly)
            return
        }
        if (tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS && photoDir == null && !keepTagMap) {
            tagTracker.reset()
        }
        // every start needs the warm-up before the scan runs (re-create VIO if stopped after prior scan)
        val curVio = vio
        if (curVio == null || curVio.released) {
            pendingCaptureStep = if (laserOnly) Step.LASER_ONLY else Step.FUSION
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
            pendingCaptureStep = if (laserOnly) Step.LASER_ONLY else Step.FUSION
            pendingScanStart = true
            if (!curVio.tracking) toggleVioTracking() else startWarmup()
            status("Warm up first: hold still, then move gently")
            return
        }
        performScanStart(laserOnly = laserOnly)
    }

    private var scanStartGraceUntilMs = 0L

    /** Seamlessly switches an active Fusion session between Pass 1 (clean Splat photos) and Pass 2 (60 Hz laser fill) with zero VIO/Tag reset. */
    private fun switchFusionPass(next: FusionPass) {
        if (photoDir == null || fusionPass == next) return
        cancelPendingAutoBox(updateUi = false)
        val inf = info ?: return
        fusionPass = next
        userPausedScan = false
        rangePausedByApp = false
        if (next == FusionPass.LASER_FILL) {
            fusionStillSession?.let {
                it.paused = true
                it.onStillFailed()
            }
            if (splatSession == null) clearActiveSplatCapturePipeline()
            camera.clearLiveLaserFocus()
            camera.setStills(emptyList())
            processor.resetRangeGate()
            processor.liveLaserDriftMonitor.reset()
            scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
            syncSplatCameraMode()
            processor.recordingActive = true
            syncGpuClockLock()
            processor.command(Cmd.SCAN_START, if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null)
            status(
                if (laserEnabled()) "Pass 2/2: Turn laser ON and sweep gaps & edges (60 Hz capped AF)"
                else "Pass 2/2: Laser detection is OFF — tap Laser OFF pill to capture laser",
            )
        } else {
            if (scanOn) processor.command(Cmd.SCAN_STOP)
            usbLaserSwitch?.ensureOff()
            syncSplatCameraMode()
            val lucky = useLuckyFrameForSplat(inf)
            if (!lucky) {
                val sizes = selectedSplatStillSizes(inf)
                if (sizes.isNotEmpty()) camera.setStills(sizes)
            }
            if (splatLockPhotometryPref()) {
                camera.lockSplatPhotometry(
                    maxShutterNs = splatMaxShutterUsPref() * 1000L,
                    lockFocus = splatLockFocusPref(),
                ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
            }
            fusionStillSession?.let { fs ->
                fs.paused = false
                attachSplatCaptureHooks(fs, isFusionPass1 = true)
            }
            processor.recordingActive = true
            syncGpuClockLock()
            status("Pass 1/2: Turn laser OFF for clean HD Splat photos")
        }
        renderWizard()
    }

    private fun performScanStart(laserOnly: Boolean = false) {
        if (scanOpening) {
            Log.i(TAG, "performScanStart(laserOnly=$laserOnly): ignored while scanOpening=true")
            return
        }
        Log.i(TAG, "performScanStart(laserOnly=$laserOnly): photoDir=${photoDir?.name} infoReady=${info != null} stereoRig=${stereoRig != null}")
        if (liveMesh.active) stopLiveMesh()
        if (!laserOnly && photoDir == null) {
            // Fresh Fusion session always starts in Pass 1 (clean laser-free Splat photos).
            fusionPass = FusionPass.PHOTOS
            usbLaserSwitch?.ensureOff()
        }
        if (!expert && !captureBoard && engineSkipBoard != true) {
            engineSkipBoard = true
            processor.setSkipBoard(true)
        }
        lastCaptureKind = if (laserOnly) Step.LASER_ONLY else Step.FUSION
        scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
        cancelPendingAutoBox(updateUi = false)
        val inf = info ?: run {
            Log.w(TAG, "performScanStart: camera info is null, aborting")
            return
        }
        if (photoDir != null) {
            userPausedScan = false
            rangePausedByApp = false
            processor.recordingActive = true
            syncGpuClockLock()
            if (!laserOnly) {
                syncSplatCameraMode()
                if (fusionPass == FusionPass.PHOTOS) {
                    val lucky = useLuckyFrameForSplat(inf)
                    if (!lucky) {
                        val sizes = selectedSplatStillSizes(inf)
                        if (sizes.isNotEmpty()) camera.setStills(sizes)
                    }
                    if (splatLockPhotometryPref()) {
                        camera.lockSplatPhotometry(
                            maxShutterNs = splatMaxShutterUsPref() * 1000L,
                            lockFocus = splatLockFocusPref(),
                        ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
                    }
                    fusionStillSession?.let { fs ->
                        fs.paused = false
                        attachSplatCaptureHooks(fs, isFusionPass1 = true)
                    }
                } else {
                    camera.setStills(emptyList())
                    fusionStillSession?.paused = true
                    if (splatSession == null) clearActiveSplatCapturePipeline()
                }
            }
            if (laserOnly || fusionPass == FusionPass.LASER_FILL) {
                val scanArg = if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null
                processor.command(Cmd.SCAN_START, scanArg) { msg ->
                    Log.i(TAG, "SCAN_START(resume, arg=$scanArg) -> $msg")
                }
            } else if (scanOn) {
                processor.command(Cmd.SCAN_STOP)
            }
            renderWizard()
            return
        }
        val carriedPhotos = preScanPhotoSession?.takeIf { it.savedCount > 0 }
        val metaKind = if (carriedPhotos != null || !laserOnly) "fusion_hd_scan" else "laser_only_scan"
        // Reset the virtual-anchor & persistent point map on cold starts — EXCEPT when a
        // Rough Mesh / 3D Scan Box is locked OR the user ran a Pre-Scan VIO pass so every
        // memorized 3D landmark & keyframe carries seamlessly into the laser scan from Frame 1!
        val keepPreScan = VioRunner.shouldPreservePreScanMemory(
            targetBoxLocked = processor.targetTracker.isLocked,
            loopAnchorCount = vio?.loopAnchorCount ?: 0,
            preScanVioActive = preScanVioActive,
            hasPreScanPhotos = carriedPhotos != null,
        )
        if (!keepPreScan) {
            vio?.resetLoopMap()
            clearPreScanPhotos(deleteFiles = true)
            activeFusionPhotos = null
        } else {
            val v = vio
            Log.i(
                TAG,
                "Preserving pre-scan VIO context on $metaKind start: " +
                    "boxLocked=${processor.targetTracker.isLocked} " +
                    "kfs=${v?.loopAnchorCount ?: 0} loops=${v?.loopClosureCount ?: 0} " +
                    "preScanPhotos=${carriedPhotos?.savedCount ?: 0}",
            )
            // Keep staged Pre-Scan JPEGs intact on disk and detach the photo-capture hook before laser starts.
            if (carriedPhotos != null) {
                clearPreScanPhotos(deleteFiles = false)
                activeFusionPhotos = carriedPhotos
            } else {
                clearPreScanPhotos(deleteFiles = true)
                activeFusionPhotos = null
            }
            val phTag = if (carriedPhotos != null) " · ${carriedPhotos.savedCount} HD photos" else ""
            status("Starting scan (${v?.loopAnchorCount ?: 0} KFs$phTag)")
        }
        preScanVioActive = false
        processor.preScanVioActive = false
        syncSplatCameraMode()
        syncVioPointsAndPreScanUi()
        startPhotos(photos = false, fresh = true, imageEveryN = 0, metaKind = metaKind) {
            processor.resetRangeGate()
            processor.liveLaserDriftMonitor.reset()
            userPausedScan = false
            rangePausedByApp = false
            processor.recordingActive = true
            syncGpuClockLock()
            scanStartGraceUntilMs = android.os.SystemClock.elapsedRealtime() + 1500L
            if (stereoRig != null && stereoDepth.enabled) {
                if (!laserOnly) {
                    stereoDepth.resetSeedCloud()
                    processor.stereoAccumulateSeedCloud = true
                }
            }
            if (!laserOnly) {
                fusionPass = FusionPass.PHOTOS
                syncSplatCameraMode()
                val dir = photoDir
                val lucky = useLuckyFrameForSplat(inf)
                val stillSizes = if (lucky) emptyList() else selectedSplatStillSizes(inf)
                if (dir != null && (lucky || stillSizes.isNotEmpty())) {
                    val fs = SplatCaptureSession(dir, maxPhotos = splatMaxPhotosPref())
                    processor.targetTracker.anchor?.let { a -> fs.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
                    fusionStillSession = fs
                    if (!lucky && stillSizes.isNotEmpty()) camera.setStills(stillSizes)
                    if (splatLockPhotometryPref()) {
                        camera.lockSplatPhotometry(
                            maxShutterNs = splatMaxShutterUsPref() * 1000L,
                            lockFocus = splatLockFocusPref(),
                        ) { main.post { if (!isFinishing && !isDestroyed) renderWizard() } }
                    }
                    attachSplatCaptureHooks(fs, isFusionPass1 = true)
                    status("Pass 1/2: Turn laser OFF — capture clean 360° Splat photos")
                } else {
                    Log.w(TAG, "Fusion start: no supported JPEG still sizes for camera ${inf.id}")
                    Toast.makeText(this, "No high-res photo resolution available for Fusion Pass 1", Toast.LENGTH_LONG).show()
                    processor.recordingActive = false
                    endPhotos()
                    processor.command(Cmd.PHOTOS_STOP)
                    renderWizard()
                    return@startPhotos
                }
            }
            setFusionPreviewVisible(true, reset = true)
            if (laserOnly) {
                val scanArg = if (stereoRig != null && settings?.stereoLaserEnabled == true) "stereo" else null
                processor.command(Cmd.SCAN_START, scanArg) { msg ->
                    Log.i(TAG, "SCAN_START(fresh, arg=$scanArg) -> $msg")
                }
            }
            renderWizard()
        }
    }

    private fun attachFusionStillAutoCaptureHook() {
        fusionStillSession?.let { attachSplatCaptureHooks(it, isFusionPass1 = true) }
    }

    /** Close a Fusion session (the core stops the scan and writes its clouds) and copy it to Download. */
    private fun finishScan() {
        val dir = photoDir ?: return
        lastCaptureKind = Step.FUSION
        laserOnlyExportResult = null
        fusionReadyDir = null
        userPausedScan = false
        rangePausedByApp = false
        processor.recordingActive = false
        syncGpuClockLock()
        processor.stereoAccumulateSeedCloud = false
        val hasSeedCloud = stereoDepth.seedCloudSize() > 0
        val fs = fusionStillSession
        val camId = info?.id ?: "0"
        val savedFilesDir = filesDir
        val focusModelSnap = processor.focusIntrinsicsModel
        val stNow = settings ?: AppSettings.load(this)
        val useCnnPost = stNow.laserCnnPostProcess
        val usedBoardPlane = processor.usingCalibratedPlane
        val preserveScaleForBoardFree = !usedBoardPlane && (stereoRig?.hasProtectedBaseline == true)
        val activeMarkerMm = if (::tagTracker.isInitialized && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
        val activeTrackMode = if (::tagTracker.isInitialized) tagTracker.mode.prefValue else "off"
        val allowVioLoopPolish = (!::tagTracker.isInitialized || tagTracker.mode == TagTracker.Mode.OFF) &&
            stNow.vioLoopClosure
        val wideToVioTdShiftSec = if (vio?.stereoVioCamera != null) -(vio?.stereoUwMinusWideTdSec ?: 0.0) else 0.0
        val vioDeltas = if (allowVioLoopPolish) vio?.exportPoseGraphDeltas() else null
        val vioEvents = if (allowVioLoopPolish) vio?.exportLoopEventsJson() else null
        val vioDiag = if (allowVioLoopPolish) vio?.exportLoopDiagJson() else null
        val vioTrace = if (allowVioLoopPolish) vio?.exportLoopTraceBytes() else null
        val vioLoops = if (allowVioLoopPolish) (vio?.loopClosureCount ?: 0) else 0
        val vioAnchors = if (allowVioLoopPolish) (vio?.loopAnchorCount ?: 0) else 0
        val globalBaSnap = if (allowVioLoopPolish) (vio?.snapshotGlobalVisualBa() ?: 0L) else 0L
        // Fusion capture is finished — tear down VIO immediately so Done screen uses zero NPU/CPU/IMU.
        stopVioAfterFinishedScan()
        val recFlushed = endPhotos()
        processor.command(Cmd.PHOTOS_STOP) {
            Thread({
                try {
                    recFlushed?.let { runCatching { it.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
                    if (hasSeedCloud) {
                        runCatching { stereoDepth.exportSeedCloudPly(File(dir, "stereo_init.ply")) }
                    }
                    runCatching {
                        val fcFile = File(savedFilesDir, FocusIntrinsicsModel.FILE_NAME)
                        if (fcFile.isFile) fcFile.copyTo(File(dir, FocusIntrinsicsModel.FILE_NAME), overwrite = true)
                    }
                    if (fs != null && fs.savedCount > 0) {
                        val liveIntr = runCatching {
                            val f = File(savedFilesDir, "live_intrinsics.json")
                            if (f.isFile) f.readText() else null
                        }.getOrNull()
                        val camSpecs = buildSplatCameraSpecs(fs, liveIntr)
                        runCatching {
                            fs.writeManifest(
                                camId,
                                liveIntr,
                                mode = "fused",
                                markerSizeMm = activeMarkerMm,
                                trackingMode = activeTrackMode,
                                cameras = camSpecs,
                                focusModel = focusModelSnap,
                            )
                        }
                    }
                    // 1. Run full-res HTP NPU Laser CNN FIRST when enabled so both Upgrade #1 (Full-Scan
                    //    Laser Depth BA) and Upgrade #2 (Cross-Sweep Laser P2Pl) use specular-free stripes.
                    val cnnReport = if (useCnnPost && File(dir, LaserCnnPostProcessor.INPUT_IMG_DIR_NAME).isDirectory) {
                        runCatching {
                            LaserCnnPostProcessor.refineSession(applicationContext, dir) { done, total, backend ->
                                runOnUiThread {
                                    if (!isFinishing && !isDestroyed && exporting == dir) {
                                        copyNote = "Full-res CNN ($backend): $done / $total frames…"
                                        renderWizard()
                                    }
                                }
                            }
                        }.getOrNull()
                    } else null
                    // 2. Post-Scan HTP FP16 Global BA + Upgrade #1 (Full-Scan 640x480 Laser Depth Coupling).
                    val globalBaRes = if (globalBaSnap != 0L) {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed && exporting == dir) {
                                copyNote = "Running GPU FP32 896×672 6-DoF Global BA + Full-Scan Laser Depth…"
                                renderWizard()
                            }
                        }
                        VioRunner.solveGlobalVisualBaSnapshot(
                            globalBaSnap,
                            outBaPointsPlyPath = File(dir, "ba_object_points.ply").absolutePath,
                            sessionDirPath = dir.absolutePath,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            preferCnnLaser = useCnnPost,
                            preserveVisualScaleForLaser = preserveScaleForBoardFree,
                        )
                    } else null
                    val vioPolish = if (allowVioLoopPolish) {
                        runCatching {
                            VioLoopTrajectoryPolisher.polishSession(
                                dir, vioDeltas, vioLoops, vioAnchors, vioEvents, vioDiag, vioTrace,
                                wideToVioTdShiftSec = wideToVioTdShiftSec,
                                packedDeltas6DoF = globalBaRes?.deltas6DoF,
                                globalBaSummary = globalBaRes?.summary,
                                globalBaJson = globalBaRes?.jsonReport,
                            )
                        }.getOrNull()
                    } else null
                    // 3. Upgrade #2: 2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane 6-DoF Polish.
                    val p2plRes = if (allowVioLoopPolish && File(dir, "laser").isDirectory) {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed && exporting == dir) {
                                copyNote = "Running 2-stage cross-sweep laser P2Pl alignment…"
                                renderWizard()
                            }
                        }
                        VioRunner.refineLaserCrossSweepP2Pl(
                            sessionDirPath = dir.absolutePath,
                            preferCnnLaser = useCnnPost,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                        )
                    } else null
                    val p2plApplied = if (p2plRes != null) {
                        runCatching {
                            VioLoopTrajectoryPolisher.applyLaserP2PlDeltas(
                                dir,
                                packedDeltas6DoF = p2plRes.deltas6DoF,
                                wideToVioTdShiftSec = wideToVioTdShiftSec,
                                laserP2PlJson = p2plRes.jsonReport,
                                laserP2PlSummary = p2plRes.summary,
                            )
                        }.getOrDefault(false)
                    } else false
                    val extraNote = buildString {
                        if (vioPolish != null) append("\n").append(vioPolish.summary())
                        if (p2plApplied && !p2plRes?.summary.isNullOrBlank()) {
                            append("\n").append(p2plRes.summary)
                        }
                        if (cnnReport != null && cnnReport.processedFrames > 0) {
                            append("\nLaser CNN (${cnnReport.backend}): kept ${cnnReport.keptPoints}/${cnnReport.inputPoints} pts")
                        }
                    }
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            fusionReadyDir = dir
                            renderWizard()
                        }
                        exportSession(dir, extraNote)
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "finishScan background failure", t)
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            copyNote = getString(R.string.done_failed, t.message ?: t.javaClass.simpleName, dir.absolutePath)
                            renderWizard()
                        }
                        resumeViewfinderAfterBackgroundWork(dir)
                    }
                }
            }, "es-fusion-finish").start()
        }
        copied = null
        exporting = dir
        freezeViewfinderForBackgroundWork(dir)
        syncSplatCameraMode()
        copyNote = if (allowVioLoopPolish && vioLoops > 0) {
            "Applying $vioLoops VIO LightGlue loop closure(s) & saving session…"
        } else {
            getString(R.string.done_saving)
        }
        wizard.finished()
    }

    private fun vioLoopLabel(v: VioRunner, base: String): String {
        if (!v.loopClosureEnabled) return base
        val anchors = v.loopAnchorCount
        val loops = v.loopClosureCount
        return when {
            loops > 0 -> "$base · ${anchors}VA · ${loops} loop${if (loops == 1) "" else "s"}"
            anchors > 0 -> "$base · ${anchors}VA"
            else -> base
        }
    }

    /**
     * Close the unified Fusion session: migrates any clean 1920x1440 Pre-Scan photos into the
     * session directory, runs HTP NPU CNN + FP16 Global BA + Laser Depth + 2-Stage Cross-Sweep
     * Laser P2Pl across BOTH photos and laser sweeps, exports instant metric PLY + CloudView +
     * 0.5 mm STL, and enables 1-tap `Fuse & Mesh` when >= 3 Pre-Scan photos were captured.
     */
    private fun finishLaserOnlyScan() {
        val dir = photoDir ?: return
        lastCaptureKind = Step.FUSION
        laserOnlyExportResult = null
        fusionReadyDir = null
        userPausedScan = false
        rangePausedByApp = false
        processor.recordingActive = false
        syncGpuClockLock()
        val carriedPhotos = activeFusionPhotos
        activeFusionPhotos = null
        val camId = info?.id ?: "0"
        val savedFilesDir = filesDir
        val focusModelSnap = processor.focusIntrinsicsModel
        val activeMarkerMm = if (::tagTracker.isInitialized && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
        val activeTrackMode = if (::tagTracker.isInitialized) tagTracker.mode.prefValue else "off"
        val stNow = settings ?: AppSettings.load(this)
        val usedBoardPlane = processor.usingCalibratedPlane
        val preserveScaleForBoardFree = !usedBoardPlane && (stereoRig?.hasProtectedBaseline == true)
        val allowVioLoopPolish = (!::tagTracker.isInitialized || tagTracker.mode == TagTracker.Mode.OFF) &&
            stNow.vioLoopClosure
        val useLoopClosure = stNow.laserLoopClosure && allowVioLoopPolish
        val wideToVioTdShiftSec = if (vio?.stereoVioCamera != null) -(vio?.stereoUwMinusWideTdSec ?: 0.0) else 0.0
        val wideLongSideAtExport = analysisSize?.let { maxOf(it.width, it.height) } ?: stNow.maxLongSide
        val targetStlVoxelMm = stNow.resolvedLaserStlVoxelMm(wideLongSideAtExport)
        val useCnnPost = stNow.laserCnnPostProcess
        val usePostBaPlaneRefine = stNow.postBaPlaneRefine
        val vioDeltas = if (allowVioLoopPolish) vio?.exportPoseGraphDeltas() else null
        val vioEvents = if (allowVioLoopPolish) vio?.exportLoopEventsJson() else null
        val vioDiag = if (allowVioLoopPolish) vio?.exportLoopDiagJson() else null
        val vioTrace = if (allowVioLoopPolish) vio?.exportLoopTraceBytes() else null
        val vioLoops = if (allowVioLoopPolish) (vio?.loopClosureCount ?: 0) else 0
        val vioAnchors = if (allowVioLoopPolish) (vio?.loopAnchorCount ?: 0) else 0
        val globalBaSnap = if (allowVioLoopPolish) (vio?.snapshotGlobalVisualBa() ?: 0L) else 0L
        // Scan is finished — tear down VIO immediately to free NPU/CPU/IMU resources.
        stopVioAfterFinishedScan()
        val recFlushed = endPhotos()
        processor.command(Cmd.PHOTOS_STOP) {
            Thread({
                try {
                    recFlushed?.let { runCatching { it.await(8, java.util.concurrent.TimeUnit.SECONDS) } }
                    // Flush any last queued Pre-Scan Lucky-Frame JPEG encode before migrating files.
                    if (carriedPhotos != null) {
                        val luckyLatch = java.util.concurrent.CountDownLatch(1)
                        runCatching { splatLuckyExecutor.execute { luckyLatch.countDown() } }
                            .onFailure { luckyLatch.countDown() }
                        runCatching { luckyLatch.await(4, java.util.concurrent.TimeUnit.SECONDS) }
                    }
                    runCatching {
                        val fcFile = File(savedFilesDir, FocusIntrinsicsModel.FILE_NAME)
                        if (fcFile.isFile) fcFile.copyTo(File(dir, FocusIntrinsicsModel.FILE_NAME), overwrite = true)
                    }
                    val migratedPhotoCount = if (carriedPhotos != null && carriedPhotos.savedCount > 0) {
                        val liveIntr = runCatching {
                            val f = File(savedFilesDir, "live_intrinsics.json")
                            if (f.isFile) f.readText() else null
                        }.getOrNull()
                        val camSpecs = buildSplatCameraSpecs(carriedPhotos, liveIntr)
                        runCatching {
                            carriedPhotos.migratePhotosAndWriteManifest(
                                targetDir = dir,
                                cameraId = camId,
                                calibratedIntrinsicsJson = liveIntr,
                                mode = "fused",
                                markerSizeMm = activeMarkerMm,
                                trackingMode = activeTrackMode,
                                cameras = camSpecs,
                                focusModel = focusModelSnap,
                            )
                            carriedPhotos.savedCount
                        }.getOrDefault(0)
                    } else {
                        carriedPhotos?.let { runCatching { it.sessionDir.deleteRecursively() } }
                        0
                    }
                    // 1. Run full-res HTP NPU Laser CNN FIRST when enabled so both Upgrade #1 (Full-Scan
                    //    Laser Depth BA) and Upgrade #2 (Cross-Sweep Laser P2Pl) use specular-free stripes.
                    val preCnnReport = if (useCnnPost && File(dir, LaserCnnPostProcessor.INPUT_IMG_DIR_NAME).isDirectory) {
                        runCatching {
                            LaserCnnPostProcessor.refineSession(applicationContext, dir) { done, total, backend ->
                                runOnUiThread {
                                    if (!isFinishing && !isDestroyed && exporting == dir) {
                                        copyNote = "Full-res CNN ($backend): $done / $total frames…"
                                        renderWizard()
                                    }
                                }
                            }
                        }.getOrNull()
                    } else null
                    // 2. Post-Scan GPU FP32 896x672 Global BA + Upgrade #1 (Full-Scan 640x480 Laser Depth Coupling).
                    val globalBaRes = if (globalBaSnap != 0L) {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed && exporting == dir) {
                                copyNote = "Running GPU FP32 896×672 6-DoF Global BA + Full-Scan Laser Depth…"
                                renderWizard()
                            }
                        }
                        VioRunner.solveGlobalVisualBaSnapshot(
                            globalBaSnap,
                            outBaPointsPlyPath = File(dir, "ba_object_points.ply").absolutePath,
                            sessionDirPath = dir.absolutePath,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            preferCnnLaser = useCnnPost,
                            preserveVisualScaleForLaser = preserveScaleForBoardFree,
                        )
                    } else null
                    val vioPolish = if (allowVioLoopPolish) {
                        runCatching {
                            VioLoopTrajectoryPolisher.polishSession(
                                dir, vioDeltas, vioLoops, vioAnchors, vioEvents, vioDiag, vioTrace,
                                wideToVioTdShiftSec = wideToVioTdShiftSec,
                                packedDeltas6DoF = globalBaRes?.deltas6DoF,
                                globalBaSummary = globalBaRes?.summary,
                                globalBaJson = globalBaRes?.jsonReport,
                            )
                        }.getOrNull()
                    } else null
                    val globalBaOk = (globalBaRes?.accepted == true) || (vioPolish?.usedGlobal6DoFBa == true)
                    // 2b. Session-only Post-BA 3-DoF rigid laser plane refinement BEFORE Cross-Sweep P2Pl
                    //     so any small rig/diode shift is removed cleanly before P2Pl optimizes camera poses!
                    val postBaPlaneRef = if (usePostBaPlaneRefine && globalBaOk && File(dir, "laser").isDirectory) {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed && exporting == dir) {
                                copyNote = "Refining 3-DoF laser plane (session-only)…"
                                renderWizard()
                            }
                        }
                        runCatching {
                            LaserOnlyExporter.refineSessionLaserPlanePostBa(dir, preferCnnLaser = useCnnPost)
                        }.getOrNull()
                    } else null
                    // Post-BA 3-DoF laser plane refinement is strictly session-only: the unlocked-Z
                    // phone mount shifts slightly on each seating, and the completion toast explicitly
                    // promises "(saved calibration unchanged)". Only the user's explicit "Save Plane"
                    // / "Fit & Save" action in Calibrate may write auto_laser_plane.json to disk.
                    val overridePlane4 = postBaPlaneRef?.refinedPlane?.let {
                        doubleArrayOf(it.nx, it.ny, it.nz, it.dMm)
                    }
                    // 3. Upgrade #2: 2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane 6-DoF Polish.
                    val p2plRes = if (allowVioLoopPolish && File(dir, "laser").isDirectory) {
                        runOnUiThread {
                            if (!isFinishing && !isDestroyed && exporting == dir) {
                                copyNote = "Running 2-stage cross-sweep laser P2Pl alignment…"
                                renderWizard()
                            }
                        }
                        VioRunner.refineLaserCrossSweepP2Pl(
                            sessionDirPath = dir.absolutePath,
                            preferCnnLaser = useCnnPost,
                            wideToVioTdShiftSec = wideToVioTdShiftSec,
                            overridePlane4 = overridePlane4,
                        )
                    } else null
                    val p2plApplied = if (p2plRes != null) {
                        runCatching {
                            VioLoopTrajectoryPolisher.applyLaserP2PlDeltas(
                                dir,
                                packedDeltas6DoF = p2plRes.deltas6DoF,
                                wideToVioTdShiftSec = wideToVioTdShiftSec,
                                laserP2PlJson = p2plRes.jsonReport,
                                laserP2PlSummary = p2plRes.summary,
                            )
                        }.getOrDefault(false)
                    } else false
                    // Never stack legacy 1D-stripe Kotlin ICP on top of 6-DoF Global BA or 2-Stage Cross-Sweep P2Pl.
                    val runLaserIcpLoop = useLoopClosure &&
                        !globalBaOk &&
                        !p2plApplied &&
                        (vioPolish?.loopCount ?: 0) == 0 &&
                        vioLoops == 0
                    val res = runCatching {
                        LaserOnlyExporter.export(
                            dir,
                            filesDir,
                            preferredVoxelMm = targetStlVoxelMm,
                            loopClosureEnabled = runLaserIcpLoop,
                            context = applicationContext,
                            cnnPostProcessEnabled = useCnnPost && preCnnReport == null,
                            planeRefinementEnabled = usePostBaPlaneRefine && globalBaOk && (postBaPlaneRef != null || !p2plApplied),
                            usingBoardCalibratedPlane = usedBoardPlane,
                            globalBaAccepted = globalBaOk,
                            generateStl = false,
                            preRefinedPlane = postBaPlaneRef,
                            onStatus = { msg ->
                                runOnUiThread {
                                    if (!isFinishing && !isDestroyed && exporting == dir) {
                                        copyNote = msg
                                        renderWizard()
                                    }
                                }
                            },
                        )
                    }
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            res.onSuccess { out ->
                                doneProcessingActive = false
                                doneProcessingFailed = false
                                laserOnlyExportResult = out
                                if (migratedPhotoCount >= 3) {
                                    fusionReadyDir = dir
                                }
                                if (kotlin.math.abs(out.planeBaselineDeltaMm) > 1.5) {
                                    Toast.makeText(
                                        this,
                                        "Laser plane adjusted %+.1f mm for export (saved calibration unchanged)".format(
                                            Locale.US,
                                            out.planeBaselineDeltaMm,
                                        ),
                                        Toast.LENGTH_LONG,
                                    ).show()
                                }
                                val photoPart = if (migratedPhotoCount > 0) " + $migratedPhotoCount HD photos" else ""
                                val vioLoopNote = vioPolish?.let { "\n${it.summary()}" } ?: ""
                                val p2plNote = if (p2plApplied && !p2plRes?.summary.isNullOrBlank()) "\n${p2plRes.summary}" else ""
                                val cnnNote = (preCnnReport?.summary() ?: out.cnnSummary)?.let { "\n$it" } ?: ""
                                val planeNote = out.planeRefinedSummary?.let { "\n$it" } ?: ""
                                val loopNote = out.loopClosureSummary?.let { "\n$it" } ?: ""
                                val cleanNote = out.reflectionCleanSummary?.let { "\n$it" } ?: ""
                                copyNote = "Fusion scan ready: ${out.points} pts from ${out.frames} sweeps$photoPart (${out.poseSource}).$vioLoopNote$p2plNote$cnnNote$planeNote$loopNote$cleanNote"
                                renderWizard()
                            }.onFailure { err ->
                                doneProcessingActive = false
                                doneProcessingFailed = true
                                if (migratedPhotoCount >= 3) {
                                    fusionReadyDir = dir
                                }
                                copyNote = "Fusion export failed: ${err.message ?: err.javaClass.simpleName}"
                                renderWizard()
                            }
                        }
                        resumeViewfinderAfterBackgroundWork(dir)
                    }
                } catch (t: Throwable) {
                    Log.e(TAG, "finishLaserOnlyScan background failure", t)
                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == dir) {
                            doneProcessingActive = false
                            doneProcessingFailed = true
                            copyNote = "Laser-only export failed: ${t.message ?: t.javaClass.simpleName}"
                            renderWizard()
                        }
                        resumeViewfinderAfterBackgroundWork(dir)
                    }
                }
            }, "es-laser-finish").start()
        }
        copied = null
        exporting = dir
        doneProcessingActive = true
        doneProcessingFailed = false
        doneHapticFiredForDir = null
        freezeViewfinderForBackgroundWork(dir)
        syncSplatCameraMode()
        copyNote = when {
            useCnnPost && useLoopClosure -> "Running NPU CNN stripe segmentation, loop closure & building cloud…"
            useCnnPost -> "Running NPU CNN stripe segmentation & building cloud…"
            useLoopClosure -> "Closing laser loops and building metric cloud…"
            else -> "Building metric point cloud…"
        }
        wizard.finished()
    }

    // ── High-resolution Splat-Only capture ───────────────────────────────────

    private fun toggleSplatCapture() {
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

    private fun splatStillResolutionPref(): String =
        prefs().getString("splat_still_resolution", "lucky") ?: "lucky"

    private fun splatMaxPhotosPref(): Int =
        prefs().getInt("splat_max_photos", SplatCaptureSession.DEFAULT_MAX_PHOTOS).coerceIn(40, 300)

    private fun splatLockPhotometryPref(): Boolean =
        prefs().getBoolean("splat_lock_photometry", true)

    private fun splatMaxShutterUsPref(): Long =
        prefs().getLong("splat_max_shutter_us", CameraController.DEFAULT_SPLAT_MAX_SHUTTER_NS / 1000L)

    private fun splatLockFocusPref(): Boolean =
        prefs().getBoolean("splat_lock_focus", false)

    private fun splatSpacingDegPref(): Double =
        prefs().getFloat("splat_spacing_deg", SplatCaptureSession.DEFAULT_MIN_ROT_DEG.toFloat())
            .toDouble()
            .coerceIn(6.0, 20.0)

    /**
     * True when Splat Capture v2 should extract sharp "Lucky Frames" directly from the 60 Hz Wide
     * YUV stream (zero session rebuild, zero HDR shifts, zero shutter lag). Automatically falls
     * back to HD JPEG stills if the user picked a resolution above the active analysis stream.
     */
    private fun useLuckyFrameForSplat(inf: CameraInfo?): Boolean {
        val pref = splatStillResolutionPref()
        if (pref != "lucky") return false
        val sz = analysisSize ?: inf?.analysisSizes?.firstOrNull() ?: return false
        return maxOf(sz.width, sz.height) >= 1280
    }

    private fun selectedSplatStillSizes(inf: CameraInfo): List<android.util.Size> {
        val pref = splatStillResolutionPref()
        val key = if (pref == "lucky") "auto" else pref
        return CameraController.pickSplatStillSizes(inf, maxLongSide = 2048, preferredKey = key)
    }

    private fun wideFocalPxForWidth(widthPx: Int): Double {
        val g = info?.guess
        if (g != null && g.width > 10.0 && g.fx > 10.0 && widthPx > 0) {
            return g.fx * (widthPx.toDouble() / g.width)
        }
        return widthPx.coerceAtLeast(640) * 0.72
    }

    private fun estimateSplatTargetDepthM(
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

    private fun clearActiveSplatCapturePipeline() {
        splatLuckyBurst.cancel()
        splatPendingManualStill.set(false)
        processor.splatAutoCaptureHook = null
        processor.splatLiveImageHook = null
        b.overlay.splatDomeGuide = null
        camera.clearSplatPhotometryLock()
    }

    private fun remeterActiveSplatPhotometry() {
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
    private fun showSplatCaptureSetupDialog() {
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
                AlertDialog.Builder(this@MainActivity)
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

    private fun startSplatCapture() {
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
        )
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
                    "kfs=${v?.loopAnchorCount ?: 0} loops=${v?.loopClosureCount ?: 0}",
            )
        }
        preScanVioActive = false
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

    private fun attachSplatCaptureHooks(session: SplatCaptureSession, isFusionPass1: Boolean) {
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

    private fun encodeAndRecordLuckyFrame(session: SplatCaptureSession, frame: SplatLuckyBurst.SelectedFrame) {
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

    private fun triggerManualSplatSnap(session: SplatCaptureSession) {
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

    private fun snapSplatPhoto() {
        val s = splatSession ?: return
        triggerManualSplatSnap(s)
    }

    private fun finishSplatScan() {
        val s = splatSession ?: return
        splatSession = null
        clearActiveSplatCapturePipeline()
        processor.stereoAccumulateSeedCloud = false
        setFusionPreviewVisible(false)
        syncMinimapPreview()
        camera.setStills(emptyList())

        val camId = info?.id ?: "0"
        val stNow = settings ?: AppSettings.load(this)
        val activeMarkerMm = if (::tagTracker.isInitialized && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
        val activeTrackMode = if (::tagTracker.isInitialized) tagTracker.mode.prefValue else "off"
        val allowVioLoopPolish = (!::tagTracker.isInitialized || tagTracker.mode == TagTracker.Mode.OFF) &&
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
        doneHapticFiredForDir = null
        splatFinishedDir = null
        splatFinishedCount = s.savedCount
        splatFinishedResolution = if (s.lastWidth > 0) "${s.lastWidth}×${s.lastHeight}" else "high-res"
        freezeViewfinderForBackgroundWork(s.sessionDir)
        copyNote = if (allowVioLoopPolish && globalBaSnap != 0L) {
            "Running RaCo-C 6-DoF Global BA & saving Splat session…"
        } else if (allowVioLoopPolish && vioLoops > 0) {
            "Applying $vioLoops VIO LightGlue loop closure(s) & saving Splat session…"
        } else {
            "Saving Splat session (${s.savedCount} photos)…"
        }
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

                    val globalBaRes = if (globalBaSnap != 0L) {
                        VioRunner.solveGlobalVisualBaSnapshot(
                            globalBaSnap,
                            outBaPointsPlyPath = File(s.sessionDir, "ba_object_points.ply").absolutePath,
                        )
                    } else null
                    val vioPolish = if (allowVioLoopPolish) {
                        runCatching {
                            VioLoopTrajectoryPolisher.polishSession(
                                s.sessionDir, vioDeltas, vioLoops, vioAnchors, vioEvents, vioDiag, vioTrace,
                                wideToVioTdShiftSec = wideToVioTdShiftSec,
                                packedDeltas6DoF = globalBaRes?.deltas6DoF,
                                globalBaSummary = globalBaRes?.summary,
                                globalBaJson = globalBaRes?.jsonReport,
                            )
                        }.getOrNull()
                    } else null

                    val finalCount = s.savedCount
                    val finalResolution = if (s.lastWidth > 0) "${s.lastWidth}×${s.lastHeight}" else "high-res"
                    val stereoSummary = buildString {
                        if (s.secondarySavedCount > 0 && rigBaselineMm != null) {
                            append(" (${s.primarySavedCount} Wide + ${s.secondarySavedCount} Ultrawide stereo rig pairs · %.1f mm baseline)".format(
                                Locale.US, rigBaselineMm,
                            ))
                        }
                        val domeCov = s.dome.coveredCount()
                        if (domeCov > 0) append(" · Dome $domeCov/${SplatDomeTracker.TOTAL_CELLS}")
                        if (s.rejectedBlurryCount > 0) append(" · ${s.rejectedBlurryCount} blurry skipped")
                        if (s.stereoMaskCount > 0) append(" · ${s.stereoMaskCount} instant stereo masks")
                        if (seedPts > 0) append(" · ${seedPts} metric seed pts")
                        if (vioPolish != null) append("\n${vioPolish.summary()}")
                    }
                    val finalNote = "Saved $finalCount high-res photos ($finalResolution)$stereoSummary in ${s.sessionDir.name}.\n" +
                        "Tap Train Splat to mask, reconstruct, and train Cross3DGS."

                    runOnUiThread {
                        if (!isFinishing && !isDestroyed && exporting == s.sessionDir) {
                            doneProcessingActive = false
                            doneProcessingFailed = false
                            splatFinishedDir = s.sessionDir
                            splatFinishedCount = finalCount
                            splatFinishedResolution = finalResolution
                            copyNote = finalNote
                            renderWizard()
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
    private fun buildSplatCameraSpecs(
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

    private fun discardSplatScan() {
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

    private fun exportSplatSessionToPc(dir: File) {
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

    private fun saveAndShareStl(stlPath: String) = Thread {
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

    private fun openCloudView(splatName: String) {
        val intent = Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.LaserCloudViewerActivity")
            .putExtra("file", splatName)
        runCatching { startActivity(intent) }.onFailure { e ->
            Toast.makeText(this, "Could not open CloudView: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun discardScan() {
        AlertDialog.Builder(this)
            .setTitle(R.string.discard_title)
            .setMessage(R.string.discard_body)
            .setPositiveButton(R.string.act_discard) { _, _ ->
                val dir = photoDir
                Log.i(TAG, "discardScan: discarding ${dir?.name}")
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

    private fun newScan() {
        processor.command(Cmd.CLOUD_CLEAR)
        copied = null
        exporting = null
        doneProcessingActive = false
        doneProcessingFailed = false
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

    private fun exportSession(dir: File, extraNote: String = "") = Thread {
        val res = runCatching { SessionExport.copyToDownloads(this, dir) }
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

    private fun savedText(c: SessionExport.Copied): String {
        val parts = listOfNotNull(
            SessionExport.SCAN_PLY.takeIf { it in c.names },
            "laser.ply".takeIf { it in c.names },
            if (c.photos > 0) resources.getQuantityString(R.plurals.photos, c.photos, c.photos) else null,
            "session.json".takeIf { it in c.names },
        )
        return getString(R.string.done_body, c.relativeDir, parts.joinToString(", "), c.files)
    }

    /** The core closed the session mid-scan; its files go to Download now, with a note. */
    private fun exportClosed(dir: File, waitLatch: java.util.concurrent.CountDownLatch? = null) = Thread {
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
    private fun offerPending() {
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

    private fun copyPending(dirs: List<File>) = Thread {
        val ok = dirs.count { runCatching { SessionExport.copyToDownloads(this, it) }.onFailure { e -> Log.w(TAG, "copy ${it.name}", e) }.isSuccess }
        runOnUiThread { Toast.makeText(this, getString(R.string.pending_saved, ok), Toast.LENGTH_LONG).show() }
    }.start()

    private fun sharePly(uri: Uri) {
        val send = Intent(Intent.ACTION_SEND)
            .setType(PLY_MIME)
            .putExtra(Intent.EXTRA_STREAM, uri)
            .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        startActivity(Intent.createChooser(send, getString(R.string.share_scan)))
    }

    /** Hands the finished laser/fusion or high-res splat session to SplatProto for BA, MVS fusion, STL & 3DGS. */
    private fun postProcessSession(dir: File, splatOnly: Boolean = false) {
        val intent = Intent().setClassName(packageName, "com.tomppi.splatproto.PipelineActivity")
            .putExtra("com.tomppi.splatproto.EASYSCAN_SESSION", dir.absolutePath)
            .putExtra("com.tomppi.splatproto.SPLAT_ONLY", splatOnly)
        val savedMarkerMm = readSessionMarkerMm(dir)
        val markerMm = when {
            savedMarkerMm > 0.0 -> savedMarkerMm.roundToInt()
            ::tagTracker.isInitialized && tagTracker.enabled -> tagTracker.tagSizeMm.roundToInt()
            else -> 0
        }
        if (markerMm > 0) {
            intent.putExtra("com.tomppi.splatproto.MARKER_SIZE_MM", markerMm)
        }
        runCatching { startActivity(intent) }.onFailure { e ->
            Toast.makeText(this, "Post-process unavailable: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun readSessionMarkerMm(dir: File): Double {
        for (name in listOf("splat_session.json", "meta.json")) {
            val f = File(dir, name)
            if (!f.isFile) continue
            val v = runCatching { JSONObject(f.readText()).optDouble("marker_size_mm", 0.0) }.getOrDefault(0.0)
            if (v.isFinite() && v > 0.0) return v
        }
        return 0.0
    }

    private fun tagStatusSummary(): String {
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
    private fun showTagModeDialog() {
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
            if (cur != TagTracker.Mode.OFF && (autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy)) {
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
            if (cur != TagTracker.Mode.VIO_PLUS_TAGS && (autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy)) {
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
            if (cur != TagTracker.Mode.TAGS_ONLY && (autoBoxStage != AutoBoxStage.IDLE || autoBoxView1 != null || autoBoxBusy)) {
                cancelPendingAutoBox(updateUi = false)
            }
            preScanVioActive = false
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
                AppSettings.saveLaserLoopClosure(this@MainActivity, next)
                settings = AppSettings.load(this@MainActivity)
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
    private fun shareScan(file: File) = Thread {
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
    private fun startPhotos(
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

    private fun stopPhotos() {
        processor.command(Cmd.PHOTOS_STOP) { msg ->
            renderStatus()
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
        }
        endPhotos()
    }

    /** Forget the session on this side and give the camera its still stream back. */
    private fun endPhotos(): java.util.concurrent.CountDownLatch? {
        Log.i(TAG, "endPhotos(dir=${photoDir?.name}, recActive=${processor.recordingActive}, scanOn=$scanOn)")
        userPausedScan = false
        rangePausedByApp = false
        scanOpening = false
        processor.recordingActive = false
        syncGpuClockLock()
        processor.stereoAccumulateSeedCloud = false
        val recFlushed = stopHybridRecorder()
        fusionStillSession = null
        fusionPass = FusionPass.PHOTOS
        if (splatSession == null) clearActiveSplatCapturePipeline()
        setFusionPreviewVisible(false)
        photoDir = null
        camera.setStills(emptyList())
        syncSplatCameraMode()
        syncMinimapPreview()
        renderButtons()
        return recFlushed
    }

    /** Record the scanner's IMU, VIO and laser streams into the same session as its photographs. */
    private fun startHybridRecorder(dir: File, imageEveryN: Int = 3, metaKind: String? = null) {
        stopHybridRecorder()
        val stNow = settings ?: AppSettings.load(this)
        val kind = metaKind ?: if (imageEveryN == 0) "laser_only_scan" else "hybrid_scan"
        val activeMarkerMm = if (::tagTracker.isInitialized && tagTracker.enabled) tagTracker.tagSizeMm else 0.0
        val activeTrackMode = if (::tagTracker.isInitialized) tagTracker.mode.prefValue else "off"
        val metaObj = JSONObject()
            .put("kind", kind)
            .put("recorded_by", "easyscanner")
            .put("session", dir.name)
            .put("tracking_mode", activeTrackMode)
            .put("laser_color", stNow.laserColor)
            .put("live_cnn", false)
            .put("cnn_post_process", stNow.laserCnnPostProcess)
        if (activeMarkerMm > 0.0) metaObj.put("marker_size_mm", activeMarkerMm)
        if (processor.refFocusDiopters.isFinite() && processor.refFocusDiopters > 0.05f) {
            metaObj.put("ref_focus_d", processor.refFocusDiopters.toDouble())
        }
        if (processor.wideFocalLengthMm.isFinite() && processor.wideFocalLengthMm > 1.0f) {
            metaObj.put("focal_length_mm", processor.wideFocalLengthMm.toDouble())
        }
        val meta = metaObj.toString(2)
        // Record full-resolution (up to 960x720) laser JPEGs whenever post-processing CNN is enabled.
        val laserImgEveryN = if (stNow.laserCnnPostProcess) 1 else 0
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
     * Asynchronously saves the locked 3D scan box (`scan_box.json`) and visual-hull rough mesh
     * (`rough_mesh.ply`) into a newly started Fusion, Laser-Only, or Splat session directory
     * (Plug-in #3c) without blocking the UI thread.
     */
    private fun persistScanRoiAsync(dir: File) {
        if (!processor.targetTracker.isLocked) return
        val rm = processor.targetTracker.roughMesh
        val anchor = processor.targetTracker.anchor ?: rm?.anchor
        if (anchor == null && rm == null) return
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
    private fun writeHybridManifest(dir: File, kind: String = "hybrid_scan") {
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
                ::tagTracker.isInitialized && tagTracker.mode == TagTracker.Mode.TAGS_ONLY -> "tags_only"
                ::tagTracker.isInitialized && tagTracker.mode == TagTracker.Mode.VIO_PLUS_TAGS -> "vio_tags"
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

    private fun stopHybridRecorder(): java.util.concurrent.CountDownLatch? {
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

    /**
     * Coordinates freezing the live viewfinder during post-capture background export and resuming
     * it once processing completes (or on New Scan), without opening the camera while paused.
     */
    internal class ViewfinderFreezeGate {
        var activityResumed: Boolean = false
            private set
        var frozenForDir: File? = null
            private set

        val isFrozen: Boolean get() = frozenForDir != null

        fun onResume(): Boolean {
            activityResumed = true
            return frozenForDir == null
        }

        fun onPause() {
            activityResumed = false
        }

        fun freezeFor(dir: File) {
            frozenForDir = dir
        }

        /**
         * Releases the freeze for [dir] (or unconditionally when [dir] is null, e.g. New Scan).
         * Returns true iff the viewfinder was frozen and the activity is resumed so the camera
         * should reopen immediately.
         */
        fun resumeAfter(dir: File? = null): Boolean {
            if (dir != null && frozenForDir != dir) return false
            val wasFrozen = frozenForDir != null
            frozenForDir = null
            return wasFrozen && activityResumed
        }

        fun canStartCamera(): Boolean = activityResumed && frozenForDir == null
    }

    /** Delivered frame rate from sensor timestamps (smoothed). */
    private class FpsMeter {
        @Volatile var fps = 0.0
            private set
        private var last = 0L

        fun tick(ts: Long) {
            if (last != 0L && ts > last) {
                val inst = 1e9 / (ts - last)
                fps = if (fps == 0.0) inst else fps * 0.9 + inst * 0.1
            }
            last = ts
        }
    }

    private companion object {
        const val VIEWFINDER_FROZEN_HUD = "Viewfinder paused — processing scan in background…"
        const val EXTRA_CALIB_CAPTURE = "calib_capture"
        const val EXTRA_VIO_TUNE = "vio_tune"
        const val EXTRA_ZUPT_CALIB = "zupt_calib"
        const val EXTRA_IMU_TRUST_CALIB = "imu_trust_calib"
        const val EXTRA_SPLAT_BENCH_FILE = "splat_bench_file"
        const val EXTRA_FOCUS_CURVE_CALIB = "focus_curve_calib"
        const val EXTRA_FULL_RIG_CALIB = "full_rig_calib"
        const val FOCUS_CURVE_KALIBR_BAK = "live_intrinsics.kalibr_bak"
        const val CALIB_SESSION_RESTORE_FILE = "calib_session_restore.json"
        const val PREF_DUAL_CAM_PREVIEW = "dual_cam_preview"
        const val PREF_HUD_COMPACT = "hud_compact"
        const val PREF_GPU_MAX_LOCK = "gpu_max_clock_lock"
        const val PREF_AR_SCAN_OVERLAY = "ar_scan_overlay_enabled"

        const val TAG = "EasyScanner"
        const val HUD_PERIOD_MS = 100L
        const val VIO_WARMUP_SETTLE_MS = 10_000L
        /** Focus band for the working-distance HUD, as a fraction of the focus distance. */
        const val NEAR_RATIO = 0.78
        const val FAR_RATIO = 1.28
        /** No registered PLY type; a generic one keeps MediaStore from renaming the file. */
        const val PLY_MIME = "application/octet-stream"
        val STEPS = listOf(Step.CALIBRATE, Step.FUSION, Step.SPLAT)
        val DONE_COLOR = Color.rgb(120, 200, 140)
        val TODO_COLOR = Color.rgb(140, 140, 150)
    }
}
