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

    internal enum class Mode { VIEW, CAMERA, LASER, SCAN }

    /** One button of the guided panel. */
    internal class Act(val label: String, val enabled: Boolean = true, val run: () -> Unit)

    internal lateinit var b: ActivityMainBinding
    internal lateinit var mgr: CameraManager
    internal lateinit var processor: FrameProcessor
    internal lateinit var camera: CameraController
    internal val main = Handler(Looper.getMainLooper())

    @Volatile internal var info: CameraInfo? = null
    /** Active Wide + Ultrawide logical multi-camera rig when enabled in Settings. */
    @Volatile internal var stereoRig: StereoCameraRig? = null
    internal val stereoDepth = StereoDepthEngine()
    internal var stereoStatusText: String = ""
    /** Lightweight live color UW preview renderer (active only when Dual Cam toggle is ON). */
    internal val uwPreviewRenderer = UwLivePreviewRenderer()
    internal var dualCamEnabled = false
    internal var torchEnabled = false
    internal var stereoUwYuvActive = false
    internal var hudCompact = false
    internal var autoCompactedHudForDual = false
    internal var lastUwPreviewStats: UwLivePreviewRenderer.FrameStats? = null
    internal var lastUwBorderColor = 0
    /** Best-effort root KGSL GPU max-MHz clock locker (auto-acquired on resume, restored on pause/destroy). */
    internal val gpuClockLocker = RootGpuClockLocker { snap ->
        main.post {
            if (!isFinishing && !isDestroyed && ::b.isInitialized) {
                syncGpuClockButtonUi(snap)
            }
        }
    }
    internal var gpuMaxLockEnabled = true
    /** Analysis stream size chosen for this camera session (manifest metadata). */
    internal var analysisSize: android.util.Size? = null
    @Volatile internal var governor: ResolutionGovernor? = null
    internal var settings: AppSettings? = null
    internal var mode = Mode.VIEW
    internal var messages = JSONObject()
    /** Focus the saved camera calibration was taken at, diopters (NaN = unknown). */
    internal var kFocusDiopters = Double.NaN
    /** The working-distance guard paused the scan; resume automatically when back in range. */
    internal var rangePausedByApp = false
    /** Explicit manual/lifecycle pause flag so updateRangeHud never auto-resumes a paused scan. */
    internal var userPausedScan = false
    internal var lastRangeCmdMs = 0L
    internal val fps = FpsMeter()
    internal val hudPending = AtomicBoolean(false)

    // last header values the buttons depend on (UI thread)
    internal var calibActive = false
    internal var planeActive = false
    internal var scanOn = false

    /** The open photo session's directory (set on the UI thread, read on the still thread). */
    @Volatile internal var photoDir: File? = null
    /** True while an async `Cmd.PHOTOS_START` open is in flight (prevents double-tap start races). */
    internal var scanOpening = false
    /**
     * The serial this side gave its photo session. The core echoes the serial
     * of the last session it opened, so "off" with OUR serial means the core
     * closed it, and results from before the session started are told apart.
     */
    internal var photoSerial = 0

    internal val wizard = Wizard()
    internal var readiness = Readiness(boardConfirmed = true, focusLocked = true, calibrated = true, planeReady = true)
    internal val stepViews = ArrayList<TextView>()
    internal var acts: List<Act?> = emptyList()
    /** The last copy to Download, for the Saved step, and the session it is of. */
    internal var copied: SessionExport.Copied? = null
    internal var exporting: File? = null
    internal var copyNote = ""
    /** Which capture tab produced the current Step.DONE result. */
    internal var lastCaptureKind: Step = Step.FUSION
    /** Active high-res Splat-only capture session (null when idle). */
    @Volatile internal var splatSession: SplatCaptureSession? = null
    /** Active simultaneous high-res still session running alongside 30 Hz laser in Fusion mode. */
    internal enum class FusionPass { PHOTOS, LASER_FILL }

    @Volatile internal var fusionStillSession: SplatCaptureSession? = null
    @Volatile internal var fusionPass: FusionPass = FusionPass.PHOTOS
    /** Clean 1920x1440 Lucky-Frame photos captured automatically during Pre-Scan VIO (laser OFF). */
    @Volatile internal var preScanPhotoSession: SplatCaptureSession? = null
    /** Elapsed-realtime timestamp when Pre-Scan photo capture started (350 ms settle for USB laser OFF). */
    @Volatile internal var preScanPhotoStartMs: Long = 0L
    /** Staged Pre-Scan photos carried into the active Fusion laser sweep until finish/discard. */
    @Volatile internal var activeFusionPhotos: SplatCaptureSession? = null
    internal var splatFinishedDir: File? = null
    internal var splatFinishedCount = 0
    internal var splatFinishedResolution = ""
    /** Result of direct Laser-Only PLY + STL export for Step.DONE actions. */
    internal var laserOnlyExportResult: LaserOnlyExporter.Result? = null
    /** Set once Fusion Post-Scan BA + Laser P2Pl + CNN finish so Step.DONE never races ahead. */
    internal var fusionReadyDir: File? = null
    internal var doneProcessingActive: Boolean = false
    internal var doneProcessingFailed: Boolean = false
    internal var doneHapticFiredForDir: File? = null
    internal var donePrimaryAction: (() -> Unit)? = null
    internal val doneSecActions = arrayOfNulls<(() -> Unit)?>(3)
    internal var pendingCaptureStep: Step = Step.FUSION
    internal var splatLaserSuppressed = false
    internal var engineSkipBoard: Boolean? = null
    /** Unsaved sessions are offered once per process. */
    internal var pendingOffered = false

    internal val expert get() = settings?.expertMode == true
    internal val proHud get() = settings?.proHudEnabled == true || expert
    internal lateinit var thermalMonitor: DeviceThermalMonitor
    internal var lastPreScanStripStyleKey: String? = null
    internal var lastTopDistStyleKey: String? = null
    internal var cachedDiodeMtime: Long = -1L
    internal var cachedDiodeMm: Double = Double.NaN
    internal var lastCalibWorkflowUiKey: String? = null

    // on a grant the activity resumes next, and onResume opens the camera
    internal val askCamera = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (!granted) status(getString(R.string.need_camera))
    }

    /** The camera was (re)opened for the current resume; reset by onPause. */
    internal var cameraStarted = false
    /** Freezes Camera2/FrameProcessor during post-capture background export and resumes once done. */
    internal val viewfinderFreeze = ViewfinderFreezeGate()
    /** True only when CameraController actually opened dual Wide+UW still streams for this session. */
    internal var stereoDualStillsActive = false
    /** Serializes high-res still writes on es-still against discardSplatScan directory deletion. */
    internal val stillWriteLock = Any()
    internal val discardedSessionDirs = java.util.Collections.synchronizedSet(HashSet<String>())
    /** 60 Hz Lucky-Frame burst selector for Splat Capture v2 (zero alloc on es-proc). */
    internal val splatLuckyBurst = SplatLuckyBurst()
    /** Background JPEG encoder for winning 60 Hz Lucky-Frame NV21 buffers. */
    internal val splatLuckyExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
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
    internal val splatPendingManualStill = java.util.concurrent.atomic.AtomicBoolean(false)
    /** Offline tracker development recorder (Settings -> Development). */
    internal var trackerRecorder: TrackerRecorder? = null
    internal var hybridRecorder: TrackerRecorder? = null
    /** Marker-free pose source (OpenVINS + SuperPoint on the NPU). */
    @Volatile internal var vio: VioRunner? = null
    /** True while [ensureVio] is asynchronously creating/loading SuperVINS on `es-proc`. */
    @Volatile internal var vioStarting = false
    @Volatile internal var vioStartingPyrW = 0
    @Volatile internal var vioStartingWideCrop: CreStereoRunner.StreamCrop? = null
    @Volatile internal var vioStartingUwCrop: CreStereoRunner.StreamCrop? = null
    @Volatile internal var vioStartingLogicalSync = false
    @Volatile internal var vioStartGen = 0
    @Volatile internal var vioCalibStamp: Long = -1L
    /** Live DA3/MVS coarse mesh + real-time metric laser detail refinement. */
    internal lateinit var liveMesh: LiveMeshController
    /** Real-time sub-pixel ArUco (DICT_4X4_50) 12 mm tag constellation tracker. */
    internal lateinit var tagTracker: TagTracker
    internal val isBindingReady: Boolean get() = ::b.isInitialized
    internal val isProcessorReady: Boolean get() = ::processor.isInitialized
    internal val isCameraReady: Boolean get() = ::camera.isInitialized
    internal val isLiveMeshReady: Boolean get() = ::liveMesh.isInitialized
    internal val isTagTrackerReady: Boolean get() = ::tagTracker.isInitialized
    internal val isFullRigCalibReady: Boolean get() = ::fullRigCalib.isInitialized
    internal val liveMeshRangeGate = CaptureRangeGate()
    internal var livePoseMode: LiveMeshController.PoseMode = LiveMeshController.PoseMode.VIO
    internal var fusionPreviewExpanded = false
    internal var arScanOverlayEnabled = true
    @Volatile internal var lastIdleTrailPos: DoubleArray? = null
    internal var lastIntrinsicsMtime = 0L
    internal var syncingCalibControls = false
    internal var cachedBoardPlaneMtime = -1L
    internal var cachedBoardPlaneSummary: Pair<Double, Double>? = null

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

    internal var lastFitStageW = 0
    internal var lastFitStageH = 0
    internal var lastFitRatioW = 0f
    internal var lastFitRatioH = 0f
    internal var lastFitDual = false
    internal var lastFitHoriz = true

    /**
     * Size the Wide (and optional Ultrawide) camera viewports inside [b.previewStage] using the
     * active sensor's aspect ratio. Automatically picks side-by-side on wide/unfolded screens and
     * top-bottom stacked on tall/folded screens whenever Dual Cam is ON.
     */
    internal fun fitPreviewToScreen(force: Boolean = false) {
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

    internal fun openScansLibrary() {
        val intent = Intent().setClassName(packageName, "com.rawmechatronics.easyscanner.splat.SplatLibraryActivity")
        runCatching { startActivity(intent) }.onFailure {
            startActivity(Intent(this, LibraryActivity::class.java))
        }
    }

    internal fun activeCleanToolsCount(): Int {
        var n = 0
        if (::processor.isInitialized && (processor.targetTracker.isLocked || autoBoxStage != AutoBoxStage.IDLE)) n++
        if (::tagTracker.isInitialized && tagTracker.enabled) n++
        if (::liveMesh.isInitialized && liveMesh.active) n++
        if (dualCamEnabled) n++
        if (settings?.focusMode != AppSettings.FocusMode.LIVE_LASER_AF) n++
        return n
    }

    internal var cachedCalibGradesKey: Long = -1L
    internal var cachedWideAssess: CalibrationQuality.Assessment? = null
    internal var cachedStereoAssess: CalibrationQuality.Assessment? = null
    internal var cachedCurveAssess: CalibrationQuality.Assessment? = null

    internal fun readCalibGradesCached(): Triple<CalibrationQuality.Assessment?, CalibrationQuality.Assessment?, CalibrationQuality.Assessment?> {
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

    internal fun readDiodeOffsetCached(): Double {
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

    internal fun useCleanCameraDock(): Boolean =
        !proHud && !expert &&
            (readiness.isCalibStep(wizard.step) || wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY || wizard.step == Step.SPLAT)

    internal fun applyCleanChromeVisibility() {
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

    internal var liveLaserAfMismatchSinceMs: Long = 0L

    internal data class LaserAfHealth(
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
    internal fun liveLaserAfHealth(st: AppSettings = settings ?: AppSettings.load(this)): LaserAfHealth? {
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
    internal fun syncCleanAutoBoxButton() {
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

    internal fun syncCleanModeTabs() {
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

    internal fun showQuickToolsDialog() {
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

    internal fun initDualCamAndHudUi() {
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

    internal data class GpuPillStyle(val label: String, val fill: Int, val stroke: Int, val text: Int)

    internal fun syncGpuClockLock(forceRetry: Boolean = false) {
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

    internal fun toggleGpuClockLock() {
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

    internal fun syncGpuClockButtonUi(snap: RootGpuClockLocker.Snapshot = gpuClockLocker.snapshot) {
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

    internal fun toggleTorch() {
        val next = !torchEnabled
        if (next && cameraStarted && !camera.activeDeviceHasFlash && info?.hasFlash == false) {
            showToast("No rear flash available on this camera", Toast.LENGTH_SHORT)
            return
        }
        torchEnabled = next
        camera.setTorchEnabled(next)
        syncTorchUi()
    }

    internal fun syncTorchUi() {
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

    internal fun toggleDualCamPreview() {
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

    internal fun toggleHudCompact(userInitiated: Boolean) {
        if (userInitiated) autoCompactedHudForDual = false
        hudCompact = !hudCompact
        prefs().edit().putBoolean(PREF_HUD_COMPACT, hudCompact).apply()
        syncHudCompactUi()
        renderHud()
        b.previewStage.post { fitPreviewToScreen(force = true) }
    }

    internal fun syncHudCompactUi() {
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

    internal fun syncDualCamUi(forceRefit: Boolean = false) {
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

    internal fun applyUwFrameBorder(strokeColor: Int) {
        if (lastUwBorderColor == strokeColor) return
        lastUwBorderColor = strokeColor
        val dp = resources.displayMetrics.density
        b.uwPreviewFrame.background = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            setColor(0xFF05070B.toInt())
            setStroke((1.5f * dp).toInt().coerceAtLeast(1), strokeColor)
        }
    }

    internal fun formatExposureIso(expNs: Long, iso: Int): String {
        val parts = ArrayList<String>(2)
        if (expNs > 0L) parts.add("%.1fms".format(Locale.US, expNs / 1e6))
        if (iso > 0) parts.add("ISO$iso")
        return parts.joinToString(" ")
    }

    internal fun onUwPreviewFrame(bmp: Bitmap, stats: UwLivePreviewRenderer.FrameStats) {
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
    internal var superTightKfOverride: Boolean = false

    internal fun onKfTightPillTapped() {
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
    internal fun syncVioKeyframeSpacing(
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

    internal data class QuadColor(val fill: Int, val stroke: Int, val strokeDp: Float, val text: Int)

    /**
     * Keeps VIO LightGlue Virtual-Anchor Loop Closure disabled whenever 12 mm TagTracker is
     * active (`VIO_PLUS_TAGS` or `TAGS_ONLY`).
     */
    internal fun syncVioLoopClosureForTagMode(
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

    internal fun computeCalibFilesStamp(): Long {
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
    internal fun ensureVio(onReady: (() -> Unit)? = null) {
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

    internal fun onUwAnalysisSizeFallback(newSz: android.util.Size) {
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

    internal fun onStereoRigStatus(active: Boolean, detail: String) {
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

    internal fun loadCalibratedWideGuess(): IntrinsicsGuess? {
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

    internal fun initStereoDepthForSession(rig: StereoCameraRig, wideSz: android.util.Size) {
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

    internal fun reconfigureStereoDepthCrops(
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
    internal fun applyStereoAutofocusAndLock(): Boolean {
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

    internal var calibStop: Runnable? = null
    internal var captureReturnToCalib = false

    internal fun handleCalibCaptureIntent(intent: android.content.Intent?) {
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

    internal fun handleSplatBenchIntent(intent: android.content.Intent?) {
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
    internal fun startCalibRecording(board: Boolean, seconds: Int = 30) {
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

    internal var vioTuneDialog: AlertDialog? = null
    internal var vioTuneTicker: Runnable? = null

    /**
     * Manual camera-IMU timing step: path/net distance live from the VIO, and a
     * single time-offset slider. OpenVINS reads the offset from its YAML at
     * startup, so applying restarts the filter without closing the camera.
     */
    internal fun showVioTunePanel() {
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

    internal var zuptCalibDialog: AlertDialog? = null
    internal var zuptCalibTicker: Runnable? = null
    internal var imuTrustCalibDialog: AlertDialog? = null
    internal var imuTrustCalibTicker: Runnable? = null
    @Volatile internal var zuptGtSampleHook: ((FrameResult) -> Unit)? = null
    internal var cachedZuptEnabled: Boolean = true
    @Volatile internal var trackRoiEnabled: Boolean = true
    internal var trackRoiCx: Float = 0.5f
    internal var trackRoiCy: Float = 0.5f
    internal var trackRoiSizeFrac: Float = 0.55f
    @Volatile internal var lastTrackRoiWideNorm: FloatArray? = null
    @Volatile internal var vioPointsOverlayEnabled: Boolean = false
    @Volatile internal var preScanVioActive: Boolean = false
    internal var lastVioPtsUiEnabled: Boolean? = null
    internal var lastPreScanUiStyleKey: String = ""

    internal fun trackRoiPrefs() = getSharedPreferences("easyscanner_track_roi", MODE_PRIVATE)

    internal fun currentTrackRoiRefDepthM(): Double {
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

    internal fun initTrackRoiUi() {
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

    internal var usbLaserSwitch: UsbLaserSwitch? = null

    internal fun initUsbLaserSwitchUi() {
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
    internal fun onLaserSwitchTapped() {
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

    internal fun syncLaserSwitchUi() {
        if (!::b.isInitialized) return
        updateUsbLaserButton(usbLaserSwitch?.currentState ?: UsbLaserSwitch.State.DISCONNECTED, "")
    }

    internal fun updateUsbLaserButton(st: UsbLaserSwitch.State, detail: String) {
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

    internal fun currentTrackRoiQuotaPct(): Int =
        (settings?.trackRoiQuotaPct ?: AppSettings.DEFAULT_TRACK_ROI_QUOTA_PCT).coerceIn(30, 95)

    internal fun currentTrackRoiQuotaFrac(): Float = currentTrackRoiQuotaPct() / 100f

    internal fun syncTrackRoiQuotaToPipeline() {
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

    internal fun applyTrackRoiQuotaPct(pct: Int, notify: Boolean = true) {
        val clamped = pct.coerceIn(30, 95)
        AppSettings.saveTrackRoiQuotaPct(this, clamped)
        settings = AppSettings.load(this)
        syncTrackRoiQuotaToPipeline()
        if (notify) {
            notifyAutoBox("3D Scan Box point share: $clamped% (long-press for slider)")
        }
    }

    internal fun cycleTrackRoiQuotaPct() {
        val cur = currentTrackRoiQuotaPct()
        val presets = intArrayOf(50, 60, 70, 80, 90, 95)
        val next = presets.firstOrNull { it > cur } ?: presets[0]
        applyTrackRoiQuotaPct(next, notify = true)
    }

    internal fun showTrackRoiQuotaDialog() {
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

    internal fun updateTrackRoiButtonStyle() {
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

    internal fun syncTrackRoiUi() {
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

    internal fun toggleTrackRoiEnabled() {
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

    internal fun syncVioPointsAndPreScanUi() {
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

    internal data class PreScanStripStyle(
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

    internal data class Quintuple<A, B, C, D, E>(val a: A, val b: B, val c: C, val d: D, val e: E)

    internal fun toggleVioPointsOverlay() {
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

    internal fun clearPreScanPhotos(deleteFiles: Boolean) {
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
    internal fun ensurePreScanPhotoCaptureActive(resetDomeToAnchor: Boolean = false) {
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
    internal fun startPreScanPhotoCapture() {
        clearPreScanPhotos(deleteFiles = true)
        if (photoDir != null || splatSession != null) return
        val stageDir = File(cacheDir, "prescan-photos-${System.currentTimeMillis()}").apply { mkdirs() }
        val ps = SplatCaptureSession(stageDir, maxPhotos = splatMaxPhotosPref())
        processor.targetTracker.anchor?.let { a -> ps.dome.reset(doubleArrayOf(a.wx, a.wy, a.wz)) }
        preScanPhotoStartMs = android.os.SystemClock.elapsedRealtime()
        preScanPhotoSession = ps
        attachPreScanPhotoHook(ps)
    }

    internal fun attachPreScanPhotoHook(session: SplatCaptureSession) {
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

    internal fun clearVioMemoryForPreScan() {
        vio?.resetLoopMap()
        processor.vioMemoryOverlay.clear()
        clearPreScanPhotos(deleteFiles = true)
        if (preScanVioActive && (wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY)) {
            startPreScanPhotoCapture()
        }
        syncVioPointsAndPreScanUi()
        Toast.makeText(this, "VIO keyframes & pre-scan photos cleared — ready for fresh orbit", Toast.LENGTH_SHORT).show()
    }

    internal fun onPreScanVioButtonClick() {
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

    internal fun showPreScanVioDialog() {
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

    internal fun syncZuptToggleUi(cfg: ZuptCalibration.Config = ZuptCalibration.load(filesDir)) {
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

    internal fun toggleZuptEnabled() {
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
     * Closes Camera2 and freezes the last frame on the TextureView while post-capture background
     * export runs (freeing ISP, FrameProcessor CPU, and Gralloc YUV buffers for export/meshing).
     */
    internal fun freezeViewfinderForBackgroundWork(dir: File) {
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
    internal fun resumeViewfinderAfterBackgroundWork(dir: File? = null) {
        if (!viewfinderFreeze.resumeAfter(dir)) return
        if (isFinishing || isDestroyed) return
        Log.i(TAG, "Resuming viewfinder after background processing (${dir?.name ?: "manual"})")
        startCamera()
        syncSplatCameraMode()
    }

    /** (Re)read the settings and (re)open the camera with them. */
    internal fun startCamera() {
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
    internal fun startTrackerRecorder(st: AppSettings, inf: CameraInfo, size: android.util.Size) {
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

    internal fun stopTrackerRecorder() {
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
    internal fun fallBackFrom(size: android.util.Size) {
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

    internal fun hasCameraPermission() =
        ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

    /** True during Splat-Only (photo-only step where autofocus may be forced). */
    internal fun isSplatPhotoPass(): Boolean =
        !expert && wizard.step == Step.SPLAT

    internal fun captureModeState(st: AppSettings? = settings, inSplat: Boolean = isSplatPhotoPass()): CaptureModePolicy.State =
        CaptureModePolicy.State(
            laserEnabled = laserEnabled(),
            autoPauseUsbSearch = st?.usbLaserAutoPauseSearch
                ?: prefs().getBoolean("usb_laser_auto_pause_search", true),
            usbState = usbLaserSwitch?.currentState,
            isSplatPhotoPass = inSplat,
            preScanVioActive = preScanVioActive,
            focusCurveActive = focusCurveActive,
            calibActive = calibActive,
            fullRigCalibActive = fullRigCalibActive,
            viewfinderFrozen = viewfinderFreeze.isFrozen,
            focusMode = st?.focusMode ?: AppSettings.FocusMode.LIVE_LASER_AF,
            boxLocked = isProcessorReady && processor.targetTracker.isLocked,
            tagsEnabled = if (isTagTrackerReady) tagTracker.enabled else (st?.tagMode != TagTracker.Mode.OFF),
            liveMeshActive = isLiveMeshReady && liveMesh.active,
            hasStereoRig = stereoRig != null,
            stereoLaserSettingEnabled = st?.stereoLaserEnabled == true,
        )

    /**
     * Suppresses laser detection + GPU/CPU laser pass when software `laser_enabled` is OFF, during
     * Splat-Only, Pre-Scan photo/map orbit, ChArUco camera intrinsics calibration, frozen viewfinder,
     * or while a connected USB laser switch is OFF with auto-pause enabled.
     */
    internal fun shouldSuppressLaser(): Boolean =
        CaptureModePolicy.evaluate(captureModeState()).suppressLaser

    /**
     * When laser detection is suppressed (`Laser OFF`, `Pre-Scan VIO`, `Splat-Only`, or ChArUco
     * calibration), release the dark 2 ms manual laser shutter so both cameras run clean Auto-Exposure
     * (and immediately restore manual laser shutter when `Laser ON` resumes).
     */
    internal fun effectiveCameraSettings(st: AppSettings, suppressLaser: Boolean = shouldSuppressLaser()): AppSettings =
        CaptureModePolicy.effectiveCameraSettings(st, suppressLaser)

    /** Settings changed here (focus lock, board, laser): reload them and hand them on. */
    internal fun applySettingsLive() {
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
        val decision = CaptureModePolicy.evaluate(captureModeState(st))
        val suppressLaser = decision.suppressLaser
        if (::tagTracker.isInitialized) {
            tagTracker.setTagSizeMm(st.tagSizeMm)
            tagTracker.maskLaser = st.tagMaskLaser
            tagTracker.mode = st.tagMode
            processor.preferTagPose = st.tagMode == TagTracker.Mode.TAGS_ONLY
        }
        syncVioLoopClosureForTagMode(st = st)
        val refreshedDecision = CaptureModePolicy.evaluate(captureModeState(st))
        camera.forceAutofocus = refreshedDecision.forceSplatAutofocus
        processor.laserSuppressed = suppressLaser
        processor.laserGpuAccel = st.laserGpuAccel
        processor.liveLaserCnnEnabled = false
        processor.stereoLaserEnabled = refreshedDecision.enableStereoLaser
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

    internal fun nativeConfigForCurrentStep(st: AppSettings, suppressLaser: Boolean): String {
        val raw = st.nativeConfig(info)
        if (!suppressLaser) return raw
        return runCatching {
            val j = JSONObject(raw)
            j.optJSONObject("laser")?.put("enabled", false)
            j.toString()
        }.getOrDefault(raw)
    }

    /** Push locked-focus distance ± tolerance into FrameProcessor's live capture gate (inactive in AF). */
    internal fun syncRangeSettings() {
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
    internal fun onStill(s: Still) {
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
    internal fun recordSplatOrFusionStill(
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
    internal fun onStillFailed(msg: String, fatal: Boolean) {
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

    internal fun renderHud() {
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
    internal fun updateRangeHud(r: FrameResult) {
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
    internal fun updateLiveMeshDistanceDot(targetMm: Double, tolCm: Int, laserEval: CaptureRangeGate.Eval) {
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
    internal fun showRangeDialog() {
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

    internal enum class AutoBoxStage { IDLE, PICK_LONG, PREVIEW_LONG, PICK_WIDE }

    internal val autoBoxExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-autobox", 2)
                }
            }
            r.run()
        }, "es-autobox").apply { isDaemon = true }
    }
    @Volatile internal var autoBoxStage: AutoBoxStage = AutoBoxStage.IDLE
    @Volatile internal var autoBoxFastSamWarming: Boolean = false
    @Volatile internal var autoBoxView1: TwoViewAutoBox.ViewMask? = null
    @Volatile internal var autoBoxPendingView1: AutoBoxMasker.Output? = null
    @Volatile internal var autoBoxDidResetLoopForSession: Boolean = false
    @Volatile internal var autoBoxBusy: Boolean = false
    internal val autoBoxOverlaySeq = java.util.concurrent.atomic.AtomicLong(0L)
    @Volatile internal var autoBoxCaptureGen: Int = 0
    /** When true, the 3D Scan Box is frozen (XYZ dots hidden; taps cannot move the box). */
    internal var scanBoxLocked: Boolean = false
    /** When true, displays VIO 3D landmarks & LighterGlue saved marks on preview while refitting the laser plane. */
    internal var planeRefitMarksRequested: Boolean = false
    internal var baselineJumpDialog: AlertDialog? = null
    internal var scanBoxBar: android.widget.HorizontalScrollView? = null
    internal var scanBoxBarBg: android.graphics.drawable.GradientDrawable? = null
    internal var scanBoxAutoBtn: TextView? = null
    internal var scanBoxMinusBtn: TextView? = null
    internal var scanBoxSizeLabel: TextView? = null
    internal var scanBoxPlusBtn: TextView? = null
    internal var scanBoxNearBtn: TextView? = null
    internal var scanBoxFarBtn: TextView? = null
    internal var scanBoxLockBtn: TextView? = null
    internal var scanBoxTapBtn: TextView? = null
    internal var scanBoxQuotaBtn: TextView? = null
    internal var scanBoxAfBtn: TextView? = null
    internal var scanBoxTagsBtn: TextView? = null
    internal var scanBoxSweepBtn: TextView? = null
    internal var scanBoxClearBtn: TextView? = null

    internal fun toggleQuickBoxTags() {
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

    internal fun setBoxAutofocusEnabled(enabled: Boolean) {
        val next = if (enabled) AppSettings.FocusMode.BOX_AF else AppSettings.FocusMode.LIVE_LASER_AF
        applyFocusMode(next)
    }

    internal fun setFocusSweepEnabled(enabled: Boolean) {
        val next = if (enabled) AppSettings.FocusMode.FOCUS_SWEEP else AppSettings.FocusMode.LIVE_LASER_AF
        applyFocusMode(next)
    }

    /** Single authoritative focus-mode switcher shared across Calibrate, ScanBox bar, and Range dialog. */
    internal fun applyFocusMode(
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

    internal fun syncFocusModeToPipeline(st: AppSettings) {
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
    internal fun readBoardPlaneSummaryCached(): Pair<Double, Double>? {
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

    internal fun setupScanBoxFloatingBar() {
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

    internal fun toggleTapToPlaceBox() {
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

    internal fun toggleScanBoxLock() {
        if (!processor.targetTracker.isLocked) return
        scanBoxLocked = !scanBoxLocked
        updateScanBoxBar()
        renderWizard()
        notifyAutoBox(
            if (scanBoxLocked) "3D Box locked — 3D point gate active"
            else "3D Box unlocked — drag X/Y/Z dots or pinch to adjust",
        )
    }

    internal fun updateScanBoxBar() {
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

    internal var activeToast: Toast? = null

    internal fun showToast(msg: String, duration: Int = Toast.LENGTH_SHORT) {
        activeToast?.cancel()
        val t = Toast.makeText(this, msg, duration)
        activeToast = t
        t.show()
    }

    internal fun notifyAutoBox(msg: String) {
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }

    internal fun cancelPendingAutoBox(updateUi: Boolean = true) {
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
    internal fun onAutoBoxPressed() {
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
    internal fun onAutoBoxViewfinderTap(tapNormU: Float, tapNormV: Float) {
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

    internal fun clearTrackedTarget() {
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
    internal fun focusTargetMm(): Double? {
        val fromCalib = kFocusDiopters
        if (fromCalib.isFinite() && fromCalib > 0.01) return 1000.0 / fromCalib
        val st = settings ?: return null
        if (st.manualFocus && st.focusDiopters > 0.01f) return 1000.0 / st.focusDiopters.toDouble()
        return null
    }

    internal fun photoStateLabel(state: Int) = when (state) {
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
    internal fun setMode(m: Mode, keepSession: Boolean = false) {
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

    internal fun calibCollecting() = calibActive

    internal fun laserEnabled() = PreferenceManager.getDefaultSharedPreferences(this).getBoolean("laser_enabled", true)

    /** Guided steps or the expert mode toggle, as the settings say. */
    internal fun applyInterface() {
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

    internal fun renderButtons() {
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

    internal fun renderStatus() {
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

    internal fun syncLaserStraightnessOverlay() {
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
    internal var captureActive = false
    internal var captureBoard = false
    internal var captureStartNs = 0L
    internal var captureLastNs = 0L
    internal var captureTargetS = 30.0
    internal var captureQuietS = 0.0
    internal var captureSeen = 0
    internal var captureFrames = 0
    internal var captureTicker: Runnable? = null
    internal var warmupActive = false
    internal var warmupGatherS = 0.0
    internal var pendingScanStart = false
    internal var warmupTicker: Runnable? = null
    internal var gyroMag = 0f
    internal var stillSensors: android.hardware.SensorManager? = null
    internal var stillGyroListener: android.hardware.SensorEventListener? = null

    internal fun banner(text: String?) {
        val b = findViewById<android.widget.TextView>(R.id.captureBanner) ?: return
        if (text == null) {
            b.visibility = android.view.View.GONE
        } else {
            b.text = text
            b.visibility = android.view.View.VISIBLE
        }
    }

    internal fun registerStillSensor(on: Boolean) {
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

    internal fun cancelCapture() {
        captureActive = false
        captureTicker?.let { main.removeCallbacks(it) }
        captureTicker = null
        registerStillSensor(false)
        banner(null)
    }

    internal fun finishCapture() {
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

    internal fun status(text: String) {
        b.status.text = text
    }

    internal fun onAction(i: Int) {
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

    internal fun readinessOf(r: FrameResult): Readiness {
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

    internal fun currentReadiness(): Readiness {
        processor.results.latest()?.let { readiness = readinessOf(it) }
        return readiness
    }

    internal fun modeFor(s: Step) = when (s) {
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

    internal fun openStep(s: Step) {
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

    internal fun openStepConfirmed(s: Step) {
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
    internal fun shouldForceSplatAutofocus(inSplat: Boolean): Boolean =
        CaptureModePolicy.evaluate(captureModeState(inSplat = inSplat)).forceSplatAutofocus

    internal fun syncSplatCameraMode() {
        val st = settings ?: return
        val decision = CaptureModePolicy.evaluate(captureModeState(st))
        val suppressLaser = decision.suppressLaser
        val wantAf = decision.forceSplatAutofocus
        val camChanged = (camera.forceAutofocus != wantAf) || (suppressLaser != splatLaserSuppressed)
        camera.forceAutofocus = wantAf
        if (camChanged) {
            camera.applySettings(effectiveCameraSettings(st, suppressLaser))
        }
        processor.laserSuppressed = suppressLaser
        processor.liveLaserCnnEnabled = false
        processor.stereoLaserEnabled = decision.enableStereoLaser
        if (suppressLaser) processor.lastStereoLaser = null
        if (::b.isInitialized) {
            b.overlay.showLaserAfCrosshair = decision.showLaserAfCrosshair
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

    internal fun stepLabel(s: Step): Int = when (s) {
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
    internal fun renderWizard() {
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

    internal fun renderDoneStatusCard(titleResId: Int, body: String) {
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

    internal fun TextView.setIfChanged(s: String) {
        if (text.toString() != s) text = s
    }

    internal fun focusText(d: Float) = if (d > 0.01f) "%.1f D (%.0f cm)".format(d, 100f / d) else "infinity"

    internal fun pointsText(n: Float) = when {
        n.isNaN() -> "0"
        n >= 1e6f -> "%.1f M".format(n / 1e6f)
        n >= 1e3f -> "%.0f k".format(n / 1e3f)
        else -> n.toInt().toString()
    }

    internal fun prefs() = PreferenceManager.getDefaultSharedPreferences(this)

    // ------------------------------------------------- 20–60 cm multi-focus K(D) calibration wizard

    internal var focusCurveActive = false
    internal var focusCurveWaitingToStart = false
    internal var focusCurveCancelling = false
    internal var focusCurveStops = FocusIntrinsicsModel.DEFAULT_CALIB_STOPS_DIOPTERS
    internal var focusCurveIdx = 0
    internal var focusCurveModel: FocusIntrinsicsModel? = null
    internal var focusCurveRefAnchor: FocusIntrinsicsModel.Anchor? = null
    internal val focusCurveDome = DomeCoverageTracker()
    internal var focusCurveLastCalibCount = 0
    internal var focusCurveOrigCalibViews = -1
    internal var focusCurveOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    internal var focusCurveOrigFocusDiopters = 3.8f
    internal var focusCurveOrigManualFocus = true
    internal var focusCurveOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE


    // ------------------------------------------------- Standalone On-Phone Full Rig Calibration (Cam + Stereo + IMU)

    internal lateinit var fullRigCalib: FullRigCalibController
    internal val fullRigCalibActive: Boolean
        get() = ::fullRigCalib.isInitialized && fullRigCalib.active
    internal var fullRigOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    internal var fullRigOrigFocusDiopters = 3.8f
    internal var fullRigOrigManualFocus = true
    internal var fullRigOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE
    internal var fullRigOrigVioTracking = false


    /** Start (a new session for the first start), pause or resume a Fusion or Laser-Only scan. */
    internal fun toggleScan(laserOnly: Boolean = false) {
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

    internal var scanStartGraceUntilMs = 0L

    /** Seamlessly switches an active Fusion session between Pass 1 (clean Splat photos) and Pass 2 (60 Hz laser fill) with zero VIO/Tag reset. */
    internal fun switchFusionPass(next: FusionPass) {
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

    internal fun performScanStart(laserOnly: Boolean = false) {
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

    internal fun attachFusionStillAutoCaptureHook() {
        fusionStillSession?.let { attachSplatCaptureHooks(it, isFusionPass1 = true) }
    }

    /** Close a Fusion session (the core stops the scan and writes its clouds) and copy it to Download. */
    internal fun finishScan() {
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

    internal fun vioLoopLabel(v: VioRunner, base: String): String {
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
    internal fun finishLaserOnlyScan() {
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
    internal class FpsMeter {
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

    internal companion object {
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
