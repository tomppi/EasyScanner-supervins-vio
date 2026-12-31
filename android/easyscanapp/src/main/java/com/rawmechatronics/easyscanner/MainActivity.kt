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
    /** Determinate progress bar percentage (`0..100`) on `doneStatusCard`, or `-1` for indeterminate. */
    internal var doneProgressPct: Int = -1
    /** Current session directory & mode queued/processed on the PC CUDA worker. */
    internal var pcOffloadSessionDir: File? = null
    internal var pcOffloadMode: String = "laser_only"
    internal var pcOffloadResult: PcOffloadClient.OffloadResult? = null
    internal var pcOffloadCancelFlag: AtomicBoolean? = null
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
    internal val isThermalMonitorReady: Boolean get() = ::thermalMonitor.isInitialized
    internal val liveMeshRangeGate = CaptureRangeGate()
    internal var livePoseMode: LiveMeshController.PoseMode = LiveMeshController.PoseMode.VIO
    internal var fusionPreviewExpanded = false
    internal var arScanOverlayEnabled = true
    @Volatile internal var lastIdleTrailPos: DoubleArray? = null
    internal var lastIntrinsicsMtime = 0L
    internal var syncingCalibControls = false
    internal var cachedBoardPlaneMtime = -1L
    internal var cachedBoardPlaneSummary: Pair<Double, Double>? = null
    // Dirty-state keys to prevent 10 Hz HUD ticks from triggering full-Activity relayouts & Drawable storms.
    internal var lastFusionLayoutKey: String = ""
    internal var lastCleanModeTabsKey: String = ""
    internal var lastTorchUiState: Int = -1
    internal var lastUsbLaserUiKey: String = ""
    internal var lastTrackRoiBtnState: Int = -1
    internal var lastKfPillUiKey: String = ""
    internal var lastSplatSyncKey: String = ""
    @Volatile internal var lastOverlayPostNs: Long = 0L

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        runCatching {
            @Suppress("DEPRECATION")
            val pi = packageManager.getPackageInfo(packageName, 0)
            val vc = if (android.os.Build.VERSION.SDK_INT >= 28) pi.longVersionCode.toInt() else @Suppress("DEPRECATION") pi.versionCode
            ScanFlightLog.init(applicationContext, pi.versionName ?: "", vc)
        }.onFailure {
            ScanFlightLog.init(applicationContext)
        }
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
            onStill = { onStill(it) },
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
        processor.onRecordingActiveChanged = {
            main.post { if (!isFinishing && !isDestroyed) syncScanPreviewStreaming() }
        }
        // Stereo rig discovery + wideFactoryGuess + VIO startup run once in startCamera() on resume.
        b.overlay.source = processor.results
        b.overlay.targetTracker = processor.targetTracker
        b.overlay.liveBoxPoseProvider = { k4, d5, wh2 ->
            val liveTs = if (camera.isPreviewStreaming) {
                b.texture.surfaceTexture?.timestamp ?: 0L
            } else {
                processor.lastProcessedWideTsNs
            }
            processor.queryLiveWidePoseForBox(k4, d5, wh2, liveTs)
        }
        b.fusionPreviewView.arPoseProvider = { k4, d5, wh2 ->
            val liveTs = if (camera.isPreviewStreaming) {
                b.texture.surfaceTexture?.timestamp ?: 0L
            } else {
                processor.lastProcessedWideTsNs
            }
            processor.queryLiveWidePoseForBox(k4, d5, wh2, liveTs)
        }
        b.fusionPreviewView.arCalibrationProvider = { k4, d5, wh2 ->
            processor.copyLiveWideCalibration(k4, d5, wh2)
        }
        b.overlay.guidedPlaneCalibrator = processor.guidedPlaneCalibrator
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
        b.overlay.onAutoBoxMaskTap = null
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
            if (!scanBoxLocked) {
                val changed = if (axis == 2) {
                    processor.targetTracker.resizeTopFaceZ(deltaM)
                } else {
                    processor.targetTracker.resizeAlongLocalAxis(axis, deltaM)
                }
                if (changed) {
                    updateScanBoxBar()
                }
            }
        }
        setupScanBoxFloatingBar()
        processor.laserBoxProgressListener = { _ ->
            val now = android.os.SystemClock.uptimeMillis()
            if (now - lastLaserBoxUiMs >= 100L) {
                lastLaserBoxUiMs = now
                runOnUiThread {
                    if (!isFinishing && !isDestroyed && autoBoxStage == AutoBoxStage.LASER_MARKING) {
                        updateScanBoxBar()
                        renderWizard()
                    }
                }
            }
        }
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
                if (!isFinishing && !isDestroyed && autoBoxStage != AutoBoxStage.IDLE) {
                    cancelPendingAutoBox(updateUi = true)
                    notifyAutoBox("Laser Box marking cancelled (VIO reboot) — start again")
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
        handlePdafFocusCalibIntent(intent)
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
            b.zuptToggleButton.visibility = proVis
            b.trackRoiButton.visibility = proVis
            b.vioPointsButton.visibility = proVis
            b.logPillButton.visibility = proVis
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
                if (hud.vioHolding && hud.focusCm > 0) {
                    if (hud.laserLostMs >= 5000L) {
                        return LaserAfHealth(
                            pillLabel = "AF ${hud.focusCm}cm·H",
                            cueText = "VIO Hold ${hud.focusCm} cm — aim laser back onto object",
                            color = 0xFF38BDF8.toInt(),
                            isError = false,
                        )
                    }
                    return null
                }
                if (hud.laserLostMs >= LaserAfSpotTracker.LASER_LOST_WARN_MS) {
                    return LaserAfHealth(
                        pillLabel = "AF: Lost",
                        cueText = "Laser AF lost laser (last ${hud.focusCm} cm) — aim laser at object",
                        color = 0xFFFDA4AF.toInt(),
                        isError = true,
                    )
                }
            } else if (::processor.isInitialized && processor.recordingActive && processor.focusGateHolding) {
                val fSkip = processor.focusSkippedFrames
                return LaserAfHealth(
                    pillLabel = "AF: Settling",
                    cueText = "Focus shifting — capture skipped until settled ($fSkip skipped)",
                    color = 0xFFFBBF24.toInt(),
                    isError = false,
                )
            } else if (hud.focusTooFast) {
                val cue = if (hud.rejectedJump && hud.focusCm > 0) {
                    "Slow down — focus jump rejected (${hud.focusCm} cm locked)"
                } else {
                    "Slow down — focus changing too fast"
                }
                return LaserAfHealth(
                    pillLabel = "AF: Slow ↓",
                    cueText = cue,
                    color = 0xFFFBBF24.toInt(),
                    isError = true,
                )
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
        val inMaskFlow = autoBoxStage != AutoBoxStage.IDLE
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
            fm == AppSettings.FocusMode.LIVE_LASER_AF && hud != null && hud.vioHolding && hud.focusCm > 0 ->
                "AF ${hud.focusCm}cm·H" to 0xFF38BDF8.toInt()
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
        val rd = currentReadiness()
        val calibDone = rd.done(Step.CALIBRATE)
        val isCalib = rd.isCalibStep(wizard.step)
        val isScan = wizard.step == Step.FUSION || wizard.step == Step.LASER_ONLY
        val isSplat = wizard.step == Step.SPLAT
        val key = "$calibDone|$isCalib|$isScan|$isSplat"
        if (key == lastCleanModeTabsKey) return
        lastCleanModeTabsKey = key
        val dp = resources.displayMetrics.density
        val activeBg = android.graphics.drawable.GradientDrawable().apply {
            shape = android.graphics.drawable.GradientDrawable.RECTANGLE
            cornerRadius = 999f * dp
            setColor(0x22FFFFFF)
        }
        b.cleanModeCalib.setIfChanged(if (calibDone) "✓ Calibrate" else "Calibrate")
        b.cleanModeCalib.setTextColor(
            when {
                isCalib -> Color.WHITE
                calibDone -> 0xFF4ADE80.toInt()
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
                title = "Laser 3D Box",
                subtitle = if (boxActive) "Tap to clear box" else "Sweep laser + drag ↕Z",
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
                    subtitle = if (isLaserCaptureSessionOpen()) "Coarse 3.5 mm AR" else "Live scan on camera",
                    badge = if (arScanOverlayEnabled) "ON" else "OFF",
                    active = arScanOverlayEnabled,
                    accent = 0xFF38BDF8.toInt(),
                    dismissAfter = true,
                ) { toggleArScanOverlay() }
            }
            if (!isLaserCaptureSessionOpen() && (photoDir != null || b.fusionPreviewCard.visibility == View.VISIBLE)) {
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
        b.cleanLogPill.setOnClickListener { showFlightLogDialog() }
        b.logPillButton.setOnClickListener { showFlightLogDialog() }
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
        syncHudCompactUi()
        syncDualCamUi(forceRefit = false)
        applyCleanChromeVisibility()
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
        val on = torchEnabled
        val state = if (on) 1 else 0
        if (state == lastTorchUiState) return
        lastTorchUiState = state
        val dp = resources.displayMetrics.density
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
        ScanFlightLog.act("APP", "onResume (cameraStarted=$cameraStarted frozen=${!viewfinderFreeze.canStartCamera()})")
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
        registerHorizonRollSensor(true)
        usbLaserSwitch?.refreshDevices(autoPromptPermission = false)
        val zuptCfg = ZuptCalibration.load(filesDir)
        syncZuptToggleUi(zuptCfg)
        vio?.applyZuptConfig(zuptCfg)
        syncHudCompactUi()
        syncDualCamUi(forceRefit = false)
        applyCleanChromeVisibility()
        lastFlightPillUpdateMs = 0L
        updateFlightLogPills()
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
        val pausedDir = photoDir
        if (pausedDir != null) {
            processor.command(Cmd.CHECKPOINT)
            ScanFlightLog.act("SCAN", "onPause checkpoint requested (dir=${pausedDir.name}, wasScanning=$scanOn)")
            ScanFlightLog.copyToSessionDir(pausedDir)
        } else {
            ScanFlightLog.act("APP", "onPause (no active scan)")
        }
        ScanFlightLog.flushSync(500L)
        cancelPendingAutoBox(updateUi = false)
        if (captureActive) cancelCapture()
        if (pdafCalibActive) finishPdafFocusCalibration(completed = false, showDialog = false)
        warmupActive = false
        warmupTicker?.let { main.removeCallbacks(it) }
        registerStillSensor(false)
        registerHorizonRollSensor(false)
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
        preScanBaLocking = false
        preScanBaLockAttemptedForPass = false
        processor.preScanVioActive = false
        clearPreScanPhotos(deleteFiles = true)
        clearActiveSplatCapturePipeline()
        b.liveMeshView.onPause()
        b.fusionPreviewView.onPause()
        usbLaserSwitch?.ensureOff()
        stopVio()
        pendingScanStart = false
        super.onPause()
    }

    override fun onDestroy() {
        ScanFlightLog.act("APP", "onDestroy (finishing=$isFinishing)")
        ScanFlightLog.flushSync(500L)
        dismissFlightLogDialog()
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
        b.overlay.guidedPlaneCalibrator = null
        b.overlay.vioSurfaceCalibrator = null
        b.overlay.showPlaneRefitMarks = false
        b.overlay.vioMemoryOverlay = null
        b.overlay.showVioMemoryPoints = false
        processor.showVioMemoryPoints = false
        processor.preScanVioActive = false
        preScanVioActive = false
        preScanBaLocking = false
        preScanBaLockAttemptedForPass = false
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
        b.overlay.showHorizonRollIndicator = false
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
        guidedPlaneReviewDialog?.dismiss()
        guidedPlaneReviewDialog = null
        processor.targetUpdateListener = null
        processor.targetLockListener = null
        processor.laserBoxProgressListener = null
        processor.laserBoxMarker.clear()
        processor.vioRebootListener = null
        processor.baselineJumpListener = null
        processor.liveLaserAfListener = null
        processor.boxAfListener = null
        processor.focusSweepListener = null
        processor.actualFocusDioptersProvider = null
        processor.pendingAutoBoxCapture = null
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


    internal data class QuadColor(val fill: Int, val stroke: Int, val strokeDp: Float, val text: Int)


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
        handlePdafFocusCalibIntent(intent)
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


    internal var vioTuneDialog: AlertDialog? = null
    internal var vioTuneTicker: Runnable? = null


    internal var zuptCalibDialog: AlertDialog? = null
    internal var zuptCalibTicker: Runnable? = null
    internal var imuTrustCalibDialog: AlertDialog? = null
    internal var imuTrustCalibTicker: Runnable? = null
    internal var flightLogDialog: AlertDialog? = null
    internal var flightLogTicker: Runnable? = null
    internal var lastFlightPillUpdateMs: Long = 0L
    internal var lastFlightPillStyleKey: String = ""
    @Volatile internal var zuptGtSampleHook: ((FrameResult) -> Unit)? = null
    internal var cachedZuptEnabled: Boolean = true
    @Volatile internal var trackRoiEnabled: Boolean = true
    internal var trackRoiCx: Float = 0.5f
    internal var trackRoiCy: Float = 0.5f
    internal var trackRoiSizeFrac: Float = 0.55f
    @Volatile internal var lastTrackRoiWideNorm: FloatArray? = null
    @Volatile internal var vioPointsOverlayEnabled: Boolean = false
    @Volatile internal var preScanVioActive: Boolean = false
    @Volatile internal var preScanBaLocking: Boolean = false
    @Volatile internal var preScanBaLockAttemptedForPass: Boolean = false
    internal var lastVioPtsUiEnabled: Boolean? = null
    internal var lastPreScanUiStyleKey: String = ""


    internal var usbLaserSwitch: UsbLaserSwitch? = null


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


    /**
     * Closes Camera2 and freezes the last frame on the TextureView while post-capture background
     * export runs (freeing ISP, FrameProcessor CPU, and Gralloc YUV buffers for export/meshing).
     */
    internal fun freezeViewfinderForBackgroundWork(dir: File) {
        viewfinderFreeze.freezeFor(dir)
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
            ScanFlightLog.setStatus("CAMERA", ScanFlightLog.State.FAIL, "No rear camera found")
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
                uwMaxLongSide = st.uwMaxLongSide,
            )?.withCalibratedUwIntrinsics(filesDir)
        } else null
        stereoRig = rig
        stereoStatusText = if (rig != null) "Stereo: ${rig.summary}" else ""
        ScanFlightLog.setStatus(
            "CAMERA",
            ScanFlightLog.State.OK,
            if (rig != null) {
                "Stereo ${rig.summary} target=${st.targetFps}fps wideLong=${st.maxLongSide} uw=${rig.uwAnalysisSize.width}x${rig.uwAnalysisSize.height}"
            } else {
                "Mono cam=${st.cameraId.ifBlank { ids.first() }} target=${st.targetFps}fps longSide=${st.maxLongSide}"
            },
        )
        processor.stereoRig = rig
        processor.updateTargetFps(st.targetFps)
        b.fusionPreviewView.targetArFps = st.targetFps.coerceAtMost(30)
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
        syncScanPreviewStreaming()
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
            preScanCapturesPhotos = preScanPhotoSession?.let { !it.paused } == true,
            laserBoxMarkingActive = autoBoxStage == AutoBoxStage.LASER_MARKING,
            pdafCalibActive = pdafCalibActive,
        )

    /**
     * Suppresses laser detection + GPU/CPU laser pass when software `laser_enabled` is OFF, during
     * Splat-Only, Pre-Scan photo/map orbit, ChArUco camera intrinsics calibration, frozen viewfinder,
     * or while a connected USB laser switch is OFF with auto-pause enabled.
     */
    internal fun shouldSuppressLaser(): Boolean =
        CaptureModePolicy.evaluate(captureModeState()).suppressLaser

    /** Returns camera settings with the user's exposure/ISO/shutter preserved across laser toggles. */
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
        b.fusionPreviewView.targetArFps = st.targetFps.coerceAtMost(30)
        syncRangeSettings()
        camera.applySettings(effectiveCameraSettings(st, suppressLaser))
        processor.configure(nativeConfigForCurrentStep(st, suppressLaser))
        splatLaserSuppressed = suppressLaser
        syncLaserStraightnessOverlay()
        applyCleanChromeVisibility()
        syncLaserSwitchUi()
        syncScanPreviewStreaming()
    }

    /**
     * Omits the Wide preview surface from Camera2 repeating requests for the entire laser capture
     * session (zero session teardown, zero VIO gap, never restarts mid-capture) and reveals a
     * pure-black canvas under the live laser stripe, 3D Scan Box, and coarse 3.5 mm AR overlay
     * when `skipPreviewDuringScan` is enabled. Also ensures the 3D minimap stays stopped during
     * laser capture.
     */
    internal fun syncScanPreviewStreaming() {
        val st = settings
        val inLaserCapture = isLaserCaptureSessionOpen() ||
            (processor.recordingActive && (lastCaptureKind == Step.LASER_ONLY || fusionPass == FusionPass.LASER_FILL))
        val shouldSkip = (st?.skipPreviewDuringScan == true) && inLaserCapture && !captureBoard
        camera.setPreviewStreaming(!shouldSkip)
        val targetAlpha = if (shouldSkip) 0f else 1f
        if (b.texture.alpha != targetAlpha) {
            b.texture.alpha = targetAlpha
        }
        // Coarse 3.5 mm voxel AR draws only ~10k unique points (vs 524k raw), staying silky at 20 Hz
        // while keeping Adreno 740 dedicated to 4K laser + VIO.
        val basePreviewFps = (st?.targetFps ?: 30).coerceAtMost(30)
        val highResRec = inLaserCapture && (st?.maxLongSide ?: 0) > 2048
        val effPreviewFps = if (highResRec) minOf(basePreviewFps, 20) else basePreviewFps
        b.fusionPreviewView.targetArFps = effPreviewFps
        b.fusionPreviewView.targetOrbitFps = effPreviewFps
        syncMinimapPreview()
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
        if (pdafCalibActive) {
            val obs = PdafFocusDistanceCalibrator.extractBoardObservation(r)
            val corners = r[H.N_CORNERS].let { if (it.isFinite()) it.toInt() else 0 }
            val rms = r[H.REPROJ_RMS].toDouble()
            val pdafD = camera.focusDioptersAt(r.timestampNs).toDouble()
            val autoDone = pdafCalibrator.feed(
                PdafFocusDistanceCalibrator.FrameInput(
                    timestampNs = r.timestampNs,
                    boardDetected = r.flag(H.DETECTED),
                    cornerCount = corners,
                    reprojRmsPx = rms,
                    boardCenterZMeters = obs.first,
                    boardNormalAbsZ = obs.second,
                    boardCoversCenter = obs.third,
                    pdafFocusDiopters = pdafD,
                    pdafSettled = camera.isHardwarePdafSettled,
                ),
            )
            if (autoDone) {
                main.post {
                    if (pdafCalibActive) finishPdafFocusCalibration(completed = true)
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
        val headlessScan = processor.recordingActive && (settings?.skipPreviewDuringScan == true) && !captureBoard
        if (!headlessScan) {
            b.overlay.postInvalidateOnAnimation()
        } else {
            val nowOvNs = System.nanoTime()
            if (nowOvNs - lastOverlayPostNs >= 33_000_000L) {
                lastOverlayPostNs = nowOvNs
                b.overlay.postInvalidateOnAnimation()
            }
        }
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


    override fun onMessages(json: String) {
        messages = runCatching { JSONObject(json) }.getOrDefault(messages)
        val kf = messages.optDouble("k_focus", Double.NaN)
        if (kf.isFinite() && kf > 0.01) kFocusDiopters = kf
        syncRangeSettings()
        renderStatus()
    }

    override fun onError(msg: String) {
        ScanFlightLog.fail("CAMERA", msg)
        ScanFlightLog.setStatus("CAMERA", ScanFlightLog.State.FAIL, msg, logTransition = false)
        lastFlightPillUpdateMs = 0L
        updateFlightLogPills()
        status(msg)
        showToast(msg, Toast.LENGTH_SHORT)
    }

    // ── HUD / buttons ────────────────────────────────────────────────────────


    internal enum class AutoBoxStage { IDLE, LASER_MARKING }

    @Volatile internal var autoBoxStage: AutoBoxStage = AutoBoxStage.IDLE
    @Volatile internal var lastLaserBoxUiMs: Long = 0L
    /** When true, the 3D Scan Box is frozen (XYZ dots hidden; taps cannot move the box). */
    internal var scanBoxLocked: Boolean = false
    /** When true, displays VIO 3D landmarks & LighterGlue saved marks on preview while refitting the laser plane. */
    internal var planeRefitMarksRequested: Boolean = false
    internal var baselineJumpDialog: AlertDialog? = null
    internal var guidedPlaneReviewDialog: AlertDialog? = null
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


    internal var activeToast: Toast? = null

    internal fun showToast(msg: String, duration: Int = Toast.LENGTH_SHORT) {
        activeToast?.cancel()
        val t = Toast.makeText(this, msg, duration)
        activeToast = t
        t.show()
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
    internal var horizonSensors: android.hardware.SensorManager? = null
    internal var horizonGravityListener: android.hardware.SensorEventListener? = null


    // ── guided steps ─────────────────────────────────────────────────────────


    internal fun TextView.setIfChanged(s: String) {
        if (text.toString() != s) text = s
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

    // ------------------------------------------------- 15-second Dual-Pixel PDAF Focus-Distance calibration
    internal val pdafCalibrator = PdafFocusDistanceCalibrator()
    internal val pdafCalibActive: Boolean get() = pdafCalibrator.active
    internal var pdafOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    internal var pdafOrigFocusDiopters = 3.8f
    internal var pdafOrigManualFocus = true
    internal var pdafOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE


    // ------------------------------------------------- Standalone On-Phone Full Rig Calibration (Cam + Stereo + IMU)

    internal lateinit var fullRigCalib: FullRigCalibController
    internal val fullRigCalibActive: Boolean
        get() = ::fullRigCalib.isInitialized && fullRigCalib.active
    internal var fullRigOrigFocusMode = AppSettings.FocusMode.LIVE_LASER_AF
    internal var fullRigOrigFocusDiopters = 3.8f
    internal var fullRigOrigManualFocus = true
    internal var fullRigOrigWorkflow = AppSettings.CalibWorkflow.BOARD_FREE
    internal var fullRigOrigVioTracking = false


    internal var scanStartGraceUntilMs = 0L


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
        const val EXTRA_PDAF_FOCUS_CALIB = "pdaf_focus_calib"
        const val EXTRA_FULL_RIG_CALIB = "full_rig_calib"
        const val FOCUS_CURVE_KALIBR_BAK = "live_intrinsics.kalibr_bak"
        const val CALIB_SESSION_RESTORE_FILE = "calib_session_restore.json"
        const val PREF_DUAL_CAM_PREVIEW = "dual_cam_preview"
        const val PREF_HUD_COMPACT = "hud_compact"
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
