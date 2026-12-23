package com.rawmechatronics.easyscanner

import android.media.ImageReader

import java.io.File
import java.nio.ByteBuffer
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.Process
import android.util.Log

/**
 * The processing thread. Owns the native engine handle; camera frames,
 * configuration and commands all run here, in order, so the engine needs no
 * locks. Results go to the UI through a [TripleBuffer]: the camera never
 * waits for drawing and drawing never waits for the camera.
 */
class FrameProcessor(private val filesDir: String, private val listener: Listener) : ImageReader.OnImageAvailableListener {

    interface Listener {
        /** A new result is in [results] (called on the processing thread). */
        fun onResult(r: FrameResult)

        /** Status lines changed (JSON from the core), on the main thread. */
        fun onMessages(json: String)

        /** The core wants a photo keyframe now (called on the processing thread). */
        fun onPhotoDue()

        fun onError(msg: String)
    }

    private val thread = HandlerThread("es-proc", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    val handler = Handler(thread.looper)
    /** Dedicated non-blocking drain thread for Wide ImageReader so heavy ChArUco frames never starve CamX HAL buffers. */
    private val wideDrainThread = HandlerThread("es-wide-drain", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    val wideDrainHandler = Handler(wideDrainThread.looper)
    /** Dedicated non-blocking drain thread for Ultrawide ImageReader so UW drains at 60 fps even during 150 ms ChArUco frames. */
    private val uwDrainThread = HandlerThread("es-uw-drain", Process.THREAD_PRIORITY_URGENT_DISPLAY).apply { start() }
    val uwDrainHandler = Handler(uwDrainThread.looper)
    private val widePendingLock = Any()
    private var wideDrainScheduled = false
    private var pendingWideImage: android.media.Image? = null
    private val stereoPairLock = Any()
    private val main = Handler(Looper.getMainLooper())
    val results = TripleBuffer { FrameResult() }
    /** Optional offline tracker development recorder (Settings -> Development). */
    @Volatile var trackerRecorder: TrackerRecorder? = null
    /** Optional per-frame hook for app-specific detectors (imucalib AprilGrid). Runs on the processing thread. */
    @Volatile var frameListener: ((android.media.Image, FrameResult) -> Unit)? = null
    /** Optional live-mesh hook receiving the frame, engine result, and VIO pose (world->camera, m). */
    @Volatile var liveMeshListener: ((android.media.Image, FrameResult, DoubleArray?) -> Unit)? = null
    /** Optional live 3D Fusion coverage preview callback: `(capturedWorldLaser, liveWorldLaser, pose, isKeyframe)`. */
    @Volatile var fusionPreviewListener: ((FloatArray?, FloatArray?, RigidPose?, Boolean) -> Unit)? = null
    @Volatile var vio: VioRunner? = null
        set(value) {
            if (field !== value) {
                poseOmegaRing.clear()
                onlinePlaneResetSeq.incrementAndGet()
                resetStereoPairHistory()
            }
            field = value
            value?.focusIntrinsicsModel = focusIntrinsicsModel
            value?.setGpuLaserOffload(laserGpuAccel)
            if (value != null) {
                val uwPrimary = value.stereoVioCamera != null
                value.cam0IsoProvider = { if (uwPrimary) (uwIsoProvider?.invoke() ?: 0) else (wideIsoProvider?.invoke() ?: 0) }
                value.cam1IsoProvider = { if (uwPrimary) (wideIsoProvider?.invoke() ?: 0) else (uwIsoProvider?.invoke() ?: 0) }
            }
        }
    /** Optional sub-pixel ArUco (DICT_4X4_50) 3D tag constellation tracker. */
    @Volatile var tagTracker: TagTracker? = null
    /** Frame counter for 30 Hz Wide / 15 Hz UW ArUco cadence while applying drift at 60 Hz. */
    private var tagFrameCounter: Long = 0L
    /** When true, recording / Splat / Fusion preview prefer the 3D tag constellation pose over VIO. */
    @Volatile var preferTagPose: Boolean = false
    /** When true the engine takes its camera pose from the VIO instead of the board. */
    @Volatile var useVioPose = false
    /**
     * Auto-switch to the VIO pose lane once the board anchor is verified.
     * Off for board-locked capture: the AR overlay must stay attached to the
     * physical board. The marker-free lane becomes an explicit Phase 4 mode.
     */
    @Volatile var allowAutoArLane = false
    /** true once the board anchor is verified and the engine AR lane is active. */
    @Volatile var arLaneReady = false
    /** frames the engine actually finished (used to gate calibration captures) */
    @Volatile var framesProcessed = 0
    /** Adjustable working-distance capture gate (enforced on TrackerRecorder and surfaced in the HUD). */
    private val rangeGate = CaptureRangeGate()
    @Volatile var rangeGateEnabled = true
    @Volatile var rangeMinMm = 200.0
    @Volatile var rangeMaxMm = 550.0
    /** Reject laser 3D points farther than this depth (mm) to keep back walls out of clouds & STLs. */
    @Volatile var laserMaxDepthMm = AppSettings.DEFAULT_LASER_MAX_DEPTH_CM * 10.0
    private var laserClipScratch = FloatArray(0)
    private var afCamPtsScratch = FloatArray(0)
    private var vioCamPtsScratch = FloatArray(0)
    private var vioMergedCamScratch = FloatArray(0)
    private var stereoPlanePtsScratch = FloatArray(0)
    private var planeTriangulateScratch = FloatArray(0)
    private var focusSweepPtsScratch = FloatArray(0)
    /** True while an active Fusion / Laser-Only scan is unpaused by the user (manual Pause sets false). */
    @Volatile var recordingActive = false
        set(value) {
            if (field != value) {
                field = value
                if (!value) {
                    liveLaserDriftMonitor.reset()
                }
            }
        }
    /** Read-only live laser-plane drift & cross-pass 3D consistency monitor active during recording. */
    val liveLaserDriftMonitor = LiveLaserDriftMonitor()
    /** Mirrors `AppSettings.laserGpuAccel` (Vulkan Pass 1 offload); relaxes pre-scan heat throttle & syncs VIO pinning. */
    @Volatile var laserGpuAccel: Boolean = true
        set(value) {
            field = value
            vio?.setGpuLaserOffload(value)
        }
    @Volatile var lastRangeEval: CaptureRangeGate.Eval =
        CaptureRangeGate.Eval(CaptureRangeGate.Status.UNKNOWN, Double.NaN, true, "none")
    @Volatile var rangeSkippedFrames = 0
    @Volatile var laserColor: String = "red"
    @Volatile var laserRidgeFilterEnabled: Boolean = true
    /** Live CNN is disabled (QNN Laser CNN runs only as full-res 960x720 post-processing). */
    @Volatile var liveLaserCnnEnabled: Boolean = false
    /** Always false in post-processing-only mode; kept for telemetry compatibility. */
    val isLiveLaserCnnActive: Boolean
        get() = liveLaserCnnEnabled && laserRidgeFilterEnabled &&
            LaserCnnNpu.isLiveHardwareReady() && !laserColor.equals("auto", ignoreCase = true)
    /** Live NPU CNN telemetry for HUD and perf logging. */
    @Volatile var lastLaserCnnActive: Boolean = false
        private set
    @Volatile var lastLaserCnnMs: Double = 0.0
        private set
    @Volatile var lastLaserCnnBackend: String = "OFF"
        private set
    @Volatile var lastLaserCnnKept: Int = 0
        private set
    @Volatile var lastLaserCnnDropped: Int = 0
        private set
    @Volatile var lastLaserCnnRecovered: Int = 0
        private set
    private val cnnExecutorLazy = lazy {
        java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread({
                runCatching {
                    if (NativeLib.hasSuperVins) {
                        NativeLib.nativePinCurrentThreadToLittle("es-laser-cnn-npu", 0)
                    }
                }
                r.run()
            }, "es-laser-cnn-npu").apply { priority = Thread.MAX_PRIORITY - 1 }
        }
    }
    private val cnnExecutor by cnnExecutorLazy
    private val autoPlaneSaveExecutor = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-plane-io", 10)
                }
            }
            r.run()
        }, "es-plane-io").apply { priority = Thread.MIN_PRIORITY + 1 }
    }
    private val liveCnnProb by lazy { FloatArray(LaserCnnNpu.CNN_PIXELS) }
    private val liveCnnExcess by lazy { FloatArray(LaserCnnNpu.CNN_PIXELS) }
    private val liveCnnRecoverProb by lazy { FloatArray(LaserCnnNpu.CNN_PIXELS) }
    /** `[minU, minV, maxU, maxV, maxProbX10000]` written by GPU CNN before `cnnFuture.get()` returns. */
    private val liveCnnRoi5 = IntArray(5)
    private val curCnnRect = IntArray(4)
    private val boxLaserRect = IntArray(4)
    private var lastPreScanLaserNs = 0L
    private var prevCnnHadLaser = false
    private var prevCnnRoiX0 = 0
    private var prevCnnRoiY0 = 0
    private var prevCnnRoiX1 = 0
    private var prevCnnRoiY1 = 0
    @Volatile private var lastAutoPlaneSaveNs = 0L
    private val calibLaserPlaneFile: File = File(filesDir, "laser_plane.json")
    private var calibPlaneMtime: Long = -1L
    private var calibPlaneND: DoubleArray? = null
    private var calibPlaneEngineOk: Boolean = true
    private var lastLoggedPlaneKey: String = ""
    private var lastBoardStereoDeltaLogNs: Long = 0L
    /** Compact 140-keyframe ring buffer of pre-RS laser rays + VIO poses for online roll self-calibration. */
    private val onlinePlaneKfs = ArrayDeque<VioLaserPlaneRefiner.InputFrame>(ONLINE_PLANE_RING_CAP)
    private val onlinePlaneYawsDeg = ArrayDeque<Double>(ONLINE_PLANE_RING_CAP)
    private var onlinePlaneLastPose: RigidPose? = null
    private var onlinePlaneRef: AutoLaserPlane.PlaneModel? = null
    private val onlinePlaneInFlight = java.util.concurrent.atomic.AtomicBoolean(false)
    private var lastOnlinePlaneRefineNs = 0L
    private val onlinePlaneResetSeq = java.util.concurrent.atomic.AtomicInteger(0)
    private var seenOnlinePlaneResetSeq = 0
    /** Hard gate that suppresses all laser post-filtering, stereo triangulation, AF, and recording (Splat / Fusion Pass 1 / Laser OFF). */
    @Volatile var laserSuppressed: Boolean = false
        set(value) {
            field = value
            if (NativeLib.hasSuperVins) {
                runCatching { NativeLib.nativeSetLaserSuppressed(value) }
            }
        }
    /** Latest world->camera 4x4 row-major VIO pose (metres) for high-res Splat stills. */
    @Volatile var lastVioPose16: DoubleArray? = null
    /** Latest camera-frame angular velocity (rad/s) from 480 Hz IMU for HD still rolling-shutter BA. */
    @Volatile var lastVioOmegaCam: FloatArray? = null
    /** Latest linear speed (m/s) & angular speed (deg/s) for HD photo motion-blur gating. */
    @Volatile var lastVioSpeedMS: Double = Double.NaN
    @Volatile var lastVioOmegaDegS: Double = Double.NaN
    /** Thread-safe 64-slot ring buffer of `(tsNs, activePose16, omegaCam3)` for exact-timestamp still lookup. */
    private val poseOmegaRing = PoseOmegaRing(64)
    private var lastRecordedTagMode: TagTracker.Mode? = null

    /**
     * Queries the exact or SE(3)-interpolated `(pose16, omegaCam3)` at [tsNs] from the 64-slot
     * frame pose ring buffer (interpolates within 150 ms of bracketing frames, falls back to
     * nearest within 250 ms, else returns `null`).
     */
    fun queryRecordedPoseAndOmegaAt(tsNs: Long): Pair<DoubleArray, FloatArray>? =
        poseOmegaRing.query(tsNs)

    /** Clears recorded frame pose/omega history (e.g. on tracking reset or release). */
    fun resetPoseHistory() {
        poseOmegaRing.clear()
        onlinePlaneResetSeq.incrementAndGet()
    }
    /** Optional per-frame hook invoked on the processing thread for motion-triggered Splat stills. */
    @Volatile var splatAutoCaptureHook: ((RigidPose?) -> Unit)? = null
    /** Optional per-frame hook invoked on the processing thread with the live Wide YUV Image for 60 Hz Lucky-Frame Splat capture. */
    @Volatile var splatLiveImageHook: ((
        img: android.media.Image,
        pose: RigidPose?,
        pose16: DoubleArray?,
        omegaCam: FloatArray?,
        skewNs: Long,
        focusDiopters: Float,
    ) -> Unit)? = null
    /** Supplies hardware rolling-shutter readout duration (ns) from Camera2 CaptureResult. */
    @Volatile var rollingShutterSkewNsProvider: (() -> Long)? = null
    /** Supplies hardware rolling-shutter readout duration (ns) for physical Ultrawide from Camera2 CaptureResult. */
    @Volatile var uwRollingShutterSkewNsProvider: (() -> Long)? = null
    /** Supplies live Wide SENSOR_SENSITIVITY (ISO) from Camera2 CaptureResult. */
    @Volatile var wideIsoProvider: (() -> Int)? = null
    /** Supplies live Ultrawide SENSOR_SENSITIVITY (ISO) from Camera2 CaptureResult. */
    @Volatile var uwIsoProvider: (() -> Int)? = null

    private fun activeWideSkewSec(): Double {
        val ns = rollingShutterSkewNsProvider?.invoke() ?: 0L
        return if (ns in 1_000_000L..40_000_000L) ns * 1e-9 else 0.0
    }

    private fun activeUwSkewSec(): Double {
        val ns = uwRollingShutterSkewNsProvider?.invoke() ?: 0L
        return if (ns in 1_000_000L..40_000_000L) ns * 1e-9 else 0.0
    }
    /** Active Wide + Ultrawide logical multi-camera rig (null in single-camera mode). */
    @Volatile var stereoRig: StereoCameraRig? = null
    /** Exp 2: Run SuperVINS VIO and TagTracker on 120° Ultrawide and transform poses into Wide frame. */
    @Volatile var stereoVioOnUltrawide: Boolean = false
    /** Exp 3: Run dual-camera epipolar stereo laser triangulation against paired Ultrawide frames. */
    @Volatile var stereoLaserEnabled: Boolean = false
    /** Exp 3: When true, replace plane LASER_CAM with stereo-triangulated points even if a plane is calibrated. */
    @Volatile var stereoLaserDirect: Boolean = false
    /** When true (Board-Free Calibrate step waiting for stereo lock), run full-rate epipolar stereo every frame. */
    @Volatile var stereoPlaneCalibrating: Boolean = false
    /** Latest epipolar stereo laser result (point count + plane delta cross-check) for the HUD. */
    @Volatile var lastStereoLaser: StereoLaserTriangulator.Result? = null
    /** Calibration-free online rigid laser plane auto-fitted from live VIO-surface or Wide+UW stereo points. */
    val autoLaserPlane = AutoLaserPlane()
    /** Board-free rigid laser plane calibrator using converged SuperVINS 3D landmarks on any flat surface. */
    val vioSurfaceCalibrator = VioSurfaceLaserCalibrator()
    /** Primary live board-free 3D VIO-orbit laser-plane self-calibrator (zero dependence on sparse VIO landmarks). */
    val vioOrbitCalibrator = VioOrbitLaserCalibrator()
    /** When true (refitting/upgrading the laser plane), project VIO + LighterGlue 3D marks for OverlayView. */
    @Volatile var showPlaneRefitMarks: Boolean = false
    /** Live 60 Hz 3D-to-2D overlay of all active & memorized `PersistentVioMap` points on the model. */
    val vioMemoryOverlay = VioMemoryOverlay()
    @Volatile var showVioMemoryPoints: Boolean = false
    /** True while performing a pre-scan VIO pass around the object before starting laser capture. */
    @Volatile var preScanVioActive: Boolean = false
    private val autoPlaneStateLock = Any()
    @Volatile private var vioSurfaceFeedCounter = 0
    private var lastVioSurfaceDiagLogNs = 0L
    @Volatile private var lastVioSurfacePlaneRef: AutoLaserPlane.PlaneModel? = null
    @Volatile private var lastVioOrbitPlaneRef: AutoLaserPlane.PlaneModel? = null
    private var lastVioOrbitDiagLogNs = 0L
    /** Last confirmed GOOD VIO-based auto-plane preserved across Refit Plane to catch >8% baseline jumps. */
    @Volatile var priorGoodAutoPlane: AutoLaserPlane.PlaneModel? = null
        private set
    /**
     * Private AF-only fallback plane estimator used strictly during Board-Free Laser Calibration
     * (`showPlaneRefitMarks == true` while `autoLaserPlane.lockedPlane == null`) so `LASER_CAM` stays
     * populated for Live Laser AF (`LaserAfSpotTracker`) without locking `autoLaserPlane` or feeding VIO.
     */
    private val refitAfStereoPlane = AutoLaserPlane()
    /** True while an interactive Refit Plane candidate has solved in memory and awaits explicit Save Plane. */
    @Volatile var hasUnsavedAutoPlane: Boolean = false
        private set
    /** Non-null when a newly refitted GOOD board-free plane jumped >8% from [priorGoodAutoPlane] and awaits confirmation. */
    @Volatile var pendingBaselineJumpWarning: AutoLaserPlane.BaselineJumpWarning? = null
        private set
    @Volatile var pendingBaselineJumpPlane: AutoLaserPlane.PlaneModel? = null
        private set
    @Volatile var baselineJumpListener: ((AutoLaserPlane.BaselineJumpWarning, AutoLaserPlane.PlaneModel, AutoLaserPlane.PlaneModel) -> Unit)? = null
    val autoLaserPlaneFile: File = File(filesDir, "auto_laser_plane.json")
    val diodeOffsetFile: File = File(filesDir, "laser_diode_offset.json")
    /** Passive online estimator for the physical laser diode longitudinal offset `L_long` (mm). */
    val diodeOffsetEstimator = DiodeOffsetEstimator()
    /** True when the calibrated ChArUco `laser_plane.json` is actively supplying LASER_CAM. */
    @Volatile var usingCalibratedPlane: Boolean = false
    /** 3D VIO-anchored Scan Box & target tracker for Tracking AF & strict 3D wall crop. */
    val targetTracker = TargetTracker3D()
    /** Multi-depth VCM focus-sweep controller & optical DOF sharpness filter. */
    val focusSweep = FocusSweepController()
    @Volatile var actualFocusDioptersProvider: ((Long) -> Float)? = null
    @Volatile var maxFocusDiopters: Float = 10.0f
    @Volatile var wideFocalLengthMm: Float = 5.4f
        set(value) {
            field = value
            reloadFocusIntrinsicsModel()
        }
    @Volatile var refFocusDiopters: Float = Float.NaN
        set(value) {
            field = value
            focusSweep.refFocusDiopters = value.toDouble()
            // Keep fallback refDiopters in sync if no explicit focus curve file overrides it.
            val cur = focusIntrinsicsModel
            if (value.isFinite() && value > 0.05f && (!cur.refDiopters.isFinite() || cur.anchors.isEmpty())) {
                focusIntrinsicsModel = FocusIntrinsicsModel(
                    value.toDouble(), wideFocalLengthMm.toDouble(), cur.anchors,
                    cur.factoryInfinityFx960, cur.factoryInfinityFy960,
                )
                vio?.focusIntrinsicsModel = focusIntrinsicsModel
            }
        }
    /** Optional factory 0 D lens intrinsics (`LENS_INTRINSIC_CALIBRATION`) for automatic real-lens breathing vs Kalibr. */
    @Volatile var wideFactoryGuess: IntrinsicsGuess? = null
        set(value) {
            field = value
            reloadFocusIntrinsicsModel()
        }

    /** Multi-focus Wide intrinsics model `K(D)` (`wide_focus_curve.json`, Factory(0D)+Kalibr auto-breathing, or thin-lens fallback). */
    @Volatile var focusIntrinsicsModel: FocusIntrinsicsModel =
        FocusIntrinsicsModel.load(File(filesDir), wideFocalLengthMm.toDouble())
        private set

    fun reloadFocusIntrinsicsModel(): FocusIntrinsicsModel {
        val loaded = FocusIntrinsicsModel.load(File(filesDir), wideFocalLengthMm.toDouble(), wideFactoryGuess)
        val effectiveRef = when {
            loaded.refDiopters.isFinite() && loaded.refDiopters > 0.05 -> loaded.refDiopters
            refFocusDiopters.isFinite() && refFocusDiopters > 0.05f -> refFocusDiopters.toDouble()
            else -> Double.NaN
        }
        val model = if (effectiveRef != loaded.refDiopters) {
            FocusIntrinsicsModel(
                effectiveRef, wideFocalLengthMm.toDouble(), loaded.anchors,
                loaded.factoryInfinityFx960, loaded.factoryInfinityFy960,
            )
        } else loaded
        focusIntrinsicsModel = model
        if (effectiveRef.isFinite()) {
            focusSweep.refFocusDiopters = effectiveRef
            val effF = effectiveRef.toFloat()
            if (effectiveRef > 0.05 && (!refFocusDiopters.isFinite() || kotlin.math.abs(refFocusDiopters - effF) > 1e-4f)) {
                refFocusDiopters = effF
            }
        }
        // When a multi-focus curve covers 20–60 cm, hand its exact calibrated diopter range to
        // FocusSweepController (asymmetric [dMin-0.35 .. dMax+0.35]) AND widen fallback drift cap.
        val calRange = model.calibratedRangeDiopters
        focusSweep.calibratedRangeDiopters = calRange
        if (calRange != null && effectiveRef.isFinite()) {
            val neededHalfSpan = kotlin.math.max(
                kotlin.math.abs(effectiveRef - (calRange.first - FocusSweepController.CALIB_EXTRAP_PAD_D)),
                kotlin.math.abs((calRange.second + FocusSweepController.CALIB_EXTRAP_PAD_D) - effectiveRef),
            ).coerceIn(FocusSweepController.DEFAULT_MAX_FOCUS_DRIFT_D, 3.8)
            maxLaserFocusDriftD = neededHalfSpan
        } else {
            maxLaserFocusDriftD = FocusSweepController.DEFAULT_MAX_FOCUS_DRIFT_D
        }
        vio?.focusIntrinsicsModel = model
        return model
    }
    /** Hard VIO-safe focus cap (±D around [refFocusDiopters]) for Live Laser AF and Focus Sweep. */
    @Volatile var maxLaserFocusDriftD: Double = FocusSweepController.DEFAULT_MAX_FOCUS_DRIFT_D
        set(value) {
            field = value
            focusSweep.maxFocusDriftD = value
        }
    @Volatile var focusSweepListener: ((FocusSweepController.State) -> Unit)? = null
    /** When true (and Box AF & Focus Sweep are OFF), live laser points inside the center crosshair drive camera autofocus. */
    @Volatile var liveLaserAfEnabled: Boolean = true
    @Volatile var liveLaserAfListener: ((Float) -> Unit)? = null
    /** Center-spot Laser AF tracker with large-jump hold delay (shared with OverlayView crosshair). */
    val laserAfTracker = LaserAfSpotTracker()
    private var smoothedLiveLaserD: Double = Double.NaN

    fun resetLiveLaserAf() {
        smoothedLiveLaserD = Double.NaN
        laserAfTracker.reset()
    }
    /** When true, autofocus targets the 3D Scan Box itself instead of the live laser line. */
    @Volatile var boxAutofocusEnabled: Boolean = false
    @Volatile var boxAfListener: ((normCx: Float, normCy: Float, normHalfW: Float, normHalfH: Float, diopters: Float) -> Unit)? = null
    @Volatile var lastBoxFocusDiopters: Float = Float.NaN
        private set
    private var smoothedBoxFocusD: Double = Double.NaN

    fun resetBoxFocusSmoothing() {
        smoothedBoxFocusD = Double.NaN
        lastBoxFocusDiopters = Float.NaN
    }
    @Volatile var pendingTargetTap: Pair<Float, Float>? = null
    @Volatile var pendingBoxDepthNudgeM: Double = 0.0
    @Volatile var pendingAutoBoxCapture: ((AutoBoxFrameSnapshot) -> Unit)? = null
    @Volatile var pendingAutoBoxResetLoopMap: Boolean = false
    /** Exclusive frame hook for on-phone Full Rig Calibration (skips heavy Rust/laser/CNN work while active). */
    @Volatile var rigCalibFrameHook: ((
        wideTsNs: Long,
        wideY: ByteBuffer,
        wideStride: Int,
        wideW: Int,
        wideH: Int,
        uw: StereoLaserTriangulator.UwYuvFrame?,
    ) -> Unit)? = null
    @Volatile var sensorOrientation: Int = 90
    @Volatile var targetUpdateListener: ((TargetTracker3D.FrameUpdate?) -> Unit)? = null
    @Volatile var targetLockListener: ((TargetTracker3D.Anchor?, String) -> Unit)? = null
    @Volatile var vioRebootListener: ((Int) -> Unit)? = null
    private var lastSavedAutoPlaneRef: AutoLaserPlane.PlaneModel? = null
    private var lastLoggedAutoPlaneBaselineMm: Double = Double.NaN
    /** Live half-res 160p CREStereo depth/mask/AF/seed-cloud engine (shared with MainActivity). */
    @Volatile var stereoDepthEngine: StereoDepthEngine? = null
    @Volatile var stereoDepthEnabled: Boolean = false
    @Volatile var stereoLaserMaskEnabled: Boolean = true
    @Volatile var boardFreePlaneMode: AppSettings.BoardFreePlaneMode = AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP
    @Volatile var stereoTurntableMaskEnabled: Boolean = false
    @Volatile var stereoAccumulateSeedCloud: Boolean = false
    /** Active Camera2 HAL physical crop/zoom reported for Wide / Ultrawide streams. */
    @Volatile var wideStreamCrop: CreStereoRunner.StreamCrop? = null
    /** Optional lightweight live preview hook for the physical Ultrawide YUV stream (null when Dual Cam is OFF). */
    @Volatile var uwPreviewHook: ((StereoLaserTriangulator.UwYuvFrame) -> Unit)? = null
    @Volatile var uwStreamCrop: CreStereoRunner.StreamCrop? = null
    /** Nearest-cluster harmonic-mean focus diopters computed from triangulated laser points (works in dark laser exposure). */
    @Volatile var lastLaserFocusDiopters: Float = Float.NaN
    /** Dynamic stereo pairing window: 18.0 ms at <=30 fps (> half 33.33 ms period) and 9.5 ms at 60 fps (> half 16.67 ms period) so free-running sensor clocks never hit an anti-phase dead zone. */
    @Volatile var stereoPairMaxGapNs: Long = STEREO_PAIR_MAX_GAP_NS
        private set
    @Volatile private var targetFps: Int = 30
    private var stereoLaserCheckCounter: Int = 0

    fun updateTargetFps(targetFps: Int) {
        this.targetFps = targetFps
        stereoPairMaxGapNs = stereoPairMaxGapForFps(targetFps)
    }
    /** Latest stereo laser foreground/ghost filter counts for the HUD. */
    @Volatile var lastStereoMaskStats: StereoDepthEngine.FilterStats = StereoDepthEngine.FilterStats(0, 0, 0, 0)
    /** When true, pauses Wide cam1 in Stereo SuperVINS while laser hits inside the 3D Scan Box (false = keep Stereo VIO ON). */
    @Volatile var pauseWideVioInBoxEnabled: Boolean = AppSettings.DEFAULT_PAUSE_WIDE_VIO_IN_BOX
        set(value) {
            field = value
            if (!value) wideVioPausedByBoxLaser = false
        }
    /** True while a 3D Scan Box is active and the laser is hitting inside it (Wide VIO paused -> Mono UW VIO). */
    @Volatile var wideVioPausedByBoxLaser: Boolean = false
        private set
    /** When true, the placed 3D Scan Box acts as the authoritative 3D VIO point gate. */
    @Volatile var object3DGateEnabled: Boolean = true
    /** Reserved share (0.30..0.95) of VIO keypoints inside the 3D Scan Box. */
    @Volatile var object3DGateQuotaFrac: Float = AppSettings.DEFAULT_TRACK_ROI_QUOTA_PCT / 100f
    /** Latest 60 Hz Wide camera capture timestamp (ns) updated directly on `es-wide-drain` (0 ms laser lag). */
    @Volatile var latestWideDeliveredTsNs: Long = 0L
        private set
    private val liveBoxKLock = Any()
    private val liveBoxK4 = DoubleArray(4)
    private val liveBoxDist5 = DoubleArray(5)
    private var liveBoxW: Int = 0
    private var liveBoxH: Int = 0
    @Volatile private var liveBoxHasTagPose: Boolean = false

    /**
     * Thread-safe, ~10 us read-only 60 Hz Wide camera pose query for zero-lag 3D Scan Box
     * reprojection right inside [OverlayView.onDraw]. Uses the latest 60 Hz delivered Wide frame
     * timestamp + 480 Hz IMU propagation so the wireframe stays bolted to the live preview without
     * 50 ms laser-pipeline lag. Returns null when TagTracker owns the pose or VIO isn't ready.
     */
    fun queryLiveWidePoseForBox(
        outK4: DoubleArray,
        outDist5: DoubleArray,
        outWH2: IntArray,
        preferredWideTsNs: Long = 0L,
    ): RigidPose? {
        if (liveBoxHasTagPose) return null
        val vr = vio ?: return null
        if (!vr.tracking || !vr.initialized) return null
        val deliveredTs = latestWideDeliveredTsNs
        val tsNs = if (preferredWideTsNs > 0L && deliveredTs > 0L &&
            kotlin.math.abs(preferredWideTsNs - deliveredTs) <= 250_000_000L
        ) {
            preferredWideTsNs
        } else {
            deliveredTs
        }
        if (tsNs <= 0L) return null
        synchronized(liveBoxKLock) {
            if (liveBoxW <= 0 || liveBoxH <= 0 || liveBoxK4[0] <= 10.0) return null
            System.arraycopy(liveBoxK4, 0, outK4, 0, 4)
            System.arraycopy(liveBoxDist5, 0, outDist5, 0, 5)
            outWH2[0] = liveBoxW
            outWH2[1] = liveBoxH
        }
        val rig = stereoRig
        val vioIsUw = vr.stereoVioCamera != null && rig != null
        val qTsNs = if (vioIsUw) {
            tsNs - (vr.stereoUwMinusWideTdSec * 1e9).toLong()
        } else {
            tsNs
        }
        val p0 = vr.queryPoseAtTimestampReadOnly(qTsNs) ?: return null
        val pWide = if (vioIsUw && rig != null) {
            StereoCameraRig.transformPoseUwToWide(p0, rig.tWideFromUw)
        } else {
            p0
        }
        return RigidPose.fromRowMajor16(pWide, 1.0)
    }

    /** Thread-safe snapshot of the latest focus-corrected Wide camera K(D), Brown-Conrady dist5, and analysis WxH. */
    fun copyLiveWideCalibration(outK4: DoubleArray, outDist5: DoubleArray, outWH2: IntArray): Boolean {
        synchronized(liveBoxKLock) {
            if (liveBoxW <= 0 || liveBoxH <= 0 || liveBoxK4[0] <= 10.0) return false
            System.arraycopy(liveBoxK4, 0, outK4, 0, 4)
            System.arraycopy(liveBoxDist5, 0, outDist5, 0, 5)
            outWH2[0] = liveBoxW
            outWH2[1] = liveBoxH
            return true
        }
    }
    @Volatile var uwDeliveredFrames: Long = 0L
    @Volatile var latestUwFrame: StereoLaserTriangulator.UwYuvFrame? = null
        private set
    private val frameOmegaCam = DoubleArray(3)
    private val frameVelCam = DoubleArray(3)
    private val uwOmegaTmp = DoubleArray(3)
    private val uwVelTmp = DoubleArray(3)
    private val frameOmegaCamFloat = FloatArray(3)
    private val frameVelCamFloat = FloatArray(3)
    private val uwOmegaCamFloat = FloatArray(3)
    private val uwVelCamFloat = FloatArray(3)
    private var lastVioRebootEpoch: Int = -1

    private class WideYFrame(
        val y: ByteArray,
        val yStride: Int,
        val width: Int,
        val height: Int,
        val timestampNs: Long,
        val focusDiopters: Float,
        val u: ByteArray? = null,
        val v: ByteArray? = null,
        val uvStride: Int = 0,
        val uvPixelStride: Int = 0,
    )
    @Volatile private var latestWideForStereo: WideYFrame? = null
    @Volatile private var lastStereoPairTsNs: Long = -1L
    // Timestamped ring views over the 8-slot uwYPools / wideYPools (5/8 UW, 4/8 Wide => >=3-4 slots
    // wrap headroom) so post-laser Wide frames and incoming UW frames always find the closest exposure
    // partner even when free-running 30/60 Hz sensor clocks drift across anti-phase.
    private val uwHistory = arrayOfNulls<StereoLaserTriangulator.UwYuvFrame>(UW_HISTORY_SIZE)
    private val uwHistoryTs = LongArray(UW_HISTORY_SIZE)
    private var uwHistoryHead = 0
    private val wideHistory = arrayOfNulls<WideYFrame>(WIDE_HISTORY_SIZE)
    private val wideHistoryTs = LongArray(WIDE_HISTORY_SIZE)
    private var wideHistoryHead = 0

    private fun resetStereoPairHistory() {
        synchronized(stereoPairLock) {
            uwHistory.fill(null)
            uwHistoryTs.fill(0L)
            uwHistoryHead = 0
            wideHistory.fill(null)
            wideHistoryTs.fill(0L)
            wideHistoryHead = 0
            lastStereoPairTsNs = -1L
        }
        latestWideForStereo = null
    }

    private fun recordUwFrame(snap: StereoLaserTriangulator.UwYuvFrame) {
        synchronized(stereoPairLock) {
            val idx = uwHistoryHead
            uwHistory[idx] = snap
            uwHistoryTs[idx] = snap.timestampNs
            uwHistoryHead = (idx + 1) % UW_HISTORY_SIZE
        }
        latestUwFrame = snap
    }

    private fun recordWideForStereo(wf: WideYFrame) {
        synchronized(stereoPairLock) {
            val idx = wideHistoryHead
            wideHistory[idx] = wf
            wideHistoryTs[idx] = wf.timestampNs
            wideHistoryHead = (idx + 1) % WIDE_HISTORY_SIZE
        }
        latestWideForStereo = wf
    }

    private fun findClosestUwFrameReadOnly(
        wideTsNs: Long,
        tdUwMinusWideNs: Long,
        maxGapNs: Long,
    ): StereoLaserTriangulator.UwYuvFrame? {
        synchronized(stereoPairLock) {
            val idx = selectBestStereoPartnerIndex(
                anchorTsNs = wideTsNs,
                anchorIsUw = false,
                cam0IsUw = true,
                candidateTsNs = uwHistoryTs,
                candidateCount = UW_HISTORY_SIZE,
                tdUwMinusWideNs = tdUwMinusWideNs,
                maxGapNs = maxGapNs,
                lastClaimedTsNs = Long.MIN_VALUE,
            )
            return if (idx >= 0) uwHistory[idx] else null
        }
    }

    private fun claimBestWideForUw(uwTsNs: Long, vr: VioRunner): WideYFrame? {
        val cam0IsUw = vr.stereoVioCamera != null
        val tdDiffNs = (vr.stereoUwMinusWideTdSec * 1e9).toLong()
        synchronized(stereoPairLock) {
            val idx = selectBestStereoPartnerIndex(
                anchorTsNs = uwTsNs,
                anchorIsUw = true,
                cam0IsUw = cam0IsUw,
                candidateTsNs = wideHistoryTs,
                candidateCount = WIDE_HISTORY_SIZE,
                tdUwMinusWideNs = tdDiffNs,
                maxGapNs = stereoPairMaxGapNs,
                lastClaimedTsNs = lastStereoPairTsNs,
            )
            if (idx < 0) return null
            val wf = wideHistory[idx] ?: return null
            val pairTs = if (cam0IsUw) uwTsNs else wf.timestampNs
            if (!vr.isWithinVisualCadence(pairTs)) return null
            lastStereoPairTsNs = pairTs
            return wf
        }
    }

    private fun claimBestUwForWide(wideTsNs: Long, vr: VioRunner): StereoLaserTriangulator.UwYuvFrame? {
        val cam0IsUw = vr.stereoVioCamera != null
        val tdDiffNs = (vr.stereoUwMinusWideTdSec * 1e9).toLong()
        synchronized(stereoPairLock) {
            val idx = selectBestStereoPartnerIndex(
                anchorTsNs = wideTsNs,
                anchorIsUw = false,
                cam0IsUw = cam0IsUw,
                candidateTsNs = uwHistoryTs,
                candidateCount = UW_HISTORY_SIZE,
                tdUwMinusWideNs = tdDiffNs,
                maxGapNs = stereoPairMaxGapNs,
                lastClaimedTsNs = lastStereoPairTsNs,
            )
            if (idx < 0) return null
            val uw = uwHistory[idx] ?: return null
            val pairTs = if (cam0IsUw) uw.timestampNs else wideTsNs
            if (!vr.isWithinVisualCadence(pairTs)) return null
            lastStereoPairTsNs = pairTs
            return uw
        }
    }

    // Multi-slot YUV pools so uwDrainHandler (60 Hz) and handler (Wide processing) can run
    // concurrently with zero data races and zero per-frame Large Object Space allocations.
    private val uwYPools = Array(8) { ByteArray(0) }
    private val uwUPools = Array(8) { ByteArray(0) }
    private val uwVPools = Array(8) { ByteArray(0) }
    private val emptyUwChroma = ByteArray(0)
    private var uwPoolSlot = 0
    // 8-slot Wide ring (133 ms at 60 Hz, matching UW) so VioRunner.dispatchVisualFramePair can
    // hand buffers directly to vio-vis with zero 8.3 MB System.arraycopy on the camera thread.
    private val wideYPools = Array(8) { ByteArray(0) }
    private val wideUPools = Array(8) { ByteArray(0) }
    private val wideVPools = Array(8) { ByteArray(0) }
    private var widePoolSlot = 0
    // Dedicated 2-slot full-res (1920x1440, 2.76 MB x 2) Wide Y pool used ONLY near 5 cm / 10 deg
    // VIO keyframes so the 8-slot 960x720 stereo ring stays compact (5.5 MB) with zero GC churn.
    private val wideFullYPools = Array(2) { ByteArray(0) }
    private var wideFullPoolSlot = 0
    // 2-slot reusable YUV pools for async CREStereo dispatch and Full Rig Calibration
    // (eliminates 4.14 MB Large-Object GC churn and races against the 60 Hz UW drain ring).
    private val stereoDepthYPool = arrayOfNulls<ByteArray>(2)
    private val stereoDepthUPool = arrayOfNulls<ByteArray>(2)
    private val stereoDepthVPool = arrayOfNulls<ByteArray>(2)
    private val stereoDepthUwYPool = arrayOfNulls<ByteArray>(2)
    private val stereoDepthUwUPool = arrayOfNulls<ByteArray>(2)
    private val stereoDepthUwVPool = arrayOfNulls<ByteArray>(2)
    private var stereoDepthPoolSlot = 0
    private val rigCalibUwYPool = arrayOfNulls<ByteArray>(2)
    private val rigCalibUwUPool = arrayOfNulls<ByteArray>(2)
    private val rigCalibUwVPool = arrayOfNulls<ByteArray>(2)
    private var rigCalibUwPoolSlot = 0
    // Dedicated single-slot UW YUV copy owned exclusively by es-proc so 60 Hz uwDrainHandler
    // ring wraps can never overwrite uwSnap mid-frame (e.g. during 150+ ms ChArUco or tag solves).
    private val esProcUwYPool = arrayOfNulls<ByteArray>(1)
    private val esProcUwUPool = arrayOfNulls<ByteArray>(1)
    private val esProcUwVPool = arrayOfNulls<ByteArray>(1)
    private var lastStereoDepthSubmitNs = 0L

    private fun cloneUwIntoPool(
        uw: StereoLaserTriangulator.UwYuvFrame,
        yPool: Array<ByteArray?>,
        uPool: Array<ByteArray?>,
        vPool: Array<ByteArray?>,
        slot: Int,
    ): StereoLaserTriangulator.UwYuvFrame {
        var yDst = yPool[slot]
        if (yDst == null || yDst.size != uw.y.size) {
            yDst = ByteArray(uw.y.size)
            yPool[slot] = yDst
        }
        System.arraycopy(uw.y, 0, yDst, 0, uw.y.size)
        val uDst: ByteArray
        if (uw.u.isEmpty()) {
            uDst = emptyUwChroma
        } else {
            var uBuf = uPool[slot]
            if (uBuf == null || uBuf.size != uw.u.size) {
                uBuf = ByteArray(uw.u.size)
                uPool[slot] = uBuf
            }
            System.arraycopy(uw.u, 0, uBuf, 0, uw.u.size)
            uDst = uBuf
        }
        val vDst: ByteArray
        if (uw.v.isEmpty()) {
            vDst = emptyUwChroma
        } else {
            var vBuf = vPool[slot]
            if (vBuf == null || vBuf.size != uw.v.size) {
                vBuf = ByteArray(uw.v.size)
                vPool[slot] = vBuf
            }
            System.arraycopy(uw.v, 0, vBuf, 0, uw.v.size)
            vDst = vBuf
        }
        return StereoLaserTriangulator.UwYuvFrame(
            width = uw.width,
            height = uw.height,
            timestampNs = uw.timestampNs,
            y = yDst,
            yStride = uw.yStride,
            u = uDst,
            v = vDst,
            uvStride = uw.uvStride,
            uvPixelStride = uw.uvPixelStride,
        )
    }

    private fun trueStereoExposureGapNs(uwTsNs: Long, wideTsNs: Long, vr: VioRunner): Long {
        val tdDiffNs = (vr.stereoUwMinusWideTdSec * 1e9).toLong()
        return trueStereoExposureGapNs(uwTsNs, wideTsNs, tdDiffNs)
    }

    private data class WideYSlice(
        val bytes: ByteArray,
        val rowStride: Int,
        val width: Int,
        val height: Int,
        val fromFullPool: Boolean = false,
    )

    private fun copyWideYIntoPool(buf: ByteBuffer): ByteArray {
        val dup = buf.duplicate().also { it.rewind() }
        val n = dup.remaining()
        val slot = widePoolSlot
        widePoolSlot = (slot + 1) and 7
        var pool = wideYPools[slot]
        if (pool.size != n) {
            pool = ByteArray(n)
            wideYPools[slot] = pool
        }
        dup.get(pool)
        return pool
    }

    private fun copyWideFullYIntoPool(buf: ByteBuffer): ByteArray {
        val dup = buf.duplicate().also { it.rewind() }
        val n = dup.remaining()
        val slot = wideFullPoolSlot
        wideFullPoolSlot = (slot + 1) and 1
        var pool = wideFullYPools[slot]
        if (pool.size != n) {
            pool = ByteArray(n)
            wideFullYPools[slot] = pool
        }
        dup.get(pool)
        return pool
    }

    /**
     * Prepares Wide's Y plane for async Stereo VIO without allocating/copying full 12.5 MB
     * 4080x3060 buffers when VIO only needs `[dstW x dstH]` (`v.stereoPyrW x v.stereoPyrH`).
     * Downsamples straight from Camera2's direct [ByteBuffer] via NEON `cv::resize` into the
     * 8-slot ring whenever `width > dstW || height > dstH`, while native `1920x1440` passes
     * directly with zero downsampling loss when `dstW == 1920`. On near-keyframe 12 MP frames
     * (`useFullYPool = true`), copies the untouched full-res plane (`<= 4200x3200`) into the
     * dedicated 2-slot pool for Wide Stereo 6-DoF BA & live loop refinement.
     */
    private fun prepareWideYForVio(
        buf: ByteBuffer,
        rowStride: Int,
        width: Int,
        height: Int,
        dstW: Int = VioRunner.PYR_W,
        dstH: Int = VioRunner.PYR_H,
        allowDownsample: Boolean = true,
        useFullYPool: Boolean = false,
    ): WideYSlice {
        val largerThanTarget = width > dstW || height > dstH
        if (allowDownsample &&
            largerThanTarget &&
            buf.isDirect &&
            NativeLib.hasSuperVins
        ) {
            val slot = widePoolSlot
            widePoolSlot = (slot + 1) and 7
            val needBytes = dstW * dstH
            var pool = wideYPools[slot]
            if (pool.size != needBytes) {
                pool = ByteArray(needBytes)
                wideYPools[slot] = pool
            }
            if (NativeLib.nativeDownsampleGrayBuffer(buf, rowStride, width, height, pool, dstW, dstH)) {
                return WideYSlice(pool, dstW, dstW, dstH)
            }
        }
        val useFull = useFullYPool && largerThanTarget
        val bytes = if (useFull) copyWideFullYIntoPool(buf) else copyWideYIntoPool(buf)
        return WideYSlice(bytes, rowStride, width, height, fromFullPool = useFull)
    }

    private fun copyWideUVIntoPool(uBuf: ByteBuffer, vBuf: ByteBuffer): Pair<ByteArray, ByteArray> {
        val slot = (widePoolSlot - 1) and 7 // matches the Y slot just written by copyWideYIntoPool
        val uDup = uBuf.duplicate().also { it.rewind() }
        val vDup = vBuf.duplicate().also { it.rewind() }
        val un = uDup.remaining()
        val vn = vDup.remaining()
        var uPool = wideUPools[slot]
        if (uPool.size != un) { uPool = ByteArray(un); wideUPools[slot] = uPool }
        var vPool = wideVPools[slot]
        if (vPool.size != vn) { vPool = ByteArray(vn); wideVPools[slot] = vPool }
        uDup.get(uPool)
        vDup.get(vPool)
        return Pair(uPool, vPool)
    }

    /**
     * Secondary Camera2 ImageReader listener for the physical Ultrawide YUV stream.
     * Runs on [uwDrainHandler] (< 0.5 ms/frame) so UW ImageReader NEVER starves CamX HAL
     * buffers even when Wide ChArUco calibration blocks [handler] for 150+ ms.
     */
    val uwImageListener = ImageReader.OnImageAvailableListener { reader ->
        val img = try {
            reader.acquireLatestImage()
        } catch (_: IllegalStateException) {
            null
        } ?: return@OnImageAvailableListener
        try {
            uwDeliveredFrames++
            val p = img.planes
            val slot = uwPoolSlot
            uwPoolSlot = (slot + 1) and 7
            val yDup = p[0].buffer.duplicate().also { it.rewind() }
            val yLen = yDup.remaining()
            var yBuf = uwYPools[slot]
            if (yBuf.size != yLen) { yBuf = ByteArray(yLen); uwYPools[slot] = yBuf }
            yDup.get(yBuf)
            val vr = vio
            vr?.setCalibrationRaCoActive(showPlaneRefitMarks && !usingCalibratedPlane)
            val sde = stereoDepthEngine
            val needUwChroma = rigCalibFrameHook != null ||
                uwPreviewHook != null ||
                (!laserSuppressed && stereoLaserEnabled && stereoRig != null) ||
                (stereoDepthEnabled && sde != null && sde.enabled) ||
                (vr != null && vr.stereoVioCamera != null && vr.needsUwChromaForFrame(img.timestamp))
            val uBuf: ByteArray
            val vBuf: ByteArray
            if (needUwChroma) {
                val uDup = p[1].buffer.duplicate().also { it.rewind() }
                val uLen = uDup.remaining()
                var ub = uwUPools[slot]
                if (ub.size != uLen) { ub = ByteArray(uLen); uwUPools[slot] = ub }
                uDup.get(ub)
                val vDup = p[2].buffer.duplicate().also { it.rewind() }
                val vLen = vDup.remaining()
                var vb = uwVPools[slot]
                if (vb.size != vLen) { vb = ByteArray(vLen); uwVPools[slot] = vb }
                vDup.get(vb)
                uBuf = ub
                vBuf = vb
            } else {
                uBuf = emptyUwChroma
                vBuf = emptyUwChroma
            }
            val snap = StereoLaserTriangulator.UwYuvFrame(
                width = img.width,
                height = img.height,
                timestampNs = img.timestamp,
                y = yBuf,
                yStride = p[0].rowStride,
                u = uBuf,
                v = vBuf,
                uvStride = p[1].rowStride,
                uvPixelStride = p[1].pixelStride,
            )
            recordUwFrame(snap)
            uwPreviewHook?.invoke(snap)
            if (vr != null && vr.tracking) {
                if (vr.stereoSuperVinsRig != null) {
                    if (vr.stereoVioCamera != null && wideVioPausedByBoxLaser) {
                        // Laser is inside the 3D Scan Box -> switch off Wide stereo VIO on the fly
                        // and run pure fixed-focus Ultrawide + IMU with zero reset.
                        val claimed = if (vr.canDispatchVisualFrame(snap.timestampNs)) {
                            synchronized(stereoPairLock) {
                                if (snap.timestampNs > lastStereoPairTsNs) {
                                    lastStereoPairTsNs = snap.timestampNs
                                    true
                                } else false
                            }
                        } else false
                        if (claimed) {
                            vr.dispatchVisualFrameBytes(
                                snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs,
                                snap.u, snap.v, snap.uvStride, snap.uvPixelStride,
                                cam0ReadoutSec = activeUwSkewSec(),
                            )
                        }
                    } else {
                        // Laser is outside the 3D Scan Box (or no box) -> full Stereo VIO (UW + Wide).
                        val wf = claimBestWideForUw(snap.timestampNs, vr)
                        if (wf != null) {
                            if (vr.stereoVioCamera != null) {
                                vr.dispatchVisualFramePair(
                                    snap.y, snap.yStride, snap.width, snap.height,
                                    wf.y, wf.yStride, wf.width, wf.height,
                                    snap.timestampNs, wf.timestampNs,
                                    cam1FocusDiopters = wf.focusDiopters,
                                    u0Bytes = snap.u, v0Bytes = snap.v,
                                    uv0Stride = snap.uvStride, uv0PixStride = snap.uvPixelStride,
                                    cam0ReadoutSec = activeUwSkewSec(),
                                    cam1ReadoutSec = activeWideSkewSec(),
                                )
                            } else {
                                vr.dispatchVisualFramePair(
                                    wf.y, wf.yStride, wf.width, wf.height,
                                    snap.y, snap.yStride, snap.width, snap.height,
                                    wf.timestampNs, snap.timestampNs,
                                    u0Bytes = wf.u, v0Bytes = wf.v,
                                    uv0Stride = wf.uvStride, uv0PixStride = wf.uvPixelStride,
                                    cam0ReadoutSec = activeWideSkewSec(),
                                    cam1ReadoutSec = activeUwSkewSec(),
                                    cam0FocusDiopters = wf.focusDiopters,
                                )
                            }
                        }
                    }
                } else if (stereoVioOnUltrawide && vr.stereoVioCamera != null) {
                    // Mono UW VIO: dispatch UW directly on arrival.
                    vr.dispatchVisualFrameBytes(
                        snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs,
                        snap.u, snap.v, snap.uvStride, snap.uvPixelStride,
                        cam0ReadoutSec = activeUwSkewSec(),
                    )
                }
            }
        } catch (t: Throwable) {
            Log.w(TAG, "UW frame receive failed", t)
        } finally {
            img.close()
        }
    }

    fun applyRangeSettings(st: AppSettings, targetFocusMm: Double, laserEnabled: Boolean = true) {
        val tolMm = st.captureToleranceCm * 10.0
        rangeGateEnabled = st.captureRangeEnabled && laserEnabled
        rangeMinMm = (targetFocusMm - tolMm).coerceAtLeast(80.0)
        rangeMaxMm = (targetFocusMm + tolMm).coerceAtLeast(rangeMinMm + 40.0)
        laserMaxDepthMm = (st.laserMaxDepthCm * 10.0).coerceIn(250.0, 1100.0)
        laserColor = st.laserColor
    }

    /** Loads a previously stereo-locked rigid laser plane from disk if present. */
    fun loadSavedAutoLaserPlane(): AutoLaserPlane.PlaneModel? {
        val loadedDiode = diodeOffsetEstimator.loadFromFile(diodeOffsetFile)
        if (loadedDiode.isFinite()) {
            Log.i(TAG, "Loaded saved DiodeOffset: L_long=%+.1fmm".format(java.util.Locale.US, loadedDiode))
        }
        val loaded = autoLaserPlane.loadFromFile(autoLaserPlaneFile)
        if (loaded != null) {
            hasUnsavedAutoPlane = false
            lastSavedAutoPlaneRef = loaded
            lastLoggedAutoPlaneBaselineMm = loaded.baselineMm
            if (loaded.source != AutoLaserPlane.SOURCE_STEREO) {
                priorGoodAutoPlane = loaded
            }
            Log.i(
                TAG,
                "Loaded saved AutoLaserPlane: baseline=%.1fmm mad=%.2fmm n=(%.3f,%.3f,%.3f)".format(
                    java.util.Locale.US,
                    loaded.baselineMm, loaded.residualMadMm, loaded.nx, loaded.ny, loaded.nz,
                ),
            )
        }
        return loaded
    }

    /** Clears the locked rigid laser plane in memory (and on disk when [preservePriorGood] is false) so VIO-orbit re-fits fresh. */
    fun clearAutoLaserPlane(preservePriorGood: Boolean = true) {
        synchronized(autoPlaneStateLock) {
            onlinePlaneResetSeq.incrementAndGet()
            val curLocked = autoLaserPlane.lockedPlane
            if (preservePriorGood) {
                if (pendingBaselineJumpWarning == null && !hasUnsavedAutoPlane) {
                    val curSaved = curLocked?.takeIf {
                        it.source != AutoLaserPlane.SOURCE_STEREO
                    }
                    if (curSaved != null) {
                        priorGoodAutoPlane = curSaved
                    }
                }
            } else {
                priorGoodAutoPlane = null
            }
            refitAfStereoPlane.reset()
            if (preservePriorGood && curLocked != null) {
                // Keep a private AF-only depth plane across Refit Plane (even if the prior plane was
                // SOURCE_STEREO) so Live Laser AF never loses 3D LASER_CAM points when refit starts.
                refitAfStereoPlane.seedPlane(curLocked)
            }
            hasUnsavedAutoPlane = false
            pendingBaselineJumpWarning = null
            pendingBaselineJumpPlane = null
            autoLaserPlane.reset()
            diodeOffsetEstimator.reset()
            vioSurfaceCalibrator.reset()
            vioOrbitCalibrator.reset()
            vioSurfaceFeedCounter = 0
            lastVioSurfacePlaneRef = null
            lastVioOrbitPlaneRef = null
            stereoLaserCheckCounter = 0
            lastSavedAutoPlaneRef = null
            lastLoggedAutoPlaneBaselineMm = Double.NaN
        }
        handler.post {
            if (handle != 0L && autoLaserPlane.lockedPlane == null) {
                runCatching { NativeLib.nativeSetLaserPlane(handle, 0.0, 0.0, 0.0, 0.0, false) }
            }
        }
        if (!preservePriorGood) {
            runCatching { autoLaserPlaneFile.delete() }
            runCatching { diodeOffsetFile.delete() }
        }
    }

    /**
     * Explicitly saves and locks the currently calibrated board-free laser plane to
     * `auto_laser_plane.json`, clears any baseline-jump warning, and resets interactive refit
     * buffers so subsequent camera motion cannot overwrite it. Returns the saved plane or `null`.
     */
    fun saveAndLockAutoLaserPlane(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
        onlinePlaneResetSeq.incrementAndGet()
        val candidate = autoLaserPlane.lockedPlane
            ?: vioOrbitCalibrator.lockedPlane
            ?: vioSurfaceCalibrator.lockedPlane
            ?: pendingBaselineJumpPlane
            ?: return null
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        autoLaserPlane.seedPlane(candidate)
        val saved = autoLaserPlane.lockedPlane ?: candidate
        val ok = autoLaserPlane.saveToFile(autoLaserPlaneFile)
        if (!ok) {
            Log.e(TAG, "Failed to save auto_laser_plane.json (B=%.2fmm)".format(java.util.Locale.US, saved.baselineMm))
            return null
        }
        if (saved.source != AutoLaserPlane.SOURCE_STEREO) {
            priorGoodAutoPlane = saved
        }
        hasUnsavedAutoPlane = false
        refitAfStereoPlane.reset()
        vioSurfaceCalibrator.reset()
        vioOrbitCalibrator.reset()
        vioSurfaceFeedCounter = 0
        lastVioSurfacePlaneRef = saved
        lastVioOrbitPlaneRef = saved
        lastSavedAutoPlaneRef = saved
        lastLoggedAutoPlaneBaselineMm = saved.baselineMm
        lastAutoPlaneSaveNs = System.nanoTime()
        Log.i(
            TAG,
            "Saved & locked AutoLaserPlane [%s · %s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm".format(
                java.util.Locale.US,
                saved.qualityGrade().label, saved.source,
                saved.baselineMm, saved.yawDeg, saved.rollDeg, saved.residualMadMm,
            ),
        )
        saved
    }

    /** Cancels an active Refit Plane session, restoring [priorGoodAutoPlane] (or disk file) cleanly. */
    fun cancelAutoLaserPlaneRefit(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
        onlinePlaneResetSeq.incrementAndGet()
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        hasUnsavedAutoPlane = false
        refitAfStereoPlane.reset()
        vioSurfaceCalibrator.reset()
        vioOrbitCalibrator.reset()
        vioSurfaceFeedCounter = 0
        val restored = restorePriorGoodAutoPlane() ?: loadSavedAutoLaserPlane()
        if (restored == null) {
            autoLaserPlane.reset()
            lastVioSurfacePlaneRef = null
            lastVioOrbitPlaneRef = null
            lastSavedAutoPlaneRef = null
            handler.post {
                if (handle != 0L && autoLaserPlane.lockedPlane == null) {
                    runCatching { NativeLib.nativeSetLaserPlane(handle, 0.0, 0.0, 0.0, 0.0, false) }
                }
            }
        }
        restored
    }

    /** Clears an unconfirmed baseline-jump dialog dismissal (Back / outside tap) without deadlocking future solves. */
    fun dismissPendingBaselineJumpWarning() = synchronized(autoPlaneStateLock) {
        if (pendingBaselineJumpWarning != null) {
            pendingBaselineJumpWarning = null
            pendingBaselineJumpPlane = null
            val prior = priorGoodAutoPlane
            if (prior != null && !showPlaneRefitMarks) {
                autoLaserPlane.seedPlane(prior)
                lastVioOrbitPlaneRef = prior
            }
        }
    }

    /** Confirms a >8% baseline-jumped board-free plane (e.g. after moving the laser on a new rig) and persists it. */
    fun confirmBaselineJumpPlane() = synchronized(autoPlaneStateLock) {
        onlinePlaneResetSeq.incrementAndGet()
        val candidate = pendingBaselineJumpPlane ?: autoLaserPlane.lockedPlane
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        if (candidate != null) {
            if (candidate.source != AutoLaserPlane.SOURCE_STEREO &&
                candidate.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD
            ) {
                priorGoodAutoPlane = candidate
            }
            autoLaserPlane.seedPlane(candidate)
            hasUnsavedAutoPlane = false
            lastSavedAutoPlaneRef = candidate
            lastLoggedAutoPlaneBaselineMm = candidate.baselineMm
            lastAutoPlaneSaveNs = System.nanoTime()
            runCatching {
                autoPlaneSaveExecutor.execute {
                    autoLaserPlane.saveToFile(autoLaserPlaneFile)
                }
            }
        }
    }

    /** Restores the backed-up prior GOOD auto-plane after a scale-drifted Refit Plane attempt. */
    fun restorePriorGoodAutoPlane(): AutoLaserPlane.PlaneModel? = synchronized(autoPlaneStateLock) {
        val prior = priorGoodAutoPlane ?: return null
        onlinePlaneResetSeq.incrementAndGet()
        pendingBaselineJumpWarning = null
        pendingBaselineJumpPlane = null
        hasUnsavedAutoPlane = false
        vioSurfaceCalibrator.reset()
        vioOrbitCalibrator.reset()
        vioSurfaceFeedCounter = 0
        lastVioSurfacePlaneRef = prior
        lastVioOrbitPlaneRef = prior
        autoLaserPlane.seedPlane(prior)
        lastSavedAutoPlaneRef = prior
        lastLoggedAutoPlaneBaselineMm = prior.baselineMm
        lastAutoPlaneSaveNs = System.nanoTime()
        runCatching {
            autoPlaneSaveExecutor.execute {
                autoLaserPlane.saveToFile(autoLaserPlaneFile)
            }
        }
        prior
    }

    /** Manually triggers an immediate 6-DoF Global Visual BA + 3-DoF laser plane solve on buffered orbit frames. */
    fun triggerVioOrbitGlobalBaSolve(): Boolean {
        val vr = vio ?: return false
        if (!vr.initialized || recordingActive || usingCalibratedPlane) return false
        val orbitSeed = autoLaserPlane.lockedPlane
            ?: priorGoodAutoPlane
            ?: vioSurfaceCalibrator.lockedPlane
        val dispatchResetSeq = onlinePlaneResetSeq.get()
        val dispatchRefitMarks = showPlaneRefitMarks
        return vioOrbitCalibrator.triggerGlobalBaSolveAsync(
            seedPlane = orbitSeed,
            poseGraphDeltas6DoFProvider = { vr.exportPoseGraphDeltas6DoF() },
            fastGlobalBaProvider = {
                val sh = vr.snapshotGlobalVisualBa()
                val res = if (sh != 0L) VioRunner.solveFastLiveGlobalBaSnapshot(sh) else null
                val d = res?.deltas6DoF
                if (d != null) VioOrbitLaserCalibrator.FastBaBundle(d, res.optPointsWorldM) else null
            },
            onSolved = { orbitPlane ->
                handler.post { applyVioOrbitPlaneLocked(orbitPlane, dispatchResetSeq, dispatchRefitMarks) }
            },
        )
    }

    /**
     * Auto-syncs a verified 1.000x-scale Post-BA [VioLaserPlaneRefiner] solution back onto the
     * live [autoLaserPlane] and `auto_laser_plane.json` so subsequent scans start from the exact
     * physical laser sheet.
     */
    fun applyPostBaRefinedAutoPlane(refined: AutoLaserPlane.PlaneModel) {
        handler.post {
            if (recordingActive || usingCalibratedPlane || showPlaneRefitMarks) return@post
            pendingBaselineJumpWarning = null
            pendingBaselineJumpPlane = null
            hasUnsavedAutoPlane = false
            autoLaserPlane.seedPlane(refined)
            lastVioOrbitPlaneRef = refined
            lastSavedAutoPlaneRef = refined
            lastLoggedAutoPlaneBaselineMm = refined.baselineMm
            lastAutoPlaneSaveNs = System.nanoTime()
            if (refined.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                priorGoodAutoPlane = refined
            }
            onlinePlaneResetSeq.incrementAndGet()
            runCatching {
                autoPlaneSaveExecutor.execute {
                    autoLaserPlane.saveToFile(autoLaserPlaneFile)
                }
            }
            Log.i(
                TAG,
                "Auto-synced Post-BA refined laser plane [%s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm".format(
                    java.util.Locale.US,
                    refined.qualityGrade().label,
                    refined.baselineMm, refined.yawDeg, refined.rollDeg, refined.residualMadMm,
                ),
            )
        }
    }

    private fun applyVioOrbitPlaneLocked(
        orbitPlane: AutoLaserPlane.PlaneModel,
        expectedResetSeq: Int,
        wasRefitSession: Boolean,
    ) {
        var warningToFire: Triple<AutoLaserPlane.BaselineJumpWarning, AutoLaserPlane.PlaneModel, AutoLaserPlane.PlaneModel>? = null
        synchronized(autoPlaneStateLock) {
            if (onlinePlaneResetSeq.get() != expectedResetSeq) return
            if (wasRefitSession && !showPlaneRefitMarks) return
            if (recordingActive || usingCalibratedPlane || (!showPlaneRefitMarks && pendingBaselineJumpWarning != null)) return
            if (orbitPlane === lastVioOrbitPlaneRef) return
            val curLocked = autoLaserPlane.lockedPlane
            if (curLocked != null && curLocked.source == AutoLaserPlane.SOURCE_VIO_ORBIT &&
                curLocked.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD &&
                orbitPlane.qualityGrade() != AutoLaserPlane.QualityGrade.GOOD
            ) {
                return
            }
            if (showPlaneRefitMarks) {
                // Interactive Refit Plane session: keep the solved candidate live in memory and wait
                // for the user's explicit "Save Plane" tap (never clobber disk or pop up a jump modal
                // against a previous mount seating when the user intentionally chose Refit Plane).
                lastVioOrbitPlaneRef = orbitPlane
                autoLaserPlane.seedPlane(orbitPlane)
                hasUnsavedAutoPlane = true
                pendingBaselineJumpWarning = null
                pendingBaselineJumpPlane = null
            } else {
                val prior = priorGoodAutoPlane
                val jump = if (orbitPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD && prior != null) {
                    AutoLaserPlane.checkBaselineJump(prior.baselineMm, orbitPlane.baselineMm)
                } else null
                if (jump != null && prior != null) {
                    // Do NOT seed the unconfirmed jumped plane before user confirmation.
                    pendingBaselineJumpWarning = jump
                    pendingBaselineJumpPlane = orbitPlane
                    Log.w(TAG, jump.message())
                    warningToFire = Triple(jump, prior, orbitPlane)
                } else {
                    lastVioOrbitPlaneRef = orbitPlane
                    autoLaserPlane.seedPlane(orbitPlane)
                    pendingBaselineJumpWarning = null
                    pendingBaselineJumpPlane = null
                    if (orbitPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                        priorGoodAutoPlane = orbitPlane
                    }
                    if (orbitPlane.residualMadMm <= 3.8) {
                        hasUnsavedAutoPlane = false
                        lastSavedAutoPlaneRef = orbitPlane
                        lastAutoPlaneSaveNs = System.nanoTime()
                        runCatching {
                            autoPlaneSaveExecutor.execute {
                                autoLaserPlane.saveToFile(autoLaserPlaneFile)
                            }
                        }
                    }
                }
            }
        }
        warningToFire?.let { (jump, prior, cand) -> baselineJumpListener?.invoke(jump, prior, cand) }
        Log.i(
            TAG,
            "VioOrbitLaserCalibrator locked [%s]: B=%.2fmm yaw=%+.2fdeg roll=%+.2fdeg err=%.2fmm az=%.0fdeg bins=%d f=%d n=(%.4f,%.4f,%.4f)".format(
                java.util.Locale.US,
                orbitPlane.qualityGrade().label,
                orbitPlane.baselineMm, orbitPlane.yawDeg, orbitPlane.rollDeg,
                orbitPlane.residualMadMm,
                if (orbitPlane.azimuthSpanDeg.isFinite()) orbitPlane.azimuthSpanDeg else -1.0,
                orbitPlane.activeBins, orbitPlane.framesAccepted,
                orbitPlane.nx, orbitPlane.ny, orbitPlane.nz,
            ),
        )
    }

    fun resetRangeGate() {
        rangeGate.reset()
        rangeSkippedFrames = 0
    }

    // Instrumentation: rates and per-stage times, logged once a second while frames run.
    private val deliveredFrames = java.util.concurrent.atomic.AtomicLong(0L)
    private var lastLogNs = 0L
    private var lastLogDelivered = 0L
    private var lastLogProcessed = 0L
    private var lastBoardMs = 0.0
    private var lastLaserMs = 0.0
    private var lastStLaserMs = 0.0
    private var lastUwGateMs = 0.0
    @Volatile private var lastUwGate: StereoLaserTriangulator.UwPlaneGateResult? = null
    private var lastFilterMs = 0.0
    private var lastSnapMs = 0.0
    private var lastEngMs = 0.0
    private var lastVioMs = 0.0
    private var lastRestMs = 0.0
    private var lastArLane = 0
    private val vioK = DoubleArray(11)
    private var handle = 0L
    @Volatile private var desiredSkipBoard: Boolean = true
    private var loggedW = 0
    private var loggedH = 0

    init {
        if (NativeLib.hasSuperVins) {
            // Pin 60 Hz camera drain threads across DRAIN_IO (LITTLE + BIG_VIO) at nice -2 so
            // 200+ ms pose-graph loop-closure + disk-recording bursts on LITTLE never cause CamX
            // IS_ALGO frame drops, while nice -2 stays strictly below PyrLK (-6 / -5) on BIG_VIO.
            wideDrainHandler.post { runCatching { NativeLib.nativePinCurrentThreadToDrainIo("es-wide-drain", -2) } }
            uwDrainHandler.post { runCatching { NativeLib.nativePinCurrentThreadToDrainIo("es-uw-drain", -2) } }
        }
        handler.post {
            try {
                // Pin es-proc (and the 3 Rayon laser workers it spawns) to the 4-core BIG cluster
                // (e.g. Fold5 cpu3..6 @ 2.80 GHz) so all 3 Rayon workers run in true parallel with
                // zero 4-on-1 thrashing, leaving PRIME (cpu7 @ 3.36 GHz) exclusively for vio-vis
                // and LITTLE (cpu0..2) for Ceres / loop / IMU / drains.
                if (NativeLib.hasSuperVins) {
                    runCatching { NativeLib.nativePinCurrentThreadToBig("es-proc") }
                }
                handle = NativeLib.nativeCreate(filesDir)
                if (handle != 0L) {
                    val msg = NativeLib.nativeCommand(handle, Cmd.SKIP_BOARD.code, if (desiredSkipBoard) "1" else "0")
                    Log.i(TAG, "init skipBoard=$desiredSkipBoard -> $msg")
                }
            } catch (e: RuntimeException) {
                report("native core failed to start: ${e.message}")
            }
        }
    }

    /** Persist and apply ChArUco board-detection skip flag even across async engine startup. */
    fun setSkipBoard(skip: Boolean) {
        desiredSkipBoard = skip
        handler.post {
            if (handle == 0L) return@post
            try {
                val msg = NativeLib.nativeCommand(handle, Cmd.SKIP_BOARD.code, if (desiredSkipBoard) "1" else "0")
                Log.i(TAG, "setSkipBoard($desiredSkipBoard) -> $msg")
            } catch (e: RuntimeException) {
                report(e.message ?: "skip_board failed")
            }
        }
    }

    fun configure(json: String) = handler.post {
        if (handle == 0L) return@post
        try {
            NativeLib.nativeConfigure(handle, json)
            calibPlaneMtime = -1L
            calibPlaneEngineOk = true
            lastLoggedPlaneKey = ""
            pullMessages()
        } catch (e: RuntimeException) {
            report(e.message ?: "configure failed")
        }
    }

    fun command(cmd: Cmd, arg: String? = null, done: (String) -> Unit = {}) = handler.post {
        if (handle == 0L) return@post
        val msg = try {
            NativeLib.nativeCommand(handle, cmd.code, arg)
        } catch (e: RuntimeException) {
            e.message ?: "command failed"
        }
        Log.i(TAG, "command($cmd) -> $msg")
        pullMessages()
        main.post { done(msg) }
    }

    override fun onImageAvailable(reader: ImageReader) {
        val img = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            null // reader closed by a resolution switch
        } ?: return
        latestWideDeliveredTsNs = img.timestamp
        deliveredFrames.incrementAndGet()
        // Decouple 60 Hz Stereo/Wide VIO frame pairing & dispatch directly onto `es-wide-drain`
        // (~0.3 ms sequential Y copy into 8-slot `wideYPools`, symmetric with `uwImageListener` on
        // `es-uw-drain`) BEFORE `es-proc` runs laser extraction — so VIO stays locked at 57-60 Hz
        // even when `es-proc` spends 15-40 ms on a live laser frame!
        if (rigCalibFrameHook == null) {
            val vr = vio
            if (vr != null && vr.tracking) {
                dispatchFallbackVioVisualFrame(img, vr)
            }
        }
        if (Looper.myLooper() != thread.looper) {
            // Fast non-blocking 1-slot latest-frame handoff on wideDrainHandler:
            //  - Holds at most 1 pending newest Image (+ 1 active on es-proc = 2/8 Gralloc buffers),
            //    immediately closing any older unconsumed frame in < 0.02 ms so CamX HAL NEVER starves.
            //  - Unlike drop-on-busy, es-proc immediately starts the newest pending frame on finish
            //    with ZERO idle gap (prevents 17 ms processing from quantizing 60 fps down to 30 fps!).
            val shouldPost: Boolean
            val dropped: android.media.Image?
            synchronized(widePendingLock) {
                dropped = pendingWideImage
                pendingWideImage = img
                shouldPost = !wideDrainScheduled
                if (shouldPost) wideDrainScheduled = true
            }
            dropped?.close()
            if (shouldPost) {
                val posted = handler.post { drainPendingWideImages() }
                if (!posted) {
                    val leftover = synchronized(widePendingLock) {
                        wideDrainScheduled = false
                        pendingWideImage.also { pendingWideImage = null }
                    }
                    leftover?.close()
                }
            }
            return
        }
        processWideImage(img)
    }

    private fun drainPendingWideImages() {
        val next = synchronized(widePendingLock) {
            val img = pendingWideImage
            pendingWideImage = null
            if (img == null) {
                wideDrainScheduled = false
            }
            img
        } ?: return
        try {
            processWideImage(next)
        } finally {
            // Yield back to es-proc's Looper after every frame so queued commands (PLANE_START,
            // CALIB_START, setSkipBoard, configure, release) are NEVER starved when frame time
            // exceeds the 16.6 ms 60 fps camera period, while still keeping 0 ms idle gap.
            val shouldRepost = synchronized(widePendingLock) {
                if (pendingWideImage != null) {
                    wideDrainScheduled = true
                    true
                } else {
                    wideDrainScheduled = false
                    false
                }
            }
            if (shouldRepost) {
                val posted = handler.post { drainPendingWideImages() }
                if (!posted) {
                    val leftover = synchronized(widePendingLock) {
                        wideDrainScheduled = false
                        pendingWideImage.also { pendingWideImage = null }
                    }
                    leftover?.close()
                }
            }
        }
    }

    private fun processWideImage(img: android.media.Image) {
        var cnnFuture: java.util.concurrent.Future<Double>? = null
        try {
            val p = img.planes
            val rigHook = rigCalibFrameHook
            if (rigHook != null) {
                val uwSnap = latestUwFrame?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= 45_000_000L }
                    ?.let { uw ->
                        val slot = rigCalibUwPoolSlot
                        rigCalibUwPoolSlot = 1 - slot
                        cloneUwIntoPool(uw, rigCalibUwYPool, rigCalibUwUPool, rigCalibUwVPool, slot)
                    }
                rigHook.invoke(img.timestamp, p[0].buffer, p[0].rowStride, img.width, img.height, uwSnap)
                return
            }
            if (handle == 0L) return
            val cycle0 = System.nanoTime()
            if (!laserSuppressed && isLiveLaserCnnActive) {
                // Pipeline Hexagon HTP NPU inference (~4.3 ms) concurrently while CPU runs VIO + TagTracker + laser.rs.
                // Safe: DirectByteBuffer reads are read-only and `finally` awaits completion before `img.close()`.
                val isGreenCnn = laserColor.equals("green", ignoreCase = true)
                val yP = p[0]; val uP = p[1]; val vP = p[2]
                val yBuf = yP.buffer; val uBuf = uP.buffer; val vBuf = vP.buffer
                val yStr = yP.rowStride; val uvStr = uP.rowStride; val uvPix = uP.pixelStride
                val wCnn = img.width; val hCnn = img.height
                cnnFuture = runCatching {
                    cnnExecutor.submit(java.util.concurrent.Callable {
                        LaserCnnNpu.segmentYuv(
                            yBuf, uBuf, vBuf, yStr, uvStr, uvPix, wCnn, hCnn,
                            isGreenCnn, liveCnnProb, liveCnnExcess, liveCnnRoi5,
                        )
                    })
                }.getOrNull()
            }
            if (img.width != loggedW || img.height != loggedH) {
                loggedW = img.width
                loggedH = img.height
                Log.i(TAG, "frames ${img.width}x${img.height}: y stride ${p[0].rowStride}, " +
                    "uv stride ${p[1].rowStride} pixel stride ${p[1].pixelStride}")
            }
            val out = results.writeBuffer()
            var arPose: DoubleArray? = null
            var frameVioPose: DoubleArray? = null
            var frameVioPoseUw: DoubleArray? = null
            var haveVioTwist = false
            val rig = stereoRig
            val vr = vio
            val vioIsUw = vr != null && vr.stereoVioCamera != null && rig != null
            // Align UW VIO IMU propagation to Wide's exact exposure midpoint:
            //   t_imu_wide = ts_wide + td_Wide = (ts_wide - (td_UW - td_Wide)) + td_UW.
            val wideVioQueryTsNs = if (vioIsUw && vr != null) {
                img.timestamp - (vr.stereoUwMinusWideTdSec * 1e9).toLong()
            } else {
                img.timestamp
            }
            val tVio0 = System.nanoTime()
            frameOmegaCam.fill(0.0)
            frameVelCam.fill(0.0)
            if (vr != null && vr.tracking) {
                try {
                    if (vioIsUw && rig != null) {
                        uwOmegaTmp.fill(0.0)
                        uwVelTmp.fill(0.0)
                        val poseUw = vr.getPoseAndTwistAtFrame(wideVioQueryTsNs, uwOmegaTmp, uwVelTmp)
                        if (poseUw != null) {
                            frameVioPoseUw = poseUw
                            frameVioPose = StereoCameraRig.transformPoseUwToWide(poseUw, rig.tWideFromUw)
                            StereoCameraRig.transformTwistUwToWide(
                                uwOmegaTmp, uwVelTmp, rig.tWideFromUw, frameOmegaCam, frameVelCam,
                            )
                            haveVioTwist = true
                        }
                    } else {
                        frameVioPose = vr.getPoseAndTwistAtFrame(img.timestamp, frameOmegaCam, frameVelCam)
                        haveVioTwist = frameVioPose != null
                    }
                    if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
                        lastVioOmegaCam = floatArrayOf(
                            frameOmegaCam[0].toFloat(),
                            frameOmegaCam[1].toFloat(),
                            frameOmegaCam[2].toFloat(),
                        )
                    }
                } catch (e: RuntimeException) {
                    Log.w(TAG, "VIO pose query failed", e)
                }
            }
            val vioCallMs = (System.nanoTime() - tVio0) / 1e6
            val tt = tagTracker
            if (vr !== lastVio) {
                lastVio = vr
                lastVioRebootEpoch = vr?.rebootEpoch ?: -1
                poseOmegaRing.clear()
                clearOnlinePlaneRing()
                if (arLane) {
                    arLane = false
                    arLaneReady = false
                    useVioPose = false
                    sendArMode(false)
                }
                anchorSet = false
                anchorGood = 0
            } else if (vr != null) {
                val curRebootEpoch = vr.rebootEpoch
                if (lastVioRebootEpoch >= 0 && curRebootEpoch != lastVioRebootEpoch) {
                    Log.w(
                        TAG,
                        "VIO reboot detected (epoch $lastVioRebootEpoch -> $curRebootEpoch) — resetting hybrid tag constellation & pose ring",
                    )
                    lastVioRebootEpoch = curRebootEpoch
                    poseOmegaRing.clear()
                    clearOnlinePlaneRing()
                    if (tt != null && tt.mode == TagTracker.Mode.VIO_PLUS_TAGS) {
                        tt.reset()
                    }
                    if ((tt == null || tt.mode != TagTracker.Mode.TAGS_ONLY) && targetTracker.isLocked) {
                        targetTracker.clear()
                        wideVioPausedByBoxLaser = false
                        targetLockListener?.invoke(null, "3D box cleared (VIO reboot)")
                    }
                    vioRebootListener?.invoke(curRebootEpoch)
                    if (arLane) {
                        arLane = false
                        arLaneReady = false
                        useVioPose = false
                        sendArMode(false)
                    }
                    anchorSet = false
                    anchorGood = 0
                } else if (lastVioRebootEpoch < 0) {
                    lastVioRebootEpoch = curRebootEpoch
                }
            }
            val twistFinite = haveVioTwist && frameOmegaCam.all(Double::isFinite) && frameVelCam.all(Double::isFinite)
            if (twistFinite) {
                frameOmegaCamFloat[0] = frameOmegaCam[0].toFloat()
                frameOmegaCamFloat[1] = frameOmegaCam[1].toFloat()
                frameOmegaCamFloat[2] = frameOmegaCam[2].toFloat()
                frameVelCamFloat[0] = frameVelCam[0].toFloat()
                frameVelCamFloat[1] = frameVelCam[1].toFloat()
                frameVelCamFloat[2] = frameVelCam[2].toFloat()
                lastVioSpeedMS = kotlin.math.sqrt(
                    frameVelCam[0] * frameVelCam[0] + frameVelCam[1] * frameVelCam[1] + frameVelCam[2] * frameVelCam[2],
                )
                lastVioOmegaDegS = Math.toDegrees(
                    kotlin.math.sqrt(
                        frameOmegaCam[0] * frameOmegaCam[0] + frameOmegaCam[1] * frameOmegaCam[1] + frameOmegaCam[2] * frameOmegaCam[2],
                    ),
                )
            } else {
                frameOmegaCamFloat.fill(0f)
                frameVelCamFloat.fill(0f)
                lastVioSpeedMS = Double.NaN
                lastVioOmegaDegS = Double.NaN
            }
            val wideSkewNs = rollingShutterSkewNsProvider?.invoke() ?: 0L
            val wideSkewSec = if (wideSkewNs in 1_000_000L..40_000_000L) wideSkewNs * 1e-9 else 0.0
            val uwSkewNs = uwRollingShutterSkewNsProvider?.invoke() ?: 0L
            val uwSkewSec = if (uwSkewNs in 1_000_000L..40_000_000L) uwSkewNs * 1e-9 else 0.0

            // Run TagTracker BEFORE the Rust engine so live AR poses, pose16, cloud.ply,
            // liveMeshListener, TrackerRecorder, and SplatCaptureSession all receive the
            // exact same synchronous tag-anchored pose.
            // Only clone the 4.15 MB UW snapshot onto `es-proc` when an active `es-proc` pixel
            // consumer (UW tag fallback, active stereo laser, CREStereo, or box-paused Wide VIO)
            // actually reads `uwSnap` pixels — saving ~249 MB/s of memcpy traffic during VIO!
            val tdSnapNs = ((vr?.stereoUwMinusWideTdSec ?: 0.0) * 1e9).toLong()
            val uwCandidate = findClosestUwFrameReadOnly(img.timestamp, tdSnapNs, 45_000_000L)
                ?: latestUwFrame?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= 45_000_000L }
            val sdeEarly = stereoDepthEngine
            val needRefitAfStereoSeedEarly = shouldRunRefitAfStereoSeed(
                showPlaneRefitMarks = showPlaneRefitMarks && !usingCalibratedPlane,
                activeAutoPlane = autoLaserPlane.lockedPlane,
                priorGoodPlane = priorGoodAutoPlane,
                refitAfPlane = refitAfStereoPlane.lockedPlane,
            )
            val skipUwForRefit = showPlaneRefitMarks && !usingCalibratedPlane &&
                vr != null && vr.initialized && !needRefitAfStereoSeedEarly
            val needEsProcUwPixels = (tt != null && tt.enabled && rig != null) ||
                (!laserSuppressed && stereoLaserEnabled && rig != null && !skipUwForRefit) ||
                (stereoDepthEnabled && sdeEarly != null && sdeEarly.enabled && rig != null) ||
                wideVioPausedByBoxLaser
            val uwSnap = if (needEsProcUwPixels && uwCandidate != null) {
                cloneUwIntoPool(uwCandidate, esProcUwYPool, esProcUwUPool, esProcUwVPool, 0)
            } else null
            val frameFocusD = actualFocusDioptersProvider?.invoke(img.timestamp)?.toDouble() ?: Double.NaN
            val frameFc = focusIntrinsicsModel.correctionAt(frameFocusD, img.width, img.height)
            var tagSnap: TagTracker.Snapshot? = null
            var tagPoseWide16: DoubleArray? = null
            var tagUsedUw = false
            if (tt != null && tt.enabled) {
                val frameIdx = tagFrameCounter++
                val isHybrid = tt.mode == TagTracker.Mode.VIO_PLUS_TAGS
                val runDetect = !isHybrid || (frameIdx % 2L == 0L) || tt.latest == null || frameVioPose == null
                if (!runDetect && frameVioPose != null) {
                    // Odd 60 Hz frames: apply cached SE(3) tag drift in < 0.01 ms for smooth 60.0 fps.
                    tagSnap = tt.applyVioDrift(frameVioPose, img.width, img.height)
                    tagPoseWide16 = tagSnap?.widePose16
                    tagUsedUw = tagSnap?.isUltrawide == true
                } else {
                    // Wide primary: 3.5x higher angular resolution on 12 mm stickers (45 px at 35 cm),
                    // 2x fast detect + full 1920x1440 sub-pixel refinement, exact Wide overlay & laser masking.
                    refreshTagIntrinsics(img.width, img.height, frameFocusD)
                    var wideSnap: TagTracker.Snapshot? = null
                    if (tagK[0] > 0.0 && tagK[1] > 0.0) {
                        wideSnap = tt.processFrame(
                            p[0].buffer, p[0].rowStride, img.width, img.height,
                            tagK[0], tagK[1], tagK[2], tagK[3], arDist,
                            vioPose16 = frameVioPose,
                            isUltrawide = false,
                            publishLatest = false,
                            omegaCam3 = if (twistFinite) frameOmegaCamFloat else null,
                            velCam3 = if (twistFinite) frameVelCamFloat else null,
                            readoutSec = wideSkewSec,
                        )
                    }
                    val wideSawTags = (wideSnap?.visibleTags ?: 0) > 0
                    val uwGuess = rig?.uwInfo?.guess
                    val canCheckUw = rig != null && uwSnap != null && uwGuess != null && uwGuess.width > 1.0
                    val wantUwFallback = !wideSawTags && canCheckUw &&
                        (!isHybrid || frameIdx % 4L == 0L || (wideSnap?.totalMappedTags ?: 0) > 0)
                    if (wantUwFallback && rig != null && uwSnap != null && uwGuess != null) {
                        // 120° Ultrawide fallback catches 12 mm stickers outside Wide's 65° FOV or
                        // during dark 2 ms laser exposure; query exact UW-timestamp VIO pose (read-only)
                        // and propagate solved UW tag pose across (img.timestamp - uwSnap.timestampNs).
                        val uwScale = activeUwFocalScale()
                        val uwScaled = VioRunner.scaleIntrinsicsWithCrop(
                            uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
                            uwGuess.width, uwGuess.height,
                            uwSnap.width.toDouble(), uwSnap.height.toDouble(),
                            crop = uwStreamCrop,
                        )
                        val uFx = uwScaled[0] * uwScale
                        val uFy = uwScaled[1] * uwScale
                        val uCx = uwScaled[2]
                        val uCy = uwScaled[3]
                        val vioForTagUw: DoubleArray? = if (vr != null && vr.tracking) {
                            if (vioIsUw) {
                                vr.queryPoseAtTimestampReadOnly(uwSnap.timestampNs) ?: frameVioPoseUw
                            } else {
                                // Wide VIO timestamp domain: t_imu_uw = ts_uw + td_UW = (ts_uw + (td_UW - td_Wide)) + td_Wide.
                                val uwInWideTsNs = uwSnap.timestampNs + (vr.stereoUwMinusWideTdSec * 1e9).toLong()
                                val wideAtUwTs = vr.queryPoseAtTimestampReadOnly(uwInWideTsNs)
                                (wideAtUwTs ?: frameVioPose)?.let {
                                    StereoCameraRig.transformPoseWideToUw(it, rig.tUwFromWide)
                                }
                            }
                        } else {
                            frameVioPoseUw
                                ?: frameVioPose?.let { StereoCameraRig.transformPoseWideToUw(it, rig.tUwFromWide) }
                        }
                        if (twistFinite) {
                            if (!vioIsUw) {
                                StereoCameraRig.transformTwistUwToWide(
                                    frameOmegaCam, frameVelCam, rig.tUwFromWide, uwOmegaTmp, uwVelTmp,
                                )
                            }
                            uwOmegaCamFloat[0] = uwOmegaTmp[0].toFloat()
                            uwOmegaCamFloat[1] = uwOmegaTmp[1].toFloat()
                            uwOmegaCamFloat[2] = uwOmegaTmp[2].toFloat()
                            uwVelCamFloat[0] = uwVelTmp[0].toFloat()
                            uwVelCamFloat[1] = uwVelTmp[1].toFloat()
                            uwVelCamFloat[2] = uwVelTmp[2].toFloat()
                        }
                        val uwTagSnap = tt.processFrame(
                            ByteBuffer.wrap(uwSnap.y), uwSnap.yStride, uwSnap.width, uwSnap.height,
                            uFx, uFy, uCx, uCy, uwGuess.dist,
                            vioPose16 = vioForTagUw,
                            isUltrawide = true,
                            publishLatest = false,
                            omegaCam3 = if (twistFinite) uwOmegaCamFloat else null,
                            velCam3 = if (twistFinite) uwVelCamFloat else null,
                            readoutSec = uwSkewSec,
                        )
                        if (uwTagSnap != null && (uwTagSnap.visibleTags > 0 || wideSnap == null)) {
                            val uwWide16 = uwTagSnap.pose16?.let { uwTagPose ->
                                if (frameVioPose != null && vioForTagUw != null) {
                                    val deltaWideFromUwAtTuw = StereoCameraRig.mul4x4(
                                        frameVioPose,
                                        StereoCameraRig.invertSe3(vioForTagUw),
                                    )
                                    val propagated = StereoCameraRig.mul4x4(deltaWideFromUwAtTuw, uwTagPose)
                                    if (propagated.all(Double::isFinite)) propagated
                                    else StereoCameraRig.transformPoseUwToWide(uwTagPose, rig.tWideFromUw)
                                } else {
                                    StereoCameraRig.transformPoseUwToWide(uwTagPose, rig.tWideFromUw)
                                }
                            }
                            val published = uwTagSnap.copy(widePose16 = uwWide16, isUltrawide = true)
                            tt.publishLatest(published)
                            tagSnap = published
                            tagPoseWide16 = uwWide16
                            tagUsedUw = true
                        } else if (wideSnap != null) {
                            tt.publishLatest(wideSnap)
                            tagSnap = wideSnap
                            tagPoseWide16 = wideSnap.pose16
                            tagUsedUw = false
                        }
                    } else if (wideSnap != null) {
                        tt.publishLatest(wideSnap)
                        tagSnap = wideSnap
                        tagPoseWide16 = wideSnap.pose16
                        tagUsedUw = false
                    }
                }
            }
            val activePose16: DoubleArray? = when (tt?.mode) {
                TagTracker.Mode.VIO_PLUS_TAGS -> tagPoseWide16 ?: frameVioPose
                TagTracker.Mode.TAGS_ONLY -> tagPoseWide16
                else -> if (preferTagPose) tagPoseWide16 else frameVioPose
            }
            val curTagMode = tt?.mode
            if (curTagMode != lastRecordedTagMode) {
                lastRecordedTagMode = curTagMode
                poseOmegaRing.clear()
                clearOnlinePlaneRing()
            }
            if (activePose16 != null) {
                val frameOmegaCamFloat3 = if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
                    floatArrayOf(
                        frameOmegaCam[0].toFloat(),
                        frameOmegaCam[1].toFloat(),
                        frameOmegaCam[2].toFloat(),
                    )
                } else {
                    floatArrayOf(0f, 0f, 0f)
                }
                poseOmegaRing.record(img.timestamp, activePose16, frameOmegaCamFloat3)
            }
            if (arLane) {
                arPose = activePose16?.let(::buildArPose)
                if (arPose != null && vr != null) {
                    vr.poseApplied = true
                    vr.lastPoseAppliedNs = System.nanoTime()
                }
                if (arPose == null) {
                    val now = System.nanoTime()
                    if (now - lastArSkipLogNs > 2_000_000_000L) {
                        lastArSkipLogNs = now
                        Log.w(TAG, "AR lane: no valid VIO/tag pose, frame skipped")
                    }
                    return
                }
            }
            // Inject live per-frame K(D) into Rust Engine atop k_base.for_frame(w, h) without mutating k_base.
            val liveKInjected = arPose == null && !frameFc.isIdentity
            if (liveKInjected) {
                NativeLib.nativeSetLiveIntrinsics(
                    handle, frameFc.fxScale, frameFc.fyScale, frameFc.dCxPx, frameFc.dCyPx, true,
                )
            } else {
                NativeLib.nativeSetLiveIntrinsics(handle, 1.0, 1.0, 0.0, 0.0, false)
            }
            // Decide whether Rust Engine should use calibrated ChArUco `laser_plane.json` natively
            // or inject calibration-free `AutoLaserPlane` (`n·X = d`, so `d_rust = -pl.dMm`).
            // A valid calibrated `laser_plane.json` ALWAYS wins unless the user explicitly selected
            // `stereoLaserDirect` ("Use Stereo" / "Refit Plane") or Rust flagged `PLANE_OK == false`.
            val calibPlane = loadCalibPlaneCached()
            val wantCalibPlane = !stereoLaserDirect && calibPlane != null && calibPlaneEngineOk
            val injectedAutoPlane: AutoLaserPlane.PlaneModel? =
                if (!wantCalibPlane) {
                    autoLaserPlane.lockedPlane
                } else null
            if (injectedAutoPlane != null) {
                NativeLib.nativeSetLaserPlane(
                    handle,
                    injectedAutoPlane.nx,
                    injectedAutoPlane.ny,
                    injectedAutoPlane.nz,
                    -injectedAutoPlane.dMm,
                    true,
                )
            } else {
                NativeLib.nativeSetLaserPlane(handle, 0.0, 0.0, 0.0, 0.0, false)
            }
            fun runNativeEngine(roiX0: Int, roiY0: Int, roiX1: Int, roiY1: Int): Int {
                NativeLib.nativeSetLaserRoi(handle, roiX0, roiY0, roiX1, roiY1)
                return if (arPose != null) {
                    System.arraycopy(arK, 0, frameArK, 0, arK.size)
                    if (frameArK[0] > 0.0 && frameArK[4] > 1.0 && frameArK[5] > 1.0) {
                        val sxAr = img.width.toDouble() / frameArK[4]
                        val syAr = img.height.toDouble() / frameArK[5]
                        val arFc = focusIntrinsicsModel.correctionAt(frameFocusD, img.width, img.height)
                        frameArK[0] = arK[0] * sxAr * arFc.fxScale
                        frameArK[1] = arK[1] * syAr * arFc.fyScale
                        frameArK[2] = arK[2] * sxAr + arFc.dCxPx
                        frameArK[3] = arK[3] * syAr + arFc.dCyPx
                        frameArK[4] = img.width.toDouble()
                        frameArK[5] = img.height.toDouble()
                    }
                    NativeLib.nativeProcessAr(
                        handle,
                        p[0].buffer, p[0].rowStride,
                        p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                        img.width, img.height, img.timestamp, arPose, frameArK, -1.0, out.data,
                    )
                } else {
                    NativeLib.nativeProcess(
                        handle,
                        p[0].buffer, p[0].rowStride,
                        p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                        img.width, img.height, img.timestamp, out.data,
                    )
                }
            }

            fun cnnRoiToFullRes(outRect: IntArray): Boolean {
                if (liveCnnRoi5[4] < 1600 || liveCnnRoi5[2] < liveCnnRoi5[0] || liveCnnRoi5[3] < liveCnnRoi5[1]) {
                    return false
                }
                val sxFull = img.width.toFloat() / LaserCnnNpu.CNN_W.toFloat()
                val syFull = img.height.toFloat() / LaserCnnNpu.CNN_H.toFloat()
                val padX = maxOf(48, (sxFull * 8f).toInt())
                val padY = maxOf(48, (syFull * 8f).toInt())
                val x0 = ((liveCnnRoi5[0] * sxFull).toInt() - padX).coerceIn(0, img.width)
                val y0 = ((liveCnnRoi5[1] * syFull).toInt() - padY).coerceIn(0, img.height)
                val x1 = (((liveCnnRoi5[2] + 1) * sxFull).toInt() + padX).coerceIn(x0, img.width)
                val y1 = (((liveCnnRoi5[3] + 1) * syFull).toInt() + padY).coerceIn(y0, img.height)
                outRect[0] = x0; outRect[1] = y0; outRect[2] = x1; outRect[3] = y1
                return x1 > x0 && y1 > y0
            }

            var cnnMsPreAwaited = Double.NaN
            // Honor GPU CNN laser ROI in BOTH freehand mode AND Board Laser Calibration so board
            // mode doesn't spend 20-26 ms scanning full 1920x1440 CPU pixels for the stripe.
            val useCnnGuidedRoi = !laserSuppressed && cnnFuture != null
            var engTotalNs = 0L
            var boxRoiCode = -1
            var skipForPreScanHeat = false
            var n = if (useCnnGuidedRoi && !prevCnnHadLaser) {
                // Laser was absent on the previous frame: let Adreno GPU finish the 384x288 CNN first
                // (~8-10 ms) so idle/laser-off frames skip full-frame 1920x1440 CPU laser.rs completely
                // (0.0 ms CPU!) while still running laser.rs on the exact same frame the instant a laser appears.
                cnnMsPreAwaited = cnnFuture?.let { fut ->
                    cnnFuture = null
                    runCatching { fut.get() }.getOrDefault(-1.0)
                } ?: -1.0
                val tEng0 = System.nanoTime()
                val res = if (cnnMsPreAwaited >= 0.0) {
                    if (cnnRoiToFullRes(curCnnRect)) {
                        prevCnnHadLaser = true
                        prevCnnRoiX0 = curCnnRect[0]; prevCnnRoiY0 = curCnnRect[1]
                        prevCnnRoiX1 = curCnnRect[2]; prevCnnRoiY1 = curCnnRect[3]
                        runNativeEngine(curCnnRect[0], curCnnRect[1], curCnnRect[2], curCnnRect[3])
                    } else {
                        prevCnnHadLaser = false
                        runNativeEngine(0, 0, 0, 0)
                    }
                } else {
                    prevCnnHadLaser = false
                    runNativeEngine(-1, 0, 0, 0)
                }
                engTotalNs = System.nanoTime() - tEng0
                res
            } else if (useCnnGuidedRoi && prevCnnHadLaser) {
                // Laser was active on the previous frame: overlap tight padded-ROI CPU laser.rs (~2-3 ms)
                // (and board ChArUco detection when active!) concurrently with Adreno GPU CNN (~8-10 ms).
                // In freehand mode, re-run exact ROI on rare >96 px whip-pans; in board mode, use a wider
                // 144 px motion pad and never re-run board detection twice on the same frame.
                val motionPad = if (desiredSkipBoard) 96 else 112
                val mx0 = (prevCnnRoiX0 - motionPad).coerceIn(0, img.width)
                val my0 = (prevCnnRoiY0 - motionPad).coerceIn(0, img.height)
                val mx1 = (prevCnnRoiX1 + motionPad).coerceIn(mx0, img.width)
                val my1 = (prevCnnRoiY1 + motionPad).coerceIn(my0, img.height)
                val tEng0 = System.nanoTime()
                var res = runNativeEngine(mx0, my0, mx1, my1)
                engTotalNs = System.nanoTime() - tEng0
                cnnMsPreAwaited = cnnFuture?.let { fut ->
                    cnnFuture = null
                    runCatching { fut.get() }.getOrDefault(-1.0)
                } ?: -1.0
                if (cnnMsPreAwaited >= 0.0) {
                    if (cnnRoiToFullRes(curCnnRect)) {
                        prevCnnHadLaser = true
                        prevCnnRoiX0 = curCnnRect[0]; prevCnnRoiY0 = curCnnRect[1]
                        prevCnnRoiX1 = curCnnRect[2]; prevCnnRoiY1 = curCnnRect[3]
                        val covered = curCnnRect[0] >= mx0 && curCnnRect[1] >= my0 &&
                            curCnnRect[2] <= mx1 && curCnnRect[3] <= my1
                        if (!covered && desiredSkipBoard) {
                            if (res < 0) out.data = FloatArray(-res * 2)
                            val tEng1 = System.nanoTime()
                            res = runNativeEngine(curCnnRect[0], curCnnRect[1], curCnnRect[2], curCnnRect[3])
                            engTotalNs += System.nanoTime() - tEng1
                        }
                    } else {
                        prevCnnHadLaser = false
                    }
                } else {
                    prevCnnHadLaser = false
                }
                res
            } else {
                prevCnnHadLaser = false
                // Compute a zero-loss 3D Scan Box laser ROI (+15 mm 3D / +48 px 2D margin on top of
                // the already-padded 3D Scan Box), which engine.rs intersects with the live tracked
                // laser-stripe corridor to scan only ~8-15% of pixels at full 1920x1440 resolution.
                val planeReady = wantCalibPlane || injectedAutoPlane != null
                val hasPendingTap = pendingTargetTap != null
                if (!laserSuppressed && desiredSkipBoard && !showPlaneRefitMarks && planeReady && !hasPendingTap) {
                    val anc = targetTracker.anchor
                    val poseNow = activePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
                    if (anc != null && poseNow != null) {
                        val useArK = arPose != null && arK[0] > 10.0 && arK[1] > 10.0 && arK[4] > 1.0 && arK[5] > 1.0
                        val hasEngK = lastEngineK[0] > 10.0 && lastEngineK[1] > 10.0 && lastEngineKW > 0 && lastEngineKH > 0
                        if (useArK || hasEngK) {
                            val kFx = if (useArK) arK[0] else lastEngineK[0]
                            val kFy = if (useArK) arK[1] else lastEngineK[1]
                            val kCx = if (useArK) arK[2] else lastEngineK[2]
                            val kCy = if (useArK) arK[3] else lastEngineK[3]
                            val kRefW = if (useArK) arK[4] else lastEngineKW.toDouble()
                            val kRefH = if (useArK) arK[5] else lastEngineKH.toDouble()
                            val sx = img.width.toDouble() / kRefW
                            val sy = img.height.toDouble() / kRefH
                            val fxBox = kFx * sx * frameFc.fxScale
                            val fyBox = kFy * sy * frameFc.fyScale
                            val cxBox = kCx * sx + frameFc.dCxPx
                            val cyBox = kCy * sy + frameFc.dCyPx
                            refreshArDist()
                            boxRoiCode = TargetTracker3D.projectPaddedBoxBounds(
                                a = anc,
                                pose = poseNow,
                                fx = fxBox,
                                fy = fyBox,
                                cx = cxBox,
                                cy = cyBox,
                                dist = arDist,
                                w = img.width,
                                h = img.height,
                                pad3dM = 0.015,
                                padPx = (48 * img.width / 1920).coerceAtLeast(48),
                                outRect4 = boxLaserRect,
                            )
                        }
                    }
                }
                // During Pre-Scan VIO Orbit (0 laser points saved), pace CPU laser detection (~20 Hz inside
                // 3D Box ROI or ~10 Hz boxless) so BIG_LASER stays cool (<40 C) entering BA Lock & scan.
                // Under Vulkan GPU laser offload (`laserGpuAccel == true`), Pass 1 runs on Adreno GPU, so
                // 3D-Box pre-scan runs unthrottled (60 Hz) and boxless full-frame uses a gentle 30 Hz cap.
                // Full 60 Hz always runs unconditionally as soon as Start laser (`recordingActive == true`) is tapped!
                val preScanMinPeriodNs = preScanLaserMinPeriodNs(laserGpuAccel, boxRoiCode)
                skipForPreScanHeat = preScanMinPeriodNs > 0L &&
                    !laserSuppressed && !hasPendingTap && preScanVioActive && !recordingActive &&
                    desiredSkipBoard && !showPlaneRefitMarks && planeReady && run {
                        val nowNs = System.nanoTime()
                        if (nowNs - lastPreScanLaserNs >= preScanMinPeriodNs) {
                            lastPreScanLaserNs = nowNs
                            false
                        } else {
                            true
                        }
                    }
                val tEng0 = System.nanoTime()
                val res = when {
                    laserSuppressed -> runNativeEngine(0, 0, 0, 0)
                    skipForPreScanHeat -> runNativeEngine(-2, 0, 0, 0)
                    boxRoiCode == 0 -> runNativeEngine(0, 0, 0, 0)
                    boxRoiCode == 1 -> runNativeEngine(boxLaserRect[0], boxLaserRect[1], boxLaserRect[2], boxLaserRect[3])
                    else -> runNativeEngine(-1, 0, 0, 0)
                }
                engTotalNs = System.nanoTime() - tEng0
                res
            }
            out.procMs = vioCallMs + engTotalNs / 1e6
            lastVioMs = if (vr != null && vr.tracking) vioCallMs else 0.0
            if (n < 0) {
                // the frame was processed but its layers did not fit: grow for next time
                out.data = FloatArray(-n * 2)
                n = 0
            }
            out.length = n
            out.timestampNs = img.timestamp
            if (n == 0) return
            // Rust Engine already applied `nativeSetLiveIntrinsics` atop `k_base.for_frame(w, h)` into
            // `out[FrameResult.H.FX..CY]` when `liveKInjected == true`, so every downstream consumer
            // reads exact live K(D) directly from `out` without double-applying. Recover static
            // reference `baseFx..baseCy` for `lastEngineK` and `arK`.
            val liveFx = out[FrameResult.H.FX].toDouble()
            val liveFy = out[FrameResult.H.FY].toDouble()
            val liveCx = out[FrameResult.H.CX].toDouble()
            val liveCy = out[FrameResult.H.CY].toDouble()
            val baseFx = if (liveKInjected) liveFx / frameFc.fxScale else liveFx
            val baseFy = if (liveKInjected) liveFy / frameFc.fyScale else liveFy
            val baseCx = if (liveKInjected) liveCx - frameFc.dCxPx else liveCx
            val baseCy = if (liveKInjected) liveCy - frameFc.dCyPx else liveCy
            if (arPose == null && baseFx > 0.0 && baseFy > 0.0) {
                lastEngineK[0] = baseFx
                lastEngineK[1] = baseFy
                lastEngineK[2] = baseCx
                lastEngineK[3] = baseCy
                lastEngineKW = img.width
                lastEngineKH = img.height
            }
            val vioRigidForStereo = activePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
            val vioOnlyRigidForStereo = frameVioPose?.let { RigidPose.fromRowMajor16(it, 1.0) }
            val suppressLaser = laserSuppressed
            var frameYuvPlanes: LaserStripeFilter.YuvPlanes? = null
            var preFilterRawCount = 0
            var preMidX = Float.NaN
            var preMidY = Float.NaN
            var preMidNx = 1f
            var preMidNy = 0f
            if (suppressLaser) {
                // Immediately drop any in-flight laser layers before async native configure settles.
                out.clearLaserLayers()
                lastStereoLaser = null
                lastStLaserMs = 0.0
                lastUwGate = null
                lastUwGateMs = 0.0
                lastFilterMs = 0.0
                lastLaserCnnActive = false
                lastLaserCnnMs = 0.0
                lastLaserCnnKept = 0
                lastLaserCnnDropped = 0
                lastLaserCnnRecovered = 0
            } else {
                refreshArDist()
                val yuvPlanes = LaserStripeFilter.YuvPlanes(
                    width = img.width,
                    height = img.height,
                    y = p[0].buffer,
                    yStride = p[0].rowStride,
                    u = p[1].buffer,
                    v = p[2].buffer,
                    uvStride = p[1].rowStride,
                    uvPixelStride = p[1].pixelStride,
                )
                frameYuvPlanes = yuvPlanes
                out.forEachLayer { kind, stride, count, offset ->
                    if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0 && preFilterRawCount == 0) {
                        preFilterRawCount = count
                        val mid = count / 2
                        preMidX = out.data[offset + mid * 2]
                        preMidY = out.data[offset + mid * 2 + 1]
                        val i0 = (mid - 4).coerceAtLeast(0)
                        val i1 = (mid + 4).coerceAtMost(count - 1)
                        val tx = out.data[offset + i1 * 2] - out.data[offset + i0 * 2]
                        val ty = out.data[offset + i1 * 2 + 1] - out.data[offset + i0 * 2 + 1]
                        val tl = kotlin.math.hypot(tx.toDouble(), ty.toDouble()).toFloat()
                        if (tl > 2f) {
                            preMidNx = -ty / tl
                            preMidNy = tx / tl
                        }
                    }
                }
                val cnnMs = if (!cnnMsPreAwaited.isNaN()) {
                    cnnMsPreAwaited
                } else {
                    cnnFuture?.let { fut ->
                        cnnFuture = null
                        runCatching { fut.get() }.getOrDefault(-1.0)
                    } ?: -1.0
                }
                var cnnRecoveredCount = 0
                if (cnnMs >= 0.0) {
                    val roughSlice = targetTracker.latestMeshSlice
                    val roughSlicePx = if (roughSlice != null && roughSlice.valid && roughSlice.sliceCount >= 4) {
                        roughSlice.slicePtsPx
                    } else null
                    val roughSliceCount = if (roughSlicePx != null) roughSlice!!.sliceCount else 0
                    val v = LiveLaserCnnFilter.applyInPlace(
                        result = out,
                        planes = yuvPlanes,
                        color = laserColor,
                        gateProb = liveCnnProb,
                        excessMap = liveCnnExcess,
                        recoverProbScratch = liveCnnRecoverProb,
                        skipSpatialBand = targetTracker.anchor != null,
                        cnnRoi5 = liveCnnRoi5,
                        roughSlicePx = roughSlicePx,
                        roughSliceCount = roughSliceCount,
                        dist = arDist,
                    )
                    lastLaserCnnActive = true
                    lastLaserCnnMs = cnnMs
                    lastLaserCnnBackend = LaserCnnNpu.backend()
                    lastLaserCnnKept = v.keptPoints
                    lastLaserCnnDropped = v.droppedPoints
                    lastLaserCnnRecovered = v.recoveredPoints
                    cnnRecoveredCount = v.recoveredPoints
                } else {
                    lastLaserCnnActive = false
                    lastLaserCnnMs = 0.0
                    lastLaserCnnKept = 0
                    lastLaserCnnDropped = 0
                    lastLaserCnnRecovered = 0
                    if (laserRidgeFilterEnabled) {
                        val tFlt0 = System.nanoTime()
                        LaserStripeFilter.filterInPlace(
                            out,
                            yuvPlanes,
                            laserColor,
                            skipSpatialBand = targetTracker.anchor != null,
                            dist = arDist,
                        )
                        lastFilterMs = (System.nanoTime() - tFlt0) / 1e6
                    } else {
                        lastFilterMs = 0.0
                    }
                }
                if (!tagUsedUw && tt != null && tt.enabled && tt.maskLaser && tagSnap != null && tagSnap.tags.isNotEmpty()) {
                    TagTracker.maskLaserInPlace(out, tagSnap.tags)
                }
                val enginePlaneOk = out.flag(FrameResult.H.PLANE_OK)
                val enginePlaneStale = out.flag(FrameResult.H.PLANE_STALE)
                val planeCalActive = out.flag(FrameResult.H.PLANE_ACTIVE)
                calibPlaneEngineOk = enginePlaneOk
                val planeDecision = selectActivePlane(
                    hasCalibFile = calibPlane != null,
                    enginePlaneOk = enginePlaneOk,
                    enginePlaneStale = enginePlaneStale,
                    stereoLaserEnabled = stereoLaserEnabled && rig != null,
                    stereoLaserDirect = stereoLaserDirect,
                    hasAutoPlane = autoLaserPlane.lockedPlane != null,
                )
                usingCalibratedPlane = planeDecision.useBoardPlane
                if (!planeCalActive) {
                    logActiveLaserPlaneIfChanged(
                        decision = planeDecision,
                        calibPlane = calibPlane,
                        autoPlane = autoLaserPlane.lockedPlane,
                        enginePlaneOk = enginePlaneOk,
                        enginePlaneStale = enginePlaneStale,
                    )
                }
                // Re-triangulate onto the calibrated ChArUco plane whenever dark-surface CNN recovery
                // added new LASER_RAW pixels not yet present in LASER_CAM, OR on a transition frame
                // where Rust ran with an injected AutoLaserPlane just before switching back to Board.
                // (Rust Engine already applied live K(D) natively via nativeSetLiveIntrinsics.)
                if (planeDecision.useBoardPlane &&
                    !planeCalActive &&
                    (cnnRecoveredCount > 0 || injectedAutoPlane != null)
                ) {
                    triangulateCalibPlaneIfNeeded(out, img.width, img.height)
                }
                // Exp 3: Dual-camera epipolar stereo laser triangulation (Wide + Ultrawide).
                // Always invoke even if `uwSnap == null` so an already-locked `AutoLaserPlane` still
                // triangulates 100% of Wide frames with zero dropped LASER_CAM flickers!
                // When `useBoardPlane == true`, runs 2 Hz diagnostic telemetry ONLY and never
                // overrides `laser_plane.json`.
                if (!planeCalActive && stereoLaserEnabled && rig != null) {
                    val tSt0 = System.nanoTime()
                    runStereoLaserTriangulation(
                        out, img.width, img.height, img.timestamp, uwSnap, rig,
                        haveVioTwist, vioRigidForStereo, vioOnlyRigidForStereo, vr, wideSkewSec, uwSkewSec,
                        injectedAutoPlane = injectedAutoPlane,
                        cnnRecoveredCount = cnnRecoveredCount,
                        useBoardPlane = planeDecision.useBoardPlane,
                        wideYuv = yuvPlanes,
                    )
                    lastStLaserMs = (System.nanoTime() - tSt0) / 1e6
                } else {
                    lastStereoLaser = null
                    lastStLaserMs = 0.0
                    lastUwGate = null
                    lastUwGateMs = 0.0
                    // Single-camera fallback: when UW stereo is disabled/unavailable but a rigid
                    // laser plane is active, passively calibrate `Auto-Ly` and run `DiodeRayV3`!
                    if (!planeCalActive) {
                        val sp = if (planeDecision.useBoardPlane) {
                            calibPlane
                        } else {
                            autoLaserPlane.lockedPlane?.let { doubleArrayOf(it.nx, it.ny, it.nz, -it.dMm) }
                        }
                        if (sp != null) {
                            val wFx = out[FrameResult.H.FX].toDouble()
                            val wFy = out[FrameResult.H.FY].toDouble()
                            val wCx = out[FrameResult.H.CX].toDouble()
                            val wCy = out[FrameResult.H.CY].toDouble()
                            if (wFx.isFinite() && wFx > 10.0 && wFy.isFinite() && wFy > 10.0) {
                                val wideCamSingle = StereoLaserTriangulator.CameraModel(
                                    img.width, img.height, wFx, wFy, wCx, wCy, arDist,
                                )
                                var rOff = -1; var rCnt = 0
                                out.forEachLayer { k, st, cnt, off ->
                                    if (k == FrameResult.Layer.LASER_RAW && st == 2 && cnt > 0) {
                                        rOff = off; rCnt = cnt
                                    }
                                }
                                if (rOff >= 0 && rCnt >= 8) {
                                    diodeOffsetEstimator.feedFrame(
                                        out.data, rOff, rCnt, wideCamSingle, sp[0], sp[1], sp[2], sp[3],
                                    )
                                    persistDiodeOffsetIfDirty()
                                    val lOff = diodeOffsetEstimator.lockedOffsetMm
                                    if (lOff.isFinite()) {
                                        val tDr0 = System.nanoTime()
                                        val dr = DiodeRayReflectionFilter.filterInPlace(
                                            result = out, wideCam = wideCamSingle,
                                            planeNx = sp[0], planeNy = sp[1], planeNz = sp[2], planeDMm = sp[3],
                                            diodeOffsetMm = lOff, laserColor = laserColor,
                                            wideYuv = yuvPlanes, dist = arDist,
                                        )
                                        lastUwGateMs = (System.nanoTime() - tDr0) / 1e6
                                        if (dr.applied) {
                                            lastUwGate = StereoLaserTriangulator.UwPlaneGateResult(
                                                applied = true, keptCount = dr.keptCount,
                                                droppedCount = dr.droppedCount, totalCount = rCnt,
                                                confirmedCount = 0, inFovCount = 0, outOfFovCount = rCnt,
                                                diodeDroppedCount = dr.droppedCount,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                    lastFilterMs = 0.0
                }
                // Capture pre-RS LASER_CAM snapshot BEFORE LaserRollingShutter rotates points off
                // the rigid laser plane so online VioLaserPlaneRefiner sees exact pre-RS rays.
                // Frozen during pre-scan VIO passes so orbiting a 3D object never alters a locked plane.
                val preRsAutoPlane = if (!recordingActive && !preScanVioActive && !usingCalibratedPlane &&
                    !stereoLaserDirect && !showPlaneRefitMarks && pendingBaselineJumpWarning == null
                ) {
                    autoLaserPlane.lockedPlane?.takeIf { it.source != AutoLaserPlane.SOURCE_VIO_SURFACE }
                } else null
                if (preRsAutoPlane != null && vioRigidForStereo != null && tt?.mode != TagTracker.Mode.TAGS_ONLY) {
                    maybeRecordOnlinePlaneKeyframe(out, vioRigidForStereo, preRsAutoPlane)
                }
                // Rolling-shutter compensation: un-skew every triangulated LASER_CAM point from its
                // sensor row time back to the frame midpoint pose using 480 Hz bias-corrected IMU twist.
                if (haveVioTwist && wideSkewSec > 0.0) {
                    LaserRollingShutter.unskewLaserCamInPlace(
                        out, wideSkewSec, frameOmegaCam, frameVelCam, img.height, arDist,
                    )
                }
            }
            // Project converged VIO 3D landmarks (on/off flat surface) + saved LighterGlue
            // virtual-anchor 3D marks onto the live preview while refitting the laser plane.
            // Runs regardless of `suppressLaser` so VIO points stay live when the USB laser switch is OFF.
            if (showPlaneRefitMarks && !recordingActive &&
                vr != null && vr.initialized && vioOnlyRigidForStereo != null &&
                liveFx.isFinite() && liveFx > 10.0 && liveFy.isFinite() && liveFy > 10.0
            ) {
                refreshArDist()
                // Run at full preview cadence (no 30 Hz half-rate lag) while refitting the plane.
                val lm = runCatching { vr.getWorldLandmarks(256) }.getOrNull() ?: FloatArray(0)
                val lgAnc = runCatching { vr.getLoopAnchorPointsWorld(384) }.getOrNull() ?: FloatArray(0)
                val wideCamOv = StereoLaserTriangulator.CameraModel(
                    img.width, img.height, liveFx, liveFy, liveCx, liveCy, arDist,
                )
                vioSurfaceCalibrator.updateRefitOverlay(
                    worldLandmarksM = lm,
                    loopAnchorPointsM = lgAnc,
                    poseWorldToCam = vioOnlyRigidForStereo,
                    wideCam = wideCamOv,
                    vioRebootEpoch = vr.rebootEpoch,
                    laserPaused = suppressLaser,
                )
            } else if (vioSurfaceCalibrator.lastOverlay != null) {
                vioSurfaceCalibrator.clearOverlay()
            }
            // Project ALL active & memorized PersistentVioMap 3D landmarks onto the live preview
            // at 60 Hz (works both during pre-scan VIO passes and while actively scanning!).
            if (showVioMemoryPoints && !showPlaneRefitMarks &&
                liveFx.isFinite() && liveFx > 10.0 && liveFy.isFinite() && liveFy > 10.0
            ) {
                refreshArDist()
                val wideCamMem = StereoLaserTriangulator.CameraModel(
                    img.width, img.height, liveFx, liveFy, liveCx, liveCy, arDist,
                )
                vioMemoryOverlay.updateFromVio(
                    vio = vr,
                    poseWorldToCam = vioOnlyRigidForStereo,
                    wideCam = wideCamMem,
                    roiActive = (vr?.object3DGateActive == true) || (vr?.activeUserTrackRoi640 != null),
                    preScanActive = preScanVioActive && !recordingActive,
                )
            } else if (vioMemoryOverlay.latest != null) {
                vioMemoryOverlay.clear()
            }
            val sde = stereoDepthEngine
            // Non-blocking half-res (160x120) CREStereo dispatch: reuse 2-slot YUV pool (zero 4.1 MB GC
            // allocations!) and pace to ~5 Hz (well inside the 700 ms foreground-mask freshness window)
            // so CREStereo never stalls the 60 Hz laser/VIO pipeline or triggers STW GC pauses.
            val nowStereoNs = System.nanoTime()
            if (stereoDepthEnabled && sde != null && sde.enabled && sde.ready && !sde.isBusy() &&
                rig != null && uwSnap != null &&
                (nowStereoNs - lastStereoDepthSubmitNs) >= STEREO_DEPTH_MIN_INTERVAL_NS
            ) {
                lastStereoDepthSubmitNs = nowStereoNs
                // Zero-copy direct-ByteBuffer 320x240 rectification staging on es-proc (~0.15 ms,
                // eliminates 11.06 MB YUV ByteArray copy!); falls back to pooled copy only if declined.
                val wyDirect = p[0].buffer.duplicate().also { it.rewind() }
                val wuDirect = p[1].buffer.duplicate().also { it.rewind() }
                val wvDirect = p[2].buffer.duplicate().also { it.rewind() }
                val stagedDirect = wyDirect.isDirect && wuDirect.isDirect && wvDirect.isDirect &&
                    sde.tryStageAndSubmitDirect(
                        wyDirect, wuDirect, wvDirect,
                        p[0].rowStride, p[1].rowStride, p[1].pixelStride,
                        img.timestamp,
                        uwSnap,
                        vioRigidForStereo,
                        accumulateSeedCloud = stereoAccumulateSeedCloud,
                    )
                if (!stagedDirect) {
                    val slot = stereoDepthPoolSlot
                    stereoDepthPoolSlot = 1 - slot
                    val yLen = wyDirect.remaining()
                    val uLen = wuDirect.remaining()
                    val vLen = wvDirect.remaining()
                    var wyBytes = stereoDepthYPool[slot]
                    if (wyBytes == null || wyBytes.size != yLen) {
                        wyBytes = ByteArray(yLen)
                        stereoDepthYPool[slot] = wyBytes
                    }
                    var wuBytes = stereoDepthUPool[slot]
                    if (wuBytes == null || wuBytes.size != uLen) {
                        wuBytes = ByteArray(uLen)
                        stereoDepthUPool[slot] = wuBytes
                    }
                    var wvBytes = stereoDepthVPool[slot]
                    if (wvBytes == null || wvBytes.size != vLen) {
                        wvBytes = ByteArray(vLen)
                        stereoDepthVPool[slot] = wvBytes
                    }
                    wyDirect.get(wyBytes)
                    wuDirect.get(wuBytes)
                    wvDirect.get(wvBytes)
                    val uwSafe = cloneUwIntoPool(uwSnap, stereoDepthUwYPool, stereoDepthUwUPool, stereoDepthUwVPool, slot)
                    sde.submitPair(
                        wyBytes, wuBytes, wvBytes,
                        p[0].rowStride, p[1].rowStride, p[1].pixelStride,
                        img.timestamp,
                        uwSafe,
                        vioRigidForStereo,
                        accumulateSeedCloud = stereoAccumulateSeedCloud,
                    )
                }
            }
            // Straight-line break object AF reading + stereo foreground/ghost/3D-volume gating BEFORE VIO, TSDF, and recording.
            var frameSpotLaserReading: LaserAfSpotTracker.SpotReading? = null
            run {
                var rawCamPts: FloatArray? = null
                var rawCamCount = 0
                out.forEachLayer { kind, stride, count, offset ->
                    if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && rawCamPts == null) {
                        val need = count * 3
                        if (afCamPtsScratch.size < need) {
                            afCamPtsScratch = FloatArray(maxOf(need, 4096 * 3))
                        }
                        System.arraycopy(out.data, offset, afCamPtsScratch, 0, need)
                        rawCamPts = afCamPtsScratch
                        rawCamCount = count
                    }
                }
                val pts = rawCamPts
                if (pts != null && rawCamCount > 0) {
                    val afMaxDepthM = (laserMaxDepthMm * 0.001).toFloat().coerceIn(0.30f, 1.50f)
                    val spot = LaserAfSpotTracker.detectObjectBreak(
                        laserCamMm = pts,
                        pointCount = rawCamCount,
                        fx = out[FrameResult.H.FX].toDouble(),
                        fy = out[FrameResult.H.FY].toDouble(),
                        cx = out[FrameResult.H.CX].toDouble(),
                        cy = out[FrameResult.H.CY].toDouble(),
                        frameW = img.width,
                        frameH = img.height,
                        maxDepthM = afMaxDepthM,
                        preferredDiopters = laserAfTracker.currentDiopters,
                    )
                    frameSpotLaserReading = spot
                    if (!liveLaserAfEnabled) {
                        val lFocus = spot?.diopters ?: StereoDepthEngine.focusDioptersFromLaserCamMm(
                            pts, rawCamCount, maxDepthM = afMaxDepthM,
                        )?.first
                        if (lFocus != null && lFocus.isFinite()) {
                            lastLaserFocusDiopters = lFocus
                        }
                    }
                    var curCount = rawCamCount
                    if (stereoLaserMaskEnabled && sde != null) {
                        val liveSnap = sde.freshSnapshot(maxAgeMs = 700L)
                        val lockedVol = sde.lockedVolume
                        if (liveSnap != null || lockedVol != null) {
                            val stats = StereoDepthEngine.filterLaserPoints(
                                pointsCamMm = pts,
                                pointCount = curCount,
                                wideFx = out[FrameResult.H.FX].toDouble(),
                                wideFy = out[FrameResult.H.FY].toDouble(),
                                wideCx = out[FrameResult.H.CX].toDouble(),
                                wideCy = out[FrameResult.H.CY].toDouble(),
                                wideW = img.width,
                                wideH = img.height,
                                liveFrame = liveSnap,
                                lockedVolume = lockedVol,
                                worldFromCamPose = vioRigidForStereo,
                            )
                            lastStereoMaskStats = stats
                            if (stats.kept < stats.total) {
                                curCount = stats.kept
                                StereoLaserTriangulator.replaceLaserCamInResult(out, pts, curCount)
                            }
                        } else {
                            lastStereoMaskStats = StereoDepthEngine.FilterStats(curCount, curCount, 0, 0)
                        }
                    }
                } else {
                    lastStereoMaskStats = StereoDepthEngine.FilterStats(0, 0, 0, 0)
                }
            }
            // Markerless Turntable mode: suppress stationary room-background VIO features using live stereo mask.
            vr?.let { v ->
                if (stereoTurntableMaskEnabled && sde != null) {
                    val fg = sde.freshSnapshot(maxAgeMs = 700L)?.foreground
                    v.setForegroundKeepMask(fg?.mask, StereoDepthEngine.W, StereoDepthEngine.H)
                } else {
                    v.setForegroundKeepMask(null, 0, 0)
                }
            }
            updateAnchor(
                out, activePose16, img.width, img.height,
                staticKValid = arPose == null && baseFx > 0.0 && baseFy > 0.0,
                baseFx = baseFx, baseFy = baseFy, baseCx = baseCx, baseCy = baseCy,
            )
            vr?.let { v ->
                var px: FloatArray? = null
                var camPts: FloatArray? = null
                var camCount = 0
                out.forEachLayer { kind, stride, count, offset ->
                    if ((kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) &&
                        stride == 2 && count > 0 && px == null
                    ) {
                        px = FloatArray(count * 2)
                        System.arraycopy(out.data, offset, px!!, 0, count * 2)
                    } else if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count >= 3) {
                        val need = count * 3
                        if (vioCamPtsScratch.size < need) {
                            vioCamPtsScratch = FloatArray(maxOf(need, 4096 * 3))
                        }
                        System.arraycopy(out.data, offset, vioCamPtsScratch, 0, need)
                        camPts = vioCamPtsScratch
                        camCount = count
                    }
                }
                // When 3D-Box laser ROI cropped or skipped laser.rs while the physical diode is ON,
                // synthesize ~24 calibrated laser-plane mask points across the full FOV so background
                // desk/wall laser stripes stay masked out of VIO RaCo keypoints (~0.01 ms).
                val synthPlaneCamPts: FloatArray? = if (!skipForPreScanHeat && !laserSuppressed &&
                    (boxRoiCode == 0 || boxRoiCode == 1)
                ) {
                    val plNx: Double; val plNy: Double; val plNz: Double; val plDPos: Double
                    val hasPl = if (wantCalibPlane && calibPlane != null) {
                        plNx = calibPlane[0]; plNy = calibPlane[1]; plNz = calibPlane[2]; plDPos = calibPlane[3]
                        true
                    } else if (injectedAutoPlane != null) {
                        plNx = injectedAutoPlane.nx; plNy = injectedAutoPlane.ny; plNz = injectedAutoPlane.nz
                        plDPos = -injectedAutoPlane.dMm
                        true
                    } else {
                        plNx = 0.0; plNy = 0.0; plNz = 0.0; plDPos = 0.0
                        false
                    }
                    if (hasPl) {
                        var zRef = lastRangeEval.distanceMm.takeIf { it.isFinite() && it in 140.0..1100.0 } ?: 380.0
                        val lcNow = camPts
                        if (lcNow != null && camCount >= 3) {
                            var zSum = 0.0
                            var zN = 0
                            for (i in 0 until camCount) {
                                val zv = lcNow[i * 3 + 2].toDouble()
                                if (zv.isFinite() && zv in 100.0..1200.0) { zSum += zv; zN++ }
                            }
                            if (zN > 0) zRef = (zSum / zN).coerceIn(140.0, 1100.0)
                        }
                        synthesizeLaserPlaneCamPoints(plNx, plNy, plNz, plDPos, zRef)
                    } else null
                } else null

                if (vioIsUw && rig != null) {
                    if (!skipForPreScanHeat) {
                        val lc = camPts
                        val mergedCam: FloatArray?
                        val mergedCnt: Int
                        if (lc != null && camCount >= 3 && synthPlaneCamPts != null) {
                            val sCnt = synthPlaneCamPts.size / 3
                            mergedCnt = camCount + sCnt
                            val needMerged = mergedCnt * 3
                            if (vioMergedCamScratch.size < needMerged) {
                                vioMergedCamScratch = FloatArray(maxOf(needMerged, 4096 * 3))
                            }
                            mergedCam = vioMergedCamScratch
                            System.arraycopy(lc, 0, mergedCam, 0, camCount * 3)
                            System.arraycopy(synthPlaneCamPts, 0, mergedCam, camCount * 3, sCnt * 3)
                        } else if (lc != null && camCount >= 3) {
                            mergedCam = lc
                            mergedCnt = camCount
                        } else if (synthPlaneCamPts != null) {
                            mergedCam = synthPlaneCamPts
                            mergedCnt = synthPlaneCamPts.size / 3
                        } else {
                            mergedCam = null
                            mergedCnt = 0
                        }
                        val uwDimW = uwSnap?.width ?: uwCandidate?.width ?: 640
                        val uwDimH = uwSnap?.height ?: uwCandidate?.height ?: 480
                        val uwMaskPx = if (mergedCam != null && mergedCnt >= 3 && (uwSnap != null || uwCandidate != null)) {
                            projectLaserCamToUwPixels(mergedCam, mergedCnt, rig, uwDimW, uwDimH)
                        } else FloatArray(0)
                        v.setLaserPixels(uwMaskPx, uwDimW, uwDimH)
                    }
                } else {
                    // Update current-frame pixel laser mask asynchronously on `es-proc` while 60 Hz
                    // visual VIO frame pairing & dispatch runs decoupled on `es-wide-drain`.
                    // On paced pre-scan skip frames, hold the last valid laser mask instead of wiping it.
                    if (!skipForPreScanHeat) {
                        val wideMaskPx = if (synthPlaneCamPts != null && liveFx > 10.0 && liveFy > 10.0) {
                            val sCnt = synthPlaneCamPts.size / 3
                            val basePx = px ?: FloatArray(0)
                            val outMask = FloatArray(basePx.size + sCnt * 2)
                            System.arraycopy(basePx, 0, outMask, 0, basePx.size)
                            var wi = basePx.size
                            for (si in 0 until sCnt) {
                                val sxMm = synthPlaneCamPts[si * 3].toDouble()
                                val syMm = synthPlaneCamPts[si * 3 + 1].toDouble()
                                val szMm = synthPlaneCamPts[si * 3 + 2].toDouble()
                                if (szMm > 20.0) {
                                    val pu = (liveFx * (sxMm / szMm) + liveCx).toFloat()
                                    val pv = (liveFy * (syMm / szMm) + liveCy).toFloat()
                                    if (pu in 0f..img.width.toFloat() && pv in 0f..img.height.toFloat()) {
                                        outMask[wi++] = pu
                                        outMask[wi++] = pv
                                    }
                                }
                            }
                            if (wi == outMask.size) outMask else outMask.copyOf(wi)
                        } else {
                            px ?: FloatArray(0)
                        }
                        v.setLaserPixels(wideMaskPx, img.width, img.height)
                    }
                }
                val lc = camPts
                // Feed laser depth in VIO's exact timestamp domain ONLY when the active laser plane
                // is calibrated/trusted and NOT being refitted (prevents circular Laser->VIO td/drift poisoning).
                if (lc != null && camCount >= 3 &&
                    VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                        showPlaneRefitMarks = showPlaneRefitMarks,
                        usingCalibratedPlane = usingCalibratedPlane,
                        lockedPlane = autoLaserPlane.lockedPlane,
                        baselineJumpUnconfirmed = pendingBaselineJumpWarning != null,
                        stereoRigHasProtectedBaseline = rig?.hasProtectedBaseline == true,
                    )
                ) {
                    v.feedLaserPointsCamMm(wideVioQueryTsNs, lc, camCount)
                }
            }
            lastBoardMs = out[FrameResult.H.T_BOARD_MS].toDouble()
            lastLaserMs = out[FrameResult.H.T_LASER_MS].toDouble()
            lastEngMs = out.procMs - (if (arPose != null || vio != null) 0.0 else 0.0)
            val ev = out.events()
            val frameHook = frameListener
            if (frameHook != null) {
                try {
                    frameHook(img, out)
                } catch (t: Throwable) {
                    Log.w(TAG, "frame listener failed", t)
                }
            }
            val vioRigid = activePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
            // One-shot Wide snapshot for 2-Angle (Long + Wide) 3D Scan Box capture (zero overhead when idle).
            maybeEmitAutoBoxSnapshot(img, p, out, vioRigid, vr, rig, vioIsUw, wideVioQueryTsNs, tagPoseWide16)
            // Process any tap-to-lock target and update live tracking (works immediately even pre-VIO!).
            val targetUpdate = updateTargetTrackerForFrame(
                img, out, vioRigid, vr, tt, rig, vioIsUw, wideVioQueryTsNs, tagPoseWide16,
            )
            val meshSlice = targetTracker.latestMeshSlice
            val stereoFallbackMm = stereoDepthEngine?.freshSnapshot(maxAgeMs = 700L)
                ?.foreground?.zMeanM?.let { it * 1000.0 } ?: Double.NaN
            val rangeEval = if (meshSlice != null && meshSlice.valid && meshSlice.surfaceDepthM.isFinite()) {
                val src = when {
                    meshSlice.liveLaserTrimmed -> "mesh-laser"
                    meshSlice.onLaserPlane -> "mesh-plane"
                    else -> "mesh-front"
                }
                rangeGate.evaluateDistance(meshSlice.surfaceDepthM * 1000.0, src, rangeGateEnabled, rangeMinMm, rangeMaxMm)
            } else if (targetUpdate != null && targetUpdate.distanceM.isFinite()) {
                val src = if (targetUpdate.laserInTarget) "laser-target" else "target"
                rangeGate.evaluateDistance(targetUpdate.distanceM * 1000.0, src, rangeGateEnabled, rangeMinMm, rangeMaxMm)
            } else {
                rangeGate.evaluate(out, rangeGateEnabled, rangeMinMm, rangeMaxMm, stereoFallbackMm, "stereo")
            }
            lastRangeEval = rangeEval
            // Hard 3D box laser capture clip intentionally removed: small VIO orbit drift must
            // NEVER slice off real object geometry. Only the optional max-depth wall clip applies;
            // the Rough Mesh / 3D Box drives proactive front-surface AF and range guidance.
            val maxLaserZ = if (focusSweep.enabled) {
                maxOf(laserMaxDepthMm, focusSweep.farCm * 10.0).toFloat()
            } else {
                laserMaxDepthMm.toFloat()
            }
            if (maxLaserZ < 1499f && (focusSweep.enabled || maxLaserZ < 1099f || injectedAutoPlane != null)) {
                clipLaserCamByDepth(out, 80f, maxLaserZ)
            }
            // Autofocus dispatch:
            // - Box/Mesh AF ON: Rough Mesh x Laser Plane front-surface focus (or Box center if no rough mesh),
            //   clamped to calibrated K(D) curve range. Actual physical VCM LENS_FOCUS_DISTANCE drives K(D).
            // - Laser suppressed (Splat / Fusion Pass 1): skip laser AF / focus sweep so clean photo AF runs undisturbed.
            // - Focus Sweep ON: continuously sweeps lens focus across detected multi-depth laser points.
            // - Default: live laser points continuously drive camera focus.
            if (boxAutofocusEnabled) {
                updateBoxAf(targetUpdate, meshSlice)
            } else if (!suppressLaser) {
                if (focusSweep.enabled) {
                    runFocusSweepPass(out, img.timestamp, haveVioTwist)
                } else if (!skipForPreScanHeat) {
                    updateLiveLaserAf(frameSpotLaserReading)
                }
            }
            val meshHook = liveMeshListener
            if (meshHook != null) {
                try {
                    meshHook(img, out, activePose16)
                } catch (t: Throwable) {
                    Log.w(TAG, "live mesh listener failed", t)
                }
            }
            val tSnap0 = System.nanoTime()
            var recordedThisFrame = false
            var keyframeThisFrame = false
            val rec = trackerRecorder
            if (rec != null && recordingActive) {
                if (!rangeGateEnabled || rangeEval.allowCapture) {
                    val frameFocusD = actualFocusDioptersProvider?.invoke(img.timestamp) ?: Float.NaN
                    val status = rec.capture(
                        img, out, out.procMs, activePose16, frameFocusD,
                        omegaCam = if (twistFinite) frameOmegaCamFloat else null,
                        velCam = if (twistFinite) frameVelCamFloat else null,
                        skewSec = wideSkewSec,
                    )
                    recordedThisFrame = status == TrackerRecorder.CaptureStatus.LASER_ONLY ||
                        status == TrackerRecorder.CaptureStatus.KEYFRAME
                    keyframeThisFrame = status == TrackerRecorder.CaptureStatus.KEYFRAME
                } else {
                    rangeSkippedFrames++
                }
            }
            // Read-only live cross-pass 3D laser drift monitor (Signal A, Mono + Stereo, < 0.3 ms/frame).
            if (recordingActive && !suppressLaser && vioRigid != null &&
                (!rangeGateEnabled || rangeEval.allowCapture)
            ) {
                liveLaserDriftMonitor.feedFrameResult(out, vioRigid, img.timestamp, targetTracker.anchor)
            }
            if (activePose16 != null) {
                lastVioPose16 = activePose16.copyOf()
            }
            val splatImgHook = splatLiveImageHook
            if (splatImgHook != null) {
                try {
                    val fFocusD = actualFocusDioptersProvider?.invoke(img.timestamp) ?: Float.NaN
                    val fSkewNs = if (wideSkewSec.isFinite() && wideSkewSec > 0.0) (wideSkewSec * 1e9).toLong() else 0L
                    splatImgHook(
                        img,
                        vioRigid,
                        activePose16,
                        if (twistFinite) frameOmegaCamFloat else null,
                        fSkewNs,
                        fFocusD,
                    )
                } catch (t: Throwable) {
                    Log.w(TAG, "splat live-image hook failed", t)
                }
            }
            val splatHook = splatAutoCaptureHook
            if (splatHook != null) {
                try {
                    splatHook(vioRigid)
                } catch (t: Throwable) {
                    Log.w(TAG, "splat auto-capture hook failed", t)
                }
            }
            val previewHook = fusionPreviewListener
            if (previewHook != null && vioRigid != null) {
                val worldLaser = extractWorldLaserMeters(out, vioRigid)
                previewHook(
                    if (recordedThisFrame) worldLaser else null,
                    worldLaser,
                    vioRigid,
                    keyframeThisFrame,
                )
            }
            lastSnapMs = (System.nanoTime() - tSnap0) / 1e6
            results.publish()
            framesProcessed++
            if (ev and FrameResult.Ev.PHOTO_DUE != 0) listener.onPhotoDue()
            listener.onResult(out)
            if (ev and FrameResult.Ev.MESSAGES != 0) pullMessages()
            val now = System.nanoTime()
            lastRestMs = (now - cycle0) / 1e6 - out.procMs - lastSnapMs
            lastEngMs = out.procMs - lastVioMs   // procMs covers VIO front-end + engine call
            lastArLane = if (arPose != null) 1 else 0
            if (now - lastLogNs > 1_000_000_000L) {
                val sec = if (lastLogNs == 0L) 1.0 else (now - lastLogNs) / 1e9
                val curDelivered = deliveredFrames.get()
                val dRate = (curDelivered - lastLogDelivered) / sec
                val pRate = (framesProcessed.toLong() - lastLogProcessed) / sec
                val v = vio
                val uwPart = if (stereoRig != null) " uw=%d".format(uwDeliveredFrames) else ""
                val cnnPart = if (lastLaserCnnActive) {
                    " cnn=%.1fms(%s,-%d/+%d)".format(
                        java.util.Locale.US, lastLaserCnnMs, lastLaserCnnBackend,
                        lastLaserCnnDropped, lastLaserCnnRecovered,
                    )
                } else ""
                val roiPct = out[FrameResult.H.LASER_ROI_FRAC].let { if (it.isFinite()) (it * 100f).toInt() else -1 }
                Log.i(TAG, "stage total=%.1f eng=%.1f board=%.1f laser=%.1f roi=%d%% flt=%.1f stLaser=%.1f vio=%.1f yconv=%.1f feat=%.1f mask=%.1f feed=%.1f snap=%.1f rest=%.1f ar=%d skipB=%d det=%d res=%dx%d delivered=%.1f processed=%.1f%s%s".format(
                    out.procMs, lastEngMs, lastBoardMs, lastLaserMs, roiPct, lastFilterMs, lastStLaserMs, lastVioMs,
                    v?.tYConvMs ?: 0.0, v?.tFeatMs ?: 0.0, v?.tMaskMs ?: 0.0, v?.tFeedMs ?: 0.0,
                    lastSnapMs, lastRestMs, lastArLane, if (desiredSkipBoard) 1 else 0, v?.lastDetN ?: 0,
                    img.width, img.height, dRate, pRate, uwPart, cnnPart))
                val diagPlanes = frameYuvPlanes
                if (!suppressLaser && diagPlanes != null) {
                    var postRaw = 0
                    var postCam = 0
                    out.forEachLayer { kind, _, cnt, _ ->
                        if (kind == FrameResult.Layer.LASER_RAW) postRaw = cnt
                        else if (kind == FrameResult.Layer.LASER_CAM) postCam = cnt
                    }
                    val profile = if (preFilterRawCount > 0 && preMidX.isFinite() && preMidY.isFinite()) {
                        LaserStripeFilter.sampleCrossSection(diagPlanes, preMidX, preMidY, preMidNx, preMidNy)
                    } else {
                        LaserStripeFilter.sampleCenterRowPeak(diagPlanes, laserColor)
                    }
                    val filterStr = if (lastLaserCnnActive) "cnn" else if (laserRidgeFilterEnabled) LaserStripeFilter.lastDiag.compact() else "ridgeOff"
                    val uwGateStr = lastUwGate?.let { " " + it.compact(lastUwGateMs) } ?: ""
                    Log.i(
                        TAG,
                        "laserDiag color=%s peak=%d preRaw=%d postRaw=%d cam=%d st=%d%s %s prof=[%s]".format(
                            java.util.Locale.US,
                            laserColor,
                            out[FrameResult.H.LASER_PEAK].toInt(),
                            preFilterRawCount,
                            postRaw,
                            postCam,
                            lastStereoLaser?.pointCount ?: -1,
                            uwGateStr,
                            filterStr,
                            profile,
                        ),
                    )
                }
                lastLogNs = now
                lastLogDelivered = curDelivered
                lastLogProcessed = framesProcessed.toLong()
            }
        } catch (e: RuntimeException) {
            Log.e(TAG, "frame failed", e)
            report(e.message ?: "frame failed")
        } finally {
            // CRITICAL: Always wait for any in-flight Hexagon HTP NPU read on `img.planes` before `img.close()`.
            val pendingCnn = cnnFuture
            if (pendingCnn != null) {
                runCatching { pendingCnn.get() }
            }
            img.close()
        }
    }

    private fun maybeEmitAutoBoxSnapshot(
        img: android.media.Image,
        p: Array<android.media.Image.Plane>,
        out: FrameResult,
        vioRigid: RigidPose?,
        vr: VioRunner?,
        rig: StereoCameraRig?,
        vioIsUw: Boolean,
        wideVioQueryTsNs: Long,
        tagPoseWide16: DoubleArray?,
    ) {
        val autoBoxCb = pendingAutoBoxCapture ?: return
        pendingAutoBoxCapture = null
        val wantResetLoop = pendingAutoBoxResetLoopMap
        pendingAutoBoxResetLoopMap = false
        var snapPose = vioRigid
        if (wantResetLoop && tagPoseWide16 == null && vr != null && vr.tracking && vr.initialized) {
            // Reset VioLoopCloser + PersistentMap right on es-proc BEFORE querying the View 1 pose
            // so View 1 and View 2 are guaranteed 100% in the identical post-reset kf=0 frame.
            vr.resetLoopMap()
            val fresh16 = vr.queryPoseAtTimestampReadOnly(wideVioQueryTsNs)?.let { p0 ->
                if (vioIsUw && rig != null) StereoCameraRig.transformPoseUwToWide(p0, rig.tWideFromUw) else p0
            }
            if (fresh16 != null) {
                snapPose = RigidPose.fromRowMajor16(fresh16, 1.0)
            }
        }
        refreshArDist()
        val yDup = p[0].buffer.duplicate().also { it.rewind() }
        val uDup = p[1].buffer.duplicate().also { it.rewind() }
        val vDup = p[2].buffer.duplicate().also { it.rewind() }
        val snap = AutoBoxFrameSnapshot(
            width = img.width,
            height = img.height,
            y = ByteArray(yDup.remaining()).also { yDup.get(it) },
            yStride = p[0].rowStride,
            u = ByteArray(uDup.remaining()).also { uDup.get(it) },
            v = ByteArray(vDup.remaining()).also { vDup.get(it) },
            uvStride = p[1].rowStride,
            uvPixelStride = p[1].pixelStride,
            fx = out[FrameResult.H.FX].toDouble(),
            fy = out[FrameResult.H.FY].toDouble(),
            cx = out[FrameResult.H.CX].toDouble(),
            cy = out[FrameResult.H.CY].toDouble(),
            pose = snapPose,
            sensorOrientation = sensorOrientation,
            uw = null,
            stereoRig = null,
            wideDist = arDist.copyOf(),
        )
        try {
            autoBoxCb(snap)
        } catch (t: Throwable) {
            Log.w(TAG, "AutoBox snapshot callback failed", t)
        }
    }

    private fun updateTargetTrackerForFrame(
        img: android.media.Image,
        out: FrameResult,
        vioRigid: RigidPose?,
        vr: VioRunner?,
        tt: TagTracker?,
        rig: StereoCameraRig?,
        vioIsUw: Boolean,
        wideVioQueryTsNs: Long,
        tagPoseWide16: DoubleArray?,
    ): TargetTracker3D.FrameUpdate? {
        val tap = pendingTargetTap
        val fx = out[FrameResult.H.FX].toDouble()
        val fy = out[FrameResult.H.FY].toDouble()
        val cx = out[FrameResult.H.CX].toDouble()
        val cy = out[FrameResult.H.CY].toDouble()
        liveBoxHasTagPose = (tagPoseWide16 != null)
        if (fx.isFinite() && fx > 10.0 && fy.isFinite() && fy > 10.0) {
            refreshArDist()
            synchronized(liveBoxKLock) {
                liveBoxK4[0] = fx
                liveBoxK4[1] = fy
                liveBoxK4[2] = cx
                liveBoxK4[3] = cy
                System.arraycopy(arDist, 0, liveBoxDist5, 0, 5)
                liveBoxW = img.width
                liveBoxH = img.height
            }
        }
        var camOff = -1
        var camCnt = 0
        var rawOff = -1
        var rawCnt = 0
        if (tap != null || targetTracker.isLocked) {
            refreshArDist()
            out.forEachLayer { kind, stride, count, offset ->
                if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                    camOff = offset
                    camCnt = count
                } else if ((kind == FrameResult.Layer.LASER_RAW || kind == FrameResult.Layer.LASER_IN) &&
                    stride == 2 && count > 0 && rawOff < 0
                ) {
                    rawOff = offset
                    rawCnt = count
                }
            }
        }
        val camSlice = if (camOff >= 0 && camCnt > 0) {
            FloatArray(camCnt * 3).also { System.arraycopy(out.data, camOff, it, 0, camCnt * 3) }
        } else null
        val rawSlice = if (rawOff >= 0 && rawCnt > 0) {
            FloatArray(rawCnt * 2).also { System.arraycopy(out.data, rawOff, it, 0, rawCnt * 2) }
        } else null
        var boxPose = vioRigid
        val nudge = pendingBoxDepthNudgeM
        if (nudge != 0.0) {
            pendingBoxDepthNudgeM = 0.0
            targetTracker.nudgeDepthAlongView(nudge, boxPose)
        }
        if (tap != null) {
            pendingTargetTap = null
            // Anchor VioLoopCloser's origin at the box-placement view (when not mid-scan) so
            // stale pre-box keyframes from walking up to the object never pull the box away —
            // unless 12 mm tags already anchor the world constellation.
            val hasMappedTags = tt != null && tt.enabled && (tt.latest?.totalMappedTags ?: 0) > 0
            if (!recordingActive && !preScanVioActive && !targetTracker.isLocked && !hasMappedTags && vr != null && vr.tracking && vr.initialized) {
                vr.resetLoopMap()
                val fresh16 = vr.queryPoseAtTimestampReadOnly(wideVioQueryTsNs)?.let { p0 ->
                    if (vioIsUw && rig != null) StereoCameraRig.transformPoseUwToWide(p0, rig.tWideFromUw) else p0
                }
                if (fresh16 != null && tagPoseWide16 == null) {
                    boxPose = RigidPose.fromRowMajor16(fresh16, 1.0)
                }
            }
            val fallbackM = lastRangeEval.distanceMm.takeIf { it.isFinite() && it in 80.0..1500.0 }
                ?.let { it * 0.001 } ?: 0.30
            val vioLandmarks = if (vr != null && vr.tracking && vr.initialized && tt?.mode != TagTracker.Mode.TAGS_ONLY) {
                runCatching { vr.getWorldLandmarks() }.getOrNull()
            } else null
            val lockedUpd = targetTracker.lockFromTap(
                tapU = tap.first,
                tapV = tap.second,
                frameW = img.width,
                frameH = img.height,
                fx = fx, fy = fy, cx = cx, cy = cy,
                pose = boxPose,
                laserCamMm = camSlice,
                laserCount = camCnt,
                laserRawPx = rawSlice,
                laserRawCount = rawCnt,
                fallbackDepthM = fallbackM,
                dist = arDist,
                vioLandmarksWorldM = vioLandmarks,
            )
            val msg = if (lockedUpd != null) {
                val sizeCm = (lockedUpd.boxSizeM * 100.0).toInt()
                val cmStr = if (lockedUpd.distanceM.isFinite()) " at ${(lockedUpd.distanceM * 100.0).toInt()} cm" else ""
                "3D Scan Box (${sizeCm} cm) placed$cmStr — pinch or use Near/Far to fit"
            } else {
                "Could not place 3D Scan Box"
            }
            targetLockListener?.invoke(targetTracker.anchor, msg)
        }
        val upd = if (targetTracker.isLocked) {
            targetTracker.update(
                img.width, img.height, fx, fy, cx, cy, boxPose,
                camSlice, camCnt, rawSlice, rawCnt,
                dist = arDist,
            )
        } else null
        targetTracker.latestMeshSlice = null
        // Optionally pause Wide stereo VIO while laser is inside the 3D Scan Box; resume stereo outside!
        wideVioPausedByBoxLaser = pauseWideVioInBoxEnabled && targetTracker.anchor != null && upd?.laserInTarget == true
        // Keep native 3D Scan Box point gate (tight convex hull + 3D volume depth filter) synced (deduplicated).
        vio?.setObjectScanBox(targetTracker.anchor, object3DGateQuotaFrac, object3DGateEnabled)
        targetUpdateListener?.invoke(upd)
        return upd
    }

    private fun dispatchFallbackVioVisualFrame(img: android.media.Image, vrFin: VioRunner) {
        runCatching {
            vrFin.setCalibrationRaCoActive(showPlaneRefitMarks && !usingCalibratedPlane)
            val planesFin = img.planes
            val p0 = planesFin[0]
            if (vrFin.stereoSuperVinsRig != null) {
                if (vrFin.stereoVioCamera != null && wideVioPausedByBoxLaser) {
                    val tdFinNs = (vrFin.stereoUwMinusWideTdSec * 1e9).toLong()
                    val uwFin = findClosestUwFrameReadOnly(img.timestamp, tdFinNs, stereoPairMaxGapNs)
                    val claimed = if (uwFin != null && vrFin.canDispatchVisualFrame(uwFin.timestampNs)) {
                        synchronized(stereoPairLock) {
                            if (uwFin.timestampNs > lastStereoPairTsNs) {
                                lastStereoPairTsNs = uwFin.timestampNs
                                true
                            } else false
                        }
                    } else false
                    if (claimed && uwFin != null) {
                        vrFin.dispatchVisualFrameBytes(
                            uwFin.y, uwFin.yStride, uwFin.width, uwFin.height, uwFin.timestampNs,
                            uwFin.u, uwFin.v, uwFin.uvStride, uwFin.uvPixelStride,
                            cam0ReadoutSec = activeUwSkewSec(),
                        )
                    }
                } else {
                    val uwFin = claimBestUwForWide(img.timestamp, vrFin)
                    val needWideUvFin = vrFin.stereoVioCamera == null &&
                        vrFin.detectorMode != VioDetectorMode.XFEAT &&
                        planesFin.size >= 3
                    val wantFullWideFin = uwFin != null && vrFin.stereoVioCamera != null &&
                        vrFin.isNearLoopSnapshot() && isFullWideKeyframeSize(img.width, img.height)
                    val wideY = prepareWideYForVio(
                        p0.buffer, p0.rowStride, img.width, img.height,
                        dstW = vrFin.stereoPyrW, dstH = vrFin.stereoPyrH,
                        allowDownsample = !needWideUvFin && !wantFullWideFin,
                        useFullYPool = wantFullWideFin && !needWideUvFin,
                    )
                    val wideUv = if (needWideUvFin) copyWideUVIntoPool(planesFin[1].buffer, planesFin[2].buffer) else null
                    val wideUvStride = if (wideUv != null) planesFin[1].rowStride else 0
                    val wideUvPixStride = if (wideUv != null) planesFin[1].pixelStride else 0
                    val wideFocusD = actualFocusDioptersProvider?.invoke(img.timestamp) ?: Float.NaN
                    if (!wideY.fromFullPool) {
                        recordWideForStereo(
                            WideYFrame(
                                wideY.bytes, wideY.rowStride, wideY.width, wideY.height, img.timestamp, wideFocusD,
                                wideUv?.first, wideUv?.second, wideUvStride, wideUvPixStride,
                            ),
                        )
                    }
                    if (uwFin != null) {
                        if (vrFin.stereoVioCamera != null) {
                            vrFin.dispatchVisualFramePair(
                                uwFin.y, uwFin.yStride, uwFin.width, uwFin.height,
                                wideY.bytes, wideY.rowStride, wideY.width, wideY.height,
                                uwFin.timestampNs, img.timestamp,
                                cam1FocusDiopters = wideFocusD,
                                u0Bytes = uwFin.u, v0Bytes = uwFin.v,
                                uv0Stride = uwFin.uvStride, uv0PixStride = uwFin.uvPixelStride,
                                cam0ReadoutSec = activeUwSkewSec(),
                                cam1ReadoutSec = activeWideSkewSec(),
                            )
                        } else {
                            vrFin.dispatchVisualFramePair(
                                wideY.bytes, wideY.rowStride, wideY.width, wideY.height,
                                uwFin.y, uwFin.yStride, uwFin.width, uwFin.height,
                                img.timestamp, uwFin.timestampNs,
                                u0Bytes = wideUv?.first, v0Bytes = wideUv?.second,
                                uv0Stride = wideUvStride, uv0PixStride = wideUvPixStride,
                                cam0ReadoutSec = activeWideSkewSec(),
                                cam1ReadoutSec = activeUwSkewSec(),
                                cam0FocusDiopters = wideFocusD,
                            )
                        }
                    }
                }
            } else if (vrFin.stereoVioCamera == null) {
                val uBuf = if (planesFin.size >= 3) planesFin[1].buffer else null
                val vBuf = if (planesFin.size >= 3) planesFin[2].buffer else null
                val uvStr = if (planesFin.size >= 3) planesFin[1].rowStride else 0
                val uvPix = if (planesFin.size >= 3) planesFin[1].pixelStride else 0
                val wideFocusD = actualFocusDioptersProvider?.invoke(img.timestamp) ?: Float.NaN
                vrFin.dispatchVisualFrame(
                    p0.buffer, p0.rowStride, img.width, img.height, img.timestamp,
                    uBuf, vBuf, uvStr, uvPix,
                    cam0ReadoutSec = activeWideSkewSec(),
                    cam0FocusDiopters = wideFocusD,
                )
            }
        }
    }

    private fun persistDiodeOffsetIfDirty() {
        if (!diodeOffsetEstimator.consumeDirty()) return
        val off = diodeOffsetEstimator.lockedOffsetMm
        if (!off.isFinite()) return
        val colPct = if (diodeOffsetEstimator.bestCollisionRate.isFinite()) {
            diodeOffsetEstimator.bestCollisionRate * 100.0
        } else 0.0
        Log.i(
            TAG,
            "DiodeOffsetEstimator locked: L_long=%+.1fmm (frames=%d, col=%.2f%%)".format(
                java.util.Locale.US, off, diodeOffsetEstimator.framesObserved, colPct,
            ),
        )
        runCatching {
            autoPlaneSaveExecutor.execute {
                diodeOffsetEstimator.saveToFile(diodeOffsetFile)
            }
        }
    }

    /** Runs Exp 3 epipolar stereo laser triangulation and optionally injects LASER_CAM. */
    private fun runStereoLaserTriangulation(
        out: FrameResult,
        wideW: Int,
        wideH: Int,
        wideTsNs: Long,
        uw: StereoLaserTriangulator.UwYuvFrame?,
        rig: StereoCameraRig,
        haveVioTwist: Boolean,
        vioRigid: RigidPose?,
        vioOnlyRigid: RigidPose?,
        vr: VioRunner?,
        wideSkewSec: Double,
        uwSkewSec: Double,
        injectedAutoPlane: AutoLaserPlane.PlaneModel? = null,
        cnnRecoveredCount: Int = 0,
        useBoardPlane: Boolean = false,
        wideYuv: LaserStripeFilter.YuvPlanes? = null,
    ) {
        var rawOffset = -1
        var rawCount = 0
        var existingCamOffset = -1
        var existingCamCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
            } else if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                existingCamOffset = offset
                existingCamCount = count
            }
        }
        if (rawOffset < 0 || rawCount < 4) {
            lastStereoLaser = null
            lastUwGate = null
            lastUwGateMs = 0.0
            return
        }
        refreshArDist()
        // `out` already carries exact per-frame focus-compensated intrinsics K(D) written right
        // after nativeProcess/nativeProcessAr (zero double-application).
        val wFx = out[FrameResult.H.FX].toDouble()
        val wFy = out[FrameResult.H.FY].toDouble()
        val wCx = out[FrameResult.H.CX].toDouble()
        val wCy = out[FrameResult.H.CY].toDouble()
        if (!wFx.isFinite() || wFx <= 10.0 || !wFy.isFinite() || wFy <= 10.0) return

        val wideCam = StereoLaserTriangulator.CameraModel(
            wideW, wideH, wFx, wFy, wCx, wCy, arDist,
        )

        val prevPlane = autoLaserPlane.lockedPlane
        // Once a rigid laser plane is locked (or calibrated), throttle the 4-15 ms epipolar UW
        // cross-check:
        //  - Hard lock (VIO-surface or calibrated board plane): 2 Hz (every 30th @ 60 fps)
        //  - Soft stereo fallback lock (stereo_laser_direct + stereo plane): 10 Hz (every 6th @ 60 fps)
        //    so `processed` FPS stays crisp (~45-55 fps) while VIO-surface refit runs.
        //  - Unlocked plane: every frame so initial lock is instant.
        val hardLocked = useBoardPlane ||
            prevPlane?.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
            prevPlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT ||
            (!stereoLaserDirect && prevPlane != null) ||
            (recordingActive && prevPlane != null)
        val softStereoLocked = prevPlane != null && !hardLocked
        val needRefitAfStereoSeed = shouldRunRefitAfStereoSeed(
            showPlaneRefitMarks = showPlaneRefitMarks,
            activeAutoPlane = prevPlane,
            priorGoodPlane = priorGoodAutoPlane,
            refitAfPlane = refitAfStereoPlane.lockedPlane,
        )
        val skipStereoDuringVioRefit = showPlaneRefitMarks && vr != null && vr.initialized && !needRefitAfStereoSeed
        val runEpipolarStereo = when {
            skipStereoDuringVioRefit -> false
            needRefitAfStereoSeed -> true
            hardLocked -> (stereoLaserCheckCounter++ % (if (targetFps >= 50) 30 else 15)) == 0
            softStereoLocked -> (stereoLaserCheckCounter++ % (if (targetFps >= 50) 6 else 3)) == 0
            else -> {
                stereoLaserCheckCounter = 0
                true
            }
        }

        val boxSpanM = targetTracker.cameraDepthSpanM(vioRigid)
        val zMinMm = if (boxSpanM != null) {
            (boxSpanM.first * 1000.0 - 100.0).coerceIn(100.0, 1400.0)
        } else {
            100.0
        }
        val zMaxMm = if (boxSpanM != null) {
            (boxSpanM.second * 1000.0 + 100.0).coerceIn(maxOf(zMinMm + 100.0, 200.0), 1500.0)
        } else {
            1500.0
        }

        val uwGuess = rig.uwInfo.guess
        val uwCam: StereoLaserTriangulator.CameraModel?
        val dtSec: Double
        if (uw != null && uwGuess != null && uwGuess.width > 1.0 && uwGuess.height > 1.0) {
            val uwScale = activeUwFocalScale()
            val uwScaled = VioRunner.scaleIntrinsicsWithCrop(
                uwGuess.fx, uwGuess.fy, uwGuess.cx, uwGuess.cy,
                uwGuess.width, uwGuess.height,
                uw.width.toDouble(), uw.height.toDouble(),
                crop = uwStreamCrop,
            )
            uwCam = StereoLaserTriangulator.CameraModel(
                uw.width, uw.height,
                uwScaled[0] * uwScale, uwScaled[1] * uwScale,
                uwScaled[2], uwScaled[3],
                uwGuess.dist,
            )
            val tdBiasSec = vr?.stereoUwMinusWideTdSec ?: 0.0
            dtSec = (uw.timestampNs - wideTsNs) * 1e-9 + tdBiasSec
        } else {
            uwCam = null
            dtSec = 0.0
        }

        fun applyUwPlaneReflectionGate(planeNx: Double, planeNy: Double, planeNz: Double, planeDMm: Double) {
            if (uw == null || uwCam == null) {
                val lOff = diodeOffsetEstimator.lockedOffsetMm
                if (lOff.isFinite()) {
                    val tGate0 = System.nanoTime()
                    val dr = DiodeRayReflectionFilter.filterInPlace(
                        result = out, wideCam = wideCam,
                        planeNx = planeNx, planeNy = planeNy, planeNz = planeNz, planeDMm = planeDMm,
                        diodeOffsetMm = lOff, laserColor = laserColor,
                        wideYuv = wideYuv, dist = arDist,
                    )
                    lastUwGateMs = (System.nanoTime() - tGate0) / 1e6
                    lastUwGate = if (dr.applied) {
                        StereoLaserTriangulator.UwPlaneGateResult(
                            applied = true, keptCount = dr.keptCount,
                            droppedCount = dr.droppedCount, totalCount = rawCount,
                            confirmedCount = 0, inFovCount = 0, outOfFovCount = rawCount,
                            diodeDroppedCount = dr.droppedCount,
                        )
                    } else null
                } else {
                    lastUwGate = null
                    lastUwGateMs = 0.0
                }
                return
            }
            val tGate0 = System.nanoTime()
            lastUwGate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
                result = out,
                wideCam = wideCam,
                uw = uw,
                uwCam = uwCam,
                tUwFromWide = rig.tUwFromWide,
                planeNx = planeNx,
                planeNy = planeNy,
                planeNz = planeNz,
                planeDMm = planeDMm,
                laserColor = laserColor,
                dtSec = dtSec,
                omegaWide = if (haveVioTwist) frameOmegaCam else null,
                velWide = if (haveVioTwist) frameVelCam else null,
                wideSkewSec = wideSkewSec,
                uwSkewSec = uwSkewSec,
                dist = arDist,
                wideYuv = wideYuv,
                diodeEstimator = diodeOffsetEstimator,
            )
            lastUwGateMs = (System.nanoTime() - tGate0) / 1e6
            persistDiodeOffsetIfDirty()
        }

        val res: StereoLaserTriangulator.Result? = if (runEpipolarStereo && uw != null && uwCam != null) {
            var planePts: FloatArray? = null
            var planeCount = 0
            if (existingCamOffset >= 0 && existingCamCount > 0 &&
                (useBoardPlane || !stereoLaserDirect || injectedAutoPlane != null)
            ) {
                val need = existingCamCount * 3
                if (stereoPlanePtsScratch.size < need) {
                    stereoPlanePtsScratch = FloatArray(maxOf(need, 4096 * 3))
                }
                System.arraycopy(out.data, existingCamOffset, stereoPlanePtsScratch, 0, need)
                planePts = stereoPlanePtsScratch
                planeCount = existingCamCount
            }
            StereoLaserTriangulator.triangulate(
                widePx = out.data,
                wideOffset = rawOffset,
                wideCount = rawCount,
                wideCam = wideCam,
                uw = uw,
                uwCam = uwCam,
                tUwFromWide = rig.tUwFromWide,
                laserColor = laserColor,
                dtSec = dtSec,
                omegaWide = if (haveVioTwist) frameOmegaCam else null,
                velWide = if (haveVioTwist) frameVelCam else null,
                planeLaserCamMm = planePts,
                planeLaserCount = planeCount,
                zMinMm = zMinMm,
                zMaxMm = zMaxMm,
                wideSkewSec = wideSkewSec,
                uwSkewSec = uwSkewSec,
            )
        } else null
        if (res != null) {
            lastStereoLaser = res
            // Signal B (read-only diagnostic): feed 2 Hz stereo plane-delta readout into the live
            // drift monitor during recording for BOTH Board and Auto planes — NEVER mutates or
            // unlocks the active plane mid-recording.
            if (recordingActive && res.planeDeltaMedianMm.isFinite()) {
                liveLaserDriftMonitor.feedStereoPlaneDelta(
                    deltaMedianMm = res.planeDeltaMedianMm,
                    deltaMadMm = res.planeDeltaMadMm,
                    comparedCount = res.planeComparedCount,
                    timestampNs = wideTsNs,
                )
            }
        }
        // Calibrated ChArUco `laser_plane.json` ALWAYS wins when active (`useBoardPlane == true`):
        // epipolar 16 mm Wide↔UW stereo is diagnostic telemetry ONLY and must NEVER override
        // `laser_plane.json`, replace `LASER_CAM`, or churn `auto_laser_plane.json`.
        // Still run the `< 0.3 ms` live UW laser-plane reflection gate against `laser_plane.json`
        // to strip off-plane glossy/mirror reflections from `LASER_RAW` & `LASER_CAM`.
        if (useBoardPlane) {
            if (res != null && res.planeDeltaMedianMm.isFinite() && kotlin.math.abs(res.planeDeltaMedianMm) > 25.0) {
                val nowNs = System.nanoTime()
                if (nowNs - lastBoardStereoDeltaLogNs >= 30_000_000_000L) {
                    lastBoardStereoDeltaLogNs = nowNs
                    Log.i(
                        TAG,
                        "Board laser_plane.json active (keeping calibrated plane; diagnostic stereo delta=%+.1f±%.1fmm ignored)".format(
                            java.util.Locale.US, res.planeDeltaMedianMm, res.planeDeltaMadMm,
                        ),
                    )
                }
            }
            val boardPlane = loadCalibPlaneCached()
            if (boardPlane != null) {
                applyUwPlaneReflectionGate(boardPlane[0], boardPlane[1], boardPlane[2], boardPlane[3])
            } else {
                lastUwGate = null
                lastUwGateMs = 0.0
            }
            return
        }

        // Freeze the rigid laser plane while actively recording OR during a pre-scan VIO pass
        // (once a plane is already locked) so orbiting a 3D object never unlocks or refits it.
        val allowRefit = !recordingActive && !(preScanVioActive && prevPlane != null)
        val speed = if (haveVioTwist && frameVelCam.all(Double::isFinite)) {
            kotlin.math.sqrt(
                frameVelCam[0] * frameVelCam[0] +
                    frameVelCam[1] * frameVelCam[1] +
                    frameVelCam[2] * frameVelCam[2],
            )
        } else Double.NaN
        val omega = if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
            kotlin.math.sqrt(
                frameOmegaCam[0] * frameOmegaCam[0] +
                    frameOmegaCam[1] * frameOmegaCam[1] +
                    frameOmegaCam[2] * frameOmegaCam[2],
            )
        } else Double.NaN
        val lowMotion = vr?.isZuptActive == true ||
            (haveVioTwist && speed.isFinite() && omega.isFinite() && speed < 0.08 && omega < 0.35)
        val motionOkForVioSurface = !haveVioTwist ||
            ((!speed.isFinite() || speed < 0.25) && (!omega.isFinite() || omega < 0.45))

        // Board-free VIO laser-plane calibration:
        //  1) Primary: `VioOrbitLaserCalibrator` runs multi-view 3D VIO-orbit self-calibration
        //     (`VioLaserPlaneRefiner.refineLiveOrbit`) directly on pure Stereo-UW-VIO camera poses
        //     and undistorted Wide laser rays — zero dependence on sparse live VIO landmarks.
        //  2) Fallback: `VioSurfaceLaserCalibrator` uses converged VIO landmarks on a flat desk
        //     when the user sweeps a flat table without orbiting a 3D object, never overwriting a
        //     locked `SOURCE_VIO_ORBIT [GOOD]` plane.
        // Only run when explicitly refitting on the Calibrate tab (`showPlaneRefitMarks`), when no
        // plane exists yet, or when upgrading a stereo-only fallback — NEVER silently refit an
        // existing VIO plane while aiming at 3D objects on the Scan tab.
        val curLockedBeforeVio = autoLaserPlane.lockedPlane
        val shouldRunVioSurfaceCalib = showPlaneRefitMarks ||
            curLockedBeforeVio == null ||
            curLockedBeforeVio.source == AutoLaserPlane.SOURCE_STEREO
        if (allowRefit && !usingCalibratedPlane && pendingBaselineJumpWarning == null &&
            shouldRunVioSurfaceCalib &&
            vr != null && vr.initialized && vioOnlyRigid != null && rawCount >= 10
        ) {
            val needUpgrade = showPlaneRefitMarks || curLockedBeforeVio == null || curLockedBeforeVio.source == AutoLaserPlane.SOURCE_STEREO
            val vioSurfStride = if (needUpgrade) (if (targetFps >= 50) 2 else 1) else (if (targetFps >= 50) 6 else 3)
            if ((vioSurfaceFeedCounter++ % vioSurfStride) == 0) {
                val wantOrbitMode = boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT
                if (wantOrbitMode && rawCount >= 18) {
                    val orbitSeed = autoLaserPlane.lockedPlane
                        ?: priorGoodAutoPlane
                        ?: vioSurfaceCalibrator.lockedPlane
                    val vioTsSec = if (vr.stereoVioCamera != null) {
                        (wideTsNs - (vr.stereoUwMinusWideTdSec * 1e9).toLong()) * 1e-9
                    } else {
                        wideTsNs * 1e-9
                    }
                    val orbitRsTwist = if (haveVioTwist && wideSkewSec > 0.0) {
                        LaserRollingShutter.FrameTwist.create(
                            skewSec = wideSkewSec,
                            omegaX = frameOmegaCam[0],
                            omegaY = frameOmegaCam[1],
                            omegaZ = frameOmegaCam[2],
                            velX = frameVelCam[0],
                            velY = frameVelCam[1],
                            velZ = frameVelCam[2],
                            fy = wideCam.fy,
                            cy = wideCam.cy,
                            frameHeight = wideCam.height,
                            dist = wideCam.dist,
                        )
                    } else null
                    val dispatchResetSeq = onlinePlaneResetSeq.get()
                    val dispatchRefitMarks = showPlaneRefitMarks
                    vioOrbitCalibrator.feed(
                        poseWorldToCam = vioOnlyRigid,
                        widePx = out.data,
                        wideOffset = rawOffset,
                        wideCount = rawCount,
                        wideCam = wideCam,
                        vioTsSec = vioTsSec,
                        seedPlane = orbitSeed,
                        vioRebootEpoch = vr.rebootEpoch,
                        motionAcceptable = motionOkForVioSurface,
                        rsTwist = orbitRsTwist,
                        asyncSolve = true,
                        poseGraphDeltas6DoFProvider = { vr.exportPoseGraphDeltas6DoF() },
                        fastGlobalBaProvider = {
                            val sh = vr.snapshotGlobalVisualBa()
                            val res = if (sh != 0L) VioRunner.solveFastLiveGlobalBaSnapshot(sh) else null
                            val d = res?.deltas6DoF
                            if (d != null) VioOrbitLaserCalibrator.FastBaBundle(d, res.optPointsWorldM) else null
                        },
                        onSolved = { orbitPlane ->
                            handler.post { applyVioOrbitPlaneLocked(orbitPlane, dispatchResetSeq, dispatchRefitMarks) }
                        },
                    )
                    if (showPlaneRefitMarks) {
                        val nowOrbNs = System.nanoTime()
                        if (nowOrbNs - lastVioOrbitDiagLogNs >= 1_000_000_000L) {
                            lastVioOrbitDiagLogNs = nowOrbNs
                            val ost = vioOrbitCalibrator.lastStatus
                            Log.i(
                                TAG,
                                "VioOrbitDiag: fr=%d sec=%d/%d az=%.0f/%.0fdeg err=%.2fmm ba=%s solving=%s reason=%s diag=%s".format(
                                    java.util.Locale.US,
                                    ost.framesAccepted, ost.sectorsPopulated, ost.requiredSectors,
                                    ost.azimuthSpanDeg, ost.requiredSpanDeg,
                                    if (ost.alignErrorMm.isFinite()) ost.alignErrorMm else -1.0,
                                    if (ost.baSolving) "RUN" else if (ost.baPolished) "OK" else "no",
                                    ost.solving, ost.rejectReason, ost.lastSolveDiag,
                                ),
                            )
                        }
                    }
                }
                // Run 12–56 cm VIO-Surface distance-bin calibrator whenever DISTANCE_SWEEP mode is
                // selected (including during interactive Refit Plane so the on-screen 12–56 cm meter
                // fills live), or as a flat-desk background fallback when VIO-Orbit hasn't locked yet.
                val skipVioSurface = (wantOrbitMode && showPlaneRefitMarks) ||
                    (wantOrbitMode && (vioOrbitCalibrator.lockedPlane != null ||
                        autoLaserPlane.lockedPlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT))
                val landmarks = if (!skipVioSurface) runCatching { vr.getWorldLandmarks(256) }.getOrNull() ?: FloatArray(0) else FloatArray(0)
                val loopAnchors = if (!skipVioSurface) runCatching { vr.getLoopAnchorPointsWorld(384) }.getOrNull() ?: FloatArray(0) else FloatArray(0)
                if (!skipVioSurface && landmarks.size + loopAnchors.size >= 18) {
                    val vioSurfPlane = vioSurfaceCalibrator.feed(
                        worldLandmarksM = landmarks,
                        poseWorldToCam = vioOnlyRigid,
                        widePx = out.data,
                        wideOffset = rawOffset,
                        wideCount = rawCount,
                        wideCam = wideCam,
                        vioRebootEpoch = vr.rebootEpoch,
                        allowRefit = true,
                        motionAcceptable = motionOkForVioSurface,
                        loopAnchorPointsM = loopAnchors,
                        loopClosureEpoch = vr.loopClosureCount,
                    )
                    val allowAcceptSurf = if (showPlaneRefitMarks) {
                        !wantOrbitMode
                    } else {
                        vioOrbitCalibrator.lockedPlane == null &&
                            autoLaserPlane.lockedPlane?.source != AutoLaserPlane.SOURCE_VIO_ORBIT
                    }
                    if (vioSurfPlane != null && vioSurfPlane !== lastVioSurfacePlaneRef && allowAcceptSurf) {
                        lastVioSurfacePlaneRef = vioSurfPlane
                        autoLaserPlane.seedPlane(vioSurfPlane)
                        if (showPlaneRefitMarks) {
                            // Interactive 12–56 cm Distance Sweep refit: keep candidate live in memory
                            // for explicit "Save Plane" confirmation without clobbering disk mid-sweep.
                            hasUnsavedAutoPlane = true
                            pendingBaselineJumpWarning = null
                            pendingBaselineJumpPlane = null
                        } else if (vioSurfPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                            val prior = priorGoodAutoPlane
                            val jump = if (prior != null) {
                                AutoLaserPlane.checkBaselineJump(prior.baselineMm, vioSurfPlane.baselineMm)
                            } else null
                            if (jump != null && prior != null) {
                                pendingBaselineJumpWarning = jump
                                pendingBaselineJumpPlane = vioSurfPlane
                                Log.w(TAG, jump.message())
                                baselineJumpListener?.invoke(jump, prior, vioSurfPlane)
                            } else {
                                pendingBaselineJumpWarning = null
                                pendingBaselineJumpPlane = null
                                priorGoodAutoPlane = vioSurfPlane
                            }
                        }
                        Log.i(
                            TAG,
                            "VioSurfaceLaserCalibrator locked [%s]: B=%.1fmm yaw=%+.2fdeg roll=%+.2fdeg mad=%.2fmm desk=%.2fmm az=%.0fdeg inl=%d/%d(%.0f%%) zSpan=%.0fmm(%.0f-%.0f) ySpan=%.0fmm bias=%.2fmm est30cm=±%.1fmm bins=%d f=%d n=(%.4f,%.4f,%.4f)".format(
                                java.util.Locale.US,
                                vioSurfPlane.qualityGrade().label,
                                vioSurfPlane.baselineMm, vioSurfPlane.yawDeg, vioSurfPlane.rollDeg,
                                vioSurfPlane.residualMadMm,
                                if (vioSurfPlane.deskMadMm.isFinite()) vioSurfPlane.deskMadMm else -1.0,
                                if (vioSurfPlane.azimuthSpanDeg.isFinite()) vioSurfPlane.azimuthSpanDeg else -1.0,
                                vioSurfPlane.inlierCount, vioSurfPlane.totalPoints, vioSurfPlane.inlierFrac * 100.0,
                                vioSurfPlane.zSpanMm,
                                if (vioSurfPlane.zMinMm.isFinite()) vioSurfPlane.zMinMm else 0.0,
                                if (vioSurfPlane.zMaxMm.isFinite()) vioSurfPlane.zMaxMm else 0.0,
                                if (vioSurfPlane.ySpanMm.isFinite()) vioSurfPlane.ySpanMm else 0.0,
                                if (vioSurfPlane.maxBinBiasMm.isFinite()) vioSurfPlane.maxBinBiasMm else -1.0,
                                if (vioSurfPlane.estErr30cmMm.isFinite()) vioSurfPlane.estErr30cmMm else -1.0,
                                vioSurfPlane.activeBins, vioSurfPlane.framesAccepted,
                                vioSurfPlane.nx, vioSurfPlane.ny, vioSurfPlane.nz,
                            ),
                        )
                    }
                    if (showPlaneRefitMarks) {
                        val nowDiagNs = System.nanoTime()
                        if (nowDiagNs - lastVioSurfaceDiagLogNs >= 1_000_000_000L) {
                            lastVioSurfaceDiagLogNs = nowDiagNs
                            val dg = vioSurfaceCalibrator.lastDiag
                            val st = vioSurfaceCalibrator.lastStatus
                            Log.i(
                                TAG,
                                "VioSurfaceDiag: lm=%d anc=%d front=%d inl=%d(%.0f%%) mad=%.1fmm px=%d add=%d bins=%d/%d span=%.0fmm az=%.0fdeg pts=%d/%d reason=%s solve=%s".format(
                                    java.util.Locale.US,
                                    dg.lmCount, dg.anchorCount, dg.frontCount,
                                    dg.bestInliers, dg.inlierFrac * 100.0,
                                    if (dg.surfaceMadMm.isFinite()) dg.surfaceMadMm else -1.0,
                                    dg.laserCount, dg.addedPoints,
                                    st.activeBins, st.requiredBins, st.zSpanMm, st.azimuthSpanDeg,
                                    st.totalPoints, st.requiredPoints, dg.rejectReason, dg.solveReason,
                                ),
                            )
                        }
                    }
                }
            }
        }

        // During explicit board-free VIO-surface Refit Plane (`showPlaneRefitMarks`), NEVER let
        // noisy 15 mm stereo race in and lock `source=stereo` ahead of `VioSurfaceLaserCalibrator`.
        val blockStereoDuringVioRefit = showPlaneRefitMarks && vr != null
        if (blockStereoDuringVioRefit && res != null && res.pointCount >= 16 && refitAfStereoPlane.lockedPlane == null) {
            // Cold first-time calibration with no prior plane: lock a private AF-only stereo plane
            // in ~5 frames so Live Laser AF stays active at 60 Hz without touching `autoLaserPlane`.
            refitAfStereoPlane.feedStereoPoints(
                res.pointsWideMm, res.pointCount,
                allowRefit = true,
                lowMotion = lowMotion,
            )
        }
        val activePlane = if (res != null && res.pointCount >= 16 && !blockStereoDuringVioRefit) {
            autoLaserPlane.feedStereoPoints(
                res.pointsWideMm, res.pointCount,
                allowRefit = allowRefit,
                lowMotion = lowMotion,
            )
        } else {
            autoLaserPlane.lockedPlane ?: prevPlane
        }
        val nowPlaneSaveNs = System.nanoTime()
        val planeSourceUpgraded = activePlane != null && activePlane.source != lastSavedAutoPlaneRef?.source
        val maxSaveMadMm = if (activePlane?.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
            activePlane?.source == AutoLaserPlane.SOURCE_VIO_ORBIT
        ) 3.8 else 2.4
        // Never persist a noisy 15 mm stereo-only fallback onto disk while actively refitting a
        // board-free VIO-surface plane — otherwise aborting early traps scans on source=stereo.
        val blockStereoPersistDuringRefit =
            showPlaneRefitMarks && activePlane?.source == AutoLaserPlane.SOURCE_STEREO
        if (activePlane != null && activePlane !== lastSavedAutoPlaneRef && allowRefit &&
            !showPlaneRefitMarks &&
            pendingBaselineJumpWarning == null &&
            !blockStereoPersistDuringRefit &&
            activePlane.residualMadMm <= maxSaveMadMm &&
            (planeSourceUpgraded || lastAutoPlaneSaveNs == 0L || (nowPlaneSaveNs - lastAutoPlaneSaveNs) >= 3_000_000_000L)
        ) {
            hasUnsavedAutoPlane = false
            lastSavedAutoPlaneRef = activePlane
            lastAutoPlaneSaveNs = nowPlaneSaveNs
            runCatching {
                autoPlaneSaveExecutor.execute {
                    autoLaserPlane.saveToFile(autoLaserPlaneFile)
                }
            }
        }
        if (activePlane != null &&
            (!lastLoggedAutoPlaneBaselineMm.isFinite() ||
                kotlin.math.abs(activePlane.baselineMm - lastLoggedAutoPlaneBaselineMm) > 2.0)
        ) {
            lastLoggedAutoPlaneBaselineMm = activePlane.baselineMm
            Log.i(
                TAG,
                "AutoLaserPlane locked: baseline=%.1fmm mad=%.2fmm inliers=%d zSpan=%.0fmm n=(%.3f,%.3f,%.3f)".format(
                    java.util.Locale.US,
                    activePlane.baselineMm, activePlane.residualMadMm,
                    activePlane.inlierCount, activePlane.zSpanMm,
                    activePlane.nx, activePlane.ny, activePlane.nz,
                ),
            )
        }
        if (activePlane != null) {
            val rustAlreadyTriangulated =
                injectedAutoPlane === activePlane && cnnRecoveredCount == 0 && existingCamCount >= 4
            if (rustAlreadyTriangulated) {
                clipLaserCamByDepth(out, 80f, 1100f)
            } else {
                val need = rawCount * 3
                if (planeTriangulateScratch.size < need) {
                    planeTriangulateScratch = FloatArray(maxOf(need, 4096 * 3))
                }
                val triCount = AutoLaserPlane.triangulateWidePixelsInto(
                    activePlane, out.data, rawOffset, rawCount, wideCam, planeTriangulateScratch,
                )
                if (triCount >= 4) {
                    StereoLaserTriangulator.injectLaserCamIntoResult(out, planeTriangulateScratch, triCount)
                } else {
                    // Never fall back to noisy un-constrained per-frame stereo points (or stale
                    // mismatched calibrated points) once the rigid laser plane is locked.
                    StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
                }
            }
            if (!showPlaneRefitMarks) {
                applyUwPlaneReflectionGate(activePlane.nx, activePlane.ny, activePlane.nz, -activePlane.dMm)
            } else {
                lastUwGate = null
                lastUwGateMs = 0.0
            }
        } else {
            // Board-Free Laser Calibration (`showPlaneRefitMarks`) clears `autoLaserPlane.lockedPlane`
            // so VIO-orbit can solve fresh; still triangulate `LASER_CAM` from the private AF fallback
            // plane (`< 0.03 ms`, never fed to VIO or `VioOrbitLaserCalibrator`) so Live Laser AF
            // stays continuously active while orbiting!
            val afFallback = selectRefitAfFallbackPlane(
                showPlaneRefitMarks = showPlaneRefitMarks,
                activeAutoPlane = null,
                priorGoodPlane = priorGoodAutoPlane,
                refitAfPlane = refitAfStereoPlane.lockedPlane,
            )
            val afTriCount = if (afFallback != null && rawCount >= 4) {
                val need = rawCount * 3
                if (planeTriangulateScratch.size < need) {
                    planeTriangulateScratch = FloatArray(maxOf(need, 4096 * 3))
                }
                AutoLaserPlane.triangulateWidePixelsInto(
                    afFallback, out.data, rawOffset, rawCount, wideCam, planeTriangulateScratch,
                )
            } else 0
            if (afTriCount >= 4) {
                StereoLaserTriangulator.injectLaserCamIntoResult(out, planeTriangulateScratch, afTriCount)
                lastUwGate = null
                lastUwGateMs = 0.0
            } else if (res != null && res.pointCount >= 4) {
                StereoLaserTriangulator.injectLaserCamIntoResult(out, res.pointsWideMm, res.pointCount)
                lastUwGate = null
                lastUwGateMs = 0.0
            } else {
                if (injectedAutoPlane != null) {
                    StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
                }
                lastUwGate = null
                lastUwGateMs = 0.0
            }
        }
    }

    private fun clearOnlinePlaneRing() {
        onlinePlaneKfs.clear()
        onlinePlaneYawsDeg.clear()
        onlinePlaneLastPose = null
        onlinePlaneRef = null
    }

    /**
     * Retains a compact 140-keyframe ring buffer of pre-RS camera-frame laser rays + VIO poses
     * while idle (`!recordingActive && autoLaserPlane.lockedPlane != null`) spaced `>= 3°` or `>= 3 cm`.
     * Once yaw span reaches `>= 45°` (`>= 24 KFs`, throttled to at most once per 15 s), dispatches
     * [VioLaserPlaneRefiner.refineRollOnly] asynchronously on [autoPlaneSaveExecutor] and seeds/persists
     * `auto_laser_plane.json` back onto [autoLaserPlane] on the processing thread when improved.
     */
    private fun maybeRecordOnlinePlaneKeyframe(
        out: FrameResult,
        vioRigid: RigidPose,
        lockedPlane: AutoLaserPlane.PlaneModel,
    ) {
        if (showPlaneRefitMarks || pendingBaselineJumpWarning != null ||
            lockedPlane.source == AutoLaserPlane.SOURCE_VIO_SURFACE ||
            (lockedPlane.source == AutoLaserPlane.SOURCE_VIO_ORBIT &&
                lockedPlane.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD)
        ) return
        val resetSeq = onlinePlaneResetSeq.get()
        if (resetSeq != seenOnlinePlaneResetSeq || onlinePlaneRef !== lockedPlane) {
            seenOnlinePlaneResetSeq = resetSeq
            clearOnlinePlaneRing()
            onlinePlaneRef = lockedPlane
        }
        val prev = onlinePlaneLastPose
        if (prev != null && !exceedsOnlineKfSpacing(prev, vioRigid)) {
            return
        }
        var camOff = -1
        var camCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                camOff = offset
                camCount = count
            }
        }
        if (camOff < 0 || camCount < ONLINE_PLANE_MIN_PTS_PER_KF) return

        val step = maxOf(1, (camCount + ONLINE_PLANE_MAX_PTS_PER_KF - 1) / ONLINE_PLANE_MAX_PTS_PER_KF)
        val cap = (camCount + step - 1) / step
        val ptsM = FloatArray(cap * 3)
        var w = 0
        var i = 0
        while (i < camCount && w < cap) {
            val b = camOff + i * 3
            val x = out.data[b]
            val y = out.data[b + 1]
            val z = out.data[b + 2]
            if (x.isFinite() && y.isFinite() && z.isFinite() && z in 80f..1100f) {
                ptsM[w * 3] = x * 0.001f
                ptsM[w * 3 + 1] = y * 0.001f
                ptsM[w * 3 + 2] = z * 0.001f
                w++
            }
            i += step
        }
        if (w < ONLINE_PLANE_MIN_PTS_PER_KF) return
        val packed = if (w == cap) ptsM else ptsM.copyOf(w * 3)
        val r = vioRigid.r
        val yawDeg = Math.toDegrees(kotlin.math.atan2(r[7], r[6]))
        if (!yawDeg.isFinite()) return

        if (onlinePlaneKfs.size >= ONLINE_PLANE_RING_CAP) {
            onlinePlaneKfs.removeFirst()
            onlinePlaneYawsDeg.removeFirst()
        }
        onlinePlaneKfs.addLast(VioLaserPlaneRefiner.InputFrame(vioRigid, packed))
        onlinePlaneYawsDeg.addLast(yawDeg)
        onlinePlaneLastPose = vioRigid

        if (onlinePlaneKfs.size < ONLINE_PLANE_MIN_KFS) return
        val nowNs = System.nanoTime()
        if (lastOnlinePlaneRefineNs != 0L && (nowNs - lastOnlinePlaneRefineNs) < ONLINE_PLANE_INTERVAL_NS) {
            return
        }
        if (onlinePlaneInFlight.get()) return
        val yawSpanDeg = maxPairwiseYawSpanDeg(onlinePlaneYawsDeg)
        if (yawSpanDeg < ONLINE_PLANE_MIN_YAW_SPAN_DEG) return

        val snapshot = ArrayList(onlinePlaneKfs)
        val planeAtDispatch = lockedPlane
        lastOnlinePlaneRefineNs = nowNs
        if (!onlinePlaneInFlight.compareAndSet(false, true)) return
        runCatching {
            autoPlaneSaveExecutor.execute {
                try {
                    val res = VioLaserPlaneRefiner.refineRollOnly(snapshot)
                    if (res != null && !recordingActive) {
                        handler.post {
                            if (!recordingActive && autoLaserPlane.lockedPlane === planeAtDispatch) {
                                autoLaserPlane.seedPlane(res.refinedPlane)
                                val seeded = autoLaserPlane.lockedPlane
                                if (seeded != null) {
                                    clearOnlinePlaneRing()
                                    onlinePlaneRef = seeded
                                    lastSavedAutoPlaneRef = seeded
                                    lastAutoPlaneSaveNs = System.nanoTime()
                                    runCatching {
                                        autoPlaneSaveExecutor.execute {
                                            autoLaserPlane.saveToFile(autoLaserPlaneFile)
                                        }
                                    }
                                    Log.i(
                                        TAG,
                                        "Online VIO roll refine: ny %.4f->%.4f mad %.2f->%.2fmm span=%.0fdeg kfs=%d".format(
                                            java.util.Locale.US,
                                            res.initialPlane.ny, res.refinedPlane.ny,
                                            res.initialErrorMm, res.refinedErrorMm,
                                            res.viewAngleSpanDeg, snapshot.size,
                                        ),
                                    )
                                }
                            }
                        }
                    }
                } catch (t: Throwable) {
                    Log.w(TAG, "Online VIO roll refine failed", t)
                } finally {
                    onlinePlaneInFlight.set(false)
                }
            }
        }.onFailure {
            onlinePlaneInFlight.set(false)
        }
    }

    private fun exceedsOnlineKfSpacing(a: RigidPose, b: RigidPose): Boolean {
        val ar = a.r; val br = b.r
        val tr = ar[0] * br[0] + ar[1] * br[1] + ar[2] * br[2] +
            ar[3] * br[3] + ar[4] * br[4] + ar[5] * br[5] +
            ar[6] * br[6] + ar[7] * br[7] + ar[8] * br[8]
        val rotDeg = Math.toDegrees(kotlin.math.acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
        if (rotDeg >= ONLINE_PLANE_MIN_ROT_DEG) return true
        val at = a.t; val bt = b.t
        val acx = -(ar[0] * at[0] + ar[3] * at[1] + ar[6] * at[2])
        val acy = -(ar[1] * at[0] + ar[4] * at[1] + ar[7] * at[2])
        val acz = -(ar[2] * at[0] + ar[5] * at[1] + ar[8] * at[2])
        val bcx = -(br[0] * bt[0] + br[3] * bt[1] + br[6] * bt[2])
        val bcy = -(br[1] * bt[0] + br[4] * bt[1] + br[7] * bt[2])
        val bcz = -(br[2] * bt[0] + br[5] * bt[1] + br[8] * bt[2])
        val dx = bcx - acx; val dy = bcy - acy; val dz = bcz - acz
        return (dx * dx + dy * dy + dz * dz) >= ONLINE_PLANE_MIN_TRANS_M * ONLINE_PLANE_MIN_TRANS_M
    }

    private fun maxPairwiseYawSpanDeg(yaws: ArrayDeque<Double>): Double {
        val n = yaws.size
        var maxSpan = 0.0
        for (i in 0 until n) {
            val yi = yaws[i]
            for (j in i + 1 until n) {
                var d = kotlin.math.abs(yaws[j] - yi)
                if (d > 180.0) d = 360.0 - d
                if (d > maxSpan) maxSpan = d
            }
        }
        return maxSpan
    }

    /**
     * Loads and caches the calibrated ChArUco laser plane (`n · X = d`, camera frame mm) from
     * `laser_plane.json` and triangulates all `LASER_RAW` pixels onto it when live CNN recovery
     * added dark-surface pixels not yet present in `LASER_CAM`.
     */
    private fun triangulateCalibPlaneIfNeeded(out: FrameResult, wideW: Int, wideH: Int) {
        val plane = loadCalibPlaneCached() ?: return
        var rawOffset = -1
        var rawCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
            }
        }
        if (rawOffset < 0 || rawCount <= 0) return
        refreshArDist()
        // `out` already holds exact per-frame K(D).
        val wFx = out[FrameResult.H.FX].toDouble()
        val wFy = out[FrameResult.H.FY].toDouble()
        val wCx = out[FrameResult.H.CX].toDouble()
        val wCy = out[FrameResult.H.CY].toDouble()
        if (!wFx.isFinite() || wFx <= 10.0 || !wFy.isFinite() || wFy <= 10.0) return
        val wideCam = StereoLaserTriangulator.CameraModel(
            wideW, wideH, wFx, wFy, wCx, wCy, arDist,
        )
        val nx = plane[0]; val ny = plane[1]; val nz = plane[2]; val d = plane[3]
        val pts = FloatArray(rawCount * 3)
        val norm = DoubleArray(2)
        var outN = 0
        for (i in 0 until rawCount) {
            val u = out.data[rawOffset + i * 2].toDouble()
            val v = out.data[rawOffset + i * 2 + 1].toDouble()
            if (!u.isFinite() || !v.isFinite()) continue
            StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
            val denom = nx * norm[0] + ny * norm[1] + nz
            if (!denom.isFinite() || kotlin.math.abs(denom) <= 0.025) continue
            val z = d / denom
            if (!z.isFinite() || z < 80.0 || z > 1100.0) continue
            pts[outN * 3] = (norm[0] * z).toFloat()
            pts[outN * 3 + 1] = (norm[1] * z).toFloat()
            pts[outN * 3 + 2] = z.toFloat()
            outN++
        }
        if (outN >= 4) {
            StereoLaserTriangulator.injectLaserCamIntoResult(out, pts, outN)
        } else {
            StereoLaserTriangulator.replaceLaserCamInResult(out, FloatArray(0), 0)
        }
    }

    private fun loadCalibPlaneCached(): DoubleArray? {
        if (!calibLaserPlaneFile.isFile) {
            calibPlaneMtime = -1L
            calibPlaneND = null
            calibPlaneEngineOk = false
            return null
        }
        val mt = calibLaserPlaneFile.lastModified()
        if (mt == calibPlaneMtime) return calibPlaneND
        calibPlaneMtime = mt
        calibPlaneEngineOk = true
        lastLoggedPlaneKey = ""
        calibPlaneND = runCatching {
            val j = org.json.JSONObject(calibLaserPlaneFile.readText())
            val arr = j.optJSONArray("n") ?: j.optJSONArray("normal") ?: return@runCatching null
            if (arr.length() < 3) return@runCatching null
            val nx = arr.getDouble(0); val ny = arr.getDouble(1); val nz = arr.getDouble(2)
            val d = j.getDouble("d")
            val len = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
            if (!len.isFinite() || len < 1e-6 || !d.isFinite()) return@runCatching null
            doubleArrayOf(nx / len, ny / len, nz / len, d / len)
        }.getOrNull()
        return calibPlaneND
    }

    private fun logActiveLaserPlaneIfChanged(
        decision: PlaneSelectionDecision,
        calibPlane: DoubleArray?,
        autoPlane: AutoLaserPlane.PlaneModel?,
        enginePlaneOk: Boolean,
        enginePlaneStale: Boolean,
    ) {
        val key = when (decision.source) {
            ActivePlaneSource.BOARD_CALIB -> {
                if (calibPlane != null) {
                    "BOARD:%.3f,%.3f,%.3f,%.2f".format(
                        java.util.Locale.US, calibPlane[0], calibPlane[1], calibPlane[2], calibPlane[3],
                    )
                } else {
                    "BOARD:engine"
                }
            }
            ActivePlaneSource.AUTO_PLANE -> {
                val ap = autoPlane
                "AUTO:%s:%.1f:%.3f,%.3f,%.3f:direct=%b:stale=%b".format(
                    java.util.Locale.US,
                    ap?.source ?: "?",
                    ap?.baselineMm ?: -1.0,
                    ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                    stereoLaserDirect,
                    decision.boardStaleFallback,
                )
            }
            ActivePlaneSource.NONE -> {
                "NONE:ok=%b:stale=%b:direct=%b:stereo=%b".format(
                    java.util.Locale.US, enginePlaneOk, enginePlaneStale, stereoLaserDirect, stereoLaserEnabled,
                )
            }
        }
        if (key == lastLoggedPlaneKey) return
        lastLoggedPlaneKey = key
        when (decision.source) {
            ActivePlaneSource.BOARD_CALIB -> {
                if (calibPlane != null) {
                    Log.i(
                        TAG,
                        "Active laser plane: BOARD laser_plane.json baseline=%.1fmm n=(%.4f,%.4f,%.4f) d=%.2fmm".format(
                            java.util.Locale.US,
                            kotlin.math.abs(calibPlane[3]), calibPlane[0], calibPlane[1], calibPlane[2], calibPlane[3],
                        ),
                    )
                } else {
                    Log.i(TAG, "Active laser plane: BOARD laser_plane.json (engine PLANE_OK=true)")
                }
            }
            ActivePlaneSource.AUTO_PLANE -> {
                val ap = autoPlane
                if (decision.boardStaleFallback) {
                    Log.w(
                        TAG,
                        "Board laser_plane.json STALE/unusable (PLANE_OK=%b, PLANE_STALE=%b) — falling back to AutoLaserPlane (%s, baseline=%.1fmm n=(%.3f,%.3f,%.3f))".format(
                            java.util.Locale.US,
                            enginePlaneOk, enginePlaneStale,
                            ap?.source ?: "?", ap?.baselineMm ?: -1.0,
                            ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                        ),
                    )
                } else {
                    Log.i(
                        TAG,
                        "Active laser plane: AutoLaserPlane (source=%s, direct=%b) baseline=%.1fmm mad=%.2fmm n=(%.4f,%.4f,%.4f)".format(
                            java.util.Locale.US,
                            ap?.source ?: "?", stereoLaserDirect,
                            ap?.baselineMm ?: -1.0, ap?.residualMadMm ?: -1.0,
                            ap?.nx ?: 0.0, ap?.ny ?: 0.0, ap?.nz ?: 0.0,
                        ),
                    )
                }
            }
            ActivePlaneSource.NONE -> {
                if (decision.boardStaleFallback) {
                    Log.w(
                        TAG,
                        "Active laser plane: NONE — Board laser_plane.json STALE/unusable (PLANE_OK=%b, PLANE_STALE=%b) and no AutoLaserPlane locked".format(
                            java.util.Locale.US, enginePlaneOk, enginePlaneStale,
                        ),
                    )
                } else {
                    Log.i(
                        TAG,
                        "Active laser plane: NONE (uncalibrated; stereo=%b, direct=%b)".format(
                            java.util.Locale.US, stereoLaserEnabled, stereoLaserDirect,
                        ),
                    )
                }
            }
        }
    }

    /** Compacts `LASER_CAM` points in [out] to keep only `z in [minMm, maxMm]`. */
    private fun clipLaserCamByDepth(out: FrameResult, minMm: Float, maxMm: Float) {
        if (runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
            val newLen = runCatching {
                NativeLib.nativeClipLaserCamByDepth(out.data, out.length, minMm, maxMm)
            }.getOrDefault(-1)
            if (newLen > 0) {
                out.length = newLen
                return
            }
        }
        var camOff = -1
        var camCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                camOff = offset
                camCount = count
            }
        }
        if (camOff < 0 || camCount <= 0) return
        val needed = camCount * 3
        if (laserClipScratch.size < needed) {
            laserClipScratch = FloatArray(needed)
        }
        val dst = laserClipScratch
        var kept = 0
        for (i in 0 until camCount) {
            val b = camOff + i * 3
            val x = out.data[b]
            val y = out.data[b + 1]
            val z = out.data[b + 2]
            if (x.isFinite() && y.isFinite() && z.isFinite() && z in minMm..maxMm) {
                val w = kept * 3
                dst[w] = x
                dst[w + 1] = y
                dst[w + 2] = z
                kept++
            }
        }
        if (kept < camCount) {
            StereoLaserTriangulator.replaceLaserCamInResult(out, dst, kept)
        }
    }

    /**
     * Clamps a live AF target diopter (Box AF or Live Laser AF) to the calibrated `K(D)` curve
     * range (with `±0.35 D` padding), or falls back to the VIO-safe band around `refFocusDiopters`
     * when no empirical multi-focus curve is installed.
     */
    internal fun clampAfDiopters(rawD: Double): Double = clampAfDioptersToModel(
        rawD = rawD,
        maxFocusDiopters = maxFocusDiopters.toDouble(),
        refFocusDiopters = refFocusDiopters.toDouble(),
        maxDriftD = maxLaserFocusDriftD,
        calibratedRangeDiopters = focusIntrinsicsModel.calibratedRangeDiopters,
    )

    /**
     * Rough-Mesh × Laser-Plane (or 3D Scan Box center fallback) autofocus:
     * drives Wide VCM focus directly to the front surface where the calibrated laser plane slices
     * the rough mesh (trimmed by live on-object laser points when present), clamped to the
     * calibrated `K(D)` curve range. Actual physical `LENS_FOCUS_DISTANCE` drives `K(D)`.
     */
    private fun updateBoxAf(
        upd: TargetTracker3D.FrameUpdate?,
        meshSlice: RoughMesh3D.FocusSliceResult? = null,
    ) {
        if (meshSlice != null && meshSlice.valid && meshSlice.focusDiopters.isFinite() && meshSlice.focusDiopters > 0.2f) {
            val clamped = clampAfDiopters(meshSlice.focusDiopters.toDouble())
            smoothedBoxFocusD = if (smoothedBoxFocusD.isFinite()) {
                smoothedBoxFocusD * 0.65 + clamped * 0.35
            } else clamped
            lastBoxFocusDiopters = smoothedBoxFocusD.toFloat()
            boxAfListener?.invoke(
                meshSlice.normCx, meshSlice.normCy,
                meshSlice.normHalfW, meshSlice.normHalfH,
                lastBoxFocusDiopters,
            )
            return
        }
        if (upd == null) {
            smoothedBoxFocusD = Double.NaN
            lastBoxFocusDiopters = Float.NaN
            return
        }
        if (!upd.visible) return
        val boxD = upd.boxFocusDiopters
        val targetD = if (boxD.isFinite() && boxD > 0.2f) {
            val clamped = clampAfDiopters(boxD.toDouble())
            smoothedBoxFocusD = if (smoothedBoxFocusD.isFinite()) {
                smoothedBoxFocusD * 0.70 + clamped * 0.30
            } else clamped
            lastBoxFocusDiopters = smoothedBoxFocusD.toFloat()
            lastBoxFocusDiopters
        } else {
            lastBoxFocusDiopters = Float.NaN
            Float.NaN
        }
        boxAfListener?.invoke(upd.boxNormCx, upd.boxNormCy, upd.boxNormHalfW, upd.boxNormHalfH, targetD)
    }

    /**
     * Straight-line break Live Laser AF: detects where a scanned object protrudes off the flat
     * background laser line (works anywhere on screen regardless of phone tilt), focuses directly
     * onto that object break, and applies a brief hold delay on sudden large depth jumps.
     */
    private fun updateLiveLaserAf(spotReading: LaserAfSpotTracker.SpotReading?) {
        val nowMs = android.os.SystemClock.elapsedRealtime()
        val targetD = laserAfTracker.update(spotReading, nowMs, scanning = recordingActive) { rawD ->
            clampAfDiopters(rawD)
        }
        if (!targetD.isFinite() || targetD <= 0.2f) return
        lastLaserFocusDiopters = targetD
        smoothedLiveLaserD = targetD.toDouble()
        if (liveLaserAfEnabled) {
            liveLaserAfListener?.invoke(targetD)
        }
    }

    /** Detects all distinct depths on the live laser line, drives focus sweep only when multi-depth, and applies dynamic DOF sharpness gate. */
    private fun runFocusSweepPass(out: FrameResult, timestampNs: Long, haveVioTwist: Boolean) {
        var camOff = -1
        var camCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                camOff = offset
                camCount = count
            }
        }
        val slice = if (focusSweep.enabled && camOff >= 0 && camCount > 0) {
            val need = camCount * 3
            if (focusSweepPtsScratch.size < need) {
                focusSweepPtsScratch = FloatArray(maxOf(need, 4096 * 3))
            }
            System.arraycopy(out.data, camOff, focusSweepPtsScratch, 0, need)
            focusSweepPtsScratch
        } else null
        val actualD = actualFocusDioptersProvider?.invoke(timestampNs) ?: Float.NaN
        val handSpeed = if (haveVioTwist && frameVelCam.all(Double::isFinite)) {
            kotlin.math.sqrt(
                frameVelCam[0] * frameVelCam[0] +
                    frameVelCam[1] * frameVelCam[1] +
                    frameVelCam[2] * frameVelCam[2],
            )
        } else Double.NaN
        val handOmega = if (haveVioTwist && frameOmegaCam.all(Double::isFinite)) {
            kotlin.math.sqrt(
                frameOmegaCam[0] * frameOmegaCam[0] +
                    frameOmegaCam[1] * frameOmegaCam[1] +
                    frameOmegaCam[2] * frameOmegaCam[2],
            )
        } else Double.NaN
        val st = focusSweep.update(
            nowNs = timestampNs,
            laserCamMm = slice,
            laserCount = camCount,
            maxDiopters = maxFocusDiopters,
            actualLensDiopters = actualD,
            handSpeedMps = handSpeed,
            handOmegaRadps = handOmega,
        )
        focusSweepListener?.invoke(st)
        if (st.sweeping && camOff >= 0 && camCount > 0) {
            val needed = camCount * 3
            if (laserClipScratch.size < needed) {
                laserClipScratch = FloatArray(needed)
            }
            val kept = focusSweep.filterSharpLaserPointsMm(out.data, camOff, camCount, laserClipScratch)
            if (kept in 0 until camCount) {
                StereoLaserTriangulator.replaceLaserCamInResult(out, laserClipScratch, kept)
            }
        }
    }

    // Kalibr live_intrinsics_uw.json supplies calibrated Ultrawide intrinsics directly (CREStereo disabled).
    private fun activeUwFocalScale(): Double = 1.0

    /** Projects Wide camera-frame 3D laser points (mm) into Ultrawide pixel coordinates to mask UW VIO features. */
    /**
     * Synthesize 24 camera-frame 3D points (mm) along the active laser plane `nx*x + ny*y + nz*z = dPos`
     * at the scene's working depth `zRefMm` (and `zRefMm + 110 mm` background desk depth) so VIO keeps
     * background desk/wall laser stripes masked even when 3D-Box ROI skips pixels outside the box.
     */
    private fun synthesizeLaserPlaneCamPoints(
        nx: Double,
        ny: Double,
        nz: Double,
        dPos: Double,
        zRefMm: Double,
    ): FloatArray? {
        val vertical = kotlin.math.abs(nx) >= kotlin.math.abs(ny)
        val denomAxis = if (vertical) nx else ny
        if (!denomAxis.isFinite() || kotlin.math.abs(denomAxis) < 0.15) return null
        val depths = doubleArrayOf(zRefMm, (zRefMm + 110.0).coerceAtMost(1200.0))
        val steps = 12
        val out = FloatArray(depths.size * steps * 3)
        var w = 0
        for (z in depths) {
            for (i in 0 until steps) {
                val frac = -0.75 + 1.50 * (i.toDouble() / (steps - 1))
                val xn: Double
                val yn: Double
                if (vertical) {
                    yn = frac * 0.85
                    xn = (dPos / z - nz - ny * yn) / nx
                } else {
                    xn = frac
                    yn = (dPos / z - nz - nx * xn) / ny
                }
                if (xn.isFinite() && yn.isFinite() && kotlin.math.abs(xn) < 1.6 && kotlin.math.abs(yn) < 1.4) {
                    out[w++] = (xn * z).toFloat()
                    out[w++] = (yn * z).toFloat()
                    out[w++] = z.toFloat()
                }
            }
        }
        return if (w >= 9) (if (w == out.size) out else out.copyOf(w)) else null
    }

    private fun projectLaserCamToUwPixels(
        camMm: FloatArray,
        count: Int,
        rig: StereoCameraRig,
        uwW: Int,
        uwH: Int,
    ): FloatArray {
        val g = rig.uwInfo.guess ?: return FloatArray(0)
        if (g.width <= 1.0 || g.height <= 1.0) return FloatArray(0)
        val uwScale = activeUwFocalScale()
        val uwScaled = VioRunner.scaleIntrinsicsWithCrop(
            g.fx, g.fy, g.cx, g.cy,
            g.width, g.height,
            uwW.toDouble(), uwH.toDouble(),
            crop = uwStreamCrop,
        )
        val fx = uwScaled[0] * uwScale
        val fy = uwScaled[1] * uwScale
        val cx = uwScaled[2]
        val cy = uwScaled[3]
        val t = rig.tUwFromWide
        val tx = t[3] * 1000.0; val ty = t[7] * 1000.0; val tz = t[11] * 1000.0
        val k1 = g.dist.getOrElse(0) { 0.0 }
        val k2 = g.dist.getOrElse(1) { 0.0 }
        val p1 = g.dist.getOrElse(2) { 0.0 }
        val p2 = g.dist.getOrElse(3) { 0.0 }
        val k3 = g.dist.getOrElse(4) { 0.0 }
        val hasDist = k1 != 0.0 || k2 != 0.0 || p1 != 0.0 || p2 != 0.0 || k3 != 0.0
        val out = FloatArray(count * 2)
        var w = 0
        for (i in 0 until count) {
            val x = camMm[i * 3].toDouble()
            val y = camMm[i * 3 + 1].toDouble()
            val z = camMm[i * 3 + 2].toDouble()
            val uz = t[8] * x + t[9] * y + t[10] * z + tz
            if (!uz.isFinite() || uz <= 20.0) continue
            val ux = t[0] * x + t[1] * y + t[2] * z + tx
            val uy = t[4] * x + t[5] * y + t[6] * z + ty
            val xn = ux / uz
            val yn = uy / uz
            val xd: Double
            val yd: Double
            if (hasDist) {
                val r2 = xn * xn + yn * yn
                if (r2 > 9.0) continue
                val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                if (!radial.isFinite() || radial <= 0.1) continue
                xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            } else {
                xd = xn
                yd = yn
            }
            val u = fx * xd + cx
            val v = fy * yd + cy
            if (u.isFinite() && v.isFinite() && u >= 0.0 && u < uwW && v >= 0.0 && v < uwH) {
                out[w++] = u.toFloat()
                out[w++] = v.toFloat()
            }
        }
        return if (w == out.size) out else out.copyOf(w)
    }

    private fun extractWorldLaserMeters(r: FrameResult, pose: RigidPose): FloatArray? {
        if (runCatching { NativeLib.hasSuperVins }.getOrDefault(false)) {
            var camCount = 0
            r.forEachLayer { kind, stride, count, _ ->
                if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camCount == 0) {
                    camCount = count
                }
            }
            if (camCount <= 0) return null
            val nativePts = runCatching {
                val buf = FloatArray(camCount * 3)
                val kept = NativeLib.nativeProjectLaserWorldAndFeedDrift(
                    handle = 0L,
                    frameData = r.data,
                    frameLength = r.length,
                    camOffset = -1,
                    camCount = 0,
                    clipMinMm = 0f,
                    clipMaxMm = 0f,
                    poseR9 = pose.r,
                    poseT3 = pose.t,
                    timestampNs = 0L,
                    scanBox7 = null,
                    feedDrift = false,
                    outWorldMeters = buf,
                    outMetrics9 = null,
                )
                if (kept > 0) (if (kept * 3 == buf.size) buf else buf.copyOf(kept * 3)) else FloatArray(0)
            }.getOrNull()
            if (nativePts != null) return nativePts.takeIf { it.size >= 3 }
        }
        var out: FloatArray? = null
        r.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                val pts = FloatArray(count * 3)
                var w = 0
                for (i in 0 until count) {
                    val lx = r.data[offset + i * 3] / 1000.0
                    val ly = r.data[offset + i * 3 + 1] / 1000.0
                    val lz = r.data[offset + i * 3 + 2] / 1000.0
                    if (!lx.isFinite() || !ly.isFinite() || !lz.isFinite() || lz <= 0.04 || lz > 4.0) continue
                    val wp = pose.cameraToWorld(lx, ly, lz)
                    pts[w++] = wp[0].toFloat()
                    pts[w++] = wp[1].toFloat()
                    pts[w++] = wp[2].toFloat()
                }
                if (w >= 3) out = if (w == pts.size) pts else pts.copyOf(w)
            }
        }
        return out
    }

    // ---------------------------------------------------------------- VIO AR lane
    // The engine AR lane wants the pose board-frame -> camera in MILLIMETRES. VIO gives
    // world-frame -> camera in metres. A board detection supplies the one-time anchor
    // T_board<-world; it is validated against later board detections before AR frames are fed.
    private var arLane = false
    private var anchorSet = false
    private val anchor = DoubleArray(16)
    private var anchorGood = 0
    private var anchorReadyLogged = false
    private val arK = DoubleArray(11)
    private val frameArK = DoubleArray(11)
    private var lastArSkipLogNs = 0L
    private var lastAnchorLogNs = 0L
    @Volatile private var lastVio: VioRunner? = null

    private fun sendArMode(on: Boolean) {
        if (handle == 0L) return
        try {
            NativeLib.nativeCommand(handle, Cmd.AR_MODE.code, if (on) "1" else "0")
            pullMessages()
        } catch (e: RuntimeException) {
            Log.w(TAG, "AR_MODE command failed", e)
        }
    }

    private var arDistMtime = -1L
    private val arDist = DoubleArray(5)
    private val calBaseK = DoubleArray(6) // fx, fy, cx, cy, w, h from live_intrinsics.json
    private val tagK = DoubleArray(4)     // fx, fy, cx, cy scaled to current frame
    private val lastEngineK = DoubleArray(4)
    private var lastEngineKW = 0
    private var lastEngineKH = 0

    private fun refreshArDist() {
        val f = java.io.File(filesDir, "live_intrinsics.json")
        if (!f.isFile) {
            if (arDistMtime != -1L) {
                arDist.fill(0.0)
                calBaseK.fill(0.0)
                arDistMtime = -1L
            }
            return
        }
        val mt = f.lastModified()
        if (mt == arDistMtime) return
        arDistMtime = mt
        arDist.fill(0.0)
        calBaseK.fill(0.0)
        runCatching {
            val o = org.json.JSONObject(f.readText())
            val arr = o.optJSONArray("dist")
            if (arr != null) {
                for (i in 0 until minOf(5, arr.length())) {
                    val v = arr.optDouble(i, 0.0)
                    if (v.isFinite()) arDist[i] = v
                }
            }
            val fx = o.optDouble("fx", 0.0)
            val fy = o.optDouble("fy", 0.0)
            val cx = o.optDouble("cx", 0.0)
            val cy = o.optDouble("cy", 0.0)
            val w = o.optDouble("width", 0.0)
            val h = o.optDouble("height", 0.0)
            if (fx > 0.0 && fy > 0.0 && w > 1.0 && h > 1.0) {
                calBaseK[0] = fx; calBaseK[1] = fy; calBaseK[2] = cx; calBaseK[3] = cy
                calBaseK[4] = w; calBaseK[5] = h
            }
        }
    }

    private fun refreshTagIntrinsics(w: Int, h: Int, actualFocusD: Double = Double.NaN) {
        refreshArDist()
        val fc = focusIntrinsicsModel.correctionAt(actualFocusD, w, h)
        if (calBaseK[0] > 0.0 && calBaseK[4] > 1.0 && calBaseK[5] > 1.0) {
            val sx = w.toDouble() / calBaseK[4]
            val sy = h.toDouble() / calBaseK[5]
            tagK[0] = calBaseK[0] * sx * fc.fxScale
            tagK[1] = calBaseK[1] * sy * fc.fyScale
            tagK[2] = (calBaseK[2] + 0.5) * sx - 0.5 + fc.dCxPx
            tagK[3] = (calBaseK[3] + 0.5) * sy - 0.5 + fc.dCyPx
        } else if (lastEngineK[0] > 0.0 && lastEngineKW > 0 && lastEngineKH > 0) {
            val sx = w.toDouble() / lastEngineKW
            val sy = h.toDouble() / lastEngineKH
            tagK[0] = lastEngineK[0] * sx * fc.fxScale
            tagK[1] = lastEngineK[1] * sy * fc.fyScale
            tagK[2] = (lastEngineK[2] + 0.5) * sx - 0.5 + fc.dCxPx
            tagK[3] = (lastEngineK[3] + 0.5) * sy - 0.5 + fc.dCyPx
        } else {
            tagK.fill(0.0)
        }
    }

    private fun updateArK(
        out: FrameResult,
        w: Int,
        h: Int,
        staticKValid: Boolean,
        baseFx: Double,
        baseFy: Double,
        baseCx: Double,
        baseCy: Double,
    ) {
        if (!out.flag(FrameResult.H.K_OK) || !staticKValid) return
        refreshArDist()
        // Keep `arK` strictly at the static Kalibr reference K_ref so per-frame `frameArK` K(D)
        // corrections never accumulate or double-apply across AR-lane frames.
        arK[0] = baseFx
        arK[1] = baseFy
        arK[2] = baseCx
        arK[3] = baseCy
        arK[4] = w.toDouble()
        arK[5] = h.toDouble()
        for (i in 0 until 5) arK[6 + i] = arDist[i]
    }

    private fun updateAnchor(
        out: FrameResult,
        frameVioPose: DoubleArray?,
        w: Int,
        h: Int,
        staticKValid: Boolean,
        baseFx: Double,
        baseFy: Double,
        baseCx: Double,
        baseCy: Double,
    ) {
        updateArK(out, w, h, staticKValid, baseFx, baseFy, baseCx, baseCy)
        if (arLane) return
        if (frameVioPose == null || !out.flag(FrameResult.H.DETECTED) || !out.flag(FrameResult.H.PLANE_OK) ||
            !out.flag(FrameResult.H.K_OK) || out.flag(FrameResult.H.SCAN_ON)) return
        val roll = Math.toRadians(out[FrameResult.H.ROLL].toDouble())
        val pitch = Math.toRadians(out[FrameResult.H.PITCH].toDouble())
        val yaw = Math.toRadians(out[FrameResult.H.YAW].toDouble())
        val rbc = AnchorMath.eulerToRbc(roll, pitch, yaw)
        val cb = doubleArrayOf(out[FrameResult.H.CAM_X].toDouble(), out[FrameResult.H.CAM_Y].toDouble(),
                               out[FrameResult.H.CAM_Z].toDouble())
        val rms = out[FrameResult.H.REPROJ_RMS].toDouble()
        if (!rms.isFinite() || rms > 2.0) return
        val m = AnchorMath.worldToCamMm(frameVioPose)
        if (anchorSet) {
            val err = AnchorMath.anchorError(anchor, m, rbc, cb)
            if (err == null) { anchorGood = 0; return }
            val posErr = err[0]
            val rotErr = err[1]
            if (posErr < 15.0 && rotErr < 2.0) {
                anchorGood++
                if (anchorGood >= 15) {
                    if (allowAutoArLane) {
                        arLane = true
                        arLaneReady = true
                        useVioPose = true
                        sendArMode(true)
                        Log.i(TAG, "ANCHOR VERIFIED: pos err %.1f mm, rot err %.2f deg -> AR LANE ENABLED".format(posErr, rotErr))
                    } else if (!anchorReadyLogged) {
                        anchorReadyLogged = true
                        Log.i(TAG, "ANCHOR VERIFIED: pos err %.1f mm, rot err %.2f deg (board-locked mode, AR lane held off)".format(posErr, rotErr))
                    }
                }
            } else {
                AnchorMath.anchorFromMeasurement(rbc, cb, m, anchor)
                anchorGood = 0
                val now = System.nanoTime()
                if (now - lastAnchorLogNs > 1_000_000_000L) {
                    lastAnchorLogNs = now
                    Log.i(TAG, "ANCHOR re-seeded: previous error %.1f mm / %.2f deg".format(posErr, rotErr))
                }
            }
        } else {
            AnchorMath.anchorFromMeasurement(rbc, cb, m, anchor)
            anchorSet = true
            anchorGood = 0
            Log.i(TAG, "ANCHOR candidate from board detection (reproj %.2f px)".format(rms))
        }
    }

    private fun buildArPose(worldToCam: DoubleArray): DoubleArray? {
        if (!anchorSet || !arK[0].isFinite() || arK[0] <= 0.0) return null
        return AnchorMath.boardToCamMm(anchor, AnchorMath.worldToCamMm(worldToCam))
    }

    private fun pullMessages() {
        val json = try {
            NativeLib.nativeMessages(handle)
        } catch (e: RuntimeException) {
            return
        }
        main.post { listener.onMessages(json) }
    }

    private fun report(msg: String) = main.post { listener.onError(msg) }

    /** Process an ARCore camera frame with its pose and intrinsics, on the processing thread. */
    fun processArFrame(
        y: ByteBuffer, yStride: Int,
        u: ByteBuffer, v: ByteBuffer, uvStride: Int, uvPixelStride: Int,
        width: Int, height: Int, timestampNs: Long,
        pose: DoubleArray, intrinsics: DoubleArray, upSign: Double,
    ) = handler.post {
        if (handle == 0L) return@post
        try {
            val out = results.writeBuffer()
            val t0 = System.nanoTime()
            var n = NativeLib.nativeProcessAr(
                handle, y, yStride, u, v, uvStride, uvPixelStride,
                width, height, timestampNs, pose, intrinsics, upSign, out.data,
            )
            out.procMs = (System.nanoTime() - t0) / 1e6
            if (n < 0) {
                out.data = FloatArray(-n * 2)
                n = 0
            }
            out.length = n
            out.timestampNs = timestampNs
            if (n == 0) return@post
            results.publish()
            listener.onResult(out)
            if (out.events() and FrameResult.Ev.MESSAGES != 0) pullMessages()
        } catch (e: RuntimeException) {
            Log.e(TAG, "AR frame failed", e)
            report(e.message ?: "AR frame failed")
        }
    }

    fun release() {
        poseOmegaRing.clear()
        onlinePlaneResetSeq.incrementAndGet()
        wideDrainThread.quitSafely()
        uwDrainThread.quitSafely()
        val leftover = synchronized(widePendingLock) {
            wideDrainScheduled = false
            pendingWideImage.also { pendingWideImage = null }
        }
        leftover?.close()
        handler.post {
            clearOnlinePlaneRing()
            if (cnnExecutorLazy.isInitialized()) cnnExecutor.shutdown()
            autoPlaneSaveExecutor.shutdown()
            vioOrbitCalibrator.close()
            if (handle != 0L) NativeLib.nativeDestroy(handle)
            handle = 0L
        }
        thread.quitSafely()
    }

    companion object {
        private const val TAG = "EasyScanner"
        // Must strictly exceed half the frame period (16.67 ms @ 30 fps, 8.33 ms @ 60 fps)
        // so independent free-running sensor clocks never hit an anti-phase pairing blackout.
        internal const val STEREO_PAIR_MAX_GAP_NS = 18_000_000L
        internal const val STEREO_PAIR_MAX_GAP_60FPS_NS = 9_500_000L
        internal const val UW_HISTORY_SIZE = 5
        internal const val WIDE_HISTORY_SIZE = 4
        internal const val FULL_WIDE_KF_MAX_W = 4200
        internal const val FULL_WIDE_KF_MAX_H = 3200

        internal fun stereoPairMaxGapForFps(targetFps: Int): Long =
            if (targetFps >= 50) STEREO_PAIR_MAX_GAP_60FPS_NS else STEREO_PAIR_MAX_GAP_NS

        internal fun trueStereoExposureGapNs(uwTsNs: Long, wideTsNs: Long, tdUwMinusWideNs: Long): Long =
            kotlin.math.abs((uwTsNs - wideTsNs) + tdUwMinusWideNs)

        /**
         * Picks the stereo partner index in [candidateTsNs] minimizing true exposure gap
         * `|(uwTs - wideTs) + tdUwMinusWideNs|` within [maxGapNs] while keeping the resulting
         * cam0 pair timestamp strictly newer than [lastClaimedTsNs].
         */
        internal fun selectBestStereoPartnerIndex(
            anchorTsNs: Long,
            anchorIsUw: Boolean,
            cam0IsUw: Boolean,
            candidateTsNs: LongArray,
            candidateCount: Int,
            tdUwMinusWideNs: Long,
            maxGapNs: Long,
            lastClaimedTsNs: Long,
        ): Int {
            var bestIdx = -1
            var bestGap = Long.MAX_VALUE
            var bestPairTs = Long.MIN_VALUE
            for (i in 0 until candidateCount) {
                val candTs = candidateTsNs[i]
                if (candTs <= 0L) continue
                val uwTs = if (anchorIsUw) anchorTsNs else candTs
                val wideTs = if (anchorIsUw) candTs else anchorTsNs
                val pairTs = if (cam0IsUw) uwTs else wideTs
                if (pairTs <= lastClaimedTsNs) continue
                val gap = trueStereoExposureGapNs(uwTs, wideTs, tdUwMinusWideNs)
                if (gap <= maxGapNs && (gap < bestGap || (gap == bestGap && pairTs > bestPairTs))) {
                    bestGap = gap
                    bestPairTs = pairTs
                    bestIdx = i
                }
            }
            return bestIdx
        }

        /** True when Wide resolution fits the native `vio_jni.cpp` full-res keyframe gate (up to 12 MP 4080x3060). */
        internal fun isFullWideKeyframeSize(width: Int, height: Int): Boolean =
            width in 640..FULL_WIDE_KF_MAX_W && height in 480..FULL_WIDE_KF_MAX_H
        private const val STEREO_DEPTH_MIN_INTERVAL_NS = 200_000_000L // ~5 Hz (well inside 700 ms mask freshness)
        private const val ONLINE_PLANE_RING_CAP = 140
        private const val ONLINE_PLANE_MIN_KFS = 24
        private const val ONLINE_PLANE_MIN_YAW_SPAN_DEG = 45.0
        private const val ONLINE_PLANE_MIN_ROT_DEG = 3.0
        private const val ONLINE_PLANE_MIN_TRANS_M = 0.03
        private const val ONLINE_PLANE_MAX_PTS_PER_KF = 120
        private const val ONLINE_PLANE_MIN_PTS_PER_KF = 20
        private const val ONLINE_PLANE_INTERVAL_NS = 15_000_000_000L

        /**
         * Pre-scan VIO heat-pacing period (ns) between laser frames (0 = run every frame).
         * - GPU laser offload (`laserGpuAccel == true`): 0 ms when 3D Scan Box ROI is active
         *   (`boxRoiCode >= 0`), gentle 30 Hz (`33 ms`) boxless full-frame.
         * - CPU laser (`laserGpuAccel == false`): original 20 Hz (`50 ms`) boxed / 10 Hz (`100 ms`) boxless.
         */
        internal fun preScanLaserMinPeriodNs(laserGpuAccel: Boolean, boxRoiCode: Int): Long = when {
            laserGpuAccel && boxRoiCode >= 0 -> 0L
            laserGpuAccel -> 33_000_000L
            boxRoiCode == 1 -> 50_000_000L
            else -> 100_000_000L
        }

        enum class ActivePlaneSource {
            BOARD_CALIB,
            AUTO_PLANE,
            NONE,
        }

        data class PlaneSelectionDecision(
            val source: ActivePlaneSource,
            val useBoardPlane: Boolean,
            val shouldInjectAutoPlane: Boolean,
            val boardStaleFallback: Boolean,
        )

        /**
         * Deterministic laser-plane priority policy:
         * 1. Calibrated ChArUco `laser_plane.json` ALWAYS wins whenever present and valid
         *    ([enginePlaneOk]) unless the user explicitly selected [stereoLaserDirect]
         *    ("Use Stereo" / "Refit Plane"). Biased 16 mm Wide↔UW stereo is NEVER allowed to
         *    reject or override a calibrated Board plane.
         * 2. Otherwise fall back to calibration-free `AutoLaserPlane` when [stereoLaserEnabled].
         */
        fun selectActivePlane(
            hasCalibFile: Boolean,
            enginePlaneOk: Boolean,
            enginePlaneStale: Boolean,
            stereoLaserEnabled: Boolean,
            stereoLaserDirect: Boolean,
            hasAutoPlane: Boolean,
        ): PlaneSelectionDecision {
            if (!stereoLaserDirect && enginePlaneOk) {
                return PlaneSelectionDecision(
                    source = ActivePlaneSource.BOARD_CALIB,
                    useBoardPlane = true,
                    shouldInjectAutoPlane = false,
                    boardStaleFallback = false,
                )
            }
            val staleFallback = !stereoLaserDirect && (hasCalibFile || enginePlaneStale) && !enginePlaneOk
            val useAuto = stereoLaserEnabled && hasAutoPlane
            return PlaneSelectionDecision(
                source = if (useAuto) ActivePlaneSource.AUTO_PLANE else ActivePlaneSource.NONE,
                useBoardPlane = false,
                shouldInjectAutoPlane = stereoLaserEnabled,
                boardStaleFallback = staleFallback,
            )
        }

        /**
         * Converts an [AutoLaserPlane.PlaneModel] (`n·X + dMm = 0`, `dMm < 0`) to the
         * `n·X = d` convention (`[nx, ny, nz, -dMm]`) expected by `RoughMesh3D.evaluateLaserPlaneFocus`.
         */
        fun autoLaserPlaneToCamPlaneND(pl: AutoLaserPlane.PlaneModel): DoubleArray =
            doubleArrayOf(pl.nx, pl.ny, pl.nz, -pl.dMm)

        /**
         * Shared AF band clamp for both 3D Scan Box AF and Live Laser AF: keeps VCM focus inside
         * the empirically calibrated `K(D)` curve range (`±CALIB_EXTRAP_PAD_D`), or falls back to
         * the VIO-safe band around [refFocusDiopters] when no empirical curve is saved.
         */
        fun clampAfDioptersToModel(
            rawD: Double,
            maxFocusDiopters: Double,
            refFocusDiopters: Double,
            maxDriftD: Double,
            calibratedRangeDiopters: Pair<Double, Double>?,
        ): Double {
            val hwMaxD = maxFocusDiopters.coerceIn(2.0, 14.0)
            return if (calibratedRangeDiopters != null) {
                rawD.coerceIn(
                    (calibratedRangeDiopters.first - FocusSweepController.CALIB_EXTRAP_PAD_D).coerceAtLeast(0.25),
                    (calibratedRangeDiopters.second + FocusSweepController.CALIB_EXTRAP_PAD_D).coerceAtMost(hwMaxD),
                )
            } else {
                FocusSweepController.clampToVioSafeBand(
                    diopters = rawD,
                    refDiopters = refFocusDiopters,
                    maxDriftD = maxDriftD,
                    minD = 0.25,
                    maxD = hwMaxD,
                )
            }
        }

        /**
         * Selects the private AF-only fallback plane used to populate `LASER_CAM` for Live Laser AF
         * during Board-Free Laser Calibration (`showPlaneRefitMarks == true`) while `autoLaserPlane`
         * is intentionally unlocked (`activeAutoPlane == null`).
         */
        internal fun selectRefitAfFallbackPlane(
            showPlaneRefitMarks: Boolean,
            activeAutoPlane: AutoLaserPlane.PlaneModel?,
            priorGoodPlane: AutoLaserPlane.PlaneModel?,
            refitAfPlane: AutoLaserPlane.PlaneModel?,
        ): AutoLaserPlane.PlaneModel? {
            if (!showPlaneRefitMarks || activeAutoPlane != null) return null
            return priorGoodPlane ?: refitAfPlane
        }

        /**
         * Returns `true` only during a cold first-time Board-Free Laser Calibration when no active,
         * prior-GOOD, or seeded AF fallback plane exists yet, allowing epipolar Wide↔UW stereo to run
         * for ~5 frames until [refitAfPlane] locks so Live Laser AF works from Frame 1.
         */
        internal fun shouldRunRefitAfStereoSeed(
            showPlaneRefitMarks: Boolean,
            activeAutoPlane: AutoLaserPlane.PlaneModel?,
            priorGoodPlane: AutoLaserPlane.PlaneModel?,
            refitAfPlane: AutoLaserPlane.PlaneModel?,
        ): Boolean =
            showPlaneRefitMarks &&
                activeAutoPlane == null &&
                priorGoodPlane == null &&
                refitAfPlane == null
    }
}

/**
 * Rolling-shutter kinematic un-skew for camera-frame triangulated laser points (`LASER_CAM`, mm).
 *
 * Row `v` of a rolling-shutter CMOS sensor is exposed at `dt = skewSec * (v / (H - 1) - 0.5)`
 * relative to the frame-midpoint pose `T(t_mid)`. Transforming the point triangulated at `t_v`
 * back into the midpoint camera frame `C(t_mid)` yields:
 *   `p_mid = exp([omegaCam * dt]_x) * p_tv + velCam * dt * 1000.0`
 */
object LaserRollingShutter {
    private const val MAX_OMEGA_RAD_S = 6.0
    private const val MAX_VEL_M_S = 2.5

    class FrameTwist private constructor(
        val skewSec: Double,
        val omX: Double,
        val omY: Double,
        val omZ: Double,
        val velXMps: Double,
        val velYMps: Double,
        val velZMps: Double,
        val fy: Double,
        val cy: Double,
        val frameHeight: Int,
        val k1: Double,
        val k2: Double,
        val p1: Double,
        val p2: Double,
        val k3: Double,
    ) {
        val hasDist: Boolean = k1 != 0.0 || k2 != 0.0 || p1 != 0.0 || p2 != 0.0 || k3 != 0.0
        private val invHm1: Double = 1.0 / (frameHeight - 1).coerceAtLeast(1).toDouble()

        fun rowDtFromPreRsNorm(xn: Double, yn: Double): Double {
            val yd = if (hasDist) {
                val r2 = (xn * xn + yn * yn).coerceAtMost(2.5)
                val r4 = r2 * r2
                val rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2).coerceIn(0.6, 1.4)
                yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            } else {
                yn
            }
            val vRow = (fy * yd + cy).coerceIn(0.0, (frameHeight - 1).toDouble())
            return skewSec * (vRow * invHm1 - 0.5)
        }

        fun rowDtFromPixelRow(vPx: Double): Double {
            val vRow = vPx.coerceIn(0.0, (frameHeight - 1).toDouble())
            return skewSec * (vRow * invHm1 - 0.5)
        }

        fun rotateRay(px: Double, py: Double, pz: Double, dt: Double, out3: DoubleArray) {
            val rx = omX * dt
            val ry = omY * dt
            val rz = omZ * dt
            val theta = Math.sqrt(rx * rx + ry * ry + rz * rz)
            if (theta > 1e-9) {
                val kx = rx / theta
                val ky = ry / theta
                val kz = rz / theta
                val s = Math.sin(theta)
                val c = Math.cos(theta)
                val c1 = 1.0 - c
                val kdp = kx * px + ky * py + kz * pz
                val cxp = ky * pz - kz * py
                val cyp = kz * px - kx * pz
                val czp = kx * py - ky * px
                out3[0] = px * c + cxp * s + kx * kdp * c1
                out3[1] = py * c + cyp * s + ky * kdp * c1
                out3[2] = pz * c + czp * s + kz * kdp * c1
            } else {
                out3[0] = px + (ry * pz - rz * py)
                out3[1] = py + (rz * px - rx * pz)
                out3[2] = pz + (rx * py - ry * px)
            }
        }

        /** Forward transform `C(t_v) -> C(t_mid)`. [unitScaleFromMeters] is `1.0` for metres, `1000.0` for mm. */
        fun forwardPreRsToMid(
            pxTv: Double,
            pyTv: Double,
            pzTv: Double,
            dt: Double,
            unitScaleFromMeters: Double,
            out3: DoubleArray,
        ) {
            rotateRay(pxTv, pyTv, pzTv, dt, out3)
            out3[0] += velXMps * unitScaleFromMeters * dt
            out3[1] += velYMps * unitScaleFromMeters * dt
            out3[2] += velZMps * unitScaleFromMeters * dt
        }

        /**
         * Exact fixed-point inverse `C(t_mid) -> C(t_v)` writing `[px_tv, py_tv, pz_tv, dt]` to [out4].
         * Converges to `< 1e-4 mm` in 2 iterations across handheld angular rates up to 6 rad/s.
         */
        fun invertMidToPreRs(
            pxMid: Double,
            pyMid: Double,
            pzMid: Double,
            unitScaleFromMeters: Double,
            out4: DoubleArray,
        ): Boolean {
            if (!pxMid.isFinite() || !pyMid.isFinite() || !pzMid.isFinite() || pzMid <= 1e-4 * unitScaleFromMeters) {
                return false
            }
            val vxU = velXMps * unitScaleFromMeters
            val vyU = velYMps * unitScaleFromMeters
            val vzU = velZMps * unitScaleFromMeters
            var dt = rowDtFromPreRsNorm(pxMid / pzMid, pyMid / pzMid)
            var tx = pxMid
            var ty = pyMid
            var tz = pzMid
            for (iter in 0 until 3) {
                val sx = pxMid - vxU * dt
                val sy = pyMid - vyU * dt
                val sz = pzMid - vzU * dt
                rotateRay(sx, sy, sz, -dt, out4)
                tx = out4[0]
                ty = out4[1]
                tz = out4[2]
                if (!tz.isFinite() || tz <= 1e-4 * unitScaleFromMeters) return false
                dt = rowDtFromPreRsNorm(tx / tz, ty / tz)
            }
            out4[0] = tx
            out4[1] = ty
            out4[2] = tz
            out4[3] = dt
            return true
        }

        companion object {
            fun inferFrameHeight(cy: Double, fallbackH: Int = 0): Int {
                if (fallbackH >= 16) return fallbackH
                if (!cy.isFinite() || cy <= 16.0) return 0
                return when {
                    cy in 640.0..820.0 -> 1440
                    cy in 460.0..610.0 -> 1080
                    cy in 310.0..410.0 -> 720
                    cy in 200.0..280.0 -> 480
                    else -> Math.round(cy * 2.0).toInt().coerceAtLeast(16)
                }
            }

            fun create(
                skewSec: Double,
                omegaX: Double,
                omegaY: Double,
                omegaZ: Double,
                velX: Double,
                velY: Double,
                velZ: Double,
                fy: Double,
                cy: Double,
                frameHeight: Int,
                dist: DoubleArray? = null,
            ): FrameTwist? {
                val h = inferFrameHeight(cy, frameHeight)
                if (h < 16 || !skewSec.isFinite() || skewSec < 0.0005 || skewSec > 0.040) return null
                if (!fy.isFinite() || fy <= 10.0 || !cy.isFinite()) return null
                if (!omegaX.isFinite() || !omegaY.isFinite() || !omegaZ.isFinite() ||
                    !velX.isFinite() || !velY.isFinite() || !velZ.isFinite()
                ) return null
                val wNorm = Math.sqrt(omegaX * omegaX + omegaY * omegaY + omegaZ * omegaZ)
                val vNorm = Math.sqrt(velX * velX + velY * velY + velZ * velZ)
                if (wNorm < 1e-4 && vNorm < 1e-4) return null
                val wScale = if (wNorm > MAX_OMEGA_RAD_S) MAX_OMEGA_RAD_S / wNorm else 1.0
                val vScale = if (vNorm > MAX_VEL_M_S) MAX_VEL_M_S / vNorm else 1.0
                return FrameTwist(
                    skewSec = skewSec,
                    omX = omegaX * wScale,
                    omY = omegaY * wScale,
                    omZ = omegaZ * wScale,
                    velXMps = velX * vScale,
                    velYMps = velY * vScale,
                    velZMps = velZ * vScale,
                    fy = fy,
                    cy = cy,
                    frameHeight = h,
                    k1 = dist?.getOrElse(0) { 0.0 } ?: 0.0,
                    k2 = dist?.getOrElse(1) { 0.0 } ?: 0.0,
                    p1 = dist?.getOrElse(2) { 0.0 } ?: 0.0,
                    p2 = dist?.getOrElse(3) { 0.0 } ?: 0.0,
                    k3 = dist?.getOrElse(4) { 0.0 } ?: 0.0,
                )
            }
        }
    }

    fun unskewLaserCamInPlace(
        r: FrameResult,
        skewSec: Double,
        omegaCam: DoubleArray,
        velCam: DoubleArray,
        frameHeight: Int,
        dist: DoubleArray? = null,
    ): Int {
        if (omegaCam.size < 3 || velCam.size < 3) return 0
        val tw = FrameTwist.create(
            skewSec = skewSec,
            omegaX = omegaCam[0],
            omegaY = omegaCam[1],
            omegaZ = omegaCam[2],
            velX = velCam[0],
            velY = velCam[1],
            velZ = velCam[2],
            fy = r[FrameResult.H.FY].toDouble(),
            cy = r[FrameResult.H.CY].toDouble(),
            frameHeight = frameHeight,
            dist = dist,
        ) ?: return 0
        val data = r.data
        val tmp = DoubleArray(3)
        var adjusted = 0

        r.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                for (i in 0 until count) {
                    val idx = offset + i * 3
                    val px = data[idx].toDouble()
                    val py = data[idx + 1].toDouble()
                    val pz = data[idx + 2].toDouble()
                    if (!px.isFinite() || !py.isFinite() || !pz.isFinite() || pz <= 10.0) continue
                    val dt = tw.rowDtFromPreRsNorm(px / pz, py / pz)
                    tw.forwardPreRsToMid(px, py, pz, dt, 1000.0, tmp)
                    data[idx] = tmp[0].toFloat()
                    data[idx + 1] = tmp[1].toFloat()
                    data[idx + 2] = tmp[2].toFloat()
                    adjusted++
                }
            }
        }
        return adjusted
    }
}

/**
 * Small rigid-transform helpers for the board-anchored VIO lane. All transforms are row-major
 * 4x4; translations are millimetres. Conventions (verified against the engine):
 *  - engine pose P: X_cam = R_cb * X_board + t_cb  (board -> camera, mm);
 *  - board header: CAM_X/Y/Z = camera centre in board (mm),
 *    ROLL/PITCH/YAW = euler XYZ (deg) of R_board<-camera = Rz(yaw)Ry(pitch)Rx(roll).
 */
private object AnchorMath {
    fun eulerToRbc(roll: Double, pitch: Double, yaw: Double): DoubleArray {
        val cr = Math.cos(roll); val sr = Math.sin(roll)
        val cp = Math.cos(pitch); val sp = Math.sin(pitch)
        val cy = Math.cos(yaw); val sy = Math.sin(yaw)
        return doubleArrayOf(
            cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
            sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
            -sp, cp * sr, cp * cr
        )
    }

    fun worldToCamMm(pose16: DoubleArray): DoubleArray {
        val m = pose16.copyOf()
        m[3] *= 1000.0
        m[7] *= 1000.0
        m[11] *= 1000.0
        return m
    }

    private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val c = DoubleArray(9)
        for (i in 0..2) for (j in 0..2) {
            var v = 0.0
            for (k in 0..2) v += a[i * 3 + k] * b[k * 3 + j]
            c[i * 3 + j] = v
        }
        return c
    }

    private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
        a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]
    )

    private fun mulVec3(a: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2]
    )

    fun anchorFromMeasurement(rbc: DoubleArray, cb: DoubleArray, m: DoubleArray, out: DoubleArray) {
        val rCw = doubleArrayOf(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10])
        val tCw = doubleArrayOf(m[3], m[7], m[11])
        val rBw = mul3(rbc, rCw)
        val tBw = mulVec3(rbc, tCw)
        for (i in 0..2) {
            out[i * 4 + 0] = rBw[i * 3 + 0]
            out[i * 4 + 1] = rBw[i * 3 + 1]
            out[i * 4 + 2] = rBw[i * 3 + 2]
            out[i * 4 + 3] = tBw[i] + cb[i]
        }
        out[12] = 0.0; out[13] = 0.0; out[14] = 0.0; out[15] = 1.0
    }

    fun boardToCamMm(anchor: DoubleArray, m: DoubleArray): DoubleArray {
        val rBw = doubleArrayOf(anchor[0], anchor[1], anchor[2], anchor[4], anchor[5], anchor[6], anchor[8], anchor[9], anchor[10])
        val tBw = doubleArrayOf(anchor[3], anchor[7], anchor[11])
        val rCw = doubleArrayOf(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10])
        val tCw = doubleArrayOf(m[3], m[7], m[11])
        val rWc = transpose3(rCw)
        val rBc = mul3(rBw, rWc)
        val neg = doubleArrayOf(-tCw[0], -tCw[1], -tCw[2])
        val tmp = mulVec3(rWc, neg)
        val cb = mulVec3(rBw, tmp)
        cb[0] += tBw[0]; cb[1] += tBw[1]; cb[2] += tBw[2]
        val r = transpose3(rBc)
        val t = doubleArrayOf(
            -(r[0] * cb[0] + r[1] * cb[1] + r[2] * cb[2]),
            -(r[3] * cb[0] + r[4] * cb[1] + r[5] * cb[2]),
            -(r[6] * cb[0] + r[7] * cb[1] + r[8] * cb[2])
        )
        return doubleArrayOf(
            r[0], r[1], r[2], t[0],
            r[3], r[4], r[5], t[1],
            r[6], r[7], r[8], t[2],
            0.0, 0.0, 0.0, 1.0
        )
    }

    fun anchorError(anchor: DoubleArray, m: DoubleArray, rbcMeas: DoubleArray, cbMeas: DoubleArray): DoubleArray? {
        val pred = boardToCamMm(anchor, m)
        if (!pred.all { it.isFinite() }) return null
        val rPred = doubleArrayOf(pred[0], pred[1], pred[2], pred[4], pred[5], pred[6], pred[8], pred[9], pred[10])
        val tPred = doubleArrayOf(pred[3], pred[7], pred[11])
        val cPred = doubleArrayOf(
            -(rPred[0] * tPred[0] + rPred[3] * tPred[1] + rPred[6] * tPred[2]),
            -(rPred[1] * tPred[0] + rPred[4] * tPred[1] + rPred[7] * tPred[2]),
            -(rPred[2] * tPred[0] + rPred[5] * tPred[1] + rPred[8] * tPred[2])
        )
        val dp = doubleArrayOf(cPred[0] - cbMeas[0], cPred[1] - cbMeas[1], cPred[2] - cbMeas[2])
        val posErr = Math.sqrt(dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2])
        val rMeas = transpose3(rbcMeas)
        val rel = mul3(transpose3(rPred), rMeas)
        val tr = rel[0] + rel[4] + rel[8]
        val rotErr = Math.toDegrees(Math.acos(Math.max(-1.0, Math.min(1.0, (tr - 1.0) / 2.0))))
        if (!posErr.isFinite() || !rotErr.isFinite()) return null
        return doubleArrayOf(posErr, rotErr)
    }
}

/**
 * Thread-safe timestamp-indexed ring buffer of `(timestampNs, pose16, omegaCam3)` for exact-time
 * SE(3) pose & angular-velocity lookup on delayed high-resolution camera stills.
 */
internal class PoseOmegaRing(private val capacity: Int = 64) {
    private val timestamps = LongArray(capacity)
    private val poses = arrayOfNulls<DoubleArray>(capacity)
    private val omegas = arrayOfNulls<FloatArray>(capacity)
    private var count = 0
    private var head = 0

    @Synchronized
    fun record(timestampNs: Long, pose16: DoubleArray, omegaCam3: FloatArray) {
        if (timestampNs <= 0L || pose16.size < 16 || omegaCam3.size < 3) return
        for (i in 0 until 12) if (!pose16[i].isFinite()) return
        val poseCopy = pose16.copyOf(16)
        val omegaCopy = floatArrayOf(
            if (omegaCam3[0].isFinite()) omegaCam3[0] else 0f,
            if (omegaCam3[1].isFinite()) omegaCam3[1] else 0f,
            if (omegaCam3[2].isFinite()) omegaCam3[2] else 0f,
        )
        timestamps[head] = timestampNs
        poses[head] = poseCopy
        omegas[head] = omegaCopy
        head = (head + 1) % capacity
        if (count < capacity) count++
    }

    @Synchronized
    fun clear() {
        count = 0
        head = 0
        poses.fill(null)
        omegas.fill(null)
    }

    @Synchronized
    fun query(tsNs: Long): Pair<DoubleArray, FloatArray>? {
        if (count == 0 || tsNs <= 0L) return null
        var exactIdx = -1
        var bestExactDiff = EXACT_TOL_NS + 1L
        var beforeIdx = -1
        var beforeTs = Long.MIN_VALUE
        var afterIdx = -1
        var afterTs = Long.MAX_VALUE
        var nearestIdx = -1
        var nearestDiff = Long.MAX_VALUE

        for (k in 0 until count) {
            if (poses[k] == null || omegas[k] == null) continue
            val ts = timestamps[k]
            val diff = kotlin.math.abs(ts - tsNs)
            if (diff < nearestDiff) {
                nearestDiff = diff
                nearestIdx = k
            }
            if (diff <= EXACT_TOL_NS && diff < bestExactDiff) {
                bestExactDiff = diff
                exactIdx = k
            }
            if (ts <= tsNs && ts > beforeTs) {
                beforeTs = ts
                beforeIdx = k
            }
            if (ts >= tsNs && ts < afterTs) {
                afterTs = ts
                afterIdx = k
            }
        }

        if (exactIdx >= 0) {
            return poses[exactIdx]!!.copyOf() to omegas[exactIdx]!!.copyOf()
        }

        if (beforeIdx >= 0 && afterIdx >= 0 && beforeIdx != afterIdx) {
            val dtBefore = tsNs - beforeTs
            val dtAfter = afterTs - tsNs
            val span = afterTs - beforeTs
            if (span > 0L && dtBefore <= MAX_INTERP_GAP_NS && dtAfter <= MAX_INTERP_GAP_NS) {
                val alpha = dtBefore.toDouble() / span.toDouble()
                val p0 = poses[beforeIdx]!!
                val p1 = poses[afterIdx]!!
                val o0 = omegas[beforeIdx]!!
                val o1 = omegas[afterIdx]!!
                val pInterp = interpolatePose16Se3(p0, p1, alpha)
                val oInterp = floatArrayOf(
                    (o0[0] + alpha * (o1[0] - o0[0])).toFloat(),
                    (o0[1] + alpha * (o1[1] - o0[1])).toFloat(),
                    (o0[2] + alpha * (o1[2] - o0[2])).toFloat(),
                )
                return pInterp to oInterp
            }
        }

        if (nearestIdx >= 0 && nearestDiff <= MAX_NEAREST_GAP_NS) {
            return poses[nearestIdx]!!.copyOf() to omegas[nearestIdx]!!.copyOf()
        }
        return null
    }

    companion object {
        private const val EXACT_TOL_NS = 100_000L           // 0.1 ms exact match
        private const val MAX_INTERP_GAP_NS = 150_000_000L  // 150 ms max distance to bracketing timestamps
        private const val MAX_NEAREST_GAP_NS = 250_000_000L // 250 ms nearest-frame fallback

        /**
         * Geodesic SE(3) interpolation between two world-to-camera 4x4 row-major poses [p0] and [p1]
         * at fraction [alpha] in `[0, 1]`: SLERP on `R_cw`, linear interpolation of camera center
         * `C_w = -R_cw^T * t_cw`, then `t_cw = -R_cw(alpha) * C_w(alpha)`.
         */
        fun interpolatePose16Se3(p0: DoubleArray, p1: DoubleArray, alpha: Double): DoubleArray {
            val a = alpha.coerceIn(0.0, 1.0)
            val q0 = rotMatToQuat(p0)
            val q1 = rotMatToQuat(p1)
            var dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
            var q1w = q1[0]; var q1x = q1[1]; var q1y = q1[2]; var q1z = q1[3]
            if (dot < 0.0) {
                dot = -dot
                q1w = -q1w; q1x = -q1x; q1y = -q1y; q1z = -q1z
            }
            val qw: Double; val qx: Double; val qy: Double; val qz: Double
            if (dot > 0.999995) {
                val w = q0[0] + a * (q1w - q0[0])
                val x = q0[1] + a * (q1x - q0[1])
                val y = q0[2] + a * (q1y - q0[2])
                val z = q0[3] + a * (q1z - q0[3])
                val inv = 1.0 / kotlin.math.sqrt(w * w + x * x + y * y + z * z).coerceAtLeast(1e-12)
                qw = w * inv; qx = x * inv; qy = y * inv; qz = z * inv
            } else {
                val omega = kotlin.math.acos(dot.coerceIn(-1.0, 1.0))
                val sinO = kotlin.math.sin(omega)
                val s0 = kotlin.math.sin((1.0 - a) * omega) / sinO
                val s1 = kotlin.math.sin(a * omega) / sinO
                val w = s0 * q0[0] + s1 * q1w
                val x = s0 * q0[1] + s1 * q1x
                val y = s0 * q0[2] + s1 * q1y
                val z = s0 * q0[3] + s1 * q1z
                val inv = 1.0 / kotlin.math.sqrt(w * w + x * x + y * y + z * z).coerceAtLeast(1e-12)
                qw = w * inv; qx = x * inv; qy = y * inv; qz = z * inv
            }
            val r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
            val r01 = 2.0 * (qx * qy - qw * qz)
            val r02 = 2.0 * (qx * qz + qw * qy)
            val r10 = 2.0 * (qx * qy + qw * qz)
            val r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
            val r12 = 2.0 * (qy * qz - qw * qx)
            val r20 = 2.0 * (qx * qz - qw * qy)
            val r21 = 2.0 * (qy * qz + qw * qx)
            val r22 = 1.0 - 2.0 * (qx * qx + qy * qy)

            // Camera centers in world frame: C_w = -R_cw^T * t_cw.
            val c0x = -(p0[0] * p0[3] + p0[4] * p0[7] + p0[8] * p0[11])
            val c0y = -(p0[1] * p0[3] + p0[5] * p0[7] + p0[9] * p0[11])
            val c0z = -(p0[2] * p0[3] + p0[6] * p0[7] + p0[10] * p0[11])
            val c1x = -(p1[0] * p1[3] + p1[4] * p1[7] + p1[8] * p1[11])
            val c1y = -(p1[1] * p1[3] + p1[5] * p1[7] + p1[9] * p1[11])
            val c1z = -(p1[2] * p1[3] + p1[6] * p1[7] + p1[10] * p1[11])
            val cx = c0x + a * (c1x - c0x)
            val cy = c0y + a * (c1y - c0y)
            val cz = c0z + a * (c1z - c0z)

            val tx = -(r00 * cx + r01 * cy + r02 * cz)
            val ty = -(r10 * cx + r11 * cy + r12 * cz)
            val tz = -(r20 * cx + r21 * cy + r22 * cz)
            return doubleArrayOf(
                r00, r01, r02, tx,
                r10, r11, r12, ty,
                r20, r21, r22, tz,
                0.0, 0.0, 0.0, 1.0,
            )
        }

        private fun rotMatToQuat(p: DoubleArray): DoubleArray {
            val r00 = p[0]; val r01 = p[1]; val r02 = p[2]
            val r10 = p[4]; val r11 = p[5]; val r12 = p[6]
            val r20 = p[8]; val r21 = p[9]; val r22 = p[10]
            val tr = r00 + r11 + r22
            val w: Double; val x: Double; val y: Double; val z: Double
            when {
                tr > 0.0 -> {
                    val s = 2.0 * kotlin.math.sqrt((tr + 1.0).coerceAtLeast(1e-12))
                    w = 0.25 * s
                    x = (r21 - r12) / s
                    y = (r02 - r20) / s
                    z = (r10 - r01) / s
                }
                r00 > r11 && r00 > r22 -> {
                    val s = 2.0 * kotlin.math.sqrt((1.0 + r00 - r11 - r22).coerceAtLeast(1e-12))
                    w = (r21 - r12) / s
                    x = 0.25 * s
                    y = (r01 + r10) / s
                    z = (r02 + r20) / s
                }
                r11 > r22 -> {
                    val s = 2.0 * kotlin.math.sqrt((1.0 + r11 - r00 - r22).coerceAtLeast(1e-12))
                    w = (r02 - r20) / s
                    x = (r01 + r10) / s
                    y = 0.25 * s
                    z = (r12 + r21) / s
                }
                else -> {
                    val s = 2.0 * kotlin.math.sqrt((1.0 + r22 - r00 - r11).coerceAtLeast(1e-12))
                    w = (r10 - r01) / s
                    x = (r02 + r20) / s
                    y = (r12 + r21) / s
                    z = 0.25 * s
                }
            }
            val inv = 1.0 / kotlin.math.sqrt(w * w + x * x + y * y + z * z).coerceAtLeast(1e-12)
            return doubleArrayOf(w * inv, x * inv, y * inv, z * inv)
        }
    }
}
