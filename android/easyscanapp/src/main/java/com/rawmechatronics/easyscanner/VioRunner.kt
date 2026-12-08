package com.rawmechatronics.easyscanner

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.math.abs

/**
 * Optional Ultrawide camera override for running SuperVINS VIO on the 120° Ultrawide physical
 * camera while Wide runs high-res laser scanning.
 */
data class StereoVioCamera(
    val uwIntrinsics: IntrinsicsGuess,
    /** 4x4 row-major SE(3): X_uw = T_uw_from_wide * X_wide (metres, OpenCV axes). */
    val tUwFromWide: DoubleArray,
    /** 4x4 row-major SE(3): X_wide = T_wide_from_uw * X_uw (metres, OpenCV axes). */
    val tWideFromUw: DoubleArray,
)

/**
 * Feeds Camera2 YUV frames and IMU samples into the native SuperVINS VIO.
 * SuperPoint + LightGlue (TFLite + QNN HTP delegate) drive the front-end on the NPU,
 * feeding the Ceres sliding-window nonlinear optimizer on a dedicated background thread
 * so the 30 Hz camera/laser thread gets instant IMU-propagated poses without stalling.
 */
class VioRunner(
    private val ctx: Context,
    /** Non-null when SuperVINS should track the 120° Ultrawide sensor instead of Wide. */
    val stereoVioCamera: StereoVioCamera? = null,
    /** Non-null when Stereo + IMU SuperVINS (`STEREO=1, NUM_OF_CAM=2`) is enabled with a Wide+UW rig. */
    val stereoSuperVinsRig: StereoCameraRig? = null,
) : SensorEventListener {
    @Volatile private var vio = 0L
    @Volatile private var sp = 0L
    private var sensors: SensorManager? = null
    private var imuThread: android.os.HandlerThread? = null
    private var visualThread: android.os.HandlerThread? = null
    @Volatile private var visualHandler: android.os.Handler? = null
    private val visualBusy = AtomicBoolean(false)
    private val visualLock = Any()
    private val handleLock = ReentrantReadWriteLock()
    private val imuLock = Any()
    private val interpAccel = FloatArray(3)
    private val accel = FloatArray(3)
    private val gyro = FloatArray(3)
    private val accelPrev = FloatArray(3)
    private var accelTs = 0.0
    private var accelPrevTs = -1.0
    private var gyroTs = 0.0
    private var haveAccel = false
    private var haveGyro = false
    @Volatile private var lastImuTs = 0.0
    private var lastFrameTs = 0.0
    @Volatile private var lastVisualDispatchTs = -1.0
    private var lastVisualFrameTs = -1.0
    private var poseLogCount = 0
    // IMU path diagnostics: a wrong rate/pairing here corrupts every propagation step.
    private var imuAccelEvents = 0L
    private var imuGyroEvents = 0L
    private var imuFed = 0L
    private var imuRejected = 0L
    private var lastAccelNorm = 0.0
    private var accelStaleSum = 0.0
    private var gyroStaleSum = 0.0
    private var staleMax = 0.0
    private var feedDtSum = 0.0
    private var lastFedTs = 0.0
    private var statSamples = 0L
    private var gyroSum = 0.0
    private var gyroMax = 0.0
    private var camOffSum = 0.0
    private var camOffMin = Double.POSITIVE_INFINITY
    private var camOffN = 0L
    private val stPos = DoubleArray(3)
    private val stVel = DoubleArray(3)
    private val stBg = DoubleArray(3)
    private val stBa = DoubleArray(3)
    private val stQuat = DoubleArray(4)
    private var frameCount = 0

    @Volatile var initialized = false
        private set
    /** Monotonic wall-clock ms (`SystemClock.elapsedRealtime`) when [initialized] last became true. */
    @Volatile var initializedAtMs = 0L
        private set
    /** Set by release(): the native VIO/SuperPoint context is gone and must be recreated. */
    @Volatile var released = false
        private set
    // Per-stage timing of the VIO front-end (updated in submitFrame, logged by FrameProcessor).
    @Volatile var tYConvMs = 0.0
    @Volatile var tFeatMs = 0.0
    @Volatile var tMaskMs = 0.0
    @Volatile var tFeedMs = 0.0
    @Volatile var lastDetN = 0
    @Volatile var lastSpeedMps = 0.0
    // Live Universal VIO Virtual-Anchor Loop Closure diagnostics (5 cm keyframes + LighterGlue + 4-DoF pose graph).
    @Volatile var loopClosureEnabled = true
        private set
    @Volatile var loopAnchorCount = 0
        private set
    @Volatile var loopClosureCount = 0
        private set
    @Volatile var loopLastInliers = 0
        private set
    @Volatile var loopDriftMm = 0f
        private set
    @Volatile var loopDriftYawDeg = 0f
        private set
    private val loopStatusBuf = FloatArray(6)
    /** Calibrated Kalibr shutter-midpoint offset `td_UW - td_Wide` (seconds) for stereo laser sync. */
    @Volatile var stereoUwMinusWideTdSec: Double = 0.0
        private set
    @Volatile private var zuptActiveCached: Boolean = false
    @Volatile var zuptEnabledCached: Boolean = true
        private set
    @Volatile private var rebootEpochCached: Int = 0
    @Volatile private var liveTdSecCached: Double = 0.0
    @Volatile private var gravCam0Cached: DoubleArray = doubleArrayOf(0.0, 0.0, 1.0)
    @Volatile private var stereoObsCached: Int = 0
    @Volatile private var landmarkCountCached: Int = 0
    @Volatile private var fgKeepMask: BooleanArray? = null
    @Volatile private var fgKeepW: Int = 0
    @Volatile private var fgKeepH: Int = 0

    private fun refreshDiagnostics(): Boolean {
        val rl = handleLock.readLock()
        rl.lock()
        val buf = DoubleArray(8)
        val ok = try {
            val h = vio
            h != 0L && NativeLib.hasSuperVins && NativeLib.nativeVioGetDiagnostics(h, buf)
        } catch (_: Throwable) {
            false
        } finally {
            rl.unlock()
        }
        if (ok) {
            zuptActiveCached = buf[0] > 0.5
            if (buf[1].isFinite()) liveTdSecCached = buf[1]
            if (buf[2].isFinite()) rebootEpochCached = buf[2].toInt().coerceAtLeast(0)
            if (buf[3].isFinite() && buf[4].isFinite() && buf[5].isFinite()) {
                gravCam0Cached = doubleArrayOf(buf[3], buf[4], buf[5])
            }
            if (buf[6].isFinite()) stereoObsCached = buf[6].toInt().coerceAtLeast(0)
            if (buf[7].isFinite()) landmarkCountCached = buf[7].toInt().coerceAtLeast(0)
        }
        return ok
    }

    /** True while SuperVINS ZUPT (Zero-Velocity Update) is active on the newest window frame. */
    val isZuptActive: Boolean
        get() {
            if (vio != 0L) refreshDiagnostics()
            return zuptActiveCached
        }

    /** Monotonic counter incremented every time SuperVINS reboots (`NON_LINEAR -> INITIAL`). */
    val rebootEpoch: Int
        get() {
            if (vio != 0L) refreshDiagnostics()
            return rebootEpochCached
        }

    /** Live online-estimated camera-IMU time offset `td` (seconds; `t_imu = t_cam + td`). */
    val liveTdSec: Double
        get() {
            if (vio != 0L) refreshDiagnostics()
            return liveTdSecCached
        }

    /** Live stereo feature observation count from the newest SuperVINS frame (available even during init). */
    val stereoObsCount: Int
        get() {
            if (vio != 0L) refreshDiagnostics()
            return stereoObsCached
        }

    /**
     * Returns a snapshot of converged SuperVINS 3D landmarks packed as `[x0, y0, z0, ...]`
     * in drift-corrected VIO world metres (up to [maxPts] points). Empty array if not initialized.
     */
    fun getWorldLandmarks(maxPts: Int = 256): FloatArray {
        val cap = maxPts.coerceIn(0, 1024)
        if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
        val tmp = FloatArray(cap * 3)
        val rl = handleLock.readLock()
        rl.lock()
        val count = try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioGetLandmarksWorld(h, tmp, cap) else 0
        } catch (_: Throwable) {
            0
        } finally {
            rl.unlock()
        }
        if (count <= 0) return FloatArray(0)
        val floats = (count * 3).coerceAtMost(tmp.size)
        return if (floats == tmp.size) tmp else tmp.copyOf(floats)
    }

    /**
     * Returns spatially deduplicated 3D world positions `[x0, y0, z0, ...]` (metres, drift-corrected)
     * of saved LighterGlue virtual-anchor points across captured keyframes (up to [maxPts]).
     */
    fun getLoopAnchorPointsWorld(maxPts: Int = 384): FloatArray {
        val cap = maxPts.coerceIn(0, 1024)
        if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
        val tmp = FloatArray(cap * 3)
        val rl = handleLock.readLock()
        rl.lock()
        val count = try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioGetLoopAnchorPointsWorld(h, tmp, cap) else 0
        } catch (_: Throwable) {
            0
        } finally {
            rl.unlock()
        }
        if (count <= 0) return FloatArray(0)
        val floats = (count * 3).coerceAtMost(tmp.size)
        return if (floats == tmp.size) tmp else tmp.copyOf(floats)
    }

    /** Optional CREStereo foreground keep-mask for Markerless Turntable background suppression. */
    fun setForegroundKeepMask(mask: BooleanArray?, w: Int, h: Int) {
        fgKeepMask = mask
        fgKeepW = if (mask != null) w else 0
        fgKeepH = if (mask != null) h else 0
    }
    /** Start feeding VIO without the warm-up banner (calibration captures). */
    fun startTrackingSilent() { tracking = true }

    /** Enable or disable Universal Virtual-Anchor Loop Closure at runtime. */
    fun setLoopClosureEnabled(enabled: Boolean) {
        loopClosureEnabled = enabled
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioSetLoopClosure(h, enabled)
        } finally {
            rl.unlock()
        }
        if (enabled && !LoopMatcher.isReady()) {
            val appCtx = ctx.applicationContext ?: ctx
            Thread({ runCatching { LoopMatcher.init(appCtx) } }, "vio-loop-lg-init").start()
        }
    }

    /** Clear the virtual-anchor keyframe map when starting a brand-new scan session. */
    fun resetLoopMap() {
        loopAnchorCount = 0
        loopClosureCount = 0
        loopLastInliers = 0
        loopDriftMm = 0f
        loopDriftYawDeg = 0f
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioResetLoopMap(h)
        } finally {
            rl.unlock()
        }
    }

    /**
     * Export per-keyframe 4-DoF residual trajectory deltas `[ts, dyaw, dtx, dty, dtz, ...]` from
     * the solved universal pose graph so any scan mode (Laser-Only, Fusion, Splat) can upgrade
     * already-recorded `vio_pose16` rows retroactively.
     */
    fun exportPoseGraphDeltas(): DoubleArray? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            if (NativeLib.nativeVioGetLoopStatus(h, loopStatusBuf)) {
                loopAnchorCount = loopStatusBuf[1].toInt()
                loopClosureCount = loopStatusBuf[2].toInt()
                loopLastInliers = loopStatusBuf[3].toInt()
                loopDriftMm = loopStatusBuf[4]
                loopDriftYawDeg = loopStatusBuf[5]
            }
            return NativeLib.nativeVioGetPoseGraphDeltas(h)
        } finally {
            rl.unlock()
        }
    }

    /** Export JSON array of verified loop-closure events for permanent session diagnostics. */
    fun exportLoopEventsJson(): String? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            return runCatching { NativeLib.nativeVioGetLoopEventsJson(h) }.getOrNull()
        } finally {
            rl.unlock()
        }
    }

    /** Export JSON object of candidate-rejection telemetry & per-KF near-3D anchor stats. */
    fun exportLoopDiagJson(): String? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            return runCatching { NativeLib.nativeVioGetLoopDiagJson(h) }.getOrNull()
        } finally {
            rl.unlock()
        }
    }

    /** Export compact binary trace (`vio_loop_trace.bin`, ~500 KB) of keyframes + LightGlue pairs for offline replay. */
    fun exportLoopTraceBytes(): ByteArray? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            return runCatching { NativeLib.nativeVioGetLoopTraceBytes(h) }.getOrNull()
        } finally {
            rl.unlock()
        }
    }

    private val imuNoiseFloor: ZuptCalibration.ImuNoiseFloor? by lazy {
        ZuptCalibration.readImuNoiseFloor(ctx.filesDir)
    }

    /** Push calibrated (or temporarily disabled) ZUPT thresholds live into SuperVINS & 60 Hz propagation. */
    fun applyZuptConfig(cfg: ZuptCalibration.Config) {
        val eff = cfg.resolved(imuNoiseFloor)
        zuptEnabledCached = eff.enabled
        if (!eff.enabled) zuptActiveCached = false
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return
            NativeLib.nativeVioSetZuptConfig(
                h,
                eff.enabled,
                eff.autoAdjust,
                eff.maxMeanGyroRadps,
                eff.maxPeakGyroRadps,
                eff.maxAccStdMps2,
                eff.maxGravErrMps2,
                eff.maxFlowCohRatePxps,
                eff.maxFlowMedRatePxps,
                eff.maxFlowP75RatePxps,
                eff.sigmaVelMps,
                eff.sigmaPosM,
            )
        } finally {
            rl.unlock()
        }
    }

    private val motionMetricsBuf = DoubleArray(17)

    /** Read live newest-interval IMU + depth-normalized coherent flow + soft-ZUPT & auto-adapter limits. */
    fun getMotionMetrics(): ZuptCalibration.MotionSample? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            if (!NativeLib.nativeVioGetMotionMetrics(h, motionMetricsBuf)) return null
            val zuptW = motionMetricsBuf[7].coerceIn(0.0, 1.0)
            val ancDisp = motionMetricsBuf[10]
            return ZuptCalibration.MotionSample(
                meanGyroRadps = motionMetricsBuf[0],
                peakGyroRadps = motionMetricsBuf[1],
                accStdMps2 = motionMetricsBuf[2],
                flowCohRatePxps = motionMetricsBuf[3],
                flowMedRatePxps = motionMetricsBuf[4],
                flowP75RatePxps = motionMetricsBuf[5],
                flowCount = motionMetricsBuf[6].toInt(),
                zuptActive = zuptW >= 0.04,
                zuptWeight = zuptW,
                sceneDepthM = motionMetricsBuf[8],
                visSpeedMps = motionMetricsBuf[9],
                anchorDispPx = if (ancDisp >= 0.0) ancDisp else 0.0,
                anchorActive = ancDisp >= 0.0,
                anchorBroken = motionMetricsBuf[11] > 0.5,
                liveMaxMeanGyroRadps = motionMetricsBuf[12],
                liveMaxAccStdMps2 = motionMetricsBuf[13],
                liveMaxFlowCohRatePxps = motionMetricsBuf[14],
                liveMaxFlowMedRatePxps = motionMetricsBuf[15],
                liveMaxFlowP75RatePxps = motionMetricsBuf[16],
            )
        } finally {
            rl.unlock()
        }
    }

    /** Begin buffering live `(IMU + tracked featureFrame)` packets in C++ for ChArUco ZUPT auto-tuning. */
    fun startZuptAutoTuneRecord() {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioZuptTuneStartRecord(h)
        } finally {
            rl.unlock()
        }
    }

    /** Stop buffering ZUPT auto-tune packets; returns `(imuCount, frameCount)`. */
    fun stopZuptAutoTuneRecord(): Pair<Int, Int> {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return 0 to 0
            val c = NativeLib.nativeVioZuptTuneStopRecord(h)
            return if (c.size >= 2) c[0] to c[1] else 0 to 0
        } finally {
            rl.unlock()
        }
    }

    /** Cancel any active ZUPT auto-tune recording or headless Ceres replay solve. */
    fun cancelZuptAutoTune() {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioZuptTuneCancel(h)
        } finally {
            rl.unlock()
        }
    }

    /** Poll `(trialsDone, trialsTotal)` while headless ZUPT auto-tune replay is running. */
    fun zuptAutoTuneProgress(): Pair<Int, Int> {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return 0 to 0
            val p = NativeLib.nativeVioZuptTuneGetProgress(h)
            return if (p.size >= 2) p[0] to p[1] else 0 to 0
        } finally {
            rl.unlock()
        }
    }

    /**
     * Run headless SuperVINS replay sweep on the calling background thread against recorded
     * ChArUco Wide-camera ground-truth centers `[gtTs]` (sec) and `[gtXyz]` (metres, 3*N).
     */
    fun runZuptAutoTune(
        gtTs: DoubleArray,
        gtXyz: DoubleArray,
        currentCfg: ZuptCalibration.Config,
    ): ZuptCalibration.AutoTuneResult? {
        val eff = currentCfg.resolved(imuNoiseFloor)
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            val out = DoubleArray(24)
            val ok = NativeLib.nativeVioZuptTuneRun(
                h,
                gtTs,
                gtXyz,
                eff.enabled,
                eff.autoAdjust,
                eff.maxFlowCohRatePxps,
                eff.maxFlowMedRatePxps,
                eff.maxFlowP75RatePxps,
                eff.maxMeanGyroRadps,
                eff.maxPeakGyroRadps,
                eff.maxAccStdMps2,
                eff.sigmaVelMps,
                eff.sigmaPosM,
                out,
            )
            return if (ok) ZuptCalibration.AutoTuneResult.fromNative(out) else null
        } finally {
            rl.unlock()
        }
    }

    /** OpenVINS static-init stage: after stillness it asks the user to move. */
    fun initReadyToMove(): Boolean {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            return h != 0L && NativeLib.nativeVioInitReadyToMove(h)
        } finally {
            rl.unlock()
        }
    }

    /** Feed frames only while tracking is on (the UI has a Track button). */
    @Volatile var tracking = false
    /** Draw the SuperPoint features on the preview. */
    @Volatile var spOverlay = false
    /** Latest SuperPoint keypoints in the native 640x480 frame (x,y pairs). */
    @Volatile var lastKp: FloatArray? = null
    /** SuperPoint features submitted this frame (always updated, overlay or not). */
    @Volatile var lastFeatureCount = 0
    /** Packed [count, kp.xy..., desc...] for the last SuperPoint frame. */
    @Volatile var lastFeaturePacked: FloatArray? = null
    /** Sensor timestamp (ns) of [lastFeaturePacked]. */
    @Volatile var lastFeatureTimestampNs: Long = 0L
    /** true when the engine actually received a VIO pose this frame (real capture, not just init). */
    @Volatile var poseApplied = false
    /** the 10 s warm-up completed; nothing (scan or calibration) starts before this */
    @Volatile var warmupDone = false
    @Volatile var lastPoseAppliedNs = 0L

    fun poseIsLive(): Boolean = poseApplied && System.nanoTime() - lastPoseAppliedNs < 1_500_000_000L

    /** Current filter speed (m/s); large values mean the filter has lost track/diverged. */
    fun velocityNorm(): Double {
        if (!initialized) return 0.0
        val x = stVel[0]; val y = stVel[1]; val z = stVel[2]
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return Double.POSITIVE_INFINITY
        return kotlin.math.sqrt(x * x + y * y + z * z)
    }
    // drawn by the UI thread while the VIO thread appends: must be thread-safe
    private val trajectory = java.util.concurrent.CopyOnWriteArrayList<FloatArray>()
    private val odometer = VioOdometer()
    @Volatile private var laserPx = FloatArray(0)
    private var laserW = 0
    private var laserH = 0
    // Laser stripe exclusion band: line through (cx,cy) with unit normal (nx,ny), half width hw,
    // all in 640x480 feature coordinates. The stripe is fixed to the camera, so its points do not
    // move with the scene and would corrupt the filter if tracked.
    @Volatile private var bandOn = false
    private var bandCx = 0f
    private var bandCy = 0f
    private var bandNx = 0f
    private var bandNy = 1f
    private var bandHw = 0f

    fun start(handler: android.os.Handler) {
        synchronized(PROCESS_LOCK) {
            ACTIVE?.let { if (it !== this) it.releaseLocked() }
            ACTIVE = this
            released = false
            startLocked(handler)
        }
    }

    private fun startLocked(handler: android.os.Handler) {
        val dir = File(ctx.filesDir, "openvins-config")
        dir.mkdirs()
        for (name in CONFIGS) {
            val out = File(dir, name)
            // estimator_config is app-owned: always take the bundled version so new defaults reach
            // existing installs. The Kalibr camera-IMU/IMU files are on-phone calibration results
            // and are only replaced when missing or malformed.
            if (name != "estimator_config.yaml" && out.exists() && out.length() > 0) {
                val bad = try {
                    val text = out.readText()
                    Regex("\\d,\\d").containsMatchIn(text) || (!text.contains("T_cam_imu") && name.contains("imucam"))
                } catch (e: Exception) {
                    true
                }
                if (!bad) continue
                Log.w(TAG, "reset invalid calibration yaml: " + name)
                out.delete()
            }
            try {
                ctx.assets.open("openvins/" + name).use { input ->
                    out.outputStream().use { input.copyTo(it) }
                }
            } catch (e: Exception) {
                Log.w(TAG, "config copy failed: " + name, e)
            }
        }
        // Always refresh the app-owned SuperVINS estimator config alongside the Kalibr calibration files.
        try {
            val svOut = File(dir, "supervins_config.yaml")
            ctx.assets.open("supervins/supervins_config.yaml").use { input ->
                svOut.outputStream().use { input.copyTo(it) }
            }
        } catch (e: Exception) {
            Log.w(TAG, "supervins_config.yaml copy failed", e)
        }
        syncVioIntrinsics(dir)
        syncStereoSuperVinsConfig(dir)
        vio = NativeLib.nativeVioCreate(dir.absolutePath)
        if (vio == 0L) {
            Log.e(TAG, "SuperVINS create failed (config/parse error) - marker-free pose disabled")
            return
        }
        val zuptCfg = ZuptCalibration.load(ctx.filesDir)
        applyZuptConfig(zuptCfg)
        Log.i(TAG, "ZUPT loaded: ${zuptCfg.summary()}")
        configureOdometerNoiseFloor(dir)
        // Load XFeat (64-D descriptors, 640x480 grayscale) on QNN HTP NPU.
        var spHandle = 0L
        try {
            val model = AssetCopy.ensure(ctx, "xfeat.tflite", File(ctx.filesDir, "xfeat.tflite"))
            val h = SpTflite.create(ctx.applicationInfo.nativeLibraryDir, model.absolutePath, 0.0, 0.0, 0.0, 0.0)
            if (h != 0L && !(h >= -4L && h <= -1L)) {
                spHandle = h
                Log.i(TAG, "XFeat model: xfeat.tflite (" + model.length() + " bytes)")
            } else {
                Log.w(TAG, "XFeat model create failed (" + h + ")")
            }
        } catch (e: Exception) {
            Log.w(TAG, "XFeat model copy/init failed", e)
        }
        sp = spHandle
        // Extract top 400 XFeat keypoints to feed 400-kp LighterGlue (decoupled from 180 Ceres VIO tracks).
        SpTflite.setFeatureCap(400)
        // Handles are native pointers (Android tags the top byte, so they can look negative);
        // only 0 and the create error codes -1..-4 mean failure.
        if (sp == 0L || (sp >= -4L && sp <= -1L)) {
            Log.e(TAG, "XFeat engine create failed (" + sp + ") - marker-free pose disabled")
            sp = 0L
        }
        // XFeat LighterGlue NPU matcher: enabled by default unless explicitly disabled ("0") in Settings.
        try {
            val flag = File(ctx.filesDir, "lightglue.txt")
            val on = !flag.exists() || flag.readText().trim() != "0"
            if (on) {
                val lg = AssetCopy.ensure(ctx, "lighterglue.tflite", File(ctx.filesDir, "lighterglue.tflite"))
                val rc = NativeLib.nativeVioLightGlueInit(ctx.applicationInfo.nativeLibraryDir, lg.absolutePath)
                val qnn = rc == 0 && NativeLib.nativeVioLightGlueReady()
                NativeLib.nativeVioSetLightGlue(if (qnn) 1 else 0)
                Log.i(TAG, "LighterGlue init=" + rc + " enabled=" + qnn)
            } else {
                NativeLib.nativeVioSetLightGlue(0)
                Log.i(TAG, "LighterGlue disabled by settings")
            }
        } catch (e: Exception) {
            NativeLib.nativeVioSetLightGlue(0)
            Log.w(TAG, "LighterGlue init failed", e)
        }
        // Universal VIO Virtual-Anchor Loop Closure: enable 5 cm keyframe map + init separate
        // LighterGlue loop matcher asynchronously so VIO startup never blocks.
        val loopOn = runCatching { AppSettings.load(ctx).vioLoopClosure }.getOrDefault(true)
        loopClosureEnabled = loopOn
        val vHandleInit = vio
        if (vHandleInit != 0L) {
            runCatching { NativeLib.nativeVioSetLoopClosure(vHandleInit, loopOn) }
        }
        if (loopOn && !LoopMatcher.isReady()) {
            val appCtx = ctx.applicationContext ?: ctx
            Thread({
                val ok = runCatching { LoopMatcher.init(appCtx) }.getOrDefault(false)
                Log.i(TAG, "Universal VIO LoopMatcher async init ready=$ok")
            }, "vio-loop-lg-init").start()
        }
        // Optional track-continuity PyrLK bridge for LighterGlue (OFF by default to match upstream
        // SuperVINS pure-LightGlue tracking; enable via "1" in Settings -> Development for A/B).
        try {
            val kf = File(ctx.filesDir, "klt_fallback.txt")
            val on = kf.exists() && kf.readText().trim() == "1"
            NativeLib.nativeVioSetKltFallback(if (on) 1 else 0)
            Log.i(TAG, "KLT track bridge=" + on)
        } catch (e: Exception) {
            Log.w(TAG, "KLT fallback read failed", e)
        }
        // Optional SuperVINS front-end tuning overrides from files/flood.txt.
        try {
            val f = java.io.File(ctx.filesDir, "flood.txt")
            if (f.exists()) {
                var mt = 400
                var md = 5.0f
                var mf = 400
                var rq = 0
                var lt = 0.08f
                for (line in f.readLines()) {
                    val p = line.split('=')
                    if (p.size == 2) {
                        when (p[0].trim()) {
                            "max_tracks" -> mt = p[1].trim().toIntOrNull() ?: mt
                            "min_dist" -> md = p[1].trim().toFloatOrNull() ?: md
                            "max_features" -> mf = p[1].trim().toIntOrNull() ?: mf
                            "reacq" -> rq = p[1].trim().toIntOrNull() ?: rq
                            "lg_threshold" -> lt = p[1].trim().toFloatOrNull()?.coerceIn(0.01f, 0.9f) ?: lt
                        }
                    }
                }
                NativeLib.nativeVioSetCaps(mt, md)
                SpTflite.setFeatureCap(mf)
                NativeLib.nativeVioSetReacq(rq)
                NativeLib.nativeVioSetLightGlueThreshold(lt, 0.20f)
                Log.i(TAG, "SuperVINS tuning: tracks=" + mt + " min_dist=" + md + " features=" + mf + " reacq=" + rq + " lg=" + lt)
            }
        } catch (e: Exception) {
            Log.w(TAG, "flood.txt read failed", e)
        }
        // Dedicated visual VIO thread (XFeat + LighterGlue + Ceres) so 30 Hz camera/laser capture never stalls.
        val tVis = android.os.HandlerThread("vio-vis", android.os.Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        visualThread = tVis
        visualHandler = android.os.Handler(tVis.looper)
        visualBusy.set(false)
        lastVisualDispatchTs = -1.0
        // Dedicated high-priority IMU thread so 480 Hz IMU events never stall behind SuperPoint/board processing.
        val tImu = android.os.HandlerThread("vio-imu", android.os.Process.THREAD_PRIORITY_URGENT_AUDIO).apply { start() }
        imuThread = tImu
        val imuHandler = android.os.Handler(tImu.looper)
        sensors = ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
        sensors?.let { sm ->
            // Prefer uncalibrated sensors (raw values[0..2]) so Android's HAL bias filter never step-jumps OpenVINS.
            val aSensor = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
                ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
            val gSensor = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
                ?: sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
            aSensor?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST, imuHandler) }
            gSensor?.let { sm.registerListener(this, it, SensorManager.SENSOR_DELAY_FASTEST, imuHandler) }
            Log.i(TAG, "IMU sensors: accel=" + (aSensor?.stringType ?: "none") + " gyro=" + (gSensor?.stringType ?: "none"))
        }
        Log.i(TAG, "VIO started vio=" + vio + " sp=" + sp)
    }

    override fun onSensorChanged(event: SensorEvent) {
        synchronized(imuLock) {
        val type = event.sensor.type
        val evTs = event.timestamp * 1e-9
        if (type == Sensor.TYPE_ACCELEROMETER_UNCALIBRATED || type == Sensor.TYPE_ACCELEROMETER) {
            imuAccelEvents++
            if (haveAccel && evTs > accelTs) {
                accelPrev[0] = accel[0]; accelPrev[1] = accel[1]; accelPrev[2] = accel[2]
                accelPrevTs = accelTs
            }
            accelTs = evTs
            accel[0] = event.values[0]
            accel[1] = event.values[1]
            accel[2] = event.values[2]
            haveAccel = true
            return
        }
        if (type != Sensor.TYPE_GYROSCOPE_UNCALIBRATED && type != Sensor.TYPE_GYROSCOPE) return
        imuGyroEvents++
        gyroTs = evTs
        gyro[0] = event.values[0]
        gyro[1] = event.values[1]
        gyro[2] = event.values[2]
        haveGyro = true
        val vHandle = vio
        if (vHandle == 0L || !haveAccel) return
        val ts = evTs
        if (!(ts > lastImuTs)) { imuRejected++; return }
        // Linearly interpolate accelerometer onto the exact gyro timestamp (eliminates pairing skew).
        interpolateAccelToGyro(accelPrev, accelPrevTs, accel, accelTs, ts, interpAccel)
        lastAccelNorm = Math.sqrt(
            (interpAccel[0] * interpAccel[0] + interpAccel[1] * interpAccel[1] + interpAccel[2] * interpAccel[2]).toDouble()
        )
        imuFed++
        val aStale = Math.abs(ts - accelTs)
        val gStale = 0.0
        accelStaleSum += aStale
        gyroStaleSum += gStale
        if (aStale > staleMax) staleMax = aStale
        if (lastFedTs > 0.0) feedDtSum += (ts - lastFedTs)
        lastFedTs = ts
        statSamples++
        val gw = Math.sqrt((gyro[0] * gyro[0] + gyro[1] * gyro[1] + gyro[2] * gyro[2]).toDouble())
        gyroSum += gw
        if (gw > gyroMax) gyroMax = gw
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) {
                NativeLib.nativeVioFeedImu(h, interpAccel[0], interpAccel[1], interpAccel[2], gyro[0], gyro[1], gyro[2], ts)
            }
        } finally {
            rl.unlock()
        }
        lastImuTs = ts
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}

    /**
     * Immediately returns the world-to-camera pose and instantaneous camera-frame twist
     * `(omegaCamOut [rad/s], velCamOut [m/s])` at [timestampNs] via 480 Hz IMU propagation
     * without blocking the 30 Hz camera/laser thread.
     */
    fun getPoseAndTwistAtFrame(
        timestampNs: Long,
        omegaCamOut: DoubleArray,
        velCamOut: DoubleArray,
    ): DoubleArray? {
        if (!tracking) { lastKp = null; return null }
        if (vio == 0L || sp == 0L) return null
        val timestampSec = timestampNs * 1e-9
        if (!(timestampSec > lastFrameTs)) return null
        lastFrameTs = timestampSec
        if (!initialized) {
            val rl = handleLock.readLock()
            rl.lock()
            val nowInit = try {
                val h = vio
                h != 0L && NativeLib.nativeVioInitialized(h)
            } finally {
                rl.unlock()
            }
            if (nowInit) {
                initialized = true
                if (initializedAtMs == 0L) initializedAtMs = android.os.SystemClock.elapsedRealtime()
                Log.i(TAG, "VIO initialized=true")
            }
        }
        return if (initialized) cameraPoseAndTwistAtFrame(timestampSec, omegaCamOut, velCamOut) else null
    }

    /** Re-queries the world-to-camera pose at [timestampNs] without the monotonic timestamp gate (used right after a loop-map reset). */
    fun queryPoseAtTimestamp(timestampNs: Long): DoubleArray? {
        if (!tracking || !initialized || vio == 0L || sp == 0L) return null
        return cameraPoseAndTwistAtFrame(timestampNs * 1e-9, DoubleArray(3), DoubleArray(3))
    }

    /**
     * Queries the world-to-camera 4x4 pose at [tsNs] WITHOUT mutating [trajectory],
     * [lastFrameTs], or the native loop-closer smooth drift EMA. Safe for out-of-order
     * auxiliary lookups (e.g. Ultrawide tag fallback or delayed still frames).
     */
    fun queryPoseAtTimestampReadOnly(tsNs: Long): DoubleArray? {
        if (!tracking || !initialized || vio == 0L || sp == 0L || !NativeLib.hasSuperVins) return null
        val p = DoubleArray(3)
        val q = DoubleArray(4)
        val rl = handleLock.readLock()
        rl.lock()
        val ok = try {
            val h = vio
            h != 0L && NativeLib.nativeVioGetPoseAtFrameReadOnly(h, tsNs * 1e-9, p, q)
        } finally {
            rl.unlock()
        }
        if (!ok) return null
        return worldToCameraPose16(p, q)
    }

    /** Fast lock-free pre-check so 60 Hz camera callers skip 2.76 MB Y-plane copies on skipped frames. */
    fun canDispatchVisualFrame(timestampNs: Long): Boolean {
        if (!tracking || vio == 0L || sp == 0L || visualHandler == null || visualBusy.get()) return false
        val timestampSec = timestampNs * 1e-9
        val last = lastVisualDispatchTs
        return last < 0.0 || (timestampSec - last) >= VISUAL_FRAME_MIN_DT_SEC
    }

    // Reusable buffers owned exclusively by the single in-flight visual frame while `visualBusy == true`.
    private var vioY0Pool = ByteArray(0)
    private var vioY1Pool = ByteArray(0)
    private val vioGray0Pool = ByteArray(GW * GH)
    private val vioGray1Pool = ByteArray(GW * GH)

    /**
     * Dispatches the current Camera2 Y-plane onto `vio-vis` (~12–15 Hz) AFTER laser detection
     * has updated `setLaserPixels` / `setLaserLineFromPixels` for this exact frame (eliminating
     * the 1-frame laser-mask lag during handheld motion).
     */
    fun dispatchVisualFrame(
        yBuf: ByteBuffer, yStride: Int,
        width: Int, height: Int, timestampNs: Long,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val vh = visualHandler ?: return
        if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= VISUAL_FRAME_MIN_DT_SEC) &&
            visualBusy.compareAndSet(false, true)
        ) {
            val yDup = yBuf.duplicate().also { it.rewind() }
            val n = yDup.remaining()
            if (vioY0Pool.size != n) vioY0Pool = ByteArray(n)
            yDup.get(vioY0Pool)
            val yBytes = vioY0Pool
            lastVisualDispatchTs = timestampSec
            val posted = vh.post {
                try {
                    runVisualFrame(yBytes, yStride, width, height, null, 0, 0, 0, timestampNs, timestampSec)
                } catch (t: Throwable) {
                    Log.w(TAG, "async VIO visual frame failed", t)
                } finally {
                    visualBusy.set(false)
                }
            }
            if (!posted) visualBusy.set(false)
        }
    }

    /** Same as [dispatchVisualFrame], accepting an already-copied Y byte array (used for paired Ultrawide frames). */
    fun dispatchVisualFrameBytes(
        yBytes: ByteArray, yStride: Int,
        width: Int, height: Int, timestampNs: Long,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val vh = visualHandler ?: return
        if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= VISUAL_FRAME_MIN_DT_SEC) &&
            visualBusy.compareAndSet(false, true)
        ) {
            if (vioY0Pool.size != yBytes.size) vioY0Pool = ByteArray(yBytes.size)
            System.arraycopy(yBytes, 0, vioY0Pool, 0, yBytes.size)
            val copy = vioY0Pool
            lastVisualDispatchTs = timestampSec
            val posted = vh.post {
                try {
                    runVisualFrame(copy, yStride, width, height, null, 0, 0, 0, timestampNs, timestampSec)
                } catch (t: Throwable) {
                    Log.w(TAG, "async VIO visual frame failed", t)
                } finally {
                    visualBusy.set(false)
                }
            }
            if (!posted) visualBusy.set(false)
        }
    }

    /** Multi-focus Wide intrinsics curve `K(D)` for per-frame cam1 focus-breathing & VCM center compensation. */
    @Volatile var focusIntrinsicsModel: FocusIntrinsicsModel? = null

    /**
     * Dispatches a synchronized stereo `(cam0, cam1)` grayscale pair onto `vio-vis` (~12–20 Hz)
     * for true paired-image Stereo + IMU SuperVINS (`STEREO=1, NUM_OF_CAM=2`).
     */
    fun dispatchVisualFramePair(
        y0Bytes: ByteArray, y0Stride: Int, w0: Int, h0: Int,
        y1Bytes: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
        timestampNs: Long,
        cam1TimestampNs: Long = timestampNs,
        cam1FocusDiopters: Float = Float.NaN,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val cam1DtSec = ((cam1TimestampNs - timestampNs) * 1e-9).coerceIn(-0.05, 0.05)
        val vh = visualHandler ?: return
        if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= VISUAL_FRAME_MIN_DT_SEC) &&
            visualBusy.compareAndSet(false, true)
        ) {
            if (vioY0Pool.size != y0Bytes.size) vioY0Pool = ByteArray(y0Bytes.size)
            System.arraycopy(y0Bytes, 0, vioY0Pool, 0, y0Bytes.size)
            val c0 = vioY0Pool
            val c1 = if (y1Bytes != null) {
                if (vioY1Pool.size != y1Bytes.size) vioY1Pool = ByteArray(y1Bytes.size)
                System.arraycopy(y1Bytes, 0, vioY1Pool, 0, y1Bytes.size)
                vioY1Pool
            } else null
            lastVisualDispatchTs = timestampSec
            val posted = vh.post {
                try {
                    runVisualFrame(
                        c0, y0Stride, w0, h0, c1, y1Stride, w1, h1,
                        timestampNs, timestampSec, cam1DtSec, cam1FocusDiopters,
                    )
                } catch (t: Throwable) {
                    Log.w(TAG, "async VIO stereo visual frame failed", t)
                } finally {
                    visualBusy.set(false)
                }
            }
            if (!posted) visualBusy.set(false)
        }
    }

    /** Convenience wrapper for callers that submit and query pose in one step. */
    fun submitFrame(
        yBuf: ByteBuffer, yStride: Int,
        width: Int, height: Int, timestampNs: Long,
    ): DoubleArray? {
        val omega = DoubleArray(3)
        val vel = DoubleArray(3)
        val pose = getPoseAndTwistAtFrame(timestampNs, omega, vel)
        dispatchVisualFrame(yBuf, yStride, width, height, timestampNs)
        return pose
    }

    /** Runs XFeat + LighterGlue + (optional paired stereo PyrLK) + Ceres optimization off the 30 Hz camera thread. */
    private fun runVisualFrame(
        y: ByteArray, yStride: Int, width: Int, height: Int,
        y1: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
        timestampNs: Long, timestampSec: Double,
        cam1DtSec: Double = 0.0,
        cam1FocusDiopters: Float = Float.NaN,
    ) = synchronized(visualLock) {
        if (!tracking) return@synchronized
        val vHandle = vio
        val sHandle = sp
        if (vHandle == 0L || sHandle == 0L) return@synchronized
        val tStage0 = System.nanoTime()

        val gray = if (NativeLib.hasSuperVins && NativeLib.nativeDownsampleGray(y, yStride, width, height, vioGray0Pool, GW, GH)) {
            vioGray0Pool
        } else {
            bilinearDownsampleY(y, yStride, width, height, GW, GH)
        }
        val gray1 = if (y1 != null && w1 > 0 && h1 > 0 && y1Stride >= w1) {
            if (NativeLib.hasSuperVins && NativeLib.nativeDownsampleGray(y1, y1Stride, w1, h1, vioGray1Pool, GW, GH)) {
                vioGray1Pool
            } else {
                bilinearDownsampleY(y1, y1Stride, w1, h1, GW, GH)
            }
        } else null
        tYConvMs = (System.nanoTime() - tStage0) / 1e6
        val tFeat0 = System.nanoTime()
        // XFeat takes 1-channel grayscale natively — no YUV-to-RGB conversion needed.
        val feat = SpTflite.features(sHandle, gray)
        tFeatMs = (System.nanoTime() - tFeat0) / 1e6
        if (feat == null) {
            if (frameCount % 30 == 0) Log.w(TAG, "features() null sp=" + sHandle)
            return@synchronized
        }
        if (feat.isEmpty()) return@synchronized
        lastFeaturePacked = feat
        lastFeatureTimestampNs = timestampNs
        val n = feat[0].toInt()
        lastDetN = n
        if (n <= 0) return@synchronized
        val tMask0 = System.nanoTime()
        // drop features on the laser stripe (they move with the line and corrupt tracks),
        // and in Markerless Turntable mode also suppress static background features outside
        // the CREStereo foreground mask so VIO tracks the rotating object instead of the room.
        val lw = laserW
        val lh = laserH
        val lpx = laserPx
        val fgMask = fgKeepMask
        val fgW = fgKeepW
        val fgH = fgKeepH
        val keep = BooleanArray(n)
        val keepNoFg = BooleanArray(n)
        var nKeep = 0
        var nKeepNoFg = 0
        for (i in 0 until n) {
            val x = feat[1 + i * 2]
            val yy = feat[2 + i * 2]
            var ok = true
            // Prefer exact per-pixel curved laser mask when available; fall back to line band only if empty.
            if (lpx.isNotEmpty() && lw > 0 && lh > 0) {
                val sx = 640f / lw
                val sy = 480f / lh
                val r2 = 14f * 14f
                var p = 0
                while (p + 1 < lpx.size) {
                    val dx = x - lpx[p] * sx
                    val dy = yy - lpx[p + 1] * sy
                    if (dx * dx + dy * dy < r2) { ok = false; break }
                    p += 2
                }
            } else if (bandOn) {
                val d = bandNx * (x - bandCx) + bandNy * (yy - bandCy)
                if (kotlin.math.abs(d) < bandHw) ok = false
            }
            keepNoFg[i] = ok
            if (ok) nKeepNoFg++
            if (ok && fgMask != null && fgW > 0 && fgH > 0 && fgMask.size >= fgW * fgH) {
                val mx = (x * fgW / 640f).toInt().coerceIn(0, fgW - 1)
                val my = (yy * fgH / 480f).toInt().coerceIn(0, fgH - 1)
                if (!fgMask[my * fgW + mx]) ok = false
            }
            keep[i] = ok
            if (ok) nKeep++
        }
        val useKeep = if (fgMask != null && nKeep < 25 && nKeepNoFg >= 25) {
            nKeep = nKeepNoFg
            keepNoFg
        } else {
            keep
        }
        if (nKeep < 20) {
            if (frameCount % 30 == 0) Log.w(TAG, "too few features after stripe mask: " + nKeep)
            return@synchronized
        }
        val kp = FloatArray(nKeep * 2)
        val desc = FloatArray(nKeep * 64)
        var w = 0
        for (i in 0 until n) {
            if (!useKeep[i]) continue
            kp[w * 2] = feat[1 + i * 2]
            kp[w * 2 + 1] = feat[2 + i * 2]
            System.arraycopy(feat, 1 + n * 2 + i * 64, desc, w * 64, 64)
            w++
        }
        tMaskMs = (System.nanoTime() - tMask0) / 1e6
        lastFeatureCount = nKeep
        lastKp = if (spOverlay) kp else null
        val curImuTs = lastImuTs
        if (curImuTs > 0.0) {
            val lead = curImuTs - timestampSec
            camOffSum += lead
            camOffMin = minOf(camOffMin, lead)
            camOffN++
        }
        val tFeed0 = System.nanoTime()
        val fed = if (gray1 != null) {
            // When cam0 is fixed-focus UW and cam1 is VCM autofocus Wide, pass exact per-frame K1(D)
            // focus breathing + VCM principal-point shift into C++ stereo epipolar/Ceres normalization.
            val cam1Corr = if (stereoVioCamera != null && cam1FocusDiopters.isFinite()) {
                focusIntrinsicsModel?.correctionAt(cam1FocusDiopters.toDouble(), GW, GH)
                    ?: FocusIntrinsicsModel.FrameCorrection.IDENTITY
            } else {
                FocusIntrinsicsModel.FrameCorrection.IDENTITY
            }
            NativeLib.nativeVioFeedStereoFrame(
                vHandle, gray, gray1, timestampSec, cam1DtSec,
                cam1Corr.fxScale, cam1Corr.fyScale, cam1Corr.dCxPx, cam1Corr.dCyPx,
                kp, desc,
            )
        } else {
            NativeLib.nativeVioFeedFrame(vHandle, gray, timestampSec, kp, desc)
        }
        if (!fed) {
            tFeedMs = (System.nanoTime() - tFeed0) / 1e6
            return@synchronized
        }
        lastVisualFrameTs = timestampSec
        val now = NativeLib.nativeVioInitialized(vHandle)
        if (now != initialized) {
            initialized = now
            initializedAtMs = if (now) android.os.SystemClock.elapsedRealtime() else 0L
            if (!now) resetOdometer()
            Log.i(TAG, "VIO initialized=" + now)
        }
        if (now && NativeLib.nativeVioGetState(vHandle, stPos, stVel, stBg, stBa, stQuat)) {
            lastSpeedMps = Math.sqrt(stVel[0] * stVel[0] + stVel[1] * stVel[1] + stVel[2] * stVel[2])
        }
        refreshDiagnostics()
        if (now && frameCount % 10 == 0 && NativeLib.nativeVioGetLoopStatus(vHandle, loopStatusBuf)) {
            loopClosureEnabled = loopStatusBuf[0] > 0.5f
            loopAnchorCount = loopStatusBuf[1].toInt()
            loopClosureCount = loopStatusBuf[2].toInt()
            loopLastInliers = loopStatusBuf[3].toInt()
            loopDriftMm = loopStatusBuf[4]
            loopDriftYawDeg = loopStatusBuf[5]
        }
        tFeedMs = (System.nanoTime() - tFeed0) / 1e6
        frameCount++
        if (frameCount % 60 == 0) {
            val ok = NativeLib.nativeVioGetState(vHandle, stPos, stVel, stBg, stBa, stQuat)
            val ns = statSamples.coerceAtLeast(1).toDouble()
            Log.i(TAG, "VIOSTAGE ok=" + ok +
                " p=%.3f,%.3f,%.3f v=%.3f,%.3f,%.3f |v|=%.3f bg=%.4f,%.4f,%.4f ba=%.4f,%.4f,%.4f".format(
                    stPos[0], stPos[1], stPos[2], stVel[0], stVel[1], stVel[2],
                    Math.sqrt(stVel[0]*stVel[0]+stVel[1]*stVel[1]+stVel[2]*stVel[2]),
                    stBg[0], stBg[1], stBg[2], stBa[0], stBa[1], stBa[2]) +
                " evA=" + imuAccelEvents + " evG=" + imuGyroEvents + " fed=" + imuFed +
                " rej=" + imuRejected + " dt=%.2fms aStale=%.2fms gStale=%.2fms staleMax=%.2fms gyro=%.1f/%.1fdeg imuAheadAtSubmit(mean/min)=%.1f/%.1fms".format(
                    feedDtSum / ns * 1000.0, accelStaleSum / ns * 1000.0, gyroStaleSum / ns * 1000.0, staleMax * 1000.0,
                    Math.toDegrees(gyroSum / ns), Math.toDegrees(gyroMax),
                    if (camOffN > 0) camOffSum / camOffN * 1000.0 else 0.0,
                    (if (camOffN > 0) camOffMin * 1000.0 else 0.0)))
            accelStaleSum = 0.0; gyroStaleSum = 0.0; staleMax = 0.0
            feedDtSum = 0.0; lastFedTs = 0.0; statSamples = 0; imuRejected = 0
            gyroSum = 0.0; gyroMax = 0.0; camOffSum = 0.0; camOffMin = Double.POSITIVE_INFINITY; camOffN = 0
        }
        if (frameCount % 60 == 0) Log.i(TAG, "VIO frames=" + frameCount + " init=" + initialized + " features=" + n +
                " imu: accelEv=" + imuAccelEvents + " gyroEv=" + imuGyroEvents + " fed=" + imuFed +
                " reversed=" + imuRejected + " |a|=" + String.format(java.util.Locale.US, "%.2f", lastAccelNorm))
    }

    /**
     * The VIO front-end consumes either the Wide camera (default) or the 120° Ultrawide camera
     * ([stereoVioCamera]), downscaled to 640x480.
     *
     * When [stereoVioCamera] is active, we back up the Wide `kalibr_imucam_chain.yaml` to
     * `kalibr_imucam_chain_wide.yaml`, compose `T_uw_imu = T_uw_wide * T_wide_imu`, and write
     * Ultrawide's scaled 640x480 intrinsics + distortion. When turned back off, the Wide backup
     * is restored verbatim so the user's Wide Kalibr calibration is never lost.
     */
    /**
     * Writes (or removes) `supervins_stereo.yaml` for true paired-image Stereo + IMU SuperVINS
     * (`STEREO=1, NUM_OF_CAM=2`), including cam1's scaled 640x480 calibrated intrinsics, distortion,
     * inter-camera exposure-midpoint offset (`td_cam1 - td_cam0`), and `T_cam1_imu`.
     */
    private fun syncStereoSuperVinsConfig(dir: File) {
        val outFile = File(dir, "supervins_stereo.yaml")
        val stereoKalibr = runCatching {
            val f = File(dir, "kalibr_imucam_chain_stereo.yaml")
            if (f.isFile) VioCalibrationProfile.parseStereoKalibrYaml(f.readText()) else null
        }.getOrNull()
        // Kalibr convention: t_imu = t_cam + td, with cam0=Wide and cam1=UW in stereo YAML.
        // True elapsed time t_uw_true - t_wide_true = (ts_uw - ts_wide) + (td_UW - td_Wide).
        stereoUwMinusWideTdSec = if (stereoKalibr != null) {
            (stereoKalibr.cam1.timeshiftS - stereoKalibr.cam0.timeshiftS).coerceIn(-0.05, 0.05)
        } else {
            0.0
        }
        val rig = stereoSuperVinsRig
        if (rig == null) {
            if (outFile.exists()) outFile.delete()
            return
        }
        val cam0Yaml = runCatching { File(dir, "kalibr_imucam_chain.yaml").readText() }.getOrNull()
        val tCam0Imu = cam0Yaml?.let(::parseKalibrTcamImu)
        if (tCam0Imu == null) {
            if (outFile.exists()) outFile.delete()
            return
        }
        val cam0IsUw = stereoVioCamera != null

        val tCam1Imu: DoubleArray
        val cam1Scaled: DoubleArray
        val cam1Dist: DoubleArray
        val interCamDtSec: Double
        if (stereoKalibr != null) {
            val c0Sec = if (cam0IsUw) stereoKalibr.cam1 else stereoKalibr.cam0
            val c1Sec = if (cam0IsUw) stereoKalibr.cam0 else stereoKalibr.cam1
            tCam1Imu = c1Sec.tCamImu16
            cam1Scaled = scaleIntrinsicsForVio(
                c1Sec.fx, c1Sec.fy, c1Sec.cx, c1Sec.cy,
                c1Sec.width.toDouble(), c1Sec.height.toDouble(),
                GW.toDouble(), GH.toDouble(),
            )
            cam1Dist = DoubleArray(4) { i -> c1Sec.dist.getOrElse(i) { 0.0 } }
            interCamDtSec = (c1Sec.timeshiftS - c0Sec.timeshiftS).coerceIn(-0.05, 0.05)
        } else {
            val tCam1FromCam0 = if (cam0IsUw) rig.tWideFromUw else rig.tUwFromWide
            tCam1Imu = multiply4x4(tCam1FromCam0, tCam0Imu)
            val fallbackIntr = if (cam0IsUw) {
                loadCalibratedWideIntrinsics(ctx.filesDir) ?: rig.wideInfo.guess
            } else {
                loadCalibratedUwIntrinsics(ctx.filesDir) ?: rig.uwInfo.guess
            }
            if (fallbackIntr == null || fallbackIntr.width <= 1.0 || fallbackIntr.height <= 1.0) {
                if (outFile.exists()) outFile.delete()
                return
            }
            cam1Scaled = scaleIntrinsicsForVio(
                fallbackIntr.fx, fallbackIntr.fy, fallbackIntr.cx, fallbackIntr.cy,
                fallbackIntr.width, fallbackIntr.height,
                GW.toDouble(), GH.toDouble(),
            )
            cam1Dist = DoubleArray(4) { i -> fallbackIntr.dist.getOrElse(i) { 0.0 } }
            interCamDtSec = 0.0
        }

        val sb = StringBuilder(384)
        sb.append("%YAML:1.0\n")
        sb.append("stereo_enabled: 1\n")
        sb.append(String.format(
            java.util.Locale.US,
            "cam1_intrinsics: [%.9f, %.9f, %.9f, %.9f]\n",
            cam1Scaled[0], cam1Scaled[1], cam1Scaled[2], cam1Scaled[3],
        ))
        sb.append(String.format(
            java.util.Locale.US,
            "cam1_distortion_coeffs: [%.9f, %.9f, %.9f, %.9f]\n",
            cam1Dist[0], cam1Dist[1], cam1Dist[2], cam1Dist[3],
        ))
        sb.append("cam1_resolution: [640, 480]\n")
        sb.append(String.format(java.util.Locale.US, "inter_cam_dt_sec: %.9f\n", interCamDtSec))
        sb.append("T_cam1_imu:\n")
        for (r in 0 until 4) {
            sb.append(String.format(
                java.util.Locale.US,
                "  - [%.12f, %.12f, %.12f, %.12f]\n",
                tCam1Imu[r * 4], tCam1Imu[r * 4 + 1], tCam1Imu[r * 4 + 2], tCam1Imu[r * 4 + 3],
            ))
        }
        runCatching { outFile.writeText(sb.toString()) }
        Log.i(
            TAG,
            "Stereo SuperVINS config ready (cam0=${if (cam0IsUw) "UW" else "Wide"}, " +
                "source=${if (stereoKalibr != null) "kalibr_stereo" else "rig_extrinsic"}, " +
                "B=%.2fmm, cam1_fx=%.1f, interCamDt=%.2fms)".format(
                    java.util.Locale.US, rig.baselineMm, cam1Scaled[0], interCamDtSec * 1000.0,
                ),
        )
    }

    private fun loadCalibratedWideIntrinsics(filesDir: File): IntrinsicsGuess? {
        val f = File(filesDir, "live_intrinsics.json")
        if (!f.isFile || f.length() < 20L) return null
        return runCatching {
            val o = org.json.JSONObject(f.readText())
            if (!o.optBoolean("calibrated", false)) return@runCatching null
            val fx = o.optDouble("fx", 0.0)
            val fy = o.optDouble("fy", 0.0)
            val cx = o.optDouble("cx", 0.0)
            val cy = o.optDouble("cy", 0.0)
            val w = o.optDouble("width", 0.0)
            val h = o.optDouble("height", 0.0)
            if (!fx.isFinite() || !fy.isFinite() || fx <= 10.0 || fy <= 10.0 || w <= 100.0 || h <= 100.0) {
                return@runCatching null
            }
            val da = o.optJSONArray("dist")
            val dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 }
            IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
        }.getOrNull()
    }

    private fun multiply4x4(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(16)
        for (r in 0 until 4) {
            for (c in 0 until 4) {
                var s = 0.0
                for (k in 0 until 4) s += a[r * 4 + k] * b[k * 4 + c]
                out[r * 4 + c] = s
            }
        }
        return out
    }

    private fun syncVioIntrinsics(dir: File) {
        try {
            val f = File(dir, "kalibr_imucam_chain.yaml")
            if (!f.exists()) return
            val wideBackup = File(dir, "kalibr_imucam_chain_wide.yaml")
            val curText = f.readText()
            val curIsUwOverride = curText.contains(UW_OVERRIDE_MARKER)

            val ov = stereoVioCamera
            if (ov != null) {
                if (!curIsUwOverride) {
                    wideBackup.writeText(curText)
                }
                val uwKalibrFile = File(dir, "kalibr_imucam_chain_uw.yaml")
                val hasDedicatedUwKalibr = uwKalibrFile.isFile && uwKalibrFile.length() > 50L
                val baseText = when {
                    hasDedicatedUwKalibr -> uwKalibrFile.readText()
                    wideBackup.isFile -> wideBackup.readText()
                    else -> curText
                }
                // Prefer calibrated live_intrinsics_uw.json, then dedicated UW Kalibr YAML intrinsics, else factory guess.
                val g = loadCalibratedUwIntrinsics(ctx.filesDir) ?: ov.uwIntrinsics
                val scaled = scaleIntrinsicsForVio(
                    g.fx, g.fy, g.cx, g.cy, g.width, g.height, GW.toDouble(), GH.toDouble(),
                )
                val fx = scaled[0]; val fy = scaled[1]; val cx = scaled[2]; val cy = scaled[3]
                if (!fx.isFinite() || !fy.isFinite() || fx <= 0.0 || fy <= 0.0) return
                var text = baseText
                if (!hasDedicatedUwKalibr) {
                    val wideT = parseKalibrTcamImu(baseText)
                    if (wideT != null) {
                        val uwT = StereoCameraRig.composeImuToUw(wideT, ov.tUwFromWide)
                        text = replaceKalibrTcamImu(text, uwT)
                    }
                }
                fun repl(key: String, value: String) {
                    val re = Regex("(?m)^(\\s*$key:).*$")
                    if (re.containsMatchIn(text)) text = re.replace(text) { m -> m.groupValues[1] + " " + value }
                }
                repl("intrinsics", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", fx, fy, cx, cy))
                val d0 = g.dist.getOrElse(0) { 0.0 }
                val d1 = g.dist.getOrElse(1) { 0.0 }
                val d2 = g.dist.getOrElse(2) { 0.0 }
                val d3 = g.dist.getOrElse(3) { 0.0 }
                repl("distortion_coeffs", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", d0, d1, d2, d3))
                repl("resolution", "[640, 480]")
                if (!text.contains(UW_OVERRIDE_MARKER)) {
                    text = text.trimEnd() + "\n$UW_OVERRIDE_MARKER\n"
                }
                val kf = File(dir, "camera_intrinsics.yaml")
                if (kf.exists()) kf.delete()
                f.writeText(text)
                Log.i(TAG, String.format(java.util.Locale.US,
                    "VIO ULTRA-WIDE camera model: fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.4f,%.4f,%.4f,%.4f] source=%s",
                    fx, fy, cx, cy, d0, d1, d2, d3, if (hasDedicatedUwKalibr) "kalibr_uw_yaml" else "composed_from_wide"))
                return
            }

            // Standard Wide mode: if an earlier session wrote the UW override, restore the Wide Kalibr YAML first.
            if (curIsUwOverride && wideBackup.isFile) {
                f.writeText(wideBackup.readText())
                val kf = File(dir, "camera_intrinsics.yaml")
                if (kf.exists()) kf.delete()
                Log.i(TAG, "Restored Wide kalibr_imucam_chain.yaml from backup")
            }

            val live = File(ctx.filesDir, "live_intrinsics.json")
            if (!live.exists() || live.length() < 20) return
            val o = org.json.JSONObject(live.readText())
            if (!o.optBoolean("calibrated", false)) return
            val w = o.optDouble("width", 0.0)
            val h = o.optDouble("height", 0.0)
            if (w <= 1.0 || h <= 1.0) return
            val scaled = scaleIntrinsicsForVio(
                o.optDouble("fx", 0.0), o.optDouble("fy", 0.0),
                o.optDouble("cx", 0.0), o.optDouble("cy", 0.0),
                w, h, GW.toDouble(), GH.toDouble(),
            )
            val fx = scaled[0]; val fy = scaled[1]; val cx = scaled[2]; val cy = scaled[3]
            val aspectDiff = abs((w / h) - (GW.toDouble() / GH.toDouble())) / (GW.toDouble() / GH.toDouble())
            if (aspectDiff > 0.01) {
                Log.w(TAG, String.format(java.util.Locale.US, "live_intrinsics aspect %.3f differs from 640x480 (%.0fx%.0f)", w / h, w, h))
            }
            if (!fx.isFinite() || !fy.isFinite() || !cx.isFinite() || !cy.isFinite() || fx <= 0 || fy <= 0) return
            val dist = o.optJSONArray("dist")
            val d = DoubleArray(4)
            if (dist != null) for (i in 0 until minOf(4, dist.length())) d[i] = dist.optDouble(i, 0.0)
            var text = f.readText()
            fun repl(key: String, value: String): Boolean {
                val re = Regex("(?m)^(\\s*$key:).*$")
                if (!re.containsMatchIn(text)) return false
                text = re.replace(text) { m -> m.groupValues[1] + " " + value }
                return true
            }
            repl("intrinsics", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", fx, fy, cx, cy))
            repl("distortion_coeffs", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", d[0], d[1], d[2], d[3]))
            repl("resolution", "[640, 480]")
            // drop any cached projection matrices from a previous aspect/resolution
            val kf = File(dir, "camera_intrinsics.yaml")
            if (kf.exists()) kf.delete()
            f.writeText(text)
            // Keep backup fresh whenever Wide calibration is active
            wideBackup.writeText(text)
            Log.i(TAG, String.format(java.util.Locale.US,
                "VIO camera model: fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.3f,%.3f,%.3f,%.3f] (engine %.0fx%.0f)",
                fx, fy, cx, cy, d[0], d[1], d[2], d[3], w, h))
        } catch (e: Exception) {
            Log.w(TAG, "syncVioIntrinsics failed", e)
        }
    }

    /** World-to-camera 4x4 matrix plus instantaneous camera-frame twist at [timestampSec]. */
    private fun cameraPoseAndTwistAtFrame(
        timestampSec: Double,
        omegaCamOut: DoubleArray,
        velCamOut: DoubleArray,
    ): DoubleArray? {
        val p = DoubleArray(3)
        val q = DoubleArray(4)
        val ok: Boolean
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            ok = h != 0L && NativeLib.nativeVioGetPoseAndTwistAtFrame(h, timestampSec, p, q, omegaCamOut, velCamOut)
        } finally {
            rl.unlock()
        }
        if (!ok) return null
        if (poseLogCount++ % 60 == 0) {
            android.util.Log.i(TAG, "pose log p=(%.3f,%.3f,%.3f) q=(%.3f,%.3f,%.3f,%.3f) traj=%d".format(
                p[0], p[1], p[2], q[0], q[1], q[2], q[3], trajectory.size))
        }
        odometer.addPoint(p[0], p[1], p[2], timestampSec)
        if (trajectory.size > 4000) trajectory.removeAt(0)
        trajectory.add(floatArrayOf(p[0].toFloat(), p[1].toFloat(), p[2].toFloat()))
        return worldToCameraPose16(p, q)
    }

    /** Converts camera-in-world `(p, q_wxyz)` into EasyScanner's 4x4 row-major world-to-camera pose. */
    private fun worldToCameraPose16(p: DoubleArray, q: DoubleArray): DoubleArray {
        val w = q[0]
        val x = q[1]
        val y = q[2]
        val z = q[3]
        // camera -> world rotation from Hamilton quaternion
        val r00 = 1.0 - 2.0 * (y * y + z * z)
        val r01 = 2.0 * (x * y - z * w)
        val r02 = 2.0 * (x * z + y * w)
        val r10 = 2.0 * (x * y + z * w)
        val r11 = 1.0 - 2.0 * (x * x + z * z)
        val r12 = 2.0 * (y * z - x * w)
        val r20 = 2.0 * (x * z - y * w)
        val r21 = 2.0 * (y * z + x * w)
        val r22 = 1.0 - 2.0 * (x * x + y * y)
        val out = DoubleArray(16)
        // engine wants world -> camera: transpose
        out[0] = r00
        out[1] = r10
        out[2] = r20
        out[3] = -(r00 * p[0] + r10 * p[1] + r20 * p[2])
        out[4] = r01
        out[5] = r11
        out[6] = r21
        out[7] = -(r01 * p[0] + r11 * p[1] + r21 * p[2])
        out[8] = r02
        out[9] = r12
        out[10] = r22
        out[11] = -(r02 * p[0] + r12 * p[1] + r22 * p[2])
        out[12] = 0.0
        out[13] = 0.0
        out[14] = 0.0
        out[15] = 1.0
        return out
    }

    /** Laser stripe pixels (analysis-frame x,y pairs) from the latest engine frame. */
    fun setLaserPixels(px: FloatArray, w: Int, h: Int) {
        laserPx = px
        laserW = w
        laserH = h
        if (px.size >= 4 && w > 0 && h > 0) {
            // Fit exact image-pixel PCA line so C++ SuperVINS laser exclusion band receives
            // true pixel coordinates (never board-millimetre coordinates from H.LASER_MEAN_X/Y).
            val n = px.size / 2
            var mx = 0.0
            var my = 0.0
            for (i in 0 until n) {
                mx += px[i * 2]
                my += px[i * 2 + 1]
            }
            mx /= n; my /= n
            var sxx = 0.0; var syy = 0.0; var sxy = 0.0
            for (i in 0 until n) {
                val dx = px[i * 2] - mx
                val dy = px[i * 2 + 1] - my
                sxx += dx * dx; syy += dy * dy; sxy += dx * dy
            }
            val angleDeg = Math.toDegrees(0.5 * Math.atan2(2.0 * sxy, sxx - syy)).toFloat()
            setLaserLine(mx.toFloat(), my.toFloat(), angleDeg, 2, w, h)
        } else {
            setLaserLine(0f, 0f, 0f, 0, w, h)
        }
    }

    /** Feed calibrated camera-frame 3D laser points (mm, in Wide frame) into SuperVINS Ceres for tight metric scale locking. */
    fun feedLaserPointsCamMm(timestampNs: Long, xyzMm: FloatArray, count: Int) {
        if (count < 3 || !tracking) return
        val ov = stereoVioCamera
        val ptsForVio = if (ov != null) {
            val t = ov.tUwFromWide
            val txMm = t[3] * 1000.0
            val tyMm = t[7] * 1000.0
            val tzMm = t[11] * 1000.0
            FloatArray(count * 3).also { out ->
                for (i in 0 until count) {
                    val x = xyzMm[i * 3].toDouble()
                    val y = xyzMm[i * 3 + 1].toDouble()
                    val z = xyzMm[i * 3 + 2].toDouble()
                    out[i * 3] = (t[0] * x + t[1] * y + t[2] * z + txMm).toFloat()
                    out[i * 3 + 1] = (t[4] * x + t[5] * y + t[6] * z + tyMm).toFloat()
                    out[i * 3 + 2] = (t[8] * x + t[9] * y + t[10] * z + tzMm).toFloat()
                }
            }
        } else {
            xyzMm
        }
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val vHandle = vio
            if (vHandle != 0L) NativeLib.nativeVioFeedLaserPoints(vHandle, timestampNs * 1e-9, ptsForVio, count)
        } finally {
            rl.unlock()
        }
    }

    /**
     * Update the laser stripe exclusion band from the engine header (analysis-frame pixels and
     * degrees). state: 0 laser off, 1 on but no stripe found, 2 stripe found.
     */
    fun setLaserLine(meanX: Float, meanY: Float, angleDeg: Float, state: Int, w: Int, h: Int) {
        if (state != 2 || w <= 0 || h <= 0 || !meanX.isFinite() || !meanY.isFinite() || !angleDeg.isFinite()) {
            bandOn = false
            val rl = handleLock.readLock()
            rl.lock()
            try {
                val vh = vio
                if (vh != 0L) NativeLib.nativeVioSetLaserBand(vh, 0.0, 0.0, 0.0, 1.0, 0.0, false)
            } finally {
                rl.unlock()
            }
            return
        }
        val sx = GW.toFloat() / w
        val sy = GH.toFloat() / h
        val a = Math.toRadians(angleDeg.toDouble())
        bandCx = meanX * sx
        bandCy = meanY * sy
        bandNx = -Math.sin(a).toFloat()
        bandNy = Math.cos(a).toFloat()
        bandHw = 22f
        bandOn = true
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val vh = vio
            if (vh != 0L) {
                NativeLib.nativeVioSetLaserBand(vh, bandCx.toDouble(), bandCy.toDouble(),
                    bandNx.toDouble(), bandNy.toDouble(), bandHw.toDouble(), true)
            }
        } finally {
            rl.unlock()
        }
    }

    /** Cumulative path length (sum of all camera-position steps since VIO start/reset), metres. */
    fun traveledMeters(): Double = odometer.totalMeters()

    /** Reset cumulative odometer and breadcrumb trail (e.g. on VIO reboot or teardown). */
    fun resetOdometer() {
        odometer.reset()
        trajectory.clear()
    }

    /** Seeds `VioOdometer`'s measurement-noise floor from calibrated IMU noise + `T_cam_imu` lever arm. */
    private fun configureOdometerNoiseFloor(configDir: File) {
        val imuFloor = ZuptCalibration.readImuNoiseFloor(ctx.filesDir) ?: return
        val leverArmM = runCatching {
            val f = File(configDir, "kalibr_imucam_chain.yaml")
            if (!f.isFile) null else parseKalibrTcamImu(f.readText())?.let { t ->
                kotlin.math.sqrt(t[3] * t[3] + t[7] * t[7] + t[11] * t[11]).coerceIn(0.005, 0.25)
            }
        }.getOrNull() ?: VioOdometer.DEFAULT_LEVER_ARM_M
        odometer.configureFromImuNoise(
            accSampleSigmaMps2 = imuFloor.accSampleSigmaMps2,
            gyroSampleSigmaRadps = imuFloor.gyroSampleSigmaRadps,
            leverArmM = leverArmM,
        )
        Log.i(
            TAG,
            String.format(
                java.util.Locale.US,
                "Odometer calibrated-floor KF: floor=%.2f mm (accSig=%.3f m/s^2 gyrSig=%.4f rad/s lever=%.1f mm)",
                odometer.imuNoiseFloorMeters() * 1000.0,
                imuFloor.accSampleSigmaMps2,
                imuFloor.gyroSampleSigmaRadps,
                leverArmM * 1000.0,
            ),
        )
    }

    /** Straight-line displacement from the first trajectory point, metres. */
    fun netMeters(): Double {
        var first: FloatArray? = null
        var last: FloatArray? = null
        for (p in trajectory) {
            if (p.size < 3 || !p[0].isFinite() || !p[1].isFinite() || !p[2].isFinite()) continue
            if (first == null) first = p
            last = p
        }
        val a = first ?: return 0.0
        val b = last ?: return 0.0
        val dx = (b[0]-a[0]).toDouble(); val dy = (b[1]-a[1]).toDouble(); val dz = (b[2]-a[2]).toDouble()
        return kotlin.math.sqrt(dx*dx + dy*dy + dz*dz)
    }

    fun trajectorySize(): Int = trajectory.size

    /** Snapshot of the tracked path in VIO world metres (x, y, z; +Z is up). */
    fun trajectoryPoints(): Array<FloatArray> = trajectory.toTypedArray()

    /** True only when the trajectory has real, finite extent worth drawing. */
    fun trajectoryHasData(): Boolean {
        var finite = 0
        val min = floatArrayOf(Float.MAX_VALUE, Float.MAX_VALUE, Float.MAX_VALUE)
        val max = floatArrayOf(-Float.MAX_VALUE, -Float.MAX_VALUE, -Float.MAX_VALUE)
        for (pt in trajectory) {
            if (pt.size < 3) continue
            if (!pt[0].isFinite() || !pt[1].isFinite() || !pt[2].isFinite()) continue
            finite++
            for (k in 0 until 3) {
                if (pt[k] < min[k]) min[k] = pt[k]
                if (pt[k] > max[k]) max[k] = pt[k]
            }
        }
        if (finite < 2) return false
        val span = maxOf(max[0] - min[0], max[1] - min[1], max[2] - min[2])
        return span > 0.003f   // 3 mm of real movement at least
    }

    fun release() {
        synchronized(PROCESS_LOCK) { releaseLocked() }
    }

    private fun releaseLocked() {
        tracking = false
        visualHandler = null
        visualThread?.quitSafely()
        try { visualThread?.join(1500) } catch (_: InterruptedException) {}
        visualThread = null
        synchronized(visualLock) { /* ensure any in-flight visual job finished before freeing native handles */ }
        try {
            sensors?.unregisterListener(this)
        } catch (_: Exception) {
        }
        sensors = null
        imuThread?.quitSafely()
        try { imuThread?.join(300) } catch (_: InterruptedException) {}
        imuThread = null
        cancelZuptAutoTune()
        synchronized(imuLock) {
            val wl = handleLock.writeLock()
            wl.lock()
            try {
                val h = vio
                vio = 0L
                if (h != 0L) NativeLib.nativeVioDestroy(h)
            } finally {
                wl.unlock()
            }
        }
        if (sp != 0L) {
            SpTflite.close(sp)
            sp = 0L
        }
        initialized = false
        initializedAtMs = 0L
        tracking = false
        resetOdometer()
        zuptActiveCached = false
        rebootEpochCached = 0
        liveTdSecCached = 0.0
        gravCam0Cached = doubleArrayOf(0.0, 0.0, 1.0)
        stereoObsCached = 0
        landmarkCountCached = 0
        visualBusy.set(false)
        lastKp = null
        lastSpeedMps = 0.0
        frameCount = 0
        poseLogCount = 0
        haveAccel = false
        haveGyro = false
        accelTs = 0.0
        accelPrevTs = -1.0
        gyroTs = 0.0
        lastImuTs = 0.0
        lastFrameTs = 0.0
        lastVisualDispatchTs = -1.0
        lastVisualFrameTs = -1.0
        imuAccelEvents = 0L
        imuGyroEvents = 0L
        imuFed = 0L
        imuRejected = 0L
        lastAccelNorm = 0.0
        released = true
        if (ACTIVE === this) ACTIVE = null
    }

    companion object {
        private val PROCESS_LOCK = Any()
        @Volatile private var ACTIVE: VioRunner? = null
        private const val TAG = "VioRunner"
        const val GW = 640
        const val GH = 480
        private const val VISUAL_FRAME_MIN_DT_SEC = 0.042
        internal const val UW_OVERRIDE_MARKER = "# stereo_uw_override"
        private val CONFIGS = listOf("estimator_config.yaml", "kalibr_imu_chain.yaml", "kalibr_imucam_chain.yaml")

        /** Loads Kalibr-calibrated Ultrawide intrinsics from `files/live_intrinsics_uw.json` when installed. */
        internal fun loadCalibratedUwIntrinsics(filesDir: File): IntrinsicsGuess? {
            val f = File(filesDir, "live_intrinsics_uw.json")
            if (!f.isFile || f.length() < 20L) return null
            return runCatching {
                val o = org.json.JSONObject(f.readText())
                val fx = o.optDouble("fx", 0.0)
                val fy = o.optDouble("fy", 0.0)
                val cx = o.optDouble("cx", 0.0)
                val cy = o.optDouble("cy", 0.0)
                val w = o.optDouble("width", 0.0)
                val h = o.optDouble("height", 0.0)
                if (!fx.isFinite() || !fy.isFinite() || fx <= 10.0 || fy <= 10.0 || w <= 100.0 || h <= 100.0) {
                    return@runCatching null
                }
                val da = o.optJSONArray("dist")
                val dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 }
                IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
            }.getOrNull()
        }

        /** Parses the 4x4 row-major `T_cam_imu` block from `kalibr_imucam_chain.yaml`. */
        internal fun parseKalibrTcamImu(yaml: String): DoubleArray? {
            val lines = yaml.lines()
            val idx = lines.indexOfFirst { it.trimStart().startsWith("T_cam_imu:") }
            if (idx < 0 || idx + 4 >= lines.size) return null
            val out = DoubleArray(16)
            for (r in 0 until 4) {
                val m = Regex("\\[([^\\]]+)\\]").find(lines[idx + 1 + r]) ?: return null
                val vals = m.groupValues[1].split(',').mapNotNull { it.trim().toDoubleOrNull() }
                if (vals.size != 4) return null
                for (c in 0 until 4) out[r * 4 + c] = vals[c]
            }
            return out
        }

        /** Replaces the 4x4 `T_cam_imu` rows in `kalibr_imucam_chain.yaml` while preserving all other fields. */
        internal fun replaceKalibrTcamImu(yaml: String, t: DoubleArray): String {
            if (t.size < 16) return yaml
            val lines = yaml.lines().toMutableList()
            val idx = lines.indexOfFirst { it.trimStart().startsWith("T_cam_imu:") }
            if (idx < 0 || idx + 4 >= lines.size) return yaml
            for (r in 0 until 4) {
                val rowLine = lines[idx + 1 + r]
                val indent = rowLine.takeWhile { it == ' ' || it == '\t' }
                lines[idx + 1 + r] = String.format(
                    java.util.Locale.US,
                    "%s- [%.12f, %.12f, %.12f, %.12f]",
                    indent, t[r * 4], t[r * 4 + 1], t[r * 4 + 2], t[r * 4 + 3],
                )
            }
            return lines.joinToString("\n")
        }

        /** Exact pixel-centre intrinsics scaling matching `easyscan-core/algo/src/geom.rs::Intrinsics::for_frame`. */
        internal fun scaleIntrinsicsForVio(
            fx: Double, fy: Double, cx: Double, cy: Double,
            srcW: Double, srcH: Double, dstW: Double = 640.0, dstH: Double = 480.0,
        ): DoubleArray {
            val sx = dstW / srcW
            val sy = dstH / srcH
            return doubleArrayOf(fx * sx, fy * sy, (cx + 0.5) * sx - 0.5, (cy + 0.5) * sy - 0.5)
        }

        /** Pixel-centred bilinear Y downsample avoiding the asymmetric -0.5 px odd-row shift on 960x720 -> 640x480. */
        internal fun bilinearDownsampleY(
            y: ByteArray, yStride: Int, srcW: Int, srcH: Int, dstW: Int = GW, dstH: Int = GH,
        ): ByteArray {
            val out = ByteArray(dstW * dstH)
            if (srcW == dstW && srcH == dstH) {
                for (yy in 0 until dstH) System.arraycopy(y, yy * yStride, out, yy * dstW, dstW)
                return out
            }
            // Fast exact pixel-centered 3x3 path for 1920x1440 -> 640x480:
            // (xx + 0.5) * 3 - 0.5 == 3*xx + 1.0 (exact integer center of each 3x3 block).
            if (srcW == dstW * 3 && srcH == dstH * 3) {
                for (yy in 0 until dstH) {
                    val row0 = (yy * 3) * yStride
                    val row1 = row0 + yStride
                    val row2 = row1 + yStride
                    val outRow = yy * dstW
                    var sx = 0
                    for (xx in 0 until dstW) {
                        val sum = (y[row0 + sx].toInt() and 0xff) +
                            (y[row0 + sx + 1].toInt() and 0xff) +
                            (y[row0 + sx + 2].toInt() and 0xff) +
                            (y[row1 + sx].toInt() and 0xff) +
                            (y[row1 + sx + 1].toInt() and 0xff) +
                            (y[row1 + sx + 2].toInt() and 0xff) +
                            (y[row2 + sx].toInt() and 0xff) +
                            (y[row2 + sx + 1].toInt() and 0xff) +
                            (y[row2 + sx + 2].toInt() and 0xff)
                        out[outRow + xx] = ((sum + 4) / 9).toByte()
                        sx += 3
                    }
                }
                return out
            }
            val scaleX = srcW.toDouble() / dstW
            val scaleY = srcH.toDouble() / dstH
            val x0Lut = IntArray(dstW)
            val x1Lut = IntArray(dstW)
            val wxLut = IntArray(dstW) // fixed-point 0..256
            for (xx in 0 until dstW) {
                val fx = ((xx + 0.5) * scaleX - 0.5).coerceIn(0.0, (srcW - 1).toDouble())
                val x0 = fx.toInt()
                x0Lut[xx] = x0
                x1Lut[xx] = (x0 + 1).coerceAtMost(srcW - 1)
                wxLut[xx] = ((fx - x0) * 256.0).toInt().coerceIn(0, 256)
            }
            for (yy in 0 until dstH) {
                val fy = ((yy + 0.5) * scaleY - 0.5).coerceIn(0.0, (srcH - 1).toDouble())
                val y0 = fy.toInt()
                val y1 = (y0 + 1).coerceAtMost(srcH - 1)
                val wy = ((fy - y0) * 256.0).toInt().coerceIn(0, 256)
                val iwy = 256 - wy
                val row0 = y0 * yStride
                val row1 = y1 * yStride
                val outRow = yy * dstW
                for (xx in 0 until dstW) {
                    val x0 = x0Lut[xx]; val x1 = x1Lut[xx]
                    val wx = wxLut[xx]; val iwx = 256 - wx
                    val v00 = y[row0 + x0].toInt() and 0xff
                    val v10 = y[row0 + x1].toInt() and 0xff
                    val v01 = y[row1 + x0].toInt() and 0xff
                    val v11 = y[row1 + x1].toInt() and 0xff
                    val top = v00 * iwx + v10 * wx
                    val bot = v01 * iwx + v11 * wx
                    out[outRow + xx] = ((top * iwy + bot * wy + 32768) ushr 16).toByte()
                }
            }
            return out
        }

        /** Linearly interpolates accelerometer onto the exact gyro timestamp [ts] with bounded extrapolation. */
        internal fun interpolateAccelToGyro(
            aPrev: FloatArray, tPrev: Double, aCur: FloatArray, tCur: Double, ts: Double, out: FloatArray,
        ) {
            val dt = tCur - tPrev
            if (tPrev > 0.0 && dt > 1e-5 && dt < 0.05 && abs(ts - tCur) < 0.01) {
                val alpha = ((ts - tPrev) / dt).coerceIn(0.0, 1.5).toFloat()
                out[0] = aPrev[0] + (aCur[0] - aPrev[0]) * alpha
                out[1] = aPrev[1] + (aCur[1] - aPrev[1]) * alpha
                out[2] = aPrev[2] + (aCur[2] - aPrev[2]) * alpha
            } else {
                out[0] = aCur[0]; out[1] = aCur[1]; out[2] = aCur[2]
            }
        }
    }
}

/**
 * Thread-safe cumulative camera path odometer in metres with a calibrated-floor 3D Kalman filter
 * (zero deadband).
 *
 * Strictly readout-only — never alters live VIO, laser, mesh, or splat poses. Decouples total
 * traveled distance from the fixed 4,000-point minimap breadcrumb ring buffer so the mm readout
 * never ticks downward as older poses roll off the minimap tail.
 *
 * Filtering the 3D position *before* summing Euclidean step lengths lets high-frequency zero-mean
 * IMU/solver jitter cancel instead of rectifying into phantom distance, while steady unidirectional
 * creep or drift (even 1 mm/s) passes through 1:1 with no deadband. Measurement noise `R` is
 * floored by the device's calibrated IMU noise (`kalibr_imu_chain.yaml` + `T_cam_imu` lever arm)
 * and adapted upward online from velocity-immune second differences to cover visual re-linearization
 * chatter. Process noise `Q` boosts smoothly above the 3-DOF chi-square innovation knee so real
 * scanning and sharp corners track with minimal lag and zero overshoot.
 */
internal class VioOdometer {
    companion object {
        internal const val DEFAULT_ACC_SAMPLE_SIGMA_MPS2 = 0.044
        internal const val DEFAULT_GYRO_SAMPLE_SIGMA_RADPS = 0.0066
        internal const val DEFAULT_LEVER_ARM_M = 0.04
        private const val DEFAULT_DT_SEC = 1.0 / 60.0
        private const val MIN_DT_SEC = 0.005
        private const val MAX_DT_SEC = 0.50
        private const val KEYFRAME_HORIZON_SEC = 0.10
        private const val TAU_STILL_SEC = 0.60
        private const val ONLINE_R_TAU_SEC = 0.50
        private const val MAX_ONLINE_SIGMA_M = 0.005
        private const val NIS_KNEE = 3.0
        private const val MAX_Q_BOOST = 6000.0

        /**
         * Propagates calibrated IMU sample noise (`noise_density * sqrt(rate)`) over a typical
         * 0.10 s VIO keyframe-correction horizon using the same effective vibration scaling as
         * `supervins_config.h`.
         */
        internal fun computeImuPositionFloorMeters(
            accSampleSigmaMps2: Double,
            gyroSampleSigmaRadps: Double,
            leverArmM: Double = DEFAULT_LEVER_ARM_M,
        ): Double {
            val accSig = if (accSampleSigmaMps2.isFinite() && accSampleSigmaMps2 > 0.0) {
                accSampleSigmaMps2
            } else {
                DEFAULT_ACC_SAMPLE_SIGMA_MPS2
            }
            val gyrSig = if (gyroSampleSigmaRadps.isFinite() && gyroSampleSigmaRadps > 0.0) {
                gyroSampleSigmaRadps
            } else {
                DEFAULT_GYRO_SAMPLE_SIGMA_RADPS
            }
            val lever = if (leverArmM.isFinite() && leverArmM > 0.0) {
                leverArmM.coerceIn(0.005, 0.25)
            } else {
                DEFAULT_LEVER_ARM_M
            }
            val accEff = (accSig * 3.5).coerceIn(0.12, 0.60)
            val gyrEff = (gyrSig * 0.9).coerceIn(0.003, 0.04)
            val sigAcc = 0.5 * accEff * KEYFRAME_HORIZON_SEC * KEYFRAME_HORIZON_SEC
            val sigGyr = lever * gyrEff * KEYFRAME_HORIZON_SEC
            return kotlin.math.sqrt(sigAcc * sigAcc + sigGyr * sigGyr)
        }
    }

    private val lock = Any()
    @Volatile private var totalM = 0.0
    @Volatile private var sigmaImuFloorM = computeImuPositionFloorMeters(
        DEFAULT_ACC_SAMPLE_SIGMA_MPS2,
        DEFAULT_GYRO_SAMPLE_SIGMA_RADPS,
        DEFAULT_LEVER_ARM_M,
    )
    private var rImuFloor = sigmaImuFloorM * sigmaImuFloorM
    private var rOnline = rImuFloor
    private var initialized = false
    private var px = 0.0
    private var py = 0.0
    private var pz = 0.0
    private var pVar = rImuFloor * 0.05
    private var lastTs = Double.NaN
    private var hasZ1 = false
    private var z1x = 0.0
    private var z1y = 0.0
    private var z1z = 0.0
    private var hasZ2 = false
    private var z2x = 0.0
    private var z2y = 0.0
    private var z2z = 0.0
    private var dt1 = Double.NaN

    fun configureFromImuNoise(
        accSampleSigmaMps2: Double,
        gyroSampleSigmaRadps: Double,
        leverArmM: Double = DEFAULT_LEVER_ARM_M,
    ) {
        val sig = computeImuPositionFloorMeters(accSampleSigmaMps2, gyroSampleSigmaRadps, leverArmM)
        synchronized(lock) {
            sigmaImuFloorM = sig
            rImuFloor = sig * sig
            if (rOnline < rImuFloor) rOnline = rImuFloor
            if (!initialized) pVar = rImuFloor * 0.05
        }
    }

    fun imuNoiseFloorMeters(): Double = sigmaImuFloorM

    fun currentNoiseSigmaMeters(): Double = synchronized(lock) {
        kotlin.math.sqrt(kotlin.math.max(rImuFloor, rOnline))
    }

    fun addPoint(x: Double, y: Double, z: Double, timestampSec: Double = Double.NaN) {
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return
        synchronized(lock) {
            if (!initialized) {
                px = x; py = y; pz = z
                pVar = rImuFloor * 0.05
                rOnline = rImuFloor
                lastTs = if (timestampSec.isFinite()) timestampSec else Double.NaN
                z1x = x; z1y = y; z1z = z
                hasZ1 = true
                hasZ2 = false
                dt1 = Double.NaN
                initialized = true
                return
            }

            val dt = if (timestampSec.isFinite() && lastTs.isFinite()) {
                val rawDt = timestampSec - lastTs
                lastTs = timestampSec
                if (rawDt > 0.0) rawDt.coerceIn(MIN_DT_SEC, MAX_DT_SEC) else MIN_DT_SEC
            } else {
                if (timestampSec.isFinite()) lastTs = timestampSec
                DEFAULT_DT_SEC
            }

            // Velocity-immune 2nd-difference variance estimator for online visual/solver chatter.
            if (hasZ2 && dt1.isFinite() && dt1 > 0.0) {
                val rho = dt / dt1
                val ddx = (x - z1x) - rho * (z1x - z2x)
                val ddy = (y - z1y) - rho * (z1y - z2y)
                val ddz = (z - z1z) - rho * (z1z - z2z)
                val denom = 3.0 * (1.0 + (1.0 + rho) * (1.0 + rho) + rho * rho)
                val rInst = (ddx * ddx + ddy * ddy + ddz * ddz) / denom
                val rCap = kotlin.math.max(9.0 * rOnline, 9.0 * rImuFloor)
                val rInstCapped = kotlin.math.min(rInst, rCap)
                val alphaR = 1.0 - kotlin.math.exp(-dt / ONLINE_R_TAU_SEC)
                rOnline = ((1.0 - alphaR) * rOnline + alphaR * rInstCapped)
                    .coerceIn(0.0, MAX_ONLINE_SIGMA_M * MAX_ONLINE_SIGMA_M)
            }

            if (hasZ1) {
                z2x = z1x; z2y = z1y; z2z = z1z
                hasZ2 = true
            }
            z1x = x; z1y = y; z1z = z
            hasZ1 = true
            dt1 = dt

            val rEff = kotlin.math.max(rImuFloor, rOnline)
            val qdBase = rEff * (dt * dt) / (TAU_STILL_SEC * (TAU_STILL_SEC + dt))

            val pPredBase = pVar + qdBase
            val vx = x - px
            val vy = y - py
            val vz = z - pz
            val nu2 = vx * vx + vy * vy + vz * vz
            val nis = nu2 / (3.0 * (pPredBase + rEff))

            val boost = if (nis > NIS_KNEE) {
                val excess = nis - NIS_KNEE
                (1.0 + 12.0 * excess * excess).coerceAtMost(MAX_Q_BOOST)
            } else {
                1.0
            }

            val pPred = pVar + qdBase * boost
            val k = (pPred / (pPred + rEff)).coerceIn(0.0, 1.0)
            val nx = px + k * vx
            val ny = py + k * vy
            val nz = pz + k * vz
            pVar = (1.0 - k) * pPred

            val step = kotlin.math.sqrt((nx - px) * (nx - px) + (ny - py) * (ny - py) + (nz - pz) * (nz - pz))
            if (step.isFinite()) totalM += step
            px = nx; py = ny; pz = nz
        }
    }

    fun totalMeters(): Double = totalM

    fun reset() {
        synchronized(lock) {
            totalM = 0.0
            initialized = false
            px = 0.0; py = 0.0; pz = 0.0
            pVar = rImuFloor * 0.05
            rOnline = rImuFloor
            lastTs = Double.NaN
            hasZ1 = false
            hasZ2 = false
            dt1 = Double.NaN
        }
    }
}
