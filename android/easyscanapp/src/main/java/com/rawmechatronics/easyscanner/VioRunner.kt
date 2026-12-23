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
    /** Physical Camera2 ID of the Ultrawide camera (for calibration & pair-switch validation). */
    val uwCameraId: String = "",
    /** Logical stereo pair key (e.g. "0:2") for detecting pair switches even when stereoSuperVins is off. */
    val pairKey: String = "",
    /** Fixed hardware lens gap from Camera2 `LENS_POSE_TRANSLATION` (metres), or `0.0` if unavailable. */
    val factoryBaselineMeters: Double = 0.0,
    /** User-configured protected stereo baseline override (mm, `0.0` = use [factoryBaselineMeters]). */
    val userBaselineOverrideMm: Double = 0.0,
) {
    val protectedBaselineMeters: Double
        get() = AppSettings.resolveProtectedStereoBaselineMeters(userBaselineOverrideMm, factoryBaselineMeters)
}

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
    /** Optional Camera2 HAL physical crop/zoom active on Wide (e.g. Logical 0). */
    val wideStreamCrop: CreStereoRunner.StreamCrop? = null,
    /** Optional Camera2 HAL physical crop/zoom active on Ultrawide (e.g. Fold5 Logical 0 2732x2052 crop). */
    val uwStreamCrop: CreStereoRunner.StreamCrop? = null,
    /** True when Wide + UW run in one hardware-synced Logical Multi-Camera session (`dt(uw-w) == 0`). */
    val logicalHardwareSync: Boolean = false,
) : SensorEventListener {
    /** Active stereo rectification & PyrLK pyramid width (`1920` when UW >= 1440w, else `960`). */
    val stereoPyrW: Int
    /** Active stereo rectification & PyrLK pyramid height (`1440` when UW >= 1440w, else `720`). */
    val stereoPyrH: Int

    init {
        val (pw, ph) = resolveStereoPyrDims(stereoSuperVinsRig?.uwAnalysisSize?.width ?: 0)
        stereoPyrW = pw
        stereoPyrH = ph
    }

    @Volatile private var vio = 0L
    @Volatile private var sp = 0L
    private var sensors: SensorManager? = null
    private var imuThread: android.os.HandlerThread? = null
    private var visualThread: android.os.HandlerThread? = null
    @Volatile private var visualHandler: android.os.Handler? = null
    private var npuThread: android.os.HandlerThread? = null
    @Volatile private var npuHandler: android.os.Handler? = null
    private val npuBusy = AtomicBoolean(false)
    private var cam1DownsampleExec: java.util.concurrent.ExecutorService? = null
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
    // 32-slot zero-GC accel ring + pending gyro queue for exact bracketed [0, 1] interpolation
    // under Android HAL micro-batching (no 1.5x extrapolation, no stale accel stall feed).
    private val accelRingTs = DoubleArray(32)
    private val accelRingX = FloatArray(32)
    private val accelRingY = FloatArray(32)
    private val accelRingZ = FloatArray(32)
    private var accelRingHead = 0
    private var accelRingCount = 0
    private val gyroQueueTs = DoubleArray(32)
    private val gyroQueueX = FloatArray(32)
    private val gyroQueueY = FloatArray(32)
    private val gyroQueueZ = FloatArray(32)
    private var gyroQueueHead = 0
    private var gyroQueueCount = 0
    @Volatile private var lastImuTs = 0.0
    private var lastFrameTs = 0.0
    @Volatile private var lastVisualDispatchTs = -1.0
    @Volatile var targetVioHz: Int = AppSettings.DEFAULT_VIO_TARGET_HZ
        private set
    @Volatile var measuredVisualHz: Double = 0.0
        private set
    @Volatile private var lastNpuDetectTsSec: Double = -1.0
    @Volatile private var lastAsyncNpuLaunchTsSec: Double = -1.0
    private var kltStreakSinceNpu: Int = 0
    @Volatile private var lastSyncedTotalTracks: Int = 0
    private var npuFrameCount: Int = 0
    private var kltInterleavedCount: Int = 0
    private var hzWinStartSec: Double = -1.0
    private var hzWinFrames: Int = 0

    fun setTargetVioHz(hz: Int) {
        val norm = AppSettings.normalizeVioTargetHz(hz)
        if (targetVioHz != norm) {
            targetVioHz = norm
            Log.i(TAG, "VIO target rate set to ${norm} Hz")
        }
        if (NativeLib.hasSuperVins) {
            runCatching { NativeLib.nativeAdpfSetTargetHz(norm) }
        }
    }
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
    @Volatile var kfDistMm = 25.0f
        private set
    @Volatile var kfAngleDeg = 7.0f
        private set
    @Volatile var kfHeartbeatSec = 0.80f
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
    @Volatile var lastLgMatches: Int = 0
        private set
    @Volatile var lastLgMs: Double = 0.0
        private set
    @Volatile private var fgKeepMask: BooleanArray? = null
    @Volatile private var fgKeepW: Int = 0
    @Volatile private var fgKeepH: Int = 0

    private fun refreshDiagnostics(): Boolean {
        val rl = handleLock.readLock()
        rl.lock()
        val buf = DoubleArray(11)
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
            if (buf[2].isFinite()) {
                val newEpoch = buf[2].toInt().coerceAtLeast(0)
                val prevEpoch = rebootEpochCached
                rebootEpochCached = newEpoch
                if (newEpoch > prevEpoch) {
                    resetOdometer()
                    Log.w(TAG, "VIO reboot epoch $prevEpoch -> $newEpoch; odometer reset")
                }
            }
            if (buf[3].isFinite() && buf[4].isFinite() && buf[5].isFinite()) {
                gravCam0Cached = doubleArrayOf(buf[3], buf[4], buf[5])
            }
            if (buf[6].isFinite()) stereoObsCached = buf[6].toInt().coerceAtLeast(0)
            if (buf[7].isFinite()) landmarkCountCached = buf[7].toInt().coerceAtLeast(0)
            if (buf[8].isFinite()) lastLgMatches = buf[8].toInt().coerceAtLeast(0)
            if (buf[9].isFinite()) lastLgMs = buf[9].coerceAtLeast(0.0)
        }
        return ok
    }

    /** True while SuperVINS ZUPT (Zero-Velocity Update) is active on the newest window frame. */
    val isZuptActive: Boolean
        get() = zuptActiveCached

    /** Monotonic counter incremented every time SuperVINS reboots (`NON_LINEAR -> INITIAL`). */
    val rebootEpoch: Int
        get() = rebootEpochCached

    /** Cached unit-like gravity vector in cam0 frame (points down in real world). */
    val gravCam0: DoubleArray
        get() = gravCam0Cached

    /** Live online-estimated camera-IMU time offset `td` (seconds; `t_imu = t_cam + td`). */
    val liveTdSec: Double
        get() = liveTdSecCached

    /** Live stereo feature observation count from the newest SuperVINS frame (available even during init). */
    val stereoObsCount: Int
        get() = stereoObsCached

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
     * Returns all active Ceres-solved + stereo-verified 3D landmarks `[x0, y0, z0, ...]` in
     * drift-corrected VIO world metres for live `VIO POINTS` preview visualization without
     * loosening [getWorldLandmarks]'s strict multi-view gate for `VioSurfaceLaserCalibrator`.
     */
    fun getLiveLandmarks(maxPts: Int = 256): FloatArray {
        val cap = maxPts.coerceIn(0, 1024)
        if (cap <= 0 || !initialized || !NativeLib.hasSuperVins) return FloatArray(0)
        val tmp = FloatArray(cap * 3)
        val rl = handleLock.readLock()
        rl.lock()
        val count = try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioGetLiveLandmarksWorld(h, tmp, cap) else 0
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
        val cap = maxPts.coerceIn(0, 8192)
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

    /** Center crop fraction (0.50..1.0) applied to Ultrawide before RaCo detection (1.0 = full UW FOV). */
    @Volatile private var uwFovCrop: Float = AppSettings.DEFAULT_VIO_UW_FOV_CROP
    @Volatile private var gpuLaserOffloadEnabled: Boolean = true
    @Volatile private var gpuLaserOffloadExplicit: Boolean = false
    /** Live Camera2 SENSOR_SENSITIVITY (ISO) providers for cam0 (primary VIO) and cam1 (stereo partner). */
    @Volatile var cam0IsoProvider: (() -> Int)? = null
    @Volatile var cam1IsoProvider: (() -> Int)? = null
    @Volatile private var lastSentCam0Iso: Int = -1
    @Volatile private var lastSentCam1Iso: Int = -1

    private fun syncLiveCameraIso(vHandle: Long) {
        if (!NativeLib.hasSuperVins || vHandle == 0L) return
        val c0 = (cam0IsoProvider?.invoke() ?: 0).coerceAtLeast(0)
        val c1 = (cam1IsoProvider?.invoke() ?: 0).coerceAtLeast(0)
        if (c0 != lastSentCam0Iso || c1 != lastSentCam1Iso) {
            lastSentCam0Iso = c0
            lastSentCam1Iso = c1
            runCatching { NativeLib.nativeVioSetCameraIso(vHandle, c0, c1) }
        }
    }

    /**
     * Inform native VIO CPU-cluster pinning whether Vulkan GPU laser offload is active.
     * On 4+ BIG-core SoCs (e.g. Fold5 cpu3..6), GPU offload lets VIO workers use the full BIG
     * cluster (`vio-backend`, `vio-stereo`, 3-worker `vio-lk`); in CPU laser mode VIO stays
     * isolated on `BIG_VIO` with at most 2 PyrLK workers.
     */
    fun setGpuLaserOffload(enabled: Boolean) {
        gpuLaserOffloadEnabled = enabled
        gpuLaserOffloadExplicit = true
        if (NativeLib.hasSuperVins) {
            runCatching { NativeLib.nativeSetGpuLaserOffload(enabled) }
        }
    }

    /** Apply SuperVINS IMU noise multipliers (ACC_N / GYR_N) and triangulated laser depth trust live. */
    fun applyImuAndLaserTrust(st: AppSettings) {
        // Compensate RaCo's UW FOV crop when Camera2 Logical Multi-Camera already hardware-crops
        // the UW sensor (e.g. Fold5 Logical 0 0.683x -> 0.58 / 0.683 = 0.85x) so we preserve the
        // intended physical FOV without double-cropping.
        val uwCropFracW = effectiveCropFractionW(uwStreamCrop).toFloat().coerceIn(0.25f, 1.0f)
        val nextCrop = (st.vioUwFovCrop / uwCropFracW).coerceIn(0.50f, 1.0f)
        if (kotlin.math.abs(uwFovCrop - nextCrop) > 1e-4f) {
            uwFovCrop = nextCrop
            if (stereoVioCamera != null) {
                Log.i(
                    TAG,
                    "Ultrawide VIO RaCo crop updated: %.2f (%.0f%% width; base=%.2f, halUwCrop=%.3f)"
                        .format(java.util.Locale.US, nextCrop, nextCrop * 100f, st.vioUwFovCrop, uwCropFracW),
                )
            }
        }
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) {
                val lt = st.vioLaserDepthTrust
                NativeLib.nativeVioSetImuAndLaserTrust(
                    h,
                    st.vioAccNoiseScale,
                    st.vioGyrNoiseScale,
                    lt.enabled,
                    lt.sigmaMinMm,
                    lt.sigmaRel,
                    lt.hostRel,
                    lt.cauchyDelta,
                )
                NativeLib.nativeVioSetStereoLkLevels(h, st.vioStereoLkLevels)
                NativeLib.nativeVioSetStereoEpiPx(h, st.vioStereoEpiPx)
            }
        } finally {
            rl.unlock()
        }
    }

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

    /** Dynamically update VIO keyframe capture spacing (unlimited KFs — zero upper cap). */
    fun setKeyframeSpacing(distMm: Float, angleDeg: Float, heartbeatSec: Float) {
        val d = distMm.coerceIn(AppSettings.MIN_KF_DIST_MM, AppSettings.MAX_KF_DIST_MM)
        val a = angleDeg.coerceIn(AppSettings.MIN_KF_ANGLE_DEG, AppSettings.MAX_KF_ANGLE_DEG)
        val hb = heartbeatSec.coerceIn(AppSettings.MIN_KF_HEARTBEAT_SEC, AppSettings.MAX_KF_HEARTBEAT_SEC)
        if (abs(kfDistMm - d) < 1e-3f && abs(kfAngleDeg - a) < 1e-3f && abs(kfHeartbeatSec - hb) < 1e-3f && vio != 0L) {
            return
        }
        kfDistMm = d
        kfAngleDeg = a
        kfHeartbeatSec = hb
        if (!NativeLib.hasSuperVins) return
        val rl = handleLock.readLock()
        rl.lock()
        try {
            runCatching { NativeLib.nativeVioSetKeyframeSpacing(vio, d, a, hb) }
        } finally {
            rl.unlock()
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

    /**
     * Export per-keyframe full 6-DoF SE(3) residual deltas `[ts, qw, qx, qy, qz, dtx, dty, dtz, ...]`
     * from the live solved pose graph (instant < 0.2 ms) for retroactive live drift removal.
     */
    fun exportPoseGraphDeltas6DoF(): DoubleArray? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            return runCatching { NativeLib.nativeVioGetPoseGraphDeltas6DoF(h) }.getOrNull()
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

    /**
     * Atomically snapshots all captured RaCo-C + XFeat keyframes & PoseGraph4DoF starting poses
     * into a standalone native handle (< 2 ms) so VIO can tear down immediately while 6-DoF
     * Global RaCo-C + LighterGlue Bundle Adjustment runs asynchronously on the export thread.
     * Caller MUST pass the returned non-zero handle to [solveGlobalVisualBaSnapshot] (or
     * [freeGlobalVisualBaSnapshot]) to avoid leaking native memory.
     */
    fun snapshotGlobalVisualBa(): Long {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return 0L
            return runCatching { NativeLib.nativeVioSnapshotGlobalBa(h) }.getOrDefault(0L)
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

    /**
     * Run headless SuperVINS replay sweep on the calling background thread against a recorded
     * ~30 cm ChArUco ground-truth travel `[gtTs]` / `[gtXyz]` to find the optimal ACC_N scale.
     */
    fun runImuTrustAutoTune(
        gtTs: DoubleArray,
        gtXyz: DoubleArray,
        curAccScale: Float,
        curGyrScale: Float,
    ): ImuTrustCalibration.TuneResult? {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h == 0L) return null
            val out = DoubleArray(22)
            val ok = NativeLib.nativeVioImuTrustTuneRun(
                h,
                gtTs,
                gtXyz,
                curAccScale.toDouble(),
                curGyrScale.toDouble(),
                out,
            )
            return if (ok) ImuTrustCalibration.TuneResult.fromNative(out) else null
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
    private val stableKpOverlayBuf = FloatArray(600)
    /** SuperPoint features submitted this frame (always updated, overlay or not). */
    @Volatile var lastFeatureCount = 0
    /** Active user adjustable viewfinder ROI in canonical 640x480 VIO cam0 pixels `[x0, y0, x1, y1]`, or null when off. */
    @Volatile var activeUserTrackRoi640: FloatArray? = null
        private set
    /** Submitted/tracked keypoints inside the active 3D Scan Box gate (or legacy ROI) on the latest VIO frame. */
    @Volatile var userTrackRoiInCount = 0
        private set
    /** Total submitted/tracked keypoints on the latest VIO frame (paired with [userTrackRoiInCount]). */
    @Volatile var userTrackRoiTotalCount = 0
        private set
    /** Tracks demoted from on-object status because their true 3D depth sits outside the 3D Scan Box. */
    @Volatile var object3DGateDemoted = 0
        private set
    /** True while the 3D Scan Box point gate is actively filtering VIO features in 3D. */
    @Volatile var object3DGateActive = false
        private set
    private val objGateStatsBuf = IntArray(4)
    private var cachedUwIntrinsicsForRoi: IntrinsicsGuess? = null
    private var cachedUwIntrinsicsLoaded = false

    /**
     * Maps the user's adjustable viewfinder square from normalized Wide sensor coordinates
     * `[nx0..nx1, ny0..ny1]` into canonical 640x480 VIO cam0 coordinates and publishes the
     * tracking quota to both RaCo/SuperVINS and XFeat native layers.
     */
    fun setUserTrackRoiWideNorm(
        nx0: Float,
        ny0: Float,
        nx1: Float,
        ny1: Float,
        wideGuess: IntrinsicsGuess?,
        quotaFrac: Float = DEFAULT_USER_TRACK_ROI_QUOTA,
        active: Boolean = true,
        refDepthM: Double = 0.35,
    ) {
        if (!active) {
            activeUserTrackRoi640 = null
            userTrackRoiInCount = 0
            if (NativeLib.hasSuperVins) {
                NativeLib.nativeVioSetUserTrackRoi(0f, 0f, 0f, 0f, quotaFrac, false)
            }
            return
        }
        val ov = stereoVioCamera
        val uwCal = if (ov != null) {
            if (!cachedUwIntrinsicsLoaded) {
                cachedUwIntrinsicsLoaded = true
                cachedUwIntrinsicsForRoi = loadCalibratedUwIntrinsics(ctx.filesDir, ov.uwCameraId)
            }
            cachedUwIntrinsicsForRoi
        } else null
        val rect = mapWideNormRectToVio640(
            nx0 = nx0,
            ny0 = ny0,
            nx1 = nx1,
            ny1 = ny1,
            wideGuess = wideGuess,
            stereoVioCamera = ov,
            calibratedUwIntrinsics = uwCal,
            refDepthM = refDepthM,
            uwFallbackCrop = uwFovCrop,
        )
        activeUserTrackRoi640 = rect
        if (NativeLib.hasSuperVins) {
            NativeLib.nativeVioSetUserTrackRoi(rect[0], rect[1], rect[2], rect[3], quotaFrac, true)
        }
    }
    /** Packed [count, kp.xy..., desc...] for the last SuperPoint/RaCo frame. */
    @Volatile var lastFeaturePacked: FloatArray? = null
    /** Optional packed [sxx, sxy, syy, ...] 2x2 covariances (640x480 px^2) when RaCo produced [lastFeaturePacked]. */
    @Volatile var lastFeatureCovs: FloatArray? = null
    /** Sensor timestamp (ns) of [lastFeaturePacked]. */
    @Volatile var lastFeatureTimestampNs: Long = 0L
    /** Active detector mode (defaults to pure 60 fps XFeat + LighterGlue + PoseLib; switches to RaCo-C during Board-Free Laser Calibration). */
    @Volatile var detectorMode: VioDetectorMode = DEFAULT_DETECTOR_MODE
    @Volatile private var calibrationRaCoActive: Boolean = false
    private val racoInitInFlight = AtomicBoolean(false)

    /**
     * Switches RaCo-C (`RACO_COV`) ON during Board-Free Laser Calibration and OFF (`XFEAT`, pure
     * 60 fps NPU `XFeat + LighterGlue + PoseLib` with zero interleaved KLT) during live VIO / laser capture.
     */
    fun setCalibrationRaCoActive(active: Boolean) {
        if (calibrationRaCoActive == active) {
            val want = if (active) CALIBRATION_DETECTOR_MODE else DEFAULT_DETECTOR_MODE
            if (!active || detectorMode == want) return
        }
        calibrationRaCoActive = active
        if (active) {
            detectorMode = CALIBRATION_DETECTOR_MODE
            lastDetectorTag = CALIBRATION_DETECTOR_MODE.shortLabel
            ensureRaCoCovReadyForCalibration()
        } else {
            detectorMode = DEFAULT_DETECTOR_MODE
            lastDetectorTag = DEFAULT_DETECTOR_MODE.shortLabel
            readyAsyncNpu.set(null)
            kltStreakSinceNpu = 0
        }
    }

    private fun ensureRaCoCovReadyForCalibration() {
        if (!NativeLib.hasSuperVins) return
        val racoMode = CALIBRATION_DETECTOR_MODE
        val racoAsset = racoMode.assetName ?: "raco.tflite"
        if (NativeLib.nativeRaCoVariantReady(racoMode.racoVariant)) {
            val backend = NativeLib.nativeRaCoVariantBackend(racoMode.racoVariant)
            if (backend.startsWith("CPU") && detectorMode == racoMode) {
                detectorMode = VioDetectorMode.XFEAT
                lastDetectorTag = VioDetectorMode.XFEAT.shortLabel
            }
            return
        }
        if (!racoInitInFlight.compareAndSet(false, true)) return
        val appCtx = ctx.applicationContext ?: ctx
        val cacheDir = File(appCtx.filesDir, "qnn-cache")
        val hasWarmCache = cacheDir.isDirectory &&
            (cacheDir.listFiles()?.any { it.name.contains(RACO_COV_CACHE_TOKEN) && it.length() > 1024L } == true)
        val initRaCoCov = Runnable {
            try {
                val modelFile = AssetCopy.ensure(appCtx, racoAsset, File(appCtx.filesDir, "$RACO_DISK_PREFIX$racoAsset"))
                val rc = NativeLib.nativeRaCoInitVariant(
                    racoMode.racoVariant,
                    appCtx.applicationInfo.nativeLibraryDir,
                    modelFile.absolutePath,
                )
                val backend = if (rc == 0) NativeLib.nativeRaCoVariantBackend(racoMode.racoVariant) else "ERR($rc)"
                if (rc == 0 && backend.startsWith("CPU")) {
                    if (detectorMode == racoMode) {
                        detectorMode = VioDetectorMode.XFEAT
                        lastDetectorTag = VioDetectorMode.XFEAT.shortLabel
                    }
                    Log.w(TAG, "RaCo-C fell back to $backend (no NPU); using XFeat for VIO")
                } else {
                    Log.i(TAG, "RaCo-C ready for calibration rc=$rc backend=$backend (warmCache=$hasWarmCache)")
                }
            } catch (t: Throwable) {
                Log.w(TAG, "RaCo-C calibration init failed; XFeat fallback active", t)
            } finally {
                racoInitInFlight.set(false)
            }
        }
        if (hasWarmCache && Thread.currentThread() !== android.os.Looper.getMainLooper()?.thread) {
            initRaCoCov.run()
        } else {
            Thread({
                if (NativeLib.hasSuperVins) runCatching { NativeLib.nativeUnpinCurrentThread("vio-raco-init") }
                initRaCoCov.run()
            }, "vio-raco-init").start()
        }
    }
    @Volatile private var vioMaxFeatures: Int = DEFAULT_VIO_MAX_FEATURES
    @Volatile private var vioMaxTracks: Int = DEFAULT_VIO_MAX_TRACKS
    @Volatile var lastRaCoInferMs = 0.0
    @Volatile var lastRaCoPostMs = 0.0
    @Volatile var lastDescMs = 0.0
    @Volatile var lastDetectorTag = DEFAULT_DETECTOR_MODE.shortLabel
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
    private class LaserMaskSnapshot(val px: FloatArray, val w: Int, val h: Int)
    @Volatile private var laserMaskSnap = LaserMaskSnapshot(FloatArray(0), 0, 0)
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
        if (!gpuLaserOffloadExplicit) {
            val stPre = runCatching { AppSettings.load(ctx) }.getOrNull()
            if (stPre != null) {
                gpuLaserOffloadEnabled = stPre.laserGpuAccel
            }
        }
        if (NativeLib.hasSuperVins) {
            runCatching { NativeLib.nativeSetGpuLaserOffload(gpuLaserOffloadEnabled) }
        }
        vio = NativeLib.nativeVioCreate(dir.absolutePath)
        if (vio == 0L) {
            Log.e(TAG, "SuperVINS create failed (config/parse error) - marker-free pose disabled")
            return
        }
        val zuptCfg = ZuptCalibration.load(ctx.filesDir)
        applyZuptConfig(zuptCfg)
        Log.i(TAG, "ZUPT loaded: ${zuptCfg.summary()}")
        runCatching { applyImuAndLaserTrust(AppSettings.load(ctx)) }
        configureOdometerNoiseFloor(dir)
        val appCtxOffline = ctx.applicationContext ?: ctx
        appCtxRef = appCtxOffline
        // Stage offline unquantized FP16 RaCo + ALIKED + LightGlue+ model files lazily on a
        // low-priority background thread (pure file copy + path config; never invokes QNN setenv
        // concurrently with live SpTflite/LgTflite delegate creation below!).
        Thread({
            if (NativeLib.hasSuperVins) runCatching { NativeLib.nativeUnpinCurrentThread("vio-offline-fp16-stage") }
            ensureOfflineFp16ModelsConfigured(appCtxOffline)
        }, "vio-offline-fp16-stage").start()
        // Load XFeat (64-D descriptors, 640x480 grayscale) on QNN HTP NPU.
        var spHandle = 0L
        try {
            val model = AssetCopy.ensure(ctx, "xfeat.tflite", File(ctx.filesDir, "xfeat.tflite"))
            val h = SpTflite.create(ctx.applicationInfo.nativeLibraryDir, model.absolutePath, 0.0, 0.0, 0.0, 0.0)
            if (h != 0L && !(h >= -4L && h <= -1L)) {
                spHandle = h
                Log.i(TAG, "XFeat model: xfeat.tflite (" + model.length() + " bytes)")
                try {
                    val descModel = AssetCopy.ensure(
                        ctx,
                        "xfeat_desc.tflite",
                        File(ctx.filesDir, "v1_w8a16_xfeat_desc.tflite"),
                    )
                    val drc = SpTflite.initDescOnly(
                        spHandle,
                        ctx.applicationInfo.nativeLibraryDir,
                        descModel.absolutePath,
                    )
                    Log.i(TAG, "XFeat descriptor-only model init rc=$drc (" + descModel.length() + " bytes)")
                } catch (e: Exception) {
                    Log.w(TAG, "XFeat descriptor-only init failed; using full xfeat.tflite", e)
                }
            } else {
                Log.w(TAG, "XFeat model create failed (" + h + ")")
            }
        } catch (e: Exception) {
            Log.w(TAG, "XFeat model copy/init failed", e)
        }
        sp = spHandle
        // Extract top 200 XFeat/RaCo keypoints to feed LighterGlue (matches CERES_MAX_FEATURES=200).
        vioMaxFeatures = DEFAULT_VIO_MAX_FEATURES
        vioMaxTracks = DEFAULT_VIO_MAX_TRACKS
        SpTflite.setFeatureCap(vioMaxFeatures)
        // Handles are native pointers (Android tags the top byte, so they can look negative);
        // only 0 and the create error codes -1..-4 mean failure.
        if (sp == 0L || (sp >= -4L && sp <= -1L)) {
            Log.e(TAG, "XFeat engine create failed (" + sp + ") - marker-free pose disabled")
            sp = 0L
        }
        // Only initialize RaCo-C on QNN-HTP when Board-Free Laser Calibration explicitly requested RACO_COV;
        // live VIO / laser capture runs pure 60 fps XFeat + LighterGlue + PoseLib without loading RaCo.
        if (NativeLib.hasSuperVins && detectorMode == VioDetectorMode.RACO_COV) {
            ensureRaCoCovReadyForCalibration()
        }
        // Single shared XFeat LighterGlue NPU matcher (W8A16 HTP ~6.7 ms/pair, shared by VIO,
        // loop closure, Pre-Scan/Global BA, PersistentVioMap relock, and 2-World SplatLock).
        try {
            val flag = File(ctx.filesDir, "lightglue.txt")
            val on = !flag.exists() || flag.readText().trim() != "0"
            if (on) {
                val qnn = LoopMatcher.init(ctx)
                NativeLib.nativeVioSetLightGlue(if (qnn) 1 else 0)
                Log.i(TAG, "LighterGlue (single NPU instance) enabled=$qnn")
            } else {
                NativeLib.nativeVioSetLightGlue(0)
                Log.i(TAG, "LighterGlue disabled by settings")
            }
        } catch (e: Exception) {
            NativeLib.nativeVioSetLightGlue(0)
            Log.w(TAG, "LighterGlue init failed", e)
        }
        // Universal VIO Virtual-Anchor Loop Closure: shares the single NPU LighterGlue above
        // (only initializes it asynchronously if VIO LighterGlue was explicitly disabled).
        val stInit = runCatching { AppSettings.load(ctx) }.getOrNull()
        val loopOn = stInit?.vioLoopClosure ?: true
        loopClosureEnabled = loopOn
        val vHandleInit = vio
        if (vHandleInit != 0L) {
            runCatching { NativeLib.nativeVioSetLoopClosure(vHandleInit, loopOn) }
            runCatching { NativeLib.nativeVioSetKeyframeSpacing(vHandleInit, kfDistMm, kfAngleDeg, kfHeartbeatSec) }
        }
        if (loopOn && !LoopMatcher.isReady()) {
            val appCtx = ctx.applicationContext ?: ctx
            Thread({
                if (NativeLib.hasSuperVins) runCatching { NativeLib.nativeUnpinCurrentThread("vio-loop-lg-init") }
                val ok = runCatching { LoopMatcher.init(appCtx) }.getOrDefault(false)
                Log.i(TAG, "Universal VIO LighterGlue async init ready=$ok")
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
                var mt = DEFAULT_VIO_MAX_TRACKS
                var md = 5.0f
                var mf = DEFAULT_VIO_MAX_FEATURES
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
                mt = mt.coerceIn(20, 200)
                mf = mf.coerceIn(40, 200)
                vioMaxTracks = mt
                vioMaxFeatures = mf
                NativeLib.nativeVioSetCaps(mt, md)
                SpTflite.setFeatureCap(mf)
                NativeLib.nativeVioSetReacq(rq)
                NativeLib.nativeVioSetLightGlueThreshold(lt, 0.20f)
                Log.i(TAG, "SuperVINS tuning: tracks=" + mt + " min_dist=" + md + " features=" + mf + " reacq=" + rq + " lg=" + lt)
            }
        } catch (e: Exception) {
            Log.w(TAG, "flood.txt read failed", e)
        }
        // Dedicated visual VIO thread (RaCo-C + XFeatDesc + LighterGlue + Ceres) so 60 Hz camera capture never stalls.
        val tVis = android.os.HandlerThread("vio-vis", android.os.Process.THREAD_PRIORITY_DISPLAY).apply { start() }
        visualThread = tVis
        val visHandler = android.os.Handler(tVis.looper)
        visualHandler = visHandler
        if (NativeLib.hasSuperVins) {
            runCatching { NativeLib.nativeAdpfSetTargetHz(targetVioHz) }
            visHandler.post { runCatching { NativeLib.nativePinCurrentThreadToPrime("vio-vis") } }
        }
        // Dedicated Hexagon HTP feature worker (`RaCo-C` + `XFeatDesc`) pinned across
        // `BIG_VIO_PRIME` (`{5,6,7}`, nice -3) — never `LITTLE` A510 cores where 1920x1440 YUV prep
        // stretches to 34 ms — so Cortex-X3 PRIME (`{7}`) executes 2.5 ms RaCo prep/post during
        // `vio-vis` (nice -8) idle gaps without starving behind `vio-st-match`/`vio-lk` on `{5,6}`.
        val tNpu = android.os.HandlerThread("vio-npu", android.os.Process.THREAD_PRIORITY_DEFAULT).apply { start() }
        npuThread = tNpu
        val nHandler = android.os.Handler(tNpu.looper)
        npuHandler = nHandler
        if (NativeLib.hasSuperVins) {
            nHandler.post { runCatching { NativeLib.nativePinCurrentThreadToBigVioPrime("vio-npu", -3) } }
        }
        val cam1Exec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread({
                // Pin lightweight startup cam1 prep onto LITTLE ({0,1,2}, nice 0) above `vio-loop` (+4)
                // so it never steals cycles from BIG_VIO or PRIME.
                if (NativeLib.hasSuperVins) {
                    runCatching { NativeLib.nativePinCurrentThreadToLittle("vio-cam1-ds", 0) }
                }
                r.run()
            }, "vio-cam1-ds").apply { isDaemon = true }
        }
        cam1DownsampleExec = cam1Exec
        visualBusy.set(false)
        npuBusy.set(false)
        readyAsyncNpu.set(null)
        synchronized(visualDispatchLock) { pendingStereoPair = null }
        pendingRescueCount = 0
        lastVisualDispatchTs = -1.0
        lastNpuDetectTsSec = -1.0
        lastAsyncNpuLaunchTsSec = -1.0
        kltStreakSinceNpu = 0
        lastSyncedTotalTracks = 0
        npuFrameCount = 0
        kltInterleavedCount = 0
        hzWinStartSec = -1.0
        hzWinFrames = 0
        measuredVisualHz = 0.0
        lastSentCam0Iso = -1
        lastSentCam1Iso = -1
        // Dedicated high-priority 480 Hz IMU thread (~20 us/event): pin across DRAIN_IO
        // (LITTLE + BIG_VIO) at nice -4 so 200+ ms loop-closure / recording bursts on LITTLE never delay IMU.
        val tImu = android.os.HandlerThread("vio-imu", android.os.Process.THREAD_PRIORITY_URGENT_AUDIO).apply { start() }
        imuThread = tImu
        val imuHandler = android.os.Handler(tImu.looper)
        if (NativeLib.hasSuperVins) {
            imuHandler.post { runCatching { NativeLib.nativePinCurrentThreadToDrainIo("vio-imu", -4) } }
        }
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
                if (haveAccel && evTs <= accelTs) {
                    imuRejected++
                    return
                }
                if (haveAccel) {
                    accelPrev[0] = accel[0]; accelPrev[1] = accel[1]; accelPrev[2] = accel[2]
                    accelPrevTs = accelTs
                }
                accelTs = evTs
                accel[0] = event.values[0]
                accel[1] = event.values[1]
                accel[2] = event.values[2]
                haveAccel = true
                accelRingTs[accelRingHead] = evTs
                accelRingX[accelRingHead] = accel[0]
                accelRingY[accelRingHead] = accel[1]
                accelRingZ[accelRingHead] = accel[2]
                accelRingHead = (accelRingHead + 1) and 31
                if (accelRingCount < 32) accelRingCount++
                val vHandle = vio
                if (vHandle != 0L && gyroQueueCount > 0) {
                    flushBracketedGyrosLocked(vHandle)
                }
                return
            }
            if (type != Sensor.TYPE_GYROSCOPE_UNCALIBRATED && type != Sensor.TYPE_GYROSCOPE) return
            imuGyroEvents++
            if (haveGyro && evTs <= gyroTs) {
                imuRejected++
                return
            }
            gyroTs = evTs
            gyro[0] = event.values[0]
            gyro[1] = event.values[1]
            gyro[2] = event.values[2]
            haveGyro = true
            if (gyroQueueCount == 32) {
                gyroQueueHead = (gyroQueueHead + 1) and 31
                gyroQueueCount--
                imuRejected++
            }
            val tail = (gyroQueueHead + gyroQueueCount) and 31
            gyroQueueTs[tail] = evTs
            gyroQueueX[tail] = gyro[0]
            gyroQueueY[tail] = gyro[1]
            gyroQueueZ[tail] = gyro[2]
            gyroQueueCount++
            val vHandle = vio
            if (vHandle != 0L && haveAccel) {
                flushBracketedGyrosLocked(vHandle)
            }
        }
    }

    /**
     * Flushes queued gyro events that are bracketed by the 32-slot accel ring using exact
     * linear interpolation `alpha in [0, 1]` (zero 1.5x extrapolation, zero HAL micro-batch
     * mispairing, and 25 ms max accel staleness guard). Must be called under [imuLock].
     */
    private fun flushBracketedGyrosLocked(vHandle: Long) {
        if (accelRingCount <= 0) return
        val aOldestIdx = (accelRingHead - accelRingCount + 32) and 31
        val aNewestIdx = (accelRingHead - 1 + 32) and 31
        val aFirstTs = accelRingTs[aOldestIdx]
        val aLastTs = accelRingTs[aNewestIdx]
        while (gyroQueueCount > 0) {
            val gIdx = gyroQueueHead
            val ts = gyroQueueTs[gIdx]
            if (!(ts > lastImuTs)) {
                gyroQueueHead = (gyroQueueHead + 1) and 31
                gyroQueueCount--
                imuRejected++
                continue
            }
            if (ts > aLastTs) {
                val lead = ts - aLastTs
                // Wait for matching accel HAL micro-batch before emitting, up to 15 ms / 24 queued gyros.
                if (gyroQueueCount < 24 && lead < 0.015) break
                // Drop gyro if accel stalled > 25 ms instead of feeding stale acceleration forever.
                if (lead > 0.025) {
                    gyroQueueHead = (gyroQueueHead + 1) and 31
                    gyroQueueCount--
                    imuRejected++
                    continue
                }
                interpAccel[0] = accelRingX[aNewestIdx]
                interpAccel[1] = accelRingY[aNewestIdx]
                interpAccel[2] = accelRingZ[aNewestIdx]
            } else if (ts < aFirstTs) {
                if ((aFirstTs - ts) > 0.025) {
                    gyroQueueHead = (gyroQueueHead + 1) and 31
                    gyroQueueCount--
                    imuRejected++
                    continue
                }
                interpAccel[0] = accelRingX[aOldestIdx]
                interpAccel[1] = accelRingY[aOldestIdx]
                interpAccel[2] = accelRingZ[aOldestIdx]
            } else {
                // Find bracketing accel samples [i0, i1] with accelRingTs[i0] <= ts <= accelRingTs[i1].
                var prevIdx = aOldestIdx
                var curIdx = aOldestIdx
                for (k in 1 until accelRingCount) {
                    val idx = (aOldestIdx + k) and 31
                    curIdx = idx
                    if (accelRingTs[idx] >= ts) break
                    prevIdx = idx
                }
                val t0 = accelRingTs[prevIdx]
                val t1 = accelRingTs[curIdx]
                val span = t1 - t0
                if (span > 1e-6 && span < 0.05) {
                    val alpha = ((ts - t0) / span).coerceIn(0.0, 1.0).toFloat()
                    interpAccel[0] = accelRingX[prevIdx] + (accelRingX[curIdx] - accelRingX[prevIdx]) * alpha
                    interpAccel[1] = accelRingY[prevIdx] + (accelRingY[curIdx] - accelRingY[prevIdx]) * alpha
                    interpAccel[2] = accelRingZ[prevIdx] + (accelRingZ[curIdx] - accelRingZ[prevIdx]) * alpha
                } else {
                    interpAccel[0] = accelRingX[curIdx]
                    interpAccel[1] = accelRingY[curIdx]
                    interpAccel[2] = accelRingZ[curIdx]
                }
            }
            val gx = gyroQueueX[gIdx]
            val gy = gyroQueueY[gIdx]
            val gz = gyroQueueZ[gIdx]
            gyroQueueHead = (gyroQueueHead + 1) and 31
            gyroQueueCount--

            lastAccelNorm = Math.sqrt(
                (interpAccel[0] * interpAccel[0] + interpAccel[1] * interpAccel[1] + interpAccel[2] * interpAccel[2]).toDouble()
            )
            imuFed++
            val aStale = Math.abs(ts - aLastTs)
            accelStaleSum += aStale
            if (aStale > staleMax) staleMax = aStale
            if (lastFedTs > 0.0) feedDtSum += (ts - lastFedTs)
            lastFedTs = ts
            statSamples++
            val gw = Math.sqrt((gx * gx + gy * gy + gz * gz).toDouble())
            gyroSum += gw
            if (gw > gyroMax) gyroMax = gw
            val rl = handleLock.readLock()
            rl.lock()
            try {
                val h = vio
                if (h != 0L) {
                    NativeLib.nativeVioFeedImu(h, interpAccel[0], interpAccel[1], interpAccel[2], gx, gy, gz, ts)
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
        return last < 0.0 || (timestampSec - last) >= minVisualDtForHz(targetVioHz)
    }

    /**
     * True when VIO is active and [timestampNs] is at or past the target VIO cadence gate, ignoring
     * whether `vio-vis` is still finishing the previous frame. Allows Wide stereo caching and the
     * 1-slot fresh pending handoff so near-misses rescue cleanly without frame-skip jitter.
     */
    fun isWithinVisualCadence(timestampNs: Long): Boolean {
        if (!tracking || vio == 0L || sp == 0L || visualHandler == null) return false
        val timestampSec = timestampNs * 1e-9
        val last = lastVisualDispatchTs
        return last < 0.0 || (timestampSec - last) >= minVisualDtForHz(targetVioHz)
    }

    /**
     * Lock-free (~10 ns) check telling 60 Hz `es-uw-drain` whether [timestampNs] can run RGB `RaCo`.
     * Pure-luma interleaved KLT frames and cadence-skipped frames skip copying 1.38 MB of U+V chroma.
     */
    fun needsUwChromaForFrame(timestampNs: Long): Boolean {
        if (!tracking || vio == 0L || sp == 0L || visualHandler == null) return false
        if (detectorMode == VioDetectorMode.XFEAT) return false
        if (!isWithinVisualCadence(timestampNs)) return false
        return needsChromaForCurrentState(timestampNs * 1e-9)
    }

    private fun needsChromaForCurrentState(timestampSec: Double): Boolean {
        if (detectorMode == VioDetectorMode.XFEAT) return false
        if (!initialized || targetVioHz < 24) return true
        if (lastSyncedTotalTracks < minTracksFor60HzKlt(vioMaxTracks)) return true
        val lastNpu = lastNpuDetectTsSec
        val maxGapSec = maxNpuRefreshGapSecForHz(targetVioHz)
        if (lastNpu < 0.0 || (timestampSec - lastNpu) > maxGapSec * 0.72) return true
        return !npuBusy.get() && readyAsyncNpu.get() == null
    }

    private class DetectedFeatureBatch(
        val detTimestampNs: Long,
        val detTimestampSec: Double,
        val kp: FloatArray,
        val desc: FloatArray,
        val cov: FloatArray?,
        val rawPacked: FloatArray,
        val rawCovs: FloatArray?,
        val rawDetN: Int,
        val nKeep: Int,
        val detectorTag: String,
        val racoInferMs: Double,
        val racoPostMs: Double,
        val descMs: Double,
        val featMs: Double,
        val maskMs: Double,
    )

    private val readyAsyncNpu = java.util.concurrent.atomic.AtomicReference<DetectedFeatureBatch?>(null)
    // Private buffers owned exclusively by `vio-npu` while `npuBusy == true` (zero aliasing with `vio-vis`).
    private var npuYPool = ByteArray(0)
    private var npuUPool = ByteArray(0)
    private var npuVPool = ByteArray(0)
    private val npuGrayHiPool = ByteArray(stereoPyrW * stereoPyrH)
    private val npuGray640Pool = ByteArray(GW * GH)

    private class PendingStereoFrame(
        val y0Bytes: ByteArray, val y0Stride: Int, val w0: Int, val h0: Int,
        val y1Bytes: ByteArray?, val y1Stride: Int, val w1: Int, val h1: Int,
        val timestampNs: Long, val timestampSec: Double,
        val cam1DtSec: Double, val cam0FocusDiopters: Float, val cam1FocusDiopters: Float,
        val cam0ReadoutSec: Double, val cam1ReadoutSec: Double,
        val u0Bytes: ByteArray?, val v0Bytes: ByteArray?,
        val uv0Stride: Int, val uv0PixStride: Int,
        val enqueuedNano: Long,
    )

    private val visualDispatchLock = Any()
    private var pendingStereoPair: PendingStereoFrame? = null
    @Volatile private var pendingRescueCount: Int = 0

    // Double-buffered stereo pair plane pools (slot 0 = active in-flight, slot 1 = pending standby)
    // so 60 Hz Camera2 ring wraps can NEVER overwrite y0/y1/u0/v0 mid-RaCo or SplatLock submission.
    private class PairPlaneSlot {
        var y0 = ByteArray(0)
        var y1 = ByteArray(0)
        var y1Full = ByteArray(0)
        var u0 = ByteArray(0)
        var v0 = ByteArray(0)
    }
    private val pairSlots = arrayOf(PairPlaneSlot(), PairPlaneSlot())
    private var activePairSlot = 0

    // Reusable buffers owned exclusively by the single in-flight visual frame while `visualBusy == true`.
    private var vioY0Pool = ByteArray(0)
    private var vioU0Pool = ByteArray(0)
    private var vioV0Pool = ByteArray(0)
    private val vioGray0Pool = ByteArray(GW * GH)
    private val vioGray0HiPool = ByteArray(stereoPyrW * stereoPyrH)
    private val vioGray1HiPool = ByteArray(stereoPyrW * stereoPyrH)

    /**
     * Dispatches the current Camera2 Y-plane onto `vio-vis` (~12–26 Hz) AFTER laser detection
     * has updated `setLaserPixels` / `setLaserLineFromPixels` for this exact frame (eliminating
     * the 1-frame laser-mask lag during handheld motion).
     */
    fun dispatchVisualFrame(
        yBuf: ByteBuffer, yStride: Int,
        width: Int, height: Int, timestampNs: Long,
        uBuf: ByteBuffer? = null, vBuf: ByteBuffer? = null,
        uvStride: Int = 0, uvPixStride: Int = 0,
        cam0ReadoutSec: Double = 0.0,
        cam0FocusDiopters: Float = Float.NaN,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val vh = visualHandler ?: return
        val minDt = minVisualDtForHz(targetVioHz)
        val acquired = synchronized(visualDispatchLock) {
            if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= minDt) &&
                visualBusy.compareAndSet(false, true)
            ) {
                pendingStereoPair = null
                lastVisualDispatchTs = timestampSec
                true
            } else {
                false
            }
        }
        if (acquired) {
            val needUv = detectorMode != VioDetectorMode.XFEAT &&
                uBuf != null && vBuf != null && uvStride > 0 && uvPixStride > 0
            val downsampledY = !needUv && (width > stereoPyrW || height > stereoPyrH) && yBuf.isDirect && NativeLib.hasSuperVins && run {
                val needBytes = stereoPyrW * stereoPyrH
                if (vioY0Pool.size != needBytes) vioY0Pool = ByteArray(needBytes)
                NativeLib.nativeDownsampleGrayBuffer(yBuf, yStride, width, height, vioY0Pool, stereoPyrW, stereoPyrH)
            }
            val dispatchW: Int
            val dispatchH: Int
            val dispatchStride: Int
            if (downsampledY) {
                dispatchW = stereoPyrW
                dispatchH = stereoPyrH
                dispatchStride = stereoPyrW
            } else {
                val yDup = yBuf.duplicate().also { it.rewind() }
                val n = yDup.remaining()
                if (vioY0Pool.size != n) vioY0Pool = ByteArray(n)
                yDup.get(vioY0Pool)
                dispatchW = width
                dispatchH = height
                dispatchStride = yStride
            }
            val yBytes = vioY0Pool
            val copyU: ByteArray?
            val copyV: ByteArray?
            if (needUv && uBuf != null && vBuf != null) {
                val uDup = uBuf.duplicate().also { it.rewind() }
                val vDup = vBuf.duplicate().also { it.rewind() }
                val un = uDup.remaining()
                val vn = vDup.remaining()
                if (vioU0Pool.size != un) vioU0Pool = ByteArray(un)
                if (vioV0Pool.size != vn) vioV0Pool = ByteArray(vn)
                uDup.get(vioU0Pool)
                vDup.get(vioV0Pool)
                copyU = vioU0Pool
                copyV = vioV0Pool
            } else {
                copyU = null
                copyV = null
            }
            val posted = vh.post {
                try {
                    runVisualFrame(
                        yBytes, dispatchStride, dispatchW, dispatchH, null, 0, 0, 0, timestampNs, timestampSec,
                        cam0FocusDiopters = cam0FocusDiopters,
                        cam0ReadoutSec = cam0ReadoutSec,
                        u0 = copyU, v0 = copyV, uv0Stride = uvStride, uv0PixStride = uvPixStride,
                    )
                } catch (t: Throwable) {
                    Log.w(TAG, "async VIO visual frame failed", t)
                } finally {
                    visualBusy.set(false)
                }
            }
            if (!posted) visualBusy.set(false)
        }
    }

    /** Same as [dispatchVisualFrame], accepting an already-copied Y byte array (and optional U/V planes for RGB RaCo). */
    fun dispatchVisualFrameBytes(
        yBytes: ByteArray, yStride: Int,
        width: Int, height: Int, timestampNs: Long,
        uBytes: ByteArray? = null, vBytes: ByteArray? = null,
        uvStride: Int = 0, uvPixStride: Int = 0,
        cam0ReadoutSec: Double = 0.0,
        cam0FocusDiopters: Float = Float.NaN,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val vh = visualHandler ?: return
        val minDt = minVisualDtForHz(targetVioHz)
        val acquired = synchronized(visualDispatchLock) {
            if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= minDt) &&
                visualBusy.compareAndSet(false, true)
            ) {
                pendingStereoPair = null
                lastVisualDispatchTs = timestampSec
                true
            } else {
                false
            }
        }
        if (acquired) {
            if (vioY0Pool.size != yBytes.size) vioY0Pool = ByteArray(yBytes.size)
            System.arraycopy(yBytes, 0, vioY0Pool, 0, yBytes.size)
            val copy = vioY0Pool
            val copyU: ByteArray?
            val copyV: ByteArray?
            if (detectorMode != VioDetectorMode.XFEAT &&
                uBytes != null && vBytes != null && uvStride > 0 && uvPixStride > 0
            ) {
                if (vioU0Pool.size != uBytes.size) vioU0Pool = ByteArray(uBytes.size)
                if (vioV0Pool.size != vBytes.size) vioV0Pool = ByteArray(vBytes.size)
                System.arraycopy(uBytes, 0, vioU0Pool, 0, uBytes.size)
                System.arraycopy(vBytes, 0, vioV0Pool, 0, vBytes.size)
                copyU = vioU0Pool
                copyV = vioV0Pool
            } else {
                copyU = null
                copyV = null
            }
            val posted = vh.post {
                try {
                    runVisualFrame(
                        copy, yStride, width, height, null, 0, 0, 0, timestampNs, timestampSec,
                        cam0FocusDiopters = cam0FocusDiopters,
                        cam0ReadoutSec = cam0ReadoutSec,
                        u0 = copyU, v0 = copyV, uv0Stride = uvStride, uv0PixStride = uvPixStride,
                    )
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

    /** Fast lock-free (~5 ns) hint whether VIO is approaching a 5 cm / 10 deg keyframe snapshot. */
    fun isNearLoopSnapshot(): Boolean {
        val h = vio
        return tracking && h != 0L && NativeLib.hasSuperVins && NativeLib.nativeVioIsNearLoopSnapshot(h)
    }

    /**
     * Dispatches a synchronized stereo `(cam0, cam1)` grayscale pair onto `vio-vis` (~12–26 Hz)
     * for true paired-image 960x720 Stereo + IMU SuperVINS (`STEREO=1, NUM_OF_CAM=2`).
     */
    fun dispatchVisualFramePair(
        y0Bytes: ByteArray, y0Stride: Int, w0: Int, h0: Int,
        y1Bytes: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
        timestampNs: Long,
        cam1TimestampNs: Long = timestampNs,
        cam1FocusDiopters: Float = Float.NaN,
        u0Bytes: ByteArray? = null, v0Bytes: ByteArray? = null,
        uv0Stride: Int = 0, uv0PixStride: Int = 0,
        cam0ReadoutSec: Double = 0.0,
        cam1ReadoutSec: Double = 0.0,
        cam0FocusDiopters: Float = Float.NaN,
    ) {
        if (!tracking || vio == 0L || sp == 0L) return
        val timestampSec = timestampNs * 1e-9
        val cam1DtSec = ((cam1TimestampNs - timestampNs) * 1e-9).coerceIn(-0.05, 0.05)
        val vh = visualHandler ?: return
        val needUv = needsChromaForCurrentState(timestampSec) &&
            u0Bytes != null && v0Bytes != null &&
            u0Bytes.isNotEmpty() && v0Bytes.isNotEmpty() &&
            uv0Stride > 0 && uv0PixStride > 0

        fun copyIntoSlot(slot: PairPlaneSlot): PendingStereoFrame {
            if (slot.y0.size != y0Bytes.size) slot.y0 = ByteArray(y0Bytes.size)
            System.arraycopy(y0Bytes, 0, slot.y0, 0, y0Bytes.size)
            val y1Copy = if (y1Bytes != null) {
                if (y1Bytes.size > stereoPyrW * stereoPyrH) {
                    if (slot.y1Full.size != y1Bytes.size) slot.y1Full = ByteArray(y1Bytes.size)
                    System.arraycopy(y1Bytes, 0, slot.y1Full, 0, y1Bytes.size)
                    slot.y1Full
                } else {
                    if (slot.y1.size != y1Bytes.size) slot.y1 = ByteArray(y1Bytes.size)
                    System.arraycopy(y1Bytes, 0, slot.y1, 0, y1Bytes.size)
                    slot.y1
                }
            } else null
            val u0Copy: ByteArray?
            val v0Copy: ByteArray?
            if (needUv && u0Bytes != null && v0Bytes != null) {
                if (slot.u0.size != u0Bytes.size) slot.u0 = ByteArray(u0Bytes.size)
                if (slot.v0.size != v0Bytes.size) slot.v0 = ByteArray(v0Bytes.size)
                System.arraycopy(u0Bytes, 0, slot.u0, 0, u0Bytes.size)
                System.arraycopy(v0Bytes, 0, slot.v0, 0, v0Bytes.size)
                u0Copy = slot.u0
                v0Copy = slot.v0
            } else {
                u0Copy = null
                v0Copy = null
            }
            return PendingStereoFrame(
                slot.y0, y0Stride, w0, h0, y1Copy, y1Stride, w1, h1,
                timestampNs, timestampSec, cam1DtSec, cam0FocusDiopters, cam1FocusDiopters,
                cam0ReadoutSec, cam1ReadoutSec,
                u0Copy, v0Copy, uv0Stride, uv0PixStride,
                enqueuedNano = System.nanoTime(),
            )
        }

        val minDt = minVisualDtForHz(targetVioHz)
        val immediateFrame: PendingStereoFrame? = synchronized(visualDispatchLock) {
            val last = lastVisualDispatchTs
            if (last >= 0.0 && (timestampSec - last) < minDt) {
                return
            }
            if (visualBusy.compareAndSet(false, true)) {
                pendingStereoPair = null
                lastVisualDispatchTs = timestampSec
                copyIntoSlot(pairSlots[activePairSlot])
            } else {
                // Copy into the standby slot (never touching activePairSlot owned by vio-vis)
                // so 60 Hz camera ring wraps cannot corrupt the rescued Tick-3 pair.
                val existing = pendingStereoPair
                if (existing == null || timestampSec > existing.timestampSec) {
                    pendingStereoPair = copyIntoSlot(pairSlots[1 - activePairSlot])
                }
                null
            }
        }
        if (immediateFrame != null) {
            val posted = vh.post { drainVisualPairLoop(immediateFrame) }
            if (!posted) {
                synchronized(visualDispatchLock) {
                    pendingStereoPair = null
                    visualBusy.set(false)
                }
            }
        }
    }

    private fun drainVisualPairLoop(first: PendingStereoFrame) {
        var cur: PendingStereoFrame? = first
        while (cur != null) {
            val f = cur
            try {
                runVisualFrame(
                    f.y0Bytes, f.y0Stride, f.w0, f.h0, f.y1Bytes, f.y1Stride, f.w1, f.h1,
                    f.timestampNs, f.timestampSec, f.cam1DtSec, f.cam1FocusDiopters,
                    cam0FocusDiopters = f.cam0FocusDiopters,
                    cam0ReadoutSec = f.cam0ReadoutSec, cam1ReadoutSec = f.cam1ReadoutSec,
                    u0 = f.u0Bytes, v0 = f.v0Bytes, uv0Stride = f.uv0Stride, uv0PixStride = f.uv0PixStride,
                )
            } catch (t: Throwable) {
                Log.w(TAG, "async VIO stereo visual frame failed", t)
            }
            cur = synchronized(visualDispatchLock) {
                val p = pendingStereoPair
                pendingStereoPair = null
                if (tracking && p != null && shouldRescuePendingPair(
                        lastDispatchSec = lastVisualDispatchTs,
                        pendingTsSec = p.timestampSec,
                        pendingAgeMs = (System.nanoTime() - p.enqueuedNano) * 1e-6,
                        targetHz = targetVioHz,
                    )
                ) {
                    // Standby slot becomes the new active slot owned exclusively by vio-vis.
                    activePairSlot = 1 - activePairSlot
                    lastVisualDispatchTs = p.timestampSec
                    pendingRescueCount++
                    p
                } else {
                    visualBusy.set(false)
                    null
                }
            }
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

    /**
     * Thread-safe feature detection + XFeatDesc sampling + laser/foreground masking.
     * Uses caller-private [gray640Scratch] and touches zero mutable [VioRunner] fields so it can run
     * either synchronously on `vio-vis` (startup / 30 Hz / reacquisition) or asynchronously on `vio-npu`.
     */
    private fun detectAndMaskFeatures(
        sHandle: Long,
        y: ByteArray, yStride: Int, width: Int, height: Int,
        gray0Hi: ByteArray,
        u0: ByteArray?, v0: ByteArray?, uv0Stride: Int, uv0PixStride: Int,
        timestampNs: Long, timestampSec: Double,
        gray640Scratch: ByteArray,
        clearNpuBusyOnExit: Boolean = true,
    ): DetectedFeatureBatch? {
        val tFeat0 = System.nanoTime()
        val mode = detectorMode
        val activeCrop = if (stereoVioCamera != null) uwFovCrop else 1.0f
        val xfeatStereoOverlap = if (stereoVioCamera != null) uwFovCrop.coerceAtLeast(0.62f) else 1.0f
        var feat: FloatArray? = null
        var covs: FloatArray? = null
        var directKp: FloatArray? = null
        var directDesc: FloatArray? = null
        var racoInferMs = 0.0
        var racoPostMs = 0.0
        var descSampleMs = 0.0
        var detTag = VioDetectorMode.XFEAT.shortLabel
        val uValid = u0?.takeIf { it.isNotEmpty() }
        val vValid = v0?.takeIf { it.isNotEmpty() }
        val uvStrideEff = if (uValid != null && vValid != null) uv0Stride else 0
        val uvPixStrideEff = if (uValid != null && vValid != null) uv0PixStride else 0
        var gray640Lazy: ByteArray? = null
        fun ensureGray640(): ByteArray {
            gray640Lazy?.let { return it }
            val g = if (NativeLib.hasSuperVins &&
                NativeLib.nativeDownsampleGray(gray0Hi, stereoPyrW, stereoPyrW, stereoPyrH, gray640Scratch, GW, GH)
            ) {
                gray640Scratch
            } else {
                bilinearDownsampleY(gray0Hi, stereoPyrW, stereoPyrW, stereoPyrH, GW, GH)
            }
            gray640Lazy = g
            return g
        }

        if (NativeLib.hasSuperVins) {
            NativeLib.nativeSetVioVisNpuBusy(true)
        }
        try {
            if (mode != VioDetectorMode.XFEAT &&
                NativeLib.hasSuperVins &&
                NativeLib.nativeRaCoVariantReady(mode.racoVariant)
            ) {
                val gray = ensureGray640()
                var extraKps: FloatArray? = null
                var extraCount = 0
                var descCached = false
                var tXfeatCandMs = 0.0
                val activeFeatureCap = vioMaxFeatures.coerceIn(40, 200)
                if (mode.needsXFeatCandidates) {
                    val tCand0 = System.nanoTime()
                    val candRaw = SpTflite.detectCandidates(sHandle, gray, (activeFeatureCap * 4).coerceIn(160, 800))
                    tXfeatCandMs = (System.nanoTime() - tCand0) / 1e6
                    if (candRaw != null && candRaw.isNotEmpty()) {
                        val cn = candRaw[0].toInt().coerceAtLeast(0)
                        if (cn > 0 && candRaw.size >= 1 + cn * 2) {
                            extraKps = candRaw.copyOfRange(1, 1 + cn * 2)
                            extraCount = cn
                            descCached = true
                        }
                    }
                }

                val racoRaw = NativeLib.nativeRaCoDetectVariantYuvCrop(
                    mode.racoVariant,
                    y, uValid, vValid, yStride, uvStrideEff, uvPixStrideEff, width, height, activeFeatureCap,
                    extraKps, extraCount, mode.mergeMode,
                    activeCrop,
                )
                if (racoRaw != null && racoRaw.size >= 4) {
                    val rn = racoRaw[0].toInt().coerceAtLeast(0)
                    racoInferMs = racoRaw[1].toDouble()
                    racoPostMs = racoRaw[2].toDouble()
                    val hasCov = racoRaw[3] > 0.5f
                    if (rn > 0 && racoRaw.size >= 4 + rn * 6) {
                        val kpsXY = FloatArray(rn * 2)
                        val cv = if (hasCov) FloatArray(rn * 3) else null
                        for (i in 0 until rn) {
                            val base = 4 + i * 6
                            kpsXY[i * 2] = racoRaw[base]
                            kpsXY[i * 2 + 1] = racoRaw[base + 1]
                            if (cv != null) {
                                cv[i * 3] = racoRaw[base + 3]
                                cv[i * 3 + 1] = racoRaw[base + 4]
                                cv[i * 3 + 2] = racoRaw[base + 5]
                            }
                        }
                        val tDesc0 = System.nanoTime()
                        val descSampled = SpTflite.sampleDescriptorsAt(sHandle, if (descCached) null else gray, kpsXY, rn)
                        descSampleMs = tXfeatCandMs + (System.nanoTime() - tDesc0) / 1e6
                        if (descSampled != null && descSampled.size >= rn * 64) {
                            val packed = FloatArray(1 + rn * 2 + rn * 64)
                            packed[0] = rn.toFloat()
                            System.arraycopy(kpsXY, 0, packed, 1, rn * 2)
                            System.arraycopy(descSampled, 0, packed, 1 + rn * 2, rn * 64)
                            feat = packed
                            covs = cv
                            directKp = kpsXY
                            directDesc = if (descSampled.size == rn * 64) descSampled else descSampled.copyOf(rn * 64)
                            detTag = mode.shortLabel
                        }
                    }
                }
            }
            if (feat == null) {
                feat = SpTflite.featuresCrop(
                    sHandle,
                    gray0Hi,
                    stereoPyrW,
                    stereoPyrW,
                    stereoPyrH,
                    xfeatStereoOverlap,
                ) ?: SpTflite.features(sHandle, ensureGray640())
                covs = null
                detTag = VioDetectorMode.XFEAT.shortLabel
            }
        } finally {
            if ((clearNpuBusyOnExit || feat == null) && NativeLib.hasSuperVins) {
                NativeLib.nativeSetVioVisNpuBusy(false)
            }
        }

        val frameFeatMs = (System.nanoTime() - tFeat0) / 1e6
        val packed = feat ?: return null
        if (packed.isEmpty()) {
            if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
            return null
        }
        val n = packed[0].toInt()
        if (n <= 0) {
            if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
            return null
        }

        val tMask0 = System.nanoTime()
        val lSnap = laserMaskSnap
        val lw = lSnap.w
        val lh = lSnap.h
        val lpx = lSnap.px
        val fgMask = fgKeepMask
        val fgW = fgKeepW
        val fgH = fgKeepH
        val keep = BooleanArray(n)
        val keepNoFg = BooleanArray(n)
        var nKeep = 0
        var nKeepNoFg = 0
        for (i in 0 until n) {
            val x = packed[1 + i * 2]
            val yy = packed[2 + i * 2]
            var ok = true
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
            if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
            return null
        }

        val covSrc = covs
        val kpOut: FloatArray
        val descOut: FloatArray
        val covOut: FloatArray?
        if (nKeep == n && directKp != null && directDesc != null && directKp.size == n * 2 && directDesc.size == n * 64) {
            kpOut = directKp
            descOut = directDesc
            covOut = if (covSrc != null && covSrc.size == n * 3) covSrc else null
        } else {
            kpOut = FloatArray(nKeep * 2)
            descOut = FloatArray(nKeep * 64)
            covOut = if (covSrc != null && covSrc.size >= n * 3) FloatArray(nKeep * 3) else null
            var w = 0
            for (i in 0 until n) {
                if (!useKeep[i]) continue
                kpOut[w * 2] = packed[1 + i * 2]
                kpOut[w * 2 + 1] = packed[2 + i * 2]
                System.arraycopy(packed, 1 + n * 2 + i * 64, descOut, w * 64, 64)
                if (covOut != null && covSrc != null) {
                    covOut[w * 3] = covSrc[i * 3]
                    covOut[w * 3 + 1] = covSrc[i * 3 + 1]
                    covOut[w * 3 + 2] = covSrc[i * 3 + 2]
                }
                w++
            }
        }
        val frameMaskMs = (System.nanoTime() - tMask0) / 1e6
        return DetectedFeatureBatch(
            detTimestampNs = timestampNs,
            detTimestampSec = timestampSec,
            kp = kpOut,
            desc = descOut,
            cov = covOut,
            rawPacked = packed,
            rawCovs = covs,
            rawDetN = n,
            nKeep = nKeep,
            detectorTag = detTag,
            racoInferMs = racoInferMs,
            racoPostMs = racoPostMs,
            descMs = descSampleMs,
            featMs = frameFeatMs,
            maskMs = frameMaskMs,
        )
    }

    private fun applyDetectedBatchTelemetry(batch: DetectedFeatureBatch) {
        lastRaCoInferMs = batch.racoInferMs
        lastRaCoPostMs = batch.racoPostMs
        if (batch.descMs > 0.0) lastDescMs = batch.descMs
        lastDetectorTag = batch.detectorTag
        lastFeaturePacked = batch.rawPacked
        lastFeatureCovs = batch.rawCovs
        lastFeatureTimestampNs = batch.detTimestampNs
        lastDetN = batch.rawDetN
        lastFeatureCount = batch.nKeep
        val uRoi = activeUserTrackRoi640
        if (uRoi != null && !object3DGateActive) {
            val rx0 = uRoi[0]; val ry0 = uRoi[1]; val rx1 = uRoi[2]; val ry1 = uRoi[3]
            var inCnt = 0
            var ki = 0
            while (ki + 1 < batch.kp.size) {
                val kx = batch.kp[ki]; val ky = batch.kp[ki + 1]
                if (kx >= rx0 && kx <= rx1 && ky >= ry0 && ky <= ry1) inCnt++
                ki += 2
            }
            userTrackRoiInCount = inCnt
            userTrackRoiTotalCount = batch.nKeep
        } else if (!object3DGateActive) {
            userTrackRoiInCount = 0
            userTrackRoiTotalCount = batch.nKeep
        }
        if (spOverlay && vio == 0L) {
            lastKp = batch.kp
        } else if (!spOverlay) {
            lastKp = null
        }
    }

    /** Runs XFeat (or optional RaCo + XFeat dense descriptors) + LighterGlue + Ceres optimization off the 30 Hz camera thread. */
    private fun runVisualFrame(
        y: ByteArray, yStride: Int, width: Int, height: Int,
        y1: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
        timestampNs: Long, timestampSec: Double,
        cam1DtSec: Double = 0.0,
        cam1FocusDiopters: Float = Float.NaN,
        cam0FocusDiopters: Float = Float.NaN,
        cam0ReadoutSec: Double = 0.0,
        cam1ReadoutSec: Double = 0.0,
        u0: ByteArray? = null,
        v0: ByteArray? = null,
        uv0Stride: Int = 0,
        uv0PixStride: Int = 0,
    ) = synchronized(visualLock) {
        if (!tracking) return@synchronized
        val vHandle = vio
        val sHandle = sp
        if (vHandle == 0L || sHandle == 0L) return@synchronized
        syncLiveCameraIso(vHandle)
        val tStage0 = System.nanoTime()
        val modeNow = detectorMode
        val minTracks = minTracksFor60HzKlt(vioMaxTracks)
        val nearLoop = isNearLoopSnapshot()

        // 1. When RaCo is OFF (`XFEAT` — live VIO / laser capture), run 100% pure synchronous NPU
        //    (`XFeat` + `LighterGlue` + `PoseLib`) on EVERY frame with zero interleaved KLT frames
        //    and zero async `vio-npu` warping. Async NPU + KLT interleaving only runs when RaCo is ON
        //    (e.g. Board-Free Laser Calibration).
        var consumedAsyncBatch: DetectedFeatureBatch? = null
        val pendingAsync = readyAsyncNpu.get()
        val maxNpuGapSec = maxNpuRefreshGapSecForHz(targetVioHz)
        if (modeNow == VioDetectorMode.XFEAT) {
            if (pendingAsync != null) readyAsyncNpu.set(null)
        } else if (pendingAsync != null) {
            val validAsync = targetVioHz >= 24 &&
                initialized &&
                pendingAsync.detTimestampSec > 0.0 &&
                pendingAsync.detTimestampSec < timestampSec - 2e-4 &&
                (timestampSec - pendingAsync.detTimestampSec) <= maxNpuGapSec
            readyAsyncNpu.compareAndSet(pendingAsync, null)
            if (validAsync) {
                consumedAsyncBatch = pendingAsync
            }
        }

        // 2. Decide whether this frame runs fast on `vio-vis` without blocking on Hexagon HTP
        //    (RaCo calibration mode only; always false when RaCo is OFF in live VIO / laser capture).
        val nh = npuHandler
        val allowAsyncPipeline = nh != null &&
            shouldPipelineAsyncNpu(
                targetHz = targetVioHz,
                isInitialized = initialized,
                prevTrackedCount = lastSyncedTotalTracks,
                lastNpuTsSec = if (consumedAsyncBatch != null) timestampSec else lastNpuDetectTsSec,
                candidateTsSec = if (consumedAsyncBatch != null) timestampSec + 1e-3 else timestampSec,
                minTracks = minTracks,
                detectorMode = modeNow,
            )
        val canPipelineAsync = consumedAsyncBatch == null && allowAsyncPipeline
        val useFastKltFrame = consumedAsyncBatch == null && (
            canPipelineAsync ||
                shouldUseInterleavedKltFrame(
                    targetHz = targetVioHz,
                    isInitialized = initialized,
                    prevTrackedCount = lastSyncedTotalTracks,
                    lastNpuTsSec = lastNpuDetectTsSec,
                    candidateTsSec = timestampSec,
                    nearLoopSnapshot = nearLoop,
                    kltSinceLastNpu = kltStreakSinceNpu,
                    minTracks = minTracks,
                    detectorMode = modeNow,
                )
            )
        val runSyncNpu = (consumedAsyncBatch == null && !useFastKltFrame)

        // Only use `vio-cam1-ds` overlap on synchronous ~30 ms HTP NPU frames (startup / 30 Hz / reacq);
        // on all 60 Hz pipelined frames (`runSyncNpu == false`, `tFeatMs = 0 ms`), kick `vio-stereo`
        // directly from `PRIME` with zero thread-hop latency.
        val gray0Latch = if (runSyncNpu) java.util.concurrent.CountDownLatch(1) else null
        val gray0HiRef = if (runSyncNpu) java.util.concurrent.atomic.AtomicReference<ByteArray?>(null) else null
        val cam1Exec = cam1DownsampleExec
        val haveCam1 = y1 != null && w1 > 0 && h1 > 0 && y1Stride >= w1
        val cam1Future: java.util.concurrent.Future<ByteArray?>? =
            if (runSyncNpu && cam1Exec != null && !cam1Exec.isShutdown && (haveCam1 || NativeLib.hasSuperVins)) {
                runCatching {
                    cam1Exec.submit<ByteArray?> {
                        val g1Hi: ByteArray? = if (haveCam1 && y1 != null) {
                            stripOrResizeToStereoPyr(
                                y1, y1Stride, w1, h1, vioGray1HiPool, stereoPyrW, stereoPyrH,
                                useNative = NativeLib.hasSuperVins,
                            )
                        } else null
                        runCatching { gray0Latch?.await() }
                        val g0Hi = gray0HiRef?.get()
                        if (g0Hi != null && NativeLib.hasSuperVins) {
                            NativeLib.nativeVioPrecomputeStereo(vHandle, g0Hi, g1Hi, timestampSec, false)
                        }
                        g1Hi
                    }
                }.getOrNull()
            } else null

        try {
        if (runSyncNpu && NativeLib.hasSuperVins) {
            NativeLib.nativeSetVioVisNpuBusy(true)
        }
        val gray0Hi = try {
            val g0Hi = stripOrResizeToStereoPyr(
                y, yStride, width, height, vioGray0HiPool, stereoPyrW, stereoPyrH,
                useNative = NativeLib.hasSuperVins,
            )
            gray0HiRef?.set(g0Hi)
            g0Hi
        } finally {
            gray0Latch?.countDown()
        }
        val gray1HiSync = if (cam1Future == null && haveCam1 && y1 != null) {
            stripOrResizeToStereoPyr(
                y1, y1Stride, w1, h1, vioGray1HiPool, stereoPyrW, stereoPyrH,
                useNative = NativeLib.hasSuperVins,
            )
        } else null
        if (!runSyncNpu && NativeLib.hasSuperVins) {
            NativeLib.nativeVioPrecomputeStereo(vHandle, gray0Hi, gray1HiSync, timestampSec, true)
        }
        tYConvMs = (System.nanoTime() - tStage0) / 1e6
        if (NativeLib.hasSuperVins && lastObjectScanBox != null && lastObjectScanBoxGateEnabled) {
            NativeLib.nativeVioUpdateScanBoxRoiAt(vHandle, timestampSec)
        }

        // 3. Kick asynchronous `RaCo` + `XFeatDesc` onto `vio-npu` (`BIG_VIO_PRIME`) when idle so the
        //    next replenishment batch computes on Hexagon HTP while `vio-vis` tracks 30/60 Hz uninterrupted.
        //    At 30 Hz (`33.3 ms` frame period), relaunch immediately even on a `consumedAsyncBatch` frame
        //    so <= 33 ms NPU completions deliver ~30 Hz NPU updates while > 33 ms spikes slip in a KLT frame!
        val launchAsyncThisFrame = canPipelineAsync || (allowAsyncPipeline && consumedAsyncBatch != null && targetVioHz < 45)
        if (launchAsyncThisFrame && nh != null && readyAsyncNpu.get() == null) {
            val haveChromaIfNeeded = detectorMode == VioDetectorMode.XFEAT ||
                (u0 != null && v0 != null && u0.isNotEmpty() && v0.isNotEmpty() && uv0Stride > 0 && uv0PixStride > 0)
            if (haveChromaIfNeeded &&
                shouldLaunchAsyncNpuJob(
                    npuBusy = npuBusy.get(),
                    hasReadyAsync = (readyAsyncNpu.get() != null),
                    lastLaunchTsSec = lastAsyncNpuLaunchTsSec,
                    candidateTsSec = timestampSec,
                ) &&
                npuBusy.compareAndSet(false, true)
            ) {
                if (npuYPool.size != y.size) npuYPool = ByteArray(y.size)
                System.arraycopy(y, 0, npuYPool, 0, y.size)
                val yCopy = npuYPool
                val uCopy: ByteArray?
                val vCopy: ByteArray?
                if (detectorMode != VioDetectorMode.XFEAT && u0 != null && v0 != null && u0.isNotEmpty() && v0.isNotEmpty()) {
                    if (npuUPool.size != u0.size) npuUPool = ByteArray(u0.size)
                    if (npuVPool.size != v0.size) npuVPool = ByteArray(v0.size)
                    System.arraycopy(u0, 0, npuUPool, 0, u0.size)
                    System.arraycopy(v0, 0, npuVPool, 0, v0.size)
                    uCopy = npuUPool
                    vCopy = npuVPool
                } else {
                    uCopy = null
                    vCopy = null
                }
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativeVioMarkAsyncDetAnchor(vHandle, timestampSec)
                }
                lastAsyncNpuLaunchTsSec = timestampSec
                val posted = nh.post {
                    try {
                        if (tracking && sp == sHandle && sHandle != 0L) {
                            val g0NpuHi = stripOrResizeToStereoPyr(
                                yCopy, yStride, width, height, npuGrayHiPool, stereoPyrW, stereoPyrH,
                                useNative = NativeLib.hasSuperVins,
                            )
                            val batch = detectAndMaskFeatures(
                                sHandle = sHandle,
                                y = yCopy, yStride = yStride, width = width, height = height,
                                gray0Hi = g0NpuHi,
                                u0 = uCopy, v0 = vCopy, uv0Stride = uv0Stride, uv0PixStride = uv0PixStride,
                                timestampNs = timestampNs, timestampSec = timestampSec,
                                gray640Scratch = npuGray640Pool,
                            )
                            if (batch != null && tracking) {
                                readyAsyncNpu.set(batch)
                            }
                        }
                    } catch (t: Throwable) {
                        Log.w(TAG, "async vio-npu detect failed", t)
                    } finally {
                        npuBusy.set(false)
                    }
                }
                if (!posted) {
                    npuBusy.set(false)
                }
            }
        }

        val kp: FloatArray
        val desc: FloatArray
        val covOut: FloatArray?
        val detTsForFeed: Double
        val frameFeatMs: Double
        val frameMaskMs: Double
        var detLogCount = lastSyncedTotalTracks
        if (consumedAsyncBatch != null) {
            applyDetectedBatchTelemetry(consumedAsyncBatch)
            kp = consumedAsyncBatch.kp
            desc = consumedAsyncBatch.desc
            covOut = consumedAsyncBatch.cov
            detTsForFeed = consumedAsyncBatch.detTimestampSec
            frameFeatMs = 0.0
            frameMaskMs = 0.0
            detLogCount = consumedAsyncBatch.rawDetN
            lastNpuDetectTsSec = timestampSec
            kltStreakSinceNpu = 0
            npuFrameCount++
        } else if (useFastKltFrame) {
            // 60 Hz interleaved frame (~9-11 ms): 0 ms HTP wait on `vio-vis`, tracking at full
            // 1920x1440 on `stereo0` via 480 Hz IMU + 3D world-seeded PyrLK + PoseLib + Stereo + Ceres.
            kp = EMPTY_FLOAT_ARRAY
            desc = EMPTY_FLOAT_ARRAY
            covOut = null
            detTsForFeed = timestampSec
            frameFeatMs = 0.0
            frameMaskMs = 0.0
            kltStreakSinceNpu++
            kltInterleavedCount++
        } else {
            val tSyncFeat0 = System.nanoTime()
            if (NativeLib.hasSuperVins && modeNow == VioDetectorMode.XFEAT) {
                NativeLib.nativeVioSyncTrackPriorsAt(vHandle, timestampSec)
            }
            val batch = detectAndMaskFeatures(
                sHandle = sHandle,
                y = y, yStride = yStride, width = width, height = height,
                gray0Hi = gray0Hi,
                u0 = u0, v0 = v0, uv0Stride = uv0Stride, uv0PixStride = uv0PixStride,
                timestampNs = timestampNs, timestampSec = timestampSec,
                gray640Scratch = vioGray0Pool,
                clearNpuBusyOnExit = false,
            )
            if (batch == null) {
                tFeatMs = (System.nanoTime() - tSyncFeat0) / 1e6
                if (frameCount % 30 == 0) Log.w(TAG, "detectAndMaskFeatures returned null/insufficient sp=" + sHandle)
                return@synchronized
            }
            applyDetectedBatchTelemetry(batch)
            kp = batch.kp
            desc = batch.desc
            covOut = batch.cov
            detTsForFeed = timestampSec
            frameFeatMs = batch.featMs
            frameMaskMs = batch.maskMs
            detLogCount = batch.rawDetN
            lastNpuDetectTsSec = timestampSec
            kltStreakSinceNpu = 0
            npuFrameCount++
        }
        val curImuTs = lastImuTs
        if (curImuTs > 0.0) {
            val lead = curImuTs - timestampSec
            camOffSum += lead
            camOffMin = minOf(camOffMin, lead)
            camOffN++
        }
        val gray1Hi = if (cam1Future != null) runCatching { cam1Future.get() }.getOrNull() else gray1HiSync
        val tFeed0 = System.nanoTime()
        // When cam0 is VCM autofocus Wide (`stereoVioCamera == null`), pass exact per-frame K0(D)
        // focus-breathing + VCM principal-point shift into C++ frontend/Estimator/PersistentMap/LoopCloser.
        val cam0Corr = resolveCam0FocusCorrection(
            cam0IsAutofocusWide = (stereoVioCamera == null),
            cam0FocusDiopters = cam0FocusDiopters,
            model = focusIntrinsicsModel,
            w = GW,
            h = GH,
        )
        val fed = if (gray1Hi != null) {
            // When cam0 is fixed-focus UW and cam1 is VCM autofocus Wide, pass exact per-frame K1(D)
            // focus breathing + VCM principal-point shift into C++ stereo epipolar/Ceres normalization.
            val cam1Corr = if (stereoVioCamera != null && cam1FocusDiopters.isFinite()) {
                focusIntrinsicsModel?.correctionAt(cam1FocusDiopters.toDouble(), GW, GH)
                    ?: FocusIntrinsicsModel.FrameCorrection.IDENTITY
            } else {
                FocusIntrinsicsModel.FrameCorrection.IDENTITY
            }
            val passFullCam1 = haveCam1 && !useFastKltFrame
            NativeLib.nativeVioFeedStereoFrame(
                vHandle, gray0Hi, gray1Hi, timestampSec, cam1DtSec,
                cam0Corr.fxScale, cam0Corr.fyScale, cam0Corr.dCxPx, cam0Corr.dCyPx,
                cam1Corr.fxScale, cam1Corr.fyScale, cam1Corr.dCxPx, cam1Corr.dCyPx,
                cam0ReadoutSec, cam1ReadoutSec,
                kp, desc, covOut,
                if (passFullCam1) y1 else null, if (passFullCam1) y1Stride else 0,
                if (passFullCam1) w1 else 0, if (passFullCam1) h1 else 0,
                detTsForFeed,
            )
        } else {
            NativeLib.nativeVioFeedFrame(
                vHandle, gray0Hi, timestampSec,
                cam0Corr.fxScale, cam0Corr.fyScale, cam0Corr.dCxPx, cam0Corr.dCyPx,
                cam0ReadoutSec, kp, desc, covOut,
                detTsForFeed,
            )
        }
        if (NativeLib.hasSuperVins) {
            NativeLib.nativeSetVioVisNpuBusy(false)
        }
        if (!fed) {
            if (useFastKltFrame) {
                lastNpuDetectTsSec = -1.0
                kltStreakSinceNpu = MAX_INTERLEAVED_KLT_FRAMES_60HZ
            }
            tFeatMs = frameFeatMs
            tMaskMs = frameMaskMs
            tFeedMs = (System.nanoTime() - tFeed0) / 1e6
            return@synchronized
        }
        if (spOverlay && NativeLib.hasSuperVins) {
            val nStable = NativeLib.nativeVioGetStableTrackedKp640(vHandle, 4, stableKpOverlayBuf)
            lastKp = if (nStable > 0) stableKpOverlayBuf.copyOf(nStable * 2) else FloatArray(0)
        } else if (!spOverlay) {
            lastKp = null
        }
        if (hzWinStartSec < 0.0 || timestampSec < hzWinStartSec) {
            hzWinStartSec = timestampSec
            hzWinFrames = 0
        } else {
            hzWinFrames++
            val winDt = timestampSec - hzWinStartSec
            if (winDt >= 1.0) {
                val instHz = hzWinFrames / winDt
                measuredVisualHz = if (measuredVisualHz > 1.0) 0.5 * measuredVisualHz + 0.5 * instHz else instHz
                hzWinStartSec = timestampSec
                hzWinFrames = 0
            }
        }
        lastVisualFrameTs = timestampSec
        val now = NativeLib.nativeVioInitialized(vHandle)
        if (now != initialized) {
            initialized = now
            initializedAtMs = if (now) android.os.SystemClock.elapsedRealtime() else 0L
            if (!now) {
                readyAsyncNpu.set(null)
                lastAsyncNpuLaunchTsSec = -1.0
                resetOdometer()
            }
            Log.i(TAG, "VIO initialized=" + now)
        }
        if (now && NativeLib.nativeVioGetState(vHandle, stPos, stVel, stBg, stBa, stQuat)) {
            lastSpeedMps = Math.sqrt(stVel[0] * stVel[0] + stVel[1] * stVel[1] + stVel[2] * stVel[2])
        }
        if (NativeLib.hasSuperVins && NativeLib.nativeVioGetObjectGateStats(vHandle, objGateStatsBuf)) {
            lastSyncedTotalTracks = objGateStatsBuf[1].coerceAtLeast(0)
            val active3d = objGateStatsBuf[3] != 0
            object3DGateActive = active3d
            object3DGateDemoted = objGateStatsBuf[2]
            if (active3d) {
                userTrackRoiInCount = objGateStatsBuf[0]
                userTrackRoiTotalCount = objGateStatsBuf[1]
            }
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
        tFeatMs = frameFeatMs
        tMaskMs = frameMaskMs
        val nowEndNs = System.nanoTime()
        tFeedMs = (nowEndNs - tFeed0) / 1e6
        if (NativeLib.hasSuperVins) {
            NativeLib.nativeAdpfReportVisualFrameNs(nowEndNs - tStage0)
        }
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
                    (if (camOffN > 0) camOffMin * 1000.0 else 0.0)) +
                (if (cam0FocusDiopters.isFinite()) " af0D=%.2f".format(java.util.Locale.US, cam0FocusDiopters) else "") +
                if (cam1FocusDiopters.isFinite()) " afD=%.2f".format(java.util.Locale.US, cam1FocusDiopters) else "")
            accelStaleSum = 0.0; gyroStaleSum = 0.0; staleMax = 0.0
            feedDtSum = 0.0; lastFedTs = 0.0; statSamples = 0; imuRejected = 0
            gyroSum = 0.0; gyroMax = 0.0; camOffSum = 0.0; camOffMin = Double.POSITIVE_INFINITY; camOffN = 0
        }
        if (frameCount % 60 == 0) Log.i(TAG, "VIO frames=" + frameCount + " init=" + initialized + " features=" + detLogCount +
                " hz=" + String.format(java.util.Locale.US, "%.1f/%d", measuredVisualHz, targetVioHz) +
                " npu=" + npuFrameCount + " klt=" + kltInterleavedCount +
                " rescued=" + pendingRescueCount +
                " imu: accelEv=" + imuAccelEvents + " gyroEv=" + imuGyroEvents + " fed=" + imuFed +
                " reversed=" + imuRejected + " |a|=" + String.format(java.util.Locale.US, "%.2f", lastAccelNorm))
        } finally {
            if (NativeLib.hasSuperVins) {
                NativeLib.nativeSetVioVisNpuBusy(false)
            }
            gray0Latch?.countDown()
            if (cam1Future != null && !cam1Future.isDone) {
                runCatching { cam1Future.get() }
            }
        }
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
        // When Logical Multi-Camera drives both physical sensors on the same hardware clock
        // (dt(uw-w) == 0.000 ms), zero out async Concurrent timeshift offset.
        stereoUwMinusWideTdSec = if (logicalHardwareSync) {
            0.0
        } else if (stereoKalibr != null) {
            (stereoKalibr.cam1.timeshiftS - stereoKalibr.cam0.timeshiftS).coerceIn(-0.05, 0.05)
        } else {
            0.0
        }
        val cam0IsUw = stereoVioCamera != null
        val rig = stereoSuperVinsRig
        val cam0Yaml = runCatching { File(dir, "kalibr_imucam_chain.yaml").readText() }.getOrNull()
        val tCam0Imu = cam0Yaml?.let(::parseKalibrTcamImu)
        if (rig == null) {
            // Even in Mono UW-VIO or Mono Wide-VIO, emit cam0_is_uw (and Wide T_cam1_imu when
            // running Mono UW-VIO) so C++ headless ChArUco tuners always use exact t_IC_wide.
            val sbMono = StringBuilder(256)
            sbMono.append("%YAML:1.0\n")
            sbMono.append("stereo_enabled: 0\n")
            sbMono.append("cam0_is_uw: ").append(if (cam0IsUw) 1 else 0).append('\n')
            sbMono.append(formatStereoPyrYamlLines(stereoPyrW, stereoPyrH))
            val ov = stereoVioCamera
            if (cam0IsUw && ov != null && tCam0Imu != null) {
                val tWideImu = stereoKalibr?.cam0?.tCamImu16?.let {
                    resolveStereoCam1FromImu(tCam0Imu, it, ov.protectedBaselineMeters)
                } ?: multiply4x4(ov.tWideFromUw, tCam0Imu)
                sbMono.append("T_cam1_imu:\n")
                for (r in 0 until 4) {
                    sbMono.append(String.format(
                        java.util.Locale.US,
                        "  - [%.12f, %.12f, %.12f, %.12f]\n",
                        tWideImu[r * 4], tWideImu[r * 4 + 1], tWideImu[r * 4 + 2], tWideImu[r * 4 + 3],
                    ))
                }
            }
            runCatching { outFile.writeText(sbMono.toString()) }
            return
        }
        if (tCam0Imu == null) {
            if (outFile.exists()) outFile.delete()
            return
        }

        val cam1Crop = if (cam0IsUw) wideStreamCrop else uwStreamCrop
        val tCam1Imu: DoubleArray
        val cam1Scaled: DoubleArray
        val cam1W: Int
        val cam1H: Int
        val cam1Dist: DoubleArray
        val interCamDtSec: Double
        if (stereoKalibr != null) {
            val c0Sec = if (cam0IsUw) stereoKalibr.cam1 else stereoKalibr.cam0
            val c1Sec = if (cam0IsUw) stereoKalibr.cam0 else stereoKalibr.cam1
            tCam1Imu = resolveStereoCam1FromImu(tCam0Imu, c1Sec.tCamImu16, rig.protectedBaselineMeters)
            val (cw, ch) = RigCalibrationWriter.canonicalResolution(c1Sec.width, c1Sec.height)
            cam1W = cw; cam1H = ch
            cam1Scaled = scaleIntrinsicsWithCrop(
                c1Sec.fx, c1Sec.fy, c1Sec.cx, c1Sec.cy,
                c1Sec.width.toDouble(), c1Sec.height.toDouble(),
                cw.toDouble(), ch.toDouble(),
                crop = cam1Crop,
            )
            cam1Dist = DoubleArray(4) { i -> c1Sec.dist.getOrElse(i) { 0.0 } }
            interCamDtSec = if (logicalHardwareSync) {
                0.0
            } else {
                (c1Sec.timeshiftS - c0Sec.timeshiftS).coerceIn(-0.05, 0.05)
            }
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
            val (cw, ch) = RigCalibrationWriter.canonicalResolution(fallbackIntr.width.toInt(), fallbackIntr.height.toInt())
            cam1W = cw; cam1H = ch
            cam1Scaled = scaleIntrinsicsWithCrop(
                fallbackIntr.fx, fallbackIntr.fy, fallbackIntr.cx, fallbackIntr.cy,
                fallbackIntr.width, fallbackIntr.height,
                cw.toDouble(), ch.toDouble(),
                crop = cam1Crop,
            )
            cam1Dist = DoubleArray(4) { i -> fallbackIntr.dist.getOrElse(i) { 0.0 } }
            interCamDtSec = 0.0
        }

        val sb = StringBuilder(384)
        sb.append("%YAML:1.0\n")
        sb.append("stereo_enabled: 1\n")
        sb.append("cam0_is_uw: ").append(if (cam0IsUw) 1 else 0).append('\n')
        sb.append(formatStereoPyrYamlLines(stereoPyrW, stereoPyrH))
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
        sb.append(String.format(java.util.Locale.US, "cam1_resolution: [%d, %d]\n", cam1W, cam1H))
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
                "source=${if (stereoKalibr != null) "kalibr_stereo" else "rig_extrinsic"}" +
                "${if (rig.hasProtectedBaseline) "+protectedGap" else ""}, " +
                "pyr=${stereoPyrW}x${stereoPyrH}, B=%.2fmm, cam1_fx=%.1f(%dx%d), interCamDt=%.2fms)".format(
                    java.util.Locale.US, rig.baselineMm, cam1Scaled[0], cam1W, cam1H, interCamDtSec * 1000.0,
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
                val stereoKalibrFile = File(dir, "kalibr_imucam_chain_stereo.yaml")
                val stereoUwSection = if (!uwKalibrFile.isFile && stereoKalibrFile.isFile) {
                    runCatching {
                        VioCalibrationProfile.parseStereoKalibrYaml(stereoKalibrFile.readText())?.cam1?.rawSectionYaml
                    }.getOrNull()
                } else null
                val hasDedicatedUwKalibr = (uwKalibrFile.isFile && uwKalibrFile.length() > 50L) || stereoUwSection != null
                val baseText = when {
                    uwKalibrFile.isFile && uwKalibrFile.length() > 50L -> uwKalibrFile.readText()
                    stereoUwSection != null -> stereoUwSection
                    wideBackup.isFile -> wideBackup.readText()
                    else -> curText
                }
                // Prefer calibrated live_intrinsics_uw.json (validated for camera_id & calibrated), else factory guess.
                // Compose any active Camera2 HAL physical crop (e.g. Fold5 Logical 0 2732x2052 = 0.683x).
                val g = loadCalibratedUwIntrinsics(ctx.filesDir, ov.uwCameraId) ?: ov.uwIntrinsics
                val (uwW, uwH) = RigCalibrationWriter.canonicalResolution(g.width.toInt(), g.height.toInt())
                val scaled = scaleIntrinsicsWithCrop(
                    g.fx, g.fy, g.cx, g.cy, g.width, g.height, uwW.toDouble(), uwH.toDouble(),
                    crop = uwStreamCrop,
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
                repl("resolution", String.format(java.util.Locale.US, "[%d, %d]", uwW, uwH))
                if (!text.contains(UW_OVERRIDE_MARKER)) {
                    text = text.trimEnd() + "\n$UW_OVERRIDE_MARKER\n"
                }
                val kf = File(dir, "camera_intrinsics.yaml")
                if (kf.exists()) kf.delete()
                f.writeText(text)
                Log.i(TAG, String.format(java.util.Locale.US,
                    "VIO ULTRA-WIDE camera model (%dx%d): fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.4f,%.4f,%.4f,%.4f] source=%s uwCrop=%.3f sync=%s",
                    uwW, uwH, fx, fy, cx, cy, d0, d1, d2, d3,
                    if (hasDedicatedUwKalibr) "kalibr_uw_yaml" else "composed_from_wide",
                    effectiveCropFractionW(uwStreamCrop),
                    if (logicalHardwareSync) "logical0" else "async"))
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
            val rig = stereoSuperVinsRig
            val savedCamId = o.optString("camera_id", "")
            if (rig != null && savedCamId.isNotBlank() &&
                savedCamId != rig.logicalCameraId && savedCamId != rig.widePhysicalId
            ) {
                Log.w(
                    TAG,
                    "Ignoring live_intrinsics.json camera_id=$savedCamId " +
                        "(expected logical=${rig.logicalCameraId} or wide=${rig.widePhysicalId})",
                )
                return
            }
            val w = o.optDouble("width", 0.0)
            val h = o.optDouble("height", 0.0)
            if (w <= 1.0 || h <= 1.0) return
            val (cw, ch) = RigCalibrationWriter.canonicalResolution(w.toInt(), h.toInt())
            val scaled = scaleIntrinsicsWithCrop(
                o.optDouble("fx", 0.0), o.optDouble("fy", 0.0),
                o.optDouble("cx", 0.0), o.optDouble("cy", 0.0),
                w, h, cw.toDouble(), ch.toDouble(),
                crop = wideStreamCrop,
            )
            val fx = scaled[0]; val fy = scaled[1]; val cx = scaled[2]; val cy = scaled[3]
            val aspectDiff = abs((w / h) - (cw.toDouble() / ch.toDouble())) / (cw.toDouble() / ch.toDouble())
            if (aspectDiff > 0.01) {
                Log.w(TAG, String.format(java.util.Locale.US, "live_intrinsics aspect %.3f differs from %dx%d (%.0fx%.0f)", w / h, cw, ch, w, h))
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
            repl("resolution", String.format(java.util.Locale.US, "[%d, %d]", cw, ch))
            // drop any cached projection matrices from a previous aspect/resolution
            val kf = File(dir, "camera_intrinsics.yaml")
            if (kf.exists()) kf.delete()
            f.writeText(text)
            // Keep backup fresh whenever Wide calibration is active
            wideBackup.writeText(text)
            Log.i(TAG, String.format(java.util.Locale.US,
                "VIO camera model (%dx%d): fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.3f,%.3f,%.3f,%.3f] (engine %.0fx%.0f)",
                cw, ch, fx, fy, cx, cy, d[0], d[1], d[2], d[3], w, h))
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
        laserMaskSnap = LaserMaskSnapshot(px, w, h)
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

    private val feedLaserUwScratchTl = ThreadLocal<FloatArray>()

    /** Feed calibrated camera-frame 3D laser points (mm, in Wide frame) into SuperVINS Ceres for tight metric scale locking. */
    fun feedLaserPointsCamMm(timestampNs: Long, xyzMm: FloatArray, count: Int) {
        if (count < 3 || !tracking) return
        val ov = stereoVioCamera
        val ptsForVio = if (ov != null) {
            val t = ov.tUwFromWide
            val txMm = t[3] * 1000.0
            val tyMm = t[7] * 1000.0
            val tzMm = t[11] * 1000.0
            val need = count * 3
            var out = feedLaserUwScratchTl.get()
            if (out == null || out.size < need) {
                out = FloatArray(maxOf(need, 4096 * 3))
                feedLaserUwScratchTl.set(out)
            }
            for (i in 0 until count) {
                val x = xyzMm[i * 3].toDouble()
                val y = xyzMm[i * 3 + 1].toDouble()
                val z = xyzMm[i * 3 + 2].toDouble()
                out[i * 3] = (t[0] * x + t[1] * y + t[2] * z + txMm).toFloat()
                out[i * 3 + 1] = (t[4] * x + t[5] * y + t[6] * z + tyMm).toFloat()
                out[i * 3 + 2] = (t[8] * x + t[9] * y + t[10] * z + tzMm).toFloat()
            }
            out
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
                if (vh != 0L) {
                    NativeLib.nativeVioSetLaserBand(vh, 0.0, 0.0, 0.0, 1.0, 0.0, false)
                }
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
        val lSnap = laserMaskSnap
        val hasExactPerPixelMask = lSnap.px.size >= 4 && lSnap.w > 0 && lSnap.h > 0
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val vh = vio
            if (vh != 0L) {
                // When exact per-pixel curved laser masking is active in Kotlin, disable C++'s broad
                // 44-px straight PCA band so non-laser scene tracks off curved 3D stripes are preserved.
                NativeLib.nativeVioSetLaserBand(
                    vh,
                    if (hasExactPerPixelMask) 0.0 else bandCx.toDouble(),
                    if (hasExactPerPixelMask) 0.0 else bandCy.toDouble(),
                    if (hasExactPerPixelMask) 0.0 else bandNx.toDouble(),
                    if (hasExactPerPixelMask) 1.0 else bandNy.toDouble(),
                    if (hasExactPerPixelMask) 0.0 else bandHw.toDouble(),
                    !hasExactPerPixelMask,
                )
            }
        } finally {
            rl.unlock()
        }
    }

    @Volatile private var lastObjectScanBox: TargetTracker3D.Anchor? = null
    @Volatile private var lastObjectScanBoxQuotaFrac: Float = 0.70f
    @Volatile private var lastObjectScanBoxGateEnabled: Boolean = true
    @Volatile private var lastObjectScanBoxSet = false

    /**
     * Pushes the user's 3D Scan Box (in displayed VIO world coordinates) + adjustable point share
     * (`0.30..0.95`) to native VIO so RaCo/XFeat use its exact projected 2D convex hull polygon
     * and Stereo / Frontend / PersistentVioMap / OBJ-RaCo gate points strictly in 3D volume.
     * Deduplicated to avoid per-frame JNI churn.
     */
    fun setObjectScanBox(
        anchor: TargetTracker3D.Anchor?,
        quotaFrac: Float = 0.70f,
        gateEnabled: Boolean = true,
    ) {
        val qClamped = if (quotaFrac.isFinite()) quotaFrac.coerceIn(0.30f, 0.95f) else 0.70f
        if (lastObjectScanBoxSet &&
            anchor == lastObjectScanBox &&
            kotlin.math.abs(qClamped - lastObjectScanBoxQuotaFrac) < 1e-3f &&
            gateEnabled == lastObjectScanBoxGateEnabled
        ) return
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val vh = vio
            if (vh != 0L) {
                if (anchor != null) {
                    NativeLib.nativeVioSetObjectScanBox(
                        vh,
                        anchor.wx, anchor.wy, anchor.wz,
                        anchor.halfX, anchor.halfY, anchor.halfZ,
                        anchor.yawRad,
                        qClamped,
                        gateEnabled,
                        true,
                    )
                } else {
                    NativeLib.nativeVioSetObjectScanBox(
                        vh, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, qClamped, gateEnabled, false,
                    )
                }
                lastObjectScanBox = anchor
                lastObjectScanBoxQuotaFrac = qClamped
                lastObjectScanBoxGateEnabled = gateEnabled
                lastObjectScanBoxSet = true
                if (anchor == null || !gateEnabled) {
                    object3DGateActive = false
                    object3DGateDemoted = 0
                } else {
                    if (!object3DGateActive) {
                        userTrackRoiInCount = 0
                        userTrackRoiTotalCount = 0
                    }
                    object3DGateActive = true
                }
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
        synchronized(visualDispatchLock) { pendingStereoPair = null }
        visualHandler = null
        visualThread?.quitSafely()
        try { visualThread?.join(1500) } catch (_: InterruptedException) {}
        visualThread = null
        readyAsyncNpu.set(null)
        npuHandler = null
        npuThread?.quitSafely()
        try { npuThread?.join(1500) } catch (_: InterruptedException) {}
        npuThread = null
        npuBusy.set(false)
        synchronized(visualLock) { /* ensure any in-flight visual job finished before freeing native handles */ }
        cam1DownsampleExec?.shutdownNow()
        cam1DownsampleExec = null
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
            accelRingHead = 0
            accelRingCount = 0
            gyroQueueHead = 0
            gyroQueueCount = 0
            haveAccel = false
            haveGyro = false
            accelTs = 0.0
            accelPrevTs = -1.0
            gyroTs = 0.0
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
        userTrackRoiInCount = 0
        userTrackRoiTotalCount = 0
        object3DGateDemoted = 0
        object3DGateActive = false
        lastObjectScanBoxSet = false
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
        lastNpuDetectTsSec = -1.0
        kltStreakSinceNpu = 0
        lastSyncedTotalTracks = 0
        npuFrameCount = 0
        kltInterleavedCount = 0
        hzWinStartSec = -1.0
        hzWinFrames = 0
        measuredVisualHz = 0.0
        imuAccelEvents = 0L
        imuGyroEvents = 0L
        imuFed = 0L
        imuRejected = 0L
        lastAccelNorm = 0.0
        released = true
        if (ACTIVE === this) ACTIVE = null
    }

    data class GlobalVisualBaResult(
        val accepted: Boolean,
        val deltas6DoF: DoubleArray?,
        val jsonReport: String?,
        val summary: String?,
        val optPointsWorldM: FloatArray? = null,
    )

    companion object {
        private val PROCESS_LOCK = Any()
        @Volatile private var ACTIVE: VioRunner? = null
        @Volatile private var appCtxRef: Context? = null
        @Volatile private var offlineFp16Configured = false
        private val OFFLINE_FP16_LOCK = Any()
        private const val TAG = "VioRunner"

        /**
         * Ensures the unquantized FP16 offline BA models (`raco_offline_fp16.tflite`,
         * `aliked_desc_fp16.tflite`, `lightglue_plus_fp16.tflite`) and `xfeat_desc.tflite`
         * are unpacked on disk and registered with native `OfflineRacoAlikedLg` (lazy-loaded
         * only when Pre-Scan BA Lock or Post-Scan Global BA actually runs).
         */
        fun ensureOfflineFp16ModelsConfigured(ctx: Context?): Boolean {
            if (offlineFp16Configured) return true
            val c = ctx?.applicationContext ?: appCtxRef ?: return false
            if (!NativeLib.hasSuperVins) return false
            synchronized(OFFLINE_FP16_LOCK) {
                if (offlineFp16Configured) return true
                return runCatching {
                    val raco = AssetCopy.ensure(c, "raco_offline_fp16.tflite", File(c.filesDir, "v2_896_fp16_raco_offline.tflite"))
                    val aliked = AssetCopy.ensure(c, "aliked_desc_fp16.tflite", File(c.filesDir, "v3_896_fp32gpu_aliked_desc.tflite"))
                    val lg = AssetCopy.ensure(c, "lightglue_plus_fp16.tflite", File(c.filesDir, "v1_fp16_lightglue_plus.tflite"))
                    val xfeat = AssetCopy.ensure(c, "xfeat_desc.tflite", File(c.filesDir, "v1_w8a16_xfeat_desc.tflite"))
                    runCatching { File(c.filesDir, "v1_fp16_raco_offline.tflite").delete() }
                    runCatching { File(c.filesDir, "v1_fp16_aliked_desc.tflite").delete() }
                    runCatching { File(c.filesDir, "v2_896_fp16_aliked_desc.tflite").delete() }
                    NativeLib.nativeConfigureOfflineFp16Models(
                        c.applicationInfo.nativeLibraryDir,
                        raco.absolutePath,
                        aliked.absolutePath,
                        lg.absolutePath,
                        xfeat.absolutePath,
                    )
                    offlineFp16Configured = true
                    Log.i(
                        TAG,
                        "Offline FP16 BA models staged: raco=${raco.length() / 1024}KB aliked=${aliked.length() / 1024}KB lg+=${lg.length() / 1024}KB",
                    )
                    true
                }.onFailure {
                    Log.w(TAG, "Offline FP16 BA model staging failed (falling back to 64-D BA)", it)
                }.getOrDefault(false)
            }
        }
        const val GW = 640
        const val GH = 480
        const val PYR_W = 960
        const val PYR_H = 720
        const val HI_PYR_W = 1920
        const val HI_PYR_H = 1440
        internal val DEFAULT_DETECTOR_MODE: VioDetectorMode = VioDetectorMode.XFEAT
        internal val CALIBRATION_DETECTOR_MODE: VioDetectorMode = VioDetectorMode.RACO_COV
        internal const val RACO_DISK_PREFIX = "v8_w8a16_"
        private const val RACO_COV_CACHE_TOKEN = "raco_cov_v8_w8a16_i16"
        internal const val DEFAULT_VIO_MAX_FEATURES = 200
        internal const val DEFAULT_VIO_MAX_TRACKS = 200
        internal const val VISUAL_FRAME_MIN_DT_SEC = 0.030
        internal const val VISUAL_FRAME_MIN_DT_60HZ_SEC = 0.0135
        internal const val MAX_PENDING_PAIR_AGE_MS = 30.0
        internal const val MAX_PENDING_PAIR_AGE_60HZ_MS = 24.0
        internal const val MIN_TRACKS_FOR_60HZ_KLT = 75
        internal const val MAX_INTERLEAVED_KLT_FRAMES_60HZ = 2
        internal const val MAX_NPU_REFRESH_GAP_60HZ_SEC = 0.145
        internal const val MAX_NPU_REFRESH_GAP_30HZ_SEC = 0.220
        private val EMPTY_FLOAT_ARRAY = FloatArray(0)

        internal fun maxNpuRefreshGapSecForHz(targetHz: Int): Double =
            if (targetHz >= 45) MAX_NPU_REFRESH_GAP_60HZ_SEC else MAX_NPU_REFRESH_GAP_30HZ_SEC

        internal fun minTracksFor60HzKlt(maxTracks: Int): Int =
            ((maxTracks.coerceAtLeast(20) * 3) / 8).coerceIn(20, MIN_TRACKS_FOR_60HZ_KLT)

        internal fun minVisualDtForHz(targetHz: Int): Double =
            if (targetHz >= 45) VISUAL_FRAME_MIN_DT_60HZ_SEC else VISUAL_FRAME_MIN_DT_SEC

        internal fun maxPendingAgeMsForHz(targetHz: Int): Double =
            if (targetHz >= 45) MAX_PENDING_PAIR_AGE_60HZ_MS else MAX_PENDING_PAIR_AGE_MS

        internal fun shouldUseInterleavedKltFrame(
            targetHz: Int,
            isInitialized: Boolean,
            prevTrackedCount: Int,
            lastNpuTsSec: Double,
            candidateTsSec: Double,
            nearLoopSnapshot: Boolean,
            kltSinceLastNpu: Int = 0,
            maxKltFrames: Int = MAX_INTERLEAVED_KLT_FRAMES_60HZ,
            minTracks: Int = MIN_TRACKS_FOR_60HZ_KLT,
            detectorMode: VioDetectorMode = DEFAULT_DETECTOR_MODE,
        ): Boolean =
            detectorMode != VioDetectorMode.XFEAT &&
                targetHz >= 24 &&
                isInitialized &&
                prevTrackedCount >= minTracks &&
                (!nearLoopSnapshot || kltSinceLastNpu < 1) &&
                kltSinceLastNpu in 0 until maxKltFrames &&
                lastNpuTsSec >= 0.0 &&
                candidateTsSec.isFinite() &&
                candidateTsSec > lastNpuTsSec &&
                (candidateTsSec - lastNpuTsSec) <= maxNpuRefreshGapSecForHz(targetHz)

        /**
         * True when `vio-vis` can continue running non-blocking 30/60 Hz `stereo0` KLT while `vio-npu`
         * pipelines `RaCo` + `XFeatDesc` asynchronously in parallel (RaCo calibration modes only;
         * always false when RaCo is OFF in pure 60 fps NPU `XFEAT` live VIO / laser capture).
         */
        internal fun shouldPipelineAsyncNpu(
            targetHz: Int,
            isInitialized: Boolean,
            prevTrackedCount: Int,
            lastNpuTsSec: Double,
            candidateTsSec: Double,
            minTracks: Int = MIN_TRACKS_FOR_60HZ_KLT,
            detectorMode: VioDetectorMode = DEFAULT_DETECTOR_MODE,
        ): Boolean =
            detectorMode != VioDetectorMode.XFEAT &&
                targetHz >= 24 &&
                isInitialized &&
                prevTrackedCount >= minTracks &&
                lastNpuTsSec >= 0.0 &&
                candidateTsSec.isFinite() &&
                candidateTsSec > lastNpuTsSec &&
                (candidateTsSec - lastNpuTsSec) <= maxNpuRefreshGapSecForHz(targetHz)

        /** True when idle `vio-npu` should grab [candidateTsSec] as the next background NPU anchor. */
        internal fun shouldLaunchAsyncNpuJob(
            npuBusy: Boolean,
            hasReadyAsync: Boolean,
            lastLaunchTsSec: Double,
            candidateTsSec: Double,
        ): Boolean =
            !npuBusy &&
                !hasReadyAsync &&
                candidateTsSec.isFinite() &&
                (lastLaunchTsSec < 0.0 || candidateTsSec > lastLaunchTsSec + 1e-4)

        /** Resolves dynamic stereo pyramid `(width, height)` (`1920x1440` when UW width >= 1440, else `960x720`). */
        internal fun resolveStereoPyrDims(uwWidth: Int): Pair<Int, Int> =
            if (uwWidth >= 1440) HI_PYR_W to HI_PYR_H else PYR_W to PYR_H

        /** Exact `supervins_stereo.yaml` keys parsed by `supervins_config.h`. */
        internal fun formatStereoPyrYamlLines(pyrW: Int, pyrH: Int): String =
            "stereo_pyr_width: $pyrW\nstereo_pyr_height: $pyrH\n"

        /**
         * Prepares an incoming grayscale plane (`srcW x srcH` with [srcStride]) at target stereo pyramid
         * resolution `[dstW x dstH]`:
         * - Zero-copy pass-through when exact `dstW x dstH` with packed stride (`srcStride == dstW`).
         * - Row-by-row stride strip (zero resampling loss!) when `srcW == dstW && srcH == dstH` with padded stride.
         * - Native NEON / pixel-centred bilinear resize otherwise.
         */
        internal fun stripOrResizeToStereoPyr(
            src: ByteArray,
            srcStride: Int,
            srcW: Int,
            srcH: Int,
            dstPool: ByteArray,
            dstW: Int,
            dstH: Int,
            useNative: Boolean = false,
        ): ByteArray {
            val needBytes = dstW * dstH
            if (srcW == dstW && srcH == dstH) {
                if (srcStride == dstW && src.size == needBytes) {
                    return src
                }
                if (srcStride >= dstW && dstPool.size >= needBytes &&
                    src.size >= (srcH - 1) * srcStride + srcW
                ) {
                    if (srcStride == dstW) {
                        System.arraycopy(src, 0, dstPool, 0, needBytes)
                    } else {
                        for (row in 0 until dstH) {
                            System.arraycopy(src, row * srcStride, dstPool, row * dstW, dstW)
                        }
                    }
                    return dstPool
                }
            }
            if (useNative && dstPool.size == needBytes &&
                NativeLib.nativeDownsampleGray(src, srcStride, srcW, srcH, dstPool, dstW, dstH)
            ) {
                return dstPool
            }
            return bilinearDownsampleY(src, srcStride, srcW, srcH, dstW, dstH)
        }

        /**
         * Solves & frees a standalone native snapshot produced by [snapshotGlobalVisualBa].
         * Safe to invoke on any background thread even after [VioRunner.release] has completed.
         */
        fun solveGlobalVisualBaSnapshot(
            snapHandle: Long,
            outBaPointsPlyPath: String? = null,
            sessionDirPath: String? = null,
            wideToVioTdShiftSec: Double = 0.0,
            preferCnnLaser: Boolean = true,
            preserveVisualScaleForLaser: Boolean = false,
        ): GlobalVisualBaResult? {
            if (snapHandle == 0L) return null
            ensureOfflineFp16ModelsConfigured(appCtxRef)
            val meta = arrayOfNulls<String>(2)
            val deltas = runCatching {
                when {
                    sessionDirPath != null -> NativeLib.nativeGlobalBaSolveAndFreeWithLaser(
                        snapHandle, meta, outBaPointsPlyPath, sessionDirPath, wideToVioTdShiftSec,
                        preferCnnLaser, preserveVisualScaleForLaser,
                    )
                    outBaPointsPlyPath != null -> NativeLib.nativeGlobalBaSolveAndFreeWithPly(
                        snapHandle, meta, outBaPointsPlyPath,
                    )
                    else -> NativeLib.nativeGlobalBaSolveAndFree(snapHandle, meta)
                }
            }.onFailure {
                Log.w(TAG, "Offline 6-DoF Global RaCo BA failed", it)
            }.getOrNull()
            val json = meta[0]?.takeIf { it.isNotBlank() }
            val summary = meta[1]?.takeIf { it.isNotBlank() }
            val ok = deltas != null && deltas.size >= 16
            return GlobalVisualBaResult(
                accepted = ok,
                deltas6DoF = if (ok) deltas else null,
                jsonReport = json,
                summary = if (ok) summary else null,
            )
        }

        /**
         * Fast live-safe pure-visual 6-DoF Global BA on already-extracted live RaCo + 64-D XFeat
         * keyframes (zero GPU FP32 / HTP conflict while 30 Hz live VIO is running; ~1.5-3 s).
         * Used by [VioOrbitLaserCalibrator] to eliminate live VIO drift before fitting the rigid laser plane.
         */
        fun solveFastLiveGlobalBaSnapshot(snapHandle: Long): GlobalVisualBaResult? {
            if (snapHandle == 0L) return null
            val meta = arrayOfNulls<String>(2)
            val ptsHolder = arrayOfNulls<FloatArray>(1)
            val deltas = runCatching {
                NativeLib.nativeGlobalBaSolveFastWithPointsAndFree(snapHandle, meta, ptsHolder)
            }.onFailure {
                Log.w(TAG, "Fast live 6-DoF Global BA failed", it)
            }.getOrNull()
            val json = meta[0]?.takeIf { it.isNotBlank() }
            val summary = meta[1]?.takeIf { it.isNotBlank() }
            val ok = deltas != null && deltas.size >= 16
            return GlobalVisualBaResult(
                accepted = ok,
                deltas6DoF = if (ok) deltas else null,
                jsonReport = json,
                summary = if (ok) summary else null,
                optPointsWorldM = if (ok) ptsHolder[0] else null,
            )
        }

        /**
         * Runs full-accuracy 2-Stage Coarse->Fine Cross-Sweep Laser Point-to-Plane 6-DoF
         * trajectory refinement on a BA-polished session, returning packed 6-DoF SE(3) knots
         * directly consumable by [VioLoopTrajectoryPolisher.applyLaserP2PlDeltas].
         */
        fun refineLaserCrossSweepP2Pl(
            sessionDirPath: String,
            preferCnnLaser: Boolean = true,
            wideToVioTdShiftSec: Double = 0.0,
            overridePlane4: DoubleArray? = null,
        ): GlobalVisualBaResult? {
            val meta = arrayOfNulls<String>(2)
            val deltas = runCatching {
                NativeLib.nativeRefineLaserCrossSweepP2Pl(
                    sessionDirPath, preferCnnLaser, wideToVioTdShiftSec, overridePlane4, meta,
                )
            }.onFailure {
                Log.w(TAG, "Cross-sweep laser P2Pl refinement failed", it)
            }.getOrNull()
            val json = meta[0]?.takeIf { it.isNotBlank() }
            val summary = meta[1]?.takeIf { it.isNotBlank() }
            val ok = deltas != null && deltas.size >= 16
            return GlobalVisualBaResult(
                accepted = ok,
                deltas6DoF = if (ok) deltas else null,
                jsonReport = json,
                summary = summary,
            )
        }

        fun freeGlobalVisualBaSnapshot(snapHandle: Long) {
            if (snapHandle != 0L) runCatching { NativeLib.nativeGlobalBaFree(snapHandle) }
        }

        /**
         * Pure decision rule for the 1-slot pending stereo handoff: rescues a fresh Tick-3 pair
         * that arrived while `vio-vis` was finishing its previous frame, while rejecting stale or
         * sub-cadence pairs so latency never accumulates.
         */
        /**
         * Resolves per-frame `cam0` focus-breathing + VCM principal-point correction when Wide is
         * the primary VIO camera (`stereoVioCamera == null`). Fixed-focus UW returns IDENTITY.
         */
        /**
         * Pure rule deciding whether to preserve `VioLoopCloser` keyframes and staged pre-scan
         * HD photos when starting a scan session (enabling 3D Scan Box framing and Fusion HD
         * photo passes before tapping Start scan).
         */
        internal fun shouldPreservePreScanMemory(
            targetBoxLocked: Boolean,
            loopAnchorCount: Int = 0,
            preScanVioActive: Boolean = false,
            hasPreScanPhotos: Boolean = false,
        ): Boolean {
            if (targetBoxLocked) return true
            if (hasPreScanPhotos) return true
            if (preScanVioActive && loopAnchorCount >= 3) return true
            return false
        }

        internal fun resolveCam0FocusCorrection(
            cam0IsAutofocusWide: Boolean,
            cam0FocusDiopters: Float,
            model: FocusIntrinsicsModel?,
            w: Int = GW,
            h: Int = GH,
        ): FocusIntrinsicsModel.FrameCorrection {
            if (!cam0IsAutofocusWide || !cam0FocusDiopters.isFinite()) {
                return FocusIntrinsicsModel.FrameCorrection.IDENTITY
            }
            return model?.correctionAt(cam0FocusDiopters.toDouble(), w, h)
                ?: FocusIntrinsicsModel.FrameCorrection.IDENTITY
        }

        internal fun shouldRescuePendingPair(
            lastDispatchSec: Double,
            pendingTsSec: Double,
            pendingAgeMs: Double,
            targetHz: Int = AppSettings.DEFAULT_VIO_TARGET_HZ,
        ): Boolean {
            val maxAgeMs = maxPendingAgeMsForHz(targetHz)
            if (!pendingAgeMs.isFinite() || pendingAgeMs < 0.0 || pendingAgeMs > maxAgeMs) {
                return false
            }
            if (!pendingTsSec.isFinite()) return false
            return lastDispatchSec < 0.0 || (pendingTsSec - lastDispatchSec) >= minVisualDtForHz(targetHz)
        }
        internal const val UW_OVERRIDE_MARKER = "# stereo_uw_override"
        private val CONFIGS = listOf("estimator_config.yaml", "kalibr_imu_chain.yaml", "kalibr_imucam_chain.yaml")

        /** Loads Kalibr-calibrated Ultrawide intrinsics from `files/live_intrinsics_uw.json` when installed. */
        internal fun loadCalibratedUwIntrinsics(filesDir: File, expectedCameraId: String = ""): IntrinsicsGuess? {
            val f = File(filesDir, "live_intrinsics_uw.json")
            if (!f.isFile || f.length() < 20L) return null
            return runCatching {
                val o = org.json.JSONObject(f.readText())
                if (!o.optBoolean("calibrated", true)) return@runCatching null
                val savedId = o.optString("camera_id", "")
                if (expectedCameraId.isNotBlank() && savedId.isNotBlank() && savedId != expectedCameraId) {
                    Log.w(TAG, "Ignoring live_intrinsics_uw.json camera_id=$savedId != active UW $expectedCameraId")
                    return@runCatching null
                }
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

        /**
         * Resolves `T_cam1_imu` so the inter-camera stereo baseline `||t_c1_c0||` between `cam0`
         * and `cam1` matches the fixed hardware lens gap [fixedBaselineMeters] (when valid >= 3 mm),
         * while preserving `R_cam1_imu`, `T_cam0_imu`, and the calibrated epipolar direction.
         */
        internal fun resolveStereoCam1FromImu(
            tCam0Imu: DoubleArray,
            tCam1ImuRaw: DoubleArray,
            fixedBaselineMeters: Double,
        ): DoubleArray {
            if (tCam0Imu.size < 16 || tCam1ImuRaw.size < 16) return tCam1ImuRaw
            if (!fixedBaselineMeters.isFinite() || fixedBaselineMeters < 0.003) return tCam1ImuRaw
            val tC1FromC0 = StereoCameraRig.mul4x4(tCam1ImuRaw, StereoCameraRig.invertSe3(tCam0Imu))
            val tC1FromC0Pinned = StereoCameraRig.pinTransformBaseline(tC1FromC0, fixedBaselineMeters)
            return StereoCameraRig.mul4x4(tC1FromC0Pinned, tCam0Imu)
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

        /** Normalized `[u0, v0, fracW, fracH]` effective active-array crop rectangle for a Camera2 [crop]. */
        internal fun normalizedCropRect(
            crop: CreStereoRunner.StreamCrop?,
            fallbackW: Double = 1.0,
            fallbackH: Double = 1.0,
        ): DoubleArray {
            var u0 = 0.0
            var v0 = 0.0
            var fracW = 1.0
            var fracH = 1.0
            if (crop != null) {
                if (crop.cropWidth > 0 && crop.cropHeight > 0) {
                    val aw = fallbackW.coerceAtLeast(1.0)
                    val ah = fallbackH.coerceAtLeast(1.0)
                    val aaW = when {
                        crop.activeWidth > 0 -> crop.activeWidth.toDouble()
                        crop.cropLeft + crop.cropWidth > aw * 1.01 -> (crop.cropLeft * 2 + crop.cropWidth).toDouble()
                        else -> aw
                    }.coerceAtLeast(1.0)
                    val aaH = when {
                        crop.activeHeight > 0 -> crop.activeHeight.toDouble()
                        crop.cropTop + crop.cropHeight > ah * 1.01 -> (crop.cropTop * 2 + crop.cropHeight).toDouble()
                        else -> ah
                    }.coerceAtLeast(1.0)
                    val cu0 = (crop.cropLeft.toDouble() / aaW).coerceIn(0.0, 1.0)
                    val cv0 = (crop.cropTop.toDouble() / aaH).coerceIn(0.0, 1.0)
                    val cw = (crop.cropWidth.toDouble() / aaW).coerceIn(1e-4, (1.0 - cu0).coerceAtLeast(1e-4))
                    val ch = (crop.cropHeight.toDouble() / aaH).coerceIn(1e-4, (1.0 - cv0).coerceAtLeast(1e-4))
                    if (cw < 0.99 || ch < 0.99 || cu0 > 0.005 || cv0 > 0.005) {
                        u0 = cu0
                        v0 = cv0
                        fracW = cw
                        fracH = ch
                    }
                }
                if (crop.zoomRatio.isFinite() && crop.zoomRatio > 1.005f) {
                    val z = crop.zoomRatio.toDouble()
                    val newW = fracW / z
                    val newH = fracH / z
                    u0 += (fracW - newW) * 0.5
                    v0 += (fracH - newH) * 0.5
                    fracW = newW
                    fracH = newH
                }
            }
            return doubleArrayOf(u0, v0, fracW, fracH)
        }

        /** Effective active-array width fraction (`1.0` when uncropped, e.g. `0.683` for Fold5 Logical 0 UW). */
        internal fun effectiveCropFractionW(crop: CreStereoRunner.StreamCrop?): Double =
            normalizedCropRect(crop)[2]

        /** True when [a] and [b] represent the same effective active-array crop within `0.1%` (so null == full uncropped). */
        internal fun cropsEquivalent(
            a: CreStereoRunner.StreamCrop?,
            b: CreStereoRunner.StreamCrop?,
        ): Boolean {
            val ra = normalizedCropRect(a)
            val rb = normalizedCropRect(b)
            for (i in 0 until 4) {
                if (kotlin.math.abs(ra[i] - rb[i]) > 1e-3) return false
            }
            return true
        }

        /**
         * Exact pixel-centre intrinsics scaling composing an optional Camera2 HAL [crop]
         * (`SCALER_CROP_REGION` + `CONTROL_ZOOM_RATIO`) before mapping to `[dstW, dstH]`.
         */
        internal fun scaleIntrinsicsWithCrop(
            fx: Double, fy: Double, cx: Double, cy: Double,
            srcW: Double, srcH: Double, dstW: Double = 640.0, dstH: Double = 480.0,
            crop: CreStereoRunner.StreamCrop? = null,
        ): DoubleArray {
            val r = normalizedCropRect(crop, srcW, srcH)
            val cropL = r[0] * srcW
            val cropT = r[1] * srcH
            val cropW = (r[2] * srcW).coerceAtLeast(1.0)
            val cropH = (r[3] * srcH).coerceAtLeast(1.0)
            val sx = dstW / cropW
            val sy = dstH / cropH
            return doubleArrayOf(
                fx * sx,
                fy * sy,
                (cx - cropL + 0.5) * sx - 0.5,
                (cy - cropT + 0.5) * sy - 0.5,
            )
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

        /** Linearly interpolates accelerometer onto the exact gyro timestamp [ts] with strict [0, 1] clamping (no extrapolation). */
        internal fun interpolateAccelToGyro(
            aPrev: FloatArray, tPrev: Double, aCur: FloatArray, tCur: Double, ts: Double, out: FloatArray,
        ) {
            val dt = tCur - tPrev
            if (tPrev > 0.0 && dt > 1e-5 && dt < 0.05 && abs(ts - tCur) < 0.025) {
                val alpha = ((ts - tPrev) / dt).coerceIn(0.0, 1.0).toFloat()
                out[0] = aPrev[0] + (aCur[0] - aPrev[0]) * alpha
                out[1] = aPrev[1] + (aCur[1] - aPrev[1]) * alpha
                out[2] = aPrev[2] + (aCur[2] - aPrev[2]) * alpha
            } else {
                out[0] = aCur[0]; out[1] = aCur[1]; out[2] = aCur[2]
            }
        }

        const val DEFAULT_USER_TRACK_ROI_QUOTA = 0.70f

        fun clearNativeUserTrackRoi() {
            if (NativeLib.hasSuperVins) {
                NativeLib.nativeVioSetUserTrackRoi(0f, 0f, 0f, 0f, DEFAULT_USER_TRACK_ROI_QUOTA, false)
            }
        }

        /**
         * Maps a Wide-viewfinder rectangle in normalized Wide sensor coordinates `[nx0..nx1, ny0..ny1]`
         * into canonical `640x480` VIO cam0 coordinates `[x0, y0, x1, y1]`.
         *
         * In Mono-Wide VIO mode (`stereoVioCamera == null`), maps 1:1 onto `[0..640, 0..480]`.
         * In Ultrawide VIO mode (`stereoVioCamera != null`), projects 8 perimeter samples at working
         * distance [refDepthM] through Wide intrinsics -> `tUwFromWide` -> distorted UW `640x480`
         * intrinsics so the native 70%+ quota aligns accurately with the physical object inside the
         * Wide viewfinder square.
         */
        internal fun mapWideNormRectToVio640(
            nx0: Float,
            ny0: Float,
            nx1: Float,
            ny1: Float,
            wideGuess: IntrinsicsGuess?,
            stereoVioCamera: StereoVioCamera?,
            calibratedUwIntrinsics: IntrinsicsGuess? = null,
            refDepthM: Double = 0.35,
            uwFallbackCrop: Float = 0.66f,
        ): FloatArray {
            val a0 = minOf(nx0, nx1).coerceIn(0f, 1f)
            val a1 = maxOf(nx0, nx1).coerceIn(0f, 1f)
            val b0 = minOf(ny0, ny1).coerceIn(0f, 1f)
            val b1 = maxOf(ny0, ny1).coerceIn(0f, 1f)
            if (stereoVioCamera == null) {
                return floatArrayOf(a0 * GW, b0 * GH, a1 * GW, b1 * GH)
            }
            val uwG = calibratedUwIntrinsics ?: stereoVioCamera.uwIntrinsics
            if (wideGuess != null &&
                wideGuess.fx > 10.0 && wideGuess.fy > 10.0 &&
                wideGuess.width > 100.0 && wideGuess.height > 100.0 &&
                uwG.fx > 10.0 && uwG.fy > 10.0 &&
                uwG.width > 100.0 && uwG.height > 100.0 &&
                stereoVioCamera.tUwFromWide.size >= 16
            ) {
                val wideCam = StereoLaserTriangulator.CameraModel(
                    width = wideGuess.width.toInt(),
                    height = wideGuess.height.toInt(),
                    fx = wideGuess.fx,
                    fy = wideGuess.fy,
                    cx = wideGuess.cx,
                    cy = wideGuess.cy,
                    dist = wideGuess.dist,
                )
                val uwScaled = scaleIntrinsicsForVio(
                    uwG.fx, uwG.fy, uwG.cx, uwG.cy, uwG.width, uwG.height, GW.toDouble(), GH.toDouble(),
                )
                val uwCam640 = StereoLaserTriangulator.CameraModel(
                    width = GW,
                    height = GH,
                    fx = uwScaled[0],
                    fy = uwScaled[1],
                    cx = uwScaled[2],
                    cy = uwScaled[3],
                    dist = uwG.dist,
                )
                val zM = if (refDepthM.isFinite()) refDepthM.coerceIn(0.12, 2.0) else 0.35
                val am = 0.5f * (a0 + a1)
                val bm = 0.5f * (b0 + b1)
                val sNx = floatArrayOf(a0, am, a1, a1, a1, am, a0, a0)
                val sNy = floatArrayOf(b0, b0, b0, bm, b1, b1, b1, bm)
                val ray = DoubleArray(2)
                val uv = DoubleArray(2)
                var minU = Double.POSITIVE_INFINITY
                var minV = Double.POSITIVE_INFINITY
                var maxU = Double.NEGATIVE_INFINITY
                var maxV = Double.NEGATIVE_INFINITY
                var valid = 0
                for (i in sNx.indices) {
                    val uW = sNx[i].toDouble() * wideGuess.width
                    val vW = sNy[i].toDouble() * wideGuess.height
                    StereoLaserTriangulator.undistortPixel(uW, vW, wideCam, ray)
                    if (StereoLaserTriangulator.projectWideRayPointToUw(
                            ray[0], ray[1], zM, stereoVioCamera.tUwFromWide, uwCam640, uv,
                        )
                    ) {
                        if (uv[0] < minU) minU = uv[0]
                        if (uv[0] > maxU) maxU = uv[0]
                        if (uv[1] < minV) minV = uv[1]
                        if (uv[1] > maxV) maxV = uv[1]
                        valid++
                    }
                }
                if (valid >= 4) {
                    val x0 = minU.coerceIn(0.0, GW.toDouble()).toFloat()
                    val y0 = minV.coerceIn(0.0, GH.toDouble()).toFloat()
                    val x1 = maxU.coerceIn(0.0, GW.toDouble()).toFloat()
                    val y1 = maxV.coerceIn(0.0, GH.toDouble()).toFloat()
                    if (x1 - x0 >= 12f && y1 - y0 >= 12f) {
                        return floatArrayOf(x0, y0, x1, y1)
                    }
                }
            }
            val c = uwFallbackCrop.coerceIn(0.45f, 1.0f)
            val offX = 0.5f * (1f - c) * GW
            val offY = 0.5f * (1f - c) * GH
            return floatArrayOf(
                (offX + a0 * c * GW).coerceIn(0f, GW.toFloat()),
                (offY + b0 * c * GH).coerceIn(0f, GH.toFloat()),
                (offX + a1 * c * GW).coerceIn(0f, GW.toFloat()),
                (offY + b1 * c * GH).coerceIn(0f, GH.toFloat()),
            )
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
