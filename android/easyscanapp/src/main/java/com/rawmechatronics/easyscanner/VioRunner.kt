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
    internal val ctx: Context,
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

    @Volatile internal var vio = 0L
    @Volatile internal var sp = 0L
    internal var sensors: SensorManager? = null
    internal var imuThread: android.os.HandlerThread? = null
    internal var visualThread: android.os.HandlerThread? = null
    @Volatile internal var visualHandler: android.os.Handler? = null
    internal var npuThread: android.os.HandlerThread? = null
    @Volatile internal var npuHandler: android.os.Handler? = null
    internal val npuBusy = AtomicBoolean(false)
    internal var cam1DownsampleExec: java.util.concurrent.ExecutorService? = null
    internal val visualBusy = AtomicBoolean(false)
    internal val visualLock = Any()
    internal val handleLock = ReentrantReadWriteLock()
    internal val imuLock = Any()
    internal val interpAccel = FloatArray(3)
    internal val accel = FloatArray(3)
    internal val gyro = FloatArray(3)
    internal val accelPrev = FloatArray(3)
    internal var accelTs = 0.0
    internal var accelPrevTs = -1.0
    internal var gyroTs = 0.0
    internal var haveAccel = false
    internal var haveGyro = false
    // 32-slot zero-GC accel ring + pending gyro queue for exact bracketed [0, 1] interpolation
    // under Android HAL micro-batching (no 1.5x extrapolation, no stale accel stall feed).
    internal val accelRingTs = DoubleArray(32)
    internal val accelRingX = FloatArray(32)
    internal val accelRingY = FloatArray(32)
    internal val accelRingZ = FloatArray(32)
    internal var accelRingHead = 0
    internal var accelRingCount = 0
    internal val gyroQueueTs = DoubleArray(32)
    internal val gyroQueueX = FloatArray(32)
    internal val gyroQueueY = FloatArray(32)
    internal val gyroQueueZ = FloatArray(32)
    internal var gyroQueueHead = 0
    internal var gyroQueueCount = 0
    // 131,072-slot (~136 s at 480 Hz x 2 sensors) zero-GC raw IMU history ring so guided
    // laser-plane calibrations export full 480 Hz `imu.csv` for Phase 5A True VI-BA on PC.
    internal val imuHistType = ByteArray(IMU_HIST_CAP)
    internal val imuHistTsNs = LongArray(IMU_HIST_CAP)
    internal val imuHistX = FloatArray(IMU_HIST_CAP)
    internal val imuHistY = FloatArray(IMU_HIST_CAP)
    internal val imuHistZ = FloatArray(IMU_HIST_CAP)
    internal var imuHistHead = 0
    internal var imuHistCount = 0
    @Volatile internal var lastImuTs = 0.0
    internal var lastFrameTs = 0.0
    @Volatile internal var lastVisualDispatchTs = -1.0
    @Volatile var targetVioHz: Int = AppSettings.DEFAULT_VIO_TARGET_HZ
        internal set
    @Volatile var measuredVisualHz: Double = 0.0
        internal set
    @Volatile internal var lastNpuDetectTsSec: Double = -1.0
    @Volatile internal var lastAsyncNpuLaunchTsSec: Double = -1.0
    internal var kltStreakSinceNpu: Int = 0
    @Volatile internal var lastSyncedTotalTracks: Int = 0
    internal var npuFrameCount: Int = 0
    internal var kltInterleavedCount: Int = 0
    internal var hzWinStartSec: Double = -1.0
    internal var hzWinFrames: Int = 0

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
    internal var lastVisualFrameTs = -1.0
    internal var poseLogCount = 0
    // IMU path diagnostics: a wrong rate/pairing here corrupts every propagation step.
    internal var imuAccelEvents = 0L
    internal var imuGyroEvents = 0L
    internal var imuFed = 0L
    internal var imuRejected = 0L
    internal var lastAccelNorm = 0.0
    internal var accelStaleSum = 0.0
    internal var gyroStaleSum = 0.0
    internal var staleMax = 0.0
    internal var feedDtSum = 0.0
    internal var lastFedTs = 0.0
    internal var statSamples = 0L
    internal var gyroSum = 0.0
    internal var gyroMax = 0.0
    internal var camOffSum = 0.0
    internal var camOffMin = Double.POSITIVE_INFINITY
    internal var camOffN = 0L
    internal val stPos = DoubleArray(3)
    internal val stVel = DoubleArray(3)
    internal val stBg = DoubleArray(3)
    internal val stBa = DoubleArray(3)
    internal val stQuat = DoubleArray(4)
    internal var frameCount = 0

    @Volatile var initialized = false
        internal set
    /** Monotonic wall-clock ms (`SystemClock.elapsedRealtime`) when [initialized] last became true. */
    @Volatile var initializedAtMs = 0L
        internal set
    /** Set by release(): the native VIO/SuperPoint context is gone and must be recreated. */
    @Volatile var released = false
        internal set
    // Per-stage timing of the VIO front-end (updated in submitFrame, logged by FrameProcessor).
    @Volatile var tYConvMs = 0.0
    @Volatile var tFeatMs = 0.0
    @Volatile var tMaskMs = 0.0
    @Volatile var tFeedMs = 0.0
    @Volatile var lastDetN = 0
    @Volatile var lastSpeedMps = 0.0
    // Live Universal VIO Virtual-Anchor Loop Closure diagnostics (5 cm keyframes + LighterGlue + 4-DoF pose graph).
    @Volatile var loopClosureEnabled = true
        internal set
    @Volatile var kfDistMm = 25.0f
        internal set
    @Volatile var kfAngleDeg = 7.0f
        internal set
    @Volatile var kfHeartbeatSec = 0.80f
        internal set
    @Volatile var loopAnchorCount = 0
        internal set
    @Volatile var loopClosureCount = 0
        internal set
    @Volatile var loopLastInliers = 0
        internal set
    @Volatile var loopDriftMm = 0f
        internal set
    @Volatile var loopDriftYawDeg = 0f
        internal set
    internal val loopStatusBuf = FloatArray(6)
    /** True once on-phone 6-DoF Global BA has locked pre-scan keyframes as fixed anchors in C++. */
    @Volatile var localMapBaLocked = false
        internal set
    /** Number of pre-scan keyframes pinned as fixed 6-DoF anchors by [lockPreScanMapWithGlobalBa]. */
    @Volatile var baLockedKfCount = 0
        internal set
    /** Number of high-accuracy BA 3D anchor points written into pinned keyframes. */
    @Volatile var baLockedPointCount = 0
        internal set
    internal val baLockStatusBuf = IntArray(2)

    /** Calibrated Kalibr shutter-midpoint offset `td_UW - td_Wide` (seconds) for stereo laser sync. */
    @Volatile var stereoUwMinusWideTdSec: Double = 0.0
        internal set
    @Volatile internal var zuptActiveCached: Boolean = false
    @Volatile var zuptEnabledCached: Boolean = true
        internal set
    @Volatile internal var rebootEpochCached: Int = 0
    @Volatile internal var liveTdSecCached: Double = 0.0
    @Volatile internal var gravCam0Cached: DoubleArray = doubleArrayOf(0.0, 0.0, 1.0)
    @Volatile internal var stereoObsCached: Int = 0
    @Volatile internal var landmarkCountCached: Int = 0
    @Volatile var lastLgMatches: Int = 0
        internal set
    @Volatile var lastLgMs: Double = 0.0
        internal set
    @Volatile internal var fgKeepMask: BooleanArray? = null
    @Volatile internal var fgKeepW: Int = 0
    @Volatile internal var fgKeepH: Int = 0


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


    /** Optional CREStereo foreground keep-mask for Markerless Turntable background suppression. */
    fun setForegroundKeepMask(mask: BooleanArray?, w: Int, h: Int) {
        fgKeepMask = mask
        fgKeepW = if (mask != null) w else 0
        fgKeepH = if (mask != null) h else 0
    }
    /**
     * Snapshots the recent 480 Hz IMU ring buffer into standard `imu.csv` (`type,ts_ns,x,y,z`)
     * for Phase 5A True VI-BA during Guided Laser Plane Calibration on PC.
     * Holds [imuLock] only for the fast primitive array copy (< 1 ms), then writes off-lock.
     */
    fun exportRecentImuCsv(outFile: File): Int {
        val count: Int
        val types: ByteArray
        val tsNs: LongArray
        val xs: FloatArray
        val ys: FloatArray
        val zs: FloatArray
        synchronized(imuLock) {
            count = imuHistCount
            if (count < 200) return 0
            types = ByteArray(count)
            tsNs = LongArray(count)
            xs = FloatArray(count)
            ys = FloatArray(count)
            zs = FloatArray(count)
            val start = (imuHistHead - count + IMU_HIST_CAP) and IMU_HIST_MASK
            val firstLen = minOf(count, IMU_HIST_CAP - start)
            System.arraycopy(imuHistType, start, types, 0, firstLen)
            System.arraycopy(imuHistTsNs, start, tsNs, 0, firstLen)
            System.arraycopy(imuHistX, start, xs, 0, firstLen)
            System.arraycopy(imuHistY, start, ys, 0, firstLen)
            System.arraycopy(imuHistZ, start, zs, 0, firstLen)
            val rem = count - firstLen
            if (rem > 0) {
                System.arraycopy(imuHistType, 0, types, firstLen, rem)
                System.arraycopy(imuHistTsNs, 0, tsNs, firstLen, rem)
                System.arraycopy(imuHistX, 0, xs, firstLen, rem)
                System.arraycopy(imuHistY, 0, ys, firstLen, rem)
                System.arraycopy(imuHistZ, 0, zs, firstLen, rem)
            }
        }
        outFile.parentFile?.mkdirs()
        val tmp = File(outFile.parentFile, "${outFile.name}.tmp")
        val sb = StringBuilder(64)
        java.io.BufferedWriter(
            java.io.OutputStreamWriter(java.io.FileOutputStream(tmp), Charsets.UTF_8),
            64 * 1024,
        ).use { w ->
            w.write("type,ts_ns,x,y,z\n")
            for (i in 0 until count) {
                sb.setLength(0)
                sb.append(if (types[i].toInt() == 0) 'a' else 'g').append(',')
                sb.append(tsNs[i]).append(',')
                sb.append(xs[i]).append(',')
                sb.append(ys[i]).append(',')
                sb.append(zs[i]).append('\n')
                w.write(sb.toString())
            }
        }
        if (!tmp.renameTo(outFile)) {
            tmp.copyTo(outFile, overwrite = true)
            tmp.delete()
        }
        return count
    }

    /** Start feeding VIO without the warm-up banner (calibration captures). */
    fun startTrackingSilent() { tracking = true }

    /** Pause feeding live camera frames into VIO without destroying keyframes (e.g. during calibration BA solve). */
    fun pauseTracking() { tracking = false }

    /** Center crop fraction (0.50..1.0) applied to Ultrawide before RaCo detection (1.0 = full UW FOV). */
    @Volatile internal var uwFovCrop: Float = AppSettings.DEFAULT_VIO_UW_FOV_CROP
    @Volatile internal var gpuLaserOffloadEnabled: Boolean = true
    @Volatile internal var gpuLaserOffloadExplicit: Boolean = false
    /** Live Camera2 SENSOR_SENSITIVITY (ISO) providers for cam0 (primary VIO) and cam1 (stereo partner). */
    @Volatile var cam0IsoProvider: (() -> Int)? = null
    @Volatile var cam1IsoProvider: (() -> Int)? = null
    @Volatile internal var lastSentCam0Iso: Int = -1
    @Volatile internal var lastSentCam1Iso: Int = -1

    internal fun syncLiveCameraIso(vHandle: Long) {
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
        localMapBaLocked = false
        baLockedKfCount = 0
        baLockedPointCount = 0
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = vio
            if (h != 0L) NativeLib.nativeVioResetLoopMap(h)
        } finally {
            rl.unlock()
        }
    }


    internal val imuNoiseFloor: ZuptCalibration.ImuNoiseFloor? by lazy {
        ZuptCalibration.readImuNoiseFloor(ctx.filesDir)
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
    internal val stableKpOverlayBuf = FloatArray(600)
    /** SuperPoint features submitted this frame (always updated, overlay or not). */
    @Volatile var lastFeatureCount = 0
    /** Active user adjustable viewfinder ROI in canonical 640x480 VIO cam0 pixels `[x0, y0, x1, y1]`, or null when off. */
    @Volatile var activeUserTrackRoi640: FloatArray? = null
        internal set
    /** Submitted/tracked keypoints inside the active 3D Scan Box gate (or legacy ROI) on the latest VIO frame. */
    @Volatile var userTrackRoiInCount = 0
        internal set
    /** Total submitted/tracked keypoints on the latest VIO frame (paired with [userTrackRoiInCount]). */
    @Volatile var userTrackRoiTotalCount = 0
        internal set
    /** Tracks demoted from on-object status because their true 3D depth sits outside the 3D Scan Box. */
    @Volatile var object3DGateDemoted = 0
        internal set
    /** True while the 3D Scan Box point gate is actively filtering VIO features in 3D. */
    @Volatile var object3DGateActive = false
        internal set
    internal val objGateStatsBuf = IntArray(4)
    internal var cachedUwIntrinsicsForRoi: IntrinsicsGuess? = null
    internal var cachedUwIntrinsicsLoaded = false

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
    @Volatile internal var calibrationRaCoActive: Boolean = false
    @Volatile internal var unifiedRaCoActive: Boolean = false
    internal val racoInitInFlight = AtomicBoolean(false)

    /**
     * Switches RaCo-C (`RACO_COV`) ON during Board-Free Laser Calibration when legacy XFeat is loaded.
     * When single-pass Unified RaCo (`xfeat_raco.tflite`) is active, RaCo + 2x2 cov already runs on
     * every 60 Hz frame with zero KLT and zero 14 s legacy model reload.
     */
    fun setCalibrationRaCoActive(active: Boolean) {
        if (unifiedRaCoActive) {
            calibrationRaCoActive = active
            detectorMode = DEFAULT_DETECTOR_MODE
            lastDetectorTag = "RaCo"
            readyAsyncNpu.set(null)
            kltStreakSinceNpu = 0
            return
        }
        if (calibrationRaCoActive == active) {
            val want = if (active) CALIBRATION_DETECTOR_MODE else DEFAULT_DETECTOR_MODE
            if (!active || detectorMode == want) return
        }
        calibrationRaCoActive = active
        if (active) {
            detectorMode = CALIBRATION_DETECTOR_MODE
            lastDetectorTag = CALIBRATION_DETECTOR_MODE.shortLabel
            ensureNpuThreadStarted()
            ensureRaCoCovReadyForCalibration()
        } else {
            detectorMode = DEFAULT_DETECTOR_MODE
            lastDetectorTag = DEFAULT_DETECTOR_MODE.shortLabel
            readyAsyncNpu.set(null)
            kltStreakSinceNpu = 0
        }
    }

    internal fun ensureRaCoCovReadyForCalibration() {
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
    @Volatile internal var vioMaxFeatures: Int = DEFAULT_VIO_MAX_FEATURES
    @Volatile internal var vioMaxTracks: Int = DEFAULT_VIO_MAX_TRACKS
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
    // Primitive ring buffer for camera trail (replaces CopyOnWriteArrayList<FloatArray> to avoid
    // copying a 4000-element Object[] twice per 60 Hz pose query).
    internal val trajectoryLock = Any()
    internal val trajectoryXyz = FloatArray(TRAJECTORY_CAP * 3)
    internal var trajectoryHead = 0
    internal var trajectoryCount = 0
    internal val odometer = VioOdometer()

    internal fun appendTrajectoryPoint(x: Float, y: Float, z: Float) {
        synchronized(trajectoryLock) {
            val idx = if (trajectoryCount < TRAJECTORY_CAP) {
                (trajectoryHead + trajectoryCount++) % TRAJECTORY_CAP
            } else {
                val w = trajectoryHead
                trajectoryHead = (trajectoryHead + 1) % TRAJECTORY_CAP
                w
            }
            val b = idx * 3
            trajectoryXyz[b] = x
            trajectoryXyz[b + 1] = y
            trajectoryXyz[b + 2] = z
        }
    }

    internal fun clearTrajectory() {
        synchronized(trajectoryLock) {
            trajectoryHead = 0
            trajectoryCount = 0
        }
    }
    internal class LaserMaskSnapshot(val px: FloatArray, val w: Int, val h: Int) {
        val hasGrid: Boolean
        val px640: FloatArray
        val cellHead: IntArray
        val ptNext: IntArray

        init {
            val nPts = if (w > 0 && h > 0) px.size / 2 else 0
            if (nPts > 0) {
                val sx = 640f / w
                val sy = 480f / h
                val p640 = FloatArray(nPts * 2)
                val head = IntArray(GRID_W * GRID_H) { -1 }
                val next = IntArray(nPts)
                for (i in 0 until nPts) {
                    val lx = px[i * 2] * sx
                    val ly = px[i * 2 + 1] * sy
                    p640[i * 2] = lx
                    p640[i * 2 + 1] = ly
                    val cx = (lx.toInt() shr 4).coerceIn(0, GRID_W - 1)
                    val cy = (ly.toInt() shr 4).coerceIn(0, GRID_H - 1)
                    val cell = cy * GRID_W + cx
                    next[i] = head[cell]
                    head[cell] = i
                }
                hasGrid = true
                px640 = p640
                cellHead = head
                ptNext = next
            } else {
                hasGrid = false
                px640 = EMPTY_FLOATS
                cellHead = EMPTY_INTS
                ptNext = EMPTY_INTS
            }
        }

        /** O(1) bit-exact 14 px laser exclusion lookup in canonical 640x480 feature space. */
        fun isNear640(x: Float, y: Float, r2: Float = 196f): Boolean {
            if (!hasGrid) return false
            val cx = (x.toInt() shr 4).coerceIn(0, GRID_W - 1)
            val cy = (y.toInt() shr 4).coerceIn(0, GRID_H - 1)
            val y0 = if (cy > 0) cy - 1 else 0
            val y1 = if (cy < GRID_H - 1) cy + 1 else GRID_H - 1
            val x0 = if (cx > 0) cx - 1 else 0
            val x1 = if (cx < GRID_W - 1) cx + 1 else GRID_W - 1
            for (gy in y0..y1) {
                val rowBase = gy * GRID_W
                for (gx in x0..x1) {
                    var idx = cellHead[rowBase + gx]
                    while (idx >= 0) {
                        val dx = x - px640[idx * 2]
                        val dy = y - px640[idx * 2 + 1]
                        if (dx * dx + dy * dy < r2) return true
                        idx = ptNext[idx]
                    }
                }
            }
            return false
        }

        companion object {
            private const val GRID_W = 40 // 640 / 16 px cells (> 14 px mask radius)
            private const val GRID_H = 30 // 480 / 16 px cells
            private val EMPTY_FLOATS = FloatArray(0)
            private val EMPTY_INTS = IntArray(0)
        }
    }
    @Volatile internal var laserMaskSnap = LaserMaskSnapshot(FloatArray(0), 0, 0)
    // Laser stripe exclusion band: line through (cx,cy) with unit normal (nx,ny), half width hw,
    // all in 640x480 feature coordinates. The stripe is fixed to the camera, so its points do not
    // move with the scene and would corrupt the filter if tracked.
    @Volatile internal var bandOn = false
    internal var bandCx = 0f
    internal var bandCy = 0f
    internal var bandNx = 0f
    internal var bandNy = 1f
    internal var bandHw = 0f

    fun start(handler: android.os.Handler) {
        synchronized(PROCESS_LOCK) {
            ACTIVE?.let { if (it !== this) it.releaseLocked() }
            ACTIVE = this
            released = false
            startLocked(handler)
        }
    }

    internal fun startLocked(handler: android.os.Handler) {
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
        val stPre = runCatching { AppSettings.load(ctx) }.getOrNull()
        if (!gpuLaserOffloadExplicit && stPre != null) {
            gpuLaserOffloadEnabled = stPre.laserGpuAccel
        }
        if (NativeLib.hasSuperVins) {
            runCatching { NativeLib.nativeSetGpuLaserOffload(gpuLaserOffloadEnabled) }
        }
        // In PC-offload mode, skip live 21x21 wide_patches extraction & live Wide ZNCC loop polish
        // (Pre-Scan BA Lock already sets use_wide_patch_ba=false; PC Global BA uses full wide_luma).
        runCatching {
            val marker = File(dir, "pc_offload_skip_wide_patches")
            if (stPre?.pcWorkerAutoSend != false) {
                marker.writeText("1")
            } else if (marker.exists()) {
                marker.delete()
            }
        }
        vio = NativeLib.nativeVioCreate(dir.absolutePath)
        if (vio == 0L) {
            Log.e(TAG, "SuperVINS create failed (config/parse error) - marker-free pose disabled")
            return
        }
        val zuptCfg = ZuptCalibration.load(ctx.filesDir)
        applyZuptConfig(zuptCfg)
        Log.i(TAG, "ZUPT loaded: ${zuptCfg.summary()}")
        runCatching { applyImuAndLaserTrust(stPre ?: AppSettings.load(ctx)) }
        configureOdometerNoiseFloor(dir)
        val appCtxOffline = ctx.applicationContext ?: ctx
        appCtxRef = appCtxOffline
        // Offline FP16 BA models are staged lazily on first on-phone Global BA (`runGlobalBaFromSnapshot`)
        // instead of unpacking 24.7 MB eagerly on every startup when PC offload is used.
        // Load Unified Single-Pass RaCo + 64-D LighterGlue Descriptors (`xfeat_raco.tflite`) on QNN HTP NPU,
        // falling back cleanly to legacy `xfeat.tflite` if the unified asset is absent.
        var spHandle = 0L
        unifiedRaCoActive = false
        try {
            val primaryAsset = try {
                ctx.assets.open("xfeat_raco.tflite").close()
                "xfeat_raco.tflite"
            } catch (_: Exception) {
                "xfeat.tflite"
            }
            val model = AssetCopy.ensure(ctx, primaryAsset, File(ctx.filesDir, primaryAsset))
            val h = SpTflite.create(ctx.applicationInfo.nativeLibraryDir, model.absolutePath, 0.0, 0.0, 0.0, 0.0)
            if (h != 0L && !(h >= -4L && h <= -1L)) {
                spHandle = h
                unifiedRaCoActive = SpTflite.isUnifiedRaCo(spHandle)
                if (unifiedRaCoActive) lastDetectorTag = "RaCo"
                Log.i(TAG, "Detector model: $primaryAsset (${model.length()} bytes, unifiedRaCo=$unifiedRaCoActive)")
                if (unifiedRaCoActive) {
                    // Unified RaCo computes score+rank+cov2x2+desc64 in one HTP pass; skip allocating
                    // a second unused QNN-HTP delegate (`xfeat_desc.tflite`, 8 MB VTCM + 4 HVX threads).
                    ScanFlightLog.setStatus("NPU_XFEAT", ScanFlightLog.State.OK, "Unified RaCo+Desc QNN-HTP ready")
                } else {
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
                        ScanFlightLog.setStatus(
                            "NPU_XFEAT",
                            if (drc >= 0) ScanFlightLog.State.OK else ScanFlightLog.State.WARN,
                            "XFeat ready, XFeatDesc rc=$drc",
                        )
                    } catch (e: Exception) {
                        Log.w(TAG, "XFeat descriptor-only init failed; using primary model", e)
                        ScanFlightLog.setStatus(
                            "NPU_XFEAT",
                            ScanFlightLog.State.WARN,
                            "XFeatDesc init failed (${e.message})",
                        )
                    }
                }
            } else {
                Log.w(TAG, "Detector model $primaryAsset create failed (" + h + ")")
                ScanFlightLog.setStatus("NPU_XFEAT", ScanFlightLog.State.FAIL, "$primaryAsset create failed (rc=$h)")
            }
        } catch (e: Exception) {
            Log.w(TAG, "Detector model copy/init failed", e)
            ScanFlightLog.setStatus("NPU_XFEAT", ScanFlightLog.State.FAIL, "Detector init exception: ${e.message}")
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
                ScanFlightLog.setStatus(
                    "NPU_LG",
                    if (qnn) ScanFlightLog.State.OK else ScanFlightLog.State.FAIL,
                    if (qnn) "${LoopMatcher.activeModelTag} ready" else "LighterGlue QNN-HTP FAILED",
                )
            } else {
                NativeLib.nativeVioSetLightGlue(0)
                Log.i(TAG, "LighterGlue disabled by settings")
                ScanFlightLog.setStatus("NPU_LG", ScanFlightLog.State.OFF, "Disabled in settings")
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
            ScanFlightLog.act("VIO", "KLT track bridge=${if (on) "ON" else "OFF"}")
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
        // Spawn `vio-npu` lazily only when legacy non-unified `RaCo-C` calibration mode is active
        // (unused when `unifiedRaCoActive == true` / `detectorMode == XFEAT`).
        if (!unifiedRaCoActive && detectorMode != VioDetectorMode.XFEAT) {
            ensureNpuThreadStarted()
        }
        val cam1Exec = java.util.concurrent.Executors.newSingleThreadExecutor { r ->
            Thread({
                // Pin `vio-cam1-ds` onto BIG_VIO (same cluster as `vio-stereo`, which waits on it!)
                // at nice -4 so 5.5 MB `nativeVioPrecomputeStereo` kicks Vulkan pyramids immediately
                // inside XFeat's 6 ms NPU window instead of stalling behind 6 LITTLE threads at nice 0.
                if (NativeLib.hasSuperVins) {
                    runCatching { NativeLib.nativePinCurrentThreadToBigVio("vio-cam1-ds", -4) }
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
                imuHistType[imuHistHead] = 0
                imuHistTsNs[imuHistHead] = event.timestamp
                imuHistX[imuHistHead] = accel[0]
                imuHistY[imuHistHead] = accel[1]
                imuHistZ[imuHistHead] = accel[2]
                imuHistHead = (imuHistHead + 1) and IMU_HIST_MASK
                if (imuHistCount < IMU_HIST_CAP) imuHistCount++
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
            imuHistType[imuHistHead] = 1
            imuHistTsNs[imuHistHead] = event.timestamp
            imuHistX[imuHistHead] = gyro[0]
            imuHistY[imuHistHead] = gyro[1]
            imuHistZ[imuHistHead] = gyro[2]
            imuHistHead = (imuHistHead + 1) and IMU_HIST_MASK
            if (imuHistCount < IMU_HIST_CAP) imuHistCount++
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
    internal fun flushBracketedGyrosLocked(vHandle: Long) {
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
                ScanFlightLog.setStatus("VIO", ScanFlightLog.State.OK, "Initialized (${targetVioHz}Hz target)")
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


    internal class DetectedFeatureBatch(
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

    internal val readyAsyncNpu = java.util.concurrent.atomic.AtomicReference<DetectedFeatureBatch?>(null)
    // Private buffers owned exclusively by `vio-npu` while `npuBusy == true` (zero aliasing with `vio-vis`).
    internal var npuYPool = ByteArray(0)
    internal var npuUPool = ByteArray(0)
    internal var npuVPool = ByteArray(0)
    internal val npuGrayHiPool = ByteArray(stereoPyrW * stereoPyrH)
    internal val npuGray640Pool = ByteArray(GW * GH)

    internal class PendingStereoFrame(
        val y0Bytes: ByteArray, val y0Stride: Int, val w0: Int, val h0: Int,
        val y1Bytes: ByteArray?, val y1Stride: Int, val w1: Int, val h1: Int,
        val timestampNs: Long, val timestampSec: Double,
        val cam1DtSec: Double, val cam0FocusDiopters: Float, val cam1FocusDiopters: Float,
        val cam0ReadoutSec: Double, val cam1ReadoutSec: Double,
        val u0Bytes: ByteArray?, val v0Bytes: ByteArray?,
        val uv0Stride: Int, val uv0PixStride: Int,
        val enqueuedNano: Long,
    )

    internal val visualDispatchLock = Any()
    internal var pendingStereoPair: PendingStereoFrame? = null
    @Volatile internal var pendingRescueCount: Int = 0

    // Double-buffered stereo pair plane pools (slot 0 = active in-flight, slot 1 = pending standby)
    // so 60 Hz Camera2 ring wraps can NEVER overwrite y0/y1/u0/v0 mid-RaCo or SplatLock submission.
    internal class PairPlaneSlot {
        var y0 = ByteArray(0)
        var y1 = ByteArray(0)
        var y1Full = ByteArray(0)
        var u0 = ByteArray(0)
        var v0 = ByteArray(0)
    }
    internal val pairSlots = arrayOf(PairPlaneSlot(), PairPlaneSlot())
    internal var activePairSlot = 0

    // Reusable buffers owned exclusively by the single in-flight visual frame while `visualBusy == true`.
    internal var vioY0Pool = ByteArray(0)
    internal var vioU0Pool = ByteArray(0)
    internal var vioV0Pool = ByteArray(0)
    internal val vioGray0Pool = ByteArray(GW * GH)
    internal val vioGray0HiPool = ByteArray(stereoPyrW * stereoPyrH)
    internal val vioGray1HiPool = ByteArray(stereoPyrW * stereoPyrH)
    // Reusable feature-compaction scratch arrays owned exclusively by synchronous `vio-vis`.
    internal var visKeepPool = BooleanArray(256)
    internal var visKeepNoFgPool = BooleanArray(256)
    internal var visKpPool = FloatArray(0)
    internal var visDescPool = FloatArray(0)
    internal var visCovPool = FloatArray(0)

    internal fun ensureNpuThreadStarted() {
        if (npuHandler != null || !tracking) return
        synchronized(this) {
            if (npuHandler != null || !tracking) return
            val tNpu = android.os.HandlerThread("vio-npu", android.os.Process.THREAD_PRIORITY_DEFAULT).apply { start() }
            npuThread = tNpu
            val nHandler = android.os.Handler(tNpu.looper)
            npuHandler = nHandler
            if (NativeLib.hasSuperVins) {
                nHandler.post { runCatching { NativeLib.nativePinCurrentThreadToBigVioPrime("vio-npu", -3) } }
            }
        }
    }


    /** Multi-focus Wide intrinsics curve `K(D)` for per-frame cam1 focus-breathing & VCM center compensation. */
    @Volatile var focusIntrinsicsModel: FocusIntrinsicsModel? = null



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

    internal val feedLaserUwScratchTl = ThreadLocal<FloatArray>()

    /** Feed calibrated camera-frame 3D laser points (mm, in Wide frame) into SuperVINS Ceres for tight metric scale locking. */
    fun feedLaserPointsCamMm(timestampNs: Long, xyzMm: FloatArray, count: Int, highResOpt: Boolean = false) {
        if (count < 3 || !tracking) return
        val ov = stereoVioCamera
        if (highResOpt) {
            val rl = handleLock.readLock()
            rl.lock()
            try {
                val vHandle = vio
                if (vHandle != 0L) {
                    NativeLib.nativeVioFeedLaserPointsWithTransform(
                        vHandle, timestampNs * 1e-9, xyzMm, count, ov?.tUwFromWide,
                    )
                }
            } finally {
                rl.unlock()
            }
            return
        }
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

    @Volatile internal var lastObjectScanBox: TargetTracker3D.Anchor? = null
    @Volatile internal var lastObjectScanBoxQuotaFrac: Float = 0.70f
    @Volatile internal var lastObjectScanBoxGateEnabled: Boolean = true
    @Volatile internal var lastObjectScanBoxSet = false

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
        clearTrajectory()
    }

    /** Seeds `VioOdometer`'s measurement-noise floor from calibrated IMU noise + `T_cam_imu` lever arm. */
    internal fun configureOdometerNoiseFloor(configDir: File) {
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
        var hasFirst = false
        var ax = 0f; var ay = 0f; var az = 0f
        var bx = 0f; var by = 0f; var bz = 0f
        synchronized(trajectoryLock) {
            val n = trajectoryCount
            val head = trajectoryHead
            for (i in 0 until n) {
                val b = ((head + i) % TRAJECTORY_CAP) * 3
                val x = trajectoryXyz[b]
                val y = trajectoryXyz[b + 1]
                val z = trajectoryXyz[b + 2]
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                if (!hasFirst) {
                    ax = x; ay = y; az = z
                    hasFirst = true
                }
                bx = x; by = y; bz = z
            }
        }
        if (!hasFirst) return 0.0
        val dx = (bx - ax).toDouble(); val dy = (by - ay).toDouble(); val dz = (bz - az).toDouble()
        return kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
    }

    fun trajectorySize(): Int = synchronized(trajectoryLock) { trajectoryCount }

    /** Snapshot of the tracked path in VIO world metres (x, y, z; +Z is up). */
    fun trajectoryPoints(): Array<FloatArray> = synchronized(trajectoryLock) {
        val n = trajectoryCount
        val head = trajectoryHead
        Array(n) { i ->
            val b = ((head + i) % TRAJECTORY_CAP) * 3
            floatArrayOf(trajectoryXyz[b], trajectoryXyz[b + 1], trajectoryXyz[b + 2])
        }
    }

    /** True only when the trajectory has real, finite extent worth drawing. */
    fun trajectoryHasData(): Boolean {
        var finite = 0
        var minX = Float.MAX_VALUE; var minY = Float.MAX_VALUE; var minZ = Float.MAX_VALUE
        var maxX = -Float.MAX_VALUE; var maxY = -Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE
        synchronized(trajectoryLock) {
            val n = trajectoryCount
            val head = trajectoryHead
            for (i in 0 until n) {
                val b = ((head + i) % TRAJECTORY_CAP) * 3
                val x = trajectoryXyz[b]
                val y = trajectoryXyz[b + 1]
                val z = trajectoryXyz[b + 2]
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                finite++
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
            }
        }
        if (finite < 2) return false
        val span = maxOf(maxX - minX, maxY - minY, maxZ - minZ)
        return span > 0.003f   // 3 mm of real movement at least
    }

    fun release() {
        synchronized(PROCESS_LOCK) { releaseLocked() }
    }

    internal fun releaseLocked() {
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
        localMapBaLocked = false
        baLockedKfCount = 0
        baLockedPointCount = 0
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
        val optPointsCov6M2: FloatArray? = null,
    )

    data class PreScanBaLockResult(
        val accepted: Boolean,
        val lockedKfs: Int,
        val lockedPoints: Int,
        val summary: String?,
        val jsonReport: String?,
    )

    companion object {
        private val PROCESS_LOCK = Any()
        @Volatile private var ACTIVE: VioRunner? = null
        @Volatile private var appCtxRef: Context? = null
        @Volatile private var offlineFp16Configured = false
        private val OFFLINE_FP16_LOCK = Any()
        internal const val TAG = "VioRunner"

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
        internal const val RACO_COV_CACHE_TOKEN = "raco_cov_v8_w8a16_i16"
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
        internal const val TRAJECTORY_CAP = 4000
        internal val EMPTY_FLOAT_ARRAY = FloatArray(0)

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
         * Losslessly saves a standalone Global BA snapshot produced by [snapshotGlobalVisualBa]
         * to `ba_snapshot.bin` for PC CUDA processing and frees the native snapshot handle.
         */
        fun saveGlobalBaSnapshotAndFree(snapHandle: Long, outFile: File): Boolean {
            if (snapHandle == 0L) return false
            return runCatching {
                outFile.parentFile?.mkdirs()
                NativeLib.nativeSaveGlobalBaSnapshotAndFree(snapHandle, outFile.absolutePath)
            }.onFailure {
                Log.w(TAG, "saveGlobalBaSnapshotAndFree failed", it)
                runCatching { NativeLib.nativeGlobalBaFree(snapHandle) }
            }.getOrDefault(false)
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
            val ptsHolder = arrayOfNulls<FloatArray>(2)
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
                optPointsCov6M2 = if (ok) ptsHolder[1] else null,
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
            baLocked: Boolean = false,
        ): Boolean {
            if (baLocked) return true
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
        internal val CONFIGS = listOf("estimator_config.yaml", "kalibr_imu_chain.yaml", "kalibr_imucam_chain.yaml")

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

        internal const val IMU_HIST_CAP = 1 shl 17
        internal const val IMU_HIST_MASK = IMU_HIST_CAP - 1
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

