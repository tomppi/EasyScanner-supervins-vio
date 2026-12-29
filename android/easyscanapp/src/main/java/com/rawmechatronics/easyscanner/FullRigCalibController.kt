package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.math.abs
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Orchestrates the complete standalone on-phone Full Rig Calibration:
 *  1. **IMU Noise Floor (10 s stationary, skippable):** measures raw accelerometer & gyroscope
 *     white-noise densities (`acc_n`, `gyr_n`), sample rate, and initial gyro bias `bg0`.
 *  2. **Half-Ball Camera + Stereo Intrinsics & Extrinsics:** collects paired Wide + Ultrawide
 *     (or Wide-only) ChArUco views across a 3D half-ball dome (`>= 6/8` tilted sides) and solves
 *     Wide `K`, Ultrawide `K`, and metric stereo `T_uw_wide` via native OpenCV 4.
 *  3. **6-DoF Camera ↔ IMU Extrinsics & Timeshift (20 s motion):** records 480 Hz raw IMU
 *     alongside solved ChArUco poses and runs native SVD + Ceres Huber optimization for
 *     `R_cam_imu`, lever arm `t_cam_imu`, and `timeshift_cam_imu` (`t_imu = t_cam + td`).
 *  4. **Review & Atomic Save:** returns [RigCalibrationWriter.RigCalibResult] for user review
 *     and backup-protected atomic persistence.
 */
class FullRigCalibController(
    private val context: Context,
    private val onStateChanged: () -> Unit,
    private val onReviewReady: (RigCalibrationWriter.RigCalibResult) -> Unit,
    private val onMessage: (String) -> Unit,
) {
    enum class Phase {
        IDLE,
        IMU_WAIT,
        IMU_RECORDING,
        STEREO_WAIT,
        STEREO_COLLECTING,
        STEREO_SOLVING,
        MOTION_WAIT,
        MOTION_RECORDING,
        MOTION_SOLVING,
        REVIEW,
    }

    data class UiState(
        val phase: Phase,
        val stereoExpected: Boolean,
        val refFocusDiopters: Double,
        val imuElapsedSec: Double,
        val imuTargetSec: Double,
        val imuSamples: Int,
        val imuStillOk: Boolean,
        val imuNoise: RigCalibrationWriter.ImuNoiseResult?,
        val stereoPairs: Int,
        val stereoTarget: Int,
        val wideViews: Int,
        val uwViews: Int,
        val liveWideCorners: Int,
        val liveUwCorners: Int,
        val uwMeanLuma: Int,
        val wideModel: RigCalibrationWriter.CamIntrinsics?,
        val uwModel: RigCalibrationWriter.CamIntrinsics?,
        val stereoModel: RigCalibrationWriter.StereoResult?,
        val motionElapsedSec: Double,
        val motionTargetSec: Double,
        val motionUwPoses: Int,
        val motionWidePoses: Int,
        val motionImuSamples: Int,
        val statusNote: String,
        val finalResult: RigCalibrationWriter.RigCalibResult?,
    )

    private data class ImuVec(val tsSec: Double, val x: Double, val y: Double, val z: Double)

    private val main = Handler(Looper.getMainLooper())
    private val solverExec = Executors.newSingleThreadExecutor { r ->
        Thread(r, "es-rig-solver").apply { isDaemon = true }
    }
    private val dome = DomeCoverageTracker()

    @Volatile var phase: Phase = Phase.IDLE
        private set
    val active: Boolean get() = phase != Phase.IDLE

    private val handleLock = ReentrantReadWriteLock()
    @Volatile private var nativeHandle: Long = 0L

    private inline fun <T> withNativeHandleRead(default: T, block: (Long) -> T): T {
        val rl = handleLock.readLock()
        rl.lock()
        try {
            val h = nativeHandle
            if (h == 0L) return default
            return block(h)
        } finally {
            rl.unlock()
        }
    }
    @Volatile private var stereoExpected: Boolean = false
    @Volatile private var refFocusDiopters: Double = 3.8
    @Volatile private var sensorOrientationDeg: Int = 90
    @Volatile private var wideGuessBase: IntrinsicsGuess? = null
    @Volatile private var uwGuessBase: IntrinsicsGuess? = null
    @Volatile private var wideCameraId: String? = null
    @Volatile private var uwCameraId: String? = null
    @Volatile private var rigPairKey: String? = null
    @Volatile private var fixedBaselineMeters: Double = 0.0

    // IMU sensor collection on a dedicated high-priority thread.
    private var imuThread: HandlerThread? = null
    private var imuHandler: Handler? = null
    private var sensorManager: SensorManager? = null
    private var imuListening = false
    private val imuLock = Any()
    private val stillImu = ArrayList<CalibSolver.Imu>(12000)
    private val motionGyro = ArrayList<ImuVec>(12000)
    private val motionAccel = ArrayList<ImuVec>(12000)
    // Stationary / low-gyro 3-axis accel means from Step 1 (flat phone) & Step 2 (half-ball dome
    // tilts) so Step 3 pins accelerometer bias ba directly onto the 9.81 m/s^2 gravity sphere.
    private var stillAccelMean3: DoubleArray? = null
    private val stereoStillAccels = ArrayList<DoubleArray>(64)
    private val stereoAccelWinX = DoubleArray(16)
    private val stereoAccelWinY = DoubleArray(16)
    private val stereoAccelWinZ = DoubleArray(16)
    private var stereoAccelWinCount = 0
    @Volatile private var imuStartNs: Long = 0L
    @Volatile private var imuElapsedSec: Double = 0.0
    @Volatile private var imuStillOk: Boolean = true
    @Volatile private var imuNoise: RigCalibrationWriter.ImuNoiseResult? = null

    // Step 2 (Half-Ball Stereo) counters.
    @Volatile private var stereoPairs: Int = 0
    @Volatile private var wideViews: Int = 0
    @Volatile private var uwViews: Int = 0
    @Volatile private var liveWideCorners: Int = 0
    @Volatile private var liveUwCorners: Int = 0
    @Volatile private var uwMeanLuma: Int = -1
    @Volatile private var lastWideW: Int = 0
    @Volatile private var lastWideH: Int = 0
    @Volatile private var lastUwW: Int = 0
    @Volatile private var lastUwH: Int = 0
    @Volatile private var lastStereoFeedNs: Long = 0L
    @Volatile private var lastRecordedUwTsNs: Long = Long.MIN_VALUE
    @Volatile private var liveGyroRadS: Double = 0.0
    @Volatile private var solvedWide: RigCalibrationWriter.CamIntrinsics? = null
    @Volatile private var solvedUw: RigCalibrationWriter.CamIntrinsics? = null
    @Volatile private var solvedStereo: RigCalibrationWriter.StereoResult? = null

    // Step 3 (6-DoF Motion) counters & live 4-axis excitation accumulators.
    @Volatile private var motionStartNs: Long = 0L
    @Volatile private var motionElapsedSec: Double = 0.0
    @Volatile private var motionUwPoses: Int = 0
    @Volatile private var motionWidePoses: Int = 0
    @Volatile private var lastMotionFeedNs: Long = 0L
    @Volatile private var excPitchRad: Double = 0.0
    @Volatile private var excRollRad: Double = 0.0
    @Volatile private var excYawRad: Double = 0.0
    @Volatile private var excAccelVar: Double = 0.0
    private var lastGyroTsSec: Double = Double.NaN
    private var lastAccelNorm: Double = 9.81

    @Volatile private var statusNote: String = ""
    @Volatile private var finalResult: RigCalibrationWriter.RigCalibResult? = null

    private val camPosScratch = FloatArray(3)
    private val rpyScratch = FloatArray(3)
    private val wideGuessScratch = DoubleArray(4)
    private val uwGuessScratch = DoubleArray(4)
    private val liveWideOverlayScratch = FloatArray(MAX_OVERLAY_CORNERS * 2)
    private val liveUwOverlayScratch = FloatArray(MAX_OVERLAY_CORNERS * 2)
    private val liveOverlayStatsScratch = IntArray(6)

    // Double-buffered live upright Ultrawide PiP bitmap (zero per-frame GC churn, tear-free).
    private val uwBmpRing = arrayOfNulls<Bitmap>(2)
    private var uwBmpNextIdx = 0
    private var uwPixBuf = IntArray(0)
    @Volatile private var latestUwBitmap: Bitmap? = null
    @Volatile private var latestWideNormCorners: FloatArray = FloatArray(0)
    @Volatile private var latestUwNormCorners: FloatArray = FloatArray(0)
    @Volatile private var latestUwQuadCounts: IntArray = IntArray(4)

    private val tickRunnable = object : Runnable {
        override fun run() {
            when (phase) {
                Phase.IMU_RECORDING -> {
                    val elapsed = (System.nanoTime() - imuStartNs) * 1e-9
                    imuElapsedSec = elapsed
                    dome.progressFrac = (elapsed / IMU_DURATION_SEC).toFloat().coerceIn(0f, 1f)
                    onStateChanged()
                    if (elapsed >= IMU_DURATION_SEC) {
                        finishImuRecording()
                    } else {
                        main.postDelayed(this, 100L)
                    }
                }
                Phase.MOTION_RECORDING -> {
                    val elapsed = (System.nanoTime() - motionStartNs) * 1e-9
                    motionElapsedSec = elapsed
                    dome.progressFrac = (elapsed / MOTION_DURATION_SEC).toFloat().coerceIn(0f, 1f)
                    dome.axisProgress = floatArrayOf(
                        (excPitchRad / TARGET_AXIS_EXC_RAD).toFloat().coerceIn(0f, 1f),
                        (excRollRad / TARGET_AXIS_EXC_RAD).toFloat().coerceIn(0f, 1f),
                        (excYawRad / TARGET_AXIS_EXC_RAD).toFloat().coerceIn(0f, 1f),
                        (excAccelVar / TARGET_MOTION_EXC).toFloat().coerceIn(0f, 1f),
                    )
                    onStateChanged()
                    if (elapsed >= MOTION_DURATION_SEC) {
                        triggerMotionSolve()
                    } else {
                        main.postDelayed(this, 100L)
                    }
                }
                else -> {}
            }
        }
    }

    private val imuListener = object : SensorEventListener {
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
        override fun onSensorChanged(ev: SensorEvent) {
            val ph = phase
            if (ph != Phase.IMU_RECORDING && ph != Phase.STEREO_COLLECTING && ph != Phase.MOTION_RECORDING) return
            val tsSec = ev.timestamp * 1e-9
            val x = ev.values[0].toDouble()
            val y = ev.values[1].toDouble()
            val z = ev.values[2].toDouble()
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return

            when (ev.sensor.type) {
                Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> {
                    if (ph == Phase.IMU_RECORDING) {
                        val mag = sqrt(x * x + y * y + z * z)
                        if (mag > 0.15) imuStillOk = false
                        synchronized(imuLock) {
                            stillImu.add(CalibSolver.Imu('g', tsSec, x, y, z))
                        }
                    } else if (ph == Phase.STEREO_COLLECTING) {
                        val mag = sqrt(x * x + y * y + z * z)
                        liveGyroRadS = 0.75 * liveGyroRadS + 0.25 * mag
                    } else if (ph == Phase.MOTION_RECORDING) {
                        val prevT = lastGyroTsSec
                        if (prevT.isFinite()) {
                            val dt = (tsSec - prevT).coerceIn(0.0, 0.05)
                            excPitchRad += abs(x) * dt
                            excRollRad += abs(y) * dt
                            excYawRad += abs(z) * dt
                        }
                        lastGyroTsSec = tsSec
                        synchronized(imuLock) {
                            motionGyro.add(ImuVec(tsSec, x, y, z))
                        }
                    }
                }
                Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_ACCELEROMETER -> {
                    if (ph == Phase.IMU_RECORDING) {
                        synchronized(imuLock) {
                            stillImu.add(CalibSolver.Imu('a', tsSec, x, y, z))
                        }
                    } else if (ph == Phase.STEREO_COLLECTING) {
                        // Collect diverse low-gyro gravity samples across all dome tilts (~35 ms avg).
                        if (liveGyroRadS < 0.20) {
                            synchronized(imuLock) {
                                if (stereoStillAccels.size < 48) {
                                    stereoAccelWinX[stereoAccelWinCount] = x
                                    stereoAccelWinY[stereoAccelWinCount] = y
                                    stereoAccelWinZ[stereoAccelWinCount] = z
                                    stereoAccelWinCount++
                                    if (stereoAccelWinCount >= 16) {
                                        var mx = 0.0; var my = 0.0; var mz = 0.0
                                        for (k in 0 until 16) {
                                            mx += stereoAccelWinX[k]
                                            my += stereoAccelWinY[k]
                                            mz += stereoAccelWinZ[k]
                                        }
                                        mx /= 16.0; my /= 16.0; mz /= 16.0
                                        var v2 = 0.0
                                        for (k in 0 until 16) {
                                            val dx = stereoAccelWinX[k] - mx
                                            val dy = stereoAccelWinY[k] - my
                                            val dz = stereoAccelWinZ[k] - mz
                                            v2 += dx * dx + dy * dy + dz * dz
                                        }
                                        stereoAccelWinCount = 0
                                        val std = sqrt(v2 / 16.0)
                                        val nrm = sqrt(mx * mx + my * my + mz * mz)
                                        if (std < 0.14 && nrm in 8.5..11.2) {
                                            val ux = mx / nrm; val uy = my / nrm; val uz = mz / nrm
                                            // Keep directions >= 5 deg apart across the dome.
                                            var distinct = true
                                            for (prev in stereoStillAccels) {
                                                val pn = sqrt(prev[0] * prev[0] + prev[1] * prev[1] + prev[2] * prev[2])
                                                if (pn > 1e-6) {
                                                    val dot = (prev[0] * ux + prev[1] * uy + prev[2] * uz) / pn
                                                    if (dot > 0.9962) { // cos(5 deg)
                                                        distinct = false
                                                        break
                                                    }
                                                }
                                            }
                                            if (distinct) {
                                                stereoStillAccels.add(doubleArrayOf(mx, my, mz))
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            synchronized(imuLock) { stereoAccelWinCount = 0 }
                        }
                    } else if (ph == Phase.MOTION_RECORDING) {
                        val n = sqrt(x * x + y * y + z * z)
                        excAccelVar += abs(n - lastAccelNorm) * 0.015
                        lastAccelNorm = 0.9 * lastAccelNorm + 0.1 * n
                        synchronized(imuLock) {
                            motionAccel.add(ImuVec(tsSec, x, y, z))
                        }
                    }
                }
            }
        }
    }

    fun start(
        board: AppSettings.Board,
        hasStereo: Boolean,
        refFocusD: Double,
        wideGuess: IntrinsicsGuess?,
        uwGuess: IntrinsicsGuess?,
        sensorOrientation: Int = 90,
        wideCameraId: String? = null,
        uwCameraId: String? = null,
        pairKey: String? = null,
        fixedBaselineMeters: Double = 0.0,
    ) {
        cancel(silent = true)
        stereoExpected = hasStereo
        refFocusDiopters = if (refFocusD.isFinite() && refFocusD > 0.1) refFocusD else 3.8
        sensorOrientationDeg = sensorOrientation
        wideGuessBase = wideGuess
        uwGuessBase = uwGuess
        var resolvedWideId = wideCameraId?.takeIf { it.isNotBlank() }
        var resolvedUwId = uwCameraId?.takeIf { it.isNotBlank() }
        var resolvedPairKey = pairKey?.takeIf { it.isNotBlank() }
        var resolvedFixedBaselineM = if (fixedBaselineMeters.isFinite() && fixedBaselineMeters >= 0.003) fixedBaselineMeters else 0.0
        if (resolvedWideId == null || (hasStereo && (resolvedUwId == null || resolvedPairKey == null || resolvedFixedBaselineM <= 0.0))) {
            runCatching {
                val st = AppSettings.load(context)
                val mgr = context.getSystemService(Context.CAMERA_SERVICE) as? android.hardware.camera2.CameraManager
                if (hasStereo && mgr != null) {
                    val rig = StereoCameraRig.discover(
                        mgr, st.targetFps, st.maxLongSide,
                        preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                        preferredPairKey = st.stereoRigPair.takeIf { it.isNotBlank() },
                        filesDir = context.filesDir,
                        userBaselineOverrideMm = st.stereoBaselineOverrideMm,
                        uwMaxLongSide = st.uwMaxLongSide,
                    )
                    if (rig != null) {
                        if (resolvedWideId == null) resolvedWideId = rig.logicalCameraId
                        if (resolvedUwId == null) resolvedUwId = rig.uwPhysicalId
                        if (resolvedPairKey == null) resolvedPairKey = rig.pairKey
                        if (resolvedFixedBaselineM <= 0.0 && rig.hasProtectedBaseline) {
                            resolvedFixedBaselineM = rig.protectedBaselineMeters
                        }
                    }
                }
                if (resolvedWideId == null) {
                    val backIds = mgr?.let { runCatching { CameraInfo.backCameraIds(it) }.getOrNull() }.orEmpty()
                    resolvedWideId = st.cameraId.takeIf { it.isNotBlank() && (backIds.isEmpty() || it in backIds) }
                        ?: backIds.firstOrNull()
                }
            }
        }
        this.wideCameraId = resolvedWideId
        this.uwCameraId = if (hasStereo) resolvedUwId else null
        this.rigPairKey = if (hasStereo) resolvedPairKey else null
        this.fixedBaselineMeters = if (hasStereo) resolvedFixedBaselineM else 0.0
        uwMeanLuma = -1
        imuNoise = null
        synchronized(imuLock) {
            stillAccelMean3 = null
            stereoStillAccels.clear()
            stereoAccelWinCount = 0
        }
        solvedWide = null
        solvedUw = null
        solvedStereo = null
        finalResult = null
        statusNote = ""

        val created = try {
            NativeLib.nativeRigCalibCreate(
                board.squaresX, board.squaresY,
                board.squareMm.toFloat(), board.markerMm.toFloat(), board.dict,
            )
        } catch (t: Throwable) {
            Log.e(TAG, "nativeRigCalibCreate failed", t)
            onMessage("Native rig calibrator failed to initialize: ${t.message}")
            return
        }
        if (created == 0L) {
            onMessage("Native rig calibrator returned null handle.")
            return
        }
        val wl = handleLock.writeLock()
        wl.lock()
        try {
            nativeHandle = created
        } finally {
            wl.unlock()
        }

        dome.reset(newTitle = "STEP 1/3 · IMU STILL", requiredSides = DomeCoverageTracker.DEFAULT_REQUIRED_SIDES)
        phase = Phase.IMU_WAIT
        onStateChanged()
    }

    fun startImuStillRecording() {
        if (phase != Phase.IMU_WAIT) return
        synchronized(imuLock) { stillImu.clear() }
        imuStartNs = System.nanoTime()
        imuElapsedSec = 0.0
        imuStillOk = true
        statusNote = "Keep the phone completely untouched on a flat table…"
        dome.reset(newTitle = "STEP 1/3 · IMU STILL", requiredSides = DomeCoverageTracker.DEFAULT_REQUIRED_SIDES)
        phase = Phase.IMU_RECORDING
        startImuSensors()
        main.removeCallbacks(tickRunnable)
        main.postDelayed(tickRunnable, 100L)
        onStateChanged()
    }

    fun skipImuStep() {
        if (phase != Phase.IMU_WAIT && phase != Phase.IMU_RECORDING) return
        stopImuSensors()
        main.removeCallbacks(tickRunnable)
        enterStereoWait("Skipped IMU noise (keeping existing kalibr_imu_chain.yaml).")
    }

    private fun finishImuRecording() {
        stopImuSensors()
        main.removeCallbacks(tickRunnable)
        val stillOk = imuStillOk
        val snap = synchronized(imuLock) { stillImu.toList() }
        solverExec.execute {
            val sorted = snap.sortedBy { it.ts }
            val dur = if (sorted.size >= 2) sorted.last().ts - sorted.first().ts else 0.0
            if (sorted.size < 400 || dur < 4.5) {
                main.post {
                    if (!active) return@post
                    statusNote = "Too few IMU samples (${sorted.size}) — try again or Skip."
                    phase = Phase.IMU_WAIT
                    onStateChanged()
                }
                return@execute
            }
            val n = CalibSolver.estimateNoise(sorted)
            // Compute trimmed stationary 3-axis accelerometer mean (skip first/last 0.5 s tap jitter).
            val tFirst = sorted.first().ts + 0.5
            val tLast = sorted.last().ts - 0.5
            var axS = 0.0; var ayS = 0.0; var azS = 0.0; var aCnt = 0
            for (s in sorted) {
                if (s.type == 'a' && s.ts in tFirst..tLast) {
                    axS += s.x; ayS += s.y; azS += s.z; aCnt++
                }
            }
            val meanStillA = if (aCnt >= 100) {
                val mx = axS / aCnt; val my = ayS / aCnt; val mz = azS / aCnt
                val nrm = sqrt(mx * mx + my * my + mz * mz)
                if (nrm in 8.5..11.2) doubleArrayOf(mx, my, mz) else null
            } else null
            val valid = stillOk && n.accelNd.isFinite() && n.gyroNd.isFinite() &&
                n.accelNd in 1e-4..0.15 && n.gyroNd in 3e-5..0.02 && n.rateHz in 50.0..2000.0
            main.post {
                if (!active) return@post
                if (!valid) {
                    statusNote = if (!stillOk) {
                        "Phone moved during still capture — keep completely untouched and retry, or tap Skip."
                    } else {
                        "Phone moved or IMU noise out of range — lay flat and retry, or tap Skip."
                    }
                    phase = Phase.IMU_WAIT
                    onStateChanged()
                } else {
                    synchronized(imuLock) { stillAccelMean3 = meanStillA }
                    imuNoise = RigCalibrationWriter.ImuNoiseResult(
                        accelNd = n.accelNd,
                        gyroNd = n.gyroNd,
                        rateHz = n.rateHz,
                        bg0 = n.bias.copyOf(),
                    )
                    enterStereoWait(
                        String.format(
                            Locale.US,
                            "✓ IMU %.0f Hz · acc %.2e · gyr %.2e",
                            n.rateHz, n.accelNd, n.gyroNd,
                        ),
                    )
                }
            }
        }
    }

    private fun enterStereoWait(note: String = "") {
        stopImuSensors()
        withNativeHandleRead(Unit) { h -> NativeLib.nativeRigCalibClear(h, true, true) }
        stereoPairs = 0; wideViews = 0; uwViews = 0
        liveWideCorners = 0; liveUwCorners = 0
        lastRecordedUwTsNs = Long.MIN_VALUE
        liveGyroRadS = 0.0
        statusNote = note
        dome.reset(newTitle = "STEP 2/3 · HALF-BALL", requiredSides = DomeCoverageTracker.DEFAULT_REQUIRED_SIDES)
        phase = Phase.STEREO_WAIT
        onStateChanged()
    }

    fun startStereoCollecting() {
        if (phase != Phase.STEREO_WAIT && phase != Phase.STEREO_COLLECTING) return
        withNativeHandleRead(Unit) { h -> NativeLib.nativeRigCalibClear(h, true, false) }
        synchronized(imuLock) {
            stereoStillAccels.clear()
            stereoAccelWinCount = 0
        }
        stereoPairs = 0; wideViews = 0; uwViews = 0
        lastRecordedUwTsNs = Long.MIN_VALUE
        liveGyroRadS = 0.0
        statusNote = "Move steadily in a half-ball — pause briefly at each tilt & slide near edges!"
        dome.reset(newTitle = "STEP 2/3 · HALF-BALL", requiredSides = DomeCoverageTracker.DEFAULT_REQUIRED_SIDES)
        phase = Phase.STEREO_COLLECTING
        startImuSensors()
        onStateChanged()
    }

    fun canSolveStereoNow(): Boolean {
        val views = if (stereoExpected) stereoPairs else wideViews
        return phase == Phase.STEREO_COLLECTING && views >= MIN_SOLVE_STEREO_VIEWS && dome.tiltedSidesCovered() >= 4
    }

    fun triggerStereoSolve() {
        if (phase != Phase.STEREO_COLLECTING) return
        stopImuSensors()
        if (nativeHandle == 0L) return
        phase = Phase.STEREO_SOLVING
        statusNote = "Solving camera intrinsics & stereo rig…"
        onStateChanged()

        val wGuess = wideGuessBase
        val uGuess = uwGuessBase
        val wW = lastWideW
        val wH = lastWideH
        val uW = lastUwW
        val uH = lastUwH
        val fixedB = fixedBaselineMeters
        solverExec.execute {
            val wg = fillGuessAt(wGuess, wW, wH, DoubleArray(4))
            val ug = fillGuessAt(uGuess, uW, uH, DoubleArray(4))
            val jsonStr = withNativeHandleRead("{\"ok\":false,\"error\":\"Calibration cancelled\"}") { h ->
                try {
                    NativeLib.nativeRigCalibSolveStereo(h, wg, ug, fixedB)
                } catch (t: Throwable) {
                    "{\"ok\":false,\"error\":\"${t.message}\"}"
                }
            }
            main.post {
                if (phase != Phase.STEREO_SOLVING) return@post
                handleStereoSolveJson(jsonStr)
            }
        }
    }

    private fun handleStereoSolveJson(jsonStr: String) {
        val obj = runCatching { JSONObject(jsonStr) }.getOrNull()
        if (obj == null || !obj.optBoolean("ok", false)) {
            val err = obj?.optString("error", "Stereo solve failed") ?: "Invalid solver output"
            onMessage(err)
            enterStereoWait("⚠ $err — retry half-ball dome with 30–45° tilts.")
            return
        }
        val wide = parseCamJson(obj.optJSONObject("wide"))
        if (wide == null) {
            enterStereoWait("⚠ Wide intrinsics invalid — retry half-ball sweep.")
            return
        }
        val uw = parseCamJson(obj.optJSONObject("uw"))
        val stereo = parseStereoJson(obj.optJSONObject("stereo"))
        solvedWide = wide
        solvedUw = uw
        solvedStereo = stereo

        val widePrior = wideGuessBase?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) }
        val uwPrior = uwGuessBase?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) }
        val wideA = CalibrationQuality.assessIntrinsics(wide, isUltrawide = false, priorFx960 = widePrior)
        val uwA = uw?.let { CalibrationQuality.assessIntrinsics(it, isUltrawide = true, priorFx960 = uwPrior) }
        val stereoA = stereo?.let {
            CalibrationQuality.assessStereo(
                baselineMeters = it.baselineMeters,
                relativeAngleDeg = it.relativeAngleDeg,
                rmsPx = it.rmsPx,
                factoryBaselineMeters = fixedBaselineMeters.takeIf { b -> b >= 0.003 },
                uwAssessment = uwA,
            )
        }
        val step2Worst = listOfNotNull(wideA.grade, uwA?.grade, stereoA?.grade)
            .fold(CalibrationQuality.Grade.GOOD) { acc, g -> acc.worstWith(g) }
        val step2Reasons = listOfNotNull(wideA.shortReason.takeIf { it.isNotEmpty() }, uwA?.shortReason?.takeIf { it.isNotEmpty() }, stereoA?.shortReason?.takeIf { it.isNotEmpty() }).distinct()
        val prefix = when (step2Worst) {
            CalibrationQuality.Grade.GOOD -> "✓ [GOOD]"
            CalibrationQuality.Grade.FAIR -> "◐ [FAIR]"
            CalibrationQuality.Grade.POOR -> "⚠ [POOR]"
        }
        val reasonTail = if (step2Reasons.isNotEmpty()) " · ${step2Reasons.first()}" else ""
        val summary = if (uw != null && stereo != null) {
            formatStep2Summary(
                prefix = prefix,
                wideGrade = wideA.grade.label,
                wideRmsPx = wide.rmsPx,
                uwGrade = uwA?.grade?.label ?: "-",
                uwRmsPx = uw.rmsPx,
                stereoGrade = stereoA?.grade?.label ?: "-",
                stereoRmsPx = stereo.rmsPx,
                baselineMm = stereo.baselineMeters * 1000.0,
                reasonTail = reasonTail,
            )
        } else {
            String.format(Locale.US, "%s Wide K %s · RMS %.2f px%s", prefix, wideA.grade.label, wide.rmsPx, reasonTail)
        }
        enterMotionWait(summary)
    }

    fun redoStereoStep() {
        if (phase != Phase.MOTION_WAIT && phase != Phase.REVIEW) return
        stopImuSensors()
        enterStereoWait("Retrying Step 2 — move in a full half-ball and sweep board into all 4 corners.")
    }

    private fun enterMotionWait(note: String = "") {
        withNativeHandleRead(Unit) { h -> NativeLib.nativeRigCalibClear(h, false, true) }
        motionUwPoses = 0; motionWidePoses = 0
        motionElapsedSec = 0.0
        excPitchRad = 0.0; excRollRad = 0.0; excYawRad = 0.0; excAccelVar = 0.0
        lastGyroTsSec = Double.NaN
        statusNote = note
        dome.reset(newTitle = "STEP 3/3 · 6-DoF IMU", requiredSides = 6)
        dome.axisProgress = floatArrayOf(0f, 0f, 0f, 0f)
        phase = Phase.MOTION_WAIT
        onStateChanged()
    }

    fun startMotionRecording() {
        if (phase != Phase.MOTION_WAIT) return
        withNativeHandleRead(Unit) { h -> NativeLib.nativeRigCalibClear(h, false, true) }
        synchronized(imuLock) {
            motionGyro.clear()
            motionAccel.clear()
        }
        motionUwPoses = 0; motionWidePoses = 0
        motionStartNs = System.nanoTime()
        motionElapsedSec = 0.0
        excPitchRad = 0.0; excRollRad = 0.0; excYawRad = 0.0; excAccelVar = 0.0
        lastGyroTsSec = Double.NaN
        statusNote = "Move smoothly in a half-ball + figure-8: tilt, roll, twist & translate!"
        dome.reset(newTitle = "STEP 3/3 · 6-DoF IMU", requiredSides = 6)
        dome.axisProgress = floatArrayOf(0f, 0f, 0f, 0f)
        phase = Phase.MOTION_RECORDING
        startImuSensors()
        main.removeCallbacks(tickRunnable)
        main.postDelayed(tickRunnable, 100L)
        onStateChanged()
    }

    fun canSolveMotionNow(): Boolean {
        val poses = maxOf(motionUwPoses, motionWidePoses)
        return phase == Phase.MOTION_RECORDING && motionElapsedSec >= 15.0 && poses >= 60
    }

    fun triggerMotionSolve() {
        if (phase != Phase.MOTION_RECORDING) return
        stopImuSensors()
        main.removeCallbacks(tickRunnable)
        if (nativeHandle == 0L) return
        phase = Phase.MOTION_SOLVING
        statusNote = "Running Ceres SO(3) + lever-arm Camera↔IMU solve…"
        onStateChanged()

        val gyros: List<ImuVec>
        val accels: List<ImuVec>
        val staticAccelsFlat: DoubleArray?
        synchronized(imuLock) {
            gyros = motionGyro.toList()
            accels = motionAccel.toList()
            val list = ArrayList<DoubleArray>(1 + stereoStillAccels.size)
            stillAccelMean3?.let { list.add(it.copyOf()) }
            for (v in stereoStillAccels) list.add(v.copyOf())
            staticAccelsFlat = if (list.isNotEmpty()) {
                DoubleArray(list.size * 3).also { dst ->
                    for (i in list.indices) {
                        dst[i * 3] = list[i][0]
                        dst[i * 3 + 1] = list[i][1]
                        dst[i * 3 + 2] = list[i][2]
                    }
                }
            } else null
        }
        val bg0 = imuNoise?.bg0

        solverExec.execute {
            val paired = pairImuStreams(gyros, accels)
            val count = paired.size / 7
            if (count < 200) {
                main.post {
                    if (phase != Phase.MOTION_SOLVING) return@post
                    onMessage("Too few IMU samples ($count) — retry 6-DoF motion.")
                    enterMotionWait("⚠ Too few IMU samples — retry Step 3.")
                }
                return@execute
            }
            val jsonStr = withNativeHandleRead("{\"ok\":false,\"error\":\"Calibration cancelled\"}") { h ->
                try {
                    NativeLib.nativeRigCalibSolveCamImuWithStaticAccel(h, paired, count, bg0, staticAccelsFlat)
                } catch (t: Throwable) {
                    "{\"ok\":false,\"error\":\"${t.message}\"}"
                }
            }
            main.post {
                if (phase != Phase.MOTION_SOLVING) return@post
                handleCamImuSolveJson(jsonStr)
            }
        }
    }

    private fun handleCamImuSolveJson(jsonStr: String) {
        val obj = runCatching { JSONObject(jsonStr) }.getOrNull()
        if (obj == null || !obj.optBoolean("ok", false)) {
            val err = obj?.optString("error", "Camera-IMU solve failed") ?: "Invalid solver output"
            onMessage(err)
            enterMotionWait("⚠ $err")
            return
        }
        val wide = solvedWide
        if (wide == null) {
            enterStereoWait("Missing camera intrinsics — restart Step 2.")
            return
        }
        val camImu = parseCamImuJson(obj)
        if (camImu == null) {
            enterMotionWait("⚠ Camera-IMU matrix parse error — retry Step 3.")
            return
        }
        val widePrior = wideGuessBase?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) } ?: Double.NaN
        val uwPrior = uwGuessBase?.takeIf { it.width > 10.0 }?.let { it.fx * (960.0 / it.width) } ?: Double.NaN
        val result = RigCalibrationWriter.RigCalibResult(
            wide = wide,
            uw = solvedUw,
            stereo = solvedStereo,
            camImu = camImu,
            imuNoise = imuNoise,
            refFocusDiopters = refFocusDiopters,
            wideCameraId = wideCameraId,
            uwCameraId = if (solvedUw != null) uwCameraId else null,
            pairKey = if (solvedUw != null && solvedStereo != null) rigPairKey else null,
            factoryBaselineMeters = fixedBaselineMeters,
            widePriorFx960 = widePrior,
            uwPriorFx960 = uwPrior,
        )
        finalResult = result
        phase = Phase.REVIEW
        statusNote = "Ready to review & save calibration."
        onStateChanged()
        onReviewReady(result)
    }

    /** Called on [FrameProcessor]'s processing thread whenever a Wide (+ optional paired UW) frame arrives. */
    fun onStereoFrame(
        wideTsNs: Long,
        wideY: ByteBuffer,
        wideStride: Int,
        wideW: Int,
        wideH: Int,
        uw: StereoLaserTriangulator.UwYuvFrame?,
    ) {
        val ph = phase
        if (nativeHandle == 0L || ph == Phase.IDLE || ph == Phase.IMU_WAIT || ph == Phase.IMU_RECORDING ||
            ph == Phase.STEREO_SOLVING || ph == Phase.MOTION_SOLVING || ph == Phase.REVIEW
        ) {
            return
        }

        val nowNs = System.nanoTime()
        if (ph == Phase.STEREO_WAIT || ph == Phase.STEREO_COLLECTING) {
            if (nowNs - lastStereoFeedNs < STEREO_FEED_INTERVAL_NS) return
            lastStereoFeedNs = nowNs

            lastWideW = wideW
            lastWideH = wideH
            if (uw != null) {
                lastUwW = uw.width
                lastUwH = uw.height
                updateUwPreviewBitmap(uw)
            }
            val wg = fillGuessAt(wideGuessBase, wideW, wideH, wideGuessScratch)
            val ug = if (uw != null) fillGuessAt(uwGuessBase, uw.width, uw.height, uwGuessScratch) else null
            val steadyEnough = liveGyroRadS < STEREO_MAX_GYRO_RAD_S
            val uwSyncOk = if (stereoExpected) {
                uw != null && abs(uw.timestampNs - wideTsNs) <= STEREO_MAX_SYNC_SKEW_NS &&
                    uw.timestampNs != lastRecordedUwTsNs
            } else {
                true
            }
            val wantRecord = (ph == Phase.STEREO_COLLECTING) && steadyEnough && uwSyncOk
            camPosScratch.fill(Float.NaN)
            val prevUwViews = uwViews
            val res = withNativeHandleRead(IntArray(0)) { h ->
                val r = NativeLib.nativeRigCalibFeedStereoPair(
                    h,
                    wideY, wideStride, wideW, wideH, wg,
                    uw?.y, uw?.yStride ?: 0, uw?.width ?: 0, uw?.height ?: 0, ug,
                    wantRecord,
                    camPosScratch,
                )
                refreshNativeLiveOverlayLocked(h)
                r
            }
            if (res.size >= 7) {
                val accepted = res[0] == 1
                stereoPairs = res[1]
                wideViews = res[2]
                uwViews = res[3]
                if ((accepted || uwViews > prevUwViews) && uw != null) {
                    lastRecordedUwTsNs = uw.timestampNs
                }
                val sector = res[4]
                liveWideCorners = res[5]
                liveUwCorners = res[6]
                uwMeanLuma = res.getOrElse(7) { -1 }
                if (sector >= 0 && camPosScratch[0].isFinite()) {
                    dome.updateFromCameraBoardNormal(
                        camPosScratch[0].toDouble(),
                        camPosScratch[1].toDouble(),
                        camPosScratch[2].toDouble(),
                        sensorOrientationDeg = sensorOrientationDeg,
                        recordSample = (ph == Phase.STEREO_COLLECTING && accepted),
                    )
                } else {
                    dome.markBoardLost()
                }
                val views = if (stereoExpected) stereoPairs else wideViews
                val qCovered = latestUwQuadCounts.count { it >= 6 }
                val extraUw = (uwViews - stereoPairs).coerceAtLeast(0)
                val domeComplete = views >= TARGET_STEREO_VIEWS && dome.hasGoodDomeCoverage()
                val uwEdgesDone = !stereoExpected || qCovered >= 4 || extraUw >= 16
                if (ph == Phase.STEREO_COLLECTING) {
                    statusNote = when {
                        !steadyEnough && (liveWideCorners >= 6 || liveUwCorners >= 6) ->
                            "Hold a bit steadier to snap sharp frame…"
                        domeComplete && !uwEdgesDone ->
                            "✓ Dome done! Slide board into yellow UW corners ($qCovered/4) or tap Solve Now"
                        stereoExpected && (extraUw > 0 || qCovered > 0) ->
                            "Half-ball: $stereoPairs/$TARGET_STEREO_VIEWS pairs · UW corners $qCovered/4 (+$extraUw UW)"
                        else ->
                            "Move steadily in a half-ball — also slide board into UW's 4 corners (green brackets)!"
                    }
                }
                dome.progressFrac = (views.toFloat() / TARGET_STEREO_VIEWS.toFloat()).coerceIn(0f, 1f)

                val readyAutoSolve = ph == Phase.STEREO_COLLECTING && domeComplete && uwEdgesDone
                main.post {
                    onStateChanged()
                    if (readyAutoSolve && phase == Phase.STEREO_COLLECTING) {
                        triggerStereoSolve()
                    }
                }
            }
            return
        }

        if (ph == Phase.MOTION_WAIT || ph == Phase.MOTION_RECORDING) {
            if (nowNs - lastMotionFeedNs < MOTION_FEED_INTERVAL_NS) return
            lastMotionFeedNs = nowNs

            if (uw != null) {
                updateUwPreviewBitmap(uw)
            }
            camPosScratch.fill(Float.NaN)
            rpyScratch.fill(Float.NaN)
            val mask = withNativeHandleRead(0) { h ->
                val m = if (ph == Phase.MOTION_RECORDING) {
                    NativeLib.nativeRigCalibFeedMotionFrame(
                        h,
                        wideTsNs * 1e-9, wideY, wideStride, wideW, wideH,
                        (uw?.timestampNs ?: wideTsNs) * 1e-9, uw?.y, uw?.yStride ?: 0, uw?.width ?: 0, uw?.height ?: 0,
                        rpyScratch, camPosScratch,
                    )
                } else {
                    // Live board visibility preview while waiting to tap Start Step 3.
                    val wg = fillGuessAt(wideGuessBase, wideW, wideH, wideGuessScratch)
                    val ug = if (uw != null) fillGuessAt(uwGuessBase, uw.width, uw.height, uwGuessScratch) else null
                    val r = NativeLib.nativeRigCalibFeedStereoPair(
                        h,
                        wideY, wideStride, wideW, wideH, wg,
                        uw?.y, uw?.yStride ?: 0, uw?.width ?: 0, uw?.height ?: 0, ug,
                        false, camPosScratch,
                    )
                    if (r.size >= 7) {
                        liveWideCorners = r[5]
                        liveUwCorners = r[6]
                        uwMeanLuma = r.getOrElse(7) { -1 }
                    }
                    if (r.size >= 5 && r[4] >= 0) 1 else 0
                }
                refreshNativeLiveOverlayLocked(h)
                m
            }

            if (ph == Phase.MOTION_RECORDING) {
                if ((mask and 1) != 0) motionUwPoses++
                if ((mask and 2) != 0) motionWidePoses++
            }
            if (mask != 0 && camPosScratch[0].isFinite()) {
                dome.updateFromCameraBoardNormal(
                    camPosScratch[0].toDouble(),
                    camPosScratch[1].toDouble(),
                    camPosScratch[2].toDouble(),
                    sensorOrientationDeg = sensorOrientationDeg,
                    recordSample = (ph == Phase.MOTION_RECORDING),
                )
            } else {
                dome.markBoardLost()
            }
            main.post { onStateChanged() }
        }
    }

    fun domeSnapshot(): DomeCoverageTracker.Snapshot? =
        if (phase == Phase.STEREO_WAIT || phase == Phase.STEREO_COLLECTING ||
            phase == Phase.MOTION_WAIT || phase == Phase.MOTION_RECORDING
        ) {
            dome.snapshot()
        } else {
            null
        }

    fun dualPreviewSnapshot(): OverlayView.RigDualPreviewSnapshot? {
        val ph = phase
        val visualStep = ph == Phase.STEREO_WAIT || ph == Phase.STEREO_COLLECTING ||
            ph == Phase.MOTION_WAIT || ph == Phase.MOTION_RECORDING
        if (!visualStep) return null
        val uwNorm = latestUwNormCorners
        val wideNorm = latestWideNormCorners
        val quads = latestUwQuadCounts
        val uwCorners = uwNorm.size / 2
        val luma = uwMeanLuma
        val hdr = when {
            !stereoExpected -> "Wide · ${wideNorm.size / 2}c"
            uwCorners >= 8 -> "UW 120° · ${uwCorners}c"
            luma in 0..25 -> "UW 120° · DARK ($luma)"
            luma >= 215 -> "UW 120° · BRIGHT ($luma)"
            else -> "UW 120° · ${uwCorners}c"
        }
        val extraUw = (uwViews - stereoPairs).coerceAtLeast(0)
        val qDone = quads.count { it >= 6 }
        val ftr = when (ph) {
            Phase.STEREO_WAIT -> "Dashed box = Wide · Tap to zoom"
            Phase.STEREO_COLLECTING -> if (extraUw > 0) "Edges $qDone/4 · +$extraUw UW" else "Edges $qDone/4 · slide into corners"
            Phase.MOTION_WAIT -> "Keep board inside UW · Tap to zoom"
            Phase.MOTION_RECORDING -> "UW $motionUwPoses · Wide $motionWidePoses poses"
            else -> ""
        }
        return OverlayView.RigDualPreviewSnapshot(
            showUwPip = stereoExpected,
            uwBitmap = if (stereoExpected) latestUwBitmap else null,
            wideNormCorners = wideNorm,
            uwNormCorners = uwNorm,
            uwQuadCounts = quads,
            uwMeanLuma = luma,
            headerText = hdr,
            footerText = ftr,
            showEdgeGuides = stereoExpected && (ph == Phase.STEREO_WAIT || ph == Phase.STEREO_COLLECTING),
            uwDetected = uwCorners >= 8,
        )
    }

    private fun refreshNativeLiveOverlayLocked(handle: Long) {
        if (handle == 0L) return
        NativeLib.nativeRigCalibGetLiveOverlay(
            handle, liveWideOverlayScratch, liveUwOverlayScratch, liveOverlayStatsScratch,
        )
        val nW = liveOverlayStatsScratch[0].coerceIn(0, MAX_OVERLAY_CORNERS)
        val nU = liveOverlayStatsScratch[1].coerceIn(0, MAX_OVERLAY_CORNERS)
        latestWideNormCorners = if (nW > 0) liveWideOverlayScratch.copyOf(nW * 2) else FloatArray(0)
        latestUwNormCorners = if (nU > 0) liveUwOverlayScratch.copyOf(nU * 2) else FloatArray(0)
        latestUwQuadCounts = intArrayOf(
            liveOverlayStatsScratch[2],
            liveOverlayStatsScratch[3],
            liveOverlayStatsScratch[4],
            liveOverlayStatsScratch[5],
        )
    }

    private fun updateUwPreviewBitmap(uw: StereoLaserTriangulator.UwYuvFrame) {
        val w = uw.width
        val h = uw.height
        val stride = uw.yStride
        val src = uw.y
        if (w < 64 || h < 48 || stride < w || src.size < (h - 1) * stride + w) return
        val step = when {
            w >= 720 -> 4
            w >= 360 -> 2
            else -> 1
        }
        val sw = w / step
        val sh = h / step
        if (sw < 16 || sh < 12) return
        val rot = ((sensorOrientationDeg % 360) + 360) % 360
        val bw = if (rot % 180 == 0) sw else sh
        val bh = if (rot % 180 == 0) sh else sw
        val need = bw * bh
        if (uwPixBuf.size != need) {
            uwPixBuf = IntArray(need)
        }
        val pix = uwPixBuf
        when (rot) {
            90 -> {
                for (sy in 0 until sh) {
                    val rowOff = sy * step * stride
                    val dx = (sh - 1) - sy
                    for (sx in 0 until sw) {
                        val lum = src[rowOff + sx * step].toInt() and 0xFF
                        pix[sx * bw + dx] = (0xFF shl 24) or (lum shl 16) or (lum shl 8) or lum
                    }
                }
            }
            180 -> {
                for (sy in 0 until sh) {
                    val rowOff = sy * step * stride
                    val dstRow = ((sh - 1) - sy) * bw
                    for (sx in 0 until sw) {
                        val lum = src[rowOff + sx * step].toInt() and 0xFF
                        pix[dstRow + (sw - 1) - sx] = (0xFF shl 24) or (lum shl 16) or (lum shl 8) or lum
                    }
                }
            }
            270 -> {
                for (sy in 0 until sh) {
                    val rowOff = sy * step * stride
                    val dx = sy
                    for (sx in 0 until sw) {
                        val lum = src[rowOff + sx * step].toInt() and 0xFF
                        pix[((sw - 1) - sx) * bw + dx] = (0xFF shl 24) or (lum shl 16) or (lum shl 8) or lum
                    }
                }
            }
            else -> {
                for (sy in 0 until sh) {
                    val rowOff = sy * step * stride
                    val dstRow = sy * bw
                    for (sx in 0 until sw) {
                        val lum = src[rowOff + sx * step].toInt() and 0xFF
                        pix[dstRow + sx] = (0xFF shl 24) or (lum shl 16) or (lum shl 8) or lum
                    }
                }
            }
        }
        val slot = uwBmpNextIdx
        var bmp = uwBmpRing[slot]
        if (bmp == null || bmp.isRecycled || bmp.width != bw || bmp.height != bh) {
            bmp = Bitmap.createBitmap(bw, bh, Bitmap.Config.ARGB_8888)
            uwBmpRing[slot] = bmp
        }
        bmp.setPixels(pix, 0, bw, 0, 0, bw, bh)
        latestUwBitmap = bmp
        uwBmpNextIdx = 1 - slot
    }

    fun uiState(): UiState {
        val imuCount = synchronized(imuLock) {
            if (phase == Phase.IMU_RECORDING || phase == Phase.IMU_WAIT) stillImu.size else motionGyro.size
        }
        return UiState(
            phase = phase,
            stereoExpected = stereoExpected,
            refFocusDiopters = refFocusDiopters,
            imuElapsedSec = imuElapsedSec,
            imuTargetSec = IMU_DURATION_SEC,
            imuSamples = imuCount,
            imuStillOk = imuStillOk,
            imuNoise = imuNoise,
            stereoPairs = stereoPairs,
            stereoTarget = TARGET_STEREO_VIEWS,
            wideViews = wideViews,
            uwViews = uwViews,
            liveWideCorners = liveWideCorners,
            liveUwCorners = liveUwCorners,
            uwMeanLuma = uwMeanLuma,
            wideModel = solvedWide,
            uwModel = solvedUw,
            stereoModel = solvedStereo,
            motionElapsedSec = motionElapsedSec,
            motionTargetSec = MOTION_DURATION_SEC,
            motionUwPoses = motionUwPoses,
            motionWidePoses = motionWidePoses,
            motionImuSamples = imuCount,
            statusNote = statusNote,
            finalResult = finalResult,
        )
    }

    fun redoMotionStep() {
        if (!active) return
        finalResult = null
        enterMotionWait("Redo Step 3: smoothly cover the full dome (tilt, roll, twist & translate).")
    }

    fun cancel(silent: Boolean = false) {
        stopImuSensors()
        main.removeCallbacks(tickRunnable)
        phase = Phase.IDLE
        finalResult = null
        latestUwBitmap = null
        latestWideNormCorners = FloatArray(0)
        latestUwNormCorners = FloatArray(0)
        latestUwQuadCounts = IntArray(4)
        val wl = handleLock.writeLock()
        wl.lock()
        try {
            val h = nativeHandle
            nativeHandle = 0L
            if (h != 0L) {
                runCatching { NativeLib.nativeRigCalibDestroy(h) }
            }
        } finally {
            wl.unlock()
        }
        if (!silent) onStateChanged()
    }

    fun release() {
        cancel(silent = true)
        imuThread?.quitSafely()
        imuThread = null
        imuHandler = null
        solverExec.shutdownNow()
    }

    private fun startImuSensors() {
        if (imuListening) return
        val sm = sensorManager ?: (context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager)
            ?.also { sensorManager = it } ?: return
        val thr = imuThread ?: HandlerThread("es-rig-imu").apply {
            priority = Thread.MAX_PRIORITY
            start()
            imuThread = this
            val hInit = Handler(looper)
            imuHandler = hInit
            hInit.post {
                runCatching {
                    if (NativeLib.hasSuperVins) {
                        NativeLib.nativePinCurrentThreadToLittle("es-rig-imu", 0)
                    }
                }
            }
        }
        val h = imuHandler ?: Handler(thr.looper).also { imuHandler = it }
        val accel = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
            ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        val gyro = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
            ?: sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        accel?.let { sm.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_FASTEST, h) }
        gyro?.let { sm.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_FASTEST, h) }
        imuListening = true
    }

    private fun stopImuSensors() {
        if (!imuListening) return
        sensorManager?.unregisterListener(imuListener)
        imuListening = false
    }

    private fun fillGuessAt(g: IntrinsicsGuess?, w: Int, h: Int, dst: DoubleArray): DoubleArray? {
        if (g == null || w < 160 || h < 120 || g.width <= 1.0 || g.height <= 1.0) return null
        val sx = w.toDouble() / g.width
        val sy = h.toDouble() / g.height
        dst[0] = g.fx * sx
        dst[1] = g.fy * sy
        dst[2] = (g.cx + 0.5) * sx - 0.5
        dst[3] = (g.cy + 0.5) * sy - 0.5
        return dst
    }

    /** Linearly interpolates raw accel onto every gyro timestamp into a packed 7-double-per-sample array. */
    private fun pairImuStreams(gyros: List<ImuVec>, accels: List<ImuVec>): DoubleArray {
        if (gyros.size < 200 || accels.size < 200) return DoubleArray(0)
        val gSorted = gyros.sortedBy { it.tsSec }
        val aSorted = accels.sortedBy { it.tsSec }
        val out = DoubleArray(gSorted.size * 7)
        var ai = 0
        var n = 0
        val aFirst = aSorted.first().tsSec
        val aLast = aSorted.last().tsSec
        for (g in gSorted) {
            if (g.tsSec < aFirst || g.tsSec > aLast) continue
            while (ai + 1 < aSorted.size && aSorted[ai + 1].tsSec < g.tsSec) ai++
            val a0 = aSorted[ai]
            val a1 = aSorted[min(ai + 1, aSorted.size - 1)]
            val span = a1.tsSec - a0.tsSec
            val f = if (span > 1e-9) ((g.tsSec - a0.tsSec) / span).coerceIn(0.0, 1.0) else 0.0
            val b = n * 7
            out[b] = g.tsSec
            out[b + 1] = a0.x + f * (a1.x - a0.x)
            out[b + 2] = a0.y + f * (a1.y - a0.y)
            out[b + 3] = a0.z + f * (a1.z - a0.z)
            out[b + 4] = g.x
            out[b + 5] = g.y
            out[b + 6] = g.z
            n++
        }
        return if (n == gSorted.size) out else out.copyOf(n * 7)
    }

    private fun parseCamJson(o: JSONObject?): RigCalibrationWriter.CamIntrinsics? {
        if (o == null || !o.optBoolean("valid", false)) return null
        val dArr = o.optJSONArray("dist")
        val dist = DoubleArray(5) { i -> dArr?.optDouble(i, 0.0) ?: 0.0 }
        return RigCalibrationWriter.CamIntrinsics(
            width = o.optInt("width", 0),
            height = o.optInt("height", 0),
            fx = o.optDouble("fx", 0.0),
            fy = o.optDouble("fy", 0.0),
            cx = o.optDouble("cx", 0.0),
            cy = o.optDouble("cy", 0.0),
            dist = dist,
            rmsPx = o.optDouble("rms", 0.0),
            distModel = o.optString("dist_model", ""),
            coveragePct = o.optDouble("coverage_pct", 0.0),
            edgeDistortPx960 = o.optDouble("edge_distort_px", Double.NaN),
        ).takeIf { it.width >= 160 && it.height >= 120 && it.fx > 10.0 && it.fy > 10.0 }
    }

    private fun parseStereoJson(o: JSONObject?): RigCalibrationWriter.StereoResult? {
        if (o == null || !o.optBoolean("valid", false)) return null
        val tUwWide = jsonToDoubleArray(o.optJSONArray("t_uw_from_wide"), 16) ?: return null
        val tWideUw = jsonToDoubleArray(o.optJSONArray("t_wide_from_uw"), 16) ?: return null
        return RigCalibrationWriter.StereoResult(
            tUwFromWide = tUwWide,
            tWideFromUw = tWideUw,
            baselineMeters = o.optDouble("baseline_meters", 0.0),
            relativeAngleDeg = o.optDouble("relative_angle_deg", 0.0),
            rmsPx = o.optDouble("rms", 0.0),
        )
    }

    private fun parseCamImuJson(o: JSONObject): RigCalibrationWriter.CamImuResult? {
        val tWide = jsonToDoubleArray(o.optJSONArray("t_wide_imu"), 16) ?: return null
        val tUw = jsonToDoubleArray(o.optJSONArray("t_uw_imu"), 16) ?: return null
        val bg = jsonToDoubleArray(o.optJSONArray("bg"), 3) ?: DoubleArray(3)
        val ba = jsonToDoubleArray(o.optJSONArray("ba"), 3) ?: DoubleArray(3)
        return RigCalibrationWriter.CamImuResult(
            primaryCam = o.optString("primary", "wide"),
            tWideImu = tWide,
            tUwImu = tUw,
            tdWideSec = o.optDouble("td_wide_s", 0.0),
            tdUwSec = o.optDouble("td_uw_s", 0.0),
            rotRmsDeg = o.optDouble("rot_rms_deg", 0.0),
            accelRmsMps = o.optDouble("accel_rms_mps", 0.0),
            rotPairs = o.optInt("rot_pairs", 0),
            accelTriples = o.optInt("accel_triples", 0),
            stereoRotCheckDeg = o.optDouble("stereo_rot_check_deg", 0.0),
            bg = bg,
            ba = ba,
        )
    }

    private fun jsonToDoubleArray(arr: JSONArray?, expectedLen: Int): DoubleArray? {
        if (arr == null || arr.length() < expectedLen) return null
        return DoubleArray(expectedLen) { i -> arr.optDouble(i, Double.NaN) }
            .takeIf { a -> a.all(Double::isFinite) }
    }

    companion object {
        private const val TAG = "FullRigCalib"
        const val IMU_DURATION_SEC = 10.0
        const val MOTION_DURATION_SEC = 35.0
        const val TARGET_STEREO_VIEWS = 32
        const val MIN_SOLVE_STEREO_VIEWS = 18
        private const val STEREO_FEED_INTERVAL_NS = 75_000_000L // ~13 Hz
        private const val MOTION_FEED_INTERVAL_NS = 38_000_000L // ~26 Hz
        private const val STEREO_MAX_GYRO_RAD_S = 0.45 // ~26 deg/s stillness gate eliminates blur & RS skew
        private const val STEREO_MAX_SYNC_SKEW_NS = 25_000_000L // 25 ms max Wide-vs-UW pair skew
        private const val TARGET_AXIS_EXC_RAD = 6.0
        private const val TARGET_MOTION_EXC = 5.0
        private const val MAX_OVERLAY_CORNERS = 64

        /** Formats Step-2 stereo summary safely even when [reasonTail] contains `%` (e.g. "coverage 52% — ..."). */
        internal fun formatStep2Summary(
            prefix: String,
            wideGrade: String,
            wideRmsPx: Double,
            uwGrade: String,
            uwRmsPx: Double,
            stereoGrade: String,
            stereoRmsPx: Double,
            baselineMm: Double,
            reasonTail: String,
        ): String = String.format(
            Locale.US,
            "%s Wide %s (%.2fpx) · UW %s (%.2fpx) · Stereo %s (%.2fpx, %.2fmm)%s",
            prefix,
            wideGrade, wideRmsPx,
            uwGrade, uwRmsPx,
            stereoGrade, stereoRmsPx, baselineMm,
            reasonTail,
        )
    }
}
