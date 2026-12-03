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
    /** Optional sub-pixel ArUco (DICT_4X4_50) 3D tag constellation tracker. */
    @Volatile var tagTracker: TagTracker? = null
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
    /** True while an active Fusion scan is unpaused by the user (manual Pause sets false). */
    @Volatile var recordingActive = false
    @Volatile var lastRangeEval: CaptureRangeGate.Eval =
        CaptureRangeGate.Eval(CaptureRangeGate.Status.UNKNOWN, Double.NaN, true, "none")
    @Volatile var rangeSkippedFrames = 0
    @Volatile var laserColor: String = "red"
    @Volatile var laserRidgeFilterEnabled: Boolean = true
    /** Latest world->camera 4x4 row-major VIO pose (metres) for high-res Splat stills. */
    @Volatile var lastVioPose16: DoubleArray? = null
    /** Latest camera-frame angular velocity (rad/s) from 480 Hz IMU for HD still rolling-shutter BA. */
    @Volatile var lastVioOmegaCam: FloatArray? = null
    /** Optional per-frame hook invoked on the processing thread for motion-triggered Splat stills. */
    @Volatile var splatAutoCaptureHook: ((RigidPose?) -> Unit)? = null
    /** Supplies hardware rolling-shutter readout duration (ns) from Camera2 CaptureResult. */
    @Volatile var rollingShutterSkewNsProvider: (() -> Long)? = null
    /** Active Wide + Ultrawide logical multi-camera rig (null in single-camera mode). */
    @Volatile var stereoRig: StereoCameraRig? = null
    /** Exp 2: Run SuperVINS VIO and TagTracker on 120° Ultrawide and transform poses into Wide frame. */
    @Volatile var stereoVioOnUltrawide: Boolean = false
    /** Exp 3: Run dual-camera epipolar stereo laser triangulation against paired Ultrawide frames. */
    @Volatile var stereoLaserEnabled: Boolean = false
    /** Exp 3: When true, replace plane LASER_CAM with stereo-triangulated points even if a plane is calibrated. */
    @Volatile var stereoLaserDirect: Boolean = false
    /** Latest epipolar stereo laser result (point count + plane delta cross-check) for the HUD. */
    @Volatile var lastStereoLaser: StereoLaserTriangulator.Result? = null
    /** Calibration-free online rigid laser plane auto-fitted from live Wide+UW stereo points. */
    val autoLaserPlane = AutoLaserPlane()
    val autoLaserPlaneFile: File = File(filesDir, "auto_laser_plane.json")
    /** True when the calibrated ChArUco `laser_plane.json` is actively supplying LASER_CAM. */
    @Volatile var usingCalibratedPlane: Boolean = false
    /** 3D VIO-anchored Scan Box & target tracker for Tracking AF & strict 3D wall crop. */
    val targetTracker = TargetTracker3D()
    /** Multi-depth VCM focus-sweep controller & optical DOF sharpness filter. */
    val focusSweep = FocusSweepController()
    @Volatile var actualFocusDioptersProvider: ((Long) -> Float)? = null
    @Volatile var maxFocusDiopters: Float = 10.0f
    @Volatile var wideFocalLengthMm: Float = 5.4f
    @Volatile var refFocusDiopters: Float = Float.NaN
    @Volatile var focusSweepListener: ((FocusSweepController.State) -> Unit)? = null
    /** When true (and Box AF & Focus Sweep are OFF), live laser points continuously drive camera autofocus. */
    @Volatile var liveLaserAfEnabled: Boolean = true
    @Volatile var liveLaserAfListener: ((Float) -> Unit)? = null
    private var smoothedLiveLaserD: Double = Double.NaN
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
    @Volatile var sensorOrientation: Int = 90
    @Volatile var targetUpdateListener: ((TargetTracker3D.FrameUpdate?) -> Unit)? = null
    @Volatile var targetLockListener: ((TargetTracker3D.Anchor?, String) -> Unit)? = null
    private var lastSavedAutoPlaneRef: AutoLaserPlane.PlaneModel? = null
    private var lastLoggedAutoPlaneBaselineMm: Double = Double.NaN
    /** Live half-res 160p CREStereo depth/mask/AF/seed-cloud engine (shared with MainActivity). */
    @Volatile var stereoDepthEngine: StereoDepthEngine? = null
    @Volatile var stereoDepthEnabled: Boolean = false
    @Volatile var stereoLaserMaskEnabled: Boolean = true
    @Volatile var stereoTurntableMaskEnabled: Boolean = false
    @Volatile var stereoAccumulateSeedCloud: Boolean = false
    /** Nearest-cluster harmonic-mean focus diopters computed from triangulated laser points (works in dark laser exposure). */
    @Volatile var lastLaserFocusDiopters: Float = Float.NaN
    /** Dynamic stereo pairing window: 16 ms at <=30 fps, 7.5 ms at 60 fps so adjacent frames never cross-pair. */
    @Volatile var stereoPairMaxGapNs: Long = STEREO_PAIR_MAX_GAP_NS
        private set

    fun updateTargetFps(targetFps: Int) {
        stereoPairMaxGapNs = if (targetFps >= 50) 7_500_000L else STEREO_PAIR_MAX_GAP_NS
    }
    /** Latest stereo laser foreground/ghost filter counts for the HUD. */
    @Volatile var lastStereoMaskStats: StereoDepthEngine.FilterStats = StereoDepthEngine.FilterStats(0, 0, 0, 0)
    /** When true, pauses Wide cam1 in Stereo SuperVINS while laser hits inside the 3D Scan Box (false = keep Stereo VIO ON). */
    @Volatile var pauseWideVioInBoxEnabled: Boolean = true
        set(value) {
            field = value
            if (!value) wideVioPausedByBoxLaser = false
        }
    /** True while a 3D Scan Box is active and the laser is hitting inside it (Wide VIO paused -> Mono UW VIO). */
    @Volatile var wideVioPausedByBoxLaser: Boolean = false
        private set
    @Volatile var uwDeliveredFrames: Long = 0L
    @Volatile private var latestUwFrame: StereoLaserTriangulator.UwYuvFrame? = null
    private val frameOmegaCam = DoubleArray(3)
    private val frameVelCam = DoubleArray(3)
    private val uwOmegaTmp = DoubleArray(3)
    private val uwVelTmp = DoubleArray(3)

    private class WideYFrame(
        val y: ByteArray,
        val yStride: Int,
        val width: Int,
        val height: Int,
        val timestampNs: Long,
    )
    @Volatile private var latestWideForStereo: WideYFrame? = null
    @Volatile private var lastStereoPairTsNs: Long = -1L

    // Reusable single-thread YUV pools (both uwImageListener and onImageAvailable run on `handler`),
    // eliminating ~65 MB/sec of Large Object Space allocations and 1 Hz CMC GC stalls.
    private var uwYPool = ByteArray(0)
    private var uwUPool = ByteArray(0)
    private var uwVPool = ByteArray(0)
    private var wideYPool = ByteArray(0)

    private fun copyWideYIntoPool(buf: ByteBuffer): ByteArray {
        val dup = buf.duplicate().also { it.rewind() }
        val n = dup.remaining()
        if (wideYPool.size != n) wideYPool = ByteArray(n)
        dup.get(wideYPool)
        return wideYPool
    }

    /** Secondary Camera2 ImageReader listener for the physical Ultrawide YUV stream (runs on [handler]). */
    val uwImageListener = ImageReader.OnImageAvailableListener { reader ->
        val img = try {
            reader.acquireLatestImage()
        } catch (_: IllegalStateException) {
            null
        } ?: return@OnImageAvailableListener
        try {
            uwDeliveredFrames++
            val p = img.planes
            val yDup = p[0].buffer.duplicate().also { it.rewind() }
            val yLen = yDup.remaining()
            if (uwYPool.size != yLen) uwYPool = ByteArray(yLen)
            yDup.get(uwYPool)
            val uDup = p[1].buffer.duplicate().also { it.rewind() }
            val uLen = uDup.remaining()
            if (uwUPool.size != uLen) uwUPool = ByteArray(uLen)
            uDup.get(uwUPool)
            val vDup = p[2].buffer.duplicate().also { it.rewind() }
            val vLen = vDup.remaining()
            if (uwVPool.size != vLen) uwVPool = ByteArray(vLen)
            vDup.get(uwVPool)
            val snap = StereoLaserTriangulator.UwYuvFrame(
                width = img.width,
                height = img.height,
                timestampNs = img.timestamp,
                y = uwYPool,
                yStride = p[0].rowStride,
                u = uwUPool,
                v = uwVPool,
                uvStride = p[1].rowStride,
                uvPixelStride = p[1].pixelStride,
            )
            latestUwFrame = snap
            val vr = vio
            if (vr != null && vr.tracking) {
                if (vr.stereoSuperVinsRig != null) {
                    if (vr.stereoVioCamera != null && wideVioPausedByBoxLaser) {
                        // Laser is inside the 3D Scan Box -> switch off Wide stereo VIO on the fly
                        // and run pure fixed-focus Ultrawide + IMU with zero reset.
                        if (snap.timestampNs != lastStereoPairTsNs) {
                            lastStereoPairTsNs = snap.timestampNs
                            vr.dispatchVisualFrameBytes(snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs)
                        }
                    } else {
                        // Laser is outside the 3D Scan Box (or no box) -> full Stereo VIO (UW + Wide).
                        val wf = latestWideForStereo
                        if (wf != null && kotlin.math.abs(wf.timestampNs - snap.timestampNs) <= stereoPairMaxGapNs &&
                            snap.timestampNs != lastStereoPairTsNs
                        ) {
                            lastStereoPairTsNs = snap.timestampNs
                            if (vr.stereoVioCamera != null) {
                                vr.dispatchVisualFramePair(
                                    snap.y, snap.yStride, snap.width, snap.height,
                                    wf.y, wf.yStride, wf.width, wf.height,
                                    snap.timestampNs,
                                )
                            } else {
                                vr.dispatchVisualFramePair(
                                    wf.y, wf.yStride, wf.width, wf.height,
                                    snap.y, snap.yStride, snap.width, snap.height,
                                    wf.timestampNs,
                                )
                            }
                        }
                    }
                } else if (stereoVioOnUltrawide && vr.stereoVioCamera != null) {
                    // Mono UW VIO: dispatch UW directly on arrival.
                    vr.dispatchVisualFrameBytes(snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs)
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
        val loaded = autoLaserPlane.loadFromFile(autoLaserPlaneFile)
        if (loaded != null) {
            lastSavedAutoPlaneRef = loaded
            lastLoggedAutoPlaneBaselineMm = loaded.baselineMm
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

    /** Clears the locked rigid laser plane in memory and on disk so stereo re-fits fresh. */
    fun clearAutoLaserPlane() {
        autoLaserPlane.reset()
        lastSavedAutoPlaneRef = null
        lastLoggedAutoPlaneBaselineMm = Double.NaN
        runCatching { autoLaserPlaneFile.delete() }
    }

    fun resetRangeGate() {
        rangeGate.reset()
        rangeSkippedFrames = 0
    }

    // Instrumentation: rates and per-stage times, logged once a second while frames run.
    private var deliveredFrames = 0L
    private var lastLogNs = 0L
    private var lastLogDelivered = 0L
    private var lastLogProcessed = 0L
    private var lastBoardMs = 0.0
    private var lastLaserMs = 0.0
    private var lastStLaserMs = 0.0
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
        handler.post {
            try {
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
        pullMessages()
        main.post { done(msg) }
    }

    override fun onImageAvailable(reader: ImageReader) {
        val img = try {
            reader.acquireLatestImage()
        } catch (e: IllegalStateException) {
            null // reader closed by a resolution switch
        } ?: return
        deliveredFrames++
        var visualDispatched = false
        try {
            if (handle == 0L) return
            val cycle0 = System.nanoTime()
            val p = img.planes
            if (img.width != loggedW || img.height != loggedH) {
                loggedW = img.width
                loggedH = img.height
                Log.i(TAG, "frames ${img.width}x${img.height}: y stride ${p[0].rowStride}, " +
                    "uv stride ${p[1].rowStride} pixel stride ${p[1].pixelStride}")
            }
            val out = results.writeBuffer()
            val t0 = System.nanoTime()
            var arPose: DoubleArray? = null
            var frameVioPose: DoubleArray? = null
            var frameVioPoseUw: DoubleArray? = null
            var haveVioTwist = false
            val rig = stereoRig
            val vr = vio
            val vioIsUw = vr != null && vr.stereoVioCamera != null && rig != null
            val tVio0 = System.nanoTime()
            if (vr != null && vr.tracking) {
                try {
                    frameOmegaCam.fill(0.0)
                    frameVelCam.fill(0.0)
                    if (vioIsUw && rig != null) {
                        uwOmegaTmp.fill(0.0)
                        uwVelTmp.fill(0.0)
                        val poseUw = vr.getPoseAndTwistAtFrame(img.timestamp, uwOmegaTmp, uwVelTmp)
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
            // Run TagTracker BEFORE the Rust engine so live AR poses, pose16, cloud.ply,
            // liveMeshListener, TrackerRecorder, and SplatCaptureSession all receive the
            // exact same synchronous tag-anchored pose.
            val uwSnap = latestUwFrame?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= 45_000_000L }
            var tagSnap: TagTracker.Snapshot? = null
            var tagPoseWide16: DoubleArray? = null
            var tagUsedUw = false
            val tt = tagTracker
            if (tt != null && tt.enabled) {
                val uwGuess = rig?.uwInfo?.guess
                if (stereoVioOnUltrawide && rig != null && uwSnap != null && uwGuess != null && uwGuess.width > 1.0) {
                    val uwScale = activeUwFocalScale()
                    val sx = uwSnap.width.toDouble() / uwGuess.width
                    val sy = uwSnap.height.toDouble() / uwGuess.height
                    val uFx = uwGuess.fx * sx * uwScale
                    val uFy = uwGuess.fy * sy * uwScale
                    val uCx = (uwGuess.cx + 0.5) * sx - 0.5
                    val uCy = (uwGuess.cy + 0.5) * sy - 0.5
                    val vioForTagUw = frameVioPoseUw
                        ?: frameVioPose?.let { StereoCameraRig.transformPoseWideToUw(it, rig.tUwFromWide) }
                    tagSnap = tt.processFrame(
                        ByteBuffer.wrap(uwSnap.y), uwSnap.yStride, uwSnap.width, uwSnap.height,
                        uFx, uFy, uCx, uCy, uwGuess.dist,
                        vioPose16 = vioForTagUw,
                    )
                    tagPoseWide16 = tagSnap?.pose16?.let { StereoCameraRig.transformPoseUwToWide(it, rig.tWideFromUw) }
                    tagUsedUw = true
                } else {
                    refreshTagIntrinsics(img.width, img.height)
                    if (tagK[0] > 0.0 && tagK[1] > 0.0) {
                        tagSnap = tt.processFrame(
                            p[0].buffer, p[0].rowStride, img.width, img.height,
                            tagK[0], tagK[1], tagK[2], tagK[3], arDist,
                            vioPose16 = frameVioPose,
                        )
                        tagPoseWide16 = tagSnap?.pose16
                    }
                }
            }
            val activePose16: DoubleArray? = when (tt?.mode) {
                TagTracker.Mode.VIO_PLUS_TAGS -> tagPoseWide16 ?: frameVioPose
                TagTracker.Mode.TAGS_ONLY -> tagPoseWide16
                else -> if (preferTagPose) tagPoseWide16 else frameVioPose
            }
            if (vr !== lastVio) {
                lastVio = vr
                if (arLane) {
                    arLane = false
                    arLaneReady = false
                    useVioPose = false
                    sendArMode(false)
                }
                anchorSet = false
                anchorGood = 0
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
            var n = if (arPose != null) NativeLib.nativeProcessAr(
                handle,
                p[0].buffer, p[0].rowStride,
                p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                img.width, img.height, img.timestamp, arPose, arK, 1.0, out.data,
            ) else NativeLib.nativeProcess(
                handle,
                p[0].buffer, p[0].rowStride,
                p[1].buffer, p[2].buffer, p[1].rowStride, p[1].pixelStride,
                img.width, img.height, img.timestamp, out.data,
            )
            out.procMs = (System.nanoTime() - t0) / 1e6
            lastVioMs = if (vr != null && vr.tracking) vioCallMs else 0.0
            if (n < 0) {
                // the frame was processed but its layers did not fit: grow for next time
                out.data = FloatArray(-n * 2)
                n = 0
            }
            out.length = n
            out.timestampNs = img.timestamp
            if (n == 0) return
            // Cache engine intrinsics as a fallback for TagTracker when live_intrinsics.json is absent.
            val engFx = out[FrameResult.H.FX].toDouble()
            val engFy = out[FrameResult.H.FY].toDouble()
            if (engFx > 0.0 && engFy > 0.0) {
                lastEngineK[0] = engFx
                lastEngineK[1] = engFy
                lastEngineK[2] = out[FrameResult.H.CX].toDouble()
                lastEngineK[3] = out[FrameResult.H.CY].toDouble()
                lastEngineKW = img.width
                lastEngineKH = img.height
            }
            if (laserRidgeFilterEnabled) {
                LaserStripeFilter.filterInPlace(
                    out,
                    LaserStripeFilter.YuvPlanes(
                        width = img.width,
                        height = img.height,
                        y = p[0].buffer,
                        yStride = p[0].rowStride,
                        u = p[1].buffer,
                        v = p[2].buffer,
                        uvStride = p[1].rowStride,
                        uvPixelStride = p[1].pixelStride,
                    ),
                    laserColor,
                    skipSpatialBand = targetTracker.anchor != null,
                )
            }
            if (!tagUsedUw && tt != null && tt.enabled && tt.maskLaser && tagSnap != null && tagSnap.tags.isNotEmpty()) {
                TagTracker.maskLaserInPlace(out, tagSnap.tags)
            }
            // Exp 3: Dual-camera epipolar stereo laser triangulation (Wide + Ultrawide).
            // Always invoke even if `uwSnap == null` so an already-locked `AutoLaserPlane` still
            // triangulates 100% of Wide frames with zero dropped LASER_CAM flickers!
            if (stereoLaserEnabled && rig != null) {
                val tSt0 = System.nanoTime()
                runStereoLaserTriangulation(out, img.width, img.height, img.timestamp, uwSnap, rig, haveVioTwist)
                lastStLaserMs = (System.nanoTime() - tSt0) / 1e6
            } else {
                lastStereoLaser = null
                lastStLaserMs = 0.0
            }
            // Rolling-shutter compensation: un-skew every triangulated LASER_CAM point from its
            // sensor row time back to the frame midpoint pose using 480 Hz bias-corrected IMU twist.
            if (haveVioTwist) {
                val skewNs = rollingShutterSkewNsProvider?.invoke() ?: 0L
                if (skewNs in 1_000_000L..40_000_000L) {
                    LaserRollingShutter.unskewLaserCamInPlace(
                        out, skewNs * 1e-9, frameOmegaCam, frameVelCam, img.height,
                    )
                }
            }
            val vioRigidForStereo = activePose16?.let { RigidPose.fromRowMajor16(it, 1.0) }
            val sde = stereoDepthEngine
            // Non-blocking half-res (160x120, ~77ms NPU) CREStereo dispatch: copy Wide YUV only when idle.
            if (stereoDepthEnabled && sde != null && sde.enabled && sde.ready && !sde.isBusy() &&
                rig != null && uwSnap != null
            ) {
                val wyDup = p[0].buffer.duplicate().also { it.rewind() }
                val wuDup = p[1].buffer.duplicate().also { it.rewind() }
                val wvDup = p[2].buffer.duplicate().also { it.rewind() }
                val wyBytes = ByteArray(wyDup.remaining()).also { wyDup.get(it) }
                val wuBytes = ByteArray(wuDup.remaining()).also { wuDup.get(it) }
                val wvBytes = ByteArray(wvDup.remaining()).also { wvDup.get(it) }
                sde.submitPair(
                    wyBytes, wuBytes, wvBytes,
                    p[0].rowStride, p[1].rowStride, p[1].pixelStride,
                    img.timestamp,
                    uwSnap,
                    vioRigidForStereo,
                    accumulateSeedCloud = stereoAccumulateSeedCloud,
                )
            }
            // Live laser harmonic-mean focus + stereo foreground/ghost/3D-volume gating BEFORE VIO, TSDF, and recording.
            run {
                var rawCamPts: FloatArray? = null
                var rawCamCount = 0
                out.forEachLayer { kind, stride, count, offset ->
                    if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && rawCamPts == null) {
                        rawCamPts = FloatArray(count * 3)
                        System.arraycopy(out.data, offset, rawCamPts!!, 0, count * 3)
                        rawCamCount = count
                    }
                }
                val pts = rawCamPts
                if (pts != null && rawCamCount > 0) {
                    val lFocus = StereoDepthEngine.focusDioptersFromLaserCamMm(pts, rawCamCount)?.first
                    if (lFocus != null && lFocus.isFinite()) lastLaserFocusDiopters = lFocus
                    if (stereoLaserMaskEnabled && sde != null) {
                        val liveSnap = sde.freshSnapshot(maxAgeMs = 700L)
                        val lockedVol = sde.lockedVolume
                        if (liveSnap != null || lockedVol != null) {
                            val stats = StereoDepthEngine.filterLaserPoints(
                                pointsCamMm = pts,
                                pointCount = rawCamCount,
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
                                StereoLaserTriangulator.replaceLaserCamInResult(out, pts, stats.kept)
                            }
                        } else {
                            lastStereoMaskStats = StereoDepthEngine.FilterStats(rawCamCount, rawCamCount, 0, 0)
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
            updateAnchor(out, activePose16, img.width, img.height)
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
                        camPts = FloatArray(count * 3)
                        System.arraycopy(out.data, offset, camPts!!, 0, count * 3)
                        camCount = count
                    }
                }
                if (vioIsUw && rig != null) {
                    val lc = camPts
                    val uwMaskPx = if (lc != null && camCount >= 3 && uwSnap != null) {
                        projectLaserCamToUwPixels(lc, camCount, rig, uwSnap.width, uwSnap.height)
                    } else FloatArray(0)
                    v.setLaserPixels(uwMaskPx, uwSnap?.width ?: 640, uwSnap?.height ?: 480)
                    if (v.stereoSuperVinsRig != null && v.tracking) {
                        if (wideVioPausedByBoxLaser) {
                            // Laser inside 3D box: UW-only VIO dispatched on arrival (or here if pending).
                            if (uwSnap != null && uwSnap.timestampNs != lastStereoPairTsNs) {
                                lastStereoPairTsNs = uwSnap.timestampNs
                                v.dispatchVisualFrameBytes(uwSnap.y, uwSnap.yStride, uwSnap.width, uwSnap.height, uwSnap.timestampNs)
                            }
                            visualDispatched = true
                        } else {
                            val wideBytes = copyWideYIntoPool(p[0].buffer)
                            val pairedUw = uwSnap?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= stereoPairMaxGapNs }
                            if (pairedUw != null && pairedUw.timestampNs != lastStereoPairTsNs) {
                                lastStereoPairTsNs = pairedUw.timestampNs
                                v.dispatchVisualFramePair(
                                    pairedUw.y, pairedUw.yStride, pairedUw.width, pairedUw.height,
                                    wideBytes, p[0].rowStride, img.width, img.height,
                                    pairedUw.timestampNs,
                                )
                                visualDispatched = true
                            } else {
                                // UW for this frame hasn't arrived yet: cache Wide so uwImageListener pairs it 1–2 ms later.
                                latestWideForStereo = WideYFrame(wideBytes, p[0].rowStride, img.width, img.height, img.timestamp)
                                visualDispatched = true
                            }
                        }
                    } else {
                        // Mono UW visual frames are dispatched directly from uwImageListener at UW's exact timestamp.
                        visualDispatched = true
                    }
                } else {
                    // Update exact current-frame pixel laser mask (both Kotlin per-pixel and C++ pixel PCA band)
                    // BEFORE dispatching the async visual VIO frame so zero 1-frame mask lag remains.
                    v.setLaserPixels(px ?: FloatArray(0), img.width, img.height)
                    if (v.tracking) {
                        if (v.stereoSuperVinsRig != null) {
                            val wideBytes = copyWideYIntoPool(p[0].buffer)
                            val pairedUw = uwSnap?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= stereoPairMaxGapNs }
                            if (pairedUw != null && pairedUw.timestampNs != lastStereoPairTsNs) {
                                lastStereoPairTsNs = pairedUw.timestampNs
                                v.dispatchVisualFramePair(
                                    wideBytes, p[0].rowStride, img.width, img.height,
                                    pairedUw.y, pairedUw.yStride, pairedUw.width, pairedUw.height,
                                    img.timestamp,
                                )
                            } else {
                                latestWideForStereo = WideYFrame(wideBytes, p[0].rowStride, img.width, img.height, img.timestamp)
                            }
                        } else {
                            v.dispatchVisualFrame(p[0].buffer, p[0].rowStride, img.width, img.height, img.timestamp)
                        }
                        visualDispatched = true
                    }
                }
                val lc = camPts
                if (lc != null && camCount >= 3) v.feedLaserPointsCamMm(out.timestampNs, lc, camCount)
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
            // One-shot Wide RGB+Pose snapshot for 2-Angle NPU Auto Box (only allocates on user tap).
            val autoBoxCb = pendingAutoBoxCapture
            if (autoBoxCb != null) {
                pendingAutoBoxCapture = null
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
                    pose = vioRigid,
                    sensorOrientation = sensorOrientation,
                )
                try {
                    autoBoxCb(snap)
                } catch (t: Throwable) {
                    Log.w(TAG, "AutoBox snapshot callback failed", t)
                }
            }
            // Process any tap-to-lock target and update live tracking (works immediately even pre-VIO!).
            val targetUpdate: TargetTracker3D.FrameUpdate? = run {
                val tap = pendingTargetTap
                val fx = out[FrameResult.H.FX].toDouble()
                val fy = out[FrameResult.H.FY].toDouble()
                val cx = out[FrameResult.H.CX].toDouble()
                val cy = out[FrameResult.H.CY].toDouble()
                var camOff = -1
                var camCnt = 0
                var rawOff = -1
                var rawCnt = 0
                if (tap != null || targetTracker.isLocked) {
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
                val nudge = pendingBoxDepthNudgeM
                if (nudge != 0.0) {
                    pendingBoxDepthNudgeM = 0.0
                    targetTracker.nudgeDepthAlongView(nudge, vioRigid)
                }
                if (tap != null) {
                    pendingTargetTap = null
                    val fallbackM = lastRangeEval.distanceMm.takeIf { it.isFinite() && it in 80.0..1500.0 }
                        ?.let { it * 0.001 } ?: 0.30
                    val lockedUpd = targetTracker.lockFromTap(
                        tapU = tap.first,
                        tapV = tap.second,
                        frameW = img.width,
                        frameH = img.height,
                        fx = fx, fy = fy, cx = cx, cy = cy,
                        pose = vioRigid,
                        laserCamMm = camSlice,
                        laserCount = camCnt,
                        laserRawPx = rawSlice,
                        laserRawCount = rawCnt,
                        fallbackDepthM = fallbackM,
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
                        img.width, img.height, fx, fy, cx, cy, vioRigid,
                        camSlice, camCnt, rawSlice, rawCnt,
                    )
                } else null
                // Optionally pause Wide stereo VIO while laser is inside the 3D Scan Box; resume stereo outside!
                wideVioPausedByBoxLaser = pauseWideVioInBoxEnabled && targetTracker.anchor != null && upd?.laserInTarget == true
                targetUpdateListener?.invoke(upd)
                upd
            }
            val stereoFallbackMm = stereoDepthEngine?.freshSnapshot(maxAgeMs = 700L)
                ?.foreground?.zMeanM?.let { it * 1000.0 } ?: Double.NaN
            val rangeEval = if (targetUpdate != null && targetUpdate.distanceM.isFinite()) {
                val src = if (targetUpdate.laserInTarget) "laser-target" else "target"
                rangeGate.evaluateDistance(targetUpdate.distanceM * 1000.0, src, rangeGateEnabled, rangeMinMm, rangeMaxMm)
            } else {
                rangeGate.evaluate(out, rangeGateEnabled, rangeMinMm, rangeMaxMm, stereoFallbackMm, "stereo")
            }
            lastRangeEval = rangeEval
            // Clip background-wall laser points AFTER range evaluation (so "Too far" stays accurate)
            // and BEFORE Live Mesh TSDF, TrackerRecorder (.f32), and 3D preview receive LASER_CAM.
            if (targetTracker.anchor != null && vioRigid != null) {
                clipLaserCamByTarget3D(out, vioRigid)
            } else {
                val maxLaserZ = if (focusSweep.enabled) {
                    maxOf(laserMaxDepthMm, focusSweep.farCm * 10.0).toFloat()
                } else {
                    laserMaxDepthMm.toFloat()
                }
                if (maxLaserZ < 1499f && (focusSweep.enabled || maxLaserZ < 1099f)) {
                    clipLaserCamByDepth(out, 80f, maxLaserZ)
                }
            }
            // Autofocus dispatch:
            // - Box AF ON: 3D Scan Box center drives focus (metric VCM + AF region), ignoring laser.
            // - Focus Sweep ON: continuously sweeps lens focus across detected multi-depth laser points.
            // - Default: live laser points inside the box continuously drive camera focus.
            if (boxAutofocusEnabled) {
                updateBoxAf(targetUpdate)
            } else if (focusSweep.enabled) {
                runFocusSweepPass(out, img.timestamp, haveVioTwist)
            } else {
                updateLiveLaserAf(out)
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
                    val status = rec.capture(img, out, out.procMs, activePose16)
                    recordedThisFrame = status == TrackerRecorder.CaptureStatus.LASER_ONLY ||
                        status == TrackerRecorder.CaptureStatus.KEYFRAME
                    keyframeThisFrame = status == TrackerRecorder.CaptureStatus.KEYFRAME
                } else {
                    rangeSkippedFrames++
                }
            }
            if (activePose16 != null) {
                lastVioPose16 = activePose16.copyOf()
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
                val dRate = (deliveredFrames - lastLogDelivered) / sec
                val pRate = (framesProcessed.toLong() - lastLogProcessed) / sec
                val v = vio
                val uwPart = if (stereoRig != null) " uw=%d".format(uwDeliveredFrames) else ""
                Log.i(TAG, "stage total=%.1f eng=%.1f board=%.1f laser=%.1f stLaser=%.1f vio=%.1f yconv=%.1f feat=%.1f mask=%.1f feed=%.1f snap=%.1f rest=%.1f ar=%d skipB=%d det=%d res=%dx%d delivered=%.1f processed=%.1f%s".format(
                    out.procMs, lastEngMs, lastBoardMs, lastLaserMs, lastStLaserMs, lastVioMs,
                    v?.tYConvMs ?: 0.0, v?.tFeatMs ?: 0.0, v?.tMaskMs ?: 0.0, v?.tFeedMs ?: 0.0,
                    lastSnapMs, lastRestMs, lastArLane, if (desiredSkipBoard) 1 else 0, v?.lastDetN ?: 0,
                    img.width, img.height, dRate, pRate, uwPart))
                lastLogNs = now
                lastLogDelivered = deliveredFrames
                lastLogProcessed = framesProcessed.toLong()
            }
        } catch (e: RuntimeException) {
            Log.e(TAG, "frame failed", e)
            report(e.message ?: "frame failed")
        } finally {
            // If we exited early (e.g. buffer resize or AR skip), still keep async VIO fed so init never stalls.
            val vrFin = vio
            if (!visualDispatched && vrFin != null && vrFin.tracking) {
                runCatching {
                    val p0 = img.planes[0]
                    val uwFin = latestUwFrame?.takeIf { kotlin.math.abs(it.timestampNs - img.timestamp) <= stereoPairMaxGapNs }
                    if (vrFin.stereoSuperVinsRig != null) {
                        if (vrFin.stereoVioCamera != null && wideVioPausedByBoxLaser) {
                            if (uwFin != null && uwFin.timestampNs != lastStereoPairTsNs) {
                                lastStereoPairTsNs = uwFin.timestampNs
                                vrFin.dispatchVisualFrameBytes(uwFin.y, uwFin.yStride, uwFin.width, uwFin.height, uwFin.timestampNs)
                            }
                        } else {
                            val wideBytes = copyWideYIntoPool(p0.buffer)
                            if (uwFin != null && uwFin.timestampNs != lastStereoPairTsNs) {
                                lastStereoPairTsNs = uwFin.timestampNs
                                if (vrFin.stereoVioCamera != null) {
                                    vrFin.dispatchVisualFramePair(
                                        uwFin.y, uwFin.yStride, uwFin.width, uwFin.height,
                                        wideBytes, p0.rowStride, img.width, img.height,
                                        uwFin.timestampNs,
                                    )
                                } else {
                                    vrFin.dispatchVisualFramePair(
                                        wideBytes, p0.rowStride, img.width, img.height,
                                        uwFin.y, uwFin.yStride, uwFin.width, uwFin.height,
                                        img.timestamp,
                                    )
                                }
                            } else {
                                latestWideForStereo = WideYFrame(wideBytes, p0.rowStride, img.width, img.height, img.timestamp)
                            }
                        }
                    } else if (vrFin.stereoVioCamera == null) {
                        vrFin.dispatchVisualFrame(p0.buffer, p0.rowStride, img.width, img.height, img.timestamp)
                    }
                }
            }
            img.close()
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
    ) {
        var rawOffset = -1
        var rawCount = 0
        var planePts: FloatArray? = null
        var planeCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
            } else if (!stereoLaserDirect && kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                planePts = FloatArray(count * 3)
                System.arraycopy(out.data, offset, planePts!!, 0, count * 3)
                planeCount = count
            }
        }
        if (rawOffset < 0 || rawCount < 4) {
            lastStereoLaser = null
            return
        }
        refreshArDist()
        val wFxBase = out[FrameResult.H.FX].toDouble()
        val wFyBase = out[FrameResult.H.FY].toDouble()
        val wCx = out[FrameResult.H.CX].toDouble()
        val wCy = out[FrameResult.H.CY].toDouble()
        if (!wFxBase.isFinite() || wFxBase <= 10.0 || !wFyBase.isFinite() || wFyBase <= 10.0) return

        // Compensate thin-lens focus breathing using the timestamp-matched physical lens focus so
        // multi-depth slices stay aligned to < 0.2 mm with zero forward/reverse sweep seam.
        val actualFocusD = actualFocusDioptersProvider?.invoke(wideTsNs)?.toDouble() ?: Double.NaN
        val refD = refFocusDiopters.toDouble()
        val breathScale = if (actualFocusD.isFinite() && refD.isFinite()) {
            FocusSweepController.focusBreathingScale(actualFocusD, refD, wideFocalLengthMm.toDouble())
        } else 1.0
        val wFx = wFxBase * breathScale
        val wFy = wFyBase * breathScale

        val wideCam = StereoLaserTriangulator.CameraModel(
            wideW, wideH, wFx, wFy, wCx, wCy, arDist,
        )

        val uwGuess = rig.uwInfo.guess
        val res: StereoLaserTriangulator.Result? = if (uw != null && uwGuess != null && uwGuess.width > 1.0 && uwGuess.height > 1.0) {
            val uwScale = activeUwFocalScale()
            val sx = uw.width.toDouble() / uwGuess.width
            val sy = uw.height.toDouble() / uwGuess.height
            val uwCam = StereoLaserTriangulator.CameraModel(
                uw.width, uw.height,
                uwGuess.fx * sx * uwScale, uwGuess.fy * sy * uwScale,
                (uwGuess.cx + 0.5) * sx - 0.5, (uwGuess.cy + 0.5) * sy - 0.5,
                uwGuess.dist,
            )
            val dtSec = (uw.timestampNs - wideTsNs) * 1e-9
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
            )
        } else null
        if (res != null) lastStereoLaser = res

        val prevPlane = autoLaserPlane.lockedPlane
        // Freeze the rigid laser plane while actively recording so sweeping onto far walls or
        // reflections can NEVER unlock or refit the plane mid-scan.
        val allowRefit = !recordingActive
        val activePlane = if (res != null && res.pointCount >= 16) {
            autoLaserPlane.feedStereoPoints(res.pointsWideMm, res.pointCount, allowRefit = allowRefit)
        } else {
            prevPlane
        }
        if (activePlane != null && activePlane !== lastSavedAutoPlaneRef && allowRefit &&
            activePlane.residualMadMm <= 2.4
        ) {
            if (autoLaserPlane.saveToFile(autoLaserPlaneFile)) {
                lastSavedAutoPlaneRef = activePlane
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
        // Require the calibrated ChArUco laser_plane.json to actually cover >= 1/3 of the detected
        // stripe AND agree with stereo within 45 mm so a stale opposite-side plane hitting a few
        // edge pixels can NEVER hijack a frame and cause green/cyan flickering.
        val minCalibPts = maxOf(8, rawCount / 3)
        val calibPlaneValid = if (res != null) {
            !stereoLaserDirect &&
                out.flag(FrameResult.H.PLANE_OK) &&
                planeCount >= minCalibPts &&
                res.planeDeltaMedianMm.isFinite() &&
                kotlin.math.abs(res.planeDeltaMedianMm) <= 45.0
        } else {
            usingCalibratedPlane &&
                !stereoLaserDirect &&
                out.flag(FrameResult.H.PLANE_OK) &&
                planeCount >= minCalibPts
        }
        val shouldInject = !calibPlaneValid
        usingCalibratedPlane = calibPlaneValid
        if (shouldInject) {
            val planeTri = if (activePlane != null) {
                autoLaserPlane.triangulateWidePixels(out.data, rawOffset, rawCount, wideCam)
            } else null
            if (planeTri != null && planeTri.size >= 12) {
                StereoLaserTriangulator.injectLaserCamIntoResult(out, planeTri, planeTri.size / 3)
            } else if (res != null && res.pointCount >= 4) {
                StereoLaserTriangulator.injectLaserCamIntoResult(out, res.pointsWideMm, res.pointCount)
            }
        }
    }

    /** Compacts `LASER_CAM` points in [out] to keep only `z in [minMm, maxMm]`. */
    private fun clipLaserCamByDepth(out: FrameResult, minMm: Float, maxMm: Float) {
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

    /** Compacts `LASER_CAM` points in [out] to keep only points inside the locked 3D target sphere. */
    private fun clipLaserCamByTarget3D(out: FrameResult, pose: RigidPose) {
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
        val kept = targetTracker.filterLaserPointsMm(out.data, camOff, camCount, pose, laserClipScratch)
        if (kept in 0 until camCount) {
            StereoLaserTriangulator.replaceLaserCamInResult(out, laserClipScratch, kept)
        }
    }

    /**
     * Pure 3D Scan Box AF: drives camera focus strictly to the 3D Scan Box center (metric VCM
     * diopters when available, plus 2D AF region) and ignores laser hits completely.
     */
    private fun updateBoxAf(upd: TargetTracker3D.FrameUpdate?) {
        if (upd == null) {
            smoothedBoxFocusD = Double.NaN
            lastBoxFocusDiopters = Float.NaN
            return
        }
        if (!upd.visible) return
        val boxD = upd.boxFocusDiopters
        val targetD = if (boxD.isFinite() && boxD > 0.2f) {
            val clamped = boxD.toDouble().coerceIn(0.25, maxFocusDiopters.toDouble().coerceIn(2.0, 14.0))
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
     * Pure Live Laser AF: measures depth strictly from the live laser points (cropped to the 3D
     * Scan Box when present) and drives camera focus smoothly onto the laser line itself.
     * When the laser is absent on a frame, focus holds steady (never jumping to box center or wall).
     */
    private fun updateLiveLaserAf(out: FrameResult) {
        var camOff = -1
        var camCount = 0
        out.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                camOff = offset
                camCount = count
            }
        }
        if (camOff < 0 || camCount < 4) return
        val slice = FloatArray(camCount * 3).also { System.arraycopy(out.data, camOff, it, 0, camCount * 3) }
        val laserD = StereoDepthEngine.focusDioptersFromLaserCamMm(slice, camCount)?.first ?: return
        if (!laserD.isFinite() || laserD <= 0.2f) return
        lastLaserFocusDiopters = laserD
        val d = laserD.toDouble().coerceIn(0.25, maxFocusDiopters.toDouble().coerceIn(2.0, 14.0))
        smoothedLiveLaserD = if (smoothedLiveLaserD.isFinite()) {
            smoothedLiveLaserD * 0.65 + d * 0.35
        } else d
        if (liveLaserAfEnabled) {
            liveLaserAfListener?.invoke(smoothedLiveLaserD.toFloat())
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
        val slice = if (camOff >= 0 && camCount > 0) {
            FloatArray(camCount * 3).also { System.arraycopy(out.data, camOff, it, 0, camCount * 3) }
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
        val sx = uwW.toDouble() / g.width
        val sy = uwH.toDouble() / g.height
        val fx = g.fx * sx * uwScale
        val fy = g.fy * sy * uwScale
        val cx = (g.cx + 0.5) * sx - 0.5
        val cy = (g.cy + 0.5) * sy - 0.5
        val t = rig.tUwFromWide
        val tx = t[3] * 1000.0; val ty = t[7] * 1000.0; val tz = t[11] * 1000.0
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
            val u = fx * (ux / uz) + cx
            val v = fy * (uy / uz) + cy
            if (u >= 0.0 && u < uwW && v >= 0.0 && v < uwH) {
                out[w++] = u.toFloat()
                out[w++] = v.toFloat()
            }
        }
        return if (w == out.size) out else out.copyOf(w)
    }

    private fun extractWorldLaserMeters(r: FrameResult, pose: RigidPose): FloatArray? {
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
        if (!f.isFile) return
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

    private fun refreshTagIntrinsics(w: Int, h: Int) {
        refreshArDist()
        if (calBaseK[0] > 0.0 && calBaseK[4] > 1.0 && calBaseK[5] > 1.0) {
            val sx = w.toDouble() / calBaseK[4]
            val sy = h.toDouble() / calBaseK[5]
            tagK[0] = calBaseK[0] * sx
            tagK[1] = calBaseK[1] * sy
            tagK[2] = (calBaseK[2] + 0.5) * sx - 0.5
            tagK[3] = (calBaseK[3] + 0.5) * sy - 0.5
        } else if (lastEngineK[0] > 0.0 && lastEngineKW > 0 && lastEngineKH > 0) {
            val sx = w.toDouble() / lastEngineKW
            val sy = h.toDouble() / lastEngineKH
            tagK[0] = lastEngineK[0] * sx
            tagK[1] = lastEngineK[1] * sy
            tagK[2] = (lastEngineK[2] + 0.5) * sx - 0.5
            tagK[3] = (lastEngineK[3] + 0.5) * sy - 0.5
        } else {
            tagK.fill(0.0)
        }
    }

    private fun updateArK(out: FrameResult, w: Int, h: Int) {
        if (!out.flag(FrameResult.H.K_OK)) return
        refreshArDist()
        arK[0] = out[FrameResult.H.FX].toDouble()
        arK[1] = out[FrameResult.H.FY].toDouble()
        arK[2] = out[FrameResult.H.CX].toDouble()
        arK[3] = out[FrameResult.H.CY].toDouble()
        arK[4] = w.toDouble()
        arK[5] = h.toDouble()
        for (i in 0 until 5) arK[6 + i] = arDist[i]
    }

    private fun updateAnchor(out: FrameResult, frameVioPose: DoubleArray?, w: Int, h: Int) {
        updateArK(out, w, h)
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
        handler.post {
            if (handle != 0L) NativeLib.nativeDestroy(handle)
            handle = 0L
        }
        thread.quitSafely()
    }

    private companion object {
        const val TAG = "EasyScanner"
        const val STEREO_PAIR_MAX_GAP_NS = 16_000_000L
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
internal object LaserRollingShutter {
    private const val MAX_OMEGA_RAD_S = 6.0
    private const val MAX_VEL_M_S = 2.5

    fun unskewLaserCamInPlace(
        r: FrameResult,
        skewSec: Double,
        omegaCam: DoubleArray,
        velCam: DoubleArray,
        frameHeight: Int,
    ): Int {
        if (frameHeight < 16 || !skewSec.isFinite() || skewSec < 0.0005 || skewSec > 0.040) return 0
        if (omegaCam.size < 3 || velCam.size < 3) return 0
        val wx = omegaCam[0]; val wy = omegaCam[1]; val wz = omegaCam[2]
        val vx = velCam[0]; val vy = velCam[1]; val vz = velCam[2]
        if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite() ||
            !vx.isFinite() || !vy.isFinite() || !vz.isFinite()
        ) return 0
        val wNorm = Math.sqrt(wx * wx + wy * wy + wz * wz)
        val vNorm = Math.sqrt(vx * vx + vy * vy + vz * vz)
        if (wNorm < 1e-4 && vNorm < 1e-4) return 0
        val wScale = if (wNorm > MAX_OMEGA_RAD_S) MAX_OMEGA_RAD_S / wNorm else 1.0
        val vScale = if (vNorm > MAX_VEL_M_S) MAX_VEL_M_S / vNorm else 1.0
        val omX = wx * wScale; val omY = wy * wScale; val omZ = wz * wScale
        val vlX = vx * vScale * 1000.0; val vlY = vy * vScale * 1000.0; val vlZ = vz * vScale * 1000.0

        val fy = r[FrameResult.H.FY].toDouble()
        val cy = r[FrameResult.H.CY].toDouble()
        if (!fy.isFinite() || fy <= 10.0 || !cy.isFinite()) return 0
        val invHm1 = 1.0 / (frameHeight - 1).toDouble()
        val data = r.data
        var adjusted = 0

        r.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                for (i in 0 until count) {
                    val idx = offset + i * 3
                    val px = data[idx].toDouble()
                    val py = data[idx + 1].toDouble()
                    val pz = data[idx + 2].toDouble()
                    if (!px.isFinite() || !py.isFinite() || !pz.isFinite() || pz <= 10.0) continue
                    val vRow = (fy * (py / pz) + cy).coerceIn(0.0, (frameHeight - 1).toDouble())
                    val dt = skewSec * (vRow * invHm1 - 0.5)
                    val rx = omX * dt; val ry = omY * dt; val rz = omZ * dt
                    val theta = Math.sqrt(rx * rx + ry * ry + rz * rz)
                    val qx: Double; val qy: Double; val qz: Double
                    if (theta > 1e-9) {
                        val kx = rx / theta; val ky = ry / theta; val kz = rz / theta
                        val s = Math.sin(theta)
                        val c = Math.cos(theta)
                        val c1 = 1.0 - c
                        val kdp = kx * px + ky * py + kz * pz
                        val cxp = ky * pz - kz * py
                        val cyp = kz * px - kx * pz
                        val czp = kx * py - ky * px
                        qx = px * c + cxp * s + kx * kdp * c1
                        qy = py * c + cyp * s + ky * kdp * c1
                        qz = pz * c + czp * s + kz * kdp * c1
                    } else {
                        qx = px + (ry * pz - rz * py)
                        qy = py + (rz * px - rx * pz)
                        qz = pz + (rx * py - ry * px)
                    }
                    data[idx] = (qx + vlX * dt).toFloat()
                    data[idx + 1] = (qy + vlY * dt).toFloat()
                    data[idx + 2] = (qz + vlZ * dt).toFloat()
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
