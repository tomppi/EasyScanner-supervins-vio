package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CaptureFailure
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.MeteringRectangle
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs

/** Factory intrinsics estimate, at the active-array resolution. */
data class IntrinsicsGuess(
    val fx: Double, val fy: Double, val cx: Double, val cy: Double,
    val dist: DoubleArray, val width: Double, val height: Double,
)

/** What the app needs to know about one back camera. */
data class CameraInfo(
    val id: String,
    val label: String,
    val sensorOrientation: Int,
    /** YUV sizes with the sensor's aspect that reach the target fps, largest first. */
    val analysisSizes: List<Size>,
    /** JPEG sizes with exactly the analysis stream's aspect, largest first: photo keyframes. */
    val stillSizes: List<Size>,
    /** Largest preview with the sensor's aspect: the viewfinder's shape. */
    val previewSize: Size,
    /** SurfaceTexture sizes the camera can stream. */
    val textureSizes: List<Size>,
    val guess: IntrinsicsGuess?,
    val manualFocus: Boolean,
    /** Closest focus, diopters. */
    val maxDiopters: Float,
    val manualSensor: Boolean,
    val exposureRangeNs: Range<Long>?,
    val isoRange: Range<Int>?,
    val aeCompRange: Range<Int>,
    val fpsRanges: Array<Range<Int>>,
    val hasOisOff: Boolean,
    val hasDistortionOff: Boolean,
    val hasStabilizationOff: Boolean,
    val activeArray: Rect? = null,
    val maxAfRegions: Int = 0,
    /** Physical lens focal length in mm (for thin-lens focus-breathing compensation & optical DOF). */
    val focalLengthMm: Float = 5.4f,
    /** Physical lens aperture f-number (e.g. 1.8 for f/1.8) for dynamic optical DOF calculation. */
    val apertureFNumber: Float = 1.8f,
    /** Physical sensor width in mm (for analysis pixel pitch & circle-of-confusion DOF calculation). */
    val sensorWidthMm: Float = 7.5f,
) {
    /**
     * The preview stream next to an [analysis] stream: the same size when the
     * camera can stream it. Some HALs scale only to the largest stream and cut
     * the smaller ones from its top-left corner (Galaxy A23: a 640x480 YUV next
     * to a 1440x1080 preview held 640x480 pixels of the preview), so a larger
     * preview would leave the analysis with a corner of the view.
     */
    fun previewFor(analysis: Size): Size = if (analysis in textureSizes) analysis else previewSize

    companion object {
        fun lensRoleLabel(focalMm: Float?, sensorWidthMm: Float?): String {
            if (focalMm == null || sensorWidthMm == null || sensorWidthMm <= 0.1f) return "Back"
            val fNorm = focalMm / sensorWidthMm
            return when {
                fNorm < 0.50f -> "Ultrawide"
                fNorm <= 1.05f -> "Wide"
                fNorm <= 1.85f -> "Tele"
                else -> "Super-Tele"
            }
        }

        fun backCameraIds(mgr: CameraManager): List<String> = mgr.cameraIdList.filter {
            mgr.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
        }

        fun query(mgr: CameraManager, id: String, targetFps: Int, maxLongSide: Int,
              preferHighestResolution: Boolean = false): CameraInfo {
            val c = mgr.getCameraCharacteristics(id)
            val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)!!
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)!!
            val aspect = active.width().toDouble() / active.height()
            val frameNs = 1e9 / targetFps
            // same tolerance as Intrinsics::for_frame, which scales K exactly within it
            fun sameAspect(s: Size) = abs(s.width.toDouble() / s.height - aspect) < 0.005 * aspect

            val yuv = map.getOutputSizes(ImageFormat.YUV_420_888).toList()
            // a target fps no size can reach leaves every size in play (the HUD shows the real fps)
            val reachable = yuv.filter {
                it.width * it.height >= 320 * 240 &&
                    map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, it) <= frameNs * 1.02
            }.ifEmpty { yuv }
            val capped = reachable.filter { maxLongSide <= 0 || maxOf(it.width, it.height) <= maxLongSide }
                .ifEmpty { reachable.sortedBy { it.width * it.height }.take(1) }
            // same aspect as the sensor → every stream is the same crop and K scales exactly
            val analysis = if (preferHighestResolution) {
                // Calibration wants the most pixels the camera can actually stream, even
                // if that means a lower frame rate than the scanner's target.
                yuv.filter { it.width * it.height >= 320 * 240 && sameAspect(it) }
                    .ifEmpty { yuv }
                    .sortedByDescending { it.width * it.height }
            } else {
                capped.filter(::sameAspect).ifEmpty { capped }
                    .sortedByDescending { it.width * it.height }
            }

            // exactly the analysis aspect: Camera2 crops every stream to its own
            // aspect, so only an equal one is the same crop and K scales exactly
            val ref = analysis.first()
            // Calibration wants sensor-resolution stills: the JPEG sizes that match the
            // sensor's own aspect, independent of whatever analysis stream is chosen.
            val stills = map.getOutputSizes(ImageFormat.JPEG)
                .filter { it.width * it.height >= 320 * 240 && sameAspect(it) }
                .sortedByDescending { it.width * it.height }

            val texture = map.getOutputSizes(SurfaceTexture::class.java).toList()
            val preview = texture.filter { sameAspect(it) && maxOf(it.width, it.height) <= 1920 }
                .maxByOrNull { it.width * it.height }
                ?: analysis.first()

            val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
            val minFocus = c.get(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            val focal = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
            val aperture = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)?.firstOrNull()
            val physSize = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
            val role = lensRoleLabel(focal, physSize?.width)
            val isMulti = Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
                CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps
            val label = buildString {
                append("Camera ").append(id).append(" · ").append(role)
                if (isMulti) append(" (multi)")
                focal?.let { append(" · %.2f mm".format(java.util.Locale.US, it)) }
                append(" · ").append(active.width()).append('×').append(active.height())
            }
            return CameraInfo(
                id = id,
                label = label,
                sensorOrientation = c.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90,
                analysisSizes = analysis,
                stillSizes = stills,
                previewSize = preview,
                textureSizes = texture,
                guess = guess(c),
                manualFocus = minFocus > 0f,
                maxDiopters = minFocus,
                manualSensor = CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in caps,
                exposureRangeNs = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE),
                isoRange = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE),
                aeCompRange = c.get(CameraCharacteristics.CONTROL_AE_COMPENSATION_RANGE) ?: Range(0, 0),
                fpsRanges = c.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES) ?: emptyArray(),
                hasOisOff = CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF in
                    (c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION) ?: IntArray(0)),
                hasDistortionOff = CameraMetadata.DISTORTION_CORRECTION_MODE_OFF in
                    (c.get(CameraCharacteristics.DISTORTION_CORRECTION_AVAILABLE_MODES) ?: IntArray(0)),
                hasStabilizationOff = CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF in
                    (c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES) ?: IntArray(0)),
                activeArray = active,
                maxAfRegions = c.get(CameraCharacteristics.CONTROL_MAX_REGIONS_AF) ?: 0,
                focalLengthMm = focal ?: 5.4f,
                apertureFNumber = aperture?.takeIf { it.isFinite() && it in 0.7f..16f } ?: 1.8f,
                sensorWidthMm = physSize?.width?.takeIf { it.isFinite() && it in 1.5f..40f } ?: 7.5f,
            )
        }

        /**
         * The lens calibration the vendor ships, when there is one; otherwise
         * the focal length over the sensor's physical width. Expressed at the
         * active-array resolution (the streams are scaled from it).
         */
        private fun guess(c: CameraCharacteristics): IntrinsicsGuess? {
            val active = c.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE) ?: return null
            val w = active.width().toDouble()
            val h = active.height().toDouble()
            val k = c.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
            if (k != null && k[0] > 0f && k[1] > 0f) {
                val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: active
                val d = c.get(CameraCharacteristics.LENS_DISTORTION)
                // Android orders (k1, k2, k3, p1, p2); keep the radial terms only
                val dist = if (d != null && d.size >= 3) doubleArrayOf(d[0].toDouble(), d[1].toDouble(), 0.0, 0.0, d[2].toDouble())
                else DoubleArray(5)
                val cx = k[2].toDouble() - (active.left - pre.left)
                val cy = k[3].toDouble() - (active.top - pre.top)
                // some HALs fill only the focal length and leave the principal point
                // at 0, 0 (Samsung Galaxy A23): far off-centre means unset, take the centre
                val centred = abs(cx - w / 2) <= 0.08 * w && abs(cy - h / 2) <= 0.08 * h
                return IntrinsicsGuess(
                    k[0].toDouble(), k[1].toDouble(),
                    if (centred) cx else w / 2, if (centred) cy else h / 2,
                    dist, w, h,
                )
            }
            val f = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return null
            val phys = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE) ?: return null
            val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE) ?: return null
            val fpx = f / phys.width * pixels.width
            return IntrinsicsGuess(fpx.toDouble(), fpx.toDouble(), w / 2, h / 2, DoubleArray(5), w, h)
        }
    }
}

/** A JPEG still, the sensor timestamp of its exposure, hardware rolling-shutter skew, and optional stereo rig metadata. */
class Still(
    val jpeg: ByteArray,
    val timestampNs: Long,
    val width: Int,
    val height: Int,
    val rollingShutterSkewNs: Long = 0L,
    /** Camera index inside a multi-camera rig (0 = Wide primary, 1 = Ultrawide secondary). */
    val cameraIndex: Int = 0,
    /** Physical Camera2 ID that captured this still, when known. */
    val physicalId: String? = null,
    /** Shared rig-pair index (>= 0) linking simultaneous multi-camera stills; -1 when single-camera. */
    val rigGroup: Int = -1,
)

/**
 * Camera2 pipeline: a hardware-composited preview plus a YUV ImageReader at
 * the analysis size, both in one session, and, while photo keyframes are on,
 * a JPEG reader for stills. Runs on its own thread; the reader's frames are
 * delivered on the processor's thread. Changing the analysis size or turning
 * stills on/off rebuilds the session, nothing else.
 *
 * When opened with a [StereoCameraRig], opens the logical multi-camera and
 * attaches physical Wide + Ultrawide `OutputConfiguration`s with automatic
 * graceful fallback to single-camera mode if the HAL refuses the combination.
 *
 * A still is captured in one request together with the preview and the
 * analysis stream, so the analysis frame of the same exposure (same sensor
 * timestamp) carries its board pose.
 */
class CameraController(
    private val mgr: CameraManager,
    private val imageHandler: Handler,
    private val imageListener: ImageReader.OnImageAvailableListener,
    private val onError: (String) -> Unit,
    /** The camera could not stream this analysis size (called on the camera thread). */
    private val onSizeFailed: (Size) -> Unit,
    /** A still arrived (called on the still thread). */
    private val onStill: (Still) -> Unit,
    /**
     * A still could not be taken (camera thread); `fatal` = no still stream
     * can be had at all, so asking again is pointless.
     */
    private val onStillFailed: (msg: String, fatal: Boolean) -> Unit,
    /** Optional secondary Ultrawide YUV listener (delivered on [imageHandler]). */
    private val uwImageListener: ImageReader.OnImageAvailableListener? = null,
    /** Optional callback reporting live stereo rig activation or fallback (camera thread). */
    private val onStereoStatus: ((active: Boolean, detail: String) -> Unit)? = null,
    /** Optional callback when physical Wide/Ultrawide Camera2 crop regions or zoom change. */
    private val onStreamCropsChanged: ((wideCrop: CreStereoRunner.StreamCrop?, uwCrop: CreStereoRunner.StreamCrop?) -> Unit)? = null,
) {
    private val thread = HandlerThread("es-camera").apply { start() }
    private val handler = Handler(thread.looper)
    private val stillThread = HandlerThread("es-still").apply { start() }
    private val stillHandler = Handler(stillThread.looper)
    // after quit() the looper is gone; run late callbacks inline so a device
    // that opens after close still gets closed
    private val executor = Executor { if (!handler.post(it)) it.run() }

    /** Bumped by every open/close; callbacks of an older open are stale. */
    @Volatile private var generation = 0

    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var uwDevice: CameraDevice? = null
    private var uwSession: CameraCaptureSession? = null
    private var reader: ImageReader? = null
    private var uwReader: ImageReader? = null
    private var stillReader: ImageReader? = null
    private var uwStillReader: ImageReader? = null
    /** Still sizes to try, largest first; empty = no stills. */
    private var stillSizes: List<Size> = emptyList()
    /** Ultrawide still sizes to try alongside [stillSizes] when dual HD stereo stills are enabled. */
    private var uwStillSizes: List<Size> = emptyList()
    /** A still was asked for while the session was being rebuilt: take it once configured. */
    private var stillWanted = false
    private var texture: SurfaceTexture? = null
    private var preview: Surface? = null
    private var info: CameraInfo? = null
    private var settings: AppSettings? = null
    private var analysisSize: Size? = null

    /** Active Wide + Ultrawide logical multi-camera rig (null in standard single-camera mode). */
    @Volatile var activeStereoRig: StereoCameraRig? = null
        private set
    private var stereoDualStillsWanted = false
    private var stereoUwYuvWanted = false
    private var stereoDualJpegActive = false
    private var previewPhysicalRefused = false
    private var highFpsRefused = false
    private var concurrentStereoActive = false
    private var concurrentStereoRefused = false
    @Volatile private var loggedPhysicalStreams = false
    private val rigCounter = AtomicInteger(0)
    @Volatile private var pendingWideRigGroup = -1
    @Volatile private var pendingUwRigGroup = -1

    /** When true (Splat-only mode), temporarily uses continuous autofocus without changing saved laser focus. */
    @Volatile var forceAutofocus: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            handler.post { session?.let { repeat(it) } }
        }

    // --- 3D Target Tracking AF (hardware CONTROL_AF_REGIONS in AF + smooth metric follow-focus in MF) ---
    @Volatile private var trackingAfActive: Boolean = false
    @Volatile private var trackingNormCx: Float = 0.5f
    @Volatile private var trackingNormCy: Float = 0.5f
    @Volatile private var trackingNormHalfW: Float = 0.12f
    @Volatile private var trackingNormHalfH: Float = 0.12f
    @Volatile private var trackingFocusDiopters: Float = Float.NaN
    private var lastTrackingPushMs: Long = 0L
    private var lastPushedCx: Float = Float.NaN
    private var lastPushedCy: Float = Float.NaN
    private var lastPushedDiopters: Float = Float.NaN

    /**
     * Smoothly updates the live Camera2 focus target (throttled to ~8 Hz with deadband so FPS is unaffected):
     * - In Autofocus mode: sets hardware `CONTROL_AF_REGIONS` strictly to the tracked target box.
     * - In Manual Focus mode: drives `LENS_FOCUS_DISTANCE` smoothly to [targetDiopters].
     */
    fun updateTrackingFocus(
        normCx: Float,
        normCy: Float,
        normHalfW: Float,
        normHalfH: Float,
        targetDiopters: Float,
    ) {
        val now = android.os.SystemClock.elapsedRealtime()
        val movedBox = !lastPushedCx.isFinite() ||
            abs(normCx - lastPushedCx) >= 0.035f ||
            abs(normCy - lastPushedCy) >= 0.035f
        val movedFocus = targetDiopters.isFinite() &&
            (!lastPushedDiopters.isFinite() || abs(targetDiopters - lastPushedDiopters) >= 0.04f)
        if (trackingAfActive && (now - lastTrackingPushMs < 14L || (!movedBox && !movedFocus))) return
        lastTrackingPushMs = now
        lastPushedCx = normCx
        lastPushedCy = normCy
        if (targetDiopters.isFinite()) lastPushedDiopters = targetDiopters
        trackingAfActive = true
        trackingNormCx = normCx.coerceIn(0.05f, 0.95f)
        trackingNormCy = normCy.coerceIn(0.05f, 0.95f)
        trackingNormHalfW = normHalfW.coerceIn(0.04f, 0.30f)
        trackingNormHalfH = normHalfH.coerceIn(0.04f, 0.30f)
        trackingFocusDiopters = targetDiopters
        handler.post { session?.let { repeat(it) } }
    }

    // --- Multi-depth VCM Focus Sweep (smooth raster oscillation across near..far depths) ---
    @Volatile private var sweepFocusActive: Boolean = false
    @Volatile private var sweepFocusDiopters: Float = Float.NaN
    private var lastSweepPushMs: Long = 0L
    private var lastSweepPushedD: Float = Float.NaN

    /** Drives `LENS_FOCUS_DISTANCE` at full 30 Hz camera frame rate during Focus Sweep. */
    fun updateSweepFocus(targetDiopters: Float) {
        if (!targetDiopters.isFinite()) return
        val now = android.os.SystemClock.elapsedRealtime()
        val delta = if (lastSweepPushedD.isFinite()) abs(targetDiopters - lastSweepPushedD) else 10f
        if (sweepFocusActive && (now - lastSweepPushMs < 12L || delta < 0.02f)) return
        lastSweepPushMs = now
        lastSweepPushedD = targetDiopters
        sweepFocusActive = true
        sweepFocusDiopters = targetDiopters
        handler.post { session?.let { repeat(it) } }
    }

    /** Stops Focus Sweep override and restores live Laser AF / normal focus. */
    fun clearSweepFocus() {
        if (!sweepFocusActive && !sweepFocusDiopters.isFinite()) return
        sweepFocusActive = false
        sweepFocusDiopters = Float.NaN
        lastSweepPushedD = Float.NaN
        handler.post { session?.let { repeat(it) } }
    }

    // --- Pure Live Laser AF (metric focus driven strictly by live laser points, never the 3D box) ---
    @Volatile private var liveLaserAfActive: Boolean = false
    @Volatile private var liveLaserAfDiopters: Float = Float.NaN
    private var lastLaserAfPushMs: Long = 0L
    private var lastLaserAfPushedD: Float = Float.NaN

    /** Smoothly drives Wide VCM focus directly to the live laser's measured metric depth at full 30 Hz. */
    fun updateLiveLaserFocus(targetDiopters: Float) {
        if (!targetDiopters.isFinite() || targetDiopters <= 0.15f) return
        val now = android.os.SystemClock.elapsedRealtime()
        val delta = if (lastLaserAfPushedD.isFinite()) abs(targetDiopters - lastLaserAfPushedD) else 10f
        if (liveLaserAfActive && (now - lastLaserAfPushMs < 14L || delta < 0.04f)) return
        lastLaserAfPushMs = now
        lastLaserAfPushedD = targetDiopters
        liveLaserAfActive = true
        liveLaserAfDiopters = targetDiopters
        handler.post { session?.let { repeat(it) } }
    }

    /** Clears Live Laser AF override and restores normal AF / locked manual focus. */
    fun clearLiveLaserFocus() {
        if (!liveLaserAfActive && !liveLaserAfDiopters.isFinite()) return
        liveLaserAfActive = false
        liveLaserAfDiopters = Float.NaN
        lastLaserAfPushedD = Float.NaN
        handler.post { session?.let { repeat(it) } }
    }

    /** Clears active 3D target tracking focus and restores normal AF / locked manual focus. */
    fun clearTrackingFocus() {
        if (!trackingAfActive && !trackingFocusDiopters.isFinite()) return
        trackingAfActive = false
        trackingFocusDiopters = Float.NaN
        lastPushedCx = Float.NaN
        lastPushedCy = Float.NaN
        lastPushedDiopters = Float.NaN
        handler.post { session?.let { repeat(it) } }
    }

    /** Lens focus of the last frame (diopters), for locking it where autofocus settled. */
    @Volatile var focusDiopters: Float? = null
        private set
    /** Timestamp-indexed ring buffer of `(SENSOR_TIMESTAMP_NS -> LENS_FOCUS_DISTANCE)` for zero-lag focus lookup. */
    private val focusHistory = FocusHistory()

    /**
     * Returns the exact physical `LENS_FOCUS_DISTANCE` (diopters) captured at [timestampNs]
     * (matching Camera2 `SENSOR_TIMESTAMP`, with linear interpolation/bounded extrapolation if
     * `ImageReader` delivers a frame slightly before `onCaptureCompleted`).
     */
    fun focusDioptersAt(timestampNs: Long): Float {
        val exact = focusHistory.lookup(timestampNs, maxDiopters = info?.maxDiopters ?: 14f)
        if (exact.isFinite()) return exact
        return focusDiopters ?: Float.NaN
    }
    /** Autofocus had settled (or the focus is manual) at [focusDiopters]. */
    @Volatile var focusSettled = false
        private set
    /** Measured hardware rolling-shutter readout duration from row 0 to row H-1 (ns), 0 if unavailable. */
    @Volatile var rollingShutterSkewNs: Long = 0L
        private set
    /** Measured hardware rolling-shutter readout duration for Ultrawide physical sensor (ns). */
    @Volatile var uwRollingShutterSkewNs: Long = 0L
        private set
    /** Active physical SCALER_CROP_REGION / CONTROL_ZOOM_RATIO reported by Camera2 HAL. */
    @Volatile var wideStreamCrop: CreStereoRunner.StreamCrop? = null
        private set
    @Volatile var uwStreamCrop: CreStereoRunner.StreamCrop? = null
        private set
    @Volatile private var stillRollingShutterSkewNs: Long = 0L
    @Volatile private var uwStillRollingShutterSkewNs: Long = 0L

    private fun extractStreamCrop(res: CaptureResult?): CreStereoRunner.StreamCrop? {
        if (res == null) return null
        val crop = res.get(CaptureResult.SCALER_CROP_REGION) ?: return null
        val zoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            runCatching { res.get(CaptureResult.CONTROL_ZOOM_RATIO) }.getOrNull() ?: 1.0f
        } else 1.0f
        return CreStereoRunner.StreamCrop(crop.left, crop.top, crop.width(), crop.height(), zoom)
    }

    private val frameCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            val af = result.get(CaptureResult.CONTROL_AF_STATE)
            var frameTsNs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
            var frameFocusD = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
            focusDiopters = frameFocusD
            focusSettled = request.get(CaptureRequest.CONTROL_AF_MODE) == CameraMetadata.CONTROL_AF_MODE_OFF ||
                af == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || af == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                if (skew in 1_000_000L..40_000_000L) rollingShutterSkewNs = skew
            }
            val rig = activeStereoRig
            if (rig != null) {
                var newWideCrop: CreStereoRunner.StreamCrop? = null
                var newUwCrop: CreStereoRunner.StreamCrop? = null
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val phys = result.physicalCameraTotalResults
                    val pw = phys[rig.widePhysicalId]
                    val pu = phys[rig.uwPhysicalId]
                    pw?.get(CaptureResult.SENSOR_TIMESTAMP)?.let { pts ->
                        if (pts > 0L) frameTsNs = pts
                    }
                    pw?.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { fd ->
                        if (fd.isFinite() && fd > 0f) {
                            focusDiopters = fd
                            frameFocusD = fd
                        }
                    }
                    pw?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                        if (skew in 1_000_000L..40_000_000L) rollingShutterSkewNs = skew
                    }
                    pu?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                        if (skew in 1_000_000L..40_000_000L) uwRollingShutterSkewNs = skew
                    }
                    if (!loggedPhysicalStreams) {
                        loggedPhysicalStreams = true
                        val activePhys = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                        val pwFocal = pw?.get(CaptureResult.LENS_FOCAL_LENGTH)
                        val puFocal = pu?.get(CaptureResult.LENS_FOCAL_LENGTH)
                        Log.i(
                            TAG,
                            "Stereo physical results: keys=${phys.keys} active=$activePhys " +
                                "primary(${rig.widePhysicalId}) f=$pwFocal mm, secondary(${rig.uwPhysicalId}) f=$puFocal mm",
                        )
                    }
                    newWideCrop = extractStreamCrop(pw)
                    newUwCrop = extractStreamCrop(pu)
                }
                if (newWideCrop == null) newWideCrop = extractStreamCrop(result)
                if (newWideCrop != wideStreamCrop || newUwCrop != uwStreamCrop) {
                    wideStreamCrop = newWideCrop
                    uwStreamCrop = newUwCrop
                    onStreamCropsChanged?.invoke(newWideCrop, newUwCrop)
                }
            }
            val fd = frameFocusD
            if (frameTsNs > 0L && fd != null && fd.isFinite() && fd >= 0f) {
                focusHistory.record(frameTsNs, fd)
            }
        }
    }

    @SuppressLint("MissingPermission") // the activity checks CAMERA before opening
    fun open(
        info: CameraInfo,
        texture: SurfaceTexture,
        analysis: Size,
        settings: AppSettings,
        stereoRig: StereoCameraRig? = null,
        stereoDualStills: Boolean = false,
        stereoUwYuv: Boolean = false,
    ): Unit {
        handler.post {
        closeNow()
        val gen = generation
        this.info = info
        this.settings = settings
        this.analysisSize = analysis
        this.texture = texture
        this.activeStereoRig = stereoRig
        this.stereoDualStillsWanted = stereoRig != null && stereoDualStills
        this.stereoUwYuvWanted = stereoRig != null && stereoUwYuv
        this.stereoDualJpegActive = false
        this.previewPhysicalRefused = false
        this.highFpsRefused = false
        this.concurrentStereoActive = false
        this.loggedPhysicalStreams = false
        this.rigCounter.set(0)
        preview = Surface(texture)

        // When 60 Hz stereo is requested on a device that advertises concurrent back cameras,
        // open Wide (60 Hz) + UW (30 Hz) as two independent CameraDevices to bypass logical MCX 30 Hz caps.
        if (stereoRig != null && stereoUwYuvWanted && settings.targetFps > 30 &&
            !concurrentStereoRefused && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
        ) {
            val concurrentSets = runCatching { mgr.concurrentCameraIds }.getOrDefault(emptySet())
            if (concurrentSets.isNotEmpty()) {
                val idList = runCatching { mgr.cameraIdList.toList() }.getOrDefault(emptyList())
                val standaloneWideId = idList.firstOrNull { cid ->
                    if (cid == stereoRig.uwPhysicalId) return@firstOrNull false
                    runCatching {
                        val ch = mgr.getCameraCharacteristics(cid)
                        if (ch.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) return@runCatching false
                        val caps = ch.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
                        if (CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA in caps) return@runCatching false
                        val f = ch.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull() ?: return@runCatching false
                        abs(f - stereoRig.wideInfo.focalLengthMm) < 0.25f
                    }.getOrDefault(false)
                }
                val wideOpenId = stereoRig.widePhysicalId.takeIf { it in idList } ?: standaloneWideId ?: stereoRig.logicalCameraId
                val uwOpenId = stereoRig.uwPhysicalId.takeIf { it in idList }
                val supportedPair = uwOpenId != null && uwOpenId != wideOpenId &&
                    concurrentSets.any { wideOpenId in it && uwOpenId in it }
                if (supportedPair) {
                    Log.i(TAG, "Opening advertised concurrent 60Hz pair ($wideOpenId + $uwOpenId)")
                    openConcurrentStereo(gen, info, texture, analysis, settings, stereoRig, stereoDualStills, stereoUwYuv, wideOpenId, uwOpenId!!)
                    return@post
                }
            }
        }

        val openCameraId = stereoRig?.logicalCameraId ?: info.id
        if (stereoRig != null) {
            Log.i(TAG, "Opening logical multi-camera $openCameraId for ${stereoRig.summary} " +
                "(uwYuv=$stereoUwYuvWanted dualStills=$stereoDualStillsWanted)")
        }
        try {
            mgr.openCamera(openCameraId, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (gen != generation) {
                        d.close() // closed (or reopened) while this open was pending
                        return
                    }
                    device = d
                    startSession()
                }

                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    if (device === d) device = null
                }

                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    if (device === d) device = null
                    // Do not blame the stereo rig for OS camera-policy errors (e.g. screen locked / privacy).
                    if (activeStereoRig != null && error != ERROR_CAMERA_DISABLED) {
                        Log.w(TAG, "Logical multi-camera $openCameraId open error $error — falling back to Wide ${info.id}")
                        activeStereoRig = null
                        stereoDualStillsWanted = false
                        stereoUwYuvWanted = false
                        onStereoStatus?.invoke(false, "Multi-camera open error $error — Wide only")
                        val tex = this@CameraController.texture
                        val sz = this@CameraController.analysisSize
                        val st = this@CameraController.settings
                        if (tex != null && sz != null && st != null) {
                            open(info, tex, sz, st, stereoRig = null)
                            return
                        }
                    }
                    onError("camera error $error")
                }
            })
        } catch (e: Exception) {
            onError("cannot open camera: ${e.message}")
        }
        }
    }

    @SuppressLint("MissingPermission")
    private fun openConcurrentStereo(
        gen: Int,
        info: CameraInfo,
        texture: SurfaceTexture,
        analysis: Size,
        settings: AppSettings,
        stereoRig: StereoCameraRig,
        stereoDualStills: Boolean,
        stereoUwYuv: Boolean,
        wideOpenId: String,
        uwOpenId: String,
    ) {
        concurrentStereoActive = true
        fun fallback(reason: String) {
            if (gen != generation) return
            Log.w(TAG, "Concurrent dual-device ($wideOpenId + $uwOpenId) refused: $reason — falling back to Logical ${stereoRig.logicalCameraId}")
            concurrentStereoRefused = true
            concurrentStereoActive = false
            open(info, texture, analysis, settings, stereoRig, stereoDualStills, stereoUwYuv)
        }
        try {
            mgr.openCamera(wideOpenId, executor, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    if (gen != generation) { d.close(); return }
                    device = d
                    Log.i(TAG, "Concurrent Wide device $wideOpenId opened; now opening UW device $uwOpenId")
                    try {
                        mgr.openCamera(uwOpenId, executor, object : CameraDevice.StateCallback() {
                            override fun onOpened(ud: CameraDevice) {
                                if (gen != generation) { ud.close(); return }
                                uwDevice = ud
                                Log.i(TAG, "Concurrent UW device $uwOpenId opened! Starting independent Wide(60Hz) + UW(30Hz) sessions")
                                startSession()
                                startUwConcurrentSession()
                            }
                            override fun onDisconnected(ud: CameraDevice) {
                                ud.close()
                                if (uwDevice === ud) uwDevice = null
                                fallback("UW $uwOpenId disconnected")
                            }
                            override fun onError(ud: CameraDevice, error: Int) {
                                ud.close()
                                if (uwDevice === ud) uwDevice = null
                                fallback("UW $uwOpenId onError=$error")
                            }
                        })
                    } catch (e: Exception) {
                        fallback("UW $uwOpenId exception=${e.javaClass.simpleName}: ${e.message}")
                    }
                }
                override fun onDisconnected(d: CameraDevice) {
                    d.close()
                    if (device === d) device = null
                    fallback("Wide $wideOpenId disconnected")
                }
                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    if (device === d) device = null
                    fallback("Wide $wideOpenId onError=$error")
                }
            })
        } catch (e: Exception) {
            fallback("Wide $wideOpenId exception=${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun startUwConcurrentSession() {
        val ud = uwDevice ?: return
        val rig = activeStereoRig ?: return
        val uwr = uwReader ?: return
        uwSession?.close()
        uwSession = null
        val cfg = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            listOf(OutputConfiguration(uwr.surface)),
            executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (uwDevice !== ud || uwReader !== uwr) { s.close(); return }
                    uwSession = s
                    try {
                        val b = ud.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
                        b.addTarget(uwr.surface)
                        b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
                        pickFpsRange(rig.uwInfo.fpsRanges, 30)?.let {
                            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it)
                        }
                        if (rig.uwInfo.hasStabilizationOff) {
                            b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
                        }
                        if (rig.uwInfo.hasOisOff) {
                            b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
                        }
                        if (rig.uwInfo.hasDistortionOff) {
                            b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
                        }
                        s.setRepeatingRequest(b.build(), null, handler)
                        Log.i(TAG, "Concurrent UW session configured & streaming: ${rig.uwAnalysisSize.width}x${rig.uwAnalysisSize.height} @ 30fps")
                    } catch (e: Exception) {
                        Log.w(TAG, "Concurrent UW repeating request failed", e)
                    }
                }
                override fun onConfigureFailed(s: CameraCaptureSession) {
                    Log.w(TAG, "Concurrent UW session configure failed — falling back to Logical ${rig.logicalCameraId}")
                    concurrentStereoRefused = true
                    concurrentStereoActive = false
                    val tex = texture; val sz = analysisSize; val st = settings; val inf = info
                    if (tex != null && sz != null && st != null && inf != null) {
                        open(inf, tex, sz, st, rig, stereoDualStillsWanted, stereoUwYuvWanted)
                    }
                }
            },
        )
        try {
            ud.createCaptureSession(cfg)
        } catch (e: Exception) {
            Log.w(TAG, "Concurrent UW createCaptureSession failed: ${e.message}")
        }
    }

    /** Switch the analysis stream to [size] (rebuilds the session). */
    fun setAnalysisSize(size: Size) = handler.post {
        if (size == analysisSize) return@post
        analysisSize = size
        startSession()
    }

    /**
     * Stream stills at the first of [sizes] the camera accepts next to the
     * analysis stream (largest first), or none for an empty list. Rebuilds
     * the session. When [uwSizes] is non-empty and a [StereoCameraRig] is active,
     * attaches a second physical JPEG reader on the Ultrawide sensor so each
     * [captureStill] captures a synchronized Wide + Ultrawide stereo pair.
     */
    fun setStills(sizes: List<Size>, uwSizes: List<Size> = emptyList()) = handler.post {
        val effectiveUw = if (activeStereoRig != null && stereoDualStillsWanted && sizes.isNotEmpty()) {
            uwSizes.ifEmpty { activeStereoRig?.uwStillSizes.orEmpty() }
        } else {
            emptyList()
        }
        if (sizes == stillSizes && effectiveUw == uwStillSizes) return@post
        stillSizes = sizes
        uwStillSizes = effectiveUw
        stillWanted = false
        startSession()
    }

    /** Take one still (or a synchronized Wide + Ultrawide stereo pair) with the current focus and exposure. */
    fun captureStill() = handler.post { takeStill() }

    private fun takeStill() {
        if (stillSizes.isEmpty()) {
            onStillFailed("no still stream", false)
            return
        }
        val s = session
        val sr = stillReader
        if (s == null || sr == null) {
            stillWanted = true // the session is being (re)built with the still stream
            return
        }
        try {
            val b = request(CameraDevice.TEMPLATE_STILL_CAPTURE)
            if (b == null) {
                onStillFailed("camera not ready", false)
                return
            }
            val uwSr = uwStillReader
            val rig = activeStereoRig
            val rg = if (rig != null && uwSr != null) rigCounter.getAndIncrement() else -1
            pendingWideRigGroup = rg
            pendingUwRigGroup = rg
            b.addTarget(sr.surface)
            if (uwSr != null) b.addTarget(uwSr.surface)
            // raw sensor orientation: the intrinsics are in it
            b.set(CaptureRequest.JPEG_ORIENTATION, 0)
            b.set(CaptureRequest.JPEG_QUALITY, 95.toByte())
            if (uwSr == null) {
                SamsungCameraVendor.applyTargetSize(b, stillSizes.firstOrNull())
            }
            s.capture(b.build(), object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                        if (skew in 1_000_000L..60_000_000L) stillRollingShutterSkewNs = skew
                    }
                    if (rig != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        val phys = result.physicalCameraTotalResults
                        phys[rig.widePhysicalId]?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                            if (skew in 1_000_000L..60_000_000L) stillRollingShutterSkewNs = skew
                        }
                        phys[rig.uwPhysicalId]?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                            if (skew in 1_000_000L..60_000_000L) uwStillRollingShutterSkewNs = skew
                        }
                    }
                }
                override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                    onStillFailed("still capture failed (reason ${failure.reason})", false)
                }
            }, handler)
        } catch (e: Exception) {
            Log.w(TAG, "still capture failed", e)
            onStillFailed("still capture failed: ${e.message}", false)
        }
    }

    /** New focus / exposure / fps settings on the running session. */
    fun applySettings(s: AppSettings) = handler.post {
        val oldFps = settings?.targetFps ?: 30
        settings = s
        if (oldFps != s.targetFps && (oldFps > 30 || s.targetFps > 30) && session != null) {
            highFpsRefused = false
            startSession()
        } else {
            session?.let { repeat(it) }
        }
    }

    fun close() = handler.post { closeNow() }

    fun quit() {
        close()
        thread.quitSafely()
        stillThread.quitSafely()
    }

    private fun startSession() {
        val d = device ?: return
        val size = analysisSize ?: return
        val surface = preview ?: return
        val inf = info ?: return
        val rig = activeStereoRig
        session?.close()
        session = null
        retireReader()
        inf.previewFor(size).let { texture?.setDefaultBufferSize(it.width, it.height) }

        val targetFps = settings?.targetFps ?: 30
        val tryingHighFps = targetFps > 30 && !highFpsRefused
        val yuvMaxImages = if (rig != null || tryingHighFps) 6 else 3
        val r = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, yuvMaxImages)
        r.setOnImageAvailableListener(imageListener, imageHandler)
        reader = r

        val uwr = if (rig != null && stereoUwYuvWanted && uwImageListener != null) {
            val usz = rig.uwAnalysisSize
            ImageReader.newInstance(usz.width, usz.height, ImageFormat.YUV_420_888, yuvMaxImages).also {
                it.setOnImageAvailableListener(uwImageListener, imageHandler)
            }
        } else null
        uwReader = uwr

        val stillSize = stillSizes.firstOrNull()
        val sr = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 2) }
        sr?.setOnImageAvailableListener({ rdr -> deliverStill(rdr, isUw = false) }, stillHandler)
        stillReader = sr

        val uwStillSize = if (rig != null && sr != null && stereoDualStillsWanted) uwStillSizes.firstOrNull() else null
        val uwSr = uwStillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 2) }
        uwSr?.setOnImageAvailableListener({ rdr -> deliverStill(rdr, isUw = true) }, stillHandler)
        uwStillReader = uwSr

        val outputs = ArrayList<OutputConfiguration>(5)
        val useLogicalPhysical = rig != null && !concurrentStereoActive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
        val pinPreviewPhysical = useLogicalPhysical && !previewPhysicalRefused
        outputs += OutputConfiguration(surface).apply {
            if (pinPreviewPhysical && rig != null) {
                setPhysicalCameraId(rig.widePhysicalId)
            }
        }
        outputs += OutputConfiguration(r.surface).apply {
            if (useLogicalPhysical && rig != null) {
                setPhysicalCameraId(rig.widePhysicalId)
            }
        }
        if (uwr != null && useLogicalPhysical && rig != null) {
            outputs += OutputConfiguration(uwr.surface).apply {
                setPhysicalCameraId(rig.uwPhysicalId)
            }
        }
        if (sr != null) {
            outputs += OutputConfiguration(sr.surface).apply {
                if (useLogicalPhysical && rig != null) {
                    setPhysicalCameraId(rig.widePhysicalId)
                }
            }
        }
        if (uwSr != null && useLogicalPhysical && rig != null) {
            outputs += OutputConfiguration(uwSr.surface).apply {
                setPhysicalCameraId(rig.uwPhysicalId)
            }
        }

        val cfg = SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (reader !== r) {
                        s.close()
                        return
                    }
                    session = s
                    stereoDualJpegActive = uwSr != null
                    if (rig != null) {
                        val parts = buildList {
                            add("Wide ${size.width}x${size.height}")
                            if (uwr != null) add("UW ${rig.uwAnalysisSize.width}x${rig.uwAnalysisSize.height}")
                            if (sr != null && stillSize != null) add("W-HD ${stillSize.width}x${stillSize.height}")
                            if (uwSr != null && uwStillSize != null) add("UW-HD ${uwStillSize.width}x${uwStillSize.height}")
                        }.joinToString(" + ")
                        Log.i(TAG, "Stereo multi-camera session configured: $parts")
                        onStereoStatus?.invoke(true, parts)
                    }
                    repeat(s)
                    if (stillWanted && sr != null) {
                        stillWanted = false
                        takeStill()
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    if (reader !== r) return
                    // Fallback 0: if 60+ fps session parameters were refused, fall back cleanly to 30 fps.
                    if (tryingHighFps) {
                        Log.w(TAG, "HAL refused ${targetFps}fps session — falling back to 30fps")
                        highFpsRefused = true
                        startSession()
                        return
                    }
                    // Fallback 1: if dual physical JPEG streams were refused, step down UW still size or drop UW JPEG.
                    if (uwStillSize != null) {
                        Log.w(TAG, "HAL refused dual physical JPEG with UW ${uwStillSize.width}x${uwStillSize.height}; stepping down")
                        uwStillSizes = uwStillSizes.drop(1)
                        if (uwStillSizes.isEmpty()) {
                            stereoDualStillsWanted = false
                            onStereoStatus?.invoke(uwr != null, "HAL refused 2nd JPEG stream — Wide HD still only")
                        }
                        startSession()
                        return
                    }
                    // Fallback 2: step down Wide still size.
                    if (stillSize != null) {
                        stillSizes = stillSizes.drop(1)
                        if (stillSizes.isEmpty()) {
                            stillWanted = false
                            onStillFailed("the camera cannot add photos to a ${size.width}x${size.height} analysis stream", true)
                        }
                        startSession()
                        return
                    }
                    // Fallback 2b: if pinning preview SurfaceTexture to a physical camera was refused, retry with logical preview.
                    if (pinPreviewPhysical && rig != null) {
                        Log.w(TAG, "HAL refused physical preview on ${rig.widePhysicalId}; retrying with logical preview")
                        previewPhysicalRefused = true
                        startSession()
                        return
                    }
                    // Fallback 3: if dual physical YUV streams were refused, cleanly drop stereo rig and use Wide only.
                    if (rig != null) {
                        Log.w(TAG, "HAL refused multi-camera physical YUV session on ${rig.logicalCameraId} — falling back to Wide ${inf.id}")
                        activeStereoRig = null
                        stereoDualStillsWanted = false
                        stereoUwYuvWanted = false
                        onStereoStatus?.invoke(false, "HAL refused dual physical streams — Wide only")
                        val tex = texture
                        val st = settings
                        if (tex != null && st != null) {
                            open(inf, tex, size, st, stereoRig = null)
                            return
                        }
                    }
                    onSizeFailed(size)
                }
            })
        if (tryingHighFps) {
            runCatching {
                val sb = if (useLogicalPhysical && rig != null) {
                    d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD, setOf(rig.widePhysicalId, rig.uwPhysicalId))
                } else {
                    d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
                }
                val rFps = Range(targetFps, targetFps)
                sb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rFps)
                SamsungCameraVendor.applyHighFps(sb, targetFps)
                if (useLogicalPhysical && rig != null) {
                    runCatching { sb.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rFps, rig.widePhysicalId) }
                    runCatching { sb.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rFps, rig.uwPhysicalId) }
                }
                cfg.sessionParameters = sb.build()
                Log.i(TAG, "Configuring ${targetFps}fps Camera2 session (stereo=${rig != null}, concurrent=$concurrentStereoActive)")
            }.onFailure { Log.w(TAG, "sessionParameters for ${targetFps}fps failed", it) }
        }
        try {
            d.createCaptureSession(cfg)
        } catch (e: Exception) {
            Log.w(TAG, "createCaptureSession failed (stereo=${rig != null})", e)
            if (rig != null) {
                activeStereoRig = null
                stereoDualStillsWanted = false
                stereoUwYuvWanted = false
                onStereoStatus?.invoke(false, "Multi-camera session error: ${e.message}")
                val tex = texture
                val st = settings
                if (tex != null && st != null) {
                    open(inf, tex, size, st, stereoRig = null)
                    return
                }
            }
            onError("cannot configure camera: ${e.message}")
        }
    }

    private fun repeat(s: CameraCaptureSession) {
        try {
            val b = request(CameraDevice.TEMPLATE_RECORD) ?: return
            s.setRepeatingRequest(b.build(), frameCallback, handler)
        } catch (e: Exception) {
            Log.w(TAG, "repeating request failed", e)
            onError("camera request failed: ${e.message}")
        }
    }

    /** A request to the preview and the analysis stream(s) with the current focus / exposure / fps. */
    private fun request(template: Int): CaptureRequest.Builder? {
        val d = device ?: return null
        val r = reader ?: return null
        val inf = info ?: return null
        val st = settings ?: return null
        val rig = activeStereoRig
        val useLogicalPhysical = rig != null && !concurrentStereoActive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
        val reqBuilder = if (useLogicalPhysical && st.targetFps > 30 && !highFpsRefused) {
            d.createCaptureRequest(template, setOf(rig!!.widePhysicalId, rig.uwPhysicalId))
        } else {
            d.createCaptureRequest(template)
        }
        return reqBuilder.also { b ->
            preview?.let { b.addTarget(it) }
            b.addTarget(r.surface)
            if (!concurrentStereoActive) {
                uwReader?.let { b.addTarget(it.surface) }
            }
            b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
            if (useLogicalPhysical && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                // Keep logical camera locked at 1.0x so the HAL does not digitally crop or switch sensors.
                runCatching { b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f) }
            }
            val fpsRange = if (st.targetFps > 30 && !highFpsRefused) {
                Range(st.targetFps, st.targetFps)
            } else {
                pickFpsRange(inf.fpsRanges, st.targetFps)
            }
            fpsRange?.let { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            if (st.targetFps > 30 && !highFpsRefused) {
                SamsungCameraVendor.applyHighFps(b, st.targetFps)
                if (useLogicalPhysical && rig != null && fpsRange != null) {
                    val durNs = 1_000_000_000L / st.targetFps
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange, rig.widePhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_FRAME_DURATION, durNs, rig.widePhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_FRAME_DURATION, durNs, rig.uwPhysicalId) }
                }
            }
            // geometry must stay fixed for the calibration to hold
            if (inf.hasStabilizationOff) {
                b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            }
            if (inf.hasOisOff) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
            }
            if (inf.hasDistortionOff) {
                b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
            }
            if (!forceAutofocus && sweepFocusActive && sweepFocusDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, sweepFocusDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && liveLaserAfActive && liveLaserAfDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, liveLaserAfDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && trackingAfActive && trackingFocusDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, trackingFocusDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && st.manualFocus && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, st.focusDiopters.coerceIn(0f, inf.maxDiopters))
            } else {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
                val aa = inf.activeArray
                if (trackingAfActive && aa != null && inf.maxAfRegions > 0) {
                    val w = aa.width().toFloat()
                    val h = aa.height().toFloat()
                    val l = (aa.left + ((trackingNormCx - trackingNormHalfW) * w).toInt()).coerceIn(aa.left, aa.right - 16)
                    val t = (aa.top + ((trackingNormCy - trackingNormHalfH) * h).toInt()).coerceIn(aa.top, aa.bottom - 16)
                    val rgt = (aa.left + ((trackingNormCx + trackingNormHalfW) * w).toInt()).coerceIn(l + 16, aa.right)
                    val bot = (aa.top + ((trackingNormCy + trackingNormHalfH) * h).toInt()).coerceIn(t + 16, aa.bottom)
                    b.set(
                        CaptureRequest.CONTROL_AF_REGIONS,
                        arrayOf(MeteringRectangle(l, t, rgt - l, bot - t, MeteringRectangle.METERING_WEIGHT_MAX)),
                    )
                }
            }
            if (st.manualExposure && inf.manualSensor) {
                val exp = (st.exposureUs * 1000L).let { e -> inf.exposureRangeNs?.clamp(e) ?: e }
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, inf.isoRange?.clamp(st.iso) ?: st.iso)
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, 1_000_000_000L / st.targetFps))
                // The Samsung HAL ignores the standard exposure keys; the vendor
                // keys are what the vendor camera path actually applies.
                val iso = inf.isoRange?.clamp(st.iso) ?: st.iso
                SamsungCameraVendor.applyExposure(b, exp, iso)
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, inf.aeCompRange.clamp(st.exposureComp))
            }
        }
    }

    private fun deliverStill(r: ImageReader, isUw: Boolean) {
        val img = try {
            r.acquireNextImage()
        } catch (e: IllegalStateException) {
            null // reader closed by a session rebuild
        } ?: return
        try {
            val buf = img.planes[0].buffer
            val bytes = ByteArray(buf.remaining()).also { buf.get(it) }
            val rig = activeStereoRig
            val skewNs = if (isUw) {
                uwStillRollingShutterSkewNs.takeIf { it > 0L } ?: uwRollingShutterSkewNs.takeIf { it > 0L } ?: rollingShutterSkewNs
            } else {
                stillRollingShutterSkewNs.takeIf { it > 0L } ?: rollingShutterSkewNs
            }
            val camIdx = if (isUw) 1 else 0
            val physId = if (isUw) rig?.uwPhysicalId else (rig?.widePhysicalId ?: info?.id)
            val rg = if (isUw) pendingUwRigGroup else pendingWideRigGroup
            onStill(Still(bytes, img.timestamp, img.width, img.height, skewNs, camIdx, physId, rg))
        } finally {
            img.close()
        }
    }

    /** Close the old readers on their threads, after any image they are still handling. */
    private fun retireReader() {
        uwStillReader?.let { old ->
            uwStillReader = null
            old.setOnImageAvailableListener(null, null)
            stillHandler.post { old.close() }
        }
        stillReader?.let { old ->
            stillReader = null
            old.setOnImageAvailableListener(null, null)
            stillHandler.post { old.close() }
        }
        uwReader?.let { old ->
            uwReader = null
            old.setOnImageAvailableListener(null, null)
            imageHandler.post { old.close() }
        }
        val old = reader ?: return
        reader = null
        old.setOnImageAvailableListener(null, null)
        imageHandler.post { old.close() }
    }

    private fun closeNow() {
        generation++
        uwSession?.close()
        uwSession = null
        uwDevice?.close()
        uwDevice = null
        concurrentStereoActive = false
        session?.close()
        session = null
        device?.close()
        device = null
        activeStereoRig = null
        stereoDualJpegActive = false
        retireReader()
        preview?.release()
        preview = null
        texture = null
    }

    companion object {
        private const val TAG = "EasyScanner"

        /** A steady `[fps, fps]` when offered, else the closest range reaching fps. */
        fun pickFpsRange(ranges: Array<Range<Int>>, fps: Int): Range<Int>? =
            ranges.filter { it.upper == fps }.maxByOrNull { it.lower }
                ?: ranges.filter { it.upper >= fps }.minWithOrNull(compareBy({ it.upper }, { -it.lower }))
                ?: ranges.maxByOrNull { it.upper }

        /**
         * Crisp high-resolution JPEG still sizes for Splat-only capture.
         * When [preferredKey] is `"WxH"`, starts at that exact supported size (with smaller sizes
         * as fallback if the HAL refuses it alongside the analysis stream); otherwise defaults to
         * the largest size within [maxLongSide].
         */
        fun pickSplatStillSizes(
            inf: CameraInfo,
            maxLongSide: Int = 2048,
            preferredKey: String? = null,
        ): List<Size> {
            val all = inf.stillSizes.distinctBy { it.width to it.height }
            if (!preferredKey.isNullOrBlank() && preferredKey != "auto") {
                val idx = all.indexOfFirst { "${it.width}x${it.height}" == preferredKey }
                if (idx >= 0) return all.drop(idx)
            }
            val capped = all.filter { maxOf(it.width, it.height) <= maxLongSide }
            return capped.ifEmpty { all.takeLast(2) }
        }
    }
}