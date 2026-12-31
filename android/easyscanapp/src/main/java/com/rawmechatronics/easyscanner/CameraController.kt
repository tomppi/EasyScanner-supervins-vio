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
    /** Whether this camera advertises an integrated flash/torch unit (`FLASH_INFO_AVAILABLE`). */
    val hasFlash: Boolean = false,
    /** Whether Camera2 advertises `CONTROL_AF_MODE_CONTINUOUS_PICTURE` (Dual-Pixel PDAF calibration). */
    val hasContinuousPictureAf: Boolean = true,
) {
    /**
     * The preview stream next to an [analysis] stream, capped to [maxLongSide] (normally the
     * active VIO resolution, e.g. `960x720`) and never larger than [analysis]. Some HALs scale
     * only to the largest stream and cut the smaller ones from its top-left corner (Galaxy A23:
     * a 640x480 YUV next to a 1440x1080 preview held 640x480 pixels of the preview), so a larger
     * preview would leave the analysis with a corner of the view.
     */
    fun previewFor(analysis: Size, maxLongSide: Int = 1920): Size {
        val picked = choosePreviewDims(
            analysisW = analysis.width,
            analysisH = analysis.height,
            textureDims = textureSizes.map { it.width to it.height },
            maxLongSide = maxLongSide,
        )
        if (picked != null) {
            return textureSizes.firstOrNull { it.width == picked.first && it.height == picked.second }
                ?: Size(picked.first, picked.second)
        }
        return if (maxOf(analysis.width, analysis.height) <= minOf(maxLongSide, 1920) && analysis in textureSizes) {
            analysis
        } else {
            previewSize
        }
    }

    companion object {
        /**
         * Pure-JVM helper choosing the largest same-aspect `SurfaceTexture` size whose long side
         * fits within `min(analysisLongSide, maxLongSide)`. Keeps preview crop matched to
         * analysis while avoiding redundant high-res IPE preview passes (e.g. `960x720` preview
         * next to `4000x3000` / `1920x1440` laser capture).
         */
        internal fun choosePreviewDims(
            analysisW: Int,
            analysisH: Int,
            textureDims: List<Pair<Int, Int>>,
            maxLongSide: Int,
        ): Pair<Int, Int>? {
            if (analysisW <= 0 || analysisH <= 0 || textureDims.isEmpty()) return null
            val cap = minOf(maxOf(analysisW, analysisH), maxLongSide.coerceAtLeast(320))
            val aspect = analysisW.toDouble() / analysisH.toDouble()
            return textureDims
                .filter { (w, h) ->
                    w > 0 && h > 0 &&
                        maxOf(w, h) <= cap &&
                        abs(w.toDouble() / h.toDouble() - aspect) < 0.005 * aspect
                }
                .maxByOrNull { (w, h) -> w.toLong() * h.toLong() }
        }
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

            val tsSource = c.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE)
            if (tsSource != CameraMetadata.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME) {
                Log.w("CameraController", "Camera $id SENSOR_INFO_TIMESTAMP_SOURCE=$tsSource (not REALTIME; VIO IMU clock sync may drift)")
            } else {
                Log.i("CameraController", "Camera $id SENSOR_INFO_TIMESTAMP_SOURCE=REALTIME")
            }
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
                hasFlash = c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true,
                hasContinuousPictureAf = CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE in
                    (c.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES) ?: IntArray(0)),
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
            if (k != null && k.size >= 4 &&
                k[0].isFinite() && k[1].isFinite() && k[2].isFinite() && k[3].isFinite() &&
                k[0] > 0f && k[1] > 0f
            ) {
                val pre = c.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE) ?: active
                val d = c.get(CameraCharacteristics.LENS_DISTORTION)
                // Android orders (k1, k2, k3, p1, p2); keep the radial terms only
                val dist = if (d != null && d.size >= 3 && d[0].isFinite() && d[1].isFinite() && d[2].isFinite()) {
                    doubleArrayOf(d[0].toDouble(), d[1].toDouble(), 0.0, 0.0, d[2].toDouble())
                } else DoubleArray(5)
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

/** A JPEG still, the sensor timestamp of its exposure, hardware rolling-shutter skew, and optional stereo rig / photometric metadata. */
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
    /** Sensor exposure time (ns) of this still, or 0 if unavailable. */
    val exposureNs: Long = 0L,
    /** Sensor ISO sensitivity of this still, or 0 if unavailable. */
    val iso: Int = 0,
    /** Exact physical `LENS_FOCUS_DISTANCE` (diopters) of this still, or NaN if unavailable. */
    val focusDiopters: Float = Float.NaN,
    /** Relative focus-sharpness score (Tenengrad/Laplacian) measured at capture time, or NaN. */
    val sharpness: Float = Float.NaN,
    /** Estimated physical pixel motion smear during exposure (pixels), or NaN. */
    val pixelSmearPx: Float = Float.NaN,
    /** True when photometric AE/AWB lock was active for this capture. */
    val aeLocked: Boolean = false,
    /** Capture source tag: `"hd_jpeg"` (Camera2 JPEG still) or `"lucky_yuv"` (60 Hz sharp burst YUV). */
    val captureSource: String = "hd_jpeg",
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
    /** Optional secondary Ultrawide YUV listener. */
    private val uwImageListener: ImageReader.OnImageAvailableListener? = null,
    /** Optional dedicated fast drain handler for Wide YUV ImageReader (defaults to [imageHandler]). */
    private val wideDrainHandler: Handler = imageHandler,
    /** Optional dedicated fast drain handler for Ultrawide YUV ImageReader (defaults to [imageHandler]). */
    private val uwImageHandler: Handler = imageHandler,
    /** Optional callback reporting live stereo rig activation or fallback (camera thread). */
    private val onStereoStatus: ((active: Boolean, detail: String) -> Unit)? = null,
    /** Optional callback when physical Wide/Ultrawide Camera2 crop regions or zoom change. */
    private val onStreamCropsChanged: ((wideCrop: CreStereoRunner.StreamCrop?, uwCrop: CreStereoRunner.StreamCrop?) -> Unit)? = null,
    /** Optional callback invoked on the camera thread if UW analysis resolution falls back (e.g. 1920x1440 -> 960x720). */
    private val onUwAnalysisSizeFallback: ((Size) -> Unit)? = null,
) {
    private val thread = HandlerThread("es-camera").apply { start() }
    private val handler = Handler(thread.looper).also { h ->
        // Pin lightweight 120 Hz Camera2 metadata/session callbacks across DRAIN_IO (LITTLE + BIG_VIO)
        // at nice -4 so 200+ ms loop-closure / recording bursts on LITTLE never cause CamX frame drops.
        h.post {
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToDrainIo("es-camera", -4)
                }
            }
        }
    }
    private val stillThread = HandlerThread("es-still").apply { start() }
    private val stillHandler = Handler(stillThread.looper).also { h ->
        h.post {
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-still", 0)
                }
            }
        }
    }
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
    @Volatile private var previewStreaming = true
    /** True while Wide repeating requests target the live camera preview surface. */
    val isPreviewStreaming: Boolean get() = previewStreaming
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
    private var uwHighFpsRefused = false
    private var uwAnalysisOverride: Size? = null
    @Volatile private var concurrentStereoActive = false
    private var concurrentStereoRefused = false

    /** True when Wide + UW run inside one hardware-synced Logical Multi-Camera session (`dt(uw-w) == 0`). */
    val logicalHardwareSyncActive: Boolean
        get() = activeStereoRig != null && !concurrentStereoActive
    private var lastOpenCameraKey: String? = null
    private var lastOpenTargetFps: Int = -1
    @Volatile private var loggedPhysicalStreams = false
    @Volatile private var loggedWideOisTelemetry = false
    @Volatile private var loggedUwOisTelemetry = false
    @Volatile private var lastWideOisCheckNs = 0L
    @Volatile private var lastUwOisCheckNs = 0L
    @Volatile var wideOisMode: Int = -1
        private set
    @Volatile var wideOisDataMode: Int = -1
        private set
    @Volatile var uwOisMode: Int = -1
        private set
    @Volatile var uwOisDataMode: Int = -1
        private set
    private val rigCounter = AtomicInteger(0)
    @Volatile private var pendingWideRigGroup = -1
    @Volatile private var pendingUwRigGroup = -1
    private data class StillMeta(
        val skewNs: Long,
        val focusDiopters: Float,
        val exposureNs: Long,
        val iso: Int,
        val aeLocked: Boolean,
    )

    private val stillMetaLock = java.util.concurrent.locks.ReentrantLock()
    private val stillMetaCond = stillMetaLock.newCondition()
    private val pendingWideRigGroups = ArrayDeque<Int>()
    private val pendingUwRigGroups = ArrayDeque<Int>()
    private val wideStillMetaByTs = LinkedHashMap<Long, StillMeta>(16)
    private val uwStillMetaByTs = LinkedHashMap<Long, StillMeta>(16)

    // --- Splat Capture v2 Photometric Lock (locked manual exp/ISO or AE_LOCK + AWB_LOCK + optional AF lock) ---
    @Volatile var splatPhotometryLocked: Boolean = false
        private set
    @Volatile var splatLockedExposureNs: Long = 0L
        private set
    @Volatile var splatLockedIso: Int = 0
        private set
    @Volatile var splatFocusLockDiopters: Float = Float.NaN
        private set
    @Volatile var splatPhotometryLabel: String = ""
        private set
    @Volatile private var splatAeFallbackLock: Boolean = false
    private var splatRemeterToken: Int = 0

    /** When true (Splat-only mode), temporarily uses continuous autofocus without changing saved laser focus. */
    @Volatile var forceAutofocus: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            handler.post { session?.let { repeat(it) } }
        }

    // --- Dual-Pixel PDAF Focus-Distance Calibration override (highest priority while active) ---
    @Volatile var pdafCalibActive: Boolean = false
        private set
    @Volatile private var pdafCalibNormCx: Float = 0.5f
    @Volatile private var pdafCalibNormCy: Float = 0.5f

    /**
     * Enables or disables hardware Dual-Pixel PDAF calibration mode on a centered AF window.
     * Overrides manual focus, Live Laser AF, Box AF, and Focus Sweep until disabled.
     */
    fun setPdafCalibrationActive(active: Boolean, normCx: Float = 0.5f, normCy: Float = 0.5f) {
        val cx = normCx.coerceIn(0.20f, 0.80f)
        val cy = normCy.coerceIn(0.20f, 0.80f)
        val changed = pdafCalibActive != active ||
            abs(pdafCalibNormCx - cx) >= 0.04f ||
            abs(pdafCalibNormCy - cy) >= 0.04f
        pdafCalibActive = active
        pdafCalibNormCx = cx
        pdafCalibNormCy = cy
        if (changed) {
            handler.post { session?.let { repeat(it) } }
        }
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

    /** Currently commanded Live Laser AF diopter, or `NaN` when not actively driving the VCM. */
    val liveLaserAfCommandedDiopters: Float
        get() = if (liveLaserAfActive) liveLaserAfDiopters else Float.NaN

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

    /**
     * Locks Wide exposure, ISO, and white balance (plus optionally lens focus) for photometrically
     * consistent 3D Gaussian Splatting orbits.
     *
     * When [maxShutterNs] > 0 and manual sensor control is available, caps exposure at
     * [maxShutterNs] (e.g. 8 ms = 1/125 s) and scales ISO proportionally to keep brightness matched
     * while preventing handheld motion blur.
     */
    fun lockSplatPhotometry(
        maxShutterNs: Long = DEFAULT_SPLAT_MAX_SHUTTER_NS,
        lockFocus: Boolean = false,
        onLocked: ((String) -> Unit)? = null,
    ) = handler.post {
        splatRemeterToken++
        applySplatPhotometryLockLocked(maxShutterNs, lockFocus, onLocked)
    }

    /**
     * Briefly releases AE/AWB lock for ~450 ms so the camera can re-meter on new lighting,
     * then re-locks exposure/ISO/AWB (and optionally focus) cleanly.
     */
    fun remeterSplatPhotometry(
        maxShutterNs: Long = DEFAULT_SPLAT_MAX_SHUTTER_NS,
        lockFocus: Boolean = false,
        onLocked: ((String) -> Unit)? = null,
    ) = handler.post {
        val tok = ++splatRemeterToken
        splatPhotometryLocked = false
        splatAeFallbackLock = false
        splatLockedExposureNs = 0L
        splatLockedIso = 0
        if (lockFocus) splatFocusLockDiopters = Float.NaN
        splatPhotometryLabel = "Re-metering…"
        session?.let { repeat(it) }
        handler.postDelayed({
            if (tok == splatRemeterToken) {
                applySplatPhotometryLockLocked(maxShutterNs, lockFocus, onLocked)
            }
        }, 450L)
    }

    /** Releases Splat AE/AWB/focus lock and restores normal repeating camera settings. */
    fun clearSplatPhotometryLock() = handler.post {
        splatRemeterToken++
        val wasLocked = splatPhotometryLocked || splatFocusLockDiopters.isFinite() || splatPhotometryLabel.isNotEmpty()
        splatPhotometryLocked = false
        splatAeFallbackLock = false
        splatLockedExposureNs = 0L
        splatLockedIso = 0
        splatFocusLockDiopters = Float.NaN
        splatPhotometryLabel = ""
        if (wasLocked) session?.let { repeat(it) }
    }

    private fun applySplatPhotometryLockLocked(
        maxShutterNs: Long,
        lockFocus: Boolean,
        onLocked: ((String) -> Unit)?,
    ) {
        val inf = info
        val curExp = wideExposureNs
        val curIso = wideIso
        val curFocus = focusDiopters
        if (lockFocus && inf != null && inf.manualFocus && curFocus != null && curFocus.isFinite() && curFocus >= 0f) {
            splatFocusLockDiopters = curFocus.coerceIn(0f, inf.maxDiopters)
        } else if (!lockFocus) {
            splatFocusLockDiopters = Float.NaN
        }

        val label: String
        val manualUserExp = settings?.manualExposure == true && inf != null && inf.manualSensor
        if (manualUserExp) {
            // Never override the user's explicit manual shutter/ISO; only lock AWB (and optional focus).
            splatLockedExposureNs = 0L
            splatLockedIso = 0
            splatAeFallbackLock = false
            splatPhotometryLocked = true
            val afTag = if (splatFocusLockDiopters.isFinite()) {
                if (splatFocusLockDiopters > 0.05f) " · AF ${(100f / splatFocusLockDiopters).toInt()}cm" else " · AF ∞"
            } else ""
            label = "Manual exp/ISO · AWB$afTag"
        } else if (inf != null && inf.manualSensor && curExp > 0L && curIso > 0) {
            val (cappedExp, cappedIso) = computeCappedExposureIso(
                meteredExpNs = curExp,
                meteredIso = curIso,
                maxShutterNs = maxShutterNs,
                minExpNs = inf.exposureRangeNs?.lower ?: 100_000L,
                maxExpNs = inf.exposureRangeNs?.upper ?: 100_000_000L,
                minIso = inf.isoRange?.lower ?: 25,
                maxIso = inf.isoRange?.upper ?: 6400,
            )
            splatLockedExposureNs = cappedExp
            splatLockedIso = cappedIso
            splatAeFallbackLock = false
            splatPhotometryLocked = true
            val denom = (1_000_000_000.0 / cappedExp.coerceAtLeast(1L)).toInt().coerceAtLeast(1)
            val afTag = if (splatFocusLockDiopters.isFinite()) {
                if (splatFocusLockDiopters > 0.05f) " · AF ${(100f / splatFocusLockDiopters).toInt()}cm" else " · AF ∞"
            } else ""
            label = "Lock 1/${denom}s ISO $cappedIso · AWB$afTag"
        } else {
            splatLockedExposureNs = 0L
            splatLockedIso = 0
            splatAeFallbackLock = true
            splatPhotometryLocked = true
            val afTag = if (splatFocusLockDiopters.isFinite()) " · AF lock" else ""
            label = "AE+AWB locked$afTag"
        }
        splatPhotometryLabel = label
        Log.i(TAG, "Splat photometry locked: $label (meteredExp=${curExp / 1_000_000.0}ms meteredIso=$curIso)")
        session?.let { repeat(it) }
        onLocked?.invoke(label)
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
    /** Latest Camera2 `CONTROL_AF_STATE` reported on the Wide lens. */
    @Volatile var afState: Int = CaptureResult.CONTROL_AF_STATE_INACTIVE
        private set
    /** Latest Camera2 `LENS_STATE` reported on the Wide lens (`LENS_STATE_STATIONARY` vs `LENS_STATE_MOVING`). */
    @Volatile var lensState: Int = CaptureResult.LENS_STATE_STATIONARY
        private set
    /** True ONLY when hardware autofocus (not manual focus) is active, focused, and the VCM lens is stationary. */
    @Volatile var isHardwarePdafSettled: Boolean = false
        private set
    /** Timestamp-indexed 16-slot ring buffer of `(SENSOR_TIMESTAMP_NS -> SENSOR_EXPOSURE_TIME_NS)` for exact exposure lookup. */
    private val wideExposureHistoryLock = Any()
    private val wideExpHistTs = LongArray(16)
    private val wideExpHistNs = LongArray(16)
    private var wideExpHistHead = 0
    private var wideExpHistCount = 0

    private fun recordWideExposure(tsNs: Long, expNs: Long) {
        if (expNs <= 0L) return
        wideExposureNs = expNs
        latestWideExposureNs = expNs
        if (tsNs <= 0L) return
        synchronized(wideExposureHistoryLock) {
            wideExpHistTs[wideExpHistHead] = tsNs
            wideExpHistNs[wideExpHistHead] = expNs
            wideExpHistHead = (wideExpHistHead + 1) and 15
            if (wideExpHistCount < 16) wideExpHistCount++
        }
    }

    /** Returns the exact `SENSOR_EXPOSURE_TIME` (ns) recorded at [timestampNs], or latest [wideExposureNs]. */
    fun wideExposureNsAt(timestampNs: Long): Long {
        if (timestampNs > 0L) {
            synchronized(wideExposureHistoryLock) {
                var bestExp = 0L
                var bestDiff = 50_000_000L
                for (i in 0 until wideExpHistCount) {
                    val d = abs(wideExpHistTs[i] - timestampNs)
                    if (d < bestDiff) {
                        bestDiff = d
                        bestExp = wideExpHistNs[i]
                        if (d == 0L) break
                    }
                }
                if (bestExp > 0L) return bestExp
            }
        }
        return wideExposureNs
    }

    /**
     * Dual-exposure mid-timestamp offset `0.5 * (expWide - expUw)` in seconds (clamped to ±25 ms),
     * or `0.0` when either exposure is unavailable.
     */
    fun dualExposureMidShiftSec(): Double = computeDualExposureMidShiftSec(wideExposureNs, uwExposureNs)

    private fun checkAndLogOisTelemetry(label: String, result: CaptureResult, requestedOff: Boolean, isUw: Boolean) {
        val alreadyLogged = if (isUw) loggedUwOisTelemetry else loggedWideOisTelemetry
        val nowNs = android.os.SystemClock.elapsedRealtimeNanos()
        if (alreadyLogged) {
            val lastCheckNs = if (isUw) lastUwOisCheckNs else lastWideOisCheckNs
            if (nowNs - lastCheckNs < 1_000_000_000L) return
        }
        if (isUw) lastUwOisCheckNs = nowNs else lastWideOisCheckNs = nowNs
        val oisMode = try { result.get(CaptureResult.LENS_OPTICAL_STABILIZATION_MODE) } catch (_: Throwable) { null }
        val oisDataMode = try { result.get(CaptureResult.STATISTICS_OIS_DATA_MODE) } catch (_: Throwable) { null }
        val oisSamples = try { result.get(CaptureResult.STATISTICS_OIS_SAMPLES)?.size ?: 0 } catch (_: Throwable) { 0 }
        val oisInt = oisMode ?: -1
        val dataInt = oisDataMode ?: -1
        val prevMode = if (isUw) uwOisMode else wideOisMode
        if (isUw) {
            uwOisMode = oisInt
            uwOisDataMode = dataInt
        } else {
            wideOisMode = oisInt
            wideOisDataMode = dataInt
        }
        val oisOn = oisMode == CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
        val dataOn = oisDataMode == CameraMetadata.STATISTICS_OIS_DATA_MODE_ON
        val unexpected = oisOn || dataOn || oisSamples > 0
        val flippedOnMidSession = alreadyLogged && oisOn && prevMode != CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON
        if (!alreadyLogged || flippedOnMidSession) {
            if (isUw) loggedUwOisTelemetry = true else loggedWideOisTelemetry = true
            val modeStr = when (oisMode) {
                CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF -> "OFF"
                CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_ON -> "ON"
                null -> "null"
                else -> oisMode.toString()
            }
            val dataStr = when (oisDataMode) {
                CameraMetadata.STATISTICS_OIS_DATA_MODE_OFF -> "OFF"
                CameraMetadata.STATISTICS_OIS_DATA_MODE_ON -> "ON"
                null -> "null"
                else -> oisDataMode.toString()
            }
            if (unexpected) {
                val msg = "OIS[$label] UNEXPECTEDLY ACTIVE (requestedOff=$requestedOff): " +
                    "oisMode=$modeStr oisDataMode=$dataStr samples=$oisSamples"
                Log.w(TAG, msg)
                ScanFlightLog.warn("CAMERA_OIS", msg)
                ScanFlightLog.setStatus("CAMERA_OIS", ScanFlightLog.State.WARN, "$label OIS=$modeStr data=$dataStr")
            } else {
                val msg = "OIS[$label] telemetry: oisMode=$modeStr oisDataMode=$dataStr samples=$oisSamples (requestedOff=$requestedOff)"
                Log.i(TAG, msg)
                ScanFlightLog.info("CAMERA_OIS", msg)
                if (!isUw) {
                    ScanFlightLog.setStatus("CAMERA_OIS", ScanFlightLog.State.OK, "$label OIS=$modeStr data=$dataStr", logTransition = false)
                }
            }
        }
    }
    /** Measured hardware rolling-shutter readout duration from row 0 to row H-1 (ns), 0 if unavailable. */
    @Volatile var rollingShutterSkewNs: Long = 0L
        private set
    /** Measured hardware rolling-shutter readout duration for Ultrawide physical sensor (ns). */
    @Volatile var uwRollingShutterSkewNs: Long = 0L
        private set
    /** Measured Wide sensor exposure time (ns), 0 if unavailable. */
    @Volatile var wideExposureNs: Long = 0L
        private set
    /** Continuous LED torch toggle applied via Camera2 `CaptureRequest.FLASH_MODE`. */
    @Volatile var torchEnabled: Boolean = false
        private set
    /** Whether the currently opened primary camera device advertises a flash/torch unit. */
    @Volatile var activeDeviceHasFlash: Boolean = false
        private set

    /** Toggles the continuous rear LED torch on the active Camera2 repeating/still session. */
    fun setTorchEnabled(enabled: Boolean) = handler.post {
        torchEnabled = enabled
        Log.i(TAG, "Torch ${if (enabled) "ON" else "OFF"} (flashAvail=$activeDeviceHasFlash session=${session != null})")
        session?.let { repeat(it) }
    }
    /** Measured Ultrawide sensor exposure time (ns), 0 if unavailable. */
    @Volatile var uwExposureNs: Long = 0L
        private set
    /** Measured Wide sensor ISO sensitivity, 0 if unavailable. */
    @Volatile var wideIso: Int = 0
        private set
    /** Measured Ultrawide sensor ISO sensitivity, 0 if unavailable. */
    @Volatile var uwIso: Int = 0
        private set
    /** Active physical SCALER_CROP_REGION / CONTROL_ZOOM_RATIO reported by Camera2 HAL. */
    @Volatile var wideStreamCrop: CreStereoRunner.StreamCrop? = null
        private set
    @Volatile var uwStreamCrop: CreStereoRunner.StreamCrop? = null
        private set
    @Volatile private var stillRollingShutterSkewNs: Long = 0L
    @Volatile private var uwStillRollingShutterSkewNs: Long = 0L

    private fun extractStreamCrop(
        res: CaptureResult?,
        active: Rect? = null,
        cached: CreStereoRunner.StreamCrop? = null,
    ): CreStereoRunner.StreamCrop? {
        if (res == null) return null
        val crop = res.get(CaptureResult.SCALER_CROP_REGION) ?: return null
        val zoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            try { res.get(CaptureResult.CONTROL_ZOOM_RATIO) } catch (_: Throwable) { null } ?: 1.0f
        } else 1.0f
        val aw = active?.width() ?: 0
        val ah = active?.height() ?: 0
        if (cached != null &&
            cached.cropLeft == crop.left &&
            cached.cropTop == crop.top &&
            cached.cropWidth == crop.width() &&
            cached.cropHeight == crop.height() &&
            cached.zoomRatio == zoom &&
            cached.activeWidth == aw &&
            cached.activeHeight == ah
        ) {
            return cached
        }
        return CreStereoRunner.StreamCrop(
            crop.left,
            crop.top,
            crop.width(),
            crop.height(),
            zoom,
            aw,
            ah,
        )
    }

    private class CaptureStats(private val label: String) {
        private var winStartNs = 0L
        private var lastSensorTsNs = 0L
        private var count = 0
        private var dtSumNs = 0L
        private var dtMaxNs = 0L
        private var dtCount = 0
        private var gapCount = 0
        private var latSumNs = 0L
        private var latMaxNs = 0L
        private var failCount = 0
        private var lostCount = 0

        fun onFailed() { failCount++ }
        fun onLost() { lostCount++ }

        fun onCompleted(result: TotalCaptureResult, sensorTsNs: Long) {
            val nowNs = android.os.SystemClock.elapsedRealtimeNanos()
            if (winStartNs == 0L) winStartNs = nowNs
            count++
            if (sensorTsNs > 0L) {
                val lat = (nowNs - sensorTsNs).coerceAtLeast(0L)
                latSumNs += lat
                if (lat > latMaxNs) latMaxNs = lat
                if (lastSensorTsNs > 0L && sensorTsNs > lastSensorTsNs) {
                    val dt = sensorTsNs - lastSensorTsNs
                    dtSumNs += dt
                    if (dt > dtMaxNs) dtMaxNs = dt
                    dtCount++
                    val expectedDurNs = (result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 33_333_333L)
                        .coerceIn(10_000_000L, 100_000_000L)
                    if (dt > expectedDurNs * 135L / 100L) gapCount++
                }
                lastSensorTsNs = sensorTsNs
            }
            val elapsedNs = nowNs - winStartNs
            if (elapsedNs >= 1_000_000_000L) {
                val fps = count * 1e9 / elapsedNs
                val dtMeanMs = if (dtCount > 0) dtSumNs / dtCount / 1e6 else 0.0
                val dtMaxMs = dtMaxNs / 1e6
                val latMeanMs = if (count > 0) latSumNs / count / 1e6 else 0.0
                val latMaxMs = latMaxNs / 1e6
                val expMs = (result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1e6
                val durMs = (result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L) / 1e6
                val iso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: -1
                val ae = result.get(CaptureResult.CONTROL_AE_MODE) ?: -1
                val flashState = result.get(CaptureResult.FLASH_STATE) ?: -1
                val torchTag = if (flashState == CameraMetadata.FLASH_STATE_FIRED) " torch=1" else ""
                Log.i(
                    TAG,
                    "camLat[$label] fps=%.1f dt=%.1f/%.1fms gaps=%d lat=%.1f/%.1fms exp=%.2fms dur=%.2fms iso=%d ae=%d fail=%d lost=%d$torchTag"
                        .format(
                            java.util.Locale.US,
                            fps, dtMeanMs, dtMaxMs, gapCount, latMeanMs, latMaxMs, expMs, durMs, iso, ae, failCount, lostCount,
                        ),
                )
                winStartNs = nowNs
                count = 0
                dtSumNs = 0L; dtMaxNs = 0L; dtCount = 0; gapCount = 0
                latSumNs = 0L; latMaxNs = 0L
                failCount = 0; lostCount = 0
            }
        }
    }

    private val wideStats = CaptureStats("W")
    private val uwStats = CaptureStats("UW")

    private val uwFrameCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                if (skew in 1_000_000L..40_000_000L) uwRollingShutterSkewNs = skew
            }
            result.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { exp ->
                if (exp > 0L) {
                    uwExposureNs = exp
                    latestUwExposureNs = exp
                }
            }
            result.get(CaptureResult.SENSOR_SENSITIVITY)?.let { iso ->
                if (iso > 0) uwIso = iso
            }
            checkAndLogOisTelemetry(
                label = "UW",
                result = result,
                requestedOff = activeStereoRig?.uwInfo?.hasOisOff == true,
                isUw = true,
            )
            val prevUwCrop = uwStreamCrop
            val newUwCrop = extractStreamCrop(result, activeStereoRig?.uwInfo?.activeArray, prevUwCrop)
            if (newUwCrop !== prevUwCrop && newUwCrop != prevUwCrop) {
                uwStreamCrop = newUwCrop
                onStreamCropsChanged?.invoke(wideStreamCrop, newUwCrop)
            }
            uwStats.onCompleted(result, ts)
        }
        override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
            uwStats.onFailed()
        }
        override fun onCaptureBufferLost(session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long) {
            uwStats.onLost()
        }
    }

    private val frameCallback = object : CameraCaptureSession.CaptureCallback() {
        override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
            wideStats.onFailed()
        }
        override fun onCaptureBufferLost(session: CameraCaptureSession, request: CaptureRequest, target: Surface, frameNumber: Long) {
            wideStats.onLost()
        }
        override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
            val reqAfMode = request.get(CaptureRequest.CONTROL_AF_MODE) ?: CameraMetadata.CONTROL_AF_MODE_OFF
            var effAf = result.get(CaptureResult.CONTROL_AF_STATE)
            var effLens = result.get(CaptureResult.LENS_STATE)
            var frameTsNs = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
            var frameFocusD = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
            focusDiopters = frameFocusD
            val settled = reqAfMode == CameraMetadata.CONTROL_AF_MODE_OFF ||
                effAf == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED || effAf == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
            focusSettled = settled
            latestFocusSettled = settled
            result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                if (skew in 1_000_000L..40_000_000L) rollingShutterSkewNs = skew
            }
            var frameWideExpNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
            result.get(CaptureResult.SENSOR_SENSITIVITY)?.let { iso ->
                if (iso > 0) wideIso = iso
            }
            val rig = activeStereoRig
            if (rig != null) {
                if (concurrentStereoActive) {
                    // Concurrent stereo streams Wide & UW on independent CameraDevices:
                    // UW skew/crop/exposure/ISO come from uwFrameCallback, so never inspect
                    // physicalCameraTotalResults here or clobber uwStreamCrop / uwRollingShutterSkewNs.
                    checkAndLogOisTelemetry("Wide", result, info?.hasOisOff == true, isUw = false)
                    val prevWideCrop = wideStreamCrop
                    val newWideCrop = extractStreamCrop(result, rig.wideInfo.activeArray ?: info?.activeArray, prevWideCrop)
                    if (newWideCrop !== prevWideCrop && newWideCrop != prevWideCrop) {
                        wideStreamCrop = newWideCrop
                        onStreamCropsChanged?.invoke(newWideCrop, uwStreamCrop)
                    }
                } else {
                    var newWideCrop: CreStereoRunner.StreamCrop? = null
                    var newUwCrop: CreStereoRunner.StreamCrop? = null
                    val phys: Map<String, CaptureResult>? = when {
                        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S -> result.physicalCameraTotalResults
                        Build.VERSION.SDK_INT >= Build.VERSION_CODES.P -> {
                            @Suppress("DEPRECATION")
                            result.physicalCameraResults
                        }
                        else -> null
                    }
                    if (phys != null) {
                        val pw = phys[rig.widePhysicalId]
                        val pu = phys[rig.uwPhysicalId]
                        pw?.get(CaptureResult.SENSOR_TIMESTAMP)?.let { pts ->
                            if (pts > 0L) frameTsNs = pts
                        }
                        pw?.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { fd ->
                            if (fd.isFinite() && fd >= 0f) {
                                focusDiopters = fd
                                frameFocusD = fd
                            }
                        }
                        pw?.get(CaptureResult.CONTROL_AF_STATE)?.let { pAf -> effAf = pAf }
                        pw?.get(CaptureResult.LENS_STATE)?.let { pLens -> effLens = pLens }
                        pw?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                            if (skew in 1_000_000L..40_000_000L) rollingShutterSkewNs = skew
                        }
                        pw?.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { exp ->
                            if (exp > 0L) frameWideExpNs = exp
                        }
                        pw?.get(CaptureResult.SENSOR_SENSITIVITY)?.let { iso ->
                            if (iso > 0) wideIso = iso
                        }
                        pu?.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)?.let { skew ->
                            if (skew in 1_000_000L..40_000_000L) uwRollingShutterSkewNs = skew
                        }
                        pu?.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.let { exp ->
                            if (exp > 0L) {
                                uwExposureNs = exp
                                latestUwExposureNs = exp
                            }
                        }
                        pu?.get(CaptureResult.SENSOR_SENSITIVITY)?.let { iso ->
                            if (iso > 0) uwIso = iso
                        }
                        checkAndLogOisTelemetry("Wide", pw ?: result, rig.wideInfo.hasOisOff || info?.hasOisOff == true, isUw = false)
                        if (pu != null) {
                            checkAndLogOisTelemetry("UW", pu, rig.uwInfo.hasOisOff, isUw = true)
                        }
                        if (!loggedPhysicalStreams) {
                            loggedPhysicalStreams = true
                            val activePhys = result.get(CaptureResult.LOGICAL_MULTI_CAMERA_ACTIVE_PHYSICAL_ID)
                            val logCrop = result.get(CaptureResult.SCALER_CROP_REGION)
                            val logZoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                                runCatching { result.get(CaptureResult.CONTROL_ZOOM_RATIO) }.getOrNull()
                            } else null
                            val pwFocal = pw?.get(CaptureResult.LENS_FOCAL_LENGTH)
                            val puFocal = pu?.get(CaptureResult.LENS_FOCAL_LENGTH)
                            val pwCrop = pw?.get(CaptureResult.SCALER_CROP_REGION)
                            val puCrop = pu?.get(CaptureResult.SCALER_CROP_REGION)
                            val pwZoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                                runCatching { pw?.get(CaptureResult.CONTROL_ZOOM_RATIO) }.getOrNull()
                            } else null
                            val puZoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                                runCatching { pu?.get(CaptureResult.CONTROL_ZOOM_RATIO) }.getOrNull()
                            } else null
                            val pwDist = pw?.get(CaptureResult.DISTORTION_CORRECTION_MODE)
                            val puDist = pu?.get(CaptureResult.DISTORTION_CORRECTION_MODE)
                            val pwExp = (pw?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1e6
                            val puExp = (pu?.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L) / 1e6
                            val pwIso = pw?.get(CaptureResult.SENSOR_SENSITIVITY)
                            val puIso = pu?.get(CaptureResult.SENSOR_SENSITIVITY)
                            val pwTs = pw?.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                            val puTs = pu?.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                            val dtMs = if (pwTs > 0L && puTs > 0L) (puTs - pwTs) / 1e6 else Double.NaN
                            Log.i(
                                TAG,
                                "Stereo physical results: keys=${phys.keys} active=$activePhys " +
                                    "logical(crop=$logCrop zoom=$logZoom) " +
                                    "primary(${rig.widePhysicalId} f=$pwFocal crop=$pwCrop active=${rig.wideInfo.activeArray} zoom=$pwZoom dist=$pwDist exp=%.2fms iso=$pwIso) ".format(java.util.Locale.US, pwExp) +
                                    "secondary(${rig.uwPhysicalId} f=$puFocal crop=$puCrop active=${rig.uwInfo.activeArray} zoom=$puZoom dist=$puDist exp=%.2fms iso=$puIso) ".format(java.util.Locale.US, puExp) +
                                    "dt(uw-w)=%.3fms".format(java.util.Locale.US, dtMs),
                            )
                        }
                        newWideCrop = extractStreamCrop(pw, rig.wideInfo.activeArray ?: info?.activeArray, wideStreamCrop)
                        newUwCrop = extractStreamCrop(pu, rig.uwInfo.activeArray, uwStreamCrop)
                    }
                    if (newWideCrop == null) newWideCrop = extractStreamCrop(result, rig.wideInfo.activeArray ?: info?.activeArray, wideStreamCrop)
                    if ((newWideCrop !== wideStreamCrop && newWideCrop != wideStreamCrop) ||
                        (newUwCrop !== uwStreamCrop && newUwCrop != uwStreamCrop)
                    ) {
                        wideStreamCrop = newWideCrop
                        uwStreamCrop = newUwCrop
                        Log.i(TAG, "Stereo stream crops updated: wide=$newWideCrop uw=$newUwCrop")
                        onStreamCropsChanged?.invoke(newWideCrop, newUwCrop)
                    }
                }
            } else {
                checkAndLogOisTelemetry("Wide", result, info?.hasOisOff == true, isUw = false)
            }
            val isAutoAf = reqAfMode != CameraMetadata.CONTROL_AF_MODE_OFF
            val afLocked = effAf == CaptureResult.CONTROL_AF_STATE_PASSIVE_FOCUSED ||
                effAf == CaptureResult.CONTROL_AF_STATE_FOCUSED_LOCKED
            val lensStationary = effLens == null || effLens == CaptureResult.LENS_STATE_STATIONARY
            afState = effAf ?: CaptureResult.CONTROL_AF_STATE_INACTIVE
            lensState = effLens ?: CaptureResult.LENS_STATE_STATIONARY
            isHardwarePdafSettled = isAutoAf && afLocked && lensStationary
            if (isAutoAf) {
                focusSettled = afLocked
                latestFocusSettled = afLocked
            }
            if (frameWideExpNs > 0L) {
                recordWideExposure(frameTsNs, frameWideExpNs)
            }
            val fd = frameFocusD
            if (frameTsNs > 0L && fd != null && fd.isFinite() && fd >= 0f) {
                focusHistory.record(frameTsNs, fd)
            }
            wideStats.onCompleted(result, frameTsNs)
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
        val openKey = if (stereoRig != null) {
            "${stereoRig.pairKey}@${stereoRig.uwAnalysisSize.width}x${stereoRig.uwAnalysisSize.height}"
        } else {
            info.id
        }
        if (openKey != lastOpenCameraKey || settings.targetFps != lastOpenTargetFps) {
            concurrentStereoRefused = false
            uwAnalysisOverride = null
            lastOpenCameraKey = openKey
            lastOpenTargetFps = settings.targetFps
        }
        this.info = info
        this.settings = settings
        this.analysisSize = analysis
        this.texture = texture
        this.activeStereoRig = stereoRig
        this.stereoDualStillsWanted = stereoRig != null && stereoDualStills
        this.stereoUwYuvWanted = stereoRig != null && stereoUwYuv
        this.stereoDualJpegActive = false
        this.previewPhysicalRefused = false
        this.previewStreaming = true
        this.highFpsRefused = false
        this.uwHighFpsRefused = false
        this.concurrentStereoActive = false
        this.loggedPhysicalStreams = false
        this.loggedWideOisTelemetry = false
        this.loggedUwOisTelemetry = false
        this.lastWideOisCheckNs = 0L
        this.lastUwOisCheckNs = 0L
        this.wideOisMode = -1
        this.wideOisDataMode = -1
        this.uwOisMode = -1
        this.uwOisDataMode = -1
        this.rigCounter.set(0)
        preview = Surface(texture)

        // Always prefer opening Wide + UW as two independent physical CameraDevices (at 30 Hz and
        // 60 Hz alike): avoids Samsung Logical 0 HAL SENSOR_TIMESTAMP drift vs IMU, forced shared
        // ISO/exposure, and 1.67x UW digital crop (falls back cleanly to logical camera if refused).
        if (stereoRig != null && stereoUwYuvWanted &&
            !concurrentStereoRefused && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R
        ) {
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
            if (uwOpenId != null && uwOpenId != wideOpenId) {
                activeDeviceHasFlash = runCatching {
                    mgr.getCameraCharacteristics(wideOpenId).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
                }.getOrDefault(info.hasFlash)
                Log.i(TAG, "Attempting concurrent ${settings.targetFps}Hz pair ($wideOpenId + $uwOpenId)")
                openConcurrentStereo(gen, info, texture, analysis, settings, stereoRig, stereoDualStills, stereoUwYuv, wideOpenId, uwOpenId)
                return@post
            }
        }

        val openCameraId = stereoRig?.logicalCameraId ?: info.id
        activeDeviceHasFlash = runCatching {
            mgr.getCameraCharacteristics(openCameraId).get(CameraCharacteristics.FLASH_INFO_AVAILABLE) == true
        }.getOrDefault(info.hasFlash)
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
                    if (gen != generation) return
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

    private fun fallbackConcurrentToLogical(reason: String): Boolean {
        val rig = activeStereoRig ?: return false
        val tex = texture ?: return false
        val sz = analysisSize ?: return false
        val st = settings ?: return false
        val inf = info ?: return false
        generation++
        Log.w(TAG, "Concurrent stereo failed ($reason) — falling back to Logical ${rig.logicalCameraId}")
        ScanFlightLog.warn("CAMERA", "Concurrent stereo failed ($reason); falling back to Logical ${rig.logicalCameraId}")
        concurrentStereoRefused = true
        concurrentStereoActive = false
        open(inf, tex, sz, st, rig, stereoDualStillsWanted, stereoUwYuvWanted)
        return true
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
            generation++ // synchronously invalidate sibling Wide/UW callbacks before async open() runs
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
                                Log.i(TAG, "Concurrent UW device $uwOpenId opened! Starting independent Wide + UW sessions")
                                startSession()
                            }
                            override fun onDisconnected(ud: CameraDevice) {
                                ud.close()
                                if (uwDevice === ud) uwDevice = null
                                if (gen != generation) return
                                fallback("UW $uwOpenId disconnected")
                            }
                            override fun onError(ud: CameraDevice, error: Int) {
                                ud.close()
                                if (uwDevice === ud) uwDevice = null
                                if (gen != generation) return
                                if (error == ERROR_CAMERA_DISABLED) {
                                    onError("camera error $error")
                                    return
                                }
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
                    if (gen != generation) return
                    fallback("Wide $wideOpenId disconnected")
                }
                override fun onError(d: CameraDevice, error: Int) {
                    d.close()
                    if (device === d) device = null
                    if (gen != generation) return
                    if (error == ERROR_CAMERA_DISABLED) {
                        onError("camera error $error")
                        return
                    }
                    fallback("Wide $wideOpenId onError=$error")
                }
            })
        } catch (e: Exception) {
            fallback("Wide $wideOpenId exception=${e.javaClass.simpleName}: ${e.message}")
        }
    }

    private fun currentUwAnalysisSize(rig: StereoCameraRig): Size = uwAnalysisOverride ?: rig.uwAnalysisSize

    private fun fallbackUwAnalysisSize(rig: StereoCameraRig, current: Size): Size? {
        if (maxOf(current.width, current.height) <= StereoCameraRig.UW_FALLBACK_LONG_SIDE) return null
        val dim = StereoCameraRig.pickUwAnalysisDim(
            rig.uwInfo.analysisSizes.map { it.width to it.height },
            StereoCameraRig.UW_FALLBACK_LONG_SIDE,
        )
        val picked = dim?.let { (w, h) ->
            rig.uwInfo.analysisSizes.firstOrNull { it.width == w && it.height == h } ?: Size(w, h)
        } ?: Size(960, 720)
        return if (picked.width == current.width && picked.height == current.height) null else picked
    }

    private fun stepDownConcurrentUwReader(rig: StereoCameraRig, current: Size): Size? {
        val fallbackSz = fallbackUwAnalysisSize(rig, current) ?: return null
        val attemptedFps = settings?.targetFps?.let { tf ->
            (if (tf > 30 && !uwHighFpsRefused) tf else minOf(tf, 30)).coerceAtLeast(1)
        } ?: 30
        Log.w(
            TAG,
            "Concurrent UW ${current.width}x${current.height} @ ${attemptedFps}fps refused — stepping UW down to " +
                "${fallbackSz.width}x${fallbackSz.height} before dropping concurrent mode",
        )
        uwAnalysisOverride = fallbackSz
        uwHighFpsRefused = false
        activeStereoRig = rig.copy(uwAnalysisSize = fallbackSz)
        val old = uwReader
        uwReader = null
        old?.setOnImageAvailableListener(null, null)
        if (old != null) uwImageHandler.post { old.close() }
        val listener = uwImageListener ?: return null
        val targetFps = settings?.targetFps ?: 30
        val uwYuvMaxImages = if (targetFps > 30 || activeStereoRig != null) 8 else 3
        uwReader = ImageReader.newInstance(
            fallbackSz.width, fallbackSz.height, ImageFormat.YUV_420_888, uwYuvMaxImages,
        ).also {
            it.setOnImageAvailableListener(listener, uwImageHandler)
        }
        onUwAnalysisSizeFallback?.invoke(fallbackSz)
        return fallbackSz
    }

    private fun startUwConcurrentSession() {
        val ud = uwDevice ?: return
        val rig = activeStereoRig ?: return
        val uwr = uwReader ?: return
        val usz = currentUwAnalysisSize(rig)
        runCatching { uwSession?.stopRepeating() }
        uwSession?.close()
        uwSession = null
        val targetFps = settings?.targetFps ?: 30
        val tryingUwHighFps = targetFps > 30 && !uwHighFpsRefused
        val uwFps = (if (tryingUwHighFps) targetFps else minOf(targetFps, 30)).coerceAtLeast(1)
        val cfg = SessionConfiguration(
            SessionConfiguration.SESSION_REGULAR,
            listOf(OutputConfiguration(uwr.surface)),
            executor,
            object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (uwDevice !== ud || uwReader !== uwr) { s.close(); return }
                    uwSession = s
                    repeatUw(s)
                    Log.i(TAG, "Concurrent UW session configured & streaming: ${usz.width}x${usz.height} @ ${uwFps}fps")
                }
                override fun onConfigureFailed(s: CameraCaptureSession) {
                    if (uwDevice !== ud || uwReader !== uwr) return
                    if (tryingUwHighFps) {
                        Log.w(TAG, "Concurrent UW HAL refused ${usz.width}x${usz.height} @ ${uwFps}fps — falling back UW to 30fps")
                        uwHighFpsRefused = true
                        startUwConcurrentSession()
                        return
                    }
                    if (stepDownConcurrentUwReader(rig, usz) != null) {
                        startUwConcurrentSession()
                        return
                    }
                    fallbackConcurrentToLogical("UW session configure failed")
                }
            },
        )
        runCatching {
            val sb = ud.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            val uwFpsRange = if (tryingUwHighFps) {
                Range(uwFps, uwFps)
            } else {
                pickFpsRange(rig.uwInfo.fpsRanges, uwFps) ?: Range(uwFps, uwFps)
            }
            sb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, uwFpsRange)
            sb.set(CaptureRequest.CONTROL_ENABLE_ZSL, false)
            sb.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
            sb.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
            if (tryingUwHighFps) SamsungCameraVendor.applyHighFps(sb, uwFps)
            SamsungCameraVendor.applyLowLatency(sb)
            cfg.sessionParameters = sb.build()
            Log.i(TAG, "Configuring concurrent UW ${usz.width}x${usz.height} @ ${uwFps}fps low-latency session ($uwFpsRange)")
        }.onFailure { Log.w(TAG, "Concurrent UW sessionParameters for ${uwFps}fps failed", it) }
        try {
            ud.createCaptureSession(cfg)
        } catch (e: Exception) {
            Log.w(TAG, "Concurrent UW createCaptureSession failed (${usz.width}x${usz.height} @ ${uwFps}fps): ${e.message}")
            if (tryingUwHighFps) {
                uwHighFpsRefused = true
                startUwConcurrentSession()
            } else if (stepDownConcurrentUwReader(rig, usz) != null) {
                startUwConcurrentSession()
            } else if (!fallbackConcurrentToLogical("UW createCaptureSession: ${e.message}")) {
                onStereoStatus?.invoke(false, "UW session error: ${e.message}")
            }
        }
    }

    private fun repeatUw(s: CameraCaptureSession) {
        val ud = uwDevice ?: return
        val rig = activeStereoRig ?: return
        val uwr = uwReader ?: return
        val st = settings ?: return
        val tryingUwHighFps = st.targetFps > 30 && !uwHighFpsRefused
        val uwFps = (if (tryingUwHighFps) st.targetFps else minOf(st.targetFps, 30)).coerceAtLeast(1)
        try {
            val b = ud.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
            b.addTarget(uwr.surface)
            b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
            b.set(CaptureRequest.CONTROL_ENABLE_ZSL, false)
            b.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
            b.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
            val fpsRange = if (tryingUwHighFps) {
                Range(uwFps, uwFps)
            } else {
                pickFpsRange(rig.uwInfo.fpsRanges, uwFps) ?: Range(uwFps, uwFps)
            }
            b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange)
            if (tryingUwHighFps) SamsungCameraVendor.applyHighFps(b, uwFps)
            SamsungCameraVendor.applyLowLatency(b)
            if (rig.uwInfo.hasStabilizationOff) {
                b.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            }
            if (rig.uwInfo.hasOisOff) {
                b.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
            }
            if (rig.uwInfo.hasDistortionOff) {
                b.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
            }
            if (rig.uwInfo.manualFocus) {
                // Lock macro-capable UW lenses at infinity (0 D) so UW intrinsics & stereo rig stay rigid.
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, 0f)
            }
            if (st.uwManualExposure && rig.uwInfo.manualSensor) {
                val exp = (st.uwExposureUs * 1000L).let { e -> rig.uwInfo.exposureRangeNs?.clamp(e) ?: e }
                val iso = rig.uwInfo.isoRange?.clamp(st.uwIso) ?: st.uwIso
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, 1_000_000_000L / uwFps))
                SamsungCameraVendor.applyExposure(b, exp, iso)
            } else {
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, rig.uwInfo.aeCompRange.clamp(st.uwExposureComp))
            }
            s.setRepeatingRequest(b.build(), uwFrameCallback, handler)
        } catch (e: Exception) {
            Log.w(TAG, "Concurrent UW repeating request failed", e)
            if (tryingUwHighFps) {
                Log.w(TAG, "Concurrent UW repeating request refused ${uwFps}fps — falling back UW to 30fps")
                uwHighFpsRefused = true
                startUwConcurrentSession()
            }
        }
    }

    /** Switch the analysis stream to [size] (rebuilds the session). */
    fun setAnalysisSize(size: Size) = handler.post {
        if (size == analysisSize) return@post
        analysisSize = size
        highFpsRefused = false
        uwHighFpsRefused = false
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
        val uwChanged = (effectiveUw != uwStillSizes)
        // Re-allow 60 fps when dropping JPEG stills (e.g. Fusion Pass 1 -> Pass 2 or scan finish),
        // so a HAL refusal on 60 fps + JPEG never leaves Pass 2 or Laser-Only stuck at 30 fps.
        if (sizes.isEmpty()) {
            highFpsRefused = false
        }
        stillSizes = sizes
        uwStillSizes = effectiveUw
        stillWanted = false
        // In concurrent Wide+UW stereo, UW has its own independent CameraCaptureSession without
        // JPEG streams; keep it streaming continuously so VIO never sees a mid-trajectory dropout.
        startSession(keepConcurrentUw = !uwChanged)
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
        var queuedWide = false
        var queuedUw = false
        try {
            // When Splat photometry lock is active, use TEMPLATE_PREVIEW instead of TEMPLATE_STILL_CAPTURE
            // so vendor HALs (Samsung) don't inject multi-frame HDR/tone-mapping shifts between angles.
            val template = if (splatPhotometryLocked) CameraDevice.TEMPLATE_PREVIEW else CameraDevice.TEMPLATE_STILL_CAPTURE
            val b = request(template)
            if (b == null) {
                onStillFailed("camera not ready", false)
                return
            }
            val uwSr = uwStillReader
            val rig = activeStereoRig
            val rg = if (rig != null && uwSr != null) rigCounter.getAndIncrement() else -1
            b.addTarget(sr.surface)
            if (uwSr != null) b.addTarget(uwSr.surface)
            // raw sensor orientation: the intrinsics are in it
            b.set(CaptureRequest.JPEG_ORIENTATION, 0)
            b.set(CaptureRequest.JPEG_QUALITY, 95.toByte())
            if (uwSr == null) {
                SamsungCameraVendor.applyTargetSize(b, stillSizes.firstOrNull())
            }
            val builtReq = b.build()
            stillMetaLock.lock()
            try {
                pendingWideRigGroup = rg
                pendingWideRigGroups.addLast(rg)
                while (pendingWideRigGroups.size > 16) pendingWideRigGroups.removeFirst()
                queuedWide = true
                if (uwSr != null) {
                    pendingUwRigGroup = rg
                    pendingUwRigGroups.addLast(rg)
                    while (pendingUwRigGroups.size > 16) pendingUwRigGroups.removeFirst()
                    queuedUw = true
                }
            } finally {
                stillMetaLock.unlock()
            }
            val lockedAtTrigger = splatPhotometryLocked
            s.capture(builtReq, object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                    val ts = result.get(CaptureResult.SENSOR_TIMESTAMP) ?: 0L
                    var wSkew = result.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
                        ?.takeIf { it in 1_000_000L..60_000_000L } ?: 0L
                    var wFocusD = result.get(CaptureResult.LENS_FOCUS_DISTANCE)
                    var wExpNs = result.get(CaptureResult.SENSOR_EXPOSURE_TIME) ?: 0L
                    var wIso = result.get(CaptureResult.SENSOR_SENSITIVITY) ?: 0
                    var uSkew = 0L
                    var uExpNs = 0L
                    var uIso = 0
                    var wTs = ts
                    var uTs = ts
                    if (rig != null && !concurrentStereoActive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        val phys: Map<String, CaptureResult>? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                            result.physicalCameraTotalResults
                        } else {
                            @Suppress("DEPRECATION")
                            result.physicalCameraResults
                        }
                        phys?.get(rig.widePhysicalId)?.let { pw ->
                            pw.get(CaptureResult.SENSOR_TIMESTAMP)?.takeIf { it > 0L }?.let { wTs = it }
                            pw.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
                                ?.takeIf { it in 1_000_000L..60_000_000L }?.let { wSkew = it }
                            pw.get(CaptureResult.LENS_FOCUS_DISTANCE)?.let { wFocusD = it }
                            pw.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0L }?.let { wExpNs = it }
                            pw.get(CaptureResult.SENSOR_SENSITIVITY)?.takeIf { it > 0 }?.let { wIso = it }
                        }
                        phys?.get(rig.uwPhysicalId)?.let { pu ->
                            pu.get(CaptureResult.SENSOR_TIMESTAMP)?.takeIf { it > 0L }?.let { uTs = it }
                            pu.get(CaptureResult.SENSOR_ROLLING_SHUTTER_SKEW)
                                ?.takeIf { it in 1_000_000L..60_000_000L }?.let { uSkew = it }
                            pu.get(CaptureResult.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0L }?.let { uExpNs = it }
                            pu.get(CaptureResult.SENSOR_SENSITIVITY)?.takeIf { it > 0 }?.let { uIso = it }
                        }
                    }
                    if (wTs > 0L && wFocusD != null && wFocusD.isFinite() && wFocusD >= 0f) {
                        focusHistory.record(wTs, wFocusD)
                    }
                    if (wSkew > 0L) stillRollingShutterSkewNs = wSkew
                    if (uSkew > 0L) uwStillRollingShutterSkewNs = uSkew
                    stillMetaLock.lock()
                    try {
                        if (wTs > 0L) {
                            wideStillMetaByTs[wTs] = StillMeta(
                                skewNs = wSkew,
                                focusDiopters = wFocusD?.takeIf { it.isFinite() && it >= 0f } ?: Float.NaN,
                                exposureNs = wExpNs,
                                iso = wIso,
                                aeLocked = lockedAtTrigger,
                            )
                            if (wideStillMetaByTs.size > 16) wideStillMetaByTs.remove(wideStillMetaByTs.keys.first())
                        }
                        if (uTs > 0L && uwSr != null) {
                            uwStillMetaByTs[uTs] = StillMeta(
                                skewNs = uSkew,
                                focusDiopters = Float.NaN,
                                exposureNs = uExpNs,
                                iso = uIso,
                                aeLocked = lockedAtTrigger,
                            )
                            if (uwStillMetaByTs.size > 16) uwStillMetaByTs.remove(uwStillMetaByTs.keys.first())
                        }
                        stillMetaCond.signalAll()
                    } finally {
                        stillMetaLock.unlock()
                    }
                }
                override fun onCaptureFailed(session: CameraCaptureSession, request: CaptureRequest, failure: CaptureFailure) {
                    stillMetaLock.lock()
                    try {
                        if (pendingWideRigGroups.isNotEmpty()) pendingWideRigGroups.removeFirst()
                        if (uwSr != null && pendingUwRigGroups.isNotEmpty()) pendingUwRigGroups.removeFirst()
                        stillMetaCond.signalAll()
                    } finally {
                        stillMetaLock.unlock()
                    }
                    onStillFailed("still capture failed (reason ${failure.reason})", false)
                    ScanFlightLog.warn("CAMERA", "Still capture failed (Camera2 reason=${failure.reason})")
                }
            }, handler)
        } catch (e: Exception) {
            if (queuedWide || queuedUw) {
                stillMetaLock.lock()
                try {
                    if (queuedWide && pendingWideRigGroups.isNotEmpty()) pendingWideRigGroups.removeLast()
                    if (queuedUw && pendingUwRigGroups.isNotEmpty()) pendingUwRigGroups.removeLast()
                } finally {
                    stillMetaLock.unlock()
                }
            }
            Log.w(TAG, "still capture failed", e)
            onStillFailed("still capture failed: ${e.message}", false)
        }
    }

    /**
     * Dynamically pauses or resumes Wide preview surface targeting in the running Camera2 session
     * without closing or reconfiguring the capture session (zero VIO interruption).
     */
    fun setPreviewStreaming(enabled: Boolean) = handler.post {
        if (previewStreaming == enabled) return@post
        previewStreaming = enabled
        Log.i(TAG, "Wide preview streaming -> ${if (enabled) "ON" else "OFF (laser-only dark canvas)"}")
        ScanFlightLog.info("CAMERA", "Wide preview stream ${if (enabled) "RESUMED" else "SKIPPED for high-res laser scan"}")
        session?.let { repeat(it) }
    }

    /** New focus / exposure / fps settings on the running session. */
    fun applySettings(s: AppSettings) = handler.post {
        val oldFps = settings?.targetFps ?: 30
        settings = s
        if (oldFps != s.targetFps && (oldFps > 30 || s.targetFps > 30) && session != null) {
            highFpsRefused = false
            uwHighFpsRefused = false
            concurrentStereoRefused = false
            val rig = activeStereoRig
            val tex = texture
            val sz = analysisSize
            val inf = info
            if (rig != null && stereoUwYuvWanted && tex != null && sz != null && inf != null) {
                open(inf, tex, sz, s, rig, stereoDualStillsWanted, stereoUwYuvWanted)
            } else {
                startSession()
            }
        } else {
            session?.let { repeat(it) }
            uwSession?.let { repeatUw(it) }
        }
    }

    fun close() = handler.post { closeNow() }

    fun quit() {
        close()
        thread.quitSafely()
        stillThread.quitSafely()
    }

    private fun startSession(keepConcurrentUw: Boolean = false) {
        val d = device ?: return
        val size = analysisSize ?: return
        val surface = preview ?: return
        val inf = info ?: return
        val rig = activeStereoRig
        val preserveUw = keepConcurrentUw && concurrentStereoActive && uwDevice != null && uwSession != null && uwReader != null
        if (concurrentStereoActive && uwDevice != null && !preserveUw) {
            runCatching { uwSession?.stopRepeating() }
            uwSession?.close()
            uwSession = null
        }
        runCatching { session?.stopRepeating() }
        session?.close()
        session = null
        retireReader(keepUwReader = preserveUw)
        val previewMaxLongSide = if (rig != null) {
            val usz = currentUwAnalysisSize(rig)
            maxOf(usz.width, usz.height)
        } else {
            settings?.uwMaxLongSide?.takeIf { it > 0 } ?: AppSettings.DEFAULT_UW_MAX_LONG_SIDE
        }
        inf.previewFor(size, previewMaxLongSide).let { pv ->
            texture?.setDefaultBufferSize(pv.width, pv.height)
            Log.i(TAG, "Wide preview surface=${pv.width}x${pv.height} (analysis=${size.width}x${size.height}, vioCap=$previewMaxLongSide)")
        }

        val targetFps = settings?.targetFps ?: 30
        val wideHighRes = size.width.toLong() * size.height.toLong() > 4_000_000L
        val tryingHighFps = targetFps > 30 && !highFpsRefused
        val wideYuvMaxImages = when {
            wideHighRes -> 6 // 12 MP YUV (~18.7 MB each): 6 buffers = ~112 MB headroom for 12 MP / 60 Hz stereo
            rig != null || tryingHighFps -> 8
            else -> 3
        }
        val uwYuvMaxImages = if (rig != null || targetFps > 30) 8 else 3
        val r = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, wideYuvMaxImages)
        r.setOnImageAvailableListener(imageListener, wideDrainHandler)
        reader = r

        val uwr = if (preserveUw) {
            uwReader
        } else if (rig != null && stereoUwYuvWanted && uwImageListener != null) {
            val usz = currentUwAnalysisSize(rig)
            ImageReader.newInstance(usz.width, usz.height, ImageFormat.YUV_420_888, uwYuvMaxImages).also {
                it.setOnImageAvailableListener(uwImageListener, uwImageHandler)
            }
        } else null
        uwReader = uwr

        val stillSize = stillSizes.firstOrNull()
        val sr = stillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 2) }
        sr?.setOnImageAvailableListener({ rdr -> deliverStill(rdr, isUw = false) }, stillHandler)
        stillReader = sr

        val useLogicalPhysical = rig != null && !concurrentStereoActive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
        val uwStillSize = if (useLogicalPhysical && sr != null && stereoDualStillsWanted) uwStillSizes.firstOrNull() else null
        val uwSr = uwStillSize?.let { ImageReader.newInstance(it.width, it.height, ImageFormat.JPEG, 2) }
        uwSr?.setOnImageAvailableListener({ rdr -> deliverStill(rdr, isUw = true) }, stillHandler)
        uwStillReader = uwSr

        val outputs = ArrayList<OutputConfiguration>(5)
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
                        val uwSz = currentUwAnalysisSize(rig)
                        val parts = buildList {
                            add("Wide ${size.width}x${size.height}")
                            if (uwr != null) add("UW ${uwSz.width}x${uwSz.height}")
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
                        startSession(keepConcurrentUw = preserveUw)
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
                    // Fallback 3a: if concurrent dual-device Wide session failed, fall back cleanly to Logical stereo.
                    if (concurrentStereoActive && rig != null) {
                        if (fallbackConcurrentToLogical("Wide concurrent session configure failed")) return
                    }
                    // Fallback 3a-bis: if logical stereo refused high-res UW (> 960), step UW down to <= 960 before dropping stereo.
                    if (!concurrentStereoActive && rig != null && uwr != null) {
                        val curUwSz = currentUwAnalysisSize(rig)
                        val fallbackSz = fallbackUwAnalysisSize(rig, curUwSz)
                        if (fallbackSz != null) {
                            Log.w(
                                TAG,
                                "HAL refused logical stereo with UW ${curUwSz.width}x${curUwSz.height} — " +
                                    "stepping UW down to ${fallbackSz.width}x${fallbackSz.height}",
                            )
                            uwAnalysisOverride = fallbackSz
                            activeStereoRig = rig.copy(uwAnalysisSize = fallbackSz)
                            onUwAnalysisSizeFallback?.invoke(fallbackSz)
                            startSession()
                            return
                        }
                    }
                    // Fallback 3b: if dual physical YUV streams were refused, cleanly drop stereo rig and use Wide only.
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
        if (tryingHighFps || wideHighRes || concurrentStereoActive) {
            runCatching {
                val sb = if (useLogicalPhysical && rig != null) {
                    d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW, setOf(rig.widePhysicalId, rig.uwPhysicalId))
                } else {
                    d.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW)
                }
                val effFps = if (tryingHighFps) targetFps else minOf(targetFps, 30).coerceAtLeast(1)
                val rFps = if (tryingHighFps) Range(effFps, effFps) else (pickFpsRange(inf.fpsRanges, effFps) ?: Range(effFps, effFps))
                sb.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rFps)
                sb.set(CaptureRequest.CONTROL_ENABLE_ZSL, false)
                sb.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
                sb.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                if (activeDeviceHasFlash || inf.hasFlash) {
                    sb.set(
                        CaptureRequest.FLASH_MODE,
                        if (torchEnabled) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF,
                    )
                }
                if (tryingHighFps) SamsungCameraVendor.applyHighFps(sb, effFps)
                SamsungCameraVendor.applyLowLatency(sb)
                if (useLogicalPhysical && rig != null) {
                    val uwTryHigh = tryingHighFps && !uwHighFpsRefused
                    val uwCapFps = (if (uwTryHigh) effFps else minOf(effFps, 30, rig.uwInfo.fpsRanges.maxOfOrNull { it.upper } ?: 30)).coerceAtLeast(1)
                    val uwFpsRange = if (uwTryHigh) Range(uwCapFps, uwCapFps) else (pickFpsRange(rig.uwInfo.fpsRanges, uwCapFps) ?: Range(uwCapFps, uwCapFps))
                    runCatching { sb.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, rFps, rig.widePhysicalId) }
                    runCatching { sb.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, uwFpsRange, rig.uwPhysicalId) }
                }
                cfg.sessionParameters = sb.build()
                Log.i(TAG, "Configuring ${effFps}fps low-latency Camera2 session (stereo=${rig != null}, concurrent=$concurrentStereoActive)")
            }.onFailure { Log.w(TAG, "sessionParameters for ${targetFps}fps failed", it) }
        }
        try {
            d.createCaptureSession(cfg)
            if (concurrentStereoActive && uwDevice != null && uwr != null && !preserveUw) {
                startUwConcurrentSession()
            }
        } catch (e: Exception) {
            Log.w(TAG, "createCaptureSession failed (stereo=${rig != null}, concurrent=$concurrentStereoActive)", e)
            ScanFlightLog.fail("CAMERA", "createCaptureSession failed (stereo=${rig != null}, concurrent=$concurrentStereoActive)", e)
            if (concurrentStereoActive && rig != null) {
                if (fallbackConcurrentToLogical("Wide concurrent createCaptureSession: ${e.message}")) return
            }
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
            val b = request(CameraDevice.TEMPLATE_PREVIEW) ?: return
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
        val wideHighRes = (analysisSize?.let { it.width.toLong() * it.height.toLong() > 4_000_000L }) == true
        val wantHighFps = st.targetFps > 30 && !highFpsRefused
        val useLogicalPhysical = rig != null && !concurrentStereoActive && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P
        val needPhysicalKeys = useLogicalPhysical
        val reqBuilder = if (needPhysicalKeys) {
            d.createCaptureRequest(template, setOf(rig!!.widePhysicalId, rig.uwPhysicalId))
        } else {
            d.createCaptureRequest(template)
        }
        val effectiveFps = (if (st.targetFps > 30 && highFpsRefused) minOf(st.targetFps, 30) else st.targetFps).coerceAtLeast(1)
        return reqBuilder.also { b ->
            if (previewStreaming) preview?.let { b.addTarget(it) }
            b.addTarget(r.surface)
            if (!concurrentStereoActive) {
                uwReader?.let { b.addTarget(it.surface) }
            }
            b.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
            if (wantHighFps || wideHighRes || concurrentStereoActive) {
                b.set(CaptureRequest.CONTROL_ENABLE_ZSL, false)
                b.set(CaptureRequest.NOISE_REDUCTION_MODE, CameraMetadata.NOISE_REDUCTION_MODE_OFF)
                b.set(CaptureRequest.EDGE_MODE, CameraMetadata.EDGE_MODE_OFF)
                SamsungCameraVendor.applyLowLatency(b)
            }
            if (useLogicalPhysical && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                // Keep logical camera locked at 1.0x so the HAL does not digitally crop or switch sensors.
                runCatching { b.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f) }
            }
            val fpsRange = if (wantHighFps) {
                Range(st.targetFps, st.targetFps)
            } else {
                pickFpsRange(inf.fpsRanges, effectiveFps)
            }
            fpsRange?.let { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, it) }
            if (wantHighFps) {
                SamsungCameraVendor.applyHighFps(b, st.targetFps)
                if (useLogicalPhysical && rig != null && fpsRange != null) {
                    val wideDurNs = 1_000_000_000L / effectiveFps
                    val uwTryHigh = !uwHighFpsRefused && effectiveFps > 30
                    val uwCapFps = (if (uwTryHigh) effectiveFps else minOf(effectiveFps, 30, rig.uwInfo.fpsRanges.maxOfOrNull { it.upper } ?: 30)).coerceAtLeast(1)
                    val uwFpsRange = if (uwTryHigh) Range(uwCapFps, uwCapFps) else (pickFpsRange(rig.uwInfo.fpsRanges, uwCapFps) ?: Range(uwCapFps, uwCapFps))
                    val uwDurNs = 1_000_000_000L / uwCapFps
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, fpsRange, rig.widePhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, uwFpsRange, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_FRAME_DURATION, wideDurNs, rig.widePhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_FRAME_DURATION, uwDurNs, rig.uwPhysicalId) }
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
            if (pdafCalibActive) {
                val pdafMode = if (inf.hasContinuousPictureAf) {
                    CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_PICTURE
                } else {
                    CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO
                }
                b.set(CaptureRequest.CONTROL_AF_MODE, pdafMode)
                val aa = inf.activeArray
                if (aa != null && inf.maxAfRegions > 0) {
                    val w = aa.width().toFloat()
                    val h = aa.height().toFloat()
                    val half = 0.16f
                    val l = (aa.left + ((pdafCalibNormCx - half) * w).toInt()).coerceIn(aa.left, aa.right - 16)
                    val t = (aa.top + ((pdafCalibNormCy - half) * h).toInt()).coerceIn(aa.top, aa.bottom - 16)
                    val rgt = (aa.left + ((pdafCalibNormCx + half) * w).toInt()).coerceIn(l + 16, aa.right)
                    val bot = (aa.top + ((pdafCalibNormCy + half) * h).toInt()).coerceIn(t + 16, aa.bottom)
                    b.set(
                        CaptureRequest.CONTROL_AF_REGIONS,
                        arrayOf(MeteringRectangle(l, t, rgt - l, bot - t, MeteringRectangle.METERING_WEIGHT_MAX)),
                    )
                }
            } else if (splatFocusLockDiopters.isFinite() && splatFocusLockDiopters >= 0f && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, splatFocusLockDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && sweepFocusActive && sweepFocusDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, sweepFocusDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && liveLaserAfActive && liveLaserAfDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, liveLaserAfDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && trackingAfActive && trackingFocusDiopters.isFinite() && inf.manualFocus) {
                b.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                b.set(CaptureRequest.LENS_FOCUS_DISTANCE, trackingFocusDiopters.coerceIn(0f, inf.maxDiopters))
            } else if (!forceAutofocus && st.focusMode == AppSettings.FocusMode.LOCKED && st.manualFocus && inf.manualFocus) {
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
                // User's manual shutter & ISO ALWAYS win globally — nothing may override them.
                val exp = (st.exposureUs * 1000L).let { e -> inf.exposureRangeNs?.clamp(e) ?: e }
                val iso = inf.isoRange?.clamp(st.iso) ?: st.iso
                b.set(CaptureRequest.CONTROL_AWB_LOCK, splatPhotometryLocked)
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                b.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, 1_000_000_000L / effectiveFps))
                // The Samsung HAL ignores the standard exposure keys; the vendor
                // keys are what the vendor camera path actually applies. In Logical
                // Multi-Camera mode, prefer per-physical vendor keys so Wide's manual
                // exposure does not overwrite UW's independent exposure.
                val appliedPhysicalWide = if (needPhysicalKeys && rig != null) {
                    SamsungCameraVendor.applyExposurePhysical(b, exp, iso, rig.widePhysicalId)
                } else {
                    false
                }
                if (!appliedPhysicalWide) {
                    SamsungCameraVendor.applyExposure(b, exp, iso)
                }
            } else if (splatPhotometryLocked) {
                b.set(CaptureRequest.CONTROL_AWB_LOCK, true)
                val lExp = splatLockedExposureNs
                val lIso = splatLockedIso
                if (!splatAeFallbackLock && lExp > 0L && lIso > 0 && inf.manualSensor) {
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                    b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, lExp)
                    b.set(CaptureRequest.SENSOR_SENSITIVITY, lIso)
                    b.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(lExp, 1_000_000_000L / effectiveFps))
                    SamsungCameraVendor.applyExposure(b, lExp, lIso)
                } else {
                    b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                    b.set(CaptureRequest.CONTROL_AE_LOCK, true)
                    b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, inf.aeCompRange.clamp(st.exposureComp))
                }
            } else {
                b.set(CaptureRequest.CONTROL_AWB_LOCK, false)
                b.set(CaptureRequest.CONTROL_AE_LOCK, false)
                b.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                b.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, inf.aeCompRange.clamp(st.exposureComp))
            }
            if (activeDeviceHasFlash || inf.hasFlash) {
                val flashMode = if (torchEnabled) CameraMetadata.FLASH_MODE_TORCH else CameraMetadata.FLASH_MODE_OFF
                b.set(CaptureRequest.FLASH_MODE, flashMode)
                if (needPhysicalKeys && rig != null) {
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.FLASH_MODE, flashMode, rig.widePhysicalId) }
                }
            }
            if (needPhysicalKeys && rig != null) {
                // Explicitly request uncropped 1.0x active arrays + raw geometry (no distortion warp /
                // stabilization) on BOTH physical sub-cameras so Logical 0's 1.0x zoom ratio does not
                // digitally crop physical UW (0.6x native) by 1.67x.
                rig.wideInfo.activeArray?.let { aa ->
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SCALER_CROP_REGION, aa, rig.widePhysicalId) }
                }
                rig.uwInfo.activeArray?.let { aa ->
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SCALER_CROP_REGION, aa, rig.uwPhysicalId) }
                }
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f, rig.widePhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f, rig.uwPhysicalId) }
                }
                if (rig.uwInfo.hasDistortionOff) {
                    runCatching {
                        b.setPhysicalCameraKey(
                            CaptureRequest.DISTORTION_CORRECTION_MODE,
                            CameraMetadata.DISTORTION_CORRECTION_MODE_OFF,
                            rig.uwPhysicalId,
                        )
                    }
                }
                if (rig.uwInfo.hasStabilizationOff) {
                    runCatching {
                        b.setPhysicalCameraKey(
                            CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                            CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF,
                            rig.uwPhysicalId,
                        )
                    }
                }
                if (rig.uwInfo.hasOisOff) {
                    runCatching {
                        b.setPhysicalCameraKey(
                            CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                            CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF,
                            rig.uwPhysicalId,
                        )
                    }
                }
                if (rig.uwInfo.manualFocus) {
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.LENS_FOCUS_DISTANCE, 0f, rig.uwPhysicalId) }
                }
                if (st.uwManualExposure && rig.uwInfo.manualSensor) {
                    val uExp = (st.uwExposureUs * 1000L).let { e -> rig.uwInfo.exposureRangeNs?.clamp(e) ?: e }
                    val uIso = rig.uwInfo.isoRange?.clamp(st.uwIso) ?: st.uwIso
                    val uwEffFps = minOf(effectiveFps, rig.uwInfo.fpsRanges.maxOfOrNull { it.upper } ?: 30).coerceAtLeast(1)
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_EXPOSURE_TIME, uExp, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_SENSITIVITY, uIso, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(uExp, 1_000_000_000L / uwEffFps), rig.uwPhysicalId) }
                    SamsungCameraVendor.applyExposurePhysical(b, uExp, uIso, rig.uwPhysicalId)
                } else if (st.uwExposureComp != 0 || st.manualExposure) {
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON, rig.uwPhysicalId) }
                    runCatching { b.setPhysicalCameraKey(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, rig.uwInfo.aeCompRange.clamp(st.uwExposureComp), rig.uwPhysicalId) }
                }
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
            val ts = img.timestamp
            val meta: StillMeta?
            val rg: Int
            stillMetaLock.lock()
            try {
                val map = if (isUw) uwStillMetaByTs else wideStillMetaByTs
                // Wait briefly (up to 120 ms) if ImageReader delivered the JPEG ahead of
                // TotalCaptureResult on es-camera so focus/exposure/ISO/skew pair deterministically.
                var remNs = 120_000_000L
                while (ts > 0L && !map.containsKey(ts) && remNs > 0L) {
                    remNs = try {
                        stillMetaCond.awaitNanos(remNs)
                    } catch (_: InterruptedException) {
                        break
                    }
                }
                meta = map.remove(ts)
                rg = if (isUw) {
                    if (pendingUwRigGroups.isNotEmpty()) pendingUwRigGroups.removeFirst() else pendingUwRigGroup
                } else {
                    if (pendingWideRigGroups.isNotEmpty()) pendingWideRigGroups.removeFirst() else pendingWideRigGroup
                }
            } finally {
                stillMetaLock.unlock()
            }
            val matchedSkew = meta?.skewNs ?: 0L
            val skewNs = if (matchedSkew > 0L) {
                matchedSkew
            } else if (isUw) {
                uwStillRollingShutterSkewNs.takeIf { it > 0L } ?: uwRollingShutterSkewNs.takeIf { it > 0L } ?: rollingShutterSkewNs
            } else {
                stillRollingShutterSkewNs.takeIf { it > 0L } ?: rollingShutterSkewNs
            }
            val expNs = meta?.exposureNs?.takeIf { it > 0L } ?: (if (isUw) uwExposureNs else wideExposureNsAt(ts))
            val isoVal = meta?.iso?.takeIf { it > 0 } ?: (if (isUw) uwIso else wideIso)
            val focusD = meta?.focusDiopters?.takeIf { it.isFinite() && it >= 0f }
                ?: if (!isUw) focusDioptersAt(ts) else Float.NaN
            val locked = meta?.aeLocked ?: splatPhotometryLocked
            val camIdx = if (isUw) 1 else 0
            val physId = if (isUw) rig?.uwPhysicalId else (rig?.widePhysicalId ?: info?.id)
            onStill(
                Still(
                    jpeg = bytes,
                    timestampNs = ts,
                    width = img.width,
                    height = img.height,
                    rollingShutterSkewNs = skewNs,
                    cameraIndex = camIdx,
                    physicalId = physId,
                    rigGroup = rg,
                    exposureNs = expNs,
                    iso = isoVal,
                    focusDiopters = focusD,
                    aeLocked = locked,
                    captureSource = "hd_jpeg",
                ),
            )
        } finally {
            img.close()
        }
    }

    /** Close the old readers on their threads, after any image they are still handling. */
    private fun retireReader(keepUwReader: Boolean = false) {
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
        if (!keepUwReader) {
            uwReader?.let { old ->
                uwReader = null
                old.setOnImageAvailableListener(null, null)
                uwImageHandler.post { old.close() }
            }
        }
        val old = reader ?: return
        reader = null
        old.setOnImageAvailableListener(null, null)
        // Two-hop barrier: drain thread finishes any acquire/hand-off first, then processing thread
        // finishes any in-flight Wide Image before `old.close()` runs.
        if (wideDrainHandler !== imageHandler) {
            wideDrainHandler.post { imageHandler.post { old.close() } }
        } else {
            imageHandler.post { old.close() }
        }
    }

    private fun closeNow() {
        generation++
        runCatching { uwSession?.stopRepeating() }
        uwSession?.close()
        uwSession = null
        uwDevice?.close()
        uwDevice = null
        concurrentStereoActive = false
        runCatching { session?.stopRepeating() }
        session?.close()
        session = null
        device?.close()
        device = null
        activeStereoRig = null
        stereoDualJpegActive = false
        focusHistory.clear()
        synchronized(wideExposureHistoryLock) {
            wideExpHistHead = 0
            wideExpHistCount = 0
        }
        focusDiopters = null
        focusSettled = false
        latestFocusSettled = false
        afState = CaptureResult.CONTROL_AF_STATE_INACTIVE
        lensState = CaptureResult.LENS_STATE_STATIONARY
        isHardwarePdafSettled = false
        rollingShutterSkewNs = 0L
        uwRollingShutterSkewNs = 0L
        stillRollingShutterSkewNs = 0L
        uwStillRollingShutterSkewNs = 0L
        wideExposureNs = 0L
        uwExposureNs = 0L
        latestWideExposureNs = 0L
        latestUwExposureNs = 0L
        loggedWideOisTelemetry = false
        loggedUwOisTelemetry = false
        lastWideOisCheckNs = 0L
        lastUwOisCheckNs = 0L
        wideOisMode = -1
        wideOisDataMode = -1
        uwOisMode = -1
        uwOisDataMode = -1
        wideIso = 0
        uwIso = 0
        wideStreamCrop = null
        uwStreamCrop = null
        splatRemeterToken++
        splatPhotometryLocked = false
        splatAeFallbackLock = false
        splatLockedExposureNs = 0L
        splatLockedIso = 0
        splatFocusLockDiopters = Float.NaN
        splatPhotometryLabel = ""
        stillMetaLock.lock()
        try {
            pendingWideRigGroup = -1
            pendingUwRigGroup = -1
            pendingWideRigGroups.clear()
            pendingUwRigGroups.clear()
            wideStillMetaByTs.clear()
            uwStillMetaByTs.clear()
            stillMetaCond.signalAll()
        } finally {
            stillMetaLock.unlock()
        }
        retireReader()
        preview?.release()
        preview = null
        texture = null
    }

    companion object {
        private const val TAG = "EasyScanner"
        /** Default handheld shutter ceiling for locked Splat capture: 1/125 s (8 ms). */
        const val DEFAULT_SPLAT_MAX_SHUTTER_NS = 8_000_000L

        /** Latest measured Wide sensor exposure time (ns) from the active Camera2 session. */
        @Volatile var latestWideExposureNs: Long = 0L
            private set
        /** Latest measured Ultrawide sensor exposure time (ns) from the active Camera2 session. */
        @Volatile var latestUwExposureNs: Long = 0L
            private set
        /** Latest AF settlement flag from the active Camera2 session. */
        @Volatile var latestFocusSettled: Boolean = false
            private set

        /**
         * Dual-exposure mid-timestamp offset `0.5 * (wideExpNs - uwExpNs)` in seconds (clamped to
         * `±25 ms`), or `0.0` when either exposure is unavailable.
         */
        fun computeDualExposureMidShiftSec(wideExpNs: Long, uwExpNs: Long): Double {
            if (wideExpNs <= 0L || uwExpNs <= 0L) return 0.0
            return (0.5 * (wideExpNs - uwExpNs) * 1e-9).coerceIn(-0.025, 0.025)
        }

        /**
         * Caps a metered `(expNs, iso)` pair at [maxShutterNs] while preserving brightness by
         * scaling ISO proportionally within `[minIso, maxIso]`.
         */
        fun computeCappedExposureIso(
            meteredExpNs: Long,
            meteredIso: Int,
            maxShutterNs: Long,
            minExpNs: Long = 100_000L,
            maxExpNs: Long = 100_000_000L,
            minIso: Int = 25,
            maxIso: Int = 6400,
        ): Pair<Long, Int> {
            val safeMinExp = minExpNs.coerceAtLeast(1L)
            val safeMaxExp = maxExpNs.coerceAtLeast(safeMinExp)
            val safeMinIso = minIso.coerceAtLeast(1)
            val safeMaxIso = maxIso.coerceAtLeast(safeMinIso)
            val clampedMeteredExp = meteredExpNs.coerceIn(safeMinExp, safeMaxExp)
            val clampedMeteredIso = meteredIso.coerceIn(safeMinIso, safeMaxIso)
            if (maxShutterNs <= 0L || clampedMeteredExp <= maxShutterNs) {
                return clampedMeteredExp to clampedMeteredIso
            }
            val cappedExp = maxShutterNs.coerceIn(safeMinExp, safeMaxExp)
            val gainRatio = clampedMeteredExp.toDouble() / cappedExp.toDouble()
            val scaledIso = kotlin.math.round(clampedMeteredIso.toDouble() * gainRatio)
                .toInt()
                .coerceIn(safeMinIso, safeMaxIso)
            return cappedExp to scaledIso
        }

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