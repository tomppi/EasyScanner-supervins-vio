package com.rawmechatronics.easyscanner

import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Splat Capture v2 sharpness scoring, physical pixel-smear estimation, and 60 Hz "Lucky-Frame"
 * burst selection.
 *
 * Why Lucky-Frame burst capture matters for 3D Gaussian Splatting:
 * - Wide YUV already streams at 60 Hz (e.g. `1920x1440`) with `OIS_OFF`, `DISTORTION_OFF`,
 *   `EDGE_OFF`, `NOISE_REDUCTION_OFF`, and exact per-frame `TotalCaptureResult` timestamps.
 * - Picking the sharpest frame across a short ~100 ms (6-frame) window rejects handheld
 *   micro-jitter and rolling-shutter wobble without rebuilding the Camera2 session or triggering
 *   vendor multi-frame HDR shifts (`TEMPLATE_STILL_CAPTURE`).
 */
object SplatLuckyFrameSelector {

    /**
     * Estimates physical image-plane motion smear (in pixels) accumulated during exposure:
     *   `smear_px = (linearSpeed / sceneDepth + angularSpeedRad) * focalPx * exposureSec`.
     *
     * Returns `Double.NaN` if [exposureNs] <= 0 or both speed inputs are non-finite.
     */
    fun computePixelSmearPx(
        speedMS: Double,
        omegaDegS: Double,
        exposureNs: Long,
        focalPx: Double,
        sceneDepthM: Double = 0.50,
    ): Double {
        if (exposureNs <= 0L || !focalPx.isFinite() || focalPx <= 1.0) return Double.NaN
        val hasLin = speedMS.isFinite() && speedMS >= 0.0
        val hasRot = omegaDegS.isFinite() && omegaDegS >= 0.0
        if (!hasLin && !hasRot) return Double.NaN
        val expSec = exposureNs * 1e-9
        val depthM = if (sceneDepthM.isFinite() && sceneDepthM > 0.05) sceneDepthM.coerceIn(0.10, 10.0) else 0.50
        val linRadS = if (hasLin) speedMS / depthM else 0.0
        val rotRadS = if (hasRot) Math.toRadians(omegaDegS) else 0.0
        return (linRadS + rotRadS) * focalPx * expSec
    }

    /**
     * Fast strided central-ROI Laplacian/gradient focus sharpness score on a luma `ByteArray`.
     * Resolution-independent (mean squared 2nd-difference energy over the central 70% ROI).
     */
    fun computeYPlaneSharpness(
        yBytes: ByteArray,
        width: Int,
        height: Int,
        rowStride: Int = width,
        step: Int = 4,
    ): Float {
        if (width < 16 || height < 16 || rowStride < width) return 0f
        if (yBytes.size < (height - 1) * rowStride + width) return 0f
        val s = step.coerceAtLeast(1)
        val x0 = max(s, (width * 0.15f).toInt())
        val x1 = min(width - 1 - s, (width * 0.85f).toInt())
        val y0 = max(s, (height * 0.15f).toInt())
        val y1 = min(height - 1 - s, (height * 0.85f).toInt())
        if (x1 <= x0 || y1 <= y0) return 0f

        var sum = 0.0
        var count = 0
        var y = y0
        while (y < y1) {
            val row = y * rowStride
            val rowUp = (y - s) * rowStride
            val rowDn = (y + s) * rowStride
            var x = x0
            while (x < x1) {
                val c = yBytes[row + x].toInt() and 0xFF
                val l = yBytes[row + x - s].toInt() and 0xFF
                val r = yBytes[row + x + s].toInt() and 0xFF
                val u = yBytes[rowUp + x].toInt() and 0xFF
                val d = yBytes[rowDn + x].toInt() and 0xFF
                // Laplacian energy emphasizes crisp fine texture and high-frequency edges.
                val lap = 4 * c - l - r - u - d
                sum += (lap * lap).toDouble()
                count++
                x += s
            }
            y += s
        }
        return if (count > 0) (sum / count).toFloat() else 0f
    }

    /** Zero-copy strided central-ROI focus sharpness score directly on a Camera2 Y `ByteBuffer`. */
    fun computeYBufferSharpness(
        yBuf: ByteBuffer,
        width: Int,
        height: Int,
        rowStride: Int,
        step: Int = 4,
    ): Float {
        if (width < 16 || height < 16 || rowStride < width) return 0f
        val needed = (height - 1) * rowStride + width
        if (yBuf.limit() < needed) return 0f
        val s = step.coerceAtLeast(1)
        val x0 = max(s, (width * 0.15f).toInt())
        val x1 = min(width - 1 - s, (width * 0.85f).toInt())
        val y0 = max(s, (height * 0.15f).toInt())
        val y1 = min(height - 1 - s, (height * 0.85f).toInt())
        if (x1 <= x0 || y1 <= y0) return 0f

        var sum = 0.0
        var count = 0
        var y = y0
        while (y < y1) {
            val row = y * rowStride
            val rowUp = (y - s) * rowStride
            val rowDn = (y + s) * rowStride
            var x = x0
            while (x < x1) {
                val c = yBuf.get(row + x).toInt() and 0xFF
                val l = yBuf.get(row + x - s).toInt() and 0xFF
                val r = yBuf.get(row + x + s).toInt() and 0xFF
                val u = yBuf.get(rowUp + x).toInt() and 0xFF
                val d = yBuf.get(rowDn + x).toInt() and 0xFF
                val lap = 4 * c - l - r - u - d
                sum += (lap * lap).toDouble()
                count++
                x += s
            }
            y += s
        }
        return if (count > 0) (sum / count).toFloat() else 0f
    }

    /**
     * Computes a fast focus-sharpness score on an encoded JPEG still by decoding a 1/4-scale
     * thumbnail (`BitmapFactory` `inSampleSize = 4`) off the camera thread (~3 ms on `es-still`).
     * Returns `Float.NaN` if the JPEG cannot be decoded (e.g. unit-test synthetic stub bytes).
     */
    fun computeJpegSharpness(jpegBytes: ByteArray): Float {
        if (jpegBytes.size < 64) return Float.NaN
        val opts = BitmapFactory.Options().apply {
            inSampleSize = 4
            inPreferredConfig = android.graphics.Bitmap.Config.RGB_565
        }
        val bmp = try {
            BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size, opts)
        } catch (_: Throwable) {
            null
        } ?: return Float.NaN
        try {
            val w = bmp.width
            val h = bmp.height
            if (w < 16 || h < 16) return Float.NaN
            val pixels = IntArray(w * h)
            bmp.getPixels(pixels, 0, w, 0, 0, w, h)
            val luma = ByteArray(w * h)
            for (i in pixels.indices) {
                val p = pixels[i]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                luma[i] = ((77 * r + 150 * g + 29 * b) shr 8).toByte()
            }
            return computeYPlaneSharpness(luma, w, h, w, step = 1)
        } finally {
            bmp.recycle()
        }
    }

    /**
     * Copies a Camera2 `YUV_420_888` [Image] into an NV21 byte buffer (`Y` followed by interleaved `VU`)
     * suitable for Android's [YuvImage.compressToJpeg], reusing [scratch] when large enough.
     */
    fun copyYuv420ToNv21(img: Image, scratch: ByteArray?): ByteArray {
        val w = img.width
        val h = img.height
        val ySize = w * h
        val uvSize = (w * h) / 2
        val total = ySize + uvSize
        val out = if (scratch != null && scratch.size == total) scratch else ByteArray(total)

        val yPlane = img.planes[0]
        val uPlane = img.planes[1]
        val vPlane = img.planes[2]
        val yBuf = yPlane.buffer.duplicate().also { it.rewind() }
        val uBuf = uPlane.buffer.duplicate().also { it.rewind() }
        val vBuf = vPlane.buffer.duplicate().also { it.rewind() }

        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        if (yPixStride == 1 && yRowStride == w) {
            yBuf.get(out, 0, ySize)
        } else if (yPixStride == 1) {
            for (row in 0 until h) {
                yBuf.position(row * yRowStride)
                yBuf.get(out, row * w, w)
            }
        } else {
            var dst = 0
            for (row in 0 until h) {
                val base = row * yRowStride
                for (col in 0 until w) {
                    out[dst++] = yBuf.get(base + col * yPixStride)
                }
            }
        }

        val uvH = h / 2
        val uvW = w / 2
        val vRowStride = vPlane.rowStride
        val vPixStride = vPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixStride = uPlane.pixelStride

        // Fast path: standard Android/Qualcomm semi-planar NV21 layout where V buffer already holds
        // interleaved VU bytes (pixelStride == 2, rowStride == w, U sits 1 byte after V).
        var dst = ySize
        for (row in 0 until uvH) {
            val vBase = row * vRowStride
            val uBase = row * uRowStride
            for (col in 0 until uvW) {
                out[dst++] = vBuf.get(vBase + col * vPixStride)
                out[dst++] = uBuf.get(uBase + col * uPixStride)
            }
        }
        return out
    }

    /** Encodes an NV21 buffer to a JPEG byte array at [quality] (default 95). */
    fun encodeNv21ToJpeg(nv21: ByteArray, width: Int, height: Int, quality: Int = 95): ByteArray {
        val baos = ByteArrayOutputStream(width * height / 4)
        val yuv = YuvImage(nv21, ImageFormat.NV21, width, height, null)
        yuv.compressToJpeg(Rect(0, 0, width, height), quality.coerceIn(70, 100), baos)
        return baos.toByteArray()
    }
}

/**
 * Stateful, allocation-free 60 Hz "Lucky-Frame" burst accumulator.
 *
 * Armed when [SplatCaptureSession.shouldAutoCapture] or manual Snap triggers in Lucky-60Hz mode,
 * scores incoming live Wide YUV frames over a short window (~100 ms / 6 frames), retains ONLY
 * the sharpest frame in a reusable NV21 buffer, and emits it once the burst window finishes.
 */
class SplatLuckyBurst {
    data class SelectedFrame(
        val nv21: ByteArray,
        val width: Int,
        val height: Int,
        val timestampNs: Long,
        val pose16: DoubleArray?,
        val omegaCam: FloatArray?,
        val focusDiopters: Float,
        val exposureNs: Long,
        val iso: Int,
        val rollingShutterSkewNs: Long,
        val aeLocked: Boolean,
        val sharpness: Float,
        val pixelSmearPx: Float,
        val isManual: Boolean,
    )

    private val lock = Any()
    @Volatile var armed: Boolean = false
        private set
    private var isManual: Boolean = false
    private var startedAtMs: Long = 0L
    private var maxFrames: Int = DEFAULT_BURST_FRAMES
    private var maxWindowMs: Long = DEFAULT_BURST_WINDOW_MS
    private var framesSeen: Int = 0
    private var bestSharpness: Float = -1f
    private var bestNv21: ByteArray? = null
    private var bestWidth: Int = 0
    private var bestHeight: Int = 0
    private var bestTimestampNs: Long = 0L
    private var bestPose16: DoubleArray? = null
    private var bestOmegaCam: FloatArray? = null
    private var bestFocusDiopters: Float = Float.NaN
    private var bestExposureNs: Long = 0L
    private var bestIso: Int = 0
    private var bestSkewNs: Long = 0L
    private var bestAeLocked: Boolean = false
    private var bestSmearPx: Float = Float.NaN

    /** Arms a new burst window. Returns false if a burst is already active. */
    fun arm(
        nowMs: Long,
        manual: Boolean = false,
        burstFrames: Int = if (manual) MANUAL_BURST_FRAMES else DEFAULT_BURST_FRAMES,
        windowMs: Long = if (manual) MANUAL_BURST_WINDOW_MS else DEFAULT_BURST_WINDOW_MS,
    ): Boolean = synchronized(lock) {
        if (armed) return false
        armed = true
        isManual = manual
        startedAtMs = nowMs
        maxFrames = burstFrames.coerceIn(1, 12)
        maxWindowMs = windowMs.coerceIn(25L, 250L)
        framesSeen = 0
        bestSharpness = -1f
        bestWidth = 0
        bestHeight = 0
        bestTimestampNs = 0L
        bestPose16 = null
        bestOmegaCam = null
        bestFocusDiopters = Float.NaN
        bestExposureNs = 0L
        bestIso = 0
        bestSkewNs = 0L
        bestAeLocked = false
        bestSmearPx = Float.NaN
        true
    }

    fun cancel() = synchronized(lock) {
        armed = false
        bestSharpness = -1f
    }

    /**
     * Offers one live 60 Hz Wide [Image] to the active burst.
     * Returns the winning [SelectedFrame] when the burst finishes, or `null` while still collecting.
     */
    fun offerImage(
        nowMs: Long,
        img: Image,
        pose16: DoubleArray?,
        omegaCam: FloatArray?,
        focusDiopters: Float,
        exposureNs: Long,
        iso: Int,
        rollingShutterSkewNs: Long,
        aeLocked: Boolean,
        pixelSmearPx: Double,
        focusSettled: Boolean,
        maxSmearPx: Double = DEFAULT_MAX_SMEAR_PX,
    ): SelectedFrame? = synchronized(lock) {
        if (!armed) return null
        framesSeen++
        val elapsedMs = (nowMs - startedAtMs).coerceAtLeast(0L)
        val expiring = framesSeen >= maxFrames || elapsedMs >= maxWindowMs

        // Prefer frames with settled AF and low pixel smear; on the final frame of a manual snap
        // (or if nothing qualified yet at expiry), still accept so manual shots never silently vanish.
        val smearOk = !pixelSmearPx.isFinite() || pixelSmearPx <= maxSmearPx
        val eligible = (focusSettled && smearOk) || (isManual && expiring && bestSharpness < 0f)
        if (eligible) {
            val yPlane = img.planes[0]
            val sharp = SplatLuckyFrameSelector.computeYBufferSharpness(
                yPlane.buffer, img.width, img.height, yPlane.rowStride, step = 4,
            )
            // Small penalty for higher smear so tie-breaks strongly prefer crisper motion-free frames.
            val smearPenalty = if (pixelSmearPx.isFinite() && pixelSmearPx > 0.3) {
                (1.0 / (1.0 + 0.25 * pixelSmearPx)).toFloat()
            } else 1f
            val score = sharp * smearPenalty
            if (score > bestSharpness) {
                bestSharpness = score
                bestNv21 = SplatLuckyFrameSelector.copyYuv420ToNv21(img, bestNv21)
                bestWidth = img.width
                bestHeight = img.height
                bestTimestampNs = img.timestamp
                bestPose16 = pose16?.takeIf { it.size == 16 }?.copyOf()
                bestOmegaCam = omegaCam?.takeIf { it.size == 3 && it.all(Float::isFinite) }?.copyOf()
                bestFocusDiopters = focusDiopters
                bestExposureNs = exposureNs
                bestIso = iso
                bestSkewNs = rollingShutterSkewNs
                bestAeLocked = aeLocked
                bestSmearPx = if (pixelSmearPx.isFinite()) pixelSmearPx.toFloat() else Float.NaN
            }
        }

        if (!expiring) return null

        armed = false
        val buf = bestNv21
        if (bestSharpness < 0f || buf == null || bestWidth <= 0 || bestHeight <= 0) {
            return null
        }
        // Hand an owned copy to the async JPEG encoder so the reusable scratch stays zero-alloc.
        return SelectedFrame(
            nv21 = buf.copyOf(),
            width = bestWidth,
            height = bestHeight,
            timestampNs = bestTimestampNs,
            pose16 = bestPose16,
            omegaCam = bestOmegaCam,
            focusDiopters = bestFocusDiopters,
            exposureNs = bestExposureNs,
            iso = bestIso,
            rollingShutterSkewNs = bestSkewNs,
            aeLocked = bestAeLocked,
            sharpness = bestSharpness,
            pixelSmearPx = bestSmearPx,
            isManual = isManual,
        )
    }

    /**
     * Pure JVM-testable selection helper (scores a list of `(sharpness, smearPx, focusSettled)`
     * candidates and returns the winning index or `-1` if none qualify).
     */
    companion object {
        const val DEFAULT_BURST_FRAMES = 6
        const val DEFAULT_BURST_WINDOW_MS = 110L
        const val MANUAL_BURST_FRAMES = 3
        const val MANUAL_BURST_WINDOW_MS = 55L
        const val DEFAULT_MAX_SMEAR_PX = 1.5

        fun pickBestIndex(
            sharpness: FloatArray,
            smearPx: DoubleArray,
            focusSettled: BooleanArray,
            maxSmearPx: Double = DEFAULT_MAX_SMEAR_PX,
        ): Int {
            var bestIdx = -1
            var bestScore = -1f
            val n = minOf(sharpness.size, smearPx.size, focusSettled.size)
            for (i in 0 until n) {
                if (!focusSettled[i]) continue
                val sm = smearPx[i]
                if (sm.isFinite() && sm > maxSmearPx) continue
                val sh = sharpness[i]
                if (!sh.isFinite() || sh < 0f) continue
                val penalty = if (sm.isFinite() && sm > 0.3) (1.0 / (1.0 + 0.25 * sm)).toFloat() else 1f
                val sc = sh * penalty
                if (sc > bestScore) {
                    bestScore = sc
                    bestIdx = i
                }
            }
            return bestIdx
        }
    }
}
