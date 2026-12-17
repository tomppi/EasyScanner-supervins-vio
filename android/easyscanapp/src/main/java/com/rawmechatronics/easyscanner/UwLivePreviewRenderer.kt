package com.rawmechatronics.easyscanner

import android.graphics.Bitmap
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Computes the largest aspect-preserving layout for single-camera or dual-camera (Wide + UW)
 * previews inside the available preview stage, automatically switching between side-by-side
 * (unfolded / wide screens) and top-bottom stacked (folded / tall portrait screens).
 */
object DualPreviewLayout {
    data class FitResult(
        val streamWidth: Int,
        val streamHeight: Int,
        val horizontal: Boolean,
    )

    fun compute(
        availW: Int,
        availH: Int,
        ratioW: Float,
        ratioH: Float,
        dualEnabled: Boolean,
        gapPx: Int = 0,
    ): FitResult {
        val safeW = availW.coerceAtLeast(1)
        val safeH = availH.coerceAtLeast(1)
        val rw = if (ratioW > 0f && ratioW.isFinite()) ratioW else 3f
        val rh = if (ratioH > 0f && ratioH.isFinite()) ratioH else 4f
        if (!dualEnabled) {
            val s = minOf(safeW / rw, safeH / rh)
            return FitResult(
                streamWidth = (rw * s).toInt().coerceAtLeast(1),
                streamHeight = (rh * s).toInt().coerceAtLeast(1),
                horizontal = true,
            )
        }
        val gap = gapPx.coerceAtLeast(0)
        val sHoriz = minOf((safeW - gap).coerceAtLeast(1) / (2f * rw), safeH / rh)
        val sVert = minOf(safeW / rw, (safeH - gap).coerceAtLeast(1) / (2f * rh))
        val horiz = sHoriz >= sVert
        val s = if (horiz) sHoriz else sVert
        return FitResult(
            streamWidth = (rw * s).toInt().coerceAtLeast(1),
            streamHeight = (rh * s).toInt().coerceAtLeast(1),
            horizontal = horiz,
        )
    }
}

/**
 * Lightweight, zero-Camera2-surface live color renderer for the physical Ultrawide (`UW`) YUV420
 * stream already drained by [FrameProcessor.uwImageListener].
 *
 * - Costs 0.0 ms when [enabled] is false (never wakes the worker thread or allocates bitmaps).
 * - Renders full-color BT.601 RGB (so green laser lines and dark shadows are clearly visible) on a
 *   single LITTLE-core-pinned worker thread at ~15 fps, computing real mean luma and dark-pixel
 *   percentage in the same pass.
 */
class UwLivePreviewRenderer(
    private val mainHandler: Handler = Handler(Looper.getMainLooper()),
    private val minIntervalMs: Long = DEFAULT_MIN_INTERVAL_MS,
) {
    data class FrameStats(
        val outWidth: Int,
        val outHeight: Int,
        val meanLuma: Int,
        val darkPct: Int,
        val brightPct: Int,
    ) {
        val isDark: Boolean get() = meanLuma < DARK_MEAN_LUMA
        val isDim: Boolean get() = meanLuma in DARK_MEAN_LUMA until DIM_MEAN_LUMA
        val isOverexposed: Boolean get() = meanLuma >= BRIGHT_MEAN_LUMA || brightPct >= 35
    }

    @Volatile var enabled: Boolean = false
    @Volatile var sensorOrientationDeg: Int = 90
    @Volatile var onFrameRendered: ((Bitmap, FrameStats) -> Unit)? = null

    private val busy = AtomicBoolean(false)
    private val released = AtomicBoolean(false)
    @Volatile private var lastDispatchUptimeMs: Long = 0L

    private var pixScratch = IntArray(0)
    private val bmpRing = arrayOfNulls<Bitmap>(2)
    private var bmpSlot = 0

    private val executorLazy = lazy<ExecutorService> {
        Executors.newSingleThreadExecutor { r ->
            Thread({
                runCatching {
                    if (NativeLib.hasSuperVins) {
                        NativeLib.nativePinCurrentThreadToLittle("es-uw-preview", 6)
                    }
                }
                r.run()
            }, "es-uw-preview").apply {
                isDaemon = true
                priority = Thread.MIN_PRIORITY + 2
            }
        }
    }

    /** Called on `es-uw-drain`; returns immediately if disabled, throttled, or busy. */
    fun submitFrame(uw: StereoLaserTriangulator.UwYuvFrame) {
        if (!enabled || released.get()) return
        val now = SystemClock.uptimeMillis()
        if (now - lastDispatchUptimeMs < minIntervalMs) return
        if (!busy.compareAndSet(false, true)) return
        lastDispatchUptimeMs = now
        val rot = sensorOrientationDeg
        try {
            executorLazy.value.execute {
                try {
                    if (!enabled || released.get()) return@execute
                    val step = chooseStep(uw.width)
                    val (outW, outH) = outputDimensions(uw.width, uw.height, rot, step)
                    if (outW < 8 || outH < 8) return@execute
                    val need = outW * outH
                    if (pixScratch.size != need) {
                        pixScratch = IntArray(need)
                    }
                    val stats = downsampleYuvToArgb(
                        y = uw.y,
                        u = uw.u,
                        v = uw.v,
                        width = uw.width,
                        height = uw.height,
                        yStride = uw.yStride,
                        uvStride = uw.uvStride,
                        uvPixelStride = uw.uvPixelStride,
                        rotationDeg = rot,
                        step = step,
                        outPixels = pixScratch,
                    ) ?: return@execute
                    val slot = bmpSlot
                    var bmp = bmpRing[slot]
                    if (bmp == null || bmp.isRecycled || bmp.width != stats.outWidth || bmp.height != stats.outHeight) {
                        bmp = Bitmap.createBitmap(stats.outWidth, stats.outHeight, Bitmap.Config.ARGB_8888)
                        bmpRing[slot] = bmp
                    }
                    bmp.setPixels(pixScratch, 0, stats.outWidth, 0, 0, stats.outWidth, stats.outHeight)
                    bmpSlot = 1 - slot
                    val deliveredBmp = bmp
                    mainHandler.post {
                        if (enabled && !released.get() && !deliveredBmp.isRecycled) {
                            onFrameRendered?.invoke(deliveredBmp, stats)
                        }
                    }
                } catch (_: Throwable) {
                    // Best-effort preview only; never disturb VIO or laser threads.
                } finally {
                    busy.set(false)
                }
            }
        } catch (_: Throwable) {
            busy.set(false)
        }
    }

    fun release() {
        enabled = false
        released.set(true)
        onFrameRendered = null
        if (executorLazy.isInitialized()) {
            executorLazy.value.shutdownNow()
        }
    }

    companion object {
        const val DEFAULT_MIN_INTERVAL_MS = 66L
        const val DARK_PIXEL_LUMA = 28
        const val BRIGHT_PIXEL_LUMA = 240
        const val DARK_MEAN_LUMA = 35
        const val DIM_MEAN_LUMA = 58
        const val BRIGHT_MEAN_LUMA = 215

        fun chooseStep(width: Int): Int = when {
            width >= 1600 -> 4
            width >= 800 -> 2
            else -> 1
        }

        fun outputDimensions(width: Int, height: Int, rotationDeg: Int, step: Int): Pair<Int, Int> {
            val s = step.coerceAtLeast(1)
            val sw = width / s
            val sh = height / s
            val rot = ((rotationDeg % 360) + 360) % 360
            return if (rot % 180 == 0) sw to sh else sh to sw
        }

        /**
         * Downsamples and rotates a YUV_420_888 frame into packed ARGB_8888 pixels while
         * simultaneously accumulating brightness statistics (mean luma, % dark, % saturated).
         */
        fun downsampleYuvToArgb(
            y: ByteArray,
            u: ByteArray,
            v: ByteArray,
            width: Int,
            height: Int,
            yStride: Int,
            uvStride: Int,
            uvPixelStride: Int,
            rotationDeg: Int,
            step: Int,
            outPixels: IntArray,
        ): FrameStats? {
            if (width < 8 || height < 8 || yStride < width) return null
            val s = step.coerceAtLeast(1)
            val sw = width / s
            val sh = height / s
            if (sw < 2 || sh < 2) return null
            val maxSrcY = (sh - 1) * s
            val maxSrcX = (sw - 1) * s
            if (y.size <= maxSrcY * yStride + maxSrcX) return null

            val rot = ((rotationDeg % 360) + 360) % 360
            val bw = if (rot % 180 == 0) sw else sh
            val bh = if (rot % 180 == 0) sh else sw
            val total = bw * bh
            if (outPixels.size < total) return null

            val maxUvOff = (maxSrcY shr 1) * uvStride + (maxSrcX shr 1) * uvPixelStride
            val hasColor = uvStride > 0 && uvPixelStride > 0 && u.size > maxUvOff && v.size > maxUvOff

            var lumaSum = 0L
            var darkCount = 0
            var brightCount = 0

            for (yIdx in 0 until sh) {
                val srcY = yIdx * s
                val yRowOff = srcY * yStride
                val uvRowOff = (srcY shr 1) * uvStride
                for (xIdx in 0 until sw) {
                    val srcX = xIdx * s
                    val yVal = y[yRowOff + srcX].toInt() and 0xFF
                    lumaSum += yVal
                    if (yVal < DARK_PIXEL_LUMA) darkCount++
                    else if (yVal > BRIGHT_PIXEL_LUMA) brightCount++

                    val argb = if (hasColor) {
                        val uvOff = uvRowOff + (srcX shr 1) * uvPixelStride
                        val cb = (u[uvOff].toInt() and 0xFF) - 128
                        val cr = (v[uvOff].toInt() and 0xFF) - 128
                        val r = (yVal + ((359 * cr) shr 8)).coerceIn(0, 255)
                        val g = (yVal - ((88 * cb + 183 * cr) shr 8)).coerceIn(0, 255)
                        val b = (yVal + ((454 * cb) shr 8)).coerceIn(0, 255)
                        (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                    } else {
                        (0xFF shl 24) or (yVal shl 16) or (yVal shl 8) or yVal
                    }

                    val dstIdx = when (rot) {
                        90 -> xIdx * bw + ((sh - 1) - yIdx)
                        180 -> ((sh - 1) - yIdx) * bw + ((sw - 1) - xIdx)
                        270 -> ((sw - 1) - xIdx) * bw + yIdx
                        else -> yIdx * bw + xIdx
                    }
                    outPixels[dstIdx] = argb
                }
            }

            return FrameStats(
                outWidth = bw,
                outHeight = bh,
                meanLuma = (lumaSum / total).toInt(),
                darkPct = (darkCount * 100) / total,
                brightPct = (brightCount * 100) / total,
            )
        }
    }
}
