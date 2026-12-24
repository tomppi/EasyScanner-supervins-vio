package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.Image
import android.util.Log
import java.io.File
import java.nio.ByteBuffer

/**
 * JNI bridge to `liblasercnntflite.so` — executes full-resolution `960x720` `laser_stripe_seg.tflite`
 * (4-level compact U-Net) on Qualcomm Hexagon HTP FP16 NPU (HMX parallel MAC array) with Adreno
 * QNN-GPU-FP16 and CPU-4T fallbacks during offline post-processing (after VIO stops).
 *
 * Also exposes a fast native YUV_420_888 -> NV21 copier/downsampler (`< 0.3 ms` for 1:1 960x720)
 * so `TrackerRecorder` can record full-resolution laser frames at 60 FPS without dropping frames.
 */
object LaserCnnNpu {
    private const val TAG = "LaserCnnNpu"
    const val MODEL_ASSET = "laser_stripe_seg.tflite"
    const val CNN_W = 960
    const val CNN_H = 720
    const val CNN_PIXELS = CNN_W * CNN_H

    val available: Boolean = runCatching {
        System.loadLibrary("lasercnntflite")
        true
    }.onFailure {
        Log.w(TAG, "liblasercnntflite unavailable: ${it.message}")
    }.getOrDefault(false)

    @Volatile
    private var initialized = false

    @Volatile
    private var hwAccelerated = false

    @Volatile
    private var warmingUp = false

    @Volatile
    private var cachedBackend: String = "OFF"

    @JvmStatic
    private external fun nativeInit(libDir: String, modelPath: String): Boolean

    @JvmStatic
    private external fun nativeBackend(): String

    @JvmStatic
    private external fun nativeIsHardwareAccelerated(): Boolean

    @JvmStatic
    private external fun nativeSegmentArgb(
        argb: IntArray,
        srcW: Int,
        srcH: Int,
        isGreen: Boolean,
        outProb: FloatArray,
        outExcess: FloatArray,
    ): Double

    @JvmStatic
    private external fun nativeSegmentYuv(
        yBuf: ByteBuffer,
        uBuf: ByteBuffer,
        vBuf: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixStride: Int,
        srcW: Int,
        srcH: Int,
        isGreen: Boolean,
        outProb: FloatArray,
        outExcess: FloatArray,
        outRoi5: IntArray?,
    ): Double

    @JvmStatic
    private external fun nativeDownsampleYuvToNv21(
        yBuf: ByteBuffer,
        uBuf: ByteBuffer,
        vBuf: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixStride: Int,
        srcW: Int,
        srcH: Int,
        dstW: Int,
        dstH: Int,
        outNv21: ByteArray,
    ): Boolean

    @JvmStatic
    private external fun nativeClose()

    /** Extract the bundled `.tflite` asset (refreshing automatically if asset size changed) and init NPU. */
    @Synchronized
    fun ensureReady(ctx: Context): Boolean {
        if (!available) return false
        if (initialized) return true
        val modelFile = extractModelAsset(ctx) ?: return false
        val libDir = ctx.applicationInfo.nativeLibraryDir ?: ""
        val ok = runCatching { nativeInit(libDir, modelFile.absolutePath) }.getOrDefault(false)
        initialized = ok
        hwAccelerated = ok && runCatching { nativeIsHardwareAccelerated() }.getOrDefault(false)
        cachedBackend = if (ok) runCatching { nativeBackend() }.getOrDefault("OFF") else "OFF"
        if (ok) {
            Log.i(TAG, "LaserCnnNpu initialized on backend=$cachedBackend hwAccel=$hwAccelerated")
        } else {
            Log.w(TAG, "LaserCnnNpu init failed for ${modelFile.absolutePath}")
        }
        return ok
    }

    /** Non-blocking background warm-up so live NPU detection activates cleanly without blocking camera open. */
    fun warmUpAsync(ctx: Context) {
        if (!available || initialized || warmingUp) return
        warmingUp = true
        val appCtx = ctx.applicationContext
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLaserPrime("es-laser-cnn-init", 4)
                }
            }
            try {
                ensureReady(appCtx)
            } finally {
                warmingUp = false
            }
        }, "es-laser-cnn-init").start()
    }

    /** True only when QNN-HTP / QNN-GPU hardware acceleration is loaded (never runs slow CPU fallback live at 60 Hz). */
    fun isLiveHardwareReady(): Boolean = available && initialized && hwAccelerated

    /** Direct init from an explicit model path (used by instrumentation/ADB benchmarks). */
    @Synchronized
    fun ensureReady(libDir: String, modelFile: File): Boolean {
        if (!available || !modelFile.isFile) return false
        val ok = runCatching { nativeInit(libDir, modelFile.absolutePath) }.getOrDefault(false)
        initialized = ok
        hwAccelerated = ok && runCatching { nativeIsHardwareAccelerated() }.getOrDefault(false)
        cachedBackend = if (ok) runCatching { nativeBackend() }.getOrDefault("OFF") else "OFF"
        return ok
    }

    fun backend(): String {
        if (!available || !initialized) return "OFF"
        val cur = runCatching { nativeBackend() }.getOrDefault(cachedBackend)
        cachedBackend = cur
        return cur
    }

    /**
     * Zero-copy live segmentation straight from Camera2 `YUV_420_888` DirectByteBuffers on the
     * Hexagon HTP NPU (~4.5 ms on Fold5). Returns inference wall-clock time in ms, or `< 0.0` on error.
     */
    fun segmentYuv(
        yBuf: ByteBuffer,
        uBuf: ByteBuffer,
        vBuf: ByteBuffer,
        yRowStride: Int,
        uvRowStride: Int,
        uvPixStride: Int,
        srcW: Int,
        srcH: Int,
        isGreen: Boolean,
        outProb: FloatArray,
        outExcess: FloatArray,
        outRoi5: IntArray? = null,
    ): Double {
        if (!available || !initialized || !yBuf.isDirect || !uBuf.isDirect || !vBuf.isDirect) return -1.0
        val ms = nativeSegmentYuv(
            yBuf, uBuf, vBuf, yRowStride, uvRowStride, uvPixStride,
            srcW, srcH, isGreen, outProb, outExcess, outRoi5,
        )
        // Re-check hwAccelerated only if latency spikes (> 20 ms), catching any HTP->CPU fallback immediately.
        if (ms > 20.0 && hwAccelerated && !runCatching { nativeIsHardwareAccelerated() }.getOrDefault(true)) {
            hwAccelerated = false
            cachedBackend = runCatching { nativeBackend() }.getOrDefault("CPU-4T")
        }
        return ms
    }

    /**
     * Segment one recorded laser JPEG on Hexagon HTP NPU into reusable `[CNN_PIXELS]` output arrays.
     * Returns inference wall-clock time in ms, or `< 0.0` on error.
     */
    fun segmentJpegFile(
        jpegFile: File,
        isGreen: Boolean,
        outProb: FloatArray,
        outExcess: FloatArray,
        reusableArgb: IntArray? = null,
    ): Double {
        if (!available || !initialized || !jpegFile.isFile) return -1.0
        val opts = BitmapFactory.Options().apply {
            inPreferredConfig = Bitmap.Config.ARGB_8888
            inScaled = false
        }
        val bmp = BitmapFactory.decodeFile(jpegFile.absolutePath, opts) ?: return -2.0
        try {
            val w = bmp.width
            val h = bmp.height
            if (w <= 0 || h <= 0) return -3.0
            val argb = if (reusableArgb != null && reusableArgb.size >= w * h) reusableArgb else IntArray(w * h)
            bmp.getPixels(argb, 0, w, 0, 0, w, h)
            return nativeSegmentArgb(argb, w, h, isGreen, outProb, outExcess)
        } finally {
            bmp.recycle()
        }
    }

    /** Segment an in-memory ARGB_8888 pixel array directly on NPU. */
    fun segmentArgb(
        argb: IntArray,
        w: Int,
        h: Int,
        isGreen: Boolean,
        outProb: FloatArray,
        outExcess: FloatArray,
    ): Double {
        if (!available || !initialized) return -1.0
        return nativeSegmentArgb(argb, w, h, isGreen, outProb, outExcess)
    }

    /**
     * Full-coverage area-box downsample of a Camera2 `YUV_420_888` Image into a compact `dstW x dstH`
     * NV21 buffer (`384x288` by default). Uses native C++ direct buffer access (<0.4 ms on Fold5),
     * with a pure-Kotlin fallback if direct buffers are unavailable.
     */
    fun downsampleImageToNv21(img: Image, dstW: Int = CNN_W, dstH: Int = CNN_H): ByteArray {
        val out = ByteArray(dstW * dstH + dstW * dstH / 2)
        val planes = img.planes
        val y = planes[0]
        val u = planes[1]
        val v = planes[2]
        val srcW = img.width
        val srcH = img.height

        if (available && y.buffer.isDirect && u.buffer.isDirect && v.buffer.isDirect) {
            val ok = runCatching {
                nativeDownsampleYuvToNv21(
                    y.buffer, u.buffer, v.buffer,
                    y.rowStride, u.rowStride, u.pixelStride,
                    srcW, srcH, dstW, dstH, out,
                )
            }.getOrDefault(false)
            if (ok) return out
        }

        // Pure-Kotlin area-box fallback (guaranteed thin-stripe coverage even without JNI).
        val yBuf = y.buffer
        val uBuf = u.buffer
        val vBuf = v.buffer
        val yStride = y.rowStride
        val uvStride = u.rowStride
        val uvPixStride = u.pixelStride
        val yCap = yBuf.capacity()
        val uvCap = minOf(uBuf.capacity(), vBuf.capacity())

        for (dy in 0 until dstH) {
            val sy0 = (dy * srcH) / dstH
            val sy1 = minOf(srcH, maxOf(sy0 + 1, ((dy + 1) * srcH) / dstH))
            val dstRow = dy * dstW
            for (dx in 0 until dstW) {
                val sx0 = (dx * srcW) / dstW
                val sx1 = minOf(srcW, maxOf(sx0 + 1, ((dx + 1) * srcW) / dstW))
                var sum = 0
                var cnt = 0
                for (sy in sy0 until sy1) {
                    val ro = sy * yStride
                    if (ro + sx1 > yCap) continue
                    for (sx in sx0 until sx1) {
                        sum += yBuf.get(ro + sx).toInt() and 0xFF
                        cnt++
                    }
                }
                out[dstRow + dx] = if (cnt > 0) ((sum + (cnt shr 1)) / cnt).toByte() else 0
            }
        }
        val srcCw = srcW / 2
        val srcCh = srcH / 2
        val dstCw = dstW / 2
        val dstCh = dstH / 2
        val vuBase = dstW * dstH
        for (dy in 0 until dstCh) {
            val sy0 = (dy * srcCh) / dstCh
            val sy1 = minOf(srcCh, maxOf(sy0 + 1, ((dy + 1) * srcCh) / dstCh))
            val dstRow = vuBase + dy * dstW
            for (dx in 0 until dstCw) {
                val sx0 = (dx * srcCw) / dstCw
                val sx1 = minOf(srcCw, maxOf(sx0 + 1, ((dx + 1) * srcCw) / dstCw))
                var sumU = 0
                var sumV = 0
                var cnt = 0
                for (sy in sy0 until sy1) {
                    val ro = sy * uvStride
                    for (sx in sx0 until sx1) {
                        val idx = ro + sx * uvPixStride
                        if (idx >= uvCap) continue
                        sumU += uBuf.get(idx).toInt() and 0xFF
                        sumV += vBuf.get(idx).toInt() and 0xFF
                        cnt++
                    }
                }
                if (cnt > 0) {
                    out[dstRow + dx * 2] = ((sumV + (cnt shr 1)) / cnt).toByte()
                    out[dstRow + dx * 2 + 1] = ((sumU + (cnt shr 1)) / cnt).toByte()
                } else {
                    out[dstRow + dx * 2] = 128.toByte()
                    out[dstRow + dx * 2 + 1] = 128.toByte()
                }
            }
        }
        return out
    }

    fun close() {
        if (available && initialized) {
            runCatching { nativeClose() }
            initialized = false
            hwAccelerated = false
            cachedBackend = "OFF"
        }
    }

    /**
     * On-device full-resolution QNN verification benchmark: synthesizes a challenging 960x720 test
     * frame (continuous red laser stripe across a matte-black band + brighter overlapping specular
     * bounce), runs warm-up + 10 timed inferences on the active delegate, and reports backend,
     * average latency (ms/frame), and probability separation.
     */
    fun runSelfTest(ctx: Context): String {
        if (!ensureReady(ctx)) return "LaserCNN unavailable (native=$available)"
        val w = CNN_W
        val h = CNN_H
        val scale = w.toDouble() / 384.0
        val argb = IntArray(w * h)
        val darkY0 = (100 * scale).toInt()
        val darkY1 = (185 * scale).toInt()
        val bncY0 = (90 * scale).toInt()
        val bncY1 = (190 * scale).toInt()
        val primX = 150.0 * scale
        val bncX = 225.0 * scale
        val primSig = 1.0 * scale
        val bncSig = 1.8 * scale
        for (y in 0 until h) {
            val isDarkBand = y in darkY0..darkY1
            val bg = if (isDarkBand) 15.0 else 170.0
            val alb = if (isDarkBand) 0.14 else 1.35
            for (x in 0 until w) {
                val dp = (x - primX) / primSig
                val prim = 180.0 * alb * kotlin.math.exp(-0.5 * dp * dp)
                val db = (x - bncX) / bncSig
                val bounce = if (y in bncY0..bncY1) 260.0 * kotlin.math.exp(-0.5 * db * db) else 0.0
                val r = (bg + prim + bounce).toInt().coerceIn(0, 255)
                val g = (bg + 0.15 * (prim + bounce)).toInt().coerceIn(0, 255)
                val b = (bg + 0.15 * (prim + bounce)).toInt().coerceIn(0, 255)
                argb[y * w + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        val prob = FloatArray(CNN_PIXELS)
        val excess = FloatArray(CNN_PIXELS)
        // Warm-up run
        val warmMs = segmentArgb(argb, w, h, false, prob, excess)
        val be = backend()
        if (warmMs < 0.0) return "LaserCNN invoke failed ($warmMs) on $be"
        val runs = 10
        var sumMs = 0.0
        for (i in 0 until runs) {
            val ms = segmentArgb(argb, w, h, false, prob, excess)
            if (ms > 0.0) sumMs += ms
        }
        val avgMs = sumMs / runs
        LaserCnnPostProcessor.suppressSecondaryProbRidges(prob, w, h)
        var primSum = 0.0; var primN = 0
        var darkSum = 0.0; var darkN = 0
        var bounceSum = 0.0; var bounceN = 0
        val yLo = (30 * scale).toInt()
        val yHi = (255 * scale).toInt()
        val dLo = (110 * scale).toInt()
        val dHi = (175 * scale).toInt()
        val bLo = (100 * scale).toInt()
        val bHi = (180 * scale).toInt()
        val px0 = (primX - 3.5 * scale).toInt().coerceAtLeast(0)
        val px1 = (primX + 3.5 * scale).toInt().coerceAtMost(w - 1)
        val bx0 = (bncX - 4.0 * scale).toInt().coerceAtLeast(0)
        val bx1 = (bncX + 4.0 * scale).toInt().coerceAtMost(w - 1)
        for (y in yLo..yHi) {
            var mp = 0f
            for (x in px0..px1) mp = maxOf(mp, prob[y * w + x])
            if (y in dLo..dHi) { darkSum += mp; darkN++ } else { primSum += mp; primN++ }
            if (y in bLo..bHi) {
                var mb = 0f
                for (x in bx0..bx1) mb = maxOf(mb, prob[y * w + x])
                bounceSum += mb; bounceN++
            }
        }
        val summary = String.format(
            java.util.Locale.US,
            "%s (%dx%d): %.2f ms/frame · stripe=%.2f · dark=%.2f · bounce=%.2f",
            backend(),
            w,
            h,
            avgMs,
            if (primN > 0) primSum / primN else 0.0,
            if (darkN > 0) darkSum / darkN else 0.0,
            if (bounceN > 0) bounceSum / bounceN else 0.0,
        )
        Log.i(TAG, "LASER_CNN_SELFTEST $summary")
        return summary
    }

    private fun extractModelAsset(ctx: Context): File? {
        val dst = File(ctx.filesDir, MODEL_ASSET)
        val tmp = File(ctx.filesDir, "$MODEL_ASSET.tmp")
        return runCatching {
            val assetBytes = ctx.assets.open(MODEL_ASSET).use { it.readBytes() }
            if (dst.isFile && dst.length() == assetBytes.size.toLong()) {
                // Fast check: verify first/last 64 bytes match so retrained models always overwrite.
                val existing = dst.readBytes()
                if (existing.contentEquals(assetBytes)) return dst
            }
            tmp.writeBytes(assetBytes)
            if (dst.exists()) dst.delete()
            if (!tmp.renameTo(dst)) tmp.copyTo(dst, overwrite = true)
            dst
        }.onFailure {
            Log.w(TAG, "Failed extracting $MODEL_ASSET: ${it.message}")
            tmp.delete()
        }.getOrNull()
    }
}
