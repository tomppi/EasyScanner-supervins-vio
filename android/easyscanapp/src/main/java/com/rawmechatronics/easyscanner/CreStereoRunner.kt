package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.Log
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.util.Locale
import java.util.zip.ZipInputStream

/**
 * Qualcomm AI Hub CREStereo stereo depth runner (TFLite FP16 via QNN Hexagon HTP NPU).
 *
 * Accepts synchronized Wide + Ultrawide YUV_420_888 frames, rectifies both lenses onto a shared
 * horizontal 320x240 virtual pinhole matching Wide's FOV (using calibrated intrinsics + factory/calibrated
 * SE(3) rig extrinsics), runs CREStereo on the NPU, and outputs dense disparity + metric depth (metres).
 */
object CreStereoRunner {
    private const val TAG = "CreStereoRunner"
    const val WIDTH = 320
    const val HEIGHT = 240
    const val PIXELS = WIDTH * HEIGHT
    const val MODEL_FILENAME = "crestereo.tflite"
    /** Official Qualcomm AI Hub universal TFLite float release (v0.67.0, ~20 MB zip -> 31 MB .tflite). */
    const val DOWNLOAD_URL =
        "https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/crestereo/releases/v0.67.0/crestereo-tflite-float.zip"
    private const val MIN_MODEL_BYTES = 10_000_000L

    val nativeLoaded: Boolean = try {
        System.loadLibrary("crestereotflite")
        true
    } catch (_: Throwable) {
        false
    }

    data class RectifyInfo(
        val fRectPx: Double,
        val baselineMeters: Double,
        val leftIsUw: Boolean,
        /** 3x3 row-major rotation mapping rectified-left camera coordinates into Wide camera coordinates. */
        val rWideFromRectL: DoubleArray = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        /** 3-vector translation (metres) mapping rectified-left camera coordinates into Wide camera coordinates. */
        val tWideFromRectL: DoubleArray = doubleArrayOf(0.0, 0.0, 0.0),
    ) {
        /** Transforms a 3D point (metres) from Wide camera coordinates into Rectified-Left camera coordinates. */
        fun wideToRectL(xw: Double, yw: Double, zw: Double): DoubleArray {
            val dx = xw - tWideFromRectL[0]
            val dy = yw - tWideFromRectL[1]
            val dz = zw - tWideFromRectL[2]
            val r = rWideFromRectL
            return doubleArrayOf(
                r[0] * dx + r[3] * dy + r[6] * dz,
                r[1] * dx + r[4] * dy + r[7] * dz,
                r[2] * dx + r[5] * dy + r[8] * dz,
            )
        }

        /**
         * Converts a Wide camera world-to-camera [RigidPose] into the exact Rectified-Left
         * world-to-camera [RigidPose] so stereo depth aligns to the millimetre with Wide laser points.
         */
        fun rectLPoseFromWide(widePose: RigidPose): RigidPose {
            val rw = rWideFromRectL
            val tw = tWideFromRectL
            val rc = widePose.r
            val tc = widePose.t
            // R_rectL = R_w_r^T * R_cw
            val rOut = DoubleArray(9)
            for (i in 0 until 3) {
                val a0 = rw[i]
                val a1 = rw[3 + i]
                val a2 = rw[6 + i]
                for (j in 0 until 3) {
                    rOut[i * 3 + j] = a0 * rc[j] + a1 * rc[3 + j] + a2 * rc[6 + j]
                }
            }
            // t_rectL = R_w_r^T * (t_cw - t_w_r)
            val dx = tc[0] - tw[0]
            val dy = tc[1] - tw[1]
            val dz = tc[2] - tw[2]
            val tOut = doubleArrayOf(
                rw[0] * dx + rw[3] * dy + rw[6] * dz,
                rw[1] * dx + rw[4] * dy + rw[7] * dz,
                rw[2] * dx + rw[5] * dy + rw[8] * dz,
            )
            return RigidPose(rOut, tOut)
        }
    }

    /** Effective active-array crop / digital zoom applied by Camera2 HAL to a physical stream. */
    data class StreamCrop(
        val cropLeft: Int,
        val cropTop: Int,
        val cropWidth: Int,
        val cropHeight: Int,
        val zoomRatio: Float = 1.0f,
        /** Active-array dimensions (px) in which cropLeft/Top/Width/Height are expressed; 0 = infer. */
        val activeWidth: Int = 0,
        val activeHeight: Int = 0,
    )

    data class FrameOutput(
        val disparityPx: FloatArray,
        val depthMeters: FloatArray,
        val rectLeftRgb: ByteArray,
        val rectifyMs: Double,
        val inferMs: Double,
        val centerDepthM: Double,
        val medianDepthM: Double,
        val p10DepthM: Double,
        val p90DepthM: Double,
        val validPct: Double,
        val meanDispPx: Double,
    )

    @JvmStatic private external fun nativeInit(libDir: String, modelPath: String): Int
    @JvmStatic private external fun nativeBackendName(): String
    @JvmStatic private external fun nativeConfigureRectify(
        wideW: Int, wideH: Int, wideK: DoubleArray, wideD: DoubleArray,
        uwW: Int, uwH: Int, uwK: DoubleArray, uwD: DoubleArray,
        tWideFromUw: DoubleArray, uwCalibrated: Boolean,
    ): DoubleArray?
    @JvmStatic private external fun nativeInfer(
        wideY: ByteArray, wideU: ByteArray, wideV: ByteArray, wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray, uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
        outDisp: FloatArray, outDepthM: FloatArray, outRectLeftRgb: ByteArray, outStats: DoubleArray,
    ): Boolean
    @JvmStatic private external fun nativeStageRectifiedDirect(
        wideYBuf: java.nio.ByteBuffer, wideUBuf: java.nio.ByteBuffer, wideVBuf: java.nio.ByteBuffer,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray,
        uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
    ): Boolean
    @JvmStatic private external fun nativeInferStaged(
        outDisp: FloatArray,
        outDepthM: FloatArray,
        outRectLeftRgb: ByteArray,
        outStats: DoubleArray,
    ): Boolean
    @JvmStatic private external fun nativeUwFocalScale(): Double
    @JvmStatic private external fun nativeCurrentFRectPx(): Double
    @JvmStatic private external fun nativeRelease()

    /**
     * Ensures `files/crestereo.tflite` is available locally: uses an existing file or bundled asset
     * when present, otherwise downloads and extracts the official Qualcomm AI Hub TFLite zip.
     */
    @Synchronized
    fun ensureModel(ctx: Context, onProgress: (String) -> Unit = {}): File {
        val out = File(ctx.filesDir, MODEL_FILENAME)
        if (out.isFile && out.length() >= MIN_MODEL_BYTES) return out
        if (out.exists()) out.delete()

        // Check bundled assets first (optional offline packaging).
        runCatching {
            ctx.assets.open(MODEL_FILENAME).use { inp ->
                val tmp = File(ctx.filesDir, "$MODEL_FILENAME.tmp")
                FileOutputStream(tmp).use { inp.copyTo(it) }
                if (tmp.length() >= MIN_MODEL_BYTES) {
                    if (out.exists()) out.delete()
                    if (tmp.renameTo(out)) {
                        return out
                    }
                }
                tmp.delete()
            }
        }

        // Download official Qualcomm AI Hub release zip and extract crestereo.tflite atomically.
        val zipTmp = File(ctx.filesDir, "crestereo_download.zip.tmp")
        val modelTmp = File(ctx.filesDir, "$MODEL_FILENAME.tmp")
        try {
            onProgress("Downloading CREStereo from Qualcomm AI Hub...")
            val conn = (URL(DOWNLOAD_URL).openConnection() as HttpURLConnection).apply {
                connectTimeout = 15_000
                readTimeout = 30_000
                instanceFollowRedirects = true
            }
            val code = conn.responseCode
            if (code !in 200..299) {
                error("HTTP $code downloading CREStereo")
            }
            val total = conn.contentLengthLong
            var downloaded = 0L
            var lastPct = -1
            conn.inputStream.use { inp ->
                FileOutputStream(zipTmp).use { fos ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = inp.read(buf)
                        if (n <= 0) break
                        fos.write(buf, 0, n)
                        downloaded += n
                        if (total > 0L) {
                            val pct = ((downloaded * 100L) / total).toInt().coerceIn(0, 100)
                            if (pct != lastPct && (pct % 5 == 0 || pct == 100)) {
                                lastPct = pct
                                onProgress("Downloading CREStereo ($pct% · ${downloaded / (1024 * 1024)} MB)...")
                            }
                        }
                    }
                }
            }
            conn.disconnect()

            onProgress("Extracting crestereo.tflite...")
            var extracted = false
            ZipInputStream(zipTmp.inputStream().buffered()).use { zis ->
                while (true) {
                    val entry = zis.nextEntry ?: break
                    if (!entry.isDirectory && entry.name.endsWith(".tflite")) {
                        FileOutputStream(modelTmp).use { fos ->
                            val buf = ByteArray(64 * 1024)
                            while (true) {
                                val n = zis.read(buf)
                                if (n <= 0) break
                                fos.write(buf, 0, n)
                            }
                        }
                        extracted = modelTmp.length() >= MIN_MODEL_BYTES
                        break
                    }
                }
            }
            if (!extracted) error("crestereo.tflite not found inside downloaded archive")
            if (out.exists()) out.delete()
            if (!modelTmp.renameTo(out)) error("Failed to stage crestereo.tflite")
            Log.i(TAG, "Downloaded CREStereo model (${out.length()} bytes)")
            return out
        } finally {
            zipTmp.delete()
            modelTmp.delete()
        }
    }

    fun init(ctx: Context, modelFile: File): Int {
        if (!nativeLoaded) return -99
        return nativeInit(ctx.applicationInfo.nativeLibraryDir, modelFile.absolutePath)
    }

    fun backendName(): String = if (nativeLoaded) nativeBackendName() else "NO_NATIVE"

    fun configureRectify(
        rig: StereoCameraRig,
        wideW: Int, wideH: Int,
        uwW: Int, uwH: Int,
        calibratedWide: IntrinsicsGuess? = null,
        wideCrop: StreamCrop? = null,
        uwCrop: StreamCrop? = null,
        uwCalibrated: Boolean? = null,
    ): RectifyInfo? {
        if (!nativeLoaded) return null
        val wg = calibratedWide ?: rig.wideInfo.guess ?: return null
        val ug = rig.uwInfo.guess ?: return null
        val wideActiveW = rig.wideInfo.activeArray?.width() ?: 0
        val wideActiveH = rig.wideInfo.activeArray?.height() ?: 0
        val uwActiveW = rig.uwInfo.activeArray?.width() ?: 0
        val uwActiveH = rig.uwInfo.activeArray?.height() ?: 0
        val wk = scaleK(wg, wideW, wideH, wideCrop, wideActiveW, wideActiveH)
        val uk = scaleK(ug, uwW, uwH, uwCrop, uwActiveW, uwActiveH)
        val wd = padDist5(wg.dist)
        val ud = padDist5(ug.dist)
        val isUwCal = uwCalibrated ?: isCalibratedStreamIntrinsics(ug, uwActiveW, uwActiveH)
        val res = nativeConfigureRectify(wideW, wideH, wk, wd, uwW, uwH, uk, ud, rig.tWideFromUw, isUwCal) ?: return null
        if (res.size < 3) return null
        val rWr = if (res.size >= 15) res.copyOfRange(3, 12) else doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val tWr = if (res.size >= 15) res.copyOfRange(12, 15) else doubleArrayOf(0.0, 0.0, 0.0)
        return RectifyInfo(res[0], res[1], res[2] > 0.5, rWr, tWr)
    }

    /** Active Ultrawide focal multiplier (includes auto-calibrated HAL digital crop e.g. ~1.54x on Fold5). */
    fun currentUwFocalScale(): Double = if (nativeLoaded) nativeUwFocalScale() else 1.0

    /** Current rectified focal length in pixels (may update after one-shot auto-scale verification). */
    fun currentFRectPx(): Double = if (nativeLoaded) nativeCurrentFRectPx() else 0.0

    fun stageRectifiedDirect(
        wideYBuf: java.nio.ByteBuffer, wideUBuf: java.nio.ByteBuffer, wideVBuf: java.nio.ByteBuffer,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray,
        uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
    ): Boolean {
        if (!nativeLoaded) return false
        return runCatching {
            nativeStageRectifiedDirect(
                wideYBuf, wideUBuf, wideVBuf, wideYStride, wideUvStride, wideUvPixStride,
                uwY, uwU, uwV, uwYStride, uwUvStride, uwUvPixStride,
            )
        }.getOrDefault(false)
    }

    fun inferStaged(): FrameOutput? {
        if (!nativeLoaded) return null
        val disp = FloatArray(PIXELS)
        val depth = FloatArray(PIXELS)
        val rgb = ByteArray(PIXELS * 3)
        val stats = DoubleArray(8)
        val ok = runCatching { nativeInferStaged(disp, depth, rgb, stats) }.getOrDefault(false)
        if (!ok) return null
        return FrameOutput(
            disparityPx = disp,
            depthMeters = depth,
            rectLeftRgb = rgb,
            rectifyMs = stats[0],
            inferMs = stats[1],
            centerDepthM = stats[2],
            medianDepthM = stats[3],
            p10DepthM = stats[4],
            p90DepthM = stats[5],
            validPct = stats[6],
            meanDispPx = stats[7],
        )
    }

    fun infer(
        wideY: ByteArray, wideU: ByteArray, wideV: ByteArray, wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        uwY: ByteArray, uwU: ByteArray, uwV: ByteArray, uwYStride: Int, uwUvStride: Int, uwUvPixStride: Int,
    ): FrameOutput? {
        if (!nativeLoaded) return null
        val disp = FloatArray(PIXELS)
        val depth = FloatArray(PIXELS)
        val rgb = ByteArray(PIXELS * 3)
        val stats = DoubleArray(8)
        val ok = nativeInfer(
            wideY, wideU, wideV, wideYStride, wideUvStride, wideUvPixStride,
            uwY, uwU, uwV, uwYStride, uwUvStride, uwUvPixStride,
            disp, depth, rgb, stats,
        )
        if (!ok) return null
        return FrameOutput(
            disparityPx = disp,
            depthMeters = depth,
            rectLeftRgb = rgb,
            rectifyMs = stats[0],
            inferMs = stats[1],
            centerDepthM = stats[2],
            medianDepthM = stats[3],
            p10DepthM = stats[4],
            p90DepthM = stats[5],
            validPct = stats[6],
            meanDispPx = stats[7],
        )
    }

    fun release() {
        if (nativeLoaded) nativeRelease()
    }

    /**
     * Returns true when [g] represents Kalibr/ChArUco-calibrated stream intrinsics rather than
     * factory active-array `LENS_INTRINSIC_CALIBRATION` (which always has `width == activeW`
     * and zero tangential distortion `p1 == p2 == 0`). Used to skip runtime UW auto-scale over
     * already-calibrated Kalibr UW intrinsics (P1-33).
     */
    internal fun isCalibratedStreamIntrinsics(
        g: IntrinsicsGuess,
        activeW: Int = 0,
        activeH: Int = 0,
    ): Boolean {
        val p1 = g.dist.getOrElse(2) { 0.0 }
        val p2 = g.dist.getOrElse(3) { 0.0 }
        if (kotlin.math.abs(p1) > 1e-9 || kotlin.math.abs(p2) > 1e-9) return true
        if (activeW > 0 && activeH > 0) {
            if (g.width < activeW * 0.95 || g.height < activeH * 0.95) return true
        }
        return false
    }

    internal fun scaleK(
        g: IntrinsicsGuess,
        dstW: Int,
        dstH: Int,
        crop: StreamCrop? = null,
        activeW: Int = 0,
        activeH: Int = 0,
    ): DoubleArray {
        val aw = g.width.coerceAtLeast(1.0)
        val ah = g.height.coerceAtLeast(1.0)
        var u0 = 0.0
        var v0 = 0.0
        var fracW = 1.0
        var fracH = 1.0

        if (crop != null) {
            if (crop.cropWidth > 0 && crop.cropHeight > 0) {
                // Normalize SCALER_CROP_REGION to fractional [0..1] active-array coordinates so
                // calibrated analysis-res intrinsics never compare/subtract active-array pixels
                // directly against analysis-resolution cx/cy (P1-32).
                val aaW = when {
                    crop.activeWidth > 0 -> crop.activeWidth.toDouble()
                    activeW > 0 -> activeW.toDouble()
                    crop.cropLeft + crop.cropWidth > aw * 1.01 -> (crop.cropLeft * 2 + crop.cropWidth).toDouble()
                    else -> aw
                }.coerceAtLeast(1.0)
                val aaH = when {
                    crop.activeHeight > 0 -> crop.activeHeight.toDouble()
                    activeH > 0 -> activeH.toDouble()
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
            // Compose digital zoomRatio on top of SCALER_CROP_REGION rather than treating them
            // as mutually exclusive early returns (P1-32).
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

        val cropL = u0 * aw
        val cropT = v0 * ah
        val cropW = (fracW * aw).coerceAtLeast(1.0)
        val cropH = (fracH * ah).coerceAtLeast(1.0)
        val sx = dstW.toDouble() / cropW
        val sy = dstH.toDouble() / cropH
        return doubleArrayOf(
            g.fx * sx,
            g.fy * sy,
            (g.cx - cropL + 0.5) * sx - 0.5,
            (g.cy - cropT + 0.5) * sy - 0.5,
        )
    }

    internal fun padDist5(d: DoubleArray): DoubleArray = DoubleArray(5) { i -> d.getOrElse(i) { 0.0 } }

    /** Smooth near=warm / far=cool depth colormap (0.15 m .. 1.50 m inverse-depth normalized). */
    internal fun depthToColorArgb(depthM: Float, nearM: Float = 0.15f, farM: Float = 1.50f): Int {
        if (!depthM.isFinite() || depthM <= 0f) return (0xff shl 24) or (18 shl 16) or (22 shl 8) or 30
        val invNear = 1f / nearM
        val invFar = 1f / farM
        val invZ = 1f / depthM.coerceIn(nearM, farM)
        // t = 0 (far) -> 1 (near)
        val t = ((invZ - invFar) / (invNear - invFar)).coerceIn(0f, 1f)
        val r: Float
        val g: Float
        val b: Float
        when {
            t < 0.25f -> {
                val u = t / 0.25f
                r = 0.08f * (1f - u) + 0.05f * u
                g = 0.12f * (1f - u) + 0.55f * u
                b = 0.45f * (1f - u) + 0.92f * u
            }
            t < 0.50f -> {
                val u = (t - 0.25f) / 0.25f
                r = 0.05f * (1f - u) + 0.16f * u
                g = 0.55f * (1f - u) + 0.88f * u
                b = 0.92f * (1f - u) + 0.55f * u
            }
            t < 0.75f -> {
                val u = (t - 0.50f) / 0.25f
                r = 0.16f * (1f - u) + 0.98f * u
                g = 0.88f * (1f - u) + 0.80f * u
                b = 0.55f * (1f - u) + 0.12f * u
            }
            else -> {
                val u = (t - 0.75f) / 0.25f
                r = 0.98f * (1f - u) + 0.96f * u
                g = 0.80f * (1f - u) + 0.18f * u
                b = 0.12f * (1f - u) + 0.16f * u
            }
        }
        val ri = (r * 255f).toInt().coerceIn(0, 255)
        val gi = (g * 255f).toInt().coerceIn(0, 255)
        val bi = (b * 255f).toInt().coerceIn(0, 255)
        return (0xff shl 24) or (ri shl 16) or (gi shl 8) or bi
    }

    /** Renders side-by-side Rectified Left RGB (left) and Colorized Metric Depth Map (right). */
    fun renderComparisonBitmap(out: FrameOutput, backend: String, info: RectifyInfo?): Bitmap {
        val w = WIDTH
        val h = HEIGHT
        val bmp = Bitmap.createBitmap(w * 2, h, Bitmap.Config.ARGB_8888)
        val px = IntArray(w * 2 * h)
        val rgb = out.rectLeftRgb
        val depth = out.depthMeters
        for (y in 0 until h) {
            val dstRow = y * w * 2
            val srcRow = y * w
            for (x in 0 until w) {
                val si = (srcRow + x) * 3
                val r = rgb[si].toInt() and 0xff
                val g = rgb[si + 1].toInt() and 0xff
                val b = rgb[si + 2].toInt() and 0xff
                px[dstRow + x] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
                px[dstRow + w + x] = depthToColorArgb(depth[srcRow + x])
            }
        }
        bmp.setPixels(px, 0, w * 2, 0, 0, w * 2, h)

        val c = Canvas(bmp)
        val divPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(56, 189, 248); strokeWidth = 2f; style = Paint.Style.STROKE
        }
        val crossPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE; strokeWidth = 1.8f; style = Paint.Style.STROKE
        }
        val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE; textSize = 14f; isFakeBoldText = true
            setShadowLayer(3f, 1f, 1f, Color.BLACK)
        }
        c.drawLine(w.toFloat(), 0f, w.toFloat(), h.toFloat(), divPaint)

        // Center crosshair on both panels.
        val cxL = w / 2f
        val cxR = w + w / 2f
        val cy = h / 2f
        c.drawLine(cxL - 10f, cy, cxL + 10f, cy, crossPaint)
        c.drawLine(cxL, cy - 10f, cxL, cy + 10f, crossPaint)
        c.drawLine(cxR - 10f, cy, cxR + 10f, cy, crossPaint)
        c.drawLine(cxR, cy - 10f, cxR, cy + 10f, crossPaint)

        val leftLabel = if (info?.leftIsUw == true) "Rectified UW (Left)" else "Rectified Wide (Left)"
        c.drawText(leftLabel, 8f, 18f, textPaint)
        val centerTxt = if (out.centerDepthM > 0.0) {
            String.format(Locale.US, "%.1f cm", out.centerDepthM * 100.0)
        } else {
            "-- cm"
        }
        c.drawText("CREStereo [$backend] · $centerTxt", w + 8f, 18f, textPaint)
        c.drawText(
            String.format(Locale.US, "%.0fms · disp %.1fpx · %.0f%%", out.inferMs, out.meanDispPx, out.validPct),
            w + 8f, h - 8f, textPaint,
        )
        return bmp
    }
}
