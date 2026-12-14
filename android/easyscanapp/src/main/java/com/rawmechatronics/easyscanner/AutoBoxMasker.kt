package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.io.FileOutputStream

/**
 * Snapshot of one Wide camera frame + its synchronized VIO pose and intrinsics, captured on
 * demand ONLY when the user taps an object during 2-Angle 3D Scan Box capture (zero per-frame
 * overhead during 60 FPS scanning).
 */
data class AutoBoxFrameSnapshot(
    val width: Int,
    val height: Int,
    val y: ByteArray,
    val yStride: Int,
    val u: ByteArray,
    val v: ByteArray,
    val uvStride: Int,
    val uvPixelStride: Int,
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    val pose: RigidPose?,
    val sensorOrientation: Int,
    val uw: StereoLaserTriangulator.UwYuvFrame? = null,
    val stereoRig: StereoCameraRig? = null,
    val wideDist: DoubleArray = DoubleArray(5),
)

/**
 * One-shot on-device foreground masker for 2-Angle 3D Scan Box creation.
 *
 * Uses the Qualcomm AI Hub quantized **FastSAM-S W8A16** model (`assets/fastsam_s_w8a16.tflite`)
 * on Hexagon HTP NPU (`QNN-HTP-W8A16`, ~7–9 ms inference) with strict tap-point instance selection
 * and cast-shadow fringe trimming, returning a crisp `160×120` sensor-oriented binary mask.
 * Runs ONLY on-demand when the user taps an object during box creation — 100% idle during VIO
 * tracking and laser scanning. Falls back to OpenCV GrabCut only if native FastSAM is unavailable.
 */
object AutoBoxMasker {
    private const val TAG = "AutoBoxMasker"
    const val FASTSAM_MASK_W = 160
    const val FASTSAM_MASK_H = 120
    const val FASTSAM_MASK_BYTES = FASTSAM_MASK_W * FASTSAM_MASK_H
    private const val FASTSAM_ASSET = "fastsam_s_w8a16.tflite"
    // Reuses the exact disk filename & QNN cache token from v1.5.28–29 so Fold5 loads the
    // pre-compiled QNN-HTP-W8A16 context binary immediately without a cold compile.
    private const val FASTSAM_DISK_NAME = "v3_w8a16_i32_fastsam_s.tflite"

    data class Output(
        val viewMask: TwoViewAutoBox.ViewMask,
        val stats: TwoViewAutoBox.MaskStats,
        val source: String,
        val elapsedMs: Long,
        val tapNormU: Float = 0.5f,
        val tapNormV: Float = 0.5f,
        val stereoDepthM: FloatArray? = null,
        val stereoRectInfo: CreStereoRunner.RectifyInfo? = null,
    )

    private val fastSamInitLock = Any()
    private val fastSamActiveOwners = java.util.concurrent.atomic.AtomicInteger(0)
    private const val FASTSAM_INIT_RETRY_COOLDOWN_MS = 10_000L
    @Volatile private var fastSamInitFailedAtMs = 0L

    private val stereoInitLock = Any()
    @Volatile private var oneShotStereoReady = false
    @Volatile private var oneShotStereoAttempted = false
    private var oneShotRectKey: String = ""
    private var oneShotRectInfo: CreStereoRunner.RectifyInfo? = null

    fun isFastSamReady(): Boolean = NativeLib.hasSuperVins && NativeLib.nativeFastSamReady()

    fun fastSamBackend(): String =
        if (NativeLib.hasSuperVins) NativeLib.nativeFastSamBackend() else "OFF"

    fun registerOwner() {
        fastSamActiveOwners.incrementAndGet()
    }

    fun resetInitCooldown() {
        fastSamInitFailedAtMs = 0L
    }

    /**
     * Ensures the Qualcomm AI Hub FastSAM-S W8A16 engine is initialized on Hexagon HTP NPU.
     * Safe to call from `autoBoxExecutor` to pre-warm as soon as the user enters box masking mode.
     */
    fun ensureFastSamReady(context: Context): Boolean {
        if (!NativeLib.hasSuperVins) return false
        if (NativeLib.nativeFastSamReady()) return true
        val nowMs = android.os.SystemClock.elapsedRealtime()
        val prevFail = fastSamInitFailedAtMs
        if (prevFail > 0L && nowMs - prevFail < FASTSAM_INIT_RETRY_COOLDOWN_MS) return false
        return synchronized(fastSamInitLock) {
            if (NativeLib.nativeFastSamReady()) return@synchronized true
            val prevFailLocked = fastSamInitFailedAtMs
            if (prevFailLocked > 0L && android.os.SystemClock.elapsedRealtime() - prevFailLocked < FASTSAM_INIT_RETRY_COOLDOWN_MS) {
                return@synchronized false
            }
            val ok = runCatching {
                val appCtx = context.applicationContext
                val dst = File(appCtx.filesDir, FASTSAM_DISK_NAME)
                val sizeMarker = File(appCtx.filesDir, "$FASTSAM_DISK_NAME.size")
                val expectedAssetLen = runCatching { appCtx.assets.openFd(FASTSAM_ASSET).use { it.length } }.getOrDefault(-1L)
                val recordedSize = runCatching { if (sizeMarker.isFile) sizeMarker.readText().trim().toLong() else -1L }.getOrDefault(-1L)
                val needCopy = !dst.isFile ||
                    dst.length() < 1_000_000L ||
                    (expectedAssetLen > 0L && dst.length() != expectedAssetLen) ||
                    (expectedAssetLen <= 0L && recordedSize != dst.length())
                if (needCopy) {
                    val tmp = File(appCtx.filesDir, "$FASTSAM_DISK_NAME.tmp")
                    appCtx.assets.open(FASTSAM_ASSET).use { input ->
                        FileOutputStream(tmp).use { output -> input.copyTo(output, 1 shl 16) }
                    }
                    if (!tmp.renameTo(dst)) {
                        tmp.copyTo(dst, overwrite = true)
                        tmp.delete()
                    }
                    runCatching { sizeMarker.writeText(dst.length().toString()) }
                }
                val libDir = appCtx.applicationInfo.nativeLibraryDir
                val t0 = System.currentTimeMillis()
                val rc = NativeLib.nativeFastSamInit(libDir, dst.absolutePath)
                val dt = System.currentTimeMillis() - t0
                if (rc == 0 && NativeLib.nativeFastSamReady()) {
                    Log.i(TAG, "FastSAM-S ready (${NativeLib.nativeFastSamBackend()}) in $dt ms")
                    true
                } else {
                    Log.w(TAG, "FastSAM-S init failed rc=$rc in $dt ms")
                    false
                }
            }.onFailure {
                Log.w(TAG, "FastSAM-S init threw: ${it.message}")
            }.getOrDefault(false)
            fastSamInitFailedAtMs = if (ok) 0L else android.os.SystemClock.elapsedRealtime()
            ok
        }
    }

    /**
     * Decrements the active activity owner count and tears down native FastSAM off the UI thread
     * only when no live activity remains (prevents Fold5 fold/unfold recreate clobber & onDestroy ANR).
     */
    fun unregisterOwnerAsync() {
        val rem = fastSamActiveOwners.decrementAndGet().coerceAtLeast(0)
        if (rem > 0) return
        Thread({
            synchronized(fastSamInitLock) {
                if (fastSamActiveOwners.get() > 0) return@synchronized
                if (NativeLib.hasSuperVins && NativeLib.nativeFastSamReady()) {
                    NativeLib.nativeFastSamClose()
                }
                fastSamInitFailedAtMs = 0L
            }
        }, "fastsam-release").apply { isDaemon = true }.start()
    }

    fun releaseFastSam() {
        synchronized(fastSamInitLock) {
            if (NativeLib.hasSuperVins && NativeLib.nativeFastSamReady()) {
                NativeLib.nativeFastSamClose()
            }
            fastSamInitFailedAtMs = 0L
        }
    }

    fun segmentSnapshot(
        context: Context,
        snap: AutoBoxFrameSnapshot,
        includeStereo: Boolean = true,
        tapNormU: Float = 0.5f,
        tapNormV: Float = 0.5f,
        strictTapOnly: Boolean = true,
    ): Output? {
        val pose = snap.pose ?: return null
        val t0 = System.currentTimeMillis()
        val uClamped = tapNormU.coerceIn(0.01f, 0.99f)
        val vClamped = tapNormV.coerceIn(0.01f, 0.99f)

        val maskBytes: ByteArray
        val maskW: Int
        val maskH: Int
        val source: String

        if (ensureFastSamReady(context)) {
            val outMask = ByteArray(FASTSAM_MASK_BYTES)
            val res = NativeLib.nativeFastSamSegmentTapYuv(
                snap.y, snap.u, snap.v,
                snap.yStride, snap.uvStride, snap.uvPixelStride,
                snap.width, snap.height,
                uClamped, vClamped,
                strictTapOnly,
                outMask,
            ) ?: return null
            if (res.size < 12 || res[0] < 0.5f) {
                Log.i(
                    TAG,
                    "FastSAM-S found no valid object at tap=(%.3f,%.3f) (infer=%.1fms post=%.1fms)".format(
                        java.util.Locale.US, uClamped, vClamped, res.getOrElse(9) { 0f }, res.getOrElse(10) { 0f },
                    ),
                )
                return null
            }
            maskBytes = outMask
            maskW = FASTSAM_MASK_W
            maskH = FASTSAM_MASK_H
            source = "FastSAM ${NativeLib.nativeFastSamBackend()}"
        } else {
            val fb = runGrabCutFallbackAtTap(snap, uClamped, vClamped) ?: return null
            maskBytes = fb
            maskW = FASTSAM_MASK_W
            maskH = FASTSAM_MASK_H
            source = "GrabCut"
        }

        val fx = if (snap.fx.isFinite() && snap.fx > 10.0) snap.fx else snap.width * 0.72
        val fy = if (snap.fy.isFinite() && snap.fy > 10.0) snap.fy else fx
        val cx = if (snap.cx.isFinite() && snap.cx > 1.0) snap.cx else snap.width * 0.5
        val cy = if (snap.cy.isFinite() && snap.cy > 1.0) snap.cy else snap.height * 0.5

        val viewMask = TwoViewAutoBox.ViewMask(
            pose = pose,
            frameW = snap.width,
            frameH = snap.height,
            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,
            maskW = maskW,
            maskH = maskH,
            mask = maskBytes,
            dist = snap.wideDist.copyOf(),
        )
        val stats = TwoViewAutoBox.extractMaskStats(viewMask) ?: return null
        if (stats.areaFrac < TwoViewAutoBox.MIN_MASK_AREA_FRAC ||
            stats.areaFrac > TwoViewAutoBox.MAX_MASK_AREA_FRAC
        ) {
            Log.i(
                TAG,
                "AutoBox mask rejected by area bounds (%.1f%% outside %.1f%%..%.0f%%)".format(
                    java.util.Locale.US,
                    stats.areaFrac * 100.0,
                    TwoViewAutoBox.MIN_MASK_AREA_FRAC * 100.0,
                    TwoViewAutoBox.MAX_MASK_AREA_FRAC * 100.0,
                ),
            )
            return null
        }
        val stereoPair = if (includeStereo) runOneShotStereoDepth(context, snap, fx, fy, cx, cy) else null
        val elapsed = System.currentTimeMillis() - t0
        val finalSource = if (stereoPair != null) "$source + Stereo" else source
        Log.i(
            TAG,
            "AutoBox mask ($finalSource) tap=(%.2f,%.2f): area=%.1f%% bbox=[%.0f..%.0f, %.0f..%.0f] in %d ms".format(
                java.util.Locale.US,
                uClamped, vClamped,
                stats.areaFrac * 100.0, stats.minU, stats.maxU, stats.minV, stats.maxV, elapsed,
            ),
        )
        return Output(
            viewMask = viewMask,
            stats = stats,
            source = finalSource,
            elapsedMs = elapsed,
            tapNormU = uClamped,
            tapNormV = vClamped,
            stereoDepthM = stereoPair?.first,
            stereoRectInfo = stereoPair?.second,
        )
    }

    /**
     * One-shot CREStereo metric depth on the tapped Wide+UW snapshot (only when `crestereo.tflite`
     * is already present locally; stays 100% idle during 60 fps scanning and never blocks on download).
     */
    private fun runOneShotStereoDepth(
        context: Context,
        snap: AutoBoxFrameSnapshot,
        wideFx: Double,
        wideFy: Double,
        wideCx: Double,
        wideCy: Double,
    ): Pair<FloatArray, CreStereoRunner.RectifyInfo>? {
        val uw = snap.uw ?: return null
        val rig = snap.stereoRig ?: return null
        if (!CreStereoRunner.nativeLoaded) return null
        val modelFile = File(context.filesDir, CreStereoRunner.MODEL_FILENAME)
        if (!modelFile.isFile || modelFile.length() < 10_000_000L) return null

        return synchronized(stereoInitLock) {
            runCatching {
                fun ensureStereoReady(): Boolean {
                    val backend = CreStereoRunner.backendName()
                    val nativeAlive = backend != "OFF" && backend != "NO_NATIVE" && backend != "FAILED"
                    if (!nativeAlive) {
                        if (oneShotStereoReady) {
                            oneShotStereoReady = false
                            oneShotStereoAttempted = false
                            oneShotRectKey = ""
                            oneShotRectInfo = null
                        }
                        if (!oneShotStereoAttempted) {
                            oneShotStereoAttempted = true
                            val rc = CreStereoRunner.init(context.applicationContext, modelFile)
                            oneShotStereoReady = (rc == 0)
                            Log.i(TAG, "One-shot CREStereo init rc=$rc backend=${CreStereoRunner.backendName()}")
                        }
                    } else {
                        oneShotStereoReady = true
                    }
                    return oneShotStereoReady
                }

                if (!ensureStereoReady()) return@runCatching null

                val wideDistHash = snap.wideDist.contentHashCode()
                val uwDistHash = rig.uwInfo.guess?.dist?.contentHashCode() ?: 0
                val extrHash = rig.tWideFromUw.contentHashCode()
                val rectKey = String.format(
                    java.util.Locale.US,
                    "%dx%d_%dx%d_%s_%s_%.1f_%.1f_%.1f_%.1f_%d_%d_%d",
                    snap.width, snap.height, uw.width, uw.height,
                    rig.wideInfo.id, rig.uwInfo.id,
                    wideFx, wideFy, wideCx, wideCy,
                    wideDistHash, uwDistHash, extrHash,
                )

                fun configureRectIfNeeded(force: Boolean): CreStereoRunner.RectifyInfo? {
                    var info = oneShotRectInfo
                    if (force || info == null || oneShotRectKey != rectKey || CreStereoRunner.currentFRectPx() <= 0.0) {
                        val calWide = IntrinsicsGuess(
                            fx = wideFx,
                            fy = wideFy,
                            cx = wideCx,
                            cy = wideCy,
                            dist = snap.wideDist,
                            width = snap.width.toDouble(),
                            height = snap.height.toDouble(),
                        )
                        info = CreStereoRunner.configureRectify(
                            rig = rig,
                            wideW = snap.width,
                            wideH = snap.height,
                            uwW = uw.width,
                            uwH = uw.height,
                            calibratedWide = calWide,
                        )
                        if (info != null) {
                            oneShotRectInfo = info
                            oneShotRectKey = rectKey
                        }
                    }
                    return info
                }

                var rInfo = configureRectIfNeeded(force = false)
                var out = if (rInfo != null) {
                    CreStereoRunner.infer(
                        snap.y, snap.u, snap.v, snap.yStride, snap.uvStride, snap.uvPixelStride,
                        uw.y, uw.u, uw.v, uw.yStride, uw.uvStride, uw.uvPixelStride,
                    )
                } else null

                if (out == null) {
                    oneShotStereoReady = false
                    oneShotStereoAttempted = false
                    oneShotRectKey = ""
                    oneShotRectInfo = null
                    if (ensureStereoReady()) {
                        rInfo = configureRectIfNeeded(force = true)
                        if (rInfo != null) {
                            out = CreStereoRunner.infer(
                                snap.y, snap.u, snap.v, snap.yStride, snap.uvStride, snap.uvPixelStride,
                                uw.y, uw.u, uw.v, uw.yStride, uw.uvStride, uw.uvPixelStride,
                            )
                        }
                    }
                }

                val finalOut = out ?: return@runCatching null
                val finalInfo = rInfo ?: return@runCatching null
                val liveF = CreStereoRunner.currentFRectPx()
                val effInfo = if (liveF > 50.0 && kotlin.math.abs(liveF - finalInfo.fRectPx) > 0.5) {
                    finalInfo.copy(fRectPx = liveF).also { oneShotRectInfo = it }
                } else finalInfo
                finalOut.depthMeters to effInfo
            }.onFailure {
                Log.w(TAG, "One-shot CREStereo depth failed: ${it.message}")
            }.getOrNull()
        }
    }

    /** Emergency GrabCut fallback only if native FastSAM-S is unavailable on a non-Qualcomm device. */
    private fun runGrabCutFallbackAtTap(
        snap: AutoBoxFrameSnapshot,
        tapNormU: Float,
        tapNormV: Float,
    ): ByteArray? = runCatching {
        if (!OpenCVLoader.initLocal()) return null
        val outW = FASTSAM_MASK_W
        val outH = FASTSAM_MASK_H
        val bgr = yuvToBgrMat(snap, outW, outH)
        val mask = Mat(outH, outW, CvType.CV_8UC1, Scalar(Imgproc.GC_BGD.toDouble()))
        val bgdModel = Mat()
        val fgdModel = Mat()
        val cx = (tapNormU * outW).toInt().coerceIn(8, outW - 9)
        val cy = (tapNormV * outH).toInt().coerceIn(8, outH - 9)
        val rx = (outW * 0.28).toInt()
        val ry = (outH * 0.28).toInt()
        val x0 = (cx - rx).coerceIn(1, outW - 12)
        val y0 = (cy - ry).coerceIn(1, outH - 12)
        val x1 = (cx + rx).coerceIn(x0 + 10, outW - 1)
        val y1 = (cy + ry).coerceIn(y0 + 10, outH - 1)
        val rect = Rect(x0, y0, x1 - x0, y1 - y0)
        Imgproc.grabCut(bgr, mask, rect, bgdModel, fgdModel, 3, Imgproc.GC_INIT_WITH_RECT)
        val raw = ByteArray(outW * outH)
        mask.get(0, 0, raw)
        bgr.release(); mask.release(); bgdModel.release(); fgdModel.release()
        var cnt = 0
        for (i in raw.indices) {
            val v = raw[i].toInt() and 0xFF
            if (v == Imgproc.GC_FGD || v == Imgproc.GC_PR_FGD) {
                raw[i] = 255.toByte()
                cnt++
            } else {
                raw[i] = 0
            }
        }
        if (cnt < 32) null else raw
    }.getOrNull()

    private fun yuvToBgrMat(snap: AutoBoxFrameSnapshot, outW: Int, outH: Int): Mat {
        val w = snap.width
        val h = snap.height
        val y = snap.y
        val u = snap.u
        val v = snap.v
        val yStride = snap.yStride
        val uvStride = snap.uvStride
        val uvPix = snap.uvPixelStride
        val bgr = ByteArray(outW * outH * 3)
        val colLut = IntArray(outW) { x -> ((x + 0.5) * w / outW).toInt().coerceIn(0, w - 1) }
        val uvColLut = IntArray(outW) { x -> (colLut[x] ushr 1) * uvPix }
        var dst = 0
        for (dy in 0 until outH) {
            val row = ((dy + 0.5) * h / outH).toInt().coerceIn(0, h - 1)
            val yRow = row * yStride
            val uvRow = (row ushr 1) * uvStride
            for (dx in 0 until outW) {
                val yIdx = yRow + colLut[dx]
                val uvIdx = uvRow + uvColLut[dx]
                val yv = if (yIdx in y.indices) (y[yIdx].toInt() and 0xFF) else 0
                val uv = if (uvIdx in u.indices) (u[uvIdx].toInt() and 0xFF) - 128 else 0
                val vv = if (uvIdx in v.indices) (v[uvIdx].toInt() and 0xFF) - 128 else 0
                val r = (yv + ((1436 * vv) shr 10)).coerceIn(0, 255)
                val g = (yv - ((352 * uv + 731 * vv) shr 10)).coerceIn(0, 255)
                val b = (yv + ((1814 * uv) shr 10)).coerceIn(0, 255)
                bgr[dst++] = b.toByte()
                bgr[dst++] = g.toByte()
                bgr[dst++] = r.toByte()
            }
        }
        val mat = Mat(outH, outW, CvType.CV_8UC3)
        mat.put(0, 0, bgr)
        return mat
    }
}
