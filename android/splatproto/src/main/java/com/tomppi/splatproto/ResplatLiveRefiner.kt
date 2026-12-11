package com.tomppi.splatproto

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.SplatLiveRefinerBridge
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.Locale

/**
 * Concrete `:splatproto` implementation of [SplatLiveRefinerBridge] (loaded reflectively by
 * [com.rawmechatronics.easyscanner.SplatLiveRefineQueue]).
 *
 * Preprocesses live YUV_420_888 Wide frames using the EXACT Valid-ROI undistort + upright rotation
 * + DL3DV scale pipeline from [ResplatRunner], then runs our verified O(1) Local-Window `FixAB`
 * native C++ patch engine (`NativeCore.runResplatPatchFixAB`) with HTP breathing so 20 Hz VIO
 * stays smooth while the FIFO queue drains.
 */
@Suppress("unused")
class ResplatLiveRefiner : SplatLiveRefinerBridge {
    companion object {
        private const val TAG = "ResplatLiveRefiner"
        private const val TARGET_H = 512
        private const val TARGET_W = 384
    }

    override fun isModelAvailable(context: Context): Boolean = ResplatRunner.isAvailable(context)

    override fun readStateHeader(stateFile: File): SplatLiveRefinerBridge.StateInfo? {
        if (!stateFile.isFile || stateFile.length() < 48L) return null
        val h = runCatching { NativeCore.readResplatStateHeader(stateFile.absolutePath) }.getOrNull()
            ?: return null
        if (h.size < 5) return null
        return SplatLiveRefinerBridge.StateInfo(
            numViews = h[0].toInt(),
            rotCode = h[1].toInt(),
            poseScale = h[2],
            nearPlane = h[3],
            farPlane = h[4],
        )
    }

    private data class PreprocessedBatch(
        val rgbAll: ByteArray,
        val c2wAll: FloatArray,
        val kAll: FloatArray,
        val rawC2ws: FloatArray,
        val rawKnorms: FloatArray,
    )

    override fun runPatchFixAB(
        context: Context,
        plyFile: File,
        stateFile: File,
        photos: List<SplatLiveRefinerBridge.QueuedPhoto>,
        stateInfo: SplatLiveRefinerBridge.StateInfo,
        onProgress: (stage: String, frac: Float) -> Boolean,
    ): SplatLiveRefinerBridge.PatchOutcome {
        val modelDir = ResplatRunner.resolveModelDir(context)
            ?: return failOutcome(stateInfo.numViews, "ReSplat models not staged")
        if (!OpenCVLoader.initLocal()) {
            return failOutcome(stateInfo.numViews, "OpenCV init failed")
        }
        val vNew = photos.size
        if (vNew !in 1..8) {
            return failOutcome(stateInfo.numViews, "Invalid photo batch size $vNew")
        }

        if (!onProgress("Live Refine: Undistorting ${vNew}v", 0.02f)) {
            return failOutcome(stateInfo.numViews, "Cancelled")
        }

        val batch = preprocessPhotos(photos, stateInfo.poseScale, stateInfo.rotCode)

        val cacheDir = File(context.cacheDir, "resplat_qnn_cache").apply { mkdirs() }
        val libDir = context.applicationInfo.nativeLibraryDir ?: ""

        // Run O(1) Local-Window FixAB with 5ms inter-invoke HTP breather & 4 worker threads
        // so live 20 Hz VIO HTP frames continue cleanly with zero starvation!
        val jsonStr = NativeCore.runResplatPatchFixAB(
            rgbBytes = batch.rgbAll,
            c2ws = batch.c2wAll,
            knorms = batch.kAll,
            numNewViews = vNew,
            statePath = stateFile.absolutePath,
            outPlyPath = plyFile.absolutePath,
            modelDir = modelDir.absolutePath,
            nativeLibDir = libDir,
            cacheDir = cacheDir.absolutePath,
            numRefine = 2,
            maxAnchors = 4,
            carveMarginMm = 12.0f,
            numThreads = 4,
            useHtp = true,
            interInvokeSleepMs = 5,
            progress = NativeCore.Progress { stage, frac -> onProgress(stage, frac) },
        )

        val js = runCatching { JSONObject(jsonStr) }.getOrElse { JSONObject() }
        val ok = js.optBoolean("ok", false)
        val totalV = js.optInt("total_views", stateInfo.numViews)
        val nG = js.optInt("gaussians", 0)
        val carved = js.optInt("carved", 0)
        val totalMs = js.optDouble("total_ms", 0.0)
        val err = js.optString("error", "Patch FixAB failed")
        val msg = if (ok) {
            String.format(Locale.US, "+%dv -> %dK (%dv, carved %d, %.1fs)", vNew, nG / 1000, totalV, carved, totalMs / 1000.0)
        } else err
        Log.i(TAG, "FixAB patch finished: ok=$ok $msg")

        return SplatLiveRefinerBridge.PatchOutcome(
            ok = ok,
            totalViews = totalV,
            totalGaussians = nG,
            carvedGaussians = carved,
            elapsedMs = totalMs,
            newRawC2ws16 = batch.rawC2ws,
            newRawKnorms4 = batch.rawKnorms,
            newCount = vNew,
            message = msg,
        )
    }

    private fun preprocessPhotos(
        photos: List<SplatLiveRefinerBridge.QueuedPhoto>,
        poseScale: Float,
        rotCode: Int,
    ): PreprocessedBatch {
        val count = photos.size
        val imgBytes = TARGET_H * TARGET_W * 3
        val rgbAll = ByteArray(count * imgBytes)
        val c2wAll = FloatArray(count * 16)
        val kAll = FloatArray(count * 9)
        val rawC2ws = FloatArray(count * 16)
        val rawKnorms = FloatArray(count * 4)

        for ((vi, photo) in photos.withIndex()) {
            val bgrSrc = yuv420ToBgrMat(photo)
            val workMat = Mat()
            try {
                var fx = photo.fx
                var fy = photo.fy
                var cx = photo.cx
                var cy = photo.cy
                val hasDist = photo.dist.any { kotlin.math.abs(it) > 1e-7 }
                if (hasDist) {
                    val kMat = Mat(3, 3, CvType.CV_64F).apply {
                        put(0, 0, fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0)
                    }
                    val d5 = DoubleArray(5) { idx -> if (idx < photo.dist.size) photo.dist[idx] else 0.0 }
                    val distMat = Mat(1, 5, CvType.CV_64F).apply {
                        put(0, 0, d5[0], d5[1], d5[2], d5[3], d5[4])
                    }
                    val validRoi = Rect()
                    val newK = Calib3d.getOptimalNewCameraMatrix(kMat, distMat, bgrSrc.size(), 0.0, bgrSrc.size(), validRoi, false)
                    val undist = Mat()
                    try {
                        Calib3d.undistort(bgrSrc, undist, kMat, distMat, newK)
                        val roi = if (validRoi.width >= 64 && validRoi.height >= 64) {
                            val ix = (validRoi.x + 2).coerceIn(0, undist.cols() - 32)
                            val iy = (validRoi.y + 2).coerceIn(0, undist.rows() - 32)
                            val iw = (validRoi.width - 4).coerceIn(32, undist.cols() - ix)
                            val ih = (validRoi.height - 4).coerceIn(32, undist.rows() - iy)
                            Rect(ix, iy, iw, ih)
                        } else {
                            Rect(0, 0, undist.cols(), undist.rows())
                        }
                        Mat(undist, roi).copyTo(workMat)
                        fx = newK.get(0, 0)[0]
                        fy = newK.get(1, 1)[0]
                        cx = newK.get(0, 2)[0] - roi.x
                        cy = newK.get(1, 2)[0] - roi.y
                    } finally {
                        kMat.release(); distMat.release(); newK.release(); undist.release()
                    }
                } else {
                    bgrSrc.copyTo(workMat)
                }

                var fxN = (fx / workMat.cols()).toFloat()
                var fyN = (fy / workMat.rows()).toFloat()
                var cxN = (cx / workMat.cols()).toFloat()
                var cyN = (cy / workMat.rows()).toFloat()

                // Store exact unrotated raw-sensor metric pose & K_norm for SplatLockEngine hot-swap
                System.arraycopy(photo.c2wMetric16, 0, rawC2ws, vi * 16, 16)
                rawKnorms[vi * 4 + 0] = fxN
                rawKnorms[vi * 4 + 1] = fyN
                rawKnorms[vi * 4 + 2] = cxN
                rawKnorms[vi * 4 + 3] = cyN

                val c2w = photo.c2wMetric16.copyOf()
                c2w[3] *= poseScale
                c2w[7] *= poseScale
                c2w[11] *= poseScale

                val rotMat = Mat()
                try {
                    when (rotCode) {
                        90 -> {
                            Core.rotate(workMat, rotMat, Core.ROTATE_90_CLOCKWISE)
                            val nfx = fyN; val nfy = fxN; val ncx = 1f - cyN; val ncy = cxN
                            fxN = nfx; fyN = nfy; cxN = ncx; cyN = ncy
                            applyCamRotRight(c2w, floatArrayOf(0f, 1f, 0f, -1f, 0f, 0f, 0f, 0f, 1f))
                        }
                        270 -> {
                            Core.rotate(workMat, rotMat, Core.ROTATE_90_COUNTERCLOCKWISE)
                            val nfx = fyN; val nfy = fxN; val ncx = cyN; val ncy = 1f - cxN
                            fxN = nfx; fyN = nfy; cxN = ncx; cyN = ncy
                            applyCamRotRight(c2w, floatArrayOf(0f, -1f, 0f, 1f, 0f, 0f, 0f, 0f, 1f))
                        }
                        180 -> {
                            Core.rotate(workMat, rotMat, Core.ROTATE_180)
                            cxN = 1f - cxN; cyN = 1f - cyN
                            applyCamRotRight(c2w, floatArrayOf(-1f, 0f, 0f, 0f, -1f, 0f, 0f, 0f, 1f))
                        }
                        else -> workMat.copyTo(rotMat)
                    }

                    val resized = Mat()
                    val rgbMat = Mat()
                    try {
                        Imgproc.resize(rotMat, resized, Size(TARGET_W.toDouble(), TARGET_H.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        Imgproc.cvtColor(resized, rgbMat, Imgproc.COLOR_BGR2RGB)
                        val tmp = ByteArray(imgBytes)
                        rgbMat.get(0, 0, tmp)
                        System.arraycopy(tmp, 0, rgbAll, vi * imgBytes, imgBytes)
                    } finally {
                        resized.release(); rgbMat.release()
                    }
                } finally {
                    rotMat.release()
                }

                System.arraycopy(c2w, 0, c2wAll, vi * 16, 16)
                val kArr = floatArrayOf(fxN, 0f, cxN, 0f, fyN, cyN, 0f, 0f, 1f)
                System.arraycopy(kArr, 0, kAll, vi * 9, 9)
            } finally {
                workMat.release()
                bgrSrc.release()
            }
        }
        var maxBaseM = 0f
        for (i in 0 until count) {
            for (j in i + 1 until count) {
                val dx = rawC2ws[i * 16 + 3] - rawC2ws[j * 16 + 3]
                val dy = rawC2ws[i * 16 + 7] - rawC2ws[j * 16 + 7]
                val dz = rawC2ws[i * 16 + 11] - rawC2ws[j * 16 + 11]
                val d = kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
                if (d > maxBaseM) maxBaseM = d
            }
        }
        var sumLuma = 0L
        val step = maxOf(1, rgbAll.size / 4096)
        var cnt = 0
        var idx = 0
        while (idx < rgbAll.size) {
            sumLuma += (rgbAll[idx].toInt() and 0xFF)
            cnt++
            idx += step
        }
        val meanRgb = if (cnt > 0) sumLuma.toFloat() / cnt else 0f
        Log.i(
            TAG,
            String.format(
                Locale.US,
                "Preprocessed %dv: maxBaseline=%.1fcm meanRGB=%.0f/255 K0=(%.3f,%.3f,%.3f,%.3f) rot=%d scale=%.2f",
                count, maxBaseM * 100f, meanRgb,
                rawKnorms[0], rawKnorms[1], rawKnorms[2], rawKnorms[3], rotCode, poseScale,
            ),
        )
        return PreprocessedBatch(rgbAll, c2wAll, kAll, rawC2ws, rawKnorms)
    }

    private fun yuv420ToBgrMat(photo: SplatLiveRefinerBridge.QueuedPhoto): Mat {
        val w = photo.width
        val h = photo.height
        val nv21 = ByteArray(w * h + (w * h) / 2)
        // Copy Y plane
        val yStr = photo.yStride
        if (yStr == w) {
            System.arraycopy(photo.yBytes, 0, nv21, 0, minOf(w * h, photo.yBytes.size))
        } else {
            for (r in 0 until h) {
                val srcOff = r * yStr
                if (srcOff + w <= photo.yBytes.size) {
                    System.arraycopy(photo.yBytes, srcOff, nv21, r * w, w)
                }
            }
        }
        // Pack VU interleaved (NV21)
        val uvH = h / 2
        val uvW = w / 2
        val uvStr = photo.uvStride
        val pStr = photo.uvPixStride.coerceAtLeast(1)
        var dst = w * h
        val uLen = photo.uBytes.size
        val vLen = photo.vBytes.size
        for (r in 0 until uvH) {
            val rowOff = r * uvStr
            for (c in 0 until uvW) {
                val off = rowOff + c * pStr
                nv21[dst++] = if (off < vLen) photo.vBytes[off] else 128.toByte()
                nv21[dst++] = if (off < uLen) photo.uBytes[off] else 128.toByte()
            }
        }
        val yuvMat = Mat(h + h / 2, w, CvType.CV_8UC1)
        val bgrMat = Mat()
        try {
            yuvMat.put(0, 0, nv21)
            Imgproc.cvtColor(yuvMat, bgrMat, Imgproc.COLOR_YUV2BGR_NV21)
        } finally {
            yuvMat.release()
        }
        return bgrMat
    }

    private fun applyCamRotRight(c2w: FloatArray, r3: FloatArray) {
        val a00 = c2w[0]; val a01 = c2w[1]; val a02 = c2w[2]
        val a10 = c2w[4]; val a11 = c2w[5]; val a12 = c2w[6]
        val a20 = c2w[8]; val a21 = c2w[9]; val a22 = c2w[10]
        c2w[0] = a00 * r3[0] + a01 * r3[3] + a02 * r3[6]
        c2w[1] = a00 * r3[1] + a01 * r3[4] + a02 * r3[7]
        c2w[2] = a00 * r3[2] + a01 * r3[5] + a02 * r3[8]
        c2w[4] = a10 * r3[0] + a11 * r3[3] + a12 * r3[6]
        c2w[5] = a10 * r3[1] + a11 * r3[4] + a12 * r3[7]
        c2w[6] = a10 * r3[2] + a11 * r3[5] + a12 * r3[8]
        c2w[8] = a20 * r3[0] + a21 * r3[3] + a22 * r3[6]
        c2w[9] = a20 * r3[1] + a21 * r3[4] + a22 * r3[7]
        c2w[10] = a20 * r3[2] + a21 * r3[5] + a22 * r3[8]
    }

    private fun failOutcome(totalV: Int, msg: String) = SplatLiveRefinerBridge.PatchOutcome(
        ok = false, totalViews = totalV, totalGaussians = 0, carvedGaussians = 0,
        elapsedMs = 0.0, newRawC2ws16 = FloatArray(0), newRawKnorms4 = FloatArray(0),
        newCount = 0, message = msg,
    )
}
