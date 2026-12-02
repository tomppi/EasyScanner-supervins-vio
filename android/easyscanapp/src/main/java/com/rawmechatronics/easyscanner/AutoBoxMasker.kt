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
import kotlin.math.exp
import kotlin.math.pow

/**
 * Snapshot of one Wide camera frame + its synchronized VIO pose and intrinsics, captured on
 * demand ONLY when the user taps `Auto Box` (zero per-frame overhead during 30 FPS scanning).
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
)

/**
 * One-shot on-device foreground masker for 2-Angle Auto Box.
 *
 * Uses the Qualcomm Hexagon HTP U2-Net context binary (`assets/masker/models/u2net.bin`,
 * 320x320 uint8 RGB in -> 320x320 uint8 alpha out) staged alongside `splatproto`'s NpuMasker.
 * Runs a single fast pass (~150–300 ms) ONLY on the two user taps (Long side + Wide side) and
 * stays 100% idle during scanning. Falls back automatically to OpenCV GrabCut if QNN HTP is
 * unavailable on an unrooted/non-Qualcomm device.
 */
object AutoBoxMasker {
    private const val TAG = "AutoBoxMasker"
    private const val MASK_SIZE = 320
    private const val PKG_VERSION = "splatproto-masker-v3"
    private const val ASSET_ROOT = "masker"
    private const val DEVICE_PKG = "/data/local/tmp/splatproto-masker"

    data class Output(
        val viewMask: TwoViewAutoBox.ViewMask,
        val stats: TwoViewAutoBox.MaskStats,
        val source: String,
        val elapsedMs: Long,
    )

    fun segmentSnapshot(context: Context, snap: AutoBoxFrameSnapshot): Output? {
        val pose = snap.pose ?: return null
        val t0 = System.currentTimeMillis()
        if (!OpenCVLoader.initLocal()) {
            Log.w(TAG, "OpenCV failed to initialize")
            return null
        }

        val bgrSensor = yuvToBgrMat(snap)
        val upright = rotateForDisplay(bgrSensor, snap.sensorOrientation)
        if (upright !== bgrSensor) bgrSensor.release()

        // If the camera is in dark manual laser exposure, lift brightness on our temporary copy
        // so U2-Net still clearly sees the object silhouette against the room.
        val boosted = boostIfDark(upright)
        if (boosted !== upright) upright.release()

        var source = "NPU U2-Net"
        var alphaUpright: Mat? = runU2NetOnce(context, boosted)
        if (alphaUpright == null) {
            source = "GrabCut"
            alphaUpright = runGrabCutFallback(boosted)
        }
        boosted.release()
        val alphaRaw = alphaUpright ?: return null

        val cleanedUpright = cleanCenteredForegroundMask(alphaRaw)
        alphaRaw.release()
        if (cleanedUpright == null) return null

        // Rotate the 320x320 mask back into sensor orientation so (mx, my) aligns 1-to-1 with
        // camera intrinsics (fx, fy, cx, cy) and sensor pixel coordinates (u, v).
        val maskSensor = unrotateFromDisplay(cleanedUpright, snap.sensorOrientation)
        if (maskSensor !== cleanedUpright) cleanedUpright.release()

        val bytes = ByteArray(MASK_SIZE * MASK_SIZE)
        maskSensor.get(0, 0, bytes)
        maskSensor.release()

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
            maskW = MASK_SIZE,
            maskH = MASK_SIZE,
            mask = bytes,
        )
        val stats = TwoViewAutoBox.extractMaskStats(viewMask) ?: return null
        val elapsed = System.currentTimeMillis() - t0
        Log.i(
            TAG,
            "AutoBox mask ($source): area=%.1f%% bbox=[%.0f..%.0f, %.0f..%.0f] in %d ms".format(
                java.util.Locale.US,
                stats.areaFrac * 100.0, stats.minU, stats.maxU, stats.minV, stats.maxV, elapsed,
            ),
        )
        return Output(viewMask, stats, source, elapsed)
    }

    private fun runU2NetOnce(context: Context, bgrUpright: Mat): Mat? = runCatching {
        val pkg = stageAssetsIfPresent(context) ?: return null
        if (!ensureDevicePkg(pkg)) return null

        val small = Mat()
        Imgproc.resize(bgrUpright, small, Size(MASK_SIZE.toDouble(), MASK_SIZE.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val rgb = Mat()
        Imgproc.cvtColor(small, rgb, Imgproc.COLOR_BGR2RGB)
        small.release()
        val rgbBytes = ByteArray(MASK_SIZE * MASK_SIZE * 3)
        rgb.get(0, 0, rgbBytes)
        rgb.release()

        val work = File(context.filesDir, "masker/autobox")
        work.mkdirs()
        val inputFile = File(work, "in.raw")
        inputFile.writeBytes(rgbBytes)
        val listFile = File(work, "list.txt")
        listFile.writeText(inputFile.absolutePath + "\n")
        val outDir = File(work, "out")
        runShell("rm -rf '${outDir.absolutePath}' && mkdir -p '${outDir.absolutePath}'")

        val cmd = "cd '$DEVICE_PKG' && " +
            "LD_LIBRARY_PATH='$DEVICE_PKG' ADSP_LIBRARY_PATH='$DEVICE_PKG/skel' " +
            "./bin/qnn-net-run --backend libQnnHtp.so --retrieve_context models/u2net.bin " +
            "--input_list '${listFile.absolutePath}' --output_dir '${outDir.absolutePath}' " +
            "--config_file models/htp_ext.json --log_level error " +
            "--use_native_input_files --use_native_output_files"
        val res = runShell(cmd)
        if (res.code != 0) {
            Log.w(TAG, "qnn-net-run failed (${res.code}): ${res.out.takeLast(240)}")
            return null
        }
        val maskFile = File(outDir, "Result_0/mask_native.raw")
        if (!maskFile.isFile) return null
        val raw = maskFile.readBytes()
        if (raw.size < MASK_SIZE * MASK_SIZE) return null
        val alpha = Mat(MASK_SIZE, MASK_SIZE, CvType.CV_8UC1)
        alpha.put(0, 0, raw.copyOfRange(0, MASK_SIZE * MASK_SIZE))
        alpha
    }.onFailure {
        Log.w(TAG, "U2-Net NPU pass unavailable, falling back to GrabCut: ${it.message}")
    }.getOrNull()

    private fun runGrabCutFallback(bgrUpright: Mat): Mat? = runCatching {
        val w = 160
        val h = 160
        val small = Mat()
        Imgproc.resize(bgrUpright, small, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        val mask = Mat(h, w, CvType.CV_8UC1, Scalar(Imgproc.GC_BGD.toDouble()))
        val bgdModel = Mat()
        val fgdModel = Mat()
        val rect = Rect((w * 0.16).toInt(), (h * 0.14).toInt(), (w * 0.68).toInt(), (h * 0.72).toInt())
        Imgproc.grabCut(small, mask, rect, bgdModel, fgdModel, 3, Imgproc.GC_INIT_WITH_RECT)
        val raw = ByteArray(w * h)
        mask.get(0, 0, raw)
        for (i in raw.indices) {
            val v = raw[i].toInt() and 0xFF
            raw[i] = if (v == Imgproc.GC_FGD || v == Imgproc.GC_PR_FGD) 255.toByte() else 0
        }
        val bin = Mat(h, w, CvType.CV_8UC1)
        bin.put(0, 0, raw)
        val out = Mat()
        Imgproc.resize(bin, out, Size(MASK_SIZE.toDouble(), MASK_SIZE.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
        small.release(); mask.release(); bgdModel.release(); fgdModel.release(); bin.release()
        out
    }.getOrNull()

    /**
     * Thresholds, morphologically cleans, and keeps the single best center-weighted connected
     * foreground component so corner clutter or detached blobs never bloat the 3D Scan Box.
     */
    private fun cleanCenteredForegroundMask(alpha: Mat): Mat? {
        val bin = Mat()
        Imgproc.threshold(alpha, bin, 128.0, 255.0, Imgproc.THRESH_BINARY)
        val totalPx = alpha.rows() * alpha.cols()
        if (Core.countNonZero(bin) < totalPx * 0.008) {
            // Retry with slightly softer threshold for low-contrast / dark objects.
            Imgproc.threshold(alpha, bin, 90.0, 255.0, Imgproc.THRESH_BINARY)
        }
        val kOpen = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
        val kClose = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_OPEN, kOpen)
        Imgproc.morphologyEx(bin, bin, Imgproc.MORPH_CLOSE, kClose)
        kOpen.release(); kClose.release()

        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val numLabels = Imgproc.connectedComponentsWithStats(bin, labels, stats, centroids)
        bin.release()
        if (numLabels <= 1) {
            labels.release(); stats.release(); centroids.release()
            return null
        }

        val halfW = alpha.cols() * 0.5
        val halfH = alpha.rows() * 0.5
        var bestId = -1
        var bestScore = -1.0
        for (id in 1 until numLabels) {
            val area = stats.get(id, Imgproc.CC_STAT_AREA)[0]
            if (area < totalPx * 0.004) continue
            val cx = centroids.get(id, 0)[0]
            val cy = centroids.get(id, 1)[0]
            val dx = (cx - halfW) / halfW
            val dy = (cy - halfH) / halfH
            val d2 = dx * dx + dy * dy
            val score = area * (0.30 + 0.70 * exp(-2.2 * d2))
            if (score > bestScore) {
                bestScore = score
                bestId = id
            }
        }
        stats.release(); centroids.release()
        if (bestId < 0) {
            labels.release()
            return null
        }

        val lblData = IntArray(totalPx)
        labels.get(0, 0, lblData)
        labels.release()
        val outBytes = ByteArray(totalPx)
        for (i in 0 until totalPx) {
            if (lblData[i] == bestId) outBytes[i] = 255.toByte()
        }
        val out = Mat(alpha.rows(), alpha.cols(), CvType.CV_8UC1)
        out.put(0, 0, outBytes)
        return out
    }

    private fun yuvToBgrMat(snap: AutoBoxFrameSnapshot): Mat {
        val w = snap.width
        val h = snap.height
        val y = snap.y
        val u = snap.u
        val v = snap.v
        val yStride = snap.yStride
        val uvStride = snap.uvStride
        val uvPix = snap.uvPixelStride
        val bgr = ByteArray(w * h * 3)
        var dst = 0
        for (row in 0 until h) {
            val yRow = row * yStride
            val uvRow = (row ushr 1) * uvStride
            for (col in 0 until w) {
                val yIdx = yRow + col
                val uvIdx = uvRow + (col ushr 1) * uvPix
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
        val mat = Mat(h, w, CvType.CV_8UC3)
        mat.put(0, 0, bgr)
        return mat
    }

    private fun boostIfDark(bgr: Mat): Mat {
        val meanScalar = Core.mean(bgr)
        val meanLuma = 0.114 * meanScalar.`val`[0] + 0.587 * meanScalar.`val`[1] + 0.299 * meanScalar.`val`[2]
        if (meanLuma >= 72.0) return bgr
        val gain = (110.0 / meanLuma.coerceAtLeast(10.0)).coerceIn(1.2, 4.5)
        val lut = Mat(1, 256, CvType.CV_8UC1)
        val table = ByteArray(256)
        for (i in 0 until 256) {
            val v = ((i * gain) / 255.0).coerceIn(0.0, 1.0).pow(0.68) * 255.0
            table[i] = v.toInt().coerceIn(0, 255).toByte()
        }
        lut.put(0, 0, table)
        val out = Mat()
        Core.LUT(bgr, lut, out)
        lut.release()
        return out
    }

    private fun rotateForDisplay(src: Mat, sensorOrientation: Int): Mat {
        val code = when (((sensorOrientation % 360) + 360) % 360) {
            90 -> Core.ROTATE_90_CLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_COUNTERCLOCKWISE
            else -> return src
        }
        val dst = Mat()
        Core.rotate(src, dst, code)
        return dst
    }

    private fun unrotateFromDisplay(src: Mat, sensorOrientation: Int): Mat {
        val code = when (((sensorOrientation % 360) + 360) % 360) {
            90 -> Core.ROTATE_90_COUNTERCLOCKWISE
            180 -> Core.ROTATE_180
            270 -> Core.ROTATE_90_CLOCKWISE
            else -> return src
        }
        val dst = Mat()
        Core.rotate(src, dst, code)
        return dst
    }

    private fun stageAssetsIfPresent(context: Context): File? {
        val root = File(context.filesDir, "masker")
        val pkg = File(root, "pkg")
        val marker = File(root, "staged")
        if (marker.isFile && marker.readText() == PKG_VERSION && File(pkg, "models/u2net.bin").isFile) {
            return pkg
        }
        val listed = runCatching { context.assets.list(ASSET_ROOT) }.getOrNull()
        if (listed.isNullOrEmpty()) return null
        pkg.deleteRecursively()
        pkg.mkdirs()
        copyAsset(context, ASSET_ROOT, pkg)
        marker.writeText(PKG_VERSION)
        return if (File(pkg, "models/u2net.bin").isFile) pkg else null
    }

    private fun copyAsset(context: Context, path: String, target: File) {
        val children = context.assets.list(path).orEmpty()
        if (children.isEmpty()) {
            target.parentFile?.mkdirs()
            context.assets.open(path).use { input ->
                FileOutputStream(target).use { output -> input.copyTo(output, 1 shl 16) }
            }
            target.setExecutable(true, false)
        } else {
            target.mkdirs()
            for (child in children) {
                if (child == "LICENSES" || child == "SOURCE.md" || child == "SHA256SUMS") continue
                copyAsset(context, "$path/$child", File(target, child))
            }
        }
    }

    private fun ensureDevicePkg(pkg: File): Boolean {
        val marker = "$DEVICE_PKG/.version"
        val current = runShell("cat '$marker' 2>/dev/null").out.trim()
        if (current == PKG_VERSION) return true
        val staged = runShell(
            "rm -rf '$DEVICE_PKG' && mkdir -p /data/local/tmp && " +
                "cp -r '${pkg.absolutePath}' '$DEVICE_PKG' && " +
                "chmod -R 755 '$DEVICE_PKG' && " +
                "echo -n '$PKG_VERSION' > '$DEVICE_PKG/.version'",
        )
        return staged.code == 0
    }

    private data class ShellResult(val code: Int, val out: String)

    private fun runShell(command: String): ShellResult = runCatching {
        val process = ProcessBuilder("su", "-c", command).redirectErrorStream(true).start()
        val out = process.inputStream.bufferedReader().readText()
        ShellResult(process.waitFor(), out)
    }.getOrElse { ShellResult(-1, "shell failed: ${it.message}") }
}
