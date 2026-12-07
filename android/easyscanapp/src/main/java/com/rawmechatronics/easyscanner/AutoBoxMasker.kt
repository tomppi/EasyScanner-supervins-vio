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
    val uw: StereoLaserTriangulator.UwYuvFrame? = null,
    val stereoRig: StereoCameraRig? = null,
    val wideDist: DoubleArray = DoubleArray(5),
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
        val stereoDepthM: FloatArray? = null,
        val stereoRectInfo: CreStereoRunner.RectifyInfo? = null,
    )

    private val stereoInitLock = Any()
    @Volatile private var oneShotStereoReady = false
    @Volatile private var oneShotStereoAttempted = false
    @Volatile private var devicePkgReady = false
    private var oneShotRectKey: String = ""
    private var oneShotRectInfo: CreStereoRunner.RectifyInfo? = null

    fun segmentSnapshot(
        context: Context,
        snap: AutoBoxFrameSnapshot,
        includeStereo: Boolean = true,
    ): Output? {
        val pose = snap.pose ?: return null
        val t0 = System.currentTimeMillis()
        if (!OpenCVLoader.initLocal()) {
            Log.w(TAG, "OpenCV failed to initialize")
            return null
        }

        // Pass 1: Full-frame 320x320 U2-Net with STRICT crosshair lock (never falls back to an
        // unrelated off-center background blob like nearby furniture).
        var source = "NPU U2-Net"
        var maskSensor: Mat? = runSingleMaskPass(context, snap, cropFrac = 1.0) { s -> source = s }

        // Pass 2 (small-object / furniture-leakage rescue): if full-frame U2-Net missed the small
        // object under the crosshair (or leaked into a >35% furniture blob), automatically retry on
        // a 2x center crop (50%x50% around crosshair -> 4x object pixel area, cropping out clutter)
        // and place the exact mask back into the center [80..240, 80..240] of the 320x320 sensor mask.
        val needZoomRetry = if (maskSensor == null) {
            true
        } else {
            val fullFrac = Core.countNonZero(maskSensor).toDouble() / (MASK_SIZE * MASK_SIZE).toDouble()
            fullFrac > 0.35
        }
        if (needZoomRetry) {
            var zoomSrc = source
            val zoomedSensor = runSingleMaskPass(context, snap, cropFrac = 0.5) { s -> zoomSrc = "$s 2×" }
            if (zoomedSensor != null) {
                maskSensor?.release()
                maskSensor = embedCenterCropMask(zoomedSensor, cropFrac = 0.5)
                zoomedSensor.release()
                source = zoomSrc
            }
        }
        val finalMaskSensor = maskSensor ?: return null

        val bytes = ByteArray(MASK_SIZE * MASK_SIZE)
        finalMaskSensor.get(0, 0, bytes)
        finalMaskSensor.release()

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
            dist = snap.wideDist.copyOf(),
        )
        val stats = TwoViewAutoBox.extractMaskStats(viewMask) ?: return null
        val stereoPair = if (includeStereo) runOneShotStereoDepth(context, snap, fx, fy, cx, cy) else null
        val elapsed = System.currentTimeMillis() - t0
        val finalSource = if (stereoPair != null) "$source + Stereo" else source
        Log.i(
            TAG,
            "AutoBox mask ($finalSource): area=%.1f%% bbox=[%.0f..%.0f, %.0f..%.0f] in %d ms".format(
                java.util.Locale.US,
                stats.areaFrac * 100.0, stats.minU, stats.maxU, stats.minV, stats.maxV, elapsed,
            ),
        )
        return Output(
            viewMask = viewMask,
            stats = stats,
            source = finalSource,
            elapsedMs = elapsed,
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
                            // Process-global g_cre was released externally (e.g. Activity destroy); allow re-init.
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

                // If native g_cre was destroyed or clobbered concurrently, reset and retry init once.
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

    private fun runU2NetOnce(context: Context, bgrUpright: Mat): Mat? = runCatching {
        val pkg = stageAssetsIfPresent(context) ?: return null
        if (!ensureDevicePkg(pkg)) return null

        val small = if (bgrUpright.cols() == MASK_SIZE && bgrUpright.rows() == MASK_SIZE) {
            bgrUpright
        } else {
            Mat().also {
                Imgproc.resize(bgrUpright, it, Size(MASK_SIZE.toDouble(), MASK_SIZE.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            }
        }
        val rgb = Mat()
        Imgproc.cvtColor(small, rgb, Imgproc.COLOR_BGR2RGB)
        if (small !== bgrUpright) small.release()
        val rgbBytes = ByteArray(MASK_SIZE * MASK_SIZE * 3)
        rgb.get(0, 0, rgbBytes)
        rgb.release()

        val work = File(context.filesDir, "masker/autobox")
        work.mkdirs()
        val inputFile = File(work, "in.raw")
        inputFile.writeBytes(rgbBytes)
        val listFile = File(work, "list.txt")
        if (!listFile.isFile) listFile.writeText(inputFile.absolutePath + "\n")
        val outDir = File(work, "out")

        // Single shell invocation: clear previous output + run QNN HTP U2-Net context binary.
        val cmd = "rm -rf '${outDir.absolutePath}' && mkdir -p '${outDir.absolutePath}' && " +
            "cd '$DEVICE_PKG' && " +
            "LD_LIBRARY_PATH='$DEVICE_PKG' ADSP_LIBRARY_PATH='$DEVICE_PKG/skel' " +
            "./bin/qnn-net-run --backend libQnnHtp.so --retrieve_context models/u2net.bin " +
            "--input_list '${listFile.absolutePath}' --output_dir '${outDir.absolutePath}' " +
            "--config_file models/htp_ext.json --log_level error " +
            "--use_native_input_files --use_native_output_files"
        val res = runShell(cmd)
        if (res.code != 0) {
            devicePkgReady = false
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
     * Runs one U2-Net (or GrabCut fallback) pass over a centered [cropFrac] fraction (`1.0` full
     * frame, `0.5` 2× zoom crop) of [snap] and returns a 320×320 binary mask in sensor orientation
     * strictly covering the center crosshair, or null if the crosshair missed the object.
     */
    private fun runSingleMaskPass(
        context: Context,
        snap: AutoBoxFrameSnapshot,
        cropFrac: Double,
        onSource: (String) -> Unit,
    ): Mat? {
        val bgrSensor = yuvToBgr320Mat(snap, cropFrac)
        val upright = rotateForDisplay(bgrSensor, snap.sensorOrientation)
        if (upright !== bgrSensor) bgrSensor.release()

        val boosted = boostIfDark(upright)
        if (boosted !== upright) upright.release()

        var srcLabel = "NPU U2-Net"
        var alphaUpright: Mat? = runU2NetOnce(context, boosted)
        if (alphaUpright == null) {
            srcLabel = "GrabCut"
            alphaUpright = runGrabCutFallback(boosted)
        }
        boosted.release()
        val alphaRaw = alphaUpright ?: return null
        onSource(srcLabel)

        val cleanedUpright = cleanCenteredForegroundMask(alphaRaw)
        alphaRaw.release()
        if (cleanedUpright == null) return null

        val maskSensor = unrotateFromDisplay(cleanedUpright, snap.sensorOrientation)
        if (maskSensor !== cleanedUpright) cleanedUpright.release()
        return maskSensor
    }

    /** Places a 320×320 center-crop mask back into exact full-frame 320×320 sensor coordinates. */
    private fun embedCenterCropMask(cropMaskSensor: Mat, cropFrac: Double): Mat {
        val subSize = (MASK_SIZE * cropFrac).toInt().coerceIn(32, MASK_SIZE)
        val off = (MASK_SIZE - subSize) / 2
        val resized = Mat()
        Imgproc.resize(cropMaskSensor, resized, Size(subSize.toDouble(), subSize.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
        val full = Mat.zeros(MASK_SIZE, MASK_SIZE, CvType.CV_8UC1)
        val roi = full.submat(off, off + subSize, off, off + subSize)
        resized.copyTo(roi)
        roi.release()
        resized.release()
        return full
    }

    /**
     * Thresholds, morphologically cleans, and STRICTLY selects the foreground component covering
     * the center aiming crosshair (`±14 px` on 320×320). Never falls back to an unrelated giant
     * background object elsewhere in the frame.
     */
    private fun cleanCenteredForegroundMask(alpha: Mat): Mat? {
        val bin = Mat()
        Imgproc.threshold(alpha, bin, 128.0, 255.0, Imgproc.THRESH_BINARY)
        val totalPx = alpha.rows() * alpha.cols()
        if (Core.countNonZero(bin) < totalPx * 0.003) {
            // Retry with slightly softer threshold for low-contrast / dark objects.
            Imgproc.threshold(alpha, bin, 85.0, 255.0, Imgproc.THRESH_BINARY)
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

        val lblData = IntArray(totalPx)
        labels.get(0, 0, lblData)
        labels.release()

        // STRICT crosshair selection: only accept a foreground component that actually touches
        // the center aiming reticle (±14 px on 320x320). Never grab unrelated off-center clutter.
        val rows = alpha.rows()
        val cols = alpha.cols()
        val cxInt = cols / 2
        val cyInt = rows / 2
        val aimVotes = IntArray(numLabels)
        val radius = 14
        val r2 = radius * radius
        for (dy in -radius..radius) {
            val yy = (cyInt + dy).coerceIn(0, rows - 1)
            val rowOff = yy * cols
            for (dx in -radius..radius) {
                if (dx * dx + dy * dy > r2) continue
                val lbl = lblData[rowOff + (cxInt + dx).coerceIn(0, cols - 1)]
                if (lbl in 1 until numLabels) aimVotes[lbl]++
            }
        }
        var bestId = -1
        var bestVotes = 0
        for (id in 1 until numLabels) {
            val area = stats.get(id, Imgproc.CC_STAT_AREA)[0]
            val areaFrac = area / totalPx.toDouble()
            if (aimVotes[id] > bestVotes && areaFrac in 0.002..0.72) {
                bestVotes = aimVotes[id]
                bestId = id
            }
        }
        stats.release(); centroids.release()
        if (bestId < 0 || bestVotes < 6) {
            return null
        }

        val outBytes = ByteArray(totalPx)
        for (i in 0 until totalPx) {
            if (lblData[i] == bestId) outBytes[i] = 255.toByte()
        }
        val out = Mat(rows, cols, CvType.CV_8UC1)
        out.put(0, 0, outBytes)
        return out
    }

    /**
     * Direct pixel-centered 320x320 YUV420 -> BGR conversion over a centered [cropFrac] window
     * (`1.0` = full sensor frame, `0.5` = 2× zoom crop around the center crosshair).
     */
    private fun yuvToBgr320Mat(snap: AutoBoxFrameSnapshot, cropFrac: Double = 1.0): Mat {
        val w = snap.width
        val h = snap.height
        val y = snap.y
        val u = snap.u
        val v = snap.v
        val yStride = snap.yStride
        val uvStride = snap.uvStride
        val uvPix = snap.uvPixelStride
        val outW = MASK_SIZE
        val outH = MASK_SIZE
        val f = cropFrac.coerceIn(0.25, 1.0)
        val x0 = (1.0 - f) * 0.5 * w
        val y0 = (1.0 - f) * 0.5 * h
        val spanW = f * w
        val spanH = f * h
        val bgr = ByteArray(outW * outH * 3)
        val colLut = IntArray(outW) { x -> (x0 + (x + 0.5) * spanW / outW).toInt().coerceIn(0, w - 1) }
        val uvColLut = IntArray(outW) { x -> (colLut[x] ushr 1) * uvPix }
        var dst = 0
        for (dy in 0 until outH) {
            val row = (y0 + (dy + 0.5) * spanH / outH).toInt().coerceIn(0, h - 1)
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
        if (devicePkgReady) return true
        val marker = "$DEVICE_PKG/.version"
        val current = runShell("cat '$marker' 2>/dev/null").out.trim()
        if (current == PKG_VERSION) {
            devicePkgReady = true
            return true
        }
        val staged = runShell(
            "rm -rf '$DEVICE_PKG' && mkdir -p /data/local/tmp && " +
                "cp -r '${pkg.absolutePath}' '$DEVICE_PKG' && " +
                "chmod -R 755 '$DEVICE_PKG' && " +
                "echo -n '$PKG_VERSION' > '$DEVICE_PKG/.version'",
        )
        if (staged.code == 0) devicePkgReady = true
        return staged.code == 0
    }

    private data class ShellResult(val code: Int, val out: String)

    private fun runShell(command: String): ShellResult = runCatching {
        val process = ProcessBuilder("su", "-c", command).redirectErrorStream(true).start()
        val out = process.inputStream.bufferedReader().readText()
        ShellResult(process.waitFor(), out)
    }.getOrElse { ShellResult(-1, "shell failed: ${it.message}") }
}
