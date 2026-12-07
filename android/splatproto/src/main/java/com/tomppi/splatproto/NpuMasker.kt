package com.tomppi.splatproto

import android.content.Context
import android.util.Log
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin

/**
 * On-device object masking with U2Net on the Qualcomm HTP.
 *
 * The model is the U2Net segmentation network from Qualcomm AI Hub (w8a8), compiled to an HTP
 * v73 context binary (`models/u2net.bin`): 320x320 RGB uint8 in, 320x320 uint8 alpha out.
 * Inference runs through QAIRT's qnn-net-run, staged to /data/local/tmp with its runtime
 * libraries and started through root (an app sandbox cannot load the unsigned HTP skeleton the
 * prebuilt qnn-net-run needs).
 *
 * Pipeline, per keyframe: a full-frame pass and its mirror are averaged (flip TTA), the alpha
 * gives the object's bounding box, and a second TTA pass runs on a 1.3x-margin crop of that box
 * so the boundary is resolved at roughly 3-4x the first-pass detail. The resulting probability
 * map is guided-filtered against the frame and closed so the mask sits on the object. Tuning
 * (crop margin, threshold, guided radius) was measured on four scans against a high-quality
 * reference; the first frame reuses the reviewed seed so part edits carry into the scan.
 */
object NpuMasker {
    private const val TAG = "NpuMasker"

    /** Payload version: bumping it restages the assets both in app storage and under /data/local/tmp. */
    private const val PKG_VERSION = "splatproto-masker-v3"
    private const val ASSET_ROOT = "masker"
    private const val DEVICE_PKG = "/data/local/tmp/splatproto-masker"

    data class Result(val ok: Boolean, val message: String, val masks: Int = 0)

    /** Tunable U2Net mask parameters. The defaults are the values tuned on four captured scans. */
    data class Config(
        val tta: Boolean = true,
        val twoPass: Boolean = true,
        val cropMargin: Float = 1.35f,
        val threshold: Float = 0.55f,
        val guidedRadius: Int = 8,
        val closePx: Int = 3,
    )

    private class FrameWork(
        val index: Int,
        val file: File,
        val width: Int,
        val height: Int,
        val p1PlainIdx: Int,
        val p1MirrorIdx: Int,
        var p1Alpha: ByteArray? = null,
        var cropRect: Rect? = null,
        var p2PlainIdx: Int = -1,
        var p2MirrorIdx: Int = -1,
    )

    /** 3D world-space (metres, Z-up) object prior loaded from `rough_mesh.ply` or `scan_box.json`. */
    internal class ScenePrior(
        val pointsWorldM: FloatArray,
        val source: String,
    )

    /**
     * Masks every keyframe into `masks/<image>.png` (0 ignore, 255 keep), then the caller reconstructs.
     *
     * Stages all newly generated masks into `masks_tmp/` and swaps atomically into `masks/` ONLY
     * after masking succeeds, so pre-existing masks (e.g. instant CREStereo masks) are never wiped
     * if NPU execution fails (P2-23).
     *
     * Batches all Pass-1 inputs (and optional flips) into a single `qnn-net-run --input_list` call
     * and all Pass-2 crops into a second `--input_list` call (2 cold HTP loads total instead of 4*N).
     * When `su -c` / QNN HTP is unavailable (e.g. unrooted devices), automatically falls back to a
     * root-free OpenCV GrabCut center-prior masker seeded from `rough_mesh.ply` / `scan_box.json`
     * projection when present in `scan.dir` (Plug-in #11).
     */
    fun maskScanU2Net(
        context: Context,
        scan: Scan,
        onProgress: (Float, String) -> Unit,
        onLog: (String) -> Unit,
        seedMask: File? = null,
        config: Config = Config(),
    ): Result {
        val masksDir = File(scan.dir, "masks")
        val masksTmp = File(scan.dir, "masks_tmp")
        val work = File(context.filesDir, "masker/u2net")
        var usedRoot = false
        return runCatching {
            require(OpenCVLoader.initLocal()) { "OpenCV failed to load" }
            val images = scanImages(scan)
            require(images.isNotEmpty()) { "No keyframes" }

            val (pkg, rootErr) = tryPrepareRootQnn(context)
            if (pkg == null) {
                onLog("QNN HTP / su unavailable ($rootErr) — falling back to root-free GrabCut masker")
                return@runCatching maskScanGrabCut(scan, images, masksDir, masksTmp, onProgress, onLog, seedMask, config)
            }
            usedRoot = true
            runShell("rm -rf '" + work.absolutePath + "'")
            work.mkdirs()
            masksTmp.deleteRecursively()
            masksTmp.mkdirs()

            onLog("u2net config: tta=" + config.tta + " twoPass=" + config.twoPass +
                " cropMargin=" + config.cropMargin + " threshold=" + config.threshold +
                " guidedRadius=" + config.guidedRadius + " closePx=" + config.closePx)

            val started = System.currentTimeMillis()
            var written = 0

            // Frame 0 can reuse the reviewed seed mask directly.
            val useSeedForZero = seedMask != null && seedMask.isFile
            if (useSeedForZero && seedMask != null) {
                seedMask.copyTo(File(masksTmp, images[0].name + ".png"), overwrite = true)
                written++
                onLog("u2net frame 0 uses the reviewed seed")
                onProgress(0.05f, "Mask 1/${images.size} (seed)")
            }

            // ── Batch 1: prepare all Pass-1 320x320 RGB raw inputs ─────────────────────────
            val p1Dir = File(work, "p1").apply { mkdirs() }
            val p1Paths = ArrayList<String>(images.size * (if (config.tta) 2 else 1))
            val workItems = ArrayList<FrameWork>(images.size)

            for (i in images.indices) {
                if (i == 0 && useSeedForZero) continue
                val file = images[i]
                val bgr = Imgcodecs.imread(file.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
                if (bgr.empty()) {
                    bgr.release()
                    continue
                }
                val w = bgr.cols()
                val h = bgr.rows()
                val plainIdx = p1Paths.size
                val plainFile = File(p1Dir, "in_${i}_a.raw")
                val smallRgb = bgrTo320Rgb(bgr)
                bgr.release()
                writeRaw320Rgb(smallRgb, plainFile)
                p1Paths.add(plainFile.absolutePath)

                var mirrorIdx = -1
                if (config.tta) {
                    val flipped = Mat()
                    Core.flip(smallRgb, flipped, 1)
                    mirrorIdx = p1Paths.size
                    val mirrorFile = File(p1Dir, "in_${i}_b.raw")
                    writeRaw320Rgb(flipped, mirrorFile)
                    flipped.release()
                    p1Paths.add(mirrorFile.absolutePath)
                }
                smallRgb.release()
                workItems.add(FrameWork(i, file, w, h, plainIdx, mirrorIdx))
                onProgress(0.05f + 0.15f * (i + 1) / images.size, "Preparing Pass 1 (${i + 1}/${images.size})")
            }

            if (p1Paths.isNotEmpty()) {
                val p1List = File(p1Dir, "list.txt").apply { writeText(p1Paths.joinToString("\n") + "\n") }
                val p1Out = File(p1Dir, "out")
                onProgress(0.22f, "Running NPU Pass 1 (${p1Paths.size} inputs)…")
                val p1Res = qnnRun(pkg, "models/u2net.bin", p1List, p1Out, nativeInputs = true, nativeOutputs = true)
                if (p1Res.code != 0) {
                    runShell("rm -rf '" + work.absolutePath + "'")
                    onLog("NPU Pass 1 failed (exit ${p1Res.code}: ${p1Res.out.takeLast(120)}) — falling back to root-free GrabCut masker")
                    return@runCatching maskScanGrabCut(scan, images, masksDir, masksTmp, onProgress, onLog, seedMask, config)
                }

                for (item in workItems) {
                    item.p1Alpha = loadBatchedAlpha(p1Out, item.p1PlainIdx, item.p1MirrorIdx)
                }
                runShell("rm -rf '" + p1Dir.absolutePath + "'")
            }

            // ── Batch 2: prepare Pass-2 tight-crop inputs around Pass-1 bounding boxes ─────
            val threshInt = (config.threshold * 255f).toInt()
            val p2Dir = File(work, "p2")
            val p2Paths = ArrayList<String>(workItems.size * (if (config.tta) 2 else 1))
            val p2Out = File(p2Dir, "out")
            var p2Ok = false

            if (config.twoPass && workItems.isNotEmpty()) {
                p2Dir.mkdirs()
                workItems.forEachIndexed { idx, item ->
                    val alpha = item.p1Alpha ?: return@forEachIndexed
                    val rect = computeCropRect(alpha, item.width, item.height, threshInt, config.cropMargin)
                        ?: return@forEachIndexed
                    val bgr = Imgcodecs.imread(item.file.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
                    if (bgr.empty()) {
                        bgr.release()
                        return@forEachIndexed
                    }
                    val crop = Mat(bgr, rect)
                    val smallRgb = bgrTo320Rgb(crop)
                    crop.release()
                    bgr.release()

                    item.cropRect = rect
                    item.p2PlainIdx = p2Paths.size
                    val plainFile = File(p2Dir, "in_${item.index}_a.raw")
                    writeRaw320Rgb(smallRgb, plainFile)
                    p2Paths.add(plainFile.absolutePath)

                    if (config.tta) {
                        val flipped = Mat()
                        Core.flip(smallRgb, flipped, 1)
                        item.p2MirrorIdx = p2Paths.size
                        val mirrorFile = File(p2Dir, "in_${item.index}_b.raw")
                        writeRaw320Rgb(flipped, mirrorFile)
                        flipped.release()
                        p2Paths.add(mirrorFile.absolutePath)
                    }
                    smallRgb.release()
                    onProgress(0.45f + 0.15f * (idx + 1) / workItems.size, "Preparing Pass 2 (${idx + 1}/${workItems.size})")
                }
                if (p2Paths.isNotEmpty()) {
                    val p2List = File(p2Dir, "list.txt").apply { writeText(p2Paths.joinToString("\n") + "\n") }
                    onProgress(0.62f, "Running NPU Pass 2 (${p2Paths.size} crops)…")
                    val p2Res = qnnRun(pkg, "models/u2net.bin", p2List, p2Out, nativeInputs = true, nativeOutputs = true)
                    p2Ok = (p2Res.code == 0)
                    if (!p2Ok) {
                        onLog("u2net Pass 2 failed (exit ${p2Res.code}), falling back to Pass 1 alphas")
                    }
                }
            }

            // ── Finalize guided-filtered masks into masksTmp/ ──────────────────────────────
            val threshold = threshInt.toDouble()
            workItems.forEachIndexed { idx, item ->
                val p1Bytes = item.p1Alpha
                if (p1Bytes == null) {
                    onLog("u2net frame ${item.index} failed")
                    return@forEachIndexed
                }
                val frameStart = System.currentTimeMillis()
                val bgr = Imgcodecs.imread(item.file.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
                if (bgr.empty()) {
                    bgr.release()
                    return@forEachIndexed
                }
                val p2Bytes = if (p2Ok && item.p2PlainIdx >= 0) {
                    loadBatchedAlpha(p2Out, item.p2PlainIdx, item.p2MirrorIdx)
                } else null
                val mask = assembleMaskFromAlphas(bgr, p1Bytes, p2Bytes, item.cropRect, threshold, config)
                if (mask != null) {
                    val out = File(masksTmp, item.file.name + ".png")
                    if (Imgcodecs.imwrite(out.absolutePath, mask)) {
                        written++
                        val area = Core.countNonZero(mask).toDouble() / (bgr.cols().toDouble() * bgr.rows())
                        onLog("u2net frame ${item.index} mask ${String.format(Locale.US, "%.1f", area * 100)}% " +
                            "${System.currentTimeMillis() - frameStart} ms")
                    }
                    mask.release()
                } else {
                    onLog("u2net frame ${item.index} refine failed")
                }
                bgr.release()
                onProgress(0.70f + 0.28f * (idx + 1) / workItems.size.coerceAtLeast(1), "Refining mask ${idx + 1}/${workItems.size}")
            }

            runShell("rm -rf '" + work.absolutePath + "'")
            require(written > 0) { "No masks produced (0/${images.size})" }

            // Atomically swap staged masks_tmp/ into masks/ only after success (never wiping old masks on error).
            swapStagedMasksDir(scan.dir, masksTmp, masksDir)

            val elapsed = System.currentTimeMillis() - started
            onLog("u2net masked $written/${images.size} in $elapsed ms (" +
                "${if (images.isEmpty()) 0 else elapsed / images.size} ms/frame, batched)")
            Result(true, "Masked $written/${images.size}", written)
        }.getOrElse { error ->
            runCatching { masksTmp.deleteRecursively() }
            if (usedRoot) {
                runCatching { runShell("rm -rf '" + work.absolutePath + "'") }
            } else {
                runCatching { work.deleteRecursively() }
            }
            Log.e(TAG, "u2net masking failed", error)
            onLog("u2net masking failed: " + (error.message ?: error.toString()))
            Result(false, error.message ?: "u2net masking failed")
        }
    }

    private fun swapStagedMasksDir(scanDir: File, masksTmp: File, masksDir: File) {
        val backup = File(scanDir, "masks_prev_tmp")
        backup.deleteRecursively()
        val hadExisting = masksDir.exists()
        if (hadExisting) {
            if (!masksDir.renameTo(backup)) {
                // Fallback if rename is unavailable: copy into place only after full staging succeeded.
                masksDir.mkdirs()
                val newFiles = masksTmp.listFiles()?.filter { it.isFile && it.name.endsWith(".png") }.orEmpty()
                val newNames = newFiles.mapTo(HashSet()) { it.name }
                for (f in newFiles) {
                    f.copyTo(File(masksDir, f.name), overwrite = true)
                }
                masksDir.listFiles()?.forEach { old ->
                    if (old.isFile && old.name.endsWith(".png") && old.name !in newNames) old.delete()
                }
                masksTmp.deleteRecursively()
                return
            }
        }
        if (masksTmp.renameTo(masksDir)) {
            if (hadExisting) backup.deleteRecursively()
        } else {
            if (hadExisting && !masksDir.exists()) backup.renameTo(masksDir)
            masksTmp.deleteRecursively()
            error("Could not atomically swap staged masks into ${masksDir.absolutePath}")
        }
    }

    private fun bgrTo320Rgb(bgr: Mat): Mat {
        val small = Mat()
        Imgproc.resize(bgr, small, Size(320.0, 320.0), 0.0, 0.0, Imgproc.INTER_AREA)
        val rgb = Mat()
        Imgproc.cvtColor(small, rgb, Imgproc.COLOR_BGR2RGB)
        small.release()
        return rgb
    }

    private fun writeRaw320Rgb(rgb320: Mat, outFile: File) {
        val bytes = ByteArray(320 * 320 * 3)
        rgb320.get(0, 0, bytes)
        outFile.writeBytes(bytes)
    }

    private fun loadBatchedAlpha(outDir: File, plainIdx: Int, mirrorIdx: Int): ByteArray? {
        val plainFile = File(outDir, "Result_$plainIdx/mask_native.raw")
        if (!plainFile.isFile) return null
        val plain = plainFile.readBytes()
        if (plain.size < 320 * 320) return null
        if (mirrorIdx < 0) return if (plain.size == 320 * 320) plain else plain.copyOf(320 * 320)
        val mirrorFile = File(outDir, "Result_$mirrorIdx/mask_native.raw")
        if (!mirrorFile.isFile) return null
        val mirror = mirrorFile.readBytes()
        if (mirror.size < 320 * 320) return null
        // Mirror horizontally back and average 0.5 * (plain + mirroredBack) in pure JVM bytes.
        val avg = ByteArray(320 * 320)
        for (y in 0 until 320) {
            val rowOff = y * 320
            for (x in 0 until 320) {
                val p = plain[rowOff + x].toInt() and 0xFF
                val m = mirror[rowOff + (319 - x)].toInt() and 0xFF
                avg[rowOff + x] = ((p + m) ushr 1).toByte()
            }
        }
        return avg
    }

    private fun computeCropRect(
        alpha320: ByteArray,
        width: Int,
        height: Int,
        threshInt: Int,
        cropMargin: Float,
    ): Rect? {
        var minX = 320; var minY = 320; var maxX = -1; var maxY = -1
        for (y in 0 until 320) {
            val rowOff = y * 320
            for (x in 0 until 320) {
                if ((alpha320[rowOff + x].toInt() and 0xFF) > threshInt) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        if (maxX < 0) return null
        val sx = width.toDouble() / 320.0
        val sy = height.toDouble() / 320.0
        val side = ((cropMargin - 1f) / 2f).coerceAtLeast(0f)
        val marginX = (((maxX - minX + 1) * sx) * side).toInt().coerceAtLeast(12)
        val marginY = (((maxY - minY + 1) * sy) * side).toInt().coerceAtLeast(12)
        var x0 = (minX * sx).toInt() - marginX
        var y0 = (minY * sy).toInt() - marginY
        var x1 = (maxX * sx).toInt() + marginX
        var y1 = (maxY * sy).toInt() + marginY
        x0 = x0.coerceIn(0, maxOf(0, width - 64))
        y0 = y0.coerceIn(0, maxOf(0, height - 64))
        x1 = x1.coerceIn(minOf(width, x0 + 64), width)
        y1 = y1.coerceIn(minOf(height, y0 + 64), height)
        return Rect(x0, y0, x1 - x0, y1 - y0)
    }

    private fun assembleMaskFromAlphas(
        bgr: Mat,
        p1Bytes: ByteArray,
        p2Bytes: ByteArray?,
        cropRect: Rect?,
        threshold: Double,
        config: Config,
    ): Mat? = runCatching {
        val width = bgr.cols()
        val height = bgr.rows()
        val maskFull = Mat(height, width, CvType.CV_8UC1, Scalar(0.0))
        if (p2Bytes != null && cropRect != null) {
            val second = Mat(320, 320, CvType.CV_8UC1).apply { put(0, 0, p2Bytes) }
            val bin = Mat()
            Imgproc.threshold(second, bin, threshold, 255.0, Imgproc.THRESH_BINARY)
            second.release()
            val big = Mat()
            Imgproc.resize(bin, big, Size(cropRect.width.toDouble(), cropRect.height.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
            bin.release()
            val roi = maskFull.submat(cropRect)
            big.copyTo(roi)
            roi.release()
            big.release()
        }
        if (Core.countNonZero(maskFull) == 0) {
            val first = Mat(320, 320, CvType.CV_8UC1).apply { put(0, 0, p1Bytes) }
            val bin = Mat()
            Imgproc.threshold(first, bin, threshold, 255.0, Imgproc.THRESH_BINARY)
            first.release()
            val big = Mat()
            Imgproc.resize(bin, big, Size(width.toDouble(), height.toDouble()), 0.0, 0.0, Imgproc.INTER_NEAREST)
            bin.release()
            big.copyTo(maskFull)
            big.release()
        }
        val prob = Mat()
        maskFull.convertTo(prob, CvType.CV_32FC1, 1.0 / 255.0)
        maskFull.release()
        val refined = guidedRefine(bgr, prob, config.guidedRadius)
        prob.release()
        if (config.closePx > 1) {
            val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(config.closePx.toDouble(), config.closePx.toDouble()))
            Imgproc.morphologyEx(refined, refined, Imgproc.MORPH_CLOSE, kernel)
            kernel.release()
        }
        refined
    }.getOrNull()

    /**
     * Flip test-time augmentation for one U2Net pass, batched into a single `qnn-net-run` invocation
     * (1 or 2 entries in `--input_list`) so even single-frame seed segmentation halves HTP cold loads.
     */
    private fun u2netAlphaTTA(pkg: File, bgr: Mat, work: File, tag: String, config: Config): ByteArray? = runCatching {
        val dir = File(work, tag)
        runShell("rm -rf '" + dir.absolutePath + "'")
        dir.mkdirs()
        val smallRgb = bgrTo320Rgb(bgr)
        val plainFile = File(dir, "in_a.raw")
        writeRaw320Rgb(smallRgb, plainFile)
        val paths = ArrayList<String>(2).apply { add(plainFile.absolutePath) }
        var mirrorIdx = -1
        if (config.tta) {
            val flipped = Mat()
            Core.flip(smallRgb, flipped, 1)
            val mirrorFile = File(dir, "in_b.raw")
            writeRaw320Rgb(flipped, mirrorFile)
            flipped.release()
            mirrorIdx = 1
            paths.add(mirrorFile.absolutePath)
        }
        smallRgb.release()
        val list = File(dir, "list.txt").apply { writeText(paths.joinToString("\n") + "\n") }
        val outDir = File(dir, "out")
        val res = qnnRun(pkg, "models/u2net.bin", list, outDir, nativeInputs = true, nativeOutputs = true)
        if (res.code != 0) return null
        loadBatchedAlpha(outDir, 0, mirrorIdx)
    }.getOrNull()

    /**
     * U2Net mask for one frame (used for interactive first-frame seed preview). Runs Pass 1 and
     * optional Pass 2 crop, each batching flip-TTA inside a single `qnn-net-run` call.
     */
    private fun u2netTwoPassMask(bgr: Mat, pkg: File, work: File, tag: String, config: Config): Mat? = runCatching {
        val p1 = u2netAlphaTTA(pkg, bgr, work, tag + "_p1", config) ?: return null
        val threshInt = (config.threshold * 255f).toInt()
        val cropRect = if (config.twoPass) {
            computeCropRect(p1, bgr.cols(), bgr.rows(), threshInt, config.cropMargin)
        } else null
        val p2 = if (cropRect != null) {
            val crop = Mat(bgr, cropRect)
            val res = u2netAlphaTTA(pkg, crop, work, tag + "_p2", config)
            crop.release()
            res
        } else null
        assembleMaskFromAlphas(bgr, p1, p2, cropRect, threshInt.toDouble(), config)
    }.getOrNull()

    /**
     * Runs two-pass U2Net on the first keyframe and returns the seed mask and its area.
     * Automatically falls back to the root-free GrabCut center-prior masker on unrooted devices.
     */
    fun u2netSegmentFirstFrame(
        context: Context,
        scan: Scan,
        onLog: (String) -> Unit,
        config: Config = Config(),
    ): Pair<File, Float>? = runCatching {
        require(OpenCVLoader.initLocal()) { "OpenCV failed to load" }
        val images = scanImages(scan)
        require(images.isNotEmpty()) { "No keyframes" }
        val file = images[0]
        val bgr = Imgcodecs.imread(file.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
        if (bgr.empty()) {
            bgr.release()
            return null
        }
        val width = bgr.cols()
        val height = bgr.rows()
        val work = File(context.filesDir, "masker/u2net_auto")
        var usedRoot = false
        try {
            val (pkg, rootErr) = tryPrepareRootQnn(context)
            var mask: Mat? = null
            var label = "u2net"
            if (pkg != null) {
                usedRoot = true
                runShell("rm -rf '" + work.absolutePath + "'")
                work.mkdirs()
                mask = u2netTwoPassMask(bgr, pkg, work, "seed", config)
            } else {
                onLog("QNN HTP / su unavailable ($rootErr) — using root-free GrabCut seed")
            }
            if (mask == null) {
                val loaded = scan.load()
                val prior = loadScenePrior(scan.dir)
                val imgMeta = loaded?.images?.firstOrNull { it.file == file.name }
                val camIntr = loaded?.cameras?.firstOrNull { it.index == (imgMeta?.camera ?: 0) }?.intr
                    ?: loaded?.cameras?.firstOrNull()?.intr
                val rect = computeGrabCutRectPx(width, height, prior, imgMeta?.vioPose, camIntr)
                mask = grabCutMaskFrame(bgr, rect, config) ?: return null
                label = "grabcut(${prior?.source ?: "center"})"
            }
            val seedDir = File(context.filesDir, "masker").apply { mkdirs() }
            val seed = File(seedDir, "u2net_seed.png")
            Imgcodecs.imwrite(seed.absolutePath, mask)
            val area = Core.countNonZero(mask).toDouble() / (width * height)
            onLog("$label seed area " + String.format(Locale.US, "%.1f", area * 100) + "%")
            mask.release()
            seed to area.toFloat()
        } finally {
            bgr.release()
            if (usedRoot) {
                runCatching { runShell("rm -rf '" + work.absolutePath + "'") }
            } else {
                runCatching { work.deleteRecursively() }
            }
        }
    }.getOrElse { error ->
        Log.e(TAG, "u2net seed failed", error)
        onLog("u2net seed failed: " + (error.message ?: error.toString()))
        null
    }

    // --------------------------------------------------- Root-free GrabCut fallback (Plug-in #11)

    private fun tryPrepareRootQnn(context: Context): Pair<File?, String?> {
        return try {
            val pkg = stageAssets(context)
            ensureDevicePkg(pkg)
            pkg to null
        } catch (t: Throwable) {
            null to (t.message ?: t.javaClass.simpleName)
        }
    }

    /**
     * Root-free OpenCV GrabCut foreground masker fallback:
     * - Projects `rough_mesh.ply` or `scan_box.json` from `scan.dir` via each frame's `vioPose`
     *   and calibrated intrinsics when available, else uses a clean centered 72% GrabCut ROI.
     * - Runs GrabCut at <= 320 px working resolution, keeps the central foreground component(s),
     *   and applies the same full-res guided filter + morphological closing as U2Net.
     */
    private fun maskScanGrabCut(
        scan: Scan,
        images: List<File>,
        masksDir: File,
        masksTmp: File,
        onProgress: (Float, String) -> Unit,
        onLog: (String) -> Unit,
        seedMask: File?,
        config: Config,
    ): Result {
        val started = System.currentTimeMillis()
        masksTmp.deleteRecursively()
        masksTmp.mkdirs()

        val loaded = scan.load()
        val imagesByName = loaded?.images?.associateBy { it.file }.orEmpty()
        val camsByIdx = loaded?.cameras?.associateBy { it.index }.orEmpty()
        val fallbackIntr = loaded?.cameras?.firstOrNull()?.intr
        val prior = loadScenePrior(scan.dir)
        onLog("grabcut fallback started (prior=${prior?.source ?: "center-rect"}, frames=${images.size})")

        var written = 0
        val useSeedForZero = seedMask != null && seedMask.isFile
        if (useSeedForZero && seedMask != null) {
            seedMask.copyTo(File(masksTmp, images[0].name + ".png"), overwrite = true)
            written++
            onLog("grabcut frame 0 uses the reviewed seed")
            onProgress(0.05f, "GrabCut 1/${images.size} (seed)")
        }

        for (i in images.indices) {
            if (i == 0 && useSeedForZero) continue
            val frameStart = System.currentTimeMillis()
            val file = images[i]
            val bgr = Imgcodecs.imread(file.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
            if (bgr == null || bgr.empty()) {
                bgr?.release()
                continue
            }
            try {
                val w = bgr.cols()
                val h = bgr.rows()
                val imgMeta = imagesByName[file.name]
                val camIntr = imgMeta?.let { camsByIdx[it.camera]?.intr } ?: fallbackIntr
                val rect = computeGrabCutRectPx(w, h, prior, imgMeta?.vioPose, camIntr)
                val mask = grabCutMaskFrame(bgr, rect, config)
                if (mask != null) {
                    val out = File(masksTmp, file.name + ".png")
                    if (Imgcodecs.imwrite(out.absolutePath, mask)) {
                        written++
                        val area = Core.countNonZero(mask).toDouble() / (w.toDouble() * h.toDouble())
                        onLog("grabcut frame $i mask ${String.format(Locale.US, "%.1f", area * 100)}% " +
                            "${System.currentTimeMillis() - frameStart} ms")
                    }
                    mask.release()
                } else {
                    onLog("grabcut frame $i failed")
                }
            } finally {
                bgr.release()
            }
            onProgress(0.05f + 0.93f * (i + 1) / images.size.coerceAtLeast(1), "GrabCut ${i + 1}/${images.size}")
        }

        require(written > 0) { "GrabCut produced no masks (0/${images.size})" }
        swapStagedMasksDir(scan.dir, masksTmp, masksDir)

        val elapsed = System.currentTimeMillis() - started
        onLog("grabcut masked $written/${images.size} in $elapsed ms (" +
            "${if (images.isEmpty()) 0 else elapsed / images.size} ms/frame, prior=${prior?.source ?: "center"})")
        return Result(true, "Masked $written/${images.size} (GrabCut)", written)
    }

    /**
     * Loads a 3D world-space foreground prior from `scanDir/rough_mesh.ply` (preferred) or
     * `scanDir/scan_box.json` (fallback). Pure JVM (no native OpenCV dependency).
     */
    internal fun loadScenePrior(scanDir: File): ScenePrior? {
        val roughPly = File(scanDir, "rough_mesh.ply")
        if (roughPly.isFile && roughPly.length() > 32L) {
            val pts = readPlyVerticesM(roughPly, maxPoints = 4096)
            if (pts != null && pts.size >= 12) {
                return ScenePrior(pts, "rough_mesh.ply")
            }
        }
        val scanBox = File(scanDir, "scan_box.json")
        if (scanBox.isFile && scanBox.length() > 2L) {
            val pts = readScanBoxPointsM(scanBox)
            if (pts != null && pts.size >= 12) {
                return ScenePrior(pts, "scan_box.json")
            }
        }
        return null
    }

    /**
     * Parses `scan_box.json` (both `easyscanner.scan_box.v1` with `half_x/y/z` or `half_extents_m`
     * and legacy `{wx, wy, wz, sx, sy, sz}`) into a 27-point (3x3x3) world-space point cloud (metres).
     */
    internal fun readScanBoxPointsM(file: File): FloatArray? = runCatching {
        val o = JSONObject(file.readText())
        val cArr = o.optJSONArray("center_m")
        val wx = if (cArr != null && cArr.length() >= 3) cArr.optDouble(0, Double.NaN) else o.optDouble("wx", Double.NaN)
        val wy = if (cArr != null && cArr.length() >= 3) cArr.optDouble(1, Double.NaN) else o.optDouble("wy", Double.NaN)
        val wz = if (cArr != null && cArr.length() >= 3) cArr.optDouble(2, Double.NaN) else o.optDouble("wz", Double.NaN)
        if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) return@runCatching null

        val hArr = o.optJSONArray("half_extents_m")
        val hx = when {
            hArr != null && hArr.length() >= 3 -> hArr.optDouble(0, Double.NaN)
            o.has("half_x") -> o.optDouble("half_x", Double.NaN)
            o.has("sx") -> o.optDouble("sx", Double.NaN) * 0.5
            else -> Double.NaN
        }
        val hy = when {
            hArr != null && hArr.length() >= 3 -> hArr.optDouble(1, Double.NaN)
            o.has("half_y") -> o.optDouble("half_y", Double.NaN)
            o.has("sy") -> o.optDouble("sy", Double.NaN) * 0.5
            else -> Double.NaN
        }
        val hz = when {
            hArr != null && hArr.length() >= 3 -> hArr.optDouble(2, Double.NaN)
            o.has("half_z") -> o.optDouble("half_z", Double.NaN)
            o.has("sz") -> o.optDouble("sz", Double.NaN) * 0.5
            else -> Double.NaN
        }
        if (!hx.isFinite() || !hy.isFinite() || !hz.isFinite() || hx <= 1e-4 || hy <= 1e-4 || hz <= 1e-4) {
            return@runCatching null
        }
        val yaw = o.optDouble("yaw_rad", 0.0).takeIf { it.isFinite() } ?: 0.0
        val cy = cos(yaw)
        val sy = sin(yaw)
        val out = FloatArray(27 * 3)
        var k = 0
        for (ix in -1..1) {
            val lx = ix * hx
            for (iy in -1..1) {
                val ly = iy * hy
                val dx = cy * lx - sy * ly
                val dy = sy * lx + cy * ly
                for (iz in -1..1) {
                    out[k++] = (wx + dx).toFloat()
                    out[k++] = (wy + dy).toFloat()
                    out[k++] = (wz + iz * hz).toFloat()
                }
            }
        }
        out
    }.getOrNull()

    /**
     * Reads up to [maxPoints] `(x, y, z)` vertices from a binary little-endian or ASCII PLY
     * (such as `rough_mesh.ply`, 27 bytes/vertex). Pure JVM (no native dependencies).
     */
    internal fun readPlyVerticesM(file: File, maxPoints: Int = 4096): FloatArray? = runCatching {
        val raw = BufferedInputStream(FileInputStream(file)).use { it.readBytes() }
        val lf = "end_header\n".toByteArray(Charsets.US_ASCII)
        val crlf = "end_header\r\n".toByteArray(Charsets.US_ASCII)
        fun findMarker(needle: ByteArray): Int {
            outer@ for (i in 0..(raw.size - needle.size)) {
                for (j in needle.indices) if (raw[i + j] != needle[j]) continue@outer
                return i
            }
            return -1
        }
        var hdrEnd = findMarker(lf)
        var dataOff = if (hdrEnd >= 0) hdrEnd + lf.size else -1
        if (hdrEnd < 0) {
            hdrEnd = findMarker(crlf)
            dataOff = if (hdrEnd >= 0) hdrEnd + crlf.size else -1
        }
        if (hdrEnd < 0 || dataOff < 0) return@runCatching null

        val header = String(raw, 0, hdrEnd, Charsets.US_ASCII)
        val isBinaryLe = header.contains("format binary_little_endian")
        val isAscii = header.contains("format ascii")
        if (!isBinaryLe && !isAscii) return@runCatching null

        var vertexCount = 0
        var inVertex = false
        var stride = 0
        var offX = -1; var offY = -1; var offZ = -1
        var xDouble = false; var yDouble = false; var zDouble = false
        var colX = -1; var colY = -1; var colZ = -1
        var colIdx = 0

        fun typeBytes(t: String): Int = when (t) {
            "char", "uchar", "int8", "uint8" -> 1
            "short", "ushort", "int16", "uint16" -> 2
            "int", "uint", "float", "int32", "uint32", "float32" -> 4
            "double", "float64" -> 8
            else -> 0
        }

        for (rawLine in header.lineSequence()) {
            val line = rawLine.trim()
            if (line.startsWith("element ")) {
                val p = line.split(Regex("\\s+"))
                inVertex = p.size >= 3 && p[1] == "vertex"
                if (inVertex) vertexCount = p[2].toIntOrNull() ?: 0
            } else if (inVertex && line.startsWith("property ") && !line.startsWith("property list")) {
                val p = line.split(Regex("\\s+"))
                if (p.size >= 3) {
                    val sz = typeBytes(p[1])
                    val isDbl = p[1] == "double" || p[1] == "float64"
                    when (p[2]) {
                        "x" -> { offX = stride; xDouble = isDbl; colX = colIdx }
                        "y" -> { offY = stride; yDouble = isDbl; colY = colIdx }
                        "z" -> { offZ = stride; zDouble = isDbl; colZ = colIdx }
                    }
                    stride += sz
                    colIdx++
                }
            }
        }
        if (vertexCount <= 0) return@runCatching null
        val step = max(1, (vertexCount + maxPoints - 1) / maxPoints)

        if (isBinaryLe) {
            if (stride <= 0 || offX < 0 || offY < 0 || offZ < 0) return@runCatching null
            if (dataOff.toLong() + vertexCount.toLong() * stride.toLong() > raw.size.toLong()) return@runCatching null
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val out = FloatArray(((vertexCount + step - 1) / step) * 3)
            var n = 0
            var i = 0
            while (i < vertexCount) {
                val base = dataOff + i * stride
                val x = if (xDouble) bb.getDouble(base + offX).toFloat() else bb.getFloat(base + offX)
                val y = if (yDouble) bb.getDouble(base + offY).toFloat() else bb.getFloat(base + offY)
                val z = if (zDouble) bb.getDouble(base + offZ).toFloat() else bb.getFloat(base + offZ)
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    out[n++] = x; out[n++] = y; out[n++] = z
                }
                i += step
            }
            if (n == out.size) out else out.copyOf(n)
        } else {
            if (colX < 0 || colY < 0 || colZ < 0) return@runCatching null
            val body = String(raw, dataOff, raw.size - dataOff, Charsets.US_ASCII)
            val out = FloatArray(((vertexCount + step - 1) / step) * 3)
            var n = 0
            var idx = 0
            val maxCol = maxOf(colX, colY, colZ)
            for (line in body.lineSequence()) {
                if (idx >= vertexCount) break
                val s = line.trim()
                if (s.isEmpty()) continue
                if (idx % step == 0) {
                    val p = s.split(Regex("\\s+"))
                    if (p.size > maxCol) {
                        val x = p[colX].toFloatOrNull()
                        val y = p[colY].toFloatOrNull()
                        val z = p[colZ].toFloatOrNull()
                        if (x != null && y != null && z != null && x.isFinite() && y.isFinite() && z.isFinite()) {
                            out[n++] = x; out[n++] = y; out[n++] = z
                        }
                    }
                }
                idx++
            }
            if (n == out.size) out else out.copyOf(n)
        }
    }.getOrNull()

    /**
     * Projects [prior] 3D points into a frame using world->camera [vioPose] and [intr] to build a
     * `[x, y, width, height]` GrabCut ROI rectangle in `(imgW, imgH)` pixels. Falls back to a clean
     * centered GrabCut rect (central 72%) when no prior/pose exists or projection is out of bounds.
     */
    internal fun computeGrabCutRectPx(
        imgW: Int,
        imgH: Int,
        prior: ScenePrior?,
        vioPose: DoubleArray?,
        intr: Intrinsics?,
        padFrac: Double = 0.12,
    ): IntArray {
        val mx = (imgW * 0.14).roundToInt().coerceIn(2, max(2, imgW / 3))
        val my = (imgH * 0.14).roundToInt().coerceIn(2, max(2, imgH / 3))
        val centered = intArrayOf(mx, my, (imgW - 2 * mx).coerceAtLeast(4), (imgH - 2 * my).coerceAtLeast(4))

        if (prior == null || vioPose == null || vioPose.size < 16 || intr == null ||
            intr.fx <= 1.0 || intr.fy <= 1.0 || imgW < 16 || imgH < 16
        ) {
            return centered
        }
        for (i in 0 until 12) if (!vioPose[i].isFinite()) return centered

        val scaledIntr = if (intr.width > 0 && intr.height > 0 && (intr.width != imgW || intr.height != imgH)) {
            val sx = imgW.toDouble() / intr.width.toDouble()
            val sy = imgH.toDouble() / intr.height.toDouble()
            intr.copy(
                width = imgW,
                height = imgH,
                fx = intr.fx * sx,
                fy = intr.fy * sy,
                cx = (intr.cx + 0.5) * sx - 0.5,
                cy = (intr.cy + 0.5) * sy - 0.5,
            )
        } else {
            intr
        }

        val pts = prior.pointsWorldM
        val n = pts.size / 3
        val uv = DoubleArray(2)
        var minU = Double.POSITIVE_INFINITY
        var maxU = Double.NEGATIVE_INFINITY
        var minV = Double.POSITIVE_INFINITY
        var maxV = Double.NEGATIVE_INFINITY
        var hits = 0

        for (i in 0 until n) {
            val wx = pts[i * 3].toDouble()
            val wy = pts[i * 3 + 1].toDouble()
            val wz = pts[i * 3 + 2].toDouble()
            val cx = vioPose[0] * wx + vioPose[1] * wy + vioPose[2] * wz + vioPose[3]
            val cy = vioPose[4] * wx + vioPose[5] * wy + vioPose[6] * wz + vioPose[7]
            val cz = vioPose[8] * wx + vioPose[9] * wy + vioPose[10] * wz + vioPose[11]
            if (cz <= 0.05) continue
            if (!LaserMvsFusion.projectDistorted(cx, cy, cz, scaledIntr, uv, minZ = 0.05)) continue
            val u = uv[0]
            val v = uv[1]
            if (u < -imgW * 0.25 || u > imgW * 1.25 || v < -imgH * 0.25 || v > imgH * 1.25) continue
            val cu = u.coerceIn(0.0, (imgW - 1).toDouble())
            val cv = v.coerceIn(0.0, (imgH - 1).toDouble())
            if (cu < minU) minU = cu
            if (cu > maxU) maxU = cu
            if (cv < minV) minV = cv
            if (cv > maxV) maxV = cv
            hits++
        }
        if (hits < 4) return centered

        val bw = max(16.0, maxU - minU)
        val bh = max(16.0, maxV - minV)
        val px = max(6.0, bw * padFrac)
        val py = max(6.0, bh * padFrac)
        val x0 = (minU - px).roundToInt().coerceIn(2, max(2, imgW - 18))
        val y0 = (minV - py).roundToInt().coerceIn(2, max(2, imgH - 18))
        val x1 = (maxU + px).roundToInt().coerceIn(min(imgW - 2, x0 + 16), max(4, imgW - 2))
        val y1 = (maxV + py).roundToInt().coerceIn(min(imgH - 2, y0 + 16), max(4, imgH - 2))
        val rw = x1 - x0
        val rh = y1 - y0
        val areaFrac = (rw.toDouble() * rh.toDouble()) / (imgW.toDouble() * imgH.toDouble())
        if (rw < 16 || rh < 16 || areaFrac < 0.02 || areaFrac > 0.96) {
            return centered
        }
        return intArrayOf(x0, y0, rw, rh)
    }

    private fun grabCutMaskFrame(bgr: Mat, rectFull: IntArray, config: Config): Mat? = runCatching {
        val w = bgr.cols()
        val h = bgr.rows()
        if (w < 16 || h < 16) return@runCatching null
        val scale = min(1.0, 320.0 / max(w, h).toDouble())
        val sw = (w * scale).roundToInt().coerceAtLeast(32)
        val sh = (h * scale).roundToInt().coerceAtLeast(32)

        val small = Mat()
        val gcMask = Mat(sh, sw, CvType.CV_8UC1, Scalar(Imgproc.GC_BGD.toDouble()))
        val bgdModel = Mat()
        val fgdModel = Mat()
        val binSmall = Mat(sh, sw, CvType.CV_8UC1, Scalar(0.0))
        val labels = Mat()
        val stats = Mat()
        val centroids = Mat()
        val cleanSmall = Mat(sh, sw, CvType.CV_8UC1, Scalar(0.0))
        val maskFull = Mat()
        val prob = Mat()
        try {
            Imgproc.resize(bgr, small, Size(sw.toDouble(), sh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
            val rx = (rectFull[0] * scale).roundToInt().coerceIn(1, max(1, sw - 10))
            val ry = (rectFull[1] * scale).roundToInt().coerceIn(1, max(1, sh - 10))
            val rw = (rectFull[2] * scale).roundToInt().coerceIn(8, max(8, sw - 1 - rx))
            val rh = (rectFull[3] * scale).roundToInt().coerceIn(8, max(8, sh - 1 - ry))
            val rect = Rect(rx, ry, rw, rh)

            Imgproc.grabCut(small, gcMask, rect, bgdModel, fgdModel, 4, Imgproc.GC_INIT_WITH_RECT)

            val gcBytes = ByteArray(sw * sh)
            gcMask.get(0, 0, gcBytes)
            val binBytes = ByteArray(sw * sh)
            val fgd = Imgproc.GC_FGD.toByte()
            val prFgd = Imgproc.GC_PR_FGD.toByte()
            for (i in gcBytes.indices) {
                if (gcBytes[i] == fgd || gcBytes[i] == prFgd) {
                    binBytes[i] = 255.toByte()
                }
            }
            binSmall.put(0, 0, binBytes)

            // Retain the primary foreground component(s) inside the ROI to suppress edge noise.
            val compCount = Imgproc.connectedComponentsWithStats(binSmall, labels, stats, centroids)
            val roiCx = rx + rw * 0.5
            val roiCy = ry + rh * 0.5
            var bestId = -1
            var bestScore = -1.0
            val compAreas = IntArray(compCount)
            for (id in 1 until compCount) {
                val area = stats.get(id, Imgproc.CC_STAT_AREA)[0].toInt()
                compAreas[id] = area
                if (area < 16) continue
                val cx = centroids.get(id, 0)[0]
                val cy = centroids.get(id, 1)[0]
                val dx = (cx - roiCx) / max(1.0, rw * 0.5)
                val dy = (cy - roiCy) / max(1.0, rh * 0.5)
                val score = area.toDouble() / (1.0 + 1.5 * (dx * dx + dy * dy))
                if (score > bestScore) {
                    bestScore = score
                    bestId = id
                }
            }
            if (bestId > 0) {
                val keepAreaMin = max(16, (compAreas[bestId] * 0.15).toInt())
                val keepIds = BooleanArray(compCount)
                keepIds[bestId] = true
                for (id in 1 until compCount) {
                    if (compAreas[id] >= keepAreaMin) {
                        val cx = centroids.get(id, 0)[0]
                        val cy = centroids.get(id, 1)[0]
                        if (cx >= rx && cx <= rx + rw && cy >= ry && cy <= ry + rh) {
                            keepIds[id] = true
                        }
                    }
                }
                val lblData = IntArray(sw * sh)
                labels.get(0, 0, lblData)
                val outSmall = ByteArray(sw * sh)
                for (i in lblData.indices) {
                    val id = lblData[i]
                    if (id in 1 until compCount && keepIds[id]) outSmall[i] = 255.toByte()
                }
                cleanSmall.put(0, 0, outSmall)
            } else {
                binSmall.copyTo(cleanSmall)
            }

            // Guard against degenerate empty/all-white GrabCut results on flat backgrounds.
            val areaFrac = Core.countNonZero(cleanSmall).toDouble() / (sw.toDouble() * sh.toDouble())
            if (areaFrac < 0.005 || areaFrac > 0.96) {
                cleanSmall.setTo(Scalar(0.0))
                Imgproc.ellipse(
                    cleanSmall,
                    Point(rx + rw * 0.5, ry + rh * 0.5),
                    Size(max(4.0, rw * 0.42), max(4.0, rh * 0.42)),
                    0.0, 0.0, 360.0,
                    Scalar(255.0),
                    -1,
                )
            }

            Imgproc.resize(cleanSmall, maskFull, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
            maskFull.convertTo(prob, CvType.CV_32FC1, 1.0 / 255.0)
            val refined = guidedRefine(bgr, prob, config.guidedRadius)
            if (config.closePx > 1) {
                val kernel = Imgproc.getStructuringElement(
                    Imgproc.MORPH_ELLIPSE,
                    Size(config.closePx.toDouble(), config.closePx.toDouble()),
                )
                try {
                    Imgproc.morphologyEx(refined, refined, Imgproc.MORPH_CLOSE, kernel)
                } finally {
                    kernel.release()
                }
            }
            refined
        } finally {
            small.release()
            gcMask.release()
            bgdModel.release()
            fgdModel.release()
            binSmall.release()
            labels.release()
            stats.release()
            centroids.release()
            cleanSmall.release()
            maskFull.release()
            prob.release()
        }
    }.getOrNull()

    /** Guided filter of the low-resolution probability map against the frame's grey levels. */
    private fun guidedRefine(bgr: Mat, prob: Mat, radius: Int = 8): Mat {
        val eps = 1e-3
        val ksize = Size((2 * radius + 1).toDouble(), (2 * radius + 1).toDouble())
        val gray = Mat()
        Imgproc.cvtColor(bgr, gray, Imgproc.COLOR_BGR2GRAY)
        val guide = Mat()
        gray.convertTo(guide, CvType.CV_32FC1, 1.0 / 255.0)
        val meanI = Mat(); val meanP = Mat(); val meanII = Mat(); val meanIP = Mat()
        Imgproc.boxFilter(guide, meanI, CvType.CV_32FC1, ksize)
        Imgproc.boxFilter(prob, meanP, CvType.CV_32FC1, ksize)
        val sq = Mat(); Core.multiply(guide, guide, sq)
        Imgproc.boxFilter(sq, meanII, CvType.CV_32FC1, ksize)
        val gp = Mat(); Core.multiply(guide, prob, gp)
        Imgproc.boxFilter(gp, meanIP, CvType.CV_32FC1, ksize)
        val varI = Mat(); val mi2 = Mat(); Core.multiply(meanI, meanI, mi2); Core.subtract(meanII, mi2, varI)
        val cov = Mat(); val mip = Mat(); Core.multiply(meanI, meanP, mip); Core.subtract(meanIP, mip, cov)
        val denom = Mat(); Core.add(varI, Scalar(eps), denom)
        val a = Mat(); Core.divide(cov, denom, a)
        val b = Mat(); val am = Mat(); Core.multiply(a, meanI, am); Core.subtract(meanP, am, b)
        val meanA = Mat(); val meanB = Mat()
        Imgproc.boxFilter(a, meanA, CvType.CV_32FC1, ksize)
        Imgproc.boxFilter(b, meanB, CvType.CV_32FC1, ksize)
        val q = Mat(); val ag = Mat(); Core.multiply(meanA, guide, ag); Core.add(ag, meanB, q)
        val bin = Mat()
        Imgproc.threshold(q, bin, 0.5, 1.0, Imgproc.THRESH_BINARY)
        val out = Mat()
        bin.convertTo(out, CvType.CV_8UC1, 255.0)
        gray.release(); guide.release(); meanI.release(); meanP.release(); meanII.release(); meanIP.release()
        sq.release(); gp.release(); varI.release(); mi2.release(); cov.release(); mip.release(); denom.release()
        a.release(); b.release(); am.release(); meanA.release(); meanB.release(); q.release(); ag.release()
        bin.release()
        return out
    }

    // ---------------------------------------------------------------- NPU plumbing

    /** Stages the QNN runtime and every model in assets/masker (U2Net and DA3). */
    fun stageNpu(context: Context): File? = runCatching {
        stageAssets(context).also { ensureDevicePkg(it) }
    }.onFailure { Log.e(TAG, "npu staging failed", it) }.getOrNull()

    /** Runs qnn-net-run with the staged runtime; [contextPath] is relative to the package root. */
    fun runQnn(context: Context, contextPath: String, inputList: File, outputDir: File): Int {
        val pkg = stageNpu(context) ?: return -1
        return qnnRun(pkg, contextPath, inputList, outputDir, nativeInputs = true, nativeOutputs = true).code
    }

    private fun qnnRun(
        pkg: File,
        context: String,
        inputList: File,
        outputDir: File,
        nativeInputs: Boolean = false,
        nativeOutputs: Boolean = false,
    ): ShellResult {
        outputDir.mkdirs()
        val native = (if (nativeInputs) " --use_native_input_files" else "") +
            (if (nativeOutputs) " --use_native_output_files" else "")
        val cmd = "cd '" + DEVICE_PKG + "' && " +
            "LD_LIBRARY_PATH='" + DEVICE_PKG + "' ADSP_LIBRARY_PATH='" + DEVICE_PKG + "/skel' " +
            "./bin/qnn-net-run --backend libQnnHtp.so --retrieve_context " + context + " " +
            "--input_list '" + inputList.absolutePath + "' --output_dir '" + outputDir.absolutePath + "' " +
            "--config_file models/htp_ext.json --log_level error" + native
        return runShell(cmd)
    }

    private fun stageAssets(context: Context): File {
        val root = File(context.filesDir, "masker")
        val pkg = File(root, "pkg")
        val marker = File(root, "staged")
        if (!marker.isFile || marker.readText() != PKG_VERSION) {
            pkg.deleteRecursively()
            pkg.mkdirs()
            copyAsset(context, ASSET_ROOT, pkg)
            marker.writeText(PKG_VERSION)
        }
        return pkg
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
                // The app ships the payload's licence set and manifest beside the object code;
                // the on-device staging copy needs only what qnn-net-run actually executes.
                if (child == "LICENSES" || child == "SOURCE.md" || child == "SHA256SUMS") continue
                copyAsset(context, path + "/" + child, File(target, child))
            }
        }
    }

    private fun ensureDevicePkg(pkg: File) {
        val marker = DEVICE_PKG + "/.version"
        val current = runShell("cat '" + marker + "' 2>/dev/null").out.trim()
        if (current == PKG_VERSION) return
        val staged = runShell(
            "rm -rf '" + DEVICE_PKG + "' && mkdir -p /data/local/tmp && " +
                "cp -r '" + pkg.absolutePath + "' '" + DEVICE_PKG + "' && " +
                "chmod -R 755 '" + DEVICE_PKG + "' && " +
                "echo -n '" + PKG_VERSION + "' > '" + DEVICE_PKG + "/.version'",
        )
        require(staged.code == 0) { "Could not stage NPU payload: " + staged.out.takeLast(300) }
    }

    private data class ShellResult(val code: Int, val out: String)

    private fun runShell(command: String): ShellResult = runCatching {
        val process = ProcessBuilder("su", "-c", command).redirectErrorStream(true).start()
        val out = process.inputStream.bufferedReader().readText()
        ShellResult(process.waitFor(), out)
    }.getOrElse { ShellResult(-1, "shell failed: " + it.message) }

    private fun scanImages(scan: Scan): List<File> {
        val files = ArrayList<File>()
        runCatching {
            val arr = JSONObject(scan.meta.readText()).optJSONArray("images") ?: return@runCatching
            for (i in 0 until arr.length()) {
                val name = arr.optJSONObject(i)?.optString("file").orEmpty()
                if (name.isNotEmpty()) {
                    val f = File(scan.imagesDir, name)
                    if (f.isFile) files.add(f)
                }
            }
        }
        if (files.isEmpty()) {
            scan.imagesDir.listFiles { f -> f.isFile && f.name.endsWith(".jpg", true) }
                ?.sortedBy { it.name }?.let { files.addAll(it) }
        }
        return files
    }
}
