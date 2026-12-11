package com.tomppi.splatproto

import android.util.Log
import org.opencv.android.OpenCVLoader
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * Prepares the pinhole training image set (`cross3dgs/images`) for Cross3DGS:
 * 1. Undistorts each frame using the exact BA-refined intrinsics from `sparse/0/cameras.txt`
 *    (supporting `FULL_OPENCV`, `OPENCV` with `scan.json` `k3` fallback, and `PINHOLE`),
 *    matching the PINHOLE model written into `cameras.bin`.
 * 2. When [useMasks] is true and U2Net masks exist (`masks/<file>.png`), undistorts each mask
 *    and composites background pixels to pure black `(0, 0, 0)` (Cross3DGS's render background).
 * 3. Downscales the longest side to [maxResolution] when larger (Cross3DGS automatically scales
 *    camera `fx/fy/cx/cy` to the actual image dimensions).
 */
object Cross3dgsUndistort {
    private const val TAG = "Cross3dgsUndistort"

    internal data class CamParams(
        val fx: Double, val fy: Double, val cx: Double, val cy: Double,
        val k1: Double, val k2: Double, val p1: Double, val p2: Double, val k3: Double,
        /** True when `k3` was explicitly supplied (e.g. `FULL_OPENCV` or `scan.json`) or model is distortion-free `PINHOLE`. */
        val k3Explicit: Boolean = true,
    ) {
        val hasDistortion: Boolean
            get() = abs(k1) > 1e-7 || abs(k2) > 1e-7 || abs(p1) > 1e-7 || abs(p2) > 1e-7 || abs(k3) > 1e-7

        fun signature(): String =
            "%.3f,%.3f,%.3f,%.3f,%.5f,%.5f,%.5f,%.5f,%.5f".format(Locale.US, fx, fy, cx, cy, k1, k2, p1, p2, k3)
    }

    internal fun resolveCameraParams(
        loaded: Scan.Loaded,
        txtCams: Map<Int, CamParams>,
    ): LinkedHashMap<Int, CamParams> {
        val camsByIdx = LinkedHashMap<Int, CamParams>()
        for (sc in loaded.cameras) {
            val fromTxt = txtCams[sc.index + 1]
            camsByIdx[sc.index] = if (fromTxt != null) {
                // Legacy 8-param COLMAP OPENCV omits k3; merge scan.json's k3 so corners stay undistorted (P1-12).
                if (!fromTxt.k3Explicit && abs(sc.intr.k3) > 1e-12) {
                    fromTxt.copy(k3 = sc.intr.k3, k3Explicit = true)
                } else {
                    fromTxt
                }
            } else {
                sc.intr.let {
                    CamParams(it.fx, it.fy, it.cx, it.cy, it.k1, it.k2, it.p1, it.p2, it.k3, k3Explicit = true)
                }
            }
        }
        if (camsByIdx.isEmpty()) {
            txtCams.forEach { (colmapId, cp) -> camsByIdx[(colmapId - 1).coerceAtLeast(0)] = cp }
        }
        return camsByIdx
    }

    fun ensure(
        scan: Scan,
        maxResolution: Int = 0,
        useMasks: Boolean = true,
        primaryCameraOnly: Boolean = true,
    ): Boolean {
        val loaded = scan.load() ?: return false
        if (loaded.images.isEmpty()) return false
        val targetImages = if (primaryCameraOnly) {
            loaded.images.filter { it.camera == 0 }.ifEmpty { loaded.images }
        } else {
            loaded.images
        }
        val txtCams = readCamerasTxt(File(scan.dir, "sparse/0/cameras.txt"))
        val camsByIdx = resolveCameraParams(loaded, txtCams)
        val fallbackCam = camsByIdx.values.firstOrNull() ?: return false

        val masksDir = File(scan.dir, "masks")
        val maskCount = if (useMasks && masksDir.isDirectory) {
            masksDir.listFiles { f -> f.isFile && f.name.endsWith(".png", true) }?.size ?: 0
        } else 0
        val effectiveMasks = useMasks && maskCount > 0

        val outDir = File(scan.dir, "cross3dgs/images").apply { mkdirs() }
        val masksOutDir = File(scan.dir, "cross3dgs/masks")
        val metaFile = File(scan.dir, "cross3dgs/.meta")
        val baseByIdx = loaded.cameras.associateBy { it.index }
        val camsSig = camsByIdx.entries.sortedBy { it.key }.joinToString(";") { "${it.key}:${it.value.signature()}" }
        val focusSig = targetImages.count { it.hasFocusIntrinsics }.let { cnt ->
            if (cnt == 0) "0" else {
                val sum = targetImages.filter { it.hasFocusIntrinsics }.sumOf { it.fx + it.fy + it.cx + it.cy }
                "$cnt:${"%.2f".format(Locale.US, sum)}"
            }
        }
        val expectedStamp = "maxRes=$maxResolution\nuseMasks=$effectiveMasks\nmasks=$maskCount\n" +
            "egMasks=1\nprimaryOnly=$primaryCameraOnly\nimages=${targetImages.size}\ncams=$camsSig\nfocus=$focusSig\n"
        val existingCount = outDir.listFiles { f -> f.isFile && f.name.endsWith(".jpg", true) }?.size ?: 0
        val masksReady = !effectiveMasks ||
            (masksOutDir.isDirectory && (masksOutDir.listFiles { f -> f.isFile && f.name.endsWith(".png", true) }?.size ?: 0) > 0)
        if (metaFile.isFile && runCatching { metaFile.readText() }.getOrNull() == expectedStamp &&
            existingCount == targetImages.size && masksReady
        ) {
            return true
        }

        if (!OpenCVLoader.initLocal()) return false
        outDir.listFiles()?.forEach { it.delete() }
        if (effectiveMasks) {
            masksOutDir.mkdirs()
            masksOutDir.listFiles()?.forEach { it.delete() }
        } else if (masksOutDir.exists()) {
            masksOutDir.deleteRecursively()
        }

        val matsByIdx = HashMap<Int, Pair<Mat, Mat>>()
        for ((idx, cam) in camsByIdx) {
            val k = Mat(3, 3, CvType.CV_64F).apply {
                put(0, 0, cam.fx); put(0, 1, 0.0); put(0, 2, cam.cx)
                put(1, 0, 0.0); put(1, 1, cam.fy); put(1, 2, cam.cy)
                put(2, 0, 0.0); put(2, 1, 0.0); put(2, 2, 1.0)
            }
            val dist = Mat(1, 5, CvType.CV_64F).apply {
                put(0, 0, cam.k1); put(0, 1, cam.k2); put(0, 2, cam.p1)
                put(0, 3, cam.p2); put(0, 4, cam.k3)
            }
            matsByIdx[idx] = k to dist
        }
        val jpegParams = MatOfInt(Imgcodecs.IMWRITE_JPEG_QUALITY, 95)
        var written = 0
        var masked = 0
        try {
            for (im in targetImages) {
                val srcFile = File(scan.imagesDir, im.file)
                if (!srcFile.isFile) continue
                val src = Imgcodecs.imread(
                    srcFile.absolutePath,
                    Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION,
                )
                if (src == null || src.empty()) {
                    src?.release()
                    continue
                }
                val cam = camsByIdx[im.camera] ?: fallbackCam
                val (kCanon, dist) = matsByIdx[im.camera] ?: matsByIdx.values.first()
                // When FocusIntrinsicsModel recorded per-frame K(D), warp from K_i -> canonical
                // K_canon in the same Calib3d.undistort pass so every image matches cameras.bin
                // with zero focus-breathing scale error or VCM principal-point shift.
                var kPerFrame: Mat? = null
                val baseIntr = baseByIdx[im.camera]?.intr
                if (im.hasFocusIntrinsics && baseIntr != null && baseIntr.fx > 10.0 && baseIntr.fy > 10.0) {
                    val fxs = im.fx / baseIntr.fx
                    val fys = im.fy / baseIntr.fy
                    val dcx = im.cx - baseIntr.cx
                    val dcy = im.cy - baseIntr.cy
                    val nonTrivial = abs(fxs - 1.0) > 1e-4 || abs(fys - 1.0) > 1e-4 ||
                        abs(dcx) > 0.05 || abs(dcy) > 0.05
                    if (nonTrivial && fxs in 0.90..1.10 && fys in 0.90..1.10 &&
                        abs(dcx) <= 40.0 && abs(dcy) <= 40.0
                    ) {
                        kPerFrame = Mat(3, 3, CvType.CV_64F).apply {
                            put(0, 0, cam.fx * fxs); put(0, 1, 0.0); put(0, 2, cam.cx + dcx)
                            put(1, 0, 0.0); put(1, 1, cam.fy * fys); put(1, 2, cam.cy + dcy)
                            put(2, 0, 0.0); put(2, 1, 0.0); put(2, 2, 1.0)
                        }
                    }
                }
                val kSrc = kPerFrame ?: kCanon
                val needWarp = cam.hasDistortion || kPerFrame != null
                val undist = Mat()
                val finalImg = Mat()
                var undistBinMask: Mat? = null
                try {
                    if (needWarp) {
                        Calib3d.undistort(src, undist, kSrc, dist, kCanon)
                    } else {
                        src.copyTo(undist)
                    }
                    if (effectiveMasks) {
                        val mf = findMask(masksDir, im.file)
                        if (mf != null) {
                            val rawMask = Imgcodecs.imread(mf.absolutePath, Imgcodecs.IMREAD_GRAYSCALE)
                            if (rawMask != null && !rawMask.empty()) {
                                val alignedMask = Mat()
                                val binMask = Mat()
                                try {
                                    if (rawMask.cols() != undist.cols() || rawMask.rows() != undist.rows()) {
                                        Imgproc.resize(rawMask, alignedMask, undist.size(), 0.0, 0.0, Imgproc.INTER_LINEAR)
                                    } else {
                                        rawMask.copyTo(alignedMask)
                                    }
                                    val undistMask = if (needWarp) {
                                        Mat().also { Calib3d.undistort(alignedMask, it, kSrc, dist, kCanon) }
                                    } else {
                                        alignedMask
                                    }
                                    try {
                                        Imgproc.threshold(undistMask, binMask, 127.0, 255.0, Imgproc.THRESH_BINARY)
                                        val maskedOut = Mat.zeros(undist.size(), undist.type())
                                        try {
                                            undist.copyTo(maskedOut, binMask)
                                            maskedOut.copyTo(undist)
                                            undistBinMask = binMask.clone()
                                            masked++
                                        } finally {
                                            maskedOut.release()
                                        }
                                    } finally {
                                        if (undistMask !== alignedMask) undistMask.release()
                                    }
                                } finally {
                                    rawMask.release(); alignedMask.release(); binMask.release()
                                }
                            }
                        }
                    }
                    val maxSide = max(undist.cols(), undist.rows())
                    if (maxResolution > 0 && maxSide > maxResolution) {
                        val scale = maxResolution.toDouble() / maxSide.toDouble()
                        val w = (undist.cols() * scale).roundToInt().coerceAtLeast(16)
                        val h = (undist.rows() * scale).roundToInt().coerceAtLeast(16)
                        Imgproc.resize(undist, finalImg, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                        undistBinMask?.let { bm ->
                            val scaledMask = Mat()
                            val finalMask = Mat()
                            try {
                                Imgproc.resize(bm, scaledMask, Size(w.toDouble(), h.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                                Imgproc.threshold(scaledMask, finalMask, 127.0, 255.0, Imgproc.THRESH_BINARY)
                                Imgcodecs.imwrite(File(masksOutDir, "${im.file}.png").absolutePath, finalMask)
                            } finally {
                                scaledMask.release(); finalMask.release()
                            }
                        }
                    } else {
                        undist.copyTo(finalImg)
                        undistBinMask?.let { bm ->
                            Imgcodecs.imwrite(File(masksOutDir, "${im.file}.png").absolutePath, bm)
                        }
                    }
                    if (Imgcodecs.imwrite(File(outDir, im.file).absolutePath, finalImg, jpegParams)) {
                        written++
                    }
                } finally {
                    src.release(); undist.release(); finalImg.release(); kPerFrame?.release(); undistBinMask?.release()
                }
            }
        } finally {
            matsByIdx.values.forEach { (k, d) -> k.release(); d.release() }
            jpegParams.release()
        }
        Log.i(TAG, "prepared $written images across ${camsByIdx.size} camera(s) (masked=$masked, maxRes=$maxResolution)")
        if (written > 0) {
            runCatching { metaFile.writeText(expectedStamp) }
        }
        return written > 0
    }

    private fun findMask(masksDir: File, imageName: String): File? {
        val exact = File(masksDir, "$imageName.png")
        if (exact.isFile) return exact
        val stem = imageName.substringBeforeLast('.')
        val byStem = File(masksDir, "$stem.png")
        return byStem.takeIf { it.isFile }
    }

    internal fun readCamerasTxt(file: File): Map<Int, CamParams> {
        if (!file.isFile) return emptyMap()
        return runCatching {
            val out = LinkedHashMap<Int, CamParams>()
            file.bufferedReader().useLines { lines ->
                for (line in lines) {
                    val s = line.trim()
                    if (s.isEmpty() || s.startsWith("#")) continue
                    val p = s.split(Regex("\\s+"))
                    if (p.size < 7) continue
                    val camId = p[0].toIntOrNull() ?: continue
                    val model = p[1]
                    val params = p.drop(4).mapNotNull { it.toDoubleOrNull() }
                    when {
                        // COLMAP FULL_OPENCV: fx, fy, cx, cy, k1, k2, p1, p2, k3[, k4, k5, k6] (P1-12).
                        model == "FULL_OPENCV" && params.size >= 9 -> {
                            out[camId] = CamParams(
                                params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                params[4], params[5], params[6], params[7], params[8],
                                k3Explicit = true,
                            )
                        }
                        model == "OPENCV" && params.size >= 8 -> {
                            // cameras.txt stores COLMAP pixel-centre cx+0.5, cy+0.5; OpenCV undistort uses pixel-origin cx, cy.
                            out[camId] = CamParams(
                                params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                params[4], params[5], params[6], params[7], 0.0,
                                k3Explicit = false,
                            )
                        }
                        model == "PINHOLE" && params.size >= 4 -> {
                            out[camId] = CamParams(
                                params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                0.0, 0.0, 0.0, 0.0, 0.0,
                                k3Explicit = true,
                            )
                        }
                        model == "SIMPLE_PINHOLE" && params.size >= 3 -> {
                            out[camId] = CamParams(
                                params[0], params[0], params[1] - 0.5, params[2] - 0.5,
                                0.0, 0.0, 0.0, 0.0, 0.0,
                                k3Explicit = true,
                            )
                        }
                    }
                }
            }
            out
        }.getOrDefault(emptyMap())
    }
}
