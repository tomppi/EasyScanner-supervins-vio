package com.tomppi.splatproto

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.SfmAnchorMap
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.android.OpenCVLoader
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgcodecs.Imgcodecs
import org.opencv.imgproc.Imgproc
import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Feed-forward recurrent ReSplat-Small (MIT, 76.63M params, 34 FP16 TFLite submodels)
 * runner for Qualcomm QNN Hexagon HTP V73.
 *
 * Replaces Cross3DGS backprop training with ~15-30 s single-pass neural depth + init +
 * recurrent Gaussian refinement, applying our three verified preprocessing guarantees:
 *   1. Valid-ROI undistortion (alpha=0) — eliminates black undistortion borders/wall streaks.
 *   2. IMU gravity auto-upright rotation to portrait 512x384 with matching K & c2w.
 *   3. FPS view selection (up to 16 views) + auto DL3DV scale (2.5 / median_depth) + fixed-rotation metric PLY export.
 */
object ResplatRunner {
    private const val TAG = "ReSplat"
    private const val TARGET_H = 512
    private const val TARGET_W = 384
    private const val NEAR_PLANE = 0.01f
    private const val FAR_PLANE = 200.0f

    private val REQUIRED_SENTINELS = listOf(
        "rs_backbone.tflite",
        "rs_dinov2.tflite",
        "rs_dpt_upsampler.tflite",
        "rs_init_prep.tflite",
        "rs_pt_post_5.tflite",
        "rs_upd_resnet.tflite",
        "rs_upd_final.tflite",
    )

    data class Result(
        val ok: Boolean,
        val plyFile: File?,
        val gaussians: Int,
        val totalMs: Double,
        val htpModels: Int,
        val cpuModels: Int,
        val peakRssMb: Long,
        val message: String,
    )

    fun resolveModelDir(context: Context): File? {
        val candidates = listOfNotNull(
            context.getExternalFilesDir(null)?.let { File(it, "resplat_models") },
            File(context.filesDir, "resplat_models"),
        )
        for (dir in candidates) {
            if (dir.isDirectory && REQUIRED_SENTINELS.all { File(dir, it).let { f -> f.isFile && f.length() > 1024L } }) {
                return dir
            }
        }
        return null
    }

    fun isAvailable(context: Context): Boolean = resolveModelDir(context) != null

    fun run(
        context: Context,
        scan: Scan,
        outputDir: File,
        maxViews: Int = 16,
        numRefine: Int = 4,
        numThreads: Int = 6,
        useHtp: Boolean = true,
        onProgress: (String, Float) -> Boolean = { _, _ -> true },
    ): Result {
        val modelDir = resolveModelDir(context)
            ?: return Result(false, null, 0, 0.0, 0, 0, 0, "ReSplat models not staged in resplat_models/")
        if (!OpenCVLoader.initLocal()) {
            return Result(false, null, 0, 0.0, 0, 0, 0, "OpenCV init failed")
        }

        val sparseDir = File(scan.dir, "sparse/0")
        val camFile = File(sparseDir, "cameras.txt")
        val imgFile = File(sparseDir, "images.txt")
        if (!camFile.isFile || !imgFile.isFile) {
            return Result(false, null, 0, 0.0, 0, 0, 0, "Missing sparse/0/cameras.txt or images.txt (run SfM first)")
        }

        if (!onProgress("ReSplat: Loading cameras & poses", 0.01f)) {
            return Result(false, null, 0, 0.0, 0, 0, 0, "Cancelled")
        }

        val loaded = scan.load()
        val imgMetaByName = loaded?.images?.associateBy { it.file } ?: emptyMap()
        val scanCamsById = loaded?.cameras?.associateBy { it.index + 1 } ?: emptyMap()

        val colmapCams = readColmapCameras(camFile, scanCamsById)
        val colmapImgs = readColmapImages(imgFile).filter {
            File(scan.imagesDir, it.name).isFile && colmapCams.containsKey(it.camId)
        }
        if (colmapImgs.size < 3) {
            return Result(false, null, 0, 0.0, 0, 0, 0, "Need at least 3 registered images (got ${colmapImgs.size})")
        }

        // Farthest-Point Sampling of up to maxViews diverse views by camera center
        val selIdx = selectFpsViews(colmapImgs, maxViews.coerceIn(3, colmapImgs.size))
        val selected = selIdx.map { colmapImgs[it] }

        // Estimate median scene depth from sparse/0/points3D.txt (or camera baseline fallback)
        val medianDepth = estimateMedianDepth(File(sparseDir, "points3D.txt"), selected)
        val poseScale = (2.5f / medianDepth.coerceAtLeast(0.05f)).coerceIn(1.0f, 20.0f)
        Log.i(TAG, String.format(Locale.US, "ReSplat %s: V=%d/%d medianDepth=%.3fm poseScale=%.2f refine=%d",
            scan.name, selected.size, colmapImgs.size, medianDepth, poseScale, numRefine))

        // Decide unified upright rotation from gravity 'up' vectors in scan.json
        val rotCode = chooseUprightRotation(selected, imgMetaByName, colmapCams)

        if (!onProgress("ReSplat: Valid-ROI undistort & align (${selected.size} views)", 0.03f)) {
            return Result(false, null, 0, 0.0, 0, 0, 0, "Cancelled")
        }

        val V = selected.size
        val imgBytes = TARGET_H * TARGET_W * 3
        val rgbAll = ByteArray(V * imgBytes)
        val c2wAll = FloatArray(V * 16)
        val kAll = FloatArray(V * 9)
        // Unrotated raw-sensor metric keyframe poses + valid-ROI K_norm for 2-World VIO Splat Lock.
        val kfRawC2w = ArrayList<FloatArray>(V)
        val kfRawK = ArrayList<FloatArray>(V)

        for ((vi, ci) in selected.withIndex()) {
            val cam = colmapCams[ci.camId]!!
            val srcFile = File(scan.imagesDir, ci.name)
            val src = Imgcodecs.imread(srcFile.absolutePath, Imgcodecs.IMREAD_COLOR or Imgcodecs.IMREAD_IGNORE_ORIENTATION)
            if (src == null || src.empty()) {
                src?.release()
                return Result(false, null, 0, 0.0, 0, 0, 0, "Failed to read image ${ci.name}")
            }
            try {
                // Scale intrinsics if image file differs from cameras.txt dimensions
                val sx = src.cols().toDouble() / cam.w.coerceAtLeast(1)
                val sy = src.rows().toDouble() / cam.h.coerceAtLeast(1)
                val fx0 = cam.fx * sx
                val fy0 = cam.fy * sy
                val cx0 = cam.cx * sx
                val cy0 = cam.cy * sy

                val workMat = Mat()
                var fx: Double; var fy: Double; var cx: Double; var cy: Double
                try {
                    if (cam.hasDistortion) {
                        val kMat = Mat(3, 3, CvType.CV_64F).apply {
                            put(0, 0, fx0, 0.0, cx0, 0.0, fy0, cy0, 0.0, 0.0, 1.0)
                        }
                        val distMat = Mat(1, 5, CvType.CV_64F).apply {
                            put(0, 0, cam.k1, cam.k2, cam.p1, cam.p2, cam.k3)
                        }
                        val validRoi = Rect()
                        val newK = Calib3d.getOptimalNewCameraMatrix(kMat, distMat, src.size(), 0.0, src.size(), validRoi, false)
                        val undist = Mat()
                        try {
                            Calib3d.undistort(src, undist, kMat, distMat, newK)
                            val roi = if (validRoi.width >= 64 && validRoi.height >= 64) {
                                // Inset 2px extra inside validRoi to guarantee zero interpolation black border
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
                        src.copyTo(workMat)
                        fx = fx0; fy = fy0; cx = cx0; cy = cy0
                    }

                    // Normalize intrinsics to [0, 1] before rotation
                    var fxN = (fx / workMat.cols()).toFloat()
                    var fyN = (fy / workMat.rows()).toFloat()
                    var cxN = (cx / workMat.cols()).toFloat()
                    var cyN = (cy / workMat.rows()).toFloat()
                    kfRawC2w.add(ci.c2w.copyOf())
                    kfRawK.add(floatArrayOf(fxN, fyN, cxN, cyN))

                    val rotMat = Mat()
                    val c2w = ci.c2w.copyOf()
                    // Scale translation to DL3DV range
                    c2w[3] *= poseScale
                    c2w[7] *= poseScale
                    c2w[11] *= poseScale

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
                }
            } finally {
                src.release()
            }
        }

        outputDir.mkdirs()
        val outPly = File(outputDir, "splat.ply")
        val outState = File(outputDir, "splat.resplat.state")
        val cacheDir = File(context.cacheDir, "resplat_qnn_cache").apply {
            mkdirs()
            // Purge stale v1 QNN caches from pre-fix models if present
            listFiles { f -> f.isFile && f.name.contains("_v1") }?.forEach { it.delete() }
        }
        val libDir = context.applicationInfo.nativeLibraryDir ?: ""

        val jsonStr = NativeCore.runResplatInference(
            rgbBytes = rgbAll,
            c2ws = c2wAll,
            knorms = kAll,
            numViews = V,
            modelDir = modelDir.absolutePath,
            nativeLibDir = libDir,
            cacheDir = cacheDir.absolutePath,
            outPlyPath = outPly.absolutePath,
            outStatePath = outState.absolutePath,
            rotCode = rotCode,
            numRefine = numRefine,
            poseScale = poseScale,
            nearPlane = NEAR_PLANE,
            farPlane = FAR_PLANE,
            numThreads = numThreads,
            useHtp = useHtp,
            interInvokeSleepMs = 0,
            progress = NativeCore.Progress { stage, frac -> onProgress(stage, frac) },
        )

        val js = runCatching { JSONObject(jsonStr) }.getOrNull()
            ?: return Result(false, null, 0, 0.0, 0, 0, 0, "Invalid JSON from ReSplat native engine")
        val ok = js.optBoolean("ok", false) && outPly.isFile && outPly.length() > 1024L
        val nG = js.optInt("gaussians", 0)
        val totalMs = js.optDouble("total_ms", 0.0)
        val htpM = js.optInt("htp_models", 0)
        val cpuM = js.optInt("cpu_models", 0)
        val rssMb = js.optLong("peak_rss_mb", 0L)
        val msg = if (ok) {
            writeKeyframesSidecar(
                File(outputDir, outPly.nameWithoutExtension + ".keyframes.json"),
                scan.name, nG, selected, kfRawC2w, kfRawK,
            )
            val sfmOut = File(outputDir, outPly.nameWithoutExtension + SfmAnchorMap.EXTENSION)
            val sfmKfs = runCatching {
                SfmAnchorMap.buildFromSparse(context, sparseDir, scan.imagesDir, sfmOut)
            }.getOrDefault(0)
            val sfmNote = if (sfmKfs > 0) ", ${sfmKfs} SfM anchors" else ""
            String.format(Locale.US, "ReSplat %dK splats in %.1fs (HTP %d/%d, %d MB%s)",
                nG / 1000, totalMs / 1000.0, htpM, htpM + cpuM, rssMb, sfmNote)
        } else {
            js.optString("error", "ReSplat inference failed")
        }
        Log.i(TAG, "ReSplat finish: ok=$ok $msg")
        return Result(ok, if (ok) outPly else null, nG, totalMs, htpM, cpuM, rssMb, msg)
    }

    private fun writeKeyframesSidecar(
        outFile: File,
        scanName: String,
        gaussians: Int,
        selected: List<ColmapImg>,
        rawC2ws: List<FloatArray>,
        rawKs: List<FloatArray>,
    ) {
        runCatching {
            val kfs = JSONArray()
            for (i in selected.indices) {
                val c2w = rawC2ws[i]
                val kn = rawKs[i]
                val mArr = JSONArray()
                for (v in c2w) mArr.put(v.toDouble())
                val kArr = JSONArray()
                for (v in kn) kArr.put(v.toDouble())
                kfs.put(JSONObject().apply {
                    put("name", selected[i].name)
                    put("c2w", mArr)
                    put("k_norm", kArr)
                })
            }
            val root = JSONObject().apply {
                put("version", 1)
                put("scan", scanName)
                put("gaussians", gaussians)
                put("keyframes", kfs)
            }
            outFile.writeText(root.toString())
            Log.i(TAG, "Saved ${selected.size} metric keyframes to ${outFile.name}")
        }.onFailure { err ->
            Log.w(TAG, "Could not write keyframes sidecar ${outFile.name}: ${err.message}")
        }
    }

    private data class ColmapCam(
        val id: Int, val w: Int, val h: Int,
        val fx: Double, val fy: Double, val cx: Double, val cy: Double,
        val k1: Double, val k2: Double, val p1: Double, val p2: Double, val k3: Double,
    ) {
        val hasDistortion: Boolean
            get() = abs(k1) > 1e-7 || abs(k2) > 1e-7 || abs(p1) > 1e-7 || abs(p2) > 1e-7 || abs(k3) > 1e-7
    }

    private data class ColmapImg(val name: String, val camId: Int, val c2w: FloatArray)

    private fun readColmapCameras(file: File, scanCams: Map<Int, ScanCamera>): Map<Int, ColmapCam> {
        val out = LinkedHashMap<Int, ColmapCam>()
        file.forEachLine { raw ->
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#")) return@forEachLine
            val t = line.split(Regex("\\s+"))
            if (t.size < 8) return@forEachLine
            val id = t[0].toIntOrNull() ?: return@forEachLine
            val model = t[1]
            val w = t[2].toInt(); val h = t[3].toInt()
            val p = t.drop(4).mapNotNull { it.toDoubleOrNull() }
            val fallbackK3 = scanCams[id]?.intr?.k3 ?: 0.0
            val cam = when (model) {
                "PINHOLE" -> if (p.size >= 4) ColmapCam(id, w, h, p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0, 0.0) else null
                "SIMPLE_PINHOLE" -> if (p.size >= 3) ColmapCam(id, w, h, p[0], p[0], p[1], p[2], 0.0, 0.0, 0.0, 0.0, 0.0) else null
                "OPENCV" -> if (p.size >= 8) ColmapCam(id, w, h, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], fallbackK3) else null
                "FULL_OPENCV" -> if (p.size >= 9) ColmapCam(id, w, h, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8]) else null
                else -> if (p.size >= 4) ColmapCam(id, w, h, p[0], p[1], p[2], p[3], 0.0, 0.0, 0.0, 0.0, 0.0) else null
            }
            if (cam != null) out[id] = cam
        }
        return out
    }

    private fun readColmapImages(file: File): List<ColmapImg> {
        val lines = file.readLines().map { it.trim() }.filter { it.isNotEmpty() && !it.startsWith("#") }
        val out = ArrayList<ColmapImg>(lines.size / 2)
        var i = 0
        while (i < lines.size) {
            val t = lines[i].split(Regex("\\s+"))
            i += 2  // skip 2D points line
            if (t.size < 10) continue
            val qw = t[1].toDoubleOrNull() ?: continue
            val qx = t[2].toDoubleOrNull() ?: continue
            val qy = t[3].toDoubleOrNull() ?: continue
            val qz = t[4].toDoubleOrNull() ?: continue
            val tx = t[5].toDoubleOrNull() ?: continue
            val ty = t[6].toDoubleOrNull() ?: continue
            val tz = t[7].toDoubleOrNull() ?: continue
            val camId = t[8].toIntOrNull() ?: continue
            val name = t.drop(9).joinToString(" ")
            // R_w2c from unit quaternion (qw, qx, qy, qz)
            val r00 = 1 - 2 * (qy * qy + qz * qz); val r01 = 2 * (qx * qy - qz * qw); val r02 = 2 * (qx * qz + qy * qw)
            val r10 = 2 * (qx * qy + qz * qw); val r11 = 1 - 2 * (qx * qx + qz * qz); val r12 = 2 * (qy * qz - qx * qw)
            val r20 = 2 * (qx * qz - qy * qw); val r21 = 2 * (qy * qz + qx * qw); val r22 = 1 - 2 * (qx * qx + qy * qy)
            // c2w: R^T and C = -R^T * t
            val cx = -(r00 * tx + r10 * ty + r20 * tz)
            val cy = -(r01 * tx + r11 * ty + r21 * tz)
            val cz = -(r02 * tx + r12 * ty + r22 * tz)
            val c2w = floatArrayOf(
                r00.toFloat(), r10.toFloat(), r20.toFloat(), cx.toFloat(),
                r01.toFloat(), r11.toFloat(), r21.toFloat(), cy.toFloat(),
                r02.toFloat(), r12.toFloat(), r22.toFloat(), cz.toFloat(),
                0f, 0f, 0f, 1f,
            )
            out.add(ColmapImg(name, camId, c2w))
        }
        return out
    }

    private fun selectFpsViews(imgs: List<ColmapImg>, k: Int): List<Int> {
        val n = imgs.size
        if (k >= n) return (0 until n).toList()
        val chosen = ArrayList<Int>(k)
        val minD2 = FloatArray(n) { Float.POSITIVE_INFINITY }
        var cur = 0
        chosen.add(cur)
        for (step in 1 until k) {
            val cx = imgs[cur].c2w[3]; val cy = imgs[cur].c2w[7]; val cz = imgs[cur].c2w[11]
            var bestIdx = 0
            var bestVal = -1f
            for (i in 0 until n) {
                val dx = imgs[i].c2w[3] - cx
                val dy = imgs[i].c2w[7] - cy
                val dz = imgs[i].c2w[11] - cz
                val d2 = dx * dx + dy * dy + dz * dz
                if (d2 < minD2[i]) minD2[i] = d2
                if (minD2[i] > bestVal) {
                    bestVal = minD2[i]
                    bestIdx = i
                }
            }
            cur = bestIdx
            chosen.add(cur)
        }
        chosen.sort()
        return chosen
    }

    private fun estimateMedianDepth(ptsFile: File, imgs: List<ColmapImg>): Float {
        val depths = ArrayList<Float>(4096)
        if (ptsFile.isFile) {
            val pts = ArrayList<FloatArray>(2048)
            var count = 0
            ptsFile.forEachLine { raw ->
                val line = raw.trim()
                if (line.isEmpty() || line.startsWith("#")) return@forEachLine
                if (count++ % 4 != 0) return@forEachLine
                val t = line.split(Regex("\\s+"))
                if (t.size >= 4) {
                    val x = t[1].toFloatOrNull() ?: return@forEachLine
                    val y = t[2].toFloatOrNull() ?: return@forEachLine
                    val z = t[3].toFloatOrNull() ?: return@forEachLine
                    pts.add(floatArrayOf(x, y, z))
                }
            }
            if (pts.isNotEmpty()) {
                for (im in imgs) {
                    val m = im.c2w
                    val cx = m[3]; val cy = m[7]; val cz = m[11]
                    val fx = m[2]; val fy = m[6]; val fz = m[10] // camera +Z forward in world
                    for (p in pts) {
                        val dz = (p[0] - cx) * fx + (p[1] - cy) * fy + (p[2] - cz) * fz
                        if (dz > 0.02f && dz < 50.0f) depths.add(dz)
                    }
                }
            }
        }
        if (depths.size >= 32) {
            depths.sort()
            return depths[depths.size / 2]
        }
        // Fallback: median distance from cameras to camera centroid
        var mx = 0f; var my = 0f; var mz = 0f
        for (im in imgs) { mx += im.c2w[3]; my += im.c2w[7]; mz += im.c2w[11] }
        mx /= imgs.size; my /= imgs.size; mz /= imgs.size
        val cd = imgs.map {
            val dx = it.c2w[3] - mx; val dy = it.c2w[7] - my; val dz = it.c2w[11] - mz
            sqrt(dx * dx + dy * dy + dz * dz)
        }.sorted()
        return max(0.25f, cd[cd.size / 2])
    }

    private fun chooseUprightRotation(
        imgs: List<ColmapImg>,
        metaByName: Map<String, ScanImage>,
        cams: Map<Int, ColmapCam>,
    ): Int {
        val firstCam = cams[imgs.first().camId]
        val isLandscape = firstCam != null && firstCam.w > firstCam.h
        var sumUx = 0f; var sumUy = 0f; var cnt = 0
        for (im in imgs) {
            val u = metaByName[im.name]?.up ?: continue
            if (u.size >= 2 && (abs(u[0]) > 0.01f || abs(u[1]) > 0.01f)) {
                sumUx += u[0]; sumUy += u[1]; cnt++
            }
        }
        if (isLandscape) {
            // Landscape capture -> rotate 90 deg CW or CCW to portrait 384x512
            return if (cnt > 0 && sumUx > 0f) 270 else 90
        }
        return if (cnt > 0 && sumUy > 0.5f * cnt) 180 else 0
    }

    /** Multiplies upper-left 3x3 of row-major 4x4 [c2w] on the right by 3x3 [rot]. */
    private fun applyCamRotRight(c2w: FloatArray, rot: FloatArray) {
        val tmp = FloatArray(9)
        for (r in 0 until 3) {
            for (c in 0 until 3) {
                tmp[r * 3 + c] =
                    c2w[r * 4 + 0] * rot[0 * 3 + c] +
                    c2w[r * 4 + 1] * rot[1 * 3 + c] +
                    c2w[r * 4 + 2] * rot[2 * 3 + c]
            }
        }
        for (r in 0 until 3) {
            for (c in 0 until 3) c2w[r * 4 + c] = tmp[r * 3 + c]
        }
    }
}
