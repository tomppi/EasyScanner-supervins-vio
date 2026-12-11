package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.util.Locale
import kotlin.math.sqrt

/**
 * Helper for 2-World Gaussian Splat <-> Live VIO Synchronization:
 *   - Discovers saved Gaussian Splat `.ply` files across `files/splats/` and `files/scans/<scan>/exports/`.
 *   - Resolves metric keyframe poses from sibling `.keyframes.json`, scan `exports/splat.keyframes.json`,
 *     or existing `sparse/0/{cameras.txt, images.txt}` (so existing ReSplats work immediately).
 */
object SplatWorldLock {
    private const val TAG = "SplatWorldLock"
    const val EXTRA_SPLAT_LOCK_PLY = "com.rawmechatronics.easyscanner.SPLAT_LOCK_PLY"
    const val PREVIEW_W = 640
    const val PREVIEW_H = 480

    const val STATE_IDLE = 0
    const val STATE_LOADING = 1
    const val STATE_SEARCHING = 2
    const val STATE_LOCKED = 3
    const val STATE_RELOCALIZING = 4
    const val STATE_ERROR = 5

    data class SplatOption(
        val file: File,
        val displayName: String,
        val sizeMb: Double,
        val modifiedMs: Long,
        val hasKeyframes: Boolean,
    )

    data class Keyframes(
        val c2ws16: FloatArray,
        val knorms4: FloatArray,
        val count: Int,
        val source: String,
    )

    data class Status(
        val state: Int,
        val gaussians: Int,
        val keyframes: Int,
        val inliers: Int,
        val reprojPx: Float,
        val deltaMm: Float,
        val deltaDeg: Float,
        val renderMs: Float,
        val matchMs: Float,
        val lockCount: Int,
        val usingVulkan: Boolean,
        val hasPreview: Boolean,
        val arHolePct: Float = 0f,
        val arAmberPct: Float = 0f,
        val lockHz: Float = 0f,
        val trackMode: Int = 0, // 0=LG, 1=KLT, 2=KLT640+Ceres, 3=LG+Ceres, 4=Real-Photo SfM+Ceres
    ) {
        val kltMode: Boolean
            get() = trackMode == 1 || trackMode == 2 || trackMode == 4

        val isActive: Boolean
            get() = state == STATE_LOADING || state == STATE_SEARCHING ||
                state == STATE_LOCKED || state == STATE_RELOCALIZING

        val isLocked: Boolean
            get() = state == STATE_LOCKED

        fun badgeText(plyShortName: String): String {
            val be = if (usingVulkan) "VK" else "CPU"
            return when (state) {
                STATE_LOADING -> "2W: Indexing $plyShortName ($keyframes KF)…"
                STATE_SEARCHING -> "2W: Searching ($keyframes KF · $be) — point at scene"
                STATE_LOCKED -> {
                    val modeTag = when (trackMode) {
                        4 -> "$be-SFM+C"
                        2 -> "$be-640+C"
                        3 -> "$be-LG+C"
                        1 -> "$be-KLT"
                        else -> "$be-LG"
                    }
                    if (lockHz >= 1.0f) {
                        String.format(
                            Locale.US,
                            "2W: %.0fHz · %d inl · %.1fmm · %.0fms [%s]",
                            lockHz,
                            inliers,
                            deltaMm,
                            renderMs + matchMs,
                            modeTag,
                        )
                    } else {
                        String.format(
                            Locale.US,
                            "2W: LOCKED · %d inl · %.1fmm · %.0fms [%s]",
                            inliers,
                            deltaMm,
                            renderMs + matchMs,
                            modeTag,
                        )
                    }
                }
                STATE_RELOCALIZING -> String.format(
                    Locale.US,
                    "2W: Relocalizing (%d KF · %d locks)…",
                    keyframes,
                    lockCount,
                )
                STATE_ERROR -> "2W: Load failed ($plyShortName)"
                else -> "2W: OFF"
            }
        }

        companion object {
            fun fromNative(a: FloatArray): Status = Status(
                state = a[0].toInt(),
                gaussians = a[1].toInt(),
                keyframes = a[2].toInt(),
                inliers = a[3].toInt(),
                reprojPx = a[4],
                deltaMm = a[5],
                deltaDeg = a[6],
                renderMs = a[7],
                matchMs = a[8],
                lockCount = a[9].toInt(),
                usingVulkan = a[10] > 0.5f,
                hasPreview = a[11] > 0.5f,
                arHolePct = if (a.size >= 14) a[12] else 0f,
                arAmberPct = if (a.size >= 14) a[13] else 0f,
                lockHz = if (a.size >= 16) a[14] else 0f,
                trackMode = if (a.size >= 16) kotlin.math.round(a[15]).toInt() else 0,
            )
        }
    }

    /** Returns true if [file] is a binary 3DGS `.ply` with Gaussian attributes (`f_dc_0` / `opacity` + `scale_0`). */
    fun isGaussianSplatPly(file: File): Boolean {
        if (!file.isFile || file.length() < 1024L || !file.name.endsWith(".ply", ignoreCase = true)) {
            return false
        }
        return runCatching {
            var hasFdc0 = false
            var hasOpacity = false
            var hasScale0 = false
            BufferedInputStream(file.inputStream(), 8192).use { bis ->
                val sb = StringBuilder(128)
                var read = 0
                while (read < 64 * 1024) {
                    val b = bis.read()
                    if (b < 0) break
                    read++
                    if (b == '\n'.code) {
                        val line = sb.toString().trim()
                        sb.setLength(0)
                        if (line == "end_header") break
                        if (line.startsWith("property ")) {
                            val prop = line.substringAfterLast(' ')
                            when (prop) {
                                "f_dc_0" -> hasFdc0 = true
                                "opacity" -> hasOpacity = true
                                "scale_0" -> hasScale0 = true
                            }
                            if (hasFdc0 && hasOpacity && hasScale0) return@runCatching true
                        }
                    } else if (b != '\r'.code && sb.length < 512) {
                        sb.append(b.toChar())
                    }
                }
            }
            hasFdc0 && hasOpacity && hasScale0
        }.getOrDefault(false)
    }

    /** Lists all saved Gaussian Splat `.ply` files across app storage, newest first. */
    fun listGaussianSplats(context: Context): List<SplatOption> {
        val out = ArrayList<SplatOption>()
        val seen = HashSet<String>()

        fun consider(file: File, label: String) {
            if (!isGaussianSplatPly(file)) return
            val key = runCatching { file.canonicalPath }.getOrDefault(file.absolutePath)
            if (!seen.add(key)) return
            val hasKf = findSidecarFile(context, file) != null || findSparseDir(context, file) != null
            out += SplatOption(
                file = file,
                displayName = label,
                sizeMb = file.length() / (1024.0 * 1024.0),
                modifiedMs = file.lastModified(),
                hasKeyframes = hasKf,
            )
        }

        val splatsDir = File(context.filesDir, "splats")
        if (splatsDir.isDirectory) {
            splatsDir.listFiles()?.forEach { f ->
                if (f.isFile && f.name.endsWith(".ply", true)) consider(f, f.name)
            }
        }
        val scansDir = File(context.filesDir, "scans")
        if (scansDir.isDirectory) {
            scansDir.listFiles { f -> f.isDirectory }?.forEach { scanDir ->
                val f = File(scanDir, "exports/splat.ply")
                if (f.isFile) consider(f, "${scanDir.name}-splat.ply")
            }
        }
        out.sortByDescending { it.modifiedMs }
        return out
    }

    /** Resolves up to 16 metric landscape keyframe poses for [plyFile]. */
    fun resolveKeyframes(context: Context, plyFile: File, maxKf: Int = 16): Keyframes {
        // 1. Direct sidecar `.keyframes.json`
        val sidecar = findSidecarFile(context, plyFile)
        if (sidecar != null) {
            parseKeyframesJson(sidecar, maxKf)?.let { return it }
        }
        // 2. Sibling / matching scan `sparse/0/{cameras.txt, images.txt}` (for already-built ReSplats!)
        val sparseDir = findSparseDir(context, plyFile)
        if (sparseDir != null) {
            parseColmapKeyframes(sparseDir, maxKf)?.let { return it }
        }
        // 3. Fallback: native C++ synthesizes a 16-view hemisphere ring around the PLY centroid
        Log.i(TAG, "No keyframe sidecar/sparse found for ${plyFile.name}; using native orbital ring")
        return Keyframes(FloatArray(0), FloatArray(0), 0, "synthetic-ring")
    }

    /** Finds the sibling `.resplat.state` RSS1 checkpoint for [plyFile], or null if not built with ReSplat state. */
    fun findStateFile(context: Context, plyFile: File): File? {
        val direct = File(plyFile.parentFile, plyFile.nameWithoutExtension + ".resplat.state")
        if (direct.isFile && direct.length() > 48L) return direct
        val scanName = inferScanName(plyFile) ?: return null
        val scanState = File(context.filesDir, "scans/$scanName/exports/splat.resplat.state")
        if (scanState.isFile && scanState.length() > 48L) return scanState
        return null
    }

    /**
     * Resolves or lazily builds the `"SFM1"` Real-Photo Sparse-SfM 3D Anchor sidecar
     * (`<stem>.sfmmap.bin`) for [plyFile] using existing `scans/<scan>/sparse/0/` + `images/`,
     * so BOTH newly built and previously built ReSplats immediately gain sub-mm SfM 3D anchors.
     */
    fun resolveOrBuildSfmAnchorMap(context: Context, plyFile: File, spHandle: Long): File? {
        val direct = File(plyFile.parentFile, plyFile.nameWithoutExtension + SfmAnchorMap.EXTENSION)
        if (direct.isFile && direct.length() > 64L) return direct
        val scanName = inferScanName(plyFile) ?: return null
        val scanSidecar = File(context.filesDir, "scans/$scanName/exports/splat" + SfmAnchorMap.EXTENSION)
        if (scanSidecar.isFile && scanSidecar.length() > 64L) return scanSidecar

        // Auto-build & cache once for existing ReSplats whose sparse/0/ + images/ still live on disk
        val sparseDir = File(context.filesDir, "scans/$scanName/sparse/0")
        val imagesDir = File(context.filesDir, "scans/$scanName/images")
        if (!File(sparseDir, "points3D.txt").isFile || !imagesDir.isDirectory) return null
        val target = if (plyFile.parentFile?.canWrite() == true) direct else scanSidecar
        val built = SfmAnchorMap.buildFromSparse(context, sparseDir, imagesDir, target, existingSpHandle = spHandle)
        return if (built > 0 && target.isFile) target else null
    }

    /** Appends newly refined raw-sensor keyframes to sibling `.keyframes.json` atomically so future loads index them too. */
    fun appendKeyframesSidecar(
        plyFile: File,
        totalGaussians: Int,
        newRawC2ws16: FloatArray,
        newRawKnorms4: FloatArray,
        count: Int,
    ) {
        if (count <= 0) return
        runCatching {
            val sidecar = File(plyFile.parentFile, plyFile.nameWithoutExtension + ".keyframes.json")
            val root = if (sidecar.isFile) runCatching { JSONObject(sidecar.readText()) }.getOrNull() ?: JSONObject() else JSONObject()
            val arr = root.optJSONArray("keyframes") ?: org.json.JSONArray()
            val baseIdx = arr.length()
            for (i in 0 until count) {
                val cArr = org.json.JSONArray()
                for (j in 0 until 16) cArr.put(newRawC2ws16[i * 16 + j].toDouble())
                val kArr = org.json.JSONArray()
                for (j in 0 until 4) kArr.put(newRawKnorms4[i * 4 + j].toDouble())
                arr.put(
                    JSONObject()
                        .put("name", String.format(Locale.US, "live_%03d", baseIdx + i))
                        .put("c2w", cArr)
                        .put("k_norm", kArr),
                )
            }
            root.put("version", 1)
                .put("gaussians", totalGaussians)
                .put("keyframes", arr)
            val tmp = File(sidecar.parentFile, sidecar.name + ".tmp")
            tmp.writeText(root.toString(2))
            if (!tmp.renameTo(sidecar)) {
                sidecar.writeText(root.toString(2))
                tmp.delete()
            }
        }
    }

    private fun inferScanName(plyFile: File): String? {
        val parent = plyFile.parentFile
        if (parent != null && parent.name == "exports") {
            return parent.parentFile?.name
        }
        val stem = plyFile.nameWithoutExtension
        return when {
            stem.endsWith("-splat") -> stem.removeSuffix("-splat")
            stem.endsWith("_splat") -> stem.removeSuffix("_splat")
            else -> stem
        }.takeIf { it.isNotBlank() }
    }

    private fun findSidecarFile(context: Context, plyFile: File): File? {
        val direct = File(plyFile.parentFile, plyFile.nameWithoutExtension + ".keyframes.json")
        if (direct.isFile && direct.length() > 32L) return direct
        val scanName = inferScanName(plyFile) ?: return null
        val scanSidecar = File(context.filesDir, "scans/$scanName/exports/splat.keyframes.json")
        if (scanSidecar.isFile && scanSidecar.length() > 32L) return scanSidecar
        return null
    }

    private fun findSparseDir(context: Context, plyFile: File): File? {
        val scanName = inferScanName(plyFile) ?: return null
        val d = File(context.filesDir, "scans/$scanName/sparse/0")
        return if (File(d, "cameras.txt").isFile && File(d, "images.txt").isFile) d else null
    }

    private fun parseKeyframesJson(file: File, maxKf: Int): Keyframes? {
        return runCatching {
            val root = JSONObject(file.readText())
            val arr = root.optJSONArray("keyframes") ?: return null
            val n = minOf(arr.length(), maxKf)
            if (n <= 0) return null
            val c2ws = FloatArray(n * 16)
            val ks = FloatArray(n * 4)
            var outCount = 0
            for (i in 0 until n) {
                val obj = arr.optJSONObject(i) ?: continue
                val m = obj.optJSONArray("c2w") ?: continue
                if (m.length() < 16) continue
                for (j in 0 until 16) c2ws[outCount * 16 + j] = m.optDouble(j, 0.0).toFloat()
                val k = obj.optJSONArray("k_norm")
                if (k != null && k.length() >= 4) {
                    for (j in 0 until 4) ks[outCount * 4 + j] = k.optDouble(j, 0.0).toFloat()
                }
                outCount++
            }
            if (outCount <= 0) return null
            Log.i(TAG, "Loaded $outCount keyframes from ${file.name}")
            Keyframes(
                c2ws.copyOf(outCount * 16),
                ks.copyOf(outCount * 4),
                outCount,
                file.name,
            )
        }.getOrNull()
    }

    private data class CamInfo(val fxN: Float, val fyN: Float, val cxN: Float, val cyN: Float)
    private data class ImgPose(val camId: Int, val c2w: FloatArray)

    private fun parseColmapKeyframes(sparseDir: File, maxKf: Int): Keyframes? {
        return runCatching {
            val cams = HashMap<Int, CamInfo>()
            File(sparseDir, "cameras.txt").forEachLine { raw ->
                val line = raw.trim()
                if (line.isEmpty() || line.startsWith("#")) return@forEachLine
                val t = line.split(Regex("\\s+"))
                if (t.size < 8) return@forEachLine
                val id = t[0].toIntOrNull() ?: return@forEachLine
                val model = t[1]
                val w = t[2].toFloat().coerceAtLeast(1f)
                val h = t[3].toFloat().coerceAtLeast(1f)
                val p = t.drop(4).mapNotNull { it.toFloatOrNull() }
                val ci = when (model) {
                    "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL" ->
                        if (p.size >= 3) CamInfo(p[0] / w, p[0] / h, p[1] / w, p[2] / h) else null
                    else ->
                        if (p.size >= 4) CamInfo(p[0] / w, p[1] / h, p[2] / w, p[3] / h) else null
                }
                if (ci != null) cams[id] = ci
            }

            val imgs = ArrayList<ImgPose>()
            val lines = File(sparseDir, "images.txt").readLines()
            var li = 0
            while (li < lines.size) {
                val line = lines[li].trim()
                if (line.isEmpty() || line.startsWith("#")) {
                    li++
                    continue
                }
                val t = line.split(Regex("\\s+"))
                if (t.size >= 10) {
                    val qw = t[1].toDouble(); val qx = t[2].toDouble()
                    val qy = t[3].toDouble(); val qz = t[4].toDouble()
                    val tx = t[5].toDouble(); val ty = t[6].toDouble(); val tz = t[7].toDouble()
                    val camId = t[8].toIntOrNull() ?: -1
                    if (cams.containsKey(camId)) {
                        val nrm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz).coerceAtLeast(1e-12)
                        val w = qw / nrm; val x = qx / nrm; val y = qy / nrm; val z = qz / nrm
                        // R_w2c
                        val r00 = 1 - 2 * (y * y + z * z); val r01 = 2 * (x * y - w * z); val r02 = 2 * (x * z + w * y)
                        val r10 = 2 * (x * y + w * z); val r11 = 1 - 2 * (x * x + z * z); val r12 = 2 * (y * z - w * x)
                        val r20 = 2 * (x * z - w * y); val r21 = 2 * (y * z + w * x); val r22 = 1 - 2 * (x * x + y * y)
                        // c2w = [R^T, -R^T t]
                        val cx = -(r00 * tx + r10 * ty + r20 * tz)
                        val cy = -(r01 * tx + r11 * ty + r21 * tz)
                        val cz = -(r02 * tx + r12 * ty + r22 * tz)
                        imgs += ImgPose(
                            camId,
                            floatArrayOf(
                                r00.toFloat(), r10.toFloat(), r20.toFloat(), cx.toFloat(),
                                r01.toFloat(), r11.toFloat(), r21.toFloat(), cy.toFloat(),
                                r02.toFloat(), r12.toFloat(), r22.toFloat(), cz.toFloat(),
                                0f, 0f, 0f, 1f,
                            ),
                        )
                    }
                }
                li += 2
            }
            if (imgs.isEmpty()) return null

            // Farthest-point sample up to maxKf diverse views
            val count = minOf(maxKf, imgs.size)
            val chosen = ArrayList<Int>(count)
            val minD2 = FloatArray(imgs.size) { Float.MAX_VALUE }
            var cur = 0
            chosen += cur
            while (chosen.size < count) {
                val px = imgs[cur].c2w[3]; val py = imgs[cur].c2w[7]; val pz = imgs[cur].c2w[11]
                var bestIdx = 0; var bestVal = -1f
                for (i in imgs.indices) {
                    val dx = imgs[i].c2w[3] - px
                    val dy = imgs[i].c2w[7] - py
                    val dz = imgs[i].c2w[11] - pz
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 < minD2[i]) minD2[i] = d2
                    if (minD2[i] > bestVal) {
                        bestVal = minD2[i]
                        bestIdx = i
                    }
                }
                cur = bestIdx
                chosen += cur
            }
            chosen.sort()

            val c2ws = FloatArray(count * 16)
            val ks = FloatArray(count * 4)
            for ((outI, idx) in chosen.withIndex()) {
                System.arraycopy(imgs[idx].c2w, 0, c2ws, outI * 16, 16)
                val ci = cams[imgs[idx].camId]!!
                ks[outI * 4 + 0] = ci.fxN
                ks[outI * 4 + 1] = ci.fyN
                ks[outI * 4 + 2] = ci.cxN
                ks[outI * 4 + 3] = ci.cyN
            }
            Log.i(TAG, "Resolved $count metric keyframes from COLMAP ${sparseDir.absolutePath}")
            Keyframes(c2ws, ks, count, "colmap-sparse")
        }.getOrNull()
    }
}
