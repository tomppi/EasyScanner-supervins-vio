package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Builds, serializes, and reads compact `"SFM1"` Real-Photo Sparse-SfM 3D Anchor sidecars
 * (`<stem>.sfmmap.bin`) for 2-World Splat Lock.
 *
 * Reuses the exact metric bundle-adjusted 3D sparse map (`sparse/0/{cameras.txt, images.txt, points3D.txt}`)
 * that Parallax SfM already produced right before ReSplat, sampling 64-D XFeat descriptors directly
 * on the crisp real capture photos so `SplatLockEngine` can lock onto sub-millimeter real-photo
 * 3D anchors whenever near a capture viewpoint while smoothly bridging novel angles with 640x480
 * Virtual-Eye KLT on the ReSplat.
 */
object SfmAnchorMap {
    private const val TAG = "SfmAnchorMap"
    const val EXTENSION = ".sfmmap.bin"
    const val MAGIC = "SFM1"
    const val VERSION = 1
    const val DESC_DIM = 64
    const val REF_W = 640
    const val REF_H = 480

    data class AnchorKeyframe(
        val c2w16: FloatArray,
        val kNorm4: FloatArray,
        val kps640: FloatArray,
        val pts3d: FloatArray,
        val descs64: FloatArray,
        val errPx640: FloatArray,
    ) {
        val count: Int get() = kps640.size / 2
    }

    internal data class PreparedKeyframe(
        val imageFile: File,
        val camW: Int,
        val camH: Int,
        val c2w16: FloatArray,
        val kNorm4: FloatArray,
        val kps640: FloatArray,
        val pts3d: FloatArray,
        val errPx640: FloatArray,
    ) {
        val count: Int get() = kps640.size / 2
    }

    private data class ColmapCam(
        val id: Int,
        val w: Int,
        val h: Int,
        val fxN: Float,
        val fyN: Float,
        val cxN: Float,
        val cyN: Float,
    )

    private data class ColmapPt3D(
        val x: Float,
        val y: Float,
        val z: Float,
        val errPxRaw: Float,
        val trackLen: Int,
    )

    private data class RawImgObs(
        val name: String,
        val camId: Int,
        val c2w16: FloatArray,
        val w2c12: FloatArray,
        val obs2d3d: List<Triple<Float, Float, Long>>,
    )

    /** Pure JVM parser selecting up to [maxKeyframes] FPS-diverse COLMAP views with clean 2D-3D tracks. */
    internal fun parseColmapSparse(
        sparseDir: File,
        imagesDir: File,
        maxKeyframes: Int = 24,
        maxPtsPerKf: Int = 280,
    ): List<PreparedKeyframe> {
        val camFile = File(sparseDir, "cameras.txt")
        val imgFile = File(sparseDir, "images.txt")
        val ptsFile = File(sparseDir, "points3D.txt")
        if (!camFile.isFile || !imgFile.isFile || !ptsFile.isFile || !imagesDir.isDirectory) {
            return emptyList()
        }

        val cams = HashMap<Int, ColmapCam>()
        camFile.forEachLine { raw ->
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#")) return@forEachLine
            val t = line.split(Regex("\\s+"))
            if (t.size < 7) return@forEachLine
            val id = t[0].toIntOrNull() ?: return@forEachLine
            val model = t[1]
            val w = t[2].toIntOrNull()?.coerceAtLeast(1) ?: return@forEachLine
            val h = t[3].toIntOrNull()?.coerceAtLeast(1) ?: return@forEachLine
            val p = t.drop(4).mapNotNull { it.toFloatOrNull() }
            val cam = when (model) {
                "SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL" ->
                    if (p.size >= 3) ColmapCam(id, w, h, p[0] / w, p[0] / h, p[1] / w, p[2] / h) else null
                else ->
                    if (p.size >= 4) ColmapCam(id, w, h, p[0] / w, p[1] / h, p[2] / w, p[3] / h) else null
            }
            if (cam != null) cams[id] = cam
        }
        if (cams.isEmpty()) return emptyList()

        // Parse points3D.txt: POINT3D_ID X Y Z R G B ERROR TRACK[] (pairs of IMAGE_ID POINT2D_IDX)
        val pts3dAll = HashMap<Long, ColmapPt3D>(4096)
        var track3Count = 0
        ptsFile.forEachLine { raw ->
            val line = raw.trim()
            if (line.isEmpty() || line.startsWith("#")) return@forEachLine
            val t = line.split(Regex("\\s+"))
            if (t.size < 8) return@forEachLine
            val id = t[0].toLongOrNull() ?: return@forEachLine
            val x = t[1].toFloatOrNull() ?: return@forEachLine
            val y = t[2].toFloatOrNull() ?: return@forEachLine
            val z = t[3].toFloatOrNull() ?: return@forEachLine
            val err = t[7].toFloatOrNull() ?: return@forEachLine
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || !err.isFinite()) return@forEachLine
            val trackLen = ((t.size - 8) / 2).coerceAtLeast(0)
            if (trackLen < 2) return@forEachLine
            if (trackLen >= 3) track3Count++
            pts3dAll[id] = ColmapPt3D(x, y, z, err.coerceAtLeast(0.05f), trackLen)
        }
        if (pts3dAll.size < 20) return emptyList()
        val minTrackLen = if (track3Count >= 80) 3 else 2

        // Parse images.txt (pose line + 2D-3D observation line)
        val rawImgs = ArrayList<RawImgObs>()
        val lines = imgFile.readLines()
        var li = 0
        while (li < lines.size) {
            val line = lines[li].trim()
            if (line.isEmpty() || line.startsWith("#")) {
                li++
                continue
            }
            val obsLine = if (li + 1 < lines.size) lines[li + 1].trim() else ""
            li += 2

            val t = line.split(Regex("\\s+"))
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
            if (!cams.containsKey(camId)) continue
            if (!File(imagesDir, name).isFile) continue

            val nrm = sqrt(qw * qw + qx * qx + qy * qy + qz * qz).coerceAtLeast(1e-12)
            val w = qw / nrm; val x = qx / nrm; val y = qy / nrm; val z = qz / nrm
            val r00 = 1 - 2 * (y * y + z * z); val r01 = 2 * (x * y - w * z); val r02 = 2 * (x * z + w * y)
            val r10 = 2 * (x * y + w * z); val r11 = 1 - 2 * (x * x + z * z); val r12 = 2 * (y * z - w * x)
            val r20 = 2 * (x * z - w * y); val r21 = 2 * (y * z + w * x); val r22 = 1 - 2 * (x * x + y * y)
            val cx = -(r00 * tx + r10 * ty + r20 * tz)
            val cy = -(r01 * tx + r11 * ty + r21 * tz)
            val cz = -(r02 * tx + r12 * ty + r22 * tz)

            val c2w = floatArrayOf(
                r00.toFloat(), r10.toFloat(), r20.toFloat(), cx.toFloat(),
                r01.toFloat(), r11.toFloat(), r21.toFloat(), cy.toFloat(),
                r02.toFloat(), r12.toFloat(), r22.toFloat(), cz.toFloat(),
                0f, 0f, 0f, 1f,
            )
            val w2c = floatArrayOf(
                r00.toFloat(), r01.toFloat(), r02.toFloat(), tx.toFloat(),
                r10.toFloat(), r11.toFloat(), r12.toFloat(), ty.toFloat(),
                r20.toFloat(), r21.toFloat(), r22.toFloat(), tz.toFloat(),
            )
            if (!c2w.all { it.isFinite() }) continue

            val obsList = ArrayList<Triple<Float, Float, Long>>()
            if (obsLine.isNotEmpty() && !obsLine.startsWith("#")) {
                val ot = obsLine.split(Regex("\\s+"))
                var k = 0
                while (k + 2 < ot.size) {
                    val p3id = ot[k + 2].toLongOrNull() ?: -1L
                    if (p3id >= 0L) {
                        val ox = ot[k].toFloatOrNull()
                        val oy = ot[k + 1].toFloatOrNull()
                        if (ox != null && oy != null && ox.isFinite() && oy.isFinite()) {
                            obsList.add(Triple(ox, oy, p3id))
                        }
                    }
                    k += 3
                }
            }
            if (obsList.size >= 16) {
                rawImgs.add(RawImgObs(name, camId, c2w, w2c, obsList))
            }
        }
        if (rawImgs.isEmpty()) return emptyList()

        // Filter & build per-image spatially-NMSed 2D-3D observation tables
        data class CandObs(
            val u640: Float,
            val v640: Float,
            val px: Float,
            val py: Float,
            val pz: Float,
            val err640: Float,
            val trackLen: Int,
        )

        val eligible = ArrayList<PreparedKeyframe>(rawImgs.size)
        for (im in rawImgs) {
            val cam = cams[im.camId] ?: continue
            val sx = REF_W.toFloat() / cam.w.toFloat()
            val sy = REF_H.toFloat() / cam.h.toFloat()
            val errScale = REF_W.toFloat() / max(cam.w, cam.h).toFloat()

            val cands = ArrayList<CandObs>(im.obs2d3d.size)
            for ((oxColmap, oyColmap, p3id) in im.obs2d3d) {
                val p3 = pts3dAll[p3id] ?: continue
                if (p3.trackLen < minTrackLen) continue
                val err640 = p3.errPxRaw * errScale
                if (err640 > 2.2f) continue

                // COLMAP writes (pixel + 0.5); map back to 0-based 640x480 pixel center coordinates
                val u640 = (oxColmap - 0.5f) * sx
                val v640 = (oyColmap - 0.5f) * sy
                if (u640 < 8f || u640 > (REF_W - 9).toFloat() || v640 < 8f || v640 > (REF_H - 9).toFloat()) continue

                // Camera-space depth sanity check (reject points behind camera or far room walls)
                val zc = im.w2c12[8] * p3.x + im.w2c12[9] * p3.y + im.w2c12[10] * p3.z + im.w2c12[11]
                if (!zc.isFinite() || zc < 0.06f || zc > 10.0f) continue

                cands.add(CandObs(u640, v640, p3.x, p3.y, p3.z, err640.coerceIn(0.15f, 2.2f), p3.trackLen))
            }
            if (cands.size < 16) continue

            // Prioritize longest multi-view tracks and sharpest BA reprojection errors
            cands.sortWith(compareByDescending<CandObs> { it.trackLen }.thenBy { it.err640 })

            val kept = ArrayList<CandObs>(minOf(cands.size, maxPtsPerKf))
            val minDist2 = 10f * 10f
            for (c in cands) {
                if (kept.size >= maxPtsPerKf) break
                var dup = false
                for (ex in kept) {
                    val dx = c.u640 - ex.u640
                    val dy = c.v640 - ex.v640
                    if (dx * dx + dy * dy < minDist2) {
                        dup = true
                        break
                    }
                }
                if (!dup) kept.add(c)
            }
            if (kept.size < 16) continue

            val kps = FloatArray(kept.size * 2)
            val pts = FloatArray(kept.size * 3)
            val errs = FloatArray(kept.size)
            for (i in kept.indices) {
                val c = kept[i]
                kps[i * 2 + 0] = c.u640
                kps[i * 2 + 1] = c.v640
                pts[i * 3 + 0] = c.px
                pts[i * 3 + 1] = c.py
                pts[i * 3 + 2] = c.pz
                errs[i] = c.err640
            }
            eligible.add(
                PreparedKeyframe(
                    imageFile = File(imagesDir, im.name),
                    camW = cam.w,
                    camH = cam.h,
                    c2w16 = im.c2w16,
                    kNorm4 = floatArrayOf(cam.fxN, cam.fyN, cam.cxN, cam.cyN),
                    kps640 = kps,
                    pts3d = pts,
                    errPx640 = errs,
                ),
            )
        }
        if (eligible.isEmpty()) return emptyList()

        // Farthest-point sample up to maxKeyframes spatially diverse views
        val k = minOf(maxKeyframes.coerceAtLeast(1), eligible.size)
        if (k >= eligible.size) return eligible

        val chosen = ArrayList<Int>(k)
        val minD2 = FloatArray(eligible.size) { Float.POSITIVE_INFINITY }
        var cur = 0
        chosen.add(cur)
        while (chosen.size < k) {
            val px = eligible[cur].c2w16[3]
            val py = eligible[cur].c2w16[7]
            val pz = eligible[cur].c2w16[11]
            var bestIdx = 0
            var bestVal = -1f
            for (i in eligible.indices) {
                val dx = eligible[i].c2w16[3] - px
                val dy = eligible[i].c2w16[7] - py
                val dz = eligible[i].c2w16[11] - pz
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
        return chosen.map { eligible[it] }
    }

    /** Writes compact binary `"SFM1"` sidecar atomically (matches C++ `SplatLockEngine::loadSfmMap`). */
    fun writeBinary(outFile: File, keyframes: List<AnchorKeyframe>): Boolean {
        val valid = keyframes.filter {
            it.c2w16.size == 16 &&
                it.kNorm4.size == 4 &&
                it.count >= 16 &&
                it.pts3d.size == it.count * 3 &&
                it.descs64.size == it.count * DESC_DIM &&
                it.errPx640.size == it.count
        }
        if (valid.isEmpty()) return false
        outFile.parentFile?.mkdirs()
        val tmp = File(outFile.parentFile, outFile.name + ".tmp")
        return runCatching {
            BufferedOutputStream(FileOutputStream(tmp), 65536).use { os ->
                val hdr = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
                hdr.put(MAGIC.toByteArray(Charsets.US_ASCII))
                hdr.putInt(VERSION)
                hdr.putInt(valid.size)
                hdr.putInt(DESC_DIM)
                os.write(hdr.array())

                for (kf in valid) {
                    val n = kf.count
                    val bytes = (16 + 4 + 1 + n * (2 + 3 + DESC_DIM + 1)) * 4
                    val bb = ByteBuffer.allocate(bytes).order(ByteOrder.LITTLE_ENDIAN)
                    for (v in kf.c2w16) bb.putFloat(v)
                    for (v in kf.kNorm4) bb.putFloat(v)
                    bb.putInt(n)
                    for (v in kf.kps640) bb.putFloat(v)
                    for (v in kf.pts3d) bb.putFloat(v)
                    for (v in kf.descs64) bb.putFloat(v)
                    for (v in kf.errPx640) bb.putFloat(v)
                    os.write(bb.array())
                }
            }
            if (!tmp.renameTo(outFile)) {
                tmp.copyTo(outFile, overwrite = true)
                tmp.delete()
            }
            true
        }.onFailure {
            tmp.delete()
            Log.w(TAG, "Failed writing ${outFile.name}: ${it.message}")
        }.getOrDefault(false)
    }

    /** Reads binary `"SFM1"` sidecar back (for verification & unit tests). */
    fun readBinary(file: File): List<AnchorKeyframe>? {
        if (!file.isFile || file.length() < 32L) return null
        return runCatching {
            BufferedInputStream(FileInputStream(file), 65536).use { ins ->
                fun readExact(n: Int): ByteArray? {
                    val buf = ByteArray(n)
                    var off = 0
                    while (off < n) {
                        val r = ins.read(buf, off, n - off)
                        if (r <= 0) return null
                        off += r
                    }
                    return buf
                }
                val hdrBytes = readExact(16) ?: return@use null
                val hdr = ByteBuffer.wrap(hdrBytes).order(ByteOrder.LITTLE_ENDIAN)
                val magic = String(hdrBytes, 0, 4, Charsets.US_ASCII)
                hdr.position(4)
                val ver = hdr.int
                val numKfs = hdr.int
                val dim = hdr.int
                if (magic != MAGIC || ver != VERSION || dim != DESC_DIM || numKfs <= 0 || numKfs > 64) {
                    return@use null
                }
                val out = ArrayList<AnchorKeyframe>(numKfs)
                for (ki in 0 until numKfs) {
                    val metaBytes = readExact(21 * 4) ?: return@use null
                    val mb = ByteBuffer.wrap(metaBytes).order(ByteOrder.LITTLE_ENDIAN)
                    val c2w = FloatArray(16) { mb.float }
                    val kn = FloatArray(4) { mb.float }
                    val n = mb.int
                    if (n <= 0 || n > 512) return@use null
                    val payBytes = readExact(n * (2 + 3 + dim + 1) * 4) ?: return@use null
                    val pb = ByteBuffer.wrap(payBytes).order(ByteOrder.LITTLE_ENDIAN)
                    val kps = FloatArray(n * 2) { pb.float }
                    val pts = FloatArray(n * 3) { pb.float }
                    val descs = FloatArray(n * dim) { pb.float }
                    val errs = FloatArray(n) { pb.float }
                    out.add(AnchorKeyframe(c2w, kn, kps, pts, descs, errs))
                }
                out
            }
        }.getOrNull()
    }

    /**
     * Builds `<outFile>` from COLMAP `sparse/0/` + real capture photos in [imagesDir] by sampling
     * 64-D XFeat descriptors directly on the crisp real photos using [existingSpHandle] (or a
     * short-lived XFeat handle if 0). Returns the number of keyframes written (0 on failure).
     */
    fun buildFromSparse(
        context: Context,
        sparseDir: File,
        imagesDir: File,
        outFile: File,
        existingSpHandle: Long = 0L,
        maxKeyframes: Int = 24,
    ): Int {
        val t0 = System.nanoTime()
        val prepared = parseColmapSparse(sparseDir, imagesDir, maxKeyframes = maxKeyframes)
        if (prepared.isEmpty()) return 0

        var ownHandle = 0L
        val spHandle = if (existingSpHandle !in -4L..0L) {
            existingSpHandle
        } else {
            val libDir = context.applicationInfo.nativeLibraryDir ?: return 0
            val xfeatFile = runCatching {
                AssetCopy.ensure(context, "xfeat.tflite", File(context.filesDir, "xfeat.tflite"))
            }.getOrNull() ?: return 0
            val h = runCatching {
                SpTflite.create(libDir, xfeatFile.absolutePath, 600.0, 600.0, 320.0, 240.0)
            }.getOrDefault(0L)
            if (h in -4L..0L) return 0
            ownHandle = h
            h
        }

        return try {
            val built = ArrayList<AnchorKeyframe>(prepared.size)
            val gray640 = ByteArray(REF_W * REF_H)
            val argbRow = IntArray(REF_W * REF_H)
            var totalPts = 0
            for (pk in prepared) {
                if (!decodeGray640(pk.imageFile, gray640, argbRow)) continue
                val descs = SpTflite.sampleDescriptorsAt(spHandle, gray640, pk.kps640, pk.count) ?: continue
                if (descs.size < pk.count * DESC_DIM) continue
                val descTrim = if (descs.size == pk.count * DESC_DIM) descs else descs.copyOf(pk.count * DESC_DIM)
                built.add(
                    AnchorKeyframe(
                        c2w16 = pk.c2w16,
                        kNorm4 = pk.kNorm4,
                        kps640 = pk.kps640,
                        pts3d = pk.pts3d,
                        descs64 = descTrim,
                        errPx640 = pk.errPx640,
                    ),
                )
                totalPts += pk.count
            }
            if (built.isEmpty()) return 0
            if (!writeBinary(outFile, built)) return 0
            val ms = (System.nanoTime() - t0) / 1e6
            Log.i(
                TAG,
                "Built ${outFile.name}: ${built.size} real-photo SfM anchor KFs ($totalPts 3D pts) in ${ms.toInt()} ms",
            )
            built.size
        } catch (t: Throwable) {
            Log.w(TAG, "buildFromSparse failed: ${t.message}")
            0
        } finally {
            if (ownHandle !in -4L..0L) {
                runCatching { SpTflite.close(ownHandle) }
            }
        }
    }

    private fun decodeGray640(imageFile: File, outGray640: ByteArray, argbScratch: IntArray): Boolean {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(imageFile.absolutePath, bounds)
        val w = bounds.outWidth
        val h = bounds.outHeight
        if (w <= 0 || h <= 0) return false

        var sample = 1
        while ((w / (sample * 2)) >= REF_W && (h / (sample * 2)) >= REF_H) {
            sample *= 2
        }
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val bmp = BitmapFactory.decodeFile(imageFile.absolutePath, opts) ?: return false
        val scaled = try {
            if (bmp.width == REF_W && bmp.height == REF_H) {
                bmp
            } else {
                Bitmap.createScaledBitmap(bmp, REF_W, REF_H, true)
            }
        } catch (_: Throwable) {
            bmp.recycle()
            return false
        }
        try {
            scaled.getPixels(argbScratch, 0, REF_W, 0, 0, REF_W, REF_H)
            for (i in 0 until REF_W * REF_H) {
                val px = argbScratch[i]
                val r = (px ushr 16) and 0xFF
                val g = (px ushr 8) and 0xFF
                val b = px and 0xFF
                outGray640[i] = ((77 * r + 150 * g + 29 * b + 128) ushr 8).toByte()
            }
            return true
        } finally {
            if (scaled !== bmp) scaled.recycle()
            bmp.recycle()
        }
    }
}
