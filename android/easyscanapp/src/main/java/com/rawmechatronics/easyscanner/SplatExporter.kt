package com.rawmechatronics.easyscanner

import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.floor

/**
 * Converts a binary little-endian (or ASCII) PLY point cloud (Z-up, arbitrary vertex schema
 * including 15-byte XYZ+RGB and 27-byte oriented XYZ+NXYZ+RGB clouds) into the 32-byte `.splat`
 * format used by Aholo / web splat viewers.
 *
 * Output coordinates use the right-handed (`det = +1`) Z-up -> COLMAP Y-down rotation
 * `(x - cx, -(z - cz), +(y - cy))` centred at the cloud midpoint, with isotropic Gaussian scales
 * estimated from the 5th–95th percentile object span and identity quaternion `(255, 128, 128, 128)`.
 */
object SplatExporter {

    private data class PlyProp(
        val name: String,
        val type: String,
        val offset: Int,
        val size: Int,
    )

    private fun plyTypeSize(t: String): Int = when (t) {
        "char", "uchar", "int8", "uint8" -> 1
        "short", "ushort", "int16", "uint16" -> 2
        "int", "uint", "int32", "uint32", "float", "float32" -> 4
        "double", "float64" -> 8
        else -> 0
    }

    fun convert(ply: File, out: File, voxelMm: Float = 3f): Int {
        if (!ply.exists()) return -1
        val data = ply.readBytes()
        val headerBounds = findEndHeader(data) ?: return -1
        val headerEnd = headerBounds.first
        val start = headerBounds.second
        val header = String(data, 0, headerEnd, Charsets.US_ASCII)
        val lines = header.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        val isAscii = lines.any { it.startsWith("format ascii") }
        val isBigEndian = lines.any { it.startsWith("format binary_big_endian") }
        if (isBigEndian) return -1

        var section = ""
        var n = -1
        val props = ArrayList<PlyProp>()
        var stride = 0
        for (line in lines) {
            if (line.startsWith("comment ")) continue
            if (line.startsWith("element ")) {
                val parts = line.split(Regex("\\s+"))
                section = parts.getOrNull(1).orEmpty()
                if (section == "vertex") {
                    n = parts.getOrNull(2)?.toIntOrNull() ?: return -1
                }
            } else if (section == "vertex" && line.startsWith("property ")) {
                val parts = line.split(Regex("\\s+"))
                if (parts.size < 3 || parts[1] == "list") return -1
                val sz = plyTypeSize(parts[1])
                if (sz <= 0) return -1
                props += PlyProp(parts[2], parts[1], stride, sz)
                stride += sz
            }
        }
        if (n <= 0 || props.isEmpty()) return -1

        val px = props.firstOrNull { it.name == "x" } ?: return -1
        val py = props.firstOrNull { it.name == "y" } ?: return -1
        val pz = props.firstOrNull { it.name == "z" } ?: return -1
        val pr = props.firstOrNull { it.name == "red" || it.name == "r" }
        val pg = props.firstOrNull { it.name == "green" || it.name == "g" }
        val pb = props.firstOrNull { it.name == "blue" || it.name == "b" }

        val xs: FloatArray
        val ys: FloatArray
        val zs: FloatArray
        val rs: ByteArray
        val gs: ByteArray
        val bs: ByteArray
        var validCount = 0

        if (!isAscii) {
            if (stride <= 0 || start.toLong() + n.toLong() * stride.toLong() > data.size.toLong()) return -1
            val bb = ByteBuffer.wrap(data).order(ByteOrder.LITTLE_ENDIAN)
            xs = FloatArray(n); ys = FloatArray(n); zs = FloatArray(n)
            rs = ByteArray(n); gs = ByteArray(n); bs = ByteArray(n)
            for (i in 0 until n) {
                val o = start + i * stride
                val x = readCoordFloat(bb, data, o, px)
                val y = readCoordFloat(bb, data, o, py)
                val z = readCoordFloat(bb, data, o, pz)
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                xs[validCount] = x; ys[validCount] = y; zs[validCount] = z
                rs[validCount] = readColorByte(bb, data, o, pr)
                gs[validCount] = readColorByte(bb, data, o, pg)
                bs[validCount] = readColorByte(bb, data, o, pb)
                validCount++
            }
        } else {
            val ix = props.indexOf(px); val iy = props.indexOf(py); val iz = props.indexOf(pz)
            val ir = pr?.let { props.indexOf(it) } ?: -1
            val ig = pg?.let { props.indexOf(it) } ?: -1
            val ib = pb?.let { props.indexOf(it) } ?: -1
            val isFloatR = pr?.type == "float" || pr?.type == "float32" || pr?.type == "double" || pr?.type == "float64"
            val isFloatG = pg?.type == "float" || pg?.type == "float32" || pg?.type == "double" || pg?.type == "float64"
            val isFloatB = pb?.type == "float" || pb?.type == "float32" || pb?.type == "double" || pb?.type == "float64"
            xs = FloatArray(n); ys = FloatArray(n); zs = FloatArray(n)
            rs = ByteArray(n); gs = ByteArray(n); bs = ByteArray(n)
            val body = String(data, start, data.size - start, Charsets.US_ASCII)
            var idx = 0
            for (rawLine in body.lineSequence()) {
                if (idx >= n) break
                val t = rawLine.trim()
                if (t.isEmpty()) continue
                val cols = t.split(Regex("\\s+"))
                val x = cols.getOrNull(ix)?.toFloatOrNull()
                val y = cols.getOrNull(iy)?.toFloatOrNull()
                val z = cols.getOrNull(iz)?.toFloatOrNull()
                if (x != null && y != null && z != null && x.isFinite() && y.isFinite() && z.isFinite()) {
                    xs[validCount] = x; ys[validCount] = y; zs[validCount] = z
                    rs[validCount] = parseAsciiColor(cols.getOrNull(ir), isFloatR)
                    gs[validCount] = parseAsciiColor(cols.getOrNull(ig), isFloatG)
                    bs[validCount] = parseAsciiColor(cols.getOrNull(ib), isFloatB)
                    validCount++
                }
                idx++
            }
        }

        if (validCount == 0) return 0

        var minx = Float.MAX_VALUE; var miny = Float.MAX_VALUE; var minz = Float.MAX_VALUE
        var maxx = -Float.MAX_VALUE; var maxy = -Float.MAX_VALUE; var maxz = -Float.MAX_VALUE
        for (i in 0 until validCount) {
            val x = xs[i]; val y = ys[i]; val z = zs[i]
            if (x < minx) minx = x; if (x > maxx) maxx = x
            if (y < miny) miny = y; if (y > maxy) maxy = y
            if (z < minz) minz = z; if (z > maxz) maxz = z
        }
        val cx = (minx + maxx) / 2f; val cy = (miny + maxy) / 2f; val cz = (minz + maxz) / 2f

        val selIdx: IntArray?
        val selCount: Int
        if (voxelMm <= 0f) {
            selIdx = null
            selCount = validCount
        } else {
            val seen = HashSet<Long>()
            val tmp = IntArray(validCount)
            var outN = 0
            for (i in 0 until validCount) {
                // Mask each axis to 21 signed-safe bits in a 64-bit key so negative coordinates never
                // clobber adjacent fields and large clouds (>3 m) never collide across 10-bit wraparound.
                val kx = floor((xs[i] / voxelMm).toDouble()).toInt()
                val ky = floor((ys[i] / voxelMm).toDouble()).toInt()
                val kz = floor((zs[i] / voxelMm).toDouble()).toInt()
                val key = ((kx.toLong() and 0x1FFFFFL) shl 42) or
                    ((ky.toLong() and 0x1FFFFFL) shl 21) or
                    (kz.toLong() and 0x1FFFFFL)
                if (seen.add(key)) tmp[outN++] = i
            }
            selIdx = tmp
            selCount = outN
        }
        if (selCount == 0) return 0

        // Estimate crisp isotropic Gaussian radius from 5th-95th percentile object span and point
        // density (immune to stray outliers and unit-agnostic across mm/m clouds). Aholo renders
        // Gaussians out to ~3 sigma, so ~0.28 * spacing gives razor-sharp points instead of blobs.
        val sampleStep = (selCount / 20_000).coerceAtLeast(1)
        val sampleCap = (selCount + sampleStep - 1) / sampleStep
        val sx = FloatArray(sampleCap); val sy = FloatArray(sampleCap); val sz = FloatArray(sampleCap)
        var sn = 0
        var siSample = 0
        while (siSample < selCount && sn < sampleCap) {
            val idx = selIdx?.get(siSample) ?: siSample
            sx[sn] = xs[idx]; sy[sn] = ys[idx]; sz[sn] = zs[idx]
            sn++
            siSample += sampleStep
        }
        java.util.Arrays.sort(sx, 0, sn)
        java.util.Arrays.sort(sy, 0, sn)
        java.util.Arrays.sort(sz, 0, sn)
        val lo = (sn * 0.05).toInt().coerceIn(0, sn - 1)
        val hi = (sn * 0.95).toInt().coerceIn(lo, sn - 1)
        val p95Span = maxOf(sx[hi] - sx[lo], sy[hi] - sy[lo], sz[hi] - sz[lo])
            .takeIf { it > 1e-4f }
            ?: maxOf(maxx - minx, maxy - miny, maxz - minz).coerceAtLeast(1e-3f)
        val densityScale = (p95Span / kotlin.math.sqrt(selCount.toFloat()).coerceAtLeast(25f) * 0.28f)
            .coerceIn(p95Span * 0.00035f, p95Span * 0.005f)
        val scaleOut = if (voxelMm > 0f) minOf(voxelMm * 0.35f, densityScale).coerceAtLeast(p95Span * 0.00035f) else densityScale

        val rec = ByteArray(32)
        val recBuf = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN)
        BufferedOutputStream(FileOutputStream(out), 64 * 1024).use { bos ->
            for (si in 0 until selCount) {
                val i = selIdx?.get(si) ?: si
                recBuf.clear()
                // Right-handed (det = +1) Z-up -> Aholo COLMAP Y-down (camera.up = (0, -1, 0)):
                // (x, y, z) -> (x - cx, -(z - cz), +(y - cy)).
                recBuf.putFloat(xs[i] - cx)
                recBuf.putFloat(-(zs[i] - cz))
                recBuf.putFloat(ys[i] - cy)
                recBuf.putFloat(scaleOut); recBuf.putFloat(scaleOut); recBuf.putFloat(scaleOut)
                recBuf.put(rs[i]); recBuf.put(gs[i]); recBuf.put(bs[i]); recBuf.put(0xff.toByte())
                // Identity quaternion (w=1, x=0, y=0, z=0) packed as (255, 128, 128, 128).
                recBuf.put(0xff.toByte()); recBuf.put(128.toByte()); recBuf.put(128.toByte()); recBuf.put(128.toByte())
                bos.write(rec, 0, 32)
            }
        }
        return selCount
    }

    /**
     * Zero-copy streaming `.splat` writer directly from packed metre coordinates `[x0,y0,z0,...]`:
     * writes the exact same millimetre right-handed COLMAP Y-down Gaussians and height color ramp
     * as `LaserOnlyExporter` + [convert] without reading the `.ply` back into RAM or boxing floats.
     */
    fun writeHeightColoredSplatMm(
        out: File,
        xyzM: FloatArray,
        count: Int,
        minZM: Float,
        maxZM: Float,
    ): Int {
        if (count <= 0 || count * 3 > xyzM.size) return 0
        var minx = Float.MAX_VALUE; var miny = Float.MAX_VALUE; var minz = Float.MAX_VALUE
        var maxx = -Float.MAX_VALUE; var maxy = -Float.MAX_VALUE; var maxz = -Float.MAX_VALUE
        for (i in 0 until count) {
            val o = i * 3
            val x = xyzM[o] * 1000f; val y = xyzM[o + 1] * 1000f; val z = xyzM[o + 2] * 1000f
            if (x < minx) minx = x; if (x > maxx) maxx = x
            if (y < miny) miny = y; if (y > maxy) maxy = y
            if (z < minz) minz = z; if (z > maxz) maxz = z
        }
        val cx = (minx + maxx) * 0.5f; val cy = (miny + maxy) * 0.5f; val cz = (minz + maxz) * 0.5f

        val sampleStep = (count / 20_000).coerceAtLeast(1)
        val sampleCap = (count + sampleStep - 1) / sampleStep
        val sx = FloatArray(sampleCap); val sy = FloatArray(sampleCap); val sz = FloatArray(sampleCap)
        var sn = 0
        var siSample = 0
        while (siSample < count && sn < sampleCap) {
            val o = siSample * 3
            sx[sn] = xyzM[o] * 1000f; sy[sn] = xyzM[o + 1] * 1000f; sz[sn] = xyzM[o + 2] * 1000f
            sn++
            siSample += sampleStep
        }
        java.util.Arrays.sort(sx, 0, sn)
        java.util.Arrays.sort(sy, 0, sn)
        java.util.Arrays.sort(sz, 0, sn)
        val lo = (sn * 0.05).toInt().coerceIn(0, sn - 1)
        val hi = (sn * 0.95).toInt().coerceIn(lo, sn - 1)
        val p95Span = maxOf(sx[hi] - sx[lo], sy[hi] - sy[lo], sz[hi] - sz[lo])
            .takeIf { it > 1e-4f }
            ?: maxOf(maxx - minx, maxy - miny, maxz - minz).coerceAtLeast(1e-3f)
        val scaleOut = (p95Span / kotlin.math.sqrt(count.toFloat()).coerceAtLeast(25f) * 0.28f)
            .coerceIn(p95Span * 0.00035f, p95Span * 0.005f)

        val zSpanM = (maxZM - minZM).coerceAtLeast(1e-4f)
        val rec = ByteArray(32)
        val recBuf = ByteBuffer.wrap(rec).order(ByteOrder.LITTLE_ENDIAN)
        BufferedOutputStream(FileOutputStream(out), 64 * 1024).use { bos ->
            for (i in 0 until count) {
                val o = i * 3
                val xMm = xyzM[o] * 1000f
                val yMm = xyzM[o + 1] * 1000f
                val zM = xyzM[o + 2]
                val zMm = zM * 1000f
                val t = ((zM - minZM) / zSpanM).coerceIn(0f, 1f)
                val r = (36 + 215 * t).toInt().coerceIn(0, 255).toByte()
                val g = (190 + 50 * (1f - kotlin.math.abs(2f * t - 1f))).toInt().coerceIn(0, 255).toByte()
                val b = (240 * (1f - t) + 30).toInt().coerceIn(0, 255).toByte()
                recBuf.clear()
                recBuf.putFloat(xMm - cx)
                recBuf.putFloat(-(zMm - cz))
                recBuf.putFloat(yMm - cy)
                recBuf.putFloat(scaleOut); recBuf.putFloat(scaleOut); recBuf.putFloat(scaleOut)
                recBuf.put(r); recBuf.put(g); recBuf.put(b); recBuf.put(0xff.toByte())
                recBuf.put(0xff.toByte()); recBuf.put(128.toByte()); recBuf.put(128.toByte()); recBuf.put(128.toByte())
                bos.write(rec, 0, 32)
            }
        }
        return count
    }

    private fun readCoordFloat(bb: ByteBuffer, data: ByteArray, base: Int, p: PlyProp): Float = when (p.type) {
        "float", "float32" -> bb.getFloat(base + p.offset)
        "double", "float64" -> bb.getDouble(base + p.offset).toFloat()
        "char", "int8" -> data[base + p.offset].toFloat()
        "uchar", "uint8" -> (data[base + p.offset].toInt() and 0xff).toFloat()
        "short", "int16" -> bb.getShort(base + p.offset).toFloat()
        "ushort", "uint16" -> (bb.getShort(base + p.offset).toInt() and 0xffff).toFloat()
        "int", "int32" -> bb.getInt(base + p.offset).toFloat()
        "uint", "uint32" -> (bb.getInt(base + p.offset).toLong() and 0xffffffffL).toFloat()
        else -> Float.NaN
    }

    private fun readColorByte(bb: ByteBuffer, data: ByteArray, base: Int, p: PlyProp?): Byte {
        if (p == null) return 0xd8.toByte()
        return when (p.type) {
            "uchar", "uint8", "char", "int8" -> data[base + p.offset]
            "ushort", "uint16" -> ((bb.getShort(base + p.offset).toInt() and 0xffff) ushr 8).toByte()
            "float", "float32" -> (bb.getFloat(base + p.offset).coerceIn(0f, 1f) * 255f).toInt().coerceIn(0, 255).toByte()
            "double", "float64" -> (bb.getDouble(base + p.offset).coerceIn(0.0, 1.0) * 255.0).toInt().coerceIn(0, 255).toByte()
            "int", "uint", "int32", "uint32" -> bb.getInt(base + p.offset).coerceIn(0, 255).toByte()
            else -> 0xd8.toByte()
        }
    }

    private fun parseAsciiColor(token: String?, isFloat: Boolean): Byte {
        if (token == null) return 0xd8.toByte()
        return if (isFloat) {
            val f = token.toFloatOrNull() ?: return 0xd8.toByte()
            (f.coerceIn(0f, 1f) * 255f).toInt().coerceIn(0, 255).toByte()
        } else {
            (token.toIntOrNull() ?: 216).coerceIn(0, 255).toByte()
        }
    }

    /** Matches `end_header` strictly on its own line and returns `(headerEnd, payloadStart)`. */
    private fun findEndHeader(data: ByteArray): Pair<Int, Int>? {
        val marker = "end_header".toByteArray(Charsets.US_ASCII)
        val limit = (data.size - marker.size).coerceAtMost(256 * 1024)
        var i = 0
        while (i <= limit) {
            val atLineStart = i == 0 || data[i - 1] == '\n'.code.toByte()
            if (atLineStart) {
                var matched = true
                for (j in marker.indices) {
                    if (data[i + j] != marker[j]) {
                        matched = false
                        break
                    }
                }
                if (matched) {
                    val after = i + marker.size
                    if (after == data.size) return i to after
                    if (data[after] == '\n'.code.toByte()) return i to (after + 1)
                    if (data[after] == '\r'.code.toByte() && after + 1 < data.size && data[after + 1] == '\n'.code.toByte()) {
                        return i to (after + 2)
                    }
                }
            }
            i++
        }
        return null
    }
}
