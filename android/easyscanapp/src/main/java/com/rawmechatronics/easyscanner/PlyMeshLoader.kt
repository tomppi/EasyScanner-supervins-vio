package com.rawmechatronics.easyscanner

import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Fast binary little-endian triangle-mesh `.ply` parser that builds [AdaptiveDepthMesh.MeshData]
 * directly for EasyScanner's OpenGL ES 3.0 [LiveMeshView] (which uploads in 64 KB chunks and keeps
 * the user's orbit camera locked when `reframe = false`).
 */
object PlyMeshLoader {

    /**
     * Right-handed Z-up orbit reference pose for [LiveMeshView]:
     * screen right = +X, screen up = +Z, camera looking from -Y toward +Y (`det(R) = +1`).
     */
    val Z_UP_REF_POSE: RigidPose = RigidPose(
        r = doubleArrayOf(
            1.0, 0.0, 0.0,
            0.0, 0.0, -1.0,
            0.0, 1.0, 0.0,
        ),
        t = doubleArrayOf(0.0, 0.0, 0.0),
    )

    private data class PropSpec(val name: String, val type: String, val offset: Int, val size: Int)

    data class PointCloudData(
        val positions: FloatArray,
        val colors: ByteArray,
        val pointCount: Int,
        val boundsMin: FloatArray,
        val boundsMax: FloatArray,
    )

    /**
     * Parses a binary little-endian point-cloud `.ply` (`x, y, z[, red, green, blue]`) into
     * world-metres [PointCloudData] for [LiveMeshView.updatePointCloud].
     */
    fun parseBinaryPlyToPointCloud(bytes: ByteArray): PointCloudData? {
        if (bytes.size < 48) return null
        var pos = 0
        var isBinaryLe = false
        var nVerts = 0
        var curElem = ""
        val vProps = ArrayList<PropSpec>(12)
        var vStride = 0
        var hasMmHint = false
        var headerEnded = false

        val headerLimit = min(bytes.size, 64 * 1024)
        while (pos < headerLimit) {
            var nl = pos
            while (nl < headerLimit && bytes[nl] != '\n'.code.toByte()) nl++
            val lineEnd = if (nl > pos && bytes[nl - 1] == '\r'.code.toByte()) nl - 1 else nl
            val line = String(bytes, pos, lineEnd - pos, Charsets.US_ASCII).trim()
            pos = nl + 1
            if (line == "end_header") {
                headerEnded = true
                break
            }
            when {
                line.startsWith("format ") -> isBinaryLe = line.contains("binary_little_endian")
                line.startsWith("comment ") -> {
                    val low = line.lowercase()
                    if (low.contains("millimet") || low.contains("(mm)") || low.contains(" mm")) {
                        hasMmHint = true
                    }
                }
                line.startsWith("element ") -> {
                    val parts = line.split(' ').filter { it.isNotEmpty() }
                    curElem = parts.getOrNull(1).orEmpty()
                    if (curElem == "vertex") nVerts = parts.getOrNull(2)?.toIntOrNull() ?: 0
                }
                line.startsWith("property ") -> {
                    val parts = line.split(' ').filter { it.isNotEmpty() }
                    if (curElem == "vertex" && parts.size >= 3 && parts[1] != "list") {
                        val sz = typeSize(parts[1])
                        if (sz > 0) {
                            vProps.add(PropSpec(parts[2], parts[1], vStride, sz))
                            vStride += sz
                        }
                    }
                }
            }
        }
        if (!headerEnded || !isBinaryLe || nVerts < 1 || vStride < 12) return null

        val pX = vProps.firstOrNull { it.name == "x" } ?: return null
        val pY = vProps.firstOrNull { it.name == "y" } ?: return null
        val pZ = vProps.firstOrNull { it.name == "z" } ?: return null
        val pR = vProps.firstOrNull { it.name == "red" }
        val pG = vProps.firstOrNull { it.name == "green" }
        val pB = vProps.firstOrNull { it.name == "blue" }

        val vertsBytes = nVerts.toLong() * vStride.toLong()
        if (pos.toLong() + vertsBytes > bytes.size.toLong()) return null

        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        fun readCoord(base: Int, spec: PropSpec): Float = when (spec.type) {
            "float", "float32" -> bb.getFloat(base + spec.offset)
            "double", "float64" -> bb.getDouble(base + spec.offset).toFloat()
            else -> 0f
        }

        val positions = FloatArray(nVerts * 3)
        val colors = ByteArray(nVerts * 3)
        val hasRgb = pR != null && pG != null && pB != null

        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY

        var vOff = pos
        for (i in 0 until nVerts) {
            val x = readCoord(vOff, pX)
            val y = readCoord(vOff, pY)
            val z = readCoord(vOff, pZ)
            val o = i * 3
            positions[o] = x; positions[o + 1] = y; positions[o + 2] = z
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
            }
            if (hasRgb) {
                colors[o] = bytes[vOff + pR!!.offset]
                colors[o + 1] = bytes[vOff + pG!!.offset]
                colors[o + 2] = bytes[vOff + pB!!.offset]
            }
            vOff += vStride
        }

        if (!minX.isFinite() || !maxX.isFinite()) return null
        val span = max(maxX - minX, max(maxY - minY, maxZ - minZ))
        if (hasMmHint || span > 5.0f) {
            for (k in positions.indices) positions[k] *= 0.001f
            minX *= 0.001f; maxX *= 0.001f
            minY *= 0.001f; maxY *= 0.001f
            minZ *= 0.001f; maxZ *= 0.001f
        }
        if (!hasRgb) {
            val dz = (maxZ - minZ).coerceAtLeast(1e-5f)
            for (i in 0 until nVerts) {
                val o = i * 3
                val t = ((positions[o + 2] - minZ) / dz).coerceIn(0f, 1f)
                colors[o] = ((0.15f + 0.85f * t) * 255f).toInt().toByte()
                colors[o + 1] = ((0.55f + 0.35f * (1f - kotlin.math.abs(t - 0.5f) * 2f)) * 255f).toInt().toByte()
                colors[o + 2] = ((0.95f - 0.80f * t) * 255f).toInt().toByte()
            }
        }
        return PointCloudData(
            positions = positions,
            colors = colors,
            pointCount = nVerts,
            boundsMin = floatArrayOf(minX, minY, minZ),
            boundsMax = floatArrayOf(maxX, maxY, maxZ),
        )
    }

    private fun typeSize(t: String): Int = when (t) {
        "float", "float32", "int", "int32", "uint", "uint32" -> 4
        "double", "float64" -> 8
        "short", "int16", "ushort", "uint16" -> 2
        "uchar", "uint8", "char", "int8" -> 1
        else -> 0
    }

    /**
     * Fast header-only check (~4 KB read): returns `true` iff [file] is a binary little-endian
     * `.ply` containing a non-empty triangle/polygon face list (`element face N` with `N > 0`).
     */
    fun isTriangleMeshPly(file: File): Boolean {
        if (!file.isFile || file.length() < 64L || !file.name.endsWith(".ply", ignoreCase = true)) {
            return false
        }
        return runCatching {
            val buf = ByteArray(4096)
            val n = FileInputStream(file).use { it.read(buf) }
            if (n < 32) return@runCatching false
            var pos = 0
            var isBinaryLe = false
            var nVerts = 0
            var nFaces = 0
            var headerEnded = false
            while (pos < n) {
                var nl = pos
                while (nl < n && buf[nl] != '\n'.code.toByte()) nl++
                val lineEnd = if (nl > pos && buf[nl - 1] == '\r'.code.toByte()) nl - 1 else nl
                val line = String(buf, pos, lineEnd - pos, Charsets.US_ASCII).trim()
                pos = nl + 1
                if (line == "end_header") {
                    headerEnded = true
                    break
                }
                when {
                    line.startsWith("format ") -> isBinaryLe = line.contains("binary_little_endian")
                    line.startsWith("element vertex ") -> nVerts = line.split(' ').filter { it.isNotEmpty() }.getOrNull(2)?.toIntOrNull() ?: 0
                    line.startsWith("element face ") -> nFaces = line.split(' ').filter { it.isNotEmpty() }.getOrNull(2)?.toIntOrNull() ?: 0
                }
            }
            headerEnded && isBinaryLe && nVerts >= 3 && nFaces > 0
        }.getOrDefault(false)
    }

    /**
     * Parses a binary little-endian mesh PLY (`x, y, z, [nx, ny, nz], [red, green, blue]` + faces)
     * into [AdaptiveDepthMesh.MeshData] scaled to world metres for [LiveMeshView].
     */
    fun parseBinaryPlyToMeshData(bytes: ByteArray): AdaptiveDepthMesh.MeshData? {
        if (bytes.size < 64) return null

        // Parse ASCII header without allocating full-buffer strings.
        var pos = 0
        var isBinaryLe = false
        var nVerts = 0
        var nFaces = 0
        var curElem = ""
        val vProps = ArrayList<PropSpec>(12)
        var vStride = 0
        var faceCountType = "uchar"
        var faceIdxType = "int"
        var hasMmHint = false
        var headerEnded = false

        val headerLimit = min(bytes.size, 64 * 1024)
        while (pos < headerLimit) {
            var nl = pos
            while (nl < headerLimit && bytes[nl] != '\n'.code.toByte()) nl++
            val lineEnd = if (nl > pos && bytes[nl - 1] == '\r'.code.toByte()) nl - 1 else nl
            val line = String(bytes, pos, lineEnd - pos, Charsets.US_ASCII).trim()
            pos = nl + 1
            if (line == "end_header") {
                headerEnded = true
                break
            }
            when {
                line.startsWith("format ") -> isBinaryLe = line.contains("binary_little_endian")
                line.startsWith("comment ") -> {
                    val low = line.lowercase()
                    if (low.contains("millimet") || low.contains("(mm)") || low.contains(" mm")) {
                        hasMmHint = true
                    }
                }
                line.startsWith("element ") -> {
                    val parts = line.split(' ').filter { it.isNotEmpty() }
                    curElem = parts.getOrNull(1).orEmpty()
                    if (curElem == "vertex") nVerts = parts.getOrNull(2)?.toIntOrNull() ?: 0
                    else if (curElem == "face") nFaces = parts.getOrNull(2)?.toIntOrNull() ?: 0
                }
                line.startsWith("property ") -> {
                    val parts = line.split(' ').filter { it.isNotEmpty() }
                    if (curElem == "vertex" && parts.size >= 3 && parts[1] != "list") {
                        val sz = typeSize(parts[1])
                        if (sz > 0) {
                            vProps.add(PropSpec(parts[2], parts[1], vStride, sz))
                            vStride += sz
                        }
                    } else if (curElem == "face" && parts.size >= 5 && parts[1] == "list") {
                        faceCountType = parts[2]
                        faceIdxType = parts[3]
                    }
                }
            }
        }
        if (!headerEnded || !isBinaryLe || nVerts < 3 || nFaces < 1 || vStride < 12) return null

        val pX = vProps.firstOrNull { it.name == "x" } ?: return null
        val pY = vProps.firstOrNull { it.name == "y" } ?: return null
        val pZ = vProps.firstOrNull { it.name == "z" } ?: return null
        val pNx = vProps.firstOrNull { it.name == "nx" }
        val pNy = vProps.firstOrNull { it.name == "ny" }
        val pNz = vProps.firstOrNull { it.name == "nz" }
        val pR = vProps.firstOrNull { it.name == "red" }
        val pG = vProps.firstOrNull { it.name == "green" }
        val pB = vProps.firstOrNull { it.name == "blue" }

        val vertsBytes = nVerts.toLong() * vStride.toLong()
        if (pos.toLong() + vertsBytes > bytes.size.toLong()) return null

        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        fun readCoord(base: Int, spec: PropSpec): Float = when (spec.type) {
            "float", "float32" -> bb.getFloat(base + spec.offset)
            "double", "float64" -> bb.getDouble(base + spec.offset).toFloat()
            else -> 0f
        }

        val positions = FloatArray(nVerts * 3)
        val normals = FloatArray(nVerts * 3)
        val colors = ByteArray(nVerts * 3)
        val hasNormals = pNx != null && pNy != null && pNz != null
        val hasRgb = pR != null && pG != null && pB != null

        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY

        var vOff = pos
        for (i in 0 until nVerts) {
            val x = readCoord(vOff, pX)
            val y = readCoord(vOff, pY)
            val z = readCoord(vOff, pZ)
            val o = i * 3
            positions[o] = x; positions[o + 1] = y; positions[o + 2] = z
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
            }
            if (hasNormals) {
                normals[o] = readCoord(vOff, pNx!!)
                normals[o + 1] = readCoord(vOff, pNy!!)
                normals[o + 2] = readCoord(vOff, pNz!!)
            }
            if (hasRgb) {
                colors[o] = bytes[vOff + pR!!.offset]
                colors[o + 1] = bytes[vOff + pG!!.offset]
                colors[o + 2] = bytes[vOff + pB!!.offset]
            } else {
                colors[o] = 204.toByte()
                colors[o + 1] = 213.toByte()
                colors[o + 2] = 225.toByte()
            }
            vOff += vStride
        }

        // Convert millimetre PLYs to world metres so LiveMeshView orbit/near-far planes match.
        val span = max(maxX - minX, max(maxY - minY, maxZ - minZ))
        if (hasMmHint || span > 5.0f) {
            for (k in positions.indices) positions[k] *= 0.001f
            minX *= 0.001f; maxX *= 0.001f
            minY *= 0.001f; maxY *= 0.001f
            minZ *= 0.001f; maxZ *= 0.001f
        }

        val cntSz = typeSize(faceCountType).coerceAtLeast(1)
        val idxSz = typeSize(faceIdxType).coerceAtLeast(4)
        var fOff = pos + vertsBytes.toInt()
        var idxBuf = IntArray(nFaces * 3)
        var idxOut = 0

        fun readUint(off: Int, sz: Int): Int = when (sz) {
            1 -> bytes[off].toInt() and 0xFF
            2 -> bb.getShort(off).toInt() and 0xFFFF
            else -> bb.getInt(off)
        }

        for (f in 0 until nFaces) {
            if (fOff + cntSz > bytes.size) break
            val k = readUint(fOff, cntSz)
            fOff += cntSz
            if (k < 3 || fOff + k * idxSz > bytes.size) {
                fOff += max(0, k) * idxSz
                continue
            }
            val i0 = readUint(fOff, idxSz)
            var prev = readUint(fOff + idxSz, idxSz)
            for (t in 2 until k) {
                val curr = readUint(fOff + t * idxSz, idxSz)
                if (i0 in 0 until nVerts && prev in 0 until nVerts && curr in 0 until nVerts) {
                    if (idxOut + 3 > idxBuf.size) idxBuf = idxBuf.copyOf(idxBuf.size * 2)
                    idxBuf[idxOut++] = i0
                    idxBuf[idxOut++] = prev
                    idxBuf[idxOut++] = curr
                }
                prev = curr
            }
            fOff += k * idxSz
        }
        if (idxOut < 3) return null
        val indices = if (idxOut == idxBuf.size) idxBuf else idxBuf.copyOf(idxOut)

        // Compute smooth area-weighted normals if header didn't include nx/ny/nz.
        if (!hasNormals) {
            var i = 0
            while (i + 2 < indices.size) {
                val a = indices[i] * 3
                val b = indices[i + 1] * 3
                val c = indices[i + 2] * 3
                val abx = positions[b] - positions[a]
                val aby = positions[b + 1] - positions[a + 1]
                val abz = positions[b + 2] - positions[a + 2]
                val acx = positions[c] - positions[a]
                val acy = positions[c + 1] - positions[a + 1]
                val acz = positions[c + 2] - positions[a + 2]
                val nx = aby * acz - abz * acy
                val ny = abz * acx - abx * acz
                val nz = abx * acy - aby * acx
                normals[a] += nx; normals[a + 1] += ny; normals[a + 2] += nz
                normals[b] += nx; normals[b + 1] += ny; normals[b + 2] += nz
                normals[c] += nx; normals[c + 1] += ny; normals[c + 2] += nz
                i += 3
            }
            for (v in 0 until nVerts) {
                val o = v * 3
                val len = sqrt(normals[o] * normals[o] + normals[o + 1] * normals[o + 1] + normals[o + 2] * normals[o + 2])
                if (len > 1e-9f) {
                    normals[o] /= len; normals[o + 1] /= len; normals[o + 2] /= len
                } else {
                    normals[o] = 0f; normals[o + 1] = 0f; normals[o + 2] = 1f
                }
            }
        }

        val refinedWeight = FloatArray(nVerts) { 1.0f }
        return AdaptiveDepthMesh.MeshData(
            positions = positions,
            normals = normals,
            colors = colors,
            refinedWeight = refinedWeight,
            vertexCount = nVerts,
            indices = indices,
            refinedBlocks = 1,
            totalBlocks = 1,
            laserCells = nVerts,
            totalLaserHits = nVerts,
            boundsMin = floatArrayOf(minX, minY, minZ),
            boundsMax = floatArrayOf(maxX, maxY, maxZ),
        )
    }
}
