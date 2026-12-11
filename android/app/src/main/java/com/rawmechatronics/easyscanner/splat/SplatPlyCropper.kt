package com.rawmechatronics.easyscanner.splat

import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.BitSet
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

/**
 * Lossless 3D oriented bounding-box cropper for both `.splat` (32-byte Gaussian splat)
 * and `.ply` (3DGS Gaussian PLY, binary little-endian or ASCII point clouds, and triangle
 * mesh PLYs with `element face` remapping).
 *
 * Every kept record's raw vertex bytes (SH coefficients, opacities, scales, rotations,
 * normals, colours) are copied byte-for-byte without re-quantization.
 */
object SplatPlyCropper {

    /**
     * Oriented 3D box in viewer coordinates:
     * a viewer-space point `p` is inside when `|R^T * (p - center)| <= (hx, hy, hz)`,
     * where `R = Rz(rzDeg) * Ry(ryDeg) * Rx(rxDeg)`.
     */
    data class CropBox(
        val cx: Double,
        val cy: Double,
        val cz: Double,
        val hx: Double,
        val hy: Double,
        val hz: Double,
        val rxDeg: Double = 0.0,
        val ryDeg: Double = 0.0,
        val rzDeg: Double = 0.0,
        val invert: Boolean = false,
    ) {
        // Precomputed R^T rows so per-point containment is 9 multiplies + 3 abs checks.
        private val r00: Double; private val r01: Double; private val r02: Double
        private val r10: Double; private val r11: Double; private val r12: Double
        private val r20: Double; private val r21: Double; private val r22: Double

        init {
            val rx = Math.toRadians(rxDeg)
            val ry = Math.toRadians(ryDeg)
            val rz = Math.toRadians(rzDeg)
            val cxr = cos(rx); val sxr = sin(rx)
            val cyr = cos(ry); val syr = sin(ry)
            val czr = cos(rz); val szr = sin(rz)
            // R = Rz * Ry * Rx
            val m00 = czr * cyr
            val m01 = czr * syr * sxr - szr * cxr
            val m02 = czr * syr * cxr + szr * sxr
            val m10 = szr * cyr
            val m11 = szr * syr * sxr + czr * cxr
            val m12 = szr * syr * cxr - czr * sxr
            val m20 = -syr
            val m21 = cyr * sxr
            val m22 = cyr * cxr
            // Store R^T rows
            r00 = m00; r01 = m10; r02 = m20
            r10 = m01; r11 = m11; r12 = m21
            r20 = m02; r21 = m12; r22 = m22
        }

        fun keepViewerPoint(vx: Double, vy: Double, vz: Double): Boolean {
            if (!vx.isFinite() || !vy.isFinite() || !vz.isFinite()) return false
            val dx = vx - cx
            val dy = vy - cy
            val dz = vz - cz
            val lx = r00 * dx + r01 * dy + r02 * dz
            val ly = r10 * dx + r11 * dy + r12 * dz
            val lz = r20 * dx + r21 * dy + r22 * dz
            val inside = abs(lx) <= hx && abs(ly) <= hy && abs(lz) <= hz
            return if (invert) !inside else inside
        }
    }

    /**
     * Maps raw file `(x, y, z)` coordinates into viewer coordinates:
     * - When `swapFlipYz = true`, applies the Z-up -> COLMAP RDF preview conversion:
     *   `px = x - offX`, `py = -(z - offZ)`, `pz = +(y - offY)`.
     * - When `flipRub = true`, applies PocketSplat's RDF -> RUB convention (`(px, -py, -pz)`),
     *   turning a plain Z-up point cloud into upright Y-up RUB `(x - offX, +(z - offZ), -(y - offY))`
     *   and a raw RDF `.ply`/`.splat` into `(x - offX, -(y - offY), -(z - offZ))`.
     */
    data class PreviewTransform(
        val offX: Double = 0.0,
        val offY: Double = 0.0,
        val offZ: Double = 0.0,
        val swapFlipYz: Boolean = false,
        val flipRub: Boolean = false,
    ) {
        fun keepRawPoint(box: CropBox, x: Double, y: Double, z: Double): Boolean {
            val px = x - offX
            val py = if (swapFlipYz) -(z - offZ) else (y - offY)
            val pz = if (swapFlipYz) (y - offY) else (z - offZ)
            return if (flipRub) {
                box.keepViewerPoint(px, -py, -pz)
            } else {
                box.keepViewerPoint(px, py, pz)
            }
        }

        companion object {
            val IDENTITY = PreviewTransform()
            val POCKET_SPLAT_RUB = PreviewTransform(flipRub = true)
        }
    }

    data class CropResult(
        val outFile: File,
        val originalCount: Int,
        val keptCount: Int,
        val originalFaces: Int = 0,
        val keptFaces: Int = 0,
    )

    /**
     * Crops [input] into [output] atomically (via a `.tmp` sibling + POSIX atomic rename).
     * [output] may equal [input] for safe in-place overwrite.
     */
    fun crop(
        input: File,
        output: File,
        box: CropBox,
        transform: PreviewTransform = PreviewTransform.IDENTITY,
    ): CropResult {
        require(input.isFile) { "Input file does not exist: ${input.absolutePath}" }
        val ext = input.extension.lowercase()
        val tmp = File(output.parentFile ?: input.parentFile, output.name + ".crop.tmp")
        try {
            val res = when (ext) {
                "splat" -> cropSplat(input, tmp, output, box, transform)
                "ply" -> cropPly(input, tmp, output, box, transform)
                else -> throw IllegalArgumentException("Unsupported format for box crop: .$ext (supports .splat and .ply)")
            }
            if (res.keptCount <= 0) {
                tmp.delete()
                throw IllegalStateException("Nothing inside the crop box (0 of ${res.originalCount} points kept).")
            }
            check(tmp.renameTo(output)) { "Could not save cropped file to ${output.name}" }
            return res
        } catch (t: Throwable) {
            tmp.delete()
            throw t
        }
    }

    /** Generates a unique non-overwriting file inside [outDir] like `scan-cropped.splat`. */
    fun nextCroppedFile(source: File, outDir: File = source.parentFile ?: File("."), stemHint: String? = null): File {
        outDir.mkdirs()
        val ext = source.extension
        val rawStem = (stemHint?.takeIf { it.isNotBlank() } ?: source.nameWithoutExtension)
            .replace(Regex("[^A-Za-z0-9._-]+"), "-")
            .trim('-', '.')
            .ifEmpty { "cropped" }
        val baseStem = if (rawStem.endsWith("-cropped")) rawStem else "$rawStem-cropped"
        var n = 0
        while (true) {
            val suffix = if (n == 0) "" else "-${n + 1}"
            val name = if (ext.isEmpty()) "$baseStem$suffix" else "$baseStem$suffix.$ext"
            val cand = File(outDir, name)
            if (!cand.exists()) return cand
            n++
        }
    }

    private fun cropSplat(
        input: File,
        tmp: File,
        finalOut: File,
        box: CropBox,
        transform: PreviewTransform,
    ): CropResult {
        val stride = 32
        val countLong = input.length() / stride.toLong()
        require(countLong > 0L && countLong <= Int.MAX_VALUE.toLong()) { "Empty .splat file" }
        val count = countLong.toInt()
        val chunkRecs = 2048 // 64 KB
        val buf = ByteArray(chunkRecs * stride)
        val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)
        var kept = 0
        var processed = 0
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            BufferedOutputStream(FileOutputStream(tmp), IO_BUF_BYTES).use { out ->
                while (processed < count) {
                    val wantRecs = minOf(chunkRecs, count - processed)
                    val gotBytes = readAtMost(bis, buf, wantRecs * stride)
                    val gotRecs = gotBytes / stride
                    if (gotRecs <= 0) break
                    for (r in 0 until gotRecs) {
                        val base = r * stride
                        val x = bb.getFloat(base).toDouble()
                        val y = bb.getFloat(base + 4).toDouble()
                        val z = bb.getFloat(base + 8).toDouble()
                        if (transform.keepRawPoint(box, x, y, z)) {
                            out.write(buf, base, stride)
                            kept++
                        }
                    }
                    processed += gotRecs
                }
            }
        }
        return CropResult(finalOut, count, kept)
    }

    private data class PlyProp(
        val name: String,
        val type: String,
        val offset: Int,
        val size: Int,
        val isList: Boolean = false,
        val listCountType: String = "",
        val listItemType: String = "",
    )

    private fun plyTypeSize(t: String): Int = when (t) {
        "char", "uchar", "int8", "uint8" -> 1
        "short", "ushort", "int16", "uint16" -> 2
        "int", "uint", "int32", "uint32", "float", "float32" -> 4
        "double", "float64" -> 8
        else -> 0
    }

    private fun readPlyHeader(input: File): Pair<List<String>, Long> {
        val rawLines = ArrayList<String>(32)
        val lineBuf = StringBuilder(128)
        var offset = 0L
        var foundEnd = false
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            while (offset < MAX_HEADER_BYTES) {
                val b = bis.read()
                if (b < 0) break
                offset++
                if (b == '\n'.code) {
                    val line = lineBuf.toString()
                    lineBuf.setLength(0)
                    if (line.trim() == "end_header") {
                        foundEnd = true
                        break
                    }
                    if (line.isNotEmpty()) rawLines.add(line)
                } else if (b != '\r'.code) {
                    lineBuf.append(b.toChar())
                }
            }
            if (!foundEnd && lineBuf.toString().trim() == "end_header") {
                foundEnd = true
            }
        }
        require(foundEnd) { "Invalid PLY: missing end_header" }
        return rawLines to offset
    }

    private fun cropPly(
        input: File,
        tmp: File,
        finalOut: File,
        box: CropBox,
        transform: PreviewTransform,
    ): CropResult {
        val (rawLines, payloadStart) = readPlyHeader(input)
        val isBinaryLe = rawLines.any { it.trim().startsWith("format binary_little_endian") }
        val isAscii = rawLines.any { it.trim().startsWith("format ascii") }
        require(isBinaryLe || isAscii) { "Unsupported PLY format (only binary_little_endian and ascii are supported)" }

        var vertexCount = 0
        var faceCount = 0
        var section = ""
        val vProps = ArrayList<PlyProp>()
        val fProps = ArrayList<PlyProp>()
        var vStride = 0
        var otherElements = false
        var seenVertex = false
        var faceBeforeVertex = false

        for (line in rawLines) {
            val t = line.trim()
            if (t.startsWith("comment ")) continue
            if (t.startsWith("element ")) {
                val p = t.split(Regex("\\s+"))
                section = p.getOrNull(1) ?: ""
                when (section) {
                    "vertex" -> {
                        vertexCount = p.getOrNull(2)?.toIntOrNull() ?: 0
                        seenVertex = true
                    }
                    "face" -> {
                        faceCount = p.getOrNull(2)?.toIntOrNull() ?: 0
                        if (!seenVertex) faceBeforeVertex = true
                    }
                    else -> otherElements = true
                }
            } else if (t.startsWith("property ")) {
                val p = t.split(Regex("\\s+"))
                if (section == "vertex") {
                    require(p.size >= 3 && p[1] != "list") { "Unsupported vertex property declaration: $t" }
                    val sz = plyTypeSize(p[1])
                    require(sz > 0) { "Unsupported vertex property type: ${p[1]}" }
                    vProps += PlyProp(p[2], p[1], vStride, sz)
                    vStride += sz
                } else if (section == "face") {
                    if (p.size >= 5 && p[1] == "list") {
                        fProps += PlyProp(p[4], "list", 0, 0, isList = true, listCountType = p[2], listItemType = p[3])
                    } else if (p.size >= 3) {
                        fProps += PlyProp(p[2], p[1], 0, plyTypeSize(p[1]))
                    }
                }
            }
        }
        require(vertexCount > 0 && vProps.isNotEmpty() && vStride > 0) { "PLY has no vertices" }
        val px = vProps.firstOrNull { it.name == "x" } ?: error("PLY missing x property")
        val py = vProps.firstOrNull { it.name == "y" } ?: error("PLY missing y property")
        val pz = vProps.firstOrNull { it.name == "z" } ?: error("PLY missing z property")

        if (isBinaryLe) {
            return cropBinaryPly(
                input, payloadStart, rawLines, vertexCount, faceCount, otherElements || faceBeforeVertex,
                vStride, px, py, pz, fProps, tmp, finalOut, box, transform,
            )
        }
        return cropAsciiPly(
            input, payloadStart, rawLines, vertexCount, faceCount,
            vProps.indexOf(px), vProps.indexOf(py), vProps.indexOf(pz),
            tmp, finalOut, box, transform,
        )
    }

    private fun readCoord(data: ByteArray, bb: ByteBuffer, base: Int, p: PlyProp): Double = when (p.type) {
        "float", "float32" -> bb.getFloat(base + p.offset).toDouble()
        "double", "float64" -> bb.getDouble(base + p.offset)
        "char", "int8" -> data[base + p.offset].toDouble()
        "uchar", "uint8" -> (data[base + p.offset].toInt() and 0xFF).toDouble()
        "short", "int16" -> bb.getShort(base + p.offset).toDouble()
        "ushort", "uint16" -> (bb.getShort(base + p.offset).toInt() and 0xFFFF).toDouble()
        "int", "int32" -> bb.getInt(base + p.offset).toDouble()
        "uint", "uint32" -> (bb.getInt(base + p.offset).toLong() and 0xFFFFFFFFL).toDouble()
        else -> 0.0
    }

    private fun cropBinaryPly(
        input: File,
        payloadStart: Long,
        rawLines: List<String>,
        vertexCount: Int,
        faceCount: Int,
        otherElements: Boolean,
        vStride: Int,
        px: PlyProp,
        py: PlyProp,
        pz: PlyProp,
        fProps: List<PlyProp>,
        tmp: File,
        finalOut: File,
        box: CropBox,
        transform: PreviewTransform,
    ): CropResult {
        val fp = fProps.firstOrNull()
        val cntSz = fp?.let { plyTypeSize(it.listCountType) } ?: 0
        val itemSz = fp?.let { plyTypeSize(it.listItemType) } ?: 0
        val canRemapFaces = faceCount > 0 && !otherElements && fProps.size == 1 &&
            fp != null && fp.isList && cntSz > 0 && itemSz > 0

        val chunkRecs = (IO_BUF_BYTES / vStride).coerceAtLeast(1)
        val buf = ByteArray(chunkRecs * vStride)
        val bb = ByteBuffer.wrap(buf).order(ByteOrder.LITTLE_ENDIAN)

        val remap: IntArray? = if (canRemapFaces) IntArray(vertexCount) { -1 } else null
        val keptBits: BitSet? = if (!canRemapFaces) BitSet(vertexCount) else null

        var kept = 0
        var keptFaces = 0
        var actualVerts = 0

        // Pass 1: stream vertices (and optionally count kept faces) with ~64 KB working buffer.
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            require(skipExact(bis, payloadStart)) { "Unexpected EOF before PLY payload" }
            while (actualVerts < vertexCount) {
                val wantRecs = minOf(chunkRecs, vertexCount - actualVerts)
                val gotBytes = readAtMost(bis, buf, wantRecs * vStride)
                val gotRecs = gotBytes / vStride
                if (gotRecs <= 0) break
                for (r in 0 until gotRecs) {
                    val base = r * vStride
                    val x = readCoord(buf, bb, base, px)
                    val y = readCoord(buf, bb, base, py)
                    val z = readCoord(buf, bb, base, pz)
                    if (transform.keepRawPoint(box, x, y, z)) {
                        if (remap != null) {
                            remap[actualVerts + r] = kept
                        } else {
                            keptBits!!.set(actualVerts + r)
                        }
                        kept++
                    }
                }
                actualVerts += gotRecs
            }
            if (kept == 0) {
                return CropResult(finalOut, vertexCount, 0, faceCount, 0)
            }
            if (canRemapFaces && actualVerts == vertexCount && fp != null && remap != null) {
                val cntBuf = ByteArray(cntSz)
                val cntBb = ByteBuffer.wrap(cntBuf).order(ByteOrder.LITTLE_ENDIAN)
                var itemBuf = ByteArray(16 * itemSz)
                var itemBb = ByteBuffer.wrap(itemBuf).order(ByteOrder.LITTLE_ENDIAN)
                for (f in 0 until faceCount) {
                    if (!readExact(bis, cntBuf, cntSz)) break
                    val nIdx = readUnsignedInt(cntBuf, cntBb, 0, fp.listCountType)
                    if (nIdx <= 0 || nIdx > MAX_FACE_VERTS) break
                    val needBytes = nIdx * itemSz
                    if (needBytes > itemBuf.size) {
                        itemBuf = ByteArray(needBytes)
                        itemBb = ByteBuffer.wrap(itemBuf).order(ByteOrder.LITTLE_ENDIAN)
                    }
                    if (!readExact(bis, itemBuf, needBytes)) break
                    var allKept = true
                    for (k in 0 until nIdx) {
                        val oldId = readSignedInt(itemBuf, itemBb, k * itemSz, fp.listItemType)
                        if (oldId !in 0 until vertexCount || remap[oldId] < 0) {
                            allKept = false
                            break
                        }
                    }
                    if (allKept) keptFaces++
                }
            }
        }

        val emitFaces = canRemapFaces && actualVerts == vertexCount && keptFaces > 0 && fp != null && remap != null
        val headerOut = buildUpdatedPlyHeader(
            rawLines,
            keptVertices = kept,
            dropFaces = faceCount > 0 && !canRemapFaces,
            keptFaces = if (emitFaces) keptFaces else 0,
        )

        // Pass 2: stream kept vertices and remapped faces directly to output file.
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            require(skipExact(bis, payloadStart)) { "Unexpected EOF before PLY payload" }
            BufferedOutputStream(FileOutputStream(tmp), IO_BUF_BYTES).use { out ->
                out.write(headerOut.toByteArray(Charsets.US_ASCII))
                var vIdx = 0
                while (vIdx < actualVerts) {
                    val wantRecs = minOf(chunkRecs, actualVerts - vIdx)
                    val gotBytes = readAtMost(bis, buf, wantRecs * vStride)
                    val gotRecs = gotBytes / vStride
                    if (gotRecs <= 0) break
                    for (r in 0 until gotRecs) {
                        val isKept = if (remap != null) remap[vIdx + r] >= 0 else keptBits!!.get(vIdx + r)
                        if (isKept) {
                            out.write(buf, r * vStride, vStride)
                        }
                    }
                    vIdx += gotRecs
                }
                if (emitFaces && fp != null && remap != null) {
                    val cntBuf = ByteArray(cntSz)
                    val cntBb = ByteBuffer.wrap(cntBuf).order(ByteOrder.LITTLE_ENDIAN)
                    var itemBuf = ByteArray(16 * itemSz)
                    var itemBb = ByteBuffer.wrap(itemBuf).order(ByteOrder.LITTLE_ENDIAN)
                    var newIds = IntArray(16)
                    val itemOut = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                    for (f in 0 until faceCount) {
                        if (!readExact(bis, cntBuf, cntSz)) break
                        val nIdx = readUnsignedInt(cntBuf, cntBb, 0, fp.listCountType)
                        if (nIdx <= 0 || nIdx > MAX_FACE_VERTS) break
                        val needBytes = nIdx * itemSz
                        if (needBytes > itemBuf.size) {
                            itemBuf = ByteArray(needBytes)
                            itemBb = ByteBuffer.wrap(itemBuf).order(ByteOrder.LITTLE_ENDIAN)
                        }
                        if (!readExact(bis, itemBuf, needBytes)) break
                        if (nIdx > newIds.size) newIds = IntArray(nIdx)
                        var allKept = true
                        for (k in 0 until nIdx) {
                            val oldId = readSignedInt(itemBuf, itemBb, k * itemSz, fp.listItemType)
                            val mapped = if (oldId in 0 until vertexCount) remap[oldId] else -1
                            if (mapped < 0) {
                                allKept = false
                                break
                            }
                            newIds[k] = mapped
                        }
                        if (allKept) {
                            writeInt(out, itemOut, nIdx, fp.listCountType)
                            for (k in 0 until nIdx) writeInt(out, itemOut, newIds[k], fp.listItemType)
                        }
                    }
                }
            }
        }
        return CropResult(finalOut, vertexCount, kept, faceCount, if (emitFaces) keptFaces else 0)
    }

    private fun cropAsciiPly(
        input: File,
        payloadStart: Long,
        rawLines: List<String>,
        vertexCount: Int,
        faceCount: Int,
        ix: Int,
        iy: Int,
        iz: Int,
        tmp: File,
        finalOut: File,
        box: CropBox,
        transform: PreviewTransform,
    ): CropResult {
        val remap: IntArray? = if (faceCount > 0) IntArray(vertexCount) { -1 } else null
        val keptBits: BitSet? = if (faceCount == 0) BitSet(vertexCount) else null
        var kept = 0
        var keptFaces = 0

        // Pass 1: stream ASCII lines to determine kept vertices and count remappable faces.
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            require(skipExact(bis, payloadStart)) { "Unexpected EOF before PLY payload" }
            val reader = BufferedReader(InputStreamReader(bis, Charsets.US_ASCII), IO_BUF_BYTES)
            var vRead = 0
            while (vRead < vertexCount) {
                val rawLine = reader.readLine() ?: break
                val l = rawLine.trim()
                if (l.isEmpty()) continue
                val cols = l.split(WHITESPACE_REGEX)
                val x = cols.getOrNull(ix)?.toDoubleOrNull()
                val y = cols.getOrNull(iy)?.toDoubleOrNull()
                val z = cols.getOrNull(iz)?.toDoubleOrNull()
                if (x != null && y != null && z != null && transform.keepRawPoint(box, x, y, z)) {
                    if (remap != null) remap[vRead] = kept else keptBits!!.set(vRead)
                    kept++
                }
                vRead++
            }
            if (kept == 0) return CropResult(finalOut, vertexCount, 0, faceCount, 0)

            if (faceCount > 0 && remap != null) {
                var fRead = 0
                while (fRead < faceCount) {
                    val rawLine = reader.readLine() ?: break
                    val l = rawLine.trim()
                    if (l.isEmpty()) continue
                    val cols = l.split(WHITESPACE_REGEX)
                    val nIdx = cols.firstOrNull()?.toIntOrNull() ?: 0
                    if (nIdx > 0 && cols.size >= 1 + nIdx) {
                        var ok = true
                        for (k in 0 until nIdx) {
                            val oldId = cols[1 + k].toIntOrNull() ?: -1
                            if (oldId !in 0 until vertexCount || remap[oldId] < 0) {
                                ok = false
                                break
                            }
                        }
                        if (ok) keptFaces++
                    }
                    fRead++
                }
            }
        }

        val headerOut = buildUpdatedPlyHeader(
            rawLines,
            keptVertices = kept,
            dropFaces = false,
            keptFaces = keptFaces,
        )

        // Pass 2: stream kept vertex and face lines directly to output file.
        BufferedInputStream(FileInputStream(input), IO_BUF_BYTES).use { bis ->
            require(skipExact(bis, payloadStart)) { "Unexpected EOF before PLY payload" }
            val reader = BufferedReader(InputStreamReader(bis, Charsets.US_ASCII), IO_BUF_BYTES)
            BufferedOutputStream(FileOutputStream(tmp), IO_BUF_BYTES).use { out ->
                out.write(headerOut.toByteArray(Charsets.US_ASCII))
                var vRead = 0
                while (vRead < vertexCount) {
                    val rawLine = reader.readLine() ?: break
                    val l = rawLine.trim()
                    if (l.isEmpty()) continue
                    val isKept = if (remap != null) remap[vRead] >= 0 else keptBits!!.get(vRead)
                    if (isKept) {
                        out.write(l.toByteArray(Charsets.US_ASCII))
                        out.write('\n'.code)
                    }
                    vRead++
                }
                if (keptFaces > 0 && remap != null) {
                    val sb = StringBuilder(64)
                    var fRead = 0
                    while (fRead < faceCount) {
                        val rawLine = reader.readLine() ?: break
                        val l = rawLine.trim()
                        if (l.isEmpty()) continue
                        val cols = l.split(WHITESPACE_REGEX)
                        val nIdx = cols.firstOrNull()?.toIntOrNull() ?: 0
                        if (nIdx > 0 && cols.size >= 1 + nIdx) {
                            var ok = true
                            sb.setLength(0)
                            sb.append(nIdx)
                            for (k in 0 until nIdx) {
                                val oldId = cols[1 + k].toIntOrNull() ?: -1
                                val mapped = if (oldId in 0 until vertexCount) remap[oldId] else -1
                                if (mapped < 0) {
                                    ok = false
                                    break
                                }
                                sb.append(' ').append(mapped)
                            }
                            if (ok) {
                                for (k in 1 + nIdx until cols.size) sb.append(' ').append(cols[k])
                                out.write(sb.toString().toByteArray(Charsets.US_ASCII))
                                out.write('\n'.code)
                            }
                        }
                        fRead++
                    }
                }
            }
        }
        return CropResult(finalOut, vertexCount, kept, faceCount, keptFaces)
    }

    private fun readAtMost(input: InputStream, buf: ByteArray, len: Int): Int {
        var total = 0
        while (total < len) {
            val r = input.read(buf, total, len - total)
            if (r < 0) break
            total += r
        }
        return total
    }

    private fun readExact(input: InputStream, buf: ByteArray, len: Int): Boolean =
        readAtMost(input, buf, len) == len

    private fun skipExact(input: InputStream, bytes: Long): Boolean {
        var rem = bytes
        while (rem > 0L) {
            val skipped = input.skip(rem)
            if (skipped > 0L) {
                rem -= skipped
            } else {
                if (input.read() < 0) return false
                rem--
            }
        }
        return true
    }

    private const val IO_BUF_BYTES = 64 * 1024
    private const val MAX_HEADER_BYTES = 256L * 1024L
    private const val MAX_FACE_VERTS = 1_000_000
    private val WHITESPACE_REGEX = Regex("\\s+")

    private fun buildUpdatedPlyHeader(
        rawLines: List<String>,
        keptVertices: Int,
        dropFaces: Boolean,
        keptFaces: Int,
    ): String {
        val sb = StringBuilder()
        var skippingElement = false
        for (line in rawLines) {
            val t = line.trim()
            if (t.startsWith("element ")) {
                val p = t.split(Regex("\\s+"))
                val name = p.getOrNull(1) ?: ""
                when (name) {
                    "vertex" -> {
                        skippingElement = false
                        sb.append("element vertex ").append(keptVertices).append('\n')
                    }
                    "face" -> {
                        if (dropFaces || keptFaces == 0) {
                            skippingElement = true
                        } else {
                            skippingElement = false
                            sb.append("element face ").append(keptFaces).append('\n')
                        }
                    }
                    else -> {
                        skippingElement = true
                    }
                }
            } else if (skippingElement && t.startsWith("property ")) {
                // drop properties of removed element
            } else {
                sb.append(t).append('\n')
            }
        }
        sb.append("end_header\n")
        return sb.toString()
    }

    private fun readUnsignedInt(data: ByteArray, bb: ByteBuffer, pos: Int, type: String): Int = when (type) {
        "uchar", "uint8" -> data[pos].toInt() and 0xFF
        "char", "int8" -> data[pos].toInt()
        "ushort", "uint16" -> bb.getShort(pos).toInt() and 0xFFFF
        "short", "int16" -> bb.getShort(pos).toInt()
        "int", "uint", "int32", "uint32" -> bb.getInt(pos)
        else -> 0
    }

    private fun readSignedInt(data: ByteArray, bb: ByteBuffer, pos: Int, type: String): Int = when (type) {
        "uchar", "uint8" -> data[pos].toInt() and 0xFF
        "char", "int8" -> data[pos].toInt()
        "ushort", "uint16" -> bb.getShort(pos).toInt() and 0xFFFF
        "short", "int16" -> bb.getShort(pos).toInt()
        "int", "uint", "int32", "uint32" -> bb.getInt(pos)
        else -> -1
    }

    private fun writeInt(out: OutputStream, tmp: ByteBuffer, v: Int, type: String) {
        tmp.clear()
        when (type) {
            "uchar", "uint8", "char", "int8" -> out.write(v and 0xFF)
            "ushort", "uint16", "short", "int16" -> {
                tmp.putShort(v.toShort())
                out.write(tmp.array(), 0, 2)
            }
            else -> {
                tmp.putInt(v)
                out.write(tmp.array(), 0, 4)
            }
        }
    }
}
