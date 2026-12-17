package com.rawmechatronics.easyscanner.splat

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.NativePoissonMesher
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.BufferedReader
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.InputStreamReader
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Converts a point cloud (`.ply` or `.splat`), triangle-mesh `.ply`, or 3D Gaussian Splat `.ply`
 * into a printable binary `.stl` mesh on-device using [NativePoissonMesher] (Screened Poisson
 * Surface Reconstruction + Kazhdan SurfaceTrimmer density trimming).
 *
 * Strategy by input kind:
 * - **Triangle-mesh `.ply`** (`element face > 0`): converts faces directly to binary STL.
 * - **Trained 3DGS `.ply` with companion `dense.ply`** (`files/scans/<id>/dense.ply`): uses the
 *   dense, gravity-aligned, view-consistent oriented MVS surface points (typically 500k–1.5M pts)
 *   in Z-up so the resulting STL is solid and sits upright.
 * - **Standalone 3DGS `.ply`** (no companion `dense.ply`): adapts opacity filtering to Cross3DGS /
 *   MCMC opacity distributions, samples a 5-point tangent surfel disk across each flat Gaussian
 *   so surfaces don't have pinholes, and rotates Y-down to Z-up.
 * - **Laser / Fusion `.ply` & `.splat` point clouds**: spatial floater cleanup + adaptive local
 *   3x3 covariance PCA normal estimation + Screened Poisson reconstruction with density trimming.
 */
object PointCloudToMeshConverter {

    private const val TAG = "PointCloudToMesh"
    private const val STREAM_BUF_BYTES = 64 * 1024
    private const val MAX_HEADER_PROBE_BYTES = 256 * 1024 + 16
    internal const val MAX_3DGS_SURFELS = 1_000_000
    internal const val MAX_SPLAT_POINTS = 1_500_000
    internal const val MAX_PLY_POINTS = 3_000_000

    enum class DetailPreset(
        val label: String,
        val targetVoxelsAcross: Int,
        val minVoxelMm: Float,
        val poissonMaxDepth: Int,
    ) {
        DRAFT("Draft", 128, 2.5f, 7),
        COARSE("Coarse", 256, 1.5f, 8),
        MEDIUM("Medium", 384, 0.8f, 9),
        FINE("Fine", 640, 0.45f, 10),
        HIGH("High", 1024, 0.25f, 11),
        ULTRA("Ultra", 1536, 0.15f, 12),
    }

    enum class TrimPreset(val label: String, val trimLevel: Float) {
        WATERTIGHT("Close / Solid", 0.0f),
        GENTLE("Gentle", 0.25f),
        BALANCED("Balanced", 0.50f),
        FIRM("Firm", 0.70f),
        STRICT("Strict", 0.90f),
    }

    data class Options(
        val detail: DetailPreset = DetailPreset.HIGH,
        val octreeDepth: Int? = null,           // 5..12 (null = auto from detail preset)
        val trimLevel: Float = 0.50f,           // 0.0 = watertight / close all holes .. 1.0 = strict trim
        val samplesPerNode: Float = 1.5f,       // 1.0 crisp .. 40.0 ultra smooth
        val pointWeight: Float = 4.0f,          // 0.0 unscreened smooth .. 16.0 tight lock
        val scale: Float = 1.15f,               // 1.05..2.00 bounding cube padding
        val holeFillRatio: Float = 0.001f,      // 0.0..0.05 (0%..5% hole merge when trimming)
        val islandAreaRatio: Float = 0.005f,    // 0.0..0.10 (0%..10% disconnected island pruning)
        val degree: Int = 2,                    // 1 = Linear (fast), 2 = Quadratic (C1 smooth)
        val boundaryType: Int = NativePoissonMesher.BOUNDARY_NEUMANN, // 0=Neumann, 1=Dirichlet
        val normalRadiusScale: Float = 1.0f,    // 0.5..3.0 PCA neighborhood multiplier
        val normalSmoothPasses: Int = 1,        // 0..5 bilateral normal smoothing passes
        val cleanFloaters: Boolean = true,
        val removeIslands: Boolean = true,
    )

    data class Result(
        val stlFile: File,
        val triangles: Int,
        val inputPoints: Int,
        val keptPoints: Int,
        val voxelMm: Float,
        val sizeMm: FloatArray,
        val sourceNote: String,
        val directMeshCopy: Boolean = false,
        val octreeDepth: Int = 0,
        val trimLevel: Float = 0f,
    )

    internal data class OrientedCloud(
        val xyzM: FloatArray,
        val nxyz: FloatArray,
        val rgb: ByteArray,
        val count: Int,
        val inputCount: Int,
        val hasNormals: Boolean,
    )

    fun canConvert(file: File): Boolean =
        file.isFile && file.extension.lowercase() in setOf("ply", "splat")

    fun convert(
        context: Context,
        source: File,
        displayName: String,
        options: Options = Options(),
        onProgress: (Float, String) -> Unit = { _, _ -> },
    ): Result {
        require(source.isFile && source.length() > 0L) { "File not found: ${source.name}" }
        val ext = source.extension.lowercase()
        require(ext in setOf("ply", "splat")) { "Mesh conversion supports .ply and .splat files" }

        val outDir = File(context.filesDir, "converted-meshes").apply { mkdirs() }
        val stem = sanitizeStem(displayName.substringBeforeLast('.'))
        val outStl = File(outDir, "${stem}-${options.detail.name.lowercase()}.stl")

        onProgress(0.08f, "Reading ${source.name}…")
        if (ext == "ply") {
            val direct = tryConvertTriangleMeshPlyToStl(source, outStl)
            if (direct != null) {
                onProgress(1f, "Mesh ready")
                return direct
            }
        }

        require(NativePoissonMesher.available) { "Native Poisson mesher is unavailable on this device" }

        val isGaussian = ext == "ply" && SplatLibrary.isGaussianSplat(source)
        val companionDense = if (isGaussian) findCompanionDensePly(context, source) else null

        val sourceNote: String
        val parsed: OrientedCloud
        if (companionDense != null) {
            onProgress(0.22f, "Reading dense MVS surface (${companionDense.name})…")
            // Parallax sfm.cpp gravity-aligns dense.ply to Z-up (+Z up); keep native Z-up directly.
            parsed = parsePointCloudPly(
                ply = companionDense,
                filterFloaters = options.cleanFloaters,
                yDownToZUp = false,
                maxKeep = MAX_PLY_POINTS,
            )
            sourceNote = "Dense MVS surface (${parsed.inputCount} pts)"
        } else if (ext == "splat") {
            onProgress(0.22f, "Reading .splat point cloud…")
            parsed = parseSplatCloud(source, options.cleanFloaters)
            sourceNote = "Point cloud (.splat)"
        } else if (isGaussian) {
            onProgress(0.22f, "Sampling Gaussian surfels…")
            parsed = parseGaussianSplatPly(source, options.cleanFloaters)
            sourceNote = "3DGS surfels"
        } else {
            onProgress(0.22f, "Reading PLY point cloud…")
            parsed = parsePointCloudPly(source, options.cleanFloaters, yDownToZUp = false, maxKeep = MAX_PLY_POINTS)
            sourceNote = "Point cloud (.ply)"
        }
        require(parsed.count >= 30) { "Not enough usable points (${parsed.count}) to build a mesh" }

        val cleaned = if (options.cleanFloaters && parsed.count >= 200) {
            onProgress(0.42f, "Removing floaters & outliers…")
            removeSpatialFloaters(parsed)
        } else {
            parsed
        }
        require(cleaned.count >= 30) { "Too few points remained after floater cleanup (${cleaned.count})" }

        val (robMin, robMax) = computeRobustBounds(cleaned.xyzM, cleaned.count)
        val sx = (robMax[0] - robMin[0]).coerceAtLeast(0.01f)
        val sy = (robMax[1] - robMin[1]).coerceAtLeast(0.01f)
        val sz = (robMax[2] - robMin[2]).coerceAtLeast(0.01f)
        val spanM = maxOf(sx, sy, sz)

        val scale = options.scale.coerceIn(1.05f, 2.0f)
        val voxelM = max(
            options.detail.minVoxelMm * 0.001f,
            spanM / options.detail.targetVoxelsAcross.toFloat(),
        ).coerceIn(0.00015f, 0.025f)
        val depth = options.octreeDepth?.coerceIn(5, 12)
            ?: NativePoissonMesher.depthForVoxel(
                spanM = spanM,
                targetVoxelM = voxelM,
                minDepth = (options.detail.poissonMaxDepth - 1).coerceAtLeast(5),
                maxDepth = options.detail.poissonMaxDepth,
                scale = scale,
            )
        val voxelMm = NativePoissonMesher.effectiveCellMm(spanM, depth, scale)
        val trimLevel = options.trimLevel.coerceIn(0f, 1.0f)
        val samplesPerNode = options.samplesPerNode.coerceIn(1f, 40f)
        val pointWeight = options.pointWeight.coerceIn(0f, 16f)
        val islandRatio = if (options.removeIslands) options.islandAreaRatio.coerceIn(0f, 0.15f) else 0f
        val holeFillRatio = options.holeFillRatio.coerceIn(0f, 0.10f)
        val degree = options.degree.coerceIn(1, 2)
        val boundaryType = options.boundaryType.coerceIn(0, 1)
        val extraParams = NativePoissonMesher.packExtraParams(
            scale = scale,
            holeFillRatio = holeFillRatio,
            degree = degree,
            boundaryType = boundaryType,
            normalRadiusScale = options.normalRadiusScale.coerceIn(0.5f, 3.0f),
            normalSmoothPasses = options.normalSmoothPasses.coerceIn(0, 5),
        )
        val trimNote = if (trimLevel <= 0.001f) "watertight" else "trim %.2f".format(java.util.Locale.US, trimLevel)

        val stats = FloatArray(5)
        val triangles: Int
        if (cleaned.hasNormals) {
            onProgress(0.68f, "Screened Poisson (d=$depth, $trimNote, ${cleaned.count} pts)…")
            val packed = FloatArray(cleaned.count * 6)
            for (i in 0 until cleaned.count) {
                val p3 = i * 3
                val p6 = i * 6
                packed[p6] = cleaned.xyzM[p3]
                packed[p6 + 1] = cleaned.xyzM[p3 + 1]
                packed[p6 + 2] = cleaned.xyzM[p3 + 2]
                packed[p6 + 3] = cleaned.nxyz[p3]
                packed[p6 + 4] = cleaned.nxyz[p3 + 1]
                packed[p6 + 5] = cleaned.nxyz[p3 + 2]
            }
            triangles = max(
                0,
                NativePoissonMesher.nativeReconstructOriented(
                    xyzNxyz = packed,
                    rgb = null,
                    weights = null,
                    count = cleaned.count,
                    depth = depth,
                    samplesPerNode = samplesPerNode,
                    pointWeight = pointWeight,
                    trimLevel = trimLevel,
                    islandAreaRatio = islandRatio,
                    outStlPath = outStl.absolutePath,
                    outPlyPath = null,
                    toMillimetres = true,
                    extraParams = extraParams,
                    outStats5 = stats,
                ),
            )
        } else {
            // Compute exact closest-k multi-threaded PCA normals in native C++ oriented outward from
            // the robust cloud center, avoiding 1D-stripe bias on dense laser/.splat scans.
            onProgress(0.60f, "Estimating smooth normals & Screened Poisson (d=$depth, $trimNote)…")
            val centX = (robMin[0] + robMax[0]) * 0.5f
            val centY = (robMin[1] + robMax[1]) * 0.5f
            val centZ = (robMin[2] + robMax[2]) * 0.5f
            val camRef = FloatArray(cleaned.count * 3)
            for (i in 0 until cleaned.count) {
                val p3 = i * 3
                val px = cleaned.xyzM[p3]
                val py = cleaned.xyzM[p3 + 1]
                val pz = cleaned.xyzM[p3 + 2]
                val rx = px - centX
                val ry = py - centY
                val rz = pz - centZ
                if (rx * rx + ry * ry + rz * rz > 1e-8f) {
                    camRef[p3] = px + rx
                    camRef[p3 + 1] = py + ry
                    camRef[p3 + 2] = pz + rz
                } else {
                    camRef[p3] = px
                    camRef[p3 + 1] = py
                    camRef[p3 + 2] = pz + 1f
                }
            }
            triangles = max(
                0,
                NativePoissonMesher.nativeReconstructFromCameraPoints(
                    worldXyz = cleaned.xyzM,
                    camCenters = camRef,
                    rgb = null,
                    weights = null,
                    count = cleaned.count,
                    depth = depth,
                    samplesPerNode = samplesPerNode,
                    pointWeight = pointWeight,
                    trimLevel = trimLevel,
                    islandAreaRatio = islandRatio,
                    outStlPath = outStl.absolutePath,
                    outPlyPath = null,
                    toMillimetres = true,
                    extraParams = extraParams,
                    outStats5 = stats,
                ),
            )
        }

        require(triangles > 0 && outStl.isFile && outStl.length() > 84L) {
            "Poisson reconstruction extracted 0 triangles (d=$depth, $trimNote) — try Close/Solid trim or lower depth"
        }

        onProgress(1f, "STL mesh ready")
        Log.i(
            TAG,
            "Poisson meshed ${source.name} ($sourceNote) -> ${outStl.name} " +
                "pts=${cleaned.count}/${parsed.inputCount} d=$depth cell=${String.format("%.2f", voxelMm)}mm " +
                "spn=$samplesPerNode pw=$pointWeight trim=$trimLevel " +
                "tris=${stats[0].toInt()}->$triangles trimTh=${String.format("%.2f", stats[4])}",
        )
        return Result(
            stlFile = outStl,
            triangles = triangles,
            inputPoints = parsed.inputCount,
            keptPoints = cleaned.count,
            voxelMm = voxelMm,
            sizeMm = floatArrayOf(sx * 1000f, sy * 1000f, sz * 1000f),
            sourceNote = sourceNote,
            directMeshCopy = false,
            octreeDepth = depth,
            trimLevel = trimLevel,
        )
    }

    /** Finds the companion Parallax `dense.ply` for a trained EasyScanner/SplatProto splat. */
    private fun findCompanionDensePly(context: Context, source: File): File? {
        source.parentFile?.takeIf { it.name == "exports" }?.parentFile?.let { scanDir ->
            File(scanDir, "dense.ply").takeIf { it.isFile && it.length() > 1000L }?.let { return it }
        }
        val name = source.name
        if (name.endsWith("-splat.ply", ignoreCase = true)) {
            val scanName = name.substring(0, name.length - "-splat.ply".length)
            val candidate = File(context.filesDir, "scans/$scanName/dense.ply")
            if (candidate.isFile && candidate.length() > 1000L) return candidate
        }
        return null
    }

    // ---------------------------------------------------------------- Direct triangle-mesh PLY -> STL

    internal fun tryConvertTriangleMeshPlyToStl(ply: File, outStl: File): Result? {
        val parsed = parsePlyHeader(ply) ?: return null
        if (parsed.faceCount <= 0 || !parsed.isBinaryLe || !parsed.faceFollowsVertex) return null
        val px = parsed.vertexProps.firstOrNull { it.name == "x" } ?: return null
        val py = parsed.vertexProps.firstOrNull { it.name == "y" } ?: return null
        val pz = parsed.vertexProps.firstOrNull { it.name == "z" } ?: return null
        val indexProp = parsed.faceProps.firstOrNull {
            it.isList && (it.name == "vertex_indices" || it.name == "vertex_index")
        } ?: parsed.faceProps.firstOrNull { it.isList } ?: return null

        val vCount = parsed.vertexCount
        if (vCount <= 0 || parsed.vertexStride <= 0) return null
        val facesStartLong = parsed.payloadStart.toLong() + vCount.toLong() * parsed.vertexStride.toLong()
        if (facesStartLong > ply.length()) return null

        val vx = FloatArray(vCount)
        val vy = FloatArray(vCount)
        val vz = FloatArray(vCount)
        var minX = Float.MAX_VALUE; var maxX = -Float.MAX_VALUE
        var minY = Float.MAX_VALUE; var maxY = -Float.MAX_VALUE
        var minZ = Float.MAX_VALUE; var maxZ = -Float.MAX_VALUE

        outStl.parentFile?.mkdirs()
        var triCount = 0
        var scaleToMm = 1f

        BufferedInputStream(FileInputStream(ply), STREAM_BUF_BYTES).use { bis ->
            if (!skipExact(bis, parsed.payloadStart.toLong())) return null
            val rowsPerChunk = max(1, STREAM_BUF_BYTES / parsed.vertexStride)
            val chunkBuf = ByteArray(rowsPerChunk * parsed.vertexStride)
            val bb = ByteBuffer.wrap(chunkBuf).order(ByteOrder.LITTLE_ENDIAN)
            var vRead = 0
            while (vRead < vCount) {
                val batch = min(rowsPerChunk, vCount - vRead)
                if (!readExact(bis, chunkBuf, batch * parsed.vertexStride)) return null
                for (r in 0 until batch) {
                    val base = r * parsed.vertexStride
                    val x = readPropFloat(bb, base, px)
                    val y = readPropFloat(bb, base, py)
                    val z = readPropFloat(bb, base, pz)
                    val idx = vRead + r
                    vx[idx] = x; vy[idx] = y; vz[idx] = z
                    if (x.isFinite() && y.isFinite() && z.isFinite()) {
                        if (x < minX) minX = x; if (x > maxX) maxX = x
                        if (y < minY) minY = y; if (y > maxY) maxY = y
                        if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
                    }
                }
                vRead += batch
            }

            val span = maxOf(maxX - minX, maxY - minY, maxZ - minZ).coerceAtLeast(1e-4f)
            scaleToMm = if (span < 15f) 1000f else 1f
            val cx = (minX + maxX) * 0.5f
            val cy = (minY + maxY) * 0.5f
            val cz = minZ

            val triRec = ByteArray(50)
            val triBuf = ByteBuffer.wrap(triRec).order(ByteOrder.LITTLE_ENDIAN)
            val hdr84 = ByteArray(84)
            val hdrBytes = "EasyScanner binary STL".toByteArray(Charsets.US_ASCII)
            System.arraycopy(hdrBytes, 0, hdr84, 0, hdrBytes.size)

            var scratch = ByteArray(256)
            var scratchBb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)

            BufferedOutputStream(FileOutputStream(outStl), STREAM_BUF_BYTES).use { bos ->
                bos.write(hdr84)
                faceLoop@ for (f in 0 until parsed.faceCount) {
                    for (fp in parsed.faceProps) {
                        if (!fp.isList) {
                            if (fp.scalarSize > scratch.size) {
                                scratch = ByteArray(fp.scalarSize)
                                scratchBb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
                            }
                            if (!readExact(bis, scratch, fp.scalarSize)) break@faceLoop
                        } else if (fp !== indexProp) {
                            if (!readExact(bis, scratch, fp.listCountSize)) break@faceLoop
                            val cnt = readUnsignedCount(scratchBb, scratch, 0, fp.listCountSize)
                            if (cnt < 0 || cnt > 10_000_000) break@faceLoop
                            if (!skipExact(bis, cnt.toLong() * fp.listItemSize.toLong())) break@faceLoop
                        } else {
                            if (!readExact(bis, scratch, fp.listCountSize)) break@faceLoop
                            val cnt = readUnsignedCount(scratchBb, scratch, 0, fp.listCountSize)
                            if (cnt < 0 || cnt > 10_000_000) break@faceLoop
                            val listBytes = cnt * fp.listItemSize
                            if (listBytes > scratch.size) {
                                scratch = ByteArray(listBytes)
                                scratchBb = ByteBuffer.wrap(scratch).order(ByteOrder.LITTLE_ENDIAN)
                            }
                            if (!readExact(bis, scratch, listBytes)) break@faceLoop
                            if (cnt >= 3) {
                                val i0 = readIndex(scratchBb, scratch, 0, fp.listItemSize)
                                for (k in 1 until cnt - 1) {
                                    val i1 = readIndex(scratchBb, scratch, k * fp.listItemSize, fp.listItemSize)
                                    val i2 = readIndex(scratchBb, scratch, (k + 1) * fp.listItemSize, fp.listItemSize)
                                    if (i0 in 0 until vCount && i1 in 0 until vCount && i2 in 0 until vCount) {
                                        val ax = (vx[i0] - cx) * scaleToMm
                                        val ay = (vy[i0] - cy) * scaleToMm
                                        val az = (vz[i0] - cz) * scaleToMm
                                        val bx = (vx[i1] - cx) * scaleToMm
                                        val by = (vy[i1] - cy) * scaleToMm
                                        val bz = (vz[i1] - cz) * scaleToMm
                                        val cxp = (vx[i2] - cx) * scaleToMm
                                        val cyp = (vy[i2] - cy) * scaleToMm
                                        val czp = (vz[i2] - cz) * scaleToMm
                                        val ux = bx - ax; val uy = by - ay; val uz = bz - az
                                        val wx = cxp - ax; val wy = cyp - ay; val wz = czp - az
                                        var nx = uy * wz - uz * wy
                                        var ny = uz * wx - ux * wz
                                        var nz = ux * wy - uy * wx
                                        val nl = sqrt(nx * nx + ny * ny + nz * nz)
                                        if (nl > 1e-8f) { nx /= nl; ny /= nl; nz /= nl } else { nx = 0f; ny = 0f; nz = 1f }
                                        triBuf.clear()
                                        triBuf.putFloat(nx); triBuf.putFloat(ny); triBuf.putFloat(nz)
                                        triBuf.putFloat(ax); triBuf.putFloat(ay); triBuf.putFloat(az)
                                        triBuf.putFloat(bx); triBuf.putFloat(by); triBuf.putFloat(bz)
                                        triBuf.putFloat(cxp); triBuf.putFloat(cyp); triBuf.putFloat(czp)
                                        triBuf.putShort(0)
                                        bos.write(triRec, 0, 50)
                                        triCount++
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        if (triCount <= 0) {
            outStl.delete()
            return null
        }

        RandomAccessFile(outStl, "rw").use { raf ->
            raf.seek(80L)
            val cntBytes = ByteArray(4)
            ByteBuffer.wrap(cntBytes).order(ByteOrder.LITTLE_ENDIAN).putInt(triCount)
            raf.write(cntBytes)
        }
        return Result(
            stlFile = outStl,
            triangles = triCount,
            inputPoints = vCount,
            keptPoints = vCount,
            voxelMm = 0f,
            sizeMm = floatArrayOf(
                (maxX - minX) * scaleToMm,
                (maxY - minY) * scaleToMm,
                (maxZ - minZ) * scaleToMm,
            ),
            sourceNote = "Direct triangle mesh",
            directMeshCopy = true,
        )
    }

    // ---------------------------------------------------------------- Standalone 3DGS PLY -> Surfel Cloud

    /**
     * Parses a standalone 3DGS `.ply` (when no companion `dense.ply` exists) via buffered streaming:
     * - Adapts opacity threshold to the scene's actual opacity distribution (Cross3DGS MCMC uses
     *   many overlapping Gaussians in the 0.03–0.25 range).
     * - Filters opacity, spatial bounds, and scale BEFORE capping (up to [maxSurfels] surfels via
     *   deterministic uniform reservoir sampling if eligible Gaussians exceed the cap).
     * - Samples a 5-point tangent surfel disk across each flat Gaussian so adjacent Gaussians
     *   form a continuous surface instead of sparse pinholes.
     */
    internal fun parseGaussianSplatPly(
        ply: File,
        filterFloaters: Boolean,
        maxSurfels: Int = MAX_3DGS_SURFELS,
    ): OrientedCloud {
        val hdr = parsePlyHeader(ply) ?: error("Invalid PLY header")
        require(hdr.isBinaryLe && hdr.vertexStride > 0) { "Only binary little-endian 3DGS PLY is supported" }
        val px = hdr.vertexProps.firstOrNull { it.name == "x" } ?: error("Missing x")
        val py = hdr.vertexProps.firstOrNull { it.name == "y" } ?: error("Missing y")
        val pz = hdr.vertexProps.firstOrNull { it.name == "z" } ?: error("Missing z")
        val pOp = hdr.vertexProps.firstOrNull { it.name == "opacity" }
        val pS0 = hdr.vertexProps.firstOrNull { it.name == "scale_0" }
        val pS1 = hdr.vertexProps.firstOrNull { it.name == "scale_1" }
        val pS2 = hdr.vertexProps.firstOrNull { it.name == "scale_2" }
        val pR0 = hdr.vertexProps.firstOrNull { it.name == "rot_0" }
        val pR1 = hdr.vertexProps.firstOrNull { it.name == "rot_1" }
        val pR2 = hdr.vertexProps.firstOrNull { it.name == "rot_2" }
        val pR3 = hdr.vertexProps.firstOrNull { it.name == "rot_3" }
        val pDc0 = hdr.vertexProps.firstOrNull { it.name == "f_dc_0" }
        val pDc1 = hdr.vertexProps.firstOrNull { it.name == "f_dc_1" }
        val pDc2 = hdr.vertexProps.firstOrNull { it.name == "f_dc_2" }

        val total = hdr.vertexCount
        val fileLen = ply.length()

        // Pass 1: sparse random-access probe for opacity, bounds, and scale distribution (zero full-file load).
        val sampleXs = ArrayList<Float>(4096)
        val sampleYs = ArrayList<Float>(4096)
        val sampleZs = ArrayList<Float>(4096)
        val sampleOps = ArrayList<Float>(4096)
        val sampleScales = ArrayList<Float>(4096)
        val probeStep = (total / 4096).coerceAtLeast(1)
        RandomAccessFile(ply, "r").use { raf ->
            val rowBuf = ByteArray(hdr.vertexStride)
            val rowBb = ByteBuffer.wrap(rowBuf).order(ByteOrder.LITTLE_ENDIAN)
            var pi = 0
            while (pi < total) {
                val posL = hdr.payloadStart.toLong() + pi.toLong() * hdr.vertexStride.toLong()
                if (posL + hdr.vertexStride.toLong() > fileLen) break
                raf.seek(posL)
                raf.readFully(rowBuf)
                val x = readPropFloat(rowBb, 0, px)
                val y = readPropFloat(rowBb, 0, py)
                val z = readPropFloat(rowBb, 0, pz)
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    sampleXs.add(x); sampleYs.add(y); sampleZs.add(z)
                    val op = pOp?.let { sigmoid(readPropFloat(rowBb, 0, it)) } ?: 1f
                    sampleOps.add(op)
                    if (pS0 != null && pS1 != null && pS2 != null) {
                        val ms = maxOf(
                            safeExp(readPropFloat(rowBb, 0, pS0)),
                            safeExp(readPropFloat(rowBb, 0, pS1)),
                            safeExp(readPropFloat(rowBb, 0, pS2)),
                        )
                        if (ms.isFinite() && ms > 0f) sampleScales.add(ms)
                    }
                }
                pi += probeStep
            }
        }
        require(sampleXs.size >= 10) { "No valid Gaussian splats found" }
        sampleXs.sort(); sampleYs.sort(); sampleZs.sort(); sampleOps.sort()

        // Adaptive opacity cutoff: keep top ~65% of Gaussians (bounded cleanly in [0.02, 0.25]).
        val minOpacity = if (filterFloaters) {
            sampleOps[(sampleOps.size * 0.35).toInt().coerceIn(0, sampleOps.size - 1)].coerceIn(0.02f, 0.25f)
        } else {
            0.01f
        }
        val pLo = (sampleXs.size * 0.04).toInt().coerceIn(0, sampleXs.size - 1)
        val pHi = (sampleXs.size * 0.96).toInt().coerceIn(pLo, sampleXs.size - 1)
        val span = maxOf(
            sampleXs[pHi] - sampleXs[pLo],
            sampleYs[pHi] - sampleYs[pLo],
            sampleZs[pHi] - sampleZs[pLo],
        ).coerceAtLeast(1e-3f)
        val cx = (sampleXs[pLo] + sampleXs[pHi]) * 0.5f
        val cy = (sampleYs[pLo] + sampleYs[pHi]) * 0.5f
        val cz = (sampleZs[pLo] + sampleZs[pHi]) * 0.5f
        val pad = span * 0.12f
        val minX = sampleXs[pLo] - pad; val maxX = sampleXs[pHi] + pad
        val minY = sampleYs[pLo] - pad; val maxY = sampleYs[pHi] + pad
        val minZ = sampleZs[pLo] - pad; val maxZ = sampleZs[pHi] + pad

        val maxAllowedScale = if (sampleScales.isNotEmpty()) {
            sampleScales.sort()
            val p90Scale = sampleScales[(sampleScales.size * 0.90).toInt().coerceIn(0, sampleScales.size - 1)]
            min(p90Scale * 2.5f, span * 0.12f)
        } else {
            span * 0.12f
        }
        val toMetres = if (span > 15f) 0.001f else 1f
        val hasQuat = pS0 != null && pS1 != null && pS2 != null &&
            pR0 != null && pR1 != null && pR2 != null && pR3 != null

        // Pass 2: stream EVERY Gaussian, filter opacity/bounds/scale FIRST, then cap cleanly at maxSurfels.
        val samplesPerGaussian = if (hasQuat) 5 else 1
        val maxBase = (maxSurfels / samplesPerGaussian).coerceAtLeast(1)
        val allocBase = min(total, maxBase)
        val capSurfels = allocBase * samplesPerGaussian
        val xyzM = FloatArray(capSurfels * 3)
        val rgb = ByteArray(capSurfels * 3)
        var keptBase = 0
        var eligibleCount = 0L
        var rng = 0x5A17D9C3B2846E1FL
        val shC0 = 0.2820948f

        fun nextRandIndex(bound: Long): Long {
            var v = rng
            v = v xor (v shl 13)
            v = v xor (v ushr 7)
            v = v xor (v shl 17)
            rng = v
            return (v and Long.MAX_VALUE) % bound
        }

        fun writeSurfel(surfelIdx: Int, gx: Float, gy: Float, gz: Float, r: Byte, g: Byte, b: Byte) {
            // Cross3DGS trains on Parallax's Z-up COLMAP scene (normalize_world=false) and exports
            // splat.ply verbatim in Z-up; keep native Z-up directly for the build plate.
            val o = surfelIdx * 3
            xyzM[o] = (gx - cx) * toMetres
            xyzM[o + 1] = (gy - cy) * toMetres
            xyzM[o + 2] = (gz - cz) * toMetres
            rgb[o] = r
            rgb[o + 1] = g
            rgb[o + 2] = b
        }

        BufferedInputStream(FileInputStream(ply), STREAM_BUF_BYTES).use { bis ->
            if (skipExact(bis, hdr.payloadStart.toLong())) {
                val rowsPerChunk = max(1, STREAM_BUF_BYTES / hdr.vertexStride)
                val chunkBuf = ByteArray(rowsPerChunk * hdr.vertexStride)
                val bb = ByteBuffer.wrap(chunkBuf).order(ByteOrder.LITTLE_ENDIAN)
                var readRows = 0
                while (readRows < total) {
                    val wantRows = min(rowsPerChunk, total - readRows)
                    val gotBytes = readUpTo(bis, chunkBuf, wantRows * hdr.vertexStride)
                    val gotRows = gotBytes / hdr.vertexStride
                    if (gotRows <= 0) break
                    for (row in 0 until gotRows) {
                        val base = row * hdr.vertexStride
                        val op = pOp?.let { sigmoid(readPropFloat(bb, base, it)) } ?: 1f
                        if (op < minOpacity) continue
                        val x = readPropFloat(bb, base, px)
                        val y = readPropFloat(bb, base, py)
                        val z = readPropFloat(bb, base, pz)
                        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                        if (filterFloaters && (x !in minX..maxX || y !in minY..maxY || z !in minZ..maxZ)) continue
                        val s0 = pS0?.let { safeExp(readPropFloat(bb, base, it)) } ?: 0.01f
                        val s1 = pS1?.let { safeExp(readPropFloat(bb, base, it)) } ?: 0.01f
                        val s2 = pS2?.let { safeExp(readPropFloat(bb, base, it)) } ?: 0.01f
                        val maxS = maxOf(s0, s1, s2)
                        if (filterFloaters && maxS > maxAllowedScale) continue

                        val targetBaseSlot: Int = if (keptBase < maxBase) {
                            keptBase++
                        } else {
                            val pick = nextRandIndex(eligibleCount + 1L)
                            if (pick < maxBase.toLong()) pick.toInt() else -1
                        }
                        eligibleCount++
                        if (targetBaseSlot >= 0) {
                            val r = (pDc0?.let { ((0.5f + shC0 * readPropFloat(bb, base, it)).coerceIn(0f, 1f) * 255f).toInt() } ?: 200).toByte()
                            val g = (pDc1?.let { ((0.5f + shC0 * readPropFloat(bb, base, it)).coerceIn(0f, 1f) * 255f).toInt() } ?: 200).toByte()
                            val b = (pDc2?.let { ((0.5f + shC0 * readPropFloat(bb, base, it)).coerceIn(0f, 1f) * 255f).toInt() } ?: 200).toByte()
                            val outStart = targetBaseSlot * samplesPerGaussian
                            writeSurfel(outStart, x, y, z, r, g, b)
                            if (hasQuat && pR0 != null && pR1 != null && pR2 != null && pR3 != null) {
                                val qw = readPropFloat(bb, base, pR0)
                                val qx = readPropFloat(bb, base, pR1)
                                val qy = readPropFloat(bb, base, pR2)
                                val qz = readPropFloat(bb, base, pR3)
                                val (u, v) = tangentAxes(qw, qx, qy, qz, s0, s1, s2)
                                writeSurfel(outStart + 1, x + u[0], y + u[1], z + u[2], r, g, b)
                                writeSurfel(outStart + 2, x - u[0], y - u[1], z - u[2], r, g, b)
                                writeSurfel(outStart + 3, x + v[0], y + v[1], z + v[2], r, g, b)
                                writeSurfel(outStart + 4, x - v[0], y - v[1], z - v[2], r, g, b)
                            }
                        }
                    }
                    readRows += gotRows
                }
            }
        }
        val kept = keptBase * samplesPerGaussian
        return OrientedCloud(
            xyzM = if (kept == capSurfels) xyzM else xyzM.copyOf(kept * 3),
            nxyz = FloatArray(0),
            rgb = if (kept == capSurfels) rgb else rgb.copyOf(kept * 3),
            count = kept,
            inputCount = total,
            hasNormals = false, // Let PCA compute globally smooth surface normals across overlapping surfels.
        )
    }

    internal fun parsePointCloudPly(
        ply: File,
        filterFloaters: Boolean,
        yDownToZUp: Boolean = false,
        maxKeep: Int = MAX_PLY_POINTS,
    ): OrientedCloud {
        val hdr = parsePlyHeader(ply) ?: error("Invalid PLY header")
        val px = hdr.vertexProps.firstOrNull { it.name == "x" } ?: error("Missing x")
        val py = hdr.vertexProps.firstOrNull { it.name == "y" } ?: error("Missing y")
        val pz = hdr.vertexProps.firstOrNull { it.name == "z" } ?: error("Missing z")
        val pnx = hdr.vertexProps.firstOrNull { it.name == "nx" }
        val pny = hdr.vertexProps.firstOrNull { it.name == "ny" }
        val pnz = hdr.vertexProps.firstOrNull { it.name == "nz" }
        val pr = hdr.vertexProps.firstOrNull { it.name == "red" || it.name == "r" }
        val pg = hdr.vertexProps.firstOrNull { it.name == "green" || it.name == "g" }
        val pb = hdr.vertexProps.firstOrNull { it.name == "blue" || it.name == "b" }

        val total = hdr.vertexCount
        val step = if (total <= maxKeep) 1 else ((total.toLong() + maxKeep.toLong() - 1L) / maxKeep.toLong()).toInt().coerceAtLeast(1)
        val cap = ((total.toLong() + step.toLong() - 1L) / step.toLong()).toInt()
        val rawX = FloatArray(cap)
        val rawY = FloatArray(cap)
        val rawZ = FloatArray(cap)
        val hasNormalProps = pnx != null && pny != null && pnz != null
        val rawNx = if (hasNormalProps) FloatArray(cap) else FloatArray(0)
        val rawNy = if (hasNormalProps) FloatArray(cap) else FloatArray(0)
        val rawNz = if (hasNormalProps) FloatArray(cap) else FloatArray(0)
        val rgb = ByteArray(cap * 3)
        var validNormalCount = 0
        var n = 0

        if (hdr.isBinaryLe) {
            require(hdr.vertexStride > 0) { "Invalid PLY vertex stride" }
            BufferedInputStream(FileInputStream(ply), STREAM_BUF_BYTES).use { bis ->
                if (skipExact(bis, hdr.payloadStart.toLong())) {
                    val rowsPerChunk = max(1, STREAM_BUF_BYTES / hdr.vertexStride)
                    val chunkBuf = ByteArray(rowsPerChunk * hdr.vertexStride)
                    val bb = ByteBuffer.wrap(chunkBuf).order(ByteOrder.LITTLE_ENDIAN)
                    var rowIdx = 0
                    while (rowIdx < total && n < cap) {
                        val wantRows = min(rowsPerChunk, total - rowIdx)
                        val gotBytes = readUpTo(bis, chunkBuf, wantRows * hdr.vertexStride)
                        val gotRows = gotBytes / hdr.vertexStride
                        if (gotRows <= 0) break
                        for (r in 0 until gotRows) {
                            if (n >= cap) break
                            val cur = rowIdx + r
                            if (cur % step == 0) {
                                val base = r * hdr.vertexStride
                                val x = readPropFloat(bb, base, px)
                                val y = readPropFloat(bb, base, py)
                                val z = readPropFloat(bb, base, pz)
                                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                                    if (yDownToZUp) {
                                        rawX[n] = x; rawY[n] = z; rawZ[n] = -y
                                    } else {
                                        rawX[n] = x; rawY[n] = y; rawZ[n] = z
                                    }
                                    if (hasNormalProps && pnx != null && pny != null && pnz != null) {
                                        val nx0 = readPropFloat(bb, base, pnx)
                                        val ny0 = readPropFloat(bb, base, pny)
                                        val nz0 = readPropFloat(bb, base, pnz)
                                        val nl = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0)
                                        if (nx0.isFinite() && ny0.isFinite() && nz0.isFinite() && nl > 1e-4f) {
                                            val nx = nx0 / nl; val ny = ny0 / nl; val nz = nz0 / nl
                                            if (yDownToZUp) {
                                                rawNx[n] = nx; rawNy[n] = nz; rawNz[n] = -ny
                                            } else {
                                                rawNx[n] = nx; rawNy[n] = ny; rawNz[n] = nz
                                            }
                                            validNormalCount++
                                        }
                                    }
                                    rgb[n * 3] = readPropColorByte(bb, chunkBuf, base, pr)
                                    rgb[n * 3 + 1] = readPropColorByte(bb, chunkBuf, base, pg)
                                    rgb[n * 3 + 2] = readPropColorByte(bb, chunkBuf, base, pb)
                                    n++
                                }
                            }
                        }
                        rowIdx += gotRows
                    }
                }
            }
        } else {
            val ix = hdr.vertexProps.indexOf(px)
            val iy = hdr.vertexProps.indexOf(py)
            val iz = hdr.vertexProps.indexOf(pz)
            val inx = pnx?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val iny = pny?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val inz = pnz?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val ir = pr?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val ig = pg?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val ib = pb?.let { hdr.vertexProps.indexOf(it) } ?: -1
            val wsRegex = Regex("\\s+")
            BufferedInputStream(FileInputStream(ply), STREAM_BUF_BYTES).use { bis ->
                if (skipExact(bis, hdr.payloadStart.toLong())) {
                    BufferedReader(InputStreamReader(bis, Charsets.US_ASCII)).use { br ->
                        var idx = 0
                        while (idx < total && n < cap) {
                            val line = br.readLine() ?: break
                            val t = line.trim()
                            if (t.isEmpty()) continue
                            if (idx % step == 0) {
                                val cols = t.split(wsRegex)
                                val x = cols.getOrNull(ix)?.toFloatOrNull()
                                val y = cols.getOrNull(iy)?.toFloatOrNull()
                                val z = cols.getOrNull(iz)?.toFloatOrNull()
                                if (x != null && y != null && z != null && x.isFinite() && y.isFinite() && z.isFinite()) {
                                    if (yDownToZUp) {
                                        rawX[n] = x; rawY[n] = z; rawZ[n] = -y
                                    } else {
                                        rawX[n] = x; rawY[n] = y; rawZ[n] = z
                                    }
                                    if (hasNormalProps && inx >= 0 && iny >= 0 && inz >= 0) {
                                        val nx0 = cols.getOrNull(inx)?.toFloatOrNull() ?: 0f
                                        val ny0 = cols.getOrNull(iny)?.toFloatOrNull() ?: 0f
                                        val nz0 = cols.getOrNull(inz)?.toFloatOrNull() ?: 0f
                                        val nl = sqrt(nx0 * nx0 + ny0 * ny0 + nz0 * nz0)
                                        if (nx0.isFinite() && ny0.isFinite() && nz0.isFinite() && nl > 1e-4f) {
                                            val nx = nx0 / nl; val ny = ny0 / nl; val nz = nz0 / nl
                                            if (yDownToZUp) {
                                                rawNx[n] = nx; rawNy[n] = nz; rawNz[n] = -ny
                                            } else {
                                                rawNx[n] = nx; rawNy[n] = ny; rawNz[n] = nz
                                            }
                                            validNormalCount++
                                        }
                                    }
                                    rgb[n * 3] = (cols.getOrNull(ir)?.toIntOrNull() ?: 210).coerceIn(0, 255).toByte()
                                    rgb[n * 3 + 1] = (cols.getOrNull(ig)?.toIntOrNull() ?: 210).coerceIn(0, 255).toByte()
                                    rgb[n * 3 + 2] = (cols.getOrNull(ib)?.toIntOrNull() ?: 210).coerceIn(0, 255).toByte()
                                    n++
                                }
                            }
                            idx++
                        }
                    }
                }
            }
        }
        // Keep oriented normals whenever >= 80% of read points carry valid non-zero normals so
        // isolated degenerate normals never discard an entire MVS/fusion normal field.
        val hasValidNormals = hasNormalProps && n > 0 && validNormalCount.toLong() * 5L >= n.toLong() * 4L
        return normalizeCloudToMetres(rawX, rawY, rawZ, rawNx, rawNy, rawNz, rgb, n, total, hasValidNormals, filterFloaters)
    }

    internal fun parseSplatCloud(
        splat: File,
        filterFloaters: Boolean,
        maxKeep: Int = MAX_SPLAT_POINTS,
    ): OrientedCloud {
        val totalLong = splat.length() / 32L
        require(totalLong >= 30L) { "Splat file is empty" }
        val total = totalLong.coerceAtMost(Int.MAX_VALUE.toLong()).toInt()
        val cap = min(total, maxKeep)
        val rawX = FloatArray(cap)
        val rawY = FloatArray(cap)
        val rawZ = FloatArray(cap)
        val rgb = ByteArray(cap * 3)
        var n = 0
        var eligibleCount = 0L
        var rng = 0x5A17D9C3B2846E1FL

        fun nextRandIndex(bound: Long): Long {
            var v = rng
            v = v xor (v shl 13)
            v = v xor (v ushr 7)
            v = v xor (v shl 17)
            rng = v
            return (v and Long.MAX_VALUE) % bound
        }

        BufferedInputStream(FileInputStream(splat), STREAM_BUF_BYTES).use { bis ->
            val rowsPerChunk = STREAM_BUF_BYTES / 32
            val chunkBuf = ByteArray(rowsPerChunk * 32)
            val bb = ByteBuffer.wrap(chunkBuf).order(ByteOrder.LITTLE_ENDIAN)
            var readRows = 0
            while (readRows < total) {
                val wantRows = min(rowsPerChunk, total - readRows)
                val gotBytes = readUpTo(bis, chunkBuf, wantRows * 32)
                val gotRows = gotBytes / 32
                if (gotRows <= 0) break
                for (r in 0 until gotRows) {
                    val o = r * 32
                    val x = bb.getFloat(o)
                    val y = bb.getFloat(o + 4)
                    val z = bb.getFloat(o + 8)
                    val alpha = chunkBuf[o + 27].toInt() and 0xFF
                    if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                    if (filterFloaters && alpha < 60) continue

                    val dst: Int = if (n < cap) {
                        n++
                    } else {
                        val pick = nextRandIndex(eligibleCount + 1L)
                        if (pick < cap.toLong()) pick.toInt() else -1
                    }
                    eligibleCount++
                    if (dst >= 0) {
                        // .splat is right-handed COLMAP Y-down; mesh converter is right-handed Z-up:
                        // exact det = +1 inverse (sx, +sz, -sy).
                        rawX[dst] = x; rawY[dst] = z; rawZ[dst] = -y
                        rgb[dst * 3] = chunkBuf[o + 24]
                        rgb[dst * 3 + 1] = chunkBuf[o + 25]
                        rgb[dst * 3 + 2] = chunkBuf[o + 26]
                    }
                }
                readRows += gotRows
            }
        }
        return normalizeCloudToMetres(
            rawX, rawY, rawZ, FloatArray(0), FloatArray(0), FloatArray(0),
            rgb, n, total, hasNormals = false, filterFloaters = filterFloaters,
        )
    }

    private fun normalizeCloudToMetres(
        rawX: FloatArray,
        rawY: FloatArray,
        rawZ: FloatArray,
        rawNx: FloatArray,
        rawNy: FloatArray,
        rawNz: FloatArray,
        rgb: ByteArray,
        n: Int,
        totalInput: Int,
        hasNormals: Boolean,
        filterFloaters: Boolean,
    ): OrientedCloud {
        require(n > 0) { "No valid 3D points found" }
        val loX: Float; val hiX: Float
        val loY: Float; val hiY: Float
        val loZ: Float; val hiZ: Float
        if (!filterFloaters) {
            var mnX = Float.POSITIVE_INFINITY; var mxX = Float.NEGATIVE_INFINITY
            var mnY = Float.POSITIVE_INFINITY; var mxY = Float.NEGATIVE_INFINITY
            var mnZ = Float.POSITIVE_INFINITY; var mxZ = Float.NEGATIVE_INFINITY
            for (i in 0 until n) {
                val x = rawX[i]; val y = rawY[i]; val z = rawZ[i]
                if (x < mnX) mnX = x; if (x > mxX) mxX = x
                if (y < mnY) mnY = y; if (y > mxY) mxY = y
                if (z < mnZ) mnZ = z; if (z > mxZ) mxZ = z
            }
            loX = mnX; hiX = mxX; loY = mnY; hiY = mxY; loZ = mnZ; hiZ = mxZ
        } else {
            val sampleStep = (n / 65_536).coerceAtLeast(1)
            val m = (n + sampleStep - 1) / sampleStep
            val sx = FloatArray(m)
            val sy = FloatArray(m)
            val sz = FloatArray(m)
            var k = 0
            var i = 0
            while (i < n && k < m) {
                sx[k] = rawX[i]; sy[k] = rawY[i]; sz[k] = rawZ[i]
                k++; i += sampleStep
            }
            sx.sort(0, k); sy.sort(0, k); sz.sort(0, k)
            val lo = (k * 0.01).toInt().coerceIn(0, k - 1)
            val hi = (k * 0.99).toInt().coerceIn(lo, k - 1)
            loX = sx[lo]; hiX = sx[hi]
            loY = sy[lo]; hiY = sy[hi]
            loZ = sz[lo]; hiZ = sz[hi]
        }
        val span = maxOf(hiX - loX, hiY - loY, hiZ - loZ).coerceAtLeast(1e-4f)
        val toMetres = if (span > 15f) 0.001f else 1f
        val cx = (loX + hiX) * 0.5f
        val cy = (loY + hiY) * 0.5f
        val cz = (loZ + hiZ) * 0.5f
        val pad = span * 0.15f
        val minX = loX - pad; val maxX = hiX + pad
        val minY = loY - pad; val maxY = hiY + pad
        val minZ = loZ - pad; val maxZ = hiZ + pad

        val outXyz = FloatArray(n * 3)
        val outNxyz = if (hasNormals) FloatArray(n * 3) else FloatArray(0)
        val outRgb = ByteArray(n * 3)
        var kept = 0
        for (i in 0 until n) {
            if (filterFloaters && (rawX[i] !in minX..maxX || rawY[i] !in minY..maxY || rawZ[i] !in minZ..maxZ)) {
                continue
            }
            if (hasNormals && i < rawNx.size) {
                val n2 = rawNx[i] * rawNx[i] + rawNy[i] * rawNy[i] + rawNz[i] * rawNz[i]
                if (!n2.isFinite() || n2 < 1e-6f) continue
                outNxyz[kept * 3] = rawNx[i]
                outNxyz[kept * 3 + 1] = rawNy[i]
                outNxyz[kept * 3 + 2] = rawNz[i]
            }
            outXyz[kept * 3] = (rawX[i] - cx) * toMetres
            outXyz[kept * 3 + 1] = (rawY[i] - cy) * toMetres
            outXyz[kept * 3 + 2] = (rawZ[i] - cz) * toMetres
            outRgb[kept * 3] = rgb[i * 3]
            outRgb[kept * 3 + 1] = rgb[i * 3 + 1]
            outRgb[kept * 3 + 2] = rgb[i * 3 + 2]
            kept++
        }
        return OrientedCloud(
            xyzM = if (kept == n) outXyz else outXyz.copyOf(kept * 3),
            nxyz = if (hasNormals) (if (kept == n) outNxyz else outNxyz.copyOf(kept * 3)) else FloatArray(0),
            rgb = if (kept == n) outRgb else outRgb.copyOf(kept * 3),
            count = kept,
            inputCount = totalInput,
            hasNormals = hasNormals,
        )
    }

    // ---------------------------------------------------------------- Pre-mesh cleanup & PCA normals

    /**
     * Drops isolated floating specks whose full 3x3x3 (27-cell) neighborhood has fewer than
     * 2 other neighbor points (`totalPointsIn27Cells < 3`), preserving valid thin edges that
     * land alone on a voxel boundary next to adjacent surface cells.
     */
    internal fun removeSpatialFloaters(cloud: OrientedCloud): OrientedCloud {
        val (bMin, bMax) = computeRobustBounds(cloud.xyzM, cloud.count)
        val span = maxOf(bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2]).coerceAtLeast(0.01f)
        val cell = (span / 64f).coerceAtLeast(0.003f)
        val invCell = 1f / cell
        val counts = HashMap<Long, Int>(cloud.count / 2 + 16)
        val keys = LongArray(cloud.count)
        for (i in 0 until cloud.count) {
            val k = packCell(
                floor(cloud.xyzM[i * 3] * invCell).toInt(),
                floor(cloud.xyzM[i * 3 + 1] * invCell).toInt(),
                floor(cloud.xyzM[i * 3 + 2] * invCell).toInt(),
            )
            keys[i] = k
            counts[k] = (counts[k] ?: 0) + 1
        }
        val outXyz = FloatArray(cloud.count * 3)
        val outNxyz = if (cloud.hasNormals) FloatArray(cloud.count * 3) else FloatArray(0)
        val outRgb = ByteArray(cloud.count * 3)
        var kept = 0
        for (i in 0 until cloud.count) {
            val ownCount = counts[keys[i]] ?: 0
            val keepPoint = if (ownCount >= 3) {
                true
            } else {
                val ix = floor(cloud.xyzM[i * 3] * invCell).toInt()
                val iy = floor(cloud.xyzM[i * 3 + 1] * invCell).toInt()
                val iz = floor(cloud.xyzM[i * 3 + 2] * invCell).toInt()
                var total27 = ownCount
                nbrLoop@ for (dx in -1..1) {
                    for (dy in -1..1) {
                        for (dz in -1..1) {
                            if (dx == 0 && dy == 0 && dz == 0) continue
                            total27 += counts[packCell(ix + dx, iy + dy, iz + dz)] ?: 0
                            if (total27 >= 3) break@nbrLoop
                        }
                    }
                }
                // >= 3 points in 27-cell neighborhood == >= 2 neighbors besides self.
                total27 >= 3
            }
            if (keepPoint) {
                outXyz[kept * 3] = cloud.xyzM[i * 3]
                outXyz[kept * 3 + 1] = cloud.xyzM[i * 3 + 1]
                outXyz[kept * 3 + 2] = cloud.xyzM[i * 3 + 2]
                if (cloud.hasNormals) {
                    outNxyz[kept * 3] = cloud.nxyz[i * 3]
                    outNxyz[kept * 3 + 1] = cloud.nxyz[i * 3 + 1]
                    outNxyz[kept * 3 + 2] = cloud.nxyz[i * 3 + 2]
                }
                outRgb[kept * 3] = cloud.rgb[i * 3]
                outRgb[kept * 3 + 1] = cloud.rgb[i * 3 + 1]
                outRgb[kept * 3 + 2] = cloud.rgb[i * 3 + 2]
                kept++
            }
        }
        if (kept < 30) return cloud
        return OrientedCloud(
            xyzM = if (kept == cloud.count) outXyz else outXyz.copyOf(kept * 3),
            nxyz = if (cloud.hasNormals) (if (kept == cloud.count) outNxyz else outNxyz.copyOf(kept * 3)) else FloatArray(0),
            rgb = if (kept == cloud.count) outRgb else outRgb.copyOf(kept * 3),
            count = kept,
            inputCount = cloud.inputCount,
            hasNormals = cloud.hasNormals,
        )
    }

    /**
     * Exact closest-k spatial-hash 3x3 covariance PCA normal estimation (zero per-cell truncation).
     * Visits `(0, 0, 0)` first and selects the closest `k = 32` neighbors by squared distance
     * across the 3x3x3 cell neighborhood, then orients each normal outward relative to the cloud
     * centroid (`dot(n, p - centroid) >= 0`).
     */
    internal fun estimateNormalsPca(cloud: OrientedCloud): OrientedCloud {
        val n = cloud.count
        val (bMin, bMax) = computeRobustBounds(cloud.xyzM, n)
        val span = maxOf(bMax[0] - bMin[0], bMax[1] - bMin[1], bMax[2] - bMin[2]).coerceAtLeast(0.01f)
        val baseCell = (span / 180f).coerceIn(0.0015f, 0.006f)
        val densityCell = (2.8f * span / sqrt(n.toFloat().coerceAtLeast(4f))).coerceAtMost(span / 4f)
        val cell = max(baseCell, densityCell)
        val invCell = 1f / cell

        // Flat linked-list spatial hash (no maxPerBucket=16 truncation, low heap overhead).
        val head = HashMap<Long, Int>(n / 3 + 16)
        val next = IntArray(n)
        val cxArr = IntArray(n)
        val cyArr = IntArray(n)
        val czArr = IntArray(n)
        var sumX = 0.0; var sumY = 0.0; var sumZ = 0.0
        for (i in 0 until n) {
            val px = cloud.xyzM[i * 3]
            val py = cloud.xyzM[i * 3 + 1]
            val pz = cloud.xyzM[i * 3 + 2]
            sumX += px; sumY += py; sumZ += pz
            val ix = floor(px * invCell).toInt()
            val iy = floor(py * invCell).toInt()
            val iz = floor(pz * invCell).toInt()
            cxArr[i] = ix; cyArr[i] = iy; czArr[i] = iz
            val k = packCell(ix, iy, iz)
            next[i] = head[k] ?: -1
            head[k] = i
        }
        val invN = 1.0 / n.coerceAtLeast(1)
        val centX = (sumX * invN).toFloat()
        val centY = (sumY * invN).toFloat()
        val centZ = (sumZ * invN).toFloat()
        val coplanarEps = 1e-6f * span

        val nxyz = FloatArray(n * 3)
        val maxK = 32
        val maxPerCellScan = 256
        val nbr = IntArray(maxK)
        val nbrD2 = FloatArray(maxK)
        for (i in 0 until n) {
            val px = cloud.xyzM[i * 3]
            val py = cloud.xyzM[i * 3 + 1]
            val pz = cloud.xyzM[i * 3 + 2]
            var kCount = 0
            var worstSlot = 0
            var worstD2 = -1f
            val ix = cxArr[i]; val iy = cyArr[i]; val iz = czArr[i]
            // Visit (0, 0, 0) first, then face, edge, and corner neighbors, keeping the closest K=32 points.
            for (cIdx in PCA_CELL_OFFSETS.indices) {
                val off = PCA_CELL_OFFSETS[cIdx]
                val key = packCell(ix + off[0], iy + off[1], iz + off[2])
                var j = head[key] ?: -1
                var scanned = 0
                while (j >= 0 && scanned < maxPerCellScan) {
                    scanned++
                    val dx = cloud.xyzM[j * 3] - px
                    val dy = cloud.xyzM[j * 3 + 1] - py
                    val dz = cloud.xyzM[j * 3 + 2] - pz
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (j == i || d2 >= 1e-12f) {
                        if (kCount < maxK) {
                            nbr[kCount] = j
                            nbrD2[kCount] = d2
                            if (d2 > worstD2) {
                                worstD2 = d2
                                worstSlot = kCount
                            }
                            kCount++
                        } else if (d2 < worstD2) {
                            nbr[worstSlot] = j
                            nbrD2[worstSlot] = d2
                            var newWorst = -1f
                            var newSlot = 0
                            for (t in 0 until maxK) {
                                if (nbrD2[t] > newWorst) {
                                    newWorst = nbrD2[t]
                                    newSlot = t
                                }
                            }
                            worstD2 = newWorst
                            worstSlot = newSlot
                        }
                    }
                    j = next[j]
                }
            }
            val rx = px - centX
            val ry = py - centY
            val rz = pz - centZ
            var nx: Float; var ny: Float; var nz: Float
            if (kCount >= 4) {
                var mx = 0.0; var my = 0.0; var mz = 0.0
                for (m in 0 until kCount) {
                    val j = nbr[m] * 3
                    mx += cloud.xyzM[j]; my += cloud.xyzM[j + 1]; mz += cloud.xyzM[j + 2]
                }
                mx /= kCount; my /= kCount; mz /= kCount
                var c00 = 0.0; var c01 = 0.0; var c02 = 0.0
                var c11 = 0.0; var c12 = 0.0; var c22 = 0.0
                for (m in 0 until kCount) {
                    val j = nbr[m] * 3
                    val dx = cloud.xyzM[j] - mx
                    val dy = cloud.xyzM[j + 1] - my
                    val dz = cloud.xyzM[j + 2] - mz
                    c00 += dx * dx; c01 += dx * dy; c02 += dx * dz
                    c11 += dy * dy; c12 += dy * dz; c22 += dz * dz
                }
                val eig = smallestEigenvector3x3(c00, c01, c02, c11, c12, c22)
                nx = eig[0]; ny = eig[1]; nz = eig[2]
            } else {
                val rl = sqrt(rx * rx + ry * ry + rz * rz)
                if (rl > 1e-6f) {
                    nx = rx / rl; ny = ry / rl; nz = rz / rl
                } else {
                    nx = 0f; ny = 0f; nz = 1f
                }
            }
            // Orient outward relative to cloud centroid so tops face +Z, undersides/overhangs face -Z,
            // and side walls face radially outward; fall back to a deterministic hemisphere only when
            // a flat planar sheet is coplanar with its own centroid.
            val orientDot = nx * rx + ny * ry + nz * rz
            val flip = if (abs(orientDot) >= coplanarEps) {
                orientDot < 0f
            } else if (abs(nz) >= abs(nx) && abs(nz) >= abs(ny)) {
                nz < 0f
            } else if (abs(ny) >= abs(nx)) {
                ny < 0f
            } else {
                nx < 0f
            }
            if (flip) {
                nx = -nx; ny = -ny; nz = -nz
            }
            nxyz[i * 3] = nx; nxyz[i * 3 + 1] = ny; nxyz[i * 3 + 2] = nz
        }
        return cloud.copy(nxyz = nxyz, hasNormals = true)
    }

    /** Smallest-eigenvalue unit eigenvector of a symmetric 3x3 matrix via Jacobi rotations. */
    internal fun smallestEigenvector3x3(
        a00: Double, a01: Double, a02: Double,
        a11: Double, a12: Double, a22: Double,
    ): FloatArray {
        val a = arrayOf(
            doubleArrayOf(a00, a01, a02),
            doubleArrayOf(a01, a11, a12),
            doubleArrayOf(a02, a12, a22),
        )
        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 10) {
            var p = 0; var q = 1
            var maxOff = abs(a[0][1])
            if (abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = abs(a[0][2]) }
            if (abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = abs(a[1][2]) }
            if (maxOff < 1e-12) break
            val diff = a[q][q] - a[p][p]
            val t = if (abs(a[p][q]) < 1e-15 * abs(diff)) {
                a[p][q] / diff
            } else {
                val phi = diff / (2.0 * a[p][q])
                val sign = if (phi >= 0.0) 1.0 else -1.0
                1.0 / (phi + sign * sqrt(phi * phi + 1.0))
            }
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            val tau = s / (1.0 + c)
            val h = t * a[p][q]
            a[p][p] -= h
            a[q][q] += h
            a[p][q] = 0.0
            a[q][p] = 0.0
            for (r in 0..2) {
                if (r != p && r != q) {
                    val arp = a[r][p]
                    val arq = a[r][q]
                    a[r][p] = arp - s * (arq + tau * arp)
                    a[p][r] = a[r][p]
                    a[r][q] = arq + s * (arp - tau * arq)
                    a[q][r] = a[r][q]
                }
                val vrp = v[r][p]
                val vrq = v[r][q]
                v[r][p] = vrp - s * (vrq + tau * vrp)
                v[r][q] = vrq + s * (vrp - tau * vrq)
            }
        }
        var minCol = 0
        if (a[1][1] < a[minCol][minCol]) minCol = 1
        if (a[2][2] < a[minCol][minCol]) minCol = 2
        val nx = v[0][minCol].toFloat()
        val ny = v[1][minCol].toFloat()
        val nz = v[2][minCol].toFloat()
        val len = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-6f)
        return floatArrayOf(nx / len, ny / len, nz / len)
    }

    /** Extracts the unit vector along the smallest scale axis of a 3D Gaussian ellipsoid. */
    internal fun shortestAxisNormal(
        qw: Float, qx: Float, qy: Float, qz: Float,
        s0: Float, s1: Float, s2: Float,
    ): FloatArray {
        val ql = sqrt(qw * qw + qx * qx + qy * qy + qz * qz).coerceAtLeast(1e-6f)
        val w = qw / ql; val x = qx / ql; val y = qy / ql; val z = qz / ql
        val res = when {
            s0 <= s1 && s0 <= s2 -> floatArrayOf(
                1f - 2f * (y * y + z * z),
                2f * (x * y + z * w),
                2f * (x * z - y * w),
            )
            s1 <= s0 && s1 <= s2 -> floatArrayOf(
                2f * (x * y - z * w),
                1f - 2f * (x * x + z * z),
                2f * (y * z + x * w),
            )
            else -> floatArrayOf(
                2f * (x * z + y * w),
                2f * (y * z - x * w),
                1f - 2f * (x * x + y * y),
            )
        }
        val len = sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]).coerceAtLeast(1e-6f)
        res[0] /= len; res[1] /= len; res[2] /= len
        return res
    }

    /** Returns the two tangent offset vectors (scaled by 0.65 * major/mid radius) of a 3D Gaussian disk. */
    private fun tangentAxes(
        qw: Float, qx: Float, qy: Float, qz: Float,
        s0: Float, s1: Float, s2: Float,
    ): Pair<FloatArray, FloatArray> {
        val ql = sqrt(qw * qw + qx * qx + qy * qy + qz * qz).coerceAtLeast(1e-6f)
        val w = qw / ql; val x = qx / ql; val y = qy / ql; val z = qz / ql
        val c0 = floatArrayOf(1f - 2f * (y * y + z * z), 2f * (x * y + z * w), 2f * (x * z - y * w))
        val c1 = floatArrayOf(2f * (x * y - z * w), 1f - 2f * (x * x + z * z), 2f * (y * z + x * w))
        val c2 = floatArrayOf(2f * (x * z + y * w), 2f * (y * z - x * w), 1f - 2f * (x * x + y * y))
        fun scaled(c: FloatArray, s: Float): FloatArray {
            val k = s * 0.65f
            return floatArrayOf(c[0] * k, c[1] * k, c[2] * k)
        }
        return when {
            s0 <= s1 && s0 <= s2 -> scaled(c1, s1) to scaled(c2, s2)
            s1 <= s0 && s1 <= s2 -> scaled(c0, s0) to scaled(c2, s2)
            else -> scaled(c0, s0) to scaled(c1, s1)
        }
    }

    // ---------------------------------------------------------------- PLY header & helpers

    private val PCA_CELL_OFFSETS: Array<IntArray> = run {
        val list = ArrayList<IntArray>(27)
        for (dx in -1..1) for (dy in -1..1) for (dz in -1..1) {
            list.add(intArrayOf(dx, dy, dz))
        }
        list.sortBy { it[0] * it[0] + it[1] * it[1] + it[2] * it[2] }
        list.toTypedArray()
    }

    private data class PlyProp(val name: String, val type: String, val offset: Int, val size: Int)
    private data class FaceProp(
        val name: String,
        val isList: Boolean,
        val scalarSize: Int = 0,
        val listCountSize: Int = 0,
        val listItemSize: Int = 0,
    )
    private data class PlyHeader(
        val isBinaryLe: Boolean,
        val vertexCount: Int,
        val faceCount: Int,
        val vertexProps: List<PlyProp>,
        val vertexStride: Int,
        val faceProps: List<FaceProp>,
        val faceFollowsVertex: Boolean,
        val payloadStart: Int,
    )

    private fun readUpTo(input: InputStream, buf: ByteArray, length: Int): Int {
        var off = 0
        while (off < length) {
            val r = input.read(buf, off, length - off)
            if (r <= 0) break
            off += r
        }
        return off
    }

    private fun readExact(input: InputStream, buf: ByteArray, length: Int): Boolean =
        readUpTo(input, buf, length) == length

    private fun skipExact(input: InputStream, bytesToSkip: Long): Boolean {
        var remaining = bytesToSkip
        val discard = ByteArray(min(remaining, 8192L).toInt().coerceAtLeast(1))
        while (remaining > 0L) {
            val skipped = input.skip(remaining)
            if (skipped > 0L) {
                remaining -= skipped
            } else {
                val r = input.read(discard, 0, min(remaining, discard.size.toLong()).toInt())
                if (r <= 0) return false
                remaining -= r.toLong()
            }
        }
        return true
    }

    private fun parsePlyHeader(ply: File): PlyHeader? {
        val probeLen = min(ply.length(), MAX_HEADER_PROBE_BYTES.toLong()).toInt()
        if (probeLen <= 0) return null
        val headerProbe = ByteArray(probeLen)
        val got = FileInputStream(ply).use { fis -> readUpTo(fis, headerProbe, probeLen) }
        if (got <= 0) return null
        val slice = if (got == probeLen) headerProbe else headerProbe.copyOf(got)
        return parsePlyHeader(slice)
    }

    private fun parsePlyHeader(data: ByteArray): PlyHeader? {
        val endMarker = "end_header".toByteArray(Charsets.US_ASCII)
        var headerEnd = -1
        var payloadStart = -1
        val limit = (data.size - endMarker.size).coerceAtMost(256 * 1024)
        var i = 0
        while (i <= limit) {
            if (i == 0 || data[i - 1] == '\n'.code.toByte()) {
                var matched = true
                for (j in endMarker.indices) {
                    if (data[i + j] != endMarker[j]) {
                        matched = false
                        break
                    }
                }
                if (matched) {
                    val after = i + endMarker.size
                    if (after == data.size) {
                        headerEnd = i; payloadStart = after; break
                    } else if (data[after] == '\n'.code.toByte()) {
                        headerEnd = i; payloadStart = after + 1; break
                    } else if (data[after] == '\r'.code.toByte() && after + 1 < data.size && data[after + 1] == '\n'.code.toByte()) {
                        headerEnd = i; payloadStart = after + 2; break
                    }
                }
            }
            i++
        }
        if (headerEnd < 0 || payloadStart < 0) return null
        val header = String(data, 0, headerEnd, Charsets.US_ASCII)
        val lines = header.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        val isBinaryLe = lines.any { it.startsWith("format binary_little_endian") }
        val isAscii = lines.any { it.startsWith("format ascii") }
        if (!isBinaryLe && !isAscii) return null

        var section = ""
        var vertexCount = 0
        var faceCount = 0
        val props = ArrayList<PlyProp>()
        val faceProps = ArrayList<FaceProp>()
        var stride = 0
        var elementIdx = 0
        var vertexElemIdx = -1
        var faceElemIdx = -1

        fun typeSize(t: String): Int = when (t) {
            "char", "uchar", "int8", "uint8" -> 1
            "short", "ushort", "int16", "uint16" -> 2
            "int", "uint", "int32", "uint32", "float", "float32" -> 4
            "double", "float64" -> 8
            else -> 0
        }

        for (line in lines) {
            if (line.startsWith("comment ")) continue
            if (line.startsWith("element ")) {
                val parts = line.split(Regex("\\s+"))
                section = parts.getOrNull(1).orEmpty()
                val cnt = parts.getOrNull(2)?.toIntOrNull() ?: 0
                if (section == "vertex") {
                    vertexCount = cnt
                    vertexElemIdx = elementIdx
                } else if (section == "face") {
                    faceCount = cnt
                    faceElemIdx = elementIdx
                }
                elementIdx++
            } else if (section == "vertex" && line.startsWith("property ")) {
                if (line.startsWith("property list")) return null
                val parts = line.split(Regex("\\s+"))
                if (parts.size >= 3) {
                    val sz = typeSize(parts[1])
                    if (sz <= 0) return null
                    props += PlyProp(parts[2], parts[1], stride, sz)
                    stride += sz
                }
            } else if (section == "face" && line.startsWith("property ")) {
                val parts = line.split(Regex("\\s+"))
                if (parts.size >= 5 && parts[1] == "list") {
                    val cntSz = typeSize(parts[2])
                    val itemSz = typeSize(parts[3])
                    if (cntSz <= 0 || itemSz <= 0) return null
                    faceProps += FaceProp(parts[4], isList = true, listCountSize = cntSz, listItemSize = itemSz)
                } else if (parts.size >= 3 && parts[1] != "list") {
                    val sz = typeSize(parts[1])
                    if (sz <= 0) return null
                    faceProps += FaceProp(parts[2], isList = false, scalarSize = sz)
                }
            }
        }
        val faceFollowsVertex = vertexElemIdx == 0 && faceElemIdx == 1
        return PlyHeader(isBinaryLe, vertexCount, faceCount, props, stride, faceProps, faceFollowsVertex, payloadStart)
    }

    private fun readPropFloat(bb: ByteBuffer, base: Int, p: PlyProp): Float = when (p.type) {
        "float", "float32" -> bb.getFloat(base + p.offset)
        "double", "float64" -> bb.getDouble(base + p.offset).toFloat()
        else -> 0f
    }

    private fun readPropColorByte(bb: ByteBuffer, data: ByteArray, base: Int, p: PlyProp?): Byte {
        if (p == null) return 0xD2.toByte()
        return when (p.type) {
            "uchar", "uint8", "char", "int8" -> data[base + p.offset]
            "float", "float32" -> (bb.getFloat(base + p.offset).coerceIn(0f, 1f) * 255f).toInt().toByte()
            else -> 0xD2.toByte()
        }
    }

    private fun readUnsignedCount(bb: ByteBuffer, data: ByteArray, offset: Int, size: Int): Int = when (size) {
        1 -> data[offset].toInt() and 0xFF
        2 -> bb.getShort(offset).toInt() and 0xFFFF
        4 -> bb.getInt(offset)
        else -> -1
    }

    private fun readIndex(bb: ByteBuffer, data: ByteArray, offset: Int, size: Int): Int = when (size) {
        1 -> data[offset].toInt() and 0xFF
        2 -> bb.getShort(offset).toInt() and 0xFFFF
        4 -> bb.getInt(offset)
        else -> -1
    }

    private fun sigmoid(x: Float): Float {
        val c = x.coerceIn(-20f, 20f)
        return (1.0 / (1.0 + exp(-c.toDouble()))).toFloat()
    }

    private fun safeExp(x: Float): Float = exp(x.coerceIn(-20f, 10f).toDouble()).toFloat()

    private fun packCell(x: Int, y: Int, z: Int): Long =
        ((x.toLong() and 0x1FFFFFL) shl 42) or ((y.toLong() and 0x1FFFFFL) shl 21) or (z.toLong() and 0x1FFFFFL)

    /** 2nd–98th percentile bounds so stray outlier points cannot inflate voxel sizing. */
    private fun computeRobustBounds(xyz: FloatArray, count: Int): Pair<FloatArray, FloatArray> {
        if (count <= 0) return floatArrayOf(0f, 0f, 0f) to floatArrayOf(0f, 0f, 0f)
        val step = (count / 8192).coerceAtLeast(1)
        val m = (count + step - 1) / step
        val xs = FloatArray(m)
        val ys = FloatArray(m)
        val zs = FloatArray(m)
        var k = 0
        var i = 0
        while (i < count && k < m) {
            xs[k] = xyz[i * 3]; ys[k] = xyz[i * 3 + 1]; zs[k] = xyz[i * 3 + 2]
            k++; i += step
        }
        xs.sort(0, k); ys.sort(0, k); zs.sort(0, k)
        val lo = (k * 0.02).toInt().coerceIn(0, k - 1)
        val hi = (k * 0.98).toInt().coerceIn(lo, k - 1)
        return floatArrayOf(xs[lo], ys[lo], zs[lo]) to floatArrayOf(xs[hi], ys[hi], zs[hi])
    }

    private fun sanitizeStem(raw: String): String =
        raw.replace(Regex("[^A-Za-z0-9._-]"), "_").trim('_').ifEmpty { "scan" }.take(64)
}
