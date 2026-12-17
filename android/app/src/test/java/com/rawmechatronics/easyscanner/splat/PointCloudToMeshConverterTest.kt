package com.rawmechatronics.easyscanner.splat

import com.rawmechatronics.easyscanner.SplatExporter
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

class PointCloudToMeshConverterTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun directTriangleMeshPlyConvertsCleanlyToBinaryStl() {
        val ply = File(tmp.root, "tri.ply")
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex 3
            property float x
            property float y
            property float z
            element face 1
            property list uchar int vertex_indices
            end_header
        """.trimIndent() + "\n"
        val hdrBytes = header.toByteArray(Charsets.US_ASCII)
        val payload = ByteBuffer.allocate(3 * 12 + 1 + 12).order(ByteOrder.LITTLE_ENDIAN)
        payload.putFloat(0f).putFloat(0f).putFloat(0f)
        payload.putFloat(10f).putFloat(0f).putFloat(0f)
        payload.putFloat(0f).putFloat(10f).putFloat(0f)
        payload.put(3.toByte()).putInt(0).putInt(1).putInt(2)
        ply.writeBytes(hdrBytes + payload.array())

        val outStl = File(tmp.root, "tri.stl")
        val res = PointCloudToMeshConverter.tryConvertTriangleMeshPlyToStl(ply, outStl)
        assertNotNull(res)
        assertEquals(1, res!!.triangles)
        assertTrue(res.directMeshCopy)
        assertEquals(84L + 50L, outStl.length())
    }

    @Test
    fun pcaNormalEstimationFindsPlaneNormal() {
        val n = 64
        val xyz = FloatArray(n * 3)
        var k = 0
        for (ix in 0 until 8) {
            for (iy in 0 until 8) {
                xyz[k * 3] = (ix - 3.5f) * 0.01f
                xyz[k * 3 + 1] = (iy - 3.5f) * 0.01f
                xyz[k * 3 + 2] = 0.05f
                k++
            }
        }
        val cloud = PointCloudToMeshConverter.OrientedCloud(
            xyzM = xyz,
            nxyz = FloatArray(n * 3),
            rgb = ByteArray(n * 3),
            count = n,
            inputCount = n,
            hasNormals = false,
        )
        val oriented = PointCloudToMeshConverter.estimateNormalsPca(cloud)
        assertTrue(oriented.hasNormals)
        var aligned = 0
        for (i in 0 until n) {
            if (abs(oriented.nxyz[i * 3 + 2]) > 0.95f) aligned++
        }
        assertTrue("Expected most plane normals along +/-Z, got $aligned/$n", aligned >= n - 4)
    }

    @Test
    fun gaussianSplatShortestAxisNormalMatchesThinAxis() {
        // Identity rotation, thin along Z (s2 smallest) -> normal should be (0, 0, 1).
        val n = PointCloudToMeshConverter.shortestAxisNormal(1f, 0f, 0f, 0f, 0.05f, 0.04f, 0.002f)
        assertEquals(0f, n[0], 1e-4f)
        assertEquals(0f, n[1], 1e-4f)
        assertEquals(1f, n[2], 1e-4f)
    }

    @Test
    fun quadAndMultiAttributeFaceMeshPlyStreamsAllTrianglesToStl() {
        val ply = File(tmp.root, "quads.ply")
        val header = """
            ply
            format binary_little_endian 1.0
            comment note about end_header inside comment must be ignored
            element vertex 6
            property float x
            property float y
            property float z
            element face 2
            property int material_id
            property list uchar int vertex_indices
            property list uchar float texcoord
            property uchar red
            property uchar green
            property uchar blue
            end_header
        """.trimIndent() + "\n"

        val baos = ByteArrayOutputStream()
        baos.write(header.toByteArray(Charsets.US_ASCII))
        val vb = ByteBuffer.allocate(6 * 12).order(ByteOrder.LITTLE_ENDIAN)
        vb.putFloat(0f).putFloat(0f).putFloat(0f)
        vb.putFloat(10f).putFloat(0f).putFloat(0f)
        vb.putFloat(10f).putFloat(10f).putFloat(0f)
        vb.putFloat(0f).putFloat(10f).putFloat(0f)
        vb.putFloat(20f).putFloat(0f).putFloat(0f)
        vb.putFloat(20f).putFloat(10f).putFloat(0f)
        baos.write(vb.array())

        // 2 quads -> 4 triangles total (would previously truncate at faceCount * 3 = 2 triangles
        // and mis-parse due to scalar/list properties around vertex_indices).
        val fb = ByteBuffer.allocate(2 * (4 + 1 + 16 + 1 + 8 + 3)).order(ByteOrder.LITTLE_ENDIAN)
        // Face 0: quad (0, 1, 2, 3)
        fb.putInt(7)
        fb.put(4.toByte()).putInt(0).putInt(1).putInt(2).putInt(3)
        fb.put(2.toByte()).putFloat(0.25f).putFloat(0.75f)
        fb.put(200.toByte()).put(100.toByte()).put(50.toByte())
        // Face 1: quad (1, 4, 5, 2)
        fb.putInt(9)
        fb.put(4.toByte()).putInt(1).putInt(4).putInt(5).putInt(2)
        fb.put(2.toByte()).putFloat(0.5f).putFloat(0.5f)
        fb.put(10.toByte()).put(20.toByte()).put(30.toByte())
        baos.write(fb.array())
        ply.writeBytes(baos.toByteArray())

        val outStl = File(tmp.root, "quads.stl")
        val res = PointCloudToMeshConverter.tryConvertTriangleMeshPlyToStl(ply, outStl)
        assertNotNull(res)
        assertEquals(4, res!!.triangles)
        assertTrue(res.directMeshCopy)
        assertEquals(84L + 4L * 50L, outStl.length())
        val stlBytes = outStl.readBytes()
        val patchedCount = ByteBuffer.wrap(stlBytes, 80, 4).order(ByteOrder.LITTLE_ENDIAN).int
        assertEquals(4, patchedCount)
    }

    @Test
    fun parsePointCloudPlyKeepsNormalsAbove80PercentThreshold() {
        fun writeOrientedPly(file: File, total: Int, validNormals: Int) {
            val header = """
                ply
                format binary_little_endian 1.0
                element vertex $total
                property float x
                property float y
                property float z
                property float nx
                property float ny
                property float nz
                property uchar red
                property uchar green
                property uchar blue
                end_header
            """.trimIndent() + "\n"
            val bb = ByteBuffer.allocate(total * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until total) {
                bb.putFloat(i * 0.01f).putFloat((i % 5) * 0.01f).putFloat(0.05f)
                if (i < validNormals) {
                    bb.putFloat(0f).putFloat(0f).putFloat(1f)
                } else {
                    bb.putFloat(0f).putFloat(0f).putFloat(0f)
                }
                bb.put(120.toByte()).put(130.toByte()).put(140.toByte())
            }
            file.writeBytes(header.toByteArray(Charsets.US_ASCII) + bb.array())
        }

        // 49/50 = 98% valid -> keep hasNormals = true and reject only the 1 degenerate point.
        val mostlyValid = File(tmp.root, "mostly_valid.ply")
        writeOrientedPly(mostlyValid, total = 50, validNormals = 49)
        val cloudOk = PointCloudToMeshConverter.parsePointCloudPly(mostlyValid, filterFloaters = false)
        assertTrue("Expected hasNormals=true with 49/50 valid normals", cloudOk.hasNormals)
        assertEquals(49, cloudOk.count)
        for (i in 0 until cloudOk.count) {
            assertEquals(1f, cloudOk.nxyz[i * 3 + 2], 1e-4f)
        }

        // 10/50 = 20% valid (< 80%) -> fall back to PCA without dropping points.
        val mostlyInvalid = File(tmp.root, "mostly_invalid.ply")
        writeOrientedPly(mostlyInvalid, total = 50, validNormals = 10)
        val cloudFallback = PointCloudToMeshConverter.parsePointCloudPly(mostlyInvalid, filterFloaters = false)
        assertFalse("Expected hasNormals=false with only 10/50 valid normals", cloudFallback.hasNormals)
        assertEquals(50, cloudFallback.count)
    }

    @Test
    fun pcaNormalEstimationOrientsBoxUndersideDownwardAndTopUpward() {
        val pts = ArrayList<FloatArray>()
        val h = 0.05f
        val grid = 9
        for (a in 0 until grid) {
            val u = -h + 2f * h * a / (grid - 1)
            for (b in 0 until grid) {
                val v = -h + 2f * h * b / (grid - 1)
                pts.add(floatArrayOf(u, v, h))   // top (+Z)
                pts.add(floatArrayOf(u, v, -h))  // underside (-Z)
                pts.add(floatArrayOf(h, u, v))   // +X
                pts.add(floatArrayOf(-h, u, v))  // -X
                pts.add(floatArrayOf(u, h, v))   // +Y
                pts.add(floatArrayOf(u, -h, v))  // -Y
            }
        }
        val n = pts.size
        val xyz = FloatArray(n * 3)
        for (i in 0 until n) {
            xyz[i * 3] = pts[i][0]; xyz[i * 3 + 1] = pts[i][1]; xyz[i * 3 + 2] = pts[i][2]
        }
        val cloud = PointCloudToMeshConverter.OrientedCloud(
            xyzM = xyz,
            nxyz = FloatArray(n * 3),
            rgb = ByteArray(n * 3),
            count = n,
            inputCount = n,
            hasNormals = false,
        )
        val oriented = PointCloudToMeshConverter.estimateNormalsPca(cloud)
        assertTrue(oriented.hasNormals)
        var topChecked = 0; var topOutward = 0
        var bottomChecked = 0; var bottomOutward = 0
        for (i in 0 until n) {
            val px = oriented.xyzM[i * 3]
            val py = oriented.xyzM[i * 3 + 1]
            val pz = oriented.xyzM[i * 3 + 2]
            val nz = oriented.nxyz[i * 3 + 2]
            if (abs(px) < 0.03f && abs(py) < 0.03f && pz > 0.049f) {
                topChecked++
                if (nz > 0.9f) topOutward++
            } else if (abs(px) < 0.03f && abs(py) < 0.03f && pz < -0.049f) {
                bottomChecked++
                if (nz < -0.9f) bottomOutward++
            }
        }
        assertTrue("Expected interior top points, got $topChecked", topChecked >= 9)
        assertTrue("Expected interior underside points, got $bottomChecked", bottomChecked >= 9)
        assertEquals("Top face normals must point +Z outward", topChecked, topOutward)
        assertEquals("Underside face normals must point -Z outward (not flipped +Z)", bottomChecked, bottomOutward)
    }

    @Test
    fun splatExporter27BytePlyAndMeshConverterRoundTripDetPlusOne() {
        val ply = File(tmp.root, "oriented_27b.ply")
        val splat = File(tmp.root, "oriented_27b.splat")
        // 36 distinct Z-up points including negative coords < -512 * 3 mm to exercise voxel hash masking.
        val pts = ArrayList<FloatArray>()
        val rgbs = ArrayList<IntArray>()
        for (i in 0 until 36) {
            val x = -2000f + i * 20f
            val y = -1800f + (i % 6) * 35f
            val z = -1900f + (i / 6) * 40f
            pts.add(floatArrayOf(x, y, z))
            rgbs.add(intArrayOf(10 + i * 3, 20 + i * 2, 30 + i))
        }
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex ${pts.size}
            property float x
            property float y
            property float z
            property float nx
            property float ny
            property float nz
            property uchar red
            property uchar green
            property uchar blue
            end_header
        """.trimIndent() + "\n"
        val vb = ByteBuffer.allocate(pts.size * 27).order(ByteOrder.LITTLE_ENDIAN)
        for (i in pts.indices) {
            val p = pts[i]; val c = rgbs[i]
            vb.putFloat(p[0]).putFloat(p[1]).putFloat(p[2])
            vb.putFloat(0f).putFloat(0f).putFloat(1f)
            vb.put(c[0].toByte()).put(c[1].toByte()).put(c[2].toByte())
        }
        ply.writeBytes(header.toByteArray(Charsets.US_ASCII) + vb.array())

        val exported = SplatExporter.convert(ply, splat, voxelMm = 3f)
        assertEquals(pts.size, exported)
        assertEquals(pts.size * 32L, splat.length())

        val minX = pts.minOf { it[0] }; val maxX = pts.maxOf { it[0] }
        val minY = pts.minOf { it[1] }; val maxY = pts.maxOf { it[1] }
        val minZ = pts.minOf { it[2] }; val maxZ = pts.maxOf { it[2] }
        val cx = (minX + maxX) * 0.5f; val cy = (minY + maxY) * 0.5f; val cz = (minZ + maxZ) * 0.5f

        val sb = ByteBuffer.wrap(splat.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        for (i in pts.indices) {
            val o = i * 32
            // Right-handed det=+1 Z-up -> COLMAP Y-down: (x - cx, -(z - cz), +(y - cy))
            assertEquals(pts[i][0] - cx, sb.getFloat(o), 1e-3f)
            assertEquals(-(pts[i][2] - cz), sb.getFloat(o + 4), 1e-3f)
            assertEquals(pts[i][1] - cy, sb.getFloat(o + 8), 1e-3f)
            // Exact RGB from 27-byte stride
            assertEquals(rgbs[i][0], sb.get(o + 24).toInt() and 0xFF)
            assertEquals(rgbs[i][1], sb.get(o + 25).toInt() and 0xFF)
            assertEquals(rgbs[i][2], sb.get(o + 26).toInt() and 0xFF)
            // Identity quaternion (w=1, x=0, y=0, z=0) -> (255, 128, 128, 128)
            assertEquals(255, sb.get(o + 28).toInt() and 0xFF)
            assertEquals(128, sb.get(o + 29).toInt() and 0xFF)
            assertEquals(128, sb.get(o + 30).toInt() and 0xFF)
            assertEquals(128, sb.get(o + 31).toInt() and 0xFF)
        }

        // Round-trip back to Z-up via PointCloudToMeshConverter.parseSplatCloud: must match original (x-cx, y-cy, z-cz) in metres!
        val back = PointCloudToMeshConverter.parseSplatCloud(splat, filterFloaters = false)
        assertEquals(pts.size, back.count)
        for (i in pts.indices) {
            assertEquals((pts[i][0] - cx) * 0.001f, back.xyzM[i * 3], 1e-4f)
            assertEquals((pts[i][1] - cy) * 0.001f, back.xyzM[i * 3 + 1], 1e-4f)
            assertEquals((pts[i][2] - cz) * 0.001f, back.xyzM[i * 3 + 2], 1e-4f)
        }
    }

    @Test
    fun parseGaussianSplatPlyPreservesZUpWithout90DegRotation() {
        val ply = File(tmp.root, "zup_gaussians.ply")
        val n = 20
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex $n
            property float x
            property float y
            property float z
            property float opacity
            end_header
        """.trimIndent() + "\n"
        // Tall vertical pillar along +Z (x in [-0.01,0.01], y in [-0.01,0.01], z in [0.0, 0.20]).
        val bb = ByteBuffer.allocate(n * 16).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until n) {
            val x = if (i % 2 == 0) -0.01f else 0.01f
            val y = if ((i / 2) % 2 == 0) -0.01f else 0.01f
            val z = i * 0.01f
            bb.putFloat(x).putFloat(y).putFloat(z).putFloat(2.0f)
        }
        ply.writeBytes(header.toByteArray(Charsets.US_ASCII) + bb.array())

        val parsed = PointCloudToMeshConverter.parseGaussianSplatPly(ply, filterFloaters = false)
        assertEquals(n, parsed.count)
        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until parsed.count) {
            minX = minOf(minX, parsed.xyzM[i * 3]); maxX = maxOf(maxX, parsed.xyzM[i * 3])
            minY = minOf(minY, parsed.xyzM[i * 3 + 1]); maxY = maxOf(maxY, parsed.xyzM[i * 3 + 1])
            minZ = minOf(minZ, parsed.xyzM[i * 3 + 2]); maxZ = maxOf(maxZ, parsed.xyzM[i * 3 + 2])
        }
        // Tall axis must remain Z (~0.19 m), NOT rotated into Y!
        assertTrue("Expected Z span ~0.19 m, got ${maxZ - minZ}", (maxZ - minZ) > 0.15f)
        assertTrue("Expected Y span ~0.02 m, got ${maxY - minY}", (maxY - minY) < 0.05f)
        assertTrue("Expected X span ~0.02 m, got ${maxX - minX}", (maxX - minX) < 0.05f)
    }

    @Test
    fun defaultOptionsUseHighPresetDepth11AndQuadraticDegree2() {
        val opts = PointCloudToMeshConverter.Options()
        assertEquals(PointCloudToMeshConverter.DetailPreset.HIGH, opts.detail)
        assertEquals(11, opts.detail.poissonMaxDepth)
        assertEquals(0.25f, opts.detail.minVoxelMm, 1e-5f)
        assertEquals(1024, opts.detail.targetVoxelsAcross)
        assertEquals(2, opts.degree)

        val ultra = PointCloudToMeshConverter.DetailPreset.ULTRA
        assertEquals(12, ultra.poissonMaxDepth)
        assertEquals(0.15f, ultra.minVoxelMm, 1e-5f)
        assertEquals(1536, ultra.targetVoxelsAcross)
    }

    @Test
    fun removeSpatialFloatersChecks27CellNeighborhoodPreservingThinEdges() {
        val pts = ArrayList<FloatArray>()
        // Dense 8x8 surface patch inside x in [0.0005, 0.0028], y in [0.0005, 0.0028], z = 0
        // (cell = max(span/64, 0.003) -> 0.003 m, so this entire patch lives in cell (0, 0, 0)).
        for (ix in 0 until 8) {
            for (iy in 0 until 8) {
                pts.add(floatArrayOf(0.0005f + ix * 0.0003f, 0.0005f + iy * 0.0003f, 0f))
            }
        }
        // Valid thin-edge point landing ALONE in adjacent cell (1, 0, 0) right across the 3mm boundary!
        // Single-cell singleton check dropped this; 27-cell neighborhood must KEEP it.
        val thinEdgePt = floatArrayOf(0.0034f, 0.0015f, 0f)
        pts.add(thinEdgePt)
        // Isolated floating speck far away (0 neighbors in 3x3x3) -> MUST be dropped.
        val isolatedSpeck = floatArrayOf(0.040f, 0.040f, 0.040f)
        pts.add(isolatedSpeck)
        // Isolated 2-point noise doublet far away (only 1 neighbor in 3x3x3 < 2) -> MUST be dropped.
        val doubletA = floatArrayOf(-0.040f, -0.040f, -0.040f)
        val doubletB = floatArrayOf(-0.0405f, -0.040f, -0.040f)
        pts.add(doubletA)
        pts.add(doubletB)

        val n = pts.size
        val xyz = FloatArray(n * 3)
        for (i in 0 until n) {
            xyz[i * 3] = pts[i][0]; xyz[i * 3 + 1] = pts[i][1]; xyz[i * 3 + 2] = pts[i][2]
        }
        val cloud = PointCloudToMeshConverter.OrientedCloud(
            xyzM = xyz,
            nxyz = FloatArray(0),
            rgb = ByteArray(n * 3),
            count = n,
            inputCount = n,
            hasNormals = false,
        )
        val cleaned = PointCloudToMeshConverter.removeSpatialFloaters(cloud)
        assertEquals("Expected 64 surface + 1 thin edge kept, 3 floaters dropped", 65, cleaned.count)

        fun containsPoint(target: FloatArray): Boolean {
            for (i in 0 until cleaned.count) {
                val dx = abs(cleaned.xyzM[i * 3] - target[0])
                val dy = abs(cleaned.xyzM[i * 3 + 1] - target[1])
                val dz = abs(cleaned.xyzM[i * 3 + 2] - target[2])
                if (dx < 1e-5f && dy < 1e-5f && dz < 1e-5f) return true
            }
            return false
        }
        assertTrue("Thin-edge boundary point must be preserved by 27-cell check", containsPoint(thinEdgePt))
        assertFalse("Isolated speck must be dropped", containsPoint(isolatedSpeck))
        assertFalse("Isolated doublet must be dropped", containsPoint(doubletA))
    }

    @Test
    fun streamingMultiChunkBinaryAndAsciiPlyParseWithoutLoss() {
        // 5000 vertices x 27 bytes = 135 KB -> spans multiple 64 KB BufferedInputStream chunks.
        val binPly = File(tmp.root, "multi_chunk_bin.ply")
        val n = 5000
        val binHeader = """
            ply
            format binary_little_endian 1.0
            element vertex $n
            property float x
            property float y
            property float z
            property float nx
            property float ny
            property float nz
            property uchar red
            property uchar green
            property uchar blue
            end_header
        """.trimIndent() + "\n"
        val bb = ByteBuffer.allocate(n * 27).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until n) {
            bb.putFloat((i % 100) * 0.001f).putFloat((i / 100) * 0.001f).putFloat(0.02f)
            bb.putFloat(0f).putFloat(0f).putFloat(1f)
            bb.put(80.toByte()).put(160.toByte()).put(240.toByte())
        }
        binPly.writeBytes(binHeader.toByteArray(Charsets.US_ASCII) + bb.array())

        val binCloud = PointCloudToMeshConverter.parsePointCloudPly(binPly, filterFloaters = false)
        assertEquals(n, binCloud.count)
        assertTrue(binCloud.hasNormals)
        assertEquals(1f, binCloud.nxyz[(n - 1) * 3 + 2], 1e-4f)

        // ASCII PLY streamed line-by-line via BufferedReader.
        val asciiPly = File(tmp.root, "stream_ascii.ply")
        val sb = StringBuilder()
        sb.append("ply\nformat ascii 1.0\nelement vertex 40\n")
        sb.append("property float x\nproperty float y\nproperty float z\n")
        sb.append("property float nx\nproperty float ny\nproperty float nz\n")
        sb.append("property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for (i in 0 until 40) {
            sb.append("${(i % 8) * 0.01f} ${(i / 8) * 0.01f} 0.05 0 0 1 10 20 30\n")
        }
        asciiPly.writeText(sb.toString(), Charsets.US_ASCII)
        val asciiCloud = PointCloudToMeshConverter.parsePointCloudPly(asciiPly, filterFloaters = false)
        assertEquals(40, asciiCloud.count)
        assertTrue(asciiCloud.hasNormals)
    }

    @Test
    fun parseGaussianSplatPlyFiltersOpacityBeforeCappingAndUniformlyCapsOverflow() {
        // 1) 1500 transparent background Gaussians + 400 solid opaque Gaussians, maxSurfels = 500:
        // Filtering opacity BEFORE capping must keep ALL 400 solid Gaussians (no pre-stride loss!).
        val ply = File(tmp.root, "opacity_before_cap.ply")
        val lowCount = 1500
        val highCount = 400
        val total = lowCount + highCount
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex $total
            property float x
            property float y
            property float z
            property float opacity
            end_header
        """.trimIndent() + "\n"
        val bb = ByteBuffer.allocate(total * 16).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until lowCount) {
            bb.putFloat((i % 20) * 0.005f).putFloat(((i / 20) % 20) * 0.005f).putFloat(0.01f).putFloat(-6.0f)
        }
        for (i in 0 until highCount) {
            bb.putFloat((i % 20) * 0.005f).putFloat((i / 20) * 0.005f).putFloat(0.05f).putFloat(3.0f)
        }
        ply.writeBytes(header.toByteArray(Charsets.US_ASCII) + bb.array())

        val filtered = PointCloudToMeshConverter.parseGaussianSplatPly(ply, filterFloaters = true, maxSurfels = 500)
        assertEquals("All 400 opaque Gaussians must survive without pre-striding", highCount, filtered.count)

        // 2) 1000 opaque Gaussians sorted by Z with maxSurfels = 250 -> exact cap with full Z coverage.
        val overPly = File(tmp.root, "over_cap_sorted.ply")
        val overN = 1000
        val overHdr = """
            ply
            format binary_little_endian 1.0
            element vertex $overN
            property float x
            property float y
            property float z
            property float opacity
            end_header
        """.trimIndent() + "\n"
        val obb = ByteBuffer.allocate(overN * 16).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until overN) {
            obb.putFloat((i % 10) * 0.002f).putFloat(((i / 10) % 10) * 0.002f).putFloat(i * 0.0002f).putFloat(3.0f)
        }
        overPly.writeBytes(overHdr.toByteArray(Charsets.US_ASCII) + obb.array())

        val capped = PointCloudToMeshConverter.parseGaussianSplatPly(overPly, filterFloaters = false, maxSurfels = 250)
        assertEquals(250, capped.count)
        var minZ = Float.POSITIVE_INFINITY; var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until capped.count) {
            minZ = minOf(minZ, capped.xyzM[i * 3 + 2])
            maxZ = maxOf(maxZ, capped.xyzM[i * 3 + 2])
        }
        assertTrue("Reservoir cap must span full sorted Z range (~0.20 m), got ${maxZ - minZ}", (maxZ - minZ) > 0.16f)
    }
}
