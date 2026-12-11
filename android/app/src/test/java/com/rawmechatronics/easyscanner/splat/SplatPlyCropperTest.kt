package com.rawmechatronics.easyscanner.splat

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder

class SplatPlyCropperTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun cropSplatKeepsExactBytesInsideBoxAndSupportsInvert() {
        val src = File(tmp.root, "scene.splat")
        val pts = arrayOf(
            floatArrayOf(0f, 0f, 0f),     // inside
            floatArrayOf(0.4f, -0.3f, 0.2f), // inside
            floatArrayOf(2.0f, 0f, 0f),   // outside
            floatArrayOf(0f, -2.0f, 0f),  // outside
        )
        val raw = ByteBuffer.allocate(pts.size * 32).order(ByteOrder.LITTLE_ENDIAN)
        pts.forEachIndexed { idx, p ->
            raw.putFloat(p[0]); raw.putFloat(p[1]); raw.putFloat(p[2])
            raw.putFloat(0.05f); raw.putFloat(0.05f); raw.putFloat(0.05f)
            raw.put((10 + idx).toByte()); raw.put((20 + idx).toByte()); raw.put((30 + idx).toByte()); raw.put(0xFF.toByte())
            raw.put(128.toByte()); raw.put(128.toByte()); raw.put(128.toByte()); raw.put(0xFF.toByte())
        }
        src.writeBytes(raw.array())

        val box = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = 0.0, hx = 0.5, hy = 0.5, hz = 0.5)
        val outInside = File(tmp.root, "inside.splat")
        val resIn = SplatPlyCropper.crop(src, outInside, box)
        assertEquals(4, resIn.originalCount)
        assertEquals(2, resIn.keptCount)
        assertEquals(64L, outInside.length())
        val outBytes = outInside.readBytes()
        assertEquals(10.toByte(), outBytes[24]) // exact R byte of point 0
        assertEquals(11.toByte(), outBytes[32 + 24]) // exact R byte of point 1

        // Inverted box ("Delete Inside") keeps the 2 outer points
        val outOutside = File(tmp.root, "outside.splat")
        val resOut = SplatPlyCropper.crop(src, outOutside, box.copy(invert = true))
        assertEquals(2, resOut.keptCount)
        val outsideBytes = outOutside.readBytes()
        assertEquals(12.toByte(), outsideBytes[24])
        assertEquals(13.toByte(), outsideBytes[32 + 24])
    }

    @Test
    fun cropBinaryPlyWithPreviewTransformAndFaceRemapping() {
        val src = File(tmp.root, "mesh.ply")
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex 4
            property float x
            property float y
            property float z
            property uchar red
            property uchar green
            property uchar blue
            element face 2
            property list uchar int vertex_indices
            end_header
        """.trimIndent() + "\n"

        // 4 vertices: v0, v1, v2 near (10, 20, 30), v3 far away at (100, 20, 30)
        val baos = ByteArrayOutputStream()
        baos.write(header.toByteArray(Charsets.US_ASCII))
        val vb = ByteBuffer.allocate(4 * 15).order(ByteOrder.LITTLE_ENDIAN)
        fun addV(x: Float, y: Float, z: Float, r: Int) {
            vb.putFloat(x); vb.putFloat(y); vb.putFloat(z)
            vb.put(r.toByte()); vb.put(100.toByte()); vb.put(50.toByte())
        }
        addV(10f, 20f, 30f, 1)
        addV(11f, 20f, 30f, 2)
        addV(10f, 21f, 30f, 3)
        addV(100f, 20f, 30f, 4) // outside!
        baos.write(vb.array())

        // 2 faces: (0,1,2) stays; (1,2,3) dropped because v3 is removed!
        val fb = ByteBuffer.allocate(2 * 13).order(ByteOrder.LITTLE_ENDIAN)
        fb.put(3.toByte()); fb.putInt(0); fb.putInt(1); fb.putInt(2)
        fb.put(3.toByte()); fb.putInt(1); fb.putInt(2); fb.putInt(3)
        baos.write(fb.array())
        src.writeBytes(baos.toByteArray())

        // Simulate SplatViewerActivity's PreviewTransform: off=(10, 20, 30), swapFlipYz=true
        val transform = SplatPlyCropper.PreviewTransform(10.0, 20.0, 30.0, swapFlipYz = true)
        val box = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = 0.0, hx = 5.0, hy = 5.0, hz = 5.0)
        val out = File(tmp.root, "mesh-cropped.ply")
        val res = SplatPlyCropper.crop(src, out, box, transform)
        assertEquals(4, res.originalCount)
        assertEquals(3, res.keptCount)
        assertEquals(2, res.originalFaces)
        assertEquals(1, res.keptFaces)

        val outText = String(out.readBytes(), Charsets.ISO_8859_1)
        assertTrue(outText.contains("element vertex 3\n"))
        assertTrue(outText.contains("element face 1\n"))
    }

    @Test
    fun cropAsciiPlyAndRotatedOrientedBox() {
        val src = File(tmp.root, "cloud.ply")
        src.writeText(
            """
            ply
            format ascii 1.0
            element vertex 3
            property float x
            property float y
            property float z
            end_header
            0.0 0.0 0.0
            0.8 0.8 0.0
            0.8 -0.8 0.0
            """.trimIndent() + "\n"
        )
        // Rotate box +45 deg around Z so long X axis (hx=1.3, hy=0.2) aligns with y = +x!
        val obb = SplatPlyCropper.CropBox(
            cx = 0.0, cy = 0.0, cz = 0.0,
            hx = 1.3, hy = 0.2, hz = 0.5,
            rzDeg = 45.0,
        )
        val out = File(tmp.root, "obb.ply")
        val res = SplatPlyCropper.crop(src, out, obb)
        assertEquals(3, res.originalCount)
        assertEquals(2, res.keptCount) // (0,0,0) and (0.8, 0.8, 0) are inside; (0.8, -0.8, 0) is outside!
        val lines = out.readLines()
        assertTrue(lines.contains("0.0 0.0 0.0"))
        assertTrue(lines.contains("0.8 0.8 0.0"))
        assertTrue(!lines.contains("0.8 -0.8 0.0"))
    }

    @Test
    fun previewTransformUsesRightHandedDetPlusOneAxisMapping() {
        // Right-handed det = +1 mapping: (x, y, z) -> (x - offX, -(z - offZ), +(y - offY)).
        val transform = SplatPlyCropper.PreviewTransform(10.0, 20.0, 30.0, swapFlipYz = true)
        val posZViewerBox = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = 2.0, hx = 0.5, hy = 0.5, hz = 0.5)
        val negZViewerBox = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = -2.0, hx = 0.5, hy = 0.5, hz = 0.5)
        // Raw (10, 22, 30) has y - offY = +2 -> viewer (0, 0, +2).
        assertTrue(transform.keepRawPoint(posZViewerBox, 10.0, 22.0, 30.0))
        assertTrue(!transform.keepRawPoint(negZViewerBox, 10.0, 22.0, 30.0))

        // Raw (10, 20, 32) has -(z - offZ) = -2 -> viewer (0, -2, 0).
        val negYViewerBox = SplatPlyCropper.CropBox(cx = 0.0, cy = -2.0, cz = 0.0, hx = 0.5, hy = 0.5, hz = 0.5)
        assertTrue(transform.keepRawPoint(negYViewerBox, 10.0, 20.0, 32.0))
    }

    @Test
    fun pocketSplatRubTransformMapsDirectAndPointCloudCoords() {
        // Direct RDF .ply/.splat loaded by PocketSplat (RDF -> RUB: (x, -y, -z)).
        val direct = SplatPlyCropper.PreviewTransform.POCKET_SPLAT_RUB
        val directBox = SplatPlyCropper.CropBox(cx = 1.0, cy = -2.0, cz = -3.0, hx = 0.25, hy = 0.25, hz = 0.25)
        assertTrue(direct.keepRawPoint(directBox, 1.0, 2.0, 3.0))
        assertTrue(!direct.keepRawPoint(directBox, 1.0, -2.0, 3.0))

        // Plain Z-up point-cloud .ply -> preview .splat -> PocketSplat RUB:
        // (x, y, z) -> (x - offX, +(z - offZ), -(y - offY)).
        val cloud = SplatPlyCropper.PreviewTransform(10.0, 20.0, 30.0, swapFlipYz = true, flipRub = true)
        val uprightBox = SplatPlyCropper.CropBox(cx = 1.0, cy = 4.0, cz = -2.0, hx = 0.25, hy = 0.25, hz = 0.25)
        assertTrue(cloud.keepRawPoint(uprightBox, 11.0, 22.0, 34.0))
        assertTrue(!cloud.keepRawPoint(uprightBox, 11.0, 18.0, 34.0))
    }

    @Test
    fun inPlaceCropPreservesOriginalOnEmptySelectionAndReplacesAtomically() {
        val file = File(tmp.root, "inplace.splat")
        val raw = ByteBuffer.allocate(2 * 32).order(ByteOrder.LITTLE_ENDIAN)
        fun putSplat(x: Float, r: Int) {
            raw.putFloat(x).putFloat(0f).putFloat(0f)
            raw.putFloat(0.05f).putFloat(0.05f).putFloat(0.05f)
            raw.put(r.toByte()).put(50.toByte()).put(60.toByte()).put(0xFF.toByte())
            raw.put(0xFF.toByte()).put(128.toByte()).put(128.toByte()).put(128.toByte())
        }
        putSplat(0f, 11)
        putSplat(5f, 22)
        val originalBytes = raw.array()
        file.writeBytes(originalBytes)

        // Empty crop box must fail without deleting or modifying original file.
        val emptyBox = SplatPlyCropper.CropBox(cx = 100.0, cy = 0.0, cz = 0.0, hx = 0.1, hy = 0.1, hz = 0.1)
        var threw = false
        try {
            SplatPlyCropper.crop(file, file, emptyBox)
        } catch (_: IllegalStateException) {
            threw = true
        }
        assertTrue("Expected empty crop to throw", threw)
        assertTrue("Original file must still exist", file.isFile)
        assertEquals(64L, file.length())

        // Valid in-place crop replaces file atomically via POSIX rename without prior delete.
        val keepFirstBox = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = 0.0, hx = 1.0, hy = 1.0, hz = 1.0)
        val res = SplatPlyCropper.crop(file, file, keepFirstBox)
        assertEquals(2, res.originalCount)
        assertEquals(1, res.keptCount)
        assertEquals(32L, file.length())
        assertEquals(11.toByte(), file.readBytes()[24])
    }

    @Test
    fun cropBinaryPlyIgnoresEndHeaderInCommentAndPreserves27ByteRecords() {
        val src = File(tmp.root, "oriented.ply")
        val header = """
            ply
            format binary_little_endian 1.0
            comment this comment mentions end_header before the real header ends
            element vertex 2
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
        val vb = ByteBuffer.allocate(2 * 27).order(ByteOrder.LITTLE_ENDIAN)
        // Kept vertex: raw (10, 22, 30) -> viewer (0, 0, +2)
        vb.putFloat(10f).putFloat(22f).putFloat(30f).putFloat(0f).putFloat(1f).putFloat(0f)
        vb.put(77.toByte()).put(88.toByte()).put(99.toByte())
        // Dropped vertex: raw (10, 18, 30) -> viewer (0, 0, -2)
        vb.putFloat(10f).putFloat(18f).putFloat(30f).putFloat(0f).putFloat(-1f).putFloat(0f)
        vb.put(11.toByte()).put(22.toByte()).put(33.toByte())
        src.writeBytes(header.toByteArray(Charsets.US_ASCII) + vb.array())

        val transform = SplatPlyCropper.PreviewTransform(10.0, 20.0, 30.0, swapFlipYz = true)
        val box = SplatPlyCropper.CropBox(cx = 0.0, cy = 0.0, cz = 2.0, hx = 0.5, hy = 0.5, hz = 0.5)
        val out = File(tmp.root, "oriented-cropped.ply")
        val res = SplatPlyCropper.crop(src, out, box, transform)
        assertEquals(2, res.originalCount)
        assertEquals(1, res.keptCount)
        val outBytes = out.readBytes()
        val marker = "\nend_header\n".toByteArray(Charsets.US_ASCII)
        var idx = -1
        outer@ for (i in 0..(outBytes.size - marker.size)) {
            for (j in marker.indices) if (outBytes[i + j] != marker[j]) continue@outer
            idx = i + marker.size
            break
        }
        assertTrue(idx > 0)
        assertEquals(27, outBytes.size - idx)
        assertEquals(77.toByte(), outBytes[idx + 24])
        assertEquals(88.toByte(), outBytes[idx + 25])
        assertEquals(99.toByte(), outBytes[idx + 26])
    }

    @Test
    fun rejectsVertexListPropertyCleanly() {
        val src = File(tmp.root, "vertex-list.ply")
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex 2
            property float x
            property float y
            property float z
            property list uchar float extra_vals
            end_header
        """.trimIndent() + "\n"
        src.writeBytes(header.toByteArray(Charsets.US_ASCII) + ByteArray(64))

        val out = File(tmp.root, "vertex-list-out.ply")
        val box = SplatPlyCropper.CropBox(0.0, 0.0, 0.0, 10.0, 10.0, 10.0)
        var thrown: IllegalArgumentException? = null
        try {
            SplatPlyCropper.crop(src, out, box)
        } catch (e: IllegalArgumentException) {
            thrown = e
        }
        assertTrue("Expected IllegalArgumentException for vertex list property", thrown != null)
        assertTrue(!out.exists())
    }

    @Test
    fun streamsMultiChunkBinaryPlyWithFacesAndExactPayload() {
        val src = File(tmp.root, "large-mesh.ply")
        val totalVerts = 5000 // 5000 * 27 = 135 KB (> 64 KB streaming chunk size)
        val totalFaces = 1000
        val header = """
            ply
            format binary_little_endian 1.0
            element vertex $totalVerts
            property float x
            property float y
            property float z
            property float nx
            property float ny
            property float nz
            property uchar red
            property uchar green
            property uchar blue
            element face $totalFaces
            property list uchar int vertex_indices
            end_header
        """.trimIndent() + "\n"

        val baos = ByteArrayOutputStream(header.length + totalVerts * 27 + totalFaces * 13)
        baos.write(header.toByteArray(Charsets.US_ASCII))
        val vb = ByteBuffer.allocate(27).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until totalVerts) {
            vb.clear()
            // Even indices inside [-1, 1], odd indices far outside at x = 50
            val x = if (i % 2 == 0) 0.1f else 50.0f
            vb.putFloat(x).putFloat(0f).putFloat(0f)
            vb.putFloat(0f).putFloat(0f).putFloat(1f)
            vb.put((i and 0xFF).toByte()).put(((i ushr 8) and 0xFF).toByte()).put(42.toByte())
            baos.write(vb.array())
        }
        val fb = ByteBuffer.allocate(13).order(ByteOrder.LITTLE_ENDIAN)
        for (f in 0 until totalFaces) {
            fb.clear()
            // Even f uses all even vertices (kept); odd f references an odd vertex (dropped)
            val base = f * 4
            if (f % 2 == 0) {
                fb.put(3.toByte()).putInt(base).putInt(base + 2).putInt(base + 4)
            } else {
                fb.put(3.toByte()).putInt(base).putInt(base + 1).putInt(base + 2)
            }
            baos.write(fb.array())
        }
        src.writeBytes(baos.toByteArray())

        val box = SplatPlyCropper.CropBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
        val out = File(tmp.root, "large-mesh-cropped.ply")
        val res = SplatPlyCropper.crop(src, out, box)
        assertEquals(totalVerts, res.originalCount)
        assertEquals(totalVerts / 2, res.keptCount)
        assertEquals(totalFaces, res.originalFaces)
        assertEquals(totalFaces / 2, res.keptFaces)

        val outBytes = out.readBytes()
        val marker = "\nend_header\n".toByteArray(Charsets.US_ASCII)
        var payloadIdx = -1
        outer@ for (i in 0..(outBytes.size - marker.size)) {
            for (j in marker.indices) if (outBytes[i + j] != marker[j]) continue@outer
            payloadIdx = i + marker.size
            break
        }
        assertTrue(payloadIdx > 0)
        val expectedPayload = (totalVerts / 2) * 27 + (totalFaces / 2) * 13
        assertEquals(expectedPayload, outBytes.size - payloadIdx)
        // Verify last kept vertex (original index 4998 -> kept index 2499) preserved its exact RGB tag
        val lastVertOff = payloadIdx + (totalVerts / 2 - 1) * 27
        assertEquals((4998 and 0xFF).toByte(), outBytes[lastVertOff + 24])
        assertEquals(((4998 ushr 8) and 0xFF).toByte(), outBytes[lastVertOff + 25])
        assertEquals(42.toByte(), outBytes[lastVertOff + 26])
        // Verify first kept face (original 0,2,4 -> remapped 0,1,2)
        val firstFaceOff = payloadIdx + (totalVerts / 2) * 27
        val fbb = ByteBuffer.wrap(outBytes, firstFaceOff, 13).order(ByteOrder.LITTLE_ENDIAN)
        assertEquals(3.toByte(), fbb.get())
        assertEquals(0, fbb.int)
        assertEquals(1, fbb.int)
        assertEquals(2, fbb.int)
    }

    @Test
    fun streamsMultiChunkSplatAcross64KbBoundary() {
        val src = File(tmp.root, "large.splat")
        val total = 3000 // 96 KB > 64 KB chunk buffer
        val raw = ByteBuffer.allocate(total * 32).order(ByteOrder.LITTLE_ENDIAN)
        for (i in 0 until total) {
            val x = if (i % 3 == 0) 0f else 10f
            raw.putFloat(x).putFloat(0f).putFloat(0f)
            raw.putFloat(0.05f).putFloat(0.05f).putFloat(0.05f)
            raw.put((i and 0xFF).toByte()).put(((i ushr 8) and 0xFF).toByte()).put(99.toByte()).put(0xFF.toByte())
            raw.put(0xFF.toByte()).put(128.toByte()).put(128.toByte()).put(128.toByte())
        }
        src.writeBytes(raw.array())

        val out = File(tmp.root, "large-out.splat")
        val res = SplatPlyCropper.crop(src, out, SplatPlyCropper.CropBox(0.0, 0.0, 0.0, 1.0, 1.0, 1.0))
        assertEquals(total, res.originalCount)
        assertEquals(1000, res.keptCount)
        assertEquals(32_000L, out.length())
        val outBytes = out.readBytes()
        // Last kept record is original index 2997 -> kept index 999
        val off = 999 * 32
        assertEquals((2997 and 0xFF).toByte(), outBytes[off + 24])
        assertEquals(((2997 ushr 8) and 0xFF).toByte(), outBytes[off + 25])
        assertEquals(99.toByte(), outBytes[off + 26])
    }
}
