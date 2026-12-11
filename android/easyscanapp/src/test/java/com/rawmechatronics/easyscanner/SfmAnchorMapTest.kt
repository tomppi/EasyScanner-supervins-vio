package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class SfmAnchorMapTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun writeAndReadBinaryRoundTripsExactValues() {
        val kf0 = SfmAnchorMap.AnchorKeyframe(
            c2w16 = floatArrayOf(
                1f, 0f, 0f, 0.25f,
                0f, 1f, 0f, -0.15f,
                0f, 0f, 1f, 0.40f,
                0f, 0f, 0f, 1f,
            ),
            kNorm4 = floatArrayOf(0.62f, 0.82f, 0.50f, 0.49f),
            kps640 = FloatArray(40) { i -> 40f + i * 11f },
            pts3d = FloatArray(60) { i -> (i - 30) * 0.01f },
            descs64 = FloatArray(20 * 64) { i -> ((i % 17) - 8) * 0.05f },
            errPx640 = FloatArray(20) { i -> 0.25f + i * 0.03f },
        )
        val outFile = File(tmp.root, "test_scene.sfmmap.bin")
        assertTrue(SfmAnchorMap.writeBinary(outFile, listOf(kf0)))
        assertTrue(outFile.isFile)

        val readBack = SfmAnchorMap.readBinary(outFile)
        assertNotNull(readBack)
        assertEquals(1, readBack!!.size)
        val got = readBack[0]
        assertEquals(20, got.count)
        for (i in 0 until 16) assertEquals(kf0.c2w16[i], got.c2w16[i], 1e-6f)
        for (i in 0 until 4) assertEquals(kf0.kNorm4[i], got.kNorm4[i], 1e-6f)
        for (i in kf0.kps640.indices) assertEquals(kf0.kps640[i], got.kps640[i], 1e-6f)
        for (i in kf0.pts3d.indices) assertEquals(kf0.pts3d[i], got.pts3d[i], 1e-6f)
        for (i in kf0.descs64.indices) assertEquals(kf0.descs64[i], got.descs64[i], 1e-6f)
        for (i in kf0.errPx640.indices) assertEquals(kf0.errPx640[i], got.errPx640[i], 1e-6f)
    }

    @Test
    fun parseColmapSparseFiltersTrackLengthErrorAndPerformsSpatialNms() {
        val sparseDir = tmp.newFolder("sparse")
        val imagesDir = tmp.newFolder("images")
        File(imagesDir, "img000.jpg").writeBytes(byteArrayOf(0xFF.toByte(), 0xD8.toByte()))

        File(sparseDir, "cameras.txt").writeText(
            """
            # CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]
            1 PINHOLE 1280 960 800.0 800.0 640.0 480.0
            """.trimIndent(),
        )

        val ptsSb = StringBuilder("# POINT3D_ID X Y Z R G B ERROR TRACK[]\n")
        val obsSb = StringBuilder()
        // 30 high-quality points (trackLen=4, errRaw=1.0 -> err640=0.5) on a 6x5 well-spaced grid
        var pid = 1
        for (gy in 0 until 5) {
            for (gx in 0 until 6) {
                val x = (gx - 2.5f) * 0.08f
                val y = (gy - 2.0f) * 0.08f
                val z = 0.55f
                ptsSb.append("$pid $x $y $z 120 120 120 1.0 1 ${pid - 1} 2 0 3 0 4 0\n")
                val uColmap = (160 + gx * 180) + 0.5f
                val vColmap = (140 + gy * 170) + 0.5f
                obsSb.append("$uColmap $vColmap $pid ")
                pid++
            }
        }
        // 1 high-reprojection outlier point (errRaw=12.0 -> err640=6.0 > 2.2) -> must be rejected
        ptsSb.append("$pid 0.0 0.0 0.55 120 120 120 12.0 1 30 2 0 3 0 4 0\n")
        obsSb.append("640.5 480.5 $pid ")
        pid++
        // 1 behind-camera point (z = -0.3) -> must be rejected
        ptsSb.append("$pid 0.0 0.0 -0.3 120 120 120 0.5 1 31 2 0 3 0 4 0\n")
        obsSb.append("660.5 480.5 $pid ")

        File(sparseDir, "points3D.txt").writeText(ptsSb.toString())
        File(sparseDir, "images.txt").writeText(
            """
            # IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME
            1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 img000.jpg
            ${obsSb.toString().trim()}
            """.trimIndent(),
        )

        val prepared = SfmAnchorMap.parseColmapSparse(sparseDir, imagesDir, maxKeyframes = 8, maxPtsPerKf = 200)
        assertEquals(1, prepared.size)
        assertEquals(30, prepared[0].count)
        assertTrue(prepared[0].errPx640.all { it <= 0.6f })
        assertEquals(800f / 1280f, prepared[0].kNorm4[0], 1e-5f)
    }
}
