package com.tomppi.splatproto

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.zip.ZipFile

class PcDatasetExporterTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun exportsStandardColmapZipPreservingOpenCvDistortion() {
        val scanDir = File(tmp.root, "20261128-090000").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val masksDir = File(scanDir, "masks").apply { mkdirs() }
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val exportsDir = File(scanDir, "exports").apply { mkdirs() }

        File(imagesDir, "s0000.jpg").writeBytes(ByteArray(128) { it.toByte() })
        File(imagesDir, "s0001.jpg").writeBytes(ByteArray(128) { (it * 3).toByte() })
        File(masksDir, "s0000.jpg.png").writeBytes(ByteArray(64) { 0xFF.toByte() })
        File(scanDir, "scan.json").writeText("""{"format":1,"mode":"splat_only"}""")
        File(scanDir, "dense.ply").writeBytes(ByteArray(256) { 0x42 })
        File(exportsDir, "laser-only.ply").writeBytes(ByteArray(256) { 0x33 })

        // OPENCV camera model (id 4) with 8 params: fx fy cx cy k1 k2 p1 p2
        File(sparseDir, "cameras.txt").writeText(
            "# Camera list\n1 OPENCV 1920 1440 1500.0 1500.0 960.0 720.0 0.05 -0.04 0.001 -0.002\n",
        )
        File(sparseDir, "images.txt").writeText(
            "# Image list\n1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 s0000.jpg\n\n2 1.0 0.0 0.0 0.0 0.1 0.0 0.0 1 s0001.jpg\n\n",
        )
        File(sparseDir, "points3D.txt").writeText(
            "# 3D points\n1 0.1 0.2 0.3 200 180 160 0.4\n",
        )

        val outZip = File(tmp.root, "export.zip")
        val stats = PcDatasetExporter.writeDatasetZipToFile(Scan(scanDir), outZip)
        assertEquals(2, stats.images)
        assertEquals(1, stats.masks)
        assertTrue(stats.hasColmap)
        assertTrue(stats.hasDensePly)
        assertEquals(1, stats.extraClouds)

        ZipFile(outZip).use { zf ->
            val names = zf.entries().toList().map { it.name }.toSet()
            assertTrue("README.txt" in names)
            assertTrue("images/s0000.jpg" in names)
            assertTrue("images/s0001.jpg" in names)
            assertTrue("masks/s0000.jpg.png" in names)
            assertTrue("sparse/0/cameras.txt" in names)
            assertTrue("sparse/0/cameras.bin" in names)
            assertTrue("sparse/0/images.bin" in names)
            assertTrue("sparse/0/points3D.bin" in names)
            assertTrue("dense.ply" in names)
            assertTrue("exports/laser-only.ply" in names)
            assertTrue("scan.json" in names)

            // Verify cameras.bin preserved OPENCV (model_id == 4) with all 8 double params
            val camBytes = zf.getInputStream(zf.getEntry("sparse/0/cameras.bin")).readBytes()
            val bb = ByteBuffer.wrap(camBytes).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(1L, bb.long) // num_cameras
            assertEquals(1, bb.int)   // camera_id
            assertEquals(4, bb.int)   // model_id == OPENCV (preserved, NOT stripped to PINHOLE)
            assertEquals(1920L, bb.long)
            assertEquals(1440L, bb.long)
            assertEquals(1500.0, bb.double, 1e-6)
            assertEquals(1500.0, bb.double, 1e-6)
            assertEquals(960.0, bb.double, 1e-6)
            assertEquals(720.0, bb.double, 1e-6)
            assertEquals(0.05, bb.double, 1e-6)
        }
    }

    @Test
    fun exportsPhotosOnlyScanWithoutSparseModel() {
        val scanDir = File(tmp.root, "20261128-090500").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        File(imagesDir, "s0000.jpg").writeBytes(ByteArray(100) { 1 })
        File(scanDir, "scan.json").writeText("""{"format":1,"mode":"splat_only"}""")

        val outZip = File(tmp.root, "photos.zip")
        val stats = PcDatasetExporter.writeDatasetZipToFile(Scan(scanDir), outZip)
        assertEquals(1, stats.images)
        assertFalse(stats.hasColmap)
        assertFalse(stats.hasDensePly)

        ZipFile(outZip).use { zf ->
            val names = zf.entries().toList().map { it.name }.toSet()
            assertTrue("images/s0000.jpg" in names)
            assertTrue("README.txt" in names)
            assertFalse("sparse/0/cameras.bin" in names)
        }
    }

    @Test
    fun exportsHybridRoughMeshScanBoxLoopReportAndFullOpenCvTracks() {
        val scanDir = File(tmp.root, "20261206-150000").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        File(imagesDir, "s0000.jpg").writeBytes(ByteArray(128) { it.toByte() })
        File(imagesDir, "s0001.jpg").writeBytes(ByteArray(128) { (it * 2).toByte() })
        File(scanDir, "scan.json").writeText("""{"format":1,"mode":"fused"}""")
        File(scanDir, "rough_mesh.ply").writeBytes(ByteArray(256) { 0x11 })
        File(scanDir, "scan_box.json").writeText("""{"wx":0.0,"wy":0.0,"wz":0.3,"sx":0.2,"sy":0.2,"sz":0.2}""")
        File(scanDir, "vio_loop_report.json").writeText("""{"loops":2,"anchors":14}""")
        File(scanDir, "hybrid/hybrid.json").writeText("""{"images":[],"laser_frames":[]}""")
        File(hybridLaserDir, "f00001.f32").writeBytes(ByteArray(48) { 0x22 })

        // FULL_OPENCV camera model (id 6) with 12 params: fx fy cx cy k1 k2 p1 p2 k3 0 0 0
        File(sparseDir, "cameras.txt").writeText(
            "# Camera list\n1 FULL_OPENCV 1920 1440 1500.0 1500.0 960.5 720.5 0.05 -0.04 0.001 -0.002 0.012 0 0 0\n",
        )
        File(sparseDir, "images.txt").writeText(
            "# Image list\n" +
                "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 s0000.jpg\n" +
                "100.5 200.5 1 300.5 400.5 -1\n" +
                "2 1.0 0.0 0.0 0.0 0.1 0.0 0.0 1 s0001.jpg\n" +
                "110.5 210.5 1\n",
        )
        File(sparseDir, "points3D.txt").writeText(
            "# 3D points\n1 0.1 0.2 0.3 200 180 160 0.4 1 0 2 0\n",
        )

        val outZip = File(tmp.root, "export-full.zip")
        val stats = PcDatasetExporter.writeDatasetZipToFile(Scan(scanDir), outZip)
        assertEquals(2, stats.images)
        assertTrue(stats.hasColmap)

        ZipFile(outZip).use { zf ->
            val names = zf.entries().toList().map { it.name }.toSet()
            assertTrue("rough_mesh.ply" in names)
            assertTrue("scan_box.json" in names)
            assertTrue("vio_loop_report.json" in names)
            assertTrue("hybrid/hybrid.json" in names)
            assertTrue("hybrid/laser/f00001.f32" in names)

            // Verify FULL_OPENCV (model_id == 6) with k3 preserved
            val camBuf = ByteBuffer.wrap(zf.getInputStream(zf.getEntry("sparse/0/cameras.bin")).readBytes())
                .order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(1L, camBuf.long)
            assertEquals(1, camBuf.int)
            assertEquals(6, camBuf.int)
            assertEquals(1920L, camBuf.long)
            assertEquals(1440L, camBuf.long)
            repeat(8) { camBuf.double } // fx..p2
            assertEquals(0.012, camBuf.double, 1e-9) // k3

            // Verify real POINTS2D[] serialized in images.bin
            val imgBuf = ByteBuffer.wrap(zf.getInputStream(zf.getEntry("sparse/0/images.bin")).readBytes())
                .order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(2L, imgBuf.long)
            assertEquals(1, imgBuf.int) // image_id 1
            repeat(7) { imgBuf.double } // q, t
            assertEquals(1, imgBuf.int) // camera_id
            while (imgBuf.get().toInt() != 0) { /* name */ }
            assertEquals(2L, imgBuf.long) // 2 points2D for image 1
            assertEquals(100.5, imgBuf.double, 1e-6)
            assertEquals(200.5, imgBuf.double, 1e-6)
            assertEquals(1L, imgBuf.long)
            assertEquals(300.5, imgBuf.double, 1e-6)
            assertEquals(400.5, imgBuf.double, 1e-6)
            assertEquals(-1L, imgBuf.long)

            // Verify real TRACK[] serialized in points3D.bin
            val ptBuf = ByteBuffer.wrap(zf.getInputStream(zf.getEntry("sparse/0/points3D.bin")).readBytes())
                .order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(1L, ptBuf.long) // 1 3D point
            assertEquals(1L, ptBuf.long) // point3D_id
            repeat(3) { ptBuf.double }   // xyz
            repeat(3) { ptBuf.get() }    // rgb
            assertEquals(0.4, ptBuf.double, 1e-6)
            assertEquals(2L, ptBuf.long) // track_len == 2
            assertEquals(1, ptBuf.int)   // (img 1, p2d 0)
            assertEquals(0, ptBuf.int)
            assertEquals(2, ptBuf.int)   // (img 2, p2d 0)
            assertEquals(0, ptBuf.int)
            assertEquals(0, ptBuf.remaining())
        }
    }
}
