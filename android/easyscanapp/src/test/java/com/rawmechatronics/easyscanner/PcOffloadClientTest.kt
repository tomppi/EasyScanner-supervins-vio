package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files

class PcOffloadClientTest {

    @Test
    fun normalizeBaseUrlAddsSchemeAndTrimsSlash() {
        assertEquals("http://192.168.3.18:8785", PcOffloadClient.normalizeBaseUrl("192.168.3.18:8785/"))
        assertEquals("http://192.168.3.18:8785", PcOffloadClient.normalizeBaseUrl("  http://192.168.3.18:8785/// "))
        assertEquals("https://gpu.local:8443", PcOffloadClient.normalizeBaseUrl("https://gpu.local:8443/"))
        assertEquals(
            listOf("http://192.168.3.18:8785", "http://100.67.93.61:8785"),
            PcOffloadClient.parseCandidateUrls("192.168.3.18:8785, 100.67.93.61:8785/"),
        )
        assertEquals("http://192.168.3.18:8785", PcOffloadClient.normalizeBaseUrl("   "))
    }

    @Test
    fun parseJobStatusReadsProgressAndArtifacts() {
        val raw = """
            {
              "job_id": "20261226-093000_ab12cd",
              "session_id": "20261226-093000",
              "mode": "laser_only",
              "state": "done",
              "stage": "done",
              "progress_pct": 100,
              "detail": "1,203,442 pts · BA 0.42 px · P2Pl 0.85->0.34 mm · 14.2 s on RTX 3060 Ti",
              "gpu_device": "CUDA: NVIDIA GeForce RTX 3060 Ti",
              "elapsed_s": 14.2,
              "artifacts": [
                {"name": "laser-only.ply", "kind": "ply", "size_bytes": 18051630},
                {"name": "pc_reconstruction_report.json", "kind": "report", "size_bytes": 1234}
              ],
              "error": null
            }
        """.trimIndent()
        val st = PcOffloadClient.parseJobStatus(raw)
        assertEquals("20261226-093000_ab12cd", st.jobId)
        assertEquals("laser_only", st.mode)
        assertEquals("done", st.state)
        assertEquals(100, st.progressPct)
        assertEquals(2, st.artifacts.size)
        assertEquals("laser-only.ply", st.artifacts[0].name)
        assertEquals("ply", st.artifacts[0].kind)
        assertEquals(18051630L, st.artifacts[0].sizeBytes)
        assertNull(st.error)
    }

    @Test
    fun writeSessionTarProducesValidUstarAndExcludesPreviewOutputs() {
        val dir = Files.createTempDirectory("es_tar_test").toFile()
        try {
            File(dir, "frames.csv").writeText("frame,ts_ns\n0,1000\n")
            File(dir, "ba_snapshot.bin").writeBytes(ByteArray(1234) { (it and 0xFF).toByte() })
            File(dir, "laser").mkdirs()
            File(dir, "laser/f00000.f32").writeBytes(ByteArray(36) { 0x42 })
            // Should be excluded from upload
            File(dir, "raw-preview.ply").writeText("ply\n")
            File(dir, "temp.tmp").writeText("ignore")

            val baos = ByteArrayOutputStream()
            var lastWritten = 0L
            var lastTotal = 0L
            val (nFiles, payloadBytes) = PcOffloadClient.writeSessionTar(dir, baos) { w, t ->
                lastWritten = w
                lastTotal = t
            }
            assertEquals(3, nFiles)
            assertEquals(lastTotal, lastWritten)
            assertTrue(payloadBytes > 1200L)

            val tarBytes = baos.toByteArray()
            assertEquals(0, tarBytes.size % 512)
            // Verify first entry header magic ("ustar") and valid checksum.
            val magic = String(tarBytes, 257, 5, StandardCharsets.US_ASCII)
            assertEquals("ustar", magic)
            var calcSum = 0L
            for (i in 0 until 512) {
                calcSum += if (i in 148 until 156) 32L else (tarBytes[i].toInt() and 0xFF).toLong()
            }
            val storedOct = String(tarBytes, 148, 6, StandardCharsets.US_ASCII).trim()
            assertEquals(calcSum, storedOct.toLong(8))

            // Verify raw-preview.ply and temp.tmp were excluded.
            val tarText = String(tarBytes, StandardCharsets.ISO_8859_1)
            assertTrue(tarText.contains("ba_snapshot.bin"))
            assertTrue(tarText.contains("laser/f00000.f32"))
            assertFalse(tarText.contains("raw-preview.ply"))
            assertFalse(tarText.contains("temp.tmp"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun writeSessionTarIncludesQ8SidecarsAndSkipsLaserImgJpegsWhileKeepingInfoJson() {
        val dir = Files.createTempDirectory("es_tar_phase4a_test").toFile()
        try {
            File(dir, "frames.csv").writeText("frame,ts_ns\n0,1000\n")
            File(dir, "imu.csv").writeText("type,ts_ns,x,y,z\ng,1000,0,0,0\n")
            File(dir, "vio_loop_trace.bin").writeBytes(ByteArray(32) { 0x11 })
            File(dir, "scan_box.json").writeText("""{"cx":0}""")
            File(dir, "pre_scan_table.json").writeText("""{"schema":"easyscanner.pre_scan_table.v1","normal":[0,0,1],"d":0}""")
            File(dir, "ba_snapshot.bin").writeBytes(ByteArray(64) { 0x22 })
            File(dir, "splat_session.json").writeText("""{"images":[]}""")
            File(dir, "pc_job.json").writeText("""{"mode":"laser_only","prefer_cnn_laser":false}""")
            File(dir, "laser").mkdirs()
            File(dir, "laser/f00000.f32").writeBytes(ByteArray(36) { 0x42 })
            File(dir, "laser/f00000.q8").writeBytes(byteArrayOf(200.toByte(), 240.toByte(), 255.toByte()))
            File(dir, "laser_img").mkdirs()
            File(dir, "laser_img/info.json").writeText("""{"src_w":960,"src_h":720,"w":480,"h":360}""")
            File(dir, "laser_img/f00000.jpg").writeBytes(ByteArray(512) { 0x7F })
            File(dir, "laser_img/f00001.JPEG").writeBytes(ByteArray(512) { 0x7E })
            File(dir, "splat_photos").mkdirs()
            File(dir, "splat_photos/s0000.jpg").writeBytes(ByteArray(128) { 0x55 })
            File(dir, "masks").mkdirs()
            File(dir, "masks/m0000.png").writeBytes(ByteArray(64) { 0x33 })
            // Output meshes/clouds from a prior run must be excluded on re-upload.
            File(dir, "laser-mesh.ply").writeText("ply\n")
            File(dir, "object-only.ply").writeText("ply\n")
            File(dir, "object-clean.ply").writeText("ply\n")
            File(dir, "object-cloud-tuned.ply").writeText("ply\n")
            File(dir, "object-tuned.stl").writeText("solid\n")
            File(dir, "pc_reconstruction_report.json").writeText("{}")
            File(dir, "object-mesh.ply").writeText("ply\n")

            assertTrue(PcOffloadClient.shouldSkipLaserImgJpegs(dir))

            val baos = ByteArrayOutputStream()
            val (nFiles, _) = PcOffloadClient.writeSessionTar(dir, baos)
            val tarText = String(baos.toByteArray(), StandardCharsets.ISO_8859_1)

            // All required metadata, .f32, .q8, info.json, splat_photos, masks MUST be present.
            assertTrue(tarText.contains("frames.csv"))
            assertTrue(tarText.contains("imu.csv"))
            assertTrue(tarText.contains("vio_loop_trace.bin"))
            assertTrue(tarText.contains("scan_box.json"))
            assertTrue("pre_scan_table.json must be uploaded to PC worker", tarText.contains("pre_scan_table.json"))
            assertTrue(tarText.contains("ba_snapshot.bin"))
            assertTrue(tarText.contains("splat_session.json"))
            assertTrue(tarText.contains("pc_job.json"))
            assertTrue(tarText.contains("laser/f00000.f32"))
            assertTrue("laser/*.q8 quality sidecar must be included in tar", tarText.contains("laser/f00000.q8"))
            assertTrue("laser_img/info.json MUST ALWAYS be preserved", tarText.contains("laser_img/info.json"))
            assertTrue(tarText.contains("splat_photos/s0000.jpg"))
            assertTrue(tarText.contains("masks/m0000.png"))

            // Heavy laser_img/*.jpg and output PLYs MUST be omitted.
            assertFalse("laser_img/*.jpg must be skipped when prefer_cnn_laser=false", tarText.contains("laser_img/f00000.jpg"))
            assertFalse("laser_img/*.JPEG must be skipped when prefer_cnn_laser=false", tarText.contains("laser_img/f00001.JPEG"))
            assertFalse("output laser-mesh.ply must be excluded from upload", tarText.contains("laser-mesh.ply"))
            assertFalse("output object-only.ply must be excluded from upload", tarText.contains("object-only.ply"))
            assertFalse("output object-mesh.ply must be excluded from upload", tarText.contains("object-mesh.ply"))
            assertEquals(13, nFiles)

            // When prefer_cnn_laser=true, laser_img/*.jpg MUST be included again!
            File(dir, "pc_job.json").writeText("""{"mode":"laser_only","prefer_cnn_laser":true}""")
            assertFalse(PcOffloadClient.shouldSkipLaserImgJpegs(dir))
            val baosCnn = ByteArrayOutputStream()
            val (nFilesCnn, _) = PcOffloadClient.writeSessionTar(dir, baosCnn)
            val tarCnnText = String(baosCnn.toByteArray(), StandardCharsets.ISO_8859_1)
            assertTrue(tarCnnText.contains("laser_img/info.json"))
            assertTrue(tarCnnText.contains("laser_img/f00000.jpg"))
            assertTrue(tarCnnText.contains("laser_img/f00001.JPEG"))
            assertEquals(15, nFilesCnn)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun parseJobStatusAndSelectDownloadArtifactsIncludeLaserMeshPly() {
        val raw = """
            {
              "job_id": "20261227-101500_de34fa",
              "session_id": "20261227-101500",
              "mode": "laser_only",
              "state": "done",
              "stage": "done",
              "progress_pct": 100,
              "detail": "1.1M pts + Poisson Depth 10 mesh",
              "gpu_device": "CUDA: RTX 3060 Ti",
              "elapsed_s": 18.4,
              "artifacts": [
                {"name": "laser-only.ply", "kind": "ply", "size_bytes": 18051630},
                {"name": "laser-mesh.ply", "kind": "mesh_ply", "size_bytes": 9450120},
                {"name": "object-only.ply", "kind": "object_ply", "size_bytes": 2150400},
                {"name": "object-mesh.ply", "kind": "object_mesh_ply", "size_bytes": 1450200},
                {"name": "object-clean.ply", "kind": "object_clean_ply", "size_bytes": 520000},
                {"name": "pc_reconstruction_report.json", "kind": "report", "size_bytes": 2048},
                {"name": "debug_internal.bin", "kind": "debug", "size_bytes": 4096}
              ],
              "error": null
            }
        """.trimIndent()
        val st = PcOffloadClient.parseJobStatus(raw)
        assertEquals(7, st.artifacts.size)
        val selected = PcOffloadClient.selectDownloadArtifacts(st.artifacts)
        assertEquals(
            listOf("laser-only.ply", "laser-mesh.ply", "object-only.ply", "object-mesh.ply", "object-clean.ply", "pc_reconstruction_report.json"),
            selected.map { it.name },
        )
        assertEquals("mesh_ply", selected[1].kind)
        assertEquals("object_ply", selected[2].kind)
        assertEquals("object_mesh_ply", selected[3].kind)
        assertEquals("object_clean_ply", selected[4].kind)
    }

    @Test
    fun remeshParamsSerializesAntiKnotOnAndOffCleanly() {
        val on = PcOffloadClient.RemeshParams(antiKnot = true, mlsPasses = 3, minVoxelHits = 2, voxelFuseMm = 0.55f, sorSigma = 1.5f).toJson()
        assertTrue(on.getBoolean("anti_knot"))
        assertEquals(3, on.getInt("mls_passes"))
        assertEquals(2.2, on.getDouble("mls_radius_mm"), 1e-5)
        assertEquals(1.5, on.getDouble("sor_sigma"), 1e-6)
        assertEquals(2, on.getInt("min_voxel_hits"))
        assertFalse(on.getBoolean("albedo_step_filter"))
        assertFalse(on.getBoolean("sss_wall_only"))
        assertTrue(on.getBoolean("quad_mls"))

        val allPts = PcOffloadClient.RemeshParams().toJson()
        assertTrue(allPts.getBoolean("anti_knot"))
        assertEquals(2, allPts.getInt("mls_passes"))
        assertEquals(0.0, allPts.getDouble("voxel_fuse_mm"), 1e-6)
        assertEquals(0.0, allPts.getDouble("sor_sigma"), 1e-6)
        assertEquals(2.2, allPts.getDouble("mls_radius_mm"), 1e-5)
        assertEquals(1.6, allPts.getDouble("quad_flat_snr"), 1e-5)
        assertEquals(0.0, allPts.getDouble("floater_cull_mm"), 1e-6)
        assertEquals(1, allPts.getInt("preview_stride"))
        assertFalse(allPts.getBoolean("albedo_step_filter"))
        assertFalse(allPts.getBoolean("sss_wall_only"))
        assertTrue(allPts.getBoolean("quad_mls"))

        val off = PcOffloadClient.RemeshParams(antiKnot = false, mlsPasses = 2, minVoxelHits = 1, voxelFuseMm = 0.35f).toJson()
        assertFalse(off.getBoolean("anti_knot"))
        assertEquals(0, off.getInt("mls_passes"))
        assertEquals(0.0, off.getDouble("sor_sigma"), 1e-6)
        assertFalse(off.getBoolean("albedo_step_filter"))
        assertEquals(1, off.getInt("min_voxel_hits"))
    }

    @Test
    fun parseBinaryPlyToPointCloudParsesMmCloudWithRgb() {
        val header = (
            "ply\n" +
                "format binary_little_endian 1.0\n" +
                "comment EasyScanner Live Cloud Studio tuned point cloud (mm)\n" +
                "element vertex 2\n" +
                "property float x\nproperty float y\nproperty float z\n" +
                "property uchar red\nproperty uchar green\nproperty uchar blue\n" +
                "end_header\n"
            ).toByteArray(StandardCharsets.US_ASCII)
        val body = java.nio.ByteBuffer.allocate(30).order(java.nio.ByteOrder.LITTLE_ENDIAN)
        body.putFloat(10f).putFloat(20f).putFloat(30f).put(255.toByte()).put(128.toByte()).put(0.toByte())
        body.putFloat(50f).putFloat(60f).putFloat(70f).put(10.toByte()).put(20.toByte()).put(30.toByte())
        val bytes = header + body.array()
        val cloud = PlyMeshLoader.parseBinaryPlyToPointCloud(bytes)
        assertTrue(cloud != null)
        assertEquals(2, cloud!!.pointCount)
        assertEquals(0.010f, cloud.positions[0], 1e-5f)
        assertEquals(0.070f, cloud.positions[5], 1e-5f)
        assertEquals(0.010f, cloud.boundsMin[0], 1e-5f)
        assertEquals(0.070f, cloud.boundsMax[2], 1e-5f)
        assertEquals(255, cloud.colors[0].toInt() and 0xFF)
        assertEquals(30, cloud.colors[5].toInt() and 0xFF)
    }
}
