package com.tomppi.splatproto

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.io.path.createTempDirectory
import kotlin.math.exp
import kotlin.math.ln

class Cross3dgsPipelineTest {

    @Test
    fun colmapBinaryWriterExportsCamerasImagesAndRealSparsePoints() {
        val dir = createTempDirectory("colmap-bin-test").toFile()
        try {
            File(dir, "cameras.txt").writeText(
                "# Camera list\n1 OPENCV 640 480 432.5 431.0 320.5 240.5 0.05 -0.04 0.001 -0.002\n",
            )
            File(dir, "images.txt").writeText(
                "# Image list\n1 1.0 0.0 0.0 0.0 0.1 0.2 0.3 1 p_0000.jpg\n10.0 20.0 1\n",
            )
            File(dir, "points3D.txt").writeText(
                "# 3D points\n" +
                    "1 0.5 -0.25 1.5 200 100 50 0.42 1 0 2 3\n" +
                    "2 -0.3 0.75 2.0 10 20 30 0.15 1 1\n",
            )

            val count = ColmapBinaryWriter.ensureBinaryWithCount(dir)
            assertEquals(2, count)
            assertEquals(2, ColmapBinaryWriter.readBinaryPointsCount(dir))

            // Verify cameras.bin converted OPENCV (4) -> PINHOLE (1) with 4 params.
            val camBytes = File(dir, "cameras.bin").readBytes()
            val camBuf = ByteBuffer.wrap(camBytes).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(1L, camBuf.long)
            assertEquals(1, camBuf.int)
            assertEquals(1, camBuf.int) // PINHOLE
            assertEquals(640L, camBuf.long)
            assertEquals(480L, camBuf.long)
            assertEquals(432.5, camBuf.double, 1e-9)
            assertEquals(431.0, camBuf.double, 1e-9)
            assertEquals(320.5, camBuf.double, 1e-9)
            assertEquals(240.5, camBuf.double, 1e-9)
            assertEquals(0, camBuf.remaining())

            // Verify points3D.bin holds both real points and RGB.
            val ptBytes = File(dir, "points3D.bin").readBytes()
            val ptBuf = ByteBuffer.wrap(ptBytes).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(2L, ptBuf.long)
            assertEquals(1L, ptBuf.long)
            assertEquals(0.5, ptBuf.double, 1e-9)
            assertEquals(-0.25, ptBuf.double, 1e-9)
            assertEquals(1.5, ptBuf.double, 1e-9)
            assertEquals(200, ptBuf.get().toInt() and 0xFF)
            assertEquals(100, ptBuf.get().toInt() and 0xFF)
            assertEquals(50, ptBuf.get().toInt() and 0xFF)
            assertEquals(0.42, ptBuf.double, 1e-9)
            assertEquals(0L, ptBuf.long)
            // Second point
            assertEquals(2L, ptBuf.long)
            assertEquals(-0.3, ptBuf.double, 1e-9)
            assertEquals(0.75, ptBuf.double, 1e-9)
            assertEquals(2.0, ptBuf.double, 1e-9)
            assertEquals(10, ptBuf.get().toInt() and 0xFF)
            assertEquals(20, ptBuf.get().toInt() and 0xFF)
            assertEquals(30, ptBuf.get().toInt() and 0xFF)
            assertEquals(0.15, ptBuf.double, 1e-9)
            assertEquals(0L, ptBuf.long)
            assertEquals(0, ptBuf.remaining())
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun colmapBinaryWriterPrimaryCameraFilterDropsUltrawideViewsAndKeepsPoints() {
        val src = createTempDirectory("colmap-bin-multi-src").toFile()
        val dst = createTempDirectory("colmap-bin-multi-dst").toFile()
        try {
            File(src, "cameras.txt").writeText(
                "# Camera list\n" +
                    "1 OPENCV 4080 3060 2828.5 2819.5 2047.5 1521.5 0.05 -0.06 0 0\n" +
                    "2 OPENCV 1920 1440 1107.5 1104.5 931.0 695.0 -0.05 0.12 0 0\n",
            )
            File(src, "images.txt").writeText(
                "# Image list\n" +
                    "1 1 0 0 0 0 0 0 2 s0000_c1.jpg\n10 20 1\n" +
                    "2 1 0 0 0 0.1 0 0 1 s0001.jpg\n10 20 1\n" +
                    "3 1 0 0 0 0.2 0 0 2 s0002_c1.jpg\n10 20 2\n" +
                    "4 1 0 0 0 0.3 0 0 1 s0003.jpg\n10 20 2\n",
            )
            File(src, "points3D.txt").writeText(
                "# 3D points\n" +
                    "1 0.1 0.2 0.3 200 100 50 0.4 2 0\n" +
                    "2 0.2 0.3 0.4 100 150 200 0.3 4 0\n",
            )

            val count = ColmapBinaryWriter.ensureBinaryWithCount(
                sparseDir = src,
                preserveCameraModel = false,
                outDir = dst,
                onlyCameraId = 1,
            )
            assertEquals(2, count)

            val camBuf = ByteBuffer.wrap(File(dst, "cameras.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(1L, camBuf.long) // Only camera 1 (Wide)
            assertEquals(1, camBuf.int)
            assertEquals(1, camBuf.int) // PINHOLE

            val imgBuf = ByteBuffer.wrap(File(dst, "images.bin").readBytes()).order(ByteOrder.LITTLE_ENDIAN)
            assertEquals(2L, imgBuf.long) // Only the 2 Wide images (s0001.jpg, s0003.jpg)
        } finally {
            src.deleteRecursively()
            dst.deleteRecursively()
        }
    }

    @Test
    fun checkpointWriterUsesSoALayoutWithLinearScaleAndOpacity() {
        val dir = createTempDirectory("chk-test").toFile()
        try {
            val ply = File(dir, "in.ply")
            val chk = File(dir, "out.d3gs")
            val header = buildString {
                append("ply\nformat binary_little_endian 1.0\nelement vertex 2\n")
                append("property float x\nproperty float y\nproperty float z\n")
                append("property float scale_0\nproperty float scale_1\nproperty float scale_2\n")
                append("property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n")
                append("property float opacity\n")
                append("property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n")
                append("end_header\n")
            }
            val data = ByteBuffer.allocate(2 * 14 * 4).order(ByteOrder.LITTLE_ENDIAN)
            // Gaussian 0: pos=(1,2,3), logScale=ln(0.01), rot=(2,0,0,0), logit(0.5)=0, dc=(0.1,0.2,0.3)
            data.putFloat(1f).putFloat(2f).putFloat(3f)
            data.putFloat(ln(0.01f)).putFloat(ln(0.02f)).putFloat(ln(0.03f))
            data.putFloat(2f).putFloat(0f).putFloat(0f).putFloat(0f)
            data.putFloat(0f)
            data.putFloat(0.1f).putFloat(0.2f).putFloat(0.3f)
            // Gaussian 1: pos=(4,5,6), logScale=ln(0.005), rot=(0,1,0,0), logit=2.2, dc=(-0.1,0.0,0.5)
            data.putFloat(4f).putFloat(5f).putFloat(6f)
            data.putFloat(ln(0.005f)).putFloat(ln(0.005f)).putFloat(ln(0.005f))
            data.putFloat(0f).putFloat(1f).putFloat(0f).putFloat(0f)
            data.putFloat(2.2f)
            data.putFloat(-0.1f).putFloat(0.0f).putFloat(0.5f)
            FileOutputStream(ply).use { os ->
                os.write(header.toByteArray(Charsets.US_ASCII))
                os.write(data.array())
            }

            val n = Cross3dgsCheckpoint.fromPlyCount(ply, chk)
            assertEquals(2, n)
            assertEquals(2, Cross3dgsCheckpoint.readCount(chk))

            val raw = chk.readBytes()
            // Exact size: 8 magic + 8 count + 2 * (4*16 + 12*16) = 16 + 2 * 256 = 528 bytes
            assertEquals(16 + 2 * (4 + 12) * 16, raw.size)
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val magic = ByteArray(8).also { bb.get(it) }
            assertEquals("D3GSCHK1", String(magic, Charsets.US_ASCII))
            assertEquals(2L, bb.long)

            // SoA 1: ALL means first!
            assertEquals(1f, bb.float, 1e-6f); assertEquals(2f, bb.float, 1e-6f); assertEquals(3f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            assertEquals(4f, bb.float, 1e-6f); assertEquals(5f, bb.float, 1e-6f); assertEquals(6f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            // SoA 2: ALL scales_opacity (LINEAR scale + LINEAR opacity!)
            assertEquals(0.01f, bb.float, 1e-5f); assertEquals(0.02f, bb.float, 1e-5f); assertEquals(0.03f, bb.float, 1e-5f); assertEquals(0.5f, bb.float, 1e-5f)
            val expectedAlpha = (1.0f / (1.0f + exp(-2.2f)))
            assertEquals(0.005f, bb.float, 1e-5f); assertEquals(0.005f, bb.float, 1e-5f); assertEquals(0.005f, bb.float, 1e-5f); assertEquals(expectedAlpha, bb.float, 1e-4f)
            // SoA 3: ALL normalized rotations
            assertEquals(1f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            assertEquals(0f, bb.float, 1e-6f); assertEquals(1f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            // SoA 4: ALL sh_dc
            assertEquals(0.1f, bb.float, 1e-6f); assertEquals(0.2f, bb.float, 1e-6f); assertEquals(0.3f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            assertEquals(-0.1f, bb.float, 1e-6f); assertEquals(0.0f, bb.float, 1e-6f); assertEquals(0.5f, bb.float, 1e-6f); assertEquals(0f, bb.float, 1e-6f)
            // Remaining 2 * 12 * 16 bytes of sh_rest must all be zero.
            assertEquals(2 * 12 * 16, bb.remaining())
            while (bb.hasRemaining()) assertTrue(bb.float == 0f)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun laserInitUsesSemiTransparentDefaultOpacitiesAndCullsNearCameraFloaters() {
        val opts = LaserInit.Options()
        assertTrue("Laser initial opacity must be semi-transparent (<= 0.35), got ${opts.laserInitAlpha}", opts.laserInitAlpha <= 0.35f)
        assertTrue("MVS initial opacity must be low (<= 0.20), got ${opts.mvsInitAlpha}", opts.mvsInitAlpha <= 0.20f)
        assertTrue("Sparse background must be enabled by default", opts.includeSparse)

        // Check logit roundtrip for low initial opacity
        val logitMvs = LaserInit.logit(opts.mvsInitAlpha)
        val alphaBack = 1.0f / (1.0f + exp(-logitMvs))
        assertEquals(opts.mvsInitAlpha, alphaBack, 1e-5f)

        // Two cameras at (0, 0, 0) and (0.2, 0, 0); object cloud centered at z = 0.25 m
        val camCentres = doubleArrayOf(0.0, 0.0, 0.0, 0.2, 0.0, 0.0)
        val n = 64
        val xyzNxyz = FloatArray(n * 6)
        for (i in 0 until n) {
            xyzNxyz[i * 6] = 0.10f
            xyzNxyz[i * 6 + 1] = 0f
            xyzNxyz[i * 6 + 2] = 0.25f
        }
        val cloud = LaserMvsFusion.DenseCloud(xyzNxyz, ByteArray(n * 3), n, false)
        val clearance = LaserInit.computeNearCamClearance(cloud, camCentres, invScale = 1.0, options = opts)
        // Median distance to nearest camera is ~0.27 m -> 40% is ~0.108 m (strips 26 mm lens floaters, keeps 250 mm object!)
        assertTrue("Clearance should strip < 80 mm lens floaters, got $clearance", clearance >= 0.08)
        assertTrue("Clearance must preserve 250 mm object, got $clearance", clearance < 0.16)
        assertTrue(LaserInit.nearestCamDistSq(0.0, 0.0, 0.03, camCentres) < clearance * clearance)
        assertTrue(LaserInit.nearestCamDistSq(0.10, 0.0, 0.25, camCentres) > clearance * clearance)
    }

    @Test
    fun cross3dgsUndistortParsesFullOpencvK3AndFallsBackToScanJsonK3() {
        val dir = createTempDirectory("undistort-k3-test").toFile()
        try {
            val camsTxt = File(dir, "cameras.txt")
            camsTxt.writeText(
                "# Camera list\n" +
                    "1 FULL_OPENCV 4080 3060 2820.0 2818.0 2040.5 1530.5 0.06 -0.11 0.001 -0.002 0.0425 0 0 0\n" +
                    "2 OPENCV 1920 1440 1100.0 1098.0 960.5 720.5 -0.05 0.10 0.0005 -0.0004\n" +
                    "3 PINHOLE 640 480 500.0 500.0 320.5 240.5\n",
            )
            val parsed = Cross3dgsUndistort.readCamerasTxt(camsTxt)
            assertEquals(3, parsed.size)

            val c1 = parsed[1]!!
            assertEquals(2820.0, c1.fx, 1e-9)
            assertEquals(2040.0, c1.cx, 1e-9)
            assertEquals(1530.0, c1.cy, 1e-9)
            assertEquals(0.0425, c1.k3, 1e-9)
            assertTrue(c1.k3Explicit)

            val loaded = Scan.Loaded(
                cameras = listOf(
                    ScanCamera(0, "Wide", "0", null, 0, Intrinsics(4080, 3060, 2800.0, 2800.0, 2040.0, 1530.0, 0.05, -0.10, 0.0, 0.0, 0.01, true), null),
                    ScanCamera(1, "UW", "2", null, 0, Intrinsics(1920, 1440, 1090.0, 1090.0, 960.0, 720.0, -0.04, 0.09, 0.0, 0.0, -0.031, true), null),
                    ScanCamera(2, "Pinhole", "3", null, 0, Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.09, true), null),
                ),
                images = emptyList(),
            )
            val resolved = Cross3dgsUndistort.resolveCameraParams(loaded, parsed)
            // Cam 0 (FULL_OPENCV): keeps BA-refined k3 = 0.0425 (NOT overwritten by scan.json 0.01).
            assertEquals(0.0425, resolved[0]!!.k3, 1e-9)
            // Cam 1 (legacy 8-param OPENCV): falls back to scan.json k3 = -0.031 instead of 0.0.
            assertEquals(-0.031, resolved[1]!!.k3, 1e-9)
            // Cam 2 (PINHOLE): keeps zero distortion (must not inject scan.json k3).
            assertEquals(0.0, resolved[2]!!.k3, 1e-9)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun pipelineSettingsPacksAllFiveSfmOptionsAndPreservesNonPositiveDefaults() {
        val custom = PipelineSettings(
            sfmFeatureSide = 1800,
            sfmMaxFeatures = 7500,
            sfmMatchWindow = 14,
            sfmRatio = 0.75f,
            sfmMaxReproj = 3.25f,
            sfmMinTriAngle = 2.5f,
            sfmDense = true,
            sfmDenseMaxSide = 1280,
            sfmDenseMaxImages = 48,
            sfmRollingShutter = true,
        )
        val opts = custom.toNativeOptions(markerSizeMm = 50)
        assertEquals(PipelineSettings.OPT_COUNT, opts.size)
        assertEquals(1, opts[PipelineSettings.OPT_DENSE])
        assertEquals(1800, opts[PipelineSettings.OPT_FEATURE_MAX_SIDE])
        assertEquals(7500, opts[PipelineSettings.OPT_MAX_FEATURES])
        assertEquals(1280, opts[PipelineSettings.OPT_DENSE_MAX_SIDE])
        assertEquals(48, opts[PipelineSettings.OPT_MAX_DENSE_IMAGES])
        assertEquals(50, opts[PipelineSettings.OPT_MARKER_SIZE_MM])
        assertEquals(14, opts[PipelineSettings.OPT_MATCH_WINDOW])
        assertEquals(750, opts[PipelineSettings.OPT_RATIO_TEST_MILLI])
        assertEquals(3250, opts[PipelineSettings.OPT_MAX_REPROJ_MILLI])
        assertEquals(2500, opts[PipelineSettings.OPT_MIN_TRI_ANGLE_MILLI])
        assertEquals(PipelineSettings.ROLLING_SHUTTER_ON, opts[PipelineSettings.OPT_ROLLING_SHUTTER_MODE])

        val rsOff = custom.copy(sfmRollingShutter = false).toNativeOptions()
        assertEquals(PipelineSettings.ROLLING_SHUTTER_OFF, rsOff[PipelineSettings.OPT_ROLLING_SHUTTER_MODE])

        // Non-positive values & null rollingShutter map to 0 so jni_bridge.cpp preserves parallax::Options defaults.
        val defaults = PipelineSettings.packNativeOptions(
            matchWindow = -5,
            ratioTest = 0f,
            maxReprojError = -1f,
            minTriAngleDeg = Float.NaN,
            rollingShutter = null,
        )
        assertEquals(0, defaults[PipelineSettings.OPT_MATCH_WINDOW])
        assertEquals(0, defaults[PipelineSettings.OPT_RATIO_TEST_MILLI])
        assertEquals(0, defaults[PipelineSettings.OPT_MAX_REPROJ_MILLI])
        assertEquals(0, defaults[PipelineSettings.OPT_MIN_TRI_ANGLE_MILLI])
        assertEquals(PipelineSettings.ROLLING_SHUTTER_DEFAULT, defaults[PipelineSettings.OPT_ROLLING_SHUTTER_MODE])
    }

    @Test
    fun easyScanImportMergesUnpairedSinglesAndCopiesRoiExtras() {
        val entries = listOf(
            JSONObject().put("file", "r0_w.jpg").put("rig", 0),
            JSONObject().put("file", "r0_u.jpg").put("rig", 0),
            JSONObject().put("file", "s0.jpg").put("rig", -1),
            JSONObject().put("file", "s1.jpg").put("rig", -1),
            JSONObject().put("file", "r1_w.jpg").put("rig", 1),
            JSONObject().put("file", "r1_u.jpg").put("rig", 1),
            JSONObject().put("file", "s2.jpg").put("rig", -1),
            JSONObject().put("file", "s3.jpg").put("rig", -1),
        )
        // Budget 4 groups: keeps BOTH rig pairs (2 groups = 4 imgs) + 2 uniformly-sampled singles = 6 imgs in order.
        val picked = EasyScanImport.selectSplatEntries(entries, maxGroups = 4)
        val names = picked.map { it.getString("file") }
        assertEquals(6, names.size)
        assertTrue("Rig pair 0 must stay intact", "r0_w.jpg" in names && "r0_u.jpg" in names)
        assertTrue("Rig pair 1 must stay intact", "r1_w.jpg" in names && "r1_u.jpg" in names)
        assertEquals("Two unpaired singles must be merged into remaining budget", 2, names.count { it.startsWith("s") })

        val sessionDir = createTempDirectory("import-roi-src").toFile()
        val scanDir = createTempDirectory("import-roi-dst").toFile()
        try {
            File(sessionDir, "rough_mesh.ply").writeBytes(ByteArray(128) { 0x22 })
            File(sessionDir, "scan_box.json").writeText("""{"wx":0.0,"wy":0.0,"wz":0.4,"half_x":0.1,"half_y":0.1,"half_z":0.1}""")
            EasyScanImport.copySessionRoiExtras(sessionDir, Scan(scanDir))
            assertTrue(File(scanDir, "rough_mesh.ply").isFile)
            assertTrue(File(scanDir, "scan_box.json").isFile)
        } finally {
            sessionDir.deleteRecursively()
            scanDir.deleteRecursively()
        }
    }

    @Test
    fun npuMaskerGrabCutFallbackProjectsRoughMeshAndScanBoxAndFallsBackCentered() {
        val dir = createTempDirectory("grabcut-prior-test").toFile()
        try {
            val intr = Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
            val identityPose = doubleArrayOf(
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
            )

            // 1. No prior -> centered 72% GrabCut rect.
            val centered = NpuMasker.computeGrabCutRectPx(640, 480, null, identityPose, intr)
            assertEquals(640.0 * 0.14, centered[0].toDouble(), 2.0)
            assertEquals(480.0 * 0.14, centered[1].toDouble(), 2.0)
            assertTrue(centered[2] in 440..480)
            assertTrue(centered[3] in 330..360)

            // 2. scan_box.json off-center to the right (+0.15 m in X at z = 0.50 m -> u ~ 470, v ~ 240).
            File(dir, "scan_box.json").writeText(
                """{"schema":"easyscanner.scan_box.v1","wx":0.15,"wy":0.0,"wz":0.50,"half_x":0.05,"half_y":0.06,"half_z":0.05,"yaw_rad":0.0}""",
            )
            val boxPrior = NpuMasker.loadScenePrior(dir)
            assertNotNull(boxPrior)
            assertEquals("scan_box.json", boxPrior!!.source)
            val boxRect = NpuMasker.computeGrabCutRectPx(640, 480, boxPrior, identityPose, intr)
            val boxCenterX = boxRect[0] + boxRect[2] * 0.5
            assertTrue("Projected scan_box rect should be shifted right near u=470, got $boxCenterX", boxCenterX in 430.0..520.0)

            // 3. rough_mesh.ply takes priority over scan_box.json (27-byte binary PLY shifted left to x = -0.15 m).
            val plyFile = File(dir, "rough_mesh.ply")
            val pts = arrayOf(
                floatArrayOf(-0.20f, -0.06f, 0.50f),
                floatArrayOf(-0.10f, -0.06f, 0.50f),
                floatArrayOf(-0.20f, 0.06f, 0.50f),
                floatArrayOf(-0.10f, 0.06f, 0.50f),
                floatArrayOf(-0.15f, 0.00f, 0.45f),
            )
            val header = "ply\nformat binary_little_endian 1.0\nelement vertex ${pts.size}\n" +
                "property float x\nproperty float y\nproperty float z\n" +
                "property float nx\nproperty float ny\nproperty float nz\n" +
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
            val bb = ByteBuffer.allocate(pts.size * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (p in pts) {
                bb.putFloat(p[0]).putFloat(p[1]).putFloat(p[2])
                bb.putFloat(0f).putFloat(0f).putFloat(1f)
                bb.put(160.toByte()).put(200.toByte()).put(220.toByte())
            }
            FileOutputStream(plyFile).use { os ->
                os.write(header.toByteArray(Charsets.US_ASCII))
                os.write(bb.array())
            }
            val meshPrior = NpuMasker.loadScenePrior(dir)
            assertNotNull(meshPrior)
            assertEquals("rough_mesh.ply", meshPrior!!.source)
            val meshRect = NpuMasker.computeGrabCutRectPx(640, 480, meshPrior, identityPose, intr)
            val meshCenterX = meshRect[0] + meshRect[2] * 0.5
            assertTrue("Projected rough_mesh rect should be shifted left near u=170, got $meshCenterX", meshCenterX in 120.0..220.0)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun cross3dgsDefaultScheduleMatchesTrainingHorizonAndPaperEgSplatDefaults() {
        val eg4k = Cross3dgsTrainer.resolveDefaultSchedule(totalIters = 4000, useInLoopGpuEgSplat = true)
        assertEquals("maxSteps must match totalIters so means_lr decays to 0.01x", 4000, eg4k.maxSteps)
        assertTrue("GPU EGSplat must be enabled", eg4k.enableEgSplatGpu)
        assertEquals("Default egSupportMode must be auto (-1)", -1, eg4k.egSupportMode)
        assertEquals(0.12f, eg4k.egLambdaPrior, 1e-6f)
        assertEquals(0.12f, eg4k.egAnisotropyBeta, 1e-6f)
        assertEquals(4.0f, eg4k.egAnisotropyKappa, 1e-6f)
        assertEquals(0.06f, eg4k.egDepthTolScale, 1e-6f)
        assertEquals(3000, eg4k.mcmcRefineStop)
        assertEquals(200, eg4k.mcmcRefineEvery)
        assertEquals("EGSplat refresh must run in lockstep with MCMC", eg4k.mcmcRefineEvery, eg4k.egSupportEvery)
        assertEquals("Auto growth factor (0f) lets native trainer calibrate per view/init count", 0f, eg4k.mcmcGrowFactor, 1e-6f)
        assertEquals(0.0015f, eg4k.mcmcOpacityDecay, 1e-6f)
        assertTrue("Opacity decay must stop before refineStop so real surfaces recover full opacity", eg4k.mcmcOpacityDecayStop in eg4k.mcmcRefineStart until eg4k.mcmcRefineStop)
        assertTrue(eg4k.mcmcRefineStart in 200..500)
        assertTrue(eg4k.mcmcRefineStop > eg4k.mcmcRefineStart)

        val plain4k = Cross3dgsTrainer.resolveDefaultSchedule(totalIters = 4000, useInLoopGpuEgSplat = false)
        assertEquals("Non-EGSplat maxSteps must also match totalIters", 4000, plain4k.maxSteps)
        assertTrue(!plain4k.enableEgSplatGpu)

        val shortRun = Cross3dgsTrainer.resolveDefaultSchedule(totalIters = 1500, useInLoopGpuEgSplat = true)
        assertEquals(1500, shortRun.maxSteps)
        assertEquals(200, shortRun.mcmcRefineStart)
        assertEquals(1125, shortRun.mcmcRefineStop)
        assertEquals(150, shortRun.mcmcRefineEvery)
        assertEquals(150, shortRun.egSupportEvery)

        val telemetry = Cross3dgsTrainer.EgRunTelemetry(
            initLogLine = "EGSplat init(mode=0/auto-sparse): views=18 masked=0(png=0) maxScale=0.058 valid=92% low=50% tau=(0.18,0.44) meanEta=0.64 cooldownEvery=50 rho=0.70 (40ms)",
            lastLogLine = "EGSplat refresh@1950 n=52000 valid=88% low=52% tau=(0.16,0.42) meanEta=0.63 [attenuated=24200] (19ms)",
            attenuatedPasses = 6,
            lastAttenuatedCount = 24200,
        )
        val summary = Cross3dgsTrainer.formatEgSplatSummary(
            telemetry = telemetry,
            deadPruned = 8500,
            resultMessage = "Finished 2000/2000 in 38.42 s; L1 0.031200, PSNR 26.842 dB",
        )
        assertTrue(summary.contains("EGSplat v4 (sparse Q20/50)"))
        assertTrue(summary.contains("valid 88%"))
        assertTrue(summary.contains("gated 52%"))
        assertTrue(summary.contains("6× atten (24200)"))
        assertTrue(summary.contains("-8500 dead"))
        assertTrue(summary.contains("26.842 dB"))
    }

    @Test
    fun laserInitDenseSorRemovesMidAirConfettiWhileKeepingDenseSurface() {
        // Dense flat surface (1200 points on 20x20cm tabletop at z=0) + 120 isolated mid-air confetti points at z=+0.15..0.25m.
        val surfCount = 1200
        val airCount = 120
        val total = surfCount + airCount
        val xyz = FloatArray(total * 6)
        val rgb = ByteArray(total * 3)
        var idx = 0
        for (iy in 0 until 30) {
            for (ix in 0 until 40) {
                xyz[idx * 6] = -0.10f + ix * 0.005f
                xyz[idx * 6 + 1] = -0.075f + iy * 0.005f
                xyz[idx * 6 + 2] = 0.0f
                xyz[idx * 6 + 5] = 1.0f
                rgb[idx * 3] = 180.toByte(); rgb[idx * 3 + 1] = 140.toByte(); rgb[idx * 3 + 2] = 90.toByte()
                idx++
            }
        }
        for (k in 0 until airCount) {
            // Spread isolated confetti across empty air 15-35 cm above the surface.
            xyz[idx * 6] = -0.18f + ((k * 37) % 100) * 0.0036f
            xyz[idx * 6 + 1] = -0.18f + ((k * 53) % 100) * 0.0036f
            xyz[idx * 6 + 2] = 0.14f + (k % 20) * 0.011f
            xyz[idx * 6 + 5] = 1.0f
            idx++
        }
        val raw = LaserMvsFusion.DenseCloud(xyz, rgb, total, true)
        val clean = LaserInit.filterDenseOutliers(raw)
        var surfKept = 0
        var airKept = 0
        for (i in 0 until clean.count) {
            if (clean.xyzNxyz[i * 6 + 2] < 0.05f) surfKept++ else airKept++
        }
        assertTrue("Dense SOR must preserve >= 95% of real surface points, got $surfKept/$surfCount", surfKept >= 1140)
        assertTrue("Dense SOR must strip >= 85% of isolated mid-air confetti, got $airKept/$airCount", airKept <= 18)
    }

    @Test
    fun diffMvsBundledModelAssetsExistWithValidTfliteMagic() {
        assertEquals(6, DiffMvsAssets.MODEL_FILES.size)
        val assetsDir = File("src/main/assets/diffmvs")
        assertTrue("Expected bundled CasDiffMVS assets dir at ${assetsDir.absolutePath}", assetsDir.isDirectory)
        var totalBytes = 0L
        for (name in DiffMvsAssets.MODEL_FILES) {
            val f = File(assetsDir, name)
            assertTrue("Missing CasDiffMVS TFLite model: $name", f.isFile && f.length() > 1024L)
            val header = ByteArray(8)
            f.inputStream().use { assertEquals(8, it.read(header)) }
            val magic = String(header, 4, 4, Charsets.US_ASCII)
            assertEquals("Expected TFL3 flatbuffer magic in $name", "TFL3", magic)
            totalBytes += f.length()
        }
        assertTrue("Expected compact CasDiffMVS bundle (< 6 MB), got $totalBytes bytes", totalBytes in 2_000_000L..6_000_000L)
    }
}
