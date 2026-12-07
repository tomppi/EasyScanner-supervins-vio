package com.tomppi.splatproto

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.cos
import kotlin.math.sin

class LaserMvsFusionTest {

    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun interpolatePoseMovesCentreLinearlyAndSlerpsRotation() {
        // Pose A: identity at C = (0, 0, 0)
        val qa = doubleArrayOf(1.0, 0.0, 0.0, 0.0)
        val a = LaserMvsFusion.CameraPose(LaserMvsFusion.quatToMat(qa), doubleArrayOf(0.0, 0.0, 0.0), qa)

        // Pose B: 90 deg rotation about Z, world camera centre at C = (2, 0, 0) => t = -R * C
        val ang = Math.PI / 2.0
        val qb = doubleArrayOf(cos(ang / 2.0), 0.0, 0.0, sin(ang / 2.0))
        val rb = LaserMvsFusion.quatToMat(qb)
        val cb = doubleArrayOf(2.0, 0.0, 0.0)
        val tb = doubleArrayOf(
            -(rb[0] * cb[0] + rb[1] * cb[1] + rb[2] * cb[2]),
            -(rb[3] * cb[0] + rb[4] * cb[1] + rb[5] * cb[2]),
            -(rb[6] * cb[0] + rb[7] * cb[1] + rb[8] * cb[2]),
        )
        val b = LaserMvsFusion.CameraPose(rb, tb, qb)

        val mid = LaserMvsFusion.interpolatePose(a, b, 0.5)
        val cm = mid.centre()
        assertEquals(1.0, cm[0], 1e-6)
        assertEquals(0.0, cm[1], 1e-6)
        assertEquals(0.0, cm[2], 1e-6)

        // Rotation angle at midpoint must be 45 degrees about Z.
        val expectedW = cos(Math.PI / 8.0)
        assertEquals(expectedW, kotlin.math.abs(mid.q[0]), 1e-6)
    }

    @Test
    fun estimateLaserScaleRecoversKnownMetricScaleFactor() {
        val intr = Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val q = doubleArrayOf(1.0, 0.0, 0.0, 0.0)
        val pose = LaserMvsFusion.CameraPose(LaserMvsFusion.quatToMat(q), doubleArrayOf(0.0, 0.0, 0.0), q)

        // Suppose MVS world has a plane at z = 0.50 m, while true metric laser measures z = 0.75 m.
        // True scale factor should be 0.75 / 0.50 = 1.50.
        val gridCount = 20 * 20
        val worldXyz = FloatArray(gridCount * 6)
        val laserCamM = FloatArray(gridCount * 3)
        var k = 0
        for (iy in 0 until 20) {
            for (ix in 0 until 20) {
                val u = 160.0 + ix * 16.0
                val v = 120.0 + iy * 12.0
                val rx = (u - intr.cx) / intr.fx
                val ry = (v - intr.cy) / intr.fy
                val zMvs = 0.50
                val zLaser = 0.75
                worldXyz[k * 6] = (rx * zMvs).toFloat()
                worldXyz[k * 6 + 1] = (ry * zMvs).toFloat()
                worldXyz[k * 6 + 2] = zMvs.toFloat()
                worldXyz[k * 6 + 5] = -1f
                laserCamM[k * 3] = (rx * zLaser).toFloat()
                laserCamM[k * 3 + 1] = (ry * zLaser).toFloat()
                laserCamM[k * 3 + 2] = zLaser.toFloat()
                k++
            }
        }
        val lf = LaserMvsFusion.LaserFrame(0, 1_000_000L, pose, laserCamM, null, pose)
        val scale = LaserMvsFusion.estimateLaserScale(listOf(lf), worldXyz, 6, gridCount, intr)
        assertEquals(1.5, scale, 0.03)
    }

    @Test
    fun readParallaxPlyAndLaserInitProduceValidBinaryOutputs() {
        val scanDir = tmp.newFolder("scan-test")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        // Write a 3-point binary dense.ply (Parallax 27-byte format).
        val densePly = File(scanDir, "dense.ply")
        val hdr = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex 3\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        FileOutputStream(densePly).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val bb = ByteBuffer.allocate(3 * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until 3) {
                bb.putFloat(i * 0.1f); bb.putFloat(0.2f); bb.putFloat(0.5f)
                bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(-1f)
                bb.put((50 + i * 20).toByte()); bb.put(120.toByte()); bb.put(200.toByte())
            }
            os.write(bb.array())
        }
        val cloud = LaserMvsFusion.readParallaxPly(densePly)
        assertNotNull(cloud)
        assertEquals(3, cloud!!.count)
        assertTrue(cloud.hasNormals)
        assertEquals(0.2f, cloud.xyzNxyz[1], 1e-6f)
        assertEquals(-1f, cloud.xyzNxyz[5], 1e-6f)
        assertEquals(70, cloud.rgb[3].toInt() and 0xFF)

        // Write COLMAP cameras.txt + images.txt with 2 keyframes (frame 0 at x=0, frame 10 at x=0.2 m).
        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")
        File(sparseDir, "images.txt").writeText(
            "1 1 0 0 0 0 0 0 1 f00000.jpg\n\n" +
                "2 1 0 0 0 -0.2 0 0 1 f00010.jpg\n\n",
        )
        // Laser frame at frame 5 (halfway between frame 0 and frame 10 => camera centre x = 0.1 m).
        val f5 = File(hybridLaserDir, "f00005.f32")
        val lbb = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        lbb.putFloat(0f); lbb.putFloat(0f); lbb.putFloat(500f) // 0.5 m in front of camera
        f5.writeBytes(lbb.array())

        val hybridJson = JSONObject()
            .put(
                "images",
                JSONArray()
                    .put(JSONObject().put("file", "f00000.jpg").put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L))
                    .put(JSONObject().put("file", "f00010.jpg").put("frame", 10).put("sensor_timestamp_ns", 2_000_000_000L)),
            )
            .put(
                "laser_frames",
                JSONArray()
                    .put(JSONObject().put("frame", 5).put("sensor_timestamp_ns", 1_500_000_000L).put("laser", "hybrid/laser/f00005.f32")),
            )
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val initPly = File(scanDir, "init.ply")
        assertTrue(LaserInit.build(Scan(scanDir), initPly))
        assertTrue(initPly.isFile && initPly.length() > 100L)

        // Verify LaserInit -> Cross3dgsCheckpoint round-trip includes 1 laser + 3 dense MVS points,
        // placing frame 5's laser point at world (0.1, 0.0, 0.5).
        val chk = File(scanDir, "init.d3gs")
        assertTrue(Cross3dgsCheckpoint.fromPly(initPly, chk))
        assertEquals(4, Cross3dgsCheckpoint.readCount(chk))
        val cb = ByteBuffer.wrap(chk.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        // Header is 16 bytes; first Gaussian mean (laser point: x, y, z, pad) is at offset 16.
        assertEquals(0.1f, cb.getFloat(16), 1e-4f)
        assertEquals(0.0f, cb.getFloat(20), 1e-4f)
        assertEquals(0.5f, cb.getFloat(24), 1e-4f)
        // Tight laser linear scale (0.0014 m) sits in scales_opacity right after 4 means (offset 16 + 4*16 = 80).
        assertEquals(0.0014f, cb.getFloat(80), 1e-5f)
    }

    @Test
    fun estimateLaserScaleHandlesLargeColmapScaleFactor() {
        val intr = Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val q = doubleArrayOf(1.0, 0.0, 0.0, 0.0)
        val pose = LaserMvsFusion.CameraPose(LaserMvsFusion.quatToMat(q), doubleArrayOf(0.0, 0.0, 0.0), q)

        // COLMAP arbitrary scale is 8x smaller than metric (z_colmap = 0.10, z_laser = 0.80 => scale = 8.0).
        val gridCount = 20 * 20
        val worldXyz = FloatArray(gridCount * 6)
        val laserCamM = FloatArray(gridCount * 3)
        var k = 0
        for (iy in 0 until 20) {
            for (ix in 0 until 20) {
                val u = 160.0 + ix * 16.0
                val v = 120.0 + iy * 12.0
                val rx = (u - intr.cx) / intr.fx
                val ry = (v - intr.cy) / intr.fy
                val zColmap = 0.10
                val zLaser = 0.80
                worldXyz[k * 6] = (rx * zColmap).toFloat()
                worldXyz[k * 6 + 1] = (ry * zColmap).toFloat()
                worldXyz[k * 6 + 2] = zColmap.toFloat()
                laserCamM[k * 3] = (rx * zLaser).toFloat()
                laserCamM[k * 3 + 1] = (ry * zLaser).toFloat()
                laserCamM[k * 3 + 2] = zLaser.toFloat()
                k++
            }
        }
        val lf = LaserMvsFusion.LaserFrame(0, 1_000_000L, pose, laserCamM, null, pose)
        val scale = LaserMvsFusion.estimateLaserScale(listOf(lf), worldXyz, 6, gridCount, intr)
        assertEquals(8.0, scale, 0.15)
    }

    @Test
    fun laserInitAppliesEstimatedColmapScaleToMetricLaserPoints() {
        val scanDir = tmp.newFolder("scan-scaled")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        File(scanDir, "images").mkdirs()
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        // COLMAP world is at 0.5x metric scale: dense plane sits at z = 0.25 while metric laser reads z = 0.50 m.
        val count = 100
        val densePly = File(scanDir, "dense.ply")
        val hdr = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex $count\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        val lbb = ByteBuffer.allocate(count * 12).order(ByteOrder.LITTLE_ENDIAN)
        FileOutputStream(densePly).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val bb = ByteBuffer.allocate(count * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (iy in 0 until 10) {
                for (ix in 0 until 10) {
                    val u = 220.0 + ix * 20.0
                    val v = 140.0 + iy * 20.0
                    val rx = (u - 320.0) / 500.0
                    val ry = (v - 240.0) / 500.0
                    bb.putFloat((rx * 0.25).toFloat()); bb.putFloat((ry * 0.25).toFloat()); bb.putFloat(0.25f)
                    bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(-1f)
                    bb.put(180.toByte()); bb.put(180.toByte()); bb.put(180.toByte())
                    // Laser stored in millimetres at z = 500 mm (0.50 m).
                    lbb.putFloat((rx * 500.0).toFloat()); lbb.putFloat((ry * 500.0).toFloat()); lbb.putFloat(500f)
                }
            }
            os.write(bb.array())
        }
        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")
        File(sparseDir, "images.txt").writeText("1 1 0 0 0 0 0 0 1 f00000.jpg\n\n")
        File(hybridLaserDir, "f00000.f32").writeBytes(lbb.array())
        val hybridJson = JSONObject()
            .put("images", JSONArray().put(JSONObject().put("file", "f00000.jpg").put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L)))
            .put("laser_frames", JSONArray().put(JSONObject().put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L).put("laser", "hybrid/laser/f00000.f32")))
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val initPly = File(scanDir, "init.ply")
        assertTrue(LaserInit.build(Scan(scanDir), initPly))
        val chk = File(scanDir, "init.d3gs")
        assertTrue(Cross3dgsCheckpoint.fromPly(initPly, chk))
        // Combined seed includes both BA-scaled laser points AND dense MVS points.
        assertEquals(count * 2, Cross3dgsCheckpoint.readCount(chk))
        val cb = ByteBuffer.wrap(chk.readBytes()).order(ByteOrder.LITTLE_ENDIAN)
        // Z of first Gaussian (laser) must land at COLMAP's 0.25 (not metric 0.50)!
        assertEquals(0.25f, cb.getFloat(24), 0.01f)
        // Z of dense MVS Gaussian (index = count) also lands at COLMAP's 0.25!
        assertEquals(0.25f, cb.getFloat(16 + count * 16 + 8), 0.01f)
    }

    private fun poseFromCentreAndYawZ(cx: Double, cy: Double, cz: Double, yawRad: Double): LaserMvsFusion.CameraPose {
        val q = doubleArrayOf(cos(yawRad / 2.0), 0.0, 0.0, sin(yawRad / 2.0))
        val r = LaserMvsFusion.quatToMat(q)
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        return LaserMvsFusion.CameraPose(r, t, q)
    }

    private fun poseToRowMajor16(p: LaserMvsFusion.CameraPose): String = listOf(
        p.r[0], p.r[1], p.r[2], p.t[0],
        p.r[3], p.r[4], p.r[5], p.t[1],
        p.r[6], p.r[7], p.r[8], p.t[2],
        0.0, 0.0, 0.0, 1.0,
    ).joinToString(" ")

    @Test
    fun vioAnchoredInterpolationRecoversCurvedMotionUnderArbitraryWorldOffset() {
        // True camera follows a curved arc in BA world:
        //   A (t=0): C=(0.0, 0.0, 0.0), yaw=0
        //   M (t=0.5): C=(0.10, 0.08, 0.02), yaw=20 deg  <-- 8 cm curved detour off the straight chord!
        //   B (t=1): C=(0.20, 0.0, 0.0), yaw=30 deg
        val baA = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        val baMTrue = poseFromCentreAndYawZ(0.10, 0.08, 0.02, Math.toRadians(20.0))
        val baB = poseFromCentreAndYawZ(0.20, 0.0, 0.0, Math.toRadians(30.0))

        // VIO observes the exact same motion in a completely different world frame:
        // rotated 90 deg around Z and shifted by (+1.5, -2.0, +0.4) m!
        val qWorld = doubleArrayOf(cos(Math.PI / 4.0), 0.0, 0.0, sin(Math.PI / 4.0))
        val rw = LaserMvsFusion.quatToMat(qWorld)
        fun toVioWorld(ba: LaserMvsFusion.CameraPose): LaserMvsFusion.CameraPose {
            // R_vio = R_ba * R_w, C_vio = R_w^T * C_ba + origin
            val rVio = DoubleArray(9)
            for (i in 0 until 3) for (j in 0 until 3) {
                rVio[i * 3 + j] = ba.r[i * 3] * rw[j] + ba.r[i * 3 + 1] * rw[3 + j] + ba.r[i * 3 + 2] * rw[6 + j]
            }
            val c = ba.centre()
            val cv = doubleArrayOf(
                rw[0] * c[0] + rw[3] * c[1] + rw[6] * c[2] + 1.5,
                rw[1] * c[0] + rw[4] * c[1] + rw[7] * c[2] - 2.0,
                rw[2] * c[0] + rw[5] * c[1] + rw[8] * c[2] + 0.4,
            )
            val tVio = doubleArrayOf(
                -(rVio[0] * cv[0] + rVio[1] * cv[1] + rVio[2] * cv[2]),
                -(rVio[3] * cv[0] + rVio[4] * cv[1] + rVio[5] * cv[2]),
                -(rVio[6] * cv[0] + rVio[7] * cv[1] + rVio[8] * cv[2]),
            )
            return LaserMvsFusion.CameraPose(rVio, tVio, LaserMvsFusion.matToQuat(rVio))
        }

        val vioA = toVioWorld(baA)
        val vioM = toVioWorld(baMTrue)
        val vioB = toVioWorld(baB)

        val recovered = LaserMvsFusion.interpolatePoseVioAnchored(baA, baB, vioA, vioB, vioM, 0.5, 1.0)
        assertNotNull(recovered)
        val cm = recovered!!.centre()
        // Curved detour (0.10, 0.08, 0.02) recovered to sub-micron accuracy (linear SLERP would give y=0.00!).
        assertEquals(0.10, cm[0], 1e-6)
        assertEquals(0.08, cm[1], 1e-6)
        assertEquals(0.02, cm[2], 1e-6)
        for (i in 0 until 9) assertEquals(baMTrue.r[i], recovered.r[i], 1e-6)
    }

    @Test
    fun vioAnchoredInterpolationRejectsCorruptedVioJumpAndFallsBackInLoader() {
        val baA = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        val baB = poseFromCentreAndYawZ(0.10, 0.0, 0.0, 0.0)
        // VIO suffered a 45-degree glitch between A and B -> sanity gate must return null.
        val vioA = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        val vioM = poseFromCentreAndYawZ(0.05, 0.0, 0.0, Math.toRadians(22.0))
        val vioB = poseFromCentreAndYawZ(0.10, 0.0, 0.0, Math.toRadians(45.0))
        val rejected = LaserMvsFusion.interpolatePoseVioAnchored(baA, baB, vioA, vioB, vioM, 0.5, 1.0)
        assertEquals(null, rejected)
    }

    @Test
    fun loadBaLaserFramesUsesVioAnchoringForIntermediateLaserFrames() {
        val scanDir = tmp.newFolder("scan-vio-anchor")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        File(scanDir, "images").mkdirs()
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        val ba0 = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        val ba5True = poseFromCentreAndYawZ(0.10, 0.06, 0.0, 0.0) // 6 cm curved arc off chord
        val ba10 = poseFromCentreAndYawZ(0.20, 0.0, 0.0, 0.0)

        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")
        File(sparseDir, "images.txt").writeText(
            "1 1 0 0 0 0 0 0 1 f00000.jpg\n\n" +
                "2 1 0 0 0 -0.2 0 0 1 f00010.jpg\n\n",
        )
        val f5 = File(hybridLaserDir, "f00005.f32")
        val lbb = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        lbb.putFloat(0f); lbb.putFloat(0f); lbb.putFloat(400f)
        f5.writeBytes(lbb.array())

        val hybridJson = JSONObject()
            .put(
                "images",
                JSONArray()
                    .put(JSONObject().put("file", "f00000.jpg").put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L).put("vio_pose16", poseToRowMajor16(ba0)))
                    .put(JSONObject().put("file", "f00010.jpg").put("frame", 10).put("sensor_timestamp_ns", 2_000_000_000L).put("vio_pose16", poseToRowMajor16(ba10))),
            )
            .put(
                "laser_frames",
                JSONArray()
                    .put(JSONObject().put("frame", 5).put("sensor_timestamp_ns", 1_500_000_000L).put("laser", "hybrid/laser/f00005.f32").put("vio_pose16", poseToRowMajor16(ba5True))),
            )
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val poses = LaserMvsFusion.readColmapPoses(File(sparseDir, "images.txt"))!!
        val frames = LaserMvsFusion.loadBaLaserFramesTyped(Scan(scanDir), poses, scale = 1.0, vioToPoseScale = 1.0)
        assertEquals(1, frames.size)
        assertTrue("intermediate frame with valid VIO must be VIO-anchored", frames[0].vioAnchored)
        val c = frames[0].pose.centre()
        assertEquals(0.10, c[0], 1e-5)
        assertEquals(0.06, c[1], 1e-5)
        assertEquals(0.0, c[2], 1e-5)
    }

    @Test
    fun filterLaserFramesByMasksRemovesBackgroundLaserAndKeepsObject() {
        val intr = Intrinsics(100, 100, 100.0, 100.0, 50.0, 50.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val identity = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        // Mask with foreground circle/box at centre x in [30..70], y in [30..70].
        val mask = ByteArray(100 * 100) { idx ->
            val x = idx % 100
            val y = idx / 100
            if (x in 30..70 && y in 30..70) 1 else 0
        }
        val views = listOf(LaserMvsFusion.MaskView(identity, mask, 100, 100))

        // Build 60 foreground points (u=50, v=50 => x=0, y=0, z=0.5) and 40 background desk points (u=10, v=50 => x=-0.2, y=0, z=0.5).
        val pts = FloatArray((60 + 40) * 3)
        for (i in 0 until 60) {
            pts[i * 3] = 0.0f
            pts[i * 3 + 1] = 0.0f
            pts[i * 3 + 2] = 0.5f
        }
        for (i in 60 until 100) {
            pts[i * 3] = -0.2f
            pts[i * 3 + 1] = 0.0f
            pts[i * 3 + 2] = 0.5f
        }
        val lf = LaserMvsFusion.LaserFrame(0, 1_000_000L, identity, pts, null, identity)
        val (filtered, applied) = LaserMvsFusion.filterLaserFramesByMasks(listOf(lf), views, intr)
        assertTrue("mask filter must be applied when foreground points survive", applied)
        assertEquals(1, filtered.size)
        assertEquals(60, filtered[0].pointsCamM.size / 3)
    }

    @Test
    fun pickCleanestRgbAvoidsRedAndGreenLaserGlareAndWhiteCore() {
        val redLaser = 0xFF1A14
        val greenLaser = 0x18FF20
        val blownWhite = 0xFFFFFF
        val naturalWood = 0x8A6C52

        assertTrue(LaserMvsFusion.laserGlareScore(redLaser) > 150)
        assertTrue(LaserMvsFusion.laserGlareScore(greenLaser) > 150)
        assertTrue(LaserMvsFusion.laserGlareScore(blownWhite) >= 120)
        assertEquals(0, LaserMvsFusion.laserGlareScore(naturalWood))
        assertEquals(naturalWood, LaserMvsFusion.pickCleanestRgb(intArrayOf(redLaser, blownWhite, naturalWood)))
        assertEquals(naturalWood, LaserMvsFusion.pickCleanestRgb(intArrayOf(greenLaser, naturalWood, redLaser)))
    }

    @Test
    fun loadBaLaserFramesBridgesWide150FrameGapBetweenHdStills() {
        val scanDir = tmp.newFolder("scan-hd-wide-gap")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        File(imagesDir, "s0000.jpg").writeBytes(byteArrayOf(1, 2, 3))
        File(imagesDir, "s0001.jpg").writeBytes(byteArrayOf(1, 2, 3))
        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 2048 1536 1600 1600 1024 768\n")
        File(sparseDir, "images.txt").writeText(
            "1 1 0 0 0 0 0 0 1 s0000.jpg\n\n" +
                "2 1 0 0 0 -0.2 0 0 1 s0001.jpg\n\n",
        )
        val f75 = File(hybridLaserDir, "f00075.f32")
        val lbb = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        lbb.putFloat(0f); lbb.putFloat(0f); lbb.putFloat(400f)
        f75.writeBytes(lbb.array())

        val ba0 = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        val ba75 = poseFromCentreAndYawZ(0.10, 0.04, 0.0, 0.0)
        val ba150 = poseFromCentreAndYawZ(0.20, 0.0, 0.0, 0.0)

        val hybridJson = JSONObject()
            .put(
                "images",
                JSONArray()
                    .put(JSONObject().put("file", "s0000.jpg").put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L).put("vio_pose16", poseToRowMajor16(ba0)))
                    .put(JSONObject().put("file", "s0001.jpg").put("frame", 150).put("sensor_timestamp_ns", 6_000_000_000L).put("vio_pose16", poseToRowMajor16(ba150))),
            )
            .put(
                "laser_frames",
                JSONArray()
                    .put(JSONObject().put("frame", 75).put("sensor_timestamp_ns", 3_500_000_000L).put("laser", "hybrid/laser/f00075.f32").put("vio_pose16", poseToRowMajor16(ba75))),
            )
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val poses = LaserMvsFusion.readColmapPoses(File(sparseDir, "images.txt"))!!
        val frames = LaserMvsFusion.loadBaLaserFramesTyped(Scan(scanDir), poses, scale = 1.0, vioToPoseScale = 1.0)
        assertEquals("wide 150-frame gap between HD stills must still resolve laser frame", 1, frames.size)
        assertTrue(frames[0].vioAnchored)
        assertEquals(2, frames[0].colorSources.size)
        val c = frames[0].pose.centre()
        assertEquals(0.10, c[0], 1e-5)
        assertEquals(0.04, c[1], 1e-5)
    }

    @Test
    fun pipelineSettingsDefaultsUseMaximumQualitySpec() {
        val s = PipelineSettings()
        assertEquals(1600, s.sfmFeatureSide)
        assertEquals(6000, s.sfmMaxFeatures)
        assertEquals(1280, s.sfmDenseMaxSide)
        assertEquals(64, s.sfmDenseMaxImages)
        assertEquals(960, s.maxResolution)
        assertEquals(0.5f, s.fusionVoxelMm, 1e-6f)
    }

    @Test
    fun readCross3dgsSurfelsExtractsMetricCameraOrientedSurfelsAndDropsFloaters() {
        val splatPly = tmp.newFile("trained-splat.ply")
        val validCount = 20
        val transparentCount = 5
        val giantCount = 3
        val total = validCount + transparentCount + giantCount
        val header = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex $total\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float scale_0\nproperty float scale_1\nproperty float scale_2\n" +
            "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n" +
            "property float opacity\n" +
            "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n" +
            "end_header\n"
        val logTangent = kotlin.math.ln(0.002f) // 2 mm in COLMAP -> 4 mm at laserScale=2.0 (> 1.2 * 0.5 mm voxel)
        val logNormal = kotlin.math.ln(0.0002f) // shortest axis is local Z
        val logGiant = kotlin.math.ln(0.25f)    // 0.5 m at laserScale=2.0 -> rejected giant fog
        val shRed = ((200f / 255f) - 0.5f) / 0.28209479f
        val shGrn = ((100f / 255f) - 0.5f) / 0.28209479f
        val shBlu = ((50f / 255f) - 0.5f) / 0.28209479f

        FileOutputStream(splatPly).use { os ->
            os.write(header.toByteArray(Charsets.US_ASCII))
            val bb = ByteBuffer.allocate(total * 14 * 4).order(ByteOrder.LITTLE_ENDIAN)
            // 20 flat opaque Gaussians on a wall at COLMAP z = 0.25 (identity quat -> local +Z points away from cam)
            for (i in 0 until validCount) {
                val x = -0.05f + (i % 5) * 0.025f
                val y = -0.04f + (i / 5) * 0.025f
                bb.putFloat(x); bb.putFloat(y); bb.putFloat(0.25f)
                bb.putFloat(logTangent); bb.putFloat(logTangent); bb.putFloat(logNormal)
                bb.putFloat(1f); bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
                bb.putFloat(2.5f) // sigmoid(2.5) ~ 0.92
                bb.putFloat(shRed); bb.putFloat(shGrn); bb.putFloat(shBlu)
            }
            // 5 transparent Gaussians -> must be dropped
            for (i in 0 until transparentCount) {
                bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0.25f)
                bb.putFloat(logTangent); bb.putFloat(logTangent); bb.putFloat(logNormal)
                bb.putFloat(1f); bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
                bb.putFloat(-4.0f) // sigmoid(-4) ~ 0.018
                bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
            }
            // 3 giant fog Gaussians -> must be dropped by scale filter
            for (i in 0 until giantCount) {
                bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0.25f)
                bb.putFloat(logGiant); bb.putFloat(logGiant); bb.putFloat(logGiant)
                bb.putFloat(1f); bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
                bb.putFloat(2.5f)
                bb.putFloat(0f); bb.putFloat(0f); bb.putFloat(0f)
            }
            os.write(bb.array())
        }

        // Camera at origin looking along +Z (R = I, t = 0).
        val camPose = LaserMvsFusion.CameraPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
        )
        val intr = Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val surfels = LaserMvsFusion.readCross3dgsSurfels(
            splatPly = splatPly,
            poses = mapOf("f0.jpg" to camPose),
            intr = intr,
            laserScale = 2.0,
            maskViews = emptyList(),
            voxelM = 0.0005f,
        )
        assertNotNull(surfels)
        // Each of the 20 valid flat Gaussians expands into center + 4 tangent disk samples = 100 surfels.
        assertEquals(validCount * 5, surfels!!.count)
        assertTrue(surfels.hasNormals)
        for (i in 0 until surfels.count) {
            val z = surfels.xyzNxyz[i * 6 + 2]
            val nz = surfels.xyzNxyz[i * 6 + 5]
            // Metric Z = 0.25 * laserScale(2.0) = 0.50 m
            assertEquals(0.50f, z, 1e-4f)
            // Normal flipped to point outward toward the camera at origin (0, 0, 0) -> nz = -1
            assertTrue("expected camera-facing normal nz < -0.95, got $nz", nz < -0.95f)
        }
        assertEquals(200, surfels.rgb[0].toInt() and 0xFF)
        assertEquals(100, surfels.rgb[1].toInt() and 0xFF)
        assertEquals(50, surfels.rgb[2].toInt() and 0xFF)
    }

    @Test
    fun loadBaLaserFramesTreatsMetricBoardPoseAsMetresNotMillimetres() {
        val scanDir = tmp.newFolder("scan-metric-board-pose")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        File(imagesDir, "s0000.jpg").writeBytes(byteArrayOf(1, 2, 3))
        File(imagesDir, "s0001.jpg").writeBytes(byteArrayOf(1, 2, 3))
        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")

        // Camera starts far from VIO origin (0.30, 0.20, 0.0) so a 0.001x bug teleports by >30 cm!
        val ba0 = poseFromCentreAndYawZ(0.30, 0.20, 0.0, 0.0)
        val ba50 = poseFromCentreAndYawZ(0.40, 0.28, 0.0, 0.0) // 8 cm curved detour
        val ba100 = poseFromCentreAndYawZ(0.50, 0.20, 0.0, 0.0)

        fun colmapRow(id: Int, p: LaserMvsFusion.CameraPose, name: String): String =
            "$id ${p.q[0]} ${p.q[1]} ${p.q[2]} ${p.q[3]} ${p.t[0]} ${p.t[1]} ${p.t[2]} 1 $name\n\n"
        File(sparseDir, "images.txt").writeText(
            colmapRow(1, ba0, "s0000.jpg") + colmapRow(2, ba100, "s0001.jpg"),
        )
        val f50 = File(hybridLaserDir, "f00050.f32")
        val lbb = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        lbb.putFloat(0f); lbb.putFloat(0f); lbb.putFloat(400f)
        f50.writeBytes(lbb.array())

        // Mirrors real EasyScanner HD Fusion hybrid.json: images have vio_pose16 + board_pose16 (metres),
        // while intermediate laser_frames have vio_pose16=null and metric VIO in board_pose16!
        val hybridJson = JSONObject()
            .put(
                "images",
                JSONArray()
                    .put(
                        JSONObject().put("file", "s0000.jpg").put("frame", 0).put("sensor_timestamp_ns", 1_000_000_000L)
                            .put("vio_pose16", poseToRowMajor16(ba0)).put("board_pose16", poseToRowMajor16(ba0)),
                    )
                    .put(
                        JSONObject().put("file", "s0001.jpg").put("frame", 100).put("sensor_timestamp_ns", 4_000_000_000L)
                            .put("vio_pose16", poseToRowMajor16(ba100)).put("board_pose16", poseToRowMajor16(ba100)),
                    ),
            )
            .put(
                "laser_frames",
                JSONArray()
                    .put(
                        JSONObject().put("frame", 50).put("sensor_timestamp_ns", 2_500_000_000L)
                            .put("laser", "hybrid/laser/f00050.f32")
                            .put("board_pose16", poseToRowMajor16(ba50))
                            .put("vio_pose16", JSONObject.NULL),
                    ),
            )
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val poses = LaserMvsFusion.readColmapPoses(File(sparseDir, "images.txt"))!!
        val frames = LaserMvsFusion.loadBaLaserFramesTyped(Scan(scanDir), poses, scale = 1.0, vioToPoseScale = 1.0)
        assertEquals(1, frames.size)
        assertTrue("intermediate metric board_pose16 frame must be VIO-anchored", frames[0].vioAnchored)
        val c = frames[0].pose.centre()
        assertEquals(0.40, c[0], 1e-4)
        assertEquals(0.28, c[1], 1e-4)
        assertEquals(0.00, c[2], 1e-4)
    }

    @Test
    fun surfaceGateKeepsOnObjectLaserAndDropsStrayPointsAndDriftedFrames() {
        // Build a 600-point BA dense surface patch at z = 0.40 m, x in [-0.05..0.05], y in [-0.05..0.05].
        val count = 600
        val xyzNxyz = FloatArray(count * 6)
        val rgb = ByteArray(count * 3)
        for (i in 0 until count) {
            val ix = i % 30
            val iy = i / 30
            xyzNxyz[i * 6] = -0.05f + ix * (0.10f / 29f)
            xyzNxyz[i * 6 + 1] = -0.05f + iy * (0.10f / 19f)
            xyzNxyz[i * 6 + 2] = 0.40f
            xyzNxyz[i * 6 + 5] = -1f
        }
        val dense = LaserMvsFusion.DenseCloud(xyzNxyz, rgb, count, true)
        val idPose = LaserMvsFusion.CameraPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
            doubleArrayOf(1.0, 0.0, 0.0, 0.0),
        )
        // Good frame: 8 points on object (z=0.402 m) + 2 far-table points (y=0.35 m) -> keeps the 8 on-object pts!
        val goodPts = FloatArray(10 * 3)
        for (i in 0 until 8) {
            goodPts[i * 3] = 0f; goodPts[i * 3 + 1] = -0.02f + i * 0.005f; goodPts[i * 3 + 2] = 0.402f
        }
        goodPts[8 * 3] = 0f; goodPts[8 * 3 + 1] = 0.35f; goodPts[8 * 3 + 2] = 0.40f
        goodPts[9 * 3] = 0f; goodPts[9 * 3 + 1] = -0.35f; goodPts[9 * 3 + 2] = 0.40f

        // Drifted frame: 9 points 8 cm off the object (z=0.48 m) + 1 accidental hit -> entire frame rejected!
        val driftedPts = FloatArray(10 * 3)
        for (i in 0 until 9) {
            driftedPts[i * 3] = 0f; driftedPts[i * 3 + 1] = -0.02f + i * 0.005f; driftedPts[i * 3 + 2] = 0.48f
        }
        driftedPts[9 * 3] = 0f; driftedPts[9 * 3 + 1] = 0f; driftedPts[9 * 3 + 2] = 0.40f

        val frames = listOf(
            LaserMvsFusion.LaserFrame(1, 100L, idPose, goodPts, null, null),
            LaserMvsFusion.LaserFrame(2, 200L, idPose, driftedPts, null, null),
        )
        val (kept, gated) = LaserMvsFusion.filterLaserFramesBySurface(frames, dense, splatSurfels = null, cellM = 0.010, minFrameInlierFrac = 0.45)
        assertTrue(gated)
        assertEquals("drifted frame must be rejected completely", 1, kept.size)
        assertEquals("only the 8 on-object points must survive from the good frame", 8, kept[0].pointsCamM.size / 3)
    }

    /** Helper: builds a 3-face orthogonal corner (XY, XZ, YZ planes) in metres with exact unit normals. */
    private fun buildThreeFaceCornerCloud(scaleDiv: Double = 1.0): LaserMvsFusion.DenseCloud {
        val pts = ArrayList<Float>()
        val rgbs = ArrayList<Byte>()
        val s = (1.0 / scaleDiv).toFloat()
        fun addPt(x: Float, y: Float, z: Float, nx: Float, ny: Float, nz: Float) {
            pts.add(x * s); pts.add(y * s); pts.add(z * s)
            pts.add(nx); pts.add(ny); pts.add(nz)
            rgbs.add(180.toByte()); rgbs.add(180.toByte()); rgbs.add(180.toByte())
        }
        val g = 25
        for (a in 0 until g) {
            for (b in 0 until g) {
                val u = -0.06f + a * (0.12f / (g - 1))
                val v = -0.06f + b * (0.12f / (g - 1))
                // Face 1: back wall z = 0.40, normal (0, 0, -1)
                addPt(u, v, 0.40f, 0f, 0f, -1f)
                // Face 2: right wall x = 0.06, normal (-1, 0, 0)
                addPt(0.06f, u, 0.34f + (v + 0.06f) * 0.5f, -1f, 0f, 0f)
                // Face 3: floor y = 0.06, normal (0, -1, 0)
                addPt(u, 0.06f, 0.34f + (v + 0.06f) * 0.5f, 0f, -1f, 0f)
            }
        }
        return LaserMvsFusion.DenseCloud(pts.toFloatArray(), rgbs.toByteArray(), pts.size / 6, hasNormals = true)
    }

    @Test
    fun estimateUnbiasedLaserScaleRecoversExactMetricScale() {
        // Dense cloud is in COLMAP units where 1 unit = 1.25 m (true laserScale = 1.25).
        val trueScale = 1.25
        val rawDense = buildThreeFaceCornerCloud(scaleDiv = trueScale)
        val camPose = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        // Exact metric laser points on back wall z = 0.40 m.
        val laserPts = FloatArray(100 * 3)
        for (i in 0 until 100) {
            val ix = i % 10; val iy = i / 10
            laserPts[i * 3] = -0.04f + ix * 0.008f
            laserPts[i * 3 + 1] = -0.04f + iy * 0.008f
            laserPts[i * 3 + 2] = 0.40f
        }
        val kf = LaserMvsFusion.LaserFrame(0, 100L, camPose, laserPts, null, null, isExactKeyframe = true)
        // Start from a biased initial guess (1.30 = 4% off) and verify unbiased P2P converges to 1.25!
        val refined = LaserMvsFusion.estimateUnbiasedLaserScale(listOf(kf), rawDense, initialScale = 1.30)
        assertEquals(trueScale, refined, 0.005)
    }

    @Test
    fun refineLaserExtrinsicsRecoversSystematicMountShiftToSubMillimetre() {
        val dense = buildThreeFaceCornerCloud(scaleDiv = 1.0)
        val surface = LaserMvsFusion.SurfaceIndex.fromClouds(dense, null, cellM = 0.006)
        // Inject a real systematic camera-frame laser mount offset: (+2.0 mm X, +1.5 mm Y, +3.5 mm Z).
        val offX = 0.0020f; val offY = 0.0015f; val offZ = 0.0035f
        val trueShiftMm = kotlin.math.sqrt(2.0 * 2.0 + 1.5 * 1.5 + 3.5 * 3.5)

        val frames = ArrayList<LaserMvsFusion.LaserFrame>()
        val camPoses = listOf(
            poseFromCentreAndYawZ(0.00, 0.00, 0.00, 0.0),
            poseFromCentreAndYawZ(-0.02, -0.01, 0.00, 0.0),
            poseFromCentreAndYawZ(0.01, -0.02, 0.00, 0.0),
            poseFromCentreAndYawZ(-0.01, 0.01, 0.00, 0.0),
        )
        for ((idx, cp) in camPoses.withIndex()) {
            val pts = ArrayList<Float>()
            fun emitWorld(wx: Float, wy: Float, wz: Float) {
                // Convert true world point to camera frame, then add systematic mount offset!
                val cx = (cp.r[0] * wx + cp.r[1] * wy + cp.r[2] * wz + cp.t[0]).toFloat() + offX
                val cy = (cp.r[3] * wx + cp.r[4] * wy + cp.r[5] * wz + cp.t[1]).toFloat() + offY
                val cz = (cp.r[6] * wx + cp.r[7] * wy + cp.r[8] * wz + cp.t[2]).toFloat() + offZ
                pts.add(cx); pts.add(cy); pts.add(cz)
            }
            for (k in 0 until 20) {
                val u = -0.04f + k * 0.004f
                emitWorld(u, -0.01f, 0.40f)
                emitWorld(0.06f, u, 0.365f)
                emitWorld(u, 0.06f, 0.365f)
            }
            frames += LaserMvsFusion.LaserFrame(idx * 10, idx * 100L, cp, pts.toFloatArray(), null, null, isExactKeyframe = true)
        }

        val cal = LaserMvsFusion.refineLaserExtrinsics(frames, surface)
        assertTrue("extrinsic refinement must be accepted on systematic 4 mm shift", cal.applied)
        assertTrue("before median must exceed 1.5 mm, was ${cal.beforeMedianMm}", cal.beforeMedianMm > 1.5)
        assertTrue("after median must drop below 0.35 mm, was ${cal.afterMedianMm}", cal.afterMedianMm < 0.35)
        assertEquals(trueShiftMm, cal.transMm, 0.6)
    }

    @Test
    fun refineLaserSweepsIcpSnapsDriftedWindowAndRejectsBrokenSweep() {
        val dense = buildThreeFaceCornerCloud(scaleDiv = 1.0)
        val surface = LaserMvsFusion.SurfaceIndex.fromClouds(dense, null, cellM = 0.006)
        val truePose = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        // Window 1 (frames 10..14): drifted by 6 mm in X, 4 mm in Y, 6 mm in Z -> ICP must snap to < 0.5 mm!
        val driftedPose = poseFromCentreAndYawZ(0.006, 0.004, 0.006, 0.0)
        // Window 2 (frames 100..104): corrupted 65 mm jump -> ICP must reject all 5 frames!
        val brokenPose = poseFromCentreAndYawZ(0.065, 0.0, 0.0, 0.0)

        fun makeCornerLaserPts(): FloatArray {
            val pts = ArrayList<Float>()
            for (k in 0 until 20) {
                val u = -0.04f + k * 0.004f
                pts.add(u); pts.add(-0.01f); pts.add(0.40f)
                pts.add(0.06f); pts.add(u); pts.add(0.365f)
                pts.add(u); pts.add(0.06f); pts.add(0.365f)
            }
            return pts.toFloatArray()
        }
        val laserPts = makeCornerLaserPts()
        val input = ArrayList<LaserMvsFusion.LaserFrame>()
        for (f in 10..14) input += LaserMvsFusion.LaserFrame(f, f * 33L, driftedPose, laserPts, null, null, vioAnchored = true)
        for (f in 100..104) input += LaserMvsFusion.LaserFrame(f, f * 33L, brokenPose, laserPts, null, null, vioAnchored = true)

        val summary = LaserMvsFusion.refineLaserSweepsIcp(input, surface)
        assertEquals("only the 5 drifted-but-recoverable frames must survive", 5, summary.acceptedFrames)
        assertEquals("all 5 corrupted 65 mm frames must be rejected", 5, summary.rejectedFrames)
        assertTrue("post-ICP median must drop below 0.5 mm, was ${summary.postMedianMm}", summary.postMedianMm < 0.5)
        val c = summary.frames[0].pose.centre()
        assertEquals(truePose.centre()[0], c[0], 0.0015)
        assertEquals(truePose.centre()[1], c[1], 0.0015)
        assertEquals(truePose.centre()[2], c[2], 0.0015)
    }

    @Test
    fun loadBaLaserFramesMapsPass2Sweeps1500FramesAfterPass1WithSpatialColorSources() {
        val scanDir = tmp.newFolder("scan-pass2-sim3")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }

        // 5 Pass-1 keyframes orbiting the object: frames 0..120.
        // s0000 is at (-0.25, 0, 0), s0002 is at (0.0, 0.25, 0) yaw +45 deg, s0004 is at (+0.25, 0, 0) yaw -30 deg.
        val pass1Poses = listOf(
            "s0000.jpg" to Triple(0, 1_000_000_000L, poseFromCentreAndYawZ(-0.25, 0.00, 0.00, Math.toRadians(20.0))),
            "s0001.jpg" to Triple(30, 2_000_000_000L, poseFromCentreAndYawZ(-0.12, 0.18, 0.02, Math.toRadians(35.0))),
            "s0002.jpg" to Triple(60, 3_000_000_000L, poseFromCentreAndYawZ(0.00, 0.25, 0.00, Math.toRadians(45.0))),
            "s0003.jpg" to Triple(90, 4_000_000_000L, poseFromCentreAndYawZ(0.14, 0.16, -0.02, Math.toRadians(10.0))),
            "s0004.jpg" to Triple(120, 5_000_000_000L, poseFromCentreAndYawZ(0.25, 0.00, 0.00, Math.toRadians(-30.0))),
        )
        // Pass-2 laser frame at frame 1650 (1,530 frames AFTER last Pass-1 photo!) hovering right next to s0000!
        val pass2TruePose = poseFromCentreAndYawZ(-0.24, 0.01, 0.00, Math.toRadians(18.0))

        // Put VIO in an arbitrary world rotated 70 deg around Z and shifted by (-1.2, +0.8, -0.3) m.
        val qWorld = doubleArrayOf(cos(Math.toRadians(35.0)), 0.0, 0.0, sin(Math.toRadians(35.0)))
        val rw = LaserMvsFusion.quatToMat(qWorld)
        fun toVioWorld(ba: LaserMvsFusion.CameraPose): LaserMvsFusion.CameraPose {
            val rVio = DoubleArray(9)
            for (i in 0 until 3) for (j in 0 until 3) {
                rVio[i * 3 + j] = ba.r[i * 3] * rw[j] + ba.r[i * 3 + 1] * rw[3 + j] + ba.r[i * 3 + 2] * rw[6 + j]
            }
            val c = ba.centre()
            val cv = doubleArrayOf(
                rw[0] * c[0] + rw[3] * c[1] + rw[6] * c[2] - 1.2,
                rw[1] * c[0] + rw[4] * c[1] + rw[7] * c[2] + 0.8,
                rw[2] * c[0] + rw[5] * c[1] + rw[8] * c[2] - 0.3,
            )
            val tVio = doubleArrayOf(
                -(rVio[0] * cv[0] + rVio[1] * cv[1] + rVio[2] * cv[2]),
                -(rVio[3] * cv[0] + rVio[4] * cv[1] + rVio[5] * cv[2]),
                -(rVio[6] * cv[0] + rVio[7] * cv[1] + rVio[8] * cv[2]),
            )
            return LaserMvsFusion.CameraPose(rVio, tVio, LaserMvsFusion.matToQuat(rVio))
        }

        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")
        val imgTxt = StringBuilder()
        val imagesArr = JSONArray()
        pass1Poses.forEachIndexed { idx, (name, meta) ->
            val (frame, ts, p) = meta
            File(imagesDir, name).writeBytes(byteArrayOf(1, 2, 3))
            imgTxt.append("${idx + 1} ${p.q[0]} ${p.q[1]} ${p.q[2]} ${p.q[3]} ${p.t[0]} ${p.t[1]} ${p.t[2]} 1 $name\n\n")
            imagesArr.put(
                JSONObject().put("file", name).put("frame", frame).put("sensor_timestamp_ns", ts)
                    .put("vio_pose16", poseToRowMajor16(toVioWorld(p))),
            )
        }
        File(sparseDir, "images.txt").writeText(imgTxt.toString())

        val f1650 = File(hybridLaserDir, "f01650.f32")
        val lbb = ByteBuffer.allocate(12).order(ByteOrder.LITTLE_ENDIAN)
        lbb.putFloat(0f); lbb.putFloat(0f); lbb.putFloat(350f)
        f1650.writeBytes(lbb.array())

        val hybridJson = JSONObject()
            .put("images", imagesArr)
            .put(
                "laser_frames",
                JSONArray().put(
                    JSONObject().put("frame", 1650).put("sensor_timestamp_ns", 35_000_000_000L)
                        .put("laser", "hybrid/laser/f01650.f32")
                        .put("vio_pose16", poseToRowMajor16(toVioWorld(pass2TruePose)))
                        .put("focus_d", 4.15),
                ),
            )
        File(scanDir, "hybrid/hybrid.json").writeText(hybridJson.toString())

        val poses = LaserMvsFusion.readColmapPoses(File(sparseDir, "images.txt"))!!
        val frames = LaserMvsFusion.loadBaLaserFramesTyped(Scan(scanDir), poses, scale = 1.0, vioToPoseScale = 1.0)
        assertEquals("Pass-2 laser frame 1,530 frames after Pass 1 must resolve via global Sim(3)", 1, frames.size)
        val lf = frames[0]
        assertTrue(lf.vioAnchored)
        assertEquals(4.15, lf.focusDiopters, 1e-4)
        val c = lf.pose.centre()
        assertEquals(-0.24, c[0], 0.0005)
        assertEquals(0.01, c[1], 0.0005)
        assertEquals(0.00, c[2], 0.0005)
        // Spatially closest Pass-1 photo near (-0.24, 0.01, 0) is s0000.jpg — NOT temporally last s0004.jpg!
        assertEquals("s0000.jpg", lf.colorSources.first().file.name)
    }

    @Test
    fun resolveMetricScaleProtectsMarkerAndVioBaWorldsFromBiasedLaser() {
        val scanDir = tmp.newFolder("scan-marker-scale-protect")
        File(scanDir, "report.json").writeText(
            JSONObject().put("ok", true).put("scaleSource", "marker").put("poseSource", "image-sfm").toString(),
        )
        val dense = buildThreeFaceCornerCloud(scaleDiv = 1.0)
        val intr = Intrinsics(640, 480, 500.0, 500.0, 320.0, 240.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val idPose = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        // Deliberately biased laser depth (+20% off: 0.48 m instead of 0.40 m).
        val biasedPts = FloatArray(100 * 3)
        for (i in 0 until 100) {
            biasedPts[i * 3] = -0.04f + (i % 10) * 0.008f
            biasedPts[i * 3 + 1] = -0.04f + (i / 10) * 0.008f
            biasedPts[i * 3 + 2] = 0.48f
        }
        val lf = LaserMvsFusion.LaserFrame(0, 100L, idPose, biasedPts, null, null, isExactKeyframe = true)
        val markerRes = LaserMvsFusion.resolveMetricScale(Scan(scanDir), mapOf("f0.jpg" to idPose), listOf(lf), dense, intr)
        assertEquals(1.0, markerRes.scale, 1e-6)
        assertEquals("marker-ba", markerRes.source)

        File(scanDir, "report.json").writeText(
            JSONObject().put("ok", true).put("scaleSource", "vio").put("poseSource", "vio").toString(),
        )
        val vioRes = LaserMvsFusion.resolveMetricScale(Scan(scanDir), mapOf("f0.jpg" to idPose), listOf(lf), dense, intr)
        assertEquals(1.0, vioRes.scale, 1e-6)
        assertEquals("vio-ba", vioRes.source)
    }

    @Test
    fun calibrateLaserPlaneAgainstSurfaceRecovers20PercentBaselineAnd3DegTilt() {
        val dense = buildThreeFaceCornerCloud(scaleDiv = 1.0)
        val surface = LaserMvsFusion.SurfaceIndex.fromClouds(dense, null, cellM = 0.006)

        // True camera-frame laser plane: vertical sheet tilted slightly in Z, offset 65 mm along +X.
        //   n_true = normalize(0.985, 0.0, -0.172), d_true = 0.065 m
        val nTrue = doubleArrayOf(0.985, 0.0, -0.1725)
        val nTrueLen = kotlin.math.sqrt(nTrue[0] * nTrue[0] + nTrue[1] * nTrue[1] + nTrue[2] * nTrue[2])
        nTrue[0] /= nTrueLen; nTrue[1] /= nTrueLen; nTrue[2] /= nTrueLen
        val dTrue = 0.065

        // Recorded (erroneous!) laser plane: +20% baseline error AND ~3.2 deg tilt error!
        val nBad = doubleArrayOf(0.985, 0.045, -0.135)
        val nBadLen = kotlin.math.sqrt(nBad[0] * nBad[0] + nBad[1] * nBad[1] + nBad[2] * nBad[2])
        nBad[0] /= nBadLen; nBad[1] /= nBadLen; nBad[2] /= nBadLen
        val dBad = dTrue * 1.20

        // Sweep camera across varying X AND Z distances (28..50 cm, like a handheld scan) so both
        // baseline d and tilt normal n are jointly observable on the 3-face BA shell.
        val frames = ArrayList<LaserMvsFusion.LaserFrame>()
        val camPoses = listOf(
            -0.18 to -0.10, // z_wall = 50 cm
            -0.16 to -0.06, // z_wall = 46 cm
            -0.14 to 0.00,  // z_wall = 40 cm
            -0.12 to 0.05,  // z_wall = 35 cm
            -0.10 to 0.10,  // z_wall = 30 cm
            -0.08 to 0.12,  // z_wall = 28 cm
            -0.06 to -0.04, // z_wall = 44 cm
        )
        for ((idx, cxCz) in camPoses.withIndex()) {
            val (cx, cz) = cxCz
            val pose = poseFromCentreAndYawZ(cx, -0.02, cz, 0.0)
            val badPts = ArrayList<Float>()
            // Back wall at world z = 0.40: camera-frame z = 0.40 - cz
            for (k in 0 until 24) {
                val yWorld = -0.045 + k * (0.09 / 23.0)
                val yCam = yWorld - (-0.02)
                val zCam = 0.40 - cz
                val xCam = (dTrue - nTrue[1] * yCam - nTrue[2] * zCam) / nTrue[0]
                val xWorld = xCam + cx
                if (xWorld in -0.055..0.055) {
                    val u = xCam / zCam; val v = yCam / zCam
                    val zBad = dBad / (nBad[0] * u + nBad[1] * v + nBad[2])
                    badPts.add((u * zBad).toFloat()); badPts.add((v * zBad).toFloat()); badPts.add(zBad.toFloat())
                }
            }
            // Floor at world y = 0.06 (y_cam = 0.08), z_world in 0.345..0.395
            for (k in 0 until 12) {
                val zWorld = 0.345 + k * (0.05 / 11.0)
                val zCam = zWorld - cz
                val yCam = 0.06 - (-0.02)
                val xCam = (dTrue - nTrue[1] * yCam - nTrue[2] * zCam) / nTrue[0]
                val xWorld = xCam + cx
                if (xWorld in -0.055..0.055) {
                    val u = xCam / zCam; val v = yCam / zCam
                    val zBad = dBad / (nBad[0] * u + nBad[1] * v + nBad[2])
                    badPts.add((u * zBad).toFloat()); badPts.add((v * zBad).toFloat()); badPts.add(zBad.toFloat())
                }
            }
            if (badPts.size >= 30) {
                frames += LaserMvsFusion.LaserFrame(
                    frame = 1000 + idx * 5,
                    timestampNs = idx * 33_000_000L,
                    pose = pose,
                    pointsCamM = badPts.toFloatArray(),
                    keyframeFile = null,
                    keyframePose = null,
                    vioAnchored = true,
                    isExactKeyframe = false, // Pure Pass-2 frames!
                )
            }
        }
        assertTrue("expected >= 4 Pass-2 sweep frames", frames.size >= 4)

        val cal = LaserMvsFusion.calibrateLaserPlaneAgainstSurface(frames, surface)
        assertTrue("ray-plane self-calibration must converge and be accepted", cal.applied)
        assertTrue("post-cal median residual must be < 0.8 mm, was ${cal.afterMedianMm}", cal.afterMedianMm < 0.8)
        assertEquals(1.0 / 1.20, cal.scaleRatio, 0.05)
    }

    @Test
    fun fuseFills40mmHoleInDenseCloudAndWritesOrientedZUpPly() {
        val scanDir = tmp.newFolder("scan-gap-fill")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        val imagesDir = File(scanDir, "images").apply { mkdirs() }
        val hybridLaserDir = File(scanDir, "hybrid/laser").apply { mkdirs() }
        val splatsDir = tmp.newFolder("splats-out")

        // Write report.json marking metric ArUco BA.
        File(scanDir, "report.json").writeText(
            JSONObject().put("ok", true).put("scaleSource", "marker").put("poseSource", "vio").toString(),
        )
        File(sparseDir, "cameras.txt").writeText("1 PINHOLE 640 480 500 500 320 240\n")

        // Build a 120x120 mm back wall at z = 0.40 m WITH A 40x40 mm HOLE cut out at |x|<0.02, |y|<0.02,
        // plus right/floor walls for 3D ICP locking.
        val densePts = ArrayList<Float>()
        val denseRgb = ArrayList<Byte>()
        fun addDense(x: Float, y: Float, z: Float, nx: Float, ny: Float, nz: Float) {
            densePts.add(x); densePts.add(y); densePts.add(z)
            densePts.add(nx); densePts.add(ny); densePts.add(nz)
            denseRgb.add(160.toByte()); denseRgb.add(170.toByte()); denseRgb.add(180.toByte())
        }
        val g = 35
        for (a in 0 until g) {
            for (b in 0 until g) {
                val u = -0.06f + a * (0.12f / (g - 1))
                val v = -0.06f + b * (0.12f / (g - 1))
                // 40 mm x 40 mm MVS HOLE in the center of the back wall!
                if (kotlin.math.abs(u) >= 0.020f || kotlin.math.abs(v) >= 0.020f) {
                    addDense(u, v, 0.40f, 0f, 0f, -1f)
                }
                addDense(0.06f, u, 0.34f + (v + 0.06f) * 0.5f, -1f, 0f, 0f)
                addDense(u, 0.06f, 0.34f + (v + 0.06f) * 0.5f, 0f, -1f, 0f)
            }
        }
        val denseCount = densePts.size / 6
        val denseHdr = "ply\nformat binary_little_endian 1.0\n" +
            "element vertex $denseCount\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        FileOutputStream(File(scanDir, "dense.ply")).use { os ->
            os.write(denseHdr.toByteArray(Charsets.US_ASCII))
            val bb = ByteBuffer.allocate(denseCount * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until denseCount) {
                for (k in 0 until 6) bb.putFloat(densePts[i * 6 + k])
                bb.put(denseRgb[i * 3]); bb.put(denseRgb[i * 3 + 1]); bb.put(denseRgb[i * 3 + 2])
            }
            os.write(bb.array())
        }

        // 4 Pass-1 keyframes (frames 0, 20, 40, 60) + 10 Pass-2 laser sweeps (frames 500..509)
        // sweeping straight across the rim AND the center of the 40 mm hole!
        val pass1 = listOf(
            "s0000.jpg" to Triple(0, 1_000_000_000L, poseFromCentreAndYawZ(-0.04, 0.0, 0.0, 0.0)),
            "s0001.jpg" to Triple(20, 2_000_000_000L, poseFromCentreAndYawZ(-0.01, 0.02, 0.0, 0.0)),
            "s0002.jpg" to Triple(40, 3_000_000_000L, poseFromCentreAndYawZ(0.02, -0.02, 0.0, 0.0)),
            "s0003.jpg" to Triple(60, 4_000_000_000L, poseFromCentreAndYawZ(0.04, 0.0, 0.0, 0.0)),
        )
        val imgTxt = StringBuilder()
        val imagesArr = JSONArray()
        pass1.forEachIndexed { idx, (name, meta) ->
            val (frame, ts, p) = meta
            File(imagesDir, name).writeBytes(byteArrayOf(1, 2, 3))
            imgTxt.append("${idx + 1} ${p.q[0]} ${p.q[1]} ${p.q[2]} ${p.q[3]} ${p.t[0]} ${p.t[1]} ${p.t[2]} 1 $name\n\n")
            imagesArr.put(
                JSONObject().put("file", name).put("frame", frame).put("sensor_timestamp_ns", ts)
                    .put("vio_pose16", poseToRowMajor16(p)),
            )
        }
        File(sparseDir, "images.txt").writeText(imgTxt.toString())

        val laserArr = JSONArray()
        for (sIdx in 0 until 10) {
            val frameNum = 500 + sIdx
            val xLine = -0.022 + sIdx * 0.005 // sweeps from -22 mm across 0 mm hole center to +23 mm!
            val camPose = poseFromCentreAndYawZ(xLine, 0.0, 0.0, 0.0)
            // Vertical laser line in camera frame at x_cam = 0, y_cam in [-50..+50 mm], z = 400 mm (covers rim + hole!).
            val nLine = 41
            val lbb = ByteBuffer.allocate(nLine * 12).order(ByteOrder.LITTLE_ENDIAN)
            for (k in 0 until nLine) {
                val yMm = -50f + k * 2.5f
                lbb.putFloat(0f); lbb.putFloat(yMm); lbb.putFloat(400f)
            }
            val rel = "hybrid/laser/f00$frameNum.f32"
            File(scanDir, rel).writeBytes(lbb.array())
            laserArr.put(
                JSONObject().put("frame", frameNum).put("sensor_timestamp_ns", (10 + sIdx) * 1_000_000_000L)
                    .put("laser", rel).put("vio_pose16", poseToRowMajor16(camPose)),
            )
        }
        File(scanDir, "hybrid/hybrid.json").writeText(
            JSONObject().put("images", imagesArr).put("laser_frames", laserArr).toString(),
        )

        val res = LaserMvsFusion.fuse(
            scan = Scan(scanDir),
            splatsDir = splatsDir,
            preferredVoxelMm = 0.6f,
            generateStl = false,
        )

        assertEquals("generateStl=false must defer meshing until after cloud editing", 0, res.triangles)
        assertEquals("marker-ba", res.scaleSource)
        // Inside a 40x40 mm hole, points > 12 mm from the rim occupy [-8..+8 mm]^2 (4 lines * 7 pts = 28 pure-gap hits).
        assertTrue("Pass-2 laser must fill the 40 mm MVS hole (gapFillPoints=${res.gapFillPoints})", res.gapFillPoints >= 25)
        assertNotNull("editable fused .ply must be saved in splatsDir", res.editableCloudPlyFile)

        // Read back the editable fused .ply and verify BOTH hole points AND unit outward normals exist!
        val fusedCloud = LaserMvsFusion.readParallaxPly(res.editableCloudPlyFile!!, maxPoints = 500_000)
        assertNotNull(fusedCloud)
        assertTrue("fused cloud must contain oriented normals for direct crop & STL meshing", fusedCloud!!.hasNormals)
        var holeCenterPts = 0
        var validUnitNormals = 0
        for (i in 0 until fusedCloud.count) {
            val fo = i * 6
            val xMm = fusedCloud.xyzNxyz[fo]
            val yMm = fusedCloud.xyzNxyz[fo + 1]
            val zMm = fusedCloud.xyzNxyz[fo + 2]
            val nx = fusedCloud.xyzNxyz[fo + 3]
            val ny = fusedCloud.xyzNxyz[fo + 4]
            val nz = fusedCloud.xyzNxyz[fo + 5]
            val nl = kotlin.math.sqrt(nx * nx + ny * ny + nz * nz)
            if (nl in 0.95f..1.05f) validUnitNormals++
            if (kotlin.math.abs(xMm) < 12f && kotlin.math.abs(yMm) < 12f && kotlin.math.abs(zMm - 400f) < 2.5f) {
                holeCenterPts++
            }
        }
        assertTrue("expected laser fill inside the 40 mm hole center, found $holeCenterPts", holeCenterPts >= 30)
        assertEquals("every point in fused-cloud.ply must have a valid unit normal", fusedCloud.count, validUnitNormals)
    }

    @Test
    fun readPrimaryIntrinsicsSubtractsColmapHalfPixelAndParsesDistortion() {
        val scanDir = tmp.newFolder("scan-intrinsics-opencv")
        val sparseDir = File(scanDir, "sparse/0").apply { mkdirs() }
        // Put camera 2 (Ultrawide) before camera 1 (Wide) to verify camId == 1 is preferred.
        File(sparseDir, "cameras.txt").writeText(
            "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n" +
                "2 OPENCV 1280 960 620.0 620.0 640.5 480.5 -0.28 0.09 0.001 -0.002\n" +
                "1 OPENCV 1920 1440 1480.5 1479.25 960.5 720.5 -0.05 0.02 0.0005 -0.0004\n",
        )
        // Provide k3 via scan.json for camera index 0 (COLMAP camera_id = 1).
        val scanJson = JSONObject()
            .put(
                "cameras",
                JSONArray().put(
                    JSONObject()
                        .put("index", 0).put("label", "Wide").put("cameraId", "0")
                        .put("sensorOrientation", 90)
                        .put("width", 1920).put("height", 1440)
                        .put("fx", 1480.0).put("fy", 1480.0).put("cx", 960.0).put("cy", 720.0)
                        .put("k1", -0.05).put("k2", 0.02).put("p1", 0.0005).put("p2", -0.0004).put("k3", -0.012)
                        .put("calibrated", true),
                ),
            )
            .put("images", JSONArray())
        File(scanDir, "scan.json").writeText(scanJson.toString())

        val opencvIntr = LaserMvsFusion.readPrimaryIntrinsics(Scan(scanDir))
        assertNotNull(opencvIntr)
        assertEquals(1920, opencvIntr!!.width)
        assertEquals(1440, opencvIntr.height)
        assertEquals(1480.5, opencvIntr.fx, 1e-9)
        assertEquals(1479.25, opencvIntr.fy, 1e-9)
        assertEquals(960.0, opencvIntr.cx, 1e-9)
        assertEquals(720.0, opencvIntr.cy, 1e-9)
        assertEquals(-0.05, opencvIntr.k1, 1e-9)
        assertEquals(0.02, opencvIntr.k2, 1e-9)
        assertEquals(0.0005, opencvIntr.p1, 1e-9)
        assertEquals(-0.0004, opencvIntr.p2, 1e-9)
        assertEquals(-0.012, opencvIntr.k3, 1e-9)

        // FULL_OPENCV carries k3 directly in cameras.txt.
        File(sparseDir, "cameras.txt").writeText(
            "1 FULL_OPENCV 1920 1440 1500.0 1500.0 958.5 718.5 -0.04 0.015 0.001 -0.001 0.008 0 0 0\n",
        )
        val fullIntr = LaserMvsFusion.readPrimaryIntrinsics(Scan(scanDir))
        assertNotNull(fullIntr)
        assertEquals(958.0, fullIntr!!.cx, 1e-9)
        assertEquals(718.0, fullIntr.cy, 1e-9)
        assertEquals(-0.04, fullIntr.k1, 1e-9)
        assertEquals(0.015, fullIntr.k2, 1e-9)
        assertEquals(0.001, fullIntr.p1, 1e-9)
        assertEquals(-0.001, fullIntr.p2, 1e-9)
        assertEquals(0.008, fullIntr.k3, 1e-9)
    }

    @Test
    fun isPointInMaskForegroundAppliesBrownConradyDistortion() {
        val intr = Intrinsics(
            width = 200, height = 200,
            fx = 100.0, fy = 100.0, cx = 100.0, cy = 100.0,
            k1 = -0.30, k2 = 0.0, p1 = 0.0, p2 = 0.0, k3 = 0.0,
            calibrated = true,
        )
        val identity = poseFromCentreAndYawZ(0.0, 0.0, 0.0, 0.0)
        // For (x=0.7, y=0, z=1): pinhole u = 170, distorted u = 100 + 100 * 0.7 * (1 - 0.30 * 0.49) = 159.71.
        val mask = ByteArray(200 * 200) { idx ->
            val x = idx % 200
            val y = idx / 200
            if (x in 155..164 && y in 95..105) 1 else 0
        }
        val views = listOf(LaserMvsFusion.MaskView(identity, mask, 200, 200))

        assertTrue(
            "distorted projection (u=160) must land inside foreground mask [155..164]",
            LaserMvsFusion.isPointInMaskForeground(0.7, 0.0, 1.0, views, intr),
        )
        // For (x=0.6, y=0, z=1): pinhole u = 160 (inside), but distorted u = 100 + 100 * 0.6 * (1 - 0.30 * 0.36) = 153.52 (outside!).
        assertFalse(
            "point whose distorted projection (u=154) falls outside mask must be rejected",
            LaserMvsFusion.isPointInMaskForeground(0.6, 0.0, 1.0, views, intr),
        )
    }

    @Test
    fun filterLaserFramesByMasksAppliesPointScaleForNonMetricColmap() {
        // Non-metric COLMAP scan where 1 COLMAP unit = 2.0 m (laserScale = 2.0, invScale = 0.5).
        val intr = Intrinsics(200, 200, 50.0, 50.0, 50.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
        val laserCamColmap = poseFromCentreAndYawZ(0.5, 0.0, 0.0, 0.0)
        // Side mask view at C2 = (0.25, 0, 0) in COLMAP units:
        //   True object at W_colmap = (0.5, 0, 0.25) -> cam2 = (0.25, 0, 0.25) -> u = 50 + 50*1.0 = 100.
        //   Unscaled bug (pointScale=1.0) maps metric z=0.50 to W_bug = (0.5, 0, 0.50) -> cam2 = (0.25, 0, 0.50) -> u = 75 (outside!).
        val sideViewColmap = poseFromCentreAndYawZ(0.25, 0.0, 0.0, 0.0)
        val mask = ByteArray(200 * 200) { idx ->
            val x = idx % 200
            val y = idx / 200
            if (x in 90..110 && y in 90..110) 1 else 0
        }
        val views = listOf(LaserMvsFusion.MaskView(sideViewColmap, mask, 200, 200))

        // 40 foreground object points at metric cam (0, 0, 0.50 m) + 40 background points at metric cam (-0.40 m, 0, 0.50 m).
        val pts = FloatArray(80 * 3)
        for (i in 0 until 40) {
            pts[i * 3] = 0.0f; pts[i * 3 + 1] = 0.0f; pts[i * 3 + 2] = 0.50f
        }
        for (i in 40 until 80) {
            pts[i * 3] = -0.40f; pts[i * 3 + 1] = 0.0f; pts[i * 3 + 2] = 0.50f
        }
        val lf = LaserMvsFusion.LaserFrame(0, 1_000_000L, laserCamColmap, pts, null, laserCamColmap)

        val (filtered, applied) = LaserMvsFusion.filterLaserFramesByMasks(
            listOf(lf), views, intr, pointScale = 0.5,
        )
        assertTrue("non-metric mask culling must apply when pointScale = invScale", applied)
        assertEquals(1, filtered.size)
        assertEquals(40, filtered[0].pointsCamM.size / 3)
        // Surviving points must stay in metric metres (z = 0.50 m).
        assertEquals(0.50f, filtered[0].pointsCamM[2], 1e-6f)
    }

    @Test
    fun readColmapPosesFiltersOnlyCameraId1ForWideIntrinsics() {
        val imagesTxt = tmp.newFile("images_multi_cam.txt")
        imagesTxt.writeText(
            "# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n" +
                "1 1 0 0 0 0 0 0 1 s0000.jpg\n" +
                "100 100 1\n" +
                "2 1 0 0 0 0.02 0 0 2 s0000_c1.jpg\n" +
                "200 200 2\n" +
                "3 1 0 0 0 -0.1 0 0 1 s0001.jpg\n" +
                "150 150 3\n",
        )
        val primary = LaserMvsFusion.readColmapPoses(imagesTxt, onlyCameraId = 1)
        assertNotNull(primary)
        assertEquals(2, primary!!.size)
        assertTrue(primary.containsKey("s0000.jpg"))
        assertTrue(primary.containsKey("s0001.jpg"))
        assertFalse("Ultrawide camera_id=2 pose must be excluded when onlyCameraId=1", primary.containsKey("s0000_c1.jpg"))
    }
}
