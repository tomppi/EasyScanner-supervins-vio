package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assume
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

class AutoLaserPlaneDiagnosticsTest {

    @Test
    fun qualityGradeAndDiagnosticsRoundTripJson() {
        // Exact 20261211-201030 bad fit: 1.85 mm MAD must be graded BAD, never GOOD.
        val bad = AutoLaserPlane.PlaneModel(
            nx = 0.99801,
            ny = 0.02242,
            nz = 0.05900,
            dMm = -76.659,
            residualMadMm = 1.85,
            inlierCount = 190,
            zSpanMm = 135.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
            totalPoints = 240,
            activeBins = 6,
            framesAccepted = 14,
            zMinMm = 185.0,
            zMaxMm = 320.0,
            ySpanMm = 95.0,
            surfaceMadMm = 2.4,
            maxBinBiasMm = 1.2,
            sigmaYawDeg = 0.72,
            sigmaRollDeg = 0.95,
            estErr30cmMm = 5.4,
        )
        assertEquals(AutoLaserPlane.QualityGrade.BAD, bad.qualityGrade())
        assertEquals(3.38, bad.yawDeg, 0.05)
        assertEquals(1.29, bad.rollDeg, 0.05)
        assertTrue(bad.weakReasons().any { it.contains("MAD") })
        assertTrue(bad.weakReasons().any { it.contains("Z-span") })

        val good = AutoLaserPlane.PlaneModel(
            nx = 0.9988,
            ny = 0.0390,
            nz = 0.0314,
            dMm = -73.5,
            residualMadMm = 0.62,
            inlierCount = 420,
            zSpanMm = 245.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
            totalPoints = 455,
            activeBins = 12,
            framesAccepted = 32,
            zMinMm = 165.0,
            zMaxMm = 410.0,
            ySpanMm = 138.0,
            surfaceMadMm = 1.15,
            maxBinBiasMm = 0.35,
            sigmaYawDeg = 0.11,
            sigmaRollDeg = 0.19,
            estErr30cmMm = 1.45,
            azimuthSpanDeg = 145.0,
            deskMadMm = 0.55,
        )
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, good.qualityGrade())
        assertTrue(good.weakReasons().isEmpty())

        // Single-direction sweep (< 75 deg azimuth) must be FAIR with "rotate" guidance, never GOOD.
        val narrowAz = good.copy(azimuthSpanDeg = 22.0)
        assertEquals(AutoLaserPlane.QualityGrade.FAIR, narrowAz.qualityGrade())
        assertTrue(narrowAz.weakReasons().any { it.contains("rotate") })

        // Real 640x480 120° UW Fold5 metrics (surfaceMad=4.4mm, deskMad=2.18mm as on exact Dec-17
        // 48.5mm calib, est30cm=2.4mm, az=97°) must reach GOOD, while drifted/noisy fits
        // (surfaceMad=4.68..4.79mm or deskMad=2.48mm as on shrunk Dec-19 refits) must stay FAIR,
        // and genuinely poor desk/surface/30cm metrics remain BAD.
        val fold5UwGood = good.copy(
            residualMadMm = 0.58,
            surfaceMadMm = 4.4,
            deskMadMm = 2.18,
            estErr30cmMm = 2.4,
            azimuthSpanDeg = 97.0,
        )
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, fold5UwGood.qualityGrade())
        assertTrue(fold5UwGood.weakReasons().isEmpty())
        val noisySurfFair = fold5UwGood.copy(surfaceMadMm = 4.79)
        assertEquals(AutoLaserPlane.QualityGrade.FAIR, noisySurfFair.qualityGrade())
        assertTrue(noisySurfFair.weakReasons().any { it.contains("surf") })
        val noisyDeskFair = fold5UwGood.copy(deskMadMm = 2.48)
        assertEquals(AutoLaserPlane.QualityGrade.FAIR, noisyDeskFair.qualityGrade())
        assertTrue(noisyDeskFair.weakReasons().any { it.contains("desk") })
        assertEquals(AutoLaserPlane.QualityGrade.BAD, fold5UwGood.copy(surfaceMadMm = 5.6).qualityGrade())
        assertEquals(AutoLaserPlane.QualityGrade.BAD, fold5UwGood.copy(deskMadMm = 5.2).qualityGrade())
        assertEquals(AutoLaserPlane.QualityGrade.BAD, fold5UwGood.copy(estErr30cmMm = 5.4).qualityGrade())

        val tmp = File.createTempFile("auto_plane_diag_", ".json")
        try {
            val saver = AutoLaserPlane().apply { seedPlane(good) }
            assertTrue(saver.saveToFile(tmp))
            val loaded = AutoLaserPlane().loadFromFile(tmp)
            assertNotNull(loaded)
            loaded!!
            assertEquals(AutoLaserPlane.QualityGrade.GOOD, loaded.qualityGrade())
            assertEquals(455, loaded.totalPoints)
            assertEquals(12, loaded.activeBins)
            assertEquals(32, loaded.framesAccepted)
            assertEquals(165.0, loaded.zMinMm, 0.5)
            assertEquals(410.0, loaded.zMaxMm, 0.5)
            assertEquals(138.0, loaded.ySpanMm, 0.5)
            assertEquals(1.15, loaded.surfaceMadMm, 0.05)
            assertEquals(0.35, loaded.maxBinBiasMm, 0.05)
            assertEquals(0.11, loaded.sigmaYawDeg, 0.02)
            assertEquals(0.19, loaded.sigmaRollDeg, 0.02)
            assertEquals(1.45, loaded.estErr30cmMm, 0.05)
            assertEquals(145.0, loaded.azimuthSpanDeg, 0.5)
            assertEquals(0.55, loaded.deskMadMm, 0.02)
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun baselineJumpWarningFlagsShiftsOverEightPercent() {
        // Normal repeat refit variance within ±8% must not trigger a warning.
        assertNull(AutoLaserPlane.checkBaselineJump(48.5, 48.1))
        assertNull(AutoLaserPlane.checkBaselineJump(48.5, 45.14)) // -6.9% <= 8%
        assertNull(AutoLaserPlane.checkBaselineJump(48.5, 52.0))  // +7.2% <= 8%

        // Reported Dec-19 shrunk refit (48.5 -> 40.26 mm, -17.0%) must trigger a clear warning.
        val warn = AutoLaserPlane.checkBaselineJump(48.5, 40.26)
        assertNotNull(warn)
        warn!!
        assertEquals(-8.24, warn.deltaMm, 0.01)
        assertEquals(-16.99, warn.relDeltaPct, 0.1)
        assertTrue(warn.message().contains("48.5"))
        assertTrue(warn.message().contains("40.3"))
        assertEquals("-17%", warn.shortTag())

        // Positive jump (> +8%, e.g. laser moved outward on a new rig) also warns clearly.
        val upWarn = AutoLaserPlane.checkBaselineJump(48.5, 55.0)
        assertNotNull(upWarn)
        assertTrue(upWarn!!.relDeltaPct > 13.0)
        assertEquals("+13%", upWarn.shortTag())
    }

    @Test
    fun legacyAutoPlaneJsonLoadsCleanly() {
        val tmp = File.createTempFile("auto_plane_legacy_", ".json")
        try {
            tmp.writeText(
                """
                {
                  "nx": 0.998010000,
                  "ny": 0.022420000,
                  "nz": 0.059000000,
                  "d_mm": -76.659000,
                  "baseline_mm": 76.659000,
                  "residual_mad_mm": 1.850000,
                  "inlier_count": 210,
                  "z_span_mm": 160.0000,
                  "source": "vio_surface"
                }
                """.trimIndent(),
            )
            val loaded = AutoLaserPlane().loadFromFile(tmp)
            assertNotNull(loaded)
            loaded!!
            assertEquals(AutoLaserPlane.QualityGrade.BAD, loaded.qualityGrade())
            assertEquals(76.659, loaded.baselineMm, 0.01)
            assertTrue(loaded.estErr30cmMm.isNaN())
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun staleBoardLaserPlaneFileDoesNotBlockAutoPlaneRefinement() {
        val rad = Math.toRadians(3.38)
        val nx = cos(rad); val ny = 0.022; val nz = sin(rad)
        val nLen = sqrt(nx * nx + ny * ny + nz * nz)
        val unx = nx / nLen; val uny = ny / nLen; val unz = nz / nLen
        val dM = 0.07666

        // Synthesize 30 camera-frame sweeps lying strictly on the active AutoLaserPlane (yaw=3.38 deg, d=76.66mm).
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        val ident = RigidPose(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), doubleArrayOf(0.0, 0.0, 0.0))
        for (fi in 0 until 30) {
            val pts = FloatArray(30 * 3)
            for (k in 0 until 30) {
                val z = 0.16 + 0.01 * k
                val y = -0.09 + 0.006 * ((k * 7 + fi * 3) % 30)
                val x = (dM - uny * y - unz * z) / unx
                pts[k * 3] = x.toFloat()
                pts[k * 3 + 1] = y.toFloat()
                pts[k * 3 + 2] = z.toFloat()
            }
            frames.add(VioLaserPlaneRefiner.InputFrame(ident, pts))
        }

        val staleFile = File.createTempFile("stale_laser_plane_", ".json")
        val matchFile = File.createTempFile("match_laser_plane_", ".json")
        try {
            // Exact stale laser_plane.json from Fold5 (yaw=9.2 deg, d=73.26 mm)
            staleFile.writeText("""{"normal": [-0.9863, 0.0382, -0.1602], "d": -73.26, "rms": 0.42}""")
            assertFalse(
                "Stale laser_plane.json must NOT match AutoLaserPlane scan",
                LaserOnlyExporter.matchesBoardLaserPlaneFile(staleFile, frames),
            )

            matchFile.writeText("""{"normal": [${-unx}, ${-uny}, ${-unz}], "d": -76.66, "rms": 0.30}""")
            assertTrue(
                "Matching ChArUco laser_plane.json must be recognized",
                LaserOnlyExporter.matchesBoardLaserPlaneFile(matchFile, frames),
            )
        } finally {
            staleFile.delete()
            matchFile.delete()
        }
    }

    @Test
    fun vioSurfaceCalibratorPopulatesRichDiagnosticsAndBinFill() {
        val cal = VioSurfaceLaserCalibrator()
        val cam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 740.0, fy = 740.0, cx = 480.0, cy = 360.0,
            dist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        // True rigid laser plane: B=74 mm, yaw=+2.0 deg, roll=+2.2 deg
        val ny = sin(Math.toRadians(2.2))
        val nz = sin(Math.toRadians(2.0))
        val nx = sqrt(1.0 - ny * ny - nz * nz)
        val ldMm = -74.0

        val rng = Random(42)
        val landmarks = FloatArray(240 * 3)
        for (i in 0 until 240) {
            landmarks[i * 3] = ((rng.nextDouble() - 0.5) * 0.60).toFloat()
            landmarks[i * 3 + 1] = ((rng.nextDouble() - 0.5) * 0.60).toFloat()
            landmarks[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 0.0016).toFloat() // ±0.8 mm flat table
        }

        // Sweep smoothly from Z=150 mm out to Z=470 mm while rotating 180 deg across 36 frames
        var locked: AutoLaserPlane.PlaneModel? = null
        for (fi in 0 until 36) {
            val zCam = 0.15 + 0.32 * (fi / 35.0)
            val tilt = 0.12 + 0.06 * sin(fi * 0.3)
            val yaw = Math.toRadians(180.0 * (fi / 35.0))
            val zc = doubleArrayOf(sin(tilt) * cos(yaw), sin(tilt) * sin(yaw), -cos(tilt))
            val up = doubleArrayOf(-sin(yaw), cos(yaw), 0.0)
            val rx0 = up[1] * zc[2] - up[2] * zc[1]
            val ry0 = up[2] * zc[0] - up[0] * zc[2]
            val rz0 = up[0] * zc[1] - up[1] * zc[0]
            val rLen = sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)
            val xc = doubleArrayOf(rx0 / rLen, ry0 / rLen, rz0 / rLen)
            val yc = doubleArrayOf(
                zc[1] * xc[2] - zc[2] * xc[1],
                zc[2] * xc[0] - zc[0] * xc[2],
                zc[0] * xc[1] - zc[1] * xc[0],
            )
            val r = doubleArrayOf(xc[0], xc[1], xc[2], yc[0], yc[1], yc[2], zc[0], zc[1], zc[2])
            val camPos = doubleArrayOf(0.0, 0.0, zCam)
            val t = doubleArrayOf(
                -(r[0] * camPos[0] + r[1] * camPos[1] + r[2] * camPos[2]),
                -(r[3] * camPos[0] + r[4] * camPos[1] + r[5] * camPos[2]),
                -(r[6] * camPos[0] + r[7] * camPos[1] + r[8] * camPos[2]),
            )
            val pose = RigidPose(r, t)

            val tx = t[0] * 1000.0; val ty = t[1] * 1000.0; val tz = t[2] * 1000.0
            val ncx = r[2]; val ncy = r[5]; val ncz = r[8]
            val dc = -(ncx * tx + ncy * ty + ncz * tz)
            val det = nx * ncz - nz * ncx
            val pxList = ArrayList<Float>(160)
            for (k in 0 until 80) {
                val ycMm = -130.0 + 260.0 * (k / 79.0)
                val rhs1 = -(ny * ycMm + ldMm)
                val rhs2 = -(ncy * ycMm + dc)
                val xMm = (rhs1 * ncz - nz * rhs2) / det
                val zMm = (nx * rhs2 - ncx * rhs1) / det
                if (zMm < 120.0 || zMm > 540.0) continue
                val u = (cam.fx * (xMm / zMm) + cam.cx + (rng.nextDouble() - 0.5) * 0.4).toFloat()
                val v = (cam.fy * (ycMm / zMm) + cam.cy + (rng.nextDouble() - 0.5) * 0.4).toFloat()
                if (u in 20f..940f && v in 20f..700f) {
                    pxList.add(u); pxList.add(v)
                }
            }
            locked = cal.feed(landmarks, pose, pxList.toFloatArray(), 0, pxList.size / 2, cam)
        }

        assertNotNull("Expected VIO-surface calibrator to lock", locked)
        locked!!
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, locked.qualityGrade())
        assertEquals(74.0, locked.baselineMm, 1.0)
        assertEquals(2.0, locked.yawDeg, 0.25)
        assertEquals(2.2, locked.rollDeg, 0.35)
        assertTrue("Expected zSpan >= 200 mm, got ${locked.zSpanMm}", locked.zSpanMm >= 200.0)
        assertTrue("Expected ySpan >= 100 mm, got ${locked.ySpanMm}", locked.ySpanMm >= 100.0)
        assertTrue("Expected azimuthSpan >= 120 deg, got ${locked.azimuthSpanDeg}", locked.azimuthSpanDeg >= 120.0)
        assertTrue("Expected deskMad <= 0.8 mm, got ${locked.deskMadMm}", locked.deskMadMm <= 0.8)
        assertTrue("Expected estErr30cm <= 2.0 mm, got ${locked.estErr30cmMm}", locked.estErr30cmMm <= 2.0)
        assertTrue("Expected activeBins >= 10, got ${locked.activeBins}", locked.activeBins >= 10)
        assertTrue("Expected populated binFill array", cal.lastStatus.binFill.count { it > 0f } >= 10)
    }

    @Test
    fun refinePostGlobalBaRecoversTruePlaneOnReal20261211Scan() {
        val scratch = File("/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/scratch")
        val csv = File(scratch, "frames-201030.csv")
        val laserDir = File(scratch, "laser_cnn_201030/laser_cnn")
        Assume.assumeTrue(csv.isFile && laserDir.isDirectory)

        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        csv.bufferedReader().use { br ->
            val hdr = br.readLine()!!.split(',')
            val iFrame = hdr.indexOf("frame")
            val iVio = hdr.indexOf("vio_pose16")
            while (true) {
                val line = br.readLine() ?: break
                if (line.isBlank()) continue
                val cols = line.split(',')
                val idx = cols.getOrNull(iFrame)?.trim()?.toIntOrNull() ?: continue
                val f32 = File(laserDir, "f%05d.f32".format(idx))
                if (!f32.isFile || f32.length() < 12L * 20) continue
                val vp = cols.getOrNull(iVio)?.trim()?.split(Regex("\\s+")) ?: continue
                if (vp.size < 16) continue
                val d = DoubleArray(16) { k -> vp[k].toDouble() }
                val pose = RigidPose.fromRowMajor16(d, 1.0) ?: continue
                val raw = f32.readBytes()
                val n = raw.size / 12
                val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
                val pts = FloatArray(n * 3) { bb.getFloat() * 0.001f }
                frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts))
            }
        }

        val t0 = System.nanoTime()
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        val elapsedMs = (System.nanoTime() - t0) / 1e6
        println(
            "Real 20261211-201030 refinePostGlobalBa in %.1f ms: %s".format(
                elapsedMs,
                res?.let {
                    "B %.2f->%.2fmm yaw %+.2f->%+.2fdeg roll %+.2f->%+.2fdeg thick %.3f->%.3fmm (span=%.0fdeg, sectors=%d)".format(
                        it.initialPlane.baselineMm, it.refinedPlane.baselineMm,
                        it.initialPlane.yawDeg, it.refinedPlane.yawDeg,
                        it.initialPlane.rollDeg, it.refinedPlane.rollDeg,
                        it.initialErrorMm, it.refinedErrorMm,
                        it.viewAngleSpanDeg, it.clusterCount,
                    )
                },
            ),
        )
        assertNotNull("Expected refinePostGlobalBa to refine 20261211-201030", res)
        res!!
        assertTrue("Expected baseline in 71..76.5 mm, got ${res.refinedPlane.baselineMm}", res.refinedPlane.baselineMm in 71.0..76.5)
        assertTrue("Expected yaw in 1.4..2.5 deg, got ${res.refinedPlane.yawDeg}", res.refinedPlane.yawDeg in 1.4..2.5)
        assertTrue("Expected roll in 1.6..3.2 deg, got ${res.refinedPlane.rollDeg}", res.refinedPlane.rollDeg in 1.6..3.2)
        assertTrue(
            "Expected strong cross-view error reduction: ${res.initialErrorMm} -> ${res.refinedErrorMm}",
            res.refinedErrorMm < 2.35 && res.refinedErrorMm < res.initialErrorMm * 0.70,
        )

        // Verify idempotence: re-running on already-reprojected frames must return null (never drift)!
        val reprojected = frames.map { f ->
            VioLaserPlaneRefiner.InputFrame(f.pose, VioLaserPlaneRefiner.reprojectFramePointsMeters(f.pointsCamM, res.refinedPlane))
        }
        val second = VioLaserPlaneRefiner.refinePostGlobalBa(reprojected)
        assertNull("Already-refined scan must not be re-perturbed on a second pass", second)
    }

    @Test
    fun refinePostGlobalBaLeavesZeroBiasSyntheticScanUntouched() {
        // 360 deg orbit around a crisp flat floor (z=0) + upright box corner (x=0, y=0) with ZERO plane bias.
        val tYaw = Math.toRadians(2.0)
        val tRoll = Math.toRadians(2.2)
        val ny = sin(tRoll); val nz = sin(tYaw); val nx = sqrt(1.0 - ny * ny - nz * nz)
        val dM = -0.074
        val frames = ArrayList<VioLaserPlaneRefiner.InputFrame>()
        for (sec in 0 until 8) {
            val azBase = sec * (kotlin.math.PI / 4.0)
            for (sub in 0 until 6) {
                val az = azBase + (sub - 2.5) * 0.05
                val rOrbit = 0.28 + (sub % 2) * 0.04
                val cx = -rOrbit * cos(az); val cy = -rOrbit * sin(az); val cz = 0.14
                val zx = cos(az) * 0.92; val zy = sin(az) * 0.92; val zz = -0.39
                val xx = sin(az); val xy = -cos(az); val xz = 0.0
                val yx = zy * xz - zz * xy; val yy = zz * xx - zx * xz; val yz = zx * xy - zy * xx
                val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
                val t = doubleArrayOf(
                    -(r[0] * cx + r[1] * cy + r[2] * cz),
                    -(r[3] * cx + r[4] * cy + r[5] * cz),
                    -(r[6] * cx + r[7] * cy + r[8] * cz),
                )
                val pose = RigidPose(r, t)
                val pts = ArrayList<Float>(180)
                // Floor stripe: intersect exact laser plane with z_w = 0
                val ncx = r[2]; val ncy = r[5]; val ncz = r[8]
                val dc = -(ncx * t[0] + ncy * t[1] + ncz * t[2])
                val det = nx * ncz - nz * ncx
                if (abs(det) > 1e-4) {
                    for (k in 0 until 40) {
                        val yc = -0.10 + 0.20 * (k / 39.0)
                        val rhs1 = -(ny * yc + dM)
                        val rhs2 = -(ncy * yc + dc)
                        val xc = (rhs1 * ncz - nz * rhs2) / det
                        val zc = (nx * rhs2 - ncx * rhs1) / det
                        if (zc in 0.12..0.75) {
                            pts.add(xc.toFloat()); pts.add(yc.toFloat()); pts.add(zc.toFloat())
                        }
                    }
                }
                if (pts.size >= 60) frames.add(VioLaserPlaneRefiner.InputFrame(pose, pts.toFloatArray()))
            }
        }
        val res = VioLaserPlaneRefiner.refinePostGlobalBa(frames)
        assertNull("Zero-bias calibrated scan must never be modified", res)
    }

    @Test
    fun laserOnlyExporterNeverOverwritesSavedAutoLaserPlane() {
        val scratch = File("/home/tomppi/.gemini/antigravity/brain/50c65be5-7b91-46c7-a00f-94f8ec89fcd9/scratch/scan_112059")
        val tmpRoot = File.createTempFile("exporter_purity_", "").apply { delete(); mkdirs() }
        try {
            val sessionDir = File(tmpRoot, "session").apply { mkdirs() }
            val filesDir = File(tmpRoot, "files").apply { mkdirs() }
            val laserDir = File(sessionDir, "laser").apply { mkdirs() }

            // Seed a saved auto_laser_plane.json that export MUST NEVER overwrite.
            val savedPlaneFile = File(filesDir, "auto_laser_plane.json")
            val sentinelPlane = AutoLaserPlane.PlaneModel(
                nx = 0.948, ny = -0.044, nz = 0.315, dMm = -68.8,
                residualMadMm = 0.45, inlierCount = 500, zSpanMm = 260.0,
                source = AutoLaserPlane.SOURCE_VIO_SURFACE,
                azimuthSpanDeg = 160.0, deskMadMm = 0.42,
            )
            assertTrue(AutoLaserPlane().apply { seedPlane(sentinelPlane) }.saveToFile(savedPlaneFile))
            val savedBytesBefore = savedPlaneFile.readText()

            // Build a 32-frame VIO laser session (with synthetic biased points that would trigger
            // refinement if enabled).
            val csvSb = StringBuilder(
                "frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance,reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg\n",
            )
            for (fi in 0 until 32) {
                val az = Math.toRadians(fi * 360.0 / 32.0)
                val cx = 0.22 * cos(az); val cy = 0.22 * sin(az); val cz = 0.14
                var zx = -cx; var zy = -cy; var zz = -cz
                val zl = sqrt(zx * zx + zy * zy + zz * zz); zx /= zl; zy /= zl; zz /= zl
                var xx = zy; var xy = -zx; val xl = sqrt(xx * xx + xy * xy); xx /= xl; xy /= xl
                val yx = -zz * xy; val yy = zz * xx; val yz = zx * xy - zy * xx
                val tx = -(xx * cx + xy * cy); val ty = -(yx * cx + yy * cy + yz * cz); val tz = -(zx * cx + zy * cy + zz * cz)
                val poseStr = "$xx $xy 0.0 $tx $yx $yy $yz $ty $zx $zy $zz $tz 0 0 0 1"
                csvSb.append("$fi,${fi * 33_000_000L},1,0,0,0,0,0,0,0,0,220,0,700,700,320,240,2,20,4.0,20,,$poseStr,\n")
                val bb = ByteBuffer.allocate(20 * 3 * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (k in 0 until 20) {
                    val y = -40f + 4f * k
                    val z = 220f + 2f * (k % 5)
                    val x = (68.8f - 0.315f * z + 0.044f * y) / 0.948f
                    bb.putFloat(x); bb.putFloat(y); bb.putFloat(z)
                }
                File(laserDir, "f%05d.f32".format(fi)).writeBytes(bb.array())
            }
            File(sessionDir, "frames.csv").writeText(csvSb.toString())

            // Default export (planeRefinementEnabled = false) even with globalBaAccepted = true
            // must skip all post-scan plane refinement and keep auto_laser_plane.json untouched.
            val resDefault = LaserOnlyExporter.export(
                sessionDir = sessionDir,
                filesDir = filesDir,
                globalBaAccepted = true,
            )
            assertNull("Default export must not run post-scan plane refiner", resDefault.planeRefinedSummary)
            assertEquals("Saved auto_laser_plane.json must remain byte-for-byte untouched", savedBytesBefore, savedPlaneFile.readText())

            // Even explicit opt-in planeRefinementEnabled = true must stay strictly session-only.
            val resOptIn = LaserOnlyExporter.export(
                sessionDir = sessionDir,
                filesDir = filesDir,
                planeRefinementEnabled = true,
                globalBaAccepted = true,
            )
            assertEquals("Opt-in refinement must never overwrite auto_laser_plane.json", savedBytesBefore, savedPlaneFile.readText())
            val optInSummary = resOptIn.planeRefinedSummary
            if (optInSummary != null) {
                assertTrue(optInSummary.contains("session-only"))
            }
            // Keep unused local clean.
            assertTrue(scratch.name.isNotEmpty())
        } finally {
            tmpRoot.deleteRecursively()
        }
    }

    @Test
    fun highResWideStlVoxelScalingAndFrameResultCapacity() {
        // Default Auto STL voxel detail scales cleanly with Wide capture resolution so 1920/4K scans
        // preserve fine geometry while explicit user overrides are respected verbatim.
        val dummyBoard = AppSettings.Board(8, 8, 45.0, 33.3, 5)
        val dummyDraw = AppSettings.Draw(true, true, true, true, true)
        val dummyPhotos = AppSettings.Photos("both", 5.0, 50.0, 10.0, 40.0, 8.0, true)
        val base = AppSettings(
            targetFps = 60, autoResolution = false, maxLongSide = 0, cameraId = "0",
            manualFocus = false, focusDiopters = 3f, manualExposure = false, exposureUs = 8000,
            iso = 400, exposureComp = 0, board = dummyBoard, laserEnabled = true, laserColor = "red",
            laserThresh = 20, laserMinSat = 60, laserWithoutBoard = true, volumeHeightMm = 0.0,
            volumeMarginMm = 20.0, calibViews = 64, planeViews = 10, aruco3 = false,
            roiTracking = true, draw = dummyDraw, photos = dummyPhotos, expertMode = false,
            trackerDebug = false, boardConfirmed = null,
            captureRangeEnabled = true, captureToleranceCm = 12,
            laserStlVoxelMm = AppSettings.DEFAULT_LASER_STL_VOXEL_MM,
        )
        assertEquals(0.4f, base.resolvedLaserStlVoxelMm(4080), 1e-4f)
        assertEquals(0.4f, base.resolvedLaserStlVoxelMm(4000), 1e-4f)
        assertEquals(0.5f, base.resolvedLaserStlVoxelMm(1920), 1e-4f)
        assertEquals(0.8f, base.resolvedLaserStlVoxelMm(960), 1e-4f)
        assertEquals(0.3f, base.copy(laserStlVoxelMm = 0.3f).resolvedLaserStlVoxelMm(4080), 1e-4f)
        assertEquals(1.2f, base.copy(laserStlVoxelMm = 1.2f).resolvedLaserStlVoxelMm(4080), 1e-4f)

        // FrameResult default capacity must hold a full 3060-pt 4080x3060 stripe without frame-1 drop.
        assertTrue(FrameResult().data.size >= 48 * 1024)

        // Streaming zero-copy SplatExporter.writeHeightColoredSplatMm must produce valid 32-byte records.
        val tmpSplat = File.createTempFile("streaming_splat_", ".splat")
        try {
            val pts = floatArrayOf(
                0.01f, 0.02f, 0.00f,
                0.03f, 0.02f, 0.01f,
                0.01f, 0.04f, 0.02f,
                0.03f, 0.04f, 0.03f,
            )
            val written = SplatExporter.writeHeightColoredSplatMm(tmpSplat, pts, 4, 0.0f, 0.03f)
            assertEquals(4, written)
            assertEquals(4L * 32L, tmpSplat.length())
        } finally {
            tmpSplat.delete()
        }
    }

    @Test
    fun viewfinderFreezeGateLifecycle() {
        val gate = MainActivity.ViewfinderFreezeGate()
        val scanA = File("/tmp/scan_a")
        val scanB = File("/tmp/scan_b")

        // Before resume, camera cannot open; once resumed, it can.
        assertFalse(gate.canStartCamera())
        assertTrue(gate.onResume())
        assertTrue(gate.canStartCamera())

        // Freezing on capture finish blocks camera start until that scan's processing finishes.
        gate.freezeFor(scanA)
        assertTrue(gate.isFrozen)
        assertFalse(gate.canStartCamera())
        assertFalse(gate.resumeAfter(scanB)) // wrong scan token ignored
        assertTrue(gate.isFrozen)
        assertTrue(gate.resumeAfter(scanA))  // resumes immediately when still foregrounded
        assertFalse(gate.isFrozen)
        assertTrue(gate.canStartCamera())

        // Backgrounding + foregrounding mid-export keeps camera frozen until processing ends.
        gate.freezeFor(scanA)
        gate.onPause()
        assertFalse(gate.onResume())
        assertFalse(gate.canStartCamera())
        assertTrue(gate.resumeAfter(scanA))
        assertTrue(gate.canStartCamera())

        // Export finishing while paused must NOT open camera in background, but next onResume must.
        gate.freezeFor(scanB)
        gate.onPause()
        assertFalse(gate.resumeAfter(scanB))
        assertFalse(gate.isFrozen)
        assertFalse(gate.canStartCamera())
        assertTrue(gate.onResume())
        assertTrue(gate.canStartCamera())

        // Manual New Scan unfreezes immediately and stale completion is ignored.
        gate.freezeFor(scanA)
        assertTrue(gate.resumeAfter(null))
        assertTrue(gate.canStartCamera())
        assertFalse(gate.resumeAfter(scanA))
    }

    @Test
    fun mapWideNormRectToVio640MonoAndStereoWideToUltrawide() {
        // 1. Mono-Wide VIO: exact 1:1 scaling into 640x480
        val mono = VioRunner.mapWideNormRectToVio640(
            nx0 = 0.25f, ny0 = 0.20f, nx1 = 0.75f, ny1 = 0.80f,
            wideGuess = null,
            stereoVioCamera = null,
        )
        assertEquals(160f, mono[0], 0.01f)
        assertEquals(96f, mono[1], 0.01f)
        assertEquals(480f, mono[2], 0.01f)
        assertEquals(384f, mono[3], 0.01f)

        // 2. Stereo Wide -> 120° Ultrawide VIO: Wide center square projects to a tighter centered UW rect
        // shifted cleanly by the 16 mm baseline at 35 cm working distance.
        val wideG = IntrinsicsGuess(
            fx = 1400.0, fy = 1400.0, cx = 960.0, cy = 720.0,
            dist = DoubleArray(5), width = 1920.0, height = 1440.0,
        )
        val uwG = IntrinsicsGuess(
            fx = 750.0, fy = 750.0, cx = 960.0, cy = 720.0,
            dist = DoubleArray(5), width = 1920.0, height = 1440.0,
        )
        // tUwFromWide: pure translation tx = +0.016 m (16 mm baseline along +X)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.016,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val tWideFromUw = doubleArrayOf(
            1.0, 0.0, 0.0, -0.016,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val stereoCam = StereoVioCamera(
            uwIntrinsics = uwG,
            tUwFromWide = tUwFromWide,
            tWideFromUw = tWideFromUw,
        )
        val uwRect = VioRunner.mapWideNormRectToVio640(
            nx0 = 0.25f, ny0 = 0.25f, nx1 = 0.75f, ny1 = 0.75f,
            wideGuess = wideG,
            stereoVioCamera = stereoCam,
            refDepthM = 0.35,
        )
        val wUw = uwRect[2] - uwRect[0]
        val hUw = uwRect[3] - uwRect[1]
        // Expected width: 0.5 * 1920 / 1400 * (750 * 640 / 1920) = 0.6857 * 250 = 171.4 px
        assertEquals(171.4f, wUw, 2.0f)
        // Expected height: 0.5 * 1440 / 1400 * (750 * 480 / 1440) = 0.5143 * 250 = 128.6 px
        assertEquals(128.6f, hUw, 2.0f)
        // Center X shifted by fx_uw640 * (0.016 / 0.35) = 250 * 0.0457 = +11.4 px right of 320
        val cxUw = 0.5f * (uwRect[0] + uwRect[2])
        assertEquals(331.4f, cxUw, 2.0f)
        assertTrue("Projected UW rect must stay inside 640x480", uwRect[0] >= 0f && uwRect[2] <= 640f && uwRect[1] >= 0f && uwRect[3] <= 480f)

        // 3. Fallback when wideGuess is null in stereo UW mode uses centered uwFallbackCrop (0.66)
        val fb = VioRunner.mapWideNormRectToVio640(
            nx0 = 0.0f, ny0 = 0.0f, nx1 = 1.0f, ny1 = 1.0f,
            wideGuess = null,
            stereoVioCamera = stereoCam,
            uwFallbackCrop = 0.66f,
        )
        assertEquals(640f * 0.17f, fb[0], 0.5f)
        assertEquals(480f * 0.17f, fb[1], 0.5f)
        assertEquals(640f * 0.83f, fb[2], 0.5f)
        assertEquals(480f * 0.83f, fb[3], 0.5f)
    }
}
