package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

class VioSurfaceLaserCalibratorTest {

    /** Builds a world->camera RigidPose (metres) looking roughly downward (-Z_w) at a table Z_w = 0. */
    private fun makePoseLookingAtTable(
        camPosWM: DoubleArray,
        yawRad: Double = 0.0,
        tiltFromDownRad: Double = 0.15,
    ): RigidPose {
        // Camera +Z looks mostly along (sin(tilt)*cos(yaw), sin(tilt)*sin(yaw), -cos(tilt))
        val zc = doubleArrayOf(
            sin(tiltFromDownRad) * cos(yawRad),
            sin(tiltFromDownRad) * sin(yawRad),
            -cos(tiltFromDownRad),
        )
        val upHint = doubleArrayOf(-sin(yawRad), cos(yawRad), 0.0)
        // x_c = normalize(upHint × z_c)
        val rx0 = upHint[1] * zc[2] - upHint[2] * zc[1]
        val ry0 = upHint[2] * zc[0] - upHint[0] * zc[2]
        val rz0 = upHint[0] * zc[1] - upHint[1] * zc[0]
        val rLen = sqrt(rx0 * rx0 + ry0 * ry0 + rz0 * rz0)
        val xc = doubleArrayOf(rx0 / rLen, ry0 / rLen, rz0 / rLen)
        // y_c = z_c × x_c
        val yc = doubleArrayOf(
            zc[1] * xc[2] - zc[2] * xc[1],
            zc[2] * xc[0] - zc[0] * xc[2],
            zc[0] * xc[1] - zc[1] * xc[0],
        )
        // Rows of R_cw are xc, yc, zc
        val r = doubleArrayOf(
            xc[0], xc[1], xc[2],
            yc[0], yc[1], yc[2],
            zc[0], zc[1], zc[2],
        )
        // t_cw = -R_cw * C_w
        val t = doubleArrayOf(
            -(r[0] * camPosWM[0] + r[1] * camPosWM[1] + r[2] * camPosWM[2]),
            -(r[3] * camPosWM[0] + r[4] * camPosWM[1] + r[5] * camPosWM[2]),
            -(r[6] * camPosWM[0] + r[7] * camPosWM[1] + r[8] * camPosWM[2]),
        )
        return RigidPose(r, t)
    }

    /** Distorts a normalized ray (xn, yn) using Brown-Conrady model into pixel (u, v). */
    private fun projectDistorted(
        xn: Double,
        yn: Double,
        cam: StereoLaserTriangulator.CameraModel,
    ): Pair<Float, Float> {
        val r2 = xn * xn + yn * yn
        val k1 = cam.dist.getOrElse(0) { 0.0 }
        val k2 = cam.dist.getOrElse(1) { 0.0 }
        val p1 = cam.dist.getOrElse(2) { 0.0 }
        val p2 = cam.dist.getOrElse(3) { 0.0 }
        val k3 = cam.dist.getOrElse(4) { 0.0 }
        val rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        return Pair((cam.fx * xd + cam.cx).toFloat(), (cam.fy * yd + cam.cy).toFloat())
    }

    /**
     * Synthesizes distorted Wide laser pixels from the exact 3D intersection of a rigid camera-frame
     * laser plane `(lx, ly, lz, ldMm)` with a flat world table `Z_w = 0`.
     */
    private fun synthLaserPixelsOnTable(
        pose: RigidPose,
        cam: StereoLaserTriangulator.CameraModel,
        lx: Double,
        ly: Double,
        lz: Double,
        ldMm: Double,
        pxNoise: Double,
        rng: Random,
        includeTableEdgeSpillover: Boolean = false,
    ): FloatArray {
        val r = pose.r
        val tx = pose.t[0] * 1000.0
        val ty = pose.t[1] * 1000.0
        val tz = pose.t[2] * 1000.0
        // Table plane in world: n_w = (0, 0, 1), d_w = 0 -> in cam frame: n_c = col 2 of R_cw
        val ncx = r[2]; val ncy = r[5]; val ncz = r[8]
        val dc = -(ncx * tx + ncy * ty + ncz * tz)

        val pxList = ArrayList<Float>(160)
        // Sweep camera-frame y_c across the field of view and solve the 2x2 linear system:
        //   lx * x + lz * z = -(ly * y + ldMm)
        //   ncx * x + ncz * z = -(ncy * y + dc)
        val det = lx * ncz - lz * ncx
        if (abs(det) < 1e-6) return FloatArray(0)
        for (i in 0 until 80) {
            val yc = -110.0 + 220.0 * (i / 79.0)
            val rhs1 = -(ly * yc + ldMm)
            val rhs2 = -(ncy * yc + dc)
            val xc = (rhs1 * ncz - lz * rhs2) / det
            val zc = (lx * rhs2 - ncx * rhs1) / det
            if (zc < 120.0 || zc > 600.0) continue
            val (u, v) = projectDistorted(xc / zc, yc / zc, cam)
            if (u in 20f..(cam.width - 20f) && v in 20f..(cam.height - 20f)) {
                pxList.add((u + (rng.nextDouble() - 0.5) * 2.0 * pxNoise).toFloat())
                pxList.add((v + (rng.nextDouble() - 0.5) * 2.0 * pxNoise).toFloat())
            }
        }
        if (includeTableEdgeSpillover) {
            // Add bogus laser rays hitting a wall well outside the 120 mm table landmark patch
            // (world X ≈ +0.30 m when projected onto Z_w = 0).
            for (i in 0 until 20) {
                val wx = 300.0
                val wy = -80.0 + 8.0 * i
                val wz = 0.0
                val xc = r[0] * wx + r[1] * wy + r[2] * wz + tx
                val yc = r[3] * wx + r[4] * wy + r[5] * wz + ty
                val zc = r[6] * wx + r[7] * wy + r[8] * wz + tz
                if (zc > 120.0) {
                    val (u, v) = projectDistorted(xc / zc, yc / zc, cam)
                    if (u in 10f..(cam.width - 10f) && v in 10f..(cam.height - 10f)) {
                        pxList.add(u)
                        pxList.add(v)
                    }
                }
            }
        }
        return pxList.toFloatArray()
    }

    private fun synthFlatTableLandmarksM(
        count: Int,
        halfExtentM: Double,
        noiseM: Double,
        outlierCount: Int,
        rng: Random,
    ): FloatArray {
        val out = FloatArray((count + outlierCount) * 3)
        for (i in 0 until count) {
            out[i * 3] = ((rng.nextDouble() - 0.5) * 2.0 * halfExtentM).toFloat()
            out[i * 3 + 1] = ((rng.nextDouble() - 0.5) * 2.0 * halfExtentM).toFloat()
            out[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 2.0 * noiseM).toFloat()
        }
        for (i in 0 until outlierCount) {
            val k = count + i
            out[k * 3] = ((rng.nextDouble() - 0.5) * 2.0 * halfExtentM).toFloat()
            out[k * 3 + 1] = ((rng.nextDouble() - 0.5) * 2.0 * halfExtentM).toFloat()
            out[k * 3 + 2] = (0.04 + rng.nextDouble() * 0.12).toFloat()
        }
        return out
    }

    @Test
    fun recoversExactTiltedLaserPlaneFromFlatTableVioLandmarksWithDistortion() {
        // Matches real Fold5 laser geometry observed on 182948: n ≈ (0.9939, -0.030, +0.106), d = -62 mm.
        val rawN = doubleArrayOf(0.9939, -0.030, 0.106)
        val nLen = sqrt(rawN[0] * rawN[0] + rawN[1] * rawN[1] + rawN[2] * rawN[2])
        val lx = rawN[0] / nLen; val ly = rawN[1] / nLen; val lz = rawN[2] / nLen
        val ldMm = -62.0

        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1320.0,
            fy = 1320.0,
            cx = 958.0,
            cy = 725.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(42)
        val landmarks = synthFlatTableLandmarksM(count = 140, halfExtentM = 0.28, noiseM = 0.0012, outlierCount = 12, rng = rng)
        val cal = VioSurfaceLaserCalibrator()

        // Smooth hand sweep from 170 mm to 440 mm above the table with gentle tilts.
        for (step in 0 until 24) {
            val hM = 0.17 + 0.27 * (step / 23.0)
            val tilt = 0.05 + 0.22 * sin(step * 0.4)
            val yaw = step * 0.25
            val pose = makePoseLookingAtTable(doubleArrayOf(0.02 * sin(step * 0.3), 0.02 * cos(step * 0.3), hM), yaw, abs(tilt))
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.35, rng = rng)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam)
        }

        val plane = cal.lockedPlane
        assertNotNull("Expected VIO-surface calibrator to lock rigid laser plane", plane)
        plane!!
        assertEquals(AutoLaserPlane.SOURCE_VIO_SURFACE, plane.source)
        val cosAng = abs(plane.nx * lx + plane.ny * ly + plane.nz * lz)
        assertTrue("Expected normal alignment > 0.999, got $cosAng", cosAng > 0.999)
        assertEquals(62.0, plane.baselineMm, 1.0)
        assertTrue("Expected zSpan >= 140 mm, got ${plane.zSpanMm}", plane.zSpanMm >= 140.0)
        assertTrue("Expected low MAD <= 1.2 mm, got ${plane.residualMadMm}", plane.residualMadMm <= 1.2)

        // Seed into AutoLaserPlane and verify sub-mm ray-plane triangulation + stereo protection.
        val ap = AutoLaserPlane()
        ap.seedPlane(plane)
        val zTrue = 280.0
        val yTrue = 15.0
        val xTrue = -(ly * yTrue + lz * zTrue + ldMm) / lx
        val (u, v) = projectDistorted(xTrue / zTrue, yTrue / zTrue, cam)
        val tri = ap.triangulateWidePixels(floatArrayOf(u, v, u, v, u, v, u, v), 0, 4, cam)
        assertNotNull(tri)
        assertEquals(zTrue, tri!![2].toDouble(), 0.8)

        // Biased 15 mm stereo frames (d = -38 mm) must NOT overwrite SOURCE_VIO_SURFACE.
        val biasedStereo = FloatArray(180 * 3)
        for (i in 0 until 180) {
            val z = 200.0 + 200.0 * (i / 179.0)
            val y = -80.0 + 160.0 * ((i % 20) / 19.0)
            val x = 38.0 - 0.014 * z
            biasedStereo[i * 3] = x.toFloat()
            biasedStereo[i * 3 + 1] = y.toFloat()
            biasedStereo[i * 3 + 2] = z.toFloat()
        }
        repeat(15) {
            ap.feedStereoPoints(biasedStereo, 180, allowRefit = true, lowMotion = true)
        }
        assertEquals(AutoLaserPlane.SOURCE_VIO_SURFACE, ap.lockedPlane!!.source)
        assertEquals(62.0, ap.lockedPlane!!.baselineMm, 1.0)
    }

    @Test
    fun rejectsCluttered3dSceneAndNeverLocks() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rng = Random(7)
        // Random 3D cloud simulating crib slats + wooden block + laundry basket (not a flat surface).
        val cluttered = FloatArray(160 * 3)
        for (i in 0 until 160) {
            cluttered[i * 3] = ((rng.nextDouble() - 0.5) * 0.45).toFloat()
            cluttered[i * 3 + 1] = ((rng.nextDouble() - 0.5) * 0.45).toFloat()
            cluttered[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 0.30).toFloat()
        }
        val cal = VioSurfaceLaserCalibrator()
        for (step in 0 until 20) {
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.20 + 0.012 * step))
            val px = synthLaserPixelsOnTable(pose, cam, 0.994, 0.0, 0.106, -62.0, 0.2, rng)
            cal.feed(cluttered, pose, px, 0, px.size / 2, cam)
        }
        assertFalse("Cluttered 3D scene must not be accepted as flat surface", cal.lastStatus.surfaceDetected)
        assertNull("Must not lock plane on non-flat 3D clutter", cal.lockedPlane)
        assertEquals(0, cal.lastStatus.totalPoints)
    }

    @Test
    fun refusesToLockWithoutSufficientDepthSpan() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rng = Random(11)
        val landmarks = synthFlatTableLandmarksM(count = 120, halfExtentM = 0.25, noiseM = 0.001, outlierCount = 0, rng = rng)
        val cal = VioSurfaceLaserCalibrator()
        // Hover at nearly constant height 240..270 mm (< 120 mm required span).
        for (step in 0 until 20) {
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.24 + 0.03 * (step / 19.0)), tiltFromDownRad = 0.04)
            val px = synthLaserPixelsOnTable(pose, cam, 0.994, 0.0, 0.106, -62.0, 0.2, rng)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam)
        }
        assertTrue("Flat surface should be detected", cal.lastStatus.surfaceDetected)
        assertTrue("Points should accumulate while hovering", cal.lastStatus.totalPoints >= 60)
        assertNull("Must not lock laser plane with shallow <120 mm depth span", cal.lockedPlane)
    }

    @Test
    fun ignoresTableEdgeSpilloverAndDropsWorldCacheOnVioReboot() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rng = Random(99)
        // Small tabletop patch (120 mm half-extent) with spillover rays outside the patch.
        val smallTable = synthFlatTableLandmarksM(count = 90, halfExtentM = 0.12, noiseM = 0.001, outlierCount = 0, rng = rng)
        val cal = VioSurfaceLaserCalibrator()
        for (step in 0 until 20) {
            val hM = 0.17 + 0.25 * (step / 19.0)
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = step * 0.15, tiltFromDownRad = 0.10)
            val px = synthLaserPixelsOnTable(
                pose, cam, 0.994, -0.02, 0.105, -62.0, 0.3, rng,
                includeTableEdgeSpillover = true,
            )
            cal.feed(smallTable, pose, px, 0, px.size / 2, cam, vioRebootEpoch = 1)
        }
        val locked = cal.lockedPlane
        assertNotNull("Expected lock despite table-edge spillover rays", locked)
        assertEquals(62.0, locked!!.baselineMm, 1.5)

        // After VIO reboot (epoch 1 -> 2), shifted world coordinates with too few landmarks (<14)
        // must drop the stale world surface cache cleanly instead of mis-intersecting.
        val sparsePostReboot = synthFlatTableLandmarksM(count = 8, halfExtentM = 0.10, noiseM = 0.001, outlierCount = 0, rng = rng)
        val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.25))
        val px = synthLaserPixelsOnTable(pose, cam, 0.994, -0.02, 0.105, -62.0, 0.2, rng)
        cal.feed(sparsePostReboot, pose, px, 0, px.size / 2, cam, vioRebootEpoch = 2)
        assertFalse("Stale world surface cache must clear on VIO reboot", cal.lastStatus.surfaceDetected)
    }

    @Test
    fun refitOverlayProjectsVioInliersOffPlaneAndLighterGlueMarksAccurately() {
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1320.0,
            fy = 1320.0,
            cx = 960.0,
            cy = 720.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(123)
        // 60 flat table landmarks (Z = 0) + 12 off-plane points (Z = +40..160 mm) inside Wide FOV
        val landmarks = synthFlatTableLandmarksM(count = 60, halfExtentM = 0.14, noiseM = 0.001, outlierCount = 12, rng = rng)
        // 25 saved LighterGlue virtual-anchor 3D marks on & around the table
        val lgAnchors = synthFlatTableLandmarksM(count = 20, halfExtentM = 0.14, noiseM = 0.002, outlierCount = 5, rng = rng)
        val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.35), yawRad = 0.2, tiltFromDownRad = 0.08)

        val cal = VioSurfaceLaserCalibrator()
        val ov = cal.updateRefitOverlay(landmarks, lgAnchors, pose, cam, vioRebootEpoch = 1)
        assertTrue("Expected flat surface detected in refit overlay", ov.surfaceDetected)
        assertTrue("Expected >= 40 flat-surface VIO inliers projected, got ${ov.surfaceInlierCount}", ov.surfaceInlierCount >= 40)
        assertTrue("Expected >= 5 off-plane VIO points projected, got ${ov.offPlaneCount}", ov.offPlaneCount >= 5)
        assertTrue("Expected >= 15 saved LighterGlue marks projected, got ${ov.anchorMarkCount}", ov.anchorMarkCount >= 15)
        // Verify every projected coordinate lands inside the Wide image bounds.
        for (i in 0 until ov.surfaceInlierCount) {
            assertTrue(ov.surfaceInlierPx[i * 2] in 0f..1920f)
            assertTrue(ov.surfaceInlierPx[i * 2 + 1] in 0f..1440f)
        }
        for (i in 0 until ov.anchorMarkCount) {
            assertTrue(ov.anchorMarkPx[i * 2] in 0f..1920f)
            assertTrue(ov.anchorMarkPx[i * 2 + 1] in 0f..1440f)
        }
    }

    @Test
    fun locksAccuratelyWithRealisticNoisyUwLandmarksAndLighterGlueAnchors() {
        val rawN = doubleArrayOf(0.9939, -0.030, 0.106)
        val nLen = sqrt(rawN[0] * rawN[0] + rawN[1] * rawN[1] + rawN[2] * rawN[2])
        val lx = rawN[0] / nLen; val ly = rawN[1] / nLen; val lz = rawN[2] / nLen
        val ldMm = -62.0

        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920,
            height = 1440,
            fx = 1320.0,
            fy = 1320.0,
            cx = 958.0,
            cy = 725.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(314)
        // Realistic 640x480 120° UW SuperVINS noise (±6 mm on desk) with 45% room-clutter outliers
        // — previously rejected 100% by the 2.5 mm MAD / 65% inlier gate.
        val noisyLm = synthFlatTableLandmarksM(count = 45, halfExtentM = 0.28, noiseM = 0.006, outlierCount = 35, rng = rng)
        // Persistent drift-corrected LighterGlue virtual-anchor 3D marks across the swept desk.
        val lgAnchors = synthFlatTableLandmarksM(count = 80, halfExtentM = 0.30, noiseM = 0.004, outlierCount = 18, rng = rng)
        val clutterBurst = FloatArray(50 * 3) { ((rng.nextDouble() - 0.5) * 0.40).toFloat() }
        val cal = VioSurfaceLaserCalibrator()

        for (step in 0 until 24) {
            val hM = 0.17 + 0.27 * (step / 23.0)
            val tilt = 0.06 + 0.18 * sin(step * 0.35)
            val yaw = step * 0.22
            val pose = makePoseLookingAtTable(doubleArrayOf(0.02 * sin(step * 0.3), 0.02 * cos(step * 0.3), hM), yaw, abs(tilt))
            // Overlay calls on cluttered frames must never wipe cachedSurface or stall feed().
            if (step % 3 == 1) {
                cal.updateRefitOverlay(clutterBurst, FloatArray(0), pose, cam)
            }
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.5, rng = rng)
            cal.feed(noisyLm, pose, px, 0, px.size / 2, cam, loopAnchorPointsM = lgAnchors)
        }

        val plane = cal.lockedPlane
        assertNotNull("Expected VIO-surface calibrator to lock with realistic noisy UW landmarks + LG anchors (diag=${cal.lastDiag})", plane)
        plane!!
        assertEquals(AutoLaserPlane.SOURCE_VIO_SURFACE, plane.source)
        val cosAng = abs(plane.nx * lx + plane.ny * ly + plane.nz * lz)
        assertTrue("Expected normal alignment > 0.998, got $cosAng", cosAng > 0.998)
        assertEquals(62.0, plane.baselineMm, 1.8)
        assertTrue("Expected zSpan >= 110 mm, got ${plane.zSpanMm}", plane.zSpanMm >= 110.0)
    }

    @Test
    fun singleDirectionSweepIsFairUntilRotatedAcrossAnglesAndDeskPolishNailsTruePlane() {
        // Real Fold5 geometry: B=68.8 mm, yaw=+18.4 deg, roll=-2.5 deg
        val yr = Math.toRadians(18.4); val rr = Math.toRadians(-2.5)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -68.8
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1320.0, fy = 1320.0, cx = 958.0, cy = 725.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(77)
        val landmarks = synthFlatTableLandmarksM(count = 220, halfExtentM = 0.32, noiseM = 0.0012, outlierCount = 10, rng = rng)
        val cal = VioSurfaceLaserCalibrator()

        // Phase 1: Sweep 15..45 cm from ONE viewing direction only (azSpan ~ 10 deg).
        for (step in 0 until 24) {
            val hM = 0.15 + 0.30 * (step / 23.0)
            val yaw = Math.toRadians(10.0 * (step / 23.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.12)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.35, rng = rng)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam)
        }
        val phase1 = cal.lockedPlane
        assertNotNull("Expected lock after wide depth sweep", phase1)
        phase1!!
        assertEquals(
            "Single-direction sweep must stay FAIR until user rotates >= 75 deg",
            AutoLaserPlane.QualityGrade.FAIR,
            phase1.qualityGrade(),
        )
        assertTrue(
            "Expected weakReasons to prompt rotation, got ${phase1.weakReasons()}",
            phase1.weakReasons().any { it.contains("rotate") },
        )

        // Phase 2: Rotate 180 deg across the desk while sweeping depth — must NOT overwrite Phase 1's
        // quadrant and must upgrade cleanly to GOOD with sub-mm desk verification!
        for (step in 0 until 24) {
            val hM = 0.16 + 0.28 * (step / 23.0)
            val yaw = Math.toRadians(45.0 + 165.0 * (step / 23.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.14)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.35, rng = rng)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam)
        }
        val phase2 = cal.lockedPlane
        assertNotNull(phase2)
        phase2!!
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, phase2.qualityGrade())
        assertTrue("Expected azimuthSpan >= 140 deg, got ${phase2.azimuthSpanDeg}", phase2.azimuthSpanDeg >= 140.0)
        assertTrue("Expected deskMad <= 0.6 mm, got ${phase2.deskMadMm}", phase2.deskMadMm <= 0.6)
        assertEquals(68.8, phase2.baselineMm, 0.6)
        assertEquals(18.4, phase2.yawDeg, 0.20)
        assertEquals(-2.5, phase2.rollDeg, 0.25)
    }

    @Test
    fun fusedDeskReintersectionHealsNoisyEarlyFramesWithoutStaleTilt() {
        val yr = Math.toRadians(15.0); val rr = Math.toRadians(2.0)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -72.0
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1320.0, fy = 1320.0, cx = 960.0, cy = 720.0,
        )
        val rng = Random(2026)
        val cal = VioSurfaceLaserCalibrator()
        // Early frames only see a small, slightly tilted noisy landmark subset (~1.2 deg noisy tilt),
        // simulating close-range startup before the full desk is mapped.
        val earlyNoisy = FloatArray(28 * 3)
        for (i in 0 until 28) {
            val x = (rng.nextDouble() - 0.5) * 0.14
            val y = (rng.nextDouble() - 0.5) * 0.14
            val z = x * 0.022 + (rng.nextDouble() - 0.5) * 0.002 // ~1.25 deg tilt on small early patch
            earlyNoisy[i * 3] = x.toFloat()
            earlyNoisy[i * 3 + 1] = y.toFloat()
            earlyNoisy[i * 3 + 2] = z.toFloat()
        }
        for (step in 0 until 8) {
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.16 + 0.015 * step), yawRad = 0.0, tiltFromDownRad = 0.10)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.25, rng = rng)
            cal.feed(earlyNoisy, pose, px, 0, px.size / 2, cam)
        }
        // Then full 60x60 cm flat desk landmarks come into view across a 210 deg multi-depth sweep.
        val fullDesk = synthFlatTableLandmarksM(count = 260, halfExtentM = 0.32, noiseM = 0.0008, outlierCount = 12, rng = rng)
        for (step in 0 until 32) {
            val hM = 0.15 + 0.30 * (step / 31.0)
            val yaw = Math.toRadians(210.0 * (step / 31.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.14)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.25, rng = rng)
            cal.feed(fullDesk, pose, px, 0, px.size / 2, cam)
        }
        val plane = cal.lockedPlane
        assertNotNull(plane)
        plane!!
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, plane.qualityGrade())
        assertEquals(72.0, plane.baselineMm, 0.8)
        assertEquals(15.0, plane.yawDeg, 0.25)
        assertEquals(2.0, plane.rollDeg, 0.25)
        assertTrue("Expected crisp fused-desk verification MAD <= 0.6 mm, got ${plane.deskMadMm}", plane.deskMadMm <= 0.6)
    }

    @Test
    fun locksGoodAcrossMidCalibration35mmLiveLoopClosureWorldShift() {
        // Replicates real Fold5 logcat (2026-12-12 13:16): live VioLoopClosure shifted world coords
        // by +35 mm mid-calibration (LOOP #43..#49). Camera-frame surface planes must remain 100%
        // invariant across the shift, never sandwiching cachedSupport or failing to lock!
        val yr = Math.toRadians(18.4); val rr = Math.toRadians(-2.5)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -68.8
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1320.0, fy = 1320.0, cx = 958.0, cy = 725.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(909)
        val lmEpoch0 = synthFlatTableLandmarksM(count = 200, halfExtentM = 0.30, noiseM = 0.0012, outlierCount = 10, rng = rng)
        // Post-loop-closure world frame shifted by (+22 mm X, -15 mm Y, +25 mm Z) -> ||shift|| = 36.5 mm!
        val shiftX = 0.022; val shiftY = -0.015; val shiftZ = 0.025
        val lmEpoch1 = FloatArray(lmEpoch0.size) { idx ->
            when (idx % 3) {
                0 -> (lmEpoch0[idx] + shiftX).toFloat()
                1 -> (lmEpoch0[idx] + shiftY).toFloat()
                else -> (lmEpoch0[idx] + shiftZ).toFloat()
            }
        }
        val cal = VioSurfaceLaserCalibrator()

        // First half (epoch 0): 15..45 cm sweep from 0..80 deg azimuth.
        for (step in 0 until 18) {
            val hM = 0.15 + 0.30 * (step / 17.0)
            val yaw = Math.toRadians(80.0 * (step / 17.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.12)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.35, rng = rng)
            cal.feed(lmEpoch0, pose, px, 0, px.size / 2, cam, loopClosureEpoch = 0)
        }
        // Second half (epoch 1, shifted +36.5 mm in world coords): 15..45 cm sweep from 110..220 deg.
        for (step in 0 until 24) {
            val hM = 0.16 + 0.28 * (step / 23.0)
            val yaw = Math.toRadians(110.0 + 110.0 * (step / 23.0))
            val poseOrig = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.13)
            // Pixel observations are identical physical camera rays; world camera position shifts by (shiftX, shiftY, shiftZ).
            val px = synthLaserPixelsOnTable(poseOrig, cam, lx, ly, lz, ldMm, pxNoise = 0.35, rng = rng)
            val poseShifted = makePoseLookingAtTable(doubleArrayOf(shiftX, shiftY, hM + shiftZ), yawRad = yaw, tiltFromDownRad = 0.13)
            cal.feed(lmEpoch1, poseShifted, px, 0, px.size / 2, cam, loopClosureEpoch = 1)
        }

        val plane = cal.lockedPlane
        assertNotNull("Must lock cleanly across a 36.5 mm live loop-closure world shift (diag=${cal.lastDiag})", plane)
        plane!!
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, plane.qualityGrade())
        assertEquals(68.8, plane.baselineMm, 0.7)
        assertEquals(18.4, plane.yawDeg, 0.25)
        assertEquals(-2.5, plane.rollDeg, 0.25)
        assertTrue("Expected crisp deskMad <= 0.7 mm across loop shift, got ${plane.deskMadMm}", plane.deskMadMm <= 0.7)
        assertTrue("Expected crisp surfaceMad <= 2.0 mm (no sandwiching), got ${plane.surfaceMadMm}", plane.surfaceMadMm <= 2.0)
        assertTrue("Expected azimuthSpan >= 150 deg, got ${plane.azimuthSpanDeg}", plane.azimuthSpanDeg >= 150.0)
    }

    @Test
    fun upgradesSingleAngleFairLockToMultiAngleGoodWithRealUwScatter() {
        // Replicates real Fold5 v1.5.5 logcat (2026-12-12 13:36):
        // Phase 1 locks FAIR at az=8° with realistic 640x480 120° UW landmark scatter (surfaceMad ~4.0-4.6mm).
        // Phase 2 rotates 90..115° across a live 22mm loop-closure shift — must NEVER stall on
        // solve=keep_prev, and must upgrade to GOOD with accurate baseline/yaw/roll.
        val yr = Math.toRadians(8.95); val rr = Math.toRadians(-0.85)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -71.1
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1320.0, fy = 1320.0, cx = 958.0, cy = 725.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(1336)
        // Uniform ±8.0 mm UW landmark scatter -> MAD ≈ 3.8–4.4 mm (matches Fold5 anc=255..320, mad=4.0-4.6mm).
        val lmEpoch0 = synthFlatTableLandmarksM(count = 260, halfExtentM = 0.32, noiseM = 0.0080, outlierCount = 12, rng = rng)
        val shiftX = 0.014; val shiftY = -0.011; val shiftZ = 0.013 // ||shift|| = 22.0 mm
        val lmEpoch1 = FloatArray(lmEpoch0.size) { idx ->
            when (idx % 3) {
                0 -> (lmEpoch0[idx] + shiftX).toFloat()
                1 -> (lmEpoch0[idx] + shiftY).toFloat()
                else -> (lmEpoch0[idx] + shiftZ).toFloat()
            }
        }
        val cal = VioSurfaceLaserCalibrator()

        // Phase 1: narrow single-angle sweep (az=0..8°, 17..48 cm).
        for (step in 0 until 20) {
            val hM = 0.17 + 0.31 * (step / 19.0)
            val yaw = Math.toRadians(8.0 * (step / 19.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.12)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, pxNoise = 0.45, rng = rng)
            cal.feed(lmEpoch0, pose, px, 0, px.size / 2, cam, loopClosureEpoch = 21)
        }
        val phase1 = cal.lockedPlane
        assertNotNull("Phase 1 must lock on narrow sweep", phase1)
        phase1!!
        assertEquals(AutoLaserPlane.QualityGrade.FAIR, phase1.qualityGrade())
        assertTrue("Phase 1 azimuth must be narrow (< 30°), got ${phase1.azimuthSpanDeg}", phase1.azimuthSpanDeg < 30.0)
        assertTrue("Phase 1 surfaceMad should reflect realistic UW scatter (> 2.0 mm), got ${phase1.surfaceMadMm}", phase1.surfaceMadMm > 2.0)

        // Phase 2: live loop closure shifts world by 22 mm while user rotates to 90..115° and sweeps 17..48 cm.
        for (step in 0 until 32) {
            val hM = 0.17 + 0.31 * ((step % 16) / 15.0)
            val yaw = Math.toRadians(90.0 + 25.0 * (step / 31.0))
            val poseOrig = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.12)
            val px = synthLaserPixelsOnTable(poseOrig, cam, lx, ly, lz, ldMm, pxNoise = 0.45, rng = rng)
            val poseShifted = makePoseLookingAtTable(doubleArrayOf(shiftX, shiftY, hM + shiftZ), yawRad = yaw, tiltFromDownRad = 0.12)
            cal.feed(lmEpoch1, poseShifted, px, 0, px.size / 2, cam, loopClosureEpoch = 22)
        }

        val phase2 = cal.lockedPlane
        assertNotNull("Phase 2 must remain locked", phase2)
        phase2!!
        assertTrue(
            "Multi-angle rotation must NOT stall on keep_prev (az=${phase2.azimuthSpanDeg}, diag=${cal.lastDiag}, weak=${phase2.weakReasons()})",
            phase2.azimuthSpanDeg >= 85.0,
        )
        assertEquals(
            "Expected GOOD after 90°+ rotation with real UW scatter (weak=${phase2.weakReasons()}, mad=${phase2.residualMadMm}, desk=${phase2.deskMadMm}, surf=${phase2.surfaceMadMm}, e30=${phase2.estErr30cmMm})",
            AutoLaserPlane.QualityGrade.GOOD,
            phase2.qualityGrade(),
        )
        assertEquals(71.1, phase2.baselineMm, 1.0)
        assertEquals(8.95, phase2.yawDeg, 0.35)
        assertEquals(-0.85, phase2.rollDeg, 0.35)
    }

    @Test
    fun laserLoopClosureDefaultsToOffToPreventOverProcessing() {
        assertFalse(
            "Blind 1D-stripe ICP loop closure must be OFF by default",
            AppSettings.DEFAULT_LASER_LOOP_CLOSURE,
        )
    }

    @Test
    fun shouldFeedLaserDepthToVioBlocksCalibrationAndBadOrStereoPlanes() {
        val goodPlane = AutoLaserPlane.PlaneModel(
            nx = 0.985, ny = -0.045, nz = 0.165, dMm = -73.0,
            residualMadMm = 0.6, inlierCount = 400, zSpanMm = 260.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE, totalPoints = 420,
            activeBins = 12, framesAccepted = 40, ySpanMm = 160.0,
            surfaceMadMm = 2.0, maxBinBiasMm = 0.4, estErr30cmMm = 1.8,
            azimuthSpanDeg = 120.0, deskMadMm = 1.6,
        )
        val fairPlane = goodPlane.copy(surfaceMadMm = 4.79, deskMadMm = 2.48)
        val badPlane = goodPlane.copy(residualMadMm = 1.9, maxBinBiasMm = 2.3, estErr30cmMm = 9.5, deskMadMm = 5.2)
        val stereoPlane = goodPlane.copy(source = AutoLaserPlane.SOURCE_STEREO)

        assertEquals(AutoLaserPlane.QualityGrade.FAIR, fairPlane.qualityGrade())

        // Never feed laser depth back into VIO while calibrating/refitting!
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(true, false, goodPlane))
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(true, true, goodPlane))
        // Never feed stereo-only, FAIR, BAD, null, or unconfirmed baseline-jump planes into live VIO scale
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, false, null))
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, false, stereoPlane))
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, false, fairPlane))
        assertFalse(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, false, badPlane))
        assertFalse(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = goodPlane,
                baselineJumpUnconfirmed = true,
            ),
        )
        // Allow board-calibrated plane or confirmed GOOD VIO-surface plane when not refitting
        assertTrue(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, true, null))
        assertTrue(VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(false, false, goodPlane))
    }

    @Test
    fun acceptsStrongFlatDeskAmidHeavyBackgroundClutterAndPrunesPoisonedEarlyFrames() {
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1325.0, fy = 1325.0, cx = 960.0, cy = 720.0,
            dist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        val nLen = sqrt(0.985 * 0.985 + (-0.045) * (-0.045) + 0.165 * 0.165)
        val lx = 0.985 / nLen; val ly = -0.045 / nLen; val lz = 0.165 / nLen
        val ld = -73.0

        val rng = Random(4242)
        // Build 75 flat desk landmarks (Z_w = 0) + 125 background clutter points (37.5% desk fraction!)
        // Previously rejected 100% by MIN_SURFACE_INLIER_FRAC = 0.42 even with 75 coplanar desk points.
        val deskAndClutter = FloatArray((75 + 125) * 3)
        for (i in 0 until 75) {
            val ix = i % 15; val iy = i / 15
            deskAndClutter[i * 3] = (-0.28 + ix * 0.04).toFloat()
            deskAndClutter[i * 3 + 1] = (-0.16 + iy * 0.08).toFloat()
            deskAndClutter[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 0.004).toFloat()
        }
        for (i in 0 until 125) {
            val idx = 75 + i
            deskAndClutter[idx * 3] = ((rng.nextDouble() - 0.5) * 0.55).toFloat()
            deskAndClutter[idx * 3 + 1] = ((rng.nextDouble() - 0.5) * 0.55).toFloat()
            deskAndClutter[idx * 3 + 2] = (0.04 + rng.nextDouble() * 0.18).toFloat()
        }

        val cal = VioSurfaceLaserCalibrator()
        // Phase 1 (epoch 0): inject 4 poisoned early frames with a 15 mm Z bias (simulating early VIO drift)
        for (k in 0 until 4) {
            val zM = 0.18 + k * 0.05
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, zM), yawRad = 0.0, tiltFromDownRad = 0.15)
            // Synthesize laser pixels from a shifted bogus plane (-88 mm instead of -73 mm!)
            val pxBad = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ld - 15.0, pxNoise = 0.25, rng = rng)
            cal.feed(deskAndClutter, pose, pxBad, 0, pxBad.size / 2, cam, loopClosureEpoch = 0)
        }
        // Phase 2 (epoch 1 after loop closure): sweep cleanly across 16–44 cm and 0°..180° azimuth
        // using the exact true plane (-73 mm) — pruning must evict the 4 poisoned epoch-0 frames!
        var latest: AutoLaserPlane.PlaneModel? = null
        val yaws = doubleArrayOf(0.0, 0.55, 1.15, 1.75, 2.35, 3.05)
        val depths = doubleArrayOf(0.17, 0.21, 0.25, 0.30, 0.35, 0.40, 0.44)
        // First pass through LOOP_SETTLE_FRAMES settle frames
        for (s in 0 until 10) {
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.24), yawRad = 0.2, tiltFromDownRad = 0.16)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ld, pxNoise = 0.25, rng = rng)
            latest = cal.feed(deskAndClutter, pose, px, 0, px.size / 2, cam, loopClosureEpoch = 1)
        }
        for (y in yaws) {
            for (zM in depths) {
                val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, zM), yawRad = y, tiltFromDownRad = 0.16)
                val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ld, pxNoise = 0.25, rng = rng)
                latest = cal.feed(deskAndClutter, pose, px, 0, px.size / 2, cam, loopClosureEpoch = 1)
            }
        }
        assertNotNull("Must lock desk plane despite 37.5% desk fraction amid clutter", latest)
        val locked = latest!!
        assertEquals(
            "Pruning poisoned epoch-0 frames must recover GOOD grade (weak=${locked.weakReasons()}, B=${locked.baselineMm}, mad=${locked.residualMadMm}, desk=${locked.deskMadMm}, bias=${locked.maxBinBiasMm}, e30=${locked.estErr30cmMm})",
            AutoLaserPlane.QualityGrade.GOOD,
            locked.qualityGrade(),
        )
        assertTrue("Expected baseline within 1.5 mm of 73 mm, got ${locked.baselineMm}", abs(locked.baselineMm - 73.0) < 1.5)
    }

    @Test
    fun locksFlatSurfaceWhenInFrustumInlierFractionIs28PercentAfterSvd() {
        // Reproduces exact Fold5 120° UW room clutter (`front=237, inl=66..74 (28%..31%)`) where
        // RANSAC accepted strongFlatDesk but post-SVD previously killed 100% of frames with
        // `post_svd_inliers` because it forgot `&& !strongFlatDeskPost`.
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rawN = doubleArrayOf(0.9929, -0.040, 0.112)
        val nLen = sqrt(rawN[0] * rawN[0] + rawN[1] * rawN[1] + rawN[2] * rawN[2])
        val lx = rawN[0] / nLen; val ly = rawN[1] / nLen; val lz = rawN[2] / nLen
        val ld = -71.0
        val rng = Random(4242)

        // 65 flat desk points + 165 in-frustum 3D clutter points = 230 points (28.3% desk fraction!)
        val cloud = FloatArray((65 + 165) * 3)
        for (i in 0 until 65) {
            val ix = i % 13; val iy = i / 13
            cloud[i * 3] = (-0.18 + ix * 0.03).toFloat()
            cloud[i * 3 + 1] = (-0.10 + iy * 0.05).toFloat()
            cloud[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 0.004).toFloat()
        }
        for (i in 0 until 165) {
            val idx = 65 + i
            cloud[idx * 3] = ((rng.nextDouble() - 0.5) * 0.34).toFloat()
            cloud[idx * 3 + 1] = ((rng.nextDouble() - 0.5) * 0.28).toFloat()
            cloud[idx * 3 + 2] = (0.03 + rng.nextDouble() * 0.18).toFloat()
        }

        val cal = VioSurfaceLaserCalibrator()
        var latest: AutoLaserPlane.PlaneModel? = null
        val yaws = doubleArrayOf(0.0, 0.7, 1.5, 2.3)
        val depths = doubleArrayOf(0.24, 0.28, 0.32, 0.36, 0.40, 0.44)
        for (y in yaws) {
            for (zM in depths) {
                val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, zM), yawRad = y, tiltFromDownRad = 0.12)
                val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ld, pxNoise = 0.25, rng = rng)
                latest = cal.feed(cloud, pose, px, 0, px.size / 2, cam)
            }
        }
        assertTrue("Flat surface at ~28% inlier fraction must be detected (reason=${cal.lastDiag.rejectReason})", cal.lastStatus.surfaceDetected)
        assertNotNull("Must lock laser plane at ~28% in-frustum flat-desk ratio", latest)
        assertEquals(71.0, latest!!.baselineMm, 1.5)
    }

    @Test
    fun refitOverlayProjectsVioSurfacePointsAndAnchorsWhileLaserPaused() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.34), yawRad = 0.0, tiltFromDownRad = 0.12)
        val rng = Random(9911)
        // 48 flat desk VIO landmarks + 12 off-plane landmarks + 10 LighterGlue anchors; zero feed() calls (laser OFF).
        val lm = FloatArray((48 + 12) * 3)
        for (i in 0 until 48) {
            val ix = i % 8; val iy = i / 8
            lm[i * 3] = (-0.14 + ix * 0.04).toFloat()
            lm[i * 3 + 1] = (-0.10 + iy * 0.04).toFloat()
            lm[i * 3 + 2] = ((rng.nextDouble() - 0.5) * 0.002).toFloat()
        }
        for (i in 0 until 12) {
            val idx = 48 + i
            lm[idx * 3] = (-0.10 + (i % 4) * 0.06).toFloat()
            lm[idx * 3 + 1] = (-0.06 + (i / 4) * 0.06).toFloat()
            lm[idx * 3 + 2] = 0.09f
        }
        val anchors = FloatArray(10 * 3)
        for (i in 0 until 10) {
            anchors[i * 3] = (-0.09 + i * 0.02).toFloat()
            anchors[i * 3 + 1] = 0.01f
            anchors[i * 3 + 2] = 0.0f
        }

        val cal = VioSurfaceLaserCalibrator()
        val ov = cal.updateRefitOverlay(
            worldLandmarksM = lm,
            loopAnchorPointsM = anchors,
            poseWorldToCam = pose,
            wideCam = cam,
            vioRebootEpoch = 1,
            laserPaused = true,
        )
        assertTrue("Overlay must detect flat VIO desk even while laser is OFF", ov.surfaceDetected)
        assertTrue("Overlay must flag laserPaused=true when laser search is suppressed", ov.laserPaused)
        assertTrue("Expected >= 40 flat-surface VIO dots, got ${ov.surfaceInlierCount}", ov.surfaceInlierCount >= 40)
        assertTrue("Expected off-plane VIO dots, got ${ov.offPlaneCount}", ov.offPlaneCount >= 8)
        assertTrue("Expected LighterGlue anchor marks, got ${ov.anchorMarkCount}", ov.anchorMarkCount >= 8)
        assertEquals(0, ov.totalPoints)
        assertEquals(ov, cal.lastOverlay)
    }

    @Test
    fun dense64RaysPerFrameIngestsDenseStripeGeometryAndSolvesFast() {
        assertEquals(64, VioSurfaceLaserCalibrator.MAX_RAYS_PER_FRAME)
        val yr = Math.toRadians(16.5); val rr = Math.toRadians(-1.8)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -66.5
        val cam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1320.0, fy = 1320.0, cx = 960.0, cy = 720.0,
            dist = doubleArrayOf(0.075, -0.10, 0.0, 0.0, 0.04),
        )
        val rng = Random(2027)
        val landmarks = synthFlatTableLandmarksM(count = 240, halfExtentM = 0.34, noiseM = 0.001, outlierCount = 10, rng = rng)
        val cal = VioSurfaceLaserCalibrator()

        // Generate dense 240-pixel laser stripes (simulating full 1920x1440 stripe) across 32 frames.
        fun synthDenseStripe(pose: RigidPose): FloatArray {
            val r = pose.r
            val tx = pose.t[0] * 1000.0; val ty = pose.t[1] * 1000.0; val tz = pose.t[2] * 1000.0
            val ncx = r[2]; val ncy = r[5]; val ncz = r[8]
            val dc = -(ncx * tx + ncy * ty + ncz * tz)
            val det = lx * ncz - lz * ncx
            if (abs(det) < 1e-6) return FloatArray(0)
            val out = ArrayList<Float>(520)
            for (i in 0 until 240) {
                val yc = -130.0 + 260.0 * (i / 239.0)
                val rhs1 = -(ly * yc + ldMm)
                val rhs2 = -(ncy * yc + dc)
                val xc = (rhs1 * ncz - lz * rhs2) / det
                val zc = (lx * rhs2 - ncx * rhs1) / det
                if (zc < 125.0 || zc > 550.0) continue
                val (u, v) = projectDistorted(xc / zc, yc / zc, cam)
                if (u in 15f..(cam.width - 15f) && v in 15f..(cam.height - 15f)) {
                    out.add((u + (rng.nextDouble() - 0.5) * 0.6).toFloat())
                    out.add((v + (rng.nextDouble() - 0.5) * 0.6).toFloat())
                }
            }
            return out.toFloatArray()
        }

        var maxFrameAdded = 0
        val t0 = System.nanoTime()
        for (step in 0 until 32) {
            val hM = 0.16 + 0.28 * (step / 31.0)
            val yaw = Math.toRadians(210.0 * (step / 31.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.13)
            val px = synthDenseStripe(pose)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam)
            if (cal.lastDiag.addedPoints > maxFrameAdded) maxFrameAdded = cal.lastDiag.addedPoints
        }
        val elapsedMs = (System.nanoTime() - t0) / 1e6

        val plane = cal.lockedPlane
        assertNotNull("Expected dense 64-ray calibration to lock", plane)
        plane!!
        assertTrue("Expected >= 48 rays/frame ingested (raised from 24 to 64), got $maxFrameAdded", maxFrameAdded >= 48)
        assertTrue("Expected dense totalPoints >= 900, got ${plane.totalPoints}", plane.totalPoints >= 900)
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, plane.qualityGrade())
        assertEquals(66.5, plane.baselineMm, 0.6)
        assertEquals(16.5, plane.yawDeg, 0.20)
        assertEquals(-1.8, plane.rollDeg, 0.20)
        assertTrue("32 dense feeds + solves should finish fast (< 1000 ms on JVM), took $elapsedMs ms", elapsedMs < 1000.0)
    }

    @Test
    fun vioRebootClearsDivergedPreRebootSamplesUnlessGoodLocked() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rng = Random(4401)
        val landmarks = synthFlatTableLandmarksM(count = 140, halfExtentM = 0.28, noiseM = 0.001, outlierCount = 4, rng = rng)
        val cal = VioSurfaceLaserCalibrator()

        // Feed 8 frames in VIO epoch 1 at a shallow Z span (accumulates frames without locking GOOD).
        for (step in 0 until 8) {
            val hM = 0.22 + 0.05 * (step / 7.0)
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = step * 0.25, tiltFromDownRad = 0.10)
            val px = synthLaserPixelsOnTable(pose, cam, 0.996, -0.01, 0.088, -48.5, 0.25, rng)
            cal.feed(landmarks, pose, px, 0, px.size / 2, cam, vioRebootEpoch = 1)
        }
        assertTrue("Expected pre-reboot frames accumulated", cal.lastStatus.framesAccepted >= 4)
        assertTrue("Expected pre-reboot points accumulated", cal.lastStatus.totalPoints >= 40)

        // VIO crashes and reboots (epoch 1 -> 2), first signaled through updateRefitOverlay.
        val postPose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, 0.28), yawRad = 0.0, tiltFromDownRad = 0.08)
        val sparseLm = FloatArray(12) // only 4 landmarks right after reboot
        val ov = cal.updateRefitOverlay(sparseLm, FloatArray(0), postPose, cam, vioRebootEpoch = 2)
        assertEquals("Pre-reboot frames must be wiped on VIO reboot so diverged frames cannot poison new calibration", 0, ov.framesAccepted)
        assertEquals("Pre-reboot points must be wiped on VIO reboot", 0, ov.totalPoints)
        assertNull("Unfinished pre-reboot plane must remain null after reboot", cal.lockedPlane)
    }

    @Test
    fun smoothVioDeskDriftSplitsEpochWithoutSandwichingAndLocksGood() {
        val cam = StereoLaserTriangulator.CameraModel(1920, 1440, 1320.0, 1320.0, 960.0, 720.0)
        val rng = Random(5502)
        val yr = Math.toRadians(6.0); val rr = Math.toRadians(-0.8)
        val lx = cos(yr) * cos(rr); val ly = sin(rr); val lz = sin(yr) * cos(rr)
        val ldMm = -35.8 // Also exercises compact 35.8 mm rig baseline (> 20 mm MIN_BASELINE_MM)

        val baseLandmarks = synthFlatTableLandmarksM(count = 180, halfExtentM = 0.34, noiseM = 0.001, outlierCount = 6, rng = rng)
        val cal = VioSurfaceLaserCalibrator()

        // First half: desk at Z_world = 0.000 m across 14 frames.
        for (step in 0 until 14) {
            val hM = 0.17 + 0.14 * (step / 13.0)
            val yaw = Math.toRadians(110.0 * (step / 13.0))
            val pose = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hM), yawRad = yaw, tiltFromDownRad = 0.11)
            val px = synthLaserPixelsOnTable(pose, cam, lx, ly, lz, ldMm, 0.25, rng)
            cal.feed(baseLandmarks, pose, px, 0, px.size / 2, cam, vioRebootEpoch = 1)
        }

        // Second half: VIO world frame drifts +7.5 mm in Z (smooth drift inside old 14 mm same-plane tolerance,
        // but above SMOOTH_DRIFT_SPLIT_MM = 4.5 mm -> must freeze pre-drift frames and start a clean new epoch).
        val driftM = 0.0075
        val driftedLandmarks = baseLandmarks.copyOf()
        for (i in 0 until driftedLandmarks.size / 3) {
            driftedLandmarks[i * 3 + 2] = (driftedLandmarks[i * 3 + 2] + driftM).toFloat()
        }
        for (step in 0 until 18) {
            val hRelM = 0.28 + 0.20 * (step / 17.0)
            val yaw = Math.toRadians(110.0 + 130.0 * (step / 17.0))
            // Pose in drifted VIO world: camera is hRelM above the drifted desk at Z = driftM.
            val poseRel = makePoseLookingAtTable(doubleArrayOf(0.0, 0.0, hRelM), yawRad = yaw, tiltFromDownRad = 0.11)
            // Shift world origin by -driftM along world Z: t_drifted = t_rel - R * [0, 0, driftM]
            val r = poseRel.r
            val tDrifted = doubleArrayOf(
                poseRel.t[0] - r[2] * driftM,
                poseRel.t[1] - r[5] * driftM,
                poseRel.t[2] - r[8] * driftM,
            )
            val poseDrifted = RigidPose(r, tDrifted)
            // Laser pixels depend strictly on true physical camera-to-desk geometry (poseRel).
            val px = synthLaserPixelsOnTable(poseRel, cam, lx, ly, lz, ldMm, 0.25, rng)
            cal.feed(driftedLandmarks, poseDrifted, px, 0, px.size / 2, cam, vioRebootEpoch = 1)
        }

        val plane = cal.lockedPlane
        assertNotNull("Expected smooth-drift epoch split + 35.8 mm compact rig to lock cleanly", plane)
        plane!!
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, plane.qualityGrade())
        assertEquals(35.8, plane.baselineMm, 1.0)
        assertEquals(6.0, plane.yawDeg, 0.35)
        assertEquals(-0.8, plane.rollDeg, 0.35)
        assertTrue("Desk MAD must stay crisp (<= 2.25 mm) without sandwiching, got ${plane.deskMadMm}", plane.deskMadMm <= 2.25)
    }

    @Test
    fun shouldFeedLaserDepthToVioDisablesBoardFreeTugOfWarOnProtectedStereoRig() {
        val goodOrbit = AutoLaserPlane.PlaneModel(
            nx = 0.999, ny = 0.0, nz = -0.024, dMm = -43.6,
            residualMadMm = 0.55, inlierCount = 400, zSpanMm = 180.0,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
            azimuthSpanDeg = 120.0,
        )
        // Protected-baseline Stereo-UW-VIO + board-free auto-plane -> MUST return false so live
        // laser depth cannot fight 14.92 mm stereo + frozen local_map along the optical axis!
        assertFalse(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = goodOrbit,
                baselineJumpUnconfirmed = false,
                stereoRigHasProtectedBaseline = true,
            ),
        )
        // Physical ChArUco calibrated board plane still feeds even on protected stereo rig.
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = true,
                lockedPlane = goodOrbit,
                baselineJumpUnconfirmed = false,
                stereoRigHasProtectedBaseline = true,
            ),
        )
        // Mono/unprotected rigs still feed GOOD board-free VIO planes as metric scale anchor.
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = goodOrbit,
                baselineJumpUnconfirmed = false,
                stereoRigHasProtectedBaseline = false,
            ),
        )
    }
}
