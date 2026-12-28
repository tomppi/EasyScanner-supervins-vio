package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class GuidedLaserPlaneCalibratorTest {

    private fun rotAxisAngle(ax: Double, ay: Double, az: Double, rad: Double): DoubleArray {
        val len = sqrt(ax * ax + ay * ay + az * az).coerceAtLeast(1e-12)
        val x = ax / len; val y = ay / len; val z = az / len
        val c = cos(rad); val s = sin(rad); val t = 1.0 - c
        return doubleArrayOf(
            t * x * x + c, t * x * y - s * z, t * x * z + s * y,
            t * x * y + s * z, t * y * y + c, t * y * z - s * x,
            t * x * z - s * y, t * y * z + s * x, t * z * z + c,
        )
    }

    private fun matMul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val o = DoubleArray(9)
        for (r in 0..2) {
            for (c in 0..2) {
                o[r * 3 + c] = a[r * 3 + 0] * b[0 * 3 + c] +
                    a[r * 3 + 1] * b[1 * 3 + c] +
                    a[r * 3 + 2] * b[2 * 3 + c]
            }
        }
        return o
    }

    private fun matT3(a: DoubleArray): DoubleArray = doubleArrayOf(
        a[0], a[3], a[6],
        a[1], a[4], a[7],
        a[2], a[5], a[8],
    )

    private fun rotToQuatWxyz(r: DoubleArray): DoubleArray {
        val tr = r[0] + r[4] + r[8]
        val w: Double; val x: Double; val y: Double; val z: Double
        if (tr > 0.0) {
            val s = sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (r[7] - r[5]) / s
            y = (r[2] - r[6]) / s
            z = (r[3] - r[1]) / s
        } else if (r[0] > r[4] && r[0] > r[8]) {
            val s = sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0
            w = (r[7] - r[5]) / s
            x = 0.25 * s
            y = (r[1] + r[3]) / s
            z = (r[2] + r[6]) / s
        } else if (r[4] > r[8]) {
            val s = sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0
            w = (r[2] - r[6]) / s
            x = (r[1] + r[3]) / s
            y = 0.25 * s
            z = (r[5] + r[7]) / s
        } else {
            val s = sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0
            w = (r[3] - r[1]) / s
            x = (r[2] + r[6]) / s
            y = (r[5] + r[7]) / s
            z = 0.25 * s
        }
        val n = sqrt(w * w + x * x + y * y + z * z)
        return doubleArrayOf(w / n, x / n, y / n, z / n)
    }

    /** Builds a world->camera RigidPose (t in metres) looking from `camW` toward `targetW` with world +Z up. */
    private fun lookAtPoseM(camW: DoubleArray, targetW: DoubleArray): RigidPose {
        val fx = targetW[0] - camW[0]
        val fy = targetW[1] - camW[1]
        val fz = targetW[2] - camW[2]
        val fl = sqrt(fx * fx + fy * fy + fz * fz)
        val zx = fx / fl; val zy = fy / fl; val zz = fz / fl
        // Right = normalize(forward × up_world(0,0,1)) = (zy, -zx, 0)
        var rx = zy; var ry = -zx; var rz = 0.0
        val rl = sqrt(rx * rx + ry * ry + rz * rz)
        if (rl < 1e-6) { rx = 1.0; ry = 0.0; rz = 0.0 } else { rx /= rl; ry /= rl; rz /= rl }
        // Camera +Y = down = z × x
        val yx = zy * rz - zz * ry
        val yy = zz * rx - zx * rz
        val yz = zx * ry - zy * rx
        val r = doubleArrayOf(
            rx, ry, rz,
            yx, yy, yz,
            zx, zy, zz,
        )
        val t = doubleArrayOf(
            -(r[0] * camW[0] + r[1] * camW[1] + r[2] * camW[2]),
            -(r[3] * camW[0] + r[4] * camW[1] + r[5] * camW[2]),
            -(r[6] * camW[0] + r[7] * camW[1] + r[8] * camW[2]),
        )
        return RigidPose(r, t)
    }

    @Test
    fun solveFramesWithGlobalBa_recoversExactPlaneDespiteVioDriftAndClutter() {
        // Ground-truth rigid laser plane in Wide camera frame:
        // B = 82.0 mm, yaw = +9.5 deg, roll = -1.8 deg
        val yawRad = Math.toRadians(9.5)
        val rollRad = Math.toRadians(-1.8)
        val rawNx = 1.0
        val rawNy = kotlin.math.tan(rollRad)
        val rawNz = kotlin.math.tan(yawRad)
        val nLen = sqrt(rawNx * rawNx + rawNy * rawNy + rawNz * rawNz)
        val gtNx = rawNx / nLen
        val gtNy = rawNy / nLen
        val gtNz = rawNz / nLen
        val gtDMm = -82.0

        val rng = Random(20261226L)

        // Generate 450 BA 3D landmarks on flat desk Z_world = 0 (with ±0.35 mm noise) + 60 off-plane clutter points.
        val nDesk = 450
        val nClutter = 60
        val baPts = FloatArray((nDesk + nClutter) * 3)
        for (i in 0 until nDesk) {
            baPts[i * 3] = (-0.28 + 0.56 * rng.nextDouble()).toFloat()
            baPts[i * 3 + 1] = (-0.28 + 0.56 * rng.nextDouble()).toFloat()
            baPts[i * 3 + 2] = (rng.nextGaussian() * 0.00035).toFloat()
        }
        for (i in 0 until nClutter) {
            val idx = nDesk + i
            baPts[idx * 3] = (-0.25 + 0.50 * rng.nextDouble()).toFloat()
            baPts[idx * 3 + 1] = (-0.25 + 0.50 * rng.nextDouble()).toFloat()
            baPts[idx * 3 + 2] = (0.04 + 0.14 * rng.nextDouble()).toFloat()
        }

        // Simulate 32 guided calibration frames spanning 16–50 cm depth and all 4 arc quadrants,
        // WITH substantial injected live-VIO drift (+12 mm Z drift + 2.4° pitch drift) that 6-DoF BA corrects!
        val frames = ArrayList<GuidedLaserPlaneCalibrator.CalibFrame>()
        val deltas = DoubleArray(32 * 8)

        for (i in 0 until 32) {
            val ts = 10.0 + i * 0.35
            val azDeg = (i * 360.0 / 32.0) - 180.0
            val azRad = Math.toRadians(azDeg)
            val depthM = 0.17 + (i % 8) * 0.046 // 17 cm .. 49 cm
            val tiltRad = Math.toRadians(22.0 + (i % 3) * 6.0)
            val horizR = depthM * sin(tiltRad)
            val camTrue = doubleArrayOf(
                horizR * cos(azRad),
                horizR * sin(azRad),
                depthM * cos(tiltRad),
            )
            val targetTrue = doubleArrayOf(0.015 * cos(azRad), 0.015 * sin(azRad), 0.0)
            val truePose = lookAtPoseM(camTrue, targetTrue)

            // Generate exact undistorted laser rays where ground-truth laser sheet intersects Z_world = 0.
            // In camera frame, world desk Z_w = 0 has n_c = R * (0,0,1)^T and d_c = -n_c · t_mm.
            val rT = truePose.r
            val txMm = truePose.t[0] * 1000.0
            val tyMm = truePose.t[1] * 1000.0
            val tzMm = truePose.t[2] * 1000.0
            val ncx = rT[2]; val ncy = rT[5]; val ncz = rT[8]
            val dcMm = -(ncx * txMm + ncy * tyMm + ncz * tzMm)

            val rxList = ArrayList<Float>()
            val ryList = ArrayList<Float>()
            for (s in -28..28) {
                val ry = s * 0.014
                // Solve 2x2 for (rx, z) where laser plane (gtN·(rx,ry,1)*z + gtD = 0) & desk (nc·(rx,ry,1)*z + dc = 0) meet:
                // gtNx * (rx*z) + gtNz * z = -gtDMm - gtNy * ry * z
                // ncx  * (rx*z) + ncz  * z = -dcMm  - ncy  * ry * z
                // Let X = rx * z:
                // (gtNx) X + (gtNy * ry + gtNz) z = -gtDMm
                // (ncx)  X + (ncy  * ry + ncz)  z = -dcMm
                val a11 = gtNx; val a12 = gtNy * ry + gtNz
                val a21 = ncx; val a22 = ncy * ry + ncz
                val det = a11 * a22 - a12 * a21
                if (abs(det) < 1e-6) continue
                val xMm = ((-gtDMm) * a22 - a12 * (-dcMm)) / det
                val zMm = (a11 * (-dcMm) - (-gtDMm) * a21) / det
                if (zMm < 120.0 || zMm > 650.0) continue
                val rx = xMm / zMm
                if (abs(rx) > 0.75 || abs(ry) > 0.55) continue
                // Add realistic ~0.35 px sub-pixel laser centroid noise (~0.0005 rad)
                val rxNoisy = rx + rng.nextGaussian() * 0.00045
                val ryNoisy = ry + rng.nextGaussian() * 0.00045
                rxList.add(rxNoisy.toFloat())
                ryList.add(ryNoisy.toFloat())
            }
            assertTrue("Expected >= 25 synthetic laser rays at frame $i", rxList.size >= 25)

            // Inject synthetic live-VIO drift (up to +12 mm Z shift and 2.4° pitch drift) into raw pose,
            // and construct the exact 6-DoF BA correction delta that maps drifted -> true!
            val driftFrac = i / 31.0
            val rRes = rotAxisAngle(1.0, 0.25, -0.1, Math.toRadians(2.4 * driftFrac))
            val dtW = doubleArrayOf(0.006 * driftFrac, -0.005 * driftFrac, 0.012 * driftFrac)
            // Forward delta relation in VioLoopTrajectoryPolisher:
            //   C_true = R_res * C_drift + dtW  =>  C_drift = R_res^T * (C_true - dtW)
            //   R_cw_true = R_cw_drift * R_res^T => R_cw_drift = R_cw_true * R_res
            val rResT = matT3(rRes)
            val rDrift = matMul3(truePose.r, rRes)
            val cDiff = doubleArrayOf(camTrue[0] - dtW[0], camTrue[1] - dtW[1], camTrue[2] - dtW[2])
            val camDrift = doubleArrayOf(
                rResT[0] * cDiff[0] + rResT[1] * cDiff[1] + rResT[2] * cDiff[2],
                rResT[3] * cDiff[0] + rResT[4] * cDiff[1] + rResT[5] * cDiff[2],
                rResT[6] * cDiff[0] + rResT[7] * cDiff[1] + rResT[8] * cDiff[2],
            )
            val tDrift = doubleArrayOf(
                -(rDrift[0] * camDrift[0] + rDrift[1] * camDrift[1] + rDrift[2] * camDrift[2]),
                -(rDrift[3] * camDrift[0] + rDrift[4] * camDrift[1] + rDrift[5] * camDrift[2]),
                -(rDrift[6] * camDrift[0] + rDrift[7] * camDrift[1] + rDrift[8] * camDrift[2]),
            )
            val driftedPose = RigidPose(rDrift, tDrift)

            val q = rotToQuatWxyz(rRes)
            deltas[i * 8 + 0] = ts
            deltas[i * 8 + 1] = q[0]
            deltas[i * 8 + 2] = q[1]
            deltas[i * 8 + 3] = q[2]
            deltas[i * 8 + 4] = q[3]
            deltas[i * 8 + 5] = dtW[0]
            deltas[i * 8 + 6] = dtW[1]
            deltas[i * 8 + 7] = dtW[2]

            frames.add(
                GuidedLaserPlaneCalibrator.CalibFrame(
                    vioTsSec = ts,
                    pose = driftedPose,
                    rx = rxList.toFloatArray(),
                    ry = ryList.toFloatArray(),
                    depthBin = GuidedLaserPlaneCalibrator.depthZoneForMm(depthM * 1000.0),
                    arcQuad = GuidedLaserPlaneCalibrator.arcQuadForRelAzDeg(azDeg),
                    relAzDeg = azDeg,
                    zMedMm = depthM * 1000.0,
                    tiltDeg = Math.toDegrees(tiltRad),
                ),
            )
        }

        val res = GuidedLaserPlaneCalibrator.solveFramesWithGlobalBa(
            rawFrames = frames,
            deltas6DoF = deltas,
            baPointsWorldM = baPts,
            solverLabel = "UnitTest 6-DoF BA",
            solvedOnPc = false,
            baRmsPx = 0.85,
            elapsedSec = 1.2,
        )
        assertTrue("Expected solve success, got: ${res.exceptionOrNull()?.message}", res.isSuccess)
        val solved = res.getOrThrow()
        val p = solved.plane

        assertEquals(AutoLaserPlane.SOURCE_VIO_GUIDED_BA, p.source)
        assertEquals("Baseline mm", 82.0, p.baselineMm, 0.45)
        assertEquals("Yaw deg", 9.5, p.yawDeg, 0.25)
        assertEquals("Roll deg", -1.8, p.rollDeg, 0.25)
        assertTrue("Expected deskMadMm < 0.8 mm, got ${p.deskMadMm}", p.deskMadMm < 0.8)
        assertTrue("Expected residualMadMm < 0.4 mm, got ${p.residualMadMm}", p.residualMadMm < 0.4)
        assertTrue("Expected maxBinBiasMm < 0.4 mm, got ${p.maxBinBiasMm}", p.maxBinBiasMm < 0.4)
        assertEquals("Expected GOOD grade, weak=${p.weakReasons()}", AutoLaserPlane.QualityGrade.GOOD, p.qualityGrade())
    }

    @Test
    fun coachProgression_guidesWaitVioSurfaceLaserSpeedAndCoverage() {
        val cal = GuidedLaserPlaneCalibrator()
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720, fx = 720.0, fy = 720.0, cx = 480.0, cy = 360.0,
            dist = DoubleArray(5),
        )
        val pose = lookAtPoseM(doubleArrayOf(0.0, 0.14, 0.26), doubleArrayOf(0.0, 0.0, 0.0))

        // 1. Before VIO init -> WAIT_VIO
        val st1 = cal.feedAndRenderOverlay(
            vioReady = false, vioTsSec = 1.0, vioRebootEpoch = 0,
            worldLandmarksM = FloatArray(0), loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = null, widePx = FloatArray(0), wideOffset = 0, wideCount = 0,
            wideCam = wideCam, motionAcceptable = true, laserPaused = false,
        )
        assertEquals(GuidedLaserPlaneCalibrator.Phase.WAIT_VIO, st1.phase)
        assertFalse(st1.vioReady)

        // 2. VIO ready, no landmarks -> FIND_SURFACE
        val st2 = cal.feedAndRenderOverlay(
            vioReady = true, vioTsSec = 1.1, vioRebootEpoch = 0,
            worldLandmarksM = FloatArray(0), loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = pose, widePx = FloatArray(0), wideOffset = 0, wideCount = 0,
            wideCam = wideCam, motionAcceptable = true, laserPaused = false,
        )
        assertEquals(GuidedLaserPlaneCalibrator.Phase.FIND_SURFACE, st2.phase)
        assertTrue(st2.vioReady)
        assertFalse(st2.surfaceDetected)

        // Build clean flat-desk landmarks on Z=0
        val deskLm = FloatArray(45 * 3)
        var k = 0
        for (ix in -4..4) {
            for (iy in -2..2) {
                deskLm[k++] = ix * 0.03f
                deskLm[k++] = iy * 0.03f
                deskLm[k++] = 0.0f
            }
        }
        val laserPx = FloatArray(40 * 2)
        for (i in 0 until 40) {
            laserPx[i * 2] = 520f
            laserPx[i * 2 + 1] = 160f + i * 10f
        }

        // 3. Flat desk detected, laser paused -> LASER_OFF
        val st3 = cal.feedAndRenderOverlay(
            vioReady = true, vioTsSec = 1.2, vioRebootEpoch = 0,
            worldLandmarksM = deskLm, loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = pose, widePx = FloatArray(0), wideOffset = 0, wideCount = 0,
            wideCam = wideCam, motionAcceptable = true, laserPaused = true,
        )
        assertEquals(GuidedLaserPlaneCalibrator.Phase.LASER_OFF, st3.phase)
        assertTrue(st3.surfaceDetected)
        assertTrue(st3.liveDepthCm.isFinite())

        // 4. Laser on, moving too fast -> MOVE_SLOWER
        val st4 = cal.feedAndRenderOverlay(
            vioReady = true, vioTsSec = 1.3, vioRebootEpoch = 0,
            worldLandmarksM = deskLm, loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = pose, widePx = laserPx, wideOffset = 0, wideCount = 40,
            wideCam = wideCam, motionAcceptable = false, laserPaused = false,
        )
        assertEquals(GuidedLaserPlaneCalibrator.Phase.MOVE_SLOWER, st4.phase)
        assertEquals(0, st4.framesAccepted)

        // 5. Laser on, smooth motion -> COLLECTING + frame accepted + live depth & compass active
        val st5 = cal.feedAndRenderOverlay(
            vioReady = true, vioTsSec = 1.4, vioRebootEpoch = 0,
            worldLandmarksM = deskLm, loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = pose, widePx = laserPx, wideOffset = 0, wideCount = 40,
            wideCam = wideCam, motionAcceptable = true, laserPaused = false,
        )
        assertEquals(GuidedLaserPlaneCalibrator.Phase.COLLECTING, st5.phase)
        assertEquals(1, st5.framesAccepted)
        assertTrue(st5.liveDepthCm in 20f..40f)
        assertTrue(st5.liveRelAzDeg.isFinite())
        assertNotNull(cal.exportCalibFramesJson())
    }

    @Test
    fun laserVioUnlockAndOldOrBadCalibrationNoticePolicy() {
        val nowMs = 1_798_000_000_000L
        val freshGuidedGood = AutoLaserPlane.PlaneModel(
            nx = 0.99, ny = 0.0, nz = 0.14, dMm = -82.0,
            residualMadMm = 0.45, inlierCount = 600, zSpanMm = 240.0,
            source = AutoLaserPlane.SOURCE_VIO_GUIDED_BA,
            maxBinBiasMm = 0.35, estErr30cmMm = 1.4, azimuthSpanDeg = 140.0, deskMadMm = 0.95,
            calibratedAtMs = nowMs - 2 * 86_400_000L, // 2 days old
        )
        val staleGuidedGood = freshGuidedGood.copy(
            calibratedAtMs = nowMs - 20 * 86_400_000L, // 20 days old (> 14d)
        )
        val fairGuided = freshGuidedGood.copy(
            zSpanMm = 140.0, // below 170 mm GOOD threshold -> FAIR
        )
        val badGuided = freshGuidedGood.copy(
            residualMadMm = 2.1, // > 1.5 mm -> BAD
        )
        val legacyOrbitGood = AutoLaserPlane.PlaneModel(
            nx = 0.99, ny = 0.0, nz = 0.14, dMm = -82.0,
            residualMadMm = 0.55, inlierCount = 400, zSpanMm = 200.0,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
            azimuthSpanDeg = 120.0,
            calibratedAtMs = nowMs - 86_400_000L,
        )

        assertEquals(AutoLaserPlane.QualityGrade.GOOD, freshGuidedGood.qualityGrade())
        assertEquals(AutoLaserPlane.QualityGrade.FAIR, fairGuided.qualityGrade())
        assertEquals(AutoLaserPlane.QualityGrade.BAD, badGuided.qualityGrade())

        // 1. Trust ANY calibrated laser plane for live laser-VIO (never block on grade, age, or
        //    baseline jump since mounts without a Z lock naturally shift baseline). Only stay OFF
        //    during calibration itself (`showPlaneRefitMarks = true`) or for uncalibrated stereo.
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = freshGuidedGood,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )
        assertFalse(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = true,
                usingCalibratedPlane = false,
                lockedPlane = freshGuidedGood,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = staleGuidedGood,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = fairGuided,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = badGuided,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )
        assertTrue(
            VioSurfaceLaserCalibrator.shouldFeedLaserDepthToVio(
                showPlaneRefitMarks = false,
                usingCalibratedPlane = false,
                lockedPlane = legacyOrbitGood,
                stereoRigHasProtectedBaseline = true,
                nowMs = nowMs,
            ),
        )

        // 2. Non-blocking calibration notices: null for fresh GOOD, informative notice for old/legacy/weak.
        assertEquals(
            null,
            AutoLaserPlane.calibrationNotice(false, 0L, freshGuidedGood, nowMs),
        )
        assertEquals(
            null,
            AutoLaserPlane.calibrationNotice(true, nowMs - 86_400_000L, null, nowMs),
        )
        val staleNotice = AutoLaserPlane.calibrationNotice(false, 0L, staleGuidedGood, nowMs)
        assertNotNull(staleNotice)
        assertTrue(staleNotice!!.fullMessage.contains("20d"))
        assertTrue(staleNotice.fullMessage.contains("calibrate again"))

        val legacyNotice = AutoLaserPlane.calibrationNotice(false, 0L, legacyOrbitGood, nowMs)
        assertNotNull(legacyNotice)
        assertTrue(legacyNotice!!.fullMessage.contains("Old"))

        val badNotice = AutoLaserPlane.calibrationNotice(false, 0L, badGuided, nowMs)
        assertNotNull(badNotice)
        assertTrue(badNotice!!.isBad)
        assertTrue(badNotice.fullMessage.contains("BAD"))

        val oldBoardNotice = AutoLaserPlane.calibrationNotice(true, nowMs - 25 * 86_400_000L, null, nowMs)
        assertNotNull(oldBoardNotice)
        assertTrue(oldBoardNotice!!.fullMessage.contains("25d"))
    }

    @Test
    fun exportCalibFramesJson_includesRsExposureFocusVNormQualityAndTdShift() {
        val cal = GuidedLaserPlaneCalibrator()
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720, fx = 720.0, fy = 720.0, cx = 480.0, cy = 360.0,
            dist = DoubleArray(5),
        )
        val pose = lookAtPoseM(doubleArrayOf(0.0, 0.14, 0.26), doubleArrayOf(0.0, 0.0, 0.0))
        val deskLm = FloatArray(45 * 3)
        var k = 0
        for (ix in -4..4) {
            for (iy in -2..2) {
                deskLm[k++] = ix * 0.03f
                deskLm[k++] = iy * 0.03f
                deskLm[k++] = 0.0f
            }
        }
        val nPts = 50
        val laserPx = FloatArray(nPts * 2)
        val qualQ8 = ByteArray(nPts)
        for (i in 0 until nPts) {
            laserPx[i * 2] = 520f
            laserPx[i * 2 + 1] = 100f + i * 10f
            qualQ8[i] = (60 + i * 3).coerceIn(1, 255).toByte()
        }

        val st = cal.feedAndRenderOverlay(
            vioReady = true,
            vioTsSec = 12.345,
            vioRebootEpoch = 0,
            worldLandmarksM = deskLm,
            loopAnchorPointsM = FloatArray(0),
            poseWorldToCam = pose,
            widePx = laserPx,
            wideOffset = 0,
            wideCount = nPts,
            wideCam = wideCam,
            motionAcceptable = true,
            laserPaused = false,
            omegaCam = floatArrayOf(0.15f, -0.25f, 0.05f),
            velCam = floatArrayOf(0.08f, -0.02f, 0.01f),
            skewSec = 0.0125,
            exposureNs = 4_000_000L,
            uwExposureNs = 10_000_000L,
            focusD = 3.25f,
            focusSettled = true,
            wideQualQ8 = qualQ8,
            wideToVioTdShiftSec = -0.0035,
        )
        assertEquals(1, st.framesAccepted)

        val rawJson = cal.exportCalibFramesJson()
        val root = org.json.JSONObject(rawJson)
        assertEquals(-0.0035, root.getDouble("wide_to_vio_td_shift_sec"), 1e-6)
        val framesArr = root.getJSONArray("frames")
        assertEquals(1, framesArr.length())
        val f0 = framesArr.getJSONObject(0)

        val om = f0.getJSONArray("omega_cam")
        assertEquals(3, om.length())
        assertEquals(0.15, om.getDouble(0), 1e-4)
        assertEquals(-0.25, om.getDouble(1), 1e-4)
        assertEquals(0.05, om.getDouble(2), 1e-4)

        val vel = f0.getJSONArray("vel_cam")
        assertEquals(3, vel.length())
        assertEquals(0.08, vel.getDouble(0), 1e-4)
        assertEquals(-0.02, vel.getDouble(1), 1e-4)
        assertEquals(0.01, vel.getDouble(2), 1e-4)

        assertEquals(0.0125, f0.getDouble("skew_s"), 1e-6)
        assertEquals(4_000_000L, f0.getLong("exposure_ns"))
        assertEquals(10_000_000L, f0.getLong("uw_exposure_ns"))
        assertEquals(3.25, f0.getDouble("focus_d"), 1e-4)
        assertTrue(f0.getBoolean("focus_settled"))

        val rxArr = f0.getJSONArray("rx")
        val vNormArr = f0.getJSONArray("v_norm")
        val qualArr = f0.getJSONArray("qual")
        assertEquals(rxArr.length(), vNormArr.length())
        assertEquals(rxArr.length(), qualArr.length())
        assertTrue(rxArr.length() >= 30)
        for (i in 0 until rxArr.length()) {
            val vn = vNormArr.getDouble(i)
            val q = qualArr.getDouble(i)
            assertTrue("v_norm[$i]=$vn out of [0,1]", vn in 0.0..1.0)
            assertTrue("qual[$i]=$q out of [0.10,1.0]", q in 0.10..1.0)
        }
        assertTrue("v_norm should increase along vertical stripe", vNormArr.getDouble(vNormArr.length() - 1) > vNormArr.getDouble(0))
        assertTrue("qual should reflect rising input Q8", qualArr.getDouble(qualArr.length() - 1) > qualArr.getDouble(0))
    }

    @Test
    fun solveFramesWithGlobalBa_usesQualityWeightsAndRollingShutterCompensation() {
        val yawRad = Math.toRadians(8.5)
        val rollRad = Math.toRadians(-1.5)
        val rawNx = 1.0
        val rawNy = kotlin.math.tan(rollRad)
        val rawNz = kotlin.math.tan(yawRad)
        val nLen = sqrt(rawNx * rawNx + rawNy * rawNy + rawNz * rawNz)
        val gtNx = rawNx / nLen
        val gtNy = rawNy / nLen
        val gtNz = rawNz / nLen
        val gtDMm = -80.0

        val rng = Random(20261227L)
        val baPts = FloatArray(400 * 3)
        for (i in 0 until 400) {
            baPts[i * 3] = (-0.28 + 0.56 * rng.nextDouble()).toFloat()
            baPts[i * 3 + 1] = (-0.28 + 0.56 * rng.nextDouble()).toFloat()
            baPts[i * 3 + 2] = (rng.nextGaussian() * 0.00025).toFloat()
        }

        val frames = ArrayList<GuidedLaserPlaneCalibrator.CalibFrame>()
        val deltas = DoubleArray(32 * 8)
        val skewSec = 0.013

        for (i in 0 until 32) {
            val ts = 20.0 + i * 0.35
            val azDeg = (i * 360.0 / 32.0) - 180.0
            val azRad = Math.toRadians(azDeg)
            val depthM = 0.17 + (i % 8) * 0.045
            val tiltRad = Math.toRadians(22.0 + (i % 3) * 6.0)
            val horizR = depthM * sin(tiltRad)
            val camTrue = doubleArrayOf(horizR * cos(azRad), horizR * sin(azRad), depthM * cos(tiltRad))
            val targetTrue = doubleArrayOf(0.01 * cos(azRad), 0.01 * sin(azRad), 0.0)
            val midPose = lookAtPoseM(camTrue, targetTrue)

            // Non-zero rolling shutter twist during smooth pan/tilt.
            val omCam = floatArrayOf(0.25f * sin(azRad).toFloat(), 0.35f * cos(azRad).toFloat(), -0.15f)
            val velCam = floatArrayOf(0.09f * cos(azRad).toFloat(), -0.05f * sin(azRad).toFloat(), 0.02f)

            val rxList = ArrayList<Float>()
            val ryList = ArrayList<Float>()
            val vnList = ArrayList<Float>()
            val qList = ArrayList<Float>()

            for (s in -24..24) {
                val ry = s * 0.015
                val vNorm = (0.5 + ry / 0.80).coerceIn(0.05, 0.95)
                val dtRow = skewSec * (vNorm - 0.5)
                // Construct exact row pose P_row(t_mid + dtRow) matching solver's RS model:
                //   R_row = exp(-[omega]*dt) * R_mid,  t_row = exp(-[omega]*dt) * (t_mid - v*dt)
                val wNorm = sqrt(
                    omCam[0].toDouble() * omCam[0] +
                        omCam[1].toDouble() * omCam[1] +
                        omCam[2].toDouble() * omCam[2],
                )
                val rRow = if (wNorm * abs(dtRow) > 1e-9) {
                    matMul3(rotAxisAngle(omCam[0].toDouble(), omCam[1].toDouble(), omCam[2].toDouble(), -wNorm * dtRow), midPose.r)
                } else {
                    midPose.r
                }
                val tShifted = doubleArrayOf(
                    midPose.t[0] - velCam[0] * dtRow,
                    midPose.t[1] - velCam[1] * dtRow,
                    midPose.t[2] - velCam[2] * dtRow,
                )
                val rDelta = if (wNorm * abs(dtRow) > 1e-9) {
                    rotAxisAngle(omCam[0].toDouble(), omCam[1].toDouble(), omCam[2].toDouble(), -wNorm * dtRow)
                } else {
                    doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
                }
                val tRowMm = doubleArrayOf(
                    (rDelta[0] * tShifted[0] + rDelta[1] * tShifted[1] + rDelta[2] * tShifted[2]) * 1000.0,
                    (rDelta[3] * tShifted[0] + rDelta[4] * tShifted[1] + rDelta[5] * tShifted[2]) * 1000.0,
                    (rDelta[6] * tShifted[0] + rDelta[7] * tShifted[1] + rDelta[8] * tShifted[2]) * 1000.0,
                )
                val ncx = rRow[2]; val ncy = rRow[5]; val ncz = rRow[8]
                val dcMm = -(ncx * tRowMm[0] + ncy * tRowMm[1] + ncz * tRowMm[2])

                val a11 = gtNx; val a12 = gtNy * ry + gtNz
                val a21 = ncx; val a22 = ncy * ry + ncz
                val det = a11 * a22 - a12 * a21
                if (abs(det) < 1e-6) continue
                val xMm = ((-gtDMm) * a22 - a12 * (-dcMm)) / det
                val zMm = (a11 * (-dcMm) - (-gtDMm) * a21) / det
                if (zMm < 120.0 || zMm > 650.0) continue
                val rx = xMm / zMm
                if (abs(rx) > 0.75 || abs(ry) > 0.55) continue

                // Inject 25% biased bloom rays tagged with low quality (0.10f) alongside crisp rays (1.0f).
                val isNoisyBloom = (s % 4 == 0)
                val rxObs = if (isNoisyBloom) rx + 0.014 else rx + rng.nextGaussian() * 0.00025
                val ryObs = ry + rng.nextGaussian() * 0.00025
                rxList.add(rxObs.toFloat())
                ryList.add(ryObs.toFloat())
                vnList.add(vNorm.toFloat())
                qList.add(if (isNoisyBloom) 0.10f else 1.0f)
            }

            deltas[i * 8 + 0] = ts
            deltas[i * 8 + 1] = 1.0
            frames.add(
                GuidedLaserPlaneCalibrator.CalibFrame(
                    vioTsSec = ts,
                    pose = midPose,
                    rx = rxList.toFloatArray(),
                    ry = ryList.toFloatArray(),
                    depthBin = GuidedLaserPlaneCalibrator.depthZoneForMm(depthM * 1000.0),
                    arcQuad = GuidedLaserPlaneCalibrator.arcQuadForRelAzDeg(azDeg),
                    relAzDeg = azDeg,
                    zMedMm = depthM * 1000.0,
                    tiltDeg = Math.toDegrees(tiltRad),
                    omegaCam = omCam,
                    velCam = velCam,
                    skewSec = skewSec,
                    exposureNs = 3_000_000L,
                    uwExposureNs = 8_000_000L,
                    focusD = 3.5f,
                    focusSettled = true,
                    vNorm = vnList.toFloatArray(),
                    qual = qList.toFloatArray(),
                ),
            )
        }

        val res = GuidedLaserPlaneCalibrator.solveFramesWithGlobalBa(
            rawFrames = frames,
            deltas6DoF = deltas,
            baPointsWorldM = baPts,
            solverLabel = "UnitTest RS+Quality",
            solvedOnPc = false,
            baRmsPx = 0.5,
            elapsedSec = 0.5,
        )
        assertTrue("Expected solve success, got: ${res.exceptionOrNull()?.message}", res.isSuccess)
        val p = res.getOrThrow().plane
        assertEquals("Baseline mm", 80.0, p.baselineMm, 0.55)
        assertEquals("Yaw deg", 8.5, p.yawDeg, 0.30)
        assertEquals("Roll deg", -1.5, p.rollDeg, 0.30)
    }

    @Test
    fun dualExposureMidShiftSec_computesExactHalfDeltaAndClamps() {
        assertEquals(-0.007, CameraController.computeDualExposureMidShiftSec(2_000_000L, 16_000_000L), 1e-9)
        assertEquals(0.003, CameraController.computeDualExposureMidShiftSec(10_000_000L, 4_000_000L), 1e-9)
        assertEquals(0.0, CameraController.computeDualExposureMidShiftSec(0L, 8_000_000L), 1e-9)
        assertEquals(0.0, CameraController.computeDualExposureMidShiftSec(8_000_000L, 0L), 1e-9)
        assertEquals(0.025, CameraController.computeDualExposureMidShiftSec(100_000_000L, 1_000_000L), 1e-9)
        assertEquals(-0.025, CameraController.computeDualExposureMidShiftSec(1_000_000L, 100_000_000L), 1e-9)
    }
}
