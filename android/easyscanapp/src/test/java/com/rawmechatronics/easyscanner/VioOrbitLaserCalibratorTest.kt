package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class VioOrbitLaserCalibratorTest {

    private val fold5Wide960 = StereoLaserTriangulator.CameraModel(
        width = 960,
        height = 720,
        fx = 666.37,
        fy = 665.20,
        cx = 479.80,
        cy = 362.60,
        dist = doubleArrayOf(0.0, 0.0, 0.0, 0.0, 0.0),
    )

    /**
     * Constructs a clean `world -> camera` pose looking at `target` from `camPos` with camera `-Y`
     * roughly aligned with world `+Z` (portrait/landscape handheld orbit looking down at ~35°).
     */
    private fun lookAtPose(camPos: DoubleArray, target: DoubleArray): RigidPose {
        // +Z_cam = unit(target - camPos)
        val zx = target[0] - camPos[0]
        val zy = target[1] - camPos[1]
        val zz = target[2] - camPos[2]
        val zLen = sqrt(zx * zx + zy * zy + zz * zz)
        val f = doubleArrayOf(zx / zLen, zy / zLen, zz / zLen)
        // World up = (0, 0, 1); +X_cam = normalize(f x up)
        val ux = 0.0; val uy = 0.0; val uz = 1.0
        var rx = f[1] * uz - f[2] * uy
        var ry = f[2] * ux - f[0] * uz
        var rz = f[0] * uy - f[1] * ux
        val rLen = sqrt(rx * rx + ry * ry + rz * rz)
        rx /= rLen; ry /= rLen; rz /= rLen
        // +Y_cam = f x +X_cam (points downward in image coords)
        val dx = f[1] * rz - f[2] * ry
        val dy = f[2] * rx - f[0] * rz
        val dz = f[0] * ry - f[1] * rx
        val r = doubleArrayOf(
            rx, ry, rz,
            dx, dy, dz,
            f[0], f[1], f[2],
        )
        val t = doubleArrayOf(
            -(r[0] * camPos[0] + r[1] * camPos[1] + r[2] * camPos[2]),
            -(r[3] * camPos[0] + r[4] * camPos[1] + r[5] * camPos[2]),
            -(r[6] * camPos[0] + r[7] * camPos[1] + r[8] * camPos[2]),
        )
        return RigidPose(r, t)
    }

    /**
     * Synthesizes exact Wide image laser stripe pixels `(u, v)` by intersecting the true physical
     * laser plane `(nx, ny, nz, dMm)` with a 40×40×40.5 mm cube resting on a desk at `z_w = 0`.
     */
    private fun synthCubeAndDeskLaserPixels(
        pose: RigidPose,
        cam: StereoLaserTriangulator.CameraModel,
        nx: Double,
        ny: Double,
        nz: Double,
        dMm: Double,
        numSamples: Int = 140,
    ): FloatArray {
        val dM = dMm * 0.001
        val out = ArrayList<Float>(numSamples * 2)
        val r = pose.r
        val t = pose.t
        // Camera origin in world: C_w = -R^T * t
        val cxW = -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2])
        val cyW = -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2])
        val czW = -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2])

        // Scan across vertical image rows v in [120..620]; for each v, the camera ray through
        // (u, v) intersects the laser plane at a 1D curve parameterized by depth z_c!
        // Specifically: for ray (rx, ry, 1) on the laser plane: nx*rx*z + ny*ry*z + nz*z + dM = 0
        // => rx = -(dM / z + ny*ry + nz) / nx.
        // Instead, cast rays from C_w along world directions inside the laser plane:
        // laser plane in camera coords has point P_c(y_c, z_c) = (-(dM + ny*y_c + nz*z_c)/nx, y_c, z_c).
        // Sweep across image y_norm (vertical stripe) and find closest hit on cube [-0.02..0.02]^2 x [0..0.0405] or desk z_w=0!
        for (s in 0 until numSamples) {
            val ry = -0.34 + 0.68 * (s.toDouble() / (numSamples - 1))
            var bestZ = Double.POSITIVE_INFINITY
            var bestRx = Double.NaN
            // Sample depth finely along the laser plane slice for this row ry and locate the first visible surface hit.
            // Even cleaner: solve analytically for desk z_w = 0 and cube faces x_w = ±0.02, y_w = ±0.02, z_w = 0.0405!
            // In camera frame, P_c(z) = (-(dM/z + ny*ry + nz)/nx * z, ry*z, z)
            //                         = (a0 + a1*z, ry*z, z)
            // where a0 = -dM / nx, a1 = -(ny*ry + nz) / nx.
            val a0 = -dM / nx
            val a1 = -(ny * ry + nz) / nx
            // Transform line P_c(z) = P0_c + z * D_c to world:
            // P_w(z) = C_w + R^T * P_c(z) = (C_w + R^T * [a0, 0, 0]) + z * (R^T * [a1, ry, 1])
            val oWx = cxW + r[0] * a0
            val oWy = cyW + r[1] * a0
            val oWz = czW + r[2] * a0
            val dWx = r[0] * a1 + r[3] * ry + r[6]
            val dWy = r[1] * a1 + r[4] * ry + r[7]
            val dWz = r[2] * a1 + r[5] * ry + r[8]

            fun considerHit(z: Double, wx: Double, wy: Double, wz: Double) {
                if (!z.isFinite() || z < 0.14 || z > 0.70) return
                if (z >= bestZ) return
                val rx = a0 / z + a1
                val u = cam.fx * rx + cam.cx
                val v = cam.fy * ry + cam.cy
                if (u in 10.0..(cam.width - 10.0) && v in 10.0..(cam.height - 10.0)) {
                    bestZ = z
                    bestRx = rx
                }
            }

            // 1. Desk plane z_w = 0 (within ±0.16 m)
            if (abs(dWz) > 1e-6) {
                val z = -oWz / dWz
                val wx = oWx + z * dWx
                val wy = oWy + z * dWy
                if (abs(wx) <= 0.16 && abs(wy) <= 0.16) considerHit(z, wx, wy, 0.0)
            }
            // 2. Cube top z_w = 0.0405 m
            if (abs(dWz) > 1e-6) {
                val z = (0.0405 - oWz) / dWz
                val wx = oWx + z * dWx
                val wy = oWy + z * dWy
                if (abs(wx) <= 0.020 && abs(wy) <= 0.020) considerHit(z, wx, wy, 0.0405)
            }
            // 3. Cube X walls x_w = ±0.020 m
            if (abs(dWx) > 1e-6) {
                for (xw in doubleArrayOf(-0.020, 0.020)) {
                    val z = (xw - oWx) / dWx
                    val wy = oWy + z * dWy
                    val wz = oWz + z * dWz
                    if (abs(wy) <= 0.020 && wz in 0.0..0.0405) considerHit(z, xw, wy, wz)
                }
            }
            // 4. Cube Y walls y_w = ±0.020 m
            if (abs(dWy) > 1e-6) {
                for (yw in doubleArrayOf(-0.020, 0.020)) {
                    val z = (yw - oWy) / dWy
                    val wx = oWx + z * dWx
                    val wz = oWz + z * dWz
                    if (abs(wx) <= 0.020 && wz in 0.0..0.0405) considerHit(z, wx, yw, wz)
                }
            }

            if (bestRx.isFinite()) {
                out.add((cam.fx * bestRx + cam.cx).toFloat())
                out.add((cam.fy * ry + cam.cy).toFloat())
            }
        }
        return out.toFloatArray()
    }

    @Test
    fun recoversTrueFold5LaserPlaneFrom3DCubeOrbitWithoutVioLandmarks() {
        // True physical Fold5 laser plane: B = 43.6 mm, yaw = -1.38°, roll = +0.11°.
        val trueB = 43.6
        val yr = Math.toRadians(-1.38)
        val rr = Math.toRadians(0.11)
        val nx = cos(yr) * cos(rr)
        val ny = sin(rr)
        val nz = sin(yr) * cos(rr)
        val dMm = -trueB

        // Seed from the biased auto_laser_plane.json (42.16 mm, yaw -1.94°).
        val biasedYr = Math.toRadians(-1.94)
        val biasedSeed = AutoLaserPlane.PlaneModel(
            nx = cos(biasedYr), ny = 0.0, nz = sin(biasedYr), dMm = -42.16,
            residualMadMm = 0.5, inlierCount = 500, zSpanMm = 200.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
        )

        val cal = VioOrbitLaserCalibrator()
        try {
            // Orbit 180° around the 40x40x40.5 mm cube across 56 poses, aiming the visible laser
            // stripe (which sits ~+36..44 mm to the right of the camera optical axis) across the cube!
            val target = doubleArrayOf(0.0, 0.0, 0.020)
            for (i in 0 until 56) {
                val az = Math.toRadians(180.0 * i / 55.0)
                val dist = 0.28 + 0.03 * sin(az * 2.0)
                val height = 0.14 + 0.04 * cos(az * 3.0)
                // Offset look target along camera +X so the laser sheet sweeps cleanly across [-14..+14 mm] of the cube.
                // Note: +X_cam for lookAt(camPos -> target) points along (-sin(az), cos(az), 0).
                val camRightX = -sin(az)
                val camRightY = cos(az)
                // Putting camera optical center ~38 mm to the left of the cube places the +36..44 mm laser sheet right across the cube!
                val lateralShiftM = -0.038 + 0.014 * sin(i * 0.72)
                val tSweep = doubleArrayOf(
                    target[0] + camRightX * lateralShiftM,
                    target[1] + camRightY * lateralShiftM,
                    target[2],
                )
                val camPos = doubleArrayOf(
                    dist * cos(az) + camRightX * lateralShiftM,
                    dist * sin(az) + camRightY * lateralShiftM,
                    height,
                )
                val pose = lookAtPose(camPos, tSweep)
                val px = synthCubeAndDeskLaserPixels(pose, fold5Wide960, nx, ny, nz, dMm)
                if (px.size >= 36) {
                    cal.feed(
                        poseWorldToCam = pose,
                        widePx = px,
                        wideOffset = 0,
                        wideCount = px.size / 2,
                        wideCam = fold5Wide960,
                        seedPlane = biasedSeed,
                        vioRebootEpoch = 1,
                        motionAcceptable = true,
                        asyncSolve = false,
                    )
                }
            }
            val solved = cal.lockedPlane ?: cal.solveNow(biasedSeed)
            assertNotNull("Expected 3D cube orbit to lock SOURCE_VIO_ORBIT plane (status=${cal.lastStatus})", solved)
            solved!!
            assertEquals(AutoLaserPlane.SOURCE_VIO_ORBIT, solved.source)
            assertEquals(AutoLaserPlane.QualityGrade.GOOD, solved.qualityGrade())
            assertEquals("Baseline must recover true 43.6 mm", trueB, solved.baselineMm, 0.8)
            assertEquals("Yaw must recover true -1.38°", -1.38, solved.yawDeg, 0.25)
            assertEquals("Roll must recover true +0.11°", 0.11, solved.rollDeg, 0.35)
            assertTrue("Cross-view error must be crisp (< 1.2 mm), got ${solved.residualMadMm}", solved.residualMadMm < 1.2)
            assertTrue("Azimuth span must be recorded (>= 120°), got ${solved.azimuthSpanDeg}", solved.azimuthSpanDeg >= 120.0)

            // Also verify generic uncalibrated seed (50 mm, 0 deg) bootstraps cleanly to true plane!
            val coldSolved = cal.solveNow(VioOrbitLaserCalibrator.defaultSeedPlane())
            assertNotNull("Expected generic 50 mm seed to bootstrap cleanly on 3D cube orbit", coldSolved)
            coldSolved!!
            assertEquals(AutoLaserPlane.QualityGrade.GOOD, coldSolved.qualityGrade())
            assertEquals("Cold-start baseline must recover true 43.6 mm", trueB, coldSolved.baselineMm, 1.0)
            assertEquals("Cold-start yaw must recover true -1.38°", -1.38, coldSolved.yawDeg, 0.30)

            // Verify AutoLaserPlane protects SOURCE_VIO_ORBIT [GOOD] against noisy stereo overwriting!
            val autoPlane = AutoLaserPlane()
            autoPlane.seedPlane(solved)
            val noisyStereo = FloatArray(120 * 3)
            for (k in 0 until 120) {
                noisyStereo[k * 3] = 55f
                noisyStereo[k * 3 + 1] = (k - 60).toFloat()
                noisyStereo[k * 3 + 2] = 250f + k.toFloat()
            }
            val afterStereo = autoPlane.feedStereoPoints(noisyStereo, 120, allowRefit = true, lowMotion = true)
            assertNotNull(afterStereo)
            assertEquals(AutoLaserPlane.SOURCE_VIO_ORBIT, afterStereo!!.source)
            assertEquals(solved.baselineMm, afterStereo.baselineMm, 1e-6)
        } finally {
            cal.close()
        }
    }

    @Test
    fun rejectsFlatDeskOnlyOrbitWithout3DVerticalWalls() {
        val trueB = 43.6
        val yr = Math.toRadians(-1.38)
        val nx = cos(yr); val ny = 0.0; val nz = sin(yr)
        val cal = VioOrbitLaserCalibrator()
        try {
            // Aim strictly at the empty flat desk (missing the cube completely) -> MUST NOT lock 3-DoF!
            val target = doubleArrayOf(0.0, 0.0, 0.0)
            for (i in 0 until 40) {
                val az = Math.toRadians(180.0 * i / 39.0)
                val camPos = doubleArrayOf(0.30 * cos(az), 0.30 * sin(az), 0.18)
                val pose = lookAtPose(camPos, target)
                val px = synthCubeAndDeskLaserPixels(pose, fold5Wide960, nx, ny, nz, -trueB)
                if (px.size >= 36) {
                    cal.feed(pose, px, 0, px.size / 2, fold5Wide960, vioRebootEpoch = 1, asyncSolve = false)
                }
            }
            assertNull("Flat desk alone must not lock 3-DoF VIO-orbit", cal.lockedPlane)
        } finally {
            cal.close()
        }
    }

    @Test
    fun vioRebootClearsBufferedFramesToPreventMixedCoordinateCorruption() {
        val cal = VioOrbitLaserCalibrator()
        try {
            val target = doubleArrayOf(0.0, 0.0, 0.020)
            val nx = cos(Math.toRadians(-1.38)); val ny = 0.0; val nz = sin(Math.toRadians(-1.38))
            for (i in 0 until 8) {
                val az = Math.toRadians(20.0 * i)
                val pose = lookAtPose(doubleArrayOf(0.30 * cos(az), 0.30 * sin(az), 0.18), target)
                val px = synthCubeAndDeskLaserPixels(pose, fold5Wide960, nx, ny, nz, -43.6)
                if (px.size >= 36) {
                    cal.feed(pose, px, 0, px.size / 2, fold5Wide960, vioRebootEpoch = 1, asyncSolve = false)
                }
            }
            assertTrue("Expected pre-reboot frames buffered", cal.lastStatus.framesAccepted >= 4)

            // VIO reboots (epoch 1 -> 2): pre-reboot frames MUST be wiped cleanly!
            val poseAfter = lookAtPose(doubleArrayOf(0.30, 0.0, 0.18), target)
            cal.feed(poseAfter, FloatArray(0), 0, 0, fold5Wide960, vioRebootEpoch = 2, asyncSolve = false)
            assertEquals("Pre-reboot frames must be cleared on VIO reboot", 0, cal.lastStatus.framesAccepted)
            assertNull("Unfinished plane must remain null after reboot", cal.lockedPlane)
        } finally {
            cal.close()
        }
    }

    @Test
    fun globalBa6DoFDeltasRemove15mmLiveVioDriftAndRecoverExactPlane() {
        val trueB = 43.6
        val yr = Math.toRadians(-1.38)
        val rr = Math.toRadians(0.11)
        val nx = cos(yr) * cos(rr)
        val ny = sin(rr)
        val nz = sin(yr) * cos(rr)
        val dMm = -trueB

        val biasedSeed = AutoLaserPlane.PlaneModel(
            nx = cos(Math.toRadians(-1.94)), ny = 0.0, nz = sin(Math.toRadians(-1.94)), dMm = -42.16,
            residualMadMm = 0.5, inlierCount = 500, zSpanMm = 200.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
        )

        val cal = VioOrbitLaserCalibrator()
        try {
            val nFrames = 56
            val deltasPacked = DoubleArray(nFrames * 8)
            val target = doubleArrayOf(0.0, 0.0, 0.020)
            for (i in 0 until nFrames) {
                val frac = i.toDouble() / (nFrames - 1)
                val tsSec = 100.0 + i * 0.25
                val az = Math.toRadians(180.0 * frac)
                val dist = 0.28 + 0.03 * sin(az * 2.0)
                val height = 0.14 + 0.04 * cos(az * 3.0)
                val camRightX = -sin(az)
                val camRightY = cos(az)
                val lateralShiftM = -0.038 + 0.014 * sin(i * 0.72)
                val tSweep = doubleArrayOf(
                    target[0] + camRightX * lateralShiftM,
                    target[1] + camRightY * lateralShiftM,
                    target[2],
                )
                val camPosTrue = doubleArrayOf(
                    dist * cos(az) + camRightX * lateralShiftM,
                    dist * sin(az) + camRightY * lateralShiftM,
                    height,
                )
                val poseTrue = lookAtPose(camPosTrue, tSweep)
                val px = synthCubeAndDeskLaserPixels(poseTrue, fold5Wide960, nx, ny, nz, dMm)

                // Inject realistic 15 mm live VIO translation drift in world frame:
                val dtx = 0.009 * frac
                val dty = -0.008 * frac
                val dtz = 0.009 * frac
                val r = poseTrue.r
                val tDrifted = doubleArrayOf(
                    poseTrue.t[0] + r[0] * dtx + r[1] * dty + r[2] * dtz,
                    poseTrue.t[1] + r[3] * dtx + r[4] * dty + r[5] * dtz,
                    poseTrue.t[2] + r[6] * dtx + r[7] * dty + r[8] * dtz,
                )
                val poseDrifted = RigidPose(r, tDrifted)
                val b = i * 8
                deltasPacked[b] = tsSec
                deltasPacked[b + 1] = 1.0
                deltasPacked[b + 2] = 0.0
                deltasPacked[b + 3] = 0.0
                deltasPacked[b + 4] = 0.0
                deltasPacked[b + 5] = dtx
                deltasPacked[b + 6] = dty
                deltasPacked[b + 7] = dtz

                if (px.size >= 36) {
                    cal.feed(
                        poseWorldToCam = poseDrifted,
                        widePx = px,
                        wideOffset = 0,
                        wideCount = px.size / 2,
                        wideCam = fold5Wide960,
                        vioTsSec = tsSec,
                        seedPlane = biasedSeed,
                        vioRebootEpoch = 1,
                        motionAcceptable = true,
                        asyncSolve = false,
                        fastGlobalBaDeltas6DoFProvider = null,
                    )
                }
            }
            // Without BA, 15 mm of live VIO drift biases the plane away from true (43.6 mm, -1.38 deg)
            // even if raw cross-view residual looks small; Global BA MUST override it and recover truth!
            val rawBeforeBa = cal.lockedPlane
            if (rawBeforeBa != null) {
                assertTrue(
                    "Expected 15 mm raw VIO drift to bias baseline/yaw before BA (got B=${rawBeforeBa.baselineMm}, yaw=${rawBeforeBa.yawDeg})",
                    abs(rawBeforeBa.baselineMm - trueB) > 0.8 || abs(rawBeforeBa.yawDeg - (-1.38)) > 0.25,
                )
            }

            val solvedBa = cal.solveNow(biasedSeed, deltas6DoF = deltasPacked, fromGlobalBa = true)
            assertNotNull("Expected 6-DoF BA deltas to lock exact plane (status=${cal.lastStatus})", solvedBa)
            solvedBa!!
            assertEquals(AutoLaserPlane.QualityGrade.GOOD, solvedBa.qualityGrade())
            assertTrue("baPolished flag must be set", cal.lastStatus.baPolished)
            assertEquals(trueB, solvedBa.baselineMm, 0.8)
            assertEquals(-1.38, solvedBa.yawDeg, 0.25)
            assertEquals(0.11, solvedBa.rollDeg, 0.35)
            assertTrue("Expected crisp BA error < 1.2 mm, got ${solvedBa.residualMadMm}", solvedBa.residualMadMm < 1.2)
        } finally {
            cal.close()
        }
    }

    @Test
    fun adaptiveColdSeedPreservesNegativeRxRaysOnToedInMount() {
        // True toed-in mount: B = 45 mm, yaw = -10.5 deg -> at Z > 243 mm, rays cross optical center (rx < 0)!
        val yawRad = Math.toRadians(-10.5)
        val nx = cos(yawRad)
        val nz = sin(yawRad)
        val dMm = -45.0
        val rx = FloatArray(30)
        val ry = FloatArray(30)
        for (i in 0 until 30) {
            val zMm = 200.0 + i * 10.0 // 200..490 mm -> rx spans +0.04 down to -0.09
            rx[i] = ((-dMm / zMm - nz) / nx).toFloat()
            ry[i] = (-0.25 + i * 0.017).toFloat()
        }
        val identPose = RigidPose(
            doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
        )
        val orbFrame = VioOrbitLaserCalibrator.OrbitFrame(0.0, identPose, rx, ry, 0.0, 0)
        val adaptiveSeed = VioOrbitLaserCalibrator.estimateAdaptiveColdSeed(listOf(orbFrame))
        // Every single ray (including negative rx at Z=490 mm) must have positive intersection depth z in 80..950 mm!
        var kept = 0
        for (i in 0 until 30) {
            val denom = adaptiveSeed.nx * rx[i] + adaptiveSeed.ny * ry[i] + adaptiveSeed.nz
            if (denom > 0.025) {
                val z = -adaptiveSeed.dMm / denom
                if (z in 60.0..1200.0) kept++
            }
        }
        assertEquals("Adaptive cold seed must keep 100% of toed-in negative-rx rays alive", 30, kept)
    }
}
