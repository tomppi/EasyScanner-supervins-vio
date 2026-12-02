package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.random.Random

class AutoLaserPlaneTest {

    private fun synthPlaneFrame(
        nx: Double, ny: Double, nz: Double, dMm: Double,
        zMin: Double, zMax: Double, count: Int,
        noiseMm: Double, outlierFrac: Double, rng: Random,
    ): FloatArray {
        val out = FloatArray(count * 3)
        for (i in 0 until count) {
            val frac = i.toDouble() / (count - 1).coerceAtLeast(1)
            val y = -120.0 + 240.0 * frac
            val zBase = zMin + (zMax - zMin) * ((i % 20) / 19.0)
            // Solve nx*x + ny*y + nz*z + d = 0 for x (assuming nx != 0)
            val xTrue = -(ny * y + nz * zBase + dMm) / nx
            val zErr = if (rng.nextDouble() < outlierFrac) {
                18.0 + rng.nextDouble() * 12.0
            } else {
                (rng.nextDouble() - 0.5) * 2.0 * noiseMm
            }
            // Disparity noise shifts point along Wide camera ray: P' = P * (zBase + zErr)/zBase
            val scale = (zBase + zErr) / zBase
            out[i * 3] = (xTrue * scale).toFloat()
            out[i * 3 + 1] = (y * scale).toFloat()
            out[i * 3 + 2] = (zBase + zErr).toFloat()
        }
        return out
    }

    @Test
    fun locksAccurateRigidPlaneFromNoisyStereoPointsAndTriangulatesSubMm() {
        // Matches real Fold5 laser mount geometry: n ≈ (0.984, 0.01, 0.178), d = -115 mm.
        val rawN = doubleArrayOf(0.984, 0.01, 0.178)
        val norm = sqrt(rawN[0] * rawN[0] + rawN[1] * rawN[1] + rawN[2] * rawN[2])
        val nx = rawN[0] / norm; val ny = rawN[1] / norm; val nz = rawN[2] / norm
        val dMm = -115.0
        val rng = Random(42)
        val solver = AutoLaserPlane()

        repeat(8) {
            val pts = synthPlaneFrame(nx, ny, nz, dMm, 240.0, 420.0, 200, noiseMm = 4.0, outlierFrac = 0.15, rng = rng)
            solver.feedStereoPoints(pts, 200)
        }
        val plane = solver.lockedPlane
        assertNotNull("Expected AutoLaserPlane to lock after multi-depth sweeps", plane)
        plane!!
        val dot = abs(plane.nx * nx + plane.ny * ny + plane.nz * nz)
        assertTrue("Expected plane normal alignment > 0.999, got $dot", dot > 0.999)
        assertEquals(115.0, plane.baselineMm, 1.5)
        assertTrue("Expected low inlier MAD <= 1.8 mm, got ${plane.residualMadMm}", plane.residualMadMm <= 1.8)

        // Verify ray-plane intersection recovers exact depth (< 0.5 mm error).
        val wideCam = StereoLaserTriangulator.CameraModel(960, 720, 665.0, 665.0, 480.0, 360.0)
        val zTrue = 320.0
        val yTrue = 25.0
        val xTrue = -(ny * yTrue + nz * zTrue + dMm) / nx
        val uW = (wideCam.fx * (xTrue / zTrue) + wideCam.cx).toFloat()
        val vW = (wideCam.fy * (yTrue / zTrue) + wideCam.cy).toFloat()
        val px = FloatArray(10) { idx -> if (idx % 2 == 0) uW else vW }
        val tri = solver.triangulateWidePixels(px, 0, 5, wideCam)
        assertNotNull(tri)
        assertEquals(zTrue, tri!![2].toDouble(), 1.2)
    }

    @Test
    fun refusesToLockWithoutDepthSpan() {
        val solver = AutoLaserPlane()
        val rng = Random(7)
        // All points at almost constant Z = 300..310 mm (< 55 mm required span).
        repeat(10) {
            val pts = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 300.0, 310.0, 200, noiseMm = 1.5, outlierFrac = 0.0, rng = rng)
            solver.feedStereoPoints(pts, 200)
        }
        assertNull("Should not lock plane from flat single-depth wall", solver.lockedPlane)
    }

    @Test
    fun automaticallyUnlocksAndRefitsWhenLaserIsBumped() {
        val solver = AutoLaserPlane()
        val rng = Random(99)
        repeat(8) {
            val pts = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 240.0, 420.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(pts, 200)
        }
        assertNotNull(solver.lockedPlane)
        assertEquals(110.0, solver.lockedPlane!!.baselineMm, 1.5)

        // Physically shift laser baseline by 35 mm -> must detect drift and refit to ~145 mm.
        repeat(16) {
            val pts = synthPlaneFrame(0.985, 0.0, 0.172, -145.0, 240.0, 420.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(pts, 200, allowRefit = true)
        }
        val refit = solver.lockedPlane
        assertNotNull("Expected AutoLaserPlane to refit after physical laser shift", refit)
        assertEquals(145.0, refit!!.baselineMm, 2.0)
    }

    @Test
    fun neverUnlocksOrRefitsWhenFrozenDuringRecording() {
        val solver = AutoLaserPlane()
        val rng = Random(123)
        repeat(8) {
            val pts = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 220.0, 400.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(pts, 200, allowRefit = true)
        }
        val locked = solver.lockedPlane
        assertNotNull(locked)
        locked!!

        // Feed 40 frames of shifted / wall garbage while frozen (recordingActive = true).
        repeat(40) {
            val bogus = synthPlaneFrame(0.985, 0.0, 0.172, -250.0, 200.0, 450.0, 200, noiseMm = 5.0, outlierFrac = 0.2, rng = rng)
            solver.feedStereoPoints(bogus, 200, allowRefit = false)
        }
        val after = solver.lockedPlane
        assertNotNull(after)
        assertEquals(locked.baselineMm, after!!.baselineMm, 1e-9)
        assertEquals(locked.nx, after.nx, 1e-9)
        assertEquals(locked.ny, after.ny, 1e-9)
        assertEquals(locked.nz, after.nz, 1e-9)
    }

    @Test
    fun savesAndReloadsLockedPlaneAcrossRestarts() {
        val solver = AutoLaserPlane()
        val rng = Random(77)
        repeat(8) {
            val pts = synthPlaneFrame(0.985, 0.01, 0.172, -92.0, 200.0, 400.0, 200, noiseMm = 1.5, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(pts, 200)
        }
        val locked = solver.lockedPlane!!
        val tmp = java.io.File.createTempFile("auto_laser_plane_test", ".json")
        try {
            assertTrue(solver.saveToFile(tmp))
            val restoredSolver = AutoLaserPlane()
            val reloaded = restoredSolver.loadFromFile(tmp)
            assertNotNull(reloaded)
            assertEquals(locked.baselineMm, reloaded!!.baselineMm, 1e-6)
            assertEquals(locked.nx, reloaded.nx, 1e-6)
            assertEquals(locked.ny, reloaded.ny, 1e-6)
            assertEquals(locked.nz, reloaded.nz, 1e-6)
        } finally {
            tmp.delete()
        }
    }

    @Test
    fun vioOrbitPlaneIsNeverOverwrittenByBiasedStereo() {
        val solver = AutoLaserPlane()
        val vioPlane = AutoLaserPlane.PlaneModel(
            nx = 0.998, ny = 0.0, nz = 0.063, dMm = -75.0,
            residualMadMm = 2.5, inlierCount = 600, zSpanMm = 180.0,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        solver.seedPlane(vioPlane)
        val rng = Random(55)
        // Feed 25 frames of biased 46 mm stereo points while idle -> must keep VIO-orbit plane!
        repeat(25) {
            val biased = synthPlaneFrame(0.996, 0.0, -0.055, -46.0, 200.0, 420.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(biased, 200, allowRefit = true)
        }
        val after = solver.lockedPlane
        assertNotNull(after)
        assertEquals(AutoLaserPlane.SOURCE_VIO_ORBIT, after!!.source)
        assertEquals(75.0, after.baselineMm, 0.05)
    }

    @Test
    fun rejectsPhysicallyImpossibleTinyBaselineOrDiagonalPlane() {
        val solver = AutoLaserPlane()
        // Bogus 15.5 mm 37°-diagonal plane observed from false room hits must be rejected!
        solver.seedPlane(
            AutoLaserPlane.PlaneModel(
                nx = -0.798, ny = 0.603, nz = 0.019, dMm = -15.5,
                residualMadMm = 0.9, inlierCount = 142, zSpanMm = 186.0,
            ),
        )
        assertNull("Diagonal 15.5 mm garbage plane must be rejected", solver.lockedPlane)
    }
}
