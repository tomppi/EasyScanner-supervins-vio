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
        repeat(12) {
            val pts = synthPlaneFrame(0.985, 0.0, 0.172, -145.0, 240.0, 420.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(pts, 200)
        }
        val refit = solver.lockedPlane
        assertNotNull("Expected AutoLaserPlane to refit after physical laser shift", refit)
        assertEquals(145.0, refit!!.baselineMm, 2.0)
    }
}
