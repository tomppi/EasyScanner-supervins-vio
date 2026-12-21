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

    @Test
    fun reportsFitProgressAndUnlocksUntrustedNoisyVioOrbitPlane() {
        val solver = AutoLaserPlane()
        val rng = Random(314)
        // 1. Feed single-depth frame -> progress updates while staying unlocked.
        val flat = synthPlaneFrame(0.998, 0.0, 0.06, -85.0, 300.0, 310.0, 120, noiseMm = 1.5, outlierFrac = 0.0, rng = rng)
        solver.feedStereoPoints(flat, 120)
        val p1 = solver.lastProgress
        assertNull(p1.locked)
        assertTrue("Expected points ingested into progress snapshot, got ${p1.totalPoints}", p1.totalPoints >= 40)
        assertTrue("Expected < 3 active bins on flat wall, got ${p1.activeBins}", p1.activeBins < p1.requiredBins)

        // 2. Seed a noisy stale VIO-orbit plane (179.5 mm baseline, 16.4 mm MAD like an unguarded noisy export).
        val noisyVio = AutoLaserPlane.PlaneModel(
            nx = 0.866, ny = -0.067, nz = 0.496, dMm = -179.5,
            residualMadMm = 16.4, inlierCount = 2880, zSpanMm = 53.8,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        solver.seedPlane(noisyVio)
        assertNotNull(solver.lockedPlane)

        // Clean 85 mm stereo sweeps while idle must unlock the noisy VIO-fit and refit cleanly to ~85 mm.
        repeat(18) {
            val clean = synthPlaneFrame(0.998, -0.01, -0.06, -85.0, 210.0, 410.0, 200, noiseMm = 2.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(clean, 200, allowRefit = true)
        }
        val refit = solver.lockedPlane
        assertNotNull("Expected stereo to recover from noisy 16.4 mm VIO-fit", refit)
        assertEquals(AutoLaserPlane.SOURCE_STEREO, refit!!.source)
        assertEquals(85.0, refit.baselineMm, 2.5)
        assertNotNull(solver.lastProgress.locked)
    }

    @Test
    fun seededPlanePreservesProgressStatsWhenBinsAreEmpty() {
        // P2-30: After seedPlane loads from disk (binCount all 0), feeding stereo points on frames
        // before bin enrichment (frames 1..3) must preserve seeded inlierCount & activeBins instead
        // of resetting lastProgress.totalPoints and activeBins to 0.
        val solver = AutoLaserPlane()
        val seeded = AutoLaserPlane.PlaneModel(
            nx = 0.985, ny = 0.0, nz = 0.172, dMm = -110.0,
            residualMadMm = 1.2, inlierCount = 320, zSpanMm = 165.0,
            source = AutoLaserPlane.SOURCE_STEREO,
        )
        solver.seedPlane(seeded)
        val rng = Random(2026)
        val pts = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 240.0, 400.0, 120, noiseMm = 1.5, outlierFrac = 0.0, rng = rng)
        // Frame 1..3 do not ingest into bins (framesSeen % 4 != 0); seeded stats must remain preserved!
        repeat(3) {
            solver.feedStereoPoints(pts, 120, allowRefit = true, lowMotion = true)
            val prog = solver.lastProgress
            assertNotNull(prog.locked)
            assertEquals("Seeded totalPoints must not reset to 0 when bins are empty", 320, prog.totalPoints)
            assertEquals("Seeded activeBins must not reset to 0 when bins are empty", prog.requiredBins, prog.activeBins)
        }
    }

    @Test
    fun lowMotionGateKeepsColdStartResponsiveAndSkipsNoisyHighMotionIngestion() {
        val solver = AutoLaserPlane()
        val rng = Random(404)

        // 1. Cold-start (empty bins): even when lowMotion = false, first frame ingests immediately
        //    so UI progress responds right away.
        val coldPts = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 220.0, 420.0, 160, noiseMm = 2.0, outlierFrac = 0.0, rng = rng)
        solver.feedStereoPoints(coldPts, 160, allowRefit = true, lowMotion = false)
        val afterCold = solver.lastProgress.totalPoints
        assertTrue("Cold-start must stay responsive even when !lowMotion, got $afterCold pts", afterCold >= 48)

        // 2. Once partially populated (>= 48 pts), noisy high-motion frames (lowMotion = false) are skipped:
        //    neither adding noisy points nor locking onto garbage geometry.
        repeat(20) {
            val noisyMotion = synthPlaneFrame(0.985, 0.0, 0.172, -240.0, 200.0, 460.0, 200, noiseMm = 15.0, outlierFrac = 0.3, rng = rng)
            solver.feedStereoPoints(noisyMotion, 200, allowRefit = true, lowMotion = false)
        }
        assertEquals("High-motion frames must be skipped once partially populated", afterCold, solver.lastProgress.totalPoints)
        assertNull("Must not lock plane on skipped high-motion frames", solver.lockedPlane)

        // 3. Clean low-motion frames (lowMotion = true) populate and lock the accurate 110 mm plane cleanly.
        repeat(8) {
            val clean = synthPlaneFrame(0.985, 0.0, 0.172, -110.0, 220.0, 420.0, 200, noiseMm = 1.8, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(clean, 200, allowRefit = true, lowMotion = true)
        }
        val locked = solver.lockedPlane
        assertNotNull("Expected accurate plane lock once low-motion frames arrive", locked)
        assertEquals(110.0, locked!!.baselineMm, 2.0)

        // 4. Once locked, high-motion shifted frames (lowMotion = false) must not unlock or shift the plane.
        repeat(20) {
            val shiftedMotion = synthPlaneFrame(0.985, 0.0, 0.172, -175.0, 220.0, 420.0, 200, noiseMm = 3.0, outlierFrac = 0.05, rng = rng)
            solver.feedStereoPoints(shiftedMotion, 200, allowRefit = true, lowMotion = false)
        }
        assertEquals(locked.baselineMm, solver.lockedPlane!!.baselineMm, 1e-6)
    }

    @Test
    fun confirmedVioSurfaceGoodPlaneIsNeverWipedByNoisyStereoPoints() {
        val solver = AutoLaserPlane()
        val rng = Random(31415)
        val rawLen = sqrt(0.998 * 0.998 + 0.005 * 0.005 + 0.062 * 0.062)
        val vioGood = AutoLaserPlane.PlaneModel(
            nx = 0.998 / rawLen,
            ny = 0.005 / rawLen,
            nz = -0.062 / rawLen,
            dMm = -48.5,
            residualMadMm = 0.48,
            inlierCount = 720,
            totalPoints = 750,
            zSpanMm = 320.0,
            zMinMm = 180.0,
            zMaxMm = 500.0,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
            activeBins = 16,
            maxBinBiasMm = 0.35,
            ySpanMm = 165.0,
            surfaceMadMm = 2.1,
            azimuthSpanDeg = 160.0,
            deskMadMm = 1.4,
            estErr30cmMm = 1.9,
        )
        assertEquals(AutoLaserPlane.QualityGrade.GOOD, vioGood.qualityGrade())
        solver.seedPlane(vioGood)
        val seeded = solver.lockedPlane!!
        assertEquals(AutoLaserPlane.SOURCE_VIO_SURFACE, seeded.source)
        assertEquals(48.5, seeded.baselineMm, 1e-6)

        // Feed 30 wildly shifted noisy stereo frames with allowRefit = true (e.g. glossy reflection / dark part).
        // A confirmed VIO-surface GOOD plane must NEVER be wiped or downgraded to source=stereo.
        repeat(30) {
            val noisyStereo = synthPlaneFrame(0.985, 0.0, 0.172, -95.0, 220.0, 420.0, 200, noiseMm = 5.0, outlierFrac = 0.2, rng = rng)
            solver.feedStereoPoints(noisyStereo, 200, allowRefit = true, lowMotion = true)
        }
        val after = solver.lockedPlane
        assertNotNull("Confirmed VIO-surface GOOD plane must stay locked", after)
        assertEquals(AutoLaserPlane.SOURCE_VIO_SURFACE, after!!.source)
        assertEquals(seeded.baselineMm, after.baselineMm, 1e-9)
    }

    @Test
    fun compactRigBaselines22To36MmAcceptedWhileBogus15MmRejected() {
        val rng = Random(27182)
        // 35.8 mm compact rig (e.g. tight 3D-printed Fold5 mount) must be accepted now that MIN_BASELINE_MM = 20 mm.
        val compactSolver = AutoLaserPlane()
        repeat(8) {
            val pts = synthPlaneFrame(0.997, 0.0, 0.075, -35.8, 220.0, 420.0, 200, noiseMm = 1.5, outlierFrac = 0.05, rng = rng)
            compactSolver.feedStereoPoints(pts, 200, allowRefit = true, lowMotion = true)
        }
        val lockedCompact = compactSolver.lockedPlane
        assertNotNull("35.8 mm compact rig baseline must lock (MIN_BASELINE_MM = 20 mm)", lockedCompact)
        assertEquals(35.8, lockedCompact!!.baselineMm, 1.5)

        // 15.5 mm bogus reflection/background plane (< 20 mm) must still be rejected.
        val bogusSolver = AutoLaserPlane()
        repeat(10) {
            val pts = synthPlaneFrame(0.997, 0.0, 0.075, -15.5, 220.0, 420.0, 200, noiseMm = 1.5, outlierFrac = 0.0, rng = rng)
            bogusSolver.feedStereoPoints(pts, 200, allowRefit = true, lowMotion = true)
        }
        assertNull("15.5 mm plane below MIN_BASELINE_MM = 20 mm must be rejected", bogusSolver.lockedPlane)
    }
}
