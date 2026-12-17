package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class LiveLaserDriftMonitorTest {

    /**
     * Builds a camera looking at `(wallX, yCenter, 0.045)` from distance [distM] at horizontal
     * azimuth [azDeg] relative to `+X`, then synthesizes a vertical laser stripe along the upright
     * wall `x = wallX` (with optional multiplicative depth scale `recBaselineMm / trueBaselineMm`
     * to simulate a biased rigid laser plane baseline).
     */
    private fun makeWallSweepFrame(
        azDeg: Double,
        ySlice: Double,
        distM: Double = 0.22,
        wallX: Double = 0.018,
        trueBaselineMm: Double = 50.5,
        recBaselineMm: Double = 50.5,
        zMinM: Double = 0.005,
        zMaxM: Double = 0.085,
        nPts: Int = 25,
    ): Pair<RigidPose, FloatArray> {
        val az = Math.toRadians(azDeg)
        val cx = wallX + distM * cos(az)
        val cy = ySlice + distM * sin(az)
        val cz = 0.045
        // Optical axis +Z points from camera toward (wallX, ySlice, 0.045).
        var zx = wallX - cx
        var zy = ySlice - cy
        var zz = 0.0
        val zl = sqrt(zx * zx + zy * zy + zz * zz)
        zx /= zl; zy /= zl; zz /= zl
        // Camera +X (right) = Z x worldUp(0, 0, 1) = (zy, -zx, 0)
        var xx = zy; var xy = -zx; val xz = 0.0
        val xl = sqrt(xx * xx + xy * xy)
        xx /= xl; xy /= xl
        // Camera +Y (down) = Z x X
        val yx = zy * xz - zz * xy
        val yy = zz * xx - zx * xz
        val yz = zx * xy - zy * xx
        val r = doubleArrayOf(xx, xy, xz, yx, yy, yz, zx, zy, zz)
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        val pose = RigidPose(r, t)
        val scale = recBaselineMm / trueBaselineMm
        val ptsMm = FloatArray(nPts * 3)
        for (i in 0 until nPts) {
            val wz = zMinM + (zMaxM - zMinM) * (i.toDouble() / (nPts - 1))
            val c = pose.worldToCamera(wallX, ySlice, wz)
            ptsMm[i * 3] = (c[0] * scale * 1000.0).toFloat()
            ptsMm[i * 3 + 1] = (c[1] * scale * 1000.0).toFloat()
            ptsMm[i * 3 + 2] = (c[2] * scale * 1000.0).toFloat()
        }
        return pose to ptsMm
    }

    private fun feedWallPass(
        monitor: LiveLaserDriftMonitor,
        azDeg: Double,
        startNs: Long,
        trueBaselineMm: Double = 50.5,
        recBaselineMm: Double = 50.5,
        wallX: Double = 0.018,
        distM: Double = 0.22,
        scanBox: TargetTracker3D.Anchor? = null,
    ) {
        // 17 evenly spaced vertical stripes across y in [-0.032, +0.032] m (4 mm spacing).
        for (k in -8..8) {
            val ySlice = k * 0.004
            val tsNs = startNs + (k + 8) * 16_000_000L
            val (pose, ptsMm) = makeWallSweepFrame(
                azDeg = azDeg,
                ySlice = ySlice,
                distM = distM,
                wallX = wallX,
                trueBaselineMm = trueBaselineMm,
                recBaselineMm = recBaselineMm,
            )
            monitor.feedPointsCamMm(ptsMm, 0, ptsMm.size / 3, pose, tsNs, scanBox)
        }
    }

    @Test
    fun sameAngleResweepNeverTriggersCrossPassDrift() {
        val monitor = LiveLaserDriftMonitor()
        // Pass 1 at 0 deg with shifted baseline (54.2 vs 50.5 mm).
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, recBaselineMm = 54.2)
        // Pass 2 at 10 deg (dot = cos(10°) = 0.985 >= 0.85), 2 s later -> same viewing angle!
        feedWallPass(monitor, azDeg = 10.0, startNs = 3_000_000_000L, recBaselineMm = 54.2)

        val snap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.OK, snap.status)
        assertEquals("Same-angle re-sweep must yield 0 cross-pass samples", 0, snap.crossPassSamples)
        assertTrue("First pass should populate voxels", snap.voxelCount > 50)
    }

    @Test
    fun rapidCrossAnglePassWithinHalfSecondDoesNotTrigger() {
        val monitor = LiveLaserDriftMonitor()
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, recBaselineMm = 54.2)
        // Only 200 ms later (< 500 ms min elapsed time) -> ignored.
        feedWallPass(monitor, azDeg = 45.0, startNs = 1_200_000_000L, recBaselineMm = 54.2)

        val snap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.OK, snap.status)
        assertEquals(0, snap.crossPassSamples)
    }

    @Test
    fun angledCleanPassStaysOkWithSubMillimetreResidual() {
        val monitor = LiveLaserDriftMonitor()
        val box = TargetTracker3D.Anchor(
            wx = 0.0, wy = 0.0, wz = 0.045,
            halfX = 0.06, halfY = 0.06, halfZ = 0.06,
            isLaserTarget = true,
        )
        // Pass 1 at 0 deg and Pass 2 at 45 deg (dot = 0.707 < 0.85, 1.5 s later), true baseline.
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, recBaselineMm = 50.5, scanBox = box)
        feedWallPass(monitor, azDeg = 45.0, startNs = 2_500_000_000L, recBaselineMm = 50.5, scanBox = box)

        val snap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.OK, snap.status)
        assertTrue("Expected >= 25 cross-pass samples, got ${snap.crossPassSamples}", snap.crossPassSamples >= 25)
        assertTrue("Clean pass median residual must be < 0.5 mm, got ${snap.crossPassMedianMm}", snap.crossPassMedianMm < 0.5)
        assertEquals(LiveLaserDriftMonitor.TriggerSource.NONE, snap.source)
    }

    @Test
    fun angledShiftedBaselineTriggersWarnWithAccurateMillimetres() {
        val monitor = LiveLaserDriftMonitor()
        // Real Fold5 scenario: true 50.5 mm vs recorded 54.2 mm (+7.33% shift) at 220 mm distance.
        // Between 0° and 45° passes, expected wall normal offset = 220 * (3.7 / 50.5) * (1 - cos(45°)) = 4.72 mm.
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, trueBaselineMm = 50.5, recBaselineMm = 54.2, distM = 0.22)
        feedWallPass(monitor, azDeg = 45.0, startNs = 2_500_000_000L, trueBaselineMm = 50.5, recBaselineMm = 54.2, distM = 0.22)

        val snap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.WARN, snap.status)
        assertEquals(LiveLaserDriftMonitor.TriggerSource.CROSS_PASS, snap.source)
        assertTrue("Expected >= 25 cross-pass samples, got ${snap.crossPassSamples}", snap.crossPassSamples >= 25)
        val expectedMm = 220.0 * (3.7 / 50.5) * (1.0 - cos(Math.toRadians(45.0)))
        assertEquals("Reported drift mm should closely track wall normal offset", expectedMm, snap.driftMm, 0.7)
        assertEquals(LiveLaserDriftMonitor.Status.WARN, monitor.latest.status)
    }

    @Test
    fun crossPassWarnAutoClearsWhenSubsequentPassesAgree() {
        val monitor = LiveLaserDriftMonitor()
        // Pass 1 clean baseline at 0 deg.
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, trueBaselineMm = 50.5, recBaselineMm = 50.5, distM = 0.22)
        // Brief drifted Pass 2 at 45 deg (shifted baseline -> triggers WARN).
        feedWallPass(monitor, azDeg = 45.0, startNs = 2_500_000_000L, trueBaselineMm = 50.5, recBaselineMm = 52.5, distM = 0.22)
        assertEquals(LiveLaserDriftMonitor.Status.WARN, monitor.snapshot().status)

        // Subsequent sustained clean passes at 45 deg flush rolling 256-sample window back to ~0 mm.
        for (rep in 0 until 4) {
            feedWallPass(
                monitor,
                azDeg = 45.0,
                startNs = 4_000_000_000L + rep * 600_000_000L,
                trueBaselineMm = 50.5,
                recBaselineMm = 50.5,
                distM = 0.22,
            )
        }
        val cleared = monitor.snapshot()
        assertEquals("Sustained clean cross-pass samples must auto-clear WARN", LiveLaserDriftMonitor.Status.OK, cleared.status)
        assertTrue("Median should drop below 1.6 mm clear threshold, got ${cleared.crossPassMedianMm}", cleared.crossPassMedianMm <= 1.6)
    }

    @Test
    fun stereoPlaneDeltaDebouncesWarnsAndAutoClears() {
        val monitor = LiveLaserDriftMonitor()
        // Noisy high-MAD and sparse-count samples must be ignored completely.
        repeat(6) {
            monitor.feedStereoPlaneDelta(deltaMedianMm = 9.5, deltaMadMm = 14.0, comparedCount = 24)
            monitor.feedStereoPlaneDelta(deltaMedianMm = 9.5, deltaMadMm = 1.0, comparedCount = 4)
        }
        assertEquals(LiveLaserDriftMonitor.Status.OK, monitor.snapshot().status)

        // 3 consecutive valid samples > 3.0 mm -> NOT yet WARN (requires >= 4 consecutive).
        repeat(3) {
            monitor.feedStereoPlaneDelta(deltaMedianMm = -4.2, deltaMadMm = 1.4, comparedCount = 28)
        }
        assertEquals(LiveLaserDriftMonitor.Status.OK, monitor.snapshot().status)
        assertEquals(3, monitor.snapshot().stereoConsecutiveHits)

        // 4th consecutive sample -> WARN with accurate ~4.2 mm magnitude!
        monitor.feedStereoPlaneDelta(deltaMedianMm = -4.2, deltaMadMm = 1.3, comparedCount = 30)
        val warnSnap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.WARN, warnSnap.status)
        assertEquals(LiveLaserDriftMonitor.TriggerSource.STEREO_PLANE, warnSnap.source)
        assertEquals(4.2, warnSnap.driftMm, 0.1)
        assertEquals(LiveLaserDriftMonitor.Status.WARN, monitor.latest.status)

        // 1 clean sample isn't enough to clear (requires >= 2 consecutive <= 2.4 mm).
        monitor.feedStereoPlaneDelta(deltaMedianMm = -1.1, deltaMadMm = 0.9, comparedCount = 28)
        assertEquals(LiveLaserDriftMonitor.Status.WARN, monitor.snapshot().status)

        // 2nd consecutive clean sample auto-clears back to OK.
        monitor.feedStereoPlaneDelta(deltaMedianMm = -0.9, deltaMadMm = 0.8, comparedCount = 28)
        val okSnap = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.OK, okSnap.status)
        assertEquals(LiveLaserDriftMonitor.Status.OK, monitor.latest.status)
    }

    @Test
    fun resetClearsVoxelsResidualsAndWarnState() {
        val monitor = LiveLaserDriftMonitor()
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, trueBaselineMm = 50.5, recBaselineMm = 54.2)
        feedWallPass(monitor, azDeg = 45.0, startNs = 2_500_000_000L, trueBaselineMm = 50.5, recBaselineMm = 54.2)
        repeat(4) {
            monitor.feedStereoPlaneDelta(deltaMedianMm = 5.0, deltaMadMm = 1.2, comparedCount = 25)
        }
        assertEquals(LiveLaserDriftMonitor.TriggerSource.BOTH, monitor.snapshot().source)

        monitor.reset()
        val after = monitor.snapshot()
        assertEquals(LiveLaserDriftMonitor.Status.OK, after.status)
        assertEquals(LiveLaserDriftMonitor.TriggerSource.NONE, after.source)
        assertEquals(0, after.voxelCount)
        assertEquals(0, after.crossPassSamples)
        assertEquals(0, after.stereoConsecutiveHits)
        assertSame(LiveLaserDriftMonitor.EMPTY_SNAPSHOT, monitor.latest)
    }

    @Test
    fun scanBoxGatingExcludesDistantBackgroundPoints() {
        val monitor = LiveLaserDriftMonitor()
        // Scan box placed 2 metres away from the wall at x = 0.018 -> all wall points ignored.
        val distantBox = TargetTracker3D.Anchor(
            wx = 2.0, wy = 2.0, wz = 0.05,
            halfX = 0.05, halfY = 0.05, halfZ = 0.05,
            isLaserTarget = true,
        )
        feedWallPass(monitor, azDeg = 0.0, startNs = 1_000_000_000L, scanBox = distantBox)
        assertEquals(0, monitor.snapshot().voxelCount)
    }

    @Test
    fun preScanHeatPacingRelaxesUnderGpuLaserAndPreservesCpuFallback() {
        // GPU laser mode: unthrottled (0 ns) inside/with active 3D Scan Box, gentle 30 Hz boxless.
        assertEquals(0L, FrameProcessor.preScanLaserMinPeriodNs(laserGpuAccel = true, boxRoiCode = 1))
        assertEquals(0L, FrameProcessor.preScanLaserMinPeriodNs(laserGpuAccel = true, boxRoiCode = 0))
        assertEquals(33_000_000L, FrameProcessor.preScanLaserMinPeriodNs(laserGpuAccel = true, boxRoiCode = -1))
        // CPU laser mode: preserves exact original 20 Hz boxed / 10 Hz boxless thermal pacing.
        assertEquals(50_000_000L, FrameProcessor.preScanLaserMinPeriodNs(laserGpuAccel = false, boxRoiCode = 1))
        assertEquals(100_000_000L, FrameProcessor.preScanLaserMinPeriodNs(laserGpuAccel = false, boxRoiCode = -1))
        // Keep abs import used if needed
        assertTrue(abs(LiveLaserDriftMonitor.VOXEL_SIZE_M - 0.004f) < 1e-6f)
    }
}
