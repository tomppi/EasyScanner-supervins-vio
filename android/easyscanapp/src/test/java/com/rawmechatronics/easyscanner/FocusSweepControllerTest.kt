package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusSweepControllerTest {

    @Test
    fun sweepsStrictlyAcrossDetected20cmAnd25cmLaserDepthsAndNeverPumpsWithoutLaser() {
        val ctrl = FocusSweepController().apply {
            nearCm = 12
            farCm = 80
            sweepRateDps = 3.5
            enabled = true
        }

        // 1. No laser -> must stay 100% idle (never sweeping or pumping lens!).
        val idle = ctrl.update(500_000_000L, laserCamMm = null, laserCount = 0, maxDiopters = 10f)
        assertFalse("Must NOT sweep when laser is off", idle.sweeping)
        assertFalse("Must NOT command focus when laser is off", idle.targetDiopters.isFinite())

        // 2. Laser hits Object A at 200 mm (5.0 D) AND Object B at 250 mm (4.0 D).
        val pts = FloatArray(20 * 3)
        for (i in 0 until 10) {
            pts[i * 3] = -20f + i * 2f; pts[i * 3 + 1] = 0f; pts[i * 3 + 2] = 200f
        }
        for (i in 10 until 20) {
            pts[i * 3] = 20f + (i - 10) * 2f; pts[i * 3 + 1] = 0f; pts[i * 3 + 2] = 250f
        }

        val dst = FloatArray(pts.size)
        var minFocusD = Float.POSITIVE_INFINITY
        var maxFocusD = Float.NEGATIVE_INFINITY
        var sawObjectASharp = false
        var sawObjectBSharp = false
        var sawObjectARejectedWhenAtB = false
        var sawObjectBRejectedWhenAtA = false

        var tNs = 1_000_000_000L
        val dtNs = 33_333_333L
        var lensD = 4.0f
        for (frame in 0 until 60) {
            val st = ctrl.update(tNs, pts, 20, maxDiopters = 10f, actualLensDiopters = lensD)
            assertTrue("Should sweep across detected 20 cm and 25 cm laser depths", st.sweeping)
            assertTrue("Should detect >= 2 depth bins", st.detectedDepthBins >= 2)
            if (st.targetDiopters < minFocusD) minFocusD = st.targetDiopters
            if (st.targetDiopters > maxFocusD) maxFocusD = st.targetDiopters

            val kept = ctrl.filterSharpLaserPointsMm(pts, 0, 20, dst)
            var countA = 0
            var countB = 0
            for (k in 0 until kept) {
                val z = dst[k * 3 + 2]
                if (z < 225f) countA++ else countB++
            }
            if (lensD >= 4.85f) {
                if (countA == 10) sawObjectASharp = true
                if (countB == 0) sawObjectBRejectedWhenAtA = true
            }
            if (lensD <= 4.15f) {
                if (countB == 10) sawObjectBSharp = true
                if (countA == 0) sawObjectARejectedWhenAtB = true
            }
            lensD = st.targetDiopters
            tNs += dtNs
        }

        // Sweep must stay tightly coupled to the detected 20..25 cm laser depths (~4.0..5.0 D),
        // NEVER wandering off to 12 cm (8.3 D) or 80 cm (1.25 D)!
        assertTrue("Must NOT waste sweep below detected far depth (min=$minFocusD)", minFocusD >= 3.7f)
        assertTrue("Must NOT waste sweep above detected near depth (max=$maxFocusD)", maxFocusD <= 5.4f)
        assertTrue("Sweep must reach 25 cm (<= 4.15 D), got min=$minFocusD", minFocusD <= 4.15f)
        assertTrue("Sweep must reach 20 cm (>= 4.95 D), got max=$maxFocusD", maxFocusD >= 4.95f)
        assertTrue("Object A (20 cm) must be captured sharply", sawObjectASharp)
        assertTrue("Object B (25 cm) must be captured sharply", sawObjectBSharp)
        assertTrue("Defocused 25 cm points must be rejected while focused at 20 cm", sawObjectBRejectedWhenAtA)
        assertTrue("Defocused 20 cm points must be rejected while focused at 25 cm", sawObjectARejectedWhenAtB)

        // 3. Laser turns off -> after 1.2 s memory expires, sweep parks cleanly idle again!
        val parked = ctrl.update(tNs + 1_500_000_000L, laserCamMm = null, laserCount = 0, maxDiopters = 10f)
        assertFalse("Must stop sweeping after laser turns off", parked.sweeping)
        assertFalse("Must release focus command after laser turns off", parked.targetDiopters.isFinite())
    }

    @Test
    fun holdsSteadySingleDepthLaserAfWithoutSweepingOnFlatSurface() {
        val ctrl = FocusSweepController().apply { nearCm = 12; farCm = 80; enabled = true }
        val pts = FloatArray(16 * 3)
        for (i in 0 until 16) {
            pts[i * 3] = i * 2f; pts[i * 3 + 1] = 0f; pts[i * 3 + 2] = 250f + (i % 3) * 2f
        }
        val st = ctrl.update(1_000_000_000L, pts, 16, maxDiopters = 10f, actualLensDiopters = 4.0f)
        assertFalse("Flat single-depth surface must NOT sweep", st.sweeping)
        assertEquals(4.0f, st.targetDiopters, 0.15f)
        val dst = FloatArray(pts.size)
        assertEquals(-1, ctrl.filterSharpLaserPointsMm(pts, 0, 16, dst))
    }

    @Test
    fun focusBreathingScaleMatchesThinLensEquation() {
        val scale = FocusSweepController.focusBreathingScale(actualDiopters = 5.0, refDiopters = 3.0, focalLengthMm = 5.4)
        assertEquals((1.0 + 0.0054 * 5.0) / (1.0 + 0.0054 * 3.0), scale, 1e-6)
        assertEquals(1.0, FocusSweepController.focusBreathingScale(4.0, 4.0, 5.4), 1e-9)
    }

    @Test
    fun dynamicDofAdaptsToLensOpticsHandMotionAndSweepSpeed() {
        val fold5Dof = FocusSweepController.opticalDofHalfBandD(
            focalLengthMm = 5.4, apertureFNumber = 1.8, sensorWidthMm = 7.5, analysisWidthPx = 960,
        )
        val oneInchDof = FocusSweepController.opticalDofHalfBandD(
            focalLengthMm = 8.7, apertureFNumber = 1.6, sensorWidthMm = 13.2, analysisWidthPx = 960,
        )
        assertTrue("Fold5 Wide optical DOF ($fold5Dof) should be in 0.35..0.50 D", fold5Dof in 0.35..0.50)
        assertTrue("1-inch lens ($oneInchDof) must have shallower optical DOF than Fold5 ($fold5Dof)", oneInchDof < fold5Dof - 0.10)

        // Steady hand tightens DOF for crisp edges; fast hand widens DOF to avoid gaps.
        val steadyDof = FocusSweepController.computeDynamicDofHalfBandD(
            opticalBaseD = fold5Dof, sweepRateDps = 3.0, dtSec = 1.0 / 30.0, spanD = 2.5,
            handSpeedMps = 0.01, handOmegaRadps = 0.02,
        )
        val fastHandDof = FocusSweepController.computeDynamicDofHalfBandD(
            opticalBaseD = fold5Dof, sweepRateDps = 3.0, dtSec = 1.0 / 30.0, spanD = 2.5,
            handSpeedMps = 0.22, handOmegaRadps = 0.85,
        )
        assertTrue("Steady hand ($steadyDof) should be tighter than optical base ($fold5Dof)", steadyDof < fold5Dof)
        assertTrue("Fast hand ($fastHandDof) should be wider than steady ($steadyDof)", fastHandDof > steadyDof + 0.20)

        // Very fast sweep (12 D/s at 30 FPS = 0.40 D/frame) guarantees overlap floor even when holding still.
        val fastSweepDof = FocusSweepController.computeDynamicDofHalfBandD(
            opticalBaseD = oneInchDof, sweepRateDps = 12.0, dtSec = 1.0 / 30.0, spanD = 3.0,
            handSpeedMps = 0.0, handOmegaRadps = 0.0,
        )
        assertTrue("Fast 12 D/s sweep ($fastSweepDof) must widen to guarantee frame overlap (>= 0.48 D)", fastSweepDof >= 0.48)
    }

    @Test
    fun focusHistoryMatchesExactTimestampInterpolatesAndExtrapolates() {
        val hist = FocusHistory(capacity = 16)
        hist.record(1_000_000_000L, 4.00f)
        hist.record(1_033_333_333L, 4.30f)
        hist.record(1_066_666_666L, 4.60f)

        // Exact SENSOR_TIMESTAMP match (even with older/newer entries present).
        assertEquals(4.30f, hist.lookup(1_033_333_333L), 1e-4f)
        // Midpoint interpolation.
        assertEquals(4.45f, hist.lookup(1_050_000_000L), 0.01f)
        // ImageReader arriving 1 frame (~33.3 ms) ahead of onCaptureCompleted -> linear extrapolation.
        assertEquals(4.90f, hist.lookup(1_100_000_000L), 0.02f)
    }
}
