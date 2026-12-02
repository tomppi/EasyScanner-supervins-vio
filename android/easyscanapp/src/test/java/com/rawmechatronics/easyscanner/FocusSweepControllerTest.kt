package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusSweepControllerTest {

    @Test
    fun sweepsFullUserConfiguredDepthRangeAndCapturesBoth20cmAnd25cmSharply() {
        val ctrl = FocusSweepController().apply {
            nearCm = 14
            farCm = 60
            sweepRateDps = 4.0
            enabled = true
        }

        // Laser stripe hitting Object A at 200 mm (5.0 D) and Object B at 250 mm (4.0 D).
        val pts = FloatArray(20 * 3)
        for (i in 0 until 10) {
            pts[i * 3] = -20f + i * 2f
            pts[i * 3 + 1] = 0f
            pts[i * 3 + 2] = 200f // 20 cm = 5.0 D
        }
        for (i in 10 until 20) {
            pts[i * 3] = 20f + (i - 10) * 2f
            pts[i * 3 + 1] = 0f
            pts[i * 3 + 2] = 250f // 25 cm = 4.0 D
        }

        val dst = FloatArray(pts.size)
        var minFocusD = Float.POSITIVE_INFINITY
        var maxFocusD = Float.NEGATIVE_INFINITY
        var sawObjectASharp = false
        var sawObjectBSharp = false
        var sawObjectARejectedWhenAtB = false
        var sawObjectBRejectedWhenAtA = false

        var tNs = 1_000_000_000L
        val dtNs = 33_333_333L // 30 FPS
        var lensD = 1.7f
        for (frame in 0 until 120) {
            val st = ctrl.update(
                nowNs = tNs,
                maxDiopters = 10f,
                actualLensDiopters = lensD,
            )
            assertTrue("Focus sweep must actively scan across the full range", st.sweeping)
            if (st.targetDiopters < minFocusD) minFocusD = st.targetDiopters
            if (st.targetDiopters > maxFocusD) maxFocusD = st.targetDiopters

            val kept = ctrl.filterSharpLaserPointsMm(pts, 0, 20, dst)
            var countA = 0
            var countB = 0
            for (k in 0 until kept) {
                val z = dst[k * 3 + 2]
                if (z < 225f) countA++ else countB++
            }
            if (lensD in 4.85f..5.15f) {
                if (countA == 10) sawObjectASharp = true
                if (countB == 0) sawObjectBRejectedWhenAtA = true
            }
            if (lensD in 3.85f..4.15f) {
                if (countB == 10) sawObjectBSharp = true
                if (countA == 0) sawObjectARejectedWhenAtB = true
            }

            lensD = st.targetDiopters
            tNs += dtNs
        }

        // Must sweep the full unlocked 14..60 cm corridor (1.67 D .. 7.14 D)!
        assertTrue("Sweep must reach 60 cm (<= 1.85 D), got min=$minFocusD", minFocusD <= 1.85f)
        assertTrue("Sweep must reach 14 cm (>= 6.9 D), got max=$maxFocusD", maxFocusD >= 6.9f)
        assertTrue("Object A (20 cm) must be captured sharply", sawObjectASharp)
        assertTrue("Object B (25 cm) must be captured sharply", sawObjectBSharp)
        assertTrue("Defocused 25 cm points must be rejected while focused at 20 cm", sawObjectBRejectedWhenAtA)
        assertTrue("Defocused 20 cm points must be rejected while focused at 25 cm", sawObjectARejectedWhenAtB)
    }

    @Test
    fun higherSpeedSweepsProportionallyFaster() {
        val slow = FocusSweepController().apply { nearCm = 20; farCm = 50; sweepRateDps = 1.0; enabled = true }
        val fast = FocusSweepController().apply { nearCm = 20; farCm = 50; sweepRateDps = 6.0; enabled = true }

        val s0 = slow.update(1_000_000_000L, maxDiopters = 10f)
        val f0 = fast.update(1_000_000_000L, maxDiopters = 10f)
        val s1 = slow.update(1_200_000_000L, maxDiopters = 10f) // +0.2 s
        val f1 = fast.update(1_200_000_000L, maxDiopters = 10f) // +0.2 s

        val dSlow = s1.targetDiopters - s0.targetDiopters
        val dFast = f1.targetDiopters - f0.targetDiopters
        assertEquals(0.20f, dSlow, 0.02f)
        assertEquals(1.20f, dFast, 0.05f)
    }

    @Test
    fun focusBreathingScaleMatchesThinLensEquation() {
        val scale = FocusSweepController.focusBreathingScale(actualDiopters = 5.0, refDiopters = 3.0, focalLengthMm = 5.4)
        assertEquals((1.0 + 0.0054 * 5.0) / (1.0 + 0.0054 * 3.0), scale, 1e-6)
        assertEquals(1.0, FocusSweepController.focusBreathingScale(4.0, 4.0, 5.4), 1e-9)
    }
}
