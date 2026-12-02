package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusSweepControllerTest {

    @Test
    fun continuouslySweepsAcross20cmAnd25cmObjectsAndCapturesBothSharpSlices() {
        val ctrl = FocusSweepController().apply { enabled = true }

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
        var lensD = 3.8f
        for (frame in 0 until 90) {
            val st = ctrl.update(
                nowNs = tNs,
                laserCamMm = pts,
                laserCount = 20,
                boxNearFarM = 0.19 to 0.27,
                maxDiopters = 10f,
                actualLensDiopters = lensD,
            )
            assertTrue("Focus sweep must actively scan across the depth corridor", st.sweeping)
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

        assertTrue("Sweep must reach 25 cm (<= 4.0 D), got min=$minFocusD", minFocusD <= 4.05f)
        assertTrue("Sweep must reach 20 cm (>= 5.0 D), got max=$maxFocusD", maxFocusD >= 4.95f)
        assertTrue("Object A (20 cm) must be captured sharply", sawObjectASharp)
        assertTrue("Object B (25 cm) must be captured sharply", sawObjectBSharp)
        assertTrue("Defocused 25 cm points must be rejected while focused at 20 cm", sawObjectBRejectedWhenAtA)
        assertTrue("Defocused 20 cm points must be rejected while focused at 25 cm", sawObjectARejectedWhenAtB)
    }

    @Test
    fun proactivelyScansCorridorEvenWhenOnlyOneDepthInitiallyDetected() {
        val ctrl = FocusSweepController().apply { enabled = true }
        // Initially only a blurred/single surface at 20 cm is visible — sweep MUST STILL scan
        // through the 3D box's full 18..28 cm corridor to discover deeper features at 25 cm!
        val pts = FloatArray(10 * 3)
        for (i in 0 until 10) {
            pts[i * 3] = i * 2f; pts[i * 3 + 1] = 0f; pts[i * 3 + 2] = 200f
        }
        var minD = Float.POSITIVE_INFINITY
        var maxD = Float.NEGATIVE_INFINITY
        var tNs = 1_000_000_000L
        for (frame in 0 until 80) {
            val st = ctrl.update(tNs, pts, 10, boxNearFarM = 0.18 to 0.28, maxDiopters = 10f, actualLensDiopters = 4.5f)
            assertTrue("Must continuously scan even if only 20 cm initially detected", st.sweeping)
            if (st.targetDiopters < minD) minD = st.targetDiopters
            if (st.targetDiopters > maxD) maxD = st.targetDiopters
            tNs += 33_333_333L
        }
        assertTrue("Proactive sweep must reach 28 cm (<= 3.7 D), got $minD", minD <= 3.7f)
        assertTrue("Proactive sweep must reach 18 cm (>= 5.4 D), got $maxD", maxD >= 5.4f)
    }

    @Test
    fun focusBreathingScaleMatchesThinLensEquation() {
        // f = 5.4 mm: shifting from 3.0 D (33 cm) to 5.0 D (20 cm) increases effective focal length by ~1.06%
        val scale = FocusSweepController.focusBreathingScale(actualDiopters = 5.0, refDiopters = 3.0, focalLengthMm = 5.4)
        assertEquals((1.0 + 0.0054 * 5.0) / (1.0 + 0.0054 * 3.0), scale, 1e-6)
        assertEquals(1.0, FocusSweepController.focusBreathingScale(4.0, 4.0, 5.4), 1e-9)
    }
}
