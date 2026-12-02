package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusSweepControllerTest {

    @Test
    fun sweepsAcross20cmAnd25cmObjectsAndCapturesBothSharpSlices() {
        val ctrl = FocusSweepController().apply { enabled = true }

        // Simulate a laser stripe hitting Object A at 200 mm (5.0 D) and Object B at 250 mm (4.0 D).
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
        var lensD = 4.0f
        for (frame in 0 until 45) {
            val st = ctrl.update(
                nowNs = tNs,
                laserCamMm = pts,
                laserCount = 20,
                boxNearFarM = null,
                maxDiopters = 10f,
                actualLensDiopters = lensD,
            )
            assertTrue("Should detect 20cm vs 25cm disagreement and sweep", st.sweeping)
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

            // Simulate physical VCM following commanded target on next frame.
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
    fun parksCalmlyOnFlatSingleDepthObject() {
        val ctrl = FocusSweepController().apply { enabled = true }
        val pts = FloatArray(16 * 3)
        for (i in 0 until 16) {
            pts[i * 3] = i * 3f
            pts[i * 3 + 1] = 0f
            pts[i * 3 + 2] = 250f + (i % 3) * 2f // flat 250..254 mm (~0.06 D spread)
        }
        val st = ctrl.update(1_000_000_000L, pts, 16, null, 10f, 4.0f)
        assertFalse("Flat surface should not trigger sweep", st.sweeping)
        assertEquals(4.0f, st.targetDiopters, 0.15f)
        val dst = FloatArray(pts.size)
        assertEquals(-1, ctrl.filterSharpLaserPointsMm(pts, 0, 16, dst))
    }
}
