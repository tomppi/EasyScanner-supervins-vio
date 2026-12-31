package com.rawmechatronics.easyscanner

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class FocusStabilityGateTest {

    @Test
    fun steadyFocusAndSmoothNormalHandTicksNeverSkip() {
        val gate = FocusStabilityGate()
        var t = 1000L
        var d = 3.60f
        // 10 steady frames at 30 Hz.
        for (i in 0 until 10) {
            val ev = gate.evaluate(tsMs = t, actualFocusD = d, commandedFocusD = d)
            assertTrue("Steady frame $i must be captured", ev.allowCapture)
            assertFalse(gate.isHolding)
            t += 33L
        }
        // Smooth handheld approach: 0.05 D steps every 100 ms (0.5 D/s) -> never triggers skip.
        for (i in 0 until 15) {
            if (i % 3 == 0) d += 0.05f
            val ev = gate.evaluate(tsMs = t, actualFocusD = d, commandedFocusD = d)
            assertTrue("Normal smooth tick $i (d=$d) must not skip", ev.allowCapture)
            t += 33L
        }
    }

    @Test
    fun largeFocusShiftSkipsCaptureUntilSettledForThreeFramesAndSixtyMs() {
        val gate = FocusStabilityGate()
        var t = 1000L
        for (i in 0 until 5) {
            assertTrue(gate.evaluate(t, actualFocusD = 3.59f, commandedFocusD = 3.59f).allowCapture)
            t += 25L
        }

        // Episode-1 style jump onto desk and back (3.59 -> 3.44 -> 3.25 -> 2.98 -> 3.29 -> 3.47 D).
        val slewSeq = floatArrayOf(3.44f, 3.25f, 3.15f, 2.98f, 2.92f, 3.09f, 3.29f, 3.47f)
        for (d in slewSeq) {
            val ev = gate.evaluate(t, actualFocusD = d, commandedFocusD = 3.47f)
            assertFalse("Slewing frame d=$d must skip capture", ev.allowCapture)
            assertTrue(gate.isHolding)
            t += 25L
        }

        // Now lens settles at 3.47 D: stays skipped during minHoldAfterTriggerMs + 3-frame / 60 ms settle.
        var skippedWhileSettling = 0
        var resumedAt = -1
        for (k in 0 until 12) {
            val ev = gate.evaluate(t, actualFocusD = 3.47f, commandedFocusD = 3.47f)
            if (!ev.allowCapture) {
                skippedWhileSettling++
            } else if (resumedAt < 0) {
                resumedAt = k
            }
            t += 25L
        }
        assertTrue("Must wait at least 4 frames (~100 ms) to stabilize before resuming, got $skippedWhileSettling", skippedWhileSettling >= 4)
        assertTrue("Must resume cleanly once focus stabilizes, resumedAt=$resumedAt", resumedAt in 4..8)
        assertFalse(gate.isHolding)
    }

    @Test
    fun preemptivelySkipsOnLargeCommandShiftAndReleasesAfterVcmCatchesUp() {
        val gate = FocusStabilityGate()
        var t = 2000L
        assertTrue(gate.evaluate(t, actualFocusD = 3.60f, commandedFocusD = 3.60f).allowCapture)
        t += 25L

        // Command jumps +0.55 D while actualFocusD has NOT moved yet (2-frame Camera2 pipeline lag).
        val ev0 = gate.evaluate(t, actualFocusD = 3.60f, commandedFocusD = 4.15f)
        assertFalse("Must preemptively skip on large commanded shift before VCM moves", ev0.allowCapture)
        t += 25L
        // Still lagging behind command after 100 ms -> keep skipping.
        for (k in 0 until 4) {
            val ev = gate.evaluate(t, actualFocusD = 3.65f, commandedFocusD = 4.15f)
            assertFalse("Must stay skipped while VCM lags command by 0.50 D", ev.allowCapture)
            t += 25L
        }
        // VCM arrives at 4.14 D and holds steady -> settles and resumes!
        var resumed = false
        for (k in 0 until 10) {
            val ev = gate.evaluate(t, actualFocusD = 4.14f, commandedFocusD = 4.15f)
            if (ev.allowCapture) resumed = true
            t += 25L
        }
        assertTrue("Must resume once VCM catches up and stabilizes", resumed)
    }

    @Test
    fun focusSweepBypassAlwaysAllowsCapture() {
        val gate = FocusStabilityGate()
        val ev = gate.evaluate(1000L, actualFocusD = 2.0f, commandedFocusD = 5.0f, enabled = false)
        assertTrue(ev.allowCapture)
        assertFalse(gate.isHolding)
    }
}
