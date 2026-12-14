package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Verifies [VioRunner.shouldRescuePendingPair] 1-slot pending stereo handoff semantics:
 * - Rescues fresh Tick-3 near-misses (1–8 ms past 50 ms) so 60 Hz cameras lock at 20.0 Hz.
 * - Rejects sub-cadence (< 38 ms) and stale (> 30 ms) pairs so latency never accumulates.
 */
class VioRunnerCadenceTest {

    @Test
    fun rescuesFreshTick3NearMiss() {
        // Tick 0 at t=10.000 s, Tick 3 at t=10.050 s arrived 2.5 ms before vio-vis finished.
        assertTrue(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = 2.5,
            )
        )
        // First-ever frame (lastDispatchSec < 0) is also accepted while fresh.
        assertTrue(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = -1.0,
                pendingTsSec = 1.000,
                pendingAgeMs = 0.0,
            )
        )
    }

    @Test
    fun rejectsSubCadenceAndOutOfOrderPairs() {
        // Tick 2 at +33.3 ms must stay below the 38 ms cadence gate.
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.0333,
                pendingAgeMs = 1.0,
            )
        )
        // Out-of-order / duplicate timestamp rejected.
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.050,
                pendingTsSec = 10.050,
                pendingAgeMs = 0.5,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.050,
                pendingTsSec = 10.040,
                pendingAgeMs = 0.5,
            )
        )
    }

    @Test
    fun rejectsStaleAndNonFinitePairs() {
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = VioRunner.MAX_PENDING_PAIR_AGE_MS + 0.1,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = -0.5,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = Double.NaN,
                pendingAgeMs = 1.0,
            )
        )
        assertFalse(
            VioRunner.shouldRescuePendingPair(
                lastDispatchSec = 10.000,
                pendingTsSec = 10.050,
                pendingAgeMs = Double.POSITIVE_INFINITY,
            )
        )
    }

    @Test
    fun simulated60HzStreamWith47msSpikesHolds20Hz() {
        // Simulate 60 Hz camera ticks (16.6667 ms) where every 3rd VIO frame suffers a 47 ms
        // HTP spike + 4 ms phase lag (51 ms finish, 1 ms after Tick 3) and normal frames take 41 ms.
        val tickSec = 1.0 / 60.0
        var lastDispatch = -1.0
        var busyUntil = 0.0
        var pendingTs = -1.0
        var pendingEnq = -1.0
        var dispatched = 0
        var rescued = 0

        for (k in 0 until 180) { // 3.0 s of 60 Hz camera ticks
            val now = k * tickSec
            // If vio-vis finished before this tick, check pending rescue at busyUntil first.
            if (pendingTs >= 0.0 && busyUntil <= now) {
                val ageMs = (busyUntil - pendingEnq) * 1000.0
                val pTs = pendingTs
                pendingTs = -1.0
                if (VioRunner.shouldRescuePendingPair(lastDispatch, pTs, ageMs)) {
                    lastDispatch = pTs
                    val dur = if (dispatched % 3 == 1) 0.047 else 0.041
                    busyUntil = busyUntil + dur
                    dispatched++
                    rescued++
                }
            }
            val withinCadence = lastDispatch < 0.0 || (now - lastDispatch) >= 0.038
            if (!withinCadence) continue
            if (now >= busyUntil) {
                lastDispatch = now
                val dur = if (dispatched % 3 == 1) 0.051 else 0.041
                busyUntil = now + dur
                dispatched++
            } else if (now > pendingTs) {
                pendingTs = now
                pendingEnq = now
            }
        }
        // Without 1-slot rescue, 1/3 of frames would drop from 50 ms to 66.7 ms (~54 frames = 18.0 Hz).
        // With 1-slot rescue, all 60 ticks in 3.0 s fire cleanly (= 20.0 Hz)!
        assertEquals(60, dispatched)
        assertTrue("Expected near-miss rescues to trigger", rescued >= 15)
    }

    @Test
    fun cam0FocusBreathingCompensatesWideAndIgnoresFixedUw() {
        val model = FocusIntrinsicsModel(
            refDiopters = 3.5,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(3.5, 1325.0, 1325.0, 480.0, 360.0, 960.0, 720.0, 0.25, "test"),
                FocusIntrinsicsModel.Anchor(5.0, 1352.0, 1352.0, 481.8, 358.8, 960.0, 720.0, 0.25, "test"),
            ),
        )
        // VIO=Wide (cam0IsAutofocusWide=true) at 5.0 D receives non-identity breathing + VCM shift.
        val wideCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = true,
            cam0FocusDiopters = 5.0f,
            model = model,
        )
        assertTrue("Expected fxScale > 1.01, got ${wideCorr.fxScale}", wideCorr.fxScale > 1.01)
        assertTrue("Expected |dCxPx| > 0.5, got ${wideCorr.dCxPx}", kotlin.math.abs(wideCorr.dCxPx) > 0.5)

        // VIO=UW (cam0IsAutofocusWide=false) stays exact IDENTITY even if diopters are finite.
        val uwCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = false,
            cam0FocusDiopters = 5.0f,
            model = model,
        )
        assertEquals(1.0, uwCorr.fxScale, 1e-12)
        assertEquals(1.0, uwCorr.fyScale, 1e-12)
        assertEquals(0.0, uwCorr.dCxPx, 1e-12)
        assertEquals(0.0, uwCorr.dCyPx, 1e-12)

        // Non-finite focus diopters return exact IDENTITY.
        val nanCorr = VioRunner.resolveCam0FocusCorrection(
            cam0IsAutofocusWide = true,
            cam0FocusDiopters = Float.NaN,
            model = model,
        )
        assertEquals(1.0, nanCorr.fxScale, 1e-12)
        assertEquals(0.0, nanCorr.dCxPx, 1e-12)
    }
}
