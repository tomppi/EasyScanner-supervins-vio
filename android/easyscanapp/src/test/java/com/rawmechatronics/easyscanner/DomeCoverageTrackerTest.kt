package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class DomeCoverageTrackerTest {

    @Test
    fun overheadAndEightCompassSectorsClassifyAccurately() {
        val tracker = DomeCoverageTracker()
        tracker.reset("TEST HALF-BALL", requiredSides = 6)

        // Straight overhead (0° tilt) -> sector 0
        assertEquals(0, tracker.updateFromBoardCamPos(0.0, 0.0, 350.0, recordSample = true))
        assertEquals(0, tracker.tiltedSidesCovered())
        assertFalse(tracker.hasGoodDomeCoverage())
        assertTrue(tracker.snapshot().subtitle.contains("Tilt 25–45°"))

        // Sweep 6 distinct 45° compass azimuths at 35° off vertical -> sectors 1..6
        val tiltRad = Math.toRadians(35.0)
        val radius = 350.0
        for (k in 0 until 6) {
            val az = Math.toRadians(k * 45.0)
            val x = radius * sin(tiltRad) * cos(az)
            val y = radius * sin(tiltRad) * sin(az)
            val z = radius * cos(tiltRad)
            val sector = tracker.updateFromBoardCamPos(x, y, z, recordSample = true)
            assertEquals(1 + k, sector)
        }

        assertEquals(6, tracker.tiltedSidesCovered())
        assertTrue(tracker.hasGoodDomeCoverage())
        val snap = tracker.snapshot()
        assertEquals(35f, snap.liveTiltDeg, 1.0f)
        assertTrue(snap.boardVisible)
        assertTrue(snap.subtitle.contains("6/8"))
    }

    @Test
    fun flatParallelTranslationNeverSatisfiesHalfBallRequirement() {
        val tracker = DomeCoverageTracker()
        tracker.reset("PARALLEL TEST", requiredSides = 6)

        // Slight <12° shifts around overhead (mimics moving parallel to the board without tilting).
        for (i in -3..3) {
            for (j in -3..3) {
                val sector = tracker.updateFromBoardCamPos(i * 15.0, j * 15.0, 400.0, recordSample = true)
                assertEquals(0, sector)
            }
        }
        assertEquals(0, tracker.tiltedSidesCovered())
        assertFalse(tracker.hasGoodDomeCoverage())
    }

    @Test
    fun cameraBoardNormalAndEulerReadZeroWhenFlatAndMatchScreenDirections() {
        val tracker = DomeCoverageTracker()
        tracker.reset("NORMAL ALIGN TEST", requiredSides = 6)

        // Flat overhead: board normal in camera frame is (0, 0, +1) -> exact 0° dead center!
        assertEquals(0, tracker.updateFromCameraBoardNormal(0.0, 0.0, 1.0, sensorOrientationDeg = 90))
        val flat = tracker.snapshot()
        assertEquals(0f, flat.liveTiltDeg, 0.1f)
        assertEquals(0f, flat.liveX, 0.01f)
        assertEquals(0f, flat.liveY, 0.01f)

        // Rust board pose flat overhead has roll=180°, pitch=0° -> exact 0° dead center!
        assertEquals(0, tracker.updateFromBoardEulerDeg(180.0, 0.0, sensorOrientationDeg = 90))
        assertEquals(0f, tracker.snapshot().liveTiltDeg, 0.1f)

        // For sensorOrientation=90°: moving phone to screen-RIGHT tilts n_cam along -Y_sensor (0, -0.5, 0.866)
        // which maps to screen (+0.5, 0) = RIGHT (sector 1, liveX > 0, liveY = 0, tilt = 30°)!
        val secRight = tracker.updateFromCameraBoardNormal(0.0, -0.5, kotlin.math.sqrt(0.75), sensorOrientationDeg = 90, recordSample = true)
        val right = tracker.snapshot()
        assertEquals(1, secRight)
        assertEquals(30f, right.liveTiltDeg, 0.5f)
        assertTrue("Expected dot on screen-right (liveX > 0.5), got ${right.liveX}", right.liveX > 0.5f)
        assertEquals(0f, right.liveY, 0.02f)

        // Moving phone to screen-UP tilts n_cam along -X_sensor (-0.5, 0, 0.866) -> screen (0, -0.5) = UP!
        tracker.updateFromCameraBoardNormal(-0.5, 0.0, kotlin.math.sqrt(0.75), sensorOrientationDeg = 90)
        val up = tracker.snapshot()
        assertEquals(30f, up.liveTiltDeg, 0.5f)
        assertEquals(0f, up.liveX, 0.02f)
        assertTrue("Expected dot on screen-up (liveY < -0.5), got ${up.liveY}", up.liveY < -0.5f)
    }
}
