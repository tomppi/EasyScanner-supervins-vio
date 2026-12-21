package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class LaserAfSpotTrackerTest {

    private val fx = 1320.0
    private val fy = 1320.0
    private val cx = 960.0
    private val cy = 720.0
    private val w = 1920
    private val h = 1440

    /**
     * Synthesizes a 3D camera-frame point (mm) on a realistic Fold5 vertical laser plane
     * (`x ≈ 62 - 0.106 * z`) at lateral position `yMm` and depth `zMm`.
     */
    private fun putLaserPoint(arr: FloatArray, idx: Int, yMm: Double, zMm: Double, xOffsetMm: Double = 0.0) {
        val xMm = 62.0 - 0.106 * zMm + xOffsetMm
        arr[idx * 3] = xMm.toFloat()
        arr[idx * 3 + 1] = yMm.toFloat()
        arr[idx * 3 + 2] = zMm.toFloat()
    }

    @Test
    fun findsTinyFineDetailBreakingTiltedDeskLineEvenWhenDeskEdgeIsCloser() {
        // Phone tilted over a flat desk running linearly from 200 mm (y = -120) to 440 mm (y = +120).
        // A tiny 12 mm fine detail sits near the middle (y = -8..+8 mm) protruding just 14 mm
        // toward the camera (z = 306 mm vs desk line z_bg = 320 mm).
        // Even though the desk's near edge is 200 mm (10 cm closer!), the desk is ONE straight line,
        // so AF MUST lock onto the 306 mm detail breaking that line!
        val n = 120
        val pts = FloatArray(n * 3)
        for (i in 0 until n) {
            val y = -120.0 + 240.0 * (i / (n - 1.0))
            val zDesk = 320.0 + 1.0 * y // linear 200 mm .. 440 mm
            val onDetail = y in -8.0..8.0
            val z = if (onDetail) zDesk - 14.0 else zDesk
            putLaserPoint(pts, i, yMm = y, zMm = z)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull("Expected object break reading", reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertTrue("Expected focus on ~306 mm detail (NOT 200 mm desk edge!), got ${reading.distanceM * 1000f} mm", reading.distanceM in 0.295f..0.320f)
        assertTrue("Expected protrusion >= 10 mm, got ${reading.maxProtrusionMm}", reading.maxProtrusionMm >= 10f)
        // Projected readV should land near the middle of the image (y ≈ 0 -> v ≈ cy = 720).
        assertEquals(720f, reading.readV, 60f)
    }

    @Test
    fun locksOntoSmallOffCenterObjectAnywhereAlongTiltedStripeAndIgnoresWall() {
        // Laser stripe shifted far off-center (xOffsetMm = +140 mm due to tilt), 150 wall points
        // at 500 mm, and only 6 fine object points near top of stripe (y = -90..-80 mm) at 240 mm.
        val n = 156
        val pts = FloatArray(n * 3)
        for (i in 0 until 150) {
            val y = -110.0 + 220.0 * (i / 149.0)
            putLaserPoint(pts, i, yMm = y, zMm = 500.0, xOffsetMm = 140.0)
        }
        for (i in 0 until 6) {
            val y = -90.0 + i * 2.0
            putLaserPoint(pts, 150 + i, yMm = y, zMm = 240.0 + i * 0.5, xOffsetMm = 140.0)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertEquals(0.241f, reading.distanceM, 0.01f)
        assertEquals(4.15f, reading.diopters, 0.20f)
        // Reticle must track off-center to the actual object pixels (v well above cy = 720).
        assertTrue("Expected reticle above center (v < 400), got v=${reading.readV}", reading.readV < 400f)
    }

    @Test
    fun zoomedInForegroundObjectFaceCoveringMajorityBeatsBackgroundWallBehindIt() {
        // 65% of stripe hits a flat box face at 250 mm, 35% hits a background wall behind at 500 mm.
        // Dominant straight line is the 250 mm box face with 35% receding behind it -> OBJECT_BREAK at 250 mm!
        val n = 100
        val pts = FloatArray(n * 3)
        for (i in 0 until 65) {
            val y = -65.0 + i * 2.0
            putLaserPoint(pts, i, yMm = y, zMm = 250.0)
        }
        for (i in 0 until 35) {
            val y = 70.0 + i * 2.0
            putLaserPoint(pts, 65 + i, yMm = y, zMm = 500.0)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertEquals(0.250f, reading.distanceM, 0.01f)
        assertEquals(4.0f, reading.diopters, 0.15f)
    }

    @Test
    fun pureFlatWallIsDetectedAsFlatLineAndHeldFor550msAfter25cmObject() {
        val tracker = LaserAfSpotTracker(
            farJumpDiopterThresh = 0.75,
            flatFarJumpDelayMs = 550L,
        )
        // Frame 1: Object break at 25 cm (4.0 D).
        val objReading = LaserAfSpotTracker.SpotReading(
            diopters = 4.0f, distanceM = 0.25f, pointCount = 12,
            readU = 1100f, readV = 700f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        assertEquals(4.0f, tracker.update(objReading, nowMs = 1000L), 0.01f)

        // Frame 2: Slip off detail onto a completely flat 50 cm wall -> detected as FLAT_LINE!
        val flatWall = FloatArray(120 * 3)
        for (i in 0 until 120) {
            val y = -120.0 + 240.0 * (i / 119.0)
            putLaserPoint(flatWall, i, yMm = y, zMm = 500.0 + 0.15 * y)
        }
        val wallReading = LaserAfSpotTracker.detectObjectBreak(flatWall, 120, fx, fy, cx, cy, w, h)
        assertNotNull(wallReading)
        assertEquals(LaserAfSpotTracker.DetectionMode.FLAT_LINE, wallReading!!.mode)
        assertEquals(0.50f, wallReading.distanceM, 0.02f)

        // Must strictly hold 25 cm (4.0 D) for the full 550 ms delay!
        assertEquals(4.0f, tracker.update(wallReading, nowMs = 1020L), 0.01f)
        assertTrue(tracker.hudState.holdingJump)
        assertEquals(25, tracker.hudState.focusCm)
        assertEquals(50, tracker.hudState.pendingCm)

        assertEquals(4.0f, tracker.update(wallReading, nowMs = 1500L), 0.01f) // +480 ms < 550 ms
        assertTrue(tracker.hudState.holdingJump)

        // Return to 25 cm object at +510 ms -> jump cancelled cleanly, focus never moved!
        assertEquals(4.0f, tracker.update(objReading, nowMs = 1530L), 0.01f)
        assertFalse(tracker.hudState.holdingJump)

        // Intentionally hold on 50 cm wall past 550 ms -> glides smoothly toward 2.0 D!
        tracker.update(wallReading, nowMs = 2000L)
        assertEquals(4.0f, tracker.update(wallReading, nowMs = 2500L), 0.01f)
        var d = tracker.update(wallReading, nowMs = 2570L)
        assertFalse(tracker.hudState.holdingJump)
        assertTrue("Expected smooth glide (not instant snap), got $d", d in 3.0f..3.8f)
        for (k in 1..15) d = tracker.update(wallReading, nowMs = 2570L + k * 20L)
        assertEquals(2.0f, d, 0.15f)
    }

    @Test
    fun smoothContinuousScanningMovesImmediatelyWithoutDelayAndNearGlitchIsFiltered() {
        val tracker = LaserAfSpotTracker(nearJumpDiopterThresh = 0.90, nearJumpDelayMs = 120L)
        var t = 1000L
        var d = tracker.update(
            LaserAfSpotTracker.SpotReading(4.0f, 0.25f, 20, 960f, 720f),
            nowMs = t,
        )
        assertEquals(4.0f, d, 0.01f)

        // Smooth pull back 25 cm -> 33 cm: zero delay.
        for (step in 1..10) {
            t += 20L
            val target = 4.0f - step * 0.1f
            d = tracker.update(
                LaserAfSpotTracker.SpotReading(target, 1f / target, 20, 960f, 720f),
                nowMs = t,
            )
            assertFalse("Continuous smooth motion must never hold", tracker.hudState.holdingJump)
        }
        assertTrue("Expected smooth tracking ~3.0..3.35 D, got $d", d in 2.95f..3.35f)

        // Single-frame near glitch (6.0 D / 16.7 cm) must be held & cancelled on next frame!
        val beforeGlitch = d
        val glitch = LaserAfSpotTracker.SpotReading(6.0f, 0.167f, 6, 960f, 720f)
        val afterGlitch = tracker.update(glitch, nowMs = t + 20L)
        assertEquals(beforeGlitch, afterGlitch, 0.01f)
        assertTrue(tracker.hudState.holdingJump)
        val recovered = tracker.update(
            LaserAfSpotTracker.SpotReading(beforeGlitch, 1f / beforeGlitch, 20, 960f, 720f),
            nowMs = t + 40L,
        )
        assertEquals(beforeGlitch, recovered, 0.02f)
        assertFalse(tracker.hudState.holdingJump)
    }

    @Test
    fun slopedForegroundObjectDoesNotFlipOntoBottomEdgeWall() {
        // Mirrors real Fold5 session 20261206-210338 frames f1968..f2096:
        // Steeply sloped foreground object in the middle (v = 360..720, z = 216..246 mm, 230 pts)
        // plus a distant wall at the bottom edge (v = 1260..1440, z = 475..530 mm, 87 pts) where
        // extrapolating the sloped object line used to cross through the wall and flip AF to 475 mm.
        val objN = 230
        val wallN = 87
        val n = objN + wallN
        val pts = FloatArray(n * 3)
        for (i in 0 until objN) {
            val t = i / (objN - 1.0)
            val v = 360.0 + t * 360.0 // 360..720 px (middle half)
            val z = 216.0 + t * 30.0  // 216..246 mm (sloped object face)
            val y = (v - cy) * z / fy
            putLaserPoint(pts, i, yMm = y, zMm = z)
        }
        for (i in 0 until wallN) {
            val t = i / (wallN - 1.0)
            val v = 1260.0 + t * 180.0 // 1260..1440 px (bottom edge)
            val z = 475.0 + t * 55.0   // 475..530 mm (distant wall)
            val y = (v - cy) * z / fy
            putLaserPoint(pts, objN + i, yMm = y, zMm = z)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertTrue(
            "Must stay locked on ~235 mm foreground object (NEVER flip to 475 mm bottom wall!), got ${reading.distanceM * 1000f} mm",
            reading.distanceM in 0.215f..0.255f,
        )
        assertTrue("Expected reticle pulled toward middle of laser (v in 550..740), got v=${reading.readV}", reading.readV in 550f..740f)
    }

    @Test
    fun farEdgeObjectNeverWinsEvenWhenMuchCloser() {
        // 500 mm wall + target object near middle (v ≈ 720, z = 280 mm) + much closer object/rail
        // at the very top edge (v ≈ 70..130, edgeFrac ≈ 0.86 > 0.72, z = 180 mm).
        // Very far edges must NEVER hijack autofocus even when 10 cm closer!
        val wallN = 120
        val midN = 14
        val edgeN = 18
        val n = wallN + midN + edgeN
        val pts = FloatArray(n * 3)
        for (i in 0 until wallN) {
            val v = 160.0 + (i / (wallN - 1.0)) * 1160.0
            val y = (v - cy) * 500.0 / fy
            putLaserPoint(pts, i, yMm = y, zMm = 500.0)
        }
        for (i in 0 until midN) {
            val v = 680.0 + (i / (midN - 1.0)) * 80.0 // center (edgeFrac ~ 0.03)
            val y = (v - cy) * 280.0 / fy
            putLaserPoint(pts, wallN + i, yMm = y, zMm = 280.0)
        }
        for (i in 0 until edgeN) {
            val v = 60.0 + (i / (edgeN - 1.0)) * 75.0 // very top edge (edgeFrac ~ 0.87)
            val y = (v - cy) * 180.0 / fy
            putLaserPoint(pts, wallN + midN + i, yMm = y, zMm = 180.0)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertEquals(0.280f, reading.distanceM, 0.015f)
        assertEquals(720f, reading.readV, 60f)
    }

    @Test
    fun drawnToMiddleWhenCompetingInteriorDepthsAreSimilar() {
        // 500 mm wall + middle object (v ≈ 720, z = 260 mm, 3.85 D) + off-center object
        // (v ≈ 1140, edgeFrac ≈ 0.58, z = 235 mm, 4.26 D — only slightly closer).
        // Middle gravity must keep focus drawn to the middle 260 mm object.
        val wallN = 120
        val midN = 14
        val offN = 14
        val n = wallN + midN + offN
        val pts = FloatArray(n * 3)
        for (i in 0 until wallN) {
            val v = 120.0 + (i / (wallN - 1.0)) * 1200.0
            val y = (v - cy) * 500.0 / fy
            putLaserPoint(pts, i, yMm = y, zMm = 500.0)
        }
        for (i in 0 until midN) {
            val v = 685.0 + (i / (midN - 1.0)) * 70.0 // center (edgeFrac ~ 0.02)
            val y = (v - cy) * 260.0 / fy
            putLaserPoint(pts, wallN + i, yMm = y, zMm = 260.0)
        }
        for (i in 0 until offN) {
            val v = 1105.0 + (i / (offN - 1.0)) * 70.0 // off-middle (edgeFrac ~ 0.58)
            val y = (v - cy) * 235.0 / fy
            putLaserPoint(pts, wallN + midN + i, yMm = y, zMm = 235.0)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertEquals(0.260f, reading.distanceM, 0.015f)
        assertEquals(720f, reading.readV, 60f)
    }

    @Test
    fun muchCloserInteriorObjectBeatsFartherMiddleBump() {
        // 500 mm wall + mild bump in the middle (v ≈ 720, z = 380 mm, 2.63 D) + genuinely much
        // closer foreground object off-middle but NOT at the far edge (v ≈ 360, edgeFrac = 0.50,
        // z = 200 mm, 5.00 D — 180 mm / +2.37 D closer!). The much closer interior object must win.
        val wallN = 120
        val midN = 14
        val nearN = 14
        val n = wallN + midN + nearN
        val pts = FloatArray(n * 3)
        for (i in 0 until wallN) {
            val v = 120.0 + (i / (wallN - 1.0)) * 1200.0
            val y = (v - cy) * 500.0 / fy
            putLaserPoint(pts, i, yMm = y, zMm = 500.0)
        }
        for (i in 0 until midN) {
            val v = 685.0 + (i / (midN - 1.0)) * 70.0 // center (edgeFrac ~ 0.02)
            val y = (v - cy) * 380.0 / fy
            putLaserPoint(pts, wallN + i, yMm = y, zMm = 380.0)
        }
        for (i in 0 until nearN) {
            val v = 330.0 + (i / (nearN - 1.0)) * 60.0 // interior off-middle (edgeFrac = 0.50)
            val y = (v - cy) * 200.0 / fy
            putLaserPoint(pts, wallN + midN + i, yMm = y, zMm = 200.0)
        }

        val reading = LaserAfSpotTracker.detectObjectBreak(pts, n, fx, fy, cx, cy, w, h)
        assertNotNull(reading)
        reading!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, reading.mode)
        assertEquals(0.200f, reading.distanceM, 0.015f)
        assertEquals(360f, reading.readV, 60f)
    }

    @Test
    fun defaultFarJumpHoldsForTwoFullSecondsForBothFlatAndObjectTargets() {
        val tracker = LaserAfSpotTracker()
        val nearObj = LaserAfSpotTracker.SpotReading(
            diopters = 4.0f, distanceM = 0.25f, pointCount = 16,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val farFlat = LaserAfSpotTracker.SpotReading(
            diopters = 3.33f, distanceM = 0.30f, pointCount = 80,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.FLAT_LINE,
        )
        val farObj = LaserAfSpotTracker.SpotReading(
            diopters = 2.5f, distanceM = 0.40f, pointCount = 14,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )

        // Lock onto 25 cm object.
        assertEquals(4.0f, tracker.update(nearObj, nowMs = 1000L), 0.01f)

        // Slip off onto 30 cm desk (-0.67 D): must stay locked at 25 cm for the full 2000 ms!
        assertEquals(4.0f, tracker.update(farFlat, nowMs = 1050L), 0.01f)
        assertTrue(tracker.hudState.holdingJump)
        assertEquals(4.0f, tracker.update(farFlat, nowMs = 2950L), 0.01f) // +1900 ms < 2000 ms
        assertTrue(tracker.hudState.holdingJump)

        // Return to 25 cm object at +1950 ms -> cancels cleanly, focus never moved!
        assertEquals(4.0f, tracker.update(nearObj, nowMs = 3000L), 0.01f)
        assertFalse(tracker.hudState.holdingJump)

        // Jump farther onto a 40 cm background object: also holds full 2000 ms, then glides after 2000 ms.
        assertEquals(4.0f, tracker.update(farObj, nowMs = 4000L), 0.01f)
        assertEquals(4.0f, tracker.update(farObj, nowMs = 5950L), 0.01f) // +1950 ms < 2000 ms
        assertTrue(tracker.hudState.holdingJump)
        val moved = tracker.update(farObj, nowMs = 6050L) // +2050 ms >= 2000 ms
        assertFalse(tracker.hudState.holdingJump)
        assertTrue("Expected smooth glide farther after 2.0 s hold, got $moved", moved in 3.2f..3.9f)
    }

    @Test
    fun reportsLaserLossDurationAndClampedRangeExplicitly() {
        val tracker = LaserAfSpotTracker()
        // Never seen laser yet -> laserLostMs is MAX_VALUE and hasFocus is false.
        assertTrue(tracker.update(null, nowMs = 1000L).isNaN())
        assertFalse(tracker.hudState.hasFocus)
        assertFalse(tracker.hudState.hasLaser)
        assertEquals(Long.MAX_VALUE, tracker.hudState.laserLostMs)

        // Laser reading outside calibrated K(D) clamp -> flagged explicitly as clampedRange.
        val tooClose = LaserAfSpotTracker.SpotReading(
            diopters = 7.0f, distanceM = 0.143f, pointCount = 18,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val clampedD = tracker.update(tooClose, nowMs = 2000L) { it.coerceIn(1.5, 5.5) }
        assertEquals(5.5f, clampedD, 0.01f)
        assertTrue(tracker.hudState.clampedRange)
        assertEquals(14, tracker.hudState.rawCm)
        assertEquals(18, tracker.hudState.focusCm)
        assertEquals(0L, tracker.hudState.laserLostMs)

        // Drop laser for 1600 ms -> laserLostMs crosses LASER_LOST_WARN_MS so UI alerts user.
        tracker.update(null, nowMs = 3600L)
        assertFalse(tracker.hudState.hasLaser)
        assertTrue(tracker.hudState.laserLostMs >= LaserAfSpotTracker.LASER_LOST_WARN_MS)
    }

    @Test
    fun scanningFarJumpHoldsForFiveFullSecondsBeforeSwitchingToDistantPoint() {
        val tracker = LaserAfSpotTracker()
        val nearObj = LaserAfSpotTracker.SpotReading(
            diopters = 4.0f, distanceM = 0.25f, pointCount = 16,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val farFlat = LaserAfSpotTracker.SpotReading(
            diopters = 2.0f, distanceM = 0.50f, pointCount = 80,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.FLAT_LINE,
        )
        val farObj = LaserAfSpotTracker.SpotReading(
            diopters = 2.5f, distanceM = 0.40f, pointCount = 14,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )

        // Lock onto 25 cm cube during active scan.
        assertEquals(4.0f, tracker.update(nearObj, nowMs = 1000L, scanning = true), 0.01f)

        // Slip off onto distant 50 cm background: must stay locked past 2 s and up to 4.9 s!
        assertEquals(4.0f, tracker.update(farFlat, nowMs = 1050L, scanning = true), 0.01f)
        assertTrue(tracker.hudState.holdingJump)
        assertEquals(4.0f, tracker.update(farFlat, nowMs = 3500L, scanning = true), 0.01f) // +2450 ms < 5000 ms
        assertTrue(tracker.hudState.holdingJump)
        assertEquals(4.0f, tracker.update(farFlat, nowMs = 5950L, scanning = true), 0.01f) // +4900 ms < 5000 ms
        assertTrue(tracker.hudState.holdingJump)

        // Return to cube at +4950 ms -> jump cancelled cleanly, focus never left 25 cm!
        assertEquals(4.0f, tracker.update(nearObj, nowMs = 6000L, scanning = true), 0.01f)
        assertFalse(tracker.hudState.holdingJump)

        // Jump farther onto distant 40 cm object during scan: also holds full 5000 ms, then glides.
        assertEquals(4.0f, tracker.update(farObj, nowMs = 7000L, scanning = true), 0.01f)
        assertEquals(4.0f, tracker.update(farObj, nowMs = 11950L, scanning = true), 0.01f) // +4950 ms < 5000 ms
        assertTrue(tracker.hudState.holdingJump)
        val moved = tracker.update(farObj, nowMs = 12050L, scanning = true) // +5050 ms >= 5000 ms
        assertFalse(tracker.hudState.holdingJump)
        assertTrue("Expected smooth glide farther after 5.0 s scanning hold, got $moved", moved in 3.2f..3.9f)
    }
}
