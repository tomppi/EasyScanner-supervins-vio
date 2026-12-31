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
            diopters = 2.5f, distanceM = 0.40f, pointCount = 80,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.FLAT_LINE,
        )
        val farObj = LaserAfSpotTracker.SpotReading(
            diopters = 2.5f, distanceM = 0.40f, pointCount = 14,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )

        // Lock onto 25 cm object.
        assertEquals(4.0f, tracker.update(nearObj, nowMs = 1000L), 0.01f)

        // Slip off onto 40 cm desk (-1.5 D): holds for the full 2000 ms!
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
    fun scanningOutrightRejectsBigFarAndNearJumpsAndTracksBriskMotionResponsively() {
        val tracker = LaserAfSpotTracker()
        val obj33cm = LaserAfSpotTracker.SpotReading(
            diopters = 3.0f, distanceM = 0.333f, pointCount = 16,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val farWall55cm = LaserAfSpotTracker.SpotReading(
            diopters = 1.82f, distanceM = 0.55f, pointCount = 80,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.FLAT_LINE,
        )
        val nearEdge22cm = LaserAfSpotTracker.SpotReading(
            diopters = 4.55f, distanceM = 0.22f, pointCount = 14,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val normalStep28cm = LaserAfSpotTracker.SpotReading(
            diopters = 3.55f, distanceM = 0.282f, pointCount = 14,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )

        // Lock onto 33 cm object during active scan.
        assertEquals(3.0f, tracker.update(obj33cm, nowMs = 1000L, scanning = true), 0.01f)

        // Big far jump onto 55 cm wall (-1.18 D) MUST BE OUTRIGHT REJECTED even after 30 full seconds!
        assertEquals(3.0f, tracker.update(farWall55cm, nowMs = 1050L, scanning = true), 0.01f)
        assertTrue(tracker.hudState.holdingJump)
        assertTrue(tracker.hudState.rejectedJump)
        assertEquals(3.0f, tracker.update(farWall55cm, nowMs = 10_000L, scanning = true), 0.01f)
        assertEquals(3.0f, tracker.update(farWall55cm, nowMs = 31_000L, scanning = true), 0.01f)
        assertTrue(tracker.hudState.rejectedJump)

        // Big near jump onto 22 cm foreground reflection (+1.55 D) MUST ALSO BE OUTRIGHT REJECTED!
        assertEquals(3.0f, tracker.update(nearEdge22cm, nowMs = 31_050L, scanning = true), 0.01f)
        assertTrue(tracker.hudState.rejectedJump)
        assertEquals(3.0f, tracker.update(nearEdge22cm, nowMs = 45_000L, scanning = true), 0.01f)
        assertTrue(tracker.hudState.rejectedJump)

        // Normal 0.55 D step across an object feature (33 cm -> 28 cm) is NOT rejected and tracks briskly!
        val stepped = tracker.update(normalStep28cm, nowMs = 45_550L, scanning = true)
        assertFalse(tracker.hudState.rejectedJump)
        assertTrue("Expected responsive tracking toward 3.55 D, got $stepped", stepped > 3.05f)

        // Brisk continuous hand movement (0.06 D per 33 ms -> ~1.8 D/s) tracks cleanly without rejecting or warning.
        var t = 46_200L
        var d = tracker.update(obj33cm, nowMs = t, scanning = true)
        for (step in 1..20) {
            t += 33L
            val target = 3.0f + step * 0.06f // smoothly leaning in 33 cm -> 23.8 cm over 0.66 s (~1.8 D/s)
            d = tracker.update(
                LaserAfSpotTracker.SpotReading(target, 1f / target, 20, 960f, 720f),
                nowMs = t,
                scanning = true,
            )
            assertFalse("Brisk normal hand approach must track without rejecting", tracker.hudState.rejectedJump)
            assertFalse("Normal ~1.8 D/s motion should not trigger slow-down warning", tracker.hudState.focusTooFast)
        }
        assertTrue("Expected responsive tracking toward ~4.0..4.2 D, got $d", d in 3.95f..4.20f)

        // Very rapid continuous distance sweep (~6.0 D/s) still triggers the capture "Slow down" indicator!
        var fastTriggered = false
        val fastBase = d
        for (step in 1..10) {
            t += 33L
            val target = (fastBase + step * 0.20f).coerceAtMost(7.0f)
            d = tracker.update(
                LaserAfSpotTracker.SpotReading(target, 1f / target, 20, 960f, 720f),
                nowMs = t,
                scanning = true,
            )
            if (tracker.hudState.focusTooFast) fastTriggered = true
        }
        assertTrue("Very rapid focus sweep during capture must trigger focusTooFast indicator", fastTriggered)
    }

    @Test
    fun appliesCalibratedPdafFocusDistanceMapWithoutFalseClampOrCmDistortion() {
        val tracker = LaserAfSpotTracker().apply {
            focusDistanceMap = FocusIntrinsicsModel.FocusDistanceMap(
                gain = 1.05,
                offsetD = 0.45,
                dTrueMin = 1.8,
                dTrueMax = 5.0,
                sampleCount = 24,
                binCount = 4,
                madD = 0.03,
                maxErrD = 0.05,
            )
        }
        // True object at 28.0 cm -> 3.571 D true -> calibrated D_cmd = 1.05 * 3.571 + 0.45 = 4.20 D!
        val reading = LaserAfSpotTracker.SpotReading(
            diopters = (1.0 / 0.28).toFloat(),
            distanceM = 0.28f,
            pointCount = 24,
            readU = 960f,
            readV = 720f,
            mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
        )
        val cmdD = tracker.update(reading, nowMs = 1000L) { d -> d.coerceIn(1.05, 5.85) }
        assertEquals(4.20f, cmdD, 0.02f)
        assertFalse("Calibrated PDAF offset must NOT trigger false clampedRange warning", tracker.hudState.clampedRange)
        assertEquals("HUD focusCm must stay in true metric cm (28 cm)", 28, tracker.hudState.focusCm)
        assertEquals(28, tracker.hudState.rawCm)
    }

    @Test
    fun reanchoredBoxTableAfCancelsVerticalVioDriftAndLocksObject() {
        // Pre-scan table at world z = 0.0 m; camera sits at world (0, 0, +0.30 m) looking down -Z:
        // R_cw maps world +Z -> cam -Z, world +Y -> cam +Y, world +X -> cam -X (det = +1).
        val pose = RigidPose(
            r = doubleArrayOf(
                -1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, -1.0,
            ),
            t = doubleArrayOf(0.0, 0.0, 0.30),
        )
        val table = PreScanTableSurface(nx = 0.0, ny = 0.0, nz = 1.0, d = 0.0)
        val box = TargetTracker3D.Anchor(
            wx = 0.0, wy = 0.0, wz = 0.05,
            halfX = 0.08, halfY = 0.08, halfZ = 0.06,
            isLaserTarget = true,
        )

        // Frame 1: Empty table drifted +5.5 mm vertically in live VIO (world z = +0.0055 m -> cam z = 294.5 mm).
        // Without per-frame re-anchoring, +5.5 mm > 4.5 mm would falsely trigger a table lock!
        // With per-frame re-anchoring, hFloor ≈ +5.5 mm -> hLocal ≈ 0 mm -> returns null cleanly!
        val driftTblPts = FloatArray(80 * 3)
        for (i in 0 until 80) {
            val yMm = -100.0 + 200.0 * (i / 79.0)
            putLaserPoint(driftTblPts, i, yMm = yMm, zMm = 294.5)
        }
        val emptyRes = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = driftTblPts, pointCount = 80,
            fx = fx, fy = fy, cx = cx, cy = cy, frameW = w, frameH = h,
            worldPose = pose, scanBox = box, preScanTable = table,
        )
        assertEquals("Drifted bare table must be rejected (null -> VIO hold)", null, emptyRes)

        // Frame 2: Same +5.5 mm drifted table PLUS a 35 mm tall object in center of box (world z = 0.0405 m -> cam z = 259.5 mm).
        val mixPts = FloatArray(96 * 3)
        for (i in 0 until 80) {
            val yMm = -100.0 + 200.0 * (i / 79.0)
            val onObj = yMm in -18.0..18.0
            putLaserPoint(mixPts, i, yMm = yMm, zMm = if (onObj) 259.5 else 294.5)
        }
        for (i in 80 until 96) {
            val yMm = -15.0 + (i - 80) * 2.0
            putLaserPoint(mixPts, i, yMm = yMm, zMm = 259.5)
        }
        val objRes = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = mixPts, pointCount = 96,
            fx = fx, fy = fy, cx = cx, cy = cy, frameW = w, frameH = h,
            worldPose = pose, scanBox = box, preScanTable = table,
        )
        assertNotNull("Expected object lock inside box above re-anchored table", objRes)
        objRes!!
        assertEquals(LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, objRes.mode)
        assertEquals("BOX+TBL", objRes.sourceTag)
        assertEquals(0.2595f, objRes.distanceM, 0.008f)
        assertTrue("Expected finite 3D world anchor for VIO hold", objRes.worldZ.isFinite())

        // Frame 3: Mirrors Fold5 20261230-191211 Episode 1 (fr 678..685):
        // Bare desk with BOTH -7.0 mm vertical VIO drift AND 1.8 deg pitch tilt across 270 mm desk
        // (~8.5 mm linear ramp, so upper half of bare desk sits > 5 mm above scalar 35th-pct floor!).
        // Linear table-tilt baseline MUST cancel the tilt and return null (NEVER lock onto desk!)
        // both WITH a 3D scan box and in box-free pre-scan table mode.
        val tiltedBareDesk = FloatArray(120 * 3)
        for (i in 0 until 120) {
            val yMm = -135.0 + 270.0 * (i / 119.0)
            // World z = -7.0 mm + 0.032 * yMm (~1.8 deg tilt -> -11.3 mm .. -2.7 mm; 8.6 mm ramp!)
            val wzMm = -7.0 + 0.032 * yMm
            putLaserPoint(tiltedBareDesk, i, yMm = yMm, zMm = 300.0 - wzMm)
        }
        val tiltedBoxRes = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = tiltedBareDesk, pointCount = 120,
            fx = fx, fy = fy, cx = cx, cy = cy, frameW = w, frameH = h,
            worldPose = pose, scanBox = box, preScanTable = table,
        )
        assertEquals("Tilted bare desk inside box MUST be rejected (null -> VIO hold)", null, tiltedBoxRes)

        val tiltedBoxFreeRes = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = tiltedBareDesk, pointCount = 120,
            fx = fx, fy = fy, cx = cx, cy = cy, frameW = w, frameH = h,
            worldPose = pose, scanBox = null, preScanTable = table,
        )
        assertEquals("Tilted bare desk in box-free pre-scan mode MUST also be rejected", null, tiltedBoxFreeRes)

        // Frame 4: Same -7 mm + 1.8 deg tilted desk WITH a 45 mm cube in the middle -> locks cleanly!
        val tiltedWithCube = FloatArray(120 * 3)
        for (i in 0 until 120) {
            val yMm = -135.0 + 270.0 * (i / 119.0)
            val onCube = yMm in -22.0..22.0
            val wzMm = -7.0 + 0.032 * yMm + (if (onCube) 45.0 else 0.0)
            putLaserPoint(tiltedWithCube, i, yMm = yMm, zMm = 300.0 - wzMm)
        }
        val cubeRes = LaserAfSpotTracker.detectObjectBreak(
            laserCamMm = tiltedWithCube, pointCount = 120,
            fx = fx, fy = fy, cx = cx, cy = cy, frameW = w, frameH = h,
            worldPose = pose, scanBox = null, preScanTable = table,
        )
        assertNotNull("Expected cube lock above tilted pre-scan table even without 3D box", cubeRes)
        cubeRes!!
        assertEquals("TBL", cubeRes.sourceTag)
        assertEquals(0.262f, cubeRes.distanceM, 0.010f)
    }

    @Test
    fun immovableBoxFreeLearnsVerticalWallPlaneAndDetectsThinFlangeAndConcaveGroove() {
        // 1. Online background-plane learner on a VERTICAL wall (world x = 0.35 m, nz = 0 — NOT horizontal!).
        val learner = LaserAfSpotTracker.OnlineWorldPlaneLearner()
        val wx = DoubleArray(240)
        val wy = DoubleArray(240)
        val wz = DoubleArray(240)
        for (i in 0 until 240) {
            wx[i] = 0.35 + ((i % 5) - 2) * 0.0003
            wy[i] = -0.15 + (i / 239.0) * 0.30
            wz[i] = -0.10 + ((i * 7) % 20) * 0.01
        }
        learner.feedWorldPointsDirect(wx, wy, wz, 240)
        val pl = learner.plane
        assertNotNull("Expected learned vertical wall plane", pl)
        pl!!
        assertTrue("Expected wall normal aligned with world X (|nx| > 0.99), got nx=${pl.nx}", kotlin.math.abs(pl.nx) > 0.99)

        // 2. Thin 5 mm flange protruding off a flat 300 mm wall (previously missed by 6.5 mm threshold!).
        val flangePts = FloatArray(120 * 3)
        for (i in 0 until 120) {
            val y = -120.0 + 240.0 * (i / 119.0)
            val z = if (y in -12.0..12.0) 294.5 else 300.0 // 5.5 mm thin flange!
            putLaserPoint(flangePts, i, yMm = y, zMm = z)
        }
        val flangeRes = LaserAfSpotTracker.detectObjectBreak(flangePts, 120, fx, fy, cx, cy, w, h)
        assertNotNull(flangeRes)
        assertEquals("Thin 5.5 mm flange must be detected as OBJECT_BREAK", LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, flangeRes!!.mode)
        assertEquals(0.2945f, flangeRes.distanceM, 0.006f)

        // 3. Bracketed 12 mm concave groove recessed into a flat 300 mm wall (wall on BOTH sides!).
        val groovePts = FloatArray(120 * 3)
        for (i in 0 until 120) {
            val y = -120.0 + 240.0 * (i / 119.0)
            val z = if (y in -10.0..10.0) 312.0 else 300.0 // 12 mm recessed groove!
            putLaserPoint(groovePts, i, yMm = y, zMm = z)
        }
        val grooveRes = LaserAfSpotTracker.detectObjectBreak(groovePts, 120, fx, fy, cx, cy, w, h)
        assertNotNull(grooveRes)
        assertEquals("Bracketed 12 mm concave groove must be detected as OBJECT_BREAK", LaserAfSpotTracker.DetectionMode.OBJECT_BREAK, grooveRes!!.mode)
        assertEquals("CONCAVE", grooveRes.sourceTag)
        assertEquals(0.312f, grooveRes.distanceM, 0.006f)
    }

    @Test
    fun scanningAsymmetricFlatHoldTracksVioWorldPointAndRecoversSustainedNearBreak() {
        val tracker = LaserAfSpotTracker()
        // Camera at origin looking +Z (identity R_cw, t = 0); object sits at world (0, 0, 0.25 m) -> 4.0 D.
        val pose25 = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, 0.0),
        )
        val obj25 = LaserAfSpotTracker.SpotReading(
            diopters = 4.0f, distanceM = 0.25f, pointCount = 20,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
            worldX = 0.0, worldY = 0.0, worldZ = 0.25,
        )
        assertEquals(4.0f, tracker.update(obj25, nowMs = 1000L, scanning = true, worldPose = pose25), 0.01f)

        // Slip onto FLAT_LINE table 0.55 D behind (3.45 D / 29 cm) — smaller than 0.90 D jump threshold!
        // Asymmetric gate MUST hold 4.0 D instead of letting the table pull focus back!
        val flat29 = LaserAfSpotTracker.SpotReading(
            diopters = 3.45f, distanceM = 0.29f, pointCount = 60,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.FLAT_LINE,
        )
        val heldD = tracker.update(flat29, nowMs = 1033L, scanning = true, worldPose = pose25)
        assertEquals("0.55 D behind FLAT_LINE must NOT pull focus off object", 4.0f, heldD, 0.02f)
        assertTrue(tracker.hudState.holdingJump)
        assertTrue(tracker.hudState.vioHolding)

        // Now move camera 5 cm closer to the object (world z_cam = 0.20 m -> 5.0 D) while laser is off-object (null):
        // VIO world-point hold must smoothly glide focus toward 5.0 D!
        val pose20 = RigidPose(
            r = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
            t = doubleArrayOf(0.0, 0.0, -0.05),
        )
        var d = heldD
        var t = 1033L
        for (step in 1..15) {
            t += 33L
            d = tracker.update(null, nowMs = t, scanning = true, worldPose = pose20)
        }
        assertTrue("Expected VIO world-point hold to glide toward ~5.0 D, got $d", d in 4.60f..5.05f)
        assertTrue(tracker.hudState.vioHolding)

        // Sustained closer OBJECT_BREAK (+1.5 D jump): frames 1..3 rejected, frame 4 smoothly recovers!
        val closerObj = LaserAfSpotTracker.SpotReading(
            diopters = 6.5f, distanceM = 1f / 6.5f, pointCount = 24,
            readU = 960f, readV = 720f, mode = LaserAfSpotTracker.DetectionMode.OBJECT_BREAK,
            worldX = 0.0, worldY = 0.0, worldZ = 0.20,
        )
        val beforeNear = d
        for (k in 1..3) {
            t += 33L
            val r = tracker.update(closerObj, nowMs = t, scanning = true, worldPose = pose20)
            assertEquals("Frames 1..3 of big near jump must still reject glitches", beforeNear, r, 0.01f)
            assertTrue(tracker.hudState.rejectedJump)
        }
        t += 33L
        val recovered = tracker.update(closerObj, nowMs = t, scanning = true, worldPose = pose20)
        assertFalse("4th consecutive tight OBJECT_BREAK frame must recover smoothly", tracker.hudState.rejectedJump)
        assertTrue("Expected smooth forward glide above $beforeNear, got $recovered", recovered > beforeNear + 0.08f)
    }
}
