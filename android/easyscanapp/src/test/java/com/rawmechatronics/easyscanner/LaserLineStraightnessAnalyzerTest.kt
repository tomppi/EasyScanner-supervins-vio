package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan
import kotlin.random.Random

class LaserLineStraightnessAnalyzerTest {

    private fun synthSensorLineFromScreen(
        fw: Float,
        fh: Float,
        rot: Int,
        n: Int,
        screenPt: (t: Double) -> Pair<Double, Double>,
    ): FloatArray {
        val out = FloatArray(n * 2)
        for (i in 0 until n) {
            val frac = if (n == 1) 0.5 else i.toDouble() / (n - 1).toDouble()
            val (sx, sy) = screenPt(frac)
            val (u, v) = when (((rot % 360) + 360) % 360) {
                90 -> sy to (fh - sx)
                180 -> (fw - sx) to (fh - sy)
                270 -> (fw - sy) to sx
                else -> sx to sy
            }
            out[i * 2] = u.toFloat()
            out[i * 2 + 1] = v.toFloat()
        }
        return out
    }

    @Test
    fun levelHorizontalLineOnFold5PortraitReportsStraightAndShortAxis() {
        // Fold5 1920x1440 sensor rotated 90 deg -> upright display is 1440w x 1920h.
        // Constant u = 960 across v = 120..1320 is a perfectly horizontal, dead-center line.
        val pts = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 400) { f ->
            val sx = 120.0 + f * 1200.0
            val sy = 960.0
            sx to sy
        }
        val r = LaserLineStraightnessAnalyzer.analyze(pts, 0, 400, 1920f, 1440f, sensorOrientationDeg = 90)
        assertNotNull(r)
        r!!
        assertTrue(r.valid)
        assertTrue(r.isScreenHorizontal)
        assertTrue("Fold5 portrait horizontal line must be sensor short axis (u≈const)", r.isSensorShortAxis)
        assertEquals(0.0, r.tiltDeg, 0.05)
        assertEquals(0.0, r.centerOffsetPct, 0.2)
        assertTrue("Expected rms < 0.05 px, got ${r.rmsPx}", r.rmsPx < 0.05)
        assertTrue("Expected bow < 0.05 px, got ${r.bowPx}", r.bowPx < 0.05)
        assertEquals(LaserLineStraightnessAnalyzer.Grade.STRAIGHT, r.grade)
    }

    @Test
    fun clockwiseAndCounterClockwiseTiltSignsMatchScreenForHorizontalAndVertical() {
        // 1. Horizontal line tilted +4.5 deg clockwise (slopes DOWN going left -> right on screen).
        val hCw = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 300) { f ->
            val dx = (f - 0.5) * 1100.0
            val sx = 720.0 + dx
            val sy = 960.0 + dx * tan(Math.toRadians(4.5))
            sx to sy
        }
        val rHCw = LaserLineStraightnessAnalyzer.analyze(hCw, 0, 300, 1920f, 1440f, 90)!!
        assertTrue(rHCw.isScreenHorizontal)
        assertEquals(+4.5, rHCw.tiltDeg, 0.1)
        assertEquals(LaserLineStraightnessAnalyzer.Grade.GOOD, rHCw.grade)

        // 2. Horizontal line tilted -8.0 deg counter-clockwise (slopes UP going left -> right).
        val hCcw = synthSensorLineFromScreen(1920f, 1440f, rot = 0, n = 300) { f ->
            val dx = (f - 0.5) * 1400.0
            val sx = 960.0 + dx
            val sy = 720.0 + dx * tan(Math.toRadians(-8.0))
            sx to sy
        }
        val rHCcw = LaserLineStraightnessAnalyzer.analyze(hCcw, 0, 300, 1920f, 1440f, 0)!!
        assertTrue(rHCcw.isScreenHorizontal)
        assertEquals(-8.0, rHCcw.tiltDeg, 0.1)
        assertEquals(LaserLineStraightnessAnalyzer.Grade.TILTED, rHCcw.grade)

        // 3. Vertical line tilted +14.0 deg clockwise (top-right to bottom-left: dx < 0 as sy increases).
        val vCw = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 300) { f ->
            val dy = (f - 0.5) * 1400.0
            val sy = 960.0 + dy
            val sx = 720.0 - dy * tan(Math.toRadians(14.0))
            sx to sy
        }
        val rVCw = LaserLineStraightnessAnalyzer.analyze(vCw, 0, 300, 1920f, 1440f, 90)!!
        assertFalse(rVCw.isScreenHorizontal)
        assertFalse("Fold5 portrait vertical line runs along long sensor axis", rVCw.isSensorShortAxis)
        assertEquals(+14.0, rVCw.tiltDeg, 0.1)
        assertEquals(LaserLineStraightnessAnalyzer.Grade.CROOKED, rVCw.grade)
    }

    @Test
    fun reportsCenterOffsetAndRejectsStrayOutliers() {
        // Horizontal line 20% ABOVE screen center (sy = 0.30 * 1920 = 576), with 10 stray outlier blobs.
        val pts = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 220) { f ->
            val sx = 180.0 + f * 1080.0
            val sy = 1920.0 * 0.30 + (f - 0.5) * 1080.0 * tan(Math.toRadians(1.2))
            sx to sy
        }
        // Corrupt 10 points far off-line (45 px away) to verify trimmed IRLS ignores them.
        for (k in 0 until 10) {
            pts[k * 2] += 45f
        }
        val r = LaserLineStraightnessAnalyzer.analyze(pts, 0, 220, 1920f, 1440f, 90)!!
        assertEquals(+1.2, r.tiltDeg, 0.15)
        assertEquals(-20.0, r.centerOffsetPct, 0.5)
        assertEquals(LaserLineStraightnessAnalyzer.Grade.STRAIGHT, r.grade)
    }

    @Test
    fun detectsOpticalBowWhileIgnoringRandomPixelNoise() {
        val rng = Random(2026)
        // Straight line with +-0.5 px random jitter -> tiny bow (< 0.4 px).
        val flatPts = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 300) { f ->
            val sx = 120.0 + f * 1200.0
            val sy = 960.0 + (rng.nextDouble() - 0.5) * 1.0
            sx to sy
        }
        val rFlat = LaserLineStraightnessAnalyzer.analyze(flatPts, 0, 300, 1920f, 1440f, 90)!!
        assertTrue("Expected flat bow < 0.4 px, got ${rFlat.bowPx}", rFlat.bowPx < 0.4)

        // Parabolic bowed laser fan with 6 px sagitta at midpoint.
        val bowedPts = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 300) { f ->
            val sx = 120.0 + f * 1200.0
            val uNorm = (f - 0.5) * 2.0 // -1..+1
            val bow = 6.0 * (1.0 - uNorm * uNorm)
            val sy = 960.0 + bow
            sx to sy
        }
        val rBow = LaserLineStraightnessAnalyzer.analyze(bowedPts, 0, 300, 1920f, 1440f, 90)!!
        assertTrue("Expected detected bow > 3.5 px, got ${rBow.bowPx}", rBow.bowPx > 3.5)
        assertEquals(0.0, rBow.tiltDeg, 0.15)
    }

    @Test
    fun trackerSmoothsJitterAndHoldsBrieflyBeforeClearing() {
        val tracker = LaserLineStraightnessTracker(alpha = 0.25, holdMs = 200L, resetGapMs = 400L)
        val p0 = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 200) { f ->
            val dx = (f - 0.5) * 1100.0
            (720.0 + dx) to (960.0 + dx * tan(Math.toRadians(4.0)))
        }
        val p1 = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 200) { f ->
            val dx = (f - 0.5) * 1100.0
            (720.0 + dx) to (960.0 + dx * tan(Math.toRadians(0.0)))
        }

        val r0 = tracker.update(p0, 0, 200, 1920f, 1440f, 90, nowMs = 1000L)!!
        assertEquals(4.0, r0.tiltDeg, 0.1)

        val r1 = tracker.update(p1, 0, 200, 1920f, 1440f, 90, nowMs = 1016L)!!
        // EMA: 0.75 * 4.0 + 0.25 * 0.0 = 3.0 deg
        assertEquals(3.0, r1.tiltDeg, 0.15)

        // Brief 100 ms dropout holds last reading.
        val rHold = tracker.update(null, 0, 0, 1920f, 1440f, 90, nowMs = 1116L)
        assertNotNull(rHold)
        assertEquals(3.0, rHold!!.tiltDeg, 0.15)

        // Sustained >200 ms dropout clears reading.
        val rGone = tracker.update(null, 0, 0, 1920f, 1440f, 90, nowMs = 1300L)
        assertNull(rGone)

        // Short span (< MIN_SPAN_FRAC) returns null.
        val tiny = synthSensorLineFromScreen(1920f, 1440f, rot = 90, n = 40) { f ->
            (700.0 + f * 60.0) to 960.0
        }
        assertNull(LaserLineStraightnessAnalyzer.analyze(tiny, 0, 40, 1920f, 1440f, 90))
    }
}
