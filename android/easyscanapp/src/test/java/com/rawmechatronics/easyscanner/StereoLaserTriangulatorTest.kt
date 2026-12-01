package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.roundToInt

class StereoLaserTriangulatorTest {

    private fun makeDarkUwYuv(w: Int, h: Int): StereoLaserTriangulator.UwYuvFrame {
        val y = ByteArray(w * h) { 25.toByte() }
        val u = ByteArray((w / 2) * (h / 2)) { 128.toByte() }
        val v = ByteArray((w / 2) * (h / 2)) { 128.toByte() }
        return StereoLaserTriangulator.UwYuvFrame(w, h, 1_000_000_000L, y, w, u, v, w / 2, 1)
    }

    /** Paints a narrow synthetic red laser ridge centered at sub-pixel (cx, cy) with physically accurate 4:2:0 chroma centers. */
    private fun paintRedLaserDot(uw: StereoLaserTriangulator.UwYuvFrame, cx: Double, cy: Double) {
        val x0 = (cx.roundToInt() - 4).coerceAtLeast(0)
        val x1 = (cx.roundToInt() + 4).coerceAtMost(uw.width - 1)
        val y0 = (cy.roundToInt() - 2).coerceAtLeast(0)
        val y1 = (cy.roundToInt() + 2).coerceAtMost(uw.height - 1)
        for (yy in y0..y1) {
            for (xx in x0..x1) {
                val dx = xx - cx
                val dy = yy - cy
                val g = exp(-(dx * dx) / 1.4 - (dy * dy) / 2.0)
                if (g < 0.05) continue
                val yVal = (25 + (150 * g).roundToInt()).coerceIn(0, 255)
                val yi = yy * uw.yStride + xx
                if ((uw.y[yi].toInt() and 0xff) < yVal) uw.y[yi] = yVal.toByte()
            }
        }
        val cx0 = ((x0 ushr 1) - 1).coerceAtLeast(0)
        val cx1 = ((x1 ushr 1) + 1).coerceAtMost((uw.width ushr 1) - 1)
        val cy0 = ((y0 ushr 1) - 1).coerceAtLeast(0)
        val cy1 = ((y1 ushr 1) + 1).coerceAtMost((uw.height ushr 1) - 1)
        for (uy in cy0..cy1) {
            for (ux in cx0..cx1) {
                val dx = (ux * 2 + 0.5) - cx
                val dy = (uy * 2 + 0.5) - cy
                val g = exp(-(dx * dx) / 1.4 - (dy * dy) / 2.0)
                if (g < 0.05) continue
                val crVal = (128 + (115 * g).roundToInt()).coerceIn(0, 255)
                val cbVal = (128 - (45 * g).roundToInt()).coerceIn(0, 255)
                val uvi = uy * uw.uvStride + ux * uw.uvPixelStride
                if ((uw.v[uvi].toInt() and 0xff) < crVal) {
                    uw.v[uvi] = crVal.toByte()
                    uw.u[uvi] = cbVal.toByte()
                }
            }
        }
    }

    @Test
    fun syntheticFold5StereoLaserRecoversSubMillimeterDepth() {
        // Fold5 scaled 960x720 Wide & Ultrawide models with 14.92 mm baseline along Wide -X.
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 648.0, fy = 648.0, cx = 480.0, cy = 360.0,
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 378.9, fy = 378.4, cx = 470.0, cy = 353.0,
        )
        // T_uw<-wide: UW sits at x_wide = -14.92 mm, so X_uw = X_wide + [0.01492, 0, 0]
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val uw = makeDarkUwYuv(960, 720)

        // Generate 40 synthetic 3D laser points on a vertical stripe at Z = 350 mm (0.35 m).
        val n = 40
        val trueZMm = 350.0
        val widePx = FloatArray(n * 2)
        val planeCamMm = FloatArray(n * 3)
        val projUw = DoubleArray(2)
        for (i in 0 until n) {
            val xM = 0.01
            val yM = -0.06 + i * 0.003
            val zM = trueZMm / 1000.0
            val uW = wideCam.fx * (xM / zM) + wideCam.cx
            val vW = wideCam.fy * (yM / zM) + wideCam.cy
            widePx[i * 2] = uW.toFloat()
            widePx[i * 2 + 1] = vW.toFloat()
            // Simulated laser plane offset by +2.0 mm to test plane cross-check delta!
            planeCamMm[i * 3] = (xM * 1000.0).toFloat()
            planeCamMm[i * 3 + 1] = (yM * 1000.0).toFloat()
            planeCamMm[i * 3 + 2] = (trueZMm - 2.0).toFloat()

            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(xM / zM, yM / zM, zM, tUwFromWide, uwCam, projUw))
            paintRedLaserDot(uw, projUw[0], projUw[1])
        }

        val res = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "red",
            planeLaserCamMm = planeCamMm, planeLaserCount = n,
        )
        assertTrue("expected >= 30 triangulated points, got ${res.pointCount}", res.pointCount >= 30)
        val zs = DoubleArray(res.pointCount) { res.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
        val medZ = zs[zs.size / 2]
        assertEquals("median stereo depth should match 350 mm within 3 mm", trueZMm, medZ, 3.0)
        // Cross-check against plane (which was 348 mm) should report ~ +2 mm delta.
        assertTrue(res.planeDeltaMedianMm.isFinite())
        assertEquals(2.0, res.planeDeltaMedianMm, 3.0)
    }

    @Test
    fun twoRayTriangulationIsExactOnNoiselessRays() {
        val out = DoubleArray(3)
        // True point P = (0.02, -0.01, 0.30) m
        val px = 0.02; val py = -0.01; val pz = 0.30
        val c2x = -0.01492; val c2y = 0.0; val c2z = 0.0
        val miss = StereoLaserTriangulator.triangulateTwoRays(
            px / pz, py / pz, 1.0,
            c2x, c2y, c2z,
            (px - c2x) / pz, (py - c2y) / pz, 1.0,
            out,
        )
        assertEquals(0.0, miss, 1e-12)
        assertEquals(px, out[0], 1e-12)
        assertEquals(py, out[1], 1e-12)
        assertEquals(pz, out[2], 1e-12)
    }

    @Test
    fun injectLaserCamReplacesExistingLayerAndUpdatesHeader() {
        val r = FrameResult()
        r.length = FrameResult.H.LEN
        val pts = floatArrayOf(10f, 20f, 350f, 11f, 21f, 351f)
        StereoLaserTriangulator.injectLaserCamIntoResult(r, pts, 2)
        assertEquals(2f, r[FrameResult.H.LASER_STATE], 1e-6f)
        assertEquals(2f, r[FrameResult.H.LASER_POINTS], 1e-6f)
        var found = 0
        r.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3) {
                found = count
                assertEquals(350f, r.data[offset + 2], 1e-6f)
                assertEquals(351f, r.data[offset + 5], 1e-6f)
            }
        }
        assertEquals(2, found)
    }
}
