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

    /** Paints a saturated white-hot laser core (Y≈254) flanked by +-2 px red or green color halos. */
    private fun paintWhiteHotLaserDot(
        uw: StereoLaserTriangulator.UwYuvFrame,
        cx: Double,
        cy: Double,
        isGreen: Boolean,
        haloAsymmetry: Double = 1.0,
    ) {
        val x0 = (cx.roundToInt() - 5).coerceAtLeast(0)
        val x1 = (cx.roundToInt() + 5).coerceAtMost(uw.width - 1)
        val y0 = (cy.roundToInt() - 2).coerceAtLeast(0)
        val y1 = (cy.roundToInt() + 2).coerceAtMost(uw.height - 1)
        fun rgbAt(dx: Double, dy: Double): IntArray {
            val adx = abs(dx)
            val yAtten = exp(-(dy * dy) / 2.2)
            if (yAtten < 0.15) return intArrayOf(25, 25, 25)
            // White-hot saturated core across |dx| <= 1.25 px, flanked by saturated color halos at 1.25..3.2 px.
            return when {
                adx <= 1.25 -> {
                    val coreY = (25 + 229.0 * yAtten).roundToInt().coerceIn(0, 255)
                    if (isGreen) intArrayOf((coreY - 3).coerceAtLeast(0), coreY, (coreY - 3).coerceAtLeast(0))
                    else intArrayOf(coreY, (coreY - 3).coerceAtLeast(0), (coreY - 3).coerceAtLeast(0))
                }
                adx <= 3.5 -> {
                    val hd = (adx - 2.0) / 0.85
                    val asym = if (dx < 0) 1.0 else haloAsymmetry
                    val k = exp(-0.5 * hd * hd) * yAtten * asym
                    if (isGreen) {
                        intArrayOf(25, (25 + 230 * k).roundToInt().coerceIn(0, 255), 30)
                    } else {
                        intArrayOf((25 + 230 * k).roundToInt().coerceIn(0, 255), 25, 30)
                    }
                }
                else -> intArrayOf(25, 25, 25)
            }
        }
        for (yy in y0..y1) {
            for (xx in x0..x1) {
                val rgb = rgbAt(xx - cx, yy - cy)
                val yVal = (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]).roundToInt().coerceIn(0, 255)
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
                val rgb = rgbAt((ux * 2 + 0.5) - cx, (uy * 2 + 0.5) - cy)
                val uVal = (-0.168736 * rgb[0] - 0.331264 * rgb[1] + 0.5 * rgb[2] + 128.0).roundToInt().coerceIn(0, 255)
                val vVal = (0.5 * rgb[0] - 0.418688 * rgb[1] - 0.081312 * rgb[2] + 128.0).roundToInt().coerceIn(0, 255)
                val uvi = uy * uw.uvStride + ux * uw.uvPixelStride
                val prevMag = abs((uw.u[uvi].toInt() and 0xff) - 128) + abs((uw.v[uvi].toInt() and 0xff) - 128)
                val newMag = abs(uVal - 128) + abs(vVal - 128)
                if (newMag > prevMag) {
                    uw.u[uvi] = uVal.toByte()
                    uw.v[uvi] = vVal.toByte()
                }
            }
        }
    }

    @Test
    fun whiteHotRedAndGreenCoresCenterOnTrueAxisNotSideHalos() {
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 648.0, fy = 648.0, cx = 480.0, cy = 360.0,
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 378.9, fy = 378.4, cx = 470.0, cy = 353.0,
        )
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val n = 36
        val trueZMm = 350.0
        for (isGreen in listOf(false, true)) {
            val uw = makeDarkUwYuv(960, 720)
            val widePx = FloatArray(n * 2)
            val projUw = DoubleArray(2)
            for (i in 0 until n) {
                val xM = 0.01
                val yM = -0.055 + i * 0.003
                val zM = trueZMm / 1000.0
                widePx[i * 2] = (wideCam.fx * (xM / zM) + wideCam.cx).toFloat()
                widePx[i * 2 + 1] = (wideCam.fy * (yM / zM) + wideCam.cy).toFloat()
                assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(xM / zM, yM / zM, zM, tUwFromWide, uwCam, projUw))
                paintWhiteHotLaserDot(uw, projUw[0], projUw[1], isGreen = isGreen, haloAsymmetry = 0.85)
            }
            val color = if (isGreen) "green" else "red"
            val res = StereoLaserTriangulator.triangulate(
                widePx = widePx, wideOffset = 0, wideCount = n,
                wideCam = wideCam, uw = uw, uwCam = uwCam,
                tUwFromWide = tUwFromWide, laserColor = color,
                zMinMm = 200.0, zMaxMm = 550.0,
            )
            assertTrue("expected >= 25 triangulated points for white-hot $color core, got ${res.pointCount}", res.pointCount >= 25)
            val zs = DoubleArray(res.pointCount) { res.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
            val medZ = zs[zs.size / 2]
            // Locking onto a +-2 px side halo would shift Z by ~35-43 mm; true white-hot core centering stays < 4 mm.
            assertEquals("white-hot $color core must center on true 350 mm axis (not +-2 px halo)", trueZMm, medZ, 4.0)
        }
    }

    @Test
    fun differentialRollingShutterRemovesPanDepthWarpUnderNarrowedZBounds() {
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 648.0, fy = 648.0, cx = 480.0, cy = 360.0,
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 378.9, fy = 378.4, cx = 470.0, cy = 353.0,
        )
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        // Brisk 1.2 rad/s yaw pan with 15 ms rolling shutter on both cameras.
        // Near the bottom of Wide (v_w ≈ 670/720), Wide sees the point later than UW (v_uw ≈ 535/720),
        // creating ~2.8 ms differential skew = ~1.3 px epipolar shift (~28 mm Z warp if uncompensated!).
        val wideSkewSec = 0.015
        val uwSkewSec = 0.015
        val omegaWide = doubleArrayOf(0.0, 1.2, 0.0)
        val velWide = doubleArrayOf(0.0, 0.0, 0.0)
        val trueZMm = 350.0
        val uw = makeDarkUwYuv(960, 720)
        val n = 20
        val widePx = FloatArray(n * 2)
        val projUw = DoubleArray(2)

        for (i in 0 until n) {
            val xM = 0.005
            // Bottom edge of Wide frame (v_w ≈ 620..680 px) where differential RS skew is strongest.
            val vW = 610.0 + i * 3.5
            val yM = ((vW - wideCam.cy) / wideCam.fy) * (trueZMm / 1000.0)
            val zM = trueZMm / 1000.0
            val uW = wideCam.fx * (xM / zM) + wideCam.cx
            widePx[i * 2] = uW.toFloat()
            widePx[i * 2 + 1] = vW.toFloat()

            // Forward-simulate exact per-row differential RS observation in UW.
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(xM / zM, yM / zM, zM, tUwFromWide, uwCam, projUw))
            val dtRow = (projUw[1] / uw.height.toDouble() - 0.5) * uwSkewSec -
                (vW / wideCam.height.toDouble() - 0.5) * wideSkewSec
            val tRow = StereoLaserTriangulator.compensateSyncTransform(tUwFromWide, dtRow, omegaWide, velWide)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(xM / zM, yM / zM, zM, tRow, uwCam, projUw))
            paintRedLaserDot(uw, projUw[0], projUw[1])
        }

        val uncomp = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "red",
            omegaWide = omegaWide, velWide = velWide,
            zMinMm = 220.0, zMaxMm = 500.0,
        )
        val comp = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "red",
            omegaWide = omegaWide, velWide = velWide,
            zMinMm = 220.0, zMaxMm = 500.0,
            wideSkewSec = wideSkewSec, uwSkewSec = uwSkewSec,
        )
        assertTrue("expected >= 14 compensated points, got ${comp.pointCount}", comp.pointCount >= 14)
        val compZs = DoubleArray(comp.pointCount) { comp.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
        val compMedZ = compZs[compZs.size / 2]
        assertEquals("differential RS should recover exact 350 mm depth", trueZMm, compMedZ, 4.0)

        if (uncomp.pointCount >= 10) {
            val uncompZs = DoubleArray(uncomp.pointCount) { uncomp.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
            val uncompErr = abs(uncompZs[uncompZs.size / 2] - trueZMm)
            val compErr = abs(compMedZ - trueZMm)
            assertTrue("differential RS ($compErr mm) should beat uncompensated ($uncompErr mm)", compErr + 10.0 < uncompErr)
        }
    }

    @Test
    fun findNearestPlaneZAppliesBrownConradyDistortionAtFrameEdge() {
        // Strong barrel distortion k1 = -0.28 shifts edge pixels by >15 px vs pure pinhole.
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 960, height = 720,
            fx = 648.0, fy = 648.0, cx = 480.0, cy = 360.0,
            dist = doubleArrayOf(-0.28, 0.08, 0.001, -0.001, 0.0),
        )
        val xMm = 210.0
        val yMm = 150.0
        val zMm = 350.0
        val uv = DoubleArray(2)
        assertTrue(StereoLaserTriangulator.projectPointToCamPixel(xMm, yMm, zMm, wideCam, uv))
        // Confirm pinhole projection is far (>15 px) from distorted pixel so pure pinhole would fail the 4 px gate.
        val pinholeU = wideCam.fx * (xMm / zMm) + wideCam.cx
        val pinholeV = wideCam.fy * (yMm / zMm) + wideCam.cy
        assertTrue(abs(pinholeU - uv[0]) > 15.0 || abs(pinholeV - uv[1]) > 15.0)

        val planeCamMm = floatArrayOf(xMm.toFloat(), yMm.toFloat(), zMm.toFloat())
        val matchedZ = StereoLaserTriangulator.findNearestPlaneZ(
            uW = uv[0], vW = uv[1], wideCam = wideCam,
            planeCamMm = planeCamMm, planeCount = 1, hintIdx = -1,
        )
        assertEquals("distorted reprojection must match edge plane point", zMm, matchedZ, 1e-4)
    }
}
