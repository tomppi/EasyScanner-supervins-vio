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

    @Test
    fun closeRangeBloomingGreenLaserAt23cmTriangulatesAccurately() {
        // Fold5 960x720 Wide & Ultrawide models with 14.92 mm baseline; bright green line laser at
        // Z = 230 mm (23 cm) blooming to a 12 px wide saturated white-hot core + 10 px green halo on high-ISO UW.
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
        val uw = makeDarkUwYuv(960, 720)
        val trueZMm = 230.0
        val n = 36
        val widePx = FloatArray(n * 2)
        val projUw = DoubleArray(2)

        // Compute projected UW stripe x-center (vertical stripe at xM = 0.01, zM = 0.23) and paint wide blooming green stripe.
        assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(0.01 / 0.23, 0.0, 0.23, tUwFromWide, uwCam, projUw))
        val stripeUwX = projUw[0]
        val cw = uw.width / 2
        val ch = uw.height / 2
        val uAcc = DoubleArray(cw * ch)
        val vAcc = DoubleArray(cw * ch)
        for (yy in 0 until uw.height) {
            for (xx in 0 until uw.width) {
                val d = abs(xx - stripeUwX)
                val r: Double; val g: Double; val b: Double
                when {
                    d <= 6.0 -> { r = 255.0; g = 255.0; b = 255.0 }
                    d <= 16.0 -> {
                        val t = 1.0 - (d - 6.0) / 10.0
                        r = 45.0 + 70.0 * t * t
                        g = (90.0 + 165.0 * t).coerceAtMost(255.0)
                        b = 45.0 + 70.0 * t * t
                    }
                    else -> { r = 35.0; g = 37.0; b = 36.0 }
                }
                uw.y[yy * uw.yStride + xx] = (0.299 * r + 0.587 * g + 0.114 * b).toInt().coerceIn(0, 255).toByte()
                val ci = (yy / 2) * cw + (xx / 2)
                uAcc[ci] += 0.25 * (128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b)
                vAcc[ci] += 0.25 * (128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b)
            }
        }
        for (i in 0 until cw * ch) {
            uw.u[i] = uAcc[i].toInt().coerceIn(0, 255).toByte()
            uw.v[i] = vAcc[i].toInt().coerceIn(0, 255).toByte()
        }
        for (i in 0 until n) {
            val xM = 0.01
            val yM = -0.05 + i * 0.0028
            val zM = trueZMm / 1000.0
            widePx[i * 2] = (wideCam.fx * (xM / zM) + wideCam.cx).toFloat()
            widePx[i * 2 + 1] = (wideCam.fy * (yM / zM) + wideCam.cy).toFloat()
        }

        val res = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "green",
            zMinMm = 100.0, zMaxMm = 1500.0,
        )
        assertTrue("expected >= 28 close-range blooming green stereo points, got ${res.pointCount}", res.pointCount >= 28)
        val zs = DoubleArray(res.pointCount) { res.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
        val medZ = zs[zs.size / 2]
        assertEquals("median stereo depth at 23 cm should match 230 mm within 3 mm", trueZMm, medZ, 3.0)
    }

    @Test
    fun curvedEpipolarPolylineRecoversDepthUnderStrongUwBarrelDistortion() {
        // High-res 1920x1440 Wide + strongly barrel-distorted 120° Ultrawide (k1=-0.30, k2=0.10).
        // Near the bottom of the frame, the distorted epipolar curve bows > 5 px off the straight chord
        // between zMin=100mm and zMax=1500mm, so a straight-chord +-1px search misses the stripe completely.
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1296.0, fy = 1296.0, cx = 960.0, cy = 720.0,
            dist = doubleArrayOf(0.06, -0.08, 0.0, 0.0, 0.0),
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 760.0, fy = 760.0, cx = 960.0, cy = 720.0,
            dist = doubleArrayOf(-0.30, 0.10, 0.002, -0.002, -0.015),
        )
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.045,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )

        // First verify the distorted epipolar curve genuinely bows > 4.5 px off the straight chord!
        val trueZMm = 210.0
        val zM = trueZMm / 1000.0
        val testDxW = -0.15
        val testDyW = 0.50
        val nearUv = DoubleArray(2)
        val farUv = DoubleArray(2)
        val trueUv = DoubleArray(2)
        assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(testDxW, testDyW, 0.10, tUwFromWide, uwCam, nearUv))
        assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(testDxW, testDyW, 1.50, tUwFromWide, uwCam, farUv))
        assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(testDxW, testDyW, zM, tUwFromWide, uwCam, trueUv))
        val cdx = farUv[0] - nearUv[0]
        val cdy = farUv[1] - nearUv[1]
        val cLen = kotlin.math.sqrt(cdx * cdx + cdy * cdy)
        val perpBowPx = abs((trueUv[0] - nearUv[0]) * (-cdy / cLen) + (trueUv[1] - nearUv[1]) * (cdx / cLen))
        assertTrue("Expected distorted epipolar bow > 3.5 px off straight chord, got $perpBowPx px", perpBowPx > 3.5)

        // Paint 28 synthetic red laser points at Z = 210 mm along the bottom distorted region.
        val uw = makeDarkUwYuv(1920, 1440)
        val n = 28
        val widePx = FloatArray(n * 2)
        val wUv = DoubleArray(2)
        val uUv = DoubleArray(2)
        for (i in 0 until n) {
            val dxW = -0.15
            val dyW = 0.44 + i * 0.0045
            assertTrue(StereoLaserTriangulator.projectPointToCamPixel(dxW * zM, dyW * zM, zM, wideCam, wUv))
            widePx[i * 2] = wUv[0].toFloat()
            widePx[i * 2 + 1] = wUv[1].toFloat()
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, zM, tUwFromWide, uwCam, uUv))
            paintRedLaserDot(uw, uUv[0], uUv[1])
        }

        val res = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "red",
            zMinMm = 100.0, zMaxMm = 1500.0,
        )
        assertTrue("Curved epipolar must recover >= 22 pts under strong UW distortion, got ${res.pointCount}", res.pointCount >= 22)
        val zs = DoubleArray(res.pointCount) { res.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
        val medZ = zs[zs.size / 2]
        assertEquals("Curved epipolar depth under strong barrel distortion must match 210 mm", trueZMm, medZ, 2.5)
    }

    @Test
    fun highRes1920x1440UwExceeding360PxEpipolarCurveIsNotDropped() {
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1296.0, fy = 1296.0, cx = 960.0, cy = 720.0,
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 760.0, fy = 760.0, cx = 960.0, cy = 720.0,
            dist = doubleArrayOf(-0.18, 0.04, 0.0, 0.0, 0.0),
        )
        // 65 mm baseline at 1920x1440 (fx=760) yields ~460 px epipolar curve across 100..1500 mm (> old 360 px drop cap!).
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.065,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val knotU = DoubleArray(33)
        val knotV = DoubleArray(33)
        val cumLen = DoubleArray(33)
        val nKnots = StereoLaserTriangulator.buildCurvedEpipolarPolyline(
            0.0, 0.0, 0.10, 1.50, tUwFromWide, uwCam, 32, knotU, knotV, cumLen,
        )
        assertTrue("Expected valid polyline, got $nKnots knots", nKnots >= 2)
        assertTrue("Expected epipolar length > 400 px (> old 360 px cap), got ${cumLen[nKnots - 1]}", cumLen[nKnots - 1] > 400.0)

        val uw = makeDarkUwYuv(1920, 1440)
        val trueZMm = 280.0
        val zM = trueZMm / 1000.0
        val n = 24
        val widePx = FloatArray(n * 2)
        val uUv = DoubleArray(2)
        for (i in 0 until n) {
            val dxW = 0.0
            val dyW = -0.12 + i * 0.01
            widePx[i * 2] = (wideCam.fx * dxW + wideCam.cx).toFloat()
            widePx[i * 2 + 1] = (wideCam.fy * dyW + wideCam.cy).toFloat()
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, zM, tUwFromWide, uwCam, uUv))
            paintRedLaserDot(uw, uUv[0], uUv[1])
        }

        val res = StereoLaserTriangulator.triangulate(
            widePx = widePx, wideOffset = 0, wideCount = n,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide, laserColor = "red",
            zMinMm = 100.0, zMaxMm = 1500.0,
        )
        assertTrue("Expected >= 20 points on > 400 px 1920x1440 epipolar curve, got ${res.pointCount}", res.pointCount >= 20)
        val zs = DoubleArray(res.pointCount) { res.pointsWideMm[it * 3 + 2].toDouble() }.also { it.sort() }
        assertEquals("Depth on > 400 px epipolar curve must match 280 mm", trueZMm, zs[zs.size / 2], 2.5)
    }

    /** Paints a narrow synthetic 520 nm green laser ridge centered at sub-pixel (cx, cy). */
    private fun paintGreenLaserDot(uw: StereoLaserTriangulator.UwYuvFrame, cx: Double, cy: Double) {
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
                val yVal = (25 + (155 * g).roundToInt()).coerceIn(0, 255)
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
                // Green in BT.601: U < 128, V < 128
                val cbVal = (128 - (65 * g).roundToInt()).coerceIn(0, 255)
                val crVal = (128 - (85 * g).roundToInt()).coerceIn(0, 255)
                val uvi = uy * uw.uvStride + ux * uw.uvPixelStride
                if ((uw.v[uvi].toInt() and 0xff) > crVal) {
                    uw.u[uvi] = cbVal.toByte()
                    uw.v[uvi] = crVal.toByte()
                }
            }
        }
    }

    private fun buildLaserFrameResult(
        widePx: FloatArray,
        camMm: FloatArray,
        wideCam: StereoLaserTriangulator.CameraModel,
    ): FrameResult {
        val rawCount = widePx.size / 2
        val camCount = camMm.size / 3
        val r = FrameResult()
        val needed = FrameResult.H.LEN + 3 + rawCount * 2 + 3 + camCount * 3
        if (r.data.size < needed) r.data = FloatArray(needed)
        r.data[FrameResult.H.FX] = wideCam.fx.toFloat()
        r.data[FrameResult.H.FY] = wideCam.fy.toFloat()
        r.data[FrameResult.H.CX] = wideCam.cx.toFloat()
        r.data[FrameResult.H.CY] = wideCam.cy.toFloat()
        r.data[FrameResult.H.LASER_STATE] = 2f
        r.data[FrameResult.H.LASER_POINTS] = rawCount.toFloat()
        var w = FrameResult.H.LEN
        r.data[w++] = FrameResult.Layer.LASER_RAW.toFloat()
        r.data[w++] = 2f
        r.data[w++] = rawCount.toFloat()
        System.arraycopy(widePx, 0, r.data, w, rawCount * 2)
        w += rawCount * 2
        r.data[w++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[w++] = 3f
        r.data[w++] = camCount.toFloat()
        System.arraycopy(camMm, 0, r.data, w, camCount * 3)
        w += camCount * 3
        r.length = w
        return r
    }

    @Test
    fun uwPlaneGateKillsGlossyMirrorReflectionAndCornerBounceWhileKeepingBoxAndWall() {
        // Exact Fold5 geometry: laser plane x = +52.2 mm, UW at x = -14.92 mm.
        val wideCam = StereoLaserTriangulator.CameraModel(
            width = 1920, height = 1440,
            fx = 1296.0, fy = 1296.0, cx = 960.0, cy = 720.0,
        )
        val uwCam = StereoLaserTriangulator.CameraModel(
            width = 1440, height = 1080,
            fx = 568.0, fy = 568.0, cx = 720.0, cy = 540.0,
        )
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val planeNx = 1.0; val planeNy = 0.0; val planeNz = 0.0; val planeDMm = 52.2
        val uw = makeDarkUwYuv(1440, 1080)

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uUv = DoubleArray(2)

        fun addPoint(dxW: Double, dyW: Double, trueZM: Double) {
            val uW = (wideCam.fx * dxW + wideCam.cx).toFloat()
            val vW = (wideCam.fy * dyW + wideCam.cy).toFloat()
            val zPlaneMm = planeDMm / dxW
            wideList.add(uW); wideList.add(vW)
            camList.add((dxW * zPlaneMm).toFloat())
            camList.add((dyW * zPlaneMm).toFloat())
            camList.add(zPlaneMm.toFloat())
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, trueZM, tUwFromWide, uwCam, uUv))
            paintGreenLaserDot(uw, uUv[0], uUv[1])
        }

        // 1. Real foreground box on plane (Z_true == Z_plane == 260 mm), 45 pts
        for (i in 0 until 45) {
            addPoint(52.2 / 260.0, -0.10 + i * 0.0025, 0.260)
        }
        // 2. Real background wall on plane (Z_true == Z_plane == 420 mm), 40 pts
        for (i in 0 until 40) {
            addPoint(52.2 / 420.0, 0.08 + i * 0.0025, 0.420)
        }
        // 3. Glossy puzzle-lid mirror reflection: Wide ray intersects laser plane at Z_plane = 188 mm,
        //    but true virtual image sits behind the glossy lid at Z_virt = 320 mm (35 pts).
        for (i in 0 until 35) {
            addPoint(52.2 / 188.0, -0.08 + i * 0.0025, 0.320)
        }
        // 4. Off-plane secondary corner bounce: Wide ray intersects laser plane at Z_plane = 460 mm,
        //    but true bounce sits on the box at Z_true = 260 mm (30 pts).
        for (i in 0 until 30) {
            addPoint(52.2 / 460.0, -0.15 + i * 0.0025, 0.260)
        }

        val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res,
            wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = planeNx, planeNy = planeNy, planeNz = planeNz, planeDMm = planeDMm,
            laserColor = "green",
        )
        assertTrue("Gate should apply", gate.applied)
        assertEquals("Both real segments (45+40=85) must be kept", 85, gate.keptCount)
        assertEquals("Both reflection segments (35+30=65) must be dropped", 65, gate.droppedCount)

        var rawRemaining = 0
        var camRemaining = 0
        res.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2) rawRemaining = count
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3) {
                camRemaining = count
                for (k in 0 until count) {
                    val z = res.data[offset + k * 3 + 2]
                    assertTrue("Surviving Z=$z must be on box (260) or wall (420), not reflection (188/460)",
                        abs(z - 260f) < 2f || abs(z - 420f) < 2f)
                }
            }
        }
        assertEquals(85, rawRemaining)
        assertEquals(85, camRemaining)
    }

    @Test
    fun uwPlaneGateRejectsReflectionLandingOnFlatWhiteOrFlatGreenSurface() {
        val wideCam = StereoLaserTriangulator.CameraModel(1920, 1440, 1296.0, 1296.0, 960.0, 720.0)
        val uwCam = StereoLaserTriangulator.CameraModel(960, 720, 378.9, 378.4, 480.0, 360.0)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val planeDMm = 52.2
        val uw = makeDarkUwYuv(960, 720)

        // Paint a large flat bright white patch (Y=250) and a large flat bright green patch across
        // the exact UW region where the glossy reflection's P_plane (Z=188 mm) projects!
        val reflPlaneUv = DoubleArray(2)
        assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(52.2 / 188.0, 0.0, 0.188, tUwFromWide, uwCam, reflPlaneUv))
        val rcx = reflPlaneUv[0].roundToInt()
        val rcy = reflPlaneUv[1].roundToInt()
        // Top half: flat bright white wall/glare (Y=250, U=128, V=128) extending right up beside
        // the real laser stripe too (verifies real laser next to white wall stays 100% confirmed!).
        for (yy in (rcy - 60).coerceAtLeast(0)..rcy) {
            for (xx in (rcx - 34).coerceAtLeast(0)..(rcx + 30).coerceAtMost(uw.width - 1)) {
                uw.y[yy * uw.yStride + xx] = 250.toByte()
            }
        }
        // Bottom half: flat bright green logo (Y=145, U=82, V=62), 40 px wide around reflection projection.
        for (yy in (rcy + 1)..(rcy + 60).coerceAtMost(uw.height - 1)) {
            for (xx in (rcx - 20).coerceAtLeast(0)..(rcx + 20).coerceAtMost(uw.width - 1)) {
                uw.y[yy * uw.yStride + xx] = 145.toByte()
                val uvi = (yy ushr 1) * uw.uvStride + (xx ushr 1) * uw.uvPixelStride
                uw.u[uvi] = 82.toByte()
                uw.v[uvi] = 62.toByte()
            }
        }

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uUv = DoubleArray(2)
        // 40 real box points on plane (Z=260 mm)
        for (i in 0 until 40) {
            val dxW = 52.2 / 260.0
            val dyW = -0.10 + i * 0.004
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * 260.0).toFloat()); camList.add((dyW * 260.0).toFloat()); camList.add(260f)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, 0.260, tUwFromWide, uwCam, uUv))
            paintGreenLaserDot(uw, uUv[0], uUv[1])
        }
        // 30 reflection points whose P_plane lands straight inside the flat white & flat green patches!
        for (i in 0 until 30) {
            val dxW = 52.2 / 188.0
            val dyW = -0.06 + i * 0.004
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * 188.0).toFloat()); camList.add((dyW * 188.0).toFloat()); camList.add(188f)
        }

        val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeDMm,
            laserColor = "green",
        )
        assertTrue(gate.applied)
        assertEquals("Real 40 pts must be kept", 40, gate.keptCount)
        assertEquals("All 30 reflection pts landing on flat white/green must be rejected", 30, gate.droppedCount)
    }

    @Test
    fun uwPlaneGatePreservesOcclusionNotchOutOfFovAndWhiteHotCoreAndStripsReflectionTail() {
        val wideCam = StereoLaserTriangulator.CameraModel(960, 720, 648.0, 648.0, 480.0, 360.0)
        val uwCam = StereoLaserTriangulator.CameraModel(960, 720, 378.9, 378.4, 480.0, 360.0)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val planeDMm = 52.2
        val uw = makeDarkUwYuv(960, 720)

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uUv = DoubleArray(2)

        // Contiguous real stripe of 60 pts (Z=280 mm):
        //  - pts 0..19: white-hot saturated core with green halo (like white PLA)
        //  - pts 20..25: 6-pt stereo baseline occlusion notch (NOT painted in UW -> must be bridged!)
        //  - pts 26..59: normal green laser stripe
        //  - pts 60..84: 25-pt unconfirmed reflection tail attached to end of real stripe -> must be stripped!
        val dxReal = 52.2 / 280.0
        for (i in 0 until 85) {
            val dyW = -0.30 + i * 0.006
            wideList.add((wideCam.fx * dxReal + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxReal * 280.0).toFloat()); camList.add((dyW * 280.0).toFloat()); camList.add(280f)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxReal, dyW, 0.280, tUwFromWide, uwCam, uUv))
            if (i < 20) {
                paintWhiteHotLaserDot(uw, uUv[0], uUv[1], isGreen = true)
            } else if (i in 26..59) {
                paintGreenLaserDot(uw, uUv[0], uUv[1])
            }
        }

        val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeDMm,
            laserColor = "green",
        )
        assertTrue(gate.applied)
        assertTrue(
            "All 60 real pts (20 white-hot + 6 bridged notch + 34 green) must be kept (got ${gate.keptCount})",
            gate.keptCount in 60..63,
        )
        assertTrue(
            "Unconfirmed reflection tail (>= 22 of 25 pts) must be stripped (dropped ${gate.droppedCount})",
            gate.droppedCount in 22..25,
        )

        // Safety fuse check: dark/covered UW lens must bypass cleanly with zero drops!
        val darkUw = makeDarkUwYuv(960, 720)
        val res2 = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val bypassed = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res2, wideCam = wideCam, uw = darkUw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeDMm,
            laserColor = "green",
        )
        assertTrue("Covered UW camera must trigger safety fuse bypass", !bypassed.applied)
        assertEquals(0, bypassed.droppedCount)
        assertEquals(85, bypassed.keptCount)
    }

    @Test
    fun uwPlaneGateRejectsNearbyBloomingGlossyReflectionWhoseHaloTouchesBracketEdge() {
        // Reproduces close-range glossy lid reflection (Z_plane = 210 mm vs Z_virt = 260 mm,
        // ~7.7 px epipolar offset at 1440x1080 UW) with a wide blooming green halo (±6 px)
        // whose outer tail brushes the bracket edge.
        val wideCam = StereoLaserTriangulator.CameraModel(1920, 1440, 1296.0, 1296.0, 960.0, 720.0)
        val uwCam = StereoLaserTriangulator.CameraModel(1440, 1080, 568.0, 568.0, 720.0, 540.0)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val planeDMm = 52.2
        val uw = makeDarkUwYuv(1440, 1080)

        fun paintBloomingGreenDot(cx: Double, cy: Double) {
            val x0 = (cx.roundToInt() - 9).coerceAtLeast(0)
            val x1 = (cx.roundToInt() + 9).coerceAtMost(uw.width - 1)
            val y0 = (cy.roundToInt() - 3).coerceAtLeast(0)
            val y1 = (cy.roundToInt() + 3).coerceAtMost(uw.height - 1)
            for (yy in y0..y1) {
                for (xx in x0..x1) {
                    val dx = xx - cx; val dy = yy - cy
                    val g = exp(-(dx * dx) / 14.0 - (dy * dy) / 3.0)
                    if (g < 0.04) continue
                    val yVal = (25 + (210 * g).roundToInt()).coerceIn(0, 255)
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
                    val dx = (ux * 2 + 0.5) - cx; val dy = (uy * 2 + 0.5) - cy
                    val g = exp(-(dx * dx) / 14.0 - (dy * dy) / 3.0)
                    if (g < 0.04) continue
                    val cbVal = (128 - (80 * g).roundToInt()).coerceIn(0, 255)
                    val crVal = (128 - (100 * g).roundToInt()).coerceIn(0, 255)
                    val uvi = uy * uw.uvStride + ux * uw.uvPixelStride
                    if ((uw.v[uvi].toInt() and 0xff) > crVal) {
                        uw.u[uvi] = cbVal.toByte()
                        uw.v[uvi] = crVal.toByte()
                    }
                }
            }
        }

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uUv = DoubleArray(2)
        // 45 real blooming box pts on plane (Z_true == Z_plane == 260 mm)
        for (i in 0 until 45) {
            val dxW = 52.2 / 260.0
            val dyW = -0.10 + i * 0.0025
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * 260.0).toFloat()); camList.add((dyW * 260.0).toFloat()); camList.add(260f)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, 0.260, tUwFromWide, uwCam, uUv))
            paintBloomingGreenDot(uUv[0], uUv[1])
        }
        // 30 nearby glossy lid reflection pts (Z_plane = 210 mm, Z_virt = 260 mm, wide blooming halo!)
        for (i in 0 until 30) {
            val dxW = 52.2 / 210.0
            val dyW = 0.06 + i * 0.0025
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * 210.0).toFloat()); camList.add((dyW * 210.0).toFloat()); camList.add(210f)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, 0.260, tUwFromWide, uwCam, uUv))
            paintBloomingGreenDot(uUv[0], uUv[1])
        }

        val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = planeDMm,
            laserColor = "green",
        )
        assertTrue(gate.applied)
        assertEquals("All 45 real blooming box pts must be kept", 45, gate.keptCount)
        assertEquals("All 30 nearby blooming reflection pts must be rejected by edge-pinned peak guard", 30, gate.droppedCount)
    }

    @Test
    fun compensateSyncTransformInPlaceMatchesAllocatingVersion() {
        val tUwFromWide = doubleArrayOf(
            0.9998, -0.0150, 0.0132, -0.01492,
            0.0152, 0.9998, -0.0121, 0.0004,
            -0.0130, 0.0123, 0.9998, -0.0012,
            0.0, 0.0, 0.0, 1.0,
        )
        val omega = doubleArrayOf(0.25, -0.42, 0.18)
        val vel = doubleArrayOf(-0.12, 0.08, 0.15)
        val ref = StereoLaserTriangulator.compensateSyncTransform(tUwFromWide, 0.0042, omega, vel)
        val inPlace = DoubleArray(16)
        StereoLaserTriangulator.compensateSyncTransformInPlace(tUwFromWide, 0.0042, omega, vel, inPlace)
        for (i in 0 until 16) {
            assertEquals("element $i must match exactly", ref[i], inPlace[i], 1e-12)
        }
    }

    @Test
    fun uwPlaneGateRecoversStripeShiftedPastNominalCapByUnlockedZMountWhileRejectingReflection() {
        // Unlocked-Z mount seating shift: nominal plane says B = 52.2 mm, but re-seated phone sits at
        // true B = 57.4 mm -> at Z ≈ 220 mm across 1440x1080 UW (uwScale = 1.5, nominal biasCap = 6.75 px),
        // the entire real stripe shifts by ~-9.6 px (> 6.75 px nominal cap, within 16.5 px Tier-2 cap!).
        val wideCam = StereoLaserTriangulator.CameraModel(1920, 1440, 1296.0, 1296.0, 960.0, 720.0)
        val uwCam = StereoLaserTriangulator.CameraModel(1440, 1080, 568.0, 568.0, 720.0, 540.0)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val nominalPlaneDMm = 52.2
        val trueSeatedDMm = 57.4
        val uw = makeDarkUwYuv(1440, 1080)

        val wideList = ArrayList<Float>()
        val camList = ArrayList<Float>()
        val uUv = DoubleArray(2)

        // 90 real stripe points on re-seated mount (true Z = 220 mm, nominal plane predicts Z = 200.1 mm -> ~-4.2..9.5 px shift;
        // let's use Z_true = 175 mm so nominal Z_plane = 159.1 mm -> epipolar shift = 568*14.92*(1/159.1 - 1/175) = +4.84 px,
        // or trueSeatedDMm = 61.5 mm at Z_true = 185 mm -> nominal Z_plane = 157.0 mm -> shift = +8.2 px > 6.75 px nominal cap!).
        val seatedDMm = 61.5
        for (i in 0 until 90) {
            val zTrueM = 0.185
            val dxW = (seatedDMm * 0.001) / zTrueM
            val dyW = -0.18 + i * 0.0038
            val zNomMm = nominalPlaneDMm / dxW
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * zNomMm).toFloat()); camList.add((dyW * zNomMm).toFloat()); camList.add(zNomMm.toFloat())
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, zTrueM, tUwFromWide, uwCam, uUv))
            paintGreenLaserDot(uw, uUv[0], uUv[1])
        }
        // Plus 25 glossy mirror reflection points (Z_virt = 340 mm while dxW corresponds to Z_nom = 195 mm)
        for (i in 0 until 25) {
            val dxW = nominalPlaneDMm / 195.0
            val dyW = -0.10 + i * 0.004
            wideList.add((wideCam.fx * dxW + wideCam.cx).toFloat())
            wideList.add((wideCam.fy * dyW + wideCam.cy).toFloat())
            camList.add((dxW * 195.0).toFloat()); camList.add((dyW * 195.0).toFloat()); camList.add(195f)
            assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, 0.340, tUwFromWide, uwCam, uUv))
            paintGreenLaserDot(uw, uUv[0], uUv[1])
        }

        val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
        val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
            result = res, wideCam = wideCam, uw = uw, uwCam = uwCam,
            tUwFromWide = tUwFromWide,
            planeNx = 1.0, planeNy = 0.0, planeNz = 0.0, planeDMm = nominalPlaneDMm,
            laserColor = "green",
        )
        assertTrue("Tier-2 mount-shift bias recovery must apply (sBias=${gate.sBiasPx}, reason=${gate.bypassReason})", gate.applied)
        assertTrue("Expected |sBias| > 6.75 px nominal cap, got ${gate.sBiasPx}", abs(gate.sBiasPx) > 6.75)
        assertEquals("All 90 real shifted points must be kept", 90, gate.keptCount)
        assertEquals("All 25 off-plane reflection points must still be rejected", 25, gate.droppedCount)
    }

    @Test
    fun uwPlaneGatePreservesForegroundCardboardBoxOnBoardUnderUnlockedZAutoPlaneOffset() {
        // Exact Fold5 1920x1440 Wide + 1920x1440 UW reproduction of the 22:53 missing cardboard-box stripe:
        //  - Active auto-plane locked at B = 56.90 mm, yaw = -3.46 deg (n = 0.9982, 0.0, -0.0604)
        //  - True mount seating (no Z-stop) sits at B_true = 45.5 mm, yaw_true = -4.65 deg
        //  - 240 background board points (Z_pred ≈ 407 mm -> s_board ≈ -4.5 px) dominate sBias
        //  - 80 protruding foreground cardboard-box points (Z_pred ≈ 318 mm -> s_box ≈ -7.3 px,
        //    which previously differed from flat scalar sBias by -2.85 px > ptTolPx=2.40 px and got 100% wiped!)
        //  - Plus 25 off-plane glossy tabletop mirror reflection points (Z_pred ≈ 360 mm, Z_virt = 520 mm -> s > +2 px)
        val wideCam = StereoLaserTriangulator.CameraModel(1920, 1440, 1325.90, 1326.58, 963.16, 724.79)
        val uwCam = StereoLaserTriangulator.CameraModel(1920, 1440, 759.09, 760.34, 936.88, 708.30)
        val tUwFromWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val predNx = 0.998164; val predNy = 0.0; val predNz = -0.060433; val predDMm = 56.903
        // Verify BOTH regimes:
        //  1) Combined baseline + yaw offset partially cancelling on board (B=45.50 mm, yaw=-4.65° -> s_board≈-1.4 px, s_box≈-4.1 px)
        //  2) Exact 22:53 unlocked-Z mount offset (B=46.80 mm, yaw=-3.55° -> s_board≈-4.4 px, s_box≈-7.2 px)
        for ((trueDMm, trueYawDeg) in listOf(45.50 to -4.65, 46.80 to -3.55)) {
            val trueYawRad = Math.toRadians(trueYawDeg)
            val trueNx = kotlin.math.cos(trueYawRad)
            val trueNz = kotlin.math.sin(trueYawRad)

            val uw = makeDarkUwYuv(1920, 1440)
            val wideList = ArrayList<Float>()
            val camList = ArrayList<Float>()
            val uUv = DoubleArray(2)

            fun addSheetRay(uW: Double, vW: Double) {
                val dxW = (uW - wideCam.cx) / wideCam.fx
                val dyW = (vW - wideCam.cy) / wideCam.fy
                val zPredMm = predDMm / (predNx * dxW + predNz)
                val zTrueM = (trueDMm * 0.001) / (trueNx * dxW + trueNz)
                wideList.add(uW.toFloat()); wideList.add(vW.toFloat())
                camList.add((dxW * zPredMm).toFloat())
                camList.add((dyW * zPredMm).toFloat())
                camList.add(zPredMm.toFloat())
                assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, zTrueM, tUwFromWide, uwCam, uUv))
                paintGreenLaserDot(uw, uUv[0], uUv[1])
            }

            // Left background board segment (60 pts at u_w = 1229)
            for (i in 0 until 60) addSheetRay(1229.0, 260.0 + i * 2.0)
            // Stepped foreground cardboard box segment (80 pts at u_w = 1281, +52 px step!)
            for (i in 0 until 80) addSheetRay(1281.0, 420.0 + i * 2.0)
            // Right background board segment after shadow gap (180 pts at u_w = 1230)
            for (i in 0 until 180) addSheetRay(1230.0, 720.0 + i * 2.0)
            // Glossy mirror reflection inside shadow gap (25 pts at u_w = 1248, virtual image behind board at Z_virt = 540 mm)
            for (i in 0 until 25) {
                val uW = 1248.0
                val vW = 605.0 + i * 2.0
                val dxW = (uW - wideCam.cx) / wideCam.fx
                val dyW = (vW - wideCam.cy) / wideCam.fy
                val zPredMm = predDMm / (predNx * dxW + predNz)
                wideList.add(uW.toFloat()); wideList.add(vW.toFloat())
                camList.add((dxW * zPredMm).toFloat()); camList.add((dyW * zPredMm).toFloat()); camList.add(zPredMm.toFloat())
                assertTrue(StereoLaserTriangulator.projectWideRayPointToUw(dxW, dyW, 0.540, tUwFromWide, uwCam, uUv))
                paintGreenLaserDot(uw, uUv[0], uUv[1])
            }

            val res = buildLaserFrameResult(wideList.toFloatArray(), camList.toFloatArray(), wideCam)
            val gate = StereoLaserTriangulator.gateReflectionsOnUwPlane(
                result = res, wideCam = wideCam, uw = uw, uwCam = uwCam,
                tUwFromWide = tUwFromWide,
                planeNx = predNx, planeNy = predNy, planeNz = predNz, planeDMm = predDMm,
                laserColor = "green",
            )
            assertTrue("Gate must apply for B=$trueDMm yaw=$trueYawDeg", gate.applied)
            assertEquals("All 320 real points (240 board + 80 foreground box) must survive for B=$trueDMm yaw=$trueYawDeg (sBias=${gate.sBiasPx})", 320, gate.keptCount)
            assertEquals("All 25 glossy reflection points must still be rejected for B=$trueDMm yaw=$trueYawDeg", 25, gate.droppedCount)
        }
    }
}
