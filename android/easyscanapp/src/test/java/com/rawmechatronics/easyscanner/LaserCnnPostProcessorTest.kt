package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.sqrt

class LaserCnnPostProcessorTest {

    private val testIntr = LaserCnnPostProcessor.IntrinsicsModel(
        fx = 1340.0,
        fy = 1338.0,
        cx = 960.0,
        cy = 720.0,
        srcW = 1920,
        srcH = 1440,
        dist = doubleArrayOf(0.04, -0.05, -0.0002, 0.0008, 0.0),
    )

    private val testPlane = LaserCnnPostProcessor.LaserPlaneModel(
        nx = 0.8859,
        ny = -0.1408,
        nz = 0.4420,
        dMm = 141.6,
        medianResidualMm = 0.0,
    ).let { p ->
        val norm = sqrt(p.nx * p.nx + p.ny * p.ny + p.nz * p.nz)
        p.copy(nx = p.nx / norm, ny = p.ny / norm, nz = p.nz / norm)
    }

    private fun rayPlanePointMm(uSrc: Double, vSrc: Double): FloatArray {
        val ray = LaserCnnPostProcessor.undistortPixelToRay(uSrc, vSrc, testIntr)
        val denom = testPlane.nx * ray[0] + testPlane.ny * ray[1] + testPlane.nz
        val z = testPlane.dMm / denom
        return floatArrayOf((ray[0] * z).toFloat(), (ray[1] * z).toFloat(), z.toFloat())
    }

    @Test
    fun distortionProjectionAndUndistortRoundTripIsSubpixelExact() {
        val pts = listOf(120.0 to 100.0, 960.0 to 720.0, 1780.0 to 1320.0, 420.0 to 1210.0)
        for ((u, v) in pts) {
            val ray = LaserCnnPostProcessor.undistortPixelToRay(u, v, testIntr)
            val uv = LaserCnnPostProcessor.projectCameraToPixel(ray[0] * 350.0, ray[1] * 350.0, 350.0, testIntr)
            assertEquals("u roundtrip", u, uv[0], 1e-3)
            assertEquals("v roundtrip", v, uv[1], 1e-3)
        }
    }

    @Test
    fun gatesOutSpecularBouncesWhileKeepingExactFullResStripeCoords() {
        val w = 384
        val h = 288
        val prob = FloatArray(w * h)

        // Primary vertical stripe around u_cnn = 160 (u_src = 800) across rows 40..240.
        for (y in 40..240) {
            for (dx in -2..2) {
                val x = 160 + dx
                prob[y * w + x] = exp(-0.5 * (dx * dx) / 0.8).toFloat()
            }
        }

        // Build full-res 3D points: 80 real stripe points + 40 specular bounce points shifted +120 full-res px (+24 CNN px).
        val pts = ArrayList<Float>()
        val realCount = 80
        val bounceCount = 40
        for (i in 0 until realCount) {
            val vSrc = 250.0 + i * 11.5
            val uSrc = 802.35 // exact subpixel coordinate!
            val p = rayPlanePointMm(uSrc, vSrc)
            pts.add(p[0]); pts.add(p[1]); pts.add(p[2])
        }
        for (i in 0 until bounceCount) {
            val vSrc = 300.0 + i * 15.0
            val uSrc = 922.0 // specular bounce 120 px away
            val p = rayPlanePointMm(uSrc, vSrc)
            pts.add(p[0]); pts.add(p[1]); pts.add(p[2])
        }

        val gated = LaserCnnPostProcessor.gateFullResPoints(pts.toFloatArray(), testIntr, prob, w, h)
        assertEquals("Should keep all real points and strip all bounce points", realCount, gated.keptMm.size / 3)
        // Exact bit-for-bit preservation of full-res Steger coordinates on verified points!
        for (k in 0 until realCount * 3) {
            assertEquals(pts[k], gated.keptMm[k], 0.0f)
        }
    }

    @Test
    fun recoversMissingMatteBlackStripeSegmentOntoExactCapturePlane() {
        val w = 384
        val h = 288
        val prob = FloatArray(w * h)
        val excess = FloatArray(w * h)

        // CNN detects continuous stripe from y=30..250 around x=180.3.
        val trueXCnn = 180.3
        for (y in 30..250) {
            for (dx in -3..3) {
                val x = 180 + dx
                val d = x - trueXCnn
                prob[y * w + x] = exp(-0.5 * d * d / 1.1).toFloat()
                excess[y * w + x] = (0.15 * exp(-0.5 * d * d / 1.1)).toFloat()
            }
        }

        // Classical detector only captured top (y=30..100) and bottom (y=170..250);
        // middle matte-black band (y=101..169) was dropped!
        val coveredRows = BooleanArray(h)
        val coveredCols = BooleanArray(w)
        val verifiedSamples = ArrayList<DoubleArray>()
        for (y in 30..250) {
            if (y in 101..169) continue
            coveredRows[y] = true
            val uSrc = (trueXCnn + 0.5) * (1920.0 / w) - 0.5
            val vSrc = (y + 0.5) * (1440.0 / h) - 0.5
            val p = rayPlanePointMm(uSrc, vSrc)
            verifiedSamples += doubleArrayOf(p[0].toDouble(), p[1].toDouble(), p[2].toDouble())
        }

        val fitted = LaserCnnPostProcessor.fitCaptureLaserPlane(verifiedSamples)
        assertNotNull("Plane fit must succeed from verified samples", fitted)
        assertTrue("Plane residual must be sub-millimeter: ${fitted!!.medianResidualMm}", fitted.medianResidualMm < 0.05)

        val recovered2d = LaserCnnPostProcessor.extractRecoveryPixels(prob, excess, w, h, coveredCols, coveredRows)
        val recCount = recovered2d.size / 2
        assertEquals("Should recover every dropped matte-black CNN row (101..169)", 69, recCount)

        // Check subpixel centroid precision (< 0.15 CNN px) and 3D plane accuracy (< 0.05 mm).
        val recovered3d = LaserCnnPostProcessor.triangulateRecoveryPixels(recovered2d, testIntr, fitted, w, h)
        assertEquals(recCount, recovered3d.size / 3)
        for (i in 0 until recCount) {
            val uCnn = recovered2d[i * 2].toDouble()
            assertTrue("Subpixel CNN centroid bias too high: $uCnn", abs(uCnn - trueXCnn) < 0.15)
            val x = recovered3d[i * 3].toDouble()
            val y = recovered3d[i * 3 + 1].toDouble()
            val z = recovered3d[i * 3 + 2].toDouble()
            val planeErr = abs(testPlane.nx * x + testPlane.ny * y + testPlane.nz * z - testPlane.dMm)
            assertTrue("Recovered 3D point off capture plane by $planeErr mm", planeErr < 0.05)
        }
    }

    @Test
    fun planeFitRejectsNonPlanarPointCloudSafetyRail() {
        // Points spread across a 3D cube (not a single laser plane) -> high residual > 1.0 mm!
        val pts = ArrayList<DoubleArray>()
        for (ix in -2..2) {
            for (iy in -2..2) {
                for (iz in -2..2) {
                    pts += doubleArrayOf(ix * 25.0, iy * 25.0, 350.0 + iz * 25.0)
                }
            }
        }
        val fitted = LaserCnnPostProcessor.fitCaptureLaserPlane(pts)
        assertTrue(
            "Non-planar 3D cloud must not pass 1.0 mm planar self-check",
            fitted == null || fitted.medianResidualMm > 1.0,
        )
    }

    @Test
    fun emptySessionWithoutLaserImgReturnsNullCleanly() {
        assertNull(LaserCnnPostProcessor.fitCaptureLaserPlane(emptyList()))
        val tmp = java.nio.file.Files.createTempDirectory("laser-cnn-empty").toFile()
        try {
            assertTrue(tmp.isDirectory)
        } finally {
            tmp.deleteRecursively()
        }
    }

    @Test
    fun primaryContourSuppressorKillsOverlappingMirrorBounceButPreservesCleanDepthStep() {
        val w = 384
        val h = 288
        val prob = FloatArray(w * h)

        // Primary vertical contour with a clean object-edge step: rows 20..140 at x=150, rows 145..260 at x=190.
        for (y in 20..140) {
            for (dx in -2..2) prob[y * w + (150 + dx)] = exp(-0.5 * dx * dx / 0.9).toFloat()
        }
        for (y in 145..260) {
            for (dx in -2..2) prob[y * w + (190 + dx)] = exp(-0.5 * dx * dx / 0.9).toFloat()
        }
        // Shorter overlapping mirror bounce on rows 50..115 at x=230 (even higher prob = 0.99!).
        for (y in 50..115) {
            for (dx in -2..2) prob[y * w + (230 + dx)] = (0.99 * exp(-0.5 * dx * dx / 1.1)).toFloat()
        }

        LaserCnnPostProcessor.suppressSecondaryProbRidges(prob, w, h)

        // Primary upper segment & stepped lower segment must both remain >= 0.95!
        assertTrue("Upper primary segment kept", prob[80 * w + 150] > 0.95f)
        assertTrue("Stepped lower primary segment kept", prob[200 * w + 190] > 0.95f)
        // Overlapping shorter mirror bounce must be suppressed to 0!
        assertEquals("Overlapping mirror bounce suppressed", 0.0f, prob[80 * w + 230], 1e-6f)
    }

    @Test
    fun sessionSafetyRailAbortsOnlyWhenNonTrivialScanLosesOver85Percent() {
        // Small test scan (< 500 pts) should not trigger false abort
        assertFalse(LaserCnnPostProcessor.shouldAbortOverRejection(inputPoints = 200, survivingPoints = 10))
        // Normal denoising keeping 75% passes cleanly
        assertFalse(LaserCnnPostProcessor.shouldAbortOverRejection(inputPoints = 10_000, survivingPoints = 7_500))
        // Catastrophic mismatch keeping only 8% aborts and falls back to raw laser/
        assertTrue(LaserCnnPostProcessor.shouldAbortOverRejection(inputPoints = 10_000, survivingPoints = 800))
    }

    @Test
    fun physicsExcessRidgeGateKillsMonochromeAndWarmStepEdgesWhileKeepingRealLaserStripe() {
        val w = 384
        val h = 288
        val prob = FloatArray(w * h)
        val excess = FloatArray(w * h)

        // 1. Real vertical laser stripe at x=180 (y=40..240) with genuine local excess ridge (0.22).
        for (y in 40..240) {
            for (dx in -2..2) {
                val g = exp(-0.5 * dx * dx / 0.9).toFloat()
                prob[y * w + (180 + dx)] = g
                excess[y * w + (180 + dx)] = 0.22f * g
            }
        }
        // 2. Monochrome chair rail false positive across x=30..340 at y=260 (excess = 0.00 everywhere).
        for (x in 30..340) {
            prob[260 * w + x] = 0.95f
        }
        // 3. Warm wooden table step edge at x=60 (y=50..200): left side x<60 is warm wood (excess=0.18),
        //    right side x>=60 is shadow (excess=0.00) -> step edge, NOT a local ridge!
        for (y in 40..210) {
            for (x in 10 until 60) excess[y * w + x] = 0.18f
            prob[y * w + 60] = 0.92f
        }

        LaserCnnPostProcessor.applyPhysicsExcessRidgeGate(prob, excess, w, h)
        LaserCnnPostProcessor.suppressSecondaryProbRidges(prob, w, h)

        assertTrue("Real laser stripe center must survive untouched", prob[120 * w + 180] > 0.95f)
        assertEquals("Monochrome chair edge must be zeroed", 0.0f, prob[260 * w + 100], 1e-6f)
        assertEquals("Warm wooden table step edge must be zeroed", 0.0f, prob[120 * w + 60], 1e-6f)

        // Also confirm corridor-constrained recovery refuses off-corridor blobs even if excess were high.
        val coveredCols = BooleanArray(w)
        val coveredRows = BooleanArray(h)
        for (y in 40..240) if (y !in 110..135) coveredRows[y] = true
        // Inject a fake isolated ridge 130 px away at x=50 (outside +/-55 px corridor!)
        for (y in 110..135) {
            prob[y * w + 50] = 0.95f
            excess[y * w + 50] = 0.20f
        }
        val rec = LaserCnnPostProcessor.extractRecoveryPixels(
            prob, excess, w, h, coveredCols, coveredRows,
            verifiedCenterX = 180f, verifiedCenterY = 140f,
        )
        assertEquals("Should recover only the 26 uncovered rows inside the stripe corridor", 26, rec.size / 2)
        for (i in 0 until rec.size / 2) {
            assertTrue("Recovered pixel must lie on real stripe (~180), got ${rec[i * 2]}", abs(rec[i * 2] - 180f) < 2f)
        }
    }

    @Test
    fun splitGateAndRecoveryKeepsWarmWoodFullResPointsWhileBlockingMonochromeRecovery() {
        val w = 384
        val h = 288
        val gateProb = FloatArray(w * h)
        val recoverProb = FloatArray(w * h)
        val excess = FloatArray(w * h)

        // Warm wooden table baseline excess = 0.16 everywhere; real vertical laser stripe at x=190
        // has high CNN prob = 0.90, but 5x downscale dilutes its excess ridge on warm wood to only +0.02 (< 0.045!).
        for (i in excess.indices) excess[i] = 0.16f
        for (y in 40..240) {
            for (dx in -2..2) {
                val g = exp(-0.5 * dx * dx / 0.9).toFloat()
                gateProb[y * w + (190 + dx)] = 0.90f * g
                excess[y * w + (190 + dx)] = 0.16f + 0.02f * g
            }
        }
        // Monochrome off-stripe edge at x=60 (excess = 0.0, ridge = 0.0) that must NOT trigger recovery.
        for (y in 80..180) {
            for (dx in -4..4) excess[y * w + (60 + dx)] = 0.0f
            gateProb[y * w + 60] = 0.80f
        }

        LaserCnnPostProcessor.prepareGateAndRecoveryMaps(gateProb, excess, w, h, recoverProb)

        // Full-res warm-wood points along x=190 (u_src = 952.5) MUST be kept by gateFullResPoints!
        val pts = ArrayList<Float>()
        for (y in 60..220 step 4) {
            val uSrc = (190.0 + 0.5) * (1920.0 / w) - 0.5
            val vSrc = (y.toDouble() + 0.5) * (1440.0 / h) - 0.5
            val p = rayPlanePointMm(uSrc, vSrc)
            pts.add(p[0]); pts.add(p[1]); pts.add(p[2])
        }
        val gated = LaserCnnPostProcessor.gateFullResPoints(pts.toFloatArray(), testIntr, gateProb, w, h)
        assertEquals("Warm-wood full-res laser points must NOT be stripped by 384x288 ridge dilution", pts.size / 3, gated.keptMm.size / 3)

        // Recovery map must have zeroed the monochrome off-stripe edge at x=60!
        assertEquals("Monochrome edge must be zeroed in recovery map", 0.0f, recoverProb[120 * w + 60], 1e-6f)
    }

    @Test
    fun fullRes960x720PipelineScalesRidgeGateBounceSuppressionAndRecoveryCleanly() {
        assertEquals(960, LaserCnnNpu.CNN_W)
        assertEquals(720, LaserCnnNpu.CNN_H)
        val w = LaserCnnNpu.CNN_W
        val h = LaserCnnNpu.CNN_H
        val intr960 = LaserCnnPostProcessor.IntrinsicsModel(
            fx = 670.0, fy = 669.0, cx = 480.0, cy = 360.0,
            srcW = 960, srcH = 720,
            dist = doubleArrayOf(0.04, -0.05, -0.0002, 0.0008, 0.0),
        )
        fun rayPlane960(u: Double, v: Double): FloatArray {
            val ray = LaserCnnPostProcessor.undistortPixelToRay(u, v, intr960)
            val z = testPlane.dMm / (testPlane.nx * ray[0] + testPlane.ny * ray[1] + testPlane.nz)
            return floatArrayOf((ray[0] * z).toFloat(), (ray[1] * z).toFloat(), z.toFloat())
        }

        val gateProb = FloatArray(w * h)
        val recoverProb = FloatArray(w * h)
        val excess = FloatArray(w * h)

        // 1. Real full-res 960x720 wide laser stripe at x=450.3 (sigma = 3.2 px -> FWHM ~7.5 px) across y=80..620.
        val trueX = 450.3
        for (y in 80..620) {
            for (dx in -9..9) {
                val x = 450 + dx
                val d = x - trueX
                val g = exp(-0.5 * d * d / (3.2 * 3.2)).toFloat()
                gateProb[y * w + x] = exp(-0.5 * d * d / (2.2 * 2.2)).toFloat()
                excess[y * w + x] = 0.24f * g
            }
        }
        // 2. Bright overlapping mirror bounce at x=540 (rows 150..360) -> must be suppressed!
        for (y in 150..360) {
            for (dx in -6..6) {
                val x = 540 + dx
                val g = exp(-0.5 * dx * dx / (2.5 * 2.5)).toFloat()
                gateProb[y * w + x] = maxOf(gateProb[y * w + x], 0.98f * g)
                excess[y * w + x] = maxOf(excess[y * w + x], 0.30f * g)
            }
        }
        // 3. Warm wooden step edge at x=150 (left x<150 warm wood excess=0.18, right shadow excess=0.0) -> must be zeroed in recovery!
        for (y in 100..500) {
            for (x in 50 until 150) excess[y * w + x] = 0.18f
            gateProb[y * w + 150] = 0.90f
        }

        LaserCnnPostProcessor.prepareGateAndRecoveryMaps(gateProb, excess, w, h, recoverProb)

        // Wide 960x720 primary stripe survives scaled flankRadiusPx=15, bounce & step edge are killed!
        assertTrue("Primary stripe must survive gateProb", gateProb[250 * w + 450] > 0.95f)
        assertTrue("Wide 960x720 stripe must survive scaled excess ridge gate (r=15)", recoverProb[250 * w + 450] > 0.95f)
        assertEquals("Overlapping mirror bounce must be suppressed", 0.0f, gateProb[250 * w + 540], 1e-6f)
        assertEquals("Warm wood step edge must be zeroed in recovery map", 0.0f, recoverProb[250 * w + 150], 1e-6f)

        // Full-res gating: real points on rows 80..250 and 401..620 (matte-black gap on 251..400 = 150 rows!) + 50 bounce points.
        val pts = ArrayList<Float>()
        val realPts = ArrayList<DoubleArray>()
        for (y in 80..620) {
            if (y in 251..400) continue
            val p = rayPlane960(trueX, y.toDouble())
            pts.add(p[0]); pts.add(p[1]); pts.add(p[2])
            realPts += doubleArrayOf(p[0].toDouble(), p[1].toDouble(), p[2].toDouble())
        }
        val expectedReal = realPts.size
        for (i in 0 until 50) {
            val p = rayPlane960(540.0, 160.0 + i * 3.0)
            pts.add(p[0]); pts.add(p[1]); pts.add(p[2])
        }

        val gated = LaserCnnPostProcessor.gateFullResPoints(pts.toFloatArray(), intr960, gateProb, w, h)
        assertEquals("Should keep all real full-res points and strip all bounce points", expectedReal, gated.keptMm.size / 3)

        val fitted = LaserCnnPostProcessor.fitCaptureLaserPlane(realPts)
        assertNotNull(fitted)
        val rec2d = LaserCnnPostProcessor.extractRecoveryPixels(
            recoverProb, excess, w, h,
            gated.coveredCols, gated.coveredRows,
            verifiedCenterX = gated.verifiedCenterX,
            verifiedCenterY = gated.verifiedCenterY,
        )
        assertEquals("Should recover every single 1:1 row across the 150-row matte-black gap", 150, rec2d.size / 2)
        val rec3d = LaserCnnPostProcessor.triangulateRecoveryPixels(rec2d, intr960, fitted!!, w, h)
        assertEquals(150, rec3d.size / 3)
        for (i in 0 until 150) {
            val uCnn = rec2d[i * 2].toDouble()
            assertTrue("960x720 subpixel centroid bias too high: $uCnn", abs(uCnn - trueX) < 0.25)
            val err = abs(testPlane.nx * rec3d[i * 3] + testPlane.ny * rec3d[i * 3 + 1] + testPlane.nz * rec3d[i * 3 + 2] - testPlane.dMm)
            assertTrue("Recovered 3D point off capture plane by $err mm", err < 0.05)
        }
    }

    @Test
    fun fullRes960x720RecoverySnapsToRawOpticalExcessPeakNotBlurredCnnBlob() {
        val w = LaserCnnNpu.CNN_W
        val h = LaserCnnNpu.CNN_H
        val prob = FloatArray(w * h)
        val excess = FloatArray(w * h)
        val trueOpticalX = 420.4
        // Deliberately shift and broaden the CNN probability blob by +2.2 px while the raw
        // 960x720 optical excess ridge sits crisply at trueOpticalX = 420.4!
        for (y in 120..320) {
            for (dx in -10..10) {
                val x = 422 + dx
                val dp = x - (trueOpticalX + 2.2)
                prob[y * w + x] = exp(-0.5 * dp * dp / (3.8 * 3.8)).toFloat()
            }
            for (dx in -5..5) {
                val x = 420 + dx
                val de = x - trueOpticalX
                excess[y * w + x] = 0.20f * exp(-0.5 * de * de / (1.4 * 1.4)).toFloat()
            }
        }
        val rec = LaserCnnPostProcessor.extractRecoveryPixels(
            prob, excess, w, h,
            coveredCols = BooleanArray(w),
            coveredRows = BooleanArray(h),
        )
        assertTrue("Expected >= 180 recovered rows, got ${rec.size / 2}", rec.size / 2 >= 180)
        var meanErr = 0.0
        for (i in 0 until rec.size / 2) {
            meanErr += abs(rec[i * 2].toDouble() - trueOpticalX)
        }
        meanErr /= (rec.size / 2)
        assertTrue("Recovery must snap to sharp raw optical peak (<0.20 px), got $meanErr px", meanErr < 0.20)
    }
}
