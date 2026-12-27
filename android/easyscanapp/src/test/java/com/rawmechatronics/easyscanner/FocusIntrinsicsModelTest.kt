package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class FocusIntrinsicsModelTest {

    @Test
    fun recoversEmpiricalBreathingAndVcmCenterShiftAcross20To60Cm() {
        // Simulate Fold5 Wide lens calibrated at 3 stops across 20..60 cm (1.8 D, 3.0 D, 4.5 D)
        // plus Kalibr reference at 3.8 D:
        //   true fx(D) = 670.75 * (1 + 0.0065 * (D - 3.8))
        //   true fy(D) = 668.58 * (1 + 0.0062 * (D - 3.8))
        //   true cx(D) = 489.0 - 1.5 * (D - 3.8)
        //   true cy(D) = 362.7 + 0.9 * (D - 3.8)
        fun makeStop(d: Double, w: Double, h: Double, src: String): FocusIntrinsicsModel.Anchor {
            val sx = w / 960.0
            val sy = h / 720.0
            val fx960 = 670.75 * (1.0 + 0.0065 * (d - 3.8))
            val fy960 = 668.58 * (1.0 + 0.0062 * (d - 3.8))
            val cx960 = 489.0 - 1.5 * (d - 3.8)
            val cy960 = 362.7 + 0.9 * (d - 3.8)
            return FocusIntrinsicsModel.Anchor(
                focusDiopters = d,
                fx = fx960 * sx,
                fy = fy960 * sy,
                cx = (cx960 + 0.5) * sx - 0.5,
                cy = (cy960 + 0.5) * sy - 0.5,
                width = w,
                height = h,
                rmsPx = 0.45,
                source = src,
            )
        }

        // Mix resolutions (1920x1440 from in-app ChArUco + 960x720 from Kalibr) to test normalization!
        val model = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                makeStop(1.8, 1920.0, 1440.0, "charuco"),
                makeStop(3.0, 1920.0, 1440.0, "charuco"),
                makeStop(3.8, 960.0, 720.0, "kalibr"),
                makeStop(4.5, 1920.0, 1440.0, "charuco"),
            ),
        )

        assertTrue("Expected empirical curve to fit", model.hasEmpiricalCurve)
        val curve = model.fittedCurve!!
        assertEquals(0.0065, curve.fxFracPerD, 2e-4)
        assertEquals(0.0062, curve.fyFracPerD, 2e-4)
        assertEquals(-1.5, curve.cxPx960PerD, 0.05)
        assertEquals(0.9, curve.cyPx720PerD, 0.05)

        // Exact identity at Kalibr reference 3.8 D (preserves Kalibr stereo extrinsics untouched!).
        val atRef = model.correctionAt(3.8, 1920, 1440)
        assertTrue("Correction at refDiopters must be identity", atRef.isIdentity)

        // At 1.8 D (55 cm), evaluate for 1920x1440 (2x canonical) and 640x480 (2/3 canonical).
        val c1920 = model.correctionAt(1.8, 1920, 1440)
        assertTrue(c1920.usedEmpiricalCurve)
        assertEquals(1.0 + 0.0065 * (-2.0), c1920.fxScale, 5e-4)
        assertEquals(1.0 + 0.0062 * (-2.0), c1920.fyScale, 5e-4)
        assertEquals((-1.5 * (-2.0)) * 2.0, c1920.dCxPx, 0.1) // +6.0 px @ 1920w
        assertEquals((0.9 * (-2.0)) * 2.0, c1920.dCyPx, 0.1)  // -3.6 px @ 1440h

        // Above dMax (4.5 D): focal breathing still extrapolates linearly to 4.8 D, while VCM
        // principal-point shift clamps at the calibrated 4.5 D stop (+0.7 D from 3.8 D ref).
        val c640 = model.correctionAt(4.8, 640, 480)
        assertEquals(1.0 + 0.0065 * 1.0, c640.fxScale, 5e-4)
        assertEquals((-1.5 * 0.7) * (640.0 / 960.0), c640.dCxPx, 0.05) // -0.70 px @ 640w (clamped at 4.5 D)
        assertEquals((0.9 * 0.7) * (480.0 / 720.0), c640.dCyPx, 0.05)  // +0.42 px @ 480h (clamped at 4.5 D)
    }

    @Test
    fun clampsPrincipalPointShiftOutsideCalibratedStopsWhileKeepingFocalBreathing() {
        val model = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 1305.25, 1302.43, 970.92, 718.99, 1920.0, 1440.0, 0.35, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 1325.53, 1323.35, 976.09, 721.49, 1920.0, 1440.0, 0.56, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 1351.52, 1347.56, 985.04, 717.89, 1920.0, 1440.0, 0.58, "focus_curve"),
            ),
        )
        assertTrue(model.hasEmpiricalCurve)
        val atMin = model.correctionAt(1.8, 640, 480)
        val atFar = model.correctionAt(0.5, 640, 480)
        assertEquals("cx shift below dMin must clamp to first knot", atMin.dCxPx, atFar.dCxPx, 1e-9)
        assertEquals("cy shift below dMin must clamp to first knot", atMin.dCyPx, atFar.dCyPx, 1e-9)
        assertTrue("fx breathing must still decrease toward infinity", atFar.fxScale < atMin.fxScale)
        assertTrue("fy breathing must still decrease toward infinity", atFar.fyScale < atMin.fyScale)

        val atMax = model.correctionAt(4.5, 640, 480)
        val atMacro = model.correctionAt(7.2, 640, 480)
        assertEquals("cx shift above dMax must clamp to last knot", atMax.dCxPx, atMacro.dCxPx, 1e-9)
        assertEquals("cy shift above dMax must clamp to last knot", atMax.dCyPx, atMacro.dCyPx, 1e-9)
        assertTrue("fx breathing must still increase into macro", atMacro.fxScale > atMax.fxScale)
        assertTrue("fy breathing must still increase into macro", atMacro.fyScale > atMax.fyScale)
        assertTrue("Identity at refDiopters must remain exact", model.correctionAt(3.8, 640, 480).isIdentity)
    }

    @Test
    fun fallsBackToThinLensAnchoredAtKalibrRefWhenUnderTwoStops() {
        val model = FocusIntrinsicsModel(refDiopters = 3.8, focalLengthMm = 5.4, anchors = emptyList())
        assertFalse(model.hasEmpiricalCurve)
        val c = model.correctionAt(2.2, 960, 720)
        assertFalse(c.usedEmpiricalCurve)
        val expected = FocusSweepController.focusBreathingScale(2.2, 3.8, 5.4)
        assertEquals(expected, c.fxScale, 1e-9)
        assertEquals(expected, c.fyScale, 1e-9)
        assertEquals(0.0, c.dCxPx, 1e-9)
        assertEquals(0.0, c.dCyPx, 1e-9)
    }

    @Test
    fun rejectsImplausibleOutlierStopAndPersistsJsonRoundTrip() {
        val bad = FocusIntrinsicsModel(
            refDiopters = 3.8,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(2.0, 670.0, 670.0, 480.0, 360.0, 960.0, 720.0),
                FocusIntrinsicsModel.Anchor(4.5, 820.0, 820.0, 480.0, 360.0, 960.0, 720.0), // +9%/D impossible!
            ),
        )
        assertNull("Implausible +9%/D slope must be rejected", bad.fittedCurve)

        val tmp = java.nio.file.Files.createTempDirectory("focus-curve-test").toFile()
        try {
            val good = FocusIntrinsicsModel(
                refDiopters = 3.8,
                focalLengthMm = 5.4,
                anchors = listOf(
                    FocusIntrinsicsModel.Anchor(1.8, 662.0, 660.0, 492.0, 361.0, 960.0, 720.0, 0.4, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(4.5, 674.0, 672.0, 488.0, 364.0, 960.0, 720.0, 0.5, "focus_curve"),
                ),
            )
            val file = File(tmp, FocusIntrinsicsModel.FILE_NAME)
            assertTrue(good.saveToFile(file))
            val reloaded = FocusIntrinsicsModel.load(tmp, 5.4)
            assertNotNull(reloaded.fittedCurve)
            assertEquals(2, reloaded.anchors.size)
            val gCurve = good.fittedCurve!!
            val rCurve = reloaded.fittedCurve!!
            assertEquals(gCurve.fxFracPerD, rCurve.fxFracPerD, 1e-6)
            assertEquals(gCurve.cxPx960PerD, rCurve.cxPx960PerD, 1e-6)
        } finally {
            tmp.deleteRecursively()
        }
    }

    @Test
    fun fitsRealFold5SamePipelineFocusCurveWithoutKalibrOffsetDistortionAndRejectsBackwardsSlope() {
        // Real Fold5 3-stop dataset + Kalibr 3.8D anchor (which has a +10 px static distortion-model offset).
        val fold5 = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 1280.015, 1277.411, 975.990, 715.224, 1920.0, 1440.0, 0.45, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 1310.380, 1307.968, 968.744, 710.253, 1920.0, 1440.0, 0.47, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.8, 670.749, 668.582, 488.985, 362.710, 960.0, 720.0, 0.54, "kalibr_stereo_60hz"),
                FocusIntrinsicsModel.Anchor(4.5, 1327.686, 1324.827, 964.017, 720.359, 1920.0, 1440.0, 0.80, "focus_curve"),
            ),
        )
        val c = fold5.fittedCurve
        assertNotNull("Expected clean 3-stop Fold5 curve to pass validation", c)
        c!!
        assertEquals(3, c.anchorCount)
        assertTrue("Expected tight residual <= 3.5 px (got ${c.maxResidualPx960})", c.maxResidualPx960 < 3.5)
        assertEquals(0.0144, c.fxFracPerD, 0.001)
        assertEquals(0.0144, c.fyFracPerD, 0.001)
        assertEquals(-2.33, c.cxPx960PerD, 0.15)
        assertTrue("Exact identity at Kalibr 3.8D must still hold", fold5.correctionAt(3.8, 1920, 1440).isIdentity)

        // Backwards negative breathing from a blurry mis-positioned stop must be rejected!
        val backwards = FocusIntrinsicsModel(
            refDiopters = 3.8,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 1310.0, 1308.0, 974.7, 724.2, 1920.0, 1440.0, 0.55, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 1300.7, 1298.2, 968.8, 720.7, 1920.0, 1440.0, 0.54, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 1266.2, 1260.7, 982.0, 703.0, 1920.0, 1440.0, 0.88, "focus_curve"),
            ),
        )
        assertNull("Backwards negative focus-breathing fit must be rejected", backwards.fittedCurve)

        // Factory 0D + Kalibr 3.8D auto-breathing fallback when no multi-stop curve exists.
        val autoFk = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(3.8, 670.75, 668.58, 488.99, 362.71, 960.0, 720.0, 0.54, "kalibr"),
            ),
            factoryInfinityFx960 = 648.27,
            factoryInfinityFy960 = 647.69,
        )
        assertNotNull("Expected Factory(0D)+Kalibr(3.8D) auto-breathing slope", autoFk.factoryKalibrSlopePerD)
        assertEquals(0.0088, autoFk.factoryKalibrSlopePerD!!.first, 0.001)
    }

    @Test
    fun piecewiseLinearInterpolationHitsNonLinearVcmKnotsAndSuggestsGapStops() {
        // Real 40-view Fold5 3-stop dataset (1.8 D, 3.0 D, 4.5 D) with curved VCM cx rail:
        //   1.8 -> 3.0 D: +3.57 px/D (@960w)
        //   3.0 -> 4.5 D: +4.07 px/D (@960w)
        val model = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 1322.73, 1318.73, 966.23, 716.07, 1920.0, 1440.0, 0.37, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 1323.78, 1320.76, 974.79, 714.91, 1920.0, 1440.0, 0.57, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.8, 670.75, 668.58, 488.99, 362.71, 960.0, 720.0, 0.54, "kalibr_stereo_60hz"),
                FocusIntrinsicsModel.Anchor(4.5, 1325.79, 1321.64, 986.99, 715.61, 1920.0, 1440.0, 0.59, "focus_curve"),
            ),
        )
        assertTrue(model.hasEmpiricalCurve)
        assertEquals(3, model.curveKnots.size)
        assertTrue("Identity at Kalibr 3.8D must still hold", model.correctionAt(3.8, 960, 720).isIdentity)

        // Smooth Huber-linear principal-point shift tracks the VCM rail slope without dot-to-dot noise:
        val c18 = model.correctionAt(1.8, 960, 720)
        val c30 = model.correctionAt(3.0, 960, 720)
        val c45 = model.correctionAt(4.5, 960, 720)
        assertTrue("Expected monotonic cx shift across 1.8->3.0->4.5 D", c18.dCxPx < c30.dCxPx && c30.dCxPx < c45.dCxPx)
        assertEquals((986.99 - 966.23) * 0.5, c45.dCxPx - c18.dCxPx, 0.35)

        // Gap suggestion for [1.8, 3.0, 4.5 D] -> [3.8 D (~26 cm), 2.4 D (~42 cm)] in exact 0.1 D steps!
        val gaps = model.suggestedGapStops()
        assertEquals(2, gaps.size)
        assertEquals(3.8f, gaps[0], 1e-4f)
        assertEquals(2.4f, gaps[1], 1e-4f)

        // Filling the 2 gaps keeps all 3 original stops -> 5 piecewise knots; next suggestion extends edges!
        val filled = model
            .withAnchor(FocusIntrinsicsModel.Anchor(3.8, 1324.80, 1321.25, 981.30, 715.28, 1920.0, 1440.0, 0.48, "focus_curve"))
            .withAnchor(FocusIntrinsicsModel.Anchor(2.4, 1323.25, 1319.75, 970.50, 715.49, 1920.0, 1440.0, 0.42, "focus_curve"))
        assertTrue(filled.hasEmpiricalCurve)
        assertEquals(5, filled.curveKnots.size)
        val ext = filled.suggestedGapStops()
        assertEquals(5.5f, ext[0], 1e-4f)
        assertEquals(1.4f, ext[1], 1e-4f)

        // A blurry outlier gap stop with a wild +25 px jump must fail validation with a clear reason!
        val poisoned = model.withAnchor(
            FocusIntrinsicsModel.Anchor(3.8, 1324.80, 1321.25, 1020.0, 715.28, 1920.0, 1440.0, 0.90, "focus_curve"),
        )
        assertNull("Blurry outlier gap stop must be rejected", poisoned.fittedCurve)
        assertTrue("Expected descriptive rejectionReason", poisoned.rejectionReason.contains("center"))

        // Realistic Fold5 table-board 3-stop curve (+1.29%/D) + a 3.8 D gap stop with normal
        // ~1.3% (~18 px @ 1920) focal-length ChArUco variance MUST pass (not penalized by small 0.7 D spacing!).
        val table3 = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 1305.25, 1302.43, 970.92, 718.99, 1920.0, 1440.0, 0.35, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 1325.53, 1323.35, 976.09, 721.49, 1920.0, 1440.0, 0.56, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 1351.52, 1347.56, 985.04, 717.89, 1920.0, 1440.0, 0.58, "focus_curve"),
            ),
        )
        assertTrue(table3.hasEmpiricalCurve)
        val withRealisticGap = table3.withAnchor(
            FocusIntrinsicsModel.Anchor(3.8, 1321.0, 1318.5, 981.0, 719.2, 1920.0, 1440.0, 0.45, "focus_curve"),
        )
        assertTrue(
            "Realistic gap stop within ±1.5% fx must pass (reason=${withRealisticGap.rejectionReason})",
            withRealisticGap.hasEmpiricalCurve,
        )
        // Smooth linear (fx, fy) evaluation (RT-P1-34): even though the raw 3.8 D knot dipped
        // below 3.0 D (1321.0 < 1325.53), evaluated fxScale/fyScale must remain strictly monotonic
        // with no negative local slope on [3.0..3.8 D] and no +1.4% refDiopters dip bias, while
        // (cx, cy) retains exact piecewise-linear curved VCM rail interpolation.
        val g18 = withRealisticGap.correctionAt(1.8, 1920, 1440)
        val g30 = withRealisticGap.correctionAt(3.0, 1920, 1440)
        val g38 = withRealisticGap.correctionAt(3.8, 1920, 1440)
        val g45 = withRealisticGap.correctionAt(4.5, 1920, 1440)
        assertTrue("Exact identity at refDiopters 3.8 D", g38.isIdentity)
        assertTrue("fxScale must increase monotonically across noisy knot (1.8->3.0->3.8->4.5 D)",
            g18.fxScale < g30.fxScale && g30.fxScale < g38.fxScale && g38.fxScale < g45.fxScale)
        assertTrue("fyScale must increase monotonically across noisy knot (1.8->3.0->3.8->4.5 D)",
            g18.fyScale < g30.fyScale && g30.fyScale < g38.fyScale && g38.fyScale < g45.fyScale)
        // Smooth Huber-linear cx shift tracks the linear rail cleanly without noisy knot kinks.
        assertEquals(976.09 - 981.0, g30.dCxPx, 0.75)
        assertEquals(985.04 - 981.0, g45.dCxPx, 0.75)
    }

    @Test
    fun singleStopFocalGuardCatchesParallelMotionBlowupOnStop1() {
        val kalibrRef = FocusIntrinsicsModel.Anchor(
            focusDiopters = 3.8,
            fx = 670.75, fy = 668.58, cx = 488.99, cy = 362.71,
            width = 960.0, height = 720.0, rmsPx = 0.54, source = "kalibr",
        )
        // Real 20:50 Fold5 parallel-motion degenerate stop: fx inflated to 2029 (+51% off 1341)!
        val badParallel = FocusIntrinsicsModel.Anchor(
            focusDiopters = 4.5,
            fx = 2029.1, fy = 2027.8, cx = 1020.0, cy = 720.0,
            width = 1920.0, height = 1440.0, rmsPx = 0.30, source = "focus_curve",
        )
        val err = FocusIntrinsicsModel.validateSingleStopAgainstRef(badParallel, kalibrRef)
        assertTrue("Expected parallel-motion stop to be rejected", err != null && err.contains("half-ball"))

        // Real 20:36 Fold5 half-ball tilted stops (1.8 D -> 1305, 4.5 D -> 1351) MUST pass!
        val goodFar = FocusIntrinsicsModel.Anchor(1.8, 1305.25, 1302.43, 970.92, 718.99, 1920.0, 1440.0, 0.35, "focus_curve")
        val goodNear = FocusIntrinsicsModel.Anchor(4.5, 1351.52, 1347.56, 985.04, 717.89, 1920.0, 1440.0, 0.58, "focus_curve")
        assertNull(FocusIntrinsicsModel.validateSingleStopAgainstRef(goodFar, kalibrRef))
        assertNull(FocusIntrinsicsModel.validateSingleStopAgainstRef(goodNear, kalibrRef))
    }

    @Test
    fun boxAndLaserAfClampToCalibratedFocusCurveRange() {
        // With calibrated K(D) curve [1.8 .. 4.5 D], both Box AF and Live Laser AF clamp to [1.45 .. 4.85 D].
        val calRange = 1.8 to 4.5
        assertEquals(
            4.85,
            FrameProcessor.clampAfDioptersToModel(
                rawD = 8.0,
                maxFocusDiopters = 10.0,
                refFocusDiopters = 3.8,
                maxDriftD = 1.6,
                calibratedRangeDiopters = calRange,
            ),
            1e-6,
        )
        assertEquals(
            1.45,
            FrameProcessor.clampAfDioptersToModel(
                rawD = 0.6,
                maxFocusDiopters = 10.0,
                refFocusDiopters = 3.8,
                maxDriftD = 1.6,
                calibratedRangeDiopters = calRange,
            ),
            1e-6,
        )
        assertEquals(
            3.1,
            FrameProcessor.clampAfDioptersToModel(
                rawD = 3.1,
                maxFocusDiopters = 10.0,
                refFocusDiopters = 3.8,
                maxDriftD = 1.6,
                calibratedRangeDiopters = calRange,
            ),
            1e-6,
        )
        // Without empirical curve, falls back to VIO-safe ±1.6 D around 3.8 D -> [2.2 .. 5.4 D].
        assertEquals(
            5.4,
            FrameProcessor.clampAfDioptersToModel(
                rawD = 8.0,
                maxFocusDiopters = 10.0,
                refFocusDiopters = 3.8,
                maxDriftD = 1.6,
                calibratedRangeDiopters = null,
            ),
            1e-6,
        )
        assertEquals(
            2.2,
            FrameProcessor.clampAfDioptersToModel(
                rawD = 0.8,
                maxFocusDiopters = 10.0,
                refFocusDiopters = 3.8,
                maxDriftD = 1.6,
                calibratedRangeDiopters = null,
            ),
            1e-6,
        )
    }

    @Test
    fun toJsonAndWithAnchorAlwaysSerializeCanonical960x720() {
        val m = FocusIntrinsicsModel(refDiopters = 3.8, focalLengthMm = 5.4)
            .withAnchor(FocusIntrinsicsModel.Anchor(1.8, 1310.0, 1308.0, 959.5, 719.5, 1920.0, 1440.0, 0.40, "focus_curve"))
            .withAnchor(FocusIntrinsicsModel.Anchor(4.5, 1334.0, 1332.0, 963.5, 721.5, 1920.0, 1440.0, 0.50, "focus_curve"))
        assertEquals(2, m.anchors.size)
        for (a in m.anchors) {
            assertEquals(960.0, a.width, 1e-9)
            assertEquals(720.0, a.height, 1e-9)
        }
        val json = m.toJson()
        val arr = json.getJSONArray("anchors")
        assertEquals(960.0, arr.getJSONObject(0).getDouble("width"), 1e-9)
        assertEquals(720.0, arr.getJSONObject(0).getDouble("height"), 1e-9)
        assertEquals(655.0, arr.getJSONObject(0).getDouble("fx"), 1e-6)
        assertEquals(479.5, arr.getJSONObject(0).getDouble("cx"), 1e-6)
    }

    @Test
    fun loadPreservesSavedMultiStopFocusCurveAcrossLiveIntrinsicsUpdatesAndCurvedVcmStops() {
        val tmp = java.nio.file.Files.createTempDirectory("focus_preserve_test").toFile()
        try {
            val factory = IntrinsicsGuess(
                fx = 648.27, fy = 647.69, cx = 480.0, cy = 360.0,
                dist = DoubleArray(5), width = 960.0, height = 720.0,
            )
            // Real Fold5 7-stop curve (1.4..5.5 D, 18..71 cm) with curved VCM cx at 1.4 D (maxResidualPx960 = 4.58 px).
            val fold5SevenStop = FocusIntrinsicsModel(
                refDiopters = 3.8,
                focalLengthMm = 5.4,
                anchors = listOf(
                    FocusIntrinsicsModel.Anchor(1.4, 651.198, 649.622, 485.642, 365.939, 960.0, 720.0, 0.091, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(1.8, 656.860, 655.596, 478.116, 362.840, 960.0, 720.0, 0.184, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(2.4, 655.295, 653.841, 478.570, 363.843, 960.0, 720.0, 0.204, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(3.0, 659.669, 658.955, 479.332, 362.786, 960.0, 720.0, 0.233, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(3.8, 660.523, 659.402, 478.957, 363.195, 960.0, 720.0, 0.217, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(4.5, 665.114, 664.468, 478.277, 363.564, 960.0, 720.0, 0.243, "focus_curve"),
                    FocusIntrinsicsModel.Anchor(5.5, 673.149, 672.257, 481.335, 362.069, 960.0, 720.0, 0.322, "focus_curve"),
                ),
            )
            assertTrue("Expected 7-stop Fold5 curve to fit cleanly", fold5SevenStop.hasEmpiricalCurve)
            val curveFile = File(tmp, FocusIntrinsicsModel.FILE_NAME)
            assertTrue(fold5SevenStop.saveToFile(curveFile))
            curveFile.setLastModified(1_700_000_000_000L)

            // Newer live_intrinsics.json from Full Rig Calibration must NEVER silence or invalidate wide_focus_curve.json!
            val liveFile = File(tmp, "live_intrinsics.json")
            liveFile.writeText(
                """{"calibrated":true,"source":"onphone_rig_calib","width":960,"height":720,"fx":662.95,"fy":663.29,"cx":481.58,"cy":362.40,"focus_diopters":3.8,"rms_px":0.346}""",
            )
            liveFile.setLastModified(1_700_000_060_000L)

            val loaded = FocusIntrinsicsModel.load(tmp, focalLengthMm = 5.4, factoryGuess = factory)
            assertTrue("Saved 7-stop focus curve must remain active on load", loaded.hasEmpiricalCurve)
            assertEquals(7, loaded.curveKnots.size)
            assertTrue("Exact identity at live_intrinsics.json refDiopters (3.8 D)", loaded.correctionAt(3.8, 1920, 1440).isIdentity)
        } finally {
            tmp.deleteRecursively()
        }
    }

    @Test
    fun huberLinearCxNeutralizesFarStopOutlierOnRealFold5SevenStopCurve() {
        // Real Fold5 7-stop curve where 1.4 D (71 cm, tiny far board) had rms=0.091 px and a +7 px cx outlier.
        val fold5SevenStop = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.4, 651.198, 649.622, 485.642, 365.939, 960.0, 720.0, 0.091, "focus_curve"),
                FocusIntrinsicsModel.Anchor(1.8, 656.860, 655.596, 478.116, 362.840, 960.0, 720.0, 0.184, "focus_curve"),
                FocusIntrinsicsModel.Anchor(2.4, 655.295, 653.841, 478.570, 363.843, 960.0, 720.0, 0.204, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 659.669, 658.955, 479.332, 362.786, 960.0, 720.0, 0.233, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.8, 660.523, 659.402, 478.957, 363.195, 960.0, 720.0, 0.217, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 665.114, 664.468, 478.277, 363.564, 960.0, 720.0, 0.243, "focus_curve"),
                FocusIntrinsicsModel.Anchor(5.5, 673.149, 672.257, 481.335, 362.069, 960.0, 720.0, 0.322, "focus_curve"),
            ),
        )
        assertTrue("7-stop Fold5 curve must pass Huber validation (reason=${fold5SevenStop.rejectionReason})", fold5SevenStop.hasEmpiricalCurve)
        // Previously dot-to-dot piecewise interpolation jumped +7.5 px between 1.8 D and 1.4 D!
        // Smooth Huber-linear cx must keep the 1.4..1.8 D step tiny (< 0.6 px @ 960w).
        val c14 = fold5SevenStop.correctionAt(1.4, 960, 720)
        val c18 = fold5SevenStop.correctionAt(1.8, 960, 720)
        val c30 = fold5SevenStop.correctionAt(3.0, 960, 720)
        val c45 = fold5SevenStop.correctionAt(4.5, 960, 720)
        assertTrue("1.4->1.8 D cx jump must not blow up (got ${c14.dCxPx - c18.dCxPx})", kotlin.math.abs(c14.dCxPx - c18.dCxPx) < 0.6)
        assertTrue("3.0->4.5 D cx shift must stay smooth (< 1.5 px, got ${c45.dCxPx - c30.dCxPx})", kotlin.math.abs(c45.dCxPx - c30.dCxPx) < 1.5)
    }

    @Test
    fun fitsPdafFocusDistanceMapWithZoneBinningOutliersAndJsonRoundTrip() {
        // True VCM curve: D_cmd = 1.04 * (1 / Z_true) + 0.48 D (like Fold5 APPROXIMATE HAL).
        // Simulate heavy dwell at 30 cm (40 frames) + 5 frames each at 20, 25, 38, 52 cm + 3 hunt outliers.
        val samples = ArrayList<FocusIntrinsicsModel.FocusDistanceSample>()
        fun addZone(zM: Double, n: Int, jitter: Double = 0.015) {
            val dTrue = 1.0 / zM
            for (i in 0 until n) {
                val sign = if (i % 2 == 0) 1.0 else -1.0
                val dCmd = 1.04 * dTrue + 0.48 + sign * jitter * ((i % 3) * 0.5)
                samples.add(FocusIntrinsicsModel.FocusDistanceSample(zM, dCmd))
            }
        }
        addZone(0.20, 5)
        addZone(0.25, 5)
        addZone(0.30, 40)
        addZone(0.38, 5)
        addZone(0.52, 5)
        // Inject 3 transient PDAF hunt outliers (+2.0 D spikes).
        samples.add(FocusIntrinsicsModel.FocusDistanceSample(0.30, 6.2))
        samples.add(FocusIntrinsicsModel.FocusDistanceSample(0.25, 6.8))
        samples.add(FocusIntrinsicsModel.FocusDistanceSample(0.52, 4.1))

        val (map, reason) = FocusIntrinsicsModel.fitFocusDistanceMap(samples)
        assertNotNull("Expected valid PDAF map fit, got reason=$reason", map)
        map!!
        assertEquals(1.04, map.gain, 0.02)
        assertEquals(0.48, map.offsetD, 0.04)
        assertEquals(5, map.binCount)
        assertTrue("Expected low MAD (< 0.05 D), got ${map.madD}", map.madD < 0.05)

        // Forward and inverse mapping at 28 cm (3.571 D true -> 4.194 D cmd).
        val model = FocusIntrinsicsModel(refDiopters = 3.8).withFocusDistanceMap(map)
        assertTrue(model.hasFocusDistanceMap)
        val cmd28 = model.commandDioptersForDistanceM(0.28)
        assertEquals(1.04 / 0.28 + 0.48, cmd28, 0.04)
        assertEquals(0.28, model.trueDistanceMForCommandD(cmd28), 0.003)

        // JSON persistence works even with ZERO K(D) stops, and survives withAnchor()!
        val tmp = java.nio.file.Files.createTempDirectory("pdaf-map-test").toFile()
        try {
            val file = File(tmp, FocusIntrinsicsModel.FILE_NAME)
            assertTrue(model.saveToFile(file))
            val reloaded = FocusIntrinsicsModel.load(tmp, focalLengthMm = 5.4)
            assertTrue("PDAF map must persist even without K(D) curve stops", reloaded.hasFocusDistanceMap)
            val rMap = reloaded.focusDistanceMap!!
            assertEquals(map.gain, rMap.gain, 1e-6)
            assertEquals(map.offsetD, rMap.offsetD, 1e-6)

            val withStop = reloaded.withAnchor(
                FocusIntrinsicsModel.Anchor(3.0, 660.0, 660.0, 480.0, 360.0, 960.0, 720.0, 0.3, "focus_curve"),
            )
            assertTrue("withAnchor() must preserve PDAF map", withStop.hasFocusDistanceMap)
        } finally {
            tmp.deleteRecursively()
        }

        // Narrow span (< 0.9 D) must be rejected cleanly.
        val narrow = (0 until 15).map { i ->
            val z = 0.29 + i * 0.001
            FocusIntrinsicsModel.FocusDistanceSample(z, 1.0 / z + 0.4)
        }
        val (badNarrow, narrowReason) = FocusIntrinsicsModel.fitFocusDistanceMap(narrow)
        assertNull("Narrow span must be rejected", badNarrow)
        assertTrue(narrowReason.isNotBlank())
    }
}
