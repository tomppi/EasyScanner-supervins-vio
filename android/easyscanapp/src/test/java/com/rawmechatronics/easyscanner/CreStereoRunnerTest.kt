package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CreStereoRunnerTest {

    @Test
    fun scaleKPreservesPixelCentreAndAspect() {
        val g = IntrinsicsGuess(
            fx = 2755.15,
            fy = 2752.70,
            cx = 2048.50,
            cy = 1543.37,
            dist = doubleArrayOf(0.075, -0.101, 0.0, 0.0, 0.040),
            width = 4080.0,
            height = 3060.0,
        )
        val k960 = CreStereoRunner.scaleK(g, 960, 720)
        assertEquals(648.27, k960[0], 0.05)
        assertEquals(647.69, k960[1], 0.05)
        assertEquals(481.62, k960[2], 0.05)
        assertEquals(362.76, k960[3], 0.05)
    }

    @Test
    fun scaleKAccountsForScalerCropRegionAndZoomRatio() {
        val uw = IntrinsicsGuess(
            fx = 1578.66,
            fy = 1576.85,
            cx = 2000.0,
            cy = 1500.0,
            dist = DoubleArray(5),
            width = 4000.0,
            height = 3000.0,
        )
        // Explicit 1.54x centered crop (2600x1950 inside 4000x3000)
        val cropped = CreStereoRunner.scaleK(
            uw, 960, 720,
            CreStereoRunner.StreamCrop(700, 525, 2600, 1950, 1.0f),
        )
        assertEquals(1578.66 * (960.0 / 2600.0), cropped[0], 0.1)
        assertEquals(480.0, cropped[2], 0.5)
        assertEquals(360.0, cropped[3], 0.5)

        // API 30+ CONTROL_ZOOM_RATIO=1.54f with full active-array crop rect
        val zoomed = CreStereoRunner.scaleK(
            uw, 960, 720,
            CreStereoRunner.StreamCrop(0, 0, 4000, 3000, 1.54f),
        )
        assertEquals(1578.66 * (960.0 / 4000.0) * 1.54, zoomed[0], 0.1)
        assertEquals(480.0, zoomed[2], 0.5)
        assertEquals(360.0, zoomed[3], 0.5)
    }

    @Test
    fun padDist5HandlesShortArrays() {
        val padded = CreStereoRunner.padDist5(doubleArrayOf(-0.01, 0.02))
        assertEquals(5, padded.size)
        assertEquals(-0.01, padded[0], 1e-9)
        assertEquals(0.02, padded[1], 1e-9)
        assertEquals(0.0, padded[2], 1e-9)
        assertEquals(0.0, padded[4], 1e-9)
    }

    @Test
    fun depthColormapMapsNearWarmAndFarCool() {
        val invalid = CreStereoRunner.depthToColorArgb(0f)
        val near = CreStereoRunner.depthToColorArgb(0.18f)
        val far = CreStereoRunner.depthToColorArgb(1.40f)
        val nearR = (near shr 16) and 0xff
        val nearB = near and 0xff
        val farR = (far shr 16) and 0xff
        val farB = far and 0xff
        assertTrue("near should be warm red/orange", nearR > nearB + 80)
        assertTrue("far should be cool blue", farB > farR + 60)
        assertTrue("invalid should be dark", ((invalid shr 16) and 0xff) < 40)
    }

    @Test
    fun scaleKNormalizesActiveArrayCropForCalibratedAnalysisIntrinsicsAndComposesZoom() {
        // Calibrated analysis-resolution Wide intrinsics (960x720) paired with a 4080x3060 active-array crop.
        val calWide = IntrinsicsGuess(
            fx = 650.0,
            fy = 648.0,
            cx = 480.0,
            cy = 360.0,
            dist = doubleArrayOf(0.05, -0.08, 0.001, -0.001, 0.02),
            width = 960.0,
            height = 720.0,
        )
        // Full active-array crop (no zoom): must NOT subtract active-array pixels or alter K.
        val fullCrop = CreStereoRunner.scaleK(
            calWide, 960, 720,
            CreStereoRunner.StreamCrop(0, 0, 4080, 3060, 1.0f, activeWidth = 4080, activeHeight = 3060),
        )
        assertEquals(650.0, fullCrop[0], 0.05)
        assertEquals(648.0, fullCrop[1], 0.05)
        assertEquals(480.0, fullCrop[2], 0.1)
        assertEquals(360.0, fullCrop[3], 0.1)

        // Centered 75% active-array crop (3060x2295 inside 4080x3060) + 2.0x zoomRatio = 8/3x focal scale.
        val composed = CreStereoRunner.scaleK(
            calWide, 960, 720,
            CreStereoRunner.StreamCrop(510, 382, 3060, 2296, 2.0f),
            activeW = 4080,
            activeH = 3060,
        )
        val expectedScaleX = (4080.0 / 3060.0) * 2.0
        val expectedScaleY = (3060.0 / 2296.0) * 2.0
        assertEquals(650.0 * expectedScaleX, composed[0], 0.25)
        assertEquals(648.0 * expectedScaleY, composed[1], 0.25)
        // Principal point must stay near image center (480, 360), never negative.
        assertEquals(480.0, composed[2], 2.0)
        assertEquals(360.0, composed[3], 2.0)
    }

    @Test
    fun isCalibratedStreamIntrinsicsDistinguishesKalibrFromFactoryGuess() {
        val factoryUw = IntrinsicsGuess(
            fx = 1578.0, fy = 1576.0, cx = 2000.0, cy = 1500.0,
            dist = doubleArrayOf(-0.04, 0.08, 0.0, 0.0, -0.02),
            width = 4000.0, height = 3000.0,
        )
        assertFalse(CreStereoRunner.isCalibratedStreamIntrinsics(factoryUw, activeW = 4000, activeH = 3000))

        val kalibrUwAnalysis = IntrinsicsGuess(
            fx = 540.0, fy = 539.0, cx = 478.0, cy = 359.0,
            dist = doubleArrayOf(-0.05, 0.09, 0.0, 0.0, -0.01),
            width = 960.0, height = 720.0,
        )
        assertTrue(CreStereoRunner.isCalibratedStreamIntrinsics(kalibrUwAnalysis, activeW = 4000, activeH = 3000))

        val kalibrFullWithTangential = factoryUw.copy(dist = doubleArrayOf(-0.04, 0.08, 0.0012, -0.0008, -0.02))
        assertTrue(CreStereoRunner.isCalibratedStreamIntrinsics(kalibrFullWithTangential, activeW = 4000, activeH = 3000))
    }
}
