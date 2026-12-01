package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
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
}
