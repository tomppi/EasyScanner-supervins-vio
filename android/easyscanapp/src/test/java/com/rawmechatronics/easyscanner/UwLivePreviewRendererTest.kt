package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class UwLivePreviewRendererTest {

    @Test
    fun dualPreviewLayoutPicksSideBySideOnWideScreenAndStackedOnTallScreen() {
        // Fold5 unfolded inner screen: side-by-side 3:4 gives 902x1203 each (bigger than stacked)
        val inner = DualPreviewLayout.compute(
            availW = 1812,
            availH = 1335,
            ratioW = 3f,
            ratioH = 4f,
            dualEnabled = true,
            gapPx = 8,
        )
        assertTrue("Expected horizontal side-by-side on wide Fold5 inner screen", inner.horizontal)
        assertEquals(902, inner.streamWidth)
        assertEquals(1202, inner.streamHeight)

        // Fold5 folded cover screen: stacked 3:4 gives ~525x700 each (much bigger than 448x597 side-by-side)
        val cover = DualPreviewLayout.compute(
            availW = 904,
            availH = 1406,
            ratioW = 3f,
            ratioH = 4f,
            dualEnabled = true,
            gapPx = 6,
        )
        assertFalse("Expected vertical stacked layout on narrow tall cover screen", cover.horizontal)
        assertEquals(525, cover.streamWidth)
        assertEquals(700, cover.streamHeight)

        // Single-cam mode fills full width on cover screen
        val single = DualPreviewLayout.compute(
            availW = 904,
            availH = 1238,
            ratioW = 3f,
            ratioH = 4f,
            dualEnabled = false,
            gapPx = 6,
        )
        assertEquals(904, single.streamWidth)
        assertEquals(1205, single.streamHeight)
    }

    @Test
    fun downsampleYuvToArgbRotates90ClockwiseAndDecodesColorAndDarkStats() {
        val w = 16
        val h = 12
        val y = ByteArray(w * h) { 16 } // dark background (luma 16 < 28)
        val uvW = w / 2
        val uvH = h / 2
        val u = ByteArray(uvW * uvH) { 128.toByte() }
        val v = ByteArray(uvW * uvH) { 128.toByte() }

        // Place a bright green pixel cluster at top-left (x=0..1, y=0..1): Y=200, U=44, V=21 -> bright green
        for (py in 0 until 2) {
            for (px in 0 until 2) {
                y[py * w + px] = 200.toByte()
            }
        }
        u[0] = 44.toByte()
        v[0] = 21.toByte()

        val out = IntArray((w / 2) * (h / 2))
        val stats = UwLivePreviewRenderer.downsampleYuvToArgb(
            y = y,
            u = u,
            v = v,
            width = w,
            height = h,
            yStride = w,
            uvStride = uvW,
            uvPixelStride = 1,
            rotationDeg = 90,
            step = 2,
            outPixels = out,
        )
        assertNotNull(stats)
        stats!!
        // 16x12 / step 2 = 8x6 -> rotated 90 CW = 6x8
        assertEquals(6, stats.outWidth)
        assertEquals(8, stats.outHeight)
        assertTrue("Expected dark frame classification", stats.isDark)
        assertTrue("Expected >90% dark pixels, got ${stats.darkPct}%", stats.darkPct >= 95)

        // Source (0, 0) rotated 90 CW lands at top-right (dx = outWidth - 1 = 5, dy = 0)
        val topRight = out[0 * stats.outWidth + (stats.outWidth - 1)]
        val r = (topRight ushr 16) and 0xFF
        val g = (topRight ushr 8) and 0xFF
        val b = topRight and 0xFF
        assertTrue("Expected green laser pixel to have high G ($g) > R ($r) and B ($b)", g > 220 && r < 90 && b < 90)
    }

    @Test
    fun downsampleYuvToArgbHandlesAllRotationsAndGrayscaleFallback() {
        val w = 8
        val h = 8
        val y = ByteArray(w * h) { 120.toByte() }
        y[0] = 250.toByte() // bright marker at (0,0)
        val emptyUv = ByteArray(0)

        for (rot in listOf(0, 90, 180, 270)) {
            val out = IntArray(w * h)
            val stats = UwLivePreviewRenderer.downsampleYuvToArgb(
                y = y,
                u = emptyUv,
                v = emptyUv,
                width = w,
                height = h,
                yStride = w,
                uvStride = 0,
                uvPixelStride = 0,
                rotationDeg = rot,
                step = 1,
                outPixels = out,
            )
            assertNotNull(stats)
            stats!!
            assertFalse(stats.isDark)
            val expectedIdx = when (rot) {
                0 -> 0
                90 -> stats.outWidth - 1
                180 -> stats.outWidth * stats.outHeight - 1
                270 -> (stats.outHeight - 1) * stats.outWidth
                else -> 0
            }
            val px = out[expectedIdx]
            assertEquals("Bright marker mismatch at rot=$rot", 250, (px ushr 16) and 0xFF)
            assertEquals("Grayscale G channel mismatch at rot=$rot", 250, (px ushr 8) and 0xFF)
            assertEquals("Grayscale B channel mismatch at rot=$rot", 250, px and 0xFF)
        }
    }
}
