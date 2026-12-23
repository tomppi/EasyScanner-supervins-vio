package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class OverlayHudLayoutTest {

    @Test
    fun cleanHudModeClearsBottomQuickPillBar() {
        val b = OverlayHudLayout.computeVioMemoryLegendBounds(
            viewWidthPx = 1080f,
            viewHeightPx = 1800f,
            boxWidthPx = 320f,
            boxHeightPx = 96f,
            dp = 3f,
            cleanHudMode = true,
            avoidBottomRightPx = 0f,
        )
        // 60 dp * 3 px/dp = 180 px above the bottom edge so pills (38 dp + 12 dp) are never overlapped.
        assertEquals(1800f - 180f, b.bottom, 0.01f)
        assertEquals(b.bottom - 96f, b.top, 0.01f)
        assertEquals(36f, b.left, 0.01f)
    }

    @Test
    fun proModeUsesCompactBottomMarginUnlessBottomRightCollides() {
        val noCollide = OverlayHudLayout.computeVioMemoryLegendBounds(
            viewWidthPx = 1080f,
            viewHeightPx = 1800f,
            boxWidthPx = 300f,
            boxHeightPx = 96f,
            dp = 3f,
            cleanHudMode = false,
            avoidBottomRightPx = 220f,
        )
        assertEquals(1800f - 36f, noCollide.bottom, 0.01f)

        val collides = OverlayHudLayout.computeVioMemoryLegendBounds(
            viewWidthPx = 600f,
            viewHeightPx = 1800f,
            boxWidthPx = 420f,
            boxHeightPx = 96f,
            dp = 3f,
            cleanHudMode = false,
            avoidBottomRightPx = 240f,
        )
        assertTrue(collides.bottom <= 1800f - 240f - 18f + 0.01f)
    }
}
