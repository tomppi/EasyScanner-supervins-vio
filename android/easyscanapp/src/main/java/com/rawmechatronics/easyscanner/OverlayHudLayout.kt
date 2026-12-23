package com.rawmechatronics.easyscanner

import android.graphics.RectF

/**
 * Pure, unit-tested layout calculator for `OverlayView` HUD cards so floating legends never collide
 * with the bottom quick-pill bar (`cleanViewfinderBottomRow`) or bottom-right minimap / PIP insets.
 */
object OverlayHudLayout {

    const val CLEAN_BOTTOM_PILL_CLEARANCE_DP = 60f
    const val PRO_BOTTOM_MARGIN_DP = 12f
    const val LEFT_MARGIN_DP = 12f
    const val MIN_TOP_MARGIN_DP = 8f

    data class Bounds(val left: Float, val top: Float, val right: Float, val bottom: Float)

    fun computeVioMemoryLegendBounds(
        viewWidthPx: Float,
        viewHeightPx: Float,
        boxWidthPx: Float,
        boxHeightPx: Float,
        dp: Float,
        cleanHudMode: Boolean,
        avoidBottomRightPx: Float,
    ): Bounds {
        val left = LEFT_MARGIN_DP * dp
        val baseBottomInset = (if (cleanHudMode) CLEAN_BOTTOM_PILL_CLEARANCE_DP else PRO_BOTTOM_MARGIN_DP) * dp
        val collidesBottomRight = avoidBottomRightPx > 0f && (left + boxWidthPx > viewWidthPx - avoidBottomRightPx)
        val effectiveInset = if (collidesBottomRight) {
            maxOf(avoidBottomRightPx + 6f * dp, baseBottomInset)
        } else {
            baseBottomInset
        }
        val minBottom = boxHeightPx + MIN_TOP_MARGIN_DP * dp
        val bottom = (viewHeightPx - effectiveInset).coerceAtLeast(minBottom)
        return Bounds(
            left = left,
            top = bottom - boxHeightPx,
            right = left + boxWidthPx,
            bottom = bottom,
        )
    }

    fun applyBounds(dst: RectF, b: Bounds) {
        dst.set(b.left, b.top, b.right, b.bottom)
    }
}
