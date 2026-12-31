package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.Surface
import android.view.View
import com.rawmechatronics.easyscanner.FrameResult.Layer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

import com.rawmechatronics.easyscanner.OverlayView.RigDualPreviewSnapshot

/**
 * Pure-Kotlin horizon roll calculator (unit-testable on JVM).
 *
 * Computes the signed clockwise camera roll angle (`rollCwDeg`, degrees) relative to true gravity
 * horizon across arbitrary pitch angles (e.g. tilted 0–75° down at a desk) and display rotations.
 * Returns `Float.NaN` when looking nearly straight down/up (`inPlane / |g| < MIN_IN_PLANE_RATIO`)
 * where horizontal roll around the vertical axis is geometrically undefined.
 */
internal object HorizonRollCalculator {
    /** Within ±1.5° of true horizontal = LEVEL LOCKED (emerald green). */
    const val LEVEL_LOCK_DEG = 1.5f
    /** Within ±4.0° = near level (cyan); beyond 4.0° = tilted (amber). */
    const val NEAR_LEVEL_DEG = 4.0f
    /** Suppresses roll indicator within ~12.7° of straight-down nadir / straight-up zenith. */
    const val MIN_IN_PLANE_RATIO = 0.22f
    /** Visual wing rotation clamp so the level bars never collide with top/bottom HUD. */
    const val MAX_VISUAL_TILT_DEG = 40.0f

    fun computeRollCwDeg(gx: Float, gy: Float, gz: Float, displayRotation: Int): Float {
        if (!gx.isFinite() || !gy.isFinite() || !gz.isFinite()) return Float.NaN
        val sx: Float
        val sy: Float
        when (displayRotation) {
            Surface.ROTATION_90 -> {
                sx = -gy; sy = gx
            }
            Surface.ROTATION_180 -> {
                sx = -gx; sy = -gy
            }
            Surface.ROTATION_270 -> {
                sx = gy; sy = -gx
            }
            else -> {
                sx = gx; sy = gy
            }
        }
        val gMag = sqrt(sx * sx + sy * sy + gz * gz)
        if (!gMag.isFinite() || gMag < 1.0f) return Float.NaN
        val inPlane = hypot(sx, sy)
        if (!inPlane.isFinite() || inPlane < MIN_IN_PLANE_RATIO * gMag) return Float.NaN
        return Math.toDegrees(atan2(-sx.toDouble(), sy.toDouble())).toFloat()
    }

    /** Wraps shortest angular delta `(next - prev)` into `[-180, +180]` and applies EMA smoothing. */
    fun smoothRollDeg(prevDeg: Float, nextDeg: Float, alpha: Float = 0.28f): Float {
        if (!nextDeg.isFinite()) return Float.NaN
        if (!prevDeg.isFinite()) return nextDeg
        var d = (nextDeg - prevDeg) % 360f
        if (d > 180f) d -= 360f
        if (d < -180f) d += 360f
        var out = prevDeg + alpha * d
        if (out > 180f) out -= 360f
        if (out < -180f) out += 360f
        return out
    }
}

/**
 * Draws a slim DSLR/drone-style artificial horizon roll-lock indicator centered in the viewfinder
 * (split open in the middle so the AF reticle and live laser stay unobstructed). Snaps to crisp
 * emerald green within ±1.5° of true horizontal so the user can keep a consistent level wrist while
 * sweeping or aligning a wide-baseline laser. Zero per-frame heap allocations.
 */
internal fun OverlayView.drawHorizonRollIndicator(canvas: Canvas) {
    val rollDeg = horizonRollCwDeg
    if (!rollDeg.isFinite() || width <= 0 || height <= 0) return

    val cx = if (!previewScreenRect.isEmpty) previewScreenRect.centerX() else width * 0.5f
    val cy = if (!previewScreenRect.isEmpty) previewScreenRect.centerY() else height * 0.5f
    val absRoll = abs(rollDeg)
    val locked = absRoll <= HorizonRollCalculator.LEVEL_LOCK_DEG
    val accent = when {
        locked -> Color.rgb(34, 229, 139)
        absRoll <= HorizonRollCalculator.NEAR_LEVEL_DEG -> Color.rgb(56, 189, 248)
        else -> Color.rgb(245, 158, 11)
    }

    val innerR = 28f * dp
    val wingOuterR = 50f * dp
    val refInnerR = 54f * dp
    val refOuterR = 64f * dp
    val notchH = 4.0f * dp

    // 1. Fixed horizontal reference brackets (tint emerald when level-locked).
    horizonRefPaint.color = if (locked) Color.argb(235, 34, 229, 139) else Color.argb(175, 226, 232, 240)
    canvas.drawLine(cx - refOuterR, cy, cx - refInnerR, cy, horizonHaloPaint)
    canvas.drawLine(cx + refInnerR, cy, cx + refOuterR, cy, horizonHaloPaint)
    canvas.drawLine(cx - refInnerR, cy - notchH, cx - refInnerR, cy + notchH, horizonHaloPaint)
    canvas.drawLine(cx + refInnerR, cy - notchH, cx + refInnerR, cy + notchH, horizonHaloPaint)

    canvas.drawLine(cx - refOuterR, cy, cx - refInnerR, cy, horizonRefPaint)
    canvas.drawLine(cx + refInnerR, cy, cx + refOuterR, cy, horizonRefPaint)
    canvas.drawLine(cx - refInnerR, cy - notchH, cx - refInnerR, cy + notchH, horizonRefPaint)
    canvas.drawLine(cx + refInnerR, cy - notchH, cx + refInnerR, cy + notchH, horizonRefPaint)

    // 2. Dynamic tilting artificial-horizon wings (snap visually flat when locked within ±1.5°).
    val visualDeg = if (locked) {
        0f
    } else {
        rollDeg.coerceIn(-HorizonRollCalculator.MAX_VISUAL_TILT_DEG, HorizonRollCalculator.MAX_VISUAL_TILT_DEG)
    }
    val rad = Math.toRadians(visualDeg.toDouble())
    val c = cos(rad).toFloat()
    val s = sin(rad).toFloat()
    // World horizon tilts counter-clockwise (-rollDeg) on screen (+Y down -> dy = -s * r).
    val lx0 = cx - c * wingOuterR; val ly0 = cy + s * wingOuterR
    val lx1 = cx - c * innerR; val ly1 = cy + s * innerR
    val rx0 = cx + c * innerR; val ry0 = cy - s * innerR
    val rx1 = cx + c * wingOuterR; val ry1 = cy - s * wingOuterR

    horizonWingPaint.color = accent
    horizonWingPaint.strokeWidth = (if (locked) 2.8f else 2.2f) * dp
    canvas.drawLine(lx0, ly0, lx1, ly1, horizonHaloPaint)
    canvas.drawLine(rx0, ry0, rx1, ry1, horizonHaloPaint)
    canvas.drawLine(lx0, ly0, lx1, ly1, horizonWingPaint)
    canvas.drawLine(rx0, ry0, rx1, ry1, horizonWingPaint)

    // 3. Compact cached degree readout beside the right outer bracket (zero per-frame string allocs).
    val tenths = (rollDeg * 10f).roundToInt()
    val labelKey = if (locked) Int.MIN_VALUE else tenths
    if (labelKey != lastHorizonLabelKey) {
        lastHorizonLabelKey = labelKey
        lastHorizonLabel = if (locked) {
            "0° ✓"
        } else {
            val v = tenths * 0.1f
            if (v > 0f) String.format(java.util.Locale.US, "+%.1f°", v)
            else String.format(java.util.Locale.US, "%.1f°", v)
        }
    }
    val label = lastHorizonLabel
    val tw = horizonTextPaint.measureText(label)
    val padH = 5.5f * dp
    val bh = 16.5f * dp
    val bw = tw + padH * 2f
    val bx = (cx + refOuterR + 6f * dp).coerceAtMost((width - bw - 6f * dp).coerceAtLeast(6f * dp))
    val by = cy - bh * 0.5f
    horizonPillRect.set(bx, by, bx + bw, by + bh)
    horizonPillBorderPaint.color = accent
    horizonTextPaint.color = accent
    canvas.drawRoundRect(horizonPillRect, bh * 0.5f, bh * 0.5f, horizonPillBgPaint)
    canvas.drawRoundRect(horizonPillRect, bh * 0.5f, bh * 0.5f, horizonPillBorderPaint)
    val fm = horizonTextPaint.fontMetrics
    val textY = horizonPillRect.centerY() - (fm.ascent + fm.descent) * 0.5f
    canvas.drawText(label, horizonPillRect.centerX(), textY, horizonTextPaint)
}

/**
 * Compact non-intrusive HUD warning pill rendered ONLY during active recording when
 * [liveLaserDriftMonitor] reports sustained [LiveLaserDriftMonitor.Status.WARN]. Invisible when
 * healthy (`OK`) so zero HUD clutter.
 */
internal fun OverlayView.drawLiveLaserDriftWarning(canvas: Canvas) {
    if (rigDualPreview != null || width <= 0 || height <= 0) return
    val snap = liveLaserDriftMonitor?.latest ?: return
    if (snap.status != LiveLaserDriftMonitor.Status.WARN) return
    val driftMm = if (snap.driftMm.isFinite() && snap.driftMm > 0.0) snap.driftMm else return
    val tenths = kotlin.math.round(driftMm * 10.0).toInt().coerceAtLeast(1)
    if (tenths != lastDriftWarnTenths) {
        lastDriftWarnTenths = tenths
        lastDriftWarnLabel = String.format(java.util.Locale.US, "⚠ LASER DRIFT %.1f mm", tenths * 0.1)
    }
    val text = lastDriftWarnLabel
    val severe = tenths >= 45 // >= 4.5 mm -> red, 2.0..4.4 mm -> amber
    driftWarnBgPaint.color = if (severe) Color.argb(232, 38, 10, 10) else Color.argb(226, 26, 15, 7)
    driftWarnBorderPaint.color = if (severe) Color.rgb(239, 68, 68) else Color.rgb(245, 158, 11)
    driftWarnTextPaint.color = if (severe) Color.rgb(254, 226, 226) else Color.rgb(254, 243, 199)

    val tw = driftWarnTextPaint.measureText(text)
    val padH = 12f * dp
    val bh = 26f * dp
    val bw = (tw + padH * 2f).coerceAtMost(width - 24f * dp)
    val cx = width * 0.5f
    val top = (previewScreenRect.top + 10f * dp).coerceAtLeast(10f * dp)
    driftWarnRect.set(cx - bw * 0.5f, top, cx + bw * 0.5f, top + bh)
    val radius = bh * 0.5f
    canvas.drawRoundRect(driftWarnRect, radius, radius, driftWarnBgPaint)
    canvas.drawRoundRect(driftWarnRect, radius, radius, driftWarnBorderPaint)
    val fm = driftWarnTextPaint.fontMetrics
    val baseline = driftWarnRect.centerY() - (fm.ascent + fm.descent) * 0.5f
    canvas.drawText(text, cx, baseline, driftWarnTextPaint)
}

/**
 * Draws a live laser-line straightness & mount-alignment indicator: subtle dashed level guide
 * hairlines on the camera frame plus a compact top-center pill reporting tilt angle, twist
 * direction, centering offset, and optical bow (px). Tap the pill to toggle the guide lines.
 */
internal fun OverlayView.drawLaserStraightnessIndicator(
    canvas: Canvas,
    r: FrameResult,
    fw: Float,
    fh: Float,
    rot: Int,
    rw: Float,
    rh: Float,
    s: Float,
    ox: Float,
    oy: Float,
) {
    var rawOffset = -1
    var rawCount = 0
    r.forEachLayer { kind, stride, count, offset ->
        if (kind == Layer.LASER_RAW && stride == 2 && count > rawCount) {
            rawOffset = offset
            rawCount = count
        }
    }
    val reading = laserStraightTracker.update(
        coords = if (rawOffset >= 0) r.data else null,
        offset = rawOffset,
        count = rawCount,
        frameW = fw,
        frameH = fh,
        sensorOrientationDeg = rot,
        nowMs = SystemClock.uptimeMillis(),
    )
    if (reading == null) {
        laserStraightPillRect.setEmpty()
        return
    }

    val accentColor = when (reading.grade) {
        LaserLineStraightnessAnalyzer.Grade.STRAIGHT -> Color.rgb(34, 229, 139)
        LaserLineStraightnessAnalyzer.Grade.GOOD -> Color.rgb(56, 189, 248)
        LaserLineStraightnessAnalyzer.Grade.TILTED -> Color.rgb(245, 158, 11)
        LaserLineStraightnessAnalyzer.Grade.CROOKED -> Color.rgb(239, 68, 68)
    }

    // 1. Optional dashed level reference lines across the preview.
    if (laserStraightGuideOn) {
        val left = previewScreenRect.left
        val right = previewScreenRect.right
        val top = previewScreenRect.top
        val bottom = previewScreenRect.bottom
        val centerX = ox + rw * 0.5f * s
        val centerY = oy + rh * 0.5f * s
        val midX = ox + reading.midX * s
        val midY = oy + reading.midY * s
        val tick = 7f * dp

        val nearCenter = abs(reading.centerOffsetPct) <= 3.5
        laserStraightCenterDashPaint.color = if (nearCenter) {
            Color.argb(155, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
        } else {
            Color.argb(95, 226, 232, 240)
        }
        laserStraightLocalDashPaint.color = Color.argb(
            if (reading.grade == LaserLineStraightnessAnalyzer.Grade.STRAIGHT) 145 else 195,
            Color.red(accentColor),
            Color.green(accentColor),
            Color.blue(accentColor),
        )
        laserStraightTickPaint.color = accentColor

        if (reading.isScreenHorizontal) {
            canvas.drawLine(left, centerY, right, centerY, laserStraightCenterDashPaint)
            canvas.drawLine(centerX, centerY - tick, centerX, centerY + tick, laserStraightCenterDashPaint)
            if (!nearCenter) {
                canvas.drawLine(left, midY, right, midY, laserStraightLocalDashPaint)
            }
        } else {
            canvas.drawLine(centerX, top, centerX, bottom, laserStraightCenterDashPaint)
            canvas.drawLine(centerX - tick, centerY, centerX + tick, centerY, laserStraightCenterDashPaint)
            if (!nearCenter) {
                canvas.drawLine(midX, top, midX, bottom, laserStraightLocalDashPaint)
            }
        }

        // Crisp end-markers at the measured stripe extents so tilt vs the dashed guide stands out.
        val ex0 = ox + reading.x0 * s
        val ey0 = oy + reading.y0 * s
        val ex1 = ox + reading.x1 * s
        val ey1 = oy + reading.y1 * s
        val endR = 5.5f * dp
        if (reading.isScreenHorizontal) {
            canvas.drawLine(ex0, ey0 - endR, ex0, ey0 + endR, laserStraightTickPaint)
            canvas.drawLine(ex1, ey1 - endR, ex1, ey1 + endR, laserStraightTickPaint)
        } else {
            canvas.drawLine(ex0 - endR, ey0, ex0 + endR, ey0, laserStraightTickPaint)
            canvas.drawLine(ex1 - endR, ey1, ex1 + endR, ey1, laserStraightTickPaint)
        }
    }

    // 2. Compact top-center alignment pill (tappable to toggle dashed guides).
    val loc = java.util.Locale.US
    val badgeText = reading.grade.label
    val tiltStr = when {
        abs(reading.tiltDeg) < 0.35 -> "0.0° ✓"
        reading.tiltDeg > 0.0 -> String.format(loc, "+%.1f° ↺", reading.tiltDeg)
        else -> String.format(loc, "%.1f° ↻", reading.tiltDeg)
    }
    val posStr = if (abs(reading.centerOffsetPct) <= 3.5) {
        "Center"
    } else if (reading.isScreenHorizontal) {
        val arrow = if (reading.centerOffsetPct < 0.0) "↑" else "↓"
        String.format(loc, "%.0f%% %s", abs(reading.centerOffsetPct), arrow)
    } else {
        val arrow = if (reading.centerOffsetPct < 0.0) "←" else "→"
        String.format(loc, "%.0f%% %s", abs(reading.centerOffsetPct), arrow)
    }
    val line1 = "$tiltStr · $posStr"
    val axisTag = if (reading.isScreenHorizontal) "H" else "V"
    val stereoWarn = if (hasStereoRigForStraightness && !reading.isSensorShortAxis) " · Stereo ∥" else ""
    val guideTag = if (!laserStraightGuideOn) " · Guide OFF" else ""
    val line2 = String.format(
        loc,
        "Flat ±%.1fpx · Bow %.1fpx · %s · %.0f%%%s%s",
        reading.rmsPx,
        reading.bowPx,
        axisTag,
        reading.spanFrac * 100.0,
        stereoWarn,
        guideTag,
    )

    val padH = 9f * dp
    val padV = 6f * dp
    val badgePadX = 5f * dp
    val badgeW = laserStraightBadgeTextPaint.measureText(badgeText) + badgePadX * 2f
    val row1W = badgeW + 6f * dp + laserStraightTitlePaint.measureText(line1)
    val row2W = laserStraightSubPaint.measureText(line2)
    val maxW = (width - 122f * dp).coerceAtLeast(160f * dp)
    val boxW = (maxOf(row1W, row2W) + padH * 2f).coerceAtMost(maxW)
    val boxH = padV * 2f + 24.5f * dp
    val idealLeft = (width - boxW) * 0.5f
    val left = idealLeft.coerceIn(10f * dp, (width - 110f * dp - boxW).coerceAtLeast(10f * dp))
    val top = (previewScreenRect.top + 10f * dp).coerceAtLeast(10f * dp)

    laserStraightPillRect.set(left, top, left + boxW, top + boxH)
    laserStraightBorderPaint.color = accentColor
    canvas.drawRoundRect(laserStraightPillRect, 8f * dp, 8f * dp, laserStraightBgPaint)
    canvas.drawRoundRect(laserStraightPillRect, 8f * dp, 8f * dp, laserStraightBorderPaint)

    val y1 = laserStraightPillRect.top + padV + 9.5f * dp
    val bx = laserStraightPillRect.left + padH
    laserStraightBadgeRect.set(bx, y1 - 9.2f * dp, bx + badgeW, y1 + 2.0f * dp)
    laserStraightBadgeBgPaint.color = accentColor
    canvas.drawRoundRect(laserStraightBadgeRect, 3.5f * dp, 3.5f * dp, laserStraightBadgeBgPaint)
    canvas.drawText(badgeText, bx + badgePadX, y1 - 0.8f * dp, laserStraightBadgeTextPaint)
    canvas.drawText(line1, bx + badgeW + 6f * dp, y1, laserStraightTitlePaint)

    val y2 = laserStraightPillRect.bottom - padV
    canvas.drawText(line2, laserStraightPillRect.left + padH, y2, laserStraightSubPaint)
}

internal fun OverlayView.drawAimCrosshair(canvas: Canvas, fw: Float, fh: Float) {
    aimCenterPt[0] = fw * 0.5f
    aimCenterPt[1] = fh * 0.5f
    m.mapPoints(aimCenterPt)
    val cx = aimCenterPt[0]
    val cy = aimCenterPt[1]
    val rInner = 8f * dp
    val rOuter = 22f * dp
    val ringR = 16f * dp
    val strokeP = if (aimBoxBusy || aimViewCount > 0) aimActiveStrokePaint else aimStrokePaint

    // Subtle dark halo + crisp open-center reticle ticks
    canvas.drawCircle(cx, cy, ringR, aimHaloPaint)
    canvas.drawLine(cx - rOuter, cy, cx - rInner, cy, aimHaloPaint)
    canvas.drawLine(cx + rInner, cy, cx + rOuter, cy, aimHaloPaint)
    canvas.drawLine(cx, cy - rOuter, cx, cy - rInner, aimHaloPaint)
    canvas.drawLine(cx, cy + rInner, cx, cy + rOuter, aimHaloPaint)

    canvas.drawCircle(cx, cy, ringR, strokeP)
    canvas.drawLine(cx - rOuter, cy, cx - rInner, cy, strokeP)
    canvas.drawLine(cx + rInner, cy, cx + rOuter, cy, strokeP)
    canvas.drawLine(cx, cy - rOuter, cx, cy - rInner, strokeP)
    canvas.drawLine(cx, cy + rInner, cx, cy + rOuter, strokeP)
    canvas.drawCircle(cx, cy, 2.2f * dp, aimDotPaint)

    // Compact 2-angle capture badge directly beneath the reticle
    val tag = when {
        aimBoxBusy -> "MASKING…"
        aimViewCount == 1 -> "LONG ✓ · AIM WIDE 2/2"
        else -> "AIM LONG 1/2"
    }
    val tw = tagLabelPaint.measureText(tag)
    val padH = 5f * dp
    val padV = 2.5f * dp
    val bh = 13f * dp + padV
    val bx = cx - tw * 0.5f - padH
    val by = cy + rOuter + 6f * dp
    canvas.drawRoundRect(bx, by, bx + tw + padH * 2f, by + bh, 4f * dp, 4f * dp, targetBadgeBg)
    canvas.drawText(tag, bx + padH, by + bh - 3.5f * dp, tagLabelPaint)
}

/**
 * Draws a floating Laser AF target reticle directly on top of the detected **object break**
 * along the live laser line (follows the laser naturally as the phone tilts), plus a subtle
 * segment highlight and an amber countdown arc whenever the large-jump hold delay is blocking
 * a sudden jump to a background wall. Zero per-frame allocations.
 */
internal fun OverlayView.drawLaserAfTarget(canvas: Canvas) {
    val hud = laserAfTracker?.hudState ?: return
    if (!hud.hasLaser || !hud.readU.isFinite() || !hud.readV.isFinite()) return

    laserAfPtBuf[0] = hud.readU
    laserAfPtBuf[1] = hud.readV
    m.mapPoints(laserAfPtBuf)
    val rx = laserAfPtBuf[0]
    val ry = laserAfPtBuf[1]
    if (!rx.isFinite() || !ry.isFinite()) return

    val isObject = hud.mode == LaserAfSpotTracker.DetectionMode.OBJECT_BREAK
    val ringR = (if (isObject) 20f else 14f) * dp
    val tickOuter = ringR + 6f * dp
    val tickInner = (ringR - 6f * dp).coerceAtLeast(6f * dp)

    val accentColor = when {
        hud.holdingJump -> Color.rgb(250, 204, 21)
        isObject -> Color.rgb(34, 229, 139)
        else -> Color.rgb(56, 189, 248)
    }
    laserAfTickPaint.color = accentColor
    laserAfReadDotPaint.color = accentColor
    laserAfBadgeBorderPaint.color = accentColor

    // Subtle emerald glow spanning the detected object break along the laser line.
    if (isObject && !hud.holdingJump &&
        hud.spanU0.isFinite() && hud.spanV0.isFinite() &&
        hud.spanU1.isFinite() && hud.spanV1.isFinite()
    ) {
        laserAfSpanBuf[0] = hud.spanU0
        laserAfSpanBuf[1] = hud.spanV0
        laserAfSpanBuf[2] = hud.spanU1
        laserAfSpanBuf[3] = hud.spanV1
        m.mapPoints(laserAfSpanBuf)
        val dx = laserAfSpanBuf[2] - laserAfSpanBuf[0]
        val dy = laserAfSpanBuf[3] - laserAfSpanBuf[1]
        if (dx * dx + dy * dy >= (8f * dp) * (8f * dp)) {
            canvas.drawLine(
                laserAfSpanBuf[0], laserAfSpanBuf[1],
                laserAfSpanBuf[2], laserAfSpanBuf[3],
                laserAfSpanPaint,
            )
        }
    }

    // High-contrast dark halo + open-center floating target reticle on the laser read point.
    canvas.drawLine(rx - tickOuter, ry, rx - tickInner, ry, laserAfHaloPaint)
    canvas.drawLine(rx + tickInner, ry, rx + tickOuter, ry, laserAfHaloPaint)
    canvas.drawLine(rx, ry - tickOuter, rx, ry - tickInner, laserAfHaloPaint)
    canvas.drawLine(rx, ry + tickInner, rx, ry + tickOuter, laserAfHaloPaint)

    val ringPaint = when {
        hud.holdingJump -> laserAfRingHoldPaint
        isObject -> laserAfRingLockedPaint
        else -> laserAfRingIdlePaint
    }
    canvas.drawCircle(rx, ry, ringR, ringPaint)

    canvas.drawLine(rx - tickOuter, ry, rx - tickInner, ry, laserAfTickPaint)
    canvas.drawLine(rx + tickInner, ry, rx + tickOuter, ry, laserAfTickPaint)
    canvas.drawLine(rx, ry - tickOuter, rx, ry - tickInner, laserAfTickPaint)
    canvas.drawLine(rx, ry + tickInner, rx, ry + tickOuter, laserAfTickPaint)
    canvas.drawCircle(rx, ry, 3.6f * dp, laserAfReadHaloPaint)
    canvas.drawCircle(rx, ry, 2.1f * dp, laserAfReadDotPaint)

    // Radial amber progress arc when holding back a sudden large depth jump (e.g. 25 -> 50 cm).
    if (hud.holdingJump && hud.jumpProgress > 0.01f) {
        laserAfArcRect.set(rx - ringR, ry - ringR, rx + ringR, ry + ringR)
        canvas.drawArc(laserAfArcRect, -90f, 360f * hud.jumpProgress, false, laserAfJumpArcPaint)
    }

    // Compact floating pill right beneath the reticle (hidden in Clean Mode unless holding/rejecting a jump).
    if (!compactAfBadge || hud.holdingJump) {
        val label = when {
            hud.vioHolding && hud.focusCm > 0 ->
                "VIO HOLD · ${hud.focusCm} cm"
            hud.rejectedJump && hud.focusCm > 0 && hud.pendingCm > 0 ->
                "LOCK ${hud.focusCm} cm (rej ${hud.pendingCm})"
            hud.holdingJump && hud.focusCm > 0 && hud.pendingCm > 0 ->
                if (isObject) "HOLD ${hud.focusCm}→${hud.pendingCm} cm"
                else "HOLD ${hud.focusCm}→${hud.pendingCm} cm · FLAT"
            isObject && hud.focusCm > 0 ->
                "OBJ AF · ${hud.focusCm} cm"
            hud.focusCm > 0 ->
                "FLAT · ${hud.focusCm} cm"
            else ->
                "LASER AF"
        }
        val tw = laserAfBadgeTextPaint.measureText(label)
        val padH = 8f * dp
        val bh = 18f * dp
        val bw = tw + padH * 2f
        val bx = (rx - bw * 0.5f).coerceIn(8f * dp, (width - bw - 8f * dp).coerceAtLeast(8f * dp))
        val by = (ry + tickOuter + 6f * dp).coerceIn(8f * dp, (height - bh - 8f * dp).coerceAtLeast(8f * dp))
        laserAfBadgeRect.set(bx, by, bx + bw, by + bh)
        canvas.drawRoundRect(laserAfBadgeRect, 9f * dp, 9f * dp, laserAfBadgeBgPaint)
        canvas.drawRoundRect(laserAfBadgeRect, 9f * dp, 9f * dp, laserAfBadgeBorderPaint)
        canvas.drawText(label, bx + bw * 0.5f, by + bh - 5.2f * dp, laserAfBadgeTextPaint)
    }

    // Top-center amber "SLOW DOWN" pill during active capture whenever focus is changing too fast
    // or a big jump was rejected, stacked cleanly below any active laser drift banner.
    if (hud.focusTooFast && width > 0 && height > 0) {
        val warnText = if (hud.rejectedJump && hud.focusCm > 0) {
            "⚠ SLOW DOWN · Focus jump rejected (${hud.focusCm} cm locked)"
        } else {
            "⚠ SLOW DOWN · Focus changing too fast"
        }
        driftWarnBgPaint.color = Color.argb(228, 30, 18, 6)
        driftWarnBorderPaint.color = Color.rgb(245, 158, 11)
        driftWarnTextPaint.color = Color.rgb(254, 243, 199)
        val wtw = driftWarnTextPaint.measureText(warnText)
        val wPadH = 12f * dp
        val wBh = 26f * dp
        val wBw = (wtw + wPadH * 2f).coerceAtMost(width - 24f * dp)
        val wCx = width * 0.5f
        val driftActive = liveLaserDriftMonitor?.latest?.status == LiveLaserDriftMonitor.Status.WARN
        val wTop = ((previewScreenRect.top + 10f * dp).coerceAtLeast(10f * dp)) + if (driftActive) 32f * dp else 0f
        driftWarnRect.set(wCx - wBw * 0.5f, wTop, wCx + wBw * 0.5f, wTop + wBh)
        val wRad = wBh * 0.5f
        canvas.drawRoundRect(driftWarnRect, wRad, wRad, driftWarnBgPaint)
        canvas.drawRoundRect(driftWarnRect, wRad, wRad, driftWarnBorderPaint)
        val wFm = driftWarnTextPaint.fontMetrics
        val wBase = driftWarnRect.centerY() - (wFm.ascent + wFm.descent) * 0.5f
        canvas.drawText(warnText, wCx, wBase, driftWarnTextPaint)
    }
}
