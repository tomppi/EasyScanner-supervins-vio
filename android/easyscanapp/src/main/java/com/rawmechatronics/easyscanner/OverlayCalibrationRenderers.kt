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
import android.view.View
import com.rawmechatronics.easyscanner.FrameResult.Layer
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.min
import kotlin.math.sin

import com.rawmechatronics.easyscanner.OverlayView.RigDualPreviewSnapshot

/**
 * Draws the single unified **Guided Board-Free Laser Calibration** HUD:
 * 1. Live emerald flat-desk landmarks + dim amber clutter landmarks on the preview.
 * 2. Coach header with phase badge + 1-line action headline + subline.
 * 3. Left: 4-quadrant relative Arc Compass (`Front / Right / Opposite / Left`) with pulsing next
 *    target wedge and live glowing camera position dot.
 * 4. Right: 8-zone `14–54 cm` Distance Ladder with pulsing target rung and live sliding depth pointer.
 * 5. Bottom row: explicit truthful gate chips (`VIO`, `Desk`, `Laser`, `Speed`) + frame counter.
 * Zero per-frame allocations.
 */
internal fun OverlayView.drawGuidedPlaneCalibrationOverlay(
    canvas: Canvas,
    ov: GuidedLaserPlaneCalibrator.OverlayState,
) {
    // 1. Off-plane landmarks (dim amber) + flat desk inliers (vivid emerald) on the preview.
    val offPx = ov.offPlanePx
    val offN = min(ov.offPlaneCount, offPx.size / 2)
    if (offN > 0) {
        val n2 = offN * 2
        if (refitOffBuf.size < n2) refitOffBuf = FloatArray(n2)
        m.mapPoints(refitOffBuf, 0, offPx, 0, offN)
        refitHaloPtPaint.strokeWidth = 6.0f * dp
        canvas.drawPoints(refitOffBuf, 0, n2, refitHaloPtPaint)
        refitOffPlanePtPaint.strokeWidth = 3.8f * dp
        canvas.drawPoints(refitOffBuf, 0, n2, refitOffPlanePtPaint)
    }
    val inPx = ov.surfaceInlierPx
    val inN = min(ov.surfaceInlierCount, inPx.size / 2)
    if (inN > 0) {
        val n2 = inN * 2
        if (refitInBuf.size < n2) refitInBuf = FloatArray(n2)
        m.mapPoints(refitInBuf, 0, inPx, 0, inN)
        refitHaloPtPaint.strokeWidth = 9.5f * dp
        canvas.drawPoints(refitInBuf, 0, n2, refitHaloPtPaint)
        refitSurfacePtPaint.strokeWidth = 6.6f * dp
        canvas.drawPoints(refitInBuf, 0, n2, refitSurfacePtPaint)
    }

    val loc = java.util.Locale.US
    val accentColor = when (ov.phase) {
        GuidedLaserPlaneCalibrator.Phase.READY_TO_SOLVE -> Color.rgb(34, 229, 139)
        GuidedLaserPlaneCalibrator.Phase.SOLVED -> when (ov.solvedResult?.plane?.qualityGrade()) {
            AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
            AutoLaserPlane.QualityGrade.BAD -> Color.rgb(239, 68, 68)
            else -> Color.rgb(245, 158, 11)
        }
        GuidedLaserPlaneCalibrator.Phase.SOLVING_PHONE,
        GuidedLaserPlaneCalibrator.Phase.SOLVING_PC -> Color.rgb(168, 85, 247)
        GuidedLaserPlaneCalibrator.Phase.COLLECTING -> Color.rgb(56, 189, 248)
        GuidedLaserPlaneCalibrator.Phase.LASER_OFF -> Color.rgb(248, 113, 113)
        GuidedLaserPlaneCalibrator.Phase.MOVE_SLOWER,
        GuidedLaserPlaneCalibrator.Phase.WAIT_VIO,
        GuidedLaserPlaneCalibrator.Phase.FIND_SURFACE -> Color.rgb(245, 158, 11)
    }

    val pulse = (0.55f + 0.45f * sin((SystemClock.uptimeMillis() % 1200L) * (2.0 * Math.PI / 1200.0)).toFloat())
    val pulseAlpha = (140 + (pulse * 115f).toInt()).coerceIn(130, 255)

    // 2. Main guided calibration card anchored at bottom of preview.
    val padH = 11f * dp
    val padV = 9f * dp
    val cardW = (width - 20f * dp).coerceAtLeast(240f * dp).coerceAtMost(460f * dp)
    val cardH = 128f * dp
    val cardLeft = ((width - cardW) * 0.5f).coerceAtLeast(10f * dp)
    val cardBottom = height - 10f * dp
    refitLegendRect.set(cardLeft, cardBottom - cardH, cardLeft + cardW, cardBottom)
    refitLegendBgPaint.color = Color.argb(226, 8, 12, 22)
    refitLegendBorderPaint.color = accentColor
    canvas.drawRoundRect(refitLegendRect, 11f * dp, 11f * dp, refitLegendBgPaint)
    canvas.drawRoundRect(refitLegendRect, 11f * dp, 11f * dp, refitLegendBorderPaint)

    // Row 1: Phase badge + 1-line coach headline + subline.
    val badgePadX = 6f * dp
    val headerY = refitLegendRect.top + padV + 10.5f * dp
    var hx = refitLegendRect.left + padH
    val bw = refitBadgeTextPaint.measureText(ov.badge) + badgePadX * 2f
    refitBadgeRect.set(hx, headerY - 9.8f * dp, hx + bw, headerY + 2.5f * dp)
    refitBadgeBgPaint.color = accentColor
    canvas.drawRoundRect(refitBadgeRect, 4f * dp, 4f * dp, refitBadgeBgPaint)
    canvas.drawText(ov.badge, hx + badgePadX, headerY - 0.8f * dp, refitBadgeTextPaint)
    hx += bw + 7f * dp

    val maxHeadW = (refitLegendRect.right - padH - hx).coerceAtLeast(40f * dp)
    val headText = trimOverlayText(ov.coachHeadline, refitLegendTitlePaint, maxHeadW)
    canvas.drawText(headText, hx, headerY, refitLegendTitlePaint)

    val subY = headerY + 13.5f * dp
    val maxSubW = (refitLegendRect.right - refitLegendRect.left - padH * 2f).coerceAtLeast(60f * dp)
    val subText = trimOverlayText(ov.coachSubline, refitLegendSubPaint, maxSubW)
    canvas.drawText(subText, refitLegendRect.left + padH, subY, refitLegendSubPaint)

    // Row 2: Side-by-side meters (Left: 4-quadrant Arc Compass, Right: 8-zone 14-54 cm Distance Ladder).
    val metersTop = subY + 8f * dp
    val compassSize = 54f * dp
    val compassCx = refitLegendRect.left + padH + compassSize * 0.5f + 6f * dp
    val compassCy = metersTop + compassSize * 0.5f + 2f * dp
    val ringR = compassSize * 0.40f
    guidedCompassArcPaint.strokeWidth = 6.2f * dp
    guidedArcRect.set(compassCx - ringR, compassCy - ringR, compassCx + ringR, compassCy + ringR)

    // Quadrants: 0=Front (top, -90°), 1=Right (0°), 2=Opposite (+90°), 3=Left (180°)
    val quadStarts = floatArrayOf(-130f, -40f, 50f, 140f)
    for (q in 0 until GuidedLaserPlaneCalibrator.ARC_QUADS) {
        val f = ov.arcFill.getOrElse(q) { 0f }.coerceIn(0f, 1f)
        val isTarget = q == ov.targetArcQuad && !ov.readyToSolve
        guidedCompassArcPaint.color = when {
            f >= 0.5f -> Color.rgb(34, 229, 139)
            isTarget -> Color.argb(pulseAlpha, 56, 189, 248)
            f > 0.05f -> Color.rgb(245, 158, 11)
            else -> Color.rgb(30, 41, 59)
        }
        canvas.drawArc(guidedArcRect, quadStarts[q], 80f, false, guidedCompassArcPaint)
    }

    // Center reticle (represents the desk spot) + cardinal letters F/R/B/L.
    refitBinPaint.color = Color.argb(110, 148, 163, 184)
    canvas.drawCircle(compassCx, compassCy, 2.2f * dp, refitBinPaint)
    guidedSmallLabelPaint.color = Color.rgb(148, 163, 184)
    val labelOff = ringR + 8.5f * dp
    canvas.drawText("F", compassCx - 2.6f * dp, compassCy - ringR - 4.2f * dp, guidedSmallLabelPaint)
    canvas.drawText("R", compassCx + labelOff - 2f * dp, compassCy + 3f * dp, guidedSmallLabelPaint)
    canvas.drawText("B", compassCx - 2.6f * dp, compassCy + ringR + 10.5f * dp, guidedSmallLabelPaint)
    canvas.drawText("L", compassCx - labelOff - 3.5f * dp, compassCy + 3f * dp, guidedSmallLabelPaint)

    // Live glowing camera heading + tilt dot inside the Arc Compass.
    if (ov.liveRelAzDeg.isFinite()) {
        val azRad = Math.toRadians(ov.liveRelAzDeg.toDouble() - 90.0)
        val tiltFrac = if (ov.liveTiltDeg.isFinite()) (ov.liveTiltDeg / 45f).coerceIn(0.22f, 0.92f) else 0.55f
        val dotR = (ringR - 5f * dp) * tiltFrac
        val dx = compassCx + (cos(azRad) * dotR).toFloat()
        val dy = compassCy + (sin(azRad) * dotR).toFloat()
        refitHaloPaint.color = Color.argb(120, 56, 189, 248)
        canvas.drawCircle(dx, dy, 5.2f * dp, refitHaloPaint)
        guidedCursorPaint.color = Color.rgb(56, 189, 248)
        canvas.drawCircle(dx, dy, 3.2f * dp, guidedCursorPaint)
        canvas.drawCircle(dx, dy, 1.5f * dp, guidedCursorCorePaint)
        refitHaloPaint.color = Color.argb(185, 6, 10, 18)
    }

    // Right side: 8-zone Distance Ladder (14..54 cm) + live sliding depth cursor.
    val ladderLeft = compassCx + ringR + 22f * dp
    val ladderRight = refitLegendRect.right - padH
    val ladderW = (ladderRight - ladderLeft).coerceAtLeast(110f * dp)
    val ladderHeaderY = metersTop + 9f * dp
    guidedSmallLabelPaint.color = Color.rgb(148, 163, 184)
    canvas.drawText(
        "DISTANCE ${ov.depthZonesCovered}/${ov.requiredDepthZones}",
        ladderLeft,
        ladderHeaderY,
        guidedSmallLabelPaint,
    )
    val liveDepthStr = if (ov.liveDepthCm.isFinite()) {
        String.format(loc, "NOW %.0f cm", ov.liveDepthCm)
    } else {
        "NOW -- cm"
    }
    guidedSmallLabelPaint.color = if (ov.liveDepthCm.isFinite()) Color.rgb(56, 189, 248) else Color.rgb(100, 116, 139)
    val ldW = guidedSmallLabelPaint.measureText(liveDepthStr)
    canvas.drawText(liveDepthStr, ladderRight - ldW, ladderHeaderY, guidedSmallLabelPaint)

    val barTop = ladderHeaderY + 10f * dp
    val barBottom = barTop + 15f * dp
    val nZones = ov.depthFill.size.coerceAtLeast(1)
    val gap = 2.5f * dp
    val cellW = ((ladderW - gap * (nZones - 1)) / nZones.toFloat()).coerceAtLeast(6f * dp)
    for (z in 0 until nZones) {
        val fill = ov.depthFill[z].coerceIn(0f, 1f)
        val isTarget = z == ov.targetDepthZone && !ov.readyToSolve
        val bx = ladderLeft + z * (cellW + gap)
        refitBinRect.set(bx, barTop, bx + cellW, barBottom)
        refitBinPaint.color = when {
            fill >= 0.5f -> Color.rgb(34, 229, 139)
            fill > 0.05f -> Color.rgb(245, 158, 11)
            isTarget -> Color.argb((pulseAlpha * 0.42f).toInt(), 56, 189, 248)
            else -> Color.rgb(30, 41, 59)
        }
        canvas.drawRoundRect(refitBinRect, 3f * dp, 3f * dp, refitBinPaint)
        if (isTarget) {
            guidedTargetOutlinePaint.color = Color.argb(pulseAlpha, 56, 189, 248)
            canvas.drawRoundRect(refitBinRect, 3f * dp, 3f * dp, guidedTargetOutlinePaint)
        }
    }

    // Live sliding depth pointer along 14..54 cm.
    if (ov.liveDepthCm.isFinite()) {
        val minCm = (GuidedLaserPlaneCalibrator.MIN_Z_MM * 0.1).toFloat()
        val maxCm = (GuidedLaserPlaneCalibrator.MAX_Z_MM * 0.1).toFloat()
        val frac = ((ov.liveDepthCm - minCm) / (maxCm - minCm)).coerceIn(0f, 1f)
        val px = ladderLeft + frac * ladderW
        val triY = barTop - 2f * dp
        guidedPointerPath.rewind()
        guidedPointerPath.moveTo(px, triY)
        guidedPointerPath.lineTo(px - 4.2f * dp, triY - 5.5f * dp)
        guidedPointerPath.lineTo(px + 4.2f * dp, triY - 5.5f * dp)
        guidedPointerPath.close()
        guidedCursorPaint.color = Color.rgb(56, 189, 248)
        canvas.drawPath(guidedPointerPath, guidedCursorPaint)
        canvas.drawRect(px - 1f * dp, barTop, px + 1f * dp, barBottom, guidedCursorCorePaint)
    }

    // Scale labels + arc/frame summary directly under the distance ladder.
    val tickY = barBottom + 10.5f * dp
    guidedSmallLabelPaint.color = Color.rgb(148, 163, 184)
    canvas.drawText("14cm", ladderLeft, tickY, guidedSmallLabelPaint)
    val midLbl = String.format(loc, "Arc %d/%d (%.0f°)", ov.arcQuadsCovered, ov.requiredArcQuads, ov.azSpanDeg)
    val midW = guidedSmallLabelPaint.measureText(midLbl)
    canvas.drawText(midLbl, ladderLeft + (ladderW - midW) * 0.5f, tickY, guidedSmallLabelPaint)
    val farLbl = "54cm"
    val farW = guidedSmallLabelPaint.measureText(farLbl)
    canvas.drawText(farLbl, ladderRight - farW, tickY, guidedSmallLabelPaint)

    // Row 3: Truthful Gate Status Chips (`VIO`, `Desk`, `Laser`, `Speed`, plus frame count).
    val chipH = 15.5f * dp
    val chipBottom = refitLegendRect.bottom - 7.5f * dp
    val chipTop = chipBottom - chipH
    val chipTextY = chipBottom - 4.2f * dp
    var cx = refitLegendRect.left + padH
    val chipGap = 5f * dp

    fun drawChip(label: String, ok: Boolean, warn: Boolean = false) {
        val tw = guidedChipTextPaint.measureText(label)
        val cw = tw + 10f * dp
        if (cx + cw > refitLegendRect.right - padH + 1f) return
        guidedChipRect.set(cx, chipTop, cx + cw, chipBottom)
        guidedChipBgPaint.color = when {
            ok -> Color.argb(58, 34, 229, 139)
            warn -> Color.argb(65, 245, 158, 11)
            else -> Color.argb(65, 239, 68, 68)
        }
        guidedChipTextPaint.color = when {
            ok -> Color.rgb(110, 231, 183)
            warn -> Color.rgb(253, 224, 71)
            else -> Color.rgb(252, 165, 165)
        }
        canvas.drawRoundRect(guidedChipRect, 4.5f * dp, 4.5f * dp, guidedChipBgPaint)
        canvas.drawText(label, cx + 5f * dp, chipTextY, guidedChipTextPaint)
        cx += cw + chipGap
    }

    drawChip(if (ov.vioReady) "VIO ✓" else "VIO …", ok = ov.vioReady, warn = true)
    val deskLabel = if (ov.surfaceDetected && ov.surfaceMadMm.isFinite()) {
        String.format(loc, "Desk ±%.1fmm", ov.surfaceMadMm)
    } else {
        "Desk …"
    }
    drawChip(deskLabel, ok = ov.surfaceDetected, warn = true)
    val laserLabel = when {
        ov.laserPaused -> "Laser OFF"
        ov.laserVisible -> "Laser ✓"
        else -> "No Laser"
    }
    drawChip(laserLabel, ok = ov.laserVisible && !ov.laserPaused, warn = !ov.laserPaused)
    drawChip(if (ov.speedOk) "Speed ✓" else "Slow ↓", ok = ov.speedOk, warn = true)

    val frLbl = "${ov.framesAccepted} fr"
    val frW = guidedSmallLabelPaint.measureText(frLbl)
    guidedSmallLabelPaint.color = if (ov.readyToSolve) Color.rgb(110, 231, 183) else Color.rgb(148, 163, 184)
    if (cx + frW <= refitLegendRect.right - padH + 2f) {
        canvas.drawText(frLbl, refitLegendRect.right - padH - frW, chipTextY, guidedSmallLabelPaint)
    }
}

private fun trimOverlayText(text: String, paint: Paint, maxWidthPx: Float): String {
    if (paint.measureText(text) <= maxWidthPx) return text
    val n = paint.breakText(text, true, (maxWidthPx - paint.measureText("…")).coerceAtLeast(10f), null)
    return if (n > 1) text.substring(0, n).trimEnd() + "…" else text.take(1)
}

/**
 * Draws converged VIO 3D landmarks (emerald = on flat surface, amber = off-plane) and saved
 * LighterGlue virtual-anchor 3D marks (cyan hollow diamonds) in screen space while refitting
 * the laser plane, plus a compact status/legend pill. Zero per-frame allocations.
 */
internal fun OverlayView.drawPlaneRefitMarks(canvas: Canvas, ov: VioSurfaceLaserCalibrator.RefitOverlay) {
    // 1. Saved LighterGlue virtual-anchor 3D marks (cyan hollow diamonds with dark halo).
    val ancPx = ov.anchorMarkPx
    val ancN = ov.anchorMarkCount
    val dR = 4.2f * dp
    val ancHaloR = 5.4f * dp
    var i = 0
    while (i < ancN && i * 2 + 1 < ancPx.size) {
        refitPtBuf[0] = ancPx[i * 2]
        refitPtBuf[1] = ancPx[i * 2 + 1]
        m.mapPoints(refitPtBuf)
        val sx = refitPtBuf[0]
        val sy = refitPtBuf[1]
        canvas.drawCircle(sx, sy, ancHaloR, refitHaloPaint)
        refitDiamondPath.rewind()
        refitDiamondPath.moveTo(sx, sy - dR)
        refitDiamondPath.lineTo(sx + dR, sy)
        refitDiamondPath.lineTo(sx, sy + dR)
        refitDiamondPath.lineTo(sx - dR, sy)
        refitDiamondPath.close()
        canvas.drawPath(refitDiamondPath, refitAnchorPaint)
        i++
    }

    // 2. Off-plane VIO 3D landmarks (dim amber dots, single batched drawPoints).
    val offPx = ov.offPlanePx
    val offN = min(ov.offPlaneCount, offPx.size / 2)
    if (offN > 0) {
        val n2 = offN * 2
        if (refitOffBuf.size < n2) refitOffBuf = FloatArray(n2)
        m.mapPoints(refitOffBuf, 0, offPx, 0, offN)
        refitHaloPtPaint.strokeWidth = 6.4f * dp
        canvas.drawPoints(refitOffBuf, 0, n2, refitHaloPtPaint)
        refitOffPlanePtPaint.strokeWidth = 4.2f * dp
        canvas.drawPoints(refitOffBuf, 0, n2, refitOffPlanePtPaint)
    }

    // 3. Flat-surface VIO 3D inlier landmarks (bright emerald dots on top, single batched drawPoints).
    val inPx = ov.surfaceInlierPx
    val inN = min(ov.surfaceInlierCount, inPx.size / 2)
    if (inN > 0) {
        val n2 = inN * 2
        if (refitInBuf.size < n2) refitInBuf = FloatArray(n2)
        m.mapPoints(refitInBuf, 0, inPx, 0, inN)
        refitHaloPtPaint.strokeWidth = 10.0f * dp
        canvas.drawPoints(refitInBuf, 0, n2, refitHaloPtPaint)
        refitSurfacePtPaint.strokeWidth = 7.0f * dp
        canvas.drawPoints(refitInBuf, 0, n2, refitSurfacePtPaint)
    }

    // 4. Compact diagnostic & coverage HUD card near bottom-left of preview.
    val loc = java.util.Locale.US
    val useOrbitMode = boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT
    val orb = if (useOrbitMode) vioOrbitCalibrator?.lastStatus else null
    val lp = if (useOrbitMode) (orb?.locked ?: ov.lockedPlane) else (ov.lockedPlane ?: orb?.locked)
    val grade = lp?.qualityGrade()
    val badgeText: String? = when (grade) {
        AutoLaserPlane.QualityGrade.GOOD -> if (orb?.baPolished == true) "GOOD · BA" else "GOOD"
        AutoLaserPlane.QualityGrade.FAIR -> "FAIR"
        AutoLaserPlane.QualityGrade.BAD -> "BAD"
        null -> when {
            ov.laserPaused -> "LASER OFF"
            orb?.baSolving == true -> "SOLVING BA"
            orb?.solving == true -> "SOLVING"
            useOrbitMode && (orb?.framesAccepted ?: 0) > 0 -> "ORBIT"
            ov.surfaceDetected -> "12–56CM"
            else -> if (useOrbitMode) "ORBIT" else "12–56CM"
        }
    }
    val accentColor = when (grade) {
        AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
        AutoLaserPlane.QualityGrade.FAIR -> Color.rgb(245, 158, 11)
        AutoLaserPlane.QualityGrade.BAD -> Color.rgb(239, 68, 68)
        null -> when {
            ov.laserPaused -> Color.rgb(148, 163, 184)
            (orb?.framesAccepted ?: 0) > 0 || ov.surfaceDetected -> Color.rgb(56, 189, 248)
            else -> Color.argb(190, 56, 189, 248)
        }
    }
    val zRangeStr = if (ov.zMinMm.isFinite() && ov.zMaxMm.isFinite() && ov.zMaxMm > ov.zMinMm) {
        String.format(loc, "%.0f–%.0fcm", ov.zMinMm / 10.0, ov.zMaxMm / 10.0)
    } else if (lp != null && lp.zSpanMm > 1.0) {
        String.format(loc, "span %.0fmm", lp.zSpanMm)
    } else {
        String.format(loc, "%.0fmm", ov.zSpanMm)
    }
    val line1 = when {
        lp != null -> String.format(
            loc,
            "B %.1fmm · Yaw %+.2f° · Roll %+.2f°",
            lp.baselineMm,
            lp.yawDeg,
            lp.rollDeg,
        )
        orb != null -> {
            val why = when (orb.rejectReason) {
                "motion_fast" -> " (move slower)"
                "few_laser_px" -> if (ov.laserPaused) " (laser OFF)" else " (aim laser on object)"
                "pointing_straight_down" -> " (tilt ~30–45° toward object)"
                "solving_ba" -> " (running 6-DoF BA…)"
                "solving" -> " (fitting 3-DoF plane…)"
                else -> ""
            }
            "Orbit any 3D object on desk ≥60° across ≥3 angles$why"
        }
        ov.surfaceDetected -> String.format(
            loc,
            "Flat ±%.1fmm · %d/%d bins · %s · Az %.0f°",
            ov.surfaceMadMm,
            ov.activeBins,
            ov.requiredBins,
            zRangeStr,
            ov.azimuthSpanDeg,
        )
        useOrbitMode -> "Orbit any 3D object on desk ≥60° across ≥3 angles"
        else -> "Aim at flat textured surface & sweep distance 12–56 cm"
    }
    val line2 = if (lp != null) {
        val azPart = if (lp.azimuthSpanDeg.isFinite()) String.format(loc, " · Az %.0f°", lp.azimuthSpanDeg) else ""
        val deskPart = if (lp.deskMadMm.isFinite()) String.format(loc, " · Desk ±%.2fmm", lp.deskMadMm) else ""
        val errPart = if (lp.estErr30cmMm.isFinite()) String.format(loc, " · @30cm ±%.1fmm", lp.estErr30cmMm) else ""
        val binLabel = if (useOrbitMode) "ang" else "bins"
        val binCount = if (!useOrbitMode && ov.activeBins > lp.activeBins) ov.activeBins else lp.activeBins
        String.format(
            loc,
            "MAD %.2fmm · %s (%d %s)%s%s%s",
            lp.residualMadMm,
            zRangeStr,
            binCount,
            binLabel,
            azPart,
            deskPart,
            errPart,
        )
    } else if (orb != null) {
        if (ov.laserPaused) {
            String.format(
                loc,
                "Angles %d/%d · Az %.0f°/%.0f° · Frames %d · turn laser ON",
                orb.sectorsPopulated,
                orb.requiredSectors,
                orb.azimuthSpanDeg,
                orb.requiredSpanDeg,
                orb.framesAccepted,
            )
        } else {
            String.format(
                loc,
                "Angles %d/%d · Az %.0f°/%.0f° · Frames %d (target ≥20)",
                orb.sectorsPopulated,
                orb.requiredSectors,
                orb.azimuthSpanDeg,
                orb.requiredSpanDeg,
                orb.framesAccepted,
            )
        }
    } else {
        if (ov.laserPaused) {
            String.format(
                loc,
                "Pts %d/%d · Frames %d · VIO active — turn laser ON to sweep plane",
                ov.totalPoints,
                ov.requiredPoints,
                ov.framesAccepted,
            )
        } else {
            String.format(
                loc,
                "Pts %d/%d · Frames %d · Target ≥200mm span, ≥9 bins & ≥75° rotate",
                ov.totalPoints,
                ov.requiredPoints,
                ov.framesAccepted,
            )
        }
    }
    val line3: String? = if (lp != null) {
        val weak = lp.weakReasons()
        if (grade == AutoLaserPlane.QualityGrade.GOOD) {
            if (useOrbitMode) "Solved — tap Save Plane (or Solve BA after full orbit)"
            else "Solved — tap Save Plane"
        } else if (ov.laserPaused) {
            val need = if (weak.isNotEmpty()) " (" + weak.take(2).joinToString(" · ") + ")" else ""
            "Laser OFF — turn ON to continue$need"
        } else if (weak.isNotEmpty()) {
            val verb = if (useOrbitMode) "Keep orbiting" else "Keep sweeping 12–56cm"
            "$verb: " + weak.take(3).joinToString(" · ")
        } else null
    } else null

    val padH = 10f * dp
    val padV = 7f * dp
    val rowGap = 13.5f * dp
    val badgePadX = 5f * dp
    val badgeW = if (badgeText != null) refitBadgeTextPaint.measureText(badgeText) + badgePadX * 2f + 6f * dp else 0f
    val bins = if (orb != null) FloatArray(0) else ov.binFill
    val showBinBar = bins.isNotEmpty()
    val binBarH = if (showBinBar) 13f * dp else 0f
    val line3H = if (line3 != null) rowGap else 0f
    val legendW = refitLegendSubPaint.measureText(
        "VIO flat ${ov.surfaceInlierCount}   LG marks ${ov.anchorMarkCount}   off ${ov.offPlaneCount}",
    ) + 34f * dp
    val w1 = badgeW + refitLegendTitlePaint.measureText(line1)
    val w2 = refitLegendSubPaint.measureText(line2)
    val w3 = if (line3 != null) refitLegendHintPaint.measureText(line3) else 0f
    val minBarW = if (showBinBar) 235f * dp else 0f
    val boxW = (maxOf(w1, w2, w3, legendW, minBarW) + padH * 2f).coerceAtMost(width - 24f * dp)
    val boxH = padV * 2f + 11f * dp + rowGap + line3H + binBarH + rowGap + 2f * dp
    val left = 12f * dp
    val bottom = height - 12f * dp
    refitLegendRect.set(left, bottom - boxH, left + boxW, bottom)
    refitLegendBorderPaint.color = accentColor
    canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBgPaint)
    canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBorderPaint)

    var yCursor = refitLegendRect.top + padV + 9.5f * dp
    var titleX = refitLegendRect.left + padH
    if (badgeText != null) {
        val bw = refitBadgeTextPaint.measureText(badgeText) + badgePadX * 2f
        refitBadgeRect.set(titleX, yCursor - 9.5f * dp, titleX + bw, yCursor + 2.2f * dp)
        refitBadgeBgPaint.color = accentColor
        canvas.drawRoundRect(refitBadgeRect, 3.5f * dp, 3.5f * dp, refitBadgeBgPaint)
        canvas.drawText(badgeText, titleX + badgePadX, yCursor - 0.8f * dp, refitBadgeTextPaint)
        titleX += bw + 6f * dp
    }
    canvas.drawText(line1, titleX, yCursor, refitLegendTitlePaint)

    yCursor += rowGap
    canvas.drawText(line2, refitLegendRect.left + padH, yCursor, refitLegendSubPaint)

    if (line3 != null) {
        yCursor += rowGap
        refitLegendHintPaint.color = when (grade) {
            AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
            AutoLaserPlane.QualityGrade.BAD -> Color.rgb(248, 113, 113)
            else -> Color.rgb(251, 191, 36)
        }
        canvas.drawText(line3, refitLegendRect.left + padH, yCursor, refitLegendHintPaint)
    }

    if (showBinBar) {
        yCursor += 5f * dp
        val labelLeft = "12cm"
        val labelRight = "56cm"
        val lw = refitLegendSubPaint.measureText(labelLeft) + 4f * dp
        val rw = refitLegendSubPaint.measureText(labelRight) + 4f * dp
        val barLeft = refitLegendRect.left + padH + lw
        val barRight = (refitLegendRect.right - padH - rw).coerceAtLeast(barLeft + 44f * dp)
        val barTop = yCursor
        val barBottom = yCursor + 7.5f * dp
        canvas.drawText(labelLeft, refitLegendRect.left + padH, barBottom - 0.5f * dp, refitLegendSubPaint)
        canvas.drawText(labelRight, barRight + 4f * dp, barBottom - 0.5f * dp, refitLegendSubPaint)
        val nBins = bins.size
        val gap = 1.5f * dp
        val cellW = ((barRight - barLeft) - gap * (nBins - 1)) / nBins.toFloat()
        for (b in 0 until nBins) {
            val fill = bins[b].coerceIn(0f, 1f)
            val bx = barLeft + b * (cellW + gap)
            refitBinRect.set(bx, barTop, bx + cellW, barBottom)
            refitBinPaint.color = when {
                fill <= 0.01f -> Color.rgb(30, 41, 59)
                fill < 0.35f -> Color.argb((140 + (fill * 300f).toInt()).coerceAtMost(240), 245, 158, 11)
                else -> Color.argb((155 + (fill * 100f).toInt()).coerceAtMost(255), 34, 229, 139)
            }
            canvas.drawRoundRect(refitBinRect, 1.5f * dp, 1.5f * dp, refitBinPaint)
        }
        yCursor = barBottom + 1.5f * dp
    }

    // Draw colored swatches inline with legend counts on the bottom row.
    var cx = refitLegendRect.left + padH
    val cy = refitLegendRect.bottom - padV - 3.5f * dp
    val textY2 = refitLegendRect.bottom - padV
    // Green circle: VIO flat
    canvas.drawCircle(cx + 3.5f * dp, cy, 3.2f * dp, refitSurfacePaint)
    cx += 9.5f * dp
    val s1 = "VIO flat ${ov.surfaceInlierCount}"
    canvas.drawText(s1, cx, textY2, refitLegendSubPaint)
    cx += refitLegendSubPaint.measureText(s1) + 10f * dp
    // Cyan diamond: LighterGlue marks
    val mr = 3.5f * dp
    refitDiamondPath.rewind()
    refitDiamondPath.moveTo(cx + mr, cy - mr)
    refitDiamondPath.lineTo(cx + 2f * mr, cy)
    refitDiamondPath.lineTo(cx + mr, cy + mr)
    refitDiamondPath.lineTo(cx, cy)
    refitDiamondPath.close()
    canvas.drawPath(refitDiamondPath, refitAnchorPaint)
    cx += 2f * mr + 5f * dp
    val s2 = "LG marks ${ov.anchorMarkCount}"
    canvas.drawText(s2, cx, textY2, refitLegendSubPaint)
    cx += refitLegendSubPaint.measureText(s2) + 10f * dp
    // Amber dot: off-plane
    canvas.drawCircle(cx + 3f * dp, cy, 2.3f * dp, refitOffPlanePaint)
    cx += 8f * dp
    canvas.drawText("off ${ov.offPlaneCount}", cx, textY2, refitLegendSubPaint)
}


/** Shown on the preview while SuperVINS VIO is starting/initializing for plane refitting. */
internal fun OverlayView.drawPlaneRefitWaitingPill(canvas: Canvas) {
    val v = vio
    val line1 = when {
        v == null || !v.tracking -> "Starting SuperVINS VIO for plane refit…"
        !v.initialized -> "SuperVINS VIO initializing — move & tilt gently (>10°)"
        else -> "SuperVINS VIO active — aim at flat textured desk/wall"
    }
    val line2 = "Green = VIO flat surface · Cyan ◇ = LighterGlue marks"
    val padH = 10f * dp
    val padV = 7f * dp
    val w1 = refitLegendTitlePaint.measureText(line1)
    val w2 = refitLegendSubPaint.measureText(line2)
    val boxW = (maxOf(w1, w2) + padH * 2f).coerceAtMost(width - 24f * dp)
    val boxH = 38f * dp
    val left = 12f * dp
    val bottom = height - 12f * dp
    refitLegendRect.set(left, bottom - boxH, left + boxW, bottom)
    refitLegendBorderPaint.color = Color.argb(190, 245, 158, 11)
    canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBgPaint)
    canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBorderPaint)
    canvas.drawText(line1, refitLegendRect.left + padH, refitLegendRect.top + padV + 9.5f * dp, refitLegendTitlePaint)
    canvas.drawText(line2, refitLegendRect.left + padH, refitLegendRect.bottom - padV, refitLegendSubPaint)
}

internal fun OverlayView.rotateNormPoint(nx: Float, ny: Float, rot: Int, out: FloatArray) {
    when (rot) {
        90 -> { out[0] = 1f - ny; out[1] = nx }
        180 -> { out[0] = 1f - nx; out[1] = 1f - ny }
        270 -> { out[0] = ny; out[1] = 1f - nx }
        else -> { out[0] = nx; out[1] = ny }
    }
}

/** Draws live detected Wide ChArUco corners directly on the main Wide preview during Full Rig Calibration. */
internal fun OverlayView.drawRigWideCorners(canvas: Canvas, dual: RigDualPreviewSnapshot, rot: Int) {
    val pts = dual.wideNormCorners
    if (pts.size < 2 || width <= 0 || height <= 0) return
    val r = source?.latest()
    val fw = (r?.get(FrameResult.H.FRAME_W) ?: 0f).takeIf { it > 0f } ?: 1920f
    val fh = (r?.get(FrameResult.H.FRAME_H) ?: 0f).takeIf { it > 0f } ?: 1440f
    val rw = if (rot % 180 == 0) fw else fh
    val rh = if (rot % 180 == 0) fh else fw
    val s = minOf(width / rw, height / rh)
    val dx0 = (width - rw * s) * 0.5f
    val dy0 = (height - rh * s) * 0.5f
    val drawW = rw * s
    val drawH = rh * s

    var i = 0
    while (i + 1 < pts.size) {
        rotateNormPoint(pts[i], pts[i + 1], rot, rotTmp)
        val sx = dx0 + rotTmp[0] * drawW
        val sy = dy0 + rotTmp[1] * drawH
        canvas.drawCircle(sx, sy, 4.6f * dp, rigWideHaloPaint)
        canvas.drawCircle(sx, sy, 3.0f * dp, rigWideDotPaint)
        i += 2
    }
}

/**
 * Live Picture-in-Picture preview of the 120° Ultrawide camera in the bottom-left corner during
 * Full Rig Calibration so the user sees BOTH Wide (main view) and Ultrawide (PiP) simultaneously,
 * including live detected UW ChArUco corners, Wide's inner FOV box, and 4-corner edge targets.
 * Tap the card to toggle normal / enlarged size.
 */
internal fun OverlayView.drawRigUwPip(canvas: Canvas, dual: RigDualPreviewSnapshot, rot: Int) {
    val bmp = dual.uwBitmap
    if (width < 120 || height < 120) {
        uwPipRect.setEmpty()
        return
    }
    val margin = 10f * dp
    val domeW = min(width * 0.44f, 176f * dp)
    val aspect = if (bmp != null && bmp.width > 0 && bmp.height > 0) {
        bmp.width.toFloat() / bmp.height.toFloat()
    } else if (rot % 180 == 0) {
        4f / 3f
    } else {
        3f / 4f
    }
    val headerH = 18f * dp
    val footerH = 17f * dp
    val availCompactW = (width - domeW - 3f * margin).coerceAtLeast(116f * dp)
    val maxW = if (uwPipExpanded) {
        min(width * 0.64f, 260f * dp)
    } else {
        min(availCompactW, 174f * dp)
    }
    val maxImgH = if (uwPipExpanded) height * 0.56f else height * 0.36f
    var imgW = maxW
    var imgH = imgW / aspect
    if (imgH > maxImgH) {
        imgH = maxImgH
        imgW = imgH * aspect
    }
    val cardW = imgW
    val cardH = headerH + imgH + footerH
    val left = margin
    val top = (height - cardH - margin).coerceAtLeast(margin)
    uwPipRect.set(left, top, left + cardW, top + cardH)
    uwImgRect.set(left, top + headerH, left + imgW, top + headerH + imgH)
    val radius = 10f * dp

    uwCardBorderPaint.color = when {
        dual.uwDetected -> Color.argb(225, 34, 229, 139)
        dual.uwMeanLuma in 0..25 || dual.uwMeanLuma >= 215 -> Color.argb(225, 250, 204, 21)
        else -> Color.argb(180, 148, 163, 184)
    }

    // Clip rounded card interior so image & overlays stay crisp inside rounded corners.
    uwPipClipPath.reset()
    uwPipClipPath.addRoundRect(uwPipRect, radius, radius, Path.Direction.CW)
    canvas.save()
    canvas.clipPath(uwPipClipPath)
    canvas.drawRect(uwPipRect, uwCardBgPaint)

    if (bmp != null && !bmp.isRecycled) {
        canvas.drawBitmap(bmp, null, uwImgRect, uwBmpPaint)
    } else {
        canvas.drawText("Waiting for UW…", uwImgRect.centerX(), uwImgRect.centerY() + 3f * dp, uwWaitPaint)
    }

    // Dashed inner box (~55% x 55%) showing Wide's narrower 70° FOV inside UW's 120° frame.
    val insetX = uwImgRect.width() * 0.225f
    val insetY = uwImgRect.height() * 0.225f
    canvas.drawRect(
        uwImgRect.left + insetX,
        uwImgRect.top + insetY,
        uwImgRect.right - insetX,
        uwImgRect.bottom - insetY,
        uwWideFovDashPaint,
    )

    // Step 2 outer-edge 4-corner indicators: turn bright green as each UW outer quadrant collects >= 6 corners!
    if (dual.showEdgeGuides && dual.uwQuadCounts.size >= 4) {
        val arm = min(uwImgRect.width(), uwImgRect.height()) * 0.14f
        val pad = 5f * dp
        for (q in 0 until 4) {
            val repX = if ((q and 1) != 0) 0.75f else 0.25f
            val repY = if ((q and 2) != 0) 0.75f else 0.25f
            rotateNormPoint(repX, repY, rot, rotTmp)
            val isRight = rotTmp[0] >= 0.5f
            val isBottom = rotTmp[1] >= 0.5f
            val covered = dual.uwQuadCounts[q] >= 6
            uwCornerPaint.color = if (covered) Color.rgb(34, 229, 139) else Color.argb(170, 250, 204, 21)
            val cx = if (isRight) uwImgRect.right - pad else uwImgRect.left + pad
            val cy = if (isBottom) uwImgRect.bottom - pad else uwImgRect.top + pad
            val sx = if (isRight) -arm else arm
            val sy = if (isBottom) -arm else arm
            canvas.drawLine(cx, cy, cx + sx, cy, uwCornerPaint)
            canvas.drawLine(cx, cy, cx, cy + sy, uwCornerPaint)
        }
    }

    // Live detected UW ChArUco corners rendered directly on the UW image!
    val uPts = dual.uwNormCorners
    if (uPts.size >= 2) {
        var i = 0
        while (i + 1 < uPts.size) {
            rotateNormPoint(uPts[i], uPts[i + 1], rot, rotTmp)
            val px = uwImgRect.left + rotTmp[0] * uwImgRect.width()
            val py = uwImgRect.top + rotTmp[1] * uwImgRect.height()
            canvas.drawCircle(px, py, 3.6f * dp, uwCornerHaloPaint)
            canvas.drawCircle(px, py, 2.3f * dp, uwCornerDotPaint)
            i += 2
        }
    }

    // Header bar.
    uwHdrPaint.color = if (dual.uwDetected) Color.rgb(134, 239, 172) else Color.rgb(226, 232, 240)
    canvas.drawText(dual.headerText, left + 7f * dp, top + 12.5f * dp, uwHdrPaint)
    canvas.drawText(if (uwPipExpanded) "⤡" else "⤢", uwPipRect.right - 6f * dp, top + 13f * dp, uwExpPaint)

    // Footer bar.
    canvas.drawText(dual.footerText, uwPipRect.centerX(), uwPipRect.bottom - 5f * dp, uwFtrPaint)
    canvas.restore()

    canvas.drawRoundRect(uwPipRect, radius, radius, uwCardBorderPaint)
}

/**
 * Compact translucent Half-Ball (hemisphere) dome guide in the bottom-right corner so the user
 * can see which tilt angles around the flat board are covered while keeping the board in view.
 */
internal fun OverlayView.drawHalfBallDomeHud(canvas: Canvas, dg: DomeCoverageTracker.Snapshot) {
    val margin = 10f * dp
    val boxW = min(width * 0.44f, 176f * dp)
    val hasAxes = dg.axisProgress != null && dg.axisProgress.size >= 4
    val boxH = if (hasAxes) boxW + 34f * dp else boxW + 24f * dp
    val left = (width - boxW - margin).coerceAtLeast(margin)
    val top = (height - boxH - margin).coerceAtLeast(margin)
    domeCardRect.set(left, top, left + boxW, top + boxH)

    canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBgPaint)
    canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBorderPaint)

    val cx = domeCardRect.centerX()
    canvas.drawText(dg.title, cx, top + 13f * dp, domeTitlePaint)

    // Hemisphere disk centered below title.
    val domeR = (boxW * 0.35f).coerceAtLeast(28f * dp)
    val domeCy = top + 18f * dp + domeR + 4f * dp
    val innerR = domeR * 0.34f
    domeOvalOuter.set(cx - domeR, domeCy - domeR, cx + domeR, domeCy + domeR)

    // Draw 8 tilted half-ball wedges around the outer ring.
    for (i in 0 until 8) {
        val sector = 1 + i
        val startDeg = i * 45f - 22.5f
        val p = when {
            dg.sectorCounts.getOrElse(sector) { 0 } > 0 -> domeFillDone
            dg.targetSector == sector -> domeFillTarget
            else -> domeFillEmpty
        }
        canvas.drawArc(domeOvalOuter, startDeg, 45f, true, p)
        canvas.drawArc(domeOvalOuter, startDeg, 45f, true, domeLineStroke)
    }
    // Center overhead circle.
    val centerFill = when {
        dg.sectorCounts.getOrElse(0) { 0 } > 0 -> domeFillDone
        dg.targetSector == 0 -> domeFillTarget
        else -> domeFillEmpty
    }
    canvas.drawCircle(cx, domeCy, innerR, centerFill)
    canvas.drawCircle(cx, domeCy, innerR, domeLineStroke)
    // Outer dome rim.
    canvas.drawCircle(cx, domeCy, domeR, domeBorderPaint)

    // Live camera tilt dot on the half-ball.
    if (dg.boardVisible && dg.liveX.isFinite() && dg.liveY.isFinite()) {
        val dotX = cx + dg.liveX.coerceIn(-1f, 1f) * domeR * 0.92f
        val dotY = domeCy + dg.liveY.coerceIn(-1f, 1f) * domeR * 0.92f
        canvas.drawCircle(dotX, dotY, 7f * dp, domeDotHalo)
        canvas.drawCircle(dotX, dotY, 4f * dp, domeDotFill)
    }

    // Tilt readout inside top-right corner of the card.
    domeReadoutPaint.color = if (dg.boardVisible) Color.rgb(134, 239, 172) else Color.rgb(248, 113, 113)
    val tiltStr = if (dg.boardVisible && dg.liveTiltDeg.isFinite()) {
        String.format(java.util.Locale.US, "%.0f°", dg.liveTiltDeg)
    } else "—"
    canvas.drawText(tiltStr, domeCardRect.right - 6f * dp, top + 25f * dp, domeReadoutPaint)

    // Optional 4-axis excitation bars for Step 3 (6-DoF Camera-IMU motion).
    val axes = dg.axisProgress
    var textY = domeCy + domeR + 13f * dp
    if (axes != null && axes.size >= 4) {
        val barW = (boxW - 20f * dp) / 4f
        val barH = 5f * dp
        val barTop = domeCy + domeR + 6f * dp
        for (k in 0 until 4) {
            val bx = left + 10f * dp + k * barW + 2f * dp
            val bw = barW - 4f * dp
            domeBarRect.set(bx, barTop, bx + bw, barTop + barH)
            canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
            val fill = axes[k].coerceIn(0f, 1f)
            if (fill > 0.01f) {
                domeBarRect.set(bx, barTop, bx + bw * fill, barTop + barH)
                canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarFgPaint)
            }
            canvas.drawText(domeAxisLabels[k], bx + bw * 0.5f, barTop + barH + 8.5f * dp, domeAxisLblPaint)
        }
        textY = barTop + barH + 19f * dp
    } else {
        // Overall progress bar.
        val pLeft = left + 12f * dp
        val pRight = domeCardRect.right - 12f * dp
        val pTop = domeCy + domeR + 6f * dp
        domeBarRect.set(pLeft, pTop, pRight, pTop + 4f * dp)
        canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
        if (dg.progressFrac > 0.01f) {
            domeBarRect.set(pLeft, pTop, pLeft + (pRight - pLeft) * dg.progressFrac, pTop + 4f * dp)
            canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeProgressFgPaint)
        }
        textY = pTop + 14f * dp
    }

    canvas.drawText(dg.subtitle, cx, textY.coerceAtMost(domeCardRect.bottom - 5f * dp), domeSubPaint)
}

/**
 * Compact 3-ring + zenith Splat Dome coverage radar in the bottom-left corner (opposite
 * `fusionPreviewCard` in bottom-right) guiding full 360° × multi-elevation 3DGS capture.
 */
internal fun OverlayView.drawSplatDomeHud(canvas: Canvas, sd: SplatDomeTracker.Snapshot) {
    val margin = 10f * dp
    val boxW = min(width * 0.42f, 162f * dp)
    val hasTelem = sd.telemetry.isNotEmpty()
    val boxH = if (hasTelem) boxW + 30f * dp else boxW + 20f * dp
    val left = margin
    val top = (height - boxH - margin).coerceAtLeast(margin)
    domeCardRect.set(left, top, left + boxW, top + boxH)

    canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBgPaint)
    canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBorderPaint)

    val cx = domeCardRect.centerX()
    canvas.drawText(sd.title, cx, top + 13f * dp, domeTitlePaint)

    val domeR = (boxW * 0.36f).coerceAtLeast(28f * dp)
    val domeCy = top + 18f * dp + domeR + 2f * dp
    val rLow = domeR
    val rMid = domeR * 0.72f
    val rHigh = domeR * 0.44f
    val rZenith = domeR * 0.19f

    fun drawRing(radius: Float, baseCell: Int) {
        domeOvalOuter.set(cx - radius, domeCy - radius, cx + radius, domeCy + radius)
        for (i in 0 until 8) {
            val cell = baseCell + i
            val startDeg = i * 45f - 22.5f
            val fill = when {
                sd.cellCounts.getOrElse(cell) { 0 } > 0 -> domeFillDone
                sd.targetCell == cell -> domeFillTarget
                else -> domeFillEmpty
            }
            canvas.drawArc(domeOvalOuter, startDeg, 45f, true, fill)
            canvas.drawArc(domeOvalOuter, startDeg, 45f, true, domeLineStroke)
        }
    }

    // Paint outer -> inner so concentric rings cleanly nest with zero Path allocations.
    drawRing(rLow, 17)
    drawRing(rMid, 9)
    drawRing(rHigh, 1)

    val zenFill = when {
        sd.cellCounts.getOrElse(0) { 0 } > 0 -> domeFillDone
        sd.targetCell == 0 -> domeFillTarget
        else -> domeFillEmpty
    }
    canvas.drawCircle(cx, domeCy, rZenith, zenFill)
    canvas.drawCircle(cx, domeCy, rZenith, domeLineStroke)
    canvas.drawCircle(cx, domeCy, rHigh, domeLineStroke)
    canvas.drawCircle(cx, domeCy, rMid, domeLineStroke)
    canvas.drawCircle(cx, domeCy, rLow, domeBorderPaint)

    if (sd.poseValid && sd.liveX.isFinite() && sd.liveY.isFinite()) {
        val dotX = cx + sd.liveX.coerceIn(-1f, 1f) * domeR * 0.94f
        val dotY = domeCy + sd.liveY.coerceIn(-1f, 1f) * domeR * 0.94f
        canvas.drawCircle(dotX, dotY, 6.5f * dp, domeDotHalo)
        canvas.drawCircle(dotX, dotY, 3.8f * dp, domeDotFill)
    }

    domeReadoutPaint.color = if (sd.poseValid) Color.rgb(134, 239, 172) else Color.rgb(248, 113, 113)
    val readout = if (sd.poseValid && sd.liveElevDeg.isFinite()) {
        if (sd.liveDistM.isFinite()) {
            String.format(java.util.Locale.US, "%.0f° · %.0fcm", sd.liveElevDeg, sd.liveDistM * 100f)
        } else {
            String.format(java.util.Locale.US, "%.0f°", sd.liveElevDeg)
        }
    } else "—"
    canvas.drawText(readout, domeCardRect.right - 6f * dp, top + 24f * dp, domeReadoutPaint)

    val pLeft = left + 10f * dp
    val pRight = domeCardRect.right - 10f * dp
    val pTop = domeCy + domeR + 5f * dp
    domeBarRect.set(pLeft, pTop, pRight, pTop + 4f * dp)
    canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
    if (sd.progressFrac > 0.01f) {
        domeBarRect.set(pLeft, pTop, pLeft + (pRight - pLeft) * sd.progressFrac.coerceIn(0f, 1f), pTop + 4f * dp)
        canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeProgressFgPaint)
    }
    val subY = pTop + 13.5f * dp
    canvas.drawText(sd.subtitle, cx, subY, domeSubPaint)
    if (hasTelem) {
        canvas.drawText(sd.telemetry, cx, (subY + 11f * dp).coerceAtMost(domeCardRect.bottom - 4f * dp), domeAxisLblPaint)
    }
}
