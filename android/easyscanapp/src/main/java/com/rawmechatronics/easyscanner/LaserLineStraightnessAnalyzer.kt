package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Computes real-time 2D laser-stripe straightness, screen tilt angle, centering offset, and
 * optical bow from raw detected `LASER_RAW` pixels `[u0, v0, ...]` so the user can align and
 * tighten an adjustable laser mount with instant sub-degree visual feedback.
 */
object LaserLineStraightnessAnalyzer {

    enum class Grade(val label: String) {
        /** Within ±2.0° of ideal horizontal/vertical axis. */
        STRAIGHT("STRAIGHT"),
        /** Within ±5.0° — well inside calibration tolerance. */
        GOOD("GOOD"),
        /** 5.0°–12.0° off axis — recommend straightening before calibrating. */
        TILTED("TILTED"),
        /** >12.0° off axis — too crooked for optimal stripe coverage/stereo. */
        CROOKED("CROOKED"),
    }

    data class Reading(
        val valid: Boolean,
        /** True when the stripe runs closer to horizontal on the rotated display screen. */
        val isScreenHorizontal: Boolean,
        /**
         * True when the stripe runs across the camera's short sensor axis (`u ≈ const`, spanning
         * rows `v`), which cuts 90° across long-axis stacked stereo cameras (e.g. Fold5 Wide↔UW).
         */
        val isSensorShortAxis: Boolean,
        /**
         * Signed clockwise tilt relative to the nearest upright display axis (`[-45°, +45°]`).
         * Positive = tilted clockwise on screen (twist counter-clockwise ↺ to level);
         * Negative = tilted counter-clockwise on screen (twist clockwise ↻ to level).
         */
        val tiltDeg: Double,
        /**
         * Signed perpendicular offset of the stripe midpoint from frame center (`[-50%, +50%]`).
         * Horizontal line: negative = above center, positive = below center.
         * Vertical line: negative = left of center, positive = right of center.
         */
        val centerOffsetPct: Double,
        /** Inlier RMS perpendicular deviation from the fitted straight line (sensor pixels). */
        val rmsPx: Double,
        /**
         * Quadratic optical bow sagitta (`|med(midThird) - 0.5 * (med(end1) + med(end2))|`, sensor px).
         * Averages out random pixel noise while exposing lens/surface curvature cleanly.
         */
        val bowPx: Double,
        /** Fraction of the rotated frame's major dimension spanned by the stripe (`0..1`). */
        val spanFrac: Double,
        val inlierCount: Int,
        val grade: Grade,
        /** Fitted straight-line endpoints in rotated upright display coordinates `[0..rw, 0..rh]`. */
        val x0: Float,
        val y0: Float,
        val x1: Float,
        val y1: Float,
        /** Midpoint of the fitted stripe in rotated upright display coordinates `[0..rw, 0..rh]`. */
        val midX: Float,
        val midY: Float,
    )

    const val MIN_POINTS = 24
    const val MIN_SPAN_FRAC = 0.14
    const val MAX_SAMPLES = 256
    const val STRAIGHT_DEG = 2.0
    const val GOOD_DEG = 5.0
    const val TILTED_DEG = 12.0

    fun classifyGrade(absTiltDeg: Double): Grade = when {
        absTiltDeg <= STRAIGHT_DEG -> Grade.STRAIGHT
        absTiltDeg <= GOOD_DEG -> Grade.GOOD
        absTiltDeg <= TILTED_DEG -> Grade.TILTED
        else -> Grade.CROOKED
    }

    /**
     * Reusable scratch buffers to keep 60 Hz UI-thread calls free of per-frame array allocations.
     */
    class Scratch {
        val sx = FloatArray(MAX_SAMPLES)
        val sy = FloatArray(MAX_SAMPLES)
        val resid = DoubleArray(MAX_SAMPLES)
        val absResid = DoubleArray(MAX_SAMPLES)
        val along = DoubleArray(MAX_SAMPLES)
        val third0 = DoubleArray(MAX_SAMPLES)
        val third1 = DoubleArray(MAX_SAMPLES)
        val third2 = DoubleArray(MAX_SAMPLES)
        val weights = DoubleArray(MAX_SAMPLES)
    }

    /**
     * Fits a robust 2-pass trimmed straight line to `[coords[offset], coords[offset + 1], ...]`
     * (`count` sensor-frame `(u, v)` points in `[0..frameW, 0..frameH]`) rotated clockwise by
     * [sensorOrientationDeg] (`0`, `90`, `180`, `270`).
     */
    fun analyze(
        coords: FloatArray,
        offset: Int,
        count: Int,
        frameW: Float,
        frameH: Float,
        sensorOrientationDeg: Int,
        scratch: Scratch = Scratch(),
    ): Reading? {
        if (count < MIN_POINTS || offset < 0 || offset + count * 2 > coords.size) return null
        if (!frameW.isFinite() || !frameH.isFinite() || frameW < 32f || frameH < 32f) return null

        val rot = ((sensorOrientationDeg % 360) + 360) % 360
        val rw = if (rot % 180 == 0) frameW else frameH
        val rh = if (rot % 180 == 0) frameH else frameW

        val sampleCount = min(count, MAX_SAMPLES)
        val sx = scratch.sx
        val sy = scratch.sy
        var n = 0
        var minU = Float.POSITIVE_INFINITY
        var maxU = Float.NEGATIVE_INFINITY
        var minV = Float.POSITIVE_INFINITY
        var maxV = Float.NEGATIVE_INFINITY
        for (sIdx in 0 until sampleCount) {
            val i = if (sampleCount == count) {
                sIdx
            } else {
                ((sIdx.toLong() * (count - 1).toLong()) / (sampleCount - 1).toLong()).toInt()
            }
            val u = coords[offset + i * 2]
            val v = coords[offset + i * 2 + 1]
            if (u.isFinite() && v.isFinite()) {
                if (u < minU) minU = u
                if (u > maxU) maxU = u
                if (v < minV) minV = v
                if (v > maxV) maxV = v
                when (rot) {
                    90 -> {
                        sx[n] = frameH - v
                        sy[n] = u
                    }
                    180 -> {
                        sx[n] = frameW - u
                        sy[n] = frameH - v
                    }
                    270 -> {
                        sx[n] = v
                        sy[n] = frameW - u
                    }
                    else -> {
                        sx[n] = u
                        sy[n] = v
                    }
                }
                n++
            }
        }
        if (n < MIN_POINTS) return null

        val w = scratch.weights
        for (k in 0 until n) w[k] = 1.0

        // Pass 1: unweighted PCA line fit.
        var mx = 0.0
        var my = 0.0
        var dx = 1.0
        var dy = 0.0
        if (!fitWeightedPca(sx, sy, w, n) { cx, cy, ux, uy -> mx = cx; my = cy; dx = ux; dy = uy }) {
            return null
        }

        // Pass 2: robust trimmed Huber-style refit so edge blobs or small step breaks don't skew tilt.
        val absR = scratch.absResid
        var nx = -dy
        var ny = dx
        for (k in 0 until n) {
            absR[k] = abs((sx[k] - mx) * nx + (sy[k] - my) * ny)
        }
        absR.sort(0, n)
        val mad = absR[n / 2]
        val cut = max(3.5, mad * 2.8)
        val huber = max(1.5, mad * 1.5)
        var inlCnt = 0
        for (k in 0 until n) {
            val e = abs((sx[k] - mx) * nx + (sy[k] - my) * ny)
            if (e <= cut) {
                w[k] = if (e <= huber) 1.0 else (huber / e)
                inlCnt++
            } else {
                w[k] = 0.0
            }
        }
        if (inlCnt < MIN_POINTS / 2) return null
        if (!fitWeightedPca(sx, sy, w, n) { cx, cy, ux, uy -> mx = cx; my = cy; dx = ux; dy = uy }) {
            return null
        }

        // Canonicalize direction sign so tiltDeg is always signed clockwise relative to nearest screen axis.
        val isScreenHorizontal = abs(dx) >= abs(dy)
        if (isScreenHorizontal) {
            if (dx < 0.0) { dx = -dx; dy = -dy }
        } else {
            if (dy < 0.0) { dx = -dx; dy = -dy }
        }
        nx = -dy
        ny = dx

        val tiltDeg = if (isScreenHorizontal) {
            Math.toDegrees(atan2(dy, dx))
        } else {
            // Vertical top->bottom vector tilted clockwise has dx < 0, dy > 0.
            Math.toDegrees(atan2(-dx, dy))
        }

        // Measure inlier RMS, longitudinal span, and 3-zone quadratic bow sagitta.
        val resid = scratch.resid
        val along = scratch.along
        var tMin = Double.POSITIVE_INFINITY
        var tMax = Double.NEGATIVE_INFINITY
        var sumSq = 0.0
        var finalInl = 0
        val finalCut = max(4.5, cut * 1.25)
        for (k in 0 until n) {
            val px = sx[k].toDouble() - mx
            val py = sy[k].toDouble() - my
            val e = px * nx + py * ny
            if (abs(e) <= finalCut) {
                val t = px * dx + py * dy
                resid[finalInl] = e
                along[finalInl] = t
                if (t < tMin) tMin = t
                if (t > tMax) tMax = t
                sumSq += e * e
                finalInl++
            }
        }
        if (finalInl < MIN_POINTS / 2 || !tMin.isFinite() || !tMax.isFinite()) return null
        val spanPx = tMax - tMin
        val majorDim = if (isScreenHorizontal) rw.toDouble() else rh.toDouble()
        val spanFrac = (spanPx / majorDim).coerceIn(0.0, 1.0)
        if (spanFrac < MIN_SPAN_FRAC) return null

        val rmsPx = sqrt(sumSq / finalInl)

        // Quadratic optical bow sagitta: compare center-20% median signed residual against outer-20%
        // ends. For a parabolic arc y = A*(1 - u^2) on u in [-1, 1], med(|u|<=0.2) = 0.99*A and
        // med(|u|>=0.6) = 0.36*A, so dividing by 0.63 recovers exact peak-to-chord sagitta A in px.
        val tEndL = tMin + spanPx * 0.20
        val tMidL = tMin + spanPx * 0.40
        val tMidR = tMin + spanPx * 0.60
        val tEndR = tMin + spanPx * 0.80
        val b0 = scratch.third0
        val b1 = scratch.third1
        val b2 = scratch.third2
        var c0 = 0; var c1 = 0; var c2 = 0
        for (k in 0 until finalInl) {
            val t = along[k]
            val e = resid[k]
            when {
                t <= tEndL -> b0[c0++] = e
                t >= tMidL && t <= tMidR -> b1[c1++] = e
                t >= tEndR -> b2[c2++] = e
            }
        }
        val bowPx = if (c0 >= 3 && c1 >= 3 && c2 >= 3) {
            b0.sort(0, c0); b1.sort(0, c1); b2.sort(0, c2)
            val m0 = b0[c0 / 2]
            val m1 = b1[c1 / 2]
            val m2 = b2[c2 / 2]
            abs(m1 - 0.5 * (m0 + m2)) / 0.63
        } else {
            0.0
        }

        val tMid = 0.5 * (tMin + tMax)
        val midX = mx + dx * tMid
        val midY = my + dy * tMid
        val centerOffsetPct = if (isScreenHorizontal) {
            ((midY - rh * 0.5) / rh.toDouble()) * 100.0
        } else {
            ((midX - rw * 0.5) / rw.toDouble()) * 100.0
        }.coerceIn(-50.0, 50.0)

        // Sensor short axis = runs primarily along sensor V (`maxV - minV >= maxU - minU`), i.e. `u ≈ const`.
        val isSensorShortAxis = (maxV - minV) >= (maxU - minU)

        return Reading(
            valid = true,
            isScreenHorizontal = isScreenHorizontal,
            isSensorShortAxis = isSensorShortAxis,
            tiltDeg = tiltDeg,
            centerOffsetPct = centerOffsetPct,
            rmsPx = rmsPx,
            bowPx = bowPx,
            spanFrac = spanFrac,
            inlierCount = finalInl,
            grade = classifyGrade(abs(tiltDeg)),
            x0 = (mx + dx * tMin).toFloat(),
            y0 = (my + dy * tMin).toFloat(),
            x1 = (mx + dx * tMax).toFloat(),
            y1 = (my + dy * tMax).toFloat(),
            midX = midX.toFloat(),
            midY = midY.toFloat(),
        )
    }

    private inline fun fitWeightedPca(
        sx: FloatArray,
        sy: FloatArray,
        w: DoubleArray,
        n: Int,
        out: (mx: Double, my: Double, dx: Double, dy: Double) -> Unit,
    ): Boolean {
        var wSum = 0.0
        var sumX = 0.0
        var sumY = 0.0
        for (k in 0 until n) {
            val wk = w[k]
            if (wk <= 0.0) continue
            wSum += wk
            sumX += wk * sx[k]
            sumY += wk * sy[k]
        }
        if (wSum <= 1e-6) return false
        val mx = sumX / wSum
        val my = sumY / wSum
        var sxx = 0.0
        var syy = 0.0
        var sxy = 0.0
        for (k in 0 until n) {
            val wk = w[k]
            if (wk <= 0.0) continue
            val ax = sx[k] - mx
            val ay = sy[k] - my
            sxx += wk * ax * ax
            syy += wk * ay * ay
            sxy += wk * ax * ay
        }
        if (sxx + syy < 16.0) return false
        // Principal eigenvector of symmetric 2x2 [[sxx, sxy], [sxy, syy]].
        val theta = 0.5 * atan2(2.0 * sxy, sxx - syy)
        out(mx, my, cos(theta), sin(theta))
        return true
    }
}

/**
 * Smooths live frame-to-frame [LaserLineStraightnessAnalyzer.Reading] telemetry with exponential
 * averaging so the angle readout stays steady while adjusting a 3-axis mount, while snapping
 * immediately after orientation changes or brief gaps.
 */
class LaserLineStraightnessTracker(
    private val alpha: Double = 0.25,
    private val holdMs: Long = 260L,
    private val resetGapMs: Long = 450L,
) {
    private val scratch = LaserLineStraightnessAnalyzer.Scratch()
    private var smoothed: LaserLineStraightnessAnalyzer.Reading? = null
    private var lastSeenMs: Long = 0L

    fun reset() {
        smoothed = null
        lastSeenMs = 0L
    }

    fun update(
        coords: FloatArray?,
        offset: Int,
        count: Int,
        frameW: Float,
        frameH: Float,
        sensorOrientationDeg: Int,
        nowMs: Long,
    ): LaserLineStraightnessAnalyzer.Reading? {
        val raw = if (coords != null && count >= LaserLineStraightnessAnalyzer.MIN_POINTS) {
            LaserLineStraightnessAnalyzer.analyze(
                coords = coords,
                offset = offset,
                count = count,
                frameW = frameW,
                frameH = frameH,
                sensorOrientationDeg = sensorOrientationDeg,
                scratch = scratch,
            )
        } else {
            null
        }
        if (raw == null) {
            val prev = smoothed
            if (prev != null && nowMs >= lastSeenMs && (nowMs - lastSeenMs) <= holdMs) {
                return prev
            }
            smoothed = null
            return null
        }

        val prev = smoothed
        val gapMs = if (lastSeenMs > 0L) (nowMs - lastSeenMs) else Long.MAX_VALUE
        lastSeenMs = nowMs

        val next = if (prev == null ||
            prev.isScreenHorizontal != raw.isScreenHorizontal ||
            gapMs < 0L || gapMs > resetGapMs
        ) {
            raw
        } else {
            val a = alpha.coerceIn(0.05, 1.0)
            val b = 1.0 - a
            val tilt = b * prev.tiltDeg + a * raw.tiltDeg
            val off = b * prev.centerOffsetPct + a * raw.centerOffsetPct
            val rms = b * prev.rmsPx + a * raw.rmsPx
            val bow = b * prev.bowPx + a * raw.bowPx
            raw.copy(
                tiltDeg = tilt,
                centerOffsetPct = off,
                rmsPx = rms,
                bowPx = bow,
                grade = LaserLineStraightnessAnalyzer.classifyGrade(abs(tilt)),
            )
        }
        smoothed = next
        return next
    }
}
