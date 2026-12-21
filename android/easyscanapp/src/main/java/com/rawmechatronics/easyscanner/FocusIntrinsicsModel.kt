package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Focus-dependent camera intrinsics model `K(D)` for VCM autofocus Wide lenses across a
 * 20–60 cm (`5.0 D .. 1.67 D`) working range.
 *
 * Why a multi-focus curve beats single-focus intrinsics and ideal thin-lens formulas:
 * - Ultrawide (`cam0`) is fixed-focus, so its Kalibr intrinsics are valid at every distance.
 * - Wide (`cam1` + laser) moves along a 1-DoF VCM rail (`LENS_FOCUS_DISTANCE` in diopters).
 *   Real multi-element smartphone lenses exhibit both non-ideal focus breathing (`dfx/dD`, `dfy/dD`)
 *   and deterministic VCM optical-axis rail shift (`dcx/dD`, `dcy/dD`, often 1–4 px across 3 D).
 * - On a 15.48 mm Wide↔UW stereo baseline (~12 px disparity at 33 cm), even 1.5 px of unmodelled
 *   principal-point shift or focus breathing creates a ~10–15% stereo VIO scale error.
 *
 * This model stores calibrated ChArUco focus stops in `files/wide_focus_curve.json`, fits a
 * weighted linear model in diopters `(fx(D), fy(D), cx(D), cy(D))`, and evaluates exact relative
 * per-frame corrections `(fxScale, fyScale, dCxPx, dCyPx)` anchored at Kalibr's reference focus
 * `refDiopters` (so at `D == refDiopters`, the correction is exact identity and preserves Kalibr
 * stereo extrinsics untouched). When fewer than 2 empirical stops span >= 0.8 D, it gracefully
 * falls back to thin-lens breathing anchored at Kalibr's `refDiopters`.
 */
class FocusIntrinsicsModel(
    val refDiopters: Double,
    val focalLengthMm: Double = 5.4,
    val anchors: List<Anchor> = emptyList(),
    /** Optional factory infinity (`0.0 D`) lens intrinsics (`LENS_INTRINSIC_CALIBRATION`) to auto-measure real breathing vs Kalibr `refDiopters`. */
    val factoryInfinityFx960: Double = Double.NaN,
    val factoryInfinityFy960: Double = Double.NaN,
) {
    /** One calibrated ChArUco intrinsics measurement at a locked focus distance (normalized to 960x720). */
    data class Anchor(
        val focusDiopters: Double,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val width: Double,
        val height: Double,
        val rmsPx: Double = 0.6,
        val source: String = "charuco",
    ) {
        /** Scale this anchor cleanly into canonical [REF_W]×[REF_H] pixel coordinates. */
        fun normalized(): Anchor {
            if (abs(width - REF_W) < 1e-3 && abs(height - REF_H) < 1e-3) return this
            val sx = REF_W / width
            val sy = REF_H / height
            return Anchor(
                focusDiopters = focusDiopters,
                fx = fx * sx,
                fy = fy * sy,
                cx = (cx + 0.5) * sx - 0.5,
                cy = (cy + 0.5) * sy - 0.5,
                width = REF_W,
                height = REF_H,
                rmsPx = rmsPx * sx,
                source = source,
            )
        }
    }

    /** Fitted linear focus-breathing + VCM rail-shift slopes in canonical [REF_W]×[REF_H] pixels/diopter. */
    data class FittedCurve(
        val dMin: Double,
        val dMax: Double,
        val dMean: Double,
        val fxAtMean: Double,
        val fyAtMean: Double,
        val cxAtMean: Double,
        val cyAtMean: Double,
        /** Fractional focal-length slope `(dfx/dD) / fx` per diopter (typically +0.003..+0.012 / D). */
        val fxFracPerD: Double,
        val fyFracPerD: Double,
        /** Principal-point VCM rail shift in canonical 960×720 pixels per diopter. */
        val cxPx960PerD: Double,
        val cyPx720PerD: Double,
        val anchorCount: Int,
        val maxResidualPx960: Double,
    )

    /** Per-frame intrinsics correction relative to the static Kalibr reference `K_ref` at `refDiopters`. */
    data class FrameCorrection(
        val fxScale: Double,
        val fyScale: Double,
        /** Principal-point shift `(cx(D) - cx(refD))` in the caller's target image resolution (pixels). */
        val dCxPx: Double,
        val dCyPx: Double,
        val usedEmpiricalCurve: Boolean,
    ) {
        val isIdentity: Boolean
            get() = abs(fxScale - 1.0) < 1e-6 &&
                abs(fyScale - 1.0) < 1e-6 &&
                abs(dCxPx) < 1e-4 &&
                abs(dCyPx) < 1e-4

        companion object {
            val IDENTITY = FrameCorrection(1.0, 1.0, 0.0, 0.0, false)
        }
    }

    val fittedCurve: FittedCurve? = fitCurve(anchors)
    val hasEmpiricalCurve: Boolean get() = fittedCurve != null

    /** Human-readable reason why [fittedCurve] is null (or empty string when valid). */
    val rejectionReason: String = if (fittedCurve != null) "" else diagnoseFitFailure(anchors)

    /**
     * Sorted canonical (`960×720`) calibrated stops that form [fittedCurve].
     * Used for exact piecewise-linear `K(D)` interpolation between adjacent stops so filling
     * intermediate gaps refines local non-linear VCM rail shift and focus breathing directly.
     */
    val curveKnots: List<Anchor> = if (fittedCurve != null) selectCurveKnots(anchors) else emptyList()

    /**
     * Automatic real-lens breathing slope `(fxFracPerD, fyFracPerD)` derived directly from Samsung/Android
     * factory infinity (`0.0 D`, `LENS_INTRINSIC_CALIBRATION`) vs Kalibr `live_intrinsics.json` at `refDiopters`
     * when no multi-stop ChArUco curve is saved. Captures real internal-lens breathing (e.g. Fold5 `+0.86%/D`
     * vs thin-lens `+0.54%/D`) with zero manual calibration noise and keeps `(dCx, dCy) = (0, 0)`.
     */
    val factoryKalibrSlopePerD: Pair<Double, Double>? = run {
        if (fittedCurve != null) return@run null
        if (!refDiopters.isFinite() || refDiopters < 1.0 ||
            !factoryInfinityFx960.isFinite() || !factoryInfinityFy960.isFinite() ||
            factoryInfinityFx960 <= 100.0 || factoryInfinityFy960 <= 100.0
        ) return@run null
        val refAnchor = anchors.firstOrNull { abs(it.focusDiopters - refDiopters) < 0.15 }?.normalized()
            ?: return@run null
        val fxFrac = (refAnchor.fx - factoryInfinityFx960) / (refAnchor.fx * refDiopters)
        val fyFrac = (refAnchor.fy - factoryInfinityFy960) / (refAnchor.fy * refDiopters)
        if (!fxFrac.isFinite() || !fyFrac.isFinite()) return@run null
        if (fxFrac !in 0.002..0.018 || fyFrac !in 0.002..0.018) return@run null
        if (abs(fxFrac - fyFrac) > 0.004) return@run null
        fxFrac to fyFrac
    }

    /** Calibrated diopter range `[minD, maxD]` covered by empirical stops (or `[1.6, refD+1.2]` when Factory+Kalibr active). */
    val calibratedRangeDiopters: Pair<Double, Double>?
        get() = fittedCurve?.let { it.dMin to it.dMax }
            ?: factoryKalibrSlopePerD?.let { 1.65 to (refDiopters + 1.2).coerceAtMost(5.5) }

    /**
     * Evaluates the exact relative correction `(fxScale, fyScale, dCxPx, dCyPx)` for a frame
     * captured at physical focus [actualDiopters] at image resolution `[targetWidth] × [targetHeight]`.
     *
     * Guaranteed properties:
     * - At `actualDiopters == refDiopters`: exact identity `(1.0, 1.0, 0.0, 0.0)`.
     * - With a valid empirical curve (`>= 2` stops spanning `>= 0.8 D`): uses measured focal
     *   breathing and VCM principal-point slopes.
     * - Otherwise: falls back to thin-lens focus breathing anchored strictly at [refDiopters]
     *   (Kalibr's calibrated focus, never a drifted user lock).
     */
    fun correctionAt(
        actualDiopters: Double,
        targetWidth: Int,
        targetHeight: Int,
    ): FrameCorrection {
        if (!actualDiopters.isFinite() || actualDiopters < 0.0 ||
            !refDiopters.isFinite() || refDiopters < 0.0 ||
            targetWidth <= 0 || targetHeight <= 0
        ) {
            return FrameCorrection.IDENTITY
        }
        val dClamped = actualDiopters.coerceIn(MIN_EVAL_D, MAX_EVAL_D)
        val deltaD = dClamped - refDiopters
        if (abs(deltaD) < 1e-4) return FrameCorrection.IDENTITY

        val c = fittedCurve
        if (c != null) {
            // Smooth weighted-linear regression for (fx, fy) across all diopters (eliminating
            // raw-knot negative local slopes and refDiopters dip bias) + piecewise-linear (cx, cy)
            // across calibrated knots inside [dMin, dMax] for curved VCM rail bend, anchored
            // strictly at refDiopters so D == refDiopters is always exact identity with Kalibr.
            val atRef = evalCurveAt960(refDiopters, c, curveKnots)
            val atCur = evalCurveAt960(dClamped, c, curveKnots)
            val fxScale = (atCur[0] / atRef[0]).coerceIn(0.92, 1.08)
            val fyScale = (atCur[1] / atRef[1]).coerceIn(0.92, 1.08)
            val maxShiftX = MAX_SHIFT_PX_960 * targetWidth / REF_W
            val maxShiftY = MAX_SHIFT_PX_960 * targetHeight / REF_H
            val dCx = ((atCur[2] - atRef[2]) * (targetWidth.toDouble() / REF_W)).coerceIn(-maxShiftX, maxShiftX)
            val dCy = ((atCur[3] - atRef[3]) * (targetHeight.toDouble() / REF_H)).coerceIn(-maxShiftY, maxShiftY)
            return FrameCorrection(fxScale, fyScale, dCx, dCy, usedEmpiricalCurve = true)
        }

        val fkSlope = factoryKalibrSlopePerD
        if (fkSlope != null) {
            val fxScale = (1.0 + fkSlope.first * deltaD).coerceIn(0.92, 1.08)
            val fyScale = (1.0 + fkSlope.second * deltaD).coerceIn(0.92, 1.08)
            return FrameCorrection(fxScale, fyScale, 0.0, 0.0, usedEmpiricalCurve = true)
        }

        // Fallback: thin-lens focus breathing anchored strictly at Kalibr's refDiopters.
        val scale = FocusSweepController.focusBreathingScale(dClamped, refDiopters, focalLengthMm)
        return FrameCorrection(scale, scale, 0.0, 0.0, usedEmpiricalCurve = false)
    }

    /** Human-readable multi-line calibration summary for CalibrationActivity / dialogs. */
    fun summaryText(): String {
        val c = fittedCurve
        if (c == null) {
            val fk = factoryKalibrSlopePerD
            val refStr = if (refDiopters.isFinite() && refDiopters > 0.05) {
                "%.2f D (%.0f cm)".format(java.util.Locale.US, refDiopters, 100.0 / refDiopters)
            } else "uncalibrated"
            if (fk != null) {
                return String.format(
                    java.util.Locale.US,
                    "Auto Factory(0D) + Kalibr(%s) breathing active across 20–60 cm\n" +
                        "  breathing: fx %+.2f%%/D · fy %+.2f%%/D (0 px VCM shift)\n" +
                        "  (optional: run 3-stop ChArUco curve to also measure VCM cx/cy shift)",
                    refStr, fk.first * 100.0, fk.second * 100.0,
                )
            }
            return "Thin-lens fallback anchored at $refStr (${anchors.size} stops — calibrate 3 stops for 20–60 cm AF)"
        }
        val nearCm = 100.0 / c.dMax
        val farCm = 100.0 / c.dMin
        val stopList = if (curveKnots.isNotEmpty()) {
            curveKnots.sortedByDescending { it.focusDiopters }
                .joinToString(" · ") { "%.0f cm".format(java.util.Locale.US, 100.0 / it.focusDiopters) }
        } else ""
        val interpLabel = if (curveKnots.size >= 3) "piecewise-linear" else "linear"
        return buildString {
            append(
                String.format(
                    java.util.Locale.US,
                    "%d stops covering %.0f–%.0f cm (%.1f–%.1f D · %s)\n",
                    c.anchorCount, nearCm, farCm, c.dMin, c.dMax, interpLabel,
                ),
            )
            if (stopList.isNotEmpty()) {
                append("  stops: ").append(stopList).append('\n')
            }
            append(
                String.format(
                    java.util.Locale.US,
                    "  breathing: fx %+.2f%%/D · fy %+.2f%%/D\n" +
                        "  VCM center shift: cx %+.2f · cy %+.2f px/D (@960w)\n" +
                        "  linear fit max residual: %.2f px",
                    c.fxFracPerD * 100.0, c.fyFracPerD * 100.0,
                    c.cxPx960PerD, c.cyPx720PerD,
                    c.maxResidualPx960,
                ),
            )
        }
    }

    /**
     * Suggests midpoint focus stops (nearest-first, in diopters) to fill the largest gaps between
     * already-calibrated `focus_curve` stops without discarding existing data.
     *
     * Example: existing `[1.8, 3.0, 4.5 D]` -> suggests `[3.75 D (~27 cm), 2.40 D (~42 cm)]`.
     * When all internal gaps are already `< minGapD`, suggests extending near/far coverage edges.
     */
    fun suggestedGapStops(minGapD: Double = 0.85, maxNewStops: Int = 3): FloatArray {
        val existing = anchors.filter { it.source == "focus_curve" }.sortedBy { it.focusDiopters }
        if (existing.size < 2) return DEFAULT_CALIB_STOPS_DIOPTERS.copyOf()
        val gaps = ArrayList<Pair<Double, Double>>() // (gapSizeD, midpointD)
        for (i in 0 until existing.size - 1) {
            val dLo = existing[i].focusDiopters
            val dHi = existing[i + 1].focusDiopters
            val gap = dHi - dLo
            if (gap >= minGapD) {
                // Round to exact 0.1 D increments matching AppSettings `focus_diopters_tenths` so
                // the locked physical VCM stop matches the recorded knot diopter with zero quantization bias.
                val mid = kotlin.math.round(((dLo + dHi) * 0.5) * 10.0) / 10.0
                gaps.add(gap to mid)
            }
        }
        if (gaps.isNotEmpty()) {
            // Take the largest gaps (up to maxNewStops) and order them nearest-first for ergonomic capture.
            return gaps.sortedByDescending { it.first }
                .take(maxNewStops.coerceAtLeast(1))
                .map { it.second.toFloat() }
                .sortedDescending()
                .toFloatArray()
        }
        // Internal gaps are already dense (< minGapD): suggest extending uncovered near/far edges.
        val ext = ArrayList<Float>()
        val dMax = existing.last().focusDiopters
        val dMin = existing.first().focusDiopters
        if (dMax < 5.0) ext.add(5.5f) // ~18 cm close-up
        if (dMin > 1.55) ext.add(1.4f) // ~71 cm far
        return if (ext.isNotEmpty()) ext.take(maxNewStops).toFloatArray() else floatArrayOf(3.8f, 2.4f)
    }

    /** Returns a copy with [anchor] normalized to canonical 960×720 and inserted/replaced (merges stops within 0.20 D of the same source). */
    fun withAnchor(anchor: Anchor): FocusIntrinsicsModel {
        val norm = anchor.normalized()
        val kept = anchors.map { it.normalized() }.filterNot {
            abs(it.focusDiopters - norm.focusDiopters) < 0.20 && it.source == norm.source
        } + norm
        return FocusIntrinsicsModel(
            refDiopters = refDiopters,
            focalLengthMm = focalLengthMm,
            anchors = kept.sortedBy { it.focusDiopters },
            factoryInfinityFx960 = factoryInfinityFx960,
            factoryInfinityFy960 = factoryInfinityFy960,
        )
    }

    fun toJson(): JSONObject = JSONObject().apply {
        put("schema", SCHEMA)
        if (refDiopters.isFinite()) put("ref_focus_diopters", refDiopters)
        put("focal_length_mm", focalLengthMm)
        val arr = JSONArray()
        for (raw in anchors) {
            val a = raw.normalized()
            arr.put(JSONObject().apply {
                put("focus_diopters", a.focusDiopters)
                put("fx", a.fx); put("fy", a.fy)
                put("cx", a.cx); put("cy", a.cy)
                put("width", a.width); put("height", a.height)
                put("rms_px", a.rmsPx)
                put("source", a.source)
            })
        }
        put("anchors", arr)
        fittedCurve?.let { c ->
            put("fitted", JSONObject().apply {
                put("d_min", c.dMin); put("d_max", c.dMax)
                put("fx_frac_per_d", c.fxFracPerD); put("fy_frac_per_d", c.fyFracPerD)
                put("cx_px960_per_d", c.cxPx960PerD); put("cy_px720_per_d", c.cyPx720PerD)
                put("max_residual_px960", c.maxResidualPx960)
            })
        }
    }

    fun saveToFile(file: File): Boolean = runCatching {
        file.parentFile?.mkdirs()
        file.writeText(toJson().toString(2))
        true
    }.getOrDefault(false)

    companion object {
        const val FILE_NAME = "wide_focus_curve.json"
        private const val SCHEMA = "easyscanner.wide_focus_curve.v1"
        const val REF_W = 960.0
        const val REF_H = 720.0

        /** Default 3 calibration stops evenly spaced in diopters across 20–60 cm (`22 / 33 / 55 cm`). */
        val DEFAULT_CALIB_STOPS_DIOPTERS = floatArrayOf(4.5f, 3.0f, 1.8f)

        private const val MIN_SPAN_DIOPTERS = 0.80
        private const val MIN_EVAL_D = 0.50
        private const val MAX_EVAL_D = 8.00
        // Physical lens breathing guard: smartphone VCM lenses increase focal length when focusing
        // closer (+0.1..+1.8%/D); tiny negative internal-focus (-0.5%/D) is tolerated, but strongly
        // negative slopes or anisotropic fx/fy splits indicate a noisy/blurry calibration stop.
        private const val MIN_FRAC_SLOPE_PER_D = -0.005
        private const val MAX_FRAC_SLOPE_PER_D = 0.028
        private const val MAX_ANISO_SLOPE_DIFF_PER_D = 0.006
        private const val MAX_CENTER_SLOPE_PX960_PER_D = 6.5
        // Separate distance-independent residual bounds in canonical 960x720 pixels so closely
        // spaced gap stops (0.6-0.8 D apart) are judged with the exact same fairness as 1.5 D stops:
        // - fx/fy has ±1-1.5% (~7-10 px @ 960) natural ChArUco depth-coupling variance -> allow <= 14 px.
        // - cx/cy is tighter and captures real curved VCM rail bend -> allow <= 8 px.
        private const val MAX_FOCAL_RESIDUAL_PX_960 = 14.0
        private const val MAX_CENTER_RESIDUAL_PX_960 = 8.0
        private const val MAX_SHIFT_PX_960 = 24.0

        internal fun selectCurveKnots(rawAnchors: List<Anchor>): List<Anchor> {
            val allNorm = rawAnchors.map { it.normalized() }.filter {
                it.focusDiopters.isFinite() && it.focusDiopters >= 0.0 &&
                    it.fx.isFinite() && it.fy.isFinite() &&
                    it.cx.isFinite() && it.cy.isFinite() && it.fx > 100.0 && it.fy > 100.0
            }.sortedBy { it.focusDiopters }
            if (allNorm.size < 2) return emptyList()
            val sameCurve = allNorm.filter { it.source == "focus_curve" }
            val sameSpan = if (sameCurve.size >= 2) {
                sameCurve.last().focusDiopters - sameCurve.first().focusDiopters
            } else 0.0
            return if (sameCurve.size >= 2 && sameSpan >= MIN_SPAN_DIOPTERS) sameCurve else allNorm
        }

        private fun evalCurveAt960(d: Double, c: FittedCurve, knots: List<Anchor>): DoubleArray {
            val slopeFx = c.fxFracPerD * c.fxAtMean
            val slopeFy = c.fyFracPerD * c.fyAtMean
            val ddMean = d - c.dMean
            // Evaluate (fx, fy) from the smooth weighted linear fit (physical VCM focal breathing
            // is linear in diopters, whereas raw ChArUco knots carry ±1% depth-coupling noise).
            val fx = (c.fxAtMean + slopeFx * ddMean).coerceAtLeast(100.0)
            val fy = (c.fyAtMean + slopeFy * ddMean).coerceAtLeast(100.0)
            if (knots.size < 2) {
                val ddCenter = d.coerceIn(c.dMin, c.dMax) - c.dMean
                return doubleArrayOf(
                    fx,
                    fy,
                    c.cxAtMean + c.cxPx960PerD * ddCenter,
                    c.cyAtMean + c.cyPx720PerD * ddCenter,
                )
            }
            val first = knots.first()
            if (d <= first.focusDiopters) {
                // Clamp VCM principal-point shift at calibrated [dMin, dMax] stops: physical VCM
                // lens rails bend non-monotonically and hit mechanical stops outside the calibrated
                // range, whereas focal breathing (fx, fy) remains linear in diopters.
                return doubleArrayOf(fx, fy, first.cx, first.cy)
            }
            val last = knots.last()
            if (d >= last.focusDiopters) {
                return doubleArrayOf(fx, fy, last.cx, last.cy)
            }
            for (i in 0 until knots.size - 1) {
                val a = knots[i]
                val b = knots[i + 1]
                if (d <= b.focusDiopters) {
                    val span = b.focusDiopters - a.focusDiopters
                    val t = if (span > 1e-6) ((d - a.focusDiopters) / span).coerceIn(0.0, 1.0) else 0.0
                    return doubleArrayOf(
                        fx,
                        fy,
                        a.cx + t * (b.cx - a.cx),
                        a.cy + t * (b.cy - a.cy),
                    )
                }
            }
            return doubleArrayOf(fx, fy, last.cx, last.cy)
        }

        /**
         * Returns true when a loaded empirical `wide_focus_curve.json` has an unacceptable fit
         * residual (`> 3.5 px @ 960w`) or disagrees with the active `live_intrinsics.json` anchor
         * (e.g. after Full Rig Calibration updated Wide K while an older focus curve remained on
         * disk, or after a file-migration touched mtimes).
         */
        internal fun isCurveStaleAgainstBase(
            parsed: FocusIntrinsicsModel,
            baseAnchor: Anchor,
            curveMtimeMs: Long,
            baseMtimeMs: Long,
        ): Boolean {
            val c = parsed.fittedCurve ?: return false
            // Always reject a high-residual curve regardless of file mtimes.
            if (c.maxResidualPx960 > 3.5) return true
            val baseIsNewer = curveMtimeMs > 0L && baseMtimeMs > curveMtimeMs + 1000L
            // On-phone Full Rig Calibration shares the exact same OpenCV ChArUco distortion model
            // as focus_curve, so principal-point/focal disagreement with it is always stale
            // regardless of mtime (external Kalibr radtan may carry a static distortion offset when
            // focus_curve was freshly calibrated after Kalibr).
            val samePipelineBase = baseAnchor.source == RigCalibrationWriter.SOURCE_TAG
            if (!baseIsNewer && !samePipelineBase) return false
            val base = baseAnchor.normalized()
            val pred = evalCurveAt960(base.focusDiopters, c, parsed.curveKnots)
            val dCx = abs(pred[2] - base.cx)
            val dCy = abs(pred[3] - base.cy)
            val relFx = abs(pred[0] - base.fx) / base.fx.coerceAtLeast(100.0)
            val relFy = abs(pred[1] - base.fy) / base.fy.coerceAtLeast(100.0)
            return dCx > 3.5 || dCy > 3.5 || relFx > 0.025 || relFy > 0.025
        }

        /** Loads `files/wide_focus_curve.json` (and/or Kalibr `live_intrinsics.json` ref focus + optional factory 0 D guess). */
        fun load(
            filesDir: File,
            focalLengthMm: Double = 5.4,
            factoryGuess: IntrinsicsGuess? = null,
        ): FocusIntrinsicsModel {
            val liveFile = File(filesDir, "live_intrinsics.json")
            val baseAnchor = readIntrinsicsAnchor(liveFile, defaultSource = "kalibr")
            val facFx960 = factoryGuess?.takeIf { it.width > 100.0 && it.fx > 50.0 }
                ?.let { it.fx * (REF_W / it.width) } ?: Double.NaN
            val facFy960 = factoryGuess?.takeIf { it.height > 100.0 && it.fy > 50.0 }
                ?.let { it.fy * (REF_H / it.height) } ?: Double.NaN
            val curveFile = File(filesDir, FILE_NAME)
            if (curveFile.isFile && curveFile.length() > 20L) {
                val parsed = runCatching { fromJson(JSONObject(curveFile.readText()), focalLengthMm) }.getOrNull()
                if (parsed != null) {
                    val highResidual = (parsed.fittedCurve?.maxResidualPx960 ?: 0.0) > 3.5
                    val staleAgainstBase = highResidual || (
                        baseAnchor != null && isCurveStaleAgainstBase(
                            parsed = parsed,
                            baseAnchor = baseAnchor,
                            curveMtimeMs = curveFile.lastModified(),
                            baseMtimeMs = liveFile.lastModified(),
                        )
                        )
                    if (!staleAgainstBase) {
                        val refD = baseAnchor?.focusDiopters ?: parsed.refDiopters
                        return FocusIntrinsicsModel(refD, focalLengthMm, parsed.anchors, facFx960, facFy960)
                    }
                    runCatching {
                        android.util.Log.w(
                            "FocusIntrinsicsModel",
                            "Ignoring stale/noisy wide_focus_curve.json (maxRes=%.2f px); using fresh live_intrinsics.json + Factory(0D) breathing".format(
                                java.util.Locale.US,
                                parsed.fittedCurve?.maxResidualPx960 ?: -1.0,
                            ),
                        )
                    }
                }
            }
            val refD = baseAnchor?.focusDiopters ?: Double.NaN
            val initialAnchors = if (baseAnchor != null) listOf(baseAnchor.normalized()) else emptyList()
            return FocusIntrinsicsModel(refD, focalLengthMm, initialAnchors, facFx960, facFy960)
        }

        fun readIntrinsicsAnchor(file: File, defaultSource: String = "charuco"): Anchor? {
            if (!file.isFile || file.length() < 20L) return null
            return runCatching {
                val o = JSONObject(file.readText())
                val fx = o.optDouble("fx", Double.NaN)
                val fy = o.optDouble("fy", Double.NaN)
                val cx = o.optDouble("cx", Double.NaN)
                val cy = o.optDouble("cy", Double.NaN)
                val w = o.optDouble("width", Double.NaN)
                val h = o.optDouble("height", Double.NaN)
                val d = o.optDouble("focus_diopters", Double.NaN)
                val rms = o.optDouble("rms_px", 0.6).takeIf { it.isFinite() && it > 0.05 } ?: 0.6
                val src = o.optString("source", defaultSource).ifBlank { defaultSource }
                if (!fx.isFinite() || !fy.isFinite() || !cx.isFinite() || !cy.isFinite() ||
                    !w.isFinite() || !h.isFinite() || !d.isFinite() ||
                    fx <= 50.0 || fy <= 50.0 || w < 160.0 || h < 120.0 || d !in 0.2..12.0
                ) {
                    null
                } else {
                    Anchor(d, fx, fy, cx, cy, w, h, rms, src)
                }
            }.getOrNull()
        }

        fun fromJson(o: JSONObject, focalLengthMm: Double = 5.4): FocusIntrinsicsModel {
            val refD = o.optDouble("ref_focus_diopters", Double.NaN)
            val fl = o.optDouble("focal_length_mm", focalLengthMm).takeIf { it.isFinite() && it in 1.5..25.0 } ?: focalLengthMm
            val anchors = ArrayList<Anchor>()
            val arr = o.optJSONArray("anchors")
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val a = arr.optJSONObject(i) ?: continue
                    val d = a.optDouble("focus_diopters", Double.NaN)
                    val fx = a.optDouble("fx", Double.NaN)
                    val fy = a.optDouble("fy", Double.NaN)
                    val cx = a.optDouble("cx", Double.NaN)
                    val cy = a.optDouble("cy", Double.NaN)
                    val w = a.optDouble("width", Double.NaN)
                    val h = a.optDouble("height", Double.NaN)
                    val rms = a.optDouble("rms_px", 0.6).takeIf { it.isFinite() && it > 0.05 } ?: 0.6
                    val src = a.optString("source", "charuco")
                    if (d.isFinite() && fx.isFinite() && fy.isFinite() && cx.isFinite() && cy.isFinite() &&
                        w.isFinite() && h.isFinite() && fx > 50.0 && fy > 50.0 && w >= 160.0 && h >= 120.0 && d in 0.2..12.0
                    ) {
                        anchors.add(Anchor(d, fx, fy, cx, cy, w, h, rms, src).normalized())
                    }
                }
            }
            return FocusIntrinsicsModel(refD, fl, anchors.sortedBy { it.focusDiopters })
        }

        /**
         * Immediate single-stop focal sanity check against a known reference anchor (e.g. Kalibr
         * Wide `fx/fy`). Catches parallel-motion planar degeneracy (e.g. `fx = 2029` when real
         * `fx ≈ 1341`, +51% off) right on Stop 1 instead of waiting for the final stop.
         *
         * Returns `null` when plausible, or a clear user-facing explanation when rejected.
         */
        fun validateSingleStopAgainstRef(stop: Anchor, refAnchor: Anchor?): String? {
            if (refAnchor == null) return null
            val sn = stop.normalized()
            val rn = refAnchor.normalized()
            if (rn.fx <= 100.0 || rn.fy <= 100.0) return null
            val fxDiffFrac = (sn.fx - rn.fx) / rn.fx
            val fyDiffFrac = (sn.fy - rn.fy) / rn.fy
            if (abs(fxDiffFrac) > MAX_SINGLE_STOP_REF_DIFF_FRAC || abs(fyDiffFrac) > MAX_SINGLE_STOP_REF_DIFF_FRAC) {
                return String.format(
                    java.util.Locale.US,
                    "fx=%.0f is %+.0f%% off reference (%.0f) — move in a half-ball tilting 30–45° around the flat board",
                    stop.fx, fxDiffFrac * 100.0, rn.fx * (stop.width / REF_W),
                )
            }
            return null
        }

        private const val MAX_SINGLE_STOP_REF_DIFF_FRAC = 0.14

        internal fun diagnoseFitFailure(rawAnchors: List<Anchor>): String {
            return fitCurveWithReason(rawAnchors).second
        }

        internal fun fitCurve(rawAnchors: List<Anchor>): FittedCurve? {
            return fitCurveWithReason(rawAnchors).first
        }

        private fun fitCurveWithReason(rawAnchors: List<Anchor>): Pair<FittedCurve?, String> {
            val norm = selectCurveKnots(rawAnchors)
            if (norm.size < 2) return null to "need at least 2 solved stops (have ${norm.size})"

            val dMin = norm.first().focusDiopters
            val dMax = norm.last().focusDiopters
            if (dMax - dMin < MIN_SPAN_DIOPTERS) {
                return null to String.format(
                    java.util.Locale.US,
                    "focus span %.2f D is narrower than %.1f D", dMax - dMin, MIN_SPAN_DIOPTERS,
                )
            }

            // Weighted linear regression in diopters (inverse-variance weight from reprojection RMS).
            var sw = 0.0; var sd = 0.0
            for (a in norm) {
                val w = 1.0 / (max(0.25, a.rmsPx) * max(0.25, a.rmsPx))
                sw += w
                sd += w * a.focusDiopters
            }
            if (sw <= 1e-9) return null to "zero calibration weight"
            val dMean = sd / sw

            var sdd = 0.0
            var sfx = 0.0; var sfy = 0.0; var scx = 0.0; var scy = 0.0
            for (a in norm) {
                val w = 1.0 / (max(0.25, a.rmsPx) * max(0.25, a.rmsPx))
                val dd = a.focusDiopters - dMean
                sdd += w * dd * dd
                sfx += w * a.fx; sfy += w * a.fy; scx += w * a.cx; scy += w * a.cy
            }
            if (sdd <= 1e-6) return null to "degenerate diopter spacing"
            val fxMean = sfx / sw; val fyMean = sfy / sw
            val cxMean = scx / sw; val cyMean = scy / sw

            var dfx = 0.0; var dfy = 0.0; var dcx = 0.0; var dcy = 0.0
            for (a in norm) {
                val w = 1.0 / (max(0.25, a.rmsPx) * max(0.25, a.rmsPx))
                val dd = a.focusDiopters - dMean
                dfx += w * dd * (a.fx - fxMean)
                dfy += w * dd * (a.fy - fyMean)
                dcx += w * dd * (a.cx - cxMean)
                dcy += w * dd * (a.cy - cyMean)
            }
            val slopeFx = dfx / sdd
            val slopeFy = dfy / sdd
            val slopeCx = dcx / sdd
            val slopeCy = dcy / sdd

            val fxFrac = slopeFx / fxMean
            val fyFrac = slopeFy / fyMean
            if (!fxFrac.isFinite() || !fyFrac.isFinite() || !slopeCx.isFinite() || !slopeCy.isFinite()) {
                return null to "non-finite fitted slope"
            }
            // Reject unphysical negative/steep breathing, anisotropic fx/fy splits, or wild center shifts.
            if (fxFrac !in MIN_FRAC_SLOPE_PER_D..MAX_FRAC_SLOPE_PER_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "fx breathing slope %+.2f%%/D outside [%.1f..+%.1f]%%/D",
                    fxFrac * 100.0, MIN_FRAC_SLOPE_PER_D * 100.0, MAX_FRAC_SLOPE_PER_D * 100.0,
                )
            }
            if (fyFrac !in MIN_FRAC_SLOPE_PER_D..MAX_FRAC_SLOPE_PER_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "fy breathing slope %+.2f%%/D outside [%.1f..+%.1f]%%/D",
                    fyFrac * 100.0, MIN_FRAC_SLOPE_PER_D * 100.0, MAX_FRAC_SLOPE_PER_D * 100.0,
                )
            }
            if (abs(fxFrac - fyFrac) > MAX_ANISO_SLOPE_DIFF_PER_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "anisotropic fx/fy breathing split (fx %+.2f%%/D vs fy %+.2f%%/D)",
                    fxFrac * 100.0, fyFrac * 100.0,
                )
            }
            if (abs(slopeCx) > MAX_CENTER_SLOPE_PX960_PER_D || abs(slopeCy) > MAX_CENTER_SLOPE_PX960_PER_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "principal-point slope cx=%+.2f cy=%+.2f px/D exceeds %.1f px/D (@960w)",
                    slopeCx, slopeCy, MAX_CENTER_SLOPE_PX960_PER_D,
                )
            }

            // Distance-independent per-stop residual check: does NOT divide noise by tiny ΔD, so
            // densely spaced gap stops (0.6-0.8 D) are judged with the same fairness as wide stops.
            var maxRes = 0.0
            for (a in norm) {
                val dd = a.focusDiopters - dMean
                val rFx = abs(a.fx - (fxMean + slopeFx * dd))
                val rFy = abs(a.fy - (fyMean + slopeFy * dd))
                val rCx = abs(a.cx - (cxMean + slopeCx * dd))
                val rCy = abs(a.cy - (cyMean + slopeCy * dd))
                val focalRes = max(rFx, rFy)
                val centerRes = max(rCx, rCy)
                if (focalRes > MAX_FOCAL_RESIDUAL_PX_960) {
                    return null to String.format(
                        java.util.Locale.US,
                        "stop %.1f D focal length off curve by %.1f px (> %.0f px @960w)",
                        a.focusDiopters, focalRes, MAX_FOCAL_RESIDUAL_PX_960,
                    )
                }
                if (centerRes > MAX_CENTER_RESIDUAL_PX_960) {
                    return null to String.format(
                        java.util.Locale.US,
                        "stop %.1f D center (cx/cy) off curve by %.1f px (> %.0f px @960w)",
                        a.focusDiopters, centerRes, MAX_CENTER_RESIDUAL_PX_960,
                    )
                }
                maxRes = max(maxRes, max(focalRes, centerRes))
            }
            return FittedCurve(
                dMin = dMin,
                dMax = dMax,
                dMean = dMean,
                fxAtMean = fxMean,
                fyAtMean = fyMean,
                cxAtMean = cxMean,
                cyAtMean = cyMean,
                fxFracPerD = fxFrac,
                fyFracPerD = fyFrac,
                cxPx960PerD = slopeCx,
                cyPx720PerD = slopeCy,
                anchorCount = norm.size,
                maxResidualPx960 = maxRes,
            ) to ""
        }
    }
}
