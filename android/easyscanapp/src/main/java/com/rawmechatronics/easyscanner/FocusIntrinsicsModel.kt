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
    /**
     * Optional Dual-Pixel PDAF calibrated mapping from true metric optical diopters `1 / Z_true`
     * to Camera2 hardware `LENS_FOCUS_DISTANCE` (`D_cmd = gain * (1 / Z_true) + offsetD`).
     * Corrects `focusDistanceCalibration = APPROXIMATE` HAL bias on VCM lenses (e.g. Fold5 Wide).
     */
    val focusDistanceMap: FocusDistanceMap? = null,
) {
    /** One settled Dual-Pixel PDAF sample paired with exact ChArUco board optical-axis distance `Z_true`. */
    data class FocusDistanceSample(
        val trueDistanceM: Double,
        val pdafFocusDiopters: Double,
        val weight: Double = 1.0,
    )

    /**
     * Calibrated linear VCM focus-distance mapping:
     * `D_cmd = gain * (1 / Z_true_m) + offsetD`.
     */
    data class FocusDistanceMap(
        val gain: Double,
        val offsetD: Double,
        val dTrueMin: Double,
        val dTrueMax: Double,
        val sampleCount: Int,
        val binCount: Int,
        val madD: Double,
        val maxErrD: Double,
        val source: String = "pdaf_charuco",
    ) {
        fun commandDioptersForTrueD(trueD: Double, maxDiopters: Double = 10.0): Double {
            if (!trueD.isFinite() || trueD <= 0.05) return Double.NaN
            return (gain * trueD + offsetD).coerceIn(0.15, maxDiopters.coerceIn(2.0, 14.0))
        }

        fun commandDioptersForDistanceM(distanceM: Double, maxDiopters: Double = 10.0): Double {
            if (!distanceM.isFinite() || distanceM <= 0.05) return Double.NaN
            return commandDioptersForTrueD(1.0 / distanceM, maxDiopters)
        }

        fun trueDioptersForCommandD(cmdD: Double): Double {
            if (!cmdD.isFinite() || !gain.isFinite() || gain < 0.25) return cmdD
            return ((cmdD - offsetD) / gain).coerceIn(0.15, 14.0)
        }

        fun trueDistanceMForCommandD(cmdD: Double): Double {
            val td = trueDioptersForCommandD(cmdD)
            return if (td.isFinite() && td > 0.05) 1.0 / td else Double.NaN
        }

        /** Signed HAL diopter bias `(D_cmd - D_true)` at reference metric distance [distanceM] (default 30 cm). */
        fun biasAtDistanceM(distanceM: Double = 0.30): Double {
            if (!distanceM.isFinite() || distanceM <= 0.05) return 0.0
            val dTrue = 1.0 / distanceM
            return (gain * dTrue + offsetD) - dTrue
        }

        fun toJson(): JSONObject = JSONObject().apply {
            put("gain", gain)
            put("offset_d", offsetD)
            put("d_true_min", dTrueMin)
            put("d_true_max", dTrueMax)
            put("sample_count", sampleCount)
            put("bin_count", binCount)
            put("mad_d", madD)
            put("max_err_d", maxErrD)
            put("source", source)
        }

        companion object {
            fun fromJson(o: JSONObject?): FocusDistanceMap? {
                if (o == null) return null
                val gain = o.optDouble("gain", Double.NaN)
                val offsetD = o.optDouble("offset_d", Double.NaN)
                val dMin = o.optDouble("d_true_min", Double.NaN)
                val dMax = o.optDouble("d_true_max", Double.NaN)
                val n = o.optInt("sample_count", 0)
                val bins = o.optInt("bin_count", 0)
                val mad = o.optDouble("mad_d", 0.0)
                val maxErr = o.optDouble("max_err_d", mad)
                val src = o.optString("source", "pdaf_charuco").ifBlank { "pdaf_charuco" }
                if (!gain.isFinite() || !offsetD.isFinite() || !dMin.isFinite() || !dMax.isFinite() ||
                    gain !in PDAF_MIN_GAIN..PDAF_MAX_GAIN ||
                    offsetD !in PDAF_MIN_OFFSET_D..PDAF_MAX_OFFSET_D ||
                    dMax < dMin
                ) {
                    return null
                }
                return FocusDistanceMap(
                    gain = gain,
                    offsetD = offsetD,
                    dTrueMin = dMin,
                    dTrueMax = dMax,
                    sampleCount = n,
                    binCount = bins,
                    madD = if (mad.isFinite() && mad >= 0.0) mad else 0.0,
                    maxErrD = if (maxErr.isFinite() && maxErr >= 0.0) maxErr else 0.0,
                    source = src,
                )
            }
        }
    }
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
    val hasFocusDistanceMap: Boolean get() = focusDistanceMap != null

    /** Maps a true metric distance (meters) to calibrated Camera2 `LENS_FOCUS_DISTANCE` (diopters). */
    fun commandDioptersForDistanceM(distanceM: Double, maxDiopters: Double = 10.0): Double {
        if (!distanceM.isFinite() || distanceM <= 0.05) return Double.NaN
        return commandDioptersForTrueD(1.0 / distanceM, maxDiopters)
    }

    /** Maps true optical diopters (`1 / Z_true_m`) to calibrated Camera2 `LENS_FOCUS_DISTANCE`. */
    fun commandDioptersForTrueD(trueD: Double, maxDiopters: Double = 10.0): Double {
        if (!trueD.isFinite() || trueD <= 0.05) return Double.NaN
        val map = focusDistanceMap
        if (map != null) return map.commandDioptersForTrueD(trueD, maxDiopters)
        return trueD.coerceIn(0.15, maxDiopters.coerceIn(2.0, 14.0))
    }

    /** Maps a hardware `LENS_FOCUS_DISTANCE` command back to true optical diopters (`1 / Z_true_m`). */
    fun trueDioptersForCommandD(cmdD: Double): Double {
        if (!cmdD.isFinite() || cmdD <= 0.05) return cmdD
        val map = focusDistanceMap
        return map?.trueDioptersForCommandD(cmdD) ?: cmdD
    }

    /** Maps a hardware `LENS_FOCUS_DISTANCE` command back to true sharp focus distance (meters). */
    fun trueDistanceMForCommandD(cmdD: Double): Double {
        val td = trueDioptersForCommandD(cmdD)
        return if (td.isFinite() && td > 0.05) 1.0 / td else Double.NaN
    }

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
            // Smooth Huber-weighted linear regression for (fx, fy, cx, cy) anchored strictly at
            // refDiopters (exact identity at Kalibr focus): eliminates raw-knot depth-coupling
            // zig-zag and far-stop principal-point outliers while clamping (cx, cy) at [dMin, dMax].
            val atRef = evalCurveAt960(refDiopters, c)
            val atCur = evalCurveAt960(dClamped, c)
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
        val pdafLine = focusDistanceMap?.let { m ->
            val bias30 = m.biasAtDistanceM(0.30)
            val nearCm = if (m.dTrueMax > 0.05) 100.0 / m.dTrueMax else 0.0
            val farCm = if (m.dTrueMin > 0.05) 100.0 / m.dTrueMin else 0.0
            String.format(
                java.util.Locale.US,
                "  PDAF focus map: gain %.3f · offset %+.2f D (@30cm %+.2f D · %.0f–%.0f cm · MAD %.2f D · %d pts)",
                m.gain, m.offsetD, bias30, nearCm, farCm, m.madD, m.sampleCount,
            )
        } ?: "  PDAF focus map: uncalibrated (using nominal 1/Z — run 15s PDAF calibration)"

        val c = fittedCurve
        if (c == null) {
            val fk = factoryKalibrSlopePerD
            val refStr = if (refDiopters.isFinite() && refDiopters > 0.05) {
                "%.2f D (%.0f cm)".format(java.util.Locale.US, refDiopters, trueDistanceMForCommandD(refDiopters) * 100.0)
            } else "uncalibrated"
            if (fk != null) {
                return String.format(
                    java.util.Locale.US,
                    "Auto Factory(0D) + Kalibr(%s) breathing active across 20–60 cm\n" +
                        "  breathing: fx %+.2f%%/D · fy %+.2f%%/D (0 px VCM shift)\n" +
                        "%s\n" +
                        "  (optional: run 3-stop ChArUco curve to also measure VCM cx/cy shift)",
                    refStr, fk.first * 100.0, fk.second * 100.0, pdafLine,
                )
            }
            return "Thin-lens fallback anchored at $refStr (${anchors.size} stops — calibrate 3 stops for 20–60 cm AF)\n$pdafLine"
        }
        val nearCm = trueDistanceMForCommandD(c.dMax) * 100.0
        val farCm = trueDistanceMForCommandD(c.dMin) * 100.0
        val stopList = if (curveKnots.isNotEmpty()) {
            curveKnots.sortedByDescending { it.focusDiopters }
                .joinToString(" · ") { "%.0f cm".format(java.util.Locale.US, trueDistanceMForCommandD(it.focusDiopters) * 100.0) }
        } else ""
        return buildString {
            append(
                String.format(
                    java.util.Locale.US,
                    "%d stops covering %.0f–%.0f cm (%.1f–%.1f D · Huber-linear)\n",
                    c.anchorCount, nearCm, farCm, c.dMin, c.dMax,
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
                        "  Huber fit max residual: %.2f px\n",
                    c.fxFracPerD * 100.0, c.fyFracPerD * 100.0,
                    c.cxPx960PerD, c.cyPx720PerD,
                    c.maxResidualPx960,
                ),
            )
            append(pdafLine)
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
            focusDistanceMap = focusDistanceMap,
        )
    }

    /** Returns a copy with an updated Dual-Pixel PDAF focus-distance map while preserving all K(D) anchors. */
    fun withFocusDistanceMap(map: FocusDistanceMap?): FocusIntrinsicsModel = FocusIntrinsicsModel(
        refDiopters = refDiopters,
        focalLengthMm = focalLengthMm,
        anchors = anchors,
        factoryInfinityFx960 = factoryInfinityFx960,
        factoryInfinityFy960 = factoryInfinityFy960,
        focusDistanceMap = map,
    )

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
        focusDistanceMap?.let { m ->
            put("focus_distance_map", m.toJson())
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
        private const val MAX_CENTER_RESIDUAL_PX_960 = 8.5
        private const val MAX_SHIFT_PX_960 = 24.0

        // Dual-Pixel PDAF focus-distance calibration bounds (`D_cmd = gain * (1 / Z_true) + offsetD`).
        private const val PDAF_MIN_SAMPLES = 12
        private const val PDAF_MIN_BINS = 3
        private const val PDAF_BIN_STEP_D = 0.25
        private const val PDAF_MIN_SPAN_D = 0.90
        private const val PDAF_MIN_GAIN = 0.65
        private const val PDAF_MAX_GAIN = 1.45
        private const val PDAF_MIN_OFFSET_D = -1.50
        private const val PDAF_MAX_OFFSET_D = 2.00
        private const val PDAF_MAX_MAD_D = 0.28
        private const val PDAF_HUBER_DELTA_D = 0.12

        /**
         * Fits a robust `Z_true -> D_cmd` mapping from settled Dual-Pixel PDAF observations using
         * 0.25 D distance-zone medians + Huber IRLS linear regression so uneven dwell times or
         * brief PDAF hunt frames never skew the fitted VCM gain/offset.
         */
        fun fitFocusDistanceMap(samples: List<FocusDistanceSample>): Pair<FocusDistanceMap?, String> {
            val valid = samples.filter {
                it.trueDistanceM.isFinite() && it.trueDistanceM in 0.11..1.20 &&
                    it.pdafFocusDiopters.isFinite() && it.pdafFocusDiopters in 0.20..12.0 &&
                    it.weight.isFinite() && it.weight > 0.0
            }
            if (valid.size < PDAF_MIN_SAMPLES) {
                return null to "need at least $PDAF_MIN_SAMPLES settled PDAF frames (have ${valid.size})"
            }

            // Group by 0.25 D true optical-diopter zone and take per-zone medians.
            val byBin = LinkedHashMap<Int, ArrayList<Pair<Double, Double>>>()
            for (s in valid) {
                val dTrue = 1.0 / s.trueDistanceM
                val b = kotlin.math.floor(dTrue / PDAF_BIN_STEP_D).toInt()
                byBin.getOrPut(b) { ArrayList() }.add(dTrue to s.pdafFocusDiopters)
            }
            if (byBin.size < PDAF_MIN_BINS) {
                return null to "need at least $PDAF_MIN_BINS distance zones (have ${byBin.size}) — move steadily between ~20 cm and ~55 cm"
            }

            val xs = DoubleArray(byBin.size)
            val ys = DoubleArray(byBin.size)
            val ws = DoubleArray(byBin.size)
            var idx = 0
            for (list in byBin.values) {
                val ds = DoubleArray(list.size) { list[it].first }.apply { sort() }
                val ps = DoubleArray(list.size) { list[it].second }.apply { sort() }
                xs[idx] = medianSorted(ds)
                ys[idx] = medianSorted(ps)
                ws[idx] = min(3.0, kotlin.math.sqrt(list.size.toDouble()))
                idx++
            }
            val dMin = xs.minOrNull() ?: 0.0
            val dMax = xs.maxOrNull() ?: 0.0
            val span = dMax - dMin
            if (span < PDAF_MIN_SPAN_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "distance span %.2f D is narrower than %.1f D — cover both near (~20 cm) and far (~50 cm)",
                    span, PDAF_MIN_SPAN_D,
                )
            }

            val (slope, intercept) = fitHuberLine(xs, ys, ws, delta = PDAF_HUBER_DELTA_D, iters = 10)
                ?: return null to "degenerate distance spacing"
            if (!slope.isFinite() || !intercept.isFinite()) {
                return null to "non-finite PDAF focus fit"
            }
            if (slope !in PDAF_MIN_GAIN..PDAF_MAX_GAIN) {
                return null to String.format(
                    java.util.Locale.US,
                    "implausible VCM focus gain %.2f (expected %.2f..%.2f)",
                    slope, PDAF_MIN_GAIN, PDAF_MAX_GAIN,
                )
            }
            if (intercept !in PDAF_MIN_OFFSET_D..PDAF_MAX_OFFSET_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "implausible VCM focus offset %+.2f D (expected %+.1f..%+.1f D)",
                    intercept, PDAF_MIN_OFFSET_D, PDAF_MAX_OFFSET_D,
                )
            }

            val rawAbsErrs = DoubleArray(valid.size) { i ->
                val dTrue = 1.0 / valid[i].trueDistanceM
                abs(valid[i].pdafFocusDiopters - (slope * dTrue + intercept))
            }.apply { sort() }
            val madD = medianSorted(rawAbsErrs)
            var maxBinErr = 0.0
            for (i in xs.indices) {
                val e = abs(ys[i] - (slope * xs[i] + intercept))
                if (e > maxBinErr) maxBinErr = e
            }
            if (madD > PDAF_MAX_MAD_D) {
                return null to String.format(
                    java.util.Locale.US,
                    "noisy PDAF focus readings (MAD %.2f D > %.2f D) — pause briefly at each distance for crisp AF lock",
                    madD, PDAF_MAX_MAD_D,
                )
            }

            return FocusDistanceMap(
                gain = slope,
                offsetD = intercept,
                dTrueMin = dMin,
                dTrueMax = dMax,
                sampleCount = valid.size,
                binCount = byBin.size,
                madD = madD,
                maxErrD = maxBinErr,
                source = "pdaf_charuco",
            ) to ""
        }

        private fun medianSorted(sorted: DoubleArray): Double {
            val n = sorted.size
            if (n == 0) return Double.NaN
            return if (n % 2 == 1) sorted[n / 2] else 0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
        }

        /**
         * Robust Huber IRLS linear regression `y ≈ slope * x + intercept` (returns `slope to intercept`).
         * With `n == 2`, reduces cleanly to the exact 2-point line.
         */
        private fun fitHuberLine(
            xs: DoubleArray,
            ys: DoubleArray,
            baseWeights: DoubleArray,
            delta: Double,
            iters: Int = 8,
        ): Pair<Double, Double>? {
            val n = xs.size
            if (n < 2 || ys.size != n || baseWeights.size != n) return null
            val w = DoubleArray(n) { baseWeights[it].coerceAtLeast(1e-6) }
            var slope = 0.0
            var intercept = 0.0
            val loops = if (n <= 2) 1 else iters.coerceAtLeast(1)
            for (iter in 0 until loops) {
                var sw = 0.0
                var sx = 0.0
                var sy = 0.0
                for (i in 0 until n) {
                    val wi = w[i]
                    sw += wi
                    sx += wi * xs[i]
                    sy += wi * ys[i]
                }
                if (sw <= 1e-12) return null
                val xMean = sx / sw
                val yMean = sy / sw
                var sxx = 0.0
                var sxy = 0.0
                for (i in 0 until n) {
                    val wi = w[i]
                    val dx = xs[i] - xMean
                    sxx += wi * dx * dx
                    sxy += wi * dx * (ys[i] - yMean)
                }
                if (sxx <= 1e-12) return null
                slope = sxy / sxx
                intercept = yMean - slope * xMean
                if (iter + 1 < loops) {
                    for (i in 0 until n) {
                        val r = abs(ys[i] - (slope * xs[i] + intercept))
                        val huber = if (r <= delta) 1.0 else (delta / r)
                        w[i] = baseWeights[i].coerceAtLeast(1e-6) * huber
                    }
                }
            }
            return slope to intercept
        }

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

        private fun evalCurveAt960(d: Double, c: FittedCurve): DoubleArray {
            val slopeFx = c.fxFracPerD * c.fxAtMean
            val slopeFy = c.fyFracPerD * c.fyAtMean
            val ddMean = d - c.dMean
            // Evaluate (fx, fy) from the smooth Huber-weighted linear fit (physical VCM focal
            // breathing is linear in diopters, whereas raw ChArUco knots carry ±1% depth-coupling noise).
            val fx = (c.fxAtMean + slopeFx * ddMean).coerceAtLeast(100.0)
            val fy = (c.fyAtMean + slopeFy * ddMean).coerceAtLeast(100.0)
            // Evaluate (cx, cy) from the smooth Huber-weighted linear fit clamped strictly to the
            // calibrated [dMin, dMax] range: eliminates per-stop ChArUco principal-point zig-zag
            // and far-stop outliers while preventing uncalibrated extrapolation outside VCM stops.
            val ddCenter = d.coerceIn(c.dMin, c.dMax) - c.dMean
            val cx = c.cxAtMean + c.cxPx960PerD * ddCenter
            val cy = c.cyAtMean + c.cyPx720PerD * ddCenter
            return doubleArrayOf(fx, fy, cx, cy)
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
            var loadedDistMap: FocusDistanceMap? = null
            if (curveFile.isFile && curveFile.length() > 20L) {
                val parsed = runCatching { fromJson(JSONObject(curveFile.readText()), focalLengthMm) }.getOrNull()
                if (parsed != null) {
                    loadedDistMap = parsed.focusDistanceMap
                    if (parsed.hasEmpiricalCurve) {
                        // Always honor a valid saved multi-stop focus curve: correctionAt() evaluates
                        // relative breathing & smooth VCM rail deltas anchored strictly at refD
                        // (exact identity at live_intrinsics.json's focus_diopters).
                        val refD = baseAnchor?.focusDiopters ?: parsed.refDiopters
                        return FocusIntrinsicsModel(refD, focalLengthMm, parsed.anchors, facFx960, facFy960, loadedDistMap)
                    }
                }
            }
            val refD = baseAnchor?.focusDiopters ?: Double.NaN
            val initialAnchors = if (baseAnchor != null) listOf(baseAnchor.normalized()) else emptyList()
            return FocusIntrinsicsModel(refD, focalLengthMm, initialAnchors, facFx960, facFy960, loadedDistMap)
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
            val distMap = FocusDistanceMap.fromJson(o.optJSONObject("focus_distance_map"))
            return FocusIntrinsicsModel(
                refDiopters = refD,
                focalLengthMm = fl,
                anchors = anchors.sortedBy { it.focusDiopters },
                focusDistanceMap = distMap,
            )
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

            // Robust Huber IRLS linear regression in diopters (inverse-variance base weight from
            // reprojection RMS, floored at 0.30 px so small far boards with low subpixel RMS do
            // not dominate high-leverage endpoints; Huber downweights outlier stops cleanly).
            val n = norm.size
            val ds = DoubleArray(n) { norm[it].focusDiopters }
            val fxs = DoubleArray(n) { norm[it].fx }
            val fys = DoubleArray(n) { norm[it].fy }
            val cxs = DoubleArray(n) { norm[it].cx }
            val cys = DoubleArray(n) { norm[it].cy }
            val baseW = DoubleArray(n) { i ->
                val effRms = max(0.30, norm[i].rmsPx)
                1.0 / (effRms * effRms)
            }
            var sw = 0.0
            var sd = 0.0
            for (i in 0 until n) {
                sw += baseW[i]
                sd += baseW[i] * ds[i]
            }
            if (sw <= 1e-9) return null to "zero calibration weight"
            val dMean = sd / sw

            val fxFit = fitHuberLine(ds, fxs, baseW, delta = 4.0, iters = 8)
                ?: return null to "degenerate diopter spacing"
            val fyFit = fitHuberLine(ds, fys, baseW, delta = 4.0, iters = 8)
                ?: return null to "degenerate diopter spacing"
            val cxFit = fitHuberLine(ds, cxs, baseW, delta = 1.5, iters = 8)
                ?: return null to "degenerate diopter spacing"
            val cyFit = fitHuberLine(ds, cys, baseW, delta = 1.5, iters = 8)
                ?: return null to "degenerate diopter spacing"

            val slopeFx = fxFit.first
            val slopeFy = fyFit.first
            val slopeCx = cxFit.first
            val slopeCy = cyFit.first
            val fxMean = fxFit.second + slopeFx * dMean
            val fyMean = fyFit.second + slopeFy * dMean
            val cxMean = cxFit.second + slopeCx * dMean
            val cyMean = cyFit.second + slopeCy * dMean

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
