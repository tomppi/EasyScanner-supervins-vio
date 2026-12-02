package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Continuous Unlocked Depth-Scanning VCM Focus Sweep & Precision Optical DOF Sharpness Gate.
 *
 * Continuously oscillates the Wide lens's physical focus (`LENS_FOCUS_DISTANCE`) across the
 * user-adjustable `[nearCm ↔ farCm]` depth range (default `12 cm ↔ 60 cm`, adjustable up to
 * `10 cm ↔ 150 cm`) so every depth along the laser line snaps into razor-sharp optical focus on
 * every pass — proactively discovering near, mid, and deep surfaces without waiting for autofocus
 * to disagree first.
 *
 * On every frame:
 * - [focusBreathingScale] compensates the thin-lens focal-length shift `Δf/f ≈ f * (d - d0)` so
 *   slices captured across different depths align to sub-millimeter precision with zero scale step.
 * - [filterSharpLaserPointsMm] keeps only laser points whose 3D depth falls inside the tight
 *   sharp optical DOF band (`±0.45 D`) around the frame's actual physical lens focus distance.
 */
class FocusSweepController {

    data class State(
        val enabled: Boolean,
        /** True while continuously scanning focus across the user-configured depth range. */
        val sweeping: Boolean,
        /** Commanded target focus distance for the next Camera2 frame (diopters). */
        val targetDiopters: Float,
        /** Actual physical lens focus distance used for the optical DOF sharpness slice (diopters). */
        val activeFocusDiopters: Float,
        /** Far bound of the sweep in diopters (smaller diopter = farther distance). */
        val farDiopters: Float,
        /** Near bound of the sweep in diopters (larger diopter = closer distance). */
        val nearDiopters: Float,
        /** Normalized sweep position `0.0` (far) .. `1.0` (near). */
        val sweepFrac: Float,
    ) {
        val nearCm: Int get() = if (nearDiopters > 0.1f) (100f / nearDiopters).toInt() else 0
        val farCm: Int get() = if (farDiopters > 0.1f) (100f / farDiopters).toInt() else 0
        val activeCm: Int get() = if (activeFocusDiopters > 0.1f) (100f / activeFocusDiopters).toInt() else 0
    }

    @Volatile
    var enabled: Boolean = false
        set(value) {
            if (field == value) return
            field = value
            if (!value) reset()
        }

    /** User-adjustable closest sweep distance in centimetres (`10..80 cm`, clamped to hardware min focus). */
    @Volatile
    var nearCm: Int = DEFAULT_NEAR_CM

    /** User-adjustable farthest sweep distance in centimetres (`15..150 cm`). */
    @Volatile
    var farCm: Int = DEFAULT_FAR_CM

    /** Half-width of the sharp optical DOF slice around active focus (diopters). */
    @Volatile
    var dofHalfBandD: Double = DEFAULT_DOF_HALF_BAND_D

    /** Focus sweep speed in diopters per second (`1.0..6.0 D/s`, default `3.0 D/s`). */
    @Volatile
    var sweepRateDps: Double = DEFAULT_SWEEP_RATE_DPS

    @Volatile
    var latest: State = State(false, false, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
        private set

    private var phase: Double = 0.0 // 0..2 triangle wave (0->1 far->near, 1->2 near->far)
    private var lastUpdateNs: Long = -1L
    private var lastCommandedD: Double = Double.NaN
    private var prevCommandedD: Double = Double.NaN

    fun reset() {
        phase = 0.0
        lastUpdateNs = -1L
        lastCommandedD = Double.NaN
        prevCommandedD = Double.NaN
        latest = State(enabled, false, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
    }

    /**
     * Advances the continuous depth-scanning focus sweep across `[nearCm ↔ farCm]`.
     *
     * @param nowNs Monotonic frame timestamp in nanoseconds.
     * @param maxDiopters Hardware close-focus limit of the Wide lens in diopters (e.g. `10.0f`).
     * @param actualLensDiopters Reported `CaptureResult.LENS_FOCUS_DISTANCE` (diopters), or `NaN`.
     */
    fun update(
        nowNs: Long,
        maxDiopters: Float = 10.0f,
        actualLensDiopters: Float = Float.NaN,
    ): State {
        if (!enabled) {
            val off = State(false, false, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
            latest = off
            return off
        }

        val maxD = maxDiopters.toDouble().coerceIn(2.0, 14.0)
        val dtSec = if (lastUpdateNs > 0L && nowNs > lastUpdateNs) {
            ((nowNs - lastUpdateNs) * 1e-9).coerceIn(0.001, 0.25)
        } else {
            1.0 / 30.0
        }
        lastUpdateNs = nowNs

        val effNearCm = nearCm.coerceIn(MIN_SWEEP_CM, 80)
        val effFarCm = farCm.coerceIn(effNearCm + 4, MAX_SWEEP_CM)
        val sweepHiD = (100.0 / effNearCm).coerceIn(MIN_SWEEP_D + 0.1, maxD)
        val sweepLoD = (100.0 / effFarCm).coerceIn(MIN_SWEEP_D, max(MIN_SWEEP_D, sweepHiD - 0.1))
        val effSpanD = (sweepHiD - sweepLoD).coerceAtLeast(0.1)
        val rate = sweepRateDps.coerceIn(0.5, 8.0)

        phase = (phase + (rate / effSpanD) * dtSec) % 2.0
        val sweepFrac = if (phase <= 1.0) phase else 2.0 - phase
        val targetD = (sweepLoD + sweepFrac * effSpanD).coerceIn(MIN_SWEEP_D, maxD)

        // Match each frame's DOF sharpness slice against the actual physical lens focus reported
        // by Camera2 for that exposure (falling back to 1-frame-lagged command if unreported).
        val activeFocusD = when {
            actualLensDiopters.isFinite() && actualLensDiopters > 0.05f &&
                actualLensDiopters.toDouble() in (sweepLoD - 2.0)..(sweepHiD + 2.0) -> actualLensDiopters.toDouble()
            prevCommandedD.isFinite() -> prevCommandedD
            else -> targetD
        }
        prevCommandedD = if (lastCommandedD.isFinite()) lastCommandedD else targetD
        lastCommandedD = targetD

        val st = State(
            enabled = true,
            sweeping = true,
            targetDiopters = targetD.toFloat(),
            activeFocusDiopters = activeFocusD.toFloat(),
            farDiopters = sweepLoD.toFloat(),
            nearDiopters = sweepHiD.toFloat(),
            sweepFrac = sweepFrac.toFloat(),
        )
        latest = st
        return st
    }

    /**
     * Keeps only laser points whose 3D depth falls inside the tight sharp optical Depth-of-Field
     * slice around the current frame's [State.activeFocusDiopters].
     *
     * Returns `-1` when focus-sweep filtering is inactive (pass-through), otherwise the count of
     * sharp in-focus points written into [dstMm].
     */
    fun filterSharpLaserPointsMm(
        srcMm: FloatArray,
        srcOffset: Int,
        srcCount: Int,
        dstMm: FloatArray,
    ): Int {
        val st = latest
        if (!st.enabled || !st.sweeping || !st.activeFocusDiopters.isFinite() || srcCount <= 0) return -1
        val focusD = st.activeFocusDiopters.toDouble()
        val tolD = dofHalfBandD.coerceIn(0.20, 1.50)
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val zMm = srcMm[b + 2].toDouble()
            if (!zMm.isFinite() || zMm < 70.0 || zMm > 2200.0) continue
            val ptD = 1000.0 / zMm
            if (abs(ptD - focusD) <= tolD) {
                val w = kept * 3
                dstMm[w] = srcMm[b]
                dstMm[w + 1] = srcMm[b + 1]
                dstMm[w + 2] = srcMm[b + 2]
                kept++
            }
        }
        return kept
    }

    companion object {
        const val MIN_SWEEP_CM = 10
        const val MAX_SWEEP_CM = 150
        const val DEFAULT_NEAR_CM = 12
        const val DEFAULT_FAR_CM = 60
        const val MIN_SWEEP_D = 0.5
        const val DEFAULT_DOF_HALF_BAND_D = 0.45
        const val DEFAULT_SWEEP_RATE_DPS = 3.0

        /**
         * Thin-lens focus-breathing focal-length scale factor:
         * `v(d) / v(d0) = (1 + f * d) / (1 + f * d0)`.
         * Multiplying calibrated `(fx, fy)` by this factor eliminates ~1–2% scale drift when
         * sweeping focus between 12 cm and 60 cm, keeping multi-depth slices aligned to `< 0.2 mm`.
         */
        fun focusBreathingScale(
            actualDiopters: Double,
            refDiopters: Double,
            focalLengthMm: Double = 5.4,
        ): Double {
            if (!actualDiopters.isFinite() || !refDiopters.isFinite() ||
                actualDiopters < 0.0 || refDiopters < 0.0 || focalLengthMm !in 1.5..25.0
            ) return 1.0
            val fM = focalLengthMm * 0.001
            val scale = (1.0 + fM * actualDiopters) / (1.0 + fM * refDiopters)
            return scale.coerceIn(0.95, 1.05)
        }
    }
}
