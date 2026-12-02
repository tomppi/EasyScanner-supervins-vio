package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Raster-style VCM Focus Sweep & Optical Depth-of-Field Sharpness Gate.
 *
 * When a scene spans multiple depths that cannot fit inside a single close-up focal plane (for
 * example an object at 20 cm and another surface at 25 cm, where autofocus disagrees or blurs one
 * depth), this controller smoothly oscillates the Wide camera's physical focus (`LENS_FOCUS_DISTANCE`)
 * back and forth across the detected `[farD, nearD]` diopter span like a scanning beam on a CRT.
 *
 * On each frame, [filterSharpLaserPointsMm] keeps only laser points whose 3D depth falls inside
 * the sharp optical depth-of-field slice around the frame's actual lens focus distance, so every
 * recorded point across all depths is captured at peak sharpness.
 */
class FocusSweepController {

    data class State(
        val enabled: Boolean,
        /** True when multi-depth spread exceeds the trigger threshold and the lens is actively sweeping. */
        val sweeping: Boolean,
        /** Commanded target focus distance for the next Camera2 frame (diopters). */
        val targetDiopters: Float,
        /** Actual physical lens focus distance used for the DOF sharpness slice (diopters). */
        val activeFocusDiopters: Float,
        /** Far bound of the sweep in diopters (smaller diopter = farther distance). */
        val farDiopters: Float,
        /** Near bound of the sweep in diopters (larger diopter = closer distance). */
        val nearDiopters: Float,
        /** Normalized sweep position `0.0` (far) .. `1.0` (near) for UI visualization. */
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

    /** Half-width of the sharp optical DOF slice around active focus (diopters). */
    @Volatile
    var dofHalfBandD: Double = DEFAULT_DOF_HALF_BAND_D

    /** Focus sweep speed in diopters per second (~2.6 D/s = ~0.38 s for a 20↔25 cm sweep). */
    @Volatile
    var sweepRateDps: Double = DEFAULT_SWEEP_RATE_DPS

    @Volatile
    var latest: State = State(false, false, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
        private set

    private var envNearD: Double = Double.NaN
    private var envFarD: Double = Double.NaN
    private var sweepingActive: Boolean = false
    private var phase: Double = 0.0 // 0..2 triangle wave (0->1 far->near, 1->2 near->far)
    private var lastUpdateNs: Long = -1L
    private var lastCommandedD: Double = Double.NaN
    private var prevCommandedD: Double = Double.NaN
    private var zScratch = DoubleArray(512)

    fun reset() {
        envNearD = Double.NaN
        envFarD = Double.NaN
        sweepingActive = false
        phase = 0.0
        lastUpdateNs = -1L
        lastCommandedD = Double.NaN
        prevCommandedD = Double.NaN
        latest = State(enabled, false, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
    }

    /**
     * Advances the focus-sweep controller for the current frame.
     *
     * @param nowNs Monotonic frame timestamp in nanoseconds.
     * @param laserCamMm Pre-DOF-filtered `LASER_CAM` points `[x, y, z, ...]` in mm (box-cropped if locked).
     * @param laserCount Number of 3D points in [laserCamMm].
     * @param boxNearFarM Optional camera-space `(zNearM, zFarM)` depth span of the locked 3D Scan Box.
     * @param maxDiopters Hardware minimum-focus limit of the Wide lens in diopters (e.g. `10.0f`).
     * @param actualLensDiopters Reported `CaptureResult.LENS_FOCUS_DISTANCE` (diopters), or `NaN`.
     */
    fun update(
        nowNs: Long,
        laserCamMm: FloatArray?,
        laserCount: Int,
        boxNearFarM: Pair<Double, Double>?,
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

        // 1. Measure live laser depth spread [p05, p95] in diopters.
        var obsNearD = Double.NaN
        var obsFarD = Double.NaN
        if (laserCamMm != null && laserCount >= 6 && laserCamMm.size >= laserCount * 3) {
            val step = max(1, laserCount / zScratch.size)
            var n = 0
            var i = 0
            while (i < laserCount && n < zScratch.size) {
                val zMm = laserCamMm[i * 3 + 2].toDouble()
                if (zMm.isFinite() && zMm in 80.0..1500.0) {
                    zScratch[n++] = zMm
                }
                i += step
            }
            if (n >= 6) {
                zScratch.sort(0, n)
                val zNearMm = zScratch[((n - 1) * 0.05).toInt()]
                val zFarMm = zScratch[((n - 1) * 0.95).toInt()]
                obsNearD = (1000.0 / zNearMm).coerceIn(MIN_SWEEP_D, maxD)
                obsFarD = (1000.0 / zFarMm).coerceIn(MIN_SWEEP_D, maxD)
            }
        }

        // 2. If a 3D Scan Box is locked, compute its camera-space diopter span as a hard outer
        //    guide (and fallback when laser is temporarily occluded).
        var boxNearD = Double.NaN
        var boxFarD = Double.NaN
        if (boxNearFarM != null && boxNearFarM.first.isFinite() && boxNearFarM.second.isFinite() &&
            boxNearFarM.first >= 0.08 && boxNearFarM.second >= boxNearFarM.first
        ) {
            boxNearD = (1.0 / boxNearFarM.first).coerceIn(MIN_SWEEP_D, maxD)
            boxFarD = (1.0 / boxNearFarM.second).coerceIn(MIN_SWEEP_D, maxD)
        }

        // Choose target bounds: prefer live laser observations (bounded by box if present),
        // falling back to the 3D Scan Box bounds directly.
        val rawNearD: Double
        val rawFarD: Double
        if (obsNearD.isFinite() && obsFarD.isFinite()) {
            if (boxNearD.isFinite() && boxFarD.isFinite()) {
                // Combine observed laser span with the 3D box span so both near & far parts
                // inside the box are always swept even when one part is momentarily defocused.
                rawNearD = max(obsNearD, boxNearD).coerceIn(MIN_SWEEP_D, maxD)
                rawFarD = min(obsFarD, boxFarD).coerceIn(MIN_SWEEP_D, rawNearD)
            } else {
                rawNearD = obsNearD
                rawFarD = obsFarD
            }
        } else if (boxNearD.isFinite() && boxFarD.isFinite()) {
            rawNearD = boxNearD
            rawFarD = boxFarD
        } else {
            rawNearD = Double.NaN
            rawFarD = Double.NaN
        }

        // Fast-attack / gentle-decay envelope so two depths (e.g. 20 cm & 25 cm) stay remembered
        // across the full sweep cycle instead of collapsing onto whichever depth is in focus right now.
        if (rawNearD.isFinite() && rawFarD.isFinite()) {
            val attack = 0.45
            val decay = (dtSec / 2.2).coerceIn(0.01, 0.15)
            envNearD = if (!envNearD.isFinite()) {
                rawNearD
            } else if (rawNearD >= envNearD) {
                envNearD + (rawNearD - envNearD) * attack
            } else {
                envNearD + (rawNearD - envNearD) * decay
            }
            envFarD = if (!envFarD.isFinite()) {
                rawFarD
            } else if (rawFarD <= envFarD) {
                envFarD + (rawFarD - envFarD) * attack
            } else {
                envFarD + (rawFarD - envFarD) * decay
            }
            if (envFarD > envNearD) {
                val mid = 0.5 * (envFarD + envNearD)
                envFarD = mid
                envNearD = mid
            }
        }

        if (!envNearD.isFinite() || !envFarD.isFinite()) {
            val idle = State(true, false, Float.NaN, actualLensDiopters, Float.NaN, Float.NaN, 0.5f)
            latest = idle
            return idle
        }

        // Hysteresis on disagreement trigger: start sweeping when spread >= 0.40 D
        // (e.g., 20 cm vs 22 cm, or 20 cm vs 25 cm = 1.0 D), park calmly when flat (< 0.28 D).
        val spanD = envNearD - envFarD
        sweepingActive = if (sweepingActive) {
            spanD >= SWEEP_STOP_SPAN_D
        } else {
            spanD >= SWEEP_TRIGGER_SPAN_D
        }

        val sweepLoD = (envFarD - SWEEP_END_PAD_D).coerceIn(MIN_SWEEP_D, maxD)
        val sweepHiD = (envNearD + SWEEP_END_PAD_D).coerceIn(sweepLoD, maxD)
        val effSpanD = (sweepHiD - sweepLoD).coerceAtLeast(0.05)

        val sweepFrac: Double
        val targetD: Double
        if (sweepingActive) {
            phase = (phase + (sweepRateDps / effSpanD) * dtSec) % 2.0
            sweepFrac = if (phase <= 1.0) phase else 2.0 - phase
            targetD = (sweepLoD + sweepFrac * effSpanD).coerceIn(MIN_SWEEP_D, maxD)
        } else {
            sweepFrac = 0.5
            targetD = (0.5 * (envFarD + envNearD)).coerceIn(MIN_SWEEP_D, maxD)
        }

        // Determine the true lens focus distance for this frame's optical sharpness slice:
        // prefer reported CaptureResult.LENS_FOCUS_DISTANCE when sane, else 1-frame-lagged command.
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
            sweeping = sweepingActive,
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
     * Keeps only laser points whose 3D depth falls inside the sharp optical Depth-of-Field slice
     * around the current frame's [State.activeFocusDiopters].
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
        val tolD = dofHalfBandD.coerceIn(0.25, 2.0)
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val zMm = srcMm[b + 2].toDouble()
            if (!zMm.isFinite() || zMm < 70.0 || zMm > 2000.0) continue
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
        const val MIN_SWEEP_D = 0.5
        const val SWEEP_TRIGGER_SPAN_D = 0.40
        const val SWEEP_STOP_SPAN_D = 0.28
        const val SWEEP_END_PAD_D = 0.12
        const val DEFAULT_DOF_HALF_BAND_D = 0.60
        const val DEFAULT_SWEEP_RATE_DPS = 2.6
    }
}
