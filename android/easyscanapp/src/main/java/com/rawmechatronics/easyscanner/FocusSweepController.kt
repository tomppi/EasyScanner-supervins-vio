package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Laser-Coupled Multi-Depth Focus Sweep & Optical DOF Sharpness Gate.
 *
 * Strictly coupled to the **actual live depths detected along the laser line**:
 * 1. Bins all detected `LASER_CAM` depths (within the user's `[nearCm .. farCm]` range) into
 *    `0.25 D` optical depth buckets with a short `1.2 s` memory so a secondary depth doesn't drop
 *    out while the lens visits another depth.
 * 2. **No laser detected** (`0` active depths): stays completely idle (`sweeping = false`,
 *    `targetDiopters = NaN`) — never pumps the lens when the laser is off.
 * 3. **Single depth on the laser line** (spread `< 0.35 D`, e.g. one flat surface at `23 cm`):
 *    does NOT sweep — holds steady Live Laser AF right at that depth and passes 100% of points.
 * 4. **Multiple depths on the laser line** (spread `>= 0.35 D`, e.g. `20 cm` + `25 cm` + `32 cm`):
 *    sweeps `LENS_FOCUS_DISTANCE` **only across those exact detected depths** `[farDetectedD ↔ nearDetectedD]`
 *    at the user's `sweepRateDps` speed, and filters each frame through [filterSharpLaserPointsMm]
 *    (`±0.45 D` around actual physical lens focus) so every depth is captured at sharp focus.
 */
class FocusSweepController {

    data class State(
        val enabled: Boolean,
        /** True ONLY when multiple distinct depths are actively detected on the laser line. */
        val sweeping: Boolean,
        /** Number of distinct `0.25 D` depth buckets currently active on the laser line. */
        val detectedDepthBins: Int,
        /** Commanded focus for the next Camera2 frame (diopters), or `NaN` when no laser is present. */
        val targetDiopters: Float,
        /** Actual physical lens focus distance used for the optical DOF sharpness slice (diopters). */
        val activeFocusDiopters: Float,
        /** Far bound of the active laser depths in diopters. */
        val farDiopters: Float,
        /** Near bound of the active laser depths in diopters. */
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

    /** User-adjustable minimum allowed depth for laser depth detection (`10..80 cm`). */
    @Volatile
    var nearCm: Int = DEFAULT_NEAR_CM

    /** User-adjustable maximum allowed depth for laser depth detection (`15..150 cm`). */
    @Volatile
    var farCm: Int = DEFAULT_FAR_CM

    /** Half-width of the sharp optical DOF slice around active focus (diopters). */
    @Volatile
    var dofHalfBandD: Double = DEFAULT_DOF_HALF_BAND_D

    /** Focus sweep speed in diopters per second (`0.5..8.0 D/s`, default `3.0 D/s`). */
    @Volatile
    var sweepRateDps: Double = DEFAULT_SWEEP_RATE_DPS

    @Volatile
    var latest: State = State(false, false, 0, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
        private set

    // 48 optical depth buckets from 0.50 D (200 cm) to 12.50 D (8 cm) at 0.25 D spacing.
    private val binCounts = IntArray(NUM_BINS)
    private val binLastSeenNs = LongArray(NUM_BINS) { -1L }
    private var sweepingActive: Boolean = false
    private var phase: Double = 0.0 // 0..2 triangle wave (0->1 far->near, 1->2 near->far)
    private var lastUpdateNs: Long = -1L
    private var lastCommandedD: Double = Double.NaN
    private var prevCommandedD: Double = Double.NaN

    fun reset() {
        binCounts.fill(0)
        binLastSeenNs.fill(-1L)
        sweepingActive = false
        phase = 0.0
        lastUpdateNs = -1L
        lastCommandedD = Double.NaN
        prevCommandedD = Double.NaN
        latest = State(enabled, false, 0, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
    }

    /**
     * Detects all distinct depths currently on the laser line and advances focus accordingly:
     * - 0 laser depths -> idle (`targetDiopters = NaN`, zero lens movement).
     * - 1 laser depth  -> holds steady Live Laser AF at that depth (`sweeping = false`).
     * - 2+ laser depths spanning `>= 0.35 D` -> sweeps strictly through `[farDetectedD ↔ nearDetectedD]`.
     */
    fun update(
        nowNs: Long,
        laserCamMm: FloatArray?,
        laserCount: Int,
        maxDiopters: Float = 10.0f,
        actualLensDiopters: Float = Float.NaN,
    ): State {
        if (!enabled) {
            val off = State(false, false, 0, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
            latest = off
            return off
        }

        val maxD = maxDiopters.toDouble().coerceIn(2.0, 12.5)
        val effNearCm = nearCm.coerceIn(MIN_SWEEP_CM, 80)
        val effFarCm = farCm.coerceIn(effNearCm + 4, MAX_SWEEP_CM)
        val minZMm = max(effNearCm * 10.0, 1000.0 / maxD)
        val maxZMm = effFarCm * 10.0

        val dtSec = if (lastUpdateNs > 0L && nowNs > lastUpdateNs) {
            ((nowNs - lastUpdateNs) * 1e-9).coerceIn(0.001, 0.25)
        } else {
            1.0 / 30.0
        }
        lastUpdateNs = nowNs

        // 1. Bin every detected 3D point on the laser line into 0.25 D optical depth buckets.
        binCounts.fill(0)
        var sumD = 0.0
        var sumN = 0
        if (laserCamMm != null && laserCount > 0 && laserCamMm.size >= laserCount * 3) {
            for (i in 0 until laserCount) {
                val zMm = laserCamMm[i * 3 + 2].toDouble()
                if (!zMm.isFinite() || zMm < minZMm || zMm > maxZMm) continue
                val d = (1000.0 / zMm).coerceIn(BIN_MIN_D, maxD)
                val idx = ((d - BIN_MIN_D) / BIN_STEP_D).toInt().coerceIn(0, NUM_BINS - 1)
                binCounts[idx]++
                sumD += d
                sumN++
            }
            for (b in 0 until NUM_BINS) {
                if (binCounts[b] >= MIN_POINTS_PER_BIN) {
                    binLastSeenNs[b] = nowNs
                }
            }
            // If points are spread thinly across adjacent bins (< MIN_POINTS_PER_BIN each) but we
            // clearly have a live laser (>= 4 pts), mark the mean bin so single-depth AF still tracks.
            if (sumN >= 4) {
                val meanD = (sumD / sumN).coerceIn(BIN_MIN_D, maxD)
                val meanIdx = ((meanD - BIN_MIN_D) / BIN_STEP_D).toInt().coerceIn(0, NUM_BINS - 1)
                binLastSeenNs[meanIdx] = nowNs
            }
        }

        // 2. Collect all laser depth bins seen within the 1.2 s memory window.
        var loBin = -1
        var hiBin = -1
        var activeBins = 0
        for (b in 0 until NUM_BINS) {
            val ts = binLastSeenNs[b]
            if (ts > 0L && (nowNs - ts) in 0L..DEPTH_MEMORY_NS) {
                if (loBin < 0) loBin = b
                hiBin = b
                activeBins++
            }
        }

        // Case A: No laser depths detected -> completely idle (zero focus pumping!).
        if (activeBins == 0 || loBin < 0 || hiBin < 0) {
            sweepingActive = false
            lastCommandedD = Double.NaN
            prevCommandedD = Double.NaN
            val idle = State(true, false, 0, Float.NaN, actualLensDiopters, Float.NaN, Float.NaN, 0.5f)
            latest = idle
            return idle
        }

        val detFarD = (BIN_MIN_D + (loBin + 0.5) * BIN_STEP_D).coerceIn(BIN_MIN_D, maxD)
        val detNearD = (BIN_MIN_D + (hiBin + 0.5) * BIN_STEP_D).coerceIn(detFarD, maxD)
        val spanD = detNearD - detFarD

        // Case B vs C: Sweep ONLY when multiple distinct depths exist on the laser line!
        sweepingActive = if (sweepingActive) {
            spanD >= SWEEP_STOP_SPAN_D
        } else {
            spanD >= SWEEP_TRIGGER_SPAN_D
        }

        val sweepLoD = (detFarD - SWEEP_END_PAD_D).coerceIn(BIN_MIN_D, maxD)
        val sweepHiD = (detNearD + SWEEP_END_PAD_D).coerceIn(sweepLoD, maxD)
        val effSpanD = (sweepHiD - sweepLoD).coerceAtLeast(0.05)

        val sweepFrac: Double
        val targetD: Double
        if (sweepingActive) {
            val rate = sweepRateDps.coerceIn(0.5, 12.0)
            phase = (phase + (rate / effSpanD) * dtSec) % 2.0
            sweepFrac = if (phase <= 1.0) phase else 2.0 - phase
            targetD = (sweepLoD + sweepFrac * effSpanD).coerceIn(BIN_MIN_D, maxD)
        } else {
            // Single depth on the laser line -> park steadily at exact laser depth (no pumping!).
            sweepFrac = 0.5
            targetD = (if (sumN >= 4) sumD / sumN else 0.5 * (detFarD + detNearD)).coerceIn(BIN_MIN_D, maxD)
        }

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
            detectedDepthBins = activeBins,
            targetDiopters = targetD.toFloat(),
            activeFocusDiopters = activeFocusD.toFloat(),
            farDiopters = detFarD.toFloat(),
            nearDiopters = detNearD.toFloat(),
            sweepFrac = sweepFrac.toFloat(),
        )
        latest = st
        return st
    }

    /**
     * When actively sweeping across multiple detected laser depths, keeps only laser points whose
     * 3D depth falls inside the sharp optical Depth-of-Field slice (`±0.45 D`) around the frame's
     * actual physical lens focus distance.
     *
     * Returns `-1` (pass-through) whenever not sweeping (e.g. single-depth surface or disabled).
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
        const val BIN_MIN_D = 0.50
        const val BIN_STEP_D = 0.25
        const val NUM_BINS = 48 // 0.50 D .. 12.50 D
        const val MIN_POINTS_PER_BIN = 3
        const val DEPTH_MEMORY_NS = 1_200_000_000L // 1.2 s per-depth retention across a sweep cycle
        const val SWEEP_TRIGGER_SPAN_D = 0.35
        const val SWEEP_STOP_SPAN_D = 0.22
        const val SWEEP_END_PAD_D = 0.08
        const val DEFAULT_DOF_HALF_BAND_D = 0.45
        const val DEFAULT_SWEEP_RATE_DPS = 3.0

        /**
         * Thin-lens focus-breathing focal-length scale factor:
         * `v(d) / v(d0) = (1 + f * d) / (1 + f * d0)`.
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
