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
        /** Dynamically adapted optical DOF half-band (diopters) used for sharpness gating on this frame. */
        val activeDofHalfBandD: Float = DEFAULT_DOF_HALF_BAND_D.toFloat(),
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

    /** Half-width of the sharp optical DOF slice around active focus (diopters; dynamically adapted on the fly). */
    @Volatile
    var dofHalfBandD: Double = DEFAULT_DOF_HALF_BAND_D

    /** Camera optical parameters for automatic per-lens DOF calculation (set from CameraInfo). */
    @Volatile var lensFocalLengthMm: Double = 5.4
    @Volatile var lensApertureFNumber: Double = 1.8
    @Volatile var sensorWidthMm: Double = 7.5
    @Volatile var analysisWidthPx: Int = 960

    /** Focus sweep speed in diopters per second (`0.5..12.0 D/s`, default `3.0 D/s`). */
    @Volatile
    var sweepRateDps: Double = DEFAULT_SWEEP_RATE_DPS

    /** Calibrated reference focus (diopters) used for hard VIO-safe focus drift capping (`NaN` = uncapped). */
    @Volatile
    var refFocusDiopters: Double = Double.NaN

    /** Max allowed focus travel `±D` around [refFocusDiopters] when no empirical `K(D)` curve is active. */
    @Volatile
    var maxFocusDriftD: Double = DEFAULT_MAX_FOCUS_DRIFT_D

    /**
     * Empirical calibrated `K(D)` diopter range `(minD, maxD)` from `FocusIntrinsicsModel`.
     * When set, sweep bounds clamp cleanly to `[minD - CALIB_EXTRAP_PAD_D .. maxD + CALIB_EXTRAP_PAD_D]`
     * instead of a symmetric `refFocusDiopters ± maxFocusDriftD` band, so Focus Sweep uses the full
     * calibrated 20–60 cm intrinsics curve without drifting into uncalibrated macro distances.
     */
    @Volatile
    var calibratedRangeDiopters: Pair<Double, Double>? = null

    /** Optional Dual-Pixel PDAF `Z_true -> D_cmd` map so Focus Sweep commands and slices at true sharp focus. */
    @Volatile
    var focusDistanceMap: FocusIntrinsicsModel.FocusDistanceMap? = null

    private fun clampToAllowedBand(diopters: Double, minD: Double, maxD: Double): Double {
        val cal = calibratedRangeDiopters
        if (cal != null && cal.first.isFinite() && cal.second.isFinite() && cal.second >= cal.first) {
            val lo = max(minD, cal.first - CALIB_EXTRAP_PAD_D)
            val hi = min(maxD, cal.second + CALIB_EXTRAP_PAD_D)
            return if (lo <= hi) diopters.coerceIn(lo, hi) else diopters.coerceIn(minD, maxD)
        }
        return clampToVioSafeBand(diopters, refFocusDiopters, maxFocusDriftD, minD, maxD)
    }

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
    private var smoothedDynamicDofD: Double = Double.NaN

    fun configureOptics(
        focalLengthMm: Double,
        apertureFNumber: Double,
        sensorWidthMm: Double,
        analysisWidthPx: Int,
    ) {
        if (focalLengthMm.isFinite() && focalLengthMm in 1.5..25.0) lensFocalLengthMm = focalLengthMm
        if (apertureFNumber.isFinite() && apertureFNumber in 0.7..16.0) lensApertureFNumber = apertureFNumber
        if (sensorWidthMm.isFinite() && sensorWidthMm in 1.5..40.0) this.sensorWidthMm = sensorWidthMm
        if (analysisWidthPx >= 320) this.analysisWidthPx = analysisWidthPx
        smoothedDynamicDofD = Double.NaN
    }

    fun reset() {
        binCounts.fill(0)
        binLastSeenNs.fill(-1L)
        sweepingActive = false
        phase = 0.0
        lastUpdateNs = -1L
        lastCommandedD = Double.NaN
        prevCommandedD = Double.NaN
        smoothedDynamicDofD = Double.NaN
        latest = State(enabled, false, 0, Float.NaN, Float.NaN, Float.NaN, Float.NaN, 0.5f)
    }

    /**
     * Detects all distinct depths currently on the laser line and advances focus accordingly:
     * - 0 laser depths -> idle (`targetDiopters = NaN`, zero lens movement).
     * - 1 laser depth  -> holds steady Live Laser AF at that depth (`sweeping = false`).
     * - 2+ laser depths spanning `>= 0.35 D` -> sweeps strictly through `[farDetectedD ↔ nearDetectedD]`
     *   and dynamically adapts the optical DOF sharpness slice to the camera lens, sweep speed,
     *   hand velocity, and detected depth span.
     */
    fun update(
        nowNs: Long,
        laserCamMm: FloatArray?,
        laserCount: Int,
        maxDiopters: Float = 10.0f,
        actualLensDiopters: Float = Float.NaN,
        handSpeedMps: Double = Double.NaN,
        handOmegaRadps: Double = Double.NaN,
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
                val rawTrueD = 1000.0 / zMm
                val d = (focusDistanceMap?.commandDioptersForTrueD(rawTrueD, maxD) ?: rawTrueD).coerceIn(BIN_MIN_D, maxD)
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

        val detFarD = clampToAllowedBand(
            BIN_MIN_D + (loBin + 0.5) * BIN_STEP_D,
            BIN_MIN_D,
            maxD,
        )
        val detNearD = clampToAllowedBand(
            BIN_MIN_D + (hiBin + 0.5) * BIN_STEP_D,
            detFarD,
            maxD,
        )
        val spanD = detNearD - detFarD

        // Case B vs C: Sweep ONLY when multiple distinct depths exist on the laser line!
        sweepingActive = if (sweepingActive) {
            spanD >= SWEEP_STOP_SPAN_D
        } else {
            spanD >= SWEEP_TRIGGER_SPAN_D
        }

        val sweepLoD = clampToAllowedBand(detFarD - SWEEP_END_PAD_D, BIN_MIN_D, maxD)
        val sweepHiD = clampToAllowedBand(detNearD + SWEEP_END_PAD_D, sweepLoD, maxD)
        val effSpanD = (sweepHiD - sweepLoD).coerceAtLeast(0.05)

        val sweepFrac: Double
        val targetD: Double
        if (sweepingActive) {
            val rate = sweepRateDps.coerceIn(0.5, 12.0)
            phase = (phase + (rate / effSpanD) * dtSec) % 2.0
            sweepFrac = if (phase <= 1.0) phase else 2.0 - phase
            targetD = clampToAllowedBand(sweepLoD + sweepFrac * effSpanD, BIN_MIN_D, maxD)
        } else {
            // Single depth on the laser line -> park steadily at exact laser depth (no pumping!).
            sweepFrac = 0.5
            targetD = clampToAllowedBand(
                if (sumN >= 4) sumD / sumN else 0.5 * (detFarD + detNearD),
                BIN_MIN_D,
                maxD,
            )
        }

        val activeFocusD = when {
            actualLensDiopters.isFinite() && actualLensDiopters > 0.05f &&
                actualLensDiopters.toDouble() in (sweepLoD - 2.0)..(sweepHiD + 2.0) -> actualLensDiopters.toDouble()
            prevCommandedD.isFinite() -> prevCommandedD
            else -> targetD
        }
        prevCommandedD = if (lastCommandedD.isFinite()) lastCommandedD else targetD
        lastCommandedD = targetD

        val opticalBaseD = opticalDofHalfBandD(
            focalLengthMm = lensFocalLengthMm,
            apertureFNumber = lensApertureFNumber,
            sensorWidthMm = sensorWidthMm,
            analysisWidthPx = analysisWidthPx,
        )
        val rawDynamicDofD = computeDynamicDofHalfBandD(
            opticalBaseD = opticalBaseD,
            sweepRateDps = sweepRateDps,
            dtSec = dtSec,
            spanD = spanD,
            handSpeedMps = handSpeedMps,
            handOmegaRadps = handOmegaRadps,
        )
        smoothedDynamicDofD = if (smoothedDynamicDofD.isFinite()) {
            smoothedDynamicDofD * 0.80 + rawDynamicDofD * 0.20
        } else rawDynamicDofD
        dofHalfBandD = smoothedDynamicDofD

        val st = State(
            enabled = true,
            sweeping = sweepingActive,
            detectedDepthBins = activeBins,
            targetDiopters = targetD.toFloat(),
            activeFocusDiopters = activeFocusD.toFloat(),
            farDiopters = detFarD.toFloat(),
            nearDiopters = detNearD.toFloat(),
            sweepFrac = sweepFrac.toFloat(),
            activeDofHalfBandD = smoothedDynamicDofD.toFloat(),
        )
        latest = st
        return st
    }

    /**
     * When actively sweeping across multiple detected laser depths, keeps only laser points whose
     * 3D depth falls inside the dynamically adapted optical Depth-of-Field slice around the frame's
     * timestamp-matched physical lens focus distance.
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
        val focusTrueD = focusDistanceMap?.trueDioptersForCommandD(focusD) ?: focusD
        val tolD = st.activeDofHalfBandD.toDouble().coerceIn(MIN_DOF_HALF_BAND_D, MAX_DOF_HALF_BAND_D)
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val zMm = srcMm[b + 2].toDouble()
            if (!zMm.isFinite() || zMm < 70.0 || zMm > 2200.0) continue
            val ptD = 1000.0 / zMm
            if (abs(ptD - focusTrueD) <= tolD) {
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
        const val MIN_DOF_HALF_BAND_D = 0.22
        const val MAX_DOF_HALF_BAND_D = 0.85
        const val COC_ANALYSIS_PX = 0.85
        const val DEFAULT_SWEEP_RATE_DPS = 3.0
        /** Hard VIO-safe cap (±1.6 D ≈ < 0.9% focal breathing on a 5.4 mm lens; ~18–45 cm around 3.8 D). */
        const val DEFAULT_MAX_FOCUS_DRIFT_D = 1.6
        /** Safe extrapolation margin outside calibrated `K(D)` stops (matches Live Laser AF). */
        const val CALIB_EXTRAP_PAD_D = 0.35

        /**
         * Clamps a desired laser-AF/sweep focus distance [diopters] into `[minD, maxD]` AND,
         * when [refDiopters] is calibrated and [maxDriftD] > 0, hard-caps travel to
         * `[refDiopters - maxDriftD, refDiopters + maxDriftD]` so Wide focus never drifts far
         * enough to upset Stereo VIO.
         */
        fun clampToVioSafeBand(
            diopters: Double,
            refDiopters: Double,
            maxDriftD: Double,
            minD: Double,
            maxD: Double,
        ): Double {
            val hiBound = maxD.coerceAtLeast(minD)
            var lo = minD
            var hi = hiBound
            if (refDiopters.isFinite() && refDiopters > 0.1 && maxDriftD.isFinite() && maxDriftD > 0.05) {
                lo = max(lo, refDiopters - maxDriftD)
                hi = min(hi, refDiopters + maxDriftD)
                if (hi < lo) {
                    val mid = refDiopters.coerceIn(minD, hiBound)
                    lo = mid
                    hi = mid
                }
            }
            return diopters.coerceIn(lo, hi)
        }

        /**
         * Physical thin-lens optical Depth-of-Field half-band (diopters) for a sub-pixel
         * circle of confusion (`COC_ANALYSIS_PX` analysis pixels):
         * `ΔD_opt = (c_mm * N) / f_mm^2 * 1000`.
         */
        fun opticalDofHalfBandD(
            focalLengthMm: Double = 5.4,
            apertureFNumber: Double = 1.8,
            sensorWidthMm: Double = 7.5,
            analysisWidthPx: Int = 960,
        ): Double {
            if (!focalLengthMm.isFinite() || focalLengthMm !in 1.5..25.0 ||
                !apertureFNumber.isFinite() || apertureFNumber !in 0.7..16.0 ||
                !sensorWidthMm.isFinite() || sensorWidthMm !in 1.5..40.0
            ) return DEFAULT_DOF_HALF_BAND_D
            val pitchMm = sensorWidthMm / analysisWidthPx.coerceAtLeast(320).toDouble()
            val cocMm = COC_ANALYSIS_PX * pitchMm
            val dofD = (1000.0 * cocMm * apertureFNumber) / (focalLengthMm * focalLengthMm)
            return dofD.coerceIn(MIN_DOF_HALF_BAND_D, 0.70)
        }

        /**
         * Dynamically adapts the optical DOF sharpness slice on the fly from:
         * 1. Camera optical base DOF (`opticalBaseD`)
         * 2. Hand motion from VIO (`handSpeedMps`, `handOmegaRadps`) — tightens when steady, widens when orbiting fast
         * 3. Sweep-speed frame-to-frame overlap (`sweepRateDps * dtSec`) — guarantees zero striped gaps at high sweep speeds
         * 4. Detected depth span (`spanD`) — keeps shallow indents dense while staying crisp on deep cavities
         */
        fun computeDynamicDofHalfBandD(
            opticalBaseD: Double,
            sweepRateDps: Double,
            dtSec: Double,
            spanD: Double,
            handSpeedMps: Double = Double.NaN,
            handOmegaRadps: Double = Double.NaN,
        ): Double {
            val base = if (opticalBaseD.isFinite()) opticalBaseD.coerceIn(MIN_DOF_HALF_BAND_D, 0.70) else DEFAULT_DOF_HALF_BAND_D
            val motionFrac = if (handSpeedMps.isFinite() || handOmegaRadps.isFinite()) {
                val vNorm = if (handSpeedMps.isFinite()) (abs(handSpeedMps) / 0.18).coerceIn(0.0, 1.0) else 0.0
                val wNorm = if (handOmegaRadps.isFinite()) (abs(handOmegaRadps) / 0.75).coerceIn(0.0, 1.0) else 0.0
                max(vNorm, wNorm)
            } else {
                0.35 // neutral ~1.0x when VIO velocity is unavailable
            }
            val motionScale = 0.78 + 0.67 * motionFrac // 0.78x steady -> 1.45x fast handheld motion
            var target = base * motionScale

            // Frame-overlap guard: consecutive 30 FPS sweep frames must overlap cleanly.
            val sweepStepD = sweepRateDps.coerceIn(0.5, 12.0) * dtSec.coerceIn(0.005, 0.10)
            val overlapFloor = 0.85 * sweepStepD + 0.18
            if (target < overlapFloor) target = overlapFloor

            // Shallow-indent density guard: don't discard half the stripe on a mild <= 0.90 D ramp.
            if (spanD.isFinite() && spanD in 0.30..0.90) {
                val shallowFloor = 0.55 * spanD
                if (target < shallowFloor) target = shallowFloor
            }

            return target.coerceIn(MIN_DOF_HALF_BAND_D, MAX_DOF_HALF_BAND_D)
        }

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

/**
 * Thread-safe timestamp-indexed ring buffer of Camera2 `(SENSOR_TIMESTAMP_NS -> LENS_FOCUS_DISTANCE)`
 * for zero-lag per-frame focus matching across `ImageReader` and `TotalCaptureResult`.
 */
class FocusHistory(private val capacity: Int = 128) {
    private val timestamps = LongArray(capacity)
    private val diopters = FloatArray(capacity)
    private var count = 0
    private var head = 0

    @Synchronized
    fun record(timestampNs: Long, focusDiopters: Float) {
        if (timestampNs <= 0L || !focusDiopters.isFinite() || focusDiopters < 0f) return
        timestamps[head] = timestampNs
        diopters[head] = focusDiopters
        head = (head + 1) % capacity
        if (count < capacity) count++
    }

    @Synchronized
    fun clear() {
        count = 0
        head = 0
    }

    @Synchronized
    fun lookup(timestampNs: Long, maxDiopters: Float = 14f): Float {
        if (count == 0 || timestampNs <= 0L) return Float.NaN
        var exactIdx = -1
        var bestExactDiff = EXACT_TOL_NS + 1L
        var beforeIdx = -1
        var beforeTs = Long.MIN_VALUE
        var prevBeforeIdx = -1
        var prevBeforeTs = Long.MIN_VALUE
        var afterIdx = -1
        var afterTs = Long.MAX_VALUE
        var nearestIdx = -1
        var nearestDiff = Long.MAX_VALUE

        for (k in 0 until count) {
            val ts = timestamps[k]
            val diff = abs(ts - timestampNs)
            if (diff < nearestDiff) {
                nearestDiff = diff
                nearestIdx = k
            }
            if (diff <= EXACT_TOL_NS && diff < bestExactDiff) {
                bestExactDiff = diff
                exactIdx = k
            }
            if (ts <= timestampNs) {
                if (ts > beforeTs) {
                    prevBeforeTs = beforeTs
                    prevBeforeIdx = beforeIdx
                    beforeTs = ts
                    beforeIdx = k
                } else if (ts > prevBeforeTs && ts < beforeTs) {
                    prevBeforeTs = ts
                    prevBeforeIdx = k
                }
            } else if (ts < afterTs) {
                afterTs = ts
                afterIdx = k
            }
        }

        if (exactIdx >= 0) return diopters[exactIdx]

        // Interpolate cleanly when bracketed by capture results within 100 ms.
        if (beforeIdx >= 0 && afterIdx >= 0) {
            val span = afterTs - beforeTs
            if (span in 1L..MAX_INTERP_SPAN_NS) {
                val t = (timestampNs - beforeTs).toDouble() / span.toDouble()
                return (diopters[beforeIdx] + t * (diopters[afterIdx] - diopters[beforeIdx])).toFloat()
            }
        }

        // ImageReader slightly ahead of onCaptureCompleted (<= 45 ms): bounded linear extrapolation.
        if (beforeIdx >= 0 && afterIdx < 0) {
            val dtForward = timestampNs - beforeTs
            if (dtForward in 1L..MAX_EXTRAP_NS && prevBeforeIdx >= 0) {
                val dtBase = beforeTs - prevBeforeTs
                if (dtBase in 1_000_000L..80_000_000L) {
                    val slope = (diopters[beforeIdx] - diopters[prevBeforeIdx]).toDouble() / dtBase.toDouble()
                    val delta = (slope * dtForward.toDouble()).coerceIn(-0.50, 0.50)
                    return (diopters[beforeIdx] + delta).toFloat().coerceIn(0f, maxDiopters.coerceAtLeast(1f))
                }
            }
        }

        return if (nearestIdx >= 0 && nearestDiff <= MAX_INTERP_SPAN_NS) diopters[nearestIdx] else Float.NaN
    }

    companion object {
        private const val EXACT_TOL_NS = 2_000_000L // 2 ms exact SENSOR_TIMESTAMP match
        private const val MAX_INTERP_SPAN_NS = 100_000_000L // 100 ms
        private const val MAX_EXTRAP_NS = 45_000_000L // <= 1.35 frames at 30 FPS
    }
}
