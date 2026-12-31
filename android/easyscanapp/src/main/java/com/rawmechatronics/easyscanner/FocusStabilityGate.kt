package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

/**
 * Zero-allocation live capture gate that **skips laser frame recording whenever lens focus makes
 * a large shift** and holds capture paused until the physical VCM `LENS_FOCUS_DISTANCE` has
 * settled back down.
 *
 * Why this exists:
 * - When sweeping past an object edge onto a desk/background and back, or making a sudden depth
 *   transition, the VCM focus motor physically slews across 2–6 frames (`35–120 ms`) with Camera2
 *   pipeline lag and `~0.7%/D` focal-length breathing.
 * - Recording laser sweeps during a large focus jump bakes misfocused, wide-FWHM, scale-warped
 *   stripes directly into the cube/object walls.
 * - Normal smooth handheld distance tracking (`0.04–0.06 D` ticks) passes through untouched,
 *   while any large actual or commanded focus jump (`>= 0.09 D` step or `>= 0.16 D` / `150 ms`)
 *   immediately pauses capture until `actualFocusD` stays within `±0.025 D` step / `±0.040 D`
 *   span for at least `3` consecutive frames and `>= 60 ms`.
 */
class FocusStabilityGate(
    private val stepTriggerD: Float = DEFAULT_STEP_TRIGGER_D,
    private val windowMs: Long = DEFAULT_WINDOW_MS,
    private val windowSpanTriggerD: Float = DEFAULT_WINDOW_SPAN_TRIGGER_D,
    private val rateTriggerDPerSec: Float = DEFAULT_RATE_TRIGGER_D_PER_SEC,
    private val rateMinStepD: Float = DEFAULT_RATE_MIN_STEP_D,
    private val cmdStepTriggerD: Float = DEFAULT_CMD_STEP_TRIGGER_D,
    private val cmdLagTriggerD: Float = DEFAULT_CMD_LAG_TRIGGER_D,
    private val cmdLagMaxWaitMs: Long = DEFAULT_CMD_LAG_MAX_WAIT_MS,
    private val minHoldAfterTriggerMs: Long = DEFAULT_MIN_HOLD_AFTER_TRIGGER_MS,
    private val settleStepMaxD: Float = DEFAULT_SETTLE_STEP_MAX_D,
    private val settleSpanMaxD: Float = DEFAULT_SETTLE_SPAN_MAX_D,
    private val settleRequiredFrames: Int = DEFAULT_SETTLE_REQUIRED_FRAMES,
    private val settleMinMs: Long = DEFAULT_SETTLE_MIN_MS,
) {
    data class Eval(
        val allowCapture: Boolean,
        val holding: Boolean,
        val reason: String,
    )

    companion object {
        const val DEFAULT_STEP_TRIGGER_D = 0.09f
        const val DEFAULT_WINDOW_MS = 150L
        const val DEFAULT_WINDOW_SPAN_TRIGGER_D = 0.16f
        const val DEFAULT_RATE_TRIGGER_D_PER_SEC = 2.5f
        const val DEFAULT_RATE_MIN_STEP_D = 0.05f
        const val DEFAULT_CMD_STEP_TRIGGER_D = 0.10f
        const val DEFAULT_CMD_LAG_TRIGGER_D = 0.22f
        const val DEFAULT_CMD_LAG_MAX_WAIT_MS = 450L
        const val DEFAULT_MIN_HOLD_AFTER_TRIGGER_MS = 75L
        const val DEFAULT_SETTLE_STEP_MAX_D = 0.025f
        const val DEFAULT_SETTLE_SPAN_MAX_D = 0.040f
        const val DEFAULT_SETTLE_REQUIRED_FRAMES = 3
        const val DEFAULT_SETTLE_MIN_MS = 60L

        private const val RING_CAP = 32
        private const val RING_MASK = RING_CAP - 1

        private val ALLOW = Eval(allowCapture = true, holding = false, reason = "ok")
        private val SKIP_ACTUAL_SHIFT = Eval(allowCapture = false, holding = true, reason = "focus_shift")
        private val SKIP_CMD_SHIFT = Eval(allowCapture = false, holding = true, reason = "cmd_shift")
        private val SKIP_CMD_LAG = Eval(allowCapture = false, holding = true, reason = "vcm_lag")
        private val SKIP_SETTLING = Eval(allowCapture = false, holding = true, reason = "settling")
    }

    private val histTsMs = LongArray(RING_CAP)
    private val histActualD = FloatArray(RING_CAP)
    private var histHead = 0
    private var histCount = 0

    private val cmdHistTsMs = LongArray(RING_CAP)
    private val cmdHistD = FloatArray(RING_CAP)
    private var cmdHistHead = 0
    private var cmdHistCount = 0

    private var prevTsMs = Long.MIN_VALUE
    private var prevActualD = Float.NaN
    private var prevCmdD = Float.NaN
    private var lastCmdChangeMs = Long.MIN_VALUE

    private var gated = false
    private var lastTriggerMs = Long.MIN_VALUE
    private var settleStartMs = Long.MIN_VALUE
    private var settleFrames = 0
    private var settleMinD = 0f
    private var settleMaxD = 0f

    @Volatile
    var isHolding: Boolean = false
        private set

    fun reset() {
        histHead = 0
        histCount = 0
        cmdHistHead = 0
        cmdHistCount = 0
        prevTsMs = Long.MIN_VALUE
        prevActualD = Float.NaN
        prevCmdD = Float.NaN
        lastCmdChangeMs = Long.MIN_VALUE
        gated = false
        lastTriggerMs = Long.MIN_VALUE
        settleStartMs = Long.MIN_VALUE
        settleFrames = 0
        settleMinD = 0f
        settleMaxD = 0f
        isHolding = false
    }

    private fun pushActual(tsMs: Long, d: Float): Float {
        histTsMs[histHead] = tsMs
        histActualD[histHead] = d
        histHead = (histHead + 1) and RING_MASK
        if (histCount < RING_CAP) histCount++
        var lo = d
        var hi = d
        val cutoff = tsMs - windowMs
        for (i in 0 until histCount) {
            val idx = (histHead - 1 - i) and RING_MASK
            if (histTsMs[idx] < cutoff) break
            val v = histActualD[idx]
            if (v < lo) lo = v
            if (v > hi) hi = v
        }
        return hi - lo
    }

    private fun pushCmd(tsMs: Long, d: Float): Float {
        cmdHistTsMs[cmdHistHead] = tsMs
        cmdHistD[cmdHistHead] = d
        cmdHistHead = (cmdHistHead + 1) and RING_MASK
        if (cmdHistCount < RING_CAP) cmdHistCount++
        var lo = d
        var hi = d
        val cutoff = tsMs - windowMs
        for (i in 0 until cmdHistCount) {
            val idx = (cmdHistHead - 1 - i) and RING_MASK
            if (cmdHistTsMs[idx] < cutoff) break
            val v = cmdHistD[idx]
            if (v < lo) lo = v
            if (v > hi) hi = v
        }
        return hi - lo
    }

    /**
     * Evaluates whether laser capture should proceed on this frame.
     *
     * @param tsMs monotonic timestamp in milliseconds (e.g. `img.timestamp / 1_000_000L`).
     * @param actualFocusD measured `LENS_FOCUS_DISTANCE` (diopters) for this captured frame.
     * @param commandedFocusD active AF commanded diopter (`Float.NaN` when not actively commanded).
     * @param afFocusTooFast optional AF slew-saturation warning flag.
     * @param enabled set `false` to bypass (e.g. Focus Sweep mode).
     */
    fun evaluate(
        tsMs: Long,
        actualFocusD: Float,
        commandedFocusD: Float = Float.NaN,
        afFocusTooFast: Boolean = false,
        enabled: Boolean = true,
    ): Eval {
        if (!enabled) {
            isHolding = false
            return ALLOW
        }
        if (!actualFocusD.isFinite() || actualFocusD < 0f) {
            // Unknown focus metadata: don't blindly deadlock capture, just preserve current state.
            return if (gated) SKIP_SETTLING else ALLOW
        }
        if (prevTsMs != Long.MIN_VALUE && tsMs < prevTsMs) {
            // Timestamp went backward (camera reopen): reset cleanly.
            reset()
        }

        val actualSpan = pushActual(tsMs, actualFocusD)
        val dtSec = if (prevTsMs != Long.MIN_VALUE) {
            max(1L, tsMs - prevTsMs) * 0.001f
        } else {
            0.033f
        }
        val actualStep = if (prevActualD.isFinite()) abs(actualFocusD - prevActualD) else 0f
        val actualRate = actualStep / dtSec

        var cmdBigShift = false
        if (commandedFocusD.isFinite() && commandedFocusD > 0.15f) {
            val cmdSpan = pushCmd(tsMs, commandedFocusD)
            val cmdStep = if (prevCmdD.isFinite()) abs(commandedFocusD - prevCmdD) else 0f
            if (cmdStep >= 0.03f) {
                lastCmdChangeMs = tsMs
            }
            if (cmdStep >= cmdStepTriggerD || (cmdStep > settleStepMaxD && cmdSpan >= windowSpanTriggerD)) {
                cmdBigShift = true
                lastCmdChangeMs = tsMs
            }
            prevCmdD = commandedFocusD
        }

        prevTsMs = tsMs
        prevActualD = actualFocusD

        val actualBigShift =
            actualStep >= stepTriggerD ||
                (actualStep > settleStepMaxD && actualSpan >= windowSpanTriggerD) ||
                (actualRate >= rateTriggerDPerSec && actualStep >= rateMinStepD)

        if (actualBigShift || cmdBigShift || afFocusTooFast) {
            gated = true
            lastTriggerMs = tsMs
            settleFrames = 0
            settleStartMs = Long.MIN_VALUE
            isHolding = true
            return if (actualBigShift) SKIP_ACTUAL_SHIFT else SKIP_CMD_SHIFT
        }

        if (!gated) {
            isHolding = false
            return ALLOW
        }

        // Still inside minimum post-trigger hold window (lets Camera2 pipeline + VCM transit clear).
        if (tsMs - lastTriggerMs < minHoldAfterTriggerMs) {
            settleFrames = 0
            settleStartMs = Long.MIN_VALUE
            isHolding = true
            return SKIP_SETTLING
        }

        // If a recent AF command shift is still far from actual VCM position, keep waiting
        // (bounded by cmdLagMaxWaitMs so static HAL command-vs-report offsets can never deadlock).
        val freshCmd = lastCmdChangeMs != Long.MIN_VALUE && (tsMs - lastCmdChangeMs) <= cmdLagMaxWaitMs
        if (freshCmd && commandedFocusD.isFinite() && abs(commandedFocusD - actualFocusD) >= cmdLagTriggerD) {
            settleFrames = 0
            settleStartMs = Long.MIN_VALUE
            isHolding = true
            return SKIP_CMD_LAG
        }

        if (actualStep <= settleStepMaxD) {
            if (settleFrames == 0) {
                settleStartMs = tsMs
                settleMinD = actualFocusD
                settleMaxD = actualFocusD
                settleFrames = 1
            } else {
                val nMin = min(settleMinD, actualFocusD)
                val nMax = max(settleMaxD, actualFocusD)
                if (nMax - nMin <= settleSpanMaxD) {
                    settleMinD = nMin
                    settleMaxD = nMax
                    settleFrames++
                } else {
                    settleStartMs = tsMs
                    settleMinD = actualFocusD
                    settleMaxD = actualFocusD
                    settleFrames = 1
                }
            }
            if (settleFrames >= settleRequiredFrames && (tsMs - settleStartMs) >= settleMinMs) {
                gated = false
                settleFrames = 0
                settleStartMs = Long.MIN_VALUE
                isHolding = false
                return ALLOW
            }
        } else {
            settleFrames = 0
            settleStartMs = Long.MIN_VALUE
        }

        isHolding = true
        return SKIP_SETTLING
    }
}
