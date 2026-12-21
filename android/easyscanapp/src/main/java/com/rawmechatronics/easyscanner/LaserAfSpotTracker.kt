package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Geometry-driven Live Laser Autofocus that detects **where the scanned object breaks the
 * straight laser line**, plus a large-jump hold delay so briefly slipping off a fine detail onto
 * a background wall never jerks focus away.
 *
 * Physics:
 * - A flat background (wall, floor, or tilted desk — at any phone tilt angle!) intersects the
 *   rigid laser plane in an **exact straight 3D line** `z_bg(s) = m * s + b` along the stripe's
 *   dominant lateral axis `s` (`y` for vertical stripes, `x` for horizontal stripes).
 * - A scanned object or fine detail sticking out in front of that flat surface **breaks the
 *   straight line toward the camera** (`protrusion = z_bg(s) - z >= threshMm`).
 * - Because this operates along the live laser stripe itself (not a fixed center box), it works
 *   even as the laser line shifts horizontally across the preview with phone tilt and distance.
 * - A large sudden depth jump (e.g. `25 cm -> 50 cm`, `ΔD >= 0.75 D`) is held for
 *   [DEFAULT_FLAT_FAR_JUMP_DELAY_MS] (if the new stripe is just a clean flat wall) or
 *   [DEFAULT_OBJECT_FAR_JUMP_DELAY_MS] (if another object break is seen) before smoothly gliding.
 */
class LaserAfSpotTracker(
    private val farJumpDiopterThresh: Double = DEFAULT_FAR_JUMP_DIOPTER_THRESH,
    private val nearJumpDiopterThresh: Double = DEFAULT_NEAR_JUMP_DIOPTER_THRESH,
    private val flatFarJumpDelayMs: Long = DEFAULT_FLAT_FAR_JUMP_DELAY_MS,
    private val objectFarJumpDelayMs: Long = DEFAULT_OBJECT_FAR_JUMP_DELAY_MS,
    private val scanningFarJumpDelayMs: Long = DEFAULT_SCANNING_FAR_JUMP_DELAY_MS,
    private val nearJumpDelayMs: Long = DEFAULT_NEAR_JUMP_DELAY_MS,
) {
    enum class DetectionMode { NONE, OBJECT_BREAK, FLAT_LINE }

    /** Per-frame laser AF detection result along the live stripe. */
    data class SpotReading(
        val diopters: Float,
        val distanceM: Float,
        val pointCount: Int,
        val readU: Float,
        val readV: Float,
        val mode: DetectionMode = DetectionMode.OBJECT_BREAK,
        val spanU0: Float = Float.NaN,
        val spanV0: Float = Float.NaN,
        val spanU1: Float = Float.NaN,
        val spanV1: Float = Float.NaN,
        val maxProtrusionMm: Float = 0f,
    )

    /** Live UI snapshot rendered by [OverlayView] right on the detected laser object break. */
    data class HudState(
        val hasFocus: Boolean = false,
        val hasLaser: Boolean = false,
        val mode: DetectionMode = DetectionMode.NONE,
        val holdingJump: Boolean = false,
        val jumpProgress: Float = 0f,
        val focusCm: Int = 0,
        val pendingCm: Int = 0,
        val readU: Float = Float.NaN,
        val readV: Float = Float.NaN,
        val spanU0: Float = Float.NaN,
        val spanV0: Float = Float.NaN,
        val spanU1: Float = Float.NaN,
        val spanV1: Float = Float.NaN,
        val objectPointCount: Int = 0,
        /** Milliseconds elapsed since the last valid 3D laser reading (`0` while live, `Long.MAX_VALUE` if never seen). */
        val laserLostMs: Long = Long.MAX_VALUE,
        /** True when the raw laser diopter exceeded the calibrated K(D) or hardware focus range and was clamped. */
        val clampedRange: Boolean = false,
        /** Unclamped raw laser distance in cm (0 when unknown). */
        val rawCm: Int = 0,
    )

    @Volatile
    var hudState: HudState = HudState()
        private set

    @Volatile
    private var smoothedD: Double = Double.NaN
    private var pendingJumpD: Double = Double.NaN
    private var pendingJumpStartMs: Long = 0L
    private var lastLaserSeenMs: Long = 0L

    /** Latest tracked focus diopters (`Double.NaN` before initial lock), used for cluster continuity. */
    val currentDiopters: Double
        get() = smoothedD

    fun reset() {
        smoothedD = Double.NaN
        pendingJumpD = Double.NaN
        pendingJumpStartMs = 0L
        lastLaserSeenMs = 0L
        hudState = HudState()
    }

    /**
     * Advances the Laser AF state machine with the latest [reading] (or `null` when no valid
     * laser stripe is visible) at monotonic time [nowMs].
     *
     * Returns the target diopter to push to the camera, or `Float.NaN` if no focus has been
     * established yet.
     */
    fun update(
        reading: SpotReading?,
        nowMs: Long,
        scanning: Boolean = false,
        clampDiopters: (Double) -> Double = { it.coerceIn(0.25, 10.0) },
    ): Float {
        if (reading == null || !reading.diopters.isFinite() || reading.diopters <= 0.15f) {
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            val hasCur = smoothedD.isFinite() && smoothedD > 0.15
            val lostMs = if (lastLaserSeenMs > 0L) (nowMs - lastLaserSeenMs).coerceAtLeast(0L) else Long.MAX_VALUE
            hudState = HudState(
                hasFocus = hasCur,
                hasLaser = false,
                mode = DetectionMode.NONE,
                holdingJump = false,
                jumpProgress = 0f,
                focusCm = if (hasCur) (100.0 / smoothedD).roundToInt() else 0,
                pendingCm = 0,
                laserLostMs = lostMs,
                clampedRange = false,
                rawCm = 0,
            )
            return if (hasCur) smoothedD.toFloat() else Float.NaN
        }

        val rawD = reading.diopters.toDouble()
        val targetD = clampDiopters(rawD)
        if (!targetD.isFinite() || targetD <= 0.15) {
            return if (smoothedD.isFinite()) smoothedD.toFloat() else Float.NaN
        }
        lastLaserSeenMs = nowMs
        val isClamped = abs(targetD - rawD) > 0.25
        val rawCmVal = (100.0 / rawD).roundToInt()

        // First acquisition locks immediately so the lens is sharp right away.
        if (!smoothedD.isFinite()) {
            smoothedD = targetD
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            hudState = HudState(
                hasFocus = true,
                hasLaser = true,
                mode = reading.mode,
                holdingJump = false,
                jumpProgress = 0f,
                focusCm = (100.0 / smoothedD).roundToInt(),
                pendingCm = 0,
                readU = reading.readU,
                readV = reading.readV,
                spanU0 = reading.spanU0,
                spanV0 = reading.spanV0,
                spanU1 = reading.spanU1,
                spanV1 = reading.spanV1,
                objectPointCount = reading.pointCount,
                laserLostMs = 0L,
                clampedRange = isClamped,
                rawCm = rawCmVal,
            )
            return smoothedD.toFloat()
        }

        val deltaD = targetD - smoothedD // negative = jumping farther (e.g. 25 cm -> 50 cm)
        val isFarJump = -deltaD >= farJumpDiopterThresh
        val isNearJump = deltaD >= nearJumpDiopterThresh

        if (isFarJump || isNearJump) {
            val requiredDelayMs = when {
                isFarJump && scanning -> scanningFarJumpDelayMs
                isFarJump && reading.mode == DetectionMode.FLAT_LINE -> flatFarJumpDelayMs
                isFarJump -> objectFarJumpDelayMs
                else -> nearJumpDelayMs
            }
            if (!pendingJumpD.isFinite() || abs(targetD - pendingJumpD) > JUMP_CONSISTENCY_D) {
                pendingJumpD = targetD
                pendingJumpStartMs = nowMs
            } else {
                pendingJumpD = pendingJumpD * 0.7 + targetD * 0.3
            }
            val elapsedMs = (nowMs - pendingJumpStartMs).coerceAtLeast(0L)
            if (elapsedMs < requiredDelayMs) {
                val progress = (elapsedMs.toFloat() / requiredDelayMs.toFloat()).coerceIn(0f, 1f)
                hudState = HudState(
                    hasFocus = true,
                    hasLaser = true,
                    mode = reading.mode,
                    holdingJump = true,
                    jumpProgress = progress,
                    focusCm = (100.0 / smoothedD).roundToInt(),
                    pendingCm = (100.0 / pendingJumpD).roundToInt(),
                    readU = reading.readU,
                    readV = reading.readV,
                    spanU0 = reading.spanU0,
                    spanV0 = reading.spanV0,
                    spanU1 = reading.spanU1,
                    spanV1 = reading.spanV1,
                    objectPointCount = reading.pointCount,
                    laserLostMs = 0L,
                    clampedRange = isClamped,
                    rawCm = rawCmVal,
                )
                return smoothedD.toFloat()
            }
            val glideAlpha = if (isFarJump) 0.26 else 0.48
            smoothedD = smoothedD * (1.0 - glideAlpha) + pendingJumpD * glideAlpha
            if (abs(smoothedD - pendingJumpD) < min(farJumpDiopterThresh, nearJumpDiopterThresh) * 0.6) {
                pendingJumpD = Double.NaN
                pendingJumpStartMs = 0L
            }
        } else {
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            val alpha = if (deltaD > 0.0) 0.55 else 0.35
            smoothedD = smoothedD * (1.0 - alpha) + targetD * alpha
        }

        hudState = HudState(
            hasFocus = true,
            hasLaser = true,
            mode = reading.mode,
            holdingJump = false,
            jumpProgress = 0f,
            focusCm = (100.0 / smoothedD).roundToInt(),
            pendingCm = 0,
            readU = reading.readU,
            readV = reading.readV,
            spanU0 = reading.spanU0,
            spanV0 = reading.spanV0,
            spanU1 = reading.spanU1,
            spanV1 = reading.spanV1,
            objectPointCount = reading.pointCount,
            laserLostMs = 0L,
            clampedRange = isClamped,
            rawCm = rawCmVal,
        )
        return smoothedD.toFloat()
    }

    companion object {
        /** Elapsed time without a valid 3D laser reading before warning the user that Laser AF lost tracking. */
        const val LASER_LOST_WARN_MS = 1500L
        /** Diopter drop threshold for a distant jump (e.g. 25 cm / 4.0 D -> 28.5+ cm / <= 3.55 D). */
        const val DEFAULT_FAR_JUMP_DIOPTER_THRESH = 0.45
        /** Diopter rise threshold for a large near jump (e.g. 50 cm / 2.0 D -> 34 cm / 2.9 D). */
        const val DEFAULT_NEAR_JUMP_DIOPTER_THRESH = 0.90
        /** Hold duration when slipping off an object onto a clean flat background line (idle preview). */
        const val DEFAULT_FLAT_FAR_JUMP_DELAY_MS = 2000L
        /** Hold duration when jumping farther onto another detected object break (idle preview). */
        const val DEFAULT_OBJECT_FAR_JUMP_DELAY_MS = 2000L
        /** Hold duration before switching focus to a more distant point during active scanning (5.0 s). */
        const val DEFAULT_SCANNING_FAR_JUMP_DELAY_MS = 5000L
        /** Brief glitch-filter hold before allowing a sudden jump much closer. */
        const val DEFAULT_NEAR_JUMP_DELAY_MS = 120L
        private const val JUMP_CONSISTENCY_D = 0.70

        private const val RANSAC_ITERS = 64
        private const val MIN_PAIR_SPAN_MM = 20.0
        private const val MIN_PROTRUDING_PTS = 4
        private const val LINE_RUN_GAP_S_MM = 45.0
        private const val LINE_RUN_GAP_Z_MM = 45.0
        private const val LINE_SPAN_PAD_MM = 20.0
        private const val CLUSTER_GAP_S_MM = 28.0
        private const val CLUSTER_GAP_Z_MM = 30.0
        /** Outer ~14% top/bottom ends of the laser stripe (`edgeFrac > 0.72`) never hijack AF. */
        private const val MAX_CLUSTER_EDGE_FRAC = 0.72
        private const val MAX_SHORT_STUB_EDGE_FRAC = 0.75
        /**
         * Balance between middle-of-laser gravity (`exp(-2.4 * ef^2)`) and depth closeness
         * (`exp(-0.85 * ΔD)`): break-even is `ΔD ≈ 2.82 * ef^2`, so at equal/similar depths focus
         * stays drawn to the middle, while a genuinely much closer off-middle object still wins
         * (and extreme edges `ef > 0.72` never win).
         */
        private const val MIDDLE_GRAVITY_K = 2.4
        private const val NEAR_ADVANTAGE_K = 0.85
        private const val CONTINUITY_BONUS = 1.35
        private const val CONTINUITY_TOL_D = 0.75

        /**
         * Detects where a scanned object **breaks the straight laser line**, with strong middle-of-laser
         * gravity, hard extreme-edge rejection, and clamped protrusion (never extrapolating a sloped
         * foreground line onto a distant edge wall):
         * 1. Fits the dominant straight 3D line `z_bg(s) = m * s + b` via deterministic RANSAC + OLS,
         *    then extracts its **contiguous `(s, z)` core runs** so a sloped object line can never
         *    absorb stray crossings on a distant background wall.
         * 2. Measures protrusion toward the camera inside `[lineSMin - 20 .. lineSMax + 20]` and pure
         *    depth order outside that span (no sloped-line extrapolation past the core line).
         * 3. Clusters protruding points along `(s, z)`, **rejects extreme laser edges**
         *    (`meanEdgeFrac > 0.72`), and scores surviving clusters by middle gravity × closeness
         *    advantage × protrusion × temporal continuity (`preferredDiopters`): drawn to the middle
         *    by default, while still allowing a much closer interior object to win.
         * 4. If no interior cluster protrudes in front of the core line, checks whether a background
         *    wall recedes behind an interior foreground core line (`OBJECT_BREAK`), otherwise returns
         *    a middle-weighted `FLAT_LINE` reading so the 550 ms jump-guard absorbs wall slips.
         */
        fun detectObjectBreak(
            laserCamMm: FloatArray,
            pointCount: Int,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            frameW: Int,
            frameH: Int,
            maxDiopters: Float = 10f,
            maxDepthM: Float = 1.50f,
            preferredDiopters: Double = Double.NaN,
        ): SpotReading? {
            if (pointCount < 4 || laserCamMm.size < pointCount * 3) return null
            if (!fx.isFinite() || !fy.isFinite() || fx <= 10.0 || fy <= 10.0) return null
            if (frameW <= 0 || frameH <= 0) return null

            val maxZMm = maxDepthM.coerceIn(0.25f, 2.50f) * 1000.0
            val xs = DoubleArray(pointCount)
            val ys = DoubleArray(pointCount)
            val zs = DoubleArray(pointCount)
            val us = FloatArray(pointCount)
            val vs = FloatArray(pointCount)
            var n = 0
            var minX = Double.POSITIVE_INFINITY; var maxX = Double.NEGATIVE_INFINITY
            var minY = Double.POSITIVE_INFINITY; var maxY = Double.NEGATIVE_INFINITY
            for (i in 0 until pointCount) {
                val x = laserCamMm[i * 3].toDouble()
                val y = laserCamMm[i * 3 + 1].toDouble()
                val z = laserCamMm[i * 3 + 2].toDouble()
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                if (z < 80.0 || z > maxZMm) continue
                val u = (fx * (x / z) + cx).toFloat()
                val v = (fy * (y / z) + cy).toFloat()
                if (!u.isFinite() || !v.isFinite()) continue
                xs[n] = x; ys[n] = y; zs[n] = z
                us[n] = u; vs[n] = v
                if (x < minX) minX = x; if (x > maxX) maxX = x
                if (y < minY) minY = y; if (y > maxY) maxY = y
                n++
            }
            if (n < 4) return null

            val verticalStripe = (maxY - minY) >= (maxX - minX)
            val ss = if (verticalStripe) ys else xs
            val sSpan = if (verticalStripe) (maxY - minY) else (maxX - minX)

            // Normalized offset along the laser's own axis from the middle of the frame (0 = dead middle, 1 = frame edge).
            val axisCenter = if (verticalStripe) frameH * 0.5 else frameW * 0.5
            val invHalfAxis = 1.0 / max(1.0, axisCenter)
            val edgeFracs = DoubleArray(n)
            var sumAllEdgeFrac = 0.0
            for (i in 0 until n) {
                val coord = if (verticalStripe) vs[i].toDouble() else us[i].toDouble()
                val ef = abs(coord - axisCenter) * invHalfAxis
                edgeFracs[i] = ef
                sumAllEdgeFrac += ef
            }
            val meanAllEdgeFrac = sumAllEdgeFrac / n
            val scratch = DoubleArray(n)

            // Narrow stub (< 20 mm or < 8 pts): treat extreme-edge stubs as FLAT_LINE so they get
            // held by the 550 ms flat jump delay instead of snapping AF to the edge of the frame.
            if (sSpan < MIN_PAIR_SPAN_MM || n < 8) {
                val allIdx = IntArray(n) { it }
                val stubMode = if (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC) {
                    DetectionMode.FLAT_LINE
                } else {
                    DetectionMode.OBJECT_BREAK
                }
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                    mode = stubMode, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                )
            }

            // 1. Deterministic RANSAC for the dominant straight line z_bg(s) = m*s + b.
            var bestCount = 0
            var bestM = 0.0
            var bestB = 0.0
            var rng = 0x9E3779B97F4A7C15UL.toLong() xor (n.toLong() shl 16)
            fun nextInt(bound: Int): Int {
                rng = rng * 6364136223846793005L + 1442695040888963407L
                return ((rng ushr 17) % bound).toInt()
            }
            for (iter in 0 until RANSAC_ITERS) {
                val i0 = nextInt(n)
                val i1 = nextInt(n)
                if (i0 == i1) continue
                val ds = ss[i1] - ss[i0]
                if (abs(ds) < MIN_PAIR_SPAN_MM) continue
                val m = (zs[i1] - zs[i0]) / ds
                if (!m.isFinite() || abs(m) > 6.0) continue
                val b = zs[i0] - m * ss[i0]
                var cnt = 0
                for (k in 0 until n) {
                    val zPred = m * ss[k] + b
                    val tol = max(5.5, zPred * 0.014)
                    if (abs(zs[k] - zPred) <= tol) cnt++
                }
                if (cnt > bestCount) {
                    bestCount = cnt
                    bestM = m
                    bestB = b
                }
            }

            if (bestCount < 4) {
                val allIdx = IntArray(n) { it }
                val fbMode = if (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC) {
                    DetectionMode.FLAT_LINE
                } else {
                    DetectionMode.OBJECT_BREAK
                }
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                    mode = fbMode, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                )
            }

            // Refine (m, b) with least-squares on the best RANSAC line inliers.
            var sumS = 0.0; var sumZ = 0.0; var sumSS = 0.0; var sumSZ = 0.0
            var inlCount = 0
            for (k in 0 until n) {
                val zPred = bestM * ss[k] + bestB
                val tol = max(6.0, zPred * 0.015)
                if (abs(zs[k] - zPred) <= tol) {
                    sumS += ss[k]; sumZ += zs[k]
                    sumSS += ss[k] * ss[k]; sumSZ += ss[k] * zs[k]
                    inlCount++
                }
            }
            var lineM = bestM
            var lineB = bestB
            if (inlCount >= 4) {
                val denom = inlCount * sumSS - sumS * sumS
                if (abs(denom) > 1e-6) {
                    val rm = (inlCount * sumSZ - sumS * sumZ) / denom
                    val rb = (sumZ - rm * sumS) / inlCount
                    if (rm.isFinite() && rb.isFinite() && abs(rm) <= 6.0) {
                        lineM = rm
                        lineB = rb
                    }
                }
            }

            // 2. Contiguous line-core extraction: split raw inliers into contiguous (s, z) runs so
            //    a steeply sloped object line never absorbs stray crossing points on a distant wall.
            val rawInlIdx = IntArray(n)
            var rawInlN = 0
            for (k in 0 until n) {
                val zPred = lineM * ss[k] + lineB
                if (abs(zs[k] - zPred) <= max(6.5, zPred * 0.016)) {
                    rawInlIdx[rawInlN++] = k
                }
            }
            if (rawInlN < 4) {
                val allIdx = IntArray(n) { it }
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                    mode = DetectionMode.FLAT_LINE, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                )
            }

            sortIndicesBy(rawInlIdx, 0, rawInlN, ss)

            // Partition sorted inliers into contiguous runs (gap <= 45 mm in s AND <= 45 mm in z).
            val runStarts = IntArray(rawInlN)
            val runEnds = IntArray(rawInlN)
            val runMedZ = DoubleArray(rawInlN)
            val runMeanEf = DoubleArray(rawInlN)
            var runCount = 0
            var rStart = 0
            for (i in 1..rawInlN) {
                val split = if (i == rawInlN) true else {
                    val prev = rawInlIdx[i - 1]
                    val curr = rawInlIdx[i]
                    abs(ss[curr] - ss[prev]) > LINE_RUN_GAP_S_MM ||
                        abs(zs[curr] - zs[prev]) > LINE_RUN_GAP_Z_MM
                }
                if (split) {
                    runStarts[runCount] = rStart
                    runEnds[runCount] = i
                    runMedZ[runCount] = medianOfKeys(rawInlIdx, rStart, i, zs, scratch)
                    var efSum = 0.0
                    for (j in rStart until i) efSum += edgeFracs[rawInlIdx[j]]
                    runMeanEf[runCount] = efSum / (i - rStart)
                    runCount++
                    rStart = i
                }
            }

            // Pick the largest contiguous run as the core anchor (tie-break: closer to middle).
            var mainRun = 0
            var mainRunLen = runEnds[0] - runStarts[0]
            for (r in 1 until runCount) {
                val len = runEnds[r] - runStarts[r]
                if (len > mainRunLen || (len == mainRunLen && runMeanEf[r] < runMeanEf[mainRun])) {
                    mainRun = r
                    mainRunLen = len
                }
            }
            val mainMedZ = runMedZ[mainRun]
            val mainSMin = ss[rawInlIdx[runStarts[mainRun]]]
            val mainSMax = ss[rawInlIdx[runEnds[mainRun] - 1]]

            // Keep mainRun plus genuine split continuations of the same background plane (e.g., a
            // wall or tilted desk split cleanly by an object in the middle), while rejecting far
            // accidental wall crossings on a sloped foreground object.
            val coreInlIdx = IntArray(rawInlN)
            var coreInlN = 0
            for (r in 0 until runCount) {
                val len = runEnds[r] - runStarts[r]
                val dzMed = abs(runMedZ[r] - mainMedZ)
                val rSMin = ss[rawInlIdx[runStarts[r]]]
                val rSMax = ss[rawInlIdx[runEnds[r] - 1]]
                val gapS = max(0.0, max(rSMin - mainSMax, mainSMin - rSMax))
                val keepRun = (r == mainRun) ||
                    (len >= 8 && (dzMed <= 120.0 || (abs(lineM) < 0.30 && dzMed <= 160.0))) ||
                    (len >= 20 && runMeanEf[r] < 0.85 && gapS <= 110.0 && dzMed <= 170.0)
                if (keepRun) {
                    for (j in runStarts[r] until runEnds[r]) {
                        coreInlIdx[coreInlN++] = rawInlIdx[j]
                    }
                }
            }

            // Re-fit OLS on the contiguous core if stray distant wall crossings were dropped.
            if (coreInlN < rawInlN && coreInlN >= 4) {
                var cSumS = 0.0; var cSumZ = 0.0; var cSumSS = 0.0; var cSumSZ = 0.0
                for (i in 0 until coreInlN) {
                    val idx = coreInlIdx[i]
                    val sv = ss[idx]; val zv = zs[idx]
                    cSumS += sv; cSumZ += zv
                    cSumSS += sv * sv; cSumSZ += sv * zv
                }
                val denom = coreInlN * cSumSS - cSumS * cSumS
                if (abs(denom) > 1e-6) {
                    val rm = (coreInlN * cSumSZ - cSumS * cSumZ) / denom
                    val rb = (cSumZ - rm * cSumS) / coreInlN
                    if (rm.isFinite() && rb.isFinite() && abs(rm) <= 6.0) {
                        lineM = rm
                        lineB = rb
                    }
                }
            }

            var lineSMin = Double.POSITIVE_INFINITY
            var lineSMax = Double.NEGATIVE_INFINITY
            var lineZMin = Double.POSITIVE_INFINITY
            var lineZMax = Double.NEGATIVE_INFINITY
            var coreEfSum = 0.0
            for (i in 0 until coreInlN) {
                val idx = coreInlIdx[i]
                val sv = ss[idx]; val zv = zs[idx]
                if (sv < lineSMin) lineSMin = sv
                if (sv > lineSMax) lineSMax = sv
                if (zv < lineZMin) lineZMin = zv
                if (zv > lineZMax) lineZMax = zv
                coreEfSum += edgeFracs[idx]
                scratch[i] = abs(zv - (lineM * sv + lineB))
            }
            val coreMeanEdgeFrac = coreEfSum / coreInlN
            scratch.sort(0, coreInlN)
            val lineMadMm = scratch[coreInlN / 2]

            // 3. Clamped protrusion vs depth order: NEVER extrapolate a sloped line past its span!
            val protIdx = IntArray(n)
            val protByPt = DoubleArray(n)
            var protN = 0
            val behindIdx = IntArray(n)
            var behindCount = 0
            for (k in 0 until n) {
                val sv = ss[k]
                val zv = zs[k]
                val zBg = lineM * sv + lineB
                val pth = max(6.5, min(14.0, max(lineMadMm * 3.5, zBg * 0.018)))
                val inSpan = sv >= (lineSMin - LINE_SPAN_PAD_MM) && sv <= (lineSMax + LINE_SPAN_PAD_MM)
                if (inSpan) {
                    val prot = zBg - zv
                    if (prot >= pth && zv <= lineZMax - 4.0) {
                        protIdx[protN++] = k
                        protByPt[k] = prot
                    } else if (-prot >= max(18.0, zBg * 0.04)) {
                        behindIdx[behindCount++] = k
                    }
                } else {
                    val outPth = max(6.5, min(14.0, max(lineMadMm * 3.5, lineZMin * 0.018)))
                    if (zv <= lineZMin - outPth) {
                        protIdx[protN++] = k
                        protByPt[k] = lineZMin - zv
                    } else if (zv >= lineZMax + max(18.0, lineZMax * 0.04)) {
                        behindIdx[behindCount++] = k
                    }
                }
            }

            // 4. Case A: Contiguous protruding clusters with hard extreme-edge rejection +
            //    middle-of-laser gravity balanced against genuine closeness advantage.
            if (protN >= MIN_PROTRUDING_PTS) {
                sortIndicesBy(protIdx, 0, protN, ss)
                val cStarts = IntArray(protN)
                val cEnds = IntArray(protN)
                val cMeanEf = DoubleArray(protN)
                val cMedZ = DoubleArray(protN)
                val cMaxProt = DoubleArray(protN)
                var validClusters = 0
                var maxValidClusterD = 0.0

                var cStart = 0
                for (i in 1..protN) {
                    val split = if (i == protN) true else {
                        val prev = protIdx[i - 1]
                        val curr = protIdx[i]
                        abs(ss[curr] - ss[prev]) > CLUSTER_GAP_S_MM ||
                            abs(zs[curr] - zs[prev]) > CLUSTER_GAP_Z_MM
                    }
                    if (split) {
                        val cSize = i - cStart
                        if (cSize >= MIN_PROTRUDING_PTS) {
                            var efSum = 0.0
                            var maxP = 0.0
                            for (j in cStart until i) {
                                val idx = protIdx[j]
                                efSum += edgeFracs[idx]
                                if (protByPt[idx] > maxP) maxP = protByPt[idx]
                            }
                            val meanEf = efSum / cSize
                            // Hard rule: very far edges of the laser NEVER win!
                            if (meanEf <= MAX_CLUSTER_EDGE_FRAC) {
                                val medZ = medianOfKeys(protIdx, cStart, i, zs, scratch)
                                val cD = 1000.0 / max(80.0, medZ)
                                cStarts[validClusters] = cStart
                                cEnds[validClusters] = i
                                cMeanEf[validClusters] = meanEf
                                cMedZ[validClusters] = medZ
                                cMaxProt[validClusters] = maxP
                                if (cD > maxValidClusterD) maxValidClusterD = cD
                                validClusters++
                            }
                        }
                        cStart = i
                    }
                }

                if (validClusters > 0) {
                    var bestC = -1
                    var bestScore = -1.0
                    for (c in 0 until validClusters) {
                        val ef = cMeanEf[c]
                        val cSize = cEnds[c] - cStarts[c]
                        val cD = 1000.0 / max(80.0, cMedZ[c])
                        val centerWeight = exp(-MIDDLE_GRAVITY_K * ef * ef)
                        val nearWeight = exp(-NEAR_ADVANTAGE_K * max(0.0, maxValidClusterD - cD))
                        val protWeight = 0.45 + 0.55 * min(1.0, cMaxProt[c] / 50.0)
                        val sizeWeight = 0.70 + 0.30 * min(1.0, cSize / 25.0)
                        val continuityWeight = if (
                            preferredDiopters.isFinite() &&
                            preferredDiopters > 0.15 &&
                            abs(cD - preferredDiopters) <= CONTINUITY_TOL_D
                        ) CONTINUITY_BONUS else 1.0
                        val score = centerWeight * nearWeight * protWeight * sizeWeight * continuityWeight
                        if (score > bestScore) {
                            bestScore = score
                            bestC = c
                        }
                    }
                    if (bestC >= 0) {
                        val bStart = cStarts[bestC]
                        val bLen = cEnds[bestC] - bStart
                        val winIdx = IntArray(bLen) { protIdx[bStart + it] }
                        val reading = buildMiddleWeightedReading(
                            indices = winIdx, count = bLen,
                            ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                            mode = DetectionMode.OBJECT_BREAK,
                            maxDiopters = maxDiopters,
                            maxProtrusionMm = cMaxProt[bestC].toFloat(),
                        )
                        if (reading != null) return reading
                    }
                }
            }

            // 5. Case B: The contiguous foreground line ITSELF sits in front of a receding wall
            //    (as long as that foreground line isn't trapped strictly in the extreme laser edge).
            if (behindCount >= 6 && coreInlN >= 4) {
                if (coreMeanEdgeFrac <= MAX_CLUSTER_EDGE_FRAC) {
                    return buildMiddleWeightedReading(
                        indices = coreInlIdx, count = coreInlN,
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                        mode = DetectionMode.OBJECT_BREAK,
                        maxDiopters = maxDiopters,
                        maxProtrusionMm = 0f,
                    )
                }
                // Edge-only foreground rail in front of an interior wall: focus on the interior wall.
                return buildMiddleWeightedReading(
                    indices = behindIdx, count = behindCount,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                    mode = DetectionMode.FLAT_LINE,
                    maxDiopters = maxDiopters,
                    maxProtrusionMm = 0f,
                )
            }

            // 6. Case C: Pure clean flat straight line (empty wall or bare desk — no interior break).
            //    Prefer interior core points so focus stays anchored calmly to the middle of the laser.
            val flatIdx: IntArray
            val flatCount: Int
            if (coreInlN >= 4 && coreMeanEdgeFrac <= MAX_CLUSTER_EDGE_FRAC) {
                flatIdx = coreInlIdx
                flatCount = coreInlN
            } else {
                val interior = IntArray(n)
                var interiorN = 0
                for (k in 0 until n) {
                    if (edgeFracs[k] <= MAX_CLUSTER_EDGE_FRAC) interior[interiorN++] = k
                }
                if (interiorN >= 4) {
                    flatIdx = interior
                    flatCount = interiorN
                } else {
                    flatIdx = IntArray(n) { it }
                    flatCount = n
                }
            }
            return buildMiddleWeightedReading(
                indices = flatIdx, count = flatCount,
                ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, scratch = scratch,
                mode = DetectionMode.FLAT_LINE,
                maxDiopters = maxDiopters,
                maxProtrusionMm = 0f,
            )
        }

        /**
         * Summarizes a winning object cluster or line segment by pulling focus to its **most
         * central points along the laser** (lowest `edgeFrac`), using their median depth `z` and
         * mean pixel `(readU, readV)`, while reporting the segment's full `(spanU0, spanV0 -> spanU1, spanV1)`.
         */
        private fun buildMiddleWeightedReading(
            indices: IntArray,
            count: Int,
            ss: DoubleArray,
            zs: DoubleArray,
            us: FloatArray,
            vs: FloatArray,
            edgeFracs: DoubleArray,
            scratch: DoubleArray,
            mode: DetectionMode,
            maxDiopters: Float,
            maxProtrusionMm: Float,
        ): SpotReading? {
            if (count < 3) return null
            val order = indices.copyOf(count)
            sortIndicesBy(order, 0, count, edgeFracs)
            val pickCount = max(3, min(16, count / 3)).coerceAtMost(count)
            var sumU = 0f
            var sumV = 0f
            for (k in 0 until pickCount) {
                val idx = order[k]
                scratch[k] = zs[idx]
                sumU += us[idx]
                sumV += vs[idx]
            }
            scratch.sort(0, pickCount)
            val zMedMm = scratch[pickCount / 2]

            var minS = Double.POSITIVE_INFINITY
            var maxS = Double.NEGATIVE_INFINITY
            var u0 = Float.NaN; var v0 = Float.NaN
            var u1 = Float.NaN; var v1 = Float.NaN
            for (k in 0 until count) {
                val idx = indices[k]
                val sv = ss[idx]
                if (sv < minS) { minS = sv; u0 = us[idx]; v0 = vs[idx] }
                if (sv > maxS) { maxS = sv; u1 = us[idx]; v1 = vs[idx] }
            }

            val zM = (zMedMm * 0.001).toFloat()
            val diopters = (1f / zM.coerceAtLeast(0.08f)).coerceIn(0.15f, maxDiopters)
            return SpotReading(
                diopters = diopters,
                distanceM = zM,
                pointCount = count,
                readU = sumU / pickCount,
                readV = sumV / pickCount,
                mode = mode,
                spanU0 = u0,
                spanV0 = v0,
                spanU1 = u1,
                spanV1 = v1,
                maxProtrusionMm = maxProtrusionMm,
            )
        }

        private fun medianOfKeys(
            indices: IntArray,
            start: Int,
            endExclusive: Int,
            keys: DoubleArray,
            scratch: DoubleArray,
        ): Double {
            val len = endExclusive - start
            for (i in 0 until len) scratch[i] = keys[indices[start + i]]
            scratch.sort(0, len)
            return scratch[len / 2]
        }

        /** Allocation-free iterative quicksort with insertion-sort cutoff for sorting index slices by [keys]. */
        private fun sortIndicesBy(order: IntArray, start: Int, endExclusive: Int, keys: DoubleArray) {
            if (endExclusive - start <= 1) return
            val stackLo = IntArray(64)
            val stackHi = IntArray(64)
            var top = 0
            stackLo[0] = start
            stackHi[0] = endExclusive - 1
            while (top >= 0) {
                val lo = stackLo[top]
                val hi = stackHi[top]
                top--
                if (hi - lo <= 16) {
                    for (i in (lo + 1)..hi) {
                        val keyIdx = order[i]
                        val keyVal = keys[keyIdx]
                        var j = i - 1
                        while (j >= lo && keys[order[j]] > keyVal) {
                            order[j + 1] = order[j]
                            j--
                        }
                        order[j + 1] = keyIdx
                    }
                    continue
                }
                val mid = (lo + hi) ushr 1
                val pivot = keys[order[mid]]
                var i = lo
                var j = hi
                while (i <= j) {
                    while (keys[order[i]] < pivot) i++
                    while (keys[order[j]] > pivot) j--
                    if (i <= j) {
                        val tmp = order[i]
                        order[i] = order[j]
                        order[j] = tmp
                        i++
                        j--
                    }
                }
                // Push larger partition first so stack depth is strictly O(log N).
                val leftSize = j - lo
                val rightSize = hi - i
                if (leftSize > rightSize) {
                    if (lo < j) { top++; stackLo[top] = lo; stackHi[top] = j }
                    if (i < hi) { top++; stackLo[top] = i; stackHi[top] = hi }
                } else {
                    if (i < hi) { top++; stackLo[top] = i; stackHi[top] = hi }
                    if (lo < j) { top++; stackLo[top] = lo; stackHi[top] = j }
                }
            }
        }
    }
}
