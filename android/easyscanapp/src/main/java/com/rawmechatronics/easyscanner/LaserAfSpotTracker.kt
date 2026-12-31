package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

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
        /** Median 3D world-space anchor of the winning object cluster (metres, NaN if pre-VIO). */
        val worldX: Double = Double.NaN,
        val worldY: Double = Double.NaN,
        val worldZ: Double = Double.NaN,
        val sourceTag: String = "",
    )

    /** Live UI snapshot rendered by [OverlayView] right on the detected laser object break. */
    data class HudState(
        val hasFocus: Boolean = false,
        val hasLaser: Boolean = false,
        val mode: DetectionMode = DetectionMode.NONE,
        val holdingJump: Boolean = false,
        /** True when a big focus jump was outright rejected during active scanning (never times out). */
        val rejectedJump: Boolean = false,
        /** True during active capture when focus is changing faster than safe scan tracking speed. */
        val focusTooFast: Boolean = false,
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
        /** True when focus is smoothly held on the last confirmed 3D object world point via live VIO. */
        val vioHolding: Boolean = false,
    )

    /**
     * Lightweight online world-space dominant background-plane learner for **immovable / box-free**
     * objects (horizontal desks, tilted tables, OR vertical walls — arbitrary 3D orientation).
     * Converges within ~1 second of live laser sweeps via deterministic 80-iter RANSAC + 3x3 Jacobi SVD.
     */
    class OnlineWorldPlaneLearner {
        data class Plane3D(val nx: Double, val ny: Double, val nz: Double, val d: Double) {
            fun signedDistMeters(wx: Double, wy: Double, wz: Double): Double =
                nx * wx + ny * wy + nz * wz + d
        }

        private val wxs = DoubleArray(MAX_BUFFER_PTS)
        private val wys = DoubleArray(MAX_BUFFER_PTS)
        private val wzs = DoubleArray(MAX_BUFFER_PTS)
        private var count = 0
        private var frameTick = 0
        private var lastFitCount = 0

        @Volatile
        var plane: Plane3D? = null
            private set

        fun reset() {
            count = 0
            frameTick = 0
            lastFitCount = 0
            plane = null
        }

        fun feedCameraPoints(laserCamMm: FloatArray, pointCount: Int, worldPose: RigidPose) {
            if (count >= MAX_BUFFER_PTS || pointCount < 6 || laserCamMm.size < pointCount * 3) return
            val tick = frameTick++
            if (tick % SAMPLE_FRAME_STRIDE != 0) return

            val r = worldPose.r
            val t = worldPose.t
            var i = 0
            while (i < pointCount && count < MAX_BUFFER_PTS) {
                val x = laserCamMm[i * 3].toDouble()
                val y = laserCamMm[i * 3 + 1].toDouble()
                val z = laserCamMm[i * 3 + 2].toDouble()
                if (x.isFinite() && y.isFinite() && z.isFinite() && z in 80.0..1200.0) {
                    val dx = x * 0.001 - t[0]
                    val dy = y * 0.001 - t[1]
                    val dz = z * 0.001 - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                        wxs[count] = wx
                        wys[count] = wy
                        wzs[count] = wz
                        count++
                    }
                }
                i += SAMPLE_PT_STRIDE
            }

            if (count >= MIN_FIT_PTS && (lastFitCount == 0 || count - lastFitCount >= FIT_MILESTONE_STEP || count == MAX_BUFFER_PTS)) {
                lastFitCount = count
                fitPlaneLocked(count)
            }
        }

        internal fun feedWorldPointsDirect(xs: DoubleArray, ys: DoubleArray, zs: DoubleArray, n: Int) {
            val take = min(n, MAX_BUFFER_PTS - count).coerceAtLeast(0)
            for (i in 0 until take) {
                if (xs[i].isFinite() && ys[i].isFinite() && zs[i].isFinite()) {
                    wxs[count] = xs[i]
                    wys[count] = ys[i]
                    wzs[count] = zs[i]
                    count++
                }
            }
            if (count >= MIN_FIT_PTS) {
                lastFitCount = count
                fitPlaneLocked(count)
            }
        }

        private fun fitPlaneLocked(n: Int) {
            var rng = 0x2545F4914F6CDD1DUL.toLong() xor (n.toLong() shl 11)
            fun nextInt(bound: Int): Int {
                rng = rng * 6364136223846793005L + 1442695040888963407L
                return ((rng ushr 17) % bound).toInt()
            }
            var bestCount = 0
            var bestNx = 0.0; var bestNy = 0.0; var bestNz = 1.0; var bestD = 0.0
            for (iter in 0 until ONLINE_RANSAC_ITERS) {
                val i0 = nextInt(n)
                val i1 = nextInt(n)
                val i2 = nextInt(n)
                if (i0 == i1 || i1 == i2 || i0 == i2) continue
                val ax = wxs[i1] - wxs[i0]; val ay = wys[i1] - wys[i0]; val az = wzs[i1] - wzs[i0]
                val bx = wxs[i2] - wxs[i0]; val by = wys[i2] - wys[i0]; val bz = wzs[i2] - wzs[i0]
                var nx = ay * bz - az * by
                var ny = az * bx - ax * bz
                var nz = ax * by - ay * bx
                val len = sqrt(nx * nx + ny * ny + nz * nz)
                if (len < 1e-6) continue
                nx /= len; ny /= len; nz /= len
                val d = -(nx * wxs[i0] + ny * wys[i0] + nz * wzs[i0])
                var inl = 0
                for (k in 0 until n) {
                    if (abs(nx * wxs[k] + ny * wys[k] + nz * wzs[k] + d) <= ONLINE_INLIER_THRESH_M) inl++
                }
                if (inl > bestCount) {
                    bestCount = inl
                    bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
                }
            }
            val minReq = max(60, (n * 35) / 100)
            if (bestCount < minReq) return
            val inlIdx = IntArray(n)
            var inlN = 0
            for (k in 0 until n) {
                if (abs(bestNx * wxs[k] + bestNy * wys[k] + bestNz * wzs[k] + bestD) <= ONLINE_INLIER_THRESH_M) {
                    inlIdx[inlN++] = k
                }
            }
            if (inlN < minReq) return
            val refined = PreScanTableSurface.refinePlaneJacobi(
                wxs, wys, wzs, inlIdx, inlN, enforcePositiveZ = false,
            ) ?: doubleArrayOf(bestNx, bestNy, bestNz, bestD)
            if (refined[0].isFinite() && refined[1].isFinite() && refined[2].isFinite() && refined[3].isFinite()) {
                plane = Plane3D(refined[0], refined[1], refined[2], refined[3])
            }
        }

        /** Reusable scratch arrays for zero-allocation 60 Hz [detectObjectBreak] calls. */
    class DetectScratch {
        internal var xs = DoubleArray(0)
        internal var ys = DoubleArray(0)
        internal var zs = DoubleArray(0)
        internal var us = FloatArray(0)
        internal var vs = FloatArray(0)
        internal var wxs = DoubleArray(0)
        internal var wys = DoubleArray(0)
        internal var wzs = DoubleArray(0)
        internal var edgeFracs = DoubleArray(0)
        internal var scratch = DoubleArray(0)
        internal var hRaw = DoubleArray(0)
        internal var idxA = IntArray(0)
        internal var idxB = IntArray(0)
        internal var runStarts = IntArray(0)
        internal var runEnds = IntArray(0)
        internal var runMedZ = DoubleArray(0)
        internal var runMeanEf = DoubleArray(0)
        internal var protIdx = IntArray(0)
        internal var protByPt = DoubleArray(0)
        internal var concaveIdx = IntArray(0)
        internal var concaveByPt = DoubleArray(0)
        internal var behindIdx = IntArray(0)
        internal var cStarts = IntArray(0)
        internal var cEnds = IntArray(0)
        internal var cMeanEf = DoubleArray(0)
        internal var cMedZ = DoubleArray(0)
        internal var cMaxProt = DoubleArray(0)
        internal var winIdx = IntArray(0)
        internal var order = IntArray(0)
        internal val stackLo = IntArray(64)
        internal val stackHi = IntArray(64)

        internal fun ensure(minCap: Int, needWorld: Boolean) {
            if (xs.size < minCap) {
                val cap = max(minCap, 2048)
                xs = DoubleArray(cap)
                ys = DoubleArray(cap)
                zs = DoubleArray(cap)
                us = FloatArray(cap)
                vs = FloatArray(cap)
                edgeFracs = DoubleArray(cap)
                scratch = DoubleArray(cap)
                hRaw = DoubleArray(cap)
                idxA = IntArray(cap)
                idxB = IntArray(cap)
                runStarts = IntArray(cap)
                runEnds = IntArray(cap)
                runMedZ = DoubleArray(cap)
                runMeanEf = DoubleArray(cap)
                protIdx = IntArray(cap)
                protByPt = DoubleArray(cap)
                concaveIdx = IntArray(cap)
                concaveByPt = DoubleArray(cap)
                behindIdx = IntArray(cap)
                cStarts = IntArray(cap)
                cEnds = IntArray(cap)
                cMeanEf = DoubleArray(cap)
                cMedZ = DoubleArray(cap)
                cMaxProt = DoubleArray(cap)
                winIdx = IntArray(cap)
                order = IntArray(cap)
            }
            if (needWorld && wxs.size < minCap) {
                val cap = max(minCap, 2048)
                wxs = DoubleArray(cap)
                wys = DoubleArray(cap)
                wzs = DoubleArray(cap)
            }
        }
    }

    companion object {
        private val threadScratch = ThreadLocal.withInitial { DetectScratch() }
            private const val MAX_BUFFER_PTS = 600
            private const val MIN_FIT_PTS = 150
            private const val FIT_MILESTONE_STEP = 150
            private const val SAMPLE_FRAME_STRIDE = 3
            private const val SAMPLE_PT_STRIDE = 10
            private const val ONLINE_RANSAC_ITERS = 80
            private const val ONLINE_INLIER_THRESH_M = 0.004
        }
    }

    @Volatile
    var hudState: HudState = HudState()
        private set

    /**
     * Optional Dual-Pixel PDAF `Z_true -> D_cmd` map so Live Laser AF commands true sharp focus
     * on `APPROXIMATE`-calibrated VCM lenses while keeping HUD distances in real metric cm.
     */
    @Volatile
    var focusDistanceMap: FocusIntrinsicsModel.FocusDistanceMap? = null

    @Volatile
    private var smoothedD: Double = Double.NaN
    private var pendingJumpD: Double = Double.NaN
    private var pendingJumpStartMs: Long = 0L
    private var lastLaserSeenMs: Long = 0L
    private var lastUpdateMs: Long = 0L
    private var prevTargetD: Double = Double.NaN
    private var focusRateEmaDPerSec: Double = 0.0
    private var focusTooFastUntilMs: Long = 0L

    /** Online world-space background-plane learner for immovable / box-free scans. */
    private val onlinePlaneLearner = OnlineWorldPlaneLearner()
    val onlineBackgroundPlane: OnlineWorldPlaneLearner.Plane3D?
        get() = onlinePlaneLearner.plane

    private var hasSeenObjectBreak: Boolean = false
    private var lastObjWorldX: Double = Double.NaN
    private var lastObjWorldY: Double = Double.NaN
    private var lastObjWorldZ: Double = Double.NaN
    private var nearStreakCount: Int = 0
    private var nearStreakMinD: Double = 0.0
    private var nearStreakMaxD: Double = 0.0
    private var nearStreakLastMs: Long = 0L
    private var boxEmptySinceMs: Long = 0L

    /** Latest tracked focus diopters (`Double.NaN` before initial lock), used for cluster continuity. */
    val currentDiopters: Double
        get() = smoothedD

    fun feedOnlineBackgroundPlane(laserCamMm: FloatArray, pointCount: Int, worldPose: RigidPose) {
        onlinePlaneLearner.feedCameraPoints(laserCamMm, pointCount, worldPose)
    }

    /**
     * True when a boxed scan has NEVER seen an object >= 4.5 mm tall for >= 600 ms (e.g. flat PCB
     * or coin lying inside the 3D Box), enabling graceful flat-surface focus acquisition.
     */
    fun shouldAllowFlatBoxFallback(nowMs: Long): Boolean =
        !hasSeenObjectBreak && boxEmptySinceMs > 0L && (nowMs - boxEmptySinceMs) >= FLAT_BOX_FALLBACK_MS

    fun reset() {
        smoothedD = Double.NaN
        pendingJumpD = Double.NaN
        pendingJumpStartMs = 0L
        lastLaserSeenMs = 0L
        lastUpdateMs = 0L
        prevTargetD = Double.NaN
        focusRateEmaDPerSec = 0.0
        focusTooFastUntilMs = 0L
        hasSeenObjectBreak = false
        lastObjWorldX = Double.NaN
        lastObjWorldY = Double.NaN
        lastObjWorldZ = Double.NaN
        nearStreakCount = 0
        nearStreakMinD = 0.0
        nearStreakMaxD = 0.0
        nearStreakLastMs = 0L
        boxEmptySinceMs = 0L
        onlinePlaneLearner.reset()
        hudState = HudState()
    }

    private fun recordObjectWorldAnchor(reading: SpotReading) {
        if (reading.worldX.isFinite() && reading.worldY.isFinite() && reading.worldZ.isFinite()) {
            lastObjWorldX = reading.worldX
            lastObjWorldY = reading.worldY
            lastObjWorldZ = reading.worldZ
        }
    }

    private fun computeVioHoldCmdDiopters(
        worldPose: RigidPose?,
        clampDiopters: (Double) -> Double,
    ): Double {
        if (worldPose == null || !hasSeenObjectBreak) return Double.NaN
        if (!lastObjWorldX.isFinite() || !lastObjWorldY.isFinite() || !lastObjWorldZ.isFinite()) return Double.NaN
        val pc = worldPose.worldToCamera(lastObjWorldX, lastObjWorldY, lastObjWorldZ)
        val zCamM = pc[2]
        if (!zCamM.isFinite() || zCamM !in 0.10..1.20) return Double.NaN
        val trueD = 1.0 / zCamM
        val rawCmd = focusDistanceMap?.commandDioptersForTrueD(trueD, maxDiopters = 14.0) ?: trueD
        val clamped = clampDiopters(rawCmd)
        return if (clamped.isFinite() && clamped > 0.15) clamped else Double.NaN
    }

    private fun applyVioHoldStep(vioCmdD: Double, dtSec: Double): Boolean {
        if (!vioCmdD.isFinite() || !smoothedD.isFinite()) return false
        val dd = vioCmdD - smoothedD
        if (abs(dd) >= VIO_HOLD_DEADBAND_D) {
            val maxStep = VIO_HOLD_SLEW_D_PER_SEC * dtSec
            smoothedD += (dd * 0.35).coerceIn(-maxStep, maxStep)
        }
        return true
    }

    private fun commandDioptersToTrueCm(cmdD: Double): Int {
        if (!cmdD.isFinite() || cmdD <= 0.05) return 0
        val distM = focusDistanceMap?.trueDistanceMForCommandD(cmdD) ?: (1.0 / cmdD)
        return if (distM.isFinite() && distM > 0.05) (distM * 100.0).roundToInt() else 0
    }

    /**
     * Advances the Laser AF state machine with the latest [reading] (or `null` when no valid
     * foreground laser stripe is visible) at monotonic time [nowMs].
     *
     * When [worldPose] is provided and a 3D object break has been confirmed, sweeping off the
     * object onto the table/background (or out of the 3D Box) smoothly holds focus pinned to the
     * last confirmed 3D object world point using live VIO camera motion instead of chasing the desk.
     *
     * Returns the target diopter to push to the camera, or `Float.NaN` if no focus has been
     * established yet.
     */
    fun update(
        reading: SpotReading?,
        nowMs: Long,
        scanning: Boolean = false,
        worldPose: RigidPose? = null,
        clampDiopters: (Double) -> Double = { it.coerceIn(0.25, 10.0) },
    ): Float {
        if (reading == null || !reading.diopters.isFinite() || reading.diopters <= 0.15f) {
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            nearStreakCount = 0
            if (!hasSeenObjectBreak && boxEmptySinceMs == 0L) {
                boxEmptySinceMs = nowMs
            }
            val hasCur = smoothedD.isFinite() && smoothedD > 0.15
            var vioHoldActive = false
            if (hasCur && scanning && hasSeenObjectBreak) {
                val vioCmdD = computeVioHoldCmdDiopters(worldPose, clampDiopters)
                if (vioCmdD.isFinite()) {
                    val rawDtMs = if (lastUpdateMs > 0L) (nowMs - lastUpdateMs).coerceAtLeast(1L) else 17L
                    val dtSec = rawDtMs.coerceIn(1L, 250L) * 0.001
                    lastUpdateMs = nowMs
                    vioHoldActive = applyVioHoldStep(vioCmdD, dtSec)
                }
            }
            val lostMs = if (lastLaserSeenMs > 0L) (nowMs - lastLaserSeenMs).coerceAtLeast(0L) else Long.MAX_VALUE
            hudState = HudState(
                hasFocus = hasCur,
                hasLaser = false,
                mode = DetectionMode.NONE,
                holdingJump = vioHoldActive,
                jumpProgress = 0f,
                focusCm = if (hasCur) commandDioptersToTrueCm(smoothedD) else 0,
                pendingCm = 0,
                laserLostMs = lostMs,
                clampedRange = false,
                rawCm = 0,
                vioHolding = vioHoldActive,
            )
            return if (hasCur) smoothedD.toFloat() else Float.NaN
        }

        val rawTrueD = reading.diopters.toDouble()
        val rawCmdD = focusDistanceMap?.commandDioptersForTrueD(rawTrueD, maxDiopters = 14.0) ?: rawTrueD
        if (!rawCmdD.isFinite() || rawCmdD <= 0.15) {
            return if (smoothedD.isFinite()) smoothedD.toFloat() else Float.NaN
        }
        val targetD = clampDiopters(rawCmdD)
        if (!targetD.isFinite() || targetD <= 0.15) {
            return if (smoothedD.isFinite()) smoothedD.toFloat() else Float.NaN
        }
        lastLaserSeenMs = nowMs
        val isClamped = abs(targetD - rawCmdD) > 0.25
        val rawCmVal = if (reading.distanceM.isFinite() && reading.distanceM > 0.05f) {
            (reading.distanceM * 100f).roundToInt()
        } else {
            (100.0 / rawTrueD).roundToInt()
        }

        // First acquisition locks immediately so the lens is sharp right away.
        if (!smoothedD.isFinite()) {
            smoothedD = targetD
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            nearStreakCount = 0
            lastUpdateMs = nowMs
            prevTargetD = targetD
            focusRateEmaDPerSec = 0.0
            focusTooFastUntilMs = 0L
            if (reading.mode == DetectionMode.OBJECT_BREAK) {
                hasSeenObjectBreak = true
                boxEmptySinceMs = 0L
                recordObjectWorldAnchor(reading)
            }
            hudState = HudState(
                hasFocus = true,
                hasLaser = true,
                mode = reading.mode,
                holdingJump = false,
                rejectedJump = false,
                focusTooFast = false,
                jumpProgress = 0f,
                focusCm = commandDioptersToTrueCm(smoothedD),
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
                vioHolding = false,
            )
            return smoothedD.toFloat()
        }

        val rawDtMs = if (lastUpdateMs > 0L) (nowMs - lastUpdateMs).coerceAtLeast(1L) else 17L
        val dtSec = rawDtMs.coerceIn(1L, 250L) * 0.001
        lastUpdateMs = nowMs
        if (!scanning) {
            prevTargetD = targetD
            focusRateEmaDPerSec = 0.0
            focusTooFastUntilMs = 0L
            nearStreakCount = 0
        } else if (rawDtMs > 300L) {
            focusRateEmaDPerSec = 0.0
        }

        val deltaD = targetD - smoothedD // negative = jumping farther (e.g. 25 cm -> 50 cm)
        val isFarJump = -deltaD >= farJumpDiopterThresh
        val isNearJump = deltaD >= nearJumpDiopterThresh

        // Asymmetric "off-object" gate during active scanning: once an object break has been locked,
        // ANY FLAT_LINE reading >= 0.15 D farther than current focus holds (and tracks VIO world
        // anchor if available) instead of chasing a table or wall 0.3–0.8 D behind the object.
        if (scanning && reading.mode == DetectionMode.FLAT_LINE && hasSeenObjectBreak && -deltaD >= ASYMMETRIC_FLAT_HOLD_D) {
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            nearStreakCount = 0
            val vioCmdD = computeVioHoldCmdDiopters(worldPose, clampDiopters)
            val vioHoldActive = applyVioHoldStep(vioCmdD, dtSec)
            if (isFarJump) {
                focusTooFastUntilMs = nowMs + FOCUS_TOO_FAST_HOLD_MS
            }
            hudState = HudState(
                hasFocus = true,
                hasLaser = true,
                mode = reading.mode,
                holdingJump = true,
                rejectedJump = isFarJump,
                focusTooFast = isFarJump,
                jumpProgress = 0f,
                focusCm = commandDioptersToTrueCm(smoothedD),
                pendingCm = commandDioptersToTrueCm(targetD),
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
                vioHolding = vioHoldActive,
            )
            return smoothedD.toFloat()
        }

        if (isFarJump || isNearJump) {
            // During active scanning:
            // - Far jumps are ALWAYS outright rejected (and held via VIO 3D world point when available).
            // - Near jumps reject 1..3-frame reflection glitches, while a sustained genuine closer
            //   OBJECT_BREAK (>= 4 consecutive frames within 0.35 D) smoothly glides forward so focus
            //   never gets permanently trapped behind the object!
            if (scanning) {
                pendingJumpD = Double.NaN
                pendingJumpStartMs = 0L
                if (isNearJump && reading.mode == DetectionMode.OBJECT_BREAK) {
                    val contiguous = nearStreakCount > 0 && (nowMs - nearStreakLastMs) in 1L..NEAR_STREAK_MAX_GAP_MS
                    if (contiguous) {
                        val nextMin = min(nearStreakMinD, targetD)
                        val nextMax = max(nearStreakMaxD, targetD)
                        if (nextMax - nextMin <= NEAR_STREAK_MAX_SPREAD_D) {
                            nearStreakCount++
                            nearStreakMinD = nextMin
                            nearStreakMaxD = nextMax
                            nearStreakLastMs = nowMs
                        } else {
                            nearStreakCount = 1
                            nearStreakMinD = targetD
                            nearStreakMaxD = targetD
                            nearStreakLastMs = nowMs
                        }
                    } else {
                        nearStreakCount = 1
                        nearStreakMinD = targetD
                        nearStreakMaxD = targetD
                        nearStreakLastMs = nowMs
                    }
                    if (nearStreakCount >= NEAR_STREAK_REQUIRED_FRAMES) {
                        hasSeenObjectBreak = true
                        boxEmptySinceMs = 0L
                        recordObjectWorldAnchor(reading)
                        prevTargetD = targetD
                        val maxStep = NEAR_RECOVERY_SLEW_D_PER_SEC * dtSec
                        smoothedD += (deltaD * 0.55).coerceIn(-maxStep, maxStep)
                        hudState = HudState(
                            hasFocus = true,
                            hasLaser = true,
                            mode = reading.mode,
                            holdingJump = false,
                            rejectedJump = false,
                            focusTooFast = nowMs <= focusTooFastUntilMs,
                            jumpProgress = 0f,
                            focusCm = commandDioptersToTrueCm(smoothedD),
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
                            vioHolding = false,
                        )
                        return smoothedD.toFloat()
                    }
                } else {
                    nearStreakCount = 0
                }
                val vioHoldActive = if (isFarJump) {
                    applyVioHoldStep(computeVioHoldCmdDiopters(worldPose, clampDiopters), dtSec)
                } else false
                focusTooFastUntilMs = nowMs + FOCUS_TOO_FAST_HOLD_MS
                hudState = HudState(
                    hasFocus = true,
                    hasLaser = true,
                    mode = reading.mode,
                    holdingJump = true,
                    rejectedJump = true,
                    focusTooFast = true,
                    jumpProgress = 0f,
                    focusCm = commandDioptersToTrueCm(smoothedD),
                    pendingCm = commandDioptersToTrueCm(targetD),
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
                    vioHolding = vioHoldActive,
                )
                return smoothedD.toFloat()
            }

            // Idle preview (before Start Scan): hold briefly so deliberate re-framing to a different
            // object still works, while brief slips off an edge never jerk focus away.
            val requiredDelayMs = when {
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
                    rejectedJump = false,
                    focusTooFast = false,
                    jumpProgress = progress,
                    focusCm = commandDioptersToTrueCm(smoothedD),
                    pendingCm = commandDioptersToTrueCm(pendingJumpD),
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
                    vioHolding = false,
                )
                return smoothedD.toFloat()
            }
            val glideAlpha = if (isFarJump) 0.26 else 0.48
            smoothedD = smoothedD * (1.0 - glideAlpha) + pendingJumpD * glideAlpha
            if (reading.mode == DetectionMode.OBJECT_BREAK) {
                hasSeenObjectBreak = true
                boxEmptySinceMs = 0L
                recordObjectWorldAnchor(reading)
            }
            if (abs(smoothedD - pendingJumpD) < min(farJumpDiopterThresh, nearJumpDiopterThresh) * 0.6) {
                pendingJumpD = Double.NaN
                pendingJumpStartMs = 0L
            }
        } else {
            pendingJumpD = Double.NaN
            pendingJumpStartMs = 0L
            nearStreakCount = 0
            if (reading.mode == DetectionMode.OBJECT_BREAK) {
                hasSeenObjectBreak = true
                boxEmptySinceMs = 0L
                recordObjectWorldAnchor(reading)
            }
            if (scanning) {
                if (prevTargetD.isFinite()) {
                    val instRate = abs(targetD - prevTargetD) / dtSec
                    focusRateEmaDPerSec = focusRateEmaDPerSec * 0.72 + min(instRate, 16.0) * 0.28
                }
                prevTargetD = targetD
                // During active scanning, keep tracking responsive with a light deadband and generous
                // slew cap so normal smooth hand motion never lags behind into the jump guard.
                if (abs(deltaD) >= SCAN_DEADBAND_D) {
                    val alpha = if (deltaD > 0.0) 0.55 else 0.42
                    val rawStep = deltaD * alpha
                    val maxStep = SCAN_MAX_SLEW_D_PER_SEC * dtSec
                    val slewSaturated = abs(rawStep) > maxStep && abs(deltaD) >= FOCUS_LAG_WARN_D
                    smoothedD += rawStep.coerceIn(-maxStep, maxStep)
                    if (slewSaturated || focusRateEmaDPerSec >= FOCUS_TOO_FAST_RATE_D_PER_SEC) {
                        focusTooFastUntilMs = nowMs + FOCUS_TOO_FAST_HOLD_MS
                    }
                }
            } else {
                val alpha = if (deltaD > 0.0) 0.60 else 0.45
                smoothedD = smoothedD * (1.0 - alpha) + targetD * alpha
            }
        }

        val tooFastNow = scanning && nowMs <= focusTooFastUntilMs
        hudState = HudState(
            hasFocus = true,
            hasLaser = true,
            mode = reading.mode,
            holdingJump = false,
            rejectedJump = false,
            focusTooFast = tooFastNow,
            jumpProgress = 0f,
            focusCm = commandDioptersToTrueCm(smoothedD),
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
            vioHolding = false,
        )
        return smoothedD.toFloat()
    }

    /** Reusable scratch arrays for zero-allocation 60 Hz [detectObjectBreak] calls. */
    class DetectScratch {
        internal var xs = DoubleArray(0)
        internal var ys = DoubleArray(0)
        internal var zs = DoubleArray(0)
        internal var us = FloatArray(0)
        internal var vs = FloatArray(0)
        internal var wxs = DoubleArray(0)
        internal var wys = DoubleArray(0)
        internal var wzs = DoubleArray(0)
        internal var edgeFracs = DoubleArray(0)
        internal var scratch = DoubleArray(0)
        internal var hRaw = DoubleArray(0)
        internal var idxA = IntArray(0)
        internal var idxB = IntArray(0)
        internal var runStarts = IntArray(0)
        internal var runEnds = IntArray(0)
        internal var runMedZ = DoubleArray(0)
        internal var runMeanEf = DoubleArray(0)
        internal var protIdx = IntArray(0)
        internal var protByPt = DoubleArray(0)
        internal var concaveIdx = IntArray(0)
        internal var concaveByPt = DoubleArray(0)
        internal var behindIdx = IntArray(0)
        internal var cStarts = IntArray(0)
        internal var cEnds = IntArray(0)
        internal var cMeanEf = DoubleArray(0)
        internal var cMedZ = DoubleArray(0)
        internal var cMaxProt = DoubleArray(0)
        internal var winIdx = IntArray(0)
        internal var order = IntArray(0)
        internal val stackLo = IntArray(64)
        internal val stackHi = IntArray(64)
        internal val nativeOutF = FloatArray(9)
        internal val nativeOutW = DoubleArray(3)
        internal val nativeOutI = IntArray(3)

        internal fun ensure(minCap: Int, needWorld: Boolean) {
            if (xs.size < minCap) {
                val cap = max(minCap, 2048)
                xs = DoubleArray(cap)
                ys = DoubleArray(cap)
                zs = DoubleArray(cap)
                us = FloatArray(cap)
                vs = FloatArray(cap)
                edgeFracs = DoubleArray(cap)
                scratch = DoubleArray(cap)
                hRaw = DoubleArray(cap)
                idxA = IntArray(cap)
                idxB = IntArray(cap)
                runStarts = IntArray(cap)
                runEnds = IntArray(cap)
                runMedZ = DoubleArray(cap)
                runMeanEf = DoubleArray(cap)
                protIdx = IntArray(cap)
                protByPt = DoubleArray(cap)
                concaveIdx = IntArray(cap)
                concaveByPt = DoubleArray(cap)
                behindIdx = IntArray(cap)
                cStarts = IntArray(cap)
                cEnds = IntArray(cap)
                cMeanEf = DoubleArray(cap)
                cMedZ = DoubleArray(cap)
                cMaxProt = DoubleArray(cap)
                winIdx = IntArray(cap)
                order = IntArray(cap)
            }
            if (needWorld && wxs.size < minCap) {
                val cap = max(minCap, 2048)
                wxs = DoubleArray(cap)
                wys = DoubleArray(cap)
                wzs = DoubleArray(cap)
            }
        }
    }

    companion object {
        private val threadScratch = ThreadLocal.withInitial { DetectScratch() }
        private val hasNativeAfDetector: Boolean by lazy {
            try {
                NativeLib.hasSuperVins
            } catch (_: Throwable) {
                false
            }
        }
        private val NATIVE_SOURCE_TAGS = arrayOf(
            "", "BOX+TBL", "BOX_FLAT", "PLANE", "STUB",
            "FALLBACK", "FLAT", "BREAK", "FG_CORE", "CONCAVE", "TBL",
        )
        /** Elapsed time without a valid 3D laser reading before warning the user that Laser AF lost tracking. */
        const val LASER_LOST_WARN_MS = 1500L
        /** Diopter drop threshold for a big distant jump (e.g. 25 cm / 4.0 D -> 33+ cm / <= 3.1 D). */
        const val DEFAULT_FAR_JUMP_DIOPTER_THRESH = 0.90
        /** Diopter rise threshold for a big near jump (e.g. 33 cm / 3.0 D -> 25 cm / >= 3.95 D). */
        const val DEFAULT_NEAR_JUMP_DIOPTER_THRESH = 0.95
        /** Maximum VCM focus slew rate during active scanning (diopters/sec). */
        const val SCAN_MAX_SLEW_D_PER_SEC = 4.5
        /** Small deadband during active scanning (diopters) so tiny surface ripples don't jitter VCM. */
        const val SCAN_DEADBAND_D = 0.03
        /** Raw laser focus-change rate (diopters/sec) that triggers the capture "Slow down" indicator. */
        const val FOCUS_TOO_FAST_RATE_D_PER_SEC = 4.0
        /** Minimum focus lag (diopters) while slew-saturated to trigger the capture "Slow down" indicator. */
        const val FOCUS_LAG_WARN_D = 0.35
        /** Hold duration (ms) for the "Slow down" indicator so it stays legible without lingering. */
        const val FOCUS_TOO_FAST_HOLD_MS = 450L
        /** Hold duration when slipping off an object onto a clean flat background line (idle preview). */
        const val DEFAULT_FLAT_FAR_JUMP_DELAY_MS = 2000L
        /** Hold duration when jumping farther onto another detected object break (idle preview). */
        const val DEFAULT_OBJECT_FAR_JUMP_DELAY_MS = 2000L
        /** Legacy constant retained for binary compatibility (scanning now outright rejects big jumps). */
        const val DEFAULT_SCANNING_FAR_JUMP_DELAY_MS = 5000L
        /** Brief glitch-filter hold before allowing a sudden jump much closer (idle preview). */
        const val DEFAULT_NEAR_JUMP_DELAY_MS = 350L
        /** Asymmetric off-object FLAT_LINE hold threshold during active scanning (diopters behind object). */
        const val ASYMMETRIC_FLAT_HOLD_D = 0.15
        /** Consecutive tight OBJECT_BREAK frames (~120 ms) required to recover from a big near jump. */
        const val NEAR_STREAK_REQUIRED_FRAMES = 4
        const val NEAR_STREAK_MAX_GAP_MS = 250L
        const val NEAR_STREAK_MAX_SPREAD_D = 0.35
        const val NEAR_RECOVERY_SLEW_D_PER_SEC = 5.0
        const val VIO_HOLD_SLEW_D_PER_SEC = 3.5
        const val VIO_HOLD_DEADBAND_D = 0.02
        private const val FLAT_BOX_FALLBACK_MS = 600L
        private const val JUMP_CONSISTENCY_D = 0.85

        /** Per-frame re-anchored foreground height threshold above table/background plane (metres). */
        const val FOREGROUND_HEIGHT_MIN_M = 0.0045
        /** Pre-scan table foreground floor (metres) after linear table-tilt subtraction. */
        private const val TABLE_FG_HEIGHT_MIN_M = 0.0050
        private const val TABLE_FG_PEAK_EXTRA_M = 0.0010
        private const val REANCHOR_WIDE_BAND_M = 0.025
        private const val REANCHOR_BAND_M = 0.012
        private const val REANCHOR_MIN_PTS = 25
        private const val TABLE_TILT_MAX_SLOPE = 0.08
        private const val BOX_AF_PAD_XY_M = 0.005
        private const val BOX_AF_PAD_Z_M = 0.010
        private const val FG_CLUSTER_EDGE_MAX = 0.78
        private const val FG_CLUSTER_GAP_MM = 25.0
        private const val CONCAVE_BRACKET_PAD_MM = 12.0
        private const val CONCAVE_MAX_DEPTH_MM = 120.0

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
            worldPose: RigidPose? = null,
            scanBox: TargetTracker3D.Anchor? = null,
            preScanTable: PreScanTableSurface? = null,
            onlinePlane: OnlineWorldPlaneLearner.Plane3D? = null,
            allowFlatFallbackWhenBoxEmpty: Boolean = false,
            scratchBuf: DetectScratch? = null,
        ): SpotReading? {
            if (pointCount < 4 || laserCamMm.size < pointCount * 3) return null
            if (!fx.isFinite() || !fy.isFinite() || fx <= 10.0 || fy <= 10.0) return null
            if (frameW <= 0 || frameH <= 0) return null

            // High-res (> 2048): run bit-exact native C++ port to eliminate 10-15 ms pre-scan
            // RANSAC and 1.3-2.5 ms rec=1 Kotlin loops while keeping <= 2048 100% untouched.
            if (max(frameW, frameH) > 2048 && hasNativeAfDetector) {
                val sb = scratchBuf ?: threadScratch.get()!!
                val outF = sb.nativeOutF
                val outW = sb.nativeOutW
                val outI = sb.nativeOutI
                val hit = NativeLib.nativeDetectLaserAfBreakHi(
                    laserCamMm = laserCamMm,
                    pointCount = pointCount,
                    fx = fx, fy = fy, cx = cx, cy = cy,
                    frameW = frameW, frameH = frameH,
                    maxDiopters = maxDiopters, maxDepthM = maxDepthM,
                    preferredDiopters = preferredDiopters,
                    hasWorldPose = worldPose != null,
                    worldPoseR9 = worldPose?.r,
                    worldPoseT3 = worldPose?.t,
                    hasScanBox = scanBox != null,
                    boxWx = scanBox?.wx ?: 0.0,
                    boxWy = scanBox?.wy ?: 0.0,
                    boxWz = scanBox?.wz ?: 0.0,
                    boxHalfX = scanBox?.halfX ?: 0.0,
                    boxHalfY = scanBox?.halfY ?: 0.0,
                    boxHalfZ = scanBox?.halfZ ?: 0.0,
                    boxYawRad = scanBox?.yawRad ?: 0.0,
                    hasPreScanTable = preScanTable != null,
                    tblNx = preScanTable?.nx ?: 0.0,
                    tblNy = preScanTable?.ny ?: 0.0,
                    tblNz = preScanTable?.nz ?: 0.0,
                    tblD = preScanTable?.d ?: 0.0,
                    hasOnlinePlane = onlinePlane != null,
                    plNx = onlinePlane?.nx ?: 0.0,
                    plNy = onlinePlane?.ny ?: 0.0,
                    plNz = onlinePlane?.nz ?: 0.0,
                    plD = onlinePlane?.d ?: 0.0,
                    allowFlatFallbackWhenBoxEmpty = allowFlatFallbackWhenBoxEmpty,
                    outFloats9 = outF,
                    outWorld3 = outW,
                    outInts3 = outI,
                )
                if (!hit) return null
                val mode = when (outI[0]) {
                    1 -> DetectionMode.OBJECT_BREAK
                    2 -> DetectionMode.FLAT_LINE
                    else -> DetectionMode.NONE
                }
                val tagIdx = outI[2]
                val tag = if (tagIdx in NATIVE_SOURCE_TAGS.indices) NATIVE_SOURCE_TAGS[tagIdx] else ""
                return SpotReading(
                    diopters = outF[0],
                    distanceM = outF[1],
                    pointCount = outI[1],
                    readU = outF[2],
                    readV = outF[3],
                    mode = mode,
                    spanU0 = outF[4],
                    spanV0 = outF[5],
                    spanU1 = outF[6],
                    spanV1 = outF[7],
                    maxProtrusionMm = outF[8],
                    worldX = outW[0],
                    worldY = outW[1],
                    worldZ = outW[2],
                    sourceTag = tag,
                )
            }

            val sb = scratchBuf ?: threadScratch.get()!!
            sb.ensure(pointCount, needWorld = worldPose != null)
            val maxZMm = maxDepthM.coerceIn(0.25f, 2.50f) * 1000.0
            val xs = sb.xs
            val ys = sb.ys
            val zs = sb.zs
            val us = sb.us
            val vs = sb.vs
            val wxs = if (worldPose != null) sb.wxs else null
            val wys = if (worldPose != null) sb.wys else null
            val wzs = if (worldPose != null) sb.wzs else null
            val wpR = worldPose?.r
            val wpT = worldPose?.t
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
                if (wpR != null && wpT != null && wxs != null && wys != null && wzs != null) {
                    val dx = x * 0.001 - wpT[0]
                    val dy = y * 0.001 - wpT[1]
                    val dz = z * 0.001 - wpT[2]
                    wxs[n] = wpR[0] * dx + wpR[3] * dy + wpR[6] * dz
                    wys[n] = wpR[1] * dx + wpR[4] * dy + wpR[7] * dz
                    wzs[n] = wpR[2] * dx + wpR[5] * dy + wpR[8] * dz
                }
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
            val edgeFracs = sb.edgeFracs
            var sumAllEdgeFrac = 0.0
            for (i in 0 until n) {
                val coord = if (verticalStripe) vs[i].toDouble() else us[i].toDouble()
                val ef = abs(coord - axisCenter) * invHalfAxis
                edgeFracs[i] = ef
                sumAllEdgeFrac += ef
            }
            val meanAllEdgeFrac = sumAllEdgeFrac / n
            val scratch = sb.scratch

            // ── Path A: Pre-Scan Table Lock (with or without 3D Scan Box) ──
            // Fits a robust 1D linear height baseline `h_bg(s) = m_h * (s - s0) + b_h` to the
            // pre-scanned table stripe so BOTH vertical VIO Z-drift (±25 mm) AND roll/pitch tilt
            // drift (up to ±4.5 deg across a wide desk) cancel to ~1 mm, preventing bare desk sweeps
            // from ever hijacking focus away from the object!
            if (wxs != null && wys != null && wzs != null && preScanTable != null) {
                val hRaw = sb.hRaw
                var wideN = 0
                for (k in 0 until n) {
                    val h = preScanTable.planeHeightMeters(wxs[k], wys[k], wzs[k])
                    hRaw[k] = h
                    if (abs(h) <= REANCHOR_WIDE_BAND_M) {
                        scratch[wideN++] = h
                    }
                }
                val h0 = if (wideN >= REANCHOR_MIN_PTS) {
                    scratch.sort(0, wideN)
                    scratch[((wideN - 1) * 30) / 100]
                } else 0.0

                val tblIdx = sb.protIdx
                val tblW = sb.protByPt
                var tblN = 0
                var sumSm = 0.0
                for (k in 0 until n) {
                    if (abs(hRaw[k] - h0) <= REANCHOR_BAND_M) {
                        tblIdx[tblN] = k
                        tblW[tblN] = 1.0
                        sumSm += ss[k] * 0.001
                        tblN++
                    }
                }
                var s0 = 0.0
                var mH = 0.0
                var bH = h0
                var tblMad = 0.0005
                if (tblN >= REANCHOR_MIN_PTS) {
                    s0 = sumSm / tblN
                    for (iter in 0 until 3) {
                        var sw = 0.0
                        var su = 0.0
                        var sh = 0.0
                        var suu = 0.0
                        var suh = 0.0
                        for (i in 0 until tblN) {
                            val k = tblIdx[i]
                            val u = ss[k] * 0.001 - s0
                            val h = hRaw[k]
                            val w = tblW[i]
                            sw += w
                            su += w * u
                            sh += w * h
                            suu += w * u * u
                            suh += w * u * h
                        }
                        val det = sw * suu - su * su
                        if (det > 1e-10 && sw > 1e-9) {
                            mH = ((sw * suh - su * sh) / det).coerceIn(-TABLE_TILT_MAX_SLOPE, TABLE_TILT_MAX_SLOPE)
                            bH = (sh - mH * su) / sw
                        } else if (sw > 1e-9) {
                            mH = 0.0
                            bH = sh / sw
                        }
                        for (i in 0 until tblN) {
                            val k = tblIdx[i]
                            val u = ss[k] * 0.001 - s0
                            scratch[i] = abs(hRaw[k] - (mH * u + bH))
                        }
                        scratch.sort(0, tblN)
                        val mad = max(0.0005, scratch[tblN / 2])
                        tblMad = mad
                        if (iter < 2) {
                            for (i in 0 until tblN) {
                                val k = tblIdx[i]
                                val u = ss[k] * 0.001 - s0
                                val res = hRaw[k] - (mH * u + bH)
                                tblW[i] = if (res > 2.5 * mad) 0.05 else 1.0 / max(mad, abs(res))
                            }
                        }
                    }
                }
                val fgThreshM = max(TABLE_FG_HEIGHT_MIN_M, min(0.012, 4.5 * tblMad))
                val fgPeakMinM = fgThreshM + TABLE_FG_PEAK_EXTRA_M

                val cYaw = if (scanBox != null && scanBox.yawRad != 0.0) cos(scanBox.yawRad) else 1.0
                val sYaw = if (scanBox != null && scanBox.yawRad != 0.0) sin(scanBox.yawRad) else 0.0
                val hxLim = if (scanBox != null) scanBox.halfX + BOX_AF_PAD_XY_M else 0.0
                val hyLim = if (scanBox != null) scanBox.halfY + BOX_AF_PAD_XY_M else 0.0
                val hzLim = if (scanBox != null) scanBox.halfZ + BOX_AF_PAD_Z_M else 0.0
                val fgIdx = sb.idxA
                var fgN = 0
                var maxFgHAdj = 0.0
                val inBoxIdx = if (allowFlatFallbackWhenBoxEmpty) sb.idxB else null
                var inBoxN = 0
                for (k in 0 until n) {
                    if (edgeFracs[k] > FG_CLUSTER_EDGE_MAX) continue
                    if (scanBox != null) {
                        val dz = wzs[k] - scanBox.wz
                        if (abs(dz) > hzLim) continue
                        val dx = wxs[k] - scanBox.wx
                        val dy = wys[k] - scanBox.wy
                        val lx = cYaw * dx + sYaw * dy
                        val ly = -sYaw * dx + cYaw * dy
                        if (abs(lx) > hxLim || abs(ly) > hyLim) continue
                    }
                    if (inBoxIdx != null) inBoxIdx[inBoxN++] = k
                    val hAdj = hRaw[k] - (mH * (ss[k] * 0.001 - s0) + bH)
                    if (hAdj >= fgThreshM) {
                        fgIdx[fgN++] = k
                        if (hAdj > maxFgHAdj) maxFgHAdj = hAdj
                    }
                }
                if (fgN >= 6 && maxFgHAdj >= fgPeakMinM) {
                    val reading = selectBestForegroundCluster(
                        candIdx = fgIdx, candN = fgN, minClusterSize = 6,
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs,
                        wxs = wxs, wys = wys, wzs = wzs, sb = sb,
                        preferredDiopters = preferredDiopters,
                        nearK = 1.0, continuityTolD = 0.75, continuityBonus = 1.45,
                        zPercentile = 0.40, maxDiopters = maxDiopters,
                        sourceTag = if (scanBox != null) "BOX+TBL" else "TBL",
                    )
                    if (reading != null) return reading
                }
                // Off-object (swept onto pre-scanned bare table or outside box): return null so
                // update() engages VIO 3D world-point hold — unless scanning an ultra-thin flat coin/PCB!
                if (allowFlatFallbackWhenBoxEmpty && inBoxIdx != null && inBoxN >= 6) {
                    return buildMiddleWeightedReading(
                        indices = inBoxIdx, count = inBoxN,
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                        mode = DetectionMode.FLAT_LINE, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                        wxs = wxs, wys = wys, wzs = wzs, sourceTag = "BOX_FLAT",
                    )
                }
                return null
            }

            // ── Path B: Immovable / Box-Free Mode with Learned Online Background Plane ──
            if (wxs != null && wys != null && wzs != null && scanBox == null && onlinePlane != null) {
                val hRaw = sb.hRaw
                var plCandN = 0
                for (k in 0 until n) {
                    val h = onlinePlane.signedDistMeters(wxs[k], wys[k], wzs[k])
                    hRaw[k] = h
                    if (abs(h) <= REANCHOR_BAND_M) {
                        scratch[plCandN++] = h
                    }
                }
                val hOff = if (plCandN >= REANCHOR_MIN_PTS) {
                    scratch.sort(0, plCandN)
                    scratch[plCandN / 2]
                } else 0.0

                val offIdx = sb.idxA
                var offN = 0
                for (k in 0 until n) {
                    if (edgeFracs[k] <= FG_CLUSTER_EDGE_MAX && abs(hRaw[k] - hOff) >= FOREGROUND_HEIGHT_MIN_M) {
                        offIdx[offN++] = k
                    }
                }
                if (offN >= 6) {
                    val reading = selectBestForegroundCluster(
                        candIdx = offIdx, candN = offN, minClusterSize = 5,
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs,
                        wxs = wxs, wys = wys, wzs = wzs, sb = sb,
                        preferredDiopters = preferredDiopters,
                        nearK = 1.1, continuityTolD = 0.85, continuityBonus = 1.35,
                        zPercentile = 0.35, maxDiopters = maxDiopters, sourceTag = "PLANE",
                    )
                    if (reading != null) return reading
                }
            }

            // Narrow stub (< 20 mm or < 8 pts): treat extreme-edge stubs as FLAT_LINE so they get
            // held by the 550 ms flat jump delay instead of snapping AF to the edge of the frame.
            if (sSpan < MIN_PAIR_SPAN_MM || n < 8) {
                val allIdx = sb.idxA
                for (k in 0 until n) allIdx[k] = k
                val stubMode = if (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC) {
                    DetectionMode.FLAT_LINE
                } else {
                    DetectionMode.OBJECT_BREAK
                }
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                    mode = stubMode, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                    wxs = wxs, wys = wys, wzs = wzs, sourceTag = "STUB",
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
                val allIdx = sb.idxA
                for (k in 0 until n) allIdx[k] = k
                val fbMode = if (meanAllEdgeFrac > MAX_SHORT_STUB_EDGE_FRAC) {
                    DetectionMode.FLAT_LINE
                } else {
                    DetectionMode.OBJECT_BREAK
                }
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                    mode = fbMode, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                    wxs = wxs, wys = wys, wzs = wzs, sourceTag = "FALLBACK",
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
            val rawInlIdx = sb.idxA
            var rawInlN = 0
            for (k in 0 until n) {
                val zPred = lineM * ss[k] + lineB
                if (abs(zs[k] - zPred) <= max(6.5, zPred * 0.016)) {
                    rawInlIdx[rawInlN++] = k
                }
            }
            if (rawInlN < 4) {
                val allIdx = sb.idxA
                for (k in 0 until n) allIdx[k] = k
                return buildMiddleWeightedReading(
                    indices = allIdx, count = n,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                    mode = DetectionMode.FLAT_LINE, maxDiopters = maxDiopters, maxProtrusionMm = 0f,
                    wxs = wxs, wys = wys, wzs = wzs, sourceTag = "FLAT",
                )
            }

            sortIndicesBy(rawInlIdx, 0, rawInlN, ss, sb.stackLo, sb.stackHi)

            // Partition sorted inliers into contiguous runs (gap <= 45 mm in s AND <= 45 mm in z).
            val runStarts = sb.runStarts
            val runEnds = sb.runEnds
            val runMedZ = sb.runMedZ
            val runMeanEf = sb.runMeanEf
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
            val coreInlIdx = sb.idxB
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

            // 3. Clamped protrusion + bracketed concave recess vs depth order: NEVER extrapolate a sloped line!
            val protIdx = sb.protIdx
            val protByPt = sb.protByPt
            var protN = 0
            val concaveIdx = sb.concaveIdx
            val concaveByPt = sb.concaveByPt
            var concaveN = 0
            val behindIdx = sb.behindIdx
            var behindCount = 0
            val canBracketConcave = (lineSMax - lineSMin) > CONCAVE_BRACKET_PAD_MM * 2.5
            for (k in 0 until n) {
                val sv = ss[k]
                val zv = zs[k]
                val zBg = lineM * sv + lineB
                // Tighter 3.8–9.5 mm break detector catches thin 5 mm flanges & fine features!
                val pth = max(3.8, min(9.5, max(lineMadMm * 3.0, zBg * 0.012)))
                val inSpan = sv >= (lineSMin - LINE_SPAN_PAD_MM) && sv <= (lineSMax + LINE_SPAN_PAD_MM)
                if (inSpan) {
                    val prot = zBg - zv
                    if (prot >= pth && zv <= lineZMax - 3.5) {
                        protIdx[protN++] = k
                        protByPt[k] = prot
                    } else if (-prot >= pth) {
                        val recess = -prot
                        val strictlyBracketed = canBracketConcave &&
                            sv >= (lineSMin + CONCAVE_BRACKET_PAD_MM) &&
                            sv <= (lineSMax - CONCAVE_BRACKET_PAD_MM)
                        if (strictlyBracketed && recess <= CONCAVE_MAX_DEPTH_MM && edgeFracs[k] <= MAX_CLUSTER_EDGE_FRAC) {
                            concaveIdx[concaveN++] = k
                            concaveByPt[k] = recess
                        } else if (recess >= max(18.0, zBg * 0.04)) {
                            behindIdx[behindCount++] = k
                        }
                    }
                } else {
                    val outPth = max(3.8, min(9.5, max(lineMadMm * 3.0, lineZMin * 0.012)))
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
                sortIndicesBy(protIdx, 0, protN, ss, sb.stackLo, sb.stackHi)
                val cStarts = sb.cStarts
                val cEnds = sb.cEnds
                val cMeanEf = sb.cMeanEf
                val cMedZ = sb.cMedZ
                val cMaxProt = sb.cMaxProt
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
                        val winIdx = sb.winIdx
                        System.arraycopy(protIdx, bStart, winIdx, 0, bLen)
                        val reading = buildMiddleWeightedReading(
                            indices = winIdx, count = bLen,
                            ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                            mode = DetectionMode.OBJECT_BREAK,
                            maxDiopters = maxDiopters,
                            maxProtrusionMm = cMaxProt[bestC].toFloat(),
                            wxs = wxs, wys = wys, wzs = wzs, sourceTag = "BREAK",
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
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                        mode = DetectionMode.OBJECT_BREAK,
                        maxDiopters = maxDiopters,
                        maxProtrusionMm = 0f,
                        wxs = wxs, wys = wys, wzs = wzs, sourceTag = "FG_CORE",
                    )
                }
                // Edge-only foreground rail in front of an interior wall: focus on the interior wall.
                return buildMiddleWeightedReading(
                    indices = behindIdx, count = behindCount,
                    ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                    mode = DetectionMode.FLAT_LINE,
                    maxDiopters = maxDiopters,
                    maxProtrusionMm = 0f,
                    wxs = wxs, wys = wys, wzs = wzs, sourceTag = "FLAT",
                )
            }

            // 5b. Case B2: Bracketed concave recess/groove carved inside a flat surface (wall on both sides).
            if (concaveN >= 5) {
                sortIndicesBy(concaveIdx, 0, concaveN, ss, sb.stackLo, sb.stackHi)
                var bestStart = -1
                var bestEnd = -1
                var bestRecess = 0.0
                var bestSc = -1.0
                var cStart = 0
                for (i in 1..concaveN) {
                    val split = if (i == concaveN) true else {
                        val prev = concaveIdx[i - 1]
                        val curr = concaveIdx[i]
                        abs(ss[curr] - ss[prev]) > CLUSTER_GAP_S_MM ||
                            abs(zs[curr] - zs[prev]) > CLUSTER_GAP_Z_MM
                    }
                    if (split) {
                        val cSize = i - cStart
                        if (cSize >= 5) {
                            var efSum = 0.0
                            var maxR = 0.0
                            for (j in cStart until i) {
                                val idx = concaveIdx[j]
                                efSum += edgeFracs[idx]
                                if (concaveByPt[idx] > maxR) maxR = concaveByPt[idx]
                            }
                            val meanEf = efSum / cSize
                            if (meanEf <= MAX_CLUSTER_EDGE_FRAC) {
                                val sc = exp(-MIDDLE_GRAVITY_K * meanEf * meanEf) *
                                    (0.5 + 0.5 * min(1.0, maxR / 30.0)) *
                                    (0.7 + 0.3 * min(1.0, cSize / 20.0))
                                if (sc > bestSc) {
                                    bestSc = sc
                                    bestStart = cStart
                                    bestEnd = i
                                    bestRecess = maxR
                                }
                            }
                        }
                        cStart = i
                    }
                }
                if (bestStart >= 0) {
                    val bLen = bestEnd - bestStart
                    val winIdx = sb.winIdx
                    System.arraycopy(concaveIdx, bestStart, winIdx, 0, bLen)
                    val reading = buildMiddleWeightedReading(
                        indices = winIdx, count = bLen,
                        ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                        mode = DetectionMode.OBJECT_BREAK,
                        maxDiopters = maxDiopters,
                        maxProtrusionMm = bestRecess.toFloat(),
                        wxs = wxs, wys = wys, wzs = wzs, sourceTag = "CONCAVE",
                    )
                    if (reading != null) return reading
                }
            }

            // 6. Case C: Pure clean flat straight line (empty wall or bare desk — no interior break).
            //    Prefer interior core points so focus stays anchored calmly to the middle of the laser.
            val flatIdx: IntArray
            val flatCount: Int
            if (coreInlN >= 4 && coreMeanEdgeFrac <= MAX_CLUSTER_EDGE_FRAC) {
                flatIdx = coreInlIdx
                flatCount = coreInlN
            } else {
                val interior = sb.idxA
                var interiorN = 0
                for (k in 0 until n) {
                    if (edgeFracs[k] <= MAX_CLUSTER_EDGE_FRAC) interior[interiorN++] = k
                }
                if (interiorN >= 4) {
                    flatIdx = interior
                    flatCount = interiorN
                } else {
                    for (k in 0 until n) interior[k] = k
                    flatIdx = interior
                    flatCount = n
                }
            }
            return buildMiddleWeightedReading(
                indices = flatIdx, count = flatCount,
                ss = ss, zs = zs, us = us, vs = vs, edgeFracs = edgeFracs, sb = sb,
                mode = DetectionMode.FLAT_LINE,
                maxDiopters = maxDiopters,
                maxProtrusionMm = 0f,
                wxs = wxs, wys = wys, wzs = wzs, sourceTag = "FLAT",
            )
        }

        /**
         * Clusters foreground world-plane/box candidates along `(s, z)`, picks the highest-scoring
         * interior object cluster (closeness + center gravity + size + temporal continuity), and
         * returns an `OBJECT_BREAK` reading focused on the cluster's front [zPercentile] depth.
         */
        private fun selectBestForegroundCluster(
            candIdx: IntArray,
            candN: Int,
            minClusterSize: Int,
            ss: DoubleArray,
            zs: DoubleArray,
            us: FloatArray,
            vs: FloatArray,
            edgeFracs: DoubleArray,
            wxs: DoubleArray,
            wys: DoubleArray,
            wzs: DoubleArray,
            sb: DetectScratch,
            preferredDiopters: Double,
            nearK: Double,
            continuityTolD: Double,
            continuityBonus: Double,
            zPercentile: Double,
            maxDiopters: Float,
            sourceTag: String,
        ): SpotReading? {
            if (candN < minClusterSize) return null
            val scratch = sb.scratch
            sortIndicesBy(candIdx, 0, candN, ss, sb.stackLo, sb.stackHi)
            val cStarts = sb.cStarts
            val cEnds = sb.cEnds
            val cMeanEf = sb.cMeanEf
            val cMedZ = sb.cMedZ
            var validClusters = 0
            var maxClusterD = 0.0

            var cStart = 0
            for (i in 1..candN) {
                val split = if (i == candN) true else {
                    val prev = candIdx[i - 1]
                    val curr = candIdx[i]
                    abs(ss[curr] - ss[prev]) > FG_CLUSTER_GAP_MM ||
                        abs(zs[curr] - zs[prev]) > FG_CLUSTER_GAP_MM
                }
                if (split) {
                    val cSize = i - cStart
                    if (cSize >= minClusterSize) {
                        var efSum = 0.0
                        for (j in cStart until i) efSum += edgeFracs[candIdx[j]]
                        val medZ = medianOfKeys(candIdx, cStart, i, zs, scratch)
                        val cD = 1000.0 / max(80.0, medZ)
                        cStarts[validClusters] = cStart
                        cEnds[validClusters] = i
                        cMeanEf[validClusters] = efSum / cSize
                        cMedZ[validClusters] = medZ
                        if (cD > maxClusterD) maxClusterD = cD
                        validClusters++
                    }
                    cStart = i
                }
            }
            if (validClusters == 0) return null

            var bestC = -1
            var bestScore = -1.0
            for (c in 0 until validClusters) {
                val ef = cMeanEf[c]
                val cSize = cEnds[c] - cStarts[c]
                val cD = 1000.0 / max(80.0, cMedZ[c])
                var sc = exp(-1.2 * ef * ef) * exp(-nearK * max(0.0, maxClusterD - cD))
                sc *= (0.60 + 0.40 * min(1.0, cSize / 20.0))
                if (preferredDiopters.isFinite() && preferredDiopters > 0.15 &&
                    abs(cD - preferredDiopters) <= continuityTolD
                ) {
                    sc *= continuityBonus
                }
                if (sc > bestScore) {
                    bestScore = sc
                    bestC = c
                }
            }
            if (bestC < 0) return null

            val bStart = cStarts[bestC]
            val bLen = cEnds[bestC] - bStart
            for (k in 0 until bLen) scratch[k] = zs[candIdx[bStart + k]]
            scratch.sort(0, bLen)
            val pIdx = ((bLen - 1) * zPercentile).toInt().coerceIn(0, bLen - 1)
            val zFrontMm = scratch[pIdx]

            val winIdx = sb.winIdx
            val order = sb.order
            System.arraycopy(candIdx, bStart, winIdx, 0, bLen)
            System.arraycopy(winIdx, 0, order, 0, bLen)
            sortIndicesBy(order, 0, bLen, edgeFracs, sb.stackLo, sb.stackHi)
            val pickCount = max(3, min(16, bLen / 3)).coerceAtMost(bLen)
            var sumU = 0f; var sumV = 0f
            for (k in 0 until pickCount) {
                sumU += us[order[k]]
                sumV += vs[order[k]]
            }
            var minS = Double.POSITIVE_INFINITY; var maxS = Double.NEGATIVE_INFINITY
            var u0 = Float.NaN; var v0 = Float.NaN; var u1 = Float.NaN; var v1 = Float.NaN
            for (k in 0 until bLen) {
                val idx = winIdx[k]
                val sv = ss[idx]
                if (sv < minS) { minS = sv; u0 = us[idx]; v0 = vs[idx] }
                if (sv > maxS) { maxS = sv; u1 = us[idx]; v1 = vs[idx] }
            }
            val medWx = medianOfKeys(winIdx, 0, bLen, wxs, scratch)
            val medWy = medianOfKeys(winIdx, 0, bLen, wys, scratch)
            val medWz = medianOfKeys(winIdx, 0, bLen, wzs, scratch)

            val zM = (zFrontMm * 0.001).toFloat()
            val diopters = (1f / zM.coerceAtLeast(0.08f)).coerceIn(0.15f, maxDiopters)
            return SpotReading(
                diopters = diopters,
                distanceM = zM,
                pointCount = bLen,
                readU = sumU / pickCount,
                readV = sumV / pickCount,
                mode = DetectionMode.OBJECT_BREAK,
                spanU0 = u0,
                spanV0 = v0,
                spanU1 = u1,
                spanV1 = v1,
                maxProtrusionMm = 0f,
                worldX = medWx,
                worldY = medWy,
                worldZ = medWz,
                sourceTag = sourceTag,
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
            sb: DetectScratch,
            mode: DetectionMode,
            maxDiopters: Float,
            maxProtrusionMm: Float,
            wxs: DoubleArray? = null,
            wys: DoubleArray? = null,
            wzs: DoubleArray? = null,
            sourceTag: String = "",
        ): SpotReading? {
            if (count < 3) return null
            val scratch = sb.scratch
            val order = sb.order
            System.arraycopy(indices, 0, order, 0, count)
            sortIndicesBy(order, 0, count, edgeFracs, sb.stackLo, sb.stackHi)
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

            val medWx = if (wxs != null) medianOfKeys(indices, 0, count, wxs, scratch) else Double.NaN
            val medWy = if (wys != null) medianOfKeys(indices, 0, count, wys, scratch) else Double.NaN
            val medWz = if (wzs != null) medianOfKeys(indices, 0, count, wzs, scratch) else Double.NaN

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
                worldX = medWx,
                worldY = medWy,
                worldZ = medWz,
                sourceTag = sourceTag,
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
        private fun sortIndicesBy(
            order: IntArray,
            start: Int,
            endExclusive: Int,
            keys: DoubleArray,
            stackLo: IntArray,
            stackHi: IntArray,
        ) {
            if (endExclusive - start <= 1) return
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
