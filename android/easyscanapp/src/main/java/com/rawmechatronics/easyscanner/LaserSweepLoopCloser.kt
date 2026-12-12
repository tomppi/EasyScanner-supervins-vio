package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tag-free geometric loop closure and SE(3) pose-graph optimizer for Laser-Only scans.
 *
 * Groups consecutive 30–60 Hz laser sweeps into short, internally-rigid 3D surface chunks,
 * estimates camera-oriented local PCA normals, discovers non-adjacent overlapping revisit/360°
 * chunk pairs with viewing-hemisphere and AABB gates, aligns them with 6-DoF hybrid
 * point-to-plane [LaserIcp], optimizes the chunk trajectory in [PatchPoseGraph], verifies that
 * global loop-pair surface residuals strictly decreased, and smoothly SE(3)-interpolates the
 * drift correction back onto every individual sweep frame with zero chunk-boundary cracks.
 */
object LaserSweepLoopCloser {

    data class InputFrame(
        val pose: RigidPose,
        val pointsCamM: FloatArray,
        /** Optional monotonic capture timestamp in seconds (enables physical velocity jump detection). */
        val timestampSec: Double = Double.NaN,
    )

    data class Result(
        val refinedFrames: List<InputFrame>,
        val chunkCount: Int,
        val loopEdgesAccepted: Int,
        val initialLoopErrorMm: Double,
        val finalLoopErrorMm: Double,
        val maxPoseShiftMm: Double,
        val maxPoseShiftDeg: Double,
        val localStripsAligned: Int = 0,
        val vioJumpsRepaired: Int = 0,
        val translationOnly3DoF: Boolean = false,
    ) {
        fun summary(): String = when {
            translationOnly3DoF ->
                "3-DoF XYZ laser alignment: %d chunks · 0.00° gyro locked (%.1f→%.1f mm · max %.1f mm)".format(
                    java.util.Locale.US,
                    chunkCount,
                    initialLoopErrorMm,
                    finalLoopErrorMm,
                    maxPoseShiftMm,
                )
            loopEdgesAccepted > 0 && localStripsAligned > 0 ->
                "Loop closure: %d seams closed + %d strips aligned (%.1f→%.1f mm across %d chunks)".format(
                    java.util.Locale.US,
                    loopEdgesAccepted,
                    localStripsAligned,
                    initialLoopErrorMm,
                    finalLoopErrorMm,
                    chunkCount,
                )
            loopEdgesAccepted > 0 ->
                "Loop closure: %d seams closed (%.1f→%.1f mm across %d chunks)".format(
                    java.util.Locale.US,
                    loopEdgesAccepted,
                    initialLoopErrorMm,
                    finalLoopErrorMm,
                    chunkCount,
                )
            else ->
                "Surface alignment: %d strips aligned, %d VIO jumps fixed (%.1f→%.1f mm)".format(
                    java.util.Locale.US,
                    localStripsAligned,
                    vioJumpsRepaired,
                    initialLoopErrorMm,
                    finalLoopErrorMm,
                )
        }
    }

    private class Chunk(
        val id: Int,
        val startIdx: Int,
        val endIdx: Int,
        val anchorIdx: Int,
        val anchorPose: RigidPose,
        val viewDirWorld: DoubleArray,
        /** Spatially-uniform dense 3D points in this chunk's anchor camera frame (metres) for target surface & normals. */
        val localPts: FloatArray,
        /** Oriented unit surface normals in this chunk's anchor camera frame (`[0,0,0]` if unreliable). */
        val localNormals: FloatArray,
        /** Uniform subset of [localPts] used as ICP query points (reuses [localPts] when already small). */
        val sourceLocalPts: FloatArray,
        val sourceLocalNormals: FloatArray,
        val worldPts: FloatArray,
        val worldNormals: FloatArray,
        val aabbMin: DoubleArray,
        val aabbMax: DoubleArray,
    ) {
        val pointCount: Int get() = localPts.size / 3
        val sourcePointCount: Int get() = sourceLocalPts.size / 3
    }

    private data class CandidatePair(
        val i: Int,
        val j: Int,
        val score: Double,
    )

    private data class LoopEdge(
        val i: Int,
        val j: Int,
        val rel: RigidPose,
        val weight: Double,
        val corrTransM: Double,
        val corrRotDeg: Double,
        val finalMedMm: Double,
    )

    private const val MIN_TOTAL_FRAMES = 24
    private const val MIN_CHUNKS = 5
    private const val MAX_CHUNKS = 36
    private const val MIN_CHUNK_GAP = 3
    private const val CHUNK_ROT_DEG = 20.0
    private const val CHUNK_TRANS_M = 0.060
    private const val CHUNK_MAX_ROT_DEG = 32.0 // split fast swings even below minFramesPerChunk so chunks stay rigid
    private const val CHUNK_MAX_TRANS_M = 0.140
    private const val CHUNK_MIN_RAW_PTS = 300
    private const val VOXEL_SIZE_M = 0.003 // 3 mm base surface resampling
    private const val MAX_TARGET_POINTS = 1400 // spatially uniform dense target cloud for crisp PCA normals
    private const val MAX_SOURCE_POINTS = 550 // uniform query cloud for fast ICP
    private const val MIN_CHUNK_VOXELS = 50
    private const val NORMAL_RADIUS_M = 0.020
    private const val NORMAL_MIN_NEIGHBORS = 6
    private const val MIN_VIEW_DOT = 0.65 // cos(49.5°): requires compatible revisit viewing angle
    private const val AABB_PAD_M = 0.085 // 85 mm drift margin for 360° handheld orbit candidate discovery
    private const val MAX_ICP_CANDIDATES = 36
    private const val MIN_NORMAL_COMPAT_DOT = 0.35
    private const val MIN_NORMAL_COMPAT_FRAC = 0.68
    // lambda_min/lambda_max of matched normals: blocks flat planes ([0,0,1]) and
    // 2-plane infinite sliding creases ([0,0.5,0.5]) while accepting real 3D boxes on a dominant table plane.
    private const val MIN_NORMAL_DIVERSITY_RATIO = 0.018
    private const val SURFACE_CELL_SIZE_M = 0.030 // rad=1 (30mm) fine, rad=2 (60mm) mid, rad=3 (90mm) coarse/eval
    private const val EVAL_RADIUS_M = 0.085
    private const val MAX_ODOM_STEP_SHIFT_M = 0.035
    private const val MAX_ODOM_STEP_SHIFT_DEG = 4.5

    private val LOOP_ICP_CONFIG = LaserIcp.Config(
        maxCorrDistM = 0.020,
        huberDeltaM = 0.003,
        maxIterations = 16,
        minInliers = 50,
        minOverlapFraction = 0.22,
        maxMedianResidualMm = 5.0,
        maxCorrectionTranslationM = 0.095,
        maxCorrectionRotationDeg = 9.5,
        // Pure-plane-dominant ICP with gentle VIO prior scaled to Hessian magnitudes
        // (H_rot ~ 0.3..1.5, H_trans ~ 60..250): keeps flat tabletop strip borders from dragging
        // chunks 30–50 mm sideways along unconstrained creases, while letting 3D walls snap cleanly.
        pointToPointWeight = 0.008,
        priorWeightTrans = 1.0,
        priorWeightRot = 0.05,
    )

    // Pure point-to-plane (pointToPointWeight = 0) + quadratic VIO prior:
    // - Strong rotation prior (200.0) trusts the 400 Hz IMU gyroscope + gravity vector over short
    //   10-frame strips so sequential alignment never accumulates yaw/pitch curl (global rotation
    //   drift is handled by Stage B's 6-DoF loop closure).
    // - Moderate translation prior (8.0) locks unconstrained tangent directions (H=0) with zero
    //   lateral slide while letting real vertical box walls (H~20..60) snap cleanly.
    private val LOCAL_STRIP_ICP_CONFIG = LaserIcp.Config(
        maxCorrDistM = 0.016,
        huberDeltaM = 0.0025,
        maxIterations = 12,
        minInliers = 28,
        minOverlapFraction = 0.25,
        maxMedianResidualMm = 4.5,
        maxCorrectionTranslationM = 0.028,
        maxCorrectionRotationDeg = 2.0,
        pointToPointWeight = 0.0,
        priorWeightTrans = 8.0,
        priorWeightRot = 200.0,
    )

    private val JUMP_STRIP_ICP_CONFIG = LOCAL_STRIP_ICP_CONFIG.copy(
        maxCorrectionTranslationM = 0.040,
        maxCorrectionRotationDeg = 2.5,
        priorWeightTrans = 2.0,
        priorWeightRot = 200.0,
    )

    private data class LocalStageResult(
        val frames: List<InputFrame>,
        val alignedStrips: Int,
        val jumpsRepaired: Int,
        val beforeErrMm: Double,
        val afterErrMm: Double,
        val maxShiftMm: Double,
        val maxShiftDeg: Double,
    )

    private data class StripDef(
        val range: IntRange,
        val startedWithJump: Boolean,
    )

    /**
     * Stage A: Repairs impossible single-frame VIO teleportation jumps (e.g. Ceres sliding-window
     * updates bouncing 5–20 mm along the optical axis while the hand is still) and aligns short
     * rigid laser strips against a rolling local voxel submap using VIO-regularized point-to-plane
     * ICP. The quadratic VIO prior locks unconstrained tangent directions (zero lateral slide on
     * flat walls) while collapsing double/staggered box walls to ~1–2 mm even on partial orbits.
     */
    private fun alignLocalStrips(frames: List<InputFrame>): LocalStageResult? {
        if (frames.size < 20) return null
        val n = frames.size

        // 1. Measure frame-to-frame VIO steps (and physical velocity when timestamps are present)
        //    to detect true single-frame Ceres teleportation spikes without confusing frame-drop gaps.
        val stepM = DoubleArray(n)
        val stepDeg = DoubleArray(n)
        val stepSpeed = DoubleArray(n)
        var haveTimestamps = true
        for (i in 0 until n) {
            if (!frames[i].timestampSec.isFinite()) {
                haveTimestamps = false
                break
            }
        }
        for (i in 1 until n) {
            stepM[i] = LaserIcp.translationDeltaM(frames[i - 1].pose, frames[i].pose)
            stepDeg[i] = LaserIcp.rotationDeltaDeg(frames[i - 1].pose, frames[i].pose)
            if (haveTimestamps) {
                val dt = frames[i].timestampSec - frames[i - 1].timestampSec
                stepSpeed[i] = if (dt > 0.004 && dt < 0.5) stepM[i] / dt else 0.0
            } else {
                stepSpeed[i] = stepM[i]
            }
        }
        val isJump = BooleanArray(n)
        val winScratch = DoubleArray(17)
        for (i in 1 until n) {
            val minStepM = if (haveTimestamps) 0.0065 else 0.0045
            if (stepM[i] <= minStepM || stepDeg[i] >= 1.8) continue
            if (haveTimestamps) {
                val dt = frames[i].timestampSec - frames[i - 1].timestampSec
                // Never flag a paused gap (> 85 ms) or smooth brisk hand orbiting (< 450 mm/s).
                if (dt <= 0.004 || dt > 0.085 || stepSpeed[i] < 0.45) continue
                // A true VIO teleport is an isolated 1-frame spike, not sustained brisk motion.
                val prevSpd = if (i > 1) stepSpeed[i - 1] else 0.0
                val nextSpd = if (i + 1 < n) stepSpeed[i + 1] else 0.0
                if (min(prevSpd, nextSpd) > stepSpeed[i] * 0.55) continue
            }
            var wc = 0
            val lo = max(1, i - 8)
            val hi = min(n - 1, i + 8)
            for (k in lo..hi) {
                if (k != i) winScratch[wc++] = stepSpeed[k]
            }
            if (wc < 4) continue
            winScratch.sort(0, wc)
            val medMetric = winScratch[wc / 2]
            if (stepSpeed[i] > max(if (haveTimestamps) 0.45 else 0.0045, medMetric * 4.0)) {
                isJump[i] = true
            }
        }

        // 2. Partition into short internally-rigid strips, cutting cleanly at every VIO jump so
        //    no single strip ever straddles a 5–20 mm teleport step.
        val strips = ArrayList<StripDef>()
        var sStart = 0
        var sStartJump = false
        var rotAcc = 0.0
        var transAcc = 0.0
        var ptAcc = 0
        for (i in 0 until n) {
            if (i > 0 && isJump[i]) {
                if (i > sStart) {
                    strips.add(StripDef(sStart until i, sStartJump))
                    sStart = i
                    rotAcc = 0.0
                    transAcc = 0.0
                    ptAcc = 0
                }
                sStartJump = true
            }
            ptAcc += frames[i].pointsCamM.size / 3
            if (i > sStart) {
                rotAcc += stepDeg[i]
                transAcc += stepM[i]
            }
            val cnt = i - sStart + 1
            val reached = (cnt >= 8 && ptAcc >= 240 && (rotAcc >= 7.5 || transAcc >= 0.028 || cnt >= 18)) ||
                cnt >= 28
            if (reached && i < n - 1) {
                strips.add(StripDef(sStart..i, sStartJump))
                sStart = i + 1
                sStartJump = false
                rotAcc = 0.0
                transAcc = 0.0
                ptAcc = 0
            }
        }
        if (sStart < n) strips.add(StripDef(sStart until n, sStartJump))
        if (strips.size < 4) return null

        // 3. Build local downsampled points in each strip's anchor frame.
        val stripCount = strips.size
        val anchorIdx = IntArray(stripCount)
        val anchorOrigPose = Array(stripCount) { s ->
            val r = strips[s].range
            val a = (r.first + r.last) / 2
            anchorIdx[s] = a
            frames[a].pose
        }
        val stripLocalPts = Array<FloatArray>(stripCount) { FloatArray(0) }
        val stripLocalNrm = Array<FloatArray>(stripCount) { FloatArray(0) }
        val sumX = HashMap<Long, Double>(512)
        val sumY = HashMap<Long, Double>(512)
        val sumZ = HashMap<Long, Double>(512)
        val cnts = HashMap<Long, Int>(512)

        for (s in 0 until stripCount) {
            val range = strips[s].range
            val aIdx = anchorIdx[s]
            val aPose = anchorOrigPose[s]
            sumX.clear(); sumY.clear(); sumZ.clear(); cnts.clear()
            for (fi in range) {
                val pts = frames[fi].pointsCamM
                if (pts.size < 3) continue
                val rel = if (fi == aIdx) null else LaserIcp.compose(aPose, LaserIcp.invert(frames[fi].pose))
                var k = 0
                while (k + 2 < pts.size) {
                    val x = pts[k].toDouble(); val y = pts[k + 1].toDouble(); val z = pts[k + 2].toDouble()
                    k += 3
                    if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.05 || z > 3.0) continue
                    val lx: Double; val ly: Double; val lz: Double
                    if (rel == null) {
                        lx = x; ly = y; lz = z
                    } else {
                        val r = rel.r; val t = rel.t
                        lx = r[0] * x + r[1] * y + r[2] * z + t[0]
                        ly = r[3] * x + r[4] * y + r[5] * z + t[1]
                        lz = r[6] * x + r[7] * y + r[8] * z + t[2]
                    }
                    val key = packVoxel(lx, ly, lz, 0.0035)
                    val c = cnts[key]
                    if (c == null) {
                        cnts[key] = 1; sumX[key] = lx; sumY[key] = ly; sumZ[key] = lz
                    } else {
                        cnts[key] = c + 1
                        sumX[key] = sumX[key]!! + lx
                        sumY[key] = sumY[key]!! + ly
                        sumZ[key] = sumZ[key]!! + lz
                    }
                }
            }
            if (cnts.size < 20) continue
            val raw = FloatArray(cnts.size * 3)
            var w = 0
            for ((key, c) in cnts) {
                val inv = 1.0 / c
                raw[w * 3] = (sumX[key]!! * inv).toFloat()
                raw[w * 3 + 1] = (sumY[key]!! * inv).toFloat()
                raw[w * 3 + 2] = (sumZ[key]!! * inv).toFloat()
                w++
            }
            val (capped, voxM) = uniformVoxelCap(raw, 360, 0.0035)
            stripLocalPts[s] = capped
            stripLocalNrm[s] = estimateCameraOrientedNormals(capped, max(0.015, voxM * 3.2))
        }

        // 4. Hemisphere-filtered local voxel submap: includes recent strips PLUS earlier aligned
        //    strips viewing the same side of the object (viewDot >= 0.50, cos 60°), closing any
        //    blind spot when the hand briefly leaves a wall while strictly blocking opposite walls.
        val alignedAnchorPose = Array(stripCount) { s -> anchorOrigPose[s] }
        val stripDelta = Array(stripCount) { RigidPose(doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0), doubleArrayOf(0.0, 0.0, 0.0)) }

        fun viewDirOf(p: RigidPose): DoubleArray {
            val r = p.r
            val len = sqrt(r[6] * r[6] + r[7] * r[7] + r[8] * r[8]).coerceAtLeast(1e-9)
            return doubleArrayOf(r[6] / len, r[7] / len, r[8] / len)
        }

        fun buildLocalSubmap(upToStripExclusive: Int, queryViewDir: DoubleArray): LaserIcp.SpatialSurface? {
            // Always keep the recent rolling window (<= 20 strips, within 60° hemisphere so
            // back-of-thin-plate passes never enter), PLUS up to 10 earlier anchor strips looking
            // from closely matching viewpoints (dot >= 0.82, <= 35°) to close revisits after pauses.
            val recentFrom = max(0, upToStripExclusive - 20)
            val earlier = ArrayList<Int>()
            val recent = ArrayList<Int>(20)
            for (s in 0 until upToStripExclusive) {
                if (stripLocalPts[s].size < 9) continue
                val vd = viewDirOf(alignedAnchorPose[s])
                val dot = vd[0] * queryViewDir[0] + vd[1] * queryViewDir[1] + vd[2] * queryViewDir[2]
                if (s >= recentFrom) {
                    if (dot >= 0.50) recent.add(s)
                } else if (dot >= 0.82) {
                    earlier.add(s)
                }
            }
            if (recent.isEmpty() && earlier.isEmpty()) return null
            val selected = ArrayList<Int>(recent.size + min(10, earlier.size))
            if (earlier.size <= 10) {
                selected.addAll(earlier)
            } else {
                for (k in 0 until 10) {
                    selected.add(earlier[(k.toLong() * earlier.size / 10).toInt()])
                }
            }
            selected.addAll(recent)

            val vx = HashMap<Long, Double>(2048)
            val vy = HashMap<Long, Double>(2048)
            val vz = HashMap<Long, Double>(2048)
            val vc = HashMap<Long, Int>(2048)
            val vCamX = HashMap<Long, Double>(2048)
            val vCamY = HashMap<Long, Double>(2048)
            val vCamZ = HashMap<Long, Double>(2048)
            for (s in selected) {
                val lpts = stripLocalPts[s]
                if (lpts.size < 9) continue
                val p = alignedAnchorPose[s]
                val camC = p.cameraCentre()
                val np = lpts.size / 3
                for (i in 0 until np) {
                    val o = i * 3
                    val w = p.cameraToWorld(lpts[o].toDouble(), lpts[o + 1].toDouble(), lpts[o + 2].toDouble())
                    val key = packVoxel(w[0], w[1], w[2], 0.004)
                    val c = vc[key]
                    if (c == null) {
                        vc[key] = 1; vx[key] = w[0]; vy[key] = w[1]; vz[key] = w[2]
                        vCamX[key] = camC[0]; vCamY[key] = camC[1]; vCamZ[key] = camC[2]
                    } else {
                        vc[key] = c + 1
                        vx[key] = vx[key]!! + w[0]; vy[key] = vy[key]!! + w[1]; vz[key] = vz[key]!! + w[2]
                        vCamX[key] = vCamX[key]!! + camC[0]; vCamY[key] = vCamY[key]!! + camC[1]; vCamZ[key] = vCamZ[key]!! + camC[2]
                    }
                }
            }
            if (vc.size < 40) return null
            val nVox = vc.size
            val wPts = FloatArray(nVox * 3)
            val camCentres = FloatArray(nVox * 3)
            var idx = 0
            for ((key, c) in vc) {
                val inv = 1.0 / c
                wPts[idx * 3] = (vx[key]!! * inv).toFloat()
                wPts[idx * 3 + 1] = (vy[key]!! * inv).toFloat()
                wPts[idx * 3 + 2] = (vz[key]!! * inv).toFloat()
                camCentres[idx * 3] = (vCamX[key]!! * inv).toFloat()
                camCentres[idx * 3 + 1] = (vCamY[key]!! * inv).toFloat()
                camCentres[idx * 3 + 2] = (vCamZ[key]!! * inv).toFloat()
                idx++
            }
            // Cap to <= 1200 uniform voxels (fast on mobile ARM CPU) and orient EVERY submap normal
            // toward its OWN observing camera center (never a single latest camera!).
            val (finalPts, voxM) = uniformVoxelCap(wPts, 1200, 0.004)
            // Recover each capped voxel's observing camera by nearest lookup in the original voxel map.
            val finalCamC = FloatArray(finalPts.size)
            val camHash = HashMap<Long, Int>(nVox * 2)
            for (i in 0 until nVox) {
                camHash[packVoxel(wPts[i * 3].toDouble(), wPts[i * 3 + 1].toDouble(), wPts[i * 3 + 2].toDouble(), voxM)] = i
            }
            val fallbackCam = alignedAnchorPose[selected.last()].cameraCentre()
            val fn = finalPts.size / 3
            for (i in 0 until fn) {
                val o = i * 3
                val match = camHash[packVoxel(finalPts[o].toDouble(), finalPts[o + 1].toDouble(), finalPts[o + 2].toDouble(), voxM)]
                if (match != null) {
                    finalCamC[o] = camCentres[match * 3]
                    finalCamC[o + 1] = camCentres[match * 3 + 1]
                    finalCamC[o + 2] = camCentres[match * 3 + 2]
                } else {
                    finalCamC[o] = fallbackCam[0].toFloat()
                    finalCamC[o + 1] = fallbackCam[1].toFloat()
                    finalCamC[o + 2] = fallbackCam[2].toFloat()
                }
            }
            val worldNormals = estimateCameraOrientedNormals(finalPts, max(0.016, voxM * 3.2), finalCamC)
            return LaserIcp.SpatialSurface(cellSizeM = 0.022).apply { addPoints(finalPts, worldNormals, stride = 1) }
        }

        var submap: LaserIcp.SpatialSurface? = null
        var lastSubmapStrip = -1
        var lastSubmapViewDir: DoubleArray? = null
        var alignedCount = 0
        var acceptedJumpCount = 0
        var beforeErrSum = 0.0
        var afterErrSum = 0.0
        var evalPairs = 0

        for (s in 1 until stripCount) {
            val origPose = anchorOrigPose[s]
            // Propagate previous strip's accumulated world drift correction as our initial prediction.
            val prevDelta = stripDelta[s - 1]
            val shiftedOrigPose = LaserIcp.compose(origPose, prevDelta)
            var predictedPose = shiftedOrigPose
            val queryVd = viewDirOf(predictedPose)
            val viewTurned = lastSubmapViewDir?.let { prev ->
                (prev[0] * queryVd[0] + prev[1] * queryVd[1] + prev[2] * queryVd[2]) < 0.978 // > 12°
            } ?: true
            if (submap == null || s - lastSubmapStrip >= 3 || strips[s].startedWithJump || viewTurned) {
                submap = buildLocalSubmap(s, queryVd)
                lastSubmapStrip = s
                lastSubmapViewDir = queryVd
            }
            val target = submap

            // If a single-frame VIO teleport jump occurred right at the start of this strip, propose
            // replacing the spike with smooth pre-jump velocity extrapolation (<= 3 mm), AND verify
            // against the local submap so we NEVER erase legitimate hand travel along a flat tabletop.
            val lpts = stripLocalPts[s]
            val lnrm = stripLocalNrm[s]
            var appliedJumpClamp = false
            var unclampedMm = Double.NaN
            var clampedMm = Double.NaN
            if (strips[s].startedWithJump && target != null && lpts.size >= 28 * 3) {
                val prevEndIdx = strips[s - 1].range.last
                val curStartIdx = strips[s].range.first
                val prevEndAligned = LaserIcp.compose(frames[prevEndIdx].pose, prevDelta)
                val curStartPred = LaserIcp.compose(frames[curStartIdx].pose, prevDelta)
                val cPrev = prevEndAligned.cameraCentre()
                val cCur = curStartPred.cameraCentre()
                var exX = 0.0; var exY = 0.0; var exZ = 0.0
                if (prevEndIdx > strips[s - 1].range.first) {
                    val prevPrevAligned = LaserIcp.compose(frames[prevEndIdx - 1].pose, prevDelta)
                    val cPrev2 = prevPrevAligned.cameraCentre()
                    var dx = cPrev[0] - cPrev2[0]
                    var dy = cPrev[1] - cPrev2[1]
                    var dz = cPrev[2] - cPrev2[2]
                    if (haveTimestamps) {
                        val dtPrev = frames[prevEndIdx].timestampSec - frames[prevEndIdx - 1].timestampSec
                        val dtJump = frames[curStartIdx].timestampSec - frames[prevEndIdx].timestampSec
                        if (dtPrev > 0.004 && dtJump > 0.004 && dtJump < 0.1) {
                            val scale = (dtJump / dtPrev).coerceIn(0.25, 2.5)
                            dx *= scale; dy *= scale; dz *= scale
                        }
                    }
                    val mag = sqrt(dx * dx + dy * dy + dz * dz)
                    val cap = 0.003
                    if (mag > 1e-6) {
                        val sClamped = if (mag > cap) cap / mag else 1.0
                        exX = dx * sClamped; exY = dy * sClamped; exZ = dz * sClamped
                    }
                }
                val jdx = (cPrev[0] + exX) - cCur[0]
                val jdy = (cPrev[1] + exY) - cCur[1]
                val jdz = (cPrev[2] + exZ) - cCur[2]
                val clampedPose = LaserIcp.applyWorldCorrection(
                    shiftedOrigPose,
                    doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                    doubleArrayOf(jdx, jdy, jdz),
                )
                unclampedMm = evalPointsSurfaceErrorMm(target, lpts, shiftedOrigPose, 0.045)
                clampedMm = evalPointsSurfaceErrorMm(target, lpts, clampedPose, 0.045)
                if (clampedMm.isFinite() && (!unclampedMm.isFinite() || clampedMm < unclampedMm * 0.85)) {
                    predictedPose = clampedPose
                    appliedJumpClamp = true
                }
            }

            if (target == null || lpts.size < 28 * 3) {
                alignedAnchorPose[s] = predictedPose
                stripDelta[s] = LaserIcp.compose(LaserIcp.invert(origPose), predictedPose)
                continue
            }

            // Evaluate beforeMm in the SAME shifted submap frame (`shiftedOrigPose = compose(origPose, prevDelta)`)
            // so earlier strip corrections never fabricate improvement on subsequent clean strips (P1-48).
            val beforeMm = when {
                unclampedMm.isFinite() -> unclampedMm
                appliedJumpClamp -> evalPointsSurfaceErrorMm(target, lpts, shiftedOrigPose, 0.12)
                else -> evalPointsSurfaceErrorMm(target, lpts, shiftedOrigPose, 0.045)
            }
            val predMm = if (appliedJumpClamp) clampedMm else beforeMm
            val cfg = if (appliedJumpClamp) JUMP_STRIP_ICP_CONFIG else LOCAL_STRIP_ICP_CONFIG
            val res = LaserIcp.align(
                target = target,
                sourceCamM = lpts,
                initialPose = predictedPose,
                config = cfg,
                sourceNormalsCamM = lnrm,
            )
            val clampImprovedDirectly = appliedJumpClamp && predMm.isFinite() && (
                (beforeMm.isFinite() && predMm < beforeMm * 0.7) ||
                    (!beforeMm.isFinite() && predMm <= cfg.maxMedianResidualMm)
                )
            val chosenPose = if (res.accepted) {
                val afterMm = evalPointsSurfaceErrorMm(target, lpts, res.refinedPose, 0.045)
                if (afterMm.isFinite() && afterMm <= cfg.maxMedianResidualMm &&
                    (!predMm.isFinite() || afterMm <= predMm * 1.02 + 0.25)
                ) {
                    if (beforeMm.isFinite()) {
                        beforeErrSum += beforeMm
                        afterErrSum += afterMm
                        evalPairs++
                    }
                    alignedCount++
                    if (appliedJumpClamp) acceptedJumpCount++
                    res.refinedPose
                } else if (clampImprovedDirectly) {
                    if (beforeMm.isFinite()) {
                        beforeErrSum += beforeMm
                        afterErrSum += predMm
                        evalPairs++
                    }
                    alignedCount++
                    acceptedJumpCount++
                    predictedPose
                } else {
                    shiftedOrigPose
                }
            } else if (clampImprovedDirectly) {
                if (beforeMm.isFinite()) {
                    beforeErrSum += beforeMm
                    afterErrSum += predMm
                    evalPairs++
                }
                alignedCount++
                acceptedJumpCount++
                predictedPose
            } else {
                shiftedOrigPose
            }
            alignedAnchorPose[s] = chosenPose
            stripDelta[s] = LaserIcp.compose(LaserIcp.invert(origPose), chosenPose)
        }

        if (evalPairs < 3 || alignedCount < 3) return null
        val beforeAvg = beforeErrSum / evalPairs
        val afterAvg = afterErrSum / evalPairs

        // 5. Apply corrections back onto individual frames: smoothly SE(3)-interpolate across
        //    normal strip boundaries, and step cleanly right AT teleport jump boundaries so
        //    single-frame VIO teleports vanish with zero smear.
        val outFrames = ArrayList<InputFrame>(n)
        var maxShiftMm = 0.0
        var maxShiftDeg = 0.0
        for (s in 0 until stripCount) {
            val range = strips[s].range
            val aCur = anchorIdx[s]
            val dCur = stripDelta[s]
            val hasSmoothPrev = s > 0 && !strips[s].startedWithJump
            val hasSmoothNext = s + 1 < stripCount && !strips[s + 1].startedWithJump
            for (fi in range) {
                val dFrame = when {
                    fi < aCur && hasSmoothPrev -> {
                        val aPrev = anchorIdx[s - 1]
                        val alpha = if (aCur > aPrev) (fi - aPrev).toDouble() / (aCur - aPrev).toDouble() else 1.0
                        interpSe3(stripDelta[s - 1], dCur, alpha.coerceIn(0.0, 1.0))
                    }
                    fi > aCur && hasSmoothNext -> {
                        val aNext = anchorIdx[s + 1]
                        val alpha = if (aNext > aCur) (fi - aCur).toDouble() / (aNext - aCur).toDouble() else 0.0
                        interpSe3(dCur, stripDelta[s + 1], alpha.coerceIn(0.0, 1.0))
                    }
                    else -> dCur
                }
                val newPose = LaserIcp.compose(frames[fi].pose, dFrame)
                val dm = LaserIcp.translationDeltaM(frames[fi].pose, newPose) * 1000.0
                val dr = LaserIcp.rotationDeltaDeg(frames[fi].pose, newPose)
                if (dm > maxShiftMm) maxShiftMm = dm
                if (dr > maxShiftDeg) maxShiftDeg = dr
                outFrames.add(InputFrame(newPose, frames[fi].pointsCamM, frames[fi].timestampSec))
            }
        }

        // Strict no-op guard on already-clean / flat-wall trajectories.
        if (afterAvg >= beforeAvg - 0.15 || maxShiftMm < 1.2) return null
        return LocalStageResult(
            frames = outFrames,
            alignedStrips = alignedCount,
            jumpsRepaired = acceptedJumpCount,
            beforeErrMm = beforeAvg,
            afterErrMm = afterAvg,
            maxShiftMm = maxShiftMm,
            maxShiftDeg = maxShiftDeg,
        )
    }

    private fun evalPointsSurfaceErrorMm(
        target: LaserIcp.SpatialSurface,
        localPts: FloatArray,
        pose: RigidPose,
        radiusM: Double,
    ): Double {
        val n = localPts.size / 3
        val dists = ArrayList<Double>(n)
        for (i in 0 until n) {
            val o = i * 3
            val w = pose.cameraToWorld(localPts[o].toDouble(), localPts[o + 1].toDouble(), localPts[o + 2].toDouble())
            val tid = target.findNearest(w[0], w[1], w[2], radiusM)
            if (tid < 0) continue
            val ex = w[0] - target.pointX(tid)
            val ey = w[1] - target.pointY(tid)
            val ez = w[2] - target.pointZ(tid)
            val err = if (target.hasNormal(tid)) {
                abs(target.normalX(tid) * ex + target.normalY(tid) * ey + target.normalZ(tid) * ez)
            } else {
                sqrt(ex * ex + ey * ey + ez * ez)
            }
            dists.add(err * 1000.0)
        }
        if (dists.size < 16) return Double.NaN
        dists.sort()
        return dists[((dists.size - 1) * 0.5).roundToInt()]
    }

    /**
     * Runs two-stage tag-free laser surface alignment + global 360° SE(3) loop closure:
     * 1. Stage A ([alignLocalStrips]): repairs single-frame VIO teleport jumps and aligns short
     *    rigid strips against a rolling local voxel submap with VIO-regularized point-to-plane ICP.
     * 2. Stage B: builds rigid orbit chunks, discovers non-adjacent revisit/360° loop seams,
     *    solves the global SE(3) pose graph ([PatchPoseGraph]), and smoothly interpolates back.
     */
    fun refine(frames: List<InputFrame>): Result? {
        if (frames.size < MIN_TOTAL_FRAMES) return null

        val localRes = alignLocalStrips(frames)
        val workFrames = localRes?.frames ?: frames

        val chunks = buildChunks(workFrames)
        if (chunks.size < MIN_CHUNKS) {
            return localRes?.let {
                Result(
                    refinedFrames = it.frames,
                    chunkCount = chunks.size,
                    loopEdgesAccepted = 0,
                    initialLoopErrorMm = it.beforeErrMm,
                    finalLoopErrorMm = it.afterErrMm,
                    maxPoseShiftMm = it.maxShiftMm,
                    maxPoseShiftDeg = it.maxShiftDeg,
                    localStripsAligned = it.alignedStrips,
                    vioJumpsRepaired = it.jumpsRepaired,
                )
            }
        }

        val objectSpanM = computeObjectSpanM(chunks)
        val candidates = findCandidatePairs(chunks, objectSpanM)
        if (candidates.isEmpty()) {
            return localRes?.let {
                Result(
                    refinedFrames = it.frames,
                    chunkCount = chunks.size,
                    loopEdgesAccepted = 0,
                    initialLoopErrorMm = it.beforeErrMm,
                    finalLoopErrorMm = it.afterErrMm,
                    maxPoseShiftMm = it.maxShiftMm,
                    maxPoseShiftDeg = it.maxShiftDeg,
                    localStripsAligned = it.alignedStrips,
                    vioJumpsRepaired = it.jumpsRepaired,
                )
            }
        }

        val surfaces = arrayOfNulls<LaserIcp.SpatialSurface>(chunks.size)
        fun surfaceFor(idx: Int): LaserIcp.SpatialSurface {
            surfaces[idx]?.let { return it }
            val c = chunks[idx]
            val s = LaserIcp.SpatialSurface(cellSizeM = SURFACE_CELL_SIZE_M)
            s.addPoints(c.worldPts, c.worldNormals, stride = 1)
            surfaces[idx] = s
            return s
        }

        val acceptedEdges = ArrayList<LoopEdge>()
        for (cand in candidates) {
            val ci = chunks[cand.i]
            val cj = chunks[cand.j]
            val targetSurface = surfaceFor(cand.i)
            val res = LaserIcp.align(
                target = targetSurface,
                sourceCamM = cj.sourceLocalPts,
                initialPose = cj.anchorPose,
                config = LOOP_ICP_CONFIG,
                sourceNormalsCamM = cj.sourceLocalNormals,
            )
            if (!res.accepted) continue

            // Verify oriented normal agreement (blocks thin-wall front/back snaps) and
            // 3D normal diversity (blocks lateral sliding on featureless flat planes).
            val check = verifyConvergedGeometry(targetSurface, cj, res.refinedPose, LOOP_ICP_CONFIG.maxCorrDistM)
            if (!check.valid) continue

            // Independent apples-to-apples check at the same radius: require either genuine
            // improvement or an already-tight (< 1.8 mm) overlap lock.
            val beforeMm = evalPairSurfaceErrorMm(targetSurface, cj, cj.anchorPose, EVAL_RADIUS_M)
            val afterMm = evalPairSurfaceErrorMm(targetSurface, cj, res.refinedPose, EVAL_RADIUS_M)
            if (!afterMm.isFinite() || afterMm > LOOP_ICP_CONFIG.maxMedianResidualMm) continue
            if (beforeMm.isFinite() && afterMm > beforeMm * 0.96 && afterMm > 1.8) continue

            val rel = LaserIcp.compose(res.refinedPose, LaserIcp.invert(ci.anchorPose))
            val divFactor = (check.diversityRatio / 0.25).coerceIn(0.35, 1.0)
            val quality = (1.0 + 2.5 * res.overlapFraction) * divFactor / max(0.8, afterMm)
            val weight = quality.coerceIn(0.8, 3.5)
            acceptedEdges.add(
                LoopEdge(
                    i = cand.i,
                    j = cand.j,
                    rel = rel,
                    weight = weight,
                    corrTransM = res.correctionTranslationM,
                    corrRotDeg = res.correctionRotationDeg,
                    finalMedMm = afterMm,
                ),
            )
        }

        fun localOnlyResult(): Result? = localRes?.let {
            Result(
                refinedFrames = it.frames,
                chunkCount = chunks.size,
                loopEdgesAccepted = 0,
                initialLoopErrorMm = it.beforeErrMm,
                finalLoopErrorMm = it.afterErrMm,
                maxPoseShiftMm = it.maxShiftMm,
                maxPoseShiftDeg = it.maxShiftDeg,
                localStripsAligned = it.alignedStrips,
                vioJumpsRepaired = it.jumpsRepaired,
            )
        }

        val consistentEdges = filterConsistentLoopEdges(acceptedEdges)
        if (consistentEdges.isEmpty()) return localOnlyResult()

        val initialChunkPoses = chunks.map { it.anchorPose }
        val graphEdges = ArrayList<PatchPoseGraph.Edge>(chunks.size + consistentEdges.size)
        for (c in 0 until chunks.size - 1) {
            val rel = LaserIcp.compose(chunks[c + 1].anchorPose, LaserIcp.invert(chunks[c].anchorPose))
            graphEdges.add(PatchPoseGraph.Edge(c, c + 1, rel, weight = 1.0))
        }
        for (e in consistentEdges) {
            graphEdges.add(PatchPoseGraph.Edge(e.i, e.j, e.rel, weight = e.weight))
        }

        val solvedChunkPoses = PatchPoseGraph.optimize(initialChunkPoses, graphEdges, iterations = 14)
        if (solvedChunkPoses.size != chunks.size) return localOnlyResult()

        // Safety checks: finite poses, bounded per-step odometry distortion, and strict global improvement.
        var maxShiftMm = localRes?.maxShiftMm ?: 0.0
        var maxShiftDeg = localRes?.maxShiftDeg ?: 0.0
        for (c in chunks.indices) {
            val p = solvedChunkPoses[c]
            if (!p.r.all(Double::isFinite) || !p.t.all(Double::isFinite)) return localOnlyResult()
            val dm = LaserIcp.translationDeltaM(initialChunkPoses[c], p) * 1000.0
            val dr = LaserIcp.rotationDeltaDeg(initialChunkPoses[c], p)
            if (dm > maxShiftMm) maxShiftMm = dm
            if (dr > maxShiftDeg) maxShiftDeg = dr
        }
        for (c in 0 until chunks.size - 1) {
            val relOrig = LaserIcp.compose(initialChunkPoses[c + 1], LaserIcp.invert(initialChunkPoses[c]))
            val relNew = LaserIcp.compose(solvedChunkPoses[c + 1], LaserIcp.invert(solvedChunkPoses[c]))
            val stepShiftM = LaserIcp.translationDeltaM(relOrig, relNew)
            val stepShiftDeg = LaserIcp.rotationDeltaDeg(relOrig, relNew)
            if (stepShiftM > MAX_ODOM_STEP_SHIFT_M || stepShiftDeg > MAX_ODOM_STEP_SHIFT_DEG) return localOnlyResult()
        }

        val beforeErr = evalGlobalLoopErrorMm(chunks, consistentEdges, initialChunkPoses)
        val afterErr = evalGlobalLoopErrorMm(chunks, consistentEdges, solvedChunkPoses)
        if (!beforeErr.isFinite() || !afterErr.isFinite()) return localOnlyResult()
        if (afterErr >= beforeErr - 0.10) return localOnlyResult()

        // Report total improvement from raw input poses (pre-Stage A) to final solved poses.
        val rawBeforeErr = if (localRes != null) {
            evalGlobalLoopErrorMm(chunks, consistentEdges, chunks.map { frames[it.anchorIdx].pose })
        } else {
            Double.NaN
        }
        val reportedBeforeErr = if (rawBeforeErr.isFinite()) max(beforeErr, rawBeforeErr) else beforeErr

        val refinedFrames = interpolateRefinedFrames(workFrames, chunks, solvedChunkPoses)
        return Result(
            refinedFrames = refinedFrames,
            chunkCount = chunks.size,
            loopEdgesAccepted = consistentEdges.size,
            initialLoopErrorMm = reportedBeforeErr,
            finalLoopErrorMm = afterErr,
            maxPoseShiftMm = maxShiftMm,
            maxPoseShiftDeg = maxShiftDeg,
            localStripsAligned = localRes?.alignedStrips ?: 0,
            vioJumpsRepaired = localRes?.jumpsRepaired ?: 0,
        )
    }

    /**
     * Guarded 3-DoF XYZ-only progressive laser-strip drift alignment fallback.
     *
     * Runs ONLY when visual 6-DoF Global BA did not accept and online visual loop count is zero
     * (e.g. close-up symmetric / round objects like a paper roll or dark/featureless rooms where
     * visual loop closure cannot close). Locks rotation 100% to the calibrated Fold5 MEMS gyro
     * (`0.00°` twist, eliminating rotational sliding on cylinders or flat walls) and aligns
     * contiguous time/travel chunks sequentially against the accumulated world surface using
     * coarse-to-fine Huber-weighted 3-DoF `(dx, dy, dz)` ICP.
     *
     * Strictly fail-closed: returns `null` (leaving all poses untouched) unless cross-chunk
     * overlap error drops by >= 15% and >= 0.45 mm within physical VIO translation drift bounds.
     */
    fun refineTranslationOnly3DoF(frames: List<InputFrame>): Result? {
        val n = frames.size
        if (n < 36) return null

        // 1. Measure total camera path length and capture duration.
        val cumPath = DoubleArray(n)
        var haveTimestamps = true
        for (i in 0 until n) {
            if (!frames[i].timestampSec.isFinite()) haveTimestamps = false
            if (i > 0) {
                cumPath[i] = cumPath[i - 1] + LaserIcp.translationDeltaM(frames[i - 1].pose, frames[i].pose)
            }
        }
        val totalPathM = cumPath[n - 1]
        val durSec = if (haveTimestamps) max(0.0, frames[n - 1].timestampSec - frames[0].timestampSec) else 0.0
        if (totalPathM < 0.40 || (totalPathM < 0.80 && durSec < 12.0)) return null

        // 2. Partition into contiguous ~12.5 s (or ~0.65 m) chunks, bounded to 3..24 chunks.
        val targetChunks = if (durSec >= 20.0) {
            (durSec / 12.5).roundToInt().coerceIn(6, 24)
        } else {
            (totalPathM / 0.65).roundToInt().coerceIn(4, 20)
        }
        val chunkCount = min(targetChunks, n / 6)
        if (chunkCount < 3) return null

        val chunkStarts = IntArray(chunkCount)
        val chunkEnds = IntArray(chunkCount)
        val anchorIdx = IntArray(chunkCount)
        val chunkPathM = DoubleArray(chunkCount)
        val chunkWorldPts = Array(chunkCount) { FloatArray(0) }
        val chunkWorldNrm = Array(chunkCount) { FloatArray(0) }

        val sumX = HashMap<Long, Double>(1024)
        val sumY = HashMap<Long, Double>(1024)
        val sumZ = HashMap<Long, Double>(1024)
        val sumCx = HashMap<Long, Double>(1024)
        val sumCy = HashMap<Long, Double>(1024)
        val sumCz = HashMap<Long, Double>(1024)
        val cnts = HashMap<Long, Int>(1024)
        val chunkVoxelM = 0.004
        val maxPtsPerChunk = 550

        for (c in 0 until chunkCount) {
            val s = (c * n) / chunkCount
            val e = ((c + 1) * n) / chunkCount - 1
            chunkStarts[c] = s
            chunkEnds[c] = e
            anchorIdx[c] = (s + e) / 2
            chunkPathM[c] = max(0.05, cumPath[e] - cumPath[s])

            sumX.clear(); sumY.clear(); sumZ.clear()
            sumCx.clear(); sumCy.clear(); sumCz.clear(); cnts.clear()
            val frameCount = e - s + 1
            val fStride = max(1, frameCount / 90)
            var fi = s
            while (fi <= e) {
                val f = frames[fi]
                val camW = f.pose.cameraCentre()
                val cx = camW[0]; val cy = camW[1]; val cz = camW[2]
                val pts = f.pointsCamM
                var k = 0
                while (k + 2 < pts.size) {
                    val w = f.pose.cameraToWorld(pts[k].toDouble(), pts[k + 1].toDouble(), pts[k + 2].toDouble())
                    val wx = w[0]; val wy = w[1]; val wz = w[2]
                    if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                        val key = packVoxel(wx, wy, wz, chunkVoxelM)
                        sumX[key] = (sumX[key] ?: 0.0) + wx
                        sumY[key] = (sumY[key] ?: 0.0) + wy
                        sumZ[key] = (sumZ[key] ?: 0.0) + wz
                        sumCx[key] = (sumCx[key] ?: 0.0) + cx
                        sumCy[key] = (sumCy[key] ?: 0.0) + cy
                        sumCz[key] = (sumCz[key] ?: 0.0) + cz
                        cnts[key] = (cnts[key] ?: 0) + 1
                    }
                    k += 3
                }
                fi += fStride
            }
            if (cnts.size >= 25) {
                val raw = FloatArray(cnts.size * 3)
                val rawCams = FloatArray(cnts.size * 3)
                var o = 0
                for ((key, cnt) in cnts) {
                    val inv = 1.0 / cnt
                    raw[o] = ((sumX[key] ?: 0.0) * inv).toFloat()
                    raw[o + 1] = ((sumY[key] ?: 0.0) * inv).toFloat()
                    raw[o + 2] = ((sumZ[key] ?: 0.0) * inv).toFloat()
                    rawCams[o] = ((sumCx[key] ?: 0.0) * inv).toFloat()
                    rawCams[o + 1] = ((sumCy[key] ?: 0.0) * inv).toFloat()
                    rawCams[o + 2] = ((sumCz[key] ?: 0.0) * inv).toFloat()
                    o += 3
                }
                // Compute oriented normals on full voxel grid, then stride-cap if > maxPtsPerChunk.
                val rawNrm = estimateCameraOrientedNormals(raw, radiusM = 0.025, camCentres = rawCams)
                val mRaw = raw.size / 3
                if (mRaw <= maxPtsPerChunk) {
                    chunkWorldPts[c] = raw
                    chunkWorldNrm[c] = rawNrm
                } else {
                    val step = mRaw.toDouble() / maxPtsPerChunk.toDouble()
                    val cappedPts = FloatArray(maxPtsPerChunk * 3)
                    val cappedNrm = FloatArray(maxPtsPerChunk * 3)
                    for (k in 0 until maxPtsPerChunk) {
                        val srcO = min(mRaw - 1, (k * step).toInt()) * 3
                        val dstO = k * 3
                        cappedPts[dstO] = raw[srcO]; cappedPts[dstO + 1] = raw[srcO + 1]; cappedPts[dstO + 2] = raw[srcO + 2]
                        cappedNrm[dstO] = rawNrm[srcO]; cappedNrm[dstO + 1] = rawNrm[srcO + 1]; cappedNrm[dstO + 2] = rawNrm[srcO + 2]
                    }
                    chunkWorldPts[c] = cappedPts
                    chunkWorldNrm[c] = cappedNrm
                }
            }
        }
        if (chunkWorldPts[0].size < 25 * 3) return null

        // 3. Progressive coarse-to-fine 3-DoF point-to-plane XYZ-only alignment against accumulated map.
        //    Point-to-plane zeroes tangent boundary pull along newly swept cylinder/wall edges while
        //    locking rotation 100% to the calibrated MEMS gyro (0.00 deg twist).
        val shifts = Array(chunkCount) { DoubleArray(3) }
        val accSurface = LaserIcp.SpatialSurface(cellSizeM = 0.022)
        val rawSurface = LaserIcp.SpatialSurface(cellSizeM = 0.022)

        fun addShiftedToSurface(surf: LaserIcp.SpatialSurface, pts: FloatArray, nrm: FloatArray, sh: DoubleArray) {
            val m = pts.size / 3
            if (m <= 0) return
            if (sh[0] == 0.0 && sh[1] == 0.0 && sh[2] == 0.0) {
                surf.addPoints(pts, normals = nrm, stride = 1)
                return
            }
            val out = FloatArray(m * 3)
            for (i in 0 until m) {
                val p = i * 3
                out[p] = (pts[p] + sh[0]).toFloat()
                out[p + 1] = (pts[p + 1] + sh[1]).toFloat()
                out[p + 2] = (pts[p + 2] + sh[2]).toFloat()
            }
            surf.addPoints(out, normals = nrm, stride = 1)
        }

        fun solveSym3x3(
            h00: Double, h01: Double, h02: Double,
            h11: Double, h12: Double, h22: Double,
            g0: Double, g1: Double, g2: Double,
        ): DoubleArray? {
            val l00 = sqrt(h00)
            if (!l00.isFinite() || l00 < 1e-9) return null
            val l10 = h01 / l00
            val l20 = h02 / l00
            val d11 = h11 - l10 * l10
            if (d11 <= 1e-12 || !d11.isFinite()) return null
            val l11 = sqrt(d11)
            val l21 = (h12 - l20 * l10) / l11
            val d22 = h22 - l20 * l20 - l21 * l21
            if (d22 <= 1e-12 || !d22.isFinite()) return null
            val l22 = sqrt(d22)
            val y0 = g0 / l00
            val y1 = (g1 - l10 * y0) / l11
            val y2 = (g2 - l20 * y0 - l21 * y1) / l22
            val x2 = y2 / l22
            val x1 = (y1 - l21 * x2) / l11
            val x0 = (y0 - l10 * x1 - l20 * x2) / l00
            if (!x0.isFinite() || !x1.isFinite() || !x2.isFinite()) return null
            return doubleArrayOf(x0, x1, x2)
        }

        fun medianSurfaceErrMm(
            surf: LaserIcp.SpatialSurface,
            pts: FloatArray,
            nrm: FloatArray,
            sh: DoubleArray,
            radiusM: Double,
        ): Double {
            val m = pts.size / 3
            val dists = ArrayList<Double>(m)
            for (i in 0 until m) {
                val p = i * 3
                val qx = pts[p].toDouble() + sh[0]
                val qy = pts[p + 1].toDouble() + sh[1]
                val qz = pts[p + 2].toDouble() + sh[2]
                val snx = nrm[p].toDouble(); val sny = nrm[p + 1].toDouble(); val snz = nrm[p + 2].toDouble()
                val hasSrcN = snx * snx + sny * sny + snz * snz > 0.5
                val tid = surf.findNearestCompatible(qx, qy, qz, snx, sny, snz, hasSrcN, radiusM, minNormalDot = 0.35)
                if (tid < 0) continue
                val ex = qx - surf.pointX(tid)
                val ey = qy - surf.pointY(tid)
                val ez = qz - surf.pointZ(tid)
                val err = if (surf.hasNormal(tid)) {
                    abs(surf.normalX(tid) * ex + surf.normalY(tid) * ey + surf.normalZ(tid) * ez)
                } else {
                    sqrt(ex * ex + ey * ey + ez * ez)
                }
                dists.add(err * 1000.0)
            }
            if (dists.size < 30) return Double.NaN
            dists.sort()
            return dists[((dists.size - 1) * 0.5).roundToInt()]
        }

        val zeroShift = doubleArrayOf(0.0, 0.0, 0.0)
        addShiftedToSurface(accSurface, chunkWorldPts[0], chunkWorldNrm[0], zeroShift)
        addShiftedToSurface(rawSurface, chunkWorldPts[0], chunkWorldNrm[0], zeroShift)

        val radii = doubleArrayOf(0.032, 0.022, 0.015, 0.010)
        val huberDeltaM = 0.0025
        val p2pAlpha = 0.012
        val priorW = 2.0
        val evalRadiusM = 0.080
        val beforeErrsMm = ArrayList<Double>(chunkCount)
        val afterErrsMm = ArrayList<Double>(chunkCount)
        var alignedChunks = 0

        for (c in 1 until chunkCount) {
            val pts = chunkWorldPts[c]
            val nrm = chunkWorldNrm[c]
            val prevShift = shifts[c - 1]
            val m = pts.size / 3
            if (m < 25) {
                shifts[c] = prevShift.copyOf()
                continue
            }

            val rawMedMm = medianSurfaceErrMm(rawSurface, pts, nrm, zeroShift, evalRadiusM)

            var sx = prevShift[0]; var sy = prevShift[1]; var sz = prevShift[2]
            val maxStepM = max(0.015, min(0.038, 0.06 * chunkPathM[c]))
            val minMatch = max(35, (m * 0.15).roundToInt())
            var finalMatched = 0

            for (rIdx in radii.indices) {
                val maxD = radii[rIdx]
                repeat(3) {
                    var h00 = priorW; var h01 = 0.0; var h02 = 0.0
                    var h11 = priorW; var h12 = 0.0; var h22 = priorW
                    var g0 = priorW * (prevShift[0] - sx)
                    var g1 = priorW * (prevShift[1] - sy)
                    var g2 = priorW * (prevShift[2] - sz)
                    var matched = 0
                    for (i in 0 until m) {
                        val p = i * 3
                        val qx = pts[p].toDouble() + sx
                        val qy = pts[p + 1].toDouble() + sy
                        val qz = pts[p + 2].toDouble() + sz
                        val snx = nrm[p].toDouble(); val sny = nrm[p + 1].toDouble(); val snz = nrm[p + 2].toDouble()
                        val hasSrcN = snx * snx + sny * sny + snz * snz > 0.5
                        val tid = accSurface.findNearestCompatible(
                            qx, qy, qz, snx, sny, snz, hasSrcN, maxD, minNormalDot = 0.35,
                        )
                        if (tid < 0) continue
                        val ex = accSurface.pointX(tid) - qx
                        val ey = accSurface.pointY(tid) - qy
                        val ez = accSurface.pointZ(tid) - qz
                        if (accSurface.hasNormal(tid)) {
                            val tnx = accSurface.normalX(tid)
                            val tny = accSurface.normalY(tid)
                            val tnz = accSurface.normalZ(tid)
                            val rPlane = tnx * ex + tny * ey + tnz * ez
                            val absR = abs(rPlane)
                            val w = if (absR <= huberDeltaM) 1.0 else huberDeltaM / absR
                            h00 += w * (tnx * tnx + p2pAlpha)
                            h01 += w * (tnx * tny)
                            h02 += w * (tnx * tnz)
                            h11 += w * (tny * tny + p2pAlpha)
                            h12 += w * (tny * tnz)
                            h22 += w * (tnz * tnz + p2pAlpha)
                            g0 += w * (rPlane * tnx + p2pAlpha * ex)
                            g1 += w * (rPlane * tny + p2pAlpha * ey)
                            g2 += w * (rPlane * tnz + p2pAlpha * ez)
                        } else {
                            val d = sqrt(ex * ex + ey * ey + ez * ez)
                            val w = 0.15 * (if (d <= huberDeltaM) 1.0 else huberDeltaM / d)
                            h00 += w; h11 += w; h22 += w
                            g0 += w * ex; g1 += w * ey; g2 += w * ez
                        }
                        matched++
                    }
                    finalMatched = matched
                    if (matched < minMatch) return@repeat
                    val ds = solveSym3x3(h00, h01, h02, h11, h12, h22, g0, g1, g2) ?: return@repeat
                    var nx = sx + ds[0]
                    var ny = sy + ds[1]
                    var nz = sz + ds[2]
                    val stepDx = nx - prevShift[0]
                    val stepDy = ny - prevShift[1]
                    val stepDz = nz - prevShift[2]
                    val stepNorm = sqrt(stepDx * stepDx + stepDy * stepDy + stepDz * stepDz)
                    if (stepNorm > maxStepM) {
                        val sc = maxStepM / stepNorm
                        nx = prevShift[0] + stepDx * sc
                        ny = prevShift[1] + stepDy * sc
                        nz = prevShift[2] + stepDz * sc
                    }
                    sx = nx; sy = ny; sz = nz
                }
            }

            if (finalMatched >= minMatch && sx.isFinite() && sy.isFinite() && sz.isFinite()) {
                shifts[c] = doubleArrayOf(sx, sy, sz)
                val alnMedMm = medianSurfaceErrMm(accSurface, pts, nrm, shifts[c], evalRadiusM)
                if (rawMedMm.isFinite() && alnMedMm.isFinite()) {
                    beforeErrsMm.add(rawMedMm)
                    afterErrsMm.add(alnMedMm)
                    alignedChunks++
                }
            } else {
                shifts[c] = prevShift.copyOf()
            }

            addShiftedToSurface(accSurface, pts, nrm, shifts[c])
            addShiftedToSurface(rawSurface, pts, nrm, zeroShift)
        }

        // 4. Strict fail-closed acceptance gate: require genuine cross-chunk improvement within
        //    physically plausible VIO translation drift bounds.
        if (alignedChunks < max(2, chunkCount / 3)) return null
        beforeErrsMm.sort()
        afterErrsMm.sort()
        val beforeMedMm = beforeErrsMm[((beforeErrsMm.size - 1) * 0.5).roundToInt()]
        val afterMedMm = afterErrsMm[((afterErrsMm.size - 1) * 0.5).roundToInt()]
        if (!beforeMedMm.isFinite() || !afterMedMm.isFinite()) return null
        if (afterMedMm > 6.5) return null
        if (afterMedMm > beforeMedMm * 0.85 || (beforeMedMm - afterMedMm) < 0.45) return null

        var maxShiftMm = 0.0
        for (c in 0 until chunkCount) {
            val sh = shifts[c]
            val mm = sqrt(sh[0] * sh[0] + sh[1] * sh[1] + sh[2] * sh[2]) * 1000.0
            if (!mm.isFinite()) return null
            if (mm > maxShiftMm) maxShiftMm = mm
        }
        val maxAllowedDriftMm = max(25.0, min(95.0, totalPathM * 1000.0 * 0.025))
        if (maxShiftMm < 1.5 || maxShiftMm > maxAllowedDriftMm) return null

        // 5. Smoothly interpolate pure 3-DoF world translation shifts onto every sweep frame
        //    (exact 0.00 deg rotation change — preserves calibrated MEMS gyro heading 100%).
        val refined = ArrayList<InputFrame>(n)
        var seg = 0
        for (fi in 0 until n) {
            while (seg + 1 < chunkCount - 1 && fi > anchorIdx[seg + 1]) {
                seg++
            }
            val sx: Double
            val sy: Double
            val sz: Double
            when {
                fi <= anchorIdx[0] -> {
                    sx = shifts[0][0]; sy = shifts[0][1]; sz = shifts[0][2]
                }
                fi >= anchorIdx[chunkCount - 1] -> {
                    val last = shifts[chunkCount - 1]
                    sx = last[0]; sy = last[1]; sz = last[2]
                }
                else -> {
                    val a0 = anchorIdx[seg]
                    val a1 = anchorIdx[seg + 1]
                    val alpha = if (a1 > a0) ((fi - a0).toDouble() / (a1 - a0).toDouble()).coerceIn(0.0, 1.0) else 0.0
                    val s0 = shifts[seg]
                    val s1 = shifts[seg + 1]
                    sx = s0[0] + (s1[0] - s0[0]) * alpha
                    sy = s0[1] + (s1[1] - s0[1]) * alpha
                    sz = s0[2] + (s1[2] - s0[2]) * alpha
                }
            }
            val p = frames[fi].pose
            val r = p.r
            val tNew = doubleArrayOf(
                p.t[0] - (r[0] * sx + r[1] * sy + r[2] * sz),
                p.t[1] - (r[3] * sx + r[4] * sy + r[5] * sz),
                p.t[2] - (r[6] * sx + r[7] * sy + r[8] * sz),
            )
            refined.add(InputFrame(RigidPose(r.copyOf(), tNew), frames[fi].pointsCamM, frames[fi].timestampSec))
        }

        return Result(
            refinedFrames = refined,
            chunkCount = chunkCount,
            loopEdgesAccepted = 0,
            initialLoopErrorMm = beforeMedMm,
            finalLoopErrorMm = afterMedMm,
            maxPoseShiftMm = maxShiftMm,
            maxPoseShiftDeg = 0.0,
            localStripsAligned = alignedChunks,
            vioJumpsRepaired = 0,
            translationOnly3DoF = true,
        )
    }

    // --------------------------------------------------------- chunking & normals

    private fun buildChunks(frames: List<InputFrame>): List<Chunk> {
        val total = frames.size
        val minFramesPerChunk = max(8, (total + MAX_CHUNKS - 1) / MAX_CHUNKS)
        val maxFramesPerChunk = max(minFramesPerChunk * 2, (total + 9) / 10)

        val ranges = ArrayList<IntRange>()
        var start = 0
        var rotAcc = 0.0
        var transAcc = 0.0
        var ptAcc = 0

        for (i in frames.indices) {
            ptAcc += frames[i].pointsCamM.size / 3
            if (i > start) {
                rotAcc += LaserIcp.rotationDeltaDeg(frames[i - 1].pose, frames[i].pose)
                transAcc += LaserIcp.translationDeltaM(frames[i - 1].pose, frames[i].pose)
            }
            val count = i - start + 1
            val reachedRegular = count >= minFramesPerChunk && ptAcc >= CHUNK_MIN_RAW_PTS && (
                rotAcc >= CHUNK_ROT_DEG ||
                    transAcc >= CHUNK_TRANS_M ||
                    count >= maxFramesPerChunk
                )
            val reachedFastSwing = count >= 10 && ptAcc >= CHUNK_MIN_RAW_PTS && (
                rotAcc >= CHUNK_MAX_ROT_DEG || transAcc >= CHUNK_MAX_TRANS_M
                )
            if ((reachedRegular || reachedFastSwing) && i < total - 1) {
                ranges.add(start..i)
                start = i + 1
                rotAcc = 0.0
                transAcc = 0.0
                ptAcc = 0
            }
        }
        if (start < total) {
            val tailCount = total - start
            if (ranges.isNotEmpty() && (tailCount < minFramesPerChunk / 2 || ptAcc < CHUNK_MIN_RAW_PTS)) {
                val prev = ranges.removeAt(ranges.lastIndex)
                ranges.add(prev.first until total)
            } else {
                ranges.add(start until total)
            }
        }

        // Enforce MAX_CHUNKS strictly by merging the adjacent pair with the smallest combined
        // angular + translational span so fast swings stay cleanly split into rigid chunks.
        while (ranges.size > MAX_CHUNKS) {
            var bestMerge = 0
            var bestSpan = Double.POSITIVE_INFINITY
            for (k in 0 until ranges.size - 1) {
                val pFirst = frames[ranges[k].first].pose
                val pLast = frames[ranges[k + 1].last].pose
                val rotSpan = LaserIcp.rotationDeltaDeg(pFirst, pLast)
                val transSpan = LaserIcp.translationDeltaM(pFirst, pLast)
                val score = rotSpan / CHUNK_ROT_DEG + transSpan / CHUNK_TRANS_M
                if (score < bestSpan) {
                    bestSpan = score
                    bestMerge = k
                }
            }
            val a = ranges[bestMerge]
            val b = ranges[bestMerge + 1]
            ranges[bestMerge] = a.first..b.last
            ranges.removeAt(bestMerge + 1)
        }

        val out = ArrayList<Chunk>(ranges.size)
        for (range in ranges) {
            val chunk = buildSingleChunk(out.size, frames, range)
            if (chunk != null) out.add(chunk)
        }
        return out
    }

    /** Uniformly re-voxelizes a dense local point array to keep at most [maxPts] spatially uniform centroids. */
    private fun uniformVoxelCap(rawPts: FloatArray, maxPts: Int, startVoxelM: Double): Pair<FloatArray, Double> {
        val count = rawPts.size / 3
        if (count <= maxPts) return rawPts to startVoxelM
        var cur = rawPts
        var voxelM = startVoxelM
        val sumX = HashMap<Long, Double>(maxPts * 2)
        val sumY = HashMap<Long, Double>(maxPts * 2)
        val sumZ = HashMap<Long, Double>(maxPts * 2)
        val cnt = HashMap<Long, Int>(maxPts * 2)
        for (pass in 0 until 6) {
            val curCount = cur.size / 3
            if (curCount <= maxPts) break
            // Estimate next uniform grid spacing from surface area scaling (~sqrt(curCount / target)).
            val scale = sqrt(curCount.toDouble() / (maxPts * 0.90)).coerceIn(1.20, 2.2)
            voxelM *= scale
            sumX.clear(); sumY.clear(); sumZ.clear(); cnt.clear()
            for (i in 0 until curCount) {
                val o = i * 3
                val x = cur[o].toDouble()
                val y = cur[o + 1].toDouble()
                val z = cur[o + 2].toDouble()
                val key = packVoxel(x, y, z, voxelM)
                val c = cnt[key]
                if (c == null) {
                    cnt[key] = 1; sumX[key] = x; sumY[key] = y; sumZ[key] = z
                } else {
                    cnt[key] = c + 1
                    sumX[key] = sumX[key]!! + x
                    sumY[key] = sumY[key]!! + y
                    sumZ[key] = sumZ[key]!! + z
                }
            }
            val next = FloatArray(cnt.size * 3)
            var w = 0
            for ((key, c) in cnt) {
                val inv = 1.0 / c
                next[w * 3] = (sumX[key]!! * inv).toFloat()
                next[w * 3 + 1] = (sumY[key]!! * inv).toFloat()
                next[w * 3 + 2] = (sumZ[key]!! * inv).toFloat()
                w++
            }
            cur = next
        }
        val finalCount = cur.size / 3
        if (finalCount <= maxPts) return cur to voxelM
        val sampled = FloatArray(maxPts * 3)
        for (s in 0 until maxPts) {
            val src = (s.toLong() * finalCount / maxPts).toInt()
            sampled[s * 3] = cur[src * 3]
            sampled[s * 3 + 1] = cur[src * 3 + 1]
            sampled[s * 3 + 2] = cur[src * 3 + 2]
        }
        return sampled to voxelM
    }

    private fun buildSingleChunk(id: Int, frames: List<InputFrame>, range: IntRange): Chunk? {
        val anchorIdx = (range.first + range.last) / 2
        val anchorPose = frames[anchorIdx].pose

        // Voxel-downsample all frames in this chunk inside the chunk's local anchor camera frame.
        val sumX = HashMap<Long, Double>()
        val sumY = HashMap<Long, Double>()
        val sumZ = HashMap<Long, Double>()
        val counts = HashMap<Long, Int>()

        for (fi in range) {
            val f = frames[fi]
            val pts = f.pointsCamM
            if (pts.size < 3) continue
            val rel = if (fi == anchorIdx) null else LaserIcp.compose(anchorPose, LaserIcp.invert(f.pose))
            var k = 0
            while (k + 2 < pts.size) {
                val x = pts[k].toDouble()
                val y = pts[k + 1].toDouble()
                val z = pts[k + 2].toDouble()
                k += 3
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.05 || z > 3.0) continue
                val lx: Double
                val ly: Double
                val lz: Double
                if (rel == null) {
                    lx = x; ly = y; lz = z
                } else {
                    val r = rel.r; val t = rel.t
                    lx = r[0] * x + r[1] * y + r[2] * z + t[0]
                    ly = r[3] * x + r[4] * y + r[5] * z + t[1]
                    lz = r[6] * x + r[7] * y + r[8] * z + t[2]
                }
                val key = packVoxel(lx, ly, lz, VOXEL_SIZE_M)
                val c = counts[key]
                if (c == null) {
                    counts[key] = 1
                    sumX[key] = lx
                    sumY[key] = ly
                    sumZ[key] = lz
                } else {
                    counts[key] = c + 1
                    sumX[key] = sumX[key]!! + lx
                    sumY[key] = sumY[key]!! + ly
                    sumZ[key] = sumZ[key]!! + lz
                }
            }
        }

        val totalVoxels = counts.size
        if (totalVoxels < MIN_CHUNK_VOXELS) return null

        val rawLocal = FloatArray(totalVoxels * 3)
        var idx = 0
        for ((key, c) in counts) {
            val inv = 1.0 / c
            rawLocal[idx * 3] = (sumX[key]!! * inv).toFloat()
            rawLocal[idx * 3 + 1] = (sumY[key]!! * inv).toFloat()
            rawLocal[idx * 3 + 2] = (sumZ[key]!! * inv).toFloat()
            idx++
        }

        // Adaptively keep a dense, spatially uniform target surface (<= MAX_TARGET_POINTS) with zero
        // random decimation holes so PCA surface normals stay dense and point-to-plane ICP stays sharp.
        val (localPts, effectiveVoxelM) = uniformVoxelCap(rawLocal, MAX_TARGET_POINTS, VOXEL_SIZE_M)
        val normalRadiusM = max(0.015, (effectiveVoxelM * 3.2).coerceAtMost(0.024))
        val localNormals = estimateCameraOrientedNormals(localPts, normalRadiusM)
        val nPts = localPts.size / 3

        // Select a normal-balanced source subset (<= MAX_SOURCE_POINTS): when a small 3D object
        // sits on a large flat tabletop (85-90% one normal), capping dominant-plane points to <=45%
        // gives 55%+ of ICP points to the actual 3D object walls/corners so tabletops never drown
        // out horizontal alignment or normal-diversity verification, while genuinely flat scenes
        // (with < 24 non-planar points) remain untouched and still fail diversity cleanly.
        val sourceLocalPts: FloatArray
        val sourceLocalNormals: FloatArray
        run {
            val pickedIndices: IntArray = if (nPts > MAX_SOURCE_POINTS) {
                // Find dominant normal direction via 3x3 scatter of localNormals.
                var mxx = 0.0; var mxy = 0.0; var mxz = 0.0
                var myy = 0.0; var myz = 0.0; var mzz = 0.0
                var nValidNrm = 0
                for (i in 0 until nPts) {
                    val o = i * 3
                    val nx = localNormals[o].toDouble()
                    val ny = localNormals[o + 1].toDouble()
                    val nz = localNormals[o + 2].toDouble()
                    if (nx * nx + ny * ny + nz * nz > 0.5) {
                        mxx += nx * nx; mxy += nx * ny; mxz += nx * nz
                        myy += ny * ny; myz += ny * nz; mzz += nz * nz
                        nValidNrm++
                    }
                }
                var domNx = 0.0; var domNy = 0.0; var domNz = 1.0
                var hasDom = false
                if (nValidNrm >= 30) {
                    val eVals = DoubleArray(3)
                    val eVecs = DoubleArray(9)
                    jacobiEigen3x3(mxx, mxy, mxz, myy, myz, mzz, eVals, eVecs)
                    var maxI = 0
                    if (eVals[1] > eVals[maxI]) maxI = 1
                    if (eVals[2] > eVals[maxI]) maxI = 2
                    domNx = eVecs[maxI]; domNy = eVecs[3 + maxI]; domNz = eVecs[6 + maxI]
                    hasDom = true
                }

                val featureIdx = ArrayList<Int>(nPts / 2)
                val planeIdx = ArrayList<Int>(nPts)
                for (i in 0 until nPts) {
                    val o = i * 3
                    val nx = localNormals[o].toDouble()
                    val ny = localNormals[o + 1].toDouble()
                    val nz = localNormals[o + 2].toDouble()
                    val hasN = nx * nx + ny * ny + nz * nz > 0.5
                    if (hasDom && hasN && abs(nx * domNx + ny * domNy + nz * domNz) <= 0.94) {
                        featureIdx.add(i)
                    } else {
                        planeIdx.add(i)
                    }
                }

                fun coarseSubsample(pool: List<Int>, cap: Int): IntArray {
                    if (pool.size <= cap) return pool.toIntArray()
                    val srcVoxelM = VOXEL_SIZE_M * sqrt(pool.size.toDouble() / (cap * 0.85)).coerceAtLeast(1.2)
                    val chosen = LinkedHashMap<Long, Int>(cap * 2)
                    for (i in pool) {
                        val o = i * 3
                        val key = packVoxel(localPts[o].toDouble(), localPts[o + 1].toDouble(), localPts[o + 2].toDouble(), srcVoxelM)
                        val prev = chosen[key]
                        if (prev == null) {
                            chosen[key] = i
                        } else {
                            val prevO = prev * 3
                            val prevHasN = localNormals[prevO] != 0f || localNormals[prevO + 1] != 0f || localNormals[prevO + 2] != 0f
                            val curHasN = localNormals[o] != 0f || localNormals[o + 1] != 0f || localNormals[o + 2] != 0f
                            if (!prevHasN && curHasN) chosen[key] = i
                        }
                    }
                    val arr = chosen.values.toIntArray()
                    if (arr.size <= cap) return arr
                    return IntArray(cap) { s -> arr[(s.toLong() * arr.size / cap).toInt()] }
                }

                if (featureIdx.size >= 24 && planeIdx.size > (MAX_SOURCE_POINTS * 45) / 100) {
                    // Cap dominant-plane points to <= 45% of source budget, prioritizing 3D features/walls!
                    val featKeep = coarseSubsample(featureIdx, (MAX_SOURCE_POINTS * 65) / 100)
                    val planeCap = min((MAX_SOURCE_POINTS * 45) / 100, MAX_SOURCE_POINTS - featKeep.size).coerceAtLeast(80)
                    val planeKeep = coarseSubsample(planeIdx, planeCap)
                    IntArray(featKeep.size + planeKeep.size).also { out ->
                        System.arraycopy(featKeep, 0, out, 0, featKeep.size)
                        System.arraycopy(planeKeep, 0, out, featKeep.size, planeKeep.size)
                    }
                } else {
                    val allIdx = (0 until nPts).toList()
                    coarseSubsample(allIdx, MAX_SOURCE_POINTS)
                }
            } else {
                IntArray(nPts) { it }
            }

            if (pickedIndices.size == nPts) {
                sourceLocalPts = localPts
                sourceLocalNormals = localNormals
            } else {
                sourceLocalPts = FloatArray(pickedIndices.size * 3)
                sourceLocalNormals = FloatArray(pickedIndices.size * 3)
                for (s in pickedIndices.indices) {
                    val so = pickedIndices[s] * 3
                    val dst = s * 3
                    sourceLocalPts[dst] = localPts[so]
                    sourceLocalPts[dst + 1] = localPts[so + 1]
                    sourceLocalPts[dst + 2] = localPts[so + 2]
                    sourceLocalNormals[dst] = localNormals[so]
                    sourceLocalNormals[dst + 1] = localNormals[so + 1]
                    sourceLocalNormals[dst + 2] = localNormals[so + 2]
                }
            }
        }

        val worldPts = FloatArray(nPts * 3)
        val worldNormals = FloatArray(nPts * 3)
        val aabbMin = doubleArrayOf(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY)
        val aabbMax = doubleArrayOf(Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY)

        val r = anchorPose.r
        for (i in 0 until nPts) {
            val o = i * 3
            val w = anchorPose.cameraToWorld(localPts[o].toDouble(), localPts[o + 1].toDouble(), localPts[o + 2].toDouble())
            worldPts[o] = w[0].toFloat()
            worldPts[o + 1] = w[1].toFloat()
            worldPts[o + 2] = w[2].toFloat()
            if (w[0] < aabbMin[0]) aabbMin[0] = w[0]
            if (w[1] < aabbMin[1]) aabbMin[1] = w[1]
            if (w[2] < aabbMin[2]) aabbMin[2] = w[2]
            if (w[0] > aabbMax[0]) aabbMax[0] = w[0]
            if (w[1] > aabbMax[1]) aabbMax[1] = w[1]
            if (w[2] > aabbMax[2]) aabbMax[2] = w[2]

            val nx = localNormals[o].toDouble()
            val ny = localNormals[o + 1].toDouble()
            val nz = localNormals[o + 2].toDouble()
            if (nx * nx + ny * ny + nz * nz > 0.5) {
                // R_world_from_cam = R^T
                worldNormals[o] = (r[0] * nx + r[3] * ny + r[6] * nz).toFloat()
                worldNormals[o + 1] = (r[1] * nx + r[4] * ny + r[7] * nz).toFloat()
                worldNormals[o + 2] = (r[2] * nx + r[5] * ny + r[8] * nz).toFloat()
            }
        }

        val vzLen = sqrt(r[6] * r[6] + r[7] * r[7] + r[8] * r[8]).coerceAtLeast(1e-9)
        val viewDir = doubleArrayOf(r[6] / vzLen, r[7] / vzLen, r[8] / vzLen)

        return Chunk(
            id = id,
            startIdx = range.first,
            endIdx = range.last,
            anchorIdx = anchorIdx,
            anchorPose = anchorPose,
            viewDirWorld = viewDir,
            localPts = localPts,
            localNormals = localNormals,
            sourceLocalPts = sourceLocalPts,
            sourceLocalNormals = sourceLocalNormals,
            worldPts = worldPts,
            worldNormals = worldNormals,
            aabbMin = aabbMin,
            aabbMax = aabbMax,
        )
    }

    /**
     * Estimates local unit surface normals via 3×3 neighborhood PCA, oriented toward the camera
     * optical center `(0, 0, 0)` (or per-point observing camera [camCentres] when in world frame).
     * Leaves `[0, 0, 0]` where neighborhood support is sparse or non-planar.
     */
    internal fun estimateCameraOrientedNormals(
        localPts: FloatArray,
        radiusM: Double,
        camCentres: FloatArray? = null,
    ): FloatArray {
        val n = localPts.size / 3
        val normals = FloatArray(n * 3)
        if (n < NORMAL_MIN_NEIGHBORS) return normals

        val cellSize = radiusM
        val grid = HashMap<Long, ArrayList<Int>>(n * 2)
        for (i in 0 until n) {
            val o = i * 3
            val key = packVoxel(localPts[o].toDouble(), localPts[o + 1].toDouble(), localPts[o + 2].toDouble(), cellSize)
            grid.getOrPut(key) { ArrayList(6) }.add(i)
        }

        val r2 = radiusM * radiusM
        val nbIdx = IntArray(64)
        val eigVals = DoubleArray(3)
        val eigVecs = DoubleArray(9)

        for (i in 0 until n) {
            val o = i * 3
            val px = localPts[o].toDouble()
            val py = localPts[o + 1].toDouble()
            val pz = localPts[o + 2].toDouble()
            val ix = floor(px / cellSize).toInt()
            val iy = floor(py / cellSize).toInt()
            val iz = floor(pz / cellSize).toInt()

            var nbCount = 0
            var mx = 0.0; var my = 0.0; var mz = 0.0
            outer@ for (dz in -1..1) for (dy in -1..1) for (dx in -1..1) {
                val list = grid[packIntKey(ix + dx, iy + dy, iz + dz)] ?: continue
                for (k in 0 until list.size) {
                    val j = list[k]
                    val jo = j * 3
                    val ex = localPts[jo] - px
                    val ey = localPts[jo + 1] - py
                    val ez = localPts[jo + 2] - pz
                    if (ex * ex + ey * ey + ez * ez <= r2) {
                        nbIdx[nbCount++] = j
                        mx += localPts[jo]
                        my += localPts[jo + 1]
                        mz += localPts[jo + 2]
                        if (nbCount >= nbIdx.size) break@outer
                    }
                }
            }
            if (nbCount < NORMAL_MIN_NEIGHBORS) continue

            mx /= nbCount; my /= nbCount; mz /= nbCount
            var cxx = 0.0; var cxy = 0.0; var cxz = 0.0
            var cyy = 0.0; var cyz = 0.0; var czz = 0.0
            for (k in 0 until nbCount) {
                val jo = nbIdx[k] * 3
                val dx = localPts[jo] - mx
                val dy = localPts[jo + 1] - my
                val dz = localPts[jo + 2] - mz
                cxx += dx * dx; cxy += dx * dy; cxz += dx * dz
                cyy += dy * dy; cyz += dy * dz; czz += dz * dz
            }
            val inv = 1.0 / nbCount
            jacobiEigen3x3(
                cxx * inv, cxy * inv, cxz * inv,
                cyy * inv, cyz * inv, czz * inv,
                eigVals, eigVecs,
            )
            // Find smallest, middle, largest eigenvalues.
            var minIdx = 0
            if (eigVals[1] < eigVals[minIdx]) minIdx = 1
            if (eigVals[2] < eigVals[minIdx]) minIdx = 2
            val trace = eigVals[0] + eigVals[1] + eigVals[2]
            if (trace <= 1e-10) continue
            val surfaceVar = eigVals[minIdx] / trace
            // Require a reasonably local surface patch (not a 1D line or noisy ball).
            val otherA = (minIdx + 1) % 3
            val otherB = (minIdx + 2) % 3
            val midVal = min(eigVals[otherA], eigVals[otherB])
            if (surfaceVar > 0.16 || midVal <= 1e-8) continue

            var nx = eigVecs[minIdx]
            var ny = eigVecs[3 + minIdx]
            var nz = eigVecs[6 + minIdx]
            val nLen = sqrt(nx * nx + ny * ny + nz * nz)
            if (nLen < 0.5) continue
            nx /= nLen; ny /= nLen; nz /= nLen
            // Orient toward camera center: (0,0,0) in camera frame, or per-point observing camera in world frame.
            val vx = if (camCentres != null) camCentres[o] - px else -px
            val vy = if (camCentres != null) camCentres[o + 1] - py else -py
            val vz = if (camCentres != null) camCentres[o + 2] - pz else -pz
            if (nx * vx + ny * vy + nz * vz < 0.0) {
                nx = -nx; ny = -ny; nz = -nz
            }
            normals[o] = nx.toFloat()
            normals[o + 1] = ny.toFloat()
            normals[o + 2] = nz.toFloat()
        }
        return normals
    }

    // --------------------------------------------------------- candidate discovery & verification

    private fun computeObjectSpanM(chunks: List<Chunk>): Double {
        var minX = Double.POSITIVE_INFINITY; var minY = Double.POSITIVE_INFINITY; var minZ = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY; var maxY = Double.NEGATIVE_INFINITY; var maxZ = Double.NEGATIVE_INFINITY
        for (c in chunks) {
            minX = min(minX, c.aabbMin[0]); minY = min(minY, c.aabbMin[1]); minZ = min(minZ, c.aabbMin[2])
            maxX = max(maxX, c.aabbMax[0]); maxY = max(maxY, c.aabbMax[1]); maxZ = max(maxZ, c.aabbMax[2])
        }
        return max(maxX - minX, max(maxY - minY, maxZ - minZ)).coerceIn(0.08, 3.0)
    }

    private fun findCandidatePairs(chunks: List<Chunk>, objectSpanM: Double): List<CandidatePair> {
        val gap = if (chunks.size <= 6) 2 else max(MIN_CHUNK_GAP, chunks.size / 4)
        val maxCamDistM = max(0.35, objectSpanM * 1.6)
        val cands = ArrayList<CandidatePair>()
        for (i in chunks.indices) {
            val ci = chunks[i]
            for (j in i + gap until chunks.size) {
                val cj = chunks[j]
                val vDot = ci.viewDirWorld[0] * cj.viewDirWorld[0] +
                    ci.viewDirWorld[1] * cj.viewDirWorld[1] +
                    ci.viewDirWorld[2] * cj.viewDirWorld[2]
                if (vDot < MIN_VIEW_DOT) continue
                if (!aabbOverlaps(ci.aabbMin, ci.aabbMax, cj.aabbMin, cj.aabbMax, AABB_PAD_M)) continue
                if (LaserIcp.translationDeltaM(ci.anchorPose, cj.anchorPose) > maxCamDistM) continue
                // Prioritize wide loop closures (large temporal gap) with well-aligned viewpoints.
                val score = (j - i).toDouble() * (0.5 + 0.5 * vDot)
                cands.add(CandidatePair(i, j, score))
            }
        }
        cands.sortByDescending { it.score }
        if (cands.size <= MAX_ICP_CANDIDATES) return cands
        // Spread candidate budget across distinct revisit regions instead of spending every slot on one
        // start/end cluster, so intermediate back/side revisits close alongside the final 360° seam.
        val picked = ArrayList<CandidatePair>(MAX_ICP_CANDIDATES)
        val deferred = ArrayList<CandidatePair>()
        val countI = IntArray(chunks.size)
        val countJ = IntArray(chunks.size)
        for (c in cands) {
            if (picked.size >= MAX_ICP_CANDIDATES) break
            if (countJ[c.j] < 3 && countI[c.i] < 4) {
                picked.add(c)
                countI[c.i]++
                countJ[c.j]++
            } else {
                deferred.add(c)
            }
        }
        for (c in deferred) {
            if (picked.size >= MAX_ICP_CANDIDATES) break
            picked.add(c)
        }
        return picked
    }

    private fun aabbOverlaps(aMin: DoubleArray, aMax: DoubleArray, bMin: DoubleArray, bMax: DoubleArray, pad: Double): Boolean =
        aMin[0] - pad <= bMax[0] && aMax[0] + pad >= bMin[0] &&
            aMin[1] - pad <= bMax[1] && aMax[1] + pad >= bMin[1] &&
            aMin[2] - pad <= bMax[2] && aMax[2] + pad >= bMin[2]

    internal data class GeometryCheck(val valid: Boolean, val normalCompatFrac: Double, val diversityRatio: Double)

    internal fun verifyConvergedGeometryForTest(
        target: LaserIcp.SpatialSurface,
        sourceLocalPts: FloatArray,
        sourceLocalNormals: FloatArray,
        anchorPose: RigidPose,
        srcPose: RigidPose,
        maxCorrDistM: Double = LOOP_ICP_CONFIG.maxCorrDistM,
    ): GeometryCheck = verifyConvergedGeometryRaw(target, sourceLocalPts, sourceLocalNormals, anchorPose, srcPose, maxCorrDistM)

    private fun verifyConvergedGeometry(
        target: LaserIcp.SpatialSurface,
        src: Chunk,
        srcPose: RigidPose,
        maxCorrDistM: Double,
    ): GeometryCheck = verifyConvergedGeometryRaw(
        target = target,
        pts = src.sourceLocalPts,
        nrm = src.sourceLocalNormals,
        initPose = src.anchorPose,
        srcPose = srcPose,
        maxCorrDistM = maxCorrDistM,
    )

    private fun verifyConvergedGeometryRaw(
        target: LaserIcp.SpatialSurface,
        pts: FloatArray,
        nrm: FloatArray,
        initPose: RigidPose,
        srcPose: RigidPose,
        maxCorrDistM: Double,
    ): GeometryCheck {
        val n = pts.size / 3
        val r = srcPose.r
        var matched = 0
        var normalChecked = 0
        var normalCompatible = 0
        var mxx = 0.0; var mxy = 0.0; var mxz = 0.0
        var myy = 0.0; var myz = 0.0; var mzz = 0.0
        var normAccumCount = 0
        var dcx = 0.0; var dcy = 0.0; var dcz = 0.0

        for (i in 0 until n) {
            val o = i * 3
            val lx = pts[o].toDouble(); val ly = pts[o + 1].toDouble(); val lz = pts[o + 2].toDouble()
            val w = srcPose.cameraToWorld(lx, ly, lz)
            val tid = target.findNearest(w[0], w[1], w[2], maxCorrDistM)
            if (tid < 0) continue
            matched++
            if (target.hasNormal(tid)) {
                val w0 = initPose.cameraToWorld(lx, ly, lz)
                dcx += w[0] - w0[0]; dcy += w[1] - w0[1]; dcz += w[2] - w0[2]
                val tnx = target.normalX(tid)
                val tny = target.normalY(tid)
                val tnz = target.normalZ(tid)
                val lnx = nrm[o].toDouble()
                val lny = nrm[o + 1].toDouble()
                val lnz = nrm[o + 2].toDouble()
                if (lnx * lnx + lny * lny + lnz * lnz > 0.5) {
                    val snx = r[0] * lnx + r[3] * lny + r[6] * lnz
                    val sny = r[1] * lnx + r[4] * lny + r[7] * lnz
                    val snz = r[2] * lnx + r[5] * lny + r[8] * lnz
                    normalChecked++
                    if (snx * tnx + sny * tny + snz * tnz >= MIN_NORMAL_COMPAT_DOT) {
                        normalCompatible++
                    }
                }
                mxx += tnx * tnx; mxy += tnx * tny; mxz += tnx * tnz
                myy += tny * tny; myz += tny * tnz; mzz += tnz * tnz
                normAccumCount++
            }
        }
        // Fail closed (P1-49): sparse/unoriented chunks without enough verified normals must never
        // bypass normal-flip, 3D diversity, and lateral-slide checks.
        if (matched < LOOP_ICP_CONFIG.minInliers) return GeometryCheck(false, 0.0, 0.0)
        if (normalChecked < 15) return GeometryCheck(false, 0.0, 0.0)
        val compatFrac = normalCompatible.toDouble() / normalChecked
        if (compatFrac < MIN_NORMAL_COMPAT_FRAC) return GeometryCheck(false, compatFrac, 0.0)
        if (normAccumCount < 20) return GeometryCheck(false, compatFrac, 0.0)

        // Check full 3D normal-direction rank (lambda_min / lambda_max) AND verify that any large
        // ICP translation (> 15 mm) moved along a direction supported by matched surface normals
        // (u^T M_n u >= 0.08) rather than sliding sideways along a flat tabletop / 2-plane crease.
        val vals = DoubleArray(3)
        val vecs = DoubleArray(9)
        jacobiEigen3x3(mxx, mxy, mxz, myy, myz, mzz, vals, vecs)
        vals.sort() // ascending: vals[0] <= vals[1] <= vals[2]
        val ratio = if (vals[2] > 1e-9) vals[0] / vals[2] else 0.0
        if (ratio < MIN_NORMAL_DIVERSITY_RATIO) {
            return GeometryCheck(false, compatFrac, ratio)
        }
        val invN = 1.0 / normAccumCount
        val sx = dcx * invN; val sy = dcy * invN; val sz = dcz * invN
        val shiftM = sqrt(sx * sx + sy * sy + sz * sz)
        if (shiftM > 0.015) {
            val ux = sx / shiftM; val uy = sy / shiftM; val uz = sz / shiftM
            val motionSupport = (
                ux * (mxx * ux + mxy * uy + mxz * uz) +
                    uy * (mxy * ux + myy * uy + myz * uz) +
                    uz * (mxz * ux + myz * uy + mzz * uz)
                ) * invN
            if (motionSupport < 0.08) {
                return GeometryCheck(false, compatFrac, ratio)
            }
        }
        return GeometryCheck(true, compatFrac, ratio)
    }

    private fun filterConsistentLoopEdges(edges: List<LoopEdge>): List<LoopEdge> {
        if (edges.size < 3) return edges
        val transSorted = edges.map { it.corrTransM }.sorted()
        val rotSorted = edges.map { it.corrRotDeg }.sorted()
        val medTrans = transSorted[transSorted.size / 2]
        val medRot = rotSorted[rotSorted.size / 2]
        val maxTrans = max(0.020, medTrans * 3.0 + 0.015)
        val maxRot = max(5.0, medRot * 3.0 + 4.0)
        return edges.filter { it.corrTransM <= maxTrans && it.corrRotDeg <= maxRot }
    }

    private fun evalPairSurfaceErrorMm(
        target: LaserIcp.SpatialSurface,
        src: Chunk,
        srcPose: RigidPose,
        radiusM: Double,
    ): Double {
        val n = src.sourcePointCount
        val pts = src.sourceLocalPts
        val dists = ArrayList<Double>(n)
        for (i in 0 until n) {
            val o = i * 3
            val w = srcPose.cameraToWorld(pts[o].toDouble(), pts[o + 1].toDouble(), pts[o + 2].toDouble())
            val tid = target.findNearest(w[0], w[1], w[2], radiusM)
            if (tid < 0) continue
            val ex = w[0] - target.pointX(tid)
            val ey = w[1] - target.pointY(tid)
            val ez = w[2] - target.pointZ(tid)
            val err = if (target.hasNormal(tid)) {
                abs(target.normalX(tid) * ex + target.normalY(tid) * ey + target.normalZ(tid) * ez)
            } else {
                sqrt(ex * ex + ey * ey + ez * ez)
            }
            dists.add(err * 1000.0)
        }
        if (dists.size < 20) return Double.NaN
        dists.sort()
        return dists[((dists.size - 1) * 0.5).roundToInt()]
    }

    private fun evalGlobalLoopErrorMm(
        chunks: List<Chunk>,
        edges: List<LoopEdge>,
        chunkPoses: List<RigidPose>,
    ): Double {
        val surfaces = HashMap<Int, LaserIcp.SpatialSurface>()
        fun surf(idx: Int): LaserIcp.SpatialSurface = surfaces.getOrPut(idx) {
            val c = chunks[idx]
            val p = chunkPoses[idx]
            val n = c.pointCount
            val wPts = FloatArray(n * 3)
            val wNrm = FloatArray(n * 3)
            val r = p.r
            for (k in 0 until n) {
                val o = k * 3
                val w = p.cameraToWorld(c.localPts[o].toDouble(), c.localPts[o + 1].toDouble(), c.localPts[o + 2].toDouble())
                wPts[o] = w[0].toFloat(); wPts[o + 1] = w[1].toFloat(); wPts[o + 2] = w[2].toFloat()
                val lnx = c.localNormals[o].toDouble()
                val lny = c.localNormals[o + 1].toDouble()
                val lnz = c.localNormals[o + 2].toDouble()
                if (lnx * lnx + lny * lny + lnz * lnz > 0.5) {
                    wNrm[o] = (r[0] * lnx + r[3] * lny + r[6] * lnz).toFloat()
                    wNrm[o + 1] = (r[1] * lnx + r[4] * lny + r[7] * lnz).toFloat()
                    wNrm[o + 2] = (r[2] * lnx + r[5] * lny + r[8] * lnz).toFloat()
                }
            }
            LaserIcp.SpatialSurface(cellSizeM = SURFACE_CELL_SIZE_M).apply { addPoints(wPts, wNrm, stride = 1) }
        }

        var sum = 0.0
        var count = 0
        for (e in edges) {
            val err = evalPairSurfaceErrorMm(surf(e.i), chunks[e.j], chunkPoses[e.j], EVAL_RADIUS_M)
            if (err.isFinite()) {
                sum += err
                count++
            }
        }
        return if (count > 0) sum / count else Double.NaN
    }

    // --------------------------------------------------------- smooth SE(3) frame interpolation

    private fun interpolateRefinedFrames(
        frames: List<InputFrame>,
        chunks: List<Chunk>,
        solvedChunkPoses: List<RigidPose>,
    ): List<InputFrame> {
        // World-space correction per chunk anchor: P_new = P_old * D_c, where D_c = inv(P_old_c) * P_new_c.
        val deltas = Array(chunks.size) { c ->
            LaserIcp.compose(LaserIcp.invert(chunks[c].anchorPose), solvedChunkPoses[c])
        }
        val anchors = IntArray(chunks.size) { c -> chunks[c].anchorIdx }
        val out = ArrayList<InputFrame>(frames.size)
        var seg = 0
        for (fi in frames.indices) {
            while (seg + 1 < anchors.size - 1 && fi > anchors[seg + 1]) {
                seg++
            }
            val dInterp = when {
                fi <= anchors[0] -> deltas[0]
                fi >= anchors[anchors.lastIndex] -> deltas[deltas.lastIndex]
                else -> {
                    val a0 = anchors[seg]
                    val a1 = anchors[seg + 1]
                    val alpha = if (a1 > a0) (fi - a0).toDouble() / (a1 - a0).toDouble() else 0.0
                    interpSe3(deltas[seg], deltas[seg + 1], alpha.coerceIn(0.0, 1.0))
                }
            }
            val newPose = LaserIcp.compose(frames[fi].pose, dInterp)
            out.add(InputFrame(newPose, frames[fi].pointsCamM, frames[fi].timestampSec))
        }
        return out
    }

    /** Smooth geodesic interpolation between two small SE(3) correction transforms `a` and `b`. */
    internal fun interpSe3(a: RigidPose, b: RigidPose, alpha: Double): RigidPose {
        val relR = mul3(transpose3(a.r), b.r)
        val w = logSO3(relR)
        val stepR = expSO3(w[0] * alpha, w[1] * alpha, w[2] * alpha)
        val r = mul3(a.r, stepR)
        val t = doubleArrayOf(
            a.t[0] + (b.t[0] - a.t[0]) * alpha,
            a.t[1] + (b.t[1] - a.t[1]) * alpha,
            a.t[2] + (b.t[2] - a.t[2]) * alpha,
        )
        return RigidPose(r, t)
    }

    // --------------------------------------------------------- math helpers

    private fun packVoxel(x: Double, y: Double, z: Double, cellSize: Double): Long =
        packIntKey(floor(x / cellSize).toInt(), floor(y / cellSize).toInt(), floor(z / cellSize).toInt())

    private fun packIntKey(ix: Int, iy: Int, iz: Int): Long =
        (ix.toLong() and 0x1fffffL) or
            ((iy.toLong() and 0x1fffffL) shl 21) or
            ((iz.toLong() and 0x1fffffL) shl 42)

    /** Exact cyclic Jacobi eigendecomposition for a 3×3 symmetric matrix; eigenvectors stored as columns. */
    private fun jacobiEigen3x3(
        a00: Double, a01: Double, a02: Double,
        a11: Double, a12: Double, a22: Double,
        outVals: DoubleArray,
        outVecs: DoubleArray,
    ) {
        val m = doubleArrayOf(
            a00, a01, a02,
            a01, a11, a12,
            a02, a12, a22,
        )
        outVecs[0] = 1.0; outVecs[1] = 0.0; outVecs[2] = 0.0
        outVecs[3] = 0.0; outVecs[4] = 1.0; outVecs[5] = 0.0
        outVecs[6] = 0.0; outVecs[7] = 0.0; outVecs[8] = 1.0

        val pairs = arrayOf(intArrayOf(0, 1), intArrayOf(0, 2), intArrayOf(1, 2))
        repeat(8) {
            var off = 0.0
            for (pr in pairs) {
                val p = pr[0]; val q = pr[1]
                val mpq = m[p * 3 + q]
                off += abs(mpq)
                if (abs(mpq) < 1e-15) continue
                val tau = (m[q * 3 + q] - m[p * 3 + p]) / (2.0 * mpq)
                val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
                val c = 1.0 / sqrt(1.0 + t * t)
                val s = t * c
                val mpp = m[p * 3 + p]
                val mqq = m[q * 3 + q]
                m[p * 3 + p] = mpp - t * mpq
                m[q * 3 + q] = mqq + t * mpq
                m[p * 3 + q] = 0.0
                m[q * 3 + p] = 0.0
                val r = 3 - p - q
                val mrp = m[r * 3 + p]
                val mrq = m[r * 3 + q]
                m[r * 3 + p] = c * mrp - s * mrq
                m[p * 3 + r] = m[r * 3 + p]
                m[r * 3 + q] = s * mrp + c * mrq
                m[q * 3 + r] = m[r * 3 + q]
                for (row in 0 until 3) {
                    val vp = outVecs[row * 3 + p]
                    val vq = outVecs[row * 3 + q]
                    outVecs[row * 3 + p] = c * vp - s * vq
                    outVecs[row * 3 + q] = s * vp + c * vq
                }
            }
            if (off < 1e-13) return@repeat
        }
        outVals[0] = m[0]
        outVals[1] = m[4]
        outVals[2] = m[8]
    }

    private fun expSO3(x: Double, y: Double, z: Double): DoubleArray {
        val th = sqrt(x * x + y * y + z * z)
        if (th < 1e-12) return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val nx = x / th; val ny = y / th; val nz = z / th
        val c = cos(th); val s = sin(th); val t = 1.0 - c
        return doubleArrayOf(
            c + nx * nx * t, nx * ny * t - nz * s, nx * nz * t + ny * s,
            ny * nx * t + nz * s, c + ny * ny * t, ny * nz * t - nx * s,
            nz * nx * t - ny * s, nz * ny * t + nx * s, c + nz * nz * t,
        )
    }

    private fun logSO3(m: DoubleArray): DoubleArray = PatchPoseGraph.logSO3(m)

    private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val o = DoubleArray(9)
        for (r in 0..2) for (c in 0..2) {
            o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
        }
        return o
    }

    private fun transpose3(a: DoubleArray): DoubleArray = doubleArrayOf(
        a[0], a[3], a[6],
        a[1], a[4], a[7],
        a[2], a[5], a[8],
    )
}
