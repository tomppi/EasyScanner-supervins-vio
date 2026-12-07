package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Calibration-free multi-view VIO-orbit rigid laser-plane self-calibrator.
 *
 * When a laser scan is captured with a frozen rigid laser plane whose baseline/tilt was
 * bootstrapped from short-baseline (15 mm) Wide↔Ultrawide stereo, small Wide OIS or
 * focus-breathing shifts can bias the fitted baseline by 20–35%, causing a visible parallel
 * "double wall" when the camera orbits around the object.
 *
 * Because every recorded camera-frame point `P_c = (x, y, z)` lies on the exact undistorted
 * Wide camera ray `r = (x/z, y/z, 1)`, a multi-angle VIO orbit (`>= 25°`, `~200–300 mm`
 * motion baseline from fixed-focus Ultrawide Stereo-VIO) strongly observes the true rigid
 * laser plane `(nx, ny, nz, d)`. Optimizing `(nx, ny, nz, d)` to align overlapping multi-view
 * passes collapses double walls to ~2–4 mm without needing a ChArUco board.
 */
object VioLaserPlaneRefiner {

    data class InputFrame(
        val pose: RigidPose,
        val pointsCamM: FloatArray,
    )

    data class RefinementResult(
        val initialPlane: AutoLaserPlane.PlaneModel,
        val refinedPlane: AutoLaserPlane.PlaneModel,
        val initialErrorMm: Double,
        val refinedErrorMm: Double,
        val viewAngleSpanDeg: Double,
        val clusterCount: Int,
    )

    private class ViewCluster(
        val count: Int,
        val rx: FloatArray,
        val ry: FloatArray,
        // Packed per-ray inverse pose: R_cw (9 floats) + t_cw (3 floats) = 12 floats per ray.
        val r0: FloatArray, val r1: FloatArray, val r2: FloatArray,
        val r3: FloatArray, val r4: FloatArray, val r5: FloatArray,
        val r6: FloatArray, val r7: FloatArray, val r8: FloatArray,
        val t0: FloatArray, val t1: FloatArray, val t2: FloatArray,
    ) {
        val wx = FloatArray(count)
        val wy = FloatArray(count)
        val wz = FloatArray(count)
        var validCount = 0
    }

    /**
     * Attempts to refine the rigid laser plane from multi-view VIO frames.
     *
     * Returns `null` if:
     * - the recorded points do not lie on a single frozen rigid plane,
     * - the camera did not orbit across >= 2 distinct viewpoints (`>= 25°` apart), or
     * - the initial plane is already well-aligned (never perturbs an already-calibrated plane).
     */
    fun refine(frames: List<InputFrame>): RefinementResult? {
        if (frames.size < 16) return null

        val initial = fitInitialPlaneMm(frames) ?: return null
        if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) return null

        // Extract viewing direction (+Z_cam in world = row 2 of R_cw) for every frame with laser points.
        val validFrames = ArrayList<Pair<InputFrame, DoubleArray>>(frames.size)
        for (f in frames) {
            if (f.pointsCamM.size >= MIN_POINTS_PER_FRAME * 3) {
                val r = f.pose.r
                val len = sqrt(r[6] * r[6] + r[7] * r[7] + r[8] * r[8])
                if (len > 0.9) {
                    validFrames.add(f to doubleArrayOf(r[6] / len, r[7] / len, r[8] / len))
                }
            }
        }
        if (validFrames.size < 16) return null

        // Greedy farthest-point selection of distinct viewpoint clusters (>= 25° apart).
        val centers = ArrayList<DoubleArray>(MAX_CLUSTERS)
        centers.add(validFrames.first().second)
        var maxSpanDeg = 0.0
        while (centers.size < MAX_CLUSTERS) {
            var bestIdx = -1
            var bestMinAngle = 0.0
            for (i in validFrames.indices) {
                val v = validFrames[i].second
                var minAng = 180.0
                for (c in centers) {
                    val ang = angleDeg(v, c)
                    if (ang < minAng) minAng = ang
                }
                if (minAng > bestMinAngle) {
                    bestMinAngle = minAng
                    bestIdx = i
                }
            }
            if (bestMinAngle > maxSpanDeg) maxSpanDeg = bestMinAngle
            if (bestIdx < 0 || bestMinAngle < MIN_CLUSTER_SEP_DEG) break
            centers.add(validFrames[bestIdx].second)
        }
        if (centers.size < 2 || maxSpanDeg < MIN_CLUSTER_SEP_DEG) return null

        // Assign each frame to its closest viewpoint cluster within 22°.
        val buckets = Array(centers.size) { ArrayList<InputFrame>() }
        for ((f, v) in validFrames) {
            var bestC = -1
            var bestAng = MAX_ASSIGN_ANGLE_DEG
            for (c in centers.indices) {
                val ang = angleDeg(v, centers[c])
                if (ang < bestAng) {
                    bestAng = ang
                    bestC = c
                }
            }
            if (bestC >= 0) buckets[bestC].add(f)
        }

        val maxClusterZM = if (initial.baselineMm > 180.0) 1.35f else 0.90f
        val maxEvalZM = if (initial.baselineMm > 180.0) 1.60f else 1.10f

        val clusters = ArrayList<ViewCluster>()
        val clusterDirs = ArrayList<DoubleArray>()
        for (idx in buckets.indices) {
            val b = buckets[idx]
            if (b.size >= MIN_FRAMES_PER_CLUSTER) {
                val vc = buildCluster(b, MAX_RAYS_PER_CLUSTER, maxClusterZM)
                if (vc.count >= 40) {
                    clusters.add(vc)
                    clusterDirs.add(centers[idx])
                }
            }
        }
        if (clusters.size < 2) return null

        // Score adjacent viewpoint pairs (22°..85° apart) that genuinely see overlapping faces
        // rather than opposite sides of an object on wide 100°–360° orbits.
        val evalPairs = ArrayList<Pair<Int, Int>>()
        for (aIdx in clusters.indices) {
            for (bIdx in clusters.indices) {
                if (aIdx == bIdx) continue
                val sep = angleDeg(clusterDirs[aIdx], clusterDirs[bIdx])
                if (sep in 22.0..85.0) evalPairs.add(aIdx to bIdx)
            }
        }
        if (evalPairs.isEmpty()) {
            for (aIdx in clusters.indices) {
                for (bIdx in clusters.indices) {
                    if (aIdx != bIdx) evalPairs.add(aIdx to bIdx)
                }
            }
        }

        // Orthonormal tangent frame (u, v) around n0:
        // u = projection of +Z onto plane orthogonal to n0 (horizontal tilt / depth scale axis),
        // v = n0 × u (vertical roll axis).
        val n0x = initial.nx; val n0y = initial.ny; val n0z = initial.nz
        val dotZ = n0z
        var ux = -dotZ * n0x
        var uy = -dotZ * n0y
        var uz = 1.0 - dotZ * n0z
        val uLen = sqrt(ux * ux + uy * uy + uz * uz)
        if (uLen < 1e-4) {
            ux = 1.0; uy = 0.0; uz = 0.0
        } else {
            ux /= uLen; uy /= uLen; uz /= uLen
        }
        val vx = n0y * uz - n0z * uy
        val vy = n0z * ux - n0x * uz
        val vz = n0x * uy - n0y * ux

        val totalRays = clusters.sumOf { it.count }
        val distScratch = FloatArray(MAX_RAYS_PER_CLUSTER)

        fun planeNormal(alphaDeg: Double, betaDeg: Double, outN: DoubleArray) {
            val ta = tan(Math.toRadians(alphaDeg))
            val tb = tan(Math.toRadians(betaDeg))
            val nx = n0x + ta * ux + tb * vx
            val ny = n0y + ta * uy + tb * vy
            val nz = n0z + ta * uz + tb * vz
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            outN[0] = nx / len
            outN[1] = ny / len
            outN[2] = nz / len
        }

        val tmpN = DoubleArray(3)
        fun evalCandidate(alphaDeg: Double, betaDeg: Double, baselineMm: Double): Double {
            if (baselineMm < MIN_BASELINE_MM || baselineMm > MAX_BASELINE_MM) return Double.POSITIVE_INFINITY
            planeNormal(alphaDeg, betaDeg, tmpN)
            val nx = tmpN[0].toFloat()
            val ny = tmpN[1].toFloat()
            val nz = tmpN[2].toFloat()
            val dM = (baselineMm * 0.001).toFloat()

            var validTotal = 0
            for (c in clusters) {
                var w = 0
                val n = c.count
                for (i in 0 until n) {
                    val rx = c.rx[i]
                    val ry = c.ry[i]
                    val denom = nx * rx + ny * ry + nz
                    if (denom <= 0.025f) continue
                    val z = dM / denom
                    if (z < 0.06f || z > maxEvalZM) continue
                    val xc = rx * z
                    val yc = ry * z
                    val dx = xc - c.t0[i]
                    val dy = yc - c.t1[i]
                    val dz = z - c.t2[i]
                    c.wx[w] = c.r0[i] * dx + c.r3[i] * dy + c.r6[i] * dz
                    c.wy[w] = c.r1[i] * dx + c.r4[i] * dy + c.r7[i] * dz
                    c.wz[w] = c.r2[i] * dx + c.r5[i] * dy + c.r8[i] * dz
                    w++
                }
                c.validCount = w
                if (w < 25) return Double.POSITIVE_INFINITY
                validTotal += w
            }
            if (validTotal < (totalRays * 0.72).toInt()) return Double.POSITIVE_INFINITY

            // Symmetric robust nearest-neighbor alignment across overlapping viewpoint pairs
            // (query up to QUERY_RAYS_PER_CLUSTER evenly spaced points against all dense dst points).
            var pairSum = 0.0
            var pairCount = 0
            for ((aIdx, bIdx) in evalPairs) {
                val a = clusters[aIdx]
                val b = clusters[bIdx]
                val an = a.validCount
                val bn = b.validCount
                val qStep = max(1, an / QUERY_RAYS_PER_CLUSTER)
                var qCount = 0
                var i = 0
                while (i < an && qCount < distScratch.size) {
                    val ax = a.wx[i]; val ay = a.wy[i]; val az = a.wz[i]
                    var bestD2 = Float.POSITIVE_INFINITY
                    for (j in 0 until bn) {
                        val ddx = ax - b.wx[j]
                        val ddy = ay - b.wy[j]
                        val ddz = az - b.wz[j]
                        val d2 = ddx * ddx + ddy * ddy + ddz * ddz
                        if (d2 < bestD2) bestD2 = d2
                    }
                    distScratch[qCount++] = sqrt(bestD2) * 1000f
                    i += qStep
                }
                if (qCount < 16) continue
                distScratch.sort(0, qCount)
                // Blend p25 and p40 to score overlapping faces cleanly while ignoring non-overlapping backs.
                val p25 = distScratch[(qCount * 25) / 100].toDouble()
                val p40 = distScratch[(qCount * 40) / 100].toDouble()
                pairSum += 0.5 * (p25 + p40)
                pairCount++
            }
            return if (pairCount > 0) pairSum / pairCount else Double.POSITIVE_INFINITY
        }

        val d0 = initial.baselineMm
        val initialErr = evalCandidate(0.0, 0.0, d0)
        if (!initialErr.isFinite()) return null

        // Stage 1: Coarse 2D grid over tilt alpha (-12..+12 deg) and baseline (0.65x..2.35x d0).
        val dLo = max(MIN_BASELINE_MM, d0 * 0.65)
        val dHi = min(MAX_BASELINE_MM, max(d0 * 2.35, 110.0))
        val dSteps = 16
        var bestScore = initialErr
        var bestAlpha = 0.0
        var bestBeta = 0.0
        var bestD = d0

        var secondScore = Double.POSITIVE_INFINITY
        var secondAlpha = 0.0
        var secondD = d0

        for (ai in -5..5) {
            val alpha = ai * 2.4
            for (di in 0..dSteps) {
                val d = dLo + (dHi - dLo) * (di.toDouble() / dSteps)
                val sc = evalCandidate(alpha, 0.0, d)
                if (sc < bestScore) {
                    if (abs(alpha - bestAlpha) >= 3.0 || abs(d - bestD) >= 8.0) {
                        secondScore = bestScore; secondAlpha = bestAlpha; secondD = bestD
                    }
                    bestScore = sc; bestAlpha = alpha; bestD = d
                } else if (sc < secondScore && (abs(alpha - bestAlpha) >= 3.0 || abs(d - bestD) >= 8.0)) {
                    secondScore = sc; secondAlpha = alpha; secondD = d
                }
            }
        }

        // Stage 2: Fine polish around best (and runner-up if distinct).
        val medDStep = max(1.5, (dHi - dLo) / (dSteps * 6.0))
        val microDStep = max(0.5, medDStep * 0.25)
        fun polish(startA: Double, startB: Double, startD: Double): DoubleArray {
            var ca = startA; var cb = startB; var cd = startD
            var cScore = evalCandidate(ca, cb, cd)
            // Medium 2D neighborhood
            val a0 = ca; val dStart = cd
            for (da in -4..4) {
                val a = (a0 + da * 0.6).coerceIn(-MAX_TILT_DEG, MAX_TILT_DEG)
                for (dd in -4..4) {
                    val d = (dStart + dd * medDStep).coerceIn(MIN_BASELINE_MM, MAX_BASELINE_MM)
                    val sc = evalCandidate(a, cb, d)
                    if (sc < cScore) {
                        cScore = sc; ca = a; cd = d
                    }
                }
            }
            // Roll beta sweep
            val b0 = cb
            for (db in -4..4) {
                val b = (b0 + db * 1.0).coerceIn(-MAX_ROLL_DEG, MAX_ROLL_DEG)
                val sc = evalCandidate(ca, b, cd)
                if (sc < cScore) {
                    cScore = sc; cb = b
                }
            }
            // Final micro polish
            val a1 = ca; val b1 = cb; val d1 = cd
            for (da in -3..3) {
                val a = (a1 + da * 0.2).coerceIn(-MAX_TILT_DEG, MAX_TILT_DEG)
                for (dd in -3..3) {
                    val d = (d1 + dd * microDStep).coerceIn(MIN_BASELINE_MM, MAX_BASELINE_MM)
                    val sc = evalCandidate(a, b1, d)
                    if (sc < cScore) {
                        cScore = sc; ca = a; cd = d
                    }
                }
            }
            return doubleArrayOf(cScore, ca, cb, cd)
        }

        var polished = polish(bestAlpha, bestBeta, bestD)
        if (secondScore.isFinite() && secondScore < initialErr) {
            val alt = polish(secondAlpha, 0.0, secondD)
            if (alt[0] < polished[0]) polished = alt
        }

        val finalScore = polished[0]
        val finalAlpha = polished[1]
        val finalBeta = polished[2]
        val finalD = polished[3]

        // Strict guardrail: require meaningful improvement AND a tight post-refinement residual
        // so large 360° VIO drift is never falsely absorbed into an extreme laser-plane baseline shift.
        val improvementMm = initialErr - finalScore
        val baselineRatio = if (d0 > 1e-6) max(finalD / d0, d0 / finalD) else Double.POSITIVE_INFINITY
        if (!finalScore.isFinite() ||
            finalScore > MAX_ACCEPTED_ERROR_MM ||
            improvementMm < MIN_IMPROVEMENT_MM ||
            finalScore > initialErr * (1.0 - MIN_IMPROVEMENT_FRAC) ||
            (baselineRatio > MAX_UNVERIFIED_BASELINE_RATIO && finalScore > AutoLaserPlane.MAX_TRUSTED_VIO_MAD_MM)
        ) {
            return null
        }

        planeNormal(finalAlpha, finalBeta, tmpN)
        val refined = AutoLaserPlane.PlaneModel(
            nx = tmpN[0],
            ny = tmpN[1],
            nz = tmpN[2],
            dMm = -finalD,
            residualMadMm = finalScore,
            inlierCount = totalRays,
            zSpanMm = initial.zSpanMm,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        return RefinementResult(
            initialPlane = initial,
            refinedPlane = refined,
            initialErrorMm = initialErr,
            refinedErrorMm = finalScore,
            viewAngleSpanDeg = maxSpanDeg,
            clusterCount = clusters.size,
        )
    }

    /**
     * Scale-preserving 1-DoF laser-plane roll self-calibration.
     *
     * A short-baseline (15 mm) Wide↔UW stereo bootstrap can lock a laser plane with a 1–3° roll
     * bias around the camera optical axis (`ny` for a vertical stripe, `nx` for a horizontal
     * stripe). That small roll bias tilts every single reconstructed tabletop stripe by 5–7° to
     * camera-right, creating a 10–14° rotating cone across a 360° orbit that breaks loop closure.
     *
     * By sweeping ONLY the minor plane-normal component while holding `nz` and baseline `dMm`
     * strictly fixed, this pass cannot shrink, stretch, or warp object dimensions, and only
     * accepts when multi-view per-frame stripe flatness collapses by >= 45% to <= 1.2 mm across
     * all yaw angles.
     */
    fun refineRollOnly(frames: List<InputFrame>): RefinementResult? {
        if (frames.size < 24) return null
        val initial = fitInitialPlaneMm(frames) ?: return null
        if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) return null

        val verticalStripe = abs(initial.nx) >= abs(initial.ny)
        val majorSign = if (verticalStripe) {
            if (initial.nx >= 0.0) 1.0 else -1.0
        } else {
            if (initial.ny >= 0.0) 1.0 else -1.0
        }
        val minor0 = if (verticalStripe) initial.ny else initial.nx
        val nz0 = initial.nz
        val negDM = -initial.dMm * 0.001

        class StripeSample(
            val cz: Double,
            val r02: Double,
            val r12: Double,
            val r22: Double,
            val rx: FloatArray,
            val ry: FloatArray,
        )

        val samples = ArrayList<StripeSample>(220)
        val yaws = ArrayList<Double>(220)
        val step = max(1, frames.size / 220)
        val wzScratch = DoubleArray(512)

        val maxZFilterM = max(0.70, initial.baselineMm * 0.003).coerceAtMost(1.10)
        val maxZProjM = max(1.00, maxZFilterM + 0.30)

        var fi = 0
        while (fi < frames.size) {
            val f = frames[fi]
            fi += step
            val pts = f.pointsCamM
            val n = pts.size / 3
            if (n < 20) continue
            val r = f.pose.r
            val t = f.pose.t
            // Camera center Z in world: -(r[2]*t[0] + r[5]*t[1] + r[8]*t[2])
            val cz = -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2])
            val r02 = r[2]; val r12 = r[5]; val r22 = r[8]
            val pStep = max(1, n / 120)
            var m = 0
            var pi = 0
            while (pi < n && m < wzScratch.size) {
                val x = pts[pi * 3].toDouble()
                val y = pts[pi * 3 + 1].toDouble()
                val z = pts[pi * 3 + 2].toDouble()
                pi += pStep
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.08 || z > maxZFilterM) continue
                wzScratch[m++] = cz + r02 * x + r12 * y + r22 * z
            }
            if (m < 14) continue
            wzScratch.sort(0, m)
            val zCut = wzScratch[(m * 35) / 100] + 0.008

            val rxList = FloatArray(m)
            val ryList = FloatArray(m)
            var minSpan = Double.POSITIVE_INFINITY
            var maxSpan = Double.NEGATIVE_INFINITY
            var k = 0
            pi = 0
            while (pi < n && k < m) {
                val x = pts[pi * 3].toDouble()
                val y = pts[pi * 3 + 1].toDouble()
                val z = pts[pi * 3 + 2].toDouble()
                pi += pStep
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.08 || z > maxZFilterM) continue
                val wz = cz + r02 * x + r12 * y + r22 * z
                if (wz <= zCut) {
                    rxList[k] = (x / z).toFloat()
                    ryList[k] = (y / z).toFloat()
                    val coord = if (verticalStripe) y else x
                    if (coord < minSpan) minSpan = coord
                    if (coord > maxSpan) maxSpan = coord
                    k++
                }
            }
            if (k >= 10 && (maxSpan - minSpan) >= 0.060) {
                samples.add(StripeSample(cz, r02, r12, r22, rxList.copyOf(k), ryList.copyOf(k)))
                yaws.add(Math.toDegrees(kotlin.math.atan2(r[7], r[6])))
            }
        }
        if (samples.size < 16) return null

        // Require multi-view yaw coverage (>= 45°) so a physically tilted single-angle ramp can
        // never masquerade as a camera-fixed laser-plane roll bias.
        var yawSpanDeg = 0.0
        for (i in yaws.indices) {
            for (j in i + 1 until yaws.size) {
                var d = abs(yaws[j] - yaws[i])
                if (d > 180.0) d = 360.0 - d
                if (d > yawSpanDeg) yawSpanDeg = d
            }
        }
        if (yawSpanDeg < 45.0) return null

        val frameMads = DoubleArray(samples.size)
        val zBuf = DoubleArray(512)
        val devBuf = DoubleArray(512)

        fun evalMinor(minor: Double): DoubleArray? {
            val sq = 1.0 - minor * minor - nz0 * nz0
            if (sq <= 0.25) return null
            val major = majorSign * sqrt(sq)
            val nx = if (verticalStripe) major else minor
            val ny = if (verticalStripe) minor else major
            var validFrames = 0
            for (s in samples) {
                val k = s.rx.size
                var c = 0
                for (i in 0 until k) {
                    val rx = s.rx[i].toDouble()
                    val ry = s.ry[i].toDouble()
                    val den = nx * rx + ny * ry + nz0
                    if (den <= 0.03) continue
                    val z = negDM / den
                    if (!z.isFinite() || z < 0.06 || z > maxZProjM) continue
                    zBuf[c++] = s.cz + z * (s.r02 * rx + s.r12 * ry + s.r22)
                }
                if (c < 8) continue
                zBuf.sort(0, c)
                val med = zBuf[c / 2]
                for (i in 0 until c) devBuf[i] = abs(zBuf[i] - med)
                devBuf.sort(0, c)
                frameMads[validFrames++] = devBuf[c / 2] * 1000.0
            }
            if (validFrames < (samples.size * 3) / 4) return null
            frameMads.sort(0, validFrames)
            val p50 = frameMads[validFrames / 2]
            val p75 = frameMads[(validFrames * 3) / 4]
            return doubleArrayOf(p50, p75)
        }

        val initEval = evalMinor(minor0) ?: return null
        val initP50 = initEval[0]
        val initP75 = initEval[1]
        if (!initP50.isFinite() || initP50 < ROLL_MIN_INITIAL_MAD_MM) return null

        var bestMinor = minor0
        var bestEval = initEval
        // Coarse sweep +-0.085 (~ +-4.9 deg roll)
        for (i in -10..10) {
            val cand = minor0 + i * 0.008
            val ev = evalMinor(cand) ?: continue
            if (ev[0] < bestEval[0]) {
                bestEval = ev
                bestMinor = cand
            }
        }
        // Fine polish (0.002 then 0.0005)
        for (stepFine in doubleArrayOf(0.002, 0.0005)) {
            val c0 = bestMinor
            for (i in -4..4) {
                val cand = (c0 + i * stepFine).coerceIn(minor0 - ROLL_MAX_DELTA_MINOR, minor0 + ROLL_MAX_DELTA_MINOR)
                val ev = evalMinor(cand) ?: continue
                if (ev[0] < bestEval[0]) {
                    bestEval = ev
                    bestMinor = cand
                }
            }
        }

        val deltaMinor = abs(bestMinor - minor0)
        val bestP50 = bestEval[0]
        val bestP75 = bestEval[1]
        if (deltaMinor < ROLL_MIN_DELTA_MINOR ||
            bestP50 > ROLL_MAX_FINAL_MAD_MM ||
            bestP50 > initP50 * 0.55 ||
            bestP75 > initP75 * 0.65
        ) {
            return null
        }

        val majorNew = majorSign * sqrt((1.0 - bestMinor * bestMinor - nz0 * nz0).coerceAtLeast(0.25))
        val nxNew = if (verticalStripe) majorNew else bestMinor
        val nyNew = if (verticalStripe) bestMinor else majorNew
        val refined = AutoLaserPlane.PlaneModel(
            nx = nxNew,
            ny = nyNew,
            nz = nz0,
            dMm = initial.dMm,
            residualMadMm = bestP50,
            inlierCount = initial.inlierCount,
            zSpanMm = initial.zSpanMm,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
        )
        return RefinementResult(
            initialPlane = initial,
            refinedPlane = refined,
            initialErrorMm = initP50,
            refinedErrorMm = bestP50,
            viewAngleSpanDeg = yawSpanDeg,
            clusterCount = samples.size,
        )
    }

    /**
     * Re-projects all camera-frame points (`[x0, y0, z0, ...]` in metres) along their exact
     * undistorted camera rays onto [plane].
     */
    fun reprojectFramePointsMeters(
        pointsCamM: FloatArray,
        plane: AutoLaserPlane.PlaneModel,
        zMinM: Float = 0.06f,
        zMaxM: Float = 1.10f,
    ): FloatArray {
        val n = pointsCamM.size / 3
        if (n <= 0) return FloatArray(0)
        val nx = plane.nx.toFloat()
        val ny = plane.ny.toFloat()
        val nz = plane.nz.toFloat()
        val negDM = (-plane.dMm * 0.001).toFloat()
        val out = FloatArray(n * 3)
        var w = 0
        for (i in 0 until n) {
            val x = pointsCamM[i * 3]
            val y = pointsCamM[i * 3 + 1]
            val z = pointsCamM[i * 3 + 2]
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 0.03f) continue
            val rx = x / z
            val ry = y / z
            val denom = nx * rx + ny * ry + nz
            if (!denom.isFinite() || denom <= 0.025f) continue
            val zn = negDM / denom
            if (!zn.isFinite() || zn < zMinM || zn > zMaxM) continue
            out[w * 3] = rx * zn
            out[w * 3 + 1] = ry * zn
            out[w * 3 + 2] = zn
            w++
        }
        return if (w == n) out else out.copyOf(w * 3)
    }

    private fun buildCluster(frames: List<InputFrame>, maxRays: Int, maxZM: Float = 0.90f): ViewCluster {
        val frameStep = max(1, frames.size / 75)
        val pickedFrames = ArrayList<InputFrame>()
        var idx = 0
        while (idx < frames.size) {
            pickedFrames.add(frames[idx])
            idx += frameStep
        }
        val perFrame = max(2, maxRays / pickedFrames.size.coerceAtLeast(1))
        val rxL = FloatArray(maxRays)
        val ryL = FloatArray(maxRays)
        val r0 = FloatArray(maxRays); val r1 = FloatArray(maxRays); val r2 = FloatArray(maxRays)
        val r3 = FloatArray(maxRays); val r4 = FloatArray(maxRays); val r5 = FloatArray(maxRays)
        val r6 = FloatArray(maxRays); val r7 = FloatArray(maxRays); val r8 = FloatArray(maxRays)
        val t0 = FloatArray(maxRays); val t1 = FloatArray(maxRays); val t2 = FloatArray(maxRays)
        var w = 0
        for (f in pickedFrames) {
            val pts = f.pointsCamM
            val n = pts.size / 3
            if (n < 6) continue
            val step = max(1, n / perFrame)
            val r = f.pose.r
            val t = f.pose.t
            var i = 0
            while (i < n && w < maxRays) {
                val x = pts[i * 3]
                val y = pts[i * 3 + 1]
                val z = pts[i * 3 + 2]
                if (x.isFinite() && y.isFinite() && z.isFinite() && z in 0.08f..maxZM) {
                    rxL[w] = x / z
                    ryL[w] = y / z
                    r0[w] = r[0].toFloat(); r1[w] = r[1].toFloat(); r2[w] = r[2].toFloat()
                    r3[w] = r[3].toFloat(); r4[w] = r[4].toFloat(); r5[w] = r[5].toFloat()
                    r6[w] = r[6].toFloat(); r7[w] = r[7].toFloat(); r8[w] = r[8].toFloat()
                    t0[w] = t[0].toFloat(); t1[w] = t[1].toFloat(); t2[w] = t[2].toFloat()
                    w++
                }
                i += step
            }
            if (w >= maxRays) break
        }
        return ViewCluster(
            count = w,
            rx = rxL.copyOf(w), ry = ryL.copyOf(w),
            r0 = r0.copyOf(w), r1 = r1.copyOf(w), r2 = r2.copyOf(w),
            r3 = r3.copyOf(w), r4 = r4.copyOf(w), r5 = r5.copyOf(w),
            r6 = r6.copyOf(w), r7 = r7.copyOf(w), r8 = r8.copyOf(w),
            t0 = t0.copyOf(w), t1 = t1.copyOf(w), t2 = t2.copyOf(w),
        )
    }

    /** Fits the recorded rigid plane `n·X + d = 0` (mm) across the later locked portion of frames. */
    fun fitInitialPlaneMm(frames: List<InputFrame>): AutoLaserPlane.PlaneModel? {
        // Prefer the later 2/3 of frames when fitting the initial plane so scans where AutoLaserPlane
        // locked a few seconds after Start still yield the exact locked plane (reprojection then fixes
        // the early unlocked frames as well!).
        val startIdx = if (frames.size >= 45) frames.size / 3 else 0
        val spanCount = (frames.size - startIdx).coerceAtLeast(1)
        val maxSamples = 2400
        val xs = DoubleArray(maxSamples)
        val ys = DoubleArray(maxSamples)
        val zs = DoubleArray(maxSamples)
        var n = 0
        val frameStep = max(1, spanCount / 120)
        var fi = startIdx
        while (fi < frames.size && n < maxSamples) {
            val pts = frames[fi].pointsCamM
            val pc = pts.size / 3
            if (pc >= 10) {
                val pStep = max(1, pc / 20)
                var pi = 0
                while (pi < pc && n < maxSamples) {
                    val x = pts[pi * 3] * 1000.0
                    val y = pts[pi * 3 + 1] * 1000.0
                    val z = pts[pi * 3 + 2] * 1000.0
                    if (x.isFinite() && y.isFinite() && z.isFinite() && z in 60.0..1100.0) {
                        xs[n] = x; ys[n] = y; zs[n] = z
                        n++
                    }
                    pi += pStep
                }
            }
            fi += frameStep
        }
        if (n < 60) return null

        var mx = 0.0; var my = 0.0; var mz = 0.0
        for (i in 0 until n) { mx += xs[i]; my += ys[i]; mz += zs[i] }
        mx /= n; my /= n; mz /= n

        val a = Array(3) { DoubleArray(3) }
        for (i in 0 until n) {
            val dx = xs[i] - mx; val dy = ys[i] - my; val dz = zs[i] - mz
            a[0][0] += dx * dx; a[0][1] += dx * dy; a[0][2] += dx * dz
            a[1][1] += dy * dy; a[1][2] += dy * dz; a[2][2] += dz * dz
        }
        a[1][0] = a[0][1]; a[2][0] = a[0][2]; a[2][1] = a[1][2]

        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 24) {
            var p = 0; var q = 1
            var maxOff = abs(a[0][1])
            if (abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = abs(a[0][2]) }
            if (abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = abs(a[1][2]) }
            if (maxOff < 1e-12) break
            val tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            val t = (if (tau >= 0.0) 1.0 else -1.0) / (abs(tau) + hypot(1.0, tau))
            val c = 1.0 / hypot(1.0, t)
            val s = t * c
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0; a[q][p] = 0.0
            for (r in 0 until 3) {
                if (r != p && r != q) {
                    val arp = a[r][p]; val arq = a[r][q]
                    a[r][p] = c * arp - s * arq; a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq; a[q][r] = a[r][q]
                }
                val vrp = v[r][p]; val vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
            }
        }
        var minIdx = 0
        if (a[1][1] < a[minIdx][minIdx]) minIdx = 1
        if (a[2][2] < a[minIdx][minIdx]) minIdx = 2
        var nx = v[0][minIdx]; var ny = v[1][minIdx]; var nz = v[2][minIdx]
        val len = sqrt(nx * nx + ny * ny + nz * nz)
        if (!len.isFinite() || len < 1e-9) return null
        nx /= len; ny /= len; nz /= len
        var d = -(nx * mx + ny * my + nz * mz)
        if (d > 0.0) {
            nx = -nx; ny = -ny; nz = -nz; d = -d
        }
        if (-d < 15.0 || -d > MAX_BASELINE_MM) return null

        val errs = DoubleArray(n) { i -> abs(nx * xs[i] + ny * ys[i] + nz * zs[i] + d) }
        errs.sort()
        val madMm = errs[n / 2]
        val zSorted = zs.copyOf(n).also { it.sort() }
        val zSpan = zSorted[(n * 9) / 10] - zSorted[n / 10]
        return AutoLaserPlane.PlaneModel(
            nx = nx, ny = ny, nz = nz, dMm = d,
            residualMadMm = madMm,
            inlierCount = n,
            zSpanMm = zSpan,
            source = AutoLaserPlane.SOURCE_STEREO,
        )
    }

    private fun angleDeg(a: DoubleArray, b: DoubleArray): Double {
        val dot = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]).coerceIn(-1.0, 1.0)
        return Math.toDegrees(acos(dot))
    }

    private const val MIN_POINTS_PER_FRAME = 18
    private const val MAX_INITIAL_PLANE_MAD_MM = 2.5
    private const val MAX_CLUSTERS = 4
    private const val MIN_CLUSTER_SEP_DEG = 25.0
    private const val MAX_ASSIGN_ANGLE_DEG = 22.0
    private const val MIN_FRAMES_PER_CLUSTER = 6
    private const val MAX_RAYS_PER_CLUSTER = 720
    private const val QUERY_RAYS_PER_CLUSTER = 180
    private const val MIN_BASELINE_MM = 35.0
    private const val MAX_BASELINE_MM = 450.0
    private const val MAX_TILT_DEG = 16.0
    private const val MAX_ROLL_DEG = 6.0
    private const val MAX_ACCEPTED_ERROR_MM = 22.0
    private const val MAX_UNVERIFIED_BASELINE_RATIO = 2.25
    private const val MIN_IMPROVEMENT_MM = 2.0
    private const val MIN_IMPROVEMENT_FRAC = 0.14
    private const val ROLL_MIN_INITIAL_MAD_MM = 1.5
    private const val ROLL_MAX_FINAL_MAD_MM = 1.2
    private const val ROLL_MIN_DELTA_MINOR = 0.006
    private const val ROLL_MAX_DELTA_MINOR = 0.085
}
