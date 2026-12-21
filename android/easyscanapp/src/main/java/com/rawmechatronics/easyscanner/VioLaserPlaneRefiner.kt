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
        internal val rsTwist: LaserRollingShutter.FrameTwist? = null,
    )

    data class RefinementResult(
        val initialPlane: AutoLaserPlane.PlaneModel,
        val refinedPlane: AutoLaserPlane.PlaneModel,
        val initialErrorMm: Double,
        val refinedErrorMm: Double,
        val viewAngleSpanDeg: Double,
        val clusterCount: Int,
        val baAnchorHits: Int = 0,
        val baDepthMadMm: Double = Double.NaN,
    )

    private class BaLaserAnchors(
        val count: Int,
        val rx: FloatArray,
        val ry: FloatArray,
        val zBaMm: FloatArray,
        val weights: FloatArray,
        val depthToPlaneScale: Double,
    )

    /**
     * Collects exact `(BA_3D ∩ laser_stripe)` camera-frame depth anchors by projecting globally
     * bundle-adjusted 3D world landmarks into subsampled laser frames, linearly interpolating the
     * exact undistorted laser stripe ray `(rx_las, ry_las)` at each BA landmark's stripe coordinate,
     * and keeping only tight (`< 0.0025 rad`, ~1.7 px @ 960w) surface intersections inside a
     * generous initial depth corridor (`±120 mm`).
     *
     * Because the laser ray `(rx_las, ry_las)` is noiseless and all BA triangulation noise stays
     * strictly in the dependent depth variable `zBaMm`, optimizing `z_las(alpha, beta, B) - zBaMm`
     * scaled by one fixed scalar `depthToPlaneScale` has **zero errors-in-variables attenuation
     * bias** and **zero Jensen's inequality bias**, eliminating convex-object canyon shrinkage.
     */
    private fun collectBaLaserAnchors(
        frames: List<InputFrame>,
        initial: AutoLaserPlane.PlaneModel,
        baPointsWorldM: FloatArray?,
        maxZFilterM: Double,
        sortVertical: Boolean,
    ): BaLaserAnchors? {
        if (baPointsWorldM == null || baPointsWorldM.size < 30 || frames.isEmpty()) return null
        val nBaTotal = baPointsWorldM.size / 3
        if (nBaTotal < 10) return null
        val baStride = max(1, (nBaTotal + MAX_BA_WORLD_POINTS - 1) / MAX_BA_WORLD_POINTS)
        val fStep = max(1, (frames.size + 119) / 120)

        val n0x = initial.nx; val n0y = initial.ny; val n0z = initial.nz
        val negD0M = -initial.dMm * 0.001

        // Store raw hits in growable primitive arrays (capped at 24k, then evenly downsampled to MAX_BA_ANCHORS).
        var cap = 2048
        var hitRx = FloatArray(cap)
        var hitRy = FloatArray(cap)
        var hitZMm = FloatArray(cap)
        var hitCount = 0

        var mainArr = FloatArray(512)
        var perpArr = FloatArray(512)
        // Per-frame 1D stripe Z-buffer (0.005 rad bins along stripe) eliminates occluded back-wall
        // and behind-object tabletop BA points without chopping the far (+Z) Gaussian tail of a
        // single front surface: corridor BA landmarks (`<= 0.022 rad`) populate per-bin depth lists
        // and split only at genuine multi-layer occlusion jumps (`> 14 mm` gap or `> med + 18 mm`).
        val maxZBufBins = 320
        val corrHitBin = IntArray(1536)
        val corrHitZ = FloatArray(1536)
        val binCutZ = FloatArray(maxZBufBins)
        val binScratch = FloatArray(256)
        val frameHitBin = IntArray(512)
        val frameHitRx = FloatArray(512)
        val frameHitRy = FloatArray(512)
        val frameHitZ = FloatArray(512)
        val rsInv4 = DoubleArray(4)

        var fi = 0
        while (fi < frames.size && hitCount < 24_000) {
            val f = frames[fi]
            fi += fStep
            val pts = f.pointsCamM
            val tw = f.rsTwist
            val pc = pts.size / 3
            if (pc < MIN_POINTS_PER_FRAME) continue
            val pStride = max(1, (pc + 511) / 512)
            var m = 0
            var pi = 0
            while (pi < pc && m < 512) {
                var x = pts[pi * 3]
                var y = pts[pi * 3 + 1]
                var z = pts[pi * 3 + 2]
                pi += pStride
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.08f || z > maxZFilterM.toFloat()) continue
                if (tw != null && tw.invertMidToPreRs(x.toDouble(), y.toDouble(), z.toDouble(), 1.0, rsInv4)) {
                    x = rsInv4[0].toFloat()
                    y = rsInv4[1].toFloat()
                    z = rsInv4[2].toFloat()
                    if (z < 0.08f || z > maxZFilterM.toFloat()) continue
                }
                val rx = x / z
                val ry = y / z
                if (sortVertical) {
                    mainArr[m] = ry
                    perpArr[m] = rx
                } else {
                    mainArr[m] = rx
                    perpArr[m] = ry
                }
                m++
            }
            if (m < 8) continue
            // Insertion sort along dominant stripe axis (laser pixels are already nearly ordered).
            for (i in 1 until m) {
                val km = mainArr[i]
                val kp = perpArr[i]
                var j = i - 1
                while (j >= 0 && mainArr[j] > km) {
                    mainArr[j + 1] = mainArr[j]
                    perpArr[j + 1] = perpArr[j]
                    j--
                }
                mainArr[j + 1] = km
                perpArr[j + 1] = kp
            }
            val mainMin = mainArr[0]
            val mainMax = mainArr[m - 1]
            val mainSpan = (mainMax - mainMin).coerceAtLeast(1e-4f)
            val binRad = max(0.005f, mainSpan / (maxZBufBins - 1))
            val invBinRad = 1.0f / binRad
            val nBins = (kotlin.math.ceil((mainSpan * invBinRad).toDouble()).toInt() + 1).coerceIn(1, maxZBufBins)
            for (b in 0 until nBins) binCutZ[b] = Float.POSITIVE_INFINITY

            var perpMin = perpArr[0]
            var perpMax = perpArr[0]
            for (i in 1 until m) {
                val pv = perpArr[i]
                if (pv < perpMin) perpMin = pv
                if (pv > perpMax) perpMax = pv
            }
            val perpCorridorRad = 0.022f
            val perpLo = perpMin - perpCorridorRad
            val perpHi = perpMax + perpCorridorRad

            val r = f.pose.r
            val t = f.pose.t
            val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
            val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
            val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
            val tx = t[0]; val ty = t[1]; val tz = t[2]

            var fHits = 0
            var cHits = 0
            var bi = 0
            while (bi < nBaTotal && fHits < 512) {
                val wx = baPointsWorldM[bi * 3].toDouble()
                val wy = baPointsWorldM[bi * 3 + 1].toDouble()
                val wz = baPointsWorldM[bi * 3 + 2].toDouble()
                bi += baStride
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                var zc = r6 * wx + r7 * wy + r8 * wz + tz
                if (zc < 0.08 || zc > maxZFilterM) continue
                var xc = r0 * wx + r1 * wy + r2 * wz + tx
                var yc = r3 * wx + r4 * wy + r5 * wz + ty
                if (tw != null && tw.invertMidToPreRs(xc, yc, zc, 1.0, rsInv4)) {
                    xc = rsInv4[0]
                    yc = rsInv4[1]
                    zc = rsInv4[2]
                    if (zc < 0.08 || zc > maxZFilterM) continue
                }
                val invZ = 1.0 / zc
                val brx = (xc * invZ).toFloat()
                val bry = (yc * invZ).toFloat()
                val bMain = if (sortVertical) bry else brx
                if (bMain <= mainMin || bMain >= mainMax) continue
                val bPerp = if (sortVertical) brx else bry
                if (bPerp < perpLo || bPerp > perpHi) continue

                // Binary search first index i1 with mainArr[i1] >= bMain.
                var lo = 0
                var hi = m - 1
                while (lo < hi) {
                    val mid = (lo + hi) ushr 1
                    if (mainArr[mid] < bMain) lo = mid + 1 else hi = mid
                }
                val i1 = lo
                val i0 = i1 - 1
                if (i0 < 0 || i1 >= m) continue
                val dm = mainArr[i1] - mainArr[i0]
                if (dm <= 1e-6f || dm > 0.006f) continue
                // Never linearly interpolate across a depth-jump discontinuity (e.g. object edge to tabletop).
                if (abs(perpArr[i1] - perpArr[i0]) > 0.015f) continue
                val frac = (bMain - mainArr[i0]) / dm
                val perpInterp = perpArr[i0] + frac * (perpArr[i1] - perpArr[i0])
                val perpDiff = abs(perpInterp - bPerp)
                if (perpDiff > perpCorridorRad) continue

                val rxLas = if (sortVertical) perpInterp else bMain
                val ryLas = if (sortVertical) bMain else perpInterp
                val den0 = n0x * rxLas + n0y * ryLas + n0z
                if (den0 <= 0.03) continue
                val zLas0 = negD0M / den0
                if (!zLas0.isFinite() || abs(zLas0 - zc) > BA_INITIAL_DEPTH_CORRIDOR_M) continue

                val bin = ((bMain - mainMin) * invBinRad).toInt().coerceIn(0, nBins - 1)
                val zf = zc.toFloat()
                if (cHits < corrHitBin.size) {
                    corrHitBin[cHits] = bin
                    corrHitZ[cHits] = zf
                    cHits++
                }
                if (perpDiff <= BA_STRIPE_MATCH_RAD) {
                    frameHitBin[fHits] = bin
                    frameHitRx[fHits] = rxLas
                    frameHitRy[fHits] = ryLas
                    frameHitZ[fHits] = zf
                    fHits++
                }
            }
            if (fHits == 0) continue

            // Gap-based front-layer separator per bin [b-1..b+1] across wider corridor BA hits:
            // keeps 100% of a single front surface's symmetric noise distribution (zero near-Z bias!)
            // while rejecting occluded back-wall / tabletop layers separated by > 14 mm depth jumps.
            for (b in 0 until nBins) {
                var sc = 0
                for (ci in 0 until cHits) {
                    if (abs(corrHitBin[ci] - b) <= 1 && sc < binScratch.size) {
                        binScratch[sc++] = corrHitZ[ci]
                    }
                }
                if (sc == 0) continue
                binScratch.sort(0, sc)
                var frontEnd = 1
                while (frontEnd < sc) {
                    val gap = binScratch[frontEnd] - binScratch[frontEnd - 1]
                    val medFront = binScratch[(frontEnd - 1) / 2]
                    if (gap > 0.014f || binScratch[frontEnd] > medFront + 0.018f) break
                    frontEnd++
                }
                binCutZ[b] = binScratch[frontEnd - 1] + 0.006f
            }

            for (k in 0 until fHits) {
                if (hitCount >= 24_000) break
                val b = frameHitBin[k]
                if (frameHitZ[k] > binCutZ[b]) continue
                if (hitCount >= cap) {
                    val newCap = min(24_000, cap * 2)
                    hitRx = hitRx.copyOf(newCap)
                    hitRy = hitRy.copyOf(newCap)
                    hitZMm = hitZMm.copyOf(newCap)
                    cap = newCap
                }
                hitRx[hitCount] = frameHitRx[k]
                hitRy[hitCount] = frameHitRy[k]
                hitZMm[hitCount] = frameHitZ[k] * 1000.0f
                hitCount++
            }
        }
        if (hitCount < MIN_BA_ANCHORS) return null

        val outCount = min(hitCount, MAX_BA_ANCHORS)
        val outRx = FloatArray(outCount)
        val outRy = FloatArray(outCount)
        val outZ = FloatArray(outCount)
        if (outCount == hitCount) {
            System.arraycopy(hitRx, 0, outRx, 0, outCount)
            System.arraycopy(hitRy, 0, outRy, 0, outCount)
            System.arraycopy(hitZMm, 0, outZ, 0, outCount)
        } else {
            for (k in 0 until outCount) {
                val src = ((k.toLong() * hitCount) / outCount).toInt()
                outRx[k] = hitRx[src]
                outRy[k] = hitRy[src]
                outZ[k] = hitZMm[src]
            }
        }
        val zSorted = outZ.copyOf().also { it.sort() }
        val medZMm = zSorted[outCount / 2].toDouble().coerceIn(100.0, 1000.0)
        // Per-anchor weight from the NOISELESS laser ray `zLas0(rx, ry)` (uncorrelated with BA
        // triangulation noise -> zero attenuation/Jensen bias) so foreground object anchors are not
        // drowned out by 4x-noisier distant background/desk BA points.
        val outW = FloatArray(outCount)
        for (k in 0 until outCount) {
            val den0 = (n0x * outRx[k] + n0y * outRy[k] + n0z).coerceAtLeast(0.03)
            val zLas0Mm = initial.baselineMm / den0
            outW[k] = (medZMm / zLas0Mm).coerceIn(0.45, 2.20).toFloat()
        }
        val depthScale = (initial.baselineMm / medZMm).coerceIn(0.08, 0.35)
        return BaLaserAnchors(outCount, outRx, outRy, outZ, outW, depthScale)
    }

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
    internal val hasNativePlaneRefiner: Boolean by lazy {
        runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
    }

    internal fun packTwists15OrNull(twists: List<LaserRollingShutter.FrameTwist?>): DoubleArray? {
        if (twists.all { it == null }) return null
        val out = DoubleArray(twists.size * 15)
        for (i in twists.indices) {
            val tw = twists[i] ?: continue
            val b = i * 15
            out[b] = tw.skewSec
            out[b + 1] = tw.omX
            out[b + 2] = tw.omY
            out[b + 3] = tw.omZ
            out[b + 4] = tw.velXMps
            out[b + 5] = tw.velYMps
            out[b + 6] = tw.velZMps
            out[b + 7] = tw.fy
            out[b + 8] = tw.cy
            out[b + 9] = tw.frameHeight.toDouble()
            out[b + 10] = tw.k1
            out[b + 11] = tw.k2
            out[b + 12] = tw.p1
            out[b + 13] = tw.p2
            out[b + 14] = tw.k3
        }
        return out
    }

    private class PackedNativeFrames(
        val numFrames: Int,
        val poses12: DoubleArray,
        val allPointsCamM: FloatArray,
        val pointCounts: IntArray,
        val twists15: DoubleArray?,
    )

    private fun packInputFrames(frames: List<InputFrame>): PackedNativeFrames {
        val n = frames.size
        val poses12 = DoubleArray(n * 12)
        val counts = IntArray(n)
        var totalPts = 0
        var anyTwist = false
        for (i in 0 until n) {
            val f = frames[i]
            val pc = f.pointsCamM.size / 3
            counts[i] = pc
            totalPts += pc
            if (f.rsTwist != null) anyTwist = true
            System.arraycopy(f.pose.r, 0, poses12, i * 12, 9)
            System.arraycopy(f.pose.t, 0, poses12, i * 12 + 9, 3)
        }
        val allPts = FloatArray(totalPts * 3)
        var cursor = 0
        for (i in 0 until n) {
            val copyLen = counts[i] * 3
            if (copyLen > 0) {
                System.arraycopy(frames[i].pointsCamM, 0, allPts, cursor, copyLen)
                cursor += copyLen
            }
        }
        val twists15 = if (anyTwist) packTwists15OrNull(frames.map { it.rsTwist }) else null
        return PackedNativeFrames(n, poses12, allPts, counts, twists15)
    }

    internal fun unpackRefinementResult26(r: DoubleArray): RefinementResult {
        val initial = AutoLaserPlane.PlaneModel(
            nx = r[0], ny = r[1], nz = r[2], dMm = r[3],
            residualMadMm = r[4],
            inlierCount = r[5].toInt(),
            zSpanMm = r[6],
            source = AutoLaserPlane.SOURCE_STEREO,
        )
        val refined = AutoLaserPlane.PlaneModel(
            nx = r[7], ny = r[8], nz = r[9], dMm = r[10],
            residualMadMm = r[11],
            inlierCount = r[12].toInt(),
            zSpanMm = r[13],
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
            totalPoints = r[14].toInt(),
            activeBins = r[15].toInt(),
            framesAccepted = r[16].toInt(),
            azimuthSpanDeg = r[17],
            deskMadMm = r[18],
        )
        return RefinementResult(
            initialPlane = initial,
            refinedPlane = refined,
            initialErrorMm = r[19],
            refinedErrorMm = r[20],
            viewAngleSpanDeg = r[21],
            clusterCount = r[22].toInt(),
            baAnchorHits = r[23].toInt(),
            baDepthMadMm = r[24],
        )
    }

    internal fun reprojectFramesBatchMeters(
        framesPointsCamM: List<FloatArray>,
        twists: List<LaserRollingShutter.FrameTwist?>,
        plane: AutoLaserPlane.PlaneModel,
        zMinM: Float = 0.06f,
        zMaxM: Float = 1.10f,
    ): List<FloatArray> {
        val nFrames = framesPointsCamM.size
        if (nFrames == 0) return emptyList()
        if (hasNativePlaneRefiner) {
            val nativeOut = runCatching {
                val counts = IntArray(nFrames)
                val offsetsPts = IntArray(nFrames)
                var totalPts = 0
                for (i in 0 until nFrames) {
                    offsetsPts[i] = totalPts
                    val pc = framesPointsCamM[i].size / 3
                    counts[i] = pc
                    totalPts += pc
                }
                val inPts = FloatArray(totalPts * 3)
                for (i in 0 until nFrames) {
                    val copyLen = counts[i] * 3
                    if (copyLen > 0) {
                        System.arraycopy(framesPointsCamM[i], 0, inPts, offsetsPts[i] * 3, copyLen)
                    }
                }
                val twists15 = packTwists15OrNull(twists)
                val outPts = FloatArray(totalPts * 3)
                val outCounts = IntArray(nFrames)
                val totalKept = NativeLib.nativeReprojectLaserFramesRs(
                    numFrames = nFrames,
                    allPointsCamM = inPts,
                    framePointCounts = counts,
                    frameTwists15 = twists15,
                    planeNx = plane.nx, planeNy = plane.ny, planeNz = plane.nz, planeDMm = plane.dMm,
                    zMinM = zMinM, zMaxM = zMaxM,
                    outPointsCamM = outPts,
                    outFramePointCounts = outCounts,
                )
                if (totalKept < 0) return@runCatching null
                List(nFrames) { f ->
                    val kept = outCounts[f]
                    if (kept <= 0) FloatArray(0)
                    else outPts.copyOfRange(offsetsPts[f] * 3, offsetsPts[f] * 3 + kept * 3)
                }
            }.getOrNull()
            if (nativeOut != null) return nativeOut
        }
        return List(nFrames) { i ->
            reprojectFramePointsMeters(
                pointsCamM = framesPointsCamM[i],
                plane = plane,
                zMinM = zMinM,
                zMaxM = zMaxM,
                rsTwist = twists.getOrNull(i),
            )
        }
    }

    fun refine(frames: List<InputFrame>): RefinementResult? {
        if (frames.size < 16) return null
        if (hasNativePlaneRefiner) {
            val nativeAttempt = runCatching {
                val p = packInputFrames(frames)
                val out26 = DoubleArray(26)
                val ok = NativeLib.nativeLaserPlaneRefineOrbit(
                    numFrames = p.numFrames,
                    framePoses12 = p.poses12,
                    allPointsCamM = p.allPointsCamM,
                    framePointCounts = p.pointCounts,
                    frameTwists15 = p.twists15,
                    rollOnly = false,
                    outResult26 = out26,
                )
                true to (if (ok) unpackRefinementResult26(out26) else null)
            }.getOrNull()
            if (nativeAttempt != null) return nativeAttempt.second
        }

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
        if (hasNativePlaneRefiner) {
            val nativeAttempt = runCatching {
                val p = packInputFrames(frames)
                val out26 = DoubleArray(26)
                val ok = NativeLib.nativeLaserPlaneRefineOrbit(
                    numFrames = p.numFrames,
                    framePoses12 = p.poses12,
                    allPointsCamM = p.allPointsCamM,
                    framePointCounts = p.pointCounts,
                    frameTwists15 = p.twists15,
                    rollOnly = true,
                    outResult26 = out26,
                )
                true to (if (ok) unpackRefinementResult26(out26) else null)
            }.getOrNull()
            if (nativeAttempt != null) return nativeAttempt.second
        }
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
     * Post-6-DoF-Global-BA continuous cross-viewpoint 3-DoF `(baseline, yaw, roll)` laser plane
     * refiner.
     *
     * Classifies laser rays into **vertical walls** (`|dz|/||dp|| >= 0.45` along each sweep) and
     * **horizontal surfaces** (`|dz|/||dp|| <= 0.18`), then scores candidate planes using exact
     * continuous floating-point cross-viewpoint nearest-neighbor distances (zero voxel-bucket
     * quantization, so small objects like a 20 mm cube cannot fall inside a coarse voxel or be
     * drowned out by a large flat tabletop).
     *
     * Strictly requires multi-view vertical walls (`>= 120` vertical rays spanning `>= 3` azimuth
     * sectors and `>= 60°`) and requires vertical walls to improve without degrading horizontal
     * surfaces — never optimizes 3-DoF `(baseline, yaw)` on a flat tabletop alone.
     */
    fun refinePostGlobalBa(
        frames: List<InputFrame>,
        baPointsWorldM: FloatArray? = null,
    ): RefinementResult? =
        refinePostGlobalBaInternal(frames, liveCalibrationMode = false, baPointsWorldM = baPointsWorldM)

    /**
     * Live Board-Free 3D VIO-Orbit laser-plane calibrator: uses exact multi-view 3D cross-viewpoint
     * vertical-wall + horizontal-surface self-consistency directly on pure Stereo-UW-VIO camera
     * poses (`R_i, t_i`) and undistorted laser rays — optionally anchored to globally bundle-adjusted
     * 3D Stereo-UW visual landmarks ([baPointsWorldM]) to lock exact `1.000x` metric depth even on
     * convex objects.
     *
     * Accepts any 3D object resting on a desk (e.g. a cube, box, or mug) orbited across `>= 3`
     * viewing angles spanning `>= 60°`. When the initial seed plane is rough (`initScore > 3.5 mm`),
     * optionally bootstraps via the wide multi-cluster coarse search before running the continuous
     * 3-DoF canyon-aligned Nelder-Mead polish.
     */
    fun refineLiveOrbit(
        frames: List<InputFrame>,
        allowWideBootstrap: Boolean = true,
        diagOut: StringBuilder? = null,
        baPointsWorldM: FloatArray? = null,
    ): RefinementResult? {
        if (frames.size < 20) {
            diagOut?.append("few_frames(${frames.size})")
            return null
        }
        if (hasNativePlaneRefiner) {
            val nativeAttempt = runCatching {
                val p = packInputFrames(frames)
                val out26 = DoubleArray(26)
                val diagHolder = if (diagOut != null) arrayOfNulls<String>(1) else null
                val ok = NativeLib.nativeLaserPlaneRefinePostBa(
                    numFrames = p.numFrames,
                    framePoses12 = p.poses12,
                    allPointsCamM = p.allPointsCamM,
                    framePointCounts = p.pointCounts,
                    frameTwists15 = p.twists15,
                    baPointsWorldM = baPointsWorldM,
                    mode = if (allowWideBootstrap) 3 else 2,
                    outResult26 = out26,
                    outDiag1 = diagHolder,
                )
                diagHolder?.get(0)?.let { if (it.isNotEmpty()) diagOut?.append(it) }
                true to (if (ok) unpackRefinementResult26(out26) else null)
            }.getOrNull()
            if (nativeAttempt != null) return nativeAttempt.second
        }
        val wantBaAnchors = baPointsWorldM != null && baPointsWorldM.size >= 30
        val directDiag = StringBuilder()
        var direct = refinePostGlobalBaInternal(
            frames,
            liveCalibrationMode = true,
            diagOut = directDiag,
            baPointsWorldM = baPointsWorldM,
        )
        // If direct converged geometrically from a rough seed before BA anchors fell inside ±120 mm,
        // re-project once onto direct.refinedPlane so BA 3D anchors lock exact 1.000x metric scale.
        if (direct != null && wantBaAnchors && direct.baAnchorHits < MIN_BA_ANCHORS) {
            val repDirect = ArrayList<InputFrame>(frames.size)
            for (f in frames) {
                val rp = reprojectFramePointsMeters(f.pointsCamM, direct.refinedPlane, rsTwist = f.rsTwist)
                if (rp.size >= MIN_POINTS_PER_FRAME * 3) {
                    repDirect.add(InputFrame(f.pose, rp, f.rsTwist))
                }
            }
            if (repDirect.size >= 20) {
                val reAnchorDiag = StringBuilder()
                val reAnchored = refinePostGlobalBaInternal(
                    repDirect,
                    liveCalibrationMode = true,
                    diagOut = reAnchorDiag,
                    baPointsWorldM = baPointsWorldM,
                )
                if (reAnchored != null && reAnchored.baAnchorHits >= MIN_BA_ANCHORS) {
                    direct = reAnchored.copy(
                        initialPlane = direct.initialPlane,
                        initialErrorMm = direct.initialErrorMm,
                    )
                    directDiag.clear()
                    directDiag.append("reBA+")?.append(reAnchorDiag)
                }
            }
        }
        if (direct != null && direct.refinedErrorMm <= LIVE_ORBIT_MAX_FINAL_THICK_MM &&
            (!wantBaAnchors || direct.baAnchorHits >= MIN_BA_ANCHORS || !allowWideBootstrap)
        ) {
            diagOut?.append(directDiag)
            return direct
        }
        if (!allowWideBootstrap) {
            diagOut?.append(directDiag)
            return direct
        }
        // Wide coarse bootstrap when starting from an uncalibrated or far-off seed (e.g. 50 mm default).
        val wide = refine(frames)
        if (wide == null) {
            diagOut?.append(directDiag)
            return direct
        }
        val reprojected = ArrayList<InputFrame>(frames.size)
        for (f in frames) {
            val rp = reprojectFramePointsMeters(f.pointsCamM, wide.refinedPlane, rsTwist = f.rsTwist)
            if (rp.size >= MIN_POINTS_PER_FRAME * 3) {
                reprojected.add(InputFrame(f.pose, rp, f.rsTwist))
            }
        }
        if (reprojected.size < 20) {
            diagOut?.append(directDiag)
            return direct
        }
        val polishDiag = StringBuilder()
        val polished = refinePostGlobalBaInternal(
            reprojected,
            liveCalibrationMode = true,
            diagOut = polishDiag,
            baPointsWorldM = baPointsWorldM,
        )
        if (polished == null) {
            diagOut?.append("boot(")?.append(polishDiag)?.append(')')
            return direct
        }
        diagOut?.append("boot+")?.append(polishDiag)
        return polished.copy(
            initialPlane = wide.initialPlane,
            initialErrorMm = wide.initialErrorMm,
        )
    }

    private fun refinePostGlobalBaInternal(
        frames: List<InputFrame>,
        liveCalibrationMode: Boolean,
        diagOut: StringBuilder? = null,
        baPointsWorldM: FloatArray? = null,
    ): RefinementResult? {
        if (frames.size < (if (liveCalibrationMode) 20 else 24)) {
            diagOut?.append("few_frames(${frames.size})")
            return null
        }
        if (hasNativePlaneRefiner) {
            val nativeAttempt = runCatching {
                val p = packInputFrames(frames)
                val out26 = DoubleArray(26)
                val diagHolder = if (diagOut != null) arrayOfNulls<String>(1) else null
                val ok = NativeLib.nativeLaserPlaneRefinePostBa(
                    numFrames = p.numFrames,
                    framePoses12 = p.poses12,
                    allPointsCamM = p.allPointsCamM,
                    framePointCounts = p.pointCounts,
                    frameTwists15 = p.twists15,
                    baPointsWorldM = baPointsWorldM,
                    mode = if (liveCalibrationMode) 1 else 0,
                    outResult26 = out26,
                    outDiag1 = diagHolder,
                )
                diagHolder?.get(0)?.let { if (it.isNotEmpty()) diagOut?.append(it) }
                true to (if (ok) unpackRefinementResult26(out26) else null)
            }.getOrNull()
            if (nativeAttempt != null) return nativeAttempt.second
        }
        val initial = fitInitialPlaneMm(frames)
        if (initial == null) {
            diagOut?.append("init_plane_null")
            return null
        }
        if (initial.residualMadMm > MAX_INITIAL_PLANE_MAD_MM) {
            diagOut?.append("init_mad_high(%.1f)".format(java.util.Locale.US, initial.residualMadMm))
            return null
        }

        val maxZFilterM = max(0.90, initial.baselineMm * 0.008).coerceAtMost(1.25)
        val maxZProjM = max(1.05, maxZFilterM + 0.15)
        val sortVertical = abs(initial.nx) >= abs(initial.ny)

        // Subsample up to ~480 frames evenly across the whole scan and balance both vertical and
        // horizontal rays across all 12 azimuth sectors so early sectors can never starve later
        // sectors of a 360° orbit.
        val fStep = max(1, (frames.size + 479) / 480)
        val maxFrames = (frames.size + fStep - 1) / fStep + 1
        val fR = DoubleArray(maxFrames * 9)
        val fT = DoubleArray(maxFrames * 3)
        val fAzDeg = DoubleArray(maxFrames)
        val fHasVert = BooleanArray(maxFrames)
        val fVertSec = IntArray(maxFrames)
        var nF = 0

        val maxRaysPerSector = 240
        val maxVertRays = maxRaysPerSector * 12
        val maxHorizRays = maxRaysPerSector * 12
        val vRx = FloatArray(maxVertRays)
        val vRy = FloatArray(maxVertRays)
        val vRmx = FloatArray(maxVertRays)
        val vRmy = FloatArray(maxVertRays)
        val vRmz = FloatArray(maxVertRays)
        val vVdx = FloatArray(maxVertRays)
        val vVdy = FloatArray(maxVertRays)
        val vVdz = FloatArray(maxVertRays)
        // Adjacent stripe rays for exact per-candidate vertical stripe tangent t1.
        val vRxA = FloatArray(maxVertRays)
        val vRyA = FloatArray(maxVertRays)
        val vRmxA = FloatArray(maxVertRays)
        val vRmyA = FloatArray(maxVertRays)
        val vRmzA = FloatArray(maxVertRays)
        val vVdxA = FloatArray(maxVertRays)
        val vVdyA = FloatArray(maxVertRays)
        val vVdzA = FloatArray(maxVertRays)
        val vRxB = FloatArray(maxVertRays)
        val vRyB = FloatArray(maxVertRays)
        val vRmxB = FloatArray(maxVertRays)
        val vRmyB = FloatArray(maxVertRays)
        val vRmzB = FloatArray(maxVertRays)
        val vVdxB = FloatArray(maxVertRays)
        val vVdyB = FloatArray(maxVertRays)
        val vVdzB = FloatArray(maxVertRays)
        val vFrame = IntArray(maxVertRays)
        val vSec = IntArray(maxVertRays)
        val vSecCount = IntArray(12)
        var nVert = 0

        val hRx = FloatArray(maxHorizRays)
        val hRy = FloatArray(maxHorizRays)
        val hRmx = FloatArray(maxHorizRays)
        val hRmy = FloatArray(maxHorizRays)
        val hRmz = FloatArray(maxHorizRays)
        val hVdx = FloatArray(maxHorizRays)
        val hVdy = FloatArray(maxHorizRays)
        val hVdz = FloatArray(maxHorizRays)
        val hFrame = IntArray(maxHorizRays)
        val hSec = IntArray(maxHorizRays)
        val hSecCount = IntArray(12)
        var nHoriz = 0
        var horizSecMask = 0

        // Temporary per-frame buffers for sorting points along image row (ry = camY / camZ).
        var sortIdx = IntArray(512)
        var camX = FloatArray(512)
        var camY = FloatArray(512)
        var camZ = FloatArray(512)
        val preRxTmp = FloatArray(512)
        val preRyTmp = FloatArray(512)
        val rmxTmp = FloatArray(512)
        val rmyTmp = FloatArray(512)
        val rmzTmp = FloatArray(512)
        val vdxTmp = FloatArray(512)
        val vdyTmp = FloatArray(512)
        val vdzTmp = FloatArray(512)
        val rsInv4 = DoubleArray(4)
        val rsRot3 = DoubleArray(3)
        var wX = DoubleArray(512)
        var wY = DoubleArray(512)
        var wZ = DoubleArray(512)
        val vertIdxTmp = IntArray(512)
        val vertSortedPosTmp = IntArray(512)
        val horizIdxTmp = IntArray(512)

        val expectedPerSec = max(1, maxFrames / 10)
        val maxVertPerFrame = 24
        val maxHorizPerFrame = (maxRaysPerSector / expectedPerSec).coerceIn(6, 22)
        var fi = 0
        while (fi < frames.size && nF < maxFrames) {
            val f = frames[fi]
            fi += fStep
            val pts = f.pointsCamM
            val pc = pts.size / 3
            if (pc < MIN_POINTS_PER_FRAME) continue
            val r = f.pose.r
            val t = f.pose.t
            // Require a well-defined horizontal viewing azimuth (not pointing straight vertically).
            val azHorizNorm = hypot(r[6], r[7])
            if (azHorizNorm < 0.15) continue
            val az = kotlin.math.atan2(r[7], r[6])
            val sec = (((az + kotlin.math.PI) / (2.0 * kotlin.math.PI / 12.0)).toInt()).coerceIn(0, 11)

            // Collect valid points for this frame (capped at 512 evenly spaced points).
            val pStride = max(1, (pc + 511) / 512)
            val tw = f.rsTwist
            var m = 0
            var pi = 0
            while (pi < pc && m < 512) {
                val x = pts[pi * 3]
                val y = pts[pi * 3 + 1]
                val z = pts[pi * 3 + 2]
                pi += pStride
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z < 0.08f || z > maxZFilterM.toFloat()) continue
                camX[m] = x; camY[m] = y; camZ[m] = z
                if (tw != null && tw.invertMidToPreRs(x.toDouble(), y.toDouble(), z.toDouble(), 1.0, rsInv4)) {
                    val prx = rsInv4[0] / rsInv4[2]
                    val pry = rsInv4[1] / rsInv4[2]
                    val dt = rsInv4[3]
                    tw.rotateRay(prx, pry, 1.0, dt, rsRot3)
                    preRxTmp[m] = prx.toFloat()
                    preRyTmp[m] = pry.toFloat()
                    rmxTmp[m] = rsRot3[0].toFloat()
                    rmyTmp[m] = rsRot3[1].toFloat()
                    rmzTmp[m] = rsRot3[2].toFloat()
                    vdxTmp[m] = (tw.velXMps * dt).toFloat()
                    vdyTmp[m] = (tw.velYMps * dt).toFloat()
                    vdzTmp[m] = (tw.velZMps * dt).toFloat()
                } else {
                    val prx = x / z
                    val pry = y / z
                    preRxTmp[m] = prx
                    preRyTmp[m] = pry
                    rmxTmp[m] = prx
                    rmyTmp[m] = pry
                    rmzTmp[m] = 1.0f
                    vdxTmp[m] = 0.0f
                    vdyTmp[m] = 0.0f
                    vdzTmp[m] = 0.0f
                }
                sortIdx[m] = m
                m++
            }
            if (m < 8) continue

            // Insertion sort indices along the stripe's normalized pre-RS image coordinate (`ry` for
            // vertical stripes, `rx` for horizontal stripes), NOT metric camY/camX, because a
            // foreground object and background tabletop at different depths share metric coords.
            for (i in 1 until m) {
                val key = sortIdx[i]
                val kCoord = if (sortVertical) preRyTmp[key] else preRxTmp[key]
                var j = i - 1
                while (j >= 0) {
                    val sj = sortIdx[j]
                    val sCoord = if (sortVertical) preRyTmp[sj] else preRxTmp[sj]
                    if (sCoord <= kCoord) break
                    sortIdx[j + 1] = sj
                    j--
                }
                sortIdx[j + 1] = key
            }

            // Transform sorted stripe points into world space (metres) under the initial plane.
            for (i in 0 until m) {
                val k = sortIdx[i]
                val dx = camX[k].toDouble() - t[0]
                val dy = camY[k].toDouble() - t[1]
                val dz = camZ[k].toDouble() - t[2]
                wX[i] = r[0] * dx + r[3] * dy + r[6] * dz
                wY[i] = r[1] * dx + r[4] * dy + r[7] * dz
                wZ[i] = r[2] * dx + r[5] * dy + r[8] * dz
            }

            var vCnt = 0
            var hCnt = 0
            for (i in 2 until m - 2) {
                var off = 2
                var ddx = wX[i + 2] - wX[i - 2]
                var ddy = wY[i + 2] - wY[i - 2]
                var ddz = wZ[i + 2] - wZ[i - 2]
                var dist = sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                if (dist > 0.024) {
                    // Sparse / coarse stripe: fall back to immediate neighbor (i-1..i+1).
                    off = 1
                    ddx = wX[i + 1] - wX[i - 1]
                    ddy = wY[i + 1] - wY[i - 1]
                    ddz = wZ[i + 1] - wZ[i - 1]
                    dist = sqrt(ddx * ddx + ddy * ddy + ddz * ddz)
                }
                if (dist < 0.002 || dist > 0.036) continue
                val slopeZ = abs(ddz) / dist
                val orig = sortIdx[i]
                if (slopeZ >= 0.45) {
                    // Encode (i << 2) | off so tangent endpoints match the chosen stencil.
                    vertSortedPosTmp[vCnt] = (i shl 2) or off
                    vertIdxTmp[vCnt++] = orig
                } else if (slopeZ <= 0.18) {
                    horizIdxTmp[hCnt++] = orig
                }
            }
            if (vCnt == 0 && hCnt == 0) continue

            var addedAny = false
            var addedVert = false
            val vRoom = min(maxVertPerFrame, min(maxRaysPerSector - vSecCount[sec], maxVertRays - nVert))
            if (vCnt > 0 && vRoom > 0) {
                val keepV = min(vCnt, vRoom)
                for (q in 0 until keepV) {
                    val idxInTmp = (q * vCnt) / keepV
                    val orig = vertIdxTmp[idxInTmp]
                    val enc = vertSortedPosTmp[idxInTmp]
                    val sPos = enc ushr 2
                    val off = enc and 3
                    val origA = sortIdx[sPos - off]
                    val origB = sortIdx[sPos + off]
                    vRx[nVert] = preRxTmp[orig]
                    vRy[nVert] = preRyTmp[orig]
                    vRmx[nVert] = rmxTmp[orig]
                    vRmy[nVert] = rmyTmp[orig]
                    vRmz[nVert] = rmzTmp[orig]
                    vVdx[nVert] = vdxTmp[orig]
                    vVdy[nVert] = vdyTmp[orig]
                    vVdz[nVert] = vdzTmp[orig]
                    vRxA[nVert] = preRxTmp[origA]
                    vRyA[nVert] = preRyTmp[origA]
                    vRmxA[nVert] = rmxTmp[origA]
                    vRmyA[nVert] = rmyTmp[origA]
                    vRmzA[nVert] = rmzTmp[origA]
                    vVdxA[nVert] = vdxTmp[origA]
                    vVdyA[nVert] = vdyTmp[origA]
                    vVdzA[nVert] = vdzTmp[origA]
                    vRxB[nVert] = preRxTmp[origB]
                    vRyB[nVert] = preRyTmp[origB]
                    vRmxB[nVert] = rmxTmp[origB]
                    vRmyB[nVert] = rmyTmp[origB]
                    vRmzB[nVert] = rmzTmp[origB]
                    vVdxB[nVert] = vdxTmp[origB]
                    vVdyB[nVert] = vdyTmp[origB]
                    vVdzB[nVert] = vdzTmp[origB]
                    vFrame[nVert] = nF
                    vSec[nVert] = sec
                    nVert++
                }
                vSecCount[sec] += keepV
                addedVert = true
                addedAny = true
            }
            val hRoom = min(maxHorizPerFrame, min(maxRaysPerSector - hSecCount[sec], maxHorizRays - nHoriz))
            if (hCnt > 0 && hRoom > 0) {
                val keepH = min(hCnt, hRoom)
                for (q in 0 until keepH) {
                    val orig = horizIdxTmp[(q * hCnt) / keepH]
                    hRx[nHoriz] = preRxTmp[orig]
                    hRy[nHoriz] = preRyTmp[orig]
                    hRmx[nHoriz] = rmxTmp[orig]
                    hRmy[nHoriz] = rmyTmp[orig]
                    hRmz[nHoriz] = rmzTmp[orig]
                    hVdx[nHoriz] = vdxTmp[orig]
                    hVdy[nHoriz] = vdyTmp[orig]
                    hVdz[nHoriz] = vdzTmp[orig]
                    hFrame[nHoriz] = nF
                    hSec[nHoriz] = sec
                    nHoriz++
                }
                hSecCount[sec] += keepH
                horizSecMask = horizSecMask or (1 shl sec)
                addedAny = true
            }
            if (addedAny) {
                System.arraycopy(r, 0, fR, nF * 9, 9)
                System.arraycopy(t, 0, fT, nF * 3, 3)
                fAzDeg[nF] = Math.toDegrees(az)
                fHasVert[nF] = addedVert
                fVertSec[nF] = sec
                nF++
            }
        }

        // Require genuine multi-view vertical walls: >= 3 substantial azimuth sectors (>= 12 rays
        // each so a single stray ray cannot spoof sector diversity) AND exact circular viewing
        // azimuth span >= 60° (prevents a 31° narrow sweep straddling 3 bins from passing).
        var validVertSecMask = 0
        for (s in 0 until 12) {
            if (vSecCount[s] >= POSTBA_MIN_VERT_RAYS_PER_SECTOR) {
                validVertSecMask = validVertSecMask or (1 shl s)
            }
        }
        val vertSectors = Integer.bitCount(validVertSecMask)
        if (nF < 16 || nVert < 120 || vertSectors < 3) {
            diagOut?.append("low_vert(f=$nF,v=$nVert,sec=$vertSectors)")
            return null
        }

        var exactSpanDeg = 0.0
        for (i in 0 until nF) {
            if (!fHasVert[i] || (validVertSecMask and (1 shl fVertSec[i])) == 0) continue
            val ai = fAzDeg[i]
            for (j in i + 1 until nF) {
                if (!fHasVert[j] || (validVertSecMask and (1 shl fVertSec[j])) == 0) continue
                var diff = abs(ai - fAzDeg[j])
                if (diff > 180.0) diff = 360.0 - diff
                if (diff > exactSpanDeg) exactSpanDeg = diff
            }
        }
        val spanDeg = exactSpanDeg
        if (spanDeg < POSTBA_MIN_AZIMUTH_SPAN_DEG) {
            diagOut?.append("low_vspan(%.0fdeg,v=$nVert,sec=$vertSectors)".format(java.util.Locale.US, spanDeg))
            return null
        }

        val hasHorizConstraint = nHoriz >= 120 && Integer.bitCount(horizSecMask) >= 3

        // Orthonormal tangent basis (u = yaw/toe-in toward +Z, v = roll) around n0.
        val n0x = initial.nx; val n0y = initial.ny; val n0z = initial.nz
        var ux = -n0z * n0x
        var uy = -n0z * n0y
        var uz = 1.0 - n0z * n0z
        val uLen = sqrt(ux * ux + uy * uy + uz * uz)
        if (uLen < 1e-4) {
            ux = 1.0; uy = 0.0; uz = 0.0
        } else {
            ux /= uLen; uy /= uLen; uz /= uLen
        }
        val vx = n0y * uz - n0z * uy
        val vy = n0z * ux - n0x * uz
        val vz = n0x * uy - n0y * ux

        val tmpN = DoubleArray(3)
        fun planeNormal(alphaDeg: Double, betaDeg: Double) {
            val ta = tan(Math.toRadians(alphaDeg))
            val tb = tan(Math.toRadians(betaDeg))
            val nx = n0x + ta * ux + tb * vx
            val ny = n0y + ta * uy + tb * vy
            val nz = n0z + ta * uz + tb * vz
            val len = sqrt(nx * nx + ny * ny + nz * nz)
            tmpN[0] = nx / len
            tmpN[1] = ny / len
            tmpN[2] = nz / len
        }
        fun normalAngleFromInitialDeg(nx: Double, ny: Double, nz: Double): Double {
            val dot = (n0x * nx + n0y * ny + n0z * nz).coerceIn(-1.0, 1.0)
            return Math.toDegrees(acos(dot))
        }

        // Reusable zero-allocation exact spatial hash buffers (acceleration structure only —
        // all distances are exact continuous floating-point Euclidean / Z differences in mm!).
        val hashCap = 4096
        val hashMask = hashCap - 1
        val hEpoch = IntArray(hashCap)
        val hHead = IntArray(hashCap)
        val nextIdx = IntArray(max(maxVertRays, maxHorizRays))
        var gridEpoch = 0

        val vwX = DoubleArray(maxVertRays)
        val vwY = DoubleArray(maxVertRays)
        val vwZ = DoubleArray(maxVertRays)
        val vwSec = IntArray(maxVertRays)
        val vwSrc = IntArray(maxVertRays)

        val hwX = DoubleArray(maxHorizRays)
        val hwY = DoubleArray(maxHorizRays)
        val hwZ = DoubleArray(maxHorizRays)
        val hwSec = IntArray(maxHorizRays)
        val hwSrc = IntArray(maxHorizRays)

        val distScratch = DoubleArray(640)
        // [totalScore, vScore, hScore, matchedNormV, matchedH, wallNormalMinorEig, baScoreMm, laserCrossMm]
        val scoreOut = DoubleArray(8)
        var lastNv = 0
        val d0 = initial.baselineMm

        // Optional BA-3D depth anchors: pin absolute 1.000x Stereo-UW metric depth along the
        // convex-object (alpha, B) canyon so laser-only sharpness can never bloat or shrink parts.
        val baAnchors = collectBaLaserAnchors(
            frames = frames,
            initial = initial,
            baPointsWorldM = baPointsWorldM,
            maxZFilterM = maxZFilterM,
            sortVertical = sortVertical,
        )
        val nBaAnchors = baAnchors?.count ?: 0
        val hasBaAnchors = baAnchors != null && nBaAnchors >= MIN_BA_ANCHORS
        val baAbsScratch = if (hasBaAnchors) DoubleArray(nBaAnchors) else DoubleArray(0)
        val baSignedScratch = if (hasBaAnchors) DoubleArray(nBaAnchors) else DoubleArray(0)

        fun evalBaDepthScoreMm(nx: Double, ny: Double, nz: Double, baselineMm: Double): Double {
            val ba = baAnchors ?: return Double.NaN
            val rxA = ba.rx
            val ryA = ba.ry
            val zA = ba.zBaMm
            val wA = ba.weights
            val scale = ba.depthToPlaneScale
            val cnt = ba.count
            var sum = 0.0
            var wSum = 0.0
            var valid = 0
            // Tight Charbonnier L1 (delta = 0.15 mm-eq ≈ 1.0 mm depth): sharp curvature across the
            // (alpha, B) canyon while remaining C-infinity for Nelder-Mead with linear outlier tail.
            val eps = 0.15
            val eps2 = eps * eps
            for (k in 0 until cnt) {
                val den = nx * rxA[k].toDouble() + ny * ryA[k].toDouble() + nz
                if (den <= 0.03) continue
                val zLasMm = baselineMm / den
                if (!zLasMm.isFinite() || zLasMm < 50.0 || zLasMm > 1500.0) continue
                val rEq = (zLasMm - zA[k].toDouble()) * scale
                val wk = wA[k].toDouble()
                sum += wk * (sqrt(rEq * rEq + eps2) - eps)
                wSum += wk
                valid++
            }
            if (valid < (cnt * 90) / 100 || wSum <= 1e-6) return Double.POSITIVE_INFINITY
            return sum / wSum
        }

        fun evalBaDepthStatsMm(nx: Double, ny: Double, nz: Double, baselineMm: Double): Pair<Double, Double> {
            val ba = baAnchors ?: return Double.NaN to Double.NaN
            val rxA = ba.rx
            val ryA = ba.ry
            val zA = ba.zBaMm
            val cnt = ba.count
            var w = 0
            for (k in 0 until cnt) {
                val den = nx * rxA[k].toDouble() + ny * ryA[k].toDouble() + nz
                if (den <= 0.03) continue
                val zLasMm = baselineMm / den
                if (!zLasMm.isFinite() || zLasMm < 50.0 || zLasMm > 1500.0) continue
                val dz = zLasMm - zA[k].toDouble()
                baSignedScratch[w] = dz
                baAbsScratch[w] = abs(dz)
                w++
            }
            if (w < MIN_BA_ANCHORS) return Double.NaN to Double.NaN
            baAbsScratch.sort(0, w)
            baSignedScratch.sort(0, w)
            return baAbsScratch[w / 2] to baSignedScratch[w / 2]
        }

        fun projectSubset(
            rxArr: FloatArray, ryArr: FloatArray,
            rmxArr: FloatArray, rmyArr: FloatArray, rmzArr: FloatArray,
            vdxArr: FloatArray, vdyArr: FloatArray, vdzArr: FloatArray,
            frameArr: IntArray, secArr: IntArray, count: Int,
            nx: Double, ny: Double, nz: Double, dM: Double,
            outX: DoubleArray, outY: DoubleArray, outZ: DoubleArray, outSec: IntArray, outSrc: IntArray,
        ): Int {
            var outN = 0
            for (i in 0 until count) {
                val rx = rxArr[i].toDouble()
                val ry = ryArr[i].toDouble()
                val den = nx * rx + ny * ry + nz
                if (den <= 0.03) continue
                val z = dM / den
                if (!z.isFinite() || z < 0.07 || z > maxZProjM) continue
                val f = frameArr[i]
                val ro = f * 9
                val to = f * 3
                val xc = rmxArr[i].toDouble() * z + vdxArr[i].toDouble() - fT[to]
                val yc = rmyArr[i].toDouble() * z + vdyArr[i].toDouble() - fT[to + 1]
                val dz = rmzArr[i].toDouble() * z + vdzArr[i].toDouble() - fT[to + 2]
                outX[outN] = (fR[ro] * xc + fR[ro + 3] * yc + fR[ro + 6] * dz) * 1000.0
                outY[outN] = (fR[ro + 1] * xc + fR[ro + 4] * yc + fR[ro + 7] * dz) * 1000.0
                outZ[outN] = (fR[ro + 2] * xc + fR[ro + 5] * yc + fR[ro + 8] * dz) * 1000.0
                outSec[outN] = secArr[i]
                outSrc[outN] = i
                outN++
            }
            return outN
        }

        val maxBaselineDeltaMm = if (liveCalibrationMode) LIVE_ORBIT_MAX_BASELINE_DELTA_MM else POSTBA_MAX_BASELINE_DELTA_MM
        val maxNormalAngleDeg = if (liveCalibrationMode) LIVE_ORBIT_MAX_NORMAL_ANGLE_DEG else POSTBA_MAX_NORMAL_ANGLE_DEG
        val maxYawDeg = if (liveCalibrationMode) LIVE_ORBIT_MAX_YAW_DEG else POSTBA_MAX_YAW_DEG
        val maxRollDeg = if (liveCalibrationMode) LIVE_ORBIT_MAX_ROLL_DEG else POSTBA_MAX_ROLL_DEG

        fun evalContinuousCrossView(alphaDeg: Double, betaDeg: Double, baselineMm: Double): Double {
            scoreOut[0] = Double.POSITIVE_INFINITY
            scoreOut[1] = Double.POSITIVE_INFINITY
            scoreOut[2] = Double.POSITIVE_INFINITY
            scoreOut[3] = 0.0
            scoreOut[4] = 0.0
            scoreOut[5] = 0.0
            scoreOut[6] = Double.NaN
            scoreOut[7] = Double.POSITIVE_INFINITY
            if (baselineMm < MIN_BASELINE_MM || baselineMm > MAX_BASELINE_MM) return Double.POSITIVE_INFINITY
            if (abs(baselineMm - d0) > maxBaselineDeltaMm + 1e-6) return Double.POSITIVE_INFINITY
            planeNormal(alphaDeg, betaDeg)
            val nx = tmpN[0]; val ny = tmpN[1]; val nz = tmpN[2]
            if (normalAngleFromInitialDeg(nx, ny, nz) > maxNormalAngleDeg + 1e-6) {
                return Double.POSITIVE_INFINITY
            }
            val dM = baselineMm * 0.001

            // 1. Project vertical walls & compute exact continuous cross-sector tangent-disk
            //    point-to-plane distance (30°..90° sep). Projecting onto the local wall normal
            //    n_wall = normalize(t1 x t2) removes tangential stripe-spacing floor and eliminates
            //    contraction bias toward over-large baselines!
            val nv = projectSubset(
                vRx, vRy, vRmx, vRmy, vRmz, vVdx, vVdy, vVdz,
                vFrame, vSec, nVert, nx, ny, nz, dM, vwX, vwY, vwZ, vwSec, vwSrc,
            )
            lastNv = nv
            if (nv < max(100, (nVert * 70) / 100)) return Double.POSITIVE_INFINITY

            // Exact 3D spatial hash with 30 mm cells: 3x3x3 neighborhood guarantees finding the exact
            // global nearest neighbor for every point within 30.0 mm (zero boundary quantization!).
            val invCellV = 1.0 / 30.0
            gridEpoch++
            for (i in 0 until nv) {
                val ix = kotlin.math.floor(vwX[i] * invCellV).toInt()
                val iy = kotlin.math.floor(vwY[i] * invCellV).toInt()
                val iz = kotlin.math.floor(vwZ[i] * invCellV).toInt()
                val slot = ((ix * 73856093) xor (iy * 19349663) xor (iz * 83492791)) and hashMask
                nextIdx[i] = if (hEpoch[slot] == gridEpoch) hHead[slot] else -1
                hEpoch[slot] = gridEpoch
                hHead[slot] = i
            }

            val qCountV = min(600, nv)
            val maxD2V = 30.0 * 30.0
            val diskRadiusMm = 6.0
            var matchedNormV = 0
            var matchedAllV = 0
            var sxx = 0.0; var sxy = 0.0; var syy = 0.0; var normOrientN = 0
            for (q in 0 until qCountV) {
                val qi = (q * nv) / qCountV
                val qx = vwX[qi]; val qy = vwY[qi]; val qz = vwZ[qi]; val qs = vwSec[qi]
                val src = vwSrc[qi]
                val qFrame = vFrame[src]

                // Exact within-stripe tangent t1 under candidate plane.
                var hasT1 = false
                var t1x = 0.0; var t1y = 0.0; var t1z = 0.0
                val rxA = vRxA[src].toDouble(); val ryA = vRyA[src].toDouble()
                val rxB = vRxB[src].toDouble(); val ryB = vRyB[src].toDouble()
                val denA = nx * rxA + ny * ryA + nz
                val denB = nx * rxB + ny * ryB + nz
                if (denA > 0.03 && denB > 0.03) {
                    val zA = dM / denA; val zB = dM / denB
                    if (zA in 0.07..maxZProjM && zB in 0.07..maxZProjM) {
                        val ro = qFrame * 9
                        val dcx = (vRmxB[src].toDouble() * zB + vVdxB[src].toDouble()) - (vRmxA[src].toDouble() * zA + vVdxA[src].toDouble())
                        val dcy = (vRmyB[src].toDouble() * zB + vVdyB[src].toDouble()) - (vRmyA[src].toDouble() * zA + vVdyA[src].toDouble())
                        val dcz = (vRmzB[src].toDouble() * zB + vVdzB[src].toDouble()) - (vRmzA[src].toDouble() * zA + vVdzA[src].toDouble())
                        t1x = fR[ro] * dcx + fR[ro + 3] * dcy + fR[ro + 6] * dcz
                        t1y = fR[ro + 1] * dcx + fR[ro + 4] * dcy + fR[ro + 7] * dcz
                        t1z = fR[ro + 2] * dcx + fR[ro + 5] * dcy + fR[ro + 8] * dcz
                        val t1l = sqrt(t1x * t1x + t1y * t1y + t1z * t1z)
                        if (t1l > 1e-4) {
                            t1x /= t1l; t1y /= t1l; t1z /= t1l
                            hasT1 = true
                        }
                    }
                }

                val ix0 = kotlin.math.floor(qx * invCellV).toInt()
                val iy0 = kotlin.math.floor(qy * invCellV).toInt()
                val iz0 = kotlin.math.floor(qz * invCellV).toInt()
                var bestD2 = maxD2V
                var bestCrossJ = -1
                var bestSameD2 = 14.0 * 14.0
                var hasNormal = false
                var nwx = 0.0; var nwy = 0.0; var nwz = 0.0
                for (dz in -1..1) {
                    val hz = (iz0 + dz) * 83492791
                    for (dy in -1..1) {
                        val hyz = ((iy0 + dy) * 19349663) xor hz
                        for (dx in -1..1) {
                            val slot = (((ix0 + dx) * 73856093) xor hyz) and hashMask
                            if (hEpoch[slot] != gridEpoch) continue
                            var j = hHead[slot]
                            while (j >= 0) {
                                val diff = abs(qs - vwSec[j])
                                val sep = min(diff, 12 - diff)
                                if (sep in 1..3) {
                                    val ex = vwX[j] - qx
                                    val ey = vwY[j] - qy
                                    val ez = vwZ[j] - qz
                                    val d2 = ex * ex + ey * ey + ez * ez
                                    if (d2 < bestD2) {
                                        bestD2 = d2
                                        bestCrossJ = j
                                    }
                                } else if (sep == 0 && hasT1 && vFrame[vwSrc[j]] != qFrame) {
                                    val ex = vwX[j] - qx
                                    val ey = vwY[j] - qy
                                    val ez = vwZ[j] - qz
                                    val d2 = ex * ex + ey * ey + ez * ez
                                    if (d2 > 2.2 * 2.2 && d2 < bestSameD2) {
                                        val cx = t1y * ez - t1z * ey
                                        val cy = t1z * ex - t1x * ez
                                        val cz = t1x * ey - t1y * ex
                                        val c2 = cx * cx + cy * cy + cz * cz
                                        // sin(angle(t1, t2)) >= 0.45 => c2 >= 0.2025 * d2
                                        if (c2 >= 0.2025 * d2) {
                                            val cl = sqrt(c2)
                                            nwx = cx / cl; nwy = cy / cl; nwz = cz / cl
                                            bestSameD2 = d2
                                            hasNormal = true
                                        }
                                    }
                                }
                                j = nextIdx[j]
                            }
                        }
                    }
                }
                if (bestCrossJ >= 0) {
                    if (hasNormal) {
                        val ex = vwX[bestCrossJ] - qx
                        val ey = vwY[bestCrossJ] - qy
                        val ez = vwZ[bestCrossJ] - qz
                        val dNorm = abs(ex * nwx + ey * nwy + ez * nwz)
                        val dTang = sqrt(max(0.0, bestD2 - dNorm * dNorm))
                        val dExcess = max(0.0, dTang - diskRadiusMm)
                        distScratch[matchedNormV++] = hypot(dNorm, dExcess)
                        val hLen = hypot(nwx, nwy)
                        if (hLen > 0.35) {
                            val uxn = nwx / hLen
                            val uyn = nwy / hLen
                            sxx += uxn * uxn
                            sxy += uxn * uyn
                            syy += uyn * uyn
                            normOrientN++
                        }
                    }
                    matchedAllV++
                }
            }
            if (matchedNormV < 60 || matchedAllV < 80) return Double.POSITIVE_INFINITY
            val wallMinorEig = if (normOrientN >= 40) {
                val mxx = sxx / normOrientN
                val mxy = sxy / normOrientN
                val myy = syy / normOrientN
                val disc = sqrt((mxx - myy) * (mxx - myy) + 4.0 * mxy * mxy)
                (0.5 * (1.0 - disc)).coerceAtLeast(0.0)
            } else 0.0
            distScratch.sort(0, matchedNormV)
            val keepV = max(40, (matchedNormV * 70) / 100)
            var sumV = 0.0
            for (i in 0 until keepV) sumV += distScratch[i]
            val vScore = sumV / keepV

            // 2. Project horizontal surfaces & compute exact continuous cross-sector Z agreement
            //    (>= 60° separation within 12 mm XY).
            var hScore = Double.NaN
            var matchedHCount = 0
            if (hasHorizConstraint) {
                val nh = projectSubset(
                    hRx, hRy, hRmx, hRmy, hRmz, hVdx, hVdy, hVdz,
                    hFrame, hSec, nHoriz, nx, ny, nz, dM, hwX, hwY, hwZ, hwSec, hwSrc,
                )
                if (nh < max(80, (nHoriz * 70) / 100)) return Double.POSITIVE_INFINITY
                val invCellH = 1.0 / 14.0
                gridEpoch++
                for (i in 0 until nh) {
                    val ix = kotlin.math.floor(hwX[i] * invCellH).toInt()
                    val iy = kotlin.math.floor(hwY[i] * invCellH).toInt()
                    val slot = ((ix * 73856093) xor (iy * 19349663)) and hashMask
                    nextIdx[i] = if (hEpoch[slot] == gridEpoch) hHead[slot] else -1
                    hEpoch[slot] = gridEpoch
                    hHead[slot] = i
                }
                val qCountH = min(600, nh)
                val maxXy2 = 12.0 * 12.0
                var matchedH = 0
                for (q in 0 until qCountH) {
                    val qi = (q * nh) / qCountH
                    val qx = hwX[qi]; val qy = hwY[qi]; val qz = hwZ[qi]; val qs = hwSec[qi]
                    val ix0 = kotlin.math.floor(qx * invCellH).toInt()
                    val iy0 = kotlin.math.floor(qy * invCellH).toInt()
                    var bestXy2 = maxXy2
                    var bestDz = Double.NaN
                    for (dy in -1..1) {
                        val hy = (iy0 + dy) * 19349663
                        for (dx in -1..1) {
                            val slot = (((ix0 + dx) * 73856093) xor hy) and hashMask
                            if (hEpoch[slot] != gridEpoch) continue
                            var j = hHead[slot]
                            while (j >= 0) {
                                val diff = abs(qs - hwSec[j])
                                val sep = min(diff, 12 - diff)
                                if (sep >= 2) {
                                    val adz = abs(qz - hwZ[j])
                                    if (adz < 25.0) {
                                        val ex = qx - hwX[j]
                                        val ey = qy - hwY[j]
                                        val xy2 = ex * ex + ey * ey
                                        if (xy2 < bestXy2) {
                                            bestXy2 = xy2
                                            bestDz = adz
                                        }
                                    }
                                }
                                j = nextIdx[j]
                            }
                        }
                    }
                    if (bestDz.isFinite()) {
                        distScratch[matchedH++] = bestDz
                    }
                }
                if (matchedH < 80) return Double.POSITIVE_INFINITY
                matchedHCount = matchedH
                distScratch.sort(0, matchedH)
                val keepH = max(40, (matchedH * 75) / 100)
                var sumH = 0.0
                for (i in 0 until keepH) sumH += distScratch[i]
                hScore = sumH / keepH
            }

            val laserCross = if (hScore.isFinite()) (0.65 * vScore + 0.35 * hScore) else vScore
            var baScore = Double.NaN
            val total = if (hasBaAnchors) {
                baScore = evalBaDepthScoreMm(nx, ny, nz, baselineMm)
                if (!baScore.isFinite()) return Double.POSITIVE_INFINITY
                0.50 * laserCross + 0.50 * baScore
            } else {
                laserCross
            }
            scoreOut[0] = total
            scoreOut[1] = vScore
            scoreOut[2] = hScore
            scoreOut[3] = matchedNormV.toDouble()
            scoreOut[4] = matchedHCount.toDouble()
            scoreOut[5] = wallMinorEig
            scoreOut[6] = baScore
            scoreOut[7] = laserCross
            return total
        }

        val initScore = evalContinuousCrossView(0.0, 0.0, d0)
        val initV = scoreOut[1]
        val initH = scoreOut[2]
        val initMatchedNormV = scoreOut[3].toInt()
        val initMatchedH = scoreOut[4].toInt()
        val initWallMinorEig = scoreOut[5]
        val initBaScore = scoreOut[6]
        val initLaserCross = scoreOut[7]
        planeNormal(0.0, 0.0)
        val (initBaDepthMadMm, initBaMedSignedMm) = if (hasBaAnchors) {
            evalBaDepthStatsMm(tmpN[0], tmpN[1], tmpN[2], d0)
        } else {
            Double.NaN to Double.NaN
        }
        val initAlreadySharp = if (hasBaAnchors) {
            initLaserCross < 0.45 && abs(initBaMedSignedMm) < 1.5 && initBaDepthMadMm < 4.5
        } else {
            initScore < 0.45
        }
        if (!initScore.isFinite() || (!liveCalibrationMode && initAlreadySharp)) return null
        // Reject a single flat vertical wall (all vertical surface normals nearly parallel):
        // baseline d and yaw are degenerate on a single plane even under wide camera sweeps.
        if (initWallMinorEig < POSTBA_MIN_WALL_NORMAL_EIG) return null

        // Mean vertical-wall camera ray for canyon-aligned (yaw, baseline) parameterization:
        // keeping depth invariant at the mean ray follows d(alpha) = d_ref * (n(alpha)·r / n_ref·r),
        // eliminating staircasing along the narrow diagonal (baseline <-> yaw) valley!
        var meanRx = 0.0
        var meanRy = 0.0
        for (i in 0 until nVert) {
            meanRx += vRx[i].toDouble()
            meanRy += vRy[i].toDouble()
        }
        meanRx /= nVert
        meanRy /= nVert
        fun canyonScale(alphaDeg: Double, betaDeg: Double, refAlpha: Double, refBeta: Double): Double {
            planeNormal(refAlpha, refBeta)
            val denRef = tmpN[0] * meanRx + tmpN[1] * meanRy + tmpN[2]
            planeNormal(alphaDeg, betaDeg)
            val denNew = tmpN[0] * meanRx + tmpN[1] * meanRy + tmpN[2]
            return if (denRef > 0.05 && denNew > 0.05) denNew / denRef else 1.0
        }

        val dMinBound = max(MIN_BASELINE_MM, max(d0 * (if (liveCalibrationMode) 0.55 else 0.78), d0 - maxBaselineDeltaMm))
        val dMaxBound = min(MAX_BASELINE_MM, min(d0 * (if (liveCalibrationMode) 1.65 else 1.24), d0 + maxBaselineDeltaMm))
        val dLo = max(dMinBound, d0 * (if (liveCalibrationMode) 0.58 else 0.80))
        val dHi = min(dMaxBound, d0 * (if (liveCalibrationMode) 1.60 else 1.22))

        // Stage 1: Canyon-aligned 2D (yaw, baseline) scan at beta = 0 FIRST so roll cannot
        // overfit a baseline/yaw bias into a wrong-roll local minimum.
        var bestScore = initScore
        var bestAlpha = 0.0
        var bestBeta = 0.0
        var bestD = d0
        var secScore = Double.POSITIVE_INFINITY
        var secAlpha = 0.0
        var secBeta = 0.0
        var secD = d0

        val perpOffsetsFrac = if (liveCalibrationMode) {
            doubleArrayOf(-0.32, -0.22, -0.14, -0.07, -0.03, 0.0, 0.03, 0.07, 0.14, 0.22, 0.32)
        } else {
            doubleArrayOf(-0.15, -0.09, -0.05, -0.02, 0.0, 0.02, 0.05, 0.09, 0.15)
        }
        val alphaStepDeg = if (liveCalibrationMode) 1.0 else 0.6
        val alphaSteps = if (liveCalibrationMode) 8 else 6
        fun scanYawBaselineAtBeta(betaFixed: Double) {
            for (ai in -alphaSteps..alphaSteps) {
                val alpha = ai * alphaStepDeg
                val dValley = d0 * canyonScale(alpha, betaFixed, 0.0, 0.0)
                for (fOff in perpOffsetsFrac) {
                    val d = dValley + fOff * d0
                    if (d < dLo || d > dHi) continue
                    val sc = evalContinuousCrossView(alpha, betaFixed, d)
                    if (sc < bestScore) {
                        if (abs(alpha - bestAlpha) >= 1.2 || abs(d - bestD) >= 3.5 || abs(betaFixed - bestBeta) >= 1.4) {
                            secScore = bestScore; secAlpha = bestAlpha; secBeta = bestBeta; secD = bestD
                        }
                        bestScore = sc; bestAlpha = alpha; bestBeta = betaFixed; bestD = d
                    } else if (sc < secScore && (abs(alpha - bestAlpha) >= 1.2 || abs(d - bestD) >= 3.5 || abs(betaFixed - bestBeta) >= 1.4)) {
                        secScore = sc; secAlpha = alpha; secBeta = betaFixed; secD = d
                    }
                }
            }
        }
        scanYawBaselineAtBeta(0.0)
        val zeroRollAlpha = bestAlpha
        val zeroRollD = bestD

        // Stage 2: Coarse roll sweep at (bestAlpha, bestD), plus check pure-roll around (0, d0)
        // in case a large initial roll bias was the dominant error.
        var rollBestB = bestBeta
        var rollBestSc = bestScore
        for (bi in -6..6) {
            val b = bi * 0.6
            val sc = evalContinuousCrossView(bestAlpha, b, bestD)
            if (sc < rollBestSc) {
                rollBestSc = sc
                rollBestB = b
            }
        }
        bestBeta = rollBestB
        bestScore = rollBestSc

        var roll0BestB = 0.0
        var roll0BestSc = initScore
        for (bi in -6..6) {
            val b = bi * 0.6
            val sc = evalContinuousCrossView(0.0, b, d0)
            if (sc < roll0BestSc) {
                roll0BestSc = sc
                roll0BestB = b
            }
        }
        if (abs(roll0BestB) >= 1.2 && roll0BestSc < initScore * 0.90 && abs(roll0BestB - bestBeta) >= 1.0) {
            scanYawBaselineAtBeta(roll0BestB)
        }

        // Stage 3: True 3D canyon-aligned Nelder-Mead simplex polish in (alpha, beta, dPerp).
        // Moves simultaneously along coupled (yaw, roll, baseline) valleys with zero coordinate-
        // descent staircasing and ~2x fewer evaluations than nested 3D grids.
        fun polish3Dof(startA: Double, startB: Double, startD: Double): DoubleArray {
            fun evalParam(a: Double, b: Double, dp: Double): Double {
                if (abs(a) > maxYawDeg || abs(b) > maxRollDeg) return Double.POSITIVE_INFINITY
                val d = startD * canyonScale(a, b, startA, startB) + dp
                if (d < dMinBound || d > dMaxBound) return Double.POSITIVE_INFINITY
                return evalContinuousCrossView(a, b, d)
            }
            val stepA = if (startA > 2.5) -0.55 else 0.55
            val stepB = if (startB > 2.5) -0.60 else 0.60
            val stepD = if (startD > dMaxBound - 2.0) -1.4 else 1.4
            val v = arrayOf(
                doubleArrayOf(startA, startB, 0.0),
                doubleArrayOf((startA + stepA).coerceIn(-maxYawDeg, maxYawDeg), startB, 0.0),
                doubleArrayOf(startA, (startB + stepB).coerceIn(-maxRollDeg, maxRollDeg), 0.0),
                doubleArrayOf(startA, startB, stepD),
            )
            val f = DoubleArray(4) { i -> evalParam(v[i][0], v[i][1], v[i][2]) }
            val c = DoubleArray(3)
            val xr = DoubleArray(3)
            val xe = DoubleArray(3)
            val xc = DoubleArray(3)
            for (iter in 0 until 60) {
                // Sort 4 vertices ascending by score.
                for (i in 0 until 3) {
                    for (j in i + 1 until 4) {
                        if (f[j] < f[i]) {
                            val tf = f[i]; f[i] = f[j]; f[j] = tf
                            val tv = v[i]; v[i] = v[j]; v[j] = tv
                        }
                    }
                }
                val spreadA = max(max(abs(v[1][0] - v[0][0]), abs(v[2][0] - v[0][0])), abs(v[3][0] - v[0][0]))
                val spreadB = max(max(abs(v[1][1] - v[0][1]), abs(v[2][1] - v[0][1])), abs(v[3][1] - v[0][1]))
                val spreadD = max(max(abs(v[1][2] - v[0][2]), abs(v[2][2] - v[0][2])), abs(v[3][2] - v[0][2]))
                if (spreadA < 0.025 && spreadB < 0.03 && spreadD < 0.06) break

                for (k in 0 until 3) c[k] = (v[0][k] + v[1][k] + v[2][k]) / 3.0
                for (k in 0 until 3) xr[k] = c[k] + (c[k] - v[3][k])
                val fr = evalParam(xr[0], xr[1], xr[2])
                if (fr < f[0]) {
                    for (k in 0 until 3) xe[k] = c[k] + 2.0 * (xr[k] - c[k])
                    val fe = evalParam(xe[0], xe[1], xe[2])
                    if (fe < fr) {
                        System.arraycopy(xe, 0, v[3], 0, 3); f[3] = fe
                    } else {
                        System.arraycopy(xr, 0, v[3], 0, 3); f[3] = fr
                    }
                } else if (fr < f[2]) {
                    System.arraycopy(xr, 0, v[3], 0, 3); f[3] = fr
                } else {
                    val useReflected = fr < f[3]
                    for (k in 0 until 3) {
                        xc[k] = if (useReflected) c[k] + 0.5 * (xr[k] - c[k]) else c[k] + 0.5 * (v[3][k] - c[k])
                    }
                    val fc = evalParam(xc[0], xc[1], xc[2])
                    if (fc < min(fr, f[3])) {
                        System.arraycopy(xc, 0, v[3], 0, 3); f[3] = fc
                    } else {
                        for (i in 1 until 4) {
                            for (k in 0 until 3) v[i][k] = v[0][k] + 0.5 * (v[i][k] - v[0][k])
                            f[i] = evalParam(v[i][0], v[i][1], v[i][2])
                        }
                    }
                }
            }
            var bestI = 0
            for (i in 1 until 4) if (f[i] < f[bestI]) bestI = i
            val ca = v[bestI][0]; val cb = v[bestI][1]
            val cd = (startD * canyonScale(ca, cb, startA, startB) + v[bestI][2]).coerceIn(dMinBound, dMaxBound)
            return doubleArrayOf(f[bestI], ca, cb, cd)
        }

        var polished = polish3Dof(zeroRollAlpha, 0.0, zeroRollD)
        if (abs(bestBeta) > 0.25 || abs(bestAlpha - zeroRollAlpha) > 0.3 || abs(bestD - zeroRollD) > 1.5) {
            val altB = polish3Dof(bestAlpha, bestBeta, bestD)
            if (altB[0] < polished[0]) polished = altB
        }
        if (secScore.isFinite() && secScore < initScore) {
            val alt = polish3Dof(secAlpha, secBeta, secD)
            if (alt[0] < polished[0]) polished = alt
        }

        val finalAlpha = polished[1]
        val finalBeta = polished[2]
        val finalD = polished[3]
        val finalScore = evalContinuousCrossView(finalAlpha, finalBeta, finalD)
        val finalV = scoreOut[1]
        val finalH = scoreOut[2]
        val finalMatchedNormV = scoreOut[3].toInt()
        val finalMatchedH = scoreOut[4].toInt()
        val finalWallMinorEig = scoreOut[5]
        val finalBaScore = scoreOut[6]
        val finalLaserCross = scoreOut[7]
        planeNormal(finalAlpha, finalBeta)
        val (finalBaDepthMadMm, finalBaMedSignedMm) = if (hasBaAnchors) {
            evalBaDepthStatsMm(tmpN[0], tmpN[1], tmpN[2], finalD)
        } else {
            Double.NaN to Double.NaN
        }
        // Global 2D XY planarity check on the converged vertical walls: a single flat vertical
        // wall collapses onto a 2D line (minor std ~0-1.5 mm) even if initial baseline bias warped
        // local finite-difference normals within a sector.
        val finalWallXyMinorStdMm = if (finalScore.isFinite() && lastNv >= 40) {
            var meanWx = 0.0; var meanWy = 0.0
            for (i in 0 until lastNv) { meanWx += vwX[i]; meanWy += vwY[i] }
            meanWx /= lastNv; meanWy /= lastNv
            var cxx = 0.0; var cxy = 0.0; var cyy = 0.0
            for (i in 0 until lastNv) {
                val dxw = vwX[i] - meanWx
                val dyw = vwY[i] - meanWy
                cxx += dxw * dxw
                cxy += dxw * dyw
                cyy += dyw * dyw
            }
            cxx /= lastNv; cxy /= lastNv; cyy /= lastNv
            val discXy = sqrt((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy)
            sqrt((0.5 * (cxx + cyy - discXy)).coerceAtLeast(0.0))
        } else 0.0
        planeNormal(finalAlpha, finalBeta)
        val normalDeltaDeg = normalAngleFromInitialDeg(tmpN[0], tmpN[1], tmpN[2])
        val baselineDeltaMm = abs(finalD - d0)

        // Strict dual-surface & physical-delta acceptance gate (rolls back cleanly to original
        // plane by returning null if any safety rail fails):
        // - Baseline delta <= 12 mm and total 3D normal rotation <= 4.0°.
        // - Converged vertical walls must remain genuinely 3D (not a single flat vertical wall).
        // - Vertical walls MUST strictly improve (>= 8%) without correspondence collapse (>= 65%).
        // - Horizontal surfaces (when present) MUST NOT regress or lose correspondences.
        // - Overall combined residual must strictly improve by >= 0.18 mm and >= 16%.
        val maxFinalHorizMm = if (liveCalibrationMode) 3.2 else POSTBA_MAX_FINAL_HORIZ_MM
        val maxFinalThickMm = if (liveCalibrationMode) LIVE_ORBIT_MAX_FINAL_THICK_MM else POSTBA_MAX_FINAL_THICK_MM
        val maxFinalVertMm = if (liveCalibrationMode) LIVE_ORBIT_MAX_FINAL_VERT_MM else POSTBA_MAX_FINAL_VERT_MM
        if (!finalScore.isFinite() || !finalV.isFinite() ||
            baselineDeltaMm > maxBaselineDeltaMm + 1e-6 ||
            normalDeltaDeg > maxNormalAngleDeg + 1e-6 ||
            finalWallMinorEig < POSTBA_MIN_WALL_NORMAL_EIG ||
            finalWallXyMinorStdMm < POSTBA_MIN_WALL_XY_MINOR_STD_MM ||
            finalScore > maxFinalThickMm ||
            finalV > maxFinalVertMm ||
            finalMatchedNormV < max(60, (initMatchedNormV * 65) / 100)
        ) {
            diagOut?.append(
                "gate_fail(sc=%.2f/%.1f,v=%.2f/%.1f,h=%.2f,eig=%.2f,xy=%.1f,mV=%d/%d,dB=%.1f,dN=%.1f)".format(
                    java.util.Locale.US,
                    finalScore, maxFinalThickMm, finalV, maxFinalVertMm,
                    if (finalH.isFinite()) finalH else -1.0,
                    finalWallMinorEig, finalWallXyMinorStdMm, finalMatchedNormV, initMatchedNormV,
                    baselineDeltaMm, normalDeltaDeg,
                ),
            )
            return null
        }
        if (!liveCalibrationMode) {
            val standardImproved = finalScore < initScore &&
                finalV <= initV * 0.92 &&
                (initScore - finalScore) >= POSTBA_MIN_IMPROVEMENT_MM &&
                finalScore <= initScore * (1.0 - POSTBA_MIN_IMPROVEMENT_FRAC)
            val baBiasCorrected = hasBaAnchors &&
                finalScore < initScore &&
                abs(initBaMedSignedMm) >= 1.5 &&
                abs(finalBaMedSignedMm) <= abs(initBaMedSignedMm) * 0.45 &&
                finalBaScore <= initBaScore * 0.94 &&
                finalV <= initV * 1.05 + 0.10
            if (!standardImproved && !baBiasCorrected) {
                return null
            }
            if (hasBaAnchors && finalBaScore > initBaScore * 1.08 + 0.08) {
                return null
            }
        }
        if (liveCalibrationMode && finalScore > initScore + 0.05) {
            diagOut?.append("worse(%.2f>%.2f)".format(java.util.Locale.US, finalScore, initScore))
            return null
        }
        if (hasHorizConstraint && (
                !finalH.isFinite() ||
                    finalH > maxFinalHorizMm ||
                    (!liveCalibrationMode && finalH > initH * 1.10 + 0.15) ||
                    finalMatchedH < max(80, (initMatchedH * 65) / 100)
                )
        ) {
            diagOut?.append(
                "horiz_fail(h=%.2f/%.1f,sc=%.2f,v=%.2f,mH=%d/%d)".format(
                    java.util.Locale.US,
                    if (finalH.isFinite()) finalH else -1.0, maxFinalHorizMm, finalScore, finalV, finalMatchedH, initMatchedH,
                ),
            )
            return null
        }
        diagOut?.append(
            if (hasBaAnchors) {
                "ok(sc=%.2f,l=%.2f,ba=%.2f[n=%d,z=%.1fmm],v=%.2f,h=%.2f,vN=%d,sec=%d,az=%.0f)".format(
                    java.util.Locale.US,
                    finalScore, finalLaserCross, finalBaScore, nBaAnchors, finalBaDepthMadMm,
                    finalV, if (finalH.isFinite()) finalH else -1.0, nVert, vertSectors, spanDeg,
                )
            } else {
                "ok(sc=%.2f,v=%.2f,h=%.2f,vN=%d,sec=%d,az=%.0f)".format(
                    java.util.Locale.US,
                    finalScore, finalV, if (finalH.isFinite()) finalH else -1.0, nVert, vertSectors, spanDeg,
                )
            },
        )

        val totalEvaluatedPts = (nVert + nHoriz + nBaAnchors).coerceAtLeast(1)
        val matchedHorizPts = if (hasHorizConstraint) finalMatchedH.coerceIn(0, nHoriz) else nHoriz
        val inlierEvaluatedPts = (lastNv.coerceIn(0, nVert) + matchedHorizPts + nBaAnchors).coerceIn(1, totalEvaluatedPts)
        val refined = AutoLaserPlane.PlaneModel(
            nx = tmpN[0],
            ny = tmpN[1],
            nz = tmpN[2],
            dMm = -finalD,
            residualMadMm = if (finalLaserCross.isFinite()) finalLaserCross else finalScore,
            inlierCount = inlierEvaluatedPts,
            zSpanMm = initial.zSpanMm,
            source = AutoLaserPlane.SOURCE_VIO_ORBIT,
            totalPoints = totalEvaluatedPts,
            activeBins = vertSectors,
            framesAccepted = nF,
            azimuthSpanDeg = spanDeg,
            deskMadMm = if (finalH.isFinite()) finalH else Double.NaN,
        )
        return RefinementResult(
            initialPlane = initial,
            refinedPlane = refined,
            initialErrorMm = initScore,
            refinedErrorMm = finalScore,
            viewAngleSpanDeg = spanDeg,
            clusterCount = vertSectors,
            baAnchorHits = nBaAnchors,
            baDepthMadMm = finalBaDepthMadMm,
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
    ): FloatArray = reprojectFramePointsMeters(pointsCamM, plane, zMinM, zMaxM, rsTwist = null)

    internal fun reprojectFramePointsMeters(
        pointsCamM: FloatArray,
        plane: AutoLaserPlane.PlaneModel,
        zMinM: Float = 0.06f,
        zMaxM: Float = 1.10f,
        rsTwist: LaserRollingShutter.FrameTwist?,
    ): FloatArray {
        val n = pointsCamM.size / 3
        if (n <= 0) return FloatArray(0)
        val nx = plane.nx.toFloat()
        val ny = plane.ny.toFloat()
        val nz = plane.nz.toFloat()
        val negDM = (-plane.dMm * 0.001).toFloat()
        val out = FloatArray(n * 3)
        val rsInv4 = if (rsTwist != null) DoubleArray(4) else null
        val rsMid3 = if (rsTwist != null) DoubleArray(3) else null
        var w = 0
        for (i in 0 until n) {
            val x = pointsCamM[i * 3]
            val y = pointsCamM[i * 3 + 1]
            val z = pointsCamM[i * 3 + 2]
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 0.03f) continue
            if (rsTwist != null && rsInv4 != null && rsMid3 != null &&
                rsTwist.invertMidToPreRs(x.toDouble(), y.toDouble(), z.toDouble(), 1.0, rsInv4)
            ) {
                val rx = (rsInv4[0] / rsInv4[2]).toFloat()
                val ry = (rsInv4[1] / rsInv4[2]).toFloat()
                val denom = nx * rx + ny * ry + nz
                if (!denom.isFinite() || denom <= 0.025f) continue
                val zn = negDM / denom
                if (!zn.isFinite() || zn < zMinM || zn > zMaxM) continue
                rsTwist.forwardPreRsToMid((rx * zn).toDouble(), (ry * zn).toDouble(), zn.toDouble(), rsInv4[3], 1.0, rsMid3)
                out[w * 3] = rsMid3[0].toFloat()
                out[w * 3 + 1] = rsMid3[1].toFloat()
                out[w * 3 + 2] = rsMid3[2].toFloat()
            } else {
                val rx = x / z
                val ry = y / z
                val denom = nx * rx + ny * ry + nz
                if (!denom.isFinite() || denom <= 0.025f) continue
                val zn = negDM / denom
                if (!zn.isFinite() || zn < zMinM || zn > zMaxM) continue
                out[w * 3] = rx * zn
                out[w * 3 + 1] = ry * zn
                out[w * 3 + 2] = zn
            }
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
        val rsInv4 = DoubleArray(4)
        while (fi < frames.size && n < maxSamples) {
            val fr = frames[fi]
            val pts = fr.pointsCamM
            val tw = fr.rsTwist
            val pc = pts.size / 3
            if (pc >= 10) {
                val pStep = max(1, pc / 20)
                var pi = 0
                while (pi < pc && n < maxSamples) {
                    var x = pts[pi * 3] * 1000.0
                    var y = pts[pi * 3 + 1] * 1000.0
                    var z = pts[pi * 3 + 2] * 1000.0
                    if (x.isFinite() && y.isFinite() && z.isFinite() && z in 60.0..1100.0) {
                        if (tw != null && tw.invertMidToPreRs(x, y, z, 1000.0, rsInv4)) {
                            x = rsInv4[0]; y = rsInv4[1]; z = rsInv4[2]
                        }
                        if (z in 60.0..1100.0) {
                            xs[n] = x; ys[n] = y; zs[n] = z
                            n++
                        }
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

    const val MIN_BA_ANCHORS = 40
    private const val MAX_BA_ANCHORS = 4000
    private const val MAX_BA_WORLD_POINTS = 16000
    private const val BA_STRIPE_MATCH_RAD = 0.0025f
    private const val BA_INITIAL_DEPTH_CORRIDOR_M = 0.12
    private const val MIN_POINTS_PER_FRAME = 18
    private const val MAX_INITIAL_PLANE_MAD_MM = 2.5
    private const val MAX_CLUSTERS = 4
    private const val MIN_CLUSTER_SEP_DEG = 25.0
    private const val MAX_ASSIGN_ANGLE_DEG = 22.0
    private const val MIN_FRAMES_PER_CLUSTER = 6
    private const val MAX_RAYS_PER_CLUSTER = 720
    private const val QUERY_RAYS_PER_CLUSTER = 180
    private const val MIN_BASELINE_MM = 20.0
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
    private const val POSTBA_MAX_BASELINE_DELTA_MM = 12.0
    private const val POSTBA_MAX_NORMAL_ANGLE_DEG = 4.0
    private const val POSTBA_MAX_YAW_DEG = 4.0
    private const val POSTBA_MAX_ROLL_DEG = 4.0
    private const val LIVE_ORBIT_MAX_BASELINE_DELTA_MM = 22.0
    private const val LIVE_ORBIT_MAX_NORMAL_ANGLE_DEG = 9.0
    private const val LIVE_ORBIT_MAX_YAW_DEG = 9.0
    private const val LIVE_ORBIT_MAX_ROLL_DEG = 6.0
    private const val LIVE_ORBIT_MAX_FINAL_THICK_MM = 2.2
    private const val LIVE_ORBIT_MAX_FINAL_VERT_MM = 2.5
    private const val POSTBA_MIN_VERT_RAYS_PER_SECTOR = 12
    private const val POSTBA_MIN_AZIMUTH_SPAN_DEG = 60.0
    private const val POSTBA_MIN_WALL_NORMAL_EIG = 0.04
    private const val POSTBA_MIN_WALL_XY_MINOR_STD_MM = 3.5
    private const val POSTBA_MAX_FINAL_THICK_MM = 2.4
    private const val POSTBA_MAX_FINAL_VERT_MM = 2.8
    private const val POSTBA_MAX_FINAL_HORIZ_MM = 2.5
    private const val POSTBA_MIN_IMPROVEMENT_MM = 0.18
    private const val POSTBA_MIN_IMPROVEMENT_FRAC = 0.16
}
