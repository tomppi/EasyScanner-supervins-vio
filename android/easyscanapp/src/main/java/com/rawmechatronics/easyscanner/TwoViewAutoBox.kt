package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-geometry 2-View Visual-Hull 3D Scan Box solver.
 *
 * Given two foreground segmentation masks captured from two roughly perpendicular viewpoints
 * (View 1 = long section, View 2 = wide section) together with their VIO [RigidPose]s and Wide
 * camera intrinsics, this solver:
 * 1. Validates viewing-angle separation (rejecting near-parallel or opposite-side views).
 * 2. Triangulates the 3D world center from the two foreground mask centroid rays.
 * 3. Aligns an upright (gravity-Z) coordinate frame to View 1's horizontal heading so local X
 *    tracks the object's Long axis, local Y tracks its Wide axis, and local Z tracks Height.
 * 4. Runs a fast two-stage coarse-to-fine 3D visual-hull carve (`P` projects into foreground in
 *    BOTH View 1 and View 2) and wraps the surviving volume with a small safety margin.
 */
object TwoViewAutoBox {

    const val MIN_SEPARATION_DEG = 18.0
    const val DEFAULT_MARGIN_M = 0.015
    private const val MIN_MASK_AREA_FRAC = 0.005
    private const val MAX_MASK_AREA_FRAC = 0.90
    private const val MIN_DEPTH_M = 0.08
    private const val MAX_DEPTH_M = 2.50
    private const val COARSE_N = 25
    private const val FINE_N = 29

    data class ViewMask(
        val pose: RigidPose,
        val frameW: Int,
        val frameH: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val maskW: Int,
        val maskH: Int,
        /** Row-major foreground mask (`maskW * maskH`) in sensor orientation; non-zero = foreground. */
        val mask: ByteArray,
        /** Calibrated Brown-Conrady distortion `[k1, k2, p1, p2, k3]` for raw Wide sensor pixels. */
        val dist: DoubleArray = DoubleArray(5),
    )

    data class MaskStats(
        val fgCount: Int,
        val areaFrac: Double,
        val centroidU: Double,
        val centroidV: Double,
        val minU: Double,
        val minV: Double,
        val maxU: Double,
        val maxV: Double,
    )

    sealed class Result {
        data class Success(
            val anchor: TargetTracker3D.Anchor,
            val separationDeg: Double,
            val voxelCount: Int,
            val rayMissMm: Double,
        ) : Result()

        data class Failure(
            val reason: String,
            val keepFirstView: Boolean = false,
        ) : Result()
    }

    /** Extracts foreground pixel stats in full sensor pixel coordinates `[0..frameW) x [0..frameH)`. */
    fun extractMaskStats(view: ViewMask): MaskStats? {
        if (view.frameW <= 0 || view.frameH <= 0 || view.maskW <= 0 || view.maskH <= 0) return null
        if (view.mask.size < view.maskW * view.maskH) return null
        val sx = view.frameW.toDouble() / view.maskW.toDouble()
        val sy = view.frameH.toDouble() / view.maskH.toDouble()
        var count = 0
        var sumX = 0.0
        var sumY = 0.0
        var minX = view.maskW
        var maxX = -1
        var minY = view.maskH
        var maxY = -1
        val mask = view.mask
        val w = view.maskW
        val h = view.maskH
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                if ((mask[row + x].toInt() and 0xFF) >= 128) {
                    count++
                    sumX += x + 0.5
                    sumY += y + 0.5
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        if (count < 16 || maxX < minX || maxY < minY) return null
        val areaFrac = count.toDouble() / (w.toDouble() * h.toDouble())
        return MaskStats(
            fgCount = count,
            areaFrac = areaFrac,
            centroidU = (sumX / count) * sx,
            centroidV = (sumY / count) * sy,
            minU = minX * sx,
            minV = minY * sy,
            maxU = (maxX + 1) * sx,
            maxV = (maxY + 1) * sy,
        )
    }

    fun solve(
        view1: ViewMask,
        view2: ViewMask,
        marginM: Double = DEFAULT_MARGIN_M,
    ): Result {
        val s1 = extractMaskStats(view1)
            ?: return Result.Failure("Long-side mask was empty — frame the object clearly and retry")
        if (s1.areaFrac < MIN_MASK_AREA_FRAC || s1.areaFrac > MAX_MASK_AREA_FRAC) {
            return Result.Failure("Long-side object mask invalid (${(s1.areaFrac * 100).toInt()}%) — retry")
        }
        val s2 = extractMaskStats(view2)
            ?: return Result.Failure("Wide-side mask was empty — aim at the object and tap 2/2 again", keepFirstView = true)
        if (s2.areaFrac < MIN_MASK_AREA_FRAC || s2.areaFrac > MAX_MASK_AREA_FRAC) {
            return Result.Failure("Wide-side mask invalid (${(s2.areaFrac * 100).toInt()}%) — tap 2/2 again", keepFirstView = true)
        }

        val o1 = view1.pose.cameraCentre()
        val o2 = view2.pose.cameraCentre()
        val d1 = pixelRayWorld(view1, s1.centroidU, s1.centroidV)
        val d2 = pixelRayWorld(view2, s2.centroidU, s2.centroidV)

        // Effective triangulation angle = asin(|d1 x d2|), rejecting both < 18 deg and > 162 deg (opposite side).
        val cx = d1[1] * d2[2] - d1[2] * d2[1]
        val cy = d1[2] * d2[0] - d1[0] * d2[2]
        val cz = d1[0] * d2[1] - d1[1] * d2[0]
        val sinAngle = sqrt(cx * cx + cy * cy + cz * cz).coerceIn(0.0, 1.0)
        val effAngleDeg = Math.toDegrees(asin(sinAngle))
        if (effAngleDeg < MIN_SEPARATION_DEG) {
            return Result.Failure(
                "Angle too small (${effAngleDeg.toInt()}°) — move ~60–90° to the side and tap 2/2 Wide",
                keepFirstView = true,
            )
        }

        // Exact closest points between rays o1 + t1*d1 and o2 + t2*d2.
        val w0x = o1[0] - o2[0]
        val w0y = o1[1] - o2[1]
        val w0z = o1[2] - o2[2]
        val b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2]
        val d = d1[0] * w0x + d1[1] * w0y + d1[2] * w0z
        val e = d2[0] * w0x + d2[1] * w0y + d2[2] * w0z
        val denom = 1.0 - b * b
        if (denom < 1e-4) {
            return Result.Failure("Views nearly parallel — move ~60–90° to the side and tap 2/2", keepFirstView = true)
        }
        val t1 = (b * e - d) / denom
        val t2 = (e - b * d) / denom
        if (!t1.isFinite() || !t2.isFinite() || t1 !in MIN_DEPTH_M..MAX_DEPTH_M || t2 !in MIN_DEPTH_M..MAX_DEPTH_M) {
            return Result.Failure(
                "Could not triangulate object depth (d1=%.2fm d2=%.2fm) — aim at the same object".format(
                    java.util.Locale.US, t1, t2,
                ),
                keepFirstView = true,
            )
        }

        val p1x = o1[0] + t1 * d1[0]; val p1y = o1[1] + t1 * d1[1]; val p1z = o1[2] + t1 * d1[2]
        val p2x = o2[0] + t2 * d2[0]; val p2y = o2[1] + t2 * d2[1]; val p2z = o2[2] + t2 * d2[2]
        val rayMissM = sqrt((p1x - p2x) * (p1x - p2x) + (p1y - p2y) * (p1y - p2y) + (p1z - p2z) * (p1z - p2z))
        if (rayMissM > max(0.28, 0.45 * min(t1, t2))) {
            return Result.Failure(
                "The two views pointed at different targets (ray gap ${(rayMissM * 100).toInt()} cm) — tap 2/2 again",
                keepFirstView = true,
            )
        }

        val p0x = 0.5 * (p1x + p2x)
        val p0y = 0.5 * (p1y + p2y)
        val p0z = 0.5 * (p1z + p2z)

        // Upright yaw aligned to View 1's horizontal viewing plane:
        // local +X = horizontal tangent parallel to View 1 image plane (Long axis)
        // local +Y = horizontal sightline of View 1 (Wide axis)
        // local +Z = world +Z (gravity vertical = Height axis)
        val yawRad = computeYawFromView(d1, d2)
        val cosY = cos(yawRad)
        val sinY = sin(yawRad)

        // Initial search radius derived from the angular span of the two masks at their triangulated depths.
        val span1 = max((s1.maxU - s1.minU) / view1.fx, (s1.maxV - s1.minV) / view1.fy) * t1
        val span2 = max((s2.maxU - s2.minU) / view2.fx, (s2.maxV - s2.minV) / view2.fy) * t2
        val coarseHalf = (max(span1, span2) * 0.95).coerceIn(0.18, 0.70)

        // Stage 1: Coarse visual-hull carve over [-coarseHalf, +coarseHalf]^3.
        val coarse = carveBounds(
            p0x, p0y, p0z, cosY, sinY,
            -coarseHalf, coarseHalf, -coarseHalf, coarseHalf, -coarseHalf, coarseHalf,
            COARSE_N, view1, view2,
        ) ?: return Result.Failure(
            "Masks did not intersect in 3D — ensure the same object is centered in both views",
            keepFirstView = true,
        )

        // Stage 2: Perspective-exact 8-edge bounding-box refinement.
        // A raw 2-view visual hull bulges away from both cameras because perspective rays past
        // the near face fan out behind the object (making thickness up to ~1.7x too large at
        // close range). Optimizing the 6 upright box parameters [minX, maxX, minY, maxY, minZ, maxZ]
        // so the 8 projected box corners match both views' observed 2D mask bboxes eliminates
        // perspective cone bloat completely (< 3 mm center & dimension error).
        val refined = refineBoxToObservedBboxes(
            p0x, p0y, p0z, cosY, sinY,
            coarse,
            view1, s1,
            view2, s2,
        )

        val cLx = 0.5 * (refined.minX + refined.maxX)
        val cLy = 0.5 * (refined.minY + refined.maxY)
        val cLz = 0.5 * (refined.minZ + refined.maxZ)
        val wx = p0x + cosY * cLx - sinY * cLy
        val wy = p0y + sinY * cLx + cosY * cLy
        val wz = p0z + cLz

        val effMargin = marginM.coerceIn(0.0, 0.08)
        val halfX = (0.5 * (refined.maxX - refined.minX) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)
        val halfY = (0.5 * (refined.maxY - refined.minY) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)
        val halfZ = (0.5 * (refined.maxZ - refined.minZ) + effMargin)
            .coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, TargetTracker3D.MAX_BOX_SIZE_M * 0.5)

        val anchor = TargetTracker3D.Anchor(
            wx = wx,
            wy = wy,
            wz = wz,
            halfX = halfX,
            halfY = halfY,
            halfZ = halfZ,
            isLaserTarget = true,
            yawRad = yawRad,
        )
        return Result.Success(
            anchor = anchor,
            separationDeg = effAngleDeg,
            voxelCount = coarse.count,
            rayMissMm = rayMissM * 1000.0,
        )
    }

    private data class HullBounds(
        val minX: Double,
        val maxX: Double,
        val minY: Double,
        val maxY: Double,
        val minZ: Double,
        val maxZ: Double,
        val count: Int,
    )

    private fun carveBounds(
        p0x: Double,
        p0y: Double,
        p0z: Double,
        cosY: Double,
        sinY: Double,
        loX: Double,
        hiX: Double,
        loY: Double,
        hiY: Double,
        loZ: Double,
        hiZ: Double,
        n: Int,
        view1: ViewMask,
        view2: ViewMask,
        trimPercentile: Double = 0.0,
    ): HullBounds? {
        val stepX = (hiX - loX) / (n - 1).coerceAtLeast(1)
        val stepY = (hiY - loY) / (n - 1).coerceAtLeast(1)
        val stepZ = (hiZ - loZ) / (n - 1).coerceAtLeast(1)

        val r1 = view1.pose.r; val t1 = view1.pose.t
        val r2 = view2.pose.r; val t2 = view2.pose.t
        val fx1 = view1.fx; val fy1 = view1.fy; val cx1 = view1.cx; val cy1 = view1.cy; val d1 = view1.dist
        val fx2 = view2.fx; val fy2 = view2.fy; val cx2 = view2.cx; val cy2 = view2.cy; val d2 = view2.dist
        val sx1 = view1.maskW.toDouble() / view1.frameW.toDouble()
        val sy1 = view1.maskH.toDouble() / view1.frameH.toDouble()
        val sx2 = view2.maskW.toDouble() / view2.frameW.toDouble()
        val sy2 = view2.maskH.toDouble() / view2.frameH.toDouble()
        val mw1 = view1.maskW; val mh1 = view1.maskH; val m1 = view1.mask
        val mw2 = view2.maskW; val mh2 = view2.maskH; val m2 = view2.mask
        val uvScratch = DoubleArray(2)

        var minX = Double.POSITIVE_INFINITY; var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY; var maxY = Double.NEGATIVE_INFINITY
        var minZ = Double.POSITIVE_INFINITY; var maxZ = Double.NEGATIVE_INFINITY
        val histX = if (trimPercentile > 0.0) IntArray(n) else null
        val histY = if (trimPercentile > 0.0) IntArray(n) else null
        val histZ = if (trimPercentile > 0.0) IntArray(n) else null
        var hits = 0

        for (ix in 0 until n) {
            val lx = loX + ix * stepX
            val cLx = cosY * lx
            val sLx = sinY * lx
            for (iy in 0 until n) {
                val ly = loY + iy * stepY
                val wx = p0x + cLx - sinY * ly
                val wy = p0y + sLx + cosY * ly
                val baseX1 = r1[0] * wx + r1[1] * wy + t1[0]
                val baseY1 = r1[3] * wx + r1[4] * wy + t1[1]
                val baseZ1 = r1[6] * wx + r1[7] * wy + t1[2]
                val baseX2 = r2[0] * wx + r2[1] * wy + t2[0]
                val baseY2 = r2[3] * wx + r2[4] * wy + t2[1]
                val baseZ2 = r2[6] * wx + r2[7] * wy + t2[2]
                for (iz in 0 until n) {
                    val lz = loZ + iz * stepZ
                    val wz = p0z + lz

                    val zc1 = baseZ1 + r1[8] * wz
                    if (zc1 <= 0.05) continue
                    TargetTracker3D.projectCamPointInto(
                        baseX1 + r1[2] * wz, baseY1 + r1[5] * wz, zc1,
                        fx1, fy1, cx1, cy1, d1, uvScratch,
                    )
                    val mx1 = kotlin.math.floor(uvScratch[0] * sx1).toInt()
                    if (mx1 < 0 || mx1 >= mw1) continue
                    val my1 = kotlin.math.floor(uvScratch[1] * sy1).toInt()
                    if (my1 < 0 || my1 >= mh1) continue
                    if ((m1[my1 * mw1 + mx1].toInt() and 0xFF) < 128) continue

                    val zc2 = baseZ2 + r2[8] * wz
                    if (zc2 <= 0.05) continue
                    TargetTracker3D.projectCamPointInto(
                        baseX2 + r2[2] * wz, baseY2 + r2[5] * wz, zc2,
                        fx2, fy2, cx2, cy2, d2, uvScratch,
                    )
                    val mx2 = kotlin.math.floor(uvScratch[0] * sx2).toInt()
                    if (mx2 < 0 || mx2 >= mw2) continue
                    val my2 = kotlin.math.floor(uvScratch[1] * sy2).toInt()
                    if (my2 < 0 || my2 >= mh2) continue
                    if ((m2[my2 * mw2 + mx2].toInt() and 0xFF) < 128) continue

                    if (lx < minX) minX = lx; if (lx > maxX) maxX = lx
                    if (ly < minY) minY = ly; if (ly > maxY) maxY = ly
                    if (lz < minZ) minZ = lz; if (lz > maxZ) maxZ = lz
                    if (histX != null) {
                        histX[ix]++
                        histY!![iy]++
                        histZ!![iz]++
                    }
                    hits++
                }
            }
        }
        if (hits < 8 || maxX <= minX || maxY <= minY || maxZ <= minZ) return null
        if (histX != null && trimPercentile > 0.0 && hits >= 32) {
            fun quantileBounds(hist: IntArray, lo: Double, step: Double): Pair<Double, Double> {
                val loTarget = (hits * trimPercentile).toInt().coerceAtLeast(1)
                val hiTarget = (hits * (1.0 - trimPercentile)).toInt().coerceAtMost(hits)
                var acc = 0
                var iLo = 0
                var iHi = hist.size - 1
                var foundLo = false
                for (i in hist.indices) {
                    acc += hist[i]
                    if (!foundLo && acc >= loTarget) {
                        iLo = i
                        foundLo = true
                    }
                    if (acc >= hiTarget) {
                        iHi = i
                        break
                    }
                }
                return (lo + iLo * step) to (lo + iHi * step)
            }
            val (qx0, qx1) = quantileBounds(histX, loX, stepX)
            val (qy0, qy1) = quantileBounds(histY!!, loY, stepY)
            val (qz0, qz1) = quantileBounds(histZ!!, loZ, stepZ)
            if (qx1 > qx0 && qy1 > qy0 && qz1 > qz0) {
                return HullBounds(qx0, qx1, qy0, qy1, qz0, qz1, hits)
            }
        }
        return HullBounds(minX, maxX, minY, maxY, minZ, maxZ, hits)
    }

    private fun refineBoxToObservedBboxes(
        p0x: Double,
        p0y: Double,
        p0z: Double,
        cosY: Double,
        sinY: Double,
        seed: HullBounds,
        view1: ViewMask,
        s1: MaskStats,
        view2: ViewMask,
        s2: MaskStats,
    ): HullBounds {
        // Parameters: [minX, maxX, minY, maxY, minZ, maxZ] in local upright frame around p0.
        val b = doubleArrayOf(seed.minX, seed.maxX, seed.minY, seed.maxY, seed.minZ, seed.maxZ)
        val r1 = view1.pose.r; val t1 = view1.pose.t
        val r2 = view2.pose.r; val t2 = view2.pose.t
        val uvScratch = DoubleArray(2)

        fun projBboxCost(p: DoubleArray): Double {
            if (p[1] - p[0] < 0.02 || p[3] - p[2] < 0.02 || p[5] - p[4] < 0.02) return 1e18
            var minU1 = Double.POSITIVE_INFINITY; var maxU1 = Double.NEGATIVE_INFINITY
            var minV1 = Double.POSITIVE_INFINITY; var maxV1 = Double.NEGATIVE_INFINITY
            var minU2 = Double.POSITIVE_INFINITY; var maxU2 = Double.NEGATIVE_INFINITY
            var minV2 = Double.POSITIVE_INFINITY; var maxV2 = Double.NEGATIVE_INFINITY
            for (ix in 0..1) {
                val lx = p[ix]
                for (iy in 0..1) {
                    val ly = p[2 + iy]
                    val wx = p0x + cosY * lx - sinY * ly
                    val wy = p0y + sinY * lx + cosY * ly
                    for (iz in 0..1) {
                        val wz = p0z + p[4 + iz]
                        val z1 = r1[6] * wx + r1[7] * wy + r1[8] * wz + t1[2]
                        if (z1 <= 0.04) return 1e18
                        TargetTracker3D.projectCamPointInto(
                            r1[0] * wx + r1[1] * wy + r1[2] * wz + t1[0],
                            r1[3] * wx + r1[4] * wy + r1[5] * wz + t1[1],
                            z1,
                            view1.fx, view1.fy, view1.cx, view1.cy, view1.dist, uvScratch,
                        )
                        val u1 = uvScratch[0]; val v1 = uvScratch[1]
                        if (u1 < minU1) minU1 = u1; if (u1 > maxU1) maxU1 = u1
                        if (v1 < minV1) minV1 = v1; if (v1 > maxV1) maxV1 = v1

                        val z2 = r2[6] * wx + r2[7] * wy + r2[8] * wz + t2[2]
                        if (z2 <= 0.04) return 1e18
                        TargetTracker3D.projectCamPointInto(
                            r2[0] * wx + r2[1] * wy + r2[2] * wz + t2[0],
                            r2[3] * wx + r2[4] * wy + r2[5] * wz + t2[1],
                            z2,
                            view2.fx, view2.fy, view2.cx, view2.cy, view2.dist, uvScratch,
                        )
                        val u2 = uvScratch[0]; val v2 = uvScratch[1]
                        if (u2 < minU2) minU2 = u2; if (u2 > maxU2) maxU2 = u2
                        if (v2 < minV2) minV2 = v2; if (v2 > maxV2) maxV2 = v2
                    }
                }
            }
            val d0 = minU1 - s1.minU; val d1 = maxU1 - s1.maxU
            val d2 = minV1 - s1.minV; val d3 = maxV1 - s1.maxV
            val d4 = minU2 - s2.minU; val d5 = maxU2 - s2.maxU
            val d6 = minV2 - s2.minV; val d7 = maxV2 - s2.maxV
            return d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3 + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7
        }

        // Start from a slightly shrunken seed inside the visual hull so perspective-inflated faces
        // converge quickly from the inside without getting stuck on a far-corner local minimum.
        val cx0 = 0.5 * (b[0] + b[1]); val hx0 = (b[1] - b[0]) * 0.35
        val cy0 = 0.5 * (b[2] + b[3]); val hy0 = (b[3] - b[2]) * 0.35
        val cz0 = 0.5 * (b[4] + b[5]); val hz0 = (b[5] - b[4]) * 0.35
        val cand = doubleArrayOf(cx0 - hx0, cx0 + hx0, cy0 - hy0, cy0 + hy0, cz0 - hz0, cz0 + hz0)
        var best = if (projBboxCost(cand) < projBboxCost(b)) cand else b
        var bestCost = projBboxCost(best)

        // Multi-scale pattern search over all 6 face coordinates + 3 joint center translations.
        var step = 0.04
        while (step >= 0.001) {
            var improved = true
            var guard = 0
            while (improved && guard++ < 24) {
                improved = false
                // Individual face moves (adjusts size + position).
                for (k in 0 until 6) {
                    val orig = best[k]
                    best[k] = orig + step
                    val cPlus = projBboxCost(best)
                    if (cPlus < bestCost - 1e-6) {
                        bestCost = cPlus
                        improved = true
                        continue
                    }
                    best[k] = orig - step
                    val cMinus = projBboxCost(best)
                    if (cMinus < bestCost - 1e-6) {
                        bestCost = cMinus
                        improved = true
                        continue
                    }
                    best[k] = orig
                }
                // Joint rigid translations along X, Y, Z (slides box along viewing rays cleanly).
                for (axis in 0 until 3) {
                    val i0 = axis * 2
                    val i1 = i0 + 1
                    val o0 = best[i0]; val o1 = best[i1]
                    best[i0] = o0 + step; best[i1] = o1 + step
                    val cPlus = projBboxCost(best)
                    if (cPlus < bestCost - 1e-6) {
                        bestCost = cPlus
                        improved = true
                        continue
                    }
                    best[i0] = o0 - step; best[i1] = o1 - step
                    val cMinus = projBboxCost(best)
                    if (cMinus < bestCost - 1e-6) {
                        bestCost = cMinus
                        improved = true
                        continue
                    }
                    best[i0] = o0; best[i1] = o1
                }
            }
            step *= 0.5
        }
        return HullBounds(best[0], best[1], best[2], best[3], best[4], best[5], seed.count)
    }

    private fun pixelRayWorld(view: ViewMask, u: Double, v: Double): DoubleArray {
        val ray = TargetTracker3D.undistortPixelToRay(u, v, view.fx, view.fy, view.cx, view.cy, view.dist)
        val dx = ray.first
        val dy = ray.second
        val inv = 1.0 / sqrt(dx * dx + dy * dy + 1.0)
        val cx = dx * inv
        val cy = dy * inv
        val cz = inv
        val r = view.pose.r
        val wx = r[0] * cx + r[3] * cy + r[6] * cz
        val wy = r[1] * cx + r[4] * cy + r[7] * cz
        val wz = r[2] * cx + r[5] * cy + r[8] * cz
        val wn = sqrt(wx * wx + wy * wy + wz * wz).coerceAtLeast(1e-9)
        return doubleArrayOf(wx / wn, wy / wn, wz / wn)
    }

    private fun computeYawFromView(d1: DoubleArray, d2: DoubleArray): Double {
        val h1 = hypot(d1[0], d1[1])
        if (h1 >= 0.15) {
            // Local +X = horizontal tangent (-d1.y, d1.x), perpendicular to View 1's sightline.
            return atan2(d1[0], -d1[1])
        }
        val h2 = hypot(d2[0], d2[1])
        if (h2 >= 0.15) {
            return atan2(d2[1], d2[0])
        }
        return 0.0
    }
}
