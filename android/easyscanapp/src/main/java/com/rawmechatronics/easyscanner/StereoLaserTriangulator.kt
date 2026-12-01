package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Dual-camera epipolar stereo laser triangulator (Wide + Ultrawide).
 *
 * Given sub-pixel laser stripe detections on the Wide camera (`LASER_RAW`) and a
 * time-paired Ultrawide YUV frame, searches each Wide laser ray's exact bounded
 * epipolar segment (`Z in [100 mm, 1500 mm]`) inside the Ultrawide image, locates
 * the narrow-ridge sub-pixel laser peak, and triangulates 3D points `X_wide` (mm)
 * via two-ray closest-midpoint triangulation.
 *
 * Supports:
 *  - Temporal sync compensation (`dt = t_uw - t_wide`) using 480 Hz VIO twist
 *    `(omega_wide, vel_wide)` for hardware `APPROXIMATE` multi-camera sync.
 *  - Calibration-free stereo laser capture (injecting `LASER_CAM` when no laser plane
 *    is calibrated or when stereo laser is selected as primary source).
 *  - Live laser-plane health cross-check (median `z_stereo - z_plane` residual in mm).
 */
object StereoLaserTriangulator {

    /** True on Android when `libsupervins_jni.so` is loaded; false in JVM unit tests (falls back to Kotlin loop). */
    private val hasNativeStereoLaser: Boolean by lazy {
        try {
            NativeLib.hasSuperVins
        } catch (_: Throwable) {
            false
        }
    }

    data class CameraModel(
        val width: Int,
        val height: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val dist: DoubleArray = DoubleArray(5),
    )

    /** Immutable snapshot of a paired Ultrawide YUV_420_888 frame. */
    class UwYuvFrame(
        val width: Int,
        val height: Int,
        val timestampNs: Long,
        val y: ByteArray,
        val yStride: Int,
        val u: ByteArray,
        val v: ByteArray,
        val uvStride: Int,
        val uvPixelStride: Int,
    )

    data class Result(
        /** Triangulated 3D points in Wide camera frame (mm), packed `[x0, y0, z0, ...]`. */
        val pointsWideMm: FloatArray,
        /** Number of successfully triangulated stereo laser points. */
        val pointCount: Int,
        /** Total Wide laser pixels attempted. */
        val attemptedCount: Int,
        /** Median `z_stereo - z_plane` (mm) when plane `LASER_CAM` was provided, else `Double.NaN`. */
        val planeDeltaMedianMm: Double = Double.NaN,
        /** Median absolute deviation of `z_stereo - z_plane` (mm), else `Double.NaN`. */
        val planeDeltaMadMm: Double = Double.NaN,
        /** Number of points used for the plane cross-check. */
        val planeComparedCount: Int = 0,
        /** Timestamp gap `|t_uw - t_wide|` in ms. */
        val syncGapMs: Double = 0.0,
    )

    /**
     * Triangulates Wide laser stripe pixels [widePx] (`[u0, v0, u1, v1, ...]`, [wideCount] pairs)
     * against a paired Ultrawide YUV frame [uw].
     *
     * When [planeLaserCamMm] is non-null (optional `[x, y, z, ...]` in Wide frame, mm), also
     * computes a robust median depth cross-check `z_stereo - z_plane` (mm).
     */
    fun triangulate(
        widePx: FloatArray,
        wideOffset: Int,
        wideCount: Int,
        wideCam: CameraModel,
        uw: UwYuvFrame,
        uwCam: CameraModel,
        tUwFromWide: DoubleArray,
        laserColor: String,
        dtSec: Double = 0.0,
        omegaWide: DoubleArray? = null,
        velWide: DoubleArray? = null,
        planeLaserCamMm: FloatArray? = null,
        planeLaserCount: Int = 0,
        zMinMm: Double = DEFAULT_Z_MIN_MM,
        zMaxMm: Double = DEFAULT_Z_MAX_MM,
    ): Result {
        val syncGapMs = abs(dtSec) * 1000.0
        if (wideCount <= 0 || wideCam.fx <= 10.0 || uwCam.fx <= 10.0) {
            return Result(FloatArray(0), 0, wideCount, syncGapMs = syncGapMs)
        }

        // Apply optional IMU twist compensation for APPROXIMATE sync gap dt = t_uw - t_wide.
        val tUwFromWideEff = compensateSyncTransform(tUwFromWide, dtSec, omegaWide, velWide)
        val tWideFromUwEff = StereoCameraRig.invertSe3(tUwFromWideEff)

        val mode = when (laserColor.lowercase()) {
            "green" -> MODE_GREEN
            "auto" -> MODE_AUTO
            else -> MODE_RED
        }

        val out = FloatArray(wideCount * 3)
        var outN = 0
        val planeDeltas = if (planeLaserCamMm != null && planeLaserCount > 0) DoubleArray(wideCount) else null
        var deltaN = 0
        val zMinM = zMinMm / 1000.0
        val zMaxM = zMaxMm / 1000.0

        var usedNative = false
        if (hasNativeStereoLaser) {
            try {
                val wideCam11 = doubleArrayOf(
                    wideCam.width.toDouble(), wideCam.height.toDouble(),
                    wideCam.fx, wideCam.fy, wideCam.cx, wideCam.cy,
                    wideCam.dist.getOrElse(0) { 0.0 }, wideCam.dist.getOrElse(1) { 0.0 },
                    wideCam.dist.getOrElse(2) { 0.0 }, wideCam.dist.getOrElse(3) { 0.0 },
                    wideCam.dist.getOrElse(4) { 0.0 },
                )
                val uwCam11 = doubleArrayOf(
                    uwCam.width.toDouble(), uwCam.height.toDouble(),
                    uwCam.fx, uwCam.fy, uwCam.cx, uwCam.cy,
                    uwCam.dist.getOrElse(0) { 0.0 }, uwCam.dist.getOrElse(1) { 0.0 },
                    uwCam.dist.getOrElse(2) { 0.0 }, uwCam.dist.getOrElse(3) { 0.0 },
                    uwCam.dist.getOrElse(4) { 0.0 },
                )
                val outIdx = if (planeDeltas != null) IntArray(wideCount) else null
                outN = NativeLib.nativeStereoLaserTriangulate(
                    widePx, wideOffset, wideCount,
                    wideCam11,
                    uw.y, uw.u, uw.v,
                    uw.width, uw.height, uw.yStride, uw.uvStride, uw.uvPixelStride,
                    uwCam11,
                    tUwFromWideEff,
                    tWideFromUwEff,
                    mode,
                    zMinM, zMaxM,
                    out,
                    outIdx,
                )
                usedNative = true
                if (planeDeltas != null && planeLaserCamMm != null && outIdx != null) {
                    for (k in 0 until outN) {
                        val i = outIdx[k]
                        val uW = widePx[wideOffset + i * 2].toDouble()
                        val vW = widePx[wideOffset + i * 2 + 1].toDouble()
                        val planeZ = findNearestPlaneZ(uW, vW, wideCam, planeLaserCamMm, planeLaserCount, i)
                        if (planeZ.isFinite() && planeZ in zMinMm..zMaxMm) {
                            planeDeltas[deltaN++] = out[k * 3 + 2].toDouble() - planeZ
                        }
                    }
                }
            } catch (_: UnsatisfiedLinkError) {
                usedNative = false
            }
        }

        if (!usedNative) {
            val normW = DoubleArray(2)
            val normUw = DoubleArray(2)
            val projNear = DoubleArray(2)
            val projFar = DoubleArray(2)
            val triPt = DoubleArray(3)

            // Baseline center of UW in Wide frame (metres)
            val cUwX = tWideFromUwEff[3]
            val cUwY = tWideFromUwEff[7]
            val cUwZ = tWideFromUwEff[11]

            for (i in 0 until wideCount) {
            val uW = widePx[wideOffset + i * 2].toDouble()
            val vW = widePx[wideOffset + i * 2 + 1].toDouble()
            if (!uW.isFinite() || !vW.isFinite()) continue

            undistortPixel(uW, vW, wideCam, normW)
            val dxW = normW[0]
            val dyW = normW[1]
            val dzW = 1.0

            // Project near (zMinM) and far (zMaxM) points along the Wide ray into Ultrawide pixels.
            if (!projectWideRayPointToUw(dxW, dyW, zMinM, tUwFromWideEff, uwCam, projNear)) continue
            if (!projectWideRayPointToUw(dxW, dyW, zMaxM, tUwFromWideEff, uwCam, projFar)) continue

            val segDx = projFar[0] - projNear[0]
            val segDy = projFar[1] - projNear[1]
            val segLen = sqrt(segDx * segDx + segDy * segDy)
            if (!segLen.isFinite() || segLen < 1.5 || segLen > 240.0) continue

            val ux = segDx / segLen
            val uy = segDy / segLen
            // Unit vector perpendicular to epipolar line (for +/- 1 px calibration-tolerance search)
            val px = -uy
            val py = ux

            val steps = segLen.roundToInt().coerceIn(4, 180)
            val invSteps = 1.0 / steps

            var bestScore = 0
            var bestStep = -1
            var bestPerp = 0
            val scores = IntArray(steps + 1)
            val bestPerps = IntArray(steps + 1)

            for (s in 0..steps) {
                val frac = s * invSteps
                val bx = projNear[0] + segDx * frac
                val by = projNear[1] + segDy * frac
                var localBest = 0
                var localP = 0
                for (po in -1..1) {
                    val fx = bx + px * po
                    val fy = by + py * po
                    if (fx < 1.0 || fx >= uw.width - 2.0 || fy < 1.0 || fy >= uw.height - 2.0) continue
                    val sc = sampleLaserScoreBilinear(uw, fx, fy, mode)
                    if (sc > localBest) {
                        localBest = sc
                        localP = po
                    }
                }
                scores[s] = localBest
                bestPerps[s] = localP
                if (localBest > bestScore) {
                    bestScore = localBest
                    bestStep = s
                    bestPerp = localP
                }
            }

            if (bestStep < 0 || bestScore < MIN_UW_PEAK_SCORE) continue

            // Narrow-ridge shoulder check along the epipolar line: reject broad colored surfaces
            // or a laser stripe running nearly parallel to the epipolar line.
            val shOff = max(4, min(10, steps / 3))
            val leftSh = if (bestStep - shOff >= 0) scores[bestStep - shOff] else sampleAtDist(
                uw, projNear[0] + segDx * (bestStep * invSteps) - ux * shOff,
                projNear[1] + segDy * (bestStep * invSteps) - uy * shOff, mode,
            )
            val rightSh = if (bestStep + shOff <= steps) scores[bestStep + shOff] else sampleAtDist(
                uw, projNear[0] + segDx * (bestStep * invSteps) + ux * shOff,
                projNear[1] + segDy * (bestStep * invSteps) + uy * shOff, mode,
            )
            val maxSh = max(leftSh, rightSh)
            if (bestScore - maxSh < MIN_UW_CONTRAST || maxSh > (bestScore * MAX_SHOULDER_RATIO).toInt()) continue

            // Fine 0.25-step floating-point sub-pixel refinement around bestStep.
            // YUV 4:2:0 chroma (U/V) is 2x2 subsampled (2 px pitch), which can alias narrow laser
            // peaks by up to ~0.4 px; when full-resolution 1x1 luma Y stands clearly above the
            // epipolar shoulders, refine the centroid on full-res bilinear Y for <0.05 px accuracy.
            val centerStep = bestStep.toDouble()
            val peakFx = projNear[0] + segDx * (centerStep * invSteps) + px * bestPerp
            val peakFy = projNear[1] + segDy * (centerStep * invSteps) + py * bestPerp
            val peakY = sampleLumaBilinear(uw, peakFx, peakFy)
            val leftY = sampleLumaBilinear(uw, peakFx - ux * shOff, peakFy - uy * shOff)
            val rightY = sampleLumaBilinear(uw, peakFx + ux * shOff, peakFy + uy * shOff)
            val shoulderY = max(leftY, rightY)
            val useFullResLuma = (peakY - shoulderY) >= 24.0

            var wSum = 0.0
            var sSum = 0.0
            val floorVal = if (useFullResLuma) {
                shoulderY + (peakY - shoulderY) * 0.25
            } else {
                max(maxSh.toDouble(), bestScore * 0.35)
            }
            for (q in -8..8) {
                val st = centerStep + q * 0.25
                if (st < 0.0 || st > steps.toDouble()) continue
                val frac = st * invSteps
                val fx = projNear[0] + segDx * frac + px * bestPerp
                val fy = projNear[1] + segDy * frac + py * bestPerp
                if (fx < 1.0 || fx >= uw.width - 2.0 || fy < 1.0 || fy >= uw.height - 2.0) continue
                val sc = if (useFullResLuma) sampleLumaBilinear(uw, fx, fy) else sampleLaserScoreFloat(uw, fx, fy, mode)
                val w = (sc - floorVal).coerceAtLeast(0.0)
                wSum += w
                sSum += w * st
            }
            if (wSum <= 1e-6) continue
            val subStep = sSum / wSum
            val uUw = projNear[0] + segDx * (subStep * invSteps) + px * bestPerp
            val vUw = projNear[1] + segDy * (subStep * invSteps) + py * bestPerp

            undistortPixel(uUw, vUw, uwCam, normUw)
            // Rotate UW ray into Wide frame
            val rUwX = tWideFromUwEff[0] * normUw[0] + tWideFromUwEff[1] * normUw[1] + tWideFromUwEff[2]
            val rUwY = tWideFromUwEff[4] * normUw[0] + tWideFromUwEff[5] * normUw[1] + tWideFromUwEff[6]
            val rUwZ = tWideFromUwEff[8] * normUw[0] + tWideFromUwEff[9] * normUw[1] + tWideFromUwEff[10]

            val missM = triangulateTwoRays(
                dxW, dyW, dzW,
                cUwX, cUwY, cUwZ,
                rUwX, rUwY, rUwZ,
                triPt,
            )
            if (!missM.isFinite() || missM > MAX_RAY_MISS_M) continue
            val zm = triPt[2]
            if (!zm.isFinite() || zm < zMinM || zm > zMaxM) continue

            val xMm = (triPt[0] * 1000.0).toFloat()
            val yMm = (triPt[1] * 1000.0).toFloat()
            val zMm = (zm * 1000.0).toFloat()
            out[outN * 3] = xMm
            out[outN * 3 + 1] = yMm
            out[outN * 3 + 2] = zMm
            outN++

            // Optional cross-check against plane-triangulated LASER_CAM.
            if (planeDeltas != null && planeLaserCamMm != null) {
                val planeZ = findNearestPlaneZ(uW, vW, wideCam, planeLaserCamMm, planeLaserCount, i)
                if (planeZ.isFinite() && planeZ in zMinMm..zMaxMm) {
                    planeDeltas[deltaN++] = (zm * 1000.0) - planeZ
                }
            }
        }
        }

        val trimmed = if (outN * 3 == out.size) out else out.copyOf(outN * 3)
        var medDelta = Double.NaN
        var madDelta = Double.NaN
        if (planeDeltas != null && deltaN >= 5) {
            val sub = planeDeltas.copyOf(deltaN).also { it.sort() }
            medDelta = sub[deltaN / 2]
            val absDev = DoubleArray(deltaN) { abs(sub[it] - medDelta) }.also { it.sort() }
            madDelta = absDev[deltaN / 2]
        }
        return Result(
            pointsWideMm = trimmed,
            pointCount = outN,
            attemptedCount = wideCount,
            planeDeltaMedianMm = medDelta,
            planeDeltaMadMm = madDelta,
            planeComparedCount = deltaN,
            syncGapMs = syncGapMs,
        )
    }

    /**
     * Replaces or appends the `LASER_CAM` layer inside [r] with [pointsWideMm] (`[x0,y0,z0,...]`, mm),
     * growing `r.data` if needed so calibration-free stereo laser flows seamlessly through the range
     * gate, 3D live preview, `TrackerRecorder`, and Laser-Only PLY/STL export.
     */
    fun injectLaserCamIntoResult(r: FrameResult, pointsWideMm: FloatArray, count: Int) {
        if (count <= 0 || pointsWideMm.size < count * 3) return
        // First strip any existing LASER_CAM layer in place.
        var read = FrameResult.H.LEN
        var write = FrameResult.H.LEN
        while (read + 3 <= r.length) {
            val kind = r.data[read].toInt()
            val stride = r.data[read + 1].toInt()
            val cnt = r.data[read + 2].toInt()
            val total = 3 + stride * cnt
            if (kind != FrameResult.Layer.LASER_CAM) {
                if (write != read) System.arraycopy(r.data, read, r.data, write, total)
                write += total
            }
            read += total
        }
        val needed = write + 3 + count * 3
        if (r.data.size < needed) {
            r.data = r.data.copyOf(max(needed, r.data.size * 2))
        }
        r.data[write++] = FrameResult.Layer.LASER_CAM.toFloat()
        r.data[write++] = 3f
        r.data[write++] = count.toFloat()
        System.arraycopy(pointsWideMm, 0, r.data, write, count * 3)
        write += count * 3
        r.length = write
        if (r.data.size >= FrameResult.H.LEN) {
            r.data[FrameResult.H.LASER_STATE] = 2f
            r.data[FrameResult.H.LASER_POINTS] = count.toFloat()
        }
    }

    /**
     * Replaces the `LASER_CAM` layer inside [r] with [pointsWideMm] (`count` points), or cleanly
     * strips `LASER_CAM` when `count == 0` (e.g. after stereo foreground/ghost masking removes
     * all background laser hits).
     */
    fun replaceLaserCamInResult(r: FrameResult, pointsWideMm: FloatArray, count: Int) {
        if (count > 0 && pointsWideMm.size >= count * 3) {
            injectLaserCamIntoResult(r, pointsWideMm, count)
            return
        }
        var read = FrameResult.H.LEN
        var write = FrameResult.H.LEN
        while (read + 3 <= r.length) {
            val kind = r.data[read].toInt()
            val stride = r.data[read + 1].toInt()
            val cnt = r.data[read + 2].toInt()
            val total = 3 + stride * cnt
            if (kind != FrameResult.Layer.LASER_CAM) {
                if (write != read) System.arraycopy(r.data, read, r.data, write, total)
                write += total
            }
            read += total
        }
        r.length = write
        if (r.data.size >= FrameResult.H.LEN) {
            r.data[FrameResult.H.LASER_POINTS] = 0f
        }
    }

    /**
     * Adjusts `T_uw<-wide` for a timestamp skew `dtSec = t_uw - t_wide` under rigid-body twist
     * `(omegaWide [rad/s], velWide [m/s])`:
     *   `P_wide(t_uw) = exp([-omega * dt]_x) * (P_wide(t_w) - vel * dt)`
     *   `P_uw(t_uw)   = (R_uw_wide * dR^T) * P_wide(t_w) + (t_uw_wide - R_uw_wide * dR^T * vel * dt)`
     */
    internal fun compensateSyncTransform(
        tUwFromWide: DoubleArray,
        dtSec: Double,
        omegaWide: DoubleArray?,
        velWide: DoubleArray?,
    ): DoubleArray {
        if (!dtSec.isFinite() || abs(dtSec) < 1e-5 || abs(dtSec) > 0.05 ||
            omegaWide == null || velWide == null || omegaWide.size < 3 || velWide.size < 3
        ) {
            return tUwFromWide
        }
        if (!omegaWide.all(Double::isFinite) || !velWide.all(Double::isFinite)) return tUwFromWide
        val rx = -omegaWide[0] * dtSec
        val ry = -omegaWide[1] * dtSec
        val rz = -omegaWide[2] * dtSec
        val drT = rodrigues(rx, ry, rz)
        val rUwW = doubleArrayOf(
            tUwFromWide[0], tUwFromWide[1], tUwFromWide[2],
            tUwFromWide[4], tUwFromWide[5], tUwFromWide[6],
            tUwFromWide[8], tUwFromWide[9], tUwFromWide[10],
        )
        val rEff = StereoCameraRig.mul3(rUwW, drT)
        val shift = doubleArrayOf(velWide[0] * dtSec, velWide[1] * dtSec, velWide[2] * dtSec)
        val rShift = StereoCameraRig.mulVec3(rEff, shift)
        val tEff = doubleArrayOf(
            tUwFromWide[3] - rShift[0],
            tUwFromWide[7] - rShift[1],
            tUwFromWide[11] - rShift[2],
        )
        return StereoCameraRig.buildSe3(rEff, tEff)
    }

    /**
     * Two-ray closest-midpoint triangulation in Wide frame (metres):
     *   Ray 1: `s * d1` (origin `[0, 0, 0]`)
     *   Ray 2: `c2 + t * d2`
     * Writes midpoint to [outXyz] and returns closest distance between the two rays (metres),
     * or `Double.NaN` if degenerate / behind either camera.
     */
    internal fun triangulateTwoRays(
        d1x: Double, d1y: Double, d1z: Double,
        c2x: Double, c2y: Double, c2z: Double,
        d2x: Double, d2y: Double, d2z: Double,
        outXyz: DoubleArray,
    ): Double {
        val a = d1x * d1x + d1y * d1y + d1z * d1z
        val b = d1x * d2x + d1y * d2y + d1z * d2z
        val c = d2x * d2x + d2y * d2y + d2z * d2z
        val d = d1x * c2x + d1y * c2y + d1z * c2z
        val e = d2x * c2x + d2y * c2y + d2z * c2z
        val denom = a * c - b * b
        if (!denom.isFinite() || abs(denom) < 1e-12) return Double.NaN
        val s = (c * d - b * e) / denom
        val t = (b * d - a * e) / denom
        if (!s.isFinite() || !t.isFinite() || s <= 0.0 || t <= 0.0) return Double.NaN
        val p1x = s * d1x; val p1y = s * d1y; val p1z = s * d1z
        val p2x = c2x + t * d2x; val p2y = c2y + t * d2y; val p2z = c2z + t * d2z
        outXyz[0] = 0.5 * (p1x + p2x)
        outXyz[1] = 0.5 * (p1y + p2y)
        outXyz[2] = 0.5 * (p1z + p2z)
        val ex = p1x - p2x; val ey = p1y - p2y; val ez = p1z - p2z
        return sqrt(ex * ex + ey * ey + ez * ez)
    }

    /** Iterative Brown-Conrady undistortion: pixel `(u, v)` -> normalized undistorted `(x, y)`. */
    internal fun undistortPixel(u: Double, v: Double, cam: CameraModel, outXy: DoubleArray) {
        val xd = (u - cam.cx) / cam.fx
        val yd = (v - cam.cy) / cam.fy
        val k1 = cam.dist.getOrElse(0) { 0.0 }
        val k2 = cam.dist.getOrElse(1) { 0.0 }
        val p1 = cam.dist.getOrElse(2) { 0.0 }
        val p2 = cam.dist.getOrElse(3) { 0.0 }
        val k3 = cam.dist.getOrElse(4) { 0.0 }
        if (abs(k1) < 1e-8 && abs(k2) < 1e-8 && abs(p1) < 1e-8 && abs(p2) < 1e-8 && abs(k3) < 1e-8) {
            outXy[0] = xd; outXy[1] = yd
            return
        }
        var x = xd
        var y = yd
        for (iter in 0 until 5) {
            val r2 = x * x + y * y
            val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            val dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            val dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            if (abs(radial) < 1e-6) break
            x = (xd - dx) / radial
            y = (yd - dy) / radial
        }
        outXy[0] = x
        outXy[1] = y
    }

    /** Projects Wide ray `(dxW, dyW, 1) * zM` into distorted Ultrawide pixel `(u, v)`. */
    internal fun projectWideRayPointToUw(
        dxW: Double,
        dyW: Double,
        zM: Double,
        tUwFromWide: DoubleArray,
        uwCam: CameraModel,
        outUv: DoubleArray,
    ): Boolean {
        val px = dxW * zM
        val py = dyW * zM
        val pz = zM
        val ux = tUwFromWide[0] * px + tUwFromWide[1] * py + tUwFromWide[2] * pz + tUwFromWide[3]
        val uy = tUwFromWide[4] * px + tUwFromWide[5] * py + tUwFromWide[6] * pz + tUwFromWide[7]
        val uz = tUwFromWide[8] * px + tUwFromWide[9] * py + tUwFromWide[10] * pz + tUwFromWide[11]
        if (!uz.isFinite() || uz <= 0.02) return false
        val x = ux / uz
        val y = uy / uz
        val r2 = x * x + y * y
        if (r2 > 9.0) return false
        val k1 = uwCam.dist.getOrElse(0) { 0.0 }
        val k2 = uwCam.dist.getOrElse(1) { 0.0 }
        val p1 = uwCam.dist.getOrElse(2) { 0.0 }
        val p2 = uwCam.dist.getOrElse(3) { 0.0 }
        val k3 = uwCam.dist.getOrElse(4) { 0.0 }
        val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        val xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        val yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        val u = uwCam.fx * xd + uwCam.cx
        val v = uwCam.fy * yd + uwCam.cy
        if (!u.isFinite() || !v.isFinite()) return false
        outUv[0] = u
        outUv[1] = v
        return true
    }

    private fun findNearestPlaneZ(
        uW: Double, vW: Double, wideCam: CameraModel,
        planeCamMm: FloatArray, planeCount: Int, hintIdx: Int,
    ): Double {
        if (hintIdx in 0 until planeCount) {
            val z = planeCamMm[hintIdx * 3 + 2].toDouble()
            if (z > 10.0) {
                val pu = wideCam.fx * (planeCamMm[hintIdx * 3] / z) + wideCam.cx
                val pv = wideCam.fy * (planeCamMm[hintIdx * 3 + 1] / z) + wideCam.cy
                val dx = pu - uW; val dy = pv - vW
                if (dx * dx + dy * dy <= 9.0) return z
            }
        }
        var bestD2 = 16.0
        var bestZ = Double.NaN
        for (j in 0 until planeCount) {
            val z = planeCamMm[j * 3 + 2].toDouble()
            if (z <= 10.0) continue
            val pu = wideCam.fx * (planeCamMm[j * 3] / z) + wideCam.cx
            val pv = wideCam.fy * (planeCamMm[j * 3 + 1] / z) + wideCam.cy
            val dx = pu - uW; val dy = pv - vW
            val d2 = dx * dx + dy * dy
            if (d2 < bestD2) {
                bestD2 = d2
                bestZ = z
            }
        }
        return bestZ
    }

    private fun rodrigues(rx: Double, ry: Double, rz: Double): DoubleArray {
        val theta = sqrt(rx * rx + ry * ry + rz * rz)
        if (theta < 1e-9) {
            return doubleArrayOf(
                1.0, -rz, ry,
                rz, 1.0, -rx,
                -ry, rx, 1.0,
            )
        }
        val kx = rx / theta; val ky = ry / theta; val kz = rz / theta
        val c = cos(theta); val s = sin(theta); val c1 = 1.0 - c
        return doubleArrayOf(
            c + kx * kx * c1, kx * ky * c1 - kz * s, kx * kz * c1 + ky * s,
            ky * kx * c1 + kz * s, c + ky * ky * c1, ky * kz * c1 - kx * s,
            kz * kx * c1 - ky * s, kz * ky * c1 + kx * s, c + kz * kz * c1,
        )
    }

    private fun sampleAtDist(uw: UwYuvFrame, fx: Double, fy: Double, mode: Int): Int {
        if (fx < 1.0 || fx >= uw.width - 2.0 || fy < 1.0 || fy >= uw.height - 2.0) return 0
        return sampleLaserScoreBilinear(uw, fx, fy, mode)
    }

    private fun sampleLumaBilinear(uw: UwYuvFrame, fx: Double, fy: Double): Double {
        if (fx < 0.0 || fx >= uw.width - 1.0 || fy < 0.0 || fy >= uw.height - 1.0) return 0.0
        val x0 = fx.toInt().coerceIn(0, uw.width - 2)
        val y0 = fy.toInt().coerceIn(0, uw.height - 2)
        val wx = (fx - x0).coerceIn(0.0, 1.0)
        val wy = (fy - y0).coerceIn(0.0, 1.0)
        val row0 = y0 * uw.yStride
        val row1 = row0 + uw.yStride
        if (row1 + x0 + 1 >= uw.y.size) return 0.0
        val y00 = uw.y[row0 + x0].toInt() and 0xff
        val y10 = uw.y[row0 + x0 + 1].toInt() and 0xff
        val y01 = uw.y[row1 + x0].toInt() and 0xff
        val y11 = uw.y[row1 + x0 + 1].toInt() and 0xff
        return (y00 * (1.0 - wx) + y10 * wx) * (1.0 - wy) +
            (y01 * (1.0 - wx) + y11 * wx) * wy
    }

    private fun sampleLaserScoreBilinear(uw: UwYuvFrame, fx: Double, fy: Double, mode: Int): Int =
        sampleLaserScoreFloat(uw, fx, fy, mode).roundToInt().coerceIn(0, 255)

    /**
     * Exact sub-pixel bilinear YUV 4:2:0 floating-point laser score with zero chroma phase bias:
     * luma sample `(x, y)` sits at `(x, y)`, while 4:2:0 chroma sample `(cx, cy)` sits at
     * `(2*cx + 0.5, 2*cy + 0.5)`. Keeps unclamped floating-point chroma response so bright
     * peaks do not flat-top before sub-pixel centroiding.
     */
    private fun sampleLaserScoreFloat(uw: UwYuvFrame, fx: Double, fy: Double, mode: Int): Double {
        val x0 = fx.toInt().coerceIn(0, uw.width - 2)
        val y0 = fy.toInt().coerceIn(0, uw.height - 2)
        val wx = (fx - x0).coerceIn(0.0, 1.0)
        val wy = (fy - y0).coerceIn(0.0, 1.0)
        val row0 = y0 * uw.yStride
        val row1 = row0 + uw.yStride
        if (row1 + x0 + 1 >= uw.y.size) return 0.0
        val y00 = uw.y[row0 + x0].toInt() and 0xff
        val y10 = uw.y[row0 + x0 + 1].toInt() and 0xff
        val y01 = uw.y[row1 + x0].toInt() and 0xff
        val y11 = uw.y[row1 + x0 + 1].toInt() and 0xff
        val yv = ((y00 * (1.0 - wx) + y10 * wx) * (1.0 - wy) +
            (y01 * (1.0 - wx) + y11 * wx) * wy)

        val uvW = uw.width ushr 1
        val uvH = uw.height ushr 1
        val cxf = ((fx - 0.5) * 0.5).coerceIn(0.0, (uvW - 1).toDouble())
        val cyf = ((fy - 0.5) * 0.5).coerceIn(0.0, (uvH - 1).toDouble())
        val cx0 = cxf.toInt().coerceIn(0, (uvW - 2).coerceAtLeast(0))
        val cy0 = cyf.toInt().coerceIn(0, (uvH - 2).coerceAtLeast(0))
        val cx1 = (cx0 + 1).coerceAtMost(uvW - 1)
        val cy1 = (cy0 + 1).coerceAtMost(uvH - 1)
        val wcx = (cxf - cx0).coerceIn(0.0, 1.0)
        val wcy = (cyf - cy0).coerceIn(0.0, 1.0)

        val i00 = cy0 * uw.uvStride + cx0 * uw.uvPixelStride
        val i10 = cy0 * uw.uvStride + cx1 * uw.uvPixelStride
        val i01 = cy1 * uw.uvStride + cx0 * uw.uvPixelStride
        val i11 = cy1 * uw.uvStride + cx1 * uw.uvPixelStride
        if (i11 >= uw.u.size || i11 >= uw.v.size) return 0.0

        val uVal = (((uw.u[i00].toInt() and 0xff) * (1.0 - wcx) + (uw.u[i10].toInt() and 0xff) * wcx) * (1.0 - wcy) +
            ((uw.u[i01].toInt() and 0xff) * (1.0 - wcx) + (uw.u[i11].toInt() and 0xff) * wcx) * wcy)
        val vVal = (((uw.v[i00].toInt() and 0xff) * (1.0 - wcx) + (uw.v[i10].toInt() and 0xff) * wcx) * (1.0 - wcy) +
            ((uw.v[i01].toInt() and 0xff) * (1.0 - wcx) + (uw.v[i11].toInt() and 0xff) * wcx) * wcy)
        val cb = uVal - 128.0
        val cr = vVal - 128.0
        val r = (yv + 1.402 * cr).coerceAtLeast(0.0)
        val g = (yv - 0.344136 * cb - 0.714136 * cr).coerceAtLeast(0.0)
        val b = (yv + 1.772 * cb).coerceAtLeast(0.0)

        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        val chromaScore = when (mode) {
            MODE_GREEN -> {
                if (g == mx && c > 0.0 && 510.0 * c >= 100.0 * mx) c else 0.0
            }
            MODE_AUTO -> {
                if ((r == mx || g == mx) && c > 0.0 && 510.0 * c >= 100.0 * mx) c else 0.0
            }
            else -> {
                if (r == mx && c > 0.0 && 510.0 * c >= 100.0 * mx && (g < b || 60.0 * (g - b) < 35.0 * c)) c else 0.0
            }
        }
        val whiteCoreBoost = if (yv >= 215.0) {
            val bias = when (mode) {
                MODE_GREEN -> (g - max(r, b)).coerceAtLeast(0.0)
                MODE_AUTO -> max(r - min(g, b), g - min(r, b)).coerceAtLeast(0.0)
                else -> (r - min(g, b)).coerceAtLeast(0.0)
            }
            if (bias >= 8.0 || yv >= 242.0) (yv - 160.0).coerceAtLeast(0.0) else 0.0
        } else 0.0
        return max(chromaScore, whiteCoreBoost)
    }

    private const val MODE_RED = 0
    private const val MODE_GREEN = 1
    private const val MODE_AUTO = 2

    private const val DEFAULT_Z_MIN_MM = 100.0
    private const val DEFAULT_Z_MAX_MM = 1500.0
    private const val MAX_RAY_MISS_M = 0.004 // 4 mm max ray-skew tolerance
    private const val MIN_UW_PEAK_SCORE = 28
    private const val MIN_UW_CONTRAST = 16
    private const val MAX_SHOULDER_RATIO = 0.78f
}
