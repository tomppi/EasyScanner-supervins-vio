package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.ceil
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

    data class UwPlaneGateResult(
        /** True when the gate ran and applied (false if bypassed by safety fuse or missing inputs). */
        val applied: Boolean,
        /** Number of Wide points kept after gating. */
        val keptCount: Int,
        /** Number of Wide points dropped as off-plane reflections. */
        val droppedCount: Int,
        /** Total Wide input points evaluated. */
        val totalCount: Int,
        /** Number of in-UW-FOV points directly confirmed on the laser plane. */
        val confirmedCount: Int,
        /** Number of points whose laser-plane projection fell inside UW's FOV. */
        val inFovCount: Int,
        /** Number of points kept safely because projection fell outside UW's FOV. */
        val outOfFovCount: Int,
        /** Non-empty diagnostic reason when bypassed. */
        val bypassReason: String = "",
    ) {
        fun compact(ms: Double): String = if (applied) {
            "uwGate=%d/%d(-%d,ok=%d/%d,%.2fms)".format(
                java.util.Locale.US, keptCount, totalCount, droppedCount, confirmedCount, inFovCount, ms,
            )
        } else {
            "uwGate=bypass(%s)".format(java.util.Locale.US, bypassReason)
        }
    }

    /**
     * Live `< 0.3 ms` Ultrawide laser-plane epipolar reflection gate.
     *
     * Given Wide laser detections (`LASER_RAW`) in [result] and a locked rigid laser plane
     * `planeNx*X + planeNy*Y + planeNz*Z = planeDMm` (Wide camera frame, mm), intersects each
     * Wide ray with the laser plane and projects a tight depth bracket `[Z_plane - dZ, Z_plane + dZ]`
     * into the synced Ultrawide frame [uw]. Real surface points on the physical laser sheet project
     * directly onto the Ultrawide laser stripe, while off-plane glossy mirror reflections and
     * secondary corner bounces project 10–35 px away into background and are stripped in-place from
     * `LASER_RAW`, `LASER_IN`, `LASER_OUT`, `LASER_FIT`, and `LASER_CAM`.
     *
     * Runs directly on JVM `uw.y/u/v` arrays with zero 4 MB JNI copies and zero per-point allocations.
     */
    fun gateReflectionsOnUwPlane(
        result: FrameResult,
        wideCam: CameraModel,
        uw: UwYuvFrame,
        uwCam: CameraModel,
        tUwFromWide: DoubleArray,
        planeNx: Double,
        planeNy: Double,
        planeNz: Double,
        planeDMm: Double,
        laserColor: String,
        dtSec: Double = 0.0,
        omegaWide: DoubleArray? = null,
        velWide: DoubleArray? = null,
        wideSkewSec: Double = 0.0,
        uwSkewSec: Double = 0.0,
        dist: DoubleArray? = wideCam.dist,
    ): UwPlaneGateResult {
        var rawOffset = -1
        var rawCount = 0
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
            }
        }
        if (rawOffset < 0 || rawCount < MIN_GATE_PASS_POINTS) {
            return UwPlaneGateResult(false, rawCount, 0, rawCount, 0, 0, 0, "few_raw")
        }
        if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0 || uwCam.fx <= 10.0 || uwCam.fy <= 10.0 ||
            uw.width < 32 || uw.height < 32 || !planeDMm.isFinite() || abs(planeDMm) < 15.0 ||
            !planeNx.isFinite() || !planeNy.isFinite() || !planeNz.isFinite()
        ) {
            return UwPlaneGateResult(false, rawCount, 0, rawCount, 0, 0, 0, "bad_model")
        }
        if (!dtSec.isFinite() || abs(dtSec) > 0.05) {
            return UwPlaneGateResult(false, rawCount, 0, rawCount, 0, 0, 0, "stale_uw")
        }

        val tUwFromWideEff = compensateSyncTransform(tUwFromWide, dtSec, omegaWide, velWide)
        val hasDiffRs = wideSkewSec.isFinite() && uwSkewSec.isFinite() &&
            (abs(wideSkewSec) >= 1e-4 || abs(uwSkewSec) >= 1e-4) &&
            abs(wideSkewSec) <= 0.05 && abs(uwSkewSec) <= 0.05 &&
            omegaWide != null && velWide != null &&
            omegaWide.size >= 3 && velWide.size >= 3 &&
            omegaWide.all(Double::isFinite) && velWide.all(Double::isFinite) &&
            (
                omegaWide[0] * omegaWide[0] + omegaWide[1] * omegaWide[1] + omegaWide[2] * omegaWide[2] > 1e-8 ||
                    velWide[0] * velWide[0] + velWide[1] * velWide[1] + velWide[2] * velWide[2] > 1e-8
                ) &&
            wideCam.height > 1 && uw.height > 1

        val mode = when (laserColor.lowercase()) {
            "green" -> MODE_GREEN
            "auto" -> MODE_AUTO
            else -> MODE_RED
        }

        val uwScale = (uw.width / 960.0).coerceIn(1.0, 2.0)
        val fovMargin = 4.0 * uwScale
        val minHalfPx = 1.8 * uwScale
        val maxHalfPx = 4.5 * uwScale
        val edgeProbe1 = max(2.0, 2.0 * uwScale)
        val edgeProbe2 = max(4.0, 4.0 * uwScale)
        val perpRad = (2.0 * uwScale).roundToInt().coerceIn(2, 4)
        val perpStep = if (perpRad >= 4) 2 else 1
        val shOff1 = max(4, (5.5 * uwScale).roundToInt())
        val shOff2 = max(8, (11.0 * uwScale).roundToInt())
        val perpOrder = if (perpRad >= 4) {
            intArrayOf(0, -perpStep, perpStep, -2 * perpStep, 2 * perpStep)
        } else if (perpRad == 3) {
            intArrayOf(0, -1, 1, -2, 2, -3, 3)
        } else {
            intArrayOf(0, -1, 1, -2, 2)
        }

        val status = ByteArray(rawCount)
        val normW = DoubleArray(2)
        val pMid = DoubleArray(2)
        val pNear = DoubleArray(2)
        val pFar = DoubleArray(2)
        val sample3 = IntArray(3)
        val data = result.data

        var inFovCount = 0
        var confirmedCount = 0
        var outOfFovCount = 0

        fun confirmAlongEpipolarAtPerp(
            uMid: Double,
            vMid: Double,
            tx: Double,
            ty: Double,
            px: Double,
            py: Double,
            halfSteps: Int,
            sStep: Double,
            po: Int,
        ): Boolean {
            val baseU = uMid + px * po
            val baseV = vMid + py * po
            var bestScore = 0
            var bestChroma = 0
            var bestY = 0
            var bestS = 0
            var bestU = baseU
            var bestV = baseV
            for (s in -halfSteps..halfSteps) {
                val off = s * sStep
                val su = baseU + tx * off
                val sv = baseV + ty * off
                sampleUwPlaneLaser(uw, (su + 0.5).toInt(), (sv + 0.5).toInt(), mode, sample3)
                val sc = sample3[0]
                if (sc > bestScore || (sc == bestScore && sc > 0 && abs(s) < abs(bestS))) {
                    bestScore = sc
                    bestChroma = sample3[1]
                    bestY = sample3[2]
                    bestS = s
                    bestU = su
                    bestV = sv
                }
            }
            if (bestScore < MIN_UW_GATE_SCORE) return false

            // Edge-pinned peak guard: if the bracket's maximum sits right on the near/far edge
            // (`±halfSteps`), verify the true UW ridge center is not actually outside the laser-plane
            // depth bracket (prevents the bloom halo tail of an off-plane reflection 6–12 px away
            // from brushing the bracket edge and falsely confirming).
            if (bestS == -halfSteps || bestS == halfSteps) {
                val dir = if (bestS > 0) 1.0 else -1.0
                sampleUwPlaneLaser(uw, (bestU + dir * tx * edgeProbe1 + 0.5).toInt(), (bestV + dir * ty * edgeProbe1 + 0.5).toInt(), mode, sample3)
                val out1Sc = sample3[0]; val out1Y = sample3[2]
                sampleUwPlaneLaser(uw, (bestU + dir * tx * edgeProbe2 + 0.5).toInt(), (bestV + dir * ty * edgeProbe2 + 0.5).toInt(), mode, sample3)
                val out2Sc = sample3[0]; val out2Y = sample3[2]
                if (out1Sc > bestScore + 4 || out2Sc > bestScore + 4 ||
                    (out1Sc >= bestScore - 2 && out1Y > bestY + 8) ||
                    (out2Sc >= bestScore - 2 && out2Y > bestY + 8)
                ) {
                    return false
                }
                if (out1Sc >= bestScore - 4) {
                    sampleUwPlaneLaser(uw, (bestU - dir * tx * edgeProbe1 + 0.5).toInt(), (bestV - dir * ty * edgeProbe1 + 0.5).toInt(), mode, sample3)
                    if (sample3[0] < bestScore - 16) return false
                }
            }

            sampleUwPlaneLaser(uw, (bestU - tx * shOff1 + 0.5).toInt(), (bestV - ty * shOff1 + 0.5).toInt(), mode, sample3)
            val scL1 = sample3[0]; val chL1 = sample3[1]; val yL1 = sample3[2]
            sampleUwPlaneLaser(uw, (bestU - tx * shOff2 + 0.5).toInt(), (bestV - ty * shOff2 + 0.5).toInt(), mode, sample3)
            val scL2 = sample3[0]; val chL2 = sample3[1]; val yL2 = sample3[2]
            sampleUwPlaneLaser(uw, (bestU + tx * shOff1 + 0.5).toInt(), (bestV + ty * shOff1 + 0.5).toInt(), mode, sample3)
            val scR1 = sample3[0]; val chR1 = sample3[1]; val yR1 = sample3[2]
            sampleUwPlaneLaser(uw, (bestU + tx * shOff2 + 0.5).toInt(), (bestV + ty * shOff2 + 0.5).toInt(), mode, sample3)
            val scR2 = sample3[0]; val chR2 = sample3[1]; val yR2 = sample3[2]

            val maxSh = max(min(scL1, scL2), min(scR1, scR2))
            val maxShChroma = max(min(chL1, chL2), min(chR1, chR2))
            val maxShY = max(min(yL1, yL2), min(yR1, yR2))

            // Clipped white-core guard: if the peak pixel itself has low chroma (saturated white),
            // require both a sharp luma spike AND a real laser-chroma halo within ±shOff1 so flat
            // white walls / specular lamps can never confirm a reflection.
            if (bestChroma < 18) {
                if (bestY - maxShY < 28) return false
                var hasHalo = false
                for (d in 1..shOff1) {
                    sampleUwPlaneLaser(uw, (bestU - tx * d + 0.5).toInt(), (bestV - ty * d + 0.5).toInt(), mode, sample3)
                    if (sample3[1] >= 18) { hasHalo = true; break }
                    sampleUwPlaneLaser(uw, (bestU + tx * d + 0.5).toInt(), (bestV + ty * d + 0.5).toInt(), mode, sample3)
                    if (sample3[1] >= 18) { hasHalo = true; break }
                }
                if (!hasHalo) return false
            }

            // Pure chroma contrast: lets a real green/red laser stripe sitting immediately beside a
            // bright white background (zero chroma, high Y) confirm cleanly while still rejecting
            // flat same-color patches (where maxShChroma == bestChroma).
            if (bestChroma >= MIN_UW_GATE_SCORE &&
                bestChroma - maxShChroma >= MIN_UW_GATE_CONTRAST &&
                maxShChroma <= (bestChroma * 0.80f).toInt()
            ) {
                return true
            }
            if (bestScore - maxSh >= MIN_UW_GATE_CONTRAST && maxSh <= (bestScore * 0.80f).toInt()) {
                return true
            }
            return bestY >= 185 && (bestY - maxShY) >= 24
        }

        for (i in 0 until rawCount) {
            val uW = data[rawOffset + i * 2].toDouble()
            val vW = data[rawOffset + i * 2 + 1].toDouble()
            if (!uW.isFinite() || !vW.isFinite()) {
                status[i] = GATE_UNCONFIRMED
                inFovCount++
                continue
            }
            undistortPixel(uW, vW, wideCam, normW)
            val dxW = normW[0]
            val dyW = normW[1]
            val denom = planeNx * dxW + planeNy * dyW + planeNz
            if (!denom.isFinite() || abs(denom) <= 0.025) {
                status[i] = GATE_UNCONFIRMED
                inFovCount++
                continue
            }
            val zMm = planeDMm / denom
            if (!zMm.isFinite() || zMm < 60.0 || zMm > 1600.0) {
                status[i] = GATE_UNCONFIRMED
                inFovCount++
                continue
            }
            val zM = zMm * 0.001

            var tUse = tUwFromWideEff
            if (!projectWideRayPointToUw(dxW, dyW, zM, tUse, uwCam, pMid)) {
                status[i] = GATE_OUT_OF_FOV
                outOfFovCount++
                continue
            }
            if (hasDiffRs) {
                val vUw0 = pMid[1].coerceIn(0.0, (uw.height - 1).toDouble())
                val dtRow = (vUw0 / uw.height.toDouble() - 0.5) * uwSkewSec -
                    (vW / wideCam.height.toDouble() - 0.5) * wideSkewSec
                if (abs(dtRow) > 1e-5) {
                    tUse = compensateSyncTransform(tUwFromWideEff, dtRow, omegaWide, velWide)
                    if (!projectWideRayPointToUw(dxW, dyW, zM, tUse, uwCam, pMid)) {
                        status[i] = GATE_OUT_OF_FOV
                        outOfFovCount++
                        continue
                    }
                }
            }

            val uMid = pMid[0]
            val vMid = pMid[1]
            if (uMid < fovMargin || uMid >= uw.width - 1.0 - fovMargin ||
                vMid < fovMargin || vMid >= uw.height - 1.0 - fovMargin
            ) {
                status[i] = GATE_OUT_OF_FOV
                outOfFovCount++
                continue
            }
            inFovCount++

            val dzM = max(0.014, 0.045 * zM)
            val zNear = max(0.05, zM - dzM)
            val zFar = zM + dzM
            val tx: Double
            val ty: Double
            val halfLen: Double
            if (projectWideRayPointToUw(dxW, dyW, zNear, tUse, uwCam, pNear) &&
                projectWideRayPointToUw(dxW, dyW, zFar, tUse, uwCam, pFar)
            ) {
                val du = pFar[0] - pNear[0]
                val dv = pFar[1] - pNear[1]
                val segLen = sqrt(du * du + dv * dv)
                if (segLen.isFinite() && segLen > 1e-4) {
                    tx = du / segLen
                    ty = dv / segLen
                    halfLen = (0.5 * segLen).coerceIn(minHalfPx, maxHalfPx)
                } else {
                    tx = 1.0; ty = 0.0; halfLen = minHalfPx
                }
            } else {
                tx = 1.0; ty = 0.0; halfLen = minHalfPx
            }
            val px = -ty
            val py = tx
            val halfSteps = ceil(halfLen).toInt().coerceIn(2, 12)
            val sStep = halfLen / halfSteps.toDouble()

            var ok = false
            for (po in perpOrder) {
                if (confirmAlongEpipolarAtPerp(uMid, vMid, tx, ty, px, py, halfSteps, sStep, po)) {
                    ok = true
                    break
                }
            }
            if (ok) {
                status[i] = GATE_CONFIRMED
                confirmedCount++
            } else {
                status[i] = GATE_UNCONFIRMED
            }
        }

        // Frame-level safety fuse: if UW is occluded, stale, or stereo/plane calibration is off,
        // confirmation plunges; bypass cleanly rather than wiping out a real scan.
        if (inFovCount < MIN_GATE_PASS_POINTS) {
            return UwPlaneGateResult(false, rawCount, 0, rawCount, confirmedCount, inFovCount, outOfFovCount, "few_infov")
        }
        if (confirmedCount < MIN_GATE_PASS_POINTS || (inFovCount >= 40 && confirmedCount * 10 < inFovCount)) {
            return UwPlaneGateResult(
                false, rawCount, 0, rawCount, confirmedCount, inFovCount, outOfFovCount,
                "low_ok_${confirmedCount}/${inFovCount}",
            )
        }

        // Segment-aware continuity & baseline-occlusion protection.
        val wideScale = (max(wideCam.width, wideCam.height) / 960f).coerceAtLeast(0.6f)
        val maxSegGap2 = (16f * wideScale) * (16f * wideScale)
        val maxBridgePts = (10f * wideScale).roundToInt().coerceIn(6, 18)
        val maxEndBlurPts = (4f * wideScale).roundToInt().coerceIn(3, 6)
        val keep = BooleanArray(rawCount)

        var rStart = 0
        while (rStart < rawCount) {
            var rEnd = rStart + 1
            while (rEnd < rawCount) {
                val dx = data[rawOffset + rEnd * 2] - data[rawOffset + (rEnd - 1) * 2]
                val dy = data[rawOffset + rEnd * 2 + 1] - data[rawOffset + (rEnd - 1) * 2 + 1]
                if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > maxSegGap2) break
                rEnd++
            }
            var runInFov = 0
            var runConf = 0
            for (k in rStart until rEnd) {
                if (status[k] != GATE_OUT_OF_FOV) {
                    runInFov++
                    if (status[k] == GATE_CONFIRMED) runConf++
                }
            }
            // Detached off-plane reflection segment: < 25% confirmed -> drop whole segment.
            if (runInFov < 6 || runConf * 4 >= runInFov) {
                for (k in rStart until rEnd) {
                    if (status[k] != GATE_UNCONFIRMED) keep[k] = true
                }
                var k = rStart
                while (k < rEnd) {
                    if (status[k] != GATE_UNCONFIRMED) {
                        k++
                        continue
                    }
                    val gStart = k
                    while (k < rEnd && status[k] == GATE_UNCONFIRMED) k++
                    val gLen = k - gStart
                    val hasLeftOk = gStart > rStart
                    val hasRightOk = k < rEnd
                    if (hasLeftOk && hasRightOk) {
                        if (gLen <= maxBridgePts) {
                            for (j in gStart until k) keep[j] = true
                        }
                    } else if (hasLeftOk || hasRightOk) {
                        if (gLen <= maxEndBlurPts) {
                            for (j in gStart until k) keep[j] = true
                        }
                    }
                }
            }
            rStart = rEnd
        }

        var keptCount = 0
        for (b in keep) if (b) keptCount++
        if (keptCount < MIN_GATE_PASS_POINTS) {
            return UwPlaneGateResult(
                false, rawCount, 0, rawCount, confirmedCount, inFovCount, outOfFovCount, "few_kept",
            )
        }
        val dropped = rawCount - keptCount
        if (dropped > 0) {
            LaserStripeFilter.compactLaserLayers(result, rawOffset, rawCount, keep, keptCount, dist)
        }
        return UwPlaneGateResult(
            applied = true,
            keptCount = keptCount,
            droppedCount = dropped,
            totalCount = rawCount,
            confirmedCount = confirmedCount,
            inFovCount = inFovCount,
            outOfFovCount = outOfFovCount,
        )
    }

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
        wideSkewSec: Double = 0.0,
        uwSkewSec: Double = 0.0,
    ): Result {
        val syncGapMs = abs(dtSec) * 1000.0
        if (wideCount <= 0 || wideCam.fx <= 10.0 || uwCam.fx <= 10.0) {
            return Result(FloatArray(0), 0, wideCount, syncGapMs = syncGapMs)
        }

        val effZMinMm = if (zMinMm.isFinite()) zMinMm.coerceIn(50.0, 2500.0) else DEFAULT_Z_MIN_MM
        val effZMaxMm = if (zMaxMm.isFinite()) zMaxMm.coerceIn(effZMinMm + 20.0, 3000.0) else DEFAULT_Z_MAX_MM

        // Apply optional IMU twist compensation for APPROXIMATE sync gap dt = t_uw - t_wide.
        val tUwFromWideEff = compensateSyncTransform(tUwFromWide, dtSec, omegaWide, velWide)
        val tWideFromUwEff = StereoCameraRig.invertSe3(tUwFromWideEff)

        val hasDiffRs = wideSkewSec.isFinite() && uwSkewSec.isFinite() &&
            (abs(wideSkewSec) >= 1e-4 || abs(uwSkewSec) >= 1e-4) &&
            abs(wideSkewSec) <= 0.05 && abs(uwSkewSec) <= 0.05 &&
            omegaWide != null && velWide != null &&
            omegaWide.size >= 3 && velWide.size >= 3 &&
            omegaWide.all(Double::isFinite) && velWide.all(Double::isFinite) &&
            (
                omegaWide[0] * omegaWide[0] + omegaWide[1] * omegaWide[1] + omegaWide[2] * omegaWide[2] > 1e-8 ||
                    velWide[0] * velWide[0] + velWide[1] * velWide[1] + velWide[2] * velWide[2] > 1e-8
                ) &&
            wideCam.height > 1 && uw.height > 1

        val mode = when (laserColor.lowercase()) {
            "green" -> MODE_GREEN
            "auto" -> MODE_AUTO
            else -> MODE_RED
        }

        val out = FloatArray(wideCount * 3)
        var outN = 0
        val planeDeltas = if (planeLaserCamMm != null && planeLaserCount > 0) DoubleArray(wideCount) else null
        var deltaN = 0
        val zMinM = effZMinMm / 1000.0
        val zMaxM = effZMaxMm / 1000.0

        var usedNative = false
        if (hasNativeStereoLaser) {
            try {
                // Pack optional differential rolling-shutter parameters [wideSkewSec, uwSkewSec,
                // wx, wy, wz, vx, vy, vz] into tail indices [11..18] of wideCam11 (zero JNI sig change).
                val wideCamArr = if (hasDiffRs) {
                    doubleArrayOf(
                        wideCam.width.toDouble(), wideCam.height.toDouble(),
                        wideCam.fx, wideCam.fy, wideCam.cx, wideCam.cy,
                        wideCam.dist.getOrElse(0) { 0.0 }, wideCam.dist.getOrElse(1) { 0.0 },
                        wideCam.dist.getOrElse(2) { 0.0 }, wideCam.dist.getOrElse(3) { 0.0 },
                        wideCam.dist.getOrElse(4) { 0.0 },
                        wideSkewSec, uwSkewSec,
                        omegaWide[0], omegaWide[1], omegaWide[2],
                        velWide[0], velWide[1], velWide[2],
                    )
                } else {
                    doubleArrayOf(
                        wideCam.width.toDouble(), wideCam.height.toDouble(),
                        wideCam.fx, wideCam.fy, wideCam.cx, wideCam.cy,
                        wideCam.dist.getOrElse(0) { 0.0 }, wideCam.dist.getOrElse(1) { 0.0 },
                        wideCam.dist.getOrElse(2) { 0.0 }, wideCam.dist.getOrElse(3) { 0.0 },
                        wideCam.dist.getOrElse(4) { 0.0 },
                    )
                }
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
                    wideCamArr,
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
                        if (planeZ.isFinite() && planeZ in effZMinMm..effZMaxMm) {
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
            val projNear0 = DoubleArray(2)
            val projFar0 = DoubleArray(2)
            val locatedUw = DoubleArray(2)
            val triPt = DoubleArray(3)
            val outIdx = IntArray(wideCount)

            for (i in 0 until wideCount) {
                val uW = widePx[wideOffset + i * 2].toDouble()
                val vW = widePx[wideOffset + i * 2 + 1].toDouble()
                if (!uW.isFinite() || !vW.isFinite()) continue

                undistortPixel(uW, vW, wideCam, normW)
                val dxW = normW[0]
                val dyW = normW[1]
                val dzW = 1.0

                var tWideFromUwUse = tWideFromUwEff
                if (hasDiffRs) {
                    if (!projectWideRayPointToUw(dxW, dyW, zMinM, tUwFromWideEff, uwCam, projNear0)) continue
                    if (!projectWideRayPointToUw(dxW, dyW, zMaxM, tUwFromWideEff, uwCam, projFar0)) continue
                    val vUwInit = (0.5 * (projNear0[1] + projFar0[1])).coerceIn(0.0, (uw.height - 1).toDouble())
                    val dtRow0 = (vUwInit / uw.height.toDouble() - 0.5) * uwSkewSec -
                        (vW / wideCam.height.toDouble() - 0.5) * wideSkewSec
                    var tUwRow = compensateSyncTransform(tUwFromWideEff, dtRow0, omegaWide, velWide)
                    if (!locateUwLaserPeak(dxW, dyW, zMinM, zMaxM, tUwRow, uwCam, uw, mode, locatedUw)) continue
                    var dtRow = (locatedUw[1].coerceIn(0.0, (uw.height - 1).toDouble()) / uw.height.toDouble() - 0.5) * uwSkewSec -
                        (vW / wideCam.height.toDouble() - 0.5) * wideSkewSec
                    // 1-step refine around located v_uw when epipolar vertical span shifts row time.
                    if (abs(dtRow - dtRow0) > 1e-4) {
                        tUwRow = compensateSyncTransform(tUwFromWideEff, dtRow, omegaWide, velWide)
                        val refUw = DoubleArray(2)
                        if (locateUwLaserPeak(dxW, dyW, zMinM, zMaxM, tUwRow, uwCam, uw, mode, refUw)) {
                            locatedUw[0] = refUw[0]
                            locatedUw[1] = refUw[1]
                            dtRow = (locatedUw[1].coerceIn(0.0, (uw.height - 1).toDouble()) / uw.height.toDouble() - 0.5) * uwSkewSec -
                                (vW / wideCam.height.toDouble() - 0.5) * wideSkewSec
                            tUwRow = compensateSyncTransform(tUwFromWideEff, dtRow, omegaWide, velWide)
                        }
                    } else if (abs(dtRow - dtRow0) > 1e-6) {
                        tUwRow = compensateSyncTransform(tUwFromWideEff, dtRow, omegaWide, velWide)
                    }
                    tWideFromUwUse = StereoCameraRig.invertSe3(tUwRow)
                } else {
                    if (!locateUwLaserPeak(dxW, dyW, zMinM, zMaxM, tUwFromWideEff, uwCam, uw, mode, locatedUw)) continue
                }

                val uUw = locatedUw[0]
                val vUw = locatedUw[1]
                undistortPixel(uUw, vUw, uwCam, normUw)
                val cUwX = tWideFromUwUse[3]
                val cUwY = tWideFromUwUse[7]
                val cUwZ = tWideFromUwUse[11]
                val rUwX = tWideFromUwUse[0] * normUw[0] + tWideFromUwUse[1] * normUw[1] + tWideFromUwUse[2]
                val rUwY = tWideFromUwUse[4] * normUw[0] + tWideFromUwUse[5] * normUw[1] + tWideFromUwUse[6]
                val rUwZ = tWideFromUwUse[8] * normUw[0] + tWideFromUwUse[9] * normUw[1] + tWideFromUwUse[10]

                val missM = triangulateTwoRays(
                    dxW, dyW, dzW,
                    cUwX, cUwY, cUwZ,
                    rUwX, rUwY, rUwZ,
                    triPt,
                )
                if (!missM.isFinite() || missM > MAX_RAY_MISS_M) continue
                val zm = triPt[2]
                if (!zm.isFinite() || zm < zMinM || zm > zMaxM) continue

                out[outN * 3] = (triPt[0] * 1000.0).toFloat()
                out[outN * 3 + 1] = (triPt[1] * 1000.0).toFloat()
                out[outN * 3 + 2] = (zm * 1000.0).toFloat()
                outIdx[outN] = i
                outN++
            }

            // 5-point ray-preserving 1D depth median filter along contiguous Wide stripe pixels
            // (matches native stereo_laser_jni.cpp so JVM tests reflect exact on-device behavior).
            if (outN >= 5) {
                val medZ = FloatArray(outN)
                val win = FloatArray(5)
                for (k in 0 until outN) {
                    val ik = outIdx[k]
                    val uk = widePx[wideOffset + ik * 2]
                    val vk = widePx[wideOffset + ik * 2 + 1]
                    var wn = 0
                    for (d in -2..2) {
                        val j = k + d
                        if (j < 0 || j >= outN) continue
                        val ij = outIdx[j]
                        val du = widePx[wideOffset + ij * 2] - uk
                        val dv = widePx[wideOffset + ij * 2 + 1] - vk
                        if (du * du + dv * dv <= 100f) {
                            win[wn++] = out[j * 3 + 2]
                        }
                    }
                    if (wn >= 3) {
                        win.sort(0, wn)
                        medZ[k] = win[wn / 2]
                    } else {
                        medZ[k] = out[k * 3 + 2]
                    }
                }
                for (k in 0 until outN) {
                    val oldZ = out[k * 3 + 2]
                    val newZ = medZ[k]
                    if (oldZ > 1f && abs(newZ - oldZ) > 0.1f) {
                        val sc = newZ / oldZ
                        out[k * 3] *= sc
                        out[k * 3 + 1] *= sc
                        out[k * 3 + 2] = newZ
                    }
                }
            }

            if (planeDeltas != null && planeLaserCamMm != null) {
                for (k in 0 until outN) {
                    val i = outIdx[k]
                    val uW = widePx[wideOffset + i * 2].toDouble()
                    val vW = widePx[wideOffset + i * 2 + 1].toDouble()
                    val planeZ = findNearestPlaneZ(uW, vW, wideCam, planeLaserCamMm, planeLaserCount, i)
                    if (planeZ.isFinite() && planeZ in effZMinMm..effZMaxMm) {
                        planeDeltas[deltaN++] = out[k * 3 + 2].toDouble() - planeZ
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

    /** Exact 2D Newton-Raphson Brown-Conrady undistortion: pixel `(u, v)` -> normalized undistorted `(x, y)`. */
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
        for (iter in 0 until 10) {
            val r2 = x * x + y * y
            if (!r2.isFinite() || r2 > 16.0) break
            val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            val fx = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
            val fy = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
            val ex = fx - xd
            val ey = fy - yd
            if (abs(ex) + abs(ey) < 1e-11) break
            val dradDr2 = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2)
            val j00 = radial + 2.0 * x * x * dradDr2 + 2.0 * p1 * y + 6.0 * p2 * x
            val j01 = 2.0 * x * y * dradDr2 + 2.0 * p1 * x + 2.0 * p2 * y
            val j11 = radial + 2.0 * y * y * dradDr2 + 6.0 * p1 * y + 2.0 * p2 * x
            val det = j00 * j11 - j01 * j01
            if (!det.isFinite() || abs(det) < 1e-9) {
                if (abs(radial) < 1e-6) break
                val dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
                val dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
                x = (xd - dx) / radial
                y = (yd - dy) / radial
            } else {
                val invDet = 1.0 / det
                val stepX = ((j11 * ex - j01 * ey) * invDet).coerceIn(-0.5, 0.5)
                val stepY = ((-j01 * ex + j00 * ey) * invDet).coerceIn(-0.5, 0.5)
                x -= stepX
                y -= stepY
                if (abs(stepX) + abs(stepY) < 1e-11) break
            }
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

    /** Projects 3D camera-frame point `(x, y, z)` into distorted pixel `(u, v)` using Brown-Conrady `cam.dist`. */
    internal fun projectPointToCamPixel(
        x: Double,
        y: Double,
        z: Double,
        cam: CameraModel,
        outUv: DoubleArray,
    ): Boolean {
        if (!z.isFinite() || z <= 1e-6) return false
        val xn = x / z
        val yn = y / z
        val r2 = xn * xn + yn * yn
        if (!r2.isFinite() || r2 > 9.0) return false
        val k1 = cam.dist.getOrElse(0) { 0.0 }
        val k2 = cam.dist.getOrElse(1) { 0.0 }
        val p1 = cam.dist.getOrElse(2) { 0.0 }
        val p2 = cam.dist.getOrElse(3) { 0.0 }
        val k3 = cam.dist.getOrElse(4) { 0.0 }
        val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        val xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        val yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        val u = cam.fx * xd + cam.cx
        val v = cam.fy * yd + cam.cy
        if (!u.isFinite() || !v.isFinite()) return false
        outUv[0] = u
        outUv[1] = v
        return true
    }

    internal fun findNearestPlaneZ(
        uW: Double, vW: Double, wideCam: CameraModel,
        planeCamMm: FloatArray, planeCount: Int, hintIdx: Int,
    ): Double {
        val uv = DoubleArray(2)
        if (hintIdx in 0 until planeCount) {
            val z = planeCamMm[hintIdx * 3 + 2].toDouble()
            if (z > 10.0 && projectPointToCamPixel(
                    planeCamMm[hintIdx * 3].toDouble(),
                    planeCamMm[hintIdx * 3 + 1].toDouble(),
                    z, wideCam, uv,
                )
            ) {
                val dx = uv[0] - uW; val dy = uv[1] - vW
                if (dx * dx + dy * dy <= 9.0) return z
            }
        }
        var bestD2 = 16.0
        var bestZ = Double.NaN
        for (j in 0 until planeCount) {
            val z = planeCamMm[j * 3 + 2].toDouble()
            if (z <= 10.0) continue
            if (!projectPointToCamPixel(
                    planeCamMm[j * 3].toDouble(),
                    planeCamMm[j * 3 + 1].toDouble(),
                    z, wideCam, uv,
                )
            ) continue
            val dx = uv[0] - uW; val dy = uv[1] - vW
            val d2 = dx * dx + dy * dy
            if (d2 < bestD2) {
                bestD2 = d2
                bestZ = z
            }
        }
        return bestZ
    }

    /**
     * Projects Wide ray `(dxW, dyW, 1)` across `Z in [zMinM, zMaxM]` into a curved distorted
     * Ultrawide pixel polyline sampled uniformly in inverse depth `1/Z` with full Brown-Conrady
     * `(k1, k2, p1, p2, k3)` distortion. Writes [outKnotU], [outKnotV], and cumulative arc length
     * [outCumLen], returning the number of valid knots (`>= 2` on success, `0` on failure).
     */
    internal fun buildCurvedEpipolarPolyline(
        dxW: Double,
        dyW: Double,
        zMinM: Double,
        zMaxM: Double,
        tUwFromWide: DoubleArray,
        uwCam: CameraModel,
        knotSegs: Int,
        outKnotU: DoubleArray,
        outKnotV: DoubleArray,
        outCumLen: DoubleArray,
    ): Int {
        if (knotSegs < 1 || outKnotU.size <= knotSegs || outKnotV.size <= knotSegs || outCumLen.size <= knotSegs) return 0
        if (!zMinM.isFinite() || !zMaxM.isFinite() || zMinM <= 1e-3 || zMaxM <= zMinM) return 0
        val invZNear = 1.0 / zMinM
        val invZFar = 1.0 / zMaxM
        val invZStep = (invZFar - invZNear) / knotSegs.toDouble()
        val tmpUv = DoubleArray(2)
        var count = 0
        for (k in 0..knotSegs) {
            val invZ = invZNear + k * invZStep
            if (invZ <= 1e-6) continue
            val zM = 1.0 / invZ
            if (!projectWideRayPointToUw(dxW, dyW, zM, tUwFromWide, uwCam, tmpUv)) {
                if (count >= 2) break
                count = 0
                continue
            }
            val u = tmpUv[0]
            val v = tmpUv[1]
            if (count == 0) {
                outKnotU[0] = u
                outKnotV[0] = v
                outCumLen[0] = 0.0
                count = 1
            } else {
                val du = u - outKnotU[count - 1]
                val dv = v - outKnotV[count - 1]
                val dl = sqrt(du * du + dv * dv)
                if (!dl.isFinite()) return 0
                outKnotU[count] = u
                outKnotV[count] = v
                outCumLen[count] = outCumLen[count - 1] + dl
                count++
            }
        }
        return if (count >= 2) count else 0
    }

    private fun locateUwLaserPeak(
        dxW: Double,
        dyW: Double,
        zMinM: Double,
        zMaxM: Double,
        tUwFromWide: DoubleArray,
        uwCam: CameraModel,
        uw: UwYuvFrame,
        mode: Int,
        outUv: DoubleArray,
    ): Boolean {
        val knotSegs = EPIPOLAR_POLYLINE_SEGS
        val knotU = DoubleArray(knotSegs + 1)
        val knotV = DoubleArray(knotSegs + 1)
        val cumLen = DoubleArray(knotSegs + 1)
        val nKnots = buildCurvedEpipolarPolyline(
            dxW, dyW, zMinM, zMaxM, tUwFromWide, uwCam, knotSegs, knotU, knotV, cumLen,
        )
        if (nKnots < 2) return false

        val totalLen = cumLen[nKnots - 1]
        val maxCurveLen = (uw.width / 2).coerceIn(640, 960)
        if (!totalLen.isFinite() || totalLen < 0.5 || totalLen > maxCurveLen.toDouble()) return false

        val steps = totalLen.roundToInt().coerceIn(4, maxCurveLen)
        val stepLen = totalLen / steps.toDouble()
        val unitSteps = totalLen >= 3.5 && totalLen <= maxCurveLen.toDouble()

        val curveU = DoubleArray(steps + 1)
        val curveV = DoubleArray(steps + 1)
        val curveUx = DoubleArray(steps + 1)
        val curveUy = DoubleArray(steps + 1)
        var kIdx = 0
        for (s in 0..steps) {
            val targetDist = if (s == steps) totalLen else s * stepLen
            while (kIdx + 2 < nKnots && cumLen[kIdx + 1] < targetDist) {
                kIdx++
            }
            val segStart = cumLen[kIdx]
            val segSpan = cumLen[kIdx + 1] - segStart
            val du = knotU[kIdx + 1] - knotU[kIdx]
            val dv = knotV[kIdx + 1] - knotV[kIdx]
            val alpha = if (segSpan > 1e-9) ((targetDist - segStart) / segSpan).coerceIn(0.0, 1.0) else 0.0
            curveU[s] = knotU[kIdx] + du * alpha
            curveV[s] = knotV[kIdx] + dv * alpha
            if (segSpan > 1e-9) {
                curveUx[s] = du / segSpan
                curveUy[s] = dv / segSpan
            } else if (s > 0) {
                curveUx[s] = curveUx[s - 1]
                curveUy[s] = curveUy[s - 1]
            } else {
                val endDu = knotU[nKnots - 1] - knotU[0]
                val endDv = knotV[nKnots - 1] - knotV[0]
                val endL = sqrt(endDu * endDu + endDv * endDv).coerceAtLeast(1e-9)
                curveUx[s] = endDu / endL
                curveUy[s] = endDv / endL
            }
        }

        fun evalCurvePoint(st: Double, perpOff: Int, out4: DoubleArray) {
            val clamped = st.coerceIn(0.0, steps.toDouble())
            val s0 = clamped.toInt().coerceIn(0, steps)
            val s1 = (s0 + 1).coerceAtMost(steps)
            val f = clamped - s0
            val bu = curveU[s0] + (curveU[s1] - curveU[s0]) * f
            val bv = curveV[s0] + (curveV[s1] - curveV[s0]) * f
            var tux = curveUx[s0] + (curveUx[s1] - curveUx[s0]) * f
            var tuy = curveUy[s0] + (curveUy[s1] - curveUy[s0]) * f
            val tLen = sqrt(tux * tux + tuy * tuy)
            if (tLen > 1e-9) {
                tux /= tLen
                tuy /= tLen
            } else {
                tux = curveUx[s0]
                tuy = curveUy[s0]
            }
            out4[0] = bu - tuy * perpOff
            out4[1] = bv + tux * perpOff
            out4[2] = tux
            out4[3] = tuy
        }

        val scores = IntArray(steps + 1)
        val perps = IntArray(steps + 1)
        val chromas = IntArray(steps + 1)
        val lumas = IntArray(steps + 1)
        val lumaPerps = IntArray(steps + 1)
        val bracketedCore = BooleanArray(steps + 1)
        val sampleOut = IntArray(3)

        for (s in 0..steps) {
            val bx = curveU[s]
            val by = curveV[s]
            val px = -curveUy[s]
            val py = curveUx[s]
            var localBest = 0
            var localP = 0
            var localChroma = 0
            var localY = 0
            var localYP = 0
            for (po in -1..1) {
                val fx = bx + px * po
                val fy = by + py * po
                if (fx < 1.0 || fx >= uw.width - 2.0 || fy < 1.0 || fy >= uw.height - 2.0) continue
                sampleLaserFastFull(uw, fx, fy, mode, sampleOut)
                val sc = sampleOut[0]
                val ch = sampleOut[1]
                val yv = sampleOut[2]
                if (sc > localBest) {
                    localBest = sc
                    localP = po
                }
                if (ch > localChroma) localChroma = ch
                if (yv > localY) {
                    localY = yv
                    localYP = po
                }
            }
            scores[s] = localBest
            perps[s] = localP
            chromas[s] = localChroma
            lumas[s] = localY
            lumaPerps[s] = localYP
        }

        // Chroma-bracketed white-hot laser core boost (P1-29 + close-range blooming green/red support):
        // Score continuous saturated white-hot cores (Y >= 215, uninterrupted Y >= 175 between halos)
        // bracketed on both sides within <= 18 px (scaled to UW width) total span by laser-chroma halos.
        val resScale = (uw.width / 960.0).coerceIn(1.0, 2.0)
        val maxUwCoreSpan = (18.0 * resScale).roundToInt()
        val minContigStep = (4.0 * resScale).roundToInt()
        for (s in 0..steps) {
            if (lumas[s] < 215) continue
            val ux = curveUx[s]
            val uy = curveUy[s]
            val px = -uy
            val py = ux
            val bx = curveU[s] + px * lumaPerps[s]
            val by = curveV[s] + py * lumaPerps[s]
            var dLeft = 0
            for (d in 1..maxUwCoreSpan) {
                if (unitSteps && s - d >= 0) {
                    if (chromas[s - d] >= MIN_UW_PEAK_SCORE) { dLeft = d; break }
                    if (d > minContigStep && lumas[s - d] < 175) break
                } else {
                    val lx = bx - ux * d
                    val ly = by - uy * d
                    if (lx < 1.0 || lx >= uw.width - 2.0 || ly < 1.0 || ly >= uw.height - 2.0) break
                    sampleLaserFastFull(uw, lx, ly, mode, sampleOut)
                    if (sampleOut[1] >= MIN_UW_PEAK_SCORE) { dLeft = d; break }
                    if (d > minContigStep && sampleOut[2] < 175) break
                }
            }
            if (dLeft == 0) continue
            var hasRightChroma = false
            val maxRight = max(minContigStep, maxUwCoreSpan + 1 - dLeft)
            for (d in 1..maxRight) {
                if (unitSteps && s + d <= steps) {
                    if (chromas[s + d] >= MIN_UW_PEAK_SCORE) { hasRightChroma = true; break }
                    if (d > minContigStep && lumas[s + d] < 175) break
                } else {
                    val rx = bx + ux * d
                    val ry = by + uy * d
                    if (rx < 1.0 || rx >= uw.width - 2.0 || ry < 1.0 || ry >= uw.height - 2.0) break
                    sampleLaserFastFull(uw, rx, ry, mode, sampleOut)
                    if (sampleOut[1] >= MIN_UW_PEAK_SCORE) { hasRightChroma = true; break }
                    if (d > minContigStep && sampleOut[2] < 175) break
                }
            }
            if (!hasRightChroma) continue
            val coreScore = 255 + (lumas[s] - 215)
            if (coreScore > scores[s]) {
                scores[s] = coreScore
                perps[s] = lumaPerps[s]
            }
            bracketedCore[s] = true
        }

        var bestScore = 0
        var bestStep = -1
        for (s in 0..steps) {
            if (scores[s] > bestScore) {
                bestScore = scores[s]
                bestStep = s
            }
        }
        if (bestStep < 0 || bestScore < MIN_UW_PEAK_SCORE) return false

        // Center on flat-top plateau midpoint (critical for 2-5 px saturated white cores).
        val isBracketedWhiteCore = bracketedCore[bestStep]
        var pLo = bestStep
        var pHi = bestStep
        while (pLo > 0 && scores[pLo - 1] >= bestScore - 2) pLo--
        while (pHi < steps && scores[pHi + 1] >= bestScore - 2) pHi++
        val centerStep = 0.5 * (pLo + pHi)
        val bestPerp = perps[(pLo + pHi) / 2]

        var coreLo = pLo
        var coreHi = pHi
        if (isBracketedWhiteCore) {
            while (coreLo > 0 && bracketedCore[coreLo - 1]) coreLo--
            while (coreHi < steps && bracketedCore[coreHi + 1]) coreHi++
        }

        val coreHalf = (coreHi - coreLo + 1) / 2
        val outerDelta = (10.0 * resScale).roundToInt()
        val shOff = if (isBracketedWhiteCore) {
            max(4, min((36.0 * resScale).roundToInt(), max(steps / 3, coreHalf + (12.0 * resScale).roundToInt())))
        } else {
            max(4, min((12.0 * resScale).roundToInt(), max(steps / 3, coreHalf + 4)))
        }
        val pt4 = DoubleArray(4)
        evalCurvePoint(centerStep, bestPerp, pt4)
        val peakFx = pt4[0]
        val peakFy = pt4[1]
        val peakUx = pt4[2]
        val peakUy = pt4[3]
        val centerIdx = centerStep.roundToInt().coerceIn(0, steps)

        fun sampleShoulder(dir: Int, off: Int): Int {
            val idx = centerIdx + dir * off
            return if (unitSteps && idx in 0..steps) {
                scores[idx]
            } else {
                sampleAtDist(uw, peakFx + dir * peakUx * off, peakFy + dir * peakUy * off, mode)
            }
        }
        fun sampleShoulderLuma(dir: Int, off: Int): Double {
            val idx = centerIdx + dir * off
            return if (unitSteps && idx in 0..steps) {
                sampleLumaBilinear(
                    uw,
                    curveU[idx] - curveUy[idx] * bestPerp,
                    curveV[idx] + curveUx[idx] * bestPerp,
                )
            } else {
                sampleLumaBilinear(uw, peakFx + dir * peakUx * off, peakFy + dir * peakUy * off)
            }
        }
        var leftSh = sampleShoulder(-1, shOff)
        var rightSh = sampleShoulder(+1, shOff)
        if (isBracketedWhiteCore) {
            leftSh = min(leftSh, sampleShoulder(-1, shOff + outerDelta))
            rightSh = min(rightSh, sampleShoulder(+1, shOff + outerDelta))
        }
        val maxSh = max(leftSh, rightSh)
        if (bestScore - maxSh < MIN_UW_CONTRAST || maxSh > (bestScore * MAX_SHOULDER_RATIO).toInt()) {
            return false
        }

        val peakY = sampleLumaBilinear(uw, peakFx, peakFy)
        val leftY = if (isBracketedWhiteCore) {
            min(sampleShoulderLuma(-1, shOff), sampleShoulderLuma(-1, shOff + outerDelta))
        } else {
            sampleShoulderLuma(-1, shOff)
        }
        val rightY = if (isBracketedWhiteCore) {
            min(sampleShoulderLuma(+1, shOff), sampleShoulderLuma(+1, shOff + outerDelta))
        } else {
            sampleShoulderLuma(+1, shOff)
        }
        val shoulderY = max(leftY, rightY)
        val lumaRise = peakY - shoulderY
        val useFullResLuma = (lumaRise >= 12.0) || (isBracketedWhiteCore && lumaRise >= 4.0)

        val subStep: Double
        if (isBracketedWhiteCore && !useFullResLuma) {
            subStep = 0.5 * (coreLo + coreHi)
        } else {
            // On wide saturated white cores, use a 55% luma pedestal (above outer green bloom) so the
            // sub-pixel centroid terminates naturally on the steep white-core flanks without truncation bias.
            val floorVal = if (useFullResLuma) {
                shoulderY + lumaRise * (if (isBracketedWhiteCore) 0.55 else 0.25)
            } else {
                max(maxSh.toDouble(), bestScore * 0.35)
            }
            val halfWinSteps = if (isBracketedWhiteCore) {
                (0.5 * (coreHi - coreLo) + 4.0 * resScale).coerceIn(3.0, 18.0 * resScale)
            } else {
                2.0
            }
            val qMax = (halfWinSteps * 4.0).roundToInt().coerceIn(8, (72.0 * resScale).roundToInt())

            var wSum = 0.0
            var sSum = 0.0
            fun accumAtQ(q: Int): Boolean {
                val st = centerStep + q * 0.25
                if (st < 0.0 || st > steps.toDouble()) return false
                evalCurvePoint(st, bestPerp, pt4)
                val fx = pt4[0]
                val fy = pt4[1]
                if (fx < 1.0 || fx >= uw.width - 2.0 || fy < 1.0 || fy >= uw.height - 2.0) return false
                val sc = if (useFullResLuma) sampleLumaBilinear(uw, fx, fy) else sampleLaserScoreFloat(uw, fx, fy, mode)
                val w = sc - floorVal
                if (w <= 0.0) return false
                wSum += w
                sSum += w * st
                return true
            }
            accumAtQ(0)
            for (q in -1 downTo -qMax) {
                if (!accumAtQ(q) && wSum > 0.0) break
            }
            for (q in 1..qMax) {
                if (!accumAtQ(q) && wSum > 0.0) break
            }
            if (wSum <= 1e-6) return false
            subStep = sSum / wSum
        }

        evalCurvePoint(subStep, bestPerp, pt4)
        outUv[0] = pt4[0]
        outUv[1] = pt4[1]
        return true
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
        val out = IntArray(3)
        sampleLaserFastFull(uw, fx, fy, mode, out)
        return out[0]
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

    /** Integer BT.601 coarse sample writing `[score, chromaScore, yv]` matching `stereo_laser_jni.cpp`. */
    private fun sampleLaserFastFull(uw: UwYuvFrame, fx: Double, fy: Double, mode: Int, out3: IntArray) {
        val xi = (fx + 0.5).toInt()
        val yi = (fy + 0.5).toInt()
        if (xi < 0 || xi >= uw.width || yi < 0 || yi >= uw.height) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val yIdx = yi * uw.yStride + xi
        if (yIdx < 0 || yIdx >= uw.y.size) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val uvIdx = (yi ushr 1) * uw.uvStride + (xi ushr 1) * uw.uvPixelStride
        if (uvIdx < 0 || uvIdx >= uw.u.size || uvIdx >= uw.v.size) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val yv = uw.y[yIdx].toInt() and 0xff
        val cb = (uw.u[uvIdx].toInt() and 0xff) - 128
        val cr = (uw.v[uvIdx].toInt() and 0xff) - 128
        val r = (yv + ((359 * cr + 128) shr 8)).coerceAtLeast(0)
        val g = (yv - ((88 * cb + 183 * cr + 128) shr 8)).coerceAtLeast(0)
        val b = (yv + ((454 * cb + 128) shr 8)).coerceAtLeast(0)

        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        var chromaScore = 0
        if (c > 0 && 510 * c >= 100 * mx) {
            when (mode) {
                MODE_GREEN -> if (g == mx || (b == mx && 60 * (r - g) < -48 * c)) chromaScore = c
                MODE_AUTO -> {
                    if (g == mx || (b == mx && 60 * (r - g) < -48 * c)) {
                        chromaScore = c
                    } else if (r == mx && ((g >= b && 60 * (g - b) < 18 * c) ||
                            (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)))
                    ) {
                        chromaScore = c
                    }
                }
                else -> {
                    if (r == mx && ((g >= b && 60 * (g - b) < 18 * c) ||
                            (g < b && (r >= 165 || 10 * (r - b) >= 3 * c)))
                    ) {
                        chromaScore = c
                    }
                }
            }
        }
        var whiteCoreBoost = 0
        if (yv >= 215) {
            val bias: Int
            val satCore: Boolean
            when (mode) {
                MODE_GREEN -> {
                    bias = (g - max(r, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && g >= 240 && g + 4 >= r && g + 4 >= b
                }
                MODE_AUTO -> {
                    bias = max(r - max(g, b), g - max(r, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && ((r >= 240 && r + 4 >= g && r + 4 >= b) || (g >= 240 && g + 4 >= r && g + 4 >= b))
                }
                else -> {
                    bias = (r - max(g, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && r >= 240 && r + 4 >= g && r + 4 >= b
                }
            }
            if (bias >= 8 || satCore) {
                whiteCoreBoost = (yv - 160).coerceAtLeast(0)
            }
        }
        val sc = max(chromaScore, whiteCoreBoost).coerceAtMost(255)
        out3[0] = sc
        out3[1] = chromaScore.coerceAtMost(255)
        out3[2] = yv
    }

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
                if (c > 0.0 && 510.0 * c >= 100.0 * mx &&
                    (g == mx || (b == mx && 60.0 * (r - g) < -48.0 * c))
                ) c else 0.0
            }
            MODE_AUTO -> {
                if (c > 0.0 && 510.0 * c >= 100.0 * mx) {
                    if (g == mx || (b == mx && 60.0 * (r - g) < -48.0 * c)) c
                    else if (r == mx && ((g >= b && 60.0 * (g - b) < 18.0 * c) ||
                            (g < b && (r >= 165.0 || 10.0 * (r - b) >= 3.0 * c)))
                    ) c else 0.0
                } else 0.0
            }
            else -> {
                if (r == mx && c > 0.0 && 510.0 * c >= 100.0 * mx &&
                    ((g >= b && 60.0 * (g - b) < 18.0 * c) ||
                        (g < b && (r >= 165.0 || 10.0 * (r - b) >= 3.0 * c)))
                ) c else 0.0
            }
        }
        val whiteCoreBoost = if (yv >= 215.0) {
            val bias: Double
            val satCore: Boolean
            when (mode) {
                MODE_GREEN -> {
                    bias = (g - max(r, b)).coerceAtLeast(0.0)
                    satCore = yv >= 242.0 && g >= 240.0 && g + 4.0 >= r && g + 4.0 >= b
                }
                MODE_AUTO -> {
                    bias = max(r - max(g, b), g - max(r, b)).coerceAtLeast(0.0)
                    satCore = yv >= 242.0 && ((r >= 240.0 && r + 4.0 >= g && r + 4.0 >= b) || (g >= 240.0 && g + 4.0 >= r && g + 4.0 >= b))
                }
                else -> {
                    bias = (r - max(g, b)).coerceAtLeast(0.0)
                    satCore = yv >= 242.0 && r >= 240.0 && r + 4.0 >= g && r + 4.0 >= b
                }
            }
            if (bias >= 8.0 || satCore) (yv - 160.0).coerceAtLeast(0.0) else 0.0
        } else 0.0
        return max(chromaScore, whiteCoreBoost)
    }

    /** Integer BT.601 UW laser sample for the live plane reflection gate (`[score, chromaScore, yv]`). */
    private fun sampleUwPlaneLaser(uw: UwYuvFrame, xi: Int, yi: Int, mode: Int, out3: IntArray) {
        if (xi < 0 || xi >= uw.width || yi < 0 || yi >= uw.height) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val yIdx = yi * uw.yStride + xi
        if (yIdx < 0 || yIdx >= uw.y.size) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val uvIdx = (yi ushr 1) * uw.uvStride + (xi ushr 1) * uw.uvPixelStride
        if (uvIdx < 0 || uvIdx >= uw.u.size || uvIdx >= uw.v.size) {
            out3[0] = 0; out3[1] = 0; out3[2] = 0
            return
        }
        val yv = uw.y[yIdx].toInt() and 0xff
        val cb = (uw.u[uvIdx].toInt() and 0xff) - 128
        val cr = (uw.v[uvIdx].toInt() and 0xff) - 128
        val r = (yv + ((359 * cr + 128) shr 8)).coerceAtLeast(0)
        val g = (yv - ((88 * cb + 183 * cr + 128) shr 8)).coerceAtLeast(0)
        val b = (yv + ((454 * cb + 128) shr 8)).coerceAtLeast(0)

        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        val sat = when {
            mx <= 165 -> 44
            mx >= 240 -> 22
            else -> 44 - (22 * (mx - 165)) / 75
        }
        var chromaScore = 0
        if (c > 0 && 510 * c >= (2 * sat - 1) * mx) {
            val greenOk = g == mx || (b == mx && (
                (g >= 200 && b >= 230 && g > r + 40 && 60 * (r - g) < -42 * c) ||
                    60 * (r - g) < -48 * c
                ))
            val redOk = r == mx && (
                (g >= b && 60 * (g - b) < 18 * c) ||
                    (g < b && (r >= 165 || 10 * (r - b) >= 3 * c))
                )
            when (mode) {
                MODE_GREEN -> if (greenOk) chromaScore = c
                MODE_AUTO -> if (greenOk || redOk) chromaScore = c
                else -> if (redOk) chromaScore = c
            }
        }
        var whiteCoreBoost = 0
        if (yv >= 215) {
            val bias: Int
            val satCore: Boolean
            when (mode) {
                MODE_GREEN -> {
                    bias = (g - max(r, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && g >= 240 && g + 4 >= r && g + 4 >= b
                }
                MODE_AUTO -> {
                    bias = max(r - max(g, b), g - max(r, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && (
                        (r >= 240 && r + 4 >= g && r + 4 >= b) ||
                            (g >= 240 && g + 4 >= r && g + 4 >= b)
                        )
                }
                else -> {
                    bias = (r - max(g, b)).coerceAtLeast(0)
                    satCore = yv >= 242 && r >= 240 && r + 4 >= g && r + 4 >= b
                }
            }
            if (bias >= 8 || satCore) {
                whiteCoreBoost = (yv - 160).coerceAtLeast(0)
            }
        }
        val sc = max(chromaScore, whiteCoreBoost).coerceAtMost(255)
        out3[0] = sc
        out3[1] = chromaScore.coerceAtMost(255)
        out3[2] = yv
    }

    private const val MODE_RED = 0
    private const val MODE_GREEN = 1
    private const val MODE_AUTO = 2

    private const val GATE_UNCONFIRMED: Byte = 0
    private const val GATE_CONFIRMED: Byte = 1
    private const val GATE_OUT_OF_FOV: Byte = 2
    private const val MIN_GATE_PASS_POINTS = 10
    private const val MIN_UW_GATE_SCORE = 18
    private const val MIN_UW_GATE_CONTRAST = 10

    private const val EPIPOLAR_POLYLINE_SEGS = 8
    private const val DEFAULT_Z_MIN_MM = 100.0
    private const val DEFAULT_Z_MAX_MM = 1500.0
    private const val MAX_RAY_MISS_M = 0.004 // 4 mm max ray-skew tolerance
    private const val MIN_UW_PEAK_SCORE = 28
    private const val MIN_UW_CONTRAST = 16
    private const val MAX_SHOULDER_RATIO = 0.78f
}
