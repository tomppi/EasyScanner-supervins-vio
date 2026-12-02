package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 3D VIO-anchored target tracker for live subject/laser tracking autofocus and 3D background cropping.
 *
 * - **Laser target mode** (Laser-Only / Fusion): tapping near the laser stripe anchors a 3D world-space
 *   target around the foreground laser points nearest the tap. On every frame, VIO keeps the target
 *   anchored across full 360° orbits while live in-target laser points refine the 2D target box and
 *   provide exact metric distance (ignoring background walls completely).
 * - **Object target mode** (Splat-Only / no laser): tapping the object anchors a 3D world-space target
 *   along the tapped camera ray at the working distance, projecting a stable 2D AF box through VIO.
 */
class TargetTracker3D {

    data class Anchor(
        val wx: Double,
        val wy: Double,
        val wz: Double,
        val radiusM: Double,
        val isLaserTarget: Boolean,
    )

    data class FrameUpdate(
        val locked: Boolean,
        val isLaserTarget: Boolean,
        /** True when live laser points were found inside the 3D target volume on this frame. */
        val laserInTarget: Boolean,
        val laserInTargetCount: Int,
        /** Target bounding box in analysis-frame pixels `[left, top, right, bottom]` (sensor orientation). */
        val boxLeftPx: Float,
        val boxTopPx: Float,
        val boxRightPx: Float,
        val boxBottomPx: Float,
        /** Normalized `[0..1]` camera-frame center & half-size for Camera2 `CONTROL_AF_REGIONS`. */
        val normCx: Float,
        val normCy: Float,
        val normHalfW: Float,
        val normHalfH: Float,
        /** Smoothed distance from camera to the tracked target (metres), or NaN if behind camera. */
        val distanceM: Double,
        /** Recommended focus distance in diopters (`1 / distanceM`), clamped to `[0.2, 10.0]`. */
        val focusDiopters: Float,
        /** True if target is currently in front of the camera and visible inside the frame. */
        val visible: Boolean,
    )

    @Volatile
    var anchor: Anchor? = null
        private set

    @Volatile
    var latest: FrameUpdate? = null
        private set

    @Volatile
    var followFocusEnabled: Boolean = true

    private var smoothedDistM: Double = Double.NaN
    private var lastAnchorDistM: Double = 0.30

    fun clear() {
        anchor = null
        latest = null
        smoothedDistM = Double.NaN
    }

    /**
     * Locks a 3D target from a user tap at analysis pixel `(tapU, tapV)`.
     *
     * Prefers live `LASER_CAM` points near the tap (so in Laser-Only the target box locks onto the
     * laser stripe on the object, ignoring any far wall behind it). Falls back to back-projecting
     * the tapped ray at [fallbackDepthM] when no laser points are visible (e.g. Splat-Only).
     */
    fun lockFromTap(
        tapU: Float,
        tapV: Float,
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        pose: RigidPose?,
        laserCamMm: FloatArray?,
        laserCount: Int,
        fallbackDepthM: Double = 0.32,
        radiusM: Double = DEFAULT_RADIUS_M,
    ): Anchor? {
        if (pose == null || frameW <= 0 || frameH <= 0 || fx <= 10.0 || fy <= 10.0) return null

        // 1. Try locking directly onto the laser points nearest the tap (preferring foreground points).
        if (laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
            val picked = pickLaserNearTap(tapU, tapV, frameW, frameH, fx, fy, cx, cy, laserCamMm, laserCount)
            if (picked != null) {
                val wp = pose.cameraToWorld(picked[0], picked[1], picked[2])
                val a = Anchor(
                    wx = wp[0], wy = wp[1], wz = wp[2],
                    radiusM = radiusM.coerceIn(0.08, 0.50),
                    isLaserTarget = true,
                )
                anchor = a
                smoothedDistM = picked[2]
                lastAnchorDistM = picked[2]
                return a
            }
        }

        // 2. Fallback (Splat-Only or laser off): back-project tapped camera ray at fallbackDepthM.
        val zM = if (fallbackDepthM.isFinite() && fallbackDepthM in 0.10..2.00) fallbackDepthM else 0.32
        val xM = ((tapU.toDouble() - cx) / fx) * zM
        val yM = ((tapV.toDouble() - cy) / fy) * zM
        val wp = pose.cameraToWorld(xM, yM, zM)
        val a = Anchor(
            wx = wp[0], wy = wp[1], wz = wp[2],
            radiusM = radiusM.coerceIn(0.08, 0.50),
            isLaserTarget = false,
        )
        anchor = a
        smoothedDistM = zM
        lastAnchorDistM = zM
        return a
    }

    /**
     * Projects the locked 3D target into the current camera frame, refines the 2D box and depth
     * from any live `LASER_CAM` points inside the 3D target volume, and returns the live update.
     */
    fun update(
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        pose: RigidPose?,
        laserCamMm: FloatArray?,
        laserCount: Int,
    ): FrameUpdate? {
        val a = anchor ?: run {
            latest = null
            return null
        }
        if (pose == null || frameW <= 0 || frameH <= 0 || fx <= 10.0 || fy <= 10.0) return latest

        val camPos = pose.worldToCamera(a.wx, a.wy, a.wz)
        val cz = camPos[2]
        val inFront = cz.isFinite() && cz > 0.06
        val projU = if (inFront) (fx * (camPos[0] / cz) + cx).toFloat() else (frameW * 0.5f)
        val projV = if (inFront) (fy * (camPos[1] / cz) + cy).toFloat() else (frameH * 0.5f)

        // Default projected 2D box from the 3D target sphere radius.
        val halfPxX = if (inFront) ((fx * (a.radiusM * 0.55) / cz).toFloat()).coerceIn(frameW * 0.06f, frameW * 0.35f) else frameW * 0.12f
        val halfPxY = if (inFront) ((fy * (a.radiusM * 0.55) / cz).toFloat()).coerceIn(frameH * 0.06f, frameH * 0.35f) else frameH * 0.12f
        var boxL = (projU - halfPxX).coerceIn(0f, frameW.toFloat())
        var boxT = (projV - halfPxY).coerceIn(0f, frameH.toFloat())
        var boxR = (projU + halfPxX).coerceIn(0f, frameW.toFloat())
        var boxB = (projV + halfPxY).coerceIn(0f, frameH.toFloat())

        // Inspect live LASER_CAM points inside the 3D target sphere to hug the laser stripe tightly
        // and measure exact laser distance to the target!
        var inCount = 0
        var laserMinU = Float.POSITIVE_INFINITY
        var laserMaxU = Float.NEGATIVE_INFINITY
        var laserMinV = Float.POSITIVE_INFINITY
        var laserMaxV = Float.NEGATIVE_INFINITY
        var zSum = 0.0
        val r2 = a.radiusM * a.radiusM
        if (laserCamMm != null && laserCount > 0 && laserCamMm.size >= laserCount * 3) {
            val zs = DoubleArray(min(laserCount, 512))
            val step = max(1, laserCount / zs.size)
            var i = 0
            while (i < laserCount) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..2.5) {
                    val wp = pose.cameraToWorld(lx, ly, lz)
                    val dx = wp[0] - a.wx
                    val dy = wp[1] - a.wy
                    val dz = wp[2] - a.wz
                    if (dx * dx + dy * dy + dz * dz <= r2) {
                        val u = (fx * (lx / lz) + cx).toFloat()
                        val v = (fy * (ly / lz) + cy).toFloat()
                        if (u in 0f..frameW.toFloat() && v in 0f..frameH.toFloat()) {
                            if (u < laserMinU) laserMinU = u
                            if (u > laserMaxU) laserMaxU = u
                            if (v < laserMinV) laserMinV = v
                            if (v > laserMaxV) laserMaxV = v
                            if (inCount < zs.size) zs[inCount] = lz
                            zSum += lz
                            inCount++
                        }
                    }
                }
                i += step
            }
            if (inCount >= 6) {
                val nZ = min(inCount, zs.size)
                zs.sort(0, nZ)
                val medZ = zs[nZ / 2]
                // Pad the live laser stripe bounding box slightly so AF region covers the laser + surface.
                val padX = max(frameW * 0.055f, (laserMaxU - laserMinU) * 0.18f)
                val padY = max(frameH * 0.055f, (laserMaxV - laserMinV) * 0.18f)
                boxL = (laserMinU - padX).coerceIn(0f, frameW.toFloat())
                boxT = (laserMinV - padY).coerceIn(0f, frameH.toFloat())
                boxR = (laserMaxU + padX).coerceIn(0f, frameW.toFloat())
                boxB = (laserMaxV + padY).coerceIn(0f, frameH.toFloat())
                smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.65 + medZ * 0.35 else medZ
                // Gently keep the 3D anchor centered on the active laser target (very slow EMA so
                // brief sweeps across an edge don't pull the anchor off the object).
                if (a.isLaserTarget && inCount >= 12) {
                    val midU = 0.5 * (laserMinU + laserMaxU)
                    val midV = 0.5 * (laserMinV + laserMaxV)
                    val mx = ((midU - cx) / fx) * medZ
                    val my = ((midV - cy) / fy) * medZ
                    val mWorld = pose.cameraToWorld(mx, my, medZ)
                    val shift = sqrt(
                        (mWorld[0] - a.wx) * (mWorld[0] - a.wx) +
                            (mWorld[1] - a.wy) * (mWorld[1] - a.wy) +
                            (mWorld[2] - a.wz) * (mWorld[2] - a.wz),
                    )
                    if (shift < a.radiusM * 0.75) {
                        val alpha = 0.04
                        anchor = a.copy(
                            wx = a.wx * (1.0 - alpha) + mWorld[0] * alpha,
                            wy = a.wy * (1.0 - alpha) + mWorld[1] * alpha,
                            wz = a.wz * (1.0 - alpha) + mWorld[2] * alpha,
                        )
                    }
                }
            }
        }

        if (inCount < 6 && inFront) {
            smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.75 + cz * 0.25 else cz
        }

        val dist = smoothedDistM
        val diopters = if (dist.isFinite() && dist > 0.08) (1.0 / dist).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val normCx = ((boxL + boxR) * 0.5f / frameW).coerceIn(0.05f, 0.95f)
        val normCy = ((boxT + boxB) * 0.5f / frameH).coerceIn(0.05f, 0.95f)
        val normHalfW = ((boxR - boxL) * 0.5f / frameW).coerceIn(0.04f, 0.30f)
        val normHalfH = ((boxB - boxT) * 0.5f / frameH).coerceIn(0.04f, 0.30f)
        val visible = inFront && boxR > boxL + 4f && boxB > boxT + 4f &&
            projU in -frameW * 0.2f..frameW * 1.2f && projV in -frameH * 0.2f..frameH * 1.2f

        val upd = FrameUpdate(
            locked = true,
            isLaserTarget = a.isLaserTarget,
            laserInTarget = inCount >= 6,
            laserInTargetCount = inCount,
            boxLeftPx = boxL,
            boxTopPx = boxT,
            boxRightPx = boxR,
            boxBottomPx = boxB,
            normCx = normCx,
            normCy = normCy,
            normHalfW = normHalfW,
            normHalfH = normHalfH,
            distanceM = dist,
            focusDiopters = diopters,
            visible = visible,
        )
        latest = upd
        return upd
    }

    /**
     * Filters camera-frame `LASER_CAM` points (`[x0, y0, z0, ...]` in mm) into [dstMm], keeping only
     * points inside the locked 3D world-space target sphere (`radiusM`).
     * Returns the number of kept points, or `-1` if no target is locked or pose is unavailable.
     */
    fun filterLaserPointsMm(
        srcMm: FloatArray,
        srcOffset: Int,
        srcCount: Int,
        pose: RigidPose?,
        dstMm: FloatArray,
    ): Int {
        val a = anchor ?: return -1
        if (pose == null || srcCount <= 0) return -1
        val r2 = a.radiusM * a.radiusM
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val xm = srcMm[b] * 0.001
            val ym = srcMm[b + 1] * 0.001
            val zm = srcMm[b + 2] * 0.001
            if (!xm.isFinite() || !ym.isFinite() || !zm.isFinite() || zm < 0.05) continue
            val wp = pose.cameraToWorld(xm, ym, zm)
            val dx = wp[0] - a.wx
            val dy = wp[1] - a.wy
            val dz = wp[2] - a.wz
            if (dx * dx + dy * dy + dz * dz <= r2) {
                val w = kept * 3
                dstMm[w] = srcMm[b]
                dstMm[w + 1] = srcMm[b + 1]
                dstMm[w + 2] = srcMm[b + 2]
                kept++
            }
        }
        return kept
    }

    private fun pickLaserNearTap(
        tapU: Float,
        tapV: Float,
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        ptsMm: FloatArray,
        count: Int,
    ): DoubleArray? {
        val maxTapDistPx = max(frameW, frameH) * 0.16f
        val maxTapD2 = maxTapDistPx * maxTapDistPx

        // Collect points within tap radius first; if user tapped slightly off the stripe, fall back
        // to the nearest foreground laser cluster anywhere in the frame.
        val nearIdx = IntArray(min(count, 256))
        var nearN = 0
        val nearZ = DoubleArray(nearIdx.size)
        for (i in 0 until count) {
            val x = ptsMm[i * 3] * 0.001
            val y = ptsMm[i * 3 + 1] * 0.001
            val z = ptsMm[i * 3 + 2] * 0.001
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z !in 0.08..1.80) continue
            val u = (fx * (x / z) + cx).toFloat()
            val v = (fy * (y / z) + cy).toFloat()
            val du = u - tapU
            val dv = v - tapV
            if (du * du + dv * dv <= maxTapD2 && nearN < nearIdx.size) {
                nearIdx[nearN] = i
                nearZ[nearN] = z * 1000.0
                nearN++
            }
        }
        if (nearN >= 4) {
            nearZ.sort(0, nearN)
            val fgZMm = CaptureRangeGate.nearestClusterDepthMm(nearZ, nearN)
            val fgZM = fgZMm * 0.001
            var sx = 0.0; var sy = 0.0; var sz = 0.0; var n = 0
            for (k in 0 until nearN) {
                val i = nearIdx[k]
                val z = ptsMm[i * 3 + 2] * 0.001
                if (abs(z - fgZM) <= 0.08) {
                    sx += ptsMm[i * 3] * 0.001
                    sy += ptsMm[i * 3 + 1] * 0.001
                    sz += z
                    n++
                }
            }
            if (n >= 2) return doubleArrayOf(sx / n, sy / n, sz / n)
        }

        // Fallback: lock onto the nearest foreground laser cluster in the frame.
        val allZ = DoubleArray(min(count, 512))
        var allN = 0
        val step = max(1, count / allZ.size)
        var i = 0
        while (i < count && allN < allZ.size) {
            val z = ptsMm[i * 3 + 2].toDouble()
            if (z.isFinite() && z in 80.0..1800.0) allZ[allN++] = z
            i += step
        }
        if (allN < 4) return null
        allZ.sort(0, allN)
        val fgZM = CaptureRangeGate.nearestClusterDepthMm(allZ, allN) * 0.001
        var sx = 0.0; var sy = 0.0; var sz = 0.0; var n = 0
        for (k in 0 until count) {
            val z = ptsMm[k * 3 + 2] * 0.001
            if (z.isFinite() && abs(z - fgZM) <= 0.08) {
                sx += ptsMm[k * 3] * 0.001
                sy += ptsMm[k * 3 + 1] * 0.001
                sz += z
                n++
            }
        }
        return if (n >= 2) doubleArrayOf(sx / n, sy / n, sz / n) else null
    }

    companion object {
        const val DEFAULT_RADIUS_M = 0.20
    }
}
