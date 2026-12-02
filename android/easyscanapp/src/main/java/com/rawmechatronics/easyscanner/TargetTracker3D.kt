package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * 3D VIO-anchored + instant 2D/laser target tracker for live subject/laser tracking autofocus
 * and 3D background cropping.
 *
 * Works immediately on tap — even BEFORE VIO has initialized:
 * - **With VIO live**: anchors a 3D world-space target `(wx, wy, wz)` that survives full 360° orbits
 *   and crops background walls in 3D world space, while live in-target laser points refine the 2D
 *   reticle box and metric distance on every frame.
 * - **Before VIO initializes (e.g. holding still before starting a scan)**: immediately tracks the
 *   tapped laser stripe (or tapped screen region) in camera space and drives Tracking AF right away,
 *   then automatically promotes to a full 3D world-space anchor the instant VIO comes online.
 */
class TargetTracker3D {

    data class Anchor(
        val wx: Double,
        val wy: Double,
        val wz: Double,
        val radiusM: Double,
        val isLaserTarget: Boolean,
    )

    private data class CameraSpaceTarget(
        var uPx: Float,
        var vPx: Float,
        var depthM: Double,
        val radiusM: Double,
        val isLaserTarget: Boolean,
    )

    data class FrameUpdate(
        val locked: Boolean,
        val isLaserTarget: Boolean,
        /** True when live laser points were found inside the target volume/region on this frame. */
        val laserInTarget: Boolean,
        val laserInTargetCount: Int,
        /** True when anchored in 3D VIO world space (false while waiting for VIO init). */
        val anchored3D: Boolean,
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
        /** Smoothed distance from camera to the tracked target (metres), or NaN if unknown. */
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
    private var camTarget: CameraSpaceTarget? = null

    /** True whenever either a 3D world anchor OR a pre-VIO camera-space target is active. */
    val isLocked: Boolean
        get() = anchor != null || camTarget != null

    @Volatile
    var latest: FrameUpdate? = null
        private set

    @Volatile
    var followFocusEnabled: Boolean = true

    private var smoothedDistM: Double = Double.NaN
    private var laserHoldFrames: Int = 0
    private var lastLaserBoxL: Float = Float.NaN
    private var lastLaserBoxT: Float = Float.NaN
    private var lastLaserBoxR: Float = Float.NaN
    private var lastLaserBoxB: Float = Float.NaN

    fun clear() {
        anchor = null
        camTarget = null
        latest = null
        smoothedDistM = Double.NaN
        laserHoldFrames = 0
        lastLaserBoxL = Float.NaN
    }

    /**
     * Locks a target immediately from a user tap at analysis pixel `(tapU, tapV)`.
     * Works even when `pose == null` (pre-VIO): tracks live laser / 2D box immediately and
     * auto-promotes to a full 3D VIO anchor as soon as VIO poses arrive.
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
        laserRawPx: FloatArray? = null,
        laserRawCount: Int = 0,
        fallbackDepthM: Double = 0.32,
        radiusM: Double = DEFAULT_RADIUS_M,
    ): FrameUpdate? {
        if (frameW <= 0 || frameH <= 0) return null
        val effFx = if (fx.isFinite() && fx > 10.0) fx else frameW * 0.72
        val effFy = if (fy.isFinite() && fy > 10.0) fy else effFx
        val effCx = if (cx.isFinite() && cx > 1.0) cx else frameW * 0.5
        val effCy = if (cy.isFinite() && cy > 1.0) cy else frameH * 0.5
        val clampedU = tapU.coerceIn(0f, frameW.toFloat())
        val clampedV = tapV.coerceIn(0f, frameH.toFloat())
        val rad = radiusM.coerceIn(0.08, 0.50)

        // 1. Try locking directly onto triangulated 3D LASER_CAM points near the tap.
        val picked3D = if (laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
            pickLaserNearTap(clampedU, clampedV, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount)
        } else null

        if (picked3D != null) {
            val uProj = (effFx * (picked3D[0] / picked3D[2]) + effCx).toFloat().coerceIn(0f, frameW.toFloat())
            val vProj = (effFy * (picked3D[1] / picked3D[2]) + effCy).toFloat().coerceIn(0f, frameH.toFloat())
            smoothedDistM = picked3D[2]
            if (pose != null) {
                val wp = pose.cameraToWorld(picked3D[0], picked3D[1], picked3D[2])
                anchor = Anchor(wp[0], wp[1], wp[2], rad, isLaserTarget = true)
                camTarget = null
            } else {
                anchor = null
                camTarget = CameraSpaceTarget(uProj, vProj, picked3D[2], rad, isLaserTarget = true)
            }
            return update(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount)
        }

        // 2. Check if 2D LASER_RAW pixels are near the tap (e.g. before stereo plane locks).
        val nearRaw = if (laserRawPx != null && laserRawCount >= 4 && laserRawPx.size >= laserRawCount * 2) {
            pickRawLaserNearTap(clampedU, clampedV, frameW, frameH, laserRawPx, laserRawCount)
        } else null

        val lockU = nearRaw?.first ?: clampedU
        val lockV = nearRaw?.second ?: clampedV
        val isLaser = nearRaw != null
        val zM = if (fallbackDepthM.isFinite() && fallbackDepthM in 0.10..2.00) fallbackDepthM else 0.32
        smoothedDistM = if (isLaser && !fallbackDepthM.isFinite()) Double.NaN else zM

        if (pose != null) {
            val xM = ((lockU.toDouble() - effCx) / effFx) * zM
            val yM = ((lockV.toDouble() - effCy) / effFy) * zM
            val wp = pose.cameraToWorld(xM, yM, zM)
            anchor = Anchor(wp[0], wp[1], wp[2], rad, isLaserTarget = isLaser)
            camTarget = null
        } else {
            anchor = null
            camTarget = CameraSpaceTarget(lockU, lockV, zM, rad, isLaserTarget = isLaser)
        }
        return update(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount)
    }

    /**
     * Updates the tracked target box & metric distance for the current frame.
     * Automatically promotes a pre-VIO camera-space target to a 3D world anchor once VIO is live.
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
        laserRawPx: FloatArray? = null,
        laserRawCount: Int = 0,
    ): FrameUpdate? {
        if (frameW <= 0 || frameH <= 0) return latest
        val effFx = if (fx.isFinite() && fx > 10.0) fx else frameW * 0.72
        val effFy = if (fy.isFinite() && fy > 10.0) fy else effFx
        val effCx = if (cx.isFinite() && cx > 1.0) cx else frameW * 0.5
        val effCy = if (cy.isFinite() && cy > 1.0) cy else frameH * 0.5

        // Auto-promote pre-VIO camera-space target to 3D world anchor as soon as VIO pose arrives!
        val ct = camTarget
        if (anchor == null && ct != null && pose != null) {
            val picked3D = if (ct.isLaserTarget && laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
                pickLaserNearTap(ct.uPx, ct.vPx, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount)
            } else null
            val xM: Double; val yM: Double; val zM: Double
            if (picked3D != null) {
                xM = picked3D[0]; yM = picked3D[1]; zM = picked3D[2]
            } else {
                zM = ct.depthM.takeIf { it.isFinite() && it in 0.08..2.0 } ?: 0.32
                xM = ((ct.uPx.toDouble() - effCx) / effFx) * zM
                yM = ((ct.vPx.toDouble() - effCy) / effFy) * zM
            }
            val wp = pose.cameraToWorld(xM, yM, zM)
            anchor = Anchor(wp[0], wp[1], wp[2], ct.radiusM, ct.isLaserTarget)
            camTarget = null
        }

        val a = anchor
        if (a != null && pose != null) {
            return updateAnchored3D(a, frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount)
        }
        val activeCam = camTarget ?: run {
            latest = null
            return null
        }
        return updateCameraSpace(activeCam, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount, laserRawPx, laserRawCount)
    }

    private fun updateCameraSpace(
        ct: CameraSpaceTarget,
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        laserCamMm: FloatArray?,
        laserCount: Int,
        laserRawPx: FloatArray?,
        laserRawCount: Int,
    ): FrameUpdate {
        var boxL = (ct.uPx - frameW * 0.10f).coerceIn(0f, frameW.toFloat())
        var boxT = (ct.vPx - frameH * 0.12f).coerceIn(0f, frameH.toFloat())
        var boxR = (ct.uPx + frameW * 0.10f).coerceIn(0f, frameW.toFloat())
        var boxB = (ct.vPx + frameH * 0.12f).coerceIn(0f, frameH.toFloat())
        var inCount = 0

        // Track live 3D LASER_CAM foreground cluster near ct in camera space!
        if (ct.isLaserTarget && laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
            val searchR = max(frameW, frameH) * 0.22f
            val searchR2 = searchR * searchR
            var minU = Float.POSITIVE_INFINITY; var maxU = Float.NEGATIVE_INFINITY
            var minV = Float.POSITIVE_INFINITY; var maxV = Float.NEGATIVE_INFINITY
            val zs = DoubleArray(min(laserCount, 512))
            val step = max(1, laserCount / zs.size)
            var i = 0
            while (i < laserCount) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..2.0 &&
                    (!ct.depthM.isFinite() || abs(lz - ct.depthM) <= ct.radiusM)
                ) {
                    val u = (fx * (lx / lz) + cx).toFloat()
                    val v = (fy * (ly / lz) + cy).toFloat()
                    val du = u - ct.uPx; val dv = v - ct.vPx
                    if (du * du + dv * dv <= searchR2 && u in 0f..frameW.toFloat() && v in 0f..frameH.toFloat()) {
                        if (u < minU) minU = u; if (u > maxU) maxU = u
                        if (v < minV) minV = v; if (v > maxV) maxV = v
                        if (inCount < zs.size) zs[inCount] = lz
                        inCount++
                    }
                }
                i += step
            }
            if (inCount >= 6) {
                val nZ = min(inCount, zs.size)
                zs.sort(0, nZ)
                val medZ = zs[nZ / 2]
                val padX = max(frameW * 0.055f, (maxU - minU) * 0.18f)
                val padY = max(frameH * 0.055f, (maxV - minV) * 0.18f)
                boxL = (minU - padX).coerceIn(0f, frameW.toFloat())
                boxT = (minV - padY).coerceIn(0f, frameH.toFloat())
                boxR = (maxU + padX).coerceIn(0f, frameW.toFloat())
                boxB = (maxV + padY).coerceIn(0f, frameH.toFloat())
                ct.uPx = ct.uPx * 0.6f + (minU + maxU) * 0.2f
                ct.vPx = ct.vPx * 0.6f + (minV + maxV) * 0.2f
                ct.depthM = ct.depthM * 0.7 + medZ * 0.3
                smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.65 + medZ * 0.35 else medZ
            }
        } else if (ct.isLaserTarget && laserRawPx != null && laserRawCount >= 4 && laserRawPx.size >= laserRawCount * 2) {
            val searchR = max(frameW, frameH) * 0.20f
            val searchR2 = searchR * searchR
            var minU = Float.POSITIVE_INFINITY; var maxU = Float.NEGATIVE_INFINITY
            var minV = Float.POSITIVE_INFINITY; var maxV = Float.NEGATIVE_INFINITY
            for (i in 0 until laserRawCount) {
                val u = laserRawPx[i * 2]; val v = laserRawPx[i * 2 + 1]
                val du = u - ct.uPx; val dv = v - ct.vPx
                if (du * du + dv * dv <= searchR2 && u in 0f..frameW.toFloat() && v in 0f..frameH.toFloat()) {
                    if (u < minU) minU = u; if (u > maxU) maxU = u
                    if (v < minV) minV = v; if (v > maxV) maxV = v
                    inCount++
                }
            }
            if (inCount >= 6) {
                val padX = max(frameW * 0.055f, (maxU - minU) * 0.18f)
                val padY = max(frameH * 0.055f, (maxV - minV) * 0.18f)
                boxL = (minU - padX).coerceIn(0f, frameW.toFloat())
                boxT = (minV - padY).coerceIn(0f, frameH.toFloat())
                boxR = (maxU + padX).coerceIn(0f, frameW.toFloat())
                boxB = (maxV + padY).coerceIn(0f, frameH.toFloat())
                ct.uPx = ct.uPx * 0.6f + (minU + maxU) * 0.2f
                ct.vPx = ct.vPx * 0.6f + (minV + maxV) * 0.2f
            }
        }

        val dist = smoothedDistM
        val diopters = if (dist.isFinite() && dist > 0.08) (1.0 / dist).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val upd = FrameUpdate(
            locked = true,
            isLaserTarget = ct.isLaserTarget,
            laserInTarget = inCount >= 6,
            laserInTargetCount = inCount,
            anchored3D = false,
            boxLeftPx = boxL,
            boxTopPx = boxT,
            boxRightPx = boxR,
            boxBottomPx = boxB,
            normCx = ((boxL + boxR) * 0.5f / frameW).coerceIn(0.05f, 0.95f),
            normCy = ((boxT + boxB) * 0.5f / frameH).coerceIn(0.05f, 0.95f),
            normHalfW = ((boxR - boxL) * 0.5f / frameW).coerceIn(0.04f, 0.30f),
            normHalfH = ((boxB - boxT) * 0.5f / frameH).coerceIn(0.04f, 0.30f),
            distanceM = dist,
            focusDiopters = diopters,
            visible = true,
        )
        latest = upd
        return upd
    }

    private fun updateAnchored3D(
        a: Anchor,
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        pose: RigidPose,
        laserCamMm: FloatArray?,
        laserCount: Int,
    ): FrameUpdate {
        val camPos = pose.worldToCamera(a.wx, a.wy, a.wz)
        val cz = camPos[2]
        val inFront = cz.isFinite() && cz > 0.06
        val projU = if (inFront) (fx * (camPos[0] / cz) + cx).toFloat() else (frameW * 0.5f)
        val projV = if (inFront) (fy * (camPos[1] / cz) + cy).toFloat() else (frameH * 0.5f)

        val halfPxX = if (inFront) ((fx * (a.radiusM * 0.55) / cz).toFloat()).coerceIn(frameW * 0.06f, frameW * 0.35f) else frameW * 0.12f
        val halfPxY = if (inFront) ((fy * (a.radiusM * 0.55) / cz).toFloat()).coerceIn(frameH * 0.06f, frameH * 0.35f) else frameH * 0.12f
        var boxL = (projU - halfPxX).coerceIn(0f, frameW.toFloat())
        var boxT = (projV - halfPxY).coerceIn(0f, frameH.toFloat())
        var boxR = (projU + halfPxX).coerceIn(0f, frameW.toFloat())
        var boxB = (projV + halfPxY).coerceIn(0f, frameH.toFloat())

        var inCount = 0
        var laserMinU = Float.POSITIVE_INFINITY
        var laserMaxU = Float.NEGATIVE_INFINITY
        var laserMinV = Float.POSITIVE_INFINITY
        var laserMaxV = Float.NEGATIVE_INFINITY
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
                val padX = max(frameW * 0.055f, (laserMaxU - laserMinU) * 0.18f)
                val padY = max(frameH * 0.055f, (laserMaxV - laserMinV) * 0.18f)
                boxL = (laserMinU - padX).coerceIn(0f, frameW.toFloat())
                boxT = (laserMinV - padY).coerceIn(0f, frameH.toFloat())
                boxR = (laserMaxU + padX).coerceIn(0f, frameW.toFloat())
                boxB = (laserMaxV + padY).coerceIn(0f, frameH.toFloat())
                smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.65 + medZ * 0.35 else medZ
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

        if (inCount >= 6) {
            laserHoldFrames = LASER_HOLD_FRAMES
            lastLaserBoxL = boxL; lastLaserBoxT = boxT; lastLaserBoxR = boxR; lastLaserBoxB = boxB
        } else if (laserHoldFrames > 0 && lastLaserBoxL.isFinite()) {
            // Brief 1–5 frame dropout grace: hold steady on the laser box instead of flickering green↔cyan.
            laserHoldFrames--
            boxL = lastLaserBoxL; boxT = lastLaserBoxT; boxR = lastLaserBoxR; boxB = lastLaserBoxB
        } else if (inFront) {
            smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.75 + cz * 0.25 else cz
        }

        val laserActive = inCount >= 6 || laserHoldFrames > 0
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
            laserInTarget = laserActive,
            laserInTargetCount = inCount,
            anchored3D = true,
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
     * Returns the number of kept points, or `-1` if no 3D target is locked or pose is unavailable.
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

    private fun pickRawLaserNearTap(
        tapU: Float,
        tapV: Float,
        frameW: Int,
        frameH: Int,
        rawPx: FloatArray,
        count: Int,
    ): Pair<Float, Float>? {
        val maxD = max(frameW, frameH) * 0.18f
        val maxD2 = maxD * maxD
        var su = 0f; var sv = 0f; var n = 0
        for (i in 0 until count) {
            val u = rawPx[i * 2]; val v = rawPx[i * 2 + 1]
            val du = u - tapU; val dv = v - tapV
            if (du * du + dv * dv <= maxD2) {
                su += u; sv += v; n++
            }
        }
        return if (n >= 4) (su / n) to (sv / n) else null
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
        val maxTapDistPx = max(frameW, frameH) * 0.18f
        val maxTapD2 = maxTapDistPx * maxTapDistPx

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
        private const val LASER_HOLD_FRAMES = 5
    }
}
