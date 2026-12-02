package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 3D world-space AR Scan Box & target tracker.
 *
 * Before starting a scan, the user taps the object on the viewfinder to place a visible 3D
 * wireframe cube encapsulating ONLY the object (never drifting onto background walls). The user
 * can pinch or tap `−/+` and `Near/Far` to fit the 3D box snugly around the object before pressing
 * Start. Once placed:
 * - **Strict 3D AABB crop**: ONLY laser points strictly inside the 3D box are tracked, focused,
 *   shown in live preview, and recorded into `.f32` / PLY / STL.
 * - **Zero drift onto background walls**: The 3D box stays bolted to world space via VIO across
 *   full 360° orbits; laser hits on distant walls outside the box are 100% ignored.
 * - **Pre-VIO instant lock**: Tapping before VIO initializes shows an immediate preview reticle
 *   and automatically promotes into the full 3D AR wireframe cube as soon as VIO poses arrive.
 */
class TargetTracker3D {

    data class Anchor(
        val wx: Double,
        val wy: Double,
        val wz: Double,
        val halfX: Double,
        val halfY: Double,
        val halfZ: Double,
        val isLaserTarget: Boolean,
        /** Upright yaw angle around world +Z (gravity) in radians; 0 = world axis-aligned. */
        val yawRad: Double = 0.0,
    ) {
        val sizeM: Double get() = max(halfX, max(halfY, halfZ)) * 2.0
        val radiusM: Double get() = max(halfX, max(halfY, halfZ))
        val isNonCubic: Boolean
            get() = abs(halfX - halfY) > 0.008 || abs(halfX - halfZ) > 0.008 || abs(halfY - halfZ) > 0.008

        fun dimsLabelCm(): String {
            val lx = (halfX * 200.0).roundToInt()
            val ly = (halfY * 200.0).roundToInt()
            val lz = (halfZ * 200.0).roundToInt()
            return if (isNonCubic) "${lx}×${ly}×${lz}cm" else "${(sizeM * 100.0).roundToInt()}cm"
        }

        fun contains(x: Double, y: Double, z: Double): Boolean {
            val dz = z - wz
            if (abs(dz) > halfZ) return false
            val dx = x - wx
            val dy = y - wy
            if (yawRad == 0.0) {
                return abs(dx) <= halfX && abs(dy) <= halfY
            }
            val c = cos(yawRad)
            val s = sin(yawRad)
            val lx = c * dx + s * dy
            val ly = -s * dx + c * dy
            return abs(lx) <= halfX && abs(ly) <= halfY
        }
    }

    private data class CameraSpaceTarget(
        var uPx: Float,
        var vPx: Float,
        var depthM: Double,
        var halfExtentM: Double,
        val isLaserTarget: Boolean,
    )

    data class FrameUpdate(
        val locked: Boolean,
        val isLaserTarget: Boolean,
        /** True when live laser points were found strictly inside the 3D Scan Box. */
        val laserInTarget: Boolean,
        val laserInTargetCount: Int,
        /** True when anchored in 3D VIO world space (false while waiting for VIO init). */
        val anchored3D: Boolean,
        /** Full cube edge size in metres (e.g. `0.24` = 24 cm box). */
        val boxSizeM: Double,
        /** Human-readable box dimension label (e.g. `"24cm"` or `"22×11×14cm"`). */
        val boxDimsLabel: String,
        /**
         * Projected 8 corners of the 3D wireframe cube in analysis pixels (`[u0,v0, ..., u7,v7]`),
         * or `null` if pre-VIO or any corner is behind the camera.
         * Order: bottom face (z - halfZ) `0:(-,-), 1:(+,-), 2:(+,+), 3:(-,+)`,
         *        top face    (z + halfZ) `4:(-,-), 5:(+,-), 6:(+,+), 7:(-,+)`.
         */
        val cornersPx: FloatArray?,
        /**
         * Projected XYZ translation gizmo handles outside the 3D box in analysis pixels (12 floats):
         * `[xRootU, xRootV, xDotU, xDotV, yRootU, yRootV, yDotU, yDotV, zRootU, zRootV, zDotU, zDotV]`,
         * or `null` if pre-VIO or handles are behind the camera.
         */
        val gizmoAxesPx: FloatArray?,
        /** Physical 3D stem length (metres) from each face root to its XYZ dot (`[lenX, lenY, lenZ]`). */
        val gizmoStemLenM: FloatArray?,
        /** Target 2D bounding box in analysis-frame pixels `[left, top, right, bottom]` (sensor orientation). */
        val boxLeftPx: Float,
        val boxTopPx: Float,
        val boxRightPx: Float,
        val boxBottomPx: Float,
        /** Normalized `[0..1]` camera-frame center & half-size for Camera2 `CONTROL_AF_REGIONS`. */
        val normCx: Float,
        val normCy: Float,
        val normHalfW: Float,
        val normHalfH: Float,
        /** Smoothed distance from camera to the tracked target/box (metres), or NaN if unknown. */
        val distanceM: Double,
        /** Recommended focus distance in diopters (`1 / distanceM`), clamped to `[0.2, 10.0]`. */
        val focusDiopters: Float,
        /** True if target/box is currently in front of the camera and visible inside the frame. */
        val visible: Boolean,
        /** Pure camera-space depth (metres) of the 3D Scan Box center (never perturbed by laser hits). */
        val boxCenterDepthM: Double = Double.NaN,
        /** Pure metric focus distance (diopters) of the 3D Scan Box center (`1 / boxCenterDepthM`). */
        val boxFocusDiopters: Float = Float.NaN,
        /** Normalized `[0..1]` camera-frame center & half-size of the 3D Scan Box itself (for Box AF). */
        val boxNormCx: Float = normCx,
        val boxNormCy: Float = normCy,
        val boxNormHalfW: Float = normHalfW,
        val boxNormHalfH: Float = normHalfH,
    )

    @Volatile
    var anchor: Anchor? = null
        private set

    @Volatile
    private var camTarget: CameraSpaceTarget? = null

    /** Default full edge size (metres) for newly placed 3D Scan Boxes (remembered across taps). */
    @Volatile
    var preferredBoxSizeM: Double = DEFAULT_BOX_SIZE_M

    /** True whenever either a 3D world Scan Box OR a pre-VIO camera-space target is active. */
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

    /** Directly bolts a pre-computed 3D Scan Box (e.g. from 2-view NPU visual hull) into world space. */
    fun setScanBox(newAnchor: Anchor) {
        val clamped = newAnchor.copy(
            halfX = newAnchor.halfX.coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
            halfY = newAnchor.halfY.coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
            halfZ = newAnchor.halfZ.coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
        )
        anchor = clamped
        camTarget = null
        preferredBoxSizeM = clamped.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        smoothedDistM = Double.NaN
        laserHoldFrames = 0
        lastLaserBoxL = Float.NaN
    }

    /** Resizes the active 3D Scan Box by multiplicative [factor] (preserving rectangular aspect ratio). */
    fun scaleBox(factor: Double): Double {
        if (!factor.isFinite() || factor <= 0.0) return preferredBoxSizeM
        val a = anchor
        if (a != null && a.isNonCubic) {
            val curMax = a.sizeM.coerceAtLeast(MIN_BOX_SIZE_M)
            val nextMax = (curMax * factor).coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            val ratio = nextMax / curMax
            val updated = a.copy(
                halfX = (a.halfX * ratio).coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
                halfY = (a.halfY * ratio).coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
                halfZ = (a.halfZ * ratio).coerceIn(MIN_AXIS_HALF_M, MAX_BOX_SIZE_M * 0.5),
            )
            anchor = updated
            preferredBoxSizeM = updated.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            return preferredBoxSizeM
        }
        val next = (preferredBoxSizeM * factor).coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        return setBoxSizeM(next)
    }

    /** Sets the 3D Scan Box full edge size in metres (clamped to `[10 cm, 90 cm]`). */
    fun setBoxSizeM(sizeM: Double): Double {
        val clamped = sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        preferredBoxSizeM = clamped
        val h = clamped * 0.5
        anchor?.let { a ->
            anchor = a.copy(halfX = h, halfY = h, halfZ = h)
        }
        camTarget?.let { ct ->
            ct.halfExtentM = h
        }
        return clamped
    }

    /** Adjusts the 3D Scan Box size by [deltaM] (e.g. `+0.04` or `-0.04` m), preserving aspect ratio if rectangular. */
    fun adjustBoxSizeM(deltaM: Double): Double {
        val a = anchor
        if (a != null && a.isNonCubic) {
            val curMax = a.sizeM.coerceAtLeast(MIN_BOX_SIZE_M)
            val nextMax = (curMax + deltaM).coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            return scaleBox(nextMax / curMax)
        }
        return setBoxSizeM(preferredBoxSizeM + deltaM)
    }

    /**
     * Translates the locked 3D Scan Box along one of its local upright axes:
     * `axis = 0` -> local `+X` (Long), `axis = 1` -> local `+Y` (Wide), `axis = 2` -> world `+Z` (Height).
     */
    fun translateAlongLocalAxis(axis: Int, deltaM: Double): Boolean {
        if (!deltaM.isFinite() || deltaM == 0.0) return false
        val a = anchor ?: return false
        val step = deltaM.coerceIn(-0.40, 0.40)
        val c = cos(a.yawRad)
        val s = sin(a.yawRad)
        val next = when (axis) {
            0 -> a.copy(wx = a.wx + c * step, wy = a.wy + s * step)
            1 -> a.copy(wx = a.wx - s * step, wy = a.wy + c * step)
            2 -> a.copy(wz = a.wz + step)
            else -> return false
        }
        anchor = next
        return true
    }

    /**
     * Resizes the locked 3D Scan Box symmetrically along one local upright axis:
     * `axis = 0` -> `halfX` (Long), `axis = 1` -> `halfY` (Wide), `axis = 2` -> `halfZ` (Height).
     * Dragging the `+axis` handle outward by `deltaM` moves that face 1-to-1 with the finger.
     */
    fun resizeAlongLocalAxis(axis: Int, deltaM: Double): Boolean {
        if (!deltaM.isFinite() || deltaM == 0.0) return false
        val a = anchor ?: return false
        val step = deltaM.coerceIn(-0.30, 0.30)
        val maxHalf = MAX_BOX_SIZE_M * 0.5
        val next = when (axis) {
            0 -> a.copy(halfX = (a.halfX + step).coerceIn(MIN_AXIS_HALF_M, maxHalf))
            1 -> a.copy(halfY = (a.halfY + step).coerceIn(MIN_AXIS_HALF_M, maxHalf))
            2 -> a.copy(halfZ = (a.halfZ + step).coerceIn(MIN_AXIS_HALF_M, maxHalf))
            else -> return false
        }
        anchor = next
        preferredBoxSizeM = next.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        return true
    }

    /** Returns the camera-space `(zNearM, zFarM)` depth span of the locked 3D Scan Box's 8 corners. */
    fun cameraDepthSpanM(pose: RigidPose?): Pair<Double, Double>? {
        val a = anchor ?: return null
        if (pose == null) return null
        val cosY = cos(a.yawRad)
        val sinY = sin(a.yawRad)
        val sx = doubleArrayOf(-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
        val sy = doubleArrayOf(-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
        val sz = doubleArrayOf(-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
        var minZ = Double.POSITIVE_INFINITY
        var maxZ = Double.NEGATIVE_INFINITY
        for (k in 0 until 8) {
            val lx = sx[k] * a.halfX
            val ly = sy[k] * a.halfY
            val lz = sz[k] * a.halfZ
            val cc = pose.worldToCamera(
                a.wx + cosY * lx - sinY * ly,
                a.wy + sinY * lx + cosY * ly,
                a.wz + lz,
            )
            if (cc[2].isFinite() && cc[2] > 0.06) {
                if (cc[2] < minZ) minZ = cc[2]
                if (cc[2] > maxZ) maxZ = cc[2]
            }
        }
        return if (minZ.isFinite() && maxZ.isFinite() && maxZ >= minZ) minZ to maxZ else null
    }

    /**
     * Nudges the 3D Scan Box closer (`deltaM < 0`) or farther (`deltaM > 0`) along the current
     * camera optical axis (`+Z_cam` in world frame), so the user can visually slide the 3D cube
     * right over their object before pressing Start.
     */
    fun nudgeDepthAlongView(deltaM: Double, pose: RigidPose?): Boolean {
        val a = anchor
        if (a != null && pose != null) {
            val r = pose.r
            val vx = r[6]; val vy = r[7]; val vz = r[8]
            val len = sqrt(vx * vx + vy * vy + vz * vz)
            if (len < 0.5) return false
            val nx = a.wx + (vx / len) * deltaM
            val ny = a.wy + (vy / len) * deltaM
            val nz = a.wz + (vz / len) * deltaM
            val newCam = pose.worldToCamera(nx, ny, nz)
            if (newCam[2] < 0.08) return false
            anchor = a.copy(wx = nx, wy = ny, wz = nz)
            smoothedDistM = newCam[2]
            return true
        }
        val ct = camTarget ?: return false
        ct.depthM = (ct.depthM + deltaM).coerceIn(0.10, 1.50)
        smoothedDistM = ct.depthM
        return true
    }

    /**
     * Places the 3D Scan Box from a user tap at analysis pixel `(tapU, tapV)`.
     *
     * Always prefers the **nearest foreground laser cluster** (so a wall behind the object is
     * never selected), and offsets the box center slightly inward (`+0.35 * halfExtent`) along
     * the camera ray so the front face of the cube lands just in front of the object's front
     * surface and encapsulates the entire object behind it.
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
        fallbackDepthM: Double = 0.30,
        boxSizeM: Double = preferredBoxSizeM,
    ): FrameUpdate? {
        if (frameW <= 0 || frameH <= 0) return null
        val effFx = if (fx.isFinite() && fx > 10.0) fx else frameW * 0.72
        val effFy = if (fy.isFinite() && fy > 10.0) fy else effFx
        val effCx = if (cx.isFinite() && cx > 1.0) cx else frameW * 0.5
        val effCy = if (cy.isFinite() && cy > 1.0) cy else frameH * 0.5
        val clampedU = tapU.coerceIn(0f, frameW.toFloat())
        val clampedV = tapV.coerceIn(0f, frameH.toFloat())
        val clampedSize = boxSizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        preferredBoxSizeM = clampedSize
        val half = clampedSize * 0.5

        // 1. Prefer the nearest foreground laser cluster near the tap (or globally if tap was slightly off).
        val picked3D = if (laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
            pickForegroundLaserNearTap(clampedU, clampedV, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount)
        } else null

        if (picked3D != null) {
            // Offset center slightly inward (+35% of half-extent along Z) so the front face sits
            // cleanly in front of the object and the cube encapsulates the body behind the front face.
            val zFront = picked3D[2]
            val zCenter = zFront + half * 0.35
            val scale = zCenter / zFront.coerceAtLeast(0.08)
            val xCenter = picked3D[0] * scale
            val yCenter = picked3D[1] * scale
            val uProj = (effFx * (xCenter / zCenter) + effCx).toFloat().coerceIn(0f, frameW.toFloat())
            val vProj = (effFy * (yCenter / zCenter) + effCy).toFloat().coerceIn(0f, frameH.toFloat())
            smoothedDistM = zFront
            laserHoldFrames = LASER_HOLD_FRAMES
            if (pose != null) {
                val wp = pose.cameraToWorld(xCenter, yCenter, zCenter)
                anchor = Anchor(wp[0], wp[1], wp[2], half, half, half, isLaserTarget = true)
                camTarget = null
            } else {
                anchor = null
                camTarget = CameraSpaceTarget(uProj, vProj, zCenter, half, isLaserTarget = true)
            }
            return update(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount)
        }

        // 2. Fallback: 2D LASER_RAW pixels or tapped ray at fallbackDepthM.
        val nearRaw = if (laserRawPx != null && laserRawCount >= 4 && laserRawPx.size >= laserRawCount * 2) {
            pickRawLaserNearTap(clampedU, clampedV, frameW, frameH, laserRawPx, laserRawCount)
        } else null

        val lockU = nearRaw?.first ?: clampedU
        val lockV = nearRaw?.second ?: clampedV
        val isLaser = nearRaw != null
        val zM = if (fallbackDepthM.isFinite() && fallbackDepthM in 0.10..1.50) fallbackDepthM else 0.30
        smoothedDistM = zM
        laserHoldFrames = 0

        if (pose != null) {
            val xM = ((lockU.toDouble() - effCx) / effFx) * zM
            val yM = ((lockV.toDouble() - effCy) / effFy) * zM
            val wp = pose.cameraToWorld(xM, yM, zM)
            anchor = Anchor(wp[0], wp[1], wp[2], half, half, half, isLaserTarget = isLaser)
            camTarget = null
        } else {
            anchor = null
            camTarget = CameraSpaceTarget(lockU, lockV, zM, half, isLaserTarget = isLaser)
        }
        return update(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount)
    }

    /**
     * Projects the locked 3D Scan Box into the current camera frame, evaluates live laser points
     * strictly INSIDE the 3D box, and promotes a pre-VIO tap target into a 3D Scan Box on VIO init.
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

        // Auto-promote pre-VIO tap target to a fixed 3D Scan Box as soon as VIO pose arrives.
        val ct = camTarget
        if (anchor == null && ct != null && pose != null) {
            val half = ct.halfExtentM
            val picked3D = if (ct.isLaserTarget && laserCamMm != null && laserCount >= 4 && laserCamMm.size >= laserCount * 3) {
                pickForegroundLaserNearTap(ct.uPx, ct.vPx, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount)
            } else null
            val xM: Double; val yM: Double; val zM: Double
            if (picked3D != null) {
                val zFront = picked3D[2]
                zM = zFront + half * 0.35
                val sc = zM / zFront.coerceAtLeast(0.08)
                xM = picked3D[0] * sc
                yM = picked3D[1] * sc
            } else {
                zM = ct.depthM.takeIf { it.isFinite() && it in 0.08..1.50 } ?: 0.30
                xM = ((ct.uPx.toDouble() - effCx) / effFx) * zM
                yM = ((ct.vPx.toDouble() - effCy) / effFy) * zM
            }
            val wp = pose.cameraToWorld(xM, yM, zM)
            anchor = Anchor(wp[0], wp[1], wp[2], half, half, half, ct.isLaserTarget)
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
        var boxL = (ct.uPx - frameW * 0.12f).coerceIn(0f, frameW.toFloat())
        var boxT = (ct.vPx - frameH * 0.14f).coerceIn(0f, frameH.toFloat())
        var boxR = (ct.uPx + frameW * 0.12f).coerceIn(0f, frameW.toFloat())
        var boxB = (ct.vPx + frameH * 0.14f).coerceIn(0f, frameH.toFloat())
        var inCount = 0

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
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..1.8 &&
                    abs(lz - ct.depthM) <= ct.halfExtentM * 1.2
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
            }
        }

        val dist = smoothedDistM
        val diopters = if (dist.isFinite() && dist > 0.08) (1.0 / dist).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val pureBoxDepthM = if (ct.depthM.isFinite() && ct.depthM > 0.08) ct.depthM else Double.NaN
        val pureBoxD = if (pureBoxDepthM.isFinite()) (1.0 / pureBoxDepthM).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val pureBoxCx = (ct.uPx / frameW).coerceIn(0.05f, 0.95f)
        val pureBoxCy = (ct.vPx / frameH).coerceIn(0.05f, 0.95f)
        val upd = FrameUpdate(
            locked = true,
            isLaserTarget = ct.isLaserTarget,
            laserInTarget = inCount >= 6,
            laserInTargetCount = inCount,
            anchored3D = false,
            boxSizeM = ct.halfExtentM * 2.0,
            boxDimsLabel = "${(ct.halfExtentM * 200.0).roundToInt()}cm",
            cornersPx = null,
            gizmoAxesPx = null,
            gizmoStemLenM = null,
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
            boxCenterDepthM = pureBoxDepthM,
            boxFocusDiopters = pureBoxD,
            boxNormCx = pureBoxCx,
            boxNormCy = pureBoxCy,
            boxNormHalfW = 0.12f,
            boxNormHalfH = 0.14f,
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
        // Project all 8 corners of the fixed 3D Scan Box into analysis pixels.
        val corners = FloatArray(16)
        var allCornersInFront = true
        var cMinU = Float.POSITIVE_INFINITY; var cMaxU = Float.NEGATIVE_INFINITY
        var cMinV = Float.POSITIVE_INFINITY; var cMaxV = Float.NEGATIVE_INFINITY
        val sx = doubleArrayOf(-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
        val sy = doubleArrayOf(-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
        val sz = doubleArrayOf(-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
        val cosY = cos(a.yawRad)
        val sinY = sin(a.yawRad)
        for (k in 0 until 8) {
            val lx = sx[k] * a.halfX
            val ly = sy[k] * a.halfY
            val lz = sz[k] * a.halfZ
            val cc = pose.worldToCamera(
                a.wx + cosY * lx - sinY * ly,
                a.wy + sinY * lx + cosY * ly,
                a.wz + lz,
            )
            if (!cc[2].isFinite() || cc[2] <= 0.04) {
                allCornersInFront = false
                break
            }
            val u = (fx * (cc[0] / cc[2]) + cx).toFloat()
            val v = (fy * (cc[1] / cc[2]) + cy).toFloat()
            corners[k * 2] = u
            corners[k * 2 + 1] = v
            if (u < cMinU) cMinU = u; if (u > cMaxU) cMaxU = u
            if (v < cMinV) cMinV = v; if (v > cMaxV) cMaxV = v
        }

        val camCenter = pose.worldToCamera(a.wx, a.wy, a.wz)
        val cz = camCenter[2]
        val inFront = cz.isFinite() && cz > 0.05

        // Project 3 external XYZ gizmo handle dots outside the +X, +Y, +Z faces of the box.
        val stemM = (a.sizeM * 0.28).coerceIn(0.045, 0.11)
        val gizmoPx = FloatArray(12)
        val gizmoLens = floatArrayOf(stemM.toFloat(), stemM.toFloat(), stemM.toFloat())
        var allGizmoInFront = true
        val roots = arrayOf(
            doubleArrayOf(a.wx + cosY * a.halfX, a.wy + sinY * a.halfX, a.wz),
            doubleArrayOf(a.wx - sinY * a.halfY, a.wy + cosY * a.halfY, a.wz),
            doubleArrayOf(a.wx, a.wy, a.wz + a.halfZ),
        )
        val tips = arrayOf(
            doubleArrayOf(a.wx + cosY * (a.halfX + stemM), a.wy + sinY * (a.halfX + stemM), a.wz),
            doubleArrayOf(a.wx - sinY * (a.halfY + stemM), a.wy + cosY * (a.halfY + stemM), a.wz),
            doubleArrayOf(a.wx, a.wy, a.wz + a.halfZ + stemM),
        )
        for (ax in 0 until 3) {
            val cr = pose.worldToCamera(roots[ax][0], roots[ax][1], roots[ax][2])
            val ct = pose.worldToCamera(tips[ax][0], tips[ax][1], tips[ax][2])
            if (!cr[2].isFinite() || cr[2] <= 0.04 || !ct[2].isFinite() || ct[2] <= 0.04) {
                allGizmoInFront = false
                break
            }
            gizmoPx[ax * 4] = (fx * (cr[0] / cr[2]) + cx).toFloat()
            gizmoPx[ax * 4 + 1] = (fy * (cr[1] / cr[2]) + cy).toFloat()
            gizmoPx[ax * 4 + 2] = (fx * (ct[0] / ct[2]) + cx).toFloat()
            gizmoPx[ax * 4 + 3] = (fy * (ct[1] / ct[2]) + cy).toFloat()
        }
        val projU = if (inFront) (fx * (camCenter[0] / cz) + cx).toFloat() else frameW * 0.5f
        val projV = if (inFront) (fy * (camCenter[1] / cz) + cy).toFloat() else frameH * 0.5f

        val cubeL: Float; val cubeT: Float; val cubeR: Float; val cubeB: Float
        if (allCornersInFront) {
            cubeL = cMinU.coerceIn(0f, frameW.toFloat())
            cubeT = cMinV.coerceIn(0f, frameH.toFloat())
            cubeR = cMaxU.coerceIn(0f, frameW.toFloat())
            cubeB = cMaxV.coerceIn(0f, frameH.toFloat())
        } else {
            val halfPxX = if (inFront) ((fx * a.halfX / cz).toFloat()).coerceIn(frameW * 0.06f, frameW * 0.40f) else frameW * 0.14f
            val halfPxY = if (inFront) ((fy * a.halfY / cz).toFloat()).coerceIn(frameH * 0.06f, frameH * 0.40f) else frameH * 0.14f
            cubeL = (projU - halfPxX).coerceIn(0f, frameW.toFloat())
            cubeT = (projV - halfPxY).coerceIn(0f, frameH.toFloat())
            cubeR = (projU + halfPxX).coerceIn(0f, frameW.toFloat())
            cubeB = (projV + halfPxY).coerceIn(0f, frameH.toFloat())
        }

        var afL = cubeL; var afT = cubeT; var afR = cubeR; var afB = cubeB
        var inCount = 0
        var laserMinU = Float.POSITIVE_INFINITY; var laserMaxU = Float.NEGATIVE_INFINITY
        var laserMinV = Float.POSITIVE_INFINITY; var laserMaxV = Float.NEGATIVE_INFINITY

        // Strictly count & measure ONLY laser points inside the fixed 3D Scan Box AABB.
        // The 3D box itself NEVER moves or drifts — wall hits outside the box are 100% ignored!
        if (laserCamMm != null && laserCount > 0 && laserCamMm.size >= laserCount * 3) {
            val zs = DoubleArray(min(laserCount, 512))
            val step = max(1, laserCount / zs.size)
            var i = 0
            while (i < laserCount) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..2.0) {
                    val wp = pose.cameraToWorld(lx, ly, lz)
                    if (a.contains(wp[0], wp[1], wp[2])) {
                        val u = (fx * (lx / lz) + cx).toFloat()
                        val v = (fy * (ly / lz) + cy).toFloat()
                        if (u in 0f..frameW.toFloat() && v in 0f..frameH.toFloat()) {
                            if (u < laserMinU) laserMinU = u; if (u > laserMaxU) laserMaxU = u
                            if (v < laserMinV) laserMinV = v; if (v > laserMaxV) laserMaxV = v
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
                val padX = max(frameW * 0.05f, (laserMaxU - laserMinU) * 0.16f)
                val padY = max(frameH * 0.05f, (laserMaxV - laserMinV) * 0.16f)
                afL = (laserMinU - padX).coerceIn(cubeL, cubeR)
                afT = (laserMinV - padY).coerceIn(cubeT, cubeB)
                afR = (laserMaxU + padX).coerceIn(cubeL, cubeR)
                afB = (laserMaxV + padY).coerceIn(cubeT, cubeB)
                smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.65 + medZ * 0.35 else medZ
            }
        }

        if (inCount >= 6) {
            laserHoldFrames = LASER_HOLD_FRAMES
            lastLaserBoxL = afL; lastLaserBoxT = afT; lastLaserBoxR = afR; lastLaserBoxB = afB
        } else if (laserHoldFrames > 0 && lastLaserBoxL.isFinite()) {
            laserHoldFrames--
            afL = lastLaserBoxL; afT = lastLaserBoxT; afR = lastLaserBoxR; afB = lastLaserBoxB
        } else if (inFront) {
            smoothedDistM = if (smoothedDistM.isFinite()) smoothedDistM * 0.75 + cz * 0.25 else cz
        }

        val laserActive = inCount >= 6 || laserHoldFrames > 0
        val dist = smoothedDistM
        val diopters = if (dist.isFinite() && dist > 0.08) (1.0 / dist).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val normCx = ((afL + afR) * 0.5f / frameW).coerceIn(0.05f, 0.95f)
        val normCy = ((afT + afB) * 0.5f / frameH).coerceIn(0.05f, 0.95f)
        val normHalfW = ((afR - afL) * 0.5f / frameW).coerceIn(0.04f, 0.30f)
        val normHalfH = ((afB - afT) * 0.5f / frameH).coerceIn(0.04f, 0.30f)
        val visible = (allCornersInFront || inFront) && cubeR > cubeL + 4f && cubeB > cubeT + 4f &&
            projU in -frameW * 0.4f..frameW * 1.4f && projV in -frameH * 0.4f..frameH * 1.4f
        val pureBoxDepthM = if (inFront && cz > 0.08) cz else Double.NaN
        val pureBoxD = if (pureBoxDepthM.isFinite()) (1.0 / pureBoxDepthM).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
        val pureBoxCx = ((cubeL + cubeR) * 0.5f / frameW).coerceIn(0.05f, 0.95f)
        val pureBoxCy = ((cubeT + cubeB) * 0.5f / frameH).coerceIn(0.05f, 0.95f)
        val pureBoxHalfW = ((cubeR - cubeL) * 0.5f / frameW).coerceIn(0.04f, 0.30f)
        val pureBoxHalfH = ((cubeB - cubeT) * 0.5f / frameH).coerceIn(0.04f, 0.30f)

        val upd = FrameUpdate(
            locked = true,
            isLaserTarget = a.isLaserTarget,
            laserInTarget = laserActive,
            laserInTargetCount = inCount,
            anchored3D = true,
            boxSizeM = a.sizeM,
            boxDimsLabel = a.dimsLabelCm(),
            cornersPx = if (allCornersInFront) corners else null,
            gizmoAxesPx = if (allGizmoInFront) gizmoPx else null,
            gizmoStemLenM = if (allGizmoInFront) gizmoLens else null,
            boxLeftPx = cubeL,
            boxTopPx = cubeT,
            boxRightPx = cubeR,
            boxBottomPx = cubeB,
            normCx = normCx,
            normCy = normCy,
            normHalfW = normHalfW,
            normHalfH = normHalfH,
            distanceM = dist,
            focusDiopters = diopters,
            visible = visible,
            boxCenterDepthM = pureBoxDepthM,
            boxFocusDiopters = pureBoxD,
            boxNormCx = pureBoxCx,
            boxNormCy = pureBoxCy,
            boxNormHalfW = pureBoxHalfW,
            boxNormHalfH = pureBoxHalfH,
        )
        latest = upd
        return upd
    }

    /**
     * Strictly filters camera-frame `LASER_CAM` points (`[x0, y0, z0, ...]` in mm) into [dstMm],
     * keeping ONLY points inside the locked 3D world-space Scan Box AABB.
     * Returns the number of kept points, or `-1` if no 3D box is locked or pose is unavailable.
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
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val xm = srcMm[b] * 0.001
            val ym = srcMm[b + 1] * 0.001
            val zm = srcMm[b + 2] * 0.001
            if (!xm.isFinite() || !ym.isFinite() || !zm.isFinite() || zm < 0.05) continue
            val wp = pose.cameraToWorld(xm, ym, zm)
            if (a.contains(wp[0], wp[1], wp[2])) {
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

    /**
     * Picks the **nearest foreground laser cluster** near `(tapU, tapV)` (never latching onto a
     * distant background wall if a closer object cluster exists!).
     */
    private fun pickForegroundLaserNearTap(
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
        // Compute global nearest foreground cluster depth first so tapping slightly off the object
        // onto the wall behind it still snaps to the closer foreground object when present!
        val allZ = DoubleArray(min(count, 512))
        var allN = 0
        val step = max(1, count / allZ.size)
        var kAll = 0
        while (kAll < count && allN < allZ.size) {
            val z = ptsMm[kAll * 3 + 2].toDouble()
            if (z.isFinite() && z in 80.0..1500.0) allZ[allN++] = z
            kAll += step
        }
        val globalFgMm = if (allN >= 4) {
            allZ.sort(0, allN)
            CaptureRangeGate.nearestClusterDepthMm(allZ, allN)
        } else Double.NaN

        val maxTapDistPx = max(frameW, frameH) * 0.20f
        val maxTapD2 = maxTapDistPx * maxTapDistPx
        val nearIdx = IntArray(min(count, 256))
        var nearN = 0
        val nearZ = DoubleArray(nearIdx.size)
        for (i in 0 until count) {
            val x = ptsMm[i * 3] * 0.001
            val y = ptsMm[i * 3 + 1] * 0.001
            val z = ptsMm[i * 3 + 2] * 0.001
            if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z !in 0.08..1.50) continue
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
            val tapFgMm = CaptureRangeGate.nearestClusterDepthMm(nearZ, nearN)
            // If the tap landed on a far wall (> 14 cm behind a clear foreground object), snap to
            // the foreground object instead of locking onto the back wall!
            if (!globalFgMm.isFinite() || tapFgMm <= globalFgMm + 140.0) {
                val fgZM = tapFgMm * 0.001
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
        }

        if (!globalFgMm.isFinite()) return null
        val fgZM = globalFgMm * 0.001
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
        const val DEFAULT_BOX_SIZE_M = 0.24
        const val MIN_BOX_SIZE_M = 0.10
        const val MAX_BOX_SIZE_M = 0.90
        const val MIN_AXIS_HALF_M = 0.03
        private const val LASER_HOLD_FRAMES = 5
    }
}
