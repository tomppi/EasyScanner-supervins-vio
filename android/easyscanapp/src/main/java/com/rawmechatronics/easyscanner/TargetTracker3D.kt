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

        fun toJson(): org.json.JSONObject = org.json.JSONObject().apply {
            put("schema", "easyscanner.scan_box.v1")
            put("units", "m")
            put("frame", "z_up")
            put("center_m", org.json.JSONArray().apply {
                put(wx); put(wy); put(wz)
            })
            put("half_extents_m", org.json.JSONArray().apply {
                put(halfX); put(halfY); put(halfZ)
            })
            put("wx", wx)
            put("wy", wy)
            put("wz", wz)
            put("half_x", halfX)
            put("half_y", halfY)
            put("half_z", halfZ)
            put("yaw_rad", yawRad)
            put("is_laser_target", isLaserTarget)
        }
    }

    private data class CameraSpaceTarget(
        val uPx: Float,
        val vPx: Float,
        val depthM: Double,
        val halfExtentM: Double,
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

    private val stateLock = Any()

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
        get() = synchronized(stateLock) { anchor != null || camTarget != null }

    @Volatile
    var latest: FrameUpdate? = null
        private set

    /** Optional multi-view hybrid 3D rough surface mesh for laser-plane front-surface AF. */
    @Volatile
    var roughMesh: RoughMesh3D? = null
        private set

    /** Latest live 60 Hz laser-plane x rough-mesh intersection & preview projection. */
    @Volatile
    var latestMeshSlice: RoughMesh3D.FocusSliceResult? = null

    @Volatile
    var followFocusEnabled: Boolean = true

    private var smoothedDistM: Double = Double.NaN
    private var laserHoldFrames: Int = 0
    private var lastLaserBoxL: Float = Float.NaN
    private var lastLaserBoxT: Float = Float.NaN
    private var lastLaserBoxR: Float = Float.NaN
    private var lastLaserBoxB: Float = Float.NaN
    // Reusable scratch buffers guarded by [stateLock] (zero per-frame allocs in updateAnchored3D/updateCameraSpace).
    private val scratchZs = DoubleArray(512)
    private val scratchUv = DoubleArray(2)

    fun clear() = synchronized(stateLock) {
        anchor = null
        camTarget = null
        latest = null
        roughMesh = null
        latestMeshSlice = null
        smoothedDistM = Double.NaN
        laserHoldFrames = 0
        lastLaserBoxL = Float.NaN
    }

    /** Bolts a multi-view hybrid [RoughMesh3D] and its bounding box into world space. */
    fun setRoughMesh(mesh: RoughMesh3D) = synchronized(stateLock) {
        roughMesh = mesh
        latestMeshSlice = null
        setScanBoxLocked(mesh.anchor, clearMesh = false)
    }

    /** Directly bolts a pre-computed 3D Scan Box (e.g. from 2-view NPU visual hull) into world space. */
    fun setScanBox(newAnchor: Anchor, clearMesh: Boolean = true) = synchronized(stateLock) {
        setScanBoxLocked(newAnchor, clearMesh)
    }

    private fun setScanBoxLocked(newAnchor: Anchor, clearMesh: Boolean) {
        if (clearMesh) {
            roughMesh = null
            latestMeshSlice = null
        }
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
        synchronized(stateLock) {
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
                roughMesh = roughMesh?.withAnchor(updated)
                preferredBoxSizeM = updated.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
                return preferredBoxSizeM
            }
            val next = (preferredBoxSizeM * factor).coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            return setBoxSizeMLocked(next)
        }
    }

    /** Sets the 3D Scan Box full edge size in metres (clamped to `[10 cm, 90 cm]`). */
    fun setBoxSizeM(sizeM: Double): Double {
        return synchronized(stateLock) { setBoxSizeMLocked(sizeM) }
    }

    private fun setBoxSizeMLocked(sizeM: Double): Double {
        val clamped = sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
        preferredBoxSizeM = clamped
        val h = clamped * 0.5
        anchor?.let { a ->
            val updated = a.copy(halfX = h, halfY = h, halfZ = h)
            anchor = updated
            roughMesh = roughMesh?.withAnchor(updated)
        }
        camTarget?.let { ct ->
            camTarget = ct.copy(halfExtentM = h)
        }
        return clamped
    }

    /** Adjusts the 3D Scan Box size by [deltaM] (e.g. `+0.04` or `-0.04` m), preserving aspect ratio if rectangular. */
    fun adjustBoxSizeM(deltaM: Double): Double {
        synchronized(stateLock) {
            val a = anchor
            if (a != null && a.isNonCubic) {
                val curMax = a.sizeM.coerceAtLeast(MIN_BOX_SIZE_M)
                val nextMax = (curMax + deltaM).coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
                return scaleBox(nextMax / curMax)
            }
            return setBoxSizeMLocked(preferredBoxSizeM + deltaM)
        }
    }

    /**
     * Translates the locked 3D Scan Box along one of its local upright axes:
     * `axis = 0` -> local `+X` (Long), `axis = 1` -> local `+Y` (Wide), `axis = 2` -> world `+Z` (Height).
     */
    fun translateAlongLocalAxis(axis: Int, deltaM: Double): Boolean {
        synchronized(stateLock) {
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
            val dWx = next.wx - a.wx
            val dWy = next.wy - a.wy
            val dWz = next.wz - a.wz
            anchor = next
            roughMesh = roughMesh?.translated(dWx, dWy, dWz)
            return true
        }
    }

    /**
     * Resizes the locked 3D Scan Box symmetrically along one local upright axis:
     * `axis = 0` -> `halfX` (Long), `axis = 1` -> `halfY` (Wide), `axis = 2` -> `halfZ` (Height).
     * Dragging the `+axis` handle outward by `deltaM` moves that face 1-to-1 with the finger.
     */
    fun resizeAlongLocalAxis(axis: Int, deltaM: Double): Boolean {
        synchronized(stateLock) {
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
            roughMesh = roughMesh?.withAnchor(next)
            preferredBoxSizeM = next.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            return true
        }
    }

    /**
     * Adjusts ONLY the top face (`+Z`) of the 3D Scan Box while keeping the bottom face
     * (`wz - halfZ`) pinned flat on the laser-measured ground/table plane.
     * Dragging the top `↕Z` viewfinder handle up/down by `deltaM` moves the lid 1-to-1 with the finger.
     */
    fun resizeTopFaceZ(deltaM: Double): Boolean {
        synchronized(stateLock) {
            if (!deltaM.isFinite() || deltaM == 0.0) return false
            val a = anchor ?: return false
            val step = deltaM.coerceIn(-0.35, 0.35)
            val zBottom = a.wz - a.halfZ
            val minHeight = MIN_AXIS_HALF_M * 2.0
            val newHeight = (a.halfZ * 2.0 + step).coerceIn(minHeight, MAX_BOX_SIZE_M)
            val newHalfZ = newHeight * 0.5
            val next = a.copy(wz = zBottom + newHalfZ, halfZ = newHalfZ)
            anchor = next
            roughMesh = roughMesh?.withAnchor(next)
            preferredBoxSizeM = next.sizeM.coerceIn(MIN_BOX_SIZE_M, MAX_BOX_SIZE_M)
            return true
        }
    }

    /** Returns the camera-space `(zNearM, zFarM)` depth span of the locked 3D Scan Box's 8 corners. */
    fun cameraDepthSpanM(pose: RigidPose?): Pair<Double, Double>? {
        val a = synchronized(stateLock) { anchor } ?: return null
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
        synchronized(stateLock) {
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
                val dWx = nx - a.wx
                val dWy = ny - a.wy
                val dWz = nz - a.wz
                anchor = a.copy(wx = nx, wy = ny, wz = nz)
                roughMesh = roughMesh?.translated(dWx, dWy, dWz)
                smoothedDistM = newCam[2]
                return true
            }
            val ct = camTarget ?: return false
            val newDepth = (ct.depthM + deltaM).coerceIn(0.10, 1.50)
            camTarget = ct.copy(depthM = newDepth)
            smoothedDistM = newDepth
            return true
        }
    }

    /**
     * Places the 3D Scan Box from a user tap at analysis pixel `(tapU, tapV)`.
     *
     * Always prefers the **nearest foreground laser cluster** (so a wall behind the object is
     * never selected), then nearest converged metric VIO 3D landmarks inside a screen-space cone
     * around the tap when the laser is off, and offsets the box center slightly inward
     * (`+0.35 * halfExtent`) along the camera ray so the front face of the cube lands just in
     * front of the object's front surface and encapsulates the entire object behind it.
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
        dist: DoubleArray? = null,
        vioLandmarksWorldM: FloatArray? = null,
    ): FrameUpdate? {
        synchronized(stateLock) {
            if (frameW <= 0 || frameH <= 0) return null
            roughMesh = null
            latestMeshSlice = null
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
                pickForegroundLaserNearTap(clampedU, clampedV, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount, dist)
            } else null

            if (picked3D != null) {
                // Offset center slightly inward (+35% of half-extent along Z) so the front face sits
                // cleanly in front of the object and the cube encapsulates the body behind the front face.
                val zFront = picked3D[2]
                val zCenter = zFront + half * 0.35
                val scale = zCenter / zFront.coerceAtLeast(0.08)
                val xCenter = picked3D[0] * scale
                val yCenter = picked3D[1] * scale
                val uvProj = projectCamPoint(xCenter, yCenter, zCenter, effFx, effFy, effCx, effCy, dist)
                val uProj = uvProj.first.coerceIn(0f, frameW.toFloat())
                val vProj = uvProj.second.coerceIn(0f, frameH.toFloat())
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
                return updateLocked(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount, dist)
            }

            // 2. Laser-off / pre-plane fallback: 2D LASER_RAW pixels, then converged metric VIO 3D
            //    landmarks inside a screen-space cone around the tap, else fallbackDepthM.
            val nearRaw = if (laserRawPx != null && laserRawCount >= 4 && laserRawPx.size >= laserRawCount * 2) {
                pickRawLaserNearTap(clampedU, clampedV, frameW, frameH, laserRawPx, laserRawCount)
            } else null

            val lockU = nearRaw?.first ?: clampedU
            val lockV = nearRaw?.second ?: clampedV
            val isLaser = nearRaw != null

            val vioFrontM = if (pose != null && vioLandmarksWorldM != null && vioLandmarksWorldM.size >= 3) {
                pickVioLandmarkDepthNearTap(
                    lockU, lockV, frameW, frameH, effFx, effFy, effCx, effCy, pose, vioLandmarksWorldM, dist,
                )
            } else Double.NaN

            val zM: Double
            if (vioFrontM.isFinite() && vioFrontM in 0.10..1.80) {
                zM = (vioFrontM + half * 0.35).coerceIn(0.10, 1.80)
                smoothedDistM = vioFrontM
            } else {
                zM = if (fallbackDepthM.isFinite() && fallbackDepthM in 0.10..1.50) fallbackDepthM else 0.30
                smoothedDistM = zM
            }
            laserHoldFrames = 0

            if (pose != null) {
                val ray = undistortPixelToRay(lockU.toDouble(), lockV.toDouble(), effFx, effFy, effCx, effCy, dist)
                val xM = ray.first * zM
                val yM = ray.second * zM
                val wp = pose.cameraToWorld(xM, yM, zM)
                anchor = Anchor(wp[0], wp[1], wp[2], half, half, half, isLaserTarget = isLaser)
                camTarget = null
            } else {
                anchor = null
                camTarget = CameraSpaceTarget(lockU, lockV, zM, half, isLaserTarget = isLaser)
            }
            return updateLocked(frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount, dist)
        }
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
        dist: DoubleArray? = null,
        skipGizmoProjection: Boolean = false,
    ): FrameUpdate? = synchronized(stateLock) {
        updateLocked(frameW, frameH, fx, fy, cx, cy, pose, laserCamMm, laserCount, laserRawPx, laserRawCount, dist, skipGizmoProjection)
    }

    private fun updateLocked(
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        pose: RigidPose?,
        laserCamMm: FloatArray?,
        laserCount: Int,
        laserRawPx: FloatArray?,
        laserRawCount: Int,
        dist: DoubleArray?,
        skipGizmoProjection: Boolean = false,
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
                pickForegroundLaserNearTap(ct.uPx, ct.vPx, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount, dist)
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
                val ray = undistortPixelToRay(ct.uPx.toDouble(), ct.vPx.toDouble(), effFx, effFy, effCx, effCy, dist)
                xM = ray.first * zM
                yM = ray.second * zM
            }
            val wp = pose.cameraToWorld(xM, yM, zM)
            anchor = Anchor(wp[0], wp[1], wp[2], half, half, half, ct.isLaserTarget)
            camTarget = null
        }

        val a = anchor
        if (a != null && pose != null) {
            return updateAnchored3D(a, frameW, frameH, effFx, effFy, effCx, effCy, pose, laserCamMm, laserCount, dist, skipGizmoProjection)
        }
        if (a != null) {
            val prev = latest
            val distM = smoothedDistM
            val diopters = if (distM.isFinite() && distM > 0.08) (1.0 / distM).toFloat().coerceIn(0.2f, 10.0f) else Float.NaN
            val hidden = FrameUpdate(
                locked = true,
                isLaserTarget = a.isLaserTarget,
                laserInTarget = false,
                laserInTargetCount = 0,
                anchored3D = true,
                boxSizeM = a.sizeM,
                boxDimsLabel = a.dimsLabelCm(),
                cornersPx = null,
                gizmoAxesPx = null,
                gizmoStemLenM = null,
                boxLeftPx = prev?.boxLeftPx ?: 0f,
                boxTopPx = prev?.boxTopPx ?: 0f,
                boxRightPx = prev?.boxRightPx ?: 0f,
                boxBottomPx = prev?.boxBottomPx ?: 0f,
                normCx = prev?.normCx ?: 0.5f,
                normCy = prev?.normCy ?: 0.5f,
                normHalfW = prev?.normHalfW ?: 0.12f,
                normHalfH = prev?.normHalfH ?: 0.12f,
                distanceM = distM,
                focusDiopters = diopters,
                visible = false,
            )
            latest = hidden
            return hidden
        }
        val activeCam = camTarget ?: run {
            latest = null
            return null
        }
        return updateCameraSpace(activeCam, frameW, frameH, effFx, effFy, effCx, effCy, laserCamMm, laserCount, laserRawPx, laserRawCount, dist)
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
        dist: DoubleArray? = null,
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
            val cap = min(laserCount, scratchZs.size)
            val zs = scratchZs
            val step = (laserCount + cap - 1) / cap
            val uvScratch = scratchUv
            var i = 0
            while (i < laserCount) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..1.8 &&
                    abs(lz - ct.depthM) <= ct.halfExtentM * 1.2
                ) {
                    projectCamPointInto(lx, ly, lz, fx, fy, cx, cy, dist, uvScratch)
                    val u = uvScratch[0].toFloat()
                    val v = uvScratch[1].toFloat()
                    val du = u - ct.uPx; val dv = v - ct.vPx
                    if (du * du + dv * dv <= searchR2 && u in 0f..frameW.toFloat() && v in 0f..frameH.toFloat()) {
                        if (u < minU) minU = u; if (u > maxU) maxU = u
                        if (v < minV) minV = v; if (v > maxV) maxV = v
                        if (inCount < cap) zs[inCount] = lz
                        inCount++
                    }
                }
                i += step
            }
            if (inCount >= 6) {
                val nZ = min(inCount, cap)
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
        dist: DoubleArray? = null,
        skipGizmoProjection: Boolean = false,
    ): FrameUpdate {
        // Project all 8 corners of the fixed 3D Scan Box into analysis pixels (applying calibrated lens distortion).
        // Always keep 8-corner cubeL..cubeB intact for Box AF (afL..afB / visible).
        val r = pose.r
        val t = pose.t
        val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
        val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
        val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
        val tx = t[0]; val ty = t[1]; val tz = t[2]
        val uvScratch = scratchUv

        val corners = FloatArray(16)
        var allCornersInFront = true
        var cMinU = Float.POSITIVE_INFINITY; var cMaxU = Float.NEGATIVE_INFINITY
        var cMinV = Float.POSITIVE_INFINITY; var cMaxV = Float.NEGATIVE_INFINITY
        val hasYaw = a.yawRad != 0.0
        val cosY = if (hasYaw) cos(a.yawRad) else 1.0
        val sinY = if (hasYaw) sin(a.yawRad) else 0.0
        for (k in 0 until 8) {
            val lx = BOX_CORNER_SX[k] * a.halfX
            val ly = BOX_CORNER_SY[k] * a.halfY
            val lz = BOX_CORNER_SZ[k] * a.halfZ
            val wx = a.wx + cosY * lx - sinY * ly
            val wy = a.wy + sinY * lx + cosY * ly
            val wz = a.wz + lz
            val ccx = r0 * wx + r1 * wy + r2 * wz + tx
            val ccy = r3 * wx + r4 * wy + r5 * wz + ty
            val ccz = r6 * wx + r7 * wy + r8 * wz + tz
            if (!ccz.isFinite() || ccz <= 0.04) {
                allCornersInFront = false
                break
            }
            projectCamPointInto(ccx, ccy, ccz, fx, fy, cx, cy, dist, uvScratch)
            val u = uvScratch[0].toFloat()
            val v = uvScratch[1].toFloat()
            corners[k * 2] = u
            corners[k * 2 + 1] = v
            if (u < cMinU) cMinU = u; if (u > cMaxU) cMaxU = u
            if (v < cMinV) cMinV = v; if (v > cMaxV) cMaxV = v
        }

        val camCx = r0 * a.wx + r1 * a.wy + r2 * a.wz + tx
        val camCy = r3 * a.wx + r4 * a.wy + r5 * a.wz + ty
        val cz = r6 * a.wx + r7 * a.wy + r8 * a.wz + tz
        val inFront = cz.isFinite() && cz > 0.05

        // Project 3 external XYZ gizmo handle dots outside the +X, +Y, +Z faces of the box
        // (skipped when live 60 Hz OverlayView reprojection owns gizmos).
        var gizmoPx: FloatArray? = null
        var gizmoLens: FloatArray? = null
        var allGizmoInFront = false
        if (!skipGizmoProjection) {
            val stemM = (a.sizeM * 0.28).coerceIn(0.045, 0.11)
            val gp = FloatArray(12)
            allGizmoInFront = true
            for (ax in 0 until 3) {
                val rwx: Double; val rwy: Double; val rwz: Double
                val twx: Double; val twy: Double; val twz: Double
                when (ax) {
                    0 -> {
                        rwx = a.wx + cosY * a.halfX; rwy = a.wy + sinY * a.halfX; rwz = a.wz
                        twx = a.wx + cosY * (a.halfX + stemM); twy = a.wy + sinY * (a.halfX + stemM); twz = a.wz
                    }
                    1 -> {
                        rwx = a.wx - sinY * a.halfY; rwy = a.wy + cosY * a.halfY; rwz = a.wz
                        twx = a.wx - sinY * (a.halfY + stemM); twy = a.wy + cosY * (a.halfY + stemM); twz = a.wz
                    }
                    else -> {
                        rwx = a.wx; rwy = a.wy; rwz = a.wz + a.halfZ
                        twx = a.wx; twy = a.wy; twz = a.wz + a.halfZ + stemM
                    }
                }
                val crx = r0 * rwx + r1 * rwy + r2 * rwz + tx
                val cry = r3 * rwx + r4 * rwy + r5 * rwz + ty
                val crz = r6 * rwx + r7 * rwy + r8 * rwz + tz
                val ctx = r0 * twx + r1 * twy + r2 * twz + tx
                val cty = r3 * twx + r4 * twy + r5 * twz + ty
                val ctz = r6 * twx + r7 * twy + r8 * twz + tz
                if (!crz.isFinite() || crz <= 0.04 || !ctz.isFinite() || ctz <= 0.04) {
                    allGizmoInFront = false
                    break
                }
                projectCamPointInto(crx, cry, crz, fx, fy, cx, cy, dist, uvScratch)
                gp[ax * 4] = uvScratch[0].toFloat()
                gp[ax * 4 + 1] = uvScratch[1].toFloat()
                projectCamPointInto(ctx, cty, ctz, fx, fy, cx, cy, dist, uvScratch)
                gp[ax * 4 + 2] = uvScratch[0].toFloat()
                gp[ax * 4 + 3] = uvScratch[1].toFloat()
            }
            if (allGizmoInFront) {
                gizmoPx = gp
                val sF = stemM.toFloat()
                gizmoLens = floatArrayOf(sF, sF, sF)
            }
        }
        val projU: Float
        val projV: Float
        if (inFront) {
            projectCamPointInto(camCx, camCy, cz, fx, fy, cx, cy, dist, uvScratch)
            projU = uvScratch[0].toFloat()
            projV = uvScratch[1].toFloat()
        } else {
            projU = frameW * 0.5f
            projV = frameH * 0.5f
        }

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
            val cap = min(laserCount, scratchZs.size)
            val zs = scratchZs
            val step = (laserCount + cap - 1) / cap
            val fwF = frameW.toFloat()
            val fhF = frameH.toFloat()
            var i = 0
            while (i < laserCount) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() && lz in 0.06..2.0) {
                    val dx = lx - tx
                    val dy = ly - ty
                    val dz = lz - tz
                    val wz = r2 * dx + r5 * dy + r8 * dz
                    if (abs(wz - a.wz) <= a.halfZ) {
                        val wx = r0 * dx + r3 * dy + r6 * dz
                        val wy = r1 * dx + r4 * dy + r7 * dz
                        val bdx = wx - a.wx
                        val bdy = wy - a.wy
                        val insideXy = if (!hasYaw) {
                            abs(bdx) <= a.halfX && abs(bdy) <= a.halfY
                        } else {
                            abs(cosY * bdx + sinY * bdy) <= a.halfX &&
                                abs(-sinY * bdx + cosY * bdy) <= a.halfY
                        }
                        if (insideXy) {
                            projectCamPointInto(lx, ly, lz, fx, fy, cx, cy, dist, uvScratch)
                            val u = uvScratch[0].toFloat()
                            val v = uvScratch[1].toFloat()
                            if (u in 0f..fwF && v in 0f..fhF) {
                                if (u < laserMinU) laserMinU = u; if (u > laserMaxU) laserMaxU = u
                                if (v < laserMinV) laserMinV = v; if (v > laserMaxV) laserMaxV = v
                                if (inCount < cap) zs[inCount] = lz
                                inCount++
                            }
                        }
                    }
                }
                i += step
            }
            if (inCount >= 6) {
                val nZ = min(inCount, cap)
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
        val a = synchronized(stateLock) { anchor } ?: return -1
        if (pose == null || srcCount <= 0) return -1
        val r = pose.r
        val t = pose.t
        val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
        val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
        val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
        val tx = t[0]; val ty = t[1]; val tz = t[2]
        val hasYaw = a.yawRad != 0.0
        val cosY = if (hasYaw) cos(a.yawRad) else 1.0
        val sinY = if (hasYaw) sin(a.yawRad) else 0.0
        var kept = 0
        for (i in 0 until srcCount) {
            val b = srcOffset + i * 3
            val xm = srcMm[b] * 0.001
            val ym = srcMm[b + 1] * 0.001
            val zm = srcMm[b + 2] * 0.001
            if (!xm.isFinite() || !ym.isFinite() || !zm.isFinite() || zm < 0.05) continue
            val dx = xm - tx
            val dy = ym - ty
            val dz = zm - tz
            val wz = r2 * dx + r5 * dy + r8 * dz
            if (abs(wz - a.wz) > a.halfZ) continue
            val wx = r0 * dx + r3 * dy + r6 * dz
            val wy = r1 * dx + r4 * dy + r7 * dz
            val bdx = wx - a.wx
            val bdy = wy - a.wy
            val insideXy = if (!hasYaw) {
                abs(bdx) <= a.halfX && abs(bdy) <= a.halfY
            } else {
                abs(cosY * bdx + sinY * bdy) <= a.halfX &&
                    abs(-sinY * bdx + cosY * bdy) <= a.halfY
            }
            if (insideXy) {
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
     * Snaps a laser-off tap to the nearest foreground metric depth (m) among converged VIO world
     * 3D landmarks projecting inside a screen-space cone around `(tapU, tapV)`.
     * Returns `Double.NaN` if no valid landmark lands in the cone.
     */
    private fun pickVioLandmarkDepthNearTap(
        tapU: Float,
        tapV: Float,
        frameW: Int,
        frameH: Int,
        fx: Double,
        fy: Double,
        cx: Double,
        cy: Double,
        pose: RigidPose,
        landmarksWorldM: FloatArray,
        dist: DoubleArray?,
    ): Double {
        val count = landmarksWorldM.size / 3
        if (count <= 0) return Double.NaN
        val coneR = max(frameW, frameH) * 0.14f
        val coneR2 = coneR * coneR
        val zs = DoubleArray(min(count, 256))
        var n = 0
        val uvScratch = DoubleArray(2)
        val step = if (count > zs.size) (count + zs.size - 1) / zs.size else 1
        var i = 0
        while (i < count) {
            val b = i * 3
            val wx = landmarksWorldM[b].toDouble()
            val wy = landmarksWorldM[b + 1].toDouble()
            val wz = landmarksWorldM[b + 2].toDouble()
            if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                val cc = pose.worldToCamera(wx, wy, wz)
                val zc = cc[2]
                if (zc.isFinite() && zc in 0.10..1.80) {
                    projectCamPointInto(cc[0], cc[1], zc, fx, fy, cx, cy, dist, uvScratch)
                    val u = uvScratch[0].toFloat()
                    val v = uvScratch[1].toFloat()
                    if (u.isFinite() && v.isFinite()) {
                        val du = u - tapU
                        val dv = v - tapV
                        if (du * du + dv * dv <= coneR2 && n < zs.size) {
                            zs[n++] = zc
                        }
                    }
                }
            }
            i += step
        }
        if (n == 0) return Double.NaN
        zs.sort(0, n)
        if (n == 1) return zs[0]
        if (n == 2) return if (abs(zs[1] - zs[0]) <= 0.12) 0.5 * (zs[0] + zs[1]) else zs[0]
        // Nearest foreground cluster inside the tap cone (rejects single near outliers & far walls).
        val minCluster = if (n >= 6) max(3, n / 4) else 2
        var j = 0
        for (idx in 0 until n) {
            val z0 = zs[idx]
            val limit = z0 + max(0.06, z0 * 0.18)
            if (j < idx) j = idx
            while (j < n && zs[j] <= limit) j++
            val len = j - idx
            if (len >= minCluster) {
                return zs[idx + len / 2]
            }
        }
        return zs[n / 4]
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
        dist: DoubleArray? = null,
    ): DoubleArray? {
        // Compute global nearest foreground cluster depth first so tapping slightly off the object
        // onto the wall behind it still snaps to the closer foreground object when present!
        val allCap = min(count, 512)
        val allZ = DoubleArray(allCap)
        var allN = 0
        val step = (count + allCap - 1) / allCap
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
        val nearCap = min(count, 256)
        val nearIdx = IntArray(nearCap)
        var nearN = 0
        val nearZ = DoubleArray(nearCap)
        val nearStep = (count + nearCap - 1) / nearCap
        val uvScratch = DoubleArray(2)
        var i = 0
        while (i < count) {
            val x = ptsMm[i * 3] * 0.001
            val y = ptsMm[i * 3 + 1] * 0.001
            val z = ptsMm[i * 3 + 2] * 0.001
            if (x.isFinite() && y.isFinite() && z.isFinite() && z in 0.08..1.50) {
                projectCamPointInto(x, y, z, fx, fy, cx, cy, dist, uvScratch)
                val u = uvScratch[0].toFloat()
                val v = uvScratch[1].toFloat()
                val du = u - tapU
                val dv = v - tapV
                if (du * du + dv * dv <= maxTapD2 && nearN < nearIdx.size) {
                    nearIdx[nearN] = i
                    nearZ[nearN] = z * 1000.0
                    nearN++
                }
            }
            i += nearStep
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
                    val idx = nearIdx[k]
                    val z = ptsMm[idx * 3 + 2] * 0.001
                    if (abs(z - fgZM) <= 0.08) {
                        sx += ptsMm[idx * 3] * 0.001
                        sy += ptsMm[idx * 3 + 1] * 0.001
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

        /** Allocation-free camera-space 3D `(x, y, z)` -> distorted pixel `(outUv[0], outUv[1])`. */
        internal fun projectCamPointInto(
            x: Double,
            y: Double,
            z: Double,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            dist: DoubleArray?,
            outUv: DoubleArray,
        ) {
            val xn = x / z
            val yn = y / z
            if (dist == null || dist.isEmpty()) {
                outUv[0] = fx * xn + cx
                outUv[1] = fy * yn + cy
                return
            }
            val k1 = dist.getOrElse(0) { 0.0 }
            val k2 = dist.getOrElse(1) { 0.0 }
            val p1 = dist.getOrElse(2) { 0.0 }
            val p2 = dist.getOrElse(3) { 0.0 }
            val k3 = dist.getOrElse(4) { 0.0 }
            if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0 && k3 == 0.0) {
                outUv[0] = fx * xn + cx
                outUv[1] = fy * yn + cy
                return
            }
            val r2 = (xn * xn + yn * yn).coerceAtMost(2.5)
            val r4 = r2 * r2
            val rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2).coerceIn(0.6, 1.4)
            val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            outUv[0] = fx * xd + cx
            outUv[1] = fy * yd + cy
        }

        /** Projects a camera-space 3D point `(x, y, z)` to distorted analysis pixel `(u, v)`. */
        internal fun projectCamPoint(
            x: Double,
            y: Double,
            z: Double,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            dist: DoubleArray?,
        ): Pair<Float, Float> {
            val out = DoubleArray(2)
            projectCamPointInto(x, y, z, fx, fy, cx, cy, dist, out)
            return out[0].toFloat() to out[1].toFloat()
        }

        /** Undistorts a tapped pixel `(u, v)` back to a pinhole normalized camera ray `(x/z, y/z)`. */
        internal fun undistortPixelToRay(
            u: Double,
            v: Double,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            dist: DoubleArray?,
        ): Pair<Double, Double> {
            val xd = (u - cx) / fx
            val yd = (v - cy) / fy
            if (dist == null || dist.isEmpty()) return xd to yd
            val k1 = dist.getOrElse(0) { 0.0 }
            val k2 = dist.getOrElse(1) { 0.0 }
            val p1 = dist.getOrElse(2) { 0.0 }
            val p2 = dist.getOrElse(3) { 0.0 }
            val k3 = dist.getOrElse(4) { 0.0 }
            if (k1 == 0.0 && k2 == 0.0 && p1 == 0.0 && p2 == 0.0 && k3 == 0.0) return xd to yd
            var x = xd
            var y = yd
            for (iter in 0 until 5) {
                val r2 = (x * x + y * y).coerceAtMost(2.5)
                val r4 = r2 * r2
                val rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r4 * r2).coerceIn(0.6, 1.4)
                val dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
                val dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
                x = (xd - dx) / rad
                y = (yd - dy) / rad
            }
            return x to y
        }

        private val BOX_CORNER_SX = doubleArrayOf(-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0)
        private val BOX_CORNER_SY = doubleArrayOf(-1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0)
        private val BOX_CORNER_SZ = doubleArrayOf(-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0)
        // 12 edges: 0..3 bottom ring, 4..7 vertical pillars, 8..11 top ring.
        internal val BOX_EDGE_A = intArrayOf(0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7)
        internal val BOX_EDGE_B = intArrayOf(1, 2, 3, 0, 4, 5, 6, 7, 5, 6, 7, 4)

        /**
         * Zero-GC 60 Hz reprojection of a world-locked [Anchor] at a live IMU-propagated Wide
         * camera [pose].
         *
         * Writes:
         * - [outCorners16]: all 8 projected corners when every corner is in front of the near plane.
         * - [outClippedEdges48]: up to 12 near-plane-clipped 3D edges (`[x0,y0,x1,y1]` per edge,
         *   top-ring flag bit in [outEdgeTopMask]) when 1..7 corners are behind `z = 0.05 m`, so
         *   leaning close to the object NEVER snaps the 3D cube back to a jumpy 2D box.
         * - [outGizmo12] / [outGizmoLens3]: external +X/+Y/+Z face handle dots.
         *
         * Returns a bitmask:
         * - bit 0 (`1`): all 8 corners valid in [outCorners16]
         * - bit 1 (`2`): gizmo handles valid in [outGizmo12]
         * - bits 8..15: number of valid clipped 3D edges written to [outClippedEdges48] (`0..12`).
         */
        internal fun projectAnchorLive60Hz(
            a: Anchor,
            pose: RigidPose,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            dist: DoubleArray?,
            outCorners16: FloatArray,
            outClippedEdges48: FloatArray,
            outEdgeIsTop12: BooleanArray,
            outGizmo12: FloatArray,
            outGizmoLens3: FloatArray,
        ): Int {
            if (fx <= 10.0 || fy <= 10.0) return 0
            val r = pose.r
            val t = pose.t
            val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
            val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
            val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
            val tx = t[0]; val ty = t[1]; val tz = t[2]
            val cosY = cos(a.yawRad)
            val sinY = sin(a.yawRad)
            val camX = DoubleArray(8)
            val camY = DoubleArray(8)
            val camZ = DoubleArray(8)
            val uv = DoubleArray(2)
            var allInFront = true
            val nearZ = 0.05
            for (k in 0 until 8) {
                val lx = BOX_CORNER_SX[k] * a.halfX
                val ly = BOX_CORNER_SY[k] * a.halfY
                val lz = BOX_CORNER_SZ[k] * a.halfZ
                val wx = a.wx + cosY * lx - sinY * ly
                val wy = a.wy + sinY * lx + cosY * ly
                val wz = a.wz + lz
                val ccx = r0 * wx + r1 * wy + r2 * wz + tx
                val ccy = r3 * wx + r4 * wy + r5 * wz + ty
                val ccz = r6 * wx + r7 * wy + r8 * wz + tz
                camX[k] = ccx
                camY[k] = ccy
                camZ[k] = ccz
                if (!ccz.isFinite() || ccz <= nearZ) {
                    allInFront = false
                } else {
                    projectCamPointInto(ccx, ccy, ccz, fx, fy, cx, cy, dist, uv)
                    outCorners16[k * 2] = uv[0].toFloat()
                    outCorners16[k * 2 + 1] = uv[1].toFloat()
                }
            }

            var flags = 0
            if (allInFront) {
                flags = flags or 1
            } else {
                var edgeCnt = 0
                for (e in 0 until 12) {
                    val ia = BOX_EDGE_A[e]
                    val ib = BOX_EDGE_B[e]
                    val za = camZ[ia]
                    val zb = camZ[ib]
                    if (!za.isFinite() || !zb.isFinite()) continue
                    val aIn = za > nearZ
                    val bIn = zb > nearZ
                    if (!aIn && !bIn) continue
                    val x0: Double; val y0: Double; val z0: Double
                    val x1: Double; val y1: Double; val z1: Double
                    if (aIn && bIn) {
                        x0 = camX[ia]; y0 = camY[ia]; z0 = za
                        x1 = camX[ib]; y1 = camY[ib]; z1 = zb
                    } else if (aIn) {
                        val t = ((nearZ - za) / (zb - za)).coerceIn(0.0, 1.0)
                        x0 = camX[ia]; y0 = camY[ia]; z0 = za
                        x1 = camX[ia] + t * (camX[ib] - camX[ia])
                        y1 = camY[ia] + t * (camY[ib] - camY[ia])
                        z1 = nearZ
                    } else {
                        val t = ((nearZ - zb) / (za - zb)).coerceIn(0.0, 1.0)
                        x0 = camX[ib] + t * (camX[ia] - camX[ib])
                        y0 = camY[ib] + t * (camY[ia] - camY[ib])
                        z0 = nearZ
                        x1 = camX[ib]; y1 = camY[ib]; z1 = zb
                    }
                    projectCamPointInto(x0, y0, z0, fx, fy, cx, cy, dist, uv)
                    val u0 = uv[0].toFloat(); val v0 = uv[1].toFloat()
                    projectCamPointInto(x1, y1, z1, fx, fy, cx, cy, dist, uv)
                    val u1 = uv[0].toFloat(); val v1 = uv[1].toFloat()
                    if (u0.isFinite() && v0.isFinite() && u1.isFinite() && v1.isFinite()) {
                        val off = edgeCnt * 4
                        outClippedEdges48[off] = u0
                        outClippedEdges48[off + 1] = v0
                        outClippedEdges48[off + 2] = u1
                        outClippedEdges48[off + 3] = v1
                        outEdgeIsTop12[edgeCnt] = e >= 8
                        edgeCnt++
                    }
                }
                flags = flags or (edgeCnt shl 8)
            }

            // External +X, +Y, +Z gizmo handles
            val stemM = (a.sizeM * 0.28).coerceIn(0.045, 0.11)
            outGizmoLens3[0] = stemM.toFloat()
            outGizmoLens3[1] = stemM.toFloat()
            outGizmoLens3[2] = stemM.toFloat()
            var gizmoOk = true
            for (ax in 0 until 3) {
                val rwx = when (ax) { 0 -> a.wx + cosY * a.halfX; 1 -> a.wx - sinY * a.halfY; else -> a.wx }
                val rwy = when (ax) { 0 -> a.wy + sinY * a.halfX; 1 -> a.wy + cosY * a.halfY; else -> a.wy }
                val rwz = when (ax) { 2 -> a.wz + a.halfZ; else -> a.wz }
                val twx = when (ax) { 0 -> a.wx + cosY * (a.halfX + stemM); 1 -> a.wx - sinY * (a.halfY + stemM); else -> a.wx }
                val twy = when (ax) { 0 -> a.wy + sinY * (a.halfX + stemM); 1 -> a.wy + cosY * (a.halfY + stemM); else -> a.wy }
                val twz = when (ax) { 2 -> a.wz + a.halfZ + stemM; else -> a.wz }
                val crx = r0 * rwx + r1 * rwy + r2 * rwz + tx
                val cry = r3 * rwx + r4 * rwy + r5 * rwz + ty
                val crz = r6 * rwx + r7 * rwy + r8 * rwz + tz
                val ctx = r0 * twx + r1 * twy + r2 * twz + tx
                val cty = r3 * twx + r4 * twy + r5 * twz + ty
                val ctz = r6 * twx + r7 * twy + r8 * twz + tz
                if (!crz.isFinite() || crz <= nearZ || !ctz.isFinite() || ctz <= nearZ) {
                    gizmoOk = false
                    break
                }
                projectCamPointInto(crx, cry, crz, fx, fy, cx, cy, dist, uv)
                outGizmo12[ax * 4] = uv[0].toFloat()
                outGizmo12[ax * 4 + 1] = uv[1].toFloat()
                projectCamPointInto(ctx, cty, ctz, fx, fy, cx, cy, dist, uv)
                outGizmo12[ax * 4 + 2] = uv[0].toFloat()
                outGizmo12[ax * 4 + 3] = uv[1].toFloat()
            }
            if (gizmoOk) flags = flags or 2
            return flags
        }

        /**
         * Projects the locked 3D Scan Box expanded by [pad3dM] on every face into Wide `[w x h]`
         * pixel bounds (+ [padPx] 2D motion margin) for zero-loss laser ROI cropping.
         *
         * Returns:
         * - `1`: valid tight ROI written to [outRect4] (`[x0, y0, x1, y1]`, `< 85%` of frame area)
         * - `0`: box is completely behind the camera or outside the frame (skip laser scan)
         * - `-1`: box fills `>= 85%` of frame or camera is inside expanded box (use full-frame scan)
         */
        internal fun projectPaddedBoxBounds(
            a: Anchor,
            pose: RigidPose,
            fx: Double,
            fy: Double,
            cx: Double,
            cy: Double,
            dist: DoubleArray?,
            w: Int,
            h: Int,
            pad3dM: Double,
            padPx: Int,
            outRect4: IntArray,
            outDepthMm2: DoubleArray? = null,
        ): Int {
            if (outDepthMm2 != null && outDepthMm2.size >= 2) {
                outDepthMm2[0] = 0.0
                outDepthMm2[1] = 0.0
            }
            if (fx <= 10.0 || fy <= 10.0 || w <= 0 || h <= 0 || outRect4.size < 4) return -1
            val cosY = cos(a.yawRad)
            val sinY = sin(a.yawRad)
            val hx = a.halfX + pad3dM
            val hy = a.halfY + pad3dM
            val hz = a.halfZ + pad3dM

            val r = pose.r
            val t = pose.t
            val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
            val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
            val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
            val tx = t[0]; val ty = t[1]; val tz = t[2]

            // If the camera optical center is inside the expanded 3D box, fall back to full frame.
            val camPosX = -(r0 * tx + r3 * ty + r6 * tz)
            val camPosY = -(r1 * tx + r4 * ty + r7 * tz)
            val camPosZ = -(r2 * tx + r5 * ty + r8 * tz)
            val dcx = camPosX - a.wx
            val dcy = camPosY - a.wy
            val dcz = camPosZ - a.wz
            val clx = cosY * dcx + sinY * dcy
            val cly = -sinY * dcx + cosY * dcy
            if (kotlin.math.abs(clx) <= hx && kotlin.math.abs(cly) <= hy && kotlin.math.abs(dcz) <= hz) {
                return -1
            }

            val camX = DoubleArray(8)
            val camY = DoubleArray(8)
            val camZ = DoubleArray(8)
            for (k in 0 until 8) {
                val lx = BOX_CORNER_SX[k] * hx
                val ly = BOX_CORNER_SY[k] * hy
                val lz = BOX_CORNER_SZ[k] * hz
                val wx = a.wx + cosY * lx - sinY * ly
                val wy = a.wy + sinY * lx + cosY * ly
                val wz = a.wz + lz
                camX[k] = r0 * wx + r1 * wy + r2 * wz + tx
                camY[k] = r3 * wx + r4 * wy + r5 * wz + ty
                camZ[k] = r6 * wx + r7 * wy + r8 * wz + tz
            }

            val nearZ = 0.05
            if (outDepthMm2 != null && outDepthMm2.size >= 2) {
                var minZ = Double.POSITIVE_INFINITY
                var maxZ = Double.NEGATIVE_INFINITY
                for (k in 0 until 8) {
                    val zk = camZ[k]
                    if (zk.isFinite()) {
                        if (zk < minZ) minZ = zk
                        if (zk > maxZ) maxZ = zk
                    }
                }
                if (minZ.isFinite() && maxZ.isFinite() && maxZ > nearZ) {
                    outDepthMm2[0] = minZ.coerceAtLeast(nearZ) * 1000.0
                    outDepthMm2[1] = maxZ * 1000.0
                }
            }
            var minU = Double.POSITIVE_INFINITY
            var minV = Double.POSITIVE_INFINITY
            var maxU = Double.NEGATIVE_INFINITY
            var maxV = Double.NEGATIVE_INFINITY
            var any = false
            val uv = DoubleArray(2)
            for (e in 0 until 12) {
                val ia = BOX_EDGE_A[e]
                val ib = BOX_EDGE_B[e]
                val za = camZ[ia]
                val zb = camZ[ib]
                if (!za.isFinite() || !zb.isFinite()) continue
                val aIn = za > nearZ
                val bIn = zb > nearZ
                if (!aIn && !bIn) continue
                val x0: Double; val y0: Double; val z0: Double
                val x1: Double; val y1: Double; val z1: Double
                if (aIn && bIn) {
                    x0 = camX[ia]; y0 = camY[ia]; z0 = za
                    x1 = camX[ib]; y1 = camY[ib]; z1 = zb
                } else if (aIn) {
                    val t = ((nearZ - za) / (zb - za)).coerceIn(0.0, 1.0)
                    x0 = camX[ia]; y0 = camY[ia]; z0 = za
                    x1 = camX[ia] + t * (camX[ib] - camX[ia])
                    y1 = camY[ia] + t * (camY[ib] - camY[ia])
                    z1 = nearZ
                } else {
                    val t = ((nearZ - zb) / (za - zb)).coerceIn(0.0, 1.0)
                    x0 = camX[ib] + t * (camX[ia] - camX[ib])
                    y0 = camY[ib] + t * (camY[ia] - camY[ib])
                    z0 = nearZ
                    x1 = camX[ib]; y1 = camY[ib]; z1 = zb
                }
                // Sample endpoints plus 3 interior points (t = 0.25, 0.5, 0.75) so radial barrel
                // distortion bowing along long close-range 3D edges never gets clipped out of the ROI.
                for (stepIdx in 0..4) {
                    val t = stepIdx * 0.25
                    val px = x0 + t * (x1 - x0)
                    val py = y0 + t * (y1 - y0)
                    val pz = z0 + t * (z1 - z0)
                    projectCamPointInto(px, py, pz, fx, fy, cx, cy, dist, uv)
                    if (uv[0].isFinite() && uv[1].isFinite()) {
                        if (uv[0] < minU) minU = uv[0]
                        if (uv[0] > maxU) maxU = uv[0]
                        if (uv[1] < minV) minV = uv[1]
                        if (uv[1] > maxV) maxV = uv[1]
                        any = true
                    }
                }
            }
            if (!any) return 0
            val x0 = (kotlin.math.floor(minU).toInt() - padPx).coerceIn(0, w)
            val y0 = (kotlin.math.floor(minV).toInt() - padPx).coerceIn(0, h)
            val x1 = (kotlin.math.ceil(maxU).toInt() + padPx).coerceIn(x0, w)
            val y1 = (kotlin.math.ceil(maxV).toInt() + padPx).coerceIn(y0, h)
            val rw = x1 - x0
            val rh = y1 - y0
            if (rw <= 8 || rh <= 8) return 0
            val roiArea = rw.toLong() * rh.toLong()
            val fullArea = w.toLong() * h.toLong()
            if (roiArea * 100L >= fullArea * 85L) return -1
            outRect4[0] = x0
            outRect4[1] = y0
            outRect4[2] = x1
            outRect4[3] = y1
            return 1
        }
    }
}
