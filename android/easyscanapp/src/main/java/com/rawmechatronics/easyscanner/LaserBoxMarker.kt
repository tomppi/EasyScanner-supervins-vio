package com.rawmechatronics.easyscanner

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Live laser-sweep 3D Scan Box builder — replaces 2-angle FastSAM masking.
 *
 * While active, the user sweeps the live laser across the table/ground where the object will sit
 * (or directly over the object). Every gated 3D camera-frame laser point is transformed into the
 * gravity-aligned VIO world frame (`+Z` up), spatially deduplicated on a 5 mm voxel grid so
 * dwelling in one spot never skews the fit, and fitted with an upright 2D PCA oriented bounding
 * box:
 * - `(wx, wy, halfX, halfY, yawRad)` tightly hug the swept laser footprint (+1.5 cm XY margin).
 * - The bottom face `zBottom` snaps flat onto the laser-measured ground plane (`p05(z) - 6 mm`).
 * - Height defaults to `14 cm` for a flat ground sweep (ready for an instant upward drag on the
 *   blue `↕Z` viewfinder handle), or auto-fits the measured object height when the user sweeps
 *   over a 3D object (`zSpan >= 4 cm`).
 */
class LaserBoxMarker {

    data class Snapshot(
        val active: Boolean,
        val pointCount: Int,
        val anchor: TargetTracker3D.Anchor?,
        val tableSurface: PreScanTableSurface? = null,
    )

    private val lock = Any()
    private val voxels = HashSet<Long>(512)
    private var xs = DoubleArray(512)
    private var ys = DoubleArray(512)
    private var zs = DoubleArray(512)
    private var count = 0
    private var lastStableYawRad = 0.0
    private var hasStableYaw = false
    private var lastTableSurface: PreScanTableSurface? = null
    private var lastTableFitCount = 0

    @Volatile
    var active: Boolean = false
        private set

    @Volatile
    var latest: Snapshot = Snapshot(active = false, pointCount = 0, anchor = null)
        private set

    fun start(initialYawRad: Double = 0.0) {
        synchronized(lock) {
            voxels.clear()
            count = 0
            lastStableYawRad = if (initialYawRad.isFinite()) wrapAngle(initialYawRad) else 0.0
            hasStableYaw = initialYawRad.isFinite() && initialYawRad != 0.0
            lastTableSurface = null
            lastTableFitCount = 0
            active = true
            latest = Snapshot(active = true, pointCount = 0, anchor = null, tableSurface = null)
        }
    }

    fun stop(): Snapshot {
        synchronized(lock) {
            active = false
            val anchor = if (count >= MIN_POINTS) fitAnchorLocked() else latest.anchor
            val table = if (count >= 24) fitTableSurfaceLocked() else lastTableSurface
            lastTableSurface = table
            lastTableFitCount = count
            val cur = Snapshot(active = false, pointCount = count, anchor = anchor, tableSurface = table)
            latest = cur
            return cur
        }
    }

    fun clear() {
        synchronized(lock) {
            active = false
            voxels.clear()
            count = 0
            hasStableYaw = false
            lastStableYawRad = 0.0
            lastTableSurface = null
            lastTableFitCount = 0
            latest = Snapshot(active = false, pointCount = 0, anchor = null, tableSurface = null)
        }
    }

    /**
     * Feeds one frame of gated camera-frame laser points (`laserCamMm`, length >= `pointCount * 3`,
     * millimeters) and the camera's world pose (`pose`), returning the updated [Snapshot].
     */
    fun feedCameraLaserPoints(
        laserCamMm: FloatArray?,
        pointCount: Int,
        pose: RigidPose?,
    ): Snapshot {
        if (!active) return latest
        if (laserCamMm == null || pointCount <= 0 || pose == null || laserCamMm.size < pointCount * 3) {
            return latest
        }
        synchronized(lock) {
            if (!active) return latest
            var added = 0
            var i = 0
            while (i < pointCount && count < MAX_POINTS) {
                val lx = laserCamMm[i * 3] * 0.001
                val ly = laserCamMm[i * 3 + 1] * 0.001
                val lz = laserCamMm[i * 3 + 2] * 0.001
                if (lx.isFinite() && ly.isFinite() && lz.isFinite() &&
                    lz in MIN_CAM_DEPTH_M..MAX_CAM_DEPTH_M
                ) {
                    val wp = pose.cameraToWorld(lx, ly, lz)
                    val wx = wp[0]
                    val wy = wp[1]
                    val wz = wp[2]
                    if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                        val key = packVoxel(wx, wy, wz)
                        if (voxels.add(key)) {
                            ensureCapacity(count + 1)
                            xs[count] = wx
                            ys[count] = wy
                            zs[count] = wz
                            count++
                            added++
                        }
                    }
                }
                i++
            }
            if (added == 0) return latest
            val anchor = if (count >= MIN_POINTS) fitAnchorLocked() else null
            if (count >= 24 && (lastTableSurface == null || count - lastTableFitCount >= TABLE_REFIT_STRIDE)) {
                lastTableSurface = fitTableSurfaceLocked()
                lastTableFitCount = count
            }
            val snap = Snapshot(active = true, pointCount = count, anchor = anchor, tableSurface = lastTableSurface)
            latest = snap
            return snap
        }
    }

    /** Direct world-space point ingestion helper (useful for unit tests and replay). */
    internal fun feedWorldPoints(worldPts: DoubleArray, pointCount: Int): Snapshot {
        if (!active || pointCount <= 0 || worldPts.size < pointCount * 3) return latest
        synchronized(lock) {
            if (!active) return latest
            var added = 0
            var i = 0
            while (i < pointCount && count < MAX_POINTS) {
                val wx = worldPts[i * 3]
                val wy = worldPts[i * 3 + 1]
                val wz = worldPts[i * 3 + 2]
                if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                    val key = packVoxel(wx, wy, wz)
                    if (voxels.add(key)) {
                        ensureCapacity(count + 1)
                        xs[count] = wx
                        ys[count] = wy
                        zs[count] = wz
                        count++
                        added++
                    }
                }
                i++
            }
            if (added == 0) return latest
            val anchor = if (count >= MIN_POINTS) fitAnchorLocked() else null
            if (count >= 24 && (lastTableSurface == null || count - lastTableFitCount >= TABLE_REFIT_STRIDE)) {
                lastTableSurface = fitTableSurfaceLocked()
                lastTableFitCount = count
            }
            val snap = Snapshot(active = true, pointCount = count, anchor = anchor, tableSurface = lastTableSurface)
            latest = snap
            return snap
        }
    }

    private fun fitTableSurfaceLocked(): PreScanTableSurface? {
        val n = count
        if (n < 24) return null
        val xCopy = xs.copyOf(n)
        val yCopy = ys.copyOf(n)
        val zCopy = zs.copyOf(n)
        xCopy.sort(); yCopy.sort(); zCopy.sort()
        val medX = xCopy[n / 2]; val medY = yCopy[n / 2]; val medZ = zCopy[n / 2]
        val fx = DoubleArray(n); val fy = DoubleArray(n); val fz = DoubleArray(n)
        var fn = 0
        val r2Max = MAX_CLUSTER_XY_RADIUS_M * MAX_CLUSTER_XY_RADIUS_M
        for (i in 0 until n) {
            val dx = xs[i] - medX; val dy = ys[i] - medY; val dz = zs[i] - medZ
            if (dx * dx + dy * dy <= r2Max && kotlin.math.abs(dz) <= MAX_CLUSTER_Z_RADIUS_M) {
                fx[fn] = xs[i]; fy[fn] = ys[i]; fz[fn] = zs[i]; fn++
            }
        }
        return if (fn >= 24) {
            PreScanTableSurface.fitFromWorldPoints(fx, fy, fz, fn, fromPreScanSweep = true)
        } else {
            PreScanTableSurface.fitFromWorldPoints(xs, ys, zs, n, fromPreScanSweep = true)
        }
    }

    private fun ensureCapacity(needed: Int) {
        if (needed <= xs.size) return
        val newCap = max(needed, xs.size * 2).coerceAtMost(MAX_POINTS)
        xs = xs.copyOf(newCap)
        ys = ys.copyOf(newCap)
        zs = zs.copyOf(newCap)
    }

    private fun fitAnchorLocked(): TargetTracker3D.Anchor? {
        val n = count
        if (n < MIN_POINTS) return null

        // 1. Robust median center to reject stray background/wall sweeps far outside the target cluster.
        val xCopy = xs.copyOf(n)
        val yCopy = ys.copyOf(n)
        val zCopy = zs.copyOf(n)
        xCopy.sort()
        yCopy.sort()
        zCopy.sort()
        val medX = xCopy[n / 2]
        val medY = yCopy[n / 2]
        val medZ = zCopy[n / 2]

        val fx = DoubleArray(n)
        val fy = DoubleArray(n)
        val fz = DoubleArray(n)
        var fn = 0
        if (n >= CLUSTER_FILTER_MIN_POINTS) {
            val r2Max = MAX_CLUSTER_XY_RADIUS_M * MAX_CLUSTER_XY_RADIUS_M
            for (i in 0 until n) {
                val dx = xs[i] - medX
                val dy = ys[i] - medY
                val dz = zs[i] - medZ
                if (dx * dx + dy * dy <= r2Max && kotlin.math.abs(dz) <= MAX_CLUSTER_Z_RADIUS_M) {
                    fx[fn] = xs[i]
                    fy[fn] = ys[i]
                    fz[fn] = zs[i]
                    fn++
                }
            }
        }
        if (fn < MIN_POINTS) {
            System.arraycopy(xs, 0, fx, 0, n)
            System.arraycopy(ys, 0, fy, 0, n)
            System.arraycopy(zs, 0, fz, 0, n)
            fn = n
        }

        // 2. Gravity-aligned 2D PCA for upright OBB yaw around world +Z.
        var mx = 0.0
        var my = 0.0
        for (i in 0 until fn) {
            mx += fx[i]
            my += fy[i]
        }
        mx /= fn
        my /= fn

        var cxx = 0.0
        var cxy = 0.0
        var cyy = 0.0
        for (i in 0 until fn) {
            val dx = fx[i] - mx
            val dy = fy[i] - my
            cxx += dx * dx
            cxy += dx * dy
            cyy += dy * dy
        }
        cxx /= fn
        cxy /= fn
        cyy /= fn

        val trace = cxx + cyy
        val diff = cxx - cyy
        val disc = kotlin.math.sqrt(max(0.0, diff * diff + 4.0 * cxy * cxy))
        val lam1 = 0.5 * (trace + disc)
        val lam2 = 0.5 * (trace - disc)
        val aniso = if (lam1 > 1e-6) (lam1 - lam2) / lam1 else 0.0

        val yaw = if (aniso >= PCA_ANISOTROPY_MIN) {
            var rawYaw = 0.5 * atan2(2.0 * cxy, diff)
            // Keep yaw continuous (avoid 180-degree flips of +X / +Y gizmo arrows while sweeping).
            if (hasStableYaw) {
                val delta = wrapAngle(rawYaw - lastStableYawRad)
                if (kotlin.math.abs(delta) > PI * 0.5) {
                    rawYaw = wrapAngle(rawYaw + PI)
                }
            }
            lastStableYawRad = rawYaw
            hasStableYaw = true
            rawYaw
        } else {
            lastStableYawRad
        }

        // 3. Project into local rotated 2D frame and take robust 2%–98% extents.
        val c = cos(yaw)
        val s = sin(yaw)
        val us = DoubleArray(fn)
        val vs = DoubleArray(fn)
        val zsLocal = DoubleArray(fn)
        for (i in 0 until fn) {
            val dx = fx[i] - mx
            val dy = fy[i] - my
            us[i] = c * dx + s * dy
            vs[i] = -s * dx + c * dy
            zsLocal[i] = fz[i]
        }
        us.sort()
        vs.sort()
        zsLocal.sort()

        val uMin = percentileSorted(us, 0.02)
        val uMax = percentileSorted(us, 0.98)
        val vMin = percentileSorted(vs, 0.02)
        val vMax = percentileSorted(vs, 0.98)
        val zFloor = percentileSorted(zsLocal, 0.05)
        val zTop = percentileSorted(zsLocal, 0.98)

        val uMid = 0.5 * (uMin + uMax)
        val vMid = 0.5 * (vMin + vMax)
        val wx = mx + c * uMid - s * vMid
        val wy = my + s * uMid + c * vMid

        val maxHalf = TargetTracker3D.MAX_BOX_SIZE_M * 0.5
        val halfX = (0.5 * (uMax - uMin) + XY_PAD_M).coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, maxHalf)
        val halfY = (0.5 * (vMax - vMin) + XY_PAD_M).coerceIn(TargetTracker3D.MIN_AXIS_HALF_M, maxHalf)

        // 4. Anchor bottom face flat to the laser-measured table/ground plane.
        val zBottom = zFloor - GROUND_BELOW_PAD_M
        val zSpan = max(0.0, zTop - zFloor)
        val heightM = if (zSpan < OBJECT_HEIGHT_DETECT_M) {
            DEFAULT_GROUND_HEIGHT_M
        } else {
            ((zTop - zBottom) + TOP_PAD_M).coerceIn(MIN_HEIGHT_M, TargetTracker3D.MAX_BOX_SIZE_M)
        }
        val halfZ = heightM * 0.5
        val wz = zBottom + halfZ

        return TargetTracker3D.Anchor(
            wx = wx,
            wy = wy,
            wz = wz,
            halfX = halfX,
            halfY = halfY,
            halfZ = halfZ,
            isLaserTarget = true,
            yawRad = yaw,
        )
    }

    companion object {
        const val MIN_POINTS = 12
        const val MAX_POINTS = 4096
        const val VOXEL_M = 0.005
        const val MIN_CAM_DEPTH_M = 0.06
        const val MAX_CAM_DEPTH_M = 1.50
        const val XY_PAD_M = 0.015
        const val GROUND_BELOW_PAD_M = 0.006
        const val TOP_PAD_M = 0.015
        const val OBJECT_HEIGHT_DETECT_M = 0.04
        const val DEFAULT_GROUND_HEIGHT_M = 0.14
        const val MIN_HEIGHT_M = 0.08
        private const val CLUSTER_FILTER_MIN_POINTS = 24
        private const val MAX_CLUSTER_XY_RADIUS_M = 0.45
        private const val MAX_CLUSTER_Z_RADIUS_M = 0.50
        private const val PCA_ANISOTROPY_MIN = 0.12
        private const val TABLE_REFIT_STRIDE = 24

        internal fun packVoxel(wx: Double, wy: Double, wz: Double): Long {
            val vx = (floor(wx / VOXEL_M).toLong() + 0x100000L) and 0x1FFFFFL
            val vy = (floor(wy / VOXEL_M).toLong() + 0x100000L) and 0x1FFFFFL
            val vz = (floor(wz / VOXEL_M).toLong() + 0x100000L) and 0x1FFFFFL
            return (vx shl 42) or (vy shl 21) or vz
        }

        internal fun percentileSorted(sorted: DoubleArray, frac: Double): Double {
            if (sorted.isEmpty()) return 0.0
            val pos = frac.coerceIn(0.0, 1.0) * (sorted.size - 1)
            val lo = floor(pos).toInt().coerceIn(0, sorted.lastIndex)
            val hi = min(lo + 1, sorted.lastIndex)
            val t = pos - lo
            return sorted[lo] * (1.0 - t) + sorted[hi] * t
        }

        internal fun wrapAngle(rad: Double): Double {
            var a = rad % (2.0 * PI)
            if (a > PI) a -= 2.0 * PI
            if (a <= -PI) a += 2.0 * PI
            return a
        }
    }
}
