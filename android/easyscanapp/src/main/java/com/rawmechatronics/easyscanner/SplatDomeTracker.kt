package com.rawmechatronics.easyscanner

import kotlin.math.PI
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * 3-Ring + Zenith 3D Splat Dome Coverage Tracker (25 sectors total):
 *   - Cell `0`     : Zenith / top-down (`elevation >= 72°`)
 *   - Cells `1..8` : High ring (`48° <= elevation < 72°`, 8 × 45° azimuth sectors)
 *   - Cells `9..16`: Mid ring (`20° <= elevation < 48°`, 8 × 45° azimuth sectors)
 *   - Cells `17..24`: Low ring (`elevation < 20°`, 8 × 45° azimuth sectors)
 *
 * Anchors around the locked 3D Scan Box / Rough Mesh center when present, or automatically
 * initializes a soft object center on the first captured photo using the camera optical axis
 * and physical lens focus distance (`camPos + lookDir * focusDistM`).
 */
class SplatDomeTracker {

    data class Snapshot(
        val title: String,
        val subtitle: String,
        val telemetry: String,
        /** Per-cell photo count (`size == 25`: 0 = zenith, 1..8 = high, 9..16 = mid, 17..24 = low). */
        val cellCounts: IntArray,
        /** Live normalized polar position on the dome disk (`-1..+1`), or `NaN`. */
        val liveX: Float,
        val liveY: Float,
        /** Live elevation angle above horizon in degrees (`0..90`), or `NaN`. */
        val liveElevDeg: Float,
        /** Live distance to target center in metres, or `NaN`. */
        val liveDistM: Float,
        val poseValid: Boolean,
        /** Recommended next uncovered cell (`0..24`), or `-1` when dome is 100% covered. */
        val targetCell: Int,
        val coveredCells: Int,
        val totalCells: Int = TOTAL_CELLS,
        val lowCovered: Int,
        val midCovered: Int,
        val highTopCovered: Int,
        val progressFrac: Float,
    )

    private val lock = Any()
    private val counts = IntArray(TOTAL_CELLS)
    private var anchorCenterW: DoubleArray? = null
    private var anchorLockedExplicit: Boolean = false
    private var liveX: Float = Float.NaN
    private var liveY: Float = Float.NaN
    private var liveElevDeg: Float = Float.NaN
    private var liveDistM: Float = Float.NaN
    private var poseValid: Boolean = false
    private var telemetryLine: String = ""

    fun reset(explicitTargetCenterW: DoubleArray? = null) = synchronized(lock) {
        counts.fill(0)
        if (explicitTargetCenterW != null && explicitTargetCenterW.size >= 3 && explicitTargetCenterW.all(Double::isFinite)) {
            anchorCenterW = doubleArrayOf(explicitTargetCenterW[0], explicitTargetCenterW[1], explicitTargetCenterW[2])
            anchorLockedExplicit = true
        } else {
            anchorCenterW = null
            anchorLockedExplicit = false
        }
        liveX = Float.NaN
        liveY = Float.NaN
        liveElevDeg = Float.NaN
        liveDistM = Float.NaN
        poseValid = false
        telemetryLine = ""
    }

    /** Updates the explicit 3D box/target center (e.g. if the user nudged or locked the box). */
    fun setTargetCenter(centerW: DoubleArray?) = synchronized(lock) {
        if (centerW != null && centerW.size >= 3 && centerW.all(Double::isFinite)) {
            anchorCenterW = doubleArrayOf(centerW[0], centerW[1], centerW[2])
            anchorLockedExplicit = true
        }
    }

    fun setTelemetry(line: String) = synchronized(lock) {
        telemetryLine = line
    }

    /** Returns the current anchor center (world metres), or `null` if not anchored yet. */
    fun currentTargetCenter(): DoubleArray? = synchronized(lock) {
        anchorCenterW?.copyOf()
    }

    /**
     * Ensures an anchor center exists using [pose] + [focusDiopters] (`1/D` clamped to `0.25..2.0 m`,
     * fallback `0.50 m`) if no explicit 3D Scan Box center was set.
     */
    fun ensureAnchorFromPose(pose: RigidPose, focusDiopters: Float = Float.NaN): DoubleArray = synchronized(lock) {
        val existing = anchorCenterW
        if (existing != null) return existing.copyOf()
        val camPos = pose.cameraCentre()
        // Row 2 of world->camera rotation R is camera optical axis (+Z) in world coordinates.
        val lx = pose.r[6]
        val ly = pose.r[7]
        val lz = pose.r[8]
        val lNorm = sqrt(lx * lx + ly * ly + lz * lz).coerceAtLeast(1e-6)
        val focusDistM = if (focusDiopters.isFinite() && focusDiopters > 0.25f) {
            (1.0 / focusDiopters.toDouble()).coerceIn(0.25, 2.0)
        } else {
            0.50
        }
        val c = doubleArrayOf(
            camPos[0] + (lx / lNorm) * focusDistM,
            camPos[1] + (ly / lNorm) * focusDistM,
            camPos[2] + (lz / lNorm) * focusDistM,
        )
        anchorCenterW = c
        c.copyOf()
    }

    /**
     * Updates live camera cursor on the 3-ring dome from [pose] (world->camera [RigidPose], Z-up).
     * When [recordShot] is true, increments the sector count and returns the recorded cell index (`0..24`).
     */
    fun updateFromPose(
        pose: RigidPose?,
        recordShot: Boolean = false,
        focusDiopters: Float = Float.NaN,
    ): Int = synchronized(lock) {
        if (pose == null) {
            poseValid = false
            return -1
        }
        val center = anchorCenterW ?: if (recordShot) {
            ensureAnchorFromPose(pose, focusDiopters)
        } else {
            // Preview cursor around an initial provisional point ahead of camera until first shot anchors it.
            val camPos = pose.cameraCentre()
            val d = if (focusDiopters.isFinite() && focusDiopters > 0.25f) {
                (1.0 / focusDiopters.toDouble()).coerceIn(0.25, 2.0)
            } else 0.50
            doubleArrayOf(camPos[0] + pose.r[6] * d, camPos[1] + pose.r[7] * d, camPos[2] + pose.r[8] * d)
        }
        val camPos = pose.cameraCentre()
        val dx = camPos[0] - center[0]
        val dy = camPos[1] - center[1]
        val dz = camPos[2] - center[2]
        val dist = sqrt(dx * dx + dy * dy + dz * dz)
        if (!dist.isFinite() || dist < 0.03) {
            poseValid = false
            return -1
        }
        val horiz = hypot(dx, dy)
        val elevDeg = Math.toDegrees(atan2(dz, horiz))
        val azimRad = atan2(dy, dx)
        val azimDeg = ((Math.toDegrees(azimRad) % 360.0) + 360.0) % 360.0

        val cell = cellForAngles(elevDeg, azimDeg)
        val clampedElev = elevDeg.coerceIn(0.0, 90.0)
        // Map elevation 90° (zenith) -> r=0, 0° (horizon) -> r=1.0
        val rNorm = ((90.0 - clampedElev) / 90.0).coerceIn(0.0, 1.0)
        liveX = (rNorm * cos(azimRad)).toFloat()
        liveY = (rNorm * sin(azimRad)).toFloat()
        liveElevDeg = elevDeg.toFloat()
        liveDistM = dist.toFloat()
        poseValid = true

        if (recordShot && cell in 0 until TOTAL_CELLS) {
            counts[cell]++
        }
        cell
    }

    /** Distance from [pose] camera center to the current anchor center (metres), or `Double.NaN`. */
    fun distanceToTargetM(pose: RigidPose?): Double = synchronized(lock) {
        val c = anchorCenterW ?: return Double.NaN
        if (pose == null) return Double.NaN
        val p = pose.cameraCentre()
        val dx = p[0] - c[0]
        val dy = p[1] - c[1]
        val dz = p[2] - c[2]
        val d = sqrt(dx * dx + dy * dy + dz * dz)
        if (d.isFinite() && d > 0.03) d else Double.NaN
    }

    fun coveredCount(): Int = synchronized(lock) { counts.count { it > 0 } }

    fun snapshot(): Snapshot = synchronized(lock) {
        var lowCov = 0
        var midCov = 0
        var highTopCov = 0
        if (counts[0] > 0) highTopCov++
        for (i in 1..8) if (counts[i] > 0) highTopCov++
        for (i in 9..16) if (counts[i] > 0) midCov++
        for (i in 17..24) if (counts[i] > 0) lowCov++
        val totalCov = lowCov + midCov + highTopCov

        // Recommend next uncovered cell prioritizing Mid -> Low -> High -> Zenith so users build
        // a solid loop-closed equator before tilting up over the top.
        val targetCell = pickRecommendedCell(counts)
        val hint = when {
            totalCov >= TOTAL_CELLS -> "Dome 25/25 complete!"
            midCov < 8 -> "Mid $midCov/8 · Orbit 360°"
            lowCov < 8 -> "Low $lowCov/8 · Orbit eye-level"
            highTopCov < 9 -> "Top $highTopCov/9 · Tilt higher"
            else -> "Dome $totalCov/$TOTAL_CELLS"
        }
        Snapshot(
            title = "SPLAT DOME $totalCov/$TOTAL_CELLS",
            subtitle = hint,
            telemetry = telemetryLine,
            cellCounts = counts.copyOf(),
            liveX = liveX,
            liveY = liveY,
            liveElevDeg = liveElevDeg,
            liveDistM = liveDistM,
            poseValid = poseValid,
            targetCell = targetCell,
            coveredCells = totalCov,
            totalCells = TOTAL_CELLS,
            lowCovered = lowCov,
            midCovered = midCov,
            highTopCovered = highTopCov,
            progressFrac = totalCov.toFloat() / TOTAL_CELLS.toFloat(),
        )
    }

    companion object {
        const val TOTAL_CELLS = 25
        const val HIGH_MIN_ELEV_DEG = 48.0
        const val MID_MIN_ELEV_DEG = 20.0
        const val ZENITH_MIN_ELEV_DEG = 72.0

        /** Maps `(elevDeg, azimDeg [0..360))` to cell index `0..24`. */
        fun cellForAngles(elevDeg: Double, azimDeg: Double): Int {
            if (elevDeg >= ZENITH_MIN_ELEV_DEG) return 0
            val sector = (((azimDeg + 22.5) % 360.0 + 360.0) % 360.0 / 45.0).toInt().coerceIn(0, 7)
            return when {
                elevDeg >= HIGH_MIN_ELEV_DEG -> 1 + sector
                elevDeg >= MID_MIN_ELEV_DEG -> 9 + sector
                else -> 17 + sector
            }
        }

        private fun pickRecommendedCell(counts: IntArray): Int {
            for (i in 9..16) if (counts[i] == 0) return i
            for (i in 17..24) if (counts[i] == 0) return i
            for (i in 1..8) if (counts[i] == 0) return i
            if (counts[0] == 0) return 0
            return -1
        }
    }
}
