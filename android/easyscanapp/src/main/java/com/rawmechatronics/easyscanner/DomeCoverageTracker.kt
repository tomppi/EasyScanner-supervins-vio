package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Tracks camera viewpoint coverage over an invisible **half-ball (hemisphere / dome)** centered
 * above a flat ChArUco calibration board.
 *
 * Why a half-ball matters:
 * - Moving parallel to a flat board leaves focal length `fx/fy` degenerate with distance `Z`
 *   (causing OpenCV to inflate `fx` by +30..+50% even with 0.3 px RMS).
 * - Sweeping along a half-ball while keeping the board in view naturally covers 25°–45° tilts
 *   across all compass directions at a steady working distance.
 *
 * Sector layout:
 * - `0`      : Overhead center (`tilt < 16°`)
 * - `1..8`   : 8 tilted perimeter sectors (`tilt >= 16°`, 45° azimuth steps starting from +X / Right)
 */
class DomeCoverageTracker {

    data class Snapshot(
        val title: String,
        val subtitle: String,
        /** Per-sector captured view count (`size == 9`; `0` = center, `1..8` = 8 dome sides). */
        val sectorCounts: IntArray,
        /** Live normalized camera position on the dome `(-1..+1)` (50° tilt = radius 1.0), or `NaN`. */
        val liveX: Float,
        val liveY: Float,
        /** Live tilt off vertical (degrees), or `NaN` when board not visible. */
        val liveTiltDeg: Float,
        val boardVisible: Boolean,
        /** Index (`1..8`, or `0` for center, `-1` when dome complete) of a recommended next sector. */
        val targetSector: Int,
        val tiltedSidesCovered: Int,
        val requiredTiltedSides: Int,
        /** Optional 0..1 progress bar (e.g. views or IMU countdown). */
        val progressFrac: Float,
        /** Optional 4-axis IMU excitation check `[pitch, roll, yaw, motion]` for 6-DoF step. */
        val axisProgress: FloatArray? = null,
    )

    private val counts = IntArray(TOTAL_SECTORS)
    @Volatile var title: String = "HALF-BALL DOME"
    @Volatile var requiredTiltedSides: Int = DEFAULT_REQUIRED_SIDES
    @Volatile var progressFrac: Float = 0f
    @Volatile var axisProgress: FloatArray? = null

    @Volatile private var liveX: Float = Float.NaN
    @Volatile private var liveY: Float = Float.NaN
    @Volatile private var liveTiltDeg: Float = Float.NaN
    @Volatile private var boardVisible: Boolean = false

    fun reset(newTitle: String = "HALF-BALL DOME", requiredSides: Int = DEFAULT_REQUIRED_SIDES) {
        counts.fill(0)
        title = newTitle
        requiredTiltedSides = requiredSides.coerceIn(3, 8)
        progressFrac = 0f
        axisProgress = null
        liveX = Float.NaN
        liveY = Float.NaN
        liveTiltDeg = Float.NaN
        boardVisible = false
    }

    /**
     * Updates live dome cursor from camera position `(camX, camY, camZ)` in the board frame
     * (any consistent length unit: mm or m; board lies on `Z = 0`).
     * When [recordSample] is true, increments the hit count for the current sector and returns
     * the sector index (`0..8`), or `-1` if invalid.
     */
    fun updateFromBoardCamPos(
        camX: Double,
        camY: Double,
        camZ: Double,
        recordSample: Boolean = false,
    ): Int {
        if (!camX.isFinite() || !camY.isFinite() || !camZ.isFinite()) {
            markBoardLost()
            return -1
        }
        val norm = sqrt(camX * camX + camY * camY + camZ * camZ)
        if (norm < 1e-4) {
            markBoardLost()
            return -1
        }
        val ux = camX / norm
        val uy = camY / norm
        val uz = (abs(camZ) / norm).coerceIn(0.0, 1.0)
        val tiltDeg = Math.toDegrees(acos(uz))
        val horiz = hypot(ux, uy)
        // Map 0..50° tilt linearly onto unit disk radius 0..1 so 30° sits cleanly inside the rim.
        val rDisk = (tiltDeg / 50.0).coerceIn(0.0, 1.0)
        val dx = if (horiz > 1e-6) (ux / horiz) * rDisk else 0.0
        val dy = if (horiz > 1e-6) (uy / horiz) * rDisk else 0.0
        liveX = dx.toFloat()
        liveY = dy.toFloat()
        liveTiltDeg = tiltDeg.toFloat()
        boardVisible = true

        val sector = classifySector(ux, uy, tiltDeg)
        if (recordSample) {
            counts[sector]++
        }
        return sector
    }

    /**
     * Updates live dome cursor from the **unit board-plane normal expressed in camera coordinates**
     * (`n_cam = R_cb * (0,0,1) = R_bc.row(2)^T`, normalized with `z >= 0`), rotated into screen
     * coordinates by [sensorOrientationDeg] (`0`, `90`, `180`, `270`).
     *
     * Guarantees:
     * - Phone held flat/parallel to the board ANYWHERE over it -> exact `0°` dead center.
     * - Arcing the phone RIGHT/LEFT/UP/DOWN on screen moves the live dot RIGHT/LEFT/UP/DOWN 1:1.
     * - Parallel translation without tilting stays at `0°` (cannot fake tilted sectors).
     */
    fun updateFromCameraBoardNormal(
        nx: Double,
        ny: Double,
        nz: Double,
        sensorOrientationDeg: Int = 90,
        recordSample: Boolean = false,
    ): Int {
        if (!nx.isFinite() || !ny.isFinite() || !nz.isFinite()) {
            markBoardLost()
            return -1
        }
        val norm = sqrt(nx * nx + ny * ny + nz * nz)
        if (norm < 1e-4) {
            markBoardLost()
            return -1
        }
        var ux = nx / norm
        var uy = ny / norm
        var uz = nz / norm
        if (uz < 0.0) {
            ux = -ux; uy = -uy; uz = -uz
        }
        val rot = ((sensorOrientationDeg % 360) + 360) % 360
        val (sx, sy) = when (rot) {
            90 -> -uy to ux
            180 -> -ux to -uy
            270 -> uy to -ux
            else -> ux to uy
        }
        val tiltDeg = Math.toDegrees(acos(uz.coerceIn(0.0, 1.0)))
        val horiz = hypot(sx, sy)
        val rDisk = (tiltDeg / 50.0).coerceIn(0.0, 1.0)
        val dx = if (horiz > 1e-6) (sx / horiz) * rDisk else 0.0
        val dy = if (horiz > 1e-6) (sy / horiz) * rDisk else 0.0
        liveX = dx.toFloat()
        liveY = dy.toFloat()
        liveTiltDeg = tiltDeg.toFloat()
        boardVisible = true

        val sector = classifySector(sx, sy, tiltDeg)
        if (recordSample) {
            counts[sector]++
        }
        return sector
    }

    /**
     * Updates live dome cursor from board pose Euler angles `(rollDeg, pitchDeg)` where
     * `R_board<-cam = Rz(yaw) * Ry(pitch) * Rx(roll)` (Rust core `FrameResult.H.ROLL/PITCH`).
     * Extracts exact row 2 of `R_board<-cam` (= `n_cam`, independent of yaw) and delegates to
     * [updateFromCameraBoardNormal].
     */
    fun updateFromBoardEulerDeg(
        rollDeg: Double,
        pitchDeg: Double,
        sensorOrientationDeg: Int = 90,
        recordSample: Boolean = false,
    ): Int {
        if (!rollDeg.isFinite() || !pitchDeg.isFinite()) {
            markBoardLost()
            return -1
        }
        val r = Math.toRadians(rollDeg)
        val p = Math.toRadians(pitchDeg)
        val nx = -sin(p)
        val ny = cos(p) * sin(r)
        val nz = cos(p) * cos(r)
        return updateFromCameraBoardNormal(nx, ny, nz, sensorOrientationDeg, recordSample)
    }

    /** Updates live dome cursor from board-relative pitch & roll angles (degrees) when 3D cam pos isn't available. */
    fun updateFromPitchRollDeg(
        pitchDeg: Double,
        rollDeg: Double,
        recordSample: Boolean = false,
    ): Int {
        if (!pitchDeg.isFinite() || !rollDeg.isFinite()) {
            markBoardLost()
            return -1
        }
        val tiltDeg = hypot(pitchDeg, rollDeg).coerceIn(0.0, 80.0)
        val rDisk = (tiltDeg / 50.0).coerceIn(0.0, 1.0)
        val rad = hypot(pitchDeg, rollDeg)
        val ux = if (rad > 1e-4) rollDeg / rad else 0.0
        val uy = if (rad > 1e-4) pitchDeg / rad else 0.0
        liveX = (ux * rDisk).toFloat()
        liveY = (uy * rDisk).toFloat()
        liveTiltDeg = tiltDeg.toFloat()
        boardVisible = true

        val sector = classifySector(ux, uy, tiltDeg)
        if (recordSample) {
            counts[sector]++
        }
        return sector
    }

    fun markBoardLost() {
        boardVisible = false
        liveX = Float.NaN
        liveY = Float.NaN
        liveTiltDeg = Float.NaN
    }

    fun tiltedSidesCovered(): Int {
        var c = 0
        for (i in 1..8) if (counts[i] > 0) c++
        return c
    }

    fun sectorCount(sector: Int): Int = counts.getOrElse(sector) { 0 }

    fun hasGoodDomeCoverage(): Boolean = tiltedSidesCovered() >= requiredTiltedSides

    fun nextRecommendedSector(): Int {
        if (counts[0] == 0) return 0
        // Prefer an unvisited tilted sector; if all 8 visited, pick the least-sampled tilted sector.
        for (i in 1..8) if (counts[i] == 0) return i
        if (hasGoodDomeCoverage()) return -1
        var best = 1
        for (i in 2..8) if (counts[i] < counts[best]) best = i
        return best
    }

    fun snapshot(): Snapshot {
        val covered = tiltedSidesCovered()
        val target = nextRecommendedSector()
        val sub = when {
            axisProgress != null -> "Tilt, roll & twist in 3D · keep board in sight"
            !boardVisible -> "Point camera at flat board on table"
            covered >= requiredTiltedSides -> "Great half-ball tilt ($covered/8 sides)!"
            liveTiltDeg.isFinite() && liveTiltDeg < TILT_THRESHOLD_DEG && counts[0] > 0 ->
                "Tilt 25–45° in a half-ball · keep board in sight"
            else -> "Move in a half-ball · $covered/$requiredTiltedSides sides tilted"
        }
        return Snapshot(
            title = title,
            subtitle = sub,
            sectorCounts = counts.copyOf(),
            liveX = liveX,
            liveY = liveY,
            liveTiltDeg = liveTiltDeg,
            boardVisible = boardVisible,
            targetSector = target,
            tiltedSidesCovered = covered,
            requiredTiltedSides = requiredTiltedSides,
            progressFrac = progressFrac.coerceIn(0f, 1f),
            axisProgress = axisProgress?.copyOf(),
        )
    }

    companion object {
        const val TOTAL_SECTORS = 9 // 0 = center, 1..8 = 8 perimeter tilted sectors
        const val TILT_THRESHOLD_DEG = 16.0
        const val DEFAULT_REQUIRED_SIDES = 6

        fun classifySector(ux: Double, uy: Double, tiltDeg: Double): Int {
            if (tiltDeg < TILT_THRESHOLD_DEG) return 0
            // Azimuth in [0, 360) starting from +X (Right), 45° per sector.
            var deg = Math.toDegrees(atan2(uy, ux))
            if (deg < 0.0) deg += 360.0
            val idx = (((deg + 22.5) / 45.0).toInt()) % 8
            return 1 + idx
        }
    }
}
