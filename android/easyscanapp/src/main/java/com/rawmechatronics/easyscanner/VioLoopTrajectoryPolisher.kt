package com.rawmechatronics.easyscanner

import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Universal retroactive 4-DoF / 6-DoF trajectory polisher for VIO Virtual-Anchor Loop Closure
 * and Offline Global RaCo-C + LighterGlue 6-DoF Bundle Adjustment.
 *
 * During live capture, `VioLoopCloser` smoothly corrects new frames via `T_drift(t)`. Frames
 * recorded *before* a 360° loop closes still hold their pre-closure poses in `frames.csv` and/or
 * `splat_session.json`. When a scan finishes (Laser-Only, Fusion, or Splat-Only), this helper
 * applies either:
 *   - Full 6-DoF SE(3) residual knots `[ts_sec, qw, qx, qy, qz, dtx, dty, dtz]` from
 *     `OfflineGlobalRacoBa` (shortest-arc quaternion SLERP + linear translation), or
 *   - 4-DoF residual knots `[ts_sec, dyaw, dtx, dty, dtz]` from `VioRunner.exportPoseGraphDeltas()`
 * across every recorded `vio_pose16` row so the entire session—from frame 0 to the final frame—
 * inherits the globally loop-closed metric trajectory without double-applying live drift and
 * without modifying board/tag `pose16` columns.
 */
object VioLoopTrajectoryPolisher {
    private const val TAG = "VioLoopPolish"
    const val REPORT_FILE = "vio_loop_report.json"
    const val TRACE_FILE = "vio_loop_trace.bin"

    data class KeyframeDelta(
        val tsSec: Double,
        val dyawRad: Double,
        val dtx: Double,
        val dty: Double,
        val dtz: Double,
    )

    data class KeyframeDelta6DoF(
        val tsSec: Double,
        val qw: Double,
        val qx: Double,
        val qy: Double,
        val qz: Double,
        val dtx: Double,
        val dty: Double,
        val dtz: Double,
    )

    data class Result(
        val loopCount: Int,
        val anchorCount: Int,
        val csvRowsUpdated: Int,
        val splatRowsUpdated: Int,
        val maxShiftMm: Double,
        val maxYawDeg: Double,
        val usedGlobal6DoFBa: Boolean = false,
        val globalBaSummary: String? = null,
    ) {
        fun summary(): String = when {
            usedGlobal6DoFBa && !globalBaSummary.isNullOrBlank() -> globalBaSummary
            usedGlobal6DoFBa -> String.format(
                Locale.US,
                "RaCo 6-DoF Global BA (max shift %.1f mm / %.2f°)",
                maxShiftMm,
                maxYawDeg,
            )
            else -> String.format(
                Locale.US,
                "VIO LightGlue loops: %d (%d anchors · max shift %.1f mm / %.2f°)",
                loopCount,
                anchorCount,
                maxShiftMm,
                maxYawDeg,
            )
        }
    }

    /** Parse packed `[ts, dyaw, dtx, dty, dtz, ...]` array exported by `nativeVioGetPoseGraphDeltas`. */
    fun parseDeltas(packed: DoubleArray?): List<KeyframeDelta> {
        if (packed == null || packed.size < 5) return emptyList()
        val n = packed.size / 5
        val out = ArrayList<KeyframeDelta>(n)
        for (i in 0 until n) {
            val b = i * 5
            val ts = packed[b]
            val dyaw = packed[b + 1]
            val dx = packed[b + 2]
            val dy = packed[b + 3]
            val dz = packed[b + 4]
            if (ts.isFinite() && dyaw.isFinite() && dx.isFinite() && dy.isFinite() && dz.isFinite()) {
                out.add(KeyframeDelta(ts, dyaw, dx, dy, dz))
            }
        }
        out.sortBy { it.tsSec }
        return out
    }

    /** Parse packed `[ts, qw, qx, qy, qz, dtx, dty, dtz, ...]` array exported by `nativeGlobalBaSolveAndFree`. */
    fun parseDeltas6DoF(packed: DoubleArray?): List<KeyframeDelta6DoF> {
        if (packed == null || packed.size < 8) return emptyList()
        val n = packed.size / 8
        val out = ArrayList<KeyframeDelta6DoF>(n)
        for (i in 0 until n) {
            val b = i * 8
            val ts = packed[b]
            var qw = packed[b + 1]
            var qx = packed[b + 2]
            var qy = packed[b + 3]
            var qz = packed[b + 4]
            val dx = packed[b + 5]
            val dy = packed[b + 6]
            val dz = packed[b + 7]
            if (!ts.isFinite() || !qw.isFinite() || !qx.isFinite() || !qy.isFinite() || !qz.isFinite() ||
                !dx.isFinite() || !dy.isFinite() || !dz.isFinite()
            ) continue
            val qn = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if (qn < 1e-9) continue
            val inv = if (qw < 0.0) (-1.0 / qn) else (1.0 / qn)
            qw *= inv; qx *= inv; qy *= inv; qz *= inv
            out.add(KeyframeDelta6DoF(ts, qw, qx, qy, qz, dx, dy, dz))
        }
        out.sortBy { it.tsSec }
        return out
    }

    /** Piecewise-linearly interpolate 4-DoF residual delta at timestamp `tsSec` (shortest-arc yaw). */
    fun interpolateDelta(deltas: List<KeyframeDelta>, tsSec: Double): KeyframeDelta {
        if (deltas.size == 1 || tsSec <= deltas.first().tsSec) return deltas.first()
        if (tsSec >= deltas.last().tsSec) return deltas.last()
        var lo = 0
        var hi = deltas.size - 1
        while (lo + 1 < hi) {
            val mid = (lo + hi) ushr 1
            if (deltas[mid].tsSec <= tsSec) lo = mid else hi = mid
        }
        val a = deltas[lo]
        val b = deltas[hi]
        val span = b.tsSec - a.tsSec
        if (span <= 1e-9) return a
        val u = ((tsSec - a.tsSec) / span).coerceIn(0.0, 1.0)
        val dyaw = wrapAngle(a.dyawRad + u * wrapAngle(b.dyawRad - a.dyawRad))
        return KeyframeDelta(
            tsSec = tsSec,
            dyawRad = dyaw,
            dtx = a.dtx + u * (b.dtx - a.dtx),
            dty = a.dty + u * (b.dty - a.dty),
            dtz = a.dtz + u * (b.dtz - a.dtz),
        )
    }

    /** Piecewise shortest-arc SLERP + linear translation interpolation of 6-DoF SE(3) residuals. */
    fun interpolateDelta6DoF(deltas: List<KeyframeDelta6DoF>, tsSec: Double): KeyframeDelta6DoF {
        if (deltas.size == 1 || tsSec <= deltas.first().tsSec) return deltas.first()
        if (tsSec >= deltas.last().tsSec) return deltas.last()
        var lo = 0
        var hi = deltas.size - 1
        while (lo + 1 < hi) {
            val mid = (lo + hi) ushr 1
            if (deltas[mid].tsSec <= tsSec) lo = mid else hi = mid
        }
        val a = deltas[lo]
        val b = deltas[hi]
        val span = b.tsSec - a.tsSec
        if (span <= 1e-9) return a
        val u = ((tsSec - a.tsSec) / span).coerceIn(0.0, 1.0)

        var bw = b.qw; var bx = b.qx; var by = b.qy; var bz = b.qz
        var dot = a.qw * bw + a.qx * bx + a.qy * by + a.qz * bz
        if (dot < 0.0) {
            dot = -dot
            bw = -bw; bx = -bx; by = -by; bz = -bz
        }
        val rw: Double; val rx: Double; val ry: Double; val rz: Double
        if (dot > 0.9995) {
            rw = a.qw + u * (bw - a.qw)
            rx = a.qx + u * (bx - a.qx)
            ry = a.qy + u * (by - a.qy)
            rz = a.qz + u * (bz - a.qz)
        } else {
            val theta = acos(dot.coerceIn(-1.0, 1.0))
            val invSin = 1.0 / sin(theta)
            val wa = sin((1.0 - u) * theta) * invSin
            val wb = sin(u * theta) * invSin
            rw = wa * a.qw + wb * bw
            rx = wa * a.qx + wb * bx
            ry = wa * a.qy + wb * by
            rz = wa * a.qz + wb * bz
        }
        val rn = sqrt(rw * rw + rx * rx + ry * ry + rz * rz).coerceAtLeast(1e-12)
        val inv = 1.0 / rn
        return KeyframeDelta6DoF(
            tsSec = tsSec,
            qw = rw * inv,
            qx = rx * inv,
            qy = ry * inv,
            qz = rz * inv,
            dtx = a.dtx + u * (b.dtx - a.dtx),
            dty = a.dty + u * (b.dty - a.dty),
            dtz = a.dtz + u * (b.dtz - a.dtz),
        )
    }

    /**
     * Apply full world-frame 6-DoF SE(3) residual transform `T_res = (R_res(q), dt)` to a row-major
     * 4x4 `world -> camera` pose matrix `vio_pose16` (metres):
     *   R_cw' = R_cw * R_res^T
     *   t_cw' = t_cw - R_cw' * dt
     */
    fun applyDelta6DoFToWorldToCamera16(
        m: DoubleArray,
        d: KeyframeDelta6DoF,
    ): DoubleArray {
        require(m.size >= 16)
        val w = d.qw; val x = d.qx; val y = d.qy; val z = d.qz
        // Unit quaternion -> R_res
        val q00 = 1.0 - 2.0 * (y * y + z * z)
        val q01 = 2.0 * (x * y - z * w)
        val q02 = 2.0 * (x * z + y * w)
        val q10 = 2.0 * (x * y + z * w)
        val q11 = 1.0 - 2.0 * (x * x + z * z)
        val q12 = 2.0 * (y * z - x * w)
        val q20 = 2.0 * (x * z - y * w)
        val q21 = 2.0 * (y * z + x * w)
        val q22 = 1.0 - 2.0 * (x * x + y * y)

        // R_cw' = R_cw * R_res^T
        val r00 = m[0] * q00 + m[1] * q01 + m[2] * q02
        val r01 = m[0] * q10 + m[1] * q11 + m[2] * q12
        val r02 = m[0] * q20 + m[1] * q21 + m[2] * q22
        val r10 = m[4] * q00 + m[5] * q01 + m[6] * q02
        val r11 = m[4] * q10 + m[5] * q11 + m[6] * q12
        val r12 = m[4] * q20 + m[5] * q21 + m[6] * q22
        val r20 = m[8] * q00 + m[9] * q01 + m[10] * q02
        val r21 = m[8] * q10 + m[9] * q11 + m[10] * q12
        val r22 = m[8] * q20 + m[9] * q21 + m[10] * q22

        val t0 = m[3] - (r00 * d.dtx + r01 * d.dty + r02 * d.dtz)
        val t1 = m[7] - (r10 * d.dtx + r11 * d.dty + r12 * d.dtz)
        val t2 = m[11] - (r20 * d.dtx + r21 * d.dty + r22 * d.dtz)

        return doubleArrayOf(
            r00, r01, r02, t0,
            r10, r11, r12, t1,
            r20, r21, r22, t2,
            0.0, 0.0, 0.0, 1.0,
        )
    }

    /**
     * Apply world-frame 4-DoF residual transform `T_res = (Rz(dyaw), dt)` to a row-major 4x4
     * `world -> camera` pose matrix `vio_pose16` (metres):
     *   R_cw' = R_cw * Rz(-dyaw)
     *   t_cw' = t_cw - R_cw' * dt
     */
    fun applyDeltaToWorldToCamera16(
        m: DoubleArray,
        d: KeyframeDelta,
    ): DoubleArray {
        require(m.size >= 16)
        val c = cos(-d.dyawRad)
        val s = sin(-d.dyawRad)
        // R_cw' = R_cw * Rz(-dyaw)
        // Rz(-dyaw) = [c, -s, 0; s, c, 0; 0, 0, 1]
        val r00 = m[0] * c + m[1] * s
        val r01 = -m[0] * s + m[1] * c
        val r02 = m[2]
        val r10 = m[4] * c + m[5] * s
        val r11 = -m[4] * s + m[5] * c
        val r12 = m[6]
        val r20 = m[8] * c + m[9] * s
        val r21 = -m[8] * s + m[9] * c
        val r22 = m[10]

        val t0 = m[3] - (r00 * d.dtx + r01 * d.dty + r02 * d.dtz)
        val t1 = m[7] - (r10 * d.dtx + r11 * d.dty + r12 * d.dtz)
        val t2 = m[11] - (r20 * d.dtx + r21 * d.dty + r22 * d.dtz)

        return doubleArrayOf(
            r00, r01, r02, t0,
            r10, r11, r12, t1,
            r20, r21, r22, t2,
            0.0, 0.0, 0.0, 1.0,
        )
    }

    /**
     * Retroactively upgrade every recorded `vio_pose16` in `frames.csv` and `splat_session.json`
     * inside [sessionDir] using either full 6-DoF Global RaCo BA deltas (preferred when accepted)
     * or the solved 4-DoF pose graph deltas.
     */
    fun polishSession(
        sessionDir: File,
        packedDeltas: DoubleArray?,
        loopCount: Int,
        anchorCount: Int,
        eventsJson: String? = null,
        diagJson: String? = null,
        traceBytes: ByteArray? = null,
        wideToVioTdShiftSec: Double = 0.0,
        packedDeltas6DoF: DoubleArray? = null,
        globalBaSummary: String? = null,
        globalBaJson: String? = null,
        localMapJson: String? = null,
    ): Result? {
        if (traceBytes != null && traceBytes.isNotEmpty()) {
            runCatching { File(sessionDir, TRACE_FILE).writeBytes(traceBytes) }
                .onFailure { Log.w(TAG, "${sessionDir.name}: failed writing $TRACE_FILE", it) }
        }
        val deltas6 = parseDeltas6DoF(packedDeltas6DoF)
        val use6DoF = deltas6.size >= 2
        val deltas4 = if (!use6DoF && loopCount > 0) parseDeltas(packedDeltas) else emptyList()
        val hasLoopDeltas = use6DoF || (loopCount > 0 && deltas4.size >= 2)

        fun writeReport(csvUpdated: Int, splatUpdated: Int, maxShiftMm: Double, maxRotDeg: Double) {
            runCatching {
                val report = JSONObject()
                    .put("loop_count", loopCount)
                    .put("anchor_count", anchorCount)
                    .put("used_global_6dof_ba", use6DoF)
                    .put("delta_knots", if (use6DoF) deltas6.size else deltas4.size)
                    .put("csv_rows_updated", csvUpdated)
                    .put("splat_rows_updated", splatUpdated)
                    .put("max_shift_mm", maxShiftMm)
                    .put("max_yaw_deg", maxRotDeg)
                if (!eventsJson.isNullOrBlank()) {
                    runCatching { report.put("events", org.json.JSONArray(eventsJson)) }
                }
                if (!diagJson.isNullOrBlank()) {
                    runCatching { report.put("diagnostics", JSONObject(diagJson)) }
                }
                if (!globalBaJson.isNullOrBlank()) {
                    runCatching { report.put("global_raco_ba", JSONObject(globalBaJson)) }
                }
                if (!localMapJson.isNullOrBlank()) {
                    runCatching { report.put("local_map", JSONObject(localMapJson)) }
                }
                File(sessionDir, REPORT_FILE).writeText(report.toString(2))
            }
        }

        if (!hasLoopDeltas) {
            if (!diagJson.isNullOrBlank() || !globalBaJson.isNullOrBlank() || !localMapJson.isNullOrBlank()) {
                writeReport(0, 0, 0.0, 0.0)
            }
            return null
        }

        val activeDeltas6 = if (use6DoF) deltas6 else emptyList()
        val activeDeltas4 = if (!use6DoF && hasLoopDeltas) deltas4 else emptyList()
        var maxKnotShiftMm = 0.0
        var maxRotDeg = 0.0
        if (use6DoF) {
            for (d in activeDeltas6) {
                val shiftMm = sqrt(d.dtx * d.dtx + d.dty * d.dty + d.dtz * d.dtz) * 1000.0
                val angDeg = 2.0 * acos(abs(d.qw).coerceIn(0.0, 1.0)) * (180.0 / PI)
                if (shiftMm > maxKnotShiftMm) maxKnotShiftMm = shiftMm
                if (angDeg > maxRotDeg) maxRotDeg = angDeg
            }
        } else {
            for (d in activeDeltas4) {
                val shiftMm = sqrt(d.dtx * d.dtx + d.dty * d.dty + d.dtz * d.dtz) * 1000.0
                val yawDeg = abs(d.dyawRad) * (180.0 / PI)
                if (shiftMm > maxKnotShiftMm) maxKnotShiftMm = shiftMm
                if (yawDeg > maxRotDeg) maxRotDeg = yawDeg
            }
        }

        val trueShiftOut = DoubleArray(1)
        val csvUpdated = polishFramesCsv(
            File(sessionDir, "frames.csv"), activeDeltas6, activeDeltas4, wideToVioTdShiftSec, trueShiftOut,
        )
        val splatUpdated = polishSplatManifest(
            File(sessionDir, "splat_session.json"), activeDeltas6, activeDeltas4, wideToVioTdShiftSec, trueShiftOut,
        )
        // Prefer exact camera-center displacement |p_new - p_old| (or Global BA's reported max_shift_mm)
        // over world-origin lever-arm |dt_res|, which inflates by |R_res - I| * |p_wc| far from origin.
        val baReportedShiftMm = if (use6DoF && !globalBaJson.isNullOrBlank()) {
            runCatching {
                JSONObject(globalBaJson).optDouble("max_shift_mm", Double.NaN)
            }.getOrDefault(Double.NaN).takeIf { it.isFinite() && it >= 0.0 }
        } else null
        val maxShiftMm = when {
            baReportedShiftMm != null -> baReportedShiftMm
            csvUpdated > 0 || splatUpdated > 0 -> trueShiftOut[0]
            else -> maxKnotShiftMm
        }

        val result = Result(
            loopCount = loopCount,
            anchorCount = anchorCount,
            csvRowsUpdated = csvUpdated,
            splatRowsUpdated = splatUpdated,
            maxShiftMm = maxShiftMm,
            maxYawDeg = maxRotDeg,
            usedGlobal6DoFBa = use6DoF,
            globalBaSummary = globalBaSummary,
        )
        writeReport(csvUpdated, splatUpdated, maxShiftMm, maxRotDeg)
        runCatching {
            Log.i(TAG, "${sessionDir.name}: ${result.summary()} (csv=$csvUpdated, splat=$splatUpdated)")
        }
        return result
    }

    /**
     * Applies additional 6-DoF SE(3) residual knots from 2-Stage Cross-Sweep Laser Point-to-Plane
     * refinement on top of an already Global-BA-polished session, updating both `frames.csv` and
     * `splat_session.json` in place and recording provenance in `vio_loop_report.json`.
     */
    fun applyLaserP2PlDeltas(
        sessionDir: File,
        packedDeltas6DoF: DoubleArray?,
        wideToVioTdShiftSec: Double = 0.0,
        laserP2PlJson: String? = null,
        laserP2PlSummary: String? = null,
    ): Boolean {
        val deltas6 = parseDeltas6DoF(packedDeltas6DoF)
        val applied = deltas6.size >= 2
        val csvUpdated = if (applied) {
            polishFramesCsv(File(sessionDir, "frames.csv"), deltas6, emptyList(), wideToVioTdShiftSec)
        } else 0
        val splatUpdated = if (applied) {
            polishSplatManifest(File(sessionDir, "splat_session.json"), deltas6, emptyList(), wideToVioTdShiftSec)
        } else 0

        runCatching {
            val reportFile = File(sessionDir, REPORT_FILE)
            val report = if (reportFile.isFile) {
                runCatching { JSONObject(reportFile.readText()) }.getOrNull() ?: JSONObject()
            } else JSONObject()
            report.put("used_laser_p2pl", applied && csvUpdated > 0)
            report.put("laser_p2pl_knots", deltas6.size)
            report.put("laser_p2pl_csv_rows_updated", csvUpdated)
            report.put("laser_p2pl_splat_rows_updated", splatUpdated)
            if (!laserP2PlSummary.isNullOrBlank()) {
                report.put("laser_p2pl_summary", laserP2PlSummary)
            }
            if (!laserP2PlJson.isNullOrBlank()) {
                runCatching { report.put("laser_p2pl", JSONObject(laserP2PlJson)) }
            }
            reportFile.writeText(report.toString(2))
        }
        if (applied) {
            runCatching {
                Log.i(TAG, "${sessionDir.name}: ${laserP2PlSummary ?: "Laser P2Pl applied"} (csv=$csvUpdated, splat=$splatUpdated)")
            }
        }
        return applied && csvUpdated > 0
    }

    private fun cameraShiftMm(oldCw16: DoubleArray, newCw16: DoubleArray): Double {
        // Camera center in world frame: p_wc = -R_cw^T * t_cw
        val ox = -(oldCw16[0] * oldCw16[3] + oldCw16[4] * oldCw16[7] + oldCw16[8] * oldCw16[11])
        val oy = -(oldCw16[1] * oldCw16[3] + oldCw16[5] * oldCw16[7] + oldCw16[9] * oldCw16[11])
        val oz = -(oldCw16[2] * oldCw16[3] + oldCw16[6] * oldCw16[7] + oldCw16[10] * oldCw16[11])
        val nx = -(newCw16[0] * newCw16[3] + newCw16[4] * newCw16[7] + newCw16[8] * newCw16[11])
        val ny = -(newCw16[1] * newCw16[3] + newCw16[5] * newCw16[7] + newCw16[9] * newCw16[11])
        val nz = -(newCw16[2] * newCw16[3] + newCw16[6] * newCw16[7] + newCw16[10] * newCw16[11])
        val dx = nx - ox
        val dy = ny - oy
        val dz = nz - oz
        return sqrt(dx * dx + dy * dy + dz * dz) * 1000.0
    }

    private fun polishFramesCsv(
        csv: File,
        deltas6: List<KeyframeDelta6DoF>,
        deltas4: List<KeyframeDelta>,
        wideToVioTdShiftSec: Double,
        outMaxShiftMm: DoubleArray? = null,
    ): Int {
        if (!csv.isFile) return 0
        val lines = csv.readLines()
        if (lines.size < 2) return 0
        val hdr = lines.first().split(',')
        val iTs = hdr.indexOf("ts_ns")
        val iVio = hdr.indexOf("vio_pose16")
        if (iTs < 0 || iVio < 0) return 0

        val outLines = ArrayList<String>(lines.size)
        outLines.add(lines.first())
        var updated = 0

        for (k in 1 until lines.size) {
            val line = lines[k]
            if (line.isBlank()) {
                outLines.add(line)
                continue
            }
            val cols = line.split(',').toMutableList()
            if (cols.size <= max(iTs, iVio)) {
                outLines.add(line)
                continue
            }
            val tsNs = cols[iTs].trim().toLongOrNull()
            val vioPose = parsePose16(cols[iVio])
            if (tsNs == null || vioPose == null) {
                outLines.add(line)
                continue
            }
            val vioTsSec = tsNs * 1e-9 + wideToVioTdShiftSec
            val corrected = when {
                deltas6.isNotEmpty() -> applyDelta6DoFToWorldToCamera16(vioPose, interpolateDelta6DoF(deltas6, vioTsSec))
                deltas4.isNotEmpty() -> applyDeltaToWorldToCamera16(vioPose, interpolateDelta(deltas4, vioTsSec))
                else -> {
                    outLines.add(line)
                    continue
                }
            }
            if (outMaxShiftMm != null && outMaxShiftMm.isNotEmpty()) {
                val sh = cameraShiftMm(vioPose, corrected)
                if (sh.isFinite() && sh > outMaxShiftMm[0]) outMaxShiftMm[0] = sh
            }
            cols[iVio] = corrected.joinToString(" ")
            outLines.add(cols.joinToString(","))
            updated++
        }

        if (updated > 0) {
            val tmp = File(csv.parentFile, "${csv.name}.tmp")
            tmp.bufferedWriter().use { bw ->
                for (l in outLines) {
                    bw.write(l)
                    bw.write("\n")
                }
            }
            if (!tmp.renameTo(csv)) {
                tmp.copyTo(csv, overwrite = true)
                tmp.delete()
            }
        }
        return updated
    }

    private fun polishSplatManifest(
        manifest: File,
        deltas6: List<KeyframeDelta6DoF>,
        deltas4: List<KeyframeDelta>,
        wideToVioTdShiftSec: Double,
        outMaxShiftMm: DoubleArray? = null,
    ): Int {
        if (!manifest.isFile) return 0
        val doc = runCatching { JSONObject(manifest.readText()) }.getOrNull() ?: return 0
        val arr = doc.optJSONArray("images") ?: return 0
        var updated = 0
        for (i in 0 until arr.length()) {
            val row = arr.optJSONObject(i) ?: continue
            val tsNs = row.optLong("sensor_timestamp_ns", 0L)
            if (tsNs <= 0L) continue
            val vioPose = parsePose16(row.optString("vio_pose16", "")) ?: continue
            val camIdx = if (row.has("camera") && !row.isNull("camera")) row.optInt("camera", 0) else row.optInt("camera_index", 0)
            // camera == 0 is Wide (shift by wideToVioTdShiftSec); camera == 1 is UW (already in VIO domain).
            val tsShift = if (camIdx == 0) wideToVioTdShiftSec else 0.0
            val vioTsSec = tsNs * 1e-9 + tsShift
            val corrected = when {
                deltas6.isNotEmpty() -> applyDelta6DoFToWorldToCamera16(vioPose, interpolateDelta6DoF(deltas6, vioTsSec))
                deltas4.isNotEmpty() -> applyDeltaToWorldToCamera16(vioPose, interpolateDelta(deltas4, vioTsSec))
                else -> continue
            }
            if (outMaxShiftMm != null && outMaxShiftMm.isNotEmpty()) {
                val sh = cameraShiftMm(vioPose, corrected)
                if (sh.isFinite() && sh > outMaxShiftMm[0]) outMaxShiftMm[0] = sh
            }
            row.put("vio_pose16", corrected.joinToString(" "))
            updated++
        }
        if (updated > 0) {
            val tmp = File(manifest.parentFile, "${manifest.name}.tmp")
            tmp.writeText(doc.toString(2))
            if (!tmp.renameTo(manifest)) {
                tmp.copyTo(manifest, overwrite = true)
                tmp.delete()
            }
        }
        return updated
    }

    private fun parsePose16(raw: String): DoubleArray? {
        val t = raw.trim()
        if (t.isEmpty()) return null
        val parts = t.split(Regex("\\s+"))
        if (parts.size < 16) return null
        val out = DoubleArray(16)
        for (i in 0 until 16) {
            val v = parts[i].toDoubleOrNull() ?: return null
            if (!v.isFinite()) return null
            out[i] = v
        }
        return out
    }

    private fun wrapAngle(a: Double): Double {
        var r = a
        while (r > PI) r -= 2.0 * PI
        while (r < -PI) r += 2.0 * PI
        return r
    }
}
