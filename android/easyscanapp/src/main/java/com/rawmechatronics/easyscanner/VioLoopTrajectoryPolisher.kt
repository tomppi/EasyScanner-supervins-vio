package com.rawmechatronics.easyscanner

import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Universal retroactive 4-DoF trajectory polisher for VIO Virtual-Anchor Loop Closure.
 *
 * During live capture, `VioLoopCloser` smoothly corrects new frames via `T_drift(t)`. Frames
 * recorded *before* a 360° loop closes still hold their pre-closure poses in `frames.csv` and/or
 * `splat_session.json`. When a scan finishes (Laser-Only, Fusion, or Splat-Only), this helper
 * applies the exact per-keyframe residual 4-DoF deltas `[ts_sec, dyaw, dtx, dty, dtz]` from
 * `VioRunner.exportPoseGraphDeltas()` across every recorded `vio_pose16` row so the entire
 * session—from frame 0 to the final frame—inherits the globally loop-closed metric trajectory
 * without double-applying live drift and without modifying board/tag `pose16` columns.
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

    data class Result(
        val loopCount: Int,
        val anchorCount: Int,
        val csvRowsUpdated: Int,
        val splatRowsUpdated: Int,
        val maxShiftMm: Double,
        val maxYawDeg: Double,
    ) {
        fun summary(): String = String.format(
            Locale.US,
            "VIO LightGlue loops: %d (%d anchors · max shift %.1f mm / %.2f°)",
            loopCount,
            anchorCount,
            maxShiftMm,
            maxYawDeg,
        )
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

    /**
     * Apply world-frame 4-DoF residual transform `T_res = (Rz(dyaw), dt)` to a row-major 4x4
     * `world -> camera` pose matrix `vio_pose16` (metres):
     *   R_cw' = R_cw * Rz(-dyaw)
     *   t_cw' = t_cw - R_cw' * dt
     * Works identically for both Wide VIO and Ultrawide Stereo VIO because world-frame right-
     * multiplication commutes with any camera-to-camera extrinsic on the left.
     */
    fun applyDeltaToWorldToCamera16(m: DoubleArray, d: KeyframeDelta): DoubleArray {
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
     * inside [sessionDir] using the final solved 4-DoF pose graph deltas.
     */
    fun polishSession(
        sessionDir: File,
        packedDeltas: DoubleArray?,
        loopCount: Int,
        anchorCount: Int,
        eventsJson: String? = null,
        diagJson: String? = null,
        traceBytes: ByteArray? = null,
    ): Result? {
        if (traceBytes != null && traceBytes.isNotEmpty()) {
            runCatching { File(sessionDir, TRACE_FILE).writeBytes(traceBytes) }
                .onFailure { Log.w(TAG, "${sessionDir.name}: failed writing $TRACE_FILE", it) }
        }
        val deltas = if (loopCount > 0) parseDeltas(packedDeltas) else emptyList()
        if (loopCount <= 0 || deltas.size < 2) {
            if (!diagJson.isNullOrBlank()) {
                runCatching {
                    val report = JSONObject()
                        .put("loop_count", loopCount)
                        .put("anchor_count", anchorCount)
                        .put("delta_knots", deltas.size)
                        .put("csv_rows_updated", 0)
                        .put("splat_rows_updated", 0)
                        .put("max_shift_mm", 0.0)
                        .put("max_yaw_deg", 0.0)
                    runCatching { report.put("diagnostics", JSONObject(diagJson)) }
                    File(sessionDir, REPORT_FILE).writeText(report.toString(2))
                }
            }
            return null
        }

        var maxShiftMm = 0.0
        var maxYawDeg = 0.0
        for (d in deltas) {
            val shiftMm = sqrt(d.dtx * d.dtx + d.dty * d.dty + d.dtz * d.dtz) * 1000.0
            val yawDeg = abs(d.dyawRad) * (180.0 / PI)
            if (shiftMm > maxShiftMm) maxShiftMm = shiftMm
            if (yawDeg > maxYawDeg) maxYawDeg = yawDeg
        }

        val csvUpdated = polishFramesCsv(File(sessionDir, "frames.csv"), deltas)
        val splatUpdated = polishSplatManifest(File(sessionDir, "splat_session.json"), deltas)

        val result = Result(
            loopCount = loopCount,
            anchorCount = anchorCount,
            csvRowsUpdated = csvUpdated,
            splatRowsUpdated = splatUpdated,
            maxShiftMm = maxShiftMm,
            maxYawDeg = maxYawDeg,
        )
        runCatching {
            val report = JSONObject()
                .put("loop_count", loopCount)
                .put("anchor_count", anchorCount)
                .put("delta_knots", deltas.size)
                .put("csv_rows_updated", csvUpdated)
                .put("splat_rows_updated", splatUpdated)
                .put("max_shift_mm", maxShiftMm)
                .put("max_yaw_deg", maxYawDeg)
            if (!eventsJson.isNullOrBlank()) {
                runCatching { report.put("events", org.json.JSONArray(eventsJson)) }
            }
            if (!diagJson.isNullOrBlank()) {
                runCatching { report.put("diagnostics", JSONObject(diagJson)) }
            }
            File(sessionDir, REPORT_FILE).writeText(report.toString(2))
            Log.i(TAG, "${sessionDir.name}: ${result.summary()} (csv=$csvUpdated, splat=$splatUpdated)")
        }
        return result
    }

    private fun polishFramesCsv(csv: File, deltas: List<KeyframeDelta>): Int {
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
            val d = interpolateDelta(deltas, tsNs * 1e-9)
            val corrected = applyDeltaToWorldToCamera16(vioPose, d)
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

    private fun polishSplatManifest(manifest: File, deltas: List<KeyframeDelta>): Int {
        if (!manifest.isFile) return 0
        val doc = runCatching { JSONObject(manifest.readText()) }.getOrNull() ?: return 0
        val arr = doc.optJSONArray("images") ?: return 0
        var updated = 0
        for (i in 0 until arr.length()) {
            val row = arr.optJSONObject(i) ?: continue
            val tsNs = row.optLong("sensor_timestamp_ns", 0L)
            if (tsNs <= 0L) continue
            val vioPose = parsePose16(row.optString("vio_pose16", "")) ?: continue
            val d = interpolateDelta(deltas, tsNs * 1e-9)
            val corrected = applyDeltaToWorldToCamera16(vioPose, d)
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
