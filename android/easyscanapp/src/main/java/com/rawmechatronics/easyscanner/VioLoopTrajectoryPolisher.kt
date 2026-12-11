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
            loopCount > 0 -> String.format(
                Locale.US,
                "VIO LightGlue loops: %d (%d anchors · max shift %.1f mm / %.2f°)",
                loopCount,
                anchorCount,
                maxShiftMm,
                maxYawDeg,
            )
            else -> "2-World pre-lock lift: ${csvRowsUpdated + splatRowsUpdated} rows unified into W_splat"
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
     *   - Standard VIO (`splatAlign16 == null`):
     *       R_cw' = R_cw * R_res^T
     *       t_cw' = t_cw - R_cw' * dt
     *   - 2-World Splat-Locked (`splatAlign16 = T_sv = [R_sv, t_sv]`):
     *       Conjugates `T_res_vio` into the splat world frame (`T_res_splat = T_sv * T_res_vio * T_sv^{-1}`)
     *       so splat-locked anchor knots (`R_res = I, dt = 0`) stay untouched to 0.000 mm.
     */
    fun applyDelta6DoFToWorldToCamera16(
        m: DoubleArray,
        d: KeyframeDelta6DoF,
        splatAlign16: DoubleArray? = null,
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

        if (splatAlign16 != null && splatAlign16.size >= 12) {
            val s00 = splatAlign16[0]; val s01 = splatAlign16[1]; val s02 = splatAlign16[2]; val tx = splatAlign16[3]
            val s10 = splatAlign16[4]; val s11 = splatAlign16[5]; val s12 = splatAlign16[6]; val ty = splatAlign16[7]
            val s20 = splatAlign16[8]; val s21 = splatAlign16[9]; val s22 = splatAlign16[10]; val tz = splatAlign16[11]

            // A = R_sv * R_res
            val a00 = s00 * q00 + s01 * q10 + s02 * q20
            val a01 = s00 * q01 + s01 * q11 + s02 * q21
            val a02 = s00 * q02 + s01 * q12 + s02 * q22
            val a10 = s10 * q00 + s11 * q10 + s12 * q20
            val a11 = s10 * q01 + s11 * q11 + s12 * q21
            val a12 = s10 * q02 + s11 * q12 + s12 * q22
            val a20 = s20 * q00 + s21 * q10 + s22 * q20
            val a21 = s20 * q01 + s21 * q11 + s22 * q21
            val a22 = s20 * q02 + s21 * q12 + s22 * q22

            // R_res_s = A * R_sv^T
            val rr00 = a00 * s00 + a01 * s01 + a02 * s02
            val rr01 = a00 * s10 + a01 * s11 + a02 * s12
            val rr02 = a00 * s20 + a01 * s21 + a02 * s22
            val rr10 = a10 * s00 + a11 * s01 + a12 * s02
            val rr11 = a10 * s10 + a11 * s11 + a12 * s12
            val rr12 = a10 * s20 + a11 * s21 + a12 * s22
            val rr20 = a20 * s00 + a21 * s01 + a22 * s02
            val rr21 = a20 * s10 + a21 * s11 + a22 * s12
            val rr22 = a20 * s20 + a21 * s21 + a22 * s22

            // t_res_s = R_sv * dt + t_sv - R_res_s * t_sv
            val tr0 = (s00 * d.dtx + s01 * d.dty + s02 * d.dtz) + tx - (rr00 * tx + rr01 * ty + rr02 * tz)
            val tr1 = (s10 * d.dtx + s11 * d.dty + s12 * d.dtz) + ty - (rr10 * tx + rr11 * ty + rr12 * tz)
            val tr2 = (s20 * d.dtx + s21 * d.dty + s22 * d.dtz) + tz - (rr20 * tx + rr21 * ty + rr22 * tz)

            // R_cw' = R_cw * R_res_s^T
            val r00 = m[0] * rr00 + m[1] * rr01 + m[2] * rr02
            val r01 = m[0] * rr10 + m[1] * rr11 + m[2] * rr12
            val r02 = m[0] * rr20 + m[1] * rr21 + m[2] * rr22
            val r10 = m[4] * rr00 + m[5] * rr01 + m[6] * rr02
            val r11 = m[4] * rr10 + m[5] * rr11 + m[6] * rr12
            val r12 = m[4] * rr20 + m[5] * rr21 + m[6] * rr22
            val r20 = m[8] * rr00 + m[9] * rr01 + m[10] * rr02
            val r21 = m[8] * rr10 + m[9] * rr11 + m[10] * rr12
            val r22 = m[8] * rr20 + m[9] * rr21 + m[10] * rr22

            val t0 = m[3] - (r00 * tr0 + r01 * tr1 + r02 * tr2)
            val t1 = m[7] - (r10 * tr0 + r11 * tr1 + r12 * tr2)
            val t2 = m[11] - (r20 * tr0 + r21 * tr1 + r22 * tr2)

            return doubleArrayOf(
                r00, r01, r02, t0,
                r10, r11, r12, t1,
                r20, r21, r22, t2,
                0.0, 0.0, 0.0, 1.0,
            )
        }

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
     *   - Standard VIO (`splatAlign16 == null`):
     *       R_cw' = R_cw * Rz(-dyaw)
     *       t_cw' = t_cw - R_cw' * dt
     *   - 2-World Splat-Locked (`splatAlign16 = T_sv = [R_sv, t_sv]`):
     *       Conjugates `T_res_vio` into the splat world frame (`T_res_splat = T_sv * T_res_vio * T_sv^{-1}`)
     *       so splat-locked knots (`dyaw = 0, dt = 0`) remain untouched to 0.000 mm while unlocked
     *       backside dropout segments close cleanly along VIO's true gravity axis inside `W_splat`.
     */
    fun applyDeltaToWorldToCamera16(
        m: DoubleArray,
        d: KeyframeDelta,
        splatAlign16: DoubleArray? = null,
    ): DoubleArray {
        require(m.size >= 16)
        if (splatAlign16 != null && splatAlign16.size >= 12) {
            val cz = cos(d.dyawRad)
            val sz = sin(d.dyawRad)
            val s00 = splatAlign16[0]; val s01 = splatAlign16[1]; val s02 = splatAlign16[2]; val tx = splatAlign16[3]
            val s10 = splatAlign16[4]; val s11 = splatAlign16[5]; val s12 = splatAlign16[6]; val ty = splatAlign16[7]
            val s20 = splatAlign16[8]; val s21 = splatAlign16[9]; val s22 = splatAlign16[10]; val tz = splatAlign16[11]

            // A = R_sv * Rz(dyaw)
            val a00 = s00 * cz + s01 * sz; val a01 = -s00 * sz + s01 * cz; val a02 = s02
            val a10 = s10 * cz + s11 * sz; val a11 = -s10 * sz + s11 * cz; val a12 = s12
            val a20 = s20 * cz + s21 * sz; val a21 = -s20 * sz + s21 * cz; val a22 = s22

            // R_res = A * R_sv^T
            val rr00 = a00 * s00 + a01 * s01 + a02 * s02
            val rr01 = a00 * s10 + a01 * s11 + a02 * s12
            val rr02 = a00 * s20 + a01 * s21 + a02 * s22
            val rr10 = a10 * s00 + a11 * s01 + a12 * s02
            val rr11 = a10 * s10 + a11 * s11 + a12 * s12
            val rr12 = a10 * s20 + a11 * s21 + a12 * s22
            val rr20 = a20 * s00 + a21 * s01 + a22 * s02
            val rr21 = a20 * s10 + a21 * s11 + a22 * s12
            val rr22 = a20 * s20 + a21 * s21 + a22 * s22

            // t_res = R_sv * dt + t_sv - R_res * t_sv
            val tr0 = (s00 * d.dtx + s01 * d.dty + s02 * d.dtz) + tx - (rr00 * tx + rr01 * ty + rr02 * tz)
            val tr1 = (s10 * d.dtx + s11 * d.dty + s12 * d.dtz) + ty - (rr10 * tx + rr11 * ty + rr12 * tz)
            val tr2 = (s20 * d.dtx + s21 * d.dty + s22 * d.dtz) + tz - (rr20 * tx + rr21 * ty + rr22 * tz)

            // R_cw' = R_cw * R_res^T (multiply each row of R_cw by each row of R_res)
            val r00 = m[0] * rr00 + m[1] * rr01 + m[2] * rr02
            val r01 = m[0] * rr10 + m[1] * rr11 + m[2] * rr12
            val r02 = m[0] * rr20 + m[1] * rr21 + m[2] * rr22
            val r10 = m[4] * rr00 + m[5] * rr01 + m[6] * rr02
            val r11 = m[4] * rr10 + m[5] * rr11 + m[6] * rr12
            val r12 = m[4] * rr20 + m[5] * rr21 + m[6] * rr22
            val r20 = m[8] * rr00 + m[9] * rr01 + m[10] * rr02
            val r21 = m[8] * rr10 + m[9] * rr11 + m[10] * rr12
            val r22 = m[8] * rr20 + m[9] * rr21 + m[10] * rr22

            val t0 = m[3] - (r00 * tr0 + r01 * tr1 + r02 * tr2)
            val t1 = m[7] - (r10 * tr0 + r11 * tr1 + r12 * tr2)
            val t2 = m[11] - (r20 * tr0 + r21 * tr1 + r22 * tr2)

            return doubleArrayOf(
                r00, r01, r02, t0,
                r10, r11, r12, t1,
                r20, r21, r22, t2,
                0.0, 0.0, 0.0, 1.0,
            )
        }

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
     * Lifts a `W_vio -> camera` pose into `W_splat -> camera` via `splatAlign16 = T_sv_base`
     * (`p_splat = R_sv * p_vio + t_sv`), used for pre-lock rows recorded before SplatLock acquired
     * its initial alignment so they share the exact `W_splat` frame as post-lock rows.
     */
    fun liftVioPoseToSplat16(m: DoubleArray, splatAlign16: DoubleArray): DoubleArray {
        require(m.size >= 16 && splatAlign16.size >= 12)
        val s00 = splatAlign16[0]; val s01 = splatAlign16[1]; val s02 = splatAlign16[2]; val tx = splatAlign16[3]
        val s10 = splatAlign16[4]; val s11 = splatAlign16[5]; val s12 = splatAlign16[6]; val ty = splatAlign16[7]
        val s20 = splatAlign16[8]; val s21 = splatAlign16[9]; val s22 = splatAlign16[10]; val tz = splatAlign16[11]
        val r00 = m[0] * s00 + m[1] * s01 + m[2] * s02
        val r01 = m[0] * s10 + m[1] * s11 + m[2] * s12
        val r02 = m[0] * s20 + m[1] * s21 + m[2] * s22
        val r10 = m[4] * s00 + m[5] * s01 + m[6] * s02
        val r11 = m[4] * s10 + m[5] * s11 + m[6] * s12
        val r12 = m[4] * s20 + m[5] * s21 + m[6] * s22
        val r20 = m[8] * s00 + m[9] * s01 + m[10] * s02
        val r21 = m[8] * s10 + m[9] * s11 + m[10] * s12
        val r22 = m[8] * s20 + m[9] * s21 + m[10] * s22
        val t0 = m[3] - (r00 * tx + r01 * ty + r02 * tz)
        val t1 = m[7] - (r10 * tx + r11 * ty + r12 * tz)
        val t2 = m[11] - (r20 * tx + r21 * ty + r22 * tz)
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
        splatAlign16: DoubleArray? = null,
        wideToVioTdShiftSec: Double = 0.0,
        splatFirstAlignTsSec: Double = Double.NaN,
        packedDeltas6DoF: DoubleArray? = null,
        globalBaSummary: String? = null,
        globalBaJson: String? = null,
    ): Result? {
        if (traceBytes != null && traceBytes.isNotEmpty()) {
            runCatching { File(sessionDir, TRACE_FILE).writeBytes(traceBytes) }
                .onFailure { Log.w(TAG, "${sessionDir.name}: failed writing $TRACE_FILE", it) }
        }
        val deltas6 = parseDeltas6DoF(packedDeltas6DoF)
        val use6DoF = deltas6.size >= 2
        val deltas4 = if (!use6DoF && loopCount > 0) parseDeltas(packedDeltas) else emptyList()
        val hasLoopDeltas = use6DoF || (loopCount > 0 && deltas4.size >= 2)
        val canLiftPreLock = splatAlign16 != null && splatAlign16.size >= 12 && splatFirstAlignTsSec.isFinite()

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
                File(sessionDir, REPORT_FILE).writeText(report.toString(2))
            }
        }

        if (!hasLoopDeltas && !canLiftPreLock) {
            if (!diagJson.isNullOrBlank() || !globalBaJson.isNullOrBlank()) {
                writeReport(0, 0, 0.0, 0.0)
            }
            return null
        }

        val activeDeltas6 = if (use6DoF) deltas6 else emptyList()
        val activeDeltas4 = if (!use6DoF && hasLoopDeltas) deltas4 else emptyList()
        var maxShiftMm = 0.0
        var maxRotDeg = 0.0
        if (use6DoF) {
            for (d in activeDeltas6) {
                val shiftMm = sqrt(d.dtx * d.dtx + d.dty * d.dty + d.dtz * d.dtz) * 1000.0
                val angDeg = 2.0 * acos(abs(d.qw).coerceIn(0.0, 1.0)) * (180.0 / PI)
                if (shiftMm > maxShiftMm) maxShiftMm = shiftMm
                if (angDeg > maxRotDeg) maxRotDeg = angDeg
            }
        } else {
            for (d in activeDeltas4) {
                val shiftMm = sqrt(d.dtx * d.dtx + d.dty * d.dty + d.dtz * d.dtz) * 1000.0
                val yawDeg = abs(d.dyawRad) * (180.0 / PI)
                if (shiftMm > maxShiftMm) maxShiftMm = shiftMm
                if (yawDeg > maxRotDeg) maxRotDeg = yawDeg
            }
        }

        val csvUpdated = polishFramesCsv(
            File(sessionDir, "frames.csv"), activeDeltas6, activeDeltas4, splatAlign16, wideToVioTdShiftSec, splatFirstAlignTsSec,
        )
        val splatUpdated = polishSplatManifest(
            File(sessionDir, "splat_session.json"), activeDeltas6, activeDeltas4, splatAlign16, wideToVioTdShiftSec, splatFirstAlignTsSec,
        )
        if (!hasLoopDeltas && csvUpdated == 0 && splatUpdated == 0) {
            if (!diagJson.isNullOrBlank() || !globalBaJson.isNullOrBlank()) {
                writeReport(0, 0, 0.0, 0.0)
            }
            return null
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

    private fun applyPolishedPose(
        vioPose: DoubleArray,
        d: KeyframeDelta,
        vioTsSec: Double,
        splatAlign16: DoubleArray?,
        splatFirstAlignTsSec: Double,
    ): DoubleArray {
        if (splatAlign16 != null && splatAlign16.size >= 12 &&
            splatFirstAlignTsSec.isFinite() && vioTsSec < splatFirstAlignTsSec
        ) {
            val inVio = applyDeltaToWorldToCamera16(vioPose, d, splatAlign16 = null)
            return liftVioPoseToSplat16(inVio, splatAlign16)
        }
        return applyDeltaToWorldToCamera16(vioPose, d, splatAlign16)
    }

    private fun applyPolishedPose6DoF(
        vioPose: DoubleArray,
        d: KeyframeDelta6DoF,
        vioTsSec: Double,
        splatAlign16: DoubleArray?,
        splatFirstAlignTsSec: Double,
    ): DoubleArray {
        if (splatAlign16 != null && splatAlign16.size >= 12 &&
            splatFirstAlignTsSec.isFinite() && vioTsSec < splatFirstAlignTsSec
        ) {
            val inVio = applyDelta6DoFToWorldToCamera16(vioPose, d, splatAlign16 = null)
            return liftVioPoseToSplat16(inVio, splatAlign16)
        }
        return applyDelta6DoFToWorldToCamera16(vioPose, d, splatAlign16)
    }

    private fun polishFramesCsv(
        csv: File,
        deltas6: List<KeyframeDelta6DoF>,
        deltas4: List<KeyframeDelta>,
        splatAlign16: DoubleArray?,
        wideToVioTdShiftSec: Double,
        splatFirstAlignTsSec: Double,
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
                deltas6.isNotEmpty() -> {
                    val d = interpolateDelta6DoF(deltas6, vioTsSec)
                    applyPolishedPose6DoF(vioPose, d, vioTsSec, splatAlign16, splatFirstAlignTsSec)
                }
                deltas4.isNotEmpty() -> {
                    val d = interpolateDelta(deltas4, vioTsSec)
                    applyPolishedPose(vioPose, d, vioTsSec, splatAlign16, splatFirstAlignTsSec)
                }
                splatAlign16 != null && splatAlign16.size >= 12 &&
                    splatFirstAlignTsSec.isFinite() && vioTsSec < splatFirstAlignTsSec -> {
                    liftVioPoseToSplat16(vioPose, splatAlign16)
                }
                else -> {
                    outLines.add(line)
                    continue
                }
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
        splatAlign16: DoubleArray?,
        wideToVioTdShiftSec: Double,
        splatFirstAlignTsSec: Double,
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
            val camIdx = row.optInt("camera_index", 0)
            // camera_index == 0 is Wide (shift by wideToVioTdShiftSec); camera_index == 1 is UW (already in VIO domain).
            val tsShift = if (camIdx == 0) wideToVioTdShiftSec else 0.0
            val vioTsSec = tsNs * 1e-9 + tsShift
            val corrected = when {
                deltas6.isNotEmpty() -> {
                    val d = interpolateDelta6DoF(deltas6, vioTsSec)
                    applyPolishedPose6DoF(vioPose, d, vioTsSec, splatAlign16, splatFirstAlignTsSec)
                }
                deltas4.isNotEmpty() -> {
                    val d = interpolateDelta(deltas4, vioTsSec)
                    applyPolishedPose(vioPose, d, vioTsSec, splatAlign16, splatFirstAlignTsSec)
                }
                splatAlign16 != null && splatAlign16.size >= 12 &&
                    splatFirstAlignTsSec.isFinite() && vioTsSec < splatFirstAlignTsSec -> {
                    liftVioPoseToSplat16(vioPose, splatAlign16)
                }
                else -> continue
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
