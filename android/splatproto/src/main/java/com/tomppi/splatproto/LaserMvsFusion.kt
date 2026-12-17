package com.tomppi.splatproto

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import com.rawmechatronics.easyscanner.NativePoissonMesher
import com.rawmechatronics.easyscanner.SplatExporter
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Accuracy-first metrology fusion of EasyScanner line-laser sweeps, Parallax bundle-adjusted
 * Dense MVS (`dense.ply`), and trained Cross3DGS surfels (`splat.ply`).
 *
 * Pipeline stages:
 * 1. **Consistent BA + VIO pose loading**: auto-detects metric VIO (`|t| <= 10 m`) vs mm board
 *    poses, estimates global BA/VIO step scale, and bridges laser frames between BA keyframes via
 *    bidirectional drift-compensated SE(3) VIO anchoring (never smearing wide curved gaps with
 *    straight-line SLERP).
 * 2. **Unbiased Point-to-Plane metric scale & 6-DOF extrinsic self-calibration**: solves global
 *    scale and camera-frame laser rigid residual `(dR, dt)` via Huber-IRLS Gauss-Newton on exact
 *    BA keyframes against a 3D spatial surface index (eliminating min-Z pixel-buffer bias and
 *    laser-mount / focus residuals).
 * 3. **Rigid-window VIO-regularized Point-to-Plane ICP**: snaps 5-frame local 2D laser patches
 *    onto the BA macro surface (`dense.ply` + `splat.ply`) with monotonic Huber-cost acceptance
 *    and soft VIO Tikhonov anchoring, rejecting drifted sweeps cleanly.
 * 4. **Per-point residual & incidence-angle gating + glare-free HD RGB**: strips grazing rays
 *    (`cos theta < 0.20`) and isolated outliers (`|p2p| > 5 mm`), weights each laser hit by
 *    `cos(incidence)`, and samples laser-glare-free HD RGB from neighboring BA keyframes.
 * 5. **Weighted Screened Poisson + Kazhdan SurfaceTrimmer density trimming**: integrates weighted
 *    colored laser sweeps + Dense MVS + Cross3DGS surfels into the native off-heap TSDF and
 *    exports metric binary STL (`fused-mesh.stl`), colored mesh PLY (`fused-mesh.ply`), and
 *    merged point cloud (`fused-cloud.ply` + `.splat`).
 */
object LaserMvsFusion {
    private const val TAG = "LaserMvsFusion"

    /** World -> camera rigid pose: p_cam = R * p_world + t, with unit quaternion q = [w, x, y, z]. */
    data class CameraPose(
        val r: DoubleArray,
        val t: DoubleArray,
        val q: DoubleArray,
    ) {
        /** Camera centre in world coordinates: C = -R^T * t. */
        fun centre(): DoubleArray = doubleArrayOf(
            -(r[0] * t[0] + r[3] * t[1] + r[6] * t[2]),
            -(r[1] * t[0] + r[4] * t[1] + r[7] * t[2]),
            -(r[2] * t[0] + r[5] * t[1] + r[8] * t[2]),
        )

        fun scaled(scale: Double): CameraPose = CameraPose(
            r.copyOf(),
            doubleArrayOf(t[0] * scale, t[1] * scale, t[2] * scale),
            q.copyOf(),
        )
    }

    data class DenseCloud(
        val xyzNxyz: FloatArray,
        val rgb: ByteArray,
        val count: Int,
        val hasNormals: Boolean,
        val weights: FloatArray? = null,
        val units: String? = null,
    )

    data class ColorSource(
        val file: File,
        val pose: CameraPose,
    )

    data class MaskView(
        val pose: CameraPose,
        val mask: ByteArray,
        val w: Int,
        val h: Int,
    )

    data class LaserFrame(
        val frame: Int,
        val timestampNs: Long,
        val pose: CameraPose,
        val pointsCamM: FloatArray,
        val keyframeFile: File?,
        val keyframePose: CameraPose?,
        val vioAnchored: Boolean = false,
        val colorSources: List<ColorSource> = emptyList(),
        val isExactKeyframe: Boolean = false,
        val focusDiopters: Double = Double.NaN,
    )

    data class BaFromVioAlignment(
        val scale: Double,
        val rAlign: DoubleArray,
        val tAlign: DoubleArray,
        val medianPosErrM: Double,
        val medianRotErrDeg: Double,
        val pairCount: Int,
        val scaleRelIqr: Double,
    ) {
        /** Maps a VIO world->camera pose directly into the scaled BA world frame. */
        fun apply(vioPose: CameraPose): CameraPose {
            val rOut = matMul3BT(vioPose.r, rAlign)
            val cv = vioPose.centre()
            val cx = scale * (rAlign[0] * cv[0] + rAlign[1] * cv[1] + rAlign[2] * cv[2]) + tAlign[0]
            val cy = scale * (rAlign[3] * cv[0] + rAlign[4] * cv[1] + rAlign[5] * cv[2]) + tAlign[1]
            val cz = scale * (rAlign[6] * cv[0] + rAlign[7] * cv[1] + rAlign[8] * cv[2]) + tAlign[2]
            val tOut = doubleArrayOf(
                -(rOut[0] * cx + rOut[1] * cy + rOut[2] * cz),
                -(rOut[3] * cx + rOut[4] * cy + rOut[5] * cz),
                -(rOut[6] * cx + rOut[7] * cy + rOut[8] * cz),
            )
            return CameraPose(rOut, tOut, matToQuat(rOut))
        }
    }

    data class MetricScaleResolution(
        val scale: Double,
        val source: String,
    )

    data class LaserPlaneCalibration(
        val normal: DoubleArray,
        val distanceM: Double,
        val focusK: Double,
        val refFocusDiopters: Double,
        val applied: Boolean,
        val tiltDeg: Double,
        val scaleRatio: Double,
        val beforeMedianMm: Double,
        val afterMedianMm: Double,
        val matchedPoints: Int,
    )

    data class ExtrinsicCorrection(
        val r: DoubleArray,
        val t: DoubleArray,
        val applied: Boolean,
        val rotDeg: Double,
        val transMm: Double,
        val beforeMedianMm: Double,
        val afterMedianMm: Double,
    )

    data class IcpSummary(
        val frames: List<LaserFrame>,
        val acceptedFrames: Int,
        val rejectedFrames: Int,
        val preMedianMm: Double,
        val postMedianMm: Double,
    )

    data class MeshResult(
        val stlFile: File,
        val meshPlyFile: File?,
        val triangles: Int,
        val inputPoints: Int,
        val voxelMm: Float,
        val laserPoints: Int = 0,
        val mvsPoints: Int = 0,
        val splatPoints: Int = 0,
    )

    data class Result(
        val stlFile: File,
        val meshPlyFile: File?,
        val cloudPlyFile: File,
        val laserRefinedPlyFile: File?,
        val previewSplatFile: File?,
        val laserSplatFile: File?,
        val triangles: Int,
        val laserPoints: Int,
        val mvsPoints: Int,
        val laserScale: Double,
        val voxelMm: Float,
        val maskFiltered: Boolean,
        val vioAnchoredFrames: Int = 0,
        val splatPoints: Int = 0,
        val preIcpMedianMm: Float = 0f,
        val postIcpMedianMm: Float = 0f,
        val icpAcceptedFrames: Int = 0,
        val icpRejectedFrames: Int = 0,
        val gapFillPoints: Int = 0,
        val editableCloudPlyFile: File? = null,
        val scaleSource: String = "",
        val planeCalApplied: Boolean = false,
        val planeCalBeforeMm: Float = 0f,
        val planeCalAfterMm: Float = 0f,
    )

    // =========================================================================
    // Exact 3D Spatial Surface Index for Point-to-Plane Metrology
    // =========================================================================

    data class SurfaceHit(
        val px: Double,
        val py: Double,
        val pz: Double,
        val nx: Double,
        val ny: Double,
        val nz: Double,
        val dist: Double,
        val signedP2p: Double,
    )

    /**
     * Exact 3D spatial-hash index over oriented surface points `(p, n)` for fast nearest-surface
     * point-to-plane queries during scale calibration, extrinsic refinement, ICP, and gating.
     */
    class SurfaceIndex(
        private val xyzNxyz: FloatArray,
        val count: Int,
        private val cellM: Double = 0.006,
    ) {
        private val effCellM = cellM.coerceAtLeast(0.002)
        private val invCell = 1.0 / effCellM
        private val buckets = HashMap<Long, IntArray>(min(count, 200_000))

        init {
            val counts = HashMap<Long, Int>(min(count, 200_000))
            val keys = LongArray(count)
            val valid = BooleanArray(count)
            for (i in 0 until count) {
                val fo = i * 6
                val x = xyzNxyz[fo].toDouble()
                val y = xyzNxyz[fo + 1].toDouble()
                val z = xyzNxyz[fo + 2].toDouble()
                val nx = xyzNxyz[fo + 3].toDouble()
                val ny = xyzNxyz[fo + 4].toDouble()
                val nz = xyzNxyz[fo + 5].toDouble()
                if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
                val nl = nx * nx + ny * ny + nz * nz
                if (!nl.isFinite() || nl < 1e-4) continue
                val k = pack(floor(x * invCell).toInt(), floor(y * invCell).toInt(), floor(z * invCell).toInt())
                keys[i] = k
                valid[i] = true
                counts[k] = (counts[k] ?: 0) + 1
            }
            val cursors = HashMap<Long, Int>(counts.size * 2)
            val seenCounts = HashMap<Long, Int>(counts.size * 2)
            for ((k, c) in counts) {
                // Cap per-cell samples at 64 with uniform reservoir sampling so dense buckets
                // never silently discard appended splatSurfels.
                buckets[k] = IntArray(min(c, 64))
                cursors[k] = 0
                seenCounts[k] = 0
            }
            for (i in 0 until count) {
                if (!valid[i]) continue
                val k = keys[i]
                val arr = buckets[k] ?: continue
                val totalInCell = counts[k] ?: continue
                val seen = seenCounts[k] ?: 0
                seenCounts[k] = seen + 1
                val cur = cursors[k] ?: 0
                if (cur < arr.size && (totalInCell <= arr.size || (seen.toLong() * arr.size) / totalInCell >= cur)) {
                    arr[cur] = i
                    cursors[k] = cur + 1
                }
            }
        }

        private fun pack(gx: Int, gy: Int, gz: Int): Long =
            ((gx.toLong() + 500_000L) shl 40) or ((gy.toLong() + 500_000L) shl 20) or (gz.toLong() + 500_000L)

        fun isEmpty(): Boolean = buckets.isEmpty()

        /** Builds a coarser spatial index over the same surface points for wide-radius coarse search. */
        fun coarseCopy(newCellM: Double = 0.022, maxPoints: Int = 60_000): SurfaceIndex {
            if (count <= 0) return SurfaceIndex(FloatArray(0), 0, newCellM)
            val step = max(1, (count + maxPoints - 1) / maxPoints)
            if (step == 1) return SurfaceIndex(xyzNxyz, count, newCellM)
            val cap = (count + step - 1) / step
            val buf = FloatArray(cap * 6)
            var out = 0
            var i = 0
            while (i < count && out < cap) {
                System.arraycopy(xyzNxyz, i * 6, buf, out * 6, 6)
                out++
                i += step
            }
            return SurfaceIndex(buf, out, newCellM)
        }

        /** Finds the exact nearest oriented surface point within [maxDistM] (up to 6-cell radius). */
        fun findNearest(wx: Double, wy: Double, wz: Double, maxDistM: Double): SurfaceHit? {
            if (buckets.isEmpty() || !maxDistM.isFinite() || maxDistM <= 0.0) return null
            val gx = floor(wx * invCell).toInt()
            val gy = floor(wy * invCell).toInt()
            val gz = floor(wz * invCell).toInt()
            val rCells = ceil(maxDistM / effCellM).toInt().coerceIn(1, 6)
            var bestD2 = maxDistM * maxDistM
            var bestIdx = -1
            for (oz in -rCells..rCells) {
                for (oy in -rCells..rCells) {
                    for (ox in -rCells..rCells) {
                        val arr = buckets[pack(gx + ox, gy + oy, gz + oz)] ?: continue
                        for (idx in arr) {
                            val fo = idx * 6
                            val dx = wx - xyzNxyz[fo].toDouble()
                            val dy = wy - xyzNxyz[fo + 1].toDouble()
                            val dz = wz - xyzNxyz[fo + 2].toDouble()
                            val d2 = dx * dx + dy * dy + dz * dz
                            if (d2 < bestD2) {
                                bestD2 = d2
                                bestIdx = idx
                            }
                        }
                    }
                }
            }
            if (bestIdx < 0) return null
            val fo = bestIdx * 6
            val px = xyzNxyz[fo].toDouble()
            val py = xyzNxyz[fo + 1].toDouble()
            val pz = xyzNxyz[fo + 2].toDouble()
            var nx = xyzNxyz[fo + 3].toDouble()
            var ny = xyzNxyz[fo + 4].toDouble()
            var nz = xyzNxyz[fo + 5].toDouble()
            val nl = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-9)
            nx /= nl; ny /= nl; nz /= nl
            val p2p = (wx - px) * nx + (wy - py) * ny + (wz - pz) * nz
            return SurfaceHit(px, py, pz, nx, ny, nz, sqrt(bestD2), p2p)
        }

        companion object {
            fun fromClouds(
                dense: DenseCloud,
                splatSurfels: DenseCloud? = null,
                cellM: Double = 0.006,
                maxPoints: Int = 1_500_000,
            ): SurfaceIndex {
                val nDense = if (dense.hasNormals) dense.count else 0
                val nSplat = if (splatSurfels != null && splatSurfels.hasNormals) splatSurfels.count else 0
                val total = nDense + nSplat
                if (total <= 0) return SurfaceIndex(FloatArray(0), 0, cellM)
                val step = max(1, (total + maxPoints - 1) / maxPoints)
                val cap = (total + step - 1) / step
                val buf = FloatArray(cap * 6)
                var out = 0
                var i = 0
                while (i < nDense && out < cap) {
                    System.arraycopy(dense.xyzNxyz, i * 6, buf, out * 6, 6)
                    out++
                    i += step
                }
                if (splatSurfels != null && nSplat > 0) {
                    var j = 0
                    while (j < nSplat && out < cap) {
                        System.arraycopy(splatSurfels.xyzNxyz, j * 6, buf, out * 6, 6)
                        out++
                        j += step
                    }
                }
                return SurfaceIndex(buf, out, cellM)
            }
        }
    }

    // =========================================================================
    // SE(3) Math & Linear Algebra Helpers
    // =========================================================================

    fun quatToMat(q: DoubleArray): DoubleArray {
        val w = q[0]; val x = q[1]; val y = q[2]; val z = q[3]
        return doubleArrayOf(
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        )
    }

    fun matToQuat(r: DoubleArray): DoubleArray {
        val trace = r[0] + r[4] + r[8]
        val w: Double; val x: Double; val y: Double; val z: Double
        if (trace > 0.0) {
            val s = sqrt(trace + 1.0) * 2.0
            w = 0.25 * s; x = (r[7] - r[5]) / s; y = (r[2] - r[6]) / s; z = (r[3] - r[1]) / s
        } else if (r[0] > r[4] && r[0] > r[8]) {
            val s = sqrt(1.0 + r[0] - r[4] - r[8]) * 2.0
            w = (r[7] - r[5]) / s; x = 0.25 * s; y = (r[1] + r[3]) / s; z = (r[2] + r[6]) / s
        } else if (r[4] > r[8]) {
            val s = sqrt(1.0 + r[4] - r[0] - r[8]) * 2.0
            w = (r[2] - r[6]) / s; x = (r[1] + r[3]) / s; y = 0.25 * s; z = (r[5] + r[7]) / s
        } else {
            val s = sqrt(1.0 + r[8] - r[0] - r[4]) * 2.0
            w = (r[3] - r[1]) / s; x = (r[2] + r[6]) / s; y = (r[5] + r[7]) / s; z = 0.25 * s
        }
        val n = sqrt(w * w + x * x + y * y + z * z).coerceAtLeast(1e-12)
        return doubleArrayOf(w / n, x / n, y / n, z / n)
    }

    private fun rodrigues(rx: Double, ry: Double, rz: Double): DoubleArray {
        val th = sqrt(rx * rx + ry * ry + rz * rz)
        if (!th.isFinite() || th < 1e-10) {
            return doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        }
        val kx = rx / th; val ky = ry / th; val kz = rz / th
        val c = cos(th); val s = sin(th); val v = 1.0 - c
        return doubleArrayOf(
            c + kx * kx * v, kx * ky * v - kz * s, kx * kz * v + ky * s,
            ky * kx * v + kz * s, c + ky * ky * v, ky * kz * v - kx * s,
            kz * kx * v - ky * s, kz * ky * v + kx * s, c + kz * kz * v,
        )
    }

    /** Logarithm map SO(3) -> axis-angle vector (rx, ry, rz) in radians. */
    private fun rotLog(r: DoubleArray): DoubleArray {
        val cosTh = ((r[0] + r[4] + r[8] - 1.0) * 0.5).coerceIn(-1.0, 1.0)
        val th = acos(cosTh)
        if (!th.isFinite() || th < 1e-8) {
            return doubleArrayOf(0.5 * (r[7] - r[5]), 0.5 * (r[2] - r[6]), 0.5 * (r[3] - r[1]))
        }
        val s = sin(th)
        if (abs(s) < 1e-8) return doubleArrayOf(0.0, 0.0, 0.0)
        val f = th / (2.0 * s)
        return doubleArrayOf((r[7] - r[5]) * f, (r[2] - r[6]) * f, (r[3] - r[1]) * f)
    }

    private fun matMul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (i in 0 until 3) {
            val i3 = i * 3
            for (j in 0 until 3) {
                out[i3 + j] = a[i3] * b[j] + a[i3 + 1] * b[3 + j] + a[i3 + 2] * b[6 + j]
            }
        }
        return out
    }

    private fun matMul3AT(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (i in 0 until 3) {
            for (j in 0 until 3) {
                out[i * 3 + j] = a[i] * b[j] + a[3 + i] * b[3 + j] + a[6 + i] * b[6 + j]
            }
        }
        return out
    }

    private fun matMul3BT(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (i in 0 until 3) {
            val i3 = i * 3
            for (j in 0 until 3) {
                val j3 = j * 3
                out[i3 + j] = a[i3] * b[j3] + a[i3 + 1] * b[j3 + 1] + a[i3 + 2] * b[j3 + 2]
            }
        }
        return out
    }

    private fun rotationAngleDeg(ra: DoubleArray, rb: DoubleArray): Double {
        var tr = 0.0
        for (i in 0 until 9) tr += ra[i] * rb[i]
        val c = ((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)
        return Math.toDegrees(acos(c))
    }

    private fun dist3(a: DoubleArray, b: DoubleArray): Double {
        val dx = a[0] - b[0]; val dy = a[1] - b[1]; val dz = a[2] - b[2]
        return sqrt(dx * dx + dy * dy + dz * dz)
    }

    /** Solves 6x6 linear system A * x = b via partial-pivoting Gaussian elimination. */
    private fun solve6x6(a: DoubleArray, b: DoubleArray): DoubleArray? {
        val m = Array(6) { r -> DoubleArray(7) { c -> if (c < 6) a[r * 6 + c] else b[r] } }
        for (col in 0 until 6) {
            var piv = col
            var best = abs(m[col][col])
            for (r in col + 1 until 6) {
                val v = abs(m[r][col])
                if (v > best) { best = v; piv = r }
            }
            if (!best.isFinite() || best < 1e-12) return null
            if (piv != col) {
                val tmp = m[col]; m[col] = m[piv]; m[piv] = tmp
            }
            val inv = 1.0 / m[col][col]
            for (j in col until 7) m[col][j] *= inv
            for (r in 0 until 6) {
                if (r == col) continue
                val f = m[r][col]
                if (f == 0.0) continue
                for (j in col until 7) m[r][j] -= f * m[col][j]
            }
        }
        val x = DoubleArray(6) { m[it][6] }
        return if (x.all { it.isFinite() }) x else null
    }

    /**
     * Analytic Jacobi eigendecomposition of a 3x3 symmetric matrix `[cxx, cxy, cxz, cyy, cyz, czz]`.
     * Returns `DoubleArray(6)` = `[nx, ny, nz, lambdaMin, lambdaMid, lambdaMax]` where `(nx, ny, nz)`
     * is the unit eigenvector corresponding to `lambdaMin`.
     */
    internal fun smallestEigenvector3x3(
        cxx: Double,
        cxy: Double,
        cxz: Double,
        cyy: Double,
        cyz: Double,
        czz: Double,
    ): DoubleArray {
        val a = arrayOf(
            doubleArrayOf(cxx, cxy, cxz),
            doubleArrayOf(cxy, cyy, cyz),
            doubleArrayOf(cxz, cyz, czz),
        )
        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (sweep in 0 until 12) {
            var p = 0; var q = 1; var best = abs(a[0][1])
            if (abs(a[0][2]) > best) { best = abs(a[0][2]); p = 0; q = 2 }
            if (abs(a[1][2]) > best) { best = abs(a[1][2]); p = 1; q = 2 }
            if (best < 1e-15) break
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            val tau = (aqq - app) / (2.0 * apq)
            val t = if (tau >= 0.0) 1.0 / (tau + sqrt(1.0 + tau * tau)) else -1.0 / (-tau + sqrt(1.0 + tau * tau))
            val c = 1.0 / sqrt(1.0 + t * t)
            val s = t * c
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0; a[q][p] = 0.0
            val r = 3 - p - q
            val arp = a[r][p]; val arq = a[r][q]
            a[r][p] = c * arp - s * arq; a[p][r] = a[r][p]
            a[r][q] = s * arp + c * arq; a[q][r] = a[r][q]
            for (i in 0 until 3) {
                val vip = v[i][p]; val viq = v[i][q]
                v[i][p] = c * vip - s * viq
                v[i][q] = s * vip + c * viq
            }
        }
        val order = intArrayOf(0, 1, 2)
        for (i in 0 until 2) {
            for (j in i + 1 until 3) {
                if (a[order[j]][order[j]] < a[order[i]][order[i]]) {
                    val tmp = order[i]; order[i] = order[j]; order[j] = tmp
                }
            }
        }
        val iMin = order[0]; val iMid = order[1]; val iMax = order[2]
        val nx = v[0][iMin]; val ny = v[1][iMin]; val nz = v[2][iMin]
        val nl = sqrt(nx * nx + ny * ny + nz * nz).coerceAtLeast(1e-12)
        return doubleArrayOf(
            nx / nl, ny / nl, nz / nl,
            max(0.0, a[iMin][iMin]), max(0.0, a[iMid][iMid]), max(0.0, a[iMax][iMax]),
        )
    }

    /**
     * Fits a robust global Sim(3) alignment mapping VIO world poses to BA world poses across all
     * matched Pass-1 keyframes (`>= 3` pairs). Enables arbitrary-length Pass-2 laser sweeps (1,000+
     * frames after Pass 1) to transform accurately into the BA world without single-frame lever-arm.
     */
    fun fitGlobalBaFromVio(
        baPoses: List<CameraPose>,
        vioPoses: List<CameraPose>,
        fixedScale: Double? = null,
    ): BaFromVioAlignment? {
        val n = min(baPoses.size, vioPoses.size)
        if (n < 3) return null

        // 1. Pairwise scale estimation (wide + adjacent baselines for low noise).
        val ratios = ArrayList<Double>(min(400, n * 4))
        val strides = intArrayOf(1, 2, 4, max(1, n / 5), max(1, n / 3))
        for (st in strides) {
            var i = 0
            while (i + st < n) {
                val dVio = dist3(vioPoses[i].centre(), vioPoses[i + st].centre())
                val dBa = dist3(baPoses[i].centre(), baPoses[i + st].centre())
                if (dVio > 0.025 && dBa > 0.005) {
                    val r = dBa / dVio
                    if (r.isFinite() && r in 0.05..20.0) ratios.add(r)
                }
                i++
            }
        }
        val estScale: Double
        val relIqr: Double
        if (ratios.size >= 3) {
            ratios.sort()
            estScale = ratios[ratios.size / 2]
            relIqr = (ratios[(ratios.size * 3) / 4] - ratios[ratios.size / 4]) / max(1e-6, estScale)
        } else {
            estScale = 1.0
            relIqr = 1.0
        }
        val scale = fixedScale ?: estScale

        // 2. Robust rotation R_align = R_ba^T * R_vio via quaternion medoid + inlier mean.
        val quats = Array(n) { i -> matToQuat(matMul3AT(baPoses[i].r, vioPoses[i].r)) }
        var bestMed = 0
        var bestScore = Double.POSITIVE_INFINITY
        val evalStep = max(1, n / 40)
        var ci = 0
        while (ci < n) {
            val qc = quats[ci]
            var s = 0.0
            for (j in 0 until n) {
                val qj = quats[j]
                val d = abs(qc[0] * qj[0] + qc[1] * qj[1] + qc[2] * qj[2] + qc[3] * qj[3]).coerceIn(0.0, 1.0)
                s += 1.0 - d
            }
            if (s < bestScore) { bestScore = s; bestMed = ci }
            ci += evalStep
        }
        val qMed = quats[bestMed]
        var aw = 0.0; var ax = 0.0; var ay = 0.0; var az = 0.0
        val cosGate = cos(Math.toRadians(12.0) * 0.5) // |q1 . q2| >= cos(angle/2)
        var rInliers = 0
        for (i in 0 until n) {
            val qi = quats[i]
            var dot = qMed[0] * qi[0] + qMed[1] * qi[1] + qMed[2] * qi[2] + qMed[3] * qi[3]
            if (abs(dot) >= cosGate) {
                val sign = if (dot < 0.0) -1.0 else 1.0
                aw += sign * qi[0]; ax += sign * qi[1]; ay += sign * qi[2]; az += sign * qi[3]
                rInliers++
            }
        }
        if (rInliers < 2) {
            aw = qMed[0]; ax = qMed[1]; ay = qMed[2]; az = qMed[3]
        }
        val qn = sqrt(aw * aw + ax * ax + ay * ay + az * az).coerceAtLeast(1e-12)
        val rAlign = quatToMat(doubleArrayOf(aw / qn, ax / qn, ay / qn, az / qn))

        // 3. Robust translation t_align = median(C_ba - scale * R_align * C_vio).
        val txs = ArrayList<Double>(n)
        val tys = ArrayList<Double>(n)
        val tzs = ArrayList<Double>(n)
        val rotErrs = ArrayList<Double>(n)
        for (i in 0 until n) {
            val rPred = matMul3BT(vioPoses[i].r, rAlign)
            val rErr = rotationAngleDeg(rPred, baPoses[i].r)
            if (rErr.isFinite()) rotErrs.add(rErr)
            if (!rErr.isFinite() || rErr > 15.0) continue
            val cBa = baPoses[i].centre()
            val cVio = vioPoses[i].centre()
            txs.add(cBa[0] - scale * (rAlign[0] * cVio[0] + rAlign[1] * cVio[1] + rAlign[2] * cVio[2]))
            tys.add(cBa[1] - scale * (rAlign[3] * cVio[0] + rAlign[4] * cVio[1] + rAlign[5] * cVio[2]))
            tzs.add(cBa[2] - scale * (rAlign[6] * cVio[0] + rAlign[7] * cVio[1] + rAlign[8] * cVio[2]))
        }
        if (txs.size < 3 || rotErrs.isEmpty()) return null
        val txsS = txs.sorted(); val tysS = tys.sorted(); val tzsS = tzs.sorted()
        val mTx = txsS[txsS.size / 2]; val mTy = tysS[tysS.size / 2]; val mTz = tzsS[tzsS.size / 2]

        // Refine translation with trimmed inlier mean for sub-millimetre stability.
        val tGate = max(0.03 * scale, 0.025)
        var sTx = 0.0; var sTy = 0.0; var sTz = 0.0; var tInl = 0
        for (i in txs.indices) {
            val dx = txs[i] - mTx; val dy = tys[i] - mTy; val dz = tzs[i] - mTz
            if (dx * dx + dy * dy + dz * dz <= tGate * tGate) {
                sTx += txs[i]; sTy += tys[i]; sTz += tzs[i]; tInl++
            }
        }
        val tAlign = if (tInl >= 3) {
            doubleArrayOf(sTx / tInl, sTy / tInl, sTz / tInl)
        } else {
            doubleArrayOf(mTx, mTy, mTz)
        }

        // 4. Measure residuals across all pairs.
        val posErrs = ArrayList<Double>(n)
        for (i in 0 until n) {
            val cVio = vioPoses[i].centre()
            val px = scale * (rAlign[0] * cVio[0] + rAlign[1] * cVio[1] + rAlign[2] * cVio[2]) + tAlign[0]
            val py = scale * (rAlign[3] * cVio[0] + rAlign[4] * cVio[1] + rAlign[5] * cVio[2]) + tAlign[1]
            val pz = scale * (rAlign[6] * cVio[0] + rAlign[7] * cVio[1] + rAlign[8] * cVio[2]) + tAlign[2]
            val cBa = baPoses[i].centre()
            val d = sqrt((px - cBa[0]) * (px - cBa[0]) + (py - cBa[1]) * (py - cBa[1]) + (pz - cBa[2]) * (pz - cBa[2]))
            if (d.isFinite()) posErrs.add(d)
        }
        if (posErrs.isEmpty()) return null
        posErrs.sort(); rotErrs.sort()
        val medPos = posErrs[posErrs.size / 2]
        val medRot = rotErrs[rotErrs.size / 2]
        if (medRot > 10.0 || medPos > max(0.08 * scale, 0.06)) return null
        return BaFromVioAlignment(
            scale = scale,
            rAlign = rAlign,
            tAlign = tAlign,
            medianPosErrM = medPos,
            medianRotErrDeg = medRot,
            pairCount = n,
            scaleRelIqr = relIqr,
        )
    }

    // =========================================================================
    // COLMAP & Hybrid Pose Parsing + VIO-Anchored SE(3) Interpolation
    // =========================================================================

    /**
     * Parses COLMAP `sparse/0/images.txt` into world->camera poses keyed by image filename.
     * Strictly follows COLMAP's 2-line-per-image format (skipping each image's paired `POINTS2D[]`
     * line so 2D keypoints are never misread as fake poses) and optionally filters to [onlyCameraId].
     */
    fun readColmapPoses(file: File, onlyCameraId: Int? = null): Map<String, CameraPose>? {
        if (!file.isFile) return null
        val all = HashMap<String, CameraPose>()
        val filtered = if (onlyCameraId != null) HashMap<String, CameraPose>() else null
        val lines = file.readLines()
        var i = 0
        while (i < lines.size) {
            val s = lines[i].trim()
            i++
            if (s.isEmpty() || s.startsWith("#")) continue
            val p = s.split(Regex("\\s+"))
            if (p.size < 10) continue
            if (p[0].toIntOrNull() == null) continue
            val qw = p[1].toDoubleOrNull() ?: continue
            val qx = p[2].toDoubleOrNull() ?: continue
            val qy = p[3].toDoubleOrNull() ?: continue
            val qz = p[4].toDoubleOrNull() ?: continue
            val tx = p[5].toDoubleOrNull() ?: continue
            val ty = p[6].toDoubleOrNull() ?: continue
            val tz = p[7].toDoubleOrNull() ?: continue
            val camId = p[8].toIntOrNull() ?: continue
            val name = p.subList(9, p.size).joinToString(" ")
            // Skip paired POINTS2D[] observation line immediately following every image header line.
            if (i < lines.size) i++
            val n = sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
            if (n < 1e-12) continue
            val q = doubleArrayOf(qw / n, qx / n, qy / n, qz / n)
            val pose = CameraPose(quatToMat(q), doubleArrayOf(tx, ty, tz), q)
            all[name] = pose
            if (filtered != null && camId == onlyCameraId) {
                filtered[name] = pose
            }
        }
        return if (filtered != null && filtered.isNotEmpty()) filtered else all
    }

    /** Parses a whitespace-separated row-major 4x4 world->camera pose string. */
    fun parsePose16String(raw: String, translationScale: Double = 1.0): CameraPose? {
        if (raw.isBlank()) return null
        val parts = raw.trim().split(Regex("\\s+"))
        if (parts.size < 16) return null
        val v = DoubleArray(16)
        for (i in 0 until 16) {
            val d = parts[i].toDoubleOrNull() ?: return null
            if (!d.isFinite()) return null
            v[i] = d
        }
        val r = doubleArrayOf(v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10])
        val det = r[0] * (r[4] * r[8] - r[5] * r[7]) -
            r[1] * (r[3] * r[8] - r[5] * r[6]) +
            r[2] * (r[3] * r[7] - r[4] * r[6])
        if (!det.isFinite() || abs(det - 1.0) > 0.15) return null
        val q = matToQuat(r)
        val t = doubleArrayOf(v[3] * translationScale, v[7] * translationScale, v[11] * translationScale)
        return CameraPose(quatToMat(q), t, q)
    }

    /**
     * Propagates [baAnchor] forward/backward using the relative VIO SE(3) motion from [vioAnchor]
     * to [vioTarget]. Works under arbitrary world-frame rotations, origins, and metric scales.
     */
    fun propagateFromAnchor(
        baAnchor: CameraPose,
        vioAnchor: CameraPose,
        vioTarget: CameraPose,
        vioToPoseScale: Double = 1.0,
    ): CameraPose {
        val rel = matMul3BT(vioTarget.r, vioAnchor.r) // R_vioTarget * R_vioAnchor^T
        val rOut = matMul3(rel, baAnchor.r)
        val cva = vioAnchor.centre()
        val cvt = vioTarget.centre()
        val dvx = cvt[0] - cva[0]; val dvy = cvt[1] - cva[1]; val dvz = cvt[2] - cva[2]
        val rva = vioAnchor.r
        val dcx = rva[0] * dvx + rva[1] * dvy + rva[2] * dvz
        val dcy = rva[3] * dvx + rva[4] * dvy + rva[5] * dvz
        val dcz = rva[6] * dvx + rva[7] * dvy + rva[8] * dvz
        val rba = baAnchor.r
        val cba = baAnchor.centre()
        val cx = cba[0] + vioToPoseScale * (rba[0] * dcx + rba[3] * dcy + rba[6] * dcz)
        val cy = cba[1] + vioToPoseScale * (rba[1] * dcx + rba[4] * dcy + rba[7] * dcz)
        val cz = cba[2] + vioToPoseScale * (rba[2] * dcx + rba[5] * dcy + rba[8] * dcz)
        val tOut = doubleArrayOf(
            -(rOut[0] * cx + rOut[1] * cy + rOut[2] * cz),
            -(rOut[3] * cx + rOut[4] * cy + rOut[5] * cz),
            -(rOut[6] * cx + rOut[7] * cy + rOut[8] * cz),
        )
        return CameraPose(rOut, tOut, matToQuat(rOut))
    }

    /**
     * Drift-compensated bidirectional VIO-anchored SE(3) interpolation between BA keyframes
     * [baA] and [baB]. Returns `null` if VIO fails consistency checks.
     */
    fun interpolatePoseVioAnchored(
        baA: CameraPose,
        baB: CameraPose,
        vioA: CameraPose,
        vioB: CameraPose,
        vioTarget: CameraPose,
        alphaRaw: Double,
        vioToPoseScale: Double = 1.0,
    ): CameraPose? {
        val alpha = alphaRaw.coerceIn(0.0, 1.0)
        if (alpha <= 1e-9) return CameraPose(baA.r.copyOf(), baA.t.copyOf(), baA.q.copyOf())
        if (alpha >= 1.0 - 1e-9) return CameraPose(baB.r.copyOf(), baB.t.copyOf(), baB.q.copyOf())

        val fwdB = propagateFromAnchor(baA, vioA, vioB, vioToPoseScale)
        val rotErrDeg = rotationAngleDeg(fwdB.r, baB.r)
        if (!rotErrDeg.isFinite() || rotErrDeg > 18.0) return null

        val dBa = dist3(baA.centre(), baB.centre())
        val dVio = dist3(vioA.centre(), vioB.centre()) * vioToPoseScale
        val maxSpan = 1.5 * vioToPoseScale
        if (dVio > maxSpan || dBa > maxSpan) return null
        if (dBa > 0.02 * vioToPoseScale) {
            val ratio = dVio / dBa
            if (ratio !in 0.35..2.8) return null
        }
        val endpointPosErr = dist3(fwdB.centre(), baB.centre())
        if (endpointPosErr > max(0.06 * vioToPoseScale, 0.70 * dBa)) return null

        val dA = dist3(vioA.centre(), vioTarget.centre()) * vioToPoseScale
        val dB = dist3(vioB.centre(), vioTarget.centre()) * vioToPoseScale
        val maxDetour = max(0.20 * vioToPoseScale, 2.5 * max(dBa, dVio))
        if (dA > maxDetour || dB > maxDetour) return null

        val fwd = propagateFromAnchor(baA, vioA, vioTarget, vioToPoseScale)
        val bwd = propagateFromAnchor(baB, vioB, vioTarget, vioToPoseScale)
        return interpolatePose(fwd, bwd, alpha)
    }

    /** Smooth SE(3) SLERP + linear camera-centre interpolation. */
    fun interpolatePose(a: CameraPose, b: CameraPose, alphaRaw: Double): CameraPose {
        val alpha = alphaRaw.coerceIn(0.0, 1.0)
        if (alpha <= 1e-9) return CameraPose(a.r.copyOf(), a.t.copyOf(), a.q.copyOf())
        if (alpha >= 1.0 - 1e-9) return CameraPose(b.r.copyOf(), b.t.copyOf(), b.q.copyOf())

        var bw = b.q[0]; var bx = b.q[1]; var by = b.q[2]; var bz = b.q[3]
        var dot = a.q[0] * bw + a.q[1] * bx + a.q[2] * by + a.q[3] * bz
        if (dot < 0.0) {
            dot = -dot; bw = -bw; bx = -bx; by = -by; bz = -bz
        }
        val q = if (dot > 0.9995) {
            val w = a.q[0] + (bw - a.q[0]) * alpha
            val x = a.q[1] + (bx - a.q[1]) * alpha
            val y = a.q[2] + (by - a.q[2]) * alpha
            val z = a.q[3] + (bz - a.q[3]) * alpha
            val n = sqrt(w * w + x * x + y * y + z * z).coerceAtLeast(1e-12)
            doubleArrayOf(w / n, x / n, y / n, z / n)
        } else {
            val theta = acos(dot.coerceIn(-1.0, 1.0))
            val invSin = 1.0 / sin(theta)
            val w0 = sin((1.0 - alpha) * theta) * invSin
            val w1 = sin(alpha * theta) * invSin
            doubleArrayOf(
                a.q[0] * w0 + bw * w1,
                a.q[1] * w0 + bx * w1,
                a.q[2] * w0 + by * w1,
                a.q[3] * w0 + bz * w1,
            )
        }
        val r = quatToMat(q)
        val ca = a.centre(); val cb = b.centre()
        val cx = ca[0] + (cb[0] - ca[0]) * alpha
        val cy = ca[1] + (cb[1] - ca[1]) * alpha
        val cz = ca[2] + (cb[2] - ca[2]) * alpha
        val t = doubleArrayOf(
            -(r[0] * cx + r[1] * cy + r[2] * cz),
            -(r[3] * cx + r[4] * cy + r[5] * cz),
            -(r[6] * cx + r[7] * cy + r[8] * cz),
        )
        return CameraPose(r, t, q)
    }

    // =========================================================================
    // Stage 2: Unbiased Point-to-Plane Metric Scale & 6-DOF Extrinsic Calibration
    // =========================================================================

    /**
     * Coarse projection-based scale estimator used only to get within ~10% when COLMAP coordinates
     * are in arbitrary uncalibrated units (far from metres). Always refined afterward by
     * [estimateUnbiasedLaserScale].
     */
    fun estimateLaserScale(
        laserFrames: List<LaserFrame>,
        worldXyz: FloatArray,
        worldStride: Int,
        worldCount: Int,
        intr: Intrinsics,
    ): Double {
        if (laserFrames.isEmpty() || worldCount < 20 || intr.fx <= 0.0 || intr.fy <= 0.0) return 1.0
        val gridW = 160
        val gridH = max(60, (gridW.toDouble() * intr.height / max(1, intr.width)).roundToInt())
        val sx = gridW.toDouble() / max(1, intr.width)
        val sy = gridH.toDouble() / max(1, intr.height)
        val zGrid = FloatArray(gridW * gridH)
        val ptStep = max(1, worldCount / 20_000)
        // Prefer exact BA keyframes first for scale estimation so VIO drift cannot skew scale.
        val kfFrames = laserFrames.filter { it.isExactKeyframe }.ifEmpty { laserFrames }
        val frameStep = max(1, kfFrames.size / 24)
        val ratios = ArrayList<Double>(2048)

        var fi = 0
        while (fi < kfFrames.size) {
            val lf = kfFrames[fi]
            zGrid.fill(Float.POSITIVE_INFINITY)
            val r = lf.pose.r; val t = lf.pose.t
            var pi = 0
            while (pi < worldCount) {
                val base = pi * worldStride
                val wx = worldXyz[base].toDouble()
                val wy = worldXyz[base + 1].toDouble()
                val wz = worldXyz[base + 2].toDouble()
                val cz = r[6] * wx + r[7] * wy + r[8] * wz + t[2]
                if (cz > 0.04 && cz < 6.0) {
                    val cx = r[0] * wx + r[1] * wy + r[2] * wz + t[0]
                    val cy = r[3] * wx + r[4] * wy + r[5] * wz + t[1]
                    val gx = ((intr.fx * (cx / cz) + intr.cx) * sx).toInt()
                    val gy = ((intr.fy * (cy / cz) + intr.cy) * sy).toInt()
                    if (gx in 0 until gridW && gy in 0 until gridH) {
                        val idx = gy * gridW + gx
                        if (cz.toFloat() < zGrid[idx]) zGrid[idx] = cz.toFloat()
                    }
                }
                pi += ptStep
            }
            val pts = lf.pointsCamM
            val n = pts.size / 3
            for (k in 0 until n) {
                val lx = pts[k * 3].toDouble()
                val ly = pts[k * 3 + 1].toDouble()
                val lz = pts[k * 3 + 2].toDouble()
                if (lz <= 0.04 || lz > 4.0) continue
                val gx = ((intr.fx * (lx / lz) + intr.cx) * sx).toInt()
                val gy = ((intr.fy * (ly / lz) + intr.cy) * sy).toInt()
                if (gx !in 0 until gridW || gy !in 0 until gridH) continue
                var zMvs = zGrid[gy * gridW + gx].toDouble()
                if (!zMvs.isFinite()) {
                    for (dy in -1..1) {
                        val ny = gy + dy
                        if (ny !in 0 until gridH) continue
                        val rowOff = ny * gridW
                        for (dx in -1..1) {
                            val nx = gx + dx
                            if (nx !in 0 until gridW) continue
                            val cand = zGrid[rowOff + nx].toDouble()
                            if (cand.isFinite() && (!zMvs.isFinite() || cand < zMvs)) zMvs = cand
                        }
                    }
                }
                if (!zMvs.isFinite() || zMvs <= 0.04) continue
                val ratio = lz / zMvs
                if (ratio in 0.05..20.0) ratios.add(ratio)
            }
            fi += frameStep
        }
        if (ratios.size < 30) return 1.0
        ratios.sort()
        val median = ratios[ratios.size / 2]
        val relIqr = (ratios[(ratios.size * 3) / 4] - ratios[ratios.size / 4]) / max(1e-6, median)
        return if (median.isFinite() && median in 0.05..20.0 && relIqr <= 0.45) median else 1.0
    }

    /**
     * Unbiased 3D Point-to-Plane metric scale solver (`s = metres / colmap_unit`).
     *
     * Minimizes Huber-weighted squared point-to-plane error `sum rho((p_laser(s) - s * q_mvs) . n_mvs)`
     * across exact BA keyframes ONLY, completely eliminating the 3-4% foreground min-Z bias of
     * pixel-buffer depth ratio estimation.
     *
     * Note that in world space with scale `s`, a camera-frame laser point `p_cam` maps to:
     *   `p_w(s) = R^T * (p_cam - s * t) = R^T * p_cam + s * C_colmap`
     * while an MVS point maps to `s * q_colmap`. Thus:
     *   `p_w(s) - s * q_colmap = R^T * p_cam + s * (C_colmap - q_colmap)`
     * which is strictly linear in `s`, yielding an exact closed-form IRLS update at every iteration!
     */
    fun estimateUnbiasedLaserScale(
        unscaledLaserFrames: List<LaserFrame>,
        rawDense: DenseCloud,
        initialScale: Double,
    ): Double {
        if (!rawDense.hasNormals || rawDense.count < 50 || unscaledLaserFrames.isEmpty()) return initialScale
        val kfFrames = unscaledLaserFrames.filter { it.isExactKeyframe }.ifEmpty {
            unscaledLaserFrames.filterIndexed { i, _ -> i % max(1, unscaledLaserFrames.size / 24) == 0 }
        }
        if (kfFrames.isEmpty()) return initialScale

        // Build spatial index in raw COLMAP coordinates (search radius scaled by 1/s).
        var s = initialScale.coerceIn(0.05, 20.0)
        val colIndex = SurfaceIndex.fromClouds(rawDense, null, cellM = (0.008 / s).coerceIn(0.001, 0.25))
        if (colIndex.isEmpty()) return initialScale

        val huberM = 0.004 // 4 mm Huber threshold
        for (iter in 0 until 6) {
            val invS = 1.0 / s
            val searchCol = 0.025 * invS
            var num = 0.0
            var den = 0.0
            var used = 0
            for (lf in kfFrames) {
                val r = lf.pose.r
                val c = lf.pose.centre() // C_colmap
                val pts = lf.pointsCamM
                val n = pts.size / 3
                val pStep = max(1, n / 120)
                var i = 0
                while (i < n) {
                    val lx = pts[i * 3].toDouble()
                    val ly = pts[i * 3 + 1].toDouble()
                    val lz = pts[i * 3 + 2].toDouble()
                    if (lz > 0.04 && lz < 4.0) {
                        // Ray vector in world: d_w = R^T * p_cam (metres)
                        val dwx = r[0] * lx + r[3] * ly + r[6] * lz
                        val dwy = r[1] * lx + r[4] * ly + r[7] * lz
                        val dwz = r[2] * lx + r[5] * ly + r[8] * lz
                        // Query in COLMAP coords: p_col = C_colmap + (1/s) * d_w
                        val hit = colIndex.findNearest(c[0] + dwx * invS, c[1] + dwy * invS, c[2] + dwz * invS, searchCol)
                        if (hit != null) {
                            // Residual(s) = (d_w + s * (C_colmap - q_colmap)) . n = a_i * s + b_i
                            val a = (c[0] - hit.px) * hit.nx + (c[1] - hit.py) * hit.ny + (c[2] - hit.pz) * hit.nz
                            val b = dwx * hit.nx + dwy * hit.ny + dwz * hit.nz
                            val res = a * s + b // metres
                            if (abs(res) < 0.025 && abs(a) > 0.05) {
                                val w = if (abs(res) <= huberM) 1.0 else huberM / abs(res)
                                num -= w * a * b
                                den += w * a * a
                                used++
                            }
                        }
                    }
                    i += pStep
                }
            }
            if (used < 40 || den < 1e-6) break
            val nextS = (num / den).coerceIn(0.05, 20.0)
            val delta = abs(nextS - s)
            s = nextS
            if (delta < 1e-5) break
        }
        runCatching {
            Log.i(TAG, "Unbiased point-to-plane scale: initial=%.4f -> refined=%.4f (keyframes=%d)".format(initialScale, s, kfFrames.size))
        }
        return s
    }

    /**
     * Resolves the metric scale (`metres / colmap_unit`) for a scan while protecting already-metric
     * ArUco-marker or SuperVINS-VIO bundle-adjusted reconstructions from being distorted by a
     * biased laser plane calibration.
     *
     * Priority:
     * 1. Rigid ArUco marker BA (`report.scaleSource == "marker"` or `rig`) -> exact `1.0`.
     * 2. Metric VIO BA (`report.scaleSource == "vio"` or `poseSource == "vio"` with consistent BA/VIO
     *    scale near 1.0) -> `1.0`.
     * 3. Consistent metric VIO keyframes inside an unscaled COLMAP world (`relIqr < 0.15`) -> `1 / (BA/VIO)`.
     * 4. Fallback for pure unscaled image-SfM without markers/VIO -> laser point-to-plane scale.
     */
    fun resolveMetricScale(
        scan: Scan,
        colmapPoses: Map<String, CameraPose>,
        unscaledLaserFrames: List<LaserFrame>,
        rawDense: DenseCloud?,
        intr: Intrinsics?,
    ): MetricScaleResolution {
        val report = scan.reportJson()
        val scaleSource = report?.optString("scaleSource", "")?.trim().orEmpty()
        val poseSource = report?.optString("poseSource", "")?.trim().orEmpty()

        // 1. Printed ArUco markers / calibrated stereo rig lock exact metric scale inside BA.
        if (scaleSource == "marker" || scaleSource == "rig") {
            return MetricScaleResolution(1.0, "$scaleSource-ba")
        }

        // Check global BA/VIO consistency on Pass-1 keyframes when available.
        val align = estimateGlobalBaFromVioForScan(scan, colmapPoses, scale = 1.0)
        if (scaleSource == "vio" || poseSource == "vio") {
            if (align == null || align.scale in 0.80..1.25) {
                return MetricScaleResolution(1.0, "vio-ba")
            }
        }
        if (align != null && align.pairCount >= 4 && align.scaleRelIqr < 0.15 && align.scale in 0.05..20.0) {
            return MetricScaleResolution(1.0 / align.scale, "vio-keyframes")
        }

        // 4. Pure unscaled image-SfM fallback: recover metric scale from laser depth vs dense cloud.
        if (unscaledLaserFrames.isNotEmpty() && rawDense != null && rawDense.count >= 20 && intr != null) {
            val coarse = estimateLaserScale(unscaledLaserFrames, rawDense.xyzNxyz, 6, rawDense.count, intr)
            val refined = if (rawDense.hasNormals) {
                estimateUnbiasedLaserScale(unscaledLaserFrames, rawDense, coarse)
            } else coarse
            return MetricScaleResolution(refined, "laser-p2p")
        }
        return MetricScaleResolution(1.0, "default")
    }

    /**
     * Self-calibrates the camera-frame laser plane `(n, d)` (and optional linear focus-breathing
     * factor `focusK` when frames span `>= 0.5 D`) by re-intersecting recorded laser rays directly
     * against the metric Pass-1 BA surface [surface].
     *
     * Because every laser point lies on an exact camera ray `r = (x/z, y/z, 1)`, solving the rigid
     * laser plane `(n, d)` against the loop-closed BA shell corrects large laser baseline errors
     * (`±35%`), laser mount tilt (`±8 deg`), and focus-breathing drift without ever distorting BA's
     * metric scale or penalizing points inside MVS/Splat gaps (truncated loss ignores gap points).
     */
    fun calibrateLaserPlaneAgainstSurface(
        scaledLaserFrames: List<LaserFrame>,
        surface: SurfaceIndex,
    ): LaserPlaneCalibration {
        val noop = LaserPlaneCalibration(
            normal = doubleArrayOf(1.0, 0.0, 0.0),
            distanceM = 0.0,
            focusK = 0.0,
            refFocusDiopters = Double.NaN,
            applied = false,
            tiltDeg = 0.0,
            scaleRatio = 1.0,
            beforeMedianMm = 0.0,
            afterMedianMm = 0.0,
            matchedPoints = 0,
        )
        if (surface.isEmpty() || scaledLaserFrames.isEmpty()) return noop

        // Step 1: Recover the recorded camera-frame laser plane (n0, d0) from pointsCamM.
        val samplePts = ArrayList<Double>(18_000)
        val totalPtsAll = scaledLaserFrames.sumOf { it.pointsCamM.size / 3 }
        if (totalPtsAll < 60) return noop
        val ptStrideAll = max(1, totalPtsAll / 6_000)
        var gIdx = 0
        for (lf in scaledLaserFrames) {
            val pts = lf.pointsCamM
            val n = pts.size / 3
            for (i in 0 until n) {
                val take = (gIdx % ptStrideAll) == 0
                gIdx++
                if (!take) continue
                val x = pts[i * 3].toDouble()
                val y = pts[i * 3 + 1].toDouble()
                val z = pts[i * 3 + 2].toDouble()
                if (x.isFinite() && y.isFinite() && z.isFinite() && z in 0.05..3.5) {
                    samplePts.add(x); samplePts.add(y); samplePts.add(z)
                }
            }
        }
        val mPlan = samplePts.size / 3
        if (mPlan < 60) return noop
        var mx = 0.0; var my = 0.0; var mz = 0.0
        for (i in 0 until mPlan) {
            mx += samplePts[i * 3]; my += samplePts[i * 3 + 1]; mz += samplePts[i * 3 + 2]
        }
        mx /= mPlan; my /= mPlan; mz /= mPlan
        var cxx = 0.0; var cxy = 0.0; var cxz = 0.0; var cyy = 0.0; var cyz = 0.0; var czz = 0.0
        for (i in 0 until mPlan) {
            val dx = samplePts[i * 3] - mx; val dy = samplePts[i * 3 + 1] - my; val dz = samplePts[i * 3 + 2] - mz
            cxx += dx * dx; cxy += dx * dy; cxz += dx * dz
            cyy += dy * dy; cyz += dy * dz; czz += dz * dz
        }
        val eig = smallestEigenvector3x3(cxx, cxy, cxz, cyy, cyz, czz)
        var n0x = eig[0]; var n0y = eig[1]; var n0z = eig[2]
        var d0 = n0x * mx + n0y * my + n0z * mz
        if (d0 < 0.0) {
            n0x = -n0x; n0y = -n0y; n0z = -n0z; d0 = -d0
        }
        if (!d0.isFinite() || d0 < 0.012) return noop

        // Verify recorded points actually lie on a single camera-frame laser plane (MAD <= 4.0 mm).
        val planeDists = DoubleArray(mPlan) { i ->
            abs(n0x * samplePts[i * 3] + n0y * samplePts[i * 3 + 1] + n0z * samplePts[i * 3 + 2] - d0) * 1000.0
        }
        planeDists.sort()
        val planeMadMm = planeDists[mPlan / 2]
        if (!planeMadMm.isFinite() || planeMadMm > 4.0) return noop

        // Step 2: Sample rays across exact keyframes (if >= 3) or evenly across Pass-2 frames.
        val exactKfs = scaledLaserFrames.filter { it.isExactKeyframe }
        val pool = if (exactKfs.size >= 3) exactKfs else scaledLaserFrames
        val fStep = max(1, pool.size / 36)
        val calFrames = ArrayList<LaserFrame>(36)
        var fi = 0
        while (fi < pool.size) {
            calFrames.add(pool[fi])
            fi += fStep
        }

        val rayU = ArrayList<Double>(2048)
        val rayV = ArrayList<Double>(2048)
        val rayZ0 = ArrayList<Double>(2048)
        val rayFrameIdx = ArrayList<Int>(2048)
        val framePoses = Array(calFrames.size) { calFrames[it].pose }
        val frameFocusD = DoubleArray(calFrames.size) { calFrames[it].focusDiopters }
        val finiteFocus = ArrayList<Double>(calFrames.size)
        for (idx in calFrames.indices) {
            if (frameFocusD[idx].isFinite() && frameFocusD[idx] in 0.1..15.0) finiteFocus.add(frameFocusD[idx])
            val pts = calFrames[idx].pointsCamM
            val n = pts.size / 3
            val pStep = max(1, n / 48)
            var i = 0
            while (i < n) {
                val x = pts[i * 3].toDouble(); val y = pts[i * 3 + 1].toDouble(); val z = pts[i * 3 + 2].toDouble()
                if (x.isFinite() && y.isFinite() && z.isFinite() && z in 0.05..3.5) {
                    rayU.add(x / z); rayV.add(y / z); rayZ0.add(z); rayFrameIdx.add(idx)
                }
                i += pStep
            }
        }
        val nRays = rayU.size
        if (nRays < 60) return noop

        finiteFocus.sort()
        val hasFocusSpan = finiteFocus.size >= 6 &&
            (finiteFocus[(finiteFocus.size * 9) / 10] - finiteFocus[finiteFocus.size / 10]) >= 0.5
        val medFocusD = if (finiteFocus.isNotEmpty()) finiteFocus[finiteFocus.size / 2] else Double.NaN

        fun solve3x3(a: DoubleArray, b: DoubleArray): DoubleArray? {
            val m = Array(3) { r -> DoubleArray(4) { c -> if (c < 3) a[r * 3 + c] else b[r] } }
            for (col in 0 until 3) {
                var piv = col; var best = abs(m[col][col])
                for (r in col + 1 until 3) {
                    val v = abs(m[r][col])
                    if (v > best) { best = v; piv = r }
                }
                if (!best.isFinite() || best < 1e-12) return null
                if (piv != col) { val tmp = m[col]; m[col] = m[piv]; m[piv] = tmp }
                val inv = 1.0 / m[col][col]
                for (j in col until 4) m[col][j] *= inv
                for (r in 0 until 3) {
                    if (r == col) continue
                    val f = m[r][col]
                    if (f == 0.0) continue
                    for (j in col until 4) m[r][j] -= f * m[col][j]
                }
            }
            val x = DoubleArray(3) { m[it][3] }
            return if (x.all { it.isFinite() }) x else null
        }

        data class PlaneEval(val loss: Double, val medianMm: Double, val matched: Int)

        fun evaluateQ(
            q: DoubleArray,
            kFocus: Double,
            idx: SurfaceIndex,
            searchM: Double,
            truncM: Double,
        ): PlaneEval {
            val qLen = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2])
            if (!qLen.isFinite() || qLen < 1e-4) return PlaneEval(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, 0)
            var lossSum = 0.0
            var matched = 0
            val errs = ArrayList<Double>(nRays)
            for (i in 0 until nRays) {
                val fIdx = rayFrameIdx[i]
                val fd = frameFocusD[fIdx]
                val sf = if (kFocus != 0.0 && fd.isFinite() && medFocusD.isFinite()) {
                    (1.0 + kFocus * (fd - medFocusD)).coerceIn(0.85, 1.15)
                } else 1.0
                val ru = rayU[i] / sf
                val rv = rayV[i] / sf
                val denom = q[0] * ru + q[1] * rv + q[2]
                if (denom <= 1e-4) {
                    lossSum += truncM; continue
                }
                val zNew = 1.0 / denom
                if (!zNew.isFinite() || zNew !in 0.04..4.0) {
                    lossSum += truncM; continue
                }
                val pose = framePoses[fIdx]
                val r = pose.r; val t = pose.t
                val dx = ru * zNew - t[0]; val dy = rv * zNew - t[1]; val dz = zNew - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                val hit = idx.findNearest(wx, wy, wz, searchM)
                if (hit != null) {
                    val ar = abs(hit.signedP2p)
                    lossSum += min(ar, truncM)
                    errs.add(ar * 1000.0)
                    matched++
                } else {
                    lossSum += truncM
                }
            }
            if (matched < 25) return PlaneEval(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, matched)
            errs.sort()
            return PlaneEval(lossSum / nRays, errs[errs.size / 2], matched)
        }

        // Exact ray-to-tangent-plane intersection against a SurfaceHit in camera coordinates.
        fun intersectRayWithHit(
            ru: Double,
            rv: Double,
            pose: CameraPose,
            hit: SurfaceHit,
            maxPatchDistM: Double,
        ): Double {
            val r = pose.r; val t = pose.t
            val nsx = r[0] * hit.nx + r[1] * hit.ny + r[2] * hit.nz
            val nsy = r[3] * hit.nx + r[4] * hit.ny + r[5] * hit.nz
            val nsz = r[6] * hit.nx + r[7] * hit.ny + r[8] * hit.nz
            val denom = nsx * ru + nsy * rv + nsz
            if (abs(denom) < 0.15) return Double.NaN
            val psx = r[0] * hit.px + r[1] * hit.py + r[2] * hit.pz + t[0]
            val psy = r[3] * hit.px + r[4] * hit.py + r[5] * hit.pz + t[1]
            val psz = r[6] * hit.px + r[7] * hit.py + r[8] * hit.pz + t[2]
            val zHit = (nsx * psx + nsy * psy + nsz * psz) / denom
            if (!zHit.isFinite() || zHit !in 0.05..3.8) return Double.NaN
            // Verify intersection lands near the actual observed surface patch (not far extrapolation).
            val ddx = ru * zHit - psx; val ddy = rv * zHit - psy; val ddz = zHit - psz
            if (ddx * ddx + ddy * ddy + ddz * ddz > maxPatchDistM * maxPatchDistM) return Double.NaN
            return zHit
        }

        // Fits inverse laser plane `q = n / d` via Huber-IRLS on linear equations `q . P_i = 1`.
        fun fitPlaneIrls(ptsCam: DoubleArray, count: Int, qInit: DoubleArray, huberM: Double): DoubleArray? {
            if (count < 25) return null
            var q = qInit.copyOf()
            val a = DoubleArray(9)
            val b = DoubleArray(3)
            for (iter in 0 until 8) {
                val qLen = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).coerceAtLeast(1e-4)
                val invQLen = 1.0 / qLen
                a.fill(0.0); b.fill(0.0)
                // Ultra-light Tikhonov toward q0 locks unobserved directions without biasing observed axes.
                val reg = 1e-4
                for (k in 0 until 3) {
                    a[k * 3 + k] = reg
                    b[k] = reg * qInit[k]
                }
                for (i in 0 until count) {
                    val px = ptsCam[i * 3]; val py = ptsCam[i * 3 + 1]; val pz = ptsCam[i * 3 + 2]
                    val distM = abs(q[0] * px + q[1] * py + q[2] * pz - 1.0) * invQLen
                    if (distM > 0.08) continue
                    val w = if (distM <= huberM) 1.0 else huberM / distM
                    a[0] += w * px * px; a[1] += w * px * py; a[2] += w * px * pz
                    a[3] += w * py * px; a[4] += w * py * py; a[5] += w * py * pz
                    a[6] += w * pz * px; a[7] += w * pz * py; a[8] += w * pz * pz
                    b[0] += w * px; b[1] += w * py; b[2] += w * pz
                }
                val qNext = solve3x3(a, b) ?: break
                val dq = sqrt(
                    (qNext[0] - q[0]) * (qNext[0] - q[0]) +
                        (qNext[1] - q[1]) * (qNext[1] - q[1]) +
                        (qNext[2] - q[2]) * (qNext[2] - q[2]),
                )
                q = qNext
                if (dq < 1e-6) break
            }
            return q
        }

        val q0 = doubleArrayOf(n0x / d0, n0y / d0, n0z / d0)
        val coarseSurface = surface.coarseCopy(newCellM = 0.022, maxPoints = 60_000)
        val beforeFine = evaluateQ(q0, 0.0, surface, searchM = 0.018, truncM = 0.015)
        val beforeCoarse = evaluateQ(q0, 0.0, coarseSurface, searchM = 0.045, truncM = 0.025)

        // Step 3: Coarse ray-march along every sampled ray (0.58x..1.48x z0) to find exact BA surface
        // intersections even when initial laser baseline/tilt error shifts points by 100+ mm!
        val coarseHits = DoubleArray(nRays * 3)
        var coarseCount = 0
        for (i in 0 until nRays) {
            val pose = framePoses[rayFrameIdx[i]]
            val r = pose.r; val t = pose.t
            val ru = rayU[i]; val rv = rayV[i]; val z0 = rayZ0[i]
            var bestZ = Double.NaN
            var bestSurfDist = Double.POSITIVE_INFINITY
            var stepIdx = 0
            while (stepIdx <= 15) {
                val zTry = z0 * (0.58 + stepIdx * 0.06)
                val dx = ru * zTry - t[0]; val dy = rv * zTry - t[1]; val dz = zTry - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                val hit = coarseSurface.findNearest(wx, wy, wz, 0.036)
                if (hit != null && hit.dist < bestSurfDist) {
                    val zHit = intersectRayWithHit(ru, rv, pose, hit, maxPatchDistM = 0.025)
                    if (zHit.isFinite()) {
                        bestSurfDist = hit.dist
                        bestZ = zHit
                    }
                }
                stepIdx++
            }
            if (bestZ.isFinite()) {
                coarseHits[coarseCount * 3] = ru * bestZ
                coarseHits[coarseCount * 3 + 1] = rv * bestZ
                coarseHits[coarseCount * 3 + 2] = bestZ
                coarseCount++
            }
        }

        var bestQ = q0.copyOf()
        var bestEval = beforeFine
        val qCoarse = fitPlaneIrls(coarseHits, coarseCount, q0, huberM = 0.006)
        if (qCoarse != null) {
            val evCoarse = evaluateQ(qCoarse, 0.0, surface, searchM = 0.024, truncM = 0.015)
            if (evCoarse.loss < bestEval.loss) {
                bestQ = qCoarse; bestEval = evCoarse
            }
        }

        // Step 4: Fine 6 mm SurfaceIndex iterative ray-plane IRLS polish -> sub-0.1 mm convergence!
        var curQ = bestQ.copyOf()
        val fineHits = DoubleArray(nRays * 3)
        for (round in 0 until 6) {
            val searchR = if (round < 2) 0.022 else 0.014
            var fineCount = 0
            for (i in 0 until nRays) {
                val ru = rayU[i]; val rv = rayV[i]
                val denom = curQ[0] * ru + curQ[1] * rv + curQ[2]
                if (denom <= 1e-4) continue
                val zCur = 1.0 / denom
                if (!zCur.isFinite() || zCur !in 0.05..3.8) continue
                val pose = framePoses[rayFrameIdx[i]]
                val r = pose.r; val t = pose.t
                val dx = ru * zCur - t[0]; val dy = rv * zCur - t[1]; val dz = zCur - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                val hit = surface.findNearest(wx, wy, wz, searchR) ?: continue
                val zHit = intersectRayWithHit(ru, rv, pose, hit, maxPatchDistM = 0.016)
                if (zHit.isFinite()) {
                    fineHits[fineCount * 3] = ru * zHit
                    fineHits[fineCount * 3 + 1] = rv * zHit
                    fineHits[fineCount * 3 + 2] = zHit
                    fineCount++
                }
            }
            val qNext = fitPlaneIrls(fineHits, fineCount, curQ, huberM = 0.0025) ?: break
            val evNext = evaluateQ(qNext, 0.0, surface, searchM = 0.018, truncM = 0.015)
            curQ = qNext
            if (evNext.loss < bestEval.loss) {
                bestQ = qNext; bestEval = evNext
            }
        }

        // Optional Step 5: Fine 1D focus-breathing residual refinement when focus_d spans >= 0.5 D.
        var bestKFocus = 0.0
        if (hasFocusSpan) {
            var stepK = 0.008
            for (round in 0 until 5) {
                for (dir in intArrayOf(-1, 1)) {
                    val candK = (bestKFocus + dir * stepK).coerceIn(-0.025, 0.025)
                    val ev = evaluateQ(bestQ, candK, surface, searchM = 0.018, truncM = 0.015)
                    if (ev.loss + 1e-6 < bestEval.loss) {
                        bestKFocus = candK; bestEval = ev
                    }
                }
                stepK *= 0.5
            }
        }

        val qBestLen = sqrt(bestQ[0] * bestQ[0] + bestQ[1] * bestQ[1] + bestQ[2] * bestQ[2]).coerceAtLeast(1e-9)
        val nx = bestQ[0] / qBestLen
        val ny = bestQ[1] / qBestLen
        val nz = bestQ[2] / qBestLen
        val dBest = 1.0 / qBestLen
        val bestScale = dBest / d0
        val tiltDeg = Math.toDegrees(acos((n0x * nx + n0y * ny + n0z * nz).coerceIn(-1.0, 1.0)))
        val curFine = bestEval

        val beforeMm = if (beforeFine.medianMm.isFinite()) beforeFine.medianMm else beforeCoarse.medianMm
        val afterMm = curFine.medianMm
        val minRequiredMatch = max(40, min(nRays / 6, (beforeFine.matched * 0.75).toInt()))
        val inPhysBounds = tiltDeg <= 12.0 && bestScale in 0.65..1.45
        val meaningfullyImproved =
            (beforeFine.matched < 40 && curFine.matched >= 50 && afterMm < 4.0) ||
                (beforeMm.isFinite() && afterMm < beforeMm - 0.12) ||
                (curFine.loss < beforeFine.loss - 0.0005 && afterMm <= beforeMm + 0.05)
        val accepted = inPhysBounds && afterMm.isFinite() && afterMm < 4.5 && curFine.matched >= minRequiredMatch && meaningfullyImproved

        runCatching {
            Log.i(
                TAG,
                "Laser ray-plane self-cal: accepted=$accepted tilt=%.2fdeg scale=%.3fx kF=%.4f " +
                    "median=%.2f->%.2fmm matched=%d->%d (planeMad=%.2fmm)"
                        .format(tiltDeg, bestScale, bestKFocus, beforeMm, afterMm, beforeFine.matched, curFine.matched, planeMadMm),
            )
        }
        return LaserPlaneCalibration(
            normal = if (accepted) doubleArrayOf(nx, ny, nz) else doubleArrayOf(n0x, n0y, n0z),
            distanceM = if (accepted) dBest else d0,
            focusK = if (accepted) bestKFocus else 0.0,
            refFocusDiopters = medFocusD,
            applied = accepted,
            tiltDeg = if (accepted) tiltDeg else 0.0,
            scaleRatio = if (accepted) bestScale else 1.0,
            beforeMedianMm = if (beforeMm.isFinite()) beforeMm else 0.0,
            afterMedianMm = if (afterMm.isFinite()) afterMm else 0.0,
            matchedPoints = curFine.matched,
        )
    }

    /** Reprojects every laser point along its exact camera ray onto the calibrated laser plane. */
    fun applyLaserPlaneCalibration(
        frames: List<LaserFrame>,
        cal: LaserPlaneCalibration,
    ): List<LaserFrame> {
        if (!cal.applied) return frames
        val nx = cal.normal[0]; val ny = cal.normal[1]; val nz = cal.normal[2]
        val d = cal.distanceM
        val kF = cal.focusK
        val refD = cal.refFocusDiopters
        return frames.mapNotNull { lf ->
            val src = lf.pointsCamM
            val n = src.size / 3
            val dst = FloatArray(src.size)
            val sf = if (kF != 0.0 && lf.focusDiopters.isFinite() && refD.isFinite()) {
                (1.0 + kF * (lf.focusDiopters - refD)).coerceIn(0.85, 1.15)
            } else 1.0
            var kept = 0
            for (i in 0 until n) {
                val x = src[i * 3].toDouble(); val y = src[i * 3 + 1].toDouble(); val z = src[i * 3 + 2].toDouble()
                if (!x.isFinite() || !y.isFinite() || !z.isFinite() || z <= 0.04) continue
                val ru = (x / z) / sf
                val rv = (y / z) / sf
                val denom = nx * ru + ny * rv + nz
                if (denom <= 1e-4) continue
                val zNew = d / denom
                if (!zNew.isFinite() || zNew !in 0.04..4.0) continue
                dst[kept * 3] = (ru * zNew).toFloat()
                dst[kept * 3 + 1] = (rv * zNew).toFloat()
                dst[kept * 3 + 2] = zNew.toFloat()
                kept++
            }
            if (kept > 0) lf.copy(pointsCamM = if (kept == n) dst else dst.copyOf(kept * 3)) else null
        }
    }

    /** Computes robust padded 3D object bounds `[minX, maxX, minY, maxY, minZ, maxZ]` in metres. */
    internal fun computePaddedObjectBounds(
        dense: DenseCloud,
        splatSurfels: DenseCloud? = null,
        padM: Double = 0.045,
    ): DoubleArray? {
        val total = dense.count + (splatSurfels?.count ?: 0)
        if (total < 20) return null
        val step = max(1, total / 20_000)
        val xs = ArrayList<Double>(20_000)
        val ys = ArrayList<Double>(20_000)
        val zs = ArrayList<Double>(20_000)
        var i = 0
        while (i < dense.count) {
            val x = dense.xyzNxyz[i * 6].toDouble()
            val y = dense.xyzNxyz[i * 6 + 1].toDouble()
            val z = dense.xyzNxyz[i * 6 + 2].toDouble()
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                xs.add(x); ys.add(y); zs.add(z)
            }
            i += step
        }
        if (splatSurfels != null) {
            var j = 0
            while (j < splatSurfels.count) {
                val x = splatSurfels.xyzNxyz[j * 6].toDouble()
                val y = splatSurfels.xyzNxyz[j * 6 + 1].toDouble()
                val z = splatSurfels.xyzNxyz[j * 6 + 2].toDouble()
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    xs.add(x); ys.add(y); zs.add(z)
                }
                j += step
            }
        }
        if (xs.size < 20) return null
        xs.sort(); ys.sort(); zs.sort()
        val lo = (xs.size * 0.01).toInt().coerceIn(0, xs.lastIndex)
        val hi = (xs.size * 0.99).toInt().coerceIn(lo, xs.lastIndex)
        return doubleArrayOf(
            xs[lo] - padM, xs[hi] + padM,
            ys[lo] - padM, ys[hi] + padM,
            zs[lo] - padM, zs[hi] + padM,
        )
    }

    /**
     * Estimates sharp, unbiased, camera-oriented unit surface normals `(nx, ny, nz)` for every
     * world-space laser point via local spatial-hash k-NN PCA (`cellM = 3 mm`, `radiusM = 5 mm`,
     * falling back to `10 mm` only when `< 6` neighbors are found).
     *
     * Scans all 27 neighboring cells without exiting early and retains the true closest `k = 32`
     * neighbors by squared distance so box corners and ribs stay razor-sharp. Falls back to
     * [fallbackNormals] (surface hit normal) or view direction on sparse edges.
     */
    internal fun estimateOrientedLaserNormals(
        xyz: List<Float>,
        camCentres: List<Float>,
        fallbackNormals: List<Float>? = null,
        cellM: Double = 0.002,
        radiusM: Double = 0.0035,
    ): FloatArray {
        val count = xyz.size / 3
        val out = FloatArray(count * 3)
        if (count <= 0) return out

        val effCellM = cellM.coerceAtLeast(0.001)
        val invCell = 1.0 / effCellM
        fun pack(gx: Int, gy: Int, gz: Int): Long =
            ((gx.toLong() + 500_000L) shl 40) or ((gy.toLong() + 500_000L) shl 20) or (gz.toLong() + 500_000L)

        val keys = LongArray(count)
        val counts = HashMap<Long, Int>(min(count, 200_000))
        for (i in 0 until count) {
            val k = pack(
                floor(xyz[i * 3].toDouble() * invCell).toInt(),
                floor(xyz[i * 3 + 1].toDouble() * invCell).toInt(),
                floor(xyz[i * 3 + 2].toDouble() * invCell).toInt(),
            )
            keys[i] = k
            counts[k] = (counts[k] ?: 0) + 1
        }
        val buckets = HashMap<Long, IntArray>(counts.size * 2)
        val cursors = HashMap<Long, Int>(counts.size * 2)
        val seenCounts = HashMap<Long, Int>(counts.size * 2)
        for ((k, c) in counts) {
            buckets[k] = IntArray(min(c, 64))
            cursors[k] = 0
            seenCounts[k] = 0
        }
        for (i in 0 until count) {
            val k = keys[i]
            val arr = buckets[k] ?: continue
            val totalInCell = counts[k] ?: continue
            val seen = seenCounts[k] ?: 0
            seenCounts[k] = seen + 1
            val cur = cursors[k] ?: 0
            if (cur < arr.size && (totalInCell <= arr.size || (seen.toLong() * arr.size) / totalInCell >= cur)) {
                arr[cur] = i
                cursors[k] = cur + 1
            }
        }

        val maxK = 32
        val nbIdx = IntArray(maxK)
        val nbD2 = DoubleArray(maxK)
        val r2Primary = radiusM * radiusM
        val fallbackRadiusM = max(radiusM * 2.0, 0.010)
        val r2Fallback = fallbackRadiusM * fallbackRadiusM
        val rCellsFallback = ceil(fallbackRadiusM * invCell).toInt().coerceIn(2, 4)

        var nbCount = 0
        fun pushNeighbor(j: Int, d2: Double) {
            if (nbCount < maxK) {
                var pos = nbCount++
                nbIdx[pos] = j
                nbD2[pos] = d2
                while (pos > 0) {
                    val parent = (pos - 1) ushr 1
                    if (nbD2[parent] >= nbD2[pos]) break
                    val ti = nbIdx[parent]; nbIdx[parent] = nbIdx[pos]; nbIdx[pos] = ti
                    val td = nbD2[parent]; nbD2[parent] = nbD2[pos]; nbD2[pos] = td
                    pos = parent
                }
            } else if (d2 < nbD2[0]) {
                nbIdx[0] = j
                nbD2[0] = d2
                var pos = 0
                while (true) {
                    val left = (pos shl 1) + 1
                    if (left >= maxK) break
                    val right = left + 1
                    val largest = if (right < maxK && nbD2[right] > nbD2[left]) right else left
                    if (nbD2[pos] >= nbD2[largest]) break
                    val ti = nbIdx[pos]; nbIdx[pos] = nbIdx[largest]; nbIdx[largest] = ti
                    val td = nbD2[pos]; nbD2[pos] = nbD2[largest]; nbD2[largest] = td
                    pos = largest
                }
            }
        }

        fun collectClosest(gx: Int, gy: Int, gz: Int, px: Double, py: Double, pz: Double, rCells: Int, r2Limit: Double) {
            nbCount = 0
            for (oz in -rCells..rCells) {
                for (oy in -rCells..rCells) {
                    for (ox in -rCells..rCells) {
                        val arr = buckets[pack(gx + ox, gy + oy, gz + oz)] ?: continue
                        for (j in arr) {
                            val dx = xyz[j * 3].toDouble() - px
                            val dy = xyz[j * 3 + 1].toDouble() - py
                            val dz = xyz[j * 3 + 2].toDouble() - pz
                            val d2 = dx * dx + dy * dy + dz * dz
                            if (d2 <= r2Limit) {
                                pushNeighbor(j, d2)
                            }
                        }
                    }
                }
            }
        }

        for (i in 0 until count) {
            val px = xyz[i * 3].toDouble()
            val py = xyz[i * 3 + 1].toDouble()
            val pz = xyz[i * 3 + 2].toDouble()
            val vx = camCentres[i * 3].toDouble() - px
            val vy = camCentres[i * 3 + 1].toDouble() - py
            val vz = camCentres[i * 3 + 2].toDouble() - pz

            val gx = floor(px * invCell).toInt()
            val gy = floor(py * invCell).toInt()
            val gz = floor(pz * invCell).toInt()
            // Scan all 27 neighboring cells (-1..1) without early exit, keeping the true closest k=32.
            collectClosest(gx, gy, gz, px, py, pz, rCells = 1, r2Limit = r2Primary)
            if (nbCount < 6 && fallbackRadiusM > radiusM) {
                collectClosest(gx, gy, gz, px, py, pz, rCells = rCellsFallback, r2Limit = r2Fallback)
            }

            var nx = 0.0; var ny = 0.0; var nz = 0.0
            var resolved = false
            if (nbCount >= 6) {
                var mx = 0.0; var my = 0.0; var mz = 0.0
                for (k in 0 until nbCount) {
                    val j = nbIdx[k]
                    mx += xyz[j * 3]; my += xyz[j * 3 + 1]; mz += xyz[j * 3 + 2]
                }
                mx /= nbCount; my /= nbCount; mz /= nbCount
                var cxx = 0.0; var cxy = 0.0; var cxz = 0.0; var cyy = 0.0; var cyz = 0.0; var czz = 0.0
                for (k in 0 until nbCount) {
                    val j = nbIdx[k]
                    val dx = xyz[j * 3] - mx; val dy = xyz[j * 3 + 1] - my; val dz = xyz[j * 3 + 2] - mz
                    cxx += dx * dx; cxy += dx * dy; cxz += dx * dz
                    cyy += dy * dy; cyz += dy * dz; czz += dz * dz
                }
                val eig = smallestEigenvector3x3(cxx, cxy, cxz, cyy, cyz, czz)
                // Require genuine 2D surface patch (not a 1D isolated line).
                if (eig[5] > 1e-10 && eig[4] / eig[5] > 0.03) {
                    nx = eig[0]; ny = eig[1]; nz = eig[2]
                    resolved = true
                }
            }
            if (!resolved && fallbackNormals != null && fallbackNormals.size >= (i + 1) * 3) {
                val fx = fallbackNormals[i * 3].toDouble()
                val fy = fallbackNormals[i * 3 + 1].toDouble()
                val fz = fallbackNormals[i * 3 + 2].toDouble()
                val fl = sqrt(fx * fx + fy * fy + fz * fz)
                if (fl > 0.5) {
                    nx = fx / fl; ny = fy / fl; nz = fz / fl
                    resolved = true
                }
            }
            if (!resolved) {
                val vl = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
                nx = vx / vl; ny = vy / vl; nz = vz / vl
            }
            if (nx * vx + ny * vy + nz * vz < 0.0) {
                nx = -nx; ny = -ny; nz = -nz
            }
            out[i * 3] = nx.toFloat(); out[i * 3 + 1] = ny.toFloat(); out[i * 3 + 2] = nz.toFloat()
        }

        // Edge-preserving bilateral normal smoothing (1 pass): tight spatial radius (<= 1.8 mm)
        // and crisp co-planar angular gate (dot > 0.96, < 16 deg) smooths laser stripe jitter on
        // flat/curved walls without ever rounding sharp 90-degree corners.
        val rSmooth = min(effCellM, 0.0018)
        val r2Smooth = rSmooth * rSmooth
        val smoothed = FloatArray(count * 3)
        for (i in 0 until count) {
            val px = xyz[i * 3].toDouble()
            val py = xyz[i * 3 + 1].toDouble()
            val pz = xyz[i * 3 + 2].toDouble()
            val n0x = out[i * 3].toDouble()
            val n0y = out[i * 3 + 1].toDouble()
            val n0z = out[i * 3 + 2].toDouble()
            val gx = floor(px * invCell).toInt()
            val gy = floor(py * invCell).toInt()
            val gz = floor(pz * invCell).toInt()
            var ax = n0x
            var ay = n0y
            var az = n0z
            for (oz in -1..1) {
                for (oy in -1..1) {
                    for (ox in -1..1) {
                        val arr = buckets[pack(gx + ox, gy + oy, gz + oz)] ?: continue
                        for (j in arr) {
                            if (j == i) continue
                            val dx = xyz[j * 3].toDouble() - px
                            val dy = xyz[j * 3 + 1].toDouble() - py
                            val dz = xyz[j * 3 + 2].toDouble() - pz
                            val d2 = dx * dx + dy * dy + dz * dz
                            if (d2 > r2Smooth) continue
                            val njx = out[j * 3].toDouble()
                            val njy = out[j * 3 + 1].toDouble()
                            val njz = out[j * 3 + 2].toDouble()
                            val dot = n0x * njx + n0y * njy + n0z * njz
                            if (dot > 0.96) {
                                val w = exp(-(1.0 - dot) / 0.015) * exp(-d2 / (2.0 * r2Smooth))
                                ax += w * njx; ay += w * njy; az += w * njz
                            }
                        }
                    }
                }
            }
            val al = sqrt(ax * ax + ay * ay + az * az)
            if (al > 1e-6) {
                smoothed[i * 3] = (ax / al).toFloat()
                smoothed[i * 3 + 1] = (ay / al).toFloat()
                smoothed[i * 3 + 2] = (az / al).toFloat()
            } else {
                smoothed[i * 3] = out[i * 3]
                smoothed[i * 3 + 1] = out[i * 3 + 1]
                smoothed[i * 3 + 2] = out[i * 3 + 2]
            }
        }
        return smoothed
    }

    internal data class GapFillFilterResult(
        val cloud: DenseCloud,
        val inputCount: Int,
        val droppedOverlap: Int,
        val boundaryAnchored: Int,
        val meanSnapMm: Double,
    )

    internal class LaserRefGrid(
        val xyzNxyz: FloatArray,
        val count: Int,
        val cellM: Double,
        val buckets: HashMap<Long, IntArray>,
    ) {
        val invCell: Double = 1.0 / cellM

        fun pack(gx: Int, gy: Int, gz: Int): Long =
            ((gx.toLong() + 500_000L) shl 40) or ((gy.toLong() + 500_000L) shl 20) or (gz.toLong() + 500_000L)
    }

    /**
     * Voxelizes the oriented laser cloud into compact `1.5 mm` surfels indexed in an `8.5 mm`
     * spatial hash so MVS/splat gap-fill filtering & laser-boundary anchoring run in O(N).
     */
    internal fun buildLaserRefGrid(
        laserXyz: List<Float>,
        laserNxyz: FloatArray,
        refVoxelM: Double = 0.0015,
        cellM: Double = 0.0085,
    ): LaserRefGrid {
        val rawN = min(laserXyz.size / 3, laserNxyz.size / 3)
        val effCellM = cellM.coerceAtLeast(0.004)
        if (rawN <= 0) return LaserRefGrid(FloatArray(0), 0, effCellM, HashMap())

        val effRefV = refVoxelM.coerceAtLeast(0.0008)
        val invRefV = 1.0 / effRefV
        fun packKey(gx: Int, gy: Int, gz: Int): Long =
            ((gx.toLong() + 500_000L) shl 40) or ((gy.toLong() + 500_000L) shl 20) or (gz.toLong() + 500_000L)

        // Downsample laser points into averaged oriented surfels.
        val vMap = HashMap<Long, Int>(min(rawN, 262_144))
        var cap = min(rawN, 65_536).coerceAtLeast(256)
        var sX = DoubleArray(cap); var sY = DoubleArray(cap); var sZ = DoubleArray(cap)
        var sNx = DoubleArray(cap); var sNy = DoubleArray(cap); var sNz = DoubleArray(cap)
        var sCnt = IntArray(cap)
        var sCount = 0

        for (i in 0 until rawN) {
            val i3 = i * 3
            val px = laserXyz[i3].toDouble()
            val py = laserXyz[i3 + 1].toDouble()
            val pz = laserXyz[i3 + 2].toDouble()
            val nx = laserNxyz[i3].toDouble()
            val ny = laserNxyz[i3 + 1].toDouble()
            val nz = laserNxyz[i3 + 2].toDouble()
            if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) continue
            val nl = sqrt(nx * nx + ny * ny + nz * nz)
            if (!nl.isFinite() || nl < 0.25) continue
            val unx = nx / nl; val uny = ny / nl; val unz = nz / nl
            val key = packKey(floor(px * invRefV).toInt(), floor(py * invRefV).toInt(), floor(pz * invRefV).toInt())
            val idx = vMap[key]
            if (idx == null) {
                if (sCount == cap) {
                    val newCap = cap * 2
                    sX = sX.copyOf(newCap); sY = sY.copyOf(newCap); sZ = sZ.copyOf(newCap)
                    sNx = sNx.copyOf(newCap); sNy = sNy.copyOf(newCap); sNz = sNz.copyOf(newCap)
                    sCnt = sCnt.copyOf(newCap)
                    cap = newCap
                }
                vMap[key] = sCount
                sX[sCount] = px; sY[sCount] = py; sZ[sCount] = pz
                sNx[sCount] = unx; sNy[sCount] = uny; sNz[sCount] = unz
                sCnt[sCount] = 1
                sCount++
            } else {
                // Keep coherent orientation if a sharp edge cell has slightly varied normals.
                val sign = if (sNx[idx] * unx + sNy[idx] * uny + sNz[idx] * unz < 0.0) -1.0 else 1.0
                sX[idx] += px; sY[idx] += py; sZ[idx] += pz
                sNx[idx] += sign * unx; sNy[idx] += sign * uny; sNz[idx] += sign * unz
                sCnt[idx]++
            }
        }

        val xyzNxyz = FloatArray(sCount * 6)
        val keys = LongArray(sCount)
        val counts = HashMap<Long, Int>(min(sCount, 131_072))
        val invCell = 1.0 / effCellM
        var validCount = 0
        for (i in 0 until sCount) {
            val inv = 1.0 / sCnt[i]
            val px = sX[i] * inv; val py = sY[i] * inv; val pz = sZ[i] * inv
            val nl = sqrt(sNx[i] * sNx[i] + sNy[i] * sNy[i] + sNz[i] * sNz[i])
            if (nl < 1e-4) continue
            val fo = validCount * 6
            xyzNxyz[fo] = px.toFloat(); xyzNxyz[fo + 1] = py.toFloat(); xyzNxyz[fo + 2] = pz.toFloat()
            xyzNxyz[fo + 3] = (sNx[i] / nl).toFloat()
            xyzNxyz[fo + 4] = (sNy[i] / nl).toFloat()
            xyzNxyz[fo + 5] = (sNz[i] / nl).toFloat()
            val ck = packKey(floor(px * invCell).toInt(), floor(py * invCell).toInt(), floor(pz * invCell).toInt())
            keys[validCount] = ck
            counts[ck] = (counts[ck] ?: 0) + 1
            validCount++
        }
        val buckets = HashMap<Long, IntArray>(counts.size * 2)
        val cursors = HashMap<Long, Int>(counts.size * 2)
        for ((k, c) in counts) buckets[k] = IntArray(c)
        for (i in 0 until validCount) {
            val k = keys[i]
            val cur = cursors[k] ?: 0
            buckets[k]!![cur] = i
            cursors[k] = cur + 1
        }
        return LaserRefGrid(
            xyzNxyz = if (validCount == sCount) xyzNxyz else xyzNxyz.copyOf(validCount * 6),
            count = validCount,
            cellM = effCellM,
            buckets = buckets,
        )
    }

    /**
     * Laser-authority gap-fill filter + seamless laser-boundary anchoring for Dense MVS / Cross3DGS:
     * 1. **Anisotropic exclusion**: drops any MVS/splat point whose same-side surface (`dot > 0.25`)
     *    already has laser coverage within `laserTangentRadiusM` laterally and `laserDepthBandM`
     *    along the laser normal, preventing noisy 1–3 mm MVS depth from polluting 0.2 mm laser walls
     *    while keeping opposite thin-wall faces, perpendicular 90-deg corners, and genuine laser gaps.
     * 2. **C1 laser-boundary anchoring**: for surviving gap-fill points within `borderRadiusM` of
     *    co-planar laser surfels (`dot >= 0.75`, `|p2p| <= laserDepthBandM`), measures the local
     *    Gaussian-weighted laser point-to-plane offset (clamped to `±maxSnapM`) and smoothly shifts
     *    the gap patch flush onto the bordering laser surface with a C1 Hermite fade to zero inside
     *    wider gaps, eliminating any step/lip at the laser-to-MVS seam.
     */
    internal fun filterAndAnchorGapFillCloud(
        cloud: DenseCloud,
        laserGrid: LaserRefGrid,
        voxelM: Double = 0.0005,
        laserTangentRadiusM: Double = max(voxelM * 2.5, 0.0022).coerceAtMost(0.0045),
        laserDepthBandM: Double = 0.008,
        borderRadiusM: Double = 0.015,
        maxSnapM: Double = 0.006,
    ): GapFillFilterResult {
        val n = cloud.count
        if (n <= 0 || laserGrid.count < 32) {
            return GapFillFilterResult(cloud, n, 0, 0, 0.0)
        }
        val tanR2 = laserTangentRadiusM * laserTangentRadiusM
        val exclMaxD2 = tanR2 + laserDepthBandM * laserDepthBandM
        val borderR2 = borderRadiusM * borderRadiusM
        val exclCellRad = ceil(sqrt(exclMaxD2) * laserGrid.invCell).toInt().coerceAtLeast(1)
        val anchorCellRad = ceil(borderRadiusM * laserGrid.invCell).toInt().coerceAtLeast(exclCellRad)
        val invTwoSigma2 = 1.0 / (2.0 * 0.006 * 0.006)
        val fadeSpan = (borderRadiusM - laserTangentRadiusM).coerceAtLeast(1e-4)

        val outXyz = FloatArray(n * 6)
        val outRgb = ByteArray(n * 3)
        val lArr = laserGrid.xyzNxyz
        var kept = 0
        var dropped = 0
        var anchored = 0
        var snapSumMm = 0.0

        for (i in 0 until n) {
            val fo = i * 6
            var px = cloud.xyzNxyz[fo].toDouble()
            var py = cloud.xyzNxyz[fo + 1].toDouble()
            var pz = cloud.xyzNxyz[fo + 2].toDouble()
            if (!px.isFinite() || !py.isFinite() || !pz.isFinite()) {
                dropped++
                continue
            }
            val nx = cloud.xyzNxyz[fo + 3].toDouble()
            val ny = cloud.xyzNxyz[fo + 4].toDouble()
            val nz = cloud.xyzNxyz[fo + 5].toDouble()
            val nl = if (cloud.hasNormals) sqrt(nx * nx + ny * ny + nz * nz) else 0.0
            val hasN = nl.isFinite() && nl > 0.25
            val unx = if (hasN) nx / nl else 0.0
            val uny = if (hasN) ny / nl else 0.0
            val unz = if (hasN) nz / nl else 0.0

            val gx = floor(px * laserGrid.invCell).toInt()
            val gy = floor(py * laserGrid.invCell).toInt()
            val gz = floor(pz * laserGrid.invCell).toInt()

            // Pass 1: Fast anisotropic laser-coverage exclusion in inner cells.
            var overlapped = false
            excl@ for (oz in -exclCellRad..exclCellRad) {
                for (oy in -exclCellRad..exclCellRad) {
                    for (ox in -exclCellRad..exclCellRad) {
                        val bucket = laserGrid.buckets[laserGrid.pack(gx + ox, gy + oy, gz + oz)] ?: continue
                        for (j in bucket) {
                            val lo = j * 6
                            val dx = px - lArr[lo].toDouble()
                            val dy = py - lArr[lo + 1].toDouble()
                            val dz = pz - lArr[lo + 2].toDouble()
                            val d2 = dx * dx + dy * dy + dz * dz
                            if (d2 > exclMaxD2) continue
                            val lnx = lArr[lo + 3].toDouble()
                            val lny = lArr[lo + 4].toDouble()
                            val lnz = lArr[lo + 5].toDouble()
                            if (hasN) {
                                val ndot = unx * lnx + uny * lny + unz * lnz
                                if (ndot < 0.25) continue
                            }
                            val dNorm = abs(dx * lnx + dy * lny + dz * lnz)
                            if (dNorm > laserDepthBandM) continue
                            val dTan2 = max(0.0, d2 - dNorm * dNorm)
                            if (dTan2 <= tanR2) {
                                overlapped = true
                                break@excl
                            }
                        }
                    }
                }
            }
            if (overlapped) {
                dropped++
                continue
            }

            // Pass 2: Seamless C1 laser-boundary anchoring for surviving gap-fill points.
            if (hasN) {
                var wSum = 0.0
                var deltaSum = 0.0
                var nBarX = 0.0; var nBarY = 0.0; var nBarZ = 0.0
                var minTanD = borderRadiusM + 1.0
                for (oz in -anchorCellRad..anchorCellRad) {
                    for (oy in -anchorCellRad..anchorCellRad) {
                        for (ox in -anchorCellRad..anchorCellRad) {
                            val bucket = laserGrid.buckets[laserGrid.pack(gx + ox, gy + oy, gz + oz)] ?: continue
                            for (j in bucket) {
                                val lo = j * 6
                                val lx = lArr[lo].toDouble(); val ly = lArr[lo + 1].toDouble(); val lz = lArr[lo + 2].toDouble()
                                val dx = lx - px; val dy = ly - py; val dz = lz - pz
                                val d2 = dx * dx + dy * dy + dz * dz
                                if (d2 > borderR2) continue
                                val lnx = lArr[lo + 3].toDouble()
                                val lny = lArr[lo + 4].toDouble()
                                val lnz = lArr[lo + 5].toDouble()
                                val ndot = unx * lnx + uny * lny + unz * lnz
                                if (ndot < 0.75) continue
                                // Signed point-to-plane offset from MVS point onto local laser surface.
                                val signedP2p = dx * lnx + dy * lny + dz * lnz
                                if (abs(signedP2p) > laserDepthBandM) continue
                                val tanD = sqrt(max(0.0, d2 - signedP2p * signedP2p))
                                if (tanD < minTanD) minTanD = tanD
                                val w = exp(-d2 * invTwoSigma2) * ndot
                                wSum += w
                                deltaSum += w * signedP2p
                                nBarX += w * lnx; nBarY += w * lny; nBarZ += w * lnz
                            }
                        }
                    }
                }
                if (wSum > 1e-6 && minTanD < borderRadiusM) {
                    val nLen = sqrt(nBarX * nBarX + nBarY * nBarY + nBarZ * nBarZ)
                    if (nLen > 1e-6) {
                        val delta = (deltaSum / wSum).coerceIn(-maxSnapM, maxSnapM)
                        val u = ((minTanD - laserTangentRadiusM) / fadeSpan).coerceIn(0.0, 1.0)
                        val fade = (1.0 - u) * (1.0 - u) * (1.0 + 2.0 * u)
                        val shift = fade * delta
                        if (abs(shift) > 1e-6) {
                            px += shift * (nBarX / nLen)
                            py += shift * (nBarY / nLen)
                            pz += shift * (nBarZ / nLen)
                            anchored++
                            snapSumMm += abs(shift) * 1000.0
                        }
                    }
                }
            }

            val do6 = kept * 6
            val do3 = kept * 3
            val co = i * 3
            outXyz[do6] = px.toFloat(); outXyz[do6 + 1] = py.toFloat(); outXyz[do6 + 2] = pz.toFloat()
            outXyz[do6 + 3] = cloud.xyzNxyz[fo + 3]
            outXyz[do6 + 4] = cloud.xyzNxyz[fo + 4]
            outXyz[do6 + 5] = cloud.xyzNxyz[fo + 5]
            outRgb[do3] = cloud.rgb[co]; outRgb[do3 + 1] = cloud.rgb[co + 1]; outRgb[do3 + 2] = cloud.rgb[co + 2]
            kept++
        }

        val outCloud = DenseCloud(
            xyzNxyz = if (kept == n) outXyz else outXyz.copyOf(kept * 6),
            rgb = if (kept == n) outRgb else outRgb.copyOf(kept * 3),
            count = kept,
            hasNormals = cloud.hasNormals,
            units = cloud.units,
        )
        return GapFillFilterResult(
            cloud = outCloud,
            inputCount = n,
            droppedOverlap = dropped,
            boundaryAnchored = anchored,
            meanSnapMm = if (anchored > 0) snapSumMm / anchored else 0.0,
        )
    }

    /**
     * Self-calibrates a small 6-DOF rigid camera-frame laser correction `(dR, dt)` across
     * exact BA keyframes (or evenly sampled Pass-2 VIO-aligned frames in two-pass Fusion)
     * using Huber-IRLS Gauss-Newton point-to-plane minimization.
     *
     * Compensates for minor laser mount flex, lens focus shifts, or calibration residual.
     * Conservatively clamped (`<= 2.0 deg`, `<= 8 mm`) and strictly accepted only when it reduces
     * median `|p2p|` error across the frames.
     */
    fun refineLaserExtrinsics(
        scaledLaserFrames: List<LaserFrame>,
        surface: SurfaceIndex,
    ): ExtrinsicCorrection {
        val idR = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
        val zeroT = doubleArrayOf(0.0, 0.0, 0.0)
        val noop = ExtrinsicCorrection(idR, zeroT, false, 0.0, 0.0, 0.0, 0.0)
        if (surface.isEmpty() || scaledLaserFrames.isEmpty()) return noop
        val exactKfs = scaledLaserFrames.filter { it.isExactKeyframe }
        val kfFrames = if (exactKfs.size >= 3) {
            exactKfs
        } else {
            val vioFrames = scaledLaserFrames.filter { it.vioAnchored }
            if (vioFrames.size < 3) return noop
            val stride = max(1, vioFrames.size / 32)
            vioFrames.filterIndexed { idx, _ -> idx % stride == 0 }
        }
        if (kfFrames.size < 3) return noop

        var curR = idR.copyOf()
        var curT = zeroT.copyOf()

        fun evalMedianMm(rExt: DoubleArray, tExt: DoubleArray): Double {
            val errs = ArrayList<Double>(2048)
            for (lf in kfFrames) {
                val r = lf.pose.r; val t = lf.pose.t
                val pts = lf.pointsCamM
                val n = pts.size / 3
                val step = max(1, n / 120)
                var i = 0
                while (i < n) {
                    val lx = pts[i * 3].toDouble(); val ly = pts[i * 3 + 1].toDouble(); val lz = pts[i * 3 + 2].toDouble()
                    val cx = rExt[0] * lx + rExt[1] * ly + rExt[2] * lz + tExt[0]
                    val cy = rExt[3] * lx + rExt[4] * ly + rExt[5] * lz + tExt[1]
                    val cz = rExt[6] * lx + rExt[7] * ly + rExt[8] * lz + tExt[2]
                    val dx = cx - t[0]; val dy = cy - t[1]; val dz = cz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    val hit = surface.findNearest(wx, wy, wz, 0.015)
                    if (hit != null) errs.add(abs(hit.signedP2p) * 1000.0)
                    i += step
                }
            }
            if (errs.size < 60) return Double.NaN
            errs.sort()
            return errs[errs.size / 2]
        }

        val beforeMm = evalMedianMm(curR, curT)
        if (!beforeMm.isFinite()) return noop

        val huberM = 0.003
        val aMat = DoubleArray(36)
        val bVec = DoubleArray(6)
        val jac = DoubleArray(6)

        for (iter in 0 until 6) {
            aMat.fill(0.0); bVec.fill(0.0)
            // Light Tikhonov damping anchored to identity: locks unconstrained axes without shrinking
            // well-observed axes (prevents systematic bias on true mount/focus offsets).
            val rotLogCur = rotLog(curR)
            val rotReg = 0.5; val transReg = 1.0
            for (k in 0 until 3) {
                aMat[k * 6 + k] += rotReg
                bVec[k] -= rotReg * rotLogCur[k]
                aMat[(k + 3) * 6 + (k + 3)] += transReg
                bVec[k + 3] -= transReg * curT[k]
            }

            var inliers = 0
            for (lf in kfFrames) {
                val r = lf.pose.r; val t = lf.pose.t
                val pts = lf.pointsCamM
                val n = pts.size / 3
                val step = max(1, n / 120)
                var i = 0
                while (i < n) {
                    val lx = pts[i * 3].toDouble(); val ly = pts[i * 3 + 1].toDouble(); val lz = pts[i * 3 + 2].toDouble()
                    val cx = curR[0] * lx + curR[1] * ly + curR[2] * lz + curT[0]
                    val cy = curR[3] * lx + curR[4] * ly + curR[5] * lz + curT[1]
                    val cz = curR[6] * lx + curR[7] * ly + curR[8] * lz + curT[2]
                    val dx = cx - t[0]; val dy = cy - t[1]; val dz = cz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    val hit = surface.findNearest(wx, wy, wz, 0.015)
                    if (hit != null && abs(hit.signedP2p) < 0.012) {
                        // Rotate surface normal into camera frame: n_cam = R * n_world
                        val ncx = r[0] * hit.nx + r[1] * hit.ny + r[2] * hit.nz
                        val ncy = r[3] * hit.nx + r[4] * hit.ny + r[5] * hit.nz
                        val ncz = r[6] * hit.nx + r[7] * hit.ny + r[8] * hit.nz
                        val w = if (abs(hit.signedP2p) <= huberM) 1.0 else huberM / abs(hit.signedP2p)
                        // p_cam' = p_cam + dtheta x p_cam + dt => J = [(p_cam x n_cam), n_cam]
                        jac[0] = cy * ncz - cz * ncy
                        jac[1] = cz * ncx - cx * ncz
                        jac[2] = cx * ncy - cy * ncx
                        jac[3] = ncx; jac[4] = ncy; jac[5] = ncz
                        for (ri in 0 until 6) {
                            val wr = w * jac[ri]
                            bVec[ri] -= wr * hit.signedP2p
                            val rowOff = ri * 6
                            for (ci in 0 until 6) aMat[rowOff + ci] += wr * jac[ci]
                        }
                        inliers++
                    }
                    i += step
                }
            }
            if (inliers < 60) break
            val step6 = solve6x6(aMat, bVec) ?: break
            val dR = rodrigues(step6[0], step6[1], step6[2])
            val nextR = matMul3(dR, curR)
            val nextT = doubleArrayOf(
                dR[0] * curT[0] + dR[1] * curT[1] + dR[2] * curT[2] + step6[3],
                dR[3] * curT[0] + dR[4] * curT[1] + dR[5] * curT[2] + step6[4],
                dR[6] * curT[0] + dR[7] * curT[1] + dR[8] * curT[2] + step6[5],
            )
            curR = nextR; curT = nextT
            if (sqrt(step6[0] * step6[0] + step6[1] * step6[1] + step6[2] * step6[2]) < 1e-5 &&
                sqrt(step6[3] * step6[3] + step6[4] * step6[4] + step6[5] * step6[5]) < 1e-5
            ) break
        }

        val rotDeg = rotationAngleDeg(curR, idR)
        val transMm = sqrt(curT[0] * curT[0] + curT[1] * curT[1] + curT[2] * curT[2]) * 1000.0
        if (rotDeg > 2.0 || transMm > 8.0) {
            return ExtrinsicCorrection(idR, zeroT, false, rotDeg, transMm, beforeMm, beforeMm)
        }
        val afterMm = evalMedianMm(curR, curT)
        val accepted = afterMm.isFinite() && afterMm < beforeMm - 0.03
        runCatching {
            Log.i(
                TAG,
                "Laser extrinsic self-cal: accepted=$accepted rot=%.2fdeg trans=%.2fmm median=%.2f->%.2fmm"
                    .format(rotDeg, transMm, beforeMm, if (afterMm.isFinite()) afterMm else beforeMm),
            )
        }
        return if (accepted) {
            ExtrinsicCorrection(curR, curT, true, rotDeg, transMm, beforeMm, afterMm)
        } else {
            ExtrinsicCorrection(idR, zeroT, false, 0.0, 0.0, beforeMm, beforeMm)
        }
    }

    private fun applyExtrinsicToFrames(
        frames: List<LaserFrame>,
        ext: ExtrinsicCorrection,
    ): List<LaserFrame> {
        if (!ext.applied) return frames
        val r = ext.r; val t = ext.t
        return frames.map { lf ->
            val src = lf.pointsCamM
            val dst = FloatArray(src.size)
            val n = src.size / 3
            for (i in 0 until n) {
                val x = src[i * 3].toDouble(); val y = src[i * 3 + 1].toDouble(); val z = src[i * 3 + 2].toDouble()
                dst[i * 3] = (r[0] * x + r[1] * y + r[2] * z + t[0]).toFloat()
                dst[i * 3 + 1] = (r[3] * x + r[4] * y + r[5] * z + t[1]).toFloat()
                dst[i * 3 + 2] = (r[6] * x + r[7] * y + r[8] * z + t[2]).toFloat()
            }
            lf.copy(pointsCamM = dst)
        }
    }

    // =========================================================================
    // Stage 3: Rigid-Window VIO-Regularized Point-to-Plane ICP
    // =========================================================================

    /**
     * Groups consecutive laser frames into short rigid 2D surface windows (up to [windowSize]
     * contiguous frames) and snaps each window onto [surface] via Huber-IRLS Gauss-Newton
     * Point-to-Plane ICP with a total-displacement prior anchored to VIO.
     *
     * Grouping 5 adjacent sweeps (~150 ms, < 0.2 mm relative VIO drift) forms a true 2D surface
     * patch so ICP locks all 6 DOFs cleanly without sliding along a single 1D laser stripe.
     * Any window that fails to converge within [maxPostMedianMm] or [< minInlierFrac] is dropped.
     */
    fun refineLaserSweepsIcp(
        frames: List<LaserFrame>,
        surface: SurfaceIndex,
        windowSize: Int = 5,
        maxCorrDistM: Double = 0.018,
        maxTransM: Double = 0.025,
        maxRotDeg: Double = 4.0,
        maxPostMedianMm: Double = 3.5,
        minInlierFrac: Double = 0.45,
        allowGapWindows: Boolean = false,
        minAnchorPoints: Int = 0,
        objectBounds: DoubleArray? = null,
    ): IcpSummary {
        if (frames.isEmpty() || surface.isEmpty()) {
            return IcpSummary(frames, frames.size, 0, 0.0, 0.0)
        }

        // Partition sorted frames into contiguous windows (never bridging large frame jumps).
        val sorted = frames.sortedBy { it.frame }
        val windows = ArrayList<List<LaserFrame>>()
        var curWin = ArrayList<LaserFrame>(windowSize)
        for (lf in sorted) {
            if (curWin.isNotEmpty() && (curWin.size >= windowSize || lf.frame - curWin.last().frame > 6)) {
                windows.add(curWin)
                curWin = ArrayList(windowSize)
            }
            curWin.add(lf)
        }
        if (curWin.isNotEmpty()) windows.add(curWin)

        val accepted = ArrayList<LaserFrame>(frames.size)
        var rejectedCount = 0
        val preErrs = ArrayList<Double>(4096)
        val postErrs = ArrayList<Double>(4096)

        data class WindowEval(
            val avgCost: Double,
            val medMm: Double,
            val inlierFrac: Double,
            val tightCount: Int,
            val matchedCount: Int,
        )
        data class AnchorCorrection(
            val midFrame: Int,
            val mx: Double,
            val my: Double,
            val mz: Double,
            val r: DoubleArray,
            val t: DoubleArray,
        )
        val anchors = ArrayList<AnchorCorrection>()
        val pendingGapWindows = ArrayList<Pair<Int, List<LaserFrame>>>()

        val aMat = DoubleArray(36)
        val bVec = DoubleArray(6)
        val jac = DoubleArray(6)
        val huberM = 0.003

        fun huberCost(absR: Double): Double =
            if (absR <= huberM) 0.5 * absR * absR else huberM * (absR - 0.5 * huberM)

        fun applyRigidToWindow(
            win: List<LaserFrame>,
            mx: Double,
            my: Double,
            mz: Double,
            bestR: DoubleArray,
            bestT: DoubleArray,
        ) {
            for (lf in win) {
                val c = lf.pose.centre()
                val ocx = c[0] - mx; val ocy = c[1] - my; val ocz = c[2] - mz
                val cxNew = mx + bestR[0] * ocx + bestR[1] * ocy + bestR[2] * ocz + bestT[0]
                val cyNew = my + bestR[3] * ocx + bestR[4] * ocy + bestR[5] * ocz + bestT[1]
                val czNew = mz + bestR[6] * ocx + bestR[7] * ocy + bestR[8] * ocz + bestT[2]
                val rNew = matMul3BT(lf.pose.r, bestR)
                val tNew = doubleArrayOf(
                    -(rNew[0] * cxNew + rNew[1] * cyNew + rNew[2] * czNew),
                    -(rNew[3] * cxNew + rNew[4] * cyNew + rNew[5] * czNew),
                    -(rNew[6] * cxNew + rNew[7] * cyNew + rNew[8] * czNew),
                )
                accepted.add(lf.copy(pose = CameraPose(rNew, tNew, matToQuat(rNew))))
            }
        }

        for (win in windows) {
            // Collect world-space laser points for this rigid window.
            val rawPts = ArrayList<Double>(win.size * 180)
            for (lf in win) {
                val r = lf.pose.r; val t = lf.pose.t
                val pts = lf.pointsCamM
                val n = pts.size / 3
                val stride = max(1, n / 90)
                var i = 0
                while (i < n) {
                    val px = pts[i * 3].toDouble(); val py = pts[i * 3 + 1].toDouble(); val pz = pts[i * 3 + 2].toDouble()
                    val dx = px - t[0]; val dy = py - t[1]; val dz = pz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    if (wx.isFinite() && wy.isFinite() && wz.isFinite()) {
                        rawPts.add(wx); rawPts.add(wy); rawPts.add(wz)
                    }
                    i += stride
                }
            }
            val mPts = rawPts.size / 3
            if (mPts < 15) {
                rejectedCount += win.size
                continue
            }

            // Centroid of the window for numerically well-conditioned rotation Jacobian.
            var mx = 0.0; var my = 0.0; var mz = 0.0
            for (i in 0 until mPts) {
                mx += rawPts[i * 3]; my += rawPts[i * 3 + 1]; mz += rawPts[i * 3 + 2]
            }
            mx /= mPts; my /= mPts; mz /= mPts

            // Rigid world correction around centroid: p' = m + dR * (p - m) + dT.
            var curR = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
            var curT = doubleArrayOf(0.0, 0.0, 0.0)

            fun evaluate(rW: DoubleArray, tW: DoubleArray): WindowEval {
                var costSum = 0.0
                var matched = 0
                var tight = 0
                val absList = ArrayList<Double>(mPts)
                for (i in 0 until mPts) {
                    val ox = rawPts[i * 3] - mx; val oy = rawPts[i * 3 + 1] - my; val oz = rawPts[i * 3 + 2] - mz
                    val wx = mx + rW[0] * ox + rW[1] * oy + rW[2] * oz + tW[0]
                    val wy = my + rW[3] * ox + rW[4] * oy + rW[5] * oz + tW[1]
                    val wz = mz + rW[6] * ox + rW[7] * oy + rW[8] * oz + tW[2]
                    val hit = surface.findNearest(wx, wy, wz, maxCorrDistM)
                    if (hit != null) {
                        val ar = abs(hit.signedP2p)
                        absList.add(ar * 1000.0)
                        costSum += huberCost(ar)
                        matched++
                        if (ar <= 0.005 && hit.dist <= 0.012) tight++
                    }
                }
                if (matched < 10) return WindowEval(Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, 0.0, tight, matched)
                absList.sort()
                val medMm = absList[absList.size / 2]
                val avgCost = costSum / matched
                return WindowEval(avgCost, medMm, tight.toDouble() / mPts.toDouble(), tight, matched)
            }

            val initEval = evaluate(curR, curT)
            if (initEval.medMm.isFinite()) preErrs.add(initEval.medMm)

            // Exact BA keyframes already sit on the BA trajectory; only allow tiny refinement if needed.
            val allExact = win.all { it.isExactKeyframe }
            val maxIter = if (allExact) 2 else 6
            val rotPrior = if (allExact) 40.0 else 0.5
            val transPrior = if (allExact) 200.0 else 0.5

            var bestR = curR.copyOf()
            var bestT = curT.copyOf()
            var bestEval = initEval
            var hitTrustLimit = false
            var lastStepTransM = 0.0

            for (iter in 0 until maxIter) {
                aMat.fill(0.0); bVec.fill(0.0)
                val curLog = rotLog(curR)
                for (k in 0 until 3) {
                    aMat[k * 6 + k] += rotPrior
                    bVec[k] -= rotPrior * curLog[k]
                    aMat[(k + 3) * 6 + (k + 3)] += transPrior
                    bVec[k + 3] -= transPrior * curT[k]
                }
                var used = 0
                for (i in 0 until mPts) {
                    val ox = rawPts[i * 3] - mx; val oy = rawPts[i * 3 + 1] - my; val oz = rawPts[i * 3 + 2] - mz
                    val rx = curR[0] * ox + curR[1] * oy + curR[2] * oz + curT[0]
                    val ry = curR[3] * ox + curR[4] * oy + curR[5] * oz + curT[1]
                    val rz = curR[6] * ox + curR[7] * oy + curR[8] * oz + curT[2]
                    val hit = surface.findNearest(mx + rx, my + ry, mz + rz, maxCorrDistM) ?: continue
                    val ar = abs(hit.signedP2p)
                    if (ar > maxCorrDistM) continue
                    val w = if (ar <= huberM) 1.0 else huberM / ar
                    jac[0] = ry * hit.nz - rz * hit.ny
                    jac[1] = rz * hit.nx - rx * hit.nz
                    jac[2] = rx * hit.ny - ry * hit.nx
                    jac[3] = hit.nx; jac[4] = hit.ny; jac[5] = hit.nz
                    for (ri in 0 until 6) {
                        val wr = w * jac[ri]
                        bVec[ri] -= wr * hit.signedP2p
                        val rowOff = ri * 6
                        for (ci in 0 until 6) aMat[rowOff + ci] += wr * jac[ci]
                    }
                    used++
                }
                if (used < 12) break
                val step6 = solve6x6(aMat, bVec) ?: break
                val stepRotRad = sqrt(step6[0] * step6[0] + step6[1] * step6[1] + step6[2] * step6[2])
                val stepTransM = sqrt(step6[3] * step6[3] + step6[4] * step6[4] + step6[5] * step6[5])
                lastStepTransM = stepTransM
                val dR = rodrigues(step6[0], step6[1], step6[2])
                val candR = matMul3(dR, curR)
                val candT = doubleArrayOf(
                    dR[0] * curT[0] + dR[1] * curT[1] + dR[2] * curT[2] + step6[3],
                    dR[3] * curT[0] + dR[4] * curT[1] + dR[5] * curT[2] + step6[4],
                    dR[6] * curT[0] + dR[7] * curT[1] + dR[8] * curT[2] + step6[5],
                )
                val rotDeg = rotationAngleDeg(candR, doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
                val transM = sqrt(candT[0] * candT[0] + candT[1] * candT[1] + candT[2] * candT[2])
                if (rotDeg > maxRotDeg || transM > maxTransM) {
                    hitTrustLimit = true
                    break
                }

                val candEval = evaluate(candR, candT)
                if (candEval.avgCost < bestEval.avgCost) {
                    bestEval = candEval
                    bestR = candR; bestT = candT
                    curR = candR; curT = candT
                } else {
                    break
                }
                if (stepRotRad < 1e-4 && stepTransM < 5e-5) break
            }

            // Reject sweeps whose ICP solver slammed into the trust-region limit or terminated
            // while still sliding >2 mm/iter (e.g. a corrupted jump hooking a plane edge).
            val converged = !hitTrustLimit && lastStepTransM <= 0.002
            val anchorOk = converged && bestEval.medMm.isFinite() && bestEval.medMm <= maxPostMedianMm &&
                (bestEval.inlierFrac >= minInlierFrac || (minAnchorPoints > 0 && bestEval.tightCount >= minAnchorPoints))

            if (anchorOk) {
                postErrs.add(bestEval.medMm)
                val midFrame = (win.first().frame + win.last().frame) / 2
                anchors.add(AnchorCorrection(midFrame, mx, my, mz, bestR, bestT))
                applyRigidToWindow(win, mx, my, mz, bestR, bestT)
            } else if (allowGapWindows && bestEval.matchedCount < 10 && objectBounds != null && objectBounds.size >= 6) {
                // Window lies inside a wide MVS/Splat hole (no conflicting BA surface nearby).
                // Defer until all anchor windows are known, then keep if >= 60% inside object bounds
                // and neighboring an anchor-verified sweep.
                var inside = 0
                for (i in 0 until mPts) {
                    val wx = rawPts[i * 3]; val wy = rawPts[i * 3 + 1]; val wz = rawPts[i * 3 + 2]
                    if (wx in objectBounds[0]..objectBounds[1] &&
                        wy in objectBounds[2]..objectBounds[3] &&
                        wz in objectBounds[4]..objectBounds[5]
                    ) inside++
                }
                if (inside * 10 >= mPts * 6) {
                    pendingGapWindows.add(((win.first().frame + win.last().frame) / 2) to win)
                } else {
                    rejectedCount += win.size
                }
            } else {
                rejectedCount += win.size
            }
        }

        // Propagate smooth rigid correction from nearest anchor-verified window into pure-gap windows.
        var keptGapWindows = 0
        for ((midFrame, win) in pendingGapWindows) {
            val nearest = anchors.minByOrNull { abs(it.midFrame - midFrame) }
            if (nearest != null && abs(nearest.midFrame - midFrame) <= 180) {
                applyRigidToWindow(win, nearest.mx, nearest.my, nearest.mz, nearest.r, nearest.t)
                keptGapWindows++
            } else {
                rejectedCount += win.size
            }
        }
        if (keptGapWindows > 0) accepted.sortBy { it.frame }

        preErrs.sort(); postErrs.sort()
        val preMed = if (preErrs.isNotEmpty()) preErrs[preErrs.size / 2] else 0.0
        val postMed = if (postErrs.isNotEmpty()) postErrs[postErrs.size / 2] else preMed
        runCatching {
            Log.i(
                TAG,
                "Rigid-window ICP: accepted=${accepted.size}/${frames.size} (rejected=$rejectedCount gapWin=$keptGapWindows) " +
                    "median |p2p| %.2fmm -> %.2fmm".format(preMed, postMed),
            )
        }
        return IcpSummary(
            frames = accepted,
            acceptedFrames = accepted.size,
            rejectedFrames = rejectedCount,
            preMedianMm = preMed,
            postMedianMm = postMed,
        )
    }

    // =========================================================================
    // Point Cloud, Mask & Cross3DGS Surfel Readers
    // =========================================================================

    /**
     * Reads a binary little-endian Parallax PLY (`dense.ply` or `sparse.ply`).
     * Supports float x/y/z, optional float nx/ny/nz, and optional uchar red/green/blue.
     */
    fun readParallaxPly(file: File, maxPoints: Int = 3_000_000): DenseCloud? {
        if (!file.isFile || file.length() < 32L) return null
        val raw = BufferedInputStream(FileInputStream(file)).use { it.readBytes() }
        val marker = "end_header\n".toByteArray(Charsets.US_ASCII)
        val markerCrLf = "end_header\r\n".toByteArray(Charsets.US_ASCII)
        var headerEnd = indexOfBytes(raw, marker)
        var dataOffset = if (headerEnd >= 0) headerEnd + marker.size else -1
        if (headerEnd < 0) {
            headerEnd = indexOfBytes(raw, markerCrLf)
            dataOffset = if (headerEnd >= 0) headerEnd + markerCrLf.size else -1
        }
        if (headerEnd < 0 || dataOffset < 0) return null

        val header = String(raw, 0, headerEnd, Charsets.US_ASCII)
        if (!header.contains("binary_little_endian")) return null

        var vertexCount = 0
        var inVertex = false
        var stride = 0
        var offX = -1; var offY = -1; var offZ = -1
        var offNx = -1; var offNy = -1; var offNz = -1
        var offR = -1; var offG = -1; var offB = -1
        var offWeight = -1
        var weightType = ""
        var units: String? = null

        for (rawLine in header.lineSequence()) {
            val line = rawLine.trim()
            if (line.startsWith("comment ")) {
                val parts = line.split(Regex("\\s+"))
                if (parts.size >= 3 && parts[1].equals("units", ignoreCase = true)) {
                    units = parts[2].lowercase(Locale.ROOT)
                }
                continue
            }
            if (line.startsWith("element ")) {
                val parts = line.split(Regex("\\s+"))
                inVertex = parts.size >= 3 && parts[1] == "vertex"
                if (inVertex) vertexCount = parts[2].toIntOrNull() ?: 0
                continue
            }
            if (!inVertex || !line.startsWith("property ")) continue
            val parts = line.split(Regex("\\s+"))
            if (parts.size < 3 || parts[1] == "list") continue
            val typeSize = when (parts[1]) {
                "float", "float32", "int", "int32", "uint", "uint32" -> 4
                "double", "float64" -> 8
                "short", "int16", "ushort", "uint16" -> 2
                "uchar", "uint8", "char", "int8" -> 1
                else -> return null
            }
            when (parts[2]) {
                "x" -> offX = stride
                "y" -> offY = stride
                "z" -> offZ = stride
                "nx" -> offNx = stride
                "ny" -> offNy = stride
                "nz" -> offNz = stride
                "red", "r" -> offR = stride
                "green", "g" -> offG = stride
                "blue", "b" -> offB = stride
                "weight" -> { offWeight = stride; weightType = parts[1] }
            }
            stride += typeSize
        }
        if (vertexCount <= 0 || stride < 12 || offX < 0 || offY < 0 || offZ < 0) return null
        val available = ((raw.size - dataOffset) / stride).coerceAtMost(vertexCount)
        if (available <= 0) return null

        val step = max(1, (available + maxPoints - 1) / maxPoints)
        val outCap = (available + step - 1) / step
        val xyzNxyz = FloatArray(outCap * 6)
        val rgb = ByteArray(outCap * 3)
        val weights = if (offWeight >= 0) FloatArray(outCap) else null
        val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
        val hasNormals = offNx >= 0 && offNy >= 0 && offNz >= 0
        val hasColor = offR >= 0 && offG >= 0 && offB >= 0

        var outCount = 0
        var i = 0
        while (i < available) {
            val base = dataOffset + i * stride
            val x = bb.getFloat(base + offX)
            val y = bb.getFloat(base + offY)
            val z = bb.getFloat(base + offZ)
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                val nx = if (hasNormals) bb.getFloat(base + offNx) else 0f
                val ny = if (hasNormals) bb.getFloat(base + offNy) else 0f
                val nz = if (hasNormals) bb.getFloat(base + offNz) else 0f
                val fo = outCount * 6
                xyzNxyz[fo] = x; xyzNxyz[fo + 1] = y; xyzNxyz[fo + 2] = z
                xyzNxyz[fo + 3] = if (nx.isFinite()) nx else 0f
                xyzNxyz[fo + 4] = if (ny.isFinite()) ny else 0f
                xyzNxyz[fo + 5] = if (nz.isFinite()) nz else 0f
                val co = outCount * 3
                if (hasColor) {
                    rgb[co] = raw[base + offR]
                    rgb[co + 1] = raw[base + offG]
                    rgb[co + 2] = raw[base + offB]
                } else {
                    rgb[co] = 200.toByte(); rgb[co + 1] = 200.toByte(); rgb[co + 2] = 200.toByte()
                }
                if (weights != null) {
                    val wVal = when (weightType) {
                        "double", "float64" -> bb.getDouble(base + offWeight).toFloat()
                        else -> bb.getFloat(base + offWeight)
                    }
                    weights[outCount] = if (wVal.isFinite() && wVal > 0f) wVal else 0f
                }
                outCount++
            }
            i += step
        }
        return DenseCloud(
            xyzNxyz = if (outCount == outCap) xyzNxyz else xyzNxyz.copyOf(outCount * 6),
            rgb = if (outCount == outCap) rgb else rgb.copyOf(outCount * 3),
            count = outCount,
            hasNormals = hasNormals,
            weights = weights?.let { if (outCount == outCap) it else it.copyOf(outCount) },
            units = units,
        )
    }

    /** Loads up to [maxViews] evenly distributed U2Net object masks paired with scaled BA poses. */
    fun loadMaskViews(
        scan: Scan,
        poses: Map<String, CameraPose>,
        scale: Double,
        maxViews: Int = 16,
    ): List<MaskView> {
        val masksDir = File(scan.dir, "masks")
        if (!masksDir.isDirectory) return emptyList()
        val maskFiles = masksDir.listFiles { f -> f.isFile && f.name.endsWith(".png", true) }
            ?.sortedBy { it.name } ?: return emptyList()
        if (maskFiles.isEmpty()) return emptyList()

        val views = ArrayList<MaskView>(min(maxViews, maskFiles.size))
        val step = max(1, maskFiles.size / maxViews)
        var i = 0
        while (i < maskFiles.size && views.size < maxViews) {
            val mf = maskFiles[i]
            val stem = mf.name.removeSuffix(".png").removeSuffix(".PNG")
            val pose = poses["$stem.jpg"] ?: poses["$stem.jpeg"] ?: poses["$stem.png"] ?: poses[stem]
            if (pose != null) {
                val bmp = runCatching { BitmapFactory.decodeFile(mf.absolutePath) }.getOrNull()
                if (bmp != null) {
                    val w = bmp.width; val h = bmp.height
                    val px = IntArray(w * h)
                    bmp.getPixels(px, 0, w, 0, 0, w, h)
                    bmp.recycle()
                    val alpha = ByteArray(w * h) { idx -> if ((px[idx] and 0xFF) >= 96) 1 else 0 }
                    views += MaskView(pose.scaled(scale), alpha, w, h)
                }
            }
            i += step
        }
        return views
    }

    /**
     * Projects camera-frame 3D point `(cx, cy, cz)` into distorted pixel coordinates `(u, v)`
     * using OpenCV Brown-Conrady `(k1, k2, p1, p2, k3)` intrinsics, writing `[u, v]` into [outUv].
     * Returns `false` if behind the camera or outside the monotonic radial-distortion domain.
     */
    internal fun projectDistorted(
        cx: Double,
        cy: Double,
        cz: Double,
        intr: Intrinsics,
        outUv: DoubleArray,
        minZ: Double = 1e-4,
    ): Boolean {
        if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite() || cz <= minZ) return false
        val x = cx / cz
        val y = cy / cz
        val hasDist = abs(intr.k1) > 1e-12 || abs(intr.k2) > 1e-12 ||
            abs(intr.p1) > 1e-12 || abs(intr.p2) > 1e-12 || abs(intr.k3) > 1e-12
        val xd: Double
        val yd: Double
        if (hasDist) {
            val r2 = x * x + y * y
            if (r2 > 9.0) return false
            val radial = 1.0 + r2 * (intr.k1 + r2 * (intr.k2 + r2 * intr.k3))
            val dr = 1.0 + r2 * (3.0 * intr.k1 + r2 * (5.0 * intr.k2 + r2 * 7.0 * intr.k3))
            if (radial <= 0.0 || dr <= 0.0) return false
            val twoXy = 2.0 * x * y
            xd = x * radial + intr.p1 * twoXy + intr.p2 * (r2 + 2.0 * x * x)
            yd = y * radial + intr.p1 * (r2 + 2.0 * y * y) + intr.p2 * twoXy
        } else {
            xd = x
            yd = y
        }
        val u = intr.fx * xd + intr.cx
        val v = intr.fy * yd + intr.cy
        if (!u.isFinite() || !v.isFinite()) return false
        outUv[0] = u
        outUv[1] = v
        return true
    }

    /** Returns true if a 3D world point projects inside the foreground mask in >= 50% of observing views. */
    fun isPointInMaskForeground(
        wx: Double,
        wy: Double,
        wz: Double,
        views: List<MaskView>,
        intr: Intrinsics,
        uvScratch: DoubleArray = DoubleArray(2),
    ): Boolean {
        var visible = 0
        var inside = 0
        for (v in views) {
            val r = v.pose.r; val t = v.pose.t
            val cz = r[6] * wx + r[7] * wy + r[8] * wz + t[2]
            if (cz <= 0.03) continue
            val cx = r[0] * wx + r[1] * wy + r[2] * wz + t[0]
            val cy = r[3] * wx + r[4] * wy + r[5] * wz + t[1]
            if (!projectDistorted(cx, cy, cz, intr, uvScratch, minZ = 0.03)) continue
            val u = (uvScratch[0] * v.w / max(1, intr.width)).roundToInt()
            val vv = (uvScratch[1] * v.h / max(1, intr.height)).roundToInt()
            if (u in 0 until v.w && vv in 0 until v.h) {
                visible++
                if (v.mask[vv * v.w + u].toInt() != 0) inside++
            }
        }
        return visible > 0 && inside * 2 >= visible
    }

    /** Filters a dense cloud through U2Net object masks when masks exist. */
    fun filterByMasks(
        scan: Scan,
        cloud: DenseCloud,
        poses: Map<String, CameraPose>,
        intr: Intrinsics,
        scale: Double,
        preloadedViews: List<MaskView>? = null,
    ): Pair<DenseCloud, Boolean> {
        val views = preloadedViews ?: loadMaskViews(scan, poses, scale, maxViews = 16)
        if (views.isEmpty()) return cloud to false
        val keptXyz = FloatArray(cloud.count * 6)
        val keptRgb = ByteArray(cloud.count * 3)
        val uvScratch = DoubleArray(2)
        var kept = 0
        for (i in 0 until cloud.count) {
            val fo = i * 6
            if (isPointInMaskForeground(
                    cloud.xyzNxyz[fo].toDouble(),
                    cloud.xyzNxyz[fo + 1].toDouble(),
                    cloud.xyzNxyz[fo + 2].toDouble(),
                    views,
                    intr,
                    uvScratch,
                )
            ) {
                System.arraycopy(cloud.xyzNxyz, fo, keptXyz, kept * 6, 6)
                System.arraycopy(cloud.rgb, i * 3, keptRgb, kept * 3, 3)
                kept++
            }
        }
        if (kept < 100) return cloud to false
        return DenseCloud(
            xyzNxyz = keptXyz.copyOf(kept * 6),
            rgb = keptRgb.copyOf(kept * 3),
            count = kept,
            hasNormals = cloud.hasNormals,
        ) to true
    }

    /**
     * Filters BA-posed laser sweeps through U2Net object masks.
     *
     * [pointScale] converts camera-frame laser coordinates (`pointsCamM`, metres) into the
     * coordinate unit of `lf.pose.t` and [views] (1.0 in metric space; `1.0 / laserScale` in
     * raw non-metric COLMAP space).
     */
    fun filterLaserFramesByMasks(
        laserFrames: List<LaserFrame>,
        views: List<MaskView>,
        intr: Intrinsics,
        pointScale: Double = 1.0,
    ): Pair<List<LaserFrame>, Boolean> {
        if (laserFrames.isEmpty() || views.isEmpty()) return laserFrames to false
        var totalPts = 0
        var keptTotal = 0
        val uvScratch = DoubleArray(2)
        val out = ArrayList<LaserFrame>(laserFrames.size)
        for (lf in laserFrames) {
            val r = lf.pose.r; val t = lf.pose.t
            val pts = lf.pointsCamM
            val n = pts.size / 3
            totalPts += n
            val keptPts = FloatArray(pts.size)
            var kept = 0
            for (i in 0 until n) {
                val dx = pts[i * 3].toDouble() * pointScale - t[0]
                val dy = pts[i * 3 + 1].toDouble() * pointScale - t[1]
                val dz = pts[i * 3 + 2].toDouble() * pointScale - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                if (isPointInMaskForeground(wx, wy, wz, views, intr, uvScratch)) {
                    keptPts[kept * 3] = pts[i * 3]
                    keptPts[kept * 3 + 1] = pts[i * 3 + 1]
                    keptPts[kept * 3 + 2] = pts[i * 3 + 2]
                    kept++
                }
            }
            if (kept > 0) {
                keptTotal += kept
                out += lf.copy(pointsCamM = if (kept == n) keptPts else keptPts.copyOf(kept * 3))
            }
        }
        val minRequired = max(1, totalPts / 20)
        if (keptTotal < minRequired) return laserFrames to false
        return out to true
    }

    /**
     * Spatial-hash surface gate used by [LaserInit] and tests to drop stray air/far-table laser
     * points and drifted frames before seeding Cross3DGS.
     */
    fun filterLaserFramesBySurface(
        laserFrames: List<LaserFrame>,
        dense: DenseCloud,
        splatSurfels: DenseCloud? = null,
        cellM: Double = 0.010,
        minFrameInlierFrac: Double = 0.45,
    ): Pair<List<LaserFrame>, Boolean> {
        val splatCount = splatSurfels?.count ?: 0
        if (laserFrames.isEmpty() || dense.count + splatCount < 500) return laserFrames to false
        val invCell = 1.0 / cellM.coerceAtLeast(0.002)
        fun packCell(gx: Int, gy: Int, gz: Int): Long =
            ((gx.toLong() + 500_000L) shl 40) or ((gy.toLong() + 500_000L) shl 20) or (gz.toLong() + 500_000L)

        val occ = HashSet<Long>((dense.count + splatCount).coerceAtMost(400_000))
        for (i in 0 until dense.count) {
            val fo = i * 6
            val x = dense.xyzNxyz[fo].toDouble(); val y = dense.xyzNxyz[fo + 1].toDouble(); val z = dense.xyzNxyz[fo + 2].toDouble()
            if (x.isFinite() && y.isFinite() && z.isFinite()) {
                occ.add(packCell(floor(x * invCell).toInt(), floor(y * invCell).toInt(), floor(z * invCell).toInt()))
            }
        }
        if (splatSurfels != null) {
            for (i in 0 until splatSurfels.count) {
                val fo = i * 6
                val x = splatSurfels.xyzNxyz[fo].toDouble(); val y = splatSurfels.xyzNxyz[fo + 1].toDouble(); val z = splatSurfels.xyzNxyz[fo + 2].toDouble()
                if (x.isFinite() && y.isFinite() && z.isFinite()) {
                    occ.add(packCell(floor(x * invCell).toInt(), floor(y * invCell).toInt(), floor(z * invCell).toInt()))
                }
            }
        }
        if (occ.isEmpty()) return laserFrames to false

        var totalPts = 0
        var keptTotal = 0
        val out = ArrayList<LaserFrame>(laserFrames.size)
        for (lf in laserFrames) {
            val r = lf.pose.r; val t = lf.pose.t
            val pts = lf.pointsCamM
            val n = pts.size / 3
            if (n <= 0) continue
            totalPts += n
            val keptPts = FloatArray(pts.size)
            var kept = 0
            for (i in 0 until n) {
                val dx = pts[i * 3].toDouble() - t[0]
                val dy = pts[i * 3 + 1].toDouble() - t[1]
                val dz = pts[i * 3 + 2].toDouble() - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                val gx = floor(wx * invCell).toInt()
                val gy = floor(wy * invCell).toInt()
                val gz = floor(wz * invCell).toInt()
                var near = false
                outer@ for (oz in -1..1) {
                    for (oy in -1..1) {
                        for (ox in -1..1) {
                            if (occ.contains(packCell(gx + ox, gy + oy, gz + oz))) {
                                near = true
                                break@outer
                            }
                        }
                    }
                }
                if (near) {
                    keptPts[kept * 3] = pts[i * 3]
                    keptPts[kept * 3 + 1] = pts[i * 3 + 1]
                    keptPts[kept * 3 + 2] = pts[i * 3 + 2]
                    kept++
                }
            }
            if (kept > 0 && kept.toDouble() / n.toDouble() >= minFrameInlierFrac) {
                keptTotal += kept
                out += lf.copy(pointsCamM = if (kept == n) keptPts else keptPts.copyOf(kept * 3))
            }
        }
        val minRequired = max(1, totalPts / 20)
        return if (keptTotal < minRequired) laserFrames to false else out to true
    }

    /** Scores how strongly an RGB pixel looks contaminated by a red/green laser stripe or white core. */
    fun laserGlareScore(rgb: Int): Int {
        val r = (rgb shr 16) and 0xFF
        val g = (rgb shr 8) and 0xFF
        val b = rgb and 0xFF
        val redEx = r - max(g, b)
        val greenEx = g - max(r, b)
        val chroma = max(0, max(redEx, greenEx) - 45)
        val whiteCore = if (r >= 246 && g >= 246 && b >= 246) 120 else 0
        return chroma + whiteCore
    }

    /** Picks the cleanest (lowest laser glare) RGB pixel across candidate views observing the 3D point. */
    fun pickCleanestRgb(candidates: IntArray): Int {
        if (candidates.isEmpty()) return 0xD8D8D8
        var bestRgb = candidates[0]
        var bestScore = laserGlareScore(bestRgb)
        for (i in 1 until candidates.size) {
            val rgb = candidates[i]
            val score = laserGlareScore(rgb)
            if (score < bestScore) {
                bestScore = score
                bestRgb = rgb
                if (bestScore == 0) break
            }
        }
        return bestRgb
    }

    /**
     * Streams a trained Cross3DGS binary little-endian 3DGS PLY and extracts metric,
     * U2Net-masked, camera-oriented surface surfels ready for TSDF integration.
     */
    fun readCross3dgsSurfels(
        splatPly: File,
        poses: Map<String, CameraPose>,
        intr: Intrinsics,
        laserScale: Double,
        maskViews: List<MaskView>,
        voxelM: Float,
        maxSurfels: Int = 1_500_000,
    ): DenseCloud? {
        if (!splatPly.isFile || splatPly.length() < 64L) return null
        val shC0 = 0.28209479f
        val headBuf = ByteArray(min(splatPly.length().toInt(), 16384))
        FileInputStream(splatPly).use { fis ->
            var got = 0
            while (got < headBuf.size) {
                val r = fis.read(headBuf, got, headBuf.size - got)
                if (r <= 0) break
                got += r
            }
        }
        val endToken = "end_header\n".toByteArray(Charsets.US_ASCII)
        val headerEnd = indexOfBytes(headBuf, endToken)
        if (headerEnd < 0) return null
        val header = String(headBuf, 0, headerEnd, Charsets.US_ASCII)
        val lines = header.lineSequence().map { it.trim() }.filter { it.isNotEmpty() }.toList()
        if (lines.firstOrNull() != "ply" || lines.none { it == "format binary_little_endian 1.0" }) return null
        val vertexCount = lines.firstOrNull { it.startsWith("element vertex ") }
            ?.removePrefix("element vertex ")?.trim()?.toIntOrNull() ?: return null
        if (vertexCount <= 0) return null

        val propOffsets = HashMap<String, Int>()
        var stride = 0
        var inVertex = false
        for (line in lines) {
            if (line.startsWith("element ")) {
                inVertex = line.startsWith("element vertex ")
                continue
            }
            if (!inVertex || !line.startsWith("property ")) continue
            val parts = line.split(Regex("\\s+"))
            if (parts.size < 3 || parts[1] == "list") return null
            val size = when (parts[1]) {
                "float", "float32", "int", "int32", "uint", "uint32" -> 4
                "uchar", "uint8", "char", "int8" -> 1
                "double", "float64" -> 8
                "short", "ushort", "int16", "uint16" -> 2
                else -> return null
            }
            propOffsets[parts[2]] = stride
            stride += size
        }
        val ox = propOffsets["x"] ?: return null
        val oy = propOffsets["y"] ?: return null
        val oz = propOffsets["z"] ?: return null
        val os0 = propOffsets["scale_0"] ?: return null
        val os1 = propOffsets["scale_1"] ?: return null
        val os2 = propOffsets["scale_2"] ?: return null
        val or0 = propOffsets["rot_0"] ?: return null
        val or1 = propOffsets["rot_1"] ?: return null
        val or2 = propOffsets["rot_2"] ?: return null
        val or3 = propOffsets["rot_3"] ?: return null
        val oOpac = propOffsets["opacity"] ?: return null
        val odc0 = propOffsets["f_dc_0"]
        val odc1 = propOffsets["f_dc_1"]
        val odc2 = propOffsets["f_dc_2"]
        if (stride < 44) return null

        val payloadStart = (headerEnd + endToken.size).toLong()
        if (payloadStart + vertexCount.toLong() * stride.toLong() > splatPly.length()) return null

        fun sigmoid(logit: Float): Float =
            if (!logit.isFinite()) 0f else (1.0 / (1.0 + exp(-logit.coerceIn(-12f, 12f).toDouble()))).toFloat()

        fun safeExp(logS: Float): Float =
            if (!logS.isFinite()) 0f else exp(logS.coerceIn(-12f, 4f).toDouble()).toFloat()

        // Pass 1: strided sample for adaptive opacity cutoff & robust metric bounding box.
        val sampleStep = max(1, vertexCount / 16_384)
        val sampleOps = ArrayList<Float>(4096)
        val sxList = ArrayList<Float>(4096)
        val syList = ArrayList<Float>(4096)
        val szList = ArrayList<Float>(4096)
        var sampledTotal = 0
        val rowBytes = ByteArray(stride)
        val rowBb = ByteBuffer.wrap(rowBytes).order(ByteOrder.LITTLE_ENDIAN)
        RandomAccessFile(splatPly, "r").use { raf ->
            var idx = 0
            while (idx < vertexCount) {
                raf.seek(payloadStart + idx.toLong() * stride.toLong())
                if (raf.read(rowBytes) != stride) break
                sampledTotal++
                val op = sigmoid(rowBb.getFloat(oOpac))
                if (op > 0.05f) {
                    val x = (rowBb.getFloat(ox).toDouble() * laserScale).toFloat()
                    val y = (rowBb.getFloat(oy).toDouble() * laserScale).toFloat()
                    val z = (rowBb.getFloat(oz).toDouble() * laserScale).toFloat()
                    if (x.isFinite() && y.isFinite() && z.isFinite()) {
                        sampleOps.add(op)
                        if (op >= 0.35f) {
                            sxList.add(x); syList.add(y); szList.add(z)
                        }
                    }
                }
                idx += sampleStep
            }
        }
        if (sampleOps.isEmpty() || sxList.size < 4) return null
        sampleOps.sort()
        // Stricter opacity floor (0.45..0.78) so semi-transparent wispy floaters stay out of the mesh.
        val minOpacity = sampleOps[(sampleOps.size * 0.40).toInt().coerceIn(0, sampleOps.lastIndex)]
            .coerceIn(0.45f, 0.78f)
        val opaqueSampled = sampleOps.count { it >= minOpacity }
        val estOpaqueCount = ((opaqueSampled.toDouble() / max(1, sampledTotal)) * vertexCount)
            .toLong().coerceAtLeast(1L)

        sxList.sort(); syList.sort(); szList.sort()
        val lo = (sxList.size * 0.02).toInt()
        val hi = min(sxList.size - 1, (sxList.size * 0.98).toInt())
        val spanM = max(sxList[hi] - sxList[lo], max(syList[hi] - syList[lo], szList[hi] - szList[lo]))
            .toDouble().coerceIn(0.05, 10.0)
        val pad = (spanM * 0.15).toFloat()
        val minX = sxList[lo] - pad; val maxX = sxList[hi] + pad
        val minY = syList[lo] - pad; val maxY = syList[hi] + pad
        val minZ = szList[lo] - pad; val maxZ = szList[hi] + pad
        val maxAllowedScaleM = min(0.05, spanM * 0.10).coerceAtLeast(voxelM * 8.0)

        val allPoses = poses.values.toList()
        val camStep = max(1, allPoses.size / 24)
        val camPoses = ArrayList<CameraPose>(24)
        val camCentres = ArrayList<DoubleArray>(24)
        var ci = 0
        while (ci < allPoses.size) {
            val mp = allPoses[ci].scaled(laserScale)
            camPoses.add(mp); camCentres.add(mp.centre())
            ci += camStep
        }

        // Filter opacity BEFORE capping maxBase so transparent floaters never consume stride budget.
        val maxBase = max(1, maxSurfels / 3)
        val baseStep = max(1, ((estOpaqueCount + maxBase - 1L) / maxBase).toInt())
        val cap = maxSurfels.coerceAtLeast(1024)
        val xyzNxyz = FloatArray(cap * 6)
        val rgb = ByteArray(cap * 3)
        var kept = 0
        var opaqueSeen = 0
        var unmaskedEligible = 0

        fun emit(px: Float, py: Float, pz: Float, nx: Float, ny: Float, nz: Float, r: Byte, g: Byte, b: Byte) {
            if (kept >= cap) return
            val fo = kept * 6; val co = kept * 3
            xyzNxyz[fo] = px; xyzNxyz[fo + 1] = py; xyzNxyz[fo + 2] = pz
            xyzNxyz[fo + 3] = nx; xyzNxyz[fo + 4] = ny; xyzNxyz[fo + 5] = nz
            rgb[co] = r; rgb[co + 1] = g; rgb[co + 2] = b
            kept++
        }

        val chunkRows = max(1, 65536 / stride)
        val chunkBuf = ByteArray(chunkRows * stride)
        val chunkBb = ByteBuffer.wrap(chunkBuf).order(ByteOrder.LITTLE_ENDIAN)

        FileInputStream(splatPly).use { fis ->
            var toSkip = payloadStart
            while (toSkip > 0L) {
                val skipped = fis.skip(toSkip)
                if (skipped <= 0L) break
                toSkip -= skipped
            }
            var idx = 0
            while (idx < vertexCount && kept < cap) {
                val rowsWant = min(chunkRows, vertexCount - idx)
                val bytesWant = rowsWant * stride
                var got = 0
                while (got < bytesWant) {
                    val r = fis.read(chunkBuf, got, bytesWant - got)
                    if (r <= 0) break
                    got += r
                }
                val rowsRead = got / stride
                if (rowsRead <= 0) break

                val maskUv = DoubleArray(2)
                for (rIdx in 0 until rowsRead) {
                    if (kept >= cap) break
                    val base = rIdx * stride
                    val op = sigmoid(chunkBb.getFloat(base + oOpac))
                    if (op < minOpacity) continue

                    val wx = (chunkBb.getFloat(base + ox).toDouble() * laserScale).toFloat()
                    val wy = (chunkBb.getFloat(base + oy).toDouble() * laserScale).toFloat()
                    val wz = (chunkBb.getFloat(base + oz).toDouble() * laserScale).toFloat()
                    if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
                    if (wx < minX || wx > maxX || wy < minY || wy > maxY || wz < minZ || wz > maxZ) continue

                    val s0m = safeExp(chunkBb.getFloat(base + os0)).toDouble() * laserScale
                    val s1m = safeExp(chunkBb.getFloat(base + os1)).toDouble() * laserScale
                    val s2m = safeExp(chunkBb.getFloat(base + os2)).toDouble() * laserScale
                    val maxSM = max(s0m, max(s1m, s2m))
                    if (!maxSM.isFinite() || maxSM < 1e-5 || maxSM > maxAllowedScaleM) continue

                    val opaqueIdx = opaqueSeen++
                    if (opaqueIdx % baseStep != 0) continue

                    unmaskedEligible++
                    if (maskViews.isNotEmpty() &&
                        !isPointInMaskForeground(wx.toDouble(), wy.toDouble(), wz.toDouble(), maskViews, intr, maskUv)
                    ) continue

                    val rw = chunkBb.getFloat(base + or0).toDouble()
                    val rx = chunkBb.getFloat(base + or1).toDouble()
                    val ry = chunkBb.getFloat(base + or2).toDouble()
                    val rz = chunkBb.getFloat(base + or3).toDouble()
                    val qn = sqrt(rw * rw + rx * rx + ry * ry + rz * rz)
                    if (!qn.isFinite() || qn < 1e-6) continue
                    val rm = quatToMat(doubleArrayOf(rw / qn, rx / qn, ry / qn, rz / qn))

                    var nx: Double; var ny: Double; var nz: Double
                    val ux: Double; val uy: Double; val uz: Double; val su: Double
                    val vx: Double; val vy: Double; val vz: Double; val sv: Double
                    if (s0m <= s1m && s0m <= s2m) {
                        nx = rm[0]; ny = rm[3]; nz = rm[6]
                        ux = rm[1]; uy = rm[4]; uz = rm[7]; su = s1m
                        vx = rm[2]; vy = rm[5]; vz = rm[8]; sv = s2m
                    } else if (s1m <= s0m && s1m <= s2m) {
                        nx = rm[1]; ny = rm[4]; nz = rm[7]
                        ux = rm[0]; uy = rm[3]; uz = rm[6]; su = s0m
                        vx = rm[2]; vy = rm[5]; vz = rm[8]; sv = s2m
                    } else {
                        nx = rm[2]; ny = rm[5]; nz = rm[8]
                        ux = rm[0]; uy = rm[3]; uz = rm[6]; su = s0m
                        vx = rm[1]; vy = rm[4]; vz = rm[7]; sv = s1m
                    }
                    val nl = sqrt(nx * nx + ny * ny + nz * nz)
                    if (nl < 1e-6) continue
                    nx /= nl; ny /= nl; nz /= nl

                    if (camCentres.isNotEmpty()) {
                        var sumVx = 0.0; var sumVy = 0.0; var sumVz = 0.0
                        var seen = 0; var bestD2 = Double.POSITIVE_INFINITY; var nearIdx = 0
                        val pxD = wx.toDouble(); val pyD = wy.toDouble(); val pzD = wz.toDouble()
                        for (k in camCentres.indices) {
                            val c = camCentres[k]
                            val dx = c[0] - pxD; val dy = c[1] - pyD; val dz = c[2] - pzD
                            val d2 = dx * dx + dy * dy + dz * dz
                            if (d2 < bestD2) { bestD2 = d2; nearIdx = k }
                            val cp = camPoses[k]
                            val cz = cp.r[6] * pxD + cp.r[7] * pyD + cp.r[8] * pzD + cp.t[2]
                            if (cz > 0.02) {
                                val cx = cp.r[0] * pxD + cp.r[1] * pyD + cp.r[2] * pzD + cp.t[0]
                                val cy = cp.r[3] * pxD + cp.r[4] * pyD + cp.r[5] * pzD + cp.t[1]
                                val u = intr.fx * cx / cz + intr.cx
                                val v = intr.fy * cy / cz + intr.cy
                                if (u >= 0.0 && u < intr.width && v >= 0.0 && v < intr.height && d2 > 1e-8) {
                                    val invD = 1.0 / sqrt(d2)
                                    sumVx += dx * invD; sumVy += dy * invD; sumVz += dz * invD
                                    seen++
                                }
                            }
                        }
                        if (seen == 0) {
                            val c = camCentres[nearIdx]
                            sumVx = c[0] - pxD; sumVy = c[1] - pyD; sumVz = c[2] - pzD
                        }
                        if (nx * sumVx + ny * sumVy + nz * sumVz < 0.0) {
                            nx = -nx; ny = -ny; nz = -nz
                        }
                    }

                    val rB = (odc0?.let { ((0.5f + shC0 * chunkBb.getFloat(base + it)).coerceIn(0f, 1f) * 255f).roundToInt() } ?: 200).toByte()
                    val gB = (odc1?.let { ((0.5f + shC0 * chunkBb.getFloat(base + it)).coerceIn(0f, 1f) * 255f).roundToInt() } ?: 200).toByte()
                    val bB = (odc2?.let { ((0.5f + shC0 * chunkBb.getFloat(base + it)).coerceIn(0f, 1f) * 255f).roundToInt() } ?: 200).toByte()

                    val nxf = nx.toFloat(); val nyf = ny.toFloat(); val nzf = nz.toFloat()
                    emit(wx, wy, wz, nxf, nyf, nzf, rB, gB, bB)

                    if (max(su, sv) > voxelM * 1.2 && kept + 4 <= cap) {
                        val maxStep = voxelM * 3.5
                        val ru = min(su * 0.65, maxStep).toFloat()
                        val rv = min(sv * 0.65, maxStep).toFloat()
                        if (ru > voxelM * 0.4f) {
                            val dux = (ux * ru).toFloat(); val duy = (uy * ru).toFloat(); val duz = (uz * ru).toFloat()
                            emit(wx + dux, wy + duy, wz + duz, nxf, nyf, nzf, rB, gB, bB)
                            emit(wx - dux, wy - duy, wz - duz, nxf, nyf, nzf, rB, gB, bB)
                        }
                        if (rv > voxelM * 0.4f) {
                            val dvx = (vx * rv).toFloat(); val dvy = (vy * rv).toFloat(); val dvz = (vz * rv).toFloat()
                            emit(wx + dvx, wy + dvy, wz + dvz, nxf, nyf, nzf, rB, gB, bB)
                            emit(wx - dvx, wy - dvy, wz - dvz, nxf, nyf, nzf, rB, gB, bB)
                        }
                    }
                }
                idx += rowsRead
            }
        }

        if (maskViews.isNotEmpty() && unmaskedEligible >= 50 && kept < max(50, unmaskedEligible / 20)) {
            return readCross3dgsSurfels(splatPly, poses, intr, laserScale, emptyList(), voxelM, maxSurfels)
        }
        if (kept == 0) return null
        return DenseCloud(xyzNxyz.copyOf(kept * 6), rgb.copyOf(kept * 3), kept, hasNormals = true)
    }

    // =========================================================================
    // Stage 1: BA-Anchored Laser Frame Loader
    // =========================================================================

    private data class ResolvedFramePose(
        val pose: CameraPose,
        val keyframeFile: File,
        val keyframePose: CameraPose,
        val vioAnchored: Boolean,
        val isExactKeyframe: Boolean,
        val colorSources: List<ColorSource>,
    )

    private fun parseMetricBoardPose(row: JSONObject): CameraPose? {
        val bp = parsePose16String(row.optString("board_pose16", ""), 1.0) ?: return null
        val tn = sqrt(bp.t[0] * bp.t[0] + bp.t[1] * bp.t[1] + bp.t[2] * bp.t[2])
        return if (tn <= 10.0) bp else null
    }

    /** Estimates global BA-from-VIO Sim(3) alignment across Pass-1 keyframes in [scan]. */
    fun estimateGlobalBaFromVioForScan(
        scan: Scan,
        colmapPoses: Map<String, CameraPose>,
        scale: Double = 1.0,
        fixedScale: Double? = null,
    ): BaFromVioAlignment? {
        val hybrid = File(scan.dir, "hybrid/hybrid.json")
        if (!hybrid.isFile) return null
        val doc = runCatching { JSONObject(hybrid.readText()) }.getOrNull() ?: return null
        val images = doc.optJSONArray("images") ?: return null
        val frames = doc.optJSONArray("laser_frames") ?: images

        var hasAnyVio = false
        var laserMetricBoard = 0
        var laserExplicitVio = 0
        for (k in 0 until images.length()) {
            val row = images.optJSONObject(k) ?: continue
            if (parsePose16String(row.optString("vio_pose16", ""), 1.0) != null || parseMetricBoardPose(row) != null) {
                hasAnyVio = true; break
            }
        }
        for (k in 0 until frames.length()) {
            val row = frames.optJSONObject(k) ?: continue
            if (parsePose16String(row.optString("vio_pose16", ""), 1.0) != null) {
                laserExplicitVio++; hasAnyVio = true
            } else if (parseMetricBoardPose(row) != null) {
                laserMetricBoard++; hasAnyVio = true
            }
        }
        if (!hasAnyVio) return null
        val preferMetricBoardOnKeyframes = laserMetricBoard > laserExplicitVio

        val baList = ArrayList<CameraPose>()
        val vioList = ArrayList<CameraPose>()
        for (k in 0 until images.length()) {
            val row = images.optJSONObject(k) ?: continue
            val name = row.optString("file", "")
            val pose = colmapPoses[name] ?: continue
            val vio = if (preferMetricBoardOnKeyframes) {
                parseMetricBoardPose(row) ?: parsePose16String(row.optString("vio_pose16", ""), 1.0)
            } else {
                parsePose16String(row.optString("vio_pose16", ""), 1.0) ?: parseMetricBoardPose(row)
            } ?: continue
            baList.add(pose.scaled(scale))
            vioList.add(vio)
        }
        return fitGlobalBaFromVio(baList, vioList, fixedScale)
    }

    /** Public typed wrapper used by [fuse], [LaserInit], and unit tests. */
    fun loadBaLaserFramesTyped(
        scan: Scan,
        colmapPoses: Map<String, CameraPose>,
        scale: Double = 1.0,
        vioToPoseScale: Double = 1.0,
    ): List<LaserFrame> {
        val hybrid = File(scan.dir, "hybrid/hybrid.json")
        if (!hybrid.isFile) return emptyList()
        val doc = runCatching { JSONObject(hybrid.readText()) }.getOrNull() ?: return emptyList()
        val images = doc.optJSONArray("images") ?: return emptyList()
        val frames = doc.optJSONArray("laser_frames") ?: images

        var hasAnyVio = false
        var laserMetricBoard = 0
        var laserExplicitVio = 0
        for (k in 0 until images.length()) {
            val row = images.optJSONObject(k) ?: continue
            if (parsePose16String(row.optString("vio_pose16", ""), 1.0) != null || parseMetricBoardPose(row) != null) {
                hasAnyVio = true; break
            }
        }
        for (k in 0 until frames.length()) {
            val row = frames.optJSONObject(k) ?: continue
            if (parsePose16String(row.optString("vio_pose16", ""), 1.0) != null) {
                laserExplicitVio++; hasAnyVio = true
            } else if (parseMetricBoardPose(row) != null) {
                laserMetricBoard++; hasAnyVio = true
            }
        }
        val preferMetricBoardOnKeyframes = hasAnyVio && laserMetricBoard > laserExplicitVio

        fun parseKfLocal(row: JSONObject): CameraPose? = if (hasAnyVio) {
            if (preferMetricBoardOnKeyframes) {
                parseMetricBoardPose(row) ?: parsePose16String(row.optString("vio_pose16", ""), 1.0)
            } else {
                parsePose16String(row.optString("vio_pose16", ""), 1.0) ?: parseMetricBoardPose(row)
            }
        } else {
            parsePose16String(row.optString("board_pose16", ""), 0.001)
        }

        fun parseLaserLocal(row: JSONObject): CameraPose? = if (hasAnyVio) {
            parsePose16String(row.optString("vio_pose16", ""), 1.0) ?: parseMetricBoardPose(row)
        } else {
            parsePose16String(row.optString("board_pose16", ""), 0.001)
        }

        data class KeyPose(
            val frame: Int,
            val ts: Long,
            val file: File,
            val pose: CameraPose,
            val vioPose: CameraPose?,
            val centre: DoubleArray,
        )
        val keyPoses = ArrayList<KeyPose>()
        for (k in 0 until images.length()) {
            val row = images.optJSONObject(k) ?: continue
            val name = row.optString("file", "")
            val pose = colmapPoses[name] ?: continue
            val rawFrame = row.optInt("frame", -1)
            // Unified Pre-Scan photos captured before frames.csv starts carry frame=-1; assign a
            // distinct negative index so they still anchor globalAlign and provide HD RGB color!
            val frame = if (rawFrame >= 0) rawFrame else (k - images.length())
            val ts = row.optLong("sensor_timestamp_ns", 0L)
            val scaled = pose.scaled(scale)
            keyPoses += KeyPose(frame, ts, File(scan.imagesDir, name), scaled, parseKfLocal(row), scaled.centre())
        }
        if (keyPoses.isEmpty()) return emptyList()
        keyPoses.sortBy { it.frame }
        val byFrame = keyPoses.associateBy { it.frame }

        val pairedBa = ArrayList<CameraPose>(keyPoses.size)
        val pairedVio = ArrayList<CameraPose>(keyPoses.size)
        for (kp in keyPoses) {
            val vp = kp.vioPose ?: continue
            pairedBa.add(kp.pose); pairedVio.add(vp)
        }
        val fixedScaleOverride = if (abs(vioToPoseScale - 1.0) > 1e-6) vioToPoseScale else null
        var globalAlign = fitGlobalBaFromVio(pairedBa, pairedVio, fixedScaleOverride)
        // When poses come directly from our metric BA/VIO hybrid manifest (pairedBa == pairedVio),
        // fall back to exact identity Sim(3) even if fewer than 3 photos were captured.
        if (globalAlign == null && pairedBa.isNotEmpty() && pairedBa.size == pairedVio.size) {
            var identical = true
            for (i in pairedBa.indices) {
                if (dist3(pairedBa[i].centre(), pairedVio[i].centre()) > 1e-4 ||
                    rotationAngleDeg(pairedBa[i].r, pairedVio[i].r) > 0.05
                ) {
                    identical = false; break
                }
            }
            if (identical) {
                globalAlign = BaFromVioAlignment(
                    scale = 1.0,
                    rAlign = doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                    tAlign = doubleArrayOf(0.0, 0.0, 0.0),
                    medianPosErrM = 0.0,
                    medianRotErrDeg = 0.0,
                    pairCount = pairedBa.size,
                    scaleRelIqr = 0.0,
                )
            }
        }

        var p1Cx = 0.0; var p1Cy = 0.0; var p1Cz = 0.0
        for (kp in keyPoses) {
            p1Cx += kp.centre[0]; p1Cy += kp.centre[1]; p1Cz += kp.centre[2]
        }
        p1Cx /= keyPoses.size; p1Cy /= keyPoses.size; p1Cz /= keyPoses.size
        val pass1Centre = doubleArrayOf(p1Cx, p1Cy, p1Cz)
        var pass1Radius = 0.0
        for (kp in keyPoses) {
            val d = dist3(kp.centre, pass1Centre)
            if (d > pass1Radius) pass1Radius = d
        }

        val effectiveVioScale = fixedScaleOverride ?: globalAlign?.scale ?: if (keyPoses.size >= 4) {
            val ratios = ArrayList<Double>(keyPoses.size)
            for (k in 1 until keyPoses.size) {
                val va = keyPoses[k - 1].vioPose ?: continue
                val vb = keyPoses[k].vioPose ?: continue
                val dVio = dist3(va.centre(), vb.centre())
                val dBa = dist3(keyPoses[k - 1].centre, keyPoses[k].centre)
                if (dVio > 0.02 && dBa > 0.02) {
                    val r = dBa / dVio
                    if (r in 0.5..2.0) ratios.add(r)
                }
            }
            if (ratios.size >= 3) {
                ratios.sort()
                ratios[ratios.size / 2]
            } else vioToPoseScale
        } else vioToPoseScale

        val primaryColorKps = keyPoses.filter { !it.file.name.contains("_c1.") && !it.file.name.contains("_c2.") }
            .ifEmpty { keyPoses }

        fun pickColorSources(nearIdx: Int, frame: Int): List<ColorSource> {
            val out = ArrayList<ColorSource>(3)
            val seen = HashSet<Int>(3)
            fun add(idx: Int) {
                if (idx in keyPoses.indices && seen.add(idx)) {
                    val kp = keyPoses[idx]
                    out.add(ColorSource(kp.file, kp.pose))
                }
            }
            if (keyPoses.size >= 2 && abs(keyPoses[nearIdx].frame - frame) <= 1) {
                add(nearIdx + 1); add(nearIdx - 1); add(nearIdx)
            } else {
                add(nearIdx); add(nearIdx + 1); add(nearIdx - 1)
            }
            return out
        }

        fun pickSpatialColorSources(pose: CameraPose): List<ColorSource> {
            val c = pose.centre()
            val vx = pose.r[6]; val vy = pose.r[7]; val vz = pose.r[8]
            val kColor = 5
            val bestIdx = IntArray(kColor) { -1 }
            val bestScore = DoubleArray(kColor) { Double.POSITIVE_INFINITY }
            for (idx in primaryColorKps.indices) {
                val kp = primaryColorKps[idx]
                val dot = vx * kp.pose.r[6] + vy * kp.pose.r[7] + vz * kp.pose.r[8]
                val dist = dist3(c, kp.centre)
                val score = if (dot >= 0.20) {
                    dist - 0.15 * effectiveVioScale * dot
                } else {
                    1e6 + dist - dot
                }
                for (slot in 0 until kColor) {
                    if (score < bestScore[slot]) {
                        for (shift in (kColor - 1) downTo slot + 1) {
                            bestScore[shift] = bestScore[shift - 1]
                            bestIdx[shift] = bestIdx[shift - 1]
                        }
                        bestScore[slot] = score
                        bestIdx[slot] = idx
                        break
                    }
                }
            }
            val out = ArrayList<ColorSource>(kColor)
            for (slot in 0 until kColor) {
                val idx = bestIdx[slot]
                if (idx >= 0) {
                    val kp = primaryColorKps[idx]
                    out.add(ColorSource(kp.file, kp.pose))
                }
            }
            return out.ifEmpty { pickColorSources(keyPoses.lastIndex, keyPoses.last().frame) }
        }

        fun resolveViaGlobalAlign(frameVio: CameraPose): ResolvedFramePose? {
            val align = globalAlign ?: return null
            val mapped = align.apply(frameVio)
            val maxOrbit = max(2.5 * effectiveVioScale, pass1Radius * 2.5 + 1.0 * effectiveVioScale)
            if (dist3(mapped.centre(), pass1Centre) > maxOrbit) return null
            val sources = pickSpatialColorSources(mapped)
            val primary = sources.first()
            return ResolvedFramePose(mapped, primary.file, primary.pose, true, false, sources)
        }

        fun resolve(frame: Int, ts: Long, frameVio: CameraPose?): ResolvedFramePose? {
            if (frame < 0) return null
            var lo = 0; var hi = keyPoses.size - 1
            while (lo < hi) {
                val mid = (lo + hi) / 2
                if (keyPoses[mid].frame < frame) lo = mid + 1 else hi = mid
            }
            byFrame[frame]?.let { exact ->
                val sources = pickColorSources(lo, frame)
                val primary = sources.first()
                return ResolvedFramePose(exact.pose, primary.file, primary.pose, false, true, sources)
            }
            fun extrapolateEdge(edge: KeyPose, nearIdx: Int): ResolvedFramePose? {
                if (frameVio != null && edge.vioPose != null) {
                    val step = dist3(edge.vioPose.centre(), frameVio.centre()) * effectiveVioScale
                    val rot = rotationAngleDeg(edge.vioPose.r, frameVio.r)
                    if (step < 0.35 * effectiveVioScale && rot < 40.0) {
                        val prop = propagateFromAnchor(edge.pose, edge.vioPose, frameVio, effectiveVioScale)
                        val sources = if (abs(frame - edge.frame) > 30) {
                            pickSpatialColorSources(prop)
                        } else {
                            pickColorSources(nearIdx, frame)
                        }
                        val primary = sources.first()
                        return ResolvedFramePose(prop, primary.file, primary.pose, true, abs(frame - edge.frame) <= 1, sources)
                    }
                }
                if (abs(frame - edge.frame) <= 2) {
                    val sources = pickColorSources(nearIdx, frame)
                    val primary = sources.first()
                    return ResolvedFramePose(edge.pose, primary.file, primary.pose, false, abs(frame - edge.frame) <= 1, sources)
                }
                return null
            }

            val right = keyPoses[lo]
            if (lo == 0) {
                if (frameVio != null && globalAlign != null) return resolveViaGlobalAlign(frameVio)
                return if (abs(right.frame - frame) <= 90) extrapolateEdge(right, 0) else null
            }
            val left = keyPoses[lo - 1]
            if (frame > right.frame) {
                if (frameVio != null && globalAlign != null) return resolveViaGlobalAlign(frameVio)
                return if (frame - right.frame <= 90) extrapolateEdge(right, lo) else null
            }
            val spanFrames = right.frame - left.frame
            if (spanFrames <= 0 || spanFrames > 300) {
                if (frameVio != null && globalAlign != null) return resolveViaGlobalAlign(frameVio)
                val nearIdx = if (abs(frame - left.frame) <= abs(right.frame - frame)) lo - 1 else lo
                return if (min(abs(frame - left.frame), abs(right.frame - frame)) <= 90) {
                    extrapolateEdge(keyPoses[nearIdx], nearIdx)
                } else null
            }
            val alpha = if (ts > 0L && left.ts > 0L && right.ts > left.ts) {
                (ts - left.ts).toDouble() / (right.ts - left.ts).toDouble()
            } else {
                (frame - left.frame).toDouble() / spanFrames.toDouble()
            }
            val nearIdx = if (alpha < 0.5) lo - 1 else lo
            val sources = pickColorSources(nearIdx, frame)
            val primary = sources.first()
            val isNearKf = abs(frame - left.frame) <= 1 || abs(right.frame - frame) <= 1

            if (frameVio != null && left.vioPose != null && right.vioPose != null) {
                val anchored = interpolatePoseVioAnchored(
                    left.pose, right.pose, left.vioPose, right.vioPose, frameVio, alpha, effectiveVioScale,
                )
                if (anchored != null) {
                    return ResolvedFramePose(anchored, primary.file, primary.pose, true, isNearKf, sources)
                }
            }
            val rotSpanDeg = rotationAngleDeg(left.pose.r, right.pose.r)
            val posSpan = dist3(left.pose.centre(), right.pose.centre())
            if (spanFrames > 15 || rotSpanDeg > 15.0 || posSpan > 0.25 * effectiveVioScale) {
                return if (frameVio != null && globalAlign != null) resolveViaGlobalAlign(frameVio) else null
            }
            val interp = interpolatePose(left.pose, right.pose, alpha)
            return ResolvedFramePose(interp, primary.file, primary.pose, false, isNearKf, sources)
        }

        val result = ArrayList<LaserFrame>()
        for (k in 0 until frames.length()) {
            val row = frames.optJSONObject(k) ?: continue
            val rel = row.optString("laser", "")
            if (rel.isEmpty()) continue
            val laserFile = File(scan.dir, rel)
            if (!laserFile.isFile || laserFile.length() < 12L) continue
            val frame = row.optInt("frame", -1)
            val ts = row.optLong("sensor_timestamp_ns", 0L)
            val resolved = resolve(frame, ts, parseLaserLocal(row)) ?: continue
            val focusD = row.optDouble("focus_d", Double.NaN)

            val raw = laserFile.readBytes()
            val n = raw.size / 12
            if (n <= 0) continue
            val bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            val ptsM = FloatArray(n * 3)
            var kept = 0
            for (i in 0 until n) {
                val x = bb.getFloat(i * 12) * 0.001f
                val y = bb.getFloat(i * 12 + 4) * 0.001f
                val z = bb.getFloat(i * 12 + 8) * 0.001f
                if (x.isFinite() && y.isFinite() && z.isFinite() && z > 0.04f && z < 4.0f) {
                    ptsM[kept * 3] = x; ptsM[kept * 3 + 1] = y; ptsM[kept * 3 + 2] = z
                    kept++
                }
            }
            if (kept > 0) {
                result += LaserFrame(
                    frame = frame,
                    timestampNs = ts,
                    pose = resolved.pose,
                    pointsCamM = if (kept == n) ptsM else ptsM.copyOf(kept * 3),
                    keyframeFile = resolved.keyframeFile,
                    keyframePose = resolved.keyframePose,
                    vioAnchored = resolved.vioAnchored,
                    colorSources = resolved.colorSources,
                    isExactKeyframe = resolved.isExactKeyframe,
                    focusDiopters = focusD,
                )
            }
        }
        return result
    }

    // =========================================================================
    // Main Entry Point: Full Metrology Fusion Pipeline
    // =========================================================================

    fun fuse(
        scan: Scan,
        splatsDir: File,
        preferredVoxelMm: Float = 0.5f,
        splatPly: File? = null,
        generateStl: Boolean = true,
        allowExistingSplatFallback: Boolean = true,
        useMasks: Boolean = false,
        poissonMaxDepth: Int = 11,
        poissonTrimLevel: Float = 0.55f,
        poissonSamplesPerNode: Float = 1.35f,
        poissonPointWeight: Float = 5.0f,
        poissonDegree: Int = 2,
        poissonBoundary: Int = NativePoissonMesher.BOUNDARY_NEUMANN,
        poissonScale: Float = 1.15f,
        poissonHoleFillRatio: Float = 0.001f,
        poissonIslandRatio: Float = 0.005f,
        onProgress: (Float, String) -> Unit = { _, _ -> },
    ): Result {
        onProgress(0.04f, "Loading bundle-adjusted poses…")
        val poses = readColmapPoses(File(scan.dir, "sparse/0/images.txt"), onlyCameraId = 1)
            ?: error("Scan has not been reconstructed yet (missing sparse/0/images.txt)")
        val intr = readPrimaryIntrinsics(scan)
            ?: error("Missing camera intrinsics for scan")

        onProgress(0.10f, "Reading dense MVS point cloud…")
        val rawDense = readParallaxPly(scan.dense, maxPoints = 3_000_000)
            ?: readParallaxPly(scan.sparse, maxPoints = 3_000_000)
            ?: error("Missing dense.ply and sparse.ply")

        onProgress(0.16f, "Resolving metric BA scale & Pass-2 alignment…")
        val unscaledLaser = loadBaLaserFramesTyped(scan, poses, scale = 1.0)
        val scaleRes = resolveMetricScale(scan, poses, unscaledLaser, rawDense, intr)
        val laserScale = scaleRes.scale

        val scaledDense = if (abs(laserScale - 1.0) > 1e-4) {
            val s = laserScale.toFloat()
            val arr = rawDense.xyzNxyz.copyOf()
            for (i in 0 until rawDense.count) {
                arr[i * 6] *= s; arr[i * 6 + 1] *= s; arr[i * 6 + 2] *= s
            }
            rawDense.copy(xyzNxyz = arr)
        } else rawDense

        val maskViews = if (useMasks) {
            onProgress(0.24f, "Applying foreground masks to MVS…")
            loadMaskViews(scan, poses, laserScale, maxViews = 16)
        } else {
            onProgress(0.24f, "Orienting MVS cloud & preserving 100% laser sweeps…")
            emptyList()
        }
        val (filteredDenseRaw, denseMasked) = if (maskViews.isNotEmpty()) {
            filterByMasks(scan, scaledDense, poses, intr, laserScale, maskViews)
        } else scaledDense to false
        val filteredDense = ensureOrientedNormals(filteredDenseRaw, poses, laserScale)
        val scaledLaser = if (unscaledLaser.isNotEmpty()) {
            if (abs(laserScale - 1.0) > 1e-4) loadBaLaserFramesTyped(scan, poses, laserScale) else unscaledLaser
        } else emptyList()
        // Never discard calibrated laser points with 2D U2Net masks: laser is our metric authority.
        val maskedLaser = scaledLaser
        val maskFiltered = denseMasked

        val exports = File(scan.dir, "exports").apply { mkdirs() }
        val spanM = robustSpanMetres(filteredDense, emptyList())
        val voxelMm = max(preferredVoxelMm, (spanM * 1000.0 / 1536.0).toFloat()).coerceIn(0.15f, 6.0f)
        val voxelM = voxelMm * 0.001f
        val maxDepthM = max(4.0, spanM * 3.0)

        // Check whether EasyScanner's offline HTP FP16 Global BA + 2-Stage Cross-Sweep Laser P2Pl
        // already globally locked the Pass-2 laser trajectory to sub-millimetre self-consistency.
        val (hasGlobalBa, hasLaserP2Pl) = runCatching {
            val repFile = File(scan.dir, "vio_loop_report.json")
            if (repFile.isFile) {
                val obj = JSONObject(repFile.readText())
                obj.optBoolean("used_global_6dof_ba", false) to obj.optBoolean("used_laser_p2pl", false)
            } else false to false
        }.getOrDefault(false to false)

        val resolvedSplat = splatPly?.takeIf { it.isFile && it.length() > 0L }
            ?: if (allowExistingSplatFallback) {
                File(exports, "splat.ply").takeIf { it.isFile && it.length() > 0L }
            } else null
        val splatSurfels = if (resolvedSplat != null) {
            onProgress(0.32f, "Sampling Cross3DGS surface surfels…")
            readCross3dgsSurfels(resolvedSplat, poses, intr, laserScale, maskViews, voxelM)
        } else null

        onProgress(0.40f, if (hasLaserP2Pl) "Aligning P2Pl-locked laser sweeps with BA shell…" else "Self-calibrating laser plane against BA shell…")
        val surface = SurfaceIndex.fromClouds(filteredDense, splatSurfels, cellM = 0.006, maxPoints = 1_500_000)
        val objectBounds = computePaddedObjectBounds(filteredDense, splatSurfels, padM = 0.060)

        // Never warp a calibrated P2Pl-locked laser plane onto noisy MVS dense.ply!
        val planeCal = if (!hasLaserP2Pl && maskedLaser.isNotEmpty() && !surface.isEmpty()) {
            calibrateLaserPlaneAgainstSurface(maskedLaser, surface)
        } else {
            LaserPlaneCalibration(doubleArrayOf(1.0, 0.0, 0.0), 0.0, 0.0, Double.NaN, false, 0.0, 1.0, 0.0, 0.0, 0)
        }
        val planeCalFrames = applyLaserPlaneCalibration(maskedLaser, planeCal)

        // Allow only a gentle rigid Pass-1<->Pass-2 alignment check when P2Pl already locked Pass-2 sweeps.
        val extCal = if (planeCalFrames.isNotEmpty() && !surface.isEmpty()) {
            val rawExt = refineLaserExtrinsics(planeCalFrames, surface)
            if (hasLaserP2Pl && (rawExt.rotDeg > 1.2 || rawExt.transMm > 5.0)) {
                ExtrinsicCorrection(
                    doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                    doubleArrayOf(0.0, 0.0, 0.0), false, 0.0, 0.0, rawExt.beforeMedianMm, rawExt.beforeMedianMm,
                )
            } else rawExt
        } else {
            ExtrinsicCorrection(
                doubleArrayOf(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
                doubleArrayOf(0.0, 0.0, 0.0), false, 0.0, 0.0, 0.0, 0.0,
            )
        }
        val calibratedLaser = applyExtrinsicToFrames(planeCalFrames, extCal)

        // When 2-Stage Cross-Sweep Laser P2Pl already aligned every sweep continuously to ~0.2 mm,
        // NEVER break trajectory continuity with disconnected 15-frame ICP windows against noisy dense.ply!
        onProgress(0.50f, if (hasLaserP2Pl) "Preserving continuous P2Pl laser trajectory…" else "Snapping laser sweeps & gap windows onto BA shell…")
        val icpSummary = if (!hasLaserP2Pl && calibratedLaser.isNotEmpty() && !surface.isEmpty()) {
            refineLaserSweepsIcp(
                frames = calibratedLaser,
                surface = surface,
                windowSize = 15,
                maxCorrDistM = 0.018,
                maxTransM = 0.025,
                maxRotDeg = 4.0,
                maxPostMedianMm = 3.5,
                minInlierFrac = 0.15,
                allowGapWindows = true,
                minAnchorPoints = 20,
                objectBounds = objectBounds,
            )
        } else {
            IcpSummary(calibratedLaser, calibratedLaser.size, 0, 0.0, 0.0)
        }
        val icpFrames = icpSummary.frames

        // Stage 4: Gap-preserving per-point gating + glare-free Pass-1 HD RGB + oriented laser normals.
        var laserRefinedPly: File? = null
        val worldLaserXyz = ArrayList<Float>()
        val worldLaserCamC = ArrayList<Float>()
        val worldLaserFallbackN = ArrayList<Float>()
        val worldLaserRgb = ArrayList<Byte>()
        val worldLaserW = ArrayList<Float>()
        val cleanFrames = ArrayList<LaserFrame>(icpFrames.size)
        val cleanRgbs = ArrayList<ByteArray>(icpFrames.size)
        val cleanWeights = ArrayList<FloatArray>(icpFrames.size)
        var gapFillPoints = 0

        if (icpFrames.isNotEmpty()) {
            onProgress(0.58f, "Gating, gap-filling & coloring ${icpFrames.size} laser sweeps…")
            val maxCachedBitmaps = 6
            val bitmaps = object : LinkedHashMap<String, Bitmap?>(maxCachedBitmaps + 2, 0.75f, true) {
                override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Bitmap?>?): Boolean {
                    if (size > maxCachedBitmaps) {
                        eldest?.value?.recycle()
                        return true
                    }
                    return false
                }
            }
            fun loadRgb565(file: File): Bitmap? {
                val path = file.path
                if (bitmaps.containsKey(path)) return bitmaps[path]
                val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.RGB_565 }
                val decoded = runCatching { BitmapFactory.decodeFile(path, opts) }.getOrNull()
                bitmaps[path] = decoded
                return decoded
            }

            val rgbScratch = IntArray(3)
            val uvScratch = DoubleArray(2)
            val useSurfaceGate = !surface.isEmpty()
            for (lf in icpFrames) {
                val r = lf.pose.r; val t = lf.pose.t
                val camC = lf.pose.centre()
                val sources = lf.colorSources.ifEmpty {
                    val f = lf.keyframeFile; val p = lf.keyframePose
                    if (f != null && p != null) listOf(ColorSource(f, p)) else emptyList()
                }
                val loadedSources = sources.mapNotNull { src ->
                    val b = if (src.file.isFile) loadRgb565(src.file) else null
                    if (b != null) src.pose to b else null
                }
                val pts = lf.pointsCamM
                val n = pts.size / 3
                val keptCam = FloatArray(pts.size)
                val keptRgb = ByteArray(n * 3)
                val keptW = FloatArray(n)
                var kept = 0

                for (i in 0 until n) {
                    val px = pts[i * 3].toDouble(); val py = pts[i * 3 + 1].toDouble(); val pz = pts[i * 3 + 2].toDouble()
                    val dx = px - t[0]; val dy = py - t[1]; val dz = pz - t[2]
                    val wx = r[0] * dx + r[3] * dy + r[6] * dz
                    val wy = r[1] * dx + r[4] * dy + r[7] * dz
                    val wz = r[2] * dx + r[5] * dy + r[8] * dz
                    if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue

                    var incidenceWeight = 1.0f
                    var fbNx = 0f; var fbNy = 0f; var fbNz = 0f
                    if (useSurfaceGate) {
                        // Laser is ground-truth metric authority: NEVER let noisy MVS distance,
                        // grazing MVS normals, or MVS bounding-box limits veto a calibrated laser
                        // point. Query MVS strictly read-only for an optional fallback normal hint
                        // and to count laser points that fill MVS holes.
                        val hit = surface.findNearest(wx, wy, wz, 0.012)
                        if (hit != null) {
                            if (abs(hit.signedP2p) <= 0.015) {
                                val vx = camC[0] - wx; val vy = camC[1] - wy; val vz = camC[2] - wz
                                val vl = sqrt(vx * vx + vy * vy + vz * vz).coerceAtLeast(1e-6)
                                val cosInc = abs((vx * hit.nx + vy * hit.ny + vz * hit.nz) / vl)
                                incidenceWeight = cosInc.toFloat().coerceIn(0.55f, 1.0f)
                                fbNx = hit.nx.toFloat(); fbNy = hit.ny.toFloat(); fbNz = hit.nz.toFloat()
                            }
                        } else {
                            gapFillPoints++
                        }
                    }

                    var sampledCount = 0
                    for ((kp, bmp) in loadedSources) {
                        val kr = kp.r; val kt = kp.t
                        val cz = kr[6] * wx + kr[7] * wy + kr[8] * wz + kt[2]
                        if (cz <= 0.02) continue
                        val cx = kr[0] * wx + kr[1] * wy + kr[2] * wz + kt[0]
                        val cy = kr[3] * wx + kr[4] * wy + kr[5] * wz + kt[1]
                        if (!projectDistorted(cx, cy, cz, intr, uvScratch, minZ = 0.02)) continue
                        val u = (uvScratch[0] * bmp.width / max(1, intr.width)).roundToInt()
                        val v = (uvScratch[1] * bmp.height / max(1, intr.height)).roundToInt()
                        if (u in 0 until bmp.width && v in 0 until bmp.height) {
                            rgbScratch[sampledCount++] = bmp.getPixel(u, v)
                            if (sampledCount == rgbScratch.size) break
                        }
                    }
                    val rgbInt = if (sampledCount > 0) {
                        pickCleanestRgb(if (sampledCount == rgbScratch.size) rgbScratch else rgbScratch.copyOf(sampledCount))
                    } else 0xB8B8B8
                    val rb = ((rgbInt shr 16) and 0xFF).toByte()
                    val gb = ((rgbInt shr 8) and 0xFF).toByte()
                    val bb = (rgbInt and 0xFF).toByte()

                    keptCam[kept * 3] = pts[i * 3]
                    keptCam[kept * 3 + 1] = pts[i * 3 + 1]
                    keptCam[kept * 3 + 2] = pts[i * 3 + 2]
                    keptRgb[kept * 3] = rb; keptRgb[kept * 3 + 1] = gb; keptRgb[kept * 3 + 2] = bb
                    keptW[kept] = incidenceWeight
                    kept++

                    worldLaserXyz.add(wx.toFloat()); worldLaserXyz.add(wy.toFloat()); worldLaserXyz.add(wz.toFloat())
                    worldLaserCamC.add(camC[0].toFloat()); worldLaserCamC.add(camC[1].toFloat()); worldLaserCamC.add(camC[2].toFloat())
                    worldLaserFallbackN.add(fbNx); worldLaserFallbackN.add(fbNy); worldLaserFallbackN.add(fbNz)
                    worldLaserRgb.add(rb); worldLaserRgb.add(gb); worldLaserRgb.add(bb)
                    // Keep laser authority strictly above Dense MVS (2.5f) while preserving continuous incidence weight.
                    worldLaserW.add((3.0f + incidenceWeight * 2.5f).coerceIn(3.0f, 5.5f))
                }
                if (kept > 0) {
                    cleanFrames.add(lf.copy(pointsCamM = if (kept == n) keptCam else keptCam.copyOf(kept * 3)))
                    cleanRgbs.add(if (kept == n) keptRgb else keptRgb.copyOf(kept * 3))
                    cleanWeights.add(if (kept == n) keptW else keptW.copyOf(kept))
                }
            }
            for (b in bitmaps.values) b?.recycle()
            bitmaps.clear()
        }

        val worldLaserNxyz = if (worldLaserXyz.isNotEmpty()) {
            onProgress(0.64f, "Orienting ${worldLaserXyz.size / 3} laser normals…")
            estimateOrientedLaserNormals(worldLaserXyz, worldLaserCamC, worldLaserFallbackN)
        } else FloatArray(0)

        if (worldLaserXyz.isNotEmpty()) {
            val outLaser = File(exports, "laser-ba-refined.ply")
            writeOrientedCloudPly(outLaser, worldLaserXyz, worldLaserNxyz, worldLaserRgb, toMm = true)
            laserRefinedPly = outLaser
        }

        val laserSplat = laserRefinedPly?.let { ply ->
            val dst = File(splatsDir.apply { mkdirs() }, "laser-ba-${scan.name}.splat")
            if (runCatching { SplatExporter.convert(ply, dst, voxelMm = 0f) > 0 }.getOrDefault(false)) dst else null
        }

        val laserPtCount = worldLaserXyz.size / 3
        val useLaserPrimaryGapFill = laserPtCount >= 64
        val mvsStatsOut: GapFillFilterResult
        val mvsCloudOut: DenseCloud
        val splatCloudOut: DenseCloud?
        if (useLaserPrimaryGapFill) {
            onProgress(0.67f, "Filtering & anchoring MVS/splat to laser gaps…")
            val laserGrid = buildLaserRefGrid(worldLaserXyz, worldLaserNxyz)
            mvsStatsOut = filterAndAnchorGapFillCloud(filteredDense, laserGrid, voxelM = voxelM.toDouble())
            mvsCloudOut = mvsStatsOut.cloud
            splatCloudOut = splatSurfels?.let { filterAndAnchorGapFillCloud(it, laserGrid, voxelM = voxelM.toDouble()).cloud }
        } else {
            mvsStatsOut = GapFillFilterResult(filteredDense, filteredDense.count, 0, 0, 0.0)
            mvsCloudOut = filteredDense
            splatCloudOut = splatSurfels
        }
        val mvsAuthorityWeight = if (useLaserPrimaryGapFill) 1.0f else 2.5f
        val splatAuthorityWeight = if (useLaserPrimaryGapFill) 0.55f else 1.0f

        onProgress(0.70f, "Writing editable oriented fused cloud (.ply)…")
        val cloudPly = File(exports, "fused-cloud.ply")
        writeFusedOrientedCloudPly(
            cloudPly, worldLaserXyz, worldLaserNxyz, worldLaserRgb, worldLaserW,
            mvsCloudOut, splatCloudOut, toMm = true,
            mvsWeight = mvsAuthorityWeight,
            splatWeight = splatAuthorityWeight,
        )
        val editableCloudPly = File(splatsDir.apply { mkdirs() }, "fused-${scan.name}.ply")
        runCatching { cloudPly.copyTo(editableCloudPly, overwrite = true) }
        val previewSplat = File(splatsDir, "fused-${scan.name}.splat")
        val splatOk = runCatching { SplatExporter.convert(cloudPly, previewSplat, voxelMm = 0f) > 0 }.getOrDefault(false)

        val stlFile = File(exports, "fused-mesh.stl")
        val meshPlyFile = File(exports, "fused-mesh.ply")
        var triangles = 0
        var finalCellMm = voxelMm
        if (generateStl && NativePoissonMesher.available) {
            val laserN = laserPtCount
            val mvsN = if (mvsCloudOut.count > 0 && mvsCloudOut.hasNormals) mvsCloudOut.count else 0
            val splatN = splatCloudOut?.count ?: 0
            val totalN = laserN + mvsN + splatN
            if (totalN >= 12) {
                val maxDepth = poissonMaxDepth.coerceIn(5, 12)
                val depth = NativePoissonMesher.depthForVoxel(
                    spanM = spanM.toFloat(),
                    targetVoxelM = voxelM,
                    minDepth = min(6, maxDepth),
                    maxDepth = maxDepth,
                    scale = poissonScale,
                )
                finalCellMm = NativePoissonMesher.effectiveCellMm(spanM.toFloat(), depth, poissonScale)
                onProgress(
                    0.76f,
                    "Packing $totalN weighted points (Laser 4.5 / MVS-gap %.1f / Splat %.2f)…".format(
                        Locale.US, mvsAuthorityWeight, splatAuthorityWeight,
                    ),
                )
                val packed = FloatArray(totalN * 6)
                val rgb = ByteArray(totalN * 3)
                val weights = FloatArray(totalN)
                var dst = 0
                // Pass 1: P2Pl-locked, incidence-weighted, HD-colored laser sweeps (base weight = 3.0..5.5).
                for (i in 0 until laserN) {
                    val i3 = i * 3; val d6 = dst * 6; val d3 = dst * 3
                    packed[d6] = worldLaserXyz[i3]; packed[d6 + 1] = worldLaserXyz[i3 + 1]; packed[d6 + 2] = worldLaserXyz[i3 + 2]
                    packed[d6 + 3] = worldLaserNxyz[i3]; packed[d6 + 4] = worldLaserNxyz[i3 + 1]; packed[d6 + 5] = worldLaserNxyz[i3 + 2]
                    rgb[d3] = worldLaserRgb[i3]; rgb[d3 + 1] = worldLaserRgb[i3 + 1]; rgb[d3 + 2] = worldLaserRgb[i3 + 2]
                    weights[dst] = if (i < worldLaserW.size) worldLaserW[i] else 4.5f
                    dst++
                }
                // Pass 2: Gap-fill-only, boundary-anchored Dense MVS (never overwrites laser surfaces).
                if (mvsN > 0) {
                    System.arraycopy(mvsCloudOut.xyzNxyz, 0, packed, dst * 6, mvsN * 6)
                    System.arraycopy(mvsCloudOut.rgb, 0, rgb, dst * 3, mvsN * 3)
                    java.util.Arrays.fill(weights, dst, dst + mvsN, mvsAuthorityWeight)
                    dst += mvsN
                }
                // Pass 3: Gap-fill-only Cross3DGS opaque surfels.
                if (splatN > 0 && splatCloudOut != null) {
                    System.arraycopy(splatCloudOut.xyzNxyz, 0, packed, dst * 6, splatN * 6)
                    System.arraycopy(splatCloudOut.rgb, 0, rgb, dst * 3, splatN * 3)
                    java.util.Arrays.fill(weights, dst, dst + splatN, splatAuthorityWeight)
                    dst += splatN
                }
                onProgress(0.84f, "Screened Poisson reconstruction + density trimming (depth $depth)…")
                val stats = FloatArray(5)
                val extraParams = NativePoissonMesher.packExtraParams(
                    scale = poissonScale,
                    holeFillRatio = poissonHoleFillRatio,
                    degree = poissonDegree,
                    boundaryType = poissonBoundary,
                )
                val stlTris = NativePoissonMesher.nativeReconstructOriented(
                    xyzNxyz = packed,
                    rgb = rgb,
                    weights = weights,
                    count = dst,
                    depth = depth,
                    samplesPerNode = poissonSamplesPerNode.coerceIn(1f, 40f),
                    pointWeight = poissonPointWeight.coerceIn(0f, 16f),
                    trimLevel = poissonTrimLevel.coerceIn(0f, 1f),
                    islandAreaRatio = poissonIslandRatio.coerceIn(0f, 0.15f),
                    outStlPath = stlFile.absolutePath,
                    outPlyPath = meshPlyFile.absolutePath,
                    toMillimetres = true,
                    extraParams = extraParams,
                    outStats5 = stats,
                )
                triangles = max(0, stlTris)
            }
        }

        onProgress(1.0f, if (generateStl) "Fusion complete" else "Editable fused cloud ready")
        val splatPtCount = splatCloudOut?.count ?: 0
        val vioAnchoredCount = cleanFrames.count { it.vioAnchored }
        runCatching {
            Log.i(
                TAG,
                "fused scan=${scan.name} laserPts=$laserPtCount (gapFill=$gapFillPoints) " +
                    "mvsGapPts=${mvsCloudOut.count}/${filteredDense.count}(drop=${mvsStatsOut.droppedOverlap},anchor=${mvsStatsOut.boundaryAnchored},snap=%.2fmm) " +
                    "splatPts=$splatPtCount planeCal=${planeCal.applied}(%.2f->%.2fmm) " +
                    "icp=${icpSummary.acceptedFrames}/${icpSummary.acceptedFrames + icpSummary.rejectedFrames} " +
                    "p2p=%.2f->%.2fmm scale=%.4f(${scaleRes.source}) voxel=%.2fmm tris=$triangles masked=$maskFiltered"
                        .format(
                            mvsStatsOut.meanSnapMm,
                            planeCal.beforeMedianMm, planeCal.afterMedianMm,
                            icpSummary.preMedianMm, icpSummary.postMedianMm,
                            laserScale, voxelMm,
                        ),
            )
        }
        return Result(
            stlFile = stlFile,
            meshPlyFile = meshPlyFile.takeIf { it.isFile && it.length() > 0L },
            cloudPlyFile = cloudPly,
            laserRefinedPlyFile = laserRefinedPly,
            previewSplatFile = previewSplat.takeIf { splatOk && it.isFile },
            laserSplatFile = laserSplat,
            triangles = triangles,
            laserPoints = laserPtCount,
            mvsPoints = mvsCloudOut.count,
            laserScale = laserScale,
            voxelMm = finalCellMm,
            maskFiltered = maskFiltered,
            vioAnchoredFrames = vioAnchoredCount,
            splatPoints = splatPtCount,
            preIcpMedianMm = icpSummary.preMedianMm.toFloat(),
            postIcpMedianMm = icpSummary.postMedianMm.toFloat(),
            icpAcceptedFrames = icpSummary.acceptedFrames,
            icpRejectedFrames = icpSummary.rejectedFrames,
            gapFillPoints = gapFillPoints,
            editableCloudPlyFile = editableCloudPly.takeIf { it.isFile && it.length() > 0L },
            scaleSource = scaleRes.source,
            planeCalApplied = planeCal.applied,
            planeCalBeforeMm = planeCal.beforeMedianMm.toFloat(),
            planeCalAfterMm = planeCal.afterMedianMm.toFloat(),
        )
    }

    /**
     * Reads metric camera poses directly from `hybrid/hybrid.json -> images[]` (written from the
     * Post-Scan HTP FP16 Global BA + Laser P2Pl session) so [paintLaserOnly] can paint 100% of
     * calibrated laser points from the Pre-Scan HD RGB photos without running SfM or CasDiffMVS.
     */
    fun readHybridDirectPoses(scan: Scan): Map<String, CameraPose> {
        val hybrid = File(scan.dir, "hybrid/hybrid.json")
        if (!hybrid.isFile) return emptyMap()
        val doc = runCatching { JSONObject(hybrid.readText()) }.getOrNull() ?: return emptyMap()
        val images = doc.optJSONArray("images") ?: return emptyMap()
        val out = LinkedHashMap<String, CameraPose>(images.length())
        for (k in 0 until images.length()) {
            val row = images.optJSONObject(k) ?: continue
            val name = row.optString("file", "")
            if (name.isEmpty()) continue
            val pose = parsePose16String(row.optString("vio_pose16", ""), 1.0)
                ?: parseMetricBoardPose(row)
                ?: parsePose16String(row.optString("board_pose16", ""), 0.001)
                ?: continue
            out[name] = pose
        }
        return out
    }

    /**
     * Mode 1 — **Painted Laser (Skip MVS)**:
     * Skips U2Net masking, SfM, and CasDiffMVS completely; preserves 100% of calibrated BA+P2Pl
     * laser points, paints every point with glare-free HD RGB from the nearest facing Pre-Scan
     * photos ([pickCleanestRgb]), orients laser normals, and exports an editable `.ply` + `.splat`
     * preview (ready for Edit / Crop and optional Build STL).
     */
    fun paintLaserOnly(
        scan: Scan,
        splatsDir: File,
        preferredVoxelMm: Float = 0.5f,
        generateStl: Boolean = false,
        poissonMaxDepth: Int = 11,
        poissonTrimLevel: Float = 0.55f,
        poissonSamplesPerNode: Float = 1.35f,
        poissonPointWeight: Float = 5.0f,
        poissonDegree: Int = 2,
        poissonBoundary: Int = NativePoissonMesher.BOUNDARY_NEUMANN,
        poissonScale: Float = 1.15f,
        poissonHoleFillRatio: Float = 0.001f,
        poissonIslandRatio: Float = 0.005f,
        onProgress: (Float, String) -> Unit = { _, _ -> },
    ): Result {
        onProgress(0.06f, "Loading BA-locked poses & Pre-Scan photos (skipping MVS)…")
        val intr = readPrimaryIntrinsics(scan)
            ?: error("Missing camera intrinsics for scan")

        val (hasGlobalBa, hasLaserP2Pl) = runCatching {
            val repFile = File(scan.dir, "vio_loop_report.json")
            if (repFile.isFile) {
                val obj = JSONObject(repFile.readText())
                obj.optBoolean("used_global_6dof_ba", false) to obj.optBoolean("used_laser_p2pl", false)
            } else false to false
        }.getOrDefault(false to false)

        val directPoses = readHybridDirectPoses(scan)
        val colmapPoses = readColmapPoses(File(scan.dir, "sparse/0/images.txt"), onlyCameraId = 1)
        val useDirectPoses = directPoses.isNotEmpty() && (hasGlobalBa || hasLaserP2Pl || colmapPoses.isNullOrEmpty())
        val poses = when {
            useDirectPoses -> directPoses
            !colmapPoses.isNullOrEmpty() -> colmapPoses
            directPoses.isNotEmpty() -> directPoses
            else -> error("No camera poses available (missing hybrid.json poses and sparse/0/images.txt)")
        }
        val scaleSource = if (useDirectPoses) {
            if (hasLaserP2Pl) "vio-ba-p2pl" else "vio-ba-direct"
        } else {
            "colmap-ba"
        }

        onProgress(0.18f, "Loading 100% of calibrated laser sweeps…")
        val laserFrames = loadBaLaserFramesTyped(scan, poses, scale = 1.0)
        if (laserFrames.isEmpty()) {
            error("No laser sweep frames found in ${scan.name}")
        }

        val worldLaserXyz = ArrayList<Float>()
        val worldLaserCamC = ArrayList<Float>()
        val worldLaserRgb = ArrayList<Byte>()
        val worldLaserW = ArrayList<Float>()

        onProgress(0.28f, "Painting ${laserFrames.size} laser sweeps from Pre-Scan HD photos…")
        val maxCachedBitmaps = 6
        val bitmaps = object : LinkedHashMap<String, Bitmap?>(maxCachedBitmaps + 2, 0.75f, true) {
            override fun removeEldestEntry(eldest: MutableMap.MutableEntry<String, Bitmap?>?): Boolean {
                if (size > maxCachedBitmaps) {
                    eldest?.value?.recycle()
                    return true
                }
                return false
            }
        }
        fun loadRgb565(file: File): Bitmap? {
            val path = file.path
            if (bitmaps.containsKey(path)) return bitmaps[path]
            val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.RGB_565 }
            val decoded = runCatching { BitmapFactory.decodeFile(path, opts) }.getOrNull()
            bitmaps[path] = decoded
            return decoded
        }

        val rgbScratch = IntArray(3)
        val uvScratch = DoubleArray(2)
        val totalFrames = laserFrames.size
        for (fIdx in laserFrames.indices) {
            if (fIdx % 30 == 0) {
                onProgress(0.28f + 0.34f * (fIdx.toFloat() / max(1, totalFrames)), "Painting sweep ${fIdx + 1}/$totalFrames…")
            }
            val lf = laserFrames[fIdx]
            val r = lf.pose.r; val t = lf.pose.t
            val camC = lf.pose.centre()
            val sources = lf.colorSources.ifEmpty {
                val f = lf.keyframeFile; val p = lf.keyframePose
                if (f != null && p != null) listOf(ColorSource(f, p)) else emptyList()
            }
            val loadedSources = sources.mapNotNull { src ->
                val b = if (src.file.isFile) loadRgb565(src.file) else null
                if (b != null) src.pose to b else null
            }
            val pts = lf.pointsCamM
            val n = pts.size / 3
            for (i in 0 until n) {
                val px = pts[i * 3].toDouble(); val py = pts[i * 3 + 1].toDouble(); val pz = pts[i * 3 + 2].toDouble()
                val dx = px - t[0]; val dy = py - t[1]; val dz = pz - t[2]
                val wx = r[0] * dx + r[3] * dy + r[6] * dz
                val wy = r[1] * dx + r[4] * dy + r[7] * dz
                val wz = r[2] * dx + r[5] * dy + r[8] * dz
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue

                var sampledCount = 0
                for ((kp, bmp) in loadedSources) {
                    val kr = kp.r; val kt = kp.t
                    val cz = kr[6] * wx + kr[7] * wy + kr[8] * wz + kt[2]
                    if (cz <= 0.02) continue
                    val cx = kr[0] * wx + kr[1] * wy + kr[2] * wz + kt[0]
                    val cy = kr[3] * wx + kr[4] * wy + kr[5] * wz + kt[1]
                    if (!projectDistorted(cx, cy, cz, intr, uvScratch, minZ = 0.02)) continue
                    val u = (uvScratch[0] * bmp.width / max(1, intr.width)).roundToInt()
                    val v = (uvScratch[1] * bmp.height / max(1, intr.height)).roundToInt()
                    if (u in 0 until bmp.width && v in 0 until bmp.height) {
                        rgbScratch[sampledCount++] = bmp.getPixel(u, v)
                        if (sampledCount == rgbScratch.size) break
                    }
                }
                val rgbInt = if (sampledCount > 0) {
                    pickCleanestRgb(if (sampledCount == rgbScratch.size) rgbScratch else rgbScratch.copyOf(sampledCount))
                } else 0xB8B8B8
                val rb = ((rgbInt shr 16) and 0xFF).toByte()
                val gb = ((rgbInt shr 8) and 0xFF).toByte()
                val bb = (rgbInt and 0xFF).toByte()

                worldLaserXyz.add(wx.toFloat()); worldLaserXyz.add(wy.toFloat()); worldLaserXyz.add(wz.toFloat())
                worldLaserCamC.add(camC[0].toFloat()); worldLaserCamC.add(camC[1].toFloat()); worldLaserCamC.add(camC[2].toFloat())
                worldLaserRgb.add(rb); worldLaserRgb.add(gb); worldLaserRgb.add(bb)
                worldLaserW.add(5.0f)
            }
        }
        for (b in bitmaps.values) b?.recycle()
        bitmaps.clear()

        val laserPtCount = worldLaserXyz.size / 3
        if (laserPtCount <= 0) error("No valid laser points found in ${scan.name}")

        onProgress(0.66f, "Orienting $laserPtCount painted laser normals…")
        val worldLaserNxyz = estimateOrientedLaserNormals(worldLaserXyz, worldLaserCamC, null)

        val exports = File(scan.dir, "exports").apply { mkdirs() }
        val emptyDense = DenseCloud(FloatArray(0), ByteArray(0), 0, true)
        val spanM = robustSpanMetres(emptyDense, worldLaserXyz)
        val voxelMm = max(preferredVoxelMm, (spanM * 1000.0 / 1536.0).toFloat()).coerceIn(0.15f, 6.0f)
        val voxelM = voxelMm * 0.001f

        val outLaser = File(exports, "laser-ba-refined.ply")
        writeOrientedCloudPly(outLaser, worldLaserXyz, worldLaserNxyz, worldLaserRgb, toMm = true)
        val laserSplat = File(splatsDir.apply { mkdirs() }, "laser-ba-${scan.name}.splat").let { dst ->
            if (runCatching { SplatExporter.convert(outLaser, dst, voxelMm = 0f) > 0 }.getOrDefault(false)) dst else null
        }

        onProgress(0.76f, "Writing editable painted laser cloud (.ply)…")
        val cloudPly = File(exports, "fused-cloud.ply")
        writeFusedOrientedCloudPly(
            cloudPly, worldLaserXyz, worldLaserNxyz, worldLaserRgb, worldLaserW,
            emptyDense, null, toMm = true,
        )
        val editableCloudPly = File(splatsDir, "fused-${scan.name}.ply")
        runCatching { cloudPly.copyTo(editableCloudPly, overwrite = true) }
        val previewSplat = File(splatsDir, "fused-${scan.name}.splat")
        val splatOk = runCatching { SplatExporter.convert(cloudPly, previewSplat, voxelMm = 0f) > 0 }.getOrDefault(false)

        val stlFile = File(exports, "fused-mesh.stl")
        val meshPlyFile = File(exports, "fused-mesh.ply")
        var triangles = 0
        var finalCellMm = voxelMm
        if (generateStl && NativePoissonMesher.available && laserPtCount >= 12) {
            val maxDepth = poissonMaxDepth.coerceIn(5, 12)
            val depth = NativePoissonMesher.depthForVoxel(
                spanM = spanM.toFloat(),
                targetVoxelM = voxelM,
                minDepth = min(6, maxDepth),
                maxDepth = maxDepth,
                scale = poissonScale,
            )
            finalCellMm = NativePoissonMesher.effectiveCellMm(spanM.toFloat(), depth, poissonScale)
            onProgress(0.84f, "Screened Poisson meshing $laserPtCount painted laser points (depth $depth)…")
            val packed = FloatArray(laserPtCount * 6)
            val rgb = ByteArray(laserPtCount * 3)
            val weights = FloatArray(laserPtCount) { 5.0f }
            for (i in 0 until laserPtCount) {
                val i3 = i * 3; val d6 = i * 6
                packed[d6] = worldLaserXyz[i3]; packed[d6 + 1] = worldLaserXyz[i3 + 1]; packed[d6 + 2] = worldLaserXyz[i3 + 2]
                packed[d6 + 3] = worldLaserNxyz[i3]; packed[d6 + 4] = worldLaserNxyz[i3 + 1]; packed[d6 + 5] = worldLaserNxyz[i3 + 2]
                rgb[i3] = worldLaserRgb[i3]; rgb[i3 + 1] = worldLaserRgb[i3 + 1]; rgb[i3 + 2] = worldLaserRgb[i3 + 2]
            }
            val stats = FloatArray(5)
            val extraParams = NativePoissonMesher.packExtraParams(
                scale = poissonScale,
                holeFillRatio = poissonHoleFillRatio,
                degree = poissonDegree,
                boundaryType = poissonBoundary,
            )
            triangles = max(
                0,
                NativePoissonMesher.nativeReconstructOriented(
                    xyzNxyz = packed,
                    rgb = rgb,
                    weights = weights,
                    count = laserPtCount,
                    depth = depth,
                    samplesPerNode = poissonSamplesPerNode.coerceIn(1f, 40f),
                    pointWeight = poissonPointWeight.coerceIn(0f, 16f),
                    trimLevel = poissonTrimLevel.coerceIn(0f, 1f),
                    islandAreaRatio = poissonIslandRatio.coerceIn(0f, 0.15f),
                    outStlPath = stlFile.absolutePath,
                    outPlyPath = meshPlyFile.absolutePath,
                    toMillimetres = true,
                    extraParams = extraParams,
                    outStats5 = stats,
                ),
            )
        }

        onProgress(1.0f, "Painted laser cloud ready ($laserPtCount pts)")
        val vioAnchoredCount = laserFrames.count { it.vioAnchored }
        runCatching {
            Log.i(
                TAG,
                "painted-laser scan=${scan.name} laserPts=$laserPtCount frames=${laserFrames.size} " +
                    "mvsPts=0 scale=1.0000($scaleSource) voxel=%.2fmm tris=$triangles".format(voxelMm),
            )
        }
        return Result(
            stlFile = stlFile,
            meshPlyFile = meshPlyFile.takeIf { it.isFile && it.length() > 0L },
            cloudPlyFile = cloudPly,
            laserRefinedPlyFile = outLaser,
            previewSplatFile = previewSplat.takeIf { splatOk && it.isFile },
            laserSplatFile = laserSplat,
            triangles = triangles,
            laserPoints = laserPtCount,
            mvsPoints = 0,
            laserScale = 1.0,
            voxelMm = finalCellMm,
            maskFiltered = false,
            vioAnchoredFrames = vioAnchoredCount,
            splatPoints = 0,
            gapFillPoints = 0,
            editableCloudPlyFile = editableCloudPly.takeIf { it.isFile && it.length() > 0L },
            scaleSource = scaleSource,
        )
    }

    /**
     * Meshes an editable Z-up binary `.ply` cloud (such as `fused-<scan>.ply` or a user-cropped
     * `fused-<scan>-cropped.ply` saved by SplatViewerActivity) directly into an exact-mm upright
     * binary `.stl` (and optional colored `.ply` mesh) using [NativePoissonMesher] (Screened
     * Poisson Surface Reconstruction + Kazhdan SurfaceTrimmer density trimming).
     */
    fun meshFromCloudPly(
        cloudPly: File,
        stlOut: File,
        meshPlyOut: File? = null,
        preferredVoxelMm: Float = 0.5f,
        poissonMaxDepth: Int = 11,
        poissonTrimLevel: Float = 0.55f,
        poissonSamplesPerNode: Float = 1.35f,
        poissonPointWeight: Float = 5.0f,
        poissonDegree: Int = 2,
        poissonBoundary: Int = NativePoissonMesher.BOUNDARY_NEUMANN,
        poissonScale: Float = 1.15f,
        poissonHoleFillRatio: Float = 0.001f,
        poissonIslandRatio: Float = 0.005f,
        onProgress: (Float, String) -> Unit = { _, _ -> },
    ): MeshResult {
        require(cloudPly.isFile && cloudPly.length() > 32L) { "Cloud PLY not found: ${cloudPly.name}" }
        require(NativePoissonMesher.available) { "Native Poisson mesher is unavailable" }

        onProgress(0.08f, "Reading ${cloudPly.name}…")
        val raw = readParallaxPly(cloudPly, maxPoints = 3_000_000)
            ?: error("Could not read binary PLY ${cloudPly.name}")
        require(raw.count >= 20) { "Cloud has too few points (${raw.count})" }

        val rawSpan = robustSpanRawUnits(raw)
        val unitScale = when (raw.units) {
            "mm", "millimeters", "millimetres" -> 0.001f
            "m", "meters", "metres" -> 1.0f
            else -> if (rawSpan > 15.0) 0.001f else 1.0f
        }
        val spanM = (rawSpan * unitScale).coerceIn(0.04, 5.0)

        onProgress(0.22f, "Preparing ${raw.count} oriented points…")
        val xyzNxyz = FloatArray(raw.count * 6)
        var validNormalCount = 0
        for (i in 0 until raw.count) {
            val fo = i * 6
            xyzNxyz[fo] = raw.xyzNxyz[fo] * unitScale
            xyzNxyz[fo + 1] = raw.xyzNxyz[fo + 1] * unitScale
            xyzNxyz[fo + 2] = raw.xyzNxyz[fo + 2] * unitScale
            val nx = raw.xyzNxyz[fo + 3]; val ny = raw.xyzNxyz[fo + 4]; val nz = raw.xyzNxyz[fo + 5]
            val nl = sqrt(nx * nx + ny * ny + nz * nz)
            if (raw.hasNormals && nl.isFinite() && nl > 1e-4f) {
                xyzNxyz[fo + 3] = nx / nl; xyzNxyz[fo + 4] = ny / nl; xyzNxyz[fo + 5] = nz / nl
                validNormalCount++
            }
        }
        if (validNormalCount * 20 < raw.count * 19) {
            onProgress(0.32f, "Estimating outward surface normals…")
            var cx = 0.0; var cy = 0.0; var cz = 0.0
            for (i in 0 until raw.count) {
                cx += xyzNxyz[i * 6]; cy += xyzNxyz[i * 6 + 1]; cz += xyzNxyz[i * 6 + 2]
            }
            cx /= raw.count; cy /= raw.count; cz /= raw.count
            val xyzList = ArrayList<Float>(raw.count * 3)
            val outwardRef = ArrayList<Float>(raw.count * 3)
            for (i in 0 until raw.count) {
                val x = xyzNxyz[i * 6]; val y = xyzNxyz[i * 6 + 1]; val z = xyzNxyz[i * 6 + 2]
                xyzList.add(x); xyzList.add(y); xyzList.add(z)
                outwardRef.add((x + (x - cx)).toFloat())
                outwardRef.add((y + (y - cy)).toFloat())
                outwardRef.add((z + (z - cz)).toFloat())
            }
            val est = estimateOrientedLaserNormals(xyzList, outwardRef, null)
            for (i in 0 until raw.count) {
                val fo = i * 6
                val nl = sqrt(xyzNxyz[fo + 3] * xyzNxyz[fo + 3] + xyzNxyz[fo + 4] * xyzNxyz[fo + 4] + xyzNxyz[fo + 5] * xyzNxyz[fo + 5])
                if (nl < 0.5f) {
                    xyzNxyz[fo + 3] = est[i * 3]; xyzNxyz[fo + 4] = est[i * 3 + 1]; xyzNxyz[fo + 5] = est[i * 3 + 2]
                }
            }
        }

        val targetVoxelMm = max(preferredVoxelMm, (spanM * 1000.0 / 1536.0).toFloat()).coerceIn(0.15f, 6.0f)
        val maxDepth = poissonMaxDepth.coerceIn(5, 12)
        val depth = NativePoissonMesher.depthForVoxel(
            spanM = spanM.toFloat(),
            targetVoxelM = targetVoxelMm * 0.001f,
            minDepth = min(6, maxDepth),
            maxDepth = maxDepth,
            scale = poissonScale,
        )
        val finalCellMm = NativePoissonMesher.effectiveCellMm(spanM.toFloat(), depth, poissonScale)
        stlOut.parentFile?.mkdirs()
        meshPlyOut?.parentFile?.mkdirs()

        var laserCount = 0
        var mvsCount = 0
        var splatCount = 0
        val wArr = raw.weights
        val useAuthorityWeights = wArr != null && wArr.size == raw.count && wArr.any { it > 0f }
        // Preserve continuous per-point incidence/authority weights (Laser >= 2.8f > MVS gap-fill 1.0f / 2.5f > Cross3DGS 0.55f).
        val poissonWeights: FloatArray? = if (useAuthorityWeights) {
            FloatArray(raw.count) { i ->
                val w = wArr[i]
                when {
                    w >= 2.8f -> { laserCount++; w.coerceIn(2.8f, 6.0f) }
                    w >= 0.8f -> { mvsCount++; w.coerceIn(0.8f, 2.75f) }
                    else -> { splatCount++; w.coerceIn(0.25f, 0.79f) }
                }
            }
        } else null

        val trimLabel = if (poissonTrimLevel <= 0.001f) "watertight" else "trim %.2f".format(Locale.US, poissonTrimLevel)
        onProgress(0.55f, "Screened Poisson (d=$depth, $trimLabel, ${raw.count} pts)…")
        val stats = FloatArray(5)
        val extraParams = NativePoissonMesher.packExtraParams(
            scale = poissonScale,
            holeFillRatio = poissonHoleFillRatio,
            degree = poissonDegree,
            boundaryType = poissonBoundary,
        )
        val triangles = max(
            0,
            NativePoissonMesher.nativeReconstructOriented(
                xyzNxyz = xyzNxyz,
                rgb = if (meshPlyOut != null) raw.rgb else null,
                weights = poissonWeights,
                count = raw.count,
                depth = depth,
                samplesPerNode = poissonSamplesPerNode.coerceIn(1f, 40f),
                pointWeight = poissonPointWeight.coerceIn(0f, 16f),
                trimLevel = poissonTrimLevel.coerceIn(0f, 1f),
                islandAreaRatio = poissonIslandRatio.coerceIn(0f, 0.15f),
                outStlPath = stlOut.absolutePath,
                outPlyPath = meshPlyOut?.absolutePath,
                toMillimetres = true,
                extraParams = extraParams,
                outStats5 = stats,
            ),
        )
        onProgress(1.0f, "STL mesh ready ($triangles triangles)")
        return MeshResult(
            stlFile = stlOut,
            meshPlyFile = meshPlyOut?.takeIf { it.isFile && it.length() > 0L },
            triangles = triangles,
            inputPoints = raw.count,
            voxelMm = finalCellMm,
            laserPoints = laserCount,
            mvsPoints = mvsCount,
            splatPoints = splatCount,
        )
    }

    /** Ensures every vertex in [cloud] has a finite unit outward normal (oriented toward nearest BA camera). */
    private fun ensureOrientedNormals(
        cloud: DenseCloud,
        poses: Map<String, CameraPose>,
        scale: Double,
    ): DenseCloud {
        if (cloud.count <= 0) return cloud
        if (cloud.hasNormals) {
            var good = 0
            val step = max(1, cloud.count / 2000)
            var i = 0; var checked = 0
            while (i < cloud.count) {
                val fo = i * 6
                val nx = cloud.xyzNxyz[fo + 3]; val ny = cloud.xyzNxyz[fo + 4]; val nz = cloud.xyzNxyz[fo + 5]
                if (nx * nx + ny * ny + nz * nz > 0.25f) good++
                checked++
                i += step
            }
            if (checked > 0 && good * 20 >= checked * 19) return cloud
        }
        val camCentres = poses.values.map { it.scaled(scale).centre() }
        val xyz = ArrayList<Float>(cloud.count * 3)
        val camRef = ArrayList<Float>(cloud.count * 3)
        var cxMean = 0.0; var cyMean = 0.0; var czMean = 0.0
        for (i in 0 until cloud.count) {
            cxMean += cloud.xyzNxyz[i * 6]; cyMean += cloud.xyzNxyz[i * 6 + 1]; czMean += cloud.xyzNxyz[i * 6 + 2]
        }
        cxMean /= cloud.count; cyMean /= cloud.count; czMean /= cloud.count
        for (i in 0 until cloud.count) {
            val px = cloud.xyzNxyz[i * 6]; val py = cloud.xyzNxyz[i * 6 + 1]; val pz = cloud.xyzNxyz[i * 6 + 2]
            xyz.add(px); xyz.add(py); xyz.add(pz)
            if (camCentres.isNotEmpty()) {
                var best = camCentres[0]; var bestD2 = Double.POSITIVE_INFINITY
                for (c in camCentres) {
                    val dx = c[0] - px; val dy = c[1] - py; val dz = c[2] - pz
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 < bestD2) { bestD2 = d2; best = c }
                }
                camRef.add(best[0].toFloat()); camRef.add(best[1].toFloat()); camRef.add(best[2].toFloat())
            } else {
                camRef.add((px + (px - cxMean)).toFloat())
                camRef.add((py + (py - cyMean)).toFloat())
                camRef.add((pz + (pz - czMean)).toFloat())
            }
        }
        val est = estimateOrientedLaserNormals(xyz, camRef, null)
        val outArr = cloud.xyzNxyz.copyOf()
        for (i in 0 until cloud.count) {
            val fo = i * 6
            outArr[fo + 3] = est[i * 3]; outArr[fo + 4] = est[i * 3 + 1]; outArr[fo + 5] = est[i * 3 + 2]
        }
        return cloud.copy(xyzNxyz = outArr, hasNormals = true)
    }

    private fun robustSpanRawUnits(cloud: DenseCloud): Double {
        if (cloud.count < 4) return 0.3
        val step = max(1, cloud.count / 5000)
        val xs = ArrayList<Float>(5000); val ys = ArrayList<Float>(5000); val zs = ArrayList<Float>(5000)
        var i = 0
        while (i < cloud.count) {
            xs.add(cloud.xyzNxyz[i * 6]); ys.add(cloud.xyzNxyz[i * 6 + 1]); zs.add(cloud.xyzNxyz[i * 6 + 2])
            i += step
        }
        if (xs.size < 4) return 0.3
        xs.sort(); ys.sort(); zs.sort()
        val lo = (xs.size * 0.05).toInt()
        val hi = min(xs.size - 1, (xs.size * 0.95).toInt())
        return max(xs[hi] - xs[lo], max(ys[hi] - ys[lo], zs[hi] - zs[lo])).toDouble()
    }

    // =========================================================================
    // Intrinsics, Span & Binary PLY Writers
    // =========================================================================

    fun readPrimaryIntrinsics(scan: Scan): Intrinsics? {
        val camTxt = File(scan.dir, "sparse/0/cameras.txt")
        var scanCamsCache: List<ScanCamera>? = null
        fun scanCams(): List<ScanCamera> =
            scanCamsCache ?: scan.load()?.cameras.orEmpty().also { scanCamsCache = it }
        if (camTxt.isFile) {
            var first: Intrinsics? = null
            camTxt.bufferedReader().useLines { lines ->
                for (line in lines) {
                    val s = line.trim()
                    if (s.isEmpty() || s.startsWith("#")) continue
                    val p = s.split(Regex("\\s+"))
                    if (p.size < 7) continue
                    val camId = p[0].toIntOrNull() ?: continue
                    val model = p[1]
                    val w = p[2].toIntOrNull() ?: continue
                    val h = p[3].toIntOrNull() ?: continue
                    val params = p.drop(4).mapNotNull { it.toDoubleOrNull() }
                    // COLMAP cameras.txt stores pixel-center cx+0.5, cy+0.5; OpenCV pixel origin is cx, cy.
                    val parsed: Intrinsics? = when (model) {
                        "FULL_OPENCV" -> if (params.size >= 9) {
                            Intrinsics(
                                w, h, params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                params[4], params[5], params[6], params[7], params[8], true,
                            )
                        } else null
                        "OPENCV" -> if (params.size >= 8) {
                            val fallbackK3 = scanCams().firstOrNull { it.index == camId - 1 }?.intr?.k3 ?: 0.0
                            Intrinsics(
                                w, h, params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                params[4], params[5], params[6], params[7], fallbackK3, true,
                            )
                        } else null
                        "PINHOLE" -> if (params.size >= 4) {
                            Intrinsics(
                                w, h, params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                0.0, 0.0, 0.0, 0.0, 0.0, true,
                            )
                        } else null
                        "SIMPLE_PINHOLE" -> if (params.size >= 3) {
                            Intrinsics(
                                w, h, params[0], params[0], params[1] - 0.5, params[2] - 0.5,
                                0.0, 0.0, 0.0, 0.0, 0.0, true,
                            )
                        } else null
                        "SIMPLE_RADIAL" -> if (params.size >= 4) {
                            Intrinsics(
                                w, h, params[0], params[0], params[1] - 0.5, params[2] - 0.5,
                                params[3], 0.0, 0.0, 0.0, 0.0, true,
                            )
                        } else null
                        "RADIAL" -> if (params.size >= 5) {
                            Intrinsics(
                                w, h, params[0], params[0], params[1] - 0.5, params[2] - 0.5,
                                params[3], params[4], 0.0, 0.0, 0.0, true,
                            )
                        } else null
                        else -> if (params.size >= 4) {
                            Intrinsics(
                                w, h, params[0], params[1], params[2] - 0.5, params[3] - 0.5,
                                0.0, 0.0, 0.0, 0.0, 0.0, true,
                            )
                        } else null
                    }
                    if (parsed != null) {
                        if (camId == 1) return parsed
                        if (first == null) first = parsed
                    }
                }
            }
            if (first != null) return first
        }
        val cams = scanCams()
        return cams.firstOrNull { it.index == 0 }?.intr ?: cams.firstOrNull()?.intr
    }

    internal fun robustSpanMetres(dense: DenseCloud, laserXyz: List<Float>): Double {
        val xs = ArrayList<Float>(); val ys = ArrayList<Float>(); val zs = ArrayList<Float>()
        if (laserXyz.size >= 30) {
            val step = max(1, (laserXyz.size / 3) / 5000)
            var i = 0
            while (i * 3 + 2 < laserXyz.size) {
                xs.add(laserXyz[i * 3]); ys.add(laserXyz[i * 3 + 1]); zs.add(laserXyz[i * 3 + 2])
                i += step
            }
        } else if (dense.count > 0) {
            val step = max(1, dense.count / 5000)
            var i = 0
            while (i < dense.count) {
                xs.add(dense.xyzNxyz[i * 6]); ys.add(dense.xyzNxyz[i * 6 + 1]); zs.add(dense.xyzNxyz[i * 6 + 2])
                i += step
            }
        }
        if (xs.size < 4) return 0.3
        xs.sort(); ys.sort(); zs.sort()
        val lo = (xs.size * 0.05).toInt()
        val hi = min(xs.size - 1, (xs.size * 0.95).toInt())
        return max(xs[hi] - xs[lo], max(ys[hi] - ys[lo], zs[hi] - zs[lo])).toDouble().coerceIn(0.05, 5.0)
    }

    /** Writes a 27-byte binary little-endian oriented colored PLY (`x,y,z,nx,ny,nz,red,green,blue`). */
    private fun writeOrientedCloudPly(
        out: File,
        xyz: List<Float>,
        nxyz: FloatArray,
        rgb: List<Byte>,
        toMm: Boolean,
    ) {
        val n = xyz.size / 3
        val s = if (toMm) 1000f else 1f
        val unitTag = if (toMm) "mm" else "m"
        val hdr = "ply\nformat binary_little_endian 1.0\n" +
            "comment units $unitTag\n" +
            "comment frame z_up\n" +
            "element vertex $n\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        FileOutputStream(out).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val chunk = ByteBuffer.allocate(min(max(1, n), 4096) * 27).order(ByteOrder.LITTLE_ENDIAN)
            for (i in 0 until n) {
                if (chunk.remaining() < 27) {
                    os.write(chunk.array(), 0, chunk.position()); chunk.clear()
                }
                val b = i * 3
                chunk.putFloat(xyz[b] * s); chunk.putFloat(xyz[b + 1] * s); chunk.putFloat(xyz[b + 2] * s)
                val nx = if (b + 2 < nxyz.size) nxyz[b] else 0f
                val ny = if (b + 2 < nxyz.size) nxyz[b + 1] else 0f
                val nz = if (b + 2 < nxyz.size) nxyz[b + 2] else 1f
                chunk.putFloat(nx); chunk.putFloat(ny); chunk.putFloat(nz)
                chunk.put(rgb[b]); chunk.put(rgb[b + 1]); chunk.put(rgb[b + 2])
            }
            if (chunk.position() > 0) os.write(chunk.array(), 0, chunk.position())
        }
    }

    /**
     * Writes the master editable fused cloud PLY with unit outward normals and per-vertex Triple-Authority
     * `property float weight` (`3.0–5.5f` laser, `1.0f` MVS gap-fill, `0.55f` splat gap-fill) for
     * lossless crop & STL meshing. Compatible with dynamic PLY parsers (`SplatExporter`, `SplatPlyCropper`, `readParallaxPly`).
     */
    private fun writeFusedOrientedCloudPly(
        out: File,
        laserXyz: List<Float>,
        laserNxyz: FloatArray,
        laserRgb: List<Byte>,
        laserWeights: List<Float>,
        dense: DenseCloud,
        splatSurfels: DenseCloud? = null,
        toMm: Boolean,
        mvsWeight: Float = 1.0f,
        splatWeight: Float = 0.55f,
    ) {
        val nLaser = laserXyz.size / 3
        val nSplat = splatSurfels?.count ?: 0
        val total = nLaser + dense.count + nSplat
        val s = if (toMm) 1000f else 1f
        val unitTag = if (toMm) "mm" else "m"
        val hdr = "ply\nformat binary_little_endian 1.0\n" +
            "comment units $unitTag\n" +
            "comment frame z_up\n" +
            "element vertex $total\n" +
            "property float x\nproperty float y\nproperty float z\n" +
            "property float nx\nproperty float ny\nproperty float nz\n" +
            "property uchar red\nproperty uchar green\nproperty uchar blue\n" +
            "property float weight\nend_header\n"
        val stride = 31
        FileOutputStream(out).use { os ->
            os.write(hdr.toByteArray(Charsets.US_ASCII))
            val chunk = ByteBuffer.allocate(4096 * stride).order(ByteOrder.LITTLE_ENDIAN)
            fun flushIfNeeded() {
                if (chunk.remaining() < stride) {
                    os.write(chunk.array(), 0, chunk.position()); chunk.clear()
                }
            }
            for (i in 0 until nLaser) {
                flushIfNeeded()
                val b = i * 3
                chunk.putFloat(laserXyz[b] * s); chunk.putFloat(laserXyz[b + 1] * s); chunk.putFloat(laserXyz[b + 2] * s)
                val nx = if (b + 2 < laserNxyz.size) laserNxyz[b] else 0f
                val ny = if (b + 2 < laserNxyz.size) laserNxyz[b + 1] else 0f
                val nz = if (b + 2 < laserNxyz.size) laserNxyz[b + 2] else 1f
                chunk.putFloat(nx); chunk.putFloat(ny); chunk.putFloat(nz)
                chunk.put(laserRgb[b]); chunk.put(laserRgb[b + 1]); chunk.put(laserRgb[b + 2])
                chunk.putFloat(if (i < laserWeights.size) laserWeights[i] else 4.5f)
            }
            for (i in 0 until dense.count) {
                flushIfNeeded()
                val fo = i * 6; val co = i * 3
                chunk.putFloat(dense.xyzNxyz[fo] * s); chunk.putFloat(dense.xyzNxyz[fo + 1] * s); chunk.putFloat(dense.xyzNxyz[fo + 2] * s)
                chunk.putFloat(dense.xyzNxyz[fo + 3]); chunk.putFloat(dense.xyzNxyz[fo + 4]); chunk.putFloat(dense.xyzNxyz[fo + 5])
                chunk.put(dense.rgb[co]); chunk.put(dense.rgb[co + 1]); chunk.put(dense.rgb[co + 2])
                chunk.putFloat(mvsWeight)
            }
            if (splatSurfels != null) {
                for (i in 0 until nSplat) {
                    flushIfNeeded()
                    val fo = i * 6; val co = i * 3
                    chunk.putFloat(splatSurfels.xyzNxyz[fo] * s); chunk.putFloat(splatSurfels.xyzNxyz[fo + 1] * s); chunk.putFloat(splatSurfels.xyzNxyz[fo + 2] * s)
                    chunk.putFloat(splatSurfels.xyzNxyz[fo + 3]); chunk.putFloat(splatSurfels.xyzNxyz[fo + 4]); chunk.putFloat(splatSurfels.xyzNxyz[fo + 5])
                    chunk.put(splatSurfels.rgb[co]); chunk.put(splatSurfels.rgb[co + 1]); chunk.put(splatSurfels.rgb[co + 2])
                    chunk.putFloat(splatWeight)
                }
            }
            if (chunk.position() > 0) os.write(chunk.array(), 0, chunk.position())
        }
    }

    private fun indexOfBytes(hay: ByteArray, needle: ByteArray): Int {
        val limit = min(hay.size - needle.size, 8192)
        outer@ for (i in 0..limit) {
            for (j in needle.indices) if (hay[i + j] != needle[j]) continue@outer
            return i
        }
        return -1
    }
}
