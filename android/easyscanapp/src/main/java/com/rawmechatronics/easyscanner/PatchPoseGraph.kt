package com.rawmechatronics.easyscanner

import kotlin.math.atan2
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

/** Small SE(3) pose-graph solver for the live patch chain.
 *
 * Nodes are world->camera poses. Edges are camera-a -> camera-b relative
 * transforms. The first node is held by a strong prior; the rest are solved
 * with damped Gauss-Newton over a 6-DoF left perturbation.
 */
object PatchPoseGraph {
    data class Edge(val a: Int, val b: Int, val rel: RigidPose, val weight: Double)

    fun optimize(poses: List<RigidPose>, edges: List<Edge>, iterations: Int = 6): List<RigidPose> {
        if (poses.size < 2 || edges.isEmpty()) return poses
        val n = poses.size
        val m = n * 6
        val x = DoubleArray(m)
        var lambda = 1e-3
        var curPoses = Array(n) { i -> applyDelta(poses[i], x, i * 6) }
        var cost = totalCost(curPoses, x, edges)
        val jtj = Array(m) { DoubleArray(m) }
        val jtr = DoubleArray(m)
        val r0 = DoubleArray(6)
        val r1 = DoubleArray(6)
        val ja = Array(6) { DoubleArray(6) }
        val jb = Array(6) { DoubleArray(6) }
        val gaugeWeight = 1e6

        repeat(iterations) {
            for (p in 0 until m) {
                jtj[p].fill(0.0)
                jtr[p] = 0.0
            }
            // Gauge prior on node 0: r_k = gaugeWeight * x[k] for k in 0..5.
            val g2 = gaugeWeight * gaugeWeight
            for (k in 0 until 6) {
                jtj[k][k] += g2
                jtr[k] += g2 * x[k]
            }
            // Accumulate J^T J and J^T r edge-by-edge (each edge only touches nodes e.a and e.b).
            for (e in edges) {
                val pa = curPoses[e.a]
                val pb = curPoses[e.b]
                val invRel = LaserIcp.invert(e.rel)
                edgeResidual(pa, pb, invRel, e.weight, r0)

                val aBase = e.a * 6
                val bBase = e.b * 6
                for (k in 0 until 6) {
                    val h = if (k < 3) 1e-7 else 1e-4
                    x[aBase + k] += h
                    val paPert = applyDelta(poses[e.a], x, aBase)
                    x[aBase + k] -= h
                    edgeResidual(paPert, pb, invRel, e.weight, r1)
                    val invH = 1.0 / h
                    for (row in 0 until 6) ja[row][k] = (r1[row] - r0[row]) * invH
                }
                for (k in 0 until 6) {
                    val h = if (k < 3) 1e-7 else 1e-4
                    x[bBase + k] += h
                    val pbPert = applyDelta(poses[e.b], x, bBase)
                    x[bBase + k] -= h
                    edgeResidual(pa, pbPert, invRel, e.weight, r1)
                    val invH = 1.0 / h
                    for (row in 0 until 6) jb[row][k] = (r1[row] - r0[row]) * invH
                }

                for (row in 0 until 6) {
                    val rr = r0[row]
                    val jar = ja[row]
                    val jbr = jb[row]
                    for (p in 0 until 6) {
                        val ap = jar[p]
                        val bp = jbr[p]
                        jtr[aBase + p] += ap * rr
                        jtr[bBase + p] += bp * rr
                        val rowA = jtj[aBase + p]
                        val rowB = jtj[bBase + p]
                        for (q in 0 until 6) {
                            rowA[aBase + q] += ap * jar[q]
                            rowA[bBase + q] += ap * jbr[q]
                            rowB[aBase + q] += bp * jar[q]
                            rowB[bBase + q] += bp * jbr[q]
                        }
                    }
                }
            }

            for (p in 0 until m) jtj[p][p] = jtj[p][p] * (1.0 + lambda) + 1e-9
            val dx = solve(jtj, DoubleArray(m) { -jtr[it] }) ?: return curPoses.toList()
            if (!dx.all { it.isFinite() }) {
                lambda *= 7.0
                return@repeat
            }
            for (k in 0 until m) x[k] += dx[k]
            val nextPoses = Array(n) { i -> applyDelta(poses[i], x, i * 6) }
            val c2 = totalCost(nextPoses, x, edges)
            if (!c2.isFinite() || (c2 > cost && cost.isFinite())) {
                for (k in 0 until m) x[k] -= dx[k]
                lambda *= 7.0
            } else {
                curPoses = nextPoses
                cost = c2
                lambda = (lambda * 0.5).coerceAtLeast(1e-5)
            }
        }
        return curPoses.toList()
    }

    private fun edgeResidual(pa: RigidPose, pb: RigidPose, invRel: RigidPose, weight: Double, out: DoubleArray) {
        val predicted = LaserIcp.compose(pb, LaserIcp.invert(pa))
        val err = LaserIcp.compose(invRel, predicted)
        val rv = logSO3(err.r)
        out[0] = weight * rv[0]
        out[1] = weight * rv[1]
        out[2] = weight * rv[2]
        out[3] = weight * err.t[0]
        out[4] = weight * err.t[1]
        out[5] = weight * err.t[2]
    }

    private fun totalCost(curPoses: Array<RigidPose>, x: DoubleArray, edges: List<Edge>): Double {
        var sumSq = 0.0
        for (k in 0 until 6) {
            val g = 1e6 * x[k]
            sumSq += g * g
        }
        val tmp = DoubleArray(6)
        for (e in edges) {
            edgeResidual(curPoses[e.a], curPoses[e.b], LaserIcp.invert(e.rel), e.weight, tmp)
            for (k in 0 until 6) sumSq += tmp[k] * tmp[k]
        }
        return sqrt(sumSq)
    }

    private fun applyDelta(p: RigidPose, x: DoubleArray, base: Int): RigidPose {
        val rd = expSO3(x[base], x[base + 1], x[base + 2])
        val r = mul3(rd, p.r)
        val t = doubleArrayOf(
            rd[0] * p.t[0] + rd[1] * p.t[1] + rd[2] * p.t[2] + x[base + 3],
            rd[3] * p.t[0] + rd[4] * p.t[1] + rd[5] * p.t[2] + x[base + 4],
            rd[6] * p.t[0] + rd[7] * p.t[1] + rd[8] * p.t[2] + x[base + 5],
        )
        return RigidPose(r, t)
    }

    private fun expSO3(x: Double, y: Double, z: Double): DoubleArray {
        val th = sqrt(x*x + y*y + z*z)
        if (th < 1e-12) return doubleArrayOf(1.0,0.0,0.0, 0.0,1.0,0.0, 0.0,0.0,1.0)
        val nx = x/th; val ny = y/th; val nz = z/th
        val c = cos(th); val s = sin(th); val t = 1.0 - c
        return doubleArrayOf(
            c + nx*nx*t, nx*ny*t - nz*s, nx*nz*t + ny*s,
            ny*nx*t + nz*s, c + ny*ny*t, ny*nz*t - nx*s,
            nz*nx*t - ny*s, nz*ny*t + nx*s, c + nz*nz*t,
        )
    }

    /**
     * Numerically stable SO(3) logarithm using skew-vector `atan2(s, c)` (P1-39):
     * - Immune to trace > 3 non-orthogonality near 0 (preserves `h = 1e-7` rad finite-difference Jacobians).
     * - Extracts axis safely from diagonal of `(R + I)/2` near `pi` (never divides by `sin(pi) == 0`).
     */
    internal fun logSO3(m: DoubleArray): DoubleArray {
        val vx = 0.5 * (m[7] - m[5])
        val vy = 0.5 * (m[2] - m[6])
        val vz = 0.5 * (m[3] - m[1])
        val s = sqrt(vx * vx + vy * vy + vz * vz)
        val c = 0.5 * (m[0] + m[4] + m[8] - 1.0)
        if (s < 1e-7) {
            if (c >= 0.0) {
                val scale = 1.0 + (s * s) / 6.0
                return doubleArrayOf(vx * scale, vy * scale, vz * scale)
            }
            // theta near pi: extract rotation axis from the largest diagonal of (R + I)/2.
            val th = atan2(s, c)
            val d0 = max(0.0, 0.5 * (m[0] + 1.0))
            val d1 = max(0.0, 0.5 * (m[4] + 1.0))
            val d2 = max(0.0, 0.5 * (m[8] + 1.0))
            var ux: Double
            var uy: Double
            var uz: Double
            if (d0 >= d1 && d0 >= d2) {
                ux = sqrt(d0)
                if (ux > 1e-12) {
                    uy = (m[1] + m[3]) / (4.0 * ux)
                    uz = (m[2] + m[6]) / (4.0 * ux)
                } else {
                    ux = 1.0; uy = 0.0; uz = 0.0
                }
            } else if (d1 >= d2) {
                uy = sqrt(d1)
                if (uy > 1e-12) {
                    ux = (m[1] + m[3]) / (4.0 * uy)
                    uz = (m[5] + m[7]) / (4.0 * uy)
                } else {
                    ux = 0.0; uy = 1.0; uz = 0.0
                }
            } else {
                uz = sqrt(d2)
                if (uz > 1e-12) {
                    ux = (m[2] + m[6]) / (4.0 * uz)
                    uy = (m[5] + m[7]) / (4.0 * uz)
                } else {
                    ux = 0.0; uy = 0.0; uz = 1.0
                }
            }
            val ul = sqrt(ux * ux + uy * uy + uz * uz)
            if (ul > 1e-12) {
                ux /= ul; uy /= ul; uz /= ul
            } else {
                ux = 1.0; uy = 0.0; uz = 0.0
            }
            if (ux * vx + uy * vy + uz * vz < 0.0) {
                ux = -ux; uy = -uy; uz = -uz
            }
            return doubleArrayOf(ux * th, uy * th, uz * th)
        }
        val th = atan2(s, c)
        val scale = th / s
        return doubleArrayOf(vx * scale, vy * scale, vz * scale)
    }

    private fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val o = DoubleArray(9)
        for (r in 0 until 3) for (c in 0 until 3) {
            var v = 0.0
            for (k in 0 until 3) v += a[r*3+k] * b[k*3+c]
            o[r*3+c] = v
        }
        return o
    }

    private fun solve(a: Array<DoubleArray>, b: DoubleArray): DoubleArray? {
        val n = b.size
        val m = Array(n) { a[it].copyOf() }
        val rhs = b.copyOf()
        for (col in 0 until n) {
            var piv = col
            for (r in col + 1 until n) if (Math.abs(m[r][col]) > Math.abs(m[piv][col])) piv = r
            if (Math.abs(m[piv][col]) < 1e-14) return null
            if (piv != col) { val t = m[piv]; m[piv] = m[col]; m[col] = t; val s = rhs[piv]; rhs[piv] = rhs[col]; rhs[col] = s }
            val d = m[col][col]
            for (r in col + 1 until n) {
                val f = m[r][col] / d
                if (f == 0.0) continue
                for (c in col until n) m[r][c] -= f * m[col][c]
                rhs[r] -= f * rhs[col]
            }
        }
        val x = DoubleArray(n)
        for (r in n - 1 downTo 0) {
            var s = rhs[r]
            for (c in r + 1 until n) s -= m[r][c] * x[c]
            x[r] = s / m[r][r]
        }
        return x
    }
}