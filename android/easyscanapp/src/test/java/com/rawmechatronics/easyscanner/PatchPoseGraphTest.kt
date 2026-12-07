package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class PatchPoseGraphTest {
    private fun rotY(a: Double): DoubleArray {
        val c = cos(a); val s = sin(a)
        return doubleArrayOf(c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c)
    }

    private fun pose(angle: Double, x: Double, y: Double, z: Double): RigidPose {
        val r = rotY(angle)
        val t = doubleArrayOf(-(r[0]*x + r[1]*y + r[2]*z), -(r[3]*x + r[4]*y + r[5]*z), -(r[6]*x + r[7]*y + r[8]*z))
        return RigidPose(r, t)
    }

    private fun chainError(poses: List<RigidPose>, truth: List<RigidPose>): Double {
        var s = 0.0
        for (i in poses.indices) {
            val a = poses[i].cameraCentre(); val b = truth[i].cameraCentre()
            s += (a[0]-b[0])*(a[0]-b[0]) + (a[1]-b[1])*(a[1]-b[1]) + (a[2]-b[2])*(a[2]-b[2])
        }
        return s
    }

    @Test
    fun loopEdgePullsDriftedChainBack() {
        val truth = List(6) { i -> pose(i * 0.05, i * 0.08, 0.0, 0.0) }
        // Add a deliberate drift to the initial chain.
        val initial = truth.mapIndexed { i, p ->
            val c = p.cameraCentre()
            pose(i * 0.05 + 0.02, c[0] + i * 0.006, c[1] + i * 0.004, c[2])
        }
        val edges = ArrayList<PatchPoseGraph.Edge>()
        for (i in 0 until truth.size - 1) {
            edges.add(PatchPoseGraph.Edge(i, i + 1, LaserIcp.compose(truth[i + 1], LaserIcp.invert(truth[i])), 1.0))
        }
        // Close the loop: node 5 is also tied back to node 0.
        edges.add(PatchPoseGraph.Edge(0, 5, LaserIcp.compose(truth[5], LaserIcp.invert(truth[0])), 1.0))
        val solved = PatchPoseGraph.optimize(initial, edges, iterations = 10)
        assertTrue(chainError(solved, truth) < chainError(initial, truth))
    }

    @Test
    fun logSo3IsAccurateNearZeroWithNonOrthogonalTraceAndNearPi() {
        // Near 0 with h = 1e-7 rad AND slightly >3 diagonal trace (P1-39):
        // old acos-based logSO3 clamped trace to 1.0 and collapsed the vector to [0, 0, 0].
        val h = 1e-7
        val rSmall = rotY(h).also { it[0] += 1e-13; it[4] += 1e-13 }
        val wSmall = PatchPoseGraph.logSO3(rSmall)
        assertEquals(0.0, wSmall[0], 1e-12)
        assertEquals(h, wSmall[1], 1e-12)
        assertEquals(0.0, wSmall[2], 1e-12)

        // Exact pi (180 deg) rotation around Y: must stay finite with magnitude pi (no NaN from sin(pi) == 0).
        val rPi = doubleArrayOf(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0)
        val wPi = PatchPoseGraph.logSO3(rPi)
        assertTrue("logSO3(pi) must be finite", wPi.all { it.isFinite() })
        assertEquals(0.0, wPi[0], 1e-9)
        assertEquals(PI, abs(wPi[1]), 1e-9)
        assertEquals(0.0, wPi[2], 1e-9)

        // Just below pi (pi - 1e-8) around arbitrary unit axis (1, 1, 1)/sqrt(3):
        val th = PI - 1e-8
        val invS3 = 1.0 / sqrt(3.0)
        val c = cos(th); val s = sin(th); val v = 1.0 - c
        val rNearPi = doubleArrayOf(
            c + invS3 * invS3 * v, invS3 * invS3 * v - invS3 * s, invS3 * invS3 * v + invS3 * s,
            invS3 * invS3 * v + invS3 * s, c + invS3 * invS3 * v, invS3 * invS3 * v - invS3 * s,
            invS3 * invS3 * v - invS3 * s, invS3 * invS3 * v + invS3 * s, c + invS3 * invS3 * v,
        )
        val wNearPi = PatchPoseGraph.logSO3(rNearPi)
        assertTrue("logSO3(pi - 1e-8) must be finite", wNearPi.all { it.isFinite() })
        val mag = sqrt(wNearPi[0] * wNearPi[0] + wNearPi[1] * wNearPi[1] + wNearPi[2] * wNearPi[2])
        assertEquals(th, mag, 1e-6)
        assertEquals(invS3 * th, wNearPi[0], 1e-5)
        assertEquals(invS3 * th, wNearPi[1], 1e-5)
        assertEquals(invS3 * th, wNearPi[2], 1e-5)
    }

    @Test
    fun optimizeRejectsNonFiniteStepsAndPreservesFinitePoses() {
        val poses = listOf(pose(0.0, 0.0, 0.0, 0.0), pose(0.1, 0.2, 0.0, 0.0))
        val badEdge = PatchPoseGraph.Edge(
            0,
            1,
            RigidPose(rotY(0.1), doubleArrayOf(Double.NaN, 0.0, 0.0)),
            1.0,
        )
        val solved = PatchPoseGraph.optimize(poses, listOf(badEdge), iterations = 5)
        for (p in solved) {
            assertTrue("Rotation entries must remain finite", p.r.all { it.isFinite() })
            assertTrue("Translation entries must remain finite", p.t.all { it.isFinite() })
        }
    }
}