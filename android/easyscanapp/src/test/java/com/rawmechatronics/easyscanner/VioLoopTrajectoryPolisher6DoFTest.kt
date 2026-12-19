package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

class VioLoopTrajectoryPolisher6DoFTest {

    private fun rotZ16(yaw: Double, tx: Double, ty: Double, tz: Double): DoubleArray {
        val c = cos(yaw); val s = sin(yaw)
        return doubleArrayOf(
            c, -s, 0.0, tx,
            s,  c, 0.0, ty,
            0.0, 0.0, 1.0, tz,
            0.0, 0.0, 0.0, 1.0,
        )
    }

    private fun matMul3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(9)
        for (r in 0..2) for (c in 0..2) {
            out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c]
        }
        return out
    }

    @Test
    fun pureYaw6DoFMatches4DoFBitForBitBothModes() {
        val yaw = 0.23
        val dtx = 0.017; val dty = -0.024; val dtz = 0.009
        val d4 = VioLoopTrajectoryPolisher.KeyframeDelta(10.0, yaw, dtx, dty, dtz)
        val d6 = VioLoopTrajectoryPolisher.KeyframeDelta6DoF(
            10.0, cos(yaw * 0.5), 0.0, 0.0, sin(yaw * 0.5), dtx, dty, dtz,
        )

        // Arbitrary world->camera pose m
        val cx = cos(0.3); val sx = sin(0.3)
        val cy = cos(-0.4); val sy = sin(-0.4)
        val rx = doubleArrayOf(1.0, 0.0, 0.0, 0.0, cx, -sx, 0.0, sx, cx)
        val ry = doubleArrayOf(cy, 0.0, sy, 0.0, 1.0, 0.0, -sy, 0.0, cy)
        val r = matMul3(rx, ry)
        val m = doubleArrayOf(
            r[0], r[1], r[2], 0.12,
            r[3], r[4], r[5], -0.34,
            r[6], r[7], r[8], 0.55,
            0.0, 0.0, 0.0, 1.0,
        )

        val out4 = VioLoopTrajectoryPolisher.applyDeltaToWorldToCamera16(m, d4)
        val out6 = VioLoopTrajectoryPolisher.applyDelta6DoFToWorldToCamera16(m, d6)
        for (i in 0 until 16) {
            assertEquals("Standard mismatch at [$i]", out4[i], out6[i], 1e-13)
        }
    }

    @Test
    fun slerpHandlesAntipodalSignFlipAndMidpoint() {
        val a0 = 0.10
        val a1 = 0.50
        // Deliberately negate second quaternion (-q represents the exact same rotation!)
        val packed = doubleArrayOf(
            1.0, cos(a0 * 0.5), sin(a0 * 0.5), 0.0, 0.0, 0.0, 0.0, 0.0,
            3.0, -cos(a1 * 0.5), -sin(a1 * 0.5), 0.0, 0.0, 0.02, -0.04, 0.06,
        )
        val knots = VioLoopTrajectoryPolisher.parseDeltas6DoF(packed)
        assertEquals(2, knots.size)
        val mid = VioLoopTrajectoryPolisher.interpolateDelta6DoF(knots, 2.0)
        val expectedAngle = 0.30
        assertEquals(cos(expectedAngle * 0.5), abs(mid.qw), 1e-12)
        assertEquals(sin(expectedAngle * 0.5), abs(mid.qx), 1e-12)
        assertEquals(0.0, mid.qy, 1e-12)
        assertEquals(0.0, mid.qz, 1e-12)
        assertEquals(0.01, mid.dtx, 1e-12)
        assertEquals(-0.02, mid.dty, 1e-12)
        assertEquals(0.03, mid.dtz, 1e-12)
    }

    @Test
    fun polishSessionPrefers6DoFGlobalBaAndWritesReport() {
        val dir = Files.createTempDirectory("raco_ba_polish_test").toFile()
        try {
            val pose0 = rotZ16(0.0, 0.0, 0.0, 0.5)
            val csv = File(dir, "frames.csv")
            csv.writeText(
                "frame,ts_ns,vio_pose16\n" +
                    "0,1000000000,${pose0.joinToString(" ")}\n" +
                    "1,2000000000,${pose0.joinToString(" ")}\n",
            )
            // Pure 10 deg roll correction + 15 mm translation shift
            val roll = Math.toRadians(10.0)
            val packed6 = doubleArrayOf(
                1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                2.0, cos(roll * 0.5), sin(roll * 0.5), 0.0, 0.0, 0.015, 0.0, 0.0,
            )
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir,
                packedDeltas = null,
                loopCount = 0,
                anchorCount = 24,
                packedDeltas6DoF = packed6,
                globalBaSummary = "RaCo 6-DoF Global BA: 24 KFs · 8 loops · 420 pts (2.10→0.42 px · max 15.0 mm / 10.00°)",
                globalBaJson = """{"accepted":true,"kfs_used":24,"loop_pairs":8}""",
                localMapJson = """{"total_landmarks":612,"frozen_landmarks":540,"roi_landmarks":428,"total_hits":19,"avg_match_ms":0.82}""",
            )
            assertNotNull(res)
            assertTrue(res!!.usedGlobal6DoFBa)
            assertEquals(2, res.csvRowsUpdated)
            assertTrue(res.maxShiftMm > 14.9)
            assertTrue(res.maxYawDeg > 9.9)
            assertTrue(res.summary().contains("RaCo 6-DoF Global BA"))

            // Verify frames.csv row 1 actually rotated by roll (m[5]=cos(roll), m[6]=sin(roll))!
            val updatedLines = csv.readLines()
            val row1Pose = updatedLines[2].split(',')[2].trim().split(Regex("\\s+")).map { it.toDouble() }
            assertEquals(cos(roll), row1Pose[5], 1e-9)
            assertEquals(sin(roll), row1Pose[6], 1e-9)
            assertEquals(-0.015, row1Pose[3], 1e-9)

            // Verify vio_loop_report.json persisted global_raco_ba & local_map metadata
            val rep = JSONObject(File(dir, VioLoopTrajectoryPolisher.REPORT_FILE).readText())
            assertTrue(rep.getBoolean("used_global_6dof_ba"))
            assertEquals(24, rep.getJSONObject("global_raco_ba").getInt("kfs_used"))
            assertEquals(612, rep.getJSONObject("local_map").getInt("total_landmarks"))
            assertEquals(19, rep.getJSONObject("local_map").getInt("total_hits"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun polishSessionReportsTrueCameraShiftNotWorldOriginLeverArm() {
        val dir = Files.createTempDirectory("raco_ba_lever_arm_test").toFile()
        try {
            // Camera standing 2.0 m from the world origin at p_wc = (2.0, 0.0, 0.0) => t_cw = (-2.0, 0.0, 0.0)
            val poseFar = rotZ16(0.0, -2.0, 0.0, 0.0)
            val csv = File(dir, "frames.csv")
            csv.writeText(
                "frame,ts_ns,vio_pose16\n" +
                    "0,1000000000,${poseFar.joinToString(" ")}\n" +
                    "1,2000000000,${poseFar.joinToString(" ")}\n",
            )
            // Pure 1 deg yaw rotation IN PLACE around the camera center p_wc = (2,0,0):
            // R_res * p_wc + dt_res == p_wc => dt_res = p_wc - R_res * p_wc has |dt_res| ~ 34.9 mm,
            // while true camera displacement |p_new - p_old| == 0.0 mm!
            val yaw = Math.toRadians(1.0)
            val dtx = 2.0 - 2.0 * cos(yaw)
            val dty = -2.0 * sin(yaw)
            val packed6 = doubleArrayOf(
                1.0, cos(yaw * 0.5), 0.0, 0.0, sin(yaw * 0.5), dtx, dty, 0.0,
                2.0, cos(yaw * 0.5), 0.0, 0.0, sin(yaw * 0.5), dtx, dty, 0.0,
            )
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir,
                packedDeltas = null,
                loopCount = 0,
                anchorCount = 12,
                packedDeltas6DoF = packed6,
                globalBaJson = """{"accepted":true,"kfs_used":12}""",
            )
            assertNotNull(res)
            // Must report ~0.0 mm true camera shift, NOT ~34.9 mm world-origin lever arm!
            assertTrue("Expected true shift < 0.01 mm, got ${res!!.maxShiftMm}", res.maxShiftMm < 0.01)
            assertEquals(1.0, res.maxYawDeg, 1e-3)
        } finally {
            dir.deleteRecursively()
        }
    }
}
