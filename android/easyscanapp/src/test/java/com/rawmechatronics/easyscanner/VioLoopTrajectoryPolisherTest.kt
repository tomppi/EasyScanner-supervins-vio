package com.rawmechatronics.easyscanner

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

class VioLoopTrajectoryPolisherTest {

    private fun worldToCamFromCamCenter(yaw: Double, cx: Double, cy: Double, cz: Double): DoubleArray {
        val c = cos(yaw)
        val s = sin(yaw)
        // R_wc = Rz(yaw) -> R_cw = Rz(-yaw)
        val r00 = c; val r01 = s; val r02 = 0.0
        val r10 = -s; val r11 = c; val r12 = 0.0
        val r20 = 0.0; val r21 = 0.0; val r22 = 1.0
        val t0 = -(r00 * cx + r01 * cy + r02 * cz)
        val t1 = -(r10 * cx + r11 * cy + r12 * cz)
        val t2 = -(r20 * cx + r21 * cy + r22 * cz)
        return doubleArrayOf(
            r00, r01, r02, t0,
            r10, r11, r12, t1,
            r20, r21, r22, t2,
            0.0, 0.0, 0.0, 1.0,
        )
    }

    private fun camCenterFromWorldToCam(m: DoubleArray): DoubleArray {
        // p_c = -R_cw^T * t_cw
        val x = -(m[0] * m[3] + m[4] * m[7] + m[8] * m[11])
        val y = -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11])
        val z = -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11])
        return doubleArrayOf(x, y, z)
    }

    @Test
    fun applyDeltaTransformsCameraCenterAndYawExactly() {
        val p0 = doubleArrayOf(0.35, -0.20, 0.42)
        val yaw0 = 0.4
        val m = worldToCamFromCamCenter(yaw0, p0[0], p0[1], p0[2])
        val dyaw = -0.12 // ~ -6.9 deg
        val d = VioLoopTrajectoryPolisher.KeyframeDelta(10.0, dyaw, 0.03, -0.02, 0.015)

        val out = VioLoopTrajectoryPolisher.applyDeltaToWorldToCamera16(m, d)
        val cNew = camCenterFromWorldToCam(out)

        // Expected: p' = Rz(dyaw) * p0 + dt
        val ex = cos(dyaw) * p0[0] - sin(dyaw) * p0[1] + d.dtx
        val ey = sin(dyaw) * p0[0] + cos(dyaw) * p0[1] + d.dty
        val ez = p0[2] + d.dtz

        assertEquals(ex, cNew[0], 1e-9)
        assertEquals(ey, cNew[1], 1e-9)
        assertEquals(ez, cNew[2], 1e-9)

        // Check new yaw of R_wc = R_cw^T matches yaw0 + dyaw
        val newYaw = kotlin.math.atan2(out[1], out[0]) // R_wc(1,0) = R_cw(0,1)
        assertEquals(yaw0 + dyaw, newYaw, 1e-9)
    }

    @Test
    fun polishesBothFramesCsvAndSplatManifestAcrossWholeSession() {
        val dir = Files.createTempDirectory("vio-loop-polish-test").toFile()
        try {
            val m0 = worldToCamFromCamCenter(0.0, 0.40, 0.0, 0.20)
            val m1 = worldToCamFromCamCenter(0.10, 0.44, -0.03, 0.22)
            val csv = File(dir, "frames.csv")
            csv.writeText(
                "frame,ts_ns,scan_on,pose16,vio_pose16,jpeg,focus_d\n" +
                    "0,100000000000,1.0,,${m0.joinToString(" ")},,3.2\n" +
                    "1,105000000000,1.0,1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1,${m1.joinToString(" ")},,3.2\n",
            )

            val manifest = File(dir, "splat_session.json")
            manifest.writeText(
                JSONObject().put(
                    "images",
                    JSONArray().put(
                        JSONObject()
                            .put("file", "splat_photos/p0000.jpg")
                            .put("sensor_timestamp_ns", 102_500_000_000L)
                            .put("vio_pose16", m1.joinToString(" ")),
                    ),
                ).toString(2),
            )

            // Delta goes from 0 at t=100s to (-0.04, +0.03, -0.02) at t=105s (so midpoint t=102.5s gets half!).
            val packed = doubleArrayOf(
                100.0, 0.0, 0.0, 0.0, 0.0,
                105.0, -0.10, -0.04, 0.03, -0.02,
            )

            val res = VioLoopTrajectoryPolisher.polishSession(dir, packed, loopCount = 2, anchorCount = 34)
            assertNotNull(res)
            assertEquals(2, res!!.csvRowsUpdated)
            assertEquals(1, res.splatRowsUpdated)
            assertTrue(res.maxShiftMm > 50.0)
            assertTrue(File(dir, VioLoopTrajectoryPolisher.REPORT_FILE).isFile)

            // Verify row 1's board pose16 was preserved untouched while vio_pose16 snapped back toward (0.40, 0.0, 0.20)
            val lines = csv.readLines()
            val cols1 = lines[2].split(',')
            assertEquals("1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1", cols1[3])
            val polished1 = cols1[4].split(' ').map { it.toDouble() }.toDoubleArray()
            val c1 = camCenterFromWorldToCam(polished1)
            assertTrue("Polished row 1 Z should snap back to 0.20 m, got ${c1[2]}", kotlin.math.abs(c1[2] - 0.20) < 1e-6)

            // Verify splat photo at midpoint t=102.5s got exact half-delta Z (-0.01 m -> 0.21 m)
            val doc = JSONObject(manifest.readText())
            val sp = doc.getJSONArray("images").getJSONObject(0).getString("vio_pose16")
                .split(' ').map { it.toDouble() }.toDoubleArray()
            val cs = camCenterFromWorldToCam(sp)
            assertEquals(0.21, cs[2], 1e-6)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun interpolatesShortestArcAcrossPiBoundary() {
        val deltas = listOf(
            VioLoopTrajectoryPolisher.KeyframeDelta(0.0, PI - 0.05, 0.0, 0.0, 0.0),
            VioLoopTrajectoryPolisher.KeyframeDelta(1.0, -PI + 0.05, 0.0, 0.0, 0.0),
        )
        val mid = VioLoopTrajectoryPolisher.interpolateDelta(deltas, 0.5)
        assertTrue("Expected wrap across ±PI, got ${mid.dyawRad}", kotlin.math.abs(kotlin.math.abs(mid.dyawRad) - PI) < 1e-6)
    }

    @Test
    fun persistsDiagnosticsAndTraceEvenWhenZeroLoopsClosed() {
        val dir = Files.createTempDirectory("vio-loop-diag-test").toFile()
        try {
            val diag = """{"kf_total":68,"checks_run":55,"rej_pnp_inl":14,"pending_queued":2}"""
            val trace = byteArrayOf('V'.code.toByte(), 'L'.code.toByte(), 'T'.code.toByte(), 'R'.code.toByte(), 1, 0, 0, 0)
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir,
                packedDeltas = null,
                loopCount = 0,
                anchorCount = 68,
                eventsJson = null,
                diagJson = diag,
                traceBytes = trace,
            )
            assertEquals(null, res)
            val repFile = File(dir, VioLoopTrajectoryPolisher.REPORT_FILE)
            val trFile = File(dir, VioLoopTrajectoryPolisher.TRACE_FILE)
            assertTrue(repFile.isFile)
            assertTrue(trFile.isFile)
            assertEquals(trace.size, trFile.readBytes().size)
            val doc = JSONObject(repFile.readText())
            assertEquals(0, doc.getInt("loop_count"))
            assertEquals(68, doc.getInt("anchor_count"))
            assertEquals(14, doc.getJSONObject("diagnostics").getInt("rej_pnp_inl"))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun splatManifestCameraKeySkipsWideTdShiftForUwWhileApplyingToWideAndLegacyCameraIndex() {
        val basePose = worldToCamFromCamCenter(0.0, 0.0, 0.0, 0.0).joinToString(" ")
        val tsNs = 102_000_000_000L // 102.0 s
        val tdShiftSec = 1.0        // Wide -> 103.0 s (dtz = 0.03 m); UW -> 102.0 s (dtz = 0.02 m)

        fun buildManifest(dir: File): File {
            val manifest = File(dir, "splat_session.json")
            manifest.writeText(
                JSONObject().put(
                    "images",
                    JSONArray()
                        .put(JSONObject().put("file", "p0_wide.jpg").put("camera", 0).put("sensor_timestamp_ns", tsNs).put("vio_pose16", basePose))
                        .put(JSONObject().put("file", "p1_uw.jpg").put("camera", 1).put("sensor_timestamp_ns", tsNs).put("vio_pose16", basePose))
                        .put(JSONObject().put("file", "p2_legacy_wide.jpg").put("camera_index", 0).put("sensor_timestamp_ns", tsNs).put("vio_pose16", basePose))
                        .put(JSONObject().put("file", "p3_legacy_uw.jpg").put("camera_index", 1).put("sensor_timestamp_ns", tsNs).put("vio_pose16", basePose))
                        .put(JSONObject().put("file", "p4_default_wide.jpg").put("sensor_timestamp_ns", tsNs).put("vio_pose16", basePose)),
                ).toString(2),
            )
            return manifest
        }

        fun assertCameraShifts(manifest: File) {
            val imgs = JSONObject(manifest.readText()).getJSONArray("images")
            fun zOf(idx: Int): Double {
                val pose = imgs.getJSONObject(idx).getString("vio_pose16")
                    .trim().split(Regex("\\s+")).map { it.toDouble() }.toDoubleArray()
                return camCenterFromWorldToCam(pose)[2]
            }
            assertEquals("Wide (camera=0) must receive wideToVioTdShiftSec", 0.03, zOf(0), 1e-6)
            assertEquals("UW (camera=1) must NOT receive wideToVioTdShiftSec", 0.02, zOf(1), 1e-6)
            assertEquals("Legacy Wide (camera_index=0) must receive wideToVioTdShiftSec", 0.03, zOf(2), 1e-6)
            assertEquals("Legacy UW (camera_index=1) must NOT receive wideToVioTdShiftSec", 0.02, zOf(3), 1e-6)
            assertEquals("Missing camera key defaults to Wide (0)", 0.03, zOf(4), 1e-6)
        }

        // 4-DoF pose-graph polish
        val dir4 = Files.createTempDirectory("vio-loop-camkey-4dof").toFile()
        try {
            val manifest = buildManifest(dir4)
            val packed4 = doubleArrayOf(
                100.0, 0.0, 0.0, 0.0, 0.0,
                104.0, 0.0, 0.0, 0.0, 0.04,
            )
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir4,
                packedDeltas = packed4,
                loopCount = 1,
                anchorCount = 10,
                wideToVioTdShiftSec = tdShiftSec,
            )
            assertNotNull(res)
            assertEquals(5, res!!.splatRowsUpdated)
            assertCameraShifts(manifest)
        } finally {
            dir4.deleteRecursively()
        }

        // 6-DoF Global RaCo BA polish
        val dir6 = Files.createTempDirectory("vio-loop-camkey-6dof").toFile()
        try {
            val manifest = buildManifest(dir6)
            val packed6 = doubleArrayOf(
                100.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                104.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.04,
            )
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir6,
                packedDeltas = null,
                loopCount = 0,
                anchorCount = 10,
                wideToVioTdShiftSec = tdShiftSec,
                packedDeltas6DoF = packed6,
            )
            assertNotNull(res)
            assertEquals(5, res!!.splatRowsUpdated)
            assertCameraShifts(manifest)
        } finally {
            dir6.deleteRecursively()
        }
    }
}
