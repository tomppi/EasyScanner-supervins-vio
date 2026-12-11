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
    fun conjugatedDeltaInSplatFrameMatchesVioDeltaThenSplatTransformExactly() {
        // Non-trivial 3D rotation + translation T_sv (90 deg X tilt + 35 deg Y + shift)
        val ax = 0.65
        val ay = -0.45
        val cx = cos(ax); val sx = sin(ax)
        val cy = cos(ay); val sy = sin(ay)
        // R_sv = Ry(ay) * Rx(ax)
        val r00 = cy; val r01 = sy * sx; val r02 = sy * cx
        val r10 = 0.0; val r11 = cx; val r12 = -sx
        val r20 = -sy; val r21 = cy * sx; val r22 = cy * cx
        val tx = 0.42; val ty = -0.31; val tz = 0.19
        val tSv = doubleArrayOf(
            r00, r01, r02, tx,
            r10, r11, r12, ty,
            r20, r21, r22, tz,
            0.0, 0.0, 0.0, 1.0,
        )

        // Raw camera pose in W_vio
        val pVio = doubleArrayOf(0.28, -0.17, 0.34)
        val mVioCw = worldToCamFromCamCenter(0.35, pVio[0], pVio[1], pVio[2])

        // Convert mVioCw -> recorded pose in W_splat: T_cw_splat = T_cw_vio * T_sv^{-1}
        fun mulMat3(a: DoubleArray, b: DoubleArray): DoubleArray = doubleArrayOf(
            a[0] * b[0] + a[1] * b[3] + a[2] * b[6], a[0] * b[1] + a[1] * b[4] + a[2] * b[7], a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
            a[3] * b[0] + a[4] * b[3] + a[5] * b[6], a[3] * b[1] + a[4] * b[4] + a[5] * b[7], a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
            a[6] * b[0] + a[7] * b[3] + a[8] * b[6], a[6] * b[1] + a[7] * b[4] + a[8] * b[7], a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
        )
        val rVioCw = doubleArrayOf(mVioCw[0], mVioCw[1], mVioCw[2], mVioCw[4], mVioCw[5], mVioCw[6], mVioCw[8], mVioCw[9], mVioCw[10])
        val rSvT = doubleArrayOf(r00, r10, r20, r01, r11, r21, r02, r12, r22)
        val rSplatCw = mulMat3(rVioCw, rSvT)
        val pSplat = doubleArrayOf(
            r00 * pVio[0] + r01 * pVio[1] + r02 * pVio[2] + tx,
            r10 * pVio[0] + r11 * pVio[1] + r12 * pVio[2] + ty,
            r20 * pVio[0] + r21 * pVio[1] + r22 * pVio[2] + tz,
        )
        val mSplatCw = doubleArrayOf(
            rSplatCw[0], rSplatCw[1], rSplatCw[2], -(rSplatCw[0] * pSplat[0] + rSplatCw[1] * pSplat[1] + rSplatCw[2] * pSplat[2]),
            rSplatCw[3], rSplatCw[4], rSplatCw[5], -(rSplatCw[3] * pSplat[0] + rSplatCw[4] * pSplat[1] + rSplatCw[5] * pSplat[2]),
            rSplatCw[6], rSplatCw[7], rSplatCw[8], -(rSplatCw[6] * pSplat[0] + rSplatCw[7] * pSplat[1] + rSplatCw[8] * pSplat[2]),
            0.0, 0.0, 0.0, 1.0,
        )

        // 1) Zero delta on a fixed splat-anchored knot must be exact identity
        val zero = VioLoopTrajectoryPolisher.KeyframeDelta(1.0, 0.0, 0.0, 0.0, 0.0)
        val anchored = VioLoopTrajectoryPolisher.applyDeltaToWorldToCamera16(mSplatCw, zero, tSv)
        for (i in 0 until 16) assertEquals(mSplatCw[i], anchored[i], 1e-12)

        // 2) Non-zero delta conjugated into W_splat must equal applying delta in W_vio then T_sv!
        val d = VioLoopTrajectoryPolisher.KeyframeDelta(5.0, -0.08, 0.015, -0.022, 0.009)
        val polishedSplat = VioLoopTrajectoryPolisher.applyDeltaToWorldToCamera16(mSplatCw, d, tSv)
        val cGot = camCenterFromWorldToCam(polishedSplat)

        val pVioOpt = doubleArrayOf(
            cos(d.dyawRad) * pVio[0] - sin(d.dyawRad) * pVio[1] + d.dtx,
            sin(d.dyawRad) * pVio[0] + cos(d.dyawRad) * pVio[1] + d.dty,
            pVio[2] + d.dtz,
        )
        val cExpected = doubleArrayOf(
            r00 * pVioOpt[0] + r01 * pVioOpt[1] + r02 * pVioOpt[2] + tx,
            r10 * pVioOpt[0] + r11 * pVioOpt[1] + r12 * pVioOpt[2] + ty,
            r20 * pVioOpt[0] + r21 * pVioOpt[1] + r22 * pVioOpt[2] + tz,
        )
        assertEquals(cExpected[0], cGot[0], 1e-9)
        assertEquals(cExpected[1], cGot[1], 1e-9)
        assertEquals(cExpected[2], cGot[2], 1e-9)
    }

    @Test
    fun preLockWvioRowsAreLiftedIntoWsplatWithZeroSplit() {
        // Pre-lock row (t = 1.0 s < splatFirstAlignTs = 2.0 s) is recorded in W_vio;
        // post-lock row (t = 3.0 s >= 2.0 s) is recorded in W_splat.
        // Even with 0 loop closures, polishing must lift the pre-lock row by T_sv and leave
        // the post-lock row untouched so both end up in W_splat at identical camera coordinates.
        val yaw = 0.65
        val r00 = cos(yaw); val r01 = -sin(yaw); val r02 = 0.0; val tx = 0.80
        val r10 = sin(yaw); val r11 = cos(yaw); val r12 = 0.0; val ty = -0.35
        val r20 = 0.0; val r21 = 0.0; val r22 = 1.0; val tz = 0.15
        val tSv = doubleArrayOf(
            r00, r01, r02, tx,
            r10, r11, r12, ty,
            r20, r21, r22, tz,
            0.0, 0.0, 0.0, 1.0,
        )
        // Camera at p_vio = (0.1, 0.2, 0.3) with identity rotation -> world-to-cam t = -p_vio
        val mVioCw = doubleArrayOf(
            1.0, 0.0, 0.0, -0.1,
            0.0, 1.0, 0.0, -0.2,
            0.0, 0.0, 1.0, -0.3,
            0.0, 0.0, 0.0, 1.0,
        )
        val mSplatExpected = VioLoopTrajectoryPolisher.liftVioPoseToSplat16(mVioCw, tSv)
        val cLifted = camCenterFromWorldToCam(mSplatExpected)
        assertEquals(r00 * 0.1 + r01 * 0.2 + tx, cLifted[0], 1e-9)
        assertEquals(r10 * 0.1 + r11 * 0.2 + ty, cLifted[1], 1e-9)
        assertEquals(0.3 + tz, cLifted[2], 1e-9)

        val dir = Files.createTempDirectory("prelock_lift").toFile()
        try {
            File(dir, "frames.csv").writeText(
                "ts_ns,vio_pose16\n" +
                    "1000000000,${mVioCw.joinToString(" ")}\n" +
                    "3000000000,${mSplatExpected.joinToString(" ")}\n",
            )
            val res = VioLoopTrajectoryPolisher.polishSession(
                sessionDir = dir,
                packedDeltas = null,
                loopCount = 0,
                anchorCount = 0,
                splatAlign16 = tSv,
                wideToVioTdShiftSec = 0.0,
                splatFirstAlignTsSec = 2.0,
            )
            assertNotNull(res)
            assertEquals(1, res!!.csvRowsUpdated)
            val lines = File(dir, "frames.csv").readLines()
            val row1 = lines[1].substringAfter(',').trim().split(' ').map { s: String -> s.toDouble() }.toDoubleArray()
            val row2 = lines[2].substringAfter(',').trim().split(' ').map { s: String -> s.toDouble() }.toDoubleArray()
            for (i in 0 until 16) {
                assertEquals("Pre-lock row lifted to W_splat[$i]", mSplatExpected[i], row1[i], 1e-9)
                assertEquals("Post-lock row preserved[$i]", mSplatExpected[i], row2[i], 1e-9)
            }
        } finally {
            dir.deleteRecursively()
        }
    }
}
