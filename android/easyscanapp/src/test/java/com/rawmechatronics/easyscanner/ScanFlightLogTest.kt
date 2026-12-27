package com.rawmechatronics.easyscanner

import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ScanFlightLogTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Before
    fun setUp() {
        ScanFlightLog.resetForTest()
    }

    @After
    fun tearDown() {
        ScanFlightLog.resetForTest()
    }

    @Test
    fun rateLimitedFailuresDeduplicateAndLogRecovery() {
        val logDir = tmp.newFolder("logs")
        ScanFlightLog.initInDir(logDir, enableNativeBridge = false, installCrashHook = false, headerMeta = "unit")

        for (i in 0 until 50) {
            ScanFlightLog.failRateLimited(
                key = "uw_gate_fail",
                subsys = "UW_GATE",
                message = "GpuUwGate FAILED",
                intervalMs = 60_000L,
                updateStatus = ScanFlightLog.State.BYPASS,
            )
        }

        val faults = ScanFlightLog.snapshotEvents(faultsOnly = true)
        assertEquals("50 rapid identical failures must collapse to 1 immediate event", 1, faults.size)
        assertEquals("UW_GATE", faults[0].subsys)

        val badge = ScanFlightLog.healthBadge()
        assertEquals(1, badge.faultCount)
        assertNotNull(badge.topFault)
        assertTrue(badge.topFault!!.contains("UW_GATE"))

        ScanFlightLog.recover("uw_gate_fail", "UW_GATE", "GPU active")
        val all = ScanFlightLog.snapshotEvents()
        assertTrue(
            "Recovery line should mention total failure count",
            all.any { it.level == ScanFlightLog.Level.OK && it.message.contains("RECOVERED after 50x failures") },
        )
        assertEquals(0, ScanFlightLog.healthBadge().faultCount)
    }

    @Test
    fun subsystemHealthSortsFaultsFirstAndPersistsToSessionCopy() {
        val logDir = tmp.newFolder("logs2")
        val sessionDir = tmp.newFolder("session_20261225")
        ScanFlightLog.initInDir(logDir, enableNativeBridge = false, installCrashHook = false, headerMeta = "v1.6.54")

        ScanFlightLog.setStatus("CAMERA", ScanFlightLog.State.OK, "Stereo 960x720 60fps")
        ScanFlightLog.setStatus("VIO", ScanFlightLog.State.WARN, "Rate degraded 24/60Hz")
        ScanFlightLog.setStatus("UW_GATE", ScanFlightLog.State.FAIL, "vkCreateComputePipelines res=-13")
        ScanFlightLog.act("SCAN", "Started laser scan")

        val health = ScanFlightLog.snapshotHealth()
        assertEquals("UW_GATE", health[0].subsys)
        assertEquals("VIO", health[1].subsys)
        assertEquals("CAMERA", health[2].subsys)

        val copied = ScanFlightLog.copyToSessionDir(sessionDir)
        assertNotNull(copied)
        val text = copied!!.readText()
        assertTrue("Session flight.log must include startup header", text.contains("Session started (v1.6.54)"))
        assertTrue("Session flight.log must include failure line", text.contains("vkCreateComputePipelines res=-13"))
        assertTrue("Session flight.log must include health snapshot footer", text.contains("Subsystem Health Snapshot"))
    }

    @Test
    fun oldSessionLogsArePrunedOnInit() {
        val logDir = tmp.newFolder("logs_prune")
        for (i in 0 until 20) {
            val f = File(logDir, "session_20261201_0000%02d.log".format(i))
            f.writeText("old $i\n")
            f.setLastModified(1_700_000_000_000L + i * 1000L)
        }
        ScanFlightLog.initInDir(logDir, enableNativeBridge = false, installCrashHook = false, headerMeta = "prune")
        ScanFlightLog.flushSync(500L)
        val remaining = logDir.listFiles { f -> f.name.startsWith("session_") && f.name.endsWith(".log") } ?: emptyArray()
        assertTrue("Expected <= 16 session logs after rotation + new session, got ${remaining.size}", remaining.size <= 16)
    }
}
