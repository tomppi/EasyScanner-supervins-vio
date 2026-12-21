package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class RootGpuClockLockerTest {

    @Test
    fun parseLockOutputExtractsFold5KgslFields() {
        val out = "OK cur=730 min=730 max=730 orig_min=220 orig_def=9 orig_idle=80 low_mhz=220 low_pwr=9"
        val parsed = RootGpuClockLocker.parseLockOutput(out)
        assertNotNull(parsed)
        parsed!!
        assertEquals(730, parsed.curMhz)
        assertEquals(730, parsed.minMhz)
        assertEquals(730, parsed.maxMhz)
        assertEquals(220, parsed.origMinMhz)
        assertEquals(9, parsed.origDefPwr)
        assertEquals(80, parsed.origIdleMs)
        assertEquals(220, parsed.lowestAvailMhz)
        assertEquals(9, parsed.lowestPwrlevel)
    }

    @Test
    fun parseLockOutputIgnoresLeadingWarningsAndRejectsGarbage() {
        val noisy = "some warning\nOK cur=730 min=730 max=730 orig_min=730 orig_def=0 orig_idle=10000 low_mhz=220 low_pwr=9"
        val parsed = RootGpuClockLocker.parseLockOutput(noisy)
        assertNotNull(parsed)
        assertEquals(730, parsed!!.maxMhz)
        assertEquals(220, parsed.lowestAvailMhz)
        assertNull(RootGpuClockLocker.parseLockOutput("Permission denied"))
    }

    @Test
    fun lockAndRestoreScriptsTargetKgslMinClockAndRestoreCleanly() {
        val lockScript = RootGpuClockLocker.buildLockScript()
        assertTrue(lockScript.contains("min_clock_mhz"))
        assertTrue(lockScript.contains("default_pwrlevel"))
        assertTrue(lockScript.contains("force_clk_on"))

        val restoreScript = RootGpuClockLocker.buildRestoreScript(
            RootGpuClockLocker.SavedDefaults(minMhz = 220, defaultPwrlevel = 9, idleTimerMs = 80),
        )
        assertTrue(restoreScript.contains("echo 220 >"))
        assertTrue(restoreScript.contains("echo 9 >"))
        assertTrue(restoreScript.contains("echo 80 >"))
        assertTrue(restoreScript.contains("echo 0 > \"\$KGSL/force_clk_on\""))
    }

    @Test
    fun scanActiveGpuClockPolicyLocksOnlyDuringActiveLaserScanOrRefit() {
        assertTrue("Root GPU max-MHz lock should default ON for rooted devices", RootGpuClockLocker.DEFAULT_ENABLED)
        // Active laser scan in resumed foreground -> LOCK
        assertTrue(
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = false,
                recordingActive = true, planeRefitActive = false, laserActive = true,
            ),
        )
        // Active plane refit -> LOCK
        assertTrue(
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = false,
                recordingActive = false, planeRefitActive = true, laserActive = true,
            ),
        )
        // Idle viewfinder preview (not recording, not refitting) -> OFF (no idle heat!)
        assertEquals(
            false,
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = false,
                recordingActive = false, planeRefitActive = false, laserActive = true,
            ),
        )
        // Non-VIO Fusion Pass 1 photos (laser suppressed, VIO off) -> OFF
        assertEquals(
            false,
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = false,
                recordingActive = true, planeRefitActive = false, laserActive = false,
                vioTrackingActive = false,
            ),
        )
        // Active 30/60 Hz VIO warmup or tracking with Laser OFF -> LOCK (VkComputeHub pyramids!)
        assertTrue(
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = false,
                recordingActive = false, planeRefitActive = false, laserActive = false,
                vioTrackingActive = true,
            ),
        )
        // Post-scan frozen viewfinder or paused activity or user-disabled -> OFF (even if VIO flag set)
        assertEquals(
            false,
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = true, viewfinderFrozen = true,
                recordingActive = true, planeRefitActive = false, laserActive = true,
                vioTrackingActive = true,
            ),
        )
        assertEquals(
            false,
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = true, resumed = false, viewfinderFrozen = false,
                recordingActive = true, planeRefitActive = false, laserActive = true,
            ),
        )
        assertEquals(
            false,
            RootGpuClockLocker.shouldLockGpuClock(
                enabled = false, resumed = true, viewfinderFrozen = false,
                recordingActive = true, planeRefitActive = true, laserActive = true,
            ),
        )
    }
}
