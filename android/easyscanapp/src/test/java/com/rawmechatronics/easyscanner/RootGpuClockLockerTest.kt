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
}
