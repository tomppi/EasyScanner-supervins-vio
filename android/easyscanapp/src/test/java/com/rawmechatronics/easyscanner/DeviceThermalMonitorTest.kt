package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class DeviceThermalMonitorTest {

    @Test
    fun compactTag_normalShowsTemperatureOnly() {
        val snap = DeviceThermalMonitor.Snapshot(
            tempC = 36.4f,
            thermalStatus = 0,
            level = DeviceThermalMonitor.Level.NORMAL,
        )
        assertEquals("36°C", snap.compactTag(fpsNow = 30.0, targetFps = 30))
        // Even if FPS dips momentarily while cool, normal thermal state stays calm.
        assertEquals("36°C", snap.compactTag(fpsNow = 18.0, targetFps = 30))
    }

    @Test
    fun compactTag_warmFlagsPossibleThrottleOnlyWhenFpsDrops() {
        val snap = DeviceThermalMonitor.Snapshot(
            tempC = 42.3f,
            thermalStatus = 2,
            level = DeviceThermalMonitor.Level.WARM,
        )
        assertEquals("Warm 42°C", snap.compactTag(fpsNow = 29.8, targetFps = 30))
        assertEquals("Warm 42°C · throttle?", snap.compactTag(fpsNow = 19.5, targetFps = 30))
    }

    @Test
    fun compactTag_hotAlertsUserAndReportsThrottlingWithoutLimiting() {
        val snap = DeviceThermalMonitor.Snapshot(
            tempC = 46.1f,
            thermalStatus = 3,
            level = DeviceThermalMonitor.Level.HOT,
        )
        assertEquals("HOT 46°C · hot", snap.compactTag(fpsNow = 29.5, targetFps = 30))
        assertEquals("HOT 46°C · throttling", snap.compactTag(fpsNow = 17.2, targetFps = 30))
    }

    @Test
    fun compactTag_handlesMissingTemperatureGracefully() {
        val normalMissing = DeviceThermalMonitor.Snapshot(
            tempC = Float.NaN,
            thermalStatus = 0,
            level = DeviceThermalMonitor.Level.NORMAL,
        )
        assertEquals("", normalMissing.compactTag(fpsNow = 30.0, targetFps = 30))

        val hotMissing = DeviceThermalMonitor.Snapshot(
            tempC = Float.NaN,
            thermalStatus = 3,
            level = DeviceThermalMonitor.Level.HOT,
        )
        assertTrue(hotMissing.compactTag(fpsNow = 15.0, targetFps = 30).contains("HOT"))
        assertTrue(hotMissing.compactTag(fpsNow = 15.0, targetFps = 30).contains("throttling"))
    }

    @Test
    fun appSettings_exposesProHudFlagAndRemovesDeadStereoFields() {
        val fieldNames = AppSettings::class.java.declaredFields.map { it.name }.toSet()
        assertTrue("proHudEnabled field should exist", "proHudEnabled" in fieldNames)
        assertFalse("dead stereoLaserMask field should be removed", "stereoLaserMask" in fieldNames)
        assertFalse("dead laserCnnLive field should be removed", "laserCnnLive" in fieldNames)
    }
}
