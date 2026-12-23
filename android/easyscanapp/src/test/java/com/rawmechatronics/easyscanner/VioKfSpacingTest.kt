package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class VioKfSpacingTest {

    private fun baseSettings(
        density: AppSettings.VioKfDensity = AppSettings.VioKfDensity.AUTO_LASER,
        customDistMm: Float = AppSettings.DEFAULT_KF_CUSTOM_DIST_MM,
        customAngleDeg: Float = AppSettings.DEFAULT_KF_CUSTOM_ANGLE_DEG,
        customHbSec: Float = AppSettings.DEFAULT_KF_CUSTOM_HEARTBEAT_SEC,
    ) = AppSettings(
        targetFps = 60,
        autoResolution = true,
        maxLongSide = 1920,
        cameraId = "0",
        manualFocus = false,
        focusDiopters = 3.0f,
        manualExposure = false,
        exposureUs = 8000,
        iso = 400,
        exposureComp = 0,
        board = AppSettings.Board(8, 8, 45.0, 33.3, 5),
        laserEnabled = true,
        laserColor = "green",
        laserThresh = 20,
        laserMinSat = 60,
        laserWithoutBoard = true,
        volumeHeightMm = 0.0,
        volumeMarginMm = 20.0,
        calibViews = 64,
        planeViews = 10,
        aruco3 = false,
        roiTracking = true,
        draw = AppSettings.Draw(true, true, true, true, true),
        photos = AppSettings.Photos("both", 5.0, 50.0, 10.0, 40.0, 8.0, true),
        expertMode = false,
        trackerDebug = false,
        boardConfirmed = null,
        captureRangeEnabled = true,
        captureToleranceCm = 12,
        vioKfDensity = density,
        vioKfCustomDistMm = customDistMm,
        vioKfCustomAngleDeg = customAngleDeg,
        vioKfCustomHeartbeatSec = customHbSec,
    )

    @Test
    fun autoLaserTightensAutomaticallyWhenLaserSwitchesOn() {
        val st = baseSettings(AppSettings.VioKfDensity.AUTO_LASER)

        val idle = st.resolveActiveKfSpacing(laserActive = false, superTightOverride = false)
        assertEquals(25.0f, idle.distMm, 1e-4f)
        assertEquals(7.0f, idle.angleDeg, 1e-4f)
        assertEquals(0.80f, idle.heartbeatSec, 1e-4f)
        assertEquals("KF: Auto", idle.pillText)
        assertFalse(idle.isLaserTightened)
        assertFalse(idle.isSuperTight)

        val laserOn = st.resolveActiveKfSpacing(laserActive = true, superTightOverride = false)
        assertEquals(10.0f, laserOn.distMm, 1e-4f)
        assertEquals(2.5f, laserOn.angleDeg, 1e-4f)
        assertEquals(0.25f, laserOn.heartbeatSec, 1e-4f)
        assertEquals("⚡ KF: Tight", laserOn.pillText)
        assertTrue(laserOn.isLaserTightened)
        assertFalse(laserOn.isSuperTight)
    }

    @Test
    fun onScreenSuperTightOverrideForces4mmCapture() {
        val st = baseSettings(AppSettings.VioKfDensity.NORMAL)
        val spec = st.resolveActiveKfSpacing(laserActive = false, superTightOverride = true)
        assertEquals(4.0f, spec.distMm, 1e-4f)
        assertEquals(1.0f, spec.angleDeg, 1e-4f)
        assertEquals(0.10f, spec.heartbeatSec, 1e-4f)
        assertEquals("🎯 KF: Super", spec.pillText)
        assertTrue(spec.isSuperTight)
    }

    @Test
    fun customSpacingClampsToSafeBounds() {
        val stLow = baseSettings(
            density = AppSettings.VioKfDensity.CUSTOM,
            customDistMm = 0.2f,
            customAngleDeg = 0.1f,
            customHbSec = 0.01f,
        )
        val low = stLow.resolveActiveKfSpacing(laserActive = true, superTightOverride = false)
        assertEquals(AppSettings.MIN_KF_DIST_MM, low.distMm, 1e-4f)
        assertEquals(AppSettings.MIN_KF_ANGLE_DEG, low.angleDeg, 1e-4f)
        assertEquals(AppSettings.MIN_KF_HEARTBEAT_SEC, low.heartbeatSec, 1e-4f)
        assertEquals("KF: 2mm", low.pillText)
        assertTrue(low.isSuperTight)

        val stMid = baseSettings(
            density = AppSettings.VioKfDensity.CUSTOM,
            customDistMm = 6.0f,
            customAngleDeg = 1.5f,
            customHbSec = 0.14f,
        )
        val mid = stMid.resolveActiveKfSpacing(laserActive = false, superTightOverride = false)
        assertEquals(6.0f, mid.distMm, 1e-4f)
        assertEquals(1.5f, mid.angleDeg, 1e-4f)
        assertEquals(0.14f, mid.heartbeatSec, 1e-4f)
        assertEquals("KF: 6mm", mid.pillText)
    }
}
