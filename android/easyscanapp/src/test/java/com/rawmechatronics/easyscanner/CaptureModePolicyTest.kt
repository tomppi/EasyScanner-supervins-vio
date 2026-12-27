package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class CaptureModePolicyTest {

    private fun testAppSettings(
        manualExposure: Boolean = true,
        uwManualExposure: Boolean = true,
    ) = AppSettings(
        targetFps = 60,
        autoResolution = true,
        maxLongSide = 1920,
        cameraId = "0",
        manualFocus = false,
        focusDiopters = 3.0f,
        manualExposure = manualExposure,
        exposureUs = 2000,
        iso = 400,
        exposureComp = 0,
        uwManualExposure = uwManualExposure,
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
    )

    private fun baseState() = CaptureModePolicy.State(
        laserEnabled = true,
        autoPauseUsbSearch = true,
        usbState = UsbLaserSwitch.State.DISCONNECTED,
        isSplatPhotoPass = false,
        preScanVioActive = false,
        focusCurveActive = false,
        calibActive = false,
        fullRigCalibActive = false,
        viewfinderFrozen = false,
        focusMode = AppSettings.FocusMode.LIVE_LASER_AF,
        boxLocked = false,
        tagsEnabled = false,
        liveMeshActive = false,
        hasStereoRig = true,
        stereoLaserSettingEnabled = true,
    )

    @Test
    fun laserOnKeepsManualExposureStereoLaserAndLaserAfCrosshair() {
        val d = CaptureModePolicy.evaluate(baseState())
        assertFalse(d.suppressLaser)
        assertTrue(d.enableStereoLaser)
        assertTrue(d.showLaserAfCrosshair)
        assertFalse(d.forceSplatAutofocus)

        val st = testAppSettings(manualExposure = true, uwManualExposure = true)
        val eff = CaptureModePolicy.effectiveCameraSettings(st, d.suppressLaser)
        assertEquals(st, eff)
        assertTrue(eff.manualExposure)
        assertTrue(eff.uwManualExposure)
        assertEquals(2000, eff.exposureUs)
        assertEquals(400, eff.iso)
    }

    @Test
    fun laserOffSuppressesLaserWithoutChangingExposureOrIso() {
        val d = CaptureModePolicy.evaluate(baseState().copy(laserEnabled = false))
        assertTrue(d.suppressLaser)
        assertFalse(d.enableStereoLaser)
        assertFalse(d.showLaserAfCrosshair)

        val st = testAppSettings(manualExposure = true, uwManualExposure = true)
        val eff = CaptureModePolicy.effectiveCameraSettings(st, d.suppressLaser)
        assertEquals(st, eff)
        assertTrue(eff.manualExposure)
        assertTrue(eff.uwManualExposure)
        assertEquals(2000, eff.exposureUs)
        assertEquals(400, eff.iso)
    }

    @Test
    fun preScanVioSuppressesLaserWithoutOverridingManualExposure() {
        val d = CaptureModePolicy.evaluate(baseState().copy(preScanVioActive = true))
        assertTrue(d.suppressLaser)
        assertFalse(d.enableStereoLaser)
        assertFalse(d.showLaserAfCrosshair)

        val st = testAppSettings(manualExposure = true, uwManualExposure = true)
        val eff = CaptureModePolicy.effectiveCameraSettings(st, d.suppressLaser)
        assertEquals(st, eff)
    }

    @Test
    fun splatPassForcesAutofocusUnlessTagsOrBoxAfLocked() {
        val dFree = CaptureModePolicy.evaluate(baseState().copy(isSplatPhotoPass = true))
        assertTrue(dFree.suppressLaser)
        assertTrue(dFree.forceSplatAutofocus)

        val dTags = CaptureModePolicy.evaluate(baseState().copy(isSplatPhotoPass = true, tagsEnabled = true))
        assertFalse(dTags.forceSplatAutofocus)

        val dBox = CaptureModePolicy.evaluate(
            baseState().copy(
                isSplatPhotoPass = true,
                focusMode = AppSettings.FocusMode.BOX_AF,
                boxLocked = true,
            ),
        )
        assertFalse(dBox.forceSplatAutofocus)
    }

    @Test
    fun usbSwitchOffWithAutoPauseSuppressesLaserWithoutTouchingExposure() {
        val d = CaptureModePolicy.evaluate(
            baseState().copy(
                laserEnabled = true,
                autoPauseUsbSearch = true,
                usbState = UsbLaserSwitch.State.OFF,
            ),
        )
        assertTrue(d.suppressLaser)
        assertEquals(false, d.enableStereoLaser)

        val st = testAppSettings(manualExposure = true, uwManualExposure = true)
        val eff = CaptureModePolicy.effectiveCameraSettings(st, d.suppressLaser)
        assertEquals(st, eff)
    }

    @Test
    fun laserOnlyPreScanWithoutPhotosAllowsLiveLaserForMetricBa() {
        val d = CaptureModePolicy.evaluate(
            baseState().copy(
                preScanVioActive = true,
                preScanCapturesPhotos = false,
            ),
        )
        assertFalse(d.suppressLaser)
        assertTrue(d.enableStereoLaser)
    }

    @Test
    fun laserBoxMarkingKeepsLaserActiveEvenInSplatOrPreScan() {
        val d = CaptureModePolicy.evaluate(
            baseState().copy(
                isSplatPhotoPass = true,
                preScanVioActive = true,
                preScanCapturesPhotos = true,
                laserBoxMarkingActive = true,
            ),
        )
        assertFalse(d.suppressLaser)
        assertTrue(d.enableStereoLaser)
    }
}
