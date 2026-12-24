package com.rawmechatronics.easyscanner

/**
 * Single source of truth for camera exposure, autofocus, laser-search suppression, and stereo-laser
 * enablement across all scanner modes (Laser Only, Fusion, Pre-Scan VIO, Splat-Only, Calibration).
 *
 * Replaces scattered boolean checks duplicated across `MainActivity`, `FrameProcessor`, and
 * `CameraController` so toggling `Laser OFF` / `Pre-Scan VIO` / `Splat` / `Calib` always updates
 * camera exposure, autofocus, and laser detection in lockstep.
 */
object CaptureModePolicy {

    data class State(
        val laserEnabled: Boolean,
        val autoPauseUsbSearch: Boolean,
        val usbState: UsbLaserSwitch.State?,
        val isSplatPhotoPass: Boolean,
        val preScanVioActive: Boolean,
        val focusCurveActive: Boolean,
        val calibActive: Boolean,
        val fullRigCalibActive: Boolean,
        val viewfinderFrozen: Boolean,
        val focusMode: AppSettings.FocusMode,
        val boxLocked: Boolean,
        val tagsEnabled: Boolean,
        val liveMeshActive: Boolean,
        val hasStereoRig: Boolean,
        val stereoLaserSettingEnabled: Boolean,
        val splatLockFocus: Boolean = false,
    )

    data class Decision(
        val suppressLaser: Boolean,
        val forceSplatAutofocus: Boolean,
        val enableStereoLaser: Boolean,
        val showLaserAfCrosshair: Boolean,
    )

    fun evaluate(s: State): Decision {
        val suppressLaser = UsbLaserSwitch.shouldSuppressLaserDetection(
            laserEnabled = s.laserEnabled,
            autoPauseUsbSearch = s.autoPauseUsbSearch,
            usbState = s.usbState,
        ) || s.isSplatPhotoPass || s.preScanVioActive || s.focusCurveActive ||
            s.calibActive || s.fullRigCalibActive || s.viewfinderFrozen

        val forceSplatAf = shouldForceSplatAutofocus(
            inSplat = s.isSplatPhotoPass,
            focusCurveActive = s.focusCurveActive,
            calibActive = s.calibActive,
            fullRigCalibActive = s.fullRigCalibActive,
            focusMode = s.focusMode,
            boxLocked = s.boxLocked,
            tagsEnabled = s.tagsEnabled,
        ) && !s.splatLockFocus

        val enableStereoLaser = !suppressLaser && s.hasStereoRig && s.stereoLaserSettingEnabled
        val showLaserAfCrosshair = !suppressLaser && !s.liveMeshActive &&
            s.focusMode == AppSettings.FocusMode.LIVE_LASER_AF

        return Decision(
            suppressLaser = suppressLaser,
            forceSplatAutofocus = forceSplatAf,
            enableStereoLaser = enableStereoLaser,
            showLaserAfCrosshair = showLaserAfCrosshair,
        )
    }

    fun shouldForceSplatAutofocus(
        inSplat: Boolean,
        focusCurveActive: Boolean,
        calibActive: Boolean,
        fullRigCalibActive: Boolean,
        focusMode: AppSettings.FocusMode,
        boxLocked: Boolean,
        tagsEnabled: Boolean,
    ): Boolean {
        if (!inSplat || focusCurveActive || calibActive || fullRigCalibActive) return false
        if (focusMode == AppSettings.FocusMode.BOX_AF && boxLocked) return false
        return !tagsEnabled
    }

    /**
     * Preserves the user's configured exposure / ISO / shutter settings verbatim.
     * Toggling the laser ON/OFF button (or USB laser switch) must ONLY toggle laser detection /
     * diode power and must NEVER silently alter manual exposure, ISO, or shutter speed.
     */
    @Suppress("UNUSED_PARAMETER")
    fun effectiveCameraSettings(st: AppSettings, suppressLaser: Boolean): AppSettings = st
}
