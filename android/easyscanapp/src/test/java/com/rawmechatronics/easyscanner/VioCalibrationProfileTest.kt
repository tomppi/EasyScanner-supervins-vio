package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class VioCalibrationProfileTest {

    private val good = """
%YAML:1.0

cam0:
  T_cam_imu:
    - [0.016223357727749611, -0.99986611091455824, -0.0021360965881699005, -0.00175224097210172]
    - [-0.99972708342713934, -0.016256944196209176, 0.016777080427392517, 0.0070993815125864083]
    - [-0.016809560562469301, 0.0018633330346089425, -0.99985697310350286, -0.00081236076953280752]
    - [0, 0, 0, 1]
  camera_model: pinhole
  distortion_coeffs: [0.161015277, -0.849706480, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [426.736804189, 407.352849620, 363.817280001, 240.899048294]
  resolution: [640, 480]
  timeshift_cam_imu: 0.013165851798925843
"""

    @Test
    fun acceptsAValidProfile() {
        val r = VioCalibrationProfile.validate(good)
        assertTrue(r.message, r.ok)
        assertEquals(13.165851798925843, r.timeshiftMs, 1e-9)
        assertEquals(-1.75224097210172, r.translationMm[0], 1e-9)
        assertEquals(7.099381512586408, r.translationMm[1], 1e-9)
    }

    @Test
    fun refusesMissingPose() {
        assertTrue(!VioCalibrationProfile.validate("cam0:\n  timeshift_cam_imu: 0.01\n").ok)
    }

    @Test
    fun refusesANonOrthonormalRotation() {
        val bad = good.replace("-0.99986611091455824,", "-0.5,")
        assertTrue(!VioCalibrationProfile.validate(bad).ok)
    }

    @Test
    fun refusesAnInsaneTimeOffset() {
        val bad = good.replace("0.013165851798925843", "9.5")
        assertTrue(!VioCalibrationProfile.validate(bad).ok)
    }

    @Test
    fun refusesEmpty() {
        assertTrue(!VioCalibrationProfile.validate("").ok)
    }

    @Test
    fun parsesStereoKalibrCamchainImucamYaml() {
        val stereoYaml = """
%YAML:1.0

cam0:
  T_cam_imu:
    - [0.0, -1.0, 0.0, -0.002]
    - [-1.0, 0.0, 0.0, 0.007]
    - [0.0, 0.0, -1.0, -0.001]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.1, -0.2, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [648.0, 648.0, 480.0, 360.0]
  resolution: [960, 720]
  timeshift_cam_imu: 0.012

cam1:
  T_cam_imu:
    - [0.0, -1.0, 0.0, -0.017]
    - [-1.0, 0.0, 0.0, 0.007]
    - [0.0, 0.0, -1.0, -0.001]
    - [0.0, 0.0, 0.0, 1.0]
  T_cn_cnm1:
    - [1.0, 0.0, 0.0, -0.015]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [-0.05, 0.02, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [580.0, 580.0, 320.0, 240.0]
  resolution: [640, 480]
  timeshift_cam_imu: 0.011
"""
        val parsed = VioCalibrationProfile.parseStereoKalibrYaml(stereoYaml)
        assertTrue("Expected valid stereo Kalibr YAML", parsed != null)
        parsed!!
        assertEquals(648.0, parsed.cam0.fx, 1e-6)
        assertEquals(580.0, parsed.cam1.fx, 1e-6)
        assertEquals(0.015, parsed.baselineMeters, 1e-6)
        assertEquals(0.0, parsed.relativeAngleDeg, 1e-4)
        assertEquals(0.015, parsed.tCam0FromCam1[3], 1e-6)
        assertTrue(VioCalibrationProfile.validate(parsed.cam1.rawSectionYaml).ok)
    }

    @Test
    fun refusesUnsupportedCameraOrDistortionModel() {
        val fisheye = good.replace("distortion_model: radtan", "distortion_model: equidistant")
        val rFish = VioCalibrationProfile.validate(fisheye)
        assertFalse("Fisheye (equidistant) must be rejected", rFish.ok)
        assertTrue(rFish.message.contains("distortion_model"))

        val omni = good.replace("camera_model: pinhole", "camera_model: omni")
        val rOmni = VioCalibrationProfile.validate(omni)
        assertFalse("Omni camera_model must be rejected", rOmni.ok)
        assertTrue(rOmni.message.contains("camera_model"))

        val missingDistModel = good.replace("  distortion_model: radtan\n", "")
        assertFalse("Missing distortion_model must be rejected", VioCalibrationProfile.validate(missingDistModel).ok)

        val fisheyeStereo = """
%YAML:1.0

cam0:
  T_cam_imu:
    - [0.0, -1.0, 0.0, -0.002]
    - [-1.0, 0.0, 0.0, 0.007]
    - [0.0, 0.0, -1.0, -0.001]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.1, -0.2, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [670.0, 670.0, 480.0, 360.0]
  resolution: [960, 720]
  timeshift_cam_imu: 0.012

cam1:
  T_cam_imu:
    - [0.0, -1.0, 0.0, -0.017]
    - [-1.0, 0.0, 0.0, 0.007]
    - [0.0, 0.0, -1.0, -0.001]
    - [0.0, 0.0, 0.0, 1.0]
  T_cn_cnm1:
    - [1.0, 0.0, 0.0, -0.015]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [-0.05, 0.02, 0.0, 0.0]
  distortion_model: equidistant
  intrinsics: [378.0, 378.0, 480.0, 360.0]
  resolution: [960, 720]
  timeshift_cam_imu: 0.011
"""
        assertNull("Stereo YAML with fisheye cam1 must be rejected", VioCalibrationProfile.parseStereoKalibrYaml(fisheyeStereo))
    }

    @Test
    fun resolveWideAndUwAssignsByFxOverWidthWhenCam0IsUltrawide() {
        // Stereo Kalibr YAML recorded with cam0 = Ultrawide (fx/w = 0.394) and cam1 = Wide (fx/w = 0.698).
        val swappedStereoYaml = """
%YAML:1.0

cam0:
  T_cam_imu:
    - [0.0, -1.0, 0.0, 0.007]
    - [-1.0, 0.0, 0.0, 0.015]
    - [0.0, 0.0, -1.0, 0.003]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [-0.015, 0.002, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [378.0, 377.0, 476.0, 349.0]
  resolution: [960, 720]
  timeshift_cam_imu: 0.004

cam1:
  T_cam_imu:
    - [0.0, -1.0, 0.0, -0.008]
    - [-1.0, 0.0, 0.0, 0.015]
    - [0.0, 0.0, -1.0, 0.003]
    - [0.0, 0.0, 0.0, 1.0]
  T_cn_cnm1:
    - [1.0, 0.0, 0.0, -0.015]
    - [0.0, 1.0, 0.0, 0.0]
    - [0.0, 0.0, 1.0, 0.0]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [0.039, -0.052, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [670.0, 668.0, 489.0, 362.0]
  resolution: [960, 720]
  timeshift_cam_imu: 0.007
"""
        val parsed = VioCalibrationProfile.parseStereoKalibrYaml(swappedStereoYaml)
        assertNotNull(parsed)
        val resolved = VioCalibrationProfile.resolveWideAndUw(parsed!!)
        assertFalse("cam0 was UW, not Wide", resolved.cam0WasWide)
        assertEquals("cam1", resolved.wide.key)
        assertEquals("cam0", resolved.uw.key)
        assertEquals(670.0, resolved.wide.fx, 1e-6)
        assertEquals(378.0, resolved.uw.fx, 1e-6)
        // T_cn_cnm1 in swapped YAML is T_cam1_from_cam0 == T_wide_from_uw (tx = -0.015), NOT inverted!
        assertEquals(-0.015, resolved.tWideFromUw[3], 1e-6)
        assertEquals(0.015, resolved.tUwFromWide[3], 1e-6)

        // Canonical stereo YAML puts Wide in cam0 and UW in cam1 with T_cn_cnm1 = T_uw_from_wide.
        val canonical = VioCalibrationProfile.formatCanonicalStereoYaml(resolved)
        val reparsed = VioCalibrationProfile.parseStereoKalibrYaml(canonical)
        assertNotNull("Canonical stereo YAML must parse cleanly", reparsed)
        val reResolved = VioCalibrationProfile.resolveWideAndUw(reparsed!!)
        assertTrue("Canonical YAML must have cam0 = Wide", reResolved.cam0WasWide)
        assertEquals(670.0, reparsed.cam0.fx, 1e-6)
        assertEquals(378.0, reparsed.cam1.fx, 1e-6)
        assertEquals(0.007, reparsed.cam0.timeshiftS, 1e-6)
        assertEquals(0.004, reparsed.cam1.timeshiftS, 1e-6)
        assertEquals(-0.015, reResolved.tWideFromUw[3], 1e-6)
        assertEquals(0.015, reResolved.tUwFromWide[3], 1e-6)
    }
}
