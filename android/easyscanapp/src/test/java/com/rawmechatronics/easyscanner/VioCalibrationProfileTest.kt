package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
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
}
