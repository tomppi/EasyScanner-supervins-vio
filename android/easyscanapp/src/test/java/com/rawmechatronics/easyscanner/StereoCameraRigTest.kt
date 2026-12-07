package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin

class StereoCameraRigTest {

    // Exact Galaxy Z Fold5 (SM_F946B) factory pose parameters from dumpsys media.camera:
    // Wide ("56") at origin, Ultrawide ("2"/"58") 14.92089 mm above (+Y_ref) with 0.16° relative tilt.
    private val fold5WideRot = floatArrayOf(0.70710677f, -0.70710677f, 0f, 0f)
    private val fold5WidePos = floatArrayOf(0f, 0f, 0f)
    private val fold5UwRot = floatArrayOf(0.70755416f, -0.70665491f, 0.00160092f, -0.00182663f)
    private val fold5UwPos = floatArrayOf(0f, 0.01492089f, 0f)

    @Test
    fun fold5ExtrinsicProducesExact1492mmBaselineAlongNegativeXWide() {
        val ext = StereoCameraRig.computeExtrinsicFromAndroidPose(
            fold5WideRot, fold5WidePos, fold5UwRot, fold5UwPos,
        )
        assertNotNull(ext)
        ext!!
        assertEquals(0.01492089, ext.baselineMeters, 1e-6)
        // Ultrawide is +14.92 mm along +Y_ref (phone UP); Wide +X_cv is phone DOWN (-Y_ref),
        // so UW optical centre sits at x_wide = -0.01492089 m in Wide's OpenCV frame.
        assertEquals(-0.01492089, ext.tWideFromUw[3], 1e-6)
        assertEquals(0.0, ext.tWideFromUw[7], 1e-6)
        assertEquals(0.0, ext.tWideFromUw[11], 1e-6)
        // Relative factory tilt on Fold5 is ~0.15-0.35 degrees and follows AOSP R_wide<-uw = R_w * R_u^T.
        assertTrue("expected small relative tilt, got ${ext.relativeAngleDeg}", ext.relativeAngleDeg in 0.05..0.5)
        assertEquals(0.004847, ext.tWideFromUw[2], 1e-4)
        assertEquals(0.000316, ext.tWideFromUw[6], 1e-4)

        // Inverse round-trip: T_wide_uw * T_uw_wide == I
        val prod = StereoCameraRig.mul4x4(ext.tWideFromUw, ext.tUwFromWide)
        for (r in 0..3) for (c in 0..3) {
            val expected = if (r == c) 1.0 else 0.0
            assertEquals("I[$r,$c]", expected, prod[r * 4 + c], 1e-9)
        }
    }

    @Test
    fun glAxisHalPoseAutoNormalizesToOpenCvAxes() {
        // AOSP Camera2 spec (P_c = R * (P_ref - t)) for a Pixel-like portrait GL back camera (+X_cam = -Y_ref,
        // +Y_cam = +X_ref, +Z_cam = +Z_ref): R_cam<-ref = [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        // unit quaternion (x=0, y=0, z=+0.70710677, w=+0.70710677).
        val glRot = floatArrayOf(0f, 0f, 0.70710677f, 0.70710677f)
        val ext = StereoCameraRig.computeExtrinsicFromAndroidPose(
            glRot, floatArrayOf(0f, 0f, 0f),
            glRot, floatArrayOf(0f, 0.015f, 0f),
            poseReference = StereoCameraRig.POSE_REF_GYROSCOPE,
        )
        assertNotNull(ext)
        ext!!
        assertEquals(0.015, ext.baselineMeters, 1e-6)
        // After pre-multiplying diag(1, -1, -1) for GL->OpenCV, +X_cv is still -Y_ref -> t_wide_uw.x = -0.015 m.
        assertEquals(-0.015, ext.tWideFromUw[3], 1e-6)
        assertEquals(0.0, ext.tWideFromUw[7], 1e-6)
        assertEquals(0.0, ext.tWideFromUw[11], 1e-6)
        assertEquals(0.0, ext.relativeAngleDeg, 1e-4)
    }

    @Test
    fun poseReferenceUndefinedReturnsNullAndPrimaryCameraPreservesAxes() {
        val identity = floatArrayOf(0f, 0f, 0f, 1f)
        // UNDEFINED pose reference (e.g. variable hinge foldable) must never be trusted.
        assertNull(
            StereoCameraRig.computeExtrinsicFromAndroidPose(
                fold5WideRot, fold5WidePos, fold5UwRot, fold5UwPos,
                poseReference = StereoCameraRig.POSE_REF_UNDEFINED,
            ),
        )

        // PRIMARY_CAMERA reference with R_wide = I, R_uw = Rz(+5 deg), t_uw = (0, +0.015, 0):
        // must NOT trigger GL r[8] > 0 flip (which would negate t_y), and R_wide<-uw = R_w * R_u^T = Rz(-5 deg).
        val halfRad = Math.toRadians(5.0) * 0.5
        val uwRot = floatArrayOf(0f, 0f, sin(halfRad).toFloat(), cos(halfRad).toFloat())
        val ext = StereoCameraRig.computeExtrinsicFromAndroidPose(
            identity, floatArrayOf(0f, 0f, 0f),
            uwRot, floatArrayOf(0f, 0.015f, 0f),
            poseReference = StereoCameraRig.POSE_REF_PRIMARY_CAMERA,
        )
        assertNotNull(ext)
        ext!!
        assertEquals(0.015, ext.baselineMeters, 1e-6)
        assertEquals(0.0, ext.tWideFromUw[3], 1e-6)
        assertEquals(0.015, ext.tWideFromUw[7], 1e-6)
        assertEquals(5.0, ext.relativeAngleDeg, 1e-3)
        // R_wide<-uw = Rz(-5 deg) has R[0, 1] = +sin(5 deg), R[1, 0] = -sin(5 deg).
        assertEquals(sin(Math.toRadians(5.0)), ext.tWideFromUw[1], 1e-5)
        assertEquals(-sin(Math.toRadians(5.0)), ext.tWideFromUw[4], 1e-5)
    }

    @Test
    fun loadCalibratedStereoExtrinsicsChecksPairKeyWithLegacyFallback() {
        val tmpDir = java.nio.file.Files.createTempDirectory("stereo-pairkey-test-").toFile()
        try {
            val tMat = """[1,0,0,-0.015, 0,1,0,0, 0,0,1,0, 0,0,0,1]"""
            // 1. Legacy Fold5 file without pair_key remains 100% backward compatible.
            File(tmpDir, "stereo_extrinsics.json").writeText("""{"t_wide_from_uw":$tMat}""")
            val legacy = StereoCameraRig.loadCalibratedStereoExtrinsics(tmpDir, expectedPairKey = "0:56:2")
            assertNotNull("Legacy file without pair_key must load cleanly", legacy)
            assertNull(legacy!!.pairKey)
            assertEquals(0.015, legacy.baselineMeters, 1e-6)

            // 2. Tagged file with pair_key matches identical pair and rejects different pair.
            File(tmpDir, "stereo_extrinsics.json").writeText(
                """{"pair_key":"0:56:2","t_wide_from_uw":$tMat}""",
            )
            val matched = StereoCameraRig.loadCalibratedStereoExtrinsics(tmpDir, expectedPairKey = "0:56:2")
            assertNotNull(matched)
            assertEquals("0:56:2", matched!!.pairKey)
            assertNull(
                "Mismatched stereo pair_key must be rejected",
                StereoCameraRig.loadCalibratedStereoExtrinsics(tmpDir, expectedPairKey = "0:56:52"),
            )

            // 3. camera_id check for live_intrinsics_uw.json: legacy omits camera_id -> allowed; mismatched -> rejected.
            val uwFile = File(tmpDir, "live_intrinsics_uw.json")
            uwFile.writeText("""{"fx":378.0,"fy":378.0,"cx":480.0,"cy":360.0,"width":960,"height":720}""")
            assertTrue(StereoCameraRig.matchesStoredCameraId(uwFile, "2"))
            uwFile.writeText("""{"camera_id":"2","fx":378.0,"fy":378.0,"cx":480.0,"cy":360.0,"width":960,"height":720}""")
            assertTrue(StereoCameraRig.matchesStoredCameraId(uwFile, "2"))
            assertFalse(StereoCameraRig.matchesStoredCameraId(uwFile, "52"))
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun poseAndTwistTransformBetweenUwAndWideIsExact() {
        val ext = StereoCameraRig.computeExtrinsicFromAndroidPose(
            fold5WideRot, fold5WidePos, fold5UwRot, fold5UwPos,
        )!!
        // World point P_world = [0.1, -0.05, 0.4] observed by UW with identity pose T_uw<-world = I
        val poseUw = doubleArrayOf(
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val poseWide = StereoCameraRig.transformPoseUwToWide(poseUw, ext.tWideFromUw)
        val backUw = StereoCameraRig.transformPoseWideToUw(poseWide, ext.tUwFromWide)
        for (i in 0 until 16) assertEquals(poseUw[i], backUw[i], 1e-9)

        // Pure rotation around +Z (omega = [0, 0, 1] rad/s) with zero UW origin velocity:
        // Wide sits +14.92 mm along +X relative to UW, so Wide's instantaneous velocity is +0.01492 m/s along +Y.
        val pureShift = doubleArrayOf(
            1.0, 0.0, 0.0, -0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val omegaOut = DoubleArray(3)
        val velOut = DoubleArray(3)
        StereoCameraRig.transformTwistUwToWide(
            doubleArrayOf(0.0, 0.0, 1.0),
            doubleArrayOf(0.0, 0.0, 0.0),
            pureShift,
            omegaOut,
            velOut,
        )
        assertEquals(0.0, omegaOut[0], 1e-9)
        assertEquals(0.0, omegaOut[1], 1e-9)
        assertEquals(1.0, omegaOut[2], 1e-9)
        assertEquals(0.0, velOut[0], 1e-9)
        assertEquals(0.01492, velOut[1], 1e-9)
        assertEquals(0.0, velOut[2], 1e-9)
    }

    @Test
    fun kalibrTcamImuParseReplaceAndComposeImuToUw() {
        val sampleYaml = """
            %YAML:1.0

            cam0:
              T_cam_imu:
                - [0.0, -1.0, 0.0, -0.016]
                - [-1.0, 0.0, 0.0, 0.015]
                - [0.0, 0.0, -1.0, -0.005]
                - [0.0, 0.0, 0.0, 1.0]
              intrinsics: [430.0, 430.0, 320.0, 240.0]
              resolution: [640, 480]
        """.trimIndent()
        val tWideImu = VioRunner.parseKalibrTcamImu(sampleYaml)
        assertNotNull(tWideImu)
        val tUwWide = doubleArrayOf(
            1.0, 0.0, 0.0, 0.01492,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        val tUwImu = StereoCameraRig.composeImuToUw(tWideImu!!, tUwWide)
        assertEquals(-0.016 + 0.01492, tUwImu[3], 1e-9)
        val rewritten = VioRunner.replaceKalibrTcamImu(sampleYaml, tUwImu)
        val reparsed = VioRunner.parseKalibrTcamImu(rewritten)!!
        for (i in 0 until 16) assertEquals(tUwImu[i], reparsed[i], 1e-9)
    }

    @Test
    fun splatCaptureSessionWritesMultiCameraRigManifest() {
        val tmpDir = java.nio.file.Files.createTempDirectory("stereo-splat-test-").toFile()
        try {
            val session = SplatCaptureSession(tmpDir, maxPhotos = 10)
            val s0 = Still(byteArrayOf(1, 2, 3), 1000L, 2040, 1530, 12_000_000L, cameraIndex = 0, physicalId = "56", rigGroup = 0)
            val s1 = Still(byteArrayOf(4, 5, 6), 1002L, 2000, 1500, 10_000_000L, cameraIndex = 1, physicalId = "2", rigGroup = 0)
            assertNotNull(session.recordStill(s0, null))
            assertNotNull(session.recordStill(s1, null))
            assertEquals(1, session.primarySavedCount)
            assertEquals(1, session.secondarySavedCount)
            assertEquals(2, session.savedCount)

            val cams = listOf(
                SplatCaptureSession.CameraSpec(0, "Wide", "0", "56", 4080, 3060, 2755.0, 2752.0, 2048.0, 1543.0, DoubleArray(5), true, floatArrayOf(0f, 0f, 0f)),
                SplatCaptureSession.CameraSpec(1, "Ultrawide", "0", "2", 4000, 3000, 1578.0, 1576.0, 1958.0, 1473.0, DoubleArray(5), true, floatArrayOf(0f, 0.01492089f, 0f)),
            )
            val manifest = session.writeManifest("0", cameras = cams)
            val text = manifest.readText()
            assertTrue(text.contains("\"cameras\":"))
            assertTrue(text.contains("\"lens_position\": [0.00000000, 0.01492089, 0.00000000]"))
            assertTrue(text.contains("\"camera\": 1, \"rig\": 0"))
            assertTrue(File(tmpDir, "splat_photos/s0000.jpg").isFile)
            assertTrue(File(tmpDir, "splat_photos/s0001_c1.jpg").isFile)
        } finally {
            tmpDir.deleteRecursively()
        }
    }
}
