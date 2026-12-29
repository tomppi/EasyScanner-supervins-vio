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

    @Test
    fun resolveCalibratedExtrinsicsPinsFactoryGapWhilePreservingRotationAndEpipolarDirection() {
        val tmpDir = java.nio.file.Files.createTempDirectory("stereo-pin-gap-test-").toFile()
        try {
            // Exact drifted Fold5 onphone_rig_calib stereo_extrinsics.json (B = 16.262 mm, angle = 0.4135 deg)
            val rawTwu = doubleArrayOf(
                0.999974914659, 0.002587030763, 0.006593733749, -0.016008872843,
                -0.002596161021, 0.999995682583, 0.001376504040, 0.000844797424,
                -0.006590144223, -0.001393587904, 0.999977313699, -0.002730438440,
                0.0, 0.0, 0.0, 1.0,
            )
            File(tmpDir, "stereo_extrinsics.json").writeText(
                """{"source":"onphone_rig_calib","pair_key":"0:56:2","t_wide_from_uw":[${rawTwu.joinToString(",")}]}""",
            )

            // 1. With known factory hardware gap (14.92089 mm), baseline is fixed to 14.92089 mm
            //    while calibrated rotation R and unit epipolar direction t/||t|| stay exact.
            val factoryB = 0.01492089
            val resolved = StereoCameraRig.resolveCalibratedExtrinsics(tmpDir, "0:56:2", factoryB)
            assertNotNull(resolved)
            val (pinned, rawB) = resolved!!
            assertEquals(0.01626201, rawB, 1e-6)
            assertEquals(factoryB, pinned.baselineMeters, 1e-12)
            assertEquals(0.41352, pinned.relativeAngleDeg, 1e-4)

            // Rotation block R_wide_uw must be preserved bit-for-bit.
            for (r in 0..2) for (c in 0..2) {
                assertEquals("R[$r,$c]", rawTwu[r * 4 + c], pinned.tWideFromUw[r * 4 + c], 1e-12)
            }
            // Unit direction t / ||t|| must be preserved so Essential matrix E = [t]_x R is invariant.
            val expectedScale = factoryB / rawB
            assertEquals(rawTwu[3] * expectedScale, pinned.tWideFromUw[3], 1e-12)
            assertEquals(rawTwu[7] * expectedScale, pinned.tWideFromUw[7], 1e-12)
            assertEquals(rawTwu[11] * expectedScale, pinned.tWideFromUw[11], 1e-12)

            // Exact rigid SE(3) inverse T_wide_uw * T_uw_wide == I.
            val prod = StereoCameraRig.mul4x4(pinned.tWideFromUw, pinned.tUwFromWide)
            for (r in 0..3) for (c in 0..3) {
                assertEquals("I[$r,$c]", if (r == c) 1.0 else 0.0, prod[r * 4 + c], 1e-12)
            }

            // 2. On devices without factory HAL baseline (0.0), calibrated file baseline is preserved.
            val unpinned = StereoCameraRig.resolveCalibratedExtrinsics(tmpDir, "0:56:2", 0.0)!!
            assertEquals(0.01626201, unpinned.first.baselineMeters, 1e-6)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun vioRunnerAndKalibrProfilePinStereoCam1ToFixedHardwareGap() {
        val factoryB = 0.01492089
        // Exact Fold5 kalibr_imucam_chain_stereo.yaml matrices (cam0=Wide, cam1=UW, drifted B = 16.262 mm)
        val tWideImu = doubleArrayOf(
            0.008209524754, -0.999941688751, -0.007015896367, -0.003254820205,
            -0.999942462228, -0.008257573442, 0.006847241382, 0.008002293338,
            -0.006904776391, 0.006959280091, -0.999951945087, -0.002461832002,
            0.0, 0.0, 0.0, 1.0,
        )
        val tUwImu = doubleArrayOf(
            0.010850833931, -0.999941029541, -0.000443669378, 0.012733380531,
            -0.999907284353, -0.010854116069, 0.008222582416, 0.007190085812,
            -0.008226913165, 0.000354406367, -0.999966095573, 0.000362549493,
            0.0, 0.0, 0.0, 1.0,
        )

        // SuperVINS runs cam0 = UW, cam1 = Wide: resolveStereoCam1FromImu must pin ||t_c1_c0|| == 14.92089 mm
        // while keeping R_wide_imu untouched and epipolar direction invariant.
        val tWidePinned = VioRunner.resolveStereoCam1FromImu(tUwImu, tWideImu, factoryB)
        for (r in 0..2) for (c in 0..2) {
            assertEquals("R_wide_imu[$r,$c]", tWideImu[r * 4 + c], tWidePinned[r * 4 + c], 1e-11)
        }
        val tRawRel = StereoCameraRig.mul4x4(tWideImu, StereoCameraRig.invertSe3(tUwImu))
        val tPinRel = StereoCameraRig.mul4x4(tWidePinned, StereoCameraRig.invertSe3(tUwImu))
        val rawNorm = kotlin.math.sqrt(tRawRel[3] * tRawRel[3] + tRawRel[7] * tRawRel[7] + tRawRel[11] * tRawRel[11])
        val pinNorm = kotlin.math.sqrt(tPinRel[3] * tPinRel[3] + tPinRel[7] * tPinRel[7] + tPinRel[11] * tPinRel[11])
        assertEquals(0.01626201, rawNorm, 1e-5)
        assertEquals(factoryB, pinNorm, 1e-11)
        // Unit epipolar direction preserved
        assertEquals(tRawRel[3] / rawNorm, tPinRel[3] / pinNorm, 1e-11)
        assertEquals(tRawRel[7] / rawNorm, tPinRel[7] / pinNorm, 1e-11)
        assertEquals(tRawRel[11] / rawNorm, tPinRel[11] / pinNorm, 1e-11)

        // Stereo Kalibr YAML import pinning round-trip via VioCalibrationProfile.pinBaseline
        val yaml = """
            %YAML:1.0

            cam0:
              T_cam_imu:
                - [0.008209524754, -0.999941688751, -0.007015896367, -0.003254820205]
                - [-0.999942462228, -0.008257573442, 0.006847241382, 0.008002293338]
                - [-0.006904776391, 0.006959280091, -0.999951945087, -0.002461832002]
                - [0.0, 0.0, 0.0, 1.0]
              cam_overlaps: [1]
              camera_model: pinhole
              distortion_coeffs: [0.0117, 0.0, 0.0, 0.0]
              distortion_model: radtan
              intrinsics: [656.97, 657.98, 478.24, 362.31]
              resolution: [960, 720]
              rostopic: /cam0/image_raw
              timeshift_cam_imu: 0.01265
            cam1:
              T_cam_imu:
                - [0.010850833931, -0.999941029541, -0.000443669378, 0.012733380531]
                - [-0.999907284353, -0.010854116069, 0.008222582416, 0.007190085812]
                - [-0.008226913165, 0.000354406367, -0.999966095573, 0.000362549493]
                - [0.0, 0.0, 0.0, 1.0]
              T_cn_cnm1:
                - [0.999974914659, -0.002596161021, -0.006590144223, 0.015992670502]
                - [0.002587030763, 0.999995682583, -0.001393587904, -0.000807183436]
                - [0.006593733749, 0.001376504040, 0.999977313699, 0.002834771874]
                - [0.0, 0.0, 0.0, 1.0]
              cam_overlaps: [0]
              camera_model: pinhole
              distortion_coeffs: [-0.0121, 0.0, 0.0, 0.0]
              distortion_model: radtan
              intrinsics: [379.60, 380.54, 467.09, 355.08]
              resolution: [960, 720]
              rostopic: /cam1/image_raw
              timeshift_cam_imu: 0.00686
        """.trimIndent()
        val parsed = VioCalibrationProfile.parseStereoKalibrYaml(yaml)!!
        val pinnedRoles = VioCalibrationProfile.pinBaseline(VioCalibrationProfile.resolveWideAndUw(parsed), factoryB)
        val formatted = VioCalibrationProfile.formatCanonicalStereoYaml(pinnedRoles)
        val reparsed = VioCalibrationProfile.parseStereoKalibrYaml(formatted)!!
        assertEquals(factoryB, reparsed.baselineMeters, 1e-9)
        assertEquals(parsed.relativeAngleDeg, reparsed.relativeAngleDeg, 1e-4)
        // T_cam1_imu * inv(T_cam0_imu) in the reparsed YAML must also equal factoryB
        val relCheck = StereoCameraRig.mul4x4(reparsed.cam1.tCamImu16, StereoCameraRig.invertSe3(reparsed.cam0.tCamImu16))
        val relCheckNorm = kotlin.math.sqrt(relCheck[3] * relCheck[3] + relCheck[7] * relCheck[7] + relCheck[11] * relCheck[11])
        assertEquals(factoryB, relCheckNorm, 1e-9)
    }

    @Test
    fun uwAnalysisResolutionPrefers1920With1440And960Fallbacks() {
        // Wide maxLongSide=0 ("Max / 12 MP") must resolve UW cap to 1920 (never 640).
        assertEquals(1920, StereoCameraRig.resolveUwMaxLongSide(0))
        assertEquals(1920, StereoCameraRig.resolveUwMaxLongSide(4080))
        assertEquals(1920, StereoCameraRig.resolveUwMaxLongSide(1920))
        assertEquals(960, StereoCameraRig.resolveUwMaxLongSide(960))
        assertEquals(640, StereoCameraRig.resolveUwMaxLongSide(480))

        // Prefer 1920x1440 -> 1440x1080 -> 960x720 under cap=1920.
        val fold5Sizes = listOf(4000 to 3000, 3264 to 2448, 1920 to 1440, 1440 to 1080, 1280 to 960, 960 to 720, 640 to 480)
        assertEquals(1920 to 1440, StereoCameraRig.pickUwAnalysisDim(fold5Sizes, 1920))
        assertEquals(1440 to 1080, StereoCameraRig.pickUwAnalysisDim(fold5Sizes.filterNot { it.first == 1920 }, 1920))
        assertEquals(960 to 720, StereoCameraRig.pickUwAnalysisDim(listOf(1280 to 960, 960 to 720, 640 to 480), 1920))

        // Graceful fallback cap (960) picks 960x720 when 1920x1440 is refused by HAL.
        assertEquals(960 to 720, StereoCameraRig.pickUwAnalysisDim(fold5Sizes, StereoCameraRig.UW_FALLBACK_LONG_SIDE))

        // Decoupled VIO/UW cap locks UW to 960 even when Wide runs at 1920 or 4080 (0 = follow Wide).
        assertEquals(960, StereoCameraRig.resolveUwMaxLongSide(wideMaxLongSide = 1920, uwLongSideOverride = 960))
        assertEquals(960, StereoCameraRig.resolveUwMaxLongSide(wideMaxLongSide = 4080, uwLongSideOverride = 960))
        assertEquals(960, StereoCameraRig.resolveUwMaxLongSide(wideMaxLongSide = 0, uwLongSideOverride = 960))
        assertEquals(1920, StereoCameraRig.resolveUwMaxLongSide(wideMaxLongSide = 1920, uwLongSideOverride = 0))
    }

    @Test
    fun protectedStereoBaselinePrefersUserOverrideAndFlagsLegacyMismatch() {
        val factoryB = 0.01492089
        // User override = 0.0 -> falls back to factory 14.92089 mm
        assertEquals(factoryB, AppSettings.resolveProtectedStereoBaselineMeters(0.0, factoryB), 1e-12)
        // Out-of-range / NaN / negative user override -> falls back to factory
        assertEquals(factoryB, AppSettings.resolveProtectedStereoBaselineMeters(-5.0, factoryB), 1e-12)
        assertEquals(factoryB, AppSettings.resolveProtectedStereoBaselineMeters(Double.NaN, factoryB), 1e-12)
        assertEquals(factoryB, AppSettings.resolveProtectedStereoBaselineMeters(1.0, factoryB), 1e-12)
        assertEquals(factoryB, AppSettings.resolveProtectedStereoBaselineMeters(500.0, factoryB), 1e-12)
        // Valid user override (only settable via Settings UI) takes strict precedence over factory
        assertEquals(0.01520, AppSettings.resolveProtectedStereoBaselineMeters(15.20, factoryB), 1e-12)
        // Both missing -> 0.0 (unconstrained fallback)
        assertEquals(0.0, AppSettings.resolveProtectedStereoBaselineMeters(0.0, 0.0), 1e-12)

        // StereoCameraRig reports protectedBaselineMeters and flags >2% legacy baseline mismatch (16.26 vs 14.92 mm).
        val ext = StereoCameraRig.computeExtrinsicFromAndroidPose(fold5WideRot, fold5WidePos, fold5UwRot, fold5UwPos)!!
        val dummySize = android.util.Size(960, 720)
        val dummyCam = CameraInfo(
            id = "56",
            label = "Wide",
            sensorOrientation = 90,
            analysisSizes = listOf(dummySize),
            stillSizes = listOf(dummySize),
            previewSize = dummySize,
            textureSizes = listOf(dummySize),
            guess = IntrinsicsGuess(662.0, 662.0, 480.0, 360.0, DoubleArray(5), 960.0, 720.0),
            manualFocus = true,
            maxDiopters = 10f,
            manualSensor = true,
            exposureRangeNs = null,
            isoRange = null,
            aeCompRange = android.util.Range(0, 0),
            fpsRanges = emptyArray(),
            hasOisOff = true,
            hasDistortionOff = true,
            hasStabilizationOff = true,
            focalLengthMm = 5.4f,
        )
        val rigLegacyBad = StereoCameraRig(
            logicalCameraId = "0",
            widePhysicalId = "56",
            uwPhysicalId = "2",
            wideInfo = dummyCam,
            uwInfo = dummyCam.copy(id = "2", label = "Ultrawide", focalLengthMm = 1.7f),
            uwAnalysisSize = dummySize,
            uwStillSizes = emptyList(),
            tWideFromUw = ext.tWideFromUw,
            tUwFromWide = ext.tUwFromWide,
            baselineMeters = factoryB,
            relativeAngleDeg = ext.relativeAngleDeg,
            wideLensPosRef = fold5WidePos,
            uwLensPosRef = fold5UwPos,
            sensorSyncType = 1,
            factoryBaselineMeters = factoryB,
            userBaselineOverrideMm = 0.0,
            legacyFileBaselineMm = 16.262,
        )
        assertEquals(factoryB, rigLegacyBad.protectedBaselineMeters, 1e-12)
        assertFalse(rigLegacyBad.hasUserBaselineOverride)
        assertTrue("16.26 mm legacy file must flag mismatch vs 14.92 mm protected baseline", rigLegacyBad.hasLegacyBaselineMismatch)

        val rigRecalibOk = rigLegacyBad.copy(legacyFileBaselineMm = 14.921)
        assertFalse("14.921 mm constrained file must NOT flag mismatch", rigRecalibOk.hasLegacyBaselineMismatch)

        val rigUserOverride = rigLegacyBad.copy(userBaselineOverrideMm = 15.10, legacyFileBaselineMm = 14.921)
        assertTrue(rigUserOverride.hasUserBaselineOverride)
        assertEquals(0.01510, rigUserOverride.protectedBaselineMeters, 1e-12)
        assertFalse("14.921 vs 15.10 is 1.18% (< 2% threshold)", rigUserOverride.hasLegacyBaselineMismatch)
        val rigUserMismatch = rigUserOverride.copy(userBaselineOverrideMm = 16.00)
        assertTrue("14.921 vs 16.00 is 6.7% (> 2% threshold) -> must prompt recalibration", rigUserMismatch.hasLegacyBaselineMismatch)
    }

    @Test
    fun mergeUwHighFpsDimsPreserves1920x1440WhenHalHides4x3BehindVendorTable() {
        val publicHighFpsOnly = listOf(1280 to 720, 640 to 480)
        val full4x3At30 = listOf(1920 to 1440, 1440 to 1080, 960 to 720, 640 to 480)
        val merged = StereoCameraRig.mergeUwHighFpsDims(publicHighFpsOnly, full4x3At30)
        assertEquals(1920 to 1440, merged.first())
        assertEquals(
            1920 to 1440,
            StereoCameraRig.pickUwAnalysisDim(merged, StereoCameraRig.UW_MAX_LONG_SIDE),
        )
    }
}
