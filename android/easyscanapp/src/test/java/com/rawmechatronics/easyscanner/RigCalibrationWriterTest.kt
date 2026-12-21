package com.rawmechatronics.easyscanner

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class RigCalibrationWriterTest {

    @get:Rule
    val tmp = TemporaryFolder()

    private fun sampleResult(): RigCalibrationWriter.RigCalibResult {
        val wide = RigCalibrationWriter.CamIntrinsics(
            width = 1920, height = 1440,
            fx = 1341.5, fy = 1337.2, cx = 978.0, cy = 725.4,
            dist = doubleArrayOf(0.039, -0.052, -0.0001, 0.001, 0.0),
            rmsPx = 0.48,
        )
        val uw = RigCalibrationWriter.CamIntrinsics(
            width = 960, height = 720,
            fx = 378.3, fy = 376.9, cx = 475.5, cy = 348.9,
            dist = doubleArrayOf(-0.015, 0.002, -0.003, 0.003, 0.0),
            rmsPx = 0.36,
        )
        // Exact Fold5-like stereo baseline (~15.48 mm)
        val tUwFromWide = doubleArrayOf(
            0.999951, -0.000298, -0.009892, 0.015163,
            0.000381, 0.999965, 0.008392, 0.001004,
            0.009889, -0.008395, 0.999916, -0.002969,
            0.0, 0.0, 0.0, 1.0,
        )
        val tWideFromUw = doubleArrayOf(
            0.999951, 0.000381, 0.009889, -0.015134,
            -0.000298, 0.999965, -0.008395, -0.001025,
            -0.009892, 0.008392, 0.999916, 0.003111,
            0.0, 0.0, 0.0, 1.0,
        )
        val stereo = RigCalibrationWriter.StereoResult(
            tUwFromWide = tUwFromWide,
            tWideFromUw = tWideFromUw,
            baselineMeters = 0.015484,
            relativeAngleDeg = 0.744,
            rmsPx = 0.52,
        )
        val tWideImu = doubleArrayOf(
            0.022527, -0.999743, -0.002666, -0.007862,
            -0.999697, -0.022552, 0.009883, 0.014677,
            -0.009941, 0.002443, -0.999948, 0.005848,
            0.0, 0.0, 0.0, 1.0,
        )
        val tUwImu = doubleArrayOf(
            0.022923, -0.999711, 0.007222, 0.007239,
            -0.999736, -0.022912, 0.001490, 0.015727,
            -0.001325, -0.007255, -0.999973, 0.002677,
            0.0, 0.0, 0.0, 1.0,
        )
        val camImu = RigCalibrationWriter.CamImuResult(
            primaryCam = "uw",
            tWideImu = tWideImu,
            tUwImu = tUwImu,
            tdWideSec = 0.00694,
            tdUwSec = 0.00433,
            rotRmsDeg = 0.31,
            accelRmsMps = 0.14,
            rotPairs = 210,
            accelTriples = 180,
            stereoRotCheckDeg = 0.19,
            bg = doubleArrayOf(0.001, -0.002, 0.0005),
            ba = doubleArrayOf(0.02, -0.01, 0.03),
        )
        val noise = RigCalibrationWriter.ImuNoiseResult(
            accelNd = 1.87e-4,
            gyroNd = 6.00e-5,
            rateHz = 480.8,
            bg0 = doubleArrayOf(0.001, -0.002, 0.0005),
        )
        return RigCalibrationWriter.RigCalibResult(
            wide = wide,
            uw = uw,
            stereo = stereo,
            camImu = camImu,
            imuNoise = noise,
            refFocusDiopters = 3.8,
        )
    }

    @Test
    fun stereoYamlRoundTripsThroughVioCalibrationProfileAndBacksUpExistingFiles() {
        val dir = tmp.newFolder("files")
        val vioDir = File(dir, "openvins-config").apply { mkdirs() }
        // Seed prior calibration files that MUST be preserved in calib-backup-*!
        File(dir, "live_intrinsics.json").writeText("{\"fx\": 666.0}")
        File(dir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE).writeText("{\"bg\":[0,0,0],\"ba\":[0,0,0]}")
        File(vioDir, "kalibr_imucam_chain_stereo.yaml").writeText("# old kalibr\n")

        val res = sampleResult()
        val summary = RigCalibrationWriter.saveAll(dir, res, stamp = "20261205_210000")

        assertTrue(summary.hasStereo)
        assertNotNull("Expected automatic backup directory", summary.backupDir)
        assertEquals("calib-backup-20261205_210000", summary.backupDir!!.name)
        assertEquals("{\"fx\": 666.0}", File(summary.backupDir, "live_intrinsics.json").readText())
        assertEquals(
            "{\"bg\":[0,0,0],\"ba\":[0,0,0]}",
            File(summary.backupDir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE).readText(),
        )
        assertEquals(9, summary.filesWritten.size)
        assertTrue(summary.filesWritten.contains(RigCalibrationWriter.IMU_BIAS_PRIOR_FILE))

        // Verify imu_bias_prior.json persists solved bg/ba cleanly.
        val priorObj = JSONObject(File(dir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE).readText())
        val bgArr = priorObj.getJSONArray("bg")
        val baArr = priorObj.getJSONArray("ba")
        assertEquals(0.001, bgArr.getDouble(0), 1e-9)
        assertEquals(-0.002, bgArr.getDouble(1), 1e-9)
        assertEquals(0.0005, bgArr.getDouble(2), 1e-9)
        assertEquals(0.02, baArr.getDouble(0), 1e-9)
        assertEquals(-0.01, baArr.getDouble(1), 1e-9)
        assertEquals(0.03, baArr.getDouble(2), 1e-9)

        // Verify generated stereo Kalibr YAML parses back cleanly through VioCalibrationProfile!
        val stereoText = File(vioDir, "kalibr_imucam_chain_stereo.yaml").readText()
        val parsed = VioCalibrationProfile.parseStereoKalibrYaml(stereoText)
        assertNotNull("Generated stereo YAML must parse cleanly", parsed)
        assertEquals(960, parsed!!.cam0.width)
        assertEquals(720, parsed.cam0.height)
        assertEquals(670.75, parsed.cam0.fx, 0.05)
        assertEquals(378.3, parsed.cam1.fx, 0.05)
        assertEquals(0.015484, parsed.baselineMeters, 0.0002)
        assertEquals(0.00694, parsed.cam0.timeshiftS, 1e-5)
        assertEquals(0.00433, parsed.cam1.timeshiftS, 1e-5)

        // Verify single-camera YAMLs validate cleanly too!
        assertTrue(VioCalibrationProfile.validate(File(vioDir, "kalibr_imucam_chain.yaml").readText()).ok)
        assertTrue(VioCalibrationProfile.validate(File(vioDir, "kalibr_imucam_chain_uw.yaml").readText()).ok)

        // Verify IMU noise YAML stores physical values with conservative MEMS floors (no 10x/5x over-inflation).
        val imuYaml = File(vioDir, "kalibr_imu_chain.yaml").readText()
        assertTrue("Expected conservative VIO acc noise floor (1.80e-3) in:\n$imuYaml", imuYaml.contains("1.800000e-03"))
        assertTrue("Expected conservative VIO gyro noise floor (1.80e-4) in:\n$imuYaml", imuYaml.contains("1.800000e-04"))

        // Verify human review summary formats cleanly too!
        val review = RigCalibrationWriter.formatReviewSummary(res)
        assertTrue(review.contains("Wide lens"))
        assertTrue(review.contains("Stereo rig"))
        assertTrue(review.contains("Camera ↔ IMU"))

        // Verify 1-tap restore brings back the exact prior files!
        val backups = RigCalibrationWriter.listBackups(dir)
        assertEquals(1, backups.size)
        val restored = RigCalibrationWriter.restoreBackup(dir, backups.first())
        assertEquals(3, restored)
        assertEquals("{\"fx\": 666.0}", File(dir, "live_intrinsics.json").readText())
        assertEquals(
            "{\"bg\":[0,0,0],\"ba\":[0,0,0]}",
            File(dir, RigCalibrationWriter.IMU_BIAS_PRIOR_FILE).readText(),
        )
        assertEquals("# old kalibr\n", File(vioDir, "kalibr_imucam_chain_stereo.yaml").readText())
    }

    @Test
    fun distortionVioSafetyRejectsUltrawideK2BlowupAndAllowsCleanModels() {
        // Exact Fold5 Kalibr 60 Hz UW and Wide models MUST pass!
        val kalibrUw = RigCalibrationWriter.CamIntrinsics(
            width = 960, height = 720,
            fx = 378.27, fy = 376.93, cx = 475.54, cy = 348.92,
            dist = doubleArrayOf(-0.01500, 0.00183, -0.00295, 0.00340, 0.0),
            rmsPx = 0.58,
        )
        assertTrue(RigCalibrationWriter.validateDistortionVioSafe(kalibrUw).first)
        assertTrue(RigCalibrationWriter.cornerDistortionPx960(kalibrUw) < 35.0)

        val k1OnlyUw = RigCalibrationWriter.CamIntrinsics(
            width = 960, height = 720,
            fx = 379.0, fy = 378.0, cx = 478.0, cy = 355.0,
            dist = doubleArrayOf(-0.012, 0.0, 0.0, 0.0, 0.0),
            rmsPx = 0.35,
            distModel = "k1",
            coveragePct = 56.0,
        )
        assertTrue(RigCalibrationWriter.validateDistortionVioSafe(k1OnlyUw).first)

        val kalibrWide = RigCalibrationWriter.CamIntrinsics(
            width = 1920, height = 1440,
            fx = 1341.5, fy = 1337.2, cx = 978.0, cy = 725.4,
            dist = doubleArrayOf(0.03915, -0.05193, -0.00007, 0.00105, 0.0),
            rmsPx = 0.54,
        )
        assertTrue(RigCalibrationWriter.validateDistortionVioSafe(kalibrWide).first)

        // Exact reported broken UW model (k2=+0.1296 -> +304 px corner blowup) MUST be refused!
        val brokenUw = RigCalibrationWriter.CamIntrinsics(
            width = 960, height = 720,
            fx = 380.19, fy = 379.35, cx = 467.62, cy = 360.19,
            dist = doubleArrayOf(-0.05478, 0.12962, 0.00466, -0.00187, 0.0),
            rmsPx = 0.25,
        )
        val (badOk, badReason) = RigCalibrationWriter.validateDistortionVioSafe(brokenUw)
        assertFalse("Expected broken UW k2=+0.130 to be rejected, got ok", badOk)
        assertTrue("Expected broken UW corner warp > 250 px, got ${RigCalibrationWriter.cornerDistortionPx960(brokenUw)}",
            RigCalibrationWriter.cornerDistortionPx960(brokenUw) > 250.0)
        assertTrue("Expected non-monotonic or k2 blowup reason, got: $badReason",
            badReason.contains("non-monotonic") || badReason.contains("k2") || badReason.contains("warp"))

        // Non-monotonic fold-over barrel distortion on UW MUST be refused!
        val foldOverUw = kalibrUw.copy(dist = doubleArrayOf(-0.28, 0.0, 0.0, 0.0, 0.0))
        assertFalse(RigCalibrationWriter.validateDistortionVioSafe(foldOverUw).first)

        // Large tangential drift MUST be refused!
        val badTangential = kalibrUw.copy(dist = doubleArrayOf(-0.015, 0.0, 0.025, 0.0, 0.0))
        assertFalse(RigCalibrationWriter.validateDistortionVioSafe(badTangential).first)

        // saveAll MUST refuse to overwrite disk with broken UW distortion!
        val dir = tmp.newFolder("files_reject")
        val brokenResult = sampleResult().copy(uw = brokenUw)
        var threw = false
        try {
            RigCalibrationWriter.saveAll(dir, brokenResult)
        } catch (e: IllegalArgumentException) {
            threw = e.message?.contains("VIO distortion safety") == true
        }
        assertTrue("Expected saveAll to reject VIO-unsafe UW distortion", threw)
    }

    @Test
    fun imuNoiseStoresPhysicalValuesWithoutOverInflationAndRespectsConservativeFloors() {
        val mems = RigCalibrationWriter.ImuNoiseResult(
            accelNd = 2.5e-3,
            gyroNd = 3.2e-4,
            rateHz = 400.0,
            bg0 = doubleArrayOf(0.0, 0.0, 0.0),
        )
        assertEquals(2.5e-3, mems.vioAccelNd, 1e-12)
        assertEquals(3.2e-4, mems.vioGyroNd, 1e-12)
        val memsYaml = RigCalibrationWriter.formatImuNoiseYaml(mems)
        assertTrue("Expected uninflated 2.500000e-03 in:\n$memsYaml", memsYaml.contains("2.500000e-03"))
        assertTrue("Expected uninflated 3.200000e-04 in:\n$memsYaml", memsYaml.contains("3.200000e-04"))

        val lpfDamped = RigCalibrationWriter.ImuNoiseResult(
            accelNd = 1.87e-4,
            gyroNd = 6.00e-5,
            rateHz = 480.8,
            bg0 = doubleArrayOf(0.0, 0.0, 0.0),
        )
        assertEquals(1.8e-3, lpfDamped.vioAccelNd, 1e-12)
        assertEquals(1.8e-4, lpfDamped.vioGyroNd, 1e-12)

        val nonFinite = RigCalibrationWriter.ImuNoiseResult(
            accelNd = Double.NaN,
            gyroNd = Double.POSITIVE_INFINITY,
            rateHz = 400.0,
            bg0 = doubleArrayOf(0.0, 0.0, 0.0),
        )
        assertEquals(1.8e-3, nonFinite.vioAccelNd, 1e-12)
        assertEquals(1.8e-4, nonFinite.vioGyroNd, 1e-12)
    }

    @Test
    fun vioTuningWriteMsUpdatesAllPresentKalibrChainYamlsIncludingStereoCam0AndCam1() {
        val dir = tmp.newFolder("files_tuning")
        val vioDir = File(dir, "openvins-config")
        RigCalibrationWriter.saveAll(dir, sampleResult(), stamp = "20261206_120000")

        assertTrue("VioTuning.writeMs should update all present chain YAMLs", VioTuning.writeMs(vioDir, 12.5))
        assertEquals(12.5, VioTuning.readMs(vioDir), 1e-6)

        val mainCheck = VioCalibrationProfile.validate(File(vioDir, "kalibr_imucam_chain.yaml").readText())
        val wideCheck = VioCalibrationProfile.validate(File(vioDir, "kalibr_imucam_chain_wide.yaml").readText())
        val uwCheck = VioCalibrationProfile.validate(File(vioDir, "kalibr_imucam_chain_uw.yaml").readText())
        assertTrue(mainCheck.ok)
        assertTrue(wideCheck.ok)
        assertTrue(uwCheck.ok)
        // Base (Wide) moves to 12.5 ms; delta-shift preserves calibrated UW - Wide shutter offset (-2.61 ms).
        val expectedUwMs = 12.5 + (4.33 - 6.94)
        assertEquals(12.5, mainCheck.timeshiftMs, 1e-6)
        assertEquals(12.5, wideCheck.timeshiftMs, 1e-6)
        assertEquals(expectedUwMs, uwCheck.timeshiftMs, 1e-6)

        val stereo = VioCalibrationProfile.parseStereoKalibrYaml(
            File(vioDir, "kalibr_imucam_chain_stereo.yaml").readText(),
        )
        assertNotNull("Updated stereo YAML must still parse cleanly", stereo)
        assertEquals(0.0125, stereo!!.cam0.timeshiftS, 1e-9)
        assertEquals(expectedUwMs * 1e-3, stereo.cam1.timeshiftS, 1e-9)
        assertEquals(0.00433 - 0.00694, stereo.cam1.timeshiftS - stereo.cam0.timeshiftS, 1e-9)
    }

    @Test
    fun imuBiasPriorEnforcesSanityBoundsAndPersistsCameraIdAndPairKey() {
        // Sanity bounds: |bg| < 0.25 rad/s, |ba| < 1.5 m/s^2, all finite.
        assertNotNull(
            RigCalibrationWriter.formatImuBiasPriorJson(
                doubleArrayOf(0.01, -0.02, 0.005),
                doubleArrayOf(0.15, -0.20, 0.10),
            ),
        )
        assertNull(
            RigCalibrationWriter.formatImuBiasPriorJson(
                doubleArrayOf(0.30, 0.0, 0.0),
                doubleArrayOf(0.0, 0.0, 0.0),
            ),
        )
        assertNull(
            RigCalibrationWriter.formatImuBiasPriorJson(
                doubleArrayOf(0.0, 0.0, 0.0),
                doubleArrayOf(1.6, 0.0, 0.0),
            ),
        )
        assertNull(
            RigCalibrationWriter.formatImuBiasPriorJson(
                doubleArrayOf(Double.NaN, 0.0, 0.0),
                doubleArrayOf(0.0, 0.0, 0.0),
            ),
        )

        val dir = tmp.newFolder("files_ids")
        val tagged = sampleResult().copy(
            wideCameraId = "0",
            uwCameraId = "2",
            pairKey = "0:56:2",
        )
        RigCalibrationWriter.saveAll(dir, tagged, stamp = "20261206_150000")

        val wideObj = JSONObject(File(dir, "live_intrinsics.json").readText())
        val uwObj = JSONObject(File(dir, "live_intrinsics_uw.json").readText())
        val stereoObj = JSONObject(File(dir, "stereo_extrinsics.json").readText())
        assertEquals("0", wideObj.getString("camera_id"))
        assertEquals("2", uwObj.getString("camera_id"))
        assertEquals("0:56:2", stereoObj.getString("pair_key"))

        // Verify StereoCameraRig enforces pair_key written by RigCalibrationWriter.
        assertNotNull(StereoCameraRig.loadCalibratedStereoExtrinsics(dir, expectedPairKey = "0:56:2"))
        assertNull(StereoCameraRig.loadCalibratedStereoExtrinsics(dir, expectedPairKey = "0:56:52"))
    }

    @Test
    fun canonicalResolutionAndMigrationNormalizeAllIntrinsicsFilesTo960x720Idempotently() {
        assertEquals(960 to 720, RigCalibrationWriter.canonicalResolution(640, 480))
        assertEquals(960 to 720, RigCalibrationWriter.canonicalResolution(960, 720))
        assertEquals(960 to 720, RigCalibrationWriter.canonicalResolution(1920, 1440))
        assertEquals(960 to 720, RigCalibrationWriter.canonicalResolution(4080, 3060))

        val dir = tmp.newFolder("files_canonical")
        val vioDir = File(dir, "openvins-config").apply { mkdirs() }

        // Seed mixed-resolution files: 1920x1440 live_intrinsics, 640x480 kalibr YAML, 4080x3060 laser_plane, 1920x1440 focus curve.
        File(dir, "live_intrinsics.json").writeText(
            """{"fx":1320.0,"fy":1318.0,"cx":959.5,"cy":719.5,"dist":[0.02,0,0,0,0],"width":1920,"height":1440,"rms_px":0.40,"calibrated":true,"focus_diopters":3.8}""",
        )
        File(dir, "laser_plane.json").writeText(
            """{"n":[-1,0,0],"d":-84.0,"frame":"opencv_camera_mm","k":{"fx":2754.0,"fy":2754.0,"cx":2039.5,"cy":1529.5,"dist":[0,0,0,0,0],"width":4080.0,"height":3060.0}}""",
        )
        File(dir, FocusIntrinsicsModel.FILE_NAME).writeText(
            """{"schema":"easyscanner.wide_focus_curve.v1","ref_focus_diopters":3.8,"focal_length_mm":5.4,"anchors":[{"focus_diopters":1.8,"fx":1310.0,"fy":1308.0,"cx":959.5,"cy":719.5,"width":1920,"height":1440,"rms_px":0.36,"source":"focus_curve"},{"focus_diopters":4.5,"fx":1334.0,"fy":1332.0,"cx":957.5,"cy":719.5,"width":1920,"height":1440,"rms_px":0.48,"source":"focus_curve"}]}""",
        )
        File(vioDir, "kalibr_imucam_chain.yaml").writeText(
            """%YAML:1.0

cam0:
  T_cam_imu:
    - [0.0, -1.0, 0.0, 0.007]
    - [-1.0, 0.0, 0.0, 0.015]
    - [0.0, 0.0, -1.0, 0.002]
    - [0.0, 0.0, 0.0, 1.0]
  camera_model: pinhole
  distortion_coeffs: [-0.012, 0.0, 0.0, 0.0]
  distortion_model: radtan
  intrinsics: [253.07, 253.69, 319.5, 239.5]
  resolution: [640, 480]
  timeshift_cam_imu: 0.0069
# stereo_uw_override
""",
        )

        val migrated = RigCalibrationWriter.canonicalizeExistingFiles(dir)
        assertEquals(4, migrated.size)

        // Verify live_intrinsics.json -> exact 960x720 with pixel-centre math.
        val live = JSONObject(File(dir, "live_intrinsics.json").readText())
        assertEquals(960, live.getInt("width"))
        assertEquals(720, live.getInt("height"))
        assertEquals(660.0, live.getDouble("fx"), 1e-6)
        assertEquals(479.5, live.getDouble("cx"), 1e-6)
        assertEquals(359.5, live.getDouble("cy"), 1e-6)
        assertEquals(0.20, live.getDouble("rms_px"), 1e-6)
        assertEquals(3.8, live.getDouble("focus_diopters"), 1e-6)

        // Verify laser_plane.json embedded k -> exact 960x720.
        val planeK = JSONObject(File(dir, "laser_plane.json").readText()).getJSONObject("k")
        assertEquals(960, planeK.getInt("width"))
        assertEquals(720, planeK.getInt("height"))
        assertEquals(2754.0 * (960.0 / 4080.0), planeK.getDouble("fx"), 1e-6)
        assertEquals(479.5, planeK.getDouble("cx"), 1e-6)
        assertEquals(359.5, planeK.getDouble("cy"), 1e-6)

        // Verify wide_focus_curve.json -> all anchors 960x720.
        val curveArr = JSONObject(File(dir, FocusIntrinsicsModel.FILE_NAME).readText()).getJSONArray("anchors")
        assertEquals(2, curveArr.length())
        for (i in 0 until curveArr.length()) {
            assertEquals(960.0, curveArr.getJSONObject(i).getDouble("width"), 1e-6)
            assertEquals(720.0, curveArr.getJSONObject(i).getDouble("height"), 1e-6)
        }

        // Verify kalibr_imucam_chain.yaml -> 960x720, preserving # stereo_uw_override and timeshift.
        val yaml = File(vioDir, "kalibr_imucam_chain.yaml").readText()
        assertTrue(yaml.contains("resolution: [960, 720]"))
        assertTrue(yaml.contains("# stereo_uw_override"))
        assertTrue(VioCalibrationProfile.validate(yaml).ok)
        val intrLine = yaml.lines().first { it.trim().startsWith("intrinsics:") }
        val intrVals = intrLine.substringAfter("[").substringBefore("]").split(",").map { it.trim().toDouble() }
        assertEquals(253.07 * 1.5, intrVals[0], 1e-5)
        assertEquals(479.5, intrVals[2], 1e-5)
        assertEquals(359.5, intrVals[3], 1e-5)

        // Second pass must be a complete no-op!
        assertTrue("Second migration pass must be empty", RigCalibrationWriter.canonicalizeExistingFiles(dir).isEmpty())
    }

    @Test
    fun saveAllBacksUpAndPrunesStaleFocusCurveWhileKeepingConsistentCurveSynced() {
        val dir = tmp.newFolder("files_focus_sync")
        val curveFile = File(dir, FocusIntrinsicsModel.FILE_NAME)

        // 1. Seed a stale wide_focus_curve.json whose cy disagrees by >5 px with sampleResult()'s cy=361.4.
        val staleCurve = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 650.0, 648.0, 481.0, 368.0, 960.0, 720.0, 0.45, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 658.0, 656.0, 481.2, 368.2, 960.0, 720.0, 0.50, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 668.0, 666.0, 481.5, 368.5, 960.0, 720.0, 0.55, "focus_curve"),
            ),
        )
        assertTrue(staleCurve.saveToFile(curveFile))

        val sum1 = RigCalibrationWriter.saveAll(dir, sampleResult(), stamp = "20261220_120001")
        assertNotNull("Stale focus curve must be backed up before removal", sum1.backupDir)
        assertTrue(
            "Backup folder must contain previous wide_focus_curve.json",
            File(sum1.backupDir!!, FocusIntrinsicsModel.FILE_NAME).isFile,
        )
        assertFalse(
            "Stale wide_focus_curve.json disagreeing with new Full Rig Wide K must be pruned",
            curveFile.exists(),
        )

        // 2. Seed a clean consistent wide_focus_curve.json matching sampleResult()
        //    (960x720 scaled: fx=670.75, fy=668.60, cx=488.75, cy=362.45 @ 3.8 D).
        val goodCurve = FocusIntrinsicsModel(
            refDiopters = 3.8,
            focalLengthMm = 5.4,
            anchors = listOf(
                FocusIntrinsicsModel.Anchor(1.8, 658.5, 656.5, 488.1, 362.0, 960.0, 720.0, 0.40, "focus_curve"),
                FocusIntrinsicsModel.Anchor(3.0, 665.8, 663.8, 488.5, 362.3, 960.0, 720.0, 0.42, "focus_curve"),
                FocusIntrinsicsModel.Anchor(4.5, 675.0, 672.9, 489.0, 362.6, 960.0, 720.0, 0.45, "focus_curve"),
            ),
        )
        assertTrue(goodCurve.saveToFile(curveFile))

        RigCalibrationWriter.saveAll(dir, sampleResult(), stamp = "20261220_120002")
        assertTrue("Consistent tight wide_focus_curve.json must be preserved and synced", curveFile.isFile)
        val reloaded = FocusIntrinsicsModel.load(dir)
        assertTrue("Synced curve must remain empirically active", reloaded.hasEmpiricalCurve)
        assertTrue(
            "Synced curve must include fresh onphone_rig_calib anchor",
            reloaded.anchors.any { it.source == RigCalibrationWriter.SOURCE_TAG },
        )
    }
}
