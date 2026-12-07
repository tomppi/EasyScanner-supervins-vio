package com.rawmechatronics.easyscanner

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.file.Files

class ZuptCalibrationTest {

    private fun sample(
        meanGyro: Double,
        peakGyro: Double,
        accStd: Double,
        cohRate: Double,
        medRate: Double,
        p75Rate: Double,
        tracks: Int = 55,
    ) = ZuptCalibration.MotionSample(meanGyro, peakGyro, accStd, cohRate, medRate, p75Rate, tracks)

    @Test
    fun solvesCleanSeparationWithRealFold5HandheldTremorAndVerySlowCreep() {
        // Real Fold5 handheld stillness: 1.5–3.4 deg/s wrist wobble (0.026–0.059 rad/s, previously
        // starved by the old 0.042 rad/s clamp!) with low coherent flow rate (~1.0–2.8 px/s).
        val still = (0 until 50).map { i ->
            val f = (i % 10) / 9.0
            sample(
                meanGyro = 0.024 + f * 0.034,
                peakGyro = 0.055 + f * 0.065,
                accStd = 0.045 + f * 0.060,
                cohRate = 0.9 + f * 1.9,
                medRate = 2.2 + f * 2.4,
                p75Rate = 3.5 + f * 3.6,
            )
        }
        // Very slow creep (~1 cm/s at 30 cm): straight lateral (~12–18 px/s), Z-creep (~7–10 px/s),
        // and slow arc (~13–19 px/s + 0.07–0.12 rad/s gyro).
        val slowMove = (0 until 60).map { i ->
            val f = (i % 6) / 5.0
            val kind = i % 3 // 0 = straight lateral, 1 = Z in/out, 2 = slow arc
            sample(
                meanGyro = when (kind) {
                    2 -> 0.075 + f * 0.050
                    else -> 0.028 + f * 0.030
                },
                peakGyro = when (kind) {
                    2 -> 0.145 + f * 0.080
                    else -> 0.065 + f * 0.055
                },
                accStd = 0.060 + f * 0.065,
                cohRate = when (kind) {
                    1 -> 7.0 + f * 3.5
                    else -> 12.0 + f * 6.5
                },
                medRate = when (kind) {
                    1 -> 8.2 + f * 4.0
                    else -> 13.0 + f * 7.0
                },
                p75Rate = when (kind) {
                    1 -> 11.5 + f * 5.0
                    else -> 17.5 + f * 9.0
                },
            )
        }

        val out = ZuptCalibration.solve(still, slowMove, nowMs = 123456L)
        assertTrue("Expected Ok, got $out", out is ZuptCalibration.SolveOutcome.Ok)
        val cfg = (out as ZuptCalibration.SolveOutcome.Ok).config
        assertTrue("Expected ZUPT enabled, got ${cfg.summary()} | ${cfg.note}", cfg.enabled)
        assertTrue(cfg.calibrated)
        assertTrue("Expected full ZUPT (sigmaPos > 0), got ${cfg.sigmaPosM}", cfg.sigmaPosM > 0.0)
        assertTrue("Expected >= 85% still lock, got ${cfg.stillLockPct}%", cfg.stillLockPct >= 85.0)
        assertTrue("Expected <= 2% slow-creep FP, got ${cfg.slowMoveFalseTriggerPct}%", cfg.slowMoveFalseTriggerPct <= 2.0)
        assertTrue("Expected diagnostics populated", cfg.diagnostics.contains("still("))
        // Straight constant-velocity slow creep (even with handheld-still gyro!) must NOT trigger ZUPT.
        assertFalse(cfg.triggers(sample(0.030, 0.070, 0.06, 12.5, 13.8, 18.0)))
        // Slow Z-creep (~1 cm/s closer/back) must NOT trigger ZUPT.
        assertFalse(cfg.triggers(sample(0.032, 0.072, 0.06, 7.5, 8.8, 12.0)))
        // Real handheld hold still (with 2.8 deg/s = 0.049 rad/s wrist wobble!) MUST trigger ZUPT.
        assertTrue(cfg.triggers(sample(0.049, 0.105, 0.085, 1.8, 3.4, 5.4)))
    }

    @Test
    fun disablesPoseClampOrZuptWhenHandTremorOverlapsUltraSlowCreep() {
        val shakyStill = (0 until 30).map { i ->
            val j = (i % 6) * 0.8
            sample(0.030 + j * 0.005, 0.075 + j * 0.01, 0.09, 4.0 + j, 6.0 + j * 1.2, 9.0 + j * 1.5)
        }
        val overlappingSlowMove = (0 until 30).map { i ->
            val j = (i % 6) * 0.8
            sample(0.028 + j * 0.005, 0.070 + j * 0.01, 0.08, 4.8 + j, 7.0 + j * 1.2, 10.5 + j * 1.5)
        }
        val out = ZuptCalibration.solve(shakyStill, overlappingSlowMove)
        assertTrue("Expected Ok with safe fallback, got $out", out is ZuptCalibration.SolveOutcome.Ok)
        val cfg = (out as ZuptCalibration.SolveOutcome.Ok).config
        assertEquals("Pose clamp must be disabled under overlap", 0.0, cfg.sigmaPosM, 1e-9)
        assertTrue("Slow-creep FP must stay <= 2%, got ${cfg.slowMoveFalseTriggerPct}%", cfg.slowMoveFalseTriggerPct <= 2.0)
    }

    @Test
    fun rejectsIndistinguishableNoMotionCalibration() {
        val identical = (0 until 25).map { sample(0.020, 0.050, 0.04, 1.8, 3.2, 5.0) }
        val out = ZuptCalibration.solve(identical, identical)
        assertTrue(out is ZuptCalibration.SolveOutcome.Failed)
    }

    @Test
    fun roundTripsV2JsonAndIgnoresLegacyV1DisabledFile() {
        val dir = Files.createTempDirectory("zupt-calib-test").toFile()
        try {
            // Legacy v1 file with enabled=false from old single-frame pixel calibration must be ignored.
            File(dir, ZuptCalibration.FILE_NAME).writeText(
                """{"version":1,"enabled":false,"calibrated":true,"max_mean_gyro_radps":0.042,"max_flow_med_px":0.40}"""
            )
            val migrated = ZuptCalibration.load(dir)
            assertTrue("Legacy v1 disabled file should fall back to enabled v2 defaults", migrated.enabled)
            assertFalse("Legacy v1 file should not mark v2 calibrated", migrated.calibrated)

            val cfg = ZuptCalibration.Config(
                enabled = true,
                calibrated = true,
                maxMeanGyroRadps = 0.062,
                maxPeakGyroRadps = 0.145,
                maxAccStdMps2 = 0.120,
                maxFlowCohRatePxps = 4.6,
                maxFlowMedRatePxps = 7.4,
                maxFlowP75RatePxps = 11.2,
                sigmaVelMps = 0.015,
                sigmaPosM = 0.006,
                stillCount = 120,
                slowMoveCount = 150,
                stillLockPct = 94.2,
                slowMoveFalseTriggerPct = 0.7,
                note = "Clean separation",
                diagnostics = "still(...) vs move(...)",
                timestampMs = 999L,
            )
            ZuptCalibration.save(dir, cfg)
            val loaded = ZuptCalibration.load(dir)
            assertTrue(loaded.calibrated)
            assertTrue(loaded.enabled)
            assertEquals(cfg.maxMeanGyroRadps, loaded.maxMeanGyroRadps, 1e-6)
            assertEquals(cfg.maxFlowCohRatePxps, loaded.maxFlowCohRatePxps, 1e-6)
            assertEquals(cfg.maxFlowP75RatePxps, loaded.maxFlowP75RatePxps, 1e-6)
            assertEquals(cfg.stillLockPct, loaded.stillLockPct, 1e-3)
            assertEquals(cfg.diagnostics, loaded.diagnostics)
            assertTrue(ZuptCalibration.clear(dir))
            assertFalse(ZuptCalibration.load(dir).calibrated)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun respectsStationaryImuNoiseFloorFromKalibrYaml() {
        val yaml = """
            %YAML:1.0
            imu0:
              accelerometer_noise_density: 5.0e-3
              gyroscope_noise_density: 1.0e-3
              update_rate: 400.0
        """.trimIndent()
        val floor = ZuptCalibration.parseImuNoiseYaml(yaml)
        assertTrue(floor != null)
        // sqrt(400) = 20 -> gyro sigma = 0.020 rad/s (minMean = 0.040), acc sigma = 0.100 m/s^2 (minAcc = 0.150)
        assertEquals(0.020, floor!!.gyroSampleSigmaRadps, 1e-6)
        assertEquals(0.100, floor.accSampleSigmaMps2, 1e-6)
        assertEquals(0.040, floor.minMeanGyroRadps, 1e-6)
        assertEquals(0.150, floor.minAccStdMps2, 1e-6)

        val still = (0 until 30).map { sample(0.012, 0.030, 0.04, 1.4, 2.8, 4.2) }
        val slowMove = (0 until 30).map { sample(0.015, 0.038, 0.05, 11.5, 13.0, 17.0) }
        val out = ZuptCalibration.solve(still, slowMove, imuFloor = floor)
        assertTrue(out is ZuptCalibration.SolveOutcome.Ok)
        val cfg = (out as ZuptCalibration.SolveOutcome.Ok).config
        assertTrue("Expected meanGyro >= 0.040 from IMU floor, got ${cfg.maxMeanGyroRadps}", cfg.maxMeanGyroRadps >= 0.040 - 1e-9)
        assertTrue("Expected accStd >= 0.150 from IMU floor, got ${cfg.maxAccStdMps2}", cfg.maxAccStdMps2 >= 0.150 - 1e-9)
    }

    @Test
    fun sensitivityScaleUpdatesLiveThresholdsBlockingReasonsAndPersistsWithoutCompounding() {
        val dir = Files.createTempDirectory("zupt-sens-test").toFile()
        try {
            val base = ZuptCalibration.Config(
                enabled = true,
                calibrated = true,
                maxMeanGyroRadps = 0.050,
                maxPeakGyroRadps = 0.120,
                maxAccStdMps2 = 0.140,
                maxFlowCohRatePxps = 5.0,
                maxFlowMedRatePxps = 8.0,
                maxFlowP75RatePxps = 12.0,
                sensitivityScale = 1.0,
            )
            val sBorderline = sample(0.055, 0.110, 0.08, 6.0, 7.5, 10.0)
            assertFalse(base.triggers(sBorderline))
            assertEquals("flow+gyro", base.blockingReasons(sBorderline))

            val looser = base.copy(sensitivityScale = 1.50)
            assertTrue(looser.triggers(sBorderline))
            assertEquals("", looser.blockingReasons(sBorderline))
            val eff = looser.resolved()
            assertEquals(0.075, eff.maxMeanGyroRadps, 1e-6)
            assertEquals(7.5, eff.maxFlowCohRatePxps, 1e-6)

            // Live re-evaluation on recorded samples reflects slider shift without mutating base thresholds.
            val still = List(20) { sBorderline }
            val move = List(20) { sample(0.060, 0.150, 0.09, 14.0, 16.0, 22.0) }
            val evalStrict = base.reEvaluate(still, move)
            val evalLoose = looser.reEvaluate(still, move)
            assertEquals(0.0, evalStrict.stillLockPct, 1e-3)
            assertEquals(100.0, evalLoose.stillLockPct, 1e-3)
            assertEquals(0.0, evalLoose.slowMoveFalseTriggerPct, 1e-3)

            // Save + load preserves unscaled base + sensitivityScale cleanly.
            val manualLoose = evalLoose.copy(autoAdjust = false)
            ZuptCalibration.save(dir, manualLoose)
            val loaded = ZuptCalibration.load(dir)
            assertFalse(loaded.autoAdjust)
            assertEquals(1.50, loaded.sensitivityScale, 1e-6)
            assertEquals(0.050, loaded.maxMeanGyroRadps, 1e-6)
            assertEquals(7.5, loaded.effectiveFlowCohRatePxps(), 1e-6)
            assertTrue(loaded.summary().contains("1.50×"))

            // Fine adjustments hit exact effective values and preserve ratios + IMU floor.
            val floor = ZuptCalibration.ImuNoiseFloor(
                gyroSampleSigmaRadps = 0.015, // minMean = 0.030 rad/s (~1.72 deg/s)
                accSampleSigmaMps2 = 0.080,   // minAcc = 0.120 m/s^2
                updateRateHz = 400.0,
            )
            val fineFlow = loaded.withEffectiveFlowCohRate(9.0, floor)
            assertEquals(9.0, fineFlow.effectiveFlowCohRatePxps(), 1e-6)
            assertTrue(fineFlow.effectiveFlowMedRatePxps() > 9.0)
            assertTrue(fineFlow.effectiveFlowP75RatePxps() > fineFlow.effectiveFlowMedRatePxps())
            assertEquals(1.50, fineFlow.sensitivityScale, 1e-6)

            val fineGyroClamped = fineFlow.withEffectiveMeanGyroDeg(0.5, floor)
            assertEquals(0.030, fineGyroClamped.effectiveMeanGyroRadps(floor), 1e-6)

            val fineGyroHigh = fineFlow.withEffectiveMeanGyroDeg(5.0, floor)
            assertEquals(5.0 * Math.PI / 180.0, fineGyroHigh.effectiveMeanGyroRadps(floor), 1e-4)

            val fineAccClamped = fineGyroHigh.withEffectiveAccStd(0.05, floor)
            assertEquals(0.120, fineAccClamped.effectiveAccStdMps2(floor), 1e-6)
            val fineAccHigh = fineGyroHigh.withEffectiveAccStd(0.28, floor)
            assertEquals(0.28, fineAccHigh.effectiveAccStdMps2(floor), 1e-6)

            // Save + reload fine-adjusted config keeps exact effective values.
            ZuptCalibration.save(dir, fineAccHigh)
            val reloaded = ZuptCalibration.load(dir)
            assertEquals(9.0, reloaded.effectiveFlowCohRatePxps(), 1e-5)
            assertEquals(5.0 * Math.PI / 180.0, reloaded.effectiveMeanGyroRadps(floor), 1e-4)
            assertEquals(0.28, reloaded.effectiveAccStdMps2(floor), 1e-5)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun vioOdometerIsStrictlyMonotonicPast4000FramesAndResetsCleanly() {
        val odom = VioOdometer()
        var ts = 0.0
        val dt = 1.0 / 60.0
        // Move 1 mm per frame for 500 frames (0.500 m), then hold still for 4,500 frames (> 4,000 cap).
        for (i in 0..500) {
            odom.addPoint(i * 0.001, 0.0, 0.0, ts)
            ts += dt
        }
        var prev = odom.totalMeters()
        for (i in 0 until 4500) {
            odom.addPoint(0.500, 0.0, 0.0, ts)
            ts += dt
            assertTrue("Odometer must never decrease", odom.totalMeters() >= prev)
            prev = odom.totalMeters()
        }
        assertEquals(0.500, odom.totalMeters(), 1e-4)
        // Non-finite samples are safely ignored.
        odom.addPoint(Double.NaN, 0.0, 0.0, ts)
        assertEquals(0.500, odom.totalMeters(), 1e-4)
        // Reset clears accumulator and filter state cleanly while preserving calibrated IMU floor.
        odom.configureFromImuNoise(accSampleSigmaMps2 = 0.10, gyroSampleSigmaRadps = 0.01, leverArmM = 0.05)
        val floorBeforeReset = odom.imuNoiseFloorMeters()
        odom.reset()
        assertEquals(0.0, odom.totalMeters(), 1e-9)
        assertEquals(floorBeforeReset, odom.imuNoiseFloorMeters(), 1e-9)
        ts = 0.0
        odom.addPoint(10.0, 20.0, 30.0, ts)
        assertEquals(0.0, odom.totalMeters(), 1e-9)
        // Sustained displacement settles cleanly to the exact 5 mm step with zero overshoot.
        for (i in 1..240) {
            ts += dt
            odom.addPoint(10.003, 20.004, 30.0, ts)
        }
        assertEquals(0.005, odom.totalMeters(), 1e-4)
    }

    @Test
    fun vioOdometerCalibratedFloorSuppressesStationaryJitterAndAdaptsOnline() {
        val quiet = VioOdometer()
        quiet.configureFromImuNoise(accSampleSigmaMps2 = 0.022, gyroSampleSigmaRadps = 0.003, leverArmM = 0.04)
        val noisy = VioOdometer()
        noisy.configureFromImuNoise(accSampleSigmaMps2 = 0.110, gyroSampleSigmaRadps = 0.020, leverArmM = 0.04)
        assertTrue(
            "Noisier calibrated IMU should yield a higher position noise floor",
            noisy.imuNoiseFloorMeters() > quiet.imuNoiseFloorMeters() * 2.0,
        )

        // 10 s of 60 Hz stationary 0.35 mm/axis Gaussian jitter: raw > 400 mm, KF suppresses > 25x.
        val odom = VioOdometer()
        odom.configureFromImuNoise(accSampleSigmaMps2 = 0.044, gyroSampleSigmaRadps = 0.0066, leverArmM = 0.04)
        val rng = java.util.Random(42L)
        var rawM = 0.0
        var prevX = Double.NaN; var prevY = Double.NaN; var prevZ = Double.NaN
        for (i in 0 until 600) {
            val x = rng.nextGaussian() * 0.00035
            val y = rng.nextGaussian() * 0.00035
            val z = rng.nextGaussian() * 0.00035
            if (prevX.isFinite()) {
                val dx = x - prevX; val dy = y - prevY; val dz = z - prevZ
                rawM += kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
            }
            prevX = x; prevY = y; prevZ = z
            odom.addPoint(x, y, z, i / 60.0)
        }
        assertTrue("Expected > 350 mm raw jitter, got ${rawM * 1000.0} mm", rawM > 0.350)
        assertTrue(
            "Expected KF odometer < 15 mm under 0.35 mm jitter, got ${odom.totalMeters() * 1000.0} mm",
            odom.totalMeters() < 0.015,
        )

        // 10 s of 30 Hz noisy visual chatter (1.5 mm/axis): online 2nd-diff estimator rises above IMU floor.
        odom.reset()
        var rawNoisyM = 0.0
        prevX = Double.NaN
        for (i in 0 until 300) {
            val x = rng.nextGaussian() * 0.0015
            val y = rng.nextGaussian() * 0.0015
            val z = rng.nextGaussian() * 0.0015
            if (prevX.isFinite()) {
                val dx = x - prevX; val dy = y - prevY; val dz = z - prevZ
                rawNoisyM += kotlin.math.sqrt(dx * dx + dy * dy + dz * dz)
            }
            prevX = x; prevY = y; prevZ = z
            odom.addPoint(x, y, z, i / 30.0)
        }
        assertTrue(
            "Online jitter sigma should adapt upward above calibrated floor (got ${odom.currentNoiseSigmaMeters() * 1000.0} mm)",
            odom.currentNoiseSigmaMeters() > 0.0011,
        )
        assertTrue(
            "Expected > 10x suppression on 1.5 mm chatter (raw=${rawNoisyM * 1000.0} mm, kf=${odom.totalMeters() * 1000.0} mm)",
            odom.totalMeters() < rawNoisyM / 10.0,
        )
    }

    @Test
    fun vioOdometerHasZeroDeadbandForSlowDriftAndAccurateFastCorners() {
        // 1. Pure 1.0 mm/s slow drift over 10 s (0.0167 mm/frame at 60 Hz, true = 10.0 mm): ZERO deadband!
        val driftOdom = VioOdometer()
        for (i in 0..600) {
            driftOdom.addPoint(0.001 * (i / 60.0), 0.0, 0.0, i / 60.0)
        }
        assertTrue(
            "1 mm/s slow drift must pass through honestly (got ${driftOdom.totalMeters() * 1000.0} mm of 10 mm)",
            driftOdom.totalMeters() in 0.0090..0.0102,
        )

        // 2. 2.0 mm/s slow drift over 10 s (true = 20.0 mm) WITH 0.35 mm 60 Hz jitter on top.
        val noisyDriftOdom = VioOdometer()
        val rng = java.util.Random(7L)
        for (i in 0..600) {
            val t = i / 60.0
            noisyDriftOdom.addPoint(
                0.002 * t + rng.nextGaussian() * 0.00035,
                rng.nextGaussian() * 0.00035,
                rng.nextGaussian() * 0.00035,
                t,
            )
        }
        assertTrue(
            "2 mm/s drift + 0.35 mm jitter should stay close to 20 mm (got ${noisyDriftOdom.totalMeters() * 1000.0} mm)",
            noisyDriftOdom.totalMeters() in 0.017..0.025,
        )

        // 3. Fast 400 mm square scan (4 x 100 mm @ 80 mm/s) with sharp 90-deg turns, pauses, and 0.35 mm jitter.
        val squareOdom = VioOdometer()
        var t = 0.0
        val dt = 1.0 / 60.0
        var x = 0.0
        var y = 0.0
        val segs = listOf(
            Triple(0.08, 0.0, 1.25), Triple(0.0, 0.0, 0.5),
            Triple(0.0, 0.08, 1.25), Triple(0.0, 0.0, 0.5),
            Triple(-0.08, 0.0, 1.25), Triple(0.0, 0.0, 0.5),
            Triple(0.0, -0.08, 1.25), Triple(0.0, 0.0, 1.0),
        )
        for ((vx, vy, dur) in segs) {
            val steps = kotlin.math.round(dur / dt).toInt()
            for (s in 0 until steps) {
                x += vx * dt
                y += vy * dt
                t += dt
                squareOdom.addPoint(
                    x + rng.nextGaussian() * 0.00035,
                    y + rng.nextGaussian() * 0.00035,
                    rng.nextGaussian() * 0.00035,
                    t,
                )
            }
        }
        assertTrue(
            "400 mm square scan should stay within 15 mm of true path (got ${squareOdom.totalMeters() * 1000.0} mm)",
            squareOdom.totalMeters() in 0.385..0.415,
        )
    }

    @Test
    fun reportsAnchorBlockingReasonAndScalesAnchorLimit() {
        val cfg = ZuptCalibration.Config(maxFlowCohRatePxps = 5.5, sensitivityScale = 1.0)
        assertEquals(2.475, cfg.effectiveMaxAnchorDispPx(), 1e-3)
        val broken = ZuptCalibration.MotionSample(
            meanGyroRadps = 0.015, peakGyroRadps = 0.035, accStdMps2 = 0.04,
            flowCohRatePxps = 2.0, flowMedRatePxps = 3.0, flowP75RatePxps = 4.5,
            flowCount = 45, zuptActive = false, zuptWeight = 0.0,
            sceneDepthM = 0.30, visSpeedMps = 0.0014,
            anchorDispPx = 2.6, anchorActive = true, anchorBroken = true,
        )
        assertEquals("anchor", cfg.blockingReasons(broken))
    }

    @Test
    fun migratesLegacyV2ManualFileToV3AutoAdjustAndUsesLiveAutoLimitsInBlockingReasons() {
        val dir = Files.createTempDirectory("zupt-v3-test").toFile()
        try {
            // Legacy v2 file with ultra-strict manual 1.2/2.0/3.0 px/s must upgrade cleanly to v3 Auto-Adjust.
            File(dir, ZuptCalibration.FILE_NAME).writeText(
                """{"version":2,"enabled":true,"calibrated":true,"max_flow_coh_rate_pxps":1.2,"max_flow_med_rate_pxps":2.0,"max_flow_p75_rate_pxps":3.0}"""
            )
            val migrated = ZuptCalibration.load(dir)
            assertTrue("Upgraded v3 config should enable live Auto-Adjust", migrated.autoAdjust)
            assertTrue(migrated.enabled)
            assertTrue(migrated.summary().startsWith("Auto-Adjust"))

            // When autoAdjust=true, blockingReasons compares against live C++ adapted ceilings, not manual fields.
            val cfgAutoWithStrictManual = migrated.copy(
                autoAdjust = true,
                maxFlowCohRatePxps = 1.2,
                maxFlowMedRatePxps = 2.0,
                maxFlowP75RatePxps = 3.0,
            )
            val stillWithLiveAuto = ZuptCalibration.MotionSample(
                meanGyroRadps = 0.045, peakGyroRadps = 0.095, accStdMps2 = 0.06,
                flowCohRatePxps = 1.8, flowMedRatePxps = 4.2, flowP75RatePxps = 6.5,
                flowCount = 80, zuptActive = true, zuptWeight = 1.0,
                liveMaxMeanGyroRadps = 0.085, liveMaxAccStdMps2 = 0.16,
                liveMaxFlowCohRatePxps = 6.0, liveMaxFlowMedRatePxps = 11.0, liveMaxFlowP75RatePxps = 16.0,
            )
            assertEquals("", cfgAutoWithStrictManual.blockingReasons(stillWithLiveAuto))
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun setEnabledTogglesCleanlyWhilePreservingAutoManualAndSliderState() {
        val dir = Files.createTempDirectory("zupt-toggle-test").toFile()
        try {
            val saved = ZuptCalibration.Config(
                enabled = true,
                autoAdjust = true,
                calibrated = true,
                maxMeanGyroRadps = 0.061,
                maxFlowCohRatePxps = 4.8,
                sigmaVelMps = 0.013,
                sigmaPosM = 0.007,
                sensitivityScale = 1.25,
            )
            ZuptCalibration.save(dir, saved)
            assertTrue(ZuptCalibration.isEnabled(dir))

            val off = ZuptCalibration.setEnabled(dir, false)
            assertFalse(off.enabled)
            assertFalse(ZuptCalibration.isEnabled(dir))
            assertTrue("Disabling ZUPT must preserve autoAdjust", off.autoAdjust)
            assertEquals("Disabling ZUPT must preserve sigmaPosM", 0.007, off.sigmaPosM, 1e-6)
            assertEquals("Disabling ZUPT must preserve sensitivityScale", 1.25, off.sensitivityScale, 1e-6)
            assertTrue("OFF summary should clearly report OFF and saved Auto-Adjust mode",
                off.summary().startsWith("OFF (saved: Auto-Adjust"))
            val quietSample = sample(0.005, 0.010, 0.01, 0.2, 0.4, 0.6)
            assertFalse("Disabled ZUPT must never trigger even on dead-still samples", off.triggers(quietSample))
            assertEquals("ZUPT off", off.blockingReasons(quietSample))

            val backOn = ZuptCalibration.setEnabled(dir, true)
            assertTrue(backOn.enabled)
            assertTrue(ZuptCalibration.isEnabled(dir))
            assertTrue(backOn.autoAdjust)
            assertEquals(0.007, backOn.sigmaPosM, 1e-6)
            assertEquals(1.25, backOn.sensitivityScale, 1e-6)
            assertEquals(0.061, backOn.maxMeanGyroRadps, 1e-6)
            assertEquals(4.8, backOn.maxFlowCohRatePxps, 1e-6)
        } finally {
            dir.deleteRecursively()
        }
    }

    @Test
    fun charucoAutoTuneResultPersistsTunedAutoAdjustParamsAndFormatsScorecard() {
        val dir = Files.createTempDirectory("zupt-autotune-test").toFile()
        try {
            val raw24 = doubleArrayOf(
                1.0, 1.0, 3.8, 0.011, 0.008,
                4.2, 1.4, 0.9, 3.1, 8.7, 240.0,
                12.5, 6.2, 7.8, 22.4,
                7.6, 2.0, 15.2, 17.5,
                15.0, 14.3, 0.0, 18.4, 1.8,
            )
            val res = ZuptCalibration.AutoTuneResult.fromNative(raw24)
            assertTrue(res != null)
            val cfg = res!!.toConfig(ZuptCalibration.Config(), nowMs = 7777L)
            assertTrue(cfg.enabled)
            assertTrue(cfg.autoAdjust)
            assertTrue(cfg.calibrated)
            assertEquals(3.8, cfg.maxFlowCohRatePxps, 1e-6)
            assertEquals(0.011, cfg.sigmaVelMps, 1e-6)
            assertEquals(0.008, cfg.sigmaPosM, 1e-6)
            assertTrue(cfg.summary().contains("ChArUco-Tuned Auto-Adjust"))
            assertTrue(cfg.summary().contains("3.8 px/s"))
            assertTrue(res.scorecard().contains("ZUPT OFF"))
            assertTrue(res.scorecard().contains("TUNED"))

            ZuptCalibration.save(dir, cfg)
            val loaded = ZuptCalibration.load(dir)
            assertTrue(loaded.enabled)
            assertTrue(loaded.autoAdjust)
            assertTrue(loaded.calibrated)
            assertEquals(3.8, loaded.maxFlowCohRatePxps, 1e-6)
            assertEquals(0.011, loaded.sigmaVelMps, 1e-6)
            assertEquals(0.008, loaded.sigmaPosM, 1e-6)
        } finally {
            dir.deleteRecursively()
        }
    }
}
