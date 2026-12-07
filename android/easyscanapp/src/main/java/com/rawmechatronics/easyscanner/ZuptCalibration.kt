package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.File
import java.util.Locale
import kotlin.math.PI
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Calibrates SuperVINS Zero-Velocity Update (ZUPT) thresholds empirically for this exact phone +
 * user via a 5-cycle **Hold Still vs. Very Slow Creep** routine.
 *
 * Only **very slow** scan speeds (~0.5–1.5 cm/s) are captured in the MOVE phases so normal and
 * faster scan speeds are automatically well above the cutoff, guaranteeing ~0% false ZUPT triggers
 * during real handheld laser scanning while still locking truly stationary holds.
 *
 * Version 2 operates on rotation-compensated visual **flow rates** (`px/s`) over a ~0.16 s rolling
 * visual window — specifically coherent 2D + radial scene translation (`flowCohRatePxps`) plus
 * per-feature median and p75 rates (`flowMedRatePxps`, `flowP75RatePxps`) — which cancel single-frame
 * SuperPoint/LightGlue keypoint jitter by ~1/sqrt(N) and stay invariant to `MARGIN_SECOND_NEW`
 * interval duration growth.
 */
object ZuptCalibration {

    const val FILE_NAME = "zupt_calib.json"
    const val FORMAT_VERSION = 3
    const val MIN_SENSITIVITY_SCALE = 0.30
    const val MAX_SENSITIVITY_SCALE = 2.50
    const val CYCLES = 5
    const val STILL_MS = 8000L
    const val SLOW_MOVE_MS = 8000L
    const val EDGE_TRIM_START_MS = 1200L
    const val EDGE_TRIM_END_MS = 500L
    const val MIN_SAMPLES_PER_CLASS = 15
    const val MAX_ALLOWED_FALSE_TRIGGER_RATE = 0.02

    val SLOW_CREEP_PROMPTS = listOf(
        "VERY SLOW creep LEFT (~1 cm/s)",
        "VERY SLOW creep RIGHT (~1 cm/s)",
        "VERY SLOW arc around object (~1 cm/s)",
        "VERY SLOW up / down sweep (~1 cm/s)",
        "VERY SLOW creep closer / back (~1 cm/s)",
    )

    data class MotionSample(
        val meanGyroRadps: Double,
        val peakGyroRadps: Double,
        val accStdMps2: Double,
        val flowCohRatePxps: Double,
        val flowMedRatePxps: Double,
        val flowP75RatePxps: Double,
        val flowCount: Int,
        val zuptActive: Boolean = false,
        val zuptWeight: Double = if (zuptActive) 1.0 else 0.0,
        val sceneDepthM: Double = 0.30,
        val visSpeedMps: Double = 0.0,
        val anchorDispPx: Double = 0.0,
        val anchorActive: Boolean = false,
        val anchorBroken: Boolean = false,
        val liveMaxMeanGyroRadps: Double = 0.0,
        val liveMaxAccStdMps2: Double = 0.0,
        val liveMaxFlowCohRatePxps: Double = 0.0,
        val liveMaxFlowMedRatePxps: Double = 0.0,
        val liveMaxFlowP75RatePxps: Double = 0.0,
    )

    data class Config(
        val enabled: Boolean = true,
        val autoAdjust: Boolean = true,
        val calibrated: Boolean = false,
        val maxMeanGyroRadps: Double = 0.055,
        val maxPeakGyroRadps: Double = 0.130,
        val maxAccStdMps2: Double = 0.16,
        val maxGravErrMps2: Double = 0.45,
        val maxFlowCohRatePxps: Double = 4.5,
        val maxFlowMedRatePxps: Double = 8.0,
        val maxFlowP75RatePxps: Double = 12.0,
        val sigmaVelMps: Double = 0.012,
        val sigmaPosM: Double = 0.007,
        val sensitivityScale: Double = 1.0,
        val stillCount: Int = 0,
        val slowMoveCount: Int = 0,
        val stillLockPct: Double = 0.0,
        val slowMoveFalseTriggerPct: Double = 0.0,
        val note: String = "",
        val diagnostics: String = "",
        val timestampMs: Long = 0L,
    ) {
        fun clampedSensitivity(): Double = sensitivityScale.coerceIn(MIN_SENSITIVITY_SCALE, MAX_SENSITIVITY_SCALE)

        fun effectiveMeanGyroRadps(imuFloor: ImuNoiseFloor? = null): Double =
            (maxMeanGyroRadps * clampedSensitivity()).coerceIn(imuFloor?.minMeanGyroRadps ?: 0.008, 0.22)

        fun effectivePeakGyroRadps(imuFloor: ImuNoiseFloor? = null): Double =
            (maxPeakGyroRadps * clampedSensitivity()).coerceIn(imuFloor?.minPeakGyroRadps ?: 0.020, 0.45)

        fun effectiveAccStdMps2(imuFloor: ImuNoiseFloor? = null): Double =
            (maxAccStdMps2 * clampedSensitivity()).coerceIn(imuFloor?.minAccStdMps2 ?: 0.040, 0.50)

        fun effectiveFlowCohRatePxps(): Double =
            (maxFlowCohRatePxps * clampedSensitivity()).coerceIn(0.6, 40.0)

        fun effectiveFlowMedRatePxps(): Double =
            (maxFlowMedRatePxps * clampedSensitivity()).coerceIn(1.0, 55.0)

        fun effectiveFlowP75RatePxps(): Double =
            (maxFlowP75RatePxps * clampedSensitivity()).coerceIn(1.5, 80.0)

        /** Cumulative depth-normalized displacement limit (30 cm equiv px) matching C++ `ZuptConfig::maxAnchorDispPx()`. */
        fun effectiveMaxAnchorDispPx(): Double =
            (0.45 * effectiveFlowCohRatePxps()).coerceIn(1.5, 4.5)

        /**
         * Returns a copy whose base threshold fields equal the effective thresholds after applying
         * [sensitivityScale] (bounded below by [imuFloor] when available).
         */
        fun resolved(imuFloor: ImuNoiseFloor? = null): Config = copy(
            maxMeanGyroRadps = effectiveMeanGyroRadps(imuFloor),
            maxPeakGyroRadps = effectivePeakGyroRadps(imuFloor),
            maxAccStdMps2 = effectiveAccStdMps2(imuFloor),
            maxFlowCohRatePxps = effectiveFlowCohRatePxps(),
            maxFlowMedRatePxps = effectiveFlowMedRatePxps(),
            maxFlowP75RatePxps = effectiveFlowP75RatePxps(),
            sensitivityScale = 1.0,
        )

        /**
         * Fine-adjust the effective coherent visual flow cutoff ([effCohPxps]) while preserving the
         * calibrated `med / coh` and `p75 / coh` ratios. Rebases [sensitivityScale] to `1.0` only if
         * `eff / sensitivityScale` would exceed safe storage bounds.
         */
        fun withEffectiveFlowCohRate(effCohPxps: Double, imuFloor: ImuNoiseFloor? = null): Config {
            val target = effCohPxps.coerceIn(1.0, 25.0)
            val s = clampedSensitivity()
            val medRatio = (maxFlowMedRatePxps / max(0.5, maxFlowCohRatePxps)).coerceIn(1.10, 2.50)
            val p75Ratio = (maxFlowP75RatePxps / max(0.5, maxFlowCohRatePxps)).coerceIn(1.30, 3.80)
            val rawBase = target / s
            return if (rawBase in 0.5..30.0) {
                val baseMed = (rawBase * medRatio).coerceIn(rawBase * 1.05, 45.0)
                val baseP75 = (rawBase * p75Ratio).coerceIn(baseMed * 1.10, 65.0)
                copy(
                    maxFlowCohRatePxps = rawBase,
                    maxFlowMedRatePxps = baseMed,
                    maxFlowP75RatePxps = baseP75,
                )
            } else {
                val r = resolved(imuFloor)
                val baseMed = (target * medRatio).coerceIn(target * 1.05, 45.0)
                val baseP75 = (target * p75Ratio).coerceIn(baseMed * 1.10, 65.0)
                r.copy(
                    maxFlowCohRatePxps = target,
                    maxFlowMedRatePxps = baseMed,
                    maxFlowP75RatePxps = baseP75,
                )
            }
        }

        /**
         * Fine-adjust the effective mean gyro cutoff ([effMeanDegPerSec] in deg/s) while keeping
         * peak gyro proportional and respecting [imuFloor].
         */
        fun withEffectiveMeanGyroDeg(effMeanDegPerSec: Double, imuFloor: ImuNoiseFloor? = null): Config {
            val minRad = max(0.012, imuFloor?.minMeanGyroRadps ?: 0.012)
            val targetRad = (effMeanDegPerSec * (PI / 180.0)).coerceIn(minRad, 0.180)
            val s = clampedSensitivity()
            val peakRatio = (maxPeakGyroRadps / max(0.005, maxMeanGyroRadps)).coerceIn(1.80, 3.20)
            val rawBase = targetRad / s
            return if (rawBase in 0.008..0.220) {
                val basePeak = (rawBase * peakRatio).coerceIn(max(0.020, imuFloor?.minPeakGyroRadps ?: 0.020) / s, 0.450)
                copy(maxMeanGyroRadps = rawBase, maxPeakGyroRadps = basePeak)
            } else {
                val r = resolved(imuFloor)
                val basePeak = (targetRad * peakRatio).coerceIn(imuFloor?.minPeakGyroRadps ?: 0.020, 0.450)
                r.copy(maxMeanGyroRadps = targetRad, maxPeakGyroRadps = basePeak)
            }
        }

        /**
         * Fine-adjust the effective accelerometer jitter cutoff ([effAccStdMps2] in m/s²) while
         * respecting [imuFloor].
         */
        fun withEffectiveAccStd(effAccStdMps2: Double, imuFloor: ImuNoiseFloor? = null): Config {
            val minAcc = max(0.050, imuFloor?.minAccStdMps2 ?: 0.050)
            val target = effAccStdMps2.coerceIn(minAcc, 0.400)
            val s = clampedSensitivity()
            val rawBase = target / s
            return if (rawBase in 0.040..0.480) {
                copy(maxAccStdMps2 = rawBase)
            } else {
                resolved(imuFloor).copy(maxAccStdMps2 = target)
            }
        }

        fun triggers(s: MotionSample, imuFloor: ImuNoiseFloor? = null): Boolean {
            if (!enabled) return false
            return s.meanGyroRadps < effectiveMeanGyroRadps(imuFloor) &&
                s.peakGyroRadps < effectivePeakGyroRadps(imuFloor) &&
                s.accStdMps2 < effectiveAccStdMps2(imuFloor) &&
                s.flowCohRatePxps < effectiveFlowCohRatePxps() &&
                s.flowMedRatePxps < effectiveFlowMedRatePxps() &&
                s.flowP75RatePxps < effectiveFlowP75RatePxps()
        }

        /** Human-readable list of gates currently preventing ZUPT lock on [s], or empty when locked. */
        fun blockingReasons(s: MotionSample, imuFloor: ImuNoiseFloor? = null): String {
            if (!enabled) return "ZUPT off"
            val useLive = autoAdjust && s.liveMaxFlowCohRatePxps > 0.0
            val limGyro = if (useLive && s.liveMaxMeanGyroRadps > 0.0) s.liveMaxMeanGyroRadps else effectiveMeanGyroRadps(imuFloor)
            val limPeak = if (useLive && s.liveMaxMeanGyroRadps > 0.0) (s.liveMaxMeanGyroRadps * 2.1).coerceIn(0.070, 0.240) else effectivePeakGyroRadps(imuFloor)
            val limAcc = if (useLive && s.liveMaxAccStdMps2 > 0.0) s.liveMaxAccStdMps2 else effectiveAccStdMps2(imuFloor)
            val limCoh = if (useLive) s.liveMaxFlowCohRatePxps else effectiveFlowCohRatePxps()
            val limMed = if (useLive && s.liveMaxFlowMedRatePxps > 0.0) s.liveMaxFlowMedRatePxps else effectiveFlowMedRatePxps()
            val limP75 = if (useLive && s.liveMaxFlowP75RatePxps > 0.0) s.liveMaxFlowP75RatePxps else effectiveFlowP75RatePxps()
            val limAnc = (0.45 * limCoh).coerceIn(1.8, 5.0)
            val reasons = ArrayList<String>(5)
            if (s.anchorBroken || (s.anchorActive && s.anchorDispPx >= limAnc)) {
                reasons.add("anchor")
            }
            if (s.flowCohRatePxps >= limCoh ||
                s.flowMedRatePxps >= limMed ||
                s.flowP75RatePxps >= limP75
            ) {
                reasons.add("flow")
            }
            if (s.meanGyroRadps >= limGyro ||
                s.peakGyroRadps >= limPeak
            ) {
                reasons.add("gyro")
            }
            if (s.accStdMps2 >= limAcc) {
                reasons.add("acc")
            }
            return reasons.joinToString("+")
        }

        /** Re-evaluate still-lock % and slow-creep FP % on recorded calibration samples for live slider updates. */
        fun reEvaluate(
            stillSamples: List<MotionSample>,
            slowMoveSamples: List<MotionSample>,
            imuFloor: ImuNoiseFloor? = null,
        ): Config {
            val st = stillSamples.filter { it.flowCount >= 10 && isFinite(it) }
            val mv = slowMoveSamples.filter { it.flowCount >= 10 && isFinite(it) }
            if (st.isEmpty() || mv.isEmpty()) return this
            val stRate = st.count { triggers(it, imuFloor) }.toDouble() / st.size.toDouble()
            val fpRate = mv.count { triggers(it, imuFloor) }.toDouble() / mv.size.toDouble()
            return copy(
                stillCount = st.size,
                slowMoveCount = mv.size,
                stillLockPct = (stRate * 1000.0).roundToInt() / 10.0,
                slowMoveFalseTriggerPct = (fpRate * 1000.0).roundToInt() / 10.0,
            )
        }

        fun summary(imuFloor: ImuNoiseFloor? = null): String {
            val savedKind = if (sigmaPosM <= 0.0) "Vel-only" else "Full"
            if (!enabled) {
                val savedSrc = if (autoAdjust) "Auto-Adjust" else "Manual"
                return "OFF (saved: $savedSrc · $savedKind)"
            }
            if (autoAdjust) {
                val posTag = if (sigmaPosM <= 0.0) "Vel-only" else String.format(Locale.US, "σ_p %.0fmm", sigmaPosM * 1000.0)
                val calTag = if (calibrated) "ChArUco-Tuned " else ""
                return String.format(
                    Locale.US,
                    "%sAuto-Adjust (%s · flow ≤%.1f px/s · σ_v %.0fmm/s · %s · live jitter/tremor)",
                    calTag, savedKind, maxFlowCohRatePxps.coerceIn(2.0, 9.0),
                    sigmaVelMps * 1000.0, posTag,
                )
            }
            val gyroDeg = effectiveMeanGyroRadps(imuFloor) * (180.0 / PI)
            val s = clampedSensitivity()
            val scaleTag = if (kotlin.math.abs(s - 1.0) >= 0.025) String.format(Locale.US, " · %.2f×", s) else ""
            return if (calibrated) {
                String.format(
                    Locale.US,
                    "Manual Calibrated (%s%s · gyro ≤%.2f°/s · flow ≤%.1f/%.1f/%.1f px/s · still lock %.0f%% · slow-creep FP %.1f%%)",
                    savedKind, scaleTag, gyroDeg,
                    effectiveFlowCohRatePxps(), effectiveFlowMedRatePxps(), effectiveFlowP75RatePxps(),
                    stillLockPct, slowMoveFalseTriggerPct,
                )
            } else {
                String.format(
                    Locale.US,
                    "Manual (%s%s · gyro ≤%.2f°/s · flow ≤%.1f/%.1f/%.1f px/s)",
                    savedKind, scaleTag, gyroDeg,
                    effectiveFlowCohRatePxps(), effectiveFlowMedRatePxps(), effectiveFlowP75RatePxps(),
                )
            }
        }
    }

    sealed class SolveOutcome {
        data class Ok(val config: Config) : SolveOutcome()
        data class Failed(val reason: String) : SolveOutcome()
    }

    /** Result from closed-loop headless SuperVINS replay auto-tuning against ChArUco optical ground truth. */
    data class AutoTuneResult(
        val bestEnabled: Boolean,
        val bestAutoAdjust: Boolean,
        val bestFlowCohRatePxps: Double,
        val bestSigmaVelMps: Double,
        val bestSigmaPosM: Double,
        val bestAteMm: Double,
        val bestStillDriftMm: Double,
        val bestSlowStepRmsMm: Double,
        val bestMaxSnapMm: Double,
        val bestScoreMm: Double,
        val matchedFrames: Int,
        val offAteMm: Double,
        val offStillDriftMm: Double,
        val offMaxSnapMm: Double,
        val offScoreMm: Double,
        val curAteMm: Double,
        val curStillDriftMm: Double,
        val curMaxSnapMm: Double,
        val curScoreMm: Double,
        val trialsRun: Int,
        val elapsedSec: Double,
        val reboots: Int,
        val spanSec: Double,
        val bestP95StepErrMm: Double,
    ) {
        fun toConfig(base: Config, nowMs: Long = System.currentTimeMillis()): Config {
            val flow = bestFlowCohRatePxps.coerceIn(2.0, 9.0)
            return base.copy(
                enabled = bestEnabled,
                autoAdjust = bestAutoAdjust,
                calibrated = true,
                maxFlowCohRatePxps = flow,
                maxFlowMedRatePxps = (flow * 1.65).coerceIn(6.0, 22.0),
                maxFlowP75RatePxps = (flow * 2.40).coerceIn(9.0, 32.0),
                sigmaVelMps = bestSigmaVelMps.coerceIn(0.006, 0.040),
                sigmaPosM = if (bestSigmaPosM <= 0.0005) 0.0 else bestSigmaPosM.coerceIn(0.003, 0.020),
                sensitivityScale = 1.0,
                note = String.format(
                    Locale.US,
                    "ChArUco Auto-Tuned (%d replays, %.1fs · %d GT frames): ATE %.2fmm · still %.2fmm · maxSnap %.2fmm",
                    trialsRun, elapsedSec, matchedFrames, bestAteMm, bestStillDriftMm, bestMaxSnapMm,
                ),
                diagnostics = String.format(
                    Locale.US,
                    "OFF: ATE %.1f / still %.1f / snap %.1f (score %.1f) | Prev: ATE %.1f / still %.1f / snap %.1f (score %.1f) | Tuned: ATE %.1f / still %.1f / snap %.1f (score %.1f)",
                    offAteMm, offStillDriftMm, offMaxSnapMm, offScoreMm,
                    curAteMm, curStillDriftMm, curMaxSnapMm, curScoreMm,
                    bestAteMm, bestStillDriftMm, bestMaxSnapMm, bestScoreMm,
                ),
                timestampMs = nowMs,
            )
        }

        fun scorecard(): String = String.format(
            Locale.US,
            "ChArUco GT (%d frames, %.1fs · %d Ceres replays in %.1fs)\n" +
                "  ZUPT OFF: ATE %.2fmm · still %.2fmm · snap %.2fmm (score %.1f)\n" +
                "  Previous: ATE %.2fmm · still %.2fmm · snap %.2fmm (score %.1f)\n" +
                "  TUNED:    ATE %.2fmm · still %.2fmm · snap %.2fmm (score %.1f)",
            matchedFrames, spanSec, trialsRun, elapsedSec,
            offAteMm, offStillDriftMm, offMaxSnapMm, offScoreMm,
            curAteMm, curStillDriftMm, curMaxSnapMm, curScoreMm,
            bestAteMm, bestStillDriftMm, bestMaxSnapMm, bestScoreMm,
        )

        companion object {
            fun fromNative(a: DoubleArray): AutoTuneResult? {
                if (a.size < 24 || !a[5].isFinite() || !a[9].isFinite()) return null
                return AutoTuneResult(
                    bestEnabled = a[0] > 0.5,
                    bestAutoAdjust = a[1] > 0.5,
                    bestFlowCohRatePxps = a[2],
                    bestSigmaVelMps = a[3],
                    bestSigmaPosM = a[4],
                    bestAteMm = a[5],
                    bestStillDriftMm = a[6],
                    bestSlowStepRmsMm = a[7],
                    bestMaxSnapMm = a[8],
                    bestScoreMm = a[9],
                    matchedFrames = a[10].roundToInt(),
                    offAteMm = a[11],
                    offStillDriftMm = a[12],
                    offMaxSnapMm = a[13],
                    offScoreMm = a[14],
                    curAteMm = a[15],
                    curStillDriftMm = a[16],
                    curMaxSnapMm = a[17],
                    curScoreMm = a[18],
                    trialsRun = a[19].roundToInt(),
                    elapsedSec = a[20],
                    reboots = a[21].roundToInt(),
                    spanSec = a[22],
                    bestP95StepErrMm = a[23],
                )
            }
        }
    }

    data class ImuNoiseFloor(
        val gyroSampleSigmaRadps: Double,
        val accSampleSigmaMps2: Double,
        val updateRateHz: Double,
    ) {
        val minMeanGyroRadps: Double get() = max(0.012, 2.0 * gyroSampleSigmaRadps).coerceAtMost(0.080)
        val minPeakGyroRadps: Double get() = max(0.030, 4.5 * gyroSampleSigmaRadps).coerceAtMost(0.180)
        val minAccStdMps2: Double get() = max(0.050, 1.5 * accSampleSigmaMps2).coerceAtMost(0.250)
    }

    /**
     * Parse the device's stationary Allan-deviation IMU noise floor from
     * `files/openvins-config/kalibr_imu_chain.yaml` so ZUPT thresholds never fall below the
     * silicon white-noise floor (`sigma_sample = noise_density * sqrt(update_rate)`).
     */
    fun readImuNoiseFloor(filesDir: File): ImuNoiseFloor? {
        val f = File(File(filesDir, "openvins-config"), "kalibr_imu_chain.yaml")
        if (!f.isFile) return null
        return parseImuNoiseYaml(runCatching { f.readText() }.getOrNull() ?: return null)
    }

    fun parseImuNoiseYaml(yaml: String): ImuNoiseFloor? {
        fun num(key: String): Double? {
            val m = Regex("(?m)^\\s*$key\\s*:\\s*([+-]?[0-9]*\\.?[0-9]+(?:[eE][+-]?[0-9]+)?)").find(yaml)
            return m?.groupValues?.get(1)?.toDoubleOrNull()?.takeIf { it.isFinite() && it > 0.0 }
        }
        val gyroNd = num("gyroscope_noise_density") ?: return null
        val accNd = num("accelerometer_noise_density") ?: return null
        val rateHz = (num("update_rate") ?: 400.0).coerceIn(50.0, 2000.0)
        val rt = sqrt(rateHz)
        return ImuNoiseFloor(
            gyroSampleSigmaRadps = gyroNd * rt,
            accSampleSigmaMps2 = accNd * rt,
            updateRateHz = rateHz,
        )
    }

    fun defaultConfig(imuFloor: ImuNoiseFloor? = null): Config {
        if (imuFloor == null) return Config()
        val base = Config()
        return base.copy(
            maxMeanGyroRadps = max(base.maxMeanGyroRadps, imuFloor.minMeanGyroRadps),
            maxPeakGyroRadps = max(base.maxPeakGyroRadps, imuFloor.minPeakGyroRadps),
            maxAccStdMps2 = max(base.maxAccStdMps2, imuFloor.minAccStdMps2),
        )
    }

    fun disabledForCalibration(): Config = Config(enabled = false, autoAdjust = false)

    /**
     * Solve motion-safe ZUPT thresholds from collected Hold-Still vs. Very-Slow-Creep samples,
     * bounded below by the device's stationary IMU silicon noise floor when `kalibr_imu_chain.yaml`
     * is present.
     *
     * Because constant-velocity straight creep has ~0 IMU acceleration/rotation and real handheld
     * stillness has ~1.5–4 deg/s gentle wrist wobble (compensated out of visual flow by gyro),
     * coherent visual optical flow rate (`flowCohRatePxps`, `flowMedRatePxps`, `flowP75RatePxps`)
     * is the primary separator between stillness and ultra-slow scanning.
     */
    fun solve(
        stillSamples: List<MotionSample>,
        slowMoveSamples: List<MotionSample>,
        imuFloor: ImuNoiseFloor? = null,
        nowMs: Long = System.currentTimeMillis(),
    ): SolveOutcome {
        val still = stillSamples.filter { it.flowCount >= 10 && isFinite(it) }
        val move = slowMoveSamples.filter { it.flowCount >= 10 && isFinite(it) }
        if (still.size < MIN_SAMPLES_PER_CLASS || move.size < MIN_SAMPLES_PER_CLASS) {
            return SolveOutcome.Failed(
                "Need at least $MIN_SAMPLES_PER_CLASS valid samples each (got ${still.size} still, ${move.size} slow-creep). " +
                    "Point at a textured tabletop ~25–35 cm away with VIO tracking."
            )
        }

        val stillCoh50 = pct(still.map { it.flowCohRatePxps }, 0.50)
        val stillCoh90 = pct(still.map { it.flowCohRatePxps }, 0.90)
        val moveCoh10 = pct(move.map { it.flowCohRatePxps }, 0.10)
        val moveCoh50 = pct(move.map { it.flowCohRatePxps }, 0.50)
        val stillMed50 = pct(still.map { it.flowMedRatePxps }, 0.50)
        val stillMed90 = pct(still.map { it.flowMedRatePxps }, 0.90)
        val moveMed10 = pct(move.map { it.flowMedRatePxps }, 0.10)
        val moveMed50 = pct(move.map { it.flowMedRatePxps }, 0.50)
        val stillP75_90 = pct(still.map { it.flowP75RatePxps }, 0.90)
        val moveP75_10 = pct(move.map { it.flowP75RatePxps }, 0.10)
        val moveP75_50 = pct(move.map { it.flowP75RatePxps }, 0.50)

        val sMeanGyro50 = pct(still.map { it.meanGyroRadps }, 0.50)
        val sMeanGyro95 = pct(still.map { it.meanGyroRadps }, 0.95)
        val sPeakGyro95 = pct(still.map { it.peakGyroRadps }, 0.95)
        val sAccStd95 = pct(still.map { it.accStdMps2 }, 0.95)
        val mMeanGyro50 = pct(move.map { it.meanGyroRadps }, 0.50)

        val diag = String.format(
            Locale.US,
            "still(n=%d g50/95=%.2f/%.2f°/s coh50/90=%.1f/%.1f med=%.1f/%.1f p75_90=%.1f px/s) vs " +
                "move(n=%d g50=%.2f°/s coh10/50=%.1f/%.1f med=%.1f/%.1f p75_10/50=%.1f/%.1f px/s)",
            still.size, sMeanGyro50 * 180.0 / PI, sMeanGyro95 * 180.0 / PI,
            stillCoh50, stillCoh90, stillMed50, stillMed90, stillP75_90,
            move.size, mMeanGyro50 * 180.0 / PI,
            moveCoh10, moveCoh50, moveMed10, moveMed50, moveP75_10, moveP75_50,
        )

        if (moveCoh50 <= stillCoh50 * 1.08 && moveMed50 <= stillMed50 * 1.08) {
            return SolveOutcome.Failed(
                String.format(
                    Locale.US,
                    "Slow-creep motion wasn't distinguishable from stillness (still coh=%.1f px/s vs move coh=%.1f px/s). " +
                        "Aim at a closer textured surface (~25–35 cm) and ensure steady movement during MOVE phases.",
                    stillCoh50, moveCoh50,
                )
            )
        }

        // 1. Inertial thresholds: set cleanly above BOTH the stationary IMU silicon noise floor
        //    (kalibr_imu_chain.yaml) AND handheld STILL p95 wrist tremor (which can reach 2.5–4.5°/s
        //    on a heavy handheld phone and is compensated out of visual flow by gyro rotation).
        val loMeanGyro = imuFloor?.minMeanGyroRadps ?: 0.014
        val loPeakGyro = imuFloor?.minPeakGyroRadps ?: 0.035
        val loAccStd = imuFloor?.minAccStdMps2 ?: 0.060

        val hiMeanGyro = 0.110 // ~6.3 deg/s
        val hiPeakGyro = 0.240 // ~13.8 deg/s
        val hiAccStd = 0.300

        var maxMeanGyro = max(loMeanGyro, sMeanGyro95 * 1.35).coerceIn(loMeanGyro, hiMeanGyro)
        var maxPeakGyro = max(loPeakGyro, sPeakGyro95 * 1.40).coerceIn(loPeakGyro, hiPeakGyro)
        val maxAccStd = max(loAccStd, sAccStd95 * 1.45).coerceIn(loAccStd, hiAccStd)

        // If slow-creep included slow rotational arcs (gyro > 1.5 * still95), keep gyro cap below them
        // without cutting into the user's own handheld STILL p95 distribution.
        val rotMoves = move.filter { it.meanGyroRadps > sMeanGyro95 * 1.5 }
        if (rotMoves.size >= 8) {
            val rotMean20 = pct(rotMoves.map { it.meanGyroRadps }, 0.20)
            val rotPeak20 = pct(rotMoves.map { it.peakGyroRadps }, 0.20)
            val floorMean = max(loMeanGyro, sMeanGyro95 * 1.05).coerceAtMost(hiMeanGyro)
            val floorPeak = max(loPeakGyro, sPeakGyro95 * 1.05).coerceAtMost(hiPeakGyro)
            if (rotMean20 > sMeanGyro95 * 1.15) {
                maxMeanGyro = min(maxMeanGyro, (sMeanGyro95 + 0.40 * (rotMean20 - sMeanGyro95)).coerceIn(floorMean, hiMeanGyro))
            }
            if (rotPeak20 > sPeakGyro95 * 1.15) {
                maxPeakGyro = min(maxPeakGyro, (sPeakGyro95 + 0.40 * (rotPeak20 - sPeakGyro95)).coerceIn(floorPeak, hiPeakGyro))
            }
        }

        // 2. Coherent visual optical flow-rate thresholds (px/s): primary separator of stillness
        //    vs. ~0.5–1.5 cm/s straight/arc/Z-creep.
        fun visualCutoff(
            stillVals: List<Double>,
            moveVals: List<Double>,
            loClamp: Double,
            hiClamp: Double,
        ): Pair<Double, Boolean> {
            val s90 = pct(stillVals, 0.90)
            val m10 = pct(moveVals, 0.10)
            return if (m10 > s90 * 1.15) {
                val cut = (s90 + 0.35 * (m10 - s90)).coerceIn(loClamp, hiClamp)
                cut to false
            } else {
                val cut = (m10 * 0.88).coerceIn(loClamp, hiClamp)
                cut to true
            }
        }

        var (cutCoh, tightCoh) = visualCutoff(still.map { it.flowCohRatePxps }, move.map { it.flowCohRatePxps }, 1.2, 22.0)
        var (cutMed, tightMed) = visualCutoff(still.map { it.flowMedRatePxps }, move.map { it.flowMedRatePxps }, 2.0, 32.0)
        var (cutP75, tightP75) = visualCutoff(still.map { it.flowP75RatePxps }, move.map { it.flowP75RatePxps }, 3.0, 48.0)
        // Enforce monotone ordering coh <= med <= p75 within bounds.
        cutMed = max(cutMed, cutCoh * 1.10).coerceAtMost(32.0)
        cutP75 = max(cutP75, cutMed * 1.15).coerceAtMost(48.0)

        val tightMargin = tightCoh && tightMed && tightP75

        fun buildCandidate(scale: Double, sigmaPos: Double, enabled: Boolean = true): Config {
            val fCoh = (cutCoh * scale).coerceIn(1.0, 22.0)
            val fMed = max(fCoh * 1.05, cutMed * scale).coerceIn(1.5, 32.0)
            val fP75 = max(fMed * 1.10, cutP75 * scale).coerceIn(2.2, 48.0)
            return Config(
                enabled = enabled,
                autoAdjust = false,
                calibrated = true,
                maxMeanGyroRadps = maxMeanGyro,
                maxPeakGyroRadps = maxPeakGyro,
                maxAccStdMps2 = maxAccStd,
                maxGravErrMps2 = 0.45,
                maxFlowCohRatePxps = fCoh,
                maxFlowMedRatePxps = fMed,
                maxFlowP75RatePxps = fP75,
                sigmaVelMps = 0.015,
                sigmaPosM = sigmaPos,
                stillCount = still.size,
                slowMoveCount = move.size,
                diagnostics = diag,
                timestampMs = nowMs,
            )
        }

        fun falseRate(cfg: Config): Double = move.count { cfg.triggers(it) }.toDouble() / move.size.toDouble()
        fun stillRate(cfg: Config): Double = still.count { cfg.triggers(it) }.toDouble() / still.size.toDouble()

        val initialSigmaPos = if (tightMargin) 0.0 else 0.006
        var bestCfg = buildCandidate(1.0, initialSigmaPos)

        // 3. Empirical false-positive guarantee + still-lock optimization on the user's actual data:
        //    - If slow-creep FP > 2%, tighten visual flow rate via binary search until FP <= 2%.
        //    - If slow-creep FP <= 2% and still lock < 85%, take the tightest scale in [1.0, 1.8]
        //      that improves still lock while strictly maintaining FP <= 2%.
        if (falseRate(bestCfg) > MAX_ALLOWED_FALSE_TRIGGER_RATE) {
            var lo = 0.25
            var hi = 1.0
            var found = buildCandidate(lo, initialSigmaPos)
            for (iter in 0 until 14) {
                val mid = 0.5 * (lo + hi)
                val cand = buildCandidate(mid, initialSigmaPos)
                if (falseRate(cand) <= MAX_ALLOWED_FALSE_TRIGGER_RATE) {
                    found = cand
                    lo = mid
                } else {
                    hi = mid
                }
            }
            bestCfg = found
        } else if (stillRate(bestCfg) < 0.85) {
            var bestStill = stillRate(bestCfg)
            var s = 1.05
            while (s <= 1.801) {
                val cand = buildCandidate(s, initialSigmaPos)
                val fp = falseRate(cand)
                val st = stillRate(cand)
                if (fp <= MAX_ALLOWED_FALSE_TRIGGER_RATE && st > bestStill + 0.015) {
                    bestCfg = cand
                    bestStill = st
                }
                s += 0.05
            }
        }

        var finalFp = falseRate(bestCfg)
        var finalStill = stillRate(bestCfg)
        val note = when {
            finalFp > 0.05 || finalStill < 0.15 -> {
                bestCfg = bestCfg.copy(enabled = false, sigmaPosM = 0.0)
                finalFp = 0.0
                finalStill = 0.0
                "Still tremor overlapped ultra-slow creep; ZUPT disabled for motion safety."
            }
            finalFp > MAX_ALLOWED_FALSE_TRIGGER_RATE || tightMargin || finalStill < 0.50 -> {
                bestCfg = bestCfg.copy(sigmaPosM = 0.0)
                "Tight separation between still tremor and slow creep; using velocity-only ZUPT (no pose clamp)."
            }
            else -> {
                "Clean separation between Hold Still and Very Slow Creep."
            }
        }

        return SolveOutcome.Ok(
            bestCfg.copy(
                stillLockPct = (finalStill * 1000.0).roundToInt() / 10.0,
                slowMoveFalseTriggerPct = (finalFp * 1000.0).roundToInt() / 10.0,
                note = note,
                diagnostics = diag,
            )
        )
    }

    fun save(filesDir: File, cfg: Config) {
        val j = JSONObject()
            .put("version", FORMAT_VERSION)
            .put("enabled", cfg.enabled)
            .put("auto_adjust", cfg.autoAdjust)
            .put("calibrated", cfg.calibrated)
            .put("max_mean_gyro_radps", cfg.maxMeanGyroRadps)
            .put("max_peak_gyro_radps", cfg.maxPeakGyroRadps)
            .put("max_acc_std_mps2", cfg.maxAccStdMps2)
            .put("max_grav_err_mps2", cfg.maxGravErrMps2)
            .put("max_flow_coh_rate_pxps", cfg.maxFlowCohRatePxps)
            .put("max_flow_med_rate_pxps", cfg.maxFlowMedRatePxps)
            .put("max_flow_p75_rate_pxps", cfg.maxFlowP75RatePxps)
            .put("sigma_vel_mps", cfg.sigmaVelMps)
            .put("sigma_pos_m", cfg.sigmaPosM)
            .put("sensitivity_scale", cfg.clampedSensitivity())
            .put("still_count", cfg.stillCount)
            .put("slow_move_count", cfg.slowMoveCount)
            .put("still_lock_pct", cfg.stillLockPct)
            .put("slow_move_fp_pct", cfg.slowMoveFalseTriggerPct)
            .put("note", cfg.note)
            .put("diagnostics", cfg.diagnostics)
            .put("timestamp_ms", cfg.timestampMs)
        val tmp = File(filesDir, "$FILE_NAME.tmp")
        val target = File(filesDir, FILE_NAME)
        tmp.writeText(j.toString(2))
        if (!tmp.renameTo(target)) {
            tmp.copyTo(target, overwrite = true)
            tmp.delete()
        }
    }

    fun load(filesDir: File): Config {
        val imuFloor = readImuNoiseFloor(filesDir)
        val f = File(filesDir, FILE_NAME)
        if (!f.isFile) return defaultConfig(imuFloor)
        return runCatching {
            val j = JSONObject(f.readText())
            // Ignore legacy v1/v2 manual threshold files so upgraded installs start cleanly on
            // v3 live Auto-Adjust (overriding stale manual flow cutoffs).
            if (j.optInt("version", 1) < FORMAT_VERSION) return defaultConfig(imuFloor)
            val def = defaultConfig(imuFloor)
            Config(
                enabled = j.optBoolean("enabled", def.enabled),
                autoAdjust = j.optBoolean("auto_adjust", def.autoAdjust),
                calibrated = j.optBoolean("calibrated", true),
                maxMeanGyroRadps = j.optDouble("max_mean_gyro_radps", def.maxMeanGyroRadps).coerceIn(0.006, 0.22),
                maxPeakGyroRadps = j.optDouble("max_peak_gyro_radps", def.maxPeakGyroRadps).coerceIn(0.015, 0.45),
                maxAccStdMps2 = j.optDouble("max_acc_std_mps2", def.maxAccStdMps2).coerceIn(0.03, 0.48),
                maxGravErrMps2 = j.optDouble("max_grav_err_mps2", def.maxGravErrMps2).coerceIn(0.15, 0.80),
                maxFlowCohRatePxps = j.optDouble("max_flow_coh_rate_pxps", def.maxFlowCohRatePxps).coerceIn(0.5, 30.0),
                maxFlowMedRatePxps = j.optDouble("max_flow_med_rate_pxps", def.maxFlowMedRatePxps).coerceIn(0.8, 45.0),
                maxFlowP75RatePxps = j.optDouble("max_flow_p75_rate_pxps", def.maxFlowP75RatePxps).coerceIn(1.2, 65.0),
                sigmaVelMps = j.optDouble("sigma_vel_mps", def.sigmaVelMps).coerceIn(0.005, 0.05),
                sigmaPosM = j.optDouble("sigma_pos_m", def.sigmaPosM).coerceIn(0.0, 0.02),
                sensitivityScale = j.optDouble("sensitivity_scale", 1.0).coerceIn(MIN_SENSITIVITY_SCALE, MAX_SENSITIVITY_SCALE),
                stillCount = j.optInt("still_count", 0),
                slowMoveCount = j.optInt("slow_move_count", 0),
                stillLockPct = j.optDouble("still_lock_pct", 0.0),
                slowMoveFalseTriggerPct = j.optDouble("slow_move_fp_pct", 0.0),
                note = j.optString("note", ""),
                diagnostics = j.optString("diagnostics", ""),
                timestampMs = j.optLong("timestamp_ms", 0L),
            )
        }.getOrElse { defaultConfig(imuFloor) }
    }

    fun clear(filesDir: File): Boolean {
        val f = File(filesDir, FILE_NAME)
        return f.exists() && f.delete()
    }

    /** Convenience read of the master ZUPT On/Off switch stored in `zupt_calib.json`. */
    fun isEnabled(filesDir: File): Boolean = load(filesDir).enabled

    /**
     * Flip the master ZUPT On/Off switch in `zupt_calib.json` without losing the user's saved
     * Auto/Manual mode, Full/Vel-only setting, or calibrated/fine-tuned slider values.
     */
    fun setEnabled(filesDir: File, enabled: Boolean): Config {
        val updated = load(filesDir).copy(enabled = enabled)
        save(filesDir, updated)
        return updated
    }

    private fun isFinite(s: MotionSample): Boolean =
        s.meanGyroRadps.isFinite() && s.peakGyroRadps.isFinite() && s.accStdMps2.isFinite() &&
            s.flowCohRatePxps.isFinite() && s.flowMedRatePxps.isFinite() && s.flowP75RatePxps.isFinite()

    private fun pct(vals: List<Double>, p: Double): Double {
        if (vals.isEmpty()) return 0.0
        val sorted = vals.sorted()
        val idx = ((sorted.size - 1) * p).roundToInt().coerceIn(0, sorted.lastIndex)
        return sorted[idx]
    }
}
