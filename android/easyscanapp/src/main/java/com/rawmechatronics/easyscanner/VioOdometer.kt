package com.rawmechatronics.easyscanner

import kotlin.math.abs

/**
 * Thread-safe cumulative camera path odometer in metres with a calibrated-floor 3D Kalman filter
 * (zero deadband).
 *
 * Strictly readout-only — never alters live VIO, laser, mesh, or splat poses. Decouples total
 * traveled distance from the fixed 4,000-point minimap breadcrumb ring buffer so the mm readout
 * never ticks downward as older poses roll off the minimap tail.
 *
 * Filtering the 3D position *before* summing Euclidean step lengths lets high-frequency zero-mean
 * IMU/solver jitter cancel instead of rectifying into phantom distance, while steady unidirectional
 * creep or drift (even 1 mm/s) passes through 1:1 with no deadband. Measurement noise `R` is
 * floored by the device's calibrated IMU noise (`kalibr_imu_chain.yaml` + `T_cam_imu` lever arm)
 * and adapted upward online from velocity-immune second differences to cover visual re-linearization
 * chatter. Process noise `Q` boosts smoothly above the 3-DOF chi-square innovation knee so real
 * scanning and sharp corners track with minimal lag and zero overshoot.
 */
internal class VioOdometer {
    companion object {
        internal const val DEFAULT_ACC_SAMPLE_SIGMA_MPS2 = 0.044
        internal const val DEFAULT_GYRO_SAMPLE_SIGMA_RADPS = 0.0066
        internal const val DEFAULT_LEVER_ARM_M = 0.04
        private const val DEFAULT_DT_SEC = 1.0 / 60.0
        private const val MIN_DT_SEC = 0.005
        private const val MAX_DT_SEC = 0.50
        private const val KEYFRAME_HORIZON_SEC = 0.10
        private const val TAU_STILL_SEC = 0.60
        private const val ONLINE_R_TAU_SEC = 0.50
        private const val MAX_ONLINE_SIGMA_M = 0.005
        private const val NIS_KNEE = 3.0
        private const val MAX_Q_BOOST = 6000.0

        /**
         * Propagates calibrated IMU sample noise (`noise_density * sqrt(rate)`) over a typical
         * 0.10 s VIO keyframe-correction horizon using the same effective vibration scaling as
         * `supervins_config.h`.
         */
        internal fun computeImuPositionFloorMeters(
            accSampleSigmaMps2: Double,
            gyroSampleSigmaRadps: Double,
            leverArmM: Double = DEFAULT_LEVER_ARM_M,
        ): Double {
            val accSig = if (accSampleSigmaMps2.isFinite() && accSampleSigmaMps2 > 0.0) {
                accSampleSigmaMps2
            } else {
                DEFAULT_ACC_SAMPLE_SIGMA_MPS2
            }
            val gyrSig = if (gyroSampleSigmaRadps.isFinite() && gyroSampleSigmaRadps > 0.0) {
                gyroSampleSigmaRadps
            } else {
                DEFAULT_GYRO_SAMPLE_SIGMA_RADPS
            }
            val lever = if (leverArmM.isFinite() && leverArmM > 0.0) {
                leverArmM.coerceIn(0.005, 0.25)
            } else {
                DEFAULT_LEVER_ARM_M
            }
            val accEff = (accSig * 3.5).coerceIn(0.12, 0.60)
            val gyrEff = (gyrSig * 0.9).coerceIn(0.003, 0.04)
            val sigAcc = 0.5 * accEff * KEYFRAME_HORIZON_SEC * KEYFRAME_HORIZON_SEC
            val sigGyr = lever * gyrEff * KEYFRAME_HORIZON_SEC
            return kotlin.math.sqrt(sigAcc * sigAcc + sigGyr * sigGyr)
        }
    }

    private val lock = Any()
    @Volatile private var totalM = 0.0
    @Volatile private var sigmaImuFloorM = computeImuPositionFloorMeters(
        DEFAULT_ACC_SAMPLE_SIGMA_MPS2,
        DEFAULT_GYRO_SAMPLE_SIGMA_RADPS,
        DEFAULT_LEVER_ARM_M,
    )
    private var rImuFloor = sigmaImuFloorM * sigmaImuFloorM
    private var rOnline = rImuFloor
    private var initialized = false
    private var px = 0.0
    private var py = 0.0
    private var pz = 0.0
    private var pVar = rImuFloor * 0.05
    private var lastTs = Double.NaN
    private var hasZ1 = false
    private var z1x = 0.0
    private var z1y = 0.0
    private var z1z = 0.0
    private var hasZ2 = false
    private var z2x = 0.0
    private var z2y = 0.0
    private var z2z = 0.0
    private var dt1 = Double.NaN

    fun configureFromImuNoise(
        accSampleSigmaMps2: Double,
        gyroSampleSigmaRadps: Double,
        leverArmM: Double = DEFAULT_LEVER_ARM_M,
    ) {
        val sig = computeImuPositionFloorMeters(accSampleSigmaMps2, gyroSampleSigmaRadps, leverArmM)
        synchronized(lock) {
            sigmaImuFloorM = sig
            rImuFloor = sig * sig
            if (rOnline < rImuFloor) rOnline = rImuFloor
            if (!initialized) pVar = rImuFloor * 0.05
        }
    }

    fun imuNoiseFloorMeters(): Double = sigmaImuFloorM

    fun currentNoiseSigmaMeters(): Double = synchronized(lock) {
        kotlin.math.sqrt(kotlin.math.max(rImuFloor, rOnline))
    }

    fun addPoint(x: Double, y: Double, z: Double, timestampSec: Double = Double.NaN) {
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return
        synchronized(lock) {
            if (!initialized) {
                px = x; py = y; pz = z
                pVar = rImuFloor * 0.05
                rOnline = rImuFloor
                lastTs = if (timestampSec.isFinite()) timestampSec else Double.NaN
                z1x = x; z1y = y; z1z = z
                hasZ1 = true
                hasZ2 = false
                dt1 = Double.NaN
                initialized = true
                return
            }

            val dt = if (timestampSec.isFinite() && lastTs.isFinite()) {
                val rawDt = timestampSec - lastTs
                lastTs = timestampSec
                if (rawDt > 0.0) rawDt.coerceIn(MIN_DT_SEC, MAX_DT_SEC) else MIN_DT_SEC
            } else {
                if (timestampSec.isFinite()) lastTs = timestampSec
                DEFAULT_DT_SEC
            }

            // Velocity-immune 2nd-difference variance estimator for online visual/solver chatter.
            if (hasZ2 && dt1.isFinite() && dt1 > 0.0) {
                val rho = dt / dt1
                val ddx = (x - z1x) - rho * (z1x - z2x)
                val ddy = (y - z1y) - rho * (z1y - z2y)
                val ddz = (z - z1z) - rho * (z1z - z2z)
                val denom = 3.0 * (1.0 + (1.0 + rho) * (1.0 + rho) + rho * rho)
                val rInst = (ddx * ddx + ddy * ddy + ddz * ddz) / denom
                val rCap = kotlin.math.max(9.0 * rOnline, 9.0 * rImuFloor)
                val rInstCapped = kotlin.math.min(rInst, rCap)
                val alphaR = 1.0 - kotlin.math.exp(-dt / ONLINE_R_TAU_SEC)
                rOnline = ((1.0 - alphaR) * rOnline + alphaR * rInstCapped)
                    .coerceIn(0.0, MAX_ONLINE_SIGMA_M * MAX_ONLINE_SIGMA_M)
            }

            if (hasZ1) {
                z2x = z1x; z2y = z1y; z2z = z1z
                hasZ2 = true
            }
            z1x = x; z1y = y; z1z = z
            hasZ1 = true
            dt1 = dt

            val rEff = kotlin.math.max(rImuFloor, rOnline)
            val qdBase = rEff * (dt * dt) / (TAU_STILL_SEC * (TAU_STILL_SEC + dt))

            val pPredBase = pVar + qdBase
            val vx = x - px
            val vy = y - py
            val vz = z - pz
            val nu2 = vx * vx + vy * vy + vz * vz
            val nis = nu2 / (3.0 * (pPredBase + rEff))

            val boost = if (nis > NIS_KNEE) {
                val excess = nis - NIS_KNEE
                (1.0 + 12.0 * excess * excess).coerceAtMost(MAX_Q_BOOST)
            } else {
                1.0
            }

            val pPred = pVar + qdBase * boost
            val k = (pPred / (pPred + rEff)).coerceIn(0.0, 1.0)
            val nx = px + k * vx
            val ny = py + k * vy
            val nz = pz + k * vz
            pVar = (1.0 - k) * pPred

            val step = kotlin.math.sqrt((nx - px) * (nx - px) + (ny - py) * (ny - py) + (nz - pz) * (nz - pz))
            if (step.isFinite()) totalM += step
            px = nx; py = ny; pz = nz
        }
    }

    fun totalMeters(): Double = totalM

    fun reset() {
        synchronized(lock) {
            totalM = 0.0
            initialized = false
            px = 0.0; py = 0.0; pz = 0.0
            pVar = rImuFloor * 0.05
            rOnline = rImuFloor
            lastTs = Double.NaN
            hasZ1 = false
            hasZ2 = false
            dt1 = Double.NaN
        }
    }
}
