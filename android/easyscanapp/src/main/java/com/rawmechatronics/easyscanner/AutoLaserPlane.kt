package com.rawmechatronics.easyscanner

import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Calibration-free online rigid laser-plane solver bootstrapped directly from
 * Wide + Ultrawide stereo laser triangulation.
 *
 * A line laser mounted rigidly on the phone emits one fixed 3D plane `n·X + d = 0`
 * in the Wide camera frame, typically at ~80–150 mm baseline from the Wide lens
 * (6–10× wider than the 15 mm Wide↔Ultrawide stereo baseline). Raw per-pixel
 * 15 mm stereo triangulation has ~10–20 mm/px depth sensitivity, whereas intersecting
 * sub-pixel Wide laser rays against the auto-fitted rigid plane yields <0.2 mm noise
 * with zero ChArUco board calibration.
 *
 * Safety invariants:
 * - Depth-bins incoming stereo samples (20 mm Z buckets) and refuses to lock until
 *   the laser has spanned >= 55 mm in depth across >= 3 buckets (preventing plane tilt
 *   ambiguity from a single flat wall).
 * - Continuously cross-checks locked plane against live stereo points and automatically
 *   unlocks & refits if the laser physically shifts (> 12 mm median drift for 5 checks).
 */
class AutoLaserPlane {

    enum class QualityGrade(val label: String) {
        GOOD("GOOD"),
        FAIR("FAIR"),
        BAD("BAD"),
    }

    data class PlaneModel(
        /** Unit normal of the laser sheet in Wide camera frame (sign chosen so `dMm < 0`). */
        val nx: Double,
        val ny: Double,
        val nz: Double,
        /** Signed plane offset in mm (`n·X + dMm = 0`); `|dMm|` is camera-to-laser baseline. */
        val dMm: Double,
        /** Median absolute point-to-plane residual of inliers (mm). */
        val residualMadMm: Double,
        /** Number of depth-balanced inliers supporting this fit. */
        val inlierCount: Int,
        /** Robust depth span `z90 - z10` (mm) of the observations used to lock the plane. */
        val zSpanMm: Double,
        /** Calibration origin: `"stereo"`, `"vio_surface"`, or `"vio_orbit"`. */
        val source: String = "stereo",
        /** Total candidate laser points evaluated during the fit (`inlierCount / totalPoints` = inlier ratio). */
        val totalPoints: Int = inlierCount,
        /** Number of populated 20 mm depth bins contributing to the fit. */
        val activeBins: Int = 0,
        /** Number of accepted frames contributing to the fit. */
        val framesAccepted: Int = 0,
        /** Robust near depth `z10` (mm) of the observations. */
        val zMinMm: Double = Double.NaN,
        /** Robust far depth `z90` (mm) of the observations. */
        val zMaxMm: Double = Double.NaN,
        /** Robust span along the stripe's long axis (`y90 - y10` for vertical stripe, mm) constraining roll. */
        val ySpanMm: Double = Double.NaN,
        /** Median VIO flat-surface plane MAD (mm) across accepted calibration frames. */
        val surfaceMadMm: Double = Double.NaN,
        /** Max absolute median signed residual across near / mid / far depth thirds (mm; detects VIO bow/drift). */
        val maxBinBiasMm: Double = Double.NaN,
        /** Estimated 1-σ yaw (toe-in) angle uncertainty (deg) accounting for frame correlation. */
        val sigmaYawDeg: Double = Double.NaN,
        /** Estimated 1-σ roll angle uncertainty (deg) accounting for frame correlation. */
        val sigmaRollDeg: Double = Double.NaN,
        /** Estimated 1-σ radial depth bias at 300 mm working distance (mm). */
        val estErr30cmMm: Double = Double.NaN,
        /** Viewing-angle azimuth sweep span around the calibration surface normal (deg, 0–360°). */
        val azimuthSpanDeg: Double = Double.NaN,
        /** End-to-end 3D world-desk reconstruction MAD (mm) verified across all calibration rays. */
        val deskMadMm: Double = Double.NaN,
        /** Epoch milliseconds when this laser plane was calibrated/saved (`0L` = unknown / legacy). */
        val calibratedAtMs: Long = 0L,
    ) {
        val baselineMm: Double get() = abs(dMm)
        val verticalStripe: Boolean get() = abs(nx) >= abs(ny)

        /** True when this plane was calibrated more than [STALE_CALIB_AGE_DAYS] days ago. */
        fun isStale(nowMs: Long = System.currentTimeMillis()): Boolean =
            calibratedAtMs > 0L && (nowMs - calibratedAtMs) > STALE_CALIB_AGE_MS

        /** Whole age in days (`-1` if calibration timestamp is unknown). */
        fun ageDays(nowMs: Long = System.currentTimeMillis()): Int =
            if (calibratedAtMs > 0L && nowMs >= calibratedAtMs) ((nowMs - calibratedAtMs) / 86_400_000L).toInt() else -1

        /** Signed laser-sheet toe-in angle (deg) toward camera optical axis (`atan2(nz, |major|)`). */
        val yawDeg: Double
            get() = Math.toDegrees(atan2(nz, if (verticalStripe) abs(nx) else abs(ny)))

        /** Signed laser-sheet roll angle (deg) around camera optical axis (`atan2(minor, |major|)`). */
        val rollDeg: Double
            get() = Math.toDegrees(atan2(if (verticalStripe) ny else nx, if (verticalStripe) abs(nx) else abs(ny)))

        val inlierFrac: Double
            get() = if (totalPoints > 0) (inlierCount.toDouble() / totalPoints).coerceIn(0.0, 1.0) else 1.0

        fun qualityGrade(): QualityGrade = when (source) {
            SOURCE_VIO_GUIDED_BA -> when {
                !residualMadMm.isFinite() || residualMadMm > 1.5 ||
                    zSpanMm < 110.0 ||
                    (maxBinBiasMm.isFinite() && maxBinBiasMm > 1.6) ||
                    (deskMadMm.isFinite() && deskMadMm > MAX_BAD_DESK_MAD_MM) -> QualityGrade.BAD
                residualMadMm <= 0.9 &&
                    zSpanMm >= 170.0 &&
                    (!maxBinBiasMm.isFinite() || maxBinBiasMm <= 0.9) &&
                    (!estErr30cmMm.isFinite() || estErr30cmMm <= MAX_GOOD_EST_ERR_30CM_MM) &&
                    (!azimuthSpanDeg.isFinite() || azimuthSpanDeg >= 75.0) &&
                    (!deskMadMm.isFinite() || deskMadMm <= MAX_GOOD_DESK_MAD_MM) -> QualityGrade.GOOD
                else -> QualityGrade.FAIR
            }
            SOURCE_VIO_SURFACE -> when {
                !residualMadMm.isFinite() || residualMadMm > 1.5 ||
                    zSpanMm < 130.0 ||
                    (totalPoints > 0 && inlierFrac < 0.68) ||
                    (maxBinBiasMm.isFinite() && maxBinBiasMm > 1.5) ||
                    (estErr30cmMm.isFinite() && estErr30cmMm > MAX_BAD_EST_ERR_30CM_MM) ||
                    (surfaceMadMm.isFinite() && surfaceMadMm > MAX_BAD_SURFACE_MAD_MM) ||
                    (deskMadMm.isFinite() && deskMadMm > MAX_BAD_DESK_MAD_MM) -> QualityGrade.BAD
                residualMadMm <= 0.9 &&
                    zSpanMm >= 200.0 &&
                    (activeBins == 0 || activeBins >= 9) &&
                    (!ySpanMm.isFinite() || ySpanMm >= 100.0) &&
                    (totalPoints == 0 || inlierFrac >= 0.80) &&
                    (!maxBinBiasMm.isFinite() || maxBinBiasMm <= 0.8) &&
                    (!estErr30cmMm.isFinite() || estErr30cmMm <= MAX_GOOD_EST_ERR_30CM_MM) &&
                    (!surfaceMadMm.isFinite() || surfaceMadMm <= MAX_GOOD_SURFACE_MAD_MM) &&
                    (!azimuthSpanDeg.isFinite() || azimuthSpanDeg >= MIN_GOOD_AZIMUTH_SPAN_DEG) &&
                    (!deskMadMm.isFinite() || deskMadMm <= MAX_GOOD_DESK_MAD_MM) -> QualityGrade.GOOD
                else -> QualityGrade.FAIR
            }
            SOURCE_VIO_ORBIT -> when {
                !residualMadMm.isFinite() || residualMadMm > MAX_TRUSTED_VIO_MAD_MM -> QualityGrade.BAD
                residualMadMm <= 1.8 &&
                    (!azimuthSpanDeg.isFinite() || azimuthSpanDeg >= 60.0) -> QualityGrade.GOOD
                else -> QualityGrade.FAIR
            }
            else -> when {
                !residualMadMm.isFinite() || residualMadMm > 1.8 || zSpanMm < 110.0 -> QualityGrade.BAD
                else -> QualityGrade.FAIR
            }
        }

        /** Human-readable list of weak fit metrics explaining a FAIR or BAD verdict. */
        fun weakReasons(): List<String> {
            val out = ArrayList<String>(6)
            when (source) {
                SOURCE_VIO_GUIDED_BA -> {
                    if (zSpanMm < 170.0) out += String.format(Locale.US, "depth span %.0fcm<17cm", zSpanMm * 0.1)
                    if (azimuthSpanDeg.isFinite() && azimuthSpanDeg < 75.0) {
                        out += String.format(Locale.US, "arc %.0f°<75°", azimuthSpanDeg)
                    }
                    if (deskMadMm.isFinite() && deskMadMm > MAX_GOOD_DESK_MAD_MM) {
                        out += String.format(Locale.US, "desk ±%.2fmm", deskMadMm)
                    }
                    if (residualMadMm > 0.9) out += String.format(Locale.US, "MAD %.2fmm", residualMadMm)
                    if (maxBinBiasMm.isFinite() && maxBinBiasMm > 0.9) {
                        out += String.format(Locale.US, "depth bias %.1fmm", maxBinBiasMm)
                    }
                    if (estErr30cmMm.isFinite() && estErr30cmMm > MAX_GOOD_EST_ERR_30CM_MM) {
                        out += String.format(Locale.US, "@30cm ±%.1fmm", estErr30cmMm)
                    }
                }
                SOURCE_VIO_SURFACE -> {
                    if (azimuthSpanDeg.isFinite() && azimuthSpanDeg < MIN_GOOD_AZIMUTH_SPAN_DEG) {
                        out += String.format(Locale.US, "rotate %.0f°<%.0f°", azimuthSpanDeg, MIN_GOOD_AZIMUTH_SPAN_DEG)
                    }
                    if (deskMadMm.isFinite() && deskMadMm > MAX_GOOD_DESK_MAD_MM) {
                        out += String.format(Locale.US, "desk ±%.1fmm", deskMadMm)
                    }
                    if (residualMadMm > 0.9) out += String.format(Locale.US, "MAD %.2fmm", residualMadMm)
                    if (zSpanMm < 200.0) out += String.format(Locale.US, "Z-span %.0fmm<200", zSpanMm)
                    if (activeBins in 1..8) out += "bins $activeBins<9"
                    if (maxBinBiasMm.isFinite() && maxBinBiasMm > 0.8) {
                        out += String.format(Locale.US, "bias %.1fmm", maxBinBiasMm)
                    }
                    if (estErr30cmMm.isFinite() && estErr30cmMm > MAX_GOOD_EST_ERR_30CM_MM) {
                        out += String.format(Locale.US, "@30cm ±%.1fmm", estErr30cmMm)
                    }
                    if (totalPoints > 0 && inlierFrac < 0.80) {
                        out += String.format(Locale.US, "inl %.0f%%", inlierFrac * 100.0)
                    }
                    if (ySpanMm.isFinite() && ySpanMm < 100.0) {
                        out += String.format(Locale.US, "Y-span %.0fmm", ySpanMm)
                    }
                    if (surfaceMadMm.isFinite() && surfaceMadMm > MAX_GOOD_SURFACE_MAD_MM) {
                        out += String.format(Locale.US, "surf %.1fmm", surfaceMadMm)
                    }
                }
                SOURCE_VIO_ORBIT -> {
                    if (residualMadMm > 1.8) out += String.format(Locale.US, "align %.2fmm", residualMadMm)
                    if (azimuthSpanDeg.isFinite() && azimuthSpanDeg < 60.0) {
                        out += String.format(Locale.US, "orbit %.0f°<60°", azimuthSpanDeg)
                    }
                }
                else -> {
                    out += "UW stereo — sweep VIO-surface"
                }
            }
            return out
        }
    }

    data class FitProgress(
        val framesSeen: Int,
        val totalPoints: Int,
        val requiredPoints: Int,
        val activeBins: Int,
        val requiredBins: Int,
        val zSpanMm: Double,
        val requiredSpanMm: Double,
        val locked: PlaneModel?,
    )

    @Volatile
    var lockedPlane: PlaneModel? = null
        private set

    @Volatile
    var lastProgress: FitProgress = FitProgress(
        framesSeen = 0,
        totalPoints = 0,
        requiredPoints = MIN_POINTS_TO_LOCK,
        activeBins = 0,
        requiredBins = MIN_Z_BINS_TO_LOCK,
        zSpanMm = 0.0,
        requiredSpanMm = MIN_Z_SPAN_MM,
        locked = null,
    )
        private set

    private val numBins = ((MAX_Z_MM - MIN_Z_MM) / BIN_WIDTH_MM).toInt()
    private val binPts = Array(numBins) { FloatArray(MAX_PER_BIN * 3) }
    private val binCount = IntArray(numBins)
    private val binCursor = IntArray(numBins)

    private var framesSeen = 0
    private var framesSinceRefine = 0
    private var driftStrikeCount = 0

    @Synchronized
    fun reset() {
        lockedPlane = null
        binCount.fill(0)
        binCursor.fill(0)
        framesSeen = 0
        framesSinceRefine = 0
        driftStrikeCount = 0
        lastProgress = FitProgress(0, 0, MIN_POINTS_TO_LOCK, 0, MIN_Z_BINS_TO_LOCK, 0.0, MIN_Z_SPAN_MM, null)
    }

    /** Seeds a previously locked rigid laser plane (e.g. loaded from disk across app restarts). */
    @Synchronized
    fun seedPlane(model: PlaneModel) {
        val len = sqrt(model.nx * model.nx + model.ny * model.ny + model.nz * model.nz)
        if (!len.isFinite() || len < 1e-6 || !model.dMm.isFinite()) return
        var nx = model.nx / len
        var ny = model.ny / len
        var nz = model.nz / len
        var d = model.dMm / len
        if (d > 0.0) {
            nx = -nx; ny = -ny; nz = -nz; d = -d
        }
        if (!isPhysicallyPlausible(nx, ny, d)) return
        reset()
        val seeded = model.copy(nx = nx, ny = ny, nz = nz, dMm = d)
        lockedPlane = seeded
        lastProgress = FitProgress(
            framesSeen = 0,
            totalPoints = seeded.inlierCount,
            requiredPoints = MIN_POINTS_TO_LOCK,
            activeBins = MIN_Z_BINS_TO_LOCK,
            requiredBins = MIN_Z_BINS_TO_LOCK,
            zSpanMm = seeded.zSpanMm,
            requiredSpanMm = MIN_Z_SPAN_MM,
            locked = seeded,
        )
    }

    private fun isPhysicallyPlausible(nx: Double, ny: Double, dMm: Double): Boolean {
        if (-dMm < MIN_BASELINE_MM || -dMm > MAX_BASELINE_MM) return false
        // A physical line laser mounted vertically or horizontally beside the camera has
        // |nx| >= 0.85 or |ny| >= 0.85; reject wild diagonal garbage fits from false room hits.
        return max(abs(nx), abs(ny)) >= MIN_MAJOR_AXIS_NORMAL
    }

    @Synchronized
    fun loadFromFile(file: File): PlaneModel? {
        if (!file.isFile) return null
        return runCatching {
            val text = file.readText()
            fun num(key: String): Double? {
                val m = Regex(""""$key"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)""").find(text)
                return m?.groupValues?.get(1)?.toDoubleOrNull()
            }
            val nx = num("nx") ?: return null
            val ny = num("ny") ?: return null
            val nz = num("nz") ?: return null
            val dMm = num("d_mm") ?: return null
            val mad = num("residual_mad_mm") ?: 1.5
            val inliers = num("inlier_count")?.toInt() ?: MIN_INLIERS
            val zSpan = num("z_span_mm") ?: MIN_Z_SPAN_MM
            val src = Regex(""""source"\s*:\s*"([^"]+)"""").find(text)?.groupValues?.get(1) ?: "stereo"
            val totalPts = num("total_points")?.toInt() ?: inliers
            val activeBins = num("active_bins")?.toInt() ?: 0
            val framesAcc = num("frames_accepted")?.toInt() ?: 0
            val zMin = num("z_min_mm") ?: Double.NaN
            val zMax = num("z_max_mm") ?: Double.NaN
            val ySpan = num("y_span_mm") ?: Double.NaN
            val surfMad = num("surface_mad_mm") ?: Double.NaN
            val maxBias = num("max_bin_bias_mm") ?: Double.NaN
            val sigYaw = num("sigma_yaw_deg") ?: Double.NaN
            val sigRoll = num("sigma_roll_deg") ?: Double.NaN
            val est30 = num("est_err_30cm_mm") ?: Double.NaN
            val azSpan = num("azimuth_span_deg") ?: Double.NaN
            val deskMad = num("desk_mad_mm") ?: Double.NaN
            val calAtMs = num("calibrated_at_ms")?.toLong()?.takeIf { it > 0L }
                ?: file.lastModified().takeIf { it > 0L }
                ?: 0L
            val m = PlaneModel(
                nx = nx, ny = ny, nz = nz, dMm = dMm,
                residualMadMm = mad, inlierCount = inliers, zSpanMm = zSpan, source = src,
                totalPoints = totalPts, activeBins = activeBins, framesAccepted = framesAcc,
                zMinMm = zMin, zMaxMm = zMax, ySpanMm = ySpan, surfaceMadMm = surfMad,
                maxBinBiasMm = maxBias, sigmaYawDeg = sigYaw, sigmaRollDeg = sigRoll,
                estErr30cmMm = est30, azimuthSpanDeg = azSpan, deskMadMm = deskMad,
                calibratedAtMs = calAtMs,
            )
            seedPlane(m)
            lockedPlane
        }.getOrNull()
    }

    @Synchronized
    fun saveToFile(file: File): Boolean {
        val raw = lockedPlane ?: return false
        val stampedMs = if (raw.calibratedAtMs > 0L) raw.calibratedAtMs else System.currentTimeMillis()
        val p = if (raw.calibratedAtMs == stampedMs) raw else raw.copy(calibratedAtMs = stampedMs).also { lockedPlane = it }
        return runCatching {
            val json = buildString {
                append("{\n")
                append(String.format(Locale.US, "  \"nx\": %.9f,\n", p.nx))
                append(String.format(Locale.US, "  \"ny\": %.9f,\n", p.ny))
                append(String.format(Locale.US, "  \"nz\": %.9f,\n", p.nz))
                append(String.format(Locale.US, "  \"d_mm\": %.6f,\n", p.dMm))
                append(String.format(Locale.US, "  \"baseline_mm\": %.6f,\n", p.baselineMm))
                append(String.format(Locale.US, "  \"yaw_deg\": %.4f,\n", p.yawDeg))
                append(String.format(Locale.US, "  \"roll_deg\": %.4f,\n", p.rollDeg))
                append(String.format(Locale.US, "  \"residual_mad_mm\": %.6f,\n", p.residualMadMm))
                append("  \"inlier_count\": ${p.inlierCount},\n")
                append("  \"total_points\": ${p.totalPoints},\n")
                append("  \"active_bins\": ${p.activeBins},\n")
                append("  \"frames_accepted\": ${p.framesAccepted},\n")
                append(String.format(Locale.US, "  \"z_span_mm\": %.4f,\n", p.zSpanMm))
                if (p.zMinMm.isFinite()) append(String.format(Locale.US, "  \"z_min_mm\": %.2f,\n", p.zMinMm))
                if (p.zMaxMm.isFinite()) append(String.format(Locale.US, "  \"z_max_mm\": %.2f,\n", p.zMaxMm))
                if (p.ySpanMm.isFinite()) append(String.format(Locale.US, "  \"y_span_mm\": %.2f,\n", p.ySpanMm))
                if (p.surfaceMadMm.isFinite()) append(String.format(Locale.US, "  \"surface_mad_mm\": %.4f,\n", p.surfaceMadMm))
                if (p.maxBinBiasMm.isFinite()) append(String.format(Locale.US, "  \"max_bin_bias_mm\": %.4f,\n", p.maxBinBiasMm))
                if (p.sigmaYawDeg.isFinite()) append(String.format(Locale.US, "  \"sigma_yaw_deg\": %.4f,\n", p.sigmaYawDeg))
                if (p.sigmaRollDeg.isFinite()) append(String.format(Locale.US, "  \"sigma_roll_deg\": %.4f,\n", p.sigmaRollDeg))
                if (p.estErr30cmMm.isFinite()) append(String.format(Locale.US, "  \"est_err_30cm_mm\": %.4f,\n", p.estErr30cmMm))
                if (p.azimuthSpanDeg.isFinite()) append(String.format(Locale.US, "  \"azimuth_span_deg\": %.2f,\n", p.azimuthSpanDeg))
                if (p.deskMadMm.isFinite()) append(String.format(Locale.US, "  \"desk_mad_mm\": %.4f,\n", p.deskMadMm))
                append("  \"calibrated_at_ms\": ${p.calibratedAtMs},\n")
                append("  \"quality_grade\": \"${p.qualityGrade().label}\",\n")
                append("  \"source\": \"${p.source}\"\n")
                append("}\n")
            }
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(json)
            if (!tmp.renameTo(file)) {
                file.writeText(json)
                tmp.delete()
            }
            true
        }.getOrDefault(false)
    }

    /**
     * Feeds newly triangulated Wide-frame stereo laser points (`[x0, y0, z0, ...]`, mm)
     * into the depth-binned reservoir, attempts RANSAC lock when depth span is sufficient,
     * and monitors an already-locked plane for physical bumps while idle.
     *
     * When [allowRefit] is `false` (during active scan recording), an already-locked plane is
     * strictly frozen so sweeping onto far walls or reflections can never unlock or alter it mid-scan.
     *
     * When [lowMotion] is `false` (brisk hand motion / non-ZUPT), noisy high-motion stereo frames
     * are skipped once the plane is locked or partially populated, while cold-start frames still
     * ingest immediately so initial fit feedback stays responsive.
     */
    @Synchronized
    fun feedStereoPoints(
        pointsWideMm: FloatArray,
        count: Int,
        allowRefit: Boolean = true,
        lowMotion: Boolean = true,
    ): PlaneModel? {
        val cur = lockedPlane
        // Never overwrite a frozen plane during recording.
        if (cur != null && !allowRefit) return cur
        if (count < 16 || pointsWideMm.size < count * 3) return cur

        if (!lowMotion) {
            if (cur != null) return cur
            if (currentBinPointCount() >= PARTIAL_POPULATION_POINTS) return null
        }

        framesSeen++

        if (cur != null) {
            // A confirmed GOOD VIO plane (Guided BA, VIO-orbit, or VIO-surface) must NEVER be silently wiped
            // back to noisy 15 mm stereo by glossy/reflective idle frames — only explicit Refit Plane clears it.
            if ((cur.source == SOURCE_VIO_GUIDED_BA || cur.source == SOURCE_VIO_ORBIT || cur.source == SOURCE_VIO_SURFACE) &&
                cur.qualityGrade() == QualityGrade.GOOD
            ) {
                return cur
            }
            // Protect accurate VIO-calibrated planes (Guided BA, VIO flat-surface, or VIO-orbit) from biased
            // 15 mm stereo jitter, while still allowing untrusted noisy VIO-fits (> 6 mm MAD) or
            // gross physical remounts (> 55 mm) to unlock cleanly while idle.
            val isVioPlane = cur.source == SOURCE_VIO_GUIDED_BA ||
                cur.source == SOURCE_VIO_ORBIT ||
                cur.source == SOURCE_VIO_SURFACE
            val medErr = medianAbsPlaneError(cur, pointsWideMm, count, minSamples = MIN_DRIFT_SAMPLES)
            val unlockThresh = when {
                !isVioPlane -> DRIFT_UNLOCK_MM
                cur.residualMadMm > UNTRUSTED_VIO_MAD_MM -> DRIFT_UNLOCK_MM
                else -> VIO_GROSS_DRIFT_UNLOCK_MM
            }
            val strikesNeeded = if (isVioPlane && cur.residualMadMm <= UNTRUSTED_VIO_MAD_MM) {
                VIO_DRIFT_STRIKES_TO_UNLOCK
            } else {
                DRIFT_STRIKES_TO_UNLOCK
            }
            if (medErr.isFinite() && medErr > unlockThresh) {
                driftStrikeCount++
                if (driftStrikeCount >= strikesNeeded) {
                    reset()
                    ingestPoints(pointsWideMm, count, maxTake = 80)
                    val solved = trySolveAndUpdate()
                    updateProgressSnapshot()
                    return solved
                }
                return cur
            } else if (medErr.isFinite()) {
                driftStrikeCount = 0
            }
            if (isVioPlane) return cur
            // Gently enrich depth bins and refine periodically while idle to tighten accuracy.
            if (framesSeen % 4 == 0) {
                ingestPoints(pointsWideMm, count, maxTake = 48)
            }
            framesSinceRefine++
            if (framesSinceRefine >= 24) {
                framesSinceRefine = 0
                trySolveAndUpdate(existing = cur)
            }
            updateProgressSnapshot()
            return lockedPlane
        }

        // Not yet locked: accumulate depth-balanced points and attempt RANSAC lock.
        ingestPoints(pointsWideMm, count, maxTake = 80)
        val solved = if (framesSeen >= MIN_FRAMES_TO_LOCK) trySolveAndUpdate() else null
        updateProgressSnapshot()
        return solved
    }

    private fun currentBinPointCount(): Int {
        var total = 0
        for (b in 0 until numBins) total += binCount[b]
        return total
    }

    private fun updateProgressSnapshot() {
        var total = 0
        var activeBins = 0
        var zMin = Double.POSITIVE_INFINITY
        var zMax = Double.NEGATIVE_INFINITY
        for (b in 0 until numBins) {
            val c = binCount[b]
            if (c > 0) {
                total += c
                if (c >= 4) activeBins++
                val arr = binPts[b]
                for (k in 0 until c) {
                    val z = arr[k * 3 + 2].toDouble()
                    if (z < zMin) zMin = z
                    if (z > zMax) zMax = z
                }
            }
        }
        val locked = lockedPlane
        // Preserve seeded stats after loadFromFile/seedPlane when depth bins are still empty (P2-30).
        val effTotal = if (locked != null && total == 0) locked.inlierCount else total
        val effActiveBins = if (locked != null && total == 0) MIN_Z_BINS_TO_LOCK else activeBins
        val span = if (total >= 2 && zMax > zMin) zMax - zMin else (locked?.zSpanMm ?: 0.0)
        lastProgress = FitProgress(
            framesSeen = framesSeen,
            totalPoints = effTotal,
            requiredPoints = MIN_POINTS_TO_LOCK,
            activeBins = effActiveBins,
            requiredBins = MIN_Z_BINS_TO_LOCK,
            zSpanMm = span,
            requiredSpanMm = MIN_Z_SPAN_MM,
            locked = locked,
        )
    }

    /**
     * Intersects undistorted Wide laser stripe pixels `[u0, v0, ...]` with the locked rigid
     * laser plane, returning packed Wide camera-frame 3D points `[x0, y0, z0, ...]` in mm.
     */
    fun triangulateWidePixels(
        widePx: FloatArray,
        wideOffset: Int,
        wideCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        zMinMm: Double = 80.0,
        zMaxMm: Double = 1100.0,
    ): FloatArray? {
        val plane = lockedPlane ?: return null
        return triangulateWidePixelsWithPlane(plane, widePx, wideOffset, wideCount, wideCam, zMinMm, zMaxMm)
    }

    private fun ingestPoints(pts: FloatArray, count: Int, maxTake: Int) {
        val step = max(1, count / maxTake)
        var i = 0
        while (i < count) {
            val x = pts[i * 3]
            val y = pts[i * 3 + 1]
            val z = pts[i * 3 + 2]
            if (x.isFinite() && y.isFinite() && z.isFinite() && z >= MIN_Z_MM && z < MAX_Z_MM) {
                val b = ((z - MIN_Z_MM) / BIN_WIDTH_MM).toInt()
                if (b in 0 until numBins) {
                    val slot = binCursor[b]
                    val arr = binPts[b]
                    arr[slot * 3] = x
                    arr[slot * 3 + 1] = y
                    arr[slot * 3 + 2] = z
                    binCursor[b] = (slot + 1) % MAX_PER_BIN
                    if (binCount[b] < MAX_PER_BIN) binCount[b]++
                }
            }
            i += step
        }
    }

    private fun trySolveAndUpdate(existing: PlaneModel? = null): PlaneModel? {
        var total = 0
        var activeBins = 0
        for (b in 0 until numBins) {
            val c = binCount[b]
            if (c > 0) {
                total += c
                if (c >= 4) activeBins++
            }
        }
        if (total < MIN_POINTS_TO_LOCK || activeBins < MIN_Z_BINS_TO_LOCK) return existing

        val xs = DoubleArray(total)
        val ys = DoubleArray(total)
        val zs = DoubleArray(total)
        var w = 0
        for (b in 0 until numBins) {
            val c = binCount[b]
            val arr = binPts[b]
            for (k in 0 until c) {
                xs[w] = arr[k * 3].toDouble()
                ys[w] = arr[k * 3 + 1].toDouble()
                zs[w] = arr[k * 3 + 2].toDouble()
                w++
            }
        }

        val zSorted = zs.copyOf().also { it.sort() }
        val zSpan = zSorted[(total * 9) / 10] - zSorted[total / 10]
        if (zSpan < MIN_Z_SPAN_MM) return existing

        // Deterministic RANSAC over 3-point hypotheses with large non-collinear triangle area.
        var bestInliers = 0
        var bestNx = 0.0
        var bestNy = 0.0
        var bestNz = 0.0
        var bestD = 0.0
        var rng = 0x5DEECE66DL xor total.toLong()
        fun nextInt(bound: Int): Int {
            rng = (rng * 6364136223846793005L + 1442695040888963407L)
            return ((rng ushr 17) % bound).toInt()
        }

        for (iter in 0 until RANSAC_ITERS) {
            val i0 = nextInt(total)
            val i1 = nextInt(total)
            val i2 = nextInt(total)
            if (i0 == i1 || i1 == i2 || i0 == i2) continue
            val ax = xs[i1] - xs[i0]; val ay = ys[i1] - ys[i0]; val az = zs[i1] - zs[i0]
            val bx = xs[i2] - xs[i0]; val by = ys[i2] - ys[i0]; val bz = zs[i2] - zs[i0]
            val cx = ay * bz - az * by
            val cy = az * bx - ax * bz
            val cz = ax * by - ay * bx
            val area2 = sqrt(cx * cx + cy * cy + cz * cz)
            // Require wide non-degenerate triangle (>= 1500 mm² ≈ 50 mm × 30 mm).
            if (area2 < 1500.0) continue
            var nx = cx / area2
            var ny = cy / area2
            var nz = cz / area2
            var d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
            if (d > 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
            if (!isPhysicallyPlausible(nx, ny, d)) continue
            var cnt = 0
            for (k in 0 until total) {
                if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= RANSAC_INLIER_MM) cnt++
            }
            if (cnt > bestInliers) {
                bestInliers = cnt
                bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
            }
        }
        if (bestInliers < max(MIN_INLIERS, (total * MIN_INLIER_FRACTION).toInt())) return existing

        // Refine on RANSAC inliers with 2 Huber-weighted SVD passes.
        var nx = bestNx; var ny = bestNy; var nz = bestNz; var d = bestD
        val weights = DoubleArray(total)
        for (pass in 0 until 2) {
            val thresh = if (pass == 0) RANSAC_INLIER_MM * 1.4 else RANSAC_INLIER_MM * 1.1
            var wSum = 0.0
            for (k in 0 until total) {
                val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                if (e <= thresh) {
                    val wk = if (e <= HUBER_MM) 1.0 else (HUBER_MM / e)
                    weights[k] = wk
                    wSum += wk
                } else {
                    weights[k] = 0.0
                }
            }
            if (wSum < MIN_INLIERS) return existing
            val fit = fitWeightedPlane(xs, ys, zs, weights, total) ?: return existing
            nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            if (d > 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
        }

        if (!isPhysicallyPlausible(nx, ny, d)) return existing

        val errs = DoubleArray(total)
        var inlierCnt = 0
        for (k in 0 until total) {
            val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
            if (e <= RANSAC_INLIER_MM * 1.2) {
                errs[inlierCnt++] = e
            }
        }
        if (inlierCnt < max(MIN_INLIERS, (total * MIN_INLIER_FRACTION).toInt())) return existing
        errs.sort(0, inlierCnt)
        val madMm = errs[inlierCnt / 2]
        if (!madMm.isFinite() || madMm > MAX_LOCK_MAD_MM) return existing

        // When refining an already-locked plane, only accept if it doesn't worsen residual significantly.
        if (existing != null && madMm > existing.residualMadMm + 0.8 && zSpan <= existing.zSpanMm + 15.0) {
            return existing
        }

        val model = PlaneModel(
            nx = nx, ny = ny, nz = nz, dMm = d,
            residualMadMm = madMm,
            inlierCount = inlierCnt,
            zSpanMm = zSpan,
            totalPoints = total,
        )
        lockedPlane = model
        return model
    }

    private fun medianAbsPlaneError(
        p: PlaneModel,
        pts: FloatArray,
        count: Int,
        minSamples: Int = 12,
    ): Double {
        val sampleN = min(count, 160)
        val step = max(1, count / sampleN)
        val errs = DoubleArray(sampleN)
        var n = 0
        var i = 0
        while (i < count && n < sampleN) {
            val x = pts[i * 3].toDouble()
            val y = pts[i * 3 + 1].toDouble()
            val z = pts[i * 3 + 2].toDouble()
            if (x.isFinite() && y.isFinite() && z.isFinite() && z in MIN_Z_MM..MAX_Z_MM) {
                errs[n++] = abs(p.nx * x + p.ny * y + p.nz * z + p.dMm)
            }
            i += step
        }
        if (n < minSamples) return Double.NaN
        errs.sort(0, n)
        return errs[n / 2]
    }

    /** Exact weighted 3×3 covariance smallest-eigenvector plane fit via Jacobi eigendecomposition. */
    private fun fitWeightedPlane(
        xs: DoubleArray, ys: DoubleArray, zs: DoubleArray, weights: DoubleArray, n: Int,
    ): DoubleArray? {
        var wSum = 0.0
        var mx = 0.0; var my = 0.0; var mz = 0.0
        for (i in 0 until n) {
            val w = weights[i]
            if (w <= 0.0) continue
            wSum += w
            mx += w * xs[i]; my += w * ys[i]; mz += w * zs[i]
        }
        if (wSum <= 1e-6) return null
        mx /= wSum; my /= wSum; mz /= wSum

        val a = Array(3) { DoubleArray(3) }
        for (i in 0 until n) {
            val w = weights[i]
            if (w <= 0.0) continue
            val dx = xs[i] - mx; val dy = ys[i] - my; val dz = zs[i] - mz
            a[0][0] += w * dx * dx; a[0][1] += w * dx * dy; a[0][2] += w * dx * dz
            a[1][1] += w * dy * dy; a[1][2] += w * dy * dz; a[2][2] += w * dz * dz
        }
        a[1][0] = a[0][1]; a[2][0] = a[0][2]; a[2][1] = a[1][2]

        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 24) {
            var p = 0; var q = 1
            var maxOff = abs(a[0][1])
            if (abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = abs(a[0][2]) }
            if (abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = abs(a[1][2]) }
            if (maxOff < 1e-12) break
            val tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            val t = (if (tau >= 0.0) 1.0 else -1.0) / (abs(tau) + hypot(1.0, tau))
            val c = 1.0 / hypot(1.0, t)
            val s = t * c
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0; a[q][p] = 0.0
            for (r in 0 until 3) {
                if (r != p && r != q) {
                    val arp = a[r][p]; val arq = a[r][q]
                    a[r][p] = c * arp - s * arq; a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq; a[q][r] = a[r][q]
                }
                val vrp = v[r][p]; val vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
            }
        }
        var minIdx = 0
        if (a[1][1] < a[minIdx][minIdx]) minIdx = 1
        if (a[2][2] < a[minIdx][minIdx]) minIdx = 2
        val nx = v[0][minIdx]; val ny = v[1][minIdx]; val nz = v[2][minIdx]
        val len = sqrt(nx * nx + ny * ny + nz * nz)
        if (!len.isFinite() || len < 1e-9) return null
        val unx = nx / len; val uny = ny / len; val unz = nz / len
        val d = -(unx * mx + uny * my + unz * mz)
        return doubleArrayOf(unx, uny, unz, d)
    }

    data class BaselineJumpWarning(
        val previousBaselineMm: Double,
        val newBaselineMm: Double,
        val deltaMm: Double,
        val relDeltaPct: Double,
    ) {
        fun shortTag(): String = String.format(Locale.US, "%+.0f%%", relDeltaPct)
        fun message(): String = String.format(
            Locale.US,
            "⚠ Laser baseline shifted %.1f → %.1f mm (%+.1f%%) — check mount or tap Refit Plane",
            previousBaselineMm,
            newBaselineMm,
            relDeltaPct,
        )
    }

    data class CalibrationNotice(
        val shortCue: String,
        val fullMessage: String,
        val isBad: Boolean,
    )

    companion object {
        const val SOURCE_STEREO = "stereo"
        const val SOURCE_VIO_GUIDED_BA = "vio_guided_ba"
        const val SOURCE_VIO_ORBIT = "vio_orbit"
        const val SOURCE_VIO_SURFACE = "vio_surface"
        const val STALE_CALIB_AGE_DAYS = 14
        const val STALE_CALIB_AGE_MS = STALE_CALIB_AGE_DAYS * 86_400_000L

        /**
         * Returns a non-blocking informational notice whenever the active laser-plane calibration
         * is missing, weak (`FAIR`/`BAD`/`stereo`), legacy (pre-Guided 6-DoF BA), or older than
         * [STALE_CALIB_AGE_DAYS] days. Never blocks scanning — simply tells the user to recalibrate
         * if results look off. Returns `null` when a fresh `GOOD` calibration is active.
         */
        fun calibrationNotice(
            usingCalibratedPlane: Boolean,
            boardPlaneFileMtimeMs: Long,
            lockedPlane: PlaneModel?,
            nowMs: Long = System.currentTimeMillis(),
        ): CalibrationNotice? {
            if (usingCalibratedPlane) {
                if (boardPlaneFileMtimeMs > 0L && (nowMs - boardPlaneFileMtimeMs) > STALE_CALIB_AGE_MS) {
                    val days = ((nowMs - boardPlaneFileMtimeMs) / 86_400_000L).toInt()
                    return CalibrationNotice(
                        shortCue = "Old board calibration (${days}d) — recalibrate if results look off",
                        fullMessage = "Notice: Old board laser calibration (${days}d old) is in use. If you see bad results, calibrate again.",
                        isBad = false,
                    )
                }
                return null
            }
            val p = lockedPlane ?: return CalibrationNotice(
                shortCue = "No laser calibration — calibrate if results look off",
                fullMessage = "Notice: No calibrated laser plane is active. If you see bad results, calibrate the laser plane.",
                isBad = true,
            )
            if (p.source == SOURCE_STEREO) {
                return CalibrationNotice(
                    shortCue = "Rough stereo laser plane — live laser-VIO off; calibrate if off",
                    fullMessage = "Notice: Using rough stereo-only laser calibration (live laser-VIO aid off). If you see bad results, calibrate again.",
                    isBad = true,
                )
            }
            val grade = p.qualityGrade()
            if (grade != QualityGrade.GOOD) {
                return CalibrationNotice(
                    shortCue = "${grade.label} laser calibration — live laser-VIO off; calibrate if off",
                    fullMessage = "Notice: Current laser calibration is ${grade.label} (live laser-VIO aid off). If you see bad results, calibrate again.",
                    isBad = grade == QualityGrade.BAD,
                )
            }
            if (p.source != SOURCE_VIO_GUIDED_BA) {
                val ageTag = p.ageDays(nowMs).takeIf { it > 0 }?.let { " (${it}d)" } ?: ""
                return CalibrationNotice(
                    shortCue = "Old laser calibration$ageTag — live laser-VIO off; calibrate if off",
                    fullMessage = "Notice: Old legacy laser calibration$ageTag is in use (live laser-VIO aid off). If you see bad results, calibrate again with Guided 6-DoF BA.",
                    isBad = false,
                )
            }
            if (p.isStale(nowMs)) {
                val days = p.ageDays(nowMs)
                return CalibrationNotice(
                    shortCue = "Old laser calibration (${days}d) — recalibrate if results look off",
                    fullMessage = "Notice: Old laser calibration data (${days}d old) is in use (live laser-VIO aid off). If you see bad results, calibrate again.",
                    isBad = false,
                )
            }
            return null
        }
        const val MIN_GOOD_AZIMUTH_SPAN_DEG = 75.0
        /**
         * World-space desk triangulation MAD scales by `Z_avg / B` relative to camera-frame
         * laser plane MAD (`2.25 mm` passes crisp Fold5 sweeps like `2.18 mm` while flagging
         * scale-drifted `2.48 mm+` fits as FAIR so they never lock live VIO scale).
         */
        const val MAX_GOOD_DESK_MAD_MM = 2.25
        const val MAX_BAD_DESK_MAD_MM = 5.0
        /**
         * Worst-case depth error at 30 cm (`hypot(sigmaPerp, maxBinBias) * 300 / B ≈ 4.24×`).
         * Consistent with `maxBinBiasMm` bounds (`0.8 mm` GOOD / `1.5 mm` BAD) at `B ≈ 70 mm`.
         */
        const val MAX_GOOD_EST_ERR_30CM_MM = 3.0
        const val MAX_BAD_EST_ERR_30CM_MM = 5.0
        /**
         * Individual 640×480 UW landmark scatter around the flat desk (`3.8–4.4 mm` on a clean
         * Fold5 sweep; `> 4.5 mm` signals bowed/drifted VIO landmarks and stays FAIR).
         */
        const val MAX_GOOD_SURFACE_MAD_MM = 4.5
        const val MAX_BAD_SURFACE_MAD_MM = 5.5
        /** Warn whenever a newly refitted board-free plane jumps > 8% from the prior GOOD baseline. */
        const val MAX_BASELINE_JUMP_FRAC = 0.08

        fun checkBaselineJump(
            previousBaselineMm: Double,
            newBaselineMm: Double,
            maxRelJump: Double = MAX_BASELINE_JUMP_FRAC,
        ): BaselineJumpWarning? {
            if (!previousBaselineMm.isFinite() || !newBaselineMm.isFinite() ||
                previousBaselineMm < MIN_BASELINE_MM || newBaselineMm < MIN_BASELINE_MM
            ) {
                return null
            }
            val delta = newBaselineMm - previousBaselineMm
            val rel = abs(delta) / previousBaselineMm
            if (rel <= maxRelJump) return null
            return BaselineJumpWarning(
                previousBaselineMm = previousBaselineMm,
                newBaselineMm = newBaselineMm,
                deltaMm = delta,
                relDeltaPct = (delta / previousBaselineMm) * 100.0,
            )
        }

        /**
         * Zero-allocation ray-plane triangulation into caller-owned [outCamMm] (`size >= wideCount * 3`).
         * Returns the number of valid 3D points written (`0` if fewer than 4 points are valid).
         */
        fun triangulateWidePixelsInto(
            plane: PlaneModel,
            widePx: FloatArray,
            wideOffset: Int,
            wideCount: Int,
            wideCam: StereoLaserTriangulator.CameraModel,
            outCamMm: FloatArray,
            zMinMm: Double = 80.0,
            zMaxMm: Double = 1100.0,
        ): Int {
            if (wideCount <= 0 || wideOffset < 0 || wideOffset + wideCount * 2 > widePx.size) return 0
            if (outCamMm.size < wideCount * 3) return 0
            val norm = DoubleArray(2)
            var outN = 0
            val nx = plane.nx
            val ny = plane.ny
            val nz = plane.nz
            val negD = -plane.dMm // positive since dMm < 0

            for (i in 0 until wideCount) {
                val u = widePx[wideOffset + i * 2].toDouble()
                val v = widePx[wideOffset + i * 2 + 1].toDouble()
                if (!u.isFinite() || !v.isFinite()) continue
                StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
                val xn = norm[0]
                val yn = norm[1]
                val denom = nx * xn + ny * yn + nz
                if (!denom.isFinite() || denom <= 0.025) continue
                val z = negD / denom
                if (!z.isFinite() || z < zMinMm || z > zMaxMm) continue
                outCamMm[outN * 3] = (xn * z).toFloat()
                outCamMm[outN * 3 + 1] = (yn * z).toFloat()
                outCamMm[outN * 3 + 2] = z.toFloat()
                outN++
            }
            return if (outN >= 4) outN else 0
        }

        fun triangulateWidePixelsWithPlane(
            plane: PlaneModel,
            widePx: FloatArray,
            wideOffset: Int,
            wideCount: Int,
            wideCam: StereoLaserTriangulator.CameraModel,
            zMinMm: Double = 80.0,
            zMaxMm: Double = 1100.0,
        ): FloatArray? {
            if (wideCount <= 0 || wideOffset < 0 || wideOffset + wideCount * 2 > widePx.size) return null
            val out = FloatArray(wideCount * 3)
            val n = triangulateWidePixelsInto(plane, widePx, wideOffset, wideCount, wideCam, out, zMinMm, zMaxMm)
            if (n < 4) return null
            return if (n * 3 == out.size) out else out.copyOf(n * 3)
        }
        /** Max refined multi-view MAD error (mm) allowed before persisting a VIO-orbit self-calibrated plane. */
        const val MAX_TRUSTED_VIO_MAD_MM = 4.5
        private const val UNTRUSTED_VIO_MAD_MM = 6.0
        private const val VIO_GROSS_DRIFT_UNLOCK_MM = 55.0
        private const val VIO_DRIFT_STRIKES_TO_UNLOCK = 10
        // Fit the rigid laser plane strictly from close-range stereo points (140..500 mm) where
        // 15 mm stereo disparity is high-SNR; once locked, ray-plane intersection covers 80..1100 mm.
        private const val MIN_Z_MM = 140.0
        private const val MAX_Z_MM = 500.0
        private const val BIN_WIDTH_MM = 20.0
        private const val MAX_PER_BIN = 45
        private const val MIN_FRAMES_TO_LOCK = 4
        private const val MIN_POINTS_TO_LOCK = 140
        private const val PARTIAL_POPULATION_POINTS = 48
        private const val MIN_Z_BINS_TO_LOCK = 5
        private const val MIN_Z_SPAN_MM = 110.0
        private const val MIN_INLIERS = 80
        private const val MIN_INLIER_FRACTION = 0.56
        private const val RANSAC_ITERS = 150
        private const val RANSAC_INLIER_MM = 4.5
        private const val HUBER_MM = 1.2
        private const val MAX_LOCK_MAD_MM = 2.2
        private const val MIN_BASELINE_MM = 20.0
        private const val MAX_BASELINE_MM = 450.0
        private const val MIN_MAJOR_AXIS_NORMAL = 0.85
        private const val MIN_DRIFT_SAMPLES = 36
        private const val DRIFT_UNLOCK_MM = 18.0
        private const val DRIFT_STRIKES_TO_UNLOCK = 8
    }
}
