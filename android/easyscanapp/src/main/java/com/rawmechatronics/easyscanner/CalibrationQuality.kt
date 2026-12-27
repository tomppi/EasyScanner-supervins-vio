package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.util.Locale
import kotlin.math.abs
import kotlin.math.max

/**
 * Physical quality grading (`GOOD` / `FAIR` / `POOR`) for camera intrinsics (Wide & Ultrawide),
 * multi-focus `K(D)` curves, stereo rig extrinsics, and Camera ↔ IMU calibration.
 *
 * Reprojection RMS alone can be deceptively low when the ChArUco board was held flat/parallel or
 * only in the middle of the frame. Each grader therefore combines RMS with independent geometric
 * sanity checks (square-pixel `fx/fy` aspect ratio, principal-point offset, hardware focal/baseline
 * prior agreement, Brown-Conrady distortion monotonicity/corner warp, frame coverage, inter-camera
 * coplanarity, and stereo-vs-IMU rotation cross-check) and emits concise plain-English reasons for
 * any `FAIR` or `POOR` verdict.
 */
object CalibrationQuality {

    enum class Grade(val label: String) {
        GOOD("GOOD"),
        FAIR("FAIR"),
        POOR("POOR");

        fun worstWith(other: Grade): Grade = if (other.ordinal > this.ordinal) other else this
    }

    data class Assessment(
        val grade: Grade,
        val summary: String,
        val reasons: List<String> = emptyList(),
    ) {
        val shortReason: String get() = reasons.firstOrNull().orEmpty()
        val reasonsJoined: String get() = reasons.joinToString(" · ")
    }

    data class RigReport(
        val overall: Grade,
        val wide: Assessment,
        val uw: Assessment?,
        val stereo: Assessment?,
        val camImu: Assessment,
    )

    // ── Intrinsics thresholds (evaluated in canonical 960 px width) ───────────────────────────────
    private const val WIDE_RMS_GOOD = 0.45
    private const val WIDE_RMS_FAIR = 0.85
    private const val UW_RMS_GOOD = 0.55
    private const val UW_RMS_FAIR = 1.00

    private const val ASPECT_GOOD = 0.008 // 0.8 %
    private const val ASPECT_FAIR = 0.020 // 2.0 %

    private const val CENTER_DRIFT_GOOD = 0.030 // 3.0 % of sensor dimension
    private const val CENTER_DRIFT_FAIR = 0.055 // 5.5 %

    private const val PRIOR_FX_GOOD = 0.08 // 8 % vs factory / ref prior
    private const val PRIOR_FX_FAIR = 0.14 // 14 %

    private const val TANGENTIAL_GOOD = 0.006

    private const val WIDE_CORNER_PX_GOOD = 38.0
    private const val WIDE_CORNER_PX_FAIR = 60.0
    private const val UW_CORNER_PX_GOOD = 70.0
    private const val UW_CORNER_PX_FAIR = 95.0

    private const val COV_GOOD_PCT = 52.0
    private const val COV_FAIR_PCT = 35.0

    // ── Stereo thresholds ─────────────────────────────────────────────────────────────────────────
    private const val STEREO_RMS_GOOD = 0.55
    private const val STEREO_RMS_FAIR = 1.00
    private const val STEREO_ANGLE_GOOD_DEG = 4.0
    private const val STEREO_ANGLE_FAIR_DEG = 8.0
    private const val STEREO_IMU_CHECK_GOOD_DEG = 0.8
    private const val STEREO_IMU_CHECK_FAIR_DEG = 2.0

    // ── Cam ↔ IMU thresholds ──────────────────────────────────────────────────────────────────────
    private const val IMU_ROT_RMS_GOOD_DEG = 0.9
    private const val IMU_ROT_RMS_FAIR_DEG = 2.0
    private const val IMU_ACC_RMS_GOOD_MPS = 0.18
    private const val IMU_ACC_RMS_FAIR_MPS = 0.35
    private const val IMU_MIN_ROT_PAIRS_GOOD = 40
    private const val IMU_MIN_ROT_PAIRS_FAIR = 20
    private const val IMU_MIN_ACC_TRIPLES_GOOD = 30
    private const val IMU_MIN_ACC_TRIPLES_FAIR = 15
    private const val IMU_LEVER_ARM_GOOD_MM = 100.0
    private const val IMU_LEVER_ARM_FAIR_MM = 150.0
    private const val IMU_TIMESHIFT_GOOD_MS = 25.0
    private const val IMU_TIMESHIFT_FAIR_MS = 50.0

    private fun us(fmt: String, vararg args: Any?): String = String.format(Locale.US, fmt, *args)

    /** Grades a solved or loaded camera intrinsics model (`Wide` or `Ultrawide`). */
    fun assessIntrinsics(
        cam: RigCalibrationWriter.CamIntrinsics,
        isUltrawide: Boolean = false,
        priorFx960: Double? = null,
    ): Assessment {
        val c = cam.toCanonical960()
        var grade = Grade.GOOD
        val reasons = ArrayList<String>(4)

        fun raise(target: Grade, reason: String) {
            grade = grade.worstWith(target)
            reasons += reason
        }

        // 1. Hard physical & VIO distortion bijectivity check
        val (distOk, distMsg) = RigCalibrationWriter.validateDistortionVioSafe(c)
        if (!distOk) {
            raise(Grade.POOR, distMsg)
        }

        // 2. Reprojection RMS (canonical 960 px width)
        val rmsGood = if (isUltrawide) UW_RMS_GOOD else WIDE_RMS_GOOD
        val rmsFair = if (isUltrawide) UW_RMS_FAIR else WIDE_RMS_FAIR
        val hasRms = c.rmsPx.isFinite() && c.rmsPx > 0.0
        if (hasRms) {
            when {
                c.rmsPx > rmsFair -> raise(Grade.POOR, us("high RMS %.2f px", c.rmsPx))
                c.rmsPx > rmsGood -> raise(Grade.FAIR, us("RMS %.2f px", c.rmsPx))
            }
        }

        // 3. Pixel aspect ratio (phone sensors have square pixels)
        val maxF = max(c.fx, c.fy)
        if (maxF > 10.0 && c.fx.isFinite() && c.fy.isFinite()) {
            val aspectErr = abs(c.fx - c.fy) / maxF
            when {
                aspectErr > ASPECT_FAIR -> raise(Grade.POOR, us("fx/fy skew %.1f%%", aspectErr * 100.0))
                aspectErr > ASPECT_GOOD -> raise(Grade.FAIR, us("fx/fy skew %.1f%%", aspectErr * 100.0))
            }
        }

        // 4. Principal point offset from frame center
        if (c.width > 0 && c.height > 0 && c.cx.isFinite() && c.cy.isFinite()) {
            val cxOff = abs(c.cx - 0.5 * c.width) / c.width
            val cyOff = abs(c.cy - 0.5 * c.height) / c.height
            val centerOff = max(cxOff, cyOff)
            when {
                centerOff > CENTER_DRIFT_FAIR -> raise(Grade.POOR, us("center drift %.1f%%", centerOff * 100.0))
                centerOff > CENTER_DRIFT_GOOD -> raise(Grade.FAIR, us("center drift %.1f%%", centerOff * 100.0))
            }
        }

        // 5. Focal length agreement against physical lens prior (catches flat-board fx blowup!)
        if (priorFx960 != null && priorFx960.isFinite() && priorFx960 > 50.0 && c.fx.isFinite()) {
            val fxDiff = (c.fx - priorFx960) / priorFx960
            when {
                abs(fxDiff) > PRIOR_FX_FAIR ->
                    raise(Grade.POOR, us("fx %+.0f%% vs lens prior (tilt more)", fxDiff * 100.0))
                abs(fxDiff) > PRIOR_FX_GOOD ->
                    raise(Grade.FAIR, us("fx %+.0f%% vs lens prior", fxDiff * 100.0))
            }
        }

        // 6. Tangential distortion & corner warp
        val pMax = max(abs(c.dist.getOrElse(2) { 0.0 }), abs(c.dist.getOrElse(3) { 0.0 }))
        if (distOk && pMax.isFinite() && pMax > TANGENTIAL_GOOD) {
            raise(Grade.FAIR, us("tangential p=%.4f", pMax))
        }
        val cornerPx = if (c.edgeDistortPx960.isFinite()) c.edgeDistortPx960 else RigCalibrationWriter.cornerDistortionPx960(c)
        val cornerGood = if (isUltrawide) UW_CORNER_PX_GOOD else WIDE_CORNER_PX_GOOD
        val cornerFair = if (isUltrawide) UW_CORNER_PX_FAIR else WIDE_CORNER_PX_FAIR
        if (distOk && cornerPx.isFinite()) {
            when {
                cornerPx > cornerFair -> raise(Grade.POOR, us("corner warp %.0f px", cornerPx))
                cornerPx > cornerGood -> raise(Grade.FAIR, us("corner warp %.0f px", cornerPx))
            }
        }

        // 7. Board coverage across sensor (when recorded during capture)
        if (c.coveragePct.isFinite() && c.coveragePct > 0.5) {
            when {
                c.coveragePct < COV_FAIR_PCT -> raise(Grade.POOR, us("low coverage %.0f%% — fill corners", c.coveragePct))
                c.coveragePct < COV_GOOD_PCT -> raise(Grade.FAIR, us("coverage %.0f%% — sweep edges more", c.coveragePct))
            }
        }

        val summary = buildString {
            if (hasRms) append(us("RMS %.2f px", c.rmsPx)) else append("RMS n/a")
            if (c.coveragePct.isFinite() && c.coveragePct > 0.5) {
                append(us(" · cov %.0f%%", c.coveragePct))
            }
            if (reasons.isNotEmpty() && !hasRms) {
                append(" · ").append(reasons.first())
            }
        }
        return Assessment(grade = grade, summary = summary, reasons = reasons.distinct())
    }

    /** Parses and grades a saved `live_intrinsics.json` or `live_intrinsics_uw.json` object. */
    fun assessIntrinsicsJson(
        json: JSONObject,
        isUltrawide: Boolean = false,
        priorFx960: Double? = null,
    ): Assessment? {
        val w = json.optInt("width", 0)
        val h = json.optInt("height", 0)
        val fx = json.optDouble("fx", Double.NaN)
        val fy = json.optDouble("fy", Double.NaN)
        val cx = json.optDouble("cx", Double.NaN)
        val cy = json.optDouble("cy", Double.NaN)
        if (w <= 0 || h <= 0 || !fx.isFinite() || !fy.isFinite() || !cx.isFinite() || !cy.isFinite()) {
            return null
        }
        val distArr = json.optJSONArray("dist")
        val dist = DoubleArray(5) { i -> distArr?.optDouble(i, 0.0)?.takeIf { it.isFinite() } ?: 0.0 }
        val rms = json.optDouble("rms_px", Double.NaN).takeIf { it.isFinite() && it > 0.0 } ?: Double.NaN
        val cov = json.optDouble("coverage_pct", 0.0).takeIf { it.isFinite() && it > 0.0 } ?: 0.0
        val edgePx = json.optDouble("edge_distort_px", Double.NaN).takeIf { it.isFinite() && it >= 0.0 } ?: Double.NaN
        val distModel = json.optString("dist_model", "")
        val cam = RigCalibrationWriter.CamIntrinsics(
            width = w,
            height = h,
            fx = fx,
            fy = fy,
            cx = cx,
            cy = cy,
            dist = dist,
            rmsPx = rms,
            distModel = distModel,
            coveragePct = cov,
            edgeDistortPx960 = edgePx,
        )
        return assessIntrinsics(cam, isUltrawide = isUltrawide, priorFx960 = priorFx960)
    }

    /**
     * Grades an empirical multi-focus `K(D)` curve (`wide_focus_curve.json`).
     * Returns `null` if fewer than 2 empirical `focus_curve` stops are active so callers can fall
     * back to grading single-focus `live_intrinsics.json`.
     */
    fun assessFocusCurve(
        model: FocusIntrinsicsModel,
        baseWideAssessment: Assessment? = null,
    ): Assessment? {
        val curve = model.fittedCurve ?: return null
        val curveStops = model.anchors.filter { it.source == "focus_curve" }.map { it.normalized() }
        if (curveStops.size < 2) return null

        var grade = Grade.GOOD
        val reasons = ArrayList<String>(4)
        fun raise(target: Grade, reason: String) {
            grade = grade.worstWith(target)
            reasons += reason
        }

        val dMin = curve.dMin
        val dMax = curve.dMax
        val dSpan = dMax - dMin
        when {
            dSpan < 1.0 -> raise(Grade.POOR, us("narrow span %.1f D", dSpan))
            dSpan < 1.8 -> raise(Grade.FAIR, us("span %.1f D (<1.8 D)", dSpan))
        }
        if (curveStops.size < 3) {
            raise(Grade.FAIR, "only ${curveStops.size} focus stops")
        }

        val maxRms = curveStops.maxOf { it.rmsPx }
        val meanRms = curveStops.map { it.rmsPx }.average()
        when {
            maxRms > 0.90 -> raise(Grade.POOR, us("stop RMS %.2f px", maxRms))
            maxRms > 0.55 || meanRms > 0.45 -> raise(Grade.FAIR, us("stop RMS %.2f px", maxRms))
        }

        val maxAspect = curveStops.maxOf { a ->
            val mf = max(a.fx, a.fy)
            if (mf > 10.0) abs(a.fx - a.fy) / mf else 0.0
        }
        when {
            maxAspect > ASPECT_FAIR -> raise(Grade.POOR, us("stop fx/fy skew %.1f%%", maxAspect * 100.0))
            maxAspect > ASPECT_GOOD -> raise(Grade.FAIR, us("stop fx/fy skew %.1f%%", maxAspect * 100.0))
        }

        // Curve fit residual in canonical 960px focal units
        if (curve.maxResidualPx960.isFinite() && curve.fxAtMean > 10.0) {
            val relFitErr = curve.maxResidualPx960 / curve.fxAtMean
            when {
                relFitErr > 0.025 -> raise(Grade.POOR, us("noisy K(D) fit %.1f%%", relFitErr * 100.0))
                relFitErr > 0.012 -> raise(Grade.FAIR, us("K(D) residual %.1f%%", relFitErr * 100.0))
            }
        }

        if (baseWideAssessment != null && baseWideAssessment.grade == Grade.POOR) {
            raise(Grade.POOR, "base K: ${baseWideAssessment.shortReason}")
        }

        val rngTxt = if (dMin > 0.05 && dMax > 0.05) {
            us(
                "%.0f–%.0f cm",
                model.trueDistanceMForCommandD(dMax) * 100.0,
                model.trueDistanceMForCommandD(dMin) * 100.0,
            )
        } else {
            us("%.1f D span", dSpan)
        }
        val pdafTag = if (model.hasFocusDistanceMap) " · PDAF" else ""
        val summary = us("%d stops · %s · RMS %.2f px%s", curveStops.size, rngTxt, meanRms, pdafTag)
        return Assessment(grade = grade, summary = summary, reasons = reasons.distinct())
    }

    /** Grades calibrated Wide ↔ Ultrawide stereo extrinsics. */
    fun assessStereo(
        baselineMeters: Double,
        relativeAngleDeg: Double,
        rmsPx: Double,
        factoryBaselineMeters: Double? = null,
        stereoRotCheckDeg: Double? = null,
        uwAssessment: Assessment? = null,
    ): Assessment {
        var grade = Grade.GOOD
        val reasons = ArrayList<String>(4)
        fun raise(target: Grade, reason: String) {
            grade = grade.worstWith(target)
            reasons += reason
        }

        if (!baselineMeters.isFinite() || baselineMeters < 0.003 || baselineMeters > 0.30) {
            raise(Grade.POOR, "implausible baseline")
        } else if (factoryBaselineMeters != null && factoryBaselineMeters.isFinite() && factoryBaselineMeters >= 0.003) {
            val driftMm = abs(baselineMeters - factoryBaselineMeters) * 1000.0
            val driftFrac = driftMm / (factoryBaselineMeters * 1000.0)
            when {
                driftMm > 2.0 && driftFrac > 0.12 ->
                    raise(Grade.POOR, us("baseline off %.1f mm vs hardware", driftMm))
                driftMm > 0.8 && driftFrac > 0.05 ->
                    raise(Grade.FAIR, us("baseline drift %.1f mm", driftMm))
            }
        }

        val hasRms = rmsPx.isFinite() && rmsPx > 0.0
        if (hasRms) {
            when {
                rmsPx > STEREO_RMS_FAIR -> raise(Grade.POOR, us("stereo RMS %.2f px", rmsPx))
                rmsPx > STEREO_RMS_GOOD -> raise(Grade.FAIR, us("stereo RMS %.2f px", rmsPx))
            }
        }

        if (relativeAngleDeg.isFinite()) {
            when {
                relativeAngleDeg > STEREO_ANGLE_FAIR_DEG ->
                    raise(Grade.POOR, us("large inter-cam tilt %.1f°", relativeAngleDeg))
                relativeAngleDeg > STEREO_ANGLE_GOOD_DEG ->
                    raise(Grade.FAIR, us("inter-cam tilt %.1f°", relativeAngleDeg))
            }
        } else {
            raise(Grade.POOR, "invalid inter-cam rotation")
        }

        if (stereoRotCheckDeg != null && stereoRotCheckDeg.isFinite() && stereoRotCheckDeg > 0.001) {
            when {
                stereoRotCheckDeg > STEREO_IMU_CHECK_FAIR_DEG ->
                    raise(Grade.POOR, us("stereo-IMU mismatch %.2f°", stereoRotCheckDeg))
                stereoRotCheckDeg > STEREO_IMU_CHECK_GOOD_DEG ->
                    raise(Grade.FAIR, us("stereo-IMU check %.2f°", stereoRotCheckDeg))
            }
        }

        if (uwAssessment != null) {
            when (uwAssessment.grade) {
                Grade.POOR -> raise(Grade.POOR, "UW K poor (${uwAssessment.shortReason})")
                Grade.FAIR -> raise(Grade.FAIR, "UW K fair (${uwAssessment.shortReason})")
                Grade.GOOD -> {}
            }
        }

        val summary = buildString {
            if (hasRms) append(us("RMS %.2f px · ", rmsPx))
            append(us("tilt %.1f°", relativeAngleDeg))
            if (stereoRotCheckDeg != null && stereoRotCheckDeg.isFinite() && stereoRotCheckDeg > 0.001) {
                append(us(" · IMU Δ%.2f°", stereoRotCheckDeg))
            }
        }
        return Assessment(grade = grade, summary = summary, reasons = reasons.distinct())
    }

    /** Parses and grades a saved `stereo_extrinsics.json` (+ optional `live_intrinsics_uw.json`). */
    fun assessStereoJson(
        json: JSONObject,
        factoryBaselineMeters: Double? = null,
        uwJson: JSONObject? = null,
    ): Assessment? {
        val baseM = json.optDouble("baseline_meters", Double.NaN)
        val ang = json.optDouble("relative_angle_deg", Double.NaN)
        if (!baseM.isFinite() || !ang.isFinite()) return null
        val rms = json.optDouble("rms_px", Double.NaN).takeIf { it.isFinite() && it > 0.0 } ?: Double.NaN
        val storedFactory = json.optDouble("factory_baseline_meters", Double.NaN)
            .takeIf { it.isFinite() && it >= 0.003 }
        val rotCheck = json.optDouble("stereo_rot_check_deg", Double.NaN)
            .takeIf { it.isFinite() && it > 0.001 }
        val uwAssess = uwJson?.let { assessIntrinsicsJson(it, isUltrawide = true) }
        return assessStereo(
            baselineMeters = baseM,
            relativeAngleDeg = ang,
            rmsPx = rms,
            factoryBaselineMeters = factoryBaselineMeters ?: storedFactory,
            stereoRotCheckDeg = rotCheck,
            uwAssessment = uwAssess,
        )
    }

    /** Grades Camera ↔ IMU extrinsics & time synchronization. */
    fun assessCamImu(ci: RigCalibrationWriter.CamImuResult, hasStereo: Boolean): Assessment {
        var grade = Grade.GOOD
        val reasons = ArrayList<String>(4)
        fun raise(target: Grade, reason: String) {
            grade = grade.worstWith(target)
            reasons += reason
        }

        if (!ci.rotRmsDeg.isFinite()) {
            raise(Grade.POOR, "invalid rot RMS")
        } else when {
            ci.rotRmsDeg > IMU_ROT_RMS_FAIR_DEG -> raise(Grade.POOR, us("rot RMS %.2f°", ci.rotRmsDeg))
            ci.rotRmsDeg > IMU_ROT_RMS_GOOD_DEG -> raise(Grade.FAIR, us("rot RMS %.2f°", ci.rotRmsDeg))
        }

        if (!ci.accelRmsMps.isFinite()) {
            raise(Grade.POOR, "invalid accel RMS")
        } else when {
            ci.accelRmsMps > IMU_ACC_RMS_FAIR_MPS -> raise(Grade.POOR, us("accel RMS %.2f m/s", ci.accelRmsMps))
            ci.accelRmsMps > IMU_ACC_RMS_GOOD_MPS -> raise(Grade.FAIR, us("accel RMS %.2f m/s", ci.accelRmsMps))
        }

        when {
            ci.rotPairs < IMU_MIN_ROT_PAIRS_FAIR -> raise(Grade.POOR, "only ${ci.rotPairs} rot pairs")
            ci.rotPairs < IMU_MIN_ROT_PAIRS_GOOD -> raise(Grade.FAIR, "few rot pairs (${ci.rotPairs})")
        }
        when {
            ci.accelTriples < IMU_MIN_ACC_TRIPLES_FAIR -> raise(Grade.POOR, "only ${ci.accelTriples} accel triples")
            ci.accelTriples < IMU_MIN_ACC_TRIPLES_GOOD -> raise(Grade.FAIR, "few accel triples (${ci.accelTriples})")
        }

        val primMat = if (ci.primaryCam == "uw") ci.tUwImu else ci.tWideImu
        val leverMm = ci.leverArmMm(primMat)
        if (!leverMm.isFinite() || leverMm > IMU_LEVER_ARM_FAIR_MM) {
            raise(Grade.POOR, us("lever arm %.0f mm implausible", leverMm))
        } else if (leverMm > IMU_LEVER_ARM_GOOD_MM) {
            raise(Grade.FAIR, us("lever arm %.0f mm", leverMm))
        }

        val tdMaxMs = max(abs(ci.tdWideSec), if (hasStereo) abs(ci.tdUwSec) else 0.0) * 1000.0
        if (!tdMaxMs.isFinite() || tdMaxMs > IMU_TIMESHIFT_FAIR_MS) {
            raise(Grade.POOR, us("timeshift %.1f ms high", tdMaxMs))
        } else if (tdMaxMs > IMU_TIMESHIFT_GOOD_MS) {
            raise(Grade.FAIR, us("timeshift %.1f ms", tdMaxMs))
        }

        if (hasStereo && ci.stereoRotCheckDeg.isFinite() && ci.stereoRotCheckDeg > 0.001) {
            when {
                ci.stereoRotCheckDeg > STEREO_IMU_CHECK_FAIR_DEG ->
                    raise(Grade.POOR, us("stereo-IMU mismatch %.2f°", ci.stereoRotCheckDeg))
                ci.stereoRotCheckDeg > STEREO_IMU_CHECK_GOOD_DEG ->
                    raise(Grade.FAIR, us("stereo-IMU check %.2f°", ci.stereoRotCheckDeg))
            }
        }

        val summary = us("rot %.2f° · acc %.2f m/s · td %+.1f ms", ci.rotRmsDeg, ci.accelRmsMps, ci.tdWideSec * 1000.0)
        return Assessment(grade = grade, summary = summary, reasons = reasons.distinct())
    }

    /** Full quality report for an on-phone Full Rig Calibration result before saving. */
    fun assessFullRig(
        result: RigCalibrationWriter.RigCalibResult,
        widePriorFx960: Double? = null,
        uwPriorFx960: Double? = null,
        factoryBaselineMeters: Double? = null,
    ): RigReport {
        val wideA = assessIntrinsics(result.wide, isUltrawide = false, priorFx960 = widePriorFx960)
        val uwA = result.uw?.let { assessIntrinsics(it, isUltrawide = true, priorFx960 = uwPriorFx960) }
        val stereoA = result.stereo?.let { s ->
            assessStereo(
                baselineMeters = s.baselineMeters,
                relativeAngleDeg = s.relativeAngleDeg,
                rmsPx = s.rmsPx,
                factoryBaselineMeters = factoryBaselineMeters,
                stereoRotCheckDeg = result.camImu.stereoRotCheckDeg.takeIf { it.isFinite() && it > 0.001 },
                uwAssessment = uwA,
            )
        }
        val imuA = assessCamImu(result.camImu, hasStereo = result.hasStereo)
        var overall = wideA.grade.worstWith(imuA.grade)
        if (uwA != null) overall = overall.worstWith(uwA.grade)
        if (stereoA != null) overall = overall.worstWith(stereoA.grade)
        return RigReport(
            overall = overall,
            wide = wideA,
            uw = uwA,
            stereo = stereoA,
            camImu = imuA,
        )
    }
}
