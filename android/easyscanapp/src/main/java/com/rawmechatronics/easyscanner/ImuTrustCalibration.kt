package com.rawmechatronics.easyscanner

import android.content.Context
import androidx.preference.PreferenceManager
import org.json.JSONObject
import java.io.File
import java.util.Locale

/**
 * Persists and formats the ChArUco 30 cm Known-Distance Accelerometer Trust Calibration
 * (`filesDir/imu_trust_calib.json`), which optimizes SuperVINS's `ACC_N` multiplier against
 * metric optical ChArUco board ground truth so stereo + laser + VIO hit true 1.000 metric scale.
 */
object ImuTrustCalibration {
    const val FILE_NAME = "imu_trust_calib.json"
    const val PREF_CALIBRATED_VALUE = "calibrated"

    data class Saved(
        val calibrated: Boolean = false,
        val accScale: Float = AppSettings.DEFAULT_VIO_ACC_NOISE_SCALE,
        val effectiveAccN: Double = 0.13,
        val gtSpanCm: Double = 0.0,
        val gtPathCm: Double = 0.0,
        val vioSpanCm: Double = 0.0,
        val distErrMm: Double = 0.0,
        val scaleErrPct: Double = 0.0,
        val scaleRatio: Double = 1.0,
        val ateMm: Double = 0.0,
        val stepRmsMm: Double = 0.0,
        val tight1xAteMm: Double = 0.0,
        val tight1xDistErrMm: Double = 0.0,
        val tight1xScaleErrPct: Double = 0.0,
        val savedAtMs: Long = 0L,
    ) {
        fun shortSummary(): String = if (calibrated) {
            String.format(
                Locale.US,
                "Calibrated %.2f× (acc_n=%.3f m/s²) · %.1f cm err %.1f mm (%.2f%%) · ATE %.1f mm",
                accScale, effectiveAccN, gtSpanCm, distErrMm, scaleErrPct, ateMm,
            )
        } else {
            String.format(
                Locale.US,
                "Not calibrated (using %.1f× preset)",
                accScale,
            )
        }
    }

    data class TuneResult(
        val bestAccScale: Float,
        val bestAccN: Double,
        val bestAteMm: Double,
        val bestDistErrMm: Double,
        val bestScaleErrPct: Double,
        val bestScaleRatio: Double,
        val bestStepRmsMm: Double,
        val bestMaxSnapMm: Double,
        val bestScoreMm: Double,
        val bestMatched: Int,
        val bestReboots: Int,
        val gtSpanCm: Double,
        val gtPathCm: Double,
        val bestVioSpanCm: Double,
        val tight1xAteMm: Double,
        val tight1xDistErrMm: Double,
        val tight1xScaleErrPct: Double,
        val tight1xScoreMm: Double,
        val curAteMm: Double,
        val curDistErrMm: Double,
        val curScoreMm: Double,
        val totalTrials: Int,
    ) {
        fun toSaved(): Saved = Saved(
            calibrated = true,
            accScale = bestAccScale,
            effectiveAccN = bestAccN,
            gtSpanCm = gtSpanCm,
            gtPathCm = gtPathCm,
            vioSpanCm = bestVioSpanCm,
            distErrMm = bestDistErrMm,
            scaleErrPct = bestScaleErrPct,
            scaleRatio = bestScaleRatio,
            ateMm = bestAteMm,
            stepRmsMm = bestStepRmsMm,
            tight1xAteMm = tight1xAteMm,
            tight1xDistErrMm = tight1xDistErrMm,
            tight1xScaleErrPct = tight1xScaleErrPct,
            savedAtMs = System.currentTimeMillis(),
        )

        fun scorecard(): String = String.format(
            Locale.US,
            "Winner: %.2f× (acc_n=%.3f m/s²) across %d trials\n" +
                "  ChArUco travel: %.1f cm span (%.1f cm path) · VIO: %.1f cm\n" +
                "  Calibrated: dist err %.1f mm (%.2f%% scale) · ATE %.1f mm · step %.2f mm\n" +
                "  1.0× tight: dist err %.1f mm (%.2f%% scale) · ATE %.1f mm",
            bestAccScale, bestAccN, totalTrials,
            gtSpanCm, gtPathCm, bestVioSpanCm,
            bestDistErrMm, bestScaleErrPct, bestAteMm, bestStepRmsMm,
            tight1xDistErrMm, tight1xScaleErrPct, tight1xAteMm,
        )

        companion object {
            fun fromNative(a: DoubleArray): TuneResult? {
                if (a.size < 22 || !a[0].isFinite() || a[0] <= 0.0) return null
                return TuneResult(
                    bestAccScale = a[0].toFloat().coerceIn(0.8f, 16.0f),
                    bestAccN = a[1],
                    bestAteMm = a[2],
                    bestDistErrMm = a[3],
                    bestScaleErrPct = a[4],
                    bestScaleRatio = a[5],
                    bestStepRmsMm = a[6],
                    bestMaxSnapMm = a[7],
                    bestScoreMm = a[8],
                    bestMatched = a[9].toInt(),
                    bestReboots = a[10].toInt(),
                    gtSpanCm = a[11],
                    gtPathCm = a[12],
                    bestVioSpanCm = a[13],
                    tight1xAteMm = a[14],
                    tight1xDistErrMm = a[15],
                    tight1xScaleErrPct = a[16],
                    tight1xScoreMm = a[17],
                    curAteMm = a[18],
                    curDistErrMm = a[19],
                    curScoreMm = a[20],
                    totalTrials = a[21].toInt(),
                )
            }
        }
    }

    fun load(filesDir: File): Saved? {
        val f = File(filesDir, FILE_NAME)
        if (!f.isFile) return null
        return runCatching {
            val j = JSONObject(f.readText())
            if (!j.optBoolean("calibrated", false)) return null
            val sc = j.optDouble("acc_scale", Double.NaN)
            if (!sc.isFinite() || sc < 0.8 || sc > 16.0) return null
            Saved(
                calibrated = true,
                accScale = sc.toFloat(),
                effectiveAccN = j.optDouble("effective_acc_n", 0.13),
                gtSpanCm = j.optDouble("gt_span_cm", 0.0),
                gtPathCm = j.optDouble("gt_path_cm", 0.0),
                vioSpanCm = j.optDouble("vio_span_cm", 0.0),
                distErrMm = j.optDouble("dist_err_mm", 0.0),
                scaleErrPct = j.optDouble("scale_err_pct", 0.0),
                scaleRatio = j.optDouble("scale_ratio", 1.0),
                ateMm = j.optDouble("ate_mm", 0.0),
                stepRmsMm = j.optDouble("step_rms_mm", 0.0),
                tight1xAteMm = j.optDouble("tight1x_ate_mm", 0.0),
                tight1xDistErrMm = j.optDouble("tight1x_dist_err_mm", 0.0),
                tight1xScaleErrPct = j.optDouble("tight1x_scale_err_pct", 0.0),
                savedAtMs = j.optLong("saved_at_ms", 0L),
            )
        }.getOrNull()
    }

    fun save(ctx: Context, saved: Saved): Boolean {
        val ok = runCatching {
            val j = JSONObject()
                .put("calibrated", saved.calibrated)
                .put("acc_scale", saved.accScale.toDouble())
                .put("effective_acc_n", saved.effectiveAccN)
                .put("gt_span_cm", saved.gtSpanCm)
                .put("gt_path_cm", saved.gtPathCm)
                .put("vio_span_cm", saved.vioSpanCm)
                .put("dist_err_mm", saved.distErrMm)
                .put("scale_err_pct", saved.scaleErrPct)
                .put("scale_ratio", saved.scaleRatio)
                .put("ate_mm", saved.ateMm)
                .put("step_rms_mm", saved.stepRmsMm)
                .put("tight1x_ate_mm", saved.tight1xAteMm)
                .put("tight1x_dist_err_mm", saved.tight1xDistErrMm)
                .put("tight1x_scale_err_pct", saved.tight1xScaleErrPct)
                .put("saved_at_ms", saved.savedAtMs)
            File(ctx.filesDir, FILE_NAME).writeText(j.toString(2))
            true
        }.getOrDefault(false)
        if (ok) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("vio_acc_noise_scale", PREF_CALIBRATED_VALUE)
                .apply()
        }
        return ok
    }

    fun clear(ctx: Context): Boolean {
        val f = File(ctx.filesDir, FILE_NAME)
        val existed = f.exists() && f.delete()
        val p = PreferenceManager.getDefaultSharedPreferences(ctx)
        if (p.getString("vio_acc_noise_scale", null) == PREF_CALIBRATED_VALUE) {
            p.edit().putString("vio_acc_noise_scale", "3.0").apply()
        }
        return existed
    }
}
