package com.rawmechatronics.easyscanner

import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Pure-Kotlin formatter, validator, atomic writer, and backup/restore manager for the
 * standalone on-phone Full Rig Calibration (`FullRigCalibController` + `rig_calib_jni.cpp`).
 *
 * Writes the exact Kalibr-compatible files expected by `VioRunner`, `StereoCameraRig`,
 * `FrameProcessor`, `FocusIntrinsicsModel`, `StereoLaserTriangulator`, and `CalibrationActivity`:
 * - `files/live_intrinsics.json`
 * - `files/live_intrinsics_uw.json` (when stereo)
 * - `files/stereo_extrinsics.json` (when stereo)
 * - `files/openvins-config/kalibr_imucam_chain_stereo.yaml` (when stereo)
 * - `files/openvins-config/kalibr_imucam_chain.yaml` (Wide cam0)
 * - `files/openvins-config/kalibr_imucam_chain_wide.yaml` (Wide backup copy)
 * - `files/openvins-config/kalibr_imucam_chain_uw.yaml` (UW standalone cam0, when stereo)
 * - `files/openvins-config/kalibr_imu_chain.yaml` (when IMU noise was measured)
 *
 * Always backs up any existing calibration files into `files/calib-backup-<stamp>/` BEFORE writing
 * so the user can restore their previous calibration with one tap.
 */
object RigCalibrationWriter {

    const val BACKUP_PREFIX = "calib-backup-"
    const val SOURCE_TAG = "onphone_rig_calib"
    const val IMU_BIAS_PRIOR_FILE = "imu_bias_prior.json"
    const val MAX_BG_PRIOR_RAD_S = 0.25
    const val MAX_BA_PRIOR_MPS2 = 1.5

    private val ROOT_FILES = listOf(
        "live_intrinsics.json",
        "live_intrinsics_uw.json",
        "stereo_extrinsics.json",
        IMU_BIAS_PRIOR_FILE,
        FocusIntrinsicsModel.FILE_NAME,
    )
    private val VIO_FILES = listOf(
        "kalibr_imucam_chain_stereo.yaml",
        "kalibr_imucam_chain.yaml",
        "kalibr_imucam_chain_wide.yaml",
        "kalibr_imucam_chain_uw.yaml",
        "kalibr_imu_chain.yaml",
    )

    data class CamIntrinsics(
        val width: Int,
        val height: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        /** `[k1, k2, p1, p2, 0.0]` radtan coefficients. */
        val dist: DoubleArray,
        val rmsPx: Double,
        val distModel: String = "",
        val coveragePct: Double = 0.0,
        val edgeDistortPx960: Double = Double.NaN,
    ) {
        fun scaledTo(targetW: Int, targetH: Int): CamIntrinsics {
            if (width == targetW && height == targetH) return this
            val sx = targetW.toDouble() / width.toDouble()
            val sy = targetH.toDouble() / height.toDouble()
            val d5 = DoubleArray(5) { i -> dist.getOrElse(i) { 0.0 } }
            return CamIntrinsics(
                width = targetW,
                height = targetH,
                fx = fx * sx,
                fy = fy * sy,
                cx = (cx + 0.5) * sx - 0.5,
                cy = (cy + 0.5) * sy - 0.5,
                dist = d5,
                rmsPx = rmsPx * 0.5 * (sx + sy),
                distModel = distModel,
                coveragePct = coveragePct,
                edgeDistortPx960 = edgeDistortPx960,
            )
        }

        fun toCanonical960(): CamIntrinsics {
            val (tw, th) = canonicalResolution(width, height)
            return scaledTo(tw, th)
        }
    }

    data class StereoResult(
        /** 4x4 row-major SE(3): `X_uw = T_uw_from_wide * X_wide` (metres). */
        val tUwFromWide: DoubleArray,
        /** 4x4 row-major SE(3): `X_wide = T_wide_from_uw * X_uw` (metres). */
        val tWideFromUw: DoubleArray,
        val baselineMeters: Double,
        val relativeAngleDeg: Double,
        val rmsPx: Double,
    )

    data class CamImuResult(
        val primaryCam: String,
        /** 4x4 row-major SE(3): `X_wide = T_wide_imu * X_imu` (metres). */
        val tWideImu: DoubleArray,
        /** 4x4 row-major SE(3): `X_uw = T_uw_imu * X_imu` (metres). */
        val tUwImu: DoubleArray,
        /** Wide camera-IMU timeshift in seconds (`t_imu = t_cam + td`). */
        val tdWideSec: Double,
        /** Ultrawide camera-IMU timeshift in seconds (`t_imu = t_cam + td`). */
        val tdUwSec: Double,
        val rotRmsDeg: Double,
        val accelRmsMps: Double,
        val rotPairs: Int,
        val accelTriples: Int,
        val stereoRotCheckDeg: Double,
        val bg: DoubleArray,
        val ba: DoubleArray,
    ) {
        fun leverArmMm(tMat: DoubleArray): Double =
            sqrt(tMat[3] * tMat[3] + tMat[7] * tMat[7] + tMat[11] * tMat[11]) * 1000.0
    }

    data class ImuNoiseResult(
        /** Raw measured stationary white-noise density [m/s^2/sqrt(Hz)]. */
        val accelNd: Double,
        /** Raw measured stationary white-noise density [rad/s/sqrt(Hz)]. */
        val gyroNd: Double,
        val rateHz: Double,
        val bg0: DoubleArray,
        val accelRw: Double = 5.0e-4,
        val gyroRw: Double = 2.0e-5,
    ) {
        /**
         * Physical continuous-time accelerometer white-noise density [m/s^2/sqrt(Hz)] with a
         * conservative MEMS floor (no 10x pre-inflation; `supervins_config.h` applies the
         * `3.5 * sqrt(rate)` VIO safety factor once so standard IMUs don't slam the 0.60 ceiling).
         */
        val vioAccelNd: Double get() = if (accelNd.isFinite()) accelNd.coerceIn(1.8e-3, 1e-1) else 1.8e-3
        /**
         * Physical continuous-time gyroscope white-noise density [rad/s/sqrt(Hz)] with a
         * conservative MEMS floor (no 5x pre-inflation; `supervins_config.h` applies the
         * `0.9 * sqrt(rate)` VIO safety factor once).
         */
        val vioGyroNd: Double get() = if (gyroNd.isFinite()) gyroNd.coerceIn(1.8e-4, 1e-2) else 1.8e-4
    }

    data class RigCalibResult(
        val wide: CamIntrinsics,
        val uw: CamIntrinsics?,
        val stereo: StereoResult?,
        val camImu: CamImuResult,
        val imuNoise: ImuNoiseResult?,
        val refFocusDiopters: Double,
        val wideCameraId: String? = null,
        val uwCameraId: String? = null,
        val pairKey: String? = null,
        val factoryBaselineMeters: Double = 0.0,
        val widePriorFx960: Double = Double.NaN,
        val uwPriorFx960: Double = Double.NaN,
    ) {
        val hasStereo: Boolean get() = uw != null && stereo != null
    }

    data class SaveSummary(
        val backupDir: File?,
        val filesWritten: List<String>,
        val hasStereo: Boolean,
    )

    const val CANONICAL_WIDTH = 960
    const val CANONICAL_HEIGHT_4X3 = 720

    /**
     * Single canonical storage resolution for all calibration & intrinsics files (`960` px wide,
     * preserving exact aspect ratio: `640×480`, `960×720`, `1920×1440`, `4080×3060` -> `960×720`).
     */
    fun canonicalResolution(w: Int, h: Int): Pair<Int, Int> {
        if (w <= 0 || h <= 0) return CANONICAL_WIDTH to CANONICAL_HEIGHT_4X3
        val targetW = CANONICAL_WIDTH
        val targetH = ((h.toDouble() * targetW.toDouble() / w.toDouble()).roundToInt()).coerceAtLeast(120)
        return targetW to targetH
    }

    /**
     * Scales a JSON intrinsics object (`live_intrinsics[_uw].json`) to [canonicalResolution] in place.
     * Returns updated pretty-printed JSON if the resolution changed, or `null` if already canonical / invalid.
     */
    fun canonicalizeIntrinsicsJsonText(jsonText: String): String? {
        val o = runCatching { JSONObject(jsonText) }.getOrNull() ?: return null
        if (!canonicalizeIntrinsicsJsonObject(o)) return null
        return o.toString(2) + "\n"
    }

    private fun canonicalizeIntrinsicsJsonObject(o: JSONObject): Boolean {
        val w = o.optDouble("width", Double.NaN)
        val h = o.optDouble("height", Double.NaN)
        val fx = o.optDouble("fx", Double.NaN)
        val fy = o.optDouble("fy", Double.NaN)
        val cx = o.optDouble("cx", Double.NaN)
        val cy = o.optDouble("cy", Double.NaN)
        if (!w.isFinite() || !h.isFinite() || !fx.isFinite() || !fy.isFinite() ||
            !cx.isFinite() || !cy.isFinite() || w < 160.0 || h < 120.0 || fx <= 10.0 || fy <= 10.0
        ) {
            return false
        }
        val (cw, ch) = canonicalResolution(w.roundToInt(), h.roundToInt())
        if (abs(w - cw.toDouble()) < 0.5 && abs(h - ch.toDouble()) < 0.5) return false
        val sx = cw.toDouble() / w
        val sy = ch.toDouble() / h
        o.put("fx", fx * sx)
        o.put("fy", fy * sy)
        o.put("cx", (cx + 0.5) * sx - 0.5)
        o.put("cy", (cy + 0.5) * sy - 0.5)
        o.put("width", cw)
        o.put("height", ch)
        if (o.has("rms_px") && !o.isNull("rms_px")) {
            val rms = o.optDouble("rms_px", Double.NaN)
            if (rms.isFinite() && rms > 0.0) {
                o.put("rms_px", rms * 0.5 * (sx + sy))
            }
        }
        return true
    }

    /**
     * Scales the embedded `k` intrinsics inside `laser_plane.json` to [canonicalResolution].
     * Returns updated pretty-printed JSON if `k` changed, or `null` if already canonical / absent.
     */
    fun canonicalizeLaserPlaneJsonText(jsonText: String): String? {
        val o = runCatching { JSONObject(jsonText) }.getOrNull() ?: return null
        val k = o.optJSONObject("k") ?: return null
        if (!canonicalizeIntrinsicsJsonObject(k)) return null
        return o.toString(2) + "\n"
    }

    /**
     * Scales every `camN:` section in a single-camera or stereo Kalibr YAML (`kalibr_imucam_chain*.yaml`)
     * to [canonicalResolution] using exact pixel-center math while preserving all extrinsics, distortion,
     * timeshift, and comments untouched. Returns updated YAML text or `null` if already canonical.
     */
    fun canonicalizeKalibrYamlText(yamlText: String): String? {
        val lines = yamlText.split("\n")
        val sectionStarts = ArrayList<Int>()
        val camHeaderRe = Regex("^cam\\d+\\s*:.*$")
        for (i in lines.indices) {
            if (camHeaderRe.matches(lines[i].trimEnd('\r'))) sectionStarts.add(i)
        }
        if (sectionStarts.isEmpty()) return null

        val intrRe = Regex("^(\\s*intrinsics\\s*:\\s*)\\[([^\\]]+)\\](.*)$")
        val resRe = Regex("^(\\s*resolution\\s*:\\s*)\\[([^\\]]+)\\](.*)$")
        val out = lines.toMutableList()
        var anyChanged = false

        for (sIdx in sectionStarts.indices) {
            val start = sectionStarts[sIdx]
            val end = if (sIdx + 1 < sectionStarts.size) sectionStarts[sIdx + 1] else lines.size
            var intrLineIdx = -1
            var resLineIdx = -1
            var intrMatch: MatchResult? = null
            var resMatch: MatchResult? = null
            for (i in start until end) {
                val raw = out[i].trimEnd('\r')
                if (intrLineIdx < 0) {
                    intrRe.matchEntire(raw)?.let { intrLineIdx = i; intrMatch = it }
                }
                if (resLineIdx < 0) {
                    resRe.matchEntire(raw)?.let { resLineIdx = i; resMatch = it }
                }
            }
            val im = intrMatch ?: continue
            val rm = resMatch ?: continue
            val iv = im.groupValues[2].split(',').mapNotNull { it.trim().toDoubleOrNull() }
            val rv = rm.groupValues[2].split(',').mapNotNull { it.trim().toDoubleOrNull() }
            if (iv.size < 4 || rv.size < 2) continue
            val srcW = rv[0].roundToInt()
            val srcH = rv[1].roundToInt()
            if (srcW < 160 || srcH < 120 || iv[0] <= 10.0 || iv[1] <= 10.0) continue
            val (cw, ch) = canonicalResolution(srcW, srcH)
            if (srcW == cw && srcH == ch) continue
            val sx = cw.toDouble() / rv[0]
            val sy = ch.toDouble() / rv[1]
            val fx = iv[0] * sx
            val fy = iv[1] * sy
            val cx = (iv[2] + 0.5) * sx - 0.5
            val cy = (iv[3] + 0.5) * sy - 0.5
            out[intrLineIdx] = im.groupValues[1] +
                us("[%.9f, %.9f, %.9f, %.9f]", fx, fy, cx, cy) +
                im.groupValues[3]
            out[resLineIdx] = rm.groupValues[1] +
                us("[%d, %d]", cw, ch) +
                rm.groupValues[3]
            anyChanged = true
        }
        return if (anyChanged) out.joinToString("\n") else null
    }

    /**
     * One-time idempotent migration that normalizes any pre-existing calibration/intrinsics files
     * on disk (`live_intrinsics[_uw].json`, `wide_focus_curve.json`, `laser_plane.json`, and
     * `openvins-config/kalibr_imucam_chain*.yaml`) to the single canonical `960×720` resolution.
     * No-op (zero writes) once files are already canonical.
     */
    fun canonicalizeExistingFiles(filesDir: File): List<String> {
        val migrated = ArrayList<String>()
        fun writeAtomic(target: File, text: String, label: String) {
            val tmp = File(target.parentFile, "${target.name}.tmp")
            tmp.writeText(text)
            if (!tmp.renameTo(target)) {
                target.writeText(text)
                tmp.delete()
            }
            migrated.add(label)
        }
        for (name in listOf("live_intrinsics.json", "live_intrinsics_uw.json")) {
            val f = File(filesDir, name)
            if (f.isFile && f.length() > 20L) {
                runCatching {
                    canonicalizeIntrinsicsJsonText(f.readText())?.let { writeAtomic(f, it, name) }
                }
            }
        }
        val planeFile = File(filesDir, "laser_plane.json")
        if (planeFile.isFile && planeFile.length() > 20L) {
            runCatching {
                canonicalizeLaserPlaneJsonText(planeFile.readText())?.let { writeAtomic(planeFile, it, "laser_plane.json") }
            }
        }
        val curveFile = File(filesDir, FocusIntrinsicsModel.FILE_NAME)
        if (curveFile.isFile && curveFile.length() > 20L) {
            runCatching {
                val raw = JSONObject(curveFile.readText())
                val arr = raw.optJSONArray("anchors")
                var needsMigrate = false
                if (arr != null) {
                    for (i in 0 until arr.length()) {
                        val a = arr.optJSONObject(i) ?: continue
                        val w = a.optDouble("width", 0.0)
                        val h = a.optDouble("height", 0.0)
                        if (abs(w - FocusIntrinsicsModel.REF_W) >= 0.5 || abs(h - FocusIntrinsicsModel.REF_H) >= 0.5) {
                            needsMigrate = true
                            break
                        }
                    }
                }
                if (needsMigrate) {
                    val model = FocusIntrinsicsModel.fromJson(raw)
                    writeAtomic(curveFile, model.toJson().toString(2) + "\n", FocusIntrinsicsModel.FILE_NAME)
                }
            }
        }
        val vioDir = File(filesDir, "openvins-config")
        if (vioDir.isDirectory) {
            for (name in listOf(
                "kalibr_imucam_chain.yaml",
                "kalibr_imucam_chain_wide.yaml",
                "kalibr_imucam_chain_uw.yaml",
                "kalibr_imucam_chain_stereo.yaml",
            )) {
                val f = File(vioDir, name)
                if (f.isFile && f.length() > 40L) {
                    runCatching {
                        canonicalizeKalibrYamlText(f.readText())?.let { writeAtomic(f, it, "openvins-config/$name") }
                    }
                }
            }
        }
        return migrated
    }

    private fun us(fmt: String, vararg args: Any): String = String.format(Locale.US, fmt, *args)

    private fun appendMatrix4Yaml(sb: StringBuilder, indent: String, m16: DoubleArray) {
        for (r in 0..2) {
            sb.append(
                us(
                    "%s- [%.12f, %.12f, %.12f, %.12f]\n",
                    indent, m16[r * 4], m16[r * 4 + 1], m16[r * 4 + 2], m16[r * 4 + 3],
                ),
            )
        }
        sb.append(indent).append("- [0.0, 0.0, 0.0, 1.0]\n")
    }

    fun formatSingleKalibrYaml(
        cam: CamIntrinsics,
        tCamImu: DoubleArray,
        tdSec: Double,
        rostopic: String = "/cam0/image_raw",
    ): String {
        val c = cam.toCanonical960()
        val d0 = c.dist.getOrElse(0) { 0.0 }
        val d1 = c.dist.getOrElse(1) { 0.0 }
        val d2 = c.dist.getOrElse(2) { 0.0 }
        val d3 = c.dist.getOrElse(3) { 0.0 }
        val sb = StringBuilder(512)
        sb.append("%YAML:1.0\n\n")
        sb.append("cam0:\n")
        sb.append("  T_cam_imu:\n")
        appendMatrix4Yaml(sb, "    ", tCamImu)
        sb.append("  cam_overlaps: []\n")
        sb.append("  camera_model: pinhole\n")
        sb.append(us("  distortion_coeffs: [%.12f, %.12f, %.12f, %.12f]\n", d0, d1, d2, d3))
        sb.append("  distortion_model: radtan\n")
        sb.append(us("  intrinsics: [%.9f, %.9f, %.9f, %.9f]\n", c.fx, c.fy, c.cx, c.cy))
        sb.append(us("  resolution: [%d, %d]\n", c.width, c.height))
        sb.append("  rostopic: ").append(rostopic).append('\n')
        sb.append(us("  timeshift_cam_imu: %.9f\n", tdSec))
        return sb.toString()
    }

    fun formatStereoKalibrYaml(
        wide: CamIntrinsics,
        uw: CamIntrinsics,
        stereo: StereoResult,
        camImu: CamImuResult,
    ): String {
        val w960 = wide.toCanonical960()
        val u960 = uw.toCanonical960()
        val sb = StringBuilder(1400)
        sb.append("%YAML:1.0\n\n")
        sb.append("cam0:\n")
        sb.append("  T_cam_imu:\n")
        appendMatrix4Yaml(sb, "    ", camImu.tWideImu)
        sb.append("  cam_overlaps: [1]\n")
        sb.append("  camera_model: pinhole\n")
        sb.append(
            us(
                "  distortion_coeffs: [%.12f, %.12f, %.12f, %.12f]\n",
                w960.dist.getOrElse(0) { 0.0 },
                w960.dist.getOrElse(1) { 0.0 },
                w960.dist.getOrElse(2) { 0.0 },
                w960.dist.getOrElse(3) { 0.0 },
            ),
        )
        sb.append("  distortion_model: radtan\n")
        sb.append(us("  intrinsics: [%.9f, %.9f, %.9f, %.9f]\n", w960.fx, w960.fy, w960.cx, w960.cy))
        sb.append(us("  resolution: [%d, %d]\n", w960.width, w960.height))
        sb.append("  rostopic: /cam0/image_raw\n")
        sb.append(us("  timeshift_cam_imu: %.9f\n", camImu.tdWideSec))

        sb.append("cam1:\n")
        sb.append("  T_cam_imu:\n")
        appendMatrix4Yaml(sb, "    ", camImu.tUwImu)
        sb.append("  T_cn_cnm1:\n")
        appendMatrix4Yaml(sb, "    ", stereo.tUwFromWide)
        sb.append("  cam_overlaps: [0]\n")
        sb.append("  camera_model: pinhole\n")
        sb.append(
            us(
                "  distortion_coeffs: [%.12f, %.12f, %.12f, %.12f]\n",
                u960.dist.getOrElse(0) { 0.0 },
                u960.dist.getOrElse(1) { 0.0 },
                u960.dist.getOrElse(2) { 0.0 },
                u960.dist.getOrElse(3) { 0.0 },
            ),
        )
        sb.append("  distortion_model: radtan\n")
        sb.append(us("  intrinsics: [%.9f, %.9f, %.9f, %.9f]\n", u960.fx, u960.fy, u960.cx, u960.cy))
        sb.append(us("  resolution: [%d, %d]\n", u960.width, u960.height))
        sb.append("  rostopic: /cam1/image_raw\n")
        sb.append(us("  timeshift_cam_imu: %.9f\n", camImu.tdUwSec))
        return sb.toString()
    }

    fun formatImuNoiseYaml(noise: ImuNoiseResult): String {
        val accNd = noise.vioAccelNd
        val gyrNd = noise.vioGyroNd
        val accRw = noise.accelRw.coerceIn(1e-5, 1e-2)
        val gyrRw = noise.gyroRw.coerceIn(1e-6, 1e-3)
        val rate = noise.rateHz.coerceIn(50.0, 2000.0)
        return us(
            "%%YAML:1.0\n\n" +
                "imu0:\n" +
                "  T_i_b:\n" +
                "    - [1.0, 0.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 0.0, 1.0]\n" +
                "  accelerometer_noise_density: %.6e\n" +
                "  accelerometer_random_walk: %.6e\n" +
                "  gyroscope_noise_density: %.6e\n" +
                "  gyroscope_random_walk: %.6e\n" +
                "  rostopic: /imu0\n" +
                "  time_offset: 0.0\n" +
                "  update_rate: %.1f\n" +
                "  model: \"kalibr\"\n" +
                "  Tw:\n" +
                "    - [1.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0]\n" +
                "  R_IMUtoGYRO:\n" +
                "    - [1.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0]\n" +
                "  Ta:\n" +
                "    - [1.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0]\n" +
                "  R_IMUtoACC:\n" +
                "    - [1.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0]\n" +
                "  Tg:\n" +
                "    - [0.0, 0.0, 0.0]\n" +
                "    - [0.0, 0.0, 0.0]\n" +
                "    - [0.0, 0.0, 0.0]\n",
            accNd, accRw, gyrNd, gyrRw, rate,
        )
    }

    private fun escapeJson(s: String): String =
        s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n").replace("\r", "\\r")

    fun formatIntrinsicsJson(
        cam: CamIntrinsics,
        lensRole: String,
        focusDiopters: Double?,
        source: String = SOURCE_TAG,
        cameraId: String? = null,
    ): String {
        val c = cam.toCanonical960()
        val d = DoubleArray(5) { i -> c.dist.getOrElse(i) { 0.0 } }
        val sb = StringBuilder(384)
        sb.append("{\n")
        sb.append(us("  \"fx\": %.9f,\n", c.fx))
        sb.append(us("  \"fy\": %.9f,\n", c.fy))
        sb.append(us("  \"cx\": %.9f,\n", c.cx))
        sb.append(us("  \"cy\": %.9f,\n", c.cy))
        sb.append("  \"dist\": [\n")
        for (i in 0..4) {
            sb.append(us("    %.12f%s\n", d[i], if (i < 4) "," else ""))
        }
        sb.append("  ],\n")
        sb.append(us("  \"width\": %d,\n", c.width))
        sb.append(us("  \"height\": %d,\n", c.height))
        if (focusDiopters != null && focusDiopters.isFinite() && focusDiopters > 0.01) {
            sb.append(us("  \"focus_diopters\": %.3f,\n", focusDiopters))
        }
        if (!cameraId.isNullOrBlank()) {
            sb.append("  \"camera_id\": \"").append(escapeJson(cameraId.trim())).append("\",\n")
        }
        sb.append("  \"calibrated\": true,\n")
        sb.append("  \"lens_role\": \"").append(escapeJson(lensRole)).append("\",\n")
        sb.append("  \"source\": \"").append(escapeJson(source)).append("\",\n")
        if (c.distModel.isNotBlank()) {
            sb.append("  \"dist_model\": \"").append(escapeJson(c.distModel)).append("\",\n")
        }
        if (c.coveragePct.isFinite() && c.coveragePct > 0.5) {
            sb.append(us("  \"coverage_pct\": %.1f,\n", c.coveragePct))
        }
        val edgePx = if (c.edgeDistortPx960.isFinite()) c.edgeDistortPx960 else cornerDistortionPx960(c)
        if (edgePx.isFinite()) {
            sb.append(us("  \"edge_distort_px\": %.2f,\n", edgePx))
        }
        sb.append(us("  \"rms_px\": %.3f\n", c.rmsPx))
        sb.append("}\n")
        return sb.toString()
    }

    fun formatStereoExtrinsicsJson(
        stereo: StereoResult,
        source: String = SOURCE_TAG,
        pairKey: String? = null,
        factoryBaselineMeters: Double? = null,
        stereoRotCheckDeg: Double? = null,
    ): String {
        fun arr16(a: DoubleArray): String = a.joinToString(",\n    ") { us("%.12f", it) }
        return buildString(768) {
            append("{\n")
            append("  \"source\": \"").append(escapeJson(source)).append("\",\n")
            if (!pairKey.isNullOrBlank()) {
                append("  \"pair_key\": \"").append(escapeJson(pairKey.trim())).append("\",\n")
            }
            append(us("  \"baseline_meters\": %.12f,\n", stereo.baselineMeters))
            if (factoryBaselineMeters != null && factoryBaselineMeters.isFinite() && factoryBaselineMeters >= 0.003) {
                append(us("  \"factory_baseline_meters\": %.12f,\n", factoryBaselineMeters))
            }
            append(us("  \"relative_angle_deg\": %.9f,\n", stereo.relativeAngleDeg))
            if (stereoRotCheckDeg != null && stereoRotCheckDeg.isFinite() && stereoRotCheckDeg > 0.001) {
                append(us("  \"stereo_rot_check_deg\": %.4f,\n", stereoRotCheckDeg))
            }
            append(us("  \"rms_px\": %.4f,\n", stereo.rmsPx))
            append("  \"t_wide_from_uw\": [\n    ").append(arr16(stereo.tWideFromUw)).append("\n  ],\n")
            append("  \"t_uw_from_wide\": [\n    ").append(arr16(stereo.tUwFromWide)).append("\n  ]\n")
            append("}\n")
        }
    }

    /**
     * Formats calibrated raw IMU gyro/accel biases into `files/imu_bias_prior.json` for SuperVINS
     * cold-start seeding (soft initial guess only). Returns null if either vector fails sanity
     * bounds (`|bg| < 0.25 rad/s`, `|ba| < 1.5 m/s^2`, all finite).
     */
    fun formatImuBiasPriorJson(
        bg: DoubleArray,
        ba: DoubleArray,
        source: String = SOURCE_TAG,
    ): String? {
        if (bg.size < 3 || ba.size < 3) return null
        if (!bg[0].isFinite() || !bg[1].isFinite() || !bg[2].isFinite()) return null
        if (!ba[0].isFinite() || !ba[1].isFinite() || !ba[2].isFinite()) return null
        val bgNorm = sqrt(bg[0] * bg[0] + bg[1] * bg[1] + bg[2] * bg[2])
        val baNorm = sqrt(ba[0] * ba[0] + ba[1] * ba[1] + ba[2] * ba[2])
        if (!bgNorm.isFinite() || bgNorm >= MAX_BG_PRIOR_RAD_S) return null
        if (!baNorm.isFinite() || baNorm >= MAX_BA_PRIOR_MPS2) return null
        return buildString(192) {
            append("{\n")
            append("  \"source\": \"").append(escapeJson(source)).append("\",\n")
            append(us("  \"bg\": [%.9f, %.9f, %.9f],\n", bg[0], bg[1], bg[2]))
            append(us("  \"ba\": [%.9f, %.9f, %.9f]\n", ba[0], ba[1], ba[2]))
            append("}\n")
        }
    }

    /** Copies any existing managed calibration files into `filesDir/calib-backup-<stamp>/`. */
    fun backupExisting(
        filesDir: File,
        stamp: String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()),
    ): File? {
        val vioDir = File(filesDir, "openvins-config")
        val existingRoot = ROOT_FILES.map { File(filesDir, it) }.filter { it.exists() && it.isFile }
        val existingVio = VIO_FILES.map { File(vioDir, it) }.filter { it.exists() && it.isFile }
        if (existingRoot.isEmpty() && existingVio.isEmpty()) return null

        val backupDir = File(filesDir, "$BACKUP_PREFIX$stamp").apply { mkdirs() }
        for (src in existingRoot) {
            src.copyTo(File(backupDir, src.name), overwrite = true)
        }
        if (existingVio.isNotEmpty()) {
            val backupVio = File(backupDir, "openvins-config").apply { mkdirs() }
            for (src in existingVio) {
                src.copyTo(File(backupVio, src.name), overwrite = true)
            }
        }
        return backupDir
    }

    fun listBackups(filesDir: File): List<File> =
        filesDir.listFiles { f -> f.isDirectory && f.name.startsWith(BACKUP_PREFIX) }
            ?.sortedByDescending { it.name }
            ?: emptyList()

    /** Restores a backup folder created by [backupExisting] back into active calibration paths. */
    fun restoreBackup(filesDir: File, backupDir: File): Int {
        if (!backupDir.exists() || !backupDir.isDirectory) return 0
        var count = 0
        for (name in ROOT_FILES) {
            val src = File(backupDir, name)
            if (src.exists() && src.isFile) {
                src.copyTo(File(filesDir, name), overwrite = true)
                count++
            }
        }
        val srcVioDir = File(backupDir, "openvins-config")
        if (srcVioDir.exists() && srcVioDir.isDirectory) {
            val dstVioDir = File(filesDir, "openvins-config").apply { mkdirs() }
            for (name in VIO_FILES) {
                val src = File(srcVioDir, name)
                if (src.exists() && src.isFile) {
                    src.copyTo(File(dstVioDir, name), overwrite = true)
                    count++
                }
            }
        }
        return count
    }

    /** Evaluates worst-case Brown-Conrady corner pixel shift scaled to 960w. */
    fun cornerDistortionPx960(cam: CamIntrinsics): Double {
        val c = cam.toCanonical960()
        if (c.fx <= 10.0 || c.fy <= 10.0 || c.width <= 0) return Double.NaN
        val k1 = c.dist.getOrElse(0) { 0.0 }
        val k2 = c.dist.getOrElse(1) { 0.0 }
        val p1 = c.dist.getOrElse(2) { 0.0 }
        val p2 = c.dist.getOrElse(3) { 0.0 }
        val xs = doubleArrayOf(0.0, 0.5 * c.width, c.width.toDouble())
        val ys = doubleArrayOf(0.0, 0.5 * c.height, c.height.toDouble())
        var maxShift = 0.0
        for (u in xs) {
            for (v in ys) {
                val x = (u - c.cx) / c.fx
                val y = (v - c.cy) / c.fy
                val r2 = x * x + y * y
                val rad = k1 * r2 + k2 * r2 * r2
                val dx = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
                val dy = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
                val px = hypot(dx * c.fx, dy * c.fy)
                if (px.isFinite() && px > maxShift) maxShift = px
            }
        }
        return maxShift
    }

    /**
     * Verifies Brown-Conrady distortion is strictly monotonic, bijective across the entire sensor
     * (including 108% corners), and free of outer-edge `k2 * r^4` extrapolation blowup for VIO.
     */
    fun validateDistortionVioSafe(cam: CamIntrinsics): Pair<Boolean, String> {
        val c = cam.toCanonical960()
        if (!c.fx.isFinite() || !c.fy.isFinite() || !c.cx.isFinite() || !c.cy.isFinite()) {
            return false to "non-finite intrinsics"
        }
        if (c.fx < 0.2 * c.width || c.fx > 2.5 * c.width || abs(c.fx - c.fy) / max(c.fx, c.fy) > 0.06) {
            return false to "implausible focal length (${c.fx}, ${c.fy})"
        }
        if (abs(c.cx - 0.5 * c.width) > 0.06 * c.width || abs(c.cy - 0.5 * c.height) > 0.06 * c.height) {
            return false to "principal point drifted too far from center (${c.cx}, ${c.cy})"
        }
        val k1 = c.dist.getOrElse(0) { 0.0 }
        val k2 = c.dist.getOrElse(1) { 0.0 }
        val p1 = c.dist.getOrElse(2) { 0.0 }
        val p2 = c.dist.getOrElse(3) { 0.0 }
        if (!k1.isFinite() || !k2.isFinite() || !p1.isFinite() || !p2.isFinite()) {
            return false to "non-finite distortion"
        }
        if (abs(p1) > 0.010 || abs(p2) > 0.010) {
            return false to "tangential distortion too large (p1=$p1, p2=$p2)"
        }
        val rCorner = hypot(
            max(c.cx, c.width - c.cx) / c.fx,
            max(c.cy, c.height - c.cy) / c.fy,
        )
        if (!rCorner.isFinite() || rCorner < 0.1 || rCorner > 4.0) {
            return false to "invalid corner radius"
        }
        for (i in 1..24) {
            val r = rCorner * 1.08 * (i.toDouble() / 24.0)
            val r2 = r * r
            val r4 = r2 * r2
            val rad = 1.0 + k1 * r2 + k2 * r4
            val dRadDr = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4
            if (rad !in 0.55..1.45 || dRadDr < 0.35) {
                return false to us("non-monotonic radial distortion at r=%.2f (rad=%.2f, d=%.2f)", r, rad, dRadDr)
            }
        }
        val r2c = rCorner * rCorner
        val r4c = r2c * r2c
        val k2CornerPx = abs(k2) * r4c * rCorner * c.fx
        val radCornerPx = abs(k1 * r2c + k2 * r4c) * rCorner * c.fx
        if (k2CornerPx > 0.055 * c.width) {
            return false to us("outer-edge k2 blowup (%.1f px @ 960w, k2=%.4f)", k2CornerPx, k2)
        }
        if (radCornerPx > 0.095 * c.width) {
            return false to us("excessive radial corner warp (%.1f px @ 960w)", radCornerPx)
        }
        for (iy in 0..4) {
            val y = (iy * 0.25 * c.height - c.cy) / c.fy
            for (ix in 0..4) {
                val x = (ix * 0.25 * c.width - c.cx) / c.fx
                val r2 = x * x + y * y
                val rad = 1.0 + r2 * (k1 + r2 * k2)
                val dRad = k1 + 2.0 * r2 * k2
                val j00 = rad + 2.0 * x * x * dRad + 2.0 * p1 * y + 6.0 * p2 * x
                val j01 = 2.0 * x * y * dRad + 2.0 * p1 * x + 2.0 * p2 * y
                val j11 = rad + 2.0 * y * y * dRad + 2.0 * p2 * x + 6.0 * p1 * y
                val det = j00 * j11 - j01 * j01
                if (!det.isFinite() || det < 0.25) {
                    return false to us("distortion Jacobian singular (det=%.2f)", det)
                }
            }
        }
        return true to "ok"
    }

    /**
     * Validates all generated YAMLs/JSONs, backs up existing calibration files, and atomically
     * writes the complete calibrated rig configuration.
     */
    fun saveAll(
        filesDir: File,
        result: RigCalibResult,
        stamp: String = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()),
    ): SaveSummary {
        val (wideDistOk, wideDistMsg) = validateDistortionVioSafe(result.wide)
        require(wideDistOk) { "Wide lens failed VIO distortion safety check: $wideDistMsg" }
        val wideYaml = formatSingleKalibrYaml(
            result.wide, result.camImu.tWideImu, result.camImu.tdWideSec, "/cam0/image_raw",
        )
        val wideCheck = VioCalibrationProfile.validate(wideYaml)
        require(wideCheck.ok) { "Generated Wide Kalibr YAML failed validation: ${wideCheck.message}" }

        var stereoYaml: String? = null
        var uwYaml: String? = null
        var uwJson: String? = null
        var stereoExtJson: String? = null

        if (result.hasStereo) {
            val uw = result.uw!!
            val (uwDistOk, uwDistMsg) = validateDistortionVioSafe(uw)
            require(uwDistOk) { "Ultrawide lens failed VIO distortion safety check: $uwDistMsg" }
            val stereo = result.stereo!!
            val sy = formatStereoKalibrYaml(result.wide, uw, stereo, result.camImu)
            val parsed = VioCalibrationProfile.parseStereoKalibrYaml(sy)
                ?: throw IllegalArgumentException("Generated stereo Kalibr YAML failed parser self-check")
            require(abs(parsed.baselineMeters - stereo.baselineMeters) < 1e-4) {
                "Stereo YAML baseline mismatch after round-trip"
            }
            stereoYaml = sy
            uwYaml = formatSingleKalibrYaml(uw, result.camImu.tUwImu, result.camImu.tdUwSec, "/cam0/image_raw")
            require(VioCalibrationProfile.validate(uwYaml).ok) { "Generated UW Kalibr YAML failed validation" }
            uwJson = formatIntrinsicsJson(uw, "ultrawide", focusDiopters = null, cameraId = result.uwCameraId)
            stereoExtJson = formatStereoExtrinsicsJson(
                stereo,
                pairKey = result.pairKey,
                factoryBaselineMeters = result.factoryBaselineMeters.takeIf { it.isFinite() && it >= 0.003 },
                stereoRotCheckDeg = result.camImu.stereoRotCheckDeg.takeIf { it.isFinite() && it > 0.001 },
            )
        }

        val wideJson = formatIntrinsicsJson(
            result.wide, "wide",
            focusDiopters = result.refFocusDiopters.takeIf { it.isFinite() && it > 0.05 },
            cameraId = result.wideCameraId,
        )
        val imuYaml = result.imuNoise?.let { formatImuNoiseYaml(it) }
        val biasPriorJson = formatImuBiasPriorJson(result.camImu.bg, result.camImu.ba)
            ?: result.imuNoise?.bg0?.let { bg0 ->
                formatImuBiasPriorJson(bg0, doubleArrayOf(0.0, 0.0, 0.0))
            }

        // Backup BEFORE modifying any active calibration file!
        val backupDir = backupExisting(filesDir, stamp)
        val vioDir = File(filesDir, "openvins-config").apply { mkdirs() }
        val written = ArrayList<String>()

        fun writeAtomic(target: File, text: String, label: String) {
            val tmp = File(target.parentFile, "${target.name}.tmp")
            tmp.writeText(text)
            if (!tmp.renameTo(target)) {
                target.writeText(text)
                tmp.delete()
            }
            written.add(label)
        }

        writeAtomic(File(filesDir, "live_intrinsics.json"), wideJson, "live_intrinsics.json")
        writeAtomic(File(vioDir, "kalibr_imucam_chain.yaml"), wideYaml, "openvins-config/kalibr_imucam_chain.yaml")
        writeAtomic(File(vioDir, "kalibr_imucam_chain_wide.yaml"), wideYaml, "openvins-config/kalibr_imucam_chain_wide.yaml")

        if (stereoYaml != null && uwYaml != null && uwJson != null && stereoExtJson != null) {
            writeAtomic(File(vioDir, "kalibr_imucam_chain_stereo.yaml"), stereoYaml, "openvins-config/kalibr_imucam_chain_stereo.yaml")
            writeAtomic(File(vioDir, "kalibr_imucam_chain_uw.yaml"), uwYaml, "openvins-config/kalibr_imucam_chain_uw.yaml")
            writeAtomic(File(filesDir, "live_intrinsics_uw.json"), uwJson, "live_intrinsics_uw.json")
            writeAtomic(File(filesDir, "stereo_extrinsics.json"), stereoExtJson, "stereo_extrinsics.json")
        }
        if (imuYaml != null) {
            writeAtomic(File(vioDir, "kalibr_imu_chain.yaml"), imuYaml, "openvins-config/kalibr_imu_chain.yaml")
        }
        if (biasPriorJson != null) {
            writeAtomic(File(filesDir, IMU_BIAS_PRIOR_FILE), biasPriorJson, IMU_BIAS_PRIOR_FILE)
        }

        // Keep wide_focus_curve.json in sync with the newly saved Wide intrinsics (the previous
        // file is already preserved in backupDir above). If existing focus stops disagree with
        // the new Wide K (>3.5 px / >2.5%) or carry >3.5 px residual, remove the stale curve so
        // Factory(0D) + fresh Kalibr breathing takes over cleanly until re-calibrated.
        val focusCurveFile = File(filesDir, FocusIntrinsicsModel.FILE_NAME)
        if (focusCurveFile.isFile && focusCurveFile.length() > 20L) {
            val newRefD = result.refFocusDiopters
            val existingCurve = runCatching {
                FocusIntrinsicsModel.fromJson(JSONObject(focusCurveFile.readText()))
            }.getOrNull()
            if (existingCurve != null && newRefD.isFinite() && newRefD in 0.2..12.0) {
                val w960 = result.wide.toCanonical960()
                val newWideAnchor = FocusIntrinsicsModel.Anchor(
                    focusDiopters = newRefD,
                    fx = w960.fx,
                    fy = w960.fy,
                    cx = w960.cx,
                    cy = w960.cy,
                    width = w960.width.toDouble(),
                    height = w960.height.toDouble(),
                    rmsPx = result.wide.rmsPx.takeIf { it.isFinite() && it > 0.05 } ?: 0.5,
                    source = SOURCE_TAG,
                )
                val stale = FocusIntrinsicsModel.isCurveStaleAgainstBase(
                    parsed = existingCurve,
                    baseAnchor = newWideAnchor,
                    curveMtimeMs = 1L,
                    baseMtimeMs = 10_000L,
                )
                if (stale) {
                    focusCurveFile.delete()
                } else {
                    val keptAnchors = existingCurve.anchors.filterNot {
                        it.source == SOURCE_TAG || it.source == "kalibr" || it.source.startsWith("kalibr_")
                    } + newWideAnchor
                    val synced = FocusIntrinsicsModel(
                        refDiopters = newRefD,
                        focalLengthMm = existingCurve.focalLengthMm,
                        anchors = keptAnchors.sortedBy { it.focusDiopters },
                    )
                    if (synced.hasEmpiricalCurve && (synced.fittedCurve?.maxResidualPx960 ?: 99.0) <= 3.5) {
                        writeAtomic(focusCurveFile, synced.toJson().toString(2), FocusIntrinsicsModel.FILE_NAME)
                    } else {
                        focusCurveFile.delete()
                    }
                }
            } else {
                focusCurveFile.delete()
            }
        }

        return SaveSummary(
            backupDir = backupDir,
            filesWritten = written,
            hasStereo = result.hasStereo,
        )
    }

    /** Formats a clean human-readable review summary for the user before committing to disk. */
    fun formatReviewSummary(r: RigCalibResult): String = buildString {
        val report = CalibrationQuality.assessFullRig(
            result = r,
            widePriorFx960 = r.widePriorFx960.takeIf { it.isFinite() && it > 50.0 },
            uwPriorFx960 = r.uwPriorFx960.takeIf { it.isFinite() && it > 50.0 },
            factoryBaselineMeters = r.factoryBaselineMeters.takeIf { it.isFinite() && it >= 0.003 },
        )
        append("Overall Quality: [${report.overall.label}]\n\n")
        val w960 = r.wide.toCanonical960()
        val wEdge = if (r.wide.edgeDistortPx960.isFinite()) r.wide.edgeDistortPx960 else cornerDistortionPx960(w960)
        val wModel = r.wide.distModel.ifEmpty { "radtan" }
        val wCov = if (r.wide.coveragePct > 1.0) us(" · cov %.0f%%", r.wide.coveragePct) else ""
        append(
            us(
                "Wide lens [%s] (%.1f D · %dx%d):\n  fx=%.1f  fy=%.1f  cx=%.1f  cy=%.1f  (RMS %.2f px)\n" +
                    "  dist(%s)=[%.3f, %.3f] · corner %.1f px%s\n",
                report.wide.grade.label,
                r.refFocusDiopters, w960.width, w960.height, w960.fx, w960.fy, w960.cx, w960.cy, r.wide.rmsPx,
                wModel, w960.dist.getOrElse(0) { 0.0 }, w960.dist.getOrElse(1) { 0.0 }, wEdge, wCov,
            ),
        )
        if (report.wide.reasons.isNotEmpty()) {
            append("  note: ").append(report.wide.reasonsJoined).append('\n')
        }
        if (r.uw != null && r.stereo != null) {
            val u960 = r.uw.toCanonical960()
            val uEdge = if (r.uw.edgeDistortPx960.isFinite()) r.uw.edgeDistortPx960 else cornerDistortionPx960(u960)
            val uModel = r.uw.distModel.ifEmpty { "radtan" }
            val uCov = if (r.uw.coveragePct > 1.0) us(" · cov %.0f%%", r.uw.coveragePct) else ""
            append(
                us(
                    "\nUltrawide lens [%s] (%dx%d):\n  fx=%.1f  fy=%.1f  cx=%.1f  cy=%.1f  (RMS %.2f px)\n" +
                        "  dist(%s)=[%.3f, %.3f] · corner %.1f px%s\n",
                    report.uw?.grade?.label ?: "-",
                    u960.width, u960.height, u960.fx, u960.fy, u960.cx, u960.cy, r.uw.rmsPx,
                    uModel, u960.dist.getOrElse(0) { 0.0 }, u960.dist.getOrElse(1) { 0.0 }, uEdge, uCov,
                ),
            )
            if (report.uw != null && report.uw.reasons.isNotEmpty()) {
                append("  note: ").append(report.uw.reasonsJoined).append('\n')
            }
            append(
                us(
                    "\nStereo rig [%s]:\n  baseline %.2f mm · angle %.2f° · stereo RMS %.2f px\n",
                    report.stereo?.grade?.label ?: "-",
                    r.stereo.baselineMeters * 1000.0, r.stereo.relativeAngleDeg, r.stereo.rmsPx,
                ),
            )
            if (report.stereo != null && report.stereo.reasons.isNotEmpty()) {
                append("  note: ").append(report.stereo.reasonsJoined).append('\n')
            }
        }
        val ci = r.camImu
        val primMat = if (ci.primaryCam == "uw") ci.tUwImu else ci.tWideImu
        val primLever = ci.leverArmMm(primMat)
        append(
            us(
                "\nCamera ↔ IMU [%s] (%s anchor):\n  rot RMS %.2f° (%d pairs) · accel RMS %.3f m/s (%d triples)\n" +
                    "  lever arm %.1f mm (%.1f, %.1f, %.1f mm)\n" +
                    "  Wide td %+.2f ms",
                report.camImu.grade.label,
                ci.primaryCam.uppercase(Locale.US),
                ci.rotRmsDeg, ci.rotPairs, ci.accelRmsMps, ci.accelTriples,
                primLever, primMat[3] * 1000.0, primMat[7] * 1000.0, primMat[11] * 1000.0,
                ci.tdWideSec * 1000.0,
            ),
        )
        if (r.hasStereo) {
            append(us(" · UW td %+.2f ms", ci.tdUwSec * 1000.0))
            if (ci.stereoRotCheckDeg > 0.001) {
                append(us("\n  stereo-IMU cross-check: %.2f°", ci.stereoRotCheckDeg))
            }
        }
        if (report.camImu.reasons.isNotEmpty()) {
            append("\n  note: ").append(report.camImu.reasonsJoined)
        }
        append('\n')
        if (r.imuNoise != null) {
            val n = r.imuNoise
            append(
                us(
                    "\nIMU noise (%.0f Hz):\n  raw acc %.2e · gyr %.2e\n  VIO acc %.2e · gyr %.2e\n",
                    n.rateHz, n.accelNd, n.gyroNd, n.vioAccelNd, n.vioGyroNd,
                ),
            )
        }
        append("\nExisting calibration files will be backed up automatically before saving.")
    }
}
