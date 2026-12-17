package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Validation and parsing for single-camera and stereo Kalibr camera-IMU calibration profiles
 * (`camchain-imucam.yaml`: `cam0`, optional `cam1`, `T_cam_imu`, `T_cn_cnm1`, `timeshift_cam_imu`).
 *
 * Pure Kotlin so the loader in [CalibrationActivity] can be tested on the JVM.
 */
object VioCalibrationProfile {

    data class Result(
        val ok: Boolean,
        val message: String,
        val timeshiftMs: Double = 0.0,
        val translationMm: DoubleArray = DoubleArray(3),
    )

    data class CamSection(
        val key: String,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val dist: DoubleArray,
        val width: Int,
        val height: Int,
        val tCamImu16: DoubleArray,
        val timeshiftS: Double,
        val tCnCnm1_16: DoubleArray?,
        val rawSectionYaml: String,
    )

    data class StereoKalibrProfile(
        val cam0: CamSection,
        val cam1: CamSection,
        /** 4x4 row-major SE(3): X_cam1 = T_cam1_from_cam0 * X_cam0 (metres). */
        val tCam1FromCam0: DoubleArray,
        /** 4x4 row-major SE(3): X_cam0 = T_cam0_from_cam1 * X_cam1 (metres). */
        val tCam0FromCam1: DoubleArray,
        val baselineMeters: Double,
        val relativeAngleDeg: Double,
    )

    data class ResolvedStereoRoles(
        val wide: CamSection,
        val uw: CamSection,
        /** True when input `cam0` was Wide; false when input `cam0` was Ultrawide. */
        val cam0WasWide: Boolean,
        /** 4x4 row-major SE(3): X_wide = T_wide_from_uw * X_uw (metres). */
        val tWideFromUw: DoubleArray,
        /** 4x4 row-major SE(3): X_uw = T_uw_from_wide * X_wide (metres). */
        val tUwFromWide: DoubleArray,
    )

    private val MATRIX_ROW = Regex("^-\\s*\\[([^\\]]*)\\]")

    /**
     * Resolves which camera section in a stereo Kalibr YAML is Wide (narrower FOV, larger `fx / width`)
     * vs Ultrawide (wider FOV, smaller `fx / width`), flipping the relative stereo transform whenever
     * the file was recorded with `cam0 = UW, cam1 = Wide`.
     */
    fun resolveWideAndUw(p: StereoKalibrProfile): ResolvedStereoRoles {
        val ratio0 = p.cam0.fx / p.cam0.width.toDouble()
        val ratio1 = p.cam1.fx / p.cam1.width.toDouble()
        val cam0IsWide = ratio0 >= ratio1
        return if (cam0IsWide) {
            ResolvedStereoRoles(
                wide = p.cam0,
                uw = p.cam1,
                cam0WasWide = true,
                tWideFromUw = p.tCam0FromCam1,
                tUwFromWide = p.tCam1FromCam0,
            )
        } else {
            ResolvedStereoRoles(
                wide = p.cam1,
                uw = p.cam0,
                cam0WasWide = false,
                tWideFromUw = p.tCam1FromCam0,
                tUwFromWide = p.tCam0FromCam1,
            )
        }
    }

    /**
     * Pins [r]'s inter-camera stereo baseline magnitude `||t||` to [fixedBaselineMeters] (when valid >= 3 mm)
     * while preserving calibrated relative rotation `R`, unit epipolar direction `t / ||t||`, and Wide's
     * camera-IMU transform, updating `tWideFromUw`, `tUwFromWide`, and `uw.tCamImu16` consistently.
     */
    fun pinBaseline(r: ResolvedStereoRoles, fixedBaselineMeters: Double): ResolvedStereoRoles {
        if (!fixedBaselineMeters.isFinite() || fixedBaselineMeters < 0.003) return r
        val tUwFromWidePinned = StereoCameraRig.pinTransformBaseline(r.tUwFromWide, fixedBaselineMeters)
        val tWideFromUwPinned = StereoCameraRig.invertSe3(tUwFromWidePinned)
        val uwTImuPinned = StereoCameraRig.mul4x4(tUwFromWidePinned, r.wide.tCamImu16)
        val uwYamlPinned = VioRunner.replaceKalibrTcamImu(r.uw.rawSectionYaml, uwTImuPinned)
        return r.copy(
            uw = r.uw.copy(
                tCamImu16 = uwTImuPinned,
                tCnCnm1_16 = tUwFromWidePinned,
                rawSectionYaml = uwYamlPinned,
            ),
            tWideFromUw = tWideFromUwPinned,
            tUwFromWide = tUwFromWidePinned,
        )
    }

    /**
     * Formats a canonical stereo Kalibr YAML with `cam0 = Wide`, `cam1 = Ultrawide`, and
     * `T_cn_cnm1 = T_uw_from_wide` (the convention expected by `VioRunner.syncStereoSuperVinsConfig`).
     */
    fun formatCanonicalStereoYaml(r: ResolvedStereoRoles): String {
        fun us(fmt: String, vararg args: Any): String = String.format(java.util.Locale.US, fmt, *args)
        fun appendMat4(sb: StringBuilder, m: DoubleArray) {
            for (row in 0..2) {
                sb.append(
                    us(
                        "    - [%.12f, %.12f, %.12f, %.12f]\n",
                        m[row * 4], m[row * 4 + 1], m[row * 4 + 2], m[row * 4 + 3],
                    ),
                )
            }
            sb.append("    - [0.0, 0.0, 0.0, 1.0]\n")
        }
        val sb = StringBuilder(1400)
        sb.append("%YAML:1.0\n\n")
        sb.append("cam0:\n")
        sb.append("  T_cam_imu:\n")
        appendMat4(sb, r.wide.tCamImu16)
        sb.append("  cam_overlaps: [1]\n")
        sb.append("  camera_model: pinhole\n")
        sb.append(
            us(
                "  distortion_coeffs: [%.12f, %.12f, %.12f, %.12f]\n",
                r.wide.dist.getOrElse(0) { 0.0 },
                r.wide.dist.getOrElse(1) { 0.0 },
                r.wide.dist.getOrElse(2) { 0.0 },
                r.wide.dist.getOrElse(3) { 0.0 },
            ),
        )
        sb.append("  distortion_model: radtan\n")
        sb.append(us("  intrinsics: [%.9f, %.9f, %.9f, %.9f]\n", r.wide.fx, r.wide.fy, r.wide.cx, r.wide.cy))
        sb.append(us("  resolution: [%d, %d]\n", r.wide.width, r.wide.height))
        sb.append("  rostopic: /cam0/image_raw\n")
        sb.append(us("  timeshift_cam_imu: %.9f\n", r.wide.timeshiftS))

        sb.append("cam1:\n")
        sb.append("  T_cam_imu:\n")
        appendMat4(sb, r.uw.tCamImu16)
        sb.append("  T_cn_cnm1:\n")
        appendMat4(sb, r.tUwFromWide)
        sb.append("  cam_overlaps: [0]\n")
        sb.append("  camera_model: pinhole\n")
        sb.append(
            us(
                "  distortion_coeffs: [%.12f, %.12f, %.12f, %.12f]\n",
                r.uw.dist.getOrElse(0) { 0.0 },
                r.uw.dist.getOrElse(1) { 0.0 },
                r.uw.dist.getOrElse(2) { 0.0 },
                r.uw.dist.getOrElse(3) { 0.0 },
            ),
        )
        sb.append("  distortion_model: radtan\n")
        sb.append(us("  intrinsics: [%.9f, %.9f, %.9f, %.9f]\n", r.uw.fx, r.uw.fy, r.uw.cx, r.uw.cy))
        sb.append(us("  resolution: [%d, %d]\n", r.uw.width, r.uw.height))
        sb.append("  rostopic: /cam1/image_raw\n")
        sb.append(us("  timeshift_cam_imu: %.9f\n", r.uw.timeshiftS))
        return sb.toString()
    }

    private fun extractScalarField(text: String, key: String): String? {
        val m = Regex("(?m)^\\s*$key\\s*:\\s*([^#\\r\\n]+)").find(text) ?: return null
        return m.groupValues[1].trim().trim('"', '\'').lowercase(java.util.Locale.US)
    }

    private fun toStandaloneCam0Yaml(key: String, section: String): String {
        val sb = StringBuilder(section.length + 16)
        sb.append("%YAML:1.0\n\n")
        var skippingCn = false
        var replacedHeader = false
        for (raw in section.lineSequence()) {
            val trimmed = raw.trim()
            if (!replacedHeader && raw.startsWith("$key:")) {
                sb.append("cam0:").append(raw.removePrefix("$key:")).append('\n')
                replacedHeader = true
                continue
            }
            if (trimmed.startsWith("T_cn_cnm1:")) {
                skippingCn = true
                continue
            }
            if (skippingCn) {
                if (trimmed.isEmpty() || trimmed.startsWith("#") || MATRIX_ROW.containsMatchIn(trimmed)) {
                    continue
                }
                skippingCn = false
            }
            if (trimmed.startsWith("cam_overlaps:")) {
                sb.append("  cam_overlaps: []\n")
                continue
            }
            if (trimmed.startsWith("rostopic:")) {
                sb.append("  rostopic: /cam0/image_raw\n")
                continue
            }
            sb.append(raw).append('\n')
        }
        return sb.toString()
    }

    /** Splits a multi-camera Kalibr YAML into top-level `cam0:` / `cam1:` sections. */
    fun splitCamSections(text: String): Map<String, String> {
        val out = LinkedHashMap<String, StringBuilder>()
        var current: String? = null
        for (raw in text.lineSequence()) {
            val trimmed = raw.trim()
            if (trimmed.isEmpty() || trimmed.startsWith("%YAML") || trimmed.startsWith("#")) continue
            val isTopLevel = raw.isNotEmpty() && !raw[0].isWhitespace() && trimmed.endsWith(":")
            if (isTopLevel) {
                val key = trimmed.removeSuffix(":").trim()
                if (key.startsWith("cam")) {
                    current = key
                    out.getOrPut(key) { StringBuilder() }.append(raw).append('\n')
                } else {
                    current = null
                }
            } else if (current != null) {
                out[current]?.append(raw)?.append('\n')
            }
        }
        return out.mapValues { it.value.toString() }
    }

    /**
     * Parses and validates a stereo Kalibr `camchain-imucam.yaml` containing both `cam0:` and `cam1:`.
     * Returns null if the YAML does not contain a valid 2-camera stereo profile.
     */
    fun parseStereoKalibrYaml(text: String): StereoKalibrProfile? {
        if (text.isBlank() || text.length > 512 * 1024) return null
        val sections = splitCamSections(text)
        val s0 = sections["cam0"] ?: return null
        val s1 = sections["cam1"] ?: return null
        val c0 = parseCamSection("cam0", s0) ?: return null
        val c1 = parseCamSection("cam1", s1) ?: return null

        // Prefer Kalibr's explicit T_cn_cnm1 (cam1 <- cam0), else derive T_cam1_imu * inv(T_cam0_imu).
        val t10 = c1.tCnCnm1_16 ?: multiplySe3(c1.tCamImu16, invertSe3(c0.tCamImu16))
        val t01 = invertSe3(t10)
        val bx = t01[3]
        val by = t01[7]
        val bz = t01[11]
        val baseline = sqrt(bx * bx + by * by + bz * bz)
        if (!baseline.isFinite() || baseline < 0.002 || baseline > 1.0) return null
        val trace = (t01[0] + t01[5] + t01[10]).coerceIn(-1.0, 3.0)
        val angleDeg = Math.toDegrees(acos(((trace - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
        return StereoKalibrProfile(
            cam0 = c0,
            cam1 = c1,
            tCam1FromCam0 = t10,
            tCam0FromCam1 = t01,
            baselineMeters = baseline,
            relativeAngleDeg = angleDeg,
        )
    }

    private fun parseCamSection(key: String, section: String): CamSection? {
        val camModel = extractScalarField(section, "camera_model")
        val distModel = extractScalarField(section, "distortion_model")
        if (camModel != "pinhole" || distModel != "radtan") return null
        val tCamImu = parseMatrix4(section, "T_cam_imu:") ?: return null
        if (!isValidSe3Rotation(tCamImu)) return null
        val tCnCnm1 = parseMatrix4(section, "T_cn_cnm1:")?.takeIf(::isValidSe3Rotation)
        val intrM = Regex("(?m)^\\s*intrinsics\\s*:\\s*\\[([^\\]]+)\\]").find(section) ?: return null
        val resM = Regex("(?m)^\\s*resolution\\s*:\\s*\\[([^\\]]+)\\]").find(section) ?: return null
        val intr = intrM.groupValues[1].split(',').mapNotNull { it.trim().toDoubleOrNull() }
        val res = resM.groupValues[1].split(',').mapNotNull { it.trim().toIntOrNull() }
        if (intr.size < 4 || res.size < 2 || intr[0] <= 10.0 || intr[1] <= 10.0 || res[0] < 160 || res[1] < 120) {
            return null
        }
        val distM = Regex("(?m)^\\s*distortion_coeffs\\s*:\\s*\\[([^\\]]+)\\]").find(section)
        val distList = distM?.groupValues?.get(1)?.split(',')?.mapNotNull { it.trim().toDoubleOrNull() } ?: emptyList()
        val dist = DoubleArray(5) { i -> distList.getOrElse(i) { 0.0 } }
        val tsM = Regex("(?m)^\\s*timeshift_cam_imu\\s*:\\s*([-+0-9.eE]+)").find(section)
        val td = tsM?.groupValues?.get(1)?.toDoubleOrNull()?.takeIf { it.isFinite() && abs(it) <= 0.2 } ?: 0.0
        // Rewrite standalone YAML with `cam0:` header (stripping T_cn_cnm1) so single-cam consumers can read either camera cleanly.
        val standaloneYaml = toStandaloneCam0Yaml(key, section)
        return CamSection(
            key = key,
            fx = intr[0], fy = intr[1], cx = intr[2], cy = intr[3],
            dist = dist,
            width = res[0], height = res[1],
            tCamImu16 = tCamImu,
            timeshiftS = td,
            tCnCnm1_16 = tCnCnm1,
            rawSectionYaml = standaloneYaml,
        )
    }

    private fun parseMatrix4(text: String, keyPrefix: String): DoubleArray? {
        val rows = ArrayList<DoubleArray>(4)
        var active = false
        for (raw in text.lineSequence()) {
            val line = raw.trim()
            if (line.startsWith(keyPrefix)) {
                active = true
                rows.clear()
                continue
            }
            if (!active) continue
            if (line.isEmpty() || line.startsWith("#")) continue
            val m = MATRIX_ROW.find(line)
            if (m != null) {
                val values = m.groupValues[1].split(',').mapNotNull { it.trim().toDoubleOrNull() }
                if (values.size >= 4) rows.add(values.take(4).toDoubleArray())
                if (rows.size == 4) break
            } else {
                active = false
            }
        }
        if (rows.size < 3) return null
        val out = DoubleArray(16)
        for (r in 0 until 3) for (c in 0 until 4) out[r * 4 + c] = rows[r][c]
        out[15] = 1.0
        return out
    }

    private fun isValidSe3Rotation(m: DoubleArray): Boolean {
        if (m.any { !it.isFinite() }) return false
        var maxErr = 0.0
        for (i in 0 until 3) for (j in 0 until 3) {
            val dot = m[i * 4] * m[j * 4] + m[i * 4 + 1] * m[j * 4 + 1] + m[i * 4 + 2] * m[j * 4 + 2]
            maxErr = maxOf(maxErr, abs(dot - if (i == j) 1.0 else 0.0))
        }
        val det = m[0] * (m[5] * m[10] - m[6] * m[9]) -
            m[1] * (m[4] * m[10] - m[6] * m[8]) +
            m[2] * (m[4] * m[9] - m[5] * m[8])
        return maxErr <= 0.025 && abs(det - 1.0) <= 0.025
    }

    private fun invertSe3(m: DoubleArray): DoubleArray {
        val out = DoubleArray(16)
        for (r in 0 until 3) for (c in 0 until 3) out[r * 4 + c] = m[c * 4 + r]
        val tx = m[3]; val ty = m[7]; val tz = m[11]
        out[3] = -(out[0] * tx + out[1] * ty + out[2] * tz)
        out[7] = -(out[4] * tx + out[5] * ty + out[6] * tz)
        out[11] = -(out[8] * tx + out[9] * ty + out[10] * tz)
        out[15] = 1.0
        return out
    }

    private fun multiplySe3(a: DoubleArray, b: DoubleArray): DoubleArray {
        val out = DoubleArray(16)
        for (r in 0 until 4) {
            for (c in 0 until 4) {
                var s = 0.0
                for (k in 0 until 4) s += a[r * 4 + k] * b[k * 4 + c]
                out[r * 4 + c] = s
            }
        }
        return out
    }

    fun validate(text: String): Result {
        if (text.isBlank()) return Result(false, "file is empty")
        if (text.length > 512 * 1024) return Result(false, "file is too large for a camera-IMU profile")
        val camModel = extractScalarField(text, "camera_model")
        if (camModel != "pinhole") {
            return Result(false, "unsupported or missing camera_model '${camModel ?: "none"}' (expected pinhole)")
        }
        val distModel = extractScalarField(text, "distortion_model")
        if (distModel != "radtan") {
            return Result(false, "unsupported or missing distortion_model '${distModel ?: "none"}' (expected radtan)")
        }
        val rows = ArrayList<DoubleArray>()
        var inPose = false
        for (raw in text.lineSequence()) {
            val line = raw.trim()
            if (line.startsWith("T_cam_imu:")) {
                inPose = true
                continue
            }
            if (!inPose) continue
            if (line.isEmpty() || line.startsWith("#")) continue
            val m = MATRIX_ROW.find(line)
            if (m != null) {
                val values = m.groupValues[1].split(',').map { it.trim().toDoubleOrNull() }
                if (values.size >= 4 && values.take(4).all { it != null }) {
                    rows.add(values.take(4).map { it!! }.toDoubleArray())
                }
                if (rows.size == 4) break
            } else {
                inPose = false
            }
        }
        if (rows.size < 3) return Result(false, "no T_cam_imu matrix found (expected Kalibr camchain-imucam YAML)")
        val r = Array(3) { i -> DoubleArray(3) { j -> rows[i][j] } }
        if (r.any { row -> row.any { !it.isFinite() } }) return Result(false, "T_cam_imu contains non-finite numbers")
        // orthonormality: R R^T must be ~I and det ~ +1
        var maxErr = 0.0
        for (i in 0 until 3) for (j in 0 until 3) {
            val dot = r[i][0] * r[j][0] + r[i][1] * r[j][1] + r[i][2] * r[j][2]
            maxErr = maxOf(maxErr, abs(dot - if (i == j) 1.0 else 0.0))
        }
        val det = r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1]) -
            r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0]) +
            r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
        if (maxErr > 0.02) return Result(false, "T_cam_imu rotation is not orthonormal (max |R R^T - I| = " +
            String.format(java.util.Locale.US, "%.4f", maxErr) + ")")
        if (abs(det - 1.0) > 0.02) return Result(false, "T_cam_imu rotation determinant is not +1 (det = " +
            String.format(java.util.Locale.US, "%.4f", det) + ")")
        val ts = Regex("(?m)^\\s*timeshift_cam_imu:\\s*([-+0-9.eE]+)").find(text)
            ?: return Result(false, "no timeshift_cam_imu found")
        val td = ts.groupValues[1].toDoubleOrNull()
            ?: return Result(false, "timeshift_cam_imu is not a number")
        if (!td.isFinite() || abs(td) > 0.2) return Result(false, "timeshift_cam_imu out of range (|td| > 200 ms)")
        val t = doubleArrayOf(rows[0][3], rows[1][3], rows[2][3])
        return Result(true,
            "valid camera-IMU profile: timeshift " + String.format(java.util.Locale.US, "%.3f ms", td * 1000) +
                ", lever arm " + String.format(java.util.Locale.US, "%.1f, %.1f, %.1f mm", t[0] * 1000, t[1] * 1000, t[2] * 1000),
            td * 1000.0, DoubleArray(3) { t[it] * 1000.0 })
    }
}
