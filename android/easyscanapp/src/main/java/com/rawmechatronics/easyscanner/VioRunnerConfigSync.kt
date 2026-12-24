package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs
import com.rawmechatronics.easyscanner.VioRunner.Companion.TAG
import com.rawmechatronics.easyscanner.VioRunner.Companion.UW_OVERRIDE_MARKER
import com.rawmechatronics.easyscanner.VioRunner.Companion.effectiveCropFractionW
import com.rawmechatronics.easyscanner.VioRunner.Companion.formatStereoPyrYamlLines
import com.rawmechatronics.easyscanner.VioRunner.Companion.loadCalibratedUwIntrinsics
import com.rawmechatronics.easyscanner.VioRunner.Companion.parseKalibrTcamImu
import com.rawmechatronics.easyscanner.VioRunner.Companion.replaceKalibrTcamImu
import com.rawmechatronics.easyscanner.VioRunner.Companion.resolveStereoCam1FromImu
import com.rawmechatronics.easyscanner.VioRunner.Companion.scaleIntrinsicsWithCrop

/**
 * The VIO front-end consumes either the Wide camera (default) or the 120° Ultrawide camera
 * ([stereoVioCamera]), downscaled to 640x480.
 *
 * When [stereoVioCamera] is active, we back up the Wide `kalibr_imucam_chain.yaml` to
 * `kalibr_imucam_chain_wide.yaml`, compose `T_uw_imu = T_uw_wide * T_wide_imu`, and write
 * Ultrawide's scaled 640x480 intrinsics + distortion. When turned back off, the Wide backup
 * is restored verbatim so the user's Wide Kalibr calibration is never lost.
 */
/**
 * Writes (or removes) `supervins_stereo.yaml` for true paired-image Stereo + IMU SuperVINS
 * (`STEREO=1, NUM_OF_CAM=2`), including cam1's scaled 640x480 calibrated intrinsics, distortion,
 * inter-camera exposure-midpoint offset (`td_cam1 - td_cam0`), and `T_cam1_imu`.
 */
internal fun VioRunner.syncStereoSuperVinsConfig(dir: File) {
    val outFile = File(dir, "supervins_stereo.yaml")
    val stereoKalibr = runCatching {
        val f = File(dir, "kalibr_imucam_chain_stereo.yaml")
        if (f.isFile) VioCalibrationProfile.parseStereoKalibrYaml(f.readText()) else null
    }.getOrNull()
    // Kalibr convention: t_imu = t_cam + td, with cam0=Wide and cam1=UW in stereo YAML.
    // True elapsed time t_uw_true - t_wide_true = (ts_uw - ts_wide) + (td_UW - td_Wide).
    // When Logical Multi-Camera drives both physical sensors on the same hardware clock
    // (dt(uw-w) == 0.000 ms), zero out async Concurrent timeshift offset.
    stereoUwMinusWideTdSec = if (logicalHardwareSync) {
        0.0
    } else if (stereoKalibr != null) {
        (stereoKalibr.cam1.timeshiftS - stereoKalibr.cam0.timeshiftS).coerceIn(-0.05, 0.05)
    } else {
        0.0
    }
    val cam0IsUw = stereoVioCamera != null
    val rig = stereoSuperVinsRig
    val cam0Yaml = runCatching { File(dir, "kalibr_imucam_chain.yaml").readText() }.getOrNull()
    val tCam0Imu = cam0Yaml?.let(::parseKalibrTcamImu)
    if (rig == null) {
        // Even in Mono UW-VIO or Mono Wide-VIO, emit cam0_is_uw (and Wide T_cam1_imu when
        // running Mono UW-VIO) so C++ headless ChArUco tuners always use exact t_IC_wide.
        val sbMono = StringBuilder(256)
        sbMono.append("%YAML:1.0\n")
        sbMono.append("stereo_enabled: 0\n")
        sbMono.append("cam0_is_uw: ").append(if (cam0IsUw) 1 else 0).append('\n')
        sbMono.append(formatStereoPyrYamlLines(stereoPyrW, stereoPyrH))
        val ov = stereoVioCamera
        if (cam0IsUw && ov != null && tCam0Imu != null) {
            val tWideImu = stereoKalibr?.cam0?.tCamImu16?.let {
                resolveStereoCam1FromImu(tCam0Imu, it, ov.protectedBaselineMeters)
            } ?: multiply4x4(ov.tWideFromUw, tCam0Imu)
            sbMono.append("T_cam1_imu:\n")
            for (r in 0 until 4) {
                sbMono.append(String.format(
                    java.util.Locale.US,
                    "  - [%.12f, %.12f, %.12f, %.12f]\n",
                    tWideImu[r * 4], tWideImu[r * 4 + 1], tWideImu[r * 4 + 2], tWideImu[r * 4 + 3],
                ))
            }
        }
        runCatching { outFile.writeText(sbMono.toString()) }
        return
    }
    if (tCam0Imu == null) {
        if (outFile.exists()) outFile.delete()
        return
    }

    val cam1Crop = if (cam0IsUw) wideStreamCrop else uwStreamCrop
    val tCam1Imu: DoubleArray
    val cam1Scaled: DoubleArray
    val cam1W: Int
    val cam1H: Int
    val cam1Dist: DoubleArray
    val interCamDtSec: Double
    if (stereoKalibr != null) {
        val c0Sec = if (cam0IsUw) stereoKalibr.cam1 else stereoKalibr.cam0
        val c1Sec = if (cam0IsUw) stereoKalibr.cam0 else stereoKalibr.cam1
        tCam1Imu = resolveStereoCam1FromImu(tCam0Imu, c1Sec.tCamImu16, rig.protectedBaselineMeters)
        val (cw, ch) = RigCalibrationWriter.canonicalResolution(c1Sec.width, c1Sec.height)
        cam1W = cw; cam1H = ch
        cam1Scaled = scaleIntrinsicsWithCrop(
            c1Sec.fx, c1Sec.fy, c1Sec.cx, c1Sec.cy,
            c1Sec.width.toDouble(), c1Sec.height.toDouble(),
            cw.toDouble(), ch.toDouble(),
            crop = cam1Crop,
        )
        cam1Dist = DoubleArray(4) { i -> c1Sec.dist.getOrElse(i) { 0.0 } }
        interCamDtSec = if (logicalHardwareSync) {
            0.0
        } else {
            (c1Sec.timeshiftS - c0Sec.timeshiftS).coerceIn(-0.05, 0.05)
        }
    } else {
        val tCam1FromCam0 = if (cam0IsUw) rig.tWideFromUw else rig.tUwFromWide
        tCam1Imu = multiply4x4(tCam1FromCam0, tCam0Imu)
        val fallbackIntr = if (cam0IsUw) {
            loadCalibratedWideIntrinsics(ctx.filesDir) ?: rig.wideInfo.guess
        } else {
            loadCalibratedUwIntrinsics(ctx.filesDir) ?: rig.uwInfo.guess
        }
        if (fallbackIntr == null || fallbackIntr.width <= 1.0 || fallbackIntr.height <= 1.0) {
            if (outFile.exists()) outFile.delete()
            return
        }
        val (cw, ch) = RigCalibrationWriter.canonicalResolution(fallbackIntr.width.toInt(), fallbackIntr.height.toInt())
        cam1W = cw; cam1H = ch
        cam1Scaled = scaleIntrinsicsWithCrop(
            fallbackIntr.fx, fallbackIntr.fy, fallbackIntr.cx, fallbackIntr.cy,
            fallbackIntr.width, fallbackIntr.height,
            cw.toDouble(), ch.toDouble(),
            crop = cam1Crop,
        )
        cam1Dist = DoubleArray(4) { i -> fallbackIntr.dist.getOrElse(i) { 0.0 } }
        interCamDtSec = 0.0
    }

    val sb = StringBuilder(384)
    sb.append("%YAML:1.0\n")
    sb.append("stereo_enabled: 1\n")
    sb.append("cam0_is_uw: ").append(if (cam0IsUw) 1 else 0).append('\n')
    sb.append(formatStereoPyrYamlLines(stereoPyrW, stereoPyrH))
    sb.append(String.format(
        java.util.Locale.US,
        "cam1_intrinsics: [%.9f, %.9f, %.9f, %.9f]\n",
        cam1Scaled[0], cam1Scaled[1], cam1Scaled[2], cam1Scaled[3],
    ))
    sb.append(String.format(
        java.util.Locale.US,
        "cam1_distortion_coeffs: [%.9f, %.9f, %.9f, %.9f]\n",
        cam1Dist[0], cam1Dist[1], cam1Dist[2], cam1Dist[3],
    ))
    sb.append(String.format(java.util.Locale.US, "cam1_resolution: [%d, %d]\n", cam1W, cam1H))
    sb.append(String.format(java.util.Locale.US, "inter_cam_dt_sec: %.9f\n", interCamDtSec))
    sb.append("T_cam1_imu:\n")
    for (r in 0 until 4) {
        sb.append(String.format(
            java.util.Locale.US,
            "  - [%.12f, %.12f, %.12f, %.12f]\n",
            tCam1Imu[r * 4], tCam1Imu[r * 4 + 1], tCam1Imu[r * 4 + 2], tCam1Imu[r * 4 + 3],
        ))
    }
    runCatching { outFile.writeText(sb.toString()) }
    Log.i(
        TAG,
        "Stereo SuperVINS config ready (cam0=${if (cam0IsUw) "UW" else "Wide"}, " +
            "source=${if (stereoKalibr != null) "kalibr_stereo" else "rig_extrinsic"}" +
            "${if (rig.hasProtectedBaseline) "+protectedGap" else ""}, " +
            "pyr=${stereoPyrW}x${stereoPyrH}, B=%.2fmm, cam1_fx=%.1f(%dx%d), interCamDt=%.2fms)".format(
                java.util.Locale.US, rig.baselineMm, cam1Scaled[0], cam1W, cam1H, interCamDtSec * 1000.0,
            ),
    )
}

internal fun VioRunner.loadCalibratedWideIntrinsics(filesDir: File): IntrinsicsGuess? {
    val f = File(filesDir, "live_intrinsics.json")
    if (!f.isFile || f.length() < 20L) return null
    return runCatching {
        val o = org.json.JSONObject(f.readText())
        if (!o.optBoolean("calibrated", false)) return@runCatching null
        val fx = o.optDouble("fx", 0.0)
        val fy = o.optDouble("fy", 0.0)
        val cx = o.optDouble("cx", 0.0)
        val cy = o.optDouble("cy", 0.0)
        val w = o.optDouble("width", 0.0)
        val h = o.optDouble("height", 0.0)
        if (!fx.isFinite() || !fy.isFinite() || fx <= 10.0 || fy <= 10.0 || w <= 100.0 || h <= 100.0) {
            return@runCatching null
        }
        val da = o.optJSONArray("dist")
        val dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 }
        IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
    }.getOrNull()
}

internal fun VioRunner.multiply4x4(a: DoubleArray, b: DoubleArray): DoubleArray {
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

internal fun VioRunner.syncVioIntrinsics(dir: File) {
    try {
        val f = File(dir, "kalibr_imucam_chain.yaml")
        if (!f.exists()) return
        val wideBackup = File(dir, "kalibr_imucam_chain_wide.yaml")
        val curText = f.readText()
        val curIsUwOverride = curText.contains(UW_OVERRIDE_MARKER)

        val ov = stereoVioCamera
        if (ov != null) {
            if (!curIsUwOverride) {
                wideBackup.writeText(curText)
            }
            val uwKalibrFile = File(dir, "kalibr_imucam_chain_uw.yaml")
            val stereoKalibrFile = File(dir, "kalibr_imucam_chain_stereo.yaml")
            val stereoUwSection = if (!uwKalibrFile.isFile && stereoKalibrFile.isFile) {
                runCatching {
                    VioCalibrationProfile.parseStereoKalibrYaml(stereoKalibrFile.readText())?.cam1?.rawSectionYaml
                }.getOrNull()
            } else null
            val hasDedicatedUwKalibr = (uwKalibrFile.isFile && uwKalibrFile.length() > 50L) || stereoUwSection != null
            val baseText = when {
                uwKalibrFile.isFile && uwKalibrFile.length() > 50L -> uwKalibrFile.readText()
                stereoUwSection != null -> stereoUwSection
                wideBackup.isFile -> wideBackup.readText()
                else -> curText
            }
            // Prefer calibrated live_intrinsics_uw.json (validated for camera_id & calibrated), else factory guess.
            // Compose any active Camera2 HAL physical crop (e.g. Fold5 Logical 0 2732x2052 = 0.683x).
            val g = loadCalibratedUwIntrinsics(ctx.filesDir, ov.uwCameraId) ?: ov.uwIntrinsics
            val (uwW, uwH) = RigCalibrationWriter.canonicalResolution(g.width.toInt(), g.height.toInt())
            val scaled = scaleIntrinsicsWithCrop(
                g.fx, g.fy, g.cx, g.cy, g.width, g.height, uwW.toDouble(), uwH.toDouble(),
                crop = uwStreamCrop,
            )
            val fx = scaled[0]; val fy = scaled[1]; val cx = scaled[2]; val cy = scaled[3]
            if (!fx.isFinite() || !fy.isFinite() || fx <= 0.0 || fy <= 0.0) return
            var text = baseText
            if (!hasDedicatedUwKalibr) {
                val wideT = parseKalibrTcamImu(baseText)
                if (wideT != null) {
                    val uwT = StereoCameraRig.composeImuToUw(wideT, ov.tUwFromWide)
                    text = replaceKalibrTcamImu(text, uwT)
                }
            }
            fun repl(key: String, value: String) {
                val re = Regex("(?m)^(\\s*$key:).*$")
                if (re.containsMatchIn(text)) text = re.replace(text) { m -> m.groupValues[1] + " " + value }
            }
            repl("intrinsics", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", fx, fy, cx, cy))
            val d0 = g.dist.getOrElse(0) { 0.0 }
            val d1 = g.dist.getOrElse(1) { 0.0 }
            val d2 = g.dist.getOrElse(2) { 0.0 }
            val d3 = g.dist.getOrElse(3) { 0.0 }
            repl("distortion_coeffs", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", d0, d1, d2, d3))
            repl("resolution", String.format(java.util.Locale.US, "[%d, %d]", uwW, uwH))
            if (!text.contains(UW_OVERRIDE_MARKER)) {
                text = text.trimEnd() + "\n$UW_OVERRIDE_MARKER\n"
            }
            val kf = File(dir, "camera_intrinsics.yaml")
            if (kf.exists()) kf.delete()
            f.writeText(text)
            Log.i(TAG, String.format(java.util.Locale.US,
                "VIO ULTRA-WIDE camera model (%dx%d): fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.4f,%.4f,%.4f,%.4f] source=%s uwCrop=%.3f sync=%s",
                uwW, uwH, fx, fy, cx, cy, d0, d1, d2, d3,
                if (hasDedicatedUwKalibr) "kalibr_uw_yaml" else "composed_from_wide",
                effectiveCropFractionW(uwStreamCrop),
                if (logicalHardwareSync) "logical0" else "async"))
            return
        }

        // Standard Wide mode: if an earlier session wrote the UW override, restore the Wide Kalibr YAML first.
        if (curIsUwOverride && wideBackup.isFile) {
            f.writeText(wideBackup.readText())
            val kf = File(dir, "camera_intrinsics.yaml")
            if (kf.exists()) kf.delete()
            Log.i(TAG, "Restored Wide kalibr_imucam_chain.yaml from backup")
        }

        val live = File(ctx.filesDir, "live_intrinsics.json")
        if (!live.exists() || live.length() < 20) return
        val o = org.json.JSONObject(live.readText())
        if (!o.optBoolean("calibrated", false)) return
        val rig = stereoSuperVinsRig
        val savedCamId = o.optString("camera_id", "")
        if (rig != null && savedCamId.isNotBlank() &&
            savedCamId != rig.logicalCameraId && savedCamId != rig.widePhysicalId
        ) {
            Log.w(
                TAG,
                "Ignoring live_intrinsics.json camera_id=$savedCamId " +
                    "(expected logical=${rig.logicalCameraId} or wide=${rig.widePhysicalId})",
            )
            return
        }
        val w = o.optDouble("width", 0.0)
        val h = o.optDouble("height", 0.0)
        if (w <= 1.0 || h <= 1.0) return
        val (cw, ch) = RigCalibrationWriter.canonicalResolution(w.toInt(), h.toInt())
        val scaled = scaleIntrinsicsWithCrop(
            o.optDouble("fx", 0.0), o.optDouble("fy", 0.0),
            o.optDouble("cx", 0.0), o.optDouble("cy", 0.0),
            w, h, cw.toDouble(), ch.toDouble(),
            crop = wideStreamCrop,
        )
        val fx = scaled[0]; val fy = scaled[1]; val cx = scaled[2]; val cy = scaled[3]
        val aspectDiff = abs((w / h) - (cw.toDouble() / ch.toDouble())) / (cw.toDouble() / ch.toDouble())
        if (aspectDiff > 0.01) {
            Log.w(TAG, String.format(java.util.Locale.US, "live_intrinsics aspect %.3f differs from %dx%d (%.0fx%.0f)", w / h, cw, ch, w, h))
        }
        if (!fx.isFinite() || !fy.isFinite() || !cx.isFinite() || !cy.isFinite() || fx <= 0 || fy <= 0) return
        val dist = o.optJSONArray("dist")
        val d = DoubleArray(4)
        if (dist != null) for (i in 0 until minOf(4, dist.length())) d[i] = dist.optDouble(i, 0.0)
        var text = f.readText()
        fun repl(key: String, value: String): Boolean {
            val re = Regex("(?m)^(\\s*$key:).*$")
            if (!re.containsMatchIn(text)) return false
            text = re.replace(text) { m -> m.groupValues[1] + " " + value }
            return true
        }
        repl("intrinsics", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", fx, fy, cx, cy))
        repl("distortion_coeffs", String.format(java.util.Locale.US, "[%.9f, %.9f, %.9f, %.9f]", d[0], d[1], d[2], d[3]))
        repl("resolution", String.format(java.util.Locale.US, "[%d, %d]", cw, ch))
        // drop any cached projection matrices from a previous aspect/resolution
        val kf = File(dir, "camera_intrinsics.yaml")
        if (kf.exists()) kf.delete()
        f.writeText(text)
        // Keep backup fresh whenever Wide calibration is active
        wideBackup.writeText(text)
        Log.i(TAG, String.format(java.util.Locale.US,
            "VIO camera model (%dx%d): fx=%.2f fy=%.2f cx=%.2f cy=%.2f dist=[%.3f,%.3f,%.3f,%.3f] (engine %.0fx%.0f)",
            cw, ch, fx, fy, cx, cy, d[0], d[1], d[2], d[3], w, h))
    } catch (e: Exception) {
        Log.w(TAG, "syncVioIntrinsics failed", e)
    }
}

/** World-to-camera 4x4 matrix plus instantaneous camera-frame twist at [timestampSec]. */
internal fun VioRunner.cameraPoseAndTwistAtFrame(
    timestampSec: Double,
    omegaCamOut: DoubleArray,
    velCamOut: DoubleArray,
): DoubleArray? {
    val p = DoubleArray(3)
    val q = DoubleArray(4)
    val ok: Boolean
    val rl = handleLock.readLock()
    rl.lock()
    try {
        val h = vio
        ok = h != 0L && NativeLib.nativeVioGetPoseAndTwistAtFrame(h, timestampSec, p, q, omegaCamOut, velCamOut)
    } finally {
        rl.unlock()
    }
    if (!ok) return null
    if (poseLogCount++ % 60 == 0) {
        android.util.Log.i(TAG, "pose log p=(%.3f,%.3f,%.3f) q=(%.3f,%.3f,%.3f,%.3f) traj=%d".format(
            p[0], p[1], p[2], q[0], q[1], q[2], q[3], trajectory.size))
    }
    odometer.addPoint(p[0], p[1], p[2], timestampSec)
    if (trajectory.size > 4000) trajectory.removeAt(0)
    trajectory.add(floatArrayOf(p[0].toFloat(), p[1].toFloat(), p[2].toFloat()))
    return worldToCameraPose16(p, q)
}

/** Converts camera-in-world `(p, q_wxyz)` into EasyScanner's 4x4 row-major world-to-camera pose. */
internal fun VioRunner.worldToCameraPose16(p: DoubleArray, q: DoubleArray): DoubleArray {
    val w = q[0]
    val x = q[1]
    val y = q[2]
    val z = q[3]
    // camera -> world rotation from Hamilton quaternion
    val r00 = 1.0 - 2.0 * (y * y + z * z)
    val r01 = 2.0 * (x * y - z * w)
    val r02 = 2.0 * (x * z + y * w)
    val r10 = 2.0 * (x * y + z * w)
    val r11 = 1.0 - 2.0 * (x * x + z * z)
    val r12 = 2.0 * (y * z - x * w)
    val r20 = 2.0 * (x * z - y * w)
    val r21 = 2.0 * (y * z + x * w)
    val r22 = 1.0 - 2.0 * (x * x + y * y)
    val out = DoubleArray(16)
    // engine wants world -> camera: transpose
    out[0] = r00
    out[1] = r10
    out[2] = r20
    out[3] = -(r00 * p[0] + r10 * p[1] + r20 * p[2])
    out[4] = r01
    out[5] = r11
    out[6] = r21
    out[7] = -(r01 * p[0] + r11 * p[1] + r21 * p[2])
    out[8] = r02
    out[9] = r12
    out[10] = r22
    out[11] = -(r02 * p[0] + r12 * p[1] + r22 * p[2])
    out[12] = 0.0
    out[13] = 0.0
    out[14] = 0.0
    out[15] = 1.0
    return out
}
