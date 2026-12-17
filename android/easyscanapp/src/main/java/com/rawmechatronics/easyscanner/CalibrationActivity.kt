package com.rawmechatronics.easyscanner

import android.os.Bundle
import android.content.Intent
import android.net.Uri
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * Shows exactly what the camera model, laser plane and VIO are running with.
 * Read-only view of the files the engines load; plus a reset that makes the VIO
 * fall back to the calibrated defaults bundled in the APK.
 */
class CalibrationActivity : android.app.Activity() {

    private lateinit var body: TextView
    private lateinit var imuTrustBtn: Button

    private val REQUEST_LOAD = 41

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        runCatching { RigCalibrationWriter.canonicalizeExistingFiles(filesDir) }
        val scroll = ScrollView(this)
        val col = LinearLayout(this)
        col.orientation = LinearLayout.VERTICAL
        val pad = (16 * resources.displayMetrics.density).toInt()
        col.setPadding(pad, pad, pad, pad)
        scroll.addView(col)

        val title = TextView(this)
        title.textSize = 18f
        title.text = "Calibration"
        col.addView(title)

        val guide = TextView(this)
        guide.textSize = 12f
        guide.setPadding(0, pad, 0, pad)
        guide.text = GUIDANCE
        col.addView(guide)

        body = TextView(this)
        body.textSize = 12f
        body.setPadding(0, pad, 0, pad)
        col.addView(body)

        val fullRigBtn = Button(this)
        fullRigBtn.text = "Full On-Phone Calibration (Cameras + Stereo + IMU)"
        fullRigBtn.setOnClickListener {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("full_rig_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        col.addView(fullRigBtn)

        val load = Button(this)
        load.text = "Load calibrations… (YAML / JSON)"
        load.setOnClickListener {
            val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
            }
            try {
                startActivityForResult(i, REQUEST_LOAD)
            } catch (e: Exception) {
                Toast.makeText(this, "No file picker: " + e.message, Toast.LENGTH_LONG).show()
            }
        }
        col.addView(load)

        val focusCurveBtn = Button(this)
        val existingCurve = FocusIntrinsicsModel.load(filesDir)
        val savedFocusStops = existingCurve.anchors.count { it.source == "focus_curve" }
        focusCurveBtn.text = if (savedFocusStops >= 2 && existingCurve.hasEmpiricalCurve) {
            "Fill / Calibrate 20–60 cm Focus Curve ($savedFocusStops stops saved)"
        } else {
            "Calibrate 20–60 cm Focus Curve (3 stops)"
        }
        focusCurveBtn.setOnClickListener {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("focus_curve_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        col.addView(focusCurveBtn)

        val zuptCalibBtn = Button(this)
        val existingZupt = ZuptCalibration.load(filesDir)
        zuptCalibBtn.text = if (existingZupt.calibrated) {
            "Recalibrate ZUPT (Hold Still vs Very Slow Creep)"
        } else {
            "Calibrate ZUPT (Hold Still vs Very Slow Creep · 5 cycles)"
        }
        zuptCalibBtn.setOnClickListener {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("zupt_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        col.addView(zuptCalibBtn)

        val clearZuptBtn = Button(this)
        clearZuptBtn.text = "Reset ZUPT calibration to defaults"
        clearZuptBtn.setOnClickListener {
            val existed = ZuptCalibration.clear(filesDir)
            zuptCalibBtn.text = "Calibrate ZUPT (Hold Still vs Very Slow Creep · 5 cycles)"
            body.text = (if (existed) "Cleared zupt_calib.json (using tightened default ZUPT thresholds).\n\n"
            else "No saved ZUPT calibration to clear.\n\n") + describe()
        }
        col.addView(clearZuptBtn)

        imuTrustBtn = Button(this)
        imuTrustBtn.setOnClickListener {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("imu_trust_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        col.addView(imuTrustBtn)

        val clearImuTrustBtn = Button(this)
        clearImuTrustBtn.text = "Reset Accelerometer Trust calibration to default (3.5×)"
        clearImuTrustBtn.setOnClickListener {
            val existed = ImuTrustCalibration.clear(this)
            render()
            body.text = (if (existed) "Cleared imu_trust_calib.json (reset accelerometer trust to 3.5× preset).\n\n"
            else "No saved accelerometer trust calibration to clear.\n\n") + describe()
        }
        col.addView(clearImuTrustBtn)

        val restoreBackupBtn = Button(this)
        restoreBackupBtn.text = "Restore Previous Calibration Backup…"
        restoreBackupBtn.setOnClickListener { showRestoreBackupDialog() }
        col.addView(restoreBackupBtn)

        val clearFocusCurveBtn = Button(this)
        clearFocusCurveBtn.text = "Clear 20–60 cm Focus Curve"
        clearFocusCurveBtn.setOnClickListener {
            val f = File(filesDir, FocusIntrinsicsModel.FILE_NAME)
            val existed = f.exists() && f.delete()
            focusCurveBtn.text = "Calibrate 20–60 cm Focus Curve (3 stops)"
            body.text = (if (existed) "Cleared wide_focus_curve.json (using single-focus Kalibr + thin-lens fallback).\n\n"
            else "No saved focus curve to clear.\n\n") + describe()
        }
        col.addView(clearFocusCurveBtn)

        val refresh = Button(this)
        refresh.text = "Refresh"
        refresh.setOnClickListener { render() }
        col.addView(refresh)

        val reset = Button(this)
        reset.text = "Reset VIO calibration to defaults"
        reset.setOnClickListener {
            val dir = File(filesDir, "openvins-config")
            dir.listFiles()?.forEach { it.delete() }
            runCatching { File(filesDir, "imu_bias_prior.json").delete() }
            body.text = "VIO calibration reset (including IMU bias prior). Restart tracking to reload the bundled defaults.\n\n" + describe()
        }
        col.addView(reset)

        setContentView(scroll)
        render()
    }

    @Deprecated("Activity API from before the result contracts")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_LOAD || resultCode != RESULT_OK) return
        val uri: Uri = data?.data ?: return
        val text = try {
            contentResolver.openInputStream(uri)?.bufferedReader()?.use { it.readText() }
        } catch (e: Exception) {
            null
        }
        if (text == null) {
            body.text = "Could not read the selected file.\n\n" + describe()
            Toast.makeText(this, "Could not read the selected file", Toast.LENGTH_LONG).show()
            return
        }
        val trimmed = text.trim()
        val isImuOnly = !trimmed.startsWith("{") &&
            trimmed.contains("accelerometer_noise_density") &&
            trimmed.contains("gyroscope_noise_density") &&
            !trimmed.contains("T_cam_imu")
        if (isImuOnly) {
            val msg = applyLoadedImuNoiseYaml(trimmed)
            body.text = msg + "\n\n" + describe()
            Toast.makeText(this, msg.lineSequence().first(), Toast.LENGTH_LONG).show()
            return
        }
        // Auto-detect stereo Kalibr camchain-imucam.yaml (cam0 + cam1 + T_cn_cnm1) and install both lenses + rig extrinsics in one tap!
        val stereoSections = VioCalibrationProfile.splitCamSections(trimmed)
        if (stereoSections.containsKey("cam0") && stereoSections.containsKey("cam1")) {
            val stereoProfile = VioCalibrationProfile.parseStereoKalibrYaml(trimmed)
            if (stereoProfile != null) {
                val msg = applyLoadedStereoKalibr(trimmed, stereoProfile)
                body.text = msg + "\n\n" + describe()
                Toast.makeText(this, msg.lineSequence().first(), Toast.LENGTH_LONG).show()
                return
            }
            val c0Check = VioCalibrationProfile.validate(stereoSections["cam0"]!!)
            val c1Check = VioCalibrationProfile.validate(stereoSections["cam1"]!!)
            val reason = when {
                !c0Check.ok -> "cam0: ${c0Check.message}"
                !c1Check.ok -> "cam1: ${c1Check.message}"
                else -> "invalid stereo intrinsics, baseline, or pinhole/radtan model"
            }
            val msg = "Load failed (stereo Kalibr YAML): $reason"
            body.text = msg + "\n\n" + describe()
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            return
        }
        val looksUltrawide = detectUltrawideProfile(trimmed)
        val choices = arrayOf(
            if (!looksUltrawide) "Wide lens (Primary — detected)" else "Wide lens (Primary)",
            if (looksUltrawide) "Ultrawide lens (Stereo Rig — detected)" else "Ultrawide lens (Stereo Rig)",
        )
        android.app.AlertDialog.Builder(this)
            .setTitle("Install calibration for which lens?")
            .setItems(choices) { _, which ->
                val forUw = which == 1
                val msg = applyLoadedCalibration(trimmed, forUltrawide = forUw)
                body.text = msg + "\n\n" + describe()
                Toast.makeText(this, msg.lineSequence().first(), Toast.LENGTH_LONG).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    /** Heuristic: Ultrawide (~120° FOV) has fx / width < 0.50 (Fold5 UW ~0.39 vs Wide ~0.67). */
    private fun detectUltrawideProfile(text: String): Boolean {
        if (text.startsWith("{")) {
            return runCatching {
                val o = JSONObject(text)
                val fx = o.optDouble("fx", 0.0)
                val w = o.optDouble("width", 0.0)
                fx > 10.0 && w > 100.0 && (fx / w) < 0.50
            }.getOrDefault(false)
        }
        val intrMatch = Regex("(?m)^\\s*intrinsics\\s*:\\s*\\[([^\\]]+)\\]").find(text)
        val resMatch = Regex("(?m)^\\s*resolution\\s*:\\s*\\[([^\\]]+)\\]").find(text)
        val fx = intrMatch?.groupValues?.get(1)?.split(',')?.firstOrNull()?.trim()?.toDoubleOrNull() ?: return false
        val w = resMatch?.groupValues?.get(1)?.split(',')?.firstOrNull()?.trim()?.toDoubleOrNull() ?: return false
        return fx > 10.0 && w > 100.0 && (fx / w) < 0.50
    }

    /**
     * Auto-detect and install any calibration file exported by `imucalib` / Kalibr:
     * - `live_intrinsics.json` / `live_intrinsics_uw.json` (camera intrinsics),
     * - `imu.yaml` / `kalibr_imu_chain.yaml` (stationary Allan-deviation IMU noise densities), or
     * - `kalibr_imucam_chain.yaml` / `kalibr_imucam_chain_uw.yaml` (camera-IMU extrinsics + timeshift).
     */
    private fun applyLoadedCalibration(text: String, forUltrawide: Boolean = false): String {
        val trimmed = text.trim()
        if (trimmed.startsWith("{")) {
            return applyLoadedIntrinsicsJson(trimmed, forUltrawide)
        }
        val looksLikeImuOnly = trimmed.contains("accelerometer_noise_density") &&
            trimmed.contains("gyroscope_noise_density") &&
            !trimmed.contains("T_cam_imu")
        if (looksLikeImuOnly) {
            return applyLoadedImuNoiseYaml(trimmed)
        }
        val v = VioCalibrationProfile.validate(text)
        if (!v.ok) return "Load failed: " + v.message
        val dir = File(filesDir, "openvins-config")
        dir.mkdirs()
        val fileName = if (forUltrawide) "kalibr_imucam_chain_uw.yaml" else "kalibr_imucam_chain.yaml"
        val target = File(dir, fileName)
        var backup: String? = null
        if (target.exists()) {
            val bak = File(dir, "$fileName.bak-load-" +
                SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()))
            try {
                target.copyTo(bak, overwrite = true)
                backup = bak.name
            } catch (_: Exception) {
            }
        }
        return try {
            val canonicalText = RigCalibrationWriter.canonicalizeKalibrYamlText(text) ?: text
            target.writeText(canonicalText)
            if (forUltrawide) {
                extractIntrinsicsFromKalibrYaml(canonicalText, lensRole = "ultrawide")?.let { uwJson ->
                    runCatching { File(filesDir, "live_intrinsics_uw.json").writeText(uwJson.toString(2)) }
                }
                val staleStereo = File(dir, "kalibr_imucam_chain_stereo.yaml")
                if (staleStereo.exists()) {
                    runCatching {
                        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                        staleStereo.copyTo(File(dir, "kalibr_imucam_chain_stereo.yaml.bak-uw-$stamp"), overwrite = true)
                        staleStereo.delete()
                    }
                }
            } else {
                // Keep Wide backup and live_intrinsics.json synced when user installs a new Wide Kalibr profile,
                // and remove any stale stereo YAML so VioRunner.syncVioIntrinsics doesn't clobber or mismatch it.
                runCatching { File(dir, "kalibr_imucam_chain_wide.yaml").writeText(canonicalText) }
                extractIntrinsicsFromKalibrYaml(canonicalText, lensRole = "wide")?.let { wideJson ->
                    runCatching { File(filesDir, "live_intrinsics.json").writeText(wideJson.toString(2)) }
                }
                val staleStereo = File(dir, "kalibr_imucam_chain_stereo.yaml")
                if (staleStereo.exists()) {
                    runCatching {
                        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                        staleStereo.copyTo(File(dir, "kalibr_imucam_chain_stereo.yaml.bak-wide-$stamp"), overwrite = true)
                        staleStereo.delete()
                    }
                }
            }
            val sb = StringBuilder()
            sb.append("Loaded ${if (forUltrawide) "Ultrawide" else "Wide"} camera-IMU calibration profile.\n")
            sb.append("  ").append(v.message).append('\n')
            sb.append("  saved to files/openvins-config/").append(fileName).append('\n')
            if (forUltrawide) {
                sb.append("  also updated files/live_intrinsics_uw.json for Stereo Rig / Tags / Parallax\n")
            } else {
                sb.append("  also updated files/live_intrinsics.json and cleared stale stereo YAML\n")
            }
            if (backup != null) sb.append("  previous profile kept as ").append(backup).append('\n')
            sb.append("  Restart tracking so VIO reloads it.")
            sb.toString()
        } catch (e: Exception) {
            "Load failed while writing the profile: " + (e.message ?: e.javaClass.simpleName)
        }
    }

    private fun applyLoadedStereoKalibr(
        fullYaml: String,
        p: VioCalibrationProfile.StereoKalibrProfile,
    ): String {
        val rawResolved = VioCalibrationProfile.resolveWideAndUw(p)
        val factoryBaselineM = runCatching {
            val st = AppSettings.load(this)
            val mgr = getSystemService(CAMERA_SERVICE) as? android.hardware.camera2.CameraManager
            if (mgr != null) {
                StereoCameraRig.discover(
                    mgr, st.targetFps, st.maxLongSide,
                    preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                    preferredPairKey = st.stereoRigPair.takeIf { it.isNotBlank() },
                    filesDir = filesDir,
                )?.takeIf { it.hasFactoryBaseline }?.factoryBaselineMeters ?: 0.0
            } else 0.0
        }.getOrDefault(0.0)
        val baselinePinned = factoryBaselineM >= 0.003
        val resolved = if (baselinePinned) {
            VioCalibrationProfile.pinBaseline(rawResolved, factoryBaselineM)
        } else {
            rawResolved
        }
        val effectiveBaselineM = if (baselinePinned) factoryBaselineM else p.baselineMeters
        val wideCam = resolved.wide
        val uwCam = resolved.uw
        // VioRunner.syncStereoSuperVinsConfig assumes cam0=Wide, cam1=UW in kalibr_imucam_chain_stereo.yaml;
        // rewrite into canonical cam0=Wide / cam1=UW order (or whenever pinned to fixed hardware gap)
        // and normalize all saved files to 960x720.
        val rawCanonicalStereoYaml = if (resolved.cam0WasWide && !baselinePinned) {
            fullYaml
        } else {
            VioCalibrationProfile.formatCanonicalStereoYaml(resolved)
        }
        val canonicalStereoYaml = RigCalibrationWriter.canonicalizeKalibrYamlText(rawCanonicalStereoYaml)
            ?: rawCanonicalStereoYaml
        val wideYaml = RigCalibrationWriter.canonicalizeKalibrYamlText(wideCam.rawSectionYaml)
            ?: wideCam.rawSectionYaml
        val uwYaml = RigCalibrationWriter.canonicalizeKalibrYamlText(uwCam.rawSectionYaml)
            ?: uwCam.rawSectionYaml
        val dir = File(filesDir, "openvins-config").apply { mkdirs() }
        val stamp = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        fun backupAndWrite(file: File, content: String) {
            if (file.exists()) {
                runCatching { file.copyTo(File(file.parentFile, "${file.name}.bak-$stamp"), overwrite = true) }
            }
            file.writeText(content)
        }
        fun camJson(c: VioCalibrationProfile.CamSection, role: String): JSONObject {
            val (cw, ch) = RigCalibrationWriter.canonicalResolution(c.width, c.height)
            val sc = VioRunner.scaleIntrinsicsForVio(
                c.fx, c.fy, c.cx, c.cy,
                c.width.toDouble(), c.height.toDouble(),
                cw.toDouble(), ch.toDouble(),
            )
            return JSONObject().apply {
                put("fx", sc[0]); put("fy", sc[1]); put("cx", sc[2]); put("cy", sc[3])
                put("dist", org.json.JSONArray(c.dist.toList()))
                put("width", cw); put("height", ch)
                put("calibrated", true)
                put("lens_role", role)
                put("source", "kalibr_stereo")
            }
        }
        return try {
            backupAndWrite(File(dir, "kalibr_imucam_chain_stereo.yaml"), canonicalStereoYaml)
            backupAndWrite(File(dir, "kalibr_imucam_chain.yaml"), wideYaml)
            backupAndWrite(File(dir, "kalibr_imucam_chain_wide.yaml"), wideYaml)
            backupAndWrite(File(dir, "kalibr_imucam_chain_uw.yaml"), uwYaml)
            backupAndWrite(File(filesDir, "live_intrinsics.json"), camJson(wideCam, "wide").toString(2))
            backupAndWrite(File(filesDir, "live_intrinsics_uw.json"), camJson(uwCam, "ultrawide").toString(2))
            val extJson = JSONObject().apply {
                put("source", "kalibr_stereo")
                put("baseline_meters", effectiveBaselineM)
                put("relative_angle_deg", p.relativeAngleDeg)
                put("t_wide_from_uw", org.json.JSONArray(resolved.tWideFromUw.toList()))
                put("t_uw_from_wide", org.json.JSONArray(resolved.tUwFromWide.toList()))
            }
            backupAndWrite(File(filesDir, "stereo_extrinsics.json"), extJson.toString(2))
            val swapNote = if (resolved.cam0WasWide) "" else " (auto-mapped cam1->Wide, cam0->UW by fx/width)"
            val pinNote = if (baselinePinned) {
                String.format(Locale.US, " (fixed hardware gap; file had %.2f mm)", p.baselineMeters * 1000.0)
            } else ""
            String.format(
                Locale.US,
                "Loaded STEREO Kalibr camera-IMU calibration (Wide + Ultrawide)%s!\n" +
                    "  Wide (%s): %dx%d fx=%.1f fy=%.1f td=%.2f ms\n" +
                    "  UW   (%s): %dx%d fx=%.1f fy=%.1f td=%.2f ms\n" +
                    "  baseline: %.2f mm%s · angle: %.2f°\n" +
                    "  saved kalibr_imucam_chain_stereo.yaml, live_intrinsics[_uw].json, stereo_extrinsics.json\n" +
                    "  Restart EasyScanner to apply across CREStereo, Stereo Laser, and Stereo SuperVINS.",
                swapNote,
                wideCam.key, wideCam.width, wideCam.height, wideCam.fx, wideCam.fy, wideCam.timeshiftS * 1000.0,
                uwCam.key, uwCam.width, uwCam.height, uwCam.fx, uwCam.fy, uwCam.timeshiftS * 1000.0,
                effectiveBaselineM * 1000.0, pinNote, p.relativeAngleDeg,
            )
        } catch (e: Exception) {
            "Load failed while writing stereo Kalibr profile: " + (e.message ?: e.javaClass.simpleName)
        }
    }

    private fun extractIntrinsicsFromKalibrYaml(yaml: String, lensRole: String = "ultrawide"): JSONObject? {
        val intrM = Regex("(?m)^\\s*intrinsics\\s*:\\s*\\[([^\\]]+)\\]").find(yaml) ?: return null
        val resM = Regex("(?m)^\\s*resolution\\s*:\\s*\\[([^\\]]+)\\]").find(yaml) ?: return null
        val intr = intrM.groupValues[1].split(',').mapNotNull { it.trim().toDoubleOrNull() }
        val res = resM.groupValues[1].split(',').mapNotNull { it.trim().toIntOrNull() }
        if (intr.size < 4 || res.size < 2 || intr[0] <= 10.0 || res[0] < 160) return null
        val distM = Regex("(?m)^\\s*distortion_coeffs\\s*:\\s*\\[([^\\]]+)\\]").find(yaml)
        val dist = distM?.groupValues?.get(1)?.split(',')?.mapNotNull { it.trim().toDoubleOrNull() } ?: emptyList()
        return JSONObject().apply {
            put("fx", intr[0]); put("fy", intr[1]); put("cx", intr[2]); put("cy", intr[3])
            put("dist", org.json.JSONArray(listOf(
                dist.getOrElse(0) { 0.0 }, dist.getOrElse(1) { 0.0 },
                dist.getOrElse(2) { 0.0 }, dist.getOrElse(3) { 0.0 },
                dist.getOrElse(4) { 0.0 },
            )))
            put("width", res[0]); put("height", res[1])
            put("calibrated", true)
            put("lens_role", lensRole)
            put("source", "kalibr")
        }
    }

    private fun applyLoadedIntrinsicsJson(text: String, forUltrawide: Boolean = false): String {
        val o = try {
            JSONObject(text)
        } catch (e: Exception) {
            return "Load failed: invalid JSON (${e.message})"
        }
        val fx = o.optDouble("fx", Double.NaN)
        val fy = o.optDouble("fy", Double.NaN)
        val cx = o.optDouble("cx", Double.NaN)
        val cy = o.optDouble("cy", Double.NaN)
        val w = o.optInt("width", 0)
        val h = o.optInt("height", 0)
        if (!fx.isFinite() || !fy.isFinite() || !cx.isFinite() || !cy.isFinite() ||
            fx <= 10.0 || fy <= 10.0 || w < 160 || h < 120
        ) {
            return "Load failed: intrinsics JSON is missing valid fx/fy/cx/cy/width/height"
        }
        val targetName = if (forUltrawide) "live_intrinsics_uw.json" else "live_intrinsics.json"
        val target = File(filesDir, targetName)
        if (target.exists()) {
            val bak = File(filesDir, "$targetName.bak-" +
                SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()))
            runCatching { target.copyTo(bak, overwrite = true) }
        }
        o.put("calibrated", true)
        val outText = RigCalibrationWriter.canonicalizeIntrinsicsJsonText(o.toString(2)) ?: (o.toString(2) + "\n")
        val saved = JSONObject(outText)
        val sw = saved.optInt("width", w)
        val sh = saved.optInt("height", h)
        val sfx = saved.optDouble("fx", fx)
        val sfy = saved.optDouble("fy", fy)
        val scx = saved.optDouble("cx", cx)
        val scy = saved.optDouble("cy", cy)
        return try {
            target.writeText(outText)
            String.format(
                Locale.US,
                "Loaded calibrated %s intrinsics (%dx%d, fx=%.2f fy=%.2f cx=%.2f cy=%.2f).\n" +
                    "  saved to files/%s\n" +
                    "  Restart tracking so VIO and the scanner pick up the new camera model.",
                if (forUltrawide) "Ultrawide" else "Wide", sw, sh, sfx, sfy, scx, scy, targetName,
            )
        } catch (e: Exception) {
            "Load failed while writing $targetName: " + (e.message ?: e.javaClass.simpleName)
        }
    }

    private fun applyLoadedImuNoiseYaml(text: String): String {
        fun grab(key: String): Double? {
            val m = Regex("(?m)^\\s*$key\\s*:\\s*([+-]?[0-9]*\\.?[0-9]+(?:[eE][+-]?[0-9]+)?)").find(text)
            return m?.groupValues?.get(1)?.toDoubleOrNull()?.takeIf { it.isFinite() && it > 0.0 }
        }
        val accNoise = grab("accelerometer_noise_density")
            ?: return "Load failed: missing positive accelerometer_noise_density"
        val accWalk = grab("accelerometer_random_walk")
            ?: return "Load failed: missing positive accelerometer_random_walk"
        val gyroNoise = grab("gyroscope_noise_density")
            ?: return "Load failed: missing positive gyroscope_noise_density"
        val gyroWalk = grab("gyroscope_random_walk")
            ?: return "Load failed: missing positive gyroscope_random_walk"
        val rate = grab("update_rate") ?: 480.0

        val dir = File(filesDir, "openvins-config").apply { mkdirs() }
        val target = File(dir, "kalibr_imu_chain.yaml")
        if (target.exists()) {
            val bak = File(dir, "kalibr_imu_chain.yaml.bak-load-" +
                SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date()))
            runCatching { target.copyTo(bak, overwrite = true) }
        }
        val yaml = String.format(
            Locale.US,
            "%YAML:1.0\n\n" +
                "imu0:\n" +
                "  T_i_b:\n" +
                "    - [1.0, 0.0, 0.0, 0.0]\n" +
                "    - [0.0, 1.0, 0.0, 0.0]\n" +
                "    - [0.0, 0.0, 1.0, 0.0]\n" +
                "    - [0.0, 0.0, 0.0, 1.0]\n" +
                "  accelerometer_noise_density: %.9g\n" +
                "  accelerometer_random_walk: %.9g\n" +
                "  gyroscope_noise_density: %.9g\n" +
                "  gyroscope_random_walk: %.9g\n" +
                "  rostopic: /imu0\n" +
                "  time_offset: 0.0\n" +
                "  update_rate: %.2f\n" +
                "  model: \"kalibr\"\n" +
                "  Tw:\n    - [1.0, 0.0, 0.0]\n    - [0.0, 1.0, 0.0]\n    - [0.0, 0.0, 1.0]\n" +
                "  R_IMUtoGYRO:\n    - [1.0, 0.0, 0.0]\n    - [0.0, 1.0, 0.0]\n    - [0.0, 0.0, 1.0]\n" +
                "  Ta:\n    - [1.0, 0.0, 0.0]\n    - [0.0, 1.0, 0.0]\n    - [0.0, 0.0, 1.0]\n" +
                "  R_IMUtoACC:\n    - [1.0, 0.0, 0.0]\n    - [0.0, 1.0, 0.0]\n    - [0.0, 0.0, 1.0]\n" +
                "  Tg:\n    - [0.0, 0.0, 0.0]\n    - [0.0, 0.0, 0.0]\n    - [0.0, 0.0, 0.0]\n",
            accNoise, accWalk, gyroNoise, gyroWalk, rate,
        )
        return try {
            target.writeText(yaml)
            runCatching { File(filesDir, "imu_bias_prior.json").delete() }
            String.format(
                Locale.US,
                "Loaded IMU noise profile (%.0f Hz, acc=%.3e / rw=%.3e, gyro=%.3e / rw=%.3e).\n" +
                    "  saved to files/openvins-config/kalibr_imu_chain.yaml\n" +
                    "  Restart tracking so VIO reloads the IMU noise parameters.",
                rate, accNoise, accWalk, gyroNoise, gyroWalk,
            )
        } catch (e: Exception) {
            "Load failed while writing kalibr_imu_chain.yaml: " + (e.message ?: e.javaClass.simpleName)
        }
    }

    private fun launchCapture(kind: String) {
        val i = android.content.Intent(this, MainActivity::class.java)
        i.putExtra("calib_capture", kind)
        i.addFlags(android.content.Intent.FLAG_ACTIVITY_CLEAR_TOP or android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP)
        startActivity(i)
    }

    override fun onResume() {
        super.onResume()
        render()
    }

    private fun render() {
        val savedImuTrust = ImuTrustCalibration.load(filesDir)
        if (::imuTrustBtn.isInitialized) {
            imuTrustBtn.text = if (savedImuTrust != null) {
                String.format(Locale.US, "Recalibrate Accelerometer Trust (30 cm · %.2f×)", savedImuTrust.accScale)
            } else {
                "Calibrate Accelerometer Trust (ChArUco 30 cm Travel)"
            }
        }
        body.text = describe()
    }

    private fun describe(): String {
        val sb = StringBuilder()
        sb.append("Camera (engine model, live_intrinsics.json)\n")
        val cam = readJson(File(filesDir, "live_intrinsics.json"))
        if (cam == null) {
            sb.append("  not present (vendor defaults in use)\n")
        } else {
            sb.append("  fx %.2f  fy %.2f  cx %.2f  cy %.2f\n".format(
                cam.optDouble("fx"), cam.optDouble("fy"), cam.optDouble("cx"), cam.optDouble("cy")))
            sb.append("  dist %s  size %dx%d  rms %s\n".format(
                cam.optJSONArray("dist")?.toString() ?: "?",
                cam.optInt("width"), cam.optInt("height"), cam.opt("rms_px") ?: "-"))
            sb.append("  source %s  focus %s\n".format(
                if (cam.optBoolean("calibrated")) "board" else "vendor",
                cam.opt("focus_diopters") ?: "-"))
        }

        val focusModel = FocusIntrinsicsModel.load(filesDir)
        sb.append("\nWide Autofocus Intrinsics Curve (wide_focus_curve.json)\n")
        sb.append("  ").append(focusModel.summaryText().replace("\n", "\n  ")).append('\n')
        for (a in focusModel.anchors) {
            val cm = if (a.focusDiopters > 0.05) 100.0 / a.focusDiopters else 0.0
            sb.append(String.format(
                Locale.US,
                "    stop %.2f D (~%.0f cm): fx=%.1f fy=%.1f cx=%.1f cy=%.1f (%.0fx%.0f rms=%.2f %s)\n",
                a.focusDiopters, cm, a.fx, a.fy, a.cx, a.cy, a.width, a.height, a.rmsPx, a.source,
            ))
        }

        val uwCam = readJson(File(filesDir, "live_intrinsics_uw.json"))
        if (uwCam != null) {
            sb.append("\nUltrawide Stereo Rig (live_intrinsics_uw.json)\n")
            sb.append("  fx %.2f  fy %.2f  cx %.2f  cy %.2f\n".format(
                uwCam.optDouble("fx"), uwCam.optDouble("fy"), uwCam.optDouble("cx"), uwCam.optDouble("cy")))
            sb.append("  dist %s  size %dx%d\n".format(
                uwCam.optJSONArray("dist")?.toString() ?: "?",
                uwCam.optInt("width"), uwCam.optInt("height")))
        }
        val stereoExt = readJson(File(filesDir, "stereo_extrinsics.json"))
        if (stereoExt != null) {
            sb.append("\nCalibrated Stereo Rig Extrinsics (stereo_extrinsics.json)\n")
            sb.append("  baseline %.2f mm  angle %.2f°  source %s\n".format(
                Locale.US,
                stereoExt.optDouble("baseline_meters") * 1000.0,
                stereoExt.optDouble("relative_angle_deg"),
                stereoExt.optString("source", "kalibr_stereo"),
            ))
        }
        val uwYaml = yamlLines("kalibr_imucam_chain_uw.yaml")
        if (uwYaml.isNotEmpty()) {
            sb.append("\nUltrawide VIO camera-IMU (kalibr_imucam_chain_uw.yaml)\n")
            for (line in uwYaml) {
                if (line.contains("T_cam_imu") || line.startsWith("    - [") || line.contains("distortion_coeffs") ||
                    line.contains("intrinsics") || line.contains("timeshift") || line.contains("resolution")) {
                    sb.append("  ").append(line.trim()).append('\n')
                }
            }
        }

        sb.append("\nLaser plane (laser_plane.json)\n")
        val plane = readJson(File(filesDir, "laser_plane.json"))
        if (plane == null) {
            sb.append("  not calibrated\n")
        } else {
            sb.append("  n %s\n  d %s  rms %s\n".format(
                plane.optJSONArray("normal")?.toString() ?: "?",
                plane.opt("d") ?: "?", plane.opt("rms") ?: "-"))
            for (key in plane.keys()) {
                if (key !in setOf("normal", "n", "d", "rms")) sb.append("  ").append(key).append(": ").append(plane.opt(key)).append('\n')
            }
        }

        sb.append("\nAuto laser plane (auto_laser_plane.json)\n")
        val autoPlane = AutoLaserPlane().loadFromFile(File(filesDir, "auto_laser_plane.json"))
        if (autoPlane == null) {
            sb.append("  not fitted\n")
        } else {
            val grade = autoPlane.qualityGrade()
            sb.append(String.format(
                Locale.US,
                "  grade: %s (source=%s)\n  baseline: %.2f mm · yaw: %+.2f° · roll: %+.2f°\n  n: (%.5f, %.5f, %.5f)  d: %.3f mm\n",
                grade.label, autoPlane.source,
                autoPlane.baselineMm, autoPlane.yawDeg, autoPlane.rollDeg,
                autoPlane.nx, autoPlane.ny, autoPlane.nz, autoPlane.dMm,
            ))
            sb.append(String.format(
                Locale.US,
                "  plane MAD: %.2f mm · inliers: %d/%d (%.0f%%) · bins: %d · frames: %d\n",
                autoPlane.residualMadMm, autoPlane.inlierCount, autoPlane.totalPoints,
                autoPlane.inlierFrac * 100.0, autoPlane.activeBins, autoPlane.framesAccepted,
            ))
            val zRange = if (autoPlane.zMinMm.isFinite() && autoPlane.zMaxMm.isFinite()) {
                String.format(Locale.US, "%.0f–%.0f mm (span %.0f mm)", autoPlane.zMinMm, autoPlane.zMaxMm, autoPlane.zSpanMm)
            } else {
                String.format(Locale.US, "span %.0f mm", autoPlane.zSpanMm)
            }
            sb.append("  Z range: $zRange")
            if (autoPlane.ySpanMm.isFinite()) sb.append(String.format(Locale.US, " · Y span: %.0f mm", autoPlane.ySpanMm))
            if (autoPlane.azimuthSpanDeg.isFinite()) sb.append(String.format(Locale.US, " · Az span: %.0f°", autoPlane.azimuthSpanDeg))
            if (autoPlane.surfaceMadMm.isFinite()) sb.append(String.format(Locale.US, " · surf MAD: %.2f mm", autoPlane.surfaceMadMm))
            if (autoPlane.deskMadMm.isFinite()) sb.append(String.format(Locale.US, " · desk MAD: %.2f mm", autoPlane.deskMadMm))
            sb.append('\n')
            if (autoPlane.maxBinBiasMm.isFinite() || autoPlane.estErr30cmMm.isFinite() || autoPlane.sigmaYawDeg.isFinite()) {
                sb.append("  quality:")
                if (autoPlane.maxBinBiasMm.isFinite()) sb.append(String.format(Locale.US, " bias=%.2f mm", autoPlane.maxBinBiasMm))
                if (autoPlane.sigmaYawDeg.isFinite()) sb.append(String.format(Locale.US, " · σYaw=%.2f°", autoPlane.sigmaYawDeg))
                if (autoPlane.sigmaRollDeg.isFinite()) sb.append(String.format(Locale.US, " · σRoll=%.2f°", autoPlane.sigmaRollDeg))
                if (autoPlane.estErr30cmMm.isFinite()) sb.append(String.format(Locale.US, " · est @30cm=±%.1f mm", autoPlane.estErr30cmMm))
                sb.append('\n')
            }
            val weak = autoPlane.weakReasons()
            if (weak.isNotEmpty()) sb.append("  weak: ").append(weak.joinToString(" · ")).append('\n')
        }

        sb.append("\nVIO camera-IMU (kalibr_imucam_chain.yaml)\n")
        for (line in yamlLines("kalibr_imucam_chain.yaml")) {
            if (line.contains("T_cam_imu") || line.startsWith("    - [") || line.contains("distortion_coeffs") ||
                line.contains("intrinsics") || line.contains("timeshift") || line.contains("resolution")) {
                sb.append("  ").append(line.trim()).append('\n')
            }
        }

        sb.append("\nVIO IMU noise (kalibr_imu_chain.yaml)\n")
        for (line in yamlLines("kalibr_imu_chain.yaml")) {
            if (line.contains("noise_density") || line.contains("random_walk") || line.contains("update_rate")) {
                sb.append("  ").append(line.trim()).append('\n')
            }
        }

        sb.append("\nVIO ZUPT stationarity (zupt_calib.json)\n")
        val zuptFloor = ZuptCalibration.readImuNoiseFloor(filesDir)
        val zuptCfg = ZuptCalibration.load(filesDir)
        sb.append("  ").append(zuptCfg.summary(zuptFloor)).append('\n')
        zuptFloor?.let { floor ->
            sb.append(String.format(
                Locale.US,
                "  stationary IMU floor (%.0f Hz): gyro σ=%.2f°/s (min %.2f°/s) · acc σ=%.3f m/s² (min %.3f)\n",
                floor.updateRateHz,
                floor.gyroSampleSigmaRadps * (180.0 / kotlin.math.PI),
                floor.minMeanGyroRadps * (180.0 / kotlin.math.PI),
                floor.accSampleSigmaMps2,
                floor.minAccStdMps2,
            ))
        }
        if (zuptCfg.note.isNotBlank()) {
            sb.append("  note: ").append(zuptCfg.note).append('\n')
        }
        if (zuptCfg.diagnostics.isNotBlank()) {
            sb.append("  data: ").append(zuptCfg.diagnostics).append('\n')
        }

        sb.append("\nVIO Accelerometer trust (imu_trust_calib.json)\n")
        val imuTrustSaved = ImuTrustCalibration.load(filesDir)
        val curSettings = AppSettings.load(this)
        if (imuTrustSaved != null) {
            sb.append("  ").append(imuTrustSaved.shortSummary()).append('\n')
            sb.append(String.format(
                Locale.US,
                "  travel: %.1f cm span (%.1f cm path) · VIO %.1f cm · scale %.4f · step %.2f mm\n",
                imuTrustSaved.gtSpanCm, imuTrustSaved.gtPathCm, imuTrustSaved.vioSpanCm,
                imuTrustSaved.scaleRatio, imuTrustSaved.stepRmsMm,
            ))
            sb.append(String.format(
                Locale.US,
                "  vs 1.0× tight: dist err %.1f mm (%.2f%% scale) · ATE %.1f mm\n",
                imuTrustSaved.tight1xDistErrMm, imuTrustSaved.tight1xScaleErrPct, imuTrustSaved.tight1xAteMm,
            ))
            sb.append(String.format(
                Locale.US,
                "  active VIO trust: ACC_N %.2f× · GYR_N %.2f× · laser %s\n",
                curSettings.vioAccNoiseScale, curSettings.vioGyrNoiseScale, curSettings.vioLaserDepthTrust.prefValue,
            ))
        } else {
            sb.append(String.format(
                Locale.US,
                "  not calibrated — active VIO trust: ACC_N %.2f× · GYR_N %.2f× · laser %s\n",
                curSettings.vioAccNoiseScale, curSettings.vioGyrNoiseScale, curSettings.vioLaserDepthTrust.prefValue,
            ))
        }

        sb.append("\nVIO estimator (estimator_config.yaml, selected)\n")
        for (line in yamlLines("estimator_config.yaml")) {
            val t = line.trim()
            if (t.startsWith("use_fej") || t.startsWith("calib_cam") || t.startsWith("try_zupt") ||
                t.startsWith("max_slam") || t.startsWith("max_msckf") || t.startsWith("num_pts") ||
                t.startsWith("track_frequency") || t.startsWith("init_max_disparity") ||
                t.startsWith("init_imu_thresh") || t.startsWith("up_msckf") ||
                t.startsWith("init_dyn_use") || t.startsWith("init_window_time") ||
                t.startsWith("try_zupt") || t.startsWith("zupt_max_disparity") ||
                t.startsWith("zupt_noise_multiplier") || t.startsWith("zupt_chi2_multipler")) {
                sb.append("  ").append(t).append('\n')
            }
        }

        val rec = java.io.File(getExternalFilesDir(null) ?: filesDir, "tracker-debug")
            .listFiles { f -> f.isDirectory }?.maxByOrNull { it.name }
        sb.append("\nCalibration recording\n")
        if (rec == null) sb.append("  none yet — use the capture buttons above\n")
        else {
            val csv = java.io.File(rec, "frames.csv")
            val rows = if (csv.exists()) csv.readLines().size - 1 else 0
            sb.append("  newest: ").append(rec.name).append(", frame rows: ").append(rows).append('\n')
        }

        sb.append("\nVIO model file directory: files/openvins-config\n")
        val dir = File(filesDir, "openvins-config")
        val names = dir.list() ?: emptyArray()
        sb.append("  files: ").append(if (names.isEmpty()) "none (defaults bundled in APK)" else names.joinToString(", ")).append('\n')
        return sb.toString()
    }

    private fun showRestoreBackupDialog() {
        val backups = RigCalibrationWriter.listBackups(filesDir)
        if (backups.isEmpty()) {
            Toast.makeText(this, "No calibration backups saved yet.", Toast.LENGTH_SHORT).show()
            return
        }
        val labels = backups.map { dir ->
            val stamp = dir.name.removePrefix(RigCalibrationWriter.BACKUP_PREFIX)
            "Backup $stamp"
        }.toTypedArray()
        android.app.AlertDialog.Builder(this)
            .setTitle("Restore Calibration Backup")
            .setItems(labels) { _, which ->
                val dir = backups[which]
                val restored = RigCalibrationWriter.restoreBackup(filesDir, dir)
                val msg = "Restored $restored files from ${dir.name}. Return to camera to reload VIO & intrinsics."
                body.text = msg + "\n\n" + describe()
                Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private companion object {
        const val GUIDANCE = """On-Phone Full Rig Calibration & Kalibr Profiles
Tap "Full On-Phone Calibration" to calibrate Wide & Ultrawide intrinsics, stereo baseline/angle, IMU noise floor, and 6-DoF Camera↔IMU extrinsics & timeshift directly on your phone (no PC required):
• Lay the ChArUco board flat on a table and move in a HALF-BALL (dome) shape over it (tilting 30°–45° across all sides while keeping the board in sight).
• Every save backs up your previous calibration automatically (1-tap restore below).

You can also tap "Load calibrations…" to import external Kalibr YAML/JSON files (*-camchain-imucam.yaml, imu.yaml, live_intrinsics.json)."""
    }

    private fun readJson(f: File): JSONObject? {
        if (!f.exists()) return null
        return try {
            JSONObject(f.readText())
        } catch (e: Exception) {
            null
        }
    }

    private fun yamlLines(name: String): List<String> {
        val dir = File(filesDir, "openvins-config")
        val f = File(dir, name)
        if (!f.exists()) return emptyList()
        return try {
            f.readLines()
        } catch (e: Exception) {
            emptyList()
        }
    }
}
