package com.rawmechatronics.easyscanner

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.net.Uri
import android.os.Bundle
import android.view.Gravity
import android.view.View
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
 * Calibration Hub: visual health summary cards (Laser Plane, Diode Auto-Ly, Stereo Rig,
 * Focus Curve / Camera K), guided calibration actions, collapsible advanced/reset tools
 * with confirmations, and a collapsible raw matrices/YAML diagnostics viewer.
 */
class CalibrationActivity : android.app.Activity() {

    private lateinit var body: TextView
    private lateinit var statusBanner: TextView
    private lateinit var cardsContainer: LinearLayout
    private lateinit var focusCurveBtn: TextView
    private lateinit var pdafCalibBtn: TextView
    private lateinit var zuptCalibBtn: TextView
    private lateinit var imuTrustBtn: TextView
    private lateinit var advBody: LinearLayout
    private lateinit var advToggle: TextView
    private lateinit var diagBody: LinearLayout
    private lateinit var diagToggle: TextView
    private var advExpanded = false
    private var diagExpanded = false

    private val REQUEST_LOAD = 41

    private fun dp(v: Float): Int = (v * resources.displayMetrics.density).toInt()

    private fun roundedBg(fill: Int, stroke: Int = 0, radiusDp: Float = 12f, strokeDp: Float = 1f): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusDp * resources.displayMetrics.density
            setColor(fill)
            if (stroke != 0) setStroke((strokeDp * resources.displayMetrics.density).toInt().coerceAtLeast(1), stroke)
        }

    private fun makeActionButton(
        label: String,
        fill: Int,
        stroke: Int,
        textColor: Int,
        onClick: () -> Unit,
    ): TextView = TextView(this).apply {
        text = label
        textSize = 13.5f
        setTypeface(null, Typeface.BOLD)
        setTextColor(textColor)
        gravity = Gravity.CENTER
        background = roundedBg(fill, stroke, radiusDp = 10f)
        setPadding(dp(14f), dp(12f), dp(14f), dp(12f))
        isClickable = true
        isFocusable = true
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(8f) }
        setOnClickListener { onClick() }
    }

    private fun makeSectionHeader(label: String): TextView = TextView(this).apply {
        text = label.uppercase(Locale.US)
        textSize = 11f
        setTypeface(null, Typeface.BOLD)
        letterSpacing = 0.08f
        setTextColor(0xFF94A3B8.toInt())
        layoutParams = LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT,
            LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply {
            topMargin = dp(16f)
            bottomMargin = dp(6f)
        }
    }

    private fun confirmReset(title: String, message: String, onConfirm: () -> Unit) {
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton("Reset") { _, _ -> onConfirm() }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun showBannerMessage(msg: String) {
        statusBanner.text = msg
        statusBanner.visibility = View.VISIBLE
        render()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        runCatching { RigCalibrationWriter.canonicalizeExistingFiles(filesDir) }
        window.statusBarColor = 0xFF0B0D12.toInt()
        window.navigationBarColor = 0xFF0B0D12.toInt()

        val scroll = ScrollView(this).apply {
            setBackgroundColor(0xFF0B0D12.toInt())
            fitsSystemWindows = true
        }
        val col = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            val p = dp(16f)
            setPadding(p, dp(14f), p, dp(28f))
        }
        scroll.addView(col)

        // Header row: Back · Title · Refresh
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val backBtn = TextView(this).apply {
            text = "←"
            textSize = 18f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFE2E8F0.toInt())
            background = roundedBg(0xFF161B26.toInt(), 0xFF283244.toInt(), radiusDp = 8f)
            setPadding(dp(12f), dp(6f), dp(12f), dp(6f))
            setOnClickListener { finish() }
        }
        val title = TextView(this).apply {
            text = "Calibration Hub"
            textSize = 19f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFF8FAFC.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = dp(12f)
            }
        }
        val refreshBtn = TextView(this).apply {
            text = "↻ Refresh"
            textSize = 12f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFF93C5FD.toInt())
            background = roundedBg(0xFF161B26.toInt(), 0xFF283244.toInt(), radiusDp = 8f)
            setPadding(dp(10f), dp(6f), dp(10f), dp(6f))
            setOnClickListener {
                statusBanner.visibility = View.GONE
                render()
            }
        }
        header.addView(backBtn)
        header.addView(title)
        header.addView(refreshBtn)
        col.addView(header)

        // Feedback banner (hidden until an import/reset occurs)
        statusBanner = TextView(this).apply {
            textSize = 12.5f
            setTextColor(0xFFDCFCE7.toInt())
            background = roundedBg(0xFF0F291E.toInt(), 0xFF22C55E.toInt(), radiusDp = 10f)
            setPadding(dp(12f), dp(10f), dp(12f), dp(10f))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(12f) }
        }
        col.addView(statusBanner)

        // 2x2 Visual Health Summary Cards
        col.addView(makeSectionHeader("Calibration Health"))
        cardsContainer = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
        }
        col.addView(cardsContainer)

        // Guided Calibration Actions Card
        col.addView(makeSectionHeader("Guided Calibration"))
        val primaryCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(0xFF131722.toInt(), 0xFF232B3D.toInt(), radiusDp = 14f)
            setPadding(dp(14f), dp(10f), dp(14f), dp(14f))
        }
        val guideText = TextView(this).apply {
            text = "Move in a half-ball dome over a flat ChArUco board (tilting 30°–45°) for full Wide + UW + Stereo + IMU calibration. Every save auto-backs up your prior calibration."
            textSize = 12f
            setTextColor(0xFF94A3B8.toInt())
            setLineSpacing(dp(2f).toFloat(), 1f)
        }
        primaryCard.addView(guideText)

        primaryCard.addView(
            makeActionButton(
                "Full On-Phone Rig Calibration (Wide + UW + IMU)",
                fill = 0xFF4F46E5.toInt(),
                stroke = 0xFF818CF8.toInt(),
                textColor = 0xFFFFFFFF.toInt(),
            ) {
                val i = Intent(this, MainActivity::class.java).apply {
                    putExtra("full_rig_calib", true)
                    addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                }
                startActivity(i)
            },
        )

        focusCurveBtn = makeActionButton(
            "Calibrate 20–60 cm Focus Curve (3 stops)",
            fill = 0xFF1B2234.toInt(),
            stroke = 0xFF334155.toInt(),
            textColor = 0xFFE2E8F0.toInt(),
        ) {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("focus_curve_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        primaryCard.addView(focusCurveBtn)

        pdafCalibBtn = makeActionButton(
            "Calibrate PDAF Focus Distance (15 s · Dual-Pixel AF)",
            fill = 0xFF0F2937.toInt(),
            stroke = 0xFF38BDF8.toInt(),
            textColor = 0xFFE0F2FE.toInt(),
        ) {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("pdaf_focus_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        primaryCard.addView(pdafCalibBtn)

        primaryCard.addView(
            makeActionButton(
                "Import Kalibr YAML / JSON…",
                fill = 0xFF1B2234.toInt(),
                stroke = 0xFF334155.toInt(),
                textColor = 0xFFCBD5E1.toInt(),
            ) {
                val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }
                try {
                    startActivityForResult(i, REQUEST_LOAD)
                } catch (e: Exception) {
                    Toast.makeText(this, "No file picker: " + e.message, Toast.LENGTH_LONG).show()
                }
            },
        )
        col.addView(primaryCard)

        // Collapsible Advanced Calibration & Resets
        advToggle = TextView(this).apply {
            text = "▸  Advanced Calibration, Backups & Resets"
            textSize = 13.5f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFCBD5E1.toInt())
            background = roundedBg(0xFF131722.toInt(), 0xFF232B3D.toInt(), radiusDp = 12f)
            setPadding(dp(14f), dp(12f), dp(14f), dp(12f))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(14f) }
            setOnClickListener {
                advExpanded = !advExpanded
                advToggle.text = if (advExpanded) "▾  Advanced Calibration, Backups & Resets" else "▸  Advanced Calibration, Backups & Resets"
                advBody.visibility = if (advExpanded) View.VISIBLE else View.GONE
            }
        }
        col.addView(advToggle)

        advBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(0xFF10141E.toInt(), 0xFF1E2636.toInt(), radiusDp = 12f)
            setPadding(dp(12f), dp(6f), dp(12f), dp(12f))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6f) }
        }

        zuptCalibBtn = makeActionButton(
            "Calibrate ZUPT (Hold Still vs Very Slow Creep)",
            fill = 0xFF1B2234.toInt(),
            stroke = 0xFF334155.toInt(),
            textColor = 0xFFE2E8F0.toInt(),
        ) {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("zupt_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        advBody.addView(zuptCalibBtn)

        imuTrustBtn = makeActionButton(
            "Calibrate Accelerometer Trust (ChArUco 30 cm Travel)",
            fill = 0xFF1B2234.toInt(),
            stroke = 0xFF334155.toInt(),
            textColor = 0xFFE2E8F0.toInt(),
        ) {
            val i = Intent(this, MainActivity::class.java).apply {
                putExtra("imu_trust_calib", true)
                addFlags(Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
            }
            startActivity(i)
        }
        advBody.addView(imuTrustBtn)

        advBody.addView(
            makeActionButton(
                "Restore Previous Calibration Backup…",
                fill = 0xFF17253B.toInt(),
                stroke = 0xFF38BDF8.toInt(),
                textColor = 0xFFBAE6FD.toInt(),
            ) { showRestoreBackupDialog() },
        )

        advBody.addView(
            makeActionButton(
                "Reset ZUPT Calibration to Defaults",
                fill = 0xFF22181C.toInt(),
                stroke = 0xFF7F1D1D.toInt(),
                textColor = 0xFFFCA5A5.toInt(),
            ) {
                confirmReset("Reset ZUPT Calibration?", "Clears zupt_calib.json and reverts to default ZUPT stationarity thresholds.") {
                    val existed = ZuptCalibration.clear(filesDir)
                    showBannerMessage(if (existed) "Cleared ZUPT calibration (using default thresholds)." else "No saved ZUPT calibration to clear.")
                }
            },
        )

        advBody.addView(
            makeActionButton(
                "Reset Accelerometer Trust to Default (3.5×)",
                fill = 0xFF22181C.toInt(),
                stroke = 0xFF7F1D1D.toInt(),
                textColor = 0xFFFCA5A5.toInt(),
            ) {
                confirmReset("Reset Accelerometer Trust?", "Clears imu_trust_calib.json and resets accelerometer trust to the 3.5× preset.") {
                    val existed = ImuTrustCalibration.clear(this)
                    showBannerMessage(if (existed) "Cleared accelerometer trust calibration (reset to 3.5×)." else "No saved accelerometer trust calibration to clear.")
                }
            },
        )

        advBody.addView(
            makeActionButton(
                "Clear 20–60 cm Focus Curve",
                fill = 0xFF22181C.toInt(),
                stroke = 0xFF7F1D1D.toInt(),
                textColor = 0xFFFCA5A5.toInt(),
            ) {
                confirmReset("Clear Focus Curve?", "Deletes wide_focus_curve.json and falls back to single-focus Kalibr + thin-lens approximation.") {
                    val f = File(filesDir, FocusIntrinsicsModel.FILE_NAME)
                    val existed = f.exists() && f.delete()
                    showBannerMessage(if (existed) "Cleared 20–60 cm focus curve." else "No saved focus curve to clear.")
                }
            },
        )

        advBody.addView(
            makeActionButton(
                "Reset VIO Calibration to Bundled Defaults",
                fill = 0xFF2D1518.toInt(),
                stroke = 0xFFEF4444.toInt(),
                textColor = 0xFFFECACA.toInt(),
            ) {
                confirmReset("Reset VIO Calibration?", "Deletes all custom files in openvins-config and imu_bias_prior.json. Restart tracking to reload APK defaults.") {
                    val dir = File(filesDir, "openvins-config")
                    dir.listFiles()?.forEach { it.delete() }
                    runCatching { File(filesDir, "imu_bias_prior.json").delete() }
                    showBannerMessage("VIO calibration reset (including IMU bias prior). Return to camera to reload bundled defaults.")
                }
            },
        )
        col.addView(advBody)

        // Collapsible Raw Diagnostics (Matrices & YAML)
        diagToggle = TextView(this).apply {
            text = "▸  Raw Diagnostics (Matrices & YAML)"
            textSize = 13.5f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFCBD5E1.toInt())
            background = roundedBg(0xFF131722.toInt(), 0xFF232B3D.toInt(), radiusDp = 12f)
            setPadding(dp(14f), dp(12f), dp(14f), dp(12f))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(10f) }
            setOnClickListener {
                diagExpanded = !diagExpanded
                diagToggle.text = if (diagExpanded) "▾  Raw Diagnostics (Matrices & YAML)" else "▸  Raw Diagnostics (Matrices & YAML)"
                diagBody.visibility = if (diagExpanded) View.VISIBLE else View.GONE
            }
        }
        col.addView(diagToggle)

        diagBody = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundedBg(0xFF0F131C.toInt(), 0xFF1E2636.toInt(), radiusDp = 12f)
            setPadding(dp(12f), dp(8f), dp(12f), dp(12f))
            visibility = View.GONE
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT,
            ).apply { topMargin = dp(6f) }
        }
        diagBody.addView(
            makeActionButton(
                "Copy Full Diagnostics to Clipboard",
                fill = 0xFF1B2234.toInt(),
                stroke = 0xFF334155.toInt(),
                textColor = 0xFF93C5FD.toInt(),
            ) {
                val cm = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
                cm.setPrimaryClip(ClipData.newPlainText("EasyScanner Calibration", body.text))
                Toast.makeText(this, "Copied calibration diagnostics", Toast.LENGTH_SHORT).show()
            },
        )
        body = TextView(this).apply {
            textSize = 11f
            typeface = Typeface.MONOSPACE
            setTextColor(0xFFCBD5E1.toInt())
            setPadding(0, dp(10f), 0, 0)
            setTextIsSelectable(true)
        }
        diagBody.addView(body)
        col.addView(diagBody)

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
            showBannerMessage("Could not read the selected file.")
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
            showBannerMessage(msg)
            Toast.makeText(this, msg.lineSequence().first(), Toast.LENGTH_LONG).show()
            return
        }
        // Auto-detect stereo Kalibr camchain-imucam.yaml (cam0 + cam1 + T_cn_cnm1) and install both lenses + rig extrinsics in one tap!
        val stereoSections = VioCalibrationProfile.splitCamSections(trimmed)
        if (stereoSections.containsKey("cam0") && stereoSections.containsKey("cam1")) {
            val stereoProfile = VioCalibrationProfile.parseStereoKalibrYaml(trimmed)
            if (stereoProfile != null) {
                val msg = applyLoadedStereoKalibr(trimmed, stereoProfile)
                showBannerMessage(msg)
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
            showBannerMessage(msg)
            Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
            return
        }
        val looksUltrawide = detectUltrawideProfile(trimmed)
        val choices = arrayOf(
            if (!looksUltrawide) "Wide lens (Primary — detected)" else "Wide lens (Primary)",
            if (looksUltrawide) "Ultrawide lens (Stereo Rig — detected)" else "Ultrawide lens (Stereo Rig)",
        )
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle("Install calibration for which lens?")
            .setItems(choices) { _, which ->
                val forUw = which == 1
                val msg = applyLoadedCalibration(trimmed, forUltrawide = forUw)
                showBannerMessage(msg)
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
                    userBaselineOverrideMm = st.stereoBaselineOverrideMm,
                    uwMaxLongSide = st.uwMaxLongSide,
                )?.takeIf { it.hasProtectedBaseline }?.protectedBaselineMeters ?: 0.0
            } else {
                AppSettings.resolveProtectedStereoBaselineMeters(st.stereoBaselineOverrideMm, 0.0)
            }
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

    private data class HealthCardData(
        val title: String,
        val badge: String,
        val value: String,
        val detail: String,
        val accent: Int,
        val badgeBg: Int,
    )

    private fun buildHealthCard(data: HealthCardData): LinearLayout = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        background = roundedBg(0xFF131722.toInt(), 0xFF232B3D.toInt(), radiusDp = 12f)
        setPadding(dp(12f), dp(10f), dp(12f), dp(10f))

        val topRow = LinearLayout(this@CalibrationActivity).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val titleTv = TextView(this@CalibrationActivity).apply {
            text = data.title
            textSize = 11.5f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFF94A3B8.toInt())
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        val badgeTv = TextView(this@CalibrationActivity).apply {
            text = data.badge
            textSize = 10f
            setTypeface(null, Typeface.BOLD)
            setTextColor(data.accent)
            background = roundedBg(data.badgeBg, data.accent, radiusDp = 6f, strokeDp = 0.8f)
            setPadding(dp(6f), dp(2f), dp(6f), dp(2f))
        }
        topRow.addView(titleTv)
        topRow.addView(badgeTv)
        addView(topRow)

        val valueTv = TextView(this@CalibrationActivity).apply {
            text = data.value
            textSize = 16.5f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFF8FAFC.toInt())
            setPadding(0, dp(6f), 0, dp(2f))
        }
        addView(valueTv)

        val detailTv = TextView(this@CalibrationActivity).apply {
            text = data.detail
            textSize = 11f
            setTextColor(0xFF94A3B8.toInt())
            maxLines = 2
        }
        addView(detailTv)
    }

    private fun renderHealthCards() {
        cardsContainer.removeAllViews()
        val green = 0xFF34D399.toInt()
        val greenBg = 0xFF064E3B.toInt()
        val amber = 0xFFFBBF24.toInt()
        val amberBg = 0xFF452A0A.toInt()
        val rose = 0xFFFB7185.toInt()
        val roseBg = 0xFF4C0519.toInt()
        val slate = 0xFF94A3B8.toInt()
        val slateBg = 0xFF1E293B.toInt()

        fun gradeStyle(grade: CalibrationQuality.Grade): Pair<Int, Int> = when (grade) {
            CalibrationQuality.Grade.GOOD -> green to greenBg
            CalibrationQuality.Grade.FAIR -> amber to amberBg
            CalibrationQuality.Grade.POOR -> rose to roseBg
        }

        // 1. Laser Plane
        val boardPlane = readJson(File(filesDir, "laser_plane.json"))
        val autoPlane = AutoLaserPlane().loadFromFile(File(filesDir, "auto_laser_plane.json"))
        val planeCard = when {
            autoPlane != null -> {
                val grade = autoPlane.qualityGrade()
                val (acc, bg) = when (grade.name) {
                    "GOOD" -> green to greenBg
                    "FAIR" -> amber to amberBg
                    else -> rose to roseBg
                }
                val weak = autoPlane.weakReasons().firstOrNull()
                HealthCardData(
                    title = "Laser Plane",
                    badge = grade.label,
                    value = "%.1f mm".format(Locale.US, autoPlane.baselineMm),
                    detail = if (weak != null && grade.name != "GOOD") {
                        "MAD %.2f mm · %s".format(Locale.US, autoPlane.residualMadMm, weak)
                    } else {
                        "%s · MAD %.2f mm".format(Locale.US, autoPlane.source, autoPlane.residualMadMm)
                    },
                    accent = acc,
                    badgeBg = bg,
                )
            }
            boardPlane != null -> {
                val d = kotlin.math.abs(boardPlane.optDouble("d", Double.NaN))
                val rms = boardPlane.optDouble("rms", boardPlane.optDouble("rms_mm", Double.NaN))
                HealthCardData(
                    title = "Laser Plane",
                    badge = "BOARD",
                    value = if (d.isFinite()) "%.1f mm".format(Locale.US, d) else "Calibrated",
                    detail = if (rms.isFinite()) "Board fit · RMS %.2f mm".format(Locale.US, rms) else "Board calibrated",
                    accent = green,
                    badgeBg = greenBg,
                )
            }
            else -> HealthCardData(
                title = "Laser Plane",
                badge = "AUTO",
                value = "Not fitted",
                detail = "Aim laser on object to auto-fit",
                accent = amber,
                badgeBg = amberBg,
            )
        }

        // 2. Diode Offset (Auto-Ly)
        val diodeOff = DiodeOffsetEstimator().loadFromFile(File(filesDir, "laser_diode_offset.json"))
        val diodeCard = if (diodeOff.isFinite()) {
            HealthCardData(
                title = "Diode Offset",
                badge = "LOCKED",
                value = "%+.1f mm".format(Locale.US, diodeOff),
                detail = "Auto-Ly reflection defense active",
                accent = green,
                badgeBg = greenBg,
            )
        } else {
            HealthCardData(
                title = "Diode Offset",
                badge = "LEARNING",
                value = "Pending",
                detail = "Aim laser across a depth step",
                accent = amber,
                badgeBg = amberBg,
            )
        }

        // 3. Stereo Rig (graded GOOD / FAIR / POOR from stereo_extrinsics.json + UW intrinsics;
        //    always enforces the protected read-only baseline and flags legacy mismatched files).
        val appSettingsNow = AppSettings.load(this)
        val discoveredRig = runCatching {
            val mgr = getSystemService(CAMERA_SERVICE) as? android.hardware.camera2.CameraManager
            mgr?.let {
                StereoCameraRig.discover(
                    it, appSettingsNow.targetFps, appSettingsNow.maxLongSide,
                    preferredLogicalId = appSettingsNow.cameraId.takeIf { id -> id.isNotBlank() },
                    preferredPairKey = appSettingsNow.stereoRigPair.takeIf { pk -> pk.isNotBlank() },
                    filesDir = filesDir,
                    userBaselineOverrideMm = appSettingsNow.stereoBaselineOverrideMm,
                    uwMaxLongSide = appSettingsNow.uwMaxLongSide,
                )
            }
        }.getOrNull()
        val protectedBaselineMm = discoveredRig?.takeIf { it.hasProtectedBaseline }?.protectedBaselineMm
            ?: AppSettings.resolveProtectedStereoBaselineMeters(appSettingsNow.stereoBaselineOverrideMm, 0.0)
                .takeIf { it >= 0.003 }?.let { it * 1000.0 }
        val stereoExt = readJson(File(filesDir, "stereo_extrinsics.json"))
        val uwCam = readJson(File(filesDir, "live_intrinsics_uw.json"))
        val stereoCard = if (stereoExt != null) {
            val fileBaseMm = stereoExt.optDouble("baseline_meters") * 1000.0
            val shownBaseMm = protectedBaselineMm ?: fileBaseMm
            val legacyMismatch = protectedBaselineMm != null && fileBaseMm.isFinite() &&
                kotlin.math.abs(fileBaseMm - protectedBaselineMm) / protectedBaselineMm > 0.02
            val ang = stereoExt.optDouble("relative_angle_deg")
            val assess = CalibrationQuality.assessStereoJson(stereoExt, uwJson = uwCam)
            val (acc, bg) = when {
                legacyMismatch -> amber to amberBg
                assess != null -> gradeStyle(assess.grade)
                else -> green to greenBg
            }
            val badgeText = when {
                legacyMismatch -> "RECALIB"
                else -> assess?.grade?.label ?: "READY"
            }
            val detailText = when {
                legacyMismatch -> "File solved at %.2f mm — re-run Full Rig for exact %.2f mm".format(
                    Locale.US, fileBaseMm, protectedBaselineMm!!,
                )
                assess == null -> "Wide + UW · tilt %.1f°".format(Locale.US, ang)
                assess.reasons.isNotEmpty() -> assess.shortReason
                else -> assess.summary
            }
            HealthCardData(
                title = "Stereo Rig",
                badge = badgeText,
                value = "%.2f mm".format(Locale.US, shownBaseMm),
                detail = detailText,
                accent = acc,
                badgeBg = bg,
            )
        } else {
            HealthCardData(
                title = "Stereo Rig",
                badge = "DEFAULT",
                value = if (protectedBaselineMm != null) "%.2f mm".format(Locale.US, protectedBaselineMm) else "Bundled",
                detail = "Run Full Rig Calibration for exact R at locked baseline",
                accent = slate,
                badgeBg = slateBg,
            )
        }

        // 4. Focus Curve / Camera K (graded GOOD / FAIR / POOR)
        val focusModel = FocusIntrinsicsModel.load(filesDir)
        val cam = readJson(File(filesDir, "live_intrinsics.json"))
        val wideCalibrated = cam != null && cam.optBoolean("calibrated")
        val wideAssess = if (wideCalibrated) CalibrationQuality.assessIntrinsicsJson(cam, isUltrawide = false) else null
        val curveAssess = CalibrationQuality.assessFocusCurve(focusModel, baseWideAssessment = wideAssess)
        val stops = focusModel.anchors.count { it.source == "focus_curve" }
        val focusCard = when {
            curveAssess != null -> {
                val (acc, bg) = gradeStyle(curveAssess.grade)
                HealthCardData(
                    title = "Focus Curve K(D)",
                    badge = curveAssess.grade.label,
                    value = "$stops stops",
                    detail = if (curveAssess.reasons.isNotEmpty()) curveAssess.shortReason else curveAssess.summary,
                    accent = acc,
                    badgeBg = bg,
                )
            }
            cam != null && wideAssess != null -> {
                val (acc, bg) = gradeStyle(wideAssess.grade)
                val rms = cam.optDouble("rms_px", Double.NaN)
                HealthCardData(
                    title = "Camera K",
                    badge = wideAssess.grade.label,
                    value = if (rms.isFinite() && rms > 0.0) "%.2f px".format(Locale.US, rms) else "${cam.optInt("width")}×${cam.optInt("height")}",
                    detail = if (wideAssess.reasons.isNotEmpty()) wideAssess.shortReason else "Single-focus · ${wideAssess.summary}",
                    accent = acc,
                    badgeBg = bg,
                )
            }
            cam != null -> {
                HealthCardData(
                    title = "Camera K",
                    badge = "VENDOR",
                    value = "${cam.optInt("width")}×${cam.optInt("height")}",
                    detail = "Vendor defaults · calibrate for metric K",
                    accent = amber,
                    badgeBg = amberBg,
                )
            }
            else -> HealthCardData(
                title = "Camera K",
                badge = "DEFAULT",
                value = "Vendor",
                detail = "Calibrate for metric accuracy",
                accent = amber,
                badgeBg = amberBg,
            )
        }

        val pairs = listOf(planeCard to diodeCard, stereoCard to focusCard)
        val gap = dp(8f)
        for ((rowIdx, pair) in pairs.withIndex()) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { if (rowIdx > 0) topMargin = gap }
            }
            val c1 = buildHealthCard(pair.first).apply {
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply {
                    marginEnd = gap / 2
                }
            }
            val c2 = buildHealthCard(pair.second).apply {
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.MATCH_PARENT, 1f).apply {
                    marginStart = gap / 2
                }
            }
            row.addView(c1)
            row.addView(c2)
            cardsContainer.addView(row)
        }
    }

    private fun render() {
        renderHealthCards()
        val existingCurve = FocusIntrinsicsModel.load(filesDir)
        val savedFocusStops = existingCurve.anchors.count { it.source == "focus_curve" }
        if (::focusCurveBtn.isInitialized) {
            focusCurveBtn.text = if (savedFocusStops >= 2 && existingCurve.hasEmpiricalCurve) {
                "Fill / Calibrate 20–60 cm Focus Curve ($savedFocusStops stops saved)"
            } else {
                "Calibrate 20–60 cm Focus Curve (3 stops)"
            }
        }
        if (::pdafCalibBtn.isInitialized) {
            val pMap = existingCurve.focusDistanceMap
            pdafCalibBtn.text = if (pMap != null) {
                String.format(
                    Locale.US,
                    "Recalibrate PDAF Focus Distance (@30cm %+.2f D · MAD %.2f D)",
                    pMap.biasAtDistanceM(0.30),
                    pMap.madD,
                )
            } else {
                "Calibrate PDAF Focus Distance (15 s · Dual-Pixel AF)"
            }
        }
        val existingZupt = ZuptCalibration.load(filesDir)
        if (::zuptCalibBtn.isInitialized) {
            zuptCalibBtn.text = if (existingZupt.calibrated) {
                "Recalibrate ZUPT (Hold Still vs Very Slow Creep)"
            } else {
                "Calibrate ZUPT (Hold Still vs Very Slow Creep · 5 cycles)"
            }
        }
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
            val wideAssess = if (cam.optBoolean("calibrated")) {
                CalibrationQuality.assessIntrinsicsJson(cam, isUltrawide = false)
            } else null
            if (wideAssess != null) {
                sb.append("  grade: ${wideAssess.grade.label} (${wideAssess.summary})\n")
                if (wideAssess.reasons.isNotEmpty()) sb.append("  weak: ${wideAssess.reasonsJoined}\n")
            }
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
        val curveAssess = CalibrationQuality.assessFocusCurve(focusModel)
        if (curveAssess != null) {
            sb.append("  grade: ${curveAssess.grade.label} (${curveAssess.summary})\n")
            if (curveAssess.reasons.isNotEmpty()) sb.append("  weak: ${curveAssess.reasonsJoined}\n")
        }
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
            val uwAssess = CalibrationQuality.assessIntrinsicsJson(uwCam, isUltrawide = true)
            if (uwAssess != null) {
                sb.append("  grade: ${uwAssess.grade.label} (${uwAssess.summary})\n")
                if (uwAssess.reasons.isNotEmpty()) sb.append("  weak: ${uwAssess.reasonsJoined}\n")
            }
            sb.append("  fx %.2f  fy %.2f  cx %.2f  cy %.2f\n".format(
                uwCam.optDouble("fx"), uwCam.optDouble("fy"), uwCam.optDouble("cx"), uwCam.optDouble("cy")))
            sb.append("  dist %s  size %dx%d  rms %s\n".format(
                uwCam.optJSONArray("dist")?.toString() ?: "?",
                uwCam.optInt("width"), uwCam.optInt("height"), uwCam.opt("rms_px") ?: "-"))
        }
        val stereoExt = readJson(File(filesDir, "stereo_extrinsics.json"))
        val stSettings = AppSettings.load(this)
        val reportRig = runCatching {
            val mgr = getSystemService(CAMERA_SERVICE) as? android.hardware.camera2.CameraManager
            mgr?.let {
                StereoCameraRig.discover(
                    it, stSettings.targetFps, stSettings.maxLongSide,
                    preferredLogicalId = stSettings.cameraId.takeIf { id -> id.isNotBlank() },
                    preferredPairKey = stSettings.stereoRigPair.takeIf { pk -> pk.isNotBlank() },
                    filesDir = filesDir,
                    userBaselineOverrideMm = stSettings.stereoBaselineOverrideMm,
                    uwMaxLongSide = stSettings.uwMaxLongSide,
                )
            }
        }.getOrNull()
        if (reportRig != null && reportRig.hasProtectedBaseline) {
            val src = if (reportRig.hasUserBaselineOverride) "user setting" else "factory LENS_POSE_TRANSLATION"
            sb.append("\nProtected Stereo Baseline (read-only)\n")
            sb.append("  active baseline %.2f mm (%s)\n".format(Locale.US, reportRig.protectedBaselineMm, src))
        }
        if (stereoExt != null) {
            sb.append("\nCalibrated Stereo Rig Extrinsics (stereo_extrinsics.json)\n")
            val stAssess = CalibrationQuality.assessStereoJson(stereoExt, uwJson = uwCam)
            if (stAssess != null) {
                sb.append("  grade: ${stAssess.grade.label} (${stAssess.summary})\n")
                if (stAssess.reasons.isNotEmpty()) sb.append("  weak: ${stAssess.reasonsJoined}\n")
            }
            val fileBMm = stereoExt.optDouble("baseline_meters") * 1000.0
            val protMm = reportRig?.takeIf { it.hasProtectedBaseline }?.protectedBaselineMm
            val mismatchNote = if (protMm != null && fileBMm.isFinite() && kotlin.math.abs(fileBMm - protMm) / protMm > 0.02) {
                "  ⚠ RECALIBRATE: file was solved unconstrained at %.2f mm vs protected %.2f mm\n".format(Locale.US, fileBMm, protMm)
            } else ""
            sb.append("  file baseline %.2f mm  angle %.2f°  rms %s  source %s\n".format(
                Locale.US,
                fileBMm,
                stereoExt.optDouble("relative_angle_deg"),
                stereoExt.opt("rms_px") ?: "-",
                stereoExt.optString("source", "kalibr_stereo"),
            ))
            if (mismatchNote.isNotEmpty()) sb.append(mismatchNote)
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
        val diodeOff = DiodeOffsetEstimator().loadFromFile(File(filesDir, "laser_diode_offset.json"))
        sb.append(
            if (diodeOff.isFinite()) {
                String.format(Locale.US, "  diode offset (Auto-Ly): %+.1f mm\n", diodeOff)
            } else {
                "  diode offset (Auto-Ly): learning (aim across a depth step)\n"
            },
        )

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
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle("Restore Calibration Backup")
            .setItems(labels) { _, which ->
                val dir = backups[which]
                val restored = RigCalibrationWriter.restoreBackup(filesDir, dir)
                val msg = "Restored $restored files from ${dir.name}. Return to camera to reload VIO & intrinsics."
                showBannerMessage(msg)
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
