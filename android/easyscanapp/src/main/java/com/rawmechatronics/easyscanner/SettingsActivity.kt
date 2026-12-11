package com.rawmechatronics.easyscanner

import android.hardware.camera2.CameraManager
import android.os.Bundle
import androidx.appcompat.app.AppCompatActivity
import androidx.preference.ListPreference
import androidx.preference.PreferenceFragmentCompat
import androidx.preference.EditTextPreference
import androidx.preference.SwitchPreferenceCompat
import java.io.File

class SettingsActivity : AppCompatActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        padBelowBars(findViewById(android.R.id.content))
        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction().replace(android.R.id.content, Fragment()).commit()
        }
    }

    class Fragment : PreferenceFragmentCompat() {
        override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
            setPreferencesFromResource(R.xml.preferences, rootKey)
            findPreference<androidx.preference.Preference>("calib_details")?.setOnPreferenceClickListener {
                startActivity(android.content.Intent(requireContext(), CalibrationActivity::class.java))
                true
            }
            findPreference<SwitchPreferenceCompat>("vio_zupt_enabled")?.setOnPreferenceChangeListener { pref, newValue ->
                val enabled = (newValue == true)
                val updated = ZuptCalibration.setEnabled(requireContext().filesDir, enabled)
                pref.summary = if (updated.enabled) {
                    "ON — ${updated.summary()}"
                } else {
                    "OFF — unconstrained VIO (${updated.summary()})"
                }
                true
            }
            findPreference<androidx.preference.Preference>("vio_zupt_calibrate")?.setOnPreferenceClickListener {
                val i = android.content.Intent(requireContext(), MainActivity::class.java).apply {
                    putExtra("zupt_calib", true)
                    addFlags(
                        android.content.Intent.FLAG_ACTIVITY_CLEAR_TOP or
                            android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                }
                startActivity(i)
                true
            }
            findPreference<androidx.preference.Preference>("vio_acc_trust_calibrate")?.setOnPreferenceClickListener {
                val i = android.content.Intent(requireContext(), MainActivity::class.java).apply {
                    putExtra("imu_trust_calib", true)
                    addFlags(
                        android.content.Intent.FLAG_ACTIVITY_CLEAR_TOP or
                            android.content.Intent.FLAG_ACTIVITY_SINGLE_TOP
                    )
                }
                startActivity(i)
                true
            }
            findPreference<ListPreference>("vio_acc_noise_scale")?.setOnPreferenceChangeListener { _, newValue ->
                syncImuTrustPreference(overrideValue = newValue?.toString())
                true
            }
            syncZuptPreference()
            syncImuTrustPreference()
            val flood = File(requireContext().filesDir, "flood.txt")
            val floodValues = HashMap<String, String>()
            runCatching {
                if (flood.isFile) for (line in flood.readLines()) {
                    val p = line.split('=')
                    if (p.size == 2) floodValues[p[0].trim()] = p[1].trim()
                }
            }
            fun writeFlood() {
                runCatching {
                    flood.writeText(
                        "max_features=" + (floodValues["max_features"] ?: "300") + "\n" +
                            "min_dist=" + (floodValues["min_dist"] ?: "5") + "\n" +
                            "max_tracks=" + (floodValues["max_tracks"] ?: "300") + "\n" +
                            "reacq=" + (floodValues["reacq"] ?: "0") + "\n" +
                            "lg_threshold=" + (floodValues["lg_threshold"] ?: "0.08") + "\n",
                    )
                }
            }
            val floodDefaults = mapOf(
                "max_features" to "300",
                "min_dist" to "5",
                "max_tracks" to "300",
                "lg_threshold" to "0.08",
            )
            val specs = listOf(
                Triple("vio_max_features", "max_features", { v: String -> v.toIntOrNull()?.coerceIn(40, 300)?.toString() }),
                Triple("vio_min_dist", "min_dist", { v: String -> v.toFloatOrNull()?.coerceIn(2f, 60f)?.toString() }),
                Triple("vio_max_tracks", "max_tracks", { v: String -> v.toIntOrNull()?.coerceIn(20, 300)?.toString() }),
                Triple("vio_lg_threshold", "lg_threshold", { v: String -> v.toFloatOrNull()?.coerceIn(0.01f, 0.9f)?.toString() }),
            )
            for ((key, fileKey, normalize) in specs) {
                findPreference<EditTextPreference>(key)?.apply {
                    text = floodValues[fileKey] ?: floodDefaults[fileKey]
                    setOnPreferenceChangeListener { _, value ->
                        val n = normalize(value?.toString() ?: return@setOnPreferenceChangeListener false)
                            ?: return@setOnPreferenceChangeListener false
                        floodValues[fileKey] = n
                        writeFlood()
                        true
                    }
                }
            }
            findPreference<SwitchPreferenceCompat>("lightglue_tracker")?.apply {
                val flag = File(requireContext().filesDir, "lightglue.txt")
                isChecked = !flag.exists() || flag.readText().trim() != "0"
                setOnPreferenceChangeListener { _, newValue ->
                    flag.writeText(if (newValue == true) "1" else "0")
                    true
                }
            }
            findPreference<SwitchPreferenceCompat>("klt_fallback")?.apply {
                val flag = File(requireContext().filesDir, "klt_fallback.txt")
                isChecked = flag.exists() && flag.readText().trim() == "1"
                setOnPreferenceChangeListener { _, newValue ->
                    flag.writeText(if (newValue == true) "1" else "0")
                    true
                }
            }
            findPreference<androidx.preference.Preference>("tracking_selftest")?.setOnPreferenceClickListener {
                startActivity(android.content.Intent(requireContext(), TrackingSelfTestActivity::class.java))
                true
            }
            findPreference<androidx.preference.Preference>("laser_cnn_selftest")?.setOnPreferenceClickListener { pref ->
                pref.summary = "Running Hexagon HTP NPU benchmark…"
                val appCtx = requireContext().applicationContext
                Thread {
                    val res = runCatching { LaserCnnNpu.runSelfTest(appCtx) }
                        .getOrElse { "Error: ${it.message}" }
                    activity?.runOnUiThread {
                        if (isAdded) {
                            pref.summary = res
                            android.widget.Toast.makeText(requireContext(), res, android.widget.Toast.LENGTH_LONG).show()
                        }
                    }
                }.start()
                true
            }
            findPreference<androidx.preference.Preference>("print_tag_sheet")?.setOnPreferenceClickListener {
                val sizeMm = AppSettings.load(requireContext()).tagSizeMm
                TagSheetExporter.saveAndShareA4Pdf(requireContext(), sizeMm)
                true
            }
            val mgr = requireContext().getSystemService(CameraManager::class.java)
            val st = AppSettings.load(requireContext())
            val fps = st.targetFps
            val cams = CameraInfo.backCameraIds(mgr).mapNotNull { id ->
                runCatching { CameraInfo.query(mgr, id, fps, 0) }.getOrNull()
            }
            findPreference<ListPreference>("camera_id")?.apply {
                entries = cams.map { it.label }.toTypedArray()
                entryValues = cams.map { it.id }.toTypedArray()
                if (value == null && cams.isNotEmpty()) value = cams.first().id
            }
            val rigs = StereoCameraRig.discoverAll(
                mgr = mgr,
                targetFps = fps,
                maxLongSide = 960,
                preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                filesDir = requireContext().filesDir,
            )
            val stereoSwitch = findPreference<SwitchPreferenceCompat>("stereo_rig_enabled")
            val stereoPairPref = findPreference<ListPreference>("stereo_rig_pair")
            fun activeRigFor(pairKey: String?): StereoCameraRig? =
                if (!pairKey.isNullOrBlank()) rigs.firstOrNull { it.pairKey == pairKey } ?: rigs.firstOrNull()
                else rigs.firstOrNull()

            stereoSwitch?.apply {
                val active = activeRigFor(st.stereoRigPair)
                if (active != null) {
                    summary = "Active: ${active.pickerLabel}"
                    isEnabled = true
                } else {
                    summary = "Not supported on this device (requires back LOGICAL_MULTI_CAMERA; use Back camera below for single-camera mode)"
                    isChecked = false
                    isEnabled = false
                }
            }
            stereoPairPref?.apply {
                if (rigs.isNotEmpty()) {
                    val autoLabel = "Auto — ${rigs.first().pickerLabel}"
                    entries = (listOf(autoLabel) + rigs.map { it.pickerLabel }).toTypedArray()
                    entryValues = (listOf("") + rigs.map { it.pairKey }).toTypedArray()
                    if (value == null || (value.isNotEmpty() && rigs.none { it.pairKey == value })) {
                        value = ""
                    }
                    isEnabled = true
                    setOnPreferenceChangeListener { _, newValue ->
                        val chosen = activeRigFor(newValue?.toString())
                        if (chosen != null) {
                            stereoSwitch?.summary = "Active: ${chosen.pickerLabel}"
                        }
                        true
                    }
                } else {
                    entries = arrayOf("No stereo logical camera pairs found")
                    entryValues = arrayOf("")
                    value = ""
                    isEnabled = false
                }
            }
        }

        override fun onResume() {
            super.onResume()
            syncZuptPreference()
            syncImuTrustPreference()
        }

        private fun syncImuTrustPreference(overrideValue: String? = null) {
            val ctx = context ?: return
            val saved = ImuTrustCalibration.load(ctx.filesDir)
            val prefVal = overrideValue
                ?: androidx.preference.PreferenceManager.getDefaultSharedPreferences(ctx)
                    .getString("vio_acc_noise_scale", "3.0")
                ?: "3.0"
            findPreference<ListPreference>("vio_acc_noise_scale")?.apply {
                if (overrideValue == null && value != prefVal) {
                    value = prefVal
                }
                val idx = findIndexOfValue(prefVal)
                summary = if (prefVal == ImuTrustCalibration.PREF_CALIBRATED_VALUE) {
                    saved?.shortSummary() ?: "Not calibrated yet — falls back to 3.0× until calibrated"
                } else if (idx >= 0 && entries != null && idx < entries.size) {
                    entries[idx]
                } else {
                    prefVal
                }
            }
            findPreference<androidx.preference.Preference>("vio_acc_trust_calibrate")?.summary =
                saved?.shortSummary()
                    ?: "Slide 30 cm across the ChArUco board to calibrate ACC_N against known metric travel"
        }

        private fun syncZuptPreference() {
            val ctx = context ?: return
            val cfg = ZuptCalibration.load(ctx.filesDir)
            findPreference<SwitchPreferenceCompat>("vio_zupt_enabled")?.apply {
                isChecked = cfg.enabled
                summary = if (cfg.enabled) {
                    "ON — ${cfg.summary()}"
                } else {
                    "OFF — unconstrained VIO (${cfg.summary()})"
                }
            }
        }
    }
}
