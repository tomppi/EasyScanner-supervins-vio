package com.rawmechatronics.easyscanner

import android.content.Context
import java.io.File
import java.util.Locale

/**
 * The one number the manual VIO step adjusts: the camera-IMU time offset across
 * all present `kalibr_imucam_chain*.yaml` files (`kalibr_imucam_chain.yaml`,
 * `_uw.yaml`, `_wide.yaml`, and `_stereo.yaml` cam0/cam1). SuperVINS/OpenVINS
 * reads the offset at startup, so rewriting every present chain file ensures
 * manual edits persist across Wide, UW, and Stereo VIO restarts.
 */
object VioTuning {
    private val line = Regex("(?m)^(\\s*timeshift_cam_imu:\\s*)([-+0-9.eE]+).*$")

    private val CHAIN_FILES = listOf(
        "kalibr_imucam_chain.yaml",
        "kalibr_imucam_chain_uw.yaml",
        "kalibr_imucam_chain_wide.yaml",
        "kalibr_imucam_chain_stereo.yaml",
    )

    fun file(ctx: Context): File = File(ctx.filesDir, "openvins-config/kalibr_imucam_chain.yaml")

    fun readMs(ctx: Context): Double = readMs(File(ctx.filesDir, "openvins-config"))

    internal fun readMs(vioDir: File): Double {
        for (name in CHAIN_FILES) {
            val f = File(vioDir, name)
            if (!f.isFile) continue
            val value = try {
                val m = line.find(f.readText())
                m?.groupValues?.get(2)?.toDoubleOrNull()?.times(1000.0)
            } catch (_: Exception) {
                null
            }
            if (value != null && value.isFinite()) return value
        }
        return 0.0
    }

    fun writeMs(ctx: Context, ms: Double): Boolean = writeMs(File(ctx.filesDir, "openvins-config"), ms)

    internal fun writeMs(vioDir: File, ms: Double): Boolean {
        if (!ms.isFinite()) return false
        val targetSec = ms / 1000.0
        // Measure the existing base timeshift so stereo cam1 - cam0 (inter_cam_dt_sec) and
        // per-lens Wide/UW offsets are preserved via delta shift instead of zeroed out.
        var oldBaseSec: Double? = null
        for (name in CHAIN_FILES) {
            val f = File(vioDir, name)
            if (!f.isFile) continue
            val v = runCatching { line.find(f.readText())?.groupValues?.get(2)?.toDoubleOrNull() }.getOrNull()
            if (v != null && v.isFinite()) {
                oldBaseSec = v
                break
            }
        }
        val deltaSec = oldBaseSec?.let { targetSec - it }
        var anyUpdated = false
        for (name in CHAIN_FILES) {
            val f = File(vioDir, name)
            if (!f.isFile) continue
            try {
                val text = f.readText()
                if (!line.containsMatchIn(text)) continue
                val updated = line.replace(text) { m ->
                    val oldVal = m.groupValues[2].toDoubleOrNull()
                    val newSec = if (deltaSec != null && oldVal != null && oldVal.isFinite()) {
                        (oldVal + deltaSec).coerceIn(-0.2, 0.2)
                    } else {
                        targetSec
                    }
                    m.groupValues[1] + String.format(Locale.US, "%.9f", newSec)
                }
                f.writeText(updated)
                anyUpdated = true
            } catch (_: Exception) {
            }
        }
        return anyUpdated
    }
}
