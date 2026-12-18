package com.rawmechatronics.easyscanner

import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import java.util.Locale

/**
 * Lightweight, purely informational thermal & battery-temperature monitor.
 *
 * Samples every 2 seconds via Android's sticky `ACTION_BATTERY_CHANGED` intent and
 * `PowerManager.currentThermalStatus` (API 29+). NEVER throttles, pauses, or stops a scan —
 * stopping is always the user's decision.
 */
class DeviceThermalMonitor(private val context: Context) {

    enum class Level {
        NORMAL,
        WARM,
        HOT,
    }

    data class Snapshot(
        val tempC: Float,
        val thermalStatus: Int,
        val level: Level,
    ) {
        fun compactTag(fpsNow: Double, targetFps: Int): String {
            val tempStr = if (tempC.isFinite() && tempC > 0f) {
                "%.0f°C".format(Locale.US, tempC)
            } else {
                ""
            }
            val fpsThrottled = targetFps >= 24 && fpsNow > 1.0 && fpsNow < targetFps * 0.72
            return when (level) {
                Level.HOT -> {
                    val reason = if (fpsThrottled) " · throttling" else " · hot"
                    if (tempStr.isNotEmpty()) "HOT $tempStr$reason" else "HOT$reason"
                }
                Level.WARM -> {
                    val reason = if (fpsThrottled) " · throttle?" else ""
                    if (tempStr.isNotEmpty()) "Warm $tempStr$reason" else "Warm$reason"
                }
                Level.NORMAL -> tempStr
            }
        }
    }

    private var lastSampleMs = 0L
    private var cached = Snapshot(Float.NaN, 0, Level.NORMAL)

    fun sample(): Snapshot {
        val now = SystemClock.elapsedRealtime()
        if (now - lastSampleMs < SAMPLE_INTERVAL_MS && lastSampleMs != 0L) return cached
        lastSampleMs = now

        val tempC = runCatching {
            val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val tenths = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, Int.MIN_VALUE) ?: Int.MIN_VALUE
            if (tenths > 0 && tenths < 1200) tenths / 10f else Float.NaN
        }.getOrDefault(Float.NaN)

        val status = runCatching {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                context.getSystemService(PowerManager::class.java)?.currentThermalStatus
                    ?: PowerManager.THERMAL_STATUS_NONE
            } else {
                0
            }
        }.getOrDefault(0)

        val level = when {
            (tempC.isFinite() && tempC >= HOT_TEMP_C) ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && status >= PowerManager.THERMAL_STATUS_SEVERE) -> Level.HOT
            (tempC.isFinite() && tempC >= WARM_TEMP_C) ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && status >= PowerManager.THERMAL_STATUS_MODERATE) -> Level.WARM
            else -> Level.NORMAL
        }
        cached = Snapshot(tempC = tempC, thermalStatus = status, level = level)
        return cached
    }

    companion object {
        private const val SAMPLE_INTERVAL_MS = 2000L
        private const val WARM_TEMP_C = 41.0f
        private const val HOT_TEMP_C = 45.0f
    }
}
