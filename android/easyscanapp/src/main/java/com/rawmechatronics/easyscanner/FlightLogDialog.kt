package com.rawmechatronics.easyscanner

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.SystemClock
import android.text.SpannableStringBuilder
import android.text.Spanned
import android.text.style.ForegroundColorSpan
import android.view.Gravity
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import java.util.Locale

private enum class LogFilter { ALL, FAULTS, ACTIONS }
private data class FlightPillStyle(val label: String, val fill: Int, val stroke: Int, val text: Int)

internal fun MainActivity.updateFlightLogPills(thermal: DeviceThermalMonitor.Snapshot? = null) {
    if (!isBindingReady) return
    val now = SystemClock.elapsedRealtime()
    if (now - lastFlightPillUpdateMs < 900L) return
    lastFlightPillUpdateMs = now

    if (thermal != null && (thermal.tempC.isFinite() || thermal.thermalStatus > 0)) {
        val state = when (thermal.level) {
            DeviceThermalMonitor.Level.HOT -> ScanFlightLog.State.WARN
            DeviceThermalMonitor.Level.WARM -> ScanFlightLog.State.OK
            DeviceThermalMonitor.Level.NORMAL -> ScanFlightLog.State.OK
        }
        val tStr = if (thermal.tempC.isFinite()) "%.1fC".format(Locale.US, thermal.tempC) else "?"
        val detail = "$tStr (${thermal.level.name}, st=${thermal.thermalStatus})"
        ScanFlightLog.setStatus("THERMAL", state, detail, logTransition = true)
    }

    val badge = ScanFlightLog.healthBadge()
    val dp = resources.displayMetrics.density
    val style = when {
        badge.faultCount > 0 ->
            FlightPillStyle("LOG ⚠ ${badge.faultCount}", 0xCC7F1D1D.toInt(), 0xFFFB7185.toInt(), 0xFFFFE4E6.toInt())
        badge.warnCount > 0 ->
            FlightPillStyle("LOG ! ${badge.warnCount}", 0xCC78350F.toInt(), 0xFFF59E0B.toInt(), 0xFFFEF3C7.toInt())
        else ->
            FlightPillStyle("LOG OK", 0xA60F172A.toInt(), 0xFF334155.toInt(), 0xFF86EFAC.toInt())
    }
    val textLabel = style.label
    val fillColor = style.fill
    val strokeColor = style.stroke
    val textColor = style.text
    val strokePx = (if (badge.faultCount > 0) 1.5f else 1.0f) * dp

    val styleKey = "$textLabel|$fillColor|$proHud"
    if (styleKey == lastFlightPillStyleKey) return
    lastFlightPillStyleKey = styleKey

    b.cleanLogPill.text = textLabel
    b.cleanLogPill.setTextColor(textColor)
    b.cleanLogPill.background = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = 999f * dp
        setColor(fillColor)
        setStroke(strokePx.toInt().coerceAtLeast(1), strokeColor)
    }

    b.logPillButton.text = textLabel
    b.logPillButton.setTextColor(textColor)
    b.logPillButton.background = GradientDrawable().apply {
        shape = GradientDrawable.RECTANGLE
        cornerRadius = 6f * dp
        setColor(fillColor)
        setStroke(strokePx.toInt().coerceAtLeast(1), strokeColor)
    }
}

internal fun MainActivity.showFlightLogDialog() {
    if (isFinishing || isDestroyed) return
    dismissFlightLogDialog()

    val dp = resources.displayMetrics.density
    fun dpx(v: Int) = (v * dp).toInt()

    var filter = LogFilter.ALL

    val root = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(0xFF0B101B.toInt())
        setPadding(dpx(12), dpx(10), dpx(12), dpx(8))
    }

    val fileLine = TextView(this).apply {
        textSize = 10.5f
        typeface = Typeface.MONOSPACE
        setTextColor(0xFF94A3B8.toInt())
        text = "File: ${ScanFlightLog.currentLogFile()?.name ?: "in-memory"}  (logcat tag: ${ScanFlightLog.LOGCAT_TAG})"
        setPadding(0, 0, 0, dpx(6))
    }
    root.addView(fileLine)

    // Subsystem health truth table
    val healthHeader = TextView(this).apply {
        text = "SUBSYSTEM HEALTH"
        textSize = 10.5f
        typeface = Typeface.MONOSPACE
        setTypeface(typeface, Typeface.BOLD)
        setTextColor(0xFF94A3B8.toInt())
        setPadding(0, dpx(2), 0, dpx(3))
    }
    root.addView(healthHeader)

    val healthText = TextView(this).apply {
        textSize = 11f
        typeface = Typeface.MONOSPACE
        setTextIsSelectable(true)
        setLineSpacing(2f, 1.05f)
    }
    val healthScroll = ScrollView(this).apply {
        setBackgroundColor(0xFF111827.toInt())
        setPadding(dpx(8), dpx(6), dpx(8), dpx(6))
        addView(healthText)
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            dpx(150),
        ).apply { bottomMargin = dpx(8) }
    }
    root.addView(healthScroll)

    // Filter tabs
    val tabRow = LinearLayout(this).apply {
        orientation = LinearLayout.HORIZONTAL
        gravity = Gravity.CENTER_VERTICAL
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { bottomMargin = dpx(6) }
    }
    val tabAll = makeFilterTab(this, "All", dp)
    val tabFaults = makeFilterTab(this, "Faults", dp)
    val tabActions = makeFilterTab(this, "Actions", dp)
    tabRow.addView(tabAll)
    tabRow.addView(tabFaults)
    tabRow.addView(tabActions)
    root.addView(tabRow)

    // Chronological event stream
    val logText = TextView(this).apply {
        textSize = 10.5f
        typeface = Typeface.MONOSPACE
        setTextIsSelectable(true)
        setLineSpacing(1.5f, 1.04f)
    }
    val logScroll = ScrollView(this).apply {
        setBackgroundColor(0xFF070B12.toInt())
        setPadding(dpx(8), dpx(6), dpx(8), dpx(6))
        addView(logText)
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            dpx(280),
        )
    }
    root.addView(logScroll)

    fun styleTabs() {
        fun styleOne(tv: TextView, active: Boolean) {
            tv.setTextColor(if (active) Color.WHITE else 0xFF94A3B8.toInt())
            tv.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 6f * dp
                setColor(if (active) 0xFF1D4ED8.toInt() else 0xFF1E293B.toInt())
            }
        }
        styleOne(tabAll, filter == LogFilter.ALL)
        styleOne(tabFaults, filter == LogFilter.FAULTS)
        styleOne(tabActions, filter == LogFilter.ACTIONS)
    }

    fun renderContent(scrollToEnd: Boolean) {
        styleTabs()
        val health = ScanFlightLog.snapshotHealth()
        val hsb = SpannableStringBuilder()
        if (health.isEmpty()) {
            hsb.append("No subsystems reported yet.")
            hsb.setSpan(ForegroundColorSpan(0xFF94A3B8.toInt()), 0, hsb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        } else {
            for (h in health) {
                val start = hsb.length
                val failPart = if (h.failCount > 0L) " [${h.failCount}x]" else ""
                hsb.append("${h.subsys.padEnd(12)} ${h.state.tag.padEnd(6)} ${h.detail}$failPart\n")
                val color = when (h.state) {
                    ScanFlightLog.State.FAIL, ScanFlightLog.State.BYPASS -> 0xFFFB7185.toInt()
                    ScanFlightLog.State.WARN -> 0xFFFBBF24.toInt()
                    ScanFlightLog.State.OK -> 0xFF34D399.toInt()
                    else -> 0xFF94A3B8.toInt()
                }
                hsb.setSpan(ForegroundColorSpan(color), start, hsb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
        }
        healthText.text = hsb

        val events = ScanFlightLog.snapshotEvents(
            faultsOnly = filter == LogFilter.FAULTS,
            actionsOnly = filter == LogFilter.ACTIONS,
            maxCount = 400,
        )
        val esb = SpannableStringBuilder()
        if (events.isEmpty()) {
            val emptyMsg = when (filter) {
                LogFilter.FAULTS -> "No warnings or failures recorded."
                LogFilter.ACTIONS -> "No actions recorded yet."
                LogFilter.ALL -> "No events recorded yet."
            }
            esb.append(emptyMsg)
            esb.setSpan(ForegroundColorSpan(0xFF94A3B8.toInt()), 0, esb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
        } else {
            for (ev in events) {
                val start = esb.length
                esb.append(ev.formatLine()).append('\n')
                val color = when (ev.level) {
                    ScanFlightLog.Level.FAIL, ScanFlightLog.Level.CRASH -> 0xFFFB7185.toInt()
                    ScanFlightLog.Level.WARN -> 0xFFFBBF24.toInt()
                    ScanFlightLog.Level.OK -> 0xFF34D399.toInt()
                    ScanFlightLog.Level.ACT -> 0xFF7DD3FC.toInt()
                    ScanFlightLog.Level.INFO -> 0xFFCBD5E1.toInt()
                }
                esb.setSpan(ForegroundColorSpan(color), start, esb.length, Spanned.SPAN_EXCLUSIVE_EXCLUSIVE)
            }
        }
        logText.text = esb
        if (scrollToEnd) {
            logScroll.post { logScroll.fullScroll(View.FOCUS_DOWN) }
        }
    }

    tabAll.setOnClickListener { filter = LogFilter.ALL; renderContent(scrollToEnd = true) }
    tabFaults.setOnClickListener { filter = LogFilter.FAULTS; renderContent(scrollToEnd = true) }
    tabActions.setOnClickListener { filter = LogFilter.ACTIONS; renderContent(scrollToEnd = true) }

    val dlg = AlertDialog.Builder(this)
        .setTitle("System Health & Flight Log")
        .setView(root)
        .setPositiveButton("Save Log", null)
        .setNeutralButton("Copy", null)
        .setNegativeButton("Close", null)
        .create()

    dlg.setOnShowListener {
        dlg.getButton(AlertDialog.BUTTON_POSITIVE)?.setOnClickListener {
            Thread({
                val res = runCatching { ScanFlightLog.exportToDownloads(applicationContext) }
                runOnUiThread {
                    if (isFinishing || isDestroyed) return@runOnUiThread
                    res.onSuccess { (_, rel) ->
                        Toast.makeText(this, "Saved log to Downloads/$rel", Toast.LENGTH_LONG).show()
                    }.onFailure { e ->
                        Toast.makeText(this, "Log save failed: ${e.message}", Toast.LENGTH_LONG).show()
                    }
                }
            }, "es-log-export").start()
        }
        dlg.getButton(AlertDialog.BUTTON_NEUTRAL)?.setOnClickListener {
            val report = ScanFlightLog.formatFullReport(
                faultsOnly = filter == LogFilter.FAULTS,
                actionsOnly = filter == LogFilter.ACTIONS,
            )
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            cm?.setPrimaryClip(ClipData.newPlainText("EasyScanner Flight Log", report))
            Toast.makeText(this, "Flight log copied (${report.length} chars)", Toast.LENGTH_SHORT).show()
        }
    }

    val ticker = object : Runnable {
        override fun run() {
            if (isFinishing || isDestroyed || flightLogDialog !== dlg || !dlg.isShowing) return
            renderContent(scrollToEnd = false)
            main.postDelayed(this, 1000L)
        }
    }
    dlg.setOnDismissListener {
        flightLogTicker?.let { main.removeCallbacks(it) }
        flightLogTicker = null
        if (flightLogDialog === dlg) flightLogDialog = null
    }

    flightLogDialog = dlg
    flightLogTicker = ticker
    renderContent(scrollToEnd = true)
    dlg.show()
    main.postDelayed(ticker, 1000L)
}

internal fun MainActivity.dismissFlightLogDialog() {
    flightLogTicker?.let { main.removeCallbacks(it) }
    flightLogTicker = null
    runCatching { flightLogDialog?.dismiss() }
    flightLogDialog = null
}

private fun makeFilterTab(ctx: Context, label: String, dp: Float): TextView =
    TextView(ctx).apply {
        text = label
        textSize = 11.5f
        typeface = Typeface.MONOSPACE
        setTypeface(typeface, Typeface.BOLD)
        gravity = Gravity.CENTER
        setPadding((12 * dp).toInt(), (6 * dp).toInt(), (12 * dp).toInt(), (6 * dp).toInt())
        layoutParams = LinearLayout.LayoutParams(
            ViewGroup.LayoutParams.WRAP_CONTENT,
            ViewGroup.LayoutParams.WRAP_CONTENT,
        ).apply { marginEnd = (6 * dp).toInt() }
    }
