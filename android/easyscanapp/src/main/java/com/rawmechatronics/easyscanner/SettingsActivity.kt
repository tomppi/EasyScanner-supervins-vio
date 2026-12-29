package com.rawmechatronics.easyscanner

import android.app.AlertDialog
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.hardware.camera2.CameraManager
import android.os.Bundle
import android.text.InputType
import android.view.Gravity
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import kotlin.math.roundToInt
import androidx.appcompat.app.AppCompatActivity
import androidx.fragment.app.Fragment
import androidx.preference.EditTextPreference
import androidx.preference.ListPreference
import androidx.preference.Preference
import androidx.preference.PreferenceFragmentCompat
import androidx.preference.PreferenceManager
import androidx.preference.SwitchPreferenceCompat
import com.google.android.material.materialswitch.MaterialSwitch
import java.io.File
import java.util.Locale

class SettingsActivity : AppCompatActivity() {

    private lateinit var headerTitle: TextView
    private lateinit var headerBadge: TextView
    private val containerId = R.id.settings_fragment_container

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val dp = resources.displayMetrics.density
        fun px(v: Float) = (v * dp).toInt()
        fun rounded(fill: Int, stroke: Int = 0, r: Float = 10f) = GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = r * dp
            setColor(fill)
            if (stroke != 0) setStroke(px(1f).coerceAtLeast(1), stroke)
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(0xFF0B0D12.toInt())
            fitsSystemWindows = true
        }

        // Sleek Obsidian Header Bar (matches Scans & Calibration Hub)
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(0xFF0E1119.toInt())
            setPadding(px(14f), px(12f), px(14f), px(12f))
        }
        val backBtn = TextView(this).apply {
            text = "←"
            textSize = 18f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFFE2E8F0.toInt())
            background = rounded(0x14FFFFFF, 0x22FFFFFF, r = 999f)
            setPadding(px(12f), px(5f), px(12f), px(5f))
            setOnClickListener { onBackPressedDispatcher.onBackPressed() }
        }
        headerTitle = TextView(this).apply {
            text = "Settings"
            textSize = 19f
            setTypeface(null, Typeface.BOLD)
            setTextColor(Color.WHITE)
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                marginStart = px(12f)
            }
        }
        headerBadge = TextView(this).apply {
            text = "Clean Mode"
            textSize = 11f
            setTypeface(null, Typeface.BOLD)
            setTextColor(0xFF6EE7B7.toInt())
            background = rounded(0x2210B981, 0x4034D399, r = 999f)
            setPadding(px(10f), px(4f), px(10f), px(4f))
        }
        header.addView(backBtn)
        header.addView(headerTitle)
        header.addView(headerBadge)
        root.addView(header)

        root.addView(View(this).apply {
            setBackgroundColor(0x1AFFFFFF)
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(1f).coerceAtLeast(1))
        })

        val container = FrameLayout(this).apply {
            id = containerId
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f)
        }
        root.addView(container)
        setContentView(root)

        supportFragmentManager.addOnBackStackChangedListener { updateHeaderForBackStack() }
        if (savedInstanceState == null) {
            supportFragmentManager.beginTransaction()
                .replace(containerId, MainFragment())
                .commit()
        }
        updateHeaderForBackStack()
    }

    private fun updateHeaderForBackStack() {
        val inAdv = supportFragmentManager.backStackEntryCount > 0
        headerTitle.text = if (inAdv) "Advanced & Developer" else "Settings"
        headerBadge.visibility = if (inAdv) View.GONE else View.VISIBLE
        if (!inAdv) {
            val pro = PreferenceManager.getDefaultSharedPreferences(this).getBoolean("pro_hud_enabled", false)
            headerBadge.text = if (pro) "Pro HUD" else "Clean HUD"
            headerBadge.setTextColor(if (pro) 0xFFFDE68A.toInt() else 0xFF6EE7B7.toInt())
            val dp = resources.displayMetrics.density
            headerBadge.background = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = 999f * dp
                setColor(if (pro) 0x28F59E0B else 0x2210B981)
                setStroke((1f * dp).toInt().coerceAtLeast(1), if (pro) 0x55F59E0B else 0x4034D399)
            }
        }
    }

    fun openAdvancedScreen() {
        supportFragmentManager.beginTransaction()
            .replace(containerId, AdvancedFragment())
            .addToBackStack("advanced")
            .commit()
    }

    fun refreshHeaderBadge() = updateHeaderForBackStack()

    /** Obsidian grouped-card main Settings screen matching the approved mockup. */
    class MainFragment : Fragment() {
        private lateinit var contentCol: LinearLayout

        override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?): View {
            val ctx = requireContext()
            val dp = resources.displayMetrics.density
            val scroll = ScrollView(ctx).apply {
                setBackgroundColor(0xFF0B0D12.toInt())
            }
            contentCol = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                val p = (14f * dp).toInt()
                setPadding(p, p, p, (28f * dp).toInt())
            }
            scroll.addView(contentCol)
            return scroll
        }

        override fun onResume() {
            super.onResume()
            rebuild()
        }

        private fun rebuild() {
            val ctx = context ?: return
            if (!::contentCol.isInitialized) return
            contentCol.removeAllViews()
            val dp = resources.displayMetrics.density
            fun px(v: Float) = (v * dp).toInt()
            fun rounded(fill: Int, stroke: Int = 0, r: Float = 16f) = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = r * dp
                setColor(fill)
                if (stroke != 0) setStroke(px(1f).coerceAtLeast(1), stroke)
            }

            val prefs = PreferenceManager.getDefaultSharedPreferences(ctx)
            val st = AppSettings.load(ctx)

            fun addGroupHeader(title: String, first: Boolean = false) {
                contentCol.addView(TextView(ctx).apply {
                    text = title.uppercase(Locale.US)
                    textSize = 11f
                    setTypeface(null, Typeface.BOLD)
                    letterSpacing = 0.08f
                    setTextColor(0xFF64748B.toInt())
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply {
                        topMargin = if (first) px(2f) else px(16f)
                        bottomMargin = px(7f)
                        marginStart = px(4f)
                    }
                })
            }

            fun makeCard(): LinearLayout = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = rounded(0xFF131722.toInt(), 0x1CFFFFFF, r = 16f)
            }

            fun addDivider(card: LinearLayout) {
                card.addView(View(ctx).apply {
                    setBackgroundColor(0x14FFFFFF)
                    layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, px(1f).coerceAtLeast(1)).apply {
                        marginStart = px(14f)
                    }
                })
            }

            fun addActionRow(
                card: LinearLayout,
                title: String,
                subtitle: String,
                pillText: String,
                titleColor: Int = Color.WHITE,
                subtitleColor: Int = 0xFF94A3B8.toInt(),
                pillBg: Int = 0x18FFFFFF,
                pillFg: Int = 0xFF93C5FD.toInt(),
                onClick: () -> Unit,
            ) {
                if (card.childCount > 0) addDivider(card)
                val row = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(px(14f), px(13f), px(14f), px(13f))
                    isClickable = true
                    isFocusable = true
                    setOnClickListener { onClick() }
                }
                val txtCol = LinearLayout(ctx).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        marginEnd = px(10f)
                    }
                }
                txtCol.addView(TextView(ctx).apply {
                    text = title
                    textSize = 14f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(titleColor)
                })
                txtCol.addView(TextView(ctx).apply {
                    text = subtitle
                    textSize = 12f
                    setTextColor(subtitleColor)
                    setPadding(0, px(2f), 0, 0)
                })
                val pill = TextView(ctx).apply {
                    text = pillText
                    textSize = 12f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(pillFg)
                    background = rounded(pillBg, 0, r = 9f)
                    setPadding(px(10f), px(5f), px(10f), px(5f))
                }
                row.addView(txtCol)
                row.addView(pill)
                card.addView(row)
            }

            fun addSwitchRow(
                card: LinearLayout,
                title: String,
                subtitle: String,
                checked: Boolean,
                enabled: Boolean = true,
                onChanged: (Boolean) -> Unit,
            ) {
                if (card.childCount > 0) addDivider(card)
                val row = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    setPadding(px(14f), px(11f), px(14f), px(11f))
                    alpha = if (enabled) 1f else 0.45f
                }
                val txtCol = LinearLayout(ctx).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f).apply {
                        marginEnd = px(10f)
                    }
                }
                txtCol.addView(TextView(ctx).apply {
                    text = title
                    textSize = 14f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(Color.WHITE)
                })
                txtCol.addView(TextView(ctx).apply {
                    text = subtitle
                    textSize = 12f
                    setTextColor(0xFF94A3B8.toInt())
                    setPadding(0, px(2f), 0, 0)
                })
                val sw = MaterialSwitch(ctx).apply {
                    isChecked = checked
                    isEnabled = enabled
                    setOnCheckedChangeListener { _, isNowChecked -> onChanged(isNowChecked) }
                }
                row.setOnClickListener { if (enabled) sw.toggle() }
                row.addView(txtCol)
                row.addView(sw)
                card.addView(row)
            }

            fun showObsidianPickerSheet(
                sheetTitle: String,
                labels: Array<String>,
                selectedIdx: Int,
                onSelected: (Int) -> Unit,
            ) {
                val dlg = com.google.android.material.bottomsheet.BottomSheetDialog(ctx)
                val sheet = LinearLayout(ctx).apply {
                    orientation = LinearLayout.VERTICAL
                    background = GradientDrawable().apply {
                        shape = GradientDrawable.RECTANGLE
                        cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
                        setColor(0xFF11151F.toInt())
                        setStroke(px(1f).coerceAtLeast(1), 0x26FFFFFF)
                    }
                    setPadding(px(16f), px(10f), px(16f), px(22f))
                }
                sheet.addView(View(ctx).apply {
                    background = rounded(0x40FFFFFF, r = 99f)
                    layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                        gravity = Gravity.CENTER_HORIZONTAL
                        bottomMargin = px(12f)
                    }
                })
                val hdr = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply { bottomMargin = px(12f) }
                }
                hdr.addView(TextView(ctx).apply {
                    text = sheetTitle
                    textSize = 16.5f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(Color.WHITE)
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                })
                hdr.addView(TextView(ctx).apply {
                    text = "Cancel"
                    textSize = 12.5f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(0xFF94A3B8.toInt())
                    background = rounded(0x18FFFFFF, r = 999f)
                    setPadding(px(12f), px(5f), px(12f), px(5f))
                    setOnClickListener { dlg.dismiss() }
                })
                sheet.addView(hdr)

                val listScroll = ScrollView(ctx)
                val listCol = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
                listScroll.addView(listCol)
                labels.forEachIndexed { idx, label ->
                    val active = idx == selectedIdx
                    val opt = LinearLayout(ctx).apply {
                        orientation = LinearLayout.HORIZONTAL
                        gravity = Gravity.CENTER_VERTICAL
                        background = rounded(
                            if (active) 0xFF1A2238.toInt() else 0xFF161B27.toInt(),
                            if (active) 0xFF6366F1.toInt() else 0x1AFFFFFF,
                            r = 12f,
                        )
                        setPadding(px(14f), px(13f), px(14f), px(13f))
                        isClickable = true
                        isFocusable = true
                        layoutParams = LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.MATCH_PARENT,
                            LinearLayout.LayoutParams.WRAP_CONTENT,
                        ).apply { if (idx > 0) topMargin = px(8f) }
                        setOnClickListener {
                            dlg.dismiss()
                            onSelected(idx)
                        }
                    }
                    opt.addView(TextView(ctx).apply {
                        text = label
                        textSize = 14f
                        setTypeface(null, if (active) Typeface.BOLD else Typeface.NORMAL)
                        setTextColor(if (active) Color.WHITE else 0xFFCBD5E1.toInt())
                        layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                    })
                    if (active) {
                        opt.addView(TextView(ctx).apply {
                            text = "✓"
                            textSize = 15f
                            setTypeface(null, Typeface.BOLD)
                            setTextColor(0xFF818CF8.toInt())
                        })
                    }
                    listCol.addView(opt)
                }
                sheet.addView(listScroll)
                dlg.setContentView(sheet)
                dlg.show()
                (sheet.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
            }

            // ── Group 1: Scanner & Laser ────────────────────────────────────────
            addGroupHeader("Scanner & Laser", first = true)
            val scannerCard = makeCard()
            val colorEntries = resources.getStringArray(R.array.laser_color_labels)
            val colorValues = resources.getStringArray(R.array.laser_color_values)
            val colorIdx = colorValues.indexOf(st.laserColor).coerceAtLeast(0)
            val isGreen = st.laserColor.equals("green", ignoreCase = true)
            addActionRow(
                scannerCard,
                title = "Laser Colour",
                subtitle = "Matches your physical line laser",
                pillText = (if (isGreen) "Green ▾" else "Red ▾"),
                pillBg = if (isGreen) 0x2610B981 else 0x28F43F5E,
                pillFg = if (isGreen) 0xFF6EE7B7.toInt() else 0xFFFDA4AF.toInt(),
            ) {
                showObsidianPickerSheet("Laser Colour", colorEntries, colorIdx) { which ->
                    prefs.edit().putString("laser_color", colorValues[which]).apply()
                    rebuild()
                }
            }

            val mgr = ctx.getSystemService(CameraManager::class.java)
            val rigs = runCatching {
                StereoCameraRig.discoverAll(
                    mgr = mgr,
                    targetFps = st.targetFps,
                    maxLongSide = 960,
                    preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                    filesDir = ctx.filesDir,
                    userBaselineOverrideMm = st.stereoBaselineOverrideMm,
                )
            }.getOrDefault(emptyList())
            val activeRig = if (st.stereoRigPair.isNotBlank()) {
                rigs.firstOrNull { it.pairKey == st.stereoRigPair } ?: rigs.firstOrNull()
            } else {
                rigs.firstOrNull()
            }
            addSwitchRow(
                scannerCard,
                title = "Dual-Camera Stereo Rig",
                subtitle = activeRig?.let { "Wide + Ultrawide VIO & reflection filter (${it.pickerLabel})" }
                    ?: "Not supported on this device (needs logical multi-camera)",
                checked = activeRig != null && st.stereoRigEnabled,
                enabled = activeRig != null,
            ) { on ->
                prefs.edit().putBoolean("stereo_rig_enabled", on).apply()
            }

            if (activeRig != null) {
                val factoryMm = if (activeRig.hasFactoryBaseline) activeRig.factoryBaselineMeters * 1000.0 else Double.NaN
                val protectedMm = if (activeRig.hasProtectedBaseline) activeRig.protectedBaselineMm else activeRig.baselineMm
                val baselineSub = when {
                    activeRig.hasUserBaselineOverride && factoryMm.isFinite() ->
                        String.format(
                            Locale.US,
                            "User locked · protected read-only everywhere (Factory %.2f mm)",
                            factoryMm,
                        )
                    activeRig.hasUserBaselineOverride ->
                        "User locked · protected read-only everywhere"
                    factoryMm.isFinite() ->
                        "Factory hardware gap · protected read-only everywhere (tap to adjust)"
                    else ->
                        "Tap to enter exact physical lens-to-lens distance (mm)"
                }
                addActionRow(
                    scannerCard,
                    title = "Stereo Lens Baseline",
                    subtitle = baselineSub,
                    pillText = String.format(Locale.US, "%.2f mm ▾", protectedMm),
                    pillBg = if (activeRig.hasUserBaselineOverride) 0x266366F1 else 0x2210B981,
                    pillFg = if (activeRig.hasUserBaselineOverride) 0xFFA5B4FC.toInt() else 0xFF6EE7B7.toInt(),
                ) {
                    val dlg = com.google.android.material.bottomsheet.BottomSheetDialog(ctx)
                    val sheet = LinearLayout(ctx).apply {
                        orientation = LinearLayout.VERTICAL
                        background = GradientDrawable().apply {
                            shape = GradientDrawable.RECTANGLE
                            cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
                            setColor(0xFF11151F.toInt())
                            setStroke(px(1f).coerceAtLeast(1), 0x26FFFFFF)
                        }
                        setPadding(px(18f), px(12f), px(18f), px(24f))
                    }
                    sheet.addView(View(ctx).apply {
                        background = rounded(0x40FFFFFF, r = 99f)
                        layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                            gravity = Gravity.CENTER_HORIZONTAL
                            bottomMargin = px(14f)
                        }
                    })
                    sheet.addView(TextView(ctx).apply {
                        text = "Stereo Lens Baseline (mm)"
                        textSize = 17f
                        setTypeface(null, Typeface.BOLD)
                        setTextColor(Color.WHITE)
                    })
                    sheet.addView(TextView(ctx).apply {
                        text = "Exact physical center-to-center distance between Wide & Ultrawide lenses. " +
                            "Protected read-only everywhere else — no calibration or solver can change it."
                        textSize = 12.5f
                        setTextColor(0xFF94A3B8.toInt())
                        setPadding(0, px(6f), 0, px(14f))
                    })
                    val input = EditText(ctx).apply {
                        inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL
                        setText(String.format(Locale.US, "%.2f", protectedMm))
                        setSelection(text.length)
                        setTextColor(Color.WHITE)
                        setHintTextColor(0xFF64748B.toInt())
                        hint = "e.g. 14.92"
                        textSize = 16f
                        background = rounded(0xFF161B27.toInt(), 0xFF6366F1.toInt(), r = 12f)
                        setPadding(px(14f), px(12f), px(14f), px(12f))
                        layoutParams = LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.MATCH_PARENT,
                            LinearLayout.LayoutParams.WRAP_CONTENT,
                        ).apply { bottomMargin = px(14f) }
                    }
                    sheet.addView(input)
                    sheet.addView(TextView(ctx).apply {
                        text = "Save Protected Baseline"
                        textSize = 14.5f
                        setTypeface(null, Typeface.BOLD)
                        setTextColor(Color.WHITE)
                        gravity = Gravity.CENTER
                        background = rounded(0xFF6366F1.toInt(), r = 12f)
                        setPadding(px(16f), px(13f), px(16f), px(13f))
                        layoutParams = LinearLayout.LayoutParams(
                            LinearLayout.LayoutParams.MATCH_PARENT,
                            LinearLayout.LayoutParams.WRAP_CONTENT,
                        ).apply { bottomMargin = px(8f) }
                        setOnClickListener {
                            val parsed = input.text?.toString()?.trim()?.replace(',', '.')?.toDoubleOrNull()
                            if (parsed == null || !parsed.isFinite() ||
                                parsed < AppSettings.MIN_USER_STEREO_BASELINE_MM ||
                                parsed > AppSettings.MAX_USER_STEREO_BASELINE_MM
                            ) {
                                Toast.makeText(
                                    ctx,
                                    "Enter a value between ${AppSettings.MIN_USER_STEREO_BASELINE_MM.toInt()} and ${AppSettings.MAX_USER_STEREO_BASELINE_MM.toInt()} mm",
                                    Toast.LENGTH_SHORT,
                                ).show()
                                return@setOnClickListener
                            }
                            AppSettings.saveStereoBaselineOverrideMm(ctx, parsed)
                            dlg.dismiss()
                            Toast.makeText(
                                ctx,
                                String.format(Locale.US, "Stereo baseline locked to %.2f mm", parsed),
                                Toast.LENGTH_SHORT,
                            ).show()
                            rebuild()
                        }
                    })
                    if (factoryMm.isFinite()) {
                        sheet.addView(TextView(ctx).apply {
                            text = String.format(Locale.US, "Use Factory Default (%.2f mm)", factoryMm)
                            textSize = 13.5f
                            setTypeface(null, Typeface.BOLD)
                            setTextColor(0xFFCBD5E1.toInt())
                            gravity = Gravity.CENTER
                            background = rounded(0xFF1A2238.toInt(), 0x26FFFFFF, r = 12f)
                            setPadding(px(16f), px(11f), px(16f), px(11f))
                            layoutParams = LinearLayout.LayoutParams(
                                LinearLayout.LayoutParams.MATCH_PARENT,
                                LinearLayout.LayoutParams.WRAP_CONTENT,
                            )
                            setOnClickListener {
                                AppSettings.saveStereoBaselineOverrideMm(ctx, null)
                                dlg.dismiss()
                                Toast.makeText(
                                    ctx,
                                    String.format(Locale.US, "Stereo baseline reset to factory %.2f mm", factoryMm),
                                    Toast.LENGTH_SHORT,
                                ).show()
                                rebuild()
                            }
                        })
                    }
                    dlg.setContentView(sheet)
                    dlg.show()
                }
            }

            val resEntries = resources.getStringArray(R.array.long_side_labels)
            val resValues = resources.getStringArray(R.array.long_side_values)
            val resIdx = resValues.indexOf(st.maxLongSide.toString()).coerceAtLeast(0)
            val resPill = if (st.maxLongSide == 0) "Max ▾" else "${st.maxLongSide} px ▾"
            addActionRow(
                scannerCard,
                title = "Laser / Wide Resolution",
                subtitle = "${resEntries.getOrElse(resIdx) { resPill }} · Wide laser capture (2× sharper at 1920×1440)",
                pillText = resPill,
            ) {
                showObsidianPickerSheet("Laser / Wide Resolution", resEntries, resIdx) { which ->
                    prefs.edit().putString("max_long_side", resValues[which]).apply()
                    rebuild()
                }
            }

            val uwResEntries = resources.getStringArray(R.array.uw_long_side_labels)
            val uwResValues = resources.getStringArray(R.array.uw_long_side_values)
            val uwResIdx = uwResValues.indexOf(st.uwMaxLongSide.toString()).coerceAtLeast(0)
            val uwResPill = if (st.uwMaxLongSide == 0) "Match ▾" else "${st.uwMaxLongSide} px ▾"
            addActionRow(
                scannerCard,
                title = "VIO / Ultrawide Resolution",
                subtitle = "Locks Stereo VIO + Ultrawide independently of Wide laser (960 px keeps 60 Hz VIO unchanged)",
                pillText = uwResPill,
            ) {
                showObsidianPickerSheet("VIO / Ultrawide Resolution", uwResEntries, uwResIdx) { which ->
                    prefs.edit().putString("uw_max_long_side", uwResValues[which]).apply()
                    rebuild()
                }
            }

            addSwitchRow(
                scannerCard,
                title = "Skip Preview During Laser Scan",
                subtitle = "Drops live Wide camera preview while scanning (draws live laser + 3D box on black for higher FPS)",
                checked = st.skipPreviewDuringScan,
            ) { checked ->
                prefs.edit().putBoolean("skip_preview_during_scan", checked).apply()
            }

            val fpsEntries = resources.getStringArray(R.array.fps_labels)
            val fpsValues = resources.getStringArray(R.array.fps_values)
            val fpsIdx = fpsValues.indexOf(st.targetFps.toString()).coerceAtLeast(0)
            addActionRow(
                scannerCard,
                title = "Target Frame Rate",
                subtitle = "Higher FPS smooths sweeps; 30 fps runs cooler",
                pillText = "${st.targetFps} fps ▾",
            ) {
                showObsidianPickerSheet("Target Frame Rate", fpsEntries, fpsIdx) { which ->
                    prefs.edit().putString("target_fps", fpsValues[which]).apply()
                    rebuild()
                }
            }

            val vioHzEntries = resources.getStringArray(R.array.vio_target_hz_labels)
            val vioHzValues = resources.getStringArray(R.array.vio_target_hz_values)
            val vioHzIdx = vioHzValues.indexOf(st.vioTargetHz.toString()).coerceAtLeast(0)
            val vioCappedByCam = st.vioTargetHz > st.targetFps
            addActionRow(
                scannerCard,
                title = "VIO Tracking Rate",
                subtitle = if (vioCappedByCam) {
                    "Capped by ${st.targetFps} fps camera — set Target Frame Rate to 60 fps for 60 Hz VIO"
                } else {
                    "SuperVINS visual-inertial rate (30 Hz runs cooler; 60 Hz tracks every 60 fps frame)"
                },
                pillText = "${st.vioTargetHz} Hz ▾",
                subtitleColor = if (vioCappedByCam) 0xFFFBBF24.toInt() else 0xFF94A3B8.toInt(),
            ) {
                showObsidianPickerSheet("VIO Tracking Rate", vioHzEntries, vioHzIdx) { which ->
                    prefs.edit().putString("vio_target_hz", vioHzValues[which]).apply()
                    rebuild()
                }
            }
            contentCol.addView(scannerCard)

            // ── Group 2: Tracking & Calibration ─────────────────────────────────
            addGroupHeader("Tracking & Calibration")
            val trackCard = makeCard()
            val autoPlane = AutoLaserPlane().loadFromFile(File(ctx.filesDir, "auto_laser_plane.json"))
            val hasBoardPlane = File(ctx.filesDir, "laser_plane.json").isFile
            val diodeOff = DiodeOffsetEstimator().loadFromFile(File(ctx.filesDir, "laser_diode_offset.json"))
            val calSummary = ArrayList<String>(2).apply {
                when {
                    hasBoardPlane -> add("Board plane OK")
                    autoPlane != null -> add("Plane %.1f mm (%s)".format(Locale.US, autoPlane.baselineMm, autoPlane.qualityGrade().label))
                    else -> add("Plane not calibrated")
                }
                if (diodeOff.isFinite()) add("Diode %+.0f mm".format(Locale.US, diodeOff))
            }.joinToString(" · ")
            val calHealthy = hasBoardPlane || autoPlane != null
            addActionRow(
                trackCard,
                title = "Calibration & Rig Health",
                subtitle = calSummary,
                pillText = "Open ▸",
                subtitleColor = if (calHealthy) 0xFF6EE7B7.toInt() else 0xFFFBBF24.toInt(),
                pillBg = if (calHealthy) 0x2210B981 else 0x28F59E0B,
                pillFg = if (calHealthy) 0xFF6EE7B7.toInt() else 0xFFFDE68A.toInt(),
            ) {
                startActivity(Intent(ctx, CalibrationActivity::class.java))
            }

            val kfSummary = when (st.vioKfDensity) {
                AppSettings.VioKfDensity.AUTO_LASER ->
                    "Unlimited KFs · 25 mm idle → auto 10 mm / 2.5° when Laser ON"
                AppSettings.VioKfDensity.SUPER_TIGHT ->
                    "Unlimited KFs · Super-Tight 4 mm / 1.0° / 100 ms"
                AppSettings.VioKfDensity.TIGHT ->
                    "Unlimited KFs · Tight 10 mm / 2.5° / 250 ms"
                AppSettings.VioKfDensity.NORMAL ->
                    "Unlimited KFs · Normal 25 mm / 7.0° / 800 ms"
                AppSettings.VioKfDensity.CUSTOM -> String.format(
                    Locale.US,
                    "Unlimited KFs · Custom %.0f mm / %.1f° / %.0f ms",
                    st.vioKfCustomDistMm,
                    st.vioKfCustomAngleDeg,
                    st.vioKfCustomHeartbeatSec * 1000f,
                )
            }
            val (kfPillBg, kfPillFg) = when (st.vioKfDensity) {
                AppSettings.VioKfDensity.SUPER_TIGHT -> 0x28F59E0B to 0xFFFDE68A.toInt()
                AppSettings.VioKfDensity.AUTO_LASER,
                AppSettings.VioKfDensity.TIGHT -> 0x2210B981 to 0xFF6EE7B7.toInt()
                AppSettings.VioKfDensity.CUSTOM -> 0x266366F1 to 0xFFA5B4FC.toInt()
                AppSettings.VioKfDensity.NORMAL -> 0x18FFFFFF to 0xFF93C5FD.toInt()
            }
            val kfPillLabel = if (st.vioKfDensity == AppSettings.VioKfDensity.CUSTOM) {
                String.format(Locale.US, "%.0f mm ▾", st.vioKfCustomDistMm)
            } else {
                "${st.vioKfDensity.shortPill} ▾"
            }
            addActionRow(
                trackCard,
                title = "VIO Keyframe Capture",
                subtitle = kfSummary,
                pillText = kfPillLabel,
                pillBg = kfPillBg,
                pillFg = kfPillFg,
            ) {
                showKfCaptureSheet(ctx) { rebuild() }
            }

            addSwitchRow(
                trackCard,
                title = "Track 12 mm ArUco Tags with VIO",
                subtitle = "Fuse printed stickers with SuperVINS for shiny or featureless parts",
                checked = st.tagTrackerEnabled,
            ) { on ->
                prefs.edit().putBoolean("tag_tracker_enabled", on).apply()
                rebuild()
            }

            addSwitchRow(
                trackCard,
                title = "Turntable Mode (Tags Only)",
                subtitle = "Disable IMU and track solely from 3D tag constellation",
                checked = st.tagTurntableOnly,
                enabled = st.tagTrackerEnabled,
            ) { on ->
                prefs.edit().putBoolean("tag_turntable_only", on).apply()
            }

            addActionRow(
                trackCard,
                title = "Print 12 mm Tag Sheet (A4 PDF)",
                subtitle = "120 exact-scale stickers saved to Download/EasyScanner/",
                pillText = "Share ▸",
            ) {
                TagSheetExporter.saveAndShareA4Pdf(ctx, st.tagSizeMm)
            }
            contentCol.addView(trackCard)

            // ── Group 3: PC Processing (CUDA GPU) ───────────────────────────────
            addGroupHeader("PC Processing (CUDA GPU)")
            val pcCard = makeCard()
            addActionRow(
                pcCard,
                title = "PC Worker Address",
                subtitle = st.pcWorkerUrl,
                pillText = "Edit ▸",
                pillBg = 0x2438BDF8,
                pillFg = 0xFF7DD3FC.toInt(),
            ) {
                val input = EditText(ctx).apply {
                    setText(st.pcWorkerUrl)
                    hint = AppSettings.DEFAULT_PC_WORKER_URL
                    inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
                    setSingleLine(true)
                }
                val pad = px(18f)
                val wrap = FrameLayout(ctx).apply {
                    setPadding(pad, px(8f), pad, 0)
                    addView(input)
                }
                AlertDialog.Builder(ctx)
                    .setTitle("PC CUDA Worker URL")
                    .setMessage("Address of EasyScanner pc-worker on your GPU PC (default: ${AppSettings.DEFAULT_PC_WORKER_URL}).")
                    .setView(wrap)
                    .setPositiveButton("Save") { _, _ ->
                        val cleaned = PcOffloadClient.parseCandidateUrls(input.text.toString()).joinToString(", ")
                        AppSettings.savePcWorkerUrl(ctx, cleaned)
                        rebuild()
                    }
                    .setNegativeButton(android.R.string.cancel, null)
                    .show()
            }

            addSwitchRow(
                pcCard,
                title = "Auto-Send Scans to PC on Finish",
                subtitle = "Stream scan to GPU box automatically and download the processed .ply / .splat",
                checked = st.pcWorkerAutoSend,
            ) { on ->
                AppSettings.savePcWorkerAutoSend(ctx, on)
            }

            val wolSummary = when {
                st.pcWorkerWolUrl.isNotBlank() && st.pcWorkerWolMac.isNotBlank() ->
                    "Relay: ${st.pcWorkerWolUrl} · MAC: ${st.pcWorkerWolMac}"
                st.pcWorkerWolUrl.isNotBlank() -> "Relay: ${st.pcWorkerWolUrl}"
                st.pcWorkerWolMac.isNotBlank() -> "LAN MAC: ${st.pcWorkerWolMac}"
                else -> "Optional — auto-wake sleeping GPU box before uploading"
            }
            addActionRow(
                pcCard,
                title = "Wake-on-LAN (Optional)",
                subtitle = wolSummary,
                pillText = if (st.pcWorkerWolUrl.isNotBlank() || st.pcWorkerWolMac.isNotBlank()) "Set ▸" else "Off ▸",
            ) {
                val urlIn = EditText(ctx).apply {
                    setText(st.pcWorkerWolUrl)
                    hint = "Pi Relay URL (e.g. http://192.168.3.214:8786/wake)"
                    inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_URI
                    setSingleLine(true)
                }
                val macIn = EditText(ctx).apply {
                    setText(st.pcWorkerWolMac)
                    hint = "Direct LAN MAC (e.g. b4:2e:99:f2:6a:35)"
                    inputType = InputType.TYPE_CLASS_TEXT
                    setSingleLine(true)
                }
                val box = LinearLayout(ctx).apply {
                    orientation = LinearLayout.VERTICAL
                    setPadding(px(18f), px(8f), px(18f), 0)
                    addView(urlIn)
                    addView(macIn)
                }
                AlertDialog.Builder(ctx)
                    .setTitle("Wake-on-LAN Settings")
                    .setMessage("Leave blank to skip auto-wake, or set your Raspberry Pi WoL relay URL and/or LAN MAC.")
                    .setView(box)
                    .setPositiveButton("Save") { _, _ ->
                        AppSettings.savePcWorkerWol(ctx, urlIn.text.toString(), macIn.text.toString())
                        rebuild()
                    }
                    .setNeutralButton("Clear") { _, _ ->
                        AppSettings.savePcWorkerWol(ctx, "", "")
                        rebuild()
                    }
                    .setNegativeButton(android.R.string.cancel, null)
                    .show()
            }

            addActionRow(
                pcCard,
                title = "Test PC GPU Connection",
                subtitle = "Check CUDA GPU, VRAM, native BA core & 3DGS availability",
                pillText = "Test ▸",
                pillBg = 0x2210B981,
                pillFg = 0xFF6EE7B7.toInt(),
            ) {
                Toast.makeText(ctx, "Testing ${st.pcWorkerUrl}…", Toast.LENGTH_SHORT).show()
                Thread({
                    val h = PcOffloadClient.checkHealth(st.pcWorkerUrl, timeoutMs = 4500)
                    activity?.runOnUiThread {
                        if (!isAdded) return@runOnUiThread
                        val msg = if (h.ok) {
                            "Connected to ${h.hostname}\n${h.shortSummary()}\nActive jobs: ${h.activeJobs}"
                        } else {
                            "Could not connect to ${st.pcWorkerUrl}\n${h.shortSummary()}"
                        }
                        AlertDialog.Builder(ctx)
                            .setTitle(if (h.ok) "PC GPU Ready" else "PC Worker Offline")
                            .setMessage(msg)
                            .setPositiveButton(android.R.string.ok, null)
                            .show()
                    }
                }, "es-pc-health").start()
            }
            contentCol.addView(pcCard)

            // ── Group 4: Interface & Advanced ───────────────────────────────────
            addGroupHeader("Interface & Advanced")
            val uiCard = makeCard()
            addSwitchRow(
                uiCard,
                title = "Show Pro HUD & Extra Controls",
                subtitle = "Expose legacy top-bar debug pills (compact FPS, loop closure & temp always stay visible)",
                checked = st.proHudEnabled,
            ) { on ->
                prefs.edit().putBoolean("pro_hud_enabled", on).apply()
                (activity as? SettingsActivity)?.refreshHeaderBadge()
            }

            addActionRow(
                uiCard,
                title = "Advanced & Developer",
                subtitle = "VIO tuning (ZUPT, IMU, RaCo), manual exposure, laser engine, ChArUco board & GPU clock lock",
                pillText = "57 Knobs ▸",
                titleColor = 0xFFFDE68A.toInt(),
                pillBg = 0x28F59E0B,
                pillFg = 0xFFFDE68A.toInt(),
            ) {
                (activity as? SettingsActivity)?.openAdvancedScreen()
            }
            contentCol.addView(uiCard)
        }
    }

    class AdvancedFragment : PreferenceFragmentCompat() {
        override fun onCreatePreferences(savedInstanceState: Bundle?, rootKey: String?) {
            setPreferencesFromResource(R.xml.preferences_advanced, rootKey)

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
            findPreference<Preference>("vio_zupt_calibrate")?.setOnPreferenceClickListener {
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
            findPreference<Preference>("vio_acc_trust_calibrate")?.setOnPreferenceClickListener {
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
                        "max_features=" + (floodValues["max_features"] ?: "200") + "\n" +
                            "min_dist=" + (floodValues["min_dist"] ?: "5") + "\n" +
                            "max_tracks=" + (floodValues["max_tracks"] ?: "200") + "\n" +
                            "reacq=" + (floodValues["reacq"] ?: "0") + "\n" +
                            "lg_threshold=" + (floodValues["lg_threshold"] ?: "0.08") + "\n",
                    )
                }
            }
            val floodDefaults = mapOf(
                "max_features" to "200",
                "min_dist" to "5",
                "max_tracks" to "200",
                "lg_threshold" to "0.08",
            )
            val specs = listOf(
                Triple("vio_max_features", "max_features", { v: String -> v.toIntOrNull()?.coerceIn(40, 200)?.toString() }),
                Triple("vio_min_dist", "min_dist", { v: String -> v.toFloatOrNull()?.coerceIn(2f, 60f)?.toString() }),
                Triple("vio_max_tracks", "max_tracks", { v: String -> v.toIntOrNull()?.coerceIn(20, 200)?.toString() }),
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
            findPreference<Preference>("tracking_selftest")?.setOnPreferenceClickListener {
                startActivity(android.content.Intent(requireContext(), TrackingSelfTestActivity::class.java))
                true
            }
            findPreference<Preference>("laser_cnn_selftest")?.setOnPreferenceClickListener { pref ->
                pref.summary = "Running 960×720 QNN CNN benchmark…"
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

            val rigs = runCatching {
                StereoCameraRig.discoverAll(
                    mgr = mgr,
                    targetFps = fps,
                    maxLongSide = 960,
                    preferredLogicalId = st.cameraId.takeIf { it.isNotBlank() },
                    filesDir = requireContext().filesDir,
                    userBaselineOverrideMm = st.stereoBaselineOverrideMm,
                )
            }.getOrDefault(emptyList())
            val stereoOn = st.stereoRigEnabled && rigs.isNotEmpty()
            findPreference<SwitchPreferenceCompat>("stereo_uw_vio")?.isEnabled = stereoOn
            findPreference<SwitchPreferenceCompat>("stereo_laser_enabled")?.isEnabled = stereoOn
            findPreference<SwitchPreferenceCompat>("stereo_supervins")?.isEnabled = stereoOn
            findPreference<ListPreference>("stereo_rig_pair")?.apply {
                if (rigs.isNotEmpty()) {
                    val autoLabel = "Auto — ${rigs.first().pickerLabel}"
                    entries = (listOf(autoLabel) + rigs.map { it.pickerLabel }).toTypedArray()
                    entryValues = (listOf("") + rigs.map { it.pairKey }).toTypedArray()
                    if (value == null || (value.isNotEmpty() && rigs.none { it.pairKey == value })) {
                        value = ""
                    }
                    isEnabled = stereoOn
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
                if (overrideValue == null && value != prefVal) value = prefVal
                val idx = findIndexOfValue(prefVal)
                summary = if (prefVal == ImuTrustCalibration.PREF_CALIBRATED_VALUE) {
                    saved?.shortSummary() ?: "Not calibrated yet — falls back to 3.0× until calibrated"
                } else if (idx >= 0 && entries != null && idx < entries.size) {
                    entries[idx]
                } else {
                    prefVal
                }
            }
            findPreference<Preference>("vio_acc_trust_calibrate")?.summary =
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

    companion object {
        /**
         * Shared Obsidian bottom-sheet tuner for VIO keyframe capture density & custom thresholds.
         * Keyframe capacity is strictly unlimited across 20+ minute scans and Post-Scan Global BA.
         */
        fun showKfCaptureSheet(
            ctx: Context,
            superTightSessionActive: Boolean = false,
            onChanged: (clearSessionOverride: Boolean) -> Unit,
        ) {
            val dp = ctx.resources.displayMetrics.density
            fun px(v: Float) = (v * dp).toInt()
            fun rounded(fill: Int, stroke: Int = 0, r: Float = 12f) = GradientDrawable().apply {
                shape = GradientDrawable.RECTANGLE
                cornerRadius = r * dp
                setColor(fill)
                if (stroke != 0) setStroke(px(1f).coerceAtLeast(1), stroke)
            }

            val st = AppSettings.load(ctx)
            val effectiveMode = if (superTightSessionActive) {
                AppSettings.VioKfDensity.SUPER_TIGHT
            } else {
                st.vioKfDensity
            }

            val dlg = com.google.android.material.bottomsheet.BottomSheetDialog(ctx)
            val outer = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = GradientDrawable().apply {
                    shape = GradientDrawable.RECTANGLE
                    cornerRadii = floatArrayOf(24f * dp, 24f * dp, 24f * dp, 24f * dp, 0f, 0f, 0f, 0f)
                    setColor(0xFF11151F.toInt())
                    setStroke(px(1f).coerceAtLeast(1), 0x26FFFFFF)
                }
                setPadding(px(16f), px(10f), px(16f), px(22f))
            }

            outer.addView(View(ctx).apply {
                background = rounded(0x40FFFFFF, r = 99f)
                layoutParams = LinearLayout.LayoutParams(px(36f), px(4f)).apply {
                    gravity = Gravity.CENTER_HORIZONTAL
                    bottomMargin = px(12f)
                }
            })

            val hdr = LinearLayout(ctx).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { bottomMargin = px(6f) }
            }
            hdr.addView(TextView(ctx).apply {
                text = "VIO Keyframe Capture"
                textSize = 16.5f
                setTypeface(null, Typeface.BOLD)
                setTextColor(Color.WHITE)
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            hdr.addView(TextView(ctx).apply {
                text = "Unlimited KFs"
                textSize = 11f
                setTypeface(null, Typeface.BOLD)
                setTextColor(0xFF6EE7B7.toInt())
                background = rounded(0x2210B981, 0x4034D399, r = 999f)
                setPadding(px(10f), px(4f), px(10f), px(4f))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { marginEnd = px(8f) }
            })
            hdr.addView(TextView(ctx).apply {
                text = "Close"
                textSize = 12.5f
                setTypeface(null, Typeface.BOLD)
                setTextColor(0xFF94A3B8.toInt())
                background = rounded(0x18FFFFFF, r = 999f)
                setPadding(px(12f), px(5f), px(12f), px(5f))
                setOnClickListener { dlg.dismiss() }
            })
            outer.addView(hdr)

            outer.addView(TextView(ctx).apply {
                text = "Zero max keyframe limit — 100% of captured keyframes are kept for multi-minute scans and Post-Scan RaCo Global BA."
                textSize = 12f
                setTextColor(0xFF94A3B8.toInt())
                setPadding(0, 0, 0, px(12f))
            })

            val scroll = ScrollView(ctx)
            val col = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL }
            scroll.addView(col)

            data class PresetItem(
                val mode: AppSettings.VioKfDensity,
                val title: String,
                val sub: String,
            )
            val presets = listOf(
                PresetItem(
                    AppSettings.VioKfDensity.AUTO_LASER,
                    "⚡ Auto (Tight when Laser ON)",
                    "25 mm / 7.0° idle → auto-switches to 10 mm / 2.5° / 250 ms while Laser is ON",
                ),
                PresetItem(
                    AppSettings.VioKfDensity.SUPER_TIGHT,
                    "🎯 Super Tight (4 mm / 1.0°)",
                    "Ultra-dense 4 mm / 1.0° / 100 ms knots for high-accuracy small-part sweeps",
                ),
                PresetItem(
                    AppSettings.VioKfDensity.TIGHT,
                    "Tight (10 mm / 2.5°)",
                    "Always 10 mm / 2.5° / 250 ms whether Laser is ON or OFF",
                ),
                PresetItem(
                    AppSettings.VioKfDensity.NORMAL,
                    "Normal (25 mm / 7.0°)",
                    "Lighter RAM footprint (25 mm / 7.0° / 800 ms) for room-scale walks",
                ),
            )

            presets.forEachIndexed { idx, item ->
                val active = effectiveMode == item.mode
                val card = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    gravity = Gravity.CENTER_VERTICAL
                    background = rounded(
                        if (active) 0xFF1A2238.toInt() else 0xFF161B27.toInt(),
                        if (active) 0xFF6366F1.toInt() else 0x1AFFFFFF,
                        r = 12f,
                    )
                    setPadding(px(14f), px(11f), px(14f), px(11f))
                    isClickable = true
                    isFocusable = true
                    layoutParams = LinearLayout.LayoutParams(
                        LinearLayout.LayoutParams.MATCH_PARENT,
                        LinearLayout.LayoutParams.WRAP_CONTENT,
                    ).apply { if (idx > 0) topMargin = px(7f) }
                    setOnClickListener {
                        AppSettings.saveVioKfDensity(ctx, item.mode)
                        dlg.dismiss()
                        onChanged(true)
                    }
                }
                val tCol = LinearLayout(ctx).apply {
                    orientation = LinearLayout.VERTICAL
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                }
                tCol.addView(TextView(ctx).apply {
                    text = item.title
                    textSize = 13.5f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(if (active) Color.WHITE else 0xFFE2E8F0.toInt())
                })
                tCol.addView(TextView(ctx).apply {
                    text = item.sub
                    textSize = 11.5f
                    setTextColor(0xFF94A3B8.toInt())
                    setPadding(0, px(2f), 0, 0)
                })
                card.addView(tCol)
                if (active) {
                    card.addView(TextView(ctx).apply {
                        text = "✓"
                        textSize = 15f
                        setTypeface(null, Typeface.BOLD)
                        setTextColor(0xFF818CF8.toInt())
                        setPadding(px(8f), 0, 0, 0)
                    })
                }
                col.addView(card)
            }

            // Custom tuner card with 3 live sliders (Distance mm, Rotation deg, Heartbeat ms)
            val customActive = effectiveMode == AppSettings.VioKfDensity.CUSTOM
            var curDistMm = st.vioKfCustomDistMm.coerceIn(AppSettings.MIN_KF_DIST_MM, AppSettings.MAX_KF_DIST_MM)
            var curAngleDeg = st.vioKfCustomAngleDeg.coerceIn(AppSettings.MIN_KF_ANGLE_DEG, AppSettings.MAX_KF_ANGLE_DEG)
            var curHbSec = st.vioKfCustomHeartbeatSec.coerceIn(AppSettings.MIN_KF_HEARTBEAT_SEC, AppSettings.MAX_KF_HEARTBEAT_SEC)

            val customBox = LinearLayout(ctx).apply {
                orientation = LinearLayout.VERTICAL
                background = rounded(
                    if (customActive) 0xFF1A2238.toInt() else 0xFF151A26.toInt(),
                    if (customActive) 0xFF6366F1.toInt() else 0x22FFFFFF,
                    r = 14f,
                )
                setPadding(px(14f), px(12f), px(14f), px(14f))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = px(10f) }
            }
            customBox.addView(TextView(ctx).apply {
                text = if (customActive) "Custom Spacing (Active ✓)" else "Custom Spacing Tuner"
                textSize = 13.5f
                setTypeface(null, Typeface.BOLD)
                setTextColor(if (customActive) 0xFFA5B4FC.toInt() else Color.WHITE)
            })

            fun addSlider(
                label: String,
                maxSteps: Int,
                initStep: Int,
                formatVal: (Int) -> String,
                onStep: (Int) -> Unit,
            ) {
                val rowHdr = LinearLayout(ctx).apply {
                    orientation = LinearLayout.HORIZONTAL
                    setPadding(0, px(8f), 0, px(2f))
                }
                rowHdr.addView(TextView(ctx).apply {
                    text = label
                    textSize = 12f
                    setTextColor(0xFFCBD5E1.toInt())
                    layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
                })
                val valTv = TextView(ctx).apply {
                    text = formatVal(initStep)
                    textSize = 12f
                    setTypeface(null, Typeface.BOLD)
                    setTextColor(0xFF38BDF8.toInt())
                }
                rowHdr.addView(valTv)
                customBox.addView(rowHdr)

                val sb = SeekBar(ctx).apply {
                    max = maxSteps
                    progress = initStep.coerceIn(0, maxSteps)
                    setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                        override fun onProgressChanged(seekBar: SeekBar?, p: Int, fromUser: Boolean) {
                            valTv.text = formatVal(p)
                            onStep(p)
                        }
                        override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                        override fun onStopTrackingTouch(seekBar: SeekBar?) {}
                    })
                }
                customBox.addView(sb)
            }

            // Distance: 2..50 mm (step 1 mm -> 0..48)
            addSlider(
                label = "Distance between KFs",
                maxSteps = 48,
                initStep = (curDistMm - 2f).roundToInt(),
                formatVal = { step -> "${2 + step} mm" },
                onStep = { step -> curDistMm = (2 + step).toFloat() },
            )
            // Angle: 0.5..15.0 deg (step 0.5 deg -> 0..29)
            addSlider(
                label = "Rotation between KFs",
                maxSteps = 29,
                initStep = ((curAngleDeg - 0.5f) * 2f).roundToInt(),
                formatVal = { step -> String.format(Locale.US, "%.1f°", 0.5f + step * 0.5f) },
                onStep = { step -> curAngleDeg = 0.5f + step * 0.5f },
            )
            // Heartbeat: 80..1500 ms (step 20 ms -> 0..71)
            addSlider(
                label = "Slow-sweep heartbeat",
                maxSteps = 71,
                initStep = ((curHbSec * 1000f - 80f) / 20f).roundToInt(),
                formatVal = { step -> "${80 + step * 20} ms" },
                onStep = { step -> curHbSec = (80 + step * 20) / 1000f },
            )

            customBox.addView(TextView(ctx).apply {
                text = "Apply Custom Spacing"
                textSize = 13.5f
                setTypeface(null, Typeface.BOLD)
                setTextColor(Color.WHITE)
                gravity = Gravity.CENTER
                background = rounded(0xFF6366F1.toInt(), r = 10f)
                setPadding(px(14f), px(10f), px(14f), px(10f))
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT,
                ).apply { topMargin = px(10f) }
                setOnClickListener {
                    AppSettings.saveVioKfCustom(
                        ctx = ctx,
                        distMm = curDistMm,
                        angleDeg = curAngleDeg,
                        heartbeatSec = curHbSec,
                        activateCustom = true,
                    )
                    dlg.dismiss()
                    onChanged(true)
                }
            })
            col.addView(customBox)

            outer.addView(scroll)
            dlg.setContentView(outer)
            dlg.show()
            (outer.parent as? View)?.setBackgroundColor(Color.TRANSPARENT)
        }
    }
}
