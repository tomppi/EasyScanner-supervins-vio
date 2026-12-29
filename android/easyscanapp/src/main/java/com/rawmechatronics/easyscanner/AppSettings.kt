package com.rawmechatronics.easyscanner

import android.content.Context
import androidx.preference.PreferenceManager
import org.json.JSONArray
import org.json.JSONObject

/** Everything the Settings screen controls (keys in `res/xml/preferences.xml`). */
data class AppSettings(
    val targetFps: Int,
    /** Target SuperVINS visual-inertial update rate in Hz (`30` default or `60` when camera runs at 60 fps). */
    val vioTargetHz: Int = DEFAULT_VIO_TARGET_HZ,
    val autoResolution: Boolean,
    /** Longest side of the Wide (laser) analysis stream; 0 = the largest the camera offers. */
    val maxLongSide: Int,
    /** Longest side of the Ultrawide / Stereo VIO stream (`960` locks VIO at 960×720 @ 60 Hz; `0` = match Wide up to 1920). */
    val uwMaxLongSide: Int = DEFAULT_UW_MAX_LONG_SIDE,
    /** Omit the Wide camera preview stream during active laser scanning (keeps live laser + 3D box on black). */
    val skipPreviewDuringScan: Boolean = true,
    val cameraId: String,
    val manualFocus: Boolean,
    val focusDiopters: Float,
    val manualExposure: Boolean,
    val exposureUs: Int,
    val iso: Int,
    val exposureComp: Int,
    val uwManualExposure: Boolean = false,
    val uwExposureUs: Int = 8000,
    val uwIso: Int = 800,
    val uwExposureComp: Int = 0,
    val board: Board,
    val laserEnabled: Boolean,
    /** Automatically pause laser stripe searching while the USB laser switch is connected and OFF. */
    val usbLaserAutoPauseSearch: Boolean = true,
    /** Offload laser Pass 1 colour/response search to Vulkan compute GPU when available. */
    val laserGpuAccel: Boolean = true,
    val laserColor: String,
    val laserThresh: Int,
    val laserMinSat: Int,
    val laserWithoutBoard: Boolean,
    val volumeHeightMm: Double,
    val volumeMarginMm: Double,
    val calibViews: Int,
    val planeViews: Int,
    val aruco3: Boolean,
    val roiTracking: Boolean,
    val draw: Draw,
    val photos: Photos,
    /** The four tool modes instead of the guided steps. */
    val expertMode: Boolean,
    /** Record frames, IMU and board poses for offline tracker development. */
    val trackerDebug: Boolean,
    /** [board] as last confirmed in the guided Board step, or null. */
    val boardConfirmed: String?,
    /** Pause laser & keyframe recording automatically outside calibrated focus ± [captureToleranceCm]. */
    val captureRangeEnabled: Boolean,
    val captureToleranceCm: Int,
    /** Drop laser points farther than this distance (cm) to reject background room walls (110 = full range). */
    val laserMaxDepthCm: Int = DEFAULT_LASER_MAX_DEPTH_CM,
    /** Sub-pixel ArUco (DICT_4X4_50) 3D tag constellation tracker settings. */
    val tagTrackerEnabled: Boolean = false,
    val tagTurntableOnly: Boolean = false,
    val tagSizeMm: Double = TagSheetPdf.DEFAULT_TAG_SIZE_MM,
    val tagMaskLaser: Boolean = true,
    /** Experimental simultaneous Wide + Ultrawide logical multi-camera stereo rig (EasyScanner only). */
    val stereoRigEnabled: Boolean = false,
    /** Selected stereo camera pair (`logicalId:primaryId:secondaryId`), or blank for Auto. */
    val stereoRigPair: String = "",
    /**
     * User-configured physical lens-to-lens stereo baseline (mm), or `0.0` to use the read-only
     * Camera2 hardware factory distance (e.g. 14.92 mm on Fold5). Protected read-only everywhere
     * outside Settings — no calibration solver or file may ever mutate this value.
     */
    val stereoBaselineOverrideMm: Double = 0.0,
    val stereoUwVio: Boolean = true,
    val stereoLaserEnabled: Boolean = true,
    val stereoLaserDirect: Boolean = false,
    val stereoSuperVins: Boolean = true,
    /** Single authoritative laser focus mode (replaces conflicting in-memory Live Laser AF / Box AF / Sweep toggles). */
    val focusMode: FocusMode = FocusMode.LIVE_LASER_AF,
    /** Selected workflow inside the unified Calibrate step (Board-Guided vs Board-Free). */
    val calibWorkflow: CalibWorkflow = CalibWorkflow.BOARD_FREE,
    /** Selected Board-Free laser-plane calibration method (12–56 cm Distance Sweep meter vs 3D Object Orbit). */
    val boardFreePlaneMode: BoardFreePlaneMode = BoardFreePlaneMode.DISTANCE_SWEEP,
    /** Multi-depth VCM focus sweep: oscillates lens focus across near..far depths when enabled. */
    val focusSweepEnabled: Boolean = false,
    val focusSweepNearCm: Int = DEFAULT_SWEEP_NEAR_CM,
    val focusSweepFarCm: Int = DEFAULT_SWEEP_FAR_CM,
    val focusSweepSpeedDps: Float = DEFAULT_SWEEP_SPEED_DPS,
    /** When true, autofocus targets the 3D Scan Box itself instead of the live laser line. */
    val boxAutofocusEnabled: Boolean = false,
    /** When true, pauses Wide cam1 in Stereo SuperVINS while laser hits inside the 3D Scan Box (false = keep Stereo VIO ON). */
    val pauseWideVioInBox: Boolean = DEFAULT_PAUSE_WIDE_VIO_IN_BOX,
    /** Optional offline 6-DoF ICP laser loop closer (off by default — SuperVINS + LighterGlue already close loops without sliding planar walls). */
    val laserLoopClosure: Boolean = DEFAULT_LASER_LOOP_CLOSURE,
    /** Full-resolution (960x720) QNN CNN laser stripe refiner run after capture stops (Off or Post-Processing only). */
    val laserCnnPostProcess: Boolean = true,
    /** Universal VIO LightGlue Virtual-Anchor Loop Closure (5 cm keyframes + 4-DoF pose graph across all modes). */
    val vioLoopClosure: Boolean = true,
    /** Multiplier on calibrated SuperVINS ACC_N (higher = softer accel trust so stereo/laser dominate). */
    val vioAccNoiseScale: Float = DEFAULT_VIO_ACC_NOISE_SCALE,
    /** Multiplier on calibrated SuperVINS GYR_N (higher = softer gyro trust; 1.0 keeps calibrated MEMS gyro tight). */
    val vioGyrNoiseScale: Float = DEFAULT_VIO_GYR_NOISE_SCALE,
    /** How tightly SuperVINS Ceres trusts triangulated laser depth factors. */
    val vioLaserDepthTrust: LaserDepthTrust = LaserDepthTrust.TIGHT,
    /** OpenCV PyrLK maxLevel (1..4 => 2..5 pyramid levels) for 960x720 stereo matching. */
    val vioStereoLkLevels: Int = DEFAULT_VIO_STEREO_LK_LEVELS,
    /** Center crop fraction (0.50..1.0) applied to Ultrawide before RaCo detection (maps back to full 640x480). */
    val vioUwFovCrop: Float = DEFAULT_VIO_UW_FOV_CROP,
    /** Max perpendicular epipolar error (px at 960x720) for accepting paired stereo PyrLK observations. */
    val vioStereoEpiPx: Float = DEFAULT_VIO_STEREO_EPI_PX,
    /** Target Screened Poisson STL voxel size in mm (`0f` = Auto scaled to Wide resolution). */
    val laserStlVoxelMm: Float = DEFAULT_LASER_STL_VOXEL_MM,
    /** Allow single-tapping the camera preview to place or move the 3D Scan Box (off by default). */
    val tapToPlaceBox: Boolean = false,
    /** Percentage (30..95) of VIO keypoints reserved inside the adjustable tracking box. */
    val trackRoiQuotaPct: Int = DEFAULT_TRACK_ROI_QUOTA_PCT,
    /** Session-only 3-DoF laser plane refinement after 6-DoF Global BA converges cleanly (never modifies saved calibration). */
    val postBaPlaneRefine: Boolean = DEFAULT_POST_BA_PLANE_REFINE,
    /** When true, exposes extra top-bar pro pills & expanded multi-line HUD (compact FPS/LC/thermal bar always stays visible). */
    val proHudEnabled: Boolean = false,
    /** User-adjustable VIO keyframe capture density (unlimited KFs — zero upper cap across 20+ min scans). */
    val vioKfDensity: VioKfDensity = VioKfDensity.AUTO_LASER,
    val vioKfCustomDistMm: Float = DEFAULT_KF_CUSTOM_DIST_MM,
    val vioKfCustomAngleDeg: Float = DEFAULT_KF_CUSTOM_ANGLE_DEG,
    val vioKfCustomHeartbeatSec: Float = DEFAULT_KF_CUSTOM_HEARTBEAT_SEC,
    /** LAN/Tailscale URL of the PC CUDA reconstruction worker (e.g. http://192.168.3.18:8785). */
    val pcWorkerUrl: String = DEFAULT_PC_WORKER_URL,
    /** Automatically upload & process scans on the PC GPU worker when Finish is tapped. */
    val pcWorkerAutoSend: Boolean = true,
    /** Optional Wake-on-LAN HTTP relay URL (e.g. Raspberry Pi http://192.168.3.214:8786/wake). */
    val pcWorkerWolUrl: String = "",
    /** Optional direct LAN Wake-on-LAN MAC address (e.g. b4:2e:99:f2:6a:35). */
    val pcWorkerWolMac: String = "",
) {
    enum class VioKfDensity(
        val prefValue: String,
        val label: String,
        val shortPill: String,
        val distMm: Float,
        val angleDeg: Float,
        val heartbeatSec: Float,
    ) {
        AUTO_LASER("auto_laser", "Auto (Tight when Laser ON)", "Auto", 25.0f, 7.0f, 0.80f),
        NORMAL("normal", "Normal (25 mm / 7.0°)", "25mm", 25.0f, 7.0f, 0.80f),
        TIGHT("tight", "Tight (10 mm / 2.5°)", "Tight", 10.0f, 2.5f, 0.25f),
        SUPER_TIGHT("super_tight", "Super Tight (4 mm / 1.0°)", "Super", 4.0f, 1.0f, 0.10f),
        CUSTOM("custom", "Custom", "Custom", DEFAULT_KF_CUSTOM_DIST_MM, DEFAULT_KF_CUSTOM_ANGLE_DEG, DEFAULT_KF_CUSTOM_HEARTBEAT_SEC);

        companion object {
            fun fromPref(v: String?): VioKfDensity =
                entries.firstOrNull { it.prefValue == v } ?: AUTO_LASER
        }
    }

    data class KfSpacingSpec(
        val distMm: Float,
        val angleDeg: Float,
        val heartbeatSec: Float,
        val activeLabel: String,
        val pillText: String,
        val isSuperTight: Boolean,
        val isLaserTightened: Boolean,
    )

    /**
     * Resolves the live keyframe spacing (`distMm`, `angleDeg`, `heartbeatSec`) and HUD pill state
     * from user settings, live laser switch/detection state, and the on-screen Super-Tight button.
     */
    fun resolveActiveKfSpacing(
        laserActive: Boolean,
        superTightOverride: Boolean = false,
    ): KfSpacingSpec {
        if (superTightOverride || vioKfDensity == VioKfDensity.SUPER_TIGHT) {
            return KfSpacingSpec(
                distMm = VioKfDensity.SUPER_TIGHT.distMm,
                angleDeg = VioKfDensity.SUPER_TIGHT.angleDeg,
                heartbeatSec = VioKfDensity.SUPER_TIGHT.heartbeatSec,
                activeLabel = "Super Tight (4 mm / 1.0° / 100 ms)",
                pillText = "🎯 KF: Super",
                isSuperTight = true,
                isLaserTightened = false,
            )
        }
        return when (vioKfDensity) {
            VioKfDensity.AUTO_LASER -> if (laserActive) {
                KfSpacingSpec(
                    distMm = VioKfDensity.TIGHT.distMm,
                    angleDeg = VioKfDensity.TIGHT.angleDeg,
                    heartbeatSec = VioKfDensity.TIGHT.heartbeatSec,
                    activeLabel = "Auto · Laser Tight (10 mm / 2.5° / 250 ms)",
                    pillText = "⚡ KF: Tight",
                    isSuperTight = false,
                    isLaserTightened = true,
                )
            } else {
                KfSpacingSpec(
                    distMm = VioKfDensity.NORMAL.distMm,
                    angleDeg = VioKfDensity.NORMAL.angleDeg,
                    heartbeatSec = VioKfDensity.NORMAL.heartbeatSec,
                    activeLabel = "Auto · Idle (25 mm / 7.0° / 800 ms)",
                    pillText = "KF: Auto",
                    isSuperTight = false,
                    isLaserTightened = false,
                )
            }
            VioKfDensity.TIGHT -> KfSpacingSpec(
                distMm = VioKfDensity.TIGHT.distMm,
                angleDeg = VioKfDensity.TIGHT.angleDeg,
                heartbeatSec = VioKfDensity.TIGHT.heartbeatSec,
                activeLabel = "Tight (10 mm / 2.5° / 250 ms)",
                pillText = "KF: Tight",
                isSuperTight = false,
                isLaserTightened = false,
            )
            VioKfDensity.NORMAL -> KfSpacingSpec(
                distMm = VioKfDensity.NORMAL.distMm,
                angleDeg = VioKfDensity.NORMAL.angleDeg,
                heartbeatSec = VioKfDensity.NORMAL.heartbeatSec,
                activeLabel = "Normal (25 mm / 7.0° / 800 ms)",
                pillText = "KF: 25mm",
                isSuperTight = false,
                isLaserTightened = false,
            )
            VioKfDensity.SUPER_TIGHT -> error("handled above")
            VioKfDensity.CUSTOM -> {
                val d = (if (vioKfCustomDistMm.isFinite()) vioKfCustomDistMm else DEFAULT_KF_CUSTOM_DIST_MM)
                    .coerceIn(MIN_KF_DIST_MM, MAX_KF_DIST_MM)
                val a = (if (vioKfCustomAngleDeg.isFinite()) vioKfCustomAngleDeg else DEFAULT_KF_CUSTOM_ANGLE_DEG)
                    .coerceIn(MIN_KF_ANGLE_DEG, MAX_KF_ANGLE_DEG)
                val hb = (if (vioKfCustomHeartbeatSec.isFinite()) vioKfCustomHeartbeatSec else DEFAULT_KF_CUSTOM_HEARTBEAT_SEC)
                    .coerceIn(MIN_KF_HEARTBEAT_SEC, MAX_KF_HEARTBEAT_SEC)
                KfSpacingSpec(
                    distMm = d,
                    angleDeg = a,
                    heartbeatSec = hb,
                    activeLabel = String.format(java.util.Locale.US, "Custom (%.0f mm / %.1f° / %.0f ms)", d, a, hb * 1000f),
                    pillText = String.format(java.util.Locale.US, "KF: %.0fmm", d),
                    isSuperTight = d <= 5.0f && a <= 1.2f,
                    isLaserTightened = false,
                )
            }
        }
    }
    /** Resolves target STL mesh cell size (mm) for the active Wide capture resolution. */
    fun resolvedLaserStlVoxelMm(wideLongSidePx: Int): Float {
        if (laserStlVoxelMm > 0f && laserStlVoxelMm.isFinite()) {
            return laserStlVoxelMm.coerceIn(0.15f, 4.0f)
        }
        return when {
            wideLongSidePx >= 3000 -> 0.4f
            wideLongSidePx >= 1600 -> 0.5f
            else -> 0.8f
        }
    }
    enum class LaserDepthTrust(
        val prefValue: String,
        val enabled: Boolean,
        val sigmaMinMm: Float,
        val sigmaRel: Float,
        val hostRel: Float,
        val cauchyDelta: Float,
    ) {
        OFF("off", false, 18.0f, 0.050f, 0.060f, 0.75f),
        CONSERVATIVE("conservative", true, 18.0f, 0.050f, 0.060f, 0.75f),
        TIGHT("tight", true, 5.0f, 0.018f, 0.022f, 1.25f),
        VERY_TIGHT("very_tight", true, 3.0f, 0.010f, 0.014f, 1.25f);

        companion object {
            fun fromPref(v: String?): LaserDepthTrust =
                entries.firstOrNull { it.prefValue == v } ?: TIGHT
        }
    }
    val tagMode: TagTracker.Mode
        get() = when {
            !tagTrackerEnabled -> TagTracker.Mode.OFF
            tagTurntableOnly -> TagTracker.Mode.TAGS_ONLY
            else -> TagTracker.Mode.VIO_PLUS_TAGS
        }

    enum class FocusMode(val prefValue: String, val label: String) {
        LOCKED("locked", "Locked"),
        LIVE_LASER_AF("laser_af", "Laser AF"),
        BOX_AF("box_af", "Box AF"),
        FOCUS_SWEEP("sweep", "Sweep");

        companion object {
            fun fromPref(
                pref: String?,
                manualFocus: Boolean,
                boxAf: Boolean,
                focusSweep: Boolean,
            ): FocusMode = when (pref) {
                LOCKED.prefValue -> LOCKED
                LIVE_LASER_AF.prefValue -> LIVE_LASER_AF
                BOX_AF.prefValue -> BOX_AF
                FOCUS_SWEEP.prefValue -> FOCUS_SWEEP
                else -> when {
                    boxAf -> BOX_AF
                    focusSweep -> FOCUS_SWEEP
                    else -> LIVE_LASER_AF
                }
            }
        }
    }

    enum class CalibWorkflow(val prefValue: String, val label: String) {
        BOARD_GUIDED("board", "Board-Guided"),
        BOARD_FREE("board_free", "Board-Free");

        companion object {
            fun fromPref(pref: String?, stereoRigEnabled: Boolean): CalibWorkflow = when (pref) {
                BOARD_GUIDED.prefValue -> BOARD_GUIDED
                BOARD_FREE.prefValue -> BOARD_FREE
                else -> if (stereoRigEnabled) BOARD_FREE else BOARD_GUIDED
            }
        }
    }

    enum class BoardFreePlaneMode(val prefValue: String, val label: String) {
        DISTANCE_SWEEP("distance_sweep", "12–56cm Sweep"),
        VIO_ORBIT("vio_orbit", "3D Orbit");

        companion object {
            fun fromPref(pref: String?): BoardFreePlaneMode = when (pref) {
                VIO_ORBIT.prefValue -> VIO_ORBIT
                DISTANCE_SWEEP.prefValue -> DISTANCE_SWEEP
                else -> DISTANCE_SWEEP
            }
        }
    }
    data class Board(val squaresX: Int, val squaresY: Int, val squareMm: Double, val markerMm: Double, val dict: Int) {
        /** Identifies the board, so changing any number un-confirms it. */
        val key get() = "${squaresX}x$squaresY/$squareMm/$markerMm/$dict"
    }

    /** A printable board from `charuco/boards/boards.json`. */
    data class BoardPreset(val paper: String, val board: Board) {
        val label get() = "$paper · ${board.squaresX}×${board.squaresY} · ${board.squareMm.fmt()} mm"
    }
    data class Draw(val grid: Boolean, val axes: Boolean, val corners: Boolean, val volume: Boolean, val cloud: Boolean)

    /** Photo keyframes: [trigger] is "both", "interval" or "motion". */
    data class Photos(
        val trigger: String,
        val intervalS: Double,
        val moveMm: Double,
        val turnDeg: Double,
        val maxSpeedMmS: Double,
        val maxTurnDegS: Double,
        /** Take photo keyframes during every scan. */
        val withScan: Boolean,
    )

    /** The core's `Config` JSON (`core/algo/src/config.rs`). */
    fun nativeConfig(camera: CameraInfo?): String = JSONObject().apply {
        put("board", JSONObject().apply {
            put("squares_x", board.squaresX)
            put("squares_y", board.squaresY)
            put("square_mm", board.squareMm)
            put("marker_mm", board.markerMm)
            put("dict", board.dict)
        })
        put("laser", JSONObject().apply {
            put("enabled", laserEnabled)
            put("color", laserColor)
            put("thresh", laserThresh)
            put("min_sat", laserMinSat)
            put("without_board", laserWithoutBoard)
            put("gpu", laserGpuAccel)
        })
        put("volume", JSONObject().apply {
            put("height_mm", volumeHeightMm)
            put("margin_mm", volumeMarginMm)
        })
        put("detector", JSONObject().apply {
            put("aruco3", aruco3)
            put("roi_tracking", roiTracking)
        })
        put("draw", JSONObject().apply {
            put("grid", draw.grid)
            put("axes", draw.axes)
            put("corners", draw.corners)
            put("volume", draw.volume)
            put("cloud", draw.cloud)
        })
        put("camera", JSONObject().apply {
            put("id", camera?.id ?: cameraId)
            camera?.guess?.let { g ->
                put("guess", JSONObject().apply {
                    put("fx", g.fx); put("fy", g.fy); put("cx", g.cx); put("cy", g.cy)
                    put("dist", JSONArray(g.dist.toList()))
                    put("width", g.width); put("height", g.height)
                })
            }
            if (manualFocus && camera?.manualFocus == true) put("focus_diopters", focusDiopters.toDouble())
        })
        put("keyframes", JSONObject().apply {
            // a trigger that is not selected is sent as 0 = off
            val interval = photos.trigger != "motion"
            val motion = photos.trigger != "interval"
            put("interval_s", if (interval) photos.intervalS else 0.0)
            put("move_mm", if (motion) photos.moveMm else 0.0)
            put("turn_deg", if (motion) photos.turnDeg else 0.0)
            put("max_speed_mm_s", photos.maxSpeedMmS)
            put("max_turn_deg_s", photos.maxTurnDegS)
        })
        put("calib_views", calibViews)
        put("plane_views", planeViews)
    }.toString()

    companion object {
        fun load(ctx: Context): AppSettings {
            val p = PreferenceManager.getDefaultSharedPreferences(ctx)
            // Upgrade laser defaults to sensitive values (20 / 60): the full-frame perpendicular
            // narrow-ridge filter rejects room false positives without restricting laser position.
            if (!p.getBoolean("laser_filter_v3_migrated", false)) {
                val ed = p.edit().putBoolean("laser_filter_v3_migrated", true)
                val curT = p.getInt("laser_thresh", DEFAULT_LASER_THRESH)
                val curS = p.getInt("laser_min_sat", DEFAULT_LASER_MIN_SAT)
                if (!p.contains("laser_thresh") || curT == 12 || curT == 45) {
                    ed.putInt("laser_thresh", DEFAULT_LASER_THRESH)
                }
                if (!p.contains("laser_min_sat") || curS == 40 || curS == 110) {
                    ed.putInt("laser_min_sat", DEFAULT_LASER_MIN_SAT)
                }
                ed.apply()
            }
            // Prefer calibrated laser_plane.json when valid (0.8 mm RMS, zero Wide OIS stereo bias),
            // falling back automatically to stereo AutoLaserPlane when uncalibrated or mounted differently.
            if (!p.getBoolean("prefer_calib_plane_v2_migrated", false)) {
                p.edit()
                    .putBoolean("prefer_calib_plane_v2_migrated", true)
                    .putBoolean("stereo_laser_direct", false)
                    .apply()
            }
            // Disable blind 1D-stripe ICP loop closure by default: SuperVINS + LighterGlue already
            // close loops cleanly, whereas running strip ICP on top slides flat walls 15–34 mm.
            if (!p.getBoolean("disable_laser_icp_loop_v1_migrated", false)) {
                p.edit()
                    .putBoolean("disable_laser_icp_loop_v1_migrated", true)
                    .putBoolean("laser_loop_closure", false)
                    .apply()
            }
            // Keep full Wide + Ultrawide Stereo VIO active inside the 3D Scan Box by default so
            // stereo triangulation is never dropped mid-scan (user can still re-enable in Settings).
            if (!p.getBoolean("keep_stereo_vio_in_box_v1_migrated", false)) {
                p.edit()
                    .putBoolean("keep_stereo_vio_in_box_v1_migrated", true)
                    .putBoolean("pause_wide_vio_in_box", DEFAULT_PAUSE_WIDE_VIO_IN_BOX)
                    .apply()
            }
            // Default to Live Laser AF on upgrade from builds where Lock Focus was the primary
            // Calibrate CTA or where legacy manual_focus / Unlock AF left the lens stuck in LOCKED.
            if (!p.getBoolean("default_live_laser_af_v1_migrated", false)) {
                val ed = p.edit().putBoolean("default_live_laser_af_v1_migrated", true)
                val savedMode = p.getString("laser_focus_mode", null)
                val explicitOther = p.getBoolean("box_autofocus_enabled", false) ||
                    p.getBoolean("focus_sweep_enabled", false)
                if ((savedMode == null && !explicitOther) || savedMode == FocusMode.LOCKED.prefValue) {
                    ed.putString("laser_focus_mode", FocusMode.LIVE_LASER_AF.prefValue)
                    ed.putBoolean("manual_focus", false)
                }
                ed.apply()
            }
            // Decouple Wide laser resolution (1920x1440) from Ultrawide/VIO (locked at 960x720 @ 60 Hz):
            // one-time upgrade for users who lowered Capture Resolution to 960 solely to keep VIO fast.
            if (!p.getBoolean("wide_1920_decoupled_v1_migrated", false)) {
                val ed = p.edit().putBoolean("wide_1920_decoupled_v1_migrated", true)
                if (!p.contains("uw_max_long_side")) {
                    ed.putString("uw_max_long_side", DEFAULT_UW_MAX_LONG_SIDE.toString())
                }
                if (p.getString("max_long_side", null) == "960") {
                    ed.putString("max_long_side", "1920")
                }
                ed.apply()
            }
            fun str(k: String, d: String) = p.getString(k, d) ?: d
            fun int(k: String, d: Int) = str(k, d.toString()).trim().toIntOrNull() ?: d
            fun dbl(k: String, d: Double) = str(k, d.toString()).trim().replace(',', '.').toDoubleOrNull() ?: d
            val manualFocusVal = p.getBoolean("manual_focus", false)
            val stereoRigVal = p.getBoolean("stereo_rig_enabled", false)
            val boxAfVal = p.getBoolean("box_autofocus_enabled", false)
            val focusSweepVal = p.getBoolean("focus_sweep_enabled", false)
            val resolvedFocusMode = FocusMode.fromPref(
                p.getString("laser_focus_mode", null),
                manualFocus = manualFocusVal,
                boxAf = boxAfVal,
                focusSweep = focusSweepVal,
            )
            val resolvedCalibWorkflow = CalibWorkflow.fromPref(
                p.getString("calib_workflow", null),
                stereoRigEnabled = stereoRigVal,
            )
            return AppSettings(
                targetFps = int("target_fps", 30).coerceIn(5, 120),
                vioTargetHz = normalizeVioTargetHz(int("vio_target_hz", DEFAULT_VIO_TARGET_HZ)),
                autoResolution = p.getBoolean("auto_resolution", true),
                maxLongSide = int("max_long_side", 1920),
                uwMaxLongSide = int("uw_max_long_side", DEFAULT_UW_MAX_LONG_SIDE),
                skipPreviewDuringScan = p.getBoolean("skip_preview_during_scan", true),
                cameraId = str("camera_id", ""),
                manualFocus = manualFocusVal,
                focusDiopters = p.getInt("focus_tenths", 30) / 10f,
                manualExposure = p.getBoolean("manual_exposure", false),
                exposureUs = p.getInt("exposure_us", 8000),
                iso = p.getInt("iso", 400),
                exposureComp = p.getInt("exposure_comp", 0),
                uwManualExposure = p.getBoolean("uw_manual_exposure", false),
                uwExposureUs = p.getInt("uw_exposure_us", 8000),
                uwIso = p.getInt("uw_iso", 800),
                uwExposureComp = p.getInt("uw_exposure_comp", 0),
                board = Board(
                    squaresX = int("board_squares_x", 8),
                    squaresY = int("board_squares_y", 8),
                    squareMm = dbl("board_square_mm", 45.0),
                    markerMm = dbl("board_marker_mm", 33.3),
                    dict = int("board_dict", 5),
                ),
                laserEnabled = p.getBoolean("laser_enabled", true),
                usbLaserAutoPauseSearch = p.getBoolean("usb_laser_auto_pause_search", true),
                laserGpuAccel = p.getBoolean("laser_gpu_accel", true),
                laserColor = str("laser_color", "red"),
                laserThresh = p.getInt("laser_thresh", DEFAULT_LASER_THRESH),
                laserMinSat = p.getInt("laser_min_sat", DEFAULT_LASER_MIN_SAT),
                laserWithoutBoard = p.getBoolean("laser_without_board", true),
                volumeHeightMm = dbl("volume_height_mm", 0.0),
                volumeMarginMm = dbl("volume_margin_mm", 20.0),
                calibViews = p.getInt("calib_views", 64),
                planeViews = p.getInt("plane_views", 10),
                aruco3 = p.getBoolean("aruco3", false),
                roiTracking = p.getBoolean("roi_tracking", true),
                draw = Draw(
                    grid = p.getBoolean("draw_grid", true),
                    axes = p.getBoolean("draw_axes", true),
                    corners = p.getBoolean("draw_corners", true),
                    volume = p.getBoolean("draw_volume", true),
                    cloud = p.getBoolean("draw_cloud", true),
                ),
                photos = Photos(
                    trigger = str("photo_trigger", "both"),
                    intervalS = dbl("photo_interval_s", 5.0),
                    moveMm = dbl("photo_move_mm", 50.0),
                    turnDeg = dbl("photo_turn_deg", 10.0),
                    maxSpeedMmS = dbl("photo_max_speed", 40.0),
                    maxTurnDegS = dbl("photo_max_turn", 8.0),
                    withScan = p.getBoolean("photos_with_scan", true),
                ),
                expertMode = p.getBoolean("expert_mode", false),
                trackerDebug = p.getBoolean("tracker_debug", false),
                boardConfirmed = p.getString("board_confirmed", null),
                captureRangeEnabled = p.getBoolean("capture_range_enabled", true),
                captureToleranceCm = p.getInt("capture_tolerance_cm", 12).coerceIn(4, 40),
                laserMaxDepthCm = p.getInt("laser_max_depth_cm", DEFAULT_LASER_MAX_DEPTH_CM).coerceIn(25, 110),
                tagTrackerEnabled = p.getBoolean("tag_tracker_enabled", false),
                tagTurntableOnly = p.getBoolean("tag_turntable_only", false),
                tagSizeMm = dbl("tag_size_mm", TagSheetPdf.DEFAULT_TAG_SIZE_MM).coerceIn(4.0, 200.0),
                tagMaskLaser = p.getBoolean("tag_mask_laser", true),
                stereoRigEnabled = p.getBoolean("stereo_rig_enabled", false),
                stereoRigPair = str("stereo_rig_pair", ""),
                stereoBaselineOverrideMm = run {
                    val v = dbl("stereo_baseline_override_mm", 0.0)
                    if (v.isFinite() && v in MIN_USER_STEREO_BASELINE_MM..MAX_USER_STEREO_BASELINE_MM) v else 0.0
                },
                stereoUwVio = p.getBoolean("stereo_uw_vio", true),
                stereoLaserEnabled = p.getBoolean("stereo_laser_enabled", true),
                stereoLaserDirect = p.getBoolean("stereo_laser_direct", false),
                stereoSuperVins = p.getBoolean("stereo_supervins", true),
                focusMode = resolvedFocusMode,
                calibWorkflow = resolvedCalibWorkflow,
                boardFreePlaneMode = BoardFreePlaneMode.fromPref(p.getString("board_free_plane_mode", null)),
                focusSweepEnabled = resolvedFocusMode == FocusMode.FOCUS_SWEEP,
                focusSweepNearCm = p.getInt("focus_sweep_near_cm", DEFAULT_SWEEP_NEAR_CM).coerceIn(10, 80),
                focusSweepFarCm = p.getInt("focus_sweep_far_cm", DEFAULT_SWEEP_FAR_CM).coerceIn(15, 150),
                focusSweepSpeedDps = (p.getInt("focus_sweep_speed_tenths", (DEFAULT_SWEEP_SPEED_DPS * 10).toInt()) / 10f)
                    .coerceIn(0.5f, 12.0f),
                boxAutofocusEnabled = resolvedFocusMode == FocusMode.BOX_AF,
                pauseWideVioInBox = p.getBoolean("pause_wide_vio_in_box", DEFAULT_PAUSE_WIDE_VIO_IN_BOX),
                laserLoopClosure = p.getBoolean("laser_loop_closure", false),
                laserCnnPostProcess = p.getBoolean("laser_cnn_post_process", true),
                vioLoopClosure = p.getBoolean("vio_loop_closure", true),
                vioAccNoiseScale = run {
                    val raw = p.getString("vio_acc_noise_scale", null)
                    val parsed = if (raw == ImuTrustCalibration.PREF_CALIBRATED_VALUE) {
                        ImuTrustCalibration.load(ctx.filesDir)?.accScale ?: DEFAULT_VIO_ACC_NOISE_SCALE
                    } else {
                        raw?.toFloatOrNull() ?: DEFAULT_VIO_ACC_NOISE_SCALE
                    }
                    parsed.coerceIn(0.8f, 16.0f)
                },
                vioGyrNoiseScale = (p.getString("vio_gyr_noise_scale", null)?.toFloatOrNull()
                    ?: DEFAULT_VIO_GYR_NOISE_SCALE).coerceIn(0.4f, 6.0f),
                vioLaserDepthTrust = LaserDepthTrust.fromPref(p.getString("vio_laser_depth_trust", null)),
                vioStereoLkLevels = (p.getString("vio_stereo_lk_levels", null)?.toIntOrNull()
                    ?: DEFAULT_VIO_STEREO_LK_LEVELS).coerceIn(1, 4),
                vioUwFovCrop = (p.getString("vio_uw_fov_crop", null)?.toFloatOrNull()
                    ?: DEFAULT_VIO_UW_FOV_CROP).coerceIn(0.50f, 1.0f),
                vioStereoEpiPx = (p.getString("vio_stereo_epi_px", null)?.toFloatOrNull()
                    ?: DEFAULT_VIO_STEREO_EPI_PX).coerceIn(1.0f, 8.0f),
                laserStlVoxelMm = run {
                    val raw = p.getString("laser_stl_voxel_mm", "auto")?.trim() ?: "auto"
                    if (raw.equals("auto", ignoreCase = true)) {
                        DEFAULT_LASER_STL_VOXEL_MM
                    } else {
                        (raw.toFloatOrNull() ?: DEFAULT_LASER_STL_VOXEL_MM).coerceIn(0.15f, 4.0f)
                    }
                },
                tapToPlaceBox = p.getBoolean("tap_to_place_box", false),
                trackRoiQuotaPct = p.getInt("track_roi_quota_pct", DEFAULT_TRACK_ROI_QUOTA_PCT).coerceIn(30, 95),
                postBaPlaneRefine = p.getBoolean("post_ba_plane_refine", DEFAULT_POST_BA_PLANE_REFINE),
                proHudEnabled = p.getBoolean("pro_hud_enabled", false),
                vioKfDensity = VioKfDensity.fromPref(p.getString("vio_kf_density", null)),
                vioKfCustomDistMm = (p.getFloat("vio_kf_custom_dist_mm", DEFAULT_KF_CUSTOM_DIST_MM))
                    .let { if (it.isFinite()) it else DEFAULT_KF_CUSTOM_DIST_MM }
                    .coerceIn(MIN_KF_DIST_MM, MAX_KF_DIST_MM),
                vioKfCustomAngleDeg = (p.getFloat("vio_kf_custom_angle_deg", DEFAULT_KF_CUSTOM_ANGLE_DEG))
                    .let { if (it.isFinite()) it else DEFAULT_KF_CUSTOM_ANGLE_DEG }
                    .coerceIn(MIN_KF_ANGLE_DEG, MAX_KF_ANGLE_DEG),
                vioKfCustomHeartbeatSec = (p.getFloat("vio_kf_custom_hb_sec", DEFAULT_KF_CUSTOM_HEARTBEAT_SEC))
                    .let { if (it.isFinite()) it else DEFAULT_KF_CUSTOM_HEARTBEAT_SEC }
                    .coerceIn(MIN_KF_HEARTBEAT_SEC, MAX_KF_HEARTBEAT_SEC),
                pcWorkerUrl = str("pc_worker_url", DEFAULT_PC_WORKER_URL).trim().ifEmpty { DEFAULT_PC_WORKER_URL },
                pcWorkerAutoSend = p.getBoolean("pc_worker_auto_send", true),
                pcWorkerWolUrl = str("pc_worker_wol_url", "").trim(),
                pcWorkerWolMac = str("pc_worker_wol_mac", "").trim(),
            )
        }

        const val DEFAULT_UW_MAX_LONG_SIDE = 960
        const val DEFAULT_PC_WORKER_URL = "http://192.168.3.18:8785, http://100.67.93.61:8785"

        fun savePcWorkerUrl(ctx: Context, url: String) {
            val cleaned = url.trim().ifEmpty { DEFAULT_PC_WORKER_URL }
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("pc_worker_url", cleaned)
                .apply()
        }

        fun savePcWorkerAutoSend(ctx: Context, enabled: Boolean) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("pc_worker_auto_send", enabled)
                .apply()
        }

        fun savePcWorkerWol(ctx: Context, wolUrl: String, wolMac: String) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("pc_worker_wol_url", wolUrl.trim())
                .putString("pc_worker_wol_mac", wolMac.trim())
                .apply()
        }

        const val MIN_KF_DIST_MM = 2.0f
        const val MAX_KF_DIST_MM = 50.0f
        const val MIN_KF_ANGLE_DEG = 0.5f
        const val MAX_KF_ANGLE_DEG = 15.0f
        const val MIN_KF_HEARTBEAT_SEC = 0.08f
        const val MAX_KF_HEARTBEAT_SEC = 2.00f
        const val DEFAULT_KF_CUSTOM_DIST_MM = 8.0f
        const val DEFAULT_KF_CUSTOM_ANGLE_DEG = 2.0f
        const val DEFAULT_KF_CUSTOM_HEARTBEAT_SEC = 0.20f

        fun saveVioKfDensity(ctx: Context, density: VioKfDensity) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("vio_kf_density", density.prefValue)
                .apply()
        }

        fun saveVioKfCustom(
            ctx: Context,
            distMm: Float,
            angleDeg: Float,
            heartbeatSec: Float,
            activateCustom: Boolean = true,
        ) {
            val ed = PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putFloat("vio_kf_custom_dist_mm", distMm.coerceIn(MIN_KF_DIST_MM, MAX_KF_DIST_MM))
                .putFloat("vio_kf_custom_angle_deg", angleDeg.coerceIn(MIN_KF_ANGLE_DEG, MAX_KF_ANGLE_DEG))
                .putFloat("vio_kf_custom_hb_sec", heartbeatSec.coerceIn(MIN_KF_HEARTBEAT_SEC, MAX_KF_HEARTBEAT_SEC))
            if (activateCustom) {
                ed.putString("vio_kf_density", VioKfDensity.CUSTOM.prefValue)
            }
            ed.apply()
        }

        const val DEFAULT_LASER_STL_VOXEL_MM = 0f
        const val DEFAULT_TRACK_ROI_QUOTA_PCT = 70
        const val DEFAULT_POST_BA_PLANE_REFINE = true
        const val MIN_USER_STEREO_BASELINE_MM = 3.0
        const val MAX_USER_STEREO_BASELINE_MM = 250.0

        /**
         * Single protected read-only resolver for the physical Wide↔Ultrawide stereo lens baseline
         * (metres). Returns the user's explicit override in Settings when set, otherwise the device's
         * fixed Camera2 factory lens gap (`LENS_POSE_TRANSLATION`, e.g. 14.92 mm on Fold5).
         * No calibration file, solver, or runtime routine is ever allowed to mutate this value.
         */
        fun resolveProtectedStereoBaselineMeters(
            userOverrideMm: Double,
            factoryBaselineMeters: Double,
        ): Double {
            if (userOverrideMm.isFinite() &&
                userOverrideMm in MIN_USER_STEREO_BASELINE_MM..MAX_USER_STEREO_BASELINE_MM
            ) {
                return userOverrideMm * 0.001
            }
            return if (factoryBaselineMeters.isFinite() && factoryBaselineMeters >= 0.003) {
                factoryBaselineMeters
            } else {
                0.0
            }
        }

        /**
         * Saves or clears (`null` / `<= 0.0`) the user's protected stereo lens baseline override (mm).
         * Must ONLY be called from explicit user input in Settings UI.
         */
        fun saveStereoBaselineOverrideMm(ctx: Context, overrideMm: Double?) {
            val ed = PreferenceManager.getDefaultSharedPreferences(ctx).edit()
            if (overrideMm == null || !overrideMm.isFinite() || overrideMm <= 0.0) {
                ed.remove("stereo_baseline_override_mm")
            } else {
                val clamped = overrideMm.coerceIn(MIN_USER_STEREO_BASELINE_MM, MAX_USER_STEREO_BASELINE_MM)
                ed.putString("stereo_baseline_override_mm", String.format(java.util.Locale.US, "%.2f", clamped))
            }
            ed.apply()
        }

        const val DEFAULT_LASER_THRESH = 20
        const val DEFAULT_LASER_MIN_SAT = 60
        const val DEFAULT_LASER_MAX_DEPTH_CM = 55
        const val DEFAULT_LASER_LOOP_CLOSURE = false
        const val DEFAULT_PAUSE_WIDE_VIO_IN_BOX = false
        const val DEFAULT_SWEEP_NEAR_CM = 12
        const val DEFAULT_SWEEP_FAR_CM = 60
        const val DEFAULT_SWEEP_SPEED_DPS = 3.0f
        const val DEFAULT_VIO_TARGET_HZ = 30
        const val DEFAULT_VIO_ACC_NOISE_SCALE = 3.0f

        fun normalizeVioTargetHz(hz: Int): Int = if (hz >= 45) 60 else 30
        const val DEFAULT_VIO_GYR_NOISE_SCALE = 1.0f
        const val DEFAULT_VIO_STEREO_LK_LEVELS = 2
        const val DEFAULT_VIO_UW_FOV_CROP = 1.0f
        const val DEFAULT_VIO_STEREO_EPI_PX = 3.0f

        fun saveCalibViews(ctx: Context, views: Int) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putInt("calib_views", views.coerceIn(12, 128))
                .apply()
        }

        fun saveCaptureRange(
            ctx: Context,
            enabled: Boolean,
            toleranceCm: Int,
            laserMaxDepthCm: Int? = null,
        ) {
            val ed = PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("capture_range_enabled", enabled)
                .putInt("capture_tolerance_cm", toleranceCm.coerceIn(4, 40))
            if (laserMaxDepthCm != null) {
                ed.putInt("laser_max_depth_cm", laserMaxDepthCm.coerceIn(25, 110))
            }
            ed.apply()
        }

        fun saveLaserMaxDepthCm(ctx: Context, maxDepthCm: Int) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putInt("laser_max_depth_cm", maxDepthCm.coerceIn(25, 110))
                .apply()
        }

        fun saveFocusMode(ctx: Context, mode: FocusMode, lockDioptersTenths: Int? = null) {
            val ed = PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("laser_focus_mode", mode.prefValue)
                .putBoolean("box_autofocus_enabled", mode == FocusMode.BOX_AF)
                .putBoolean("focus_sweep_enabled", mode == FocusMode.FOCUS_SWEEP)
            if (mode == FocusMode.LOCKED) {
                if (lockDioptersTenths != null) {
                    ed.putBoolean("manual_focus", true)
                    ed.putInt("focus_tenths", lockDioptersTenths.coerceIn(0, 100))
                }
            } else {
                ed.putBoolean("manual_focus", false)
            }
            ed.apply()
        }

        fun saveCalibWorkflow(ctx: Context, workflow: CalibWorkflow) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("calib_workflow", workflow.prefValue)
                .apply()
        }

        fun saveBoardFreePlaneMode(ctx: Context, mode: BoardFreePlaneMode) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("board_free_plane_mode", mode.prefValue)
                .apply()
        }

        fun saveStereoLaserDirect(ctx: Context, forceAutoPlane: Boolean) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("stereo_laser_direct", forceAutoPlane)
                .apply()
        }

        fun saveFocusSweep(
            ctx: Context,
            enabled: Boolean,
            nearCm: Int? = null,
            farCm: Int? = null,
            speedDps: Float? = null,
        ) {
            val p = PreferenceManager.getDefaultSharedPreferences(ctx)
            val ed = p.edit().putBoolean("focus_sweep_enabled", enabled)
            if (enabled) {
                ed.putString("laser_focus_mode", FocusMode.FOCUS_SWEEP.prefValue)
                ed.putBoolean("box_autofocus_enabled", false)
            } else if (p.getString("laser_focus_mode", null) == FocusMode.FOCUS_SWEEP.prefValue) {
                ed.putString("laser_focus_mode", FocusMode.LIVE_LASER_AF.prefValue)
            }
            if (nearCm != null) ed.putInt("focus_sweep_near_cm", nearCm.coerceIn(10, 80))
            if (farCm != null) ed.putInt("focus_sweep_far_cm", farCm.coerceIn(15, 150))
            if (speedDps != null) ed.putInt("focus_sweep_speed_tenths", (speedDps.coerceIn(0.5f, 12.0f) * 10f).toInt())
            ed.apply()
        }

        fun saveBoxAutofocus(ctx: Context, enabled: Boolean) {
            val p = PreferenceManager.getDefaultSharedPreferences(ctx)
            val ed = p.edit().putBoolean("box_autofocus_enabled", enabled)
            if (enabled) {
                ed.putString("laser_focus_mode", FocusMode.BOX_AF.prefValue)
                ed.putBoolean("focus_sweep_enabled", false)
            } else if (p.getString("laser_focus_mode", null) == FocusMode.BOX_AF.prefValue) {
                ed.putString("laser_focus_mode", FocusMode.LIVE_LASER_AF.prefValue)
            }
            ed.apply()
        }

        fun savePauseWideVioInBox(ctx: Context, enabled: Boolean) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("pause_wide_vio_in_box", enabled)
                .apply()
        }

        fun saveTapToPlaceBox(ctx: Context, enabled: Boolean) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("tap_to_place_box", enabled)
                .apply()
        }

        fun saveTrackRoiQuotaPct(ctx: Context, pct: Int) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putInt("track_roi_quota_pct", pct.coerceIn(30, 95))
                .apply()
        }

        fun saveLaserLoopClosure(ctx: Context, enabled: Boolean) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("laser_loop_closure", enabled)
                .apply()
        }

        fun saveTagMode(ctx: Context, mode: TagTracker.Mode) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putBoolean("tag_tracker_enabled", mode != TagTracker.Mode.OFF)
                .putBoolean("tag_turntable_only", mode == TagTracker.Mode.TAGS_ONLY)
                .apply()
        }

        val BOARD_PRESETS = listOf(
            BoardPreset("A4", Board(4, 6, 45.0, 33.3, 5)),
            BoardPreset("A3", Board(6, 8, 45.0, 33.3, 5)),
            BoardPreset("A2", Board(8, 10, 45.0, 33.3, 5)),
            BoardPreset("A1", Board(9, 13, 60.0, 44.4, 5)),
            BoardPreset("A0", Board(10, 14, 80.0, 59.2, 5)),
        )

        /** Make [b] the board in the settings. */
        fun saveBoard(ctx: Context, b: Board) {
            PreferenceManager.getDefaultSharedPreferences(ctx).edit()
                .putString("board_squares_x", b.squaresX.toString())
                .putString("board_squares_y", b.squaresY.toString())
                .putString("board_square_mm", b.squareMm.fmt())
                .putString("board_marker_mm", b.markerMm.fmt())
                .putString("board_dict", b.dict.toString())
                .apply()
        }
    }
}

/** 45.0 → "45", 33.3 → "33.3": the way the board sheets print the numbers. */
private fun Double.fmt() = if (this == Math.floor(this)) toInt().toString() else toString()
