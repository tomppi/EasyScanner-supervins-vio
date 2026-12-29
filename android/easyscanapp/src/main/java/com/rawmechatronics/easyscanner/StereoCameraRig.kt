package com.rawmechatronics.easyscanner

import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.os.Build
import android.util.Log
import android.util.Size
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Hardware description and calibrated SE(3) rig geometry for a simultaneous
 * Wide + Ultrawide logical multi-camera (e.g. Galaxy Z Fold5 logical camera "0"
 * pairing physical Wide "56" + physical Ultrawide "2", 14.92 mm baseline).
 *
 * Conventions:
 *  - All 3D vectors and 4x4 row-major transforms are in **metres** and **OpenCV camera axes**
 *    (`+X` right along image `+u`, `+Y` down along image `+v`, `+Z` forward into the scene).
 *  - [tWideFromUw] maps a 3D point from Ultrawide camera coordinates to Wide camera coordinates:
 *      `X_wide = R_wide_uw * X_uw + t_wide_uw`
 *    (so `t_wide_uw` is the optical centre of Ultrawide expressed in Wide's frame).
 *  - [tUwFromWide] is its exact SE(3) inverse (`X_uw = R_uw_wide * X_wide + t_uw_wide`).
 */
data class StereoCameraRig(
    val logicalCameraId: String,
    val widePhysicalId: String,
    val uwPhysicalId: String,
    val wideInfo: CameraInfo,
    val uwInfo: CameraInfo,
    /** Largest UW analysis size matching UW's aspect ratio (<= 1920 long side, preferring 1920x1440 -> 1440x1080 -> 960x720). */
    val uwAnalysisSize: Size,
    /** Largest UW still sizes matching UW's aspect ratio (for dual HD Parallax stills). */
    val uwStillSizes: List<Size>,
    /** 4x4 row-major SE(3): X_wide = T_wide_from_uw * X_uw (metres, OpenCV axes). */
    val tWideFromUw: DoubleArray,
    /** 4x4 row-major SE(3): X_uw = T_uw_from_wide * X_wide (metres, OpenCV axes). */
    val tUwFromWide: DoubleArray,
    /** Euclidean optical-centre baseline between Wide and Ultrawide (metres). */
    val baselineMeters: Double,
    /** Relative factory rotation angle between Wide and Ultrawide optical axes (degrees). */
    val relativeAngleDeg: Double,
    /** Wide optical-centre position in Android reference frame (metres, for Parallax ScanCamera). */
    val wideLensPosRef: FloatArray,
    /** Ultrawide optical-centre position in Android reference frame (metres, for Parallax ScanCamera). */
    val uwLensPosRef: FloatArray,
    /** Hardware logical multi-camera sync type (0 = APPROXIMATE, 1 = CALIBRATED). */
    val sensorSyncType: Int,
    /**
     * Rigid physical lens-to-lens gap reported by Android Camera2 `LENS_POSE_TRANSLATION` (metres),
     * or `0.0` if the HAL does not report a valid factory stereo baseline.
     */
    val factoryBaselineMeters: Double = 0.0,
    /**
     * User-configured override baseline (mm) from Settings (`0.0` = use [factoryBaselineMeters]).
     * Read-only everywhere outside Settings; no solver or calibration file may ever change it.
     */
    val userBaselineOverrideMm: Double = 0.0,
    /**
     * Diagnostic only: raw baseline (mm) found in a legacy `stereo_extrinsics.json` when it
     * differed from [protectedBaselineMeters] (signals R_uw_wide was solved unconstrained at the
     * wrong baseline and should be re-calibrated).
     */
    val legacyFileBaselineMm: Double = Double.NaN,
) {
    val baselineMm: Double get() = baselineMeters * 1000.0
    val hasFactoryBaseline: Boolean
        get() = factoryBaselineMeters.isFinite() && factoryBaselineMeters >= MIN_BASELINE_M
    val hasUserBaselineOverride: Boolean
        get() = userBaselineOverrideMm.isFinite() &&
            userBaselineOverrideMm in AppSettings.MIN_USER_STEREO_BASELINE_MM..AppSettings.MAX_USER_STEREO_BASELINE_MM
    /** Single protected read-only physical stereo baseline (metres) enforced everywhere. */
    val protectedBaselineMeters: Double
        get() = AppSettings.resolveProtectedStereoBaselineMeters(userBaselineOverrideMm, factoryBaselineMeters)
    val protectedBaselineMm: Double get() = protectedBaselineMeters * 1000.0
    val hasProtectedBaseline: Boolean
        get() = protectedBaselineMeters.isFinite() && protectedBaselineMeters >= MIN_BASELINE_M
    /** True when the installed `stereo_extrinsics.json` was solved unconstrained at a mismatched baseline (>2% off). */
    val hasLegacyBaselineMismatch: Boolean
        get() = legacyFileBaselineMm.isFinite() && hasProtectedBaseline &&
            abs(legacyFileBaselineMm - protectedBaselineMm) / protectedBaselineMm > 0.02

    /** Stable preference key identifying this logical + physical stereo camera pair. */
    val pairKey: String get() = "$logicalCameraId:$widePhysicalId:$uwPhysicalId"

    val summary: String
        get() = "Logical $logicalCameraId (Wide $widePhysicalId + UW $uwPhysicalId · %.2f mm · %.2f°)".format(
            java.util.Locale.US, baselineMm, relativeAngleDeg,
        )

    /** Human-readable label for the Settings stereo camera pair selector. */
    val pickerLabel: String
        get() = "Logical $logicalCameraId: ${wideInfo.label.substringAfter(" · ").substringBefore(" · ")} ($widePhysicalId, %.1fmm) + ${uwInfo.label.substringAfter(" · ").substringBefore(" · ")} ($uwPhysicalId, %.1fmm) · %.1f mm".format(
            java.util.Locale.US,
            wideInfo.focalLengthMm,
            uwInfo.focalLengthMm,
            baselineMm,
        )

    /**
     * Replaces factory Ultrawide intrinsics and factory `LENS_POSE_*` stereo extrinsics with
     * Kalibr-calibrated `live_intrinsics_uw.json` and `stereo_extrinsics.json` when installed
     * and matching this rig's `uwPhysicalId` / `pairKey` (legacy files omitting those fields remain accepted).
     */
    fun withCalibratedUwIntrinsics(filesDir: java.io.File): StereoCameraRig {
        var cur = this
        val uwFile = java.io.File(filesDir, "live_intrinsics_uw.json")
        if (matchesStoredCameraId(uwFile, uwPhysicalId)) {
            VioRunner.loadCalibratedUwIntrinsics(filesDir)?.let { cal ->
                cur = cur.copy(uwInfo = cur.uwInfo.copy(guess = cal))
            }
        } else {
            logW("Ignoring live_intrinsics_uw.json: stored camera_id does not match UW '$uwPhysicalId'")
        }
        val protectedB = cur.protectedBaselineMeters
        resolveCalibratedExtrinsics(filesDir, pairKey, protectedB)?.let { (applied, rawBaselineM) ->
            val rawMm = rawBaselineM * 1000.0
            val fixedMm = applied.baselineMeters * 1000.0
            val mismatchMm = if (cur.hasProtectedBaseline && abs(rawMm - fixedMm) >= 0.05) rawMm else Double.NaN
            if (cur.hasProtectedBaseline) {
                val srcLabel = if (cur.hasUserBaselineOverride) "protected user" else "protected factory"
                val detail = if (abs(rawMm - fixedMm) >= 0.01) {
                    "$srcLabel; legacy file had %.2f mm — recalibrate Stereo to match".format(java.util.Locale.US, rawMm)
                } else {
                    srcLabel
                }
                logI(
                    "Loaded calibrated stereo rig extrinsics: B=%.2f mm (%s), angle=%.2f°".format(
                        java.util.Locale.US, fixedMm, detail, applied.relativeAngleDeg,
                    ),
                )
            } else {
                logI(
                    "Loaded calibrated stereo rig extrinsics: B=%.2f mm, angle=%.2f° (replacing factory %.2f mm)".format(
                        java.util.Locale.US, applied.baselineMeters * 1000.0, applied.relativeAngleDeg, cur.baselineMm,
                    ),
                )
            }
            cur = cur.copy(
                tWideFromUw = applied.tWideFromUw,
                tUwFromWide = applied.tUwFromWide,
                baselineMeters = applied.baselineMeters,
                relativeAngleDeg = applied.relativeAngleDeg,
                legacyFileBaselineMm = mismatchMm,
            )
        }
        return cur
    }

    companion object {
        private const val TAG = "EasyScanner"
        private const val MIN_BASELINE_M = 0.003 // 3 mm minimum physical separation
        internal const val UW_MAX_LONG_SIDE = 1920
        internal const val UW_FALLBACK_LONG_SIDE = 960
        const val POSE_REF_PRIMARY_CAMERA = 0 // CameraMetadata.LENS_POSE_REFERENCE_PRIMARY_CAMERA
        const val POSE_REF_GYROSCOPE = 1      // CameraMetadata.LENS_POSE_REFERENCE_GYROSCOPE
        const val POSE_REF_UNDEFINED = 2      // CameraMetadata.LENS_POSE_REFERENCE_UNDEFINED (API 30+)

        /** Resolves the UW analysis long-side cap from the user's Wide [wideMaxLongSide] (`0` = max -> 1920). */
        internal fun resolveUwMaxLongSide(wideMaxLongSide: Int): Int =
            if (wideMaxLongSide <= 0) UW_MAX_LONG_SIDE else wideMaxLongSide.coerceIn(640, UW_MAX_LONG_SIDE)

        /**
         * Resolves the UW analysis long-side cap when an explicit VIO/UW cap [uwLongSideOverride] is
         * supplied (`> 0` locks UW & Stereo VIO independently of Wide laser resolution; `0` matches Wide).
         */
        internal fun resolveUwMaxLongSide(wideMaxLongSide: Int, uwLongSideOverride: Int): Int =
            if (uwLongSideOverride > 0) uwLongSideOverride.coerceIn(640, UW_MAX_LONG_SIDE)
            else resolveUwMaxLongSide(wideMaxLongSide)

        /**
         * Merges 60 Hz [highFpsDims] with full-FOV 30 Hz [base30Dims] (largest area first, deduplicated)
         * so 4:3 streams like `1920x1440` stay eligible when a vendor HAL advertises 60 Hz via
         * `StreamBasedFPSTable` / `CustomHFRFpsTable` rather than public `SCALER_AVAILABLE_MIN_FRAME_DURATIONS`.
         */
        internal fun mergeUwHighFpsDims(
            highFpsDims: List<Pair<Int, Int>>,
            base30Dims: List<Pair<Int, Int>>,
        ): List<Pair<Int, Int>> =
            (highFpsDims + base30Dims)
                .distinct()
                .sortedByDescending { (w, h) -> w.toLong() * h.toLong() }

        /**
         * Selects the preferred UW analysis `(width, height)` within [maxLongSide] (up to 1920),
         * prioritizing `1920x1440` -> `1440x1080` -> `960x720`, then the largest candidate `<= maxLongSide`,
         * or the smallest candidate if none fit under [maxLongSide].
         */
        internal fun pickUwAnalysisDim(
            candidates: List<Pair<Int, Int>>,
            maxLongSide: Int = UW_MAX_LONG_SIDE,
        ): Pair<Int, Int>? {
            if (candidates.isEmpty()) return null
            val cap = maxLongSide.coerceAtLeast(640)
            val within = candidates.filter { maxOf(it.first, it.second) <= cap }
            if (within.isEmpty()) {
                return candidates.minByOrNull { it.first.toLong() * it.second.toLong() }
            }
            val preferred = arrayOf(1920 to 1440, 1440 to 1080, 960 to 720)
            for ((pw, ph) in preferred) {
                if (pw <= cap) {
                    within.firstOrNull { (w, h) ->
                        (w == pw && h == ph) || (w == ph && h == pw)
                    }?.let { return it }
                }
            }
            return within.maxByOrNull { it.first.toLong() * it.second.toLong() }
        }

        private fun logI(msg: String) { runCatching { Log.i(TAG, msg) } }
        private fun logW(msg: String) { runCatching { Log.w(TAG, msg) } }

        /**
         * Returns true if [file] either omits `camera_id` (backward compatibility with existing
         * Fold5 files) or its stored `camera_id` matches [expectedCameraId].
         */
        internal fun matchesStoredCameraId(file: java.io.File, expectedCameraId: String?): Boolean {
            if (!file.isFile || expectedCameraId.isNullOrBlank()) return true
            return runCatching {
                val j = org.json.JSONObject(file.readText())
                val stored = j.optString("camera_id", "").trim()
                stored.isEmpty() || stored == expectedCameraId
            }.getOrDefault(true)
        }

        /**
         * Enumerates ALL valid physical camera pairs across every back-facing
         * `LOGICAL_MULTI_CAMERA` on this device, sorted best-first (Wide + Ultrawide prioritized).
         */
        fun discoverAll(
            mgr: CameraManager,
            targetFps: Int,
            maxLongSide: Int,
            preferredLogicalId: String? = null,
            filesDir: java.io.File? = null,
            userBaselineOverrideMm: Double = 0.0,
            uwMaxLongSide: Int = 0,
        ): List<StereoCameraRig> {
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.P) return emptyList()
            val candidates = ArrayList<Pair<Int, StereoCameraRig>>()
            val calExt = filesDir?.let { loadCalibratedStereoExtrinsics(it) }
            val ids = try {
                mgr.cameraIdList.toList()
            } catch (e: Throwable) {
                Log.w(TAG, "StereoCameraRig.discoverAll: cameraIdList failed", e)
                return emptyList()
            }
            for (logicalId in ids) {
                val c = try {
                    mgr.getCameraCharacteristics(logicalId)
                } catch (_: Throwable) {
                    continue
                }
                if (c.get(CameraCharacteristics.LENS_FACING) != CameraMetadata.LENS_FACING_BACK) continue
                val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: continue
                if (CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_LOGICAL_MULTI_CAMERA !in caps) continue
                val physIds = try {
                    c.physicalCameraIds.toList()
                } catch (_: Throwable) {
                    emptyList()
                }
                if (physIds.size < 2) continue

                val physChars = physIds.mapNotNull { pid ->
                    try {
                        val pc = mgr.getCameraCharacteristics(pid)
                        val focal = pc.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.firstOrNull()
                            ?: return@mapNotNull null
                        val physSize = pc.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
                            ?: return@mapNotNull null
                        // Equivalent 35mm-ish horizontal FOV factor: focal / sensorWidth
                        val fNorm = focal / physSize.width.coerceAtLeast(0.1f)
                        Triple(pid, pc, fNorm)
                    } catch (_: Throwable) {
                        null
                    }
                }
                if (physChars.size < 2) continue

                val hwLevel = c.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL) ?: 0
                val syncType = c.get(CameraCharacteristics.LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE)
                    ?: CameraMetadata.LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE_APPROXIMATE

                // Sort widest-FOV first so for every pair (i < j), i is the wider secondary VIO lens
                // and j is the narrower primary laser/detail lens.
                val sorted = physChars.sortedBy { it.third }
                val wideInfoCache = HashMap<String, CameraInfo?>()
                val uwInfoCache = HashMap<String, CameraInfo?>()

                for (i in sorted.indices) {
                    for (j in (i + 1) until sorted.size) {
                        val uwTriple = sorted[i]
                        val wideTriple = sorted[j]
                        val wideId = wideTriple.first
                        val wideChar = wideTriple.second
                        val uwId = uwTriple.first
                        val uwChar = uwTriple.second

                        val widePos = wideChar.get(CameraCharacteristics.LENS_POSE_TRANSLATION) ?: floatArrayOf(0f, 0f, 0f)
                        val uwPos = uwChar.get(CameraCharacteristics.LENS_POSE_TRANSLATION)
                        val wideRot = wideChar.get(CameraCharacteristics.LENS_POSE_ROTATION)
                        val uwRot = uwChar.get(CameraCharacteristics.LENS_POSE_ROTATION)
                        val widePoseRef = wideChar.get(CameraCharacteristics.LENS_POSE_REFERENCE)
                        val uwPoseRef = uwChar.get(CameraCharacteristics.LENS_POSE_REFERENCE)
                        val poseRefValid = widePoseRef != POSE_REF_UNDEFINED &&
                            uwPoseRef != POSE_REF_UNDEFINED &&
                            (widePoseRef == null || uwPoseRef == null || widePoseRef == uwPoseRef)
                        val poseRef = widePoseRef ?: uwPoseRef ?: POSE_REF_GYROSCOPE

                        val factoryExt = if (poseRefValid && uwPos != null && wideRot != null && uwRot != null) {
                            computeExtrinsicFromAndroidPose(wideRot, widePos, uwRot, uwPos, poseRef)
                                ?.takeIf { it.baselineMeters >= MIN_BASELINE_M }
                        } else null
                        val candidatePairKey = "$logicalId:$wideId:$uwId"
                        val matchingCalExt = calExt?.takeIf { it.pairKey == null || it.pairKey == candidatePairKey }
                        val rawExt = factoryExt ?: matchingCalExt ?: continue
                        val factoryBM = factoryExt?.baselineMeters ?: 0.0
                        val protectedBM = AppSettings.resolveProtectedStereoBaselineMeters(userBaselineOverrideMm, factoryBM)
                        val ext = if (protectedBM >= MIN_BASELINE_M) {
                            pinExtrinsicBaseline(rawExt, protectedBM)
                        } else {
                            rawExt
                        }

                        val wideInfo = wideInfoCache.getOrPut(wideId) {
                            try {
                                CameraInfo.query(mgr, wideId, targetFps, maxLongSide)
                            } catch (e: Throwable) {
                                Log.w(TAG, "StereoCameraRig: query primary $wideId failed", e)
                                null
                            }
                        } ?: continue
                        val uwCap = resolveUwMaxLongSide(maxLongSide, uwMaxLongSide)
                        val uwInfo = uwInfoCache.getOrPut(uwId) {
                            try {
                                val queried = CameraInfo.query(mgr, uwId, targetFps, uwCap)
                                if (targetFps > 30) {
                                    val full30 = CameraInfo.query(mgr, uwId, 30, uwCap)
                                    val mergedDims = mergeUwHighFpsDims(
                                        queried.analysisSizes.map { it.width to it.height },
                                        full30.analysisSizes.map { it.width to it.height },
                                    )
                                    val byDim = (queried.analysisSizes + full30.analysisSizes)
                                        .associateBy { it.width to it.height }
                                    val mergedSizes = mergedDims.map { dim -> byDim[dim] ?: Size(dim.first, dim.second) }
                                    if (mergedSizes != queried.analysisSizes) queried.copy(analysisSizes = mergedSizes) else queried
                                } else {
                                    queried
                                }
                            } catch (e: Throwable) {
                                Log.w(TAG, "StereoCameraRig: query secondary $uwId failed", e)
                                null
                            }
                        } ?: continue
                        val uwAnalysis = pickUwAnalysisDim(
                            uwInfo.analysisSizes.map { it.width to it.height },
                            uwCap,
                        )?.let { (w, h) ->
                            uwInfo.analysisSizes.firstOrNull { it.width == w && it.height == h } ?: Size(w, h)
                        } ?: uwInfo.analysisSizes.lastOrNull() ?: continue
                        val uwStills = CameraController.pickSplatStillSizes(uwInfo, maxLongSide = 2048)

                        var score = 0
                        val isStandardWideUw = uwTriple.third < 0.50f &&
                            wideTriple.third in 0.50f..1.05f &&
                            wideTriple.third > uwTriple.third * 1.25f
                        if (isStandardWideUw) score += 80
                        if (wideTriple.third in 0.50f..1.05f) score += 20
                        if (factoryExt != null) score += 15
                        if (logicalId == preferredLogicalId) score += 100
                        if (logicalId == "0") score += 40
                        if (physIds.size == 2) score += 20 // cleaner 2-sensor logical group
                        if (hwLevel == CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_3) score += 15
                        else if (hwLevel == CameraMetadata.INFO_SUPPORTED_HARDWARE_LEVEL_FULL) score += 10
                        if (syncType == CameraMetadata.LOGICAL_MULTI_CAMERA_SENSOR_SYNC_TYPE_CALIBRATED) score += 10

                        val rig = StereoCameraRig(
                            logicalCameraId = logicalId,
                            widePhysicalId = wideId,
                            uwPhysicalId = uwId,
                            wideInfo = wideInfo,
                            uwInfo = uwInfo,
                            uwAnalysisSize = uwAnalysis,
                            uwStillSizes = uwStills,
                            tWideFromUw = ext.tWideFromUw,
                            tUwFromWide = ext.tUwFromWide,
                            baselineMeters = ext.baselineMeters,
                            relativeAngleDeg = ext.relativeAngleDeg,
                            wideLensPosRef = widePos.copyOf(3),
                            uwLensPosRef = (uwPos ?: floatArrayOf(0f, 0f, 0f)).copyOf(3),
                            sensorSyncType = syncType,
                            factoryBaselineMeters = factoryBM,
                            userBaselineOverrideMm = if (userBaselineOverrideMm.isFinite() &&
                                userBaselineOverrideMm in AppSettings.MIN_USER_STEREO_BASELINE_MM..AppSettings.MAX_USER_STEREO_BASELINE_MM
                            ) userBaselineOverrideMm else 0.0,
                        )
                        candidates += score to rig
                    }
                }
            }
            return candidates.sortedByDescending { it.first }.map { it.second }
        }

        /**
         * Probes Android Camera2 for the user-selected [preferredPairKey] (`logicalId:primaryId:secondaryId`)
         * or the best back-facing `LOGICAL_MULTI_CAMERA` Wide + Ultrawide pair. Returns null if unsupported.
         */
        fun discover(
            mgr: CameraManager,
            targetFps: Int,
            maxLongSide: Int,
            preferredLogicalId: String? = null,
            preferredPairKey: String? = null,
            filesDir: java.io.File? = null,
            userBaselineOverrideMm: Double = 0.0,
            uwMaxLongSide: Int = 0,
        ): StereoCameraRig? {
            val all = discoverAll(
                mgr, targetFps, maxLongSide, preferredLogicalId, filesDir, userBaselineOverrideMm, uwMaxLongSide,
            )
            val chosen = if (!preferredPairKey.isNullOrBlank()) {
                all.firstOrNull { it.pairKey == preferredPairKey } ?: all.firstOrNull()
            } else {
                all.firstOrNull()
            }
            if (chosen != null) {
                Log.i(TAG, "StereoCameraRig selected (${if (!preferredPairKey.isNullOrBlank() && chosen.pairKey == preferredPairKey) "user" else "auto"}): " +
                    "${chosen.summary} uwAnalysis=${chosen.uwAnalysisSize.width}x${chosen.uwAnalysisSize.height} " +
                    "t_wide_uw=(%.4f, %.4f, %.4f)m".format(
                        java.util.Locale.US,
                        chosen.tWideFromUw[3], chosen.tWideFromUw[7], chosen.tWideFromUw[11],
                    ))
            }
            return chosen
        }

        data class ExtrinsicResult(
            val tWideFromUw: DoubleArray,
            val tUwFromWide: DoubleArray,
            val baselineMeters: Double,
            val relativeAngleDeg: Double,
            val pairKey: String? = null,
        )

        /**
         * Loads Kalibr-calibrated stereo extrinsics from `files/stereo_extrinsics.json` if present.
         * If the file records a `pair_key` and [expectedPairKey] is supplied, mismatched pairs are
         * rejected; legacy files without `pair_key` remain 100% backward-compatible.
         */
        fun loadCalibratedStereoExtrinsics(
            filesDir: java.io.File,
            expectedPairKey: String? = null,
        ): ExtrinsicResult? {
            val f = java.io.File(filesDir, "stereo_extrinsics.json")
            if (!f.isFile) return null
            return runCatching {
                val j = org.json.JSONObject(f.readText())
                val storedPairKey = j.optString("pair_key", "").trim().takeIf { it.isNotEmpty() }
                if (storedPairKey != null && !expectedPairKey.isNullOrBlank() && storedPairKey != expectedPairKey) {
                    logW("Ignoring stereo_extrinsics.json for pair '$storedPairKey' (active pair '$expectedPairKey')")
                    return@runCatching null
                }
                val arrWu = j.optJSONArray("t_wide_from_uw") ?: return@runCatching null
                if (arrWu.length() < 16) return@runCatching null
                val tWu = DoubleArray(16) { k -> arrWu.getDouble(k) }
                if (!tWu.all(Double::isFinite)) return@runCatching null
                val tUw = invertSe3(tWu)
                val b = sqrt(tWu[3] * tWu[3] + tWu[7] * tWu[7] + tWu[11] * tWu[11])
                if (!b.isFinite() || b < MIN_BASELINE_M || b > 1.0) return@runCatching null
                val trace = (tWu[0] + tWu[5] + tWu[10]).coerceIn(-1.0, 3.0)
                val angle = Math.toDegrees(acos(((trace - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
                ExtrinsicResult(tWu, tUw, b, angle, pairKey = storedPairKey)
            }.getOrNull()
        }

        /**
         * Rescales the translation of a 4x4 row-major SE(3) inter-camera transform to exact Euclidean
         * length [fixedBaselineMeters] while preserving the rotation `R` and translation direction
         * `t / ||t||` (leaving the epipolar Essential matrix `E = [t]_x R` invariant).
         */
        fun pinTransformBaseline(t16: DoubleArray, fixedBaselineMeters: Double): DoubleArray {
            val out = t16.copyOf()
            if (out.size < 16 || !fixedBaselineMeters.isFinite() || fixedBaselineMeters < MIN_BASELINE_M) {
                return out
            }
            val tx = out[3]
            val ty = out[7]
            val tz = out[11]
            val norm = sqrt(tx * tx + ty * ty + tz * tz)
            if (!norm.isFinite() || norm < 1e-6) return out
            val s = fixedBaselineMeters / norm
            out[3] = tx * s
            out[7] = ty * s
            out[11] = tz * s
            return out
        }

        /**
         * Pins [ext]'s stereo baseline magnitude to the fixed hardware distance [fixedBaselineMeters]
         * while preserving calibrated relative rotation `R` and unit baseline direction, and recomputing
         * the exact rigid inverse `T_uw_from_wide = inv(T_wide_from_uw)`.
         */
        fun pinExtrinsicBaseline(ext: ExtrinsicResult, fixedBaselineMeters: Double): ExtrinsicResult {
            if (!fixedBaselineMeters.isFinite() || fixedBaselineMeters < MIN_BASELINE_M) return ext
            val tWuPinned = pinTransformBaseline(ext.tWideFromUw, fixedBaselineMeters)
            val tUwPinned = invertSe3(tWuPinned)
            val b = sqrt(
                tWuPinned[3] * tWuPinned[3] +
                    tWuPinned[7] * tWuPinned[7] +
                    tWuPinned[11] * tWuPinned[11],
            )
            return ext.copy(
                tWideFromUw = tWuPinned,
                tUwFromWide = tUwPinned,
                baselineMeters = b,
            )
        }

        /**
         * Loads `stereo_extrinsics.json` and pins its baseline to [factoryBaselineMeters] whenever
         * a valid hardware lens gap (>= 3 mm) is known. Returns `(applied, rawFileBaselineMeters)`.
         */
        internal fun resolveCalibratedExtrinsics(
            filesDir: java.io.File,
            expectedPairKey: String?,
            factoryBaselineMeters: Double,
        ): Pair<ExtrinsicResult, Double>? {
            val ext = loadCalibratedStereoExtrinsics(filesDir, expectedPairKey = expectedPairKey) ?: return null
            val applied = if (factoryBaselineMeters.isFinite() && factoryBaselineMeters >= MIN_BASELINE_M) {
                pinExtrinsicBaseline(ext, factoryBaselineMeters)
            } else {
                ext
            }
            return applied to ext.baselineMeters
        }

        /**
         * Computes the rigid SE(3) transform between Wide and Ultrawide in OpenCV camera axes
         * (`+X` right, `+Y` down, `+Z` forward into the scene) from Android Camera2
         * `LENS_POSE_ROTATION` `(x, y, z, w)` and `LENS_POSE_TRANSLATION` `(x, y, z)` (metres)
         * following the AOSP Camera2 convention `P_c = R * (P_ref - t)`.
         *
         * Returns null when [poseReference] is [POSE_REF_UNDEFINED]. For [POSE_REF_GYROSCOPE],
         * automatically detects Android GL camera axes (`R[2,2] > 0`, `+Y` up / `+Z` backwards)
         * vs OpenCV camera axes (`R[2,2] <= 0`, e.g. Samsung Fold5) and pre-multiplies by
         * `diag(1, -1, -1)` to normalize GL HALs to OpenCV axes. For [POSE_REF_PRIMARY_CAMERA],
         * skips the `R[2,2] > 0` flip heuristic since `R_primary = I` always has `R[2,2] = +1`.
         */
        fun computeExtrinsicFromAndroidPose(
            wideRotXyzw: FloatArray,
            widePosRef: FloatArray,
            uwRotXyzw: FloatArray,
            uwPosRef: FloatArray,
            poseReference: Int = POSE_REF_GYROSCOPE,
        ): ExtrinsicResult? {
            if (poseReference == POSE_REF_UNDEFINED) return null
            if (wideRotXyzw.size < 4 || uwRotXyzw.size < 4 || widePosRef.size < 3 || uwPosRef.size < 3) return null
            if (!wideRotXyzw.all(Float::isFinite) || !uwRotXyzw.all(Float::isFinite) ||
                !widePosRef.all(Float::isFinite) || !uwPosRef.all(Float::isFinite)
            ) return null

            val rWideRefRaw = quatXyzwToRot3(wideRotXyzw) ?: return null
            val rUwRefRaw = quatXyzwToRot3(uwRotXyzw) ?: return null

            // In GYROSCOPE reference, back cameras look along -Z_ref (out the back of the phone).
            // If R_cam<-ref maps +Z_ref onto +Z_cam (r[8] > 0), the HAL used Android GL camera axes
            // (+Y up, +Z back); pre-multiply by diag(1, -1, -1) to convert to OpenCV (+Y down, +Z forward).
            val flipGlToCv = (poseReference != POSE_REF_PRIMARY_CAMERA) && (rWideRefRaw[8] > 0.0)
            val rWideRef = if (flipGlToCv) flipRowsYZ(rWideRefRaw) else rWideRefRaw
            val rUwRef = if (flipGlToCv) flipRowsYZ(rUwRefRaw) else rUwRefRaw

            // AOSP Camera2 spec: P_wide = R_w * (P_ref - t_w), P_uw = R_u * (P_ref - t_u)
            // => P_wide = (R_w * R_u^T) * P_uw + R_w * (t_u - t_w)
            val rWideUw = mul3(rWideRef, transpose3(rUwRef))
            val dRef = doubleArrayOf(
                uwPosRef[0].toDouble() - widePosRef[0].toDouble(),
                uwPosRef[1].toDouble() - widePosRef[1].toDouble(),
                uwPosRef[2].toDouble() - widePosRef[2].toDouble(),
            )
            val tWideUw = mulVec3(rWideRef, dRef)
            val baseline = sqrt(tWideUw[0] * tWideUw[0] + tWideUw[1] * tWideUw[1] + tWideUw[2] * tWideUw[2])
            if (!baseline.isFinite()) return null

            val tWideFromUw = buildSe3(rWideUw, tWideUw)
            val tUwFromWide = invertSe3(tWideFromUw)
            val trace = (rWideUw[0] + rWideUw[4] + rWideUw[8]).coerceIn(-1.0, 3.0)
            val angleDeg = Math.toDegrees(acos(((trace - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
            return ExtrinsicResult(tWideFromUw, tUwFromWide, baseline, angleDeg)
        }

        /**
         * Transforms a world->Ultrawide 4x4 row-major pose (metres) into world->Wide:
         *   `T_wide<-world = T_wide<-uw * T_uw<-world`.
         */
        fun transformPoseUwToWide(poseUwFromWorld: DoubleArray, tWideFromUw: DoubleArray): DoubleArray =
            mul4x4(tWideFromUw, poseUwFromWorld)

        /**
         * Transforms a world->Wide 4x4 row-major pose (metres) into world->Ultrawide:
         *   `T_uw<-world = T_uw<-wide * T_wide<-world`.
         */
        fun transformPoseWideToUw(poseWideFromWorld: DoubleArray, tUwFromWide: DoubleArray): DoubleArray =
            mul4x4(tUwFromWide, poseWideFromWorld)

        /**
         * Transforms Ultrawide camera-frame instantaneous twist `(omegaUw [rad/s], velUw [m/s])`
         * into Wide camera-frame twist `(omegaWideOut, velWideOut)`:
         *   `omega_wide = R_wide_uw * omega_uw`
         *   `vel_wide   = R_wide_uw * vel_uw - omega_wide x t_wide_uw`
         */
        fun transformTwistUwToWide(
            omegaUw: DoubleArray,
            velUw: DoubleArray,
            tWideFromUw: DoubleArray,
            omegaWideOut: DoubleArray,
            velWideOut: DoubleArray,
        ) {
            val ox = tWideFromUw[0] * omegaUw[0] + tWideFromUw[1] * omegaUw[1] + tWideFromUw[2] * omegaUw[2]
            val oy = tWideFromUw[4] * omegaUw[0] + tWideFromUw[5] * omegaUw[1] + tWideFromUw[6] * omegaUw[2]
            val oz = tWideFromUw[8] * omegaUw[0] + tWideFromUw[9] * omegaUw[1] + tWideFromUw[10] * omegaUw[2]
            omegaWideOut[0] = ox
            omegaWideOut[1] = oy
            omegaWideOut[2] = oz

            val rvx = tWideFromUw[0] * velUw[0] + tWideFromUw[1] * velUw[1] + tWideFromUw[2] * velUw[2]
            val rvy = tWideFromUw[4] * velUw[0] + tWideFromUw[5] * velUw[1] + tWideFromUw[6] * velUw[2]
            val rvz = tWideFromUw[8] * velUw[0] + tWideFromUw[9] * velUw[1] + tWideFromUw[10] * velUw[2]

            val tx = tWideFromUw[3]; val ty = tWideFromUw[7]; val tz = tWideFromUw[11]
            // omega_wide x t_wide_uw
            val cx = oy * tz - oz * ty
            val cy = oz * tx - ox * tz
            val cz = ox * ty - oy * tx

            velWideOut[0] = rvx - cx
            velWideOut[1] = rvy - cy
            velWideOut[2] = rvz - cz
        }

        /**
         * Computes `T_uw<-imu = T_uw<-wide * T_wide<-imu` so SuperVINS runs directly in
         * Ultrawide's camera frame with the exact lever arm and relative rotation to the IMU.
         */
        fun composeImuToUw(tWideFromImu: DoubleArray, tUwFromWide: DoubleArray): DoubleArray =
            mul4x4(tUwFromWide, tWideFromImu)

        fun quatXyzwToRot3(q: FloatArray): DoubleArray? {
            val qx = q[0].toDouble(); val qy = q[1].toDouble()
            val qz = q[2].toDouble(); val qw = q[3].toDouble()
            val n = sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
            if (!n.isFinite() || n < 1e-6) return null
            val x = qx / n; val y = qy / n; val z = qz / n; val w = qw / n
            return doubleArrayOf(
                1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
                2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
                2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y),
            )
        }

        private fun flipRowsYZ(r: DoubleArray): DoubleArray = doubleArrayOf(
            r[0], r[1], r[2],
            -r[3], -r[4], -r[5],
            -r[6], -r[7], -r[8],
        )

        fun transpose3(r: DoubleArray): DoubleArray = doubleArrayOf(
            r[0], r[3], r[6],
            r[1], r[4], r[7],
            r[2], r[5], r[8],
        )

        fun mul3(a: DoubleArray, b: DoubleArray): DoubleArray {
            val c = DoubleArray(9)
            for (i in 0..2) for (j in 0..2) {
                c[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]
            }
            return c
        }

        fun mulVec3(r: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
            r[0] * v[0] + r[1] * v[1] + r[2] * v[2],
            r[3] * v[0] + r[4] * v[1] + r[5] * v[2],
            r[6] * v[0] + r[7] * v[1] + r[8] * v[2],
        )

        fun buildSe3(r: DoubleArray, t: DoubleArray): DoubleArray = doubleArrayOf(
            r[0], r[1], r[2], t[0],
            r[3], r[4], r[5], t[1],
            r[6], r[7], r[8], t[2],
            0.0, 0.0, 0.0, 1.0,
        )

        fun invertSe3(m: DoubleArray): DoubleArray {
            val r00 = m[0]; val r01 = m[1]; val r02 = m[2]; val tx = m[3]
            val r10 = m[4]; val r11 = m[5]; val r12 = m[6]; val ty = m[7]
            val r20 = m[8]; val r21 = m[9]; val r22 = m[10]; val tz = m[11]
            val itx = -(r00 * tx + r10 * ty + r20 * tz)
            val ity = -(r01 * tx + r11 * ty + r21 * tz)
            val itz = -(r02 * tx + r12 * ty + r22 * tz)
            return doubleArrayOf(
                r00, r10, r20, itx,
                r01, r11, r21, ity,
                r02, r12, r22, itz,
                0.0, 0.0, 0.0, 1.0,
            )
        }

        fun mul4x4(a: DoubleArray, b: DoubleArray): DoubleArray {
            val out = DoubleArray(16)
            for (i in 0..3) for (j in 0..3) {
                out[i * 4 + j] =
                    a[i * 4 + 0] * b[0 + j] +
                    a[i * 4 + 1] * b[4 + j] +
                    a[i * 4 + 2] * b[8 + j] +
                    a[i * 4 + 3] * b[12 + j]
            }
            return out
        }
    }
}
