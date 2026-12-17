package com.rawmechatronics.easyscanner

import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.acos
import kotlin.math.sqrt

/**
 * Manages a high-resolution, range-free Splat-Only capture session inside EasyScanner.
 *
 * Unlike Fusion/Laser scanning, Gaussian Splatting needs crisp high-resolution photographs
 * from arbitrary distances and angles without laser triangulation or out-of-range pausing.
 * Photos are triggered automatically from SuperVINS camera motion (distance / angle) with
 * a timed fallback when VIO is not tracking, plus manual snap support.
 */
class SplatCaptureSession(
    val sessionDir: File,
    val maxPhotos: Int = DEFAULT_MAX_PHOTOS,
) {
    data class CameraSpec(
        val index: Int,
        val label: String,
        val cameraId: String,
        val physicalId: String?,
        val width: Int,
        val height: Int,
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val dist: DoubleArray,
        val calibrated: Boolean = true,
        val lensPosition: FloatArray? = null,
    )

    data class Entry(
        val file: String,
        val timestampNs: Long,
        val width: Int,
        val height: Int,
        val vioPose16: DoubleArray?,
        val rollingShutterSkewNs: Long = 0L,
        val omegaCam: FloatArray? = null,
        val cameraIndex: Int = 0,
        val rigGroup: Int = -1,
        val focusDiopters: Float = Float.NaN,
        val exposureNs: Long = 0L,
        val iso: Int = 0,
        val sharpness: Float = Float.NaN,
        val pixelSmearPx: Float = Float.NaN,
        val aeLocked: Boolean = false,
        val captureSource: String = "hd_jpeg",
    )

    val photosDir = File(sessionDir, "splat_photos").apply { mkdirs() }
    val masksDir = File(sessionDir, "masks")
    /** 3-ring + zenith dome coverage tracker centered on the scanned object. */
    val dome = SplatDomeTracker()
    private val lock = Any()
    private val entries = ArrayList<Entry>()
    private val capturedPrimaryPoses = ArrayList<RigidPose>()
    private val acceptedSharpness = ArrayList<Float>()
    private var nextIndex: Int = 0

    @Volatile var paused: Boolean = false
    @Volatile var savedCount: Int = 0
        private set
    @Volatile var primarySavedCount: Int = 0
        private set
    @Volatile var secondarySavedCount: Int = 0
        private set
    @Volatile var stereoMaskCount: Int = 0
        private set
    @Volatile var rejectedBlurryCount: Int = 0
        private set
    @Volatile var lastSharpness: Float = Float.NaN
        private set
    @Volatile var lastPixelSmearPx: Float = Float.NaN
        private set
    @Volatile var lastWidth: Int = 0
        private set
    @Volatile var lastHeight: Int = 0
        private set
    @Volatile var lastUwWidth: Int = 0
        private set
    @Volatile var lastUwHeight: Int = 0
        private set

    private var lastTriggerMs: Long = 0L
    private var stillInFlightSinceMs: Long = 0L
    private var lastCapturedPose: RigidPose? = null

    /**
     * Returns true when a new high-resolution still should be triggered automatically.
     *
     * Enforces:
     * - [minIntervalMs] and non-overlapping in-flight window (`2.5 s` timeout),
     * - AF settlement ([focusSettled]) and exposure-scaled motion-blur gating ([pixelSmearPx], [speedMS], [omegaDegS]),
     * - 3D viewpoint novelty against **all** previously captured poses (when [dedupAllPoses] is true)
     *   with optional distance-adaptive spacing around [targetDistM], preventing wasted duplicate shots.
     */
    fun shouldAutoCapture(
        nowMs: Long,
        pose: RigidPose?,
        minDistM: Double = DEFAULT_MIN_DIST_M,
        minRotDeg: Double = DEFAULT_MIN_ROT_DEG,
        fallbackIntervalMs: Long = DEFAULT_FALLBACK_INTERVAL_MS,
        minIntervalMs: Long = DEFAULT_MIN_INTERVAL_MS,
        speedMS: Double = Double.NaN,
        omegaDegS: Double = Double.NaN,
        maxSpeedMS: Double = DEFAULT_MAX_SPEED_MS,
        maxOmegaDegS: Double = DEFAULT_MAX_OMEGA_DEG_S,
        focusSettled: Boolean = true,
        pixelSmearPx: Double = Double.NaN,
        maxSmearPx: Double = DEFAULT_MAX_SMEAR_PX,
        targetDistM: Double = Double.NaN,
        dedupAllPoses: Boolean = true,
    ): Boolean = synchronized(lock) {
        if (paused || primarySavedCount >= maxPhotos) return false
        if (stillInFlightSinceMs > 0L && nowMs - stillInFlightSinceMs < STILL_TIMEOUT_MS) return false
        if (lastTriggerMs > 0L && nowMs - lastTriggerMs < minIntervalMs) return false

        val sinceLastMs = if (lastTriggerMs > 0L) (nowMs - lastTriggerMs) else Long.MAX_VALUE
        // Focus-settled & motion-blur gate: hold off triggering while AF is hunting or pixel smear /
        // camera speed exceeds thresholds, unless > 2.5x fallbackIntervalMs has elapsed so smooth
        // continuous orbits never starve.
        if (primarySavedCount > 0 && sinceLastMs < (fallbackIntervalMs * 5L) / 2L) {
            if (!focusSettled) return false
            val tooMuchSmear = pixelSmearPx.isFinite() && maxSmearPx.isFinite() && maxSmearPx > 0.0 && pixelSmearPx > maxSmearPx
            val tooFastLin = speedMS.isFinite() && speedMS > maxSpeedMS
            val tooFastRot = omegaDegS.isFinite() && omegaDegS > maxOmegaDegS
            if (tooMuchSmear || tooFastLin || tooFastRot) return false
        }

        val effMinDistM = if (targetDistM.isFinite() && targetDistM > 0.10) {
            computeAdaptiveMinDistM(targetDistM, targetAngleDeg = minRotDeg)
        } else {
            minDistM
        }

        val prev = lastCapturedPose
        val trigger = when {
            primarySavedCount == 0 && lastTriggerMs == 0L -> focusSettled || sinceLastMs >= fallbackIntervalMs
            pose != null && prev != null -> {
                if (dedupAllPoses && capturedPrimaryPoses.isNotEmpty()) {
                    isNovelPose(pose, capturedPrimaryPoses, effMinDistM, minRotDeg)
                } else {
                    poseSeparated(pose, prev, effMinDistM, minRotDeg)
                }
            }
            else -> nowMs - lastTriggerMs >= fallbackIntervalMs
        }
        if (trigger) {
            lastTriggerMs = nowMs
            stillInFlightSinceMs = nowMs
        }
        trigger
    }

    /**
     * Checks whether an auto-captured frame's sharpness is severely below the session's rolling
     * median sharpness (`< ratio * median`, once >= 3 sharp shots establish the scene baseline).
     * Manual snaps are never rejected.
     */
    fun shouldRejectForBlur(
        sharpness: Float,
        isManual: Boolean = false,
        minRelativeRatio: Float = DEFAULT_MIN_SHARPNESS_RATIO,
    ): Boolean = synchronized(lock) {
        if (isManual || !sharpness.isFinite() || sharpness <= 0f) return false
        if (acceptedSharpness.size < 3) return false
        val sorted = acceptedSharpness.sorted()
        val median = sorted[sorted.size / 2]
        if (median <= 0f) return false
        val reject = sharpness < median * minRelativeRatio
        if (reject) {
            rejectedBlurryCount++
            stillInFlightSinceMs = 0L
        }
        reject
    }

    fun noteBlurryRejected() = synchronized(lock) {
        rejectedBlurryCount++
        stillInFlightSinceMs = 0L
    }

    /** Marks a manual snap request in flight so auto-capture waits for it to finish. */
    fun markManualTrigger(nowMs: Long): Boolean = synchronized(lock) {
        if (primarySavedCount >= maxPhotos) return false
        if (stillInFlightSinceMs > 0L && nowMs - stillInFlightSinceMs < STILL_TIMEOUT_MS) return false
        lastTriggerMs = nowMs
        stillInFlightSinceMs = nowMs
        true
    }

    fun onStillFailed() = synchronized(lock) {
        stillInFlightSinceMs = 0L
    }

    /** Writes a delivered high-resolution JPEG still to disk and records its pose + rolling-shutter + rig metadata. */
    fun recordStill(
        still: Still,
        vioPose16: DoubleArray?,
        omegaCam: FloatArray? = null,
        stereoDepthEngine: StereoDepthEngine? = null,
        focusDiopters: Float = Float.NaN,
    ): Entry? {
        val index: Int
        val camIdx = still.cameraIndex.coerceAtLeast(0)
        synchronized(lock) {
            if (camIdx == 0) {
                stillInFlightSinceMs = 0L
                if (primarySavedCount >= maxPhotos) return null
            } else {
                // Secondary rig camera (e.g. Ultrawide) pairs with a primary still; allow up to maxPhotos pairs.
                if (secondarySavedCount >= maxPhotos) return null
            }
            index = nextIndex++
        }
        val name = if (camIdx == 0) {
            "s%04d.jpg".format(Locale.US, index)
        } else {
            "s%04d_c%d.jpg".format(Locale.US, index, camIdx)
        }
        val outFile = File(photosDir, name)
        outFile.writeBytes(still.jpeg)
        @Suppress("UNUSED_VARIABLE")
        val unusedStereoEngine = stereoDepthEngine

        val poseCopy = vioPose16?.takeIf { it.size == 16 }?.copyOf()
        val omegaCopy = omegaCam?.takeIf { it.size == 3 && it.all(Float::isFinite) }?.copyOf()
        val effFocus = if (focusDiopters.isFinite() && focusDiopters >= 0f) {
            focusDiopters
        } else if (still.focusDiopters.isFinite() && still.focusDiopters >= 0f) {
            still.focusDiopters
        } else {
            Float.NaN
        }
        val entry = Entry(
            file = "splat_photos/$name",
            timestampNs = still.timestampNs,
            width = still.width,
            height = still.height,
            vioPose16 = poseCopy,
            rollingShutterSkewNs = still.rollingShutterSkewNs.coerceAtLeast(0L),
            omegaCam = omegaCopy,
            cameraIndex = camIdx,
            rigGroup = still.rigGroup,
            focusDiopters = effFocus,
            exposureNs = still.exposureNs.coerceAtLeast(0L),
            iso = still.iso.coerceAtLeast(0),
            sharpness = still.sharpness,
            pixelSmearPx = still.pixelSmearPx,
            aeLocked = still.aeLocked,
            captureSource = still.captureSource,
        )
        val parsedPose = if (camIdx == 0) poseCopy?.let { RigidPose.fromRowMajor16(it, 1.0) } else null
        synchronized(lock) {
            entries.add(entry)
            savedCount = entries.size
            if (camIdx == 0) {
                primarySavedCount++
                lastWidth = still.width
                lastHeight = still.height
                if (still.sharpness.isFinite() && still.sharpness > 0f) {
                    lastSharpness = still.sharpness
                    acceptedSharpness.add(still.sharpness)
                    if (acceptedSharpness.size > 24) acceptedSharpness.removeAt(0)
                }
                if (still.pixelSmearPx.isFinite()) lastPixelSmearPx = still.pixelSmearPx
                if (parsedPose != null) {
                    lastCapturedPose = parsedPose
                    capturedPrimaryPoses.add(parsedPose)
                }
            } else {
                secondarySavedCount++
                lastUwWidth = still.width
                lastUwHeight = still.height
            }
        }
        if (parsedPose != null) {
            dome.updateFromPose(parsedPose, recordShot = true, focusDiopters = effFocus)
        }
        return entry
    }

    fun snapshotEntries(): List<Entry> = synchronized(lock) { entries.toList() }

    /** Persists `splat_session.json` so SplatProto imports the high-res JPEGs (and multi-camera rig) directly. */
    fun writeManifest(
        cameraId: String,
        calibratedIntrinsicsJson: String? = null,
        mode: String = "splat_only",
        markerSizeMm: Double = 0.0,
        trackingMode: String = "off",
        cameras: List<CameraSpec> = emptyList(),
        focusModel: FocusIntrinsicsModel? = null,
        targetDir: File = sessionDir,
    ): File {
        val snap = snapshotEntries()
        val utc = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US)
            .apply { timeZone = TimeZone.getTimeZone("UTC") }
            .format(Date())
        fun esc(s: String): String = buildString(s.length + 2) {
            append('"')
            for (ch in s) {
                when (ch) {
                    '"' -> append("\\\"")
                    '\\' -> append("\\\\")
                    '\n' -> append("\\n")
                    '\r' -> append("\\r")
                    '\t' -> append("\\t")
                    else -> append(ch)
                }
            }
            append('"')
        }
        val isMultiCam = cameras.size > 1 || snap.any { it.cameraIndex > 0 || it.rigGroup >= 0 }
        val sb = StringBuilder(768 + snap.size * 240)
        sb.append("{\n")
        sb.append("  \"schema\": \"easyscanner.splat_session.v1\",\n")
        sb.append("  \"mode\": ").append(esc(mode)).append(",\n")
        sb.append("  \"session_id\": ").append(esc(targetDir.name)).append(",\n")
        sb.append("  \"created_utc\": ").append(esc(utc)).append(",\n")
        sb.append("  \"camera_id\": ").append(esc(cameraId)).append(",\n")
        sb.append("  \"width\": ").append(lastWidth).append(",\n")
        sb.append("  \"height\": ").append(lastHeight).append(",\n")
        sb.append("  \"photo_count\": ").append(snap.size).append(",\n")
        sb.append("  \"tracking_mode\": ").append(esc(trackingMode)).append(",\n")
        val domeCov = dome.coveredCount()
        if (domeCov > 0) {
            sb.append("  \"dome_covered_cells\": ").append(domeCov).append(",\n")
            sb.append("  \"dome_total_cells\": ").append(SplatDomeTracker.TOTAL_CELLS).append(",\n")
        }
        if (rejectedBlurryCount > 0) {
            sb.append("  \"rejected_blurry\": ").append(rejectedBlurryCount).append(",\n")
        }
        if (snap.any { it.aeLocked }) {
            sb.append("  \"photometry_locked\": true,\n")
        }
        if (focusModel != null && focusModel.refDiopters.isFinite() && focusModel.refDiopters >= 0.0) {
            sb.append("  \"focus_ref_d\": ").append(String.format(Locale.US, "%.4f", focusModel.refDiopters)).append(",\n")
        }
        val cam0Ref = cameras.firstOrNull { it.index == 0 } ?: calibratedIntrinsicsJson?.let { raw ->
            runCatching {
                val obj = org.json.JSONObject(raw)
                val w = obj.optInt("width", 0)
                val h = obj.optInt("height", 0)
                val fx = obj.optDouble("fx", 0.0)
                val fy = obj.optDouble("fy", 0.0)
                if (w > 0 && h > 0 && fx > 0.0 && fy > 0.0) {
                    val da = obj.optJSONArray("dist")
                    CameraSpec(
                        index = 0,
                        label = obj.optString("lens_role", "wide"),
                        cameraId = cameraId,
                        physicalId = null,
                        width = w,
                        height = h,
                        fx = fx,
                        fy = fy,
                        cx = obj.optDouble("cx", w * 0.5),
                        cy = obj.optDouble("cy", h * 0.5),
                        dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 },
                        calibrated = obj.optBoolean("calibrated", true),
                    )
                } else null
            }.getOrNull()
        }
        if (markerSizeMm.isFinite() && markerSizeMm > 0.0) {
            sb.append("  \"marker_size_mm\": ").append(String.format(Locale.US, "%.2f", markerSizeMm)).append(",\n")
        }
        if (!calibratedIntrinsicsJson.isNullOrBlank() && calibratedIntrinsicsJson.trim().startsWith("{")) {
            sb.append("  \"calibrated_intrinsics\": ").append(calibratedIntrinsicsJson.trim()).append(",\n")
        }
        if (cameras.isNotEmpty()) {
            sb.append("  \"cameras\": [\n")
            for ((ci, c) in cameras.withIndex()) {
                sb.append("    {")
                sb.append("\"index\": ").append(c.index).append(", ")
                sb.append("\"label\": ").append(esc(c.label)).append(", ")
                sb.append("\"camera_id\": ").append(esc(c.cameraId)).append(", ")
                sb.append("\"physical_id\": ").append(c.physicalId?.let(::esc) ?: "null").append(", ")
                sb.append("\"width\": ").append(c.width).append(", ")
                sb.append("\"height\": ").append(c.height).append(", ")
                sb.append("\"fx\": ").append(String.format(Locale.US, "%.6f", c.fx)).append(", ")
                sb.append("\"fy\": ").append(String.format(Locale.US, "%.6f", c.fy)).append(", ")
                sb.append("\"cx\": ").append(String.format(Locale.US, "%.6f", c.cx)).append(", ")
                sb.append("\"cy\": ").append(String.format(Locale.US, "%.6f", c.cy)).append(", ")
                sb.append("\"dist\": [")
                for (k in 0 until 5) {
                    if (k > 0) sb.append(", ")
                    val dv = if (k < c.dist.size && c.dist[k].isFinite()) c.dist[k] else 0.0
                    sb.append(String.format(Locale.US, "%.8f", dv))
                }
                sb.append("], ")
                sb.append("\"calibrated\": ").append(c.calibrated)
                val lp = c.lensPosition
                if (lp != null && lp.size >= 3 && lp.all(Float::isFinite)) {
                    sb.append(", \"lens_position\": [")
                        .append(String.format(Locale.US, "%.8f", lp[0])).append(", ")
                        .append(String.format(Locale.US, "%.8f", lp[1])).append(", ")
                        .append(String.format(Locale.US, "%.8f", lp[2])).append("]")
                }
                sb.append(if (ci + 1 < cameras.size) "},\n" else "}\n")
            }
            sb.append("  ],\n")
        }
        sb.append("  \"images\": [\n")
        for ((idx, e) in snap.withIndex()) {
            sb.append("    {")
            sb.append("\"index\": ").append(idx).append(", ")
            sb.append("\"file\": ").append(esc(e.file)).append(", ")
            if (isMultiCam) {
                sb.append("\"camera\": ").append(e.cameraIndex).append(", ")
                sb.append("\"rig\": ").append(e.rigGroup).append(", ")
            }
            sb.append("\"sensor_timestamp_ns\": ").append(e.timestampNs).append(", ")
            sb.append("\"width\": ").append(e.width).append(", ")
            sb.append("\"height\": ").append(e.height).append(", ")
            if (e.focusDiopters.isFinite() && e.focusDiopters >= 0f) {
                sb.append("\"focus_d\": ").append(String.format(Locale.US, "%.4f", e.focusDiopters)).append(", ")
                if (e.cameraIndex == 0 && focusModel != null && cam0Ref != null &&
                    cam0Ref.width > 0 && cam0Ref.height > 0 && e.width > 0 && e.height > 0
                ) {
                    val sx = e.width.toDouble() / cam0Ref.width.toDouble()
                    val sy = e.height.toDouble() / cam0Ref.height.toDouble()
                    val fc = focusModel.correctionAt(e.focusDiopters.toDouble(), e.width, e.height)
                    val fxI = cam0Ref.fx * sx * fc.fxScale
                    val fyI = cam0Ref.fy * sy * fc.fyScale
                    val cxI = (cam0Ref.cx + 0.5) * sx - 0.5 + fc.dCxPx
                    val cyI = (cam0Ref.cy + 0.5) * sy - 0.5 + fc.dCyPx
                    if (fxI.isFinite() && fyI.isFinite() && cxI.isFinite() && cyI.isFinite()) {
                        sb.append("\"fx\": ").append(String.format(Locale.US, "%.4f", fxI)).append(", ")
                        sb.append("\"fy\": ").append(String.format(Locale.US, "%.4f", fyI)).append(", ")
                        sb.append("\"cx\": ").append(String.format(Locale.US, "%.4f", cxI)).append(", ")
                        sb.append("\"cy\": ").append(String.format(Locale.US, "%.4f", cyI)).append(", ")
                    }
                }
            }
            if (e.rollingShutterSkewNs > 0L) {
                sb.append("\"rolling_shutter_skew_ns\": ").append(e.rollingShutterSkewNs).append(", ")
            }
            if (e.exposureNs > 0L) {
                sb.append("\"exposure_ns\": ").append(e.exposureNs).append(", ")
            }
            if (e.iso > 0) {
                sb.append("\"iso\": ").append(e.iso).append(", ")
            }
            if (e.sharpness.isFinite() && e.sharpness > 0f) {
                sb.append("\"sharpness\": ").append(String.format(Locale.US, "%.2f", e.sharpness)).append(", ")
            }
            if (e.pixelSmearPx.isFinite()) {
                sb.append("\"pixel_smear_px\": ").append(String.format(Locale.US, "%.2f", e.pixelSmearPx)).append(", ")
            }
            if (e.aeLocked) {
                sb.append("\"ae_locked\": true, ")
            }
            if (e.captureSource.isNotEmpty() && e.captureSource != "hd_jpeg") {
                sb.append("\"capture_source\": ").append(esc(e.captureSource)).append(", ")
            }
            val om = e.omegaCam
            if (om != null && om.size == 3) {
                sb.append("\"omega_cam\": [")
                    .append(String.format(Locale.US, "%.6f", om[0])).append(", ")
                    .append(String.format(Locale.US, "%.6f", om[1])).append(", ")
                    .append(String.format(Locale.US, "%.6f", om[2])).append("], ")
            }
            sb.append("\"vio_pose16\": ")
            val vp = e.vioPose16
            if (vp != null && vp.size == 16) {
                sb.append(esc(vp.joinToString(" ")))
            } else {
                sb.append("null")
            }
            sb.append(if (idx + 1 < snap.size) "},\n" else "}\n")
        }
        sb.append("  ]\n}\n")
        val out = File(targetDir, MANIFEST_NAME)
        out.writeText(sb.toString())
        return out
    }

    /**
     * Migrates staged Pre-Scan photos (and optional masks) into [targetDir], writes `splat_session.json`
     * stamped with `targetDir.name`, and deletes the temporary staging directory when distinct.
     */
    fun migratePhotosAndWriteManifest(
        targetDir: File,
        cameraId: String,
        calibratedIntrinsicsJson: String? = null,
        mode: String = "fused",
        markerSizeMm: Double = 0.0,
        trackingMode: String = "off",
        cameras: List<CameraSpec> = emptyList(),
        focusModel: FocusIntrinsicsModel? = null,
    ): File {
        val sameDir = runCatching { targetDir.canonicalFile == sessionDir.canonicalFile }.getOrDefault(false)
        if (!sameDir) {
            fun moveDirContents(srcDir: File, dstDir: File) {
                if (!srcDir.isDirectory) return
                val children = srcDir.listFiles() ?: return
                if (children.isEmpty()) return
                dstDir.mkdirs()
                for (f in children) {
                    if (!f.isFile) continue
                    val dst = File(dstDir, f.name)
                    if (!f.renameTo(dst)) {
                        f.copyTo(dst, overwrite = true)
                        f.delete()
                    }
                }
            }
            moveDirContents(photosDir, File(targetDir, "splat_photos"))
            moveDirContents(masksDir, File(targetDir, "masks"))
        }
        val manifest = writeManifest(
            cameraId = cameraId,
            calibratedIntrinsicsJson = calibratedIntrinsicsJson,
            mode = mode,
            markerSizeMm = markerSizeMm,
            trackingMode = trackingMode,
            cameras = cameras,
            focusModel = focusModel,
            targetDir = targetDir,
        )
        if (!sameDir) {
            runCatching { sessionDir.deleteRecursively() }
        }
        return manifest
    }

    private fun poseSeparated(a: RigidPose, b: RigidPose, minDistM: Double, minRotDeg: Double): Boolean {
        val c0 = b.cameraCentre()
        val c1 = a.cameraCentre()
        val dx = c1[0] - c0[0]
        val dy = c1[1] - c0[1]
        val dz = c1[2] - c0[2]
        val dist = sqrt(dx * dx + dy * dy + dz * dz)
        if (dist >= minDistM) return true
        return rotationAngleDeg(b.r, a.r) >= minRotDeg
    }

    /** True iff [candidate] is separated by >= [minDistM] OR >= [minRotDeg] from EVERY pose in [existing]. */
    private fun isNovelPose(
        candidate: RigidPose,
        existing: List<RigidPose>,
        minDistM: Double,
        minRotDeg: Double,
    ): Boolean {
        for (i in existing.indices) {
            if (!poseSeparated(candidate, existing[i], minDistM, minRotDeg)) return false
        }
        return true
    }

    private fun rotationAngleDeg(ra: DoubleArray, rb: DoubleArray): Double {
        var tr = 0.0
        for (i in 0 until 9) tr += ra[i] * rb[i]
        return Math.toDegrees(acos(((tr - 1.0) * 0.5).coerceIn(-1.0, 1.0)))
    }

    companion object {
        const val MANIFEST_NAME = "splat_session.json"
        const val DEFAULT_MAX_PHOTOS = 120
        const val DEFAULT_MIN_DIST_M = 0.045
        const val DEFAULT_MIN_ROT_DEG = 10.0
        const val DEFAULT_FALLBACK_INTERVAL_MS = 950L
        const val DEFAULT_MIN_INTERVAL_MS = 380L
        const val DEFAULT_MAX_SPEED_MS = 0.20
        const val DEFAULT_MAX_OMEGA_DEG_S = 25.0
        const val DEFAULT_MAX_SMEAR_PX = 1.5
        const val DEFAULT_MIN_SHARPNESS_RATIO = 0.32f
        private const val STILL_TIMEOUT_MS = 2500L

        /**
         * Distance-adaptive chord spacing around a subject at [targetDistM] metres:
         * `chord = 2 * d * sin(angle / 2)`, clamped to `[3.5 cm, 35 cm]` so tabletop parts
         * get crisp dense spacing while larger objects/scenes don't exhaust photo budget early.
         */
        fun computeAdaptiveMinDistM(targetDistM: Double, targetAngleDeg: Double = DEFAULT_MIN_ROT_DEG): Double {
            if (!targetDistM.isFinite() || targetDistM <= 0.05) return DEFAULT_MIN_DIST_M
            val angRad = Math.toRadians(targetAngleDeg.coerceIn(4.0, 30.0))
            val chord = 2.0 * targetDistM * kotlin.math.sin(angRad * 0.5)
            return chord.coerceIn(0.035, 0.35)
        }
    }
}
