package com.tomppi.splatproto

import android.content.Context
import android.graphics.BitmapFactory
import com.rawmechatronics.easyscanner.AppSettings
import com.rawmechatronics.easyscanner.LaserCnnPostProcessor
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.file.Files
import java.util.Locale

/**
 * Imports an EasyScanner hybrid session into a splat Scan.
 *
 * The fusion session already contains a 640x480 analysis JPEG for every
 * recorded frame (TrackerRecorder's fNNNNN.jpg) next to that frame's laser
 * file, timestamp and board/VIO pose in frames.csv. Those are the photo
 * keyframes; the separate photos/ folder is the old full-sensor still path and
 * is only used for legacy sessions without frame JPEGs.
 */
object EasyScanImport {
    private const val MAX_KEYFRAMES = 50
    internal const val MAX_SPLAT_KEYFRAMES = 240
    class Result(
        val scan: Scan,
        val images: Int,
        val skipped: Int,
        val laserFrames: Int,
        val splatOnly: Boolean = false,
        val kind: ScanKind = if (splatOnly) ScanKind.SPLAT_ONLY else ScanKind.FUSED,
        val imageWidth: Int = 0,
        val imageHeight: Int = 0,
        val markerSizeMm: Double = 0.0,
        val trackingMode: String = "off",
        val cnnSummary: String? = null,
    )

    private fun readSessionMarkerMeta(sessionDir: File, splatDoc: JSONObject? = null): Pair<Double, String> {
        var markerMm = splatDoc?.optDouble("marker_size_mm", 0.0)?.takeIf { it.isFinite() && it > 0.0 } ?: 0.0
        var trackMode = splatDoc?.optString("tracking_mode", "")?.takeIf { it.isNotBlank() } ?: ""
        val metaFile = File(sessionDir, "meta.json")
        if (metaFile.isFile) {
            runCatching {
                val m = JSONObject(metaFile.readText())
                if (markerMm <= 0.0) {
                    val v = m.optDouble("marker_size_mm", 0.0)
                    if (v.isFinite() && v > 0.0) markerMm = v
                }
                if (trackMode.isEmpty()) {
                    trackMode = m.optString("tracking_mode", "")
                }
            }
        }
        return markerMm to trackMode.ifBlank { "off" }
    }

    fun import(
        ctx: Context,
        sessionDir: File,
        onStatus: ((String) -> Unit)? = null,
    ): Result {
        // Optional Hexagon HTP NPU CNN laser stripe segmentation post-processing for Fusion Pass 2.
        var cnnSummary: String? = null
        val useCnn = runCatching { AppSettings.load(ctx).laserCnnPostProcess }.getOrDefault(true)
        if (useCnn && File(sessionDir, LaserCnnPostProcessor.INPUT_IMG_DIR_NAME).isDirectory) {
            val cnnRes = runCatching {
                LaserCnnPostProcessor.refineSession(ctx.applicationContext ?: ctx, sessionDir) { done, total, backend ->
                    onStatus?.invoke("CNN stripe segmentation ($backend): $done / $total frames…")
                }
            }.getOrNull()
            cnnSummary = cnnRes?.summary()
        }

        val splatManifest = File(sessionDir, "splat_session.json")
        if (splatManifest.isFile) {
            val hybrid = HybridSession.load(sessionDir)
            val hasLaser = hybrid.frames.any { it.laser != null && it.laserPoints > 0 }
            return if (hasLaser) {
                importHighResFused(ctx, sessionDir, splatManifest, hybrid, cnnSummary)
            } else {
                importSplatOnly(ctx, sessionDir, splatManifest)
            }
        }
        val sessionFile = sessionDir.resolve("session.json")
        val session = if (sessionFile.isFile) runCatching { JSONObject(sessionFile.readText()) }.getOrNull() else null
        val hybrid = HybridSession.load(sessionDir)
        val allFrameRows = hybrid.frames.filter { it.jpeg != null }
        val jpegSize = allFrameRows.firstOrNull()?.jpeg?.let { probeJpeg(it) }

        val (base, cameraId) = resolveIntrinsics(ctx, sessionDir, session, jpegSize)
        val intr = if (jpegSize != null && base.width > 0 && base.height > 0 &&
            (jpegSize.first != base.width || jpegSize.second != base.height)
        ) {
            val sx = jpegSize.first.toDouble() / base.width
            val sy = jpegSize.second.toDouble() / base.height
            Intrinsics(
                jpegSize.first, jpegSize.second,
                base.fx * sx, base.fy * sy,
                (base.cx + 0.5) * sx - 0.5, (base.cy + 0.5) * sy - 0.5,
                base.k1, base.k2, base.p1, base.p2, base.k3, base.calibrated,
            )
        } else {
            base
        }

        // Uniformly decimate photo keyframes to MAX_KEYFRAMES so SfM/MVS and Cross3DGS stay fast
        // even on long 10 fps EasyScanner recordings, while keeping 100% of laser frames below.
        val frameRows = if (allFrameRows.size > MAX_KEYFRAMES) {
            val out = ArrayList<HybridSession.Frame>(MAX_KEYFRAMES)
            for (k in 0 until MAX_KEYFRAMES) {
                val idx = ((k.toDouble() * (allFrameRows.size - 1)) / (MAX_KEYFRAMES - 1)).toInt()
                out.add(allFrameRows[idx])
            }
            out
        } else allFrameRows

        val hybridRows = ArrayList<JSONObject>()
        val scan = ScanStore.create(ctx)
        val images = ArrayList<ScanImage>()
        var skipped = 0

        if (frameRows.isNotEmpty()) {
            for (f in frameRows) {
                val src = f.jpeg ?: continue
                if (!src.isFile || src.length() == 0L) { skipped++; continue }
                val name = src.name
                val dst = File(scan.imagesDir, name)
                if (!dst.exists()) linkOrCopy(src, dst)
                val framePose = f.vioPose ?: f.boardPose?.let { boardPoseMmToMetres(it) }
                images += ScanImage(name, 0, -1, floatArrayOf(0f, 0f, 0f), f.timestampNs,
                    0L, 0, 0f, false, 0L, null, framePose)
                var laserRel: String? = null
                if (f.laser != null) {
                    val ldir = File(scan.dir, "hybrid/laser").apply { mkdirs() }
                    val ldst = File(ldir, "f%05d.f32".format(Locale.US, f.index))
                    if (!ldst.exists()) linkOrCopy(f.laser, ldst)
                    laserRel = ldst.relativeTo(scan.dir).path.replace(File.separatorChar, '/')
                }
                hybridRows += JSONObject()
                    .put("file", name)
                    .put("sensor_timestamp_ns", f.timestampNs)
                    .put("frame", f.index)
                    .put("time_gap_ns", 0L)
                    .put("laser", laserRel ?: JSONObject.NULL)
                    .put("laser_points", f.laserPoints)
                    .put("board_pose16", f.boardPose?.joinToString(" ") ?: JSONObject.NULL)
                    .put("vio_pose16", f.vioPose?.joinToString(" ") ?: JSONObject.NULL)
                    .put("image_pose16", f.boardPose?.joinToString(" ") ?: JSONObject.NULL)
            }
        } else {
            // Legacy fallback: full-sensor stills from photos.jsonl.
            val rows = ArrayList<JSONObject>()
            val jsonl = File(sessionDir, "photos.jsonl")
            if (jsonl.exists()) {
                jsonl.forEachLine { line ->
                    if (line.isNotBlank()) runCatching { rows += JSONObject(line) }
                }
            }
            val hasAnyLaser = hybrid.frames.any { it.laser != null && it.laserPoints > 0 }
            if (rows.isEmpty() && !hasAnyLaser) error("no photos.jsonl rows and no frame JPEGs")
            for (row in rows) {
                val rel = row.optString("file", "")
                if (rel.isEmpty()) { skipped++; continue }
                val src = File(sessionDir, rel)
                if (!src.isFile || src.length() == 0L) { skipped++; continue }
                val name = src.name
                val dst = File(scan.imagesDir, name)
                if (!dst.exists()) linkOrCopy(src, dst)
                val ts = row.optLong("sensor_timestamp_ns", 0L)
                val q = row.optJSONObject("pose")?.optJSONArray("q_wxyz")
                val t = row.optJSONObject("pose")?.optJSONArray("t_mm")
                var vio: DoubleArray? = null
                if (q != null && q.length() == 4 && t != null && t.length() == 3) {
                    val qw = q.getDouble(0); val qx = q.getDouble(1); val qy = q.getDouble(2); val qz = q.getDouble(3)
                    val r = doubleArrayOf(
                        1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw),
                        2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw),
                        2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy))
                    vio = DoubleArray(16)
                    for (i in 0..2) for (j in 0..2) vio[i * 4 + j] = r[i * 3 + j]
                    vio[3] = t.getDouble(0) / 1000.0
                    vio[7] = t.getDouble(1) / 1000.0
                    vio[11] = t.getDouble(2) / 1000.0
                    vio[15] = 1.0
                }
                images += ScanImage(name, 0, -1, floatArrayOf(0f, 0f, 0f), ts,
                    0L, 0, 0f, false, 0L, null, vio)
                val near = hybrid.nearest(ts)
                var laserRel: String? = null
                if (near != null && near.frame.laser != null) {
                    val ldir = File(scan.dir, "hybrid/laser").apply { mkdirs() }
                    val ldst = File(ldir, name.removeSuffix(".jpg") + ".f32")
                    if (!ldst.exists()) linkOrCopy(near.frame.laser, ldst)
                    laserRel = ldst.relativeTo(scan.dir).path.replace(File.separatorChar, '/')
                }
                hybridRows += JSONObject()
                    .put("file", name)
                    .put("sensor_timestamp_ns", ts)
                    .put("frame", near?.frame?.index ?: -1)
                    .put("time_gap_ns", near?.gapNs ?: 0L)
                    .put("laser", laserRel ?: JSONObject.NULL)
                    .put("laser_points", near?.frame?.laserPoints ?: 0)
                    .put("board_pose16", near?.frame?.boardPose?.joinToString(" ") ?: JSONObject.NULL)
                    .put("vio_pose16", near?.frame?.vioPose?.joinToString(" ") ?: JSONObject.NULL)
                    .put("image_pose16", vio?.joinToString(" ") ?: JSONObject.NULL)
            }
        }

        // Laser is geometric data: keep every analysis frame, even frames that
        // have no 640x480 JPEG. The images stay the appearance keyframes.
        val laserRows = ArrayList<JSONObject>()
        var laserFramesWithPoints = 0
        for (f in hybrid.frames) {
            var laserRel: String? = null
            if (f.laser != null && f.laserPoints > 0) {
                val ldir = File(scan.dir, "hybrid/laser").apply { mkdirs() }
                val ldst = File(ldir, "f%05d.f32".format(Locale.US, f.index))
                if (!ldst.exists()) linkOrCopy(f.laser, ldst)
                laserRel = ldst.relativeTo(scan.dir).path.replace(File.separatorChar, '/')
                laserFramesWithPoints++
            }
            laserRows += JSONObject()
                .put("frame", f.index)
                .put("sensor_timestamp_ns", f.timestampNs)
                .put("laser", laserRel ?: JSONObject.NULL)
                .put("laser_points", f.laserPoints)
                .put("board_pose16", f.boardPose?.joinToString(" ") ?: JSONObject.NULL)
                .put("vio_pose16", f.vioPose?.joinToString(" ") ?: JSONObject.NULL)
                .apply { if (f.focusDiopters.isFinite()) put("focus_d", f.focusDiopters) }
        }
        val laserOnlyMeta = runCatching {
            val mf = File(sessionDir, "meta.json")
            mf.isFile && JSONObject(mf.readText()).optString("kind", "") == "laser_only_scan"
        }.getOrDefault(false)
        if (images.isEmpty()) {
            if (laserFramesWithPoints > 0 || laserOnlyMeta) {
                val exportsDir = File(scan.dir, "exports").apply { mkdirs() }
                File(sessionDir, "laser-only.ply").takeIf { it.isFile && it.length() > 0L }?.let { src ->
                    val dst = File(exportsDir, "laser-only.ply")
                    if (!dst.exists()) linkOrCopy(src, dst)
                }
                File(ctx.filesDir, "scans/laser-only-${sessionDir.name}.stl").takeIf { it.isFile && it.length() > 84L }?.let { src ->
                    val dst = File(exportsDir, "laser-only.stl")
                    if (!dst.exists()) linkOrCopy(src, dst)
                }
                val (markerMm, trackMode) = readSessionMarkerMeta(sessionDir)
                val cam = ScanCamera(0, "EasyScanner Laser", cameraId, null, 0, intr, null)
                scan.write(listOf(cam), emptyList())
                val meta = JSONObject(scan.meta.readText())
                meta.put("source", "easyscan_laser")
                meta.put("mode", ScanKind.LASER_ONLY.wire)
                meta.put("sourceSession", sessionDir.name)
                meta.put("trackingMode", trackMode)
                if (markerMm > 0.0) meta.put("markerSizeMm", markerMm)
                session?.optJSONObject("board")?.let { meta.put("board", it) }
                scan.meta.writeText(meta.toString(1))
                if (hybrid.frames.isNotEmpty()) writeHybridSidecar(scan, sessionDir, hybrid, hybridRows, laserRows)
                copySessionRoiExtras(sessionDir, scan)
                return Result(
                    scan = scan,
                    images = 0,
                    skipped = skipped,
                    laserFrames = laserFramesWithPoints,
                    splatOnly = false,
                    kind = ScanKind.LASER_ONLY,
                    imageWidth = intr.width,
                    imageHeight = intr.height,
                    markerSizeMm = markerMm,
                    trackingMode = trackMode,
                    cnnSummary = cnnSummary,
                )
            }
            error("no readable photos or frame JPEGs")
        }
        val resolvedKind = if (laserFramesWithPoints > 0) ScanKind.FUSED else ScanKind.SPLAT_ONLY
        val (markerMm, trackMode) = readSessionMarkerMeta(sessionDir)
        val cam = ScanCamera(0, "EasyScanner", cameraId, null, 0, intr, null)
        scan.write(listOf(cam), images)
        val meta = JSONObject(scan.meta.readText())
        meta.put("source", if (resolvedKind == ScanKind.FUSED) "easyscan" else "easyscan_splat")
        meta.put("mode", resolvedKind.wire)
        meta.put("sourceSession", sessionDir.name)
        meta.put("trackingMode", trackMode)
        if (markerMm > 0.0) meta.put("markerSizeMm", markerMm)
        session?.optJSONObject("board")?.let { meta.put("board", it) }
        scan.meta.writeText(meta.toString(1))
        if (resolvedKind == ScanKind.FUSED && hybrid.frames.isNotEmpty()) {
            writeHybridSidecar(scan, sessionDir, hybrid, hybridRows, laserRows)
        }
        copySessionRoiExtras(sessionDir, scan)
        return Result(
            scan = scan,
            images = images.size,
            skipped = skipped,
            laserFrames = laserFramesWithPoints,
            splatOnly = resolvedKind == ScanKind.SPLAT_ONLY,
            kind = resolvedKind,
            imageWidth = intr.width,
            imageHeight = intr.height,
            markerSizeMm = markerMm,
            trackingMode = trackMode,
            cnnSummary = cnnSummary,
        )
    }

    /**
     * Imports a high-resolution Fusion session containing BOTH Camera2 HD stills
     * (`splat_session.json` + `splat_photos/`) AND full-rate 20-30 Hz laser sweeps
     * (`frames.csv` + `laser/fNNNNN.f32`).
     */
    private fun importHighResFused(
        ctx: Context,
        sessionDir: File,
        manifestFile: File,
        hybrid: HybridSession,
        cnnSummary: String? = null,
    ): Result {
        val doc = JSONObject(manifestFile.readText())
        val rawArr = doc.optJSONArray("images") ?: error("splat_session.json has no images")
        val allEntries = ArrayList<JSONObject>(rawArr.length())
        for (i in 0 until rawArr.length()) {
            rawArr.optJSONObject(i)?.let { allEntries.add(it) }
        }
        if (allEntries.isEmpty()) error("No high-res photos in Fusion session")

        val chosen = selectSplatEntries(allEntries, MAX_SPLAT_KEYFRAMES)
        val scanCameras = resolveMultiCameras(ctx, doc, sessionDir, chosen, "EasyScanner HD Fusion")
        val primaryIntr = scanCameras.first().intr

        val sessionFile = sessionDir.resolve("session.json")
        val session = if (sessionFile.isFile) runCatching { JSONObject(sessionFile.readText()) }.getOrNull() else null

        val scan = ScanStore.create(ctx)
        val images = ArrayList<ScanImage>(chosen.size)
        val hybridRows = ArrayList<JSONObject>(chosen.size)
        var skipped = 0
        val ldir = File(scan.dir, "hybrid/laser").apply { mkdirs() }
        val validCamIndices = scanCameras.map { it.index }.toSet()

        for (row in chosen) {
            val rel = row.optString("file", "")
            if (rel.isEmpty()) { skipped++; continue }
            val src = File(sessionDir, rel)
            if (!src.isFile || src.length() == 0L) { skipped++; continue }
            val name = src.name
            val dst = File(scan.imagesDir, name)
            if (!dst.exists()) linkOrCopy(src, dst)
            val camIdx = row.optInt("camera", 0).let { if (it in validCamIndices) it else 0 }
            val rigIdx = row.optInt("rig", -1)
            val ts = row.optLong("sensor_timestamp_ns", 0L)
            val rsSkewNs = row.optLong("rolling_shutter_skew_ns", 0L).coerceAtLeast(0L)
            val omegaCam = parseFloat3(row.optJSONArray("omega_cam"))
            val stillVio = parsePose16(row.optString("vio_pose16", ""))
            val near = if (camIdx == 0) hybrid.nearest(ts, toleranceNs = 250_000_000L) else null
            val matchedVio = stillVio ?: near?.frame?.vioPose
            val focusD: Float = row.optDouble("focus_d", Double.NaN).takeIf { it.isFinite() && it >= 0.0 }?.toFloat()
                ?: near?.frame?.focusDiopters?.takeIf { it.isFinite() && it >= 0.0 }?.toFloat()
                ?: 0f
            val rowFx = row.optDouble("fx", Double.NaN)
            val rowFy = row.optDouble("fy", Double.NaN)
            val rowCx = row.optDouble("cx", Double.NaN)
            val rowCy = row.optDouble("cy", Double.NaN)
            val expNs = row.optLong("exposure_ns", 0L).coerceAtLeast(0L)
            val iso = row.optInt("iso", 0).coerceAtLeast(0)
            val sharp = row.optDouble("sharpness", Double.NaN).toFloat()
            val smear = row.optDouble("pixel_smear_px", Double.NaN).toFloat()
            val aeLock = row.optBoolean("ae_locked", false)
            val capSrc = row.optString("capture_source", "hd_jpeg").ifBlank { "hd_jpeg" }
            images += ScanImage(
                name, camIdx, rigIdx, floatArrayOf(0f, 0f, 0f), ts, expNs, iso, focusD, false,
                rsSkewNs, omegaCam, matchedVio, rowFx, rowFy, rowCx, rowCy,
                sharp, smear, aeLock, capSrc,
            )
            if (camIdx == 0) {
                var laserRel: String? = null
                val nf = near?.frame
                if (nf != null && nf.laser != null && nf.laserPoints > 0) {
                    val ldst = File(ldir, "f%05d.f32".format(Locale.US, nf.index))
                    if (!ldst.exists()) linkOrCopy(nf.laser, ldst)
                    laserRel = ldst.relativeTo(scan.dir).path.replace(File.separatorChar, '/')
                }
                hybridRows += JSONObject()
                    .put("file", name)
                    .put("sensor_timestamp_ns", if (ts > 0L) ts else (nf?.timestampNs ?: 0L))
                    .put("frame", nf?.index ?: -1)
                    .put("time_gap_ns", near?.gapNs ?: 0L)
                    .put("laser", laserRel ?: JSONObject.NULL)
                    .put("laser_points", nf?.laserPoints ?: 0)
                    .put("board_pose16", nf?.boardPose?.joinToString(" ") ?: JSONObject.NULL)
                    .put("vio_pose16", matchedVio?.joinToString(" ") ?: JSONObject.NULL)
                    .put("image_pose16", nf?.boardPose?.joinToString(" ") ?: JSONObject.NULL)
            }
        }
        if (images.isEmpty()) error("No readable high-res photos in Fusion session")

        val laserRows = ArrayList<JSONObject>(hybrid.frames.size)
        var laserFramesWithPoints = 0
        for (f in hybrid.frames) {
            var laserRel: String? = null
            if (f.laser != null && f.laserPoints > 0) {
                val ldst = File(ldir, "f%05d.f32".format(Locale.US, f.index))
                if (!ldst.exists()) linkOrCopy(f.laser, ldst)
                laserRel = ldst.relativeTo(scan.dir).path.replace(File.separatorChar, '/')
                laserFramesWithPoints++
            }
            laserRows += JSONObject()
                .put("frame", f.index)
                .put("sensor_timestamp_ns", f.timestampNs)
                .put("laser", laserRel ?: JSONObject.NULL)
                .put("laser_points", f.laserPoints)
                .put("board_pose16", f.boardPose?.joinToString(" ") ?: JSONObject.NULL)
                .put("vio_pose16", f.vioPose?.joinToString(" ") ?: JSONObject.NULL)
                .apply { if (f.focusDiopters.isFinite()) put("focus_d", f.focusDiopters) }
        }

        val (markerMm, trackMode) = readSessionMarkerMeta(sessionDir, doc)
        scan.write(scanCameras, images)
        val meta = JSONObject(scan.meta.readText())
        meta.put("source", "easyscan_fused_hd")
        meta.put("mode", ScanKind.FUSED.wire)
        meta.put("sourceSession", sessionDir.name)
        if (doc.optBoolean("photometry_locked", false)) meta.put("photometryLocked", true)
        val domeCov = doc.optInt("dome_covered_cells", 0)
        if (domeCov > 0) meta.put("domeCoveredCells", domeCov)
        val rejBlur = doc.optInt("rejected_blurry", 0)
        if (rejBlur > 0) meta.put("rejectedBlurry", rejBlur)
        meta.put("trackingMode", trackMode)
        if (markerMm > 0.0) meta.put("markerSizeMm", markerMm)
        session?.optJSONObject("board")?.let { meta.put("board", it) }
        scan.meta.writeText(meta.toString(1))
        writeHybridSidecar(scan, sessionDir, hybrid, hybridRows, laserRows)
        copyStereoExtras(sessionDir, scan, images)
        return Result(
            scan = scan,
            images = images.size,
            skipped = skipped,
            laserFrames = laserFramesWithPoints,
            splatOnly = false,
            kind = ScanKind.FUSED,
            imageWidth = primaryIntr.width,
            imageHeight = primaryIntr.height,
            markerSizeMm = markerMm,
            trackingMode = trackMode,
            cnnSummary = cnnSummary,
        )
    }

    /** Imports a high-resolution EasyScanner Splat-Only session (`splat_session.json` + `splat_photos/`). */
    private fun importSplatOnly(ctx: Context, sessionDir: File, manifestFile: File): Result {
        val doc = JSONObject(manifestFile.readText())
        val rawArr = doc.optJSONArray("images") ?: error("splat_session.json has no images")
        val allEntries = ArrayList<JSONObject>(rawArr.length())
        for (i in 0 until rawArr.length()) {
            rawArr.optJSONObject(i)?.let { allEntries.add(it) }
        }
        if (allEntries.isEmpty()) error("No high-res photos in Splat session")

        val chosen = selectSplatEntries(allEntries, MAX_SPLAT_KEYFRAMES)
        val scanCameras = resolveMultiCameras(ctx, doc, sessionDir, chosen, "EasyScanner Splat")
        val primaryIntr = scanCameras.first().intr
        val validCamIndices = scanCameras.map { it.index }.toSet()

        val scan = ScanStore.create(ctx)
        val images = ArrayList<ScanImage>(chosen.size)
        var skipped = 0
        for (row in chosen) {
            val rel = row.optString("file", "")
            if (rel.isEmpty()) { skipped++; continue }
            val src = File(sessionDir, rel)
            if (!src.isFile || src.length() == 0L) { skipped++; continue }
            val name = src.name
            val dst = File(scan.imagesDir, name)
            if (!dst.exists()) linkOrCopy(src, dst)
            val camIdx = row.optInt("camera", 0).let { if (it in validCamIndices) it else 0 }
            val rigIdx = row.optInt("rig", -1)
            val ts = row.optLong("sensor_timestamp_ns", 0L)
            val rsSkewNs = row.optLong("rolling_shutter_skew_ns", 0L).coerceAtLeast(0L)
            val omegaCam = parseFloat3(row.optJSONArray("omega_cam"))
            val vioPose = parsePose16(row.optString("vio_pose16", ""))
            val focusD = row.optDouble("focus_d", Double.NaN).takeIf { it.isFinite() && it >= 0.0 }?.toFloat() ?: 0f
            val rowFx = row.optDouble("fx", Double.NaN)
            val rowFy = row.optDouble("fy", Double.NaN)
            val rowCx = row.optDouble("cx", Double.NaN)
            val rowCy = row.optDouble("cy", Double.NaN)
            val expNs = row.optLong("exposure_ns", 0L).coerceAtLeast(0L)
            val iso = row.optInt("iso", 0).coerceAtLeast(0)
            val sharp = row.optDouble("sharpness", Double.NaN).toFloat()
            val smear = row.optDouble("pixel_smear_px", Double.NaN).toFloat()
            val aeLock = row.optBoolean("ae_locked", false)
            val capSrc = row.optString("capture_source", "hd_jpeg").ifBlank { "hd_jpeg" }
            images += ScanImage(
                name, camIdx, rigIdx, floatArrayOf(0f, 0f, 0f), ts, expNs, iso, focusD, false,
                rsSkewNs, omegaCam, vioPose, rowFx, rowFy, rowCx, rowCy,
                sharp, smear, aeLock, capSrc,
            )
        }
        if (images.isEmpty()) error("No readable high-res photos in Splat session")

        val (markerMm, trackMode) = readSessionMarkerMeta(sessionDir, doc)
        scan.write(scanCameras, images)
        val meta = JSONObject(scan.meta.readText())
        meta.put("source", "easyscan_splat")
        meta.put("mode", "splat_only")
        meta.put("sourceSession", sessionDir.name)
        meta.put("trackingMode", trackMode)
        if (markerMm > 0.0) meta.put("markerSizeMm", markerMm)
        if (doc.optBoolean("photometry_locked", false)) meta.put("photometryLocked", true)
        val domeCov = doc.optInt("dome_covered_cells", 0)
        if (domeCov > 0) meta.put("domeCoveredCells", domeCov)
        val rejBlur = doc.optInt("rejected_blurry", 0)
        if (rejBlur > 0) meta.put("rejectedBlurry", rejBlur)
        scan.meta.writeText(meta.toString(1))
        copyStereoExtras(sessionDir, scan, images)
        return Result(
            scan = scan,
            images = images.size,
            skipped = skipped,
            laserFrames = 0,
            splatOnly = true,
            imageWidth = primaryIntr.width,
            imageHeight = primaryIntr.height,
            markerSizeMm = markerMm,
            trackingMode = trackMode,
        )
    }

    /**
     * Copies session-level 3D ROI artifacts (`rough_mesh.ply`, `scan_box.json`) into `scan.dir`
     * when present so `NpuMasker` (root-free GrabCut projection) and `PcDatasetExporter` can
     * consume them directly.
     */
    internal fun copySessionRoiExtras(sessionDir: File, scan: Scan) {
        val srcRough = File(sessionDir, "rough_mesh.ply")
        if (srcRough.isFile && srcRough.length() > 32L) {
            val dstRough = File(scan.dir, "rough_mesh.ply")
            if (!dstRough.exists()) linkOrCopy(srcRough, dstRough)
        }
        val srcBox = File(sessionDir, "scan_box.json")
        if (srcBox.isFile && srcBox.length() > 2L) {
            val dstBox = File(scan.dir, "scan_box.json")
            if (!dstBox.exists()) linkOrCopy(srcBox, dstBox)
        }
        // Copy VIO loop-closure diagnostics, BA 3D landmarks, focus-breathing curve, and LaserCNN report so
        // ReconstructionService, LaserMvsFusion, and PcDatasetExporter see full capture provenance.
        for (extra in listOf("vio_loop_report.json", "vio_loop_trace.bin", "wide_focus_curve.json", "ba_object_points.ply")) {
            val src = File(sessionDir, extra)
            if (src.isFile && src.length() > 0L) {
                val dst = File(scan.dir, extra)
                if (!dst.exists()) linkOrCopy(src, dst)
            }
        }
        val srcCnnReport = File(sessionDir, "laser_cnn/report.json")
        if (srcCnnReport.isFile && srcCnnReport.length() > 2L) {
            val dstCnnDir = File(scan.dir, "laser_cnn").apply { mkdirs() }
            val dstCnn = File(dstCnnDir, "report.json")
            if (!dstCnn.exists()) linkOrCopy(srcCnnReport, dstCnn)
        }
    }

    /** Copies any pre-captured CREStereo foreground masks (`masks/<name>.png`), `stereo_init.ply`, and ROI extras. */
    private fun copyStereoExtras(sessionDir: File, scan: Scan, images: List<ScanImage>) {
        val srcMasks = File(sessionDir, "masks")
        if (srcMasks.isDirectory) {
            val dstMasks = File(scan.dir, "masks")
            var copied = 0
            for (img in images) {
                val src = File(srcMasks, "${img.file}.png")
                if (src.isFile && src.length() > 0L) {
                    if (!dstMasks.exists()) dstMasks.mkdirs()
                    val dst = File(dstMasks, src.name)
                    if (!dst.exists()) linkOrCopy(src, dst)
                    copied++
                }
            }
            if (copied > 0) {
                android.util.Log.i("EasyScanImport", "Imported $copied instant CREStereo foreground masks into ${scan.name}")
            }
        }
        val srcSeed = File(sessionDir, "stereo_init.ply")
        if (srcSeed.isFile && srcSeed.length() > 64L) {
            val dstSeed = File(scan.dir, "stereo_init.ply")
            if (!dstSeed.exists()) linkOrCopy(srcSeed, dstSeed)
            android.util.Log.i("EasyScanImport", "Imported stereo_init.ply (${srcSeed.length()} bytes) into ${scan.name}")
        }
        copySessionRoiExtras(sessionDir, scan)
    }

    /**
     * Quality-aware decimation of [allEntries] while keeping simultaneous multi-camera rig pairs intact.
     * When `allEntries` exceeds [maxGroups], partitions into [maxGroups] strata and selects the
     * sharpest, lowest-smear entry in each stratum (falling back to uniform spacing when capture
     * telemetry is absent).
     */
    internal fun selectSplatEntries(allEntries: List<JSONObject>, maxGroups: Int): List<JSONObject> {
        if (allEntries.isEmpty() || maxGroups <= 0) return emptyList()
        fun rowQuality(row: JSONObject): Double {
            val sh = row.optDouble("sharpness", Double.NaN)
            if (!sh.isFinite() || sh <= 0.0) return Double.NaN
            val sm = row.optDouble("pixel_smear_px", Double.NaN)
            val smearPenalty = if (sm.isFinite() && sm > 0.0) (1.0 + 0.5 * sm) else 1.0
            return sh / smearPenalty
        }
        fun <T> sampleQualityStratified(items: List<T>, cap: Int, qualityOf: (T) -> Double): List<T> {
            if (cap <= 0 || items.isEmpty()) return emptyList()
            if (items.size <= cap) return items
            if (cap == 1) {
                var best = items.first()
                var bestQ = qualityOf(best)
                for (i in 1 until items.size) {
                    val q = qualityOf(items[i])
                    if (q.isFinite() && (!bestQ.isFinite() || q > bestQ)) { best = items[i]; bestQ = q }
                }
                return listOf(best)
            }
            val picked = ArrayList<T>(cap)
            for (k in 0 until cap) {
                val start = (k * items.size) / cap
                val end = (((k + 1) * items.size) / cap).coerceAtLeast(start + 1).coerceAtMost(items.size)
                var bestIdx = -1
                var bestQ = Double.NEGATIVE_INFINITY
                for (i in start until end) {
                    val q = qualityOf(items[i])
                    if (q.isFinite() && q > bestQ) { bestQ = q; bestIdx = i }
                }
                if (bestIdx >= 0) {
                    picked.add(items[bestIdx])
                } else {
                    val fallbackIdx = ((k.toDouble() * (items.size - 1)) / (cap - 1)).toInt()
                    picked.add(items[fallbackIdx])
                }
            }
            return picked
        }

        val hasRig = allEntries.any { it.optInt("rig", -1) >= 0 }
        if (hasRig) {
            val rigCap = minOf(maxGroups, 120)
            val orderedGroups = LinkedHashMap<Int, MutableList<JSONObject>>()
            val singleIndices = ArrayList<Int>()
            allEntries.forEachIndexed { idx, row ->
                val rg = row.optInt("rig", -1)
                if (rg >= 0) {
                    orderedGroups.getOrPut(rg) { ArrayList(2) }.add(row)
                } else {
                    singleIndices.add(idx)
                }
            }
            val pickedRigKeys = sampleQualityStratified(orderedGroups.keys.toList(), rigCap) { key ->
                val primary = orderedGroups[key]?.firstOrNull { it.optInt("camera", 0) == 0 } ?: orderedGroups[key]?.firstOrNull()
                if (primary != null) rowQuality(primary) else Double.NaN
            }.toHashSet()
            val remSingles = (maxGroups - pickedRigKeys.size).coerceAtLeast(0)
            val pickedSingleIdx = sampleQualityStratified(singleIndices, remSingles) { idx ->
                rowQuality(allEntries[idx])
            }.toHashSet()

            val out = ArrayList<JSONObject>(pickedRigKeys.size * 2 + pickedSingleIdx.size)
            allEntries.forEachIndexed { idx, row ->
                val rg = row.optInt("rig", -1)
                if ((rg >= 0 && rg in pickedRigKeys) || (rg < 0 && idx in pickedSingleIdx)) {
                    out.add(row)
                }
            }
            return out
        }
        return sampleQualityStratified(allEntries, maxGroups, ::rowQuality)
    }

    internal fun boardPoseMmToMetres(poseMm: DoubleArray): DoubleArray? {
        if (poseMm.size < 16) return null
        for (i in 0 until 16) if (!poseMm[i].isFinite()) return null
        val out = poseMm.copyOf(16)
        out[3] /= 1000.0
        out[7] /= 1000.0
        out[11] /= 1000.0
        return out
    }

    private fun resolveMultiCameras(
        ctx: Context,
        doc: JSONObject,
        sessionDir: File,
        chosen: List<JSONObject>,
        defaultLabel: String,
    ): List<ScanCamera> {
        val camsArr = doc.optJSONArray("cameras")
        if (camsArr != null && camsArr.length() > 0) {
            val out = ArrayList<ScanCamera>(camsArr.length())
            for (k in 0 until camsArr.length()) {
                val co = camsArr.optJSONObject(k) ?: continue
                val idx = co.optInt("index", k)
                val firstForCam = chosen.firstNotNullOfOrNull { row ->
                    if (row.optInt("camera", 0) != idx) return@firstNotNullOfOrNull null
                    val rel = row.optString("file", "")
                    if (rel.isNotEmpty()) File(sessionDir, rel).takeIf { it.isFile && it.length() > 0L } else null
                }
                val probed = firstForCam?.let { probeJpeg(it) }
                val baseW = co.optInt("width", probed?.first ?: 1280)
                val baseH = co.optInt("height", probed?.second ?: 960)
                val fx = co.optDouble("fx", 0.0)
                val fy = co.optDouble("fy", 0.0)
                val cx = co.optDouble("cx", baseW * 0.5)
                val cy = co.optDouble("cy", baseH * 0.5)
                val dist = co.optJSONArray("dist")
                fun d(i: Int) = dist?.optDouble(i, 0.0) ?: 0.0
                val rawIntr = if (baseW > 0 && baseH > 0 && fx > 0.0 && fy > 0.0) {
                    Intrinsics(
                        baseW, baseH, fx, fy, cx, cy,
                        d(0), d(1), d(2), d(3), if (dist != null && dist.length() > 4) d(4) else 0.0,
                        co.optBoolean("calibrated", true),
                    )
                } else {
                    val w = probed?.first ?: 1280
                    val h = probed?.second ?: 960
                    val f = maxOf(w, h) * 0.72
                    Intrinsics(w, h, f, f, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, false)
                }
                val scaledIntr = if (probed != null && rawIntr.width > 0 && rawIntr.height > 0 &&
                    (probed.first != rawIntr.width || probed.second != rawIntr.height)
                ) {
                    val sx = probed.first.toDouble() / rawIntr.width
                    val sy = probed.second.toDouble() / rawIntr.height
                    Intrinsics(
                        probed.first, probed.second,
                        rawIntr.fx * sx, rawIntr.fy * sy,
                        (rawIntr.cx + 0.5) * sx - 0.5, (rawIntr.cy + 0.5) * sy - 0.5,
                        rawIntr.k1, rawIntr.k2, rawIntr.p1, rawIntr.p2, rawIntr.k3, rawIntr.calibrated,
                    )
                } else rawIntr
                val lensPos = parseFloat3(co.optJSONArray("lens_position"))
                val label = co.optString("label", "").ifBlank { "$defaultLabel #$idx" }
                val camId = co.optString("camera_id", doc.optString("camera_id", "0")).ifBlank { "0" }
                val physId = co.optString("physical_id", "").takeIf { it.isNotBlank() && !co.isNull("physical_id") }
                out += ScanCamera(idx, label, camId, physId, 0, scaledIntr, lensPos)
            }
            if (out.isNotEmpty()) return out
        }
        val firstFile = chosen.firstNotNullOfOrNull { row ->
            val rel = row.optString("file", "")
            if (rel.isNotEmpty()) File(sessionDir, rel).takeIf { it.isFile && it.length() > 0L } else null
        } ?: error("No readable JPEG files in session")
        val jpegSize = probeJpeg(firstFile) ?: (doc.optInt("width", 1280) to doc.optInt("height", 960))
        val (base, cameraId) = resolveSplatIntrinsics(ctx, doc, jpegSize)
        val intr = if (base.width > 0 && base.height > 0 &&
            (jpegSize.first != base.width || jpegSize.second != base.height)
        ) {
            val sx = jpegSize.first.toDouble() / base.width
            val sy = jpegSize.second.toDouble() / base.height
            Intrinsics(
                jpegSize.first, jpegSize.second,
                base.fx * sx, base.fy * sy,
                (base.cx + 0.5) * sx - 0.5, (base.cy + 0.5) * sy - 0.5,
                base.k1, base.k2, base.p1, base.p2, base.k3, base.calibrated,
            )
        } else base
        return listOf(ScanCamera(0, defaultLabel, cameraId, null, 0, intr, null))
    }

    private fun resolveSplatIntrinsics(
        ctx: Context,
        doc: JSONObject,
        jpegSize: Pair<Int, Int>,
    ): Pair<Intrinsics, String> {
        val camId = doc.optString("camera_id", "0").ifBlank { "0" }
        fun fromJson(o: JSONObject?): Intrinsics? {
            if (o == null) return null
            val w = o.optInt("width", 0)
            val h = o.optInt("height", 0)
            val fx = o.optDouble("fx", 0.0)
            val fy = o.optDouble("fy", 0.0)
            if (w <= 0 || h <= 0 || fx <= 0.0 || fy <= 0.0) return null
            val dist = o.optJSONArray("dist")
            fun d(i: Int) = dist?.optDouble(i, 0.0) ?: 0.0
            return Intrinsics(
                w, h, fx, fy,
                o.optDouble("cx", w * 0.5), o.optDouble("cy", h * 0.5),
                d(0), d(1), d(2), d(3), if (dist != null && dist.length() > 4) d(4) else 0.0,
                o.optBoolean("calibrated", true),
            )
        }
        fromJson(doc.optJSONObject("calibrated_intrinsics"))?.let { return it to camId }
        val liveFile = File(ctx.filesDir, "live_intrinsics.json")
        if (liveFile.isFile) {
            runCatching { fromJson(JSONObject(liveFile.readText())) }.getOrNull()?.let { return it to camId }
        }
        val w = jpegSize.first
        val h = jpegSize.second
        val f = maxOf(w, h) * 0.72
        return Intrinsics(w, h, f, f, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, false) to camId
    }

    private fun parseFloat3(arr: JSONArray?): FloatArray? {
        if (arr == null || arr.length() < 3) return null
        val x = arr.optDouble(0, Double.NaN)
        val y = arr.optDouble(1, Double.NaN)
        val z = arr.optDouble(2, Double.NaN)
        if (!x.isFinite() || !y.isFinite() || !z.isFinite()) return null
        return floatArrayOf(x.toFloat(), y.toFloat(), z.toFloat())
    }

    private fun parsePose16(raw: String): DoubleArray? {
        if (raw.isBlank()) return null
        val parts = raw.trim().split(Regex("\\s+"))
        if (parts.size < 16) return null
        val out = DoubleArray(16)
        for (i in 0 until 16) {
            val d = parts[i].toDoubleOrNull() ?: return null
            if (!d.isFinite()) return null
            out[i] = d
        }
        return out
    }

    /**
     * Resolves camera intrinsics for an EasyScanner session from:
     * 1. `session.json` (when the Rust photo session wrote it),
     * 2. `files/live_intrinsics.json` (EasyScanner's calibrated camera profile), or
     * 3. the first valid `fx, fy, cx, cy` row in `frames.csv`.
     */
    private fun resolveIntrinsics(
        ctx: Context,
        sessionDir: File,
        session: JSONObject?,
        jpegSize: Pair<Int, Int>?,
    ): Pair<Intrinsics, String> {
        if (session != null) {
            runCatching {
                val eye = session.getJSONObject("eyes").getJSONObject("left")
                val intrJson = eye.getJSONObject("intrinsics")
                val wh = eye.getJSONArray("wh")
                val dist = intrJson.optJSONArray("dist")
                fun d(i: Int) = dist?.optDouble(i, 0.0) ?: 0.0
                val intr = Intrinsics(
                    wh.getInt(0), wh.getInt(1),
                    intrJson.getDouble("fx"), intrJson.getDouble("fy"),
                    intrJson.getDouble("cx"), intrJson.getDouble("cy"),
                    d(0), d(1), d(2), d(3), if (dist != null && dist.length() > 4) d(4) else 0.0,
                    !intrJson.isNull("rms_px"),
                )
                return intr to eye.optString("camera_id", "easyscan")
            }
        }
        val liveFile = File(ctx.filesDir, "live_intrinsics.json")
        if (liveFile.isFile) {
            runCatching {
                val o = JSONObject(liveFile.readText())
                val w = o.optInt("width", 0)
                val h = o.optInt("height", 0)
                val fx = o.optDouble("fx", 0.0)
                val fy = o.optDouble("fy", 0.0)
                if (w > 0 && h > 0 && fx > 0.0 && fy > 0.0) {
                    val dist = o.optJSONArray("dist")
                    fun d(i: Int) = dist?.optDouble(i, 0.0) ?: 0.0
                    val intr = Intrinsics(
                        w, h, fx, fy,
                        o.optDouble("cx", w * 0.5), o.optDouble("cy", h * 0.5),
                        d(0), d(1), d(2), d(3), if (dist != null && dist.length() > 4) d(4) else 0.0,
                        o.optBoolean("calibrated", true),
                    )
                    return intr to o.optString("camera_id", "0")
                }
            }
        }
        val csv = File(sessionDir, "frames.csv")
        if (csv.isFile) {
            runCatching {
                csv.bufferedReader().use { br ->
                    val hdr = br.readLine()?.split(',') ?: return@use
                    val iFx = hdr.indexOf("fx"); val iFy = hdr.indexOf("fy")
                    val iCx = hdr.indexOf("cx"); val iCy = hdr.indexOf("cy")
                    if (iFx >= 0 && iFy >= 0 && iCx >= 0 && iCy >= 0) {
                        while (true) {
                            val line = br.readLine() ?: break
                            val p = line.split(',')
                            val fx = p.getOrNull(iFx)?.toDoubleOrNull() ?: continue
                            val fy = p.getOrNull(iFy)?.toDoubleOrNull() ?: continue
                            val cx = p.getOrNull(iCx)?.toDoubleOrNull() ?: continue
                            val cy = p.getOrNull(iCy)?.toDoubleOrNull() ?: continue
                            if (fx > 10.0 && fy > 10.0) {
                                val w = jpegSize?.first ?: (cx * 2.0).toInt().coerceAtLeast(320)
                                val h = jpegSize?.second ?: (cy * 2.0).toInt().coerceAtLeast(240)
                                return Intrinsics(w, h, fx, fy, cx, cy, 0.0, 0.0, 0.0, 0.0, 0.0, false) to "easyscan"
                            }
                        }
                    }
                }
            }
        }
        val w = jpegSize?.first ?: 640
        val h = jpegSize?.second ?: 480
        val f = maxOf(w, h) * 0.72
        return Intrinsics(w, h, f, f, w * 0.5, h * 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, false) to "easyscan"
    }

    private fun probeJpeg(file: File): Pair<Int, Int>? = runCatching {
        val o = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeFile(file.path, o)
        if (o.outWidth > 0 && o.outHeight > 0) o.outWidth to o.outHeight else null
    }.getOrNull()

    /** Keep the hybrid mapping next to the splat scan, independent of scan.json. */
    private fun writeHybridSidecar(
        scan: Scan,
        sessionDir: File,
        hybrid: HybridSession,
        rows: List<JSONObject>,
        laserRows: List<JSONObject>,
    ) {
        try {
            val dir = File(scan.dir, "hybrid").apply { mkdirs() }
            for (name in listOf("frames.csv", "imu.csv", "laser.ply", "scan.ply")) {
                val src = File(sessionDir, name)
                if (src.isFile) {
                    val dst = File(dir, name)
                    if (!dst.exists()) linkOrCopy(src, dst)
                }
            }
            val poseFrame = hybrid.manifest?.optString("pose_frame", "")?.takeIf { it.isNotBlank() }
                ?: if (hybrid.frames.any { it.vioPose != null && it.boardPose == null }) "vio" else "board"
            val doc = JSONObject()
                .put("schema", "easyscanner.hybrid_scan.v1")
                .put("source_session", sessionDir.name)
                .put("source_manifest", hybrid.manifest?.toString() ?: JSONObject.NULL)
                .put("frames", "hybrid/frames.csv")
                .put("imu", "hybrid/imu.csv")
                .put("laser_root", "hybrid/laser")
                .put("frame", poseFrame)
                .put("images", JSONArray(rows))
                .put("laser_frames", JSONArray(laserRows))
            File(dir, "hybrid.json").writeText(doc.toString(2))
        } catch (e: Exception) {
            android.util.Log.w("EasyScanImport", "hybrid sidecar failed", e)
        }
    }

    private fun linkOrCopy(src: File, dst: File) {
        runCatching { Files.createLink(dst.toPath(), src.toPath()) }.getOrElse {
            src.copyTo(dst, overwrite = false)
        }
    }
}
