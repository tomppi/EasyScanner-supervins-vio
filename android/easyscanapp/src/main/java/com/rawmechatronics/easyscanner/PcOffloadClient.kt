package com.rawmechatronics.easyscanner

import android.content.ContentValues
import android.content.Context
import android.os.Environment
import android.provider.MediaStore
import android.util.Base64
import android.util.Log
import org.json.JSONObject
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.io.OutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.HttpURLConnection
import java.net.InetAddress
import java.net.URL
import java.nio.charset.StandardCharsets
import java.util.Locale
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Automatic LAN/Tailscale PC CUDA Worker offload client.
 *
 * Streams an EasyScanner session directory directly as an uncompressed POSIX/USTAR `.tar`
 * over chunked HTTP to `POST /jobs`, polls `GET /jobs/{id}/status` for live CUDA stage
 * progress (`0..100%`), and downloads the finished `.ply` (and `.splat` for Splat mode)
 * straight into the session directory, `filesDir/splats/`, and `Download/EasyScanner/`.
 *
 * Zero external HTTP libraries required; uses small 64 KB streaming buffers so 500+ MB
 * scan bundles never pressure Android's Java heap.
 */
object PcOffloadClient {
    private const val TAG = "PcOffloadClient"
    const val JOB_META_FILE = "pc_job.json"
    const val JOB_STATE_FILE = "pc_job_state.json"

    data class HealthInfo(
        val ok: Boolean,
        val reachable: Boolean,
        val hostname: String = "",
        val device: String = "",
        val gpu: String = "",
        val cuda: Boolean = false,
        val vramGb: Double = 0.0,
        val gsplat: Boolean = false,
        val coreReady: Boolean = false,
        val weightsReady: Boolean = false,
        val activeJobs: Int = 0,
        val error: String? = null,
    ) {
        fun shortSummary(): String = when {
            !reachable -> "Offline: ${error ?: "unreachable"}"
            !ok -> "Not ready on $hostname (core=$coreReady weights=$weightsReady)"
            else -> buildString {
                append(if (gpu.isNotBlank()) gpu else device)
                if (vramGb > 0.0) append(String.format(Locale.US, " %.0f GB", vramGb))
                if (cuda) append(" · CUDA")
                if (gsplat) append(" + 3DGS")
            }
        }
    }

    data class ArtifactInfo(
        val name: String,
        val kind: String,
        val sizeBytes: Long,
    )

    data class JobStatus(
        val jobId: String,
        val sessionId: String,
        val mode: String,
        val state: String,
        val stage: String,
        val progressPct: Int,
        val detail: String,
        val gpuDevice: String,
        val elapsedSec: Double,
        val artifacts: List<ArtifactInfo>,
        val error: String?,
    )

    data class OffloadResult(
        val jobId: String,
        val mode: String,
        val primaryFile: File,
        val viewerFile: File,
        val isGaussianSplat: Boolean,
        val downloadedFiles: List<File>,
        val downloadsRelativeDir: String?,
        val summary: String,
        val gpuDevice: String,
        val elapsedSec: Double,
        /** Optional watertight Screened Poisson mesh (`laser-mesh.ply`) downloaded alongside the cloud. */
        val meshFile: File? = null,
        /** Optional non-destructive table-removed object-only point cloud (`object-only.ply`). */
        val objectFile: File? = null,
        /** Optional Screened Poisson mesh built strictly from the table-removed object (`object-mesh.ply`). */
        val objectMeshFile: File? = null,
    )

    data class JobMeshInfo(
        val jobId: String,
        val sessionId: String,
        val baseUrl: String,
        val hasFull: Boolean,
        val fullPoints: Int,
        val hasObject: Boolean,
        val objectPoints: Int,
        val defaultSource: String,
        val isFusion: Boolean,
        val fullSpanMm: Float = 0f,
        val objectSpanMm: Float = 0f,
        val autoAkVoxelMm: Float = 0.55f,
        val autoMlsMaxShiftMm: Float = 1.20f,
        val autoSssCompMm: Float = 0.0f,
    )

    data class RemeshParams(
        val source: String = "object",
        val poissonDepth: Int = 9,
        val samplesPerNode: Float = 2.0f,
        val pointWeight: Float = 5.5f,
        val trimLevel: Float = 0.55f,
        val normalSmoothPasses: Int = 2,
        val voxelFuseMm: Float = 0.0f,
        val minVoxelHits: Int = 1,
        val antiKnot: Boolean = true,
        val mlsPasses: Int = 2,
        val mlsRadiusMm: Float = 2.2f,
        val sorSigma: Float = 0.0f,
        val albedoStepFilter: Boolean = false,
        val taubinIters: Int = 1,
        val sssCompMm: Float = 0.0f,
        val sssWallOnly: Boolean = false,
        val quadMls: Boolean = true,
        val quadFlatSnr: Float = 1.6f,
        val floaterCullMm: Float = 0.0f,
        val previewStride: Int = 1,
        val colorize: Boolean = false,
        val saveAs: String = "",
    ) {
        fun toJson(): JSONObject = JSONObject()
            .put("source", source)
            .put("poisson_depth", poissonDepth)
            .put("samples_per_node", samplesPerNode.toDouble())
            .put("point_weight", pointWeight.toDouble())
            .put("trim_level", trimLevel.toDouble())
            .put("normal_smooth_passes", normalSmoothPasses)
            .put("voxel_fuse_mm", voxelFuseMm.toDouble())
            .put("min_voxel_hits", minVoxelHits)
            .put("anti_knot", antiKnot)
            .put("mls_passes", if (antiKnot) mlsPasses else 0)
            .put("mls_radius_mm", mlsRadiusMm.toDouble())
            .put("sor_sigma", if (antiKnot && voxelFuseMm > 0.02f) sorSigma.toDouble() else 0.0)
            .put("albedo_step_filter", antiKnot && albedoStepFilter)
            .put("taubin_iters", taubinIters)
            .put("sss_comp_mm", sssCompMm.toDouble())
            .put("sss_wall_only", sssWallOnly)
            .put("quad_mls", quadMls)
            .put("quad_flat_snr", quadFlatSnr.toDouble())
            .put("floater_cull_mm", floaterCullMm.toDouble())
            .put("preview_stride", previewStride.coerceIn(1, 6))
            .put("colorize", colorize)
            .put("save_as", saveAs)
    }

    data class CloudCleanResult(
        val plyBytes: ByteArray,
        val points: Int,
        val inputPoints: Int,
        val floatersDropped: Int,
        val solveMs: Long,
        val cleanMs: Long,
        val baseCacheHit: Boolean,
        val cacheHit: Boolean,
        val source: String,
        val previewStride: Int = 1,
        val superseded: Boolean = false,
        val antiKnot: Boolean = true,
        val sssCompMm: Float = 0f,
        val flatSnr: Float = 1.6f,
        val floaterCullMm: Float = 0f,
    )

    data class RemeshResult(
        val plyBytes: ByteArray,
        val vertices: Int,
        val triangles: Int,
        val fusedPoints: Int,
        val depth: Int,
        val solveMs: Long,
        val taubinMs: Long,
        val cacheHit: Boolean,
        val source: String,
        val superseded: Boolean = false,
        val antiKnot: Boolean = true,
        val cleanMs: Long = 0L,
        val cellMm: Float = 0f,
    )

    data class PcJobStorageItem(
        val jobId: String,
        val sessionId: String,
        val mode: String,
        val state: String,
        val createdAtSec: Double,
        val detail: String,
        val totalBytes: Long,
        val inputBytes: Long,
        val cacheBytes: Long,
        val outputBytes: Long,
        val canLiveMesh: Boolean,
        val canReprocess: Boolean = false,
        val progressPct: Int = 0,
        val artifactsCount: Int,
    )

    data class PcStorageSummary(
        val baseUrl: String,
        val hostname: String,
        val gpu: String,
        val diskTotalBytes: Long,
        val diskUsedBytes: Long,
        val diskFreeBytes: Long,
        val jobsBytes: Long,
        val calibrationsBytes: Long,
        val calibrationsCount: Int,
        val totalWorkBytes: Long,
        val jobs: List<PcJobStorageItem>,
    )

    /** Queries `GET /storage` on the reachable PC worker to list remote scan sessions & disk usage. */
    fun fetchPcStorage(rawBaseUrl: String, timeoutMs: Int = 5000): PcStorageSummary {
        val (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 3000)
        if (!health.reachable) {
            throw IOException("PC worker unreachable (${parseCandidateUrls(rawBaseUrl).joinToString(" / ")}): ${health.error ?: "offline"}")
        }
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$baseUrl/storage").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = 15_000
                setRequestProperty("Accept", "application/json")
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val err = runCatching { JSONObject(body).optString("error") }.getOrNull().orEmpty()
                throw IOException(err.ifBlank { "PC storage HTTP $code" })
            }
            val j = JSONObject(body)
            val arr = j.optJSONArray("jobs")
            val jobs = ArrayList<PcJobStorageItem>(arr?.length() ?: 0)
            if (arr != null) {
                for (i in 0 until arr.length()) {
                    val o = arr.optJSONObject(i) ?: continue
                    jobs.add(
                        PcJobStorageItem(
                            jobId = o.optString("job_id", ""),
                            sessionId = o.optString("session_id", ""),
                            mode = o.optString("mode", ""),
                            state = o.optString("state", ""),
                            createdAtSec = o.optDouble("created_at", 0.0),
                            detail = o.optString("detail", ""),
                            totalBytes = o.optLong("total_bytes", 0L),
                            inputBytes = o.optLong("input_bytes", 0L),
                            cacheBytes = o.optLong("cache_bytes", 0L),
                            outputBytes = o.optLong("output_bytes", 0L),
                            canLiveMesh = o.optBoolean("can_live_mesh", false),
                            canReprocess = o.optBoolean("can_reprocess", false),
                            progressPct = o.optInt("progress_pct", 0),
                            artifactsCount = o.optInt("artifacts_count", 0),
                        ),
                    )
                }
            }
            return PcStorageSummary(
                baseUrl = baseUrl,
                hostname = j.optString("hostname", "PC"),
                gpu = j.optString("gpu", ""),
                diskTotalBytes = j.optLong("disk_total_bytes", 0L),
                diskUsedBytes = j.optLong("disk_used_bytes", 0L),
                diskFreeBytes = j.optLong("disk_free_bytes", 0L),
                jobsBytes = j.optLong("jobs_bytes", 0L),
                calibrationsBytes = j.optLong("calibrations_bytes", 0L),
                calibrationsCount = j.optInt("calibrations_count", 0),
                totalWorkBytes = j.optLong("total_work_bytes", 0L),
                jobs = jobs,
            )
        } finally {
            conn?.disconnect()
        }
    }

    private fun postStorageAction(baseUrl: String, path: String, timeoutMs: Int = 30_000): JSONObject {
        val cleanBase = normalizeBaseUrl(baseUrl)
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$cleanBase$path").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 5000
                readTimeout = timeoutMs
                setFixedLengthStreamingMode(0)
            }
            conn.outputStream.use { }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val err = runCatching { JSONObject(body).optString("error") }.getOrNull().orEmpty()
                throw IOException(err.ifBlank { "HTTP $code: ${body.take(120)}" })
            }
            return runCatching { JSONObject(body) }.getOrElse { JSONObject().put("ok", true) }
        } finally {
            conn?.disconnect()
        }
    }

    /** Deletes a completed/failed PC job directory and returns freed bytes. */
    fun deletePcJob(baseUrl: String, jobId: String): Long =
        postStorageAction(baseUrl, "/jobs/$jobId/delete").optLong("freed_bytes", 0L)

    /** Trims heavy raw `input/` frames from a PC job (keeping `mesh_cache` & `output`) and returns freed bytes. */
    fun trimPcJobRaw(baseUrl: String, jobId: String): Long =
        postStorageAction(baseUrl, "/jobs/$jobId/trim_raw").optLong("freed_bytes", 0L)

    /** Queues an in-place full GPU reprocess of an existing PC job using its saved raw `frames_raw.csv`. */
    fun reprocessPcJob(baseUrl: String, jobId: String, modeOverride: String = ""): JobStatus {
        val cleanBase = normalizeBaseUrl(baseUrl)
        val payload = JSONObject()
            .apply { if (modeOverride.isNotBlank()) put("mode", modeOverride) }
            .toString()
            .toByteArray(StandardCharsets.UTF_8)
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$cleanBase/jobs/$jobId/reprocess").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 5000
                readTimeout = 30_000
                setFixedLengthStreamingMode(payload.size)
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "application/json")
            }
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val err = runCatching { JSONObject(body).optString("error") }.getOrNull().orEmpty()
                throw IOException(err.ifBlank { "PC reprocess HTTP $code: ${body.take(140)}" })
            }
            return parseJobStatus(body)
        } finally {
            conn?.disconnect()
        }
    }

    /** Purges all old calibration bundles under `work/calibrations/` on the PC and returns `(count, freedBytes)`. */
    fun purgePcCalibrations(baseUrl: String): Pair<Int, Long> {
        val j = postStorageAction(baseUrl, "/storage/purge_calibrations")
        return j.optInt("removed_count", 0) to j.optLong("freed_bytes", 0L)
    }

    /** Purges all completed/failed jobs on the PC and returns `(count, freedBytes)`. */
    fun purgePcCompletedJobs(baseUrl: String): Pair<Int, Long> {
        val j = postStorageAction(baseUrl, "/storage/purge_completed_jobs", timeoutMs = 60_000)
        return j.optInt("removed_count", 0) to j.optLong("freed_bytes", 0L)
    }

    /** Reads saved `(jobId, baseUrl)` from `sessionDir/pc_job_state.json`, or `null` if not offloaded. */
    fun readSavedJobRef(sessionDir: File?): Pair<String, String>? {
        if (sessionDir == null) return null
        val f = File(sessionDir, JOB_STATE_FILE)
        if (!f.isFile || f.length() < 8L) return null
        return runCatching {
            val j = JSONObject(f.readText())
            val jid = j.optString("job_id", "").trim()
            val url = j.optString("base_url", "").trim()
            if (jid.isNotEmpty()) jid to url else null
        }.getOrNull()
    }

    /** Looks up the latest completed PC job matching [sessionId] via `GET /jobs/by_session/{sessionId}`. */
    fun resolveJobBySessionId(rawBaseUrl: String, sessionId: String, timeoutMs: Int = 3500): Pair<String, String>? {
        val cleanSid = sessionId.trim()
        if (cleanSid.isEmpty()) return null
        val (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = timeoutMs)
        if (!health.reachable) return null
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL("$baseUrl/jobs/by_session/$cleanSid").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("Accept", "application/json")
            }
            if (conn.responseCode !in 200..299) return null
            val body = conn.inputStream.bufferedReader().use { it.readText() }
            val j = JSONObject(body)
            val jid = j.optString("job_id", "").trim()
            if (jid.isNotEmpty()) jid to baseUrl else null
        } catch (_: Exception) {
            null
        } finally {
            conn?.disconnect()
        }
    }

    /** Fetches (and lazily warms) the PC job's cached point cloud metadata for Live Mesh Studio. */
    fun fetchJobMeshInfo(rawBaseUrl: String, jobId: String, timeoutMs: Int = 45_000): JobMeshInfo {
        val (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 3000)
        if (!health.reachable) {
            throw IOException("PC worker unreachable (${parseCandidateUrls(rawBaseUrl).joinToString(" / ")}): ${health.error ?: "offline"}")
        }
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$baseUrl/jobs/$jobId/mesh_info").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = 5000
                readTimeout = timeoutMs
                setRequestProperty("Accept", "application/json")
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val err = runCatching { JSONObject(body).optString("error") }.getOrNull().orEmpty()
                throw IOException(err.ifBlank { "mesh_info HTTP $code" })
            }
            val j = JSONObject(body)
            if (!j.optBoolean("ok", false)) {
                throw IOException(j.optString("error", "Live mesh cache unavailable"))
            }
            return JobMeshInfo(
                jobId = j.optString("job_id", jobId),
                sessionId = j.optString("session_id", ""),
                baseUrl = baseUrl,
                hasFull = j.optBoolean("has_full", false),
                fullPoints = j.optInt("full_points", 0),
                hasObject = j.optBoolean("has_object", false),
                objectPoints = j.optInt("object_points", 0),
                defaultSource = j.optString("default_source", "full"),
                isFusion = j.optBoolean("is_fusion", false),
                fullSpanMm = j.optDouble("full_span_mm", 0.0).toFloat(),
                objectSpanMm = j.optDouble("object_span_mm", 0.0).toFloat(),
                autoAkVoxelMm = j.optDouble("auto_ak_voxel_mm", 0.55).toFloat().coerceIn(0.0f, 1.20f),
                autoMlsMaxShiftMm = j.optDouble("auto_mls_max_shift_mm", 1.20).toFloat().coerceIn(0.45f, 2.50f),
                autoSssCompMm = j.optDouble("auto_sss_comp_mm", 0.0).toFloat().coerceIn(0.0f, 0.50f),
            )
        } finally {
            conn?.disconnect()
        }
    }

    /**
     * Streams an interactive Screened Poisson + Taubin remesh directly from `POST /jobs/{id}/remesh`.
     * Returns `superseded = true` when the server skipped a stale drag request (`HTTP 409`).
     */
    fun requestLiveRemesh(
        baseUrl: String,
        jobId: String,
        params: RemeshParams,
        timeoutMs: Int = 90_000,
    ): RemeshResult {
        val cleanBase = normalizeBaseUrl(baseUrl)
        val payload = params.toJson().toString().toByteArray(StandardCharsets.UTF_8)
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$cleanBase/jobs/$jobId/remesh").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 5000
                readTimeout = timeoutMs
                setFixedLengthStreamingMode(payload.size)
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "application/octet-stream")
            }
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            if (code == 409) {
                return RemeshResult(
                    plyBytes = ByteArray(0), vertices = 0, triangles = 0, fusedPoints = 0,
                    depth = params.poissonDepth, solveMs = 0L, taubinMs = 0L,
                    cacheHit = false, source = params.source, superseded = true,
                )
            }
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                val errMsg = runCatching { JSONObject(errBody).optString("error") }.getOrNull().orEmpty()
                throw IOException(errMsg.ifBlank { "PC remesh HTTP $code" })
            }
            val bytes = conn.inputStream.use { it.readBytes() }
            return RemeshResult(
                plyBytes = bytes,
                vertices = conn.getHeaderField("X-Mesh-Vertices")?.toIntOrNull() ?: 0,
                triangles = conn.getHeaderField("X-Mesh-Triangles")?.toIntOrNull() ?: 0,
                fusedPoints = conn.getHeaderField("X-Mesh-Fused-Points")?.toIntOrNull() ?: 0,
                depth = conn.getHeaderField("X-Mesh-Depth")?.toIntOrNull() ?: params.poissonDepth,
                solveMs = conn.getHeaderField("X-Mesh-Solve-Ms")?.toLongOrNull() ?: 0L,
                taubinMs = conn.getHeaderField("X-Mesh-Taubin-Ms")?.toLongOrNull() ?: 0L,
                cacheHit = conn.getHeaderField("X-Mesh-Cache-Hit") == "1",
                source = conn.getHeaderField("X-Mesh-Source") ?: params.source,
                superseded = false,
                antiKnot = conn.getHeaderField("X-Mesh-Anti-Knot")?.let { it == "1" } ?: params.antiKnot,
                cleanMs = conn.getHeaderField("X-Mesh-Clean-Ms")?.toLongOrNull() ?: 0L,
                cellMm = conn.getHeaderField("X-Mesh-Cell-Mm")?.toFloatOrNull() ?: 0f,
            )
        } finally {
            conn?.disconnect()
        }
    }

    /**
     * Streams an interactive tuned point cloud `.ply` directly from `POST /jobs/{id}/reclean_cloud`.
     * Returns `superseded = true` when the server skipped a stale drag request (`HTTP 409`).
     */
    fun requestLiveCloudClean(
        baseUrl: String,
        jobId: String,
        params: RemeshParams,
        timeoutMs: Int = 90_000,
    ): CloudCleanResult {
        val cleanBase = normalizeBaseUrl(baseUrl)
        val payload = params.toJson().toString().toByteArray(StandardCharsets.UTF_8)
        var conn: HttpURLConnection? = null
        try {
            conn = (URL("$cleanBase/jobs/$jobId/reclean_cloud").openConnection() as HttpURLConnection).apply {
                requestMethod = "POST"
                doOutput = true
                connectTimeout = 5000
                readTimeout = timeoutMs
                setFixedLengthStreamingMode(payload.size)
                setRequestProperty("Content-Type", "application/json")
                setRequestProperty("Accept", "application/octet-stream")
            }
            conn.outputStream.use { it.write(payload) }
            val code = conn.responseCode
            if (code == 409) {
                return CloudCleanResult(
                    plyBytes = ByteArray(0), points = 0, inputPoints = 0, floatersDropped = 0,
                    solveMs = 0L, cleanMs = 0L, baseCacheHit = false, cacheHit = false,
                    source = params.source, previewStride = params.previewStride, superseded = true,
                )
            }
            if (code !in 200..299) {
                val errBody = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                val errMsg = runCatching { JSONObject(errBody).optString("error") }.getOrNull().orEmpty()
                throw IOException(errMsg.ifBlank { "PC cloud clean HTTP $code" })
            }
            val bytes = conn.inputStream.use { it.readBytes() }
            return CloudCleanResult(
                plyBytes = bytes,
                points = conn.getHeaderField("X-Cloud-Points")?.toIntOrNull() ?: 0,
                inputPoints = conn.getHeaderField("X-Cloud-Input-Points")?.toIntOrNull() ?: 0,
                floatersDropped = conn.getHeaderField("X-Cloud-Floaters-Dropped")?.toIntOrNull() ?: 0,
                solveMs = conn.getHeaderField("X-Cloud-Solve-Ms")?.toLongOrNull() ?: 0L,
                cleanMs = conn.getHeaderField("X-Cloud-Clean-Ms")?.toLongOrNull() ?: 0L,
                baseCacheHit = conn.getHeaderField("X-Cloud-Base-Hit") == "1",
                cacheHit = conn.getHeaderField("X-Cloud-Cache-Hit") == "1",
                source = conn.getHeaderField("X-Cloud-Source") ?: params.source,
                previewStride = conn.getHeaderField("X-Cloud-Preview-Stride")?.toIntOrNull() ?: params.previewStride,
                superseded = false,
                antiKnot = conn.getHeaderField("X-Cloud-Anti-Knot")?.let { it == "1" } ?: params.antiKnot,
                sssCompMm = conn.getHeaderField("X-Cloud-Sss-Mm")?.toFloatOrNull() ?: params.sssCompMm,
                flatSnr = conn.getHeaderField("X-Cloud-Flat-Snr")?.toFloatOrNull() ?: params.quadFlatSnr,
                floaterCullMm = conn.getHeaderField("X-Cloud-Floater-Mm")?.toFloatOrNull() ?: params.floaterCullMm,
            )
        } finally {
            conn?.disconnect()
        }
    }

    /** Splits comma/whitespace-separated URLs and normalizes each (e.g. LAN + Tailscale endpoints for the same GPU box). */
    fun parseCandidateUrls(raw: String): List<String> {
        val parts = raw.split(',', ';', '\n')
            .map { it.trim().trimEnd('/') }
            .filter { it.isNotEmpty() }
            .map {
                if (it.startsWith("http://", ignoreCase = true) || it.startsWith("https://", ignoreCase = true)) {
                    it
                } else {
                    "http://$it"
                }
            }
            .distinct()
        return if (parts.isNotEmpty()) parts else parseCandidateUrls(AppSettings.DEFAULT_PC_WORKER_URL)
    }

    /** Normalizes a single user-entered PC address ("192.168.3.18:8785" -> "http://192.168.3.18:8785"). */
    fun normalizeBaseUrl(raw: String): String = parseCandidateUrls(raw).first()

    /** Resolves the first reachable endpoint from a single or comma-separated list (e.g. LAN first, then Tailscale). */
    fun resolveReachableEndpoint(rawBaseUrl: String, timeoutMs: Int = 2500): Pair<String, HealthInfo> {
        val candidates = parseCandidateUrls(rawBaseUrl)
        var lastUrl = candidates.first()
        var lastHealth = HealthInfo(ok = false, reachable = false, error = "unreachable")
        val perTryTimeout = if (candidates.size > 1) minOf(timeoutMs, 2200) else timeoutMs
        for (url in candidates) {
            val h = checkHealthSingle(url, timeoutMs = perTryTimeout)
            lastUrl = url
            lastHealth = h
            if (h.reachable) return url to h
        }
        return lastUrl to lastHealth
    }

    fun checkHealth(rawBaseUrl: String, timeoutMs: Int = 3500): HealthInfo =
        resolveReachableEndpoint(rawBaseUrl, timeoutMs).second

    private fun checkHealthSingle(baseUrl: String, timeoutMs: Int = 3500): HealthInfo {
        var conn: HttpURLConnection? = null
        return try {
            conn = (URL("$baseUrl/health").openConnection() as HttpURLConnection).apply {
                requestMethod = "GET"
                connectTimeout = timeoutMs
                readTimeout = timeoutMs
                setRequestProperty("Accept", "application/json")
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                return HealthInfo(
                    ok = false,
                    reachable = true,
                    error = "HTTP $code: ${body.take(120)}",
                )
            }
            val j = JSONObject(body)
            HealthInfo(
                ok = j.optBoolean("ok", false),
                reachable = true,
                hostname = j.optString("hostname", ""),
                device = j.optString("device", ""),
                gpu = j.optString("gpu", ""),
                cuda = j.optBoolean("cuda", false),
                vramGb = j.optDouble("vram_gb", 0.0),
                gsplat = j.optBoolean("gsplat", false),
                coreReady = j.optBoolean("core_ready", false),
                weightsReady = j.optBoolean("weights_ready", false),
                activeJobs = j.optInt("active_jobs", 0),
                error = j.optString("core_error").takeIf { it.isNotBlank() && it != "null" },
            )
        } catch (e: Exception) {
            HealthInfo(
                ok = false,
                reachable = false,
                error = e.message ?: e.javaClass.simpleName,
            )
        } finally {
            conn?.disconnect()
        }
    }

    /**
     * Triggers Wake-on-LAN via either an HTTP relay URL (e.g. Raspberry Pi `http://192.168.3.214:8786/wake`)
     * or a direct LAN UDP broadcast magic packet when [wolMac] is set.
     */
    fun triggerWakeOnLan(wolUrl: String, wolMac: String): Boolean {
        var sent = false
        val urlClean = wolUrl.trim()
        if (urlClean.isNotEmpty()) {
            val full = if (urlClean.startsWith("http://", ignoreCase = true) ||
                urlClean.startsWith("https://", ignoreCase = true)
            ) urlClean else "http://$urlClean"
            runCatching {
                val conn = (URL(full).openConnection() as HttpURLConnection).apply {
                    requestMethod = "POST"
                    connectTimeout = 4000
                    readTimeout = 5000
                    doOutput = true
                }
                conn.outputStream.use { }
                val code = conn.responseCode
                conn.disconnect()
                if (code in 200..299) sent = true
            }.onFailure { Log.w(TAG, "WoL HTTP relay failed: ${it.message}") }
        }
        val macHex = wolMac.trim().replace(":", "").replace("-", "")
        if (macHex.length == 12) {
            runCatching {
                val macBytes = ByteArray(6) { i -> macHex.substring(i * 2, i * 2 + 2).toInt(16).toByte() }
                val pkt = ByteArray(6 + 16 * 6)
                for (i in 0 until 6) pkt[i] = 0xFF.toByte()
                for (r in 0 until 16) System.arraycopy(macBytes, 0, pkt, 6 + r * 6, 6)
                DatagramSocket().use { sock ->
                    sock.broadcast = true
                    val bcast = InetAddress.getByName("255.255.255.255")
                    sock.send(DatagramPacket(pkt, pkt.size, bcast, 9))
                }
                sent = true
            }.onFailure { Log.w(TAG, "Direct LAN WoL packet failed: ${it.message}") }
        }
        return sent
    }

    /**
     * Returns true when heavy `laser_img/fNNNNN.jpg` files should be omitted from the upload tar
     * (default PC-offload workflow where `prefer_cnn_laser == false` or unspecified in `pc_job.json`).
     * Tiny `laser_img/info.json` metadata is ALWAYS kept regardless of this flag!
     */
    internal fun shouldSkipLaserImgJpegs(sessionDir: File): Boolean {
        val metaFile = File(sessionDir, JOB_META_FILE)
        if (!metaFile.isFile) return true
        return runCatching {
            val j = JSONObject(metaFile.readText())
            !j.optBoolean("prefer_cnn_laser", false)
        }.getOrDefault(true)
    }

    /**
     * Writes a standard POSIX/USTAR uncompressed `.tar` of [sessionDir] into [out] without
     * buffering files in memory, reporting byte progress via [onProgress].
     */
    internal fun writeSessionTar(
        sessionDir: File,
        out: OutputStream,
        excludeNames: Set<String> = DEFAULT_EXCLUDES,
        skipLaserImgJpegs: Boolean = shouldSkipLaserImgJpegs(sessionDir),
        onProgress: ((writtenBytes: Long, totalBytes: Long) -> Unit)? = null,
    ): Pair<Int, Long> {
        val files = collectUploadFiles(sessionDir, excludeNames, skipLaserImgJpegs)
        val totalBytes = files.sumOf { it.length() }.coerceAtLeast(1L)
        val bos = BufferedOutputStream(out, 64 * 1024)
        val ioBuf = ByteArray(64 * 1024)
        val zeroPad = ByteArray(512)
        var writtenPayload = 0L
        var lastCbBytes = -1L

        for (f in files) {
            val rel = f.relativeTo(sessionDir).path.replace(File.separatorChar, '/')
            val size = f.length()
            val header = buildUstarHeader(rel, size, f.lastModified() / 1000L)
            bos.write(header)
            BufferedInputStream(f.inputStream(), 64 * 1024).use { ins ->
                var rem = size
                while (rem > 0L) {
                    val want = minOf(ioBuf.size.toLong(), rem).toInt()
                    val r = ins.read(ioBuf, 0, want)
                    if (r <= 0) break
                    bos.write(ioBuf, 0, r)
                    rem -= r
                    writtenPayload += r
                    if (onProgress != null && (writtenPayload - lastCbBytes >= 256 * 1024 || writtenPayload >= totalBytes)) {
                        lastCbBytes = writtenPayload
                        onProgress(writtenPayload, totalBytes)
                    }
                }
                // Pad short read if file shrunk unexpectedly so tar alignment remains exact.
                while (rem > 0L) {
                    val padChunk = minOf(zeroPad.size.toLong(), rem).toInt()
                    bos.write(zeroPad, 0, padChunk)
                    rem -= padChunk
                }
            }
            val pad = ((512L - (size % 512L)) % 512L).toInt()
            if (pad > 0) bos.write(zeroPad, 0, pad)
        }
        // Standard 1024-byte EOF marker.
        bos.write(zeroPad)
        bos.write(zeroPad)
        bos.flush()
        onProgress?.invoke(totalBytes, totalBytes)
        return files.size to writtenPayload
    }

    internal fun collectUploadFiles(
        sessionDir: File,
        excludeNames: Set<String> = DEFAULT_EXCLUDES,
        skipLaserImgJpegs: Boolean = shouldSkipLaserImgJpegs(sessionDir),
    ): List<File> = sessionDir.walkTopDown()
        .filter { f ->
            if (!f.isFile ||
                f.name.startsWith(".") ||
                f.name.endsWith(".tmp") ||
                f.name.endsWith(".part") ||
                f.name in excludeNames
            ) {
                return@filter false
            }
            if (skipLaserImgJpegs) {
                val rel = f.relativeTo(sessionDir).path.replace(File.separatorChar, '/')
                // Skip heavy laser_img/*.jpg frames while ALWAYS preserving laser_img/info.json,
                // laser/*.f32, laser/*.q8, splat_photos/*, masks/*, etc.!
                if (rel.startsWith("laser_img/") &&
                    (rel.endsWith(".jpg", ignoreCase = true) || rel.endsWith(".jpeg", ignoreCase = true))
                ) {
                    return@filter false
                }
            }
            true
        }
        .sortedBy { it.relativeTo(sessionDir).path }
        .toList()

    internal fun selectDownloadArtifacts(artifacts: List<ArtifactInfo>): List<ArtifactInfo> =
        artifacts.filter {
            it.kind in DOWNLOADABLE_ARTIFACT_KINDS ||
                it.name.equals("laser-mesh.ply", ignoreCase = true) ||
                it.name.equals("object-only.ply", ignoreCase = true) ||
                it.name.equals("object-clean.ply", ignoreCase = true) ||
                it.name.equals("object-mesh.ply", ignoreCase = true)
        }

    private fun buildUstarHeader(relPath: String, size: Long, mtimeSec: Long): ByteArray {
        val hdr = ByteArray(512)
        val pathBytes = relPath.toByteArray(StandardCharsets.UTF_8)
        var nameStr = relPath
        var prefixStr = ""
        if (pathBytes.size > 100) {
            val split = relPath.lastIndexOf('/')
            if (split > 0 && split <= 155 && relPath.length - split - 1 <= 100) {
                prefixStr = relPath.substring(0, split)
                nameStr = relPath.substring(split + 1)
            } else {
                nameStr = relPath.takeLast(100)
            }
        }
        putAscii(hdr, 0, 100, nameStr)
        putOctal(hdr, 100, 8, 0b110100100L) // 0644
        putOctal(hdr, 108, 8, 0L)
        putOctal(hdr, 116, 8, 0L)
        putOctal(hdr, 124, 12, size)
        putOctal(hdr, 136, 12, mtimeSec.coerceAtLeast(0L))
        for (i in 148 until 156) hdr[i] = ' '.code.toByte()
        hdr[156] = '0'.code.toByte() // regular file
        putAscii(hdr, 257, 6, "ustar")
        hdr[263] = '0'.code.toByte()
        hdr[264] = '0'.code.toByte()
        if (prefixStr.isNotEmpty()) putAscii(hdr, 345, 155, prefixStr)

        var chksum = 0L
        for (b in hdr) chksum += (b.toInt() and 0xFF)
        val chkStr = String.format(Locale.US, "%06o", chksum)
        putAscii(hdr, 148, 6, chkStr)
        hdr[154] = 0
        hdr[155] = ' '.code.toByte()
        return hdr
    }

    private fun putAscii(dst: ByteArray, off: Int, len: Int, value: String) {
        val b = value.toByteArray(StandardCharsets.UTF_8)
        val n = minOf(b.size, len)
        System.arraycopy(b, 0, dst, off, n)
    }

    private fun putOctal(dst: ByteArray, off: Int, len: Int, value: Long) {
        val fmt = "%0${len - 1}o"
        val s = String.format(Locale.US, fmt, value.coerceAtLeast(0L)).takeLast(len - 1)
        putAscii(dst, off, len - 1, s)
        dst[off + len - 1] = 0
    }

    internal fun parseJobStatus(jsonStr: String): JobStatus {
        val j = JSONObject(jsonStr)
        val arts = ArrayList<ArtifactInfo>()
        val arr = j.optJSONArray("artifacts")
        if (arr != null) {
            for (i in 0 until arr.length()) {
                val a = arr.optJSONObject(i) ?: continue
                arts += ArtifactInfo(
                    name = a.optString("name", ""),
                    kind = a.optString("kind", ""),
                    sizeBytes = a.optLong("size_bytes", 0L),
                )
            }
        }
        return JobStatus(
            jobId = j.optString("job_id", ""),
            sessionId = j.optString("session_id", ""),
            mode = j.optString("mode", "laser_only"),
            state = j.optString("state", "unknown"),
            stage = j.optString("stage", ""),
            progressPct = j.optInt("progress_pct", 0).coerceIn(0, 100),
            detail = j.optString("detail", ""),
            gpuDevice = j.optString("gpu_device", ""),
            elapsedSec = j.optDouble("elapsed_s", 0.0),
            artifacts = arts,
            error = j.optString("error").takeIf { it.isNotBlank() && it != "null" },
        )
    }

    fun getJobStatus(rawBaseUrl: String, jobId: String): JobStatus {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        val conn = (URL("$baseUrl/jobs/$jobId/status").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 5000
            readTimeout = 8000
        }
        return try {
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) throw IOException("Status HTTP $code: ${body.take(160)}")
            parseJobStatus(body)
        } finally {
            conn.disconnect()
        }
    }

    fun downloadArtifact(
        rawBaseUrl: String,
        jobId: String,
        filename: String,
        dstFile: File,
        onProgress: ((downloadedBytes: Long, totalBytes: Long) -> Unit)? = null,
    ): File {
        val baseUrl = normalizeBaseUrl(rawBaseUrl)
        dstFile.parentFile?.mkdirs()
        val tmp = File(dstFile.parentFile, ".${dstFile.name}.part")
        val conn = (URL("$baseUrl/jobs/$jobId/download/$filename").openConnection() as HttpURLConnection).apply {
            requestMethod = "GET"
            connectTimeout = 8000
            readTimeout = 60_000
        }
        try {
            val code = conn.responseCode
            if (code !in 200..299) {
                val err = conn.errorStream?.bufferedReader()?.use { it.readText() }.orEmpty()
                throw IOException("Download HTTP $code for $filename: ${err.take(160)}")
            }
            val total = conn.contentLengthLong.coerceAtLeast(1L)
            val buf = ByteArray(64 * 1024)
            var got = 0L
            conn.inputStream.use { ins ->
                FileOutputStream(tmp).use { fos ->
                    while (true) {
                        val r = ins.read(buf)
                        if (r <= 0) break
                        fos.write(buf, 0, r)
                        got += r
                        onProgress?.invoke(got, total)
                    }
                    fos.fd.sync()
                }
            }
            if (dstFile.exists()) dstFile.delete()
            if (!tmp.renameTo(dstFile)) {
                throw IOException("Failed to rename downloaded $filename")
            }
            return dstFile
        } finally {
            tmp.delete()
            conn.disconnect()
        }
    }

    private fun copyFileToDownloads(ctx: Context, file: File, sessionName: String): Boolean = runCatching {
        val relPath = "${Environment.DIRECTORY_DOWNLOADS}/${SessionExport.DOWNLOADS_DIR}/$sessionName/"
        val values = ContentValues().apply {
            put(MediaStore.Downloads.DISPLAY_NAME, file.name)
            put(MediaStore.Downloads.MIME_TYPE, "application/octet-stream")
            put(MediaStore.Downloads.RELATIVE_PATH, relPath)
            put(MediaStore.Downloads.IS_PENDING, 1)
        }
        val uri = ctx.contentResolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, values) ?: return false
        try {
            ctx.contentResolver.openOutputStream(uri)?.use { out ->
                file.inputStream().use { it.copyTo(out) }
            } ?: return false
            ctx.contentResolver.update(
                uri,
                ContentValues().apply { put(MediaStore.Downloads.IS_PENDING, 0) },
                null,
                null,
            )
            true
        } catch (e: Exception) {
            runCatching { ctx.contentResolver.delete(uri, null, null) }
            throw e
        }
    }.getOrDefault(false)

    /**
     * Full automatic workflow:
     *   1. Check PC `/health` (and optionally Wake-on-LAN if asleep & configured).
     *   2. Stream scan bundle as `.tar` to `POST /jobs` (progress `5..30%`).
     *   3. Poll CUDA reconstruction progress (`30..90%`).
     *   4. Download finished `.ply` / `.splat` to session dir, `files/splats/`, and Downloads (`90..100%`).
     */
    fun uploadAndProcessSession(
        ctx: Context,
        sessionDir: File,
        mode: String,
        rawBaseUrl: String,
        wolUrl: String = "",
        wolMac: String = "",
        cancelFlag: AtomicBoolean? = null,
        onProgress: (pct: Int, stageText: String) -> Unit,
    ): OffloadResult {
        onProgress(2, "Connecting to PC GPU worker…")
        var (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 3000)

        if (!health.reachable && (wolUrl.isNotBlank() || wolMac.isNotBlank())) {
            onProgress(3, "PC sleeping — sending Wake-on-LAN…")
            if (triggerWakeOnLan(wolUrl, wolMac)) {
                val wakeDeadline = System.currentTimeMillis() + 55_000L
                var attempt = 0
                while (System.currentTimeMillis() < wakeDeadline) {
                    if (cancelFlag?.get() == true) throw IOException("Cancelled")
                    attempt++
                    val sec = attempt * 2
                    onProgress(minOf(6, 3 + attempt / 6), "Waking PC GPU box (${sec}s)…")
                    Thread.sleep(2000L)
                    val resolved = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 2200)
                    baseUrl = resolved.first
                    health = resolved.second
                    if (health.reachable) break
                }
            }
        }
        if (!health.reachable) {
            throw IOException("PC worker unreachable (${parseCandidateUrls(rawBaseUrl).joinToString(" / ")}: ${health.error ?: "check network/PC"}). Scan bundle kept safely on phone.")
        }
        if (!health.ok) {
            throw IOException("PC worker at $baseUrl is not ready: ${health.shortSummary()}")
        }

        // Upload .tar stream to POST /jobs (progress 6 -> 30%)
        val gpuLabel = health.gpu.ifBlank { health.device.ifBlank { "PC GPU" } }
        onProgress(6, "Uploading scan bundle to $gpuLabel…")
        ScanFlightLog.act("PC_OFFLOAD", "Uploading ${sessionDir.name} ($mode) to $baseUrl ($gpuLabel)")

        val uploadConn = (URL("$baseUrl/jobs").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 10_000
            readTimeout = 120_000
            setChunkedStreamingMode(64 * 1024)
            setRequestProperty("Content-Type", "application/x-tar")
            setRequestProperty("X-Session-Id", sessionDir.name)
            setRequestProperty("X-Job-Mode", mode)
        }
        val initialStatus: JobStatus = try {
            val (nFiles, nBytes) = uploadConn.outputStream.use { os ->
                writeSessionTar(sessionDir, os) { written, total ->
                    val frac = (written.toDouble() / total.toDouble()).coerceIn(0.0, 1.0)
                    val pct = 6 + (frac * 24.0).toInt()
                    val mbW = written / (1024.0 * 1024.0)
                    val mbT = total / (1024.0 * 1024.0)
                    onProgress(
                        pct,
                        String.format(Locale.US, "Uploading to %s: %.1f / %.1f MB (%d%%)", gpuLabel, mbW, mbT, (frac * 100).toInt()),
                    )
                }
            }
            val code = uploadConn.responseCode
            val stream = if (code in 200..299) uploadConn.inputStream else uploadConn.errorStream
            val body = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                throw IOException("PC rejected upload (HTTP $code): ${body.take(180)}")
            }
            ScanFlightLog.ok(
                "PC_OFFLOAD",
                String.format(Locale.US, "Uploaded %d files (%.1f MB) to %s", nFiles, nBytes / (1024.0 * 1024.0), baseUrl),
            )
            parseJobStatus(body)
        } finally {
            uploadConn.disconnect()
        }

        val jobId = initialStatus.jobId
        if (jobId.isBlank()) throw IOException("PC worker returned empty job_id")

        // Persist job state inside sessionDir so reconnects know the job_id.
        runCatching {
            val stateObj = JSONObject()
                .put("job_id", jobId)
                .put("base_url", baseUrl)
                .put("mode", mode)
                .put("state", initialStatus.state)
            File(sessionDir, JOB_STATE_FILE).writeText(stateObj.toString(2))
        }

        // Poll PC job progress (30 -> 90%)
        var status = initialStatus
        var consecutiveErrors = 0
        while (status.state == "queued" || status.state == "running") {
            if (cancelFlag?.get() == true) {
                runCatching {
                    val c = (URL("$baseUrl/jobs/$jobId/cancel").openConnection() as HttpURLConnection).apply {
                        requestMethod = "POST"
                        connectTimeout = 3000
                        readTimeout = 3000
                    }
                    c.responseCode
                    c.disconnect()
                }
                throw IOException("Cancelled by user")
            }
            Thread.sleep(900L)
            status = try {
                val st = getJobStatus(baseUrl, jobId)
                consecutiveErrors = 0
                st
            } catch (e: Exception) {
                consecutiveErrors++
                if (consecutiveErrors >= 15) {
                    throw IOException("Lost connection to PC during processing (${e.message})")
                }
                continue
            }
            val barPct = 30 + (status.progressPct * 60) / 100
            val label = status.detail.ifBlank { "Processing on $gpuLabel (${status.stage})…" }
            onProgress(barPct.coerceIn(30, 90), label)
        }

        if (status.state != "done") {
            val msg = status.error ?: status.detail.ifBlank { "PC job ended with state=${status.state}" }
            ScanFlightLog.fail("PC_OFFLOAD", "PC job $jobId failed: $msg")
            throw IOException(msg)
        }

        // Download primary deliverables (.ply, mesh_ply, .splat, report JSON) -> progress 90..100%
        val toDownload = selectDownloadArtifacts(status.artifacts)
        if (toDownload.isEmpty()) {
            throw IOException("PC finished job $jobId but produced no downloadable .ply/.splat artifacts")
        }

        val downloaded = ArrayList<File>(toDownload.size)
        val splatsDir = File(ctx.filesDir, "splats").apply { mkdirs() }
        var primaryFile: File? = null
        var viewerFile: File? = null
        var meshFile: File? = null
        var objectFile: File? = null
        var objectMeshFile: File? = null
        var isGaussianSplat = false
        var copiedAnyToDownloads = false

        toDownload.forEachIndexed { idx, art ->
            val dstSessionFile = File(sessionDir, art.name)
            val basePct = 90 + (idx * 9) / toDownload.size.coerceAtLeast(1)
            onProgress(
                basePct,
                String.format(Locale.US, "Downloading %s (%.1f MB)…", art.name, art.sizeBytes / (1024.0 * 1024.0)),
            )
            downloadArtifact(baseUrl, jobId, art.name, dstSessionFile) { got, tot ->
                val frac = (got.toDouble() / tot.toDouble()).coerceIn(0.0, 1.0)
                val p = basePct + (frac * (9.0 / toDownload.size.coerceAtLeast(1))).toInt()
                onProgress(p.coerceIn(90, 99), "Downloading ${art.name} (${(frac * 100).toInt()}%)…")
            }
            downloaded += dstSessionFile

            if (art.kind in setOf("ply", "mesh_ply", "object_ply", "object_clean_ply", "object_mesh_ply", "splat_ply", "splat") ||
                art.name.equals("laser-mesh.ply", ignoreCase = true) ||
                art.name.equals("object-only.ply", ignoreCase = true) ||
                art.name.equals("object-clean.ply", ignoreCase = true) ||
                art.name.equals("object-mesh.ply", ignoreCase = true)
            ) {
                if (copyFileToDownloads(ctx, dstSessionFile, sessionDir.name)) {
                    copiedAnyToDownloads = true
                }
                val libName = "${sessionDir.name}-${art.name}"
                val libCopy = File(splatsDir, libName)
                runCatching { dstSessionFile.copyTo(libCopy, overwrite = true) }

                if (art.kind == "object_mesh_ply" || art.name.equals("object-mesh.ply", ignoreCase = true)) {
                    objectMeshFile = dstSessionFile
                } else if (art.kind == "object_clean_ply" || art.name.equals("object-clean.ply", ignoreCase = true)) {
                    objectFile = dstSessionFile
                } else if (art.kind == "object_ply" || art.name.equals("object-only.ply", ignoreCase = true)) {
                    if (objectFile == null) objectFile = dstSessionFile
                } else if (art.kind == "mesh_ply" || art.name.equals("laser-mesh.ply", ignoreCase = true)) {
                    meshFile = dstSessionFile
                } else if (art.kind == "splat_ply") {
                    primaryFile = dstSessionFile
                    viewerFile = if (libCopy.isFile) libCopy else dstSessionFile
                    isGaussianSplat = true
                } else if (art.kind == "ply" && primaryFile == null) {
                    primaryFile = dstSessionFile
                    viewerFile = if (libCopy.isFile) libCopy else dstSessionFile
                    isGaussianSplat = false
                } else if (art.kind == "splat" && primaryFile == null) {
                    primaryFile = dstSessionFile
                    viewerFile = if (libCopy.isFile) libCopy else dstSessionFile
                    isGaussianSplat = true
                }
            }
        }

        val resolvedPrimary = primaryFile ?: objectFile ?: meshFile ?: downloaded.first()
        val resolvedViewer = viewerFile ?: resolvedPrimary

        runCatching {
            val stateObj = JSONObject()
                .put("job_id", jobId)
                .put("base_url", baseUrl)
                .put("mode", status.mode)
                .put("state", "done")
                .put("primary_file", resolvedPrimary.name)
                .put("summary", status.detail)
            meshFile?.let { stateObj.put("mesh_file", it.name) }
            objectFile?.let { stateObj.put("object_file", it.name) }
            objectMeshFile?.let { stateObj.put("object_mesh_file", it.name) }
            File(sessionDir, JOB_STATE_FILE).writeText(stateObj.toString(2))
        }

        onProgress(100, status.detail.ifBlank { "Downloaded ${resolvedPrimary.name}" })
        ScanFlightLog.ok("PC_OFFLOAD", "Completed $jobId: ${resolvedPrimary.name}${meshFile?.let { " + ${it.name}" } ?: ""}${objectFile?.let { " + ${it.name}" } ?: ""} (${status.detail})")

        return OffloadResult(
            jobId = jobId,
            mode = status.mode,
            primaryFile = resolvedPrimary,
            viewerFile = resolvedViewer,
            isGaussianSplat = isGaussianSplat,
            downloadedFiles = downloaded,
            downloadsRelativeDir = if (copiedAnyToDownloads) "${Environment.DIRECTORY_DOWNLOADS}/${SessionExport.DOWNLOADS_DIR}/${sessionDir.name}" else null,
            summary = status.detail.ifBlank { "Processed on $gpuLabel in ${String.format(Locale.US, "%.1f", status.elapsedSec)} s" },
            gpuDevice = status.gpuDevice.ifBlank { gpuLabel },
            elapsedSec = status.elapsedSec,
            meshFile = meshFile,
            objectFile = objectFile,
            objectMeshFile = objectMeshFile,
        )
    }

    /**
     * Streams a guided laser-plane calibration bundle (`ba_snapshot.bin` + `calib_frames.json`)
     * directly to `POST /calibrate_plane` on TOMPPIX CUDA GPU worker. Never silently falls back
     * to phone CPU/VIO — throws an explicit error if the PC worker is offline or rejects the solve.
     */
    fun solveLaserPlaneOnPc(
        calibDir: File,
        rawBaseUrl: String,
        wolUrl: String = "",
        wolMac: String = "",
    ): GuidedLaserPlaneCalibrator.SolveResult {
        var (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 3000)
        if (!health.reachable && (wolUrl.isNotBlank() || wolMac.isNotBlank())) {
            if (triggerWakeOnLan(wolUrl, wolMac)) {
                val deadline = System.currentTimeMillis() + 45_000L
                while (System.currentTimeMillis() < deadline) {
                    Thread.sleep(2000L)
                    val resolved = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 2200)
                    baseUrl = resolved.first
                    health = resolved.second
                    if (health.reachable) break
                }
            }
        }
        if (!health.reachable) {
            throw IOException("PC CUDA worker unreachable (${parseCandidateUrls(rawBaseUrl).joinToString(" / ")}): ${health.error ?: "offline"}")
        }
        if (!health.ok) {
            throw IOException("PC CUDA worker not ready: ${health.shortSummary()}")
        }

        val conn = (URL("$baseUrl/calibrate_plane").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 10_000
            readTimeout = 120_000
            setChunkedStreamingMode(64 * 1024)
            setRequestProperty("Content-Type", "application/x-tar")
        }
        val body = try {
            conn.outputStream.use { os ->
                writeSessionTar(calibDir, os, excludeNames = emptySet())
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val errMsg = runCatching { JSONObject(text).optString("error") }.getOrNull().orEmpty()
                throw IOException(errMsg.ifBlank { "PC calibration HTTP $code: ${text.take(180)}" })
            }
            text
        } finally {
            conn.disconnect()
        }

        val j = JSONObject(body)
        if (!j.optBoolean("ok", false)) {
            throw IOException(j.optString("error", "PC CUDA plane calibration failed"))
        }
        val p = j.getJSONObject("plane")
        fun optNan(o: JSONObject, k: String): Double = if (o.isNull(k) || !o.has(k)) Double.NaN else o.optDouble(k, Double.NaN)
        val model = AutoLaserPlane.PlaneModel(
            nx = p.getDouble("nx"),
            ny = p.getDouble("ny"),
            nz = p.getDouble("nz"),
            dMm = p.getDouble("d_mm"),
            residualMadMm = p.optDouble("residual_mad_mm", 1.0),
            inlierCount = p.optInt("inlier_count", 0),
            zSpanMm = p.optDouble("z_span_mm", 0.0),
            source = AutoLaserPlane.SOURCE_VIO_GUIDED_BA,
            totalPoints = p.optInt("total_points", 0),
            activeBins = p.optInt("active_bins", 0),
            framesAccepted = p.optInt("frames_accepted", 0),
            zMinMm = optNan(p, "z_min_mm"),
            zMaxMm = optNan(p, "z_max_mm"),
            ySpanMm = optNan(p, "y_span_mm"),
            surfaceMadMm = optNan(p, "surface_mad_mm"),
            maxBinBiasMm = optNan(p, "max_bin_bias_mm"),
            sigmaDMm = optNan(p, "sigma_d_mm"),
            sigmaYawDeg = optNan(p, "sigma_yaw_deg"),
            sigmaRollDeg = optNan(p, "sigma_roll_deg"),
            tdRefinedExtraMs = optNan(j, "td_refined_extra_ms"),
            estErr30cmMm = optNan(p, "est_err_30cm_mm"),
            azimuthSpanDeg = optNan(p, "azimuth_span_deg"),
            deskMadMm = optNan(p, "desk_mad_mm"),
            calibratedAtMs = System.currentTimeMillis(),
        )
        val gpu = j.optString("gpu", "PC CUDA")
        val baRms = optNan(j, "ba_rms_px")
        val elapsed = j.optDouble("elapsed_s", 0.0)
        val solverLabel = "PC CUDA ($gpu)"
        return GuidedLaserPlaneCalibrator.SolveResult(
            plane = model,
            solverLabel = solverLabel,
            solvedOnPc = true,
            baRmsPx = baRms,
            baSurfaceMadMm = model.surfaceMadMm,
            baLandmarksUsed = j.optInt("ba_landmarks_used", 0),
            framesUsed = j.optInt("frames_used", model.framesAccepted),
            elapsedSec = elapsed,
            summary = String.format(
                Locale.US,
                "B=%.1f mm · Yaw %+.2f° · Roll %+.2f° · Desk ±%.2f mm · %.1f s on %s",
                model.baselineMm, model.yawDeg, model.rollDeg,
                if (model.deskMadMm.isFinite()) model.deskMadMm else model.residualMadMm,
                elapsed, gpu,
            ),
        )
    }

    data class PcPreScanBaResponse(
        val lockBlob: ByteArray,
        val lockedKfs: Int,
        val lockedPoints: Int,
        val summary: String,
        val jsonReport: String?,
        val gpu: String,
        val elapsedSec: Double,
    )

    /**
     * Streams a Pre-Scan `ba_snapshot.bin` directly to `POST /prescan_ba` on the PC CUDA worker
     * for full ALIKED + LightGlue+ + Wide 6-DoF Pre-Scan BA Lock.
     * Fails fast (1.5 s probe, instant skip when `activeJobs > 0` or HTTP 503) so the caller can
     * transparently fall back to the 1 s on-phone Pre-Scan BA Lock without stalling capture.
     */
    fun solvePreScanBaOnPc(
        snapFile: File,
        rawBaseUrl: String,
        maxKp: Int = 768,
    ): PcPreScanBaResponse {
        val (baseUrl, health) = resolveReachableEndpoint(rawBaseUrl, timeoutMs = 1500)
        if (!health.reachable) {
            throw IOException("PC worker unreachable (${health.error ?: "offline"})")
        }
        if (!health.ok) {
            throw IOException("PC worker not ready (${health.shortSummary()})")
        }
        if (health.activeJobs > 0) {
            throw IOException("PC worker busy (${health.activeJobs} active job)")
        }

        val conn = (URL("$baseUrl/prescan_ba").openConnection() as HttpURLConnection).apply {
            requestMethod = "POST"
            doOutput = true
            connectTimeout = 5_000
            readTimeout = 120_000
            setFixedLengthStreamingMode(snapFile.length())
            setRequestProperty("Content-Type", "application/octet-stream")
            setRequestProperty("X-Max-Kp", maxKp.coerceIn(512, 1536).toString())
        }
        val body = try {
            conn.outputStream.use { os ->
                BufferedInputStream(snapFile.inputStream(), 64 * 1024).use { ins ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = ins.read(buf)
                        if (n <= 0) break
                        os.write(buf, 0, n)
                    }
                }
            }
            val code = conn.responseCode
            val stream = if (code in 200..299) conn.inputStream else conn.errorStream
            val text = stream?.bufferedReader()?.use { it.readText() }.orEmpty()
            if (code !in 200..299) {
                val errMsg = runCatching { JSONObject(text).optString("error") }.getOrNull().orEmpty()
                throw IOException(errMsg.ifBlank { "PC Pre-Scan BA HTTP $code: ${text.take(160)}" })
            }
            text
        } finally {
            conn.disconnect()
        }

        val j = JSONObject(body)
        if (!j.optBoolean("ok", false)) {
            throw IOException(j.optString("error", "PC CUDA Pre-Scan BA rejected"))
        }
        val b64 = j.optString("lock_blob_b64", "")
        if (b64.isBlank()) {
            throw IOException("PC Pre-Scan BA response missing lock_blob_b64")
        }
        val blob = Base64.decode(b64, Base64.DEFAULT)
        if (blob.size < 20) {
            throw IOException("PC Pre-Scan BA lock blob too small (${blob.size} bytes)")
        }
        val gpu = j.optString("gpu", "PC CUDA")
        val elapsed = j.optDouble("elapsed_s", 0.0)
        val metricsJson = j.optJSONObject("metrics")?.toString()
        val summary = j.optString("summary", "").ifBlank {
            String.format(Locale.US, "PC-CUDA %d KFs · %d pts in %.1fs (%s)", j.optInt("locked_kfs", 0), j.optInt("locked_points", 0), elapsed, gpu)
        }
        return PcPreScanBaResponse(
            lockBlob = blob,
            lockedKfs = j.optInt("locked_kfs", 0),
            lockedPoints = j.optInt("locked_points", 0),
            summary = summary,
            jsonReport = metricsJson,
            gpu = gpu,
            elapsedSec = elapsed,
        )
    }

    private val DOWNLOADABLE_ARTIFACT_KINDS = setOf("ply", "mesh_ply", "object_ply", "object_clean_ply", "object_mesh_ply", "splat_ply", "splat", "report")

    private val DEFAULT_EXCLUDES = setOf(
        "raw-preview.ply",
        "laser-only.ply",
        "laser-mesh.ply",
        "laser-tuned.ply",
        "laser-tuned.stl",
        "laser-cloud-tuned.ply",
        "object-only.ply",
        "object-clean.ply",
        "object-mesh.ply",
        "object-tuned.ply",
        "object-tuned.stl",
        "object-cloud-tuned.ply",
        "fusion-cloud.ply",
        "splat.ply",
        "scene.splat",
        "exported.json",
        "pc_reconstruction_report.json",
        JOB_STATE_FILE,
    )
}
