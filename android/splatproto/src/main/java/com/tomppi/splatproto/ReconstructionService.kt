package com.tomppi.splatproto

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.json.JSONObject
import java.io.File
import kotlin.concurrent.thread

/** What the reconstruction is doing; observed by the UI. */
sealed interface Job {
    data object Idle : Job
    data class Running(val scan: Scan, val stage: String, val fraction: Float, val cancelling: Boolean = false) : Job
    data class Done(val scan: Scan) : Job
    data class Failed(val scan: Scan, val message: String) : Job
}

/**
 * Runs a reconstruction in a foreground service, so it survives the user leaving the app or
 * the screen turning off. Progress is shown in a notification with a Cancel action.
 */
class ReconstructionService : Service() {
    companion object {
        private const val CHANNEL = "reconstruction"
        private const val NOTIFICATION = 1
        private const val EXTRA_SCAN = "scan"
        private const val EXTRA_SKIP_DENSE = "skip_dense"
        private const val ACTION_CANCEL = "com.tomppi.splatproto.CANCEL"

        private val _state = MutableStateFlow<Job>(Job.Idle)
        val state: StateFlow<Job> = _state
        @Volatile private var cancel = false

        internal fun runReconstructSync(
            context: Context,
            scan: Scan,
            nativeOptions: IntArray,
            progress: NativeCore.Progress,
        ): Result<JSONObject> {
            val loaded = scan.load() ?: return Result.failure(IllegalStateException("scan.json is missing or damaged"))
            val cams = loaded.cameras
            val imgs = loaded.images.filter { File(scan.imagesDir, it.file).exists() }
            if (imgs.size < 3) return Result.failure(IllegalStateException("Need at least three keyframes"))
            val camArr = DoubleArray(cams.size * 15)
            val flags = IntArray(cams.size)
            cams.forEachIndexed { k, c ->
                val i = c.intr
                val p = c.position
                doubleArrayOf(
                    c.index.toDouble(), i.width.toDouble(), i.height.toDouble(), i.fx, i.fy, i.cx, i.cy,
                    i.k1, i.k2, i.p1, i.p2, i.k3,
                    p?.get(0)?.toDouble() ?: 0.0, p?.get(1)?.toDouble() ?: 0.0, p?.get(2)?.toDouble() ?: 0.0,
                ).copyInto(camArr, k * 15)
                flags[k] = (if (i.calibrated) 1 else 0) or (if (p != null) 2 else 0)
            }
            val camByIdx = cams.associateBy { it.index }
            val up = FloatArray(imgs.size * 3)
            imgs.forEachIndexed { k, im -> im.up.copyInto(up, k * 3) }
            val motion = DoubleArray(imgs.size * 12)
            imgs.forEachIndexed { k, im ->
                val g = im.gyro
                val base = camByIdx[im.camera]?.intr
                var fxScale = 1.0
                var fyScale = 1.0
                var dCxPx = 0.0
                var dCyPx = 0.0
                if (im.hasFocusIntrinsics && base != null && base.fx > 10.0 && base.fy > 10.0) {
                    val fxs = im.fx / base.fx
                    val fys = im.fy / base.fy
                    val dcx = im.cx - base.cx
                    val dcy = im.cy - base.cy
                    if (fxs in 0.90..1.10 && fys in 0.90..1.10 && kotlin.math.abs(dcx) <= 40.0 && kotlin.math.abs(dcy) <= 40.0) {
                        fxScale = fxs; fyScale = fys; dCxPx = dcx; dCyPx = dcy
                    }
                }
                val sharpVal = if (im.sharpness.isFinite() && im.sharpness > 0f) im.sharpness.toDouble() else 0.0
                val smearVal = if (im.pixelSmearPx.isFinite() && im.pixelSmearPx >= 0f) im.pixelSmearPx.toDouble() else -1.0
                doubleArrayOf(
                    im.timestampNs / 1e9, im.rsSkewNs / 1e9,
                    g?.get(0)?.toDouble() ?: 0.0, g?.get(1)?.toDouble() ?: 0.0, g?.get(2)?.toDouble() ?: 0.0,
                    if (g != null) 1.0 else 0.0,
                    fxScale, fyScale, dCxPx, dCyPx,
                    sharpVal, smearVal,
                ).copyInto(motion, k * 12)
            }
            val vioGlobalBaVerified = runCatching {
                val repFile = File(scan.dir, "vio_loop_report.json")
                if (repFile.isFile) {
                    val obj = org.json.JSONObject(repFile.readText())
                    obj.optBoolean("used_global_6dof_ba", false) || obj.optBoolean("used_laser_p2pl", false)
                } else false
            }.getOrDefault(false)
            val imageVio = DoubleArray(imgs.size * 16)
            val imageVioFlags = IntArray(imgs.size)
            imgs.forEachIndexed { k, im ->
                val vp = im.vioPose
                if (vp != null && vp.size == 16 && vp.all { it.isFinite() }) {
                    vp.copyInto(imageVio, k * 16)
                    // Bit 0 = hasVio, Bit 1 = poses already globally bundle-adjusted (HTP FP16 BA / Laser P2Pl)
                    imageVioFlags[k] = if (vioGlobalBaVerified) 3 else 1
                }
            }
            val wantNeural = nativeOptions.size <= PipelineSettings.OPT_FEATURE_MODE ||
                nativeOptions[PipelineSettings.OPT_FEATURE_MODE] != PipelineSettings.FEATURE_MODE_SIFT_ONLY
            val wantDense = nativeOptions.isEmpty() || nativeOptions[0] != 0
            if (wantDense) {
                DiffMvsAssets.ensureAndConfigure(context)
            }
            val neuralBridge = if (wantNeural) NeuralFeatureBridge.open(context) else null
            val json = try {
                NativeCore.reconstruct(
                    camArr, flags,
                    imgs.map { File(scan.imagesDir, it.file).absolutePath }.toTypedArray(),
                    imgs.map { it.camera }.toIntArray(), imgs.map { it.rig }.toIntArray(), up, motion,
                    imageVio, imageVioFlags,
                    scan.dir.absolutePath, scan.imagesDir.absolutePath, nativeOptions, progress,
                    neuralBridge,
                )
            } finally {
                neuralBridge?.close()
            }
            val report = runCatching { JSONObject(json) }.getOrElse { return Result.failure(it) }
            return if (report.optBoolean("ok")) Result.success(report)
            else Result.failure(IllegalStateException(report.optString("message", "Reconstruction failed")))
        }

        fun start(ctx: Context, scan: Scan, skipDense: Boolean = false) {
            if (_state.value is Job.Running) return
            cancel = false
            _state.value = Job.Running(scan, "Starting", 0f)
            val i = Intent(ctx, ReconstructionService::class.java)
                .putExtra(EXTRA_SCAN, scan.dir.absolutePath)
                .putExtra(EXTRA_SKIP_DENSE, skipDense)
            runCatching { ctx.startForegroundService(i) }.onFailure {
                _state.value = Job.Failed(scan, "Could not start the reconstruction service: ${it.message}")
            }
        }

        fun cancel() {
            cancel = true
            (_state.value as? Job.Running)?.let { _state.value = it.copy(cancelling = true) }
        }

        /** The UI has shown the result. */
        fun acknowledge() {
            if (_state.value !is Job.Running) _state.value = Job.Idle
        }
    }

    private lateinit var manager: NotificationManager
    private var lastNotified = 0L

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_CANCEL) { cancel(); return START_NOT_STICKY }
        val dir = intent?.getStringExtra(EXTRA_SCAN) ?: run { stopSelf(); return START_NOT_STICKY }
        val scan = Scan(File(dir))
        manager = getSystemService(NotificationManager::class.java)
        manager.createNotificationChannel(NotificationChannel(CHANNEL, "Reconstruction", NotificationManager.IMPORTANCE_LOW))
        val n = notification(scan, "Starting", 0f)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.UPSIDE_DOWN_CAKE) {
            startForeground(NOTIFICATION, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE)
        } else {
            startForeground(NOTIFICATION, n)
        }
        val ps = PipelineSettings.load(this)
        val scanMetaMarkerMm = runCatching {
            if (scan.meta.isFile) JSONObject(scan.meta.readText()).optDouble("markerSizeMm", 0.0) else 0.0
        }.getOrDefault(0.0)
        val markerMm = when {
            scanMetaMarkerMm.isFinite() && scanMetaMarkerMm > 0.0 -> kotlin.math.round(scanMetaMarkerMm).toInt()
            ps.sfmMarkerMm > 0f -> kotlin.math.round(ps.sfmMarkerMm).toInt()
            else -> Settings.markerSizeMm(this)
        }
        val skipDense = intent?.getBooleanExtra(EXTRA_SKIP_DENSE, false) == true
        val nativeOptions = ps.toNativeOptions(markerMm).also { opts ->
            if (skipDense && opts.isNotEmpty()) opts[0] = 0
        }
        thread(name = "parallax-reconstruction") {
            val result = runWithNativeOptions(scan, nativeOptions) { stage, f ->
                _state.value = Job.Running(scan, stage, f, cancel)
                val now = System.currentTimeMillis()
                if (now - lastNotified > 500) {
                    lastNotified = now
                    manager.notify(NOTIFICATION, notification(scan, stage, f))
                }
                !cancel
            }
            _state.value = result.fold({ Job.Done(scan) }, { Job.Failed(scan, it.message?.lineSequence()?.firstOrNull() ?: "Failed") })
            stopForeground(STOP_FOREGROUND_REMOVE)
            stopSelf()
        }
        return START_NOT_STICKY
    }

    /**
     * Runs Parallax reconstruction through [NativeCore.reconstruct] forwarding the complete
     * 11-slot [nativeOptions] (including `sfmMatchWindow`, `sfmRatio`, `sfmMaxReproj`,
     * `sfmMinTriAngle`, and `sfmRollingShutter`, P2-16).
     */
    private fun runWithNativeOptions(
        scan: Scan,
        nativeOptions: IntArray,
        progress: NativeCore.Progress,
    ): Result<JSONObject> = runReconstructSync(this, scan, nativeOptions, progress)

    private fun notification(scan: Scan, stage: String, fraction: Float): Notification {
        val open = PendingIntent.getActivity(this, 0, Intent(this, PipelineActivity::class.java)
            .addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP), PendingIntent.FLAG_IMMUTABLE)
        val cancelIntent = PendingIntent.getService(this, 1, Intent(this, ReconstructionService::class.java)
            .setAction(ACTION_CANCEL), PendingIntent.FLAG_IMMUTABLE)
        return Notification.Builder(this, CHANNEL)
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Reconstructing ${scan.title}")
            .setContentText("$stage · ${(fraction * 100).toInt()} %")
            .setProgress(100, (fraction * 100).toInt(), false)
            .setOngoing(true)
            .setOnlyAlertOnce(true)
            .setContentIntent(open)
            .addAction(Notification.Action.Builder(null, "Cancel", cancelIntent).build())
            .build()
    }
}

/** Small persistent settings. */
object Settings {
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("settings", Context.MODE_PRIVATE)
    /** Edge length of the printed ArUco scale marker (mm); 0 = not used. */
    fun markerSizeMm(ctx: Context): Int = prefs(ctx).getInt("markerSizeMm", 0)
    fun setMarkerSizeMm(ctx: Context, mm: Int) = prefs(ctx).edit().putInt("markerSizeMm", mm).apply()
}
