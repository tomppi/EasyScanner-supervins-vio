package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.media.Image
import android.util.Log
import java.io.BufferedWriter
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.util.Locale
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.ThreadPoolExecutor
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

/**
 * Records what an offline tracker needs: grayscale/color frames with their sensor
 * timestamps and the core's per-frame result (board pose as ground truth),
 * lossless float32 laser scanlines (`laser/fNNNNN.f32`), plus timestamped
 * accelerometer and gyroscope samples.
 *
 * Lossless metadata + `.f32` laser writes run on a dedicated single-thread writer
 * (`capacity = 512`) completely decoupled from the 3-thread asynchronous JPEG
 * encoding pool (`capacity = 96`), so JPEG compression stalls never drop `.f32`
 * laser scanlines or `frames.csv` rows.
 */
class TrackerRecorder private constructor(
    private val context: Context?,
    private val metaJson: String,
    private val gateOnScan: Boolean,
    private val recordFrames: Boolean,
    /** Session directory prefix under tracker-debug/ ("session-" for dev, "imu-calib-" for calibration). */
    private val dirPrefix: String,
    /** Write a JPEG every Nth accepted frame; 1 writes all, 0 disables JPEG encoding (laser-only). */
    private val imageEveryN: Int,
    /** When set, record into this existing session directory instead of a new tracker-debug one. */
    private val targetDir: File?,
    /**
     * Write a full-resolution (up to 960x720) laser JPEG into `laser_img/fNNNNN.jpg` every Nth
     * active laser frame for offline QNN CNN stripe segmentation (0 = disabled). Never modifies
     * `frames.csv`'s `jpeg` column so clean Pass-1 photogrammetry keyframes are unaffected.
     */
    private val laserImgEveryN: Int,
    metaQueueCapacity: Int,
    jpegQueueCapacity: Int,
    jpegPoolThreads: Int,
    private val jpegEncoder: (nv21: ByteArray, w: Int, h: Int, quality: Int) -> ByteArray,
) {
    constructor(
        context: Context,
        metaJson: String,
        gateOnScan: Boolean = true,
        recordFrames: Boolean = true,
        /** Session directory prefix under tracker-debug/ ("session-" for dev, "imu-calib-" for calibration). */
        dirPrefix: String = "session-",
        /** Write a JPEG every Nth accepted frame; 1 writes all, 0 disables JPEG encoding (laser-only). */
        imageEveryN: Int = 1,
        /** When set, record into this existing session directory instead of a new tracker-debug one. */
        targetDir: File? = null,
        /**
         * Write a full-resolution (up to 960x720) laser JPEG into `laser_img/fNNNNN.jpg` every Nth
         * active laser frame for offline QNN CNN stripe segmentation (0 = disabled). Never modifies
         * `frames.csv`'s `jpeg` column so clean Pass-1 photogrammetry keyframes are unaffected.
         */
        laserImgEveryN: Int = 0,
    ) : this(
        context = context,
        metaJson = metaJson,
        gateOnScan = gateOnScan,
        recordFrames = recordFrames,
        dirPrefix = dirPrefix,
        imageEveryN = imageEveryN,
        targetDir = targetDir,
        laserImgEveryN = laserImgEveryN,
        metaQueueCapacity = META_QUEUE_CAPACITY,
        jpegQueueCapacity = JPEG_QUEUE_CAPACITY,
        jpegPoolThreads = JPEG_POOL_THREADS,
        jpegEncoder = ::defaultEncodeNv21ToJpeg,
    )

    /** Accepted frames counted before the row index; JPEGs are decimated with imageEveryN. */
    private var captureCount = 0L
    private var nextFrameIdx = 0
    @Volatile private var accepting = true
    @Volatile var sessionDir: File? = null
        private set
    @Volatile var savedFrames = 0
        private set
    @Volatile var droppedFrames = 0
        private set

    private val droppedJpegsCount = AtomicInteger(0)
    val droppedJpegs: Int
        get() = droppedJpegsCount.get()

    internal val framesLock = Any()
    internal val imuLock = Any()
    private val enqueueLock = Any()

    private val metaIo = Executors.newSingleThreadExecutor { r ->
        Thread({
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-tracker-meta", 4)
                }
            }
            r.run()
        }, "es-tracker-meta")
    }
    private val metaQueue = ArrayBlockingQueue<MetaFrame>(metaQueueCapacity.coerceAtLeast(1))

    private val jpegThreadSeq = AtomicInteger(0)
    private val jpegQueue = ArrayBlockingQueue<Runnable>(jpegQueueCapacity.coerceAtLeast(1))
    private val jpegPool = ThreadPoolExecutor(
        jpegPoolThreads.coerceAtLeast(1),
        jpegPoolThreads.coerceAtLeast(1),
        0L,
        TimeUnit.MILLISECONDS,
        jpegQueue,
        { r ->
            val name = "es-tracker-jpeg-${jpegThreadSeq.incrementAndGet()}"
            Thread({
                runCatching {
                    if (NativeLib.hasSuperVins) {
                        NativeLib.nativePinCurrentThreadToLittle(name, 4)
                    }
                }
                r.run()
            }, name)
        },
        ThreadPoolExecutor.AbortPolicy(),
    )

    private var framesWriter: BufferedWriter? = null
    private var imuWriter: BufferedWriter? = null
    private var cornersWriter: BufferedWriter? = null
    private var imuRunning = false
    private var sensorManager: SensorManager? = null
    @Volatile private var laserFilesWritten = 0
    private val laserImgsWritten = AtomicInteger(0)
    private val laserImgInfoWritten = AtomicBoolean(false)
    private var loggedLaserLayer = false

    private data class MetaFrame(
        val dir: File?,
        val idx: Int,
        val w: Int,
        val h: Int,
        val result: FloatArray,
        val tsNs: Long,
        val procMs: Double,
        val vioPose: DoubleArray?,
        val jpegName: String,
        val focusD: Float = Float.NaN,
        val omegaX: Float = Float.NaN,
        val omegaY: Float = Float.NaN,
        val omegaZ: Float = Float.NaN,
        val velX: Float = Float.NaN,
        val velY: Float = Float.NaN,
        val velZ: Float = Float.NaN,
        val skewSec: Double = 0.0,
        val laserQualityQ8: ByteArray? = null,
    )

    private data class JpegJob(
        val dir: File,
        val idx: Int,
        val w: Int,
        val h: Int,
        val nv21: ByteArray,
        val laserNv21: ByteArray,
        val laserW: Int,
        val laserH: Int,
    )

    internal fun recordImuSample(type: String, tsNs: Long, x: Float, y: Float, z: Float) {
        synchronized(imuLock) {
            val w = imuWriter ?: return
            try {
                w.write("$type,$tsNs,$x,$y,$z\n")
            } catch (_: Exception) {}
        }
    }

    private val imuListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val type = when (e.sensor.type) {
                Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_ACCELEROMETER -> "a"
                Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> "g"
                else -> return
            }
            recordImuSample(type, e.timestamp, e.values[0], e.values[1], e.values[2])
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    fun start(): File {
        val dir = targetDir ?: File(
            requireNotNull(context) { "TrackerRecorder requires Context when targetDir is null" }
                .let { it.getExternalFilesDir(null) ?: it.filesDir },
            "tracker-debug/" + dirPrefix + System.currentTimeMillis(),
        )
        dir.mkdirs()
        synchronized(framesLock) {
            framesWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "frames.csv")), Charsets.UTF_8))
            framesWriter?.write("frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance,reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg,focus_d,omega_x,omega_y,omega_z,vel_x,vel_y,vel_z,skew_s\n")
            framesWriter?.flush()
            cornersWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "corners.csv")), Charsets.UTF_8))
            cornersWriter?.write("frame,ts_ns,id,u,v\n")
            cornersWriter?.flush()
        }
        synchronized(imuLock) {
            imuWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "imu.csv")), Charsets.UTF_8))
            imuWriter?.write("type,ts_ns,x,y,z\n")
            imuWriter?.flush()
        }
        File(dir, "meta.json").writeText(metaJson)
        startImu()
        synchronized(enqueueLock) {
            sessionDir = dir
            accepting = true
        }
        metaIo.execute { metaDrainLoop() }
        safeLogI("tracker recording: " + dir.absolutePath)
        return dir
    }

    private fun startImu() {
        val ctx = context ?: return
        val sm = runCatching { ctx.getSystemService(Context.SENSOR_SERVICE) as? SensorManager }.getOrNull() ?: return
        val a = sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER_UNCALIBRATED)
            ?: sm.getDefaultSensor(Sensor.TYPE_ACCELEROMETER) ?: return
        val g = sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE_UNCALIBRATED)
            ?: sm.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
        sensorManager = sm
        imuRunning = true
        sm.registerListener(imuListener, a, SensorManager.SENSOR_DELAY_FASTEST)
        g?.let { sm.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_FASTEST) }
    }

    private fun stopImu() {
        if (!imuRunning) return
        imuRunning = false
        try { sensorManager?.unregisterListener(imuListener) } catch (_: Exception) {}
        sensorManager = null
    }

    enum class CaptureStatus { SKIPPED, DROPPED, LASER_ONLY, KEYFRAME }

    /** Copy the planes while the Image is valid; write `.f32`/`.q8`/CSV on `metaIo` and JPEGs on `jpegPool`. */
    fun capture(
        img: Image,
        r: FrameResult,
        procMs: Double,
        vioPose: DoubleArray? = null,
        focusD: Float = Float.NaN,
        omegaCam: FloatArray? = null,
        velCam: FloatArray? = null,
        skewSec: Double = 0.0,
        laserQualityQ8: ByteArray? = null,
    ): CaptureStatus {
        val w = img.width
        val h = img.height
        return captureRaw(
            w = w,
            h = h,
            nv21Provider = { copyMainNv21(img, w, h) },
            laserNv21Provider = { lw, lh, mainNv21 ->
                if (lw == w && lh == h && mainNv21.isNotEmpty()) {
                    mainNv21
                } else {
                    runCatching { LaserCnnNpu.downsampleImageToNv21(img, lw, lh) }
                        .getOrDefault(ByteArray(0))
                }
            },
            r = r,
            procMs = procMs,
            vioPose = vioPose,
            focusD = focusD,
            omegaCam = omegaCam,
            velCam = velCam,
            skewSec = skewSec,
            laserQualityQ8 = laserQualityQ8,
        )
    }

    private fun copyMainNv21(img: Image, w: Int, h: Int): ByteArray =
        runCatching { LaserCnnNpu.downsampleImageToNv21(img, w, h) }.getOrElse {
            val fallback = ByteArray(w * h + w * h / 2)
            val planes = img.planes
            val y = planes[0]; val u = planes[1]; val v = planes[2]
            val yBuf = y.buffer.duplicate()
            val uBuf = u.buffer.duplicate()
            val vBuf = v.buffer.duplicate()
            for (row in 0 until h) {
                yBuf.position(row * y.rowStride)
                yBuf.get(fallback, row * w, w)
            }
            var p = w * h
            for (row in 0 until h / 2) {
                val uRow = row * u.rowStride
                val vRow = row * v.rowStride
                for (col in 0 until w / 2) {
                    fallback[p++] = vBuf.get(vRow + col * v.pixelStride)
                    fallback[p++] = uBuf.get(uRow + col * u.pixelStride)
                }
            }
            fallback
        }

    internal fun captureRaw(
        w: Int,
        h: Int,
        nv21Provider: () -> ByteArray,
        laserNv21Provider: (lw: Int, lh: Int, mainNv21: ByteArray) -> ByteArray,
        r: FrameResult,
        procMs: Double,
        vioPose: DoubleArray? = null,
        focusD: Float = Float.NaN,
        omegaCam: FloatArray? = null,
        velCam: FloatArray? = null,
        skewSec: Double = 0.0,
        laserQualityQ8: ByteArray? = null,
    ): CaptureStatus {
        if (!accepting || sessionDir == null) return CaptureStatus.SKIPPED
        if (!recordFrames) return CaptureStatus.SKIPPED
        if (r.length <= FrameResult.H.SCAN_ON) return CaptureStatus.SKIPPED
        if (gateOnScan && r[FrameResult.H.SCAN_ON] < 0.5f) return CaptureStatus.SKIPPED
        if (w <= 0 || h <= 0) return CaptureStatus.SKIPPED

        val wantImage = imageEveryN > 0 && (imageEveryN == 1 || captureCount % imageEveryN == 0L)
        val laserActive = r.length > FrameResult.H.LASER_STATE && r[FrameResult.H.LASER_STATE] >= 0.5f
        val wantLaserImg = laserImgEveryN > 0 && laserActive &&
            (laserImgEveryN == 1 || captureCount % laserImgEveryN == 0L)
        captureCount++

        val lw = minOf(w, LaserCnnNpu.CNN_W) and 1.inv()
        val lh = minOf(h, LaserCnnNpu.CNN_H) and 1.inv()
        val wantsAnyJpeg = wantImage || (wantLaserImg && lw > 0 && lh > 0)
        // Skip YUV plane copies immediately when the async JPEG pool queue is already saturated so
        // lossless .f32 laser capture stays fast and zero-drop.
        val jpegPoolHasRoom = !wantsAnyJpeg || jpegQueue.remainingCapacity() > 0
        val nv21 = if (wantImage && jpegPoolHasRoom) nv21Provider() else ByteArray(0)
        val laserNv21 = if (wantLaserImg && lw > 0 && lh > 0 && jpegPoolHasRoom) {
            laserNv21Provider(lw, lh, nv21)
        } else {
            ByteArray(0)
        }

        val ox = if (omegaCam != null && omegaCam.size >= 3) omegaCam[0] else Float.NaN
        val oy = if (omegaCam != null && omegaCam.size >= 3) omegaCam[1] else Float.NaN
        val oz = if (omegaCam != null && omegaCam.size >= 3) omegaCam[2] else Float.NaN
        val vx = if (velCam != null && velCam.size >= 3) velCam[0] else Float.NaN
        val vy = if (velCam != null && velCam.size >= 3) velCam[1] else Float.NaN
        val vz = if (velCam != null && velCam.size >= 3) velCam[2] else Float.NaN
        val resultCopy = r.data.copyOf(r.length)
        val vioCopy = vioPose?.copyOf()
        val q8Copy = laserQualityQ8?.takeIf { it.isNotEmpty() }?.copyOf()

        synchronized(enqueueLock) {
            val dir = sessionDir
            if (!accepting || dir == null) return CaptureStatus.SKIPPED
            if (metaQueue.remainingCapacity() == 0) {
                droppedFrames++
                return CaptureStatus.DROPPED
            }
            val idx = nextFrameIdx++
            var mainJpegScheduled = false
            if (nv21.isNotEmpty() || laserNv21.isNotEmpty()) {
                val job = JpegJob(
                    dir = dir,
                    idx = idx,
                    w = w,
                    h = h,
                    nv21 = nv21,
                    laserNv21 = laserNv21,
                    laserW = if (laserNv21.isNotEmpty()) lw else 0,
                    laserH = if (laserNv21.isNotEmpty()) lh else 0,
                )
                val accepted = try {
                    jpegPool.execute { writeJpegJob(job) }
                    true
                } catch (_: RejectedExecutionException) {
                    droppedJpegsCount.incrementAndGet()
                    false
                }
                mainJpegScheduled = accepted && nv21.isNotEmpty()
            } else if (wantsAnyJpeg && !jpegPoolHasRoom) {
                droppedJpegsCount.incrementAndGet()
            }

            val metaFrame = MetaFrame(
                dir = dir,
                idx = idx,
                w = w,
                h = h,
                result = resultCopy,
                tsNs = r.timestampNs,
                procMs = procMs,
                vioPose = vioCopy,
                jpegName = if (mainJpegScheduled) "f%05d.jpg".format(Locale.US, idx) else "",
                focusD = focusD,
                omegaX = ox,
                omegaY = oy,
                omegaZ = oz,
                velX = vx,
                velY = vy,
                velZ = vz,
                skewSec = skewSec,
                laserQualityQ8 = q8Copy,
            )
            if (!metaQueue.offer(metaFrame)) {
                droppedFrames++
                return CaptureStatus.DROPPED
            }
            return if (mainJpegScheduled) CaptureStatus.KEYFRAME else CaptureStatus.LASER_ONLY
        }
    }

    private fun metaDrainLoop() {
        while (true) {
            val f = try {
                metaQueue.poll(50, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                if (!accepting && metaQueue.isEmpty()) return
                null
            }
            if (f == null) {
                if (!accepting && metaQueue.isEmpty()) return
                continue
            }
            if (f.idx < 0) return
            writeMetaFrame(f)
        }
    }

    private fun ensureLaserImgInfoWritten(dir: File, srcW: Int, srcH: Int, dstW: Int, dstH: Int) {
        if (srcW <= 0 || srcH <= 0) return
        if (laserImgInfoWritten.compareAndSet(false, true)) {
            runCatching {
                val laserImgDir = File(dir, "laser_img")
                if (!laserImgDir.isDirectory) laserImgDir.mkdirs()
                File(laserImgDir, "info.json").writeText(
                    """{"src_w":$srcW,"src_h":$srcH,"dst_w":$dstW,"dst_h":$dstH}"""
                )
            }
        }
    }

    private fun writeJpegJob(job: JpegJob) {
        val dir = job.dir
        val idx = job.idx
        try {
            var mainJpegBytes: ByteArray? = null
            if (job.nv21.isNotEmpty() && job.w > 0 && job.h > 0) {
                val bytes = jpegEncoder(job.nv21, job.w, job.h, MAIN_JPEG_QUALITY)
                mainJpegBytes = bytes
                File(dir, "f%05d.jpg".format(Locale.US, idx)).writeBytes(bytes)
            }
            if (job.laserNv21.isNotEmpty() && job.laserW > 0 && job.laserH > 0) {
                val laserImgDir = File(dir, "laser_img")
                if (!laserImgDir.isDirectory) laserImgDir.mkdirs()
                ensureLaserImgInfoWritten(dir, job.w, job.h, job.laserW, job.laserH)
                val laserBytes = if (mainJpegBytes != null && job.laserNv21 === job.nv21 && job.laserW == job.w && job.laserH == job.h) {
                    mainJpegBytes
                } else {
                    jpegEncoder(job.laserNv21, job.laserW, job.laserH, LASER_IMG_JPEG_QUALITY)
                }
                runCatching {
                    File(laserImgDir, "f%05d.jpg".format(Locale.US, idx)).writeBytes(laserBytes)
                    laserImgsWritten.incrementAndGet()
                }.onFailure { e ->
                    safeLogW("laser_img write failed idx=$idx", e)
                }
            }
        } catch (e: Exception) {
            safeLogW("tracker jpeg write failed idx=$idx", e)
        }
    }

    private fun writeMetaFrame(f: MetaFrame) {
        val dir = f.dir ?: sessionDir ?: return
        val idx = f.idx
        try {
            // Always persist tiny laser_img/info.json (src_w, src_h) even when heavy laser_img/*.jpg
            // recording is disabled (PC-offload default), because LaserPostBaRefiner & trajectory.py
            // read src_h from laser_img/info.json for exact rolling-shutter row height!
            if (f.w > 0 && f.h > 0 && !laserImgInfoWritten.get()) {
                val lw = minOf(f.w, LaserCnnNpu.CNN_W) and 1.inv()
                val lh = minOf(f.h, LaserCnnNpu.CNN_H) and 1.inv()
                ensureLaserImgInfoWritten(dir, f.w, f.h, lw, lh)
            }
            var laserDir: File? = null
            var laserCamCount = 0
            var poseStr = ""
            val corners = StringBuilder(1024)
            var li = FrameResult.H.LEN
            while (li + 3 <= f.result.size) {
                val kind = f.result[li].toInt()
                val stride = f.result[li + 1].toInt()
                val count = f.result[li + 2].toInt()
                val off = li + 3
                if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                    val lDir = laserDir ?: File(dir, "laser").apply { mkdirs() }.also { laserDir = it }
                    if (!loggedLaserLayer) {
                        loggedLaserLayer = true
                        safeLogI("laser layer first: count=$count dir=${lDir.absolutePath} canWrite=${lDir.canWrite()}")
                    }
                    val bb = java.nio.ByteBuffer.allocate(count * 3 * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    for (k in 0 until count * 3) bb.putFloat(f.result[off + k])
                    try {
                        File(lDir, "f%05d.f32".format(Locale.US, idx)).writeBytes(bb.array())
                        laserCamCount = count
                        laserFilesWritten++
                        val q8 = f.laserQualityQ8
                        if (q8 != null && q8.size == count) {
                            runCatching {
                                File(lDir, "f%05d.q8".format(Locale.US, idx)).writeBytes(q8)
                            }.onFailure { e ->
                                safeLogW("laser q8 write failed idx=$idx count=$count", e)
                            }
                        }
                    } catch (e: Exception) {
                        safeLogW("laser file write failed idx=$idx count=$count", e)
                    }
                } else if (kind == FrameResult.Layer.POSE && stride == 16) {
                    val sb = StringBuilder(256)
                    for (k in 0 until 16) { if (k > 0) sb.append(' '); sb.append(f.result[off + k]) }
                    poseStr = sb.toString()
                } else if (kind == FrameResult.Layer.CORNERS_ID && stride == 3 && count > 0) {
                    for (k in 0 until count) {
                        val b = off + k * 3
                        corners.append(idx).append(',').append(f.tsNs).append(',')
                            .append(f.result[b].toInt()).append(',')
                            .append(f.result[b + 1]).append(',')
                            .append(f.result[b + 2]).append('\n')
                    }
                }
                if (stride <= 0) break
                li += 3 + stride * count
            }
            val d = f.result
            fun g(slot: Int) = if (slot < d.size) d[slot] else 0f
            val row = StringBuilder(160)
                .append(idx).append(',')
                .append(f.tsNs).append(',')
                .append(g(FrameResult.H.SCAN_ON)).append(',')
                .append(g(FrameResult.H.DETECTED)).append(',')
                .append(g(FrameResult.H.N_CORNERS)).append(',')
                .append(g(FrameResult.H.CAM_X)).append(',')
                .append(g(FrameResult.H.CAM_Y)).append(',')
                .append(g(FrameResult.H.CAM_Z)).append(',')
                .append(g(FrameResult.H.ROLL)).append(',')
                .append(g(FrameResult.H.PITCH)).append(',')
                .append(g(FrameResult.H.YAW)).append(',')
                .append(g(FrameResult.H.DISTANCE)).append(',')
                .append(g(FrameResult.H.REPROJ_RMS)).append(',')
                .append(g(FrameResult.H.FX)).append(',')
                .append(g(FrameResult.H.FY)).append(',')
                .append(g(FrameResult.H.CX)).append(',')
                .append(g(FrameResult.H.CY)).append(',')
                .append(g(FrameResult.H.LASER_STATE)).append(',')
                .append(g(FrameResult.H.LASER_POINTS)).append(',')
                .append(String.format(Locale.US, "%.2f", f.procMs)).append(',')
                .append(laserCamCount).append(',')
                .append(poseStr).append(',')
            val vp = f.vioPose
            val sb2 = StringBuilder(256)
            if (vp != null && vp.size == 16) {
                for (k in 0 until 16) { if (k > 0) sb2.append(' '); sb2.append(vp[k]) }
            }
            row.append(sb2.toString())
            row.append(',').append(f.jpegName)
            row.append(',').append(if (f.focusD.isFinite() && f.focusD > 0f) String.format(Locale.US, "%.3f", f.focusD) else "")
            fun appendTwist(v: Float) {
                row.append(',')
                if (v.isFinite()) row.append(String.format(Locale.US, "%.5f", v))
            }
            appendTwist(f.omegaX)
            appendTwist(f.omegaY)
            appendTwist(f.omegaZ)
            appendTwist(f.velX)
            appendTwist(f.velY)
            appendTwist(f.velZ)
            row.append(',')
            if (f.skewSec.isFinite() && f.skewSec > 0.0) {
                row.append(String.format(Locale.US, "%.6f", f.skewSec))
            }
            row.append('\n')
            synchronized(framesLock) {
                framesWriter?.write(row.toString())
                if (corners.isNotEmpty()) cornersWriter?.write(corners.toString())
                if (savedFrames % 10 == 0) {
                    framesWriter?.flush()
                    cornersWriter?.flush()
                }
            }
            savedFrames++
        } catch (e: Exception) {
            safeLogW("tracker frame write failed", e)
        }
    }

    fun stop() {
        val dir: File?
        synchronized(enqueueLock) {
            accepting = false
            dir = sessionDir
        }
        stopImu()
        val deadlineNs = System.nanoTime() + TimeUnit.MILLISECONDS.toNanos(STOP_DRAIN_TIMEOUT_MS)
        if (dir != null) {
            // Non-blocking wake-up sentinel placed strictly behind all accepted frames; if metaQueue
            // is full, metaDrainLoop still drains every queued frame and exits once !accepting && empty.
            metaQueue.offer(META_SENTINEL)
        }
        metaIo.shutdown()
        jpegPool.shutdown()
        val metaWaitMs = TimeUnit.NANOSECONDS.toMillis(deadlineNs - System.nanoTime()).coerceAtLeast(1L)
        try {
            metaIo.awaitTermination(metaWaitMs, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        val jpegWaitMs = TimeUnit.NANOSECONDS.toMillis(deadlineNs - System.nanoTime()).coerceAtLeast(1L)
        try {
            jpegPool.awaitTermination(jpegWaitMs, TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
        }
        sessionDir = null
        synchronized(framesLock) {
            try { framesWriter?.flush(); framesWriter?.close() } catch (_: Exception) {}
            try { cornersWriter?.flush(); cornersWriter?.close() } catch (_: Exception) {}
            framesWriter = null
            cornersWriter = null
        }
        synchronized(imuLock) {
            try { imuWriter?.flush(); imuWriter?.close() } catch (_: Exception) {}
            imuWriter = null
        }
        if (dir != null) {
            safeLogI(
                "tracker recording stopped: ${dir.absolutePath} frames=$savedFrames " +
                    "laserFiles=$laserFilesWritten laserImgs=${laserImgsWritten.get()} " +
                    "dropped=$droppedFrames droppedJpegs=${droppedJpegsCount.get()}"
            )
        }
    }

    companion object {
        private const val TAG = "EasyScanner"
        internal const val META_QUEUE_CAPACITY = 512
        internal const val JPEG_QUEUE_CAPACITY = 96
        internal const val JPEG_POOL_THREADS = 3
        internal const val MAIN_JPEG_QUALITY = 95
        internal const val LASER_IMG_JPEG_QUALITY = 95
        internal const val STOP_DRAIN_TIMEOUT_MS = 8_000L

        private val META_SENTINEL = MetaFrame(
            dir = null,
            idx = -1,
            w = 0,
            h = 0,
            result = FloatArray(0),
            tsNs = 0L,
            procMs = 0.0,
            vioPose = null,
            jpegName = "",
        )

        private fun defaultEncodeNv21ToJpeg(nv21: ByteArray, w: Int, h: Int, quality: Int): ByteArray {
            val bos = ByteArrayOutputStream(maxOf(128 * 1024, (w * h) / 4))
            YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), quality, bos)
            return bos.toByteArray()
        }

        private fun safeLogI(msg: String) {
            runCatching { Log.i(TAG, msg) }
        }

        private fun safeLogW(msg: String, tr: Throwable? = null) {
            runCatching {
                if (tr != null) Log.w(TAG, msg, tr) else Log.w(TAG, msg)
            }
        }

        internal fun createForTest(
            targetDir: File,
            metaJson: String = "{}",
            gateOnScan: Boolean = false,
            recordFrames: Boolean = true,
            imageEveryN: Int = 1,
            laserImgEveryN: Int = 0,
            metaQueueCapacity: Int = META_QUEUE_CAPACITY,
            jpegQueueCapacity: Int = JPEG_QUEUE_CAPACITY,
            jpegPoolThreads: Int = JPEG_POOL_THREADS,
            jpegEncoder: (nv21: ByteArray, w: Int, h: Int, quality: Int) -> ByteArray = { nv21, _, _, _ -> nv21 },
        ): TrackerRecorder = TrackerRecorder(
            context = null,
            metaJson = metaJson,
            gateOnScan = gateOnScan,
            recordFrames = recordFrames,
            dirPrefix = "test-",
            imageEveryN = imageEveryN,
            targetDir = targetDir,
            laserImgEveryN = laserImgEveryN,
            metaQueueCapacity = metaQueueCapacity,
            jpegQueueCapacity = jpegQueueCapacity,
            jpegPoolThreads = jpegPoolThreads,
            jpegEncoder = jpegEncoder,
        )
    }
}
