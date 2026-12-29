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
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import java.io.BufferedWriter
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.io.OutputStreamWriter
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.Locale
import kotlin.math.abs
import kotlin.math.roundToLong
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
    private var imuThread: HandlerThread? = null
    private val imuSb = StringBuilder(64)
    private var imuCharBuf = CharArray(128)
    // Single-threaded scratch state owned exclusively by metaIo.
    private var cachedLaserDir: File? = null
    private var f32Buf: ByteBuffer = ByteBuffer.allocate(2048 * 3 * 4).order(ByteOrder.LITTLE_ENDIAN)
    private val metaRowSb = StringBuilder(384)
    private val metaCornersSb = StringBuilder(1024)
    private val metaPoseSb = StringBuilder(256)
    private val metaNameSb = StringBuilder(16)
    private var metaCharBuf = CharArray(512)
    private var cornersDirty = false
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
                imuSb.setLength(0)
                imuSb.append(type).append(',').append(tsNs).append(',')
                    .append(x).append(',').append(y).append(',').append(z).append('\n')
                val len = imuSb.length
                if (len > imuCharBuf.size) imuCharBuf = CharArray(len)
                imuSb.getChars(0, len, imuCharBuf, 0)
                w.write(imuCharBuf, 0, len)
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
        cachedLaserDir = null
        loggedLaserLayer = false
        cornersDirty = false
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
        val t = HandlerThread("es-rec-imu").apply { start() }
        val h = Handler(t.looper)
        h.post {
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-rec-imu", 2)
                }
            }
        }
        imuThread = t
        sensorManager = sm
        imuRunning = true
        sm.registerListener(imuListener, a, SensorManager.SENSOR_DELAY_FASTEST, h)
        g?.let { sm.registerListener(imuListener, it, SensorManager.SENSOR_DELAY_FASTEST, h) }
    }

    private fun stopImu() {
        if (!imuRunning) return
        imuRunning = false
        try { sensorManager?.unregisterListener(imuListener) } catch (_: Exception) {}
        sensorManager = null
        imuThread?.quitSafely()
        try { imuThread?.join(300) } catch (_: InterruptedException) {}
        imuThread = null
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
        val resultCopy = packResultForMeta(r)
        val vioCopy = vioPose?.copyOf()
        // Caller guarantees computeLaserCamQualityQ8 returns a fresh ByteArray per frame.
        val q8Ref = laserQualityQ8?.takeIf { it.isNotEmpty() }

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
                laserQualityQ8 = q8Ref,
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
            var laserCamCount = 0
            var hasPoseStr = false
            metaPoseSb.setLength(0)
            metaCornersSb.setLength(0)
            var li = FrameResult.H.LEN
            while (li + 3 <= f.result.size) {
                val kind = f.result[li].toInt()
                val stride = f.result[li + 1].toInt()
                val count = f.result[li + 2].toInt()
                val off = li + 3
                if (stride <= 0 || count < 0 || off + stride * count > f.result.size) break
                if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                    val lDir = cachedLaserDir ?: File(dir, "laser").apply { mkdirs() }.also { cachedLaserDir = it }
                    if (!loggedLaserLayer) {
                        loggedLaserLayer = true
                        safeLogI("laser layer first: count=$count dir=${lDir.absolutePath} canWrite=${lDir.canWrite()}")
                    }
                    val nFloats = count * 3
                    val nBytes = nFloats * 4
                    if (f32Buf.capacity() < nBytes) {
                        f32Buf = ByteBuffer.allocate(maxOf(nBytes, f32Buf.capacity() * 2)).order(ByteOrder.LITTLE_ENDIAN)
                    }
                    f32Buf.clear()
                    val res = f.result
                    for (k in 0 until nFloats) f32Buf.putFloat(res[off + k])
                    try {
                        val f32Name = formatFrameFileName(metaNameSb, idx, ".f32")
                        FileOutputStream(File(lDir, f32Name)).use { it.write(f32Buf.array(), 0, nBytes) }
                        laserCamCount = count
                        laserFilesWritten++
                        val q8 = f.laserQualityQ8
                        if (q8 != null && q8.size == count) {
                            runCatching {
                                val q8Name = formatFrameFileName(metaNameSb, idx, ".q8")
                                File(lDir, q8Name).writeBytes(q8)
                            }.onFailure { e ->
                                safeLogW("laser q8 write failed idx=$idx count=$count", e)
                            }
                        }
                    } catch (e: Exception) {
                        safeLogW("laser file write failed idx=$idx count=$count", e)
                    }
                } else if (kind == FrameResult.Layer.POSE && stride == 16 && count > 0) {
                    metaPoseSb.setLength(0)
                    for (k in 0 until 16) { if (k > 0) metaPoseSb.append(' '); metaPoseSb.append(f.result[off + k]) }
                    hasPoseStr = true
                } else if (kind == FrameResult.Layer.CORNERS_ID && stride == 3 && count > 0) {
                    for (k in 0 until count) {
                        val b = off + k * 3
                        metaCornersSb.append(idx).append(',').append(f.tsNs).append(',')
                            .append(f.result[b].toInt()).append(',')
                            .append(f.result[b + 1]).append(',')
                            .append(f.result[b + 2]).append('\n')
                    }
                }
                li += 3 + stride * count
            }
            val d = f.result
            fun g(slot: Int) = if (slot < d.size) d[slot] else 0f
            val row = metaRowSb
            row.setLength(0)
            row.append(idx).append(',')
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
            appendFixed(row, f.procMs, 2)
            row.append(',').append(laserCamCount).append(',')
            if (hasPoseStr) row.append(metaPoseSb)
            row.append(',')
            val vp = f.vioPose
            if (vp != null && vp.size == 16) {
                for (k in 0 until 16) { if (k > 0) row.append(' '); row.append(vp[k]) }
            }
            row.append(',').append(f.jpegName).append(',')
            if (f.focusD.isFinite() && f.focusD > 0f) appendFixed(row, f.focusD.toDouble(), 3)
            appendTwist(row, f.omegaX)
            appendTwist(row, f.omegaY)
            appendTwist(row, f.omegaZ)
            appendTwist(row, f.velX)
            appendTwist(row, f.velY)
            appendTwist(row, f.velZ)
            row.append(',')
            if (f.skewSec.isFinite() && f.skewSec > 0.0) {
                appendFixed(row, f.skewSec, 6)
            }
            row.append('\n')
            synchronized(framesLock) {
                framesWriter?.let { writeSb(it, row) }
                if (metaCornersSb.isNotEmpty()) {
                    cornersWriter?.let { writeSb(it, metaCornersSb) }
                    cornersDirty = true
                }
                if (savedFrames % 10 == 0) {
                    framesWriter?.flush()
                    if (cornersDirty) {
                        cornersWriter?.flush()
                        cornersDirty = false
                    }
                }
            }
            savedFrames++
        } catch (e: Exception) {
            safeLogW("tracker frame write failed", e)
        }
    }

    /** Copies only header + layers actually persisted by [writeMetaFrame] (`LASER_CAM`, `POSE`, `CORNERS_ID`). */
    private fun packResultForMeta(r: FrameResult): FloatArray {
        val len = r.length.coerceAtMost(r.data.size)
        val hdrLen = minOf(len, FrameResult.H.LEN)
        val src = r.data
        var total = hdrLen
        var li = FrameResult.H.LEN
        while (li + 3 <= len) {
            val kind = src[li].toInt()
            val stride = src[li + 1].toInt()
            val count = src[li + 2].toInt()
            if (stride <= 0 || count < 0 || li + 3 + stride * count > len) break
            val span = 3 + stride * count
            if ((kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) ||
                (kind == FrameResult.Layer.POSE && stride == 16 && count > 0) ||
                (kind == FrameResult.Layer.CORNERS_ID && stride == 3 && count > 0)
            ) {
                total += span
            }
            li += span
        }
        val out = FloatArray(total)
        System.arraycopy(src, 0, out, 0, hdrLen)
        var dst = hdrLen
        li = FrameResult.H.LEN
        while (li + 3 <= len) {
            val kind = src[li].toInt()
            val stride = src[li + 1].toInt()
            val count = src[li + 2].toInt()
            if (stride <= 0 || count < 0 || li + 3 + stride * count > len) break
            val span = 3 + stride * count
            if ((kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) ||
                (kind == FrameResult.Layer.POSE && stride == 16 && count > 0) ||
                (kind == FrameResult.Layer.CORNERS_ID && stride == 3 && count > 0)
            ) {
                System.arraycopy(src, li, out, dst, span)
                dst += span
            }
            li += span
        }
        return out
    }

    private fun writeSb(w: BufferedWriter, sb: StringBuilder) {
        val len = sb.length
        if (len > metaCharBuf.size) metaCharBuf = CharArray(maxOf(len, metaCharBuf.size * 2))
        sb.getChars(0, len, metaCharBuf, 0)
        w.write(metaCharBuf, 0, len)
    }

    private fun appendTwist(sb: StringBuilder, v: Float) {
        sb.append(',')
        if (v.isFinite()) appendFixed(sb, v.toDouble(), 5)
    }

    private fun appendFixed(sb: StringBuilder, value: Double, decimals: Int) {
        if (!value.isFinite() || abs(value) >= 1e9) {
            sb.append(String.format(Locale.US, "%.${decimals}f", value))
            return
        }
        val scale = when (decimals) {
            2 -> 100L
            3 -> 1_000L
            5 -> 100_000L
            6 -> 1_000_000L
            else -> {
                var s = 1L
                repeat(decimals) { s *= 10L }
                s
            }
        }
        val scaled = (abs(value) * scale).roundToLong()
        if (value < 0.0 && scaled != 0L) sb.append('-')
        val intPart = scaled / scale
        val fracPart = scaled % scale
        sb.append(intPart).append('.')
        var div = scale / 10L
        while (div >= 1L) {
            sb.append(('0'.code + ((fracPart / div) % 10L).toInt()).toChar())
            div /= 10L
        }
    }

    private fun formatFrameFileName(sb: StringBuilder, idx: Int, ext: String): String {
        sb.setLength(0)
        sb.append('f')
        if (idx < 10_000) sb.append('0')
        if (idx < 1_000) sb.append('0')
        if (idx < 100) sb.append('0')
        if (idx < 10) sb.append('0')
        sb.append(idx).append(ext)
        return sb.toString()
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
