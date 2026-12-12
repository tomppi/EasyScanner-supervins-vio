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
import java.util.concurrent.TimeUnit

/**
 * Records what an offline tracker needs: grayscale frames with their sensor
 * timestamps and the core's per-frame result (board pose as ground truth),
 * plus timestamped accelerometer and gyroscope samples.
 *
 * Enabled from Settings -> Development -> "Record tracker debug data". While
 * it is on, every processed frame of an active scan is JPEG-encoded on a
 * worker thread and written under
 *   Android/data/<package>/files/tracker-debug/session-<epoch>/
 * next to frames.csv, imu.csv and meta.json. Pull that directory over adb.
 */
class TrackerRecorder(
    private val context: Context,
    private val metaJson: String,
    private val gateOnScan: Boolean = true,
    private val recordFrames: Boolean = true,
    /** Session directory prefix under tracker-debug/ ("session-" for dev, "imu-calib-" for calibration). */
    private val dirPrefix: String = "session-",
    /** Write a JPEG every Nth accepted frame; 1 writes all, 0 disables JPEG encoding (laser-only). */
    private val imageEveryN: Int = 1,
    /** When set, record into this existing session directory instead of a new tracker-debug one. */
    private val targetDir: File? = null,
    /**
     * Write a full-resolution (up to 960x720) laser JPEG into `laser_img/fNNNNN.jpg` every Nth
     * active laser frame for offline QNN CNN stripe segmentation (0 = disabled). Never modifies
     * `frames.csv`'s `jpeg` column so clean Pass-1 photogrammetry keyframes are unaffected.
     */
    private val laserImgEveryN: Int = 0,
) {
    /** Accepted frames counted before the row index; JPEGs are decimated with imageEveryN. */
    private var captureCount = 0L
    @Volatile private var accepting = true
    @Volatile var sessionDir: File? = null
        private set
    @Volatile var savedFrames = 0
        private set
    @Volatile var droppedFrames = 0
        private set

    private val lock = Any()
    private val io = Executors.newSingleThreadExecutor { r -> Thread(r, "es-tracker-rec") }
    private val queue = ArrayBlockingQueue<Frame>(if (imageEveryN == 0) 32 else 12)
    private var framesWriter: BufferedWriter? = null
    private var imuWriter: BufferedWriter? = null
    private var cornersWriter: BufferedWriter? = null
    private var imuRunning = false
    private var sensorManager: SensorManager? = null
    private var laserFilesWritten = 0
    private var laserImgsWritten = 0
    private var laserImgInfoWritten = false
    private var loggedLaserLayer = false

    private data class Frame(
        val nv21: ByteArray,
        val w: Int,
        val h: Int,
        val result: FloatArray,
        val tsNs: Long,
        val procMs: Double,
        val vioPose: DoubleArray?,
        val focusD: Float = Float.NaN,
        val laserNv21: ByteArray = ByteArray(0),
        val laserW: Int = 0,
        val laserH: Int = 0,
        val omegaX: Float = Float.NaN,
        val omegaY: Float = Float.NaN,
        val omegaZ: Float = Float.NaN,
        val velX: Float = Float.NaN,
        val velY: Float = Float.NaN,
        val velZ: Float = Float.NaN,
        val skewSec: Double = 0.0,
    )

    private val imuListener = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            val w = imuWriter ?: return
            val type = when (e.sensor.type) {
                Sensor.TYPE_ACCELEROMETER_UNCALIBRATED, Sensor.TYPE_ACCELEROMETER -> "a"
                Sensor.TYPE_GYROSCOPE_UNCALIBRATED, Sensor.TYPE_GYROSCOPE -> "g"
                else -> return
            }
            synchronized(lock) {
                try {
                    w.write(type + "," + e.timestamp + "," + e.values[0] + "," + e.values[1] + "," + e.values[2] + "\n")
                } catch (_: Exception) {}
            }
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    fun start(): File {
        val root = context.getExternalFilesDir(null) ?: context.filesDir
        val dir = targetDir ?: File(root, "tracker-debug/" + dirPrefix + System.currentTimeMillis())
        dir.mkdirs()
        framesWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "frames.csv")), Charsets.UTF_8))
        framesWriter?.write("frame,ts_ns,scan_on,detected,corners,cam_x,cam_y,cam_z,roll,pitch,yaw,distance,reproj_rms,fx,fy,cx,cy,laser_state,laser_points,proc_ms,laser_cam_count,pose16,vio_pose16,jpeg,focus_d,omega_x,omega_y,omega_z,vel_x,vel_y,vel_z,skew_s\n")
        framesWriter?.flush()
        imuWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "imu.csv")), Charsets.UTF_8))
        imuWriter?.write("type,ts_ns,x,y,z\n")
        imuWriter?.flush()
        cornersWriter = BufferedWriter(OutputStreamWriter(FileOutputStream(File(dir, "corners.csv")), Charsets.UTF_8))
        cornersWriter?.write("frame,ts_ns,id,u,v\n")
        cornersWriter?.flush()
        File(dir, "meta.json").writeText(metaJson)
        startImu()
        accepting = true
        io.execute { drainLoop() }
        sessionDir = dir
        Log.i(TAG, "tracker recording: " + dir.absolutePath)
        return dir
    }

    private fun startImu() {
        val sm = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager ?: return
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

    /** Copy the planes while the Image is valid; encode and write on the IO thread. */
    fun capture(
        img: Image,
        r: FrameResult,
        procMs: Double,
        vioPose: DoubleArray? = null,
        focusD: Float = Float.NaN,
        omegaCam: FloatArray? = null,
        velCam: FloatArray? = null,
        skewSec: Double = 0.0,
    ): CaptureStatus {
        if (!accepting || sessionDir == null) return CaptureStatus.SKIPPED
        if (!recordFrames) return CaptureStatus.SKIPPED
        if (r.length <= FrameResult.H.SCAN_ON) return CaptureStatus.SKIPPED
        if (gateOnScan && r[FrameResult.H.SCAN_ON] < 0.5f) return CaptureStatus.SKIPPED
        val w = img.width
        val h = img.height
        if (w <= 0 || h <= 0) return CaptureStatus.SKIPPED
        val wantImage = imageEveryN > 0 && (imageEveryN == 1 || captureCount % imageEveryN == 0L)
        val laserActive = r.length > FrameResult.H.LASER_STATE && r[FrameResult.H.LASER_STATE] >= 0.5f
        val wantLaserImg = laserImgEveryN > 0 && laserActive &&
            (laserImgEveryN == 1 || captureCount % laserImgEveryN == 0L)
        captureCount++
        val lw = minOf(w, LaserCnnNpu.CNN_W) and 1.inv()
        val lh = minOf(h, LaserCnnNpu.CNN_H) and 1.inv()
        val nv21: ByteArray
        if (wantImage) {
            nv21 = runCatching { LaserCnnNpu.downsampleImageToNv21(img, w, h) }.getOrElse {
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
        } else {
            nv21 = ByteArray(0)
        }
        val laserNv21 = if (wantLaserImg && lw > 0 && lh > 0) {
            if (wantImage && lw == w && lh == h && nv21.isNotEmpty()) {
                nv21
            } else {
                runCatching { LaserCnnNpu.downsampleImageToNv21(img, lw, lh) }
                    .getOrDefault(ByteArray(0))
            }
        } else ByteArray(0)
        val ox = if (omegaCam != null && omegaCam.size >= 3) omegaCam[0] else Float.NaN
        val oy = if (omegaCam != null && omegaCam.size >= 3) omegaCam[1] else Float.NaN
        val oz = if (omegaCam != null && omegaCam.size >= 3) omegaCam[2] else Float.NaN
        val vx = if (velCam != null && velCam.size >= 3) velCam[0] else Float.NaN
        val vy = if (velCam != null && velCam.size >= 3) velCam[1] else Float.NaN
        val vz = if (velCam != null && velCam.size >= 3) velCam[2] else Float.NaN
        val frame = Frame(
            nv21, w, h, r.data.copyOf(r.length), r.timestampNs, procMs, vioPose?.copyOf(), focusD,
            laserNv21 = laserNv21,
            laserW = if (laserNv21.isNotEmpty()) lw else 0,
            laserH = if (laserNv21.isNotEmpty()) lh else 0,
            omegaX = ox,
            omegaY = oy,
            omegaZ = oz,
            velX = vx,
            velY = vy,
            velZ = vz,
            skewSec = skewSec,
        )
        if (!queue.offer(frame)) {
            droppedFrames++
            return CaptureStatus.DROPPED
        }
        return if (wantImage) CaptureStatus.KEYFRAME else CaptureStatus.LASER_ONLY
    }

    private fun drainLoop() {
        while (true) {
            val f = try {
                queue.poll(200, TimeUnit.MILLISECONDS)
            } catch (_: InterruptedException) {
                if (!accepting && queue.isEmpty()) return
                null
            } ?: continue
            if (f.w == 0) return
            writeFrame(f)
        }
    }

    private fun writeFrame(f: Frame) {
        val dir = sessionDir ?: return
        val idx = savedFrames
        try {
            var mainJpegBytes: ByteArray? = null
            val name = if (f.nv21.isNotEmpty()) {
                val bos = ByteArrayOutputStream(256 * 1024)
                YuvImage(f.nv21, ImageFormat.NV21, f.w, f.h, null).compressToJpeg(Rect(0, 0, f.w, f.h), 88, bos)
                val bytes = bos.toByteArray()
                mainJpegBytes = bytes
                val n = "f%05d.jpg".format(Locale.US, idx)
                File(dir, n).writeBytes(bytes)
                n
            } else ""
            if (f.laserNv21.isNotEmpty() && f.laserW > 0 && f.laserH > 0) {
                val laserImgDir = File(dir, "laser_img").apply { mkdirs() }
                if (!laserImgInfoWritten) {
                    laserImgInfoWritten = true
                    runCatching {
                        File(laserImgDir, "info.json").writeText(
                            """{"src_w":${f.w},"src_h":${f.h},"dst_w":${f.laserW},"dst_h":${f.laserH}}"""
                        )
                    }
                }
                val laserBytes = if (mainJpegBytes != null && f.laserNv21 === f.nv21 && f.laserW == f.w && f.laserH == f.h) {
                    mainJpegBytes
                } else {
                    val bos = ByteArrayOutputStream(128 * 1024)
                    YuvImage(f.laserNv21, ImageFormat.NV21, f.laserW, f.laserH, null)
                        .compressToJpeg(Rect(0, 0, f.laserW, f.laserH), 85, bos)
                    bos.toByteArray()
                }
                runCatching {
                    File(laserImgDir, "f%05d.jpg".format(Locale.US, idx)).writeBytes(laserBytes)
                    laserImgsWritten++
                }.onFailure { e ->
                    Log.w(TAG, "laser_img write failed idx=$idx", e)
                }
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
                        Log.i(TAG, "laser layer first: count=$count dir=${lDir.absolutePath} canWrite=${lDir.canWrite()}")
                    }
                    val bb = java.nio.ByteBuffer.allocate(count * 3 * 4).order(java.nio.ByteOrder.LITTLE_ENDIAN)
                    for (k in 0 until count * 3) bb.putFloat(f.result[off + k])
                    try {
                        File(lDir, "f%05d.f32".format(Locale.US, idx)).writeBytes(bb.array())
                        laserCamCount = count
                        laserFilesWritten++
                    } catch (e: Exception) {
                        Log.w(TAG, "laser file write failed idx=$idx count=$count", e)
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
            row.append(',').append(name)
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
            synchronized(lock) {
                framesWriter?.write(row.toString())
                if (corners.isNotEmpty()) cornersWriter?.write(corners.toString())
                if (savedFrames % 10 == 0) {
                    framesWriter?.flush()
                    cornersWriter?.flush()
                }
            }
            savedFrames++
        } catch (e: Exception) {
            Log.w(TAG, "tracker frame write failed", e)
        }
    }

    fun stop() {
        accepting = false
        stopImu()
        val dir = sessionDir
        if (dir != null) {
            // Let all queued frames flush cleanly to disk before signaling drainLoop to exit.
            val sentinel = Frame(ByteArray(0), 0, 0, FloatArray(0), 0, 0.0, null)
            val offered = try { queue.offer(sentinel, 2, TimeUnit.SECONDS) } catch (_: InterruptedException) { false }
            if (!offered) {
                queue.clear()
                queue.offer(sentinel)
            }
        }
        io.shutdown()
        try { io.awaitTermination(5, TimeUnit.SECONDS) } catch (_: InterruptedException) {}
        sessionDir = null
        synchronized(lock) {
            try { framesWriter?.flush(); framesWriter?.close() } catch (_: Exception) {}
            try { imuWriter?.flush(); imuWriter?.close() } catch (_: Exception) {}
            try { cornersWriter?.flush(); cornersWriter?.close() } catch (_: Exception) {}
            framesWriter = null
            imuWriter = null
            cornersWriter = null
        }
        if (dir != null) Log.i(TAG, "tracker recording stopped: " + dir.absolutePath + " frames=" + savedFrames + " laserFiles=" + laserFilesWritten + " laserImgs=" + laserImgsWritten + " dropped=" + droppedFrames)
    }

    companion object {
        private const val TAG = "EasyScanner"
    }
}
