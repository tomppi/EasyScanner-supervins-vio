package com.rawmechatronics.easyscanner

import android.Manifest
import android.app.Activity
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.YuvImage
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.HandlerThread
import android.util.Log
import android.util.Size
import android.view.Gravity
import android.widget.Button
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.TextView
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Tracking self-test: live diagnostic harness for EasyScanner's 2-sensor Stereo VIO
 * (Wide + 120° Ultrawide SuperVINS + XFeat + LighterGlue) and Qualcomm AI Hub CREStereo
 * dense stereo depth on the QNN Hexagon HTP NPU.
 */
class TrackingSelfTestActivity : Activity() {

    private enum class ViewMode(val label: String) {
        STEREO("STEREO"),
        DEPTH("DEPTH"),
        LG("LG"),
    }

    private class YuvSnapshot(
        val y: ByteArray,
        val u: ByteArray,
        val v: ByteArray,
        val yStride: Int,
        val uvStride: Int,
        val uvPixStride: Int,
        val width: Int,
        val height: Int,
        val timestampNs: Long,
    )

    private lateinit var image: ImageView
    private lateinit var status: TextView
    private lateinit var btnCamMode: Button
    private lateinit var btnDetector: Button
    private lateinit var btnCreStereo: Button
    private lateinit var btnView: Button
    private lateinit var btnExposure: Button

    private var wideReader: ImageReader? = null
    private var uwReader: ImageReader? = null
    private var device: CameraDevice? = null
    private var session: CameraCaptureSession? = null
    private var camThread: HandlerThread? = null
    private var camHandler: Handler? = null
    private val renderExec = Executors.newSingleThreadExecutor { r -> Thread(r, "selftest-render") }
    private val creExec = Executors.newSingleThreadExecutor { r -> Thread(r, "selftest-crestereo") }
    private val racoExec = Executors.newSingleThreadExecutor { r -> Thread(r, "selftest-raco") }

    private var stereoRig: StereoCameraRig? = null
    @Volatile private var useTwoCamVio = true
    @Volatile private var viewMode = ViewMode.STEREO
    /** Default to Auto-Exposure in self-test so VIO & CREStereo see normal room lighting (not 1/500s dark laser exposure). */
    @Volatile private var useAutoExposure = true

    // cvg/RaCo (NPU) + XFeat hybrid + PoseLib self-test detector state (defaults to SuperVINS's RaCo-C).
    @Volatile private var selectedDetectorMode: VioDetectorMode = VioRunner.DEFAULT_DETECTOR_MODE
    @Volatile private var racoInitializing = false
    @Volatile private var racoBackend = "OFF"
    @Volatile private var racoStatus = ""
    private val racoInitGen = AtomicInteger(0)

    private var vio: VioRunner? = null
    private val vioLock = Any()
    private val vioGen = AtomicInteger(0)

    private val renderBusy = AtomicBoolean(false)
    private val creBusy = AtomicBoolean(false)

    // Latest captured frames from both physical sensors.
    private val frameLock = Any()
    private var latestWide: YuvSnapshot? = null
    private var latestUw: YuvSnapshot? = null
    private var wideFrames = 0L
    private var uwFrames = 0L
    private var lastFpsCheckNs = 0L
    private var lastWideCount = 0L
    private var lastUwCount = 0L
    @Volatile private var wideFps = 0.0
    @Volatile private var uwFps = 0.0

    // VIO + LighterGlue + PoseLib diagnostic state.
    @Volatile private var lastVioPos = DoubleArray(3)
    @Volatile private var hasVioPose = false
    private var prevLgFeat: FloatArray? = null
    private var prevLgCovs: FloatArray? = null
    private var prevLgDetTag: String = "XFeat"
    private var prevLgY: ByteArray? = null
    private var curLgY: ByteArray? = null
    private var prevLgW = 0
    private var prevLgH = 0
    private var lgPairs = 0
    private var lgMs = 0.0
    private var lgPrevKp: FloatArray? = null
    private var lgCurKp: FloatArray? = null
    private var lgPrevCovs: FloatArray? = null
    private var lgCurCovs: FloatArray? = null
    private var lgPairData: IntArray? = null
    private var plInliers = 0
    private var plRotDeg = 0.0
    private var plMs = 0.0
    private var plSolverTag = ""
    private var plInlierMask: FloatArray? = null
    private var lastMedSigmaPx = 0.0
    private var lastLgFeatTs = 0L

    // Qualcomm AI Hub CREStereo state.
    @Volatile private var creEnabled = false
    @Volatile private var creReady = false
    @Volatile private var creInitializing = false
    @Volatile private var creInitializedHere = false
    @Volatile private var creStatus = "OFF"
    @Volatile private var creBackend = "OFF"
    @Volatile private var creRectInfo: CreStereoRunner.RectifyInfo? = null
    @Volatile private var lastCreOutput: CreStereoRunner.FrameOutput? = null
    private var creFrameCount = 0L
    @Volatile private var wideStreamCrop: CreStereoRunner.StreamCrop? = null
    @Volatile private var uwStreamCrop: CreStereoRunner.StreamCrop? = null
    @Volatile private var loggedPhysicalCrops = false

    // Recording & IMU gyro sanity counter.
    private val csvLock = Any()
    private var sessionDir: File? = null
    private var csv: FileOutputStream? = null
    private var saved = 0
    private var sensors: SensorManager? = null
    @Volatile private var gyroAngle = 0.0
    private var gyroLastTs = 0L
    private var sensorOrientation = 90
    private var displayRotation = 0
    private var manualRot = 0
    private var cameraRetries = 0
    private var retryPending = false
    private var cameraRetryRunnable: Runnable? = null
    @Volatile private var cameraOpening = false
    @Volatile private var paused = false
    @Volatile private var destroyed = false
    private var wideSize = Size(640, 480)
    private var uwSize = Size(640, 480)

    private val gyro = object : SensorEventListener {
        override fun onSensorChanged(e: SensorEvent) {
            if (e.sensor.type != Sensor.TYPE_GYROSCOPE) return
            if (gyroLastTs != 0L) {
                val dt = (e.timestamp - gyroLastTs) * 1e-9
                if (dt > 0 && dt < 0.5) {
                    gyroAngle += sqrt(
                        (e.values[0] * e.values[0] + e.values[1] * e.values[1] + e.values[2] * e.values[2]).toDouble(),
                    ) * dt
                }
            }
            gyroLastTs = e.timestamp
        }
        override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val root = FrameLayout(this)
        root.setBackgroundColor(Color.BLACK)
        image = ImageView(this).apply { scaleType = ImageView.ScaleType.FIT_CENTER }
        root.addView(image, FrameLayout.LayoutParams(-1, -1))

        status = TextView(this).apply {
            setTextColor(Color.WHITE)
            setBackgroundColor(0xBB080B12.toInt())
            textSize = 12f
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding(20, 18, 20, 18)
            text = "Tracking self-test: probing stereo rig & SuperVINS..."
        }
        root.addView(status, FrameLayout.LayoutParams(-1, -2, Gravity.TOP))

        val barScroll = HorizontalScrollView(this).apply {
            isHorizontalScrollBarEnabled = false
            setBackgroundColor(0xCC080B12.toInt())
        }
        val bar = LinearLayout(this).apply {
            gravity = Gravity.CENTER_VERTICAL
            setPadding(8, 6, 8, 8)
        }
        fun makeBtn(label: String, onClick: () -> Unit): Button = Button(this).apply {
            text = label
            textSize = 11f
            isAllCaps = false
            minWidth = 0
            minimumWidth = 0
            setPadding(22, 10, 22, 10)
            setOnClickListener { onClick() }
        }
        btnCamMode = makeBtn("2-CAM VIO") { toggleCamMode() }
        btnDetector = makeBtn("MODEL: XFeat ▾") { showDetectorMenu() }
        btnCreStereo = makeBtn("CREStereo: OFF") { toggleCreStereo() }
        btnView = makeBtn("VIEW: STEREO") { cycleViewMode() }
        btnExposure = makeBtn("AE: AUTO") { toggleExposureMode() }
        val btnRot = makeBtn("ROT") { manualRot = (manualRot + 90) % 360 }
        val btnBack = makeBtn("BACK") { finish() }
        bar.addView(btnCamMode)
        bar.addView(btnDetector)
        bar.addView(btnCreStereo)
        bar.addView(btnView)
        bar.addView(btnExposure)
        bar.addView(btnRot)
        bar.addView(btnBack)
        barScroll.addView(bar)
        root.addView(barScroll, FrameLayout.LayoutParams(-1, -2, Gravity.BOTTOM))
        setContentView(root)
        padBelowBars(root)

        camThread = HandlerThread("self-test-cam").apply { start() }
        camHandler = Handler(camThread!!.looper)
        camHandler!!.post { startRecording() }

        sensors = getSystemService(SensorManager::class.java)

        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(arrayOf(Manifest.permission.CAMERA), 9)
        }
    }

    override fun onResume() {
        super.onResume()
        paused = false
        gyroLastTs = 0L
        sensors?.getDefaultSensor(Sensor.TYPE_GYROSCOPE)?.let {
            sensors?.registerListener(gyro, it, SensorManager.SENSOR_DELAY_GAME)
        }
        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            camHandler?.post {
                if (!destroyed && !paused && device == null && !cameraOpening) {
                    discoverAndStart()
                }
            }
        }
    }

    override fun onPause() {
        paused = true
        try { sensors?.unregisterListener(gyro) } catch (_: Exception) {}
        gyroLastTs = 0L
        val latch = CountDownLatch(1)
        val posted = camHandler?.post {
            try {
                closeCamera()
                releaseVio()
            } finally {
                latch.countDown()
            }
        } ?: false
        if (posted) {
            runCatching { latch.await(1500L, TimeUnit.MILLISECONDS) }
        }
        super.onPause()
    }

    override fun onDestroy() {
        destroyed = true
        paused = true
        creEnabled = false
        val thread = camThread
        val handler = camHandler
        if (handler != null && thread != null && thread.isAlive) {
            handler.removeCallbacksAndMessages(null)
            handler.post {
                closeCamera()
                releaseVio()
            }
            thread.quitSafely()
            runCatching { thread.join(2000L) }
        } else {
            closeCamera()
            releaseVio()
        }
        camHandler = null
        camThread = null
        if (creInitializedHere) {
            runCatching {
                creExec.execute {
                    runCatching { CreStereoRunner.release() }
                }
            }
        }
        // Keep the global RaCo-C HTP singleton warm across activities (shared with MainActivity's SuperVINS).
        creExec.shutdown()
        racoExec.shutdown()
        renderExec.shutdown()
        runCatching { renderExec.awaitTermination(1500L, TimeUnit.MILLISECONDS) }
        runCatching { creExec.awaitTermination(1500L, TimeUnit.MILLISECONDS) }
        runCatching { racoExec.awaitTermination(1500L, TimeUnit.MILLISECONDS) }
        synchronized(csvLock) {
            try { csv?.flush(); csv?.close() } catch (_: Exception) {}
            csv = null
        }
        super.onDestroy()
    }

    private fun updateButtonsUi() {
        runOnUiThread {
            val hasRig = stereoRig != null
            btnCamMode.text = when {
                !hasRig -> "1-CAM ONLY"
                useTwoCamVio -> "2-CAM VIO"
                else -> "1-CAM VIO"
            }
            btnCamMode.isEnabled = hasRig
            btnDetector.text = if (racoInitializing) {
                "MODEL: ${selectedDetectorMode.shortLabel}..."
            } else {
                "MODEL: ${selectedDetectorMode.shortLabel} ▾"
            }
            btnCreStereo.text = when {
                creInitializing -> "CREStereo: ..."
                creEnabled && creReady -> "CREStereo: ON"
                creEnabled -> "CREStereo: INIT"
                else -> "CREStereo: OFF"
            }
            btnView.text = "VIEW: ${viewMode.label}"
            btnExposure.text = if (useAutoExposure) "AE: AUTO" else "AE: LASER"
        }
    }

    private fun toggleExposureMode() {
        useAutoExposure = !useAutoExposure
        updateButtonsUi()
        camHandler?.post {
            val d = device ?: return@post
            val s = session ?: return@post
            val wr = wideReader ?: return@post
            applyRepeatingRequest(d, s, wr, uwReader, stereoRig, AppSettings.load(this))
        }
    }

    private fun cycleViewMode() {
        viewMode = when (viewMode) {
            ViewMode.STEREO -> if (creEnabled || lastCreOutput != null) ViewMode.DEPTH else ViewMode.LG
            ViewMode.DEPTH -> ViewMode.LG
            ViewMode.LG -> ViewMode.STEREO
        }
        updateButtonsUi()
    }

    private fun resetLgMatchState() {
        prevLgFeat = null
        prevLgCovs = null
        prevLgY = null
        curLgY = null
        lgPrevKp = null
        lgCurKp = null
        lgPrevCovs = null
        lgCurCovs = null
        lgPairData = null
        plInlierMask = null
        lgPairs = 0
        plInliers = 0
        plRotDeg = 0.0
        plMs = 0.0
        plSolverTag = ""
        lastMedSigmaPx = 0.0
        lastLgFeatTs = 0L
    }

    private fun showDetectorMenu() {
        val popup = PopupMenu(this, btnDetector)
        val modes = VioDetectorMode.values()
        for (i in modes.indices) {
            val m = modes[i]
            val item = popup.menu.add(1, i, i, m.menuLabel)
            item.isCheckable = true
            item.isChecked = (m == selectedDetectorMode)
        }
        popup.menu.setGroupCheckable(1, true, true)
        popup.setOnMenuItemClickListener { item ->
            val idx = item.itemId
            if (idx in modes.indices) {
                selectDetectorMode(modes[idx])
                true
            } else {
                false
            }
        }
        popup.show()
    }

    private fun selectDetectorMode(mode: VioDetectorMode) {
        selectedDetectorMode = mode
        val gen = racoInitGen.incrementAndGet()
        if (mode == VioDetectorMode.XFEAT) {
            racoInitializing = false
            racoStatus = ""
            synchronized(vioLock) { vio?.detectorMode = VioDetectorMode.XFEAT }
            resetLgMatchState()
            updateButtonsUi()
            return
        }
        if (viewMode == ViewMode.STEREO) {
            viewMode = ViewMode.LG
        }
        val variant = mode.racoVariant
        val assetName = mode.assetName ?: return
        if (NativeLib.nativeRaCoVariantReady(variant)) {
            racoInitializing = false
            racoBackend = NativeLib.nativeRaCoVariantBackend(variant)
            racoStatus = ""
            resetLgMatchState()
            synchronized(vioLock) { vio?.detectorMode = mode }
            updateButtonsUi()
            return
        }

        racoInitializing = true
        racoStatus = "Copying $assetName..."
        updateButtonsUi()

        racoExec.execute {
            try {
                val modelFile = AssetCopy.ensure(this, assetName, File(filesDir, "${VioRunner.RACO_DISK_PREFIX}$assetName"))
                if (destroyed || racoInitGen.get() != gen) {
                    if (racoInitGen.get() == gen) {
                        racoInitializing = false
                        racoStatus = ""
                        updateButtonsUi()
                    }
                    return@execute
                }
                val startMs = System.currentTimeMillis()
                racoStatus = "Optimizing ${mode.shortLabel} for Hexagon HTP NPU..."
                val ticker = Thread({
                    while (racoInitializing && !destroyed && racoInitGen.get() == gen) {
                        val sec = (System.currentTimeMillis() - startMs) / 1000L
                        racoStatus = "Optimizing ${mode.shortLabel} QNN HTP (${sec}s · cached once)..."
                        try { Thread.sleep(1000L) } catch (_: InterruptedException) { break }
                    }
                }, "raco-htp-ticker").apply { start() }
                val rc = try {
                    NativeLib.nativeRaCoInitVariant(variant, applicationInfo.nativeLibraryDir, modelFile.absolutePath)
                } finally {
                    ticker.interrupt()
                }
                if (destroyed || racoInitGen.get() != gen) return@execute
                if (rc != 0 || !NativeLib.nativeRaCoVariantReady(variant)) {
                    selectedDetectorMode = VioDetectorMode.XFEAT
                    synchronized(vioLock) { vio?.detectorMode = VioDetectorMode.XFEAT }
                    racoStatus = "${mode.shortLabel} init ERR rc=$rc"
                    Log.e(TAG, "RaCo variant $variant ($assetName) init failed rc=$rc")
                } else {
                    racoBackend = NativeLib.nativeRaCoVariantBackend(variant)
                    racoStatus = ""
                    resetLgMatchState()
                    synchronized(vioLock) { vio?.detectorMode = mode }
                    Log.i(TAG, "RaCo variant $variant (${mode.shortLabel}) ready backend=$racoBackend")
                }
            } catch (t: Throwable) {
                if (racoInitGen.get() == gen) {
                    selectedDetectorMode = VioDetectorMode.XFEAT
                    synchronized(vioLock) { vio?.detectorMode = VioDetectorMode.XFEAT }
                    racoStatus = "${mode.shortLabel} ERR: ${t.message ?: t.javaClass.simpleName}"
                }
                Log.e(TAG, "RaCo mode ${mode.shortLabel} failed", t)
            } finally {
                if (racoInitGen.get() == gen) {
                    racoInitializing = false
                    updateButtonsUi()
                }
            }
        }
    }

    private fun toggleCamMode() {
        if (stereoRig == null) return
        useTwoCamVio = !useTwoCamVio
        if (!useTwoCamVio && creEnabled) {
            creEnabled = false
            creStatus = "OFF (needs 2-CAM)"
            if (viewMode == ViewMode.DEPTH) viewMode = ViewMode.STEREO
        }
        updateButtonsUi()
        camHandler?.post {
            closeCamera()
            releaseVio()
            synchronized(frameLock) {
                latestWide = null
                latestUw = null
            }
            startVioAndCamera()
        }
    }

    private fun toggleCreStereo() {
        if (creEnabled) {
            creEnabled = false
            creStatus = "OFF"
            if (viewMode == ViewMode.DEPTH) viewMode = ViewMode.STEREO
            updateButtonsUi()
            return
        }
        val rig = stereoRig
        if (rig == null || !useTwoCamVio) {
            creStatus = "Needs 2-CAM stereo rig"
            runOnUiThread {
                status.text = "CREStereo requires 2-CAM stereo mode (Wide + Ultrawide)."
            }
            return
        }
        creEnabled = true
        viewMode = ViewMode.DEPTH
        if (!useAutoExposure) {
            useAutoExposure = true
            camHandler?.post {
                val d = device ?: return@post
                val s = session ?: return@post
                val wr = wideReader ?: return@post
                applyRepeatingRequest(d, s, wr, uwReader, stereoRig, AppSettings.load(this))
            }
        }
        updateButtonsUi()

        if (creReady) {
            creExec.execute { configureCreRectify(rig) }
            return
        }
        if (creInitializing) return
        creInitializing = true
        creStatus = "Preparing model..."
        updateButtonsUi()

        creExec.execute {
            try {
                val modelFile = CreStereoRunner.ensureModel(this) { msg ->
                    creStatus = msg
                    runOnUiThread { status.text = "CREStereo: $msg" }
                }
                if (destroyed || !creEnabled) {
                    creInitializing = false
                    updateButtonsUi()
                    return@execute
                }
                creStatus = "Optimizing CREStereo 160p for Hexagon HTP NPU..."
                val compileStartMs = System.currentTimeMillis()
                val ticker = Thread({
                    while (creInitializing && !destroyed) {
                        val sec = (System.currentTimeMillis() - compileStartMs) / 1000L
                        creStatus = "Optimizing QNN HTP 160p (${sec}s / ~30s · cached once)..."
                        try { Thread.sleep(1000L) } catch (_: InterruptedException) { break }
                    }
                }, "crestereo-ticker").apply { start() }
                val rc = try {
                    creInitializedHere = true
                    CreStereoRunner.init(this, modelFile)
                } finally {
                    ticker.interrupt()
                }
                if (rc != 0) {
                    creReady = false
                    creEnabled = false
                    creStatus = "Init ERR rc=$rc"
                    Log.e(TAG, "CREStereo init failed rc=$rc")
                } else {
                    creBackend = CreStereoRunner.backendName()
                    configureCreRectify(rig)
                    creReady = creRectInfo != null
                    creStatus = if (creReady) "READY [$creBackend]" else "Rectify ERR"
                    Log.i(TAG, "CREStereo ready backend=$creBackend rect=$creRectInfo")
                }
            } catch (t: Throwable) {
                creReady = false
                creEnabled = false
                creStatus = "ERR: ${t.message ?: t.javaClass.simpleName}"
                Log.e(TAG, "CREStereo enable failed", t)
            } finally {
                creInitializing = false
                updateButtonsUi()
            }
        }
    }

    private fun configureCreRectify(rig: StereoCameraRig) {
        val calWide = loadCalibratedWideIntrinsics()
        creRectInfo = CreStereoRunner.configureRectify(
            rig = rig,
            wideW = wideSize.width,
            wideH = wideSize.height,
            uwW = uwSize.width,
            uwH = uwSize.height,
            calibratedWide = calWide,
            wideCrop = wideStreamCrop,
            uwCrop = uwStreamCrop,
        )
    }

    private fun loadCalibratedWideIntrinsics(): IntrinsicsGuess? {
        val f = File(filesDir, "live_intrinsics.json")
        if (!f.isFile || f.length() < 20L) return null
        return runCatching {
            val o = JSONObject(f.readText())
            val fx = o.optDouble("fx", 0.0)
            val fy = o.optDouble("fy", 0.0)
            val cx = o.optDouble("cx", 0.0)
            val cy = o.optDouble("cy", 0.0)
            val w = o.optDouble("width", 0.0)
            val h = o.optDouble("height", 0.0)
            if (fx <= 10.0 || fy <= 10.0 || w <= 100.0 || h <= 100.0) return@runCatching null
            val da = o.optJSONArray("dist")
            val dist = DoubleArray(5) { idx -> da?.optDouble(idx, 0.0) ?: 0.0 }
            IntrinsicsGuess(fx, fy, cx, cy, dist, w, h)
        }.getOrNull()
    }

    private fun startRecording() {
        val root = getExternalFilesDir(null) ?: filesDir
        val dir = File(root, "tracker-selftest/session-" + System.currentTimeMillis())
        dir.mkdirs()
        sessionDir = dir
        synchronized(csvLock) {
            csv = FileOutputStream(File(dir, "frames.csv")).also {
                it.write(
                    "frame,ts_ns,mode,vio_init,pos_x,pos_y,pos_z,path_m,speed_mps,kp,lg_pairs,lg_ms,cre_ms,cre_center_m,cre_valid_pct,gyro_deg\n"
                        .toByteArray(),
                )
            }
        }
        Log.i(TAG, "self-test recording: " + dir.absolutePath)
    }

    private fun discoverAndStart() {
        val mgr = getSystemService(CameraManager::class.java)
        val settings = AppSettings.load(this)
        val rig = StereoCameraRig.discover(
            mgr = mgr,
            targetFps = settings.targetFps.coerceIn(15, 30),
            maxLongSide = 960,
            preferredLogicalId = settings.cameraId,
            preferredPairKey = settings.stereoRigPair.takeIf { it.isNotBlank() },
            filesDir = filesDir,
            userBaselineOverrideMm = settings.stereoBaselineOverrideMm,
        )?.withCalibratedUwIntrinsics(filesDir)
        stereoRig = rig
        useTwoCamVio = rig != null
        updateButtonsUi()
        startVioAndCamera()
    }

    private fun startVioAndCamera() {
        val rig = stereoRig
        val stereoActive = rig != null && useTwoCamVio
        val stereoVioCam = if (stereoActive && rig?.uwInfo?.guess != null) {
            StereoVioCamera(
                uwIntrinsics = rig.uwInfo.guess,
                tUwFromWide = rig.tUwFromWide,
                tWideFromUw = rig.tWideFromUw,
                uwCameraId = rig.uwPhysicalId,
                pairKey = rig.pairKey,
                factoryBaselineMeters = rig.factoryBaselineMeters,
                userBaselineOverrideMm = rig.userBaselineOverrideMm,
            )
        } else {
            null
        }

        // Start full SuperVINS VIO (480 Hz IMU + XFeat + LighterGlue + Ceres) on a background init thread
        // so camera frames appear immediately while HTP compiles/loads cached graphs.
        val gen = vioGen.incrementAndGet()
        Thread({
            if (destroyed || paused || vioGen.get() != gen) return@Thread
            try {
                val runner = VioRunner(this, stereoVioCam)
                if (destroyed || paused || vioGen.get() != gen) {
                    runner.release()
                    return@Thread
                }
                runner.start(camHandler ?: Handler(mainLooper))
                runner.spOverlay = true
                val curMode = selectedDetectorMode
                if (curMode == VioDetectorMode.RACO_COV) {
                    if (NativeLib.nativeRaCoVariantReady(curMode.racoVariant)) {
                        racoBackend = NativeLib.nativeRaCoVariantBackend(curMode.racoVariant)
                        racoStatus = ""
                    }
                    selectedDetectorMode = runner.detectorMode
                    updateButtonsUi()
                } else {
                    runner.detectorMode = if (curMode != VioDetectorMode.XFEAT &&
                        NativeLib.nativeRaCoVariantReady(curMode.racoVariant)
                    ) curMode else VioDetectorMode.XFEAT
                }
                runner.tracking = true
                synchronized(vioLock) {
                    if (destroyed || paused || vioGen.get() != gen) {
                        runner.release()
                    } else {
                        vio?.release()
                        vio = runner
                    }
                }
                Log.i(TAG, "Self-test VIO started (2-cam=${stereoVioCam != null})")
            } catch (t: Throwable) {
                Log.e(TAG, "Self-test VIO start failed", t)
            }
        }, "selftest-vio-init").start()

        openCamera()
    }

    private fun releaseVio() {
        vioGen.incrementAndGet()
        val old = synchronized(vioLock) {
            val v = vio
            vio = null
            v
        }
        try { old?.release() } catch (_: Throwable) {}
        hasVioPose = false
        resetLgMatchState()
    }

    private fun scheduleCameraRetry(reason: String) {
        if (destroyed || paused || retryPending || cameraRetries >= 10) {
            Log.e(TAG, "self-test camera unavailable: $reason")
            return
        }
        retryPending = true
        cameraRetries++
        Log.w(TAG, "self-test camera retry $cameraRetries: $reason")
        val r = Runnable {
            retryPending = false
            cameraRetryRunnable = null
            if (!destroyed && !paused) openCamera()
        }
        cameraRetryRunnable = r
        camHandler?.postDelayed(r, 1200)
    }

    private fun openCamera() {
        if (destroyed || paused || device != null || cameraOpening) return
        cameraOpening = true
        val mgr = getSystemService(CameraManager::class.java)
        val settings = AppSettings.load(this)
        val rig = stereoRig
        val stereoActive = rig != null && useTwoCamVio && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P

        val camId = rig?.logicalCameraId ?: mgr.cameraIdList.firstOrNull {
            mgr.getCameraCharacteristics(it).get(CameraCharacteristics.LENS_FACING) == CameraCharacteristics.LENS_FACING_BACK
        }
        if (camId == null) {
            cameraOpening = false
            scheduleCameraRetry("no back camera")
            return
        }

        val chars = mgr.getCameraCharacteristics(camId)
        sensorOrientation = chars.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 90
        @Suppress("DEPRECATION")
        displayRotation = when (windowManager.defaultDisplay.rotation) {
            android.view.Surface.ROTATION_90 -> 90
            android.view.Surface.ROTATION_180 -> 180
            android.view.Surface.ROTATION_270 -> 270
            else -> 0
        }

        wideSize = if (stereoActive) {
            rig!!.wideInfo.analysisSizes.firstOrNull { maxOf(it.width, it.height) <= 960 }
                ?: rig.wideInfo.analysisSizes.lastOrNull()
                ?: Size(640, 480)
        } else {
            Size(640, 480)
        }
        uwSize = if (stereoActive) rig!!.uwAnalysisSize else Size(640, 480)

        try { wideReader?.close() } catch (_: Exception) {}
        try { uwReader?.close() } catch (_: Exception) {}
        wideReader = null
        uwReader = null

        val wr = ImageReader.newInstance(wideSize.width, wideSize.height, ImageFormat.YUV_420_888, 4)
        wideReader = wr
        wr.setOnImageAvailableListener({ ir -> onSensorImage(ir, isUw = false) }, camHandler)

        val uwr = if (stereoActive) {
            ImageReader.newInstance(uwSize.width, uwSize.height, ImageFormat.YUV_420_888, 4).also {
                it.setOnImageAvailableListener({ ir -> onSensorImage(ir, isUw = true) }, camHandler)
            }
        } else null
        uwReader = uwr

        try {
            mgr.openCamera(camId, object : CameraDevice.StateCallback() {
                override fun onOpened(d: CameraDevice) {
                    cameraOpening = false
                    if (destroyed || paused) {
                        runCatching { d.close() }
                        closeCamera()
                        return
                    }
                    device = d
                    cameraRetries = 0
                    configureSession(d, wr, uwr, if (stereoActive) rig else null, settings)
                }

                override fun onDisconnected(d: CameraDevice) {
                    cameraOpening = false
                    runCatching { d.close() }
                    if (device === d) device = null
                    if (!destroyed && !paused) scheduleCameraRetry("camera disconnected")
                }

                override fun onError(d: CameraDevice, error: Int) {
                    cameraOpening = false
                    Log.e(TAG, "self-test camera error $error")
                    runCatching { d.close() }
                    if (device === d) device = null
                    if (!destroyed && !paused && error != CameraDevice.StateCallback.ERROR_CAMERA_DISABLED) {
                        scheduleCameraRetry("camera error $error")
                    }
                }
            }, camHandler)
        } catch (e: Exception) {
            cameraOpening = false
            closeCamera()
            Log.e(TAG, "self-test openCamera failed", e)
            scheduleCameraRetry("openCamera exception")
        }
    }

    private fun configureSession(
        d: CameraDevice,
        wr: ImageReader,
        uwr: ImageReader?,
        rig: StereoCameraRig?,
        settings: AppSettings,
    ) {
        try {
            val cb = object : CameraCaptureSession.StateCallback() {
                override fun onConfigured(s: CameraCaptureSession) {
                    if (destroyed || device !== d) {
                        runCatching { s.close() }
                        return
                    }
                    session = s
                    applyRepeatingRequest(d, s, wr, uwr, rig, settings)
                    Log.i(TAG, "Self-test session active: wide=${wideSize.width}x${wideSize.height}" +
                        (if (uwr != null) " + uw=${uwSize.width}x${uwSize.height}" else " (1-cam)") +
                        " ae=${if (useAutoExposure) "AUTO" else "LASER"}")
                    if (creReady && rig != null && !destroyed && !creExec.isShutdown) {
                        runCatching { creExec.execute { configureCreRectify(rig) } }
                    }
                }

                override fun onConfigureFailed(s: CameraCaptureSession) {
                    Log.e(TAG, "self-test configure failed")
                    scheduleCameraRetry("configure failed")
                }
            }

            if (rig != null && uwr != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                val outputs = listOf(
                    OutputConfiguration(wr.surface).apply { setPhysicalCameraId(rig.widePhysicalId) },
                    OutputConfiguration(uwr.surface).apply { setPhysicalCameraId(rig.uwPhysicalId) },
                )
                val exec = java.util.concurrent.Executor { r -> camHandler?.post(r) }
                d.createCaptureSession(SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outputs, exec, cb))
            } else {
                @Suppress("DEPRECATION")
                d.createCaptureSession(listOf(wr.surface), cb, camHandler)
            }
        } catch (e: Exception) {
            Log.e(TAG, "self-test session setup failed", e)
            runCatching { d.close() }
            device = null
            scheduleCameraRetry("session exception")
        }
    }

    private fun applyRepeatingRequest(
        d: CameraDevice,
        s: CameraCaptureSession,
        wr: ImageReader,
        uwr: ImageReader?,
        rig: StereoCameraRig?,
        settings: AppSettings,
    ) {
        try {
            val req = d.createCaptureRequest(CameraDevice.TEMPLATE_RECORD)
            req.addTarget(wr.surface)
            uwr?.let { req.addTarget(it.surface) }
            req.set(CaptureRequest.CONTROL_MODE, CameraMetadata.CONTROL_MODE_AUTO)
            if (rig != null && Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                runCatching { req.set(CaptureRequest.CONTROL_ZOOM_RATIO, 1.0f) }
            }
            val inf = rig?.wideInfo
            if (inf?.hasStabilizationOff == true) {
                req.set(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE, CameraMetadata.CONTROL_VIDEO_STABILIZATION_MODE_OFF)
            }
            if (inf?.hasOisOff == true) {
                req.set(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE, CameraMetadata.LENS_OPTICAL_STABILIZATION_MODE_OFF)
            }
            if (inf?.hasDistortionOff == true) {
                req.set(CaptureRequest.DISTORTION_CORRECTION_MODE, CameraMetadata.DISTORTION_CORRECTION_MODE_OFF)
            }
            if (settings.manualFocus && inf?.manualFocus == true) {
                req.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                req.set(CaptureRequest.LENS_FOCUS_DISTANCE, settings.focusDiopters.coerceIn(0f, inf.maxDiopters))
            } else {
                req.set(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
            }
            if (!useAutoExposure && settings.manualExposure && inf?.manualSensor == true) {
                val exp = (settings.exposureUs * 1000L).let { e -> inf.exposureRangeNs?.clamp(e) ?: e }
                val iso = inf.isoRange?.clamp(settings.iso) ?: settings.iso
                req.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                req.set(CaptureRequest.SENSOR_EXPOSURE_TIME, exp)
                req.set(CaptureRequest.SENSOR_SENSITIVITY, iso)
                req.set(CaptureRequest.SENSOR_FRAME_DURATION, maxOf(exp, 1_000_000_000L / 30))
                SamsungCameraVendor.applyExposure(req, exp, iso)
            } else {
                req.set(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_ON)
                req.set(CaptureRequest.CONTROL_AE_EXPOSURE_COMPENSATION, 0)
            }
            val metaCb = object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult,
                ) {
                    if (loggedPhysicalCrops || rig == null) return
                    val physWide: CaptureResult? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        result.physicalCameraTotalResults[rig.widePhysicalId]
                    } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        @Suppress("DEPRECATION")
                        result.physicalCameraResults[rig.widePhysicalId]
                    } else {
                        null
                    }
                    val physUw: CaptureResult? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                        result.physicalCameraTotalResults[rig.uwPhysicalId]
                    } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                        @Suppress("DEPRECATION")
                        result.physicalCameraResults[rig.uwPhysicalId]
                    } else {
                        null
                    }
                    fun toCrop(r: CaptureResult?): CreStereoRunner.StreamCrop? {
                        if (r == null) return null
                        val rect = r.get(CaptureResult.SCALER_CROP_REGION)
                        val zoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                            r.get(CaptureResult.CONTROL_ZOOM_RATIO) ?: 1.0f
                        } else {
                            1.0f
                        }
                        return if (rect != null) {
                            CreStereoRunner.StreamCrop(rect.left, rect.top, rect.width(), rect.height(), zoom)
                        } else {
                            CreStereoRunner.StreamCrop(0, 0, 0, 0, zoom)
                        }
                    }
                    val wc = toCrop(physWide)
                    val uc = toCrop(physUw)
                    val logCrop = result.get(CaptureResult.SCALER_CROP_REGION)
                    val logZoom = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                        result.get(CaptureResult.CONTROL_ZOOM_RATIO) ?: 1.0f
                    } else {
                        1.0f
                    }
                    wideStreamCrop = wc
                    uwStreamCrop = uc
                    loggedPhysicalCrops = true
                    Log.i(TAG, "Self-test physical crops: logical=$logCrop z=$logZoom wide=$wc uw=$uc")
                    if (creReady && !destroyed && !creExec.isShutdown) {
                        runCatching { creExec.execute { configureCreRectify(rig) } }
                    }
                }
            }
            s.setRepeatingRequest(req.build(), metaCb, camHandler)
        } catch (e: Exception) {
            Log.w(TAG, "applyRepeatingRequest failed", e)
        }
    }

    private fun closeCamera() {
        cameraRetryRunnable?.let { camHandler?.removeCallbacks(it) }
        cameraRetryRunnable = null
        retryPending = false
        cameraOpening = false
        try { session?.close() } catch (_: Exception) {}
        try { device?.close() } catch (_: Exception) {}
        try { wideReader?.close() } catch (_: Exception) {}
        try { uwReader?.close() } catch (_: Exception) {}
        session = null
        device = null
        wideReader = null
        uwReader = null
    }

    private fun extractYuv(img: Image): YuvSnapshot {
        val planes = img.planes
        val yBuf = planes[0].buffer.duplicate().apply { rewind() }
        val uBuf = planes[1].buffer.duplicate().apply { rewind() }
        val vBuf = planes[2].buffer.duplicate().apply { rewind() }
        val yBytes = ByteArray(yBuf.remaining()).also { yBuf.get(it) }
        val uBytes = ByteArray(uBuf.remaining()).also { uBuf.get(it) }
        val vBytes = ByteArray(vBuf.remaining()).also { vBuf.get(it) }
        return YuvSnapshot(
            y = yBytes,
            u = uBytes,
            v = vBytes,
            yStride = planes[0].rowStride,
            uvStride = planes[1].rowStride,
            uvPixStride = planes[1].pixelStride,
            width = img.width,
            height = img.height,
            timestampNs = img.timestamp,
        )
    }

    private fun onSensorImage(ir: ImageReader, isUw: Boolean) {
        val img = try { ir.acquireLatestImage() } catch (_: IllegalStateException) { null } ?: return
        val snap = try {
            extractYuv(img)
        } finally {
            img.close()
        }

        val nowNs = System.nanoTime()
        val pairedWide: YuvSnapshot?
        val pairedUw: YuvSnapshot?
        synchronized(frameLock) {
            if (isUw) {
                latestUw = snap
                uwFrames++
            } else {
                latestWide = snap
                wideFrames++
            }
            if (lastFpsCheckNs == 0L) lastFpsCheckNs = nowNs
            val dtSec = (nowNs - lastFpsCheckNs) * 1e-9
            if (dtSec >= 1.0) {
                wideFps = (wideFrames - lastWideCount) / dtSec
                uwFps = (uwFrames - lastUwCount) / dtSec
                lastWideCount = wideFrames
                lastUwCount = uwFrames
                lastFpsCheckNs = nowNs
            }
            pairedWide = latestWide
            pairedUw = latestUw
        }

        // Feed the active VIO sensor (Ultrawide in 2-CAM mode, Wide in 1-CAM mode).
        val v = synchronized(vioLock) { vio }
        if (v != null && v.tracking) {
            val stereoVio = v.stereoVioCamera != null
            if (stereoVio && isUw) {
                v.dispatchVisualFrameBytes(
                    snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs,
                    snap.u, snap.v, snap.uvStride, snap.uvPixStride,
                )
            } else if (!stereoVio && !isUw) {
                v.dispatchVisualFrameBytes(
                    snap.y, snap.yStride, snap.width, snap.height, snap.timestampNs,
                    snap.u, snap.v, snap.uvStride, snap.uvPixStride,
                )
            }
            // Query IMU-propagated pose on every Wide frame (expressed in Wide world coordinates).
            if (!isUw) {
                val omega = DoubleArray(3)
                val vel = DoubleArray(3)
                val rawPose = v.getPoseAndTwistAtFrame(snap.timestampNs, omega, vel)
                if (rawPose != null) {
                    val poseWide = v.stereoVioCamera?.let {
                        StereoCameraRig.transformPoseUwToWide(rawPose, it.tWideFromUw)
                    } ?: rawPose
                    val rigid = RigidPose.fromRowMajor16(poseWide, 1.0)
                    if (rigid != null) {
                        lastVioPos = rigid.cameraCentre()
                        hasVioPose = true
                    }
                }
            }
        }

        // Dispatch async CREStereo inference whenever enabled and both Wide + UW frames are paired.
        if (!destroyed && !creExec.isShutdown && creEnabled && creReady && pairedWide != null && pairedUw != null) {
            val dtMs = abs(pairedWide.timestampNs - pairedUw.timestampNs) * 1e-6
            if (dtMs <= 45.0 && creBusy.compareAndSet(false, true)) {
                try {
                    creExec.execute {
                        try {
                            val out = CreStereoRunner.infer(
                                pairedWide.y, pairedWide.u, pairedWide.v,
                                pairedWide.yStride, pairedWide.uvStride, pairedWide.uvPixStride,
                                pairedUw.y, pairedUw.u, pairedUw.v,
                                pairedUw.yStride, pairedUw.uvStride, pairedUw.uvPixStride,
                            )
                            if (out != null) {
                                creBackend = CreStereoRunner.backendName()
                                lastCreOutput = out
                                creFrameCount++
                                creStatus = String.format(
                                    Locale.US, "[%s] %.0fms (rect %.1fms) · center %.1fcm · med %.1fcm · %.0f%%",
                                    creBackend, out.inferMs, out.rectifyMs,
                                    out.centerDepthM * 100.0, out.medianDepthM * 100.0, out.validPct,
                                )
                            }
                        } catch (t: Throwable) {
                            Log.w(TAG, "CREStereo infer failed", t)
                        } finally {
                            creBusy.set(false)
                        }
                    }
                } catch (_: RejectedExecutionException) {
                    creBusy.set(false)
                }
            }
        }

        // Render preview + telemetry at UI cadence on background render executor.
        if (!destroyed && !renderExec.isShutdown && !isUw && renderBusy.compareAndSet(false, true)) {
            val wSnap = pairedWide ?: snap
            val uSnap = pairedUw
            try {
                renderExec.execute {
                    try {
                        renderFrameAndHud(wSnap, uSnap)
                    } catch (t: Throwable) {
                        Log.w(TAG, "self-test render failed", t)
                    } finally {
                        renderBusy.set(false)
                    }
                }
            } catch (_: RejectedExecutionException) {
                renderBusy.set(false)
            }
        }
    }

    private fun renderFrameAndHud(wide: YuvSnapshot, uw: YuvSnapshot?) {
        val v = synchronized(vioLock) { vio }
        val vioSnap = if (v?.stereoVioCamera != null && uw != null) uw else wide

        // Update LighterGlue + PoseLib match pairs from VioRunner's latest XFeat or RaCo packet when viewing LG,
        // or read live C++ LighterGlue pair count & latency directly from VioRunner in STEREO / DEPTH views.
        if (viewMode == ViewMode.LG && v != null && NativeLib.nativeVioLightGlueReady()) {
            val feat = v.lastFeaturePacked
            val covs = v.lastFeatureCovs
            val detTag = v.lastDetectorTag
            val fts = v.lastFeatureTimestampNs
            if (feat != null && feat.isNotEmpty() && fts != lastLgFeatTs) {
                lastLgFeatTs = fts
                // Capture paired Y images strictly when feature packet advances so LG lines stay aligned.
                val y640 = VioRunner.bilinearDownsampleY(vioSnap.y, vioSnap.yStride, vioSnap.width, vioSnap.height, 640, 480)
                if (detTag != prevLgDetTag) {
                    prevLgFeat = null
                    prevLgCovs = null
                    prevLgY = null
                    prevLgDetTag = detTag
                }
                prevLgY = curLgY
                curLgY = y640
                prevLgW = 640
                prevLgH = 480
                val n = feat[0].toInt()
                lastMedSigmaPx = RaCoCovarianceMath.medianRmsSigmaPx(covs, n)
                if (n > 0 && feat.size >= 1 + n * 2 + n * 64) {
                    val curKp = feat.copyOfRange(1, 1 + n * 2)
                    val curD = feat.copyOfRange(1 + n * 2, 1 + n * 2 + n * 64)
                    val pf = prevLgFeat
                    if (pf != null && pf.isNotEmpty()) {
                        val pn = pf[0].toInt()
                        if (pn > 0 && pf.size >= 1 + pn * 2 + pn * 64) {
                            val prevKp = pf.copyOfRange(1, 1 + pn * 2)
                            val prevD = pf.copyOfRange(1 + pn * 2, 1 + pn * 2 + pn * 64)
                            val t0 = System.nanoTime()
                            val pr = NativeLib.nativeVioLightGlueMatch(prevKp, prevD, curKp, curD)
                            lgMs = (System.nanoTime() - t0) / 1e6
                            lgPairs = pr?.getOrNull(0) ?: 0
                            lgPrevKp = prevKp
                            lgCurKp = curKp
                            lgPrevCovs = prevLgCovs
                            lgCurCovs = covs
                            lgPairData = pr

                            if (pr != null && lgPairs >= 5) {
                                val intr = activeVioIntrinsics640(v)
                                val pl = NativeLib.nativePoseLibVerifyMatches(
                                    prevKp, curKp, pr,
                                    intr.fx, intr.fy, intr.cx, intr.cy, intr.dist, 2.5,
                                )
                                if (pl != null && pl.size >= 5) {
                                    plInliers = pl[0].toInt()
                                    plRotDeg = pl[2].toDouble()
                                    plMs = pl[3].toDouble()
                                    plSolverTag = when (pl[4].toInt()) {
                                        1 -> "PL-E"
                                        2 -> "PL-H"
                                        else -> "PL-0"
                                    }
                                    plInlierMask = if (pl.size > 5) pl.copyOfRange(5, pl.size) else null
                                } else {
                                    plInliers = 0
                                    plRotDeg = 0.0
                                    plMs = 0.0
                                    plSolverTag = ""
                                    plInlierMask = null
                                }
                            } else {
                                plInliers = 0
                                plRotDeg = 0.0
                                plMs = 0.0
                                plSolverTag = ""
                                plInlierMask = null
                            }
                        }
                    }
                    prevLgFeat = feat
                    prevLgCovs = covs
                }
            }
        } else if (v != null) {
            lgPairs = v.lastLgMatches
            lgMs = v.lastLgMs
        }

        val auto = ((sensorOrientation - displayRotation + 360) % 360 + 360) % 360
        val dispRot = (auto + manualRot) % 360

        val bmp = when (viewMode) {
            ViewMode.DEPTH -> {
                val cre = lastCreOutput
                if (cre != null) {
                    drawCreStereoPanels(cre, dispRot)
                } else {
                    drawStereoOrSingleView(wide, uw, v, dispRot)
                }
            }
            ViewMode.LG -> {
                drawLgPanels(vioSnap, dispRot) ?: drawStereoOrSingleView(wide, uw, v, dispRot)
            }
            ViewMode.STEREO -> {
                drawStereoOrSingleView(wide, uw, v, dispRot)
            }
        }

        // Record CSV row (snapshot volatile VIO position once for consistent XYZ across CSV + HUD).
        val vioPos = lastVioPos
        val cre = lastCreOutput
        val modeTag = if (v?.stereoVioCamera != null) "2cam_uw" else "1cam_wide"
        val vioInit = if (v?.initialized == true) 1 else 0
        val pathM = v?.traveledMeters() ?: 0.0
        val speedMps = v?.velocityNorm()?.takeIf { it.isFinite() } ?: 0.0
        val kpN = v?.lastDetN ?: 0
        val gyroDeg = gyroAngle * 180.0 / Math.PI
        runCatching {
            synchronized(csvLock) {
                csv?.write(
                    String.format(
                        Locale.US,
                        "%d,%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%d,%d,%.1f,%.1f,%.4f,%.1f,%.2f\n",
                        saved, wide.timestampNs, modeTag, vioInit,
                        vioPos[0], vioPos[1], vioPos[2],
                        pathM, speedMps, kpN, lgPairs, lgMs,
                        cre?.inferMs ?: 0.0, cre?.centerDepthM ?: 0.0, cre?.validPct ?: 0.0, gyroDeg,
                    ).toByteArray(),
                )
                if (++saved % 15 == 0) csv?.flush()
            }
        }

        val rig = stereoRig
        val hudText = buildString {
            if (rig != null && useTwoCamVio) {
                append(String.format(Locale.US, "2-CAM VIO [UW 120° · %.2fmm]  W:%.0ffps UW:%.0ffps", rig.baselineMm, wideFps, uwFps))
            } else {
                append(String.format(Locale.US, "1-CAM VIO [WIDE]  W:%.0ffps", wideFps))
            }
            val vioState = when {
                v == null -> "STARTING..."
                v.initialized -> String.format(
                    Locale.US, "TRACKING  pos=(%.2f,%.2f,%.2f)m  path=%.2fm  v=%.2fm/s",
                    vioPos[0], vioPos[1], vioPos[2], pathM, speedMps,
                )
                v.initReadyToMove() -> "INIT (move phone gently)"
                else -> "INIT (hold / move for parallax)"
            }
            append("\nVIO: ").append(vioState)
            val activeDet = v?.lastDetectorTag ?: selectedDetectorMode.shortLabel
            if (activeDet != VioDetectorMode.XFEAT.shortLabel) {
                append(String.format(
                    Locale.US, "\n%s [%s]: %d kp (RaCo %.1f+%.1fms · XF %.1fms)  Ceres: %.1fms",
                    activeDet, racoBackend, kpN, v?.lastRaCoInferMs ?: 0.0, v?.lastRaCoPostMs ?: 0.0,
                    v?.lastDescMs ?: 0.0, v?.tFeedMs ?: 0.0,
                ))
            } else {
                append(String.format(
                    Locale.US, "\nXFeat: %d kp (%.1fms)  Ceres: %.1fms",
                    kpN, v?.tFeatMs ?: 0.0, v?.tFeedMs ?: 0.0,
                ))
            }
            if (racoStatus.isNotEmpty()) {
                append("\nModel: ").append(racoStatus)
            } else if (viewMode == ViewMode.LG) {
                val pct = if (lgPairs > 0) (100.0 * plInliers / lgPairs) else 0.0
                val tag = if (plSolverTag.isNotEmpty()) "[$plSolverTag] " else ""
                val sigTxt = if (lastMedSigmaPx > 0.0) {
                    String.format(Locale.US, "  med σ=%.2fpx", lastMedSigmaPx)
                } else ""
                append(String.format(
                    Locale.US, "\nLG+PoseLib %s%d/%d inl (%.0f%%)  ΔR=%.1f°  LG %.1fms + PL %.1fms%s",
                    tag, plInliers, lgPairs, pct, plRotDeg, lgMs, plMs, sigTxt,
                ))
            } else {
                append(String.format(Locale.US, "  LG: %d pairs (%.1fms)", lgPairs, lgMs))
            }
            append("\nCREStereo: ").append(creStatus)
        }

        runOnUiThread {
            if (!destroyed) {
                image.setImageBitmap(bmp)
                status.text = hudText
            }
        }
    }

    private fun rotateBitmap(src: Bitmap, deg: Int): Bitmap {
        if (deg % 360 == 0) return src
        val m = Matrix().apply { postRotate(deg.toFloat()) }
        val out = Bitmap.createBitmap(src, 0, 0, src.width, src.height, m, true)
        src.recycle()
        return out
    }

    private fun yuvToGrayBitmap(snap: YuvSnapshot, dstW: Int, dstH: Int): Bitmap {
        val y = VioRunner.bilinearDownsampleY(snap.y, snap.yStride, snap.width, snap.height, dstW, dstH)
        val bmp = Bitmap.createBitmap(dstW, dstH, Bitmap.Config.ARGB_8888)
        val px = IntArray(dstW * dstH)
        for (i in 0 until dstW * dstH) {
            val v = y[i].toInt() and 0xff
            px[i] = (0xff shl 24) or (v shl 16) or (v shl 8) or v
        }
        bmp.setPixels(px, 0, dstW, 0, 0, dstW, dstH)
        return bmp
    }

    private fun combineSideBySide(left: Bitmap, right: Bitmap, leftTitle: String, rightTitle: String): Bitmap {
        val w = left.width
        val h = left.height
        val out = Bitmap.createBitmap(w * 2, h, Bitmap.Config.ARGB_8888)
        val c = Canvas(out)
        c.drawBitmap(left, 0f, 0f, null)
        c.drawBitmap(right, w.toFloat(), 0f, null)
        left.recycle()
        right.recycle()
        val div = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(56, 189, 248); strokeWidth = 2.5f; style = Paint.Style.STROKE
        }
        val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE; textSize = 18f; isFakeBoldText = true
            setShadowLayer(3f, 1f, 1f, Color.BLACK)
        }
        c.drawLine(w.toFloat(), 0f, w.toFloat(), h.toFloat(), div)
        c.drawText(leftTitle, 10f, 24f, label)
        c.drawText(rightTitle, w + 10f, 24f, label)
        return out
    }

    private fun drawStereoOrSingleView(wide: YuvSnapshot, uw: YuvSnapshot?, v: VioRunner?, dispRot: Int): Bitmap {
        val kp = v?.lastKp
        val uwDrivesVio = v?.stereoVioCamera != null
        val dot = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(0, 255, 190); style = Paint.Style.FILL
        }

        fun renderEye(snap: YuvSnapshot, drawKp: Boolean): Bitmap {
            val b = yuvToGrayBitmap(snap, 320, 240)
            if (drawKp && kp != null) {
                val c = Canvas(b)
                var i = 0
                while (i + 1 < kp.size) {
                    c.drawCircle(kp[i] * 0.5f, kp[i + 1] * 0.5f, 2.2f, dot)
                    i += 2
                }
            }
            return rotateBitmap(b, dispRot)
        }

        if (uw != null && useTwoCamVio) {
            val left = renderEye(wide, !uwDrivesVio)
            val right = renderEye(uw, uwDrivesVio)
            return combineSideBySide(
                left, right,
                "Wide ${wide.width}x${wide.height}",
                "UW 120° (VIO) ${uw.width}x${uw.height}",
            )
        }
        return renderEye(wide, true)
    }

    private fun drawCreStereoPanels(out: CreStereoRunner.FrameOutput, dispRot: Int): Bitmap {
        val w = CreStereoRunner.WIDTH
        val h = CreStereoRunner.HEIGHT
        val rgbBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val depthBmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val rgbPx = IntArray(w * h)
        val depthPx = IntArray(w * h)
        val rgb = out.rectLeftRgb
        val depth = out.depthMeters
        for (i in 0 until w * h) {
            val si = i * 3
            val r = rgb[si].toInt() and 0xff
            val g = rgb[si + 1].toInt() and 0xff
            val b = rgb[si + 2].toInt() and 0xff
            rgbPx[i] = (0xff shl 24) or (r shl 16) or (g shl 8) or b
            depthPx[i] = CreStereoRunner.depthToColorArgb(depth[i])
        }
        rgbBmp.setPixels(rgbPx, 0, w, 0, 0, w, h)
        depthBmp.setPixels(depthPx, 0, w, 0, 0, w, h)

        val rotRgb = rotateBitmap(rgbBmp, dispRot)
        val rotDepth = rotateBitmap(depthBmp, dispRot)
        val centerTxt = if (out.centerDepthM > 0.0) {
            String.format(Locale.US, "%.1f cm", out.centerDepthM * 100.0)
        } else {
            "-- cm"
        }
        val leftLabel = if (creRectInfo?.leftIsUw == true) "Rectified UW" else "Rectified Wide"
        val combined = combineSideBySide(
            rotRgb, rotDepth,
            leftLabel,
            "Depth [$creBackend] $centerTxt",
        )
        // Draw center crosshairs on both panels.
        val c = Canvas(combined)
        val cross = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE; strokeWidth = 2f; style = Paint.Style.STROKE
        }
        val pw = combined.width / 2f
        val ph = combined.height.toFloat()
        val cy = ph / 2f
        c.drawLine(pw / 2f - 10f, cy, pw / 2f + 10f, cy, cross)
        c.drawLine(pw / 2f, cy - 10f, pw / 2f, cy + 10f, cross)
        c.drawLine(pw + pw / 2f - 10f, cy, pw + pw / 2f + 10f, cy, cross)
        c.drawLine(pw + pw / 2f, cy - 10f, pw + pw / 2f, cy + 10f, cross)
        return combined
    }

    private data class ScaledIntrinsics(
        val fx: Double,
        val fy: Double,
        val cx: Double,
        val cy: Double,
        val dist: DoubleArray?,
    )

    private fun activeVioIntrinsics640(v: VioRunner): ScaledIntrinsics {
        val g = v.stereoVioCamera?.uwIntrinsics
            ?: loadCalibratedWideIntrinsics()
            ?: stereoRig?.wideInfo?.guess
        if (g != null && g.width > 10.0 && g.height > 10.0 && g.fx > 10.0 && g.fy > 10.0) {
            val sx = 640.0 / g.width
            val sy = 480.0 / g.height
            val d4 = if (g.dist.size >= 4) doubleArrayOf(g.dist[0], g.dist[1], g.dist[2], g.dist[3]) else null
            return ScaledIntrinsics(g.fx * sx, g.fy * sy, g.cx * sx, g.cy * sy, d4)
        }
        return ScaledIntrinsics(520.0, 520.0, 320.0, 240.0, null)
    }

    private fun drawLgPanels(curSnap: YuvSnapshot, dispRot: Int): Bitmap? {
        val prev = prevLgY ?: return null
        val pk = lgPrevKp ?: return null
        val ck = lgCurKp ?: return null
        val pairs = lgPairData ?: return null
        val count = pairs.getOrNull(0) ?: 0
        if (count <= 0) return null

        val w = 320
        val h = 240
        val curSrc = curLgY
        val curY = if (curSrc != null && prevLgW > 0 && prevLgH > 0) {
            VioRunner.bilinearDownsampleY(curSrc, prevLgW, prevLgW, prevLgH, w, h)
        } else {
            VioRunner.bilinearDownsampleY(curSnap.y, curSnap.yStride, curSnap.width, curSnap.height, w, h)
        }
        val prevSmall = VioRunner.bilinearDownsampleY(prev, prevLgW, prevLgW, prevLgH, w, h)

        val bmp = Bitmap.createBitmap(w * 2, h, Bitmap.Config.ARGB_8888)
        val px = IntArray(w * 2 * h)
        for (yy in 0 until h) {
            for (xx in 0 until w) {
                val lv = prevSmall[yy * w + xx].toInt() and 0xff
                px[yy * w * 2 + xx] = (0xff shl 24) or (lv shl 16) or (lv shl 8) or lv
                val rv = curY[yy * w + xx].toInt() and 0xff
                px[yy * w * 2 + w + xx] = (0xff shl 24) or (rv shl 16) or (rv shl 8) or rv
            }
        }
        bmp.setPixels(px, 0, w * 2, 0, 0, w * 2, h)
        val c = Canvas(bmp)
        val div = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(56, 189, 248); style = Paint.Style.STROKE; strokeWidth = 2.0f }
        val inlLine = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(220, 48, 255, 130); style = Paint.Style.STROKE; strokeWidth = 1.4f }
        val outLine = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(150, 245, 70, 70); style = Paint.Style.STROKE; strokeWidth = 1.0f }
        val inlDot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(48, 255, 130); style = Paint.Style.FILL }
        val outDot = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(245, 70, 70); style = Paint.Style.FILL }
        val covPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(215, 56, 215, 255); style = Paint.Style.STROKE; strokeWidth = 1.2f }
        c.drawLine(w.toFloat(), 0f, w.toFloat(), h.toFloat(), div)

        val mask = plInlierMask
        val hasMask = mask != null && mask.size >= count
        val pCov = lgPrevCovs
        val cCov = lgCurCovs

        fun drawCovEllipse(cxPx: Float, cyPx: Float, covArr: FloatArray?, idx: Int) {
            if (covArr == null || idx * 3 + 2 >= covArr.size) return
            val e = RaCoCovarianceMath.decompose(covArr[idx * 3], covArr[idx * 3 + 1], covArr[idx * 3 + 2])
            // Scale 640x480 -> 320x240 (0.5x) and draw 2.5-sigma uncertainty ellipse (clamped for legibility).
            val rx = (e.sigmaMajorPx * 0.5f * 2.5f).coerceIn(1.5f, 16f)
            val ry = (e.sigmaMinorPx * 0.5f * 2.5f).coerceIn(1.5f, 16f)
            c.save()
            c.translate(cxPx, cyPx)
            c.rotate(e.angleDeg)
            c.drawOval(-rx, -ry, rx, ry, covPaint)
            c.restore()
        }

        // Pass 1: PoseLib rejected outliers in red underneath.
        if (hasMask && mask != null) {
            for (i in 0 until count) {
                if (mask[i] > 0.5f) continue
                val a = pairs[1 + i * 2]
                val b = pairs[2 + i * 2]
                if (a < 0 || b < 0 || a * 2 + 1 >= pk.size || b * 2 + 1 >= ck.size) continue
                val x0 = pk[a * 2] * 0.5f; val y0 = pk[a * 2 + 1] * 0.5f
                val x1 = ck[b * 2] * 0.5f; val y1 = ck[b * 2 + 1] * 0.5f
                c.drawLine(x0, y0, w + x1, y1, outLine)
                c.drawCircle(x0, y0, 1.8f, outDot)
                c.drawCircle(w + x1, y1, 1.8f, outDot)
            }
        }

        // Pass 2: PoseLib geometric inliers in bright green (+ cyan RaCo 2.5σ covariance ellipses).
        for (i in 0 until count) {
            if (hasMask && mask != null && mask[i] <= 0.5f) continue
            val a = pairs[1 + i * 2]
            val b = pairs[2 + i * 2]
            if (a < 0 || b < 0 || a * 2 + 1 >= pk.size || b * 2 + 1 >= ck.size) continue
            val x0 = pk[a * 2] * 0.5f; val y0 = pk[a * 2 + 1] * 0.5f
            val x1 = ck[b * 2] * 0.5f; val y1 = ck[b * 2 + 1] * 0.5f
            c.drawLine(x0, y0, w + x1, y1, inlLine)
            c.drawCircle(x0, y0, 2.0f, inlDot)
            c.drawCircle(w + x1, y1, 2.0f, inlDot)
            drawCovEllipse(x0, y0, pCov, a)
            drawCovEllipse(w + x1, y1, cCov, b)
        }
        val rotated = rotateBitmap(bmp, dispRot)
        val rc = Canvas(rotated)
        val label = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.WHITE; textSize = 15f; isFakeBoldText = true
            setShadowLayer(3f, 1f, 1f, Color.BLACK)
        }
        val hdr = "$prevLgDetTag + LG + PoseLib ($plInliers/$count inl)"
        rc.drawText(hdr, 10f, 20f, label)
        return rotated
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 9 && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            camHandler?.post {
                if (!destroyed && !paused && device == null && !cameraOpening) {
                    discoverAndStart()
                }
            }
        }
    }

    companion object {
        private const val TAG = "EasyScanner"
    }
}
