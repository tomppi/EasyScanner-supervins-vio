package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLSurface
import android.opengl.GLES30
import android.opengl.Matrix
import android.util.AttributeSet
import android.util.Log
import android.view.Choreographer
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.TextureView
import android.view.View
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.ArrayDeque
import java.util.concurrent.ConcurrentLinkedQueue
import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Zero-GC coarse 3D spatial voxel deduplicator for the live AR laser overlay (unit-testable on JVM).
 *
 * Keeps at most one representative world point per [voxelSizeM] cube (default `3.5 mm`) up to
 * [maxVoxels] unique cells (`131,072` cells ~= `1.60 m^2` of scanned surface), so re-sweeping the
 * same area consumes zero new GPU slots and painted coarse laser lines remain visible for the
 * entire scan at a tiny fraction of raw 4K point-cloud cost.
 */
internal class CoarseVoxelCloud(
    val voxelSizeM: Float = DEFAULT_VOXEL_SIZE_M,
    val maxVoxels: Int = MAX_COARSE_VOXELS,
) {
    private val invVoxel: Float = 1f / voxelSizeM.coerceAtLeast(1e-4f)
    private val hashCap: Int = run {
        var c = 1024
        val want = max(1024, maxVoxels * 2)
        while (c < want && c < (1 shl 22)) c = c shl 1
        c
    }
    private val hashMask: Int = hashCap - 1
    private val hashEpoch = IntArray(hashCap)
    private val hashKey = LongArray(hashCap)
    private var epoch = 1

    /** Flat `[x0, y0, z0, ...]` CPU mirror of every unique occupied voxel for instant EGL restore. */
    val pointsXyz = FloatArray(maxVoxels * 3)
    var count: Int = 0
        private set
    var totalSeenPoints: Int = 0
        private set

    fun reset() {
        if (epoch == Int.MAX_VALUE) {
            hashEpoch.fill(0)
            epoch = 1
        } else {
            epoch++
        }
        count = 0
        totalSeenPoints = 0
    }

    /**
     * Ingests interleaved world-metre coordinates `[x, y, z, ...]` in `[startFloat, endFloat)` and
     * writes only newly discovered coarse voxels into [outNewFloats] (if non-null).
     * Returns the number of newly added voxels.
     */
    fun ingest(
        worldPts: FloatArray,
        startFloat: Int = 0,
        endFloat: Int = worldPts.size,
        outNewFloats: FloatArray? = null,
    ): Int {
        val lim = min(endFloat, worldPts.size)
        val outMaxPts = if (outNewFloats != null) outNewFloats.size / 3 else Int.MAX_VALUE
        var added = 0
        var i = startFloat
        while (i + 2 < lim) {
            val x = worldPts[i]
            val y = worldPts[i + 1]
            val z = worldPts[i + 2]
            i += 3
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
            totalSeenPoints++
            if (count >= maxVoxels || added >= outMaxPts) continue

            val vx = floor((x * invVoxel).toDouble()).toInt()
            val vy = floor((y * invVoxel).toDouble()).toInt()
            val vz = floor((z * invVoxel).toDouble()).toInt()
            val key = ((vx + COORD_BIAS).toLong() and COORD_MASK) or
                (((vy + COORD_BIAS).toLong() and COORD_MASK) shl 21) or
                (((vz + COORD_BIAS).toLong() and COORD_MASK) shl 42)

            val h = key * HASH_MUL
            var slot = ((h xor (h ushr 32)).toInt()) and hashMask
            var found = false
            while (hashEpoch[slot] == epoch) {
                if (hashKey[slot] == key) {
                    found = true
                    break
                }
                slot = (slot + 1) and hashMask
            }
            if (found) continue

            hashEpoch[slot] = epoch
            hashKey[slot] = key
            val dst = count * 3
            pointsXyz[dst] = x
            pointsXyz[dst + 1] = y
            pointsXyz[dst + 2] = z
            count++
            if (outNewFloats != null) {
                val od = added * 3
                outNewFloats[od] = x
                outNewFloats[od + 1] = y
                outNewFloats[od + 2] = z
            }
            added++
        }
        return added
    }

    companion object {
        const val DEFAULT_VOXEL_SIZE_M = 0.0035f
        const val MAX_COARSE_VOXELS = 131_072
        private const val COORD_BIAS = 1 shl 20
        private const val COORD_MASK = 0x1FFFFFL
        private const val HASH_MUL = -7046029254386353131L // 0x9E3779B97F4A7C15
    }
}

/**
 * Pure-Kotlin geometry/bounds tracker for the live Fusion 3D coverage preview (unit-testable on JVM).
 */
internal class FusionPreviewStats {
    var totalLaserPoints: Int = 0
        private set
    var keyframeCount: Int = 0
        private set

    // Running bounding box of captured laser points (world metres).
    var minX = Float.POSITIVE_INFINITY; private set
    var minY = Float.POSITIVE_INFINITY; private set
    var minZ = Float.POSITIVE_INFINITY; private set
    var maxX = Float.NEGATIVE_INFINITY; private set
    var maxY = Float.NEGATIVE_INFINITY; private set
    var maxZ = Float.NEGATIVE_INFINITY; private set

    // Fallback bounding box of camera positions when no laser points exist yet.
    private var camMinX = Float.POSITIVE_INFINITY
    private var camMinY = Float.POSITIVE_INFINITY
    private var camMinZ = Float.POSITIVE_INFINITY
    private var camMaxX = Float.NEGATIVE_INFINITY
    private var camMaxY = Float.NEGATIVE_INFINITY
    private var camMaxZ = Float.NEGATIVE_INFINITY
    private var camCount = 0

    // Incremental robust centroid (clamped against single far outliers).
    private var sumX = 0.0
    private var sumY = 0.0
    private var sumZ = 0.0
    private var sumN = 0

    fun reset() {
        resetLaserCloud()
        keyframeCount = 0
        camMinX = Float.POSITIVE_INFINITY; camMinY = Float.POSITIVE_INFINITY; camMinZ = Float.POSITIVE_INFINITY
        camMaxX = Float.NEGATIVE_INFINITY; camMaxY = Float.NEGATIVE_INFINITY; camMaxZ = Float.NEGATIVE_INFINITY
        camCount = 0
    }

    /** Clears only laser point cloud stats (used on EGL context loss when GPU cloud VBO is recreated). */
    fun resetLaserCloud() {
        totalLaserPoints = 0
        minX = Float.POSITIVE_INFINITY; minY = Float.POSITIVE_INFINITY; minZ = Float.POSITIVE_INFINITY
        maxX = Float.NEGATIVE_INFINITY; maxY = Float.NEGATIVE_INFINITY; maxZ = Float.NEGATIVE_INFINITY
        sumX = 0.0; sumY = 0.0; sumZ = 0.0; sumN = 0
    }

    fun recordLaserPoints(worldPts: FloatArray, countFloats: Int = worldPts.size) {
        var i = 0
        while (i + 2 < countFloats) {
            val x = worldPts[i]; val y = worldPts[i + 1]; val z = worldPts[i + 2]
            i += 3
            if (!x.isFinite() || !y.isFinite() || !z.isFinite()) continue
            totalLaserPoints++
            if (x < minX) minX = x; if (x > maxX) maxX = x
            if (y < minY) minY = y; if (y > maxY) maxY = y
            if (z < minZ) minZ = z; if (z > maxZ) maxZ = z
            sumX += x; sumY += y; sumZ += z; sumN++
        }
    }

    fun recordCameraPosition(cx: Float, cy: Float, cz: Float, isKeyframe: Boolean) {
        if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite()) return
        if (isKeyframe) keyframeCount++
        camCount++
        if (cx < camMinX) camMinX = cx; if (cx > camMaxX) camMaxX = cx
        if (cy < camMinY) camMinY = cy; if (cy > camMaxY) camMaxY = cy
        if (cz < camMinZ) camMinZ = cz; if (cz > camMaxZ) camMaxZ = cz
    }

    /** Lowest Z (metres) seen across laser points or camera positions, for placing the reference floor grid. */
    fun floorZ(): Float = when {
        minZ.isFinite() -> minZ - 0.02f
        camMinZ.isFinite() -> camMinZ - 0.05f
        else -> -0.05f
    }

    /** Returns `[cx, cy, cz, radius]` framing either the captured laser cloud or the camera path. */
    fun computeFraming(): FloatArray {
        if (sumN >= 10) {
            val cx = (sumX / sumN).toFloat()
            val cy = (sumY / sumN).toFloat()
            val cz = (sumZ / sumN).toFloat()
            val dx = (maxX - minX).coerceAtMost(3.0f)
            val dy = (maxY - minY).coerceAtMost(3.0f)
            val dz = (maxZ - minZ).coerceAtMost(3.0f)
            val r = (sqrt(dx * dx + dy * dy + dz * dz) * 0.55f).coerceIn(0.08f, 2.0f)
            return floatArrayOf(cx, cy, cz, r)
        }
        if (camCount >= 1) {
            val cx = (camMinX + camMaxX) * 0.5f
            val cy = (camMinY + camMaxY) * 0.5f
            val cz = (camMinZ + camMaxZ) * 0.5f
            val dx = camMaxX - camMinX; val dy = camMaxY - camMinY; val dz = camMaxZ - camMinZ
            val r = (sqrt(dx * dx + dy * dy + dz * dz) * 0.65f).coerceIn(0.18f, 2.5f)
            return floatArrayOf(cx, cy, cz, r)
        }
        return floatArrayOf(0f, 0f, 0f, 0.35f)
    }
}

/**
 * Pure-Kotlin mirror of the AR Scan Overlay GPU vertex shader (`AR_CLOUD_VS`).
 * Used for CPU uniform setup (`computeScreenFit`) and deterministic JVM unit tests verifying
 * exact sub-pixel parity with `OverlayView` across all sensor orientations (0/90/180/270)
 * and Brown-Conrady lens distortion.
 */
internal object FusionArProjection {
    const val NEAR_Z_M = 0.05
    const val FAR_Z_M = 4.0
    const val MAX_RAY_R2 = 4.0

    /**
     * Computes `[scaleX, scaleY, offX, offY]` mapping normalized rotated sensor coords `[0..1]`
     * into normalized view coords `[0..1]`, matching `OverlayView.onDraw`'s letterbox transform.
     */
    fun computeScreenFit(
        viewW: Int,
        viewH: Int,
        frameW: Int,
        frameH: Int,
        sensorOrientationDeg: Int,
        out4: FloatArray = FloatArray(4),
    ): FloatArray {
        val rot = ((sensorOrientationDeg % 360) + 360) % 360
        val fw = max(1, frameW).toFloat()
        val fh = max(1, frameH).toFloat()
        val vw = max(1, viewW).toFloat()
        val vh = max(1, viewH).toFloat()
        val rw = if (rot % 180 == 0) fw else fh
        val rh = if (rot % 180 == 0) fh else fw
        val s = min(vw / rw, vh / rh)
        val ox = (vw - rw * s) * 0.5f
        val oy = (vh - rh * s) * 0.5f
        out4[0] = (rw * s) / vw
        out4[1] = (rh * s) / vh
        out4[2] = ox / vw
        out4[3] = oy / vh
        return out4
    }

    /**
     * Projects world point `(wx, wy, wz)` (metres) into OpenGL NDC `[ndcX, ndcY, ndcZ, camZ]`
     * using exact Brown-Conrady `(k1, k2, p1, p2, k3)` distortion, live focus-corrected `K`,
     * and `OverlayView`-identical sensor rotation & letterbox fit. Returns `null` if clipped.
     */
    fun projectWorldToNdc(
        wx: Double,
        wy: Double,
        wz: Double,
        pose: RigidPose,
        k4: DoubleArray,
        dist5: DoubleArray,
        frameW: Int,
        frameH: Int,
        viewW: Int,
        viewH: Int,
        sensorOrientationDeg: Int,
    ): DoubleArray? {
        if (frameW <= 0 || frameH <= 0 || viewW <= 0 || viewH <= 0 || k4.size < 4 || dist5.size < 5) return null
        val pc = pose.worldToCamera(wx, wy, wz)
        val z = pc[2]
        if (!z.isFinite() || z < NEAR_Z_M || z > FAR_Z_M) return null
        val x = pc[0] / z
        val y = pc[1] / z
        val r2 = x * x + y * y
        if (!r2.isFinite() || r2 > MAX_RAY_R2) return null
        val k1 = dist5[0]; val k2 = dist5[1]; val p1 = dist5[2]; val p2 = dist5[3]; val k3 = dist5[4]
        val rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        val xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        val yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        val su = (k4[0] * xd + k4[2]) / frameW.toDouble()
        val sv = (k4[1] * yd + k4[3]) / frameH.toDouble()
        if (su < -0.05 || su > 1.05 || sv < -0.05 || sv > 1.05) return null
        val rot = ((sensorOrientationDeg % 360) + 360) % 360
        val rx: Double
        val ry: Double
        when (rot) {
            90 -> { rx = 1.0 - sv; ry = su }
            180 -> { rx = 1.0 - su; ry = 1.0 - sv }
            270 -> { rx = sv; ry = 1.0 - su }
            else -> { rx = su; ry = sv }
        }
        val fit = computeScreenFit(viewW, viewH, frameW, frameH, rot)
        val scrX = fit[2].toDouble() + rx * fit[0].toDouble()
        val scrY = fit[3].toDouble() + ry * fit[1].toDouble()
        val ndcX = scrX * 2.0 - 1.0
        val ndcY = 1.0 - scrY * 2.0
        val depth01 = ((FAR_Z_M / (FAR_Z_M - NEAR_Z_M)) * (1.0 - NEAR_Z_M / z)).coerceIn(0.0, 1.0)
        val ndcZ = depth01 * 2.0 - 1.0
        return doubleArrayOf(ndcX, ndcY, ndcZ, z)
    }
}

/**
 * Pure-Kotlin AR overlay pacing and pose-dedup rules (unit-testable on JVM).
 *
 * Caps `AR_OVERLAY` redraws to the camera preview cadence (30 fps default, up to 60 fps) instead
 * of running unthrottled at 120 Hz on high-refresh displays, eliminating 4x redundant GPU draws
 * and `VioRunner` lock contention while keeping AR projection locked 1:1 to every camera frame.
 */
internal object FusionArThrottle {
    const val MIN_AR_FPS = 15
    const val MAX_AR_FPS = 60
    const val DEFAULT_AR_FPS = 30
    /** 2 ms vsync slack so 120 Hz ticks (`4 * 8.33 ms = 33.33 ms`) hit 30 Hz cleanly without skipping. */
    const val VSYNC_TOLERANCE_NS = 2_000_000L
    private const val POSE_EPS = 5e-5

    fun minIntervalNs(targetFps: Int): Long =
        1_000_000_000L / targetFps.coerceIn(MIN_AR_FPS, MAX_AR_FPS).toLong()

    fun shouldTriggerTick(nowNs: Long, lastTickNs: Long, targetFps: Int): Boolean {
        if (lastTickNs <= 0L || nowNs < lastTickNs) return true
        return (nowNs - lastTickNs) >= (minIntervalNs(targetFps) - VSYNC_TOLERANCE_NS)
    }

    fun isPoseUnchanged(prevR: DoubleArray, prevT: DoubleArray, nextPose: RigidPose): Boolean {
        val nr = nextPose.r
        val nt = nextPose.t
        if (prevR.size < 9 || prevT.size < 3 || nr.size < 9 || nt.size < 3) return false
        for (i in 0 until 3) {
            if (kotlin.math.abs(prevT[i] - nt[i]) > POSE_EPS) return false
        }
        for (i in 0 until 9) {
            if (kotlin.math.abs(prevR[i] - nr[i]) > POSE_EPS) return false
        }
        return true
    }
}

/**
 * Translucent OpenGL ES 3.0 live 3D & Full-Screen AR Scan Overlay view for Fusion Capture.
 *
 * Built on [TextureView] (`isOpaque = false`) with a dedicated `EGL14` GLES 3.0 render thread so:
 * 1. Premultiplied RGBA8888 alpha composites cleanly over the live `TextureView` camera feed
 *    (no `SurfaceView` black-hole punch-through, and stays strictly behind HUD pills & bottom dock).
 * 2. Switching between [ViewMode.AR_OVERLAY], [ViewMode.MINI_ORBIT], and [ViewMode.FULL_ORBIT]
 *    resizes the EGL window surface in place without losing the 524,288-point GPU VBO.
 * 3. In [ViewMode.AR_OVERLAY], renders the accumulated metric laser point cloud locked 1:1 onto
 *    the real-world object using 60 Hz IMU-propagated Wide camera poses + focus-corrected `K(D)`
 *    + Brown-Conrady lens distortion, while passing touches straight through to the viewfinder.
 */
class FusionPreviewView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : TextureView(context, attrs), TextureView.SurfaceTextureListener {

    enum class ViewMode {
        /** Compact translucent top-right 3D orbit minimap. */
        MINI_ORBIT,
        /** Full-viewport interactive 3D orbit/pan/zoom point cloud viewer. */
        FULL_ORBIT,
        /** Full-screen 100% transparent camera-locked AR scan overlay directly over the live viewfinder. */
        AR_OVERLAY,
    }

    private class PendingBatch(
        val capturedLaser: FloatArray?, // non-null only for actually recorded frames
        val liveLaser: FloatArray?,     // live active beam preview
        val pose: RigidPose?,
        val isKeyframe: Boolean,
    )

    private val queue = ConcurrentLinkedQueue<PendingBatch>()
    private val totalCapturedPointsAtomic = AtomicInteger(0)
    private val coarseVoxelCountAtomic = AtomicInteger(0)
    private val totalKeyframesAtomic = AtomicInteger(0)
    private val displayDensity = resources.displayMetrics.density.coerceAtLeast(1f)

    /** Thread-safe 60 Hz IMU-propagated Wide camera pose + K(D) + dist5 + WxH provider for AR Overlay. */
    @Volatile var arPoseProvider: ((DoubleArray, DoubleArray, IntArray) -> RigidPose?)? = null

    /** Thread-safe fallback calibration snapshot (used when TagTracker owns the pose). */
    @Volatile var arCalibrationProvider: ((DoubleArray, DoubleArray, IntArray) -> Boolean)? = null

    /** Sensor rotation in degrees CW (`0`, `90`, `180`, `270`), matching `OverlayView.sensorOrientation`. */
    @Volatile var sensorOrientation: Int = 90
        set(value) {
            field = value
            requestRender()
        }

    /** True during active laser capture so all 3D minimap trajectory/frustum/orbit work is skipped. */
    @Volatile var minimapSuspended: Boolean = false

    @Volatile var viewMode: ViewMode = ViewMode.MINI_ORBIT
        private set

    /** Target AR overlay cadence in Hz (synced to camera target FPS, default 30 Hz — never 120 Hz). */
    @Volatile var targetArFps: Int = FusionArThrottle.DEFAULT_AR_FPS
    @Volatile var targetOrbitFps: Int = FusionArThrottle.DEFAULT_AR_FPS

    private val renderer = PreviewRenderer(
        queue = queue,
        displayDensity = displayDensity,
        getViewMode = { viewMode },
        isMinimapSuspended = { minimapSuspended },
        getSensorOrientation = { sensorOrientation },
        getArPose = { k4, d5, wh2 -> arPoseProvider?.invoke(k4, d5, wh2) },
        getArCalibration = { k4, d5, wh2 -> arCalibrationProvider?.invoke(k4, d5, wh2) == true },
        onCoarseVoxelCountChanged = { c -> coarseVoxelCountAtomic.set(c) },
    )

    // --- Dedicated EGL14 render thread state ---
    private val renderLock = Object()
    private val eventQueue = ArrayDeque<Runnable>()
    private var renderThread: RenderThread? = null
    private var paused = false
    private var surfaceAvailable = false
    private var renderRequested = false
    private var sizeChanged = false
    private var surfaceW = 1
    private var surfaceH = 1
    private var arTickerPosted = false
    @Volatile private var lastArTickNs = 0L
    @Volatile private var lastPushTickNs = 0L

    private val arFrameCallback = object : Choreographer.FrameCallback {
        override fun doFrame(frameTimeNanos: Long) {
            arTickerPosted = false
            if (shouldRunArTicker()) {
                val nowNs = System.nanoTime()
                if (FusionArThrottle.shouldTriggerTick(nowNs, lastArTickNs, targetArFps)) {
                    lastArTickNs = nowNs
                    requestRender()
                }
                postArTicker()
            }
        }
    }

    val totalCapturedPoints: Int
        get() = totalCapturedPointsAtomic.get()
    val coarseVoxelCount: Int
        get() = coarseVoxelCountAtomic.get()
    val totalKeyframes: Int
        get() = totalKeyframesAtomic.get()

    init {
        isOpaque = false
        surfaceTextureListener = this
    }

    private fun shouldRunArTicker(): Boolean =
        viewMode == ViewMode.AR_OVERLAY && !paused && surfaceAvailable && isAttachedToWindow && visibility == View.VISIBLE

    private fun postArTicker() {
        if (arTickerPosted || !shouldRunArTicker()) return
        arTickerPosted = true
        Choreographer.getInstance().postFrameCallback(arFrameCallback)
    }

    private fun stopArTicker() {
        if (!arTickerPosted) return
        arTickerPosted = false
        Choreographer.getInstance().removeFrameCallback(arFrameCallback)
    }

    private fun syncArTickerOnUi() {
        post {
            if (shouldRunArTicker()) postArTicker() else stopArTicker()
        }
    }

    fun setViewMode(mode: ViewMode) {
        if (viewMode == mode) return
        viewMode = mode
        lastArTickNs = 0L
        lastPushTickNs = 0L
        queueEvent {
            renderer.fullscreenMode = (mode == ViewMode.FULL_ORBIT)
            renderer.invalidateArCache()
        }
        requestRender()
        syncArTickerOnUi()
    }

    fun setFullscreenPointScale(fullscreen: Boolean) {
        queueEvent {
            renderer.fullscreenMode = fullscreen
        }
        requestRender()
    }

    fun onResume() {
        synchronized(renderLock) {
            paused = false
            renderRequested = true
            renderLock.notifyAll()
        }
        syncArTickerOnUi()
    }

    fun onPause() {
        stopArTicker()
        synchronized(renderLock) {
            paused = true
            renderLock.notifyAll()
        }
    }

    fun queueEvent(r: Runnable) {
        synchronized(renderLock) {
            eventQueue.addLast(r)
            renderLock.notifyAll()
        }
    }

    fun requestRender() {
        synchronized(renderLock) {
            renderRequested = true
            renderLock.notifyAll()
        }
    }

    override fun onVisibilityChanged(changedView: View, visibility: Int) {
        super.onVisibilityChanged(changedView, visibility)
        if (visibility == View.VISIBLE) {
            requestRender()
            syncArTickerOnUi()
        } else {
            stopArTicker()
        }
    }

    override fun onDetachedFromWindow() {
        stopArTicker()
        super.onDetachedFromWindow()
    }

    // --- TextureView.SurfaceTextureListener ---

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
        val oldThread: RenderThread?
        synchronized(renderLock) {
            oldThread = renderThread
            surfaceAvailable = true
            surfaceW = max(1, width)
            surfaceH = max(1, height)
            sizeChanged = true
            renderRequested = true
        }
        oldThread?.requestExitAndWait()
        val t = RenderThread(surface)
        synchronized(renderLock) {
            renderThread = t
        }
        t.start()
        syncArTickerOnUi()
    }

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
        synchronized(renderLock) {
            surfaceW = max(1, width)
            surfaceH = max(1, height)
            sizeChanged = true
            renderRequested = true
            renderLock.notifyAll()
        }
    }

    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        stopArTicker()
        val t: RenderThread?
        synchronized(renderLock) {
            surfaceAvailable = false
            t = renderThread
            renderThread = null
        }
        t?.requestExitAndWait()
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {
        // Rendered asynchronously by RenderThread.
    }

    /**
     * Pushes a frame from `FrameProcessor` (lock-free, safe on 30 fps camera thread).
     * Pass [capturedWorldLaser] only when the frame was actually recorded into the Fusion session;
     * pass [liveWorldLaser] for live aiming feedback even while paused.
     */
    fun pushFrame(
        capturedWorldLaser: FloatArray?,
        liveWorldLaser: FloatArray?,
        vioPose: RigidPose?,
        isKeyframe: Boolean,
    ) {
        if (capturedWorldLaser != null) totalCapturedPointsAtomic.addAndGet(capturedWorldLaser.size / 3)
        if (isKeyframe && vioPose != null) totalKeyframesAtomic.incrementAndGet()
        // Keep the newest live pose/laser updates if GL is momentarily paused, never dropping captured batches.
        if (capturedWorldLaser == null && !isKeyframe) {
            while (queue.size >= 4) {
                val head = queue.peek() ?: break
                if (head.capturedLaser != null || head.isKeyframe) break
                queue.poll()
            }
        }
        queue.add(PendingBatch(capturedWorldLaser, liveWorldLaser, vioPose, isKeyframe))
        if (viewMode == ViewMode.AR_OVERLAY) {
            val nowNs = System.nanoTime()
            // Throttle AR_OVERLAY GPU redraws to targetArFps (25-30 Hz) even during 60 Hz recording;
            // every captured point chunk remains queued and is drained/uploaded 100% on the next tick.
            if (!arTickerPosted ||
                FusionArThrottle.shouldTriggerTick(nowNs, lastPushTickNs, targetArFps)
            ) {
                lastPushTickNs = nowNs
                lastArTickNs = nowNs
                requestRender()
            }
        } else {
            val nowNs = System.nanoTime()
            if (FusionArThrottle.shouldTriggerTick(nowNs, lastPushTickNs, targetOrbitFps)) {
                lastPushTickNs = nowNs
                requestRender()
            }
        }
    }

    fun clearPreview() {
        queue.clear()
        totalCapturedPointsAtomic.set(0)
        coarseVoxelCountAtomic.set(0)
        totalKeyframesAtomic.set(0)
        queueEvent {
            renderer.clear()
            requestRender()
        }
    }

    // --- interactive orbit / pinch zoom / pan / double-tap reset (disabled in AR_OVERLAY for touch pass-through) ---
    private val taps = GestureDetector(context, object : GestureDetector.SimpleOnGestureListener() {
        override fun onDoubleTap(e: MotionEvent): Boolean {
            queueEvent { renderer.resetCamera() }
            requestRender()
            return true
        }
    })
    private var lastX = 0f
    private var lastY = 0f
    private var orbiting = false
    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var lastSpan = 0f
    private var lastFocusX = 0f
    private var lastFocusY = 0f

    private fun span(e: MotionEvent): Float {
        if (e.pointerCount < 2) return 0f
        val dx = e.getX(0) - e.getX(1)
        val dy = e.getY(0) - e.getY(1)
        return sqrt(dx * dx + dy * dy)
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        // In AR Scan Overlay mode (or while minimap is suspended during laser capture), pass all touches straight through.
        if (viewMode == ViewMode.AR_OVERLAY || minimapSuspended) return false
        parent?.requestDisallowInterceptTouchEvent(true)
        taps.onTouchEvent(e)
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                activePointerId = e.getPointerId(0)
                lastX = e.x; lastY = e.y; orbiting = true
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                orbiting = false
                lastSpan = span(e)
                lastFocusX = (e.getX(0) + e.getX(1)) / 2f
                lastFocusY = (e.getY(0) + e.getY(1)) / 2f
            }
            MotionEvent.ACTION_MOVE -> {
                if (e.pointerCount >= 2) {
                    val sp = span(e)
                    val fx = (e.getX(0) + e.getX(1)) / 2f
                    val fy = (e.getY(0) + e.getY(1)) / 2f
                    if (lastSpan > 0f && sp > 0f) {
                        val factor = sp / lastSpan
                        val dx = (fx - lastFocusX) / width.coerceAtLeast(1)
                        val dy = (fy - lastFocusY) / height.coerceAtLeast(1)
                        queueEvent {
                            renderer.zoom(factor)
                            renderer.pan(dx, dy)
                        }
                        requestRender()
                    }
                    lastSpan = sp; lastFocusX = fx; lastFocusY = fy
                } else if (orbiting) {
                    val idx = e.findPointerIndex(activePointerId).takeIf { it >= 0 } ?: 0
                    val px = e.getX(idx)
                    val py = e.getY(idx)
                    val dx = (px - lastX) / width.coerceAtLeast(1)
                    val dy = (py - lastY) / height.coerceAtLeast(1)
                    lastX = px; lastY = py
                    queueEvent { renderer.orbit(dx, dy) }
                    requestRender()
                }
            }
            MotionEvent.ACTION_POINTER_UP -> {
                val upIdx = e.actionIndex
                val remaining = e.pointerCount - 1
                if (remaining >= 2) {
                    var i0 = -1
                    var i1 = -1
                    for (i in 0 until e.pointerCount) {
                        if (i == upIdx) continue
                        if (i0 < 0) i0 = i else { i1 = i; break }
                    }
                    if (i0 >= 0 && i1 >= 0) {
                        val dx = e.getX(i0) - e.getX(i1)
                        val dy = e.getY(i0) - e.getY(i1)
                        lastSpan = sqrt(dx * dx + dy * dy)
                        lastFocusX = (e.getX(i0) + e.getX(i1)) / 2f
                        lastFocusY = (e.getY(i0) + e.getY(i1)) / 2f
                    }
                    orbiting = false
                } else {
                    lastSpan = 0f
                    val remIdx = if (upIdx == 0) 1 else 0
                    if (remIdx < e.pointerCount) {
                        activePointerId = e.getPointerId(remIdx)
                        lastX = e.getX(remIdx)
                        lastY = e.getY(remIdx)
                        orbiting = true
                    } else {
                        orbiting = false
                        activePointerId = MotionEvent.INVALID_POINTER_ID
                    }
                }
            }
            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                orbiting = false; lastSpan = 0f; activePointerId = MotionEvent.INVALID_POINTER_ID
            }
        }
        return true
    }

    private inner class RenderThread(private val surfaceTexture: SurfaceTexture) : Thread("es-fusion-gl") {
        @Volatile private var exiting = false
        private var eglDisplay: EGLDisplay = EGL14.EGL_NO_DISPLAY
        private var eglContext: EGLContext = EGL14.EGL_NO_CONTEXT
        private var eglSurface: EGLSurface = EGL14.EGL_NO_SURFACE

        fun requestExitAndWait() {
            synchronized(renderLock) {
                exiting = true
                renderLock.notifyAll()
            }
            try {
                join(500)
            } catch (_: InterruptedException) {
                currentThread().interrupt()
            }
        }

        override fun run() {
            // Offload 30 Hz GLES3 VBO sub-uploads, uniform updates, and eglSwapBuffers onto LITTLE
            // so foreground top-app GL command submission never wakes hot BIG cores.
            runCatching {
                if (NativeLib.hasSuperVins) {
                    NativeLib.nativePinCurrentThreadToLittle("es-fusion-gl", -2)
                }
            }
            if (!initEgl()) {
                Log.e(TAG, "EGL14 init failed for FusionPreviewView")
                return
            }
            try {
                renderer.onSurfaceCreated()
                var curW = 1
                var curH = 1
                while (true) {
                    var doDraw = false
                    var doResize = false
                    var event: Runnable? = null
                    synchronized(renderLock) {
                        while (!exiting) {
                            if (eventQueue.isNotEmpty()) {
                                event = eventQueue.removeFirst()
                                break
                            }
                            if (!paused && (renderRequested || sizeChanged)) {
                                if (sizeChanged) {
                                    curW = surfaceW
                                    curH = surfaceH
                                    sizeChanged = false
                                    doResize = true
                                }
                                renderRequested = false
                                doDraw = true
                                break
                            }
                            try {
                                renderLock.wait()
                            } catch (_: InterruptedException) {
                                exiting = true
                            }
                        }
                        if (exiting) break
                    }

                    if (event != null) {
                        event!!.run()
                        continue
                    }

                    if (doResize) {
                        renderer.onSurfaceChanged(curW, curH)
                    }
                    if (doDraw) {
                        val swapped = renderer.onDrawFrame()
                        if (swapped && !EGL14.eglSwapBuffers(eglDisplay, eglSurface)) {
                            val err = EGL14.eglGetError()
                            if (err == EGL14.EGL_CONTEXT_LOST) {
                                Log.w(TAG, "EGL context lost — reinitializing")
                                releaseEgl()
                                if (!initEgl()) break
                                renderer.onSurfaceCreated()
                                renderer.onSurfaceChanged(curW, curH)
                            }
                        }
                    }
                }
            } catch (t: Throwable) {
                Log.e(TAG, "RenderThread crashed", t)
            } finally {
                runCatching { renderer.onSurfaceDestroyed() }
                releaseEgl()
            }
        }

        private fun initEgl(): Boolean {
            eglDisplay = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            if (eglDisplay == EGL14.EGL_NO_DISPLAY) return false
            val version = IntArray(2)
            if (!EGL14.eglInitialize(eglDisplay, version, 0, version, 1)) return false
            val attribList = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_DEPTH_SIZE, 16,
                EGL14.EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                EGL14.EGL_SURFACE_TYPE, EGL14.EGL_WINDOW_BIT,
                EGL14.EGL_NONE,
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfig = IntArray(1)
            if (!EGL14.eglChooseConfig(eglDisplay, attribList, 0, configs, 0, 1, numConfig, 0) ||
                numConfig[0] <= 0 || configs[0] == null
            ) {
                // Fallback to ES2 renderable bit if ES3 bit isn't explicitly advertised.
                attribList[11] = EGL14.EGL_OPENGL_ES2_BIT
                if (!EGL14.eglChooseConfig(eglDisplay, attribList, 0, configs, 0, 1, numConfig, 0) ||
                    numConfig[0] <= 0 || configs[0] == null
                ) {
                    return false
                }
            }
            val cfg = configs[0]!!
            val ctxAttribs = intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 3, EGL14.EGL_NONE)
            eglContext = EGL14.eglCreateContext(eglDisplay, cfg, EGL14.EGL_NO_CONTEXT, ctxAttribs, 0)
            if (eglContext == EGL14.EGL_NO_CONTEXT) return false
            eglSurface = EGL14.eglCreateWindowSurface(
                eglDisplay, cfg, surfaceTexture, intArrayOf(EGL14.EGL_NONE), 0,
            )
            if (eglSurface == EGL14.EGL_NO_SURFACE) return false
            return EGL14.eglMakeCurrent(eglDisplay, eglSurface, eglSurface, eglContext)
        }

        private fun releaseEgl() {
            if (eglDisplay != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(
                    eglDisplay, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT,
                )
                if (eglSurface != EGL14.EGL_NO_SURFACE) {
                    EGL14.eglDestroySurface(eglDisplay, eglSurface)
                    eglSurface = EGL14.EGL_NO_SURFACE
                }
                if (eglContext != EGL14.EGL_NO_CONTEXT) {
                    EGL14.eglDestroyContext(eglDisplay, eglContext)
                    eglContext = EGL14.EGL_NO_CONTEXT
                }
                EGL14.eglTerminate(eglDisplay)
                eglDisplay = EGL14.EGL_NO_DISPLAY
            }
        }
    }

    private class PreviewRenderer(
        private val queue: ConcurrentLinkedQueue<PendingBatch>,
        private val displayDensity: Float,
        private val getViewMode: () -> ViewMode,
        private val isMinimapSuspended: () -> Boolean,
        private val getSensorOrientation: () -> Int,
        private val getArPose: (DoubleArray, DoubleArray, IntArray) -> RigidPose?,
        private val getArCalibration: (DoubleArray, DoubleArray, IntArray) -> Boolean,
        private val onCoarseVoxelCountChanged: (Int) -> Unit,
    ) {
        private var cloudProg = 0
        private var arCloudProg = 0
        private var solidProg = 0
        private var cloudVbo = 0
        private var liveVbo = 0
        private var kfVbo = 0
        private var frustumVbo = 0
        private var gridVbo = 0
        private var axesVbo = 0

        // Cached uniform & attribute locations for zero-overhead 60 Hz AR draws.
        private var arLocRcw = -1
        private var arLocTcw = -1
        private var arLocK = -1
        private var arLocDist4 = -1
        private var arLocK3 = -1
        private var arLocFrameSize = -1
        private var arLocRotMode = -1
        private var arLocScreenScale = -1
        private var arLocScreenOff = -1
        private var arLocZMin = -1
        private var arLocZSpan = -1
        private var arLocPtScale = -1
        private var arLocPtMin = -1
        private var arLocPtMax = -1
        private var arLocAlpha = -1
        private var arLocTintMode = -1
        private var arLocPos = -1

        private val stats = FusionPreviewStats()
        private val coarseCloud = CoarseVoxelCloud(
            voxelSizeM = CoarseVoxelCloud.DEFAULT_VOXEL_SIZE_M,
            maxVoxels = MAX_CLOUD_PTS,
        )
        private var cloudCount = 0
        private var cloudGpuCap = MAX_CLOUD_PTS
        private var liveCount = 0
        private var kfCount = 0
        private var hasFrustum = false
        private var frustumDirty = false
        private val kfCpu = FloatArray(MAX_KF_PTS * 3)
        private var lastPoseCpu: RigidPose? = null
        private var lastLiveCpu: FloatArray? = null
        private val gridLines = FloatArray(256 * 3)
        private val axesLines = FloatArray(6 * 3) // +X, +Y, +Z segments
        private var gridVertCount = 0
        private var lastGridKeyX = Int.MIN_VALUE
        private var lastGridKeyY = Int.MIN_VALUE
        private var lastGridKeyZ = Int.MIN_VALUE
        private var lastGridStep = -1f

        private var viewW = 1
        private var viewH = 1
        var fullscreenMode = false

        // Camera orbit state around object centroid.
        private var userMoved = false
        private var centreX = 0f; private var centreY = 0f; private var centreZ = 0f
        private var radius = 0.35f
        private var yaw = 0.55f
        private var pitch = 0.45f
        private var dist = 0.9f
        // World-space pan offset so orbiting after panning never swings the target in a circle.
        private var panWx = 0f
        private var panWy = 0f
        private var panWz = 0f

        private val proj = FloatArray(16)
        private val view = FloatArray(16)
        private val mvp = FloatArray(16)

        // Reusable scratch buffers for 60 Hz AR pose query (zero GC allocations per frame).
        private val arK4 = DoubleArray(4)
        private val arDist5 = DoubleArray(5)
        private val arWH2 = IntArray(2)
        private val arScreenFit4 = FloatArray(4)
        private val arRcwColMajor = FloatArray(9)

        // AR redraw deduplication state (skips idle transparent clears and identical-pose 524k draws).
        private var cloudVersion = 0L
        private var liveVersion = 0L
        private var arClearedEmpty = false
        private var hasLastArDraw = false
        private val lastArR = DoubleArray(9)
        private val lastArT = DoubleArray(3)
        private var lastArFx = Double.NaN
        private var lastArCloudVer = -1L
        private var lastArLiveVer = -1L
        private var lastArCloudCnt = -1
        private var lastArLiveCnt = -1
        private var lastArRotMode = -1
        private var lastArW = -1
        private var lastArH = -1

        fun invalidateArCache() {
            arClearedEmpty = false
            hasLastArDraw = false
        }

        // Small reusable 24 KB direct staging buffer & CPU scratch array (zero per-frame allocs).
        private val stageFloats = 6144
        private val stageBuf = ByteBuffer.allocateDirect(stageFloats * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
        private val newVoxelStage = FloatArray(stageFloats)
        private val frustumLines = FloatArray(18 * 3) // 8 pyramid edges + 1 forward aiming ray = 18 vertices

        fun onSurfaceCreated() {
            GLES30.glEnable(GLES30.GL_DEPTH_TEST)
            GLES30.glDepthFunc(GLES30.GL_LESS)
            GLES30.glEnable(GLES30.GL_BLEND)
            // Premultiplied alpha SRC_OVER matching Android TextureView's compositor.
            GLES30.glBlendFunc(GLES30.GL_ONE, GLES30.GL_ONE_MINUS_SRC_ALPHA)

            cloudProg = link(CLOUD_VS, CLOUD_FS, "cloud")
            arCloudProg = link(AR_CLOUD_VS, AR_CLOUD_FS, "arCloud")
            solidProg = link(SOLID_VS, SOLID_FS, "solid")

            arLocRcw = GLES30.glGetUniformLocation(arCloudProg, "uRcw")
            arLocTcw = GLES30.glGetUniformLocation(arCloudProg, "uTcw")
            arLocK = GLES30.glGetUniformLocation(arCloudProg, "uK")
            arLocDist4 = GLES30.glGetUniformLocation(arCloudProg, "uDist4")
            arLocK3 = GLES30.glGetUniformLocation(arCloudProg, "uK3")
            arLocFrameSize = GLES30.glGetUniformLocation(arCloudProg, "uFrameSize")
            arLocRotMode = GLES30.glGetUniformLocation(arCloudProg, "uRotMode")
            arLocScreenScale = GLES30.glGetUniformLocation(arCloudProg, "uScreenScale")
            arLocScreenOff = GLES30.glGetUniformLocation(arCloudProg, "uScreenOff")
            arLocZMin = GLES30.glGetUniformLocation(arCloudProg, "uZMin")
            arLocZSpan = GLES30.glGetUniformLocation(arCloudProg, "uZSpan")
            arLocPtScale = GLES30.glGetUniformLocation(arCloudProg, "uPtScale")
            arLocPtMin = GLES30.glGetUniformLocation(arCloudProg, "uPtMin")
            arLocPtMax = GLES30.glGetUniformLocation(arCloudProg, "uPtMax")
            arLocAlpha = GLES30.glGetUniformLocation(arCloudProg, "uAlpha")
            arLocTintMode = GLES30.glGetUniformLocation(arCloudProg, "uTintMode")
            arLocPos = GLES30.glGetAttribLocation(arCloudProg, "aPos")

            val ids = IntArray(6)
            GLES30.glGenBuffers(6, ids, 0)
            cloudVbo = ids[0]; liveVbo = ids[1]; kfVbo = ids[2]; frustumVbo = ids[3]
            gridVbo = ids[4]; axesVbo = ids[5]

            lastGridStep = -1f

            // Pre-allocate GPU-resident VBOs (1.5 MB for 131k coarse 3.5 mm voxels, 96 KB for 8k keyframes).
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, cloudVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, cloudGpuCap * 12, null, GLES30.GL_DYNAMIC_DRAW)
            // Restore CPU-mirrored coarse 3.5 mm voxel cloud so EGL recreate or AR OFF->ON never wipes lines.
            cloudCount = coarseCloud.count
            if (cloudCount > 0) {
                var off = 0
                val maxChunk = stageFloats / 3
                while (off < cloudCount) {
                    val batch = min(cloudCount - off, maxChunk)
                    stageBuf.clear()
                    stageBuf.put(coarseCloud.pointsXyz, off * 3, batch * 3)
                    stageBuf.flip()
                    GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, off * 12, batch * 12, stageBuf)
                    off += batch
                }
            }
            onCoarseVoxelCountChanged(cloudCount)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, kfVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, MAX_KF_PTS * 12, null, GLES30.GL_DYNAMIC_DRAW)
            if (kfCount > 0) {
                var off = 0
                while (off < kfCount) {
                    val batch = min(kfCount - off, stageFloats / 3)
                    stageBuf.clear()
                    stageBuf.put(kfCpu, off * 3, batch * 3)
                    stageBuf.flip()
                    GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, off * 12, batch * 12, stageBuf)
                    off += batch
                }
            }
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            lastPoseCpu?.let { if (!isMinimapSuspended() && getViewMode() != ViewMode.AR_OVERLAY) uploadFrustum(it) }
            lastLiveCpu?.let { if (!isMinimapSuspended() || cloudCount == 0) uploadLiveLaser(it) }
            invalidateArCache()
        }

        fun onSurfaceDestroyed() {
            val vbos = intArrayOf(cloudVbo, liveVbo, kfVbo, frustumVbo, gridVbo, axesVbo)
            GLES30.glDeleteBuffers(vbos.size, vbos, 0)
            if (cloudProg != 0) GLES30.glDeleteProgram(cloudProg)
            if (arCloudProg != 0) GLES30.glDeleteProgram(arCloudProg)
            if (solidProg != 0) GLES30.glDeleteProgram(solidProg)
            cloudVbo = 0; liveVbo = 0; kfVbo = 0; frustumVbo = 0; gridVbo = 0; axesVbo = 0
            cloudProg = 0; arCloudProg = 0; solidProg = 0
        }

        fun onSurfaceChanged(width: Int, height: Int) {
            viewW = max(1, width); viewH = max(1, height)
            GLES30.glViewport(0, 0, viewW, viewH)
            invalidateArCache()
        }

        fun clear() {
            stats.reset()
            coarseCloud.reset()
            cloudCount = 0
            onCoarseVoxelCountChanged(0)
            liveCount = 0
            kfCount = 0
            hasFrustum = false
            frustumDirty = false
            lastPoseCpu = null
            lastLiveCpu = null
            lastGridStep = -1f
            cloudVersion++
            liveVersion++
            invalidateArCache()
            resetCamera()
        }

        fun resetCamera() {
            userMoved = false
            yaw = 0.55f
            pitch = 0.45f
            panWx = 0f
            panWy = 0f
            panWz = 0f
            val f = stats.computeFraming()
            centreX = f[0]; centreY = f[1]; centreZ = f[2]; radius = f[3]
            dist = radius * 2.5f
        }

        fun orbit(dx: Float, dy: Float) {
            userMoved = true
            yaw -= dx * 3.4f
            pitch = (pitch + dy * 2.8f).coerceIn(-1.48f, 1.48f)
        }

        fun zoom(factor: Float) {
            userMoved = true
            dist = (dist / factor).coerceIn(radius * 0.25f, radius * 12f)
        }

        fun pan(dx: Float, dy: Float) {
            userMoved = true
            val cp = cos(pitch); val sp = sin(pitch)
            val cy = cos(yaw); val sy = sin(yaw)
            // Current screen right & up axes in world coordinates (Z-up)
            val rx = cy; val ry = sy; val rz = 0f
            val ux = -sp * sy; val uy = sp * cy; val uz = cp
            val stepX = -dx * dist * 0.9f
            val stepY = dy * dist * 0.9f
            panWx += rx * stepX + ux * stepY
            panWy += ry * stepX + uy * stepY
            panWz += rz * stepX + uz * stepY
        }

        private fun uploadLiveLaser(live: FloatArray) {
            lastLiveCpu = live
            val n = min(live.size / 3, stageFloats / 3)
            liveCount = n
            if (n > 0 && liveVbo != 0) {
                stageBuf.clear()
                stageBuf.put(live, 0, n * 3)
                stageBuf.flip()
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, liveVbo)
                GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, n * 12, stageBuf, GLES30.GL_DYNAMIC_DRAW)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
        }

        private fun uploadFrustum(pose: RigidPose) {
            lastPoseCpu = pose
            if (frustumVbo == 0) return
            buildFrustumLines(pose, (radius * 0.18f).coerceIn(0.032f, 0.11f))
            stageBuf.clear()
            stageBuf.put(frustumLines)
            stageBuf.flip()
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, frustumVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, frustumLines.size * 4, stageBuf, GLES30.GL_DYNAMIC_DRAW)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            hasFrustum = true
        }

        private fun updateFloorGridAndAxes() {
            if (gridVbo == 0 || axesVbo == 0) return
            val step = when {
                radius < 0.30f -> 0.05f
                radius < 0.70f -> 0.10f
                radius < 1.50f -> 0.20f
                else -> 0.50f
            }
            val gx = kotlin.math.floor((centreX / step).toDouble()).toInt()
            val gy = kotlin.math.floor((centreY / step).toDouble()).toInt()
            val fz = stats.floorZ()
            val gz = kotlin.math.round(fz * 100f).toInt()
            if (gx == lastGridKeyX && gy == lastGridKeyY && gz == lastGridKeyZ && step == lastGridStep) return
            lastGridKeyX = gx; lastGridKeyY = gy; lastGridKeyZ = gz; lastGridStep = step

            val cx0 = gx * step
            val cy0 = gy * step
            val halfN = 6
            val span = halfN * step
            var o = 0
            for (i in -halfN..halfN) {
                val x = cx0 + i * step
                gridLines[o++] = x; gridLines[o++] = cy0 - span; gridLines[o++] = fz
                gridLines[o++] = x; gridLines[o++] = cy0 + span; gridLines[o++] = fz
                val y = cy0 + i * step
                gridLines[o++] = cx0 - span; gridLines[o++] = y; gridLines[o++] = fz
                gridLines[o++] = cx0 + span; gridLines[o++] = y; gridLines[o++] = fz
            }
            gridVertCount = o / 3
            stageBuf.clear()
            stageBuf.put(gridLines, 0, o)
            stageBuf.flip()
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, gridVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, o * 4, stageBuf, GLES30.GL_DYNAMIC_DRAW)

            val axisLen = step * 2.0f
            var ao = 0
            axesLines[ao++] = cx0; axesLines[ao++] = cy0; axesLines[ao++] = fz + 0.001f
            axesLines[ao++] = cx0 + axisLen; axesLines[ao++] = cy0; axesLines[ao++] = fz + 0.001f
            axesLines[ao++] = cx0; axesLines[ao++] = cy0; axesLines[ao++] = fz + 0.001f
            axesLines[ao++] = cx0; axesLines[ao++] = cy0 + axisLen; axesLines[ao++] = fz + 0.001f
            axesLines[ao++] = cx0; axesLines[ao++] = cy0; axesLines[ao++] = fz + 0.001f
            axesLines[ao++] = cx0; axesLines[ao++] = cy0; axesLines[ao++] = fz + 0.001f + axisLen
            stageBuf.clear()
            stageBuf.put(axesLines, 0, ao)
            stageBuf.flip()
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, axesVbo)
            GLES30.glBufferData(GLES30.GL_ARRAY_BUFFER, ao * 4, stageBuf, GLES30.GL_DYNAMIC_DRAW)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        }

        private fun drainQueue() {
            var latestLive: FloatArray? = null
            var latestPose: RigidPose? = null
            var anyAdded = false
            val noMinimap = isMinimapSuspended()
            val arMode = noMinimap || getViewMode() == ViewMode.AR_OVERLAY

            while (true) {
                val b = queue.poll() ?: break
                if (b.capturedLaser != null && b.capturedLaser.size >= 3) {
                    val added = uploadCoarseCloudChunk(b.capturedLaser)
                    if (added > 0) {
                        anyAdded = true
                        cloudVersion++
                    }
                }
                if (b.liveLaser != null) {
                    latestLive = b.liveLaser
                    liveVersion++
                }
                if (b.pose != null) {
                    latestPose = b.pose
                    if (!noMinimap) {
                        val pr = b.pose.r
                        val pt = b.pose.t
                        val cx = -(pr[0] * pt[0] + pr[3] * pt[1] + pr[6] * pt[2]).toFloat()
                        val cy = -(pr[1] * pt[0] + pr[4] * pt[1] + pr[7] * pt[2]).toFloat()
                        val cz = -(pr[2] * pt[0] + pr[5] * pt[1] + pr[8] * pt[2]).toFloat()
                        stats.recordCameraPosition(cx, cy, cz, b.isKeyframe)
                        if (b.isKeyframe && kfCount < MAX_KF_PTS) {
                            kfCpu[kfCount * 3] = cx
                            kfCpu[kfCount * 3 + 1] = cy
                            kfCpu[kfCount * 3 + 2] = cz
                            stageBuf.clear()
                            stageBuf.put(cx).put(cy).put(cz)
                            stageBuf.flip()
                            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, kfVbo)
                            GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, kfCount * 12, 12, stageBuf)
                            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
                            kfCount++
                            anyAdded = true
                        }
                    }
                }
            }

            if (anyAdded) {
                onCoarseVoxelCountChanged(cloudCount)
            }

            // In AR_OVERLAY, once coarse voxels exist, OverlayView already draws the live 2D stripe,
            // so skip redundant liveVbo uploads while scanning.
            if (latestLive != null && (!arMode || cloudCount == 0)) {
                uploadLiveLaser(latestLive)
            }

            if (!arMode && (anyAdded || (latestPose != null && cloudCount == 0)) && !userMoved) {
                val f = stats.computeFraming()
                val alpha = if (cloudCount < 400) 0.35f else 0.12f
                centreX += (f[0] - centreX) * alpha
                centreY += (f[1] - centreY) * alpha
                centreZ += (f[2] - centreZ) * alpha
                radius += (f[3] - radius) * alpha
                dist = radius * 2.55f
            }

            if (latestPose != null) {
                lastPoseCpu = latestPose
                if (!arMode) {
                    uploadFrustum(latestPose)
                    frustumDirty = false
                } else {
                    frustumDirty = true
                }
            }
        }

        private fun uploadCoarseCloudChunk(pts: FloatArray): Int {
            val totalPts = pts.size / 3
            if (totalPts <= 0 || cloudVbo == 0) return 0
            val maxChunkPts = stageFloats / 3
            var srcPt = 0
            var totalAdded = 0
            var bound = false
            while (srcPt < totalPts) {
                val chunkPts = min(totalPts - srcPt, maxChunkPts)
                val baseIdx = coarseCloud.count
                val added = coarseCloud.ingest(pts, srcPt * 3, (srcPt + chunkPts) * 3, newVoxelStage)
                if (added > 0) {
                    if (!bound) {
                        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, cloudVbo)
                        bound = true
                    }
                    stageBuf.clear()
                    stageBuf.put(newVoxelStage, 0, added * 3)
                    stageBuf.flip()
                    GLES30.glBufferSubData(GLES30.GL_ARRAY_BUFFER, baseIdx * 12, added * 12, stageBuf)
                    stats.recordLaserPoints(newVoxelStage, added * 3)
                    cloudCount = coarseCloud.count
                    totalAdded += added
                }
                srcPt += chunkPts
            }
            if (bound) {
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
            return totalAdded
        }

        private fun buildFrustumLines(pose: RigidPose, s: Float) {
            val r = pose.r
            val t = pose.t
            val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
            val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
            val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
            val tx = t[0]; val ty = t[1]; val tz = t[2]
            val cx = -(r0 * tx + r3 * ty + r6 * tz).toFloat()
            val cy = -(r1 * tx + r4 * ty + r7 * tz).toFloat()
            val cz = -(r2 * tx + r5 * ty + r8 * tz).toFloat()
            val w = s * 0.75
            val h = s * 0.56
            val d = s * 1.15
            fun c2wX(xc: Double, yc: Double, zc: Double): Float =
                (r0 * (xc - tx) + r3 * (yc - ty) + r6 * (zc - tz)).toFloat()
            fun c2wY(xc: Double, yc: Double, zc: Double): Float =
                (r1 * (xc - tx) + r4 * (yc - ty) + r7 * (zc - tz)).toFloat()
            fun c2wZ(xc: Double, yc: Double, zc: Double): Float =
                (r2 * (xc - tx) + r5 * (yc - ty) + r8 * (zc - tz)).toFloat()
            val tlX = c2wX(-w, -h, d); val tlY = c2wY(-w, -h, d); val tlZ = c2wZ(-w, -h, d)
            val trX = c2wX(w, -h, d); val trY = c2wY(w, -h, d); val trZ = c2wZ(w, -h, d)
            val brX = c2wX(w, h, d); val brY = c2wY(w, h, d); val brZ = c2wZ(w, h, d)
            val blX = c2wX(-w, h, d); val blY = c2wY(-w, h, d); val blZ = c2wZ(-w, h, d)
            val aimD = s * 4.2
            val aimX = c2wX(0.0, 0.0, aimD); val aimY = c2wY(0.0, 0.0, aimD); val aimZ = c2wZ(0.0, 0.0, aimD)
            var o = 0
            fun seg(ax: Float, ay: Float, az: Float, bx: Float, by: Float, bz: Float) {
                frustumLines[o++] = ax; frustumLines[o++] = ay; frustumLines[o++] = az
                frustumLines[o++] = bx; frustumLines[o++] = by; frustumLines[o++] = bz
            }
            seg(cx, cy, cz, tlX, tlY, tlZ)
            seg(cx, cy, cz, trX, trY, trZ)
            seg(cx, cy, cz, brX, brY, brZ)
            seg(cx, cy, cz, blX, blY, blZ)
            seg(tlX, tlY, tlZ, trX, trY, trZ)
            seg(trX, trY, trZ, brX, brY, brZ)
            seg(brX, brY, brZ, blX, blY, blZ)
            seg(blX, blY, blZ, tlX, tlY, tlZ)
            seg(cx, cy, cz, aimX, aimY, aimZ)
        }

        fun onDrawFrame(): Boolean {
            drainQueue()
            return if (isMinimapSuspended() || getViewMode() == ViewMode.AR_OVERLAY) {
                drawArOverlayFrame()
            } else {
                drawOrbitFrame()
                true
            }
        }

        private fun clearArTransparentOnce(): Boolean {
            if (arClearedEmpty) return false
            GLES30.glClearColor(0f, 0f, 0f, 0f)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            arClearedEmpty = true
            hasLastArDraw = false
            return true
        }

        private fun drawArOverlayFrame(): Boolean {
            if (arCloudProg == 0 || arLocPos < 0) return clearArTransparentOnce()
            if (cloudCount <= 0 && liveCount <= 0) return clearArTransparentOnce()

            // Query IMU-propagated Wide pose matched to live TextureView timestamp;
            // fall back cleanly to TagTracker/last pushFrame pose + latest K(D) snapshot.
            val pose: RigidPose = getArPose(arK4, arDist5, arWH2) ?: run {
                val p = lastPoseCpu ?: return clearArTransparentOnce()
                if (!getArCalibration(arK4, arDist5, arWH2)) return clearArTransparentOnce()
                p
            }
            val fw = arWH2[0]
            val fh = arWH2[1]
            if (fw <= 0 || fh <= 0 || arK4[0] <= 10.0) return clearArTransparentOnce()

            val rot = ((getSensorOrientation() % 360) + 360) % 360
            val rotMode = when (rot) {
                90 -> 1
                180 -> 2
                270 -> 3
                else -> 0
            }
            if (hasLastArDraw && !arClearedEmpty &&
                lastArCloudVer == cloudVersion &&
                lastArLiveVer == liveVersion &&
                lastArCloudCnt == cloudCount &&
                lastArLiveCnt == liveCount &&
                lastArRotMode == rotMode &&
                lastArW == viewW &&
                lastArH == viewH &&
                kotlin.math.abs(lastArFx - arK4[0]) < 1e-3 &&
                FusionArThrottle.isPoseUnchanged(lastArR, lastArT, pose)
            ) {
                return false
            }

            // 100% transparent clear so the real-world camera TextureView shines cleanly through.
            GLES30.glClearColor(0f, 0f, 0f, 0f)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)
            FusionArProjection.computeScreenFit(viewW, viewH, fw, fh, rot, arScreenFit4)

            // Pack row-major RigidPose.r into column-major GLSL mat3 (`uRcw * aPos`).
            val r = pose.r
            arRcwColMajor[0] = r[0].toFloat(); arRcwColMajor[1] = r[3].toFloat(); arRcwColMajor[2] = r[6].toFloat()
            arRcwColMajor[3] = r[1].toFloat(); arRcwColMajor[4] = r[4].toFloat(); arRcwColMajor[5] = r[7].toFloat()
            arRcwColMajor[6] = r[2].toFloat(); arRcwColMajor[7] = r[5].toFloat(); arRcwColMajor[8] = r[8].toFloat()

            GLES30.glUseProgram(arCloudProg)
            GLES30.glUniformMatrix3fv(arLocRcw, 1, false, arRcwColMajor, 0)
            GLES30.glUniform3f(arLocTcw, pose.t[0].toFloat(), pose.t[1].toFloat(), pose.t[2].toFloat())
            GLES30.glUniform4f(
                arLocK,
                arK4[0].toFloat(), arK4[1].toFloat(), arK4[2].toFloat(), arK4[3].toFloat(),
            )
            GLES30.glUniform4f(
                arLocDist4,
                arDist5[0].toFloat(), arDist5[1].toFloat(), arDist5[2].toFloat(), arDist5[3].toFloat(),
            )
            GLES30.glUniform1f(arLocK3, arDist5[4].toFloat())
            GLES30.glUniform2f(arLocFrameSize, fw.toFloat(), fh.toFloat())
            GLES30.glUniform1i(arLocRotMode, rotMode)
            GLES30.glUniform2f(arLocScreenScale, arScreenFit4[0], arScreenFit4[1])
            GLES30.glUniform2f(arLocScreenOff, arScreenFit4[2], arScreenFit4[3])

            val zLo = if (stats.minZ.isFinite()) stats.minZ else -0.2f
            val zHi = if (stats.maxZ.isFinite() && stats.maxZ > zLo + 0.01f) stats.maxZ else zLo + 0.2f
            GLES30.glUniform1f(arLocZMin, zLo)
            GLES30.glUniform1f(arLocZSpan, zHi - zLo)

            GLES30.glEnableVertexAttribArray(arLocPos)
            if (cloudCount > 0) {
                // Coarse 3.5 mm persistent AR scan voxels: light, clean broad coverage (~1.3-5.0 dp).
                GLES30.glUniform1f(arLocPtScale, 0.92f * displayDensity)
                GLES30.glUniform1f(arLocPtMin, max(2.8f, 1.25f * displayDensity))
                GLES30.glUniform1f(arLocPtMax, 5.0f * displayDensity)
                GLES30.glUniform1f(arLocAlpha, 0.72f)
                GLES30.glUniform1i(arLocTintMode, 0)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, cloudVbo)
                GLES30.glVertexAttribPointer(arLocPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glDrawArrays(GLES30.GL_POINTS, 0, cloudCount)
            } else if (liveCount > 0) {
                // Before recording starts, show the live 3D-triangulated beam softly locked in AR space.
                GLES30.glUniform1f(arLocPtScale, 0.72f * displayDensity)
                GLES30.glUniform1f(arLocPtMin, max(2.6f, 1.1f * displayDensity))
                GLES30.glUniform1f(arLocPtMax, 3.8f * displayDensity)
                GLES30.glUniform1f(arLocAlpha, 0.48f)
                GLES30.glUniform1i(arLocTintMode, 1)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, liveVbo)
                GLES30.glVertexAttribPointer(arLocPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glDrawArrays(GLES30.GL_POINTS, 0, liveCount)
            }
            GLES30.glDisableVertexAttribArray(arLocPos)
            GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)

            System.arraycopy(pose.r, 0, lastArR, 0, 9)
            System.arraycopy(pose.t, 0, lastArT, 0, 3)
            lastArFx = arK4[0]
            lastArCloudVer = cloudVersion
            lastArLiveVer = liveVersion
            lastArCloudCnt = cloudCount
            lastArLiveCnt = liveCount
            lastArRotMode = rotMode
            lastArW = viewW
            lastArH = viewH
            arClearedEmpty = false
            hasLastArDraw = true
            return true
        }

        private fun drawOrbitFrame() {
            if (frustumDirty) {
                lastPoseCpu?.let { uploadFrustum(it) }
                frustumDirty = false
            }
            val isFull = fullscreenMode || getViewMode() == ViewMode.FULL_ORBIT
            val bgAlpha = if (isFull) 0.90f else 0.44f
            GLES30.glClearColor(0.045f * bgAlpha, 0.06f * bgAlpha, 0.095f * bgAlpha, bgAlpha)
            GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

            val aspect = viewW.toFloat() / viewH.toFloat()
            val farClip = max(25f, dist + radius * 10f)
            Matrix.perspectiveM(proj, 0, 48f, aspect, 0.01f, farClip)
            val cp = cos(pitch); val sp = sin(pitch)
            val cy = cos(yaw); val sy = sin(yaw)
            // SuperVINS world has +Z roughly up (gravity aligned) -> orbit around Z-up!
            val dx = cp * sy
            val dy = -cp * cy
            val dz = sp
            val tx = centreX + panWx
            val ty = centreY + panWy
            val tz = centreZ + panWz
            val ex = tx + dx * dist
            val ey = ty + dy * dist
            val ez = tz + dz * dist
            Matrix.setLookAtM(view, 0, ex, ey, ez, tx, ty, tz, 0f, 0f, 1f)
            Matrix.multiplyMM(mvp, 0, proj, 0, view, 0)

            // 0. Reference floor grid + RGB world axes so motion and camera orientation read immediately.
            updateFloorGridAndAxes()
            if (gridVertCount > 0) {
                GLES30.glUseProgram(solidProg)
                GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uMvp"), 1, false, mvp, 0)
                val aPos = GLES30.glGetAttribLocation(solidProg, "aPos")
                GLES30.glEnableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, gridVbo)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.24f, 0.34f, 0.46f, 0.48f)
                GLES30.glLineWidth(1.0f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 0, gridVertCount)

                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, axesVbo)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glLineWidth(2.2f)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.96f, 0.34f, 0.34f, 0.90f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 0, 2)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.32f, 0.90f, 0.46f, 0.90f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 2, 2)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.38f, 0.62f, 1.0f, 0.90f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 4, 2)
                GLES30.glDisableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
            if (cloudCount <= 0 && kfCount <= 0 && !hasFrustum && liveCount <= 0) return

            // 1. Captured laser point cloud (height-colored cyan -> emerald -> gold).
            if (cloudCount > 0) {
                GLES30.glUseProgram(cloudProg)
                GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(cloudProg, "uMvp"), 1, false, mvp, 0)
                val zLo = if (stats.minZ.isFinite()) stats.minZ else -0.2f
                val zHi = if (stats.maxZ.isFinite() && stats.maxZ > zLo + 0.01f) stats.maxZ else zLo + 0.2f
                GLES30.glUniform1f(GLES30.glGetUniformLocation(cloudProg, "uZMin"), zLo)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(cloudProg, "uZSpan"), zHi - zLo)
                GLES30.glUniform1f(
                    GLES30.glGetUniformLocation(cloudProg, "uPtSize"),
                    if (isFull) 2.2f * displayDensity else 1.5f * displayDensity,
                )
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, cloudVbo)
                val aPos = GLES30.glGetAttribLocation(cloudProg, "aPos")
                GLES30.glEnableVertexAttribArray(aPos)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glDrawArrays(GLES30.GL_POINTS, 0, cloudCount)
                GLES30.glDisableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }

            // 2. Recorded keyframe trajectory & camera dots (sky blue).
            if (kfCount > 0) {
                GLES30.glUseProgram(solidProg)
                GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uMvp"), 1, false, mvp, 0)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, kfVbo)
                val aPos = GLES30.glGetAttribLocation(solidProg, "aPos")
                GLES30.glEnableVertexAttribArray(aPos)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                if (kfCount >= 2) {
                    GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.22f, 0.74f, 0.97f, 0.55f)
                    GLES30.glLineWidth(2.0f)
                    GLES30.glDrawArrays(GLES30.GL_LINE_STRIP, 0, kfCount)
                }
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.35f, 0.85f, 1.0f, 0.95f)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uPtSize"), if (isFull) 7.5f else 5.5f)
                GLES30.glDrawArrays(GLES30.GL_POINTS, 0, kfCount)
                GLES30.glDisableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }

            // 3. Live active camera frustum (warm gold wireframe + bright cyan aiming ray).
            if (hasFrustum) {
                GLES30.glUseProgram(solidProg)
                GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uMvp"), 1, false, mvp, 0)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, frustumVbo)
                val aPos = GLES30.glGetAttribLocation(solidProg, "aPos")
                GLES30.glEnableVertexAttribArray(aPos)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.98f, 0.80f, 0.08f, 0.95f)
                GLES30.glLineWidth(2.5f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 0, 16)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 0.25f, 0.95f, 1.0f, 0.95f)
                GLES30.glLineWidth(3.0f)
                GLES30.glDrawArrays(GLES30.GL_LINES, 16, 2)
                GLES30.glDisableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }

            // 4. Live active laser stripe on top (neon magenta).
            if (liveCount > 0) {
                GLES30.glUseProgram(solidProg)
                GLES30.glUniformMatrix4fv(GLES30.glGetUniformLocation(solidProg, "uMvp"), 1, false, mvp, 0)
                GLES30.glUniform4f(GLES30.glGetUniformLocation(solidProg, "uColor"), 1.0f, 0.18f, 0.58f, 1.0f)
                GLES30.glUniform1f(GLES30.glGetUniformLocation(solidProg, "uPtSize"), if (isFull) 7.5f else 5.5f)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, liveVbo)
                val aPos = GLES30.glGetAttribLocation(solidProg, "aPos")
                GLES30.glEnableVertexAttribArray(aPos)
                GLES30.glVertexAttribPointer(aPos, 3, GLES30.GL_FLOAT, false, 12, 0)
                GLES30.glDisable(GLES30.GL_DEPTH_TEST)
                GLES30.glDrawArrays(GLES30.GL_POINTS, 0, liveCount)
                GLES30.glEnable(GLES30.GL_DEPTH_TEST)
                GLES30.glDisableVertexAttribArray(aPos)
                GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
            }
        }

        private fun link(vs: String, fs: String, name: String): Int {
            val v = compile(GLES30.GL_VERTEX_SHADER, vs, "$name.vs")
            val f = compile(GLES30.GL_FRAGMENT_SHADER, fs, "$name.fs")
            val p = GLES30.glCreateProgram()
            GLES30.glAttachShader(p, v)
            GLES30.glAttachShader(p, f)
            GLES30.glLinkProgram(p)
            val status = IntArray(1)
            GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, status, 0)
            if (status[0] == 0) {
                Log.e(TAG, "Shader link failed ($name): ${GLES30.glGetProgramInfoLog(p)}")
            }
            GLES30.glDeleteShader(v)
            GLES30.glDeleteShader(f)
            return p
        }

        private fun compile(type: Int, src: String, name: String): Int {
            val s = GLES30.glCreateShader(type)
            GLES30.glShaderSource(s, src)
            GLES30.glCompileShader(s)
            val status = IntArray(1)
            GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, status, 0)
            if (status[0] == 0) {
                Log.e(TAG, "Shader compile failed ($name): ${GLES30.glGetShaderInfoLog(s)}")
            }
            return s
        }
    }

    companion object {
        private const val TAG = "FusionPreviewView"
        private const val EGL_OPENGL_ES3_BIT = 0x0040
        private const val MAX_CLOUD_PTS = CoarseVoxelCloud.MAX_COARSE_VOXELS
        private const val MAX_KF_PTS = 8_192

        private const val CLOUD_VS = """#version 300 es
            uniform mat4 uMvp;
            uniform float uZMin;
            uniform float uZSpan;
            uniform float uPtSize;
            in vec3 aPos;
            out float vHeight;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
                gl_PointSize = uPtSize;
                vHeight = clamp((aPos.z - uZMin) / max(uZSpan, 0.02), 0.0, 1.0);
            }
        """

        private const val CLOUD_FS = """#version 300 es
            precision mediump float;
            in float vHeight;
            out vec4 fragColor;
            void main() {
                vec2 p = gl_PointCoord - vec2(0.5);
                if (dot(p, p) > 0.25) discard;
                vec3 lo = vec3(0.08, 0.72, 0.88);
                vec3 mid = vec3(0.18, 0.90, 0.58);
                vec3 hi = vec3(0.98, 0.84, 0.28);
                vec3 col = vHeight < 0.5 ? mix(lo, mid, vHeight * 2.0) : mix(mid, hi, (vHeight - 0.5) * 2.0);
                float a = 0.95;
                fragColor = vec4(col * a, a);
            }
        """

        private const val AR_CLOUD_VS = """#version 300 es
            uniform mat3 uRcw;
            uniform vec3 uTcw;
            uniform vec4 uK;
            uniform vec4 uDist4;
            uniform float uK3;
            uniform vec2 uFrameSize;
            uniform int uRotMode;
            uniform vec2 uScreenScale;
            uniform vec2 uScreenOff;
            uniform float uZMin;
            uniform float uZSpan;
            uniform float uPtScale;
            uniform float uPtMin;
            uniform float uPtMax;
            in vec3 aPos;
            out float vHeight;
            void main() {
                vec3 pc = uRcw * aPos + uTcw;
                if (pc.z < 0.05 || pc.z > 4.0) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    gl_PointSize = 0.0;
                    vHeight = 0.0;
                    return;
                }
                float x = pc.x / pc.z;
                float y = pc.y / pc.z;
                float r2 = x * x + y * y;
                if (r2 > 4.0) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    gl_PointSize = 0.0;
                    vHeight = 0.0;
                    return;
                }
                float rad = 1.0 + r2 * (uDist4.x + r2 * (uDist4.y + r2 * uK3));
                float xd = x * rad + 2.0 * uDist4.z * x * y + uDist4.w * (r2 + 2.0 * x * x);
                float yd = y * rad + uDist4.z * (r2 + 2.0 * y * y) + 2.0 * uDist4.w * x * y;
                float su = (uK.x * xd + uK.z) / uFrameSize.x;
                float sv = (uK.y * yd + uK.w) / uFrameSize.y;
                if (su < -0.05 || su > 1.05 || sv < -0.05 || sv > 1.05) {
                    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
                    gl_PointSize = 0.0;
                    vHeight = 0.0;
                    return;
                }
                float rx = su;
                float ry = sv;
                if (uRotMode == 1) {
                    rx = 1.0 - sv;
                    ry = su;
                } else if (uRotMode == 2) {
                    rx = 1.0 - su;
                    ry = 1.0 - sv;
                } else if (uRotMode == 3) {
                    rx = sv;
                    ry = 1.0 - su;
                }
                vec2 scr = uScreenOff + vec2(rx, ry) * uScreenScale;
                float ndcX = scr.x * 2.0 - 1.0;
                float ndcY = 1.0 - scr.y * 2.0;
                float depth01 = clamp((4.0 / 3.95) * (1.0 - 0.05 / pc.z), 0.0, 1.0);
                gl_Position = vec4(ndcX, ndcY, depth01 * 2.0 - 1.0, 1.0);
                gl_PointSize = clamp(uPtScale / max(pc.z, 0.12), uPtMin, uPtMax);
                vHeight = clamp((aPos.z - uZMin) / max(uZSpan, 0.02), 0.0, 1.0);
            }
        """

        private const val AR_CLOUD_FS = """#version 300 es
            precision mediump float;
            uniform float uAlpha;
            uniform int uTintMode;
            in float vHeight;
            out vec4 fragColor;
            void main() {
                vec2 p = gl_PointCoord - vec2(0.5);
                float r2 = dot(p, p);
                if (r2 > 0.25) discard;
                float edge = 1.0 - smoothstep(0.16, 0.25, r2);
                vec3 col;
                if (uTintMode == 1) {
                    col = vec3(0.22, 0.95, 0.78);
                } else {
                    vec3 lo = vec3(0.10, 0.80, 0.98);
                    vec3 mid = vec3(0.22, 0.96, 0.64);
                    vec3 hi = vec3(1.00, 0.86, 0.30);
                    col = vHeight < 0.5 ? mix(lo, mid, vHeight * 2.0) : mix(mid, hi, (vHeight - 0.5) * 2.0);
                }
                float a = uAlpha * edge;
                fragColor = vec4(col * a, a);
            }
        """

        private const val SOLID_VS = """#version 300 es
            uniform mat4 uMvp;
            uniform float uPtSize;
            in vec3 aPos;
            void main() {
                gl_Position = uMvp * vec4(aPos, 1.0);
                gl_PointSize = uPtSize;
            }
        """

        private const val SOLID_FS = """#version 300 es
            precision mediump float;
            uniform vec4 uColor;
            out vec4 fragColor;
            void main() {
                fragColor = vec4(uColor.rgb * uColor.a, uColor.a);
            }
        """
    }
}
