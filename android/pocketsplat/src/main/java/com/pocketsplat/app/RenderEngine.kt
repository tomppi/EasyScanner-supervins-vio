package com.pocketsplat.app

import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Choreographer
import android.view.Surface
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantReadWriteLock
import kotlin.math.abs
import kotlin.math.sqrt
import kotlin.math.tan

/**
 * Owns the render thread. All SplatEngine calls are funneled onto one HandlerThread, and frames
 * are paced by that thread's Choreographer (vsync), at most at the native target rate (60 fps:
 * on a 120 Hz panel every other vsync is skipped). Frames are drawn on demand: a camera change,
 * a new surface, a scene or a resume requests a short burst of frames, and an idle viewer
 * presents nothing (the last image stays on screen). The activity pauses/resumes the loop; the
 * SurfaceView hands surfaces in ([setSurface] with null blocks until the native side released
 * the surface, as surfaceDestroyed requires).
 */
class RenderEngine {
    private val thread = HandlerThread("SplatRender").apply { start() }
    private val handler = Handler(thread.looper)
    private val mainHandler = Handler(Looper.getMainLooper())
    private val loaderExecutor = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "SplatLoader").apply { isDaemon = true }
    }

    // Guards native handle teardown against concurrent lock-free getStatsSnapshot() reads from any thread.
    private val handleLock = ReentrantReadWriteLock()

    // Render-thread state (handle is also read under handleLock.readLock() by getStatsSnapshot()).
    @Volatile
    private var handle = 0L
    private var surfaceReady = false
    private var rendering = false
    private var frameScheduled = false
    private var pendingFrames = 0 // frames still owed to the last change (on-demand rendering)
    private var lastFrameNanos = 0L // vsync time of the last interactive frame
    private var adaptiveQualityEnabled = true
    private var lastReportedRenderScale = DEFAULT_RENDER_SCALE

    // Off-thread scene loading & cancellation state (guarded by loadStateLock).
    private data class LoadRequest(
        val path: String,
        val zUp: Boolean,
        val onDone: (FloatArray?) -> Unit,
    )

    private class CancelToken {
        @Volatile
        var cancelled: Boolean = false
            private set
        private var ptr: Long = SplatEngine.nativeCreateCancelToken()

        fun rawPtr(): Long = ptr

        @Synchronized
        fun cancel() {
            cancelled = true
            if (ptr != 0L) SplatEngine.nativeCancel(ptr)
        }

        @Synchronized
        fun destroy() {
            if (ptr != 0L) {
                SplatEngine.nativeDestroyCancelToken(ptr)
                ptr = 0L
            }
        }
    }

    private val loadStateLock = Any()
    private var activeLoadToken: CancelToken? = null
    private var activeLoadRequest: LoadRequest? = null
    private var interruptedLoad: LoadRequest? = null
    private val loadGeneration = AtomicLong(0L)
    private val destroyed = AtomicBoolean(false)

    /** Point-cloud metadata reported by the native Track A loader for SplatPlyCropper alignment. */
    data class PointCloudInfo(
        val isPointCloud: Boolean,
        val srcCx: Float,
        val srcCy: Float,
        val srcCz: Float,
        val swapFlipYz: Boolean,
        val pointRadiusM: Float,
    )

    @Volatile
    private var lastPointCloudInfo: PointCloudInfo? = null

    fun getPointCloudInfo(): PointCloudInfo? = lastPointCloudInfo

    // Benchmark state (render thread). While active, frames free-run (handler.post instead of
    // Choreographer) - the native side switched the swapchain off vsync, so the GPU paces the loop.
    private var benchActive = false
    private var benchEndAt = 0L
    private var benchDone: ((String?) -> Unit)? = null

    // Trackball camera (render-thread state): the eye orbits [pivot] at [distance] along the
    // camera's +z; [orientation] is camera-to-world (w, x, y, z), renormalized after every change.
    // A drag turns it about the camera's own up and right axes (no fixed axis, no limits).
    private var pivot = floatArrayOf(0f, 0f, 0f)
    private var orientation = Quat.identity()
    private var distance = 5.0f
    private var sceneDiag = 1.0f
    // Across the view's long side (vertical in portrait): turning the phone keeps the scale.
    private val fovRad = Math.toRadians(60.0).toFloat()
    // Level orbit (HUD toggle): horizontal drags turn about the scene's up axis instead of the
    // camera's, so circling keeps the horizon; vertical drags still tilt about the camera's right.
    @Volatile
    var isLevelOrbit: Boolean = false
        private set
    private var sceneUp = floatArrayOf(0f, 1f, 0f)
    private var homePivot = floatArrayOf(0f, 0f, 0f)
    private var homeOrientation = Quat.identity()
    private var homeDistance = 5.0f

    // Double-tap pivot: a pick in flight, then a short turn of the camera toward the point hit.
    private var pickPending = false
    private var pivotAnimation: PivotAnimation? = null

    /** Snapshot of the current RUB-world camera pose for screen-space overlays (e.g., 3D crop box). */
    data class CameraState(
        val eye: FloatArray,
        val orientation: FloatArray,
        val pivot: FloatArray,
        val distance: Float,
        val fovRad: Float,
    )

    @Volatile
    var currentCameraState: CameraState? = null
        private set

    @Volatile
    var onCameraChanged: ((CameraState) -> Unit)? = null

    @Volatile
    var onRenderScaleChanged: ((Float) -> Unit)? = null

    @Volatile
    private var cameraCallbackEnabled: Boolean = false

    private val cameraNotifyPending = AtomicBoolean(false)

    /** Enables/disables per-frame CameraState snapshot allocations and main-thread notifications. */
    fun setCameraCallbackEnabled(enabled: Boolean) {
        cameraCallbackEnabled = enabled
        if (enabled) {
            handler.post {
                val snap = CameraState(
                    eye = eye(),
                    orientation = orientation.copyOf(),
                    pivot = pivot.copyOf(),
                    distance = distance,
                    fovRad = fovRad,
                )
                currentCameraState = snap
                if (onCameraChanged != null && cameraNotifyPending.compareAndSet(false, true)) {
                    mainHandler.post {
                        cameraNotifyPending.set(false)
                        val latest = currentCameraState
                        if (latest != null && cameraCallbackEnabled) onCameraChanged?.invoke(latest)
                    }
                }
            }
        }
    }

    /** Eye fixed; the view turns to the new pivot and the distance becomes the eye-pivot distance. */
    private class PivotAnimation(
        val eye: FloatArray,
        val fromQ: FloatArray,
        val toQ: FloatArray,
        val fromDistance: Float,
        val toDistance: Float,
        val startNanos: Long,
    )

    fun create(cacheDir: String? = null, onDone: ((Boolean) -> Unit)? = null) = handler.post {
        if (handle == 0L && !destroyed.get()) {
            handle = SplatEngine.nativeCreate(cacheDir)
        }
        val ok = handle != 0L
        if (onDone != null) mainHandler.post { onDone(ok) }
    }

    fun release() = destroy()

    fun destroy() {
        if (!destroyed.compareAndSet(false, true)) return
        synchronized(loadStateLock) {
            loadGeneration.incrementAndGet()
            activeLoadToken?.cancel()
            activeLoadRequest = null
            interruptedLoad = null
        }
        loaderExecutor.shutdown()
        handler.post {
            handler.removeCallbacks(thermalTick)
            val lock = handleLock.writeLock()
            lock.lock()
            try {
                if (handle != 0L) {
                    SplatEngine.nativeDestroy(handle)
                    handle = 0L
                }
            } finally {
                lock.unlock()
            }
        }
        thread.quitSafely()
    }

    fun resume() = handler.post {
        rendering = true
        handler.removeCallbacks(thermalTick)
        if (adaptiveQualityEnabled) handler.postDelayed(thermalTick, THERMAL_TICK_MS)
        requestRender()
    }

    fun pause() = handler.post {
        rendering = false
        handler.removeCallbacks(thermalTick)
        if (handle != 0L) SplatEngine.nativeFlushTrace(handle)
    }

    /** Starts an interactive trace (bench-format CSV of every controller sample) at [path]. */
    fun startTrace(path: String) = handler.post {
        if (handle != 0L) SplatEngine.nativeStartTrace(handle, path)
    }

    // Backside fade (ADR-0013, ADR-0015). The slider's strength applies either always or only while
    // a gesture moves the view (the default: the fade helps while searching for a viewpoint, and
    // the full scene comes back when the fingers stop), easing out over FADE_RELEASE_NS.
    private var fadeStrength = 0f
    private var fadeWhileMoving = false
    private var gestureActive = false
    private var fadeReleaseNanos = 0L
    private var appliedStrength = -1f

    /** Testing only (ADR-0018): split scenes opened after this into segments of `splats`. */
    fun setSegmentSplats(splats: Int) = handler.post { SplatEngine.nativeSetSegmentSplats(handle, splats) }

    /** Backside fade strength: 0 = unchanged, 1 = splats seen from unobserved directions vanish. */
    fun setCoverageStrength(strength: Float) = handler.post {
        fadeStrength = strength
        updateFade()
    }

    /** true: the fade shows only while a drag or pinch is under way; false: always. */
    fun setFadeWhileMoving(on: Boolean) = handler.post {
        fadeWhileMoving = on
        updateFade()
    }

    /** A drag or pinch started moving the view (true) or the last finger lifted (false). */
    fun setGesture(active: Boolean) = handler.post {
        if (active == gestureActive) return@post
        gestureActive = active
        if (!active) fadeReleaseNanos = System.nanoTime()
        Log.v(TAG, "fade: gesture ${if (active) "moving" else "released"}")
        updateFade()
    }

    /**
     * Applies the fade and keeps frames coming while the release ramp runs. Rendering is on
     * demand: a finger lifted after the view stopped moving finds no frame pending, and the ramp
     * (advanced by renderFrame) stalled with the splats still faded until the next touch.
     */
    private fun updateFade() {
        if (applyFade()) {
            pendingFrames = maxOf(pendingFrames, 1)
            scheduleFrame()
        }
    }

    private fun fadeLevel(): Float {
        if (!fadeWhileMoving || gestureActive) return 1f
        val t = (System.nanoTime() - fadeReleaseNanos) / FADE_RELEASE_NS.toFloat()
        if (t >= 1f) return 0f
        val s = 1f - t
        return s * s * (3f - 2f * s)
    }

    /** Pushes the effective strength when it changed; true while the release ramp still runs. */
    private fun applyFade(): Boolean {
        val level = fadeLevel()
        val target = fadeStrength * level
        if (handle != 0L && target != appliedStrength) {
            SplatEngine.nativeSetCoverageStrength(handle, target)
            if (target == 0f || target == fadeStrength) Log.v(TAG, "fade: strength %.2f".format(target))
            appliedStrength = target
            requestRender()
        }
        return fadeWhileMoving && !gestureActive && level > 0f
    }

    fun setAdaptiveQuality(on: Boolean) = handler.post {
        adaptiveQualityEnabled = on
        handler.removeCallbacks(thermalTick)
        if (handle != 0L) {
            SplatEngine.nativeSetAdaptive(handle, on)
            if (rendering && on) handler.postDelayed(thermalTick, THERMAL_TICK_MS)
            notifyRenderScaleIfChanged()
            requestRender()
        }
    }

    fun setBackgroundColor(r: Float, g: Float, b: Float) = handler.post {
        if (handle != 0L) {
            SplatEngine.nativeSetBackgroundColor(handle, r, g, b)
            requestRender()
        }
    }

    fun setStatsEnabled(enabled: Boolean) = handler.post {
        if (handle != 0L) SplatEngine.nativeSetStatsEnabled(handle, enabled)
    }

    fun setPointSizeScale(scale: Float) = handler.post {
        if (handle != 0L) {
            SplatEngine.nativeSetPointSizeScale(handle, scale)
            requestRender()
        }
    }

    fun setQualityParams(keyBits: Int, minContribution: Float) = handler.post {
        if (handle != 0L) {
            SplatEngine.nativeSetQualityParams(handle, keyBits, minContribution)
            requestRender()
        }
    }

    private fun notifyRenderScaleIfChanged() {
        if (handle == 0L) return
        val scale = SplatEngine.nativeGetRenderScale(handle)
        if (abs(scale - lastReportedRenderScale) >= 0.01f) {
            lastReportedRenderScale = scale
            mainHandler.post { onRenderScaleChanged?.invoke(scale) }
        }
    }

    /**
     * About once a second while resumed and adaptive quality is enabled: reads platform thermal
     * headroom (Android drops forecast history after 10 s without a call) and adjusts lossless
     * render scale when the phone cools or heats up.
     */
    private val thermalTick = object : Runnable {
        override fun run() {
            if (!rendering || !adaptiveQualityEnabled || handle == 0L) return
            if (SplatEngine.nativeThermalTick(handle)) {
                notifyRenderScaleIfChanged()
                requestRender()
            }
            handler.postDelayed(this, THERMAL_TICK_MS)
        }
    }

    /** Blocking: after this returns with null the native side no longer touches the surface. */
    fun setSurface(surface: Surface?) {
        if (surface == null) {
            synchronized(loadStateLock) {
                if (activeLoadToken != null) {
                    activeLoadToken?.cancel()
                    if (!destroyed.get()) {
                        interruptedLoad = activeLoadRequest
                    }
                    loadGeneration.incrementAndGet()
                }
            }
        }
        val latch = CountDownLatch(1)
        val posted = handler.post {
            if (handle != 0L) SplatEngine.nativeSetSurface(handle, surface)
            surfaceReady = surface != null
            if (surfaceReady) requestRender()
            latch.countDown()
        }
        if (posted) latch.await()
        if (surface != null && !destroyed.get()) {
            val resumeReq = synchronized(loadStateLock) {
                val pending = interruptedLoad
                interruptedLoad = null
                pending
            }
            if (resumeReq != null) startLoad(resumeReq)
        }
    }

    /** Why the last [openScene] failed (the native status text), null after a success. */
    @Volatile
    var lastOpenError: String? = null
        private set

    /**
     * Parses and packs [path] on a dedicated background loader thread (cancellable on a new
     * [openScene], [setSurface](null), or [destroy]), then posts only the fast GPU upload/commit
     * onto `SplatRender` so `surfaceDestroyed` is never blocked by multi-second CPU parses.
     */
    fun openScene(path: String, zUp: Boolean = false, onDone: (FloatArray?) -> Unit) {
        if (destroyed.get()) {
            mainHandler.post { onDone(null) }
            return
        }
        startLoad(LoadRequest(path, zUp, onDone))
    }

    private fun startLoad(req: LoadRequest) {
        val token = CancelToken()
        val gen = loadGeneration.incrementAndGet()
        synchronized(loadStateLock) {
            if (destroyed.get()) {
                token.destroy()
                return
            }
            activeLoadToken?.cancel()
            activeLoadToken = token
            activeLoadRequest = req
            interruptedLoad = null
        }
        try {
            loaderExecutor.execute {
                var preparedPtr = 0L
                try {
                    if (token.cancelled || destroyed.get() || loadGeneration.get() != gen) return@execute
                    preparedPtr = SplatEngine.nativePrepareScene(req.path, token.rawPtr())
                    if (token.cancelled || destroyed.get() || loadGeneration.get() != gen) {
                        SplatEngine.nativeFreePreparedScene(preparedPtr)
                        preparedPtr = 0L
                        return@execute
                    }
                    val prepErr = SplatEngine.nativePreparedError(preparedPtr)
                    if (prepErr != null) {
                        SplatEngine.nativeFreePreparedScene(preparedPtr)
                        preparedPtr = 0L
                        if (token.cancelled || destroyed.get() || loadGeneration.get() != gen) return@execute
                        synchronized(loadStateLock) {
                            if (activeLoadToken === token) {
                                activeLoadToken = null
                                activeLoadRequest = null
                            }
                        }
                        lastOpenError = prepErr
                        handler.post { requestRender() }
                        mainHandler.post { req.onDone(null) }
                        return@execute
                    }
                    val ptrToCommit = preparedPtr
                    preparedPtr = 0L
                    val posted = handler.post {
                        if (destroyed.get() || loadGeneration.get() != gen) {
                            SplatEngine.nativeFreePreparedScene(ptrToCommit)
                            return@post
                        }
                        synchronized(loadStateLock) {
                            if (activeLoadToken === token) {
                                activeLoadToken = null
                                activeLoadRequest = null
                            }
                        }
                        val commitErr = if (handle != 0L) {
                            SplatEngine.nativeCommitPreparedScene(handle, ptrToCommit)
                        } else {
                            SplatEngine.nativeFreePreparedScene(ptrToCommit)
                            "engine not initialized"
                        }
                        val ok = commitErr == null
                        lastOpenError = commitErr
                        val info = if (ok && handle != 0L) SplatEngine.nativeSceneInfo(handle) else null
                        val pcRaw = if (ok && handle != 0L) SplatEngine.nativeGetPointCloudInfo(handle) else null
                        val pcInfo = if (pcRaw != null && pcRaw.size >= 6) {
                            PointCloudInfo(
                                isPointCloud = pcRaw[0] > 0.5f,
                                srcCx = pcRaw[1],
                                srcCy = pcRaw[2],
                                srcCz = pcRaw[3],
                                swapFlipYz = pcRaw[4] > 0.5f,
                                pointRadiusM = pcRaw[5],
                            )
                        } else {
                            null
                        }
                        lastPointCloudInfo = pcInfo
                        if (info != null && info.size >= 16) {
                            sceneDiag = info[5].coerceAtLeast(1e-3f)
                            // Center on the outlier-resistant 5th-95th percentile bounding box and frame the whole object.
                            pivot = if (info.size >= 25) {
                                floatArrayOf(
                                    0.5f * (info[19] + info[22]),
                                    0.5f * (info[20] + info[23]),
                                    0.5f * (info[21] + info[24]),
                                )
                            } else {
                                floatArrayOf(info[2], info[3], info[4])
                            }
                            distance = 1.15f * sceneDiag
                            // Plain point clouds are already transformed to upright Y-up RUB in C++;
                            // EasyScanner Z-up Gaussian .ply files land with physical +Z up at (0, 0, -1).
                            val effectiveZUp = req.zUp && (pcInfo?.isPointCloud != true)
                            sceneUp = if (effectiveZUp) floatArrayOf(0f, 0f, -1f) else floatArrayOf(0f, 1f, 0f)
                            val initBack = if (effectiveZUp) floatArrayOf(0.35f, -0.89f, -0.30f) else floatArrayOf(0.35f, 0.30f, 0.89f)
                            orientation = Quat.fromLookAt(initBack, sceneUp)
                            homePivot = pivot.copyOf()
                            homeOrientation = orientation.copyOf()
                            homeDistance = distance
                            pivotAnimation = null
                            pickPending = false
                            pushCamera(forceSnapshot = true)
                        }
                        notifyRenderScaleIfChanged()
                        requestRender() // a failed open still clears the old scene's image
                        mainHandler.post { req.onDone(info) }
                    }
                    if (!posted) {
                        SplatEngine.nativeFreePreparedScene(ptrToCommit)
                    }
                } finally {
                    if (preparedPtr != 0L) SplatEngine.nativeFreePreparedScene(preparedPtr)
                    synchronized(loadStateLock) {
                        if (activeLoadToken === token) {
                            activeLoadToken = null
                        }
                    }
                    token.destroy()
                }
            }
        } catch (_: RejectedExecutionException) {
            synchronized(loadStateLock) {
                if (activeLoadToken === token) {
                    activeLoadToken = null
                    activeLoadRequest = null
                }
            }
            token.destroy()
        }
    }

    /**
     * Trackball: a normalized drag `(dxFrac, dyFrac)` (pixels divided by view short side) turns
     * the camera smoothly about its up and right axes (density-independent across phones/foldables).
     */
    fun orbit(dxFrac: Float, dyFrac: Float) = handler.post {
        stopPivotAnimation()
        val yawRad = -dxFrac * ORBIT_RAD_PER_SIDE
        val pitchRad = -dyFrac * ORBIT_RAD_PER_SIDE
        val pitchStep = Quat.axisAngle(1f, 0f, 0f, pitchRad)
        orientation = if (isLevelOrbit) {
            val yawStep = Quat.axisAngle(sceneUp[0], sceneUp[1], sceneUp[2], yawRad)
            Quat.normalize(Quat.mul(Quat.mul(yawStep, orientation), pitchStep))
        } else {
            val yawStep = Quat.axisAngle(0f, 1f, 0f, yawRad)
            Quat.normalize(Quat.mul(Quat.mul(orientation, yawStep), pitchStep))
        }
        pushCamera()
    }

    /** Two-finger twist by [angleRad] radians around the view axis (clockwise on screen > 0). */
    fun roll(angleRad: Float) = handler.post {
        stopPivotAnimation()
        val rollStep = Quat.axisAngle(0f, 0f, 1f, angleRad)
        orientation = Quat.normalize(Quat.mul(orientation, rollStep))
        pushCamera()
    }

    fun setLevelOrbit(on: Boolean) = handler.post { isLevelOrbit = on }

    /** Back to the scene's home view. */
    fun resetHome() = handler.post {
        stopPivotAnimation()
        pivot = homePivot.copyOf()
        orientation = homeOrientation.copyOf()
        distance = homeDistance
        pushCamera()
    }

    /** Pinch: the eye moves toward (factor < 1) or away from the pivot. */
    fun zoom(factor: Float) = handler.post {
        stopPivotAnimation()
        distance = (distance * factor).coerceIn(MIN_DIST_FRAC * sceneDiag, MAX_DIST_FRAC * sceneDiag)
        pushCamera()
    }

    /**
     * Two-finger drag by (dx, dy) in view long sides (the FOV's span): the pivot moves in the camera plane so that the
     * point at the pivot's depth stays under the fingers.
     */
    fun pan(dx: Float, dy: Float) = handler.post {
        stopPivotAnimation()
        val worldPerLongSide = 2f * distance * tan(0.5f * fovRad)
        val right = Quat.rotate(orientation, 1f, 0f, 0f)
        val up = Quat.rotate(orientation, 0f, 1f, 0f)
        for (c in 0..2) pivot[c] += (-right[c] * dx + up[c] * dy) * worldPerLongSide
        pushCamera()
    }

    /**
     * Coalesces two-finger pan, pinch zoom, and twist from one MotionEvent into a single
     * render-thread runnable and a single native camera pose push.
     */
    fun applyTouchGesture(panDx: Float, panDy: Float, zoomFactor: Float, rollDeltaRad: Float) = handler.post {
        stopPivotAnimation()
        if (abs(panDx) > 1e-6f || abs(panDy) > 1e-6f) {
            val worldPerLongSide = 2f * distance * tan(0.5f * fovRad)
            val right = Quat.rotate(orientation, 1f, 0f, 0f)
            val up = Quat.rotate(orientation, 0f, 1f, 0f)
            for (c in 0..2) pivot[c] += (-right[c] * panDx + up[c] * panDy) * worldPerLongSide
        }
        if (abs(zoomFactor - 1f) > 1e-4f) {
            distance = (distance * zoomFactor).coerceIn(MIN_DIST_FRAC * sceneDiag, MAX_DIST_FRAC * sceneDiag)
        }
        if (abs(rollDeltaRad) > 1e-4f) {
            val rollStep = Quat.axisAngle(0f, 0f, 1f, rollDeltaRad)
            orientation = Quat.normalize(Quat.mul(orientation, rollStep))
        }
        pushCamera()
    }

    /** Double tap at (u, v) of the view (0..1, y down): pick the point there and orbit around it. */
    fun pickPivot(u: Float, v: Float) = handler.post {
        if (handle == 0L || benchActive) return@post
        stopPivotAnimation()
        SplatEngine.nativeRequestPick(handle, u, v)
        pickPending = true
        requestRender() // the pick runs on the next frames
    }

    private fun eye(): FloatArray {
        val back = Quat.rotate(orientation, 0f, 0f, 1f)
        return FloatArray(3) { pivot[it] + distance * back[it] }
    }

    private fun startPivotAnimation(point: FloatArray) {
        val eye = eye()
        val to = FloatArray(3) { point[it] - eye[it] }
        val rawDist = sqrt(to[0] * to[0] + to[1] * to[1] + to[2] * to[2])
        if (rawDist < 1e-5f * sceneDiag) return
        val toDistance = rawDist.coerceIn(MIN_DIST_FRAC * sceneDiag, MAX_DIST_FRAC * sceneDiag)
        val forward = Quat.rotate(orientation, 0f, 0f, -1f)
        val toDir = FloatArray(3) { to[it] / rawDist }
        val toQ = Quat.normalize(Quat.mul(Quat.fromTo(forward, toDir), orientation))
        pivotAnimation = PivotAnimation(eye, orientation, toQ, distance, toDistance, System.nanoTime())
    }

    /** Advances the pivot animation; the eye stays where it was when the pick landed. */
    private fun stepPivotAnimation() {
        val a = pivotAnimation ?: return
        val t = ((System.nanoTime() - a.startNanos) / PIVOT_ANIMATION_NS.toFloat()).coerceIn(0f, 1f)
        val s = t * t * (3f - 2f * t) // smoothstep
        orientation = Quat.slerp(a.fromQ, a.toQ, s)
        distance = a.fromDistance + s * (a.toDistance - a.fromDistance)
        val back = Quat.rotate(orientation, 0f, 0f, 1f)
        pivot = FloatArray(3) { a.eye[it] - distance * back[it] }
        pushCamera()
        if (t >= 1f) pivotAnimation = null
    }

    private fun stopPivotAnimation() {
        pivotAnimation = null // the camera stays where the animation had taken it
    }

    /**
     * Starts the native benchmark (auto-orbit, vsync off, per-frame recording) and runs it for
     * [seconds] of wall clock; [onDone] gets the summary on the main thread (null = failed or
     * nothing recorded). [targetFps] > 0 caps the frame rate (the native side paces the loop).
     * [controller] runs the thermal-adaptive quality controller (ADR-0009) instead of the fixed
     * [minContribution]. [voteFps] asks the compositor for [targetFps] (the panel rate follows, as
     * it does for interactive frames); without it the panel stays at the compositor's choice, as
     * in every bench run before S21. [homeSwing] swings the camera about the scene's start view
     * instead of the framing orbit (AndroidHost::BenchConfig::home_swing). Touch camera input is ignored for the duration.
     */
    fun startBench(
        csvPath: String, meta: String, sceneName: String, keyBits: Int, minContribution: Float,
        targetFps: Float, drawMode: Int, controller: Boolean, voteFps: Boolean, homeSwing: Boolean, seconds: Int,
        onDone: (String?) -> Unit,
    ) = handler.post {
        val ok = !benchActive && handle != 0L &&
            SplatEngine.nativeStartBench(
                handle, csvPath, meta, sceneName, keyBits, minContribution, targetFps, drawMode, controller,
                voteFps, homeSwing,
            )
        if (!ok) {
            mainHandler.post { onDone(null) }
            return@post
        }
        benchActive = true
        benchEndAt = SystemClock.elapsedRealtime() + seconds * 1000L
        benchDone = onDone
        scheduleFrame()
    }

    /** Ends a running benchmark early; the CSV still covers everything recorded so far. */
    fun stopBench() = handler.post { benchEndAt = 0L }

    /** Lock-free atomic stats read safe from any thread without hopping to `SplatRender`. */
    fun getStatsSnapshot(): FloatArray? {
        val lock = handleLock.readLock()
        lock.lock()
        return try {
            val h = handle
            if (h != 0L) SplatEngine.nativeGetStats(h) else null
        } finally {
            lock.unlock()
        }
    }

    fun requestStats(onStats: (FloatArray) -> Unit) {
        val stats = getStatsSnapshot() ?: return
        if (Looper.myLooper() == Looper.getMainLooper()) {
            onStats(stats)
        } else {
            mainHandler.post { onStats(stats) }
        }
    }

    private fun pushCamera(forceSnapshot: Boolean = false) {
        val eye = eye()
        if (handle != 0L) {
            SplatEngine.nativeSetCameraPose(
                handle, eye[0], eye[1], eye[2],
                orientation[0], orientation[1], orientation[2], orientation[3], fovRad,
            )
        }
        if (cameraCallbackEnabled || forceSnapshot) {
            currentCameraState = CameraState(
                eye = eye,
                orientation = orientation.copyOf(),
                pivot = pivot.copyOf(),
                distance = distance,
                fovRad = fovRad,
            )
            if (cameraCallbackEnabled && onCameraChanged != null && cameraNotifyPending.compareAndSet(false, true)) {
                mainHandler.post {
                    cameraNotifyPending.set(false)
                    val snap = currentCameraState
                    if (snap != null && cameraCallbackEnabled) onCameraChanged?.invoke(snap)
                }
            }
        }
        requestRender()
    }

    /**
     * Something on screen changed: draw a few frames. One would show the change; the extra ones
     * let the HUD's GPU timers and visible counts (which trail by the frames in flight) resolve,
     * and retry a frame the native side abandoned for a swapchain recreate.
     */
    private fun requestRender() {
        pendingFrames = SETTLE_FRAMES
        scheduleFrame()
    }

    private fun scheduleFrame() {
        if (frameScheduled || !rendering || !surfaceReady) return
        if (!benchActive && pendingFrames == 0) return // idle: nothing changed, present nothing
        frameScheduled = true
        if (benchActive) {
            handler.post {
                frameScheduled = false
                renderFrame()
            }
        } else {
            Choreographer.getInstance().postFrameCallback { frameTimeNanos ->
                frameScheduled = false
                if (tooSoon(frameTimeNanos)) {
                    scheduleFrame()
                } else {
                    lastFrameNanos = frameTimeNanos
                    renderFrame()
                }
            }
        }
    }

    /**
     * True when this vsync comes earlier than the native target rate allows. Vsync times are exact
     * multiples of the display period, so half a 120 Hz period of slack renders every other vsync
     * at 120 Hz and every one at 60 Hz.
     */
    private fun tooSoon(frameTimeNanos: Long): Boolean {
        if (handle == 0L) return false
        val fps = SplatEngine.nativeTargetFps(handle)
        if (fps <= 0f) return false
        return frameTimeNanos - lastFrameNanos < (1e9f / fps).toLong() - PACE_SLACK_NS
    }

    private fun renderFrame() {
        if (!rendering || !surfaceReady || handle == 0L) return
        if (benchActive && SystemClock.elapsedRealtime() >= benchEndAt) {
            benchActive = false
            val summary = SplatEngine.nativeStopBench(handle)
            val done = benchDone
            benchDone = null
            mainHandler.post { done?.invoke(summary.ifEmpty { null }) }
            pendingFrames = SETTLE_FRAMES // the vsync-on swapchain gets fresh frames, then idles
        }
        if (applyFade()) pendingFrames = maxOf(pendingFrames, 1) // the release ramp needs frames
        val wantsMore = SplatEngine.nativeRender(handle) // clip guard / swapchain retry
        if (adaptiveQualityEnabled) notifyRenderScaleIfChanged()
        if (pendingFrames > 0) pendingFrames--
        if (wantsMore) pendingFrames = maxOf(pendingFrames, 1)
        if (pickPending) {
            val hit = SplatEngine.nativeTakePick(handle)
            if (hit == null) {
                pendingFrames = maxOf(pendingFrames, 1) // the result needs a few more frames
            } else {
                pickPending = false
                if (hit.size == 3) {
                    startPivotAnimation(hit)
                } else {
                    // Double-tap on empty background resets cleanly to the home view.
                    pivot = homePivot.copyOf()
                    orientation = homeOrientation.copyOf()
                    distance = homeDistance
                    pushCamera()
                }
            }
        }
        if (pivotAnimation != null) stepPivotAnimation() // also requests the next frame
        scheduleFrame()
    }

    private companion object {
        const val SETTLE_FRAMES = 1 // single draw per change; extra frames only when pickPending/wantsMore
        const val DEFAULT_RENDER_SCALE = 0.85f
        const val FADE_RELEASE_NS = 250_000_000L // backside fade eases out this long after a gesture
        const val TAG = "PocketSplat"
        const val THERMAL_TICK_MS = 1000L
        const val PACE_SLACK_NS = 4_000_000L // half a 120 Hz vsync period
        const val ORBIT_RAD_PER_SIDE = 2.6f // ~150 deg across the view's short side
        const val MIN_DIST_FRAC = 0.03f
        const val MAX_DIST_FRAC = 15.0f
        const val PIVOT_ANIMATION_NS = 300_000_000L
    }
}
