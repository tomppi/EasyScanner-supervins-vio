package com.pocketsplat.app

import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.view.Choreographer
import android.view.Surface
import java.util.concurrent.CountDownLatch
import java.util.concurrent.atomic.AtomicBoolean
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

    // Render-thread state only (mutated exclusively inside posted lambdas).
    private var handle = 0L
    private var surfaceReady = false
    private var rendering = false
    private var frameScheduled = false
    private var pendingFrames = 0 // frames still owed to the last change (on-demand rendering)
    private var lastFrameNanos = 0L // vsync time of the last interactive frame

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

    private val cameraNotifyPending = AtomicBoolean(false)

    /** Eye fixed; the view turns to the new pivot and the distance becomes the eye-pivot distance. */
    private class PivotAnimation(
        val eye: FloatArray,
        val fromQ: FloatArray,
        val toQ: FloatArray,
        val fromDistance: Float,
        val toDistance: Float,
        val startNanos: Long,
    )

    fun create(onDone: ((Boolean) -> Unit)? = null) = handler.post {
        if (handle == 0L) handle = SplatEngine.nativeCreate()
        val ok = handle != 0L
        if (onDone != null) mainHandler.post { onDone(ok) }
    }

    fun destroy() {
        handler.post {
            handler.removeCallbacks(thermalTick)
            if (handle != 0L) {
                SplatEngine.nativeDestroy(handle)
                handle = 0L
            }
        }
        thread.quitSafely()
    }

    fun resume() = handler.post {
        rendering = true
        handler.removeCallbacks(thermalTick)
        handler.postDelayed(thermalTick, THERMAL_TICK_MS)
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
        if (handle != 0L) {
            SplatEngine.nativeSetAdaptive(handle, on)
            requestRender()
        }
    }

    fun setBackgroundColor(r: Float, g: Float, b: Float) = handler.post {
        if (handle != 0L) {
            SplatEngine.nativeSetBackgroundColor(handle, r, g, b)
            requestRender()
        }
    }

    fun setQualityParams(keyBits: Int, minContribution: Float) = handler.post {
        if (handle != 0L) {
            SplatEngine.nativeSetQualityParams(handle, keyBits, minContribution)
            requestRender()
        }
    }

    /**
     * About once a second while resumed, drawn or not: the native quality controller reads the
     * platform's thermal headroom (Android drops its forecast history after 10 s without a call),
     * and a phone that cooled while idle steps back up - the still image is redrawn at the new rung.
     */
    private val thermalTick = object : Runnable {
        override fun run() {
            if (!rendering || handle == 0L) return
            if (SplatEngine.nativeThermalTick(handle)) requestRender()
            handler.postDelayed(this, THERMAL_TICK_MS)
        }
    }

    /** Blocking: after this returns with null the native side no longer touches the surface. */
    fun setSurface(surface: Surface?) {
        val latch = CountDownLatch(1)
        handler.post {
            if (handle != 0L) SplatEngine.nativeSetSurface(handle, surface)
            surfaceReady = surface != null
            if (surfaceReady) requestRender()
            latch.countDown()
        }
        latch.await()
    }

    /** Why the last [openScene] failed (the native status text), null after a success. */
    @Volatile
    var lastOpenError: String? = null
        private set

    fun openScene(path: String, zUp: Boolean = false, onDone: (FloatArray?) -> Unit) = handler.post {
        val ok = handle != 0L && SplatEngine.nativeOpenScene(handle, path)
        lastOpenError = if (ok) null else SplatEngine.nativeLastOpenError()
        val info = if (ok) SplatEngine.nativeSceneInfo(handle) else null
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
            // EasyScanner Z-up Gaussian .ply files land with physical +Z up at (0, 0, -1) after RDF -> RUB.
            sceneUp = if (zUp) floatArrayOf(0f, 0f, -1f) else floatArrayOf(0f, 1f, 0f)
            val initBack = if (zUp) floatArrayOf(0.35f, -0.89f, -0.30f) else floatArrayOf(0.35f, 0.30f, 0.89f)
            orientation = Quat.fromLookAt(initBack, sceneUp)
            homePivot = pivot.copyOf()
            homeOrientation = orientation.copyOf()
            homeDistance = distance
            pivotAnimation = null
            pickPending = false
            pushCamera()
        }
        requestRender() // a failed open still clears the old scene's image
        mainHandler.post { onDone(info) }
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

    fun requestStats(onStats: (FloatArray) -> Unit) = handler.post {
        if (handle != 0L) {
            val stats = SplatEngine.nativeGetStats(handle)
            mainHandler.post { onStats(stats) }
        }
    }

    private fun pushCamera() {
        val eye = eye()
        if (handle != 0L) {
            SplatEngine.nativeSetCameraPose(
                handle, eye[0], eye[1], eye[2],
                orientation[0], orientation[1], orientation[2], orientation[3], fovRad,
            )
        }
        currentCameraState = CameraState(
            eye = eye,
            orientation = orientation.copyOf(),
            pivot = pivot.copyOf(),
            distance = distance,
            fovRad = fovRad,
        )
        if (onCameraChanged != null && cameraNotifyPending.compareAndSet(false, true)) {
            mainHandler.post {
                cameraNotifyPending.set(false)
                val snap = currentCameraState
                if (snap != null) onCameraChanged?.invoke(snap)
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
        val wantsMore = SplatEngine.nativeRender(handle) // the clip guard settling (ADR-0016)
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
        const val SETTLE_FRAMES = 3 // frames in flight (2) + 1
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
