package com.pocketsplat.app

import android.annotation.SuppressLint
import android.content.Context
import android.view.GestureDetector
import android.view.MotionEvent
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewConfiguration
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot

/**
 * SurfaceView hosting the Vulkan swapchain, with direct 1-finger / 2-finger touch controls:
 * - 1 finger drag: smooth density-independent 360° trackball (or Level) orbit around pivot.
 * - 2 fingers drag: immediate 1:1 pan + smooth pinch zoom + deliberate twist (> 10° gate in
 *   Free 360° mode so zooming/panning never accidentally tilts the view).
 * - Double tap: native GPU depth pick onto the tapped 3D surface (or resets view on background).
 */
class SplatSurfaceView(context: Context, private val engine: RenderEngine) :
    SurfaceView(context), SurfaceHolder.Callback {

    /** Optional hook (e.g., 3D crop handle drag) that can claim touches before the orbit camera. */
    var touchInterceptor: ((MotionEvent) -> Boolean)? = null

    private val touchSlop = ViewConfiguration.get(context).scaledTouchSlop.toFloat()

    // 1-finger orbit state
    private var activeId = MotionEvent.INVALID_POINTER_ID
    private var downX = 0f
    private var downY = 0f
    private var lastX = 0f
    private var lastY = 0f
    private var moving = false
    // After a 2-finger gesture finishes, ignore stray 1-finger motion until all fingers lift so
    // releasing two fingers slightly asynchronously never jerks the camera.
    private var waitForAllUp = false

    // Direct 2-finger pinch / pan / twist state (no ScaleGestureDetector pan deadzone)
    private var twoFingerActive = false
    private var p0Id = MotionEvent.INVALID_POINTER_ID
    private var p1Id = MotionEvent.INVALID_POINTER_ID
    private var lastMidX = 0f
    private var lastMidY = 0f
    private var lastSpan = 0f
    private var lastAngle = 0f
    private var twistAccum = 0f
    private var twistEngaged = false

    private val tapDetector = GestureDetector(
        context,
        object : GestureDetector.SimpleOnGestureListener() {
            override fun onDoubleTap(e: MotionEvent): Boolean {
                if (width > 0 && height > 0) engine.pickPivot(e.x / width, e.y / height)
                return true
            }
        },
    )

    private var currentScale = DEFAULT_INTERNAL_SCALE
    private var internalOverride: Pair<Int, Int>? = null
    private var onSizeApplied: (() -> Unit)? = null

    init {
        holder.addCallback(this)
    }

    /** Updates the lossless render resolution scale (clamped 0.50..1.0), resizing only on >= 2% delta. */
    fun setRenderScale(scale: Float) {
        val clamped = scale.coerceIn(0.50f, 1.0f)
        if (abs(clamped - currentScale) < 0.02f) return
        currentScale = clamped
        if (internalOverride == null && width > 0 && height > 0 && holder.surface?.isValid == true) {
            val (iw, ih) = desiredSize()
            val frame = holder.surfaceFrame
            if (frame.width() != iw || frame.height() != ih) {
                holder.setFixedSize(iw, ih)
            }
        }
    }

    fun setInternalSize(size: Pair<Int, Int>?, onApplied: () -> Unit = {}) {
        internalOverride = size
        val (iw, ih) = desiredSize()
        val frame = holder.surfaceFrame
        if (frame.width() == iw && frame.height() == ih) {
            onApplied()
        } else {
            onSizeApplied = onApplied
            holder.setFixedSize(iw, ih)
        }
    }

    private fun desiredSize(): Pair<Int, Int> = internalOverride
        ?: Pair(
            (width * currentScale).toInt().coerceAtLeast(1),
            (height * currentScale).toInt().coerceAtLeast(1),
        )

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (w > 0 && h > 0 && internalOverride == null && holder.surface?.isValid == true) {
            val (iw, ih) = desiredSize()
            val frame = holder.surfaceFrame
            if (frame.width() != iw || frame.height() != ih) {
                holder.setFixedSize(iw, ih)
            }
        }
    }

    override fun surfaceCreated(holder: SurfaceHolder) = Unit

    override fun surfaceChanged(holder: SurfaceHolder, format: Int, w: Int, h: Int) {
        val (iw, ih) = desiredSize()
        if (w != iw || h != ih) {
            holder.setFixedSize(iw, ih)
            return
        }
        engine.setSurface(holder.surface)
        onSizeApplied?.invoke()
        onSizeApplied = null
    }

    override fun surfaceDestroyed(holder: SurfaceHolder) {
        engine.setSurface(null)
    }

    private fun startMoving() {
        if (!moving) {
            moving = true
            engine.setGesture(true)
        }
    }

    private fun beginTwoFinger(event: MotionEvent) {
        p0Id = event.getPointerId(0)
        p1Id = event.getPointerId(1)
        val x0 = event.getX(0); val y0 = event.getY(0)
        val x1 = event.getX(1); val y1 = event.getY(1)
        lastMidX = 0.5f * (x0 + x1)
        lastMidY = 0.5f * (y0 + y1)
        lastSpan = hypot(x1 - x0, y1 - y0).coerceAtLeast(1f)
        lastAngle = atan2(y1 - y0, x1 - x0)
        twistAccum = 0f
        twistEngaged = false
        twoFingerActive = true
        waitForAllUp = true
        startMoving()
    }

    private fun resetTouchState() {
        activeId = MotionEvent.INVALID_POINTER_ID
        twoFingerActive = false
        p0Id = MotionEvent.INVALID_POINTER_ID
        p1Id = MotionEvent.INVALID_POINTER_ID
        twistAccum = 0f
        twistEngaged = false
        waitForAllUp = false
        if (moving) {
            engine.setGesture(false)
            moving = false
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(event: MotionEvent): Boolean {
        val interceptor = touchInterceptor
        if (interceptor != null && interceptor(event)) {
            resetTouchState()
            return true
        }

        if (event.pointerCount == 1 && !waitForAllUp) {
            tapDetector.onTouchEvent(event)
        }

        when (event.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                waitForAllUp = false
                twoFingerActive = false
                activeId = event.getPointerId(0)
                downX = event.x
                downY = event.y
                lastX = event.x
                lastY = event.y
            }

            MotionEvent.ACTION_POINTER_DOWN -> {
                if (event.pointerCount == 2) {
                    beginTwoFinger(event)
                } else {
                    twoFingerActive = false
                    waitForAllUp = true
                }
            }

            MotionEvent.ACTION_MOVE -> {
                if (event.pointerCount == 2) {
                    if (!twoFingerActive) {
                        beginTwoFinger(event)
                        return true
                    }
                    val i0 = event.findPointerIndex(p0Id)
                    val i1 = event.findPointerIndex(p1Id)
                    if (i0 < 0 || i1 < 0) {
                        beginTwoFinger(event)
                        return true
                    }
                    val x0 = event.getX(i0); val y0 = event.getY(i0)
                    val x1 = event.getX(i1); val y1 = event.getY(i1)
                    val midX = 0.5f * (x0 + x1)
                    val midY = 0.5f * (y0 + y1)
                    val span = hypot(x1 - x0, y1 - y0).coerceAtLeast(1f)
                    val angle = atan2(y1 - y0, x1 - x0)

                    // Coalesce pan + pinch zoom + deliberate twist into ONE render-thread post per MotionEvent.
                    val longSide = maxOf(width, height).coerceAtLeast(1).toFloat()
                    val panDx = (midX - lastMidX) / longSide
                    val panDy = (midY - lastMidY) / longSide
                    val hasPan = abs(panDx) > 1e-6f || abs(panDy) > 1e-6f

                    var zoomFactor = 1f
                    var hasZoom = false
                    if (lastSpan >= MIN_PINCH_SPAN_PX && span >= MIN_PINCH_SPAN_PX) {
                        val factor = (lastSpan / span).coerceIn(0.7f, 1.4f)
                        if (abs(factor - 1f) > 1e-4f) {
                            zoomFactor = factor
                            hasZoom = true
                        }
                    }

                    var rollDelta = 0f
                    var hasRoll = false
                    if (!engine.isLevelOrbit) {
                        var delta = angle - lastAngle
                        if (delta > PI) delta -= (2.0 * PI).toFloat()
                        if (delta < -PI) delta += (2.0 * PI).toFloat()
                        if (!twistEngaged) {
                            twistAccum += delta
                            if (abs(twistAccum) >= TWIST_SLOP_RAD) {
                                twistEngaged = true
                            }
                        } else if (abs(delta) > 1e-4f) {
                            rollDelta = delta
                            hasRoll = true
                        }
                    }

                    if (hasPan || hasZoom || hasRoll) {
                        engine.applyTouchGesture(
                            panDx = if (hasPan) panDx else 0f,
                            panDy = if (hasPan) panDy else 0f,
                            zoomFactor = zoomFactor,
                            rollDeltaRad = rollDelta,
                        )
                    }

                    lastMidX = midX
                    lastMidY = midY
                    lastSpan = span
                    lastAngle = angle
                } else if (event.pointerCount == 1 && !waitForAllUp) {
                    val i = event.findPointerIndex(activeId)
                    if (i >= 0) {
                        val x = event.getX(i)
                        val y = event.getY(i)
                        if (!moving && hypot(x - downX, y - downY) > touchSlop) {
                            startMoving()
                        }
                        if (moving) {
                            val shortSide = minOf(width, height).coerceAtLeast(1).toFloat()
                            engine.orbit((x - lastX) / shortSide, (y - lastY) / shortSide)
                        }
                        lastX = x
                        lastY = y
                    }
                }
            }

            MotionEvent.ACTION_POINTER_UP -> {
                if (twoFingerActive) {
                    twoFingerActive = false
                    waitForAllUp = true
                }
            }

            MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                resetTouchState()
            }
        }
        return true
    }

    private companion object {
        // 0.85x keeps Fold5's 2176x1812 display crisp while sustaining 60 fps on Adreno 740.
        const val DEFAULT_INTERNAL_SCALE = 0.85f
        const val MIN_PINCH_SPAN_PX = 24f
        val TWIST_SLOP_RAD = Math.toRadians(10.0).toFloat()
    }
}
