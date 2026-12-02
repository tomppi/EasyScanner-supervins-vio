package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.os.SystemClock
import android.util.AttributeSet
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import com.rawmechatronics.easyscanner.FrameResult.Layer
import kotlin.math.hypot
import kotlin.math.min

/**
 * Draws the newest [FrameResult]'s layers over the camera preview. Layers are
 * in analysis-frame pixels (sensor orientation); one matrix rotates and
 * scales them onto the view, so the float data is drawn in place, uncopied.
 *
 * The bottom-right corner holds the 3D minimap: the VIO path in world metres,
 * orbitable by dragging inside the box (pinch to zoom, double-tap resets).
 */
class OverlayView @JvmOverloads constructor(ctx: Context, attrs: AttributeSet? = null) : View(ctx, attrs) {

    var source: TripleBuffer<FrameResult>? = null
    @Volatile var vio: VioRunner? = null
    @Volatile var tagTracker: TagTracker? = null
    @Volatile var targetTracker: TargetTracker3D? = null
    @Volatile var hideMinimap: Boolean = true
    var sensorOrientation = 90
    /** Single tap on the open camera preview: analysis-frame `(u, v)` pixel coordinates. */
    var onPreviewTap: ((Float, Float) -> Unit)? = null
    /** Double-tap on the open camera preview (outside minimap): clears active 3D Scan Box. */
    var onPreviewDoubleTap: (() -> Unit)? = null
    /** Two-finger pinch on the open camera preview: multiplicative scale factor for the 3D Scan Box. */
    var onPreviewPinchScale: ((Float) -> Unit)? = null
    /** Dragging one of the external 3D XYZ handle dots: `(axis 0=X/1=Y/2=Z, deltaMetres)`. */
    var onGizmoAxisDrag: ((Int, Double) -> Unit)? = null
    /** Dragging an X/Y/Z dot after holding still for 3 seconds: resizes along `(axis, deltaMetres)`. */
    var onGizmoAxisResize: ((Int, Double) -> Unit)? = null
    /** When true, the external X/Y/Z handle dots are shown and draggable around the 3D Scan Box. */
    @Volatile var gizmoEditable: Boolean = true
    /** When true, the 3D Scan Box is locked so taps select Laser AF instead of moving the box. */
    @Volatile var scanBoxLocked: Boolean = false

    private var afPulseU = Float.NaN
    private var afPulseV = Float.NaN
    private var afPulseUntilMs = 0L
    private var afPulseLabel = ""
    private val afPulseBuf = FloatArray(2)
    private val afPulsePaint = stroke(Color.rgb(56, 189, 248), 2.5f, round = true)

    /** Flashes a crisp cyan Laser AF reticle at analysis pixel `(u, v)` for 1.8 s. */
    fun showLaserAfPulse(u: Float, v: Float, label: String) {
        afPulseU = u
        afPulseV = v
        afPulseLabel = label
        afPulseUntilMs = SystemClock.uptimeMillis() + 1800L
        postInvalidateOnAnimation()
    }

    private val m = Matrix()
    private val invM = Matrix()
    private val tapBuf = FloatArray(2)
    private val dp = resources.displayMetrics.density

    private fun stroke(color: Int, widthDp: Float, round: Boolean = false) = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        this.color = color
        style = Paint.Style.STROKE
        strokeWidth = widthDp * dp
        if (round) strokeCap = Paint.Cap.ROUND
    }

    private val paints = mapOf(
        Layer.CORNERS to stroke(Color.rgb(129, 140, 248), 5f, round = true),
        Layer.GRID to stroke(Color.argb(170, 90, 180, 200), 1f),
        Layer.OUTLINE to stroke(Color.rgb(129, 140, 248), 2f),
        Layer.AXIS_X to stroke(Color.rgb(255, 64, 64), 3f),
        Layer.AXIS_Y to stroke(Color.rgb(64, 230, 64), 3f),
        Layer.AXIS_Z to stroke(Color.rgb(64, 120, 255), 3f),
        Layer.VOLUME to stroke(Color.argb(150, 60, 110, 120), 1f),
        Layer.CLOUD to stroke(Color.rgb(170, 210, 190), 2f, round = true),
        Layer.LASER_RAW to stroke(Color.rgb(255, 0, 255), 3f, round = true),
        Layer.LASER_IN to stroke(Color.rgb(255, 255, 0), 3f, round = true),
        Layer.LASER_OUT to stroke(Color.rgb(120, 120, 120), 3f, round = true),
        Layer.LASER_FIT to stroke(Color.rgb(255, 165, 0), 2f),
    )

    // --- 3D minimap -------------------------------------------------------
    private val mini = MiniMap3D()
    private val miniRect = RectF()
    private val proj = FloatArray(3)
    private var dragging = false
    private var lastX = 0f
    private var lastY = 0f
    private var pinch = false
    private var pinchDist0 = 1f
    private var pinchZoom0 = 1f
    private var downX = 0f
    private var downY = 0f
    private var downTime = 0L
    private var lastTapTime = 0L
    private var lastTapX = 0f
    private var lastTapY = 0f

    override fun onDraw(canvas: Canvas) {
        val r = source?.latest() ?: return
        val fw = r[FrameResult.H.FRAME_W]
        val fh = r[FrameResult.H.FRAME_H]
        if (fw <= 0f || fh <= 0f) return
        val rot = ((sensorOrientation % 360) + 360) % 360
        val (rw, rh) = if (rot % 180 == 0) fw to fh else fh to fw
        val s = minOf(width / rw, height / rh)
        m.reset()
        m.postRotate(rot.toFloat())
        when (rot) {
            90 -> m.postTranslate(fh, 0f)
            180 -> m.postTranslate(fw, fh)
            270 -> m.postTranslate(0f, fw)
        }
        m.postScale(s, s)
        m.postTranslate((width - rw * s) / 2f, (height - rh * s) / 2f)

        canvas.save()
        canvas.concat(m)
        r.forEachLayer { kind, stride, count, offset ->
            val paint = paints[kind] ?: return@forEachLayer
            val base = paint.strokeWidth
            paint.strokeWidth = base / s // widths are in screen pixels
            if (stride == 4) canvas.drawLines(r.data, offset, count * 4, paint)
            else if (stride == 2) canvas.drawPoints(r.data, offset, count * 2, paint)
            paint.strokeWidth = base
        }
        canvas.restore()

        val ts = tagTracker?.takeIf { it.enabled }?.latest
        if (ts != null && ts.tags.isNotEmpty()) {
            drawTrackedTags(canvas, ts)
        }

        val tt = targetTracker
        val tu = tt?.latest
        if (tt != null && tu != null && tu.locked && tu.visible) {
            drawTrackedTarget(canvas, tu, tt.followFocusEnabled)
        } else {
            gizmoScreenValid = false
            activeGizmoAxis = -1
        }
        val nowMs = SystemClock.uptimeMillis()
        if (nowMs < afPulseUntilMs && afPulseU.isFinite() && afPulseV.isFinite()) {
            afPulseBuf[0] = afPulseU
            afPulseBuf[1] = afPulseV
            m.mapPoints(afPulseBuf)
            val sx = afPulseBuf[0]
            val sy = afPulseBuf[1]
            val rPx = 18f * dp
            val arm = 6f * dp
            canvas.drawCircle(sx, sy, rPx, afPulsePaint)
            canvas.drawLine(sx - rPx - arm, sy, sx - rPx + arm, sy, afPulsePaint)
            canvas.drawLine(sx + rPx - arm, sy, sx + rPx + arm, sy, afPulsePaint)
            canvas.drawLine(sx, sy - rPx - arm, sx, sy - rPx + arm, afPulsePaint)
            canvas.drawLine(sx, sy + rPx - arm, sx, sy + rPx + arm, afPulsePaint)
            if (afPulseLabel.isNotEmpty()) {
                val tw = tagLabelPaint.measureText(afPulseLabel)
                val padH = 5f * dp
                val bh = 16f * dp
                val bx = (sx - tw * 0.5f - padH).coerceIn(4f * dp, (width - tw - padH * 2f - 4f * dp).coerceAtLeast(4f * dp))
                val by = (sy - rPx - bh - 6f * dp).coerceAtLeast(4f * dp)
                canvas.drawRoundRect(bx, by, bx + tw + padH * 2f, by + bh, 4f * dp, 4f * dp, targetBadgeBg)
                canvas.drawText(afPulseLabel, bx + padH, by + bh - 4f * dp, tagLabelPaint)
            }
            postInvalidateOnAnimation()
        }

        val vs = vio
        if (vs != null) {
            val kp = vs.lastKp
            if (vs.spOverlay && kp != null) {
                canvas.save()
                canvas.concat(m)
                val sx = fw / 640f
                val sy = fh / 480f
                val dot = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(0, 255, 190)
                    style = Paint.Style.FILL
                }
                var i = 0
                while (i + 1 < kp.size) {
                    canvas.drawCircle(kp[i] * sx, kp[i + 1] * sy, 2.5f * dp, dot)
                    i += 2
                }
                canvas.restore()
            }
            if (!hideMinimap) drawMiniMap3D(canvas, vs)
        }
    }

    /** Square minimap in the bottom-right corner of the preview. */
    private fun minimapRect(): RectF {
        val margin = 12f * dp
        val size = min(min(width * 0.46f, 200f * dp), height * 0.50f)
        miniRect.set(width - size - margin, height - size - margin, width - margin, height - margin)
        return miniRect
    }

    private fun drawMiniMap3D(canvas: Canvas, vs: VioRunner) {
        if (!vs.initialized) return
        val pts = vs.trajectoryPoints()
        if (pts.size < 2 || !vs.trajectoryHasData()) return   // no box, no empty map: absence means "not tracking yet"
        mini.fit(pts)
        if (!mini.aligned) {
            // first real ground direction becomes "up" so walking forward moves up
            var ax = 0f; var ay = 0f; var bx = 0f; var by = 0f; var haveA = false; var haveB = false
            for (p in pts) {
                if (p.size < 3 || !p[0].isFinite() || !p[1].isFinite()) continue
                if (!haveA) { ax = p[0]; ay = p[1]; haveA = true; continue }
                if (!haveB && kotlin.math.hypot(p[0] - ax, p[1] - ay) > 0.05f) {
                    bx = p[0]; by = p[1]; haveB = true; break
                }
            }
            if (!haveB && pts.size >= 2) {
                val last = pts[pts.size - 1]
                if (last.size >= 3 && last[0].isFinite() && last[1].isFinite()) {
                    bx = last[0]; by = last[1]; haveB = true
                }
            }
            if (!mini.alignToDirection(bx - ax, by - ay)) mini.useNorthUp()
        }
        val r = minimapRect()
        if (r.width() <= 1f) return
        val cx = r.centerX()
        val cy = r.centerY()
        val size = r.width()

        // panel
        val bg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(168, 8, 10, 16)
            style = Paint.Style.FILL
        }
        canvas.drawRect(r, bg)

        canvas.save()
        canvas.clipRect(r)

        // ground grid on the floor below the path
        val step = mini.gridStep()
        val floorZ = mini.minZ - 0.04f * mini.radius
        val n = (mini.radius * 1.6f / step).toInt().coerceIn(2, 14)
        val grid = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(64, 130, 170, 190)
            style = Paint.Style.STROKE
            strokeWidth = 1f
        }
        for (i in -n..n) {
            val x = mini.cx + i * step
            val y0 = mini.cy - n * step
            val y1 = mini.cy + n * step
            mini.project(x, y0, floorZ, size, proj); val ax = cx + proj[0]; val ay = cy + proj[1]
            mini.project(x, y1, floorZ, size, proj); val bx = cx + proj[0]; val by = cy + proj[1]
            canvas.drawLine(ax, ay, bx, by, grid)
            val y = mini.cy + i * step
            val x0 = mini.cx - n * step
            val x1 = mini.cx + n * step
            mini.project(x0, y, floorZ, size, proj); val cxx = cx + proj[0]; val cyy = cy + proj[1]
            mini.project(x1, y, floorZ, size, proj); val dxx = cx + proj[0]; val dyy = cy + proj[1]
            canvas.drawLine(cxx, cyy, dxx, dyy, grid)
        }

        // world axes at the floor centre: +X red, +Y green, +Z blue
        val axisLen = step * 2.2f
        fun axis(dx: Float, dy: Float, dz: Float, color: Int) {
            val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                this.color = color
                style = Paint.Style.STROKE
                strokeWidth = 1.4f * dp
            }
            mini.project(mini.cx, mini.cy, floorZ, size, proj)
            val x0 = cx + proj[0]; val y0 = cy + proj[1]
            mini.project(mini.cx + dx, mini.cy + dy, floorZ + dz, size, proj)
            canvas.drawLine(x0, y0, cx + proj[0], cy + proj[1], paint)
        }
        axis(axisLen, 0f, 0f, Color.argb(200, 255, 96, 96))
        axis(0f, axisLen, 0f, Color.argb(200, 96, 230, 110))
        axis(0f, 0f, axisLen, Color.argb(200, 110, 150, 255))

        // tracked path
        val path = Path()
        var started = false
        var lastPX = 0f
        var lastPY = 0f
        var prevPX = 0f
        var prevPY = 0f
        var haveLast = false
        for (p in pts) {
            if (p.size < 3 || !p[0].isFinite() || !p[1].isFinite() || !p[2].isFinite()) continue
            mini.project(p[0], p[1], p[2], size, proj)
            val x = cx + proj[0]
            val y = cy + proj[1]
            if (!started) {
                path.moveTo(x, y)
                started = true
            } else {
                path.lineTo(x, y)
            }
            prevPX = lastPX; prevPY = lastPY
            lastPX = x; lastPY = y
            haveLast = true
        }
        val pathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.rgb(0, 210, 255)
            style = Paint.Style.STROKE
            strokeWidth = 2.2f * dp
            strokeCap = Paint.Cap.ROUND
            strokeJoin = Paint.Join.ROUND
        }
        canvas.drawPath(path, pathPaint)

        // current position and heading
        if (haveLast) {
            val dot = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(255, 214, 74)
                style = Paint.Style.FILL
            }
            canvas.drawCircle(lastPX, lastPY, 3.6f * dp, dot)
            if (hypot(lastPX - prevPX, lastPY - prevPY) > 1f) {
                val dx = lastPX - prevPX
                val dy = lastPY - prevPY
                val len = hypot(dx, dy)
                val head = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    color = Color.rgb(255, 214, 74)
                    style = Paint.Style.STROKE
                    strokeWidth = 2f * dp
                    strokeCap = Paint.Cap.ROUND
                }
                canvas.drawLine(lastPX, lastPY, lastPX + dx / len * 10f * dp, lastPY + dy / len * 10f * dp, head)
            }
        }
        canvas.restore()

        // border and captions
        val border = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(170, 0, 190, 255)
            style = Paint.Style.STROKE
            strokeWidth = 1.2f * dp
        }
        canvas.drawRect(r, border)
        val title = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(225, 0, 210, 255)
            textSize = 9f * dp
            isFakeBoldText = true
        }
        canvas.drawText("3D MAP", r.left + 6f * dp, r.top + 12f * dp, title)
        val distance = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(225, 235, 240, 250)
            textSize = 8.5f * dp
            isFakeBoldText = true
        }
        canvas.drawText(
            String.format(java.util.Locale.US, "%.2f m path  ·  %.2f m net", vs.traveledMeters(), vs.netMeters()),
            r.left + 6f * dp, r.top + 23f * dp, distance)
        if (vs.poseIsLive()) {
            val live = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                color = Color.rgb(90, 235, 140)
                textSize = 8.5f * dp
                isFakeBoldText = true
                textAlign = Paint.Align.RIGHT
            }
            canvas.drawText("TRACKING", r.right - 6f * dp, r.top + 12f * dp, live)
        }
        val hint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = Color.argb(140, 210, 220, 235)
            textSize = 7.5f * dp
        }
        canvas.drawText("drag · pinch · double-tap re-align", r.left + 6f * dp, r.bottom - 6f * dp, hint)
    }

    private var previewTapPending = false
    private var previewPinchActive = false
    private var previewPinchLastDist = 1f
    private var lastPreviewTapTime = 0L
    private var lastPreviewTapX = 0f
    private var lastPreviewTapY = 0f
    private var activeGizmoAxis = -1
    private var gizmoHoldStill = false
    private var gizmoResizeMode = false
    private var gizmoHoldDownMs = 0L
    private var gizmoDragUx = 1f
    private var gizmoDragUy = 0f
    private var gizmoDragMetersPerPx = 0.0008f
    private val gizmoScreenPts = FloatArray(12)
    private val gizmoStemLens = FloatArray(3)
    private var gizmoScreenValid = false
    private val gizmoArcRect = RectF()
    private val gizmoHoldRunnable = Runnable {
        if (activeGizmoAxis >= 0 && gizmoHoldStill && !gizmoResizeMode) {
            gizmoResizeMode = true
            gizmoHoldStill = false
            performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
            postInvalidateOnAnimation()
        }
    }

    override fun onDetachedFromWindow() {
        removeCallbacks(gizmoHoldRunnable)
        super.onDetachedFromWindow()
    }

    private fun hitGizmoAxis(x: Float, y: Float): Int {
        if (!gizmoEditable || !gizmoScreenValid || onGizmoAxisDrag == null) return -1
        val hitR = 32f * dp
        var bestAxis = -1
        var bestDist = hitR
        for (ax in 0 until 3) {
            val dx = gizmoScreenPts[ax * 4 + 2]
            val dy = gizmoScreenPts[ax * 4 + 3]
            val dist = hypot(x - dx, y - dy)
            if (dist <= bestDist) {
                bestDist = dist
                bestAxis = ax
            }
        }
        return bestAxis
    }

    @SuppressLint("ClickableViewAccessibility")
    override fun onTouchEvent(e: MotionEvent): Boolean {
        val inMini = !hideMinimap && minimapRect().contains(e.x, e.y)
        if (e.actionMasked == MotionEvent.ACTION_DOWN) {
            // Offer touch to the 3D XYZ handle dots FIRST so dragging an axis dot never gets
            // stolen by tap-to-place or pinch!
            val hitAxis = hitGizmoAxis(e.x, e.y)
            if (hitAxis >= 0) {
                activeGizmoAxis = hitAxis
                gizmoHoldStill = onGizmoAxisResize != null
                gizmoResizeMode = false
                gizmoHoldDownMs = SystemClock.uptimeMillis()
                val rx = gizmoScreenPts[hitAxis * 4]
                val ry = gizmoScreenPts[hitAxis * 4 + 1]
                val dx = gizmoScreenPts[hitAxis * 4 + 2]
                val dy = gizmoScreenPts[hitAxis * 4 + 3]
                val lenPx = hypot(dx - rx, dy - ry)
                if (lenPx >= 8f * dp) {
                    gizmoDragUx = (dx - rx) / lenPx
                    gizmoDragUy = (dy - ry) / lenPx
                    gizmoDragMetersPerPx = (gizmoStemLens[hitAxis] / lenPx).coerceIn(0.00015f, 0.0035f)
                } else {
                    // Fallback screen axis if handle points nearly straight at/away from camera.
                    gizmoDragUx = if (hitAxis == 0) 1f else 0f
                    gizmoDragUy = if (hitAxis == 2) -1f else if (hitAxis == 1) 1f else 0f
                    gizmoDragMetersPerPx = 0.0008f
                }
                downX = e.x
                downY = e.y
                lastX = e.x
                lastY = e.y
                previewTapPending = false
                previewPinchActive = false
                dragging = false
                pinch = false
                removeCallbacks(gizmoHoldRunnable)
                if (gizmoHoldStill) {
                    postDelayed(gizmoHoldRunnable, GIZMO_RESIZE_HOLD_MS)
                }
                postInvalidateOnAnimation()
                return true
            }
            if (inMini) {
                dragging = true
                pinch = false
                previewTapPending = false
                previewPinchActive = false
                downX = e.x
                downY = e.y
                lastX = e.x
                lastY = e.y
                downTime = e.eventTime
                return true
            }
            if (onPreviewTap != null) {
                previewTapPending = true
                previewPinchActive = false
                dragging = false
                pinch = false
                downX = e.x
                downY = e.y
                downTime = e.eventTime
                return true
            }
            return false
        }
        if (activeGizmoAxis >= 0) {
            when (e.actionMasked) {
                MotionEvent.ACTION_MOVE -> {
                    if (gizmoHoldStill && !gizmoResizeMode) {
                        // Allow small natural thumb jitter (14 dp) while holding still for 3 seconds.
                        if (hypot(e.x - downX, e.y - downY) <= 14f * dp) {
                            lastX = e.x
                            lastY = e.y
                            postInvalidateOnAnimation()
                            return true
                        }
                        // Moved intentionally before 3 s -> cancel hold timer and switch to Move drag.
                        gizmoHoldStill = false
                        removeCallbacks(gizmoHoldRunnable)
                    }
                    val mx = e.x - lastX
                    val my = e.y - lastY
                    lastX = e.x
                    lastY = e.y
                    val projPx = mx * gizmoDragUx + my * gizmoDragUy
                    val deltaM = (projPx * gizmoDragMetersPerPx).toDouble()
                    if (kotlin.math.abs(deltaM) > 1e-5) {
                        if (gizmoResizeMode) {
                            onGizmoAxisResize?.invoke(activeGizmoAxis, deltaM)
                        } else {
                            onGizmoAxisDrag?.invoke(activeGizmoAxis, deltaM)
                        }
                        postInvalidateOnAnimation()
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    removeCallbacks(gizmoHoldRunnable)
                    activeGizmoAxis = -1
                    gizmoHoldStill = false
                    gizmoResizeMode = false
                    postInvalidateOnAnimation()
                }
            }
            return true
        }
        if (previewTapPending || previewPinchActive) {
            when (e.actionMasked) {
                MotionEvent.ACTION_POINTER_DOWN -> {
                    if (e.pointerCount >= 2 && targetTracker?.isLocked == true && onPreviewPinchScale != null) {
                        previewTapPending = false
                        previewPinchActive = true
                        previewPinchLastDist = spacing(e).coerceAtLeast(1f)
                    }
                }
                MotionEvent.ACTION_MOVE -> {
                    if (previewPinchActive && e.pointerCount >= 2) {
                        val d = spacing(e).coerceAtLeast(1f)
                        val ratio = (d / previewPinchLastDist).coerceIn(0.85f, 1.18f)
                        if (kotlin.math.abs(ratio - 1f) >= 0.015f) {
                            previewPinchLastDist = d
                            onPreviewPinchScale?.invoke(ratio)
                            postInvalidateOnAnimation()
                        }
                    } else if (previewTapPending && hypot(e.x - downX, e.y - downY) > 18f * dp) {
                        previewTapPending = false
                    }
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    if (e.pointerCount - 1 < 2) previewPinchActive = false
                }
                MotionEvent.ACTION_UP -> {
                    val dt = e.eventTime - downTime
                    val moved = hypot(e.x - downX, e.y - downY)
                    val wasTap = previewTapPending
                    previewTapPending = false
                    previewPinchActive = false
                    if (wasTap && dt < 320 && moved < 18f * dp) {
                        val isDouble = e.eventTime - lastPreviewTapTime < 340 &&
                            hypot(e.x - lastPreviewTapX, e.y - lastPreviewTapY) < 48f * dp
                        if (isDouble && targetTracker?.isLocked == true && onPreviewDoubleTap != null) {
                            lastPreviewTapTime = 0L
                            onPreviewDoubleTap?.invoke()
                        } else {
                            lastPreviewTapTime = e.eventTime
                            lastPreviewTapX = e.x
                            lastPreviewTapY = e.y
                            if (m.invert(invM)) {
                                tapBuf[0] = e.x
                                tapBuf[1] = e.y
                                invM.mapPoints(tapBuf)
                                onPreviewTap?.invoke(tapBuf[0], tapBuf[1])
                            }
                        }
                        performClick()
                        postInvalidateOnAnimation()
                    }
                }
                MotionEvent.ACTION_CANCEL -> {
                    previewTapPending = false
                    previewPinchActive = false
                }
            }
            return true
        }
        if (!dragging && !pinch) return false
        when (e.actionMasked) {
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (e.pointerCount >= 2) {
                    pinch = true
                    pinchDist0 = spacing(e).coerceAtLeast(1f)
                    pinchZoom0 = mini.zoom
                }
                return true
            }
            MotionEvent.ACTION_MOVE -> {
                if (pinch && e.pointerCount >= 2) {
                    mini.zoomTo(pinchZoom0 * spacing(e) / pinchDist0)
                } else if (dragging) {
                    mini.markUserRotated()
                    mini.orbit(e.x - lastX, e.y - lastY, dp)
                    lastX = e.x
                    lastY = e.y
                }
                postInvalidateOnAnimation()
                return true
            }
            MotionEvent.ACTION_POINTER_UP -> {
                if (e.pointerCount - 1 < 2) pinch = false
                return true
            }
            MotionEvent.ACTION_UP -> {
                val dt = e.eventTime - downTime
                val moved = hypot(e.x - downX, e.y - downY)
                if (!pinch && dt < 280 && moved < 14f * dp) {
                    val doubleTap = e.eventTime - lastTapTime < 320 &&
                        hypot(e.x - lastTapX, e.y - lastTapY) < 32f * dp
                    if (doubleTap) {
                        mini.resetOrbit()
                        lastTapTime = 0L
                    } else {
                        lastTapTime = e.eventTime
                        lastTapX = e.x
                        lastTapY = e.y
                    }
                    performClick()
                }
                dragging = false
                pinch = false
                postInvalidateOnAnimation()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                dragging = false
                pinch = false
                return true
            }
        }
        return true
    }

    private val tagStrokeLocked = stroke(Color.rgb(34, 229, 139), 2.2f)
    private val tagStrokeSeed = stroke(Color.rgb(56, 189, 248), 2.0f)
    private val tagStrokeRaw = stroke(Color.rgb(245, 158, 11), 1.8f)
    private val tagCenterPaint = stroke(Color.WHITE, 1.8f, round = true)
    private val tagLabelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 11f * dp
        isFakeBoldText = true
        setShadowLayer(2f * dp, 0f, 0f, Color.BLACK)
    }
    private val tagPtsBuf = FloatArray(10) // 4 corners + center mapped to screen coords

    private fun drawTrackedTags(canvas: Canvas, ts: TagTracker.Snapshot) {
        val crossR = 5.5f * dp
        for (tag in ts.tags) {
            if (tag.corners.size < 8) continue
            for (i in 0 until 8) tagPtsBuf[i] = tag.corners[i]
            tagPtsBuf[8] = tag.centerX
            tagPtsBuf[9] = tag.centerY
            m.mapPoints(tagPtsBuf)

            val boxPaint = when (tag.mapState) {
                2 -> tagStrokeLocked
                1 -> tagStrokeSeed
                else -> tagStrokeRaw
            }
            // Quad outline in screen space (clean constant stroke width)
            for (i in 0 until 4) {
                val j = (i + 1) and 3
                canvas.drawLine(
                    tagPtsBuf[i * 2], tagPtsBuf[i * 2 + 1],
                    tagPtsBuf[j * 2], tagPtsBuf[j * 2 + 1],
                    boxPaint,
                )
            }
            // Exact projective center crosshair "+"
            val sx = tagPtsBuf[8]
            val sy = tagPtsBuf[9]
            canvas.drawLine(sx - crossR, sy, sx + crossR, sy, tagCenterPaint)
            canvas.drawLine(sx, sy - crossR, sx, sy + crossR, tagCenterPaint)

            // Upright ID badge above/beside center
            canvas.drawText("#${tag.id}", sx + 7f * dp, sy - 6f * dp, tagLabelPaint)
        }
    }

    private val targetCornerLaser = stroke(Color.rgb(34, 229, 139), 2.8f, round = true)
    private val targetCornerVio = stroke(Color.rgb(56, 189, 248), 2.5f, round = true)
    private val targetCubeDimLaser = stroke(Color.argb(175, 34, 229, 139), 1.8f, round = true)
    private val targetCubeDimVio = stroke(Color.argb(175, 56, 189, 248), 1.8f, round = true)
    private val targetFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(38, 34, 229, 139)
        style = Paint.Style.FILL
    }
    private val targetBadgeBg = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(195, 10, 14, 22)
        style = Paint.Style.FILL
    }
    private val targetPtsBuf = FloatArray(8)
    private val cubeScreenPts = FloatArray(16)
    private val cubeFootprintPath = Path()
    private val gizmoColors = intArrayOf(
        Color.rgb(255, 77, 94),   // X (Red)
        Color.rgb(34, 229, 139),  // Y (Green)
        Color.rgb(56, 189, 248),  // Z (Blue)
    )
    private val gizmoLetters = arrayOf("X", "Y", "Z")
    private val gizmoStemPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val gizmoDotFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val gizmoDotHalo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.argb(235, 10, 14, 22)
        strokeWidth = 2.2f * dp
    }
    private val gizmoDotActiveRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.WHITE
        strokeWidth = 2.4f * dp
    }
    private val gizmoResizeRing = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.rgb(250, 204, 21)
        strokeWidth = 3.2f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val gizmoTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(10, 14, 22)
        textSize = 11.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }

    private fun drawTrackedTarget(canvas: Canvas, u: TargetTracker3D.FrameUpdate, followAf: Boolean) {
        val activePaint = if (u.laserInTarget) targetCornerLaser else targetCornerVio
        val dimPaint = if (u.laserInTarget) targetCubeDimLaser else targetCubeDimVio
        targetFillPaint.color = if (u.laserInTarget) Color.argb(36, 34, 229, 139) else Color.argb(28, 56, 189, 248)

        val badgeAnchorCx: Float
        val badgeAnchorTop: Float
        val c3d = u.cornersPx
        if (c3d != null && c3d.size == 16) {
            // Draw the true 3D AR perspective wireframe Scan Box around the object!
            System.arraycopy(c3d, 0, cubeScreenPts, 0, 16)
            m.mapPoints(cubeScreenPts)

            // Translucent bottom face (floor footprint sitting on the table: corners 0-1-2-3)
            cubeFootprintPath.reset()
            cubeFootprintPath.moveTo(cubeScreenPts[0], cubeScreenPts[1])
            cubeFootprintPath.lineTo(cubeScreenPts[2], cubeScreenPts[3])
            cubeFootprintPath.lineTo(cubeScreenPts[4], cubeScreenPts[5])
            cubeFootprintPath.lineTo(cubeScreenPts[6], cubeScreenPts[7])
            cubeFootprintPath.close()
            canvas.drawPath(cubeFootprintPath, targetFillPaint)

            // Bottom ring (0-1-2-3), 4 vertical pillars (0-4, 1-5, 2-6, 3-7), top ring (4-5-6-7)
            fun edge(a: Int, b: Int, p: Paint) {
                canvas.drawLine(
                    cubeScreenPts[a * 2], cubeScreenPts[a * 2 + 1],
                    cubeScreenPts[b * 2], cubeScreenPts[b * 2 + 1],
                    p,
                )
            }
            for (i in 0 until 4) {
                val j = (i + 1) and 3
                edge(i, j, dimPaint)
                edge(i, i + 4, dimPaint)
                edge(i + 4, j + 4, activePaint)
            }

            // Draw draggable external X / Y / Z handle dots outside the +X, +Y, +Z faces.
            val gPx = u.gizmoAxesPx
            val gLen = u.gizmoStemLenM
            if (gizmoEditable && gPx != null && gPx.size == 12 && gLen != null && gLen.size == 3) {
                System.arraycopy(gPx, 0, gizmoScreenPts, 0, 12)
                m.mapPoints(gizmoScreenPts)
                System.arraycopy(gLen, 0, gizmoStemLens, 0, 3)
                gizmoScreenValid = true

                val fm = gizmoTextPaint.fontMetrics
                val textDy = -(fm.ascent + fm.descent) * 0.5f
                for (ax in 0 until 3) {
                    val rx = gizmoScreenPts[ax * 4]
                    val ry = gizmoScreenPts[ax * 4 + 1]
                    val dx = gizmoScreenPts[ax * 4 + 2]
                    val dy = gizmoScreenPts[ax * 4 + 3]
                    val active = ax == activeGizmoAxis
                    val col = gizmoColors[ax]

                    gizmoStemPaint.color = col
                    gizmoStemPaint.strokeWidth = (if (active) 3.6f else 2.2f) * dp
                    canvas.drawLine(rx, ry, dx, dy, gizmoStemPaint)

                    val dotR = (if (active) 15f else 12f) * dp
                    gizmoDotFill.color = col
                    canvas.drawCircle(dx, dy, dotR, gizmoDotFill)
                    canvas.drawCircle(dx, dy, dotR, if (active) gizmoDotActiveRing else gizmoDotHalo)

                    if (active && gizmoResizeMode) {
                        // Active RESIZE mode: glowing amber outer ring + "↔X" label + hint pill.
                        canvas.drawCircle(dx, dy, dotR + 4.5f * dp, gizmoResizeRing)
                        canvas.drawText("↔", dx, dy + textDy, gizmoTextPaint)
                        val modeTag = "RESIZE ${gizmoLetters[ax]}"
                        val mw = tagLabelPaint.measureText(modeTag)
                        val mpH = 5f * dp
                        val mh = 16f * dp
                        val mx0 = (dx - mw * 0.5f - mpH).coerceIn(4f * dp, (width - mw - mpH * 2f - 4f * dp).coerceAtLeast(4f * dp))
                        val my0 = (dy - dotR - mh - 9f * dp).coerceAtLeast(4f * dp)
                        canvas.drawRoundRect(mx0, my0, mx0 + mw + mpH * 2f, my0 + mh, 4f * dp, 4f * dp, targetBadgeBg)
                        canvas.drawText(modeTag, mx0 + mpH, my0 + mh - 4f * dp, tagLabelPaint)
                    } else {
                        canvas.drawText(gizmoLetters[ax], dx, dy + textDy, gizmoTextPaint)
                        if (active && gizmoHoldStill) {
                            // Live 0..3s circular progress ring counting up to Resize mode!
                            val elapsed = (SystemClock.uptimeMillis() - gizmoHoldDownMs).coerceAtLeast(0L)
                            val frac = (elapsed.toFloat() / GIZMO_RESIZE_HOLD_MS.toFloat()).coerceIn(0f, 1f)
                            val ringR = dotR + 5f * dp
                            gizmoArcRect.set(dx - ringR, dy - ringR, dx + ringR, dy + ringR)
                            canvas.drawArc(gizmoArcRect, -90f, 360f * frac, false, gizmoResizeRing)
                            if (frac < 1f) postInvalidateOnAnimation()
                        }
                    }
                }
            } else {
                gizmoScreenValid = false
            }

            var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            for (i in 0 until 8) {
                val sx = cubeScreenPts[i * 2]; val sy = cubeScreenPts[i * 2 + 1]
                if (sx < minX) minX = sx; if (sx > maxX) maxX = sx
                if (sy < minY) minY = sy
            }
            badgeAnchorCx = (minX + maxX) * 0.5f
            badgeAnchorTop = minY
        } else {
            gizmoScreenValid = false
            // Pre-VIO fallback: crisp 2D corner brackets until VIO promotes it to 3D wireframe
            targetPtsBuf[0] = u.boxLeftPx; targetPtsBuf[1] = u.boxTopPx
            targetPtsBuf[2] = u.boxRightPx; targetPtsBuf[3] = u.boxTopPx
            targetPtsBuf[4] = u.boxRightPx; targetPtsBuf[5] = u.boxBottomPx
            targetPtsBuf[6] = u.boxLeftPx; targetPtsBuf[7] = u.boxBottomPx
            m.mapPoints(targetPtsBuf)

            var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
            for (i in 0 until 4) {
                val sx = targetPtsBuf[i * 2]; val sy = targetPtsBuf[i * 2 + 1]
                if (sx < minX) minX = sx; if (sx > maxX) maxX = sx
                if (sy < minY) minY = sy; if (sy > maxY) maxY = sy
            }
            val bw = (maxX - minX).coerceAtLeast(32f * dp)
            val bh = (maxY - minY).coerceAtLeast(32f * dp)
            val cx = (minX + maxX) * 0.5f; val cy = (minY + maxY) * 0.5f
            val l = cx - bw * 0.5f; val t = cy - bh * 0.5f
            val r = cx + bw * 0.5f; val b = cy + bh * 0.5f
            canvas.drawRect(l, t, r, b, targetFillPaint)

            val arm = min(min(bw, bh) * 0.28f, 18f * dp)
            canvas.drawLine(l, t, l + arm, t, activePaint); canvas.drawLine(l, t, l, t + arm, activePaint)
            canvas.drawLine(r, t, r - arm, t, activePaint); canvas.drawLine(r, t, r, t + arm, activePaint)
            canvas.drawLine(r, b, r - arm, b, activePaint); canvas.drawLine(r, b, r, b - arm, activePaint)
            canvas.drawLine(l, b, l + arm, b, activePaint); canvas.drawLine(l, b, l, b - arm, activePaint)
            badgeAnchorCx = cx
            badgeAnchorTop = t
        }

        val distStr = if (u.distanceM.isFinite()) String.format(java.util.Locale.US, "%.0f cm", u.distanceM * 100.0) else "—"
        val ptsStr = if (u.laserInTargetCount > 0) " · ${u.laserInTargetCount} pts" else ""
        val kind = when {
            u.anchored3D && scanBoxLocked -> "LOCKED BOX ${u.boxDimsLabel}"
            u.anchored3D -> "3D BOX ${u.boxDimsLabel}"
            else -> "LOCK (move to anchor 3D)"
        }
        val afTag = if (followAf) " · AF" else ""
        val label = "$kind · $distStr$ptsStr$afTag"
        val tw = tagLabelPaint.measureText(label)
        val padH = 6f * dp
        val padV = 3f * dp
        val badgeH = 15f * dp + padV
        val by = (badgeAnchorTop - badgeH - 5f * dp).coerceAtLeast(4f * dp)
        val bx = (badgeAnchorCx - tw * 0.5f - padH).coerceIn(4f * dp, (width - tw - padH * 2f - 4f * dp).coerceAtLeast(4f * dp))
        canvas.drawRoundRect(bx, by, bx + tw + padH * 2f, by + badgeH, 5f * dp, 5f * dp, targetBadgeBg)
        canvas.drawText(label, bx + padH, by + badgeH - 4.5f * dp, tagLabelPaint)
    }

    private fun spacing(e: MotionEvent): Float {
        if (e.pointerCount < 2) return 1f
        return hypot(e.getX(0) - e.getX(1), e.getY(0) - e.getY(1))
    }

    companion object {
        private const val GIZMO_RESIZE_HOLD_MS = 3000L
    }
}
