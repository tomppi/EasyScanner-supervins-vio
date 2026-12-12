package com.rawmechatronics.easyscanner

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.DashPathEffect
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
    @Volatile var vioSurfaceCalibrator: VioSurfaceLaserCalibrator? = null
    @Volatile var showPlaneRefitMarks: Boolean = false
    @Volatile var laserAfTracker: LaserAfSpotTracker? = null
    /** When true (and [showAimCrosshair] is false), draws the center "Position laser here" AF crosshair. */
    @Volatile var showLaserAfCrosshair: Boolean = false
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
    /** When true, the 3D Scan Box is locked (pure registration volume; taps cannot move it). */
    @Volatile var scanBoxLocked: Boolean = false
    /** When true, draws a center aiming crosshair for capturing multi-view Rough Mesh points. */
    @Volatile var showAimCrosshair: Boolean = false
    /** True while Rough Mesh is actively auto-streaming views as the user orbits. */
    @Volatile var aimStreaming: Boolean = false
    /** Number of Rough Mesh views captured so far (`0..aimViewTarget`). */
    @Volatile var aimViewCount: Int = 0
    /** Target number of views for Rough Mesh capture. */
    @Volatile var aimViewTarget: Int = RoughMeshBuilder.STREAM_MAX_VIEWS
    /** Horizontal orbit coverage in degrees (`0..360`). */
    @Volatile var aimCoverageDeg: Int = 0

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
    private var activePointerId = MotionEvent.INVALID_POINTER_ID
    private var lastX = 0f
    private var lastY = 0f
    private var pinch = false
    private var pinchDist0 = 1f
    private var pinchZoom0 = 1f
    private var downX = 0f
    private var downY = 0f
    /** Live dual-camera preview snapshot shown during Full Rig Calibration (Wide corners + live UW PiP). */
    data class RigDualPreviewSnapshot(
        val showUwPip: Boolean,
        val uwBitmap: Bitmap?,
        val wideNormCorners: FloatArray,
        val uwNormCorners: FloatArray,
        val uwQuadCounts: IntArray,
        val uwMeanLuma: Int,
        val headerText: String,
        val footerText: String,
        val showEdgeGuides: Boolean,
        val uwDetected: Boolean,
    )

    /** Optional live Half-Ball Dome calibration HUD shown during Focus Curve or Full Rig Calibration. */
    @Volatile var domeGuide: DomeCoverageTracker.Snapshot? = null
    /** Optional live 3-ring Splat Dome coverage HUD shown in the bottom-left corner during Splat / Fusion Pass 1 capture. */
    @Volatile var splatDomeGuide: SplatDomeTracker.Snapshot? = null
    /** Optional live Ultrawide PiP + dual ChArUco corner overlay shown during Full Rig Calibration. */
    @Volatile var rigDualPreview: RigDualPreviewSnapshot? = null

    private val uwPipRect = RectF()
    private val uwImgRect = RectF()
    private val uwPipClipPath = Path()
    private var uwPipExpanded = false
    private val rotTmp = FloatArray(2)
    private val spDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 255, 190)
        style = Paint.Style.FILL
    }
    private val refitHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 6, 10, 18)
        style = Paint.Style.FILL
    }
    private val refitSurfacePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.FILL
    }
    private val refitOffPlanePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(190, 245, 158, 11)
        style = Paint.Style.FILL
    }
    private val refitAnchorPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.7f * dp
        strokeJoin = Paint.Join.MITER
    }
    private val refitLegendBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 8, 12, 22)
        style = Paint.Style.FILL
    }
    private val refitLegendBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.1f * dp
    }
    private val refitLegendTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(226, 232, 240)
        textSize = 10.5f * dp
        isFakeBoldText = true
    }
    private val refitLegendSubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(148, 163, 184)
        textSize = 9.5f * dp
    }
    private val refitLegendHintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(251, 191, 36)
        textSize = 9.2f * dp
        isFakeBoldText = true
    }
    private val refitBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.FILL
    }
    private val refitBadgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(6, 10, 18)
        textSize = 9.0f * dp
        isFakeBoldText = true
    }
    private val refitBinPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(30, 41, 59)
        style = Paint.Style.FILL
    }
    private val refitLegendRect = RectF()
    private val refitBadgeRect = RectF()
    private val refitBinRect = RectF()
    private val refitPtBuf = FloatArray(2)
    private val refitDiamondPath = Path()

    // Hoisted Live Laser AF center-spot crosshair paints & scratch buffers (zero per-frame allocs).
    private val laserAfPtBuf = FloatArray(2)
    private val laserAfSpanBuf = FloatArray(4)
    private val laserAfArcRect = RectF()
    private val laserAfBadgeRect = RectF()
    private val laserAfSpanPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 34, 229, 139)
        style = Paint.Style.STROKE
        strokeWidth = 4.5f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val laserAfHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(170, 6, 10, 18)
        style = Paint.Style.STROKE
        strokeWidth = 3.6f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val laserAfRingIdlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(200, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.6f * dp
        pathEffect = DashPathEffect(floatArrayOf(7f * dp, 5f * dp), 0f)
    }
    private val laserAfRingLockedPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(230, 34, 229, 139)
        style = Paint.Style.STROKE
        strokeWidth = 1.9f * dp
    }
    private val laserAfRingHoldPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 245, 158, 11)
        style = Paint.Style.STROKE
        strokeWidth = 1.6f * dp
    }
    private val laserAfJumpArcPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(250, 204, 21)
        style = Paint.Style.STROKE
        strokeWidth = 3.2f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val laserAfTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.8f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val laserAfReadHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 6, 10, 18)
        style = Paint.Style.FILL
    }
    private val laserAfReadDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val laserAfBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(195, 8, 12, 22)
        style = Paint.Style.FILL
    }
    private val laserAfBadgeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.1f * dp
    }
    private val laserAfBadgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(241, 245, 249)
        textSize = 9.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    private val rigWideHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(170, 8, 12, 20)
        style = Paint.Style.FILL
    }
    private val rigWideDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.FILL
    }
    private val uwBmpPaint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val uwWideFovDashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(120, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.1f * dp
        pathEffect = DashPathEffect(floatArrayOf(5f * dp, 4f * dp), 0f)
    }
    private val uwCardBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 8, 12, 20)
        style = Paint.Style.FILL
    }
    private val uwCardBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.5f * dp
    }
    private val uwWaitPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(148, 163, 184)
        textSize = 10f * dp
        textAlign = Paint.Align.CENTER
    }
    private val uwCornerPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.4f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val uwCornerHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 5, 10, 18)
        style = Paint.Style.FILL
    }
    private val uwCornerDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.FILL
    }
    private val uwHdrPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 9.0f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.LEFT
    }
    private val uwExpPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(148, 163, 184)
        textSize = 10f * dp
        textAlign = Paint.Align.RIGHT
    }
    private val uwFtrPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(203, 213, 225)
        textSize = 8.2f * dp
        textAlign = Paint.Align.CENTER
    }

    // Hoisted Half-Ball Dome HUD paints & scratch rects (zero per-frame allocations at 60 fps).
    private val domeCardRect = RectF()
    private val domeOvalOuter = RectF()
    private val domeBarRect = RectF()
    private val domeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(196, 8, 12, 20)
        style = Paint.Style.FILL
    }
    private val domeBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(180, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.3f * dp
    }
    private val domeTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(125, 211, 252)
        textSize = 9.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    private val domeFillEmpty = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(95, 51, 65, 85)
        style = Paint.Style.FILL
    }
    private val domeFillDone = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(175, 34, 197, 94)
        style = Paint.Style.FILL
    }
    private val domeFillTarget = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(135, 250, 204, 21)
        style = Paint.Style.FILL
    }
    private val domeLineStroke = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 148, 163, 184)
        style = Paint.Style.STROKE
        strokeWidth = 1.0f * dp
    }
    private val domeDotHalo = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(120, 253, 224, 71)
        style = Paint.Style.FILL
    }
    private val domeDotFill = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(254, 240, 138)
        style = Paint.Style.FILL
    }
    private val domeReadoutPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        textSize = 8.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.RIGHT
    }
    private val domeAxisLabels = arrayOf("P", "R", "Y", "M")
    private val domeBarBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.argb(120, 71, 85, 105) }
    private val domeBarFgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(34, 229, 139) }
    private val domeProgressFgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = Color.rgb(56, 189, 248) }
    private val domeAxisLblPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(203, 213, 225)
        textSize = 7.5f * dp
        textAlign = Paint.Align.CENTER
    }
    private val domeSubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(226, 232, 240)
        textSize = 8.2f * dp
        textAlign = Paint.Align.CENTER
    }

    // Hoisted 3D minimap paints & path.
    private val miniPath = Path()
    private val miniBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(168, 8, 10, 16)
        style = Paint.Style.FILL
    }
    private val miniGridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(64, 130, 170, 190)
        style = Paint.Style.STROKE
        strokeWidth = 1f
    }
    private val miniAxisPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * dp
    }
    private val miniPathPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(0, 210, 255)
        style = Paint.Style.STROKE
        strokeWidth = 2.2f * dp
        strokeCap = Paint.Cap.ROUND
        strokeJoin = Paint.Join.ROUND
    }
    private val miniDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 214, 74)
        style = Paint.Style.FILL
    }
    private val miniHeadPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(255, 214, 74)
        style = Paint.Style.STROKE
        strokeWidth = 2f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val miniBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(170, 0, 190, 255)
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * dp
    }
    private val miniTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(225, 0, 210, 255)
        textSize = 9f * dp
        isFakeBoldText = true
    }
    private val miniDistancePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(225, 235, 240, 250)
        textSize = 8.5f * dp
        isFakeBoldText = true
    }
    private val miniLivePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(90, 235, 140)
        textSize = 8.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.RIGHT
    }
    private val miniHintPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 210, 220, 235)
        textSize = 7.5f * dp
    }

    private var downTime = 0L
    private var lastTapTime = 0L
    private var lastTapX = 0f
    private var lastTapY = 0f

    override fun onDraw(canvas: Canvas) {
        val r = source?.latest()
        val fw = r?.get(FrameResult.H.FRAME_W) ?: 0f
        val fh = r?.get(FrameResult.H.FRAME_H) ?: 0f
        val hasFrame = r != null && fw > 0f && fh > 0f && width > 0 && height > 0
        val rot = ((sensorOrientation % 360) + 360) % 360
        if (hasFrame) {
            val rw = if (rot % 180 == 0) fw else fh
            val rh = if (rot % 180 == 0) fh else fw
            val s = minOf(width / rw, height / rh)
            if (s > 0f) {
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
                r!!.forEachLayer { kind, stride, count, offset ->
                    val paint = paints[kind] ?: return@forEachLayer
                    val base = paint.strokeWidth
                    paint.strokeWidth = base / s // widths are in screen pixels
                    if (stride == 4) canvas.drawLines(r.data, offset, count * 4, paint)
                    else if (stride == 2) canvas.drawPoints(r.data, offset, count * 2, paint)
                    paint.strokeWidth = base
                }
                canvas.restore()

                val ts = tagTracker?.takeIf { it.enabled }?.latest
                if (ts != null && !ts.isUltrawide && ts.tags.isNotEmpty()) {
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

                if (showAimCrosshair) {
                    drawAimCrosshair(canvas, fw, fh)
                } else if (showLaserAfCrosshair) {
                    drawLaserAfTarget(canvas)
                }

                if (showPlaneRefitMarks) {
                    val ov = vioSurfaceCalibrator?.lastOverlay
                    if (ov != null) {
                        drawPlaneRefitMarks(canvas, ov)
                    } else {
                        drawPlaneRefitWaitingPill(canvas)
                    }
                }

                val vs = vio
                if (vs != null) {
                    val kp = vs.lastKp
                    if (vs.spOverlay && kp != null) {
                        canvas.save()
                        canvas.concat(m)
                        val sx = fw / 640f
                        val sy = fh / 480f
                        val dotRadius = 2.5f * dp / s
                        var i = 0
                        while (i + 1 < kp.size) {
                            canvas.drawCircle(kp[i] * sx, kp[i + 1] * sy, dotRadius, spDotPaint)
                            i += 2
                        }
                        canvas.restore()
                    }
                }
            }
        }

        val dual = rigDualPreview
        if (dual != null) {
            drawRigWideCorners(canvas, dual, rot)
            if (dual.showUwPip) {
                drawRigUwPip(canvas, dual, rot)
            } else {
                uwPipRect.setEmpty()
            }
        } else {
            uwPipRect.setEmpty()
            uwPipExpanded = false
        }

        val dg = domeGuide
        val vs = vio
        val showMini = dg == null && hasFrame && vs != null && !hideMinimap
        if (dg != null) {
            miniRect.setEmpty()
            drawHalfBallDomeHud(canvas, dg)
        } else if (showMini) {
            if (!drawMiniMap3D(canvas, vs!!)) {
                miniRect.setEmpty()
            }
        } else {
            miniRect.setEmpty()
        }

        val sd = splatDomeGuide
        if (sd != null && dg == null) {
            drawSplatDomeHud(canvas, sd)
        }
    }

    /**
     * Draws converged VIO 3D landmarks (emerald = on flat surface, amber = off-plane) and saved
     * LighterGlue virtual-anchor 3D marks (cyan hollow diamonds) in screen space while refitting
     * the laser plane, plus a compact status/legend pill. Zero per-frame allocations.
     */
    private fun drawPlaneRefitMarks(canvas: Canvas, ov: VioSurfaceLaserCalibrator.RefitOverlay) {
        // 1. Saved LighterGlue virtual-anchor 3D marks (cyan hollow diamonds with dark halo).
        val ancPx = ov.anchorMarkPx
        val ancN = ov.anchorMarkCount
        val dR = 4.2f * dp
        val ancHaloR = 5.4f * dp
        var i = 0
        while (i < ancN && i * 2 + 1 < ancPx.size) {
            refitPtBuf[0] = ancPx[i * 2]
            refitPtBuf[1] = ancPx[i * 2 + 1]
            m.mapPoints(refitPtBuf)
            val sx = refitPtBuf[0]
            val sy = refitPtBuf[1]
            canvas.drawCircle(sx, sy, ancHaloR, refitHaloPaint)
            refitDiamondPath.rewind()
            refitDiamondPath.moveTo(sx, sy - dR)
            refitDiamondPath.lineTo(sx + dR, sy)
            refitDiamondPath.lineTo(sx, sy + dR)
            refitDiamondPath.lineTo(sx - dR, sy)
            refitDiamondPath.close()
            canvas.drawPath(refitDiamondPath, refitAnchorPaint)
            i++
        }

        // 2. Off-plane VIO 3D landmarks (dim amber dots).
        val offPx = ov.offPlanePx
        val offN = ov.offPlaneCount
        val offHaloR = 3.2f * dp
        val offR = 2.1f * dp
        i = 0
        while (i < offN && i * 2 + 1 < offPx.size) {
            refitPtBuf[0] = offPx[i * 2]
            refitPtBuf[1] = offPx[i * 2 + 1]
            m.mapPoints(refitPtBuf)
            val sx = refitPtBuf[0]
            val sy = refitPtBuf[1]
            canvas.drawCircle(sx, sy, offHaloR, refitHaloPaint)
            canvas.drawCircle(sx, sy, offR, refitOffPlanePaint)
            i++
        }

        // 3. Flat-surface VIO 3D inlier landmarks (bright emerald circles on top).
        val inPx = ov.surfaceInlierPx
        val inN = ov.surfaceInlierCount
        val inHaloR = 5.0f * dp
        val inR = 3.5f * dp
        i = 0
        while (i < inN && i * 2 + 1 < inPx.size) {
            refitPtBuf[0] = inPx[i * 2]
            refitPtBuf[1] = inPx[i * 2 + 1]
            m.mapPoints(refitPtBuf)
            val sx = refitPtBuf[0]
            val sy = refitPtBuf[1]
            canvas.drawCircle(sx, sy, inHaloR, refitHaloPaint)
            canvas.drawCircle(sx, sy, inR, refitSurfacePaint)
            i++
        }

        // 4. Compact diagnostic & depth-bin coverage HUD card near bottom-left of preview.
        val loc = java.util.Locale.US
        val lp = ov.lockedPlane
        val grade = lp?.qualityGrade()
        val badgeText: String? = when (grade) {
            AutoLaserPlane.QualityGrade.GOOD -> "GOOD"
            AutoLaserPlane.QualityGrade.FAIR -> "FAIR"
            AutoLaserPlane.QualityGrade.BAD -> "BAD"
            null -> if (ov.surfaceDetected) "SWEEP" else null
        }
        val accentColor = when (grade) {
            AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
            AutoLaserPlane.QualityGrade.FAIR -> Color.rgb(245, 158, 11)
            AutoLaserPlane.QualityGrade.BAD -> Color.rgb(239, 68, 68)
            null -> if (ov.surfaceDetected) Color.rgb(56, 189, 248) else Color.argb(190, 56, 189, 248)
        }
        val zRangeStr = if (ov.zMinMm.isFinite() && ov.zMaxMm.isFinite() && ov.zMaxMm > ov.zMinMm) {
            String.format(loc, "%.0f–%.0fcm", ov.zMinMm / 10.0, ov.zMaxMm / 10.0)
        } else {
            String.format(loc, "%.0fmm", ov.zSpanMm)
        }
        val line1 = when {
            lp != null -> String.format(
                loc,
                "B %.1fmm · Yaw %+.2f° · Roll %+.2f°",
                lp.baselineMm,
                lp.yawDeg,
                lp.rollDeg,
            )
            ov.surfaceDetected -> String.format(
                loc,
                "Flat ±%.1fmm · %d/%d bins · %s · Az %.0f°",
                ov.surfaceMadMm,
                ov.activeBins,
                ov.requiredBins,
                zRangeStr,
                ov.azimuthSpanDeg,
            )
            else -> {
                val why = when (ov.rejectReason) {
                    "motion_fast" -> " (move slower)"
                    "mad_high" -> " (surface not flat)"
                    "few_laser_px" -> " (laser not visible)"
                    "few_landmarks", "too_few_front" -> " (need textured surface)"
                    "not_2d_spread" -> " (need wider flat area)"
                    "grazing_view" -> " (face surface more squarely)"
                    else -> ""
                }
                "Aim at flat textured desk/wall · sweep 15–45 cm & rotate ≥75°$why"
            }
        }
        val line2 = if (lp != null) {
            val azPart = if (lp.azimuthSpanDeg.isFinite()) String.format(loc, " · Az %.0f°", lp.azimuthSpanDeg) else ""
            val deskPart = if (lp.deskMadMm.isFinite()) String.format(loc, " · Desk ±%.2fmm", lp.deskMadMm) else ""
            val errPart = if (lp.estErr30cmMm.isFinite()) String.format(loc, " · @30cm ±%.1fmm", lp.estErr30cmMm) else ""
            String.format(
                loc,
                "MAD %.2fmm · %s (%db)%s%s%s",
                lp.residualMadMm,
                zRangeStr,
                lp.activeBins,
                azPart,
                deskPart,
                errPart,
            )
        } else {
            String.format(
                loc,
                "Pts %d/%d · Frames %d · Target ≥200mm span, ≥9 bins & ≥75° rotate",
                ov.totalPoints,
                ov.requiredPoints,
                ov.framesAccepted,
            )
        }
        val line3: String? = if (lp != null) {
            val weak = lp.weakReasons()
            if (grade == AutoLaserPlane.QualityGrade.GOOD) {
                val sYaw = if (lp.sigmaYawDeg.isFinite()) String.format(loc, "σYaw %.2f°", lp.sigmaYawDeg) else ""
                val sRoll = if (lp.sigmaRollDeg.isFinite()) String.format(loc, " · σRoll %.2f°", lp.sigmaRollDeg) else ""
                val biasStr = if (lp.maxBinBiasMm.isFinite()) String.format(loc, " · Bias %.1fmm", lp.maxBinBiasMm) else ""
                "Ready to scan ($sYaw$sRoll$biasStr)"
            } else if (weak.isNotEmpty()) {
                "Keep sweeping: " + weak.take(3).joinToString(" · ")
            } else null
        } else null

        val padH = 10f * dp
        val padV = 7f * dp
        val rowGap = 13.5f * dp
        val badgePadX = 5f * dp
        val badgeW = if (badgeText != null) refitBadgeTextPaint.measureText(badgeText) + badgePadX * 2f + 6f * dp else 0f
        val bins = ov.binFill
        val showBinBar = bins.isNotEmpty()
        val binBarH = if (showBinBar) 13f * dp else 0f
        val line3H = if (line3 != null) rowGap else 0f
        val legendW = refitLegendSubPaint.measureText(
            "VIO flat ${ov.surfaceInlierCount}   LG marks ${ov.anchorMarkCount}   off ${ov.offPlaneCount}",
        ) + 34f * dp
        val w1 = badgeW + refitLegendTitlePaint.measureText(line1)
        val w2 = refitLegendSubPaint.measureText(line2)
        val w3 = if (line3 != null) refitLegendHintPaint.measureText(line3) else 0f
        val minBarW = if (showBinBar) 235f * dp else 0f
        val boxW = (maxOf(w1, w2, w3, legendW, minBarW) + padH * 2f).coerceAtMost(width - 24f * dp)
        val boxH = padV * 2f + 11f * dp + rowGap + line3H + binBarH + rowGap + 2f * dp
        val left = 12f * dp
        val bottom = height - 12f * dp
        refitLegendRect.set(left, bottom - boxH, left + boxW, bottom)
        refitLegendBorderPaint.color = accentColor
        canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBgPaint)
        canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBorderPaint)

        var yCursor = refitLegendRect.top + padV + 9.5f * dp
        var titleX = refitLegendRect.left + padH
        if (badgeText != null) {
            val bw = refitBadgeTextPaint.measureText(badgeText) + badgePadX * 2f
            refitBadgeRect.set(titleX, yCursor - 9.5f * dp, titleX + bw, yCursor + 2.2f * dp)
            refitBadgeBgPaint.color = accentColor
            canvas.drawRoundRect(refitBadgeRect, 3.5f * dp, 3.5f * dp, refitBadgeBgPaint)
            canvas.drawText(badgeText, titleX + badgePadX, yCursor - 0.8f * dp, refitBadgeTextPaint)
            titleX += bw + 6f * dp
        }
        canvas.drawText(line1, titleX, yCursor, refitLegendTitlePaint)

        yCursor += rowGap
        canvas.drawText(line2, refitLegendRect.left + padH, yCursor, refitLegendSubPaint)

        if (line3 != null) {
            yCursor += rowGap
            refitLegendHintPaint.color = when (grade) {
                AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
                AutoLaserPlane.QualityGrade.BAD -> Color.rgb(248, 113, 113)
                else -> Color.rgb(251, 191, 36)
            }
            canvas.drawText(line3, refitLegendRect.left + padH, yCursor, refitLegendHintPaint)
        }

        if (showBinBar) {
            yCursor += 5f * dp
            val labelLeft = "12cm"
            val labelRight = "56cm"
            val lw = refitLegendSubPaint.measureText(labelLeft) + 4f * dp
            val rw = refitLegendSubPaint.measureText(labelRight) + 4f * dp
            val barLeft = refitLegendRect.left + padH + lw
            val barRight = (refitLegendRect.right - padH - rw).coerceAtLeast(barLeft + 44f * dp)
            val barTop = yCursor
            val barBottom = yCursor + 7.5f * dp
            canvas.drawText(labelLeft, refitLegendRect.left + padH, barBottom - 0.5f * dp, refitLegendSubPaint)
            canvas.drawText(labelRight, barRight + 4f * dp, barBottom - 0.5f * dp, refitLegendSubPaint)
            val nBins = bins.size
            val gap = 1.5f * dp
            val cellW = ((barRight - barLeft) - gap * (nBins - 1)) / nBins.toFloat()
            for (b in 0 until nBins) {
                val fill = bins[b].coerceIn(0f, 1f)
                val bx = barLeft + b * (cellW + gap)
                refitBinRect.set(bx, barTop, bx + cellW, barBottom)
                refitBinPaint.color = when {
                    fill <= 0.01f -> Color.rgb(30, 41, 59)
                    fill < 0.35f -> Color.argb((140 + (fill * 300f).toInt()).coerceAtMost(240), 245, 158, 11)
                    else -> Color.argb((155 + (fill * 100f).toInt()).coerceAtMost(255), 34, 229, 139)
                }
                canvas.drawRoundRect(refitBinRect, 1.5f * dp, 1.5f * dp, refitBinPaint)
            }
            yCursor = barBottom + 1.5f * dp
        }

        // Draw colored swatches inline with legend counts on the bottom row.
        var cx = refitLegendRect.left + padH
        val cy = refitLegendRect.bottom - padV - 3.5f * dp
        val textY2 = refitLegendRect.bottom - padV
        // Green circle: VIO flat
        canvas.drawCircle(cx + 3.5f * dp, cy, 3.2f * dp, refitSurfacePaint)
        cx += 9.5f * dp
        val s1 = "VIO flat ${ov.surfaceInlierCount}"
        canvas.drawText(s1, cx, textY2, refitLegendSubPaint)
        cx += refitLegendSubPaint.measureText(s1) + 10f * dp
        // Cyan diamond: LighterGlue marks
        val mr = 3.5f * dp
        refitDiamondPath.rewind()
        refitDiamondPath.moveTo(cx + mr, cy - mr)
        refitDiamondPath.lineTo(cx + 2f * mr, cy)
        refitDiamondPath.lineTo(cx + mr, cy + mr)
        refitDiamondPath.lineTo(cx, cy)
        refitDiamondPath.close()
        canvas.drawPath(refitDiamondPath, refitAnchorPaint)
        cx += 2f * mr + 5f * dp
        val s2 = "LG marks ${ov.anchorMarkCount}"
        canvas.drawText(s2, cx, textY2, refitLegendSubPaint)
        cx += refitLegendSubPaint.measureText(s2) + 10f * dp
        // Amber dot: off-plane
        canvas.drawCircle(cx + 3f * dp, cy, 2.3f * dp, refitOffPlanePaint)
        cx += 8f * dp
        canvas.drawText("off ${ov.offPlaneCount}", cx, textY2, refitLegendSubPaint)
    }

    /** Shown on the preview while SuperVINS VIO is starting/initializing for plane refitting. */
    private fun drawPlaneRefitWaitingPill(canvas: Canvas) {
        val v = vio
        val line1 = when {
            v == null || !v.tracking -> "Starting SuperVINS VIO for plane refit…"
            !v.initialized -> "SuperVINS VIO initializing — move & tilt gently (>10°)"
            else -> "SuperVINS VIO active — aim at flat textured desk/wall"
        }
        val line2 = "Green = VIO flat surface · Cyan ◇ = LighterGlue marks"
        val padH = 10f * dp
        val padV = 7f * dp
        val w1 = refitLegendTitlePaint.measureText(line1)
        val w2 = refitLegendSubPaint.measureText(line2)
        val boxW = (maxOf(w1, w2) + padH * 2f).coerceAtMost(width - 24f * dp)
        val boxH = 38f * dp
        val left = 12f * dp
        val bottom = height - 12f * dp
        refitLegendRect.set(left, bottom - boxH, left + boxW, bottom)
        refitLegendBorderPaint.color = Color.argb(190, 245, 158, 11)
        canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBgPaint)
        canvas.drawRoundRect(refitLegendRect, 8f * dp, 8f * dp, refitLegendBorderPaint)
        canvas.drawText(line1, refitLegendRect.left + padH, refitLegendRect.top + padV + 9.5f * dp, refitLegendTitlePaint)
        canvas.drawText(line2, refitLegendRect.left + padH, refitLegendRect.bottom - padV, refitLegendSubPaint)
    }

    private fun rotateNormPoint(nx: Float, ny: Float, rot: Int, out: FloatArray) {
        when (rot) {
            90 -> { out[0] = 1f - ny; out[1] = nx }
            180 -> { out[0] = 1f - nx; out[1] = 1f - ny }
            270 -> { out[0] = ny; out[1] = 1f - nx }
            else -> { out[0] = nx; out[1] = ny }
        }
    }

    /** Draws live detected Wide ChArUco corners directly on the main Wide preview during Full Rig Calibration. */
    private fun drawRigWideCorners(canvas: Canvas, dual: RigDualPreviewSnapshot, rot: Int) {
        val pts = dual.wideNormCorners
        if (pts.size < 2 || width <= 0 || height <= 0) return
        val r = source?.latest()
        val fw = (r?.get(FrameResult.H.FRAME_W) ?: 0f).takeIf { it > 0f } ?: 1920f
        val fh = (r?.get(FrameResult.H.FRAME_H) ?: 0f).takeIf { it > 0f } ?: 1440f
        val rw = if (rot % 180 == 0) fw else fh
        val rh = if (rot % 180 == 0) fh else fw
        val s = minOf(width / rw, height / rh)
        val dx0 = (width - rw * s) * 0.5f
        val dy0 = (height - rh * s) * 0.5f
        val drawW = rw * s
        val drawH = rh * s

        var i = 0
        while (i + 1 < pts.size) {
            rotateNormPoint(pts[i], pts[i + 1], rot, rotTmp)
            val sx = dx0 + rotTmp[0] * drawW
            val sy = dy0 + rotTmp[1] * drawH
            canvas.drawCircle(sx, sy, 4.6f * dp, rigWideHaloPaint)
            canvas.drawCircle(sx, sy, 3.0f * dp, rigWideDotPaint)
            i += 2
        }
    }

    /**
     * Live Picture-in-Picture preview of the 120° Ultrawide camera in the bottom-left corner during
     * Full Rig Calibration so the user sees BOTH Wide (main view) and Ultrawide (PiP) simultaneously,
     * including live detected UW ChArUco corners, Wide's inner FOV box, and 4-corner edge targets.
     * Tap the card to toggle normal / enlarged size.
     */
    private fun drawRigUwPip(canvas: Canvas, dual: RigDualPreviewSnapshot, rot: Int) {
        val bmp = dual.uwBitmap
        if (width < 120 || height < 120) {
            uwPipRect.setEmpty()
            return
        }
        val margin = 10f * dp
        val domeW = min(width * 0.44f, 176f * dp)
        val aspect = if (bmp != null && bmp.width > 0 && bmp.height > 0) {
            bmp.width.toFloat() / bmp.height.toFloat()
        } else if (rot % 180 == 0) {
            4f / 3f
        } else {
            3f / 4f
        }
        val headerH = 18f * dp
        val footerH = 17f * dp
        val availCompactW = (width - domeW - 3f * margin).coerceAtLeast(116f * dp)
        val maxW = if (uwPipExpanded) {
            min(width * 0.64f, 260f * dp)
        } else {
            min(availCompactW, 174f * dp)
        }
        val maxImgH = if (uwPipExpanded) height * 0.56f else height * 0.36f
        var imgW = maxW
        var imgH = imgW / aspect
        if (imgH > maxImgH) {
            imgH = maxImgH
            imgW = imgH * aspect
        }
        val cardW = imgW
        val cardH = headerH + imgH + footerH
        val left = margin
        val top = (height - cardH - margin).coerceAtLeast(margin)
        uwPipRect.set(left, top, left + cardW, top + cardH)
        uwImgRect.set(left, top + headerH, left + imgW, top + headerH + imgH)
        val radius = 10f * dp

        uwCardBorderPaint.color = when {
            dual.uwDetected -> Color.argb(225, 34, 229, 139)
            dual.uwMeanLuma in 0..25 || dual.uwMeanLuma >= 215 -> Color.argb(225, 250, 204, 21)
            else -> Color.argb(180, 148, 163, 184)
        }

        // Clip rounded card interior so image & overlays stay crisp inside rounded corners.
        uwPipClipPath.reset()
        uwPipClipPath.addRoundRect(uwPipRect, radius, radius, Path.Direction.CW)
        canvas.save()
        canvas.clipPath(uwPipClipPath)
        canvas.drawRect(uwPipRect, uwCardBgPaint)

        if (bmp != null && !bmp.isRecycled) {
            canvas.drawBitmap(bmp, null, uwImgRect, uwBmpPaint)
        } else {
            canvas.drawText("Waiting for UW…", uwImgRect.centerX(), uwImgRect.centerY() + 3f * dp, uwWaitPaint)
        }

        // Dashed inner box (~55% x 55%) showing Wide's narrower 70° FOV inside UW's 120° frame.
        val insetX = uwImgRect.width() * 0.225f
        val insetY = uwImgRect.height() * 0.225f
        canvas.drawRect(
            uwImgRect.left + insetX,
            uwImgRect.top + insetY,
            uwImgRect.right - insetX,
            uwImgRect.bottom - insetY,
            uwWideFovDashPaint,
        )

        // Step 2 outer-edge 4-corner indicators: turn bright green as each UW outer quadrant collects >= 6 corners!
        if (dual.showEdgeGuides && dual.uwQuadCounts.size >= 4) {
            val arm = min(uwImgRect.width(), uwImgRect.height()) * 0.14f
            val pad = 5f * dp
            for (q in 0 until 4) {
                val repX = if ((q and 1) != 0) 0.75f else 0.25f
                val repY = if ((q and 2) != 0) 0.75f else 0.25f
                rotateNormPoint(repX, repY, rot, rotTmp)
                val isRight = rotTmp[0] >= 0.5f
                val isBottom = rotTmp[1] >= 0.5f
                val covered = dual.uwQuadCounts[q] >= 6
                uwCornerPaint.color = if (covered) Color.rgb(34, 229, 139) else Color.argb(170, 250, 204, 21)
                val cx = if (isRight) uwImgRect.right - pad else uwImgRect.left + pad
                val cy = if (isBottom) uwImgRect.bottom - pad else uwImgRect.top + pad
                val sx = if (isRight) -arm else arm
                val sy = if (isBottom) -arm else arm
                canvas.drawLine(cx, cy, cx + sx, cy, uwCornerPaint)
                canvas.drawLine(cx, cy, cx, cy + sy, uwCornerPaint)
            }
        }

        // Live detected UW ChArUco corners rendered directly on the UW image!
        val uPts = dual.uwNormCorners
        if (uPts.size >= 2) {
            var i = 0
            while (i + 1 < uPts.size) {
                rotateNormPoint(uPts[i], uPts[i + 1], rot, rotTmp)
                val px = uwImgRect.left + rotTmp[0] * uwImgRect.width()
                val py = uwImgRect.top + rotTmp[1] * uwImgRect.height()
                canvas.drawCircle(px, py, 3.6f * dp, uwCornerHaloPaint)
                canvas.drawCircle(px, py, 2.3f * dp, uwCornerDotPaint)
                i += 2
            }
        }

        // Header bar.
        uwHdrPaint.color = if (dual.uwDetected) Color.rgb(134, 239, 172) else Color.rgb(226, 232, 240)
        canvas.drawText(dual.headerText, left + 7f * dp, top + 12.5f * dp, uwHdrPaint)
        canvas.drawText(if (uwPipExpanded) "⤡" else "⤢", uwPipRect.right - 6f * dp, top + 13f * dp, uwExpPaint)

        // Footer bar.
        canvas.drawText(dual.footerText, uwPipRect.centerX(), uwPipRect.bottom - 5f * dp, uwFtrPaint)
        canvas.restore()

        canvas.drawRoundRect(uwPipRect, radius, radius, uwCardBorderPaint)
    }

    /**
     * Compact translucent Half-Ball (hemisphere) dome guide in the bottom-right corner so the user
     * can see which tilt angles around the flat board are covered while keeping the board in view.
     */
    private fun drawHalfBallDomeHud(canvas: Canvas, dg: DomeCoverageTracker.Snapshot) {
        val margin = 10f * dp
        val boxW = min(width * 0.44f, 176f * dp)
        val hasAxes = dg.axisProgress != null && dg.axisProgress.size >= 4
        val boxH = if (hasAxes) boxW + 34f * dp else boxW + 24f * dp
        val left = (width - boxW - margin).coerceAtLeast(margin)
        val top = (height - boxH - margin).coerceAtLeast(margin)
        domeCardRect.set(left, top, left + boxW, top + boxH)

        canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBgPaint)
        canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBorderPaint)

        val cx = domeCardRect.centerX()
        canvas.drawText(dg.title, cx, top + 13f * dp, domeTitlePaint)

        // Hemisphere disk centered below title.
        val domeR = (boxW * 0.35f).coerceAtLeast(28f * dp)
        val domeCy = top + 18f * dp + domeR + 4f * dp
        val innerR = domeR * 0.34f
        domeOvalOuter.set(cx - domeR, domeCy - domeR, cx + domeR, domeCy + domeR)

        // Draw 8 tilted half-ball wedges around the outer ring.
        for (i in 0 until 8) {
            val sector = 1 + i
            val startDeg = i * 45f - 22.5f
            val p = when {
                dg.sectorCounts.getOrElse(sector) { 0 } > 0 -> domeFillDone
                dg.targetSector == sector -> domeFillTarget
                else -> domeFillEmpty
            }
            canvas.drawArc(domeOvalOuter, startDeg, 45f, true, p)
            canvas.drawArc(domeOvalOuter, startDeg, 45f, true, domeLineStroke)
        }
        // Center overhead circle.
        val centerFill = when {
            dg.sectorCounts.getOrElse(0) { 0 } > 0 -> domeFillDone
            dg.targetSector == 0 -> domeFillTarget
            else -> domeFillEmpty
        }
        canvas.drawCircle(cx, domeCy, innerR, centerFill)
        canvas.drawCircle(cx, domeCy, innerR, domeLineStroke)
        // Outer dome rim.
        canvas.drawCircle(cx, domeCy, domeR, domeBorderPaint)

        // Live camera tilt dot on the half-ball.
        if (dg.boardVisible && dg.liveX.isFinite() && dg.liveY.isFinite()) {
            val dotX = cx + dg.liveX.coerceIn(-1f, 1f) * domeR * 0.92f
            val dotY = domeCy + dg.liveY.coerceIn(-1f, 1f) * domeR * 0.92f
            canvas.drawCircle(dotX, dotY, 7f * dp, domeDotHalo)
            canvas.drawCircle(dotX, dotY, 4f * dp, domeDotFill)
        }

        // Tilt readout inside top-right corner of the card.
        domeReadoutPaint.color = if (dg.boardVisible) Color.rgb(134, 239, 172) else Color.rgb(248, 113, 113)
        val tiltStr = if (dg.boardVisible && dg.liveTiltDeg.isFinite()) {
            String.format(java.util.Locale.US, "%.0f°", dg.liveTiltDeg)
        } else "—"
        canvas.drawText(tiltStr, domeCardRect.right - 6f * dp, top + 25f * dp, domeReadoutPaint)

        // Optional 4-axis excitation bars for Step 3 (6-DoF Camera-IMU motion).
        val axes = dg.axisProgress
        var textY = domeCy + domeR + 13f * dp
        if (axes != null && axes.size >= 4) {
            val barW = (boxW - 20f * dp) / 4f
            val barH = 5f * dp
            val barTop = domeCy + domeR + 6f * dp
            for (k in 0 until 4) {
                val bx = left + 10f * dp + k * barW + 2f * dp
                val bw = barW - 4f * dp
                domeBarRect.set(bx, barTop, bx + bw, barTop + barH)
                canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
                val fill = axes[k].coerceIn(0f, 1f)
                if (fill > 0.01f) {
                    domeBarRect.set(bx, barTop, bx + bw * fill, barTop + barH)
                    canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarFgPaint)
                }
                canvas.drawText(domeAxisLabels[k], bx + bw * 0.5f, barTop + barH + 8.5f * dp, domeAxisLblPaint)
            }
            textY = barTop + barH + 19f * dp
        } else {
            // Overall progress bar.
            val pLeft = left + 12f * dp
            val pRight = domeCardRect.right - 12f * dp
            val pTop = domeCy + domeR + 6f * dp
            domeBarRect.set(pLeft, pTop, pRight, pTop + 4f * dp)
            canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
            if (dg.progressFrac > 0.01f) {
                domeBarRect.set(pLeft, pTop, pLeft + (pRight - pLeft) * dg.progressFrac, pTop + 4f * dp)
                canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeProgressFgPaint)
            }
            textY = pTop + 14f * dp
        }

        canvas.drawText(dg.subtitle, cx, textY.coerceAtMost(domeCardRect.bottom - 5f * dp), domeSubPaint)
    }

    /**
     * Compact 3-ring + zenith Splat Dome coverage radar in the bottom-left corner (opposite
     * `fusionPreviewCard` in bottom-right) guiding full 360° × multi-elevation 3DGS capture.
     */
    private fun drawSplatDomeHud(canvas: Canvas, sd: SplatDomeTracker.Snapshot) {
        val margin = 10f * dp
        val boxW = min(width * 0.42f, 162f * dp)
        val hasTelem = sd.telemetry.isNotEmpty()
        val boxH = if (hasTelem) boxW + 30f * dp else boxW + 20f * dp
        val left = margin
        val top = (height - boxH - margin).coerceAtLeast(margin)
        domeCardRect.set(left, top, left + boxW, top + boxH)

        canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBgPaint)
        canvas.drawRoundRect(domeCardRect, 10f * dp, 10f * dp, domeBorderPaint)

        val cx = domeCardRect.centerX()
        canvas.drawText(sd.title, cx, top + 13f * dp, domeTitlePaint)

        val domeR = (boxW * 0.36f).coerceAtLeast(28f * dp)
        val domeCy = top + 18f * dp + domeR + 2f * dp
        val rLow = domeR
        val rMid = domeR * 0.72f
        val rHigh = domeR * 0.44f
        val rZenith = domeR * 0.19f

        fun drawRing(radius: Float, baseCell: Int) {
            domeOvalOuter.set(cx - radius, domeCy - radius, cx + radius, domeCy + radius)
            for (i in 0 until 8) {
                val cell = baseCell + i
                val startDeg = i * 45f - 22.5f
                val fill = when {
                    sd.cellCounts.getOrElse(cell) { 0 } > 0 -> domeFillDone
                    sd.targetCell == cell -> domeFillTarget
                    else -> domeFillEmpty
                }
                canvas.drawArc(domeOvalOuter, startDeg, 45f, true, fill)
                canvas.drawArc(domeOvalOuter, startDeg, 45f, true, domeLineStroke)
            }
        }

        // Paint outer -> inner so concentric rings cleanly nest with zero Path allocations.
        drawRing(rLow, 17)
        drawRing(rMid, 9)
        drawRing(rHigh, 1)

        val zenFill = when {
            sd.cellCounts.getOrElse(0) { 0 } > 0 -> domeFillDone
            sd.targetCell == 0 -> domeFillTarget
            else -> domeFillEmpty
        }
        canvas.drawCircle(cx, domeCy, rZenith, zenFill)
        canvas.drawCircle(cx, domeCy, rZenith, domeLineStroke)
        canvas.drawCircle(cx, domeCy, rHigh, domeLineStroke)
        canvas.drawCircle(cx, domeCy, rMid, domeLineStroke)
        canvas.drawCircle(cx, domeCy, rLow, domeBorderPaint)

        if (sd.poseValid && sd.liveX.isFinite() && sd.liveY.isFinite()) {
            val dotX = cx + sd.liveX.coerceIn(-1f, 1f) * domeR * 0.94f
            val dotY = domeCy + sd.liveY.coerceIn(-1f, 1f) * domeR * 0.94f
            canvas.drawCircle(dotX, dotY, 6.5f * dp, domeDotHalo)
            canvas.drawCircle(dotX, dotY, 3.8f * dp, domeDotFill)
        }

        domeReadoutPaint.color = if (sd.poseValid) Color.rgb(134, 239, 172) else Color.rgb(248, 113, 113)
        val readout = if (sd.poseValid && sd.liveElevDeg.isFinite()) {
            if (sd.liveDistM.isFinite()) {
                String.format(java.util.Locale.US, "%.0f° · %.0fcm", sd.liveElevDeg, sd.liveDistM * 100f)
            } else {
                String.format(java.util.Locale.US, "%.0f°", sd.liveElevDeg)
            }
        } else "—"
        canvas.drawText(readout, domeCardRect.right - 6f * dp, top + 24f * dp, domeReadoutPaint)

        val pLeft = left + 10f * dp
        val pRight = domeCardRect.right - 10f * dp
        val pTop = domeCy + domeR + 5f * dp
        domeBarRect.set(pLeft, pTop, pRight, pTop + 4f * dp)
        canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeBarBgPaint)
        if (sd.progressFrac > 0.01f) {
            domeBarRect.set(pLeft, pTop, pLeft + (pRight - pLeft) * sd.progressFrac.coerceIn(0f, 1f), pTop + 4f * dp)
            canvas.drawRoundRect(domeBarRect, 2f * dp, 2f * dp, domeProgressFgPaint)
        }
        val subY = pTop + 13.5f * dp
        canvas.drawText(sd.subtitle, cx, subY, domeSubPaint)
        if (hasTelem) {
            canvas.drawText(sd.telemetry, cx, (subY + 11f * dp).coerceAtMost(domeCardRect.bottom - 4f * dp), domeAxisLblPaint)
        }
    }

    /** Square minimap in the bottom-right corner of the preview. */
    private fun minimapRect(): RectF {
        val margin = 12f * dp
        val size = min(min(width * 0.46f, 200f * dp), height * 0.50f)
        miniRect.set(width - size - margin, height - size - margin, width - margin, height - margin)
        return miniRect
    }

    private fun drawMiniMap3D(canvas: Canvas, vs: VioRunner): Boolean {
        if (!vs.initialized) return false
        val pts = vs.trajectoryPoints()
        if (pts.size < 2 || !vs.trajectoryHasData()) return false   // no box, no empty map: absence means "not tracking yet"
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
        if (r.width() <= 1f) return false
        val cx = r.centerX()
        val cy = r.centerY()
        val size = r.width()

        // panel
        canvas.drawRect(r, miniBgPaint)

        canvas.save()
        canvas.clipRect(r)

        // ground grid on the floor below the path
        val step = mini.gridStep()
        val floorZ = mini.minZ - 0.04f * mini.radius
        val n = (mini.radius * 1.6f / step).toInt().coerceIn(2, 14)
        for (i in -n..n) {
            val x = mini.cx + i * step
            val y0 = mini.cy - n * step
            val y1 = mini.cy + n * step
            mini.project(x, y0, floorZ, size, proj); val ax = cx + proj[0]; val ay = cy + proj[1]
            mini.project(x, y1, floorZ, size, proj); val bx = cx + proj[0]; val by = cy + proj[1]
            canvas.drawLine(ax, ay, bx, by, miniGridPaint)
            val y = mini.cy + i * step
            val x0 = mini.cx - n * step
            val x1 = mini.cx + n * step
            mini.project(x0, y, floorZ, size, proj); val cxx = cx + proj[0]; val cyy = cy + proj[1]
            mini.project(x1, y, floorZ, size, proj); val dxx = cx + proj[0]; val dyy = cy + proj[1]
            canvas.drawLine(cxx, cyy, dxx, dyy, miniGridPaint)
        }

        // world axes at the floor centre: +X red, +Y green, +Z blue
        val axisLen = step * 2.2f
        fun axis(dx: Float, dy: Float, dz: Float, color: Int) {
            miniAxisPaint.color = color
            mini.project(mini.cx, mini.cy, floorZ, size, proj)
            val x0 = cx + proj[0]; val y0 = cy + proj[1]
            mini.project(mini.cx + dx, mini.cy + dy, floorZ + dz, size, proj)
            canvas.drawLine(x0, y0, cx + proj[0], cy + proj[1], miniAxisPaint)
        }
        axis(axisLen, 0f, 0f, Color.argb(200, 255, 96, 96))
        axis(0f, axisLen, 0f, Color.argb(200, 96, 230, 110))
        axis(0f, 0f, axisLen, Color.argb(200, 110, 150, 255))

        // tracked path
        miniPath.reset()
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
                miniPath.moveTo(x, y)
                started = true
            } else {
                miniPath.lineTo(x, y)
            }
            prevPX = lastPX; prevPY = lastPY
            lastPX = x; lastPY = y
            haveLast = true
        }
        canvas.drawPath(miniPath, miniPathPaint)

        // current position and heading
        if (haveLast) {
            canvas.drawCircle(lastPX, lastPY, 3.6f * dp, miniDotPaint)
            if (hypot(lastPX - prevPX, lastPY - prevPY) > 1f) {
                val dx = lastPX - prevPX
                val dy = lastPY - prevPY
                val len = hypot(dx, dy)
                canvas.drawLine(lastPX, lastPY, lastPX + dx / len * 10f * dp, lastPY + dy / len * 10f * dp, miniHeadPaint)
            }
        }
        canvas.restore()

        // border and captions
        canvas.drawRect(r, miniBorderPaint)
        canvas.drawText("3D MAP", r.left + 6f * dp, r.top + 12f * dp, miniTitlePaint)
        canvas.drawText(
            String.format(java.util.Locale.US, "%.0f mm path  ·  %.0f mm net", vs.traveledMeters() * 1000.0, vs.netMeters() * 1000.0),
            r.left + 6f * dp, r.top + 23f * dp, miniDistancePaint)
        if (vs.poseIsLive()) {
            canvas.drawText("TRACKING", r.right - 6f * dp, r.top + 12f * dp, miniLivePaint)
        }
        canvas.drawText("drag · pinch · double-tap re-align", r.left + 6f * dp, r.bottom - 6f * dp, miniHintPaint)
        return true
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
        val inMini = !hideMinimap && domeGuide == null && !miniRect.isEmpty && miniRect.contains(e.x, e.y)
        if (e.actionMasked == MotionEvent.ACTION_DOWN) {
            // Tap the live Ultrawide PiP during Full Rig Calibration to toggle compact / enlarged size.
            if (rigDualPreview != null && !uwPipRect.isEmpty && uwPipRect.contains(e.x, e.y)) {
                uwPipExpanded = !uwPipExpanded
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                postInvalidateOnAnimation()
                return true
            }
            // Offer touch to the 3D XYZ handle dots FIRST so dragging an axis dot never gets
            // stolen by tap-to-place or pinch!
            val hitAxis = hitGizmoAxis(e.x, e.y)
            if (hitAxis >= 0) {
                activeGizmoAxis = hitAxis
                activePointerId = e.getPointerId(0)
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
                activePointerId = e.getPointerId(0)
                previewTapPending = false
                previewPinchActive = false
                downX = e.x
                downY = e.y
                lastX = e.x
                lastY = e.y
                downTime = e.eventTime
                return true
            }
            if (onPreviewTap != null || onPreviewDoubleTap != null || onPreviewPinchScale != null) {
                previewTapPending = true
                previewPinchActive = false
                activePointerId = e.getPointerId(0)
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
                    val idx = e.findPointerIndex(activePointerId)
                    if (idx < 0) return true
                    val px = e.getX(idx)
                    val py = e.getY(idx)
                    if (gizmoHoldStill && !gizmoResizeMode) {
                        // Allow small natural thumb jitter (14 dp) while holding still for 3 seconds.
                        if (hypot(px - downX, py - downY) <= 14f * dp) {
                            lastX = px
                            lastY = py
                            postInvalidateOnAnimation()
                            return true
                        }
                        // Moved intentionally before 3 s -> cancel hold timer and switch to Move drag.
                        gizmoHoldStill = false
                        removeCallbacks(gizmoHoldRunnable)
                    }
                    val mx = px - lastX
                    val my = py - lastY
                    lastX = px
                    lastY = py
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
                MotionEvent.ACTION_POINTER_UP -> {
                    val upIdx = e.actionIndex
                    if (e.getPointerId(upIdx) == activePointerId) {
                        val newIdx = if (upIdx == 0) 1 else 0
                        if (newIdx < e.pointerCount) {
                            activePointerId = e.getPointerId(newIdx)
                            lastX = e.getX(newIdx)
                            lastY = e.getY(newIdx)
                            if (gizmoHoldStill && !gizmoResizeMode) {
                                gizmoHoldStill = false
                                removeCallbacks(gizmoHoldRunnable)
                            }
                        }
                    }
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    removeCallbacks(gizmoHoldRunnable)
                    activeGizmoAxis = -1
                    activePointerId = MotionEvent.INVALID_POINTER_ID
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
                    } else if (previewTapPending) {
                        val idx = e.findPointerIndex(activePointerId).takeIf { it >= 0 } ?: 0
                        if (hypot(e.getX(idx) - downX, e.getY(idx) - downY) > 18f * dp) {
                            previewTapPending = false
                        }
                    }
                }
                MotionEvent.ACTION_POINTER_UP -> {
                    if (e.pointerCount - 1 < 2) {
                        previewPinchActive = false
                    } else if (previewPinchActive) {
                        previewPinchLastDist = spacingExcluding(e, e.actionIndex).coerceAtLeast(1f)
                    }
                }
                MotionEvent.ACTION_UP -> {
                    val idx = e.findPointerIndex(activePointerId).takeIf { it >= 0 } ?: 0
                    val upX = e.getX(idx)
                    val upY = e.getY(idx)
                    val dt = e.eventTime - downTime
                    val moved = hypot(upX - downX, upY - downY)
                    val wasTap = previewTapPending
                    previewTapPending = false
                    previewPinchActive = false
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                    if (wasTap && dt < 320 && moved < 18f * dp) {
                        val isDouble = e.eventTime - lastPreviewTapTime < 340 &&
                            hypot(upX - lastPreviewTapX, upY - lastPreviewTapY) < 48f * dp
                        if (isDouble && targetTracker?.isLocked == true && onPreviewDoubleTap != null) {
                            lastPreviewTapTime = 0L
                            onPreviewDoubleTap?.invoke()
                        } else {
                            lastPreviewTapTime = e.eventTime
                            lastPreviewTapX = upX
                            lastPreviewTapY = upY
                            if (onPreviewTap != null && m.invert(invM)) {
                                tapBuf[0] = upX
                                tapBuf[1] = upY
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
                    activePointerId = MotionEvent.INVALID_POINTER_ID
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
                    val idx = e.findPointerIndex(activePointerId)
                    if (idx >= 0) {
                        val px = e.getX(idx)
                        val py = e.getY(idx)
                        mini.markUserRotated()
                        mini.orbit(px - lastX, py - lastY, dp)
                        lastX = px
                        lastY = py
                    }
                }
                postInvalidateOnAnimation()
                return true
            }
            MotionEvent.ACTION_POINTER_UP -> {
                val upIdx = e.actionIndex
                val upId = e.getPointerId(upIdx)
                if (e.pointerCount - 1 < 2) {
                    pinch = false
                    val remIdx = if (upIdx == 0) 1 else 0
                    if (remIdx < e.pointerCount) {
                        activePointerId = e.getPointerId(remIdx)
                        lastX = e.getX(remIdx)
                        lastY = e.getY(remIdx)
                    }
                } else {
                    if (upId == activePointerId) {
                        val newIdx = if (upIdx == 0) 1 else 0
                        if (newIdx < e.pointerCount) {
                            activePointerId = e.getPointerId(newIdx)
                            lastX = e.getX(newIdx)
                            lastY = e.getY(newIdx)
                        }
                    }
                    pinchDist0 = spacingExcluding(e, upIdx).coerceAtLeast(1f)
                    pinchZoom0 = mini.zoom
                }
                return true
            }
            MotionEvent.ACTION_UP -> {
                val idx = e.findPointerIndex(activePointerId).takeIf { it >= 0 } ?: 0
                val upX = e.getX(idx)
                val upY = e.getY(idx)
                val dt = e.eventTime - downTime
                val moved = hypot(upX - downX, upY - downY)
                if (!pinch && dt < 280 && moved < 14f * dp) {
                    val doubleTap = e.eventTime - lastTapTime < 320 &&
                        hypot(upX - lastTapX, upY - lastTapY) < 32f * dp
                    if (doubleTap) {
                        mini.resetOrbit()
                        lastTapTime = 0L
                    } else {
                        lastTapTime = e.eventTime
                        lastTapX = upX
                        lastTapY = upY
                    }
                    performClick()
                }
                dragging = false
                pinch = false
                activePointerId = MotionEvent.INVALID_POINTER_ID
                postInvalidateOnAnimation()
                return true
            }
            MotionEvent.ACTION_CANCEL -> {
                dragging = false
                pinch = false
                activePointerId = MotionEvent.INVALID_POINTER_ID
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
    private val roughMeshDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(145, 56, 189, 248)
        style = Paint.Style.FILL
    }
    private val roughSliceDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 250, 204, 21)
        style = Paint.Style.FILL
    }
    private val roughSliceHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(140, 245, 158, 11)
        style = Paint.Style.STROKE
        strokeWidth = 2.0f * dp
    }
    private val aimHaloPaint = stroke(Color.argb(185, 8, 12, 20), 3.6f, round = true)
    private val aimStrokePaint = stroke(Color.argb(230, 56, 189, 248), 1.8f, round = true)
    private val aimActiveStrokePaint = stroke(Color.argb(240, 250, 204, 21), 2.0f, round = true)
    private val aimDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.FILL
    }
    private val aimCenterPt = FloatArray(2)
    private var meshScreenPts = FloatArray(0)
    private var sliceScreenPts = FloatArray(0)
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

    private fun drawAimCrosshair(canvas: Canvas, fw: Float, fh: Float) {
        aimCenterPt[0] = fw * 0.5f
        aimCenterPt[1] = fh * 0.5f
        m.mapPoints(aimCenterPt)
        val cx = aimCenterPt[0]
        val cy = aimCenterPt[1]
        val rInner = 8f * dp
        val rOuter = 22f * dp
        val ringR = 16f * dp
        val strokeP = if (aimStreaming || aimViewCount > 0) aimActiveStrokePaint else aimStrokePaint

        // Subtle dark halo + crisp open-center reticle ticks
        canvas.drawCircle(cx, cy, ringR, aimHaloPaint)
        canvas.drawLine(cx - rOuter, cy, cx - rInner, cy, aimHaloPaint)
        canvas.drawLine(cx + rInner, cy, cx + rOuter, cy, aimHaloPaint)
        canvas.drawLine(cx, cy - rOuter, cx, cy - rInner, aimHaloPaint)
        canvas.drawLine(cx, cy + rInner, cx, cy + rOuter, aimHaloPaint)

        canvas.drawCircle(cx, cy, ringR, strokeP)
        canvas.drawLine(cx - rOuter, cy, cx - rInner, cy, strokeP)
        canvas.drawLine(cx + rInner, cy, cx + rOuter, cy, strokeP)
        canvas.drawLine(cx, cy - rOuter, cx, cy - rInner, strokeP)
        canvas.drawLine(cx, cy + rInner, cx, cy + rOuter, strokeP)
        canvas.drawCircle(cx, cy, 2.2f * dp, aimDotPaint)

        // Compact aim / stream progress badge directly beneath the reticle
        val tag = when {
            aimStreaming && aimViewCount >= 2 && aimCoverageDeg > 0 ->
                "STREAM ${aimViewCount}v · ${aimCoverageDeg}°"
            aimStreaming && aimViewCount > 0 ->
                "STREAM ${aimViewCount}v · ORBIT"
            aimStreaming ->
                "STREAM · AIM OBJECT"
            aimViewCount > 0 ->
                "MESH ${aimViewCount}/${aimViewTarget.coerceAtLeast(2)}"
            else ->
                "AIM CENTER"
        }
        val tw = tagLabelPaint.measureText(tag)
        val padH = 5f * dp
        val padV = 2.5f * dp
        val bh = 13f * dp + padV
        val bx = cx - tw * 0.5f - padH
        val by = cy + rOuter + 6f * dp
        canvas.drawRoundRect(bx, by, bx + tw + padH * 2f, by + bh, 4f * dp, 4f * dp, targetBadgeBg)
        canvas.drawText(tag, bx + padH, by + bh - 3.5f * dp, tagLabelPaint)
    }

    /**
     * Draws a floating Laser AF target reticle directly on top of the detected **object break**
     * along the live laser line (follows the laser naturally as the phone tilts), plus a subtle
     * segment highlight and an amber countdown arc whenever the large-jump hold delay is blocking
     * a sudden jump to a background wall. Zero per-frame allocations.
     */
    private fun drawLaserAfTarget(canvas: Canvas) {
        val hud = laserAfTracker?.hudState ?: return
        if (!hud.hasLaser || !hud.readU.isFinite() || !hud.readV.isFinite()) return

        laserAfPtBuf[0] = hud.readU
        laserAfPtBuf[1] = hud.readV
        m.mapPoints(laserAfPtBuf)
        val rx = laserAfPtBuf[0]
        val ry = laserAfPtBuf[1]
        if (!rx.isFinite() || !ry.isFinite()) return

        val isObject = hud.mode == LaserAfSpotTracker.DetectionMode.OBJECT_BREAK
        val ringR = (if (isObject) 20f else 14f) * dp
        val tickOuter = ringR + 6f * dp
        val tickInner = (ringR - 6f * dp).coerceAtLeast(6f * dp)

        val accentColor = when {
            hud.holdingJump -> Color.rgb(250, 204, 21)
            isObject -> Color.rgb(34, 229, 139)
            else -> Color.rgb(56, 189, 248)
        }
        laserAfTickPaint.color = accentColor
        laserAfReadDotPaint.color = accentColor
        laserAfBadgeBorderPaint.color = accentColor

        // Subtle emerald glow spanning the detected object break along the laser line.
        if (isObject && !hud.holdingJump &&
            hud.spanU0.isFinite() && hud.spanV0.isFinite() &&
            hud.spanU1.isFinite() && hud.spanV1.isFinite()
        ) {
            laserAfSpanBuf[0] = hud.spanU0
            laserAfSpanBuf[1] = hud.spanV0
            laserAfSpanBuf[2] = hud.spanU1
            laserAfSpanBuf[3] = hud.spanV1
            m.mapPoints(laserAfSpanBuf)
            val dx = laserAfSpanBuf[2] - laserAfSpanBuf[0]
            val dy = laserAfSpanBuf[3] - laserAfSpanBuf[1]
            if (dx * dx + dy * dy >= (8f * dp) * (8f * dp)) {
                canvas.drawLine(
                    laserAfSpanBuf[0], laserAfSpanBuf[1],
                    laserAfSpanBuf[2], laserAfSpanBuf[3],
                    laserAfSpanPaint,
                )
            }
        }

        // High-contrast dark halo + open-center floating target reticle on the laser read point.
        canvas.drawLine(rx - tickOuter, ry, rx - tickInner, ry, laserAfHaloPaint)
        canvas.drawLine(rx + tickInner, ry, rx + tickOuter, ry, laserAfHaloPaint)
        canvas.drawLine(rx, ry - tickOuter, rx, ry - tickInner, laserAfHaloPaint)
        canvas.drawLine(rx, ry + tickInner, rx, ry + tickOuter, laserAfHaloPaint)

        val ringPaint = when {
            hud.holdingJump -> laserAfRingHoldPaint
            isObject -> laserAfRingLockedPaint
            else -> laserAfRingIdlePaint
        }
        canvas.drawCircle(rx, ry, ringR, ringPaint)

        canvas.drawLine(rx - tickOuter, ry, rx - tickInner, ry, laserAfTickPaint)
        canvas.drawLine(rx + tickInner, ry, rx + tickOuter, ry, laserAfTickPaint)
        canvas.drawLine(rx, ry - tickOuter, rx, ry - tickInner, laserAfTickPaint)
        canvas.drawLine(rx, ry + tickInner, rx, ry + tickOuter, laserAfTickPaint)
        canvas.drawCircle(rx, ry, 3.6f * dp, laserAfReadHaloPaint)
        canvas.drawCircle(rx, ry, 2.1f * dp, laserAfReadDotPaint)

        // Radial amber progress arc when holding back a sudden large depth jump (e.g. 25 -> 50 cm).
        if (hud.holdingJump && hud.jumpProgress > 0.01f) {
            laserAfArcRect.set(rx - ringR, ry - ringR, rx + ringR, ry + ringR)
            canvas.drawArc(laserAfArcRect, -90f, 360f * hud.jumpProgress, false, laserAfJumpArcPaint)
        }

        // Compact floating pill right beneath the reticle (clamped cleanly inside preview bounds).
        val label = when {
            hud.holdingJump && hud.focusCm > 0 && hud.pendingCm > 0 ->
                if (isObject) "HOLD ${hud.focusCm}→${hud.pendingCm} cm"
                else "HOLD ${hud.focusCm}→${hud.pendingCm} cm · FLAT"
            isObject && hud.focusCm > 0 ->
                "OBJ AF · ${hud.focusCm} cm"
            hud.focusCm > 0 ->
                "FLAT · ${hud.focusCm} cm"
            else ->
                "LASER AF"
        }
        val tw = laserAfBadgeTextPaint.measureText(label)
        val padH = 8f * dp
        val bh = 18f * dp
        val bw = tw + padH * 2f
        val bx = (rx - bw * 0.5f).coerceIn(8f * dp, (width - bw - 8f * dp).coerceAtLeast(8f * dp))
        val by = (ry + tickOuter + 6f * dp).coerceIn(8f * dp, (height - bh - 8f * dp).coerceAtLeast(8f * dp))
        laserAfBadgeRect.set(bx, by, bx + bw, by + bh)
        canvas.drawRoundRect(laserAfBadgeRect, 9f * dp, 9f * dp, laserAfBadgeBgPaint)
        canvas.drawRoundRect(laserAfBadgeRect, 9f * dp, 9f * dp, laserAfBadgeBorderPaint)
        canvas.drawText(label, bx + bw * 0.5f, by + bh - 5.2f * dp, laserAfBadgeTextPaint)
    }

    private fun drawTrackedTarget(canvas: Canvas, u: TargetTracker3D.FrameUpdate, followAf: Boolean) {
        val rm = targetTracker?.roughMesh
        val slice = targetTracker?.latestMeshSlice
        if (slice != null && slice.meshPreviewCount > 0) {
            val need = slice.meshPreviewCount * 2
            if (meshScreenPts.size < need) meshScreenPts = FloatArray(need)
            System.arraycopy(slice.meshPreviewPx, 0, meshScreenPts, 0, need)
            m.mapPoints(meshScreenPts, 0, meshScreenPts, 0, slice.meshPreviewCount)
            val dotR = 2.1f * dp
            for (i in 0 until slice.meshPreviewCount) {
                canvas.drawCircle(meshScreenPts[i * 2], meshScreenPts[i * 2 + 1], dotR, roughMeshDotPaint)
            }
        }
        if (slice != null && slice.onLaserPlane && slice.sliceCount > 0) {
            val need = slice.sliceCount * 2
            if (sliceScreenPts.size < need) sliceScreenPts = FloatArray(need)
            System.arraycopy(slice.slicePtsPx, 0, sliceScreenPts, 0, need)
            m.mapPoints(sliceScreenPts, 0, sliceScreenPts, 0, slice.sliceCount)
            val sR = 3.2f * dp
            for (i in 0 until slice.sliceCount) {
                val sx = sliceScreenPts[i * 2]
                val sy = sliceScreenPts[i * 2 + 1]
                canvas.drawCircle(sx, sy, sR + 1.5f * dp, roughSliceHaloPaint)
                canvas.drawCircle(sx, sy, sR, roughSliceDotPaint)
            }
        }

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

        val activeDistM = if (slice != null && slice.valid && slice.surfaceDepthM.isFinite()) {
            slice.surfaceDepthM
        } else {
            u.distanceM
        }
        val distStr = if (activeDistM.isFinite()) String.format(java.util.Locale.US, "%.0f cm", activeDistM * 100.0) else "—"
        val sliceTag = when {
            slice != null && slice.liveLaserTrimmed -> " · Mesh+Laser"
            slice != null && slice.onLaserPlane -> " · Laser Slice"
            rm != null -> " · Front"
            u.laserInTargetCount > 0 -> " · ${u.laserInTargetCount} pts"
            else -> ""
        }
        val kind = when {
            rm != null && scanBoxLocked -> "MESH ${rm.viewCount}v ${u.boxDimsLabel}"
            rm != null -> "MESH ${rm.viewCount}/${aimViewTarget} ${u.boxDimsLabel}"
            u.anchored3D && scanBoxLocked -> "LOCKED BOX ${u.boxDimsLabel}"
            u.anchored3D -> "3D BOX ${u.boxDimsLabel}"
            else -> "LOCK (move to anchor 3D)"
        }
        val tagBadge = tagTracker?.takeIf { it.enabled }?.let { tt ->
            val ts = tt.latest
            when {
                ts == null -> " · 0T"
                ts.isHybridLocked || ts.poseSource == TagTracker.POSE_SRC_TAGS_ONLY -> {
                    val vis = ts.visibleMappedTags.coerceAtLeast(ts.visibleTags)
                    val uwNote = if (ts.isUltrawide) " UW" else ""
                    " · ${vis}T$uwNote✓"
                }
                ts.totalMappedTags > 0 -> " · ${ts.totalMappedTags}T~"
                ts.visibleTags > 0 -> " · ${ts.visibleTags}T…"
                else -> " · 0T"
            }
        } ?: ""
        val label = "$kind · $distStr$sliceTag$tagBadge"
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

    private fun spacingExcluding(e: MotionEvent, skipIdx: Int): Float {
        var i0 = -1
        var i1 = -1
        for (i in 0 until e.pointerCount) {
            if (i == skipIdx) continue
            if (i0 < 0) i0 = i else { i1 = i; break }
        }
        if (i0 < 0 || i1 < 0) return 1f
        return hypot(e.getX(i0) - e.getX(i1), e.getY(i0) - e.getY(i1))
    }

    companion object {
        private const val GIZMO_RESIZE_HOLD_MS = 3000L
    }
}
