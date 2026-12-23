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
import kotlin.math.abs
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
    @Volatile var vioOrbitCalibrator: VioOrbitLaserCalibrator? = null
    @Volatile var boardFreePlaneMode: AppSettings.BoardFreePlaneMode = AppSettings.BoardFreePlaneMode.DISTANCE_SWEEP
    @Volatile var showPlaneRefitMarks: Boolean = false
    @Volatile var vioMemoryOverlay: VioMemoryOverlay? = null
    @Volatile var showVioMemoryPoints: Boolean = false
    @Volatile var laserAfTracker: LaserAfSpotTracker? = null
    /** Read-only live laser-plane drift monitor; renders a compact warning pill ONLY while WARN during recording. */
    @Volatile var liveLaserDriftMonitor: LiveLaserDriftMonitor? = null
    /** When true (and [showAimCrosshair] is false), draws the center "Position laser here" AF crosshair. */
    @Volatile var showLaserAfCrosshair: Boolean = false
    /** When true (during laser alignment/calibration), draws live laser-line straightness guide + angle pill. */
    @Volatile var showLaserStraightness: Boolean = false
    /** True when the active device uses a Wide+Ultrawide stereo rig (flags parallel stereo-axis stripes). */
    @Volatile var hasStereoRigForStraightness: Boolean = false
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
    /** When true, shows the adjustable viewfinder tracking square reserving the configured share of VIO points inside. */
    @Volatile var trackRoiEnabled: Boolean = false
    /** Target percentage (30..95) of VIO tracking points reserved inside the adjustable tracking box. */
    @Volatile var trackRoiQuotaPct: Int = 70
    /** Square center X in preview-rect normalized coordinates (`0..1`). */
    @Volatile var trackRoiCenterX: Float = 0.5f
    /** Square center Y in preview-rect normalized coordinates (`0..1`). */
    @Volatile var trackRoiCenterY: Float = 0.5f
    /** Square side length as a fraction of `min(previewW, previewH)` (`0.18..0.92`). */
    @Volatile var trackRoiSizeFrac: Float = 0.55f
    /** Called continuously while moving/resizing (and on first frame) with normalized Wide sensor coords `(nx0, ny0, nx1, ny1)`. */
    var onTrackRoiLiveChanged: ((Float, Float, Float, Float) -> Unit)? = null
    /** Called on drag release to persist `(cx, cy, sizeFrac)` plus mapped Wide sensor coords `(nx0, ny0, nx1, ny1)`. */
    var onTrackRoiCommit: ((Float, Float, Float, Float, Float, Float, Float) -> Unit)? = null

    fun setTrackRoiConfig(
        enabled: Boolean,
        cx: Float,
        cy: Float,
        sizeFrac: Float,
    ) {
        trackRoiEnabled = enabled
        trackRoiCenterX = cx.coerceIn(0.05f, 0.95f)
        trackRoiCyClamp(cy)
        trackRoiSizeFrac = sizeFrac.coerceIn(TRACK_ROI_MIN_SIZE_FRAC, TRACK_ROI_MAX_SIZE_FRAC)
        roiNeedSyncPush = enabled
        if (!enabled) {
            roiDragMode = ROI_DRAG_NONE
            trackRoiScreenRect.setEmpty()
            trackRoiPillRect.setEmpty()
        }
        postInvalidateOnAnimation()
    }

    private fun trackRoiCyClamp(cy: Float) {
        trackRoiCenterY = cy.coerceIn(0.05f, 0.95f)
    }

    /** Forces the next frame (or immediate call if frame bounds are known) to re-push Wide norm ROI to VIO. */
    fun requestTrackRoiSync() {
        roiNeedSyncPush = trackRoiEnabled
        if (trackRoiEnabled && !previewScreenRect.isEmpty && lastFrameW > 0f && lastFrameH > 0f) {
            updateTrackRoiScreenRect()
            if (computeTrackRoiWideNorm(roiWideNormBuf)) {
                pushTrackRoiWideNormIfNeeded(force = true)
            }
        }
        postInvalidateOnAnimation()
    }
    /** When true, hides the redundant floating `OBJ AF · X cm` text box below the reticle unless holding a jump. */
    @Volatile var compactAfBadge: Boolean = false
    /** Clean camera HUD mode: suppress idle yellow "VIO Points ON · Tap PRE-VIO" overlay banner until mapping or tracking starts. */
    @Volatile var cleanHudMode: Boolean = true
    /** When true, draws a center aiming crosshair for legacy center-crop 3D Scan Box capture. */
    @Volatile var showAimCrosshair: Boolean = false
    /** True while foreground masking is running for a 2-Angle 3D Box capture. */
    @Volatile var aimBoxBusy: Boolean = false
    /** Number of 2-Angle 3D Box views captured so far (`0` = aim Long 1/2, `1` = aim Wide 2/2). */
    @Volatile var aimViewCount: Int = 0
    /** Active FastSAM-S tap-mask preview drawn over the viewfinder while creating a 2-angle 3D Box. */
    data class AutoBoxMaskOverlay(
        val seq: Long,
        val viewMask: TwoViewAutoBox.ViewMask,
        val stats: TwoViewAutoBox.MaskStats,
        val tapNormU: Float,
        val tapNormV: Float,
        val label: String,
        val isSecondView: Boolean,
        val previewAnchor: TargetTracker3D.Anchor? = null,
        val expiresAtUptimeMs: Long = 0L,
        val clearOnMove: Boolean = false,
    )
    /** When true, viewfinder taps directly mask the tapped object for 2-Angle 3D Scan Box creation. */
    @Volatile var autoBoxTapModeActive: Boolean = false
    /** Optional top-center viewfinder prompt shown during tap-to-mask 2-Angle 3D Box creation. */
    @Volatile var autoBoxPromptText: String? = null
    /** Active FastSAM-S mask silhouette (and optional 3D box preview on view 2/2) shown while masking. */
    @Volatile var autoBoxMaskOverlay: AutoBoxMaskOverlay? = null
    /** Tap callback while [autoBoxTapModeActive] is true: normalized Wide sensor `(nu, nv)` in `[0..1]`. */
    var onAutoBoxMaskTap: ((Float, Float) -> Unit)? = null
    private var autoBoxMaskBmp: Bitmap? = null
    private var autoBoxMaskPixels = IntArray(0)
    private var autoBoxMaskLastSeq = -1L
    private val autoBoxMaskDstRect = RectF()
    private val autoBoxBadgePts = FloatArray(8)
    private val autoBoxTapPtBuf = FloatArray(2)
    private val autoBoxMaskBmpPaint = Paint(Paint.FILTER_BITMAP_FLAG or Paint.ANTI_ALIAS_FLAG)
    private val autoBoxPromptRect = RectF()
    private var autoBoxTapScreenX = -1f
    private var autoBoxTapScreenY = -1f
    private var autoBoxTapAtMs = 0L
    /** Live 60 Hz IMU-propagated Wide pose provider for zero-lag 3D Scan Box reprojection. */
    @Volatile var liveBoxPoseProvider: ((DoubleArray, DoubleArray, IntArray) -> RigidPose?)? = null
    private val liveBoxK4 = DoubleArray(4)
    private val liveBoxDist5 = DoubleArray(5)
    private val liveBoxWH2 = IntArray(2)
    private val liveBoxCorners16 = FloatArray(16)
    private val liveBoxEdges48 = FloatArray(48)
    private val liveBoxEdgeIsTop12 = BooleanArray(12)
    private val liveBoxGizmo12 = FloatArray(12)
    private val liveBoxGizmoLens3 = FloatArray(3)

    private val m = Matrix()
    private val invM = Matrix()
    private val tapBuf = FloatArray(2)
    private val previewScreenRect = RectF()
    private var lastFrameW = 0f
    private var lastFrameH = 0f
    private val trackRoiScreenRect = RectF()
    private val trackRoiPillRect = RectF()
    private val roiCornerPtsBuf = FloatArray(4)
    private val roiWideNormBuf = FloatArray(4)
    private val lastPushedRoiWideNorm = FloatArray(4) { Float.NaN }
    private var roiNeedSyncPush = false
    private var roiDragMode = ROI_DRAG_NONE
    private var roiAnchorX = 0f
    private var roiAnchorY = 0f
    private var roiMoveStartLeft = 0f
    private var roiMoveStartTop = 0f
    private var roiMoveSide = 0f
    private val dp = resources.displayMetrics.density

    private val autoBoxTapRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.4f * dp
    }
    private val autoBoxTapDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val autoBoxPromptBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(218, 8, 13, 24)
        style = Paint.Style.FILL
    }
    private val autoBoxPromptBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * dp
    }
    private val autoBoxPromptTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(241, 245, 249)
        textSize = 12f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    // Hoisted live laser-drift warning pill paints & cached label (zero per-frame allocations).
    private val driftWarnRect = RectF()
    private val driftWarnBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(226, 26, 15, 7)
        style = Paint.Style.FILL
    }
    private val driftWarnBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(245, 158, 11)
        style = Paint.Style.STROKE
        strokeWidth = 1.4f * dp
    }
    private val driftWarnTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(254, 243, 199)
        textSize = 11.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }
    private var lastDriftWarnTenths = -1
    private var lastDriftWarnLabel = ""

    // Hoisted adjustable 70%+ Tracking ROI square paints (zero per-frame allocs).
    private val roiFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(18, 56, 189, 248)
        style = Paint.Style.FILL
    }
    private val roiDashHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(165, 6, 10, 18)
        style = Paint.Style.STROKE
        strokeWidth = 3.4f * dp
    }
    private val roiDashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.7f * dp
        pathEffect = DashPathEffect(floatArrayOf(8f * dp, 5f * dp), 0f)
    }
    private val roiBracketHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 6, 10, 18)
        style = Paint.Style.STROKE
        strokeWidth = 5.2f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val roiBracketPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 3.0f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val roiHandleHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(230, 6, 10, 18)
        style = Paint.Style.FILL
    }
    private val roiHandleFillPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.FILL
    }
    private val roiHandleRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 1.6f * dp
    }
    private val roiPillBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 8, 12, 22)
        style = Paint.Style.FILL
    }
    private val roiPillBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * dp
    }
    private val roiPillTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(241, 245, 249)
        textSize = 9.5f * dp
        isFakeBoldText = true
        textAlign = Paint.Align.CENTER
    }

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
    /** Bottom-right inset (px) reserved for a floating card (e.g., compact 3D minimap) so bottom-left legends never collide with it. */
    @Volatile var avoidBottomRightPx: Int = 0

    private val uwPipRect = RectF()
    private val uwImgRect = RectF()
    private val uwPipClipPath = Path()
    private var uwPipExpanded = false
    private val rotTmp = FloatArray(2)
    // Hoisted single-batch GPU point draw for live RaCo/LightGlue keypoints (up to 800 pts, 1 drawPoints call, 0 GC).
    private var spPtsBuf = FloatArray(1600)
    private val spDotPaint = Paint().apply {
        color = Color.argb(235, 0, 255, 190)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val refitHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 6, 10, 18)
        style = Paint.Style.FILL
    }
    private val refitHaloPtPaint = Paint().apply {
        color = Color.argb(185, 6, 10, 18)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val refitSurfacePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.FILL
    }
    private val refitSurfacePtPaint = Paint().apply {
        color = Color.rgb(34, 229, 139)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val refitOffPlanePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(190, 245, 158, 11)
        style = Paint.Style.FILL
    }
    private val refitOffPlanePtPaint = Paint().apply {
        color = Color.argb(190, 245, 158, 11)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private var refitOffBuf = FloatArray(512)
    private var refitInBuf = FloatArray(512)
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

    // Hoisted 60 Hz 3D VIO memory-point paints (single batch Canvas.drawPoints per tier, zero GC).
    private val memBgPaint = Paint().apply {
        color = Color.argb(115, 96, 165, 250) // subtle translucent blue: memorized background/desk (fast point sprites)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.SQUARE
    }
    private val memHaloPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(185, 6, 10, 18)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val memObjPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 0, 229, 255) // electric cyan: memorized 3D points on model
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val memActivePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(245, 34, 229, 139) // emerald green: active-window 3D points
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val memRelockPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(250, 204, 21) // vivid gold: memorized points actively re-locking (↻)
        style = Paint.Style.STROKE
        strokeCap = Paint.Cap.ROUND
    }
    private val memLegendDotPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val memLegendRect = RectF()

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

    // Hoisted Laser Straightness & Alignment HUD paints/state (zero per-frame allocations at 60 fps).
    private val laserStraightTracker = LaserLineStraightnessTracker()
    private val laserStraightPillRect = RectF()
    private val laserStraightBadgeRect = RectF()
    private var laserStraightGuideOn = true
    private val laserStraightCenterDashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(120, 226, 232, 240)
        style = Paint.Style.STROKE
        strokeWidth = 1.2f * dp
        pathEffect = DashPathEffect(floatArrayOf(6f * dp, 5f * dp), 0f)
    }
    private val laserStraightLocalDashPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.6f * dp
        pathEffect = DashPathEffect(floatArrayOf(8f * dp, 5f * dp), 0f)
    }
    private val laserStraightTickPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2.0f * dp
        strokeCap = Paint.Cap.ROUND
    }
    private val laserStraightBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(215, 8, 12, 20)
        style = Paint.Style.FILL
    }
    private val laserStraightBorderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 1.3f * dp
    }
    private val laserStraightBadgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val laserStraightBadgeTextPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(8, 12, 20)
        textSize = 8.4f * dp
        isFakeBoldText = true
    }
    private val laserStraightTitlePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(241, 245, 249)
        textSize = 10.2f * dp
        isFakeBoldText = true
    }
    private val laserStraightSubPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(203, 213, 225)
        textSize = 8.5f * dp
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
                val ox = (width - rw * s) / 2f
                val oy = (height - rh * s) / 2f
                m.postTranslate(ox, oy)
                previewScreenRect.set(ox, oy, ox + rw * s, oy + rh * s)
                lastFrameW = fw
                lastFrameH = fh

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
                if (tt != null && tu != null && tu.locked && (tu.visible || (tu.anchored3D && tt.anchor != null))) {
                    drawTrackedTarget(canvas, tu, tt.followFocusEnabled)
                } else {
                    gizmoScreenValid = false
                    activeGizmoAxis = -1
                }

                val maskOv = autoBoxMaskOverlay
                if (maskOv != null) {
                    val expired = maskOv.expiresAtUptimeMs > 0L && SystemClock.uptimeMillis() > maskOv.expiresAtUptimeMs
                    val staleOutsideTapMode = maskOv.expiresAtUptimeMs == 0L && (!autoBoxTapModeActive || tt?.isLocked == true)
                    val movedAway = if (!expired && !staleOutsideTapMode && maskOv.clearOnMove) {
                        hasCameraMovedPastMask(maskOv.viewMask.pose)
                    } else false
                    if (expired || staleOutsideTapMode || movedAway) {
                        autoBoxMaskOverlay = null
                    } else {
                        drawAutoBoxMaskPreview(canvas, fw, fh, maskOv)
                    }
                }

                if (showAimCrosshair) {
                    drawAimCrosshair(canvas, fw, fh)
                } else if (showLaserAfCrosshair && !autoBoxTapModeActive) {
                    drawLaserAfTarget(canvas)
                }
                if (showLaserStraightness && !autoBoxTapModeActive && rigDualPreview == null) {
                    drawLaserStraightnessIndicator(canvas, r, fw, fh, rot, rw, rh, s, ox, oy)
                } else {
                    laserStraightPillRect.setEmpty()
                    laserStraightTracker.reset()
                }
                drawAutoBoxTapRipple(canvas)
                drawAutoBoxPromptBanner(canvas)
                drawLiveLaserDriftWarning(canvas)

                if (showPlaneRefitMarks) {
                    val ov = vioSurfaceCalibrator?.lastOverlay
                    if (ov != null) {
                        drawPlaneRefitMarks(canvas, ov)
                    } else {
                        drawPlaneRefitWaitingPill(canvas)
                    }
                } else if (showVioMemoryPoints) {
                    val mov = vioMemoryOverlay?.latest
                    if (mov != null) {
                        drawVioMemoryPoints(canvas, mov, s)
                    }
                }

                val vs = vio
                if (vs != null) {
                    val kp = vs.lastKp
                    if (vs.spOverlay && kp != null) {
                        val nPts = kp.size / 2
                        if (nPts > 0) {
                            val n2 = nPts * 2
                            if (spPtsBuf.size < n2) spPtsBuf = FloatArray(n2)
                            val sx = fw / 640f
                            val sy = fh / 480f
                            val buf = spPtsBuf
                            var i = 0
                            while (i < n2) {
                                buf[i] = kp[i] * sx
                                buf[i + 1] = kp[i + 1] * sy
                                i += 2
                            }
                            val invS = if (s > 1e-4f) 1f / s else 1f
                            val dense = nPts > 350
                            spDotPaint.isAntiAlias = !dense
                            spDotPaint.alpha = if (dense) 205 else 240
                            spDotPaint.strokeWidth = (if (dense) 3.4f else 4.8f) * dp * invS
                            canvas.save()
                            canvas.concat(m)
                            canvas.drawPoints(buf, 0, n2, spDotPaint)
                            canvas.restore()
                        }
                    }
                }

                // Legacy 2D square is suppressed whenever the 3D Scan Box or 2-angle tap-masking is active.
                if (trackRoiEnabled && rigDualPreview == null && targetTracker?.isLocked != true && !autoBoxTapModeActive) {
                    drawTrackRoiSquare(canvas, labelPrefix = "TRACK ${trackRoiQuotaPct.coerceIn(30, 95)}%+")
                } else {
                    trackRoiScreenRect.setEmpty()
                    trackRoiPillRect.setEmpty()
                }
            }
        } else if (trackRoiEnabled && rigDualPreview == null && width > 0 && height > 0) {
            laserStraightPillRect.setEmpty()
            previewScreenRect.set(0f, 0f, width.toFloat(), height.toFloat())
            drawTrackRoiSquare(canvas, labelPrefix = "TRACK ${trackRoiQuotaPct.coerceIn(30, 95)}%+")
        } else {
            laserStraightPillRect.setEmpty()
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

        // 2. Off-plane VIO 3D landmarks (dim amber dots, single batched drawPoints).
        val offPx = ov.offPlanePx
        val offN = min(ov.offPlaneCount, offPx.size / 2)
        if (offN > 0) {
            val n2 = offN * 2
            if (refitOffBuf.size < n2) refitOffBuf = FloatArray(n2)
            m.mapPoints(refitOffBuf, 0, offPx, 0, offN)
            refitHaloPtPaint.strokeWidth = 6.4f * dp
            canvas.drawPoints(refitOffBuf, 0, n2, refitHaloPtPaint)
            refitOffPlanePtPaint.strokeWidth = 4.2f * dp
            canvas.drawPoints(refitOffBuf, 0, n2, refitOffPlanePtPaint)
        }

        // 3. Flat-surface VIO 3D inlier landmarks (bright emerald dots on top, single batched drawPoints).
        val inPx = ov.surfaceInlierPx
        val inN = min(ov.surfaceInlierCount, inPx.size / 2)
        if (inN > 0) {
            val n2 = inN * 2
            if (refitInBuf.size < n2) refitInBuf = FloatArray(n2)
            m.mapPoints(refitInBuf, 0, inPx, 0, inN)
            refitHaloPtPaint.strokeWidth = 10.0f * dp
            canvas.drawPoints(refitInBuf, 0, n2, refitHaloPtPaint)
            refitSurfacePtPaint.strokeWidth = 7.0f * dp
            canvas.drawPoints(refitInBuf, 0, n2, refitSurfacePtPaint)
        }

        // 4. Compact diagnostic & coverage HUD card near bottom-left of preview.
        val loc = java.util.Locale.US
        val useOrbitMode = boardFreePlaneMode == AppSettings.BoardFreePlaneMode.VIO_ORBIT
        val orb = if (useOrbitMode) vioOrbitCalibrator?.lastStatus else null
        val lp = if (useOrbitMode) (orb?.locked ?: ov.lockedPlane) else (ov.lockedPlane ?: orb?.locked)
        val grade = lp?.qualityGrade()
        val badgeText: String? = when (grade) {
            AutoLaserPlane.QualityGrade.GOOD -> if (orb?.baPolished == true) "GOOD · BA" else "GOOD"
            AutoLaserPlane.QualityGrade.FAIR -> "FAIR"
            AutoLaserPlane.QualityGrade.BAD -> "BAD"
            null -> when {
                ov.laserPaused -> "LASER OFF"
                orb?.baSolving == true -> "SOLVING BA"
                orb?.solving == true -> "SOLVING"
                useOrbitMode && (orb?.framesAccepted ?: 0) > 0 -> "ORBIT"
                ov.surfaceDetected -> "12–56CM"
                else -> if (useOrbitMode) "ORBIT" else "12–56CM"
            }
        }
        val accentColor = when (grade) {
            AutoLaserPlane.QualityGrade.GOOD -> Color.rgb(34, 229, 139)
            AutoLaserPlane.QualityGrade.FAIR -> Color.rgb(245, 158, 11)
            AutoLaserPlane.QualityGrade.BAD -> Color.rgb(239, 68, 68)
            null -> when {
                ov.laserPaused -> Color.rgb(148, 163, 184)
                (orb?.framesAccepted ?: 0) > 0 || ov.surfaceDetected -> Color.rgb(56, 189, 248)
                else -> Color.argb(190, 56, 189, 248)
            }
        }
        val zRangeStr = if (ov.zMinMm.isFinite() && ov.zMaxMm.isFinite() && ov.zMaxMm > ov.zMinMm) {
            String.format(loc, "%.0f–%.0fcm", ov.zMinMm / 10.0, ov.zMaxMm / 10.0)
        } else if (lp != null && lp.zSpanMm > 1.0) {
            String.format(loc, "span %.0fmm", lp.zSpanMm)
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
            orb != null -> {
                val why = when (orb.rejectReason) {
                    "motion_fast" -> " (move slower)"
                    "few_laser_px" -> if (ov.laserPaused) " (laser OFF)" else " (aim laser on object)"
                    "pointing_straight_down" -> " (tilt ~30–45° toward object)"
                    "solving_ba" -> " (running 6-DoF BA…)"
                    "solving" -> " (fitting 3-DoF plane…)"
                    else -> ""
                }
                "Orbit any 3D object on desk ≥60° across ≥3 angles$why"
            }
            ov.surfaceDetected -> String.format(
                loc,
                "Flat ±%.1fmm · %d/%d bins · %s · Az %.0f°",
                ov.surfaceMadMm,
                ov.activeBins,
                ov.requiredBins,
                zRangeStr,
                ov.azimuthSpanDeg,
            )
            useOrbitMode -> "Orbit any 3D object on desk ≥60° across ≥3 angles"
            else -> "Aim at flat textured surface & sweep distance 12–56 cm"
        }
        val line2 = if (lp != null) {
            val azPart = if (lp.azimuthSpanDeg.isFinite()) String.format(loc, " · Az %.0f°", lp.azimuthSpanDeg) else ""
            val deskPart = if (lp.deskMadMm.isFinite()) String.format(loc, " · Desk ±%.2fmm", lp.deskMadMm) else ""
            val errPart = if (lp.estErr30cmMm.isFinite()) String.format(loc, " · @30cm ±%.1fmm", lp.estErr30cmMm) else ""
            val binLabel = if (useOrbitMode) "ang" else "bins"
            val binCount = if (!useOrbitMode && ov.activeBins > lp.activeBins) ov.activeBins else lp.activeBins
            String.format(
                loc,
                "MAD %.2fmm · %s (%d %s)%s%s%s",
                lp.residualMadMm,
                zRangeStr,
                binCount,
                binLabel,
                azPart,
                deskPart,
                errPart,
            )
        } else if (orb != null) {
            if (ov.laserPaused) {
                String.format(
                    loc,
                    "Angles %d/%d · Az %.0f°/%.0f° · Frames %d · turn laser ON",
                    orb.sectorsPopulated,
                    orb.requiredSectors,
                    orb.azimuthSpanDeg,
                    orb.requiredSpanDeg,
                    orb.framesAccepted,
                )
            } else {
                String.format(
                    loc,
                    "Angles %d/%d · Az %.0f°/%.0f° · Frames %d (target ≥20)",
                    orb.sectorsPopulated,
                    orb.requiredSectors,
                    orb.azimuthSpanDeg,
                    orb.requiredSpanDeg,
                    orb.framesAccepted,
                )
            }
        } else {
            if (ov.laserPaused) {
                String.format(
                    loc,
                    "Pts %d/%d · Frames %d · VIO active — turn laser ON to sweep plane",
                    ov.totalPoints,
                    ov.requiredPoints,
                    ov.framesAccepted,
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
        }
        val line3: String? = if (lp != null) {
            val weak = lp.weakReasons()
            if (grade == AutoLaserPlane.QualityGrade.GOOD) {
                if (useOrbitMode) "Solved — tap Save Plane (or Solve BA after full orbit)"
                else "Solved — tap Save Plane"
            } else if (ov.laserPaused) {
                val need = if (weak.isNotEmpty()) " (" + weak.take(2).joinToString(" · ") + ")" else ""
                "Laser OFF — turn ON to continue$need"
            } else if (weak.isNotEmpty()) {
                val verb = if (useOrbitMode) "Keep orbiting" else "Keep sweeping 12–56cm"
                "$verb: " + weak.take(3).joinToString(" · ")
            } else null
        } else null

        val padH = 10f * dp
        val padV = 7f * dp
        val rowGap = 13.5f * dp
        val badgePadX = 5f * dp
        val badgeW = if (badgeText != null) refitBadgeTextPaint.measureText(badgeText) + badgePadX * 2f + 6f * dp else 0f
        val bins = if (orb != null) FloatArray(0) else ov.binFill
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

    /**
     * Draws ALL active & memorized `PersistentVioMap` 3D points projected at 60 Hz onto the live
     * model preview (single native Skia `drawPoints` batch per tier, zero per-frame allocations)
     * plus a compact bottom-left memory & pre-scan status card.
     */
    private fun drawVioMemoryPoints(canvas: Canvas, mov: VioMemoryOverlay.FrameSnapshot, scale: Float) {
        val invS = if (scale > 1e-4f) 1f / scale else 1f
        val bgN = mov.memBgCount
        val objN = mov.memObjCount
        val actN = mov.activeCount
        val relN = mov.relockCount

        if (bgN > 0 || objN > 0 || actN > 0 || relN > 0) {
            val denseObj = objN > 500
            canvas.save()
            canvas.concat(m)
            if (bgN > 0) {
                memBgPaint.strokeWidth = (if (bgN > 600) 2.6f else 3.2f) * dp * invS
                canvas.drawPoints(mov.memBgPx, 0, bgN * 2, memBgPaint)
            }
            if (objN > 0) {
                if (!denseObj) {
                    memHaloPaint.strokeWidth = 6.0f * dp * invS
                    canvas.drawPoints(mov.memObjPx, 0, objN * 2, memHaloPaint)
                }
                memObjPaint.isAntiAlias = !denseObj
                memObjPaint.strokeWidth = (if (denseObj) 3.4f else 4.0f) * dp * invS
                canvas.drawPoints(mov.memObjPx, 0, objN * 2, memObjPaint)
            }
            if (actN > 0) {
                val denseAct = actN > 450
                if (!denseAct) {
                    memHaloPaint.strokeWidth = 6.6f * dp * invS
                    canvas.drawPoints(mov.activePx, 0, actN * 2, memHaloPaint)
                }
                memActivePaint.isAntiAlias = !denseAct
                memActivePaint.strokeWidth = (if (denseAct) 3.8f else 4.6f) * dp * invS
                canvas.drawPoints(mov.activePx, 0, actN * 2, memActivePaint)
            }
            if (relN > 0) {
                memHaloPaint.strokeWidth = 8.4f * dp * invS
                canvas.drawPoints(mov.relockPx, 0, relN * 2, memHaloPaint)
                memRelockPaint.strokeWidth = 6.0f * dp * invS
                canvas.drawPoints(mov.relockPx, 0, relN * 2, memRelockPaint)
            }
            canvas.restore()
        }

        // Skip bottom-left legend pill when calibration/splat dome guides own that corner,
        // or when idle in Clean Mode (so no stale yellow "Tap PRE-VIO" box clogs the viewfinder).
        if (domeGuide != null || splatDomeGuide != null) return
        if (cleanHudMode && !mov.vioInitialized && !mov.preScanActive) return

        val padH = 10f * dp
        val padV = 7f * dp
        val rowGap = 13.5f * dp
        val v = vio
        val line1: String
        val line2Hint: String?
        val accentColor: Int
        if (!mov.vioInitialized) {
            line1 = when {
                v == null || !v.tracking -> "VIO Points ON · Tap Map Photos + Laser"
                else -> "Pre-scan VIO warming up — hold still, then move gently"
            }
            line2Hint = "Laser stays live for focus/scale · 0 scan pts saved until Start"
            accentColor = Color.rgb(251, 191, 36)
        } else {
            val prefix = if (mov.preScanActive) "PRE-SCAN VIO" else "VIO POINTS"
            val loopPart = if (mov.loopClosures > 0) " · ${mov.loopClosures} loops" else ""
            line1 = "$prefix · ${mov.totalMapPts} pts (${mov.loopAnchors} KFs$loopPart)"
            line2Hint = if (mov.preScanActive) {
                "Laser OFF (HD photos) — orbit object, then tap Start Scan"
            } else null
            accentColor = if (mov.preScanActive) Color.rgb(0, 229, 255) else Color.rgb(56, 189, 248)
        }

        val visMem = objN + bgN
        val lgN = maxOf(mov.lgMatches, v?.lastLgMatches ?: 0)
        val sLive = "live $actN"
        val sMem = "mem $visMem"
        val sRel = if (relN > 0) "re-lock $relN" else "LG $lgN"
        val legendRowW = if (mov.vioInitialized) {
            3f * (9.5f * dp) + 2f * (10f * dp) +
                refitLegendSubPaint.measureText(sLive) +
                refitLegendSubPaint.measureText(sMem) +
                refitLegendSubPaint.measureText(sRel)
        } else 0f
        val w1 = refitLegendTitlePaint.measureText(line1)
        val wHint = if (line2Hint != null) refitLegendHintPaint.measureText(line2Hint) else 0f
        val boxW = (maxOf(w1, legendRowW, wHint) + padH * 2f).coerceAtMost(width - 24f * dp)
        val rows = 1 + (if (mov.vioInitialized) 1 else 0) + (if (line2Hint != null) 1 else 0)
        val boxH = padV * 2f + 11f * dp + (rows - 1) * rowGap + 2f * dp
        val left = 12f * dp
        val baseBottomInset = (if (cleanHudMode) 60f else 12f) * dp
        val avoidBr = avoidBottomRightPx.toFloat()
        val collidesBottomRight = avoidBr > 0f && (left + boxW > width - avoidBr)
        val bottom = if (collidesBottomRight) {
            (height - maxOf(avoidBr + 6f * dp, baseBottomInset)).coerceAtLeast(boxH + 8f * dp)
        } else {
            (height - baseBottomInset).coerceAtLeast(boxH + 8f * dp)
        }
        memLegendRect.set(left, bottom - boxH, left + boxW, bottom)
        refitLegendBorderPaint.color = accentColor
        canvas.drawRoundRect(memLegendRect, 8f * dp, 8f * dp, refitLegendBgPaint)
        canvas.drawRoundRect(memLegendRect, 8f * dp, 8f * dp, refitLegendBorderPaint)

        var yCursor = memLegendRect.top + padV + 9.5f * dp
        canvas.drawText(line1, memLegendRect.left + padH, yCursor, refitLegendTitlePaint)

        if (mov.vioInitialized) {
            yCursor += rowGap
            val cy = yCursor - 3.2f * dp
            var cx = memLegendRect.left + padH
            memLegendDotPaint.color = Color.rgb(34, 229, 139)
            canvas.drawCircle(cx + 3.2f * dp, cy, 3.0f * dp, memLegendDotPaint)
            cx += 9.5f * dp
            canvas.drawText(sLive, cx, yCursor, refitLegendSubPaint)
            cx += refitLegendSubPaint.measureText(sLive) + 10f * dp

            memLegendDotPaint.color = Color.rgb(0, 229, 255)
            canvas.drawCircle(cx + 3.2f * dp, cy, 3.0f * dp, memLegendDotPaint)
            cx += 9.5f * dp
            canvas.drawText(sMem, cx, yCursor, refitLegendSubPaint)
            cx += refitLegendSubPaint.measureText(sMem) + 10f * dp

            memLegendDotPaint.color = Color.rgb(250, 204, 21)
            canvas.drawCircle(cx + 3.2f * dp, cy, 3.4f * dp, memLegendDotPaint)
            cx += 9.5f * dp
            canvas.drawText(sRel, cx, yCursor, refitLegendSubPaint)
        }
        if (line2Hint != null) {
            yCursor += rowGap
            refitLegendHintPaint.color = if (mov.preScanActive && mov.vioInitialized) {
                Color.rgb(34, 229, 139)
            } else {
                Color.rgb(251, 191, 36)
            }
            canvas.drawText(line2Hint, memLegendRect.left + padH, yCursor, refitLegendHintPaint)
        }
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
            // Tap the top-center Laser Straightness pill to toggle the full-screen dashed reference lines.
            if (showLaserStraightness && !laserStraightPillRect.isEmpty && laserStraightPillRect.contains(e.x, e.y)) {
                laserStraightGuideOn = !laserStraightGuideOn
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                postInvalidateOnAnimation()
                return true
            }
            // While 2-Angle tap-to-mask mode is armed, tapping directly on the object in the viewfinder
            // immediately masks that object with FastSAM-S (takes priority over box gizmos / ROI / minimap).
            // Consume ALL touches in tap-to-mask mode so letterbox border taps or busy taps never fall
            // through to tap-to-place or gizmo drags.
            if (autoBoxTapModeActive && onAutoBoxMaskTap != null) {
                if (!aimBoxBusy && (previewScreenRect.isEmpty || previewScreenRect.contains(e.x, e.y))) {
                    previewTapPending = true
                    previewPinchActive = false
                    activePointerId = e.getPointerId(0)
                    dragging = false
                    pinch = false
                    downX = e.x
                    downY = e.y
                    downTime = e.eventTime
                } else {
                    previewTapPending = false
                    previewPinchActive = false
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                }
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
            // Offer touch to the adjustable 70%+ Tracking ROI square (4 corner resize handles, top pill, or border move)
            // before minimap or tap-to-place so resizing/moving the square is effortless while center taps still pass through.
            val roiHit = hitTrackRoi(e.x, e.y)
            if (roiHit != ROI_DRAG_NONE) {
                roiDragMode = roiHit
                activePointerId = e.getPointerId(0)
                downX = e.x
                downY = e.y
                lastX = e.x
                lastY = e.y
                when (roiHit) {
                    ROI_DRAG_TL -> { roiAnchorX = trackRoiScreenRect.right; roiAnchorY = trackRoiScreenRect.bottom }
                    ROI_DRAG_TR -> { roiAnchorX = trackRoiScreenRect.left; roiAnchorY = trackRoiScreenRect.bottom }
                    ROI_DRAG_BR -> { roiAnchorX = trackRoiScreenRect.left; roiAnchorY = trackRoiScreenRect.top }
                    ROI_DRAG_BL -> { roiAnchorX = trackRoiScreenRect.right; roiAnchorY = trackRoiScreenRect.top }
                    ROI_DRAG_MOVE -> {
                        roiMoveStartLeft = trackRoiScreenRect.left
                        roiMoveStartTop = trackRoiScreenRect.top
                        roiMoveSide = trackRoiScreenRect.width()
                    }
                }
                previewTapPending = false
                previewPinchActive = false
                dragging = false
                pinch = false
                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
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
        if (roiDragMode != ROI_DRAG_NONE) {
            val pr = if (!previewScreenRect.isEmpty) previewScreenRect else RectF(0f, 0f, width.toFloat(), height.toFloat())
            val pw = pr.width().coerceAtLeast(1f)
            val ph = pr.height().coerceAtLeast(1f)
            val minDim = min(pw, ph)
            val minSide = minDim * TRACK_ROI_MIN_SIZE_FRAC
            val maxSide = minDim * TRACK_ROI_MAX_SIZE_FRAC
            when (e.actionMasked) {
                MotionEvent.ACTION_MOVE -> {
                    val idx = e.findPointerIndex(activePointerId)
                    if (idx < 0) return true
                    val px = e.getX(idx)
                    val py = e.getY(idx)
                    if (roiDragMode == ROI_DRAG_MOVE) {
                        val side = roiMoveSide.coerceIn(minSide, maxSide)
                        val nl = (roiMoveStartLeft + (px - downX)).coerceIn(pr.left, (pr.right - side).coerceAtLeast(pr.left))
                        val nt = (roiMoveStartTop + (py - downY)).coerceIn(pr.top, (pr.bottom - side).coerceAtLeast(pr.top))
                        trackRoiScreenRect.set(nl, nt, nl + side, nt + side)
                        trackRoiCenterX = ((nl + side * 0.5f - pr.left) / pw).coerceIn(0f, 1f)
                        trackRoiCenterY = ((nt + side * 0.5f - pr.top) / ph).coerceIn(0f, 1f)
                    } else {
                        val rawSide = when (roiDragMode) {
                            ROI_DRAG_TL -> maxOf(roiAnchorX - px, roiAnchorY - py)
                            ROI_DRAG_TR -> maxOf(px - roiAnchorX, roiAnchorY - py)
                            ROI_DRAG_BR -> maxOf(px - roiAnchorX, py - roiAnchorY)
                            else -> maxOf(roiAnchorX - px, py - roiAnchorY) // ROI_DRAG_BL
                        }
                        val side = rawSide.coerceIn(minSide, maxSide)
                        var nl = when (roiDragMode) {
                            ROI_DRAG_TL, ROI_DRAG_BL -> roiAnchorX - side
                            else -> roiAnchorX
                        }
                        var nt = when (roiDragMode) {
                            ROI_DRAG_TL, ROI_DRAG_TR -> roiAnchorY - side
                            else -> roiAnchorY
                        }
                        nl = nl.coerceIn(pr.left, (pr.right - side).coerceAtLeast(pr.left))
                        nt = nt.coerceIn(pr.top, (pr.bottom - side).coerceAtLeast(pr.top))
                        trackRoiScreenRect.set(nl, nt, nl + side, nt + side)
                        trackRoiCenterX = ((nl + side * 0.5f - pr.left) / pw).coerceIn(0f, 1f)
                        trackRoiCenterY = ((nt + side * 0.5f - pr.top) / ph).coerceIn(0f, 1f)
                        trackRoiSizeFrac = (side / minDim).coerceIn(TRACK_ROI_MIN_SIZE_FRAC, TRACK_ROI_MAX_SIZE_FRAC)
                    }
                    if (computeTrackRoiWideNorm(roiWideNormBuf)) {
                        pushTrackRoiWideNormIfNeeded(force = false)
                    }
                    postInvalidateOnAnimation()
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    roiDragMode = ROI_DRAG_NONE
                    activePointerId = MotionEvent.INVALID_POINTER_ID
                    if (computeTrackRoiWideNorm(roiWideNormBuf)) {
                        pushTrackRoiWideNormIfNeeded(force = true)
                        onTrackRoiCommit?.invoke(
                            trackRoiCenterX,
                            trackRoiCenterY,
                            trackRoiSizeFrac,
                            roiWideNormBuf[0],
                            roiWideNormBuf[1],
                            roiWideNormBuf[2],
                            roiWideNormBuf[3],
                        )
                    }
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
                    if (wasTap && dt < 360 && moved < 22f * dp) {
                        if (autoBoxTapModeActive && onAutoBoxMaskTap != null) {
                            if (!aimBoxBusy && lastFrameW > 0f && lastFrameH > 0f && m.invert(invM)) {
                                tapBuf[0] = upX
                                tapBuf[1] = upY
                                invM.mapPoints(tapBuf)
                                val nu = (tapBuf[0] / lastFrameW).coerceIn(0.01f, 0.99f)
                                val nv = (tapBuf[1] / lastFrameH).coerceIn(0.01f, 0.99f)
                                autoBoxTapScreenX = upX
                                autoBoxTapScreenY = upY
                                autoBoxTapAtMs = SystemClock.uptimeMillis()
                                performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                                onAutoBoxMaskTap?.invoke(nu, nv)
                            }
                            performClick()
                            postInvalidateOnAnimation()
                        } else if (dt < 320 && moved < 18f * dp) {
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

    /** Returns true if the live camera pose has rotated > 3.0° or translated > 1.5 cm from [capPose]. */
    private fun hasCameraMovedPastMask(capPose: RigidPose): Boolean {
        val livePose = liveBoxPoseProvider?.invoke(liveBoxK4, liveBoxDist5, liveBoxWH2) ?: return false
        val r0 = capPose.r
        val r1 = livePose.r
        val t0 = capPose.t
        val t1 = livePose.t
        var trace = 0.0
        for (i in 0 until 9) trace += r0[i] * r1[i]
        if (trace < 2.99726) return true  // > 3.0 deg rotation (1 + 2*cos(3°))
        val c0x = -(r0[0] * t0[0] + r0[3] * t0[1] + r0[6] * t0[2])
        val c0y = -(r0[1] * t0[0] + r0[4] * t0[1] + r0[7] * t0[2])
        val c0z = -(r0[2] * t0[0] + r0[5] * t0[1] + r0[8] * t0[2])
        val c1x = -(r1[0] * t1[0] + r1[3] * t1[1] + r1[6] * t1[2])
        val c1y = -(r1[1] * t1[0] + r1[4] * t1[1] + r1[7] * t1[2])
        val c1z = -(r1[2] * t1[0] + r1[5] * t1[1] + r1[8] * t1[2])
        val dx = c1x - c0x
        val dy = c1y - c0y
        val dz = c1z - c0z
        return (dx * dx + dy * dy + dz * dz) > (0.015 * 0.015)  // > 1.5 cm translation
    }

    private fun drawAutoBoxMaskPreview(
        canvas: Canvas,
        fw: Float,
        fh: Float,
        ov: AutoBoxMaskOverlay,
    ) {
        val vm = ov.viewMask
        val mw = vm.maskW
        val mh = vm.maskH
        val mask = vm.mask
        if (mw <= 0 || mh <= 0 || mask.size < mw * mh) return

        // Rebuild the crisp ARGB silhouette bitmap ONLY when a new FastSAM mask arrives (0 per-frame allocs).
        if (ov.seq != autoBoxMaskLastSeq || autoBoxMaskBmp == null ||
            autoBoxMaskBmp?.width != mw || autoBoxMaskBmp?.height != mh
        ) {
            autoBoxMaskLastSeq = ov.seq
            val nPx = mw * mh
            if (autoBoxMaskPixels.size != nPx) autoBoxMaskPixels = IntArray(nPx)
            val fillCol = if (ov.isSecondView) Color.argb(96, 56, 189, 248) else Color.argb(96, 34, 229, 139)
            val edgeCol = if (ov.isSecondView) Color.argb(248, 186, 230, 253) else Color.argb(248, 167, 243, 208)
            val px = autoBoxMaskPixels
            var idx = 0
            for (y in 0 until mh) {
                val upOff = (y - 1) * mw
                val dnOff = (y + 1) * mw
                for (x in 0 until mw) {
                    if ((mask[idx].toInt() and 0xFF) < 128) {
                        px[idx] = 0
                    } else {
                        val isEdge = x <= 1 || x >= mw - 2 || y <= 1 || y >= mh - 2 ||
                            (mask[idx - 1].toInt() and 0xFF) < 128 ||
                            (mask[idx + 1].toInt() and 0xFF) < 128 ||
                            (mask[upOff + x].toInt() and 0xFF) < 128 ||
                            (mask[dnOff + x].toInt() and 0xFF) < 128 ||
                            (mask[idx - 2].toInt() and 0xFF) < 128 ||
                            (mask[idx + 2].toInt() and 0xFF) < 128 ||
                            (mask[(y - 2) * mw + x].toInt() and 0xFF) < 128 ||
                            (mask[(y + 2) * mw + x].toInt() and 0xFF) < 128
                        px[idx] = if (isEdge) edgeCol else fillCol
                    }
                    idx++
                }
            }
            val bmp = autoBoxMaskBmp?.takeIf { it.width == mw && it.height == mh }
                ?: Bitmap.createBitmap(mw, mh, Bitmap.Config.ARGB_8888).also { autoBoxMaskBmp = it }
            bmp.setPixels(px, 0, mw, 0, 0, mw, mh)
        }
        val bmp = autoBoxMaskBmp ?: return

        // Single exact GPU quad draw inside sensor-to-screen transform `m` (zero perspective warp,
        // zero GC at 60 Hz, pixel-identical alignment to the Wide camera preview).
        autoBoxMaskDstRect.set(0f, 0f, fw, fh)
        canvas.save()
        canvas.concat(m)
        canvas.drawBitmap(bmp, null, autoBoxMaskDstRect, autoBoxMaskBmpPaint)
        canvas.restore()

        // Draw crisp tap marker dot at the exact Wide pixel the user tapped.
        autoBoxTapPtBuf[0] = ov.tapNormU * fw
        autoBoxTapPtBuf[1] = ov.tapNormV * fh
        m.mapPoints(autoBoxTapPtBuf)
        val tx = autoBoxTapPtBuf[0]
        val ty = autoBoxTapPtBuf[1]
        if (tx.isFinite() && ty.isFinite()) {
            autoBoxTapRingPaint.color = Color.argb(235, 255, 255, 255)
            autoBoxTapDotPaint.color = if (ov.isSecondView) Color.rgb(56, 189, 248) else Color.rgb(34, 229, 139)
            canvas.drawCircle(tx, ty, 7.5f * dp, aimHaloPaint)
            canvas.drawCircle(tx, ty, 7.5f * dp, autoBoxTapRingPaint)
            canvas.drawCircle(tx, ty, 3.2f * dp, autoBoxTapDotPaint)
        }

        // On View 2/2, also render the live 60 Hz solved 3D wireframe box preview directly on top!
        // Falls back to View 2's captured pose (e.g. TAGS_ONLY when VIO is off) and handles near-plane-clipped edges.
        val previewAnchor = ov.previewAnchor
        if (previewAnchor != null) {
            val livePose = liveBoxPoseProvider?.invoke(liveBoxK4, liveBoxDist5, liveBoxWH2)
            val usePose: RigidPose
            val pFx: Double; val pFy: Double; val pCx: Double; val pCy: Double; val pDist: DoubleArray
            if (livePose != null) {
                usePose = livePose
                pFx = liveBoxK4[0]; pFy = liveBoxK4[1]; pCx = liveBoxK4[2]; pCy = liveBoxK4[3]
                pDist = liveBoxDist5
            } else {
                usePose = vm.pose
                val sxVm = fw.toDouble() / vm.frameW.toDouble().coerceAtLeast(1.0)
                val syVm = fh.toDouble() / vm.frameH.toDouble().coerceAtLeast(1.0)
                pFx = vm.fx * sxVm; pFy = vm.fy * syVm; pCx = vm.cx * sxVm; pCy = vm.cy * syVm
                pDist = vm.dist
            }
            val flags = TargetTracker3D.projectAnchorLive60Hz(
                a = previewAnchor,
                pose = usePose,
                fx = pFx, fy = pFy,
                cx = pCx, cy = pCy,
                dist = pDist,
                outCorners16 = liveBoxCorners16,
                outClippedEdges48 = liveBoxEdges48,
                outEdgeIsTop12 = liveBoxEdgeIsTop12,
                outGizmo12 = liveBoxGizmo12,
                outGizmoLens3 = liveBoxGizmoLens3,
            )
            if ((flags and 1) != 0) {
                System.arraycopy(liveBoxCorners16, 0, cubeScreenPts, 0, 16)
                m.mapPoints(cubeScreenPts)
                fun edge(a: Int, b: Int, p: Paint) {
                    canvas.drawLine(
                        cubeScreenPts[a * 2], cubeScreenPts[a * 2 + 1],
                        cubeScreenPts[b * 2], cubeScreenPts[b * 2 + 1],
                        p,
                    )
                }
                for (i in 0 until 4) {
                    val j = (i + 1) and 3
                    edge(i, j, targetCubeDimLaser)
                    edge(i, i + 4, targetCubeDimLaser)
                    edge(i + 4, j + 4, targetCornerLaser)
                }
            } else {
                val clippedCnt = (flags ushr 8) and 0xFF
                if (clippedCnt > 0) {
                    m.mapPoints(liveBoxEdges48, 0, liveBoxEdges48, 0, clippedCnt * 2)
                    for (e in 0 until clippedCnt) {
                        val off = e * 4
                        canvas.drawLine(
                            liveBoxEdges48[off], liveBoxEdges48[off + 1],
                            liveBoxEdges48[off + 2], liveBoxEdges48[off + 3],
                            if (liveBoxEdgeIsTop12[e]) targetCornerLaser else targetCubeDimLaser,
                        )
                    }
                }
            }
        }

        // Compact mask badge anchored cleanly above the silhouette bbox in screen space.
        val s = ov.stats
        val sxToView = fw / vm.frameW.toFloat()
        val syToView = fh / vm.frameH.toFloat()
        val u0 = (s.minU * sxToView).toFloat()
        val v0 = (s.minV * syToView).toFloat()
        val u1 = (s.maxU * sxToView).toFloat()
        val v1 = (s.maxV * syToView).toFloat()
        autoBoxBadgePts[0] = u0; autoBoxBadgePts[1] = v0
        autoBoxBadgePts[2] = u1; autoBoxBadgePts[3] = v0
        autoBoxBadgePts[4] = u1; autoBoxBadgePts[5] = v1
        autoBoxBadgePts[6] = u0; autoBoxBadgePts[7] = v1
        m.mapPoints(autoBoxBadgePts)
        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        for (i in 0 until 4) {
            if (autoBoxBadgePts[i * 2] < minX) minX = autoBoxBadgePts[i * 2]
            if (autoBoxBadgePts[i * 2] > maxX) maxX = autoBoxBadgePts[i * 2]
            if (autoBoxBadgePts[i * 2 + 1] < minY) minY = autoBoxBadgePts[i * 2 + 1]
        }
        val tw = tagLabelPaint.measureText(ov.label)
        val padH = 7f * dp
        val bh = 18f * dp
        val cx = if (minX.isFinite() && maxX.isFinite()) (minX + maxX) * 0.5f else width * 0.5f
        val topAnchor = if (minY.isFinite()) minY else height * 0.25f
        val bx = (cx - tw * 0.5f - padH).coerceIn(8f * dp, (width - tw - padH * 2f - 8f * dp).coerceAtLeast(8f * dp))
        val by = (topAnchor - bh - 6f * dp).coerceIn(54f * dp, (height - bh - 72f * dp).coerceAtLeast(54f * dp))
        canvas.drawRoundRect(bx, by, bx + tw + padH * 2f, by + bh, 5f * dp, 5f * dp, targetBadgeBg)
        canvas.drawText(ov.label, bx + padH, by + bh - 4.8f * dp, tagLabelPaint)
        if (ov.expiresAtUptimeMs > 0L) {
            postInvalidateOnAnimation()
        }
    }

    private fun drawAutoBoxTapRipple(canvas: Canvas) {
        val t0 = autoBoxTapAtMs
        if (t0 <= 0L || autoBoxTapScreenX < 0f || autoBoxTapScreenY < 0f) return
        val elapsed = SystemClock.uptimeMillis() - t0
        if (!aimBoxBusy && (elapsed < 0L || elapsed > 650L)) {
            autoBoxTapAtMs = 0L
            return
        }
        val frac = if (aimBoxBusy) ((elapsed % 700L) / 700f) else (elapsed / 650f).coerceIn(0f, 1f)
        val alpha = ((1f - frac) * 235f).toInt().coerceIn(40, 235)
        val r = (10f + 28f * frac) * dp
        autoBoxTapRingPaint.color = if (aimBoxBusy) Color.argb(alpha, 250, 204, 21) else Color.argb(alpha, 34, 229, 139)
        autoBoxTapDotPaint.color = if (aimBoxBusy) Color.argb(235, 250, 204, 21) else Color.argb(alpha, 167, 243, 208)
        canvas.drawCircle(autoBoxTapScreenX, autoBoxTapScreenY, r, autoBoxTapRingPaint)
        canvas.drawCircle(autoBoxTapScreenX, autoBoxTapScreenY, 4.2f * dp, autoBoxTapDotPaint)
        postInvalidateOnAnimation()
    }

    private fun drawAutoBoxPromptBanner(canvas: Canvas) {
        val text = autoBoxPromptText ?: return
        if (text.isEmpty() || width <= 0 || height <= 0) return
        val tw = autoBoxPromptTextPaint.measureText(text)
        val padH = 14f * dp
        val bh = 28f * dp
        val bw = (tw + padH * 2f).coerceAtMost(width - 24f * dp)
        val cx = width * 0.5f
        val top = 66f * dp
        autoBoxPromptRect.set(cx - bw * 0.5f, top, cx + bw * 0.5f, top + bh)
        autoBoxPromptBorderPaint.color = when {
            aimBoxBusy -> Color.rgb(250, 204, 21)
            aimViewCount > 0 -> Color.rgb(56, 189, 248)
            else -> Color.rgb(34, 229, 139)
        }
        canvas.drawRoundRect(autoBoxPromptRect, 14f * dp, 14f * dp, autoBoxPromptBgPaint)
        canvas.drawRoundRect(autoBoxPromptRect, 14f * dp, 14f * dp, autoBoxPromptBorderPaint)
        val fm = autoBoxPromptTextPaint.fontMetrics
        val baseline = autoBoxPromptRect.centerY() - (fm.ascent + fm.descent) * 0.5f
        canvas.drawText(text, cx, baseline, autoBoxPromptTextPaint)
    }

    /**
     * Compact non-intrusive HUD warning pill rendered ONLY during active recording when
     * [liveLaserDriftMonitor] reports sustained [LiveLaserDriftMonitor.Status.WARN]. Invisible when
     * healthy (`OK`) so zero HUD clutter.
     */
    private fun drawLiveLaserDriftWarning(canvas: Canvas) {
        if (rigDualPreview != null || width <= 0 || height <= 0) return
        val snap = liveLaserDriftMonitor?.latest ?: return
        if (snap.status != LiveLaserDriftMonitor.Status.WARN) return
        val driftMm = if (snap.driftMm.isFinite() && snap.driftMm > 0.0) snap.driftMm else return
        val tenths = kotlin.math.round(driftMm * 10.0).toInt().coerceAtLeast(1)
        if (tenths != lastDriftWarnTenths) {
            lastDriftWarnTenths = tenths
            lastDriftWarnLabel = String.format(java.util.Locale.US, "⚠ LASER DRIFT %.1f mm", tenths * 0.1)
        }
        val text = lastDriftWarnLabel
        val severe = tenths >= 45 // >= 4.5 mm -> red, 2.0..4.4 mm -> amber
        driftWarnBgPaint.color = if (severe) Color.argb(232, 38, 10, 10) else Color.argb(226, 26, 15, 7)
        driftWarnBorderPaint.color = if (severe) Color.rgb(239, 68, 68) else Color.rgb(245, 158, 11)
        driftWarnTextPaint.color = if (severe) Color.rgb(254, 226, 226) else Color.rgb(254, 243, 199)

        val tw = driftWarnTextPaint.measureText(text)
        val padH = 12f * dp
        val bh = 26f * dp
        val bw = (tw + padH * 2f).coerceAtMost(width - 24f * dp)
        val cx = width * 0.5f
        val top = (previewScreenRect.top + 10f * dp).coerceAtLeast(10f * dp)
        driftWarnRect.set(cx - bw * 0.5f, top, cx + bw * 0.5f, top + bh)
        val radius = bh * 0.5f
        canvas.drawRoundRect(driftWarnRect, radius, radius, driftWarnBgPaint)
        canvas.drawRoundRect(driftWarnRect, radius, radius, driftWarnBorderPaint)
        val fm = driftWarnTextPaint.fontMetrics
        val baseline = driftWarnRect.centerY() - (fm.ascent + fm.descent) * 0.5f
        canvas.drawText(text, cx, baseline, driftWarnTextPaint)
    }

    /**
     * Draws a live laser-line straightness & mount-alignment indicator: subtle dashed level guide
     * hairlines on the camera frame plus a compact top-center pill reporting tilt angle, twist
     * direction, centering offset, and optical bow (px). Tap the pill to toggle the guide lines.
     */
    private fun drawLaserStraightnessIndicator(
        canvas: Canvas,
        r: FrameResult,
        fw: Float,
        fh: Float,
        rot: Int,
        rw: Float,
        rh: Float,
        s: Float,
        ox: Float,
        oy: Float,
    ) {
        var rawOffset = -1
        var rawCount = 0
        r.forEachLayer { kind, stride, count, offset ->
            if (kind == Layer.LASER_RAW && stride == 2 && count > rawCount) {
                rawOffset = offset
                rawCount = count
            }
        }
        val reading = laserStraightTracker.update(
            coords = if (rawOffset >= 0) r.data else null,
            offset = rawOffset,
            count = rawCount,
            frameW = fw,
            frameH = fh,
            sensorOrientationDeg = rot,
            nowMs = SystemClock.uptimeMillis(),
        )
        if (reading == null) {
            laserStraightPillRect.setEmpty()
            return
        }

        val accentColor = when (reading.grade) {
            LaserLineStraightnessAnalyzer.Grade.STRAIGHT -> Color.rgb(34, 229, 139)
            LaserLineStraightnessAnalyzer.Grade.GOOD -> Color.rgb(56, 189, 248)
            LaserLineStraightnessAnalyzer.Grade.TILTED -> Color.rgb(245, 158, 11)
            LaserLineStraightnessAnalyzer.Grade.CROOKED -> Color.rgb(239, 68, 68)
        }

        // 1. Optional dashed level reference lines across the preview.
        if (laserStraightGuideOn) {
            val left = previewScreenRect.left
            val right = previewScreenRect.right
            val top = previewScreenRect.top
            val bottom = previewScreenRect.bottom
            val centerX = ox + rw * 0.5f * s
            val centerY = oy + rh * 0.5f * s
            val midX = ox + reading.midX * s
            val midY = oy + reading.midY * s
            val tick = 7f * dp

            val nearCenter = abs(reading.centerOffsetPct) <= 3.5
            laserStraightCenterDashPaint.color = if (nearCenter) {
                Color.argb(155, Color.red(accentColor), Color.green(accentColor), Color.blue(accentColor))
            } else {
                Color.argb(95, 226, 232, 240)
            }
            laserStraightLocalDashPaint.color = Color.argb(
                if (reading.grade == LaserLineStraightnessAnalyzer.Grade.STRAIGHT) 145 else 195,
                Color.red(accentColor),
                Color.green(accentColor),
                Color.blue(accentColor),
            )
            laserStraightTickPaint.color = accentColor

            if (reading.isScreenHorizontal) {
                canvas.drawLine(left, centerY, right, centerY, laserStraightCenterDashPaint)
                canvas.drawLine(centerX, centerY - tick, centerX, centerY + tick, laserStraightCenterDashPaint)
                if (!nearCenter) {
                    canvas.drawLine(left, midY, right, midY, laserStraightLocalDashPaint)
                }
            } else {
                canvas.drawLine(centerX, top, centerX, bottom, laserStraightCenterDashPaint)
                canvas.drawLine(centerX - tick, centerY, centerX + tick, centerY, laserStraightCenterDashPaint)
                if (!nearCenter) {
                    canvas.drawLine(midX, top, midX, bottom, laserStraightLocalDashPaint)
                }
            }

            // Crisp end-markers at the measured stripe extents so tilt vs the dashed guide stands out.
            val ex0 = ox + reading.x0 * s
            val ey0 = oy + reading.y0 * s
            val ex1 = ox + reading.x1 * s
            val ey1 = oy + reading.y1 * s
            val endR = 5.5f * dp
            if (reading.isScreenHorizontal) {
                canvas.drawLine(ex0, ey0 - endR, ex0, ey0 + endR, laserStraightTickPaint)
                canvas.drawLine(ex1, ey1 - endR, ex1, ey1 + endR, laserStraightTickPaint)
            } else {
                canvas.drawLine(ex0 - endR, ey0, ex0 + endR, ey0, laserStraightTickPaint)
                canvas.drawLine(ex1 - endR, ey1, ex1 + endR, ey1, laserStraightTickPaint)
            }
        }

        // 2. Compact top-center alignment pill (tappable to toggle dashed guides).
        val loc = java.util.Locale.US
        val badgeText = reading.grade.label
        val tiltStr = when {
            abs(reading.tiltDeg) < 0.35 -> "0.0° ✓"
            reading.tiltDeg > 0.0 -> String.format(loc, "+%.1f° ↺", reading.tiltDeg)
            else -> String.format(loc, "%.1f° ↻", reading.tiltDeg)
        }
        val posStr = if (abs(reading.centerOffsetPct) <= 3.5) {
            "Center"
        } else if (reading.isScreenHorizontal) {
            val arrow = if (reading.centerOffsetPct < 0.0) "↑" else "↓"
            String.format(loc, "%.0f%% %s", abs(reading.centerOffsetPct), arrow)
        } else {
            val arrow = if (reading.centerOffsetPct < 0.0) "←" else "→"
            String.format(loc, "%.0f%% %s", abs(reading.centerOffsetPct), arrow)
        }
        val line1 = "$tiltStr · $posStr"
        val axisTag = if (reading.isScreenHorizontal) "H" else "V"
        val stereoWarn = if (hasStereoRigForStraightness && !reading.isSensorShortAxis) " · Stereo ∥" else ""
        val guideTag = if (!laserStraightGuideOn) " · Guide OFF" else ""
        val line2 = String.format(
            loc,
            "Flat ±%.1fpx · Bow %.1fpx · %s · %.0f%%%s%s",
            reading.rmsPx,
            reading.bowPx,
            axisTag,
            reading.spanFrac * 100.0,
            stereoWarn,
            guideTag,
        )

        val padH = 9f * dp
        val padV = 6f * dp
        val badgePadX = 5f * dp
        val badgeW = laserStraightBadgeTextPaint.measureText(badgeText) + badgePadX * 2f
        val row1W = badgeW + 6f * dp + laserStraightTitlePaint.measureText(line1)
        val row2W = laserStraightSubPaint.measureText(line2)
        val maxW = (width - 122f * dp).coerceAtLeast(160f * dp)
        val boxW = (maxOf(row1W, row2W) + padH * 2f).coerceAtMost(maxW)
        val boxH = padV * 2f + 24.5f * dp
        val idealLeft = (width - boxW) * 0.5f
        val left = idealLeft.coerceIn(10f * dp, (width - 110f * dp - boxW).coerceAtLeast(10f * dp))
        val top = (previewScreenRect.top + 10f * dp).coerceAtLeast(10f * dp)

        laserStraightPillRect.set(left, top, left + boxW, top + boxH)
        laserStraightBorderPaint.color = accentColor
        canvas.drawRoundRect(laserStraightPillRect, 8f * dp, 8f * dp, laserStraightBgPaint)
        canvas.drawRoundRect(laserStraightPillRect, 8f * dp, 8f * dp, laserStraightBorderPaint)

        val y1 = laserStraightPillRect.top + padV + 9.5f * dp
        val bx = laserStraightPillRect.left + padH
        laserStraightBadgeRect.set(bx, y1 - 9.2f * dp, bx + badgeW, y1 + 2.0f * dp)
        laserStraightBadgeBgPaint.color = accentColor
        canvas.drawRoundRect(laserStraightBadgeRect, 3.5f * dp, 3.5f * dp, laserStraightBadgeBgPaint)
        canvas.drawText(badgeText, bx + badgePadX, y1 - 0.8f * dp, laserStraightBadgeTextPaint)
        canvas.drawText(line1, bx + badgeW + 6f * dp, y1, laserStraightTitlePaint)

        val y2 = laserStraightPillRect.bottom - padV
        canvas.drawText(line2, laserStraightPillRect.left + padH, y2, laserStraightSubPaint)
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
        val strokeP = if (aimBoxBusy || aimViewCount > 0) aimActiveStrokePaint else aimStrokePaint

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

        // Compact 2-angle capture badge directly beneath the reticle
        val tag = when {
            aimBoxBusy -> "MASKING…"
            aimViewCount == 1 -> "LONG ✓ · AIM WIDE 2/2"
            else -> "AIM LONG 1/2"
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

        // Compact floating pill right beneath the reticle (hidden in Clean Mode unless holding a depth jump).
        if (compactAfBadge && !hud.holdingJump) return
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
        // Zero-lag 60 Hz reprojection: re-project the immovable world-space 3D Scan Box right at
        // draw time using the latest 60 Hz Wide timestamp + 480 Hz IMU propagation so moving the
        // phone never lags or swims 50 ms behind the live video frame!
        var activeCorners: FloatArray? = u.cornersPx
        var activeGizmoPx: FloatArray? = u.gizmoAxesPx
        var activeGizmoLen: FloatArray? = u.gizmoStemLenM
        var clippedEdgeCount = 0
        var usedLivePose = false
        val anchorNow = targetTracker?.anchor
        if (u.anchored3D && anchorNow != null) {
            val livePose = liveBoxPoseProvider?.invoke(liveBoxK4, liveBoxDist5, liveBoxWH2)
            if (livePose != null) {
                usedLivePose = true
                val flags = TargetTracker3D.projectAnchorLive60Hz(
                    a = anchorNow,
                    pose = livePose,
                    fx = liveBoxK4[0], fy = liveBoxK4[1],
                    cx = liveBoxK4[2], cy = liveBoxK4[3],
                    dist = liveBoxDist5,
                    outCorners16 = liveBoxCorners16,
                    outClippedEdges48 = liveBoxEdges48,
                    outEdgeIsTop12 = liveBoxEdgeIsTop12,
                    outGizmo12 = liveBoxGizmo12,
                    outGizmoLens3 = liveBoxGizmoLens3,
                )
                if ((flags and 1) != 0) {
                    activeCorners = liveBoxCorners16
                } else {
                    activeCorners = null
                    clippedEdgeCount = (flags ushr 8) and 0xFF
                }
                if ((flags and 2) != 0) {
                    activeGizmoPx = liveBoxGizmo12
                    activeGizmoLen = liveBoxGizmoLens3
                } else {
                    activeGizmoPx = null
                    activeGizmoLen = null
                }
                // If all 8 corners are genuinely behind the camera at the live pose, hide cleanly
                // without falling back to a stale 2D bracket (onSurfaceTextureUpdated drives 60 Hz redraws).
                if (activeCorners == null && clippedEdgeCount == 0) {
                    gizmoScreenValid = false
                    return
                }
            }
        }
        if (usedLivePose && activeCorners == null && clippedEdgeCount == 0) {
            gizmoScreenValid = false
            return
        }
        val c3d = activeCorners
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
            val gPx = activeGizmoPx
            val gLen = activeGizmoLen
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
        } else if (clippedEdgeCount > 0) {
            // Close-up 3D near-plane-clipped wireframe (keeps edges rock-solid in 3D when 1+ corners go behind lens).
            gizmoScreenValid = false
            m.mapPoints(liveBoxEdges48, 0, liveBoxEdges48, 0, clippedEdgeCount * 2)
            var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY
            for (e in 0 until clippedEdgeCount) {
                val off = e * 4
                val x0 = liveBoxEdges48[off]; val y0 = liveBoxEdges48[off + 1]
                val x1 = liveBoxEdges48[off + 2]; val y1 = liveBoxEdges48[off + 3]
                canvas.drawLine(x0, y0, x1, y1, if (liveBoxEdgeIsTop12[e]) activePaint else dimPaint)
                val cx0 = x0.coerceIn(0f, width.toFloat()); val cx1 = x1.coerceIn(0f, width.toFloat())
                val cy0 = y0.coerceIn(0f, height.toFloat()); val cy1 = y1.coerceIn(0f, height.toFloat())
                if (cx0 < minX) minX = cx0; if (cx0 > maxX) maxX = cx0
                if (cx1 < minX) minX = cx1; if (cx1 > maxX) maxX = cx1
                if (cy0 < minY) minY = cy0; if (cy1 < minY) minY = cy1
            }
            badgeAnchorCx = if (minX.isFinite() && maxX.isFinite()) (minX + maxX) * 0.5f else width * 0.5f
            badgeAnchorTop = if (minY.isFinite()) minY else 24f * dp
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
            u.laserInTargetCount > 0 -> " · ${u.laserInTargetCount} pts"
            else -> ""
        }
        val kind = when {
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
        val gateBadge = vio?.takeIf { it.object3DGateActive && it.userTrackRoiTotalCount > 0 }?.let { vs ->
            val inCnt = vs.userTrackRoiInCount
            val totCnt = vs.userTrackRoiTotalCount
            val pct = ((inCnt * 100f) / totCnt).toInt().coerceIn(0, 100)
            " · Gate $pct% ($inCnt/$totCnt)"
        } ?: ""
        val label = "$kind · $distStr$sliceTag$gateBadge$tagBadge"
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

    private fun updateTrackRoiScreenRect() {
        val pr = previewScreenRect
        if (pr.isEmpty || pr.width() < 2f || pr.height() < 2f) {
            trackRoiScreenRect.setEmpty()
            return
        }
        val pw = pr.width()
        val ph = pr.height()
        val minDim = min(pw, ph)
        val side = (trackRoiSizeFrac.coerceIn(TRACK_ROI_MIN_SIZE_FRAC, TRACK_ROI_MAX_SIZE_FRAC) * minDim)
            .coerceIn(32f * dp, minDim)
        val half = side * 0.5f
        val cx = (pr.left + trackRoiCenterX.coerceIn(0f, 1f) * pw)
            .coerceIn(pr.left + half, (pr.right - half).coerceAtLeast(pr.left + half))
        val cy = (pr.top + trackRoiCenterY.coerceIn(0f, 1f) * ph)
            .coerceIn(pr.top + half, (pr.bottom - half).coerceAtLeast(pr.top + half))
        trackRoiScreenRect.set(cx - half, cy - half, cx + half, cy + half)
    }

    private fun computeTrackRoiWideNorm(out4: FloatArray): Boolean {
        if (trackRoiScreenRect.isEmpty || lastFrameW <= 0f || lastFrameH <= 0f) return false
        if (!m.invert(invM)) return false
        roiCornerPtsBuf[0] = trackRoiScreenRect.left
        roiCornerPtsBuf[1] = trackRoiScreenRect.top
        roiCornerPtsBuf[2] = trackRoiScreenRect.right
        roiCornerPtsBuf[3] = trackRoiScreenRect.bottom
        invM.mapPoints(roiCornerPtsBuf)
        val u0 = minOf(roiCornerPtsBuf[0], roiCornerPtsBuf[2]) / lastFrameW
        val u1 = maxOf(roiCornerPtsBuf[0], roiCornerPtsBuf[2]) / lastFrameW
        val v0 = minOf(roiCornerPtsBuf[1], roiCornerPtsBuf[3]) / lastFrameH
        val v1 = maxOf(roiCornerPtsBuf[1], roiCornerPtsBuf[3]) / lastFrameH
        out4[0] = u0.coerceIn(0f, 1f)
        out4[1] = v0.coerceIn(0f, 1f)
        out4[2] = u1.coerceIn(0f, 1f)
        out4[3] = v1.coerceIn(0f, 1f)
        return (out4[2] - out4[0]) > 0.02f && (out4[3] - out4[1]) > 0.02f
    }

    private fun pushTrackRoiWideNormIfNeeded(force: Boolean) {
        val cb = onTrackRoiLiveChanged ?: return
        val changed = force || roiNeedSyncPush ||
            !lastPushedRoiWideNorm[0].isFinite() ||
            kotlin.math.abs(roiWideNormBuf[0] - lastPushedRoiWideNorm[0]) > 0.002f ||
            kotlin.math.abs(roiWideNormBuf[1] - lastPushedRoiWideNorm[1]) > 0.002f ||
            kotlin.math.abs(roiWideNormBuf[2] - lastPushedRoiWideNorm[2]) > 0.002f ||
            kotlin.math.abs(roiWideNormBuf[3] - lastPushedRoiWideNorm[3]) > 0.002f
        if (!changed) return
        lastPushedRoiWideNorm[0] = roiWideNormBuf[0]
        lastPushedRoiWideNorm[1] = roiWideNormBuf[1]
        lastPushedRoiWideNorm[2] = roiWideNormBuf[2]
        lastPushedRoiWideNorm[3] = roiWideNormBuf[3]
        roiNeedSyncPush = false
        cb.invoke(roiWideNormBuf[0], roiWideNormBuf[1], roiWideNormBuf[2], roiWideNormBuf[3])
    }

    private fun hitTrackRoi(x: Float, y: Float): Int {
        if (!trackRoiEnabled || rigDualPreview != null || trackRoiScreenRect.isEmpty) return ROI_DRAG_NONE
        val r = trackRoiScreenRect
        val cornerHitR = 28f * dp
        val cx = floatArrayOf(r.left, r.right, r.right, r.left)
        val cy = floatArrayOf(r.top, r.top, r.bottom, r.bottom)
        val modes = intArrayOf(ROI_DRAG_TL, ROI_DRAG_TR, ROI_DRAG_BR, ROI_DRAG_BL)
        var bestMode = ROI_DRAG_NONE
        var bestDist = cornerHitR
        for (i in 0 until 4) {
            val d = hypot(x - cx[i], y - cy[i])
            if (d <= bestDist) {
                bestDist = d
                bestMode = modes[i]
            }
        }
        if (bestMode != ROI_DRAG_NONE) return bestMode

        val pillPad = 10f * dp
        if (!trackRoiPillRect.isEmpty &&
            x >= trackRoiPillRect.left - pillPad && x <= trackRoiPillRect.right + pillPad &&
            y >= trackRoiPillRect.top - pillPad && y <= trackRoiPillRect.bottom + pillPad
        ) {
            return ROI_DRAG_MOVE
        }

        val edgeHit = 20f * dp
        val nearHoriz = x >= r.left - edgeHit && x <= r.right + edgeHit &&
            (kotlin.math.abs(y - r.top) <= edgeHit || kotlin.math.abs(y - r.bottom) <= edgeHit)
        val nearVert = y >= r.top - edgeHit && y <= r.bottom + edgeHit &&
            (kotlin.math.abs(x - r.left) <= edgeHit || kotlin.math.abs(x - r.right) <= edgeHit)
        return if (nearHoriz || nearVert) ROI_DRAG_MOVE else ROI_DRAG_NONE
    }

    private fun drawTrackRoiSquare(canvas: Canvas, labelPrefix: String = "TRACK 70%+") {
        updateTrackRoiScreenRect()
        val r = trackRoiScreenRect
        if (r.isEmpty) return
        if (computeTrackRoiWideNorm(roiWideNormBuf)) {
            pushTrackRoiWideNormIfNeeded(force = false)
        }

        val vs = vio
        val inCnt = vs?.userTrackRoiInCount ?: 0
        val totCnt = vs?.userTrackRoiTotalCount ?: 0
        val pct = if (totCnt > 0) ((inCnt * 100f) / totCnt).toInt().coerceIn(0, 100) else -1
        val targetPct = trackRoiQuotaPct.coerceIn(30, 95)
        val accent = when {
            roiDragMode != ROI_DRAG_NONE -> Color.rgb(250, 204, 21) // bright amber while actively dragging
            pct >= targetPct -> Color.rgb(34, 229, 139) // emerald when target quota is met
            pct in 0 until targetPct -> Color.rgb(245, 158, 11) // amber when surface inside square is sparse
            else -> Color.rgb(56, 189, 248) // cyan idle / pre-VIO
        }
        roiFillPaint.color = Color.argb(16, Color.red(accent), Color.green(accent), Color.blue(accent))
        roiDashPaint.color = accent
        roiBracketPaint.color = accent
        roiHandleFillPaint.color = accent
        roiPillBorderPaint.color = accent

        // Subtle fill + high-contrast dashed perimeter
        canvas.drawRect(r, roiFillPaint)
        canvas.drawRect(r, roiDashHaloPaint)
        canvas.drawRect(r, roiDashPaint)

        // Bold L-shaped corner brackets
        val arm = min(r.width() * 0.22f, 20f * dp)
        fun drawBracket(x0: Float, y0: Float, dx: Float, dy: Float, p: Paint) {
            canvas.drawLine(x0, y0, x0 + dx, y0, p)
            canvas.drawLine(x0, y0, x0, y0 + dy, p)
        }
        drawBracket(r.left, r.top, arm, arm, roiBracketHaloPaint)
        drawBracket(r.right, r.top, -arm, arm, roiBracketHaloPaint)
        drawBracket(r.right, r.bottom, -arm, -arm, roiBracketHaloPaint)
        drawBracket(r.left, r.bottom, arm, -arm, roiBracketHaloPaint)

        drawBracket(r.left, r.top, arm, arm, roiBracketPaint)
        drawBracket(r.right, r.top, -arm, arm, roiBracketPaint)
        drawBracket(r.right, r.bottom, -arm, -arm, roiBracketPaint)
        drawBracket(r.left, r.bottom, arm, -arm, roiBracketPaint)

        // 4 circular corner resize handles (zero per-frame allocations)
        fun drawHandle(hx: Float, hy: Float, mode: Int) {
            val active = roiDragMode == mode
            val hr = (if (active) 8.5f else 6.5f) * dp
            canvas.drawCircle(hx, hy, hr + 2.0f * dp, roiHandleHaloPaint)
            canvas.drawCircle(hx, hy, hr, roiHandleFillPaint)
            canvas.drawCircle(hx, hy, hr, roiHandleRingPaint)
        }
        drawHandle(r.left, r.top, ROI_DRAG_TL)
        drawHandle(r.right, r.top, ROI_DRAG_TR)
        drawHandle(r.right, r.bottom, ROI_DRAG_BR)
        drawHandle(r.left, r.bottom, ROI_DRAG_BL)

        // Top move/status pill
        val label = if (totCnt > 0) {
            "$labelPrefix · $inCnt/$totCnt ($pct%)"
        } else {
            "$labelPrefix · DRAG CORNERS"
        }
        val tw = roiPillTextPaint.measureText(label)
        val padH = 8f * dp
        val bh = 19f * dp
        val bw = tw + padH * 2f
        val pr = previewScreenRect
        val minBx = (if (!pr.isEmpty) pr.left else 0f) + 6f * dp
        val maxBx = ((if (!pr.isEmpty) pr.right else width.toFloat()) - bw - 6f * dp).coerceAtLeast(minBx)
        val bx = (r.centerX() - bw * 0.5f).coerceIn(minBx, maxBx)
        val minBy = (if (!pr.isEmpty) pr.top else 0f) + 6f * dp
        val by = (r.top - bh - 6f * dp).coerceAtLeast(minBy)
        trackRoiPillRect.set(bx, by, bx + bw, by + bh)
        canvas.drawRoundRect(trackRoiPillRect, 9.5f * dp, 9.5f * dp, roiPillBgPaint)
        canvas.drawRoundRect(trackRoiPillRect, 9.5f * dp, 9.5f * dp, roiPillBorderPaint)
        canvas.drawText(label, bx + bw * 0.5f, by + bh - 5.5f * dp, roiPillTextPaint)
    }

    companion object {
        private const val GIZMO_RESIZE_HOLD_MS = 3000L
        private const val TRACK_ROI_MIN_SIZE_FRAC = 0.18f
        private const val TRACK_ROI_MAX_SIZE_FRAC = 0.92f
        private const val ROI_DRAG_NONE = 0
        private const val ROI_DRAG_MOVE = 1
        private const val ROI_DRAG_TL = 2
        private const val ROI_DRAG_TR = 3
        private const val ROI_DRAG_BR = 4
        private const val ROI_DRAG_BL = 5
    }
}
