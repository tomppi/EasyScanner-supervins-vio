package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Board-free rigid laser-plane calibrator powered by converged SuperVINS 3D landmarks.
 *
 * Unlike 15 mm Wide↔Ultrawide stereo triangulation (which suffers from short-baseline `(d, nz)`
 * ambiguity and Wide OIS bias), SuperVINS uses fixed-focus Ultrawide Stereo-VIO with a
 * 200–400 mm motion baseline. Pointing the phone at **any flat textured surface** (wooden desk,
 * patterned mat, cardboard, textured wall) while sweeping across ~15–45 cm and rotating >= 75°:
 *
 * 1. Fuses all accumulated flat-surface VIO landmarks + loop anchors into **one** full-desk world
 *    plane `Π_w: n_w · P_w + d_w = 0` via Huber-IRLS SVD (eliminating noisy per-frame close-range
 *    patch tilt).
 * 2. Stores raw calibration frames `(T_cw, undistorted Wide laser rays)` stratified across 2D
 *    `(20 mm depth bin × 90° azimuth quadrant)` cells so opposing viewing directions never
 *    overwrite each other and VIO/desk tilt biases cancel directly during calibration.
 * 3. On every solve, re-intersects all stored rays against the latest fused full-desk plane `Π_w`,
 *    solves an initial plane via cell-balanced RANSAC + Huber-IRLS SVD, then polishes `(n, d)`
 *    via exact analytical 3-DoF Huber Gauss-Newton minimizing end-to-end 3D world-desk
 *    reconstruction error `e_desk = b * (n_c · r) / (n · r) + d_c`.
 */
class VioSurfaceLaserCalibrator {

    data class Status(
        val surfaceDetected: Boolean,
        val surfaceInliers: Int,
        val surfaceMadMm: Double,
        val framesAccepted: Int,
        val totalPoints: Int,
        val requiredPoints: Int,
        val activeBins: Int,
        val requiredBins: Int,
        val zSpanMm: Double,
        val requiredSpanMm: Double,
        val locked: AutoLaserPlane.PlaneModel?,
        val zMinMm: Double = Double.NaN,
        val zMaxMm: Double = Double.NaN,
        val binFill: FloatArray = FloatArray(0),
        val azimuthSpanDeg: Double = 0.0,
        val deskMadMm: Double = Double.NaN,
        val laserPaused: Boolean = false,
    )

    /** Lightweight per-frame diagnostic snapshot logged at 1 Hz during board-free plane refit. */
    data class Diag(
        val lmCount: Int = 0,
        val anchorCount: Int = 0,
        val frontCount: Int = 0,
        val bestInliers: Int = 0,
        val inlierFrac: Double = 0.0,
        val surfaceMadMm: Double = Double.NaN,
        val laserCount: Int = 0,
        val addedPoints: Int = 0,
        val rejectReason: String = "idle",
        val solveReason: String = "idle",
    )

    /**
     * Live camera-pixel projection of converged VIO 3D landmarks (classified on/off the flat
     * surface plane) and saved LighterGlue virtual-anchor 3D marks, shown on [OverlayView] while
     * refitting the laser plane.
     */
    data class RefitOverlay(
        val surfaceInlierPx: FloatArray,
        val surfaceInlierCount: Int,
        val offPlanePx: FloatArray,
        val offPlaneCount: Int,
        val anchorMarkPx: FloatArray,
        val anchorMarkCount: Int,
        val surfaceDetected: Boolean,
        val surfaceMadMm: Double,
        val activeBins: Int,
        val requiredBins: Int,
        val zSpanMm: Double,
        val requiredSpanMm: Double,
        val totalPoints: Int,
        val requiredPoints: Int,
        val lockedBaselineMm: Double,
        val zMinMm: Double = Double.NaN,
        val zMaxMm: Double = Double.NaN,
        val binFill: FloatArray = FloatArray(0),
        val lockedPlane: AutoLaserPlane.PlaneModel? = null,
        val framesAccepted: Int = 0,
        val rejectReason: String = "idle",
        val azimuthSpanDeg: Double = 0.0,
        val deskMadMm: Double = Double.NaN,
        val laserPaused: Boolean = false,
    )

    private data class WorldPlane(
        val nx: Double,
        val ny: Double,
        val nz: Double,
        val dMm: Double,
        val madMm: Double,
        val inlierCount: Int,
        val cx: Double,
        val cy: Double,
        val cz: Double,
    )

    /**
     * Compact raw calibration frame retained in the 2D `(Z-bin × azimuth-quadrant)` reservoir.
     * Stores the surface plane in **Wide camera coordinates** `(camNcx, camNcy, camNcz, camDcMm)`
     * so frames remain 100% invariant across future live VIO loop-closure world shifts (30–40 mm)
     * and VIO reboots, while frames within the active `(reboot, loop, surface)` epoch still refresh
     * `(camNcx..camDcMm)` from the latest full-desk fused plane `Π_w`.
     */
    private class CalibFrame(
        val pose: RigidPose,
        val rx: FloatArray,
        val ry: FloatArray,
        val azDeg: Double,
        val zBin: Int,
        val azQuad: Int,
        val zMedMm: Double,
        val surfaceEpoch: Int,
        val surfaceMadMm: Double,
        var camNcx: Double,
        var camNcy: Double,
        var camNcz: Double,
        var camDcMm: Double,
        val fallbackPtsMm: FloatArray,
    )

    @Volatile
    var lockedPlane: AutoLaserPlane.PlaneModel? = null
        private set

    @Volatile
    var lastStatus: Status = Status(
        surfaceDetected = false,
        surfaceInliers = 0,
        surfaceMadMm = Double.NaN,
        framesAccepted = 0,
        totalPoints = 0,
        requiredPoints = MIN_POINTS_TO_LOCK,
        activeBins = 0,
        requiredBins = MIN_Z_BINS_TO_LOCK,
        zSpanMm = 0.0,
        requiredSpanMm = MIN_Z_SPAN_MM,
        locked = null,
    )
        private set

    @Volatile
    var lastOverlay: RefitOverlay? = null
        private set

    @Volatile
    var lastDiag: Diag = Diag()
        private set

    private val numBins = ((MAX_Z_MM - MIN_Z_MM) / BIN_WIDTH_MM).toInt()
    private val cellFrames = Array(numBins * AZ_QUADRANTS) { ArrayList<CalibFrame>(MAX_FRAMES_PER_CELL) }

    private var framesAccepted = 0
    private var framesSinceRefine = 0
    private var lastRebootEpoch = -1
    private var lastLoopClosureEpoch = -1
    private var loopSettleCountdown = 0
    private var surfaceEpoch = 0
    private var consecutiveSurfaceMisses = 0
    private var consecutiveDriftFrames = 0
    private var lastFitBestInliers = 0
    private var lastFitInlierFrac = 0.0
    private var lastFitMadMm = Double.NaN
    private var lastFitReason = "idle"
    private var lastSolveReason = "idle"
    private val surfMadRing = DoubleArray(64)
    private var surfMadCount = 0
    private var surfMadCursor = 0

    // Persistent fused full-desk world surface plane & support landmarks across the entire sweep.
    private var cachedSurface: WorldPlane? = null
    private var refitOverlayFrameCounter = 0
    private val cachedSupportX = DoubleArray(MAX_SUPPORT_CACHE)
    private val cachedSupportY = DoubleArray(MAX_SUPPORT_CACHE)
    private val cachedSupportZ = DoubleArray(MAX_SUPPORT_CACHE)
    private var cachedSupportCount = 0
    private var cachedSupportCursor = 0

    @Synchronized
    fun reset() {
        lockedPlane = null
        lastOverlay = null
        lastDiag = Diag()
        for (cell in cellFrames) cell.clear()
        framesAccepted = 0
        framesSinceRefine = 0
        lastLoopClosureEpoch = -1
        loopSettleCountdown = 0
        surfaceEpoch = 0
        consecutiveSurfaceMisses = 0
        consecutiveDriftFrames = 0
        lastSolveReason = "idle"
        surfMadCount = 0
        surfMadCursor = 0
        refitOverlayFrameCounter = 0
        clearSurfaceCache()
        lastStatus = Status(
            surfaceDetected = false,
            surfaceInliers = 0,
            surfaceMadMm = Double.NaN,
            framesAccepted = 0,
            totalPoints = 0,
            requiredPoints = MIN_POINTS_TO_LOCK,
            activeBins = 0,
            requiredBins = MIN_Z_BINS_TO_LOCK,
            zSpanMm = 0.0,
            requiredSpanMm = MIN_Z_SPAN_MM,
            locked = null,
            azimuthSpanDeg = 0.0,
            deskMadMm = Double.NaN,
        )
    }

    @Synchronized
    fun clearOverlay() {
        lastOverlay = null
    }

    /**
     * Projects converged SuperVINS 3D landmarks (split into flat-surface inliers vs off-plane
     * points) and saved LighterGlue virtual-anchor 3D marks into Wide analysis pixels `(u, v)`
     * using live `K(D)` + Brown-Conrady distortion for real-time feedback while refitting the
     * laser plane.
     */
    /**
     * Handles a VIO reboot epoch transition identically from both [feed] and [updateRefitOverlay].
     * A VIO reboot only occurs after tracking diverged/crashed, so pre-reboot frames must never
     * remain mixed into [cellFrames] to poison the fresh post-reboot calibration.
     */
    private fun handleVioReboot(vioRebootEpoch: Int) {
        if (lastRebootEpoch >= 0 && vioRebootEpoch != lastRebootEpoch) {
            val prevLocked = lockedPlane
            reset()
            // Keep any already-locked GOOD plane intact; otherwise discard diverged pre-reboot samples.
            if (prevLocked != null && prevLocked.qualityGrade() == AutoLaserPlane.QualityGrade.GOOD) {
                lockedPlane = prevLocked
            }
        }
        lastRebootEpoch = vioRebootEpoch
    }

    @Synchronized
    fun updateRefitOverlay(
        worldLandmarksM: FloatArray,
        loopAnchorPointsM: FloatArray,
        poseWorldToCam: RigidPose,
        wideCam: StereoLaserTriangulator.CameraModel,
        vioRebootEpoch: Int = 0,
        laserPaused: Boolean = false,
    ): RefitOverlay {
        handleVioReboot(vioRebootEpoch)

        val r = poseWorldToCam.r
        val txMm = poseWorldToCam.t[0] * 1000.0
        val tyMm = poseWorldToCam.t[1] * 1000.0
        val tzMm = poseWorldToCam.t[2] * 1000.0
        val camWx = -(r[0] * txMm + r[3] * tyMm + r[6] * tzMm)
        val camWy = -(r[1] * txMm + r[4] * tyMm + r[7] * tzMm)
        val camWz = -(r[2] * txMm + r[5] * tyMm + r[8] * tzMm)

        val nLm = worldLandmarksM.size / 3
        val nAnc = loopAnchorPointsM.size / 3
        // Evaluate flat surface read-only (never wiping cachedSurface from the 30 Hz overlay path)
        // using BOTH live SuperVINS landmarks and saved LighterGlue virtual-anchor 3D marks.
        // Once cachedSurface exists, refresh the read-only 280-iter RANSAC every 3rd frame (10 Hz)
        // instead of re-solving at 30 Hz on top of `feed()`.
        var activeSurf = cachedSurface
        if (nLm + nAnc >= MIN_CACHE_VERIFY_LANDMARKS && txMm.isFinite() && tyMm.isFinite() && tzMm.isFinite()) {
            val shouldResolve = (activeSurf == null) || ((refitOverlayFrameCounter++ % 3) == 0)
            if (shouldResolve) {
                val cap = min(MAX_FRONT_POINTS, nLm + nAnc)
                val fxW = DoubleArray(cap)
                val fyW = DoubleArray(cap)
                val fzW = DoubleArray(cap)
                val nFront = collectFrontPoints(
                    worldLandmarksM, loopAnchorPointsM, r, txMm, tyMm, tzMm, fxW, fyW, fzW,
                )
                activeSurf = resolveSurfacePlane(
                    fxW, fyW, fzW, nFront, camWx, camWy, camWz, mutateCache = false,
                )
            }
        } else if (nLm + nAnc < MIN_CACHE_VERIFY_LANDMARKS) {
            activeSurf = null
        }

        val inPx = FloatArray(nLm * 2)
        val offPx = FloatArray(nLm * 2)
        var inCnt = 0
        var offCnt = 0
        val uv = FloatArray(2)
        for (i in 0 until nLm) {
            val wx = worldLandmarksM[i * 3].toDouble() * 1000.0
            val wy = worldLandmarksM[i * 3 + 1].toDouble() * 1000.0
            val wz = worldLandmarksM[i * 3 + 2].toDouble() * 1000.0
            if (!projectWorldToWidePx(wx, wy, wz, r, txMm, tyMm, tzMm, wideCam, uv)) continue
            val onSurface = activeSurf != null &&
                abs(activeSurf.nx * wx + activeSurf.ny * wy + activeSurf.nz * wz + activeSurf.dMm) <= SURFACE_INLIER_MM
            if (onSurface) {
                inPx[inCnt * 2] = uv[0]
                inPx[inCnt * 2 + 1] = uv[1]
                inCnt++
            } else {
                offPx[offCnt * 2] = uv[0]
                offPx[offCnt * 2 + 1] = uv[1]
                offCnt++
            }
        }

        val ancPx = FloatArray(nAnc * 2)
        var ancCnt = 0
        for (i in 0 until nAnc) {
            val wx = loopAnchorPointsM[i * 3].toDouble() * 1000.0
            val wy = loopAnchorPointsM[i * 3 + 1].toDouble() * 1000.0
            val wz = loopAnchorPointsM[i * 3 + 2].toDouble() * 1000.0
            if (!projectWorldToWidePx(wx, wy, wz, r, txMm, tyMm, tzMm, wideCam, uv)) continue
            ancPx[ancCnt * 2] = uv[0]
            ancPx[ancCnt * 2 + 1] = uv[1]
            ancCnt++
        }

        val st = lastStatus
        val ov = RefitOverlay(
            surfaceInlierPx = if (inCnt * 2 == inPx.size) inPx else inPx.copyOf(inCnt * 2),
            surfaceInlierCount = inCnt,
            offPlanePx = if (offCnt * 2 == offPx.size) offPx else offPx.copyOf(offCnt * 2),
            offPlaneCount = offCnt,
            anchorMarkPx = if (ancCnt * 2 == ancPx.size) ancPx else ancPx.copyOf(ancCnt * 2),
            anchorMarkCount = ancCnt,
            surfaceDetected = activeSurf != null,
            surfaceMadMm = activeSurf?.madMm ?: Double.NaN,
            activeBins = st.activeBins,
            requiredBins = st.requiredBins,
            zSpanMm = st.zSpanMm,
            requiredSpanMm = st.requiredSpanMm,
            totalPoints = st.totalPoints,
            requiredPoints = st.requiredPoints,
            lockedBaselineMm = st.locked?.baselineMm ?: Double.NaN,
            zMinMm = st.zMinMm,
            zMaxMm = st.zMaxMm,
            binFill = st.binFill,
            lockedPlane = st.locked,
            framesAccepted = st.framesAccepted,
            rejectReason = lastDiag.rejectReason,
            azimuthSpanDeg = st.azimuthSpanDeg,
            deskMadMm = st.deskMadMm,
            laserPaused = laserPaused,
        )
        lastOverlay = ov
        return ov
    }

    private fun projectWorldToWidePx(
        wxMm: Double,
        wyMm: Double,
        wzMm: Double,
        r: DoubleArray,
        txMm: Double,
        tyMm: Double,
        tzMm: Double,
        cam: StereoLaserTriangulator.CameraModel,
        outUv: FloatArray,
    ): Boolean {
        if (!wxMm.isFinite() || !wyMm.isFinite() || !wzMm.isFinite()) return false
        val xc = r[0] * wxMm + r[1] * wyMm + r[2] * wzMm + txMm
        val yc = r[3] * wxMm + r[4] * wyMm + r[5] * wzMm + tyMm
        val zc = r[6] * wxMm + r[7] * wyMm + r[8] * wzMm + tzMm
        if (!zc.isFinite() || zc < 80.0 || zc > 2500.0) return false
        val xn = xc / zc
        val yn = yc / zc
        if (abs(xn) > 1.35 || abs(yn) > 1.15) return false
        val r2 = xn * xn + yn * yn
        val dist = cam.dist
        val k1 = if (dist.isNotEmpty()) dist[0] else 0.0
        val k2 = if (dist.size > 1) dist[1] else 0.0
        val p1 = if (dist.size > 2) dist[2] else 0.0
        val p2 = if (dist.size > 3) dist[3] else 0.0
        val k3 = if (dist.size > 4) dist[4] else 0.0
        val rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        val xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        val yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
        val u = cam.fx * xd + cam.cx
        val v = cam.fy * yd + cam.cy
        if (!u.isFinite() || !v.isFinite()) return false
        if (u < 0.0 || u >= cam.width.toDouble() || v < 0.0 || v >= cam.height.toDouble()) return false
        outUv[0] = u.toFloat()
        outUv[1] = v.toFloat()
        return true
    }

    private fun freezeActiveEpochFramesToCameraPlane() {
        val surf = cachedSurface ?: return
        for (cell in cellFrames) {
            for (f in cell) {
                if (f.surfaceEpoch != surfaceEpoch) continue
                val r = f.pose.r
                val txMm = f.pose.t[0] * 1000.0
                val tyMm = f.pose.t[1] * 1000.0
                val tzMm = f.pose.t[2] * 1000.0
                val ncx = r[0] * surf.nx + r[1] * surf.ny + r[2] * surf.nz
                val ncy = r[3] * surf.nx + r[4] * surf.ny + r[5] * surf.nz
                val ncz = r[6] * surf.nx + r[7] * surf.ny + r[8] * surf.nz
                val dcMm = surf.dMm - (ncx * txMm + ncy * tyMm + ncz * tzMm)
                if (ncz.isFinite() && dcMm.isFinite() && abs(ncz) >= MIN_SURFACE_VIEW_COS) {
                    f.camNcx = ncx
                    f.camNcy = ncy
                    f.camNcz = ncz
                    f.camDcMm = dcMm
                }
            }
        }
    }

    private fun clearSurfaceCache() {
        freezeActiveEpochFramesToCameraPlane()
        cachedSurface = null
        cachedSupportCount = 0
        cachedSupportCursor = 0
        consecutiveSurfaceMisses = 0
        consecutiveDriftFrames = 0
        surfaceEpoch++
    }

    /**
     * Collects live SuperVINS 3D landmarks plus spatially deduplicated LighterGlue virtual-anchor
     * 3D marks inside the forward Wide-matched frustum (`mm`, world frame).
     */
    private fun collectFrontPoints(
        worldLandmarksM: FloatArray,
        loopAnchorPointsM: FloatArray,
        r: DoubleArray,
        txMm: Double,
        tyMm: Double,
        tzMm: Double,
        outX: DoubleArray,
        outY: DoubleArray,
        outZ: DoubleArray,
    ): Int {
        val cap = outX.size
        var nFront = 0
        val nLm = worldLandmarksM.size / 3
        for (i in 0 until nLm) {
            if (nFront >= cap) break
            val wx = worldLandmarksM[i * 3].toDouble() * 1000.0
            val wy = worldLandmarksM[i * 3 + 1].toDouble() * 1000.0
            val wz = worldLandmarksM[i * 3 + 2].toDouble() * 1000.0
            if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
            val xc = r[0] * wx + r[1] * wy + r[2] * wz + txMm
            val yc = r[3] * wx + r[4] * wy + r[5] * wz + tyMm
            val zc = r[6] * wx + r[7] * wy + r[8] * wz + tzMm
            if (zc < LANDMARK_MIN_Z_MM || zc > LANDMARK_MAX_Z_MM) continue
            if (abs(xc / zc) > LANDMARK_MAX_TAN_X || abs(yc / zc) > LANDMARK_MAX_TAN_Y) continue
            outX[nFront] = wx; outY[nFront] = wy; outZ[nFront] = wz
            nFront++
        }
        val nAnc = loopAnchorPointsM.size / 3
        val dedupR2 = ANCHOR_FUSE_DEDUP_MM * ANCHOR_FUSE_DEDUP_MM
        for (i in 0 until nAnc) {
            if (nFront >= cap) break
            val wx = loopAnchorPointsM[i * 3].toDouble() * 1000.0
            val wy = loopAnchorPointsM[i * 3 + 1].toDouble() * 1000.0
            val wz = loopAnchorPointsM[i * 3 + 2].toDouble() * 1000.0
            if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue
            val xc = r[0] * wx + r[1] * wy + r[2] * wz + txMm
            val yc = r[3] * wx + r[4] * wy + r[5] * wz + tyMm
            val zc = r[6] * wx + r[7] * wy + r[8] * wz + tzMm
            if (zc < LANDMARK_MIN_Z_MM || zc > LANDMARK_MAX_Z_MM) continue
            if (abs(xc / zc) > LANDMARK_MAX_TAN_X || abs(yc / zc) > LANDMARK_MAX_TAN_Y) continue
            var dup = false
            for (j in 0 until nFront) {
                val dx = wx - outX[j]; val dy = wy - outY[j]; val dz = wz - outZ[j]
                if (dx * dx + dy * dy + dz * dz < dedupR2) {
                    dup = true
                    break
                }
            }
            if (!dup) {
                outX[nFront] = wx; outY[nFront] = wy; outZ[nFront] = wz
                nFront++
            }
        }
        return nFront
    }

    /**
     * Feeds one idle frame's converged SuperVINS 3D world landmarks (`[x0,y0,z0,...]` in metres),
     * optional drift-corrected LighterGlue virtual-anchor 3D marks ([loopAnchorPointsM]),
     * matching Wide camera `world -> camera` [RigidPose] (metres), and detected Wide laser pixels
     * `[u0, v0, ...]` into the VIO flat-surface laser-plane solver.
     *
     * Returns the latest solved `AutoLaserPlane.PlaneModel` (`source = SOURCE_VIO_SURFACE`), or
     * `null` until `>= 110 mm` depth span across `>= 4` depth bins has been swept cleanly.
     */
    @Synchronized
    fun feed(
        worldLandmarksM: FloatArray,
        poseWorldToCam: RigidPose,
        widePx: FloatArray,
        wideOffset: Int,
        wideCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        vioRebootEpoch: Int = 0,
        allowRefit: Boolean = true,
        motionAcceptable: Boolean = true,
        loopAnchorPointsM: FloatArray = FloatArray(0),
        loopClosureEpoch: Int = 0,
    ): AutoLaserPlane.PlaneModel? {
        if (!allowRefit) return lockedPlane

        handleVioReboot(vioRebootEpoch)
        val curLocked = lockedPlane

        if (lastLoopClosureEpoch >= 0 && loopClosureEpoch != lastLoopClosureEpoch) {
            // Live loop closure shifted the VIO world coordinate frame (often 20–40 mm). Freeze
            // pre-shift frames in drift-invariant camera coordinates, rebuild the world desk cache
            // cleanly in the new frame, and pause frame ingestion briefly while smoothDrift settles.
            clearSurfaceCache()
            loopSettleCountdown = LOOP_SETTLE_FRAMES
        }
        lastLoopClosureEpoch = loopClosureEpoch

        val nLm = worldLandmarksM.size / 3
        val nAnc = loopAnchorPointsM.size / 3
        if (!motionAcceptable) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "motion_fast", solveReason = lastSolveReason)
            return curLocked
        }
        if (wideCount < MIN_LASER_PX || wideOffset < 0 || wideOffset + wideCount * 2 > widePx.size) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "few_laser_px", solveReason = lastSolveReason)
            return curLocked
        }
        if (nLm + nAnc < MIN_CACHE_VERIFY_LANDMARKS) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "few_landmarks", solveReason = lastSolveReason)
            return curLocked
        }

        val r = poseWorldToCam.r
        val txMm = poseWorldToCam.t[0] * 1000.0
        val tyMm = poseWorldToCam.t[1] * 1000.0
        val tzMm = poseWorldToCam.t[2] * 1000.0
        if (!txMm.isFinite() || !tyMm.isFinite() || !tzMm.isFinite()) return curLocked

        // Camera center in world mm: C_w = -R^T * t
        val camWx = -(r[0] * txMm + r[3] * tyMm + r[6] * tzMm)
        val camWy = -(r[1] * txMm + r[4] * tyMm + r[7] * tzMm)
        val camWz = -(r[2] * txMm + r[5] * tyMm + r[8] * tzMm)

        // Filter live landmarks + saved LighterGlue anchors to the forward Wide frustum.
        val cap = min(MAX_FRONT_POINTS, nLm + nAnc)
        val fxW = DoubleArray(cap)
        val fyW = DoubleArray(cap)
        val fzW = DoubleArray(cap)
        val nFront = collectFrontPoints(
            worldLandmarksM, loopAnchorPointsM, r, txMm, tyMm, tzMm, fxW, fyW, fzW,
        )

        val surface = resolveSurfacePlane(fxW, fyW, fzW, nFront, camWx, camWy, camWz, mutateCache = true)
        if (surface == null) {
            lastDiag = Diag(
                lmCount = nLm, anchorCount = nAnc, frontCount = nFront,
                bestInliers = lastFitBestInliers, inlierFrac = lastFitInlierFrac,
                surfaceMadMm = lastFitMadMm, laserCount = wideCount, addedPoints = 0,
                rejectReason = lastFitReason,
            )
            updateStatusSnapshot(surfaceDetected = false, surfaceInliers = 0, surfaceMadMm = Double.NaN)
            return curLocked
        }

        // Transform world surface plane Π_w into Wide camera frame:
        // n_c = R_cw * n_w, d_c = d_w - n_c · t_cw
        val ncx = r[0] * surface.nx + r[1] * surface.ny + r[2] * surface.nz
        val ncy = r[3] * surface.nx + r[4] * surface.ny + r[5] * surface.nz
        val ncz = r[6] * surface.nx + r[7] * surface.ny + r[8] * surface.nz
        val dcMm = surface.dMm - (ncx * txMm + ncy * tyMm + ncz * tzMm)

        // Require non-grazing camera-to-surface viewing angle (n_c points toward camera -> ncz < 0).
        if (!ncz.isFinite() || !dcMm.isFinite() || abs(ncz) < MIN_SURFACE_VIEW_COS) {
            lastDiag = Diag(
                lmCount = nLm, anchorCount = nAnc, frontCount = nFront,
                bestInliers = surface.inlierCount, inlierFrac = if (nFront > 0) surface.inlierCount.toDouble() / nFront else 0.0,
                surfaceMadMm = surface.madMm, laserCount = wideCount, addedPoints = 0,
                rejectReason = "grazing_view",
            )
            updateStatusSnapshot(surfaceDetected = true, surfaceInliers = surface.inlierCount, surfaceMadMm = surface.madMm)
            return curLocked
        }

        // Intersect undistorted Wide laser rays with Π_c, retaining only points supported by nearby
        // VIO inlier landmarks / LighterGlue anchors on that surface so edge spillovers never pollute.
        val maxFrameRays = MAX_RAYS_PER_FRAME
        val sampleCount = min(wideCount, maxFrameRays)
        val norm = DoubleArray(2)
        val supportR2 = SUPPORT_RADIUS_MM * SUPPORT_RADIUS_MM
        val fRx = FloatArray(sampleCount)
        val fRy = FloatArray(sampleCount)
        val fPts = FloatArray(sampleCount * 3)
        val fZs = DoubleArray(sampleCount)
        var added = 0
        for (s in 0 until sampleCount) {
            val i = if (wideCount <= maxFrameRays || sampleCount <= 1) {
                s
            } else {
                ((s.toLong() * (wideCount - 1)) / (sampleCount - 1)).toInt()
            }
            val u = widePx[wideOffset + i * 2].toDouble()
            val v = widePx[wideOffset + i * 2 + 1].toDouble()
            if (u.isFinite() && v.isFinite()) {
                StereoLaserTriangulator.undistortPixel(u, v, wideCam, norm)
                val rx = norm[0]
                val ry = norm[1]
                val denom = ncx * rx + ncy * ry + ncz
                val rayLen = sqrt(rx * rx + ry * ry + 1.0)
                if (denom.isFinite() && abs(denom) >= MIN_RAY_SURFACE_COS * rayLen) {
                    val z = -dcMm / denom
                    if (z.isFinite() && z >= MIN_Z_MM && z < MAX_Z_MM) {
                        val xc = rx * z
                        val yc = ry * z
                        // Map back to world mm for local landmark support verification.
                        val dx = xc - txMm
                        val dy = yc - tyMm
                        val dz = z - tzMm
                        val wx = r[0] * dx + r[3] * dy + r[6] * dz
                        val wy = r[1] * dx + r[4] * dy + r[7] * dz
                        val wz = r[2] * dx + r[5] * dy + r[8] * dz
                        if (hasNearbySupport(wx, wy, wz, supportR2, surface, fxW, fyW, fzW, nFront)) {
                            fRx[added] = rx.toFloat()
                            fRy[added] = ry.toFloat()
                            fPts[added * 3] = xc.toFloat()
                            fPts[added * 3 + 1] = yc.toFloat()
                            fPts[added * 3 + 2] = z.toFloat()
                            fZs[added] = z
                            added++
                        }
                    }
                }
            }
        }

        if (loopSettleCountdown > 0) {
            loopSettleCountdown--
            lastDiag = Diag(
                lmCount = nLm, anchorCount = nAnc, frontCount = nFront,
                bestInliers = surface.inlierCount, inlierFrac = if (nFront > 0) surface.inlierCount.toDouble() / nFront else 0.0,
                surfaceMadMm = surface.madMm, laserCount = wideCount, addedPoints = 0,
                rejectReason = "loop_settle", solveReason = lastSolveReason,
            )
            updateStatusSnapshot(
                surfaceDetected = true,
                surfaceInliers = surface.inlierCount,
                surfaceMadMm = surface.madMm,
            )
            return lockedPlane
        }

        if (added >= MIN_ADDED_PER_FRAME) {
            fZs.sort(0, added)
            val zMedMm = fZs[added / 2]
            val zBin = ((zMedMm - MIN_Z_MM) / BIN_WIDTH_MM).toInt().coerceIn(0, numBins - 1)
            val azDeg = computeSurfaceAzimuthDeg(r, surface)
            val azQuad = ((azDeg / (360.0 / AZ_QUADRANTS)).toInt()).coerceIn(0, AZ_QUADRANTS - 1)
            val frame = CalibFrame(
                pose = poseWorldToCam,
                rx = fRx.copyOf(added),
                ry = fRy.copyOf(added),
                azDeg = azDeg,
                zBin = zBin,
                azQuad = azQuad,
                zMedMm = zMedMm,
                surfaceEpoch = surfaceEpoch,
                surfaceMadMm = surface.madMm,
                camNcx = ncx,
                camNcy = ncy,
                camNcz = ncz,
                camDcMm = dcMm,
                fallbackPtsMm = fPts.copyOf(added * 3),
            )
            ingestCalibFrame(frame)
            framesAccepted++
            if (surface.madMm.isFinite()) {
                surfMadRing[surfMadCursor] = surface.madMm
                surfMadCursor = (surfMadCursor + 1) % surfMadRing.size
                if (surfMadCount < surfMadRing.size) surfMadCount++
            }
            if (curLocked == null) {
                if (framesAccepted >= MIN_FRAMES_TO_LOCK) {
                    trySolveLaserPlane(existing = null)
                }
            } else {
                framesSinceRefine++
                if (framesSinceRefine >= REFINE_EVERY_FRAMES) {
                    framesSinceRefine = 0
                    trySolveLaserPlane(existing = curLocked)
                }
            }
        }

        lastDiag = Diag(
            lmCount = nLm, anchorCount = nAnc, frontCount = nFront,
            bestInliers = surface.inlierCount, inlierFrac = if (nFront > 0) surface.inlierCount.toDouble() / nFront else 0.0,
            surfaceMadMm = surface.madMm, laserCount = wideCount, addedPoints = added,
            rejectReason = if (added >= MIN_ADDED_PER_FRAME) "ok" else "no_ray_support",
            solveReason = lastSolveReason,
        )
        updateStatusSnapshot(
            surfaceDetected = true,
            surfaceInliers = surface.inlierCount,
            surfaceMadMm = surface.madMm,
        )
        return lockedPlane
    }

    private fun resolveSurfacePlane(
        fxW: DoubleArray,
        fyW: DoubleArray,
        fzW: DoubleArray,
        nFront: Int,
        camWx: Double,
        camWy: Double,
        camWz: Double,
        mutateCache: Boolean = true,
    ): WorldPlane? {
        if (nFront < MIN_CACHE_VERIFY_LANDMARKS) {
            lastFitBestInliers = 0
            lastFitInlierFrac = 0.0
            lastFitMadMm = Double.NaN
            lastFitReason = "too_few_front"
            return null
        }

        // If enough live landmarks + anchors are visible, fit fresh flat plane via RANSAC + SVD,
        // then fuse with all accumulated landmarks on the same desk so close-range frames inherit
        // the full-desk plane stability instead of noisy 60 mm patch normals.
        if (nFront >= MIN_SURFACE_LANDMARKS) {
            val fresh = fitWorldSurfacePlane(fxW, fyW, fzW, nFront, camWx, camWy, camWz, cachedSurface)
            if (fresh != null) {
                if (mutateCache) {
                    consecutiveSurfaceMisses = 0
                    val prev = cachedSurface
                    var sameSurface = prev != null && isSameWorldPlane(prev, fresh)
                    if (sameSurface && prev != null) {
                        val driftDistMm = abs(prev.nx * fresh.cx + prev.ny * fresh.cy + prev.nz * fresh.cz + prev.dMm)
                        if (driftDistMm > SMOOTH_DRIFT_SPLIT_MM) {
                            if (++consecutiveDriftFrames >= SMOOTH_DRIFT_CONSECUTIVE) {
                                // Smooth VIO Z-drift > 4.5 mm over a long sweep: freeze pre-drift frames
                                // to their exact pre-drift camera-frame plane instead of sandwiching old
                                // and drifted landmarks into one thick biased desk slab.
                                freezeActiveEpochFramesToCameraPlane()
                                sameSurface = false
                                consecutiveDriftFrames = 0
                            }
                        } else {
                            consecutiveDriftFrames = 0
                        }
                    } else {
                        consecutiveDriftFrames = 0
                    }
                    if (!sameSurface) {
                        cachedSupportCount = 0
                        cachedSupportCursor = 0
                        surfaceEpoch++
                    }
                    val seed = if (sameSurface && prev != null) prev else fresh
                    appendSupportInliers(seed, fxW, fyW, fzW, nFront)
                    val fused = if (cachedSupportCount >= MIN_SURFACE_LANDMARKS) {
                        refitFusedWorldPlane(seed, camWx, camWy, camWz) ?: fresh
                    } else fresh
                    cachedSurface = fused
                    return fused
                }
                val prev = cachedSurface
                return if (prev != null && isSameWorldPlane(prev, fresh)) prev else fresh
            }
            if (mutateCache) {
                // Tolerate up to 2 transient misses (e.g. fast pan/blur) before wiping the cache;
                // a sustained non-flat scene (3D object/clutter) clears the cache immediately after.
                if (++consecutiveSurfaceMisses >= SURFACE_MISS_CLEAR_COUNT) {
                    clearSurfaceCache()
                }
            }
            return null
        }

        // Close-range sweep (6..11 visible landmarks): allow reusing cached surface ONLY when
        // >= 60% of currently visible landmarks agree with it within MAX_CACHE_VERIFY_MAD_MM.
        val cached = cachedSurface ?: run {
            lastFitReason = "no_cache_close"
            return null
        }
        if (cachedSupportCount < MIN_SURFACE_INLIERS) {
            lastFitReason = "thin_cache"
            return null
        }
        val errs = DoubleArray(nFront)
        var inl = 0
        for (k in 0 until nFront) {
            val e = abs(cached.nx * fxW[k] + cached.ny * fyW[k] + cached.nz * fzW[k] + cached.dMm)
            if (e <= SURFACE_INLIER_MM) {
                errs[inl++] = e
            }
        }
        val frac = inl.toDouble() / nFront
        lastFitBestInliers = inl
        lastFitInlierFrac = frac
        if (inl < MIN_CACHE_VERIFY_LANDMARKS || frac < 0.60) {
            lastFitMadMm = Double.NaN
            lastFitReason = "cache_frac"
            if (mutateCache && ++consecutiveSurfaceMisses >= SURFACE_MISS_CLEAR_COUNT) {
                clearSurfaceCache()
            }
            return null
        }
        errs.sort(0, inl)
        val mad = errs[inl / 2]
        lastFitMadMm = mad
        if (mad > MAX_CACHE_VERIFY_MAD_MM) {
            lastFitReason = "cache_mad"
            if (mutateCache && ++consecutiveSurfaceMisses >= SURFACE_MISS_CLEAR_COUNT) {
                clearSurfaceCache()
            }
            return null
        }
        lastFitReason = "ok_cache"
        if (mutateCache) {
            consecutiveSurfaceMisses = 0
            appendSupportInliers(cached, fxW, fyW, fzW, nFront)
            val fused = if (cachedSupportCount >= MIN_SURFACE_LANDMARKS) {
                refitFusedWorldPlane(cached, camWx, camWy, camWz) ?: cached
            } else cached
            cachedSurface = fused
            return fused.copy(madMm = mad, inlierCount = inl)
        }
        return cached.copy(madMm = mad, inlierCount = inl)
    }

    /**
     * Refits ONE global world surface plane `Π_w` across all spatially deduplicated landmarks
     * accumulated on the current flat desk (`cachedSupport`), using 2-pass Huber-IRLS SVD.
     */
    private fun refitFusedWorldPlane(
        seed: WorldPlane,
        camWx: Double,
        camWy: Double,
        camWz: Double,
    ): WorldPlane? {
        val n = cachedSupportCount
        if (n < MIN_SURFACE_LANDMARKS) return null
        var nx = seed.nx; var ny = seed.ny; var nz = seed.nz; var d = seed.dMm
        var meanX = seed.cx; var meanY = seed.cy; var meanZ = seed.cz
        val weights = DoubleArray(n)
        for (pass in 0 until 2) {
            var wSum = 0.0
            for (k in 0 until n) {
                val e = abs(nx * cachedSupportX[k] + ny * cachedSupportY[k] + nz * cachedSupportZ[k] + d)
                if (e <= SURFACE_INLIER_MM * 1.15) {
                    val wk = if (e <= FUSED_SURFACE_HUBER_MM) 1.0 else (FUSED_SURFACE_HUBER_MM / e)
                    weights[k] = wk
                    wSum += wk
                } else {
                    weights[k] = 0.0
                }
            }
            if (wSum < MIN_SURFACE_INLIERS) return null
            val fit = fitWeightedPlaneWithSpread(cachedSupportX, cachedSupportY, cachedSupportZ, weights, n)
                ?: return null
            nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            meanX = fit[6]; meanY = fit[7]; meanZ = fit[8]
        }
        if (nx * camWx + ny * camWy + nz * camWz + d < 0.0) {
            nx = -nx; ny = -ny; nz = -nz; d = -d
        }
        val errs = DoubleArray(n)
        var inl = 0
        for (k in 0 until n) {
            val e = abs(nx * cachedSupportX[k] + ny * cachedSupportY[k] + nz * cachedSupportZ[k] + d)
            if (e <= SURFACE_INLIER_MM) errs[inl++] = e
        }
        if (inl < MIN_SURFACE_INLIERS) return null
        errs.sort(0, inl)
        val mad = errs[inl / 2]
        if (!mad.isFinite() || mad > MAX_SURFACE_MAD_MM) return null
        return WorldPlane(nx, ny, nz, d, mad, inl, meanX, meanY, meanZ)
    }

    /**
     * Computes the gimbal-lock-free azimuth angle `[0, 360)` of the camera's `+X_cam` axis
     * (perpendicular to the vertical laser stripe) projected onto the calibration surface plane.
     * Works identically on horizontal desks and vertical walls even when looking straight on.
     */
    private fun computeSurfaceAzimuthDeg(r: DoubleArray, surface: WorldPlane): Double {
        val snx = surface.nx; val sny = surface.ny; val snz = surface.nz
        // Deterministic orthonormal basis (u, v) in the surface plane.
        val refX = if (abs(snx) < 0.9) 1.0 else 0.0
        val refY = if (abs(snx) < 0.9) 0.0 else 1.0
        var ux = refY * snz - 0.0 * sny
        var uy = 0.0 * snx - refX * snz
        var uz = refX * sny - refY * snx
        val uLen = sqrt(ux * ux + uy * uy + uz * uz)
        if (uLen < 1e-6) return 0.0
        ux /= uLen; uy /= uLen; uz /= uLen
        val vx = sny * uz - snz * uy
        val vy = snz * ux - snx * uz
        val vz = snx * uy - sny * ux
        // Camera +X in world = row 0 of R_cw = (r[0], r[1], r[2]).
        val hx = r[0] * ux + r[1] * uy + r[2] * uz
        val hy = r[0] * vx + r[1] * vy + r[2] * vz
        var deg = Math.toDegrees(atan2(hy, hx))
        if (deg < 0.0) deg += 360.0
        return deg.coerceIn(0.0, 359.999)
    }

    private fun isSameWorldPlane(a: WorldPlane, b: WorldPlane): Boolean {
        val cosAng = a.nx * b.nx + a.ny * b.ny + a.nz * b.nz
        if (cosAng < SAME_SURFACE_MIN_COS) return false
        val distAtB = abs(a.nx * b.cx + a.ny * b.cy + a.nz * b.cz + a.dMm)
        return distAtB <= SAME_SURFACE_MAX_DIST_MM
    }

    private fun appendSupportInliers(
        plane: WorldPlane,
        fxW: DoubleArray,
        fyW: DoubleArray,
        fzW: DoubleArray,
        nFront: Int,
    ) {
        val minSep2 = SUPPORT_DEDUP_MM * SUPPORT_DEDUP_MM
        for (k in 0 until nFront) {
            val x = fxW[k]; val y = fyW[k]; val z = fzW[k]
            if (abs(plane.nx * x + plane.ny * y + plane.nz * z + plane.dMm) > SURFACE_INLIER_MM) continue
            var dup = false
            for (j in 0 until cachedSupportCount) {
                val dx = x - cachedSupportX[j]
                val dy = y - cachedSupportY[j]
                val dz = z - cachedSupportZ[j]
                if (dx * dx + dy * dy + dz * dz < minSep2) {
                    dup = true
                    break
                }
            }
            if (!dup) {
                val slot = if (cachedSupportCount < MAX_SUPPORT_CACHE) {
                    cachedSupportCount++
                } else {
                    val s = cachedSupportCursor
                    cachedSupportCursor = (cachedSupportCursor + 1) % MAX_SUPPORT_CACHE
                    s
                }
                cachedSupportX[slot] = x
                cachedSupportY[slot] = y
                cachedSupportZ[slot] = z
            }
        }
    }

    private fun hasNearbySupport(
        wx: Double,
        wy: Double,
        wz: Double,
        r2: Double,
        surface: WorldPlane,
        fxW: DoubleArray,
        fyW: DoubleArray,
        fzW: DoubleArray,
        nFront: Int,
    ): Boolean {
        for (j in 0 until cachedSupportCount) {
            val dx = wx - cachedSupportX[j]
            val dy = wy - cachedSupportY[j]
            val dz = wz - cachedSupportZ[j]
            if (dx * dx + dy * dy + dz * dz <= r2) return true
        }
        // Also check live current-frame surface inliers so sweeping past a full cache still has support.
        for (k in 0 until nFront) {
            val x = fxW[k]; val y = fyW[k]; val z = fzW[k]
            if (abs(surface.nx * x + surface.ny * y + surface.nz * z + surface.dMm) > SURFACE_INLIER_MM) continue
            val dx = wx - x
            val dy = wy - y
            val dz = wz - z
            if (dx * dx + dy * dy + dz * dz <= r2) return true
        }
        return false
    }

    private fun fitWorldSurfacePlane(
        xs: DoubleArray,
        ys: DoubleArray,
        zs: DoubleArray,
        n: Int,
        camWx: Double,
        camWy: Double,
        camWz: Double,
        seedPlane: WorldPlane? = null,
    ): WorldPlane? {
        if (VioLaserPlaneRefiner.hasNativePlaneRefiner) {
            val nativeHandled = runCatching {
                val seed4 = if (seedPlane != null) {
                    doubleArrayOf(seedPlane.nx, seedPlane.ny, seedPlane.nz, seedPlane.dMm)
                } else null
                val out12 = DoubleArray(12)
                val code = NativeLib.nativeVioSurfaceFitLocalPlaneRansac(
                    xsMm = xs, ysMm = ys, zsMm = zs,
                    count = n,
                    camWxMm = camWx, camWyMm = camWy, camWzMm = camWz,
                    seedPlane4 = seed4,
                    outPlane12 = out12,
                )
                if (code < 0) return@runCatching null
                lastFitBestInliers = out12[5].toInt()
                lastFitInlierFrac = out12[9]
                lastFitMadMm = out12[4]
                lastFitReason = when (code) {
                    0 -> "ok"
                    1 -> "ransac_inliers"
                    2 -> "svd_wsum"
                    3 -> "svd_fail"
                    4 -> "not_2d_spread"
                    5 -> "post_svd_inliers"
                    6 -> "mad_high"
                    else -> "svd_fail"
                }
                val wp = if (code == 0) {
                    WorldPlane(
                        nx = out12[0], ny = out12[1], nz = out12[2], dMm = out12[3],
                        madMm = out12[4], inlierCount = out12[5].toInt(),
                        cx = out12[6], cy = out12[7], cz = out12[8],
                    )
                } else null
                true to wp
            }.getOrNull()
            if (nativeHandled != null) return nativeHandled.second
        }
        var bestInliers = 0
        var bestNx = 0.0; var bestNy = 0.0; var bestNz = 0.0; var bestD = 0.0
        // Seed candidate 0 from the previously locked flat desk/wall so RANSAC never randomly
        // misses the surface in cluttered wide-FOV rooms (a genuinely better surface still wins).
        if (seedPlane != null) {
            var cnt = 0
            for (k in 0 until n) {
                if (abs(seedPlane.nx * xs[k] + seedPlane.ny * ys[k] + seedPlane.nz * zs[k] + seedPlane.dMm) <= SURFACE_INLIER_MM) {
                    cnt++
                }
            }
            if (cnt > bestInliers) {
                bestInliers = cnt
                bestNx = seedPlane.nx; bestNy = seedPlane.ny; bestNz = seedPlane.nz; bestD = seedPlane.dMm
            }
        }
        var rng = 0x9E3779B97F4A7C15UL.toLong() xor (n.toLong() shl 16)
        fun nextInt(bound: Int): Int {
            rng = rng * 6364136223846793005L + 1442695040888963407L
            return ((rng ushr 17) % bound).toInt()
        }

        for (iter in 0 until SURFACE_RANSAC_ITERS) {
            val i0 = nextInt(n); val i1 = nextInt(n); val i2 = nextInt(n)
            if (i0 == i1 || i1 == i2 || i0 == i2) continue
            val ax = xs[i1] - xs[i0]; val ay = ys[i1] - ys[i0]; val az = zs[i1] - zs[i0]
            val bx = xs[i2] - xs[i0]; val by = ys[i2] - ys[i0]; val bz = zs[i2] - zs[i0]
            val cx = ay * bz - az * by
            val cy = az * bx - ax * bz
            val cz = ax * by - ay * bx
            val area2 = sqrt(cx * cx + cy * cy + cz * cz)
            if (area2 < SURFACE_MIN_TRI_AREA2_MM2) continue
            val nx = cx / area2; val ny = cy / area2; val nz = cz / area2
            val d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
            var cnt = 0
            for (k in 0 until n) {
                if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= SURFACE_INLIER_MM) cnt++
            }
            if (cnt > bestInliers) {
                bestInliers = cnt
                bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
            }
        }

        val minNeeded = max(MIN_SURFACE_INLIERS, (n * MIN_SURFACE_INLIER_FRAC).toInt())
        val strongFlatDesk = bestInliers >= STRONG_SURFACE_INLIERS &&
            bestInliers >= (n * STRONG_SURFACE_INLIER_FRAC).toInt()
        lastFitBestInliers = bestInliers
        lastFitInlierFrac = if (n > 0) bestInliers.toDouble() / n else 0.0
        if (bestInliers < minNeeded && !strongFlatDesk) {
            lastFitMadMm = Double.NaN
            lastFitReason = "ransac_inliers"
            return null
        }

        // Refine via Huber-weighted SVD and inspect in-plane 2D eigenvalues.
        val weights = DoubleArray(n)
        var nx = bestNx; var ny = bestNy; var nz = bestNz; var d = bestD
        var eval1 = 0.0; var eval2 = 0.0
        var meanX = 0.0; var meanY = 0.0; var meanZ = 0.0
        for (pass in 0 until 2) {
            var wSum = 0.0
            for (k in 0 until n) {
                val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                if (e <= SURFACE_INLIER_MM * 1.2) {
                    val wk = if (e <= SURFACE_HUBER_MM) 1.0 else (SURFACE_HUBER_MM / e)
                    weights[k] = wk
                    wSum += wk
                } else {
                    weights[k] = 0.0
                }
            }
            if (wSum < MIN_SURFACE_INLIERS) {
                lastFitMadMm = Double.NaN
                lastFitReason = "svd_wsum"
                return null
            }
            val fit = fitWeightedPlaneWithSpread(xs, ys, zs, weights, n) ?: run {
                lastFitMadMm = Double.NaN
                lastFitReason = "svd_fail"
                return null
            }
            nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            eval1 = fit[4]; eval2 = fit[5]
            meanX = fit[6]; meanY = fit[7]; meanZ = fit[8]
        }

        // Require genuine 2D flat patch spread (rejects 1D edges/rails).
        if (eval1 < MIN_SURFACE_STD_MINOR_MM * MIN_SURFACE_STD_MINOR_MM ||
            eval2 < MIN_SURFACE_STD_MAJOR_MM * MIN_SURFACE_STD_MAJOR_MM
        ) {
            lastFitMadMm = Double.NaN
            lastFitReason = "not_2d_spread"
            return null
        }

        // Orient surface normal toward the camera (n_w · camW + d_w > 0).
        if (nx * camWx + ny * camWy + nz * camWz + d < 0.0) {
            nx = -nx; ny = -ny; nz = -nz; d = -d
        }

        val errs = DoubleArray(n)
        var inl = 0
        for (k in 0 until n) {
            val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
            if (e <= SURFACE_INLIER_MM) errs[inl++] = e
        }
        lastFitBestInliers = inl
        lastFitInlierFrac = if (n > 0) inl.toDouble() / n else 0.0
        val strongFlatDeskPost = inl >= STRONG_SURFACE_INLIERS &&
            inl >= (n * STRONG_SURFACE_INLIER_FRAC).toInt()
        if (inl < minNeeded && !strongFlatDeskPost) {
            lastFitMadMm = Double.NaN
            lastFitReason = "post_svd_inliers"
            return null
        }
        errs.sort(0, inl)
        val mad = errs[inl / 2]
        lastFitMadMm = mad
        if (!mad.isFinite() || mad > MAX_SURFACE_MAD_MM) {
            lastFitReason = "mad_high"
            return null
        }

        lastFitReason = "ok"
        return WorldPlane(nx, ny, nz, d, mad, inl, meanX, meanY, meanZ)
    }

    private fun ingestCalibFrame(frame: CalibFrame) {
        val cell = cellFrames[frame.zBin * AZ_QUADRANTS + frame.azQuad]
        if (cell.size < MAX_FRAMES_PER_CELL) {
            cell.add(frame)
            return
        }
        // Replace the noisiest/oldest entry in this (Z-bin, azQuad) cell only if the new frame
        // adds distinct geometry or improves desk flatness — never erasing other azimuth quadrants.
        var worstIdx = 0
        var worstMad = if (cell[0].surfaceMadMm.isFinite()) cell[0].surfaceMadMm else 99.0
        for (i in 1 until cell.size) {
            val m = if (cell[i].surfaceMadMm.isFinite()) cell[i].surfaceMadMm else 99.0
            if (m > worstMad) {
                worstMad = m
                worstIdx = i
            }
        }
        val newMad = if (frame.surfaceMadMm.isFinite()) frame.surfaceMadMm else 99.0
        val oldestEpoch = cell[worstIdx].surfaceEpoch < frame.surfaceEpoch
        val distinctAngle = cell.all { f ->
            var dAz = abs(f.azDeg - frame.azDeg)
            if (dAz > 180.0) dAz = 360.0 - dAz
            dAz >= 8.0 || abs(f.zMedMm - frame.zMedMm) >= 8.0
        }
        if (oldestEpoch || newMad <= worstMad + 0.15 || (distinctAngle && newMad <= worstMad + 0.8)) {
            cell[worstIdx] = frame
        }
    }

    private fun computeCircularSpanDeg(anglesDeg: DoubleArray, count: Int): Double {
        if (count < 2) return 0.0
        anglesDeg.sort(0, count)
        var maxGap = (anglesDeg[0] + 360.0) - anglesDeg[count - 1]
        for (i in 1 until count) {
            val g = anglesDeg[i] - anglesDeg[i - 1]
            if (g > maxGap) maxGap = g
        }
        return (360.0 - maxGap).coerceIn(0.0, 360.0)
    }

    private fun trySolveLaserPlane(
        existing: AutoLaserPlane.PlaneModel?,
        allowPrune: Boolean = true,
    ): AutoLaserPlane.PlaneModel? {
        // Count stored frames & upper bound on total rays across all (Z-bin, azQuad) cells.
        var maxRays = 0
        var nStoredFrames = 0
        for (cell in cellFrames) {
            for (f in cell) {
                maxRays += f.rx.size
                nStoredFrames++
            }
        }
        if (maxRays < MIN_POINTS_TO_LOCK || nStoredFrames < MIN_FRAMES_TO_LOCK) {
            lastSolveReason = "few_raw($maxRays/$nStoredFrames)"
            return existing
        }

        val fusedSurf = cachedSurface
        // Bound total solved rays to MAX_TOTAL_POINTS by evenly striding per frame only when a
        // full multi-azimuth sweep exceeds MAX_TOTAL_POINTS, keeping every solve within ~2-5 ms.
        val perFrameRayCap = if (maxRays > MAX_TOTAL_POINTS) {
            max(8, MAX_TOTAL_POINTS / max(1, nStoredFrames))
        } else {
            MAX_RAYS_PER_FRAME
        }
        val allocCap = min(maxRays, nStoredFrames * perFrameRayCap)
        val xs = DoubleArray(allocCap)
        val ys = DoubleArray(allocCap)
        val zs = DoubleArray(allocCap)
        val rayCell = IntArray(allocCap)
        val rayBinCount = IntArray(numBins)
        val cellRayCount = IntArray(numBins * AZ_QUADRANTS)
        val azList = DoubleArray(nStoredFrames)
        var azCount = 0

        // Camera-frame desk ray buffers for direct 3-DoF world-desk MLE polish & verification.
        // Every frame (active or pre-loop-shift) contributes in drift-invariant camera coordinates!
        val deskRx = DoubleArray(allocCap)
        val deskRy = DoubleArray(allocCap)
        val deskA = DoubleArray(allocCap)
        val deskDc = DoubleArray(allocCap)
        val deskCell = IntArray(allocCap)
        var nDeskRays = 0
        var nDeskFrames = 0

        var total = 0
        for (cell in cellFrames) {
            for (f in cell) {
                azList[azCount++] = f.azDeg
                var ncx = f.camNcx
                var ncy = f.camNcy
                var ncz = f.camNcz
                var dcMm = f.camDcMm
                if (fusedSurf != null && f.surfaceEpoch == surfaceEpoch) {
                    val r = f.pose.r
                    val txMm = f.pose.t[0] * 1000.0
                    val tyMm = f.pose.t[1] * 1000.0
                    val tzMm = f.pose.t[2] * 1000.0
                    val cNcx = r[0] * fusedSurf.nx + r[1] * fusedSurf.ny + r[2] * fusedSurf.nz
                    val cNcy = r[3] * fusedSurf.nx + r[4] * fusedSurf.ny + r[5] * fusedSurf.nz
                    val cNcz = r[6] * fusedSurf.nx + r[7] * fusedSurf.ny + r[8] * fusedSurf.nz
                    val cDc = fusedSurf.dMm - (cNcx * txMm + cNcy * tyMm + cNcz * tzMm)
                    if (cNcz.isFinite() && cDc.isFinite() && abs(cNcz) >= MIN_SURFACE_VIEW_COS) {
                        ncx = cNcx; ncy = cNcy; ncz = cNcz; dcMm = cDc
                        f.camNcx = ncx; f.camNcy = ncy; f.camNcz = ncz; f.camDcMm = dcMm
                    }
                }
                if (ncz.isFinite() && dcMm.isFinite() && abs(ncz) >= MIN_SURFACE_VIEW_COS) {
                    var frameDeskAdded = 0
                    val fRays = f.rx.size
                    val useRays = min(fRays, perFrameRayCap)
                    for (s in 0 until useRays) {
                        val k = if (fRays <= perFrameRayCap || useRays <= 1) {
                            s
                        } else {
                            ((s.toLong() * (fRays - 1)) / (useRays - 1)).toInt()
                        }
                        val rx = f.rx[k].toDouble()
                        val ry = f.ry[k].toDouble()
                        val denom = ncx * rx + ncy * ry + ncz
                        val rayLen = sqrt(rx * rx + ry * ry + 1.0)
                        if (!denom.isFinite() || abs(denom) < MIN_RAY_SURFACE_COS * rayLen) continue
                        val z = -dcMm / denom
                        if (!z.isFinite() || z < MIN_Z_MM || z >= MAX_Z_MM) continue
                        val b = ((z - MIN_Z_MM) / BIN_WIDTH_MM).toInt().coerceIn(0, numBins - 1)
                        val cIdx = b * AZ_QUADRANTS + f.azQuad
                        xs[total] = rx * z
                        ys[total] = ry * z
                        zs[total] = z
                        rayCell[total] = cIdx
                        rayBinCount[b]++
                        cellRayCount[cIdx]++
                        total++

                        deskRx[nDeskRays] = rx
                        deskRy[nDeskRays] = ry
                        deskA[nDeskRays] = denom
                        deskDc[nDeskRays] = dcMm
                        deskCell[nDeskRays] = cIdx
                        nDeskRays++
                        frameDeskAdded++
                    }
                    if (frameDeskAdded > 0) nDeskFrames++
                }
            }
        }

        var activeBins = 0
        for (b in 0 until numBins) {
            if (rayBinCount[b] >= 4) activeBins++
        }
        if (total < MIN_POINTS_TO_LOCK || activeBins < MIN_Z_BINS_TO_LOCK) {
            lastSolveReason = "few_pts($total,b=$activeBins)"
            return existing
        }

        val azimuthSpanDeg = computeCircularSpanDeg(azList, azCount)

        if (VioLaserPlaneRefiner.hasNativePlaneRefiner && total > 0) {
            val nativeSolved = runCatching {
                val out18 = DoubleArray(18)
                val reasonHolder = arrayOfNulls<String>(1)
                val ok = NativeLib.nativeVioSurfaceSolveGlobalPlaneIrls(
                    xsMm = xs, ysMm = ys, zsMm = zs,
                    rayCell = rayCell,
                    deskA = deskA, deskDcMm = deskDc,
                    totalPoints = total,
                    numBins = numBins,
                    azQuadrants = AZ_QUADRANTS,
                    nStoredFrames = nStoredFrames,
                    nDeskFrames = nDeskFrames,
                    outModel18 = out18,
                    outReason1 = reasonHolder,
                )
                if (!ok) {
                    lastSolveReason = reasonHolder[0] ?: "svd_fail"
                    return@runCatching true to existing
                }
                val nxN = out18[0]
                val nyN = out18[1]
                val nzN = out18[2]
                val dN = out18[3]
                val madMmN = out18[4]
                val deskMadMmN = out18[16]
                if (allowPrune && prunePoisonedFrames(nxN, nyN, nzN, dN, madMmN, deskMadMmN, nStoredFrames)) {
                    return@runCatching true to trySolveLaserPlane(existing, allowPrune = false)
                }
                val surfMadMed = fusedSurf?.madMm?.takeIf { it.isFinite() } ?: if (surfMadCount > 0) {
                    val copy = surfMadRing.copyOf(surfMadCount).also { it.sort() }
                    copy[surfMadCount / 2]
                } else Double.NaN
                val model = AutoLaserPlane.PlaneModel(
                    nx = nxN, ny = nyN, nz = nzN, dMm = dN,
                    residualMadMm = madMmN,
                    inlierCount = out18[5].toInt(),
                    zSpanMm = out18[6],
                    source = AutoLaserPlane.SOURCE_VIO_SURFACE,
                    totalPoints = out18[7].toInt(),
                    activeBins = out18[8].toInt(),
                    framesAccepted = framesAccepted,
                    zMinMm = out18[9],
                    zMaxMm = out18[10],
                    ySpanMm = out18[11],
                    surfaceMadMm = surfMadMed,
                    maxBinBiasMm = out18[12],
                    sigmaYawDeg = out18[13],
                    sigmaRollDeg = out18[14],
                    estErr30cmMm = out18[15],
                    azimuthSpanDeg = azimuthSpanDeg,
                    deskMadMm = deskMadMmN,
                )
                true to model
            }.getOrNull()
            if (nativeSolved != null) {
                val model = nativeSolved.second
                if (model === existing || model == null) return existing
                if (existing != null) {
                    val oldRank = existing.qualityGrade().ordinal
                    val newRank = model.qualityGrade().ordinal
                    val gradeWorsened = newRank > oldRank
                    val gradeImproved = newRank < oldRank
                    val oldAz = if (existing.azimuthSpanDeg.isFinite()) existing.azimuthSpanDeg else 0.0
                    val azExpanded = azimuthSpanDeg.isFinite() && azimuthSpanDeg > oldAz + 12.0
                    val stillNeedsMultiAngle = oldAz < AutoLaserPlane.MIN_GOOD_AZIMUTH_SPAN_DEG &&
                        azExpanded && model.residualMadMm <= 1.5
                    val deskImproved = model.deskMadMm.isFinite() &&
                        (!existing.deskMadMm.isFinite() || model.deskMadMm < existing.deskMadMm - 0.05)
                    if (!gradeImproved && !stillNeedsMultiAngle && (gradeWorsened ||
                        (model.residualMadMm > existing.residualMadMm + 0.5 &&
                            model.zSpanMm <= existing.zSpanMm + 15.0 && !azExpanded && !deskImproved))
                    ) {
                        lastSolveReason = "keep_prev(g=%s,m=%.2f,d=%.2f,e=%.1f,az=%.0f)".format(
                            java.util.Locale.US, model.qualityGrade().label, model.residualMadMm,
                            if (model.deskMadMm.isFinite()) model.deskMadMm else -1.0,
                            if (model.estErr30cmMm.isFinite()) model.estErr30cmMm else -1.0,
                            azimuthSpanDeg,
                        )
                        return existing
                    }
                }
                lastSolveReason = "ok(${model.qualityGrade().label})"
                lockedPlane = model
                return model
            }
        }

        val zSorted = zs.copyOf(total).also { it.sort() }
        val zMinMm = zSorted[total / 10]
        val zMaxMm = zSorted[(total * 9) / 10]
        val zSpan = zMaxMm - zMinMm
        if (zSpan < MIN_Z_SPAN_MM) {
            lastSolveReason = "span(${zSpan.toInt()}mm)"
            return existing
        }

        // Per-ray cell balance weights so every populated (Z-bin, azimuth-quadrant) cell gets
        // equal voice regardless of how long the user hovered at one depth or angle.
        val cellBalanceW = DoubleArray(total)
        for (k in 0 until total) {
            val cnt = cellRayCount[rayCell[k]].coerceAtLeast(1)
            cellBalanceW[k] = 1.0 / cnt.toDouble()
        }

        val ransacStep = max(1, total / RANSAC_EVAL_CAP)
        var bestRansacScore = 0
        var bestNx = 0.0; var bestNy = 0.0; var bestNz = 0.0; var bestD = 0.0
        var rng = 0x5DEECE66DL xor total.toLong()
        fun nextInt(bound: Int): Int {
            rng = rng * 6364136223846793005L + 1442695040888963407L
            return ((rng ushr 17) % bound).toInt()
        }

        for (iter in 0 until LASER_RANSAC_ITERS) {
            val i0 = nextInt(total); val i1 = nextInt(total); val i2 = nextInt(total)
            if (i0 == i1 || i1 == i2 || i0 == i2) continue
            val ax = xs[i1] - xs[i0]; val ay = ys[i1] - ys[i0]; val az = zs[i1] - zs[i0]
            val bx = xs[i2] - xs[i0]; val by = ys[i2] - ys[i0]; val bz = zs[i2] - zs[i0]
            val cx = ay * bz - az * by
            val cy = az * bx - ax * bz
            val cz = ax * by - ay * bx
            val area2 = sqrt(cx * cx + cy * cy + cz * cz)
            if (area2 < 1500.0) continue
            var nx = cx / area2; var ny = cy / area2; var nz = cz / area2
            var d = -(nx * xs[i0] + ny * ys[i0] + nz * zs[i0])
            if (d > 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
            if (!isPhysicallyPlausible(nx, ny, d)) continue
            var cnt = 0
            var k = 0
            while (k < total) {
                if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= LASER_INLIER_MM) cnt++
                k += ransacStep
            }
            if (cnt > bestRansacScore) {
                bestRansacScore = cnt
                bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
            }
        }

        var bestInliers = 0
        if (bestRansacScore > 0) {
            for (k in 0 until total) {
                if (abs(bestNx * xs[k] + bestNy * ys[k] + bestNz * zs[k] + bestD) <= LASER_INLIER_MM) bestInliers++
            }
        }

        val minInliers = max(MIN_LASER_INLIERS, (total * MIN_LASER_INLIER_FRAC).toInt())
        if (bestInliers < minInliers) {
            lastSolveReason = "ransac_inl($bestInliers/$total)"
            return existing
        }

        var nx = bestNx; var ny = bestNy; var nz = bestNz; var d = bestD
        var meanX = 0.0; var meanY = 0.0; var meanZ = 0.0
        val weights = DoubleArray(total)
        for (pass in 0 until 2) {
            val thresh = if (pass == 0) LASER_INLIER_MM * 1.4 else LASER_INLIER_MM * 1.1
            var inlWCount = 0
            for (k in 0 until total) {
                val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                if (e <= thresh) {
                    val huber = if (e <= LASER_HUBER_MM) 1.0 else (LASER_HUBER_MM / e)
                    weights[k] = huber * cellBalanceW[k]
                    inlWCount++
                } else {
                    weights[k] = 0.0
                }
            }
            if (inlWCount < MIN_LASER_INLIERS) {
                lastSolveReason = "svd_inl($inlWCount)"
                return existing
            }
            val fit = fitWeightedPlaneWithSpread(xs, ys, zs, weights, total) ?: run {
                lastSolveReason = "svd_fail"
                return existing
            }
            nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            meanX = fit[6]; meanY = fit[7]; meanZ = fit[8]
            if (d > 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
        }
        if (!isPhysicallyPlausible(nx, ny, d)) {
            lastSolveReason = "implausible(B=${(-d).toInt()})"
            return existing
        }

        // Direct 3-DoF world-desk flatness MLE polish: minimizes exact world-space desk error
        // e_desk = b * (n_c · r) / (n · r) + d_c across all active-epoch rays weighted evenly
        // across (Z-bin, azimuth-quadrant) cells.
        var deskMadMm = Double.NaN
        if (nDeskRays >= MIN_LASER_INLIERS && nDeskFrames >= MIN_FRAMES_TO_LOCK) {
            val polished = polishPlaneOnFusedDesk(
                initNx = nx, initNy = ny, initNz = nz, initD = d,
                deskRx = deskRx, deskRy = deskRy, deskA = deskA, deskDc = deskDc,
                deskCell = deskCell, cellRayCount = cellRayCount, nRays = nDeskRays,
            )
            if (polished != null) {
                nx = polished[0]
                ny = polished[1]
                nz = polished[2]
                d = polished[3]
                deskMadMm = polished[4]
                // Refresh weighted centroid & weights for Fisher covariance with the polished plane.
                var wSumM = 0.0; var mx = 0.0; var my = 0.0; var mz = 0.0
                for (k in 0 until total) {
                    val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                    if (e <= LASER_INLIER_MM * 1.1) {
                        val wk = (if (e <= LASER_HUBER_MM) 1.0 else (LASER_HUBER_MM / e)) * cellBalanceW[k]
                        weights[k] = wk
                        wSumM += wk
                        mx += wk * xs[k]; my += wk * ys[k]; mz += wk * zs[k]
                    } else {
                        weights[k] = 0.0
                    }
                }
                if (wSumM > 1e-6) {
                    meanX = mx / wSumM; meanY = my / wSumM; meanZ = mz / wSumM
                }
            }
        }

        val verticalStripe = abs(nx) >= abs(ny)
        val errs = DoubleArray(total)
        val inlZ = DoubleArray(total)
        val inlLong = DoubleArray(total)
        val inlSigned = DoubleArray(total)
        var inl = 0
        for (k in 0 until total) {
            val sr = nx * xs[k] + ny * ys[k] + nz * zs[k] + d
            val e = abs(sr)
            if (e <= LASER_INLIER_MM * 1.2) {
                errs[inl] = e
                inlZ[inl] = zs[k]
                inlLong[inl] = if (verticalStripe) ys[k] else xs[k]
                inlSigned[inl] = sr
                inl++
            }
        }
        if (inl < minInliers) {
            lastSolveReason = "post_inl($inl/$total)"
            return existing
        }
        errs.sort(0, inl)
        val madMm = errs[inl / 2]
        if (!madMm.isFinite() || madMm > MAX_LOCK_MAD_MM) {
            lastSolveReason = "mad(%.1fmm)".format(java.util.Locale.US, madMm)
            return existing
        }

        // Auto-prune poisoned / stale pre-loop-shift outlier frames so early drifted frames
        // never stay trapped in cellFrames dragging desk/bias/est30cm into BAD after clean sweeps.
        if (allowPrune && prunePoisonedFrames(nx, ny, nz, d, madMm, deskMadMm, nStoredFrames)) {
            return trySolveLaserPlane(existing, allowPrune = false)
        }

        // Vertical / long-axis span of inliers (constrains laser-sheet roll).
        inlLong.sort(0, inl)
        val ySpanMm = inlLong[(inl * 9) / 10] - inlLong[inl / 10]

        // Near / mid / far depth-third median signed residual (catches VIO bowing / scale drift).
        val inlZSorted = inlZ.copyOf(inl).also { it.sort() }
        val z33 = inlZSorted[inl / 3]
        val z66 = inlZSorted[(inl * 2) / 3]
        val nearR = DoubleArray(inl)
        val midR = DoubleArray(inl)
        val farR = DoubleArray(inl)
        var nNear = 0; var nMid = 0; var nFar = 0
        for (k in 0 until inl) {
            val z = inlZ[k]
            when {
                z <= z33 -> nearR[nNear++] = inlSigned[k]
                z >= z66 -> farR[nFar++] = inlSigned[k]
                else -> midR[nMid++] = inlSigned[k]
            }
        }
        var maxBinBiasMm = 0.0
        if (nNear >= 8) { nearR.sort(0, nNear); maxBinBiasMm = max(maxBinBiasMm, abs(nearR[nNear / 2])) }
        if (nMid >= 8) { midR.sort(0, nMid); maxBinBiasMm = max(maxBinBiasMm, abs(midR[nMid / 2])) }
        if (nFar >= 8) { farR.sort(0, nFar); maxBinBiasMm = max(maxBinBiasMm, abs(farR[nFar / 2])) }

        // Tangent-plane Fisher covariance for (yaw, roll, offset) uncertainty, scaled to effective
        // independent frames so correlated pixels within one frame do not understate uncertainty.
        var ezx = -nz * nx; var ezy = -nz * ny; var ezz = 1.0 - nz * nz
        val ezLen = sqrt(ezx * ezx + ezy * ezy + ezz * ezz)
        if (ezLen > 1e-6) {
            ezx /= ezLen; ezy /= ezLen; ezz /= ezLen
        } else {
            ezx = 0.0; ezy = 0.0; ezz = 1.0
        }
        val eyx = ny * ezz - nz * ezy
        val eyy = nz * ezx - nx * ezz
        val eyz = nx * ezy - ny * ezx
        var wSumCov = 0.0
        var sUU = 0.0; var sVV = 0.0; var sUV = 0.0
        for (k in 0 until total) {
            val wk = weights[k]
            if (wk <= 0.0) continue
            val dx = xs[k] - meanX; val dy = ys[k] - meanY; val dz = zs[k] - meanZ
            val uk = dx * ezx + dy * ezy + dz * ezz
            val vk = dx * eyx + dy * eyy + dz * eyz
            wSumCov += wk
            sUU += wk * uk * uk
            sVV += wk * vk * vk
            sUV += wk * uk * vk
        }
        val cUU = if (wSumCov > 1e-6) sUU / wSumCov else 0.0
        val cVV = if (wSumCov > 1e-6) sVV / wSumCov else 0.0
        val cUV = if (wSumCov > 1e-6) sUV / wSumCov else 0.0
        val nEff = max(3.0, min(nStoredFrames.toDouble(), activeBins * 3.0))
        val sigmaPerp = max(0.25, 1.4826 * madMm)
        val detCov = cUU * cVV - cUV * cUV
        val varFactor = (sigmaPerp * sigmaPerp) / nEff
        val sigmaYawRad = when {
            detCov > 1.0 && cVV > 0.0 -> sqrt((varFactor * (cVV / detCov)).coerceAtLeast(0.0))
            cUU > 1.0 -> sqrt(varFactor / cUU)
            else -> Double.NaN
        }
        val sigmaRollRad = when {
            detCov > 1.0 && cUU > 0.0 -> sqrt((varFactor * (cUU / detCov)).coerceAtLeast(0.0))
            cVV > 1.0 -> sqrt(varFactor / cVV)
            else -> Double.NaN
        }
        val sigmaYawDeg = if (sigmaYawRad.isFinite()) Math.toDegrees(sigmaYawRad) else Double.NaN
        val sigmaRollDeg = if (sigmaRollRad.isFinite()) Math.toDegrees(sigmaRollRad) else Double.NaN
        val sigmaDmMm = sigmaPerp / sqrt(nEff)
        val leverMm = max(abs(200.0 - meanZ), abs(350.0 - meanZ)).coerceAtLeast(60.0)
        val sigmaPerpScan = if (sigmaYawRad.isFinite()) hypot(sigmaDmMm, leverMm * sigmaYawRad) else sigmaDmMm
        val sigmaPerpTotal = hypot(sigmaPerpScan, maxBinBiasMm)
        val estErr30cmMm = sigmaPerpTotal * (300.0 / abs(d).coerceAtLeast(25.0))

        val surfMadMed = fusedSurf?.madMm?.takeIf { it.isFinite() } ?: if (surfMadCount > 0) {
            val copy = surfMadRing.copyOf(surfMadCount).also { it.sort() }
            copy[surfMadCount / 2]
        } else Double.NaN

        val model = AutoLaserPlane.PlaneModel(
            nx = nx,
            ny = ny,
            nz = nz,
            dMm = d,
            residualMadMm = madMm,
            inlierCount = inl,
            zSpanMm = zSpan,
            source = AutoLaserPlane.SOURCE_VIO_SURFACE,
            totalPoints = total,
            activeBins = activeBins,
            framesAccepted = framesAccepted,
            zMinMm = zMinMm,
            zMaxMm = zMaxMm,
            ySpanMm = ySpanMm,
            surfaceMadMm = surfMadMed,
            maxBinBiasMm = maxBinBiasMm,
            sigmaYawDeg = sigmaYawDeg,
            sigmaRollDeg = sigmaRollDeg,
            estErr30cmMm = estErr30cmMm,
            azimuthSpanDeg = azimuthSpanDeg,
            deskMadMm = deskMadMm,
        )

        if (existing != null) {
            val oldRank = existing.qualityGrade().ordinal // 0=GOOD, 1=FAIR, 2=BAD
            val newRank = model.qualityGrade().ordinal
            val gradeWorsened = newRank > oldRank
            val gradeImproved = newRank < oldRank
            val oldAz = if (existing.azimuthSpanDeg.isFinite()) existing.azimuthSpanDeg else 0.0
            val azExpanded = azimuthSpanDeg.isFinite() && azimuthSpanDeg > oldAz + 12.0
            val stillNeedsMultiAngle = oldAz < AutoLaserPlane.MIN_GOOD_AZIMUTH_SPAN_DEG && azExpanded && madMm <= 1.5
            val deskImproved = deskMadMm.isFinite() &&
                (!existing.deskMadMm.isFinite() || deskMadMm < existing.deskMadMm - 0.05)
            // Never let a narrow single-direction fit (e.g. az=8°) block a broader multi-angle
            // calibration (e.g. az=95°) simply because opposing views expose single-angle tilt!
            if (!gradeImproved && !stillNeedsMultiAngle && (gradeWorsened ||
                (madMm > existing.residualMadMm + 0.5 && zSpan <= existing.zSpanMm + 15.0 && !azExpanded && !deskImproved))
            ) {
                lastSolveReason = "keep_prev(g=%s,m=%.2f,d=%.2f,e=%.1f,az=%.0f)".format(
                    java.util.Locale.US, model.qualityGrade().label, madMm,
                    if (deskMadMm.isFinite()) deskMadMm else -1.0,
                    if (estErr30cmMm.isFinite()) estErr30cmMm else -1.0,
                    azimuthSpanDeg,
                )
                return existing
            }
        }
        lastSolveReason = "ok(${model.qualityGrade().label})"
        lockedPlane = model
        return model
    }

    /**
     * Exact analytical 3-DoF Huber-IRLS Levenberg-Marquardt polish directly minimizing end-to-end
     * world-desk reconstruction error `e_desk(n, b) = b * (n_c · r) / (n · r) + d_c` across all
     * active-epoch calibration rays. Returns `[nx, ny, nz, dMm, deskMadMm]`, or `null` if invalid.
     */
    private fun polishPlaneOnFusedDesk(
        initNx: Double,
        initNy: Double,
        initNz: Double,
        initD: Double,
        deskRx: DoubleArray,
        deskRy: DoubleArray,
        deskA: DoubleArray,
        deskDc: DoubleArray,
        deskCell: IntArray,
        cellRayCount: IntArray,
        nRays: Int,
    ): DoubleArray? {
        val errScratch = DoubleArray(nRays)
        fun evalDeskMad(cx: Double, cy: Double, cz: Double, bMm: Double): Double {
            var m = 0
            for (k in 0 until nRays) {
                val den = cx * deskRx[k] + cy * deskRy[k] + cz
                if (den <= 0.05) continue
                val e = abs((bMm * deskA[k]) / den + deskDc[k])
                if (e.isFinite()) errScratch[m++] = e
            }
            if (m < MIN_LASER_INLIERS) return Double.NaN
            errScratch.sort(0, m)
            return errScratch[m / 2]
        }

        var nx = initNx; var ny = initNy; var nz = initNz
        var b = -initD
        val initMad = evalDeskMad(nx, ny, nz, b)
        if (!initMad.isFinite()) return null

        var bestNx = nx; var bestNy = ny; var bestNz = nz; var bestB = b; var bestMad = initMad
        var lambda = 1e-3

        for (iter in 0 until 8) {
            val delta = max(0.8, 1.5 * bestMad)
            val clip = max(12.0, 6.0 * bestMad)
            // Orthonormal tangent basis (u, v) around current normal n.
            var ux = -nz * nx; var uy = -nz * ny; var uz = 1.0 - nz * nz
            val uLen = sqrt(ux * ux + uy * uy + uz * uz)
            if (uLen > 1e-5) {
                ux /= uLen; uy /= uLen; uz /= uLen
            } else {
                ux = 1.0; uy = 0.0; uz = 0.0
            }
            val vx = ny * uz - nz * uy
            val vy = nz * ux - nx * uz
            val vz = nx * uy - ny * ux

            var h00 = 0.0; var h01 = 0.0; var h02 = 0.0
            var h11 = 0.0; var h12 = 0.0; var h22 = 0.0
            var g0 = 0.0; var g1 = 0.0; var g2 = 0.0
            var used = 0

            for (k in 0 until nRays) {
                val rx = deskRx[k]; val ry = deskRy[k]
                val den = nx * rx + ny * ry + nz
                if (den <= 0.05) continue
                val aVal = deskA[k]
                val res = (b * aVal) / den + deskDc[k]
                val aRes = abs(res)
                if (!aRes.isFinite() || aRes > clip) continue
                val wCell = 1.0 / cellRayCount[deskCell[k]].coerceAtLeast(1).toDouble()
                val wHuber = if (aRes <= delta) 1.0 else (delta / aRes)
                val wt = wCell * wHuber

                val jb = aVal / den
                val sc = -(b * aVal) / (den * den)
                val ja = sc * (ux * rx + uy * ry + uz)
                val jbt = sc * (vx * rx + vy * ry + vz)

                h00 += wt * ja * ja; h01 += wt * ja * jbt; h02 += wt * ja * jb
                h11 += wt * jbt * jbt; h12 += wt * jbt * jb; h22 += wt * jb * jb
                g0 += wt * ja * res; g1 += wt * jbt * res; g2 += wt * jb * res
                used++
            }
            if (used < MIN_LASER_INLIERS) break

            val d00 = h00 + lambda * max(h00, 1e-3)
            val d11 = h11 + lambda * max(h11, 1e-3)
            val d22 = h22 + lambda * max(h22, 1e-3)
            // Closed-form 3x3 symmetric solve (H_damped * step = -g).
            val c00 = d11 * d22 - h12 * h12
            val c01 = h02 * h12 - h01 * d22
            val c02 = h01 * h12 - h02 * d11
            val c11 = d00 * d22 - h02 * h02
            val c12 = h01 * h02 - d00 * h12
            val c22 = d00 * d11 - h01 * h01
            val det = d00 * c00 + h01 * c01 + h02 * c02
            if (!det.isFinite() || abs(det) < 1e-12) break
            val invDet = 1.0 / det
            val da = (-(c00 * g0 + c01 * g1 + c02 * g2) * invDet).coerceIn(-0.05, 0.05)
            val db = (-(c01 * g0 + c11 * g1 + c12 * g2) * invDet).coerceIn(-0.05, 0.05)
            val dB = (-(c02 * g0 + c12 * g1 + c22 * g2) * invDet).coerceIn(-8.0, 8.0)

            var cnx = nx + da * ux + db * vx
            var cny = ny + da * uy + db * vy
            var cnz = nz + da * uz + db * vz
            val nLen = sqrt(cnx * cnx + cny * cny + cnz * cnz)
            val cb = b + dB
            if (!nLen.isFinite() || nLen < 1e-6 || !cb.isFinite()) break
            cnx /= nLen; cny /= nLen; cnz /= nLen
            if (!isPhysicallyPlausible(cnx, cny, -cb)) {
                lambda *= 10.0
                continue
            }
            val candMad = evalDeskMad(cnx, cny, cnz, cb)
            if (candMad.isFinite() && candMad <= bestMad + 0.01) {
                nx = cnx; ny = cny; nz = cnz; b = cb
                if (candMad < bestMad) {
                    bestNx = nx; bestNy = ny; bestNz = nz; bestB = b; bestMad = candMad
                }
                lambda = max(1e-5, lambda * 0.3)
                if (abs(da) < 1e-4 && abs(db) < 1e-4 && abs(dB) < 0.02) break
            } else {
                lambda *= 8.0
                if (lambda > 1e3) break
            }
        }

        return if (bestMad <= initMad + 0.02 && isPhysicallyPlausible(bestNx, bestNy, -bestB)) {
            doubleArrayOf(bestNx, bestNy, bestNz, -bestB, bestMad)
        } else {
            doubleArrayOf(initNx, initNy, initNz, initD, initMad)
        }
    }

    private fun isPhysicallyPlausible(nx: Double, ny: Double, dMm: Double): Boolean {
        if (-dMm < MIN_BASELINE_MM || -dMm > MAX_BASELINE_MM) return false
        return max(abs(nx), abs(ny)) >= MIN_MAJOR_AXIS_NORMAL
    }

    /**
     * Evicts stored calibration frames whose per-frame laser or world-desk residual is a clear
     * outlier relative to the solved consensus plane (e.g. early pre-loop-shift frames that froze
     * with a 10-45 mm VIO jump). Only prunes when surviving frames still satisfy every lock gate.
     */
    private fun prunePoisonedFrames(
        nx: Double,
        ny: Double,
        nz: Double,
        d: Double,
        madMm: Double,
        deskMadMm: Double,
        nStoredFrames: Int,
    ): Boolean {
        if (nStoredFrames < MIN_FRAMES_TO_LOCK + 3) return false
        val laserCut = max(3.5, 3.0 * madMm)
        val staleLaserCut = max(2.6, 2.4 * madMm)
        val hasDesk = deskMadMm.isFinite()
        val deskCut = if (hasDesk) max(7.0, 3.0 * deskMadMm) else Double.POSITIVE_INFINITY
        val staleDeskCut = if (hasDesk) max(5.5, 2.4 * deskMadMm) else Double.POSITIVE_INFINITY
        val bMm = -d

        var curEpochFrames = 0
        for (cell in cellFrames) {
            for (f in cell) if (f.surfaceEpoch == surfaceEpoch) curEpochFrames++
        }
        val tightenStale = curEpochFrames >= MIN_FRAMES_TO_LOCK

        val badFrames = HashSet<CalibFrame>()
        val survBinCounts = IntArray(numBins)
        var survFrames = 0
        var survRays = 0
        var survZMin = Double.POSITIVE_INFINITY
        var survZMax = Double.NEGATIVE_INFINITY
        val tmpLaser = DoubleArray(MAX_RAYS_PER_FRAME)
        val tmpDesk = DoubleArray(MAX_RAYS_PER_FRAME)

        for (cell in cellFrames) {
            for (f in cell) {
                val ncx = f.camNcx; val ncy = f.camNcy; val ncz = f.camNcz; val dcMm = f.camDcMm
                var nl = 0
                var nd = 0
                var fMinZ = Double.POSITIVE_INFINITY
                var fMaxZ = Double.NEGATIVE_INFINITY
                if (ncz.isFinite() && dcMm.isFinite() && abs(ncz) >= MIN_SURFACE_VIEW_COS) {
                    for (k in f.rx.indices) {
                        val rx = f.rx[k].toDouble()
                        val ry = f.ry[k].toDouble()
                        val denom = ncx * rx + ncy * ry + ncz
                        val rayLen = sqrt(rx * rx + ry * ry + 1.0)
                        if (!denom.isFinite() || abs(denom) < MIN_RAY_SURFACE_COS * rayLen) continue
                        val z = -dcMm / denom
                        if (!z.isFinite() || z < MIN_Z_MM || z >= MAX_Z_MM) continue
                        if (nl < tmpLaser.size) {
                            tmpLaser[nl++] = abs(nx * (rx * z) + ny * (ry * z) + nz * z + d)
                        }
                        val lDen = nx * rx + ny * ry + nz
                        if (hasDesk && lDen > 0.05 && nd < tmpDesk.size) {
                            val de = abs((bMm * denom) / lDen + dcMm)
                            if (de.isFinite()) tmpDesk[nd++] = de
                        }
                        if (z < fMinZ) fMinZ = z
                        if (z > fMaxZ) fMaxZ = z
                    }
                }
                val isStale = tightenStale && f.surfaceEpoch < surfaceEpoch
                val lCut = if (isStale) staleLaserCut else laserCut
                val dCut = if (isStale) staleDeskCut else deskCut
                var poisoned = false
                if (nl >= 3) {
                    tmpLaser.sort(0, nl)
                    if (tmpLaser[nl / 2] > lCut) poisoned = true
                }
                if (!poisoned && nd >= 3) {
                    tmpDesk.sort(0, nd)
                    if (tmpDesk[nd / 2] > dCut) poisoned = true
                }
                if (poisoned) {
                    badFrames.add(f)
                } else if (nl > 0) {
                    survFrames++
                    survRays += nl
                    survBinCounts[f.zBin] += nl
                    if (fMinZ < survZMin) survZMin = fMinZ
                    if (fMaxZ > survZMax) survZMax = fMaxZ
                }
            }
        }
        if (badFrames.isEmpty()) return false
        var survBins = 0
        for (c in survBinCounts) if (c >= 4) survBins++
        if (survFrames < MIN_FRAMES_TO_LOCK ||
            survRays < MIN_POINTS_TO_LOCK ||
            survBins < MIN_Z_BINS_TO_LOCK ||
            (survZMax - survZMin) < MIN_Z_SPAN_MM
        ) {
            return false
        }
        for (cell in cellFrames) {
            cell.removeAll(badFrames)
        }
        return true
    }

    private fun updateStatusSnapshot(
        surfaceDetected: Boolean,
        surfaceInliers: Int,
        surfaceMadMm: Double,
    ) {
        val binCounts = IntArray(numBins)
        var maxRays = 0
        var nStoredFrames = 0
        for (cell in cellFrames) {
            for (f in cell) {
                maxRays += f.fallbackPtsMm.size / 3
                nStoredFrames++
            }
        }
        val zs = DoubleArray(maxRays)
        val azList = DoubleArray(nStoredFrames)
        var total = 0
        var azCount = 0
        for (cell in cellFrames) {
            for (f in cell) {
                azList[azCount++] = f.azDeg
                val fp = f.fallbackPtsMm
                val nPts = fp.size / 3
                for (k in 0 until nPts) {
                    val z = fp[k * 3 + 2].toDouble()
                    if (z.isFinite() && z >= MIN_Z_MM && z < MAX_Z_MM) {
                        val b = ((z - MIN_Z_MM) / BIN_WIDTH_MM).toInt().coerceIn(0, numBins - 1)
                        binCounts[b]++
                        zs[total++] = z
                    }
                }
            }
        }
        var activeBins = 0
        val binFill = FloatArray(numBins)
        for (b in 0 until numBins) {
            val c = binCounts[b]
            binFill[b] = (c.toFloat() / BIN_FILL_TARGET_PTS).coerceIn(0f, 1f)
            if (c >= 4) activeBins++
        }
        val azSpan = computeCircularSpanDeg(azList, azCount)
        val locked = lockedPlane
        var zMinMm = Double.NaN
        var zMaxMm = Double.NaN
        val span = if (total >= 10) {
            zs.sort(0, total)
            zMinMm = zs[total / 10]
            zMaxMm = zs[(total * 9) / 10]
            (zMaxMm - zMinMm).coerceAtLeast(0.0)
        } else if (total >= 2) {
            zs.sort(0, total)
            zMinMm = zs[0]
            zMaxMm = zs[total - 1]
            (zMaxMm - zMinMm).coerceAtLeast(0.0)
        } else {
            zMinMm = locked?.zMinMm ?: Double.NaN
            zMaxMm = locked?.zMaxMm ?: Double.NaN
            locked?.zSpanMm ?: 0.0
        }
        lastStatus = Status(
            surfaceDetected = surfaceDetected,
            surfaceInliers = surfaceInliers,
            surfaceMadMm = surfaceMadMm,
            framesAccepted = framesAccepted,
            totalPoints = total,
            requiredPoints = MIN_POINTS_TO_LOCK,
            activeBins = activeBins,
            requiredBins = MIN_Z_BINS_TO_LOCK,
            zSpanMm = span,
            requiredSpanMm = MIN_Z_SPAN_MM,
            locked = locked,
            zMinMm = zMinMm,
            zMaxMm = zMaxMm,
            binFill = binFill,
            azimuthSpanDeg = azSpan,
            deskMadMm = locked?.deskMadMm ?: Double.NaN,
        )
    }

    /**
     * Weighted 3×3 covariance eigendecomposition via Jacobi rotations.
     * Returns `[nx, ny, nz, d, evalMid, evalMax, meanX, meanY, meanZ]`, where `evalMid` and
     * `evalMax` are normalized weighted variances (`mm²`) along the two in-plane principal axes.
     */
    private fun fitWeightedPlaneWithSpread(
        xs: DoubleArray,
        ys: DoubleArray,
        zs: DoubleArray,
        weights: DoubleArray,
        n: Int,
    ): DoubleArray? {
        var wSum = 0.0
        var mx = 0.0; var my = 0.0; var mz = 0.0
        for (i in 0 until n) {
            val w = weights[i]
            if (w <= 0.0) continue
            wSum += w
            mx += w * xs[i]; my += w * ys[i]; mz += w * zs[i]
        }
        if (wSum <= 1e-6) return null
        mx /= wSum; my /= wSum; mz /= wSum

        val a = Array(3) { DoubleArray(3) }
        for (i in 0 until n) {
            val w = weights[i]
            if (w <= 0.0) continue
            val dx = xs[i] - mx; val dy = ys[i] - my; val dz = zs[i] - mz
            a[0][0] += w * dx * dx; a[0][1] += w * dx * dy; a[0][2] += w * dx * dz
            a[1][1] += w * dy * dy; a[1][2] += w * dy * dz; a[2][2] += w * dz * dz
        }
        val invW = 1.0 / wSum
        a[0][0] *= invW; a[0][1] *= invW; a[0][2] *= invW
        a[1][1] *= invW; a[1][2] *= invW; a[2][2] *= invW
        a[1][0] = a[0][1]; a[2][0] = a[0][2]; a[2][1] = a[1][2]

        val v = arrayOf(
            doubleArrayOf(1.0, 0.0, 0.0),
            doubleArrayOf(0.0, 1.0, 0.0),
            doubleArrayOf(0.0, 0.0, 1.0),
        )
        for (iter in 0 until 24) {
            var p = 0; var q = 1
            var maxOff = abs(a[0][1])
            if (abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = abs(a[0][2]) }
            if (abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = abs(a[1][2]) }
            if (maxOff < 1e-12) break
            val tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q])
            val t = (if (tau >= 0.0) 1.0 else -1.0) / (abs(tau) + hypot(1.0, tau))
            val c = 1.0 / hypot(1.0, t)
            val s = t * c
            val app = a[p][p]; val aqq = a[q][q]; val apq = a[p][q]
            a[p][p] = app - t * apq
            a[q][q] = aqq + t * apq
            a[p][q] = 0.0; a[q][p] = 0.0
            for (r in 0 until 3) {
                if (r != p && r != q) {
                    val arp = a[r][p]; val arq = a[r][q]
                    a[r][p] = c * arp - s * arq; a[p][r] = a[r][p]
                    a[r][q] = s * arp + c * arq; a[q][r] = a[r][q]
                }
                val vrp = v[r][p]; val vrq = v[r][q]
                v[r][p] = c * vrp - s * vrq
                v[r][q] = s * vrp + c * vrq
            }
        }
        val order = intArrayOf(0, 1, 2)
        if (a[order[1]][order[1]] < a[order[0]][order[0]]) { val t = order[0]; order[0] = order[1]; order[1] = t }
        if (a[order[2]][order[2]] < a[order[1]][order[1]]) { val t = order[1]; order[1] = order[2]; order[2] = t }
        if (a[order[1]][order[1]] < a[order[0]][order[0]]) { val t = order[0]; order[0] = order[1]; order[1] = t }

        val minIdx = order[0]
        val midIdx = order[1]
        val maxIdx = order[2]
        val nx = v[0][minIdx]; val ny = v[1][minIdx]; val nz = v[2][minIdx]
        val len = sqrt(nx * nx + ny * ny + nz * nz)
        if (!len.isFinite() || len < 1e-9) return null
        val unx = nx / len; val uny = ny / len; val unz = nz / len
        val d = -(unx * mx + uny * my + unz * mz)
        return doubleArrayOf(unx, uny, unz, d, a[midIdx][midIdx], a[maxIdx][maxIdx], mx, my, mz)
    }

    companion object {
        /**
         * Returns true ONLY when it is safe to feed triangulated laser 3D points into SuperVINS
         * as metric depth factors (`laserF`). Must return false while calibrating/refitting the
         * laser plane (`showPlaneRefitMarks`), when an unconfirmed >8% baseline jump is pending,
         * or when the active plane is missing, stereo-only, `FAIR`/`BAD`, or stale (> 14 days).
         *
         * On protected-baseline Stereo-UW rigs (e.g. Fold5 `14.92 mm`), live laser depth unlocks
         * strictly for physical ChArUco board calibrations OR fresh `GOOD` Guided 6-DoF BA planes
         * (`SOURCE_VIO_GUIDED_BA`, solved directly in the rig's exact `1.000×` stereo metric frame),
         * while legacy drifted `SOURCE_VIO_SURFACE` / `SOURCE_VIO_ORBIT` planes stay blocked from
         * fighting the stereo baseline.
         */
        fun shouldFeedLaserDepthToVio(
            showPlaneRefitMarks: Boolean,
            usingCalibratedPlane: Boolean,
            lockedPlane: AutoLaserPlane.PlaneModel?,
            baselineJumpUnconfirmed: Boolean = false,
            stereoRigHasProtectedBaseline: Boolean = false,
            nowMs: Long = System.currentTimeMillis(),
        ): Boolean {
            if (showPlaneRefitMarks) return false
            if (usingCalibratedPlane) return true
            if (baselineJumpUnconfirmed) return false
            val lp = lockedPlane ?: return false
            if (lp.source == AutoLaserPlane.SOURCE_STEREO) return false
            if (lp.qualityGrade() != AutoLaserPlane.QualityGrade.GOOD) return false
            if (stereoRigHasProtectedBaseline) {
                if (lp.source != AutoLaserPlane.SOURCE_VIO_GUIDED_BA) return false
                if (lp.isStale(nowMs)) return false
            }
            return true
        }

        // World flat-surface landmark gates (tuned for 640x480 120° UW SuperVINS + LighterGlue anchors)
        private const val MAX_FRONT_POINTS = 512
        private const val ANCHOR_FUSE_DEDUP_MM = 12.0
        private const val LANDMARK_MIN_Z_MM = 100.0
        private const val LANDMARK_MAX_Z_MM = 680.0
        private const val LANDMARK_MAX_TAN_X = 0.82
        private const val LANDMARK_MAX_TAN_Y = 0.68
        private const val MIN_SURFACE_LANDMARKS = 12
        private const val MIN_CACHE_VERIFY_LANDMARKS = 6
        private const val MIN_SURFACE_INLIERS = 10
        private const val MIN_SURFACE_INLIER_FRAC = 0.42
        private const val STRONG_SURFACE_INLIERS = 28
        private const val STRONG_SURFACE_INLIER_FRAC = 0.22
        private const val SURFACE_RANSAC_ITERS = 280
        private const val SURFACE_INLIER_MM = 9.5
        private const val SURFACE_HUBER_MM = 3.0
        private const val FUSED_SURFACE_HUBER_MM = 2.2
        private const val SURFACE_MIN_TRI_AREA2_MM2 = 2200.0
        private const val MAX_SURFACE_MAD_MM = 5.0
        private const val MAX_CACHE_VERIFY_MAD_MM = 6.5
        private const val MIN_SURFACE_STD_MINOR_MM = 20.0
        private const val MIN_SURFACE_STD_MAJOR_MM = 38.0
        private const val SAME_SURFACE_MIN_COS = 0.990 // ~8 deg
        private const val SAME_SURFACE_MAX_DIST_MM = 10.0
        private const val SMOOTH_DRIFT_SPLIT_MM = 4.5
        private const val SMOOTH_DRIFT_CONSECUTIVE = 3
        private const val SURFACE_MISS_CLEAR_COUNT = 3
        private const val MAX_SUPPORT_CACHE = 512
        private const val SUPPORT_DEDUP_MM = 12.0
        private const val SUPPORT_RADIUS_MM = 75.0

        // Ray-surface intersection & 2D (depth-bin x azimuth-quadrant) laser plane solver gates
        private const val MIN_LASER_PX = 10
        internal const val MAX_RAYS_PER_FRAME = 64
        internal const val MAX_TOTAL_POINTS = 3072
        private const val RANSAC_EVAL_CAP = 1280
        private const val MIN_ADDED_PER_FRAME = 5
        private const val MIN_SURFACE_VIEW_COS = 0.35 // <= ~69 deg from surface normal
        private const val MIN_RAY_SURFACE_COS = 0.30
        internal const val MIN_Z_MM = 120.0
        internal const val MAX_Z_MM = 560.0
        internal const val BIN_WIDTH_MM = 20.0
        private const val AZ_QUADRANTS = 4
        private const val MAX_FRAMES_PER_CELL = 2
        private const val BIN_FILL_TARGET_PTS = 96
        private const val LOOP_SETTLE_FRAMES = 8
        private const val MIN_FRAMES_TO_LOCK = 6
        private const val MIN_POINTS_TO_LOCK = 120
        private const val MIN_Z_BINS_TO_LOCK = 4
        private const val MIN_Z_SPAN_MM = 110.0
        private const val LASER_RANSAC_ITERS = 160
        private const val LASER_INLIER_MM = 6.0
        private const val LASER_HUBER_MM = 1.8
        private const val MIN_LASER_INLIERS = 75
        private const val MIN_LASER_INLIER_FRAC = 0.55
        private const val MAX_LOCK_MAD_MM = 3.5
        private const val REFINE_EVERY_FRAMES = 6
        private const val MIN_BASELINE_MM = 20.0
        private const val MAX_BASELINE_MM = 450.0
        private const val MIN_MAJOR_AXIS_NORMAL = 0.85
    }
}
