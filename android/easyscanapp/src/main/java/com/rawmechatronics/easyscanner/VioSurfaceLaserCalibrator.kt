package com.rawmechatronics.easyscanner

import kotlin.math.abs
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
 * patterned mat, cardboard, textured wall) and sweeping smoothly across ~16–45 cm:
 *
 * 1. Fits the flat world surface plane `Π_w: n_w · P_w + d_w = 0` to converged SuperVINS
 *    landmarks inside the front camera frustum (strictly gated on flatness `<= 2.5 mm` MAD,
 *    inlier fraction `>= 65%`, and genuine 2D spread so 3D cluttered scenes & 1D edges are
 *    rejected cleanly).
 * 2. Intersects undistorted Wide laser stripe rays (using live `K(D)` + distortion) against
 *    `Π_c = T_cw · Π_w`, keeping only intersections that lie within [SUPPORT_RADIUS_MM] of an
 *    actual inlier VIO landmark on that surface (preventing rays spilling past table edges
 *    from projecting onto the infinite plane extension).
 * 3. Accumulates the resulting camera-frame 3D laser points into depth-balanced 20 mm bins
 *    across 130–520 mm and solves the rigid laser plane `n_L · P_c + d_L = 0` in closed form
 *    (RANSAC + 2-pass Huber-IRLS SVD) once depth span reaches `>= 120 mm` across `>= 5` bins.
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
    private val binPts = Array(numBins) { FloatArray(MAX_PER_BIN * 3) }
    private val binCount = IntArray(numBins)
    private val binCursor = IntArray(numBins)

    private var framesAccepted = 0
    private var framesSinceRefine = 0
    private var lastRebootEpoch = -1
    private var consecutiveSurfaceMisses = 0
    private var lastFitBestInliers = 0
    private var lastFitInlierFrac = 0.0
    private var lastFitMadMm = Double.NaN
    private var lastFitReason = "idle"
    private val surfMadRing = DoubleArray(64)
    private var surfMadCount = 0
    private var surfMadCursor = 0

    // Short-term cache of the currently viewed flat world surface so close-range sweeps
    // (150–190 mm, where fewer VIO landmarks fit inside the narrow frustum) still retain full
    // plane stability and 2D support coverage as long as visible landmarks keep agreeing.
    private var cachedSurface: WorldPlane? = null
    private val cachedSupportX = DoubleArray(MAX_SUPPORT_CACHE)
    private val cachedSupportY = DoubleArray(MAX_SUPPORT_CACHE)
    private val cachedSupportZ = DoubleArray(MAX_SUPPORT_CACHE)
    private var cachedSupportCount = 0

    fun reset() {
        lockedPlane = null
        lastOverlay = null
        lastDiag = Diag()
        binCount.fill(0)
        binCursor.fill(0)
        framesAccepted = 0
        framesSinceRefine = 0
        consecutiveSurfaceMisses = 0
        surfMadCount = 0
        surfMadCursor = 0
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
        )
    }

    fun clearOverlay() {
        lastOverlay = null
    }

    /**
     * Projects converged SuperVINS 3D landmarks (split into flat-surface inliers vs off-plane
     * points) and saved LighterGlue virtual-anchor 3D marks into Wide analysis pixels `(u, v)`
     * using live `K(D)` + Brown-Conrady distortion for real-time feedback while refitting the
     * laser plane.
     */
    fun updateRefitOverlay(
        worldLandmarksM: FloatArray,
        loopAnchorPointsM: FloatArray,
        poseWorldToCam: RigidPose,
        wideCam: StereoLaserTriangulator.CameraModel,
        vioRebootEpoch: Int = 0,
    ): RefitOverlay {
        if (lastRebootEpoch >= 0 && vioRebootEpoch != lastRebootEpoch) {
            clearSurfaceCache()
        }
        lastRebootEpoch = vioRebootEpoch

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
        var activeSurf = cachedSurface
        if (nLm + nAnc >= MIN_CACHE_VERIFY_LANDMARKS && txMm.isFinite() && tyMm.isFinite() && tzMm.isFinite()) {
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

    private fun clearSurfaceCache() {
        cachedSurface = null
        cachedSupportCount = 0
        consecutiveSurfaceMisses = 0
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
    ): AutoLaserPlane.PlaneModel? {
        val curLocked = lockedPlane
        if (!allowRefit) return curLocked

        if (lastRebootEpoch >= 0 && vioRebootEpoch != lastRebootEpoch) {
            // World coordinates reset across a VIO reboot; drop world-surface cache while keeping
            // already-collected camera-frame laser bins (the physical laser mount did not move).
            clearSurfaceCache()
        }
        lastRebootEpoch = vioRebootEpoch

        val nLm = worldLandmarksM.size / 3
        val nAnc = loopAnchorPointsM.size / 3
        if (!motionAcceptable) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "motion_fast")
            return curLocked
        }
        if (wideCount < MIN_LASER_PX || wideOffset < 0 || wideOffset + wideCount * 2 > widePx.size) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "few_laser_px")
            return curLocked
        }
        if (nLm + nAnc < MIN_CACHE_VERIFY_LANDMARKS) {
            lastDiag = Diag(lmCount = nLm, anchorCount = nAnc, laserCount = wideCount, rejectReason = "few_landmarks")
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
        val step = max(1, wideCount / MAX_RAYS_PER_FRAME)
        val norm = DoubleArray(2)
        val supportR2 = SUPPORT_RADIUS_MM * SUPPORT_RADIUS_MM
        var added = 0
        var i = 0
        while (i < wideCount) {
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
                        if (hasNearbySupport(wx, wy, wz, supportR2)) {
                            ingestLaserPoint(xc.toFloat(), yc.toFloat(), z.toFloat())
                            added++
                        }
                    }
                }
            }
            i += step
        }

        if (added >= MIN_ADDED_PER_FRAME) {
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

        // If enough live landmarks + anchors are visible, fit fresh flat plane via RANSAC + SVD.
        if (nFront >= MIN_SURFACE_LANDMARKS) {
            val fresh = fitWorldSurfacePlane(fxW, fyW, fzW, nFront, camWx, camWy, camWz)
            if (fresh != null) {
                if (mutateCache) {
                    consecutiveSurfaceMisses = 0
                    val prev = cachedSurface
                    val sameSurface = prev != null && isSameWorldPlane(prev, fresh)
                    if (!sameSurface) {
                        cachedSupportCount = 0
                    }
                    cachedSurface = fresh
                    appendSupportInliers(fresh, fxW, fyW, fzW, nFront)
                }
                return fresh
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
        }
        return cached.copy(madMm = mad, inlierCount = inl)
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
                    (k + framesAccepted) % MAX_SUPPORT_CACHE
                }
                cachedSupportX[slot] = x
                cachedSupportY[slot] = y
                cachedSupportZ[slot] = z
            }
        }
    }

    private fun hasNearbySupport(wx: Double, wy: Double, wz: Double, r2: Double): Boolean {
        for (j in 0 until cachedSupportCount) {
            val dx = wx - cachedSupportX[j]
            val dy = wy - cachedSupportY[j]
            val dz = wz - cachedSupportZ[j]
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
    ): WorldPlane? {
        var bestInliers = 0
        var bestNx = 0.0; var bestNy = 0.0; var bestNz = 0.0; var bestD = 0.0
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
        lastFitBestInliers = bestInliers
        lastFitInlierFrac = if (n > 0) bestInliers.toDouble() / n else 0.0
        if (bestInliers < minNeeded) {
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
        if (inl < minNeeded) {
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

    private fun ingestLaserPoint(x: Float, y: Float, z: Float) {
        val b = ((z - MIN_Z_MM) / BIN_WIDTH_MM).toInt()
        if (b !in 0 until numBins) return
        val slot = binCursor[b]
        val arr = binPts[b]
        arr[slot * 3] = x
        arr[slot * 3 + 1] = y
        arr[slot * 3 + 2] = z
        binCursor[b] = (slot + 1) % MAX_PER_BIN
        if (binCount[b] < MAX_PER_BIN) binCount[b]++
    }

    private fun trySolveLaserPlane(existing: AutoLaserPlane.PlaneModel?): AutoLaserPlane.PlaneModel? {
        var total = 0
        var activeBins = 0
        for (b in 0 until numBins) {
            val c = binCount[b]
            if (c > 0) {
                total += c
                if (c >= 4) activeBins++
            }
        }
        if (total < MIN_POINTS_TO_LOCK || activeBins < MIN_Z_BINS_TO_LOCK) return existing

        val xs = DoubleArray(total)
        val ys = DoubleArray(total)
        val zs = DoubleArray(total)
        var w = 0
        for (b in 0 until numBins) {
            val c = binCount[b]
            val arr = binPts[b]
            for (k in 0 until c) {
                xs[w] = arr[k * 3].toDouble()
                ys[w] = arr[k * 3 + 1].toDouble()
                zs[w] = arr[k * 3 + 2].toDouble()
                w++
            }
        }

        val zSorted = zs.copyOf().also { it.sort() }
        val zMinMm = zSorted[total / 10]
        val zMaxMm = zSorted[(total * 9) / 10]
        val zSpan = zMaxMm - zMinMm
        if (zSpan < MIN_Z_SPAN_MM) return existing

        var bestInliers = 0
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
            for (k in 0 until total) {
                if (abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d) <= LASER_INLIER_MM) cnt++
            }
            if (cnt > bestInliers) {
                bestInliers = cnt
                bestNx = nx; bestNy = ny; bestNz = nz; bestD = d
            }
        }

        val minInliers = max(MIN_LASER_INLIERS, (total * MIN_LASER_INLIER_FRAC).toInt())
        if (bestInliers < minInliers) return existing

        var nx = bestNx; var ny = bestNy; var nz = bestNz; var d = bestD
        var meanX = 0.0; var meanY = 0.0; var meanZ = 0.0
        val weights = DoubleArray(total)
        for (pass in 0 until 2) {
            val thresh = if (pass == 0) LASER_INLIER_MM * 1.4 else LASER_INLIER_MM * 1.1
            var wSum = 0.0
            for (k in 0 until total) {
                val e = abs(nx * xs[k] + ny * ys[k] + nz * zs[k] + d)
                if (e <= thresh) {
                    val wk = if (e <= LASER_HUBER_MM) 1.0 else (LASER_HUBER_MM / e)
                    weights[k] = wk
                    wSum += wk
                } else {
                    weights[k] = 0.0
                }
            }
            if (wSum < MIN_LASER_INLIERS) return existing
            val fit = fitWeightedPlaneWithSpread(xs, ys, zs, weights, total) ?: return existing
            nx = fit[0]; ny = fit[1]; nz = fit[2]; d = fit[3]
            meanX = fit[6]; meanY = fit[7]; meanZ = fit[8]
            if (d > 0.0) {
                nx = -nx; ny = -ny; nz = -nz; d = -d
            }
        }
        if (!isPhysicallyPlausible(nx, ny, d)) return existing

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
        if (inl < minInliers) return existing
        errs.sort(0, inl)
        val madMm = errs[inl / 2]
        if (!madMm.isFinite() || madMm > MAX_LOCK_MAD_MM) return existing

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
        val nEff = max(3.0, min(framesAccepted.toDouble(), activeBins * 2.5))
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

        val surfMadMed = if (surfMadCount > 0) {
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
        )

        if (existing != null) {
            val oldRank = existing.qualityGrade().ordinal // 0=GOOD, 1=FAIR, 2=BAD
            val newRank = model.qualityGrade().ordinal
            val gradeWorsened = newRank > oldRank
            val gradeImproved = newRank < oldRank
            if (!gradeImproved && (gradeWorsened || (madMm > existing.residualMadMm + 0.5 && zSpan <= existing.zSpanMm + 15.0))) {
                return existing
            }
        }
        lockedPlane = model
        return model
    }

    private fun isPhysicallyPlausible(nx: Double, ny: Double, dMm: Double): Boolean {
        if (-dMm < MIN_BASELINE_MM || -dMm > MAX_BASELINE_MM) return false
        return max(abs(nx), abs(ny)) >= MIN_MAJOR_AXIS_NORMAL
    }

    private fun updateStatusSnapshot(
        surfaceDetected: Boolean,
        surfaceInliers: Int,
        surfaceMadMm: Double,
    ) {
        var total = 0
        var activeBins = 0
        val binFill = FloatArray(numBins)
        for (b in 0 until numBins) {
            val c = binCount[b]
            binFill[b] = (c.toFloat() / MAX_PER_BIN).coerceIn(0f, 1f)
            if (c > 0) {
                total += c
                if (c >= 4) activeBins++
            }
        }
        val locked = lockedPlane
        var zMinMm = Double.NaN
        var zMaxMm = Double.NaN
        val span = if (total >= 10) {
            val zs = DoubleArray(total)
            var w = 0
            for (b in 0 until numBins) {
                val c = binCount[b]
                val arr = binPts[b]
                for (k in 0 until c) {
                    zs[w++] = arr[k * 3 + 2].toDouble()
                }
            }
            zs.sort()
            zMinMm = zs[total / 10]
            zMaxMm = zs[(total * 9) / 10]
            (zMaxMm - zMinMm).coerceAtLeast(0.0)
        } else if (total >= 2) {
            var lo = Double.POSITIVE_INFINITY
            var hi = Double.NEGATIVE_INFINITY
            for (b in 0 until numBins) {
                val c = binCount[b]
                val arr = binPts[b]
                for (k in 0 until c) {
                    val z = arr[k * 3 + 2].toDouble()
                    if (z < lo) lo = z
                    if (z > hi) hi = z
                }
            }
            zMinMm = lo
            zMaxMm = hi
            (hi - lo).coerceAtLeast(0.0)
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
        // World flat-surface landmark gates (tuned for 640x480 120° UW SuperVINS + LighterGlue anchors)
        private const val MAX_FRONT_POINTS = 512
        private const val ANCHOR_FUSE_DEDUP_MM = 12.0
        private const val LANDMARK_MIN_Z_MM = 100.0
        private const val LANDMARK_MAX_Z_MM = 900.0
        private const val LANDMARK_MAX_TAN_X = 0.82
        private const val LANDMARK_MAX_TAN_Y = 0.68
        private const val MIN_SURFACE_LANDMARKS = 12
        private const val MIN_CACHE_VERIFY_LANDMARKS = 6
        private const val MIN_SURFACE_INLIERS = 10
        private const val MIN_SURFACE_INLIER_FRAC = 0.42
        private const val SURFACE_RANSAC_ITERS = 140
        private const val SURFACE_INLIER_MM = 11.0
        private const val SURFACE_HUBER_MM = 3.0
        private const val SURFACE_MIN_TRI_AREA2_MM2 = 2200.0
        private const val MAX_SURFACE_MAD_MM = 5.5
        private const val MAX_CACHE_VERIFY_MAD_MM = 6.5
        private const val MIN_SURFACE_STD_MINOR_MM = 20.0
        private const val MIN_SURFACE_STD_MAJOR_MM = 38.0
        private const val SAME_SURFACE_MIN_COS = 0.990 // ~8 deg
        private const val SAME_SURFACE_MAX_DIST_MM = 14.0
        private const val SURFACE_MISS_CLEAR_COUNT = 3
        private const val MAX_SUPPORT_CACHE = 320
        private const val SUPPORT_DEDUP_MM = 14.0
        private const val SUPPORT_RADIUS_MM = 75.0

        // Ray-surface intersection & depth-binned laser plane solver gates
        private const val MIN_LASER_PX = 10
        private const val MAX_RAYS_PER_FRAME = 64
        private const val MIN_ADDED_PER_FRAME = 5
        private const val MIN_SURFACE_VIEW_COS = 0.35 // <= ~69 deg from surface normal
        private const val MIN_RAY_SURFACE_COS = 0.30
        internal const val MIN_Z_MM = 120.0
        internal const val MAX_Z_MM = 560.0
        internal const val BIN_WIDTH_MM = 20.0
        private const val MAX_PER_BIN = 45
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
        private const val MIN_BASELINE_MM = 38.0
        private const val MAX_BASELINE_MM = 450.0
        private const val MIN_MAJOR_AXIS_NORMAL = 0.85
    }
}
