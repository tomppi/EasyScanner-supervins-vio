package com.rawmechatronics.easyscanner

/**
 * Zero-GC, double-buffered 60 Hz 3D-to-2D projector for all active and memorized
 * `PersistentVioMap` landmarks onto the live Wide camera preview.
 *
 * Designed so the user can do a full 360° pre-scan VIO pass around an object (with or without
 * the laser active), watch memorized 3D points accumulate directly on the model surface and turn
 * gold when re-locked (`↻`), and then press **Start scan** to capture laser points on top of
 * that pre-mapped 3D visual scaffold.
 */
class VioMemoryOverlay {
    companion object {
        const val MAX_POINTS = 6000
        const val FLAG_FROZEN = 1
        const val FLAG_IN_ROI = 2
        const val FLAG_RELOCKED = 4
        const val MIN_DEPTH_M = 0.06
        const val MAX_DEPTH_M = 3.50
        // Activate O(1)-clear screen-cell deduplication when projecting dense clouds (>400 pts)
        // so overlapping memorized points never cause excessive GPU overdraw at 60 Hz.
        const val DENSE_THIN_THRESHOLD = 400
        private const val OCC_GRID_W = 240
        private const val OCC_GRID_H = 180
        private const val OCC_GRID_LEN = OCC_GRID_W * OCC_GRID_H
        private val hasNativeProjector: Boolean by lazy {
            runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
        }
    }

    class FrameSnapshot(capacity: Int) {
        val memBgPx = FloatArray(capacity * 2)
        val memObjPx = FloatArray(capacity * 2)
        val activePx = FloatArray(capacity * 2)
        val relockPx = FloatArray(capacity * 2)

        @Volatile var memBgCount: Int = 0
        @Volatile var memObjCount: Int = 0
        @Volatile var activeCount: Int = 0
        @Volatile var relockCount: Int = 0
        @Volatile var totalMapPts: Int = 0
        @Volatile var frozenMapPts: Int = 0
        @Volatile var roiMapPts: Int = 0
        @Volatile var loopAnchors: Int = 0
        @Volatile var loopClosures: Int = 0
        @Volatile var lgMatches: Int = 0
        @Volatile var preScanActive: Boolean = false
        @Volatile var baLocked: Boolean = false
        @Volatile var vioInitialized: Boolean = false
    }

    private var slots: Array<FrameSnapshot>? = null
    private var worldCache: FloatArray? = null
    private var worldCount: Int = 0
    private var fetchCounter: Int = 0
    private var writeSlotIdx: Int = 0
    // Generation-stamped screen occupancy grid for O(1) zero-fill dedup of dense memorized points.
    private var occObjGrid: IntArray? = null
    private var occBgGrid: IntArray? = null
    private var occGen: Int = 0

    @Volatile var latest: FrameSnapshot? = null
        private set

    private var cachedAnchors: FloatArray = FloatArray(0)
    private var lastBaLocked: Boolean = false

    fun clear() {
        worldCount = 0
        fetchCounter = 0
        cachedAnchors = FloatArray(0)
        lastBaLocked = false
        latest = null
    }

    /**
     * Refreshes active live landmarks at ~30 Hz (every 2nd preview frame) and saved loop-anchor
     * map points at ~10 Hz (every 6th preview frame), projecting all visible landmarks onto the
     * current Wide frame at full 60 Hz using live `K(D)` + Brown-Conrady distortion.
     */
    fun updateFromVio(
        vio: VioRunner?,
        poseWorldToCam: RigidPose?,
        wideCam: StereoLaserTriangulator.CameraModel,
        roiActive: Boolean,
        preScanActive: Boolean,
    ) {
        val snapSlots = slots ?: arrayOf(FrameSnapshot(MAX_POINTS), FrameSnapshot(MAX_POINTS)).also { slots = it }
        val wBuf = worldCache ?: FloatArray(MAX_POINTS * 4).also { worldCache = it }

        if (vio == null || !vio.initialized || poseWorldToCam == null) {
            worldCount = 0
            fetchCounter = 0
            cachedAnchors = FloatArray(0)
            lastBaLocked = false
            val dst = snapSlots[writeSlotIdx]
            dst.memBgCount = 0
            dst.memObjCount = 0
            dst.activeCount = 0
            dst.relockCount = 0
            dst.totalMapPts = 0
            dst.frozenMapPts = 0
            dst.roiMapPts = 0
            dst.loopAnchors = 0
            dst.loopClosures = 0
            dst.lgMatches = 0
            dst.preScanActive = preScanActive
            dst.baLocked = false
            dst.vioInitialized = false
            latest = dst
            writeSlotIdx = 1 - writeSlotIdx
            return
        }

        val curBaLocked = vio.localMapBaLocked
        val baLockChanged = curBaLocked != lastBaLocked
        lastBaLocked = curBaLocked

        val tick = fetchCounter++
        if (worldCount == 0 || baLockChanged || (tick % 2) == 0) {
            var n = 0
            val active = vio.getLiveLandmarks(300).let {
                if (it.isNotEmpty() || hasNativeProjector) it else vio.getWorldLandmarks(256)
            }
            val aPts = (active.size / 3).coerceAtMost(MAX_POINTS)
            for (i in 0 until aPts) {
                wBuf[n * 4 + 0] = active[i * 3 + 0]
                wBuf[n * 4 + 1] = active[i * 3 + 1]
                wBuf[n * 4 + 2] = active[i * 3 + 2]
                wBuf[n * 4 + 3] = 0f
                n++
            }
            if (cachedAnchors.isEmpty() || baLockChanged || (tick % 6) == 0) {
                cachedAnchors = vio.getLoopAnchorPointsWorld((MAX_POINTS - n).coerceAtLeast(0))
            }
            val anchors = cachedAnchors
            val kPts = (anchors.size / 3).coerceAtMost(MAX_POINTS - n)
            for (i in 0 until kPts) {
                wBuf[n * 4 + 0] = anchors[i * 3 + 0]
                wBuf[n * 4 + 1] = anchors[i * 3 + 1]
                wBuf[n * 4 + 2] = anchors[i * 3 + 2]
                wBuf[n * 4 + 3] = FLAG_FROZEN.toFloat()
                n++
            }
            worldCount = n
        }

        val dst = snapSlots[writeSlotIdx]
        projectIntoSlot(
            worldXyzw = wBuf,
            count = worldCount,
            poseWorldToCam = poseWorldToCam,
            cam = wideCam,
            roiActive = roiActive,
            dst = dst,
        )
        dst.totalMapPts = worldCount
        dst.frozenMapPts = dst.memBgCount + dst.memObjCount
        dst.loopAnchors = vio.loopAnchorCount
        dst.loopClosures = vio.loopClosureCount
        dst.lgMatches = vio.lastLgMatches
        dst.preScanActive = preScanActive
        dst.baLocked = curBaLocked
        dst.vioInitialized = true
        latest = dst
        writeSlotIdx = 1 - writeSlotIdx
    }

    /** Pure, zero-allocation 3D-to-2D Brown-Conrady projector + flag bucketer (unit-tested on JVM). */
    fun projectIntoSlot(
        worldXyzw: FloatArray,
        count: Int,
        poseWorldToCam: RigidPose,
        cam: StereoLaserTriangulator.CameraModel,
        roiActive: Boolean,
        dst: FrameSnapshot,
    ) {
        if (hasNativeProjector) {
            val counts5 = IntArray(5)
            val ok = runCatching {
                NativeLib.nativeProjectVioMemoryBuckets(
                    worldXyzw = worldXyzw,
                    count = count,
                    poseR9 = poseWorldToCam.r,
                    poseT3 = poseWorldToCam.t,
                    fx = cam.fx, fy = cam.fy, cx = cam.cx, cy = cam.cy,
                    dist5 = cam.dist,
                    frameW = cam.width, frameH = cam.height,
                    roiActive = roiActive,
                    sensorRotDeg = 0,
                    viewScale = 1f,
                    viewOffsetX = 0f,
                    viewOffsetY = 0f,
                    outMemBgPx = dst.memBgPx,
                    outMemObjPx = dst.memObjPx,
                    outActivePx = dst.activePx,
                    outRelockPx = dst.relockPx,
                    outCounts5 = counts5,
                )
            }.getOrDefault(false)
            if (ok) {
                dst.memBgCount = counts5[0]
                dst.memObjCount = counts5[1]
                dst.activeCount = counts5[2]
                dst.relockCount = counts5[3]
                dst.roiMapPts = counts5[4]
                return
            }
        }
        val r = poseWorldToCam.r
        val r00 = r[0].toFloat(); val r01 = r[1].toFloat(); val r02 = r[2].toFloat()
        val r10 = r[3].toFloat(); val r11 = r[4].toFloat(); val r12 = r[5].toFloat()
        val r20 = r[6].toFloat(); val r21 = r[7].toFloat(); val r22 = r[8].toFloat()
        val tx = poseWorldToCam.t[0].toFloat()
        val ty = poseWorldToCam.t[1].toFloat()
        val tz = poseWorldToCam.t[2].toFloat()

        val fx = cam.fx.toFloat()
        val fy = cam.fy.toFloat()
        val cx = cam.cx.toFloat()
        val cy = cam.cy.toFloat()
        val wMax = cam.width.toFloat() - 1f
        val hMax = cam.height.toFloat() - 1f
        val dist = cam.dist
        val hasDist = dist != null && dist.size >= 4 &&
            (dist[0] != 0.0 || dist[1] != 0.0 || dist[2] != 0.0 || dist[3] != 0.0)
        val k1 = if (hasDist) dist!![0].toFloat() else 0f
        val k2 = if (hasDist) dist!![1].toFloat() else 0f
        val p1 = if (hasDist) dist!![2].toFloat() else 0f
        val p2 = if (hasDist) dist!![3].toFloat() else 0f
        val k3 = if (hasDist && dist!!.size >= 5) dist[4].toFloat() else 0f

        val minDepthF = MIN_DEPTH_M.toFloat()
        val maxDepthF = MAX_DEPTH_M.toFloat()
        val n = count.coerceAtMost(worldXyzw.size / 4)
        val useThin = n > DENSE_THIN_THRESHOLD && cam.width > 0 && cam.height > 0
        var objGrid: IntArray? = null
        var bgGrid: IntArray? = null
        var gen = 0
        var cellScaleX = 0f
        var cellScaleY = 0f
        if (useThin) {
            objGrid = occObjGrid ?: IntArray(OCC_GRID_LEN).also { occObjGrid = it }
            bgGrid = occBgGrid ?: IntArray(OCC_GRID_LEN).also { occBgGrid = it }
            gen = ++occGen
            if (gen == 0) {
                java.util.Arrays.fill(objGrid, 0)
                java.util.Arrays.fill(bgGrid, 0)
                gen = ++occGen
            }
            cellScaleX = OCC_GRID_W.toFloat() / cam.width.toFloat()
            cellScaleY = OCC_GRID_H.toFloat() / cam.height.toFloat()
        }

        var bgN = 0
        var objN = 0
        var actN = 0
        var relN = 0
        var roiTot = 0
        val cap = dst.memObjPx.size / 2
        val relArr = dst.relockPx
        val actArr = dst.activePx
        val objArr = dst.memObjPx
        val bgArr = dst.memBgPx

        for (i in 0 until n) {
            val base = i * 4
            val wx = worldXyzw[base]
            val wy = worldXyzw[base + 1]
            val wz = worldXyzw[base + 2]
            val flags = worldXyzw[base + 3].toInt()
            val inRoi = (flags and FLAG_IN_ROI) != 0
            if (inRoi) roiTot++

            val zc = r20 * wx + r21 * wy + r22 * wz + tz
            if (zc < minDepthF || zc > maxDepthF) continue
            val xc = r00 * wx + r01 * wy + r02 * wz + tx
            val yc = r10 * wx + r11 * wy + r12 * wz + ty
            val invZ = 1f / zc
            val xn = xc * invZ
            val yn = yc * invZ
            val r2 = xn * xn + yn * yn
            if (r2 > 3.5f) continue

            val xd: Float
            val yd: Float
            if (hasDist) {
                val r4 = r2 * r2
                val rad = 1f + r2 * (k1 + r2 * k2 + r4 * k3)
                xd = xn * rad + 2f * p1 * xn * yn + p2 * (r2 + 2f * xn * xn)
                yd = yn * rad + p1 * (r2 + 2f * yn * yn) + 2f * p2 * xn * yn
            } else {
                xd = xn
                yd = yn
            }
            val uf = fx * xd + cx
            val vf = fy * yd + cy
            if (uf < 0f || uf > wMax || vf < 0f || vf > hMax) continue

            val relocked = (flags and FLAG_RELOCKED) != 0
            val frozen = (flags and FLAG_FROZEN) != 0
            when {
                relocked -> if (relN < cap) {
                    relArr[relN * 2] = uf
                    relArr[relN * 2 + 1] = vf
                    relN++
                }
                !frozen -> if (actN < cap) {
                    actArr[actN * 2] = uf
                    actArr[actN * 2 + 1] = vf
                    actN++
                }
                !roiActive || inRoi -> if (objN < cap) {
                    if (useThin) {
                        val gx = (uf * cellScaleX).toInt().coerceIn(0, OCC_GRID_W - 1)
                        val gy = (vf * cellScaleY).toInt().coerceIn(0, OCC_GRID_H - 1)
                        val cell = gy * OCC_GRID_W + gx
                        if (objGrid!![cell] == gen) continue
                        objGrid[cell] = gen
                    }
                    objArr[objN * 2] = uf
                    objArr[objN * 2 + 1] = vf
                    objN++
                }
                else -> if (bgN < cap) {
                    if (useThin) {
                        val gx = (uf * cellScaleX).toInt().coerceIn(0, OCC_GRID_W - 1)
                        val gy = (vf * cellScaleY).toInt().coerceIn(0, OCC_GRID_H - 1)
                        val cell = gy * OCC_GRID_W + gx
                        if (bgGrid!![cell] == gen) continue
                        bgGrid[cell] = gen
                    }
                    bgArr[bgN * 2] = uf
                    bgArr[bgN * 2 + 1] = vf
                    bgN++
                }
            }
        }
        dst.memBgCount = bgN
        dst.memObjCount = objN
        dst.activeCount = actN
        dst.relockCount = relN
        dst.roiMapPts = roiTot
    }
}
