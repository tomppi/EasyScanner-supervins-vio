package com.rawmechatronics.easyscanner

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Coordinates live half-res (`160x120`, ~77 ms / 13 FPS on Hexagon HTP NPU) CREStereo metric depth
 * across EasyScanner's main scanning pipeline:
 *
 *  1. **Foreground cluster segmentation**: finds the nearest dense object depth cluster `[zNearM, zFarM]`
 *     ignoring background walls/tables and isolated noise specks, and produces a hole-filled `320x240`
 *     binary foreground mask.
 *  2. **Harmonic-mean metric autofocus**: computes optimal lens focus diopters
 *     `D_opt = 0.5 * (1/zNear + 1/zFar)` (from CREStereo in normal light or nearest-cluster stereo laser
 *     in dark laser exposure) with hysteresis deadband.
 *  3. **3D world-space object volume (`ObjectVolume3D`)**: back-projects foreground pixels through the
 *     active VIO pose to auto-fit and lock a 3D world AABB around the scanned object so dark-exposure
 *     laser sweeps remain gated to the object even when CREStereo cannot see dark room texture.
 *  4. **Laser foreground + specular-ghost gating**: filters `LASER_CAM` points in-place so only laser
 *     stripes landing on the foreground object (and agreeing with local stereo surface depth) are kept.
 *  5. **Instant Splat foreground masks (`masks/<name>.png`) & metric `stereo_init.ply` point cloud**.
 */
class StereoDepthEngine {

    companion object {
        private const val TAG = "StereoDepthEngine"
        const val W = CreStereoRunner.WIDTH
        const val H = CreStereoRunner.HEIGHT
        const val PIXELS = W * H

        // Depth histogram for nearest dense foreground cluster detection (0.08m .. 2.50m, 2 cm bins).
        private const val HIST_MIN_M = 0.08f
        private const val HIST_MAX_M = 2.50f
        private const val HIST_BIN_M = 0.02f
        private const val HIST_BINS = 122

        /**
         * Segments the nearest dense foreground object cluster from a `320x240` metric depth map.
         * Returns null when too few valid depth pixels exist (e.g. dark laser exposure).
         */
        fun segmentForeground(
            depthMeters: FloatArray,
            w: Int = W,
            h: Int = H,
            frontPadM: Float = 0.06f,
            backPadM: Float = 0.16f,
        ): ForegroundResult? {
            val n = w * h
            if (depthMeters.size < n) return null

            val hist = FloatArray(HIST_BINS)
            var totalWeight = 0f
            var validCenter = 0

            // Weight pixels inside the central 70% ROI higher so the framed object dominates over corners.
            val x0 = (w * 0.12f).toInt()
            val x1 = (w * 0.88f).toInt()
            val y0 = (h * 0.12f).toInt()
            val y1 = (h * 0.88f).toInt()
            val cx = w * 0.5f
            val cy = h * 0.5f
            val invRx = 1f / max(1f, w * 0.5f)
            val invRy = 1f / max(1f, h * 0.5f)

            for (y in y0 until y1) {
                val dy = (y - cy) * invRy
                val row = y * w
                for (x in x0 until x1) {
                    val z = depthMeters[row + x]
                    if (!z.isFinite() || z < HIST_MIN_M || z > HIST_MAX_M) continue
                    val bin = ((z - HIST_MIN_M) / HIST_BIN_M).toInt().coerceIn(0, HIST_BINS - 1)
                    val dx = (x - cx) * invRx
                    val weight = 1.0f / (1.0f + 1.5f * (dx * dx + dy * dy))
                    hist[bin] += weight
                    totalWeight += weight
                    validCenter++
                }
            }
            if (validCenter < n / 25 || totalWeight <= 0f) return null

            // Smooth histogram with a [0.25, 0.5, 0.25] kernel to prevent narrow bin splits.
            val smooth = FloatArray(HIST_BINS)
            for (i in 0 until HIST_BINS) {
                val prev = if (i > 0) hist[i - 1] else hist[i]
                val next = if (i + 1 < HIST_BINS) hist[i + 1] else hist[i]
                smooth[i] = 0.25f * prev + 0.5f * hist[i] + 0.25f * next
            }

            // Pick the NEAREST dense peak (>= 3% of total weighted samples, or fallback to global max).
            val minPeakWeight = totalWeight * 0.03f
            var peakBin = -1
            var maxVal = -1f
            var maxBin = 0
            for (i in 0 until HIST_BINS) {
                if (smooth[i] > maxVal) {
                    maxVal = smooth[i]
                    maxBin = i
                }
                if (peakBin < 0 && smooth[i] >= minPeakWeight) {
                    val leftOk = i == 0 || smooth[i] >= smooth[i - 1]
                    val rightOk = i == HIST_BINS - 1 || smooth[i] >= smooth[i + 1]
                    if (leftOk && rightOk) {
                        peakBin = i
                    }
                }
            }
            if (peakBin < 0) peakBin = maxBin

            val peakZ = HIST_MIN_M + (peakBin + 0.5f) * HIST_BIN_M

            // Walk down both sides of the foreground peak until valley (< 20% of peak height) or pad limit.
            val valleyThresh = smooth[peakBin] * 0.20f
            var loBin = peakBin
            while (loBin > 0 && smooth[loBin - 1] >= valleyThresh &&
                (peakZ - (HIST_MIN_M + loBin * HIST_BIN_M)) < frontPadM
            ) {
                loBin--
            }
            var hiBin = peakBin
            while (hiBin + 1 < HIST_BINS && smooth[hiBin + 1] >= valleyThresh &&
                ((HIST_MIN_M + (hiBin + 1) * HIST_BIN_M) - peakZ) < backPadM
            ) {
                hiBin++
            }

            val zNear = (HIST_MIN_M + loBin * HIST_BIN_M - 0.03f).coerceAtLeast(HIST_MIN_M)
            val zFar = (HIST_MIN_M + (hiBin + 1) * HIST_BIN_M + 0.04f).coerceAtMost(HIST_MAX_M)

            // Raw foreground mask + 1-pass 3x3 morphological closing (dilate then erode) to fill holes.
            val raw = BooleanArray(n)
            var fgSum = 0.0
            var fgCount = 0
            var minX = w
            var maxX = -1
            var minY = h
            var maxY = -1
            for (y in 0 until h) {
                val row = y * w
                for (x in 0 until w) {
                    val z = depthMeters[row + x]
                    if (z.isFinite() && z in zNear..zFar) {
                        raw[row + x] = true
                    }
                }
            }
            val dil = BooleanArray(n)
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val hit = raw[row + x] || raw[row + x - 1] || raw[row + x + 1] ||
                        raw[row - w + x] || raw[row + w + x]
                    dil[row + x] = hit
                }
            }
            val closed = BooleanArray(n)
            for (y in 1 until h - 1) {
                val row = y * w
                for (x in 1 until w - 1) {
                    val keep = dil[row + x] && dil[row + x - 1] && dil[row + x + 1] &&
                        dil[row - w + x] && dil[row + w + x]
                    if (keep) {
                        closed[row + x] = true
                        val z = depthMeters[row + x]
                        if (z.isFinite() && z in zNear..zFar) {
                            fgSum += z
                            fgCount++
                        }
                        if (x < minX) minX = x
                        if (x > maxX) maxX = x
                        if (y < minY) minY = y
                        if (y > maxY) maxY = y
                    }
                }
            }
            if (fgCount < n / 40) return null

            val zMean = (fgSum / fgCount).toFloat()
            val optDiopters = harmonicFocusDiopters(zNear, zFar)
            val fgPct = 100.0 * fgCount / n.toDouble()
            return ForegroundResult(
                zNearM = zNear,
                zFarM = zFar,
                zPeakM = peakZ,
                zMeanM = zMean,
                optimalDiopters = optDiopters,
                fgFractionPct = fgPct,
                mask = closed,
                bboxMinX = minX,
                bboxMaxX = maxX,
                bboxMinY = minY,
                bboxMaxY = maxY,
            )
        }

        /**
         * Harmonic-mean optimal focus diopters: DoF is symmetric in diopters (1/Z),
         * so `0.5 * (1/zNear + 1/zFar)` keeps both the front and back of the object sharp.
         */
        fun harmonicFocusDiopters(zNearM: Float, zFarM: Float, maxDiopters: Float = 10f): Float {
            val zn = zNearM.coerceAtLeast(0.08f)
            val zf = max(zn, zFarM)
            return (0.5f * (1f / zn + 1f / zf)).coerceIn(0.15f, maxDiopters)
        }

        /**
         * Computes nearest-cluster harmonic-mean focus diopters directly from camera-frame
         * `LASER_CAM` 3D points (millimetres) — works in pitch-black `1/500s` laser exposure!
         */
        fun focusDioptersFromLaserCamMm(
            laserCamMm: FloatArray,
            pointCount: Int,
            maxDiopters: Float = 10f,
        ): Pair<Float, Float>? {
            if (pointCount < 6 || laserCamMm.size < pointCount * 3) return null
            val zs = FloatArray(pointCount)
            var n = 0
            for (i in 0 until pointCount) {
                val zM = laserCamMm[i * 3 + 2] * 0.001f
                if (zM.isFinite() && zM in 0.08f..2.50f) {
                    zs[n++] = zM
                }
            }
            if (n < 6) return null
            zs.sort(0, n)
            // Find the nearest dense foreground cluster so a 23 cm box always beats a 63 cm back wall.
            val start = if (n >= 16) max(2, n / 20) else 0
            val minCluster = max(4, (n * 12) / 100)
            var clusterStart = start
            var clusterEnd = n
            var found = false
            var j = start
            for (i in start until n) {
                val z0 = zs[i]
                val limit = z0 + max(0.06f, z0 * 0.22f)
                if (j < i) j = i
                while (j < n && zs[j] <= limit) j++
                if (j - i >= minCluster) {
                    clusterStart = i
                    clusterEnd = j
                    found = true
                    break
                }
            }
            val zNear: Float
            val zFar: Float
            val zMed: Float
            if (found) {
                val len = clusterEnd - clusterStart
                zNear = zs[clusterStart + (len * 15) / 100]
                zFar = zs[clusterStart + (len * 85) / 100].coerceAtMost(zNear + 0.18f)
                zMed = zs[clusterStart + len / 2]
            } else {
                zNear = zs[(n * 15) / 100]
                zFar = zs[(n * 45) / 100].coerceAtMost(zNear + 0.18f)
                zMed = zs[(n * 25) / 100]
            }
            return harmonicFocusDiopters(zNear, zFar, maxDiopters) to zMed
        }

        /**
         * Projects Wide camera-frame `LASER_CAM` points (mm) into either:
         *  - the live CREStereo foreground mask + depth consistency band (normal/moderate light), and/or
         *  - a locked 3D world-space [ObjectVolume3D] (dark laser exposure with VIO pose).
         * Compacts kept points in-place inside `out.data` and returns `(kept, total)`.
         */
        fun filterLaserPoints(
            pointsCamMm: FloatArray,
            pointCount: Int,
            wideFx: Double,
            wideFy: Double,
            wideCx: Double,
            wideCy: Double,
            wideW: Int,
            wideH: Int,
            liveFrame: DepthSnapshot?,
            lockedVolume: ObjectVolume3D?,
            worldFromCamPose: RigidPose?,
            maxStereoDeltaM: Float = 0.08f,
        ): FilterStats {
            if (pointCount <= 0 || pointsCamMm.size < pointCount * 3) {
                return FilterStats(0, 0, 0, 0)
            }
            val useLiveMask = liveFrame != null && wideFx > 10.0 && wideFy > 10.0 && wideW > 0 && wideH > 0
            val useVol = lockedVolume != null && worldFromCamPose != null
            if (!useLiveMask && !useVol) {
                return FilterStats(pointCount, pointCount, 0, 0)
            }

            var kept = 0
            var rejMask = 0
            var rejGhost = 0
            val fg = liveFrame?.foreground
            val depthMap = liveFrame?.output?.depthMeters
            val sx = W.toDouble() / max(1, wideW)
            val sy = H.toDouble() / max(1, wideH)

            for (i in 0 until pointCount) {
                val xMm = pointsCamMm[i * 3]
                val yMm = pointsCamMm[i * 3 + 1]
                val zMm = pointsCamMm[i * 3 + 2]
                val xM = xMm * 0.001f
                val yM = yMm * 0.001f
                val zM = zMm * 0.001f
                if (!zM.isFinite() || zM <= 0.05f) {
                    rejMask++
                    continue
                }

                var ok = true
                if (useVol && lockedVolume != null && worldFromCamPose != null) {
                    val wp = worldFromCamPose.cameraToWorld(xM.toDouble(), yM.toDouble(), zM.toDouble())
                    if (!lockedVolume.contains(wp[0].toFloat(), wp[1].toFloat(), wp[2].toFloat())) {
                        ok = false
                        rejMask++
                    }
                }
                if (ok && useLiveMask && fg != null && depthMap != null) {
                    val rInfo = liveFrame.rectInfo
                    val u: Int
                    val v: Int
                    val zCompare: Float
                    if (rInfo.fRectPx > 50.0) {
                        // Exact projection from Wide camera frame into Rectified-Left 320x240 frame.
                        val pr = rInfo.wideToRectL(xM.toDouble(), yM.toDouble(), zM.toDouble())
                        val zr = pr[2]
                        if (zr <= 0.05) {
                            ok = false
                            rejMask++
                            continue
                        }
                        u = (rInfo.fRectPx * (pr[0] / zr) + W * 0.5).roundToInt().coerceIn(0, W - 1)
                        v = (rInfo.fRectPx * (pr[1] / zr) + H * 0.5).roundToInt().coerceIn(0, H - 1)
                        zCompare = zr.toFloat()
                    } else {
                        val uW = wideFx * (xM / zM) + wideCx
                        val vW = wideFy * (yM / zM) + wideCy
                        u = (uW * sx).roundToInt().coerceIn(0, W - 1)
                        v = (vW * sy).roundToInt().coerceIn(0, H - 1)
                        zCompare = zM
                    }
                    val idx = v * W + u
                    // Check a 3x3 neighborhood to tolerate slight epipolar offset near object silhouettes.
                    var inFg = fg.mask[idx]
                    if (!inFg) {
                        outer@ for (dy in -1..1) {
                            val yy = (v + dy).coerceIn(0, H - 1)
                            for (dx in -1..1) {
                                val xx = (u + dx).coerceIn(0, W - 1)
                                if (fg.mask[yy * W + xx]) {
                                    inFg = true
                                    break@outer
                                }
                            }
                        }
                    }
                    if (!inFg && (zCompare < fg.zNearM - 0.04f || zCompare > fg.zFarM + 0.04f)) {
                        ok = false
                        rejMask++
                    } else {
                        // Reject specular/double-bounce ghosts whose depth disagrees strongly with stereo surface.
                        val zStereo = depthMap[idx]
                        if (zStereo.isFinite() && zStereo > 0.08f && abs(zCompare - zStereo) > maxStereoDeltaM) {
                            ok = false
                            rejGhost++
                        }
                    }
                }

                if (ok) {
                    if (kept != i) {
                        pointsCamMm[kept * 3] = xMm
                        pointsCamMm[kept * 3 + 1] = yMm
                        pointsCamMm[kept * 3 + 2] = zMm
                    }
                    kept++
                }
            }
            return FilterStats(kept, pointCount, rejMask, rejGhost)
        }
    }

    data class ForegroundResult(
        val zNearM: Float,
        val zFarM: Float,
        val zPeakM: Float,
        val zMeanM: Float,
        val optimalDiopters: Float,
        val fgFractionPct: Double,
        val mask: BooleanArray,
        val bboxMinX: Int,
        val bboxMaxX: Int,
        val bboxMinY: Int,
        val bboxMaxY: Int,
    )

    data class ObjectVolume3D(
        val minX: Float,
        val maxX: Float,
        val minY: Float,
        val maxY: Float,
        val minZ: Float,
        val maxZ: Float,
        val centerZCamM: Float,
    ) {
        fun contains(wx: Float, wy: Float, wz: Float, padM: Float = 0.03f): Boolean =
            wx >= minX - padM && wx <= maxX + padM &&
                wy >= minY - padM && wy <= maxY + padM &&
                wz >= minZ - padM && wz <= maxZ + padM

        val sizeSummary: String
            get() = "%.0f×%.0f×%.0f cm".format(
                Locale.US,
                (maxX - minX) * 100f,
                (maxY - minY) * 100f,
                (maxZ - minZ) * 100f,
            )
    }

    data class DepthSnapshot(
        val timestampNs: Long,
        val capturedAtMs: Long,
        val output: CreStereoRunner.FrameOutput,
        val rectInfo: CreStereoRunner.RectifyInfo,
        val foreground: ForegroundResult?,
        val poseAtFrame: RigidPose?,
    )

    data class FilterStats(
        val kept: Int,
        val total: Int,
        val rejectedMask: Int,
        val rejectedGhost: Int,
    )

    private val exec = Executors.newSingleThreadExecutor { r -> Thread(r, "easyscan-crestereo") }
    private val busy = AtomicBoolean(false)
    private val initializing = AtomicBoolean(false)
    @Volatile var ready: Boolean = false
        private set
    @Volatile var enabled: Boolean = false
    @Volatile var status: String = "OFF"
        private set
    @Volatile var backend: String = "OFF"
        private set
    @Volatile var rectInfo: CreStereoRunner.RectifyInfo? = null
        private set
    @Volatile var latestSnapshot: DepthSnapshot? = null
        private set
    @Volatile var lockedVolume: ObjectVolume3D? = null
        private set
    @Volatile var lastFilterStats: FilterStats = FilterStats(0, 0, 0, 0)
    @Volatile var smoothedFocusDiopters: Float = Float.NaN
        private set
    @Volatile var onSnapshotReady: ((DepthSnapshot) -> Unit)? = null

    // Voxelized foreground metric point cloud accumulator for instant Splat initialization (`stereo_init.ply`).
    private val seedLock = Any()
    private val seedVoxels = HashMap<Long, FloatArray>(8192)
    private val seedVoxelM = 0.004f // 4 mm voxel grid keeps seed cloud crisp and < 60k points

    fun initAsync(
        ctx: Context,
        rig: StereoCameraRig,
        wideW: Int,
        wideH: Int,
        uwW: Int,
        uwH: Int,
        calibratedWide: IntrinsicsGuess?,
        wideCrop: CreStereoRunner.StreamCrop?,
        uwCrop: CreStereoRunner.StreamCrop?,
        onStateChanged: (String) -> Unit = {},
    ) {
        if (ready) {
            exec.execute {
                rectInfo = CreStereoRunner.configureRectify(
                    rig, wideW, wideH, uwW, uwH, calibratedWide, wideCrop, uwCrop,
                )
            }
            return
        }
        if (!initializing.compareAndSet(false, true)) return
        status = "Preparing CREStereo..."
        onStateChanged(status)
        val appCtx = ctx.applicationContext
        exec.execute {
            try {
                val modelFile = CreStereoRunner.ensureModel(appCtx) { msg ->
                    status = msg
                    onStateChanged(msg)
                }
                status = "Optimizing CREStereo 160p on NPU..."
                onStateChanged(status)
                val rc = CreStereoRunner.init(appCtx, modelFile)
                if (rc == 0) {
                    backend = CreStereoRunner.backendName()
                    rectInfo = CreStereoRunner.configureRectify(
                        rig, wideW, wideH, uwW, uwH, calibratedWide, wideCrop, uwCrop,
                    )
                    ready = rectInfo != null
                    status = if (ready) "READY [$backend]" else "Rectify ERR"
                } else {
                    ready = false
                    status = "Init ERR rc=$rc"
                }
            } catch (t: Throwable) {
                ready = false
                status = "ERR: ${t.message ?: t.javaClass.simpleName}"
                Log.w(TAG, "StereoDepthEngine init failed", t)
            } finally {
                initializing.set(false)
                onStateChanged(status)
            }
        }
    }

    fun reconfigureRectify(
        rig: StereoCameraRig,
        wideW: Int,
        wideH: Int,
        uwW: Int,
        uwH: Int,
        calibratedWide: IntrinsicsGuess?,
        wideCrop: CreStereoRunner.StreamCrop?,
        uwCrop: CreStereoRunner.StreamCrop?,
    ) {
        if (!ready) return
        exec.execute {
            rectInfo = CreStereoRunner.configureRectify(
                rig, wideW, wideH, uwW, uwH, calibratedWide, wideCrop, uwCrop,
            )
        }
    }

    /** Returns true while an inference job is currently running on the NPU worker thread. */
    fun isBusy(): Boolean = busy.get()

    /**
     * Dispatches a synchronized Wide + Ultrawide pair to CREStereo 160p asynchronously without
     * blocking the 30 Hz camera/laser thread.
     */
    fun submitPair(
        wideY: ByteArray, wideU: ByteArray, wideV: ByteArray,
        wideYStride: Int, wideUvStride: Int, wideUvPixStride: Int,
        wideTsNs: Long,
        uw: StereoLaserTriangulator.UwYuvFrame,
        poseAtFrame: RigidPose?,
        accumulateSeedCloud: Boolean,
    ) {
        if (!enabled || !ready) return
        val dtMs = abs(wideTsNs - uw.timestampNs) * 1e-6
        if (dtMs > 45.0) return
        if (!busy.compareAndSet(false, true)) return

        exec.execute {
            try {
                val out = CreStereoRunner.infer(
                    wideY, wideU, wideV, wideYStride, wideUvStride, wideUvPixStride,
                    uw.y, uw.u, uw.v, uw.yStride, uw.uvStride, uw.uvPixelStride,
                )
                val curInfo = rectInfo
                if (out != null && curInfo != null) {
                    val liveFRect = CreStereoRunner.currentFRectPx()
                    val info = if (liveFRect > 50.0 && abs(liveFRect - curInfo.fRectPx) > 0.5) {
                        curInfo.copy(fRectPx = liveFRect).also { rectInfo = it }
                    } else curInfo
                    val fg = segmentForeground(out.depthMeters)
                    val snap = DepthSnapshot(
                        timestampNs = wideTsNs,
                        capturedAtMs = System.currentTimeMillis(),
                        output = out,
                        rectInfo = info,
                        foreground = fg,
                        poseAtFrame = poseAtFrame,
                    )
                    latestSnapshot = snap
                    if (fg != null) {
                        val prev = smoothedFocusDiopters
                        smoothedFocusDiopters = if (!prev.isFinite()) {
                            fg.optimalDiopters
                        } else {
                            prev * 0.65f + fg.optimalDiopters * 0.35f
                        }
                        if (accumulateSeedCloud && poseAtFrame != null) {
                            accumulateForegroundSeedPoints(out, fg, info, poseAtFrame)
                        }
                    }
                    status = if (fg != null) {
                        String.format(
                            Locale.US, "[%s] %.0fms · obj %.0fcm (%.0f–%.0fcm)",
                            backend, out.inferMs, fg.zMeanM * 100f, fg.zNearM * 100f, fg.zFarM * 100f,
                        )
                    } else {
                        String.format(Locale.US, "[%s] %.0fms · no fg", backend, out.inferMs)
                    }
                    onSnapshotReady?.invoke(snap)
                }
            } catch (t: Throwable) {
                Log.w(TAG, "CREStereo submitPair failed", t)
            } finally {
                busy.set(false)
            }
        }
    }

    /**
     * Fits and locks a 3D world-space AABB around the current CREStereo foreground cluster using
     * the active VIO pose, so subsequent dark-exposure laser sweeps stay gated to the object.
     */
    fun lockForegroundVolumeFromLatest(pose: RigidPose?): ObjectVolume3D? {
        val snap = latestSnapshot ?: return null
        val fg = snap.foreground ?: return null
        val p = pose ?: snap.poseAtFrame ?: return null
        val info = snap.rectInfo
        val rectPose = info.rectLPoseFromWide(p)
        val depth = snap.output.depthMeters
        val f = info.fRectPx
        val cx = W * 0.5
        val cy = H * 0.5

        var minX = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY
        var count = 0

        for (y in fg.bboxMinY..fg.bboxMaxY step 3) {
            val row = y * W
            for (x in fg.bboxMinX..fg.bboxMaxX step 3) {
                val idx = row + x
                if (!fg.mask[idx]) continue
                val z = depth[idx]
                if (!z.isFinite() || z !in fg.zNearM..fg.zFarM) continue
                val xc = (x - cx) * z / f
                val yc = (y - cy) * z / f
                val wp = rectPose.cameraToWorld(xc, yc, z.toDouble())
                val wx = wp[0].toFloat()
                val wy = wp[1].toFloat()
                val wz = wp[2].toFloat()
                if (wx < minX) minX = wx
                if (wx > maxX) maxX = wx
                if (wy < minY) minY = wy
                if (wy > maxY) maxY = wy
                if (wz < minZ) minZ = wz
                if (wz > maxZ) maxZ = wz
                count++
            }
        }
        if (count < 20) return null
        val vol = ObjectVolume3D(minX, maxX, minY, maxY, minZ, maxZ, fg.zMeanM)
        lockedVolume = vol
        Log.i(TAG, "Locked stereo 3D object volume: ${vol.sizeSummary} @ %.1f cm ($count pts)".format(
            Locale.US, fg.zMeanM * 100f,
        ))
        return vol
    }

    fun clearLockedVolume() {
        lockedVolume = null
    }

    /** Returns the latest fresh snapshot if younger than [maxAgeMs]. */
    fun freshSnapshot(maxAgeMs: Long = 600L): DepthSnapshot? {
        val snap = latestSnapshot ?: return null
        return if (System.currentTimeMillis() - snap.capturedAtMs <= maxAgeMs) snap else null
    }

    /**
     * Writes an instant foreground mask PNG (`255 = keep`, `0 = ignore`) matching `splatproto`'s
     * `masks/<imageName>.png` convention from the latest CREStereo foreground segmentation.
     */
    fun writeForegroundMaskPng(outFile: File, maxAgeMs: Long = 1200L): Boolean {
        val snap = freshSnapshot(maxAgeMs) ?: return false
        val fg = snap.foreground ?: return false
        return runCatching {
            outFile.parentFile?.mkdirs()
            val pixels = IntArray(PIXELS)
            for (i in 0 until PIXELS) {
                pixels[i] = if (fg.mask[i]) Color.WHITE else Color.BLACK
            }
            val bmp = Bitmap.createBitmap(W, H, Bitmap.Config.ARGB_8888)
            bmp.setPixels(pixels, 0, W, 0, 0, W, H)
            FileOutputStream(outFile).use { fos ->
                bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
            }
            bmp.recycle()
            true
        }.getOrDefault(false)
    }

    fun resetSeedCloud() = synchronized(seedLock) {
        seedVoxels.clear()
    }

    fun seedCloudSize(): Int = synchronized(seedLock) { seedVoxels.size }

    private fun accumulateForegroundSeedPoints(
        out: CreStereoRunner.FrameOutput,
        fg: ForegroundResult,
        info: CreStereoRunner.RectifyInfo,
        pose: RigidPose,
    ) {
        val depth = out.depthMeters
        val rgb = out.rectLeftRgb
        val f = info.fRectPx
        val cx = W * 0.5
        val cy = H * 0.5
        val rectPose = info.rectLPoseFromWide(pose)
        val invV = 1.0f / seedVoxelM

        synchronized(seedLock) {
            if (seedVoxels.size > 60_000) return
            for (y in fg.bboxMinY..fg.bboxMaxY step 4) {
                val row = y * W
                for (x in fg.bboxMinX..fg.bboxMaxX step 4) {
                    val idx = row + x
                    if (!fg.mask[idx]) continue
                    val z = depth[idx]
                    if (!z.isFinite() || z !in fg.zNearM..fg.zFarM) continue
                    val xc = (x - cx) * z / f
                    val yc = (y - cy) * z / f
                    val wp = rectPose.cameraToWorld(xc, yc, z.toDouble())
                    val wx = wp[0].toFloat()
                    val wy = wp[1].toFloat()
                    val wz = wp[2].toFloat()
                    val vx = floor(wx * invV).toLong() and 0x1FFFFFL
                    val vy = floor(wy * invV).toLong() and 0x1FFFFFL
                    val vz = floor(wz * invV).toLong() and 0x1FFFFFL
                    val key = (vx shl 42) or (vy shl 21) or vz
                    val si = idx * 3
                    val cr = (rgb[si].toInt() and 0xff).toFloat()
                    val cg = (rgb[si + 1].toInt() and 0xff).toFloat()
                    val cb = (rgb[si + 2].toInt() and 0xff).toFloat()
                    val existing = seedVoxels[key]
                    if (existing == null) {
                        seedVoxels[key] = floatArrayOf(wx, wy, wz, cr, cg, cb, 1f)
                    } else {
                        val wOld = existing[6]
                        val wNew = wOld + 1f
                        existing[0] = (existing[0] * wOld + wx) / wNew
                        existing[1] = (existing[1] * wOld + wy) / wNew
                        existing[2] = (existing[2] * wOld + wz) / wNew
                        existing[3] = (existing[3] * wOld + cr) / wNew
                        existing[4] = (existing[4] * wOld + cg) / wNew
                        existing[5] = (existing[5] * wOld + cb) / wNew
                        existing[6] = wNew
                    }
                }
            }
        }
    }

    /** Writes the accumulated metric foreground stereo point cloud as binary-friendly ASCII PLY (`stereo_init.ply`). */
    fun exportSeedCloudPly(outFile: File): Int {
        val pts: List<FloatArray> = synchronized(seedLock) {
            seedVoxels.values.filter { it[6] >= 2f }.ifEmpty { seedVoxels.values.toList() }
        }
        if (pts.isEmpty()) return 0
        outFile.parentFile?.mkdirs()
        BufferedOutputStream(FileOutputStream(outFile)).use { bos ->
            val header = buildString {
                appendLine("ply")
                appendLine("format ascii 1.0")
                appendLine("comment EasyScanner CREStereo 160p foreground metric seed cloud (metres)")
                appendLine("element vertex ${pts.size}")
                appendLine("property float x")
                appendLine("property float y")
                appendLine("property float z")
                appendLine("property uchar red")
                appendLine("property uchar green")
                appendLine("property uchar blue")
                appendLine("end_header")
            }
            bos.write(header.toByteArray())
            val sb = StringBuilder(64)
            for (p in pts) {
                sb.setLength(0)
                sb.append(String.format(Locale.US, "%.5f %.5f %.5f ", p[0], p[1], p[2]))
                sb.append(p[3].roundToInt().coerceIn(0, 255)).append(' ')
                sb.append(p[4].roundToInt().coerceIn(0, 255)).append(' ')
                sb.append(p[5].roundToInt().coerceIn(0, 255)).append('\n')
                bos.write(sb.toString().toByteArray())
            }
        }
        Log.i(TAG, "Exported ${pts.size} stereo seed points -> ${outFile.name}")
        return pts.size
    }

    fun release() {
        enabled = false
        ready = false
        exec.execute { runCatching { CreStereoRunner.release() } }
        exec.shutdown()
    }
}
