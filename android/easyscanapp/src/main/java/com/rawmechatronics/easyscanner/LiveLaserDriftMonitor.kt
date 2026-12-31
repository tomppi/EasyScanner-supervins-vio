package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Lightweight, strictly read-only live laser-plane drift & cross-pass 3D consistency monitor
 * active during recording.
 *
 * Never mutates or unlocks `laser_plane.json` or `auto_laser_plane.json`. Designed for `< 0.3 ms`
 * per frame with bounded memory (~480 KB) and zero hot-path allocations:
 *
 * - **Signal A (Mono + Stereo — Cross-Pass 3D Agreement)**: Maintains a bounded 4 mm voxel spatial
 *   hash (up to [MAX_VOXELS] voxels inside the padded 3D Scan Box or within 1.0 m of scan
 *   centroid) storing each voxel's first-pass running mean 3D world point, viewing ray direction,
 *   local stripe tangent, and timestamp. When a later pass (`>= 0.5 s` later) observes the same or
 *   neighboring voxel from a genuinely different viewing angle (`dot(dir1, dir2) < 0.85`, > 32°),
 *   computes the exact local point-to-surface-plane residual in mm and appends it to a 256-sample
 *   rolling window.
 * - **Signal B (Stereo Rig Active)**: Consumes `StereoLaserTriangulator`'s 2 Hz read-only
 *   `planeDeltaMedianMm` / `planeDeltaMadMm` telemetry (for both Board and Auto planes) and tracks
 *   sustained `|delta| > 3.0 mm` streaks.
 *
 * Fires [Status.WARN] only after sustained evidence (debounced) and auto-clears if residuals
 * return to normal. Call [reset] on scan start/stop.
 */
class LiveLaserDriftMonitor {

    enum class Status { OK, WARN }

    enum class TriggerSource { NONE, CROSS_PASS, STEREO_PLANE, BOTH }

    data class Snapshot(
        val status: Status,
        val driftMm: Double,
        val crossPassMedianMm: Double,
        val crossPassSamples: Int,
        val stereoDeltaMm: Double,
        val stereoConsecutiveHits: Int,
        val source: TriggerSource,
        val voxelCount: Int,
    )

    private val lock = Any()
    internal val nativeHandle: Long = runCatching {
        if (NativeLib.hasSuperVins) NativeLib.nativeDriftMonitorCreate() else 0L
    }.getOrDefault(0L)
    private val nativeMetrics9 = DoubleArray(9)
    private val nativeBox7 = DoubleArray(7)

    private fun unpackNativeSnapshot(m: DoubleArray): Snapshot {
        val st = if (m[0] >= 0.5) Status.WARN else Status.OK
        val src = when (m[6].toInt()) {
            1 -> TriggerSource.CROSS_PASS
            2 -> TriggerSource.STEREO_PLANE
            3 -> TriggerSource.BOTH
            else -> TriggerSource.NONE
        }
        return Snapshot(
            status = st,
            driftMm = m[1],
            crossPassMedianMm = m[2],
            crossPassSamples = m[3].toInt(),
            stereoDeltaMm = m[4],
            stereoConsecutiveHits = m[5].toInt(),
            source = src,
            voxelCount = m[7].toInt(),
        )
    }

    // Open-addressing spatial hash & voxel storage for JVM/Kotlin fallback (lazy-allocated only when nativeHandle == 0L).
    private var hashEpoch = IntArray(0)
    private var hashKey = LongArray(0)
    private var hashVal = IntArray(0)
    private var epoch = 1

    // Bounded voxel storage (flat primitive arrays, zero per-voxel object overhead).
    private var voxX = FloatArray(0)
    private var voxY = FloatArray(0)
    private var voxZ = FloatArray(0)
    private var voxDirX = FloatArray(0)
    private var voxDirY = FloatArray(0)
    private var voxDirZ = FloatArray(0)
    private var voxTanX = FloatArray(0)
    private var voxTanY = FloatArray(0)
    private var voxTanZ = FloatArray(0)
    private var voxTsNs = LongArray(0)
    private var voxCount = ShortArray(0)
    private var voxelCount = 0

    // Boxless fallback spatial anchor (first-pass running centroid; points > 1 m away ignored).
    private var hasCentroid = false
    private var centroidFrames = 0
    private var centroidX = 0f
    private var centroidY = 0f
    private var centroidZ = 0f

    // Per-frame zero-allocation scratch buffers (lazy-allocated only when Kotlin fallback runs).
    private var frameWx = FloatArray(0)
    private var frameWy = FloatArray(0)
    private var frameWz = FloatArray(0)
    private var frameDx = FloatArray(0)
    private var frameDy = FloatArray(0)
    private var frameDz = FloatArray(0)
    private var frameTx = FloatArray(0)
    private var frameTy = FloatArray(0)
    private var frameTz = FloatArray(0)
    private var frameHasTan = BooleanArray(0)
    private var frameResMm = FloatArray(0)

    // Signal A: rolling 256-sample cross-pass residual ring buffer.
    private var crossPassRing = FloatArray(0)
    private var sortScratch = FloatArray(0)
    private var ringWriteIdx = 0
    private var ringCount = 0
    private var crossPassFrames = 0
    private var crossPassMedianMm = Double.NaN
    private var crossPassWarn = false

    // Signal B: debounced stereo-plane delta readout.
    private var stereoAbsRing = DoubleArray(0)
    private var stereoRingIdx = 0
    private var stereoRingCount = 0
    private var stereoWarnStreak = 0
    private var stereoOkStreak = 0
    private var stereoLastDeltaMm = Double.NaN
    private var stereoDisplayMm = Double.NaN
    private var stereoWarn = false

    private fun ensureKotlinFallbackAllocatedLocked() {
        if (hashEpoch.isEmpty()) {
            hashEpoch = IntArray(HASH_CAP)
            hashKey = LongArray(HASH_CAP)
            hashVal = IntArray(HASH_CAP)
            voxX = FloatArray(MAX_VOXELS)
            voxY = FloatArray(MAX_VOXELS)
            voxZ = FloatArray(MAX_VOXELS)
            voxDirX = FloatArray(MAX_VOXELS)
            voxDirY = FloatArray(MAX_VOXELS)
            voxDirZ = FloatArray(MAX_VOXELS)
            voxTanX = FloatArray(MAX_VOXELS)
            voxTanY = FloatArray(MAX_VOXELS)
            voxTanZ = FloatArray(MAX_VOXELS)
            voxTsNs = LongArray(MAX_VOXELS)
            voxCount = ShortArray(MAX_VOXELS)
            frameWx = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameWy = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameWz = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameDx = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameDy = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameDz = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameTx = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameTy = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameTz = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            frameHasTan = BooleanArray(MAX_QUERY_POINTS_PER_FRAME)
            frameResMm = FloatArray(MAX_QUERY_POINTS_PER_FRAME)
            crossPassRing = FloatArray(WINDOW_SIZE)
            sortScratch = FloatArray(WINDOW_SIZE)
        }
    }

    // Lock-free published snapshot for OverlayView.onDraw().
    @Volatile var latest: Snapshot = EMPTY_SNAPSHOT
        private set

    // Cached state to avoid allocating Snapshot objects on steady-state OK frames.
    private var lastPubStatus = Status.OK
    private var lastPubSource = TriggerSource.NONE
    private var lastPubDriftTenths = -1

    /** Resets all voxel history, rolling residual windows, and warning state in O(1) with zero GC. */
    fun reset() {
        if (nativeHandle != 0L) {
            synchronized(lock) {
                runCatching { NativeLib.nativeDriftMonitorReset(nativeHandle) }
                latest = EMPTY_SNAPSHOT
            }
            return
        }
        synchronized(lock) {
            if (epoch == Int.MAX_VALUE) {
                if (hashEpoch.isNotEmpty()) hashEpoch.fill(0)
                epoch = 1
            } else {
                epoch++
            }
            voxelCount = 0
            hasCentroid = false
            centroidFrames = 0
            centroidX = 0f; centroidY = 0f; centroidZ = 0f
            ringWriteIdx = 0
            ringCount = 0
            crossPassFrames = 0
            crossPassMedianMm = Double.NaN
            crossPassWarn = false
            stereoRingIdx = 0
            stereoRingCount = 0
            stereoWarnStreak = 0
            stereoOkStreak = 0
            stereoLastDeltaMm = Double.NaN
            stereoDisplayMm = Double.NaN
            stereoWarn = false
            lastPubStatus = Status.OK
            lastPubSource = TriggerSource.NONE
            lastPubDriftTenths = -1
            latest = EMPTY_SNAPSHOT
        }
    }

    /** Returns an exact current diagnostic snapshot (useful for telemetry and unit tests). */
    fun snapshot(): Snapshot = synchronized(lock) {
        if (nativeHandle != 0L) {
            val ok = runCatching { NativeLib.nativeDriftMonitorGetSnapshot(nativeHandle, nativeMetrics9) }.getOrDefault(false)
            if (ok) return@synchronized unpackNativeSnapshot(nativeMetrics9).also { latest = it }
        }
        buildSnapshotLocked()
    }

    /**
     * Convenience entry point for [FrameProcessor]: reads `LASER_CAM` directly out of [result]
     * without copying any arrays.
     */
    fun feedFrameResult(
        result: FrameResult,
        poseWorldToCam: RigidPose,
        timestampNs: Long,
        scanBox: TargetTracker3D.Anchor? = null,
    ) {
        var camOffset = -1
        var camCount = 0
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count >= MIN_POINTS_PER_FRAME && camOffset < 0) {
                camOffset = offset
                camCount = count
            }
        }
        if (camOffset >= 0 && camCount >= MIN_POINTS_PER_FRAME) {
            feedPointsCamMm(result.data, camOffset, camCount, poseWorldToCam, timestampNs, scanBox)
        }
    }

    /**
     * Fused single-JNI entry point for [FrameProcessor]: projects `LASER_CAM` to world metres
     * (when [wantWorldMeters]) and optionally feeds Signal A cross-pass drift (when [feedDrift])
     * in ONE `nativeProjectLaserWorldAndFeedDrift` crossing instead of two.
     *
     * Always allocates a fresh `FloatArray` for [wantWorldMeters] so the returned buffer can be
     * safely handed across threads into `FusionPreviewView.queue`.
     */
    fun projectLaserWorldAndOptionallyFeedDrift(
        result: FrameResult,
        poseWorldToCam: RigidPose,
        timestampNs: Long,
        scanBox: TargetTracker3D.Anchor?,
        feedDrift: Boolean,
        wantWorldMeters: Boolean,
        maxWorldPoints: Int = MAX_PREVIEW_WORLD_PTS,
    ): FloatArray? {
        var camOffset = -1
        var camCount = 0
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOffset < 0) {
                camOffset = offset
                camCount = count
            }
        }
        if (camOffset < 0 || camCount <= 0) return null
        val doFeed = feedDrift && camCount >= MIN_POINTS_PER_FRAME
        if (!doFeed && !wantWorldMeters) return null

        val outPtsCap = if (maxWorldPoints > 0) min(camCount, maxWorldPoints) else camCount
        val hasNative = runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
        if (hasNative) {
            val outBuf = if (wantWorldMeters) FloatArray(outPtsCap * 3) else null
            if (doFeed && nativeHandle != 0L) {
                synchronized(lock) {
                    val boxArr = if (scanBox != null) {
                        nativeBox7[0] = scanBox.wx
                        nativeBox7[1] = scanBox.wy
                        nativeBox7[2] = scanBox.wz
                        nativeBox7[3] = scanBox.halfX
                        nativeBox7[4] = scanBox.halfY
                        nativeBox7[5] = scanBox.halfZ
                        nativeBox7[6] = scanBox.yawRad
                        nativeBox7
                    } else null
                    val kept = runCatching {
                        NativeLib.nativeProjectLaserWorldAndFeedDrift(
                            handle = nativeHandle,
                            frameData = result.data,
                            frameLength = result.length,
                            camOffset = camOffset,
                            camCount = camCount,
                            clipMinMm = 0f,
                            clipMaxMm = 0f,
                            poseR9 = poseWorldToCam.r,
                            poseT3 = poseWorldToCam.t,
                            timestampNs = timestampNs,
                            scanBox7 = boxArr,
                            feedDrift = true,
                            outWorldMeters = outBuf,
                            outMetrics9 = nativeMetrics9,
                        )
                    }.getOrDefault(-1)
                    if (kept >= 0) {
                        latest = unpackNativeSnapshot(nativeMetrics9)
                        if (outBuf == null || kept <= 0) return null
                        return if (kept * 3 == outBuf.size) outBuf else outBuf.copyOf(kept * 3)
                    }
                }
            } else if (wantWorldMeters && outBuf != null) {
                val kept = runCatching {
                    NativeLib.nativeProjectLaserWorldAndFeedDrift(
                        handle = 0L,
                        frameData = result.data,
                        frameLength = result.length,
                        camOffset = camOffset,
                        camCount = camCount,
                        clipMinMm = 0f,
                        clipMaxMm = 0f,
                        poseR9 = poseWorldToCam.r,
                        poseT3 = poseWorldToCam.t,
                        timestampNs = 0L,
                        scanBox7 = null,
                        feedDrift = false,
                        outWorldMeters = outBuf,
                        outMetrics9 = null,
                    )
                }.getOrDefault(-1)
                if (kept >= 0) {
                    if (doFeed) {
                        feedPointsCamMm(result.data, camOffset, camCount, poseWorldToCam, timestampNs, scanBox)
                    }
                    if (kept <= 0) return null
                    return if (kept * 3 == outBuf.size) outBuf else outBuf.copyOf(kept * 3)
                }
            }
        }

        if (doFeed) {
            feedPointsCamMm(result.data, camOffset, camCount, poseWorldToCam, timestampNs, scanBox)
        }
        if (!wantWorldMeters) return null
        val r = poseWorldToCam.r
        val t = poseWorldToCam.t
        val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
        val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
        val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
        val tx = t[0]; val ty = t[1]; val tz = t[2]
        val stride = if (camCount > outPtsCap) (camCount + outPtsCap - 1) / outPtsCap else 1
        val pts = FloatArray(outPtsCap * 3)
        val data = result.data
        var w = 0
        var i = 0
        while (i < camCount && w + 3 <= pts.size) {
            val base = camOffset + i * 3
            val lx = data[base] * 0.001
            val ly = data[base + 1] * 0.001
            val lz = data[base + 2] * 0.001
            i += stride
            if (!lx.isFinite() || !ly.isFinite() || !lz.isFinite() || lz <= 0.04 || lz > 4.0) continue
            val dx = lx - tx
            val dy = ly - ty
            val dz = lz - tz
            pts[w++] = (r0 * dx + r3 * dy + r6 * dz).toFloat()
            pts[w++] = (r1 * dx + r4 * dy + r7 * dz).toFloat()
            pts[w++] = (r2 * dx + r5 * dy + r8 * dz).toFloat()
        }
        return if (w >= 3) (if (w == pts.size) pts else pts.copyOf(w)) else null
    }

    /**
     * Signal A (Mono + Stereo): ingests camera-frame laser points (`[x0, y0, z0, ...]` in **mm**,
     * ordered along the stripe) with the frame's world->camera [poseWorldToCam] (metres).
     */
    fun feedPointsCamMm(
        camPtsMm: FloatArray,
        offset: Int,
        pointCount: Int,
        poseWorldToCam: RigidPose,
        timestampNs: Long,
        scanBox: TargetTracker3D.Anchor? = null,
    ) {
        if (pointCount < MIN_POINTS_PER_FRAME || offset < 0 || offset + pointCount * 3 > camPtsMm.size) return
        if (nativeHandle != 0L) {
            synchronized(lock) {
                val boxArr = if (scanBox != null) {
                    nativeBox7[0] = scanBox.wx
                    nativeBox7[1] = scanBox.wy
                    nativeBox7[2] = scanBox.wz
                    nativeBox7[3] = scanBox.halfX
                    nativeBox7[4] = scanBox.halfY
                    nativeBox7[5] = scanBox.halfZ
                    nativeBox7[6] = scanBox.yawRad
                    nativeBox7
                } else null
                val ok = runCatching {
                    NativeLib.nativeProjectLaserWorldAndFeedDrift(
                        handle = nativeHandle,
                        frameData = camPtsMm,
                        frameLength = camPtsMm.size,
                        camOffset = offset,
                        camCount = pointCount,
                        clipMinMm = 0f,
                        clipMaxMm = 0f,
                        poseR9 = poseWorldToCam.r,
                        poseT3 = poseWorldToCam.t,
                        timestampNs = timestampNs,
                        scanBox7 = boxArr,
                        feedDrift = true,
                        outWorldMeters = null,
                        outMetrics9 = nativeMetrics9,
                    ) >= 0
                }.getOrDefault(false)
                if (ok) {
                    latest = unpackNativeSnapshot(nativeMetrics9)
                    return
                }
            }
        }
        val r = poseWorldToCam.r
        val t = poseWorldToCam.t
        val r0 = r[0]; val r1 = r[1]; val r2 = r[2]
        val r3 = r[3]; val r4 = r[4]; val r5 = r[5]
        val r6 = r[6]; val r7 = r[7]; val r8 = r[8]
        val tx = t[0]; val ty = t[1]; val tz = t[2]
        // Camera center in world space (metres): C_w = -R^T * t.
        val cx = -(r0 * tx + r3 * ty + r6 * tz)
        val cy = -(r1 * tx + r4 * ty + r7 * tz)
        val cz = -(r2 * tx + r5 * ty + r8 * tz)
        if (!cx.isFinite() || !cy.isFinite() || !cz.isFinite()) return

        // Precompute optional padded 3D Scan Box transform (zero allocs).
        val useBox = scanBox != null
        val boxWx = scanBox?.wx ?: 0.0
        val boxWy = scanBox?.wy ?: 0.0
        val boxWz = scanBox?.wz ?: 0.0
        val boxHx = (scanBox?.halfX ?: 0.0) + BOX_PAD_M
        val boxHy = (scanBox?.halfY ?: 0.0) + BOX_PAD_M
        val boxHz = (scanBox?.halfZ ?: 0.0) + BOX_PAD_M
        val boxYaw = scanBox?.yawRad ?: 0.0
        val boxCos = if (useBox && boxYaw != 0.0) cos(boxYaw) else 1.0
        val boxSin = if (useBox && boxYaw != 0.0) sin(boxYaw) else 0.0

        synchronized(lock) {
            ensureKotlinFallbackAllocatedLocked()
            // 1. Subsample up to MAX_QUERY_POINTS_PER_FRAME evenly spaced valid points along stripe.
            val stride = max(1, (pointCount + MAX_QUERY_POINTS_PER_FRAME - 1) / MAX_QUERY_POINTS_PER_FRAME)
            var m = 0
            var sumX = 0.0; var sumY = 0.0; var sumZ = 0.0
            var pi = 0
            while (pi < pointCount && m < MAX_QUERY_POINTS_PER_FRAME) {
                val base = offset + pi * 3
                pi += stride
                val lxMm = camPtsMm[base]
                val lyMm = camPtsMm[base + 1]
                val lzMm = camPtsMm[base + 2]
                if (!lxMm.isFinite() || !lyMm.isFinite() || !lzMm.isFinite() ||
                    lzMm < MIN_DEPTH_MM || lzMm > MAX_DEPTH_MM
                ) continue
                val dcx = lxMm * 0.001 - tx
                val dcy = lyMm * 0.001 - ty
                val dcz = lzMm * 0.001 - tz
                val wx = r0 * dcx + r3 * dcy + r6 * dcz
                val wy = r1 * dcx + r4 * dcy + r7 * dcz
                val wz = r2 * dcx + r5 * dcy + r8 * dcz
                if (!wx.isFinite() || !wy.isFinite() || !wz.isFinite()) continue

                if (useBox) {
                    val bdz = wz - boxWz
                    if (abs(bdz) > boxHz) continue
                    val bdx = wx - boxWx
                    val bdy = wy - boxWy
                    if (boxYaw == 0.0) {
                        if (abs(bdx) > boxHx || abs(bdy) > boxHy) continue
                    } else {
                        val lx = boxCos * bdx + boxSin * bdy
                        val ly = -boxSin * bdx + boxCos * bdy
                        if (abs(lx) > boxHx || abs(ly) > boxHy) continue
                    }
                } else if (hasCentroid) {
                    val cdx = wx.toFloat() - centroidX
                    val cdy = wy.toFloat() - centroidY
                    val cdz = wz.toFloat() - centroidZ
                    if (cdx * cdx + cdy * cdy + cdz * cdz > MAX_CENTROID_RADIUS_SQ_M) continue
                }

                val rvx = wx - cx
                val rvy = wy - cy
                val rvz = wz - cz
                val rLen = sqrt(rvx * rvx + rvy * rvy + rvz * rvz)
                if (rLen < 0.05) continue
                val invR = (1.0 / rLen).toFloat()

                frameWx[m] = wx.toFloat()
                frameWy[m] = wy.toFloat()
                frameWz[m] = wz.toFloat()
                frameDx[m] = (rvx * invR).toFloat()
                frameDy[m] = (rvy * invR).toFloat()
                frameDz[m] = (rvz * invR).toFloat()
                sumX += wx; sumY += wy; sumZ += wz
                m++
            }
            if (m < 3) return

            if (!useBox && centroidFrames < CENTROID_INIT_FRAMES) {
                val mx = (sumX / m).toFloat()
                val my = (sumY / m).toFloat()
                val mz = (sumZ / m).toFloat()
                if (!hasCentroid) {
                    centroidX = mx; centroidY = my; centroidZ = mz
                    hasCentroid = true
                } else {
                    val w = 1.0f / (centroidFrames + 1)
                    centroidX += (mx - centroidX) * w
                    centroidY += (my - centroidY) * w
                    centroidZ += (mz - centroidZ) * w
                }
                centroidFrames++
            }

            // 2. Compute unit local stripe tangent along continuous neighbors.
            for (k in 0 until m) {
                var ok = false
                var ttx = 0f; var tty = 0f; var ttz = 0f
                if (k > 0 && k + 1 < m) {
                    val dx = frameWx[k + 1] - frameWx[k - 1]
                    val dy = frameWy[k + 1] - frameWy[k - 1]
                    val dz = frameWz[k + 1] - frameWz[k - 1]
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 in MIN_TANGENT_SPAN_SQ_M..MAX_TANGENT_SPAN_SQ_M) {
                        val inv = 1f / sqrt(d2)
                        ttx = dx * inv; tty = dy * inv; ttz = dz * inv
                        ok = true
                    }
                }
                if (!ok && k + 1 < m) {
                    val dx = frameWx[k + 1] - frameWx[k]
                    val dy = frameWy[k + 1] - frameWy[k]
                    val dz = frameWz[k + 1] - frameWz[k]
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 in MIN_TANGENT_SPAN_SQ_M..MAX_TANGENT_SPAN_SQ_M) {
                        val inv = 1f / sqrt(d2)
                        ttx = dx * inv; tty = dy * inv; ttz = dz * inv
                        ok = true
                    }
                }
                if (!ok && k > 0) {
                    val dx = frameWx[k] - frameWx[k - 1]
                    val dy = frameWy[k] - frameWy[k - 1]
                    val dz = frameWz[k] - frameWz[k - 1]
                    val d2 = dx * dx + dy * dy + dz * dz
                    if (d2 in MIN_TANGENT_SPAN_SQ_M..MAX_TANGENT_SPAN_SQ_M) {
                        val inv = 1f / sqrt(d2)
                        ttx = dx * inv; tty = dy * inv; ttz = dz * inv
                        ok = true
                    }
                }
                frameHasTan[k] = ok
                frameTx[k] = ttx; frameTy[k] = tty; frameTz[k] = ttz
            }

            // 3. Query 3x3x3 neighborhood for cross-pass matches (> 32 deg angle diff & >= 0.5 s later).
            var frameResCount = 0
            for (k in 0 until m) {
                val px = frameWx[k]; val py = frameWy[k]; val pz = frameWz[k]
                val d2x = frameDx[k]; val d2y = frameDy[k]; val d2z = frameDz[k]
                val hasT2 = frameHasTan[k]
                val t2x = frameTx[k]; val t2y = frameTy[k]; val t2z = frameTz[k]

                val vx0 = floor(px * INV_VOXEL_SIZE_M).toInt()
                val vy0 = floor(py * INV_VOXEL_SIZE_M).toInt()
                val vz0 = floor(pz * INV_VOXEL_SIZE_M).toInt()

                var bestCrossIdx = -1
                var bestCrossD2 = MAX_CROSS_MATCH_DIST_SQ_M
                var bestSame2Idx = -1
                var bestSame2D2 = MAX_NORMAL_NEIGHBOR_DIST_SQ_M

                for (dz in -1..1) {
                    val vz = vz0 + dz
                    for (dy in -1..1) {
                        val vy = vy0 + dy
                        for (dx in -1..1) {
                            val idx = findVoxelLocked(vx0 + dx, vy, vz)
                            if (idx < 0) continue
                            val dot = voxDirX[idx] * d2x + voxDirY[idx] * d2y + voxDirZ[idx] * d2z
                            val dtNs = timestampNs - voxTsNs[idx]
                            if (dot < CROSS_PASS_MAX_DOT && dtNs >= CROSS_PASS_MIN_DT_NS) {
                                val ex = px - voxX[idx]
                                val ey = py - voxY[idx]
                                val ez = pz - voxZ[idx]
                                val d2 = ex * ex + ey * ey + ez * ez
                                if (d2 < bestCrossD2) {
                                    bestCrossD2 = d2
                                    bestCrossIdx = idx
                                }
                            } else if (hasT2 && dot >= SAME_PASS_MIN_DOT) {
                                val ex = voxX[idx] - px
                                val ey = voxY[idx] - py
                                val ez = voxZ[idx] - pz
                                val d2 = ex * ex + ey * ey + ez * ez
                                if (d2 > MIN_NORMAL_NEIGHBOR_DIST_SQ_M && d2 < bestSame2D2) {
                                    val cpx = t2y * ez - t2z * ey
                                    val cpy = t2z * ex - t2x * ez
                                    val cpz = t2x * ey - t2y * ex
                                    val cp2 = cpx * cpx + cpy * cpy + cpz * cpz
                                    if (cp2 >= MIN_SIN_CROSS_SQ * d2) {
                                        bestSame2D2 = d2
                                        bestSame2Idx = idx
                                    }
                                }
                            }
                        }
                    }
                }
                // Also probe the 6 cardinal ±2 neighbors (rounds the 4 mm voxel cube into an ~8 mm
                // radius sphere so 4–8 mm axis-aligned baseline shifts never fall between grid planes).
                for (c in 0 until 6) {
                    val idx = findVoxelLocked(
                        vx0 + CARDINAL2_DX[c],
                        vy0 + CARDINAL2_DY[c],
                        vz0 + CARDINAL2_DZ[c],
                    )
                    if (idx < 0) continue
                    val dot = voxDirX[idx] * d2x + voxDirY[idx] * d2y + voxDirZ[idx] * d2z
                    val dtNs = timestampNs - voxTsNs[idx]
                    if (dot < CROSS_PASS_MAX_DOT && dtNs >= CROSS_PASS_MIN_DT_NS) {
                        val ex = px - voxX[idx]
                        val ey = py - voxY[idx]
                        val ez = pz - voxZ[idx]
                        val d2 = ex * ex + ey * ey + ez * ez
                        if (d2 < bestCrossD2) {
                            bestCrossD2 = d2
                            bestCrossIdx = idx
                        }
                    }
                }

                if (bestCrossIdx >= 0) {
                    val t1x = voxTanX[bestCrossIdx]
                    val t1y = voxTanY[bestCrossIdx]
                    val t1z = voxTanZ[bestCrossIdx]
                    val hasT1 = (t1x * t1x + t1y * t1y + t1z * t1z) > 0.5f

                    var hasNormal = false
                    var nx = 0f; var ny = 0f; var nz = 0f

                    // Priority 1: crossed tangents t1 x t2 (exact surface normal on tabletops & oblique faces).
                    if (hasT1 && hasT2) {
                        val cpx = t1y * t2z - t1z * t2y
                        val cpy = t1z * t2x - t1x * t2z
                        val cpz = t1x * t2y - t1y * t2x
                        val cp2 = cpx * cpx + cpy * cpy + cpz * cpz
                        if (cp2 >= MIN_SIN_CROSS_SQ) {
                            val inv = 1f / sqrt(cp2)
                            nx = cpx * inv; ny = cpy * inv; nz = cpz * inv
                            hasNormal = true
                        }
                    }

                    // Priority 2: Pass-1 sweep normal t1 x (P_j2 - P_bestCross) from bestCrossIdx's
                    // own 3x3x3 neighborhood (finds adjacent Pass-1 wall voxels even at 5-8 mm shifts).
                    if (!hasNormal && hasT1) {
                        val bX = voxX[bestCrossIdx]; val bY = voxY[bestCrossIdx]; val bZ = voxZ[bestCrossIdx]
                        val bDx = voxDirX[bestCrossIdx]; val bDy = voxDirY[bestCrossIdx]; val bDz = voxDirZ[bestCrossIdx]
                        val bvx0 = floor(bX * INV_VOXEL_SIZE_M).toInt()
                        val bvy0 = floor(bY * INV_VOXEL_SIZE_M).toInt()
                        val bvz0 = floor(bZ * INV_VOXEL_SIZE_M).toInt()
                        var bestJ2D2 = MAX_NORMAL_NEIGHBOR_DIST_SQ_M
                        for (ndz in -1..1) {
                            val nvz = bvz0 + ndz
                            for (ndy in -1..1) {
                                val nvy = bvy0 + ndy
                                for (ndx in -1..1) {
                                    if (ndx == 0 && ndy == 0 && ndz == 0) continue
                                    val j2 = findVoxelLocked(bvx0 + ndx, nvy, nvz)
                                    if (j2 < 0 || j2 == bestCrossIdx) continue
                                    val dot12 = voxDirX[j2] * bDx + voxDirY[j2] * bDy + voxDirZ[j2] * bDz
                                    if (dot12 < SAME_PASS_MIN_DOT) continue
                                    val sx = voxX[j2] - bX
                                    val sy = voxY[j2] - bY
                                    val sz = voxZ[j2] - bZ
                                    val s2 = sx * sx + sy * sy + sz * sz
                                    if (s2 > MIN_NORMAL_NEIGHBOR_DIST_SQ_M && s2 < bestJ2D2) {
                                        val cpx = t1y * sz - t1z * sy
                                        val cpy = t1z * sx - t1x * sz
                                        val cpz = t1x * sy - t1y * sx
                                        val cp2 = cpx * cpx + cpy * cpy + cpz * cpz
                                        if (cp2 >= MIN_SIN_CROSS_SQ * s2) {
                                            val inv = 1f / sqrt(cp2)
                                            nx = cpx * inv; ny = cpy * inv; nz = cpz * inv
                                            bestJ2D2 = s2
                                            hasNormal = true
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Priority 3: Pass-2 sweep normal t2 x (P_same2 - P2).
                    if (!hasNormal && hasT2 && bestSame2Idx >= 0) {
                        val sx = voxX[bestSame2Idx] - px
                        val sy = voxY[bestSame2Idx] - py
                        val sz = voxZ[bestSame2Idx] - pz
                        val cpx = t2y * sz - t2z * sy
                        val cpy = t2z * sx - t2x * sz
                        val cpz = t2x * sy - t2y * sx
                        val cp2 = cpx * cpx + cpy * cpy + cpz * cpz
                        if (cp2 > 1e-10f) {
                            val inv = 1f / sqrt(cp2)
                            nx = cpx * inv; ny = cpy * inv; nz = cpz * inv
                            hasNormal = true
                        }
                    }

                    if (hasNormal) {
                        val ex = px - voxX[bestCrossIdx]
                        val ey = py - voxY[bestCrossIdx]
                        val ez = pz - voxZ[bestCrossIdx]
                        val dNormM = abs(ex * nx + ey * ny + ez * nz)
                        val dTangSqM = max(0f, bestCrossD2 - dNormM * dNormM)
                        if (dTangSqM <= MAX_TANGENTIAL_OFFSET_SQ_M) {
                            frameResMm[frameResCount++] = dNormM * 1000f
                        }
                    }
                }
            }

            // 4. Insert/update voxels AFTER querying so a frame never compares against itself.
            for (k in 0 until m) {
                val px = frameWx[k]; val py = frameWy[k]; val pz = frameWz[k]
                val vx = floor(px * INV_VOXEL_SIZE_M).toInt()
                val vy = floor(py * INV_VOXEL_SIZE_M).toInt()
                val vz = floor(pz * INV_VOXEL_SIZE_M).toInt()
                upsertVoxelLocked(
                    vx = vx, vy = vy, vz = vz,
                    px = px, py = py, pz = pz,
                    dx = frameDx[k], dy = frameDy[k], dz = frameDz[k],
                    tx = if (frameHasTan[k]) frameTx[k] else 0f,
                    ty = if (frameHasTan[k]) frameTy[k] else 0f,
                    tz = if (frameHasTan[k]) frameTz[k] else 0f,
                    timestampNs = timestampNs,
                )
            }

            // 5. Append up to MAX_SAMPLES_PER_FRAME residuals and update rolling median + debounce.
            if (frameResCount > 0) {
                val take = min(frameResCount, MAX_SAMPLES_PER_FRAME)
                for (q in 0 until take) {
                    val sample = frameResMm[(q * frameResCount) / take]
                    crossPassRing[ringWriteIdx] = sample
                    ringWriteIdx = (ringWriteIdx + 1) % WINDOW_SIZE
                    if (ringCount < WINDOW_SIZE) ringCount++
                }
                crossPassFrames++
                recomputeCrossPassLocked()
                publishIfChangedLocked()
            }
        }
    }

    /**
     * Signal B (Stereo Rig Active): ingests read-only 2 Hz `StereoLaserTriangulator` plane-delta
     * diagnostics during recording (for both Board and Auto planes).
     */
    fun feedStereoPlaneDelta(
        deltaMedianMm: Double,
        deltaMadMm: Double,
        comparedCount: Int,
        @Suppress("UNUSED_PARAMETER") timestampNs: Long = 0L,
    ) {
        if (comparedCount < MIN_STEREO_COMPARED_POINTS || !deltaMedianMm.isFinite()) return
        if (deltaMadMm.isFinite() && deltaMadMm > MAX_STEREO_MAD_MM) return
        if (nativeHandle != 0L) {
            synchronized(lock) {
                val ok = runCatching {
                    NativeLib.nativeDriftMonitorFeedStereoDelta(
                        nativeHandle, deltaMedianMm, deltaMadMm, comparedCount, nativeMetrics9,
                    )
                }.getOrDefault(false)
                if (ok) {
                    latest = unpackNativeSnapshot(nativeMetrics9)
                    return
                }
            }
        }

        synchronized(lock) {
            if (stereoAbsRing.isEmpty()) stereoAbsRing = DoubleArray(STEREO_SMOOTH_WINDOW)
            stereoLastDeltaMm = deltaMedianMm
            val absDelta = abs(deltaMedianMm)
            stereoAbsRing[stereoRingIdx] = absDelta
            stereoRingIdx = (stereoRingIdx + 1) % STEREO_SMOOTH_WINDOW
            if (stereoRingCount < STEREO_SMOOTH_WINDOW) stereoRingCount++
            var sum = 0.0
            for (i in 0 until stereoRingCount) sum += stereoAbsRing[i]
            stereoDisplayMm = sum / stereoRingCount

            when {
                absDelta > STEREO_WARN_DELTA_MM -> {
                    stereoWarnStreak++
                    stereoOkStreak = 0
                    if (stereoWarnStreak >= STEREO_WARN_CONSECUTIVE) {
                        stereoWarn = true
                    }
                }
                absDelta <= STEREO_CLEAR_DELTA_MM -> {
                    stereoWarnStreak = 0
                    stereoOkStreak++
                    if (stereoOkStreak >= STEREO_CLEAR_CONSECUTIVE) {
                        stereoWarn = false
                    }
                }
                else -> {
                    // Deadband (2.4..3.0 mm): reset warn streak without prematurely clearing active WARN.
                    stereoWarnStreak = 0
                }
            }
            publishIfChangedLocked()
        }
    }

    private fun recomputeCrossPassLocked() {
        val n = ringCount
        if (n <= 0) {
            crossPassMedianMm = Double.NaN
            crossPassWarn = false
            return
        }
        System.arraycopy(crossPassRing, 0, sortScratch, 0, n)
        sortScratch.sort(0, n)
        val med = if ((n and 1) == 1) {
            sortScratch[n / 2].toDouble()
        } else {
            0.5 * (sortScratch[n / 2 - 1] + sortScratch[n / 2])
        }
        crossPassMedianMm = med
        if (n >= MIN_CROSS_PASS_SAMPLES && crossPassFrames >= MIN_CROSS_PASS_FRAMES) {
            if (!crossPassWarn && med > CROSS_PASS_WARN_MM) {
                crossPassWarn = true
            } else if (crossPassWarn && med <= CROSS_PASS_CLEAR_MM) {
                crossPassWarn = false
            }
        }
    }

    private fun buildSnapshotLocked(): Snapshot {
        val src = when {
            crossPassWarn && stereoWarn -> TriggerSource.BOTH
            crossPassWarn -> TriggerSource.CROSS_PASS
            stereoWarn -> TriggerSource.STEREO_PLANE
            else -> TriggerSource.NONE
        }
        val status = if (src != TriggerSource.NONE) Status.WARN else Status.OK
        val driftMm = when (src) {
            TriggerSource.BOTH -> max(
                if (crossPassMedianMm.isFinite()) crossPassMedianMm else 0.0,
                if (stereoDisplayMm.isFinite()) stereoDisplayMm else 0.0,
            )
            TriggerSource.CROSS_PASS -> if (crossPassMedianMm.isFinite()) crossPassMedianMm else 0.0
            TriggerSource.STEREO_PLANE -> if (stereoDisplayMm.isFinite()) stereoDisplayMm else 0.0
            TriggerSource.NONE -> when {
                ringCount > 0 && crossPassMedianMm.isFinite() -> crossPassMedianMm
                stereoDisplayMm.isFinite() -> stereoDisplayMm
                else -> 0.0
            }
        }
        return Snapshot(
            status = status,
            driftMm = driftMm,
            crossPassMedianMm = crossPassMedianMm,
            crossPassSamples = ringCount,
            stereoDeltaMm = stereoLastDeltaMm,
            stereoConsecutiveHits = stereoWarnStreak,
            source = src,
            voxelCount = voxelCount,
        )
    }

    private fun publishIfChangedLocked() {
        val src = when {
            crossPassWarn && stereoWarn -> TriggerSource.BOTH
            crossPassWarn -> TriggerSource.CROSS_PASS
            stereoWarn -> TriggerSource.STEREO_PLANE
            else -> TriggerSource.NONE
        }
        val st = if (src != TriggerSource.NONE) Status.WARN else Status.OK
        val drift = when (src) {
            TriggerSource.BOTH -> max(
                if (crossPassMedianMm.isFinite()) crossPassMedianMm else 0.0,
                if (stereoDisplayMm.isFinite()) stereoDisplayMm else 0.0,
            )
            TriggerSource.CROSS_PASS -> if (crossPassMedianMm.isFinite()) crossPassMedianMm else 0.0
            TriggerSource.STEREO_PLANE -> if (stereoDisplayMm.isFinite()) stereoDisplayMm else 0.0
            TriggerSource.NONE -> 0.0
        }
        val tenths = if (st == Status.WARN) kotlin.math.round(drift * 10.0).toInt() else -1
        if (st != lastPubStatus || src != lastPubSource || tenths != lastPubDriftTenths) {
            lastPubStatus = st
            lastPubSource = src
            lastPubDriftTenths = tenths
            latest = if (st == Status.OK && ringCount == 0 && !stereoLastDeltaMm.isFinite()) {
                EMPTY_SNAPSHOT
            } else {
                buildSnapshotLocked()
            }
        }
    }

    private fun packKey(vx: Int, vy: Int, vz: Int): Long {
        val x = (vx + COORD_BIAS).toLong() and COORD_MASK
        val y = (vy + COORD_BIAS).toLong() and COORD_MASK
        val z = (vz + COORD_BIAS).toLong() and COORD_MASK
        return x or (y shl 21) or (z shl 42)
    }

    private fun findVoxelLocked(vx: Int, vy: Int, vz: Int): Int {
        val key = packKey(vx, vy, vz)
        var slot = ((vx * 73856093) xor (vy * 19349663) xor (vz * 83492791)) and HASH_MASK
        val ep = epoch
        while (hashEpoch[slot] == ep) {
            if (hashKey[slot] == key) return hashVal[slot]
            slot = (slot + 1) and HASH_MASK
        }
        return -1
    }

    private fun upsertVoxelLocked(
        vx: Int, vy: Int, vz: Int,
        px: Float, py: Float, pz: Float,
        dx: Float, dy: Float, dz: Float,
        tx: Float, ty: Float, tz: Float,
        timestampNs: Long,
    ) {
        val key = packKey(vx, vy, vz)
        var slot = ((vx * 73856093) xor (vy * 19349663) xor (vz * 83492791)) and HASH_MASK
        val ep = epoch
        while (hashEpoch[slot] == ep) {
            if (hashKey[slot] == key) {
                val idx = hashVal[slot]
                // Smooth first-pass reference point across consecutive same-angle frames, then freeze
                // so later cross-pass sweeps always measure against the stable initial pass.
                val dot = voxDirX[idx] * dx + voxDirY[idx] * dy + voxDirZ[idx] * dz
                val c = voxCount[idx].toInt()
                if (dot >= CROSS_PASS_MAX_DOT && c < MAX_VOXEL_MEAN_COUNT &&
                    (timestampNs - voxTsNs[idx]) < CROSS_PASS_MIN_DT_NS
                ) {
                    val nc = c + 1
                    val inv = 1f / nc
                    voxX[idx] += (px - voxX[idx]) * inv
                    voxY[idx] += (py - voxY[idx]) * inv
                    voxZ[idx] += (pz - voxZ[idx]) * inv
                    voxCount[idx] = nc.toShort()
                    if ((voxTanX[idx] * voxTanX[idx] + voxTanY[idx] * voxTanY[idx] + voxTanZ[idx] * voxTanZ[idx]) < 0.5f &&
                        (tx * tx + ty * ty + tz * tz) > 0.5f
                    ) {
                        voxTanX[idx] = tx; voxTanY[idx] = ty; voxTanZ[idx] = tz
                    }
                }
                return
            }
            slot = (slot + 1) and HASH_MASK
        }
        if (voxelCount >= MAX_VOXELS) return
        val idx = voxelCount++
        hashEpoch[slot] = ep
        hashKey[slot] = key
        hashVal[slot] = idx
        voxX[idx] = px; voxY[idx] = py; voxZ[idx] = pz
        voxDirX[idx] = dx; voxDirY[idx] = dy; voxDirZ[idx] = dz
        voxTanX[idx] = tx; voxTanY[idx] = ty; voxTanZ[idx] = tz
        voxTsNs[idx] = timestampNs
        voxCount[idx] = 1
    }

    companion object {
        const val VOXEL_SIZE_M = 0.004f
        private const val INV_VOXEL_SIZE_M = 1f / VOXEL_SIZE_M
        const val MAX_VOXELS = 8192
        private const val HASH_CAP = 16384
        private const val HASH_MASK = HASH_CAP - 1
        private const val COORD_BIAS = 1 shl 20
        private const val COORD_MASK = 0x1FFFFFL
        private val CARDINAL2_DX = intArrayOf(-2, 2, 0, 0, 0, 0)
        private val CARDINAL2_DY = intArrayOf(0, 0, -2, 2, 0, 0)
        private val CARDINAL2_DZ = intArrayOf(0, 0, 0, 0, -2, 2)

        private const val MIN_POINTS_PER_FRAME = 6
        /** Bounded strided point count emitted per frame for the coarse 3.5 mm live AR preview (~0.8 mm spacing across 4K stripe). */
        const val MAX_PREVIEW_WORLD_PTS = 320
        private const val MAX_QUERY_POINTS_PER_FRAME = 48
        private const val MAX_SAMPLES_PER_FRAME = 6
        private const val MAX_VOXEL_MEAN_COUNT = 8
        private const val MIN_DEPTH_MM = 60f
        private const val MAX_DEPTH_MM = 1500f
        private const val BOX_PAD_M = 0.05
        private const val MAX_CENTROID_RADIUS_SQ_M = 1.0f * 1.0f
        private const val CENTROID_INIT_FRAMES = 10

        private const val MIN_TANGENT_SPAN_SQ_M = 0.0015f * 0.0015f
        private const val MAX_TANGENT_SPAN_SQ_M = 0.035f * 0.035f
        private const val MIN_NORMAL_NEIGHBOR_DIST_SQ_M = 0.002f * 0.002f
        private const val MAX_NORMAL_NEIGHBOR_DIST_SQ_M = 0.014f * 0.014f
        private const val MAX_CROSS_MATCH_DIST_SQ_M = 0.012f * 0.012f
        private const val MAX_TANGENTIAL_OFFSET_SQ_M = 0.008f * 0.008f
        private const val MIN_SIN_CROSS_SQ = 0.35f * 0.35f

        /** Viewing-angle threshold: `dot < 0.85` => `> 31.8°` between passes. */
        const val CROSS_PASS_MAX_DOT = 0.85f
        private const val SAME_PASS_MIN_DOT = 0.90f
        /** Minimum elapsed time between first pass and cross-pass comparison (`0.5 s`). */
        const val CROSS_PASS_MIN_DT_NS = 500_000_000L

        const val WINDOW_SIZE = 256
        const val MIN_CROSS_PASS_SAMPLES = 25
        const val MIN_CROSS_PASS_FRAMES = 5
        const val CROSS_PASS_WARN_MM = 2.0
        const val CROSS_PASS_CLEAR_MM = 1.6

        const val MIN_STEREO_COMPARED_POINTS = 8
        const val MAX_STEREO_MAD_MM = 10.0
        const val STEREO_WARN_DELTA_MM = 3.0
        const val STEREO_CLEAR_DELTA_MM = 2.4
        const val STEREO_WARN_CONSECUTIVE = 4
        const val STEREO_CLEAR_CONSECUTIVE = 2
        private const val STEREO_SMOOTH_WINDOW = 4

        val EMPTY_SNAPSHOT = Snapshot(
            status = Status.OK,
            driftMm = 0.0,
            crossPassMedianMm = Double.NaN,
            crossPassSamples = 0,
            stereoDeltaMm = Double.NaN,
            stereoConsecutiveHits = 0,
            source = TriggerSource.NONE,
            voxelCount = 0,
        )
    }
}
