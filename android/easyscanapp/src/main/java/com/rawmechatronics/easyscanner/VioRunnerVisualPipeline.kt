package com.rawmechatronics.easyscanner

import android.content.Context
import android.util.Log
import com.rawmechatronics.easyscanner.VioRunner.DetectedFeatureBatch
import com.rawmechatronics.easyscanner.VioRunner.PairPlaneSlot
import com.rawmechatronics.easyscanner.VioRunner.PendingStereoFrame
import java.io.File
import java.nio.ByteBuffer
import kotlin.math.abs
import com.rawmechatronics.easyscanner.VioRunner.Companion.EMPTY_FLOAT_ARRAY
import com.rawmechatronics.easyscanner.VioRunner.Companion.GH
import com.rawmechatronics.easyscanner.VioRunner.Companion.GW
import com.rawmechatronics.easyscanner.VioRunner.Companion.MAX_INTERLEAVED_KLT_FRAMES_60HZ
import com.rawmechatronics.easyscanner.VioRunner.Companion.TAG
import com.rawmechatronics.easyscanner.VioRunner.Companion.bilinearDownsampleY
import com.rawmechatronics.easyscanner.VioRunner.Companion.maxNpuRefreshGapSecForHz
import com.rawmechatronics.easyscanner.VioRunner.Companion.minTracksFor60HzKlt
import com.rawmechatronics.easyscanner.VioRunner.Companion.minVisualDtForHz
import com.rawmechatronics.easyscanner.VioRunner.Companion.resolveCam0FocusCorrection
import com.rawmechatronics.easyscanner.VioRunner.Companion.shouldLaunchAsyncNpuJob
import com.rawmechatronics.easyscanner.VioRunner.Companion.shouldPipelineAsyncNpu
import com.rawmechatronics.easyscanner.VioRunner.Companion.shouldRescuePendingPair
import com.rawmechatronics.easyscanner.VioRunner.Companion.shouldUseInterleavedKltFrame
import com.rawmechatronics.easyscanner.VioRunner.Companion.stripOrResizeToStereoPyr

/** Fast lock-free pre-check so 60 Hz camera callers skip 2.76 MB Y-plane copies on skipped frames. */
fun VioRunner.canDispatchVisualFrame(timestampNs: Long): Boolean {
    if (!tracking || vio == 0L || sp == 0L || visualHandler == null || visualBusy.get()) return false
    val timestampSec = timestampNs * 1e-9
    val last = lastVisualDispatchTs
    return last < 0.0 || (timestampSec - last) >= minVisualDtForHz(targetVioHz)
}

/**
 * True when VIO is active and [timestampNs] is at or past the target VIO cadence gate, ignoring
 * whether `vio-vis` is still finishing the previous frame. Allows Wide stereo caching and the
 * 1-slot fresh pending handoff so near-misses rescue cleanly without frame-skip jitter.
 */
fun VioRunner.isWithinVisualCadence(timestampNs: Long): Boolean {
    if (!tracking || vio == 0L || sp == 0L || visualHandler == null) return false
    val timestampSec = timestampNs * 1e-9
    val last = lastVisualDispatchTs
    return last < 0.0 || (timestampSec - last) >= minVisualDtForHz(targetVioHz)
}

/**
 * Lock-free (~10 ns) check telling 60 Hz `es-uw-drain` whether [timestampNs] can run RGB `RaCo`.
 * Pure-luma interleaved KLT frames and cadence-skipped frames skip copying 1.38 MB of U+V chroma.
 */
fun VioRunner.needsUwChromaForFrame(timestampNs: Long): Boolean {
    if (!tracking || vio == 0L || sp == 0L || visualHandler == null) return false
    if (detectorMode == VioDetectorMode.XFEAT) return false
    if (!isWithinVisualCadence(timestampNs)) return false
    return needsChromaForCurrentState(timestampNs * 1e-9)
}

internal fun VioRunner.needsChromaForCurrentState(timestampSec: Double): Boolean {
    if (detectorMode == VioDetectorMode.XFEAT) return false
    if (!initialized || targetVioHz < 24) return true
    if (lastSyncedTotalTracks < minTracksFor60HzKlt(vioMaxTracks)) return true
    val lastNpu = lastNpuDetectTsSec
    val maxGapSec = maxNpuRefreshGapSecForHz(targetVioHz)
    if (lastNpu < 0.0 || (timestampSec - lastNpu) > maxGapSec * 0.72) return true
    return !npuBusy.get() && readyAsyncNpu.get() == null
}

/**
 * Dispatches the current Camera2 Y-plane onto `vio-vis` (~12–26 Hz) AFTER laser detection
 * has updated `setLaserPixels` / `setLaserLineFromPixels` for this exact frame (eliminating
 * the 1-frame laser-mask lag during handheld motion).
 */
fun VioRunner.dispatchVisualFrame(
    yBuf: ByteBuffer, yStride: Int,
    width: Int, height: Int, timestampNs: Long,
    uBuf: ByteBuffer? = null, vBuf: ByteBuffer? = null,
    uvStride: Int = 0, uvPixStride: Int = 0,
    cam0ReadoutSec: Double = 0.0,
    cam0FocusDiopters: Float = Float.NaN,
) {
    if (!tracking || vio == 0L || sp == 0L) return
    val timestampSec = timestampNs * 1e-9
    val vh = visualHandler ?: return
    val minDt = minVisualDtForHz(targetVioHz)
    val acquired = synchronized(visualDispatchLock) {
        if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= minDt) &&
            visualBusy.compareAndSet(false, true)
        ) {
            pendingStereoPair = null
            lastVisualDispatchTs = timestampSec
            true
        } else {
            false
        }
    }
    if (acquired) {
        val needUv = detectorMode != VioDetectorMode.XFEAT &&
            uBuf != null && vBuf != null && uvStride > 0 && uvPixStride > 0
        val downsampledY = !needUv && (width > stereoPyrW || height > stereoPyrH) && yBuf.isDirect && NativeLib.hasSuperVins && run {
            val needBytes = stereoPyrW * stereoPyrH
            if (vioY0Pool.size != needBytes) vioY0Pool = ByteArray(needBytes)
            NativeLib.nativeDownsampleGrayBuffer(yBuf, yStride, width, height, vioY0Pool, stereoPyrW, stereoPyrH)
        }
        val dispatchW: Int
        val dispatchH: Int
        val dispatchStride: Int
        if (downsampledY) {
            dispatchW = stereoPyrW
            dispatchH = stereoPyrH
            dispatchStride = stereoPyrW
        } else {
            val yDup = yBuf.duplicate().also { it.rewind() }
            val n = yDup.remaining()
            if (vioY0Pool.size != n) vioY0Pool = ByteArray(n)
            yDup.get(vioY0Pool)
            dispatchW = width
            dispatchH = height
            dispatchStride = yStride
        }
        val yBytes = vioY0Pool
        val copyU: ByteArray?
        val copyV: ByteArray?
        if (needUv && uBuf != null && vBuf != null) {
            val uDup = uBuf.duplicate().also { it.rewind() }
            val vDup = vBuf.duplicate().also { it.rewind() }
            val un = uDup.remaining()
            val vn = vDup.remaining()
            if (vioU0Pool.size != un) vioU0Pool = ByteArray(un)
            if (vioV0Pool.size != vn) vioV0Pool = ByteArray(vn)
            uDup.get(vioU0Pool)
            vDup.get(vioV0Pool)
            copyU = vioU0Pool
            copyV = vioV0Pool
        } else {
            copyU = null
            copyV = null
        }
        val posted = vh.post {
            try {
                runVisualFrame(
                    yBytes, dispatchStride, dispatchW, dispatchH, null, 0, 0, 0, timestampNs, timestampSec,
                    cam0FocusDiopters = cam0FocusDiopters,
                    cam0ReadoutSec = cam0ReadoutSec,
                    u0 = copyU, v0 = copyV, uv0Stride = uvStride, uv0PixStride = uvPixStride,
                )
            } catch (t: Throwable) {
                Log.w(TAG, "async VIO visual frame failed", t)
            } finally {
                visualBusy.set(false)
            }
        }
        if (!posted) visualBusy.set(false)
    }
}

/** Same as [dispatchVisualFrame], accepting an already-copied Y byte array (and optional U/V planes for RGB RaCo). */
fun VioRunner.dispatchVisualFrameBytes(
    yBytes: ByteArray, yStride: Int,
    width: Int, height: Int, timestampNs: Long,
    uBytes: ByteArray? = null, vBytes: ByteArray? = null,
    uvStride: Int = 0, uvPixStride: Int = 0,
    cam0ReadoutSec: Double = 0.0,
    cam0FocusDiopters: Float = Float.NaN,
) {
    if (!tracking || vio == 0L || sp == 0L) return
    val timestampSec = timestampNs * 1e-9
    val vh = visualHandler ?: return
    val minDt = minVisualDtForHz(targetVioHz)
    val acquired = synchronized(visualDispatchLock) {
        if ((lastVisualDispatchTs < 0.0 || (timestampSec - lastVisualDispatchTs) >= minDt) &&
            visualBusy.compareAndSet(false, true)
        ) {
            pendingStereoPair = null
            lastVisualDispatchTs = timestampSec
            true
        } else {
            false
        }
    }
    if (acquired) {
        if (vioY0Pool.size != yBytes.size) vioY0Pool = ByteArray(yBytes.size)
        System.arraycopy(yBytes, 0, vioY0Pool, 0, yBytes.size)
        val copy = vioY0Pool
        val copyU: ByteArray?
        val copyV: ByteArray?
        if (detectorMode != VioDetectorMode.XFEAT &&
            uBytes != null && vBytes != null && uvStride > 0 && uvPixStride > 0
        ) {
            if (vioU0Pool.size != uBytes.size) vioU0Pool = ByteArray(uBytes.size)
            if (vioV0Pool.size != vBytes.size) vioV0Pool = ByteArray(vBytes.size)
            System.arraycopy(uBytes, 0, vioU0Pool, 0, uBytes.size)
            System.arraycopy(vBytes, 0, vioV0Pool, 0, vBytes.size)
            copyU = vioU0Pool
            copyV = vioV0Pool
        } else {
            copyU = null
            copyV = null
        }
        val posted = vh.post {
            try {
                runVisualFrame(
                    copy, yStride, width, height, null, 0, 0, 0, timestampNs, timestampSec,
                    cam0FocusDiopters = cam0FocusDiopters,
                    cam0ReadoutSec = cam0ReadoutSec,
                    u0 = copyU, v0 = copyV, uv0Stride = uvStride, uv0PixStride = uvPixStride,
                )
            } catch (t: Throwable) {
                Log.w(TAG, "async VIO visual frame failed", t)
            } finally {
                visualBusy.set(false)
            }
        }
        if (!posted) visualBusy.set(false)
    }
}

/** Fast lock-free (~5 ns) hint whether VIO is approaching a 5 cm / 10 deg keyframe snapshot. */
fun VioRunner.isNearLoopSnapshot(): Boolean {
    val h = vio
    return tracking && h != 0L && NativeLib.hasSuperVins && NativeLib.nativeVioIsNearLoopSnapshot(h)
}

/**
 * Dispatches a synchronized stereo `(cam0, cam1)` grayscale pair onto `vio-vis` (~12–26 Hz)
 * for true paired-image 960x720 Stereo + IMU SuperVINS (`STEREO=1, NUM_OF_CAM=2`).
 */
fun VioRunner.dispatchVisualFramePair(
    y0Bytes: ByteArray, y0Stride: Int, w0: Int, h0: Int,
    y1Bytes: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
    timestampNs: Long,
    cam1TimestampNs: Long = timestampNs,
    cam1FocusDiopters: Float = Float.NaN,
    u0Bytes: ByteArray? = null, v0Bytes: ByteArray? = null,
    uv0Stride: Int = 0, uv0PixStride: Int = 0,
    cam0ReadoutSec: Double = 0.0,
    cam1ReadoutSec: Double = 0.0,
    cam0FocusDiopters: Float = Float.NaN,
) {
    if (!tracking || vio == 0L || sp == 0L) return
    val timestampSec = timestampNs * 1e-9
    val cam1DtSec = ((cam1TimestampNs - timestampNs) * 1e-9).coerceIn(-0.05, 0.05)
    val vh = visualHandler ?: return
    val needUv = needsChromaForCurrentState(timestampSec) &&
        u0Bytes != null && v0Bytes != null &&
        u0Bytes.isNotEmpty() && v0Bytes.isNotEmpty() &&
        uv0Stride > 0 && uv0PixStride > 0

    fun copyIntoSlot(slot: PairPlaneSlot, copyY1Full: Boolean): PendingStereoFrame {
        if (slot.y0.size != y0Bytes.size) slot.y0 = ByteArray(y0Bytes.size)
        System.arraycopy(y0Bytes, 0, slot.y0, 0, y0Bytes.size)
        val y1Copy = if (y1Bytes != null) {
            if (y1Bytes.size > stereoPyrW * stereoPyrH) {
                if (copyY1Full) {
                    if (slot.y1Full.size != y1Bytes.size) slot.y1Full = ByteArray(y1Bytes.size)
                    System.arraycopy(y1Bytes, 0, slot.y1Full, 0, y1Bytes.size)
                    slot.y1Full
                } else {
                    // Immediate fast path: borrow FrameProcessor's 2-slot `wideFullYPools` ref
                    // directly (~8 ms vio-vis processing << 33 ms 2-slot wrap) to skip 2.76 MB memcpy.
                    y1Bytes
                }
            } else {
                if (slot.y1.size != y1Bytes.size) slot.y1 = ByteArray(y1Bytes.size)
                System.arraycopy(y1Bytes, 0, slot.y1, 0, y1Bytes.size)
                slot.y1
            }
        } else null
        val u0Copy: ByteArray?
        val v0Copy: ByteArray?
        if (needUv && u0Bytes != null && v0Bytes != null) {
            if (slot.u0.size != u0Bytes.size) slot.u0 = ByteArray(u0Bytes.size)
            if (slot.v0.size != v0Bytes.size) slot.v0 = ByteArray(v0Bytes.size)
            System.arraycopy(u0Bytes, 0, slot.u0, 0, u0Bytes.size)
            System.arraycopy(v0Bytes, 0, slot.v0, 0, v0Bytes.size)
            u0Copy = slot.u0
            v0Copy = slot.v0
        } else {
            u0Copy = null
            v0Copy = null
        }
        return PendingStereoFrame(
            slot.y0, y0Stride, w0, h0, y1Copy, y1Stride, w1, h1,
            timestampNs, timestampSec, cam1DtSec, cam0FocusDiopters, cam1FocusDiopters,
            cam0ReadoutSec, cam1ReadoutSec,
            u0Copy, v0Copy, uv0Stride, uv0PixStride,
            enqueuedNano = System.nanoTime(),
        )
    }

    val minDt = minVisualDtForHz(targetVioHz)
    val immediateFrame: PendingStereoFrame? = synchronized(visualDispatchLock) {
        val last = lastVisualDispatchTs
        if (last >= 0.0 && (timestampSec - last) < minDt) {
            return
        }
        if (visualBusy.compareAndSet(false, true)) {
            pendingStereoPair = null
            lastVisualDispatchTs = timestampSec
            copyIntoSlot(pairSlots[activePairSlot], copyY1Full = false)
        } else {
            // Copy into the standby slot (never touching activePairSlot owned by vio-vis)
            // so 60 Hz camera ring wraps cannot corrupt the rescued Tick-3 pair.
            val existing = pendingStereoPair
            if (existing == null || timestampSec > existing.timestampSec) {
                pendingStereoPair = copyIntoSlot(pairSlots[1 - activePairSlot], copyY1Full = true)
            }
            null
        }
    }
    if (immediateFrame != null) {
        val posted = vh.post { drainVisualPairLoop(immediateFrame) }
        if (!posted) {
            synchronized(visualDispatchLock) {
                pendingStereoPair = null
                visualBusy.set(false)
            }
        }
    }
}

internal fun VioRunner.drainVisualPairLoop(first: PendingStereoFrame) {
    var cur: PendingStereoFrame? = first
    while (cur != null) {
        val f = cur
        try {
            runVisualFrame(
                f.y0Bytes, f.y0Stride, f.w0, f.h0, f.y1Bytes, f.y1Stride, f.w1, f.h1,
                f.timestampNs, f.timestampSec, f.cam1DtSec, f.cam1FocusDiopters,
                cam0FocusDiopters = f.cam0FocusDiopters,
                cam0ReadoutSec = f.cam0ReadoutSec, cam1ReadoutSec = f.cam1ReadoutSec,
                u0 = f.u0Bytes, v0 = f.v0Bytes, uv0Stride = f.uv0Stride, uv0PixStride = f.uv0PixStride,
            )
        } catch (t: Throwable) {
            Log.w(TAG, "async VIO stereo visual frame failed", t)
        }
        cur = synchronized(visualDispatchLock) {
            val p = pendingStereoPair
            pendingStereoPair = null
            if (tracking && p != null && shouldRescuePendingPair(
                    lastDispatchSec = lastVisualDispatchTs,
                    pendingTsSec = p.timestampSec,
                    pendingAgeMs = (System.nanoTime() - p.enqueuedNano) * 1e-6,
                    targetHz = targetVioHz,
                )
            ) {
                // Standby slot becomes the new active slot owned exclusively by vio-vis.
                activePairSlot = 1 - activePairSlot
                lastVisualDispatchTs = p.timestampSec
                pendingRescueCount++
                p
            } else {
                visualBusy.set(false)
                null
            }
        }
    }
}

/** Convenience wrapper for callers that submit and query pose in one step. */
fun VioRunner.submitFrame(
    yBuf: ByteBuffer, yStride: Int,
    width: Int, height: Int, timestampNs: Long,
): DoubleArray? {
    val omega = DoubleArray(3)
    val vel = DoubleArray(3)
    val pose = getPoseAndTwistAtFrame(timestampNs, omega, vel)
    dispatchVisualFrame(yBuf, yStride, width, height, timestampNs)
    return pose
}

/**
 * Thread-safe feature detection + XFeatDesc sampling + laser/foreground masking.
 * Uses caller-private [gray640Scratch] and touches zero mutable [VioRunner] fields so it can run
 * either synchronously on `vio-vis` (startup / 30 Hz / reacquisition) or asynchronously on `vio-npu`.
 */
internal fun VioRunner.detectAndMaskFeatures(
    sHandle: Long,
    y: ByteArray, yStride: Int, width: Int, height: Int,
    gray0Hi: ByteArray,
    u0: ByteArray?, v0: ByteArray?, uv0Stride: Int, uv0PixStride: Int,
    timestampNs: Long, timestampSec: Double,
    gray640Scratch: ByteArray,
    clearNpuBusyOnExit: Boolean = true,
    useVisPools: Boolean = false,
): DetectedFeatureBatch? {
    val tFeat0 = System.nanoTime()
    val mode = detectorMode
    val activeCrop = if (stereoVioCamera != null) uwFovCrop else 1.0f
    var feat: FloatArray? = null
    var covs: FloatArray? = null
    var hasInlineCovs = false
    var directKp: FloatArray? = null
    var directDesc: FloatArray? = null
    var racoInferMs = 0.0
    var racoPostMs = 0.0
    var descSampleMs = 0.0
    var detTag = VioDetectorMode.XFEAT.shortLabel
    val uValid = u0?.takeIf { it.isNotEmpty() }
    val vValid = v0?.takeIf { it.isNotEmpty() }
    val uvStrideEff = if (uValid != null && vValid != null) uv0Stride else 0
    val uvPixStrideEff = if (uValid != null && vValid != null) uv0PixStride else 0
    var gray640Lazy: ByteArray? = null
    fun ensureGray640(): ByteArray {
        gray640Lazy?.let { return it }
        val g = if (NativeLib.hasSuperVins &&
            NativeLib.nativeDownsampleGray(gray0Hi, stereoPyrW, stereoPyrW, stereoPyrH, gray640Scratch, GW, GH)
        ) {
            gray640Scratch
        } else {
            bilinearDownsampleY(gray0Hi, stereoPyrW, stereoPyrW, stereoPyrH, GW, GH)
        }
        gray640Lazy = g
        return g
    }

    if (NativeLib.hasSuperVins) {
        NativeLib.nativeSetVioVisNpuBusy(true)
    }
    try {
        if (mode != VioDetectorMode.XFEAT &&
            NativeLib.hasSuperVins &&
            NativeLib.nativeRaCoVariantReady(mode.racoVariant)
        ) {
            val gray = ensureGray640()
            var extraKps: FloatArray? = null
            var extraCount = 0
            var descCached = false
            var tXfeatCandMs = 0.0
            val activeFeatureCap = vioMaxFeatures.coerceIn(40, 200)
            if (mode.needsXFeatCandidates) {
                val tCand0 = System.nanoTime()
                val candRaw = SpTflite.detectCandidates(sHandle, gray, (activeFeatureCap * 4).coerceIn(160, 800))
                tXfeatCandMs = (System.nanoTime() - tCand0) / 1e6
                if (candRaw != null && candRaw.isNotEmpty()) {
                    val cn = candRaw[0].toInt().coerceAtLeast(0)
                    if (cn > 0 && candRaw.size >= 1 + cn * 2) {
                        extraKps = candRaw.copyOfRange(1, 1 + cn * 2)
                        extraCount = cn
                        descCached = true
                    }
                }
            }

            val racoRaw = NativeLib.nativeRaCoDetectVariantYuvCrop(
                mode.racoVariant,
                y, uValid, vValid, yStride, uvStrideEff, uvPixStrideEff, width, height, activeFeatureCap,
                extraKps, extraCount, mode.mergeMode,
                activeCrop,
            )
            if (racoRaw != null && racoRaw.size >= 4) {
                val rn = racoRaw[0].toInt().coerceAtLeast(0)
                racoInferMs = racoRaw[1].toDouble()
                racoPostMs = racoRaw[2].toDouble()
                val hasCov = racoRaw[3] > 0.5f
                if (rn > 0 && racoRaw.size >= 4 + rn * 6) {
                    val kpsXY = FloatArray(rn * 2)
                    val cv = if (hasCov) FloatArray(rn * 3) else null
                    for (i in 0 until rn) {
                        val base = 4 + i * 6
                        kpsXY[i * 2] = racoRaw[base]
                        kpsXY[i * 2 + 1] = racoRaw[base + 1]
                        if (cv != null) {
                            cv[i * 3] = racoRaw[base + 3]
                            cv[i * 3 + 1] = racoRaw[base + 4]
                            cv[i * 3 + 2] = racoRaw[base + 5]
                        }
                    }
                    val tDesc0 = System.nanoTime()
                    val descSampled = SpTflite.sampleDescriptorsAt(sHandle, if (descCached) null else gray, kpsXY, rn)
                    descSampleMs = tXfeatCandMs + (System.nanoTime() - tDesc0) / 1e6
                    if (descSampled != null && descSampled.size >= rn * 64) {
                        val packed = FloatArray(1 + rn * 2 + rn * 64)
                        packed[0] = rn.toFloat()
                        System.arraycopy(kpsXY, 0, packed, 1, rn * 2)
                        System.arraycopy(descSampled, 0, packed, 1 + rn * 2, rn * 64)
                        feat = packed
                        covs = cv
                        directKp = kpsXY
                        directDesc = if (descSampled.size == rn * 64) descSampled else descSampled.copyOf(rn * 64)
                        detTag = mode.shortLabel
                    }
                }
            }
        }
        if (feat == null) {
            feat = SpTflite.featuresCrop(
                sHandle,
                gray0Hi,
                stereoPyrW,
                stereoPyrW,
                stereoPyrH,
                activeCrop,
            ) ?: SpTflite.features(sHandle, ensureGray640())
            val fn = feat?.firstOrNull()?.toInt() ?: 0
            if (feat != null && fn > 0 && feat.size >= 1 + fn * 69) {
                // Read inline covariances directly from `feat[1 + fn*66 ..]` during compaction
                // (avoids per-frame `copyOfRange` allocation on the 60 Hz Unified RaCo hot path).
                hasInlineCovs = true
                covs = null
                detTag = "RaCo"
            } else {
                hasInlineCovs = false
                covs = null
                detTag = VioDetectorMode.XFEAT.shortLabel
            }
        }
    } finally {
        if ((clearNpuBusyOnExit || feat == null) && NativeLib.hasSuperVins) {
            NativeLib.nativeSetVioVisNpuBusy(false)
        }
    }

    val frameFeatMs = (System.nanoTime() - tFeat0) / 1e6
    val packed = feat ?: return null
    if (packed.isEmpty()) {
        if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
        return null
    }
    val n = packed[0].toInt()
    if (n <= 0) {
        if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
        return null
    }

    val tMask0 = System.nanoTime()
    val lSnap = laserMaskSnap
    val fgMask = fgKeepMask
    val fgW = fgKeepW
    val fgH = fgKeepH
    val keep = if (useVisPools) {
        if (visKeepPool.size < n) visKeepPool = BooleanArray(n)
        visKeepPool
    } else BooleanArray(n)
    val keepNoFg = if (useVisPools) {
        if (visKeepNoFgPool.size < n) visKeepNoFgPool = BooleanArray(n)
        visKeepNoFgPool
    } else BooleanArray(n)
    var nKeep = 0
    var nKeepNoFg = 0
    for (i in 0 until n) {
        val x = packed[1 + i * 2]
        val yy = packed[2 + i * 2]
        var ok = true
        if (lSnap.hasGrid) {
            if (lSnap.isNear640(x, yy)) ok = false
        } else if (bandOn) {
            val d = bandNx * (x - bandCx) + bandNy * (yy - bandCy)
            if (kotlin.math.abs(d) < bandHw) ok = false
        }
        keepNoFg[i] = ok
        if (ok) nKeepNoFg++
        if (ok && fgMask != null && fgW > 0 && fgH > 0 && fgMask.size >= fgW * fgH) {
            val mx = (x * fgW / 640f).toInt().coerceIn(0, fgW - 1)
            val my = (yy * fgH / 480f).toInt().coerceIn(0, fgH - 1)
            if (!fgMask[my * fgW + mx]) ok = false
        }
        keep[i] = ok
        if (ok) nKeep++
    }
    val useKeep = if (fgMask != null && nKeep < 25 && nKeepNoFg >= 25) {
        nKeep = nKeepNoFg
        keepNoFg
    } else {
        keep
    }
    if (nKeep < 20) {
        if (NativeLib.hasSuperVins) NativeLib.nativeSetVioVisNpuBusy(false)
        return null
    }

    val covSrc = covs
    val haveCov = (covSrc != null && covSrc.size >= n * 3) || (hasInlineCovs && packed.size >= 1 + n * 69)
    val inlineCovOff = 1 + n * 66
    val kpOut: FloatArray
    val descOut: FloatArray
    val covOut: FloatArray?
    if (nKeep == n && directKp != null && directDesc != null && directKp.size == n * 2 && directDesc.size == n * 64) {
        kpOut = directKp
        descOut = directDesc
        covOut = if (covSrc != null && covSrc.size == n * 3) covSrc else null
    } else {
        val kpLen = nKeep * 2
        val descLen = nKeep * 64
        val covLen = nKeep * 3
        kpOut = if (useVisPools) {
            if (visKpPool.size != kpLen) visKpPool = FloatArray(kpLen)
            visKpPool
        } else FloatArray(kpLen)
        descOut = if (useVisPools) {
            if (visDescPool.size != descLen) visDescPool = FloatArray(descLen)
            visDescPool
        } else FloatArray(descLen)
        covOut = if (haveCov) {
            if (useVisPools) {
                if (visCovPool.size != covLen) visCovPool = FloatArray(covLen)
                visCovPool
            } else FloatArray(covLen)
        } else null
        if (nKeep == n) {
            System.arraycopy(packed, 1, kpOut, 0, kpLen)
            System.arraycopy(packed, 1 + n * 2, descOut, 0, descLen)
            if (covOut != null) {
                if (covSrc != null) {
                    System.arraycopy(covSrc, 0, covOut, 0, covLen)
                } else {
                    System.arraycopy(packed, inlineCovOff, covOut, 0, covLen)
                }
            }
        } else {
            var w = 0
            for (i in 0 until n) {
                if (!useKeep[i]) continue
                kpOut[w * 2] = packed[1 + i * 2]
                kpOut[w * 2 + 1] = packed[2 + i * 2]
                System.arraycopy(packed, 1 + n * 2 + i * 64, descOut, w * 64, 64)
                if (covOut != null) {
                    if (covSrc != null) {
                        covOut[w * 3] = covSrc[i * 3]
                        covOut[w * 3 + 1] = covSrc[i * 3 + 1]
                        covOut[w * 3 + 2] = covSrc[i * 3 + 2]
                    } else {
                        covOut[w * 3] = packed[inlineCovOff + i * 3]
                        covOut[w * 3 + 1] = packed[inlineCovOff + i * 3 + 1]
                        covOut[w * 3 + 2] = packed[inlineCovOff + i * 3 + 2]
                    }
                }
                w++
            }
        }
    }
    val frameMaskMs = (System.nanoTime() - tMask0) / 1e6
    return DetectedFeatureBatch(
        detTimestampNs = timestampNs,
        detTimestampSec = timestampSec,
        kp = kpOut,
        desc = descOut,
        cov = covOut,
        rawPacked = packed,
        rawCovs = covs ?: if (hasInlineCovs && nKeep == n) covOut else null,
        rawDetN = n,
        nKeep = nKeep,
        detectorTag = detTag,
        racoInferMs = racoInferMs,
        racoPostMs = racoPostMs,
        descMs = descSampleMs,
        featMs = frameFeatMs,
        maskMs = frameMaskMs,
    )
}

internal fun VioRunner.applyDetectedBatchTelemetry(batch: DetectedFeatureBatch) {
    lastRaCoInferMs = batch.racoInferMs
    lastRaCoPostMs = batch.racoPostMs
    if (batch.descMs > 0.0) lastDescMs = batch.descMs
    lastDetectorTag = batch.detectorTag
    lastFeaturePacked = batch.rawPacked
    lastFeatureCovs = batch.rawCovs
    lastFeatureTimestampNs = batch.detTimestampNs
    lastDetN = batch.rawDetN
    lastFeatureCount = batch.nKeep
    val uRoi = activeUserTrackRoi640
    if (uRoi != null && !object3DGateActive) {
        val rx0 = uRoi[0]; val ry0 = uRoi[1]; val rx1 = uRoi[2]; val ry1 = uRoi[3]
        var inCnt = 0
        var ki = 0
        while (ki + 1 < batch.kp.size) {
            val kx = batch.kp[ki]; val ky = batch.kp[ki + 1]
            if (kx >= rx0 && kx <= rx1 && ky >= ry0 && ky <= ry1) inCnt++
            ki += 2
        }
        userTrackRoiInCount = inCnt
        userTrackRoiTotalCount = batch.nKeep
    } else if (!object3DGateActive) {
        userTrackRoiInCount = 0
        userTrackRoiTotalCount = batch.nKeep
    }
    if (spOverlay && vio == 0L) {
        lastKp = batch.kp
    } else if (!spOverlay) {
        lastKp = null
    }
}

/** Runs XFeat (or optional RaCo + XFeat dense descriptors) + LighterGlue + Ceres optimization off the 30 Hz camera thread. */
internal fun VioRunner.runVisualFrame(
    y: ByteArray, yStride: Int, width: Int, height: Int,
    y1: ByteArray?, y1Stride: Int, w1: Int, h1: Int,
    timestampNs: Long, timestampSec: Double,
    cam1DtSec: Double = 0.0,
    cam1FocusDiopters: Float = Float.NaN,
    cam0FocusDiopters: Float = Float.NaN,
    cam0ReadoutSec: Double = 0.0,
    cam1ReadoutSec: Double = 0.0,
    u0: ByteArray? = null,
    v0: ByteArray? = null,
    uv0Stride: Int = 0,
    uv0PixStride: Int = 0,
) = synchronized(visualLock) {
    if (!tracking) return@synchronized
    val vHandle = vio
    val sHandle = sp
    if (vHandle == 0L || sHandle == 0L) return@synchronized
    syncLiveCameraIso(vHandle)
    val tStage0 = System.nanoTime()
    val modeNow = detectorMode
    val minTracks = minTracksFor60HzKlt(vioMaxTracks)
    val nearLoop = isNearLoopSnapshot()

    // 1. When RaCo is OFF (`XFEAT` — live VIO / laser capture), run 100% pure synchronous NPU
    //    (`XFeat` + `LighterGlue` + `PoseLib`) on EVERY frame with zero interleaved KLT frames
    //    and zero async `vio-npu` warping. Async NPU + KLT interleaving only runs when RaCo is ON
    //    (e.g. Board-Free Laser Calibration).
    var consumedAsyncBatch: DetectedFeatureBatch? = null
    val pendingAsync = readyAsyncNpu.get()
    val maxNpuGapSec = maxNpuRefreshGapSecForHz(targetVioHz)
    if (modeNow == VioDetectorMode.XFEAT) {
        if (pendingAsync != null) readyAsyncNpu.set(null)
    } else if (pendingAsync != null) {
        val validAsync = targetVioHz >= 24 &&
            initialized &&
            pendingAsync.detTimestampSec > 0.0 &&
            pendingAsync.detTimestampSec < timestampSec - 2e-4 &&
            (timestampSec - pendingAsync.detTimestampSec) <= maxNpuGapSec
        readyAsyncNpu.compareAndSet(pendingAsync, null)
        if (validAsync) {
            consumedAsyncBatch = pendingAsync
        }
    }

    // 2. Decide whether this frame runs fast on `vio-vis` without blocking on Hexagon HTP
    //    (RaCo calibration mode only; always false when RaCo is OFF in live VIO / laser capture).
    val nh = npuHandler
    val allowAsyncPipeline = nh != null &&
        shouldPipelineAsyncNpu(
            targetHz = targetVioHz,
            isInitialized = initialized,
            prevTrackedCount = lastSyncedTotalTracks,
            lastNpuTsSec = if (consumedAsyncBatch != null) timestampSec else lastNpuDetectTsSec,
            candidateTsSec = if (consumedAsyncBatch != null) timestampSec + 1e-3 else timestampSec,
            minTracks = minTracks,
            detectorMode = modeNow,
        )
    val canPipelineAsync = consumedAsyncBatch == null && allowAsyncPipeline
    val useFastKltFrame = consumedAsyncBatch == null && (
        canPipelineAsync ||
            shouldUseInterleavedKltFrame(
                targetHz = targetVioHz,
                isInitialized = initialized,
                prevTrackedCount = lastSyncedTotalTracks,
                lastNpuTsSec = lastNpuDetectTsSec,
                candidateTsSec = timestampSec,
                nearLoopSnapshot = nearLoop,
                kltSinceLastNpu = kltStreakSinceNpu,
                minTracks = minTracks,
                detectorMode = modeNow,
            )
        )
    val runSyncNpu = (consumedAsyncBatch == null && !useFastKltFrame)

    // Only use `vio-cam1-ds` overlap on synchronous ~30 ms HTP NPU frames (startup / 30 Hz / reacq);
    // on all 60 Hz pipelined frames (`runSyncNpu == false`, `tFeatMs = 0 ms`), kick `vio-stereo`
    // directly from `PRIME` with zero thread-hop latency.
    val gray0Latch = if (runSyncNpu) java.util.concurrent.CountDownLatch(1) else null
    val gray0HiRef = if (runSyncNpu) java.util.concurrent.atomic.AtomicReference<ByteArray?>(null) else null
    val cam1Exec = cam1DownsampleExec
    val haveCam1 = y1 != null && w1 > 0 && h1 > 0 && y1Stride >= w1
    val cam1Future: java.util.concurrent.Future<ByteArray?>? =
        if (runSyncNpu && cam1Exec != null && !cam1Exec.isShutdown && (haveCam1 || NativeLib.hasSuperVins)) {
            runCatching {
                cam1Exec.submit<ByteArray?> {
                    val g1Hi: ByteArray? = if (haveCam1 && y1 != null) {
                        stripOrResizeToStereoPyr(
                            y1, y1Stride, w1, h1, vioGray1HiPool, stereoPyrW, stereoPyrH,
                            useNative = NativeLib.hasSuperVins,
                        )
                    } else null
                    runCatching { gray0Latch?.await() }
                    val g0Hi = gray0HiRef?.get()
                    if (g0Hi != null && NativeLib.hasSuperVins) {
                        NativeLib.nativeVioPrecomputeStereo(vHandle, g0Hi, g1Hi, timestampSec, false)
                    }
                    g1Hi
                }
            }.getOrNull()
        } else null

    try {
    if (runSyncNpu && NativeLib.hasSuperVins) {
        NativeLib.nativeSetVioVisNpuBusy(true)
    }
    val gray0Hi = try {
        val g0Hi = stripOrResizeToStereoPyr(
            y, yStride, width, height, vioGray0HiPool, stereoPyrW, stereoPyrH,
            useNative = NativeLib.hasSuperVins,
        )
        gray0HiRef?.set(g0Hi)
        g0Hi
    } finally {
        gray0Latch?.countDown()
    }
    val gray1HiSync = if (cam1Future == null && haveCam1 && y1 != null) {
        stripOrResizeToStereoPyr(
            y1, y1Stride, w1, h1, vioGray1HiPool, stereoPyrW, stereoPyrH,
            useNative = NativeLib.hasSuperVins,
        )
    } else null
    if (!runSyncNpu && NativeLib.hasSuperVins) {
        NativeLib.nativeVioPrecomputeStereo(vHandle, gray0Hi, gray1HiSync, timestampSec, true)
    }
    tYConvMs = (System.nanoTime() - tStage0) / 1e6
    if (NativeLib.hasSuperVins && lastObjectScanBox != null && lastObjectScanBoxGateEnabled) {
        NativeLib.nativeVioUpdateScanBoxRoiAt(vHandle, timestampSec)
    }

    // 3. Kick asynchronous `RaCo` + `XFeatDesc` onto `vio-npu` (`BIG_VIO_PRIME`) when idle so the
    //    next replenishment batch computes on Hexagon HTP while `vio-vis` tracks 30/60 Hz uninterrupted.
    //    At 30 Hz (`33.3 ms` frame period), relaunch immediately even on a `consumedAsyncBatch` frame
    //    so <= 33 ms NPU completions deliver ~30 Hz NPU updates while > 33 ms spikes slip in a KLT frame!
    val launchAsyncThisFrame = canPipelineAsync || (allowAsyncPipeline && consumedAsyncBatch != null && targetVioHz < 45)
    if (launchAsyncThisFrame && nh != null && readyAsyncNpu.get() == null) {
        val haveChromaIfNeeded = detectorMode == VioDetectorMode.XFEAT ||
            (u0 != null && v0 != null && u0.isNotEmpty() && v0.isNotEmpty() && uv0Stride > 0 && uv0PixStride > 0)
        if (haveChromaIfNeeded &&
            shouldLaunchAsyncNpuJob(
                npuBusy = npuBusy.get(),
                hasReadyAsync = (readyAsyncNpu.get() != null),
                lastLaunchTsSec = lastAsyncNpuLaunchTsSec,
                candidateTsSec = timestampSec,
            ) &&
            npuBusy.compareAndSet(false, true)
        ) {
            if (npuYPool.size != y.size) npuYPool = ByteArray(y.size)
            System.arraycopy(y, 0, npuYPool, 0, y.size)
            val yCopy = npuYPool
            val uCopy: ByteArray?
            val vCopy: ByteArray?
            if (detectorMode != VioDetectorMode.XFEAT && u0 != null && v0 != null && u0.isNotEmpty() && v0.isNotEmpty()) {
                if (npuUPool.size != u0.size) npuUPool = ByteArray(u0.size)
                if (npuVPool.size != v0.size) npuVPool = ByteArray(v0.size)
                System.arraycopy(u0, 0, npuUPool, 0, u0.size)
                System.arraycopy(v0, 0, npuVPool, 0, v0.size)
                uCopy = npuUPool
                vCopy = npuVPool
            } else {
                uCopy = null
                vCopy = null
            }
            if (NativeLib.hasSuperVins) {
                NativeLib.nativeVioMarkAsyncDetAnchor(vHandle, timestampSec)
            }
            lastAsyncNpuLaunchTsSec = timestampSec
            val posted = nh.post {
                try {
                    if (tracking && sp == sHandle && sHandle != 0L) {
                        val g0NpuHi = stripOrResizeToStereoPyr(
                            yCopy, yStride, width, height, npuGrayHiPool, stereoPyrW, stereoPyrH,
                            useNative = NativeLib.hasSuperVins,
                        )
                        val batch = detectAndMaskFeatures(
                            sHandle = sHandle,
                            y = yCopy, yStride = yStride, width = width, height = height,
                            gray0Hi = g0NpuHi,
                            u0 = uCopy, v0 = vCopy, uv0Stride = uv0Stride, uv0PixStride = uv0PixStride,
                            timestampNs = timestampNs, timestampSec = timestampSec,
                            gray640Scratch = npuGray640Pool,
                        )
                        if (batch != null && tracking) {
                            readyAsyncNpu.set(batch)
                        }
                    }
                } catch (t: Throwable) {
                    Log.w(TAG, "async vio-npu detect failed", t)
                } finally {
                    npuBusy.set(false)
                }
            }
            if (!posted) {
                npuBusy.set(false)
            }
        }
    }

    val kp: FloatArray
    val desc: FloatArray
    val covOut: FloatArray?
    val detTsForFeed: Double
    val frameFeatMs: Double
    val frameMaskMs: Double
    var detLogCount = lastSyncedTotalTracks
    if (consumedAsyncBatch != null) {
        applyDetectedBatchTelemetry(consumedAsyncBatch)
        kp = consumedAsyncBatch.kp
        desc = consumedAsyncBatch.desc
        covOut = consumedAsyncBatch.cov
        detTsForFeed = consumedAsyncBatch.detTimestampSec
        frameFeatMs = 0.0
        frameMaskMs = 0.0
        detLogCount = consumedAsyncBatch.rawDetN
        lastNpuDetectTsSec = timestampSec
        kltStreakSinceNpu = 0
        npuFrameCount++
    } else if (useFastKltFrame) {
        // 60 Hz interleaved frame (~9-11 ms): 0 ms HTP wait on `vio-vis`, tracking at full
        // 1920x1440 on `stereo0` via 480 Hz IMU + 3D world-seeded PyrLK + PoseLib + Stereo + Ceres.
        kp = EMPTY_FLOAT_ARRAY
        desc = EMPTY_FLOAT_ARRAY
        covOut = null
        detTsForFeed = timestampSec
        frameFeatMs = 0.0
        frameMaskMs = 0.0
        kltStreakSinceNpu++
        kltInterleavedCount++
    } else {
        val tSyncFeat0 = System.nanoTime()
        if (NativeLib.hasSuperVins && modeNow == VioDetectorMode.XFEAT) {
            NativeLib.nativeVioSyncTrackPriorsAt(vHandle, timestampSec)
        }
        val batch = detectAndMaskFeatures(
            sHandle = sHandle,
            y = y, yStride = yStride, width = width, height = height,
            gray0Hi = gray0Hi,
            u0 = u0, v0 = v0, uv0Stride = uv0Stride, uv0PixStride = uv0PixStride,
            timestampNs = timestampNs, timestampSec = timestampSec,
            gray640Scratch = vioGray0Pool,
            clearNpuBusyOnExit = false,
            useVisPools = true,
        )
        if (batch == null) {
            tFeatMs = (System.nanoTime() - tSyncFeat0) / 1e6
            if (frameCount % 30 == 0) Log.w(TAG, "detectAndMaskFeatures returned null/insufficient sp=" + sHandle)
            return@synchronized
        }
        applyDetectedBatchTelemetry(batch)
        kp = batch.kp
        desc = batch.desc
        covOut = batch.cov
        detTsForFeed = timestampSec
        frameFeatMs = batch.featMs
        frameMaskMs = batch.maskMs
        detLogCount = batch.rawDetN
        lastNpuDetectTsSec = timestampSec
        kltStreakSinceNpu = 0
        npuFrameCount++
    }
    val curImuTs = lastImuTs
    if (curImuTs > 0.0) {
        val lead = curImuTs - timestampSec
        camOffSum += lead
        camOffMin = minOf(camOffMin, lead)
        camOffN++
    }
    val gray1Hi = if (cam1Future != null) runCatching { cam1Future.get() }.getOrNull() else gray1HiSync
    val tFeed0 = System.nanoTime()
    // When cam0 is VCM autofocus Wide (`stereoVioCamera == null`), pass exact per-frame K0(D)
    // focus-breathing + VCM principal-point shift into C++ frontend/Estimator/PersistentMap/LoopCloser.
    val cam0Corr = resolveCam0FocusCorrection(
        cam0IsAutofocusWide = (stereoVioCamera == null),
        cam0FocusDiopters = cam0FocusDiopters,
        model = focusIntrinsicsModel,
        w = GW,
        h = GH,
    )
    val fed = if (gray1Hi != null) {
        // When cam0 is fixed-focus UW and cam1 is VCM autofocus Wide, pass exact per-frame K1(D)
        // focus breathing + VCM principal-point shift into C++ stereo epipolar/Ceres normalization.
        val cam1Corr = if (stereoVioCamera != null && cam1FocusDiopters.isFinite()) {
            focusIntrinsicsModel?.correctionAt(cam1FocusDiopters.toDouble(), GW, GH)
                ?: FocusIntrinsicsModel.FrameCorrection.IDENTITY
        } else {
            FocusIntrinsicsModel.FrameCorrection.IDENTITY
        }
        val passFullCam1 = haveCam1 && !useFastKltFrame
        NativeLib.nativeVioFeedStereoFrame(
            vHandle, gray0Hi, gray1Hi, timestampSec, cam1DtSec,
            cam0Corr.fxScale, cam0Corr.fyScale, cam0Corr.dCxPx, cam0Corr.dCyPx,
            cam1Corr.fxScale, cam1Corr.fyScale, cam1Corr.dCxPx, cam1Corr.dCyPx,
            cam0ReadoutSec, cam1ReadoutSec,
            kp, desc, covOut,
            if (passFullCam1) y1 else null, if (passFullCam1) y1Stride else 0,
            if (passFullCam1) w1 else 0, if (passFullCam1) h1 else 0,
            detTsForFeed,
        )
    } else {
        NativeLib.nativeVioFeedFrame(
            vHandle, gray0Hi, timestampSec,
            cam0Corr.fxScale, cam0Corr.fyScale, cam0Corr.dCxPx, cam0Corr.dCyPx,
            cam0ReadoutSec, kp, desc, covOut,
            detTsForFeed,
        )
    }
    if (NativeLib.hasSuperVins) {
        NativeLib.nativeSetVioVisNpuBusy(false)
    }
    if (!fed) {
        if (useFastKltFrame) {
            lastNpuDetectTsSec = -1.0
            kltStreakSinceNpu = MAX_INTERLEAVED_KLT_FRAMES_60HZ
        }
        tFeatMs = frameFeatMs
        tMaskMs = frameMaskMs
        tFeedMs = (System.nanoTime() - tFeed0) / 1e6
        return@synchronized
    }
    if (spOverlay && NativeLib.hasSuperVins) {
        val nStable = NativeLib.nativeVioGetStableTrackedKp640(vHandle, 4, stableKpOverlayBuf)
        lastKp = if (nStable > 0) stableKpOverlayBuf.copyOf(nStable * 2) else FloatArray(0)
    } else if (!spOverlay) {
        lastKp = null
    }
    if (hzWinStartSec < 0.0 || timestampSec < hzWinStartSec) {
        hzWinStartSec = timestampSec
        hzWinFrames = 0
    } else {
        hzWinFrames++
        val winDt = timestampSec - hzWinStartSec
        if (winDt >= 1.0) {
            val instHz = hzWinFrames / winDt
            measuredVisualHz = if (measuredVisualHz > 1.0) 0.5 * measuredVisualHz + 0.5 * instHz else instHz
            hzWinStartSec = timestampSec
            hzWinFrames = 0
        }
    }
    lastVisualFrameTs = timestampSec
    val now = NativeLib.nativeVioInitialized(vHandle)
    if (now != initialized) {
        initialized = now
        initializedAtMs = if (now) android.os.SystemClock.elapsedRealtime() else 0L
        if (!now) {
            readyAsyncNpu.set(null)
            lastAsyncNpuLaunchTsSec = -1.0
            localMapBaLocked = false
            baLockedKfCount = 0
            baLockedPointCount = 0
            resetOdometer()
        }
        Log.i(TAG, "VIO initialized=" + now)
    }
    if (now && NativeLib.nativeVioGetState(vHandle, stPos, stVel, stBg, stBa, stQuat)) {
        lastSpeedMps = Math.sqrt(stVel[0] * stVel[0] + stVel[1] * stVel[1] + stVel[2] * stVel[2])
    }
    if (NativeLib.hasSuperVins && NativeLib.nativeVioGetObjectGateStats(vHandle, objGateStatsBuf)) {
        lastSyncedTotalTracks = objGateStatsBuf[1].coerceAtLeast(0)
        val active3d = objGateStatsBuf[3] != 0
        object3DGateActive = active3d
        object3DGateDemoted = objGateStatsBuf[2]
        if (active3d) {
            userTrackRoiInCount = objGateStatsBuf[0]
            userTrackRoiTotalCount = objGateStatsBuf[1]
        }
    }
    refreshDiagnostics()
    if (now && frameCount % 10 == 0 && NativeLib.nativeVioGetLoopStatus(vHandle, loopStatusBuf)) {
        loopClosureEnabled = loopStatusBuf[0] > 0.5f
        loopAnchorCount = loopStatusBuf[1].toInt()
        loopClosureCount = loopStatusBuf[2].toInt()
        loopLastInliers = loopStatusBuf[3].toInt()
        loopDriftMm = loopStatusBuf[4]
        loopDriftYawDeg = loopStatusBuf[5]
        if (NativeLib.nativeVioGetPreScanBaLockStatus(vHandle, baLockStatusBuf)) {
            val kfs = baLockStatusBuf[0].coerceAtLeast(0)
            val pts = baLockStatusBuf[1].coerceAtLeast(0)
            baLockedKfCount = kfs
            baLockedPointCount = pts
            localMapBaLocked = kfs > 0
        }
    }
    tFeatMs = frameFeatMs
    tMaskMs = frameMaskMs
    val nowEndNs = System.nanoTime()
    tFeedMs = (nowEndNs - tFeed0) / 1e6
    if (NativeLib.hasSuperVins) {
        NativeLib.nativeAdpfReportVisualFrameNs(nowEndNs - tStage0)
    }
    frameCount++
    if (frameCount % 60 == 0) {
        val ok = NativeLib.nativeVioGetState(vHandle, stPos, stVel, stBg, stBa, stQuat)
        val ns = statSamples.coerceAtLeast(1).toDouble()
        Log.i(TAG, "VIOSTAGE ok=" + ok +
            " p=%.3f,%.3f,%.3f v=%.3f,%.3f,%.3f |v|=%.3f bg=%.4f,%.4f,%.4f ba=%.4f,%.4f,%.4f".format(
                stPos[0], stPos[1], stPos[2], stVel[0], stVel[1], stVel[2],
                Math.sqrt(stVel[0]*stVel[0]+stVel[1]*stVel[1]+stVel[2]*stVel[2]),
                stBg[0], stBg[1], stBg[2], stBa[0], stBa[1], stBa[2]) +
            " evA=" + imuAccelEvents + " evG=" + imuGyroEvents + " fed=" + imuFed +
            " rej=" + imuRejected + " dt=%.2fms aStale=%.2fms gStale=%.2fms staleMax=%.2fms gyro=%.1f/%.1fdeg imuAheadAtSubmit(mean/min)=%.1f/%.1fms".format(
                feedDtSum / ns * 1000.0, accelStaleSum / ns * 1000.0, gyroStaleSum / ns * 1000.0, staleMax * 1000.0,
                Math.toDegrees(gyroSum / ns), Math.toDegrees(gyroMax),
                if (camOffN > 0) camOffSum / camOffN * 1000.0 else 0.0,
                (if (camOffN > 0) camOffMin * 1000.0 else 0.0)) +
            (if (cam0FocusDiopters.isFinite()) " af0D=%.2f".format(java.util.Locale.US, cam0FocusDiopters) else "") +
            if (cam1FocusDiopters.isFinite()) " afD=%.2f".format(java.util.Locale.US, cam1FocusDiopters) else "")
        accelStaleSum = 0.0; gyroStaleSum = 0.0; staleMax = 0.0
        feedDtSum = 0.0; lastFedTs = 0.0; statSamples = 0; imuRejected = 0
        gyroSum = 0.0; gyroMax = 0.0; camOffSum = 0.0; camOffMin = Double.POSITIVE_INFINITY; camOffN = 0
    }
    if (frameCount % 60 == 0) {
        Log.i(TAG, "VIO frames=" + frameCount + " init=" + initialized + " features=" + detLogCount +
            " hz=" + String.format(java.util.Locale.US, "%.1f/%d", measuredVisualHz, targetVioHz) +
            " npu=" + npuFrameCount + " klt=" + kltInterleavedCount +
            " rescued=" + pendingRescueCount +
            " imu: accelEv=" + imuAccelEvents + " gyroEv=" + imuGyroEvents + " fed=" + imuFed +
            " reversed=" + imuRejected + " |a|=" + String.format(java.util.Locale.US, "%.2f", lastAccelNorm))
        if (initialized) {
            if (npuFrameCount >= 120 && kltInterleavedCount == 0 && measuredVisualHz < targetVioHz * 0.78) {
                ScanFlightLog.failRateLimited(
                    key = "vio_klt_zero",
                    subsys = "VIO",
                    message = "VIO running NPU-only (klt=0, npu=$npuFrameCount): %.1f/%dHz feats=$detLogCount".format(
                        java.util.Locale.US, measuredVisualHz, targetVioHz,
                    ),
                    level = ScanFlightLog.Level.WARN,
                    intervalMs = 10_000L,
                    updateStatus = ScanFlightLog.State.WARN,
                )
            } else if (measuredVisualHz > 1.0 && measuredVisualHz < targetVioHz * 0.65) {
                ScanFlightLog.failRateLimited(
                    key = "vio_low_hz",
                    subsys = "VIO",
                    message = "VIO rate degraded: %.1f/%dHz (npu=$npuFrameCount klt=$kltInterleavedCount feats=$detLogCount)".format(
                        java.util.Locale.US, measuredVisualHz, targetVioHz,
                    ),
                    level = ScanFlightLog.Level.WARN,
                    intervalMs = 10_000L,
                    updateStatus = ScanFlightLog.State.WARN,
                )
            } else {
                ScanFlightLog.recover("vio_klt_zero", "VIO", "VIO healthy %.1f/%dHz (klt=$kltInterleavedCount)".format(java.util.Locale.US, measuredVisualHz, targetVioHz))
                ScanFlightLog.recover("vio_low_hz", "VIO", "VIO healthy %.1f/%dHz".format(java.util.Locale.US, measuredVisualHz, targetVioHz))
            }
        }
    }
    } finally {
        if (NativeLib.hasSuperVins) {
            NativeLib.nativeSetVioVisNpuBusy(false)
        }
        gray0Latch?.countDown()
        if (cam1Future != null && !cam1Future.isDone) {
            runCatching { cam1Future.get() }
        }
    }
}
