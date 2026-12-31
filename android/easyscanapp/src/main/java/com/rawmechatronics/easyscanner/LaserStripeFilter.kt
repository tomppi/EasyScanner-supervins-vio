package com.rawmechatronics.easyscanner

import java.nio.ByteBuffer
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Narrow-ridge laser stripe verifier.
 *
 * The raw hue/chroma stripe detector can fire false positives on warm indoor objects (wood,
 * beige fabric, skin, red/orange objects, or colored edges) when no physical laser is shining.
 * A real laser stripe is a bright, narrow ridge (2–8 px wide) that stands out sharply above
 * BOTH outer shoulders perpendicular to the stripe, whereas flat colored surfaces and color
 * step edges remain high on at least one shoulder.
 */
object LaserStripeFilter {

    data class YuvPlanes(
        val width: Int,
        val height: Int,
        val y: ByteBuffer,
        val yStride: Int,
        val u: ByteBuffer,
        val v: ByteBuffer,
        val uvStride: Int,
        val uvPixelStride: Int,
    )

    data class Verdict(
        val accepted: Boolean,
        val passedPoints: Int,
        val totalPoints: Int,
    )

    data class FilterDiag(
        val raw: Int = 0,
        val ridgePass: Int = 0,
        val afterSeg: Int = 0,
        val kept: Int = 0,
        val fEdge: Int = 0,
        val fSatHalo: Int = 0,
        val fCore: Int = 0,
        val fPeak: Int = 0,
        val fInk: Int = 0,
        val fShoulder: Int = 0,
        val fBand: Int = 0,
    ) {
        fun compact(): String =
            "raw=$raw ridge=$ridgePass seg=$afterSeg kept=$kept drop(edge=$fEdge,halo=$fSatHalo,core=$fCore,pk=$fPeak,ink=$fInk,sh=$fShoulder,band=$fBand)"
    }

    @Volatile
    var lastDiag: FilterDiag = FilterDiag()
        private set

    @Volatile
    var lastGpuFailed: Boolean = false
        private set

    /**
     * Samples a compact `(R,G,B,Y)` cross-section along `(nx, ny)` around `(px, py)` for 1 Hz
     * diagnostic logging. Called only once per second; never on the hot 60 Hz path.
     */
    fun sampleCrossSection(planes: YuvPlanes, px: Float, py: Float, nx: Float, ny: Float): String {
        if (planes.width < 16 || planes.height < 16 || !px.isFinite() || !py.isFinite()) return "none"
        val offsets = intArrayOf(-32, -20, -12, -6, 0, 6, 12, 20, 32)
        val sb = StringBuilder(160)
        sb.append("@(").append(px.roundToInt()).append(',').append(py.roundToInt()).append(")")
        for (d in offsets) {
            val sx = (px + nx * d).roundToInt().coerceIn(0, planes.width - 1)
            val sy = (py + ny * d).roundToInt().coerceIn(0, planes.height - 1)
            val rgb = sampleRgb(planes, sx, sy)
            val yv = (rgb ushr 24) and 0xff
            val r = (rgb ushr 16) and 0xff
            val g = (rgb ushr 8) and 0xff
            val b = rgb and 0xff
            sb.append(' ').append(d).append(':').append(r).append(',').append(g).append(',').append(b).append('/').append(yv)
        }
        return sb.toString()
    }

    /**
     * When `LASER_RAW` is empty, probes the center row for the strongest green/white peak and
     * returns its horizontal cross-section so 1 Hz logs expose the real sensor profile even on misses.
     */
    fun sampleCenterRowPeak(planes: YuvPlanes, color: String): String {
        if (planes.width < 32 || planes.height < 16) return "none"
        val py = planes.height / 2
        val isGreen = color.equals("green", ignoreCase = true)
        var bestX = planes.width / 2
        var bestScore = -1
        var x = 0
        while (x < planes.width) {
            val rgb = sampleRgb(planes, x, py)
            val yv = (rgb ushr 24) and 0xff
            val r = (rgb ushr 16) and 0xff
            val g = (rgb ushr 8) and 0xff
            val b = rgb and 0xff
            val excess = if (isGreen) (g * 2 - r - b) else (r * 2 - g - b)
            val score = max(excess, if (yv >= 235 && (if (isGreen) g else r) >= 245) yv else 0)
            if (score > bestScore) {
                bestScore = score
                bestX = x
            }
            x += 2
        }
        return sampleCrossSection(planes, bestX.toFloat(), py.toFloat(), 1f, 0f)
    }

    /**
     * Verifies `LASER_RAW` points in [result] against the live YUV frame per-point (with
     * local continuity bridging across 1–2 px texture/edge notches). Clean narrow-ridge
     * segments are kept while background false-positive segments are stripped from
     * `LASER_RAW`, `LASER_IN`, `LASER_OUT`, and `LASER_CAM`. If fewer than [MIN_PASS_POINTS]
     * survive overall, all laser layers are cleared.
     */
    private val hiResDiagTl = ThreadLocal.withInitial { IntArray(13) }

    fun filterInPlace(
        result: FrameResult,
        planes: YuvPlanes,
        color: String,
        skipSpatialBand: Boolean = false,
        dist: DoubleArray? = null,
    ): Verdict {
        // High-resolution (> 2048, e.g. 4000x3000) fused native fast path: runs VRAM-fused GPU
        // ridge + bridging + contiguous-run + spatial-band + O(N) layer compaction in ONE JNI call
        // with zero per-frame Kotlin array allocations (0-ULP bit-exact).
        // Lower resolutions (<= 2048, e.g. 1920x1440) stay 100% on the confirmed path below.
        if (max(planes.width, planes.height) > HIGH_RES_LASER_OPT_MIN_DIM &&
            hasNativeRidgeFilter &&
            planes.y.isDirect && planes.u.isDirect && planes.v.isDirect &&
            result.length >= FrameResult.H.LEN
        ) {
            val mode = when (color.lowercase()) {
                "green" -> MODE_GREEN
                "auto" -> MODE_AUTO
                else -> MODE_RED
            }
            val diag = hiResDiagTl.get()!!
            val fusedOk = try {
                NativeLib.nativeFilterLaserRidgeAndCompactHi(
                    result.data, result.length,
                    planes.y, planes.u, planes.v,
                    planes.y.limit(), min(planes.u.limit(), planes.v.limit()),
                    planes.width, planes.height, planes.yStride, planes.uvStride, planes.uvPixelStride,
                    mode, skipSpatialBand, dist, diag,
                )
            } catch (_: UnsatisfiedLinkError) {
                false
            }
            if (fusedOk) {
                lastGpuFailed = false
                val accepted = diag[0] == 1
                val newLen = diag[1]
                val raw = diag[2]
                val kept = diag[5]
                lastDiag = FilterDiag(
                    raw = raw,
                    ridgePass = diag[3],
                    afterSeg = diag[4],
                    kept = kept,
                    fEdge = diag[6],
                    fSatHalo = diag[7],
                    fCore = diag[8],
                    fPeak = diag[9],
                    fInk = diag[10],
                    fShoulder = diag[11],
                    fBand = diag[12],
                )
                if (raw > 0) {
                    ScanFlightLog.recover("kt_ridge_native", "LASER_RIDGE", "Vulkan ridge filter active (count=$raw)")
                    ScanFlightLog.recover("kt_ridge_nondirect", "LASER_RIDGE", "Vulkan ridge filter active")
                }
                if (!accepted) {
                    result.clearLaserLayers()
                    return Verdict(false, kept, raw)
                }
                result.length = newLen
                return Verdict(true, kept, raw)
            }
        }
        var rawOffset = -1
        var rawCount = 0
        var hasAnyLaser = false
        var hasInOrOut = false
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
                hasAnyLaser = true
            } else if (kind == FrameResult.Layer.LASER_IN || kind == FrameResult.Layer.LASER_OUT) {
                if (count > 0) {
                    hasAnyLaser = true
                    hasInOrOut = true
                }
            } else if (kind == FrameResult.Layer.LASER_CAM || kind == FrameResult.Layer.LASER_FIT) {
                if (count > 0) hasAnyLaser = true
            }
        }
        if (!hasAnyLaser) {
            lastDiag = FilterDiag()
            lastGpuFailed = false
            return Verdict(true, 0, 0)
        }
        if (rawOffset < 0 || rawCount < MIN_PASS_POINTS) {
            lastDiag = FilterDiag(raw = rawCount)
            lastGpuFailed = false
            result.clearLaserLayers()
            return Verdict(false, 0, rawCount)
        }

        val keep = computeKeepMask(result.data, rawOffset, rawCount, planes, color, skipSpatialBand)
        var keptCount = 0
        for (k in keep) if (k) keptCount++
        if (keptCount < MIN_PASS_POINTS) {
            result.clearLaserLayers()
            return Verdict(false, keptCount, rawCount)
        }
        if (keptCount < rawCount || hasInOrOut) {
            compactLaserLayers(result, rawOffset, rawCount, keep, keptCount, dist)
        }
        return Verdict(true, keptCount, rawCount)
    }

    /** Evaluates narrow-ridge validity for every point in `coords[offset .. offset + count*2)`. */
    fun computeKeepMask(
        coords: FloatArray,
        offset: Int,
        count: Int,
        planes: YuvPlanes,
        color: String,
        skipSpatialBand: Boolean = false,
    ): BooleanArray {
        val rawPass = BooleanArray(count)
        if (count < MIN_PASS_POINTS || planes.width < 16 || planes.height < 16) return rawPass
        val mode = when (color.lowercase()) {
            "green" -> MODE_GREEN
            "auto" -> MODE_AUTO
            else -> MODE_RED
        }
        val scale = (max(planes.width, planes.height) / 960f).coerceAtLeast(0.6f)
        val coreOff = max(1, (1.5f * scale).roundToInt())
        val midDist = max(2, (2.5f * scale).roundToInt())
        val shDist = max(4, (6.5f * scale).roundToInt())
        val shOuter = shDist + max(3, (4.5f * scale).roundToInt())
        val minSegPts = max(8, (14f * scale).roundToInt()).coerceAtMost(24)
        val minSegSpan = min(MIN_STRIPE_SPAN_PX * scale, 48f)
        val maxSegGap2 = (16f * scale) * (16f * scale)

        var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
        for (i in 0 until count) {
            val px = coords[offset + i * 2]
            val py = coords[offset + i * 2 + 1]
            if (px < minX) minX = px; if (px > maxX) maxX = px
            if (py < minY) minY = py; if (py > maxY) maxY = py
        }
        val globalNx = if ((maxX - minX) >= (maxY - minY)) 0f else 1f
        val globalNy = if ((maxX - minX) >= (maxY - minY)) 1f else 0f

        var ridgePassCount = 0
        var fEdge = 0
        var fSatHalo = 0
        var fCore = 0
        var fPeak = 0
        var fInk = 0
        var fShoulder = 0

        var usedNative = false
        lastGpuFailed = false
        if (hasNativeRidgeFilter) {
            if (!planes.y.isDirect || !planes.u.isDirect || !planes.v.isDirect) {
                lastGpuFailed = true
                android.util.Log.e(
                    "LaserStripeFilter",
                    "GpuLaserRidge FAILED: non-direct YUV planes (count=$count) — CPU fallback disabled!",
                )
                ScanFlightLog.failRateLimited(
                    key = "kt_ridge_nondirect",
                    subsys = "LASER_RIDGE",
                    message = "GpuLaserRidge FAILED: non-direct YUV planes (count=$count)",
                )
                return rawPass
            }
            val codes = ByteArray(count)
            usedNative = NativeLib.nativeClassifyLaserRidgePoints(
                planes.y, planes.u, planes.v,
                planes.y.limit(), min(planes.u.limit(), planes.v.limit()),
                planes.width, planes.height, planes.yStride, planes.uvStride, planes.uvPixelStride,
                coords, offset, count,
                mode,
                codes,
            )
            if (!usedNative) {
                lastGpuFailed = true
                android.util.Log.e(
                    "LaserStripeFilter",
                    "GpuLaserRidge FAILED in native Vulkan path (count=$count) — CPU fallback disabled!",
                )
                ScanFlightLog.failRateLimited(
                    key = "kt_ridge_native",
                    subsys = "LASER_RIDGE",
                    message = "GpuLaserRidge FAILED in native Vulkan path (count=$count)",
                )
                return rawPass
            }
            ScanFlightLog.recover("kt_ridge_native", "LASER_RIDGE", "Vulkan ridge filter active (count=$count)")
            ScanFlightLog.recover("kt_ridge_nondirect", "LASER_RIDGE", "Vulkan ridge filter active")
            for (i in 0 until count) {
                when (codes[i].toInt()) {
                    RIDGE_PASS -> { rawPass[i] = true; ridgePassCount++ }
                    FAIL_EDGE -> fEdge++
                    FAIL_SAT_HALO -> fSatHalo++
                    FAIL_CORE -> fCore++
                    FAIL_PEAK -> fPeak++
                    FAIL_SUB_INK -> fInk++
                    FAIL_SHOULDER -> fShoulder++
                }
            }
        }

        if (!hasNativeRidgeFilter) {
            for (i in 0 until count) {
                val px = coords[offset + i * 2]
                val py = coords[offset + i * 2 + 1]
                if (!px.isFinite() || !py.isFinite()) continue
                var i0 = i
                for (k in 1..3) {
                    val prev = i - k
                    if (prev < 0) break
                    val dx = coords[offset + prev * 2] - coords[offset + (prev + 1) * 2]
                    val dy = coords[offset + prev * 2 + 1] - coords[offset + (prev + 1) * 2 + 1]
                    if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > maxSegGap2) break
                    i0 = prev
                }
                var i1 = i
                for (k in 1..3) {
                    val next = i + k
                    if (next >= count) break
                    val dx = coords[offset + next * 2] - coords[offset + (next - 1) * 2]
                    val dy = coords[offset + next * 2 + 1] - coords[offset + (next - 1) * 2 + 1]
                    if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > maxSegGap2) break
                    i1 = next
                }
                val tx = coords[offset + i1 * 2] - coords[offset + i0 * 2]
                val ty = coords[offset + i1 * 2 + 1] - coords[offset + i0 * 2 + 1]
                val tlen = hypot(tx.toDouble(), ty.toDouble()).toFloat()
                val nx: Float
                val ny: Float
                if (tlen > 2f) {
                    nx = -ty / tlen
                    ny = tx / tlen
                } else {
                    nx = globalNx
                    ny = globalNy
                }
                when (classifyRidgePoint(planes, px, py, nx, ny, coreOff, midDist, shDist, shOuter, mode)) {
                    RIDGE_PASS -> { rawPass[i] = true; ridgePassCount++ }
                    FAIL_EDGE -> fEdge++
                    FAIL_SAT_HALO -> fSatHalo++
                    FAIL_CORE -> fCore++
                    FAIL_PEAK -> fPeak++
                    FAIL_SUB_INK -> fInk++
                    else -> fShoulder++
                }
            }
        }

        // Bridge 1–2 px dropouts inside a contiguous passing laser chain (e.g. crossing a sharp
        // texture edge) while keeping genuinely isolated false-positive segments rejected.
        val bridgeMaxDist2 = (10f * scale) * (10f * scale)
        val keep = rawPass.copyOf()
        for (i in 1 until count - 1) {
            if (keep[i]) continue
            val px = coords[offset + i * 2]
            val py = coords[offset + i * 2 + 1]
            if (!px.isFinite() || !py.isFinite()) continue
            var leftOk = false
            for (k in 1..2) {
                val j = i - k
                if (j >= 0 && rawPass[j]) {
                    val dx = px - coords[offset + j * 2]
                    val dy = py - coords[offset + j * 2 + 1]
                    if (dx * dx + dy * dy <= bridgeMaxDist2) { leftOk = true; break }
                }
            }
            if (!leftOk) continue
            for (k in 1..2) {
                val j = i + k
                if (j < count && rawPass[j]) {
                    val dx = px - coords[offset + j * 2]
                    val dy = py - coords[offset + j * 2 + 1]
                    if (dx * dx + dy * dy <= bridgeMaxDist2) { keep[i] = true; break }
                }
            }
        }

        // Contiguous ridge-run filter: keep only genuine continuous laser segments (>= minSegPts
        // and >= minSegSpan px), stripping tiny scattered sticker/corner fragments that would
        // otherwise add up across unrelated objects in the frame.
        val segKeep = BooleanArray(count)
        val runIdx = IntArray(count)
        var runLen = 0
        fun flushRun() {
            if (runLen >= minSegPts) {
                var rx0 = Float.POSITIVE_INFINITY; var rx1 = Float.NEGATIVE_INFINITY
                var ry0 = Float.POSITIVE_INFINITY; var ry1 = Float.NEGATIVE_INFINITY
                for (r in 0 until runLen) {
                    val idx = runIdx[r]
                    val x = coords[offset + idx * 2]
                    val y = coords[offset + idx * 2 + 1]
                    if (x < rx0) rx0 = x; if (x > rx1) rx1 = x
                    if (y < ry0) ry0 = y; if (y > ry1) ry1 = y
                }
                if (max(rx1 - rx0, ry1 - ry0) >= minSegSpan) {
                    for (r in 0 until runLen) segKeep[runIdx[r]] = true
                }
            }
            runLen = 0
        }
        for (i in 0 until count) {
            if (!keep[i]) continue
            if (runLen > 0) {
                val prev = runIdx[runLen - 1]
                val dx = coords[offset + i * 2] - coords[offset + prev * 2]
                val dy = coords[offset + i * 2 + 1] - coords[offset + prev * 2 + 1]
                if (dx * dx + dy * dy > maxSegGap2) flushRun()
            }
            runIdx[runLen++] = i
        }
        flushRun()
        System.arraycopy(segKeep, 0, keep, 0, count)

        // Spatial single-stripe coherence: reject detached red blobs/LEDs/logos far from the
        // dominant laser line, and require minimum major-axis elongation so small red spots fail.
        var keptN = 0
        var kMinX = Float.POSITIVE_INFINITY; var kMaxX = Float.NEGATIVE_INFINITY
        var kMinY = Float.POSITIVE_INFINITY; var kMaxY = Float.NEGATIVE_INFINITY
        for (i in 0 until count) {
            if (!keep[i]) continue
            val px = coords[offset + i * 2]; val py = coords[offset + i * 2 + 1]
            if (px < kMinX) kMinX = px; if (px > kMaxX) kMaxX = px
            if (py < kMinY) kMinY = py; if (py > kMaxY) kMaxY = py
            keptN++
        }
        if (keptN < MIN_PASS_POINTS) {
            keep.fill(false)
            lastDiag = FilterDiag(count, ridgePassCount, keptN, 0, fEdge, fSatHalo, fCore, fPeak, fInk, fShoulder, 0)
            return keep
        }
        val horizontal = (kMaxX - kMinX) >= (kMaxY - kMinY)
        val majorSpan = if (horizontal) (kMaxX - kMinX) else (kMaxY - kMinY)
        if (majorSpan < minSegSpan) {
            keep.fill(false)
            lastDiag = FilterDiag(count, ridgePassCount, keptN, 0, fEdge, fSatHalo, fCore, fPeak, fInk, fShoulder, keptN)
            return keep
        }
        // When a 3D Scan Box is active, the 3D box itself strictly excludes the room — keep 100%
        // of every verified laser ridge pixel across the entire frame with no spatial band cap!
        if (skipSpatialBand) {
            lastDiag = FilterDiag(count, ridgePassCount, keptN, keptN, fEdge, fSatHalo, fCore, fPeak, fInk, fShoulder, 0)
            return keep
        }
        // Find densest minor-axis band: ±220 px * scale preserves large multi-object 3D depth jumps
        // (e.g. 15 cm foreground + 40 cm background = ~160 px triangulation parallax shift) while
        // still rejecting distant unrelated red objects/LEDs on the opposite edge of the frame.
        val minorVals = FloatArray(keptN)
        var w = 0
        for (i in 0 until count) {
            if (keep[i]) minorVals[w++] = if (horizontal) coords[offset + i * 2 + 1] else coords[offset + i * 2]
        }
        minorVals.sort()
        val bandHalf = 220f * scale
        var bestCount = 0
        var bestCenter = minorVals[keptN / 2]
        var rIdx = 0
        for (lIdx in 0 until keptN) {
            val lo = minorVals[lIdx]
            val hi = lo + bandHalf * 2f
            while (rIdx < keptN && minorVals[rIdx] <= hi) rIdx++
            if (rIdx - lIdx > bestCount) {
                bestCount = rIdx - lIdx
                bestCenter = minorVals[(lIdx + rIdx) / 2]
            }
        }
        var postSpanMin = Float.POSITIVE_INFINITY
        var postSpanMax = Float.NEGATIVE_INFINITY
        var finalKept = 0
        var fBand = 0
        for (i in 0 until count) {
            if (!keep[i]) continue
            val minor = if (horizontal) coords[offset + i * 2 + 1] else coords[offset + i * 2]
            if (abs(minor - bestCenter) > bandHalf) {
                keep[i] = false
                fBand++
            } else {
                val major = if (horizontal) coords[offset + i * 2] else coords[offset + i * 2 + 1]
                if (major < postSpanMin) postSpanMin = major
                if (major > postSpanMax) postSpanMax = major
                finalKept++
            }
        }
        if (finalKept < MIN_PASS_POINTS || (postSpanMax - postSpanMin) < minSegSpan) {
            keep.fill(false)
            fBand = keptN
            finalKept = 0
        }
        lastDiag = FilterDiag(count, ridgePassCount, keptN, finalKept, fEdge, fSatHalo, fCore, fPeak, fInk, fShoulder, fBand)
        return keep
    }

    /**
     * Resolution gate separating the confirmed `<= 2048` (`1920x1440` and below) laser compaction
     * code from the bit-exact high-resolution (`4000x3000` / `4080x3060`) O(N) spatial hash grid.
     */
    private const val HIGH_RES_LASER_OPT_MIN_DIM = 2048

    private class KeptSpatialGrid2Px {
        private var mask = 0
        private var head = IntArray(0)
        private var next = IntArray(0)

        private fun hashCell(cx: Int, cy: Int): Int =
            (cx * 73856093) xor (cy * 19349663)

        fun build(kx: FloatArray, ky: FloatArray, kCount: Int) {
            var cap = 64
            val need = max(64, kCount * 2)
            while (cap < need) cap = cap shl 1
            mask = cap - 1
            if (head.size < cap) head = IntArray(cap)
            head.fill(-1, 0, cap)
            if (next.size < kCount) next = IntArray(kCount)
            for (j in kCount - 1 downTo 0) {
                val x = kx[j]
                val y = ky[j]
                if (!x.isFinite() || !y.isFinite()) {
                    next[j] = -1
                    continue
                }
                val cx = kotlin.math.floor(x * 0.25f).toInt()
                val cy = kotlin.math.floor(y * 0.25f).toInt()
                val slot = hashCell(cx, cy) and mask
                next[j] = head[slot]
                head[slot] = j
            }
        }

        fun findNear(kx: FloatArray, ky: FloatArray, x: Float, y: Float, dist2: Float): Int {
            if (!x.isFinite() || !y.isFinite()) return -1
            val cx = kotlin.math.floor(x * 0.25f).toInt()
            val cy = kotlin.math.floor(y * 0.25f).toInt()
            for (dy in -1..1) {
                for (dx in -1..1) {
                    var j = head[hashCell(cx + dx, cy + dy) and mask]
                    while (j >= 0) {
                        val ddx = x - kx[j]
                        val ddy = y - ky[j]
                        if (ddx * ddx + ddy * ddy <= dist2) return j
                        j = next[j]
                    }
                }
            }
            return -1
        }

        fun findNearestUnused(
            kx: FloatArray,
            ky: FloatArray,
            used: BooleanArray,
            x: Float,
            y: Float,
            dist2: Float,
        ): Int {
            if (!x.isFinite() || !y.isFinite()) return -1
            val cx = kotlin.math.floor(x * 0.25f).toInt()
            val cy = kotlin.math.floor(y * 0.25f).toInt()
            var bestIdx = -1
            var bestD2 = dist2
            for (dy in -1..1) {
                for (dx in -1..1) {
                    var j = head[hashCell(cx + dx, cy + dy) and mask]
                    while (j >= 0) {
                        if (!used[j]) {
                            val ddx = x - kx[j]
                            val ddy = y - ky[j]
                            val d2 = ddx * ddx + ddy * ddy
                            if (d2 < bestD2 || (d2 == bestD2 && (bestIdx < 0 || j < bestIdx))) {
                                bestD2 = d2
                                bestIdx = j
                            }
                        }
                        j = next[j]
                    }
                }
            }
            return bestIdx
        }
    }

    private val highResGridTl = ThreadLocal.withInitial { KeptSpatialGrid2Px() }

    /**
     * Compacts `LASER_RAW`, `LASER_IN`, `LASER_OUT`, `LASER_FIT`, and `LASER_CAM` layers in-place
     * to keep only points passing [keep], and emits `LASER_RAW` strictly before any `LASER_IN` /
     * `LASER_OUT` layer so downstream consumers never read unfiltered `LASER_IN`.
     */
    internal fun compactLaserLayers(
        r: FrameResult,
        rawOffset: Int,
        rawCount: Int,
        keep: BooleanArray,
        keptRawCount: Int,
        dist: DoubleArray? = null,
    ) {
        // Snapshot kept 2D pixel positions in case LASER_CAM / LASER_IN / LASER_OUT counts differ from LASER_RAW.
        val keptX = FloatArray(keptRawCount)
        val keptY = FloatArray(keptRawCount)
        var kw = 0
        for (i in 0 until rawCount) {
            if (keep[i]) {
                keptX[kw] = r.data[rawOffset + i * 2]
                keptY[kw] = r.data[rawOffset + i * 2 + 1]
                kw++
            }
        }
        val frameW = if (r.length >= FrameResult.H.LEN) r[FrameResult.H.FRAME_W].toInt() else 0
        val frameH = if (r.length >= FrameResult.H.LEN) r[FrameResult.H.FRAME_H].toInt() else 0
        val useHighResGrid = max(frameW, frameH) > HIGH_RES_LASER_OPT_MIN_DIM && keptRawCount > 0
        val highResGrid = if (useHighResGrid) {
            highResGridTl.get()!!.also { it.build(keptX, keptY, keptRawCount) }
        } else null
        val fx = r[FrameResult.H.FX]
        val fy = r[FrameResult.H.FY]
        val cx = r[FrameResult.H.CX]
        val cy = r[FrameResult.H.CY]
        val hasK = fx > 10f && fy > 10f
        val stripFit = keptRawCount < rawCount

        var inBuf = FloatArray(0)
        var inCount = 0
        var outBuf = FloatArray(0)
        var outCount = 0

        var read = FrameResult.H.LEN
        var write = FrameResult.H.LEN
        val data = r.data
        while (read + 3 <= r.length) {
            val kind = data[read].toInt()
            val stride = data[read + 1].toInt()
            val count = data[read + 2].toInt()
            val total = 3 + stride * count
            val srcBase = read + 3
            if (kind == FrameResult.Layer.LASER_RAW) {
                // Emitted below strictly before any LASER_IN / LASER_OUT layer.
            } else if (kind == FrameResult.Layer.LASER_IN) {
                if (stride == 2 && count > 0 && keptRawCount > 0) {
                    val req = (inCount + count) * 2
                    if (inBuf.size < req) inBuf = inBuf.copyOf(max(req, inBuf.size * 2))
                    var hintIn = 0
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        val hit = if (highResGrid != null) {
                            highResGrid.findNear(keptX, keptY, px, py, 4f)
                        } else {
                            findNearKeptPoint(keptX, keptY, keptRawCount, px, py, 4f, hintIn)
                        }
                        if (hit >= 0) {
                            hintIn = hit
                            inBuf[inCount * 2] = px
                            inBuf[inCount * 2 + 1] = py
                            inCount++
                        }
                    }
                }
            } else if (kind == FrameResult.Layer.LASER_OUT) {
                if (stride == 2 && count > 0 && keptRawCount > 0) {
                    val req = (outCount + count) * 2
                    if (outBuf.size < req) outBuf = outBuf.copyOf(max(req, outBuf.size * 2))
                    var hintOut = 0
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        val hit = if (highResGrid != null) {
                            highResGrid.findNear(keptX, keptY, px, py, 4f)
                        } else {
                            findNearKeptPoint(keptX, keptY, keptRawCount, px, py, 4f, hintOut)
                        }
                        if (hit >= 0) {
                            hintOut = hit
                            outBuf[outCount * 2] = px
                            outBuf[outCount * 2 + 1] = py
                            outCount++
                        }
                    }
                }
            } else if (kind == FrameResult.Layer.LASER_FIT) {
                if (!stripFit) {
                    if (write != read) System.arraycopy(data, read, data, write, total)
                    write += total
                }
            } else if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0) {
                val headerWrite = write
                data[write++] = kind.toFloat()
                data[write++] = stride.toFloat()
                write++
                var kept = 0
                if (keptRawCount <= 0) {
                    // All raw points were rejected — drop all LASER_CAM points unconditionally.
                } else if (count == rawCount) {
                    for (i in 0 until count) {
                        if (!keep[i]) continue
                        val off = srcBase + i * 3
                        data[write++] = data[off]
                        data[write++] = data[off + 1]
                        data[write++] = data[off + 2]
                        kept++
                    }
                } else if (hasK) {
                    val k1 = dist?.getOrElse(0) { 0.0 } ?: 0.0
                    val k2 = dist?.getOrElse(1) { 0.0 } ?: 0.0
                    val p1 = dist?.getOrElse(2) { 0.0 } ?: 0.0
                    val p2 = dist?.getOrElse(3) { 0.0 } ?: 0.0
                    val k3 = dist?.getOrElse(4) { 0.0 } ?: 0.0
                    val hasDist = abs(k1) >= 1e-8 || abs(k2) >= 1e-8 ||
                        abs(p1) >= 1e-8 || abs(p2) >= 1e-8 || abs(k3) >= 1e-8
                    val usedRaw = BooleanArray(keptRawCount)
                    var hintCam = 0
                    for (i in 0 until count) {
                        val off = srcBase + i * 3
                        val lz = data[off + 2]
                        if (lz <= 1f) continue
                        val xn = data[off].toDouble() / lz.toDouble()
                        val yn = data[off + 1].toDouble() / lz.toDouble()
                        val xd: Double
                        val yd: Double
                        if (hasDist) {
                            val r2 = xn * xn + yn * yn
                            val radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
                        } else {
                            xd = xn
                            yd = yn
                        }
                        val px = (fx * xd + cx).toFloat()
                        val py = (fy * yd + cy).toFloat()
                        // Strict 1-to-1 nearest unused kept raw match within 2.0 px (dist2 <= 4.0)
                        // so rejected nearby speckles/twins never leak into LASER_CAM (cam <= raw).
                        val hit = if (highResGrid != null) {
                            highResGrid.findNearestUnused(keptX, keptY, usedRaw, px, py, 4f)
                        } else {
                            findNearestUnusedKeptPoint(keptX, keptY, usedRaw, keptRawCount, px, py, 4f, hintCam)
                        }
                        if (hit >= 0) {
                            usedRaw[hit] = true
                            hintCam = hit
                            data[write++] = data[off]
                            data[write++] = data[off + 1]
                            data[write++] = data[off + 2]
                            kept++
                        }
                    }
                } else if (keptRawCount >= rawCount) {
                    for (i in 0 until count) {
                        val off = srcBase + i * 3
                        data[write++] = data[off]
                        data[write++] = data[off + 1]
                        data[write++] = data[off + 2]
                        kept++
                    }
                }
                if (kept == 0) write = headerWrite else data[headerWrite + 2] = kept.toFloat()
            } else {
                if (write != read) System.arraycopy(data, read, data, write, total)
                write += total
            }
            read += total
        }

        val rawLayerFloats = if (keptRawCount > 0) 3 + keptRawCount * 2 else 0
        val inLayerFloats = if (inCount > 0) 3 + inCount * 2 else 0
        val outLayerFloats = if (outCount > 0) 3 + outCount * 2 else 0
        val needed = write + rawLayerFloats + inLayerFloats + outLayerFloats
        if (needed > r.data.size) {
            r.data = r.data.copyOf(max(needed, r.data.size * 2))
        }
        val dst = r.data
        if (keptRawCount > 0) {
            dst[write++] = FrameResult.Layer.LASER_RAW.toFloat()
            dst[write++] = 2f
            dst[write++] = keptRawCount.toFloat()
            for (i in 0 until keptRawCount) {
                dst[write++] = keptX[i]
                dst[write++] = keptY[i]
            }
        }
        if (inCount > 0) {
            dst[write++] = FrameResult.Layer.LASER_IN.toFloat()
            dst[write++] = 2f
            dst[write++] = inCount.toFloat()
            System.arraycopy(inBuf, 0, dst, write, inCount * 2)
            write += inCount * 2
        }
        if (outCount > 0) {
            dst[write++] = FrameResult.Layer.LASER_OUT.toFloat()
            dst[write++] = 2f
            dst[write++] = outCount.toFloat()
            System.arraycopy(outBuf, 0, dst, write, outCount * 2)
            write += outCount * 2
        }
        r.length = write
        if (dst.size >= FrameResult.H.LEN) {
            dst[FrameResult.H.LASER_POINTS] = keptRawCount.toFloat()
        }
    }

    private fun findNearKeptPoint(
        kx: FloatArray,
        ky: FloatArray,
        kCount: Int,
        x: Float,
        y: Float,
        dist2: Float,
        hintIdx: Int,
    ): Int {
        if (kCount <= 0 || !x.isFinite() || !y.isFinite()) return -1
        val center = hintIdx.coerceIn(0, kCount - 1)
        val lo = max(0, center - 32)
        val hi = min(kCount - 1, center + 32)
        for (j in lo..hi) {
            val dx = x - kx[j]
            val dy = y - ky[j]
            if (dx * dx + dy * dy <= dist2) return j
        }
        for (j in 0 until lo) {
            val dx = x - kx[j]
            val dy = y - ky[j]
            if (dx * dx + dy * dy <= dist2) return j
        }
        for (j in (hi + 1) until kCount) {
            val dx = x - kx[j]
            val dy = y - ky[j]
            if (dx * dx + dy * dy <= dist2) return j
        }
        return -1
    }

    private fun findNearestUnusedKeptPoint(
        kx: FloatArray,
        ky: FloatArray,
        used: BooleanArray,
        kCount: Int,
        x: Float,
        y: Float,
        dist2: Float,
        hintIdx: Int,
    ): Int {
        if (kCount <= 0 || !x.isFinite() || !y.isFinite()) return -1
        val center = hintIdx.coerceIn(0, kCount - 1)
        val lo = max(0, center - 32)
        val hi = min(kCount - 1, center + 32)
        var bestIdx = -1
        var bestD2 = dist2
        for (j in lo..hi) {
            if (used[j]) continue
            val dx = x - kx[j]
            val dy = y - ky[j]
            val d2 = dx * dx + dy * dy
            if (d2 <= bestD2) {
                bestD2 = d2
                bestIdx = j
                if (d2 <= 0.25f) return j
            }
        }
        if (bestIdx >= 0) return bestIdx
        for (j in 0 until lo) {
            if (used[j]) continue
            val dx = x - kx[j]
            val dy = y - ky[j]
            val d2 = dx * dx + dy * dy
            if (d2 <= bestD2) {
                bestD2 = d2
                bestIdx = j
            }
        }
        for (j in (hi + 1) until kCount) {
            if (used[j]) continue
            val dx = x - kx[j]
            val dy = y - ky[j]
            val d2 = dx * dx + dy * dy
            if (d2 <= bestD2) {
                bestD2 = d2
                bestIdx = j
            }
        }
        return bestIdx
    }

    /** Core narrow-ridge check on `[x0, y0, x1, y1, ...]` pixel coordinates. */
    fun verifyRawPoints(
        coords: FloatArray,
        offset: Int,
        count: Int,
        planes: YuvPlanes,
        color: String,
    ): Verdict {
        val keep = computeKeepMask(coords, offset, count, planes, color)
        var passed = 0
        for (k in keep) if (k) passed++
        return Verdict(passed >= MIN_PASS_POINTS, passed, count)
    }

    /**
     * Frame-level UW stereo plane-gate quality factor in `[0.50, 1.0]`.
     * Returns `1.0f` when UW gating is not active on this frame, rewards cleanly confirmed
     * low-bias UW-gated frames, and mildly discounts bypassed/mismatched frames.
     */
    fun computeUwQualityFactor(uwGate: StereoLaserTriangulator.UwPlaneGateResult?): Float {
        if (uwGate == null) return 1.0f
        if (!uwGate.applied) {
            return when {
                uwGate.bypassReason.isEmpty() -> 1.0f
                uwGate.bypassReason == "gpu_uwgate_failed" ||
                    uwGate.bypassReason.startsWith("low_ok") ||
                    uwGate.bypassReason == "diode_uw_mismatch" -> 0.72f
                else -> 0.88f
            }
        }
        var f = 1.0f
        if (uwGate.inFovCount > 0) {
            val confFrac = (uwGate.confirmedCount.toFloat() / uwGate.inFovCount.toFloat()).coerceIn(0f, 1f)
            f *= (0.72f + 0.28f * confFrac)
            val absBias = abs(uwGate.sBiasPx.toFloat())
            if (absBias.isFinite() && absBias > 0.8f) {
                f *= (1.0f - (absBias - 0.8f) * 0.06f).coerceIn(0.72f, 1.0f)
            }
        }
        if (uwGate.diodeMismatch) f *= 0.80f
        return f.coerceIn(0.50f, 1.0f)
    }

    /**
     * Computes a compact per-point `uint8` (`1..255`) quality score live on the raw Wide YUV frame
     * for `[x0, y0, x1, y1, ...]` pixel coordinates (zero per-point allocations, `< 0.2 ms/frame`).
     *
     * Formula: `q = clamp(snrNorm * widthFactor * uwFactor, 0.10f, 1.0f)` -> `(q * 255f).toInt().coerceIn(1, 255)`.
     *  - `snrNorm`: ridge peak prominence above flanking shoulders penalized by elevated shoulder chroma.
     *  - `widthFactor`: anti-bloom sharpness penalty comparing `±midDist` flanks against peak core.
     *  - `uwFactor`: UW plane-gate epipolar confirmation / bias factor when UW gate ran.
     */
    fun computeQualityQ8(
        coords: FloatArray,
        offset: Int,
        count: Int,
        planes: YuvPlanes,
        color: String,
        uwGate: StereoLaserTriangulator.UwPlaneGateResult? = null,
        outQ8: ByteArray? = null,
    ): ByteArray {
        val dst = if (outQ8 != null && outQ8.size >= count) outQ8 else ByteArray(count)
        if (count <= 0) return dst
        if (planes.width < 16 || planes.height < 16 || offset < 0 || offset + count * 2 > coords.size) {
            for (i in 0 until count) dst[i] = DEFAULT_QUALITY_Q8
            return dst
        }
        val mode = when (color.lowercase()) {
            "green" -> MODE_GREEN
            "auto" -> MODE_AUTO
            else -> MODE_RED
        }
        val w = planes.width
        val h = planes.height
        val uwFactor = computeUwQualityFactor(uwGate)
        if (hasNativeRidgeFilter && planes.y.isDirect && planes.u.isDirect && planes.v.isDirect) {
            val ok = NativeLib.nativeComputeLaserQualityQ8(
                planes.y, planes.u, planes.v,
                planes.y.limit(), planes.u.limit(), planes.v.limit(),
                w, h, planes.yStride, planes.uvStride, planes.uvPixelStride,
                coords, offset, count,
                mode, uwFactor, dst,
            )
            if (ok) return dst
        }
        val wMax = w - 1
        val hMax = h - 1
        val scale = (max(w, h) / 960f).coerceAtLeast(0.6f)
        val midDist = max(2, (2.5f * scale).roundToInt())
        val shDist = max(4, (6.5f * scale).roundToInt())
        val maxSegGap2 = (16f * scale) * (16f * scale)

        var minX = Float.POSITIVE_INFINITY
        var maxX = Float.NEGATIVE_INFINITY
        var minY = Float.POSITIVE_INFINITY
        var maxY = Float.NEGATIVE_INFINITY
        for (i in 0 until count) {
            val px = coords[offset + i * 2]
            val py = coords[offset + i * 2 + 1]
            if (!px.isFinite() || !py.isFinite()) continue
            if (px < minX) minX = px
            if (px > maxX) maxX = px
            if (py < minY) minY = py
            if (py > maxY) maxY = py
        }
        val globalNx = if ((maxX - minX) >= (maxY - minY)) 0f else 1f
        val globalNy = if ((maxX - minX) >= (maxY - minY)) 1f else 0f

        for (i in 0 until count) {
            val px = coords[offset + i * 2]
            val py = coords[offset + i * 2 + 1]
            if (!px.isFinite() || !py.isFinite() || px < 0f || px >= w || py < 0f || py >= h) {
                dst[i] = MIN_QUALITY_Q8
                continue
            }
            var i0 = i
            var k = 1
            while (k <= 2) {
                val prev = i - k
                if (prev < 0) break
                val dx = coords[offset + prev * 2] - coords[offset + (prev + 1) * 2]
                val dy = coords[offset + prev * 2 + 1] - coords[offset + (prev + 1) * 2 + 1]
                if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > maxSegGap2) break
                i0 = prev
                k++
            }
            var i1 = i
            k = 1
            while (k <= 2) {
                val next = i + k
                if (next >= count) break
                val dx = coords[offset + next * 2] - coords[offset + (next - 1) * 2]
                val dy = coords[offset + next * 2 + 1] - coords[offset + (next - 1) * 2 + 1]
                if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > maxSegGap2) break
                i1 = next
                k++
            }
            val tx = coords[offset + i1 * 2] - coords[offset + i0 * 2]
            val ty = coords[offset + i1 * 2 + 1] - coords[offset + i0 * 2 + 1]
            val tlen2 = tx * tx + ty * ty
            val nx: Float
            val ny: Float
            if (tlen2 > 4f) {
                val invLen = 1f / kotlin.math.sqrt(tlen2)
                nx = -ty * invLen
                ny = tx * invLen
            } else {
                nx = globalNx
                ny = globalNy
            }

            val c0 = sampleRgbFast(planes, px.roundToInt().coerceIn(0, wMax), py.roundToInt().coerceIn(0, hMax))
            val ml = sampleRgbFast(
                planes,
                (px - nx * midDist).roundToInt().coerceIn(0, wMax),
                (py - ny * midDist).roundToInt().coerceIn(0, hMax),
            )
            val mr = sampleRgbFast(
                planes,
                (px + nx * midDist).roundToInt().coerceIn(0, wMax),
                (py + ny * midDist).roundToInt().coerceIn(0, hMax),
            )
            val sl = sampleRgbFast(
                planes,
                (px - nx * shDist).roundToInt().coerceIn(0, wMax),
                (py - ny * shDist).roundToInt().coerceIn(0, hMax),
            )
            val sr = sampleRgbFast(
                planes,
                (px + nx * shDist).roundToInt().coerceIn(0, wMax),
                (py + ny * shDist).roundToInt().coerceIn(0, hMax),
            )

            val y0 = (c0 ushr 24) and 0xff; val r0 = (c0 ushr 16) and 0xff; val g0 = (c0 ushr 8) and 0xff; val b0 = c0 and 0xff
            val yMl = (ml ushr 24) and 0xff; val rMl = (ml ushr 16) and 0xff; val gMl = (ml ushr 8) and 0xff; val bMl = ml and 0xff
            val yMr = (mr ushr 24) and 0xff; val rMr = (mr ushr 16) and 0xff; val gMr = (mr ushr 8) and 0xff; val bMr = mr and 0xff
            val ySl = (sl ushr 24) and 0xff; val rSl = (sl ushr 16) and 0xff; val gSl = (sl ushr 8) and 0xff; val bSl = sl and 0xff
            val ySr = (sr ushr 24) and 0xff; val rSr = (sr ushr 16) and 0xff; val gSr = (sr ushr 8) and 0xff; val bSr = sr and 0xff

            val isGreen = when (mode) {
                MODE_GREEN -> true
                MODE_RED -> false
                else -> {
                    val gScore = greenResponse(r0, g0, b0) + max(0, g0 - r0)
                    val rScore = redResponse(r0, g0, b0) + max(0, r0 - g0)
                    gScore > rScore
                }
            }

            val resp0 = if (isGreen) greenResponse(r0, g0, b0) else redResponse(r0, g0, b0)
            val respMl = if (isGreen) greenResponse(rMl, gMl, bMl) else redResponse(rMl, gMl, bMl)
            val respMr = if (isGreen) greenResponse(rMr, gMr, bMr) else redResponse(rMr, gMr, bMr)
            val respSl = if (isGreen) greenResponse(rSl, gSl, bSl) else redResponse(rSl, gSl, bSl)
            val respSr = if (isGreen) greenResponse(rSr, gSr, bSr) else redResponse(rSr, gSr, bSr)

            val dom0 = if (isGreen) g0 else r0
            val domMl = if (isGreen) gMl else rMl
            val domMr = if (isGreen) gMr else rMr
            val domSl = if (isGreen) gSl else rSl
            val domSr = if (isGreen) gSr else rSr

            val maxShResp = max(respSl, respSr)
            val maxShDom = max(domSl, domSr)
            val maxShY = max(ySl, ySr)
            val peakResp = if (y0 >= 215) max(resp0, max(respMl, respMr)) else resp0
            val dResp = max(0, peakResp - maxShResp).toFloat()
            val dDom = max(0, dom0 - maxShDom).toFloat()
            val dY = max(0, y0 - maxShY).toFloat()
            val prom = max(dResp, max(dDom, if (y0 >= 215) dY else dY * 0.65f))
            val contrastRatio = prom / (prom + maxShResp.toFloat() + 1f)
            val snrNorm = ((prom / 110f) * (0.45f + 0.55f * contrastRatio)).coerceIn(0.15f, 1.0f)

            val bgDom = (domSl + domSr) * 0.5f
            val bgY = (ySl + ySr) * 0.5f
            val sig0 = max(resp0.toFloat(), max(max(0f, dom0 - bgDom), if (y0 >= 210) max(0f, y0 - bgY) else 0f))
            val sigMl = max(respMl.toFloat(), max(max(0f, domMl - bgDom), if (yMl >= 210) max(0f, yMl - bgY) else 0f))
            val sigMr = max(respMr.toFloat(), max(max(0f, domMr - bgDom), if (yMr >= 210) max(0f, yMr - bgY) else 0f))
            val midRatio = if (sig0 > 1f) ((sigMl + sigMr) * 0.5f) / sig0 else 1.0f
            val excessWidth = (midRatio - 0.45f).coerceIn(0f, 0.75f)
            var widthFactor = (1.0f - excessWidth * 0.70f).coerceIn(0.35f, 1.0f)
            if (y0 >= 238 && yMl >= 225 && yMr >= 225) {
                widthFactor *= 0.75f
            }

            // Albedo-step & full-res luma shoulder-asymmetry penalty: when a laser stripe straddles
            // a sharp dark/light boundary (e.g. black Sharpie ink on white PLA), one shoulder is
            // truncated and the centroid shifts toward the bright side (+1..3 mm fake embossing).
            // Uses full-resolution Y luma (never 4:2:0 subsampled chroma) so crisp narrow symmetric
            // stripes have zero aliasing penalty, and uniform dark/light surfaces stay untouched.
            val bgMaxY = max(32f, max(ySl, ySr).toFloat())
            val bgStep = kotlin.math.abs(ySl - ySr).toFloat() / bgMaxY
            val coreLiftY = max(32f, y0.toFloat() - bgY)
            val lumaAsym = kotlin.math.abs(yMl - yMr).toFloat() / coreLiftY
            val edgePenalty = (
                1.0f -
                    0.65f * max(0f, bgStep - 0.25f) / 0.55f -
                    0.45f * max(0f, lumaAsym - 0.30f) / 0.55f
                ).coerceIn(0.20f, 1.0f)

            val q = (snrNorm * widthFactor * edgePenalty * uwFactor).coerceIn(0.10f, 1.0f)
            dst[i] = (q * 255f).toInt().coerceIn(1, 255).toByte()
        }
        return dst
    }

    /**
     * Computes a compact `uint8` (`1..255`) quality array in strict 1:1 index correspondence with
     * `result`'s final `LASER_CAM` layer `[x, y, z, ...]` (mm).
     *
     * Uses `LASER_RAW` directly in O(1) when [camMatchesRaw] is true and `rawCount == camCount`;
     * otherwise reprojects each surviving `LASER_CAM` point (inverting rolling-shutter twist when
     * [rsTwist] is provided) back onto the raw Wide YUV plane.
     */
    fun computeLaserCamQualityQ8(
        result: FrameResult,
        planes: YuvPlanes,
        color: String,
        dist: DoubleArray? = null,
        uwGate: StereoLaserTriangulator.UwPlaneGateResult? = null,
        rsTwist: LaserRollingShutter.FrameTwist? = null,
        camMatchesRaw: Boolean = false,
        uvScratch: FloatArray? = null,
    ): ByteArray? {
        var camOff = -1
        var camCount = 0
        var rawOff = -1
        var rawCount = 0
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_CAM && stride == 3 && count > 0 && camOff < 0) {
                camOff = offset
                camCount = count
            } else if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0 && rawOff < 0) {
                rawOff = offset
                rawCount = count
            }
        }
        if (camOff < 0 || camCount <= 0) return null
        if (camMatchesRaw && rawOff >= 0 && rawCount == camCount) {
            return computeQualityQ8(result.data, rawOff, camCount, planes, color, uwGate)
        }
        val fx = result[FrameResult.H.FX].toDouble()
        val fy = result[FrameResult.H.FY].toDouble()
        val cx = result[FrameResult.H.CX].toDouble()
        val cy = result[FrameResult.H.CY].toDouble()
        if (!fx.isFinite() || fx <= 10.0 || !fy.isFinite() || fy <= 10.0) {
            val uwf = computeUwQualityFactor(uwGate)
            val fallbackByte = (uwf.coerceIn(0.10f, 1.0f) * 255f).toInt().coerceIn(1, 255).toByte()
            return ByteArray(camCount) { fallbackByte }
        }
        val uvBuf = if (uvScratch != null && uvScratch.size >= camCount * 2) uvScratch else FloatArray(camCount * 2)
        val k1 = dist?.getOrElse(0) { 0.0 } ?: 0.0
        val k2 = dist?.getOrElse(1) { 0.0 } ?: 0.0
        val p1 = dist?.getOrElse(2) { 0.0 } ?: 0.0
        val p2 = dist?.getOrElse(3) { 0.0 } ?: 0.0
        val k3 = dist?.getOrElse(4) { 0.0 } ?: 0.0
        val hasDist = abs(k1) >= 1e-8 || abs(k2) >= 1e-8 ||
            abs(p1) >= 1e-8 || abs(p2) >= 1e-8 || abs(k3) >= 1e-8
        val tmp4 = if (rsTwist != null) DoubleArray(4) else null
        val data = result.data
        for (i in 0 until camCount) {
            val b = camOff + i * 3
            var px = data[b].toDouble()
            var py = data[b + 1].toDouble()
            var pz = data[b + 2].toDouble()
            if (rsTwist != null && tmp4 != null && rsTwist.invertMidToPreRs(px, py, pz, 1000.0, tmp4)) {
                px = tmp4[0]
                py = tmp4[1]
                pz = tmp4[2]
            }
            if (!px.isFinite() || !py.isFinite() || !pz.isFinite() || pz <= 1.0) {
                uvBuf[i * 2] = Float.NaN
                uvBuf[i * 2 + 1] = Float.NaN
                continue
            }
            val xn = px / pz
            val yn = py / pz
            val xd: Double
            val yd: Double
            if (hasDist) {
                val r2 = xn * xn + yn * yn
                val rad = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
                xd = xn * rad + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
                yd = yn * rad + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            } else {
                xd = xn
                yd = yn
            }
            uvBuf[i * 2] = (fx * xd + cx).toFloat()
            uvBuf[i * 2 + 1] = (fy * yd + cy).toFloat()
        }
        return computeQualityQ8(uvBuf, 0, camCount, planes, color, uwGate)
    }

    private fun classifyRidgePoint(
        p: YuvPlanes,
        px: Float,
        py: Float,
        nx: Float,
        ny: Float,
        coreOff: Int,
        midDist: Int,
        shDist: Int,
        shOuter: Int,
        mode: Int,
    ): Int {
        // Check that both shoulders stay inside the image; skip margin points gracefully.
        val lx1 = (px - nx * shDist).roundToInt()
        val ly1 = (py - ny * shDist).roundToInt()
        val rx1 = (px + nx * shDist).roundToInt()
        val ry1 = (py + ny * shDist).roundToInt()
        if (lx1 < 0 || lx1 >= p.width || ly1 < 0 || ly1 >= p.height ||
            rx1 < 0 || rx1 >= p.width || ry1 < 0 || ry1 >= p.height
        ) {
            return FAIL_EDGE
        }

        val c0 = sampleRgb(p, px.roundToInt().coerceIn(0, p.width - 1), py.roundToInt().coerceIn(0, p.height - 1))
        val c0R = (c0 ushr 16) and 0xff
        val c0G = (c0 ushr 8) and 0xff
        val c0B = c0 and 0xff
        val c0Resp = pixelResponse(c0R, c0G, c0B, mode)

        // Peak response, dominant channel, and luma across the tight core [-coreOff..+coreOff].
        var peakResp = 0
        var peakDom = 0
        var peakLuma = 0
        var coreR = c0R
        var coreG = c0G
        var coreB = c0B
        var isGreenCore = (mode == MODE_GREEN)
        for (k in -1..1) {
            val sx = (px + nx * (k * coreOff)).roundToInt().coerceIn(0, p.width - 1)
            val sy = (py + ny * (k * coreOff)).roundToInt().coerceIn(0, p.height - 1)
            val rgb = sampleRgb(p, sx, sy)
            val r = (rgb ushr 16) and 0xff
            val g = (rgb ushr 8) and 0xff
            val b = rgb and 0xff
            val yv = (rgb ushr 24) and 0xff
            val resp: Int
            val dom: Int
            val greenHere: Boolean
            when (mode) {
                MODE_GREEN -> { resp = greenResponse(r, g, b); dom = g; greenHere = true }
                MODE_AUTO -> {
                    val rr = redResponse(r, g, b); val gg = greenResponse(r, g, b)
                    if (rr >= gg) { resp = rr; dom = r; greenHere = false } else { resp = gg; dom = g; greenHere = true }
                }
                else -> { resp = redResponse(r, g, b); dom = r; greenHere = false }
            }
            if (resp > peakResp) {
                peakResp = resp
                coreR = r; coreG = g; coreB = b
                isGreenCore = greenHere
            }
            if (dom > peakDom) peakDom = dom
            if (yv > peakLuma) peakLuma = yv
        }
        val tightCoreOk = peakResp >= (if (peakDom >= 220) 24 else MIN_CORE_RESPONSE)
        var whiteHalfL = 0
        var whiteHalfR = 0
        var clipHalfL = 0
        var clipHalfR = 0
        var leftDropped = false
        var rightDropped = false
        var satHaloBothSides = false
        var satHaloAny = false
        val enterBloomWalk = (peakLuma >= 215 && peakDom >= 235) ||
            ((mode == MODE_GREEN || isGreenCore) && peakDom >= 245)
        if (enterBloomWalk) {
            // Walk outward along both normals across a saturated white-hot OR clipped-green core
            // (up to ~36 px half-width @ 1920 = 72 px total core for close-range ~15-25 cm bright
            // green/red lasers) to locate flanking laser-hue halos and true core half-widths.
            val maxSatHalf = max(shDist, coreOff * 12)
            val haloProbeSpan = max(coreOff * 4, 8)
            val haloThresh = if (peakDom >= 220) 24 else MIN_CORE_RESPONSE
            var leftHaloResp = 0
            var rightHaloResp = 0

            var d = 1
            while (d <= maxSatHalf) {
                val sx = (px - nx * d).roundToInt().coerceIn(0, p.width - 1)
                val sy = (py - ny * d).roundToInt().coerceIn(0, p.height - 1)
                val rgb = sampleRgb(p, sx, sy)
                val r = (rgb ushr 16) and 0xff
                val g = (rgb ushr 8) and 0xff
                val b = rgb and 0xff
                val yv = (rgb ushr 24) and 0xff
                val resp: Int
                val dom: Int
                val greenHere: Boolean
                when (mode) {
                    MODE_GREEN -> { resp = greenHaloResponse(r, g, b); dom = g; greenHere = true }
                    MODE_AUTO -> {
                        val rr = redResponse(r, g, b); val gg = greenHaloResponse(r, g, b)
                        if (rr >= gg) { resp = rr; dom = r; greenHere = false } else { resp = gg; dom = g; greenHere = true }
                    }
                    else -> { resp = redResponse(r, g, b); dom = r; greenHere = false }
                }
                if (resp > leftHaloResp) leftHaloResp = resp
                if (resp > peakResp) {
                    peakResp = resp
                    coreR = r; coreG = g; coreB = b
                    isGreenCore = greenHere
                }
                if (dom > peakDom) peakDom = dom
                val isWhiteSat = yv >= 210 && dom >= 235 && resp < haloThresh
                val isClippedDom = dom >= 240 && (yv >= 210 || resp >= haloThresh)
                if (isWhiteSat || isClippedDom) {
                    if (isWhiteSat) whiteHalfL = d
                    clipHalfL = d
                    d++
                } else {
                    leftDropped = true
                    // Sample the flanking laser-hue halo immediately outside the clipped core edge.
                    val endD = min(maxSatHalf + haloProbeSpan, d + haloProbeSpan)
                    for (hd in d..endD) {
                        val hx = (px - nx * hd).roundToInt().coerceIn(0, p.width - 1)
                        val hy = (py - ny * hd).roundToInt().coerceIn(0, p.height - 1)
                        val hrgb = sampleRgb(p, hx, hy)
                        val hr = (hrgb ushr 16) and 0xff
                        val hg = (hrgb ushr 8) and 0xff
                        val hb = hrgb and 0xff
                        val hresp: Int
                        val hdom: Int
                        val hGreen: Boolean
                        when (mode) {
                            MODE_GREEN -> { hresp = greenHaloResponse(hr, hg, hb); hdom = hg; hGreen = true }
                            MODE_AUTO -> {
                                val rr = redResponse(hr, hg, hb); val gg = greenHaloResponse(hr, hg, hb)
                                if (rr >= gg) { hresp = rr; hdom = hr; hGreen = false } else { hresp = gg; hdom = hg; hGreen = true }
                            }
                            else -> { hresp = redResponse(hr, hg, hb); hdom = hr; hGreen = false }
                        }
                        if (hresp > leftHaloResp) leftHaloResp = hresp
                        if (hresp > peakResp) {
                            peakResp = hresp
                            coreR = hr; coreG = hg; coreB = hb
                            isGreenCore = hGreen
                        }
                        if (hdom > peakDom) peakDom = hdom
                        if (leftHaloResp >= haloThresh && hd > d + coreOff) break
                    }
                    break
                }
            }

            d = 1
            while (d <= maxSatHalf) {
                val sx = (px + nx * d).roundToInt().coerceIn(0, p.width - 1)
                val sy = (py + ny * d).roundToInt().coerceIn(0, p.height - 1)
                val rgb = sampleRgb(p, sx, sy)
                val r = (rgb ushr 16) and 0xff
                val g = (rgb ushr 8) and 0xff
                val b = rgb and 0xff
                val yv = (rgb ushr 24) and 0xff
                val resp: Int
                val dom: Int
                val greenHere: Boolean
                when (mode) {
                    MODE_GREEN -> { resp = greenHaloResponse(r, g, b); dom = g; greenHere = true }
                    MODE_AUTO -> {
                        val rr = redResponse(r, g, b); val gg = greenHaloResponse(r, g, b)
                        if (rr >= gg) { resp = rr; dom = r; greenHere = false } else { resp = gg; dom = g; greenHere = true }
                    }
                    else -> { resp = redResponse(r, g, b); dom = r; greenHere = false }
                }
                if (resp > rightHaloResp) rightHaloResp = resp
                if (resp > peakResp) {
                    peakResp = resp
                    coreR = r; coreG = g; coreB = b
                    isGreenCore = greenHere
                }
                if (dom > peakDom) peakDom = dom
                val isWhiteSat = yv >= 210 && dom >= 235 && resp < haloThresh
                val isClippedDom = dom >= 240 && (yv >= 210 || resp >= haloThresh)
                if (isWhiteSat || isClippedDom) {
                    if (isWhiteSat) whiteHalfR = d
                    clipHalfR = d
                    d++
                } else {
                    rightDropped = true
                    val endD = min(maxSatHalf + haloProbeSpan, d + haloProbeSpan)
                    for (hd in d..endD) {
                        val hx = (px + nx * hd).roundToInt().coerceIn(0, p.width - 1)
                        val hy = (py + ny * hd).roundToInt().coerceIn(0, p.height - 1)
                        val hrgb = sampleRgb(p, hx, hy)
                        val hr = (hrgb ushr 16) and 0xff
                        val hg = (hrgb ushr 8) and 0xff
                        val hb = hrgb and 0xff
                        val hresp: Int
                        val hdom: Int
                        val hGreen: Boolean
                        when (mode) {
                            MODE_GREEN -> { hresp = greenHaloResponse(hr, hg, hb); hdom = hg; hGreen = true }
                            MODE_AUTO -> {
                                val rr = redResponse(hr, hg, hb); val gg = greenHaloResponse(hr, hg, hb)
                                if (rr >= gg) { hresp = rr; hdom = hr; hGreen = false } else { hresp = gg; hdom = hg; hGreen = true }
                            }
                            else -> { hresp = redResponse(hr, hg, hb); hdom = hr; hGreen = false }
                        }
                        if (hresp > rightHaloResp) rightHaloResp = hresp
                        if (hresp > peakResp) {
                            peakResp = hresp
                            coreR = hr; coreG = hg; coreB = hb
                            isGreenCore = hGreen
                        }
                        if (hdom > peakDom) peakDom = hdom
                        if (rightHaloResp >= haloThresh && hd > d + coreOff) break
                    }
                    break
                }
            }
            satHaloBothSides = leftHaloResp >= haloThresh && rightHaloResp >= haloThresh
            satHaloAny = satHaloBothSides || (tightCoreOk && (leftHaloResp >= haloThresh || rightHaloResp >= haloThresh))
            // Only require both-sides halos when the tight center ±coreOff itself has NO laser chroma
            // (pure white-hot core > 2*coreOff half-width), so white ceiling lamps stay rejected while
            // genuine bright green/red stripes near an object edge or shadow never regress.
            if (!tightCoreOk && (whiteHalfL > coreOff * 2 || whiteHalfR > coreOff * 2) && !satHaloBothSides) {
                return FAIL_SAT_HALO
            }
        }
        // Early floor: allow quiet dark matte-black objects down to peakDom >= 54 and bright white
        // objects down to peakResp >= 24 (verified strictly against quiet shoulders below).
        if (peakResp < 24 || peakDom < 54) return FAIL_CORE

        // Gaussian beam peakedness check (for non-saturated stripes):
        // A flat-top printed red/green sticker band stays flat or concave across ±midDist,
        // whereas a real laser beam peaks at the center and tapers steeply on both flanks.
        if (peakDom < 220) {
            val ml = sampleRgb(
                p,
                (px - nx * midDist).roundToInt().coerceIn(0, p.width - 1),
                (py - ny * midDist).roundToInt().coerceIn(0, p.height - 1),
            )
            val mr = sampleRgb(
                p,
                (px + nx * midDist).roundToInt().coerceIn(0, p.width - 1),
                (py + ny * midDist).roundToInt().coerceIn(0, p.height - 1),
            )
            val mlR = (ml ushr 16) and 0xff; val mlG = (ml ushr 8) and 0xff; val mlB = ml and 0xff
            val mrR = (mr ushr 16) and 0xff; val mrG = (mr ushr 8) and 0xff; val mrB = mr and 0xff
            val respMl = if (isGreenCore) greenResponse(mlR, mlG, mlB) else redResponse(mlR, mlG, mlB)
            val respMr = if (isGreenCore) greenResponse(mrR, mrG, mrB) else redResponse(mrR, mrG, mrB)
            val minMidResp = min(respMl, respMr)
            val dom0 = if (isGreenCore) c0G else c0R
            val avgMidDom = if (isGreenCore) (mlG + mrG) / 2 else (mlR + mrR) / 2
            if (minMidResp * 100 >= max(1, c0Resp) * 65 && dom0 <= avgMidDom + 12) {
                return FAIL_PEAK
            }
        }

        // Sample both the tight shoulder (sharp stripe) and wide outer shoulder (slightly defocused
        // secondary depth or bright close-range blooming white-hot/clipped-green core) and take the
        // cleaner/lower background shoulder on each side. Only pad a side whose clipped core
        // actually ended inside maxSatHalf (flat bright surfaces and step edges never get padded!).
        val bloomPadL = if (satHaloAny && leftDropped && clipHalfL > coreOff) {
            clipHalfL + coreOff * (if (isGreenCore) 8 else 4)
        } else 0
        val bloomPadR = if (satHaloAny && rightDropped && clipHalfR > coreOff) {
            clipHalfR + coreOff * (if (isGreenCore) 8 else 4)
        } else 0
        val effShOuterL = shOuter + bloomPadL
        val effShOuterR = shOuter + bloomPadR
        val lx2 = (px - nx * effShOuterL).roundToInt().coerceIn(0, p.width - 1)
        val ly2 = (py - ny * effShOuterL).roundToInt().coerceIn(0, p.height - 1)
        val rx2 = (px + nx * effShOuterR).roundToInt().coerceIn(0, p.width - 1)
        val ry2 = (py + ny * effShOuterR).roundToInt().coerceIn(0, p.height - 1)

        val l1 = sampleRgb(p, lx1, ly1)
        val l2 = sampleRgb(p, lx2, ly2)
        val r1 = sampleRgb(p, rx1, ry1)
        val r2 = sampleRgb(p, rx2, ry2)

        val l1R = (l1 ushr 16) and 0xff; val l1G = (l1 ushr 8) and 0xff; val l1B = l1 and 0xff; val l1Y = (l1 ushr 24) and 0xff
        val l2R = (l2 ushr 16) and 0xff; val l2G = (l2 ushr 8) and 0xff; val l2B = l2 and 0xff; val l2Y = (l2 ushr 24) and 0xff
        val r1R = (r1 ushr 16) and 0xff; val r1G = (r1 ushr 8) and 0xff; val r1B = r1 and 0xff; val r1Y = (r1 ushr 24) and 0xff
        val r2R = (r2 ushr 16) and 0xff; val r2G = (r2 ushr 8) and 0xff; val r2B = r2 and 0xff; val r2Y = (r2 ushr 24) and 0xff

        // Subtractive-ink rejection: a real additive laser adds photons and never drops luma
        // below both shoulders (printed red/green/cyan ink on white or beige paper) or absorbs
        // orthogonal channels on colored plastic. Guarded by `peakDom < 235 && dDom < 90` for the
        // general check so full-power saturated stripes on bright warm wood stay unaffected.
        if (!isGreenCore && peakLuma < 215) {
            val lb = max(l1B, l2B); val lr = min(l1R, l2R)
            val rb = max(r1B, r2B); val rr = min(r1R, r2R)
            if (lb > lr + 12 && rb > rr + 12 && coreB + 12 < min(lb, rb)) {
                return FAIL_SUB_INK
            }
        }

        val respL1 = if (isGreenCore) greenResponse(l1R, l1G, l1B) else redResponse(l1R, l1G, l1B)
        val respL2 = if (isGreenCore) greenResponse(l2R, l2G, l2B) else redResponse(l2R, l2G, l2B)
        val respR1 = if (isGreenCore) greenResponse(r1R, r1G, r1B) else redResponse(r1R, r1G, r1B)
        val respR2 = if (isGreenCore) greenResponse(r2R, r2G, r2B) else redResponse(r2R, r2G, r2B)
        val leftResp = min(respL1, respL2)
        val rightResp = min(respR1, respR2)
        val maxShoulderResp = max(leftResp, rightResp)

        val leftDom = if (isGreenCore) min(l1G, l2G) else min(l1R, l2R)
        val rightDom = if (isGreenCore) min(r1G, r2G) else min(r1R, r2R)
        val maxShoulderDom = max(leftDom, rightDom)
        val dDom = peakDom - maxShoulderDom

        val leftLuma = if (bloomPadL > 0) min(l1Y, l2Y) else (l1Y + l2Y) / 2
        val rightLuma = if (bloomPadR > 0) min(r1Y, r2Y) else (r1Y + r2Y) / 2
        val maxShoulderLuma = max(leftLuma, rightLuma)

        // General subtractive printed-line / marker rejection on non-saturated moderate-contrast
        // stripes (e.g. red marker on beige cardboard or green ink on dark gray).
        if (peakLuma < 215 && peakDom < 205) {
            if (isGreenCore && dDom < 90) {
                val minShY = min(min(l1Y, l2Y), min(r1Y, r2Y))
                val minShR = min(min(l1R, l2R), min(r1R, r2R))
                if (peakLuma + 6 < minShY || coreR + 8 < minShR) return FAIL_SUB_INK
            } else if (!isGreenCore && dDom < 60) {
                val minShY = min(min(l1Y, l2Y), min(r1Y, r2Y))
                val minShG = min(min(l1G, l2G), min(r1G, r2G))
                val minShB = min(min(l1B, l2B), min(r1B, r2B))
                if (peakLuma + 6 < minShY || (coreG + 14 < minShG && coreB + 14 < minShB)) return FAIL_SUB_INK
            }
        }

        // Matte-black / dark-surface recovery (peakDom 54..94): allow ONLY when both flanking
        // shoulders are genuinely dark and quiet with >= 1.8x relative contrast (keeps ISO-2506
        // dark-room noise 100% rejected while recovering matte black PLA/TPU/rubber/anodized Al).
        if (peakDom < MIN_DOM_CHANNEL) {
            val darkOk = maxShoulderDom <= 42 &&
                maxShoulderResp <= 10 &&
                dDom >= 28 &&
                peakDom * 10 >= maxShoulderDom * 18 &&
                peakLuma >= maxShoulderLuma + 10 &&
                peakResp >= 28
            if (!darkOk) return FAIL_CORE
        }
        if (peakResp < MIN_CORE_RESPONSE) {
            val brightOk = peakDom >= 220 && dDom >= 22 && maxShoulderResp <= 10 && peakLuma >= maxShoulderLuma + 8
            val darkOk = maxShoulderDom <= 42 && maxShoulderResp <= 10 && dDom >= 28 && peakResp >= 28
            if (!brightOk && !darkOk) return FAIL_CORE
        }

        // Spectral purity check: a 650 nm red laser adds R (never large G like orange/tan stickers);
        // a 520 nm green laser adds G (allowing bright tungsten AWB cyan-green cores where highlight
        // desaturation lifts R moderately alongside clipped G and B).
        val maxShOrth = if (isGreenCore) max(min(l1R, l2R), min(r1R, r2R)) else max(min(l1G, l2G), min(r1G, r2G))
        val coreOrth = if (isGreenCore) coreR else coreG
        val dOrth = max(0, coreOrth - maxShOrth)
        val cyanBrightOk = isGreenCore && peakDom >= 205 && coreB >= 215 && coreB > coreR + 55 &&
            dOrth.toFloat() <= 0.72f * max(1, dDom).toFloat()
        val spectralOk = peakLuma >= 215 || (isGreenCore && peakDom >= 245) || cyanBrightOk ||
            dOrth.toFloat() <= 0.32f * max(1, dDom).toFloat()

        // Self-luminous check: a real laser ADDS photons to the surface, so its dominant channel
        // must be brighter than BOTH shoulders (rejects printed red ink, logos, and warm edges on
        // light surfaces which absorb G/B without exceeding the surrounding surface's red level).
        val domProminent = spectralOk && (dDom >= MIN_DOM_CONTRAST ||
            (peakDom >= 245 && maxShoulderDom <= 232))

        // Strict narrow-ridge check: peak must stand clearly above BOTH shoulders in chroma & dominant channel.
        val minChromaContrast = if (peakDom >= 220) 18 else MIN_CHROMA_CONTRAST
        if (domProminent &&
            peakResp - maxShoulderResp >= minChromaContrast &&
            maxShoulderResp <= (peakResp * MAX_SHOULDER_RATIO).toInt()
        ) {
            return RIDGE_PASS
        }

        // Same-color plastic additive ridge (green laser on green PLA, red laser on red PLA):
        // the underlying surface already carries shoulder chroma, so require a strong additive spike
        // in both dominant channel and luma above both shoulders.
        if (spectralOk && dDom >= 36 && (peakLuma - maxShoulderLuma) >= 22 && peakResp - maxShoulderResp >= 16) {
            return RIDGE_PASS
        }

        // Fallback for an oversaturated white-hot laser core crossing a red/green object or blooming
        // at close range: luma spikes sharply above both outer shoulders while carrying laser-hue halo.
        return if (peakLuma >= 215 && (peakLuma - maxShoulderLuma) >= 48 && peakResp >= (if (peakDom >= 220) 24 else MIN_CORE_RESPONSE)) {
            RIDGE_PASS
        } else {
            FAIL_SHOULDER
        }
    }

    /**
     * Returns `(luma << 24) | (r << 16) | (g << 8) | b` from JFIF BT.601 YUV_420_888 using
     * centered-siting 9/3/3/1 bilinear chroma upsampling (matching `laser.rs` / libjpeg fancy
     * filter) so odd/even pixels never suffer 2x2 nearest-neighbor chroma staircasing.
     */
    private fun sampleRgb(p: YuvPlanes, x: Int, y: Int): Int {
        val yIdx = y * p.yStride + x
        val cw = max(1, p.width ushr 1)
        val ch = max(1, p.height ushr 1)
        val cx = min(x ushr 1, cw - 1)
        val cy = min(y ushr 1, ch - 1)
        val i00 = cy * p.uvStride + cx * p.uvPixelStride
        val uvLimit = min(p.u.limit(), p.v.limit())
        if (yIdx < 0 || yIdx >= p.y.limit() || i00 < 0 || i00 >= uvLimit) {
            return 0
        }
        val nx = if ((x and 1) == 0) max(0, cx - 1) else min(cw - 1, cx + 1)
        val ny = if ((y and 1) == 0) max(0, cy - 1) else min(ch - 1, cy + 1)

        val u00 = p.u.get(i00).toInt() and 0xff
        val v00 = p.v.get(i00).toInt() and 0xff
        val i10 = cy * p.uvStride + nx * p.uvPixelStride
        val u10 = if (i10 in 0 until uvLimit) (p.u.get(i10).toInt() and 0xff) else u00
        val v10 = if (i10 in 0 until uvLimit) (p.v.get(i10).toInt() and 0xff) else v00
        val i01 = ny * p.uvStride + cx * p.uvPixelStride
        val u01 = if (i01 in 0 until uvLimit) (p.u.get(i01).toInt() and 0xff) else u00
        val v01 = if (i01 in 0 until uvLimit) (p.v.get(i01).toInt() and 0xff) else v00
        val i11 = ny * p.uvStride + nx * p.uvPixelStride
        val u11 = if (i11 in 0 until uvLimit) (p.u.get(i11).toInt() and 0xff) else u01
        val v11 = if (i11 in 0 until uvLimit) (p.v.get(i11).toInt() and 0xff) else v01

        val u16 = 9 * u00 + 3 * u10 + 3 * u01 + u11
        val v16 = 9 * v00 + 3 * v10 + 3 * v01 + v11
        val cb16 = u16 - 2048
        val cr16 = v16 - 2048
        val yv = p.y.get(yIdx).toInt() and 0xff
        val r = (yv + ((359 * cr16 + 2048) shr 12)).coerceIn(0, 255)
        val g = (yv - ((88 * cb16 + 183 * cr16 + 2048) shr 12)).coerceIn(0, 255)
        val b = (yv + ((454 * cb16 + 2048) shr 12)).coerceIn(0, 255)
        return (yv shl 24) or (r shl 16) or (g shl 8) or b
    }

    /**
     * Fast single-tap YUV_420_888 RGB read (3 DirectByteBuffer loads vs 9 for bilinear) used on
     * wide bloom-halo walks and far background shoulders where 4:2:0 phase does not shift peaks.
     */
    private fun sampleRgbFast(p: YuvPlanes, x: Int, y: Int): Int {
        val yIdx = y * p.yStride + x
        val uvIdx = (y ushr 1) * p.uvStride + (x ushr 1) * p.uvPixelStride
        if (yIdx < 0 || yIdx >= p.y.limit() || uvIdx < 0 || uvIdx >= p.u.limit() || uvIdx >= p.v.limit()) {
            return 0
        }
        val yv = p.y.get(yIdx).toInt() and 0xff
        val cb = (p.u.get(uvIdx).toInt() and 0xff) - 128
        val cr = (p.v.get(uvIdx).toInt() and 0xff) - 128
        val r = (yv + ((359 * cr + 128) shr 8)).coerceIn(0, 255)
        val g = (yv - ((88 * cb + 183 * cr + 128) shr 8)).coerceIn(0, 255)
        val b = (yv + ((454 * cb + 128) shr 8)).coerceIn(0, 255)
        return (yv shl 24) or (r shl 16) or (g shl 8) or b
    }

    private fun pixelResponse(r: Int, g: Int, b: Int, mode: Int): Int = when (mode) {
        MODE_GREEN -> greenResponse(r, g, b)
        MODE_AUTO -> max(redResponse(r, g, b), greenResponse(r, g, b))
        else -> redResponse(r, g, b)
    }

    private fun effSatFloor(mx: Int, baseSat: Int): Int = when {
        baseSat <= 22 || mx <= 165 -> baseSat
        mx >= 240 -> 22
        else -> baseSat - ((baseSat - 22) * (mx - 165)) / 75
    }

    private fun redResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        val sat = effSatFloor(mx, MIN_CORE_SAT)
        if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0
        val ok = if (r == mx) {
            if (g >= b) {
                60 * (g - b) < 18 * c
            } else {
                r >= 165 || 10 * (r - b) >= 3 * c
            }
        } else {
            false
        }
        return if (ok) c else 0
    }

    private fun greenResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        val sat = effSatFloor(mx, MIN_CORE_SAT)
        if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0
        val ok = when {
            r == mx -> false
            g == mx -> 60 * (b - r) >= -41 * c
            g >= 200 && b >= 230 && g > r + 40 -> 60 * (r - g) < -42 * c
            else -> 60 * (r - g) < -48 * c
        }
        return if (ok) c else 0
    }

    /**
     * Halo-zone green response used ONLY when probing immediately outside a bright saturated/clipped
     * core (`peakLuma >= 215` or `G >= 245`). Matches `laser.rs`'s luma-adaptive saturation taper
     * and tolerates mild Bayer R-bleed on bright warm surfaces (`G >= 230`, hue >= 70°) plus bright
     * tungsten cyan-shifted cores (`G >= 200, B >= 230`, hue < 198°), while pure white lamps
     * (`R ≈ G ≈ B`, `c < 22`) still score 0.
     */
    private fun greenHaloResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        val sat = effSatFloor(mx, MIN_HALO_SAT)
        if (c == 0 || 510 * c < (2 * sat - 1) * mx) return 0
        val ok = when {
            r == mx -> false
            g == mx -> if (g >= 230) 60 * (b - r) >= -50 * c else 60 * (b - r) >= -41 * c
            g >= 200 && b >= 230 && g > r + 40 -> 60 * (r - g) < -42 * c
            else -> 60 * (r - g) < -48 * c
        }
        return if (ok) c else 0
    }

    private val hasNativeRidgeFilter: Boolean by lazy {
        try {
            NativeLib.hasSuperVins
        } catch (_: Throwable) {
            false
        }
    }

    private const val MODE_RED = 0
    private const val MODE_GREEN = 1
    private const val MODE_AUTO = 2

    private const val RIDGE_PASS = 0
    private const val FAIL_EDGE = 1
    private const val FAIL_SAT_HALO = 2
    private const val FAIL_CORE = 3
    private const val FAIL_PEAK = 4
    private const val FAIL_SUB_INK = 5
    private const val FAIL_SHOULDER = 6

    private const val MIN_PASS_POINTS = 10
    private const val MIN_STRIPE_SPAN_PX = 30f
    private const val MIN_CORE_SAT = 52
    private const val MIN_HALO_SAT = 44
    private const val MIN_CORE_RESPONSE = 32
    private const val MIN_DOM_CHANNEL = 95
    private const val MIN_CHROMA_CONTRAST = 24
    private const val MIN_DOM_CONTRAST = 22
    private const val MAX_SHOULDER_RATIO = 0.60f
    internal const val MIN_QUALITY_Q8: Byte = 25.toByte()
    internal const val DEFAULT_QUALITY_Q8: Byte = 192.toByte()
}
