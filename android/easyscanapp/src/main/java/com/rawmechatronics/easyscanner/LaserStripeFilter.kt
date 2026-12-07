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

    /**
     * Verifies `LASER_RAW` points in [result] against the live YUV frame per-point (with
     * local continuity bridging across 1–2 px texture/edge notches). Clean narrow-ridge
     * segments are kept while background false-positive segments are stripped from
     * `LASER_RAW`, `LASER_IN`, `LASER_OUT`, and `LASER_CAM`. If fewer than [MIN_PASS_POINTS]
     * survive overall, all laser layers are cleared.
     */
    fun filterInPlace(
        result: FrameResult,
        planes: YuvPlanes,
        color: String,
        skipSpatialBand: Boolean = false,
        dist: DoubleArray? = null,
    ): Verdict {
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
        if (!hasAnyLaser) return Verdict(true, 0, 0)
        if (rawOffset < 0 || rawCount < MIN_PASS_POINTS) {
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
        val minSegPts = max(8, (14f * scale).roundToInt())
        val minSegSpan = MIN_STRIPE_SPAN_PX * scale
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

        for (i in 0 until count) {
            val px = coords[offset + i * 2]
            val py = coords[offset + i * 2 + 1]
            if (!px.isFinite() || !py.isFinite()) continue
            val i0 = max(0, i - 3)
            val i1 = min(count - 1, i + 3)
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
            if (isRidgePoint(planes, px, py, nx, ny, coreOff, midDist, shDist, shOuter, mode)) {
                rawPass[i] = true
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
            return keep
        }
        val horizontal = (kMaxX - kMinX) >= (kMaxY - kMinY)
        val majorSpan = if (horizontal) (kMaxX - kMinX) else (kMaxY - kMinY)
        if (majorSpan < MIN_STRIPE_SPAN_PX * scale) {
            keep.fill(false)
            return keep
        }
        // When a 3D Scan Box is active, the 3D box itself strictly excludes the room — keep 100%
        // of every verified laser ridge pixel across the entire frame with no spatial band cap!
        if (skipSpatialBand) return keep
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
        for (i in 0 until count) {
            if (!keep[i]) continue
            val minor = if (horizontal) coords[offset + i * 2 + 1] else coords[offset + i * 2]
            if (abs(minor - bestCenter) > bandHalf) {
                keep[i] = false
            } else {
                val major = if (horizontal) coords[offset + i * 2] else coords[offset + i * 2 + 1]
                if (major < postSpanMin) postSpanMin = major
                if (major > postSpanMax) postSpanMax = major
                finalKept++
            }
        }
        if (finalKept < MIN_PASS_POINTS || (postSpanMax - postSpanMin) < MIN_STRIPE_SPAN_PX * scale) {
            keep.fill(false)
        }
        return keep
    }

    /**
     * Compacts `LASER_RAW`, `LASER_IN`, `LASER_OUT`, `LASER_FIT`, and `LASER_CAM` layers in-place
     * to keep only points passing [keep], and emits `LASER_RAW` strictly before any `LASER_IN` /
     * `LASER_OUT` layer so downstream consumers never read unfiltered `LASER_IN`.
     */
    private fun compactLaserLayers(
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
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        if (isNearKeptPoint(keptX, keptY, keptRawCount, px, py, 4f)) {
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
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        if (isNearKeptPoint(keptX, keptY, keptRawCount, px, py, 4f)) {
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
                if (count == rawCount) {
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
                        var near = false
                        for (j in 0 until keptRawCount) {
                            val dx = px - keptX[j]
                            val dy = py - keptY[j]
                            if (dx * dx + dy * dy <= 16f) { near = true; break }
                        }
                        if (near) {
                            data[write++] = data[off]
                            data[write++] = data[off + 1]
                            data[write++] = data[off + 2]
                            kept++
                        }
                    }
                } else {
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

    private fun isNearKeptPoint(
        kx: FloatArray,
        ky: FloatArray,
        kCount: Int,
        x: Float,
        y: Float,
        dist2: Float,
    ): Boolean {
        if (!x.isFinite() || !y.isFinite()) return false
        for (j in 0 until kCount) {
            val dx = x - kx[j]
            val dy = y - ky[j]
            if (dx * dx + dy * dy <= dist2) return true
        }
        return false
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

    private fun isRidgePoint(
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
    ): Boolean {
        // Check that both shoulders stay inside the image; skip margin points gracefully.
        val lx1 = (px - nx * shDist).roundToInt()
        val ly1 = (py - ny * shDist).roundToInt()
        val rx1 = (px + nx * shDist).roundToInt()
        val ry1 = (py + ny * shDist).roundToInt()
        if (lx1 < 0 || lx1 >= p.width || ly1 < 0 || ly1 >= p.height ||
            rx1 < 0 || rx1 >= p.width || ry1 < 0 || ry1 >= p.height
        ) {
            return false
        }

        val c0 = sampleRgb(p, px.roundToInt().coerceIn(0, p.width - 1), py.roundToInt().coerceIn(0, p.height - 1))
        val c0R = (c0 ushr 16) and 0xff
        val c0G = (c0 ushr 8) and 0xff
        val c0B = c0 and 0xff
        val c0Resp = pixelResponse(c0R, c0G, c0B, mode)

        // Peak response, dominant channel, and luma across the tight core [-coreOff..+coreOff].
        // Only expand to ±2*coreOff when the center is white-hot saturated (luma >= 215) to pick
        // up its flanking magenta/red halo without widening non-saturated sticker searches.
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
        if (peakLuma >= 215 && peakResp < MIN_CORE_RESPONSE) {
            for (k in intArrayOf(-2, 2)) {
                val sx = (px + nx * (k * coreOff)).roundToInt().coerceIn(0, p.width - 1)
                val sy = (py + ny * (k * coreOff)).roundToInt().coerceIn(0, p.height - 1)
                val rgb = sampleRgb(p, sx, sy)
                val r = (rgb ushr 16) and 0xff
                val g = (rgb ushr 8) and 0xff
                val b = rgb and 0xff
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
            }
        }
        // Real laser stripes have strong laser-hue chroma and bright dominant channel.
        if (peakResp < MIN_CORE_RESPONSE || peakDom < MIN_DOM_CHANNEL) return false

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
                return false
            }
        }

        // Sample both the tight shoulder (sharp stripe) and wide outer shoulder (slightly defocused
        // secondary depth on the laser line) and take the cleaner/lower background shoulder on each
        // side so defocused segments at a second depth are still detected for multi-depth Focus Sweep!
        val lx2 = (px - nx * shOuter).roundToInt().coerceIn(0, p.width - 1)
        val ly2 = (py - ny * shOuter).roundToInt().coerceIn(0, p.height - 1)
        val rx2 = (px + nx * shOuter).roundToInt().coerceIn(0, p.width - 1)
        val ry2 = (py + ny * shOuter).roundToInt().coerceIn(0, p.height - 1)

        val l1 = sampleRgb(p, lx1, ly1)
        val l2 = sampleRgb(p, lx2, ly2)
        val r1 = sampleRgb(p, rx1, ry1)
        val r2 = sampleRgb(p, rx2, ry2)

        val l1R = (l1 ushr 16) and 0xff; val l1G = (l1 ushr 8) and 0xff; val l1B = l1 and 0xff; val l1Y = (l1 ushr 24) and 0xff
        val l2R = (l2 ushr 16) and 0xff; val l2G = (l2 ushr 8) and 0xff; val l2B = l2 and 0xff; val l2Y = (l2 ushr 24) and 0xff
        val r1R = (r1 ushr 16) and 0xff; val r1G = (r1 ushr 8) and 0xff; val r1B = r1 and 0xff; val r1Y = (r1 ushr 24) and 0xff
        val r2R = (r2 ushr 16) and 0xff; val r2G = (r2 ushr 8) and 0xff; val r2B = r2 and 0xff; val r2Y = (r2 ushr 24) and 0xff

        // Subtractive-ink rejection on colored plastic: a real red laser ADDS photons and never
        // absorbs blue below both shoulders when sitting on a blue plastic surface.
        if (!isGreenCore && peakLuma < 215) {
            val lb = max(l1B, l2B); val lr = min(l1R, l2R)
            val rb = max(r1B, r2B); val rr = min(r1R, r2R)
            if (lb > lr + 12 && rb > rr + 12 && coreB + 12 < min(lb, rb)) {
                return false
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

        // Spectral purity check: a 650 nm red laser adds R (never large G like orange/tan stickers);
        // a 520 nm green laser adds G (never large R).
        val maxShOrth = if (isGreenCore) max(min(l1R, l2R), min(r1R, r2R)) else max(min(l1G, l2G), min(r1G, r2G))
        val coreOrth = if (isGreenCore) coreR else coreG
        val dOrth = max(0, coreOrth - maxShOrth)
        val spectralOk = peakLuma >= 215 || dOrth.toFloat() <= 0.32f * max(1, dDom).toFloat()

        // Self-luminous check: a real laser ADDS photons to the surface, so its dominant channel
        // must be brighter than BOTH shoulders (rejects printed red ink, logos, and warm edges on
        // light surfaces which absorb G/B without exceeding the surrounding surface's red level).
        val domProminent = spectralOk && (dDom >= MIN_DOM_CONTRAST ||
            (peakDom >= 245 && maxShoulderDom <= 232))

        // Strict narrow-ridge check: peak must stand clearly above BOTH shoulders in chroma & dominant channel.
        if (domProminent &&
            peakResp - maxShoulderResp >= MIN_CHROMA_CONTRAST &&
            maxShoulderResp <= (peakResp * MAX_SHOULDER_RATIO).toInt()
        ) {
            return true
        }

        // Fallback for an oversaturated white-hot laser core crossing a red/green object:
        // luma spikes sharply above both shoulders while still carrying strong laser-hue halo.
        val leftLuma = (l1Y + l2Y) / 2
        val rightLuma = (r1Y + r2Y) / 2
        val maxShoulderLuma = max(leftLuma, rightLuma)
        return peakLuma >= 215 && (peakLuma - maxShoulderLuma) >= 48 && peakResp >= MIN_CORE_RESPONSE
    }

    /** Returns `(luma << 24) | (r << 16) | (g << 8) | b` from JFIF BT.601 YUV. */
    private fun sampleRgb(p: YuvPlanes, x: Int, y: Int): Int {
        val yIdx = y * p.yStride + x
        val uvIdx = (y ushr 1) * p.uvStride + (x ushr 1) * p.uvPixelStride
        if (yIdx < 0 || yIdx >= p.y.limit() ||
            uvIdx < 0 || uvIdx >= p.u.limit() || uvIdx >= p.v.limit()
        ) {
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

    private fun redResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        if (c == 0 || 510 * c < (2 * MIN_CORE_SAT - 1) * mx) return 0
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
        if (c == 0 || 510 * c < (2 * MIN_CORE_SAT - 1) * mx) return 0
        val ok = when {
            r == mx -> false
            g == mx -> 60 * (b - r) >= -41 * c
            else -> 60 * (r - g) < -59 * c
        }
        return if (ok) c else 0
    }

    private const val MODE_RED = 0
    private const val MODE_GREEN = 1
    private const val MODE_AUTO = 2

    private const val MIN_PASS_POINTS = 10
    private const val MIN_STRIPE_SPAN_PX = 30f
    private const val MIN_CORE_SAT = 72
    private const val MIN_CORE_RESPONSE = 48
    private const val MIN_DOM_CHANNEL = 125
    private const val MIN_CHROMA_CONTRAST = 34
    private const val MIN_DOM_CONTRAST = 30
    private const val MAX_SHOULDER_RATIO = 0.60f
}
