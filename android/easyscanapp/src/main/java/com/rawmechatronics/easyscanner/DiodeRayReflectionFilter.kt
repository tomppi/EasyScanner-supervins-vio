package com.rawmechatronics.easyscanner

import java.io.File
import java.util.Locale
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sqrt

/**
 * Physical single-diode optical-monotonicity reflection filter (`DiodeRayV3`) and passive
 * online laser-diode longitudinal offset estimator (`Auto-Ly`).
 *
 * Physical invariant:
 * A line laser radiates from ONE fixed 3D diode origin `L_cam = P0 + L_long * e_long` on the
 * calibrated laser plane `n · X = d`. Along any single fan ray `theta = atan2(v_long, v_z)`,
 * an opaque foreground surface at radius `r_1` physically blocks the laser beam from illuminating
 * a second opaque surface at `r_2 >= r_1 + 12 mm`.
 *
 * This complements Ultrawide stereo epipolar gating (`UWv4`):
 * - Catches degenerate perpendicular mirrors (`n_laser ⊥ n_table`, where the virtual reflection
 *   lies exact on the laser plane with zero UW disparity!) because the virtual image sits strictly
 *   behind the directly illuminated mirror surface along the same diode ray.
 * - Works even on single-camera phones with no Ultrawide stream.
 * - Self-protects against a physically moved laser mount via a live UW consistency fuse: if
 *   `DiodeRayV3` ever disagrees with >35% of strongly UW-confirmed points, it bypasses safely
 *   and re-converges `Auto-Ly`.
 */
object DiodeRayReflectionFilter {

    private val hasNativeDiodeFilter: Boolean by lazy {
        runCatching { NativeLib.hasSuperVins }.getOrDefault(false)
    }

    private const val BIN_RAD = 0.0022
    private const val MIN_KEEP_POINTS = 8
    private const val CROSS_SEG_COLLISION_MM = 12.0
    private const val WITHIN_SEG_SHADOW_MM = 14.0
    private const val HYSTERESIS_SHADOW_MM = 2.5
    private const val HYSTERESIS_MIN_SEED = 10

    data class FilterResult(
        val applied: Boolean,
        val keep: BooleanArray,
        val keptCount: Int,
        val droppedCount: Int,
        val uwMismatch: Boolean = false,
        val bypassReason: String = "",
    )

    /**
     * Orthonormal laser-sheet basis `(P0, e_long, e_z)` for plane `n · X = d` (`d > 0`, `|n| = 1`):
     * - `P0 = n * d` is the closest point on the laser plane to the Wide camera origin.
     * - `e_z` is the unit forward axis inside the laser sheet (aligned with camera `+Z`).
     * - `e_long` is the unit long axis along the stripe inside the laser sheet (canonically `+Y`
     *   for vertical lasers `|nx| >= |ny|`, or `+X` for horizontal lasers `|ny| > |nx|`).
     */
    internal class SheetBasis(
        val p0x: Double, val p0y: Double, val p0z: Double,
        val eLongX: Double, val eLongY: Double, val eLongZ: Double,
        val eZx: Double, val eZy: Double, val eZz: Double,
        val nx: Double, val ny: Double, val nz: Double, val dMm: Double,
    ) {
        fun diodeOrigin(offsetMm: Double): DoubleArray = doubleArrayOf(
            p0x + eLongX * offsetMm,
            p0y + eLongY * offsetMm,
            p0z + eLongZ * offsetMm,
        )

        companion object {
            fun fromPlane(planeNx: Double, planeNy: Double, planeNz: Double, planeDMm: Double): SheetBasis? {
                val len = sqrt(planeNx * planeNx + planeNy * planeNy + planeNz * planeNz)
                if (!len.isFinite() || len < 1e-6 || !planeDMm.isFinite()) return null
                var nx = planeNx / len
                var ny = planeNy / len
                var nz = planeNz / len
                var d = planeDMm / len
                if (d < 0.0) {
                    nx = -nx; ny = -ny; nz = -nz; d = -d
                }
                if (d < 15.0) return null

                // Forward axis e_z = normalize((0,0,1) - n * nz)
                var ezx = -nx * nz
                var ezy = -ny * nz
                var ezz = 1.0 - nz * nz
                val ezLen = sqrt(ezx * ezx + ezy * ezy + ezz * ezz)
                if (!ezLen.isFinite() || ezLen < 1e-4) return null
                ezx /= ezLen; ezy /= ezLen; ezz /= ezLen

                // Long axis e_long = normalize(n × e_z), canonical sign (+Y vertical, +X horizontal)
                var elx = ny * ezz - nz * ezy
                var ely = nz * ezx - nx * ezz
                var elz = nx * ezy - ny * ezx
                val elLen = sqrt(elx * elx + ely * ely + elz * elz)
                if (!elLen.isFinite() || elLen < 1e-4) return null
                elx /= elLen; ely /= elLen; elz /= elLen
                val vertical = abs(nx) >= abs(ny)
                if ((vertical && ely < 0.0) || (!vertical && elx < 0.0)) {
                    elx = -elx; ely = -ely; elz = -elz
                }
                return SheetBasis(
                    p0x = nx * d, p0y = ny * d, p0z = nz * d,
                    eLongX = elx, eLongY = ely, eLongZ = elz,
                    eZx = ezx, eZy = ezy, eZz = ezz,
                    nx = nx, ny = ny, nz = nz, dMm = d,
                )
            }
        }
    }

    /** Splits ordered 2D stripe points into contiguous segment index ranges `[start, end)`. */
    internal fun splitSegments(
        data: FloatArray,
        offset: Int,
        count: Int,
        maxGapPx: Float,
    ): IntArray {
        val g2 = maxGapPx * maxGapPx
        var cap = 16
        var out = IntArray(cap * 2)
        var nSeg = 0
        var s0 = 0
        while (s0 < count) {
            var s1 = s0 + 1
            while (s1 < count) {
                val dx = data[offset + s1 * 2] - data[offset + (s1 - 1) * 2]
                val dy = data[offset + s1 * 2 + 1] - data[offset + (s1 - 1) * 2 + 1]
                if (!dx.isFinite() || !dy.isFinite() || dx * dx + dy * dy > g2) break
                s1++
            }
            if (nSeg >= cap) {
                cap *= 2
                out = out.copyOf(cap * 2)
            }
            out[nSeg * 2] = s0
            out[nSeg * 2 + 1] = s1
            nSeg++
            s0 = s1
        }
        return if (nSeg * 2 == out.size) out else out.copyOf(nSeg * 2)
    }

    /**
     * Computes the `DiodeRayV3` keep mask for `LASER_RAW` points `[rawOffset .. rawOffset + rawCount*2)`.
     *
     * When [uwErrNorm] and [uwKeep] are provided (from `UWv4`), segments are ranked using both
     * UW confirmation quality and length/brightness, and a live UW consistency fuse guards against
     * a physically moved laser mount.
     */
    fun computeKeepMask(
        data: FloatArray,
        rawOffset: Int,
        rawCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        planeNx: Double,
        planeNy: Double,
        planeNz: Double,
        planeDMm: Double,
        diodeOffsetMm: Double,
        laserColor: String = "green",
        wideYuv: LaserStripeFilter.YuvPlanes? = null,
        uwErrNorm: DoubleArray? = null,
        uwKeep: BooleanArray? = null,
    ): FilterResult {
        val allTrue = BooleanArray(rawCount) { true }
        if (rawCount < MIN_KEEP_POINTS || !diodeOffsetMm.isFinite()) {
            return FilterResult(false, allTrue, rawCount, 0, bypassReason = "no_offset")
        }
        val basis = SheetBasis.fromPlane(planeNx, planeNy, planeNz, planeDMm)
            ?: return FilterResult(false, allTrue, rawCount, 0, bypassReason = "bad_plane")
        if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0) {
            return FilterResult(false, allTrue, rawCount, 0, bypassReason = "bad_cam")
        }

        val wideScale = (max(wideCam.width, wideCam.height) / 960.0).coerceIn(0.6, 2.5)
        val segs = splitSegments(data, rawOffset, rawCount, (14.0 * wideScale).toFloat())
        val nSeg = segs.size / 2
        if (nSeg == 0) return FilterResult(false, allTrue, rawCount, 0, bypassReason = "no_segs")

        val diode = basis.diodeOrigin(diodeOffsetMm)
        val lx = diode[0]; val ly = diode[1]; val lz = diode[2]
        val isGreen = laserColor.equals("green", ignoreCase = true)
        val isRed = laserColor.equals("red", ignoreCase = true)

        val ptR = DoubleArray(rawCount) { Double.NaN }
        val ptBin = IntArray(rawCount) { Int.MIN_VALUE }
        val ptBright = DoubleArray(rawCount)
        val normW = DoubleArray(2)

        for (i in 0 until rawCount) {
            val uW = data[rawOffset + i * 2].toDouble()
            val vW = data[rawOffset + i * 2 + 1].toDouble()
            if (!uW.isFinite() || !vW.isFinite()) continue
            StereoLaserTriangulator.undistortPixel(uW, vW, wideCam, normW)
            val dxW = normW[0]; val dyW = normW[1]
            val denom = basis.nx * dxW + basis.ny * dyW + basis.nz
            if (denom.isFinite() && abs(denom) > 0.025) {
                val z = basis.dMm / denom
                if (z in 50.0..1600.0) {
                    val px = dxW * z - lx
                    val py = dyW * z - ly
                    val pz = z - lz
                    val vLong = px * basis.eLongX + py * basis.eLongY + pz * basis.eLongZ
                    val vZ = px * basis.eZx + py * basis.eZy + pz * basis.eZz
                    ptR[i] = sqrt(px * px + py * py + pz * pz)
                    ptBin[i] = floor(atan2(vLong, vZ) / BIN_RAD).toInt()
                }
            }
            if (wideYuv != null) {
                val rgb = sampleWideRgb(wideYuv, uW.roundToInt(), vW.roundToInt())
                val yv = (rgb ushr 24) and 0xff
                val r = (rgb ushr 16) and 0xff
                val g = (rgb ushr 8) and 0xff
                val b = rgb and 0xff
                val dom = when {
                    isGreen -> (g - max(r, b)).coerceAtLeast(0)
                    isRed -> (r - max(g, b)).coerceAtLeast(0)
                    else -> max(g - max(r, b), r - max(g, b)).coerceAtLeast(0)
                }
                ptBright[i] = dom.toDouble() + 0.35 * yv.toDouble()
            } else {
                ptBright[i] = 120.0
            }
        }

        // Rank segments by UW confirmation bonus + length^0.85 * brightness factor
        val segScore = DoubleArray(nSeg)
        val segMedUw = DoubleArray(nSeg) { Double.NaN }
        val tmpBuf = DoubleArray(rawCount)
        for (si in 0 until nSeg) {
            val a = segs[si * 2]
            val b = segs[si * 2 + 1]
            val len = b - a
            for (k in 0 until len) tmpBuf[k] = ptBright[a + k]
            tmpBuf.sort(0, len)
            val mbr = tmpBuf[len / 2]

            var uwBonus = 0.0
            if (uwErrNorm != null) {
                var uwN = 0
                for (k in a until b) {
                    val e = uwErrNorm[k]
                    if (e.isFinite()) tmpBuf[uwN++] = e
                }
                if (uwN >= 4) {
                    tmpBuf.sort(0, uwN)
                    val mu = tmpBuf[uwN / 2]
                    segMedUw[si] = mu
                    uwBonus = when {
                        mu <= 1.1 -> 220.0
                        mu <= 1.7 -> 50.0
                        else -> -300.0 * min(mu - 1.4, 5.0)
                    }
                }
            }
            segScore[si] = uwBonus + len.toDouble().pow(0.85) * (0.5 + mbr / 180.0)
        }

        val order = IntArray(nSeg) { it }
        // Insertion sort (nSeg is typically 1..15)
        for (i in 1 until nSeg) {
            val cur = order[i]
            val curSc = segScore[cur]
            var j = i - 1
            while (j >= 0 && segScore[order[j]] < curSc) {
                order[j + 1] = order[j]
                j--
            }
            order[j + 1] = cur
        }

        // Compact flat hash/array map for diode ray bins (typical bin range ~[-700..+700])
        val claimedSeg = HashMap<Int, Int>(rawCount)
        val claimedR = HashMap<Int, Double>(rawCount)
        val keep = BooleanArray(rawCount) { true }
        val collided = BooleanArray(rawCount)

        // Pass 1: Cross-segment single-ray occlusion
        for (oi in 0 until nSeg) {
            val si = order[oi]
            val a = segs[si * 2]
            val b = segs[si * 2 + 1]
            val segLen = b - a
            var colCnt = 0
            for (k in a until b) {
                collided[k] = false
                val bn = ptBin[k]
                if (bn == Int.MIN_VALUE) continue
                val rk = ptR[k]
                val wSi = claimedSeg[bn]
                if (wSi != null && wSi != si) {
                    val wR = claimedR[bn] ?: continue
                    if (abs(rk - wR) >= CROSS_SEG_COLLISION_MM) {
                        val uwBetter = segMedUw[si].isFinite() && segMedUw[wSi].isFinite() &&
                            segMedUw[si] + 0.5 < segMedUw[wSi]
                        if (!uwBetter) {
                            collided[k] = true
                            colCnt++
                        }
                    }
                }
            }
            if (colCnt * 100 >= segLen * 45) {
                for (k in a until b) keep[k] = false
            } else {
                for (k in a until b) {
                    if (collided[k]) {
                        keep[k] = false
                    } else if (ptBin[k] != Int.MIN_VALUE && (uwKeep == null || uwKeep[k])) {
                        val bn = ptBin[k]
                        val prevR = claimedR[bn]
                        if (prevR == null || ptR[k] < prevR) {
                            claimedSeg[bn] = si
                            claimedR[bn] = ptR[k]
                        }
                    }
                }
            }
        }

        // Pass 2: Within-segment strict physical shadow (catches crease-connected mirrors)
        val minRInBin = HashMap<Int, Double>(rawCount)
        val minIdxInBin = HashMap<Int, Int>(rawCount)
        for (k in 0 until rawCount) {
            if (!keep[k] || ptBin[k] == Int.MIN_VALUE) continue
            if (uwKeep != null && !uwKeep[k]) continue
            if (uwErrNorm != null && uwErrNorm[k].isFinite() && uwErrNorm[k] > 1.5) continue
            val bn = ptBin[k]
            val prevR = minRInBin[bn]
            if (prevR == null || ptR[k] < prevR) {
                minRInBin[bn] = ptR[k]
                minIdxInBin[bn] = k
            }
        }

        val minDist2Pass2 = (6.0 * wideScale) * (6.0 * wideScale)
        val minDist2Hyst = (3.0 * wideScale) * (3.0 * wideScale)
        val pass2Drop = BooleanArray(rawCount)
        for (k in 0 until rawCount) {
            if (!keep[k] || ptBin[k] == Int.MIN_VALUE) continue
            val bn = ptBin[k]
            val rMin = minRInBin[bn] ?: continue
            val j = minIdxInBin[bn] ?: continue
            if (abs(k - j) >= 12 && ptR[k] >= rMin + WITHIN_SEG_SHADOW_MM) {
                val dx = (data[rawOffset + k * 2] - data[rawOffset + j * 2]).toDouble()
                val dy = (data[rawOffset + k * 2 + 1] - data[rawOffset + j * 2 + 1]).toDouble()
                if (dx * dx + dy * dy >= minDist2Pass2) {
                    keep[k] = false
                    pass2Drop[k] = true
                }
            }
        }

        // Pass 2b: Crease hysteresis walk-back from strong shadow-zone mirror tails (>= 10 pts
        // strictly >= 14 mm behind a closer illuminated point in the same diode ray bin).
        for (si in 0 until nSeg) {
            val a = segs[si * 2]
            val b = segs[si * 2 + 1]
            var k = a
            while (k < b) {
                if (!pass2Drop[k]) { k++; continue }
                val j0 = k
                while (k < b && pass2Drop[k]) k++
                val j1 = k
                if (j1 - j0 >= HYSTERESIS_MIN_SEED) {
                    var p = j0
                    while (p > a) {
                        p--
                        if (!keep[p] || ptBin[p] == Int.MIN_VALUE) break
                        val bn = ptBin[p]
                        val rMin = minRInBin[bn] ?: break
                        val j = minIdxInBin[bn] ?: break
                        if (abs(p - j) >= 4 && ptR[p] >= rMin + HYSTERESIS_SHADOW_MM) {
                            val dx = (data[rawOffset + p * 2] - data[rawOffset + j * 2]).toDouble()
                            val dy = (data[rawOffset + p * 2 + 1] - data[rawOffset + j * 2 + 1]).toDouble()
                            if (dx * dx + dy * dy >= minDist2Hyst) {
                                keep[p] = false
                                continue
                            }
                        }
                        break
                    }
                    var q = j1
                    while (q < b) {
                        if (!keep[q] || ptBin[q] == Int.MIN_VALUE) break
                        val bn = ptBin[q]
                        val rMin = minRInBin[bn] ?: break
                        val j = minIdxInBin[bn] ?: break
                        if (abs(q - j) >= 4 && ptR[q] >= rMin + HYSTERESIS_SHADOW_MM) {
                            val dx = (data[rawOffset + q * 2] - data[rawOffset + j * 2]).toDouble()
                            val dy = (data[rawOffset + q * 2 + 1] - data[rawOffset + j * 2 + 1]).toDouble()
                            if (dx * dx + dy * dy >= minDist2Hyst) {
                                keep[q] = false
                                q++
                                continue
                            }
                        }
                        break
                    }
                }
            }
        }

        // Self-protection fuse against shifted laser slider / wrong diodeOffsetMm:
        // When UW is active, if DiodeRayV3 tries to reject >35% of strongly UW-confirmed points,
        // bypass safely so real oblique-shadow geometry is never lost.
        if (uwErrNorm != null && uwKeep != null) {
            var strongUwTotal = 0
            var strongUwDropped = 0
            for (k in 0 until rawCount) {
                if (uwKeep[k] && uwErrNorm[k].isFinite() && uwErrNorm[k] <= 0.85) {
                    strongUwTotal++
                    if (!keep[k]) strongUwDropped++
                }
            }
            if (strongUwTotal >= 50 && strongUwDropped >= 40 && strongUwDropped * 100 > strongUwTotal * 48) {
                return FilterResult(
                    applied = false,
                    keep = allTrue,
                    keptCount = rawCount,
                    droppedCount = 0,
                    uwMismatch = true,
                    bypassReason = "diode_uw_mismatch_${strongUwDropped}/${strongUwTotal}",
                )
            }
        }

        var keptCount = 0
        for (b in keep) if (b) keptCount++
        if (keptCount < MIN_KEEP_POINTS) {
            return FilterResult(false, allTrue, rawCount, 0, bypassReason = "few_kept")
        }
        return FilterResult(
            applied = true,
            keep = keep,
            keptCount = keptCount,
            droppedCount = rawCount - keptCount,
        )
    }

    /**
     * Standalone single-camera entrypoint when Ultrawide is unavailable (e.g. single-cam phone or
     * temporary UW frame drop) and `diodeOffsetMm` is already calibrated.
     */
    fun filterInPlace(
        result: FrameResult,
        wideCam: StereoLaserTriangulator.CameraModel,
        planeNx: Double,
        planeNy: Double,
        planeNz: Double,
        planeDMm: Double,
        diodeOffsetMm: Double,
        laserColor: String = "green",
        wideYuv: LaserStripeFilter.YuvPlanes? = null,
        dist: DoubleArray? = wideCam.dist,
    ): FilterResult {
        var rawOffset = -1
        var rawCount = 0
        result.forEachLayer { kind, stride, count, offset ->
            if (kind == FrameResult.Layer.LASER_RAW && stride == 2 && count > 0) {
                rawOffset = offset
                rawCount = count
            }
        }
        if (rawOffset < 0 || rawCount < MIN_KEEP_POINTS) {
            return FilterResult(false, BooleanArray(0), rawCount, 0, bypassReason = "few_raw")
        }
        if (hasNativeDiodeFilter) {
            val nativeRes = runCatching {
                val wideCam11 = doubleArrayOf(
                    wideCam.width.toDouble(), wideCam.height.toDouble(),
                    wideCam.fx, wideCam.fy, wideCam.cx, wideCam.cy,
                    wideCam.dist.getOrElse(0) { 0.0 }, wideCam.dist.getOrElse(1) { 0.0 },
                    wideCam.dist.getOrElse(2) { 0.0 }, wideCam.dist.getOrElse(3) { 0.0 },
                    wideCam.dist.getOrElse(4) { 0.0 },
                )
                val mode = when {
                    laserColor.equals("green", ignoreCase = true) -> 1
                    laserColor.equals("auto", ignoreCase = true) -> 2
                    else -> 0
                }
                val maskBytes = ByteArray(rawCount)
                val counts5 = IntArray(5)
                val yLim = wideYuv?.y?.limit() ?: 0
                val uvLim = if (wideYuv != null) min(wideYuv.u.limit(), wideYuv.v.limit()) else 0
                val ok = NativeLib.nativeDiodeRayFilterInPlace(
                    frameData = result.data,
                    frameLength = result.length,
                    wideCam11 = wideCam11,
                    planeNx = planeNx, planeNy = planeNy, planeNz = planeNz, planeDMm = planeDMm,
                    diodeOffsetMm = diodeOffsetMm,
                    mode = mode,
                    wideYBuf = wideYuv?.y, wideUBuf = wideYuv?.u, wideVBuf = wideYuv?.v,
                    wideYLimit = yLim, wideUvLimit = uvLim,
                    wideYStride = wideYuv?.yStride ?: 0,
                    wideUvStride = wideYuv?.uvStride ?: 0,
                    wideUvPixStride = wideYuv?.uvPixelStride ?: 0,
                    compactDist5 = dist,
                    estBins42 = null,
                    estState6 = null,
                    outKeepMask = maskBytes,
                    outCounts5 = counts5,
                )
                if (!ok && counts5[1] == 0 && counts5[4] == 0) return@runCatching null
                val applied = counts5[0] == 1
                if (applied && counts5[2] > 0 && counts5[3] > 0) {
                    result.length = counts5[3]
                }
                val keepBool = BooleanArray(rawCount) { maskBytes[it].toInt() != 0 }
                val reason = when (counts5[4]) {
                    1 -> "few_raw"
                    2 -> "no_offset"
                    3 -> "bad_plane"
                    4 -> "bad_cam"
                    5 -> "no_segs"
                    6 -> "few_kept"
                    7 -> "diode_uw_mismatch"
                    else -> ""
                }
                FilterResult(
                    applied = applied,
                    keep = keepBool,
                    keptCount = counts5[1],
                    droppedCount = counts5[2],
                    uwMismatch = counts5[4] == 7,
                    bypassReason = reason,
                )
            }.getOrNull()
            if (nativeRes != null) return nativeRes
        }
        val r = computeKeepMask(
            data = result.data,
            rawOffset = rawOffset,
            rawCount = rawCount,
            wideCam = wideCam,
            planeNx = planeNx, planeNy = planeNy, planeNz = planeNz, planeDMm = planeDMm,
            diodeOffsetMm = diodeOffsetMm,
            laserColor = laserColor,
            wideYuv = wideYuv,
        )
        if (r.applied && r.droppedCount > 0) {
            LaserStripeFilter.compactLaserLayers(result, rawOffset, rawCount, r.keep, r.keptCount, dist)
        }
        return r
    }

    private fun sampleWideRgb(p: LaserStripeFilter.YuvPlanes, xi: Int, yi: Int): Int {
        val x = xi.coerceIn(0, p.width - 1)
        val y = yi.coerceIn(0, p.height - 1)
        val yIdx = y * p.yStride + x
        val uvIdx = (y ushr 1) * p.uvStride + (x ushr 1) * p.uvPixelStride
        if (yIdx < 0 || yIdx >= p.y.limit() || uvIdx < 0 || uvIdx >= p.u.limit() || uvIdx >= p.v.limit()) return 0
        val yv = p.y.get(yIdx).toInt() and 0xff
        val cb = (p.u.get(uvIdx).toInt() and 0xff) - 128
        val cr = (p.v.get(uvIdx).toInt() and 0xff) - 128
        val r = (yv + ((359 * cr + 128) shr 8)).coerceIn(0, 255)
        val g = (yv - ((88 * cb + 183 * cr + 128) shr 8)).coerceIn(0, 255)
        val b = (yv + ((454 * cb + 128) shr 8)).coerceIn(0, 255)
        return (yv shl 24) or (r shl 16) or (g shl 8) or b
    }
}

/**
 * Passive zero-ground-truth online estimator for the physical laser diode longitudinal offset
 * `L_long` (mm along the stripe axis from the Wide lens, e.g. `+90..105 mm` on Galaxy Z Fold5).
 *
 * Uses multi-depth step-edge frames (`Z_p90 - Z_p10 >= 45 mm`, `>= 50` UW-confirmed points) to
 * sweep 21 diode offset hypotheses in `[-150, +150] mm` (`15 mm` step). At the true physical diode
 * origin, foreground-vs-background depth steps cast shadows along real diode rays with near-zero
 * self-occlusion collisions, whereas wrong `L_long` hypotheses produce systematic collisions across
 * every depth step.
 */
class DiodeOffsetEstimator {

    companion object {
        val CANDIDATES_MM: DoubleArray = DoubleArray(21) { -150.0 + it * 15.0 }
        private const val BIN_RAD = 0.0022
        private const val COLLISION_MM = 12.0
        private const val MIN_STEP_SPAN_MM = 45.0
        private const val MIN_FRAME_PTS = 50
        private const val MIN_FRAMES_TO_LOCK = 15
        private const val FULL_FRAMES_TO_LOCK = 25
        private const val MAX_ACCUM_FRAMES = 60
        private const val MISMATCH_UNLOCK_STRIKES = 8
    }

    @Volatile
    var lockedOffsetMm: Double = Double.NaN
        private set

    @Volatile
    var framesObserved: Int = 0
        private set

    @Volatile
    var bestCollisionRate: Double = Double.NaN
        private set

    private val collidedPts = LongArray(CANDIDATES_MM.size)
    private val evaluatedPts = LongArray(CANDIDATES_MM.size)
    private var frameCounter = 0
    private var mismatchStrikes = 0
    private var dirty = false
    internal val nativeBins42 = LongArray(42)
    internal val nativeState6 = DoubleArray(6)

    internal fun packToNative() {
        System.arraycopy(collidedPts, 0, nativeBins42, 0, 21)
        System.arraycopy(evaluatedPts, 0, nativeBins42, 21, 21)
        nativeState6[0] = lockedOffsetMm
        nativeState6[1] = bestCollisionRate
        nativeState6[2] = framesObserved.toDouble()
        nativeState6[3] = frameCounter.toDouble()
        nativeState6[4] = mismatchStrikes.toDouble()
        nativeState6[5] = if (dirty) 1.0 else 0.0
    }

    internal fun unpackFromNative() {
        System.arraycopy(nativeBins42, 0, collidedPts, 0, 21)
        System.arraycopy(nativeBins42, 21, evaluatedPts, 0, 21)
        lockedOffsetMm = nativeState6[0]
        bestCollisionRate = nativeState6[1]
        framesObserved = nativeState6[2].toInt()
        frameCounter = nativeState6[3].toInt()
        mismatchStrikes = nativeState6[4].toInt()
        if (nativeState6[5] >= 0.5) dirty = true
    }

    fun reset() {
        lockedOffsetMm = Double.NaN
        framesObserved = 0
        bestCollisionRate = Double.NaN
        collidedPts.fill(0L)
        evaluatedPts.fill(0L)
        frameCounter = 0
        mismatchStrikes = 0
        dirty = false
    }

    fun seedOffsetMm(offsetMm: Double) {
        if (!offsetMm.isFinite() || abs(offsetMm) > 220.0) return
        lockedOffsetMm = offsetMm
        mismatchStrikes = 0
        dirty = false
    }

    /** Returns true once when a newly locked or updated offset should be persisted to disk. */
    fun consumeDirty(): Boolean {
        val was = dirty
        dirty = false
        return was
    }

    /**
     * Called when `DiodeRayV3`'s UW consistency fuse fires (`>35%` disagreement on strongly
     * UW-confirmed points). After [MISMATCH_UNLOCK_STRIKES] consecutive strikes (indicating the
     * user physically slid the laser mount), unlocks and re-converges `L_long`.
     */
    fun reportUwMismatch(): Boolean {
        if (!lockedOffsetMm.isFinite()) return false
        mismatchStrikes++
        if (mismatchStrikes >= MISMATCH_UNLOCK_STRIKES) {
            reset()
            return true
        }
        return false
    }

    fun reportUwConsistent() {
        if (mismatchStrikes > 0) mismatchStrikes--
    }

    /**
     * Feeds one live frame's `LASER_RAW` pixels (filtered by [validMask], e.g. UW-confirmed points).
     * Returns the locked offset (mm) if converged, else `Double.NaN`.
     */
    fun feedFrame(
        data: FloatArray,
        rawOffset: Int,
        rawCount: Int,
        wideCam: StereoLaserTriangulator.CameraModel,
        planeNx: Double,
        planeNy: Double,
        planeNz: Double,
        planeDMm: Double,
        validMask: BooleanArray? = null,
    ): Double {
        if (framesObserved >= MAX_ACCUM_FRAMES && lockedOffsetMm.isFinite()) return lockedOffsetMm
        if (rawCount < MIN_FRAME_PTS) return lockedOffsetMm
        frameCounter++
        if (framesObserved >= MIN_FRAMES_TO_LOCK && (frameCounter % 3) != 0) return lockedOffsetMm

        val basis = DiodeRayReflectionFilter.SheetBasis.fromPlane(planeNx, planeNy, planeNz, planeDMm)
            ?: return lockedOffsetMm
        if (wideCam.fx <= 10.0 || wideCam.fy <= 10.0) return lockedOffsetMm

        val wideScale = (max(wideCam.width, wideCam.height) / 960.0).coerceIn(0.6, 2.5)
        val segs = DiodeRayReflectionFilter.splitSegments(data, rawOffset, rawCount, (14.0 * wideScale).toFloat())
        val ptSeg = IntArray(rawCount)
        for (si in 0 until segs.size / 2) {
            for (k in segs[si * 2] until segs[si * 2 + 1]) ptSeg[k] = si
        }

        // Subsample to <= 160 valid points for < 0.08 ms sweep across all 21 hypotheses
        val pxArr = DoubleArray(rawCount)
        val pyArr = DoubleArray(rawCount)
        val pzArr = DoubleArray(rawCount)
        val segArr = IntArray(rawCount)
        val origIdx = IntArray(rawCount)
        val zVals = DoubleArray(rawCount)
        val normW = DoubleArray(2)
        var validN = 0

        for (i in 0 until rawCount) {
            if (validMask != null && !validMask[i]) continue
            val uW = data[rawOffset + i * 2].toDouble()
            val vW = data[rawOffset + i * 2 + 1].toDouble()
            if (!uW.isFinite() || !vW.isFinite()) continue
            StereoLaserTriangulator.undistortPixel(uW, vW, wideCam, normW)
            val dxW = normW[0]; val dyW = normW[1]
            val denom = basis.nx * dxW + basis.ny * dyW + basis.nz
            if (!denom.isFinite() || abs(denom) <= 0.025) continue
            val z = basis.dMm / denom
            if (z !in 60.0..1400.0) continue
            pxArr[validN] = dxW * z
            pyArr[validN] = dyW * z
            pzArr[validN] = z
            segArr[validN] = ptSeg[i]
            origIdx[validN] = i
            zVals[validN] = z
            validN++
        }
        if (validN < MIN_FRAME_PTS) return lockedOffsetMm

        // Step-edge depth span gate: flat-wall frames cannot distinguish Ly!
        val zSorted = zVals.copyOf(validN)
        zSorted.sort()
        val zSpan = zSorted[(validN * 9) / 10] - zSorted[validN / 10]
        if (zSpan < MIN_STEP_SPAN_MM) return lockedOffsetMm

        val stride = max(1, validN / 160)
        val minBinMap = HashMap<Int, Double>(256)
        val minSegMap = HashMap<Int, Int>(256)
        val minIdxMap = HashMap<Int, Int>(256)
        val cBins = IntArray((validN + stride - 1) / stride)
        val cRs = DoubleArray(cBins.size)

        for (ci in CANDIDATES_MM.indices) {
            val dOrig = basis.diodeOrigin(CANDIDATES_MM[ci])
            val lx = dOrig[0]; val ly = dOrig[1]; val lz = dOrig[2]
            minBinMap.clear(); minSegMap.clear(); minIdxMap.clear()

            var m = 0
            var k = 0
            while (k < validN) {
                val vx = pxArr[k] - lx
                val vy = pyArr[k] - ly
                val vz = pzArr[k] - lz
                val vLong = vx * basis.eLongX + vy * basis.eLongY + vz * basis.eLongZ
                val vZ = vx * basis.eZx + vy * basis.eZy + vz * basis.eZz
                val r = sqrt(vx * vx + vy * vy + vz * vz)
                val bn = floor(atan2(vLong, vZ) / BIN_RAD).toInt()
                cBins[m] = bn
                cRs[m] = r
                val prevR = minBinMap[bn]
                if (prevR == null || r < prevR) {
                    minBinMap[bn] = r
                    minSegMap[bn] = segArr[k]
                    minIdxMap[bn] = origIdx[k]
                }
                m++
                k += stride
            }

            var col = 0L
            for (j in 0 until m) {
                val bn = cBins[j]
                val rMin = minBinMap[bn] ?: continue
                if (cRs[j] >= rMin + COLLISION_MM) {
                    val idxJ = origIdx[j * stride]
                    val segJ = segArr[j * stride]
                    val minSeg = minSegMap[bn] ?: continue
                    val minIdx = minIdxMap[bn] ?: continue
                    if (segJ != minSeg || abs(idxJ - minIdx) >= 12) {
                        col++
                    }
                }
            }
            collidedPts[ci] += col
            evaluatedPts[ci] += m.toLong()
        }

        framesObserved++
        if (framesObserved >= MIN_FRAMES_TO_LOCK) {
            val rates = DoubleArray(CANDIDATES_MM.size) { Double.POSITIVE_INFINITY }
            var bestIdx = -1
            var bestRate = Double.POSITIVE_INFINITY
            var worstRate = 0.0
            for (ci in CANDIDATES_MM.indices) {
                val ev = evaluatedPts[ci]
                if (ev <= 0L) continue
                val rate = collidedPts[ci].toDouble() / ev.toDouble()
                rates[ci] = rate
                if (rate < bestRate) { bestRate = rate; bestIdx = ci }
                if (rate > worstRate) worstRate = rate
            }
            // Always require real self-occlusion contrast across hypotheses so slanted flat desks
            // (zSpan >= 45 mm with zero step-edge occlusions -> all rates == 0.0) never false-lock.
            val minContrast = if (framesObserved >= FULL_FRAMES_TO_LOCK) 0.012 else 0.025
            if (bestIdx >= 0 && bestRate.isFinite() && bestRate <= 0.075 &&
                (worstRate - bestRate) >= minContrast
            ) {
                // When multiple adjacent offsets share the zero/minimum-collision valley, select the
                // valley midpoint rather than the lowest index on the collision cliff edge.
                val plateauTol = bestRate + 0.0015
                var pLo = bestIdx
                var pHi = bestIdx
                while (pLo > 0 && rates[pLo - 1] <= plateauTol) pLo--
                while (pHi + 1 < CANDIDATES_MM.size && rates[pHi + 1] <= plateauTol) pHi++
                val newOff = 0.5 * (CANDIDATES_MM[pLo] + CANDIDATES_MM[pHi])
                bestCollisionRate = bestRate
                if (!lockedOffsetMm.isFinite() || abs(newOff - lockedOffsetMm) >= 1.0) {
                    lockedOffsetMm = newOff
                    dirty = true
                }
            }
        }
        return lockedOffsetMm
    }

    fun loadFromFile(file: File): Double {
        if (!file.isFile) return Double.NaN
        val off = runCatching {
            val text = file.readText()
            Regex(""""diode_offset_mm"\s*:\s*(-?\d+(?:\.\d+)?)""")
                .find(text)?.groupValues?.get(1)?.toDoubleOrNull()
        }.getOrNull() ?: return Double.NaN
        if (off.isFinite() && abs(off) <= 220.0) {
            seedOffsetMm(off)
            return off
        }
        return Double.NaN
    }

    fun saveToFile(file: File): Boolean {
        val off = lockedOffsetMm
        if (!off.isFinite()) return false
        return runCatching {
            val json = buildString {
                append("{\n")
                append(String.format(Locale.US, "  \"diode_offset_mm\": %.2f,\n", off))
                append("  \"frames_observed\": $framesObserved,\n")
                if (bestCollisionRate.isFinite()) {
                    append(String.format(Locale.US, "  \"collision_rate\": %.5f\n", bestCollisionRate))
                } else {
                    append("  \"collision_rate\": 0.0\n")
                }
                append("}\n")
            }
            val tmp = File(file.parentFile, "${file.name}.tmp")
            tmp.writeText(json)
            if (!tmp.renameTo(file)) file.writeText(json)
            true
        }.getOrDefault(false)
    }
}
