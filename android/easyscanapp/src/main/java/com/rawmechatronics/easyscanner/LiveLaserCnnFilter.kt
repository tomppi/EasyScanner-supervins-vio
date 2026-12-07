package com.rawmechatronics.easyscanner

import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Real-time Hexagon HTP NPU CNN + full-resolution physics laser stripe verifier and dark-surface
 * recovery engine.
 *
 * Runs on every live camera frame after the Hexagon HTP NPU (`LaserCnnNpu.segmentYuv`, ~4.3 ms
 * overlapped in parallel with CPU `laser.rs`) finishes:
 *   1. **Reflection & false-positive gating**: keeps exact full-res Steger sub-pixel coordinates
 *      from `LASER_RAW` only where BOTH the full-res narrow-ridge verifier and the CNN's primary
 *      stripe probability map (`gateProb`, secondary mirror bounces suppressed) agree.
 *   2. **Dark-matte rescue**: rescues genuine dim Steger points (`R/G in 65..124`) on matte-black
 *      surfaces where strict standalone thresholds drop out, gated by the physics-ridge-checked
 *      CNN recovery map (`recoverProb >= 0.58`) + full-res self-luminous laser-hue verification.
 *   3. **Full-resolution sub-pixel recovery**: on uncovered scanlines where the CNN confidently
 *      segments a continuous stripe (`recoverProb >= 0.58`), maps each CNN centroid back to the
 *      full-res `YUV_420_888` frame, refines a pedestal-subtracted sub-pixel peak perpendicular
 *      to the stripe, verifies bidirectional laser-hue prominence (rejecting stickers, blue
 *      plastic, and warm wood), and appends the recovered pixels to `LASER_RAW` before stereo /
 *      laser-plane triangulation.
 */
object LiveLaserCnnFilter {

    data class Verdict(
        val accepted: Boolean,
        val keptPoints: Int,
        val droppedPoints: Int,
        val recoveredPoints: Int,
    )

    fun applyInPlace(
        result: FrameResult,
        planes: LaserStripeFilter.YuvPlanes,
        color: String,
        gateProb: FloatArray,
        excessMap: FloatArray,
        recoverProbScratch: FloatArray,
        skipSpatialBand: Boolean = false,
        cnnW: Int = LaserCnnNpu.CNN_W,
        cnnH: Int = LaserCnnNpu.CNN_H,
        cnnRoi5: IntArray? = null,
        roughSlicePx: FloatArray? = null,
        roughSliceCount: Int = 0,
        dist: DoubleArray? = null,
    ): Verdict {
        val cnnN = cnnW * cnnH
        if (planes.width < 16 || planes.height < 16 ||
            gateProb.size < cnnN || excessMap.size < cnnN || recoverProbScratch.size < cnnN
        ) {
            val fb = LaserStripeFilter.filterInPlace(result, planes, color, skipSpatialBand, dist)
            return Verdict(fb.accepted, fb.passedPoints, fb.totalPoints - fb.passedPoints, 0)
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

        // Lossless O(1) short-circuit when GPU CNN confirmed maxProb < 0.16 (< BRIDGE_PROB_THRESH 0.20):
        // no point can ever pass gate or recovery, so skip all 110k-pixel map passes completely.
        val hasValidRoi = cnnRoi5 != null && cnnRoi5.size >= 5
        if (hasValidRoi && (cnnRoi5!![4] < 1600 || cnnRoi5[2] < cnnRoi5[0] || cnnRoi5[3] < cnnRoi5[1])) {
            if (hasAnyLaser) result.clearLaserLayers()
            return Verdict(accepted = false, keptPoints = 0, droppedPoints = rawCount, recoveredPoints = 0)
        }

        val isGreen = color.equals("green", ignoreCase = true)
        val roiMinX = if (hasValidRoi) (cnnRoi5!![0] - 4).coerceIn(0, cnnW - 1) else 0
        val roiMinY = if (hasValidRoi) (cnnRoi5!![1] - 4).coerceIn(0, cnnH - 1) else 0
        val roiMaxX = if (hasValidRoi) (cnnRoi5!![2] + 4).coerceIn(roiMinX, cnnW - 1) else cnnW - 1
        val roiMaxY = if (hasValidRoi) (cnnRoi5!![3] + 4).coerceIn(roiMinY, cnnH - 1) else cnnH - 1
        LaserCnnPostProcessor.prepareGateAndRecoveryMaps(
            gateProb = gateProb,
            excessMap = excessMap,
            cnnW = cnnW,
            cnnH = cnnH,
            recoverProb = recoverProbScratch,
            roiMinX = roiMinX,
            roiMinY = roiMinY,
            roiMaxX = roiMaxX,
            roiMaxY = roiMaxY,
            roughSlicePx = roughSlicePx,
            roughSliceCount = roughSliceCount,
            roughSliceSrcW = planes.width,
            roughSliceSrcH = planes.height,
        )

        val scale = (max(planes.width, planes.height) / 960f).coerceAtLeast(0.6f)
        val sx = cnnW.toFloat() / planes.width.toFloat()
        val sy = cnnH.toFloat() / planes.height.toFloat()
        val invSx = planes.width.toFloat() / cnnW.toFloat()
        val invSy = planes.height.toFloat() / cnnH.toFloat()

        val coveredCols = BooleanArray(cnnW)
        val coveredRows = BooleanArray(cnnH)
        var verifiedCenterX = -1f
        var verifiedCenterY = -1f

        val keep = if (rawOffset >= 0 && rawCount > 0) BooleanArray(rawCount) else EMPTY_BOOL
        var keptCount = 0

        if (rawOffset >= 0 && rawCount > 0) {
            val coords = result.data
            val physicsKeep = LaserStripeFilter.computeKeepMask(
                coords, rawOffset, rawCount, planes, color, skipSpatialBand,
            )

            var minX = Float.POSITIVE_INFINITY; var maxX = Float.NEGATIVE_INFINITY
            var minY = Float.POSITIVE_INFINITY; var maxY = Float.NEGATIVE_INFINITY
            for (i in 0 until rawCount) {
                val px = coords[rawOffset + i * 2]
                val py = coords[rawOffset + i * 2 + 1]
                if (px < minX) minX = px; if (px > maxX) maxX = px
                if (py < minY) minY = py; if (py > maxY) maxY = py
            }
            val globalNx = if ((maxX - minX) >= (maxY - minY)) 0f else 1f
            val globalNy = if ((maxX - minX) >= (maxY - minY)) 1f else 0f

            val rawKeep = BooleanArray(rawCount)
            val gateAtPt = FloatArray(rawCount)
            for (i in 0 until rawCount) {
                val px = coords[rawOffset + i * 2]
                val py = coords[rawOffset + i * 2 + 1]
                if (!px.isFinite() || !py.isFinite()) continue
                val ux = (px + 0.5f) * sx - 0.5f
                val vy = (py + 0.5f) * sy - 0.5f
                val ix = ux.roundToInt()
                val iy = vy.roundToInt()
                if (ix < -GATE_RADIUS_PX || ix >= cnnW + GATE_RADIUS_PX ||
                    iy < -GATE_RADIUS_PX || iy >= cnnH + GATE_RADIUS_PX
                ) {
                    continue
                }
                val pGate = sampleMaxProb(gateProb, cnnW, cnnH, ix, iy, GATE_RADIUS_PX)
                gateAtPt[i] = pGate
                if (physicsKeep[i]) {
                    if (pGate >= KEEP_PROB_THRESH) rawKeep[i] = true
                } else {
                    val pRec = sampleMaxProb(recoverProbScratch, cnnW, cnnH, ix, iy, GATE_RADIUS_PX)
                    if (pRec >= RESCUE_PROB_THRESH) {
                        val i0 = max(0, i - 3)
                        val i1 = min(rawCount - 1, i + 3)
                        val tx = coords[rawOffset + i1 * 2] - coords[rawOffset + i0 * 2]
                        val ty = coords[rawOffset + i1 * 2 + 1] - coords[rawOffset + i0 * 2 + 1]
                        val tlen = hypot(tx.toDouble(), ty.toDouble()).toFloat()
                        val nx = if (tlen > 2f) -ty / tlen else globalNx
                        val ny = if (tlen > 2f) tx / tlen else globalNy
                        if (passesDarkMatteRescue(planes, px, py, nx, ny, scale, isGreen)) {
                            rawKeep[i] = true
                        }
                    }
                }
            }

            // Bridge 1–2 px dropouts inside a contiguous CNN-verified chain while staying strictly
            // inside the primary stripe's CNN probability envelope (never bridging into a bounce).
            val bridgeMaxDist2 = (10f * scale) * (10f * scale)
            System.arraycopy(rawKeep, 0, keep, 0, rawCount)
            for (i in 1 until rawCount - 1) {
                if (keep[i] || gateAtPt[i] < BRIDGE_PROB_THRESH) continue
                val px = coords[rawOffset + i * 2]
                val py = coords[rawOffset + i * 2 + 1]
                if (!px.isFinite() || !py.isFinite()) continue
                var leftOk = false
                for (k in 1..2) {
                    val j = i - k
                    if (j >= 0 && rawKeep[j]) {
                        val dx = px - coords[rawOffset + j * 2]
                        val dy = py - coords[rawOffset + j * 2 + 1]
                        if (dx * dx + dy * dy <= bridgeMaxDist2) { leftOk = true; break }
                    }
                }
                if (!leftOk) continue
                for (k in 1..2) {
                    val j = i + k
                    if (j < rawCount && rawKeep[j]) {
                        val dx = px - coords[rawOffset + j * 2]
                        val dy = py - coords[rawOffset + j * 2 + 1]
                        if (dx * dx + dy * dy <= bridgeMaxDist2) { keep[i] = true; break }
                    }
                }
            }

            // Contiguous ridge-run filter to strip tiny isolated fragments.
            val minSegPts = max(6, (10f * scale).roundToInt())
            val minSegSpan = 22f * scale
            val maxSegGap2 = (16f * scale) * (16f * scale)
            val segKeep = BooleanArray(rawCount)
            val runIdx = IntArray(rawCount)
            var runLen = 0
            fun flushKeptRun() {
                if (runLen >= minSegPts) {
                    var rx0 = Float.POSITIVE_INFINITY; var rx1 = Float.NEGATIVE_INFINITY
                    var ry0 = Float.POSITIVE_INFINITY; var ry1 = Float.NEGATIVE_INFINITY
                    for (r in 0 until runLen) {
                        val idx = runIdx[r]
                        val x = coords[rawOffset + idx * 2]
                        val y = coords[rawOffset + idx * 2 + 1]
                        if (x < rx0) rx0 = x; if (x > rx1) rx1 = x
                        if (y < ry0) ry0 = y; if (y > ry1) ry1 = y
                    }
                    if (max(rx1 - rx0, ry1 - ry0) >= minSegSpan) {
                        for (r in 0 until runLen) segKeep[runIdx[r]] = true
                    }
                }
                runLen = 0
            }
            for (i in 0 until rawCount) {
                if (!keep[i]) continue
                if (runLen > 0) {
                    val prev = runIdx[runLen - 1]
                    val dx = coords[rawOffset + i * 2] - coords[rawOffset + prev * 2]
                    val dy = coords[rawOffset + i * 2 + 1] - coords[rawOffset + prev * 2 + 1]
                    if (dx * dx + dy * dy > maxSegGap2) flushKeptRun()
                }
                runIdx[runLen++] = i
            }
            flushKeptRun()
            System.arraycopy(segKeep, 0, keep, 0, rawCount)

            var sumUx = 0.0
            var sumVy = 0.0
            for (i in 0 until rawCount) {
                if (!keep[i]) continue
                val px = coords[rawOffset + i * 2]
                val py = coords[rawOffset + i * 2 + 1]
                val ux = (px + 0.5f) * sx - 0.5f
                val vy = (py + 0.5f) * sy - 0.5f
                val ix = ux.roundToInt()
                val iy = vy.roundToInt()
                sumUx += ux.toDouble()
                sumVy += vy.toDouble()
                if (ix in 0 until cnnW) coveredCols[ix] = true
                if (iy in 0 until cnnH) coveredRows[iy] = true
                keptCount++
            }
            if (keptCount >= 8) {
                verifiedCenterX = (sumUx / keptCount).toFloat()
                verifiedCenterY = (sumVy / keptCount).toFloat()
            }
        }

        // Full-resolution dark-surface / gap recovery on uncovered CNN scanlines.
        val minCnnRun = if (keptCount >= MIN_PASS_POINTS) 5 else 8
        val cnnCandidates = LaserCnnPostProcessor.extractRecoveryPixels(
            probMap = recoverProbScratch,
            excessMap = excessMap,
            cnnW = cnnW,
            cnnH = cnnH,
            coveredCols = coveredCols,
            coveredRows = coveredRows,
            recoverThresh = RECOVER_PROB_THRESH,
            neighborThresh = RECOVER_NEIGHBOR_THRESH,
            verifiedCenterX = verifiedCenterX,
            verifiedCenterY = verifiedCenterY,
            minRunLen = minCnnRun,
        )

        val candCount = cnnCandidates.size / 2
        val recX = FloatArray(candCount)
        val recY = FloatArray(candCount)
        var recCount = 0

        if (candCount > 0) {
            var cMinX = Float.POSITIVE_INFINITY; var cMaxX = Float.NEGATIVE_INFINITY
            var cMinY = Float.POSITIVE_INFINITY; var cMaxY = Float.NEGATIVE_INFINITY
            for (k in 0 until candCount) {
                val cx = cnnCandidates[k * 2]
                val cy = cnnCandidates[k * 2 + 1]
                if (cx < cMinX) cMinX = cx; if (cx > cMaxX) cMaxX = cx
                if (cy < cMinY) cMinY = cy; if (cy > cMaxY) cMaxY = cy
            }
            val globRecVertical = (cMaxY - cMinY) >= (cMaxX - cMinX)
            val globRecNx = if (globRecVertical) 1f else 0f
            val globRecNy = if (globRecVertical) 0f else 1f

            val rawRecX = FloatArray(candCount)
            val rawRecY = FloatArray(candCount)
            var rawRecN = 0
            val tmpPt = FloatArray(2)
            val dedupDist2 = (2.5f * scale) * (2.5f * scale)

            for (k in 0 until candCount) {
                val uCnn = cnnCandidates[k * 2]
                val vCnn = cnnCandidates[k * 2 + 1]
                val fx = (uCnn + 0.5f) * invSx - 0.5f
                val fy = (vCnn + 0.5f) * invSy - 0.5f

                // Estimate local normal from neighboring recovered CNN points along the same run.
                val k0 = max(0, k - 2)
                val k1 = min(candCount - 1, k + 2)
                val dtx = (cnnCandidates[k1 * 2] - cnnCandidates[k0 * 2]) * invSx
                val dty = (cnnCandidates[k1 * 2 + 1] - cnnCandidates[k0 * 2 + 1]) * invSy
                val tlen = hypot(dtx.toDouble(), dty.toDouble()).toFloat()
                val nx: Float
                val ny: Float
                if (tlen > 2f && tlen < 36f * scale) {
                    nx = -dty / tlen
                    ny = dtx / tlen
                } else {
                    nx = globRecNx
                    ny = globRecNy
                }

                if (!refineSubpixelInFullResYuv(planes, fx, fy, nx, ny, scale, isGreen, tmpPt)) {
                    continue
                }
                val rx = tmpPt[0]
                val ry = tmpPt[1]

                // Skip duplicates too close to an already-kept Steger point.
                if (keptCount > 0 && isNearKept(result.data, rawOffset, rawCount, keep, rx, ry, dedupDist2)) {
                    continue
                }
                rawRecX[rawRecN] = rx
                rawRecY[rawRecN] = ry
                rawRecN++
            }

            // Require contiguous recovered runs in full-res space so isolated noise specks fail.
            val minRecRunPts = if (keptCount >= MIN_PASS_POINTS) 4 else MIN_PASS_POINTS
            val minRecRunSpan = if (keptCount >= MIN_PASS_POINTS) 8f * scale else 20f * scale
            val maxRecGap2 = (24f * scale) * (24f * scale)
            var rStart = 0
            while (rStart < rawRecN) {
                var rEnd = rStart + 1
                while (rEnd < rawRecN) {
                    val dx = rawRecX[rEnd] - rawRecX[rEnd - 1]
                    val dy = rawRecY[rEnd] - rawRecY[rEnd - 1]
                    if (dx * dx + dy * dy > maxRecGap2) break
                    rEnd++
                }
                val runN = rEnd - rStart
                if (runN >= minRecRunPts) {
                    var rx0 = Float.POSITIVE_INFINITY; var rx1 = Float.NEGATIVE_INFINITY
                    var ry0 = Float.POSITIVE_INFINITY; var ry1 = Float.NEGATIVE_INFINITY
                    for (r in rStart until rEnd) {
                        val x = rawRecX[r]; val y = rawRecY[r]
                        if (x < rx0) rx0 = x; if (x > rx1) rx1 = x
                        if (y < ry0) ry0 = y; if (y > ry1) ry1 = y
                    }
                    if (max(rx1 - rx0, ry1 - ry0) >= minRecRunSpan) {
                        for (r in rStart until rEnd) {
                            recX[recCount] = rawRecX[r]
                            recY[recCount] = rawRecY[r]
                            recCount++
                        }
                    }
                }
                rStart = rEnd
            }
        }

        val totalOut = keptCount + recCount
        val dropped = rawCount - keptCount
        if (totalOut < MIN_PASS_POINTS) {
            if (hasAnyLaser) result.clearLaserLayers()
            return Verdict(accepted = false, keptPoints = 0, droppedPoints = rawCount, recoveredPoints = 0)
        }

        if (keptCount == rawCount && recCount == 0 && !hasInOrOut) {
            return Verdict(accepted = true, keptPoints = keptCount, droppedPoints = 0, recoveredPoints = 0)
        }

        rewriteLaserLayers(result, rawOffset, rawCount, keep, keptCount, recX, recY, recCount, dist)
        return Verdict(
            accepted = true,
            keptPoints = keptCount,
            droppedPoints = dropped,
            recoveredPoints = recCount,
        )
    }

    /**
     * Refine a full-resolution sub-pixel centerline `(outXY[0], outXY[1])` from a CNN candidate
     * `(fx, fy)` along perpendicular normal `(nx, ny)`, verified by [passesDarkMatteRescue].
     */
    internal fun refineSubpixelInFullResYuv(
        planes: LaserStripeFilter.YuvPlanes,
        fx: Float,
        fy: Float,
        nx: Float,
        ny: Float,
        scale: Float,
        isGreen: Boolean,
        outXY: FloatArray,
    ): Boolean {
        val halfWin = max(5, (5.0f * scale).roundToInt())
        val baseX = fx.roundToInt()
        val baseY = fy.roundToInt()
        if (baseX < 2 || baseX >= planes.width - 2 || baseY < 2 || baseY >= planes.height - 2) {
            return false
        }

        val len = halfWin * 2 + 1
        val scores = IntArray(len)
        val chromas = IntArray(len)
        val lumas = IntArray(len)
        val bracketedCore = BooleanArray(len)
        for (k in -halfWin..halfWin) {
            val sx = (baseX + nx * k).roundToInt()
            val sy = (baseY + ny * k).roundToInt()
            if (sx < 0 || sx >= planes.width || sy < 0 || sy >= planes.height) continue
            val rgb = sampleRgb(planes, sx, sy)
            val r = (rgb ushr 16) and 0xff
            val g = (rgb ushr 8) and 0xff
            val b = rgb and 0xff
            val yv = (rgb ushr 24) and 0xff
            val chromaSc = if (isGreen) greenRescueResponse(r, g, b) else redRescueResponse(r, g, b)
            var sc = chromaSc
            // White-hot saturated laser core keeps sub-pixel weight if biased toward laser color.
            if (sc == 0 && yv >= 215) {
                val bias = if (isGreen) g - max(r, b) else r - max(g, b)
                val satCore = yv >= 242 && if (isGreen) (g >= 240 && g >= r && g >= b) else (r >= 240 && r >= g && r >= b)
                if (bias >= 8 || satCore) sc = (yv - 160).coerceAtLeast(0)
            }
            val idx = k + halfWin
            scores[idx] = sc
            chromas[idx] = chromaSc
            lumas[idx] = yv
        }

        // Chroma-bracketed white-hot laser core boost (P1-29):
        // Score saturated white-hot cores (Y >= 215) bracketed on both sides by laser-chroma halos
        // ABOVE flanking halos (255 + (Y - 215)) so recovery centers on the true beam axis rather
        // than locking onto a +-1.5..2 px color halo.
        for (i in 0 until len) {
            if (lumas[i] < 215) continue
            var hasLeft = false
            for (j in max(0, i - 4) until i) {
                if (chromas[j] >= MIN_RESCUE_RESPONSE) { hasLeft = true; break }
            }
            if (!hasLeft) continue
            var hasRight = false
            for (j in (i + 1)..min(len - 1, i + 4)) {
                if (chromas[j] >= MIN_RESCUE_RESPONSE) { hasRight = true; break }
            }
            if (!hasRight) continue
            val coreScore = 255 + (lumas[i] - 215)
            if (coreScore > scores[i]) scores[i] = coreScore
            bracketedCore[i] = true
        }

        var bestIdx = -1
        var bestScore = 0
        for (i in 0 until len) {
            if (scores[i] > bestScore) {
                bestScore = scores[i]
                bestIdx = i
            }
        }
        if (bestIdx < 0 || bestScore < MIN_RESCUE_RESPONSE) return false

        val subD: Float
        if (bracketedCore[bestIdx]) {
            var coreLo = bestIdx
            while (coreLo > 0 && bracketedCore[coreLo - 1]) coreLo--
            var coreHi = bestIdx
            while (coreHi < len - 1 && bracketedCore[coreHi + 1]) coreHi++
            val peakLuma = lumas[bestIdx]
            val edgeLuma = max(lumas[max(0, coreLo - 3)], lumas[min(len - 1, coreHi + 3)])
            val lumaRise = peakLuma - edgeLuma
            if (lumaRise >= 12) {
                val lumaPedestal = edgeLuma + lumaRise / 4
                var lo = coreLo
                while (lo > 0 && lumas[lo - 1] > lumaPedestal) lo--
                var hi = coreHi
                while (hi < len - 1 && lumas[hi + 1] > lumaPedestal) hi++
                var wSum = 0.0
                var dSum = 0.0
                for (i in lo..hi) {
                    val w = lumas[i] - lumaPedestal
                    if (w <= 0) continue
                    wSum += w.toDouble()
                    dSum += w.toDouble() * (i - halfWin).toDouble()
                }
                subD = if (wSum > 1e-6) (dSum / wSum).toFloat() else (0.5f * (coreLo + coreHi) - halfWin)
            } else {
                subD = 0.5f * (coreLo + coreHi) - halfWin
            }
        } else {
            // Pedestal-subtracted centroid across the full contiguous ridge around the peak so flat
            // plateaus center on their midpoint (where boxcar & shoulder checks reject them cleanly)
            // instead of biasing to the leftmost edge pixel.
            val edgeFloor = min(scores[max(0, bestIdx - 3)], scores[min(len - 1, bestIdx + 3)])
            val pedestal = max(edgeFloor, bestScore / 4)
            var lo = bestIdx
            while (lo > 0 && scores[lo - 1] > pedestal) lo--
            var hi = bestIdx
            while (hi < len - 1 && scores[hi + 1] > pedestal) hi++
            var wSum = 0.0
            var dSum = 0.0
            for (i in lo..hi) {
                val w = scores[i] - pedestal
                if (w <= 0) continue
                val d = (i - halfWin).toDouble()
                wSum += w.toDouble()
                dSum += w.toDouble() * d
            }
            subD = if (wSum > 1e-6) (dSum / wSum).toFloat() else (bestIdx - halfWin).toFloat()
        }
        val refX = (baseX + nx * subD).coerceIn(1f, (planes.width - 2).toFloat())
        val refY = (baseY + ny * subD).coerceIn(1f, (planes.height - 2).toFloat())

        if (!passesDarkMatteRescue(planes, refX, refY, nx, ny, scale, isGreen)) return false
        outXY[0] = refX
        outXY[1] = refY
        return true
    }

    /**
     * Full-resolution physics verifier for CNN-confirmed dark-matte laser pixels.
     *
     * Accepts genuine dim laser ridges (`dom >= 65`, `resp >= 28`) on dark/black matte surfaces
     * where standalone thresholds drop out, while strictly rejecting:
     *  - Blue plastic / subtractive colored ink (`B` lower than surrounding blue shoulders)
     *  - Warm wood / orange / skin (tight red hue `< +18°` + spectral purity `dOrth <= 0.34*dDom`)
     *  - Flat printed red/green stickers or color step edges (bidirectional shoulder prominence +
     *    Gaussian peakedness check)
     */
    internal fun passesDarkMatteRescue(
        p: LaserStripeFilter.YuvPlanes,
        px: Float,
        py: Float,
        nx: Float,
        ny: Float,
        scale: Float,
        isGreen: Boolean,
    ): Boolean {
        val coreOff = max(1, (1.5f * scale).roundToInt())
        val midDist = max(2, (2.5f * scale).roundToInt())
        val shDist = max(4, (6.5f * scale).roundToInt())
        val shOuter = shDist + max(3, (4.5f * scale).roundToInt())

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
        val c0Resp = if (isGreen) greenRescueResponse(c0R, c0G, c0B) else redRescueResponse(c0R, c0G, c0B)

        var peakResp = 0
        var peakDom = 0
        var peakLuma = 0
        var coreR = c0R
        var coreG = c0G
        var coreB = c0B
        for (k in -1..1) {
            val sx = (px + nx * (k * coreOff)).roundToInt().coerceIn(0, p.width - 1)
            val sy = (py + ny * (k * coreOff)).roundToInt().coerceIn(0, p.height - 1)
            val rgb = sampleRgb(p, sx, sy)
            val r = (rgb ushr 16) and 0xff
            val g = (rgb ushr 8) and 0xff
            val b = rgb and 0xff
            val yv = (rgb ushr 24) and 0xff
            val resp = if (isGreen) greenRescueResponse(r, g, b) else redRescueResponse(r, g, b)
            val dom = if (isGreen) g else r
            if (resp > peakResp) {
                peakResp = resp
                coreR = r; coreG = g; coreB = b
            }
            if (dom > peakDom) peakDom = dom
            if (yv > peakLuma) peakLuma = yv
        }
        if (peakLuma >= 215 && peakResp < MIN_RESCUE_RESPONSE) {
            for (k in intArrayOf(-2, 2)) {
                val sx = (px + nx * (k * coreOff)).roundToInt().coerceIn(0, p.width - 1)
                val sy = (py + ny * (k * coreOff)).roundToInt().coerceIn(0, p.height - 1)
                val rgb = sampleRgb(p, sx, sy)
                val r = (rgb ushr 16) and 0xff
                val g = (rgb ushr 8) and 0xff
                val b = rgb and 0xff
                val resp = if (isGreen) greenRescueResponse(r, g, b) else redRescueResponse(r, g, b)
                val dom = if (isGreen) g else r
                if (resp > peakResp) {
                    peakResp = resp
                    coreR = r; coreG = g; coreB = b
                }
                if (dom > peakDom) peakDom = dom
            }
        }
        if (peakResp < MIN_RESCUE_RESPONSE || peakDom < MIN_RESCUE_DOM) return false

        // Flat-boxcar / printed-band rejection for non-saturated stripes.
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
            val respMl = if (isGreen) greenRescueResponse(mlR, mlG, mlB) else redRescueResponse(mlR, mlG, mlB)
            val respMr = if (isGreen) greenRescueResponse(mrR, mrG, mrB) else redRescueResponse(mrR, mrG, mrB)
            val minMidResp = min(respMl, respMr)
            val dom0 = if (isGreen) c0G else c0R
            val avgMidDom = if (isGreen) (mlG + mrG) / 2 else (mlR + mrR) / 2
            if (minMidResp * 100 >= max(1, c0Resp) * 72 && dom0 <= avgMidDom + 8) {
                return false
            }
        }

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

        // Subtractive-ink rejection on blue plastic: a red laser adds photons, never absorbs blue.
        if (!isGreen && peakLuma < 215) {
            val lb = max(l1B, l2B); val lr = min(l1R, l2R)
            val rb = max(r1B, r2B); val rr = min(r1R, r2R)
            if (lb > lr + 12 && rb > rr + 12 && coreB + 12 < min(lb, rb)) {
                return false
            }
        }

        val respL1 = if (isGreen) greenRescueResponse(l1R, l1G, l1B) else redRescueResponse(l1R, l1G, l1B)
        val respL2 = if (isGreen) greenRescueResponse(l2R, l2G, l2B) else redRescueResponse(l2R, l2G, l2B)
        val respR1 = if (isGreen) greenRescueResponse(r1R, r1G, r1B) else redRescueResponse(r1R, r1G, r1B)
        val respR2 = if (isGreen) greenRescueResponse(r2R, r2G, r2B) else redRescueResponse(r2R, r2G, r2B)
        val maxShoulderResp = max(min(respL1, respL2), min(respR1, respR2))

        val leftDom = if (isGreen) min(l1G, l2G) else min(l1R, l2R)
        val rightDom = if (isGreen) min(r1G, r2G) else min(r1R, r2R)
        val maxShoulderDom = max(leftDom, rightDom)
        val dDom = peakDom - maxShoulderDom

        val maxShOrth = if (isGreen) max(min(l1R, l2R), min(r1R, r2R)) else max(min(l1G, l2G), min(r1G, r2G))
        val coreOrth = if (isGreen) coreR else coreG
        val dOrth = max(0, coreOrth - maxShOrth)
        val spectralOk = peakLuma >= 215 || dOrth.toFloat() <= 0.34f * max(1, dDom).toFloat()

        val domProminent = spectralOk && (dDom >= MIN_RESCUE_DOM_CONTRAST ||
            (peakDom >= 245 && maxShoulderDom <= 232))

        if (domProminent &&
            peakResp - maxShoulderResp >= MIN_RESCUE_CHROMA_CONTRAST &&
            maxShoulderResp <= (peakResp * MAX_RESCUE_SHOULDER_RATIO).toInt()
        ) {
            return true
        }

        val maxShoulderLuma = max((l1Y + l2Y) / 2, (r1Y + r2Y) / 2)
        return peakLuma >= 215 && (peakLuma - maxShoulderLuma) >= 48 && peakResp >= MIN_RESCUE_RESPONSE
    }

    private fun rewriteLaserLayers(
        r: FrameResult,
        rawOffset: Int,
        rawCount: Int,
        keep: BooleanArray,
        keptRawCount: Int,
        recX: FloatArray,
        recY: FloatArray,
        recCount: Int,
        dist: DoubleArray? = null,
    ) {
        val totalRaw = keptRawCount + recCount
        val keptX = FloatArray(keptRawCount)
        val keptY = FloatArray(keptRawCount)
        var kw = 0
        if (rawOffset >= 0 && rawCount > 0) {
            for (i in 0 until rawCount) {
                if (keep[i]) {
                    keptX[kw] = r.data[rawOffset + i * 2]
                    keptY[kw] = r.data[rawOffset + i * 2 + 1]
                    kw++
                }
            }
        }
        val validX = FloatArray(totalRaw)
        val validY = FloatArray(totalRaw)
        System.arraycopy(keptX, 0, validX, 0, keptRawCount)
        System.arraycopy(keptY, 0, validY, 0, keptRawCount)
        System.arraycopy(recX, 0, validX, keptRawCount, recCount)
        System.arraycopy(recY, 0, validY, keptRawCount, recCount)

        val fx = if (r.data.size >= FrameResult.H.LEN) r[FrameResult.H.FX] else 0f
        val fy = if (r.data.size >= FrameResult.H.LEN) r[FrameResult.H.FY] else 0f
        val cx = if (r.data.size >= FrameResult.H.LEN) r[FrameResult.H.CX] else 0f
        val cy = if (r.data.size >= FrameResult.H.LEN) r[FrameResult.H.CY] else 0f
        val hasK = fx > 10f && fy > 10f
        val stripFit = (keptRawCount < rawCount || recCount > 0 || keptRawCount == 0)

        if (r.length < FrameResult.H.LEN && r.data.size >= FrameResult.H.LEN) {
            r.length = FrameResult.H.LEN
        }

        // First compact non-laser layers & LASER_CAM in-place while filtering LASER_IN / LASER_OUT
        // against the verified+recovered point set and stripping stale pre-filter LASER_FIT.
        // Emit filtered LASER_RAW strictly BEFORE any filtered LASER_IN / LASER_OUT so downstream
        // consumers (VIO laser mask, TargetTracker3D) never read unfiltered LASER_IN.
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
                // Dropped here; rewritten cleanly below before any LASER_IN / LASER_OUT layer.
            } else if (kind == FrameResult.Layer.LASER_IN) {
                if (stride == 2 && count > 0 && totalRaw > 0) {
                    val req = (inCount + count) * 2
                    if (inBuf.size < req) inBuf = inBuf.copyOf(max(req, inBuf.size * 2))
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        if (isNearValidPoint(validX, validY, totalRaw, px, py, 4f)) {
                            inBuf[inCount * 2] = px
                            inBuf[inCount * 2 + 1] = py
                            inCount++
                        }
                    }
                }
            } else if (kind == FrameResult.Layer.LASER_OUT) {
                if (stride == 2 && count > 0 && totalRaw > 0) {
                    val req = (outCount + count) * 2
                    if (outBuf.size < req) outBuf = outBuf.copyOf(max(req, outBuf.size * 2))
                    for (i in 0 until count) {
                        val px = data[srcBase + i * 2]
                        val py = data[srcBase + i * 2 + 1]
                        if (isNearValidPoint(validX, validY, totalRaw, px, py, 4f)) {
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
                if (keptRawCount > 0) {
                    val headerWrite = write
                    data[write++] = kind.toFloat()
                    data[write++] = stride.toFloat()
                    write++
                    var keptCam = 0
                    if (count == rawCount && rawCount > 0) {
                        for (i in 0 until count) {
                            if (!keep[i]) continue
                            val off = srcBase + i * 3
                            data[write++] = data[off]
                            data[write++] = data[off + 1]
                            data[write++] = data[off + 2]
                            keptCam++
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
                                keptCam++
                            }
                        }
                    }
                    if (keptCam == 0) write = headerWrite else data[headerWrite + 2] = keptCam.toFloat()
                }
            } else {
                if (write != read) System.arraycopy(data, read, data, write, total)
                write += total
            }
            read += total
        }

        // Grow backing array if needed before appending LASER_RAW (first), then filtered LASER_IN / LASER_OUT.
        val rawLayerFloats = 3 + totalRaw * 2
        val inLayerFloats = if (inCount > 0) 3 + inCount * 2 else 0
        val outLayerFloats = if (outCount > 0) 3 + outCount * 2 else 0
        val needed = write + rawLayerFloats + inLayerFloats + outLayerFloats
        if (needed > r.data.size) {
            r.data = r.data.copyOf(max(needed, r.data.size * 2))
        }
        val dst = r.data
        dst[write++] = FrameResult.Layer.LASER_RAW.toFloat()
        dst[write++] = 2f
        dst[write++] = totalRaw.toFloat()
        for (i in 0 until totalRaw) {
            dst[write++] = validX[i]
            dst[write++] = validY[i]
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
            dst[FrameResult.H.LASER_STATE] = 2f
            dst[FrameResult.H.LASER_POINTS] = totalRaw.toFloat()
        }
    }

    private fun isNearValidPoint(
        vx: FloatArray,
        vy: FloatArray,
        vCount: Int,
        x: Float,
        y: Float,
        dist2: Float,
    ): Boolean {
        if (!x.isFinite() || !y.isFinite()) return false
        for (j in 0 until vCount) {
            val dx = x - vx[j]
            val dy = y - vy[j]
            if (dx * dx + dy * dy <= dist2) return true
        }
        return false
    }

    private fun isNearKept(
        coords: FloatArray,
        rawOffset: Int,
        rawCount: Int,
        keep: BooleanArray,
        x: Float,
        y: Float,
        dist2: Float,
    ): Boolean {
        for (i in 0 until rawCount) {
            if (!keep[i]) continue
            val dx = coords[rawOffset + i * 2] - x
            val dy = coords[rawOffset + i * 2 + 1] - y
            if (dx * dx + dy * dy <= dist2) return true
        }
        return false
    }

    private fun sampleMaxProb(prob: FloatArray, w: Int, h: Int, ix: Int, iy: Int, radius: Int): Float {
        var best = 0f
        val y0 = max(0, iy - radius)
        val y1 = min(h - 1, iy + radius)
        val x0 = max(0, ix - radius)
        val x1 = min(w - 1, ix + radius)
        for (y in y0..y1) {
            val ro = y * w
            for (x in x0..x1) {
                val p = prob[ro + x]
                if (p > best) best = p
            }
        }
        return best
    }

    /** Returns `(luma << 24) | (r << 16) | (g << 8) | b` from JFIF BT.601 YUV. */
    private fun sampleRgb(p: LaserStripeFilter.YuvPlanes, x: Int, y: Int): Int {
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

    private fun redRescueResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        if (c == 0 || 510 * c < (2 * MIN_RESCUE_SAT - 1) * mx) return 0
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

    private fun greenRescueResponse(r: Int, g: Int, b: Int): Int {
        val mx = max(r, max(g, b))
        val mn = min(r, min(g, b))
        val c = mx - mn
        if (c == 0 || 510 * c < (2 * MIN_RESCUE_SAT - 1) * mx) return 0
        val ok = when {
            r == mx -> false
            g == mx -> 60 * (b - r) >= -41 * c
            else -> 60 * (r - g) < -59 * c
        }
        return if (ok) c else 0
    }

    private val EMPTY_BOOL = BooleanArray(0)

    const val KEEP_PROB_THRESH = 0.28f
    const val BRIDGE_PROB_THRESH = 0.20f
    const val RESCUE_PROB_THRESH = 0.58f
    const val RECOVER_PROB_THRESH = 0.58f
    const val RECOVER_NEIGHBOR_THRESH = 0.42f
    const val GATE_RADIUS_PX = 2

    private const val MIN_PASS_POINTS = 10
    private const val MIN_RESCUE_SAT = 56
    private const val MIN_RESCUE_RESPONSE = 28
    private const val MIN_RESCUE_DOM = 65
    private const val MIN_RESCUE_CHROMA_CONTRAST = 20
    private const val MIN_RESCUE_DOM_CONTRAST = 22
    private const val MAX_RESCUE_SHOULDER_RATIO = 0.65f
}
